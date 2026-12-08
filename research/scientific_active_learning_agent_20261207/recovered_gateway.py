"""Import the immutable 42030 paid prefix without fabricating original wire records."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp
from time import time
from urllib.request import ProxyHandler, build_opener

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, file_digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportStop
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.credentials import key_text

from .budget_amendments import credential_binding
from .provider_jobs import KEY_SLOT, SEEDS, SHA256, WIRE_MODE, job_identity, load_envelope


MARKER = "recovered_paid_prefix.json"
SOURCE = Path(__file__).with_name("results") / "provider_usage_42030_15_calls.json"
SOURCE_SHA = "8558f71b08ad97a6616ce42201749a5e2312205a128e06ba2419773f4ab1cdec"
UNRETAINED = "a1-adaptive-157-r0-final-retry"
BLOCKED = ("agent-formal-P1-157-r0-submit", UNRETAINED)
OPENING_WALLET_QUOTA = 30_868_851
RESERVE_FLOOR = Decimal("4.991456")
ISOLATED = "recovered_settled_timeout_block_same_cell"
QUALIFICATION_SHA = "830651ea77155c252fb0821e729ea70ac29f454caf527d978f14655501ff2704"
LOCK_SHA = "b88f798b8d9e74259d5975712e53135cd1883b9717eec3cc784749a11a0287cc"
CREDENTIAL_UNAVAILABLE_EXIT = 76


class CredentialUnavailable(TransportStop):
    """The qualified credential no longer matches the recovered paid prefix."""


def _source_rows():
    if file_digest(SOURCE) != SOURCE_SHA:
        raise ValueError("the independently settled 42030 usage source changed")
    source = read(SOURCE)
    rows = {row["job_id"]: row for row in source["rows"]}
    if (len(rows) != 15 or source["physical_attempts"] != 15
            or sum(Decimal(row["charged_units"]) for row in rows.values()) != Decimal("15.448936")
            or sum(Decimal(row["conservative_booked_units"]) for row in rows.values()) != Decimal("39.5286608")):
        raise ValueError("the recovered 42030 prefix does not bind the prior cumulative totals")
    return rows


def _verified_reply(path, name, historical, request_sha=None):
    if file_digest(path) != historical["paid_response_sha256"]:
        raise ValueError(f"historical reply bytes differ for {name}")
    reply = read(path)
    if ((reply.get("job_id"), reply.get("status"), reply.get("error"), reply.get("wire_mode"), reply.get("key_slot")) != (
            name, historical["terminal_status"], historical["error"], WIRE_MODE, KEY_SLOT,
        ) or not isinstance(reply.get("request_sha256"), str) or not SHA256.fullmatch(reply["request_sha256"])
            or request_sha is not None and request_sha != reply["request_sha256"]
            or Decimal(reply["budget_charge_units"]) != Decimal(historical["conservative_booked_units"])):
        raise ValueError(f"historical reply does not bind the paid packet and posting for {name}")
    return reply


def load(journal):
    marker = journal / MARKER
    if not marker.is_file():
        return None
    archived = read(marker)
    source = _source_rows()
    if (archived.get("format") != "recovered-42030-paid-prefix-v1" or archived.get("source_sha256") != SOURCE_SHA
            or not SHA256.fullmatch(archived.get("credential_binding_sha256", ""))
            or archived.get("recovery_wallet_quota") != OPENING_WALLET_QUOTA
            or not SHA256.fullmatch(archived.get("recovery_balance_body_sha256", ""))
            or not SHA256.fullmatch(archived.get("recovery_log_body_sha256", ""))
            or archived.get("reverified_reply_ids") != sorted(source.keys() - {UNRETAINED})
            or archived.get("request_sha256", {}).keys() != source.keys()
            or archived.get("derived_authorization_sha256") != digest(read(journal / "paid_authorization.json"))):
        raise ValueError("private recovered paid prefix does not bind the prior settled account evidence")
    for name, historical in source.items():
        packet = journal / "jobs" / name
        if (packet / "reservation.json").exists():
            raise ValueError("a recovered physical job overlaps a new live reservation")
        if name == UNRETAINED:
            if ((packet / "provider_reply.json").exists()
                    or archived["request_sha256"][name] != archived["request_sha256"][job_identity(name).primary]):
                raise ValueError("the lost exact replay can only be represented by its settled archival record")
            continue
        _verified_reply(packet / "provider_reply.json", name, historical, archived["request_sha256"][name])
    return archived, source


def rows(journal):
    value = load(journal)
    if value is None:
        return []
    archived, source = value
    return [
        {
            "kind": "recovered_paid_prefix", "job_id": name, "terminal": True,
            "request_sha256": archived["request_sha256"][name],
            "budget_charge_units": row["conservative_booked_units"], "posted_units": row["charged_units"],
            "paid_response_sha256": row["paid_response_sha256"], "provider_reply_retained": name != UNRETAINED,
            "billing_receipt_sha256": row["billing_receipt_sha256"],
        }
        for name, row in sorted(source.items())
    ]


def reply_binding(journal, name):
    return next((row for row in rows(journal) if row["job_id"] == name and row["provider_reply_retained"]), None)


def isolated(journal):
    if not (journal / MARKER).is_file():
        return []
    charges = {row["job_id"]: row for row in rows(journal)}
    return [{"job_id": name, "cell": [identity.method, identity.seed, identity.round],
             "budget_charge_units": charges[name]["budget_charge_units"], "disposition": ISOLATED}
            for name in BLOCKED for identity in [job_identity(name)]]


def historical_debits(journal, binding):
    value = load(journal)
    if value is None:
        return {}
    archived, source = value
    if binding != archived["credential_binding_sha256"]:
        raise PermissionError("the live account differs from the recovered paid prefix")
    return {name: {"receipt_sha256": row["billing_receipt_sha256"], "posted_units": row["charged_units"],
                   "settled": True} for name, row in source.items()}


def require_credential(journal, credential_path):
    """Check the exact private key file under the same lock as the imminent physical send."""
    if not (journal / MARKER).is_file():
        return
    archived, _ = load(journal)
    if credential_path is None:
        raise CredentialUnavailable("the recovered journal has no configured key_01 credential")
    try:
        with key_text(credential_path) as secret:
            current = credential_binding(secret)
    except OSError:
        raise CredentialUnavailable("the recovered key_01 credential is unavailable or not private") from None
    if current != archived["credential_binding_sha256"]:
        raise CredentialUnavailable("configured key_01 differs from the verified recovered prepaid account")


def _read_restored(eit_outbox):
    source = _source_rows()
    replies, requests, anchors = {}, {}, defaultdict(list)
    for name, row in source.items():
        if name == UNRETAINED:
            continue
        root = eit_outbox / name
        _, _, _, requests[name] = load_envelope(name, (root / "request.json").read_bytes(), canonical=True)
        reply = _verified_reply(root / "provider_reply.json", name, row, requests[name])
        replies[name] = reply
        request_id = reply.get("provider_request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError(f"restored response lacks the original gateway request identifier for {name}")
        anchors[request_id].append({"job_id": name, "request_id": request_id, "upstream_request_id": None,
                                    "paid_response_sha256": row["paid_response_sha256"]})
    requests[UNRETAINED] = requests[job_identity(UNRETAINED).primary]
    return source, requests, replies, anchors


def _verify_live_account(source, anchors):
    from . import provider_balance as balance, provider_debits as debits

    opener = build_opener(ProxyHandler({}), balance.NoRedirect())
    with key_text(balance._qualified_key_path()) as secret:
        binding = credential_binding(secret)
        log_raw, observed = balance._get(opener, debits.LOG_URL, secret, limit=balance.MAX_LOG_BYTES, timeout=25)
        wallet_raw, balance_observed = balance._get(opener, balance.BALANCE_URL, secret,
                                                    limit=balance.MAX_RESPONSE_BYTES, timeout=15)
    log_sha = sha256(log_raw).hexdigest()
    matched = debits.match_debits(balance._decode_json(log_raw), anchors, log_sha, observed)
    report, _ = balance._decode_balance(wallet_raw, balance_observed)
    if (matched.keys() != source.keys() - {UNRETAINED}
            or any(Decimal(row["posted_units"]) != Decimal(source[name]["charged_units"]) for name, row in matched.items())
            or report["account_total_available"] != OPENING_WALLET_QUOTA):
        raise ValueError("live token postings and wallet do not reconcile the recovered paid prefix")
    return {"credential_binding_sha256": binding, "recovery_wallet_quota": report["account_total_available"],
            "recovery_balance_body_sha256": report["response_body_sha256"], "recovery_log_body_sha256": log_sha,
            "recovery_observed_unix": balance_observed, "reverified_reply_ids": sorted(matched)}


def _derived_authorization():
    from . import gateway

    return {
        "scope": gateway.SCOPE,
        "authorization_reference": "Derived recovery under 2026-12-08 user authorization for existing Tremend prepaid "
                                   "balance only. Preserves verified wave45 call ceiling, spend ceiling, route and expiry.",
        "pricing_evidence": "Previously verified Tremend Astra/xhigh SSE tariff and cache-creation reserve",
        "balance_evidence": "Historical wave balance 76.284692. Verified recovered live wallet 61.737702 remains above "
                            "the unconsumed portion of the original 72 unit cumulative limit.",
        "billing_units": "Tremend provider currency units",
        "available_balance_units": "76.284692", "max_spend_units": "72", "max_physical_attempts": 45,
        "uncached_input_per_million": "3.20", "cached_input_per_million": "0.16", "output_per_million": "16.00",
        "cache_creation_input_per_million": "4.00", "model_context_tokens": 600_000,
        "authorization_expires_unix": 1796725369,
        "methods": {method: {"seeds": list(SEEDS), "rounds": 10} for method in ("P1", "H1", "A1")},
        "qualification_sha256": QUALIFICATION_SHA, "model_lock_sha256": LOCK_SHA,
    }


def prepare(args):
    from . import gateway

    auth = _derived_authorization()
    if time() >= auth["authorization_expires_unix"]:
        raise ValueError("the original paid wave authorization window has elapsed")
    release, lock = gateway.load_route(auth, args.qualification, args.model_lock)
    source, requests, replies, anchors = _read_restored(args.eit_outbox)
    for reply in replies.values():
        if reply["status"] == "completed":
            gateway._verify_route(reply, lock)
    live = _verify_live_account(source, anchors)
    stage = Path(mkdtemp(prefix="recovered-gateway.", dir=args.private_parent))
    journal = stage / "journal"
    once(journal / "paid_authorization.json", auth)
    once(stage / "authorization.recovered.json", auth)
    gateway.load_authorization(stage / "authorization.recovered.json")
    once(journal / "route_release.json", release)
    once(journal / "provider_model_lock.json", lock)
    for name, reply in replies.items():
        once(journal / "jobs" / name / "provider_reply.json", reply)
    once(journal / MARKER, {"format": "recovered-42030-paid-prefix-v1", "source_sha256": SOURCE_SHA,
                           "derived_authorization_sha256": digest(auth), "request_sha256": requests, **live})
    recovered = rows(journal)
    return {"stage": str(stage), "physical_attempts": len(recovered), "retained_replies": len(replies),
            "archived_outcomes": dict(Counter(source[name]["terminal_status"] for name in source)),
            "conservative_booked_units": str(sum(Decimal(row["budget_charge_units"]) for row in recovered))}


def main():
    cli = ArgumentParser(description=__doc__)
    for option in ("eit-outbox", "qualification", "model-lock", "private-parent"):
        cli.add_argument(f"--{option}", required=True, type=Path)
    print(dumps(prepare(cli.parse_args())))


if __name__ == "__main__":
    main()
