"""Capture read-only Tremend balance evidence outside the live accounting journal."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import mkdtemp
from time import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, once
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.credentials import key_text
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.key_pool import load_pool

from .budget_amendments import BALANCE_MAX_AGE_SECONDS, credential_binding
from .provider_debits import LOG_URL, QUOTA_PER_UNIT, local_requests, match_debits, quota_units, reconcile_wallet
from .provider_jobs import KEY_SLOT, SHA256
from .recovered_gateway import historical_debits


BALANCE_URL = "https://maas.tremend.ai/api/usage/token/"
MAX_RESPONSE_BYTES = 64 * 1024
MAX_LOG_BYTES = 8 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _nonnegative_int(value, field):
    if type(value) is not int or not 0 <= value <= 2**63 - 1:
        raise ValueError(f"Tremend balance did not contain a valid {field}")
    return value


def _decode_json(raw):
    try:
        return json.loads(raw)
    except ValueError:
        raise ValueError("Tremend read-only response is not valid JSON") from None


def _decode_balance(raw, observed):
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("Tremend balance response exceeded the expected size")
    envelope = _decode_json(raw)
    if not isinstance(envelope, dict) or envelope.get("code") is not True:
        raise ValueError("Tremend did not confirm a successful balance lookup")
    token = envelope.get("data")
    if not isinstance(token, dict) or token.get("object") != "token_usage":
        raise ValueError("Tremend balance response is missing token usage")
    user = token.get("user_quota")
    if not isinstance(user, dict):
        raise ValueError("the qualified credential cannot read account quota")
    account_available = _nonnegative_int(user.get("total_available"), "account balance")
    account_used = _nonnegative_int(user.get("total_used"), "account usage total")
    unlimited = token.get("unlimited_quota")
    if type(unlimited) is not bool:
        raise ValueError("Tremend balance response is missing token quota mode")
    token_available = token.get("total_available")
    if unlimited:
        if type(token_available) is not int or not -(2**63) <= token_available <= 2**63 - 1:
            raise ValueError("Tremend unlimited token balance is malformed")
    else:
        _nonnegative_int(token_available, "token balance")
    expires = _nonnegative_int(token.get("expires_at"), "token expiry")
    if expires and expires <= observed + BALANCE_MAX_AGE_SECONDS:
        raise ValueError("the qualified credential expires within the balance evidence window")
    report = {
        "provider": "tremend", "request_method": "GET", "endpoint": BALANCE_URL, "http_status": 200,
        "observed_unix": observed, "response_body_sha256": sha256(raw).hexdigest(),
        "quota_per_billing_unit": QUOTA_PER_UNIT,
        "account_total_available": account_available, "account_total_used": account_used,
        "token_total_available": token_available, "token_unlimited_quota": unlimited,
        "token_expires_unix": expires,
    }
    available = account_available if unlimited else min(account_available, token_available)
    return report, quota_units(available)


def _get(opener, endpoint, secret, *, limit, timeout):
    request = Request(endpoint, method="GET", headers={
        "Authorization": f"Bearer {secret}", "Accept": "application/json", "Cache-Control": "no-cache",
    })
    try:
        started = int(time())
        with opener.open(request, timeout=timeout) as response:
            if (response.geturl(), response.status, response.headers.get_content_type()) != (
                endpoint, 200, "application/json",
            ):
                raise ValueError("unexpected Tremend read-only endpoint or response format")
            raw = response.read(limit + 1)
            observed = int(time())
    except HTTPError as error:
        raise ValueError(f"Tremend read-only lookup returned HTTP {error.code}") from None
    except (URLError, TimeoutError):
        raise ValueError("Tremend read-only lookup failed") from None
    if len(raw) > limit or not 0 <= observed - started <= BALANCE_MAX_AGE_SECONDS:
        raise ValueError("Tremend read-only response is oversized or no longer fresh")
    return raw, observed


def _qualified_key_path():
    from research.llm_numerical_overnight_20261205.gateway_dispatch import TREMEND_KEYS

    pool = load_pool(TREMEND_KEYS)
    if KEY_SLOT not in pool.keys or pool.keys[KEY_SLOT] is None:
        raise PermissionError("the qualified Tremend key slot is unavailable")
    return pool.keys[KEY_SLOT]


def qualified_credential_binding():
    with key_text(_qualified_key_path()) as secret:
        return credential_binding(secret)


def capture_balance(billing_units, *, expected_credential=None, journal=None):
    """Fetch scoped quota with the configured key and return sanitized evidence in memory."""
    if not isinstance(billing_units, str) or not billing_units.strip():
        raise ValueError("balance evidence requires the current authorization's billing units")
    if expected_credential is not None and (
        not isinstance(expected_credential, str) or not SHA256.fullmatch(expected_credential)
    ):
        raise ValueError("expected credential binding must be a SHA-256 digest")
    anchors = local_requests(journal) if journal is not None else {}
    debits, log_body_sha = {}, None
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with key_text(_qualified_key_path()) as secret:
        binding = credential_binding(secret)
        if expected_credential is not None and binding != expected_credential:
            raise PermissionError("the Tremend key differs from the expected credential")
        if anchors:
            log_raw, log_seen = _get(opener, LOG_URL, secret, limit=MAX_LOG_BYTES, timeout=45)
            log_body_sha = sha256(log_raw).hexdigest()
            debits = match_debits(_decode_json(log_raw), anchors, log_body_sha, log_seen)
        raw, observed = _get(opener, BALANCE_URL, secret, limit=MAX_RESPONSE_BYTES, timeout=15)
    report, available = _decode_balance(raw, observed)
    historical = historical_debits(journal, binding) if journal is not None else {}
    if historical:
        report["recovered_historical_debits"] = historical
    if log_body_sha is not None:
        report["log_body_sha256"] = log_body_sha
        report["matched_debit_rows"] = debits
        report["wallet_reconciliation"] = reconcile_wallet(journal, report["account_total_available"], debits)
        if not report["wallet_reconciliation"]["reconciled"]:
            debits = {}
    receipt = {
        "provider": "tremend", "key_slot": KEY_SLOT, "credential_binding_sha256": binding,
        "billing_units": billing_units, "observed_unix": observed, "available_balance_units": available,
        "provider_report_sha256": digest(report),
        "verified_debits": {**historical,
                            **{job: {"receipt_sha256": digest(row), "posted_units": row["posted_units"], "settled": True}
                               for job, row in debits.items()}},
    }
    return report, receipt


def write_private_capture(report, receipt):
    if digest(report) != receipt["provider_report_sha256"]:
        raise ValueError("balance receipt refers to a different provider report")
    directory = Path(mkdtemp(prefix="scientific-tremend-balance."))
    report_path = directory / f"{digest(report)}.provider.json"
    receipt_path = directory / f"{digest(receipt)}.json"
    once(report_path, report)
    once(receipt_path, receipt)
    return report_path, receipt_path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--billing-units", required=True)
    parser.add_argument("--expected-credential-binding")
    parser.add_argument("--match-journal", type=Path)
    args = parser.parse_args()
    report, receipt = capture_balance(args.billing_units, expected_credential=args.expected_credential_binding,
                                      journal=args.match_journal)
    report_path, receipt_path = write_private_capture(report, receipt)
    print(dumps({"report": str(report_path), "receipt": str(receipt_path),
                 "available_balance_units": receipt["available_balance_units"],
                 "observed_unix": receipt["observed_unix"], "verified_debits": len(receipt["verified_debits"])}))


if __name__ == "__main__":
    main()
