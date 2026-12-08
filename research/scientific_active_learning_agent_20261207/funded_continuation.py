"""Stage, verify and refresh cumulative funding for the existing scientific worklist."""

from argparse import ArgumentParser
from decimal import Decimal
from pathlib import Path
from tempfile import mkdtemp
from time import time

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportStop, round_lock

from . import budget_amendments as budget, funding_renewal, provider_balance
from .provider_stops import active_provider_stop


FUNDING_UNAVAILABLE_EXIT = 75


class FundingUnavailable(TransportStop):
    """The next paid request lacks current verified funding."""


def build_amendment(current, rows, used, receipt, *, extra_attempts, authorization_reference,
                    expected_credential, now, max_increment=None, renewal=None):
    if (type(extra_attempts) is not int or extra_attempts < 1
            or not isinstance(authorization_reference, str) or not authorization_reference.strip()):
        raise ValueError("explicit additional attempts and a user authorization reference are required")
    if any(not row["terminal"] for row in rows) or (renewal is None and now >= current["authorization_expires_unix"]):
        raise TransportStop("a funded amendment needs a terminal ledger and a live authorization window")
    call_cap = len(rows) + extra_attempts
    bounded_attempts = sum(len(scope["seeds"]) * scope["rounds"] * (6 if method == "A1" else 4)
                           for method, scope in current["methods"].items())
    if call_cap > bounded_attempts:
        raise ValueError("additional attempts exceed the existing canonical worklist")
    available = budget._available_after_holds(current, receipt, rows, expected_credential, now)
    increment = available if max_increment is None else min(available, budget._units(max_increment))
    if renewal is not None:
        if budget.CHECKPOINT not in current:
            raise TransportStop("a time renewal requires the existing funded predecessor")
        increment = min(increment, Decimal(current["max_spend_units"]) - used)
    if increment <= 0:
        raise TransportStop("verified prepaid credit cannot cover more work after outstanding holds")
    evidence_sha = digest(receipt)
    amendment = {
        **current,
        "authorization_reference": authorization_reference,
        "available_balance_units": receipt["available_balance_units"],
        "balance_evidence": f"same-account read-only Tremend balance evidence sha256 {evidence_sha}",
        "max_physical_attempts": call_cap,
        "max_spend_units": str(used + increment),
        budget.CHECKPOINT: {
            "previous_authorization_sha256": digest(current),
            "opening_ledger_sha256": budget.ledger_digest(rows),
            "opening_attempts": len(rows),
            "opening_booked_units": str(used),
            "approved_increment_units": str(increment),
            "balance_evidence_sha256": evidence_sha,
        },
    }
    if renewal is not None:
        amendment["authorization_expires_unix"] = renewal["operational_cutoff_unix"]
        amendment[budget.CHECKPOINT][budget.RENEWAL] = digest(renewal)
        funding_renewal.validate(renewal, amendment, current, now=now)
    elif budget.RENEWAL in current.get(budget.CHECKPOINT, {}):
        amendment[budget.CHECKPOINT][budget.RENEWAL] = current[budget.CHECKPOINT][budget.RENEWAL]
    budget.validate_opening(amendment, current, rows, used, receipt,
                            expected_credential=expected_credential, now=now)
    return amendment


def _verify_report(report, receipt):
    if (digest(report) != receipt["provider_report_sha256"]
            or report["observed_unix"] != receipt["observed_unix"]):
        raise ValueError("balance receipt does not bind the captured provider report")
    verified = receipt["verified_debits"]
    historical = report.get("recovered_historical_debits", {})
    if any(verified.get(job) != debit for job, debit in historical.items()):
        raise ValueError("balance receipt changed a previously reconciled historical debit")
    live = verified.keys() - historical.keys()
    if live and (not report.get("wallet_reconciliation", {}).get("reconciled")
                 or live != report.get("matched_debit_rows", {}).keys()):
        raise ValueError("verified debits lack an independently reconciled wallet report")
    for job in live:
        debit = verified[job]
        row = report["matched_debit_rows"][job]
        if debit != {"receipt_sha256": digest(row), "posted_units": row["posted_units"], "settled": True}:
            raise ValueError("verified debit does not bind the captured physical-request receipt")


def publish_evidence(journal, report, receipt):
    """Publish digest-named evidence while the caller owns the gateway journal lock."""
    _verify_report(report, receipt)
    directory = journal / "balance_evidence"
    identifier = digest(receipt)
    once(directory / f"{receipt['provider_report_sha256']}.provider.json", report)
    once(directory / f"{identifier}.json", receipt)
    return identifier


def refresh_locked(journal, auth):
    """Fetch and publish a new snapshot for one funded send under the gateway lock."""
    if budget.CHECKPOINT not in auth or time() >= auth["authorization_expires_unix"]:
        raise FundingUnavailable("balance refresh requires an active funded authorization")
    initial_id = auth[budget.CHECKPOINT]["balance_evidence_sha256"]
    try:
        initial = budget.load_balance_evidence(journal, initial_id)
        report, receipt = provider_balance.capture_balance(
            auth["billing_units"], expected_credential=initial["credential_binding_sha256"], journal=journal,
        )
        return publish_evidence(journal, report, receipt), receipt
    except (OSError, ValueError) as error:
        raise FundingUnavailable(str(error)) from None


def _opening_state(journal):
    from . import gateway

    current, _ = gateway._active_authorization(journal)
    if current is None or active_provider_stop(journal) is not None:
        raise TransportStop("funded continuation requires the prior journal and a released provider route")
    rows, used = gateway.accounting(journal)
    return current, rows, used


def _read_staged(stage):
    from . import gateway

    auth = gateway.load_authorization(stage / "authorization.json")
    report = read(stage / "provider-report.json")
    receipt = read(stage / "balance-evidence.json")
    _verify_report(report, receipt)
    renewal = None
    expected = auth[budget.CHECKPOINT].get(budget.RENEWAL)
    if expected is not None:
        renewal = read(stage / "renewal-evidence.json")
        if digest(renewal) != expected:
            raise ValueError("renewal evidence differs from its staged authorization binding")
    return auth, report, receipt, renewal


def prepare(args):
    with round_lock(args.journal / "coordinator"), round_lock(args.journal):
        current, rows, used = _opening_state(args.journal)
        transcript = getattr(args, "approval_transcript", None)
        renewal = (funding_renewal.capture(current, transcript, platform_cutoff=args.platform_cutoff_unix)
                   if transcript is not None else None)
        expected = None
        if budget.CHECKPOINT in current:
            previous = budget.load_balance_evidence(args.journal, current[budget.CHECKPOINT]["balance_evidence_sha256"])
            expected = previous["credential_binding_sha256"]
        report, receipt = provider_balance.capture_balance(current["billing_units"], expected_credential=expected,
                                                            journal=args.journal)
        attempts = args.extra_attempts
        if attempts is None and renewal is not None:
            attempts = current["max_physical_attempts"] - len(rows)
        amendment = build_amendment(current, rows, used, receipt, extra_attempts=attempts,
                                    authorization_reference=args.authorization_reference, max_increment=args.max_increment,
                                    expected_credential=receipt["credential_binding_sha256"], now=time(), renewal=renewal)
        _verify_report(report, receipt)
        if renewal is None and budget.RENEWAL in amendment[budget.CHECKPOINT]:
            renewal = funding_renewal.load(args.journal, current)
        private_parent = getattr(args, "private_parent", None)
        temp_options = {"dir": private_parent} if private_parent is not None else {}
        stage = Path(mkdtemp(prefix="scientific-funded-scope.", **temp_options))
        once(stage / "authorization.json", amendment)
        once(stage / "provider-report.json", report)
        once(stage / "balance-evidence.json", receipt)
        if renewal is not None:
            once(stage / "renewal-evidence.json", renewal)
    return {"stage": str(stage), "authorization_sha256": digest(amendment),
            "from_physical_attempts": len(rows), "max_physical_attempts": amendment["max_physical_attempts"],
            "cumulative_booked_units": str(used), "max_cumulative_units": amendment["max_spend_units"],
            "verified_debits": len(receipt["verified_debits"]),
            "authorization_expires_unix": amendment["authorization_expires_unix"]}


def bind(args):
    from . import gateway

    if not hasattr(gateway, "budget"):
        raise TransportStop("the tested funded gateway integration must be installed before binding")
    with round_lock(args.journal / "coordinator"), round_lock(args.journal):
        current, rows, used = _opening_state(args.journal)
        auth, report, receipt, renewal = _read_staged(args.stage)
        gateway.load_route(auth, args.qualification, args.model_lock)
        if current != auth:
            binding = provider_balance.qualified_credential_binding()
            budget.validate_opening(auth, current, rows, used, receipt, expected_credential=binding, now=time())
            if time() >= auth["authorization_expires_unix"]:
                raise TransportStop("the staged authorization window has elapsed")
            if renewal is not None:
                funding_renewal.validate_link(renewal, auth, current, now=time())
                once(args.journal / "authorization_renewals" / f"{digest(renewal)}.json", renewal)
            publish_evidence(args.journal, report, receipt)
            gateway.bind_authorization(args.journal, auth, extend=True, credential_binding=binding)
    return {"status": "BOUND", "authorization_sha256": digest(auth), "max_cumulative_units": auth["max_spend_units"]}


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("prepare", help="capture read-only evidence into a private staging directory")
    stage.add_argument("--journal", type=Path, required=True)
    stage.add_argument("--extra-attempts", type=int)
    stage.add_argument("--authorization-reference", required=True)
    stage.add_argument("--max-increment", type=Decimal)
    stage.add_argument("--approval-transcript", type=Path, help="renew using the recorded prepaid-only and 42030 approvals")
    stage.add_argument("--platform-cutoff-unix", type=int, help="optionally shorten the renewed rolling window")
    stage.add_argument("--private-parent", type=Path, help="stage under an existing private durable directory")
    apply = commands.add_parser("bind", help="bind precisely the fresh staged amendment after the coordinator yields")
    apply.add_argument("--journal", type=Path, required=True)
    apply.add_argument("--stage", type=Path, required=True)
    apply.add_argument("--qualification", type=Path, required=True)
    apply.add_argument("--model-lock", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare" and args.approval_transcript is None and (
        args.extra_attempts is None or args.platform_cutoff_unix is not None
    ):
        parser.error("ordinary preparation requires --extra-attempts; platform cutoff requires a renewal transcript")
    print(dumps((prepare if args.command == "prepare" else bind)(args)))


if __name__ == "__main__":
    main()
