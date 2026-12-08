"""Validate a fresh funding checkpoint against the cumulative physical-call ledger."""

from decimal import Decimal, InvalidOperation
from hashlib import sha256

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, read

from .provider_jobs import KEY_SLOT, SHA256


CHECKPOINT = "budget_checkpoint"
RENEWAL = "renewal_evidence_sha256"
LEGACY_CALL_LIMIT = 45
LEGACY_SPEND_LIMIT = Decimal("72")
BALANCE_MAX_AGE_SECONDS = 300
_CHECKPOINT_FIELDS = {
    "previous_authorization_sha256", "opening_ledger_sha256", "opening_attempts",
    "opening_booked_units", "approved_increment_units", "balance_evidence_sha256",
}
_EVIDENCE_FIELDS = {
    "provider", "key_slot", "credential_binding_sha256", "billing_units", "observed_unix",
    "available_balance_units", "provider_report_sha256", "verified_debits",
}
_DEBIT_FIELDS = {"receipt_sha256", "posted_units", "settled"}


def _units(value):
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("funding evidence requires decimal amounts") from None
    if not result.is_finite() or result < 0:
        raise ValueError("funding evidence requires finite nonnegative amounts")
    return result


def _is_hash(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def credential_binding(secret):
    """Identify the qualified credential without writing it into funding evidence."""
    return sha256(b"tremend/scientific-active-learning/key_01\0" + secret.encode("utf-8")).hexdigest()


def validate_envelope(auth):
    """Preserve the original format and validate the optional cumulative schema."""
    cap = _units(auth["max_spend_units"])
    available = _units(auth["available_balance_units"])
    if CHECKPOINT not in auth:
        if not 0 < cap <= available:
            raise ValueError("legacy authorization cannot exceed its verified balance")
        return
    checkpoint = auth[CHECKPOINT]
    if (not isinstance(checkpoint, dict) or checkpoint.keys() not in (_CHECKPOINT_FIELDS, _CHECKPOINT_FIELDS | {RENEWAL})
            or any(not _is_hash(checkpoint[key]) for key in (
                "previous_authorization_sha256", "opening_ledger_sha256", "balance_evidence_sha256",
            ))
            or RENEWAL in checkpoint and not _is_hash(checkpoint[RENEWAL])
            or type(checkpoint["opening_attempts"]) is not int
            or not 0 <= checkpoint["opening_attempts"] < auth["max_physical_attempts"]):
        raise ValueError("cumulative authorization needs a bound opening ledger and predecessor")
    opening = _units(checkpoint["opening_booked_units"])
    approved = _units(checkpoint["approved_increment_units"])
    if not 0 < cap - opening <= min(approved, available):
        raise ValueError("cumulative authorization exceeds the approved increment or balance")


def enforce_legacy_ceiling(auth):
    """Require a fresh checkpoint for a newly bound authorization beyond the original wave."""
    if CHECKPOINT not in auth and (
        auth["max_physical_attempts"] > LEGACY_CALL_LIMIT or _units(auth["max_spend_units"]) > LEGACY_SPEND_LIMIT
    ):
        raise ValueError("exceeding the original wave requires a funded cumulative amendment")


def load_balance_evidence(journal, identifier):
    """Read a locally verified, sanitized balance snapshot by its canonical digest."""
    if not _is_hash(identifier):
        raise ValueError("balance evidence digest is invalid")
    evidence = read(journal / "balance_evidence" / f"{identifier}.json")
    if digest(evidence) != identifier:
        raise ValueError("balance evidence differs from its authorization binding")
    return evidence


def ledger_digest(rows):
    """Bind the opening ledger without copying provider replies or scientific data."""
    return digest(sorted(rows, key=lambda row: row["job_id"]))


def _available_after_holds(auth, evidence, rows, expected_credential, now):
    if (not isinstance(evidence, dict) or evidence.keys() != _EVIDENCE_FIELDS
            or (evidence["provider"], evidence["key_slot"], evidence["billing_units"]) != (
                "tremend", KEY_SLOT, auth["billing_units"],
            )
            or not _is_hash(expected_credential) or evidence["credential_binding_sha256"] != expected_credential
            or not _is_hash(evidence["provider_report_sha256"])
            or type(evidence["observed_unix"]) is not int
            or not 0 <= now - evidence["observed_unix"] <= BALANCE_MAX_AGE_SECONDS):
        raise ValueError("balance evidence must be fresh and match the qualified billing account")
    debits = evidence["verified_debits"]
    charges = {row["job_id"]: _units(row["budget_charge_units"]) for row in rows}
    if len(charges) != len(rows) or not isinstance(debits, dict) or debits.keys() - charges.keys():
        raise ValueError("verified debits must bind existing physical reservations")

    held = sum((charges[job] for job in charges.keys() - debits.keys()), Decimal(0))
    receipts = set()
    for job, debit in debits.items():
        if (not isinstance(debit, dict) or debit.keys() != _DEBIT_FIELDS
                or type(debit["settled"]) is not bool or not _is_hash(debit["receipt_sha256"])
                or debit["receipt_sha256"] in receipts):
            raise ValueError("a verified debit requires unique, job-specific settlement evidence")
        receipts.add(debit["receipt_sha256"])
        posted = _units(debit["posted_units"])
        if posted > charges[job]:
            raise ValueError("provider debit exceeds the booked charge and requires reconciliation")
        if not debit["settled"]:
            held += charges[job] - posted
    return max(Decimal(0), _units(evidence["available_balance_units"]) - held)


def validate_opening(auth, previous, rows, used, evidence, *, expected_credential, now):
    """Check an amendment while holding the same lock as physical reservations."""
    validate_envelope(auth)
    checkpoint = auth[CHECKPOINT]
    if previous is None or checkpoint["previous_authorization_sha256"] != digest(previous):
        raise ValueError("cumulative authorization names an inactive predecessor")
    if (len(rows) != checkpoint["opening_attempts"] or any(not row["terminal"] for row in rows)
            or used != _units(checkpoint["opening_booked_units"])
            or ledger_digest(rows) != checkpoint["opening_ledger_sha256"]):
        raise ValueError("cumulative authorization does not match the terminal opening ledger")
    if digest(evidence) != checkpoint["balance_evidence_sha256"]:
        raise ValueError("balance evidence differs from its authorization binding")
    spendable = _available_after_holds(auth, evidence, rows, expected_credential, now)
    if _units(auth["available_balance_units"]) != _units(evidence["available_balance_units"]):
        raise ValueError("authorization balance differs from the verified snapshot")
    if _units(auth["max_spend_units"]) - used > spendable:
        raise ValueError("cumulative authorization exceeds live balance after unposted liabilities")


def validate_live_reservation(auth, rows, used, reserve, evidence, *, expected_credential, now):
    """Recheck actual account headroom when credit is shared or cannot be earmarked."""
    spendable = _available_after_holds(auth, evidence, rows, expected_credential, now)
    reserve = _units(reserve)
    if used + reserve > _units(auth["max_spend_units"]) or reserve > spendable:
        raise ValueError("the next reservation exceeds the cumulative ceiling or live account headroom")
