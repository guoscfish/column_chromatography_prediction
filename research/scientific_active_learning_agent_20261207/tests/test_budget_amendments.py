from copy import deepcopy
from decimal import Decimal

import pytest

from research.scientific_active_learning_agent_20261207 import budget_amendments as budget
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, once


NOW = 1_799_000_000
CREDENTIAL = budget.credential_binding("synthetic-qualified-key")
ORIGINAL = {
    "max_spend_units": "72",
    "available_balance_units": "73",
    "max_physical_attempts": 45,
    "billing_units": "gateway units",
}
ROWS = [
    {"job_id": "initial-completed", "budget_charge_units": "20", "terminal": True},
    {"job_id": "initial-ambiguous", "budget_charge_units": "5", "terminal": True},
]


def _evidence():
    return {
        "provider": "tremend",
        "key_slot": "key_01",
        "credential_binding_sha256": CREDENTIAL,
        "billing_units": ORIGINAL["billing_units"],
        "observed_unix": NOW - 20,
        "available_balance_units": "60",
        "provider_report_sha256": "a" * 64,
        "verified_debits": {
            "initial-completed": {"receipt_sha256": "b" * 64, "posted_units": "8", "settled": True},
            "initial-ambiguous": {"receipt_sha256": "c" * 64, "posted_units": "2", "settled": False},
        },
    }


def _amendment(evidence, *, cap="82", approved="57"):
    return {
        **ORIGINAL,
        "max_spend_units": cap,
        "available_balance_units": evidence["available_balance_units"],
        "max_physical_attempts": 55,
        budget.CHECKPOINT: {
            "previous_authorization_sha256": digest(ORIGINAL),
            "opening_ledger_sha256": budget.ledger_digest(ROWS),
            "opening_attempts": 2,
            "opening_booked_units": "25",
            "approved_increment_units": approved,
            "balance_evidence_sha256": digest(evidence),
        },
    }


def _check(auth, evidence, *, previous=ORIGINAL, rows=ROWS, used=Decimal("25"), now=NOW):
    budget.validate_opening(auth, previous, rows, used, evidence, expected_credential=CREDENTIAL, now=now)


def test_original_authorization_preserves_legacy_limits():
    budget.validate_envelope(ORIGINAL)
    budget.enforce_legacy_ceiling(ORIGINAL)
    with pytest.raises(ValueError, match="verified balance"):
        budget.validate_envelope({**ORIGINAL, "available_balance_units": "71.99"})
    with pytest.raises(ValueError, match="funded cumulative"):
        budget.enforce_legacy_ceiling({**ORIGINAL, "max_physical_attempts": 46})


def test_cumulative_cap_counts_booked_work_once_and_holds_pending_debit():
    evidence = _evidence()
    auth = _amendment(evidence)
    budget.enforce_legacy_ceiling(auth)
    _check(auth, evidence)
    with pytest.raises(ValueError, match="unposted liabilities"):
        _check(_amendment(evidence, cap="82.01", approved="60"), evidence)
    with pytest.raises(ValueError, match="approved increment"):
        _check(_amendment(evidence, approved="56.99"), evidence)
    evidence["verified_debits"].clear()
    with pytest.raises(ValueError, match="unposted liabilities"):
        _check(_amendment(evidence), evidence)
    _check(_amendment(evidence, cap="60"), evidence)


def test_evidence_binding_and_fresh_same_account_are_required(tmp_path):
    evidence = _evidence()
    auth = _amendment(evidence)
    path = tmp_path / "balance_evidence" / f"{digest(evidence)}.json"
    once(path, evidence)
    identifier = auth[budget.CHECKPOINT]["balance_evidence_sha256"]
    assert budget.load_balance_evidence(tmp_path, identifier) == evidence
    with pytest.raises(ValueError, match="fresh"):
        _check(auth, evidence, now=NOW + budget.BALANCE_MAX_AGE_SECONDS)
    wrong_account = {**evidence, "credential_binding_sha256": "d" * 64}
    with pytest.raises(ValueError, match="qualified billing account"):
        _check(_amendment(wrong_account), wrong_account)
    with pytest.raises(ValueError, match="authorization binding"):
        _check(auth, wrong_account)
    path.write_text("{}")
    with pytest.raises(ValueError, match="authorization binding"):
        budget.load_balance_evidence(tmp_path, identifier)


def test_predecessor_and_exact_terminal_ledger_are_required():
    evidence = _evidence()
    auth = _amendment(evidence)
    with pytest.raises(ValueError, match="inactive predecessor"):
        _check(auth, evidence, previous={**ORIGINAL, "max_physical_attempts": 44})
    with pytest.raises(ValueError, match="opening ledger"):
        _check(auth, evidence, used=Decimal("24.99"))
    with pytest.raises(ValueError, match="opening ledger"):
        _check(auth, evidence, rows=[ROWS[0], {**ROWS[1], "terminal": False}])
    with pytest.raises(ValueError, match="opening ledger"):
        _check(auth, evidence, rows=[*ROWS, {"job_id": "retry", "budget_charge_units": "1", "terminal": True}])


def test_unmatched_duplicate_and_underbooked_debits_fail_closed():
    for replacement, message in (
        ({"state": "invalid"}, "job-specific"),
        ({"receipt_sha256": "b" * 64, "posted_units": "2", "settled": False}, "job-specific"),
        ({"receipt_sha256": "c" * 64, "posted_units": "6", "settled": False}, "requires reconciliation"),
    ):
        evidence = _evidence()
        evidence["verified_debits"]["initial-ambiguous"] = replacement
        with pytest.raises(ValueError, match=message):
            _check(_amendment(evidence), evidence)
    evidence = _evidence()
    evidence["verified_debits"]["foreign-job"] = {"receipt_sha256": "e" * 64, "posted_units": "1", "settled": True}
    with pytest.raises(ValueError, match="existing physical"):
        _check(_amendment(evidence), evidence)


def test_live_recheck_counts_replay_and_externally_changed_balance():
    evidence = _evidence()
    auth = _amendment(evidence)
    rows = deepcopy(ROWS)
    rows.append({"job_id": "retry", "budget_charge_units": "4", "terminal": True})
    checker = budget.validate_live_reservation
    checker(auth, rows, Decimal("29"), Decimal("4"), evidence, expected_credential=CREDENTIAL, now=NOW)
    evidence["available_balance_units"] = "10"
    with pytest.raises(ValueError, match="live account headroom"):
        checker(auth, rows, Decimal("29"), Decimal("4"), evidence, expected_credential=CREDENTIAL, now=NOW)
    with pytest.raises(ValueError, match="cumulative ceiling"):
        checker(auth, rows, Decimal("79"), Decimal("4"), _evidence(), expected_credential=CREDENTIAL, now=NOW)
