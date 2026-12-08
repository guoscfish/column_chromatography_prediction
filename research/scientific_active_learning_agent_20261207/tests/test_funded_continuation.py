from decimal import Decimal
from types import SimpleNamespace

import pytest

from research.scientific_active_learning_agent_20261207 import budget_amendments as budget, funded_continuation as funded
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportStop, round_lock


NOW = 1_797_000_000
KEY = budget.credential_binding("synthetic-funding-key")
BASE = {"authorization_expires_unix": NOW + 1000, "methods": {"P1": {"seeds": [157, 887], "rounds": 10}},
        "billing_units": "provider units", "qualification_sha256": "a" * 64, "model_lock_sha256": "b" * 64,
        "max_physical_attempts": 45, "max_spend_units": "72"}
ROWS = [{"job_id": "paid", "terminal": True, "budget_charge_units": "25", "reserved_units": "25"}]


def _capture(available="60"):
    report = {"observed_unix": NOW, "unrelated_raw_secrets_excluded": True}
    receipt = {"provider": "tremend", "key_slot": "key_01", "credential_binding_sha256": KEY,
               "billing_units": BASE["billing_units"], "observed_unix": NOW, "available_balance_units": available,
               "provider_report_sha256": digest(report), "verified_debits": {}}
    return report, receipt


def _build(receipt, **kwargs):
    return funded.build_amendment(BASE, ROWS, Decimal(25), receipt, extra_attempts=kwargs.pop("extra_attempts", 50),
                                  authorization_reference="test authorized existing prepaid balance", now=NOW,
                                  expected_credential=KEY, **kwargs)


def test_funded_cap_preserves_prior_scope_and_retains_unsettled_charge():
    _, receipt = _capture()
    auth = _build(receipt)
    assert auth["max_physical_attempts"] == 51 and auth["max_spend_units"] == "60"
    assert auth[budget.CHECKPOINT]["approved_increment_units"] == "35"
    assert auth[budget.CHECKPOINT]["previous_authorization_sha256"] == digest(BASE)
    for key in ("authorization_expires_unix", "methods", "qualification_sha256", "model_lock_sha256"):
        assert auth[key] == BASE[key]
    assert _build(receipt, max_increment=Decimal("20"))["max_spend_units"] == "45"
    with pytest.raises(ValueError, match="existing canonical worklist"):
        _build(receipt, extra_attempts=80)
    with pytest.raises(TransportStop, match="credit"):
        _build(_capture("25")[1])


def test_preparation_only_stages_files_and_respects_running_coordinator(tmp_path, monkeypatch):
    journal = tmp_path / "journal"
    once(journal / "paid_authorization.json", BASE)
    save = journal / "jobs" / "paid"
    once(save / "reservation.json", {"job_id": "paid", "reserved_units": "25"})
    once(save / "provider_reply.json", {"budget_charge_units": "25"})
    private_stage = tmp_path / "isolated"
    monkeypatch.setattr(funded, "mkdtemp", lambda **_kwargs: str(private_stage))
    monkeypatch.setattr(funded, "time", lambda: NOW)
    monkeypatch.setattr(funded.provider_balance, "capture_balance", lambda *_args, **_kwargs: _capture())
    args = SimpleNamespace(journal=journal, extra_attempts=50, max_increment=None,
                           authorization_reference="test authorized existing prepaid balance")
    with round_lock(journal / "coordinator"), pytest.raises(TransportStop, match="another worker"):
        funded.prepare(args)
    assert not private_stage.exists()
    result = funded.prepare(args)
    assert result["max_cumulative_units"] == "60"
    assert read(private_stage / "authorization.json")[budget.CHECKPOINT]["opening_booked_units"] == "25"
    assert read(journal / "paid_authorization.json") == BASE
    assert not (journal / "authorizations").exists() and not (journal / "balance_evidence").exists()


def test_automatic_refresh_pins_key_and_uses_digest_named_sidecars(tmp_path, monkeypatch):
    journal = tmp_path / "journal"
    report, prior = _capture()
    first = funded.publish_evidence(journal, report, prior)
    auth = _build(prior)
    assert auth[budget.CHECKPOINT]["balance_evidence_sha256"] == first
    monkeypatch.setattr(funded, "time", lambda: NOW)

    def refresh(units, *, expected_credential, journal):
        assert units == BASE["billing_units"] and expected_credential == KEY
        assert journal == tmp_path / "journal"
        return _capture("59")

    monkeypatch.setattr(funded.provider_balance, "capture_balance", refresh)
    with round_lock(journal):
        identifier, receipt = funded.refresh_locked(journal, auth)
    assert identifier != first and budget.load_balance_evidence(journal, identifier) == receipt
    assert budget.load_balance_evidence(journal, first) == prior
    bad_report = {**report, "observed_unix": NOW - 1}
    with pytest.raises(ValueError, match="captured provider report"):
        funded.publish_evidence(journal, bad_report, receipt)
