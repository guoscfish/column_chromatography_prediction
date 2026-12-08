from decimal import Decimal

import pytest

from research.scientific_active_learning_agent_20261207 import gateway, recovered_gateway as recovered
from research.scientific_active_learning_agent_20261207.budget_amendments import credential_binding
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import once
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import round_lock


def test_recovered_key_is_pinned_when_the_physical_send_lock_is_held(tmp_path, monkeypatch):
    journal = tmp_path / "journal"
    key = tmp_path / "test-key"
    key.write_text("qualified-test-key")
    key.chmod(0o600)
    once(journal / recovered.MARKER, {})
    expected = credential_binding("qualified-test-key")
    monkeypatch.setattr(recovered, "load", lambda _journal: ({"credential_binding_sha256": expected}, {}))
    with round_lock(journal):
        recovered.require_credential(journal, key)
        key.write_text("different-test-key")
        with pytest.raises(recovered.CredentialUnavailable, match="verified recovered prepaid account"):
            recovered.require_credential(journal, key)
        with pytest.raises(recovered.CredentialUnavailable, match="no configured key_01"):
            recovered.require_credential(journal, None)
    assert not (journal / "jobs").exists()


def test_archive_preserves_prior_physical_count_and_reservation_floor(tmp_path, monkeypatch):
    once(tmp_path / recovered.MARKER, {})
    arch = {"job_id": recovered.UNRETAINED, "terminal": True, "budget_charge_units": "4.991456"}
    now = {"job_id": "live-next-job", "terminal": True, "budget_charge_units": "2"}
    monkeypatch.setattr(recovered, "rows", lambda _journal: [arch])
    monkeypatch.setattr(gateway, "_live_accounting", lambda _journal: ([now], Decimal(2)))
    monkeypatch.setattr(gateway, "_live_worst_reservation", lambda *_args: Decimal("4.844288"))
    assert gateway.accounting(tmp_path) == ([now, arch], Decimal("6.991456"))
    assert gateway.worst_observed_reservation(tmp_path, {}, None) == Decimal("4.991456")
