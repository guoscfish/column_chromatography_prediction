"""Offline coverage of the physical-debit gate across transport recovery."""
import json
from types import SimpleNamespace

import pytest

from research.lmabo_adaptive_acquisition_20261209 import followthrough_scientific as workflow

JOB = "lmabo-n-scientific-157-r3"
RECOVERY = JOB + "-transport-recovery"


@pytest.fixture
def prepared(tmp_path):
    args = SimpleNamespace(journal=tmp_path / "journal", scope=None, route_release=None)
    request = tmp_path / "outbox" / JOB / "request.json"
    for name, status in ((JOB, "stopped"), (RECOVERY, "completed")):
        folder = args.journal / "jobs" / name
        folder.mkdir(parents=True)
        (folder / "reservation.json").write_text("{}")
        (folder / "attempt_reply.json").write_text(json.dumps({"status": status}))
    return args, request


def ledger(*paid):
    return {"status": "RECONCILED", "debits": [{"physical_job_id": name} for name in paid]}


def test_original_debit_does_not_clear_recovery_hold(prepared, monkeypatch):
    args, request = prepared
    replies = iter([ledger(JOB), ledger(JOB, RECOVERY)])
    waited = []
    monkeypatch.setattr(workflow.api, "reconcile", lambda *unused: next(replies))
    monkeypatch.setattr(workflow.time, "sleep", waited.append)
    assert workflow.billing(args, request) == ledger(JOB, RECOVERY)
    assert waited == [15]


def test_unposted_recovery_remains_identifiable_after_polling(prepared, monkeypatch):
    monkeypatch.setattr(workflow.api, "reconcile", lambda *unused: ledger(JOB))
    monkeypatch.setattr(workflow.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match=f"pending for {RECOVERY}$"):
        workflow.billing(*prepared)


def test_provably_retryable_unsent_attempt_can_retain_its_hold(prepared, monkeypatch):
    args, request = prepared
    attempt = args.journal / "jobs" / JOB / "attempt_reply.json"
    attempt.write_text(json.dumps({"status": "stopped", "safe_retry": True, "ambiguous": False}))
    monkeypatch.setattr(workflow.api, "reconcile", lambda *unused: ledger(RECOVERY))
    monkeypatch.setattr(workflow.time, "sleep", lambda _: pytest.fail("the actual request is already posted"))
    assert workflow.billing(args, request) == ledger(RECOVERY)
