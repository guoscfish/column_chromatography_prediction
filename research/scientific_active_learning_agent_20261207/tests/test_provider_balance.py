from contextlib import contextmanager
from email.message import Message
from hashlib import sha256
import json
import stat
from types import SimpleNamespace

import pytest

from research.scientific_active_learning_agent_20261207 import budget_amendments, provider_balance as balance
from research.scientific_active_learning_agent_20261207 import provider_debits as debits
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, once, read


NOW = 1_797_000_000
UNITS = "test provider units"
SECRET = "synthetic-key-for-readonly-check"


def _body(**changes):
    data = {
        "object": "token_usage", "name": "private-token-name", "unlimited_quota": True,
        "total_available": 0, "expires_at": 0,
        "user_quota": {"total_available": 22_658_910, "total_used": 650_000},
        **changes,
    }
    return json.dumps({"code": True, "data": data}).encode()


def test_balance_uses_exact_account_quota_and_token_ceiling():
    raw = _body()
    report, amount = balance._decode_balance(raw, NOW)
    assert amount == "45.31782"
    assert report["response_body_sha256"] == sha256(raw).hexdigest()
    assert report["account_total_used"] == 650_000
    assert "private-token-name" not in json.dumps(report)
    raw = _body(unlimited_quota=False, total_available=10_000)
    assert balance._decode_balance(raw, NOW)[1] == "0.02"
    assert balance._decode_balance(_body(total_available=-42), NOW)[1] == amount


@pytest.mark.parametrize("changes", [
    {"expires_at": NOW + budget_amendments.BALANCE_MAX_AGE_SECONDS},
    {"expires_at": None},
    {"user_quota": None},
    {"user_quota": {"total_available": 500, "total_used": True}},
    {"unlimited_quota": 1},
    {"unlimited_quota": False, "total_available": -2},
])
def test_expired_or_ambiguous_quota_cannot_back_a_receipt(changes):
    with pytest.raises(ValueError):
        balance._decode_balance(_body(**changes), NOW)


def test_capture_has_fixed_get_and_private_immutable_outputs(monkeypatch, tmp_path):
    key = tmp_path / "qualified_key"
    key.write_text(SECRET)
    key.chmod(0o600)
    monkeypatch.setattr(balance, "load_pool", lambda _path: SimpleNamespace(keys={"key_01": key}))
    monkeypatch.setattr(balance, "time", lambda: NOW)

    @contextmanager
    def open_test(request, *, timeout):
        assert request.get_method() == "GET" and request.full_url == balance.BALANCE_URL
        assert request.get_header("Authorization") == f"Bearer {SECRET}"
        assert timeout == 15
        headers = Message()
        headers["Content-Type"] = "application/json; charset=utf-8"
        yield SimpleNamespace(geturl=lambda: request.full_url, status=200, headers=headers,
                              read=lambda size: _body()[:size])

    def opener(proxy, redirect):
        assert not proxy.proxies and isinstance(redirect, balance.NoRedirect)
        assert redirect.redirect_request(None, None, 302, None, None, "https://elsewhere.invalid") is None
        return SimpleNamespace(open=open_test)

    monkeypatch.setattr(balance, "build_opener", opener)
    identifier = budget_amendments.credential_binding(SECRET)
    report, receipt = balance.capture_balance(UNITS, expected_credential=identifier)
    assert receipt["credential_binding_sha256"] == identifier
    assert receipt["provider_report_sha256"] == digest(report)
    assert receipt["verified_debits"] == {}
    assert SECRET not in json.dumps([report, receipt])
    with pytest.raises(PermissionError, match="expected credential"):
        balance.capture_balance(UNITS, expected_credential="0" * 64)

    directory = tmp_path / "isolated_capture"
    directory.mkdir(mode=0o700)
    monkeypatch.setattr(balance, "mkdtemp", lambda **_kwargs: str(directory))
    report_path, receipt_path = balance.write_private_capture(report, receipt)
    assert receipt_path == directory / f"{digest(receipt)}.json"
    assert read(report_path) == report and read(receipt_path) == receipt
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in (report_path, receipt_path))


def test_debits_require_unique_consume_row_and_exact_immutable_header_lineage(tmp_path):
    job = "agent-formal-P1-157-r0-submit"
    destination = tmp_path / "jobs" / job
    request_hash = "a" * 64
    once(destination / "reservation.json", {"job_id": job, "request_sha256": request_hash, "credential_slot": "key_01"})
    once(destination / "http_headers.json", {"http_status": 200, "provider_request_id": "tremend-request",
                                              "oneapi_request_id": "tremend-request", "upstream_request_id": "upstream-request"})
    once(destination / "provider_reply.json", {"job_id": job, "request_sha256": request_hash, "key_slot": "key_01",
                                                "provider_request_id": "tremend-request", "status": "stopped"})
    requests = debits.local_requests(tmp_path)
    row = {"request_id": "tremend-request", "upstream_request_id": "upstream-request", "type": 2,
           "created_at": NOW - 1, "quota": 49_700, "username": "private account name"}
    envelope = {"success": True, "data": [row, {**row, "request_id": "another-request"}]}
    matched = debits.match_debits(envelope, requests, "b" * 64, NOW)
    assert matched[job]["posted_units"] == "0.0994"
    assert matched[job]["request_sha256"] == request_hash and "username" not in matched[job]
    for ambiguous in ([row, row], [row, {**row, "type": 6}], [{**row, "upstream_request_id": "foreign"}],
                      [{**row, "quota": -2}], [{**row, "type": 5}]):
        assert debits.match_debits({"success": True, "data": ambiguous}, requests, "b" * 64, NOW) == {}
    assert debits.match_debits(envelope, {"tremend-request": [requests["tremend-request"][0]] * 2}, "b" * 64, NOW) == {}


def test_wallet_delta_independently_reconciles_reported_debit(tmp_path):
    matched = {"test-job": {"quota": 1250}}
    assert not debits.reconcile_wallet(tmp_path, 750, matched)["reconciled"]
    once(tmp_path / "paid_authorization.json", {
        "balance_evidence": "Same-host /api/usage/token/ returned 2000 available account quota; "
                            "/api/status returned 500000 raw units per provider unit",
        "available_balance_units": "0.004",
    })
    assert debits.reconcile_wallet(tmp_path, 750, matched)["reconciled"]
    assert not debits.reconcile_wallet(tmp_path, 751, matched)["reconciled"]
