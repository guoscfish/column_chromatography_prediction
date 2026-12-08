from decimal import Decimal
from types import SimpleNamespace

import pytest

from research.scientific_active_learning_agent_20261207 import budget_amendments as budget, funded_continuation as funded
from research.scientific_active_learning_agent_20261207 import funding_renewal as renewal, gateway
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, once
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportStop


NOW = 1_797_000_000
KEY = budget.credential_binding("same-prepaid-account")
PRIOR = {"authorization_expires_unix": NOW - 60, "methods": {"H1": {"seeds": [157, 887], "rounds": 10}},
         "billing_units": "provider units", "qualification_sha256": "a" * 64, "model_lock_sha256": "b" * 64,
         "max_physical_attempts": 45, "max_spend_units": "72", budget.CHECKPOINT: {}}
ROWS = [{"job_id": "paid-native", "terminal": True, "budget_charge_units": "25"}]


def _proof(current=PRIOR, *, observed=NOW, platform=None):
    return {"format": "funded-42030-renewal-v1", "previous_authorization_sha256": digest(current),
            "user_approvals": renewal._APPROVALS, "gpu": renewal._GPU_EVIDENCE, "observed_unix": observed,
            "platform_cutoff_unix": platform, "operational_cutoff_unix": observed + 7200 if platform is None else platform}


def _balance():
    return {"provider": "tremend", "key_slot": "key_01", "credential_binding_sha256": KEY,
            "billing_units": PRIOR["billing_units"], "observed_unix": NOW, "available_balance_units": "100",
            "provider_report_sha256": "d" * 64, "verified_debits": {}}


def _build(proof, *, current=PRIOR, calls=44):
    return funded.build_amendment(current, ROWS, Decimal(25), _balance(), extra_attempts=calls,
                                  authorization_reference="approved renewal on existing prepaid balance",
                                  now=NOW, expected_credential=KEY, renewal=proof)


def test_successor_accepts_expired_predecessor_and_preserves_funding_and_methods():
    with pytest.raises(TransportStop, match="live authorization window"):
        _build(None)
    proof = _proof(platform=NOW + 4400)
    next_auth = _build(proof)
    assert next_auth["authorization_expires_unix"] == NOW + 4400
    assert next_auth["max_spend_units"] == "72" and next_auth["max_physical_attempts"] == 45
    assert next_auth["methods"] == PRIOR["methods"]
    assert next_auth[budget.CHECKPOINT][budget.RENEWAL] == digest(proof)
    assert PRIOR["authorization_expires_unix"] == NOW - 60
    with pytest.raises(ValueError, match="existing cumulative paid limits"):
        _build(proof, calls=45)


def test_stale_and_wrong_gpu_proof_fail_closed():
    with pytest.raises(ValueError, match="fresh proof"):
        _build(_proof(observed=NOW - budget.BALANCE_MAX_AGE_SECONDS - 1))
    bad = _proof()
    bad["gpu"] = {**bad["gpu"], "port": 42031}
    with pytest.raises(ValueError, match="exact 42030 GPU"):
        _build(bad)
    proof = _proof()
    with pytest.raises(ValueError, match="renewal proof"):
        renewal.require_runtime(proof, port=42030, gpu_uuid=renewal.GPU_UUID, deadline=NOW + 7200,
                                snapshot={"hardware_parity_sha256": "0" * 64})


def test_later_budget_update_retains_original_verified_runtime_without_moving_cutoff():
    proof = _proof()
    renewed = _build(proof)
    later = NOW + budget.BALANCE_MAX_AGE_SECONDS + 1
    next_auth = funded.build_amendment(
        renewed, ROWS, Decimal(25), {**_balance(), "observed_unix": later},
        extra_attempts=44, authorization_reference="prepaid budget refresh", now=later, expected_credential=KEY,
    )
    assert next_auth[budget.CHECKPOINT][budget.RENEWAL] == digest(proof)
    renewal.validate_link(proof, next_auth, renewed, now=later)
    with pytest.raises(ValueError, match="runtime and worklist unchanged"):
        renewal.validate_link(proof, {**next_auth, "authorization_expires_unix": NOW + 7300}, renewed, now=later)


def test_gateway_requires_digest_bound_renewal_at_binding(tmp_path, monkeypatch):
    prior = {**PRIOR, **dict.fromkeys(("scope", "model_context_tokens", "uncached_input_per_million",
                                      "cached_input_per_million", "cache_creation_input_per_million",
                                      "output_per_million"), "synthetic")}
    candidate = _build(_proof(prior), current=prior)
    monkeypatch.setattr(gateway, "_active_authorization", lambda _journal: (prior, 1))
    monkeypatch.setattr(gateway, "accounting", lambda _journal: (ROWS, Decimal(25)))
    monkeypatch.setattr(gateway, "time", lambda: NOW)
    missing = {**candidate, budget.CHECKPOINT: {key: value for key, value in candidate[budget.CHECKPOINT].items()
                                               if key != budget.RENEWAL}}
    with pytest.raises(TransportStop, match="explicit user and live GPU renewal"):
        gateway.bind_authorization(tmp_path, missing, extend=True, credential_binding=KEY)
    once(tmp_path / "authorization_renewals" / f"{digest(_proof(prior))}.json", _proof(prior))
    once(tmp_path / "balance_evidence" / f"{digest(_balance())}.json", _balance())
    gateway.bind_authorization(tmp_path, candidate, extend=True, credential_binding=KEY)
    assert (tmp_path / "authorizations" / "0002.json").is_file()


def test_capture_uses_trusted_ssh_fixed_remote_gpu_and_cutoff(monkeypatch, tmp_path):
    monkeypatch.setattr(renewal, "_verify_transcript", lambda path: path == tmp_path)
    monkeypatch.setattr(renewal, "time", lambda: NOW)
    reply = {k: v for k, v in renewal._GPU_EVIDENCE.items() if k not in ("host", "port", "gpu_index")}

    def probe(command, **kwargs):
        assert "42030" in command and renewal.relay.HOST in command
        assert kwargs["check"] and kwargs["timeout"] == 45
        return SimpleNamespace(stdout=dumps(reply))

    monkeypatch.setattr(renewal.subprocess, "run", probe)
    proof = renewal.capture(PRIOR, tmp_path, platform_cutoff=NOW + 3600)
    assert proof["operational_cutoff_unix"] == NOW + 3600 and proof["gpu"] == renewal._GPU_EVIDENCE
