from contextlib import contextmanager
from dataclasses import asdict
import json
from time import time

import pytest

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import (
    ProviderReply, TransportFailure, TransportStop,
)

from . import live_light as route
from .controller import UnresolvedTransportError, controller_request
from .light_state import digest
from .test_controller import fixture_inputs, reply


CREDENTIAL = digest("mock credential")
ROUTE_LOCK = {"provider": "tremend", "requested_model": "gpt-6.2-sol", "served_model": "gpt-6.2-sol",
              "requested_reasoning_effort": "max", "reported_reasoning_effort": "max", "reported_model_version": None}


def scope_fixture(root, **changes):
    journal = root / "journal"
    journal.mkdir(mode=0o700, exist_ok=True)
    scope = root / "scope.json"
    auth = {"scope": route.SCOPE, "mode": "probe", "authorization_reference": "mock approval",
            "pricing_evidence": "mock only", "expires_unix": int(time()) + 1_000, "max_physical_attempts": 1,
            "max_spend_units": "0.2", "credential_binding_sha256": CREDENTIAL,
            "journal_path_sha256": digest(str(journal.resolve())),
            "tariff": {"uncached_input_per_million": "3.20", "cached_input_per_million": "0.16",
                       "output_per_million": "16.00", "cache_creation_input_per_million": "4.00"}}
    scope.write_text(json.dumps(auth | changes))
    scope.chmod(0o600)
    return journal, scope


class DummyPool:
    @contextmanager
    def attempt(self, request, config, *, pause):
        assert request["configuration"] == asdict(route.PROFILE)
        assert not pause()
        yield route.KEY_SLOT


@pytest.fixture
def mocked(monkeypatch):
    calls = []

    def balance(units, *, expected_credential):
        assert units == route.BILLING_UNITS and expected_credential == CREDENTIAL
        return {}, {"provider": "tremend", "key_slot": route.KEY_SLOT, "credential_binding_sha256": CREDENTIAL,
                    "billing_units": units, "observed_unix": int(time()), "available_balance_units": "1"}

    def remote(prepared, config, **kwargs):
        calls.append(prepared)
        assert prepared["payload"]["reasoning"] == {"effort": "max"}
        assert prepared["payload"]["model"] == "gpt-6.2-sol"
        assert prepared["payload"]["store"] is False and prepared["payload"]["stream"] is True
        assert prepared["payload"]["max_output_tokens"] == route.OUTPUT_LIMIT
        kwargs["model_lock"].write_text(json.dumps(ROUTE_LOCK))
        return ProviderReply(json.dumps(reply()), "mock-response", route.MODEL,
                             {"input_tokens": 700, "output_tokens": 400, "total_tokens": 1100})

    monkeypatch.setattr(route, "capture_balance", balance)
    monkeypatch.setattr(route, "_pool", lambda _: DummyPool())
    monkeypatch.setattr(route.provider, "call_responses", remote)
    return calls


def test_synthetic_probe_is_one_bounded_exact_route_and_idempotent(tmp_path, mocked):
    journal, scope = scope_fixture(tmp_path)
    result = route.run_probe(journal, scope)
    assert result["status"] == "PASS"
    assert result["identity"] == ROUTE_LOCK
    assert result["reserved_units"] == "0.151936"
    assert result["usage_estimate_excluding_cache_creation_units"] == "0.00864"
    assert route.run_probe(journal, scope) == result
    assert len(mocked) == 1
    features = json.loads(mocked[0]["payload"]["input"][-1]["content"])
    assert features == route._synthetic_state().features
    release = route._read(journal / "route_release.json")
    assert digest(release) == result["route_release_sha256"]
    another = tmp_path / "another"
    another.mkdir(mode=0o700)
    with pytest.raises(TransportStop, match="another journal"):
        route.run_probe(another, scope)
    assert len(mocked) == 1


def test_budget_refuses_request_before_sending(tmp_path, mocked):
    journal, scope = scope_fixture(tmp_path, max_spend_units="0.1")
    with pytest.raises(TransportStop, match="worst-case budget"):
        route.run_probe(journal, scope)
    assert not mocked


def test_unresolved_attempt_refuses_resend_and_records_reservation(tmp_path, mocked, monkeypatch):
    def interrupted(*args, **kwargs):
        mocked.append(args)
        raise TransportFailure("sse_missing_completion", ambiguous=True)

    monkeypatch.setattr(route.provider, "call_responses", interrupted)
    journal, scope = scope_fixture(tmp_path)
    for _ in range(2):
        with pytest.raises(UnresolvedTransportError):
            route.run_probe(journal, scope)
    assert len(mocked) == 1
    reservations = list(journal.glob("attempts/*/reservation.json"))
    assert len(reservations) == 1
    assert route._read(reservations[0].with_name("terminal.json"))["status"] == "PROVIDER_STOP"


def test_exact_model_and_effort_are_required(tmp_path, mocked, monkeypatch):
    remote = route.provider.call_responses

    def wrong_effort(*args, **kwargs):
        response = remote(*args, **kwargs)
        kwargs["model_lock"].write_text(json.dumps(ROUTE_LOCK | {"reported_reasoning_effort": "xhigh"}))
        return response

    monkeypatch.setattr(route.provider, "call_responses", wrong_effort)
    journal, scope = scope_fixture(tmp_path)
    with pytest.raises(TransportStop, match="exact Sol/max"):
        route.run_probe(journal, scope)
    assert not (journal / "route_release.json").exists()


def test_live_path_uses_canonical_roles_and_rejects_a_simulated_split():
    data = fixture_inputs()
    data.pop("roles")
    with pytest.raises(ValueError, match="unauthorized role"):
        route.admit_live_state(**data)


def test_probe_never_accepts_a_changed_request(tmp_path, mocked):
    journal, scope = scope_fixture(tmp_path)
    gateway = route._Gateway(journal, route.load_scope(scope))
    state = route._synthetic_state()
    request = controller_request(state) | {"instructions": "arbitrary prompt"}
    with pytest.raises(TransportStop, match="compact state"):
        route._BoundTransport(gateway, state).send(request, digest("attempt"))
    assert not mocked
