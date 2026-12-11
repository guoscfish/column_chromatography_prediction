from contextlib import contextmanager
from time import time

import pytest

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import ProviderReply, TransportFailure, TransportStop

from . import live_scientific as route
from .test_live_light import CREDENTIAL, ROUTE_LOCK


def fixture(tmp_path, monkeypatch):
    journal = tmp_path / "journal"
    journal.mkdir(mode=0o700)
    stage = tmp_path / "staging.json"
    monkeypatch.setattr(route, "STAGING", stage)
    name = "lmabo-n-scientific-157-r3"
    request = tmp_path / name / "request.json"
    observed = [[f"O-{i:04d}"] for i in range(1, 430)]
    candidates = [[f"C-{i:04d}"] for i in range(430, 3331)]
    draft = {"seed": 157, "round": 3, "selection_count": 32, "observed_count": 429, "candidate_count": 2901,
             "memory": {"mode": "M2"}, "table_columns": {"observed": ["id"], "candidates": ["id"]},
             "molecules": {"M-0001": {"observed": observed, "candidates": candidates}},
             "initial_L333_scales_ml": {"V1": 1.0, "V2": 1.0}}
    monkeypatch.setattr(route.baseline_wire, "unpack_baseline_packet", lambda wire: wire)
    monkeypatch.setattr(route.baseline_wire, "pack_baseline_packet", lambda wire, **kwargs: wire)
    provenance = {"schema": route.SWITCH_SCHEMA, "last_scientific_feedback_interpretation": None,
                  "interpretation": "Synthetic", "numerical_observation_batches": [
        {"source_round": i, "policy": "Current-U Gradient-IVR", "observed_ids": [r[0] for r in observed[32*i:32*(i+1)]]}
        for i in range(3)]}
    wire = draft | {"acquisition_provenance": provenance}
    checksum = route.digest("template")
    messages = [{"role": "system", "content": route.science.PROMPT.read_text().strip()},
                {"role": "user", "content": route.dumps(wire)}]
    binding = {"seed": 157, "round": 3, "checkpoint_sha256": checksum, "split_sha256": checksum,
               "state_sha256": checksum, "display_packet_sha256": route.digest(draft),
               "packet_sha256": route.digest("pre-wire scientific packet"), "mapping_sha256": checksum,
               "prompt_sha256": route.digest(messages[0]["content"]), "base_messages_sha256": route.digest(messages),
               "schema_version": route.SWITCH_SCHEMA, "prompt_version": route.science.SCHEMA,
               "arm": "Task-D-LLM-proposal", "wire_packet_sha256": route.digest(wire),
               "switch_provenance_sha256": route.digest(provenance)}
    source = {"binding": binding, "messages": messages}
    primary = tmp_path / "private_request.json"
    route.once(primary, source)
    route.once(request, source | {"job_id": name, "kind": "formal", "attempt": 0})
    route.once(stage, {"states": [{"seed": 157, "request_file_sha256": route.file_digest(primary),
                    "source_checkpoint_sha256": checksum, "status": "STAGED_ONLY", "test_truth_access_count": 0}]})
    release = {"status": "PASS", "profile_sha256": route._profile_sha256(), "identity": ROUTE_LOCK,
               "credential_binding_sha256": CREDENTIAL, "probe_receipt_sha256": checksum,
               "probe_state_sha256": route._synthetic_state().state_sha256,
               "probe_request_sha256": route.digest(route.controller_request(route._synthetic_state()))}
    release_path = tmp_path / "route_release.json"
    route.once(release_path, release)
    auth = {"scope": route.SCOPE, "authorization_reference": "mock", "pricing_evidence": "mock",
            "expires_unix": int(time()) + 10000, "max_spend_units": "4.0", "max_physical_attempts": 2,
            "credential_binding_sha256": CREDENTIAL, "journal_path_sha256": route.digest(str(journal.resolve())),
            "route_release_sha256": route.digest(release), "staging_release_sha256": route.file_digest(stage),
            "pricing": {"fixed_per_physical_attempt_units": "1.5"}}
    scope = tmp_path / "authorization.json"
    route.once(scope, auth)
    return (journal, scope, release_path, request)


class Pool:
    @contextmanager
    def attempt(self, prepared, config, pause):
        assert config.requested_model == config.served_model == "gpt-6.2-sol"
        assert config.reasoning_effort == "max"
        assert config.max_output_tokens == 32768 and config.wire_mode == "responses_stream"
        assert not pause()
        yield route.KEY_SLOT


def fit_balance(auth):
    return {"provider": "tremend", "key_slot": route.KEY_SLOT, "billing_units": route.BILLING_UNITS,
            "credential_binding_sha256": auth["credential_binding_sha256"], "observed_unix": int(time()),
            "available_balance_units": "25.0"}


def test_primary_binding_and_physical_idempotence(tmp_path, monkeypatch):
    files = fixture(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(route, "_pool", lambda _: Pool())
    monkeypatch.setattr(route, "_fresh_balance", fit_balance)

    def remote(prepared, config, **options):
        calls.append(prepared)
        return ProviderReply("{}", "mock-response", route.MODEL,
                             {"input_tokens": 250000, "output_tokens": 12000, "total_tokens": 262000},
                             provider_request_id="mock-request")

    monkeypatch.setattr(route.old, "call_responses", remote)
    assert route.check(*files)["observed"] == 429
    result = route.dispatch(*files)
    assert result["status"] == "completed"
    assert route.dispatch(*files) == result
    assert len(calls) == 1
    assert route.read(files[-1].with_name("provider_reply.json"))["model_identity"] == ROUTE_LOCK
    with pytest.raises(TransportStop, match="reconcile original"):
        route._budget(files[0], route.load_scope(files[1]))


def test_packet_drift_and_ambiguous_transport_do_not_resend(tmp_path, monkeypatch):
    files = fixture(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(route, "_pool", lambda _: Pool())
    monkeypatch.setattr(route, "_fresh_balance", fit_balance)

    def remote(prepared, config, **options):
        calls.append(prepared)
        raise TransportFailure("sse_missing_completion", ambiguous=True)

    monkeypatch.setattr(route.old, "call_responses", remote)
    assert route.dispatch(*files)["status"] == "stopped"
    assert route.dispatch(*files)["status"] == "stopped"
    assert len(calls) == 1
    changed = route.read(files[-1])
    changed["messages"][0]["content"] += "drift"
    files[-1].write_text(route.dumps(changed))
    with pytest.raises(ValueError, match="frozen Scientific prompt"):
        route.dispatch(*files)


def test_reconcile_matches_exact_provider_debit(tmp_path, monkeypatch):
    files = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(route, "_pool", lambda _: Pool())
    monkeypatch.setattr(route, "_fresh_balance", fit_balance)
    monkeypatch.setattr(route, "_qualified_key_path", lambda: tmp_path / "fake-key")
    monkeypatch.setattr(route, "credential_binding", lambda _: CREDENTIAL)

    @contextmanager
    def fake_key(path):
        yield "fake"

    monkeypatch.setattr(route, "key_text", fake_key)

    def remote(prepared, config, **opts):
        opts["progress"]({"phase": "http_headers", "oneapi_request_id": "mock-request"})
        return ProviderReply("{}", "mock-response", route.MODEL,
                             {"input_tokens": 250000, "output_tokens": 12000, "total_tokens": 262000},
                             provider_request_id="mock-request")

    def log(*args, **kwargs):
        rows = [{"model_name": route.MODEL, "request_id": "mock-request", "type": 2, "quota": 4800},
                {"model_name": route.MODEL, "request_id": "sibling-request", "type": 2, "quota": 1000000}]
        return route.dumps({"success": True, "data": rows}).encode(), int(time())

    monkeypatch.setattr(route.old, "call_responses", remote)
    monkeypatch.setattr(route, "_get", log)
    route.dispatch(*files)
    result = route.reconcile(*files)
    assert result["status"] == "RECONCILED"
    assert [item["posted_units"] for item in result["debits"]] == ["0.0096"]


def test_repair_is_bound_to_original_reply_and_frozen_instruction(tmp_path, monkeypatch):
    journal, scope, release, path = fixture(tmp_path, monkeypatch)
    primary = route.read(path)
    saved = journal / "jobs" / primary["job_id"]
    route.once(saved / "eit_request.json", primary)
    response = saved / "provider_reply.json"
    primary_sha = route.file_digest(path)
    route.once(response, {"status": "completed", "request_sha256": primary_sha, "text": "{}"})
    repair = {"mode": "full_replan", "errors": [{"code": "format_error", "path": "", "detail": "mock"}]}
    instruction, _ = route.science.baseline.repair_message(repair)
    binding = primary["binding"] | {"repair_id": route.digest({"binding": primary["binding"], "scope": repair})[:20],
                                   "repair_scope_sha256": route.digest(repair), "primary_request_sha256": primary_sha}
    name = primary["job_id"] + "-repair"
    dest = path.parent.with_name(name) / "request.json"
    job = primary | {"job_id": name, "attempt": 1, "binding": binding,
                     "messages": primary["messages"] + [{"role": "user", "content": instruction + "\n" + route.dumps(repair)}]}
    route.once(dest, job)
    ready = {"job_id": name, "request_sha256": route.file_digest(dest), "seed": 157, "round": 3,
             "test_truth_access_count": 0, "approved_repair_scope_sha256": route.digest(repair),
             "previous_reply_file_sha256": route.file_digest(response), "previous_request_sha256": primary_sha}
    route.once(dest.with_name("ready.json"), ready)
    assert route.check(journal, scope, release, dest)["status"] == "CHECKED"
    job["messages"][-1]["content"] = "arbitrary instruction\n" + route.dumps(repair)
    dest.write_text(route.dumps(job, sort_keys=True))
    dest.with_name("ready.json").write_text(route.dumps(ready | {"request_sha256": route.file_digest(dest)}))
    with pytest.raises(TransportStop, match="instruction or repair ID"):
        route.check(journal, scope, release, dest)


def test_successor_has_exact_observed_suffix_and_feedback(tmp_path, monkeypatch):
    _, _, _, path = fixture(tmp_path, monkeypatch)
    previous = route.read(path)
    new_wire = route.json.loads(previous["messages"][1]["content"])
    group = new_wire["molecules"]["M-0001"]
    new_aliases = ["O-" + row[0][2:] for row in group["candidates"][:32]]
    group["observed"].extend([alias] for alias in new_aliases)
    del group["candidates"][:32]
    new_wire.update(round=4, observed_count=461, candidate_count=2869)
    new_wire["memory"]["latest_feedback_ids"] = new_aliases
    next_job = previous | {"messages": [previous["messages"][0], {"role": "user", "content": route.dumps(new_wire)}]}
    route._check_successor(next_job, previous)
    new_aliases[-1] = "O-0001"
    next_job["messages"][1]["content"] = route.dumps(new_wire)
    with pytest.raises(TransportStop, match="one B32 reveal"):
        route._check_successor(next_job, previous)
