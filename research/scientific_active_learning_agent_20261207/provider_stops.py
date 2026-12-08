"""Preserve ambiguous requests while isolating a verified, job-specific timeout."""

from datetime import datetime
from decimal import Decimal
from time import time

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, file_digest, once, read

from . import budget_amendments as budget
from .provider_jobs import KEY_SLOT, REASONING_EFFORT, SERVED_MODEL, WIRE_MODE, job_identity


_EVIDENCE_FILES = ("provider_reply.json", "reservation.json", "dispatched_request.json",
                   "request_dispatched.json", "http_headers.json", "sse_created.json")
_ROUTE_EVIDENCE = (_EVIDENCE_FILES[:-1] + ("sse_terminal.json", "raw_provider_response.json",
                                         "raw_provider_receipt.json"))
_OMITTED_IDENTITY_EVIDENCE = ("sse_created.json", "transport_completed.json")
_TERMINAL_STREAM_FILES = ("sse_terminal.json", "raw_provider_response.json", "raw_provider_receipt.json")
_TIMEOUT = "retain_charge_and_block_same_cell"
_REQUALIFIED = "requalify_route_and_block_wrong_effort_cell"
_REQUALIFIED_OMITTED = "requalify_route_and_block_omitted_identity_cell"
_ROUTE_RELEASES = {_REQUALIFIED, _REQUALIFIED_OMITTED}
_OMITTED_IDENTITY_JOB = "agent-formal-P1-6101-r1-plan"
_OMITTED_IDENTITY_PROBE = "agent-formal-P1-12203-r1-plan"
_OMITTED_IDENTITY_PROBE_SHA = "331cbc475b3024577a02b9c6b7e887840fcdf96498dbee23396a6016050c086d"
_MODEL_MISMATCH = "served_model_mismatch"
_EFFORT_MISMATCH = "served_reasoning_effort_mismatch"
_MISSING_COMPLETION = "sse_missing_completion"
_NO_TERMINAL_ERRORS = {"timeout", _MISSING_COMPLETION}


def _stops(journal):
    legacy = journal / "provider_stop.json"
    return ([legacy] if legacy.is_file() else []) + sorted((journal / "provider_stops").glob("*.json"))


def _disposition(journal, stop_path):
    stop = read(stop_path)
    identity = job_identity(stop["job_id"])
    path = journal / "provider_stop_dispositions" / f"{identity.name}.json"
    if not path.is_file():
        return None
    record = read(path)
    expected_files = {"provider_model_lock.json"}
    if record.get("disposition") == _TIMEOUT and record.get("lookup_http_status") == 404:
        if (stop.get("provider_error") not in _NO_TERMINAL_ERRORS
                or record.get("provider_error", "timeout") != stop["provider_error"]):
            raise ValueError("no-terminal disposition does not bind the original failure class")
        if stop["provider_error"] == _MISSING_COMPLETION and any(
            (journal / "jobs" / identity.name / filename).exists()
            for filename in (*_TERMINAL_STREAM_FILES, "transport_completed.json")
        ):
            raise ValueError("the isolated missing completion now has contrary terminal evidence")
        expected_files.update(f"jobs/{identity.name}/{part}" for part in _EVIDENCE_FILES)
    elif record.get("disposition") in _ROUTE_RELEASES:
        probe = job_identity(record["qualified_job_id"])
        expected_files.update(f"jobs/{name}/{part}" for name in (identity.name, probe.name)
                              for part in _ROUTE_EVIDENCE)
        if record["disposition"] == _REQUALIFIED_OMITTED:
            if (identity.name != _OMITTED_IDENTITY_JOB or stop.get("provider_error") != _MODEL_MISMATCH
                    or record.get("provider_error") != _MODEL_MISMATCH or probe.name != _OMITTED_IDENTITY_PROBE):
                raise ValueError("route release does not bind the exact omitted-identity stop")
            expected_files.update(f"jobs/{identity.name}/{part}" for part in _OMITTED_IDENTITY_EVIDENCE)
            funding_ids = (record.get("opening_funding_sha256"), record.get("probe_funding_sha256"))
            if not all(budget._is_hash(identifier) for identifier in funding_ids):
                raise ValueError("omitted-identity route release does not bind the funded probe")
            expected_files.update(f"balance_evidence/{identifier}.json" for identifier in funding_ids)
        elif stop.get("provider_error") != _EFFORT_MISMATCH:
            raise ValueError("route release does not bind the wrong-effort stop")
        expected_files.add(f"route_probes/{identity.name}.json")
        binding = read(journal / "route_probes" / f"{identity.name}.json")
        if record["disposition"] == _REQUALIFIED_OMITTED and (
            binding.get("request_sha256") != _OMITTED_IDENTITY_PROBE_SHA
            or binding.get("opening_funding_sha256") != record["opening_funding_sha256"]
            or read(journal / "jobs" / probe.name / "reservation.json").get("balance_evidence_sha256")
            != record["probe_funding_sha256"]
        ):
            raise ValueError("omitted-identity release no longer binds its exact funded probe")
        if (record["credential_pool"] != route_probe_pool(identity.name) or binding.get("job_id") != probe.name
                or record["qualified_reply_sha256"] !=
                record["evidence_sha256"].get(f"jobs/{probe.name}/provider_reply.json")):
            raise ValueError("route release refers to another credential pool or qualification")
    else:
        raise ValueError("unknown provider-stop disposition")
    if (record["job_id"] != identity.name or record["stop_sha256"] != file_digest(stop_path)
            or record["cell"] != [identity.method, identity.seed, identity.round]
            or record["evidence_sha256"].keys() != expected_files
            or any(file_digest(journal / filename) != sha for filename, sha in record["evidence_sha256"].items())):
        raise ValueError("provider-stop disposition no longer binds its original transport evidence")
    return record


def active_provider_stop(journal):
    for path in _stops(journal):
        if _disposition(journal, path) is None:
            return read(path)
    return None


def isolated_cells(journal):
    from .recovered_gateway import isolated

    return isolated(journal) + [record for path in _stops(journal) if (record := _disposition(journal, path)) is not None]


def isolated_timeouts(journal):
    from .recovered_gateway import ISOLATED

    return [record for record in isolated_cells(journal) if record["disposition"] in (_TIMEOUT, ISOLATED)]


def same_cell_isolated(journal, identity):
    cell = (identity.method, identity.seed, identity.round)
    return any(cell == tuple(record["cell"]) for record in isolated_cells(journal))


def record_stop(journal, stop):
    paths = _stops(journal)
    for old in paths:
        if read(old)["job_id"] == stop["job_id"]:
            once(old, stop)
            return
    path = (journal / "provider_stops" / f"{stop['job_id']}.json" if paths
            else journal / "provider_stop.json")
    once(path, stop)


def route_probe_pool(name):
    return f"credential_pool_requalify_{job_identity(name).name}"


def released_credential_pool(journal):
    releases = [record for record in isolated_cells(journal) if record["disposition"] in _ROUTE_RELEASES]
    return (max(releases, key=lambda record: record["qualified_reserved_at_utc"])["credential_pool"]
            if releases else "credential_pool")


def _wire_evidence(journal, name, *, omitted_identity=False):
    root = journal / "jobs" / name
    reply, reserve, dispatched, sent, headers, terminal, raw, metadata = (
        read(root / filename) for filename in _ROUTE_EVIDENCE
    )
    lock = read(journal / "provider_model_lock.json")
    effort = metadata.get("reported_reasoning_effort")
    provider_id = metadata.get("provider_request_id")
    response_id = raw.get("id")
    payload = dispatched["payload"]
    requested = lock.get("requested_model")
    observed_model = None if omitted_identity else SERVED_MODEL
    if (lock.get("served_model") != SERVED_MODEL or lock.get("reported_reasoning_effort") != REASONING_EFFORT
            or reply.get("job_id") != name or reserve.get("job_id") != name
            or reply["request_sha256"] != reserve["request_sha256"]
            or (reply.get("wire_mode"), reply.get("key_slot")) != (WIRE_MODE, KEY_SLOT)
            or (reserve.get("wire_mode"), reserve.get("credential_slot")) != (WIRE_MODE, KEY_SLOT)
            or dispatched["binding"].get("study_job_id") != name
            or not provider_id or not response_id
            or any(event.get("client_request_id") != dispatched["request_id"] for event in (sent, headers, terminal))
            or headers.get("http_status") != 200
            or any(value.get("provider_request_id") != provider_id for value in (headers, terminal, reply))
            or reply.get("response_id") != response_id or terminal.get("response_id") != response_id
            or terminal.get("event_type") != "response.completed"
            or raw.get("status") != "completed"
            or any(value.get("model") != observed_model for value in (reply, terminal, raw))
            or (raw.get("reasoning") or {}).get("effort") != effort or terminal.get("reported_reasoning_effort") != effort
            or metadata.get("raw_response_sha256") != digest(raw)
            or payload.get("model") != requested or payload.get("reasoning") != {"effort": REASONING_EFFORT}
            or payload.get("store") is not False or payload.get("stream") is not True
            or dispatched["payload_sha256"] != digest(payload)):
        raise ValueError("terminal route evidence does not bind the frozen request and model receipt")
    return reply, reserve, terminal, raw, metadata, lock


def _confirm_omitted_identity(journal, name, reply, terminal, raw, metadata):
    root = journal / "jobs" / name
    created, transport = (read(root / filename) for filename in _OMITTED_IDENTITY_EVIDENCE)
    if ("model" in raw or "reasoning" in raw or metadata.get("reported_reasoning_effort") is not None
            or metadata.get("model_version") is not None or reply.get("text") or reply.get("usage")
            or created.get("event_type") != "response.created" or created.get("response_status") != "in_progress"
            or created.get("model") is not None or created.get("reported_reasoning_effort") is not None
            or created.get("response_id") != raw.get("id") or created.get("provider_request_id") != reply.get("provider_request_id")
            or transport.get("phase") != "transport_completed"
            or not reply.get("client_request_id")
            or any(value.get("client_request_id") != reply["client_request_id"] for value in (created, terminal, transport))):
        raise ValueError("the stopped stream does not establish the exact completed omitted-identity incident")
    keys = ("input_tokens", "output_tokens", "total_tokens")
    usage = raw.get("usage") or {}
    counts = [usage.get(key) for key in keys]
    if (any(type(count) is not int or count < 0 for count in counts) or counts[0] + counts[1] != counts[2]
            or any(terminal.get(key) != count or (transport.get("usage") or {}).get(key) != count
                   for key, count in zip(keys, counts))):
        raise ValueError("completed omitted-identity usage is inconsistent across terminal evidence")


def _route_stop(journal, name):
    identity = job_identity(name)
    matches = [path for path in _stops(journal) if read(path)["job_id"] == name]
    if len(matches) != 1:
        raise ValueError("exactly one immutable route stop is required")
    path = matches[0]
    stop = read(path)
    drift = stop.get("provider_error")
    omitted_identity = (name, drift) == (_OMITTED_IDENTITY_JOB, _MODEL_MISMATCH)
    if drift != _EFFORT_MISMATCH and not omitted_identity:
        raise ValueError("this identity stop requires a separately validated recovery procedure")
    reply, reserve, terminal, raw, metadata, _ = _wire_evidence(journal, name, omitted_identity=omitted_identity)
    if ((stop["status"], stop.get("provider_error"), stop.get("ambiguous")) != ("stopped", drift, False)
            or (reply["status"], reply.get("error"), reply.get("ambiguous")) != ("stopped", drift, False)
            or stop["request_sha256"] != reserve["request_sha256"]
            or Decimal(reply["budget_charge_units"]) < Decimal(reserve["reserved_units"])):
        raise ValueError("active incident is not a reserve-backed completed identity stop")
    if omitted_identity:
        _confirm_omitted_identity(journal, name, reply, terminal, raw, metadata)
    elif not metadata["reported_reasoning_effort"] or metadata["reported_reasoning_effort"] == REASONING_EFFORT:
        raise ValueError("active incident does not establish a completed wrong-effort response")
    return identity, path, stop, reply, reserve


def bind_route_probe(journal, name, probe_name, request_sha, auth, max_output_tokens):
    """Arm only one already-staged, independent primary plan for this route incident."""
    identity, stop_path, stop, _, _ = _route_stop(journal, name)
    probe = job_identity(probe_name)
    if (probe.phase != "plan" or probe.suffix is not None
            or (probe.method, probe.seed, probe.round) == (identity.method, identity.seed, identity.round)
            or same_cell_isolated(journal, probe)):
        raise ValueError("route qualification needs an independent, unisolated primary plan")
    opening_funding = None
    if stop["provider_error"] == _MODEL_MISMATCH:
        opening_funding = auth.get(budget.CHECKPOINT, {}).get("balance_evidence_sha256")
        if ((probe.name, request_sha) != (_OMITTED_IDENTITY_PROBE, _OMITTED_IDENTITY_PROBE_SHA)
                or not budget._is_hash(opening_funding)):
            raise ValueError("the omitted-identity stop requires its exact registered independent funded probe")
    if active_provider_stop(journal) != stop:
        raise ValueError("qualification must address the active route incident")
    path = journal / "route_probes" / f"{name}.json"
    saved = journal / "jobs" / probe_name
    if not path.is_file() and any((saved / filename).is_file() for filename in ("reservation.json", "provider_reply.json")):
        raise ValueError("an already-paid job cannot serve as a new route probe")
    binding = {"stopped_job_id": name, "stop_sha256": file_digest(stop_path), "job_id": probe_name,
               "request_sha256": request_sha, "authorization_sha256": digest(auth),
               "model_context_tokens": auth["model_context_tokens"], "max_output_tokens": max_output_tokens,
               "credential_pool": route_probe_pool(name)}
    if opening_funding is not None:
        binding["opening_funding_sha256"] = opening_funding
    once(path, binding)
    return binding


def release_route_probe(journal, binding):
    """Keep all original receipts and restore only the proven same-key, same-lock route."""
    name, probe_name = binding["stopped_job_id"], binding["job_id"]
    identity, stop_path, stop, rejected, original_reserve = _route_stop(journal, name)
    plan_path = journal / "route_probes" / f"{name}.json"
    if (binding != read(plan_path) or binding["stop_sha256"] != file_digest(stop_path)
            or active_provider_stop(journal) != stop):
        raise ValueError("route probe no longer binds the active stop")
    reply, reserve, terminal, raw, metadata, lock = _wire_evidence(journal, probe_name)
    allowed = ("input_tokens", "output_tokens", "total_tokens")
    usage = reply.get("usage", {})
    counts = [usage.get(key) for key in allowed]
    if (reply["status"] != "completed" or not reply.get("text", "").strip()
            or reply.get("model_identity") != lock or metadata.get("reported_reasoning_effort") != REASONING_EFFORT
            or metadata.get("model_version") != lock.get("reported_model_version")
            or reserve["request_sha256"] != binding["request_sha256"]
            or reserve["authorization_sha256"] != binding["authorization_sha256"]
            or datetime.fromisoformat(reserve["reserved_at_utc"]) <= datetime.fromisoformat(original_reserve["reserved_at_utc"])
            or any(type(count) is not int or count < 0 for count in counts)
            or counts[0] + counts[1] != counts[2]
            or counts[0] > binding["model_context_tokens"] or counts[1] > binding["max_output_tokens"]
            or any(terminal.get(key) != value or raw["usage"].get(key) != value for key, value in zip(allowed, counts))):
        raise ValueError("route probe lacks an independent complete under-cap Astra/xhigh receipt")
    paths = [journal / "provider_model_lock.json", plan_path]
    paths += [journal / "jobs" / job / key for job in (name, probe_name) for key in _ROUTE_EVIDENCE]
    omitted_identity = stop["provider_error"] == _MODEL_MISMATCH
    if omitted_identity:
        paths += [journal / "jobs" / name / key for key in _OMITTED_IDENTITY_EVIDENCE]
        opening_sha = binding.get("opening_funding_sha256")
        probe_funding_sha = reserve.get("balance_evidence_sha256")
        opening = budget.load_balance_evidence(journal, opening_sha)
        fresh = budget.load_balance_evidence(journal, probe_funding_sha)
        checked_at = datetime.fromisoformat(reserve["reserved_at_utc"]).timestamp()
        if (not budget._is_hash(fresh.get("credential_binding_sha256"))
                or fresh["credential_binding_sha256"] != opening.get("credential_binding_sha256")
                or type(fresh.get("observed_unix")) is not int
                or not 0 <= checked_at - fresh["observed_unix"] <= budget.BALANCE_MAX_AGE_SECONDS):
            raise ValueError("the positive probe lacks fresh funding from the same qualified account")
        paths += [journal / "balance_evidence" / f"{sha}.json" for sha in (opening_sha, probe_funding_sha)]
    record = {
        "job_id": name, "cell": [identity.method, identity.seed, identity.round], "stop_sha256": file_digest(stop_path),
        "disposition": _REQUALIFIED_OMITTED if omitted_identity else _REQUALIFIED,
        "budget_charge_units": rejected["budget_charge_units"],
        "qualified_job_id": probe_name, "qualified_reserved_at_utc": reserve["reserved_at_utc"],
        "qualified_reply_sha256": file_digest(journal / "jobs" / probe_name / "provider_reply.json"),
        "credential_pool": binding["credential_pool"],
        "evidence_sha256": {str(path.relative_to(journal)): file_digest(path) for path in paths},
    }
    if omitted_identity:
        record.update(provider_error=_MODEL_MISMATCH, opening_funding_sha256=opening_sha,
                      probe_funding_sha256=probe_funding_sha)
    once(journal / "provider_stop_dispositions" / f"{name}.json", record)
    return record


def exact_replay_source(journal, name):
    """Only the definitive wrong-effort A1 final can use the one-time exact replay."""
    if name != "a1-adaptive-157-r0-final":
        raise ValueError("exact replay is scoped to the definitive A1 seed 157 final incident")
    _, stop_path, _, original, reservation = _route_stop(journal, name)
    disposition = _disposition(journal, stop_path)
    if not disposition or disposition["disposition"] != _REQUALIFIED:
        raise ValueError("the original A1 final requires a later positive route qualification")
    return original, reservation, disposition


def isolate_timeout(journal, name, *, lookup_status, available_units, remaining_cap):
    """Record a same-route 404 for a qualified stream with no terminal response."""
    identity = job_identity(name)
    matches = [path for path in _stops(journal) if read(path)["job_id"] == name]
    if len(matches) != 1:
        raise ValueError("exactly one immutable stop is required")
    path = matches[0]
    stop = read(path)
    error = stop.get("provider_error")
    if (stop.get("status"), stop.get("ambiguous")) != ("stopped", True) or error not in _NO_TERMINAL_ERRORS:
        raise ValueError("only an ambiguous stream with no terminal response can be isolated by this procedure")
    if lookup_status != 404 or not available_units.is_finite() or available_units < remaining_cap:
        raise ValueError("the response lookup and current account must support independent continuation")
    prior = _disposition(journal, path)
    if prior is not None:
        return prior

    root = journal / "jobs" / identity.name
    terminal, reservation, dispatched, sent, headers, created = (read(root / filename) for filename in _EVIDENCE_FILES)
    lock_path = journal / "provider_model_lock.json"
    lock = read(lock_path)
    identifier = dispatched["request_id"]
    payload = dispatched["payload"]
    missing_completion = error == _MISSING_COMPLETION
    if missing_completion and (
        (root / "transport_completed.json").exists()
        or any(terminal.get(key) for key in ("response_id", "text", "usage", "sse_terminal"))
        or (reservation.get("wire_mode"), reservation.get("credential_slot")) != (WIRE_MODE, KEY_SLOT)
        or (lock.get("served_model"), lock.get("reported_reasoning_effort")) != (SERVED_MODEL, REASONING_EFFORT)
        or not lock.get("requested_model") or payload.get("model") != lock["requested_model"]
        or payload.get("reasoning") != {"effort": REASONING_EFFORT}
    ):
        raise ValueError("the missing completion lacks precise no-terminal transport and billing lineage")
    if (any((root / filename).exists() for filename in _TERMINAL_STREAM_FILES)
            or (terminal.get("job_id"), terminal.get("request_sha256"), terminal.get("status"),
                terminal.get("error"), terminal.get("ambiguous"), terminal.get("wire_mode"), terminal.get("key_slot")) !=
               (name, stop["request_sha256"], "stopped", error, True, WIRE_MODE, KEY_SLOT)
            or reservation.get("job_id") != name or reservation.get("request_sha256") != stop["request_sha256"]
            or terminal["budget_charge_units"] != reservation["reserved_units"]
            or any(record.get("client_request_id") != identifier for record in (terminal, sent, headers, created))
            or headers.get("http_status") != 200 or not headers.get("provider_request_id")
            or headers["provider_request_id"] != terminal.get("provider_request_id")
            or headers["provider_request_id"] != created.get("provider_request_id")
            or created.get("event_type") != "response.created" or not created.get("response_id")
            or created.get("model") != lock.get("served_model")
            or created.get("reported_reasoning_effort") != lock.get("reported_reasoning_effort")
            or (lock.get("reported_model_version") and
                created.get("reported_model_version") != lock["reported_model_version"])
            or payload.get("store") is not False or payload.get("stream") is not True
            or dispatched["payload_sha256"] != digest(payload)):
        raise ValueError("the no-terminal stop lacks precise signed-off transport and billing lineage")
    evidence = {str((root / filename).relative_to(journal)): file_digest(root / filename) for filename in _EVIDENCE_FILES}
    evidence[lock_path.name] = file_digest(lock_path)
    record = {"job_id": name, "cell": [identity.method, identity.seed, identity.round],
              "stop_sha256": file_digest(path), "evidence_sha256": evidence,
              "disposition": "retain_charge_and_block_same_cell", "lookup_http_status": lookup_status,
              "lookup_scope": "same-origin non-stored provider response", "available_units": str(available_units),
              "budget_charge_units": terminal["budget_charge_units"], "recorded_at_unix": int(time()),
              "provider_error": error}
    once(journal / "provider_stop_dispositions" / f"{name}.json", record)
    return record
