"""Mac Tremend dispatcher for immutable Task D jobs and a shared paid budget."""
from argparse import ArgumentParser
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
import re
from time import sleep, time

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, file_digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import (
    TransportConfig, TransportFailure, TransportStop, make_request, round_lock,
)
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.formal_contract import request_timeouts
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.key_pool import KeyPool, PoolConfig, load_pool
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.provider import (
    SSE_TERMINAL_EVENTS, call_responses, recover_completed_response, sdk_status,
)

from .llm_protocol import PROMPT, SCHEMA

REPO = Path(__file__).resolve().parents[2]
PROFILE = REPO / "studies/active_learning/pure_llm_v3_a7_gpu_20261124/execution_gpt62_astra_xhigh_tremend_a7_baseline_l493.json"
TREMEND_KEYS = Path.home() / ".config/purellm/tremend/key_pool.json"
JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
MILLION = Decimal(1_000_000)
AUTH_FIELDS = {"scope", "authorization_reference", "pricing_evidence", "available_balance_units",
               "max_spend_units", "uncached_input_per_million", "cached_input_per_million",
               "output_per_million", "model_context_tokens"}
EXTRA_QUALIFICATION_FIELDS = {"scope", "authorization_reference", "job_id", "request_sha256",
                              "key_slot", "wire_mode", "max_attempt_charge_units"}
EXTRA_QUALIFICATION_SCOPE = "task-d-single-extra-qualification"
FORMAL_TRANSPORT_RETRY_JOB = "d-formal-C-157-r1"
C157_SETTLEMENT_NAME = "gateway_charge_settlement.json"
C157_SETTLED_REPAIR_JOB = "d-formal-C-157-r2-repair"
C157_SETTLED_REPAIR_SHA256 = "d3f691d70eb5d606ea070aba9bc368c0ac3556403688433e71023ba9b54b2e49"
C157_SETTLEMENT_SHA256 = {
    "source_evidence": "6d372dc635598c380ab813fda6284188b143f6f8e7df774ff4ddb8a2d81a5e13",
    "reservation.json": "0e2ada6bed2ce078fd3e0bee38ea7179513cebbba7ddc6a8df25f6ebfbb25e18",
    "provider_reply.json": "7bf0f1b5773718e25dcbd63fdac47fe1c673f10c76cec24972a7fe2668f11986",
    "reconciled_provider_reply.json": "63271f19a3152f864f6c6a408b83c828fa48a8fc78f2a3db27cf9e270c44f4cc",
    "http_headers.json": "51cf1fff74af492eff30c94640bee583adb897dc5e00101b245803c782e95026",
}
JOB_FIELDS = {"job_id", "kind", "binding", "messages", "attempt"}
MODELS = {"requested": "gpt-6.2-astra@effort:xhigh", "served": "gpt-6.2-astra"}
WIRE_MODES = ("responses_json", "responses_stream")
SSE_DIAGNOSTIC_FIELDS = {
    "phase", "elapsed_seconds", "event_type", "sse_event_count", "sse_interval_seconds",
    "provider_request_id", "oneapi_request_id", "upstream_request_id", "response_id",
    "model", "reported_model_version", "reported_reasoning_effort", "response_status",
    "provider_error_code", "provider_error_param", "provider_incomplete_reason",
    "input_tokens", "output_tokens", "total_tokens", "cached_tokens", "reasoning_tokens",
}


def _number(value):
    try:
        number = Decimal(str(value))
    except (TypeError, InvalidOperation):
        raise ValueError("expected a finite decimal amount") from None
    if not number.is_finite() or number < 0:
        raise ValueError("expected a nonnegative finite decimal amount")
    return number


def load_authorization(path):
    auth = read(path)
    if (not isinstance(auth, dict) or set(auth) != AUTH_FIELDS or auth["scope"] != "task-d-tremend"
            or any(not isinstance(auth[field], str) or not auth[field].strip()
                   for field in ("authorization_reference", "pricing_evidence"))):
        raise ValueError("a verified Task D Tremend authorization receipt is required")
    cap = _number(auth["max_spend_units"])
    balance = _number(auth["available_balance_units"])
    rate_in = _number(auth["uncached_input_per_million"])
    rate_cache = _number(auth["cached_input_per_million"])
    rate_out = _number(auth["output_per_million"])
    if (not 0 < cap <= min(Decimal(50), balance) or not 0 <= rate_cache <= rate_in
            or not rate_in or not rate_out or type(auth["model_context_tokens"]) is not int
            or not 260_000 <= auth["model_context_tokens"] <= 600_000):
        raise ValueError("invalid authorized cap, verified tariff or provider context limit")
    return auth


def _authorized_history(journal):
    current = original = read(journal / "paid_authorization.json")
    amendments = journal / "authorization_amendments"
    for path in sorted(amendments.glob("*.json")):
        record = read(path)
        if (record["previous_sha256"] != digest(current)
                or record["authorization_sha256"] != digest(record["authorization"])):
            raise ValueError("authorization amendment ancestry or binding changed")
        current = record["authorization"]
    return original, current


def _bind_authorization(journal, auth, evidence=None):
    original_path = journal / "paid_authorization.json"
    if not original_path.exists():
        once(original_path, auth)
        return
    original, current = _authorized_history(journal)
    if current == auth:
        return
    key = "model_context_tokens"
    if ({name: value for name, value in auth.items() if name != key}
            != {name: value for name, value in original.items() if name != key}
            or not current[key] < auth[key] <= 600_000 or not evidence or not evidence.strip()):
        raise ValueError("amendment must only raise the documented input reservation ceiling within 600k")
    once(journal / "authorization_amendments" / f"input_{auth[key]:06d}.json", {
        "previous_sha256": digest(current), "authorization_sha256": digest(auth),
        "authorization": auth, "evidence": evidence,
    })


def _load_job(path, *, expected_sha=None):
    raw = path.read_bytes()
    if expected_sha is not None and sha256(raw).hexdigest() != expected_sha:
        raise TransportStop("extra qualification request bytes differ from the authorized SHA-256")
    job = json.loads(raw)
    if (not isinstance(job, dict) or set(job) != JOB_FIELDS or job["job_id"] != path.parent.name
            or not JOB_ID.fullmatch(job["job_id"]) or job["kind"] not in ("qualification", "formal")
            or type(job["attempt"]) is not int or job["attempt"] not in (0, 1)):
        raise ValueError("unrecognized or unbound overnight outbox job")
    binding, messages = job["binding"], job["messages"]
    expected_prompt = PROMPT.read_text(encoding="utf-8").strip()
    if (not isinstance(binding, dict) or binding.get("schema_version") != SCHEMA
            or type(binding.get("seed")) is not int or type(binding.get("round")) is not int
            or not isinstance(messages, list) or len(messages) != 2 + job["attempt"]
            or [message.get("role") for message in messages] != ["system", "user"] + ["user"] * job["attempt"]
            or any(set(message) != {"role", "content"} or not isinstance(message["content"], str)
                   for message in messages)
            or messages[0]["content"] != expected_prompt
            or digest(expected_prompt) != binding.get("prompt_sha256")
            or digest(messages[:2]) != binding.get("base_messages_sha256")
            or digest(json.loads(messages[1]["content"])) != binding.get("wire_packet_sha256")):
        raise ValueError("outbox job does not match the frozen scientific protocol and state")
    return job


def _cost(auth, counts):
    billable = counts["input_tokens"] - counts.get("cached_tokens", 0)
    return (billable * _number(auth["uncached_input_per_million"])
            + counts.get("cached_tokens", 0) * _number(auth["cached_input_per_million"])
            + counts["output_tokens"] * _number(auth["output_per_million"])) / MILLION


def _c157_settlement_record(directory, evidence_text):
    hashes = C157_SETTLEMENT_SHA256
    if sha256(evidence_text.encode("utf-8")).hexdigest() != hashes["source_evidence"]:
        raise TransportStop("C-157 settlement evidence does not match the recorded Tremend ledger row")
    if any(file_digest(directory / name) != expected for name, expected in hashes.items() if name != "source_evidence"):
        raise TransportStop("C-157 settlement requires the unchanged original ledger and HTTP receipts")
    source = json.loads(evidence_text)
    reserved = read(directory / "reservation.json")
    stopped = read(directory / "provider_reply.json")
    reconciled = read(directory / "reconciled_provider_reply.json")
    headers = read(directory / "http_headers.json")
    provider_id = source["provider_request_id"]
    if (not provider_id or stopped["provider_request_id"] != provider_id
            or (headers["provider_request_id"], headers["oneapi_request_id"]) != (provider_id, provider_id)
            or reconciled["provider_request_id"] == provider_id
            or stopped["client_request_id"] != headers["client_request_id"]
            or (source["http_status"], headers["http_status"]) != (200, 200)
            or (reserved["job_id"], source["job_id"], reserved["kind"], reserved["attempt"])
            != (FORMAL_TRANSPORT_RETRY_JOB, FORMAL_TRANSPORT_RETRY_JOB, "formal", 0)
            or (stopped["status"], stopped["error"], stopped["key_slot"], stopped["wire_mode"])
            != ("stopped", "sse_missing_completion", "key_01", "responses_stream")
            or not reserved["request_sha256"] == stopped["request_sha256"] == source["request_sha256"]
            or source["failure_receipt_sha256"] != hashes["provider_reply.json"]
            or reconciled["reconciles_provider_reply_sha256"] != hashes["provider_reply.json"]
            or not reserved["reserved_units"] == stopped["budget_charge_units"] == reconciled["budget_charge_units"]
            or source["gateway_billed_units"] != "0.807034"
            or not _number(source["gateway_billed_units"]) < _number(reserved["reserved_units"])):
        raise TransportStop("C-157 settlement evidence does not identify the original stopped physical charge")
    return {"scope": "task-d-c157-r1-original-charge", "job_id": reserved["job_id"],
            "request_sha256": reserved["request_sha256"], "authorization_sha256": reserved["authorization_sha256"],
            "client_request_id": stopped["client_request_id"], "provider_request_id": provider_id,
            "upstream_request_id": source["upstream_request_id"], "source_evidence": evidence_text,
            "evidence_sha256": hashes, "pre_settlement_budget_charge_units": reserved["reserved_units"],
            "settled_budget_charge_units": source["gateway_billed_units"],
            "permitted_repair_job_id": C157_SETTLED_REPAIR_JOB,
            "permitted_repair_request_sha256": C157_SETTLED_REPAIR_SHA256}


def _accounting(journal):
    rows = []
    for started in sorted(journal.glob("jobs/*/reservation.json")):
        record = read(started)
        normal = started.with_name("provider_reply.json")
        reconciled = started.with_name("reconciled_provider_reply.json")
        final = reconciled if reconciled.exists() else normal
        amount = read(final)["budget_charge_units"] if final.exists() else record["reserved_units"]
        settlement_path = started.with_name(C157_SETTLEMENT_NAME)
        if started.parent.name == FORMAL_TRANSPORT_RETRY_JOB and settlement_path.exists():
            settlement = read(settlement_path)
            if settlement != _c157_settlement_record(started.parent, settlement["source_evidence"]):
                raise TransportStop("the immutable C-157 settlement no longer verifies")
            record = {**record, "pre_settlement_budget_charge_units": amount, "gateway_ledger_verified": True,
                      "gateway_settlement_sha256": file_digest(settlement_path)}
            amount = settlement["settled_budget_charge_units"]
        rows.append({**record, "budget_charge_units": amount,
                     "terminal": final.exists()})
    return rows, sum((_number(row["budget_charge_units"]) for row in rows), Decimal(0))


def _c157_settlement(outbox, journal, auth, evidence_path, *, register):
    if _authorized_history(journal)[1] != auth:
        raise TransportStop("settlement requires the existing Task D authorization")
    directory = journal / "jobs" / FORMAL_TRANSPORT_RETRY_JOB
    settlement = _c157_settlement_record(directory, evidence_path.read_bytes().decode("utf-8"))
    original = outbox / FORMAL_TRANSPORT_RETRY_JOB / "request.json"
    pending_repair = outbox / C157_SETTLED_REPAIR_JOB / "request.json"
    if (file_digest(original) != settlement["request_sha256"]
            or file_digest(pending_repair) != C157_SETTLED_REPAIR_SHA256
            or digest(auth) != settlement["authorization_sha256"]):
        raise TransportStop("settlement requires the original authorized request and the frozen C-157 R2 repair")
    rows, current = _accounting(journal)
    recorded = next(row for row in rows if row["job_id"] == FORMAL_TRANSPORT_RETRY_JOB)
    projected = current - _number(recorded["budget_charge_units"]) + _number(settlement["settled_budget_charge_units"])
    if register:
        once(directory / C157_SETTLEMENT_NAME, settlement)
    return {"status": "registered" if register else "preview", "job_id": FORMAL_TRANSPORT_RETRY_JOB,
            "before_units": str(current), "settled_units": str(projected),
            "remaining_units": str(_number(auth["max_spend_units"]) - projected),
            "max_spend_units": auth["max_spend_units"], "repair_request_sha256": C157_SETTLED_REPAIR_SHA256}


def load_extra_qualification(path):
    grant = read(path)
    if (not isinstance(grant, dict) or set(grant) != EXTRA_QUALIFICATION_FIELDS
            or grant["scope"] != EXTRA_QUALIFICATION_SCOPE
            or not isinstance(grant["authorization_reference"], str) or not grant["authorization_reference"].strip()
            or not isinstance(grant["job_id"], str) or not JOB_ID.fullmatch(grant["job_id"])
            or not isinstance(grant["request_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", grant["request_sha256"])
            or grant["key_slot"] != "key_01" or grant["wire_mode"] != "responses_stream"
            or not 0 < _number(grant["max_attempt_charge_units"]) <= Decimal("2.45")):
        raise ValueError("expected one request-bound key_01 SSE diagnostic grant up to 2.45 units")
    return grant


def _reconciled_c157_primary(journal, outbox, job, original, transport_retries, auth, config):
    """Bind the recovered C-157 primary to the sole already-completed transport retry."""
    name = FORMAL_TRANSPORT_RETRY_JOB
    if (outbox is None or job["job_id"] != name + "-repair" or job["kind"] != "formal"
            or (job["binding"].get("seed"), job["binding"].get("round")) != (157, 1)
            or (original["job_id"], original["kind"], original["attempt"]) != (name, "formal", 0)
            or (config.provider, config.requested_model, config.served_model, config.reasoning_effort,
                config.wire_mode) != ("tremend", MODELS["requested"], MODELS["served"], "xhigh", "responses_stream")
            or len(transport_retries) != 1):
        return None

    retry = transport_retries[0]
    retry_name = name + "-transport-retry"
    primary_dir = journal / "jobs" / name
    retry_dir = journal / "jobs" / retry_name
    stopped_path = primary_dir / "provider_reply.json"
    terminal_path = retry_dir / "provider_reply.json"
    reconciled_path = primary_dir / "reconciled_provider_reply.json"
    original_sha = original["request_sha256"]
    route = ("key_01", "responses_stream")
    try:
        if _load_job(outbox / name / "request.json", expected_sha=original_sha) != {
                **job, "job_id": name, "attempt": 0, "messages": job["messages"][:2]}:
            return None
        request = make_request({**job["binding"], "overnight_job_id": name}, 0, job["messages"][:2], config)
        retried = make_request({**request["binding"], "transport_retry_of": request["request_id"]},
                               0, job["messages"][:2], config)
        stopped, terminal = read(stopped_path), read(terminal_path)
        created = read(primary_dir / "sse_created.json")
        stopped_sha = file_digest(stopped_path)
        if ((original["credential_slot"], original["wire_mode"]) != route
                or (stopped["job_id"], stopped["request_sha256"], stopped["client_request_id"])
                != (name, original_sha, request["request_id"])
                or (stopped["status"], stopped["error"]) != ("stopped", "sse_missing_completion")
                or stopped["ambiguous"] is not True
                or (stopped["key_slot"], stopped["wire_mode"]) != route
                or stopped["budget_charge_units"] != original["reserved_units"]
                or file_digest(outbox / name / "provider_reply.json") != stopped_sha
                or (created["event_type"], created["model"], created["reported_reasoning_effort"],
                    created["client_request_id"]) != ("response.created", config.served_model, "xhigh", request["request_id"])
                or not created["response_id"]
                or read(primary_dir / "dispatched_request.json") != request):
            return None
        if ((retry["job_id"], retry["attempt"], retry["proposal_group"])
                != (retry_name, 0, digest({"transport_retry_of": name}))
                or (retry["credential_slot"], retry["wire_mode"]) != route
                or (retry["request_sha256"], retry["original_failed_receipt_sha256"], retry["authorization_sha256"])
                != (original_sha, stopped_sha, digest(auth))
                or read(retry_dir / "dispatched_request.json") != retried
                or read(retry_dir / "submission_started.json") != {
                    "client_request_id": retried["request_id"], "request_sha256": original_sha,
                    "original_client_request_id": request["request_id"]}):
            return None
        identity = terminal["model_identity"]
        if ((terminal["status"], terminal["job_id"], terminal["request_sha256"], terminal["model"])
                != ("completed", retry_name, original_sha, config.served_model)
                or (terminal["key_slot"], terminal["wire_mode"]) != route
                or not terminal["response_id"] or identity != read(journal / "provider_model_lock.json")
                or (identity["provider"], identity["requested_model"], identity["served_model"],
                    identity["requested_reasoning_effort"], identity["reported_reasoning_effort"])
                != (config.provider, config.requested_model, config.served_model, "xhigh", "xhigh")):
            return None
        reconciled_sha = file_digest(reconciled_path)
        expected_sidecar = _formal_retry_sidecar(stopped, stopped_sha, terminal, file_digest(terminal_path),
                                                retried["request_id"])
        if (read(reconciled_path) != expected_sidecar
                or file_digest(outbox / name / "reconciled_provider_reply.json") != reconciled_sha):
            return None
        return reconciled_sha
    except (FileNotFoundError, KeyError, TypeError, ValueError, TransportStop):
        return None


def _reserve(journal, job, request_sha, auth, config, *, extra_qualification=None, outbox=None):
    rows, used = _accounting(journal)
    settlement = next((row for row in rows if row.get("gateway_ledger_verified") is True), None)
    if settlement is not None and (
            job["job_id"], job["kind"], job["attempt"], request_sha, config.wire_mode, digest(auth)) != (
            C157_SETTLED_REPAIR_JOB, "formal", 1, C157_SETTLED_REPAIR_SHA256,
            "responses_stream", settlement["authorization_sha256"]):
        raise TransportStop("the C-157 settlement authorizes only the frozen C-157 R2 scientific repair reservation")
    group = digest({"kind": job["kind"], "binding": job["binding"]})
    prior = [row for row in rows if row["proposal_group"] == group]
    qualifications = [row for row in rows if row["kind"] == "qualification"]
    if extra_qualification is not None:
        if (job["kind"] != "qualification" or job["attempt"] != 0
                or (job["job_id"], request_sha, config.wire_mode) != (
                    extra_qualification["job_id"], extra_qualification["request_sha256"], "responses_stream")
                or len(qualifications) != 3
                or any(not row["terminal"] or not (journal / "jobs" / row["job_id"] / "request_dispatched.json").is_file()
                       for row in qualifications)
                or any(row["job_id"] == job["job_id"] or row["request_sha256"] == request_sha for row in rows)):
            raise TransportStop("the extra qualification requires three prior terminal physical attempts and the specified fresh job")
    elif any(row["attempt"] == job["attempt"] for row in prior):
        raise TransportStop("this scientific state and attempt already has a dispatch reservation")
    reconciled_primary_sha = None
    if job["attempt"] == 1:
        if len(prior) != 1:
            raise TransportStop("repair has no uniquely completed first physical request")
        old = journal / "jobs" / prior[0]["job_id"] / "provider_reply.json"
        if not old.exists() or read(old)["status"] != "completed":
            reconciled_primary_sha = _reconciled_c157_primary(
                journal, outbox, job, prior[0], [row for row in rows if row["kind"] == "formal_transport_retry"],
                auth, config,
            )
            if reconciled_primary_sha is None:
                raise TransportStop("repair waits for the initial request's verified completion")
    if job["kind"] == "qualification" and len(qualifications) >= 3 and extra_qualification is None:
        raise TransportStop("three qualification physical attempts exhausted")
    if (job["kind"] == "formal" and not prior
            and len({row["proposal_group"] for row in rows if row["kind"] == "formal"}) >= 25):
        raise TransportStop("25 formal scientific proposal slots exhausted")
    # Reserve the entire accepted provider context and max output independently.
    # Treating the context as an input ceiling also covers provider overhead.
    reserved = _cost(auth, {"input_tokens": auth["model_context_tokens"],
                            "output_tokens": config.max_output_tokens})
    if (extra_qualification is not None
            and reserved > _number(extra_qualification["max_attempt_charge_units"])):
        raise TransportStop("the extra qualification reservation exceeds its individual ceiling")
    if used + reserved > _number(auth["max_spend_units"]):
        raise TransportStop("remaining verified Task D budget cannot cover a worst-case dispatch")
    record = {"job_id": job["job_id"], "kind": job["kind"], "attempt": job["attempt"],
            "proposal_group": group, "request_sha256": request_sha, "reserved_units": str(reserved),
            "wire_mode": config.wire_mode, "authorization_sha256": digest(auth),
            "reserved_at_utc": datetime.now(timezone.utc).isoformat()}
    if extra_qualification is not None:
        record["extra_qualification_authorization_sha256"] = digest(extra_qualification)
    if reconciled_primary_sha is not None:
        record["reconciled_primary_receipt_sha256"] = reconciled_primary_sha
    if settlement is not None:
        record["gateway_settlement_sha256"] = settlement["gateway_settlement_sha256"]
    return record


def _completed(record, reply, identity, auth, config):
    usage = reply.usage
    if (not {"input_tokens", "output_tokens", "total_tokens"} <= usage.keys()
            or usage["input_tokens"] + usage["output_tokens"] != usage["total_tokens"]
            or usage["input_tokens"] > auth["model_context_tokens"]
            or usage["output_tokens"] > config.max_output_tokens
            or usage.get("cached_tokens", 0) > usage["input_tokens"]
            or usage.get("reasoning_tokens", 0) > usage["output_tokens"]):
        raise TransportFailure("invalid_or_out_of_contract_usage")
    return {"job_id": record["job_id"], "request_sha256": record["request_sha256"],
            "status": "completed", "model": reply.served_model, "response_id": reply.response_id,
            "text": reply.text, "usage": usage, "provider_request_id": reply.provider_request_id,
            "wire_mode": config.wire_mode, "key_slot": record.get("credential_slot"),
            "model_identity": identity, "estimated_fee_units": str(_cost(auth, usage)),
            "budget_charge_units": str(_cost(auth, {**usage, "cached_tokens": 0})),
            "gateway_ledger_verified": False}


def _submit(saved, request, record, auth, config, timeouts, lock):
    try:
        reply = call_responses(request, config, model_lock=lock, timeouts=timeouts,
                               capture_response=lambda raw: once(saved / "raw_provider_response.json", raw),
                               capture_receipt=lambda metadata: once(saved / "raw_provider_receipt.json", metadata),
                               progress=lambda value: _record_progress(saved, request["request_id"], value))
        return _completed(record, reply, read(lock), auth, config)
    except TransportFailure as error:
        terminal_path = saved / "sse_terminal.json"
        terminal = read(terminal_path) if terminal_path.exists() else {}
        headers_path = saved / "http_headers.json"
        headers = read(headers_path) if headers_path.exists() else {}
        return {"job_id": record["job_id"], "request_sha256": record["request_sha256"], "status": "stopped",
                "error": error.code, "ambiguous": error.ambiguous,
                "wire_mode": config.wire_mode, "key_slot": record.get("credential_slot"),
                "client_request_id": request["request_id"], "model": terminal.get("model"),
                "response_id": terminal.get("response_id"),
                "provider_request_id": terminal.get("provider_request_id") or headers.get("provider_request_id"),
                "sse_terminal": terminal or None, "text": None, "usage": {},
                "budget_charge_units": record["reserved_units"], "gateway_ledger_verified": False}


def _dispatch(path, journal, auth, config, timeouts, pool, *, extra_qualification=None):
    expected_sha = extra_qualification["request_sha256"] if extra_qualification is not None else None
    job = _load_job(path, expected_sha=expected_sha)
    request_sha = file_digest(path)
    saved = journal / "jobs" / job["job_id"]
    local_response = saved / "provider_reply.json"
    outbox_response = path.parent / "provider_reply.json"
    reservation = saved / "reservation.json"
    raw_response = saved / "raw_provider_response.json"
    metadata_file = saved / "raw_provider_receipt.json"
    lock = journal / "provider_model_lock.json"
    if local_response.exists():
        previous = read(local_response)
        if previous["request_sha256"] != request_sha:
            raise ValueError("outbox request changed after the paid attempt")
        once(outbox_response, previous)
        return previous["status"]
    if reservation.exists():
        record = read(reservation)
        if record["request_sha256"] != request_sha:
            raise ValueError("paid attempt is reserved against different request bytes")
        if not raw_response.exists() or not metadata_file.exists():
            raise TransportStop("interrupted physical request needs gateway reconciliation before any retry")
        request_config = TransportConfig(**read(saved / "dispatched_request.json")["configuration"])
        reply, identity = recover_completed_response(read(raw_response), request_config, model_lock=lock,
                                                     metadata=read(metadata_file))
        envelope = _completed(record, reply, identity, auth, request_config)
    else:
        record = _reserve(journal, job, request_sha, auth, config, extra_qualification=extra_qualification,
                          outbox=path.parent.parent)
        if extra_qualification is not None:
            once(journal / "extra_qualification_authorization.json", extra_qualification)
        request = make_request({**job["binding"], "overnight_job_id": job["job_id"]},
                               job["attempt"], job["messages"], config)
        once(saved / "dispatched_request.json", request)
        with pool.attempt(request, config) as credential_slot:
            if extra_qualification is not None and credential_slot != extra_qualification["key_slot"]:
                raise TransportStop("the extra qualification credential differs from its authorized key_01 slot")
            if "reconciled_primary_receipt_sha256" in record and credential_slot != "key_01":
                raise TransportStop("repair for the recovered C-157 primary requires the qualified key_01 slot")
            if "gateway_settlement_sha256" in record and credential_slot != "key_01":
                raise TransportStop("the settled C-157 repair requires the qualified key_01 slot")
            record["credential_slot"] = credential_slot
            once(reservation, record)
            envelope = _submit(saved, request, record, auth, config, timeouts, lock)
    once(local_response, envelope)
    once(outbox_response, envelope)
    return envelope["status"]


def _record_progress(directory, client_request_id, value):
    phase, event = value.get("phase"), value.get("event_type")
    if phase in ("http_headers", "request_dispatched", "transport_completed"):
        once(directory / f"{phase}.json", {**value, "client_request_id": client_request_id})
    if phase == "sse_event" and (event in SSE_TERMINAL_EVENTS or event == "response.created"):
        path = directory / ("sse_created.json" if event == "response.created" else "sse_terminal.json")
        if not path.exists():
            once(path, {**{name: value[name] for name in SSE_DIAGNOSTIC_FIELDS & value.keys()},
                        "client_request_id": client_request_id})


def _reconcile(path, journal, auth, config):
    """Revalidate the original captured completion, without sending a new request."""
    job = _load_job(path)
    saved = journal / "jobs" / job["job_id"]
    started = read(saved / "reservation.json")
    prior_path = saved / "provider_reply.json"
    prior = read(prior_path)
    request_config = TransportConfig(**read(saved / "dispatched_request.json")["configuration"])
    if (prior["status"] != "stopped" or prior["error"] not in ("invalid_or_out_of_contract_usage", "timeout")
            or started["request_sha256"] != file_digest(path) or prior["request_sha256"] != started["request_sha256"]
            or request_config.wire_mode not in WIRE_MODES
            or request_config != replace(config, wire_mode=request_config.wire_mode)):
        raise ValueError("recovery requires the stopped original job, immutable request and exact provider profile")
    raw = read(saved / "raw_provider_response.json")
    metadata = read(saved / "raw_provider_receipt.json")
    reply, identity = recover_completed_response(raw, request_config, model_lock=journal / "provider_model_lock.json",
                                                 metadata=metadata)
    envelope = _completed(started, reply, identity, auth, request_config)
    rows, used = _accounting(journal)
    existing = next(row for row in rows if row["job_id"] == job["job_id"])
    reserved = _number(started["reserved_units"])
    charged = max(reserved, _number(envelope["budget_charge_units"]))
    if used - _number(existing["budget_charge_units"]) + charged > _number(auth["max_spend_units"]):
        raise TransportStop("recovered usage would exceed the authorized combined gateway cap")
    result = {**envelope, "budget_charge_units": str(charged),
              "reconciles_provider_reply_sha256": file_digest(prior_path), "raw_response_sha256": digest(raw),
              "authorization_sha256": digest(auth)}
    once(saved / "reconciled_provider_reply.json", result)
    once(path.parent / "reconciled_provider_reply.json", result)
    return result


def _formal_retry_sidecar(stopped, stopped_sha, terminal, terminal_sha, retry_client_request_id):
    return {**terminal, "job_id": stopped["job_id"], "budget_charge_units": stopped["budget_charge_units"],
            "estimated_fee_units": None, "reconciles_provider_reply_sha256": stopped_sha,
            "transport_retry_job_id": terminal["job_id"], "transport_retry_client_request_id": retry_client_request_id,
            "transport_retry_receipt_sha256": terminal_sha}


def _retry_formal_transport(path, journal, auth, config, timeouts, pool, *, deadline=None):
    """Under the shared journal lock, retry only the explicitly reviewed missing SSE terminal."""
    name = FORMAL_TRANSPORT_RETRY_JOB
    if path.parent.name != name or config.wire_mode != "responses_stream":
        raise TransportStop("transport recovery is limited to the reviewed formal C-157 R1 SSE job")
    original = journal / "jobs" / name
    stopped_path = original / "provider_reply.json"
    stopped = read(stopped_path)
    started = read(original / "reservation.json")
    created = read(original / "sse_created.json")
    original_request = read(original / "dispatched_request.json")
    request_sha = started["request_sha256"]
    job = _load_job(path, expected_sha=request_sha)
    expected = make_request({**job["binding"], "overnight_job_id": name}, 0, job["messages"], config)
    if (job["kind"] != "formal" or job["attempt"] != 0 or started["kind"] != "formal"
            or (job["binding"].get("seed"), job["binding"].get("round")) != (157, 1)
            or started.get("credential_slot") != "key_01" or started.get("wire_mode") != config.wire_mode
            or stopped.get("status") != "stopped" or stopped.get("error") != "sse_missing_completion"
            or stopped.get("request_sha256") != request_sha or stopped.get("ambiguous") is not True
            or created.get("event_type") != "response.created" or not created.get("response_id")
            or created.get("model") != config.served_model or created.get("reported_reasoning_effort") != "xhigh"
            or created.get("client_request_id") != original_request["request_id"] or original_request != expected
            or any((original / evidence).exists() for evidence in
                   ("sse_terminal.json", "raw_provider_response.json", "raw_provider_receipt.json"))):
        raise TransportStop("original job does not prove eligible xhigh SSE without a completed response")
    retry_name = name + "-transport-retry"
    saved = journal / "jobs" / retry_name
    reservation = saved / "reservation.json"
    submit_marker = saved / "submission_started.json"
    terminal_path = saved / "provider_reply.json"
    original_sidecar = original / "reconciled_provider_reply.json"
    request = make_request({**expected["binding"], "transport_retry_of": expected["request_id"]},
                           0, expected["payload"]["input"], config)
    if request["payload"] != expected["payload"] or request["request_id"] == expected["request_id"]:
        raise TransportStop("physical retry must preserve the exact original payload with a new client request ID")
    if original_sidecar.exists() and not terminal_path.is_file():
        raise TransportStop("original job already has a different recovery receipt")
    if not reservation.exists():
        rows, used = _accounting(journal)
        reserved = _cost(auth, {"input_tokens": auth["model_context_tokens"],
                                "output_tokens": config.max_output_tokens})
        if any(row["kind"] == "formal_transport_retry" for row in rows):
            raise TransportStop("one physical formal transport retry is already reserved")
        if used + reserved > _number(auth["max_spend_units"]):
            raise TransportStop("remaining verified Task D budget cannot cover a transport retry")
        once(reservation, {"job_id": retry_name, "kind": "formal_transport_retry", "attempt": 0,
                           "proposal_group": digest({"transport_retry_of": name}), "request_sha256": request_sha,
                           "original_failed_receipt_sha256": file_digest(stopped_path),
                           "wire_mode": config.wire_mode, "credential_slot": "key_01", "reserved_units": str(reserved),
                           "authorization_sha256": digest(auth), "reserved_at_utc": datetime.now(timezone.utc).isoformat()})
    record = read(reservation)
    if (record["request_sha256"] != request_sha or record["original_failed_receipt_sha256"] != file_digest(stopped_path)
            or record["authorization_sha256"] != digest(auth)):
        raise TransportStop("transport retry reservation no longer binds the original request and authorization")
    once(saved / "dispatched_request.json", request)
    lock = journal / "provider_model_lock.json"
    if terminal_path.exists():
        terminal = read(terminal_path)
    elif submit_marker.exists():
        raw = saved / "raw_provider_response.json"
        capture = saved / "raw_provider_receipt.json"
        if not raw.exists() or not capture.exists():
            raise TransportStop("the one retry was already started and needs reconciliation")
        reply, identity = recover_completed_response(read(raw), config, model_lock=lock, metadata=read(capture))
        terminal = _completed(record, reply, identity, auth, config)
    else:
        if deadline is not None and time() >= deadline:
            raise TransportStop("formal dispatch deadline has elapsed")
        with pool.attempt(request, config) as credential_slot:
            if credential_slot != "key_01" or (deadline is not None and time() >= deadline):
                raise TransportStop("the formal retry needs its same route and an active dispatch window")
            once(submit_marker, {"client_request_id": request["request_id"], "request_sha256": request_sha,
                                 "original_client_request_id": expected["request_id"]})
            terminal = _submit(saved, request, record, auth, config, timeouts, lock)
    once(terminal_path, terminal)
    if terminal["status"] != "completed":
        return terminal["status"]
    identity = terminal["model_identity"]
    if (terminal.get("request_sha256") != request_sha or terminal.get("key_slot") != "key_01"
            or terminal.get("wire_mode") != "responses_stream" or identity["served_model"] != config.served_model
            or identity["reported_reasoning_effort"] != "xhigh"):
        raise TransportStop("completed retry does not prove the qualified route and identity")
    reconciled = _formal_retry_sidecar(stopped, file_digest(stopped_path), terminal, file_digest(terminal_path),
                                      request["request_id"])
    once(original_sidecar, reconciled)
    once(path.parent / "reconciled_provider_reply.json", reconciled)
    return terminal["status"]


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--outbox", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--key-pool", type=Path, default=TREMEND_KEYS)
    parser.add_argument("--key-slot", help="use a single approved logical slot from the existing Tremend pool")
    parser.add_argument("--wire-mode", choices=WIRE_MODES, default="responses_json")
    parser.add_argument("--amendment-evidence", help="source evidence for a raised input reservation ceiling")
    parser.add_argument("--register-amendment", action="store_true", help="register authorization and do not dispatch")
    settlement_mode = parser.add_mutually_exclusive_group()
    settlement_mode.add_argument("--preview-c157-r1-settlement", type=Path, metavar="EVIDENCE",
                                 help="verify the specific already-billed C-157 R1 charge without writes")
    settlement_mode.add_argument("--register-c157-r1-settlement", type=Path, metavar="EVIDENCE",
                                 help="record the specific already-billed C-157 R1 charge without dispatch")
    parser.add_argument("--reconcile", metavar="JOB_ID", help="recover only a previously validated raw response")
    parser.add_argument("--retry-formal-transport", metavar="JOB_ID",
                        help="use the still-available single reviewed C-157 R1 transport retry")
    parser.add_argument("--extra-qualification-authorization", type=Path,
                        help="authorize one specific fourth key_01 Responses SSE diagnostic")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--deadline-unix", type=int)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    auth = load_authorization(args.authorization)
    settlement_evidence = args.register_c157_r1_settlement or args.preview_c157_r1_settlement
    if settlement_evidence is not None:
        if (args.watch or args.status or args.reconcile or args.register_amendment or args.amendment_evidence
                or args.retry_formal_transport or args.extra_qualification_authorization or args.key_slot
                or args.deadline_unix is not None):
            parser.error("C-157 settlement runs as a standalone offline accounting operation")
        if args.register_c157_r1_settlement is not None:
            with round_lock(args.journal):
                result = _c157_settlement(args.outbox, args.journal, auth, settlement_evidence, register=True)
        else:
            result = _c157_settlement(args.outbox, args.journal, auth, settlement_evidence, register=False)
        print(json.dumps(result, sort_keys=True))
        return
    if args.retry_formal_transport is not None and (
            args.retry_formal_transport != FORMAL_TRANSPORT_RETRY_JOB or args.watch or args.status
            or args.reconcile or args.register_amendment or args.amendment_evidence
            or args.extra_qualification_authorization or args.key_slot != "key_01"
            or args.wire_mode != "responses_stream" or args.key_pool.resolve() != TREMEND_KEYS.resolve()):
        parser.error("formal transport retry needs only the reviewed job and the existing key_01 SSE route")
    extra_qualification = None
    if args.extra_qualification_authorization is not None:
        if (args.watch or args.status or args.reconcile or args.register_amendment
                or args.key_slot != "key_01" or args.wire_mode != "responses_stream"
                or args.key_pool.resolve() != TREMEND_KEYS.resolve()):
            parser.error("extra qualification requires a single dispatch on the existing Tremend key_01 SSE route")
        extra_qualification = load_extra_qualification(args.extra_qualification_authorization)
        extra_path = args.outbox / extra_qualification["job_id"] / "request.json"
        if file_digest(extra_path) != extra_qualification["request_sha256"]:
            parser.error("extra qualification request bytes do not match the authorized SHA-256")
    if args.status:
        rows, spent = _accounting(args.journal)
        print(json.dumps({"attempts": rows, "budget_charge_units": str(spent),
                          "max_spend_units": auth["max_spend_units"]}, sort_keys=True))
        return
    profile = read(PROFILE)
    config = replace(TransportConfig(**profile["transport"]), wire_mode=args.wire_mode)
    if not sdk_status(config)["matches"] or (config.requested_model, config.served_model) != tuple(MODELS.values()):
        raise ValueError("Mac dependency or fixed Tremend Astra/xhigh configuration mismatch")
    with round_lock(args.journal):
        _bind_authorization(args.journal, auth, args.amendment_evidence)
        if args.register_amendment:
            return
        if args.reconcile:
            if not JOB_ID.fullmatch(args.reconcile):
                parser.error("--reconcile requires an existing job identifier")
            reply = _reconcile(args.outbox / args.reconcile / "request.json", args.journal, auth, config)
            print(f"{reply['job_id']} reconciled", flush=True)
            return
        credentials = load_pool(args.key_pool)
        pool_path = args.journal / "credential_pool"
        if args.key_slot is not None:
            if args.key_slot not in credentials.keys or not credentials.status()[args.key_slot]["permissions_ok"]:
                parser.error("--key-slot must be a present and private logical slot in the existing pool")
            credentials = PoolConfig(1, {args.key_slot: credentials.keys[args.key_slot]})
            # An explicitly selected route has an independent rate/identity stop.
            # Existing pool history and the common budget journal are preserved.
            pool_path = args.journal / "credential_slots" / args.key_slot
        pool = KeyPool(pool_path, credentials)
        pool.prepare()
        if args.retry_formal_transport is not None:
            original_path = args.outbox / args.retry_formal_transport / "request.json"
            status = _retry_formal_transport(original_path, args.journal, auth, config, request_timeouts(profile), pool,
                                             deadline=args.deadline_unix)
            print(f"{args.retry_formal_transport} transport retry {status}", flush=True)
            if status != "completed":
                raise TransportStop("formal transport retry did not complete")
            return
        while True:
            jobs = [extra_path] if extra_qualification is not None else sorted(args.outbox.glob("*/request.json"))
            for path in jobs:
                if args.deadline_unix is not None and time() >= args.deadline_unix:
                    return
                if (path.parent / "provider_reply.json").exists():
                    continue
                state = _dispatch(path, args.journal, auth, config, request_timeouts(profile), pool,
                                  extra_qualification=extra_qualification)
                print(f"{path.parent.name} {state}", flush=True)
                if state == "stopped":
                    raise TransportStop("provider stopped; inspect the immutable attempt before resuming")
            if not args.watch or args.deadline_unix is not None and time() >= args.deadline_unix:
                return
            sleep(2)


if __name__ == "__main__":
    main()
