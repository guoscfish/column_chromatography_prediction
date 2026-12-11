"""Dispatch only frozen N-origin Scientific B32 packets through the Mac Sol/max route."""

from argparse import ArgumentParser
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from time import time
from urllib.request import ProxyHandler, build_opener

from src.qgeognn_al.active_learning_v3.artifacts import operation_lock
from research.llm_numerical_overnight_20261205 import gateway_dispatch as old, llm_protocol as science
from research.scientific_active_learning_agent_20261207.budget_amendments import credential_binding
from research.scientific_active_learning_agent_20261207.provider_balance import (
    MAX_LOG_BYTES, NoRedirect, _get, _qualified_key_path,
)
from research.scientific_active_learning_agent_20261207.provider_debits import LOG_URL, quota_units
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3 import baseline_wire
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, file_digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import (
    TransportFailure, TransportStop, make_request,
)
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.credentials import key_text, private_text
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.formal_contract import RequestTimeouts

from .light_state import BATCH, L0, SEEDS, require_hash
from .live_light import (
    BILLING_UNITS, KEY_SLOT, MODEL, PROFILE as LIGHT_PROFILE, TARIFF_FIELDS, _amount, _check_route,
    _fresh_balance, _pool, _profile_sha256, _synthetic_state, _usage_estimate, _worst_charge,
    controller_request,
)
from .scientific_switch import SWITCH_SCHEMA


SCOPE = "lmabo-scientific-sol-max-n-origin-v1"
CAP = Decimal("75.397760")
CONTEXT, MAX_OUTPUT = 600_000, 32_768
TIMEOUTS = RequestTimeouts()
PROFILE = replace(LIGHT_PROFILE, timeout_seconds=TIMEOUTS.total_seconds, max_output_tokens=MAX_OUTPUT)
STAGING = Path(__file__).with_name("evidence") / "n_origin_scientific_staging_20261211.json"
JOB = re.compile(r"lmabo-n-scientific-(157|887|2357|6101|12203)-r([34])(-repair)?\Z")
OBSERVED = re.compile(r"O-[0-9]{4}\Z")
CANDIDATE = re.compile(r"C-[0-9]{4}\Z")
SCOPE_FIELDS = {"scope", "authorization_reference", "pricing_evidence", "expires_unix", "max_spend_units",
                "max_physical_attempts", "credential_binding_sha256", "journal_path_sha256",
                "route_release_sha256", "staging_release_sha256", "pricing"}
REPAIR_FIELDS = {"repair_id", "repair_scope_sha256", "primary_request_sha256"}
BINDING_FIELDS = {"seed", "round", "checkpoint_sha256", "packet_sha256", "mapping_sha256", "prompt_version",
                  "prompt_sha256", "base_messages_sha256", "schema_version", "arm", "split_sha256", "state_sha256",
                  "wire_packet_sha256", "display_packet_sha256", "switch_provenance_sha256"}
RECOVERABLE = {"connect_error", "connect_timeout_before_post", "http_429"}
RECONCILED_RECOVERABLE = {"sse_missing_completion", "sse_frame_error", "timeout", "connection_interrupted"}


def load_scope(path):
    with private_text(Path(path)) as value:
        auth = json.loads(value)
    if (not isinstance(auth, dict) or set(auth) != SCOPE_FIELDS or auth["scope"] != SCOPE
            or any(not isinstance(auth[k], str) or not auth[k].strip()
                   for k in ("authorization_reference", "pricing_evidence"))
            or type(auth["expires_unix"]) is not int or type(auth["max_physical_attempts"]) is not int
            or not 1 <= auth["max_physical_attempts"] <= 3 * len(SEEDS) * 2
            or not 0 < _amount(auth["max_spend_units"]) <= CAP):
        raise ValueError("invalid current Scientific Sol/max scope or aggregate cap")
    for field in ("credential_binding_sha256", "journal_path_sha256", "route_release_sha256", "staging_release_sha256"):
        require_hash(auth[field])
    pricing = auth["pricing"]
    if not isinstance(pricing, dict):
        raise ValueError("missing Scientific Sol/max price ceiling")
    if set(pricing) == {"fixed_per_physical_attempt_units"}:
        if _amount(pricing["fixed_per_physical_attempt_units"]) <= 0:
            raise ValueError("fixed route price must be positive")
    elif set(pricing) == TARIFF_FIELDS:
        rates = {k: _amount(v) for k, v in pricing.items()}
        if not (rates["uncached_input_per_million"] >= rates["cached_input_per_million"]
                and rates["uncached_input_per_million"] > 0 and rates["output_per_million"] > 0):
            raise ValueError("invalid bounded token tariff")
    else:
        raise ValueError("scope needs a fixed fee or complete token-rate ceilings")
    return auth


def _reserve_cost(auth):
    pricing = auth["pricing"]
    if "fixed_per_physical_attempt_units" in pricing:
        return _amount(pricing["fixed_per_physical_attempt_units"])
    return _worst_charge({"tariff": pricing}, CONTEXT, MAX_OUTPUT)


def _binding_evidence(path, journal, auth, release):
    info = journal.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700
            or auth["journal_path_sha256"] != digest(str(journal.resolve()))):
        raise PermissionError("scope requires its dedicated owner-only 0700 Scientific journal")
    if (digest(release) != auth["route_release_sha256"] or release.get("status") != "PASS"
            or release.get("profile_sha256") != _profile_sha256()
            or release.get("credential_binding_sha256") != auth["credential_binding_sha256"]
            or release.get("probe_state_sha256") != _synthetic_state().state_sha256
            or release.get("probe_request_sha256") != digest(controller_request(_synthetic_state()))):
        raise TransportStop("route release does not attest the exact same-key Sol/max probe")
    require_hash(release.get("probe_receipt_sha256"))
    _check_route(release["identity"])
    if file_digest(STAGING) != auth["staging_release_sha256"]:
        raise TransportStop("L429 staging release differs from the authorized archive")
    private = path.lstat()
    if not stat.S_ISREG(private.st_mode) or private.st_uid != os.geteuid() or stat.S_IMODE(private.st_mode) & 0o077:
        raise PermissionError("Scientific request needs a regular private owner-only file")


def _load_job(path):
    match = JOB.fullmatch(path.parent.name)
    if path.name != "request.json" or match is None:
        raise ValueError("request is outside the authorized Scientific N-origin worklist")
    seed, round_index, repair = int(match[1]), int(match[2]), bool(match[3])
    raw = path.read_bytes()
    if len(raw) > 2_000_000:
        raise ValueError("Scientific serialized request exceeds the transport limit")
    job = json.loads(raw)
    if (set(job) != old.JOB_FIELDS or job["job_id"] != path.parent.name or job["kind"] != "formal"
            or type(job["attempt"]) is not int or job["attempt"] != int(repair)
            or not isinstance(job["binding"], dict) or not isinstance(job["messages"], list)):
        raise ValueError("request envelope or job identity differs")
    binding, messages = job["binding"], job["messages"]
    prompt = science.PROMPT.read_text(encoding="utf-8").strip()
    if ((binding.get("seed"), binding.get("round"), binding.get("schema_version"), binding.get("prompt_version"),
         binding.get("arm")) != (seed, round_index, SWITCH_SCHEMA, science.SCHEMA, "Task-D-LLM-proposal")
            or not all(type(message) is dict and set(message) == {"role", "content"}
                       and isinstance(message["content"], str) for message in messages)
            or [m["role"] for m in messages] != ["system", "user"] + ["user"] * repair
            or messages[0]["content"] != prompt or binding.get("prompt_sha256") != digest(prompt)
            or binding.get("base_messages_sha256") != digest(messages[:2])):
        raise ValueError("request differs from the frozen Scientific prompt or switched schema")
    if set(binding) != BINDING_FIELDS | (REPAIR_FIELDS if repair else set()):
        raise ValueError("unexpected Scientific request binding fields")
    for field in ("checkpoint_sha256", "split_sha256", "state_sha256", "packet_sha256", "display_packet_sha256", "mapping_sha256"):
        require_hash(binding.get(field))
    wire = json.loads(messages[1]["content"])
    provenance = wire.get("acquisition_provenance")
    if (binding.get("wire_packet_sha256") != digest(wire)
            or binding.get("switch_provenance_sha256") != digest(provenance)
            or not isinstance(provenance, dict) or provenance.get("schema") != SWITCH_SCHEMA):
        raise ValueError("wire packet or switched provenance digest drift")
    base = {k: v for k, v in wire.items() if k != "acquisition_provenance"}
    display = baseline_wire.unpack_baseline_packet(base)
    # The historical pre-wire packet and its reconstructed display have separate attestations.
    if (digest(display) != binding["display_packet_sha256"]
            or baseline_wire.pack_baseline_packet(display, scales=base["initial_L333_scales_ml"]) != base):
        raise ValueError("wire does not reconstruct the frozen display packet")
    observed, candidates = _roles(base, seed, round_index, provenance)
    return job, sha256(raw).hexdigest(), observed, candidates


def _roles(wire, seed, round_index, provenance):
    labeled = L0 + round_index * BATCH
    if tuple(wire.get(k) for k in ("seed", "round", "selection_count", "observed_count", "candidate_count")) != (
        seed, round_index, BATCH, labeled, 3330 - labeled
    ) or wire["memory"].get("mode") != "M2":
        raise ValueError("switched packet differs from the R3/R4 B32 support and memory contract")
    result = []
    for role, pattern, count in (("observed", OBSERVED, labeled), ("candidates", CANDIDATE, 3330 - labeled)):
        col = wire["table_columns"][role].index("id")
        ids = [row[col] for group in wire["molecules"].values() for row in group[role]]
        if len(ids) != count or len(set(ids)) != count or any(not pattern.fullmatch(value) for value in ids):
            raise ValueError("invalid candidate or observed aliases in switched packet")
        result.append(set(ids))
    observed, candidates = result
    if {row[2:] for row in observed} & {row[2:] for row in candidates}:
        raise ValueError("observed and candidate packet roles overlap")
    batches = provenance.get("numerical_observation_batches")
    if (set(provenance) != {"schema", "last_scientific_feedback_interpretation", "numerical_observation_batches",
                            "interpretation"}
            or not isinstance(batches, list) or [item.get("source_round") for item in batches] != [0, 1, 2]):
        raise ValueError("N-origin requires the three verified archive batches")
    imported = []
    for batch in batches:
        ids = batch.get("observed_ids")
        if (set(batch) != {"source_round", "policy", "observed_ids"} or not isinstance(ids, list) or len(ids) != BATCH
                or not set(ids) <= observed or batch.get("policy") != "Current-U Gradient-IVR"):
            raise ValueError("numerical observation batch is outside the authorized observed role")
        imported.extend(ids)
    if len(set(imported)) != 3 * BATCH:
        raise ValueError("numerical origin repeats revealed aliases")
    return observed, candidates


def _first_source(job):
    seed = job["binding"]["seed"]
    source, = (row for row in read(STAGING)["states"] if row["seed"] == seed)
    encoded = (dumps({key: job[key] for key in ("binding", "messages")}, sort_keys=True) + "\n").encode()
    if (sha256(encoded).hexdigest() != source["request_file_sha256"]
            or job["binding"]["checkpoint_sha256"] != source["source_checkpoint_sha256"]
            or source["status"] != "STAGED_ONLY" or source["test_truth_access_count"] != 0):
        raise TransportStop("request does not match the archived L429 staged bytes")


def _ready(path, journal, job, request_sha):
    name = job["job_id"]
    binding = job["binding"]
    if binding["round"] == 3 and job["attempt"] == 0:
        _first_source(job)
        return
    ready = read(path.with_name("ready.json"))
    if any(ready.get(k) != v for k, v in {
        "job_id": name, "request_sha256": request_sha, "seed": binding["seed"], "round": binding["round"],
        "test_truth_access_count": 0,
    }.items()):
        raise TransportStop("EIT ready receipt does not bind the exact new request")
    parent = name.removesuffix("-repair") if job["attempt"] else name.removesuffix("-r4") + "-r3"
    choices = [parent] if job["attempt"] else [parent, parent + "-repair"]
    for candidate in choices:
        old_dir = journal / "jobs" / candidate
        terminal = old_dir / "provider_reply.json"
        if (terminal.is_file() and file_digest(terminal) == ready.get("previous_reply_file_sha256")
                and read(terminal)["request_sha256"] == ready.get("previous_request_sha256")
                and read(terminal)["status"] == "completed"):
            previous = read(old_dir / "eit_request.json")
            if job["attempt"]:
                _check_repair(job, previous, read(terminal), ready)
            else:
                if ready.get("checkpoint_sha256") != binding["checkpoint_sha256"]:
                    raise TransportStop("r4 checkpoint differs from its accepted r3 lineage")
                _check_successor(job, previous)
            return
    raise TransportStop("no prior completed immutable Scientific reply matches the ready receipt")


def _check_successor(job, previous):
    outgoing = json.loads(previous["messages"][1]["content"])
    current = json.loads(job["messages"][1]["content"])
    seed = job["binding"]["seed"]
    outgoing_provenance = outgoing["acquisition_provenance"]
    current_provenance = current["acquisition_provenance"]
    observed, candidates = _roles(outgoing, seed, 3, outgoing_provenance)
    more_observed, fewer_candidates = _roles(current, seed, 4, current_provenance)
    newly_observed = more_observed - observed
    if (job["binding"]["split_sha256"] != previous["binding"]["split_sha256"]
            or current_provenance["numerical_observation_batches"] != outgoing_provenance["numerical_observation_batches"]
            or not observed <= more_observed or not fewer_candidates <= candidates
            or newly_observed != {f"O-{value[2:]}" for value in candidates - fewer_candidates}
            or newly_observed != set(current["memory"]["latest_feedback_ids"])):
        raise TransportStop("r4 support or feedback differs from one B32 reveal from its r3 state")


def _check_repair(job, previous, reply, ready):
    binding = job["binding"]
    if ({k: v for k, v in binding.items() if k not in REPAIR_FIELDS} != previous["binding"]
            or binding["primary_request_sha256"] != reply["request_sha256"] or job["messages"][:2] != previous["messages"]):
        raise TransportStop("repair altered the primary prompt, packet or scope binding")
    instruction, serialized = job["messages"][2]["content"].rsplit("\n", 1)
    scope = json.loads(serialized)
    if (scope.get("mode") not in ("patch", "full_replan") or serialized != dumps(scope)
            or binding["repair_scope_sha256"] != digest(scope)
            or ready.get("approved_repair_scope_sha256") != digest(scope)):
        raise TransportStop("repair does not match the approved scientific scope")
    expected, _ = science.baseline.repair_message(scope)
    if scope["mode"] == "patch":
        expected = (expected.replace('even when withdrawing them with "" and [].',
                                     'with a nonempty marginal purpose and an evidence array.')
                    + " When listed, use batch_review or feedback_interpretation as top-level fields."
                    + " A replacement row needs its own nonempty purpose.")
        proposal = science._decode_main(science.parse_response(reply["text"]))
        repair_id = digest({"binding": previous["binding"], "proposal": proposal,
                            "scope": {k: v for k, v in scope.items() if k != "repair_id"}})[:20]
        if repair_id != scope.get("repair_id"):
            raise TransportStop("patch ID does not bind the original model proposal")
    else:
        repair_id = digest({"binding": previous["binding"], "scope": scope})[:20]
    if instruction != expected or binding["repair_id"] != repair_id:
        raise TransportStop("repair instruction or repair ID differs from frozen protocol")


def _complete(record, reply, lock, candidates, auth):
    identity, usage = read(lock), reply.usage
    _check_route(identity)
    if (reply.status != "completed" or reply.served_model != MODEL or not reply.response_id
            or not {"input_tokens", "output_tokens", "total_tokens"} <= usage.keys()
            or any(type(v) is not int or v < 0 for v in usage.values())
            or usage["input_tokens"] + usage["output_tokens"] != usage["total_tokens"]
            or usage["input_tokens"] > CONTEXT or usage["output_tokens"] > MAX_OUTPUT
            or usage.get("cached_tokens", 0) > usage["input_tokens"]
            or usage.get("reasoning_tokens", 0) > usage["output_tokens"]):
        raise TransportFailure("invalid_or_out_of_contract_usage")
    try:
        parsed = science.parse_response(reply.text)
        if isinstance(parsed, dict) and "candidate_ids" in parsed:
            selections = [choice["candidate_id"] for choice in science._decode_main(parsed)["choices"]]
            valid_ids = len(selections) == BATCH == len(set(selections)) and set(selections) <= candidates
        elif record["job_id"].endswith("-repair"):
            valid_ids = None  # The frozen EIT validator applies a patch to the original proposal.
        else:
            valid_ids = False
    except (ValueError, TypeError, KeyError, RecursionError):
        valid_ids = False
    pricing = auth["pricing"]
    estimate = pricing.get("fixed_per_physical_attempt_units")
    if estimate is None:
        estimate = str(_usage_estimate({"tariff": pricing}, usage))
    return {**record, "status": "completed", "model": MODEL, "model_identity": identity, "text": reply.text,
            "response_id": reply.response_id, "provider_request_id": reply.provider_request_id, "usage": usage,
            "primary_b32_ids_pass": valid_ids, "estimated_fee_units": estimate, "gateway_ledger_verified": False}


def _budget(journal, auth):
    roots = sorted((journal / "jobs").glob("*/reservation.json"))
    prior_charges = []
    for path in roots:
        record = read(path)
        debit_path = path.with_name("debit.json")
        stopped_path = path.with_name("attempt_reply.json")
        safe_retry = stopped_path.is_file() and read(stopped_path).get("safe_retry") is True
        if not debit_path.is_file() and not safe_retry:
            raise TransportStop(f"reconcile original attempt before sending another: {record['physical_job_id']}")
        if debit_path.is_file():
            debit = read(debit_path)
            if (debit.get("reservation_sha256") != file_digest(path)
                    or _amount(debit["posted_units"]) > _amount(record["budget_charge_units"])):
                raise TransportStop(f"debit exceeds the hold or drifted: {record['physical_job_id']}")
            prior_charges.append(_amount(debit["posted_units"]))
        else:
            prior_charges.append(_amount(record["budget_charge_units"]))
    spent = sum(prior_charges, Decimal(0))
    additional = _reserve_cost(auth)
    if (len(roots) >= auth["max_physical_attempts"] or spent + additional > _amount(auth["max_spend_units"])):
        raise TransportStop("authorized Scientific physical-call or aggregate cost cap exhausted")
    evidence = _fresh_balance(auth)
    if ((evidence.get("provider"), evidence.get("key_slot"), evidence.get("billing_units"),
         evidence.get("credential_binding_sha256")) != ("tremend", KEY_SLOT, BILLING_UNITS, auth["credential_binding_sha256"])
            or type(evidence.get("observed_unix")) is not int or not 0 <= int(time()) - evidence["observed_unix"] <= 90
            or _amount(evidence["available_balance_units"]) < additional):
        raise TransportStop("same-key fresh balance does not cover outstanding Scientific reservations")
    return additional, evidence


def reconcile(journal, scope, route_release, request):
    """Report posted debits matching this job's original headers or SSE request identifiers."""
    os.umask(0o077)
    journal, path = Path(journal), Path(request)
    auth, release = load_scope(scope), read(Path(route_release))
    _binding_evidence(path, journal, auth, release)
    job, request_sha, _, _ = _load_job(path)
    with operation_lock(journal):
        if read(journal / "authorization.json") != auth:
            raise TransportStop("reconciliation needs the identical Scientific scope")
        opener = build_opener(ProxyHandler({}), NoRedirect())
        with key_text(_qualified_key_path()) as secret:
            if credential_binding(secret) != auth["credential_binding_sha256"]:
                raise TransportStop("reconciliation changed logical credential")
            raw, observed = _get(opener, LOG_URL, secret, limit=MAX_LOG_BYTES, timeout=45)
        log = json.loads(raw)
        if log.get("success") is not True or not isinstance(log.get("data"), list):
            raise TransportStop("unavailable or malformed same-key log")
        results = []
        for physical in (job["job_id"], job["job_id"] + "-transport-recovery"):
            saved = journal / "jobs" / physical
            reservation = saved / "reservation.json"
            if not reservation.is_file():
                continue
            record = read(reservation)
            if record["request_sha256"] != request_sha:
                raise TransportStop("reconciliation request bytes differ from the reservation")
            debit_path = saved / "debit.json"
            if debit_path.is_file():
                results.append(read(debit_path))
                continue
            known_ids = set()
            for filename in ("http_headers.json", "sse_created.json", "sse_terminal.json", "attempt_reply.json"):
                if (saved / filename).is_file():
                    event = read(saved / filename)
                    known_ids.update(v for k, v in event.items() if k in ("provider_request_id", "oneapi_request_id")
                                     and isinstance(v, str) and v)
            hits = [row for row in log["data"] if isinstance(row, dict) and row.get("type") == 2
                    and row.get("request_id") in known_ids
                    and row.get("model_name", row.get("model")) == MODEL]
            if len(hits) != 1 or type(hits[0].get("quota")) is not int or hits[0]["quota"] < 0:
                continue
            row = hits[0]
            debit = {"physical_job_id": physical, "reservation_sha256": file_digest(reservation),
                     "request_id_sha256": digest(row["request_id"]), "posted_units": quota_units(row["quota"]),
                     "quota": row["quota"], "observed_unix": observed, "log_body_sha256": sha256(raw).hexdigest()}
            once(debit_path, debit)
            results.append(debit)
    return {"job_id": job["job_id"], "status": "RECONCILED" if results else "AWAITING_POSTED_DEBIT", "debits": results}


def _run_attempt(journal, path, job, request_sha, candidates, auth, *, recovery=False):
    name = job["job_id"] + ("-transport-recovery" if recovery else "")
    saved = journal / "jobs" / name
    record_path, terminal = saved / "reservation.json", saved / "attempt_reply.json"
    lock = journal / "provider_model_lock.json"
    if terminal.is_file():
        stored = read(terminal)
        if stored["request_sha256"] != request_sha or stored["authorization_sha256"] != digest(auth):
            raise TransportStop("terminal attempt is bound to another request or scope")
        return stored
    prepared = make_request({**job["binding"], "study_job_id": name}, 0, job["messages"], PROFILE)
    once(saved / "dispatched_request.json", prepared)
    raw, metadata = saved / "raw_provider_response.json", saved / "raw_provider_receipt.json"
    if record_path.is_file():
        record = read(record_path)
        if (record["request_sha256"], record["authorization_sha256"]) != (request_sha, digest(auth)):
            raise TransportStop("previous physical reservation differs from original scope")
        if not raw.is_file() or not metadata.is_file():
            raise TransportStop("physical request unresolved; recover captured completion or reconcile through provider")
        response, _ = old.recover_completed_response(read(raw), PROFILE, model_lock=lock, metadata=read(metadata))
        result = _complete(record, response, lock, candidates, auth)
    else:
        def no_time():
            return time() + TIMEOUTS.total_seconds + TIMEOUTS.bridge_margin_seconds >= auth["expires_unix"]

        if no_time():
            raise TransportStop("remaining window does not allow a complete Scientific request")
        pool = _pool(journal)
        with pool.attempt(prepared, PROFILE, pause=no_time) as slot:
            if slot != KEY_SLOT or file_digest(path) != request_sha or no_time():
                raise TransportStop("request bytes, key or dispatch cutoff drift")
            reserve, balance = _budget(journal, auth)
            if no_time():
                raise TransportStop("scope expired while preparing the Scientific request")
            record = {"job_id": job["job_id"], "physical_job_id": name, "request_sha256": request_sha,
                      "authorization_sha256": digest(auth), "budget_charge_units": str(reserve),
                      "wire_mode": PROFILE.wire_mode, "key_slot": slot, "credential_slot": slot,
                      "client_request_id": prepared["request_id"], "balance_receipt_sha256": digest(balance)}
            once(saved / "balance_receipt.json", balance)
            once(record_path, record)
            try:
                response = old.call_responses(prepared, PROFILE, model_lock=lock, timeouts=TIMEOUTS,
                    capture_response=lambda data: once(raw, data), capture_receipt=lambda data: once(metadata, data),
                    progress=lambda value: old._record_progress(saved, prepared["request_id"], value))
                result = _complete(record, response, lock, candidates, auth)
            except TransportFailure as error:
                reported = getattr(error, "reply_identity", None)
                retryable = (error.code in RECOVERABLE and error.retryable and not error.ambiguous and not reported
                             and not (saved / "sse_created.json").exists() and not raw.exists())
                result = {**record, "status": "stopped", "error": error.code, "ambiguous": error.ambiguous,
                          "safe_retry": retryable, "retained_identity": reported}
    once(terminal, result)
    return result


def dispatch(journal, scope, route_release, request):
    os.umask(0o077)
    journal, path = Path(journal), Path(request)
    auth, release = load_scope(scope), read(Path(route_release))
    _binding_evidence(path, journal, auth, release)
    job, request_sha, _, candidates = _load_job(path)
    name = job["job_id"]
    with operation_lock(journal):
        once(journal / "authorization.json", auth)
        once(journal / "provider_model_lock.json", release["identity"])
        _ready(path, journal, job, request_sha)
        saved = journal / "jobs" / name
        once(saved / "eit_request.json", job)
        result = _run_attempt(journal, path, job, request_sha, candidates, auth)
        settled_failure = (result.get("error") in RECONCILED_RECOVERABLE and (saved / "debit.json").is_file())
        sibling = name.removesuffix("-repair") if job["attempt"] else name + "-repair"
        if ((result.get("safe_retry") or settled_failure)
                and not (journal / "jobs" / sibling / "transport_recovery.json").exists()):
            once(saved / "transport_recovery.json", {"request_sha256": request_sha,
                 "original_attempt_sha256": file_digest(saved / "attempt_reply.json"), "reason": result["error"],
                 "original_debit_sha256": file_digest(saved / "debit.json") if settled_failure else None})
            result = _run_attempt(journal, path, job, request_sha, candidates, auth, recovery=True)
        if result["status"] != "completed":
            return {k: result[k] for k in ("job_id", "physical_job_id", "status", "error", "ambiguous")}
        once(saved / "provider_reply.json", result)
        once(path.with_name("provider_reply.json"), result)
        return {k: result[k] for k in ("job_id", "physical_job_id", "status", "usage", "primary_b32_ids_pass")}


def check(journal, scope, route_release, request):
    journal, path = Path(journal), Path(request)
    auth, release = load_scope(scope), read(Path(route_release))
    _binding_evidence(path, journal, auth, release)
    job, request_sha, observed, candidates = _load_job(path)
    _ready(path, journal, job, request_sha)
    return {"status": "CHECKED", "job_id": job["job_id"], "request_file_sha256": request_sha,
            "observed": len(observed), "candidates": len(candidates), "planned_hold_units": str(_reserve_cost(auth))}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "dispatch", "reconcile"))
    for field in ("scope", "journal", "route-release", "request"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    action = {"check": check, "dispatch": dispatch, "reconcile": reconcile}[args.action]
    result = action(args.journal, args.scope, args.route_release, args.request)
    print(dumps(result, sort_keys=True), flush=True)
    if result["status"] not in ("CHECKED", "completed", "RECONCILED"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
