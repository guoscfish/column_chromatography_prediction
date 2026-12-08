"""Dispatch immutable A1, P1 and H1 outboxes through the qualified local Responses route."""

from argparse import ArgumentParser
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from time import sleep, time

from research.llm_numerical_overnight_20261205 import gateway_dispatch as provider
from research.llm_numerical_revision_stagewise_20261206.gateway import (
    accounting as _live_accounting, worst_observed_reservation as _live_worst_reservation,
)
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, file_digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.response_schema import parse_response
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import (
    TransportConfig, TransportFailure, TransportStop, make_request, round_lock,
)
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.credentials import key_text
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.formal_contract import request_timeouts
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.key_pool import KeyPool, PoolConfig, load_pool

from . import budget_amendments as budget, funded_continuation as funded, funding_renewal
from . import recovered_gateway as recovered
from .provider_jobs import KEY_SLOT, MAX_ROUNDS, SEEDS, SHA256, WIRE_MODE, job_identity, load_envelope
from .track_b_purellm import protocol as scientific
from .track_d_agent.agent import FINAL_ADDENDUM, PLAN_PROMPT, POLICY
from .provider_stops import (
    _wire_evidence, active_provider_stop, bind_route_probe, exact_replay_source, isolate_timeout, isolated_cells,
    isolated_timeouts, record_stop, release_route_probe, released_credential_pool, same_cell_isolated,
)


SCOPE = "scientific-active-learning-agent-20261207"
AUTH_FIELDS = provider.AUTH_FIELDS | {
    "balance_evidence", "billing_units", "max_physical_attempts", "authorization_expires_unix",
    "methods", "qualification_sha256", "model_lock_sha256", "cache_creation_input_per_million",
}


def accounting(journal):
    live, booked = _live_accounting(journal)
    archived = recovered.rows(journal)
    return live + archived, booked + sum((Decimal(row["budget_charge_units"]) for row in archived), Decimal(0))


def worst_observed_reservation(journal, auth, config):
    learned = _live_worst_reservation(journal, auth, config)
    return max(learned, recovered.RESERVE_FLOOR) if (journal / recovered.MARKER).is_file() else learned


def _complete_binding(binding, fields):
    return all(isinstance(binding.get(field), str) and SHA256.fullmatch(binding[field]) for field in fields)


def load_job(path):
    request, identity, packet, request_sha = load_envelope(path.parent.name, path.read_bytes())
    messages, binding = request["messages"], request["binding"]
    if identity.method == "A1":
        prompt = (PLAN_PROMPT if identity.phase == "plan" else
                  scientific.p0.PROMPT.read_text(encoding="utf-8").strip() + FINAL_ADDENDUM)
        if (binding.get("phase"), binding.get("schema_version"), messages[0]["content"]) != (
            identity.phase, POLICY, prompt
        ) or not _complete_binding(binding, ("source_state_sha256", "fit_checkpoint_sha256", "scientific_source_sha256",
                                             "scientific_wire_sha256")):
            raise ValueError("A1 scientific prompt or checkpoint binding changed")
        if not isinstance(packet.get("scientific_state"), dict) or binding["scientific_wire_sha256"] != digest(packet["scientific_state"]):
            raise ValueError("A1 scientific wire differs from the checkpoint-bound catalog")
        if identity.phase == "final":
            ancestry = packet.get("plan_ancestry")
            tools = packet.get("tool_receipts")
            if (not isinstance(ancestry, dict) or set(ancestry) != {"job_id", "request_sha256"}
                    or ancestry["job_id"] != binding.get("plan_parent_job_id")
                    or ancestry["request_sha256"] != binding.get("plan_parent_request_sha256")
                    or not _complete_binding(binding, ("plan_parent_request_sha256", "validated_plan_sha256"))
                    or binding["validated_plan_sha256"] != digest(packet.get("scientific_plan"))
                    or not isinstance(tools, list) or not tools
                    or any(not isinstance(tool, dict) or tool.get("source_state_hash") != binding["source_state_sha256"]
                           for tool in tools)):
                raise ValueError("A1 final request has unbound plan ancestry or numerical receipts")
    else:
        if (binding.get("arm"), binding.get("schema_version"), messages[0]["content"]) != (
            identity.method, f"{scientific.VERSION}-{identity.phase}", scientific.system_prompt(identity.phase)
        ):
            raise ValueError("P1/H1 scientific prompt differs from its registered phase")
        plain = dict(packet)
        has_feedback = "quantitative_learning_state" in plain
        quantitative = plain.pop("quantitative_learning_state", None)
        if (has_feedback != (identity.method == "H1")
                or has_feedback and not isinstance(quantitative, dict)
                or binding.get("quantitative_state_sha256") != (digest(quantitative) if has_feedback else None)
                or binding.get("original_wire_packet_sha256") != digest(plain)
                or not _complete_binding(binding, ("original_binding_sha256",))):
            raise ValueError("P1/H1 quantitative exposure differs from its bound arm")
        if identity.phase == "submit":
            review = parse_response(messages[2]["content"])
            if (not isinstance(review, dict) or set(review) != {"validated_draft_plan"}
                    or not _complete_binding(binding, ("planning_binding_sha256", "planning_reply_sha256", "plan_sha256"))
                    or binding["plan_sha256"] != digest(review["validated_draft_plan"])):
                raise ValueError("P1/H1 submit has unbound validated plan")
    return request, identity, request_sha


def _finish_path(journal, job_id):
    return journal / "jobs" / job_id / "provider_reply.json"


def _parent_job(path, journal, identity, model_lock):
    incoming = path.parent.parent / identity.name / "request.json"
    terminal = _finish_path(journal, identity.name)
    if not incoming.is_file() or not terminal.is_file():
        return None
    request, confirmed, request_sha = load_job(incoming)
    reply = read(terminal)
    reservation = terminal.with_name("reservation.json")
    reserved = read(reservation) if reservation.is_file() else recovered.reply_binding(journal, identity.name)
    if reserved is None:
        raise ValueError("upstream provider receipt has no physical reservation")
    if (confirmed != identity or reply.get("request_sha256") != request_sha or reply.get("job_id") != confirmed.name
            or reserved.get("job_id") != confirmed.name or reserved.get("request_sha256") != request_sha):
        raise ValueError("upstream paid receipt differs from the parent request bytes")
    if reply.get("status") == "completed":
        _verify_route(reply, model_lock)
    return request, reply, file_digest(terminal)


def _verify_route(reply, model_lock):
    if (reply.get("model"), reply.get("key_slot"), reply.get("wire_mode"), reply.get("model_identity")) != (
        provider.MODELS["served"], KEY_SLOT, WIRE_MODE, model_lock
    ) or not reply.get("response_id"):
        raise TransportStop("completed reply differs from the qualified logical key, SSE wire or served identity")


def _parent_plan(path, journal, job, identity, model_lock):
    binding = job["binding"]
    primary = replace(identity, phase="plan", suffix=None)
    if identity.method == "A1":
        candidate = job_identity(binding["plan_parent_job_id"])
        if replace(candidate, suffix=None) != primary:
            raise ValueError("A1 final parent is outside the same seed and round")
        parent = _parent_job(path, journal, candidate, model_lock)
        if not parent or parent[1]["status"] != "completed":
            return False
        request, reply, _ = parent
        fields = ("source_state_sha256", "scientific_source_sha256", "scientific_wire_sha256", "fit_checkpoint_sha256")
        for field in fields:
            if binding[field] != request["binding"][field]:
                raise ValueError("A1 final ancestry changed the checkpoint or scientific state")
        if (binding["plan_parent_request_sha256"] != reply["request_sha256"]
                or binding["validated_plan_sha256"] != digest(parse_response(reply["text"]))):
            raise ValueError("A1 final ancestry changed the accepted paid plan")
        return True
    for suffix in (None, "repair"):
        parent = _parent_job(path, journal, replace(primary, suffix=suffix), model_lock)
        if not parent:
            continue
        request, reply, reply_sha = parent
        if reply_sha != binding["planning_reply_sha256"] or reply["status"] != "completed":
            continue
        if (binding["planning_binding_sha256"] != digest(request["binding"])
                or job["messages"][1] != request["messages"][1]
                or binding["plan_sha256"] != digest(parse_response(reply["text"]))):
            raise ValueError("P1/H1 submit ancestry changed the paid scientific state or plan")
        return True
    return False


def ready(path, journal, job, identity, model_lock):
    if identity.phase != "plan" and not _parent_plan(path, journal, job, identity, model_lock):
        return False
    if identity.suffix is None:
        return True
    primary = replace(identity, suffix=None)
    parents = [primary]
    if identity.method == "A1" and identity.suffix == "repair":
        parents.append(replace(identity, suffix="retry"))
    for candidate in parents:
        previous = _parent_job(path, journal, candidate, model_lock)
        if not previous:
            continue
        request, reply, _ = previous
        if request["binding"] != job["binding"] or request["messages"] != job["messages"][:identity.base_message_count]:
            raise ValueError("child attempt does not preserve paid scientific request bytes")
        if identity.suffix == "retry":
            return _safe_retry(reply)
        if reply["status"] == "completed":
            return True
    return False


def load_authorization(path):
    auth = read(path)
    text_fields = ("authorization_reference", "pricing_evidence", "balance_evidence", "billing_units")
    if (not isinstance(auth, dict) or auth.keys() not in (AUTH_FIELDS, AUTH_FIELDS | {budget.CHECKPOINT})
            or auth["scope"] != SCOPE
            or any(not isinstance(auth[key], str) or not auth[key].strip() for key in text_fields)
            or not _complete_binding(auth, ("qualification_sha256", "model_lock_sha256"))
            or type(auth["model_context_tokens"]) is not int or not 1 <= auth["model_context_tokens"] <= 600_000
            or type(auth["authorization_expires_unix"]) is not int or auth["authorization_expires_unix"] < 1_000_000_000):
        raise ValueError("a fresh scoped authorization needs verified pricing, balance and route evidence")
    uncached, cached, output, creation = (
        provider._number(auth[key]) for key in (
            "uncached_input_per_million",
            "cached_input_per_million", "output_per_million", "cache_creation_input_per_million",
        )
    )
    methods = auth["methods"]
    if (not 0 < uncached or not 0 <= cached <= uncached or not 0 < output or creation < 0
            or not isinstance(methods, dict) or not methods or methods.keys() - MAX_ROUNDS.keys()
            or type(auth["max_physical_attempts"]) is not int or auth["max_physical_attempts"] < 1):
        raise ValueError("invalid call count, provider tariff, balance or paid scope")
    budget.validate_envelope(auth)
    batches = 0
    for method, scope in methods.items():
        if (not isinstance(scope, dict) or scope.keys() != {"seeds", "rounds"}
                or not isinstance(scope["seeds"], list) or not scope["seeds"]
                or any(type(seed) is not int or seed not in SEEDS for seed in scope["seeds"])
                or len(set(scope["seeds"])) != len(scope["seeds"])
                or type(scope["rounds"]) is not int or not 1 <= scope["rounds"] <= MAX_ROUNDS[method]):
            raise ValueError("paid worklist must use explicit canonical seeds and round limits")
        batches += len(scope["seeds"]) * scope["rounds"] * (6 if method == "A1" else 4)
    if auth["max_physical_attempts"] > batches:
        raise ValueError("physical attempt cap exceeds the bound study worklist")
    return auth


def load_route(auth, qualification, lock):
    if file_digest(qualification) != auth["qualification_sha256"] or file_digest(lock) != auth["model_lock_sha256"]:
        raise ValueError("the route artifacts differ from those bound by the authorization")
    release, identity = read(qualification), read(lock)
    if (release.get("status"), release.get("model"), release.get("key_slot"), release.get("wire_mode")) != (
        "PASS", provider.MODELS["served"], KEY_SLOT, WIRE_MODE
    ):
        raise ValueError("route release has not qualified Tremend key_01 Responses SSE")
    expected = {"provider": "tremend", "requested_model": provider.MODELS["requested"],
                "served_model": provider.MODELS["served"], "requested_reasoning_effort": "xhigh",
                "reported_reasoning_effort": "xhigh"}
    if (identity.keys() != expected.keys() | {"reported_model_version"}
            or {key: identity[key] for key in expected} != expected):
        raise ValueError("model identity lock does not match qualified Astra/xhigh")
    return release, identity


def _active_authorization(journal):
    start = journal / "paid_authorization.json"
    if not start.is_file():
        return None, 0
    current = read(start)
    amendments = sorted((journal / "authorizations").glob("*.json"))
    for index, path in enumerate(amendments, 1):
        changed = read(path)
        if (path.stem != f"{index:04d}" or changed["previous_sha256"] != digest(current)
                or changed["authorization_sha256"] != digest(changed["authorization"])):
            raise ValueError("paid authorization ancestry changed")
        current = changed["authorization"]
    return current, len(amendments)


def bind_authorization(journal, auth, *, extend=False, credential_binding=None):
    current, index = _active_authorization(journal)
    if current == auth:
        return
    budget.enforce_legacy_ceiling(auth)
    funded = budget.CHECKPOINT in auth
    if current is None:
        if funded or (journal / recovered.MARKER).is_file():
            raise TransportStop("a funded or recovered journal requires the original authorization lineage")
        once(journal / "paid_authorization.json", auth)
        return
    if not extend:
        raise TransportStop("a different paid authorization requires an explicit cumulative extension")
    if budget.CHECKPOINT in current and not funded:
        raise TransportStop("a funded cumulative authorization cannot revert to legacy funding")
    ancestors = (read(path)["previous_sha256"] for path in (journal / "authorizations").glob("*.json"))
    if digest(auth) in ancestors:
        raise TransportStop("a superseded authorization cannot be reactivated")
    fixed = {
        "scope", "billing_units", "model_context_tokens", "qualification_sha256", "model_lock_sha256",
        "uncached_input_per_million", "cached_input_per_million", "cache_creation_input_per_million",
        "output_per_million",
    }
    if any(auth[key] != current[key] for key in fixed):
        raise TransportStop("authorization extension must preserve the verified route and tariff")
    rows, used = accounting(journal)
    if (any(not row["terminal"] for row in rows) or active_provider_stop(journal) is not None
            or auth["max_physical_attempts"] <= len(rows) or Decimal(auth["max_spend_units"]) <= used):
        raise TransportStop("existing calls must have terminal receipts and the cumulative limits must cover more work")
    if funded:
        renewal = auth[budget.CHECKPOINT].get(budget.RENEWAL)
        if renewal is not None:
            funding_renewal.validate_link(funding_renewal.load(journal, auth), auth, current, now=time())
        elif budget.RENEWAL in current.get(budget.CHECKPOINT, {}):
            raise TransportStop("a budget-only amendment must retain the verified renewed GPU proof")
        elif auth["authorization_expires_unix"] > current["authorization_expires_unix"]:
            raise TransportStop("a later funded cutoff requires explicit user and live GPU renewal evidence")
        evidence = budget.load_balance_evidence(journal, auth[budget.CHECKPOINT]["balance_evidence_sha256"])
        budget.validate_opening(auth, current, rows, used, evidence, expected_credential=credential_binding, now=time())
    once(journal / "authorizations" / f"{index + 1:04d}.json", {
        "previous_sha256": digest(current), "authorization_sha256": digest(auth), "authorization": auth,
    })


def _within_scope(identity, auth):
    scope = auth["methods"].get(identity.method)
    return scope is not None and identity.seed in scope["seeds"] and identity.round < scope["rounds"]


def _safe_retry(reply):
    return (reply.get("status") == "stopped" and reply.get("retry_safe") is True
            and not reply.get("ambiguous") and not reply.get("response_id")
            and not reply.get("provider_request_id"))


def _upper_billing(auth):
    """Reserve possible cache creation as additive when that breakdown is absent."""
    return {**auth, "uncached_input_per_million": str(
        Decimal(auth["uncached_input_per_million"]) + Decimal(auth["cache_creation_input_per_million"])
    )}


def _bound_charge(reply, auth):
    possible = reply.get("usage") or reply.get("sse_terminal") or {}
    charge = Decimal(reply["budget_charge_units"])
    if all(type(possible.get(key)) is int and possible[key] >= 0 for key in ("input_tokens", "output_tokens")):
        charge = max(charge, provider._cost(_upper_billing(auth), {
            "input_tokens": possible["input_tokens"], "output_tokens": possible["output_tokens"],
        }))
    return {**reply, "budget_charge_units": str(charge),
            "budget_charge_includes_possible_cache_creation": bool(Decimal(auth["cache_creation_input_per_million"]))}


def reservation_amount(journal, auth, config, identity, *, funding=None):
    if not _within_scope(identity, auth):
        raise TransportStop("request is outside the physically authorized method, seed or round")
    rows, used = accounting(journal)
    if any(not row["terminal"] for row in rows):
        raise TransportStop("an unresolved physical reservation requires provider reconciliation")
    if len(rows) >= auth["max_physical_attempts"]:
        raise TransportStop("verified physical-call budget exhausted")
    if any(row["job_id"] == identity.name for row in rows):
        raise TransportStop("request has already received a physical reservation")
    reserve = worst_observed_reservation(journal, _upper_billing(auth), config)
    if used + reserve > Decimal(auth["max_spend_units"]):
        raise TransportStop("verified balance or authorized spend cannot cover the next worst-case reservation")
    if budget.CHECKPOINT in auth:
        if funding is None:
            raise TransportStop("a funded physical reservation needs fresh same-account balance evidence")
        evidence, credential_binding = funding
        try:
            budget.validate_live_reservation(auth, rows, used, reserve, evidence,
                                             expected_credential=credential_binding, now=time())
        except ValueError as error:
            raise funded.FundingUnavailable(str(error)) from None
    return reserve


def dispatch(path, journal, auth, config, timeouts, pool, lock, *, deadline, route_probe=None, funding=None):
    job, identity, request_sha = load_job(path)
    if not _within_scope(identity, auth):
        raise TransportStop("request is outside the physically authorized method, seed or round")
    if same_cell_isolated(journal, identity):
        raise TransportStop("this trajectory round is isolated after a provider incident")
    saved = journal / "jobs" / identity.name
    record_path, terminal = saved / "reservation.json", saved / "provider_reply.json"
    model_lock = read(lock)
    if terminal.is_file():
        reply = read(terminal)
        if reply["request_sha256"] != request_sha or reply["job_id"] != identity.name:
            raise ValueError("terminal paid attempt belongs to different request bytes")
    elif record_path.is_file():
        record = read(record_path)
        if record["request_sha256"] != request_sha or record["authorization_sha256"] != digest(auth):
            raise ValueError("prior physical reservation belongs to different request bytes or authorization")
        raw = saved / "raw_provider_response.json"
        metadata = saved / "raw_provider_receipt.json"
        if not raw.is_file() or not metadata.is_file():
            raise TransportStop("prior physical attempt lacks terminal evidence; reconcile before any retry")
        stored = read(saved / "dispatched_request.json")
        resumed_config = TransportConfig(**stored["configuration"])
        expected = make_request({**job["binding"], "study_job_id": identity.name}, job["attempt"], job["messages"], config)
        if resumed_config != config or stored != expected:
            raise ValueError("saved transport request differs from the original frozen job")
        try:
            recovered_reply, observed_identity = provider.recover_completed_response(
                read(raw), resumed_config, model_lock=lock, metadata=read(metadata)
            )
            reply = provider._completed(record, recovered_reply, observed_identity, auth, resumed_config)
        except TransportFailure as error:
            raise TransportStop("existing physical attempt requires provider reconciliation") from error
        reply = _bound_charge(reply, auth)
    else:
        if not ready(path, journal, job, identity, model_lock):
            return "WAITING_FOR_PARENT"
        if time() + timeouts.total_seconds + timeouts.bridge_margin_seconds >= deadline:
            return "WAITING_FOR_LEASE_WINDOW"
        if active_provider_stop(journal) is not None:
            if route_probe is None or route_probe != bind_route_probe(
                journal, route_probe["stopped_job_id"], identity.name, request_sha, auth, config.max_output_tokens,
            ):
                raise TransportStop("qualified route is stopped; only the bound independent probe can dispatch")
        prepared = make_request({**job["binding"], "study_job_id": identity.name}, job["attempt"], job["messages"], config)
        once(saved / "dispatched_request.json", prepared)
        with pool.attempt(prepared, config, pause=lambda: time() + timeouts.total_seconds + timeouts.bridge_margin_seconds >= deadline) as slot:
            if slot != KEY_SLOT:
                raise TransportStop("callback did not acquire the authorized logical key")
            if file_digest(path) != request_sha:
                raise ValueError("outbox request bytes changed before the physical send")
            reserve = reservation_amount(journal, auth, config, identity, funding=funding)
            if (journal / recovered.MARKER).is_file():
                recovered.require_credential(journal, pool.config.keys.get(KEY_SLOT))
            record = {"job_id": identity.name, "request_sha256": request_sha, "kind": "formal",
                      "attempt": job["attempt"], "proposal_group": identity.primary, "reserved_units": str(reserve),
                      "wire_mode": WIRE_MODE, "credential_slot": slot, "authorization_sha256": digest(auth),
                      "reserved_at_utc": datetime.now(timezone.utc).isoformat()}
            if funding is not None:
                record["balance_evidence_sha256"] = digest(funding[0])
            once(record_path, record)
            reply = _bound_charge(provider._submit(saved, prepared, record, auth, config, timeouts, lock), auth)
    if reply["status"] == "completed":
        _verify_route(reply, model_lock)
    once(terminal, reply)
    once(path.with_name("provider_reply.json"), reply)
    if reply["status"] != "completed" and not _safe_retry(reply):
        record_stop(journal, {"job_id": identity.name, "request_sha256": request_sha,
                              "status": reply["status"], "provider_error": reply.get("error"),
                              "ambiguous": reply.get("ambiguous")})
        raise TransportStop("provider stopped; preserved the physical receipt and reserved charge")
    return reply["status"]


def replay_exact(path, journal, auth, config, timeouts, pool, lock, *, deadline, funding=None):
    """Reissue the same definitive wrong-effort A1 final, at most once, after route proof."""
    job, identity, request_sha = load_job(path)
    name = identity.name
    original, original_reserve, qualification = exact_replay_source(journal, name)
    if active_provider_stop(journal) is not None or not _within_scope(identity, auth):
        raise TransportStop("the independently qualified route and original authorized cell are required")
    model_lock = read(lock)
    if not ready(path, journal, job, identity, model_lock):
        raise TransportStop("the original paid scientific plan does not bind the exact final")
    saved = journal / "jobs" / name
    existing = read(saved / "dispatched_request.json")
    frozen = make_request({**job["binding"], "study_job_id": name}, job["attempt"], job["messages"], config)
    if existing != frozen or original["request_sha256"] != request_sha:
        raise ValueError("exact replay must preserve the full paid request bytes and transport profile")
    retry_id = job_identity(name + "-retry")
    retry = make_request({**frozen["binding"], "study_job_id": retry_id.name,
                          "exact_replay_of": frozen["request_id"]}, job["attempt"], job["messages"], config)
    if (retry["payload"] != frozen["payload"] or retry["configuration"] != frozen["configuration"]
            or retry["logical_index"] != frozen["logical_index"] or retry["request_id"] == frozen["request_id"]):
        raise ValueError("exact replay did not preserve the wire payload with a new physical client ID")
    retry_root = journal / "jobs" / retry_id.name
    reservation = retry_root / "reservation.json"
    terminal = retry_root / "provider_reply.json"
    qualification_path = journal / "provider_stop_dispositions" / f"{name}.json"
    plan = {"original_job_id": name, "physical_job_id": retry_id.name, "request_sha256": request_sha,
            "wire_payload_sha256": frozen["payload_sha256"], "original_client_request_id": frozen["request_id"],
            "replay_client_request_id": retry["request_id"], "authorization_sha256": digest(auth),
            "original_provider_reply_sha256": file_digest(saved / "provider_reply.json"),
            "qualification_sha256": file_digest(qualification_path),
            "qualified_job_id": qualification["qualified_job_id"],
            "qualified_reply_sha256": qualification["qualified_reply_sha256"],
            "model_lock_sha256": file_digest(lock), "model_context_tokens": auth["model_context_tokens"],
            "max_output_tokens": config.max_output_tokens}
    replay_plan_path = journal / "exact_replays" / f"{name}.json"
    if not replay_plan_path.is_file() and (reservation.is_file() or terminal.is_file()):
        raise ValueError("the only replay slot was already reserved")
    once(replay_plan_path, plan)
    once(retry_root / "dispatched_request.json", retry)
    if reservation.is_file():
        reserved = read(reservation)
        if (reserved.get("exact_replay_sha256") != file_digest(replay_plan_path)
                or reserved.get("authorization_sha256") != digest(auth)
                or reserved.get("request_sha256") != request_sha):
            raise TransportStop("prior replay reservation differs from its frozen authorization and packet")
        if terminal.is_file():
            response = read(terminal)
        else:
            raw, metadata = (retry_root / file for file in ("raw_provider_response.json", "raw_provider_receipt.json"))
            if not (raw.is_file() and metadata.is_file()):
                raise TransportStop("in-flight or unresolved replay cannot be resubmitted")
            recovered_reply, observed = provider.recover_completed_response(
                read(raw), config, model_lock=lock, metadata=read(metadata),
            )
            response = _bound_charge(provider._completed(reserved, recovered_reply, observed, auth, config), auth)
    else:
        if terminal.is_file():
            raise ValueError("a definitive replay reply requires its own physical reservation")
        if time() + timeouts.total_seconds + timeouts.bridge_margin_seconds >= deadline:
            raise TransportStop("the exact replay cannot fit the remaining verified lease")
        with pool.attempt(retry, config, pause=lambda: time() + timeouts.total_seconds + timeouts.bridge_margin_seconds >= deadline) as slot:
            if slot != KEY_SLOT or file_digest(path) != request_sha:
                raise TransportStop("logical key or original request bytes changed before exact replay")
            amount = reservation_amount(journal, auth, config, retry_id, funding=funding)
            if (journal / recovered.MARKER).is_file():
                recovered.require_credential(journal, pool.config.keys.get(KEY_SLOT))
            reserved = {"job_id": retry_id.name, "request_sha256": request_sha, "kind": "formal_exact_replay",
                        "attempt": 1, "proposal_group": retry_id.primary, "reserved_units": str(amount),
                        "wire_mode": WIRE_MODE, "credential_slot": slot, "authorization_sha256": digest(auth),
                        "exact_replay_sha256": file_digest(replay_plan_path),
                        "reserved_at_utc": datetime.now(timezone.utc).isoformat()}
            if funding is not None:
                reserved["balance_evidence_sha256"] = digest(funding[0])
            once(reservation, reserved)
            response = _bound_charge(provider._submit(retry_root, retry, reserved, auth, config, timeouts, lock), auth)
    once(terminal, response)
    if response["status"] != "completed":
        record_stop(journal, {"job_id": retry_id.name, "request_sha256": request_sha,
                              "status": response["status"], "provider_error": response.get("error"),
                              "ambiguous": response.get("ambiguous")})
        raise TransportStop("the one exact replay stopped; both charges and the global route stop are preserved")
    _verify_route(response, model_lock)
    proven, physical_reserve, _, _, metadata, _ = _wire_evidence(journal, retry_id.name)
    usage = proven["usage"]
    replayed_at = datetime.fromisoformat(physical_reserve["reserved_at_utc"])
    if (proven != response or metadata.get("reported_reasoning_effort") != "xhigh"
            or metadata.get("model_version") != model_lock.get("reported_model_version")
            or replayed_at <= datetime.fromisoformat(qualification["qualified_reserved_at_utc"])
            or replayed_at <= datetime.fromisoformat(original_reserve["reserved_at_utc"])
            or usage["input_tokens"] > auth["model_context_tokens"] or usage["output_tokens"] > config.max_output_tokens
            or usage["input_tokens"] + usage["output_tokens"] != usage["total_tokens"]):
        raise TransportStop("exact replay lacks complete, later, under-cap Astra/xhigh evidence")
    sidecar = {**response, "job_id": name,
               "exact_replay": {**plan, "physical_provider_reply_sha256": file_digest(terminal),
                                "route_disposition": qualification}}
    once(saved / "reconciled_provider_reply.json", sidecar)
    once(path.with_name("reconciled_provider_reply.json"), sidecar)
    return sidecar


def _pending(outboxes, selected):
    jobs = {}
    for outbox in outboxes:
        for path in outbox.glob("*/request.json"):
            if selected and path.parent.name != selected:
                continue
            identity = job_identity(path.parent.name)
            if identity.name in jobs:
                raise ValueError("the same physical job appears under multiple outboxes")
            jobs[identity.name] = path
    return sorted(jobs.values(), key=lambda path: (
        (identity := job_identity(path.parent.name)).round, identity.phase == "plan",
        identity.seed, identity.method, identity.suffix is not None,
    ))


def _public_status(journal):
    rows, used = accounting(journal)
    auth, revisions = _active_authorization(journal)
    auth = auth or {}
    return {"scope": SCOPE, "physical_attempts": len(rows), "max_physical_attempts": auth.get("max_physical_attempts"),
            "budget_charge_units": str(used), "max_spend_units": auth.get("max_spend_units"),
            "authorization_extensions": revisions,
            "billing_units": auth.get("billing_units"), "stop": active_provider_stop(journal),
            "isolated_timeouts": [{key: value[key] for key in ("job_id", "cell", "budget_charge_units")}
                                  for value in isolated_timeouts(journal)],
            "route_requalifications": [{key: value[key] for key in
                                        ("job_id", "cell", "qualified_job_id", "budget_charge_units", "disposition")}
                                       for value in isolated_cells(journal) if "qualified_job_id" in value],
            "jobs": [{key: row[key] for key in ("job_id", "terminal", "budget_charge_units")} for row in rows]}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("dispatch", "status", "isolate-timeout", "requalify", "replay-exact"))
    cli.add_argument("--journal", type=Path, required=True)
    cli.add_argument("--outbox", type=Path, action="append", default=[])
    for key in ("authorization", "qualification", "model-lock"):
        cli.add_argument("--" + key, type=Path)
    cli.add_argument("--deadline-unix", type=int)
    cli.add_argument("--job-id")
    cli.add_argument("--stop-job")
    cli.add_argument("--lookup-http-status", type=int)
    cli.add_argument("--available-units", type=Decimal)
    cli.add_argument("--watch", action="store_true")
    cli.add_argument("--extend-authorization", action="store_true")
    funding = cli.add_mutually_exclusive_group()
    funding.add_argument("--live-balance-evidence-sha256")
    funding.add_argument("--refresh-live-balance", action="store_true")
    args = cli.parse_args()
    if args.mode == "status":
        print(dumps(_public_status(args.journal)))
        return
    if args.mode == "isolate-timeout":
        if args.job_id is None or args.lookup_http_status is None or args.available_units is None:
            cli.error("isolating a timeout needs the exact job and its same-account read-only lookup")
        with round_lock(args.journal):
            auth, _ = _active_authorization(args.journal)
            if auth is None or auth["authorization_expires_unix"] <= time():
                raise TransportStop("an active cumulative authorization is required")
            _, used = accounting(args.journal)
            result = isolate_timeout(args.journal, args.job_id, lookup_status=args.lookup_http_status,
                                     available_units=args.available_units,
                                     remaining_cap=max(Decimal(0), Decimal(auth["max_spend_units"]) - used))
            print(dumps({key: result[key] for key in ("job_id", "cell", "disposition", "budget_charge_units")}))
        return
    if not args.outbox or not all((args.authorization, args.qualification, args.model_lock, args.deadline_unix)):
        cli.error("dispatch requires an outbox, verified authorization, qualification, model lock and cutoff")
    if args.mode == "requalify" and (
        args.job_id is None or args.stop_job is None or args.watch or args.extend_authorization
    ):
        cli.error("requalify requires one independent plan, the active stopped job and the current authorization")
    if args.mode == "replay-exact" and (
        args.job_id != "a1-adaptive-157-r0-final" or args.watch or args.extend_authorization or args.stop_job
    ):
        cli.error("replay-exact requires the original scoped A1 final and current cumulative authorization")
    if args.job_id:
        job_identity(args.job_id)
    auth = load_authorization(args.authorization)
    has_checkpoint = budget.CHECKPOINT in auth
    supplied_balance = args.live_balance_evidence_sha256 or args.refresh_live_balance
    if supplied_balance and not has_checkpoint:
        cli.error("live funding evidence is for funded cumulative authorizations")
    if has_checkpoint and (args.watch or not args.job_id or not supplied_balance):
        cli.error("a funded dispatch requires one explicit job and a fresh balance snapshot")
    release, identity = load_route(auth, args.qualification, args.model_lock)
    deadline = min(args.deadline_unix, auth["authorization_expires_unix"])
    if deadline <= time():
        raise TransportStop("paid authorization or operation window has elapsed")
    profile = read(provider.PROFILE)
    config = replace(TransportConfig(**profile["transport"]), wire_mode=WIRE_MODE)
    if not provider.sdk_status(config)["matches"]:
        raise TransportStop("local SDK does not match the qualified SSE profile")
    timeouts = request_timeouts(profile)
    try:
        credentials = load_pool(provider.TREMEND_KEYS)
    except (OSError, ValueError):
        if (args.journal / recovered.MARKER).is_file():
            raise recovered.CredentialUnavailable("configured key_01 is unavailable for the recovered account") from None
        raise
    if KEY_SLOT not in credentials.keys or not credentials.status()[KEY_SLOT]["permissions_ok"]:
        if (args.journal / recovered.MARKER).is_file():
            raise recovered.CredentialUnavailable("configured key_01 is unavailable for the recovered account")
        raise TransportStop("the qualified logical key is unavailable")
    with round_lock(args.journal):
        recovered.require_credential(args.journal, credentials.keys.get(KEY_SLOT))
        funding, credential = None, None
        if has_checkpoint:
            if args.refresh_live_balance:
                current, _ = _active_authorization(args.journal)
                if current != auth:
                    raise funded.FundingUnavailable("bind the prepared funding amendment before dispatch")
                _, evidence = funded.refresh_locked(args.journal, auth)
                credential = evidence["credential_binding_sha256"]
            else:
                with key_text(credentials.keys[KEY_SLOT]) as secret:
                    credential = budget.credential_binding(secret)
                evidence = budget.load_balance_evidence(args.journal, args.live_balance_evidence_sha256)
                report = read(args.journal / "balance_evidence" / f"{evidence['provider_report_sha256']}.provider.json")
                funded._verify_report(report, evidence)
            funding = (evidence, credential)
        bind_authorization(args.journal, auth, extend=args.extend_authorization, credential_binding=credential)
        once(args.journal / "route_release.json", release)
        lock = args.journal / "provider_model_lock.json"
        once(lock, identity)
        pool_cfg = PoolConfig(1, {KEY_SLOT: credentials.keys[KEY_SLOT]})
        if args.mode == "requalify":
            paths = _pending(args.outbox, args.job_id)
            if len(paths) != 1:
                raise ValueError("the exact independent plan is missing from the local outbox")
            path = paths[0]
            _, planned, request_sha = load_job(path)
            if not _within_scope(planned, auth):
                raise TransportStop("independent route probe falls outside the current cumulative worklist")
            binding = bind_route_probe(args.journal, args.stop_job, planned.name, request_sha, auth,
                                       config.max_output_tokens)
            pool = KeyPool(args.journal / binding["credential_pool"], pool_cfg)
            pool.prepare()
            outcome = dispatch(path, args.journal, auth, config, timeouts, pool, lock,
                               deadline=deadline, route_probe=binding, funding=funding)
            if outcome != "completed":
                raise TransportStop(f"independent route probe has no qualified completion ({outcome})")
            proven = release_route_probe(args.journal, binding)
            print(dumps({key: proven[key] for key in ("job_id", "qualified_job_id", "disposition")}), flush=True)
            return
        pool = KeyPool(args.journal / released_credential_pool(args.journal), pool_cfg)
        pool.prepare()
        if args.mode == "replay-exact":
            paths = _pending(args.outbox, args.job_id)
            if len(paths) != 1:
                raise ValueError("the exact original A1 final is missing from the local outbox")
            replayed = replay_exact(paths[0], args.journal, auth, config, timeouts, pool, lock,
                                    deadline=deadline, funding=funding)
            print(dumps({"job_id": replayed["job_id"], "physical_job_id": replayed["exact_replay"]["physical_job_id"],
                         "status": replayed["status"], "budget_charge_units": replayed["budget_charge_units"]}),
                  flush=True)
            return
        while True:
            for path in _pending(args.outbox, args.job_id):
                job = job_identity(path.parent.name)
                if not _within_scope(job, auth) or path.with_name("provider_reply.json").is_file():
                    continue
                result = dispatch(path, args.journal, auth, config, timeouts, pool, lock,
                                  deadline=deadline, funding=funding)
                print(f"{job.name}: {result}", flush=True)
            if not args.watch or time() + timeouts.total_seconds + timeouts.bridge_margin_seconds >= deadline:
                return
            sleep(2)


if __name__ == "__main__":
    try:
        main()
    except funded.FundingUnavailable as error:
        print(dumps({"status": "FUNDED_BALANCE_UNAVAILABLE", "reason": str(error)}))
        raise SystemExit(funded.FUNDING_UNAVAILABLE_EXIT) from None
    except recovered.CredentialUnavailable as error:
        print(dumps({"status": "RECOVERED_CREDENTIAL_UNAVAILABLE", "reason": str(error)}))
        raise SystemExit(recovered.CREDENTIAL_UNAVAILABLE_EXIT) from None
