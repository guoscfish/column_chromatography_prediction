"""Relay and dispatch only the frozen A1 and B revision requests."""

from argparse import ArgumentParser
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from time import sleep, time
from types import SimpleNamespace

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, file_digest, once, read


A_JOB = re.compile(r"a1?-formal-B-(157|887|2357|6101|12203)-r([3-9])(-repair)?\Z")
B_JOB = re.compile(r"b-formal-([EF])-(157|887|2357|6101|12203)-r0(-repair)?\Z")
SUPPLEMENTAL_A_JOB = re.compile(r"a1-formal-B-2357-r[5-9](-repair)?\Z")
SCOPE = "stagewise-revision-20261206"
MODULE = "research.llm_numerical_revision_stagewise_20261206.gateway"
KEY_SLOT = "key_01"
WIRE_MODE = "responses_stream"
PRIORITY = ("b", "a")
ROUTE_STOPS = {"served_model_mismatch", "served_reasoning_effort_mismatch", "provider_identity_drift",
               "provider_context_rejected", "provider_model_rejected", "provider_reasoning_rejected"}
SSE_INTERRUPTION = {"sse_missing_completion", "sse_frame_error", "timeout", "connection_interrupted"}
OUTPUT_OVERFLOW = "invalid_or_out_of_contract_usage"
REPLAYABLE_STOPS = {"served_reasoning_effort_mismatch", OUTPUT_OVERFLOW} | SSE_INTERRUPTION


def cutoff(args):
    path = args.deadline_file
    deadline = args.deadline if path is None else int(path.read_text().strip())
    if not isinstance(deadline, int) or deadline < 1_000_000_000:
        raise ValueError("expected a verified lease cutoff in Unix seconds")
    return deadline


def bucket(job_id):
    if A_JOB.fullmatch(job_id):
        return "a"
    if B_JOB.fullmatch(job_id):
        return "b"
    raise ValueError("job outside the authorized A1/E/F worklist")


def load_job(path):
    from research.llm_numerical_overnight_20261205 import gateway_dispatch as old
    from .revision_protocol import load_revision_job

    target = bucket(path.parent.name)
    if target == "b":
        return load_revision_job(path)
    job = old._load_job(path)
    seed, stage, repair = A_JOB.fullmatch(job["job_id"]).groups()
    if (job["kind"] != "formal" or job["binding"]["seed"] != int(seed)
            or job["binding"]["round"] != int(stage) or job["attempt"] != int(bool(repair))):
        raise ValueError("A1 job identity differs from original protocol binding")
    if SUPPLEMENTAL_A_JOB.fullmatch(job["job_id"]) and int(stage) == 5 and not repair:
        previous = read(path.parent.with_name("a-formal-B-2357-r5") / "request.json")
        if {**job, "job_id": previous["job_id"]} != previous:
            raise ValueError("supplemental L493 request must use the exact previous scientific payload")
    return job


def authorization(path):
    from research.llm_numerical_overnight_20261205 import gateway_dispatch as old

    auth = read(path)
    if (auth.keys() != old.AUTH_FIELDS or auth["scope"] != SCOPE
            or not auth["authorization_reference"] or not auth["pricing_evidence"]
            or not 0 < Decimal(auth["max_spend_units"]) <= 90
            or auth["model_context_tokens"] != 600000
            or [Decimal(auth[key]) for key in ("uncached_input_per_million", "cached_input_per_million",
                                             "output_per_million")] != [Decimal("3.20"), Decimal("0.16"), Decimal("16.00")]):
        raise ValueError("an independent user authorization with the recorded route tariff is required")
    return auth


def accounting(journal):
    """Count each physical receipt once, including the original stopped attempt."""
    rows = []
    auth_path = journal / "paid_authorization.json"
    auth = read(auth_path) if auth_path.is_file() else None
    for path in sorted(journal.glob("jobs/*/reservation.json")):
        reservation = read(path)
        final = path.with_name("provider_reply.json")
        charge = Decimal(read(final)["budget_charge_units"] if final.is_file() else reservation["reserved_units"])
        event = path.with_name("sse_terminal.json")
        if auth and event.is_file():
            evidence = read(event)
            if all(isinstance(evidence.get(key), int) and evidence[key] >= 0 for key in ("input_tokens", "output_tokens")):
                charge = max(charge, (evidence["input_tokens"] * Decimal(auth["uncached_input_per_million"])
                                      + evidence["output_tokens"] * Decimal(auth["output_per_million"])) / 1_000_000)
        rows.append({**reservation, "budget_charge_units": str(charge), "terminal": final.is_file()})
    return rows, sum((Decimal(row["budget_charge_units"]) for row in rows), Decimal(0))


def worst_observed_reservation(journal, auth, config):
    """Reserve against recorded provider overruns without changing the request's output limit."""
    observed = [read(path).get("output_tokens") for path in (journal / "jobs").glob("*/sse_terminal.json")]
    peak = max([config.max_output_tokens] + [n for n in observed if isinstance(n, int)])
    output = (6 * peak + 4) // 5 if peak > config.max_output_tokens else peak
    return (auth["model_context_tokens"] * Decimal(auth["uncached_input_per_million"])
            + output * Decimal(auth["output_per_million"])) / 1_000_000


def ready(path, job, journal):
    if job["attempt"]:
        primary = path.parent.with_name(job["job_id"].removesuffix("-repair"))
        prior_dir = journal / "jobs" / primary.name
        prior = prior_dir / "reconciled_provider_reply.json"
        if not prior.is_file():
            prior = prior_dir / "provider_reply.json"
        if (not prior.is_file() or read(prior)["status"] != "completed"
                or read(prior)["request_sha256"] != file_digest(primary / "request.json")):
            return False
        baseline = load_job(primary / "request.json")
        if baseline["binding"] != job["binding"] or baseline["messages"] != job["messages"][:2]:
            raise ValueError("repair differs from the paid frozen primary input")
    if bucket(job["job_id"]) == "b" and job["attempt"] == 0:
        arm, seed, _ = B_JOB.fullmatch(job["job_id"]).groups()
        other = "F" if arm == "E" else "E"
        path = path.parent.with_name(f"b-formal-{other}-{seed}-r0") / "request.json"
        if not path.is_file():
            return False
        counterpart = load_job(path)
        if (counterpart["binding"]["common_revision_input_sha256"] != job["binding"]["common_revision_input_sha256"]
                or counterpart["binding"]["original_binding_sha256"] != job["binding"]["original_binding_sha256"]):
            raise ValueError("E/F did not freeze the same science input")
    return True


def dispatch(path, journal, auth, config, timeouts, pool, model_lock):
    from research.llm_numerical_overnight_20261205 import gateway_dispatch as old
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportStop, make_request

    job = load_job(path)
    job_id, request_sha = job["job_id"], file_digest(path)
    saved = journal / "jobs" / job_id
    terminal = saved / "provider_reply.json"
    reservation = saved / "reservation.json"
    if terminal.exists():
        reply = read(terminal)
        if reply["request_sha256"] != request_sha:
            raise ValueError("previously submitted request bytes differ")
    elif reservation.exists():
        record = read(reservation)
        raw, meta = saved / "raw_provider_response.json", saved / "raw_provider_receipt.json"
        if record["request_sha256"] != request_sha:
            raise ValueError("reserved authorization no longer binds the request")
        if not (raw.is_file() and meta.is_file()):
            print(f"{job_id}: unresolved prior dispatch, reserved once", flush=True)
            return False
        completed, identity = old.recover_completed_response(read(raw), config, model_lock=model_lock,
                                                              metadata=read(meta))
        reply = old._completed(record, completed, identity, auth, config)
    else:
        if not ready(path, job, journal):
            return False
        rows, used = accounting(journal)
        group = job_id.removesuffix("-repair")
        if any(row["proposal_group"] == group and row["attempt"] == job["attempt"] for row in rows):
            raise TransportStop("the planned physical attempt already has a reservation")
        reserve = worst_observed_reservation(journal, auth, config)
        if used + reserve > Decimal(auth["max_spend_units"]):
            raise TransportStop("the remaining authorization cannot cover the dispatch reservation")
        new_request = make_request({**job["binding"], "stagewise_job_id": job_id},
                                   job["attempt"], job["messages"], config)
        once(saved / "dispatched_request.json", new_request)
        with pool.attempt(new_request, config) as credential:
            if credential != KEY_SLOT:
                raise TransportStop("dispatcher must retain the qualified logical key")
            record = {"job_id": job_id, "request_sha256": request_sha, "kind": "formal",
                      "attempt": job["attempt"], "proposal_group": group, "reserved_units": str(reserve),
                      "wire_mode": WIRE_MODE, "credential_slot": credential,
                      "authorization_sha256": digest(auth), "reserved_at_utc": datetime.now(timezone.utc).isoformat()}
            once(reservation, record)
            reply = old._submit(saved, new_request, record, auth, config, timeouts, model_lock)
    once(terminal, reply)
    once(path.with_name("provider_reply.json"), reply)
    print(f"{job_id}: {reply['status']}", flush=True)
    if reply["status"] == "stopped" and reply.get("error") in ROUTE_STOPS:
        raise TransportStop("qualified provider route changed")
    return True


def dispatch_order(path):
    job_id = path.parent.name
    match = B_JOB.fullmatch(job_id)
    if match:
        arm, seed, repair = match.groups()
        return (0, int(seed), arm, not bool(repair))
    seed, stage, repair = A_JOB.fullmatch(job_id).groups()
    # Release actual L525 forks while the other seeds' API calls are pending.
    return (1 if int(stage) <= 5 else 2, int(seed), int(stage), not bool(repair))


def verifies_interrupted_stream(directory, stopped, request, config):
    created_path = directory / "sse_created.json"
    if not created_path.is_file():
        return False
    created = read(created_path)
    return (stopped.get("ambiguous") and created.get("model") == config.served_model
            and created.get("reported_reasoning_effort") == "xhigh"
            and created.get("client_request_id") == request["request_id"]
            and not (directory / "raw_provider_response.json").exists()
            and not (directory / "raw_provider_receipt.json").exists())


def verifies_provider_output_overflow(directory, request, config):
    event_path = directory / "sse_terminal.json"
    if not all(path.is_file() for path in (event_path, directory / "raw_provider_response.json",
                                           directory / "raw_provider_receipt.json")):
        return False
    event = read(event_path)
    tokens = event.get("output_tokens")
    return (event.get("event_type") == "response.completed" and event.get("model") == config.served_model
            and event.get("reported_reasoning_effort") == "xhigh"
            and event.get("client_request_id") == request["request_id"]
            and isinstance(tokens, int) and tokens > config.max_output_tokens)


def eligible_technical_replay(directory, stopped, request, config):
    if stopped.get("error") in SSE_INTERRUPTION:
        return verifies_interrupted_stream(directory, stopped, request, config)
    if stopped.get("error") == OUTPUT_OVERFLOW:
        return verifies_provider_output_overflow(directory, request, config)
    return False


def delayed_check_ready(journal, previous):
    prior_time = datetime.fromisoformat(read(previous / "reservation.json")["reserved_at_utc"]).timestamp()
    return time() - prior_time >= 1800 and any(
        path.stat().st_mtime > prior_time
        and (read(path).get("model_identity") or {}).get("reported_reasoning_effort") == "xhigh"
        for path in (journal / "jobs").glob("*/provider_reply.json")
    )


def recover_same_request(args, auth, config, timeouts, pool, model_lock):
    """Retry a terminal route incident once and release only an independently verified xhigh reply."""
    from research.llm_numerical_overnight_20261205 import gateway_dispatch as old
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportStop, make_request

    name = args.recover_job
    request_path = args.runtime / "outbox" / bucket(name) / name / "request.json"
    job = load_job(request_path)
    original = args.journal / "jobs" / name
    stopped_path = original / "provider_reply.json"
    stopped = read(stopped_path)
    first_request = read(original / "dispatched_request.json")
    initial = make_request({**job["binding"], "stagewise_job_id": name}, job["attempt"], job["messages"], config)
    request_sha = file_digest(request_path)
    if (first_request != initial or stopped["request_sha256"] != request_sha
            or stopped["status"] != "stopped" or stopped["error"] not in REPLAYABLE_STOPS
            or stopped["key_slot"] != KEY_SLOT or stopped["wire_mode"] != WIRE_MODE
            or not (original / "request_dispatched.json").is_file()):
        raise TransportStop("recovery requires a stopped qualified-route attempt on the exact request bytes")
    if stopped["error"] != "served_reasoning_effort_mismatch":
        if not eligible_technical_replay(original, stopped, initial, config):
            raise TransportStop("technical replay needs a qualified interrupted stream or proven provider output overflow")
    retried_id = name + "-transport-recovery"
    if args.recheck_route:
        previous = args.journal / "jobs" / retried_id
        prior_stop = read(previous / "provider_reply.json")
        if (stopped["error"] not in {"served_reasoning_effort_mismatch", OUTPUT_OVERFLOW}
                or prior_stop.get("error") != stopped["error"]
                or not delayed_check_ready(args.journal, previous)):
            raise TransportStop("a delayed route check requires two preserved drift attempts and later xhigh evidence")
        if stopped["error"] == OUTPUT_OVERFLOW and not verifies_provider_output_overflow(
            previous, read(previous / "dispatched_request.json"), config,
        ):
            raise TransportStop("delayed output-cap check needs proof of both provider overruns")
        retried_id = name + "-transport-recheck"
    saved = args.journal / "jobs" / retried_id
    reservation = saved / "reservation.json"
    terminal = saved / "provider_reply.json"
    retry_binding = {**initial["binding"], "transport_retry_of": initial["request_id"]}
    if args.recheck_route:
        retry_binding["qualified_route_recheck"] = True
    retry = make_request(retry_binding,
                         job["attempt"], job["messages"], config)
    if retry["payload"] != first_request["payload"] or retry["request_id"] == first_request["request_id"]:
        raise TransportStop("transport recovery must preserve the exact payload with a new physical request ID")
    if terminal.is_file():
        result = read(terminal)
    elif reservation.is_file():
        record = read(reservation)
        raw, meta = saved / "raw_provider_response.json", saved / "raw_provider_receipt.json"
        if (not (raw.is_file() and meta.is_file()) or record["request_sha256"] != request_sha
                or record["original_terminal_sha256"] != file_digest(stopped_path)):
            raise TransportStop("the single reserved recovery needs reconciliation")
        provider, identity = old.recover_completed_response(read(raw), config, model_lock=model_lock,
                                                             metadata=read(meta))
        result = old._completed(record, provider, identity, auth, config)
    else:
        _, used = accounting(args.journal)
        reserve = worst_observed_reservation(args.journal, auth, config)
        if used + reserve > Decimal(auth["max_spend_units"]) or time() + timeouts.total_seconds + 120 >= cutoff(args):
            raise TransportStop("transport recovery cannot fit the budget or remaining dispatch window")
        once(saved / "dispatched_request.json", retry)
        with pool.attempt(retry, config) as slot:
            if slot != KEY_SLOT:
                raise TransportStop("recovery requires the original qualified logical route")
            record = {"job_id": retried_id, "kind": "formal_transport_retry", "attempt": job["attempt"],
                      "proposal_group": name + "-transport-recovery", "request_sha256": request_sha,
                      "original_terminal_sha256": file_digest(stopped_path), "reserved_units": str(reserve),
                      "wire_mode": WIRE_MODE, "credential_slot": slot, "authorization_sha256": digest(auth),
                      "reserved_at_utc": datetime.now(timezone.utc).isoformat()}
            once(reservation, record)
            result = old._submit(saved, retry, record, auth, config, timeouts, model_lock)
    once(terminal, result)
    if (result["status"] != "completed" or result.get("model_identity", {}).get("reported_reasoning_effort") != "xhigh"
            or (result.get("key_slot"), result.get("wire_mode")) != (KEY_SLOT, WIRE_MODE)):
        raise TransportStop(f"same-route recovery did not qualify: {result.get('error', result['status'])}")
    reconciled = {**result, "job_id": name, "recovery_terminal_sha256": file_digest(terminal),
                  "original_provider_reply_sha256": file_digest(stopped_path)}
    once(original / "reconciled_provider_reply.json", reconciled)
    once(request_path.with_name("reconciled_provider_reply.json"), reconciled)
    print(f"{name}: qualified recovery completed", flush=True)


def resume_one_interrupted_stream(args, paths, auth, config, timeouts, pool, model_lock):
    from research.llm_numerical_overnight_20261205 import gateway_dispatch as old

    if time() + timeouts.total_seconds + 120 >= cutoff(args):
        return False
    for path in paths:
        name = path.parent.name
        original = args.journal / "jobs" / name
        reply = original / "provider_reply.json"
        recovered = args.journal / "jobs" / (name + "-transport-recovery")
        if not reply.is_file() or (path.parent / "reconciled_provider_reply.json").is_file():
            continue
        stopped = read(reply)
        if (stopped["status"] != "stopped"
                or not eligible_technical_replay(original, stopped, read(original / "dispatched_request.json"), config)):
            continue
        recheck = (recovered / "reservation.json").is_file()
        if recheck:
            earlier = recovered / "provider_reply.json"
            if (stopped["error"] != OUTPUT_OVERFLOW or not earlier.is_file()
                    or read(earlier).get("error") != OUTPUT_OVERFLOW
                    or not delayed_check_ready(args.journal, recovered)):
                continue
            recovered = args.journal / "jobs" / (name + "-transport-recheck")
            if (recovered / "reservation.json").is_file():
                continue
        selection = SimpleNamespace(**(vars(args) | {"recover_job": name, "recheck_route": recheck}))
        try:
            recover_same_request(selection, auth, config, timeouts, pool, model_lock)
        except old.TransportStop:
            terminal = recovered / "provider_reply.json"
            if not terminal.is_file() or read(terminal).get("error") not in SSE_INTERRUPTION | {OUTPUT_OVERFLOW}:
                raise
            print(f"{name}: scoped replay also stopped, continuing unaffected requests", flush=True)
        return True
    return False


def watch_dispatch(args):
    from research.llm_numerical_overnight_20261205 import gateway_dispatch as old
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportConfig, round_lock
    from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.formal_contract import request_timeouts
    from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.key_pool import KeyPool, PoolConfig, load_pool

    auth = authorization(args.authorization)
    route = read(args.qualification)
    if (route["status"], route["model"], route["key_slot"], route["wire_mode"]) != (
        "PASS", "gpt-6.2-astra", KEY_SLOT, WIRE_MODE,
    ):
        raise ValueError("the archived qualification did not release the configured route")
    profile = read(old.PROFILE)
    config = replace(TransportConfig(**profile["transport"]), wire_mode=WIRE_MODE)
    if not old.sdk_status(config)["matches"]:
        raise RuntimeError("Mac SDK version differs from the qualified SSE route")
    timeouts = request_timeouts(profile)
    credentials = load_pool(old.TREMEND_KEYS)
    if not credentials.status()[KEY_SLOT]["permissions_ok"]:
        raise RuntimeError("qualified logical credential is unavailable")
    with round_lock(args.journal):
        once(args.journal / "paid_authorization.json", auth)
        model_lock = args.journal / "provider_model_lock.json"
        once(model_lock, read(args.model_lock))
        releases = sorted((args.journal / "route_releases").glob("*.json"))
        pool_name = read(releases[-1])["credential_pool"] if releases else "credential_pool"
        if args.recover_job:
            bucket(args.recover_job)
            pool_name = ("credential_pool_recheck_" if args.recheck_route else "credential_pool_after_") + args.recover_job
        if args.qualify_job:
            bucket(args.qualify_job)
            if not any(
                read(file).get("error") in ROUTE_STOPS
                for file in (args.journal / "jobs").glob("*/provider_reply.json")
            ):
                raise ValueError("an independent route release requires a documented stopped route incident")
            pool_name = "credential_pool_qualification_" + args.qualify_job
        pool = KeyPool(args.journal / pool_name, PoolConfig(1, {KEY_SLOT: credentials.keys[KEY_SLOT]}))
        pool.prepare()
        if args.recover_job:
            try:
                recover_same_request(args, auth, config, timeouts, pool, model_lock)
            except old.TransportStop:
                suffix = "-transport-recheck" if args.recheck_route else "-transport-recovery"
                failed_retry = args.journal / "jobs" / (args.recover_job + suffix) / "provider_reply.json"
                if args.recover_only:
                    raise
                if (not releases or not failed_retry.is_file()
                        or read(failed_retry).get("error") not in SSE_INTERRUPTION):
                    raise
                pool_name = read(releases[-1])["credential_pool"]
                pool = KeyPool(args.journal / pool_name, PoolConfig(1, {KEY_SLOT: credentials.keys[KEY_SLOT]}))
                pool.prepare()
                print(f"{args.recover_job}: repeated SSE interruption recorded; resuming verified independent work",
                      flush=True)
            else:
                release = {"credential_pool": pool_name, "recovered_job": args.recover_job}
                if not any(read(path) == release for path in releases):
                    once(args.journal / "route_releases" / f"{len(releases) + 1:03}.json", release)
                if args.recover_only:
                    return
        if args.qualify_job:
            job_name = args.qualify_job
            path = args.runtime / "outbox" / bucket(job_name) / job_name / "request.json"
            once(args.journal / "route_qualifications" / f"{job_name}.json", {
                "job_id": job_name, "request_sha256": file_digest(path), "key_slot": KEY_SLOT,
                "wire_mode": WIRE_MODE, "uses_existing_formal_slot": True,
            })
            if time() + timeouts.total_seconds + 120 >= cutoff(args):
                raise ValueError("qualification cannot fit the remaining dispatch window")
            dispatch(path, args.journal, auth, config, timeouts, pool, model_lock)
            reply = read(path.with_name("provider_reply.json"))
            if (reply["status"] != "completed"
                    or reply.get("model_identity", {}).get("reported_reasoning_effort") != "xhigh"):
                raise TransportStop("separate formal request did not requalify the original route")
            release = {"credential_pool": pool_name, "qualified_job": job_name,
                       "reply_sha256": file_digest(path.with_name("provider_reply.json"))}
            if not any(read(file) == release for file in releases):
                once(args.journal / "route_releases" / f"{len(releases) + 1:03}.json", release)
            print(f"{job_name}: original route requalified", flush=True)
        unresolved = set()
        while time() < cutoff(args):
            paths = [path for name in PRIORITY for path in (args.runtime / "outbox" / name).glob("*/request.json")]
            paths.sort(key=dispatch_order)
            if resume_one_interrupted_stream(args, paths, auth, config, timeouts, pool, model_lock):
                continue
            for path in paths:
                if (time() + timeouts.total_seconds + 120 >= cutoff(args)
                        or path.with_name("provider_reply.json").exists() or path in unresolved):
                    continue
                sent = dispatch(path, args.journal, auth, config, timeouts, pool, model_lock)
                if (args.journal / "jobs" / path.parent.name / "reservation.json").exists():
                    unresolved.add(path)
                if sent:
                    break
            sleep(2)


def exchange_outbox(root, job_id):
    name = bucket(job_id)
    if SUPPLEMENTAL_A_JOB.fullmatch(job_id):
        name = "a_recovery_2357"
    return root / name / "outbox"


def exchange(root, supplied):
    if not isinstance(supplied, dict) or supplied.keys() not in (
        {"known", "replies"}, {"known", "replies", "reconciled_replies"},
    ):
        raise ValueError("unexpected relay body")
    known = set(supplied["known"])
    for job_id, reply in supplied["replies"].items():
        path = exchange_outbox(root, job_id) / job_id / "request.json"
        if reply["job_id"] != job_id or reply["request_sha256"] != file_digest(path):
            raise ValueError("relay reply does not bind the remote request")
        once(path.with_name("provider_reply.json"), reply)
    reconciled = supplied.get("reconciled_replies", {})
    for job_id, reply in reconciled.items():
        path = exchange_outbox(root, job_id) / job_id / "request.json"
        original = path.with_name("provider_reply.json")
        if (reply["job_id"] != job_id or reply["request_sha256"] != file_digest(path)
                or reply["original_provider_reply_sha256"] != file_digest(original)
                or reply["status"] != "completed"
                or reply["model_identity"]["reported_reasoning_effort"] != "xhigh"):
            raise ValueError("relay recovery does not bind the stopped original and qualified route")
        once(path.with_name("reconciled_provider_reply.json"), reply)
    requests = {}
    for name in (*PRIORITY, "a_recovery_2357"):
        outbox = root / name / "outbox"
        for path in sorted(outbox.glob("*/request.json")):
            if path.parent.name not in known:
                job = read(path)
                if job["job_id"] != path.parent.name or exchange_outbox(root, job["job_id"]) != outbox:
                    raise ValueError("job staged under the wrong experiment root")
                requests[job["job_id"]] = job
    return {"requests": requests, "acknowledged": sorted(supplied["replies"]),
            "reconciled_acknowledged": sorted(reconciled)}


def relay(args):
    gpfs = args.remote_root.parent
    python = gpfs / "environment/venv/bin/python"
    source = gpfs / "llm_numerical_overnight_20261205/source_task_d_20261206"
    default_deploy = args.remote_root / "deploy"
    layers = (args.remote_deploy, default_deploy) if args.remote_deploy else (default_deploy,)
    search = ":".join(map(str, (*layers, source, gpfs / "worktree")))
    remote = "PYTHONPATH=" + shlex.quote(search) + " " + shlex.join(
        [str(python), "-m", MODULE, "exchange", "--remote-root", str(args.remote_root)])
    ssh = ["/usr/bin/ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=8", "-p", str(args.ssh_port), "eit-hpc", remote]
    acknowledged = set()
    recovered = set()
    while time() < cutoff(args):
        paths = {p.parent.name: p for name in PRIORITY
                 for p in (args.runtime / "outbox" / name).glob("*/request.json")}
        replies = {job: read(path.with_name("provider_reply.json")) for job, path in paths.items()
                   if job not in acknowledged and path.with_name("provider_reply.json").is_file()}
        reconciled = {job: read(path.with_name("reconciled_provider_reply.json")) for job, path in paths.items()
                      if job not in recovered and path.with_name("reconciled_provider_reply.json").is_file()}
        try:
            result = subprocess.run(ssh, input=json.dumps({"known": sorted(paths), "replies": replies,
                                                          "reconciled_replies": reconciled}),
                                    text=True, capture_output=True, timeout=40, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            print(f"relay waiting: {type(error).__name__} {getattr(error, 'stderr', '') or ''}", flush=True)
        else:
            incoming = json.loads(result.stdout)
            for job_id, request in incoming["requests"].items():
                if request["job_id"] != job_id:
                    raise ValueError("relay job envelope has another job identity")
                once(args.runtime / "outbox" / bucket(job_id) / job_id / "request.json", request)
            acknowledged.update(incoming["acknowledged"])
            recovered.update(incoming["reconciled_acknowledged"])
            if incoming["requests"] or incoming["acknowledged"] or incoming["reconciled_acknowledged"]:
                delivered = len(incoming["acknowledged"]) + len(incoming["reconciled_acknowledged"])
                print(f"relay fetched={len(incoming['requests'])} delivered={delivered}", flush=True)
        sleep(10)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dispatch", "exchange", "relay", "status"))
    for path in ("authorization", "runtime", "journal", "qualification", "model-lock", "remote-root",
                 "remote-deploy"):
        parser.add_argument(f"--{path}", type=Path)
    parser.add_argument("--ssh-port", type=int)
    deadline = parser.add_mutually_exclusive_group()
    deadline.add_argument("--deadline", type=int)
    deadline.add_argument("--deadline-file", type=Path)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--recover-job", help="one supervisor-selected stopped physical job for exact-payload recovery")
    operation.add_argument("--qualify-job", help="one pending formal request to independently requalify an incident route")
    parser.add_argument("--recheck-route", action="store_true", help="one delayed exact-payload check after recurring drift")
    parser.add_argument("--recover-only", action="store_true", help="return after the selected physical recovery")
    args = parser.parse_args()
    if (args.recheck_route or args.recover_only) and not args.recover_job:
        parser.error("route recheck and recovery-only mode require a selected recovery job")
    if args.mode == "dispatch":
        watch_dispatch(args)
    elif args.mode == "exchange":
        print(json.dumps(exchange(args.remote_root, json.load(sys.stdin)), ensure_ascii=True, allow_nan=False))
    elif args.mode == "relay":
        relay(args)
    else:
        rows, used = accounting(args.journal)
        print(json.dumps({"used_units": str(used), "physical_attempts": rows}, ensure_ascii=True))


if __name__ == "__main__":
    main()
