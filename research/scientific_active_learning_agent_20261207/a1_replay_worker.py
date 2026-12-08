"""Admit the exact A1 seed-157 final replay without changing the frozen acquisition code."""

from argparse import ArgumentParser, REMAINDER
from hashlib import sha256
from pathlib import Path
import sys

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, file_digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.response_schema import parse_response

from .provider_jobs import KEY_SLOT, REASONING_EFFORT, SERVED_MODEL, SHA256, WIRE_MODE, canonical_bytes, job_identity, load_envelope

ORIGINAL = "a1-adaptive-157-r0-final"
PHYSICAL = ORIGINAL + "-retry"
QUALIFIED_PLAN = "agent-formal-P1-887-r0-plan"
SIDECAR = "reconciled_provider_reply.json"


def _byte_hash(value):
    return sha256(canonical_bytes(value)).hexdigest()


def validate_replayed_reply(outbox, reply):
    root = outbox / ORIGINAL
    original_path = root / "provider_reply.json"
    request, identity, _, request_sha = load_envelope(ORIGINAL, (root / "request.json").read_bytes(), canonical=True)
    original = read(original_path)
    if (identity.name, original["job_id"], original["request_sha256"], original["status"], original.get("error"),
            original.get("ambiguous"), original.get("wire_mode"), original.get("key_slot")) != (
            ORIGINAL, ORIGINAL, request_sha, "stopped", "served_reasoning_effort_mismatch", False, WIRE_MODE, KEY_SLOT):
        raise ValueError("replay requires the original definitive wrong-effort EIT receipt")
    proof = reply.get("exact_replay")
    if (not isinstance(proof, dict) or
            (proof.get("original_job_id"), proof.get("physical_job_id"), proof.get("qualified_job_id")) !=
            (ORIGINAL, PHYSICAL, QUALIFIED_PLAN)):
        raise ValueError("replay proof belongs to another trajectory")
    for field in ("wire_payload_sha256", "authorization_sha256", "original_client_request_id", "replay_client_request_id",
                  "original_provider_reply_sha256", "model_lock_sha256", "qualification_sha256",
                  "qualified_reply_sha256", "physical_provider_reply_sha256"):
        if not isinstance(proof.get(field), str) or not SHA256.fullmatch(proof[field]):
            raise ValueError("replay lacks a required immutable proof hash")
    lock = reply.get("model_identity") or {}
    if ((reply.get("job_id"), reply.get("request_sha256"), reply.get("status"), reply.get("model"),
         reply.get("wire_mode"), reply.get("key_slot")) != (ORIGINAL, request_sha, "completed", SERVED_MODEL, WIRE_MODE, KEY_SLOT)
            or not isinstance(reply.get("text"), str) or not reply["text"].strip()
            or not reply.get("response_id") or reply["response_id"] == original.get("response_id")
            or proof.get("request_sha256") != request_sha
            or proof["original_provider_reply_sha256"] != file_digest(original_path)
            or proof["original_client_request_id"] != original.get("client_request_id")
            or proof["original_client_request_id"] == proof["replay_client_request_id"]
            or not isinstance(lock, dict) or lock.get("served_model") != SERVED_MODEL
            or lock.get("reported_reasoning_effort") != REASONING_EFFORT
            or lock.get("requested_reasoning_effort") != REASONING_EFFORT
            or lock.get("requested_model") != f"{SERVED_MODEL}@effort:{REASONING_EFFORT}"
            or lock.get("provider") != "tremend"
            or proof["model_lock_sha256"] != _byte_hash(lock)):
        raise ValueError("replay receipt does not retain the original request and qualified Astra/xhigh identity")

    under_cap = proof.get("max_output_tokens"), proof.get("model_context_tokens")
    if under_cap[0] != 32_768 or type(under_cap[1]) is not int or not 0 < under_cap[1] <= 600_000:
        raise ValueError("replay changed the registered output or context limit")
    wire = {"model": lock["requested_model"], "reasoning": {"effort": REASONING_EFFORT},
            "input": request["messages"], "max_output_tokens": under_cap[0], "stream": True, "store": False}
    usage = reply.get("usage") or {}
    counts = tuple(usage.get(field) for field in ("input_tokens", "output_tokens", "total_tokens"))
    if (digest(wire) != proof["wire_payload_sha256"] or any(type(value) is not int or value < 0 for value in counts)
            or counts[0] > under_cap[1] or counts[1] > under_cap[0] or counts[0] + counts[1] != counts[2]):
        raise ValueError("replay changed the provider payload or exceeded the fixed limits")
    physical = {key: value for key, value in reply.items() if key != "exact_replay"}
    if _byte_hash({**physical, "job_id": PHYSICAL}) != proof["physical_provider_reply_sha256"]:
        raise ValueError("local sidecar does not reconstruct the exact physical response bytes")

    disposition = proof.get("route_disposition")
    if (not isinstance(disposition, dict)
            or (disposition.get("job_id"), disposition.get("cell"), disposition.get("disposition"),
                disposition.get("qualified_job_id"), disposition.get("qualified_reply_sha256")) != (
                ORIGINAL, ["A1", 157, 0], "requalify_route_and_block_wrong_effort_cell", QUALIFIED_PLAN,
                proof["qualified_reply_sha256"],
            ) or _byte_hash(disposition) != proof["qualification_sha256"]):
        raise ValueError("later route release does not bind the original A1 incident")
    probe_id = job_identity(QUALIFIED_PLAN)
    probe = outbox / probe_id.name / "provider_reply.json"
    response = read(probe)
    if (file_digest(probe) != proof["qualified_reply_sha256"]
            or response.get("request_sha256") != file_digest(probe.with_name("request.json"))
            or response.get("job_id") != probe_id.name or response.get("status") != "completed"
            or (response.get("model"), response.get("model_identity"), response.get("wire_mode"), response.get("key_slot")) !=
            (SERVED_MODEL, lock, WIRE_MODE, KEY_SLOT)):
        raise ValueError("local EIT route probe is missing its verified independently qualified receipt")
    return proof


def install(outbox, content):
    response = parse_response(content.decode("utf-8"))
    if not isinstance(response, dict) or content != canonical_bytes(response):
        raise ValueError("replay sidecar must arrive as its exact canonical bytes")
    proof = validate_replayed_reply(outbox, response)
    once(outbox / ORIGINAL / SIDECAR, response)
    return {"job_id": ORIGINAL, "physical_job_id": proof["physical_job_id"],
            "sidecar_sha256": file_digest(outbox / ORIGINAL / SIDECAR)}


def run_frozen(arguments):
    """A verifiable operational adapter for one outcome, leaving scientific source hashes intact."""
    from unittest.mock import patch

    from .track_d_agent import agent, run

    verify = ArgumentParser(add_help=False)
    verify.add_argument("--output", type=Path, required=True)
    verify.add_argument("--mode", required=True)
    verify.add_argument("--seed", type=int, action="append", required=True)
    verify.add_argument("--round", type=int, required=True)
    check, _ = verify.parse_known_args(arguments)
    if (check.mode, check.seed, check.round) != ("advance", [157], 0):
        raise ValueError("operational replay worker can only advance A1 seed 157 round 0")
    outbox = check.output / "outbox"
    path = outbox / ORIGINAL / SIDECAR
    validate_replayed_reply(outbox, read(path))
    inherited = agent._bound_reply

    def replay_aware(directory, request, route):
        original = inherited(directory, request, route)
        if request["job_id"] != ORIGINAL:
            return original
        response = read(path)
        proof = validate_replayed_reply(outbox, response)
        if any(response.get(key) != value for key, value in route.items()):
            raise ValueError("replay differs from the actual worker's qualified route")
        round_dir = check.output / "trajectories" / f"{agent.POLICY}-157" / "round_00"
        once(round_dir / "provider_exact_replay.json", {
            "original_job_id": ORIGINAL, "physical_job_id": PHYSICAL, "sidecar_sha256": file_digest(path),
            "original_provider_reply_sha256": proof["original_provider_reply_sha256"],
            "physical_provider_reply_sha256": proof["physical_provider_reply_sha256"],
            "qualification_sha256": proof["qualification_sha256"],
        })
        return response

    with patch.object(agent, "_bound_reply", replay_aware), patch.object(sys, "argv", [sys.argv[0], *arguments]):
        return run.main()


def main():
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    publisher = modes.add_parser("install")
    publisher.add_argument("--outbox", type=Path, required=True)
    worker = modes.add_parser("run")
    worker.add_argument("forwarded", nargs=REMAINDER)
    options = cli.parse_args()
    if options.mode == "install":
        print(dumps(install(options.outbox, sys.stdin.buffer.read())))
        return
    forwarded = options.forwarded
    return run_frozen(forwarded[1:] if forwarded[:1] == ["--"] else forwarded)


if __name__ == "__main__":
    main()
