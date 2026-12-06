"""Close the single live protocol fixture and freeze the actual Task D source."""

import argparse
from pathlib import Path

from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import load_historical
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import once, read

from .llm_protocol import stage_proposal
from .task_d import SEEDS, _decision, _job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--seed", type=int, choices=SEEDS, default=157)
    parser.add_argument("--stage", action="store_true")
    args = parser.parse_args()
    seed = args.seed
    reference = read(args.repo / "research/purellm_followup_20261205/stagewise_anchor_evidence.json")
    scales = next(item["endpoint_scale_ml"] for item in reference["seeds"] if item["seed"] == seed)
    state = load_historical(args.repo, seed, 0)
    stage = stage_proposal(args.repo, state, endpoint_scales=scales)
    if args.stage:
        directory, _ = _job(args.runtime, seed, 0, "B", stage, qualification=True)
        print(directory.name)
        return
    decision, receipt = _decision(args.runtime, stage, seed, 0, "B", qualification=True)
    if decision is None:
        print("PENDING_OR_UNAVAILABLE")
        return
    if not receipt["key_slot"]:
        raise RuntimeError("the qualification must bind a verified logical route slot")
    code = {name: sha256_file(Path(__file__).with_name(name)) for name in (
        "llm_protocol.py", "SCIENTIFIC_PROMPT.md", "fusion.py", "task_d.py",
    )}
    once(args.runtime / "qualification_release.json", {"status": "PASS", "code": code,
         "fixture_seed": seed, "fixture_kind": "archived L333 packet for operational qualification",
         "prompt_sha256": stage.binding["prompt_sha256"], "case_request_sha256": receipt["request_sha256"],
         "model": receipt["model"], "response_id": receipt["response_id"], "wire_mode": receipt["wire_mode"],
         "key_slot": receipt["key_slot"],
         "allowed_formal_proposals": 25, "test_truth_access_count": 0})
    print("PASS")


if __name__ == "__main__":
    main()
