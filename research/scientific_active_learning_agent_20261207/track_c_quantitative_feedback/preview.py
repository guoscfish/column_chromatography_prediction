"""Replay H2's first selection on the five real historical L333 science packets."""

import argparse
from pathlib import Path

from research.llm_numerical_overnight_20261205 import llm_protocol
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import load_historical
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import once, read

from .policy import select_batch
from .state import build_learning_state, digest

SEEDS = (157, 887, 2357, 6101, 12203)


def preview(root, seed):
    evidence = root / "research/llm_numerical_overnight_20261205/results/task_c/evidence/qualification"
    scales = read(evidence / f"seed_{seed}.json")["target_scales"]
    frozen = load_historical(root, seed, 0)
    stage = llm_protocol.stage_proposal(root, frozen, endpoint_scales=scales)
    candidates = list(stage.context.candidates.values())
    observed = list(stage.context.observed.values())
    state = build_learning_state(candidates, observed, [], scales, checkpoint=frozen.checkpoint,
                                 target_rows=candidates)
    batch, audit = select_batch(candidates, observed, state)
    repeat, _ = select_batch(reversed(candidates), reversed(observed), state)
    if len(set(batch)) != 32 or batch != repeat or not set(batch) <= stage.context.candidates.keys():
        raise RuntimeError("H2 did not produce a stable legal B32")
    return {"seed": seed, "checkpoint_sha256": frozen.checkpoint,
            "learning_state_sha256": state["state_sha256"], "visible_l": len(observed), "visible_u": len(candidates),
            "batch": batch, "batch_sha256": digest(batch), "contrast_completions": sum(
                row["contrast_completion"] > 0 for row in audit), "regions": len(state["coverage"]["regions"]),
            "candidate_label_reads": 0, "test_label_reads": 0, "new_fits": 0, "api_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = [preview(args.repo, seed) for seed in SEEDS]
    once(args.receipt, {"kind": "historical_l333_h2_selection_replay", "seeds": result})


if __name__ == "__main__":
    main()
