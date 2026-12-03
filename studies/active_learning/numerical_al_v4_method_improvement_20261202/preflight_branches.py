"""Validate all ten Phase B anchors without starting training."""

import argparse
from pathlib import Path

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127.states import PREREG
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from .run_v4 import ARMS, CONFIG, admit_origin, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("v3", "stage-a", "anchor-root", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    stage = read(args.stage_a / "queue_contract.json")
    rows = []
    for seed in CONFIG["seeds"]:
        context = seq.SequentialSeedContext(seed, formal_partition(seed), args.output / "contexts" / str(seed), PREREG)
        for origin in ARMS["B"]:
            state = admit_origin(args, context, origin, 15, stage)
            rows.append({
                "seed": seed, "origin": origin, "budget": len(state["labeled"]),
                "labeled_ids_sha256": stable_hash(context.ids(state["labeled"])),
                "pool_ids_sha256": stable_hash(context.ids(state["pool"])),
                "fit_receipt_sha256": state["source_receipt_sha256"],
                "checkpoint_sha256": state["fit"]["checkpoint_sha256"],
                "fit_contract_sha256": state["fit"]["fit_contract_hash"],
                "checkpoint_state_sha256": state["fit"]["checkpoint_state_hash"],
            })
            print(f"verified L813 {origin} seed {seed}", flush=True)
    atomic_json(args.output / "phase_b_anchor_preflight.json", {
        "status": "PASS", "states": rows, "new_fits": 0, "new_reveals": 0, "test_truth_access_count": 0,
    })


if __name__ == "__main__":
    main()
