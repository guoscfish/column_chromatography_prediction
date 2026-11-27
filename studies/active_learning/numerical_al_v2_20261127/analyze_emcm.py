"""Compare pinball-aware and q50-MSE EMCM on fixed L333 candidate subsets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file

from .emcm import emcm_mse, emcm_quantile
from .gradients import extract_bank
from .states import CONFIG, PREREG, STUDY, check_inputs, load_model, snapshot


def run(seed, args):
    context = seq.SequentialSeedContext(seed, seq._partition(seed), args.scratch / f"context_{seed}", PREREG)
    labeled, pool, checkpoint, anchor = snapshot(context, args.anchor_root, 0)
    path = args.capture / f"seed_{seed}_round_00"
    receipt = json.loads((path / "receipt.json").read_text())
    if (sha256_file(path / "arrays.npz") != receipt["arrays_sha256"]
            or receipt["source_checkpoint_sha256"] != anchor["checkpoint_sha256"]):
        raise RuntimeError("capture is not bound to the same sealed anchor")
    sample = CONFIG["diagnostics"]["exact_gradient_sample"]
    rng = np.random.default_rng(seed + sample["row_seed_offset"])
    rng.choice(labeled, sample["labeled"], replace=False)
    positions = np.sort(rng.choice(pool, sample["unlabeled"], replace=False))
    mapping = dict(zip(pool, range(len(pool)), strict=True))
    local = np.array([mapping[pos] for pos in positions])
    with np.load(path / "arrays.npz") as arrays:
        if not np.array_equal(pool, arrays["pool"]):
            raise RuntimeError("cached U order differs")
        pseudo = arrays["predictions"][:, local][..., [1, 4]].astype(float)
    if len(pseudo) != 3:
        raise RuntimeError("registered L333 K3 ensemble is required")
    model = load_model(checkpoint, anchor["checkpoint_state_hash"])
    scale = np.array([receipt["endpoint_scales"][t] for t in ("V1", "V2")])
    started = time.perf_counter()
    settings = CONFIG["acquisition"]["gradient"]
    sketch = (settings["sketch_dimension"], seed + settings["projection_seed_offset"])
    bank = extract_bank(model, zip(*runner.loader_pair(context.atom, context.angle, positions, 1)),
                        positions, maps=[sketch], outputs=tuple(range(6)), training_outputs=True)[sketch]
    with torch.no_grad():
        raw_preds = np.vstack([model.head(model.extract_representation(atom, angle)).cpu().numpy()
                               for atom, angle in zip(*runner.loader_pair(context.atom, context.angle, positions, 1))])
    if not np.allclose(raw_preds[:, [1, 4]], pseudo[0], atol=1e-4, rtol=1e-5):
        raise RuntimeError("train-graph values and main ensemble q50 differ materially")
    median = emcm_mse(raw_preds[:, [1, 4]] / scale, bank[:, [1, 4]] / scale[None, :, None], pseudo / scale)
    quantile = emcm_quantile(raw_preds, bank, pseudo)
    batch_positions = [set(result["selected_candidate_positions"]) for result in (median, quantile)]
    summary = {
        "seed": seed, "checkpoint_sha256": anchor["checkpoint_sha256"],
        "candidate_rows": len(positions), "k": len(pseudo), "bank_and_scoring_cpu_seconds": time.perf_counter() - started,
        "mse_quantile_spearman": spearmanr(median["initial_scores"], quantile["initial_scores"]).statistic,
        "b32_overlap": len(batch_positions[0] & batch_positions[1]) / 32,
        **{f"{name}_{key}": value for name, result in (("mse", median), ("quantile", quantile))
           for key, value in result["audit"].items()},
    }
    points = [
        {"seed": seed, "canonical_index": int(position), "method": name,
         "expected_gradient_norm": result["initial_scores"][i],
         "norm_of_expected_gradient": result["expected_gradient_direction_norm"][i],
         "selected": i in picks}
        for name, result, picks in zip(("EMCM-MSE", "EMCM-Quantile"), (median, quantile), batch_positions, strict=True)
        for i, position in enumerate(positions)
    ]
    direction = np.stack([result["expected_gradient_direction"] for result in (median, quantile)])
    return summary, points, direction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("anchor-root", "capture", "scratch", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    check_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    results, scores, directions = [], [], {}
    for seed in CONFIG["stage_a"]["seeds"]:
        result, points, direction = run(seed, args)
        results.append(result)
        scores.extend(points)
        directions[f"seed_{seed}"] = direction
        print(f"EMCM frozen comparison seed {seed}", flush=True)
    pd.DataFrame(results).to_csv(args.output / "emcm_summary.csv", index=False)
    pd.DataFrame(scores).to_csv(args.output / "emcm_scores.csv", index=False)
    np.savez_compressed(args.output / "emcm_mean_directions.npz", **directions)


if __name__ == "__main__":
    main()
