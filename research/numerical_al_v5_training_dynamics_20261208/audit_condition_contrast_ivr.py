"""Run the condition-contrast objective on the ten archived V5 frozen states."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from studies.active_learning.numerical_al_v2_20261127.states import CONFIG as SOURCE_CONFIG
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

from .batch_reoptimization_audit import frozen_l333_data, l333, l525, split_rows
from .condition_contrast_ivr import load_public_conditions, select_condition_contrast_ivr

HERE = Path(__file__).resolve().parent
V4 = HERE.parents[1] / "studies/active_learning/numerical_al_v4_method_improvement_20261202"


def analyze(args):
    started = time.perf_counter()
    if sha256_file(SOURCE_DATA) != SOURCE_CONFIG["source_sha256"]:
        raise ValueError("Canonical input digest differs")
    cfg = json.loads((HERE / "FROZEN_CONFIG.json").read_text())
    public = load_public_conditions()
    l333_orders = frozen_l333_data()
    data, receipts = [], []
    seeds = args.seeds or cfg["pre_result_seeds"]
    if len(set(seeds)) != len(seeds) or not set(seeds).issubset(cfg["pre_result_seeds"]):
        raise ValueError("Only unique frozen seeds are supported")
    for seed in seeds:
        ids, roles = split_rows(seed)
        if ids.tolist() != public.sample_id.tolist():
            raise ValueError("Public canonical identity order differs from the frozen split")
        early = l333(l333_orders, seed, ids, roles)
        late = l525(args.v3_extract, seed, ids, roles)
        for state in (early, late):
            bank, l, u, binding, historical_ids, archive_risk = state
            if historical_ids is None:
                path = V4 / "receipts/completed_v4/phase_A/rounds" / f"common-current_ivr-{seed}/round_00/selection_receipt.json"
                receipt = json.loads(path.read_text())
                contract = receipt["acquisition_contract"]
                historical_ids = receipt["outgoing_ids"]
                if (contract["source_checkpoint_sha256"] != binding["checkpoint_sha256"]
                    or contract["ordered_labeled_ids_hash"] != binding["labeled_hash"]
                    or contract["ordered_pool_ids_hash"] != binding["pool_hash"]
                    or contract["selected_ids_ordered_hash"] != stable_hash(historical_ids)
                    or receipt["test_truth_access_count"]):
                    raise ValueError("Published Current-U baseline does not bind this state")
                binding = {**binding, "selection_receipt_hash": sha256_file(path)}
            stage_started = time.perf_counter()
            baseline = select_gradient_ivr(bank, l, u)
            if not np.isclose(baseline["audit"]["final_risk"], archive_risk, rtol=1e-7, atol=1e-10):
                raise ValueError("Archive risk replay changed")
            mixed = select_condition_contrast_ivr(bank, l, u, public, max_trace_scale=args.max_trace_scale)
            positions = mixed["selected_candidate_positions"]
            a0_positions = baseline["selected_candidate_positions"]
            lookup = {id_: j for j, id_ in enumerate(ids[u])}
            historical_positions = [lookup[id_] for id_ in historical_ids]
            mixed_on_a0 = select_gradient_ivr(bank, l, u, selected_candidate_positions=positions)["audit"]
            a0_on_mixed = select_condition_contrast_ivr(
                bank, l, u, public, selected_candidate_positions=a0_positions, max_trace_scale=args.max_trace_scale,
            )["audit"]
            mixed_gain = mixed["audit"]["initial_risk"] - mixed["audit"]["final_risk"]
            a0_gain = baseline["audit"]["initial_risk"] - baseline["audit"]["final_risk"]
            audit = mixed["audit"]["reference_components"]
            row = {
                "seed": seed, "source_budget": len(l), "candidate_rows": len(u),
                "ea_strict_pairs": audit["EA_fraction"]["reference_blocks"],
                "sample_volume_strict_pairs": audit["V/ul"]["reference_blocks"],
                "ea_trace_factor": audit["EA_fraction"]["trace_gain_factor"],
                "sample_volume_trace_factor": audit["V/ul"]["trace_gain_factor"],
                "ea_used_trace_factor": audit["EA_fraction"]["used_trace_gain_factor"],
                "sample_volume_used_trace_factor": audit["V/ul"]["used_trace_gain_factor"],
                "sample_volume_effective_prior_trace": audit["V/ul"]["effective_fraction_of_weighted_prior_trace"],
                "B32_overlap_historical_A0": len(set(positions) & set(historical_positions)),
                "B32_overlap_same_bank_A0": len(set(positions) & set(a0_positions)),
                "same_bank_A0_spearman": float(spearmanr(mixed["initial_scores"], baseline["initial_scores"]).statistic),
                "fraction_original_gain_preserved": (mixed_on_a0["initial_risk"] - mixed_on_a0["final_risk"]) / a0_gain,
                "fraction_mixed_gain_A0_preserved": (a0_on_mixed["initial_risk"] - a0_on_mixed["final_risk"]) / mixed_gain,
                "mixed_selector_wall_s": mixed["audit"]["elapsed_seconds"],
                "state_wall_s": time.perf_counter() - stage_started,
            }
            data.append(row)
            receipts.append({**row, **binding, "mixed_proxy_audit": mixed["audit"], "mixed_trace": mixed["trace"],
                             "mixed_selection_positions": positions, "mixed_ids": ids[u[positions]].tolist(),
                             "historical_A0_ids": historical_ids,
                             "mixed_ordered_ids_sha256": stable_hash(ids[u[positions]].tolist())})
            print(f"CONTRAST_SCREEN seed={seed} L{len(l)} overlap {row['B32_overlap_historical_A0']}/32", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(data).to_csv(args.output / "per_state.csv", index=False)
    (args.output / "candidate_receipts.json").write_text(json.dumps(receipts, indent=2, allow_nan=False) + "\n")
    (args.output / "receipt.json").write_text(json.dumps({
        "source_sha256": sha256_file(SOURCE_DATA),
        "engine_sha256": sha256_file(HERE / "condition_contrast_ivr.py"),
        "config_sha256": sha256_file(HERE / "FROZEN_CONFIG.json"),
        "max_trace_scale": args.max_trace_scale,
        "seeds": seeds,
        "files_sha256": {path.name: sha256_file(path) for path in sorted(args.output.iterdir())},
        "l333_bank_provenance": "CPU rebuilt same historical checkpoint and canonical split",
        "l525_bank_provenance": "V3 archived CUDA row bank of its own Current-U trajectory",
        "new_gradient_evaluations": 0, "new_fits": 0, "new_labels": 0, "test_truth_access": 0,
        "cpu_wall_seconds": time.perf_counter() - started,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-extract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--max-trace-scale", type=float)
    with threadpool_limits(2):
        analyze(parser.parse_args())
