"""Compare fixed-state L/U geometry and shortlist exclusions without future labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.coverage import coreset_tp_select
from src.qgeognn_al.active_learning_v2.lcmd import _squared_distances
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.resources import SOURCE_DATA

from .emcm import emcm_mse
from .numerical_selectors import (
    fixed_chemical_distances, hybrid_top25_v2, joint_coverage_select, latent_distances, population_qbc,
)
from .posterior import ensemble_factors, gradient_ivr, posterior_ivr
from .states import CONFIG


def analyze(path, frame, gradient_path=None):
    meta = json.loads((path / "receipt.json").read_text())
    archive = path / "arrays.npz"
    if sha256_file(archive) != meta["arrays_sha256"]:
        raise RuntimeError(f"captured artifact digest changed: {archive}")
    scales = meta["endpoint_scales"]
    with np.load(archive) as x:
        labeled, pool, latent = (x[key] for key in ("labeled", "pool", "latent"))
        prediction, validation_truth = (x[key] for key in ("predictions", "validation_truth"))
    n = len(labeled)
    outer = np.r_[labeled, pool]
    pool_pred = prediction[:, :len(pool)]
    nearest = _squared_distances(latent[n:], latent[:n]).min(axis=1)
    geometry = latent_distances([latent])
    if not np.array_equal(geometry.shape, [len(outer), len(outer)]):
        raise RuntimeError("invalid latent distance support")
    fixed = fixed_chemical_distances(frame.iloc[outer], n)
    output = {
        **meta, **point_metrics(validation_truth, prediction[0, len(pool):], scales),
        "latent_dimension": latent.shape[-1],
        "mean_U_to_L_latent_min_sq_distance": float(nearest.mean()),
    }
    choices = {
        "raw_latent_core_set": coreset_tp_select(latent[n:], latent[:n], 32),
        "fixed_chemistry_core_set": joint_coverage_select(fixed, n, 32),
        "latent_fixed_fused_core_set": joint_coverage_select((geometry + fixed) / 2, n, 32),
    }
    factors = shortlist = None
    if len(pool_pred) >= 2:
        scale = tuple(scales[target] for target in ("V1", "V2"))
        uncertainty = population_qbc(pool_pred, scale)
        hybrid = hybrid_top25_v2(latent, pool_pred, n, scale)
        shortlist = hybrid["shortlist_pool_positions"]
        choices.update({
            "historical_hybrid": hybrid["selected_pool_positions"],
            "qbc": np.argsort(-uncertainty, kind="stable")[:32],
            "full_pool_rank_hybrid": joint_coverage_select(geometry, n, 32, uncertainty=uncertainty),
        })
        factors = ensemble_factors(pool_pred[..., [1, 4]] / scale)
        config = CONFIG["acquisition"]
        params = {"observation_noise": config["observation_noise_standardized"],
                  "risk_weights": config["endpoint_weights_on_standardized_q50"]}
        unconstrained = posterior_ivr(factors, factors, **params)
        constrained = posterior_ivr(factors[shortlist], factors, **params)
        choices["ensemble_ivr"] = unconstrained["selected_candidate_positions"]
        choices["shortlist_ensemble_ivr"] = shortlist[constrained["selected_candidate_positions"]]
        if gradient_path is not None and not meta["source_round"]:
            grad_path = gradient_path / path.name
            grad_receipt = json.loads((grad_path / "receipt.json").read_text())
            grad_archive = grad_path / "arrays.npz"
            if (sha256_file(grad_archive) != grad_receipt["arrays_sha256"]
                    or any(grad_receipt[key] != meta[key] for key in (
                        "source_checkpoint_sha256", "ordered_L_t_hash", "ordered_U_t_hash"))):
                raise RuntimeError("primary gradient bank has different state or digest")
            with np.load(grad_archive) as gradients:
                grad = gradients["gradient_sketch"].astype(float) / np.array(scale)[None, :, None]
            risk = gradient_ivr(grad[n:], grad[:n], grad[n:],
                                prior_precision=config["gradient"]["prior_precision"], **params)
            candidates_q50 = pool_pred[..., [1, 4]] / scale
            change = emcm_mse(candidates_q50[0], grad[n:], candidates_q50,
                              risk_weights=config["endpoint_weights_on_standardized_q50"])
            choices["gradient_ivr"] = risk["selected_candidate_positions"]
            choices["emcm_mse"] = change["selected_candidate_positions"]
            output.update({
                "gradient_ivr_initial_risk": risk["audit"]["initial_risk"],
                "gradient_ivr_final_risk": risk["audit"]["final_risk"],
                "gradient_ivr_oracle_covariance_error": risk["audit"]["direct_covariance_max_error"],
                "gradient_ivr_proxy_selection_seconds": risk["audit"]["elapsed_seconds"],
                "gradient_full_cpu_extraction_seconds": grad_receipt["gradient_seconds"],
                "emcm_mean_pairwise_absolute_cosine": change["audit"]["mean_pairwise_absolute_cosine"],
            })
        output.update({
            "global_top32_initial_latent_distance_outside_shortlist": len(
                set(np.argsort(-nearest, kind="stable")[:32]) - set(shortlist)),
            "global_top32_singleton_ivr_outside_shortlist": len(
                set(np.argsort(-unconstrained["initial_scores"], kind="stable")[:32]) - set(shortlist)),
            "greedy_ivr_b32_outside_shortlist": len(set(choices["ensemble_ivr"]) - set(shortlist)),
            "risk_initial": unconstrained["audit"]["initial_risk"],
            "risk_after_full_pool_ivr": unconstrained["audit"]["final_risk"],
            "risk_after_shortlist_ivr": constrained["audit"]["final_risk"],
        })
    label_mols = set(frame.iloc[labeled]["canonical_smiles"])
    rows = []
    for name, positions in choices.items():
        positions = np.asarray(positions, dtype=int)
        selected = frame.iloc[pool[positions]]
        molecules = set(selected["canonical_smiles"])
        remaining_latent = np.minimum(nearest, _squared_distances(latent[n:], latent[n + positions]).min(axis=1))
        fixed_before = fixed[n:, :n].min(axis=1)
        fixed_after = np.minimum(fixed_before, fixed[n:, n + positions].min(axis=1))
        rows.append({
            "seed": meta["seed"], "source_round": meta["source_round"], "labels": n, "method": name,
            "distinct_molecules": len(molecules), "previously_unlabeled_molecules": len(molecules - label_mols),
            "latent_coverage_reduction": nearest.mean() - remaining_latent.mean(),
            "fixed_coverage_reduction": fixed_before.mean() - fixed_after.mean(),
            "selected_outside_top25": len(set(positions) - set(shortlist)) if shortlist is not None else None,
            "selected_canonical_indices": " ".join(map(str, pool[positions])),
        })
    return output, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gradient-capture", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(SOURCE_DATA, usecols=["canonical_smiles", "PE/EA", "V/ul", "loading solvent",
                                             "Volume of loading solvent/ul"])
    states, batches = [], []
    for seed in CONFIG["stage_a"]["seeds"]:
        for source_round in CONFIG["frozen_states"]["random_rounds"]:
            state, batch = analyze(args.capture / f"seed_{seed}_round_{source_round:02d}", frame, args.gradient_capture)
            states.append(state)
            batches.extend(batch)
            print(f"Compared frozen selectors for {seed} round {source_round}", flush=True)
    info = pd.json_normalize(states, sep="_")
    info.to_csv(args.output / "state_diagnostics.csv", index=False)
    table = pd.DataFrame(batches)
    table.to_csv(args.output / "representation_batches.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.8, 4), layout="constrained")
    for method, sub in table.groupby("method", sort=False):
        if set(sub.labels) != {333, 525, 813, 1005}:
            continue
        grouped = sub.groupby("labels")["previously_unlabeled_molecules"]
        ax.errorbar(grouped.mean().index, grouped.mean(), yerr=grouped.std(), marker="o",
                    label=method.replace("_", " "))
    ax.set(xlabel="Current labeled rows on Random trajectory", ylabel="New molecules in proposed B32")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.savefig(args.output / "representation_coverage.png", dpi=180)


if __name__ == "__main__":
    main()
