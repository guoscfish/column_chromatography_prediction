"""Compare accepted and numerical B32s against the same frozen L333 state."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from l333_common import (
    CONDITION_NAMES, DEFAULT_FROZEN_ROOT, DEFAULT_STAGE_SCORES_ROOT, ENSEMBLE, PLATFORM, ROOT, SEEDS, STUDY,
)
from l333_common import load_l333, read_json, require, verify
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v4_method_improvement_20261202.fusion import build_fusion_geometry

DEFAULT_BANK_ROOT = Path("/private/tmp/purellm-protocol-audit-20261205")
QUANTILES = {"mean": np.mean, "p95": lambda x: np.quantile(x, 0.95),
             "p99": lambda x: np.quantile(x, 0.99), "max": np.max}


def radius_metrics(before, after, kind):
    result = {}
    for name, summary in QUANTILES.items():
        start, end = float(summary(before)), float(summary(after))
        result.update({f"{kind}_{name}_before": start, f"{kind}_{name}_after": end,
                       f"{kind}_{name}_reduction_fraction": (start - end) / start if start else 0.0})
    return result


def high_signals(state):
    predictions = state.predictions
    q50 = {e: predictions[f"{e}_q50"].to_numpy() for e in ("V1", "V2")}
    signed_span = {e: (predictions[f"{e}_q90"] - predictions[f"{e}_q10"]).to_numpy() for e in ("V1", "V2")}
    raw = {**{f"{e}_q50": q50[e] for e in q50}, **{f"{e}_span": abs(span) for e, span in signed_span.items()}}
    thresholds = {name: float(np.quantile(values, 0.90)) for name, values in raw.items()}
    groups = {name: values >= thresholds[name] for name, values in raw.items()}
    groups["any"] = np.logical_or.reduce(list(groups.values()))
    for endpoint in q50:
        groups[f"{endpoint}_q50_and_span"] = groups[f"{endpoint}_q50"] & groups[f"{endpoint}_span"]
    return raw, signed_span, thresholds, groups


def pair_rows(state, positions, identity):
    chosen = state.pool[positions]
    membership = np.zeros(len(state.ids), dtype=np.int8)
    membership[state.labeled], membership[chosen] = 1, 2
    details = []
    summary = {}
    for axis, pairs in state.strict_pairs.items():
        left, right = membership[pairs].T
        internal = (left == 2) & (right == 2)
        to_l = (left + right == 3)
        touched = np.unique(np.r_[pairs[internal].ravel(),
                                  pairs[to_l & (left == 2), 0], pairs[to_l & (right == 2), 1]])
        prefix = CONDITION_NAMES[axis]
        summary.update({f"strict_{prefix}_batch_pairs": int(internal.sum()),
                        f"strict_{prefix}_labeled_pairs": int(to_l.sum()),
                        f"strict_{prefix}_selected_rows": len(touched),
                        f"{prefix}_levels": state.data.iloc[chosen][axis].nunique()})
        for row, relation in [(pair, "batch_internal") for pair in pairs[internal]] + [
            (pair, "batch_to_L") for pair in pairs[to_l]
        ]:
            a, b = row
            details.append({
                **identity, "axis": axis, "relation": relation,
                "left_sample_id": state.ids[a], "right_sample_id": state.ids[b],
                "left_role": "B" if membership[a] == 2 else "L",
                "right_role": "B" if membership[b] == 2 else "L",
                "left_axis_value": state.data.at[a, axis], "right_axis_value": state.data.at[b, axis],
            })
    return summary, details


def exact_scoring_from_bank(state, path):
    receipt_path = path.with_suffix(".receipt.json")
    receipt = read_json(receipt_path)
    verify(path, receipt["bank_sha256"])
    require(
        receipt["seed"] == state.seed
        and receipt["checkpoint_sha256"] == state.checkpoint_sha256
        and receipt["checkpoint_state_hash"] == state.checkpoint_state_hash
        and receipt["ordered_labeled_ids_sha256"] == state.provenance["ordered_L_sha256"]
        and receipt["ordered_pool_ids_sha256"] == state.provenance["ordered_U_sha256"]
        and receipt["endpoint_scales"] == state.provenance["endpoint_scales"]
        and receipt["singleton_scores_file_sha256"] == state.provenance["gradient_singleton_sha256"]
        and receipt["test_truth_access_count"] == 0,
        f"seed {state.seed}: gradient bank and pool provenance mismatch",
    )
    bank = np.load(path, allow_pickle=False).astype(np.float64)
    require(bank.shape == (3330, 2, 512) and np.isfinite(bank).all(), f"seed {state.seed}: invalid gradient bank")
    gradients = bank[:len(state.labeled)].reshape(-1, bank.shape[-1])
    candidate = bank[len(state.labeled):]
    reference = candidate.reshape(-1, bank.shape[-1])
    precision = np.eye(bank.shape[-1]) + gradients.T @ gradients
    moment = reference.T @ reference / len(reference)
    factor = cho_factor(precision)
    cross = cho_solve(factor, candidate.reshape(-1, bank.shape[-1]).T).T.reshape(candidate.shape)
    noise = np.eye(2)
    innovation = noise + cross @ candidate.swapaxes(-1, -2)
    numerator = cross @ moment @ cross.swapaxes(-1, -2)
    singleton = np.trace(np.linalg.solve(innovation, numerator), axis1=-2, axis2=-1)
    diff = singleton - state.ivr_singleton_score
    relative_l2 = float(np.linalg.norm(diff) / np.linalg.norm(state.ivr_singleton_score))
    require(np.isclose(relative_l2, receipt["singleton_score_relative_l2_error"], rtol=1e-6, atol=1e-11),
            f"seed {state.seed}: independent direct solve disagrees with bank replay")
    risk0 = float(np.trace(cho_solve(factor, moment)))
    results = {}
    for method, positions in state.batches.items():
        batch = candidate[positions].reshape(-1, bank.shape[-1])
        posterior = precision + batch.T @ batch
        residual = float(np.trace(cho_solve(cho_factor(posterior), moment)))
        results[method] = (risk0, residual)
    archived = pd.read_csv(STUDY / "diagnostics/fixed_ivr_risk.csv").query("budget == 333 and seed == @state.seed")
    archived_risk = archived["cross_risk.current_batch_current_reference"].item()
    require(np.isclose(archived_risk, receipt["historical_frozen_final_risk"], rtol=1e-10)
            and np.isclose(results["gradient_ivr32"][1], receipt["reconstructed_frozen_final_risk"], rtol=1e-9),
            f"seed {state.seed}: archived-batch posterior risk differs from the independent bank replay")
    state.provenance["gradient_bank"] = {
        "sha256": receipt["bank_sha256"], "receipt_sha256": sha256_file(receipt_path),
        "origin": receipt["origin"], "historical_bank_sha256": receipt["historical_bank_sha256"],
        "singleton_score_relative_l2_error": relative_l2,
        "max_absolute_singleton_difference": float(np.max(abs(diff))),
        "regreedy_archived_B32_overlap": receipt["cpu_regreedy_frozen_b32_set_overlap"],
        "frozen_v4_ivr_batch_final_risk": archived_risk,
        "audit_ivr_batch_final_risk": results["gradient_ivr32"][1],
    }
    return results


def summarize_seed(state, scores):
    geometry = build_fusion_geometry(state.data, state.latent, state.labeled, state.pool)
    lsize = len(state.labeled)
    latent, chemical = geometry.latent_distances, geometry.chemical_distances
    latent_before, chemical_before = (distance[lsize:, :lsize].min(axis=1) for distance in (latent, chemical))
    ivr_ranks, qbc_ranks = (rankdata(x, method="average") / len(x) for x in (state.ivr_singleton_score, state.qbc))
    raw, signed_span, thresholds, groups = high_signals(state)
    molecular = state.data.canonical_smiles.to_numpy()
    in_labeled = set(molecular[state.labeled])
    not_in_labeled = ~np.isin(molecular[state.pool], list(in_labeled))
    state.provenance["prediction_risk_cutoffs"] = thresholds
    state.provenance["prediction_risk_group_sizes"] = {key: int(mask.sum()) for key, mask in groups.items()}
    state.provenance["quantile_crossings_in_pool"] = {e: int((span < 0).sum()) for e, span in signed_span.items()}
    summaries, selected_rows, condition_pairs = [], [], []
    for method, positions in state.batches.items():
        identity = {"seed": state.seed, "method": method, "active_labels": 333}
        chosen = state.pool[positions]
        centers = lsize + positions
        latent_after, chemical_after = (
            np.minimum(before, distance[np.ix_(np.arange(lsize, len(geometry.latent)), centers)].min(axis=1))
            for before, distance in ((latent_before, latent), (chemical_before, chemical))
        )
        summary, details = pair_rows(state, positions, identity)
        condition_pairs.extend(details)
        summary.update({
            **identity, "gradient_ivr_singleton_mean_percentile": 100 * ivr_ranks[positions].mean(),
            "gradient_ivr_singleton_median_percentile": 100 * np.median(ivr_ranks[positions]),
            "qbc_mean_percentile": 100 * qbc_ranks[positions].mean(),
            "qbc_median_percentile": 100 * np.median(qbc_ranks[positions]),
            "fl_gain_mean_squared_latent_distance": float((latent_before - latent_after).mean()),
            "fl_gain_sum_squared_latent_distance": float((latent_before - latent_after).sum()),
            "distinct_molecules": len(set(molecular[chosen])),
            "new_molecules": len(set(molecular[chosen]) - in_labeled),
            "new_molecule_rows": int(not_in_labeled[positions].sum()),
            "chemical_mean_pair_distance": float(chemical[np.ix_(centers, centers)][np.triu_indices(len(centers), 1)].mean()),
            **radius_metrics(latent_before, latent_after, "latent"),
            **radius_metrics(chemical_before, chemical_after, "chemical"),
        })
        if scores is not None:
            initial, final = scores[method]
            summary.update({
                "ivr_initial_risk": initial, "ivr_final_risk": final,
                "ivr_batch_risk_reduction": initial - final,
                "ivr_batch_risk_reduction_fraction": 1 - final / initial,
                "ivr_batch_risk_reduction_vs_ivr32": (initial - final) / (initial - scores["gradient_ivr32"][1]),
                "ivr_bank_origin": state.provenance["gradient_bank"]["origin"],
            })
        for name, rows in groups.items():
            prefix = f"high_{name}"
            summary[f"{prefix}_selected_rows"] = int(rows[positions].sum())
            reduction = float((latent_before[rows] - latent_after[rows]).sum())
            baseline = float(latent_before[rows].sum())
            summary[f"{prefix}_latent_reduction_fraction"] = reduction / baseline if baseline else None
        for endpoint in signed_span:
            summary[f"{endpoint}_crossed_selected_rows"] = int((signed_span[endpoint][positions] < 0).sum())

        for order, position in enumerate(positions, 1):
            index = state.pool[position]
            record = {
                **identity, "selection_order": order, "sample_id": state.ids[index],
                "new_molecule": bool(not_in_labeled[position]),
                "gradient_ivr_singleton_percentile": 100 * ivr_ranks[position],
                "qbc_percentile": 100 * qbc_ranks[position],
                "latent_nearest_labeled": latent_before[position], "chemical_nearest_labeled": chemical_before[position],
                **{key: float(values[position]) for key, values in raw.items()},
                **{f"high_{key}": bool(mask[position]) for key, mask in groups.items()},
            }
            selected_rows.append(record)
        summaries.append(summary)
    return summaries, selected_rows, condition_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-root", type=Path, default=DEFAULT_FROZEN_ROOT)
    parser.add_argument("--stage-scores-root", type=Path, default=DEFAULT_STAGE_SCORES_ROOT)
    parser.add_argument("--bank-root", type=Path, default=DEFAULT_BANK_ROOT)
    parser.add_argument("--summary-without-banks", action="store_true",
                        help="Produce coverage summaries while separately rebuilding missing checkpoint gradients")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    rows, selections, pairs, provenance = [], [], [], []
    with threadpool_limits(limits=2, user_api="blas"):
        for seed in SEEDS:
            state = load_l333(seed, args.frozen_root, args.stage_scores_root)
            risk = None
            if not args.summary_without_banks:
                path = args.bank_root / f"seed_{seed}/gradient_bank.npy"
                risk = exact_scoring_from_bank(state, path)
            summary, selected, contrasts = summarize_seed(state, risk)
            rows.extend(summary)
            selections.extend(selected)
            pairs.extend(contrasts)
            provenance.append(state.provenance)
            print(f"L333 seed {seed}: verified {len(summary)} B32s", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for suffix, records in (("metrics", rows), ("selected_rows", selections), ("strict_pairs", pairs)):
        path = args.output / f"l333_{suffix}.csv"
        pd.DataFrame(records).to_csv(path, index=False)
        outputs[path.name] = sha256_file(path)
    shared_inputs = (
        PLATFORM / "astra_xhigh_l493.tar.gz", PLATFORM / "astra_xhigh_l493_sha256.csv",
        STUDY / "behavior/accepted_batch_ids.csv", STUDY / "PURELLM_PHASE_D_BATCHES.json",
        STUDY / "diagnostics/frozen_batches.csv", STUDY / "diagnostics/frozen_states.csv",
        STUDY / "diagnostics/fixed_ivr_risk.csv", ENSEMBLE / "receipt.json",
        ENSEMBLE / "pool_scores.csv", Path(__file__), Path(__file__).with_name("l333_common.py"),
    )
    source_rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    (args.output / "l333_provenance.json").write_text(
        json.dumps({"git_head": source_rev, "seeds": provenance, "outputs_sha256": outputs,
                    "shared_input_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in shared_inputs},
                    "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
                    "cpu_only": True, "complete_batch_ivr": not args.summary_without_banks,
                    "new_fits": 0, "new_llm_calls": 0, "sealed_test_labels_accessed": 0},
                   indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
