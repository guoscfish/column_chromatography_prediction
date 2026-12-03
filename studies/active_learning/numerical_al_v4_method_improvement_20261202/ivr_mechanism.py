"""Audit frozen V3 Gradient-IVR scores, conditional paths and target spectra on CPU."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127 import posterior
from ..numerical_al_v2_20261127.summarize_local_response import features
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from ..numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array
from .frozen import CONFIG, STUDY, assert_digest, read
from .history import V3
from .ivr import reference_positions

BUDGETS = (525, 813, 1005, 1229)
METHOD = "gradient_ivr32"
N_PICK = 32
TARGETS = ("current_u", "fixed_u0")
FIELDS = ("canonical_smiles", "EA_fraction", "V/ul", "Volume of loading solvent/ul", "loading solvent")
PUBLISHED = V3 / "reports" / "sealed_L1485"


def moment(blocks):
    flat = blocks.reshape(-1, blocks.shape[-1])
    result = flat.T @ flat / len(flat)
    return (result + result.T) / 2


def percent(numerator, denominator):
    return 100 * numerator / denominator if denominator else np.nan


def profile(scores):
    ordered = np.sort(scores)
    p = np.percentile(scores, [1, 5, 25, 50, 75, 90, 95, 99])
    return {
        **{f"p{key:02d}": value for key, value in zip((1, 5, 25, 50, 75, 90, 95, 99), p, strict=True)},
        "min": ordered[0], "max": ordered[-1], "positive_dynamic_range": ordered[-1] / ordered[ordered > 0][0],
        "p99_to_median": p[-1] / p[3], "max_to_median": ordered[-1] / p[3],
        "rank_1_2_margin": ordered[-1] - ordered[-2],
        "rank_1_2_margin_pct": percent(ordered[-1] - ordered[-2], ordered[-1]),
        "rank_32_33_margin": ordered[-N_PICK] - ordered[-N_PICK - 1],
        "rank_32_33_margin_pct": percent(ordered[-N_PICK] - ordered[-N_PICK - 1], ordered[-N_PICK]),
    }


def greedy_path(candidates, moments, pick_target):
    """Retain complete scores for each reference on the identical conditioned prefix."""
    size, _, dim = candidates.shape
    noise = np.eye(2)
    covariance = np.eye(dim)
    q = candidates.copy()
    h = {name: q @ target for name, target in moments.items()}
    available = np.ones(size, dtype=bool)
    selected, stages, rows = [], [], []
    alternate = next(name for name in moments if name != pick_target)
    for step in range(N_PICK):
        scores = {name: posterior._conditional_scores(candidates, q, h[name], noise) for name in moments}
        stages.append(scores)
        positions = np.flatnonzero(available)
        ranks = {name: rankdata(-score[positions], method="min") for name, score in scores.items()}
        optima = {name: int(positions[np.argmax(score[positions])]) for name, score in scores.items()}
        winner, other = optima[pick_target], optima[alternate]
        winner_local, other_local = positions.searchsorted([winner, other])
        row = {
            "path": pick_target, "step": step + 1, "winner_position": winner,
            "alternate_winner_position": other,
            "cross_target_spearman": spearmanr(scores[pick_target][positions], scores[alternate][positions]).statistic,
            "own_singleton_to_step_spearman": spearmanr(
                stages[0][pick_target][positions], scores[pick_target][positions]
            ).statistic,
            "winner_own_singleton_rank": int(rankdata(-stages[0][pick_target], method="min")[winner]),
            "winner_rank_under_alternate_target": int(ranks[alternate][winner_local]),
            "alternate_winner_rank_under_path_target": int(ranks[pick_target][other_local]),
            "winner_own_score": scores[pick_target][winner],
            "winner_alternate_score": scores[alternate][winner],
            "alternate_winner_own_score": scores[alternate][other],
            "alternate_winner_path_score": scores[pick_target][other],
            "regret_other_winner_own_pct": percent(scores[pick_target][winner] - scores[pick_target][other],
                                                    scores[pick_target][winner]),
            "regret_path_winner_alternate_pct": percent(scores[alternate][other] - scores[alternate][winner],
                                                        scores[alternate][other]),
            "top32_overlap": len(set(positions[np.argsort(ranks[pick_target], kind="stable")[:N_PICK]])
                                 & set(positions[np.argsort(ranks[alternate], kind="stable")[:N_PICK]])),
        }
        for name, values in scores.items():
            row.update({f"{name}_{key}": value for key, value in profile(values[positions]).items()})
        selected.append(winner)
        available[winner] = False
        selected_block = candidates[winner]
        innovation = noise + q[winner] @ selected_block.T
        factor = cho_factor((innovation + innovation.T) / 2, lower=True, check_finite=False)
        h[alternate] -= (q @ selected_block.T) @ cho_solve(factor, h[alternate][winner].copy(), check_finite=False)
        previous = float(np.einsum("ij,ji->", covariance, moments[pick_target]))
        posterior._update(winner, candidates, covariance, q, h[pick_target], noise)
        updated = float(np.einsum("ij,ji->", covariance, moments[pick_target]))
        if not np.isclose(previous - updated, scores[pick_target][winner], rtol=1e-7, atol=1e-11):
            raise RuntimeError("conditional selected score does not match risk difference")
        rows.append(row)
    return np.asarray(selected), stages, rows, covariance


def information_overlap(left, right):
    """Hilbert–Schmidt similarity between two endpoint information blocks."""
    cross = (left.reshape(-1, left.shape[-1]) @ right.reshape(-1, right.shape[-1]).T)
    numerator = np.sum(cross.reshape(len(left), 2, len(right), 2) ** 2, axis=(1, 3))
    lhs = np.linalg.norm(left @ left.swapaxes(-1, -2), axis=(1, 2))
    rhs = np.linalg.norm(right @ right.swapaxes(-1, -2), axis=(1, 2))
    den = lhs[:, None] * rhs
    return np.divide(numerator, den, out=np.zeros_like(numerator), where=den > 0)


def pair_median(blocks):
    overlaps = information_overlap(blocks, blocks)
    return np.median(overlaps[np.triu_indices(len(overlaps), 1)])


def swap_costs(candidates, moments, covariance, outgoing, alternatives):
    """Evaluate a one-for-one replacement with all 31 other rows fixed."""
    removed = candidates[outgoing]
    projection = removed @ covariance
    complement = np.eye(2) - projection @ removed.T
    factor = cho_factor((complement + complement.T) / 2, lower=True, check_finite=False)
    retained = covariance + projection.T @ cho_solve(factor, projection, check_finite=False)
    blocks = candidates[alternatives]
    q = blocks @ retained
    costs = {}
    for name, target in moments.items():
        deletion = np.einsum("ij,ji->", retained - covariance, target)
        score = posterior._conditional_scores(blocks, q, q @ target, np.eye(2))
        costs[name] = deletion - score
    return costs


def spectral_metrics(current, fixed):
    a, va = np.linalg.eigh(current)
    b, vb = np.linalg.eigh(fixed)
    a = np.maximum(a, 0)
    b = np.maximum(b, 0)
    a_p, b_p = a / a.sum(), b / b.sum()
    r = {
        "relative_frobenius_shift": np.linalg.norm(fixed - current) / np.linalg.norm(current),
        "trace_ratio_fixed_over_current": b.sum() / a.sum(),
        "normalized_eigenvalue_tv": np.abs(a_p - b_p).sum() / 2,
        "top10_subspace_alignment": np.linalg.norm(va[:, -10:].T @ vb[:, -10:]) ** 2 / 10,
    }
    for name, s in zip(TARGETS, (a_p, b_p), strict=True):
        r[f"{name}_entropy_rank"] = np.exp(-np.sum(s[s > 0] * np.log(s[s > 0])))
        r[f"{name}_top10_trace_share"] = s[-10:].sum()
    return r, va[:, -10:]


def decompose_covariate_shifts(data, pool, u0, q, pool_positions, fixed_positions, directions):
    shift_cols = {"posterior_trace_energy": np.mean(np.sum(q ** 2, axis=-1), axis=-1),
                  "current_top10_energy": np.mean(np.sum((q @ directions) ** 2, axis=-1), axis=-1)}
    reference = data.iloc[u0]
    current = data.iloc[pool]
    result = []
    for field in FIELDS:
        frame0 = pd.DataFrame({name: values[fixed_positions] for name, values in shift_cols.items()})
        frame_u = pd.DataFrame({name: values[pool_positions] for name, values in shift_cols.items()})
        frame0["level"] = reference[field].fillna("<missing>").astype(str).to_numpy()
        frame_u["level"] = current[field].fillna("<missing>").astype(str).to_numpy()
        freq0 = frame0.level.value_counts(normalize=True)
        frequ = frame_u.level.value_counts(normalize=True).reindex(freq0.index, fill_value=0)
        mu0 = frame0.groupby("level").mean().reindex(freq0.index)
        muu = frame_u.groupby("level").mean().reindex(freq0.index).fillna(mu0)
        # A stratum absent from U has no current conditional mean. Use its U0 mean
        # to assign its introduced mass to composition and zero to within-stratum.
        total_variation = np.abs(freq0 - frequ).sum() / 2
        for key in shift_cols:
            composition = float(((freq0 - frequ) * muu[key]).sum())
            within = float((freq0 * (mu0[key] - muu[key])).sum())
            delta = float(frame0[key].mean() - frame_u[key].mean())
            np.testing.assert_allclose(composition + within, delta, atol=1e-12)
            result.append({
                "covariate": field, "energy_measure": key, "weight_total_variation": total_variation,
                "fixed_mass_absent_current": freq0[frequ == 0].sum(), "difference": delta,
                "marginal_composition_component": composition, "within_stratum_component": within,
            })
    return result


def load_sealed(args, official, batches, expected, ids, l0, u0, seed, budget):
    round_index = (budget - CONFIG["initial_labels"]) // CONFIG["batch_size"]
    path = args.archive / "rounds" / f"{METHOD}-{seed}" / f"round_{round_index:02}"
    fit_file = path / "fit_receipt.json"
    sel_file = path / "selection_receipt.json"
    assert_digest(fit_file, official.at[(METHOD, seed, budget), "fit_receipt_sha256"])
    assert_digest(sel_file, batches.at[(METHOD, seed, budget), "selection_receipt_sha256"])
    fit, selection = read(fit_file), read(sel_file)
    assert_digest(fit_file, selection["fit_receipt_sha256"])
    contract_file = path / "acquisition_artifacts" / "contract.json"
    assert_digest(contract_file, selection["files"]["acquisition_artifacts/contract.json"])
    contract = read(contract_file)
    labeled = checked_array(path, fit, "labeled_indices")
    pool = checked_array(path, fit, "unlabeled_indices")
    ckpt = fit["fit"]["checkpoint_sha256"]
    if (
        len(labeled) != budget or len(np.unique(labeled)) != budget
        or not np.array_equal(labeled[:len(l0)], l0)
        or not np.array_equal(pool, u0[~np.isin(u0, labeled[len(l0):])])
        or ckpt != expected.checkpoint_sha256 or ckpt != contract["source_checkpoint_sha256"]
        or fit["fit"]["checkpoint_state_hash"] != contract["source_checkpoint_state_hash"]
        or fit["test_truth_access_count"] or selection["test_truth_access_count"]
        or stable_hash(ids[labeled].tolist()) != contract["ordered_labeled_ids_hash"]
        or stable_hash(ids[pool].tolist()) != contract["ordered_pool_ids_hash"]
    ):
        raise RuntimeError("invalid archived checkpoint, label support or candidate support")
    for name in ("gradient_bank.npy", "singleton_scores.csv"):
        relative = "acquisition_artifacts/" + name
        assert_digest(path / relative, selection["files"][relative])
    bank = np.load(path / "acquisition_artifacts" / "gradient_bank.npy", allow_pickle=False)
    scores = pd.read_csv(path / "acquisition_artifacts" / "singleton_scores.csv")
    if bank.shape != (3330, 2, 512) or scores.sample_id.tolist() != ids[pool].tolist():
        raise RuntimeError("bank shape or candidate order differs from archive")
    return labeled, pool, bank, selection["outgoing_ids"], scores.singleton_score.to_numpy(), {
        "fit_receipt_sha256": sha256_file(fit_file), "selection_receipt_sha256": sha256_file(sel_file),
        "checkpoint_sha256": ckpt, "gradient_bank_sha256": selection["files"]["acquisition_artifacts/gradient_bank.npy"],
        "gradient_bank_bytes": bank.nbytes + 128,
    }


def analyze(seed, budget, data, labeled, pool, u0, bank, expected_ids, expected_scores, expected):
    ids = data.sample_id.to_numpy()
    key = {"seed": seed, "budget": budget}
    cur = np.arange(len(labeled), len(bank))
    ref = reference_positions(labeled, pool, u0)
    acquired = ref[ref < len(labeled)]
    q = posterior.gradient_posterior_factors(bank, bank[:len(labeled)],
                                            prior_precision=1.0, observation_noise=np.eye(2))
    target_moments = {name: moment(q[index]) for name, index in zip(TARGETS, (cur, ref), strict=True)}
    paths = {name: greedy_path(q[cur], target_moments, name) for name in TARGETS}
    current, fixed = (paths[name][0] for name in TARGETS)
    initial = paths[TARGETS[0]][1][0]
    np.testing.assert_allclose(initial[TARGETS[0]], expected_scores, rtol=1e-10, atol=1e-12)
    if ids[pool[current]].tolist() != expected_ids:
        raise RuntimeError("Current-U path differs from sealed V3 B32")
    risks = {}
    for path, (_, _, _, cov) in paths.items():
        for target, matrix in target_moments.items():
            value = float(np.einsum("ij,ji->", cov, matrix))
            field = f"{'current' if path == TARGETS[0] else 'fixed'}_batch_{'current' if target == TARGETS[0] else 'fixed'}_reference"
            np.testing.assert_allclose(value, expected[f"cross_risk.{field}"], atol=1e-11)
            risks[field] = value
    comparison = {
        "fixed_target_final_risk_improvement_pct": percent(
            risks["current_batch_fixed_reference"] - risks["fixed_batch_fixed_reference"],
            risks["current_batch_fixed_reference"]),
        "current_target_final_risk_improvement_pct": percent(
            risks["current_batch_current_reference"] - risks["fixed_batch_current_reference"],
            risks["current_batch_current_reference"]),
        "fixed_target_risk_gap_pct_of_current_batch_gain": percent(
            risks["current_batch_fixed_reference"] - risks["fixed_batch_fixed_reference"],
            np.trace(target_moments[TARGETS[1]]) - risks["current_batch_fixed_reference"]),
    }
    paths_rows = []
    for _, _, rows, _ in paths.values():
        paths_rows.extend({**key, **row, "winner_id": ids[pool[row["winner_position"]]],
                           "alternate_winner_id": ids[pool[row["alternate_winner_position"]]]} for row in rows)
    shared = sorted(set(current) & set(fixed))
    first_divergence = next((i + 1 for i, (a, b) in enumerate(zip(current, fixed, strict=True)) if a != b), None)
    spectral, directions = spectral_metrics(*target_moments.values())
    raw, _ = spectral_metrics(moment(bank[cur]), moment(bank[ref]))
    alpha = len(acquired) / len(ref)
    residual = target_moments[TARGETS[1]] - ((1 - alpha) * target_moments[TARGETS[0]] + alpha * moment(q[acquired]))
    np.testing.assert_allclose(residual, 0, atol=1e-12)
    for field in ("relative_frobenius_shift", "normalized_eigenvalue_tv", "top10_subspace_alignment"):
        spectral[f"raw_{field}"] = raw[field]
    metadata = {
        **key, **risks, **comparison, **spectral, "acquired_mass": alpha, "intersection": len(shared),
        "first_divergent_step": first_divergence, "singleton_spearman": spearmanr(*initial.values()).statistic,
        "singleton_top32_intersection": len(set(np.argsort(-initial[TARGETS[0]], kind="stable")[:N_PICK])
                                           & set(np.argsort(-initial[TARGETS[1]], kind="stable")[:N_PICK])),
        "current_pair_median_raw": pair_median(bank[cur][current]), "fixed_pair_median_raw": pair_median(bank[cur][fixed]),
        "current_pair_median_conditional": pair_median(q[cur][current]),
        "fixed_pair_median_conditional": pair_median(q[cur][fixed]),
    }
    replacements = []
    post = q[cur]
    raw_candidates = bank[cur]
    ranks = {name: rankdata(-score, method="min") for name, score in initial.items()}
    for name, other in (TARGETS, TARGETS[::-1]):
        chosen = paths[name][0]
        only = [i for i in chosen if i not in shared]
        opposite = [i for i in paths[other][0] if i not in shared]
        if not only:
            continue
        post_similarity = information_overlap(post[only], post[opposite])
        raw_similarity = information_overlap(raw_candidates[only], raw_candidates[opposite])
        # A leave-one-out candidate and the opposite set are both legal at L.
        # Best analogues need not form unique pairs.
        for i, position in enumerate(only):
            step = int(np.flatnonzero(chosen == position)[0])
            closest = int(np.argmax(post_similarity[i]))
            matched = opposite[closest]
            costs = swap_costs(post, target_moments, paths[name][3], position, opposite)
            least_cost = int(np.argmin(costs[name]))
            if i == 0:
                swapped = np.r_[chosen[chosen != position], matched]
                design = post[swapped].reshape(-1, post.shape[-1])
                direct = cho_solve(cho_factor(np.eye(post.shape[-1]) + design.T @ design, lower=True),
                                   np.eye(post.shape[-1]), check_finite=False)
                for target, matrix in target_moments.items():
                    np.testing.assert_allclose(
                        costs[target][closest], np.einsum("ij,ji->", direct - paths[name][3], matrix), atol=1e-11
                    )
            norm = np.linalg.norm(raw_candidates[position]) * np.linalg.norm(raw_candidates[matched])
            raw_abs_cosine = abs(np.vdot(raw_candidates[position], raw_candidates[matched])) / norm if norm else np.nan
            row = {**key, "chosen_by": name, "step": step + 1, "candidate_id": ids[pool[position]],
                   "most_similar_opposite_id": ids[pool[matched]], "posterior_information_similarity": post_similarity[i, closest],
                   "raw_information_similarity_for_same_match": raw_similarity[i, closest],
                   "raw_flattened_abs_cosine_for_same_match": raw_abs_cosine,
                   "mean_posterior_information_similarity_to_opposite_only": post_similarity[i].mean(),
                   "opposite_only_candidate_count": len(opposite),
                   "closest_opposite_singleton_difference_pct_of_max": percent(
                       initial[name][matched] - initial[name][position], initial[name].max()),
                   "other_target_rank_at_pick_on_own_prefix": paths[name][2][step]["winner_rank_under_alternate_target"],
                   "other_target_score_regret_at_pick_pct": paths[name][2][step]["regret_path_winner_alternate_pct"],
                   "least_own_cost_opposite_id": ids[pool[opposite[least_cost]]]}
            for target in TARGETS:
                risk_full = np.einsum("ij,ji->", paths[name][3], target_moments[target])
                row[f"closest_swap_final_risk_change_pct_{target}"] = percent(costs[target][closest], risk_full)
                row[f"least_own_cost_swap_final_risk_change_pct_{target}"] = percent(costs[target][least_cost], risk_full)
                row[f"singleton_score_{target}"] = initial[target][position]
                row[f"singleton_rank_{target}"] = ranks[target][position]
                row[f"singleton_score_pct_of_max_{target}"] = percent(initial[target][position], initial[target].max())
            replacements.append(row)
    per_target = [{**key, "target": name, **profile(values)} for name, values in initial.items()]
    covariates = [{**key, **row} for row in decompose_covariate_shifts(data, pool, u0, q, cur, ref, directions)]
    candidate_rows = []
    if budget == 1229:
        selected_steps = {name: {position: i + 1 for i, position in enumerate(paths[name][0])} for name in TARGETS}
        candidate_rows = [{**key, "candidate_id": sample_id,
                           **{f"score_{name}": initial[name][i] for name in TARGETS},
                           **{f"rank_{name}": ranks[name][i] for name in TARGETS},
                           **{f"selected_step_{name}": selected_steps[name].get(i) for name in TARGETS}}
                          for i, sample_id in enumerate(ids[pool])]
    return metadata, paths_rows, replacements, per_target, covariates, candidate_rows


def plot(tables, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = tables["greedy_stages"]
    late = stages[stages.budget == 1229]
    candidates = tables["l1229_singleton_scores"]
    summary = tables["states"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for seed, rows in candidates.groupby("seed"):
        axes[0].scatter(rows.rank_current_u, rows.rank_fixed_u0, s=5, alpha=0.24, label=seed)
    axes[0].set(xlim=(0, 125), ylim=(0, 125), xlabel="Rank under current U", ylabel="Rank under fixed $U_0$",
                title="L1229 singleton rank")
    axes[0].axhline(32, color="black", lw=.6, ls="--")
    axes[0].axvline(32, color="black", lw=.6, ls="--")
    for name, block in late.groupby("path"):
        y = block.groupby("step").winner_rank_under_alternate_target
        axes[1].plot(y.median(), label=name)
        axes[1].fill_between(y.median().index, y.min(), y.max(), alpha=.15)
    axes[1].set(yscale="log", xlabel="Greedy step", ylabel="Rank under alternate target",
                title="Same prefix at each step")
    axes[1].legend(frameon=False, fontsize=8)
    for seed, rows in summary.groupby("seed"):
        axes[2].plot(rows.intersection, rows.fixed_target_risk_gap_pct_of_current_batch_gain, "o-", label=seed)
    axes[2].set(xlabel="B32 intersection", ylabel="Risk gap as % of Current-U batch gain",
                title="Target risk versus overlap")
    axes[2].invert_xaxis()
    axes[2].legend(frameon=False, fontsize=8, title="Seed")
    fig.savefig(output / "ivr_margins_and_overlap.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=STUDY / "diagnostics" / "ivr_mechanism")
    args = parser.parse_args()
    started, cpu_started = time.perf_counter(), time.process_time()
    official = pd.read_csv(PUBLISHED / "per_round.csv").set_index(["method", "seed", "active_labels"])
    batches = pd.read_csv(PUBLISHED / "batches.csv").set_index(["method", "seed", "active_labels"])
    expected = pd.read_csv(STUDY / "diagnostics" / "fixed_ivr_risk.csv").set_index(["seed", "budget"])
    assert_digest(SOURCE_DATA, read(V3 / "FROZEN_CONFIG.json")["source_data_sha256"])
    data = features()
    ids = data.sample_id.to_numpy()
    names = ("states", "greedy_stages", "replacement_candidates", "singleton_profiles", "covariate_spectrum", "l1229_singleton_scores")
    results = {name: [] for name in names}
    input_receipts = []
    with threadpool_limits(limits=2):
        for seed in CONFIG["seeds"]:
            split = formal_partition(seed)
            if split.sample_id.tolist() != ids.tolist():
                raise RuntimeError("canonical split differs from feature order")
            l0, u0 = (split.loc[split.role == role, "canonical_index"].to_numpy() for role in ("l0", "u0"))
            for budget in BUDGETS:
                evidence = expected.loc[seed, budget]
                labeled, pool, bank, picked, scores, receipt = load_sealed(
                    args, official, batches, evidence, ids, l0, u0, seed, budget
                )
                for name, rows in zip(names, analyze(seed, budget, data, labeled, pool, u0, bank, picked, scores, evidence),
                                      strict=True):
                    results[name].extend(rows if isinstance(rows, list) else [rows])
                input_receipts.append({"seed": seed, "budget": budget, **receipt})
                print(f"Verified {seed} L{budget}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {name: pd.DataFrame(records) for name, records in results.items()}
    for name, df in tables.items():
        df.to_csv(args.output / f"{name}.csv", index=False)
    plot(tables, args.output)
    atomic_json(args.output / "receipt.json", {
        "artifact_sha256": {path.name: sha256_file(path) for path in args.output.iterdir() if path.suffix in (".csv", ".png")},
        "input_states": input_receipts, "main_model_fits": 0, "new_gradient_extractions": 0, "new_labels": 0,
        "test_label_access": 0, "gpu_seconds": 0, "paid_api_calls": 0, "numeric_threads": 2,
        "cpu_seconds": time.process_time() - cpu_started, "wall_seconds": time.perf_counter() - started,
        "script_sha256": sha256_file(Path(__file__)),
    })


if __name__ == "__main__":
    main()
