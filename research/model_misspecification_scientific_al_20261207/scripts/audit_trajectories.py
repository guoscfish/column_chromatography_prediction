"""Recompute development learning curves, conditional support, and existing branch contrasts."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "studies/active_learning"
V2 = STUDIES / "numerical_al_v2_20261127"
V3 = STUDIES / "numerical_al_v3_long_horizon_20261129/reports/sealed_L1485"
V4 = STUDIES / "numerical_al_v4_method_improvement_20261202"
SPLITS = STUDIES / "qgeognn_v2_row_sequential_b32/splits"
TASK_B = ROOT / "research/llm_numerical_overnight_20261205/results/task_b/L813"
SCIENTIFIC = ROOT / "research/llm_numerical_revision_stagewise_20261206/results/a/five_seed_with_supplemental_2357"
OLD = "1dbbdee0a732fad48156d957805c6b8a115bc575:reports/purellm_a7_final_20261130/"
CANONICAL = ROOT / "experiments/e0_4g_baseline/canonical_4g.csv"
SEEDS = (157, 887, 2357, 6101, 12203)
WINDOWS = [(333, 525), (525, 813), (813, 1005), (1005, 1485), (525, 1005), (333, 1005), (333, 1485)]
THRESHOLDS = [0.60, 0.55, 0.50, 0.45]
AXES = ["canonical_smiles", "PE/EA", "V/ul", "Volume of loading solvent/ul", "loading solvent", "Flow mL/min"]
LABELS = {
    "core_set32": "Core-set", "cw_lcmd": "CW-LCMD", "fixed_chemical32": "Fixed chemical",
    "gradient_ivr32": "Gradient-IVR", "hybrid": "Hybrid", "random": "Random",
    "historical_purellm": "Historical PureLLM",
}
DIGESTS = {}


def checked_read(path, **kwargs):
    raw = path.read_bytes()
    DIGESTS[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return pd.read_csv(io.BytesIO(raw), **kwargs)


def checked_old(name):
    raw = subprocess.check_output(["git", "show", OLD + name], cwd=ROOT)
    DIGESTS[OLD + name] = hashlib.sha256(raw).hexdigest()
    return raw


def save(table, name):
    table.to_csv(OUT / "results" / name, index=False, float_format="%.10g")


def curve_tables():
    numerical = checked_read(V3 / "per_round.csv").rename(columns={"active_labels": "budget"})
    old = pd.read_csv(io.BytesIO(checked_old("learning_curves.csv"))).rename(columns={
        "active_labels": "budget", "validation_nrmse_combined": "combined_normalized_rmse",
        "validation_rmse_v1": "V1_rmse", "validation_rmse_v2": "V2_rmse",
    }).assign(method="historical_purellm")
    fields = ["method", "seed", "budget", "combined_normalized_rmse", "V1_rmse", "V2_rmse", "checkpoint_sha256"]
    history = pd.concat([numerical[fields], old[fields]]).sort_values(["method", "seed", "budget"], ignore_index=True)
    assert len(history) == 7 * 5 * 37 and history[fields].notna().all().all()
    assert history[history.budget.eq(333)].groupby("seed").checkpoint_sha256.nunique().eq(1).all()
    assert history.groupby(["method", "seed"]).budget.apply(lambda x: list(x) == list(range(333, 1486, 32))).all()
    grouped = history.groupby(["method", "seed"], sort=False)
    rmse = history.combined_normalized_rmse
    history["gain_to_next_B32"] = rmse - grouped.combined_normalized_rmse.shift(-1)
    history["squared_gain_to_next_B32"] = rmse**2 - grouped.combined_normalized_rmse.shift(-1)**2
    for axis in ["V1_rmse", "V2_rmse"]:
        history[f"{axis}_gain_to_next_B32"] = history[axis] - grouped[axis].shift(-1)
    thresholds, stages = [], []
    for (method, seed), group in history.groupby(["method", "seed"]):
        for threshold in THRESHOLDS:
            hits = group.loc[group.combined_normalized_rmse <= threshold, "budget"]
            thresholds.append(dict(method=method, seed=seed, threshold_nrmse=threshold,
                                   first_observed_labels=hits.min(), right_censored=hits.empty))
        for lo, hi in WINDOWS:
            rows = group[group.budget.between(lo, hi)]
            errors = rows.combined_normalized_rmse.to_numpy()
            x = rows.budget.to_numpy()
            stages.append(dict(method=method, seed=seed, window_start=lo, window_end=hi,
                               rounds=len(rows)-1, start_nrmse=errors[0], end_nrmse=errors[-1],
                               normalized_aulc=np.trapezoid(errors, x)/(hi-lo),
                               average_B32_gain=(errors[0]-errors[-1])/(len(rows)-1),
                               average_B32_squared_gain=(errors[0]**2-errors[-1]**2)/(len(rows)-1)))
    stages = pd.DataFrame(stages)
    old_aulc = checked_read(V3 / "stage_aulc.csv").rename(columns={"from_labels": "window_start", "to_labels": "window_end"})
    stage_parity = stages.merge(old_aulc, on=["method", "seed", "window_start", "window_end"])
    assert len(stage_parity) == len(old_aulc)
    parity_delta = (stage_parity.normalized_aulc_x - stage_parity.normalized_aulc_y).abs().max()
    assert parity_delta < 1e-12
    thresholds = pd.DataFrame(thresholds)
    previous = checked_read(V3 / "thresholds.csv")
    threshold_parity = thresholds.merge(previous, on=["method", "seed", "threshold_nrmse"], validate="one_to_one")
    assert len(threshold_parity) == len(previous)
    assert threshold_parity.first_observed_labels_x.fillna(-1).eq(threshold_parity.first_observed_labels_y.fillna(-1)).all()
    save(history, "history_development_per_budget.csv")
    save(stages, "history_stage_by_seed.csv")
    summary = stages.groupby(["method", "window_start", "window_end"], as_index=False).mean(numeric_only=True).drop(columns="seed")
    save(summary, "history_stage_equal_seed.csv")
    save(thresholds, "history_threshold_crossings.csv")
    return history, stages, float(parity_delta)


def candidate_support(history):
    features = checked_read(CANONICAL, usecols=["sample_id", *AXES]).set_index("sample_id", verify_integrity=True)
    batches = {}
    v3 = checked_read(V3 / "batches.csv")
    for row in v3.itertuples():
        batches[(row.method, row.seed, row.active_labels)] = json.loads(row.outgoing_ids)
    for method in set(LABELS) - {"historical_purellm", "fixed_chemical32"}:
        for seed in SEEDS:
            for round_index in range(3):
                path = (
                    V2 / "receipts/a100_stage_a/full/windows" / f"{method}-{seed}"
                    / f"round_{round_index:02}" / "round_receipt.json"
                )
                raw = path.read_bytes()
                DIGESTS[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
                record = json.loads(raw)
                assert record["test_truth_access_count"] == 0
                assert record["seed"] == seed and record["method"] == method
                batches[(method, seed, record["active_labels"])] = record["outgoing_ids"]
    for seed in SEEDS:
        for line in checked_old(f"selections/seed_{seed}_accepted_rounds.jsonl").splitlines():
            row = json.loads(line)
            batches[("historical_purellm", seed, row["labels_before"])] = [
                choice["frozen_candidate_id"] for choice in row["ordered_choices"]
            ]
    partitions = {seed: checked_read(SPLITS / f"row_seed_{seed}.csv") for seed in SEEDS}
    support = []
    for (method, seed), trajectory in history.groupby(["method", "seed"]):
        partition = partitions[seed]
        labeled = set(partition.loc[partition.role.eq("l0"), "sample_id"])
        current = set(partition.loc[partition.role.eq("u0"), "sample_id"])
        initial = features.loc[sorted(current), AXES]
        baseline = {axis: initial[axis].value_counts(normalize=True) for axis in AXES}
        all_molecules = set(features.loc[sorted(labeled | current), "canonical_smiles"])
        for state in trajectory.itertuples():
            budget = state.budget
            assert len(labeled) == budget and len(current) == 3330-budget
            visible = features.loc[sorted(current), AXES]
            vv = {a: visible[a].value_counts(normalize=True) for a in AXES}
            known = set(features.loc[sorted(labeled), "canonical_smiles"])
            batch = batches.get((method, seed, budget), [])
            assert len(batch) == (32 if budget < 1485 else 0)
            assert len(set(batch)) == len(batch) and set(batch) <= current
            new_molecules = set(features.loc[batch, "canonical_smiles"]) - known
            row = dict(method=method, seed=seed, budget=budget, current_u_rows=len(current),
                       known_molecules=len(known), outer_molecules=len(all_molecules),
                       u_rows_on_unseen_molecules=int((~visible.canonical_smiles.isin(known)).sum()),
                       new_molecules_next_B32=len(new_molecules) if batch else np.nan,
                       scheduled_B32_ids=json.dumps(batch))
            for a in AXES:
                row[f"u0_to_current_tv:{a}"] = 0.5 * (vv[a].sub(baseline[a], fill_value=0)).abs().sum()
            support.append(row)
            labeled.update(batch)
            current.difference_update(batch)
    assert len(batches) == 7 * 5 * 36
    result = pd.DataFrame(support)
    save(result, "history_candidate_support.csv")
    group = result.groupby(["method", "budget"], as_index=False).mean(numeric_only=True).drop(columns="seed")
    save(group, "history_candidate_support_equal_seed.csv")
    return result


def diagnostics(history, support):
    pure = checked_read(V4 / "longitudinal/purellm_memory_feedback_repair.csv").rename(columns={
        "active_labels": "budget", "post_acquisition_fit_device": "fit_device",
        "quantile_span_pool_percentile": "span_mean_percentile",
        "previous_batch_V1_mae_ml": "previous_feedback_V1_mae_ml",
        "previous_batch_V2_mae_ml": "previous_feedback_V2_mae_ml",
    })
    assert len(pure) == 5 * 36 and not pure.duplicated(["seed", "budget"]).any()
    state = history.merge(support.drop(columns="scheduled_B32_ids"), on=["method", "seed", "budget"], validate="one_to_one")
    conditional_pair_columns = [c for c in pure if c.endswith("_batch_to_L_pairs")]
    pure_columns = ["seed", "budget", "externally_guided_content", "fit_device", "span_mean_percentile",
                    "choices_referencing_previous_observed_batch", "previous_feedback_V1_mae_ml",
                    "previous_feedback_V2_mae_ml", *conditional_pair_columns]
    state = state.merge(pure[pure_columns].assign(method="historical_purellm"), on=["method", "seed", "budget"], how="left")
    archive = checked_read(V3 / "batches.csv").rename(columns={"active_labels": "budget"})
    proxy = archive[["method", "seed", "budget", "proxy_initial_risk", "proxy_final_risk"]].copy()
    proxy["proxy_relative_reduction"] = 1 - proxy.proxy_final_risk / proxy.proxy_initial_risk
    state = state.merge(proxy, on=["method", "seed", "budget"], how="left")
    metrics = ["combined_normalized_rmse", "u_rows_on_unseen_molecules", "new_molecules_next_B32",
               "proxy_relative_reduction", "previous_feedback_V1_mae_ml", "previous_feedback_V2_mae_ml",
               "span_mean_percentile", "choices_referencing_previous_observed_batch", *conditional_pair_columns]
    associations = []
    for (method, seed), trajectory in state.groupby(["method", "seed"]):
        for lo, hi in WINDOWS[:4] + [WINDOWS[-1]]:
            states = trajectory[(trajectory.budget >= lo) & (trajectory.budget < hi)]
            for metric in metrics:
                rows = states[[metric, "gain_to_next_B32"]].dropna()
                if len(rows) < 4 or not rows.nunique().gt(1).all():
                    continue
                associations.append(dict(method=method, seed=seed, window_start=lo, window_end=hi,
                                         metric=metric, available_rounds=len(rows),
                                         spearman=spearmanr(rows[metric], rows.gain_to_next_B32).statistic))
    save(state.drop(columns=["checkpoint_sha256", "V1_rmse", "V2_rmse"]), "history_state_diagnostics.csv")
    save(pd.DataFrame(associations), "history_within_seed_associations.csv")
    return state, pd.DataFrame(associations)


def branch_curves():
    historical = checked_read(TASK_B / "per_round.csv")
    scientific = checked_read(SCIENTIFIC / "a_per_round.csv").rename(columns={"arm": "branch"})
    historical = historical.rename(columns={"method": "branch"})
    columns = ["seed", "branch", "budget", "checkpoint_sha256", "combined_normalized_rmse", "V1_rmse", "V2_rmse"]
    raw_curves = pd.concat([
        historical[columns].assign(cohort="historical"),
        scientific[columns].assign(cohort="scientific"),
    ], ignore_index=True)
    historical = historical[historical.branch.isin(["historical_replay", "handoff_random", "handoff_ivr"])]
    scientific = scientific[scientific.branch.isin(["pure", "switch"])]
    rows, nodes, condition_deltas = [], [], []
    for cohort, table, baseline, comparators, max_budget in [
        ("historical", historical, "historical_replay", ["handoff_ivr", "handoff_random"], 813),
        ("scientific", scientific, "pure", ["switch"], 653),
    ]:
        if cohort == "historical":
            conditional = checked_read(TASK_B / "condition_response.csv").rename(columns={"method": "branch"})
        else:
            conditional = checked_read(SCIENTIFIC / "a_condition_response.csv").rename(columns={"arm": "branch"})
        keys = ["seed", "budget", "axis", "endpoint"]
        condition_fields = [*keys, "strict_level_pairs", "difference_mae_ml"]
        for comparator in comparators:
            a = conditional[conditional.branch.eq(baseline) & conditional.budget.between(525, max_budget)][condition_fields]
            b = conditional[conditional.branch.eq(comparator) & conditional.budget.between(525, max_budget)][condition_fields]
            paired = a.merge(b, on=keys, validate="one_to_one", suffixes=("_baseline", "_comparator"))
            assert len(paired) == len(a)
            assert paired.strict_level_pairs_baseline.eq(paired.strict_level_pairs_comparator).all()
            condition_deltas.append(paired.assign(cohort=cohort, baseline=baseline, comparator=comparator,
                delta_difference_mae_ml=paired.difference_mae_ml_comparator-paired.difference_mae_ml_baseline))
        for seed in SEEDS:
            base = table[(table.seed.eq(seed)) & table.branch.eq(baseline)].set_index("budget").sort_index()
            for comparator in comparators:
                other = table[(table.seed.eq(seed)) & table.branch.eq(comparator)].set_index("budget").sort_index()
                common_columns = ["checkpoint_sha256", "combined_normalized_rmse", "V1_rmse", "V2_rmse"]
                assert base.loc[525, common_columns].equals(other.loc[525, common_columns])
                for budget in range(525, max_budget + 1, 32):
                    nodes.append(dict(cohort=cohort, seed=seed, baseline=baseline, comparator=comparator,
                                      budget=budget, baseline_nrmse=base.at[budget, "combined_normalized_rmse"],
                                      comparator_nrmse=other.at[budget, "combined_normalized_rmse"],
                                      delta=other.at[budget, "combined_normalized_rmse"] - base.at[budget, "combined_normalized_rmse"]))
                for end in sorted({557, 653, max_budget}):
                    x = np.arange(525, end + 1, 32)
                    b = base.loc[x, "combined_normalized_rmse"].to_numpy()
                    c = other.loc[x, "combined_normalized_rmse"].to_numpy()
                    rows.append(dict(cohort=cohort, seed=seed, comparator=comparator, end_budget=end,
                                     paired_start_sha256=base.at[525, "checkpoint_sha256"],
                                     baseline_terminal_nrmse=b[-1], comparator_terminal_nrmse=c[-1],
                                     terminal_delta_nrmse=c[-1] - b[-1],
                                     local_delta_aulc=np.trapezoid(c-b, x)/(end-525),
                                     V1_delta_rmse=other.at[end, "V1_rmse"]-base.at[end, "V1_rmse"],
                                     V2_delta_rmse=other.at[end, "V2_rmse"]-base.at[end, "V2_rmse"]))
    save(raw_curves, "reuse_stagewise_per_budget.csv")
    save(pd.DataFrame(rows), "reuse_stagewise_paired_windows.csv")
    save(pd.DataFrame(nodes), "reuse_stagewise_paired_nodes.csv")
    save(pd.concat(condition_deltas, ignore_index=True), "reuse_stagewise_condition_response.csv")
    return pd.DataFrame(nodes)


def plot(history, stages, support, branches):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "semibold", "axes.formatter.use_mathtext": True,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    colors = dict(zip(LABELS, ["#8C97A0", "#99774C", "#7B789D", "#16717A", "#B47B2D", "#A9ADB1", "#9B3860"]))
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.2), constrained_layout=True)
    x, y, z, w = axes.ravel()
    for method, rows in history.groupby("method"):
        y0 = rows.pivot(index="budget", columns="seed", values="combined_normalized_rmse")
        x.plot(y0.index, y0.mean(axis=1), color=colors[method], label=LABELS[method],
               lw=2 if method in {"historical_purellm", "gradient_ivr32"} else 1.1)
    x.set(title="A   Development learning curves", xlabel="Labels", ylabel="Combined NRMSE")
    x.legend(frameon=False, fontsize=7.3, ncol=2)
    stage_table = stages[stages.window_end.ne(1485) | stages.window_start.eq(1005)]
    stage_table = stage_table[stage_table.window_end.ne(1005) | stage_table.window_start.eq(813)]
    for idx, (lo, hi) in enumerate(WINDOWS[:4]):
        rows = stage_table[(stage_table.window_start.eq(lo)) & (stage_table.window_end.eq(hi))]
        p = rows.pivot(index="seed", columns="method", values="average_B32_gain")
        difference = p.historical_purellm - p.gradient_ivr32
        y.scatter(idx + np.linspace(-0.12, 0.12, 5), difference, color="#9B3860", s=16)
        y.plot([idx - .18, idx + .18], [difference.mean()]*2, color="#42283C", lw=2)
    y.axhline(0, color="0.5", linewidth=.8)
    y.set(title="B   Historical PureLLM minus IVR", ylabel="Difference in mean gain per B32",
          xticks=range(4), xticklabels=[f"{lo}–{hi}" for lo, hi in WINDOWS[:4]])
    for method in ("historical_purellm", "gradient_ivr32", "random"):
        rows = support[support.method.eq(method)].groupby("budget").u_rows_on_unseen_molecules.mean()
        z.plot(rows.index, rows, label=LABELS[method], color=colors[method], lw=1.8)
    z.set(title="C   Depletion of chemical exploration opportunities",
          xlabel="Labels", ylabel="Candidate rows on unseen molecules")
    z.legend(frameon=False, fontsize=8)
    for cohort, comparator, name, color in [
        ("historical", "handoff_ivr", "Historical origin", "#426D94"),
        ("scientific", "switch", "Scientific origin", "#9B3860"),
    ]:
        rows = branches[(branches.cohort.eq(cohort)) & branches.comparator.eq(comparator)]
        for seed, trajectory in rows.groupby("seed"):
            w.plot(trajectory.budget, trajectory.delta, color=color, lw=.7, alpha=.22)
        mean = rows.groupby("budget").delta.mean()
        w.plot(mean.index, mean, label=name, color=color, lw=2)
    w.axhline(0, color="0.5", linewidth=.8)
    w.set(title="D   Existing L525 branches", xlabel="Labels", ylabel="IVR switch minus continuation NRMSE")
    w.legend(frameon=False, fontsize=8)
    for axis in axes.ravel():
        axis.yaxis.grid(True, alpha=.16)
        axis.set_axisbelow(True)
    for suffix in ["png", "pdf"]:
        fig.savefig(OUT / "figures" / f"historical_stage_and_branch.{suffix}", dpi=275)
    plt.close(fig)


def main():
    started = time.perf_counter()
    history, stages, parity = curve_tables()
    support = candidate_support(history)
    diagnostics(history, support)
    branches = branch_curves()
    plot(history, stages, support, branches)
    receipt = dict(
        inputs_sha256=DIGESTS, cpu_wall_seconds=time.perf_counter()-started,
        archived_stage_aulc_max_abs_difference=parity, numerical_and_old_purellm_trajectories=35,
        historical_trajectory_points=len(history), candidate_batches=int(history.gain_to_next_B32.notna().sum()),
        branch_delta_points=len(branches), model_fits=0, paid_api_calls=0, test_label_reads=0,
        data_columns_loaded=["sample_id", *AXES], software={
            "python": sys.version.split()[0],
            "pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        },
    )
    (OUT / "results/trajectory_audit_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    main()
