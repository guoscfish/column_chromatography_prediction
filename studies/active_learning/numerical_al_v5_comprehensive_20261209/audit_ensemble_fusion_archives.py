"""Read-only quantitative replay of V2 nested committees and V4 fusion grids."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..numerical_al_v3_long_horizon_20261129.fixed_chemical import read_chemical_metadata
from .representation_fusion import GRID, diagnostic_grid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V2 = HERE.parent / "numerical_al_v2_20261127"
V4 = HERE.parent / "numerical_al_v4_method_improvement_20261202"
ANCHORS = ROOT / "research/purellm_protocol_value_audit_20261205"
NESTED = V2 / "receipts/a100_ensemble/nested"
V4_FROZEN = V4 / "diagnostics"
SEEDS = (157, 887, 2357, 6101, 12203)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_committee_artifacts():
    receipt = json.loads((NESTED / "receipt.json").read_text())
    if receipt["test_truth_access_count"] or receipt["unrevealed_u_truth_access_count"]:
        raise ValueError("Nested archive crossed a prohibited truth boundary")
    names = ("members.csv", "covariance_summary.csv", "risk_and_cost.csv", "pool_scores.csv",
             "selected_rows.csv", "stability_summary.csv", "development_endpoints.csv")
    tables = {}
    for name in names:
        p = NESTED / name
        check = receipt["artifacts"][name]
        if check["sha256"] != digest(p):
            raise ValueError(f"Archive file hash disagreement: {p}")
        table = pd.read_csv(p)
        if len(table) != check["rows"]:
            raise ValueError(f"Archive rows changed: {p}")
        tables[name] = table
    return tables


def audit_committees(tables):
    expected = tables["selected_rows.csv"].query("method == 'qbc_top_b'")
    scores = tables["pool_scores.csv"]
    replay = []
    for (seed, k), pool in scores.groupby(["seed", "k"]):
        if not np.array_equal(np.sort(pool.pool_position), np.arange(2997)) or pool.sample_id.nunique() != 2997:
            raise ValueError("Ordered candidate scope changed in nested diagnostic")
        ranked = pool.sort_values(["qbc", "pool_position"], ascending=[False, True]).head(32)
        frozen = expected.query("seed == @seed and k == @k").sort_values("selection_rank")
        if ranked.sample_id.tolist() != frozen.sample_id.tolist():
            raise ValueError("Nested QBC replay differs from archived ordered B32")
        replay.append({"seed": seed, "k": k, "ordered_qbc_B32_exact": True})
    covariance = tables["covariance_summary.csv"]
    if not (covariance.numerical_rank == covariance.k - 1).all():
        raise ValueError("Expected rank K−1 from centered historical committee outputs")
    risks = tables["risk_and_cost.csv"].query("method == 'ivr_forward_greedy'")
    dev = tables["development_endpoints.csv"].query("model == 'fixed_member0_q50'")
    if set(dev.qualification) != {"EXPLORATORY_VALIDATION_REUSED"}:
        raise ValueError("Development archive role changed unexpectedly")
    stability = tables["stability_summary.csv"].query("mode == 'bootstrap_vs_full'")
    summary = []
    for k in (3, 5, 10):
        s = covariance.query("k == @k")
        r = risks.query("k == @k")
        d = dev.query("k == @k")
        t = stability.query("k == @k")
        row = {
            "committee_size": k, "seed_count": len(s),
            "effective_rank_seed_mean": s.effective_rank.mean(),
            "numeric_rank": int(s.numerical_rank.iloc[0]),
            "minimum_member_gram_eigenvalue": s.min_member_gram_eigenvalue.min(),
            "bootstrap_qbc_spearman_seed_mean": t.spearman_q50.mean(),
            "ivr_risk_drop_seed_mean": r.risk_reduction_fraction.mean(),
            "max_IVR_direct_covariance_difference": r.direct_covariance_max_error.max(),
            "auxiliary_fit_seconds_per_state_seed_mean": r.charged_prefix_training_seconds.mean(),
        }
        for endpoint, group in d.groupby("endpoint"):
            row[f"{endpoint}_coverage80"] = group.coverage80_unit_noise.mean()
            row[f"{endpoint}_spread_abs_error_spearman"] = group.spearman_latent_variance_abs_error.mean()
            row[f"{endpoint}_member0_unit_noise_nll"] = group.nll_unit_noise.mean()
        summary.append(row)
    return pd.DataFrame(summary), pd.DataFrame(replay)


def parse_batch(raw):
    data = json.loads(raw)
    if len(data) != 32 or len(set(data)) != 32:
        raise ValueError("Archived B32 must contain 32 distinct IDs")
    return set(data)


def fusion_batches(pool_scores, members):
    batch = pd.read_csv(V4_FROZEN / "frozen_batches.csv")
    axis_counts = pd.read_csv(V4_FROZEN / "frozen_pairs.csv")
    keys = ["source_method", "seed", "budget", "selector"]
    if batch.duplicated(keys).any():
        raise ValueError("Duplicate archived fusion action on one state")
    selected_rows = []
    for (source, seed, budget), state in batch.groupby(keys[:-1]):
        receipt = json.loads((V4 / f"receipts/frozen/seed_{seed}.json").read_text())
        hashes = [r["checkpoint_sha256"] for r in receipt["states"]
                  if r["source_method"] == source and r["budget"] == budget and r["baseline_exact"]]
        if len(hashes) != 1 or not state.selector.is_unique:
            raise ValueError("Archived geometry did not bind to one historically replayed checkpoint")
        native = {"coreset": state.query("selector == 'core_set'").iloc[0],
                  "facility": state.query("selector == 'facility_fixed'").iloc[0]}
        pool_qbc = None
        if budget == 333:
            member0 = members.query("seed == @seed and member == 0").checkpoint_sha256.item()
            if hashes[0] != member0:
                raise ValueError("Nested exploratory QBC cannot be aligned to the common L333")
            pool_qbc = pool_scores.query("seed == @seed and k == 3").set_index("sample_id").qbc
        for objective in native:
            base = native[objective]
            for alpha in GRID:
                method = base.selector if alpha == 1 else f"{objective}_alpha_{alpha:g}"
                selected = state.loc[state.selector.eq(method)].iloc[0]
                overlap = len(parse_batch(base.selected_ids) & parse_batch(selected.selected_ids))
                row = {
                    "source_method": source, "seed": seed, "budget": budget, "objective": objective,
                    "alpha_latent": alpha, "archived_selector": method, "source_checkpoint_sha256": hashes[0],
                    "batch_overlap_vs_alpha1": overlap,
                    "new_molecules": selected.new_molecules,
                    "distinct_molecules": selected.distinct_molecules,
                    "outlier_fraction_legacy_p95": selected.outlier_fraction_at_pool_p95,
                    "selection_seconds_archived": selected.selection_seconds,
                }
                for name in ("chemical", "latent"):
                    before = selected[f"{name}_current_u_before_mean"]
                    after = selected[f"{name}_current_u_after_mean"]
                    base_after = base[f"{name}_current_u_after_mean"]
                    row[f"{name}_mean_reduction_from_initial"] = (before - after) / before
                    row[f"{name}_mean_reduction_delta_vs_alpha1"] = (base_after - after) / before
                    row[f"{name}_max_distance_after"] = selected[f"{name}_current_u_after_max"]
                for axis in ("EA_fraction", "V/ul", "Volume of loading solvent/ul", "loading solvent"):
                    row[f"distinct_levels_{axis}"] = selected[f"selected_levels_{axis}"]
                if pool_qbc is not None:
                    q = pool_qbc.loc[json.loads(selected.selected_ids)]
                    row["common_L333_qbc_top_quartile_count"] = int(sum(q >= pool_qbc.quantile(.75)))
                    row["common_L333_qbc_mean_percentile"] = pool_qbc.rank(pct=True).loc[q.index].mean()
                measured_axes = axis_counts[
                    axis_counts.source_method.eq(source) & axis_counts.seed.eq(seed)
                    & axis_counts.budget.eq(budget) & axis_counts.selector.eq(method)
                ]
                for axis, pair in measured_axes.set_index("axis").iterrows():
                    row[f"strict_pair_count_{axis}"] = int(pair.batch_to_L_pairs + pair.batch_internal_pairs)
                selected_rows.append(row)
    result = pd.DataFrame(selected_rows)
    if result.groupby(["objective", "alpha_latent"]).size().ne(50).any() or len(result) != 500:
        raise ValueError("Expected 500 option-state rows across the 50 archived frozen states")
    return result


def replay_fusion_l333(seed):
    bundle = ANCHORS / "l333_frozen_inputs.tar.gz"
    manifest = json.loads((ANCHORS / "l333_frozen_inputs_manifest.json").read_text())["members"]
    prefix = f"rounds/fixed_chemical32-{seed}/round_00"
    with tarfile.open(bundle) as archive:
        arrays = []
        for name in ("latent.npy", "labeled_indices.npy", "unlabeled_indices.npy", "fit_receipt.json"):
            key = f"{prefix}/{name}"
            raw = archive.extractfile(key).read()
            if hashlib.sha256(raw).hexdigest() != manifest[key]["sha256"]:
                raise ValueError(f"L333 replay source hash changed for {name}")
            arrays.append(json.loads(raw) if name.endswith(".json") else np.load(io.BytesIO(raw), allow_pickle=False))
    latent, labeled, pool, anchor = arrays
    frame = read_chemical_metadata(ROOT / "experiments/e0_4g_baseline/canonical_4g.csv")
    frozen = json.loads((V4 / f"receipts/frozen/seed_{seed}.json").read_text())
    original = {b["selector"]: b["selected_ids"] for b in frozen["batches"]
                if b["budget"] == 333 and b["source_method"] == "core_set32"}
    source = next(r for r in frozen["states"] if r["budget"] == 333 and r["source_method"] == "core_set32")
    if anchor["fit"]["checkpoint_sha256"] != source["checkpoint_sha256"]:
        raise ValueError("L333 latent is not from the admitted shared frozen state")
    diagnostic = diagnostic_grid(frame, latent, labeled, pool)
    rows = []
    for (objective, alpha), result in diagnostic.items():
        name = ({"coreset": "core_set", "facility": "facility_fixed"}[objective]
                if alpha == 1 else f"{objective}_alpha_{alpha:g}")
        chosen = frame.iloc[pool[result.selected_pool_positions]].sample_id.tolist()
        if chosen != json.loads(original[name]):
            raise ValueError(f"Fresh exact CPU diagnostic differs from archived B32 for {name}")
        rows.append({"seed": seed, "budget": 333, "objective": objective, "alpha_latent": alpha,
                     "exact_ordered_B32_replay": True})
    return pd.DataFrame(rows)


def plot(committees, fusion, target):
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    k = committees.committee_size
    ax[0].plot(k, committees.effective_rank_seed_mean, color="#3a77a2", marker="o")
    ax[0].set(xlabel="Committee members", ylabel="Mean effective rank", xticks=[3, 5, 10])
    coverage = ax[0].twinx()
    coverage.plot(k, committees.V1_coverage80, color="#c15f3c", marker="s", label="V1 coverage")
    coverage.plot(k, committees.V2_coverage80, color="#7a6086", marker="^", label="V2 coverage")
    coverage.axhline(.80, color="#666666", lw=.7, linestyle=":")
    coverage.set(ylabel="Development interval coverage", ylim=(.76, 1.0))
    coverage.legend(frameon=False, fontsize=8, loc="upper left")
    ax[0].set_title("Archived nested committees")
    for objective, group in fusion.groupby("objective"):
        stats = group.groupby("alpha_latent", as_index=False)[
            ["chemical_mean_reduction_delta_vs_alpha1", "latent_mean_reduction_delta_vs_alpha1"]
        ].median()
        ax[1].scatter(100 * stats.chemical_mean_reduction_delta_vs_alpha1,
                      100 * stats.latent_mean_reduction_delta_vs_alpha1, s=28, label=objective)
        for row in stats.itertuples():
            if row.alpha_latent in (.0, .5, .75):
                ax[1].annotate(f"{row.alpha_latent:g}", (100 * row.chemical_mean_reduction_delta_vs_alpha1,
                                                        100 * row.latent_mean_reduction_delta_vs_alpha1),
                               xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax[1].set(xlabel="Chemical coverage reduction vs native latent (pp)",
              ylabel="Latent coverage reduction vs native latent (pp)")
    ax[1].set_title("Archived representation trade-off")
    ax[1].legend(frameon=False, fontsize=8)
    for axis in ax:
        axis.grid(alpha=.15)
    fig.savefig(target, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-seed", type=int, choices=SEEDS, nargs="+")
    args = parser.parse_args()
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    tables = load_committee_artifacts()
    committees, qbc_replay = audit_committees(tables)
    fusion = fusion_batches(tables["pool_scores.csv"], tables["members.csv"])
    tables_out = {"ensemble_scale.csv": committees, "nested_qbc_replay.csv": qbc_replay, "fusion_grid.csv": fusion}
    if args.replay_seed is not None:
        tables_out["fusion_l333_replay.csv"] = pd.concat([replay_fusion_l333(seed) for seed in args.replay_seed])
    for name, table in tables_out.items():
        table.to_csv(args.output / name, index=False)
    figure = "committee_fusion_archive.png"
    plot(committees, fusion, args.output / figure)
    receipt = {
        "wall_seconds": perf_counter() - started, "labels_read": 0, "new_qgeognn_fits": 0,
        "V2_input_receipt_sha256": digest(NESTED / "receipt.json"),
        "V4_frozen_inputs_sha256": {name: digest(V4_FROZEN / name) for name in ("frozen_batches.csv", "frozen_pairs.csv")},
        "output_sha256": {name: digest(args.output / name) for name in (*tables_out, figure)},
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(committees.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
