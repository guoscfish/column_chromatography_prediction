"""Compare actual L333 selections to label-free controls and audit existing local/global gains."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
from io import BytesIO
import json
import sys
import tarfile
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from physical_dev_bank import FROZEN, ROOT, SEEDS, STUDY, frozen_members, require
from physical_response import archived_l333, features
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import CONDITIONS, PHYSICAL_KEYS, strict_pairs
from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_posterior_factors

sys.path.insert(0, str(FROZEN))
from l333_common import new_evidence

L333_METHODS = ["gradient_ivr32", "purellm_old", "purellm_new", "fixed_chemical32", "random"]
REVISION = ROOT / "research/llm_numerical_revision_stagewise_20261206"


def read_scores():
    requested = {f"windows/gradient_ivr32-{seed}/round_00/acquisition_artifacts/singleton_scores.csv": seed
                 for seed in SEEDS}
    manifest = json.loads((FROZEN / "l333_frozen_inputs_manifest.json").read_text())["members"]
    tables = {}
    with tarfile.open(FROZEN / "l333_frozen_inputs.tar.gz") as archive:
        for member in archive:
            if member.name in requested:
                raw = archive.extractfile(member).read()
                require(sha256(raw).hexdigest() == manifest[member.name]["sha256"], member.name)
                tables[requested[member.name]] = pd.read_csv(BytesIO(raw))
    require(len(tables) == len(SEEDS), "singleton scores incomplete")
    return tables


def design_links(table, labeled, pool, post):
    labels, unobserved = set(labeled), set(pool)
    order = {row: j for j, row in enumerate(np.r_[labeled, pool])}
    links = []
    complete = table.iloc[np.r_[labeled, pool]].dropna(subset=list(PHYSICAL_KEYS))
    for axis, left, right in strict_pairs(complete):
        for a, b in product(left, right):
            if not ((a in labels and b in unobserved) or (b in labels and a in unobserved)):
                continue
            candidate, anchor = (a, b) if a in unobserved else (b, a)
            weights = post[order[candidate]] - post[order[anchor]]
            links.append({
                "candidate_id": table.at[candidate, "sample_id"], "anchor_id": table.at[anchor, "sample_id"],
                "axis": axis, "molecule": table.at[candidate, "canonical_smiles"],
                "mean_contrast_variance_std2": float(np.sum(weights ** 2) / 2),
            })
    links = pd.DataFrame(links)
    # Low proxy response support is relative to same-axis legal anchored contrasts within this seed.
    links["contrast_variance_percentile"] = links.groupby("axis").mean_contrast_variance_std2.transform(
        lambda value: value.rank(pct=True))
    links["low_variance_link"] = links.contrast_variance_percentile <= .25
    return links


def match_controls(score, positions):
    matches = []
    used = set(positions)
    rank_cols = ["ivr_pct", "q50_v1_pct", "q50_v2_pct", "point_variance_pct"]
    x = score[rank_cols].to_numpy()
    strict_group = score.strict_count_group.tolist()
    novelty = score.new_molecule.to_numpy()
    for pos in positions:
        eligible = np.array([i not in used and novelty[i] == novelty[pos] and strict_group[i] == strict_group[pos]
                             for i in range(len(score))])
        dist = np.abs(x - x[pos])
        eligible &= (dist[:, :3].max(axis=1) <= .10) & (dist[:, 3] <= .15)
        idx = np.flatnonzero(eligible)
        if len(idx) == 0:
            matches.append((pos, None, None))
            continue
        best = idx[np.argmin(np.sum(dist[idx] ** 2, axis=1))]
        used.add(best)
        matches.append((pos, best, float(np.max(dist[best]))))
    return matches


def read_batches(behavior, seed, candidates, fit, new_batch):
    source = behavior.loc[behavior.seed.eq(seed) & behavior.active_labels.eq(333)]
    batch = {"purellm_new": new_batch}
    for method in [item for item in L333_METHODS if item != "purellm_new"]:
        archived = "purellm_astra_a7_m2" if method == "purellm_old" else method
        record, = source.loc[source.method.eq(archived)].itertuples()
        ids = json.loads(record.ordered_ids)
        require(record.source_checkpoint_sha256 == fit["fit"]["checkpoint_sha256"]
                and stable_hash(ids) == record.ordered_ids_sha256, "B32 common state binding")
        batch[method] = ids
    for name, ids in batch.items():
        require(len(ids) == len(set(ids)) == 32 and set(ids).issubset(candidates), f"{name}: illegal B32")
    return batch


def case_audit(output):
    # Input is already-bound published per-seed strict dev contrast statistics.
    read = lambda p: pd.read_csv(REVISION / p)
    a_root = "results/a/five_seed_with_supplemental_2357"
    a_response = read(f"{a_root}/a_condition_response.csv")
    a_fit = read(f"{a_root}/a_per_round.csv")
    branches = a_fit.loc[a_fit.arm.isin(["pure", "switch"]), ["seed", "arm", "budget",
                               "combined_normalized_rmse", "checkpoint_sha256"]]
    rows = []
    for seed in SEEDS:
        for budget in (557, 589, 621, 653):
            for axis, endpoint in product(CONDITIONS, ["V1", "V2"]):
                a = a_response.loc[a_response.seed.eq(seed) & a_response.axis.eq(axis)
                                  & a_response.endpoint.eq(endpoint) & a_response.budget.eq(budget)]
                p, s = [a.loc[a.arm.eq(arm)].iloc[0] for arm in ("pure", "switch")]
                require(p.strict_level_pairs == s.strict_level_pairs, "one fixed dev pair support per split")
                fit = branches.loc[branches.seed.eq(seed) & branches.budget.eq(budget)].set_index("arm")
                rows.append({
                    "seed": seed, "stage": "Scientific PureLLM L525 origin", "budget": budget,
                    "axis": axis, "endpoint": endpoint, "strict_level_pairs": p.strict_level_pairs,
                    "comparison": "switch-minus-pure",
                    "difference_mae_delta_ml": s.difference_mae_ml - p.difference_mae_ml,
                    "nrmse_delta": (fit.at["switch", "combined_normalized_rmse"]
                                    - fit.at["pure", "combined_normalized_rmse"]),
                    "checkpoint_left": fit.at["switch", "checkpoint_sha256"],
                    "checkpoint_right": fit.at["pure", "checkpoint_sha256"],
                })
    single_response = read("results/b/paired_condition_response.csv")
    single_fit = read("results/b/per_seed.csv")
    for row in single_response.itertuples(index=False):
        first, last = row.contrast.split("-")
        fits = single_fit.loc[single_fit.seed.eq(row.seed)].set_index("arm")
        rows.append({
            "seed": row.seed, "stage": "Revision L333 origin", "budget": 365,
            "axis": row.axis, "endpoint": row.endpoint, "strict_level_pairs": row.strict_level_pairs,
            "comparison": row.contrast, "difference_mae_delta_ml": row.difference_mae_delta_ml,
            "nrmse_delta": fits.at[first, "combined_normalized_rmse"] - fits.at[last, "combined_normalized_rmse"],
        })
    table = pd.DataFrame(rows)
    table.to_csv(output / "physical_local_global_existing_fits.csv", index=False)
    return table


def feedback_audit(output):
    anchors = pd.read_csv(FROZEN / "longitudinal_feedback_anchors.csv")
    with_opportunity = anchors.loc[anchors.strict_opportunities.gt(0)].copy()
    with_opportunity["opportunity_bin"] = with_opportunity.strict_opportunities.clip(upper=3)
    with_opportunity["strict_followed"] = with_opportunity.strict_next_points.gt(0)
    (with_opportunity.groupby(["run", "seed", "opportunity_bin", "high_prior_residual"])
     .strict_followed.agg(["size", "sum", "mean"]).reset_index()
     .to_csv(output / "physical_feedback_rule_strata.csv", index=False))
    after = ROOT / "research/llm_numerical_overnight_20261205/results/task_d/formal_L429_20261206"
    proposals = pd.read_csv(after / "scientific_candidates.csv")
    by_seed = proposals.groupby(["arm", "seed", "round", "decision", "final_contains"]).size()
    by_seed.rename("candidate_rows").reset_index().to_csv(output / "physical_task_d_execution_counts.csv", index=False)
    evidence_rows = []
    for row in proposals.itertuples(index=False):
        for evidence in json.loads(row.evidence):
            evidence_rows.append({
                "arm": row.arm, "seed": row.seed, "round": row.round, "candidate_id": row.row_id,
                "reference_id": evidence["reference_id"], "reference_kind": evidence["reference_kind"],
                "requested_use": evidence["requested_use"], "supported": evidence["supported"],
                "same_molecule": evidence["same_molecule"], "same_model_inputs": evidence["same_model_inputs"],
                "changed_recorded_axes": "|".join(evidence["changed_recorded_axes"]),
                "changed_model_axes": "|".join(evidence["changed_model_axes"]),
                "final_contains": row.final_contains, "decision": row.decision,
            })
    pd.DataFrame(evidence_rows).to_csv(output / "physical_task_d_scientific_evidence.csv", index=False)


def figures(matches, local_global, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.4), sharey=True, layout="constrained")
    colors = ["#205c69", "#aa4633"]
    selected = {"purellm_old": "Historical A7/M2", "purellm_new": "December A7 rerun"}
    for panel, (method, label) in enumerate(selected.items()):
        ax = axes[panel]
        point = matches.loc[matches.method.eq(method) & matches.matched]
        for i, (name, field) in enumerate((("Selected", "selected_low_variance_link"),
                                            ("Matched", "control_low_variance_link"))):
            per_seed = point.groupby("seed")[field].mean() * 100
            ax.scatter(np.arange(len(per_seed)) + (-.08 if i == 0 else .08), per_seed,
                       marker=("o", "s")[i], label=name, c=colors[i], s=34, zorder=4, alpha=.8)
        ax.set_xticks(np.arange(len(SEEDS)), SEEDS, rotation=35)
        ax.set_ylim(-5, 105)
        ax.set_title(label)
        ax.set_xlabel("Seed")
    axes[0].set_ylabel("Rows with a low-variance anchor (%)")
    axes[0].legend(frameon=False)
    fig.savefig(output / "physical_low_variance_anchor_selection.png", dpi=250)
    plt.close(fig)


    views = [
        local_global.query('comparison == "F-E" and budget == 365'),
        local_global.query('comparison == "switch-minus-pure" and budget == 653'),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.1), layout="constrained", sharex="col")
    for col, (points, title) in enumerate(zip(views, ["Revision · F − E at L365", "Scientific branch · switch − pure at L653"], strict=True)):
        for row, (axis, ylabel) in enumerate((("EA_fraction", "EA contrast MAE delta (mL)"),
                                             ("V/ul", "Sample contrast MAE delta (mL)"))):
            ax = axes[row, col]
            ax.axvline(0, color=".55", linewidth=.8)
            ax.axhline(0, color=".55", linewidth=.8)
            for endpoint, marker, color in (("V1", "o", "#205c69"), ("V2", "s", "#aa4633")):
                v = points.loc[points.axis.eq(axis) & points.endpoint.eq(endpoint)]
                ax.scatter(v.nrmse_delta, v.difference_mae_delta_ml, marker=marker, color=color, label=endpoint)
            ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(title, fontsize=10)
            else:
                ax.set_xlabel("Combined NRMSE delta")
    axes[0, 0].legend(frameon=False, loc="best")
    fig.savefig(output / "physical_local_vs_global_existing_fits.png", dpi=250)
    plt.close(fig)


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = STUDY / "results"
    table = features()
    members = frozen_members()
    scores = read_scores()
    behavior_path = (ROOT / "studies/active_learning/numerical_al_v4_method_improvement_20261202"
                     / "behavior/accepted_batch_ids.csv")
    receipt = json.loads(behavior_path.with_name("receipt.json").read_text())
    require(sha256_file(behavior_path) == receipt["artifacts_sha256"][behavior_path.name],
            "historical B32 ledger digest")
    behavior = pd.read_csv(behavior_path)
    rows, match_rows, link_rows = [], [], []
    for seed in SEEDS:
        bank, (labeled, pool), fit, _ = archived_l333(seed, members)
        l_ids, u_ids = [table.sample_id.iloc[positions].tolist() for positions in (labeled, pool)]
        require(stable_hash(l_ids) == fit["labeled_ids_hash"] and stable_hash(u_ids) == fit["pool_ids_hash"],
                "ordered L/U mismatch")
        new_batch, predict, _ = new_evidence(seed, fit["fit"]["checkpoint_sha256"], l_ids, u_ids)
        batch = read_batches(behavior, seed, u_ids, fit, new_batch)
        require(scores[seed].sample_id.tolist() == u_ids and predict.sample_id.tolist() == u_ids,
                "L333 covariate or prediction order")
        factors = gradient_posterior_factors(bank, bank[:len(labeled)], prior_precision=1.,
                                              observation_noise=np.eye(2))
        links = design_links(table, labeled, pool, factors)
        link_rows.append(links.assign(seed=seed))
        score = predict.set_index("sample_id").reindex(u_ids)
        score["ivr_pct"] = rankdata(scores[seed].singleton_score) / len(pool)
        score["q50_v1_pct"] = rankdata(score.V1_q50) / len(pool)
        score["q50_v2_pct"] = rankdata(score.V2_q50) / len(pool)
        score["point_variance_pct"] = rankdata(np.sum(factors[len(labeled):] ** 2, axis=(1, 2))) / len(pool)
        score["new_molecule"] = ~table.iloc[pool].canonical_smiles.isin(table.iloc[labeled].canonical_smiles).to_numpy()
        group = (links.groupby(["candidate_id", "axis"]).size().unstack(fill_value=0)
                 .reindex(index=u_ids, columns=CONDITIONS, fill_value=0).astype(int).clip(upper=2))
        score["strict_count_group"] = list(group.itertuples(index=False, name=None))
        score["anchored"] = score.index.isin(links.candidate_id)
        score["low_variance_link"] = score.index.isin(links.loc[links.low_variance_link, "candidate_id"])
        score["min_anchored_variance_pct"] = links.groupby("candidate_id").contrast_variance_percentile.min()
        for method, ids in batch.items():
            rows.append(score.loc[ids].reset_index().assign(seed=seed, method=method))
            if not method.startswith("purellm"):
                continue
            matches = match_controls(score, score.index.get_indexer(ids))
            for selected, control, gap in matches:
                s = score.iloc[selected]
                c = score.iloc[control] if control is not None else None
                match_rows.append({
                    "seed": seed, "method": method, "selected_id": s.name,
                    "control_id": None if c is None else c.name, "matched": c is not None,
                    "max_feature_percentile_gap": gap, "anchored": bool(s.anchored),
                    "selected_low_variance_link": bool(s.low_variance_link),
                    "control_low_variance_link": None if c is None else bool(c.low_variance_link),
                    "selected_min_anchored_variance_pct": s.min_anchored_variance_pct,
                    "control_min_anchored_variance_pct": None if c is None else c.min_anchored_variance_pct,
                    "same_candidate_range": True,
                })
    choices = pd.concat(rows, ignore_index=True)
    matches = pd.DataFrame(match_rows)
    choices.to_csv(output / "physical_selection_support_l333.csv", index=False)
    matches.to_csv(output / "physical_selection_matched_covariates_l333.csv", index=False)
    pd.concat(link_rows, ignore_index=True).to_csv(output / "physical_L333_anchored_contrast_support.csv", index=False)
    agg = choices.groupby(["seed", "method"]).agg(
        batch_rows=("sample_id", "size"), anchored=("anchored", "sum"),
        low_variance_link=("low_variance_link", "sum"), new_molecules=("new_molecule", "sum")
    ).reset_index()
    agg.to_csv(output / "physical_selection_support_seed_summary.csv", index=False)
    local_global = case_audit(output)
    feedback_audit(output)
    figures(matches, local_global, STUDY / "figures")
    (output / "physical_scientific_choice_receipt.json").write_text(json.dumps({
        "selected_frozen_batches": len(agg), "selected_rows": len(choices), "match_attempts": len(matches),
        "matched_rows": int(matches.matched.sum()), "raw_accepted_batch_ledger_sha256": sha256_file(behavior_path),
        "test_truth_access_count": 0, "new_fits": 0, "new_api_calls": 0,
        "replay_wall_seconds": time.perf_counter() - start,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
