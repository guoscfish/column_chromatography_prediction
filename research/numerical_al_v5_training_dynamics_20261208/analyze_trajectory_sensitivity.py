"""Analyze the independent seed-157 L333 CPU trajectory mechanism experiment."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import strict_pairs
from studies.active_learning.numerical_al_v2_20261127.posterior import factor_diagnostics
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

from .layerwise_audit import cka, physical_table
from .selectors import trajectory_banks, trajectory_ivr

STAGE_NAMES = ("Epoch 10", "Epoch 30", "Epoch 80", "Best")
METHOD_NAMES = ("Historical A0", "Replay best 512", "Replay best 128", "Trajectory A1", "Trajectory A2")


def load(directory):
    path = directory / "extraction_receipt.json"
    audit = json.loads(path.read_text())
    if audit["labels_read"] or audit["heldout_labels_read"] or audit["new_fits"]:
        raise ValueError("This analysis only accepts independent label-free banks")
    ordered = directory / "ordered_rows.csv"
    if sha256_file(ordered) != audit["canonical_rows_sha256"]:
        raise ValueError("Canonical identity table integrity mismatch")
    rows = pd.read_csv(ordered, dtype={"sample_id": str})
    if (rows.canonical_index.duplicated().any() or rows.sample_id.duplicated().any()
        or rows.bank_row.tolist() != list(range(len(rows)))
        or rows.role.tolist() != ["L"] * audit["labeled"] + ["U"] * audit["candidates"]):
        raise ValueError("Canonical order mismatch")
    scales = np.asarray(audit["endpoint_scales"])[None, :, None]
    stores = []
    for item in audit["stage_rows"]:
        p = directory / item["bank_file"]
        if sha256_file(p) != item["bank_sha256"]:
            raise ValueError(f"Gradient bank bytes changed for {p}")
        bank = np.load(p, allow_pickle=False)
        if bank.shape != (len(rows), 2, item["width"]) or not np.isfinite(bank).all():
            raise ValueError(f"Bad bank shape or entries at {p}")
        stores.append(bank / scales)
    return audit, rows, stores


def physical_mechanisms(stage_banks, rows):
    records = []
    features = physical_table(rows.canonical_index.to_numpy())
    for axis, left, right in strict_pairs(features):
        entry = {"axis": axis, "left_ids": "|".join(rows.sample_id.iloc[left]),
                 "right_ids": "|".join(rows.sample_id.iloc[right])}
        differences = [bank[right].mean(axis=0) - bank[left].mean(axis=0) for bank in stage_banks]
        best = differences[-1]
        for name, delta in zip(STAGE_NAMES, differences, strict=True):
            delta_norm = np.linalg.norm(delta, axis=-1)
            best_norm = np.linalg.norm(best, axis=-1)
            cos = np.divide(np.sum(delta * best, axis=-1), delta_norm * best_norm,
                            out=np.full(2, np.nan), where=(delta_norm * best_norm) > 1e-12)
            for i, output in enumerate(("V1", "V2")):
                records.append({**entry, "stage": name, "endpoint": output,
                                "trace_matched_contrast_norm": delta_norm[i],
                                "cosine_to_best": cos[i]})
    return pd.DataFrame(records)


def plot(directory, names, alignment, method_overlap, stage_table, method_table):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2), layout="constrained")
    for ax, labels, values, vmin, vmax, fmt in (
        (axes[0, 0], names, alignment, 0, 1, ".2f"),
        (axes[0, 1], METHOD_NAMES, method_overlap, 0, 32, ".0f"),
    ):
        ax.imshow(values, cmap="YlGnBu", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
        ax.set_yticks(np.arange(len(labels)), labels)
        for i, j in itertools.product(range(len(labels)), repeat=2):
            ink = "white" if values[i, j] > .6 * vmax else "#153b42"
            ax.text(j, i, f"{values[i, j]:{fmt}}", ha="center", va="center", color=ink)
    axes[0, 0].set_title("Full-pool centered kernel alignment")
    axes[0, 1].set_title("Common B32 rows among selectors")
    trace = stage_table["mean_diagonal"].to_numpy()
    axes[1, 0].bar(np.arange(len(trace)), trace / trace[-1], color="#426978")
    axes[1, 0].set_xticks(np.arange(len(trace)), names, rotation=15, ha="right")
    axes[1, 0].set_ylabel("Unscaled mean diagonal / best")
    gain = method_table["common_best_512_fraction_of_greedy_iv_gain"].to_numpy()
    axes[1, 1].bar(np.arange(len(gain)), gain, color="#c7533a")
    axes[1, 1].axhline(1, color="#244446", lw=1, linestyle="--")
    axes[1, 1].set_xticks(np.arange(len(gain)), METHOD_NAMES, rotation=23, ha="right")
    axes[1, 1].set_ylabel("Risk reduction relative to replay A0")
    for ax in axes[1]:
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Seed 157, L333  •  CPU trajectory sensitivity on a single EIT replay", fontsize=13)
    fig.savefig(directory / "trajectory_sensitivity.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def analyze(directory):
    started = time.perf_counter()
    extraction, rows, banks = load(directory)
    count = extraction["labeled"]
    l = rows.canonical_index.iloc[:count].to_numpy()
    u = rows.canonical_index.iloc[count:].to_numpy()
    names = (*STAGE_NAMES[:3], f"Best ({extraction['stage_rows'][3]['epoch']})")
    normalized, traces = trajectory_banks(banks[:-1], l, u)
    scores = {}
    stage_selection = {}
    for name, bank in zip(STAGE_NAMES, normalized, strict=True):
        stage_selection[name] = select_gradient_ivr(bank, l, u)
        scores[name] = stage_selection[name]["initial_scores"]
    methods = {
        "Replay best 512": select_gradient_ivr(banks[-1], l, u),
        "Replay best 128": stage_selection["Best"],
        "Trajectory A1": trajectory_ivr("trajectory_kernel", banks[:-1], l, u),
        "Trajectory A2": trajectory_ivr("trajectory_marginal", banks[:-1], l, u),
    }
    a0 = methods["Replay best 512"]
    u_ids = rows.sample_id.iloc[count:].tolist()
    id_index = {id_: idx for idx, id_ in enumerate(u_ids)}
    published_positions = [id_index[id_] for id_ in extraction["historical_a0_ids"]]
    historical = select_gradient_ivr(banks[-1], l, u, selected_candidate_positions=published_positions)
    choices = {"Historical A0": historical, **methods}
    for name, choice in methods.items():
        scores[name] = choice["initial_scores"]
    score_frame = pd.DataFrame(scores)
    methods_table, ids_table = [], []
    common_entry = a0["audit"]["initial_risk"]
    common_gain = common_entry - a0["audit"]["final_risk"]
    for name, item in choices.items():
        common = select_gradient_ivr(banks[-1], l, u,
                                     selected_candidate_positions=item["selected_candidate_positions"])
        common_final = common["audit"]["final_risk"]
        methods_table.append({
            "method": name, "same_order_as_historical_a0": item["selected_candidate_positions"] == published_positions,
            "common_best_512_initial": common_entry, "common_best_512_final": common_final,
            "common_best_512_fraction_of_greedy_iv_gain": (common_entry - common_final) / common_gain,
            "cpu_selection_seconds": item["audit"]["elapsed_seconds"] if name != "Historical A0" else np.nan,
            "own_objective_initial": item["audit"]["initial_risk"], "own_objective_final": item["audit"]["final_risk"],
            "source_ordered_ids_sha256": stable_hash([u_ids[i] for i in item["selected_candidate_positions"]]),
        })
    for name, item in {**stage_selection, **choices}.items():
        for i, p in enumerate(item["selected_candidate_positions"], start=1):
            ids_table.append({"method": name, "selection_order": i, "pool_position": p,
                              "canonical_index": int(u[p]), "sample_id": u_ids[p]})

    overlap, alignment = {}, []
    for name, item in choices.items():
        selected = set(item["selected_candidate_positions"])
        overlap[name] = {other: len(selected & set(other_item["selected_candidate_positions"]))
                         for other, other_item in choices.items()}
    stage_table = []
    for stage, bank, raw_trace in zip(STAGE_NAMES, normalized, traces, strict=True):
        alignment.append([cka(bank, other) for other in normalized])
        stats = factor_diagnostics(bank)
        choice = stage_selection[stage]
        stage_table.append({
            "stage": stage, "mean_diagonal": raw_trace, "effective_rank": stats["effective_rank"],
            "cka_to_best": alignment[-1][-1],
            "singleton_spearman_to_best_128": float(spearmanr(scores[stage], scores["Best"]).statistic),
            "overlap_B32_to_best_128": len(set(choice["selected_candidate_positions"]) &
                                          set(stage_selection["Best"]["selected_candidate_positions"])),
        })
    method_table = pd.DataFrame(methods_table)
    stage_table = pd.DataFrame(stage_table)
    overlap_table = pd.DataFrame(overlap).reindex(index=METHOD_NAMES, columns=METHOD_NAMES)
    scores_path = directory / "singleton_scores.csv"
    score_frame.assign(canonical_index=u, sample_id=u_ids).to_csv(scores_path, index=False)
    score_frame.corr(method="spearman").to_csv(directory / "singleton_spearman.csv")
    overlap_table.to_csv(directory / "method_B32_overlaps.csv")
    pd.DataFrame(ids_table).to_csv(directory / "selected_B32.csv", index=False)
    stage_table.to_csv(directory / "kernel_stages.csv", index=False)
    method_table.to_csv(directory / "methods_common_objective.csv", index=False)
    pd.DataFrame(alignment, columns=names, index=names).to_csv(directory / "kernel_cka_matrix.csv")
    physical = physical_mechanisms(normalized, rows)
    physical.to_csv(directory / "condition_pairs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    (physical.groupby(["axis", "stage", "endpoint"], sort=False).agg(
        pairs=("trace_matched_contrast_norm", "size"),
        median_trace_matched_contrast_norm=("trace_matched_contrast_norm", "median"),
        usable_cosines=("cosine_to_best", "count"), median_cosine_to_best=("cosine_to_best", "median"),
    ).reset_index().to_csv(directory / "condition_summary.csv", index=False))
    (directory / "score_traces.json").write_text(json.dumps(
        {name: item["trace"] for name, item in {**stage_selection, **choices}.items()},
        indent=2, allow_nan=False,
    ) + "\n")
    plot(directory, names, np.asarray(alignment), overlap_table.to_numpy(), stage_table, method_table)
    report = {"source_extraction_sha256": sha256_file(directory / "extraction_receipt.json"),
              "cpu_wall_seconds": time.perf_counter() - started,
              "raw_evaluation_labels_read": 0, "new_fits": 0,
              "files_sha256": {p.name: sha256_file(p) for p in sorted(directory.iterdir())
                               if p.is_file() and p.name != "analysis_receipt.json"}}
    (directory / "analysis_receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(stage_table.to_string(index=False), flush=True)
    print(method_table.to_string(index=False), flush=True)
    print(overlap_table.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with threadpool_limits(2):
        analyze(args.directory)
