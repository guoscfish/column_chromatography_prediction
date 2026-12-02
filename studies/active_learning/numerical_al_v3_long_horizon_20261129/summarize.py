"""Summarize continuous V3 development trajectories and seal the L813 review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127.states import STUDY as V2_STUDY


STUDY = Path(__file__).resolve().parent
CONFIG_PATH = STUDY / "FROZEN_CONFIG.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
REFERENCE = V2_STUDY / "receipts/a100_stage_a/full/windows"
SCORE = "combined_normalized_rmse"
PHASE_WINDOWS = [tuple(row) for row in CONFIG["validation"]["aulc_windows"]]
BATCH = CONFIG["batch_size"]
START = CONFIG["common_initial_labels"]


def read_json(path):
    return json.loads(path.read_text())


def matched_auc(points, start, stop):
    """Use the observed raw curve only when the entire requested interval is present."""
    wanted = list(range(start, stop + 1, BATCH))
    window = points[points.active_labels.between(start, stop)].sort_values("active_labels")
    if window.active_labels.tolist() != wanted:
        return None
    scores = window[SCORE].to_numpy(float)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite validation curve")
    return float(np.sum((scores[:-1] + scores[1:]) * (BATCH / 2)) / (stop - start))


def verify_files(directory, files):
    for name, expected in files.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or sha256_file(path) != expected:
            raise RuntimeError(f"sealed artifact differs: {path}")


def point(method, seed, fit_receipt, *, source, new_fit, directory=None):
    if fit_receipt["test_truth_access_count"] != 0:
        raise RuntimeError("source records original test truth access")
    fit = fit_receipt["fit"]
    validation = fit_receipt["validation"]
    if not np.isfinite(np.asarray([validation[SCORE]], dtype=float)).all():
        raise RuntimeError("non-finite point receipt")
    return {
        "method": method, "seed": seed, "active_labels": fit_receipt["active_labels"],
        **validation,
        "best_epoch": fit.get("best_epoch"),
        "epochs_run": fit.get("epochs_run"),
        "source": source,
        "new_main_fits": int(new_fit),
        "main_fit_seconds": fit.get("training_seconds") if new_fit else 0,
        "diagnostic_wall_seconds": fit_receipt.get("diagnostic_wall_seconds") or 0,
        "checkpoint_sha256": fit["checkpoint_sha256"],
        "fit_receipt_sha256": sha256_file(directory) if directory else None,
    }


def selection_point(method, seed, budget, selection, path):
    audit = selection.get("acquisition_contract", {}).get("audit", {})
    auxiliary = selection["auxiliary_fits"]
    return {
        "method": method, "seed": seed, "active_labels": budget,
        "new_auxiliary_fits": sum(not item.get("reused", False) for item in auxiliary),
        "reused_auxiliary_fits": sum(item.get("reused", False) for item in auxiliary),
        "auxiliary_fit_seconds": sum(item.get("training_seconds", 0) for item in auxiliary
                                     if not item.get("reused", False)),
        "acquisition_wall_seconds": selection.get("elapsed_seconds", 0),
        "proxy_initial_risk": audit.get("initial_risk"),
        "proxy_final_risk": audit.get("final_risk"),
        "gradient_absolute_cosine": audit.get("mean_pairwise_absolute_cosine"),
        "observed_development_gain": None,
        "selection_receipt_sha256": sha256_file(path),
        "outgoing_ids": json.dumps(selection["outgoing_ids"], ensure_ascii=False),
    }


def trajectory_points(run_root, method, seed, start_labels):
    points, batches = [], []
    route = run_root / "rounds" / f"{method}-{seed}"
    first_round = (start_labels - START) // BATCH
    base = REFERENCE / f"{method if first_round else 'random'}-{seed}"
    for index in range(first_round + 1):
        old = read_json(base / f"round_{index:02d}" / "round_receipt.json")
        points.append(point(method, seed, old, source="qualified_V2_reference", new_fit=False))
    terminal = CONFIG["phase_2"]["terminal_labels"]
    previous_selection = None
    for index in range(first_round, (terminal - START) // BATCH + 1):
        directory = route / f"round_{index:02d}"
        fit_path = directory / "fit_receipt.json"
        if not fit_path.is_file():
            if any(route.glob(f"round_[0-9][0-9]/fit_receipt.json")) and any(
                int(p.parent.name[-2:]) > index for p in route.glob("round_*/fit_receipt.json")
            ):
                raise RuntimeError(f"hole before a sealed fit: {directory}")
            break
        fit = read_json(fit_path)
        budget = START + BATCH * index
        if (fit["method"], fit["seed"], fit["round"], fit["active_labels"]) != (method, seed, index, budget):
            raise RuntimeError(f"fit identity mismatch: {directory}")
        verify_files(directory, fit["files"])
        current = point(method, seed, fit, source="V3", new_fit=index > first_round, directory=fit_path)
        if index == first_round:
            if (current["checkpoint_sha256"] != points[-1]["checkpoint_sha256"] or
                    not np.isclose(current[SCORE], points[-1][SCORE], rtol=0, atol=2e-7)):
                raise RuntimeError(f"V3 start changed the sealed reference: {directory}")
            points[-1] = current
        else:
            if previous_selection is None:
                raise RuntimeError(f"fresh fit has no sealed predecessor selection: {directory}")
            previous_selection["observed_development_gain"] = points[-1][SCORE] - current[SCORE]
            points.append(current)
        previous_selection = None
        path = directory / "selection_receipt.json"
        if path.is_file():
            selection = read_json(path)
            if (selection["method"], selection["seed"], selection["round"], selection["active_labels"],
                selection["fit_receipt_sha256"], selection["test_truth_access_count"]) != (
                method, seed, index, budget, sha256_file(fit_path), 0
            ):
                raise RuntimeError(f"selection identity mismatch: {directory}")
            verify_files(directory, selection["files"])
            chosen = selection["outgoing_ids"]
            if len(chosen) != BATCH or len(set(chosen)) != BATCH or budget == terminal:
                raise RuntimeError(f"invalid sealed B32: {directory}")
            previous_selection = selection_point(method, seed, budget, selection, path)
            batches.append(previous_selection)
    return points, batches


def comparisons(points, windows=PHASE_WINDOWS):
    curves, thresholds, paired = [], [], []
    for (method, seed), row in points.groupby(["method", "seed"], sort=False):
        for start, stop in windows:
            auc = matched_auc(row, start, stop)
            if auc is not None:
                final = float(row.loc[row.active_labels.eq(stop), SCORE].iloc[0])
                curves.append({"method": method, "seed": seed, "from_labels": start, "to_labels": stop,
                               "normalized_aulc": auc, "final_nrmse": final})
        for cutoff in CONFIG["validation"]["common_nrmse_thresholds"]:
            crossed = row.loc[row[SCORE].le(cutoff), "active_labels"]
            thresholds.append({"method": method, "seed": seed, "threshold_nrmse": cutoff,
                               "first_observed_labels": int(crossed.min()) if len(crossed) else None,
                               "last_observed_labels": int(row.active_labels.max())})
    by_key = {(x["method"], x["seed"], x["from_labels"], x["to_labels"]): x for x in curves}
    for row in curves:
        method, seed, start, stop = (row[k] for k in ("method", "seed", "from_labels", "to_labels"))
        hybrid = by_key.get(("hybrid", seed, start, stop))
        if hybrid and method != "hybrid":
            paired.append({**row, "delta_aulc_vs_hybrid": row["normalized_aulc"] - hybrid["normalized_aulc"],
                           "delta_final_nrmse_vs_hybrid": row["final_nrmse"] - hybrid["final_nrmse"]})
    return curves, thresholds, paired


def plots(points, paired, output):
    figure, ax = plt.subplots(figsize=(9, 5))
    for method, group in points.groupby("method", sort=False):
        summary = group.groupby("active_labels")[SCORE].agg(["mean", "std", "count"])
        common = summary[summary["count"].eq(len(CONFIG["seeds"]))]
        if len(common):
            ax.plot(common.index, common["mean"], marker=".", label=method)
            ax.fill_between(common.index, common["mean"] - common["std"],
                            common["mean"] + common["std"], alpha=0.10)
    ax.set(xlabel="Active training labels", ylabel="Development combined NRMSE")
    ax.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / "curves.png", dpi=170)
    plt.close(figure)
    if paired:
        table = pd.DataFrame(paired)
        windows = table[["from_labels", "to_labels"]].drop_duplicates()
        figure, axes = plt.subplots(len(windows), 1, squeeze=False, figsize=(9, 3 * len(windows)))
        for ax, window in zip(axes[:, 0], windows.itertuples(index=False), strict=True):
            current = table[table.from_labels.eq(window.from_labels) & table.to_labels.eq(window.to_labels)]
            for offset, (method, group) in enumerate(current.groupby("method", sort=False)):
                delta = group.delta_aulc_vs_hybrid
                ax.scatter(delta, np.full(len(delta), offset), s=24, alpha=0.7)
                ax.scatter(delta.mean(), offset, marker="D", color="black", s=24)
                ax.text(0.02, offset, method, transform=ax.get_yaxis_transform(), va="bottom")
            ax.axvline(0, color="grey", linewidth=0.8)
            ax.set(title=f"L{window.from_labels}–L{window.to_labels}", xlabel="Paired normalized AULC − Hybrid", yticks=[])
        figure.tight_layout()
        figure.savefig(output / "paired_differences.png", dpi=170)
        plt.close(figure)


def summarize(run_root, output):
    output.mkdir(parents=True, exist_ok=True)
    points, batches = [], []
    for method in CONFIG["methods"]:
        for seed in CONFIG["seeds"]:
            rows, picks = trajectory_points(run_root, method["id"], seed, method["start_labels"])
            points.extend(rows)
            batches.extend(picks)
    points = pd.DataFrame(points)
    curves, thresholds, paired = comparisons(points)
    for name, table in (("per_round.csv", points), ("batches.csv", batches), ("stage_aulc.csv", curves),
                        ("thresholds.csv", thresholds), ("paired_vs_hybrid.csv", paired)):
        pd.DataFrame(table).to_csv(output / name, index=False)
    plots(points, paired, output)
    checkpoint_rows = points[points.active_labels.eq(CONFIG["phase_1"]["terminal_labels"])]
    completion = run_root / "phase_1_completed.json"
    if completion.is_file():
        record = read_json(completion)
        hashes = {f"{row.method}-{row.seed}": row.fit_receipt_sha256 for row in checkpoint_rows.itertuples()}
        first = CONFIG["phase_1"]
        if (len(hashes) != len(CONFIG["methods"]) * len(CONFIG["seeds"])
                or not all(hashes.values()) or hashes != record["terminal_fit_receipts_sha256"]
                or record["main_fits"] != first["new_main_fit_limit"]
                or record["auxiliary_fits"] != first["new_auxiliary_fit_limit"]
                or record["test_truth_access_count"] != 0):
            raise RuntimeError("Phase 1 review cannot bind every terminal fit")
        atomic_json(output / "phase_1_review.json", {
            "decision": "CONTINUE_TO_L1005",
            "phase_1_completed_sha256": sha256_file(completion),
            "frozen_config_sha256": sha256_file(CONFIG_PATH),
            "test_truth_access_count": 0,
            "validation_rows": len(points),
        })
    return {"main_fits": int(points.new_main_fits.sum()),
            "auxiliary_fits": int(sum(row["new_auxiliary_fits"] for row in batches)),
            "L813_trajectories": len(checkpoint_rows), "curve_points": len(points)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run_root, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
