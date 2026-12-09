"""Report the two matched cold-start CPU layerwise cases."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .offline_adam import EVIDENCE, seq, sha256_file

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/layerwise_cpu_refits"


def main():
    results = pd.read_csv(ROOT / "matches.csv")
    if len(results) != 4 or set(results.source_budget) != {333, 525}:
        raise ValueError("Four completed CPU refits are required for the paired diagnostic")
    pairs = pd.read_csv(EVIDENCE / "linearization_strict_pairs.csv.gz")
    pairs = pairs.loc[pairs.seed.eq(157) & pairs.study.eq("Numerical V4") & pairs.arm.eq("current_ivr")]
    partition = seq._partition(157)
    ids = partition.loc[partition.role.eq("validation"), "sample_id"].tolist()
    stats = []
    for row in results.itertuples():
        path = ROOT / f"L{row.source_budget}" / row.method / "validation_predictions.npy"
        if sha256_file(path) != row.prediction_sha256:
            raise ValueError("Prediction integrity differs from result receipt")
        frame = pd.DataFrame(np.load(path, allow_pickle=False)[:, (1, 4)], columns=["V1", "V2"], index=ids)
        for pair in pairs.itertuples():
            outcome = frame.loc[pair.right_ids.split("|"), pair.endpoint].mean() - frame.loc[
                pair.left_ids.split("|"), pair.endpoint].mean()
            stats.append({"budget": row.source_budget, "method": row.method, "axis": pair.axis, "endpoint": pair.endpoint,
                          "left_ids": pair.left_ids, "right_ids": pair.right_ids,
                          "observed_contrast": pair.observed_contrast_ml, "estimated_contrast": outcome,
                          "squared_error": (outcome - pair.observed_contrast_ml)**2})
    values = pd.DataFrame(stats)
    values.to_csv(ROOT / "condition_contrasts.csv", index=False)
    summary = values.groupby(["budget", "method", "axis", "endpoint"]).squared_error.agg(["size", "mean"])
    summary.assign(contrast_rmse_ml=np.sqrt(summary["mean"])).to_csv(ROOT / "condition_contrast_summary.csv")
    paired = results.pivot(index="source_budget", columns="method",
                           values=["combined_normalized_rmse", "training_wall_seconds"])
    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.8), layout="constrained")
    colors = ["#216E69", "#967037"]
    for ax, metric, title in zip(axs, ("combined_normalized_rmse", "training_wall_seconds"),
                                 ("Development NRMSE", "Full CPU training time (s)")):
        vals = paired[metric]
        for i, method in enumerate(("all", "head")):
            ax.bar(np.arange(len(vals)) + (i - .5) * .33, vals[method], width=.33,
                   label=("All gradients" if method == "all" else "Head gradients"), color=colors[i])
        ax.set(title=title, xticks=np.arange(len(vals)), xticklabels=["L333 → L365", "L525 → L557"])
        ax.grid(axis="y", alpha=.17)
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Seed 157 · Layerwise acquisition, matched CPU cold starts")
    fig.savefig(ROOT / "matched_layerwise_refit.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
