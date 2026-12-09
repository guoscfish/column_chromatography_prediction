"""Plot the executed Task C matched substitution and a documented Task D reversal."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]


def plot():
    retrains = pd.read_csv(HERE / "results/common_state_retrains.csv")
    response = pd.read_csv(HERE / "results/common_state_conditions.csv")
    c = retrains.loc[retrains.study.eq("Task C")].pivot(index="seed", columns="arm", values="nrmse_after")
    ea = response.loc[response.study.eq("Task C") & response.axis.eq("EA_fraction")]
    ea = ea.pivot(index=["seed", "endpoint"], columns="arm", values="difference_mae_after_ml")
    case = retrains.loc[retrains.study.eq("Task D") & retrains.seed.eq(6101)].set_index("arm").loc[["A", "C", "B"]]
    names = ["IVR", "Numerical-first", "Scientific PureLLM"]
    palette = ["#205c70", "#6c7a84", "#b04c37"]
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "figure.dpi": 160})
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.3), layout="constrained")
    for ax in axes.flat:
        ax.grid(axis="x", alpha=.17)
        ax.set_axisbelow(True)
    ax = axes[0, 0]
    for j, arm in enumerate(["B", "C"]):
        ax.scatter(c[arm] - c["A"], np.arange(len(c)) + (j - .5) * .22,
                   color=(palette[2], palette[1])[j], s=24,
                   label=("LLM substitution", "Matched rule")[j])
    ax.axvline(0, color=".65", linewidth=1)
    ax.set_yticks(range(len(c)), c.index)
    ax.set_xlabel("Row NRMSE difference vs original IVR")
    ax.set_title("a  Task C · Existing matched refits", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 1]
    for endpoint, marker, series_color in [("V1", "o", palette[0]), ("V2", "s", palette[2])]:
        m = ea.xs(endpoint, level="endpoint")
        ax.scatter(m["B"] - m["A"], m["C"] - m["A"], label=endpoint, marker=marker,
                   color=series_color, s=30)
    ax.axvline(0, color=".65", linewidth=1)
    ax.axhline(0, color=".65", linewidth=1)
    ax.set_xlabel("LLM substitution, MAE difference (mL)")
    ax.set_ylabel("Matched rule, MAE difference (mL)")
    ax.set_title("b  Task C · Strict EA contrast", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 0]
    ax.barh(names, case.full_current_u_gain, color=palette, height=.55)
    ax.invert_yaxis()
    ax.set_xlabel("Full B32 Current-U proxy gain")
    ax.set_title("c  Task D · Seed 6101", loc="left")
    ax = axes[1, 1]
    ax.barh(names, case.nrmse_gain, color=palette, height=.55)
    ax.invert_yaxis()
    ax.axvline(0, color=".65", linewidth=1)
    ax.set_xlabel("Actual NRMSE reduction after refit")
    ax.set_title("d  Task D · Same frozen start", loc="left")
    for ext in ("png", "pdf"):
        fig.savefig(HERE / "figures" / f"actual_refit_cases.{ext}", bbox_inches="tight")


if __name__ == "__main__":
    plot()
