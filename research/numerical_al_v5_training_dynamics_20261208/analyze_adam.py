"""Summarize offline finite-Adam rankings against archived cold and warm refits."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import offline_adam as a

V5 = Path(__file__).resolve().parent
OUTPUT = V5 / "results/adam"
PAST = V5.parent / "scientific_active_learning_agent_20261207/track_a_numerical/pilot_results"
SEEDS = (157, 887, 2357, 6101, 12203)


def combined(path):
    return pd.concat([pd.read_csv(OUTPUT / f"seed_{s}" / path) for s in SEEDS], ignore_index=True)


def archive_warm():
    records = pd.read_csv(PAST / "pilot_development_predictions.csv.gz")
    records = records.loc[records.budget.eq(333)]
    estimates = pd.read_csv(OUTPUT / "seed_157/predictions.csv.gz")
    package = pd.read_csv(a.EVIDENCE / "linearization_dev_updates.csv.gz")
    package = package.loc[package.seed.eq(157) & package.study.eq("Numerical V4") & package.budget.eq(333)]
    scales = np.array(list(
        a.seq._json(OUTPUT / "seed_157/context/context.json")["contract"]["preprocessing"]["target_scales"][endpoint]
        for endpoint in ("V1", "V2")
    ))
    rows = []
    cols = ["V1_q50_ml", "V2_q50_ml"]
    for tag, dev in records.groupby("arm"):
        ids = dev.sample_id.tolist()
        truth = package.loc[package.arm.eq(tag)].set_index("sample_id").loc[ids, ["V1_truth_ml", "V2_truth_ml"]].to_numpy()
        base, warm, cold = (dev[[f"V1_{name}_ml", f"V2_{name}_ml"]].to_numpy() for name in ("baseline", "warm", "full"))
        for (method, bn, step), group in estimates.loc[estimates.arm.eq(tag)].groupby(["method", "bn", "steps"]):
            x = group.set_index("sample_id").loc[ids, cols].to_numpy()
            row = {"arm": tag, "method": method, "bn": bn, "steps": step}
            for label, target in (("warm", warm), ("cold", cold)):
                value = a.score(base, target, x, truth, scales)
                row.update({f"{label}_{k}": value[k] for k in ("update_error", "zero_error", "cold_gain")})
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUTPUT / "archived_warm_comparison.csv", index=False)


def plots(cases):
    fig, ax = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
    styles = {"normal": "#16665c", "frozen_statistics": "#953852"}
    base = cases.loc[cases.method.eq("zero"), "zero_error"].median()
    static = cases.loc[cases.method.eq("linear"), "update_error"].median()
    ax.axhline(base, ls="--", lw=1.4, color="#3e4652", label="Zero update")
    ax.axhline(static, ls=":", lw=1.8, color="#615a70", label="Static Jacobian")
    for mode, part in cases.loc[cases.method.eq("adam")].groupby("bn"):
        by_step = part.groupby("steps")["update_error"]
        series, low, high = by_step.median(), by_step.quantile(.25), by_step.quantile(.75)
        label = "Adam, frozen BN statistics" if mode == "frozen_statistics" else "Adam, normal BN"
        ax.plot(series.index, series, marker="o", color=styles[mode], label=label)
        ax.fill_between(series.index, low, high, color=styles[mode], alpha=.14)
    ax.set_yscale("log")
    ax.set(xticks=[1, 5, 20], xlabel="Adam steps", ylabel="Cold-update error (normalized RMS)",
           title="Finite-step update error on 20 historical B32s")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.18)
    fig.savefig(OUTPUT / "adam_update_error.png", dpi=160)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.2), layout="constrained", sharex=True)
    left = cases.loc[cases.method.eq("linear")]
    right = cases.loc[cases.method.eq("adam") & cases.bn.eq("normal") & cases.steps.eq(20)]
    for ax, values, title in zip(axs, (left, right), ("Static Jacobian", "20-step Adam, normal BN")):
        for index, (seed, rows) in enumerate(values.groupby("seed")):
            ax.scatter(rows.cold_gain, rows.estimated_gain, s=27, color=plt.get_cmap("tab10")(index), label=str(seed))
        ax.axhline(0, color="#747b82", lw=.7)
        ax.axvline(0, color="#747b82", lw=.7)
        ax.grid(alpha=.18)
        ax.set(title=title, xlabel="Archived cold-start gain (NRMSE)")
    axs[0].set_ylabel("Estimated gain (NRMSE)")
    axs[1].legend(title="Seed", frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "proxy_vs_real_gain.png", dpi=160)
    plt.close(fig)


def main():
    cases = combined("cases.csv")
    ranks = combined("ranks.csv")
    cases.to_csv(OUTPUT / "per_case.csv", index=False)
    ranks.to_csv(OUTPUT / "per_seed_menu_ranks.csv", index=False)
    cases["better_than_zero"] = cases.update_error < cases.zero_error
    by = ["method", "bn", "steps"]
    cases.groupby(by).agg(
        median_update_error=("update_error", "median"), median_zero_error=("zero_error", "median"),
        wins_vs_zero=("better_than_zero", "sum"), comparison_count=("better_than_zero", "size"),
        median_update_rms_ratio=("update_rms_ratio", "median"),
        median_V1_cosine=("V1_cosine", "median"), median_V2_cosine=("V2_cosine", "median"),
        median_V1_sign_agreement=("V1_sign_agreement", "median"), median_V2_sign_agreement=("V2_sign_agreement", "median"),
    ).to_csv(OUTPUT / "summary.csv")
    ranks.groupby(by)[["spearman", "kendall", "regret_nrmse"]].median().to_csv(OUTPUT / "rank_summary.csv")
    archive_warm()
    plots(cases)


if __name__ == "__main__":
    main()
