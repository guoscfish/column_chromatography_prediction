"""Render the evidence and the unresolved control for each competing hypothesis."""
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]

ROW = [
    ("H1  Linearization", "20/20 L333 batches: linear update\nfarther from refit than zero update",
     "Separate warm start, full refit\nand same-data drift"),
    ("H2  Posterior", "R0 marginal overcoverage; R1–R3\nconditional joint NLL deteriorates",
     "Independent calibration and\nrefit comparison with fixed batches"),
    ("H3  Physical response", "Encoded sample amount has\nstrongly compressed contrasts",
     "Matched batches with observed\ncontrast support and full refits"),
    ("H4  Reference distribution", "Current-U shifts; fixed development X\nretains all five L333 proxy winners",
     "Same-state late comparison on\na frozen deployment target"),
    ("H5  History and coverage", "New-molecule opportunities deplete;\nswitch results vary by seed",
     "Scientific LLM and IVR branches\nfrom both frozen origins"),
]


def plot():
    plt.rcParams.update({"font.size": 10.5, "pdf.fonttype": 42, "figure.dpi": 160})
    fig, ax = plt.subplots(figsize=(9.5, 4.0), layout="constrained")
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    columns = (0.025, 0.32, 0.68)
    for x, name in zip(columns, ("Hypothesis", "Observed evidence", "Discriminating control"), strict=True):
        ax.text(x, .95, name, color="#204b5f", fontweight="bold", va="center")
    ax.axhline(.89, color="#204b5f", linewidth=1.3)
    for i, (label, evidence, control) in enumerate(ROW):
        y = .80 - i * .16
        if i % 2 == 0:
            ax.axhspan(y - .078, y + .078, color="#f0f5f7", zorder=0)
        for x, content, weight in zip(columns, (label, evidence, control), ("bold", "normal", "normal"), strict=True):
            ax.text(x, y, content, va="center", fontweight=weight, color="#1c2d37", linespacing=1.4)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / "figures" / f"competing_hypotheses_evidence.{ext}", bbox_inches="tight")


if __name__ == "__main__":
    plot()
