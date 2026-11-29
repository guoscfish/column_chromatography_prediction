#!/usr/bin/env python3
"""Re-export the six reused figures from the compact packaged tables."""

import argparse
import csv
import os
from pathlib import Path
import sys
import tempfile


ASSETS = Path(__file__).resolve().parents[1]
DATA = ASSETS / "source_audit"
OLD_SCRIPTS = ASSETS.parent / "advisor_ppt_20261118" / "scripts"
BUNDLED_SCRIPTS = ASSETS / "legacy" / "scripts"
PAGES = ("P06", "P15", "P16", "P17", "P19", "P30")
MODEL_TABLES = {
    "f06_frozen_response_equal_seed.csv": "P17_frozen_equal_seed_plot_data",
    "f06_frozen_response_seed.csv": "P17_frozen_seed_plot_data",
    "f07_control_equal_seed.csv": "P19_equal_seed_plot_data",
    "f07_control_seed.csv": "P19_seed_plot_data",
    "f07_control_gates.csv": "P19_gate_plot_data",
}


def table(stem):
    return DATA / f"replay_{stem}.csv"


def model_records(name):
    with table(MODEL_TABLES[name]).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", choices=PAGES, nargs="+", default=PAGES)
    default_scripts = BUNDLED_SCRIPTS if BUNDLED_SCRIPTS.is_dir() else OLD_SCRIPTS
    parser.add_argument("--legacy-scripts", type=Path, default=default_scripts,
                        help="folder containing the 20261118 plotting modules")
    parser.add_argument("--output", type=Path, default=ASSETS / "plots" / "reexports")
    parser.add_argument("--editable-svg", action="store_true",
                        help="export live SVG text using the configured CJK font")
    parser.add_argument("--check", action="store_true", help="validate all selected table inputs and stop")
    args = parser.parse_args()

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "advisor_ppt_replot_mpl"))
    if not args.legacy_scripts.is_dir():
        parser.error(f"plotting modules not found at {args.legacy_scripts}")
    if not args.check:
        args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.legacy_scripts.resolve()))
    import plot_performance as performance
    import plot_selection_behavior as selection
    import plot_model_figures as condition
    import audit_backup as quantile
    import matplotlib
    import pandas as pd

    performance.PLOTS = args.output
    condition.PLOTS = args.output
    condition.read = model_records

    def configure(settings):
        settings()
        if args.editable_svg:
            matplotlib.rcParams["svg.fonttype"] = "none"

    for page in args.pages:
        if page == "P06":
            scores = pd.read_csv(DATA / "numeric_learning_seed_metrics.csv")
            scores = scores.loc[scores.window == "long_five_seed"]
            assert len(scores) == 20
            if not args.check:
                configure(performance.configure)
                performance.paired_metrics(scores, performance.LONG)
        elif page == "P15":
            curves = pd.read_csv(table("P15_plot_data")).sort_values("budget")
            scores = pd.read_csv(table("P15_seed_readouts")).rename(
                columns={"AULC": "aulc", "NRMSE_at_1453": "endpoint"}
            )
            assert len(curves) == 144 and len(scores) == 4
            if not args.check:
                configure(performance.configure)
                performance.hybrid_curves(curves, scores)
        elif page == "P16":
            summary = pd.read_csv(table("P16_seed_readouts"))
            states = pd.read_csv(table("P16_plot_data"))
            assert len(summary) == 8 and len(states) == 71
            if not args.check:
                configure(performance.configure)
                selection.hybrid_replay(summary, states)
        elif page in ("P17", "P19"):
            for name, stem in MODEL_TABLES.items():
                if stem.startswith(page):
                    assert model_records(name)
            if not args.check:
                configure(condition.setup)
                plot = condition.plot_sensitivity if page == "P17" else condition.plot_controls
                plot()
        else:
            coverage = pd.read_csv(table("P30_plot_data")).to_dict("records")
            assert len(coverage) == 8
            if not args.check:
                original = quantile.configure

                def setup_quantiles():
                    configure(original)

                quantile.configure = setup_quantiles
                quantile.plot(coverage)
                quantile.configure = original
    print("Checked" if args.check else "Re-exported", ", ".join(args.pages))


if __name__ == "__main__":
    main()
