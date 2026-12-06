"""Summarize only sealed Task B rounds and the previously published prefixes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.resources import SOURCE_DATA
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import (
    FEATURE_COLUMNS, geometry_pairs, validation_response,
)
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import admission
from studies.active_learning.numerical_al_v3_long_horizon_20261129.fixed_chemical import fixed_chemical_matrix

from .task_b import BATCH, FIRST, LAST, METHODS, SEEDS, any_file


METRIC = "combined_normalized_rmse"
HANDOFF = "handoff_ivr"
CONTROLS = ("historical_replay", "handoff_random", "current_ivr")
ARM_LABELS = {"historical_replay": "Historical batch replay", "current_ivr": "Current-U IVR",
              "handoff_ivr": "PureLLM → IVR", "handoff_random": "PureLLM → Random"}
ARM_COLORS = {"historical_replay": "#7652a5", "current_ivr": "#2878a1", "handoff_ivr": "#008670",
              "handoff_random": "#b85a1c"}


def read(path):
    return json.loads(path.read_text())


def verified_array(root, sealed, name):
    filename = f"{name}.npy"
    return np.load(any_file(root / filename, sealed["files"][filename]), allow_pickle=False)


def sealed_rounds(output, through_budget):
    rounds = {}
    for seed in SEEDS:
        for method in METHODS:
            route = output / "rounds" / f"{method}-{seed}"
            for index in range(FIRST, (through_budget - 333) // BATCH + 1):
                folder = route / f"round_{index:02d}"
                path = folder / "fit_receipt.json"
                if not path.is_file():
                    break
                fit = read(path)
                rounds[(seed, method, index)] = (folder, fit)
    return rounds


def analyze_rounds(rounds, metrics_only=False):
    fits, responses, pairs, comparisons = [], [], [], []
    if not metrics_only:
        metadata = pd.read_csv(SOURCE_DATA, usecols=list(FEATURE_COLUMNS))
        solvent_ratio = metadata["PE/EA"].str.split("/", expand=True).to_numpy(float)
        metadata["EA_fraction"] = solvent_ratio[:, 1] / solvent_ratio.sum(axis=1)
        molecules = metadata.canonical_smiles.to_numpy()
    for seed in SEEDS:
        if not any(key[0] == seed for key in rounds):
            continue
        if not metrics_only:
            split = admission.formal_partition(seed)
            groups = {role: split.loc[split.role.eq(role), "canonical_index"].to_numpy(int)
                      for role in ("l0", "u0", "validation")}
            reference = np.r_[groups["l0"], groups["u0"]]
            position = np.argsort(reference)
            chemical = fixed_chemical_matrix(metadata, groups["l0"], groups["u0"])
            canonical_reference = reference[position]
            valid = groups["validation"]
            valid_ids = metadata.iloc[valid].sample_id.tolist()
            validation_truth = RestrictedLabelStore(SOURCE_DATA, split).reveal(valid_ids, "initial_fit")
            molecule_support = set(molecules[reference])
        for method in METHODS:
            for index in range(FIRST, LAST + 1):
                key = (seed, method, index)
                if key not in rounds:
                    continue
                root, sealed = rounds[key]
                budget = 333 + BATCH * index
                identity = {"seed": seed, "method": method, "budget": budget}
                point = {**identity, **sealed["validation"], "new_fit": int(not sealed["reused_stage_a"]),
                         "checkpoint_sha256": sealed["fit"]["checkpoint_sha256"],
                         "fit_wall_seconds": sealed["fit_wall_seconds"],
                         "training_validation_checkpoint_seconds": sealed["training_timing"].get(
                             "training_validation_checkpoint_seconds", 0.0),
                         "diagnostic_wall_seconds": sealed["diagnostic_wall_seconds"]}
                selection_path = root / "selection_receipt.json"
                selection = read(selection_path) if selection_path.exists() else None
                audit = selection["acquisition_contract"]["audit"] if selection else {}
                if selection:
                    any_file(root / "fit_receipt.json", selection["fit_receipt_sha256"])
                    point |= {"next_batch_committed": True, "selection_wall_seconds": selection["elapsed_seconds"],
                              "gradient_bank_seconds": audit.get("gradient_bank_seconds", 0),
                              "new_bank": int("gradient_bank_seconds" in audit and not audit["gradient_cache_reused"])}
                if not metrics_only:
                    labeled = verified_array(root, sealed, "labeled_indices")
                    prediction = verified_array(root, sealed, "validation_predictions")
                    if not np.array_equal(verified_array(root, sealed, "validation_indices"), valid):
                        raise RuntimeError(f"validation order mismatch: {root}")
                    responses.extend({**identity, **row} for row in
                                     validation_response(metadata, valid, validation_truth, prediction[:, [1, 4]]))
                    labels_in_reference = position[np.searchsorted(canonical_reference, labeled)]
                    nearest = chemical[len(groups["l0"]):, labels_in_reference].min(axis=1)
                    seen = set(molecules[labeled])
                    point |= {"covered_molecules": len(seen), "molecule_denominator": len(molecule_support),
                              "chemical_reference_rows": len(groups["u0"]),
                              "chemical_reference_nearest_mean": float(nearest.mean()),
                              "chemical_reference_nearest_p95": float(np.quantile(nearest, 0.95)),
                              "chemical_reference_nearest_p99": float(np.quantile(nearest, 0.99)),
                              "chemical_reference_nearest_max": float(nearest.max())}
                    if selection:
                        pool = verified_array(root, sealed, "unlabeled_indices")
                        lookup = dict(zip(metadata.iloc[pool].sample_id, pool, strict=True))
                        chosen = [lookup[value] for value in selection["outgoing_ids"]]
                        point["new_batch_molecules"] = len(set(molecules[chosen]) - seen)
                        pairs.extend({**identity, **row} for row in geometry_pairs(metadata, labeled, chosen))
                fits.append(point)
        for method in (HANDOFF, "historical_replay", "handoff_random"):
            if (seed, method, FIRST) not in rounds:
                continue
            root = rounds[(seed, method, FIRST)][0]
            if (root / "selection_receipt.json").is_file():
                selection = read(root / "selection_receipt.json")
                comparisons.append((seed, method, selection["outgoing_ids"]))
    return pd.DataFrame(fits), pd.DataFrame(responses), pd.DataFrame(pairs), comparisons


def first_batch_proxy(rounds, batches):
    from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

    result = []
    for seed, method, ids in batches:
        folder, fit = rounds[(seed, HANDOFF, FIRST)] if (seed, HANDOFF, FIRST) in rounds else (None, None)
        if folder is None or not (folder / "selection_receipt.json").is_file():
            continue
        source = read(folder / "selection_receipt.json")
        path = "acquisition_artifacts/gradient_bank.npy"
        bank = np.load(any_file(folder / path, source["files"][path]), allow_pickle=False)
        labeled = verified_array(folder, fit, "labeled_indices")
        pool = verified_array(folder, fit, "unlabeled_indices")
        partition = admission.formal_partition(seed)
        by_row = dict(zip(partition.canonical_index, partition.sample_id, strict=True))
        positions = {by_row[index]: position for position, index in enumerate(pool)}
        replay = select_gradient_ivr(bank, labeled, pool, selected_candidate_positions=[positions[key] for key in ids])
        audit = replay["audit"]
        result.append({"seed": seed, "method": method, "same_historical_L525_proxy_gain":
                       audit["initial_risk"] - audit["final_risk"]})
    return pd.DataFrame(result)


def initial_numerical_batch_stability(rounds, inputs):
    rows = []
    for seed in SEEDS:
        point = rounds.get((seed, "current_ivr", FIRST))
        if point is None:
            continue
        root, _ = point
        selection = root / "selection_receipt.json"
        if not selection.is_file():
            continue
        new = read(selection)["outgoing_ids"]
        archived = read(inputs / f"seed_{seed}/numerical/v3_selection_receipt.json")["outgoing_ids"]
        rows.append({"seed": seed, "budget": 525, "old_new_overlap": len(set(archived) & set(new)),
                     "identical_order": archived == new})
    return pd.DataFrame(rows)


def historical_intervention_receipts(inputs, through_budget):
    audit = (inputs / "historical_intervention_audit.md").read_text()
    appendix = audit.split("## 附录 180 轮对照", 1)[1]
    rows = []
    for line in appendix.splitlines():
        fields = [field.strip() for field in line.strip("|").split("|")]
        if len(fields) != 2 + len(SEEDS) or not fields[0].isdigit():
            continue
        index, budget = map(int, fields[:2])
        if 525 <= budget < through_budget:
            rows.extend({"seed": seed, "historical_round": index, "source_budget": budget,
                         "postfit_budget": budget + BATCH, "archived_intervention_marker": marker}
                        for seed, marker in zip(SEEDS, fields[2:], strict=True))
    return pd.DataFrame(rows)


def pair_curves(fits, inputs):
    numerical = pd.read_csv(inputs / "numerical_v4_per_round.csv").query(
        "phase == 'A' and method == 'current_ivr' and budget < 525")[["seed", "budget", METRIC]]
    historical = pd.read_csv(inputs / "historical_learning_curves.csv").rename(
        columns={"active_labels": "budget", "validation_nrmse_combined": METRIC})[["seed", "budget", METRIC]]
    rows = []
    for stop in range(557, 814, 32):
        required_window = list(range(525, stop + 1, 32))
        for seed in SEEDS:
            slice_ = fits[(fits.seed == seed) & (fits.budget <= stop)]
            sample = {method: slice_[slice_.method == method].sort_values("budget") for method in METHODS}
            for control in CONTROLS:
                a, b = sample[HANDOFF], sample[control]
                if a.budget.tolist() != required_window or b.budget.tolist() != required_window:
                    continue
                values = {"seed": seed, "through_budget": stop, "control": control}
                for metric, curve in (("handoff", a), ("control", b)):
                    method = curve.method.iloc[0]
                    prefix = numerical if method == "current_ivr" else historical[historical.budget < 525]
                    early = prefix[prefix.seed == seed].sort_values("budget")
                    whole = pd.concat((early, curve[["seed", "budget", METRIC]]))
                    values[f"{metric}_local_aulc"] = np.trapezoid(curve[METRIC], curve.budget) / (stop - 525)
                    values[f"{metric}_full_aulc"] = np.trapezoid(whole[METRIC], whole.budget) / (stop - 333)
                    values[f"{metric}_endpoint_nrmse"] = curve[METRIC].iloc[-1]
                values["local_aulc_improvement"] = values["control_local_aulc"] - values["handoff_local_aulc"]
                values["full_aulc_improvement"] = values["control_full_aulc"] - values["handoff_full_aulc"]
                values["endpoint_relative_worsening"] = (values["handoff_endpoint_nrmse"] / values["control_endpoint_nrmse"] - 1)
                rows.append(values)
    return pd.DataFrame(rows), historical, numerical


def plot(fits, original, numerical, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(SEEDS), sharey=True, figsize=(15, 3.8), layout="constrained")
    for seed, axis in zip(SEEDS, axes, strict=True):
        archive = original[(original.seed == seed) & (original.budget <= fits.budget.max())]
        axis.plot(archive.budget, archive[METRIC], "--", color="gray", lw=1.2, label="Original A7/M2")
        initial_numeric = fits[(fits.seed == seed) & (fits.method == "current_ivr") & (fits.budget == 525)]
        prefix = pd.concat((numerical[numerical.seed == seed], initial_numeric[["seed", "budget", METRIC]]))
        axis.plot(prefix.budget, prefix[METRIC], ":", color=ARM_COLORS["current_ivr"], lw=1.5,
                  label="Archived IVR prefix")
        for method in METHODS:
            run = fits[(fits.seed == seed) & (fits.method == method)]
            axis.plot(run.budget, run[METRIC], marker=".", color=ARM_COLORS[method], label=ARM_LABELS[method])
        axis.set_title(f"Seed {seed}")
        axis.axvline(525, color="black", alpha=0.15)
        axis.set_xlabel("Active labels")
    axes[0].set_ylabel("Development combined NRMSE")
    axes[-1].legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_mechanisms(fits, response, output):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for method in METHODS:
        color, label = ARM_COLORS[method], ARM_LABELS[method]
        coverage = fits.loc[fits.method.eq(method)].groupby("budget").covered_molecules.agg(["count", "mean"])
        coverage = coverage[coverage["count"].eq(len(SEEDS))]
        axes[0].plot(coverage.index, coverage["mean"], color=color, label=label, marker=".")
        conditions = response.loc[response.method.eq(method)]
        for axis, physical in ((axes[1], "EA_fraction"), (axes[2], "V/ul")):
            valid = conditions[conditions.axis.eq(physical) & conditions.strict_level_pairs.gt(0)]
            grouped = valid.groupby(["budget", "endpoint"]).difference_mae_ml.agg(["count", "mean"]).reset_index()
            grouped = grouped[grouped["count"].eq(len(SEEDS))]
            for endpoint, style in (("V1", "-"), ("V2", "--")):
                curve = grouped[grouped.endpoint.eq(endpoint)]
                axis.plot(curve.budget, curve["mean"], color=color, linestyle=style, marker=".")
    for axis, title, units in zip(axes, ("Molecule coverage", "PE/EA response", "Sample amount response"),
                                 ("Mean unique molecules", "Difference MAE (mL)", "Difference MAE (mL)"), strict=True):
        axis.set_title(title)
        axis.set_xlabel("Active labels")
        axis.set_ylabel(units)
    axes[0].legend(fontsize=8)
    figure.suptitle("Five-seed averages • solid V1, dashed V2 in response panels")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "inputs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--through-budget", type=int, choices=tuple(range(525, 814, 32)), default=813)
    args = parser.parse_args()
    rounds = sealed_rounds(args.run, args.through_budget)
    if not rounds:
        raise SystemExit("No sealed Task B fits")
    args.output.mkdir(parents=True, exist_ok=True)
    fits, response, pairs, batches = analyze_rounds(rounds, args.metrics_only)
    paired, historical, numerical = pair_curves(fits, args.inputs)
    files = {"per_round": fits, "paired_aulc": paired, "condition_response": response,
             "strict_batch_condition_pairs": pairs, "historical_learning_curve": historical,
             "numerical_historical_prefix": numerical,
             "historical_tail_intervention_receipts": historical_intervention_receipts(args.inputs, args.through_budget),
             "numerical_L525_reselection": initial_numerical_batch_stability(rounds, args.inputs)}
    if not args.metrics_only:
        files["shared_L525_proxy"] = first_batch_proxy(rounds, batches)
    for name, frame in files.items():
        frame.to_csv(args.output / f"{name}.csv", index=False)
    plot(fits, historical, numerical, args.output / "learning_curves.png")
    if not args.metrics_only:
        plot_mechanisms(fits, response, args.output / "mechanisms.png")


if __name__ == "__main__":
    main()
