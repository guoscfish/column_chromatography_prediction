"""Summarize sealed and partial continuation trajectories using development labels only."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from research.llm_numerical_overnight_20261205 import summarize_task_d as prior
from studies.active_learning.numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array


SEEDS = prior.SEEDS
BUDGETS = list(range(333, 654, 32))
SCORE = prior.SCORE
REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "research" / "llm_numerical_overnight_20261205" / "results"
V3 = (REPO / "studies/active_learning/numerical_al_v3_long_horizon_20261129"
      / "reports/sealed_L813/summary/per_round.csv")
NUMERICAL = "historical_current_ivr"


def archived_ivr(root, v3_path=V3):
    prefix = pd.read_csv(root / "numerical_historical_prefix.csv")
    latter = pd.read_csv(root / "per_round.csv").query("method == 'current_ivr' and 525 <= budget <= 653")
    reference = pd.read_csv(v3_path).query("method == 'gradient_ivr32' and 333 <= active_labels <= 653")
    reference = reference.rename(columns={"active_labels": "budget", "source": "archived_source"})
    expected = {(seed, budget) for seed in SEEDS for budget in BUDGETS}
    past = pd.concat([prefix[prefix.budget < 525], latter], ignore_index=True)
    if (len(reference) != len(expected) or len(past) != len(expected)
            or set(zip(reference.seed, reference.budget)) != expected
            or set(zip(past.seed, past.budget)) != expected):
        raise ValueError("historical numerical prefix and suffix do not cover the frozen seed/budget grid")
    joined = reference.merge(past, on=["seed", "budget"], suffixes=("_v3", "_b"), validate="1:1")
    later = joined[joined.budget >= 525]
    if (not np.allclose(joined[f"{SCORE}_v3"], joined[f"{SCORE}_b"], rtol=0, atol=2e-7)
            or not later.checkpoint_sha256_v3.eq(later.checkpoint_sha256_b).all()
            or not all(np.allclose(later[f"{end}_rmse_v3"], later[f"{end}_rmse_b"], rtol=0, atol=2e-7)
                       for end in ("V1", "V2"))):
        raise ValueError("V3 metrics or later checkpoint hashes disagree with the archived Task B IVR")
    return reference.assign(arm=NUMERICAL, new_fit=0, hardware_status="historical_source_devices",
                            source="V3 sealed IVR cross-checked with Task B")


def read_grid(args, seeds=SEEDS):
    conditions, rows, lookups = [], [], {}
    data = None if args.metrics_only else prior.features()
    pure = args.run / "pure" / "rounds"
    switch = args.run / "switch" / "rounds"
    original = args.task_d / "phase_D" / "rounds"
    for seed in seeds:
        for arm in ("pure", "switch", "same_gpu_ivr"):
            for index, budget in enumerate(BUDGETS):
                if arm == "same_gpu_ivr" and index > 3:
                    continue
                if arm == "switch" and index > 6:
                    path, method = switch / f"IVR-{seed}", "current_ivr"
                elif arm == "same_gpu_ivr":
                    path, method = original / f"A-{seed}", "current_ivr"
                else:
                    resumed = pure / f"B-{seed}" / "round_03" / "fit_receipt.json"
                    path = (original if index < 3 or index == 3 and not resumed.is_file() else pure) / f"B-{seed}"
                    method = "scientific_purellm"
                path /= f"round_{index:02d}"
                receipt = path / "fit_receipt.json"
                if not receipt.is_file():
                    continue
                fit = prior.read(receipt)
                expected = (seed, method, index, budget, 0)
                if tuple(fit[key] for key in ("seed", "method", "round", "active_labels",
                                               "test_truth_access_count")) != expected:
                    raise ValueError(f"invalid fit identity at {receipt}")
                if not fit["validation"]["all_outputs_finite"] or not np.isfinite(fit["validation"][SCORE]):
                    raise ValueError(f"nonfinite development results at {receipt}")
                selection = prior.optional(path / "selection_receipt.json")
                if selection and selection["fit_receipt_sha256"] != prior.sha256_file(receipt):
                    raise ValueError(f"outgoing batch uses a different fit at {receipt}")
                identity = {"seed": seed, "arm": arm, "round": index, "budget": budget}
                inherited = arm == "switch" and index <= 6
                new = not inherited and index >= 4
                duration = {"fit_wall_seconds": 0.0, "training_seconds": 0.0, "selection_wall_seconds": 0.0,
                            "diagnostic_wall_seconds": 0.0, "gradient_bank_seconds": 0.0, "new_gradient_bank": 0}
                if not inherited and index >= 3:
                    computed = prior.fit_row(identity, path, fit, selection, None)
                    if not new:
                        computed["fit_wall_seconds"] = 0.0
                        computed["training_seconds"] = 0.0
                        computed["diagnostic_wall_seconds"] = 0.0
                    if arm == "same_gpu_ivr":
                        computed.update({"selection_wall_seconds": 0.0, "gradient_bank_seconds": 0.0,
                                         "new_gradient_bank": 0})
                    duration = {key: computed[key] for key in duration}
                if arm == "switch" and index == 6:
                    path_anchor = switch / f"IVR-{seed}" / "round_06"
                    anchor = prior.optional(path_anchor / "fit_receipt.json")
                    if anchor and anchor["fit"]["checkpoint_sha256"] != fit["fit"]["checkpoint_sha256"]:
                        raise ValueError(f"switch uses a different L525 checkpoint for seed {seed}")
                    switch_selection = prior.optional(path_anchor / "selection_receipt.json")
                    if switch_selection:
                        if switch_selection["fit_receipt_sha256"] != prior.sha256_file(path_anchor / "fit_receipt.json"):
                            raise ValueError(f"invalid L525 numerical transition for seed {seed}")
                        computed = prior.fit_row(identity, path_anchor, anchor, switch_selection, None)
                        duration.update({key: computed[key] for key in (
                            "selection_wall_seconds", "gradient_bank_seconds", "new_gradient_bank")})
                rows.append({**identity, **fit["validation"], **duration, "new_fit": int(new),
                             "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
                             "hardware_status": "Task_D_qualified_GPU",
                             "source": "original Task D" if index <= 3 else
                                       "new scientific common prefix" if inherited else "new run"})
                if data is not None:
                    if seed not in lookups:
                        split = prior.formal_partition(seed)
                        dev_ids = split.loc[split.role.eq("validation"), "sample_id"].tolist()
                        store = prior.RestrictedLabelStore(prior.SOURCE_DATA, split)
                        lookups[seed] = (dev_ids, store.reveal(dev_ids, "initial_fit"))
                    valid = checked_array(path, fit, "validation_indices")
                    dev_ids, truth = lookups[seed]
                    if data.iloc[valid].sample_id.tolist() != dev_ids:
                        raise ValueError(f"development row order differs at {receipt}")
                    pred = checked_array(path, fit, "validation_predictions")
                    conditions.extend({**identity, **row} for row in
                                      prior.validation_response(data, valid, truth, pred[:, [1, 4]]))
    return rows, conditions


def paired(frame, failures=None, technical_holds=()):
    failures = failures or {}
    windows = ((525, 653), (333, 653))
    contrasts = (("switch", "pure"), ("pure", NUMERICAL), ("switch", NUMERICAL))
    results = []
    for left, right in contrasts:
        for seed in SEEDS:
            failure = failures.get(seed)
            view = frame[frame.seed.eq(seed)]
            first = view[view.arm.eq(left)].set_index("budget")[SCORE]
            second = view[view.arm.eq(right)].set_index("budget")[SCORE]
            for start, end in windows:
                targets = list(range(start, end + 1, 32))
                one, two = first.reindex(targets), second.reindex(targets)
                complete = one.notna().all() and two.notna().all()
                auc1, auc2 = (np.trapezoid(series, targets) / (end - start) if series.notna().all() else np.nan
                              for series in (one, two))
                results.append({"seed": seed, "comparison": f"{left}_minus_{right}", "start": start, "end": end,
                                "left_points": int(one.notna().sum()), "right_points": int(two.notna().sum()),
                                "paired_complete": complete, "left_aulc": auc1, "right_aulc": auc2,
                                "aulc_delta": auc1 - auc2, "left_end": one.iloc[-1], "right_end": two.iloc[-1],
                                "end_delta": one.iloc[-1] - two.iloc[-1],
                                "end_relative_delta": (one.iloc[-1] - two.iloc[-1]) / two.iloc[-1],
                                "terminal_failure_stage": failure["failed_stage"] if failure else None,
                                "unresolved_technical": seed in technical_holds and "pure" in (left, right),
                                "comparison_status": "historical_reference" if right == NUMERICAL else
                                                     "qualified_common_origin"})
    return pd.DataFrame(results)


def trajectory_completion(frame, failures, technical_holds=()):
    rows = []
    for seed in SEEDS:
        for arm, planned in (("pure", 7), ("switch", 4)):
            view = frame[frame.seed.eq(seed) & frame.arm.eq(arm)]
            if arm == "switch":
                view = view[view.budget >= 525]
            current = None if view.empty else int(view.budget.max())
            actual = int(view.new_fit.sum())
            failure = failures.get(seed)
            relevant = failure and (arm == "pure" or not failure["a2_handoff_available"])
            state = "COMPLETE" if current == 653 and actual == planned else "IN_PROGRESS"
            if relevant:
                state = "TERMINAL_SCIENTIFIC_FAILURE" if arm == "pure" else "BLOCKED_NO_L525_HANDOFF"
            elif arm == "pure" and seed in technical_holds and state == "IN_PROGRESS":
                state = "UNRESOLVED_TECHNICAL"
            rows.append({"seed": seed, "arm": arm, "last_sealed_budget": current,
                         "formal_main_fits": actual, "planned_main_fits": planned,
                         "trajectory_status": state, "failed_stage": failure["failed_stage"] if relevant else None})
    return pd.DataFrame(rows)


def merge_completed_2357(original, supplemental):
    """Replace the missing 2357 trajectory while keeping the other four seeds unchanged."""
    arms = ["pure", "switch"]
    original_2357 = original.seed.eq(2357) & original.arm.isin(arms)
    supplemental_2357 = supplemental.seed.eq(2357) & supplemental.arm.isin(arms)
    old, followup = original[original_2357], supplemental[supplemental_2357]
    keys = ["arm", "budget"]
    expected = {(arm, budget) for arm in arms for budget in BUDGETS}
    if len(followup) != len(expected) or set(zip(followup.arm, followup.budget)) != expected:
        raise ValueError("supplemental 2357 archive must contain both full curves through L653")
    new = followup[followup.budget.gt(493)]
    if (new.groupby("arm").new_fit.sum().to_dict() != {"pure": 5, "switch": 4}
            or new.groupby("arm").new_gradient_bank.sum().to_dict() != {"pure": 0, "switch": 4}):
        raise ValueError("supplemental 2357 archive has an unexpected fit or gradient-bank count")
    stable = ["checkpoint_sha256", SCORE, "V1_rmse", "V2_rmse"]
    old_prefix = old.set_index(keys)[stable]
    expected_prefix = {(arm, budget) for arm in arms for budget in BUDGETS if budget <= 493}
    if set(old_prefix.index) != expected_prefix or not old_prefix.index.is_unique:
        raise ValueError("original 2357 archive does not have exactly the two inherited L493 prefixes")
    new_prefix = followup.set_index(keys).loc[old_prefix.index, stable]
    pd.testing.assert_frame_equal(old_prefix, new_prefix, check_dtype=False, check_exact=True)
    handoff = followup[followup.budget.eq(525)]
    if handoff.checkpoint_sha256.nunique() != 1 or handoff[SCORE].nunique() != 1:
        raise ValueError("supplemental 2357 switch does not start from the same measured L525 checkpoint")
    merged_prefix = original.copy()
    outgoing = original_2357 & original.arm.eq("pure") & original.budget.eq(493)
    replayed_selection = followup.loc[followup.arm.eq("pure") & followup.budget.eq(493), "selection_wall_seconds"].item()
    merged_prefix.loc[outgoing, "selection_wall_seconds"] += replayed_selection
    return pd.concat([merged_prefix, new], ignore_index=True)


def merge_supplemental_conditions(original, supplemental):
    followup = supplemental[supplemental.seed.eq(2357) & supplemental.arm.isin(["pure", "switch"])
                            & supplemental.budget.gt(493)]
    if set(followup.loc[followup.budget.eq(653), "arm"]) != {"pure", "switch"}:
        raise ValueError("supplemental 2357 archive must report both L653 development responses")
    return pd.concat([original, followup], ignore_index=True)


def summarize_pairs(effects):
    fields = ["comparison", "start", "end", "comparison_status"]
    rows = []
    for values, group in effects.groupby(fields, sort=False):
        aulc = group.aulc_delta.dropna()
        endpoint = group.end_delta.dropna()
        rows.append({**dict(zip(fields, values, strict=True)), "planned_seeds": len(group),
                     "complete_aulc_pairs": len(aulc), "mean_aulc_delta": aulc.mean(),
                     "aulc_improved_seeds": int(aulc.lt(0).sum()), "endpoint_pairs": len(endpoint),
                     "mean_endpoint_delta": endpoint.mean(),
                     "mean_relative_endpoint_delta": group.end_relative_delta.mean(),
                     "endpoint_improved_seeds": int(endpoint.lt(0).sum()),
                     "terminal_failure_seeds": int(group.terminal_failure_stage.notna().sum()),
                     "unresolved_technical_seeds": int(group.unresolved_technical.sum())})
    return pd.DataFrame(rows)


def plot_curves(frame, path, *, supplemental_seed=None):
    import matplotlib.pyplot as plt

    styles = {
        "pure": ("Scientific PureLLM", "#31598a", "-", "o"),
        "switch": ("L525 → IVR", "#9c562a", "-", "s"),
        "same_gpu_ivr": ("Task D IVR", "#538879", "--", ""),
        NUMERICAL: ("Historical IVR", "#74777e", ":", ""),
    }
    figure, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, layout="constrained")
    for axis, seed in zip(axes.flat, SEEDS):
        data = frame[frame.seed.eq(seed)]
        for arm, (title, color, linestyle, marker) in styles.items():
            line = data[data.arm.eq(arm)]
            if arm == "switch":
                line = line[line.budget >= 525]
            curve = line.set_index("budget")[SCORE].reindex(BUDGETS)
            axis.plot(BUDGETS, curve, label=title, color=color, linestyle=linestyle,
                      marker=marker, markersize=3)
        axis.axvline(525, color="#b5b8bd", linewidth=0.8)
        title = f"Seed {seed} (supplemental)" if seed == supplemental_seed else f"Seed {seed}"
        axis.set_title(title)
        axis.set_xticks([333, 429, 525, 653])
        axis.grid(axis="y", alpha=0.2)
    axes.flat[-1].set_axis_off()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    figure.supxlabel("Labeled experiments")
    figure.supylabel("Combined development NRMSE")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def api_rows(journal):
    from .gateway import accounting

    pattern = re.compile(r"a1?-formal-B-(\d+)-r([3-9])(-repair)?(?:-transport-(recovery|recheck))?\Z")
    rows = []
    for issued in accounting(journal)[0]:
        job = journal / "jobs" / issued["job_id"]
        match = pattern.fullmatch(job.name)
        if match is None:
            continue
        reply = prior.read(job / "provider_reply.json") if issued["terminal"] else {}
        usage = reply.get("usage") or {}
        raw = (prior.optional(job / "raw_provider_response.json") or {}) if reply.get("status") == "stopped" else {}
        reported = raw.get("usage") or {}
        rows.append({"job_id": job.name, "seed": int(match[1]), "source_budget": 333 + 32 * int(match[2]),
                     "attempt": int(bool(match[3])), "transport_attempt": match[4],
                     "status": reply.get("status", "reserved"), "stop_reason": reply.get("error"),
                     "estimated_fee_units": reply.get("estimated_fee_units"),
                     "original_reservation_units": issued["reserved_units"],
                     "budget_charge_or_reservation_units": issued["budget_charge_units"],
                     "gateway_ledger_verified": reply.get("gateway_ledger_verified"),
                     "provider_reported_input_tokens_when_stopped": reported.get("input_tokens"),
                     "provider_reported_output_tokens_when_stopped": reported.get("output_tokens"),
                     **{key: usage.get(key) for key in ("input_tokens", "output_tokens", "cached_tokens",
                                                        "reasoning_tokens")}})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="A GPFS run with its sealed fit and transition receipts")
    source.add_argument("--collected", type=Path, help="a local copy of the GPFS summary CSVs")
    parser.add_argument("--task-d", type=Path, help="original Task D GPFS run, required with --run")
    parser.add_argument("--historical", type=Path, default=ROOT / "task_b" / "L813")
    parser.add_argument("--numerical-v3", type=Path, default=V3)
    parser.add_argument("--api-journal", type=Path)
    parser.add_argument("--unresolved-technical", type=int, choices=SEEDS, nargs="+", default=(),
                        help="report operator-confirmed technical holds without terminating trajectories")
    parser.add_argument("--supplemental-2357", type=Path,
                        help="merge a separately sealed 2357 follow-up with the original collected report")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    if args.supplemental_2357:
        if not args.collected or any(args.output.resolve().is_relative_to(archive.resolve()) for archive in
                                     (args.collected, args.supplemental_2357)):
            parser.error("supplemental reporting requires two archived inputs and a separate output directory")
    if args.run:
        if not args.task_d:
            parser.error("--task-d is required with --run")
        rows, conditions = map(pd.DataFrame, read_grid(args))
    else:
        rows = pd.read_csv(args.collected / "a_per_round.csv")
        rows = rows[rows.arm.ne(NUMERICAL)]
        if not args.metrics_only:
            conditions = pd.read_csv(args.collected / "a_condition_response.csv")
            conditions = conditions[conditions.arm.ne(NUMERICAL)]
    args.output.mkdir(parents=True, exist_ok=True)
    receipt_dir = (args.run or args.collected) / "terminal_failures"
    failures = {int(path.stem): prior.read(path) for path in receipt_dir.glob("*.json")}
    if any(failure["seed"] != seed or failure["status"] != "TERMINAL_SCIENTIFIC_FAILURE"
           for seed, failure in failures.items()):
        raise ValueError("invalid terminal scientific failure receipt in reporting inputs")
    if failures.keys() & set(args.unresolved_technical):
        parser.error("a scientific terminal seed cannot also be recorded as an unresolved technical hold")
    if args.supplemental_2357:
        original_failure = failures.get(2357)
        if original_failure is None or original_failure["last_sealed_budget"] != 493:
            raise ValueError("supplemental merge requires the original 2357 L493 failure receipt")
        followup = args.supplemental_2357
        rows = merge_completed_2357(rows, pd.read_csv(followup / "a_per_round.csv"))
        if not args.metrics_only:
            conditions = merge_supplemental_conditions(
                conditions, pd.read_csv(followup / "a_condition_response.csv"),
            )
        provenance = {
            "supplemental_seed": 2357,
            "historical_failure": original_failure,
            "original_per_round_sha256": prior.sha256_file(args.collected / "a_per_round.csv"),
            "supplemental_per_round_sha256": prior.sha256_file(followup / "a_per_round.csv"),
        }
        if not args.metrics_only:
            for name, archive in (("original", args.collected), ("supplemental", followup)):
                provenance[f"{name}_condition_response_sha256"] = prior.sha256_file(
                    archive / "a_condition_response.csv",
                )
        (args.output / "supplemental_2357_provenance.json").write_text(
            json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        )
        failures = {seed: failure for seed, failure in failures.items() if seed != 2357}
    points = pd.concat([rows, archived_ivr(args.historical, args.numerical_v3)], ignore_index=True)
    points = points.sort_values(["arm", "seed", "budget"])
    prior_score = points.groupby(["arm", "seed"])[SCORE].shift()
    prior_budget = points.groupby(["arm", "seed"]).budget.shift()
    points["real_gain_from_previous"] = (prior_score - points[SCORE]).where(points.budget.eq(prior_budget + 32))
    points.to_csv(args.output / "a_per_round.csv", index=False)
    effects = paired(points, failures, args.unresolved_technical)
    effects.to_csv(args.output / "a_paired_aulc.csv", index=False)
    summarize_pairs(effects).to_csv(args.output / "a_paired_summary.csv", index=False)
    trajectory_completion(points, failures, args.unresolved_technical).to_csv(
        args.output / "a_trajectory_completion.csv", index=False)
    plot_curves(points, args.output / "a_learning_curves.png",
                supplemental_seed=2357 if args.supplemental_2357 else None)
    if not args.metrics_only:
        prior_conditions = pd.read_csv(args.historical / "condition_response.csv").query(
            "method == 'current_ivr' and 525 <= budget <= 653").assign(arm=NUMERICAL)
        pd.concat([conditions, prior_conditions], ignore_index=True).to_csv(
            args.output / "a_condition_response.csv", index=False)
    times = ["new_fit", "fit_wall_seconds", "training_seconds", "diagnostic_wall_seconds",
             "selection_wall_seconds", "new_gradient_bank", "gradient_bank_seconds"]
    current = points[points.arm.isin(["pure", "switch"])]
    current.groupby("arm")[times].sum().to_csv(args.output / "a_gpu_cost.csv")
    if args.api_journal:
        api_rows(args.api_journal).to_csv(args.output / "a_api_cost.csv", index=False)


if __name__ == "__main__":
    main()
