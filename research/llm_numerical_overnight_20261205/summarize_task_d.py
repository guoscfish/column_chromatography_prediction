"""Report sealed and partial Task D evidence without fitting or opening test labels."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.training.predictor import atomic_json
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import geometry_pairs, validation_response
from studies.active_learning.numerical_al_v2_20261127.summarize_local_response import features
from studies.active_learning.numerical_al_v3_long_horizon_20261129.admission import formal_partition
from studies.active_learning.numerical_al_v3_long_horizon_20261129.fixed_chemical import fixed_chemical_matrix
from studies.active_learning.numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array
from studies.active_learning.numerical_al_v4_method_improvement_20261202.history import coverage_values, latent_values

SEEDS = (157, 887, 2357, 6101, 12203)
BUDGETS = (333, 365, 397, 429)
ARM_NAMES = {"A": "current_ivr", "B": "scientific_purellm", "C": "constrained_llm"}
COMPARE = (("C", "A"), ("C", "B"), ("B", "A"))
SCORE = "combined_normalized_rmse"
TIMES = ("fit_wall_seconds", "training_seconds", "diagnostic_wall_seconds", "selection_wall_seconds",
         "gradient_bank_seconds", "gradient_selector_seconds", "gradient_bank_replay_seconds",
         "fusion_recomputation_seconds")
IDENTITY = ["arm", "seed", "round", "budget"]
COLORS = dict(zip(ARM_NAMES, ("#26568D", "#C06631", "#27826A"), strict=True))


def read(path):
    return json.loads(path.read_text())


def optional(path):
    return read(path) if path.is_file() else None


def validate_round(path, fit, arm, seed, index):
    expected = (ARM_NAMES[arm], seed, index, BUDGETS[index], 0)
    if tuple(fit[field] for field in ("method", "seed", "round", "active_labels", "test_truth_access_count")) != expected:
        raise ValueError(f"inconsistent sealed fit identity: {path}")
    if (not fit["validation"].get("all_outputs_finite", True)
            or not np.isfinite(fit["validation"][SCORE])):
        raise ValueError(f"nonfinite development fit metric: {path}")
    selection = optional(path / "selection_receipt.json")
    if selection:
        ids = selection["outgoing_ids"]
        if (tuple(selection[field] for field in ("method", "seed", "round", "active_labels",
                                                  "test_truth_access_count")) != expected
                or len(ids) != 32 or len(set(ids)) != 32
                or sha256_file(path / "fit_receipt.json") != selection["fit_receipt_sha256"]
                or stable_hash(ids) != selection["acquisition_contract"]["selected_ids_ordered_hash"]):
            raise ValueError(f"inconsistent sealed acquisition: {path}")
    return selection


def grid(run):
    phase = run if (run / "rounds").is_dir() else run / "phase_D"
    for seed in SEEDS:
        for arm in ARM_NAMES:
            for index, budget in enumerate(BUDGETS):
                path = phase / "rounds" / f"{arm}-{seed}" / f"round_{index:02d}"
                fit = optional(path / "fit_receipt.json")
                if fit is None:
                    continue
                yield ({"arm": arm, "seed": seed, "round": index, "budget": budget}, path, fit,
                       validate_round(path, fit, arm, seed, index))


def fit_row(identity, path, fit, selection, interim):
    audit = selection["acquisition_contract"]["audit"] if selection else {}
    numerical = audit.get("numerical") or interim or {}
    gradient_recorded = "gradient_backend" in audit or "backend" in numerical
    reused = bool(numerical.get("bank_reused", audit.get("gradient_cache_reused", False)))
    training = fit["training_timing"].get("training_validation_checkpoint_seconds")
    risk = (audit.get("initial_risk", 0) - audit.get("final_risk", 0)) if "final_risk" in audit else None
    if "final_gain" in audit:
        risk = audit["final_gain"]
    return {**identity, **fit["validation"], "new_fit": int(not fit["reused_stage_a"]),
            "selection_committed": selection is not None,
            "fit_receipt_sha256": sha256_file(path / "fit_receipt.json"),
            "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
            "fit_wall_seconds": fit["fit_wall_seconds"],
            "training_seconds": training if not fit["reused_stage_a"] else 0,
            "diagnostic_wall_seconds": fit["diagnostic_wall_seconds"],
            "selection_wall_seconds": selection["elapsed_seconds"] if selection else 0,
            "gradient_bank_recorded": gradient_recorded, "gradient_bank_reused": reused if gradient_recorded else None,
            "new_gradient_bank": int(gradient_recorded and not reused),
            "gradient_bank_seconds": numerical.get("bank_seconds", audit.get("gradient_bank_seconds", 0)),
            "fusion_recomputation_seconds": audit.get("recomputation_seconds", 0),
            "gradient_selector_seconds": numerical.get("selection_seconds"),
            "gradient_bank_replay_seconds": numerical.get("replay_seconds"),
            "proxy_risk_reduction": risk, "ivrb32_reference_gain": audit.get("baseline_gain"),
            "gain_loss_fraction": audit.get("loss_fraction"),
            "same_state_llm_proxy_gain": audit.get("same_state_batch_gain"),
            "accepted_llm_swaps": audit.get("accepted_count"),
            "raw_ivr_llm_overlap": audit.get("original_overlap"), "final_llm_overlap": audit.get("final_overlap")}


def scan(run, *, metrics_only):
    fits, selected, details, conditions, batch_conditions, coverage = [], {}, [], [], [], []
    data = None if metrics_only else features()
    development = {}
    for identity, path, fit, selection in grid(run):
        seed, arm, round_index = (identity[key] for key in ("seed", "arm", "round"))
        executed = optional(path / "executed_proposal.json")
        preliminary = optional(path / "original_ivr.json")
        if preliminary and (preliminary["checkpoint"] != fit["fit"]["checkpoint_sha256"]
                            or preliminary["pool"] != fit["pool_ids_hash"]):
            raise ValueError(f"pre-proposal numerical work uses another checkpoint or pool: {path}")
        fits.append(fit_row(identity, path, fit, selection, preliminary))
        selected[seed, arm, round_index] = selection["outgoing_ids"] if selection else []
        details.extend(science_rows(identity, path, selection, executed))
        if not metrics_only:
            if seed not in development:
                split = formal_partition(seed)
                dev_ids = split.loc[split.role.eq("validation"), "sample_id"].tolist()
                development[seed] = (dev_ids, RestrictedLabelStore(SOURCE_DATA, split).reveal(dev_ids, "initial_fit"))
            valid = checked_array(path, fit, "validation_indices")
            dev_ids, truth = development[seed]
            if data.iloc[valid].sample_id.tolist() != dev_ids:
                raise ValueError(f"validation support or ordering mismatch: {path}")
            prediction = checked_array(path, fit, "validation_predictions")
            conditions.extend({**identity, **row} for row in validation_response(data, valid, truth, prediction[:, [1, 4]]))
            if selection:
                values, pairs = geometry_rows(identity, path, fit, data, selection["outgoing_ids"])
                coverage.append(values)
                batch_conditions.extend(pairs)
    return fits, selected, details, conditions, batch_conditions, coverage


def science_rows(identity, path, selection, executed):
    request_path = path / "proposal_receipt.json"
    receipt = optional(request_path)
    if receipt is None:
        return []
    if (not receipt["valid"] or len(receipt["canonical_ids"]) != 32
            or len(set(receipt["canonical_ids"])) != 32):
        raise ValueError(f"non-B32 scientific proposal receipt: {path}")
    stage = "PROPOSAL_VALIDATED"
    if executed:
        if executed["proposal_receipt_sha256"] != sha256_file(request_path):
            raise ValueError(f"acquisition decision uses a different proposal: {path}")
        stage = "FUSION_COMPUTED"
    if selection:
        if not executed or selection["outgoing_ids"] != executed["final_ids"]:
            raise ValueError(f"scientific and sealed training B32 differ: {path}")
        stage = "SELECTION_COMMITTED"
    audit = executed["audit"] if executed else {}
    dispositions = {row["sample_id"]: row for row in audit.get("candidates", [])}
    final_ids = set(executed["final_ids"]) if executed else set()
    if dispositions and set(dispositions) != set(receipt["canonical_ids"]):
        raise ValueError(f"fusion decisions do not account for all 32 scientific rows: {path}")
    evidence_by_slot = {}
    for fact in receipt["comparisons"]:
        evidence_by_slot.setdefault(fact["slot"], []).append(fact)
    details = []
    for slot, (row, scientific) in enumerate(zip(receipt["canonical_ids"], receipt["plan"]["choices"], strict=True)):
        decision = dispositions.get(row, {})
        evidence = evidence_by_slot.get(slot, [])
        details.append({**identity, "stage": stage, "job_id": receipt["job_id"], "rank": slot + 1,
                        "row_id": row, "candidate_alias": scientific["candidate_id"], "reason": scientific["reason"],
                        "hypothesis_id": scientific["hypothesis_id"],
                        "evidence": json.dumps(evidence, ensure_ascii=False),
                        "final_contains": row in final_ids if executed else None,
                        "decision": decision.get("decision", "accepted_pure_llm" if executed else "pending"),
                        "scientific_priority": decision.get("scientific_priority"),
                        "outgoing_row_id": decision.get("outgoing_sample_id"),
                        "coverage_tail_tradeoff": decision.get("coverage_tail_tradeoff"),
                        **{field: decision.get(field) for field in ("gain_before", "gain_after", "loss_fraction", "best_trial_gain")}})
    return details


def geometry_rows(identity, path, fit, data, ids):
    labeled = checked_array(path, fit, "labeled_indices")
    pool = checked_array(path, fit, "unlabeled_indices")
    latent = checked_array(path, fit, "latent")
    pool_position = {value: index for index, value in enumerate(data.iloc[pool].sample_id)}
    positions = np.array([pool_position[row] for row in ids])
    chosen = pool[positions]
    molecules = data.canonical_smiles.to_numpy()
    distance = fixed_chemical_matrix(data, labeled, pool)
    chemical_before = distance[len(labeled):, :len(labeled)].min(axis=1)
    chemical_selected = distance[len(labeled):, len(labeled) + positions]
    result = {**identity, "new_batch_molecules": len(set(molecules[chosen]) - set(molecules[labeled])),
              "batch_molecules": len(set(molecules[chosen])),
              **latent_values(latent[:len(labeled)], latent[len(labeled):], positions),
              **coverage_values(chemical_before, chemical_selected, positions, "chemical")}
    return result, [{**identity, **row} for row in geometry_pairs(data, labeled, chosen)]


def curves(rows):
    points = {(row["seed"], row["arm"], row["budget"]): row for row in rows}
    matrix, seeds, comparisons = [], [], []
    for seed in SEEDS:
        sample = {arm: {budget: points[seed, arm, budget][SCORE]
                        for budget in BUDGETS if (seed, arm, budget) in points} for arm in ARM_NAMES}
        for budget in BUDGETS:
            slate = {arm: sample[arm].get(budget) for arm in ARM_NAMES}
            effects = {f"{arm}_minus_{control}": (
                slate[arm] - slate[control] if slate[arm] is not None and slate[control] is not None else None)
                for arm, control in COMPARE}
            matrix.append({"seed": seed, "budget": budget, **slate, **effects})
        for arm, values in sample.items():
            budgets = sorted(values)
            seeds.append({"seed": seed, "arm": arm, "complete_budget_points": len(values),
                          "latest_budget": budgets[-1] if budgets else None,
                          "full_window_aulc": float(np.trapezoid(list(values.values()), BUDGETS) / 96)
                          if tuple(values) == BUDGETS else None, "L429_nrmse": values.get(429)})
        for arm, control in COMPARE:
            candidate = sample[arm]
            reference = sample[control]
            for end in BUDGETS[1:]:
                budget = [value for value in BUDGETS if value <= end]
                if not set(budget) <= candidate.keys() & reference.keys():
                    continue
                first_aulc = np.trapezoid([candidate[key] for key in budget], budget) / (end - 333)
                control_aulc = np.trapezoid([reference[key] for key in budget], budget) / (end - 333)
                comparisons.append({"seed": seed, "arm": arm, "control": control, "through_budget": end,
                                    "full_window": end == 429, "aulc": float(first_aulc),
                                    "control_aulc": float(control_aulc), "aulc_delta": float(first_aulc - control_aulc),
                                    "endpoint_nrmse": candidate[end], "control_endpoint_nrmse": reference[end],
                                    "endpoint_nrmse_delta": candidate[end] - reference[end]})
    return matrix, seeds, comparisons


def overlap(selected):
    rows = []
    for seed in SEEDS:
        for index, budget in enumerate(BUDGETS[:3]):
            for arm, other in combinations(ARM_NAMES, 2):
                first, second = (selected.get((seed, key, index), []) for key in (arm, other))
                if first and second:
                    common = len(set(first) & set(second))
                    rows.append({"seed": seed, "budget": budget, "arm": arm, "other_arm": other,
                                 "common_rows": common, "overlap_of_B32": common / 32,
                                 "jaccard": common / (64 - common), "starts_from_shared_state": index == 0})
    return rows


def paired_conditions(conditions):
    indexed = {(row["seed"], row["budget"], row["axis"], row["endpoint"], row["arm"]): row for row in conditions}
    rows = []
    for key, candidate in indexed.items():
        for arm, control in COMPARE:
            reference = indexed.get((*key[:-1], control)) if key[-1] == arm else None
            if reference is None:
                continue
            if candidate["strict_level_pairs"] != reference["strict_level_pairs"]:
                raise ValueError(f"development condition-pair support differs by arm: {key}")
            effect = [item["difference_mae_ml"] for item in (candidate, reference)]
            rows.append({**{field: candidate[field] for field in (*IDENTITY, "axis", "endpoint", "strict_level_pairs")},
                         "control": control, "difference_mae_ml": effect[0], "control_difference_mae_ml": effect[1],
                         "difference_mae_delta_ml": effect[0] - effect[1] if None not in effect else None})
    return rows


def api_rows(outbox, journal):
    attempts, jobs = [], []
    if journal:
        for folder in sorted((journal / "jobs").glob("*")):
            item = optional(folder / "reservation.json")
            if item is None:
                continue
            terminal = optional(folder / "reconciled_provider_reply.json") or optional(folder / "provider_reply.json") or {}
            dispatch = optional(folder / "request_dispatched.json") or {}
            http = optional(folder / "http_headers.json") or {}
            finished = optional(folder / "transport_completed.json") or {}
            usage = terminal.get("usage") or {}
            attempts.append({**item, "dispatch_attempt_started": bool(dispatch), "http_status": http.get("http_status"),
                             "status": terminal.get("status", "reserved_pending"), "error": terminal.get("error"),
                             "wire_mode": terminal.get("wire_mode", item.get("wire_mode", "responses_json")),
                             "provider_request_id": terminal.get("provider_request_id"),
                             "response_id": terminal.get("response_id"), "model": terminal.get("model"),
                             "provider_seconds": finished.get("elapsed_seconds"),
                             "budget_charge_units": float(terminal.get("budget_charge_units", item["reserved_units"])),
                             "estimated_fee_units": float(terminal["estimated_fee_units"])
                             if terminal.get("estimated_fee_units") is not None else None,
                             "gateway_ledger_verified": bool(terminal.get("gateway_ledger_verified")), **usage})
    if outbox and outbox.exists():
        for folder in sorted(outbox.glob("*")):
            request_path = folder / "request.json"
            request = optional(request_path)
            if request is None:
                continue
            terminal = optional(folder / "reconciled_provider_reply.json") or optional(folder / "provider_reply.json")
            if terminal and terminal["request_sha256"] != sha256_file(request_path):
                raise ValueError(f"outbox reply is bound to a different request: {folder}")
            accepted = optional(folder / "accepted_proposal.json")
            unavailable = optional(folder / "unavailable.json")
            jobs.append({"job_id": request["job_id"], "kind": request["kind"], "attempt": request["attempt"],
                         "seed": request["binding"]["seed"], "round": request["binding"]["round"],
                         "reply_status": terminal.get("status") if terminal else "awaiting_provider",
                         "qualified_plan": bool(accepted and accepted["valid"]),
                         "accepted_job_id": accepted.get("job_id") if accepted else None,
                         "diagnostics": json.dumps(unavailable, ensure_ascii=False) if unavailable else None})
    return attempts, jobs


def report_status(fits, seed_rows, pairs, details, attempts, jobs):
    complete = sum(row["L429_nrmse"] is not None for row in seed_rows)
    selected = [row for row in fits if row["selection_committed"]]
    mechanism = [row for row in details if row["arm"] == "C" and row["stage"] == "SELECTION_COMMITTED"]
    formal = [row for row in jobs if row["kind"] == "formal" and row["qualified_plan"]]
    paired = {}
    for arm, control in COMPARE:
        rows = [row for row in pairs if row["arm"] == arm and row["control"] == control and row["full_window"]]
        paired[f"{arm}_vs_{control}"] = {
            "paired_seeds": len(rows), "planned_seeds": len(SEEDS),
            "aulc_wins": sum(row["aulc_delta"] < 0 for row in rows),
            "mean_aulc_delta": float(np.mean([row["aulc_delta"] for row in rows])) if rows else None,
            "mean_L429_delta": float(np.mean([row["endpoint_nrmse_delta"] for row in rows])) if rows else None,
        }
    return {"status": "COMPLETE" if complete == 15 and len(selected) == 45 else "PARTIAL",
            "sealed_budget_points": len(fits), "planned_budget_points": 60,
            "complete_trajectories": complete, "planned_trajectories": 15,
            "sealed_batches": len(selected), "planned_batches": 45,
            "main_fits": sum(row["new_fit"] for row in fits), "main_fit_cap": 45,
            "gradient_banks": sum(row["new_gradient_bank"] for row in fits), "gradient_bank_cap": 30,
            "formal_accepted_proposals": len(formal), "formal_proposal_cap": 25,
            "dispatch_attempts_started": sum(row["dispatch_attempt_started"] for row in attempts),
            "provider_http_responses": sum(row["http_status"] is not None for row in attempts),
            "physical_reservations": len(attempts),
            "estimated_completed_fee_units": sum(row["estimated_fee_units"] or 0 for row in attempts),
            "deducted_or_reserved_units": sum(row["budget_charge_units"] for row in attempts),
            "gateway_settled_attempts_verified": sum(row["gateway_ledger_verified"] for row in attempts),
            "C_accepted_swap_count": sum(row["decision"] == "accepted" for row in mechanism),
            "C_scientific_proposals_reviewed": len(mechanism), "paired_full_windows": paired}


def plot(fits, details, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if fits:
        fig, axes = plt.subplots(1, len(SEEDS), figsize=(14, 3.7), sharey=True, layout="constrained")
        for seed, ax in zip(SEEDS, axes, strict=True):
            for arm, label in ARM_NAMES.items():
                points = {r["budget"]: r[SCORE] for r in fits if r["seed"] == seed and r["arm"] == arm}
                if points:
                    ax.plot(BUDGETS, [points.get(budget, np.nan) for budget in BUDGETS],
                            color=COLORS[arm], marker="o", label=label)
            ax.set(title=f"Seed {seed}", xticks=BUDGETS, xlabel="Labels")
            ax.grid(axis="y", alpha=.25)
        axes[0].set_ylabel("Development NRMSE")
        handles = {label: handle for ax in axes for handle, label in zip(*ax.get_legend_handles_labels(), strict=True)}
        if handles:
            fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncols=3)
        fig.savefig(output / "learning_curves.png", dpi=170)
        plt.close(fig)
    c_fits = [row for row in fits if row["arm"] == "C" and row["accepted_llm_swaps"] is not None]
    if not c_fits:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), layout="constrained")
    for seed in SEEDS:
        values = sorted((row for row in c_fits if row["seed"] == seed), key=lambda row: row["budget"])
        if not values:
            continue
        budgets = [row["budget"] for row in values]
        trace, = axes[0].plot(budgets, [row["accepted_llm_swaps"] for row in values], marker="o", label=str(seed))
        axes[1].plot(budgets, [100 * row["gain_loss_fraction"] for row in values], marker="o", color=trace.get_color())
    axes[0].set(ylabel="Accepted swaps per B32", yticks=(0, 2, 4, 6, 8), ylim=(-.4, 8.4))
    axes[0].legend(frameon=False, title="Seed", fontsize=8)
    axes[1].axhline(5, linestyle="--", color="#9b4e35", linewidth=1)
    axes[1].set(ylabel="Loss of IVR risk reduction (%)")
    for ax in axes[:2]:
        ax.set(xticks=BUDGETS[:-1], xlabel="Pre-selection labels")
        ax.grid(axis="y", alpha=.25)
    disposition = pd.Series([row["decision"] for row in details if row["arm"] == "C"
                             and row["stage"] == "SELECTION_COMMITTED"], dtype=str).value_counts().sort_values()
    axes[2].barh([name.replace("_", " ") for name in disposition.index], disposition.values, color=COLORS["C"])
    axes[2].set(xlabel="Proposed rows", title="Fusion decisions")
    fig.savefig(output / "fusion_mechanism.png", dpi=170)
    plt.close(fig)


def costs(fits, attempts):
    rows = []
    for arm in ARM_NAMES:
        steps = [row for row in fits if row["arm"] == arm]
        rows.append({"segment": arm, "main_fits": sum(row["new_fit"] for row in steps),
                     "gradient_banks": sum(row["new_gradient_bank"] for row in steps),
                     **{key: sum(row.get(key) or 0 for row in steps) for key in TIMES}})
    for group in ("qualification", "shared_R0", "B_API", "C_API"):
        def configured(row):
            return {"qualification": row["kind"] == "qualification",
                    "shared_R0": row["job_id"].startswith("d-formal-shared-"),
                    "B_API": row["job_id"].startswith("d-formal-B-"),
                    "C_API": row["job_id"].startswith("d-formal-C-")}[group]
        rows_for_group = [row for row in attempts if configured(row)]
        rows.append({"segment": group, "api_reservations": len(rows_for_group),
                     "dispatch_attempts_started": sum(row["dispatch_attempt_started"] for row in rows_for_group),
                     "api_wait_seconds": sum(row["provider_seconds"] or 0 for row in rows_for_group),
                     "estimated_fee_units": sum(row["estimated_fee_units"] or 0 for row in rows_for_group),
                     "budget_charge_units": sum(row["budget_charge_units"] for row in rows_for_group)})
    return rows


def save_table(output, name, rows, headers):
    table = pd.DataFrame(rows) if rows else pd.DataFrame(columns=headers)
    table.to_csv(output / f"{name}.csv", index=False)


def summarize(run, output, *, outbox=None, journal=None, metrics_only=False):
    output.mkdir(parents=True, exist_ok=True)
    fits, selected, details, conditions, batch_conditions, coverage = scan(run, metrics_only=metrics_only)
    matrix, seeds, pairs = curves(fits)
    attempts, jobs = api_rows(outbox or run / "outbox", journal)
    for row in fits:
        count = row["accepted_llm_swaps"]
        if count is not None:
            eligible = 32 - row["raw_ivr_llm_overlap"]
            row["accepted_fraction_of_B32"] = count / 32
            row["accepted_fraction_of_llm_proposals_outside_original_ivr"] = count / eligible if eligible else None
    tables = {
        "per_round": (fits, [*IDENTITY, SCORE]), "nrmse_matrix": (matrix, ["seed", "budget", *ARM_NAMES]),
        "seed_summary": (seeds, ["seed", "arm", "full_window_aulc", "L429_nrmse"]),
        "paired_differences": (pairs, ["seed", "arm", "control", "through_budget", "full_window", "aulc_delta"]),
        "condition_response": (conditions, [*IDENTITY, "axis", "endpoint", "difference_mae_ml"]),
        "paired_condition_response": (paired_conditions(conditions), [*IDENTITY, "control", "axis", "endpoint", "difference_mae_delta_ml"]),
        "batch_condition_pairs": (batch_conditions, [*IDENTITY, "axis", "batch_to_L_pairs", "batch_internal_pairs"]),
        "batch_coverage": (coverage, IDENTITY),
        "batch_overlap": (overlap(selected), ["seed", "budget", "arm", "other_arm", "common_rows"]),
        "scientific_candidates": (details, [*IDENTITY, "rank", "row_id", "reason", "decision"]),
        "api_attempts": (attempts, ["job_id", "status", "dispatch_attempt_started", "estimated_fee_units"]),
        "api_jobs": (jobs, ["job_id", "kind", "reply_status", "qualified_plan"]),
        "cost_by_arm_and_shared_requests": (costs(fits, attempts), ["segment"]),
    }
    for name, (rows, columns) in tables.items():
        save_table(output, name, rows, columns)
    result = report_status(fits, seeds, pairs, details, attempts, jobs)
    atomic_json(output / "summary.json", result)
    plot(fits, details, output)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Task D run root containing phase_D/rounds")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outbox", type=Path, help="Task D outbox, if separate from the run root")
    parser.add_argument("--journal", type=Path, help="Mac gateway journal, for actual dispatch and token records")
    parser.add_argument("--metrics-only", action="store_true", help="skip array diagnostics for receipt-only exports")
    args = parser.parse_args()
    summary = summarize(args.run, args.output, outbox=args.outbox, journal=args.journal, metrics_only=args.metrics_only)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
