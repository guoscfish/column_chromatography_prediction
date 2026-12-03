"""Stage-wise behavior, memory and descriptive case analysis of archived trajectories."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile
from time import perf_counter

import numpy as np
import pandas as pd

from src.qgeognn_al.artifacts import sha256_file
from .history import (
    BUDGETS, METHODS, PURE, SEEDS, STUDY, V2_EARLY, V3_REPORT, read_json, require, verify,
)

PHASES = ((333, 525), (525, 813), (813, 1005), (1005, 1485))
KEY = ["method", "seed", "active_labels"]
STATE = ["seed", "active_labels"]
SUFFIXES = {
    "EA_fraction": "EA", "V/ul": "sample", "Volume of loading solvent/ul": "solvent_volume",
    "loading solvent": "solvent_type", "Flow mL/min": "flow",
}
METRICS = [
    "distinct_molecules", "new_molecules", "labeled_molecule_fraction_after",
    "chemical_mean_reduction_fraction", "latent_mean_reduction_fraction",
    "latent_max_reduction_fraction", "latent_selected_nearest_L_mean",
    "qbc_pool_percentile", "gradient_ivr_pool_percentile", "quantile_span_pool_percentile",
    "actual_fl_singleton_percentile", "actual_to_fl_gain_ratio",
    "validation_nrmse_before", "validation_nrmse_gain",
    *[f"{short}_{kind}" for short in SUFFIXES.values() for kind in ("batch_internal_pairs", "batch_to_L_pairs")],
]
EXTERNAL_CONTENT = {
    157: {7, 16}, 887: {4, 8, 13, 32}, 2357: {11, 22, 23, 34},
    6101: {8, 13, 17, 18, 25, 32}, 12203: {5, 6, 12, 13, 25, 29, 30, 34},
}


def stage(budget):
    return next(f"L{left}–{right}" for left, right in PHASES if left <= budget < right)


def repair_audit(path):
    """Read the case-linked, already-audited first-answer comparison, including blocked starts."""
    rows = []
    for line in path.read_text().splitlines():
        cells = [x.strip() for x in line.strip("|").split("|")]
        if len(cells) != 7 or not re.fullmatch(r"[0-9]{2}", cells[0]) or not cells[1].isdigit():
            continue
        round_, labels = map(int, cells[:2])
        for seed, cell in zip(SEEDS, cells[2:], strict=True):
            path_code = re.match(r"^[ACFGPT][+T¹²]*", cell)
            incomplete = re.search(r"·([0-9]+)$", cell)
            require(path_code and incomplete, f"malformed repair receipt {seed}/{round_}")
            delta = re.search(r"ID−([0-9]+)/\+([0-9]+)", cell)
            rows.append({"seed": seed, "active_labels": labels, "round": round_,
                         "audited_accept_path": path_code[0], "incomplete_transport_attempts": int(incomplete[1]),
                         "externally_guided_content": round_ in EXTERNAL_CONTENT[seed],
                         "original_ids_removed": int(delta[1]) if delta else 0,
                         "final_ids_added": int(delta[2]) if delta else 0,
                         "first_vs_accepted_choice_multiset_changed": bool(delta),
                         "first_accepted_as_recorded": path_code[0] == "A",
                         "first_answer_audit_cell": cell})
    result = pd.DataFrame(rows)
    require(len(result) == 180 and result.externally_guided_content.sum() == 24
            and result.first_vs_accepted_choice_multiset_changed.sum() == 9,
            "repair audit table or version drift")
    return result


def archive_evidence(archive, accepted, fit_curve):
    """Verify snapshot/feedback bindings. Emit aggregates and hypothesis events only."""
    manifest = read_json(archive / "archive_manifest.json")
    accepted = accepted.set_index(STATE, verify_integrity=True)
    fit_curve = fit_curve.set_index(STATE, verify_integrity=True)
    rows, events, archive_bindings = [], [], {}
    feedback_memo, hypothesis_memo, change_memo = {}, {}, {}
    expected_names = {"transition.json", "selection.json", "memory.json", "authorized_feedback.json"}
    for chunk in sorted(manifest["fit_archives"], key=lambda x: (x["seed"], x["first_fit_round"])):
        file, seed = archive / chunk["file"], chunk["seed"]
        verify(file, chunk["sha256"])
        archive_bindings[chunk["file"]] = chunk["sha256"]
        with tarfile.open(file, "r|gz") as backup:
            blocks = {}
            for member in backup:
                parts = Path(member.name).parts
                if len(parts) == 3 and parts[-1] in expected_names:
                    require(member.isfile(), f"{member.name}: not an archived file")
                    blocks.setdefault(int(parts[1][1:]), {})[parts[-1]] = backup.extractfile(member).read()
        for after, raw in sorted(blocks.items()):
            before, round_ = after - 32, (after - 365) // 32
            key = (seed, before)
            require(set(raw) == expected_names, f"{key}: incomplete memory/selection archive")
            transition, plan, memory, feedback = (json.loads(raw[f"{name}.json"])
                                                  for name in ("transition", "selection", "memory", "authorized_feedback"))
            selected = accepted.loc[key]
            actual = json.loads(selected.ordered_ids)
            stored = memory["rounds"][str(round_)]
            feedback_records = feedback["records"]
            after_curve_row = fit_curve.loc[(seed, after)]
            access = feedback["label_store_audit"]
            require(memory["seed"] == feedback["seed"] == seed and stored["round"] == feedback["round"] == round_
                    and transition["checkpoint_sha256"] == after_curve_row.checkpoint_sha256
                    and sha256(raw["transition.json"]).hexdigest() == after_curve_row.transition_file_sha256
                    and sha256(raw["memory.json"]).hexdigest() == transition["memory_file_sha256"]
                    and sha256(raw["authorized_feedback.json"]).hexdigest() == transition["feedback_sha256"]
                    and stored["checkpoint_sha256"] == selected.source_checkpoint_sha256
                    and [item["sample_id"] for item in stored["selected"]] == actual
                    and [item["choice"] for item in stored["selected"]] == plan["choices"]
                    and [item["candidate_id"] for item in feedback_records] == actual
                    and feedback["selection_freeze_sha256"] == transition["selection_freeze_sha256"]
                    and access["roles"] == "u0" and access["requested_rows"] == 32 and access["acquisitions_frozen"],
                    f"{key}: unbound memory or feedback or unexpected truth scope")
            old_hypotheses = hypothesis_memo.get(seed, {})
            previous_changes = change_memo.get(seed, set())
            old_feedback = feedback_memo.get(seed, set())
            references = [ref for choice in stored["selected"] for ref in choice["reference_sample_ids"]]
            refs_latest = sum(ref in old_feedback for ref in references)
            links = [choice["hypothesis_id"] for choice in plan["choices"] if choice.get("hypothesis_id")]
            changes = {event["hypothesis_id"] for event in plan["hypothesis_updates"]}
            ledger = {ident: max(versions, key=lambda x: x["version"])
                      for ident, versions in memory["hypotheses"].items()}
            require(changes <= ledger.keys(), f"{key}: accepted hypothesis missing from memory")
            for event in plan["hypothesis_updates"]:
                ident = event["hypothesis_id"]
                recorded = ledger[ident]
                prior = old_hypotheses.get(ident)
                events.append({"seed": seed, "round": round_, "active_labels": before,
                               "hypothesis_id": ident, "operation": event["operation"],
                               "status_before": prior["status"] if prior else None,
                               "status_after": recorded["status"], "version_after": recorded["version"],
                               "chosen_links_this_batch": links.count(ident),
                               "supporting_observed_links": len(event.get("supporting_observed_ids") or []),
                               "contradicting_observed_links": len(event.get("contradicting_observed_ids") or []),
                               "current_claim": recorded["current_claim"], "revision_reason": recorded["revision_reason"]})
            hypothesis_memo[seed] = ledger
            change_memo[seed] = changes
            feedback_memo[seed] = set(actual)
            rows.append({
                "seed": seed, "active_labels": before, "hypothesis_updates": len(plan["hypothesis_updates"]),
                "hypothesis_creates": sum(event["operation"] == "create" for event in plan["hypothesis_updates"]),
                "hypothesis_revises": sum(event["operation"] == "revise" for event in plan["hypothesis_updates"]),
                "hypothesis_changes_in_status": sum(ident in old_hypotheses and
                                                     ledger[ident]["status"] != old_hypotheses[ident]["status"]
                                                     for ident in changes),
                "memory_versions": sum(len(versions) for versions in memory["hypotheses"].values()),
                "choices_linked_to_hypothesis": len(links),
                "choices_linked_to_existing_hypothesis": sum(ident in old_hypotheses for ident in links),
                "choices_linked_to_previous_round_updated_hypothesis": sum(ident in previous_changes for ident in links),
                "references_count": len(references), "references_to_previous_observed_batch": refs_latest,
                "choices_referencing_previous_observed_batch": sum(bool(old_feedback.intersection(item["reference_sample_ids"]))
                                                                  for item in stored["selected"]),
                "per_batch_V1_mae_before_measurement_ml": float(np.mean([abs(row["error_V1_ml"]) for row in feedback_records])),
                "per_batch_V2_mae_before_measurement_ml": float(np.mean([abs(row["error_V2_ml"]) for row in feedback_records])),
                "feedback_interpretation": plan["feedback_interpretation"],
                "batch_strategy": plan["batch_strategy"],
                "memory_sha256": transition["memory_file_sha256"], "feedback_sha256": transition["feedback_sha256"],
            })
    result = pd.DataFrame(rows)
    require(len(result) == 180 and not result.duplicated(STATE).any(), "incomplete archived memory chain")
    return result, pd.DataFrame(events), archive_bindings


def equal_seed_summary(rows, metrics):
    per_seed = rows.groupby(["stage", "method", "seed"], sort=False)[metrics].mean().reset_index()
    mean = per_seed.groupby(["stage", "method"], sort=False)[metrics].mean().reset_index()
    n = rows.groupby(["stage", "method"], sort=False)[metrics].count().reset_index()
    return per_seed, mean.merge(n, on=["stage", "method"], suffixes=("", "__n"))


def controlled_cases(pure):
    """Rank within seed × stage after descriptive adjustment; report signs and overlap separately."""
    outcome = pure.validation_nrmse_gain.to_numpy()
    start = pure.validation_nrmse_before.to_numpy()
    indicators = pd.get_dummies(pure[["seed", "stage", "post_acquisition_fit_device"]].astype(str), drop_first=True)
    design = np.column_stack((np.ones(len(pure)), start, ((pure.active_labels - 333) / 32).to_numpy(),
                              pure.hardware_class_changed.to_numpy().astype(int), indicators.to_numpy(float)))
    prediction = np.empty(len(pure))
    # Held out contiguous blocks within seeds to limit direct reuse of neighboring measurements.
    blocks = pure.seed.astype(str) + ":" + ((pure.active_labels - 333) // 96).astype(str)
    for block in blocks.unique():
        hold = blocks.eq(block).to_numpy()
        coeff, *_ = np.linalg.lstsq(design[~hold], outcome[~hold], rcond=None)
        prediction[hold] = design[hold] @ coeff
    pure = pure.assign(adjusted_gain_residual=outcome - prediction)
    pure["adjusted_gain_within_seed_stage_rank"] = pure.groupby(["seed", "stage"]).adjusted_gain_residual.rank(pct=True)
    overlap = pure[["actual_to_fl_overlap", "actual_to_core_overlap"]].max(axis=1)
    aligned = overlap >= 8
    divergent = (overlap <= 4) & pure.actual_to_fl_gain_ratio.le(.7)
    stable_hardware = ~pure.hardware_class_changed
    b = divergent & stable_hardware & pure.validation_nrmse_gain.gt(0) & pure.adjusted_gain_within_seed_stage_rank.ge(.75)
    c = divergent & stable_hardware & pure.validation_nrmse_gain.lt(0) & pure.adjusted_gain_within_seed_stage_rank.le(.25)
    pure["case_class"] = np.select([aligned, b, c], ["A", "B", "C"], default="unclassified")
    pure["max_same_state_overlap"] = overlap
    pure["case_candidate_low_overlap_and_gain_ratio"] = divergent
    return pure


def phase_learning(curves, local):
    errors, response = [], []
    for left, right in PHASES:
        for method in METHODS:
            for seed in SEEDS:
                index = (method, seed)
                a, b = (curves.loc[(*index, mark)] for mark in (left, right))
                ident = {"stage": stage(left), "method": method, "seed": seed, "start": left, "end": right}
                errors.append({**ident, **{f"{metric}_{suffix}": row[metric]
                                         for suffix, row in (("before", a), ("after", b))
                                         for metric in ("combined_normalized_rmse", "V1_rmse", "V2_rmse", "V1_mae", "V2_mae")}})
                subset = local[local.method.eq(method) & local.seed.eq(seed)]
                measures = ["difference_mae_ml", "sign_accuracy_0p1ml", "near_flat_prediction_fraction",
                            "mean_abs_predicted_over_mean_abs_actual"]
                for (axis, endpoint), block in subset[subset.active_labels.isin((left, right))].groupby(["axis", "endpoint"]):
                    values = block.set_index("active_labels")[measures]
                    if set(values.index) == {left, right}:
                        response.append({**ident, "axis": axis, "endpoint": endpoint,
                                         "strict_level_pairs": int(block.strict_level_pairs.iloc[0]),
                                         **{f"{metric}_{suffix}": values.at[bound, metric]
                                            for suffix, bound in (("before", left), ("after", right)) for metric in measures}})
    return pd.DataFrame(errors), pd.DataFrame(response)


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    behavior = STUDY / "behavior"
    source_receipt = read_json(behavior / "receipt.json")
    inputs = {}
    for name in ("accepted_batch_ids.csv", "round_behavior.csv", "strict_condition_pairs.csv", "purellm_fit_provenance.csv"):
        verify(behavior / name, source_receipt["artifacts_sha256"][name])
        inputs[name] = source_receipt["artifacts_sha256"][name]
    accepted, rounds, conditions, fits = (pd.read_csv(behavior / n) for n in inputs)
    require(len(rounds) == 1260 and not rounds.duplicated(KEY).any()
            and len(conditions) == 6300 and not conditions.duplicated(KEY + ["axis"]).any(),
            "incomplete audited batch cohort")
    conditions["axis"] = conditions["axis"].map(SUFFIXES)
    conditions = conditions.pivot(index=KEY, columns="axis", values=["batch_internal_pairs", "batch_to_L_pairs"])
    conditions.columns = [f"{axis}_{metric}" for metric, axis in conditions.columns]
    rounds = rounds.merge(conditions.reset_index(), on=KEY, validate="one_to_one")
    rounds["stage"] = rounds.active_labels.map(stage)
    checksums = {name.strip("*"): digest for digest, name in
                 (line.split(maxsplit=1) for line in (args.archive / "SHA256SUMS").read_text().splitlines())}
    for name in ("learning_curves.csv", "archive_manifest.json"):
        verify(args.archive / name, checksums[name])
    archived_curves = pd.read_csv(args.archive / "learning_curves.csv")
    v3_receipt = read_json(V3_REPORT / "report_receipt.json")
    for name in ("per_round.csv", "mechanisms/validation_local_response.csv"):
        verify(V3_REPORT / name, v3_receipt["artifacts_sha256"][name])
    curves = pd.concat([
        pd.read_csv(V3_REPORT / "per_round.csv"),
        archived_curves.assign(method=PURE).rename(columns={
            "validation_nrmse_combined": "combined_normalized_rmse", "validation_rmse_v1": "V1_rmse",
            "validation_rmse_v2": "V2_rmse", "validation_mae_v1": "V1_mae", "validation_mae_v2": "V2_mae",
        }),
    ]).set_index(KEY, verify_integrity=True)
    audit_path = STUDY.parents[2] / "reports/PURELLM_A7_EXTERNAL_INTERVENTION_AUDIT_20261130.md"
    repairs = repair_audit(audit_path)
    memory, events, archive_bindings = archive_evidence(args.archive, accepted[accepted.method.eq(PURE)], archived_curves)
    replay_paths, locals_paths, receipts = [], [], []
    for seed in SEEDS:
        receipt = read_json(args.replays / f"replay_receipt_{seed}.json")
        receipts.append(receipt)
        require(receipt["latent_states"] == 36 == len(BUDGETS[:-1])
                and receipt["development_prediction_states"] == 37
                and all(receipt[key] == 0 for key in ("original_test_truth_accesses",
                                                      "hidden_candidate_truth_accesses", "gpu_fits", "paid_api_calls")),
                "CPU replay coverage or truth scope differs from contract")
        for name, digest in receipt["artifacts_sha256"].items():
            verify(args.replays / name, digest)
        replay_paths.append(args.replays / f"same_state_{seed}.csv")
        locals_paths.append(args.replays / f"validation_local_response_{seed}.csv")
    replay = pd.concat(map(pd.read_csv, replay_paths), ignore_index=True)
    pure = (rounds.loc[rounds.method.eq(PURE)].merge(replay, on=STATE, validate="one_to_one")
            .merge(repairs, on=STATE, validate="one_to_one").merge(memory, on=STATE, validate="one_to_one")
            .merge(fits[STATE + ["fit_device"]].rename(columns={"fit_device": "pre_acquisition_fit_device"}),
                   on=STATE, validate="one_to_one"))
    pure["hardware_class_changed"] = (pure.active_labels.gt(333)
                                      & pure.pre_acquisition_fit_device.ne(pure.post_acquisition_fit_device))
    pure = controlled_cases(pure)
    pure = pure.sort_values(["seed", "active_labels"])
    for endpoint in ("V1", "V2"):
        pure[f"previous_batch_{endpoint}_mae_ml"] = pure.groupby("seed")[f"per_batch_{endpoint}_mae_before_measurement_ml"].shift()
    rounds = pd.concat([rounds[~rounds.method.eq(PURE)], pure], ignore_index=True)
    per_seed, stage_means = equal_seed_summary(rounds, METRICS)
    last_coverage = (rounds.sort_values("active_labels").groupby(["stage", "method", "seed"], sort=False)
                     .agg(new_molecules_in_stage=("new_molecules", "sum"),
                          molecule_fraction_at_end=("labeled_molecule_fraction_after", "last")).reset_index())
    per_seed = per_seed.merge(last_coverage, on=["stage", "method", "seed"], validate="one_to_one")
    coverage_means = last_coverage.groupby(["stage", "method"], sort=False)[
        ["new_molecules_in_stage", "molecule_fraction_at_end"]].mean().reset_index()
    stage_means = stage_means.merge(coverage_means, on=["stage", "method"], validate="one_to_one")
    repair_strata = (pure.groupby(["stage", "audited_accept_path"], sort=False)
                     .agg(rounds=("seed", "size"), seed_units=("seed", "nunique"),
                          geometry_overlap_mean=("max_same_state_overlap", "mean"),
                          actual_nrmse_gain_mean=("validation_nrmse_gain", "mean"),
                          adjusted_gain_residual_mean=("adjusted_gain_residual", "mean"),
                          candidate_multiset_changed=("first_vs_accepted_choice_multiset_changed", "sum"),
                          externally_guided=("externally_guided_content", "sum"),
                          incomplete_transports=("incomplete_transport_attempts", "sum")).reset_index())
    local_v3 = pd.read_csv(V3_REPORT / "mechanisms/validation_local_response.csv").assign(source="sealed V3")
    early_audit = read_json(V2_EARLY / "local_response/local_response_audit.json")
    early_file = V2_EARLY / "local_response/validation_local_response.csv"
    require(early_audit["test_truth_access_count"] == 0, "early local response archive accessed test truth")
    verify(early_file, early_audit["response_sha256"])
    local_early = (pd.read_csv(early_file).rename(columns={"budget": "active_labels"})
                   .query("active_labels < 429 and method in @METHODS").assign(source="sealed Stage A"))
    local_pure = pd.concat(map(pd.read_csv, locals_paths), ignore_index=True).assign(method=PURE)
    local = pd.concat([local_early, local_v3, local_pure], ignore_index=True)
    require(not local.duplicated(KEY + ["axis", "endpoint"]).any(), "overlapping validation response windows")
    errors, phase_response = phase_learning(curves, local)
    artifacts = {}
    for label, frame in (
        ("batch_mechanisms", rounds[KEY + ["stage"] + METRICS]),
        ("stage_by_seed", per_seed), ("stage_equal_seed_means", stage_means),
        ("purellm_same_state_replay", replay), ("purellm_memory_feedback_repair", pure),
        ("hypothesis_events", events), ("repair_by_stage_path", repair_strata), ("validation_local_response", local),
        ("phase_validation_endpoints", errors), ("phase_local_response", phase_response),
    ):
        output = args.out / f"{label}.csv"
        frame.to_csv(output, index=False)
        artifacts[label] = sha256_file(output)
    receipt = {"historical_batches": len(rounds), "independent_seed_units": len(SEEDS),
               "source_input_sha256": inputs | {"intervention_audit": sha256_file(audit_path)},
               "archives_sha256": archive_bindings, "purellm_cpu_replay": receipts,
                "analysis_wall_seconds": perf_counter() - start, "artifacts_sha256": artifacts,
               "additional_cpu_validation": "two input archive provenance dry runs and one partial classification check",
               "original_test_truth_accesses": 0, "hidden_candidate_truth_accesses": 0, "gpu_fits": 0,
               "paid_api_calls": 0}
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
