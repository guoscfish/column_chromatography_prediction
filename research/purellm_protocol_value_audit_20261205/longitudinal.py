"""Reproduce the five-round validation and accepted-batch audit from frozen records."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import gzip
import json
from pathlib import Path
import subprocess
import tarfile
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.resources import SOURCE_DATA
from studies.active_learning.numerical_al_v4_method_improvement_20261202.history import (
    ARCHIVE_COMMIT, SEEDS, SPLITS, V2_EARLY, V3, count_pairs, coverage_values,
    features, fixed_chemical_matrix, formal_partition, require, sha256_file, strict_pair_index,
)
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.identity_codec import IdentityCodec
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
NEW = ROOT / "reports/purellm_a7_baseline_rerun_20261202"
OLD = "reports/purellm_a7_final_20261130"
V4 = ROOT / "studies/active_learning/numerical_al_v4_method_improvement_20261202"
BUDGETS = tuple(range(333, 494, 32))
QUANTILES = [f"V{i}_q{q}" for i in (1, 2) for q in (10, 50, 90)]
AXES = ("EA_fraction", "V/ul", "Volume of loading solvent/ul", "loading solvent", "Flow mL/min")
METRICS = {"nrmse": "combined_normalized_rmse"}
METRICS.update({f"{axis.lower()}_{metric}": f"{axis}_{metric}"
                for axis in ("V1", "V2") for metric in ("rmse", "mae", "r2")})


def git_blob(path):
    return subprocess.check_output(["git", "show", f"{ARCHIVE_COMMIT}:{OLD}/{path}"], cwd=ROOT)


def json_lines(data):
    return [json.loads(row) for row in data.splitlines() if row.strip()]


def extract(archive, name, expected=None):
    raw = archive.extractfile(name).read()
    require(expected is None or sha256(raw).hexdigest() == expected, f"archive member hash: {name}")
    return raw


def csv_predictions(raw, ordered_u):
    data = pd.read_csv(BytesIO(raw), compression="gzip", usecols=["sample_id", *QUANTILES])
    require(data.sample_id.tolist() == list(ordered_u), "pool prediction order")
    values = data[QUANTILES].to_numpy().reshape(-1, 2, 3)
    require(np.isfinite(values).all(), "nonfinite predictions")
    return values


def curve_row(seed, run, budget, score, checkpoint, validation_hash, device):
    return {"seed": seed, "run": run, "budget": budget, "checkpoint_sha256": checkpoint,
            "validation_ids_sha256": validation_hash, "fit_device": device,
            **{key: float(score[value]) for key, value in METRICS.items()}}


def old_attempts(seed, hashes):
    records = {}
    for name in (f"responses_{seed}.jsonl.gz", f"attempts_without_complete_response_{seed}.jsonl.gz"):
        path = "replies/" + name
        raw = git_blob(path)
        require(sha256(raw).hexdigest() == hashes[path], path)
        for row in json_lines(gzip.decompress(raw)):
            if row["round"] >= 5:
                continue
            result = row["bridge_result"]
            progress = row.get("provider_progress") or {}
            usage = progress.get("usage") or (result.get("raw_response") or {}).get("usage") or {}
            require(row["attempt_id"] not in records, f"duplicate attempt: {seed}")
            records[row["attempt_id"]] = {"seed": seed, "round": row["round"], "run": "old",
                                          "logical_index": row["logical_index"], "provider": row["provider"],
                                          "dispatch": result.get("provider_dispatched"),
                                          "status": row["body_state"], "elapsed_seconds": result.get("elapsed_seconds"),
                                          "reported_input_tokens": usage.get("input_tokens"),
                                          "reported_output_tokens": usage.get("output_tokens"),
                                          "quota": None}
    return records


def new_attempts():
    path = NEW / "astra_xhigh_l493/requests_and_replies.jsonl.gz"
    records = json_lines(gzip.decompress(path.read_bytes()))
    summaries, packets = [], {}
    for row in records:
        require(digest(row["payload"]) == row["payload_sha256"], "new payload hash")
        key = row["seed"], row["round"]
        if row["logical_index"] == 0:
            messages = row["payload"]["input"]
            packets[key] = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
        usage = row["reply"]["usage"]
        summaries.append({"seed": key[0], "round": key[1], "run": "new", "logical_index": row["logical_index"],
                          "provider": "tremend", "dispatch": True, "status": row["status"],
                          "elapsed_seconds": row["elapsed_seconds"], "reported_input_tokens": usage["input_tokens"],
                          "reported_output_tokens": usage["output_tokens"], "quota": row["metering"]["quota"],
                          "billed_input_tokens": row["metering"]["billed_input_tokens"],
                          "billed_output_tokens": row["metering"]["billed_output_tokens"]})
    require(len(records) == 26 and len(packets) == 25, "new wire census")
    return summaries, packets


def old_curves_rows(hashes):
    raw = git_blob("learning_curves.csv")
    require(sha256(raw).hexdigest() == hashes["learning_curves.csv"], "old curves")
    return pd.read_csv(BytesIO(raw)).set_index(["seed", "active_labels"]).to_dict("index")


def old_metrics(row):
    metrics = {"combined_normalized_rmse": row["validation_nrmse_combined"]}
    for endpoint in ("V1", "V2"):
        for metric in ("rmse", "mae", "r2"):
            metrics[f"{endpoint}_{metric}"] = row[f"validation_{metric}_{endpoint.lower()}"]
    return metrics


def feedback_index(raw, chosen, checkpoint, seed, round_index):
    require(raw["checkpoint_sha256"] == checkpoint and raw["round"] == round_index and raw["seed"] == seed,
            "feedback checkpoint/round")
    rows = {r["candidate_id"]: r for r in raw["records"]}
    require(set(rows) == set(chosen) and len(rows) == len(raw["records"]) == 32, "feedback on frozen B32")
    return rows


def risk_signals(predictions, selection_positions, scale):
    q50 = predictions[:, :, 1]
    width = np.abs(predictions[:, :, 2] - predictions[:, :, 0])
    crossed = (predictions[:, :, 2] < predictions[:, :, 0]).any(axis=1)
    values = {"span_mean_percentile": float((rankdata((width / scale).mean(axis=1)) /
                                             len(width))[selection_positions].mean()),
              "crossed_pool_fraction": float(crossed.mean()), "crossed_selected": int(crossed[selection_positions].sum())}
    for subset, signals in (("center", q50), ("span", width)):
        for i in (0, 1):
            cutoff = float(np.quantile(signals[:, i], .90))
            high = signals[:, i] >= cutoff
            values[f"V{i + 1}_{subset}_P90_cutoff_ml"] = cutoff
            values[f"V{i + 1}_{subset}_P90_pool"] = int(high.sum())
            values[f"V{i + 1}_{subset}_P90_selected"] = int(high[selection_positions].sum())
    return values


def match_feedback(previous, physical, molecules, pos, selected, pool, scale):
    if previous is None:
        return {}, []
    err = np.array([[abs(r[f"error_V{i}_ml"]) for i in (1, 2)] for r in previous.values()])
    risk = (err / scale).max(axis=1)
    top = set(sorted(range(len(risk)), key=lambda i: (-risk[i], list(previous)[i]))[:8])
    available, taken = set(pool), set(selected)
    site_pairs = {axis: {} for axis in AXES}
    for axis, pairs in physical.items():
        for left, right in pairs:
            site_pairs[axis].setdefault(left, set()).add(right)
            site_pairs[axis].setdefault(right, set()).add(left)
    rows = []
    for index, sample_id in enumerate(previous):
        anchor = pos[sample_id]
        possible = {axis: site_pairs[axis].get(anchor, set()) & available for axis in AXES}
        rows.append({"prior_sample_id": sample_id, "high_prior_residual": index in top,
                     "prior_abs_V1_ml": err[index, 0], "prior_abs_V2_ml": err[index, 1],
                     "prior_max_standardized_abs_residual": risk[index],
                     "next_same_molecule_points": int(np.sum(molecules[selected] == molecules[anchor])),
                     "strict_opportunities": len(set().union(*possible.values())),
                     "strict_next_points": len(set().union(*possible.values()) & taken),
                     **{f"strict_next_{axis}": len(indices & taken) for axis, indices in possible.items()}})
    result = {}
    for name, subset in (("top8", [row for row in rows if row["high_prior_residual"]]),
                         ("other24", [row for row in rows if not row["high_prior_residual"]])):
        result[f"{name}_anchors_with_strict_opportunity"] = sum(row["strict_opportunities"] > 0 for row in subset)
        result[f"{name}_anchors_with_strict_next"] = sum(row["strict_next_points"] > 0 for row in subset)
        result[f"{name}_anchors_with_same_molecule_next"] = sum(row["next_same_molecule_points"] > 0 for row in subset)
    result["previous_feedback_V1_mae_ml"], result["previous_feedback_V2_mae_ml"] = err.mean(axis=0)
    return result, rows


def paired_outputs(curves, v4_comparator, output):
    pairs = curves.pivot(index=["seed", "budget"], columns="run", values=[*METRICS, "fit_device"])
    pairs.columns = [f"{field}_{run}" for field, run in pairs.columns]
    for key in METRICS:
        pairs[f"{key}_new_minus_old"] = pairs[f"{key}_new"].astype(float) - pairs[f"{key}_old"].astype(float)
    pairs.reset_index().to_csv(output / "learning_paired_by_budget.csv", index=False)

    summary, phase_d = [], []
    anchor = v4_comparator.query("phase == 'D'").set_index(["seed", "budget"])
    for seed in SEEDS:
        table = pairs.loc[seed]
        row = {"seed": seed}
        for run in ("old", "new"):
            scores = table[f"nrmse_{run}"].to_numpy(float)
            row.update({f"{run}_L333": scores[0], f"{run}_L493": scores[-1],
                        f"{run}_gain": scores[0] - scores[-1],
                        f"{run}_AULC": float(np.trapezoid(scores, BUDGETS) / 160),
                        f"{run}_worsening_batches": int((np.diff(scores) > 0).sum())})
        row.update({f"delta_{metric}": row[f"new_{metric}"] - row[f"old_{metric}"]
                    for metric in ("L493", "AULC")})
        summary.append(row)

        replay = anchor.loc[(seed, 365)]
        before = curves.query("seed == @seed and run == 'old' and budget == 333").iloc[0]
        require(anchor.loc[(seed, 333), "checkpoint_sha256"] == before.checkpoint_sha256, "Phase D shared anchor")
        phase_d.append({"seed": seed, "old_RTX3090_L365": table.loc[365, "nrmse_old"],
                        "old_V4_A100_L365": replay.combined_normalized_rmse,
                        "new_A100_L365": table.loc[365, "nrmse_new"],
                        "new_minus_old_V4_A100_L365": table.loc[365, "nrmse_new"] - replay.combined_normalized_rmse,
                        "V4_A100_uuid": replay.gpu_uuid, "old_A100_checkpoint_sha256": replay.checkpoint_sha256})
    pd.DataFrame(summary).to_csv(output / "learning_summary_by_seed.csv", index=False)
    pd.DataFrame(phase_d).to_csv(output / "learning_phase_d_bridge.csv", index=False)


def plot_learning(curves, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figures, axes = plt.subplots(2, 3, figsize=(12.5, 6.6), sharex=True, sharey=True, layout="constrained")
    colors = {"old": "#225880", "new": "#b74c27"}
    means = curves.groupby(["run", "budget"], as_index=False).nrmse.mean()
    for panel, seed in zip(axes.flat, (*SEEDS, None), strict=True):
        base = curves.loc[curves.seed.eq(seed)] if seed is not None else means
        for run, group in base.groupby("run"):
            panel.plot(group.budget, group.nrmse, marker="o", ms=4, lw=2,
                       c=colors[run], label={"old": "Historical A7/M2", "new": "Dec 2 Astra/xhigh"}[run])
        panel.set_title(f"Seed {seed}" if seed is not None else "Five-seed mean", loc="left")
        panel.grid(axis="y", alpha=.23)
        panel.set_xticks(BUDGETS)
    axes[1, 2].legend(loc="upper right", frameon=False, fontsize=9)
    figures.suptitle("PureLLM paired development learning curves", fontsize=16, x=.01, ha="left")
    figures.supxlabel("Active labels")
    figures.supylabel("Combined development NRMSE")
    figures.savefig(output / "learning_curves.png", dpi=190)
    plt.close(figures)


def main(output):
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    manifest_raw = git_blob("SHA256SUMS")
    old_hashes = {line.split()[1].lstrip("*"): line.split()[0] for line in manifest_raw.decode().splitlines()}
    old_scores = old_curves_rows(old_hashes)
    new_tar_path = NEW / "platform/astra_xhigh_l493.tar.gz"
    new_hashes = pd.read_csv(NEW / "platform/astra_xhigh_l493_sha256.csv", index_col="path").archive_sha256.to_dict()
    attempts, packets = new_attempts()
    old_context_path = V4 / "longitudinal/purellm_memory_feedback_repair.csv"
    old_context = pd.read_csv(old_context_path).set_index(["seed", "round"])
    require(sha256_file(SOURCE_DATA) == json.loads((V3 / "FROZEN_CONFIG.json").read_text())["source_data_sha256"],
            "feature view source checksum")
    frame = features()
    curves, batches, feedback_rows, choices, input_hashes = [], [], [], [], {}
    with tarfile.open(new_tar_path) as new_archive:
        for seed in SEEDS:
            partition = formal_partition(seed)
            split_hash = sha256_file(SPLITS / f"row_seed_{seed}.csv")
            l0 = partition.loc[partition.role.eq("l0"), "canonical_index"].to_numpy(int)
            u0 = partition.loc[partition.role.eq("u0"), "canonical_index"].to_numpy(int)
            val = partition.loc[partition.role.eq("validation"), "sample_id"]
            outer = frame.iloc[np.r_[l0, u0]].reset_index(drop=True)
            ids = outer.sample_id.to_numpy()
            molecules = outer.canonical_smiles.to_numpy()
            pos = dict(zip(ids, range(len(ids)), strict=True))
            codec = IdentityCodec.from_pool(dict(zip(ids, molecules, strict=True)))
            physical = strict_pair_index(outer)
            chemical = fixed_chemical_matrix(frame, l0, u0)
            attempts.extend(old_attempts(seed, old_hashes).values())
            path = f"archives/seed_{seed}_fits_00-12.tar.gz"
            old_bytes = git_blob(path)
            input_hashes[f"{ARCHIVE_COMMIT}:{OLD}/{path}"] = sha256(old_bytes).hexdigest()
            require(input_hashes[f"{ARCHIVE_COMMIT}:{OLD}/{path}"] == old_hashes[path], "old fit archive")
            select_path = f"selections/seed_{seed}_accepted_rounds.jsonl"
            raw = git_blob(select_path)
            require(sha256(raw).hexdigest() == old_hashes[select_path], "old selection export")
            old_selections = json_lines(raw)[:5]

            def new_load(path):
                name = f"astra_xhigh_l493/seed_{seed}/{path}"
                return extract(new_archive, name, new_hashes[name])

            init_receipt = json.loads(new_load("initial/anchor/initial_state_receipt.json"))
            init_metrics = json.loads(new_load("initial/anchor/validation_metrics.json"))
            init_pred_raw = new_load("initial/anchor/predictions.csv.gz")
            init_pred = csv_predictions(init_pred_raw, ids[333:])
            require(sha256(init_pred_raw).hexdigest() == init_receipt["prediction_sha256"], "initial predictions")
            require(init_receipt["checkpoint_sha256"] == init_metrics["checkpoint_sha256"]
                    == old_scores[seed, 333]["checkpoint_sha256"]
                    and init_receipt["ordered_U_ids_sha256"] == stable_hash(ids[333:].tolist()), "common L333")
            require(np.isclose(init_metrics["combined_normalized_rmse"],
                               old_scores[seed, 333]["validation_nrmse_combined"], rtol=0, atol=1e-6), "L333 scores")
            source = V2_EARLY / f"windows/gradient_ivr32-{seed}/round_00/round_receipt.json"
            config = json.loads(source.read_text())
            scale = np.array([config["fit"]["input"]["endpoint_scales"][axis] for axis in ("V1", "V2")])
            for run in ("old", "new"):
                selected_union, labeled, pool = set(), np.arange(333), np.arange(333, len(ids))
                previous, pred = None, init_pred
                fit_before = curve_row(seed, run, 333, init_metrics if run == "new" else
                                       old_metrics(old_scores[seed, 333]), init_receipt["checkpoint_sha256"],
                                       ids_hash(val), "shared L333")
                curves.append(fit_before)
                with tarfile.open(fileobj=BytesIO(old_bytes)) if run == "old" else tarfile.open(new_tar_path) as archive:
                    for r, budget in enumerate(BUDGETS[:-1]):
                        following = budget + 32
                        if run == "old":
                            prefix = f"seed_{seed}/L{following}/"
                            fit_prefix = prefix + "fit/"
                            freeze_name = prefix + "batch_freeze.json"
                            metric_name = fit_prefix + "validation_metrics.json"
                            pred_name = fit_prefix + "predictions.csv.gz"
                            record = old_selections[r]
                            context = old_context.loc[seed, r]
                            origin = record["provenance"]
                            ordered = [c["frozen_candidate_id"] for c in record["ordered_choices"]]
                            old_score = old_scores[seed, following]
                            raw_freeze = extract(archive, freeze_name, origin["freeze_sha256"])
                            selection = json.loads(extract(archive, prefix + "selection.json", origin["selection_sha256"]))
                            trace = {k: context[k] for k in ("hypothesis_updates", "audited_accept_path",
                                                            "externally_guided_content", "incomplete_transport_attempts",
                                                            "first_vs_accepted_choice_multiset_changed",
                                                            "choices_referencing_previous_observed_batch",
                                                            "references_to_previous_observed_batch",
                                                            "choices_linked_to_hypothesis")}
                            trace["recorded_first_legal"] = record["first_recorded_decision"] == "legal"
                            trace["earliest_audited_first_legal"] = trace["audited_accept_path"] == "A"
                            split = origin["split_sha256"]
                            checkpoint = origin["previous_checkpoint_sha256"]
                            expected_metric = old_score["metrics_source_sha256"]
                            expected_pred = old_score["prediction_sha256"]
                            expected_trans = old_score["transition_file_sha256"]
                        else:
                            base = f"astra_xhigh_l493/seed_{seed}/round_{r:02d}/"
                            prefix = f"astra_xhigh_l493/seed_{seed}/round_{r+1:02d}/"
                            fit_prefix = prefix + "fit_000/"
                            freeze_name = base + "batch_freeze.json"
                            metric_name = fit_prefix + "validation_metrics.json"
                            pred_name = fit_prefix + "predictions.csv.gz"
                            raw_freeze = extract(archive, freeze_name, new_hashes[freeze_name])
                            freeze = json.loads(raw_freeze)
                            selection = json.loads(extract(archive, base + "selection.json", freeze["selection_file_sha256"]))
                            ordered = freeze["batch_ids"]
                            packet = packets[seed, r]
                            recent = set(packet["memory"]["latest_feedback_ids"])
                            require({codec.all_row_ids[item] for item in recent} == set(previous or []), "wire feedback IDs")
                            first = json.loads(extract(archive, base + "turn_00/decision.json",
                                                       new_hashes[base + "turn_00/decision.json"]))["state"] == "legal"
                            recent_counts = [sum(ref["reference_id"] in recent for ref in c["references"])
                                             for c in selection["choices"]]
                            trace = {"hypothesis_updates": len(selection["hypothesis_updates"]),
                                     "audited_accept_path": "A" if first else "C", "externally_guided_content": False,
                                     "incomplete_transport_attempts": 0,
                                     "first_vs_accepted_choice_multiset_changed": not first,
                                     "choices_referencing_previous_observed_batch": sum(c > 0 for c in recent_counts),
                                     "references_to_previous_observed_batch": sum(recent_counts),
                                     "choices_linked_to_hypothesis": sum(bool(c["hypothesis_id"])
                                                                          for c in selection["choices"]),
                                     "recorded_first_legal": first, "earliest_audited_first_legal": first}
                            recorded = freeze["binding"]
                            split, checkpoint = recorded["split_sha256"], recorded["checkpoint_sha256"]
                            expected_metric, expected_pred = new_hashes[metric_name], new_hashes[pred_name]
                            expected_trans = new_hashes[prefix + "transition.json"]

                        freeze = json.loads(raw_freeze)
                        require(ordered == freeze["batch_ids"]
                                == [codec.all_row_ids[c["candidate_id"]] for c in selection["choices"]]
                                and len(set(ordered)) == 32 and not (selected_union & set(ordered))
                                and split == split_hash and checkpoint == fit_before["checkpoint_sha256"],
                                "admitted canonical B32 and parent")
                        selected_union.update(ordered)
                        selected = np.array([pos[item] for item in ordered])
                        positions = np.searchsorted(pool, selected)
                        require(np.array_equal(pool[positions], selected), "batch membership in ordered U")
                        next_l = np.r_[labeled, selected]
                        next_u = np.delete(pool, positions)
                        transition = json.loads(extract(archive, prefix + "transition.json", expected_trans))
                        feedback_raw = extract(archive, prefix + "authorized_feedback.json", transition["feedback_sha256"])
                        feedback = feedback_index(json.loads(feedback_raw), ordered, checkpoint, seed, r)
                        freeze_hash = sha256(raw_freeze).hexdigest()
                        require(transition["selection_freeze_sha256"] == freeze_hash
                                == json.loads(feedback_raw)["selection_freeze_sha256"], "feedback freeze binding")
                        fit_scope = json.loads(extract(archive, fit_prefix + "fit_scope.json"))
                        device = json.loads(extract(archive, fit_prefix + "fit_device.json"))["device_name"]
                        fit_raw = extract(archive, fit_prefix + "fit_audit.json", transition["fit_audit_sha256"])
                        fit_audit = json.loads(fit_raw)
                        require(fit_scope["labeled_order_sha256"] == stable_hash(ids[next_l].tolist())
                                and fit_scope["unlabeled_order_sha256"] == stable_hash(ids[next_u].tolist())
                                and fit_audit["train_ids_hash"] == ids_hash(ids[next_l])
                                and fit_audit["validation_ids_hash"] == ids_hash(val)
                                and fit_audit["test_labels_used_for_fit_or_checkpoint_selection"] == 0,
                                "fitted L/U, validation IDs and held-out policy")
                        fit_score = json.loads(extract(archive, metric_name, expected_metric))
                        fit_checkpoint = fit_audit["checkpoint_sha256"]
                        require(expected_metric == transition["validation_metrics_sha256"]
                                and expected_pred == transition["prediction_sha256"]
                                == fit_audit["prediction_sha256"]
                                and fit_checkpoint == transition["checkpoint_sha256"] == fit_score["checkpoint_sha256"],
                                "fit predictions, validation metrics and checkpoint provenance")
                        after = curve_row(seed, run, following, fit_score, fit_checkpoint, ids_hash(val), device)
                        curves.append(after)
                        known, chosen = set(molecules[labeled]), set(molecules[selected])
                        row_key = {"run": run, "seed": seed, "round": r, "budget": budget}
                        before_chem = chemical[np.ix_(pool, labeled)].min(axis=1)
                        feedback_metrics, feedback_detail = match_feedback(previous, physical, molecules, pos, selected,
                                                                           pool, scale)
                        stats = {**row_key, **trace, **feedback_metrics,
                                 "input_checkpoint_sha256": checkpoint, "selection_freeze_sha256": freeze_hash,
                                 "fit_initialization_seed": fit_audit["initialization_seed"],
                                 "fit_initialization_sha256": fit_audit["initialization_hash"],
                                 "ordered_L_sha256": stable_hash(ids[labeled].tolist()),
                                 "ordered_U_sha256": stable_hash(ids[pool].tolist()),
                                 "distinct_molecules": len(chosen), "new_molecules": len(chosen - known),
                                 "selected_rows_on_new_molecule": int((~np.isin(molecules[selected], list(known))).sum()),
                                 "known_molecules_before": len(known), "known_molecules_after": len(known | chosen),
                                 "known_molecule_fraction_after": len(known | chosen) / len(set(molecules)),
                                 "validation_nrmse_before": fit_before["nrmse"], "validation_nrmse_after": after["nrmse"],
                                 "validation_gain": fit_before["nrmse"] - after["nrmse"], "fit_device": device,
                                 "fit_seconds": fit_audit["training_seconds"], "fit_epochs": fit_audit["epochs_run"],
                                 **risk_signals(pred, positions, scale),
                                 **coverage_values(before_chem, chemical[np.ix_(pool, selected)], positions, "chemical")}
                        for axis in count_pairs(physical, labeled, selected, len(ids)):
                            name = axis.pop("axis")
                            stats.update({f"{name}_{metric}": value for metric, value in axis.items()})
                        if run == "old":
                            for metric in ("distinct_molecules", "new_molecules", "chemical_mean_reduction_fraction"):
                                require(np.isclose(stats[metric], context[metric]), "old behavior cross-check: " + metric)
                        batches.append(stats)
                        feedback_rows.extend({**row_key, **row} for row in feedback_detail)
                        for index, (item, choice) in enumerate(zip(ordered, selection["choices"], strict=True)):
                            choices.append({**row_key, "rank": index + 1, "canonical_id": item,
                                            "molecule": molecules[pos[item]], "audit_reason": choice["reason"],
                                            "references_json": json.dumps(choice["references"], sort_keys=True),
                                            "feedback_error_V1_ml": feedback[item]["error_V1_ml"],
                                            "feedback_error_V2_ml": feedback[item]["error_V2_ml"]})
                        pred = csv_predictions(extract(archive, pred_name, expected_pred), ids[next_u])
                        fit_before, labeled, pool, previous = after, next_l, next_u, feedback

    curve_frame = pd.DataFrame(curves)
    require(len(curve_frame) == 60 and len(batches) == 50 and len(choices) == 1600
            and len(feedback_rows) == 1280, "study output census")
    require(all(curve_frame.query("budget == 333").groupby("seed").checkpoint_sha256.nunique() == 1), "L333 pairing")
    curve_frame.to_csv(output / "learning_curves.csv", index=False)
    batch_frame = pd.DataFrame(batches)
    batch_frame.to_csv(output / "longitudinal_batches.csv", index=False)
    pd.DataFrame(feedback_rows).to_csv(output / "longitudinal_feedback_anchors.csv", index=False)
    pd.DataFrame(choices).to_csv(output / "longitudinal_choices.csv", index=False)

    # Include distinct extra physical records, excluding zero-POST scientific replay.
    transport = "replies/additional_transport_records.jsonl"
    extra = git_blob(transport)
    require(sha256(extra).hexdigest() == old_hashes[transport], "old extra transport archive")
    for row in json_lines(extra):
        if row["round"] >= 5:
            continue
        result = row.get("result", {})
        usage = (row.get("terminals") or [{}])[-1].get("usage") or {}
        attempts.append({"seed": row["seed"], "round": row["round"], "run": "old",
                         "logical_index": row["request_identity"]["logical_index"],
                         "provider": row["request_configuration"]["provider"],
                         "dispatch": result.get("provider_dispatched"), "status": row["classification"],
                         "elapsed_seconds": result.get("elapsed_seconds"), "reported_input_tokens": usage.get("input_tokens"),
                         "reported_output_tokens": usage.get("output_tokens"), "quota": None})

    attempt_frame = pd.DataFrame(attempts)
    attempt_frame.to_csv(output / "longitudinal_attempt_cost.csv", index=False)
    phase_path = V4 / "results/per_round.csv"
    paired_outputs(curve_frame, pd.read_csv(phase_path), output)
    plot_learning(curve_frame, output)

    inputs = [new_tar_path, NEW / "platform/astra_xhigh_l493_sha256.csv",
              NEW / "astra_xhigh_l493/requests_and_replies.jsonl.gz", old_context_path, phase_path, SOURCE_DATA]
    receipt = {"study_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "historical_archive_commit": ARCHIVE_COMMIT, "seeds": SEEDS, "budgets": BUDGETS,
               "accepted_batches": dict(Counter(batch_frame.run)), "new_gpu_fits": 0, "new_api_calls": 0,
               "sealed_test_labels_accessed": 0, "unrevealed_candidate_labels_accessed": 0,
               "wall_seconds": time.perf_counter() - start,
               "inputs_sha256": input_hashes | {str(p.relative_to(ROOT)): sha256_file(p) for p in inputs}}
    (output / "longitudinal_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args().output)
