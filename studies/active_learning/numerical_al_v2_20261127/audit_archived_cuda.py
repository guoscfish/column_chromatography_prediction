"""Verify historical CUDA receipts and reconstruct the validation-only short window."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import tarfile
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
REPORT = ROOT / "reports/eit_cuda_three_methods_20261124"
ARCHIVES = REPORT / "archives"
SEEDS = (157, 887, 2357, 6101, 12203)
METHODS = {"random": "random", "hybrid": "hybrid", "cw_lcmd": "center_width_lcmd"}
BUDGETS = tuple(range(333, 1486, 32))
ANCHORS = {333, 525, 813, 1005}
CUDA_FIELDS = (
    "training", "budgets", "batch_size", "packages", "python", "cuda", "cudnn",
    "device_name", "device_capability", "float32_precision", "deterministic_algorithms",
    "cublas_workspace_config", "label_policy", "reference_preregistration_commit",
)
METRICS = (
    "combined_normalized_rmse", "V1_rmse", "V2_rmse",
    "V1_mae", "V2_mae", "V1_r2", "V2_r2",
)
ROUND_MEMBERS = {
    "contract.json", "input_contract.json", "labeled_ids.npy", "unlabeled_ids.npy",
    "labeled_indices.npy", "unlabeled_indices.npy", "model/best.pt",
    "model/fit_audit.json", "model/history.csv", "validation_metrics.json",
    "selected_batch.csv", "acquisition_artifacts/contract.json",
    "acquisition_artifacts/selected_next_batch.csv",
}
RUN_MEMBERS = {"run_contract.json", "trajectory.json", "rounds/context.json"}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def stable(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def load_array(data):
    return np.load(io.BytesIO(data), allow_pickle=False).tolist()


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive_members(path, run_id, method):
    prefix = f"raw_results/trajectories/{run_id}/"
    wanted_run = RUN_MEMBERS | {f"rounds/{method}/label_access_audit.csv"}
    prefix_round = f"rounds/{method}/round_"
    members = {}
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.startswith(prefix):
                continue
            name = entry.name[len(prefix):]
            round_file = name.startswith(prefix_round) and name.split("/", 3)[3] in ROUND_MEMBERS
            if name in wanted_run or round_file:
                require(name not in members, f"duplicate archive entry {entry.name}")
                with archive.extractfile(entry) as source:
                    members[name] = source.read()
    return members


def verify_history(files, prefix, record, fit, validation, reported):
    history = csv_rows(files[prefix + "model/history.csv"])
    best = min(history, key=lambda row: float(row["validation_selection_score"]))
    cfg = record["input"]["training_config"]
    epochs = min(cfg["maximum_epochs"], int(best["epoch"]) + cfg["patience"])
    require(len(history) == fit["epochs_run"] == validation["epochs_run"] == epochs,
            f"{prefix} inconsistent patience")
    require(int(best["epoch"]) == fit["best_epoch"] == validation["best_epoch"],
            f"{prefix} inconsistent checkpoint epoch")
    require(fit["test_labels_used_for_fit_or_checkpoint_selection"] == validation["test_labels_used"] == 0
            and fit["test_graph_label_state"] == "zero_sentinel", f"{prefix} fit label policy changed")
    expected_score = fit["best_validation_combined_normalized_rmse"]
    require(expected_score == validation["best_validation_combined_normalized_rmse"]
            == float(best["validation_selection_score"]), f"{prefix} checkpoint score mismatch")
    measures = {metric: float(best["validation_" + metric]) for metric in METRICS}
    for metric, value in measures.items():
        require(math.isclose(value, float(reported[metric]), abs_tol=1e-13, rel_tol=1e-13),
                f"{prefix} archived checkpoint metric differs from published validation: {metric}")
    scales = record["input"]["endpoint_scales"]
    risk = math.fsum((measures[f"{target}_rmse"] / scales[target]) ** 2 for target in ("V1", "V2")) / 2
    require(math.isclose(math.sqrt(risk), expected_score, abs_tol=1e-13), f"{prefix} NRMSE formula")
    return measures


def audit_run(method, seed, manifest, freeze, published, source_receipt, partition):
    run_id = f"{method}-{seed}"
    path = ARCHIVES / f"{run_id}.tar.gz"
    archive_sha = sha_file(path)
    require(archive_sha == manifest[path.name], f"{run_id} archive checksum mismatch")
    files = archive_members(path, run_id, method)
    launch = json.loads(files["run_contract.json"])
    trajectory = json.loads(files["trajectory.json"])
    context_record = json.loads(files["rounds/context.json"])
    context = context_record["contract"]
    require(sha(files["run_contract.json"]) == freeze["run_contract_sha256"]
            and sha(files["trajectory.json"]) == freeze["trajectory_sha256"], f"{run_id} global freeze")
    require(context_record["contract_hash"] == stable(context), f"{run_id} context hash")
    require(launch["method"] == trajectory["method"] == method
            and launch["outer_seed"] == trajectory["outer_seed"] == context["outer_seed"] == seed
            and launch["budgets"] == list(BUDGETS) and launch["batch_size"] == 32,
            f"{run_id} launch identity or schedule")
    require(trajectory["status"] == "FROZEN_BEFORE_TEST_TRUTH"
            and trajectory["test_truth_access_count"] == context_record["test_truth_access_count"] == 0,
            f"{run_id} archival label policy")
    require(launch["git_head"] == source_receipt["git_head"]
            and all(source_receipt["sha256"].get(key) == digest
                    for key, digest in launch["code_and_config_sha256"].items()), f"{run_id} CUDA source receipt")
    preprocessing = context["preprocessing"]
    require(preprocessing["covariate_fit_role"] == "outer_train_X_only"
            and preprocessing["covariate_fit_rows"] == 3330
            and preprocessing["target_scale_fit_role"] == "l0_labels_only"
            and preprocessing["target_scale_fit_rows"] == 333
            and preprocessing["target_scale_fit_ids_hash"] == context["l0_ids_hash"]
            and all(preprocessing[key] == 0 for key in (
                "validation_rows_used_for_scaling", "u0_rows_used_for_scaling", "test_rows_used",
            )), f"{run_id} preprocessing roles")
    label_audit = csv_rows(files[f"rounds/{method}/label_access_audit.csv"])
    require(len(label_audit) == 38 and
            [row["roles"] for row in label_audit[:2]] == ["l0", "validation"]
            and all(row["purpose"] == "initial_fit" for row in label_audit[:2]),
            f"{run_id} label access count/initial roles")
    ordered = {role: [row["sample_id"] for row in partition if row["role"] == role]
               for role in ("l0", "u0", "validation", "test")}
    for role, ids in ordered.items():
        require(stable(sorted(ids)) == context[f"{role}_ids_hash"], f"{run_id} partition {role}")
    expected_l, expected_u = ordered["l0"], ordered["u0"]
    canonical = {row["sample_id"]: int(row["canonical_index"]) for row in partition}
    require(len(canonical) == 4163, f"{run_id} partition identity cardinality")
    outgoing, selections, hashes, rows, anchors = [], [], [], [], []
    training_identity = None
    for round_index, budget in enumerate(BUDGETS):
        prefix = f"rounds/{method}/round_{round_index:02d}/"
        record = json.loads(files[prefix + "contract.json"])
        current = record["input"]
        protected = record["files"]
        hashes.append(stable(record))
        for key, digest in protected.items():
            if prefix + key in files:
                require(sha(files[prefix + key]) == digest, f"{run_id} {prefix + key} checksum")
        labeled, pool = (load_array(files[prefix + file]) for file in ("labeled_ids.npy", "unlabeled_ids.npy"))
        labeled_pos, pool_pos = (
            load_array(files[prefix + file]) for file in ("labeled_indices.npy", "unlabeled_indices.npy")
        )
        require(labeled == expected_l and pool == expected_u and len(labeled) == budget
                and len(pool) == 3330 - budget, f"{run_id} L/U transition at L{budget}")
        require(labeled_pos == [canonical[key] for key in labeled]
                and pool_pos == [canonical[key] for key in pool], f"{run_id} canonical map at L{budget}")
        require(current == json.loads(files[prefix + "input_contract.json"])
                and current["ordered_L_t_hash"] == stable(labeled)
                and current["ordered_U_t_hash"] == stable(pool)
                and current["L_t_ids_hash"] == stable(sorted(labeled))
                and current["U_t_ids_hash"] == stable(sorted(pool))
                and current["endpoint_scales"] == preprocessing["target_scales"]
                and current["test_truth_access_count"] == record["test_truth_access_count"] == 0,
                f"{run_id} round input or pre-test boundary at L{budget}")
        require([row["sample_id"] for row in csv_rows(files[prefix + "selected_batch.csv"])] == outgoing
                and current["incoming_selected_ids_hash"] == stable(outgoing),
                f"{run_id} preceding selected batch at L{budget}")
        fit = json.loads(files[prefix + "model/fit_audit.json"])
        validation = json.loads(files[prefix + "validation_metrics.json"])
        require(all(fit[key] == record[key] for key in (
            "initialization_hash", "initialization_seed", "checkpoint_sha256",
            "checkpoint_state_hash", "prediction_sha256",
        )) and fit["train_ids_hash"] == current["L_t_ids_hash"]
            and fit["validation_ids_hash"] == context["validation_ids_hash"]
            and fit["train_rows"] == budget and fit["validation_rows"] == 416
            and fit["fit_contract_hash"] == record["evaluation_fit_contract_hash"]
            and fit["model_variant"] == "qgeognn_v2", f"{run_id} fit receipt at L{budget}")
        identity = stable([
            current["training_config"], fit["initialization_hash"], fit["initialization_seed"], current["code_hash"],
        ])
        if training_identity is None:
            training_identity = identity
        require(identity == training_identity, f"{run_id} changed training or initialization at L{budget}")
        measures = verify_history(files, prefix, record, fit, validation, published[method, seed, budget])
        checkpoint_member = prefix + "model/best.pt"
        if budget == BUDGETS[-1]:
            require(sha(files[checkpoint_member]) == fit["checkpoint_sha256"],
                    f"{run_id} terminal checkpoint bytes")
        if budget <= 429:
            rows.append({"method": method, "seed": seed, "round": round_index, "budget": budget,
                         **measures, "best_epoch": fit["best_epoch"], "epochs_run": fit["epochs_run"],
                         "checkpoint_state_hash": fit["checkpoint_state_hash"],
                         "round_contract_hash": hashes[-1]})
        if budget in ANCHORS and (method == "random" or budget == 333):
            anchors.append({
                "method": method, "seed": seed, "round": round_index, "budget": budget,
                "archive_sha256": archive_sha, "round_contract_hash": hashes[-1],
                "context_hash": context_record["contract_hash"],
                "training_config_hash": stable(current["training_config"]),
                "data_sha256": context["source_sha256"], "graph_cache_sha256": context["source_graph_cache_sha256"],
                "split_hash": context["partition_hash"], "preprocessing_hash": stable(preprocessing),
                "normalization_hash": stable(context["normalization"]),
                "L_ids_hash": current["L_t_ids_hash"], "U_ids_hash": current["U_t_ids_hash"],
                "ordered_L_hash": current["ordered_L_t_hash"], "ordered_U_hash": current["ordered_U_t_hash"],
                "validation_ids_hash": context["validation_ids_hash"], "test_ids_hash": context["test_ids_hash"],
                "scales_fit_ids_hash": current["endpoint_scales_fit_ids_hash"],
                "V1_scale": current["endpoint_scales"]["V1"], "V2_scale": current["endpoint_scales"]["V2"],
                "initialization_seed": fit["initialization_seed"], "initialization_hash": fit["initialization_hash"],
                "checkpoint_sha256": fit["checkpoint_sha256"], "checkpoint_state_hash": fit["checkpoint_state_hash"],
                "checkpoint_archived_locally": checkpoint_member in files,
                "prediction_sha256": fit["prediction_sha256"], "code_hash": current["code_hash"],
            })
        outgoing = []
        if budget < BUDGETS[-1]:
            acquisition = json.loads(files[prefix + "acquisition_artifacts/contract.json"])
            selected = csv_rows(files[prefix + "acquisition_artifacts/selected_next_batch.csv"])
            outgoing = [row["sample_id"] for row in selected]
            require(len(outgoing) == len(set(outgoing)) == 32 and set(outgoing) <= set(pool)
                    and [int(row["selection_order"]) for row in selected] == list(range(32))
                    and all(pool[int(row["previous_U_t_position"])] == row["sample_id"]
                            and canonical[row["sample_id"]] == int(row["canonical_index"]) for row in selected),
                    f"{run_id} acquisition to canonical map at L{budget}")
            acquisition_input = acquisition["input"]
            require(stable(acquisition) == record["acquisition_contract_hash"]
                    and acquisition_input["evaluation_checkpoint_sha256"] == fit["checkpoint_sha256"]
                    and acquisition_input["evaluation_checkpoint_state_hash"] == fit["checkpoint_state_hash"]
                    and acquisition_input["L_t_ids_hash"] == current["L_t_ids_hash"]
                    and acquisition_input["U_t_ids_hash"] == current["U_t_ids_hash"]
                    and acquisition["selected_ids_ordered_hash"] == stable(outgoing)
                    and acquisition["selected_ids_set_hash"] == stable(sorted(outgoing)),
                    f"{run_id} acquisition parent state at L{budget}")
            access = label_audit[round_index + 2]
            require(access["requested_ids_hash"] == stable(sorted(outgoing))
                    and access["purpose"] == "after_acquisition_fit"
                    and access["roles"] == "u0" and access["requested_rows"] == "32"
                    and access["acquisitions_frozen"] == "True", f"{run_id} reveal policy at L{budget}")
        require(record["outgoing_selected_ids_hash"] == stable(outgoing), f"{run_id} outgoing order hash")
        selections.extend(outgoing)
        expected_l = labeled + outgoing
        selected_set = set(outgoing)
        expected_u = [key for key in pool if key not in selected_set]
    require(hashes == trajectory["round_contract_hashes"] == freeze["round_contract_hashes"]
            and trajectory["selected_ids_hash"] == stable(selections) and len(set(selections)) == 1152,
            f"{run_id} global/trajectory round integrity")
    return launch, rows, anchors


def source_status(receipt, additional_root):
    rows = []
    for relative, digest in sorted(receipt["sha256"].items()):
        path = ROOT / relative
        extra_path = additional_root / relative if additional_root else None
        local = sha_file(path) if path.is_file() else ""
        extra = sha_file(extra_path) if extra_path and extra_path.is_file() else ""
        rows.append({
            "file": relative, "deployed_sha256": digest, "main_sha256": local,
            "main_status": ("MATCH" if local == digest else "DIFFERENT" if local else "MISSING"),
            "additional_checkout_sha256": extra,
            "additional_checkout_status": ("MATCH" if extra == digest else "DIFFERENT" if extra else "MISSING"),
        })
    return rows


def paired_windows(raw):
    lookup = {(row["method"], row["seed"], row["budget"]): row for row in raw}
    summaries = []
    for method in METHODS:
        for seed in SEEDS:
            window = [lookup[method, seed, budget]["combined_normalized_rmse"] for budget in BUDGETS[:4]]
            aulc = 32 * sum((a + b) / 2 for a, b in zip(window, window[1:]))
            summaries.append({"method": method, "seed": seed, "start": 333, "end": 429,
                              "aulc": aulc, "normalized_aulc": aulc / 96, "L429_nrmse": window[-1]})
    summary_by_key = {(row["method"], row["seed"]): row for row in summaries}
    paired = []
    for reference, method in combinations(METHODS, 2):
        for seed in SEEDS:
            left, right = summary_by_key[method, seed], summary_by_key[reference, seed]
            paired.append({"method": method, "reference": reference, "seed": seed,
                           "delta_normalized_aulc": left["normalized_aulc"] - right["normalized_aulc"],
                           "delta_L429_nrmse": left["L429_nrmse"] - right["L429_nrmse"]})
    aggregated = []
    for reference, method in combinations(METHODS, 2):
        subset = [row for row in paired if row["method"] == method and row["reference"] == reference]
        summary = {"method": method, "reference": reference, "paired_seeds": len(subset)}
        for metric in ("delta_normalized_aulc", "delta_L429_nrmse"):
            values = [row[metric] for row in subset]
            summary[f"mean_{metric}"] = statistics.mean(values)
            summary[f"sample_sd_{metric}"] = statistics.stdev(values)
            summary[f"improved_seeds_{metric}"] = sum(value < 0 for value in values)
        aggregated.append(summary)
    return summaries, paired, aggregated


def draw(raw, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), sharex=True, sharey=True, layout="constrained")
    colors = {"random": "#737679", "hybrid": "#177e76", "cw_lcmd": "#a85024"}
    labels = {"random": "Random32", "hybrid": "Hybrid32", "cw_lcmd": "CW–LCMD32"}
    for axis, seed in zip(axes.flat, (*SEEDS, None), strict=True):
        for method in METHODS:
            sub = [row for row in raw if row["method"] == method and (seed is None or row["seed"] == seed)]
            values = [statistics.mean(row["combined_normalized_rmse"] for row in sub if row["budget"] == budget)
                      for budget in BUDGETS[:4]]
            axis.plot(BUDGETS[:4], values, marker="o", markersize=3.6,
                      color=colors[method], label=labels[method])
        axis.set_title(f"Seed {seed}" if seed is not None else "Five-seed mean", loc="left", fontsize=10)
        axis.grid(axis="y", color="#dddddd", linewidth=.7)
        axis.set_xticks(BUDGETS[:4])
        axis.spines[["top", "right"]].set_visible(False)
    axes[1, 2].legend(fontsize=8, frameon=False)
    fig.suptitle("Archived CUDA controls · L333–L429", fontsize=15)
    fig.supxlabel("Labeled experiments")
    fig.supylabel("Validation combined NRMSE")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY / "historical_cuda")
    parser.add_argument("--additional-source-root", type=Path,
                        help="Compare recorded files against the original local checkout as well.")
    args = parser.parse_args()
    manifest = {row["file"]: row["sha256"] for row in json.loads((ARCHIVES / "MANIFEST.json").read_text())["archives"]}
    final = REPORT / "analysis_final"
    global_freeze = json.loads((final / "global_pre_test_freeze.json").read_text())
    require(global_freeze["state"] == "FROZEN_BEFORE_TEST_TRUTH"
            and global_freeze["test_truth_access_count_at_freeze"] == 0, "CUDA global pre-test freeze")
    data = ROOT / "experiments/e0_4g_baseline"
    require(sha_file(data / "canonical_4g.csv") == global_freeze["source_data_sha256"]
            and sha_file(data / "graph_cache_4g.pt") == global_freeze["graph_cache_sha256"],
            "CUDA canonical inputs differ from global freeze")
    trajectory_freezes = {(row["method"], row["seed"]): row for row in global_freeze["trajectories"]}
    source_receipt = json.loads((REPORT / "evidence/qualification_verified/source_receipt.json").read_text())
    inverse_method = {value: key for key, value in METHODS.items()}
    published = {(inverse_method[row["method"]], int(row["seed"]), int(row["budget"])): row
                 for row in csv_rows((final / "learning_curves.csv").read_bytes()) if row["split"] == "validation"}
    require(len(published) == 555 and len(trajectory_freezes) == 15, "incomplete CUDA published manifest")
    splits = ROOT / "studies/active_learning/qgeognn_v2_row_sequential_b32/splits"
    policies, run_source_maps, raw, bindings = set(), set(), [], []
    run_code = {}
    for seed in SEEDS:
        split = splits / f"row_seed_{seed}.csv"
        require(sha_file(split) == source_receipt["sha256"][str(split.relative_to(ROOT))], "recorded split bytes")
        partition = csv_rows(split.read_bytes())
        for method in METHODS:
            launch, rows, anchors = audit_run(method, seed, manifest, trajectory_freezes[METHODS[method], seed],
                                               published, source_receipt, partition)
            policies.add(stable({key: launch[key] for key in CUDA_FIELDS}))
            source_map = dict(launch["code_and_config_sha256"])
            run_code[f"{method}-{seed}"] = stable(source_map)
            source_map.pop(str(split.relative_to(ROOT)))
            cw_adapter = "scripts/studies/qgeognn_cuda_cw_lcmd.py"
            if method == "cw_lcmd":
                require(source_map.pop(cw_adapter) == source_receipt["sha256"][cw_adapter],
                        "CW-LCMD method adapter source digest")
            else:
                require(cw_adapter not in source_map, f"{method}: unexpected CW adapter")
            run_source_maps.add(stable(source_map))
            raw.extend(rows)
            bindings.extend(anchors)
        initial = [row for row in bindings if row["seed"] == seed and row["budget"] == 333]
        require(len(initial) == 3, f"missing L333 anchors for seed {seed}")
        for key in initial[0].keys() - {"method", "archive_sha256", "round_contract_hash", "prediction_sha256"}:
            require(len({row[key] for row in initial}) == 1, f"seed {seed}: cross-method L333 {key} differs")
    require(len(policies) == len(run_source_maps) == 1, "CUDA launches do not share one training/source policy")
    source_rows = source_status(source_receipt, args.additional_source_root)
    summaries, paired, aggregated = paired_windows(raw)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in {
        "source_receipt_comparison.csv": source_rows, "anchor_bindings.csv": bindings,
        "stage_a_validation_points.csv": raw, "stage_a_window_by_seed.csv": summaries,
        "stage_a_paired_differences.csv": paired, "stage_a_paired_summary.csv": aggregated,
    }.items():
        write_csv(args.output / name, rows)
    draw(raw, args.output / "stage_a_validation.png")
    write = {
        "historical_trajectory_archives_sha_verified": 15, "sealed_rounds_checked": 555,
        "decisions_mapped_to_legal_pool_and_post_seal_label_reveals": 540,
        "short_window_validation_points": len(raw), "paired_comparisons": len(paired),
        "common_L333_checkpoint_state_and_file_digest_across_methods": list(SEEDS),
        "common_training_and_device_policy_sha256": policies.pop(),
        "run_source_maps_sha256": run_code,
        "common_source_map_excluding_seed_split_and_cw_method_adapter_sha256": run_source_maps.pop(),
        "deployed_head_from_archive": source_receipt["git_head"],
        "source_file_counts_main": dict(Counter(row["main_status"] for row in source_rows)),
        "source_file_counts_additional_checkout": dict(Counter(row["additional_checkout_status"] for row in source_rows)),
        "test_truth_read_by_this_audit": 0,
        "new_training_attempts": 0,
    }
    (args.output / "audit_receipt.json").write_text(json.dumps(write, indent=2) + "\n")
    print(json.dumps(write, indent=2))


if __name__ == "__main__":
    main()
