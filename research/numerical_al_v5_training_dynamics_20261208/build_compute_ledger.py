"""Count completed numerical V5 operations from the local receipts."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def read(path):
    return json.loads(path.read_text())


def sum_field(rows, name):
    return sum(row[name] for row in rows)


def main():
    offline = {}
    for directory, seconds in (("adam", "optimization_cpu_seconds"), ("adam_l525", "cpu_seconds")):
        cells = [read(p) for p in (RESULTS / directory).glob("seed_*/compute.json")]
        offline[directory] = {
            "complete_seeds": sorted(row["seed"] for row in cells),
            "finite_adam_runs": sum_field(cells, "finite_adam_runs"),
            "optimizer_steps": sum_field(cells, "optimizer_steps"),
            "wall_seconds": sum_field(cells, "wall_seconds"), "optimization_cpu_seconds": sum_field(cells, seconds),
        }
    paired_device = "phase1_1iF82M/seed_157/L333"
    replay_paths = [
        "phase1_Ek6ur9/seed_157/L333/replay/fit_audit.json",
        f"{paired_device}/replay/fit_audit.json",
        f"{paired_device}/observer_control/fit_audit.json",
    ]
    gpu_replays = [{"receipt": path, "training_seconds": read(RESULTS / path)["training_seconds"]} for path in replay_paths]
    gpu_replay_seen = {read(RESULTS / path)["fit_contract_hash"]: path for path in replay_paths}
    for path in (RESULTS / "phase1_fast_DaCCU6").glob("seed_*/L*/replay/fit_audit.json"):
        if path.parent.parent.joinpath("replay_reuse.json").is_file():
            continue
        fit = read(path)
        if fit["fit_contract_hash"] not in gpu_replay_seen:
            gpu_replays.append({"receipt": str(path.relative_to(RESULTS)), "training_seconds": fit["training_seconds"]})
    local_fits = [read(p) for p in (RESULTS / "layerwise_cpu_refits").glob("L*/*/result.json")]
    gpu_cells = [read(p) for p in (RESULTS / "phase1_fast_DaCCU6").glob("seed_*/L*/*/result.json")]
    bank_records = [read(p) for p in (RESULTS / "phase1_fast_DaCCU6").glob("seed_*/L*/sealed_menu.json")]
    cpu_trajectory = read(RESULTS / "trajectory_cpu_seed157_L333/extraction_receipt.json")
    calibration = read(RESULTS / "working_covariance/receipt.json")
    transfer = read(RESULTS / "phase1_fast_DaCCU6/completed_gpfs_transfer_receipt.json")
    decision = read(RESULTS / "phase2_gate/phase2_decision.json")
    if (len(bank_records) != transfer["completed_origins"] or len(gpu_cells) != transfer["verified_outcome_rows"]
            or len(gpu_replays) != transfer["case_fit_counts"]["same_L_replay"] + transfer["early_replay_attempt_count"]
            or sum_field(gpu_cells, "new_full_fits") != transfer["case_fit_counts"]["candidate"]):
        raise RuntimeError("Fit and bank counts disagree with the verified GPFS transfer")
    numbers = {
        "ledger_scope": "Completed V5 operations based on the mirrored, checksum-verified receipts.",
        "new_paid_llm_api_calls": 0, "new_compute_instances": 0, "sealed_test_label_access_count": 0,
        "full_fit_cap": 200, "phase1_fit_cap": 60,
        "completed_full_fits": {
            "same_L_GPU_replays_and_observer_controls": gpu_replays,
            "same_L_GPU_replay_count_including_failed_archive_state_gate": len(gpu_replays),
            "completed_trajectory_candidate_GPU_fits": sum_field(gpu_cells, "new_full_fits"),
            "completed_trajectory_candidate_GPU_training_seconds": sum_field(gpu_cells, "training_seconds"),
            "completed_CPU_layerwise_cold_fits": len(local_fits),
            "completed_CPU_layerwise_training_wall_seconds": sum_field(local_fits, "training_wall_seconds"),
            "total_gpu_full_fits": len(gpu_replays) + sum_field(gpu_cells, "new_full_fits"),
            "total_gpu_full_fit_training_seconds": sum_field(gpu_replays, "training_seconds") + sum_field(gpu_cells, "training_seconds"),
            "peak_allocated_cuda_bytes_in_completed_phase1": transfer["case_peak_allocated_cuda_bytes"],
            "peak_reserved_cuda_bytes_in_completed_phase1": transfer["case_peak_reserved_cuda_bytes"],
            "auxiliary_full_ensemble_fits": 0,
        },
        "offline_adam": offline,
        "local_CPU_e": {
            "swap_wall_seconds": read(RESULTS / "batch_reoptimization/run_receipt.json")["wall_seconds"],
            "forward_backward_wall_seconds": read(RESULTS / "batch_reoptimization/forward_backward_run_receipt.json")["cpu_wall_seconds"],
        },
        "local_CPU_D": {
            "full_pool_wall_seconds": read(RESULTS / "layerwise_full/receipt.json")["wall_seconds"],
            "subpool_wall_seconds": read(RESULTS / "layerwise_subpool/receipt.json")["wall_seconds"],
        },
        "local_CPU_trajectory_sensitivity": {"receipt": "trajectory_cpu_seed157_L333/extraction_receipt.json",
                                            "extraction_wall_seconds": sum_field(cpu_trajectory["stage_rows"], "cpu_extract_seconds"),
                                            "analysis_receipt": "trajectory_cpu_seed157_L333/analysis_receipt.json"},
        "auxiliary_working_covariance": {"global": 5, "regional": sum(r["weight_local"] > 0 for r in calibration["training_covariances"]),
                                         "new_deep_fits": 0, "wall_seconds": calibration["wall_seconds"]},
        "gpu_gradient_extraction": {
            "first_exact_epoch_10_seconds": 310.256,
            "nonreused_phase1_bank_wall_seconds": transfer["case_nonreused_bank_wall_seconds"],
            "failed_fast_cpu_qualifications": len(transfer["fast_cpu_failures"]),
            "complete_state_bank_receipts": [
                {"seed": menu["seed"], "budget": menu["budget"], "files": menu["bank_audit"]}
                for menu in bank_records
            ],
            "seed157_L333_CPU_batch_seconds": 65.826, "seed157_L333_CPU_row_seconds": 75.886,
            "first_same_device_replay_peak_mib_allocated_approx": 433,
            "first_same_device_replay_peak_mib_reserved_approx": 564,
        },
        "execution_status": {
            "phase1": "complete",
            "phase1_states": transfer["completed_origins"],
            "phase2_rule": decision["reason"],
            "phase2_promoted_methods": decision["promoted"],
            "phase2_phase3_new_full_fits": 0,
            "remote_transfer_receipt": "phase1_fast_DaCCU6/completed_gpfs_transfer_receipt.json",
            "phase2_gate_receipt": "phase2_gate/phase2_decision.json",
            "internal_overnight_cutoff_Asia_Shanghai": "2026-12-09T06:00:00+08:00",
            "platform_expiry": None,
        },
    }
    followup_path = RESULTS / "followup_trials/completed_transfer_receipt.json"
    if followup_path.is_file():
        followup = read(followup_path)
        if (followup["completed_arms"] != 20 or followup["new_full_fits"] != 15
                or followup["verified_reveal_receipts"] != 15 or not followup["all_menus_and_cohort_sealed_before_first_reveal"]
                or followup["test_truth_read"] or followup["paid_llm_calls"] or followup["new_paid_compute_instances"]):
            raise RuntimeError("Follow-up trial count or scope disagrees with its frozen budget")
        numbers["followup_trial"] = {
            "completed_arms": followup["completed_arms"],
            "new_gpu_full_fits": followup["new_full_fits"],
            "approved_a0_outcomes_reused": followup["reused_archive_controls"],
            "candidate_training_elapsed_total_seconds": followup["candidate_training_elapsed_total_seconds"],
            "selection_elapsed_total_seconds": followup["selection_elapsed_total_seconds"],
            "new_gradient_banks": 0,
            "peak_allocated_cuda_bytes": followup["peak_allocated_cuda_bytes"],
            "peak_reserved_cuda_bytes": followup["peak_reserved_cuda_bytes"],
            "verified_transfer_receipt": str(followup_path.relative_to(RESULTS)),
            "total_gpu_full_fits_including_original_v5": numbers["completed_full_fits"]["total_gpu_full_fits"] + followup["new_full_fits"],
        }
        teacher_path = RESULTS / "followup_teacher_calibration/receipt.json"
        if teacher_path.is_file():
            teacher = read(teacher_path)
            numbers["followup_trial"]["past_only_teacher_auxiliary_ridge_fits"] = teacher["auxiliary_ridge_fits"]
            numbers["followup_trial"]["past_only_teacher_wall_seconds"] = teacher["wall_seconds"]
    (HERE / "COMPUTE_LEDGER.json").write_text(json.dumps(numbers, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
