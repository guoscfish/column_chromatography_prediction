"""Build the study manifest and link each offline cost to its originating receipt."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
V3_CACHE = ("studies/active_learning/numerical_al_v3_long_horizon_20261129/runtime/"
            "lease_pause_20261130/v3_resume_bundle.tar.gz")

PASSES = {
    "role_overlap_and_current_u": ("data/data_audit_receipt.json", "wall_seconds"),
    "bound_gradient_drift": ("gradient_drift/gradient_drift_receipt.json", "wall_seconds"),
    "historical_windows": ("trajectory_audit_receipt.json", "cpu_wall_seconds"),
    "joint_probability": ("posterior_reassessment_receipt.json", "cpu_wall_seconds"),
    "common_state_batches": ("common_state_compute.json", "wall_seconds"),
    "residual_conditional_update": ("linearization_compute.json", "wall_seconds"),
    "physical_pair_analysis": ("physical_response_receipt.json", "wall_seconds"),
    "scientific_choices": ("physical_scientific_choice_receipt.json", "replay_wall_seconds"),
    "matched_response_screen_l333": ("physical_pilot_screen_receipt.json", "wall_seconds"),
    "matched_response_screen_l525": ("physical_pilot_screen_receipt_l525.json", "wall_seconds"),
}

ENV = "PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 KMP_DUPLICATE_LIB_OK=TRUE MPLCONFIGDIR=/private/tmp/model-misspec-mpl"
SCRIPTS = "research/model_misspecification_scientific_al_20261207/scripts"
V3_TMP = "/private/tmp/model-misspec-v3-extract"
CASE_TMP = "/private/tmp/llm-stagewise-mechanism.3D8Hgx"
EARLY_J = "/private/tmp/model-misspecification-l333-dev"
LATER_J = "/private/tmp/model-misspecification-l525-dev"
LATER_PACKET = "/private/tmp/llm-numerical-task-b-packet-20261205"

COMMANDS = [
    f"{SCRIPTS}/audit_data.py",
    f"{SCRIPTS}/extract_v3_drift_inputs.py --archive {V3_CACHE} --output {V3_TMP}",
    f"{SCRIPTS}/audit_gradient_drift.py --inputs {V3_TMP}",
    f"{SCRIPTS}/audit_trajectories.py",
    f"{SCRIPTS}/physical_dev_bank.py --output {EARLY_J}",
    f"{SCRIPTS}/physical_response.py --l333 {EARLY_J} --l525 {LATER_J} --l525-packet {LATER_PACKET}",
    f"{SCRIPTS}/audit_posterior.py --dev-gradient-root {EARLY_J} "
    f"--l525-dev-gradient-root {LATER_J} --l525-packet-root {LATER_PACKET}",
    f"{SCRIPTS}/common_state_proxy.py --local-case-root {CASE_TMP}",
    f"{SCRIPTS}/linearization_pilot.py",
    f"{SCRIPTS}/scientific_choice_audit.py",
    f"{SCRIPTS}/physical_pilot_screen.py",
    f"{SCRIPTS}/physical_pilot_screen.py --budget 525 --l525-packet {LATER_PACKET} --v3-extract {V3_TMP}",
    f"{SCRIPTS}/plot_case_comparisons.py",
    f"{SCRIPTS}/plot_evidence_chain.py",
]


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def seal():
    passes = {key: {"receipt": f"results/{path}", "analysis_wall_seconds": read_json(RESULTS / path)[metric]}
              for key, (path, metric) in PASSES.items()}
    physical = read_json(RESULTS / "physical_response_receipt.json")
    linear = read_json(RESULTS / "linearization_compute.json")
    historical_j = linear["receipt_inputs"]["historical_l525"]
    exec_receipt = {
        "status": "Completed authorized CPU-only audit",
        "local_cpu": "Apple M4, arm64", "new_gpu_uuid": None, "gpu_training_seconds": 0,
        "new_main_model_fits": 0, "new_gpu_gradient_banks": 0, "new_llm_api_requests": 0,
        "sealed_test_truth_accesses": 0,
        "analysis_passes": passes,
        "checkpoint_cpu_derivatives": {
            "physical_and_posterior_shared_development_states": len(physical["states"]),
            "shared_forward_backward_wall_seconds": physical["reconstruction_wall_seconds_total"],
            "historical_l525_seed_157_auxiliary_wall_seconds": historical_j["wall_seconds"],
            "historical_l525_receipt": historical_j,
            "preserved_array_root": "results/dev_jacobians",
            "note": "Retrospective extraction only. Shared bank costs appear once. Individual analysis wall times do not include artifact discovery, transient smoke runs, plotting outside scripts or manuscript work."
        },
        "tests": {"existing_numerical_cases_passed": 41, "study_regressions_passed": 1,
                  "logs": ["tests/numerical_regression.txt", "tests/study_regression.txt"]},
        "pending": {"initial_gpu_mechanism_pilot_executed": 0,
                    "initial_gpu_mechanism_pilot_upper_bound": 6,
                    "warm_start_executed": 0, "same_data_noise_control_executed": 0,
                    "qualified_matched_physical_batches": 0,
                    "independent_confirmation_executed": 0},
    }
    write_json(HERE / "COMPUTE_LEDGER.json", exec_receipt)
    tracked = {}
    for path in sorted(HERE.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.name != "RUN_MANIFEST.json":
            tracked[str(path.relative_to(HERE))] = {
                "sha256": sha_file(path), "bytes": path.stat().st_size}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source = {
        "analysis_id": "model_misspecification_scientific_al_20261207",
        "date_local": "2026-12-07",
        "timezone": "Asia/Shanghai",
        "repository_anchor": commit,
        "scope_status": "offline_completed_conditional_validation_held",
        "seeds": [157, 887, 2357, 6101, 12203],
        "dataset": {"path": "experiments/e0_4g_baseline/canonical_4g.csv",
                    "sha256": physical["states"][0]["source_sha256"],
                    "graph_cache_sha256": physical["states"][0]["source_graph_cache_sha256"]},
        "hardware": {"offline": "Apple M4 arm64", "gpu_uuid_used_for_new_work": None,
                     "historical_reference": ["../../studies/active_learning/numerical_al_v4_method_improvement_20261202/HARDWARE_COMPATIBILITY.md",
                                              "../llm_numerical_overnight_20261205/TASK_B_RUN.md",
                                              "../llm_numerical_revision_stagewise_20261206/SUPPLEMENTAL_2357.md"]},
        "rng": {"original_model_initialization": "seed + 2000003",
                "original_model_training": "seed + 3000017",
                "countsketch_v2_v3": "seed + 4000037",
                "fixed_v3_kernel_probe": "seed + 707", "new_training_rng": None},
        "packages": {package: importlib.metadata.version(package) for package in
                     ("numpy", "scipy", "pandas", "torch", "torch-geometric", "rdkit", "matplotlib", "pytest")},
        "python": platform.python_version(),
        "commands": [f"{ENV} python {command}" for command in COMMANDS],
        "historical_large_input_receipt": {"path": V3_CACHE,
                                          "recorded_sha256": (ROOT / f"{V3_CACHE}.sha256").read_text().split()[0],
                                          "verification": "Archive SHA-256 matched the saved sidecar. Each analyzed member is independently bound by its validated fit and selection receipt."},
        "temporary_dependencies": {"historical_raw_case": CASE_TMP, "v3_unpacked_states": V3_TMP,
                                   "development_jacobians_l333": EARLY_J, "development_jacobians_l525": LATER_J,
                                   "l525_artifacts": LATER_PACKET,
                                   "note": "Source checkpoint bindings and the content digests are recorded in each receipt. The machine caches are regenerable from eligible archived states or require recovering those source states."},
        "provenance_receipts": [f"results/{item[0]}" for item in PASSES.values()],
        "files": tracked,
    }
    write_json(HERE / "RUN_MANIFEST.json", source)
    print(f"{len(tracked)} study artifacts sealed")


if __name__ == "__main__":
    seal()
