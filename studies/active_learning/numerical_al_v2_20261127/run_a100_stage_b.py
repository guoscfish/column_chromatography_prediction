"""Execute the frozen same-A100 mid-window admitted by Stage A."""

from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

import torch

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .run_a100_stage_a import same_uuid
from .run_cuda import bind_cuda_before_runtime, legacy_adapter, physical_gpu_lease, verified_cuda_uuid, window
from .states import CONFIG, STUDY, check_inputs
from .summarize_cuda_windows import read_window, reference_round


SETUP = CONFIG["stage_b"]
SEEDS = CONFIG["stage_a"]["seeds"]
RULE = STUDY / "A100_STAGE_B_CONFIG.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    for name in ("anchor-root", "lease-root", "stage-a", "decision", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for name in ("anchor_root", "lease_root", "stage_a", "decision", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if (args.output.parent != args.stage_a.parent or args.output == args.stage_a
            or any(args.output.is_relative_to(path) for path in (args.anchor_root, args.lease_root, STUDY))):
        parser.error("use a new Stage B directory beside the completed Stage A block")
    gpu_uuid = bind_cuda_before_runtime(args.gpu)
    rules = seq._json(RULE)
    decision = seq._json(args.decision)
    stage_a = seq._json(args.stage_a / "queue_contract.json")
    status_a = seq._json(args.stage_a / "status.json")
    config_sha = sha256_file(STUDY / "FROZEN_CONFIG.json")
    bound_files = {
        "queue_contract_sha256": "queue_contract.json",
        "paired_metrics_sha256": "paired_metrics.csv",
        "local_response_audit_sha256": "local_response/local_response_audit.json",
    }
    if (decision["result"] != "CANDIDATES_FOR_STAGE_B" or decision["methods"] != rules["stage_a_candidates"]
            or decision["test_truth_access_count"] or decision["completed_windows"] != 40
            or not same_uuid(decision["gpu_uuid"], gpu_uuid) or not same_uuid(stage_a["gpu_uuid"], gpu_uuid)
            or not stage_a["gpu"].startswith("NVIDIA A100") or stage_a["frozen_config_sha256"] != config_sha
            or status_a["status"] != "COMPLETE" or status_a["completed"] != stage_a["worklist"]
            or (args.stage_a / "exit_code").read_text().strip() != "0"
            or any(decision[key] != sha256_file(args.stage_a / path) for key, path in bound_files.items())):
        raise RuntimeError("Stage B requires the sealed advancement from the same-device A100 Stage A")
    check_inputs()
    methods = (*SETUP["comparators"], *decision["methods"])
    plan = [(method, seed) for seed in SEEDS for method in methods]
    anchors = {str(seed): reference_round("B", seed)["checkpoint_sha256"] for seed in SEEDS}
    args.output.mkdir(parents=True, exist_ok=True)
    windows = args.output / "windows"
    windows.mkdir(exist_ok=True)
    state = args.output / "status.json"
    legacy = legacy_adapter()
    with (args.output / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seq._write_json_once(args.output / "queue_contract.json", {
            "scope": rules["scope"], "gpu": stage_a["gpu"], "gpu_uuid": gpu_uuid,
            "packages": stage_a["packages"], "seeds": SEEDS, "methods": list(methods),
            "worklist": [f"{method}-{seed}" for method, seed in plan], "budgets": SETUP["budgets"],
            "frozen_config_sha256": config_sha, "stage_b_rules_sha256": sha256_file(RULE),
            "a100_stage_a_decision_sha256": sha256_file(args.decision),
            "anchor_checkpoint_sha256": anchors, "main_fit_limit": 45, "new_auxiliary_fit_limit": 30,
            "test_truth_access_count": 0,
        })
        finished = []
        with physical_gpu_lease(args.lease_root, args.gpu) as expected_uuid:
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            verified_cuda_uuid(device, expected_uuid)
            if torch.cuda.get_device_name(device) != stage_a["gpu"] or packages != stage_a["packages"]:
                raise RuntimeError("A100 device or scientific software changed after Stage A")
            with legacy.cuda_adapter(device):
                for method, seed in plan:
                    key = f"{method}-{seed}"
                    output = windows / key
                    atomic_json(state, {"status": "RUNNING", "current": key, "completed": finished})
                    try:
                        if not (output / "completed.json").exists():
                            output.mkdir(parents=True, exist_ok=True)
                            worker = argparse.Namespace(
                                stage="B", method=method, seed=seed, anchor_root=args.anchor_root, output=output,
                                vjp_proof=None, anchor_cache=None, continue_verified_hardware=None,
                            )
                            window(worker, device, packages)
                        rows = read_window(windows, "B", method, seed)
                        run = seq._json(output / "run_contract.json")
                        complete = seq._json(output / "completed.json")
                        if (rows is None or not same_uuid(run["gpu_uuid"], gpu_uuid) or run["cuda_environment"] != packages
                                or run["gpu"] != stage_a["gpu"] or complete["auxiliary_reused_fits"]
                                or complete["auxiliary_new_fits"] != (6 if method == "hybrid" else 0)):
                            raise RuntimeError(f"window does not match the same-device Stage B contract: {key}")
                    except Exception:
                        atomic_json(state, {"status": "FAILED", "current": key, "completed": finished})
                        raise
                    finished.append(key)
                    print(f"A100 B COMPLETE {len(finished)}/{len(plan)} {key}", flush=True)
        atomic_json(state, {"status": "COMPLETE", "completed": finished, "main_fits": 45, "new_auxiliary_fits": 30})


if __name__ == "__main__":
    main()
