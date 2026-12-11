"""Continue admitted Scientific L429 archives with the unchanged Current-U IVR runner."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
from pathlib import Path
import subprocess
import time

import numpy as np
from threadpoolctl import threadpool_limits

from research.llm_numerical_revision_stagewise_20261206 import continuation as history
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import once, read


original = history.original
cuda, seq, v3, v4 = history.cuda, history.seq, history.v3, history.v4
START, END = 3, 5


@contextmanager
def physical_lease(lock_path, gpu):
    with lock_path.open('rb') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        processes = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True,
        )
        if any(line.split(',')[0].strip() == gpu for line in processes.splitlines()):
            raise RuntimeError('physical GPU already has a CUDA process')
        yield


def admitted_device(source, packages, gpu, parity_path):
    contract_path = source / "contract.json"
    contract = read(contract_path)
    program = {name: history.sha(Path(original.__file__).with_name(name)) for name in contract["code"]}
    route = source / "qualification_release.json"
    if (read(source / "status.json")["status"] != "COMPLETE"
            or contract["code"] != program or contract["training_source"] != seq.code_hashes()
            or contract["packages"] != packages or contract["test_truth_access_count"] != 0
            or contract["qualification_sha256"] != history.sha(route)
            or contract["seeds"] != list(history.SEEDS) or contract["arms"] != original.ARMS
            or contract["budgets"] != [333, 365, 397, 429]):
        raise RuntimeError("Task D source contract mismatch")
    if gpu != contract["gpu_uuid"]:
        parity = read(parity_path)
        required = {"status": "PASS", "gpu_uuid": gpu, "reference_gpu_uuid": contract["gpu_uuid"],
                    "source_contract_sha256": history.sha(contract_path), "packages": packages,
                    "training_source": contract["training_source"], "passed_seeds": list(history.SEEDS),
                    "seeds": list(history.SEEDS), "test_truth_access_count": 0,
                    "newly_revealed_candidate_labels": 0, "mean_absolute_combined_nrmse_delta": 0.0}
        if any(parity.get(key) != value for key, value in required.items()):
            raise RuntimeError("the alternate physical GPU lacks Task D parity")
        for seed in history.SEEDS:
            file = parity_path.parent / f"seed_{seed}" / "seed_parity.json"
            if (history.sha(file) != parity["per_seed_receipts_sha256"][str(seed)]
                    or not read(file)["seed_pass"]):
                raise RuntimeError(f"seed {seed} does not have a qualified parity refit")
    return contract


def run_seed(args, contract, packages, gpu):
    stage_contract = read(args.stage_a / "queue_contract.json")
    v3.verify_frozen_config(stage_contract)
    path = args.output / "counterfactual_s_origin"
    context = seq.SequentialSeedContext(
        args.seed, original.admission.formal_partition(args.seed), path / "contexts" / str(args.seed),
        original.PREREG,
    )
    admitted, origin_fit, _, verified_source_receipts = history.read_origin(args, context, stage_contract)
    archive = read(args.admission)
    entries = [row for row in archive["states"] if row["seed"] == args.seed and row["origin"] == "S"]
    if (archive["archive_contract_sha256"]["task_d"] != history.sha(args.source / "contract.json")
            or len(entries) != 1 or entries[0]["archive_status"] != "VERIFIED"
            or entries[0]["a1_prefix_status"] != "VERIFIED"
            or entries[0]["task_d_fit_nodes"]["429"]["fit_receipt_sha256"] != admitted["source_receipt_sha256"]):
        raise RuntimeError("scientific prefix did not pass the L429 GPFS admission audit")
    metadata = {
        "seed": args.seed, "experiment_lane": "historical-development", "origin_strategy": "S",
        "executed_strategy": "N", "budgets": [429, 461, 493], "source_fit_receipts": verified_source_receipts,
        "checkpoint": admitted["fit"]["checkpoint_sha256"], "source_gpu_uuid": contract["gpu_uuid"],
        "physical_gpu_uuid": gpu, "packages": packages, "task_d_contract_sha256": history.sha(args.source / "contract.json"),
        "bridge_sha256": history.sha(args.parity) if gpu != contract["gpu_uuid"] else None,
        "archive_admission_sha256": history.sha(args.admission),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "ivr_source_sha256": {name: history.sha(v4.STUDY / name) for name in v4.SOURCE_FILES},
        "gradient_configuration": cuda.CONFIG["acquisition"]["gradient"],
        "test_truth_access_count": 0, "api_requests": 0,
    }
    once(path / f"seed_{args.seed}_contract.json", metadata)
    branch = v4.PairedTrajectory(
        "current_ivr", context, path / "rounds" / f"N-{args.seed}", args.anchor_root, admitted, START, {},
    )
    current = branch.fit_current()
    for metric in ("combined_normalized_rmse", "V1_rmse", "V2_rmse"):
        if not np.isclose(current["validation"][metric], origin_fit["validation"][metric], rtol=0, atol=2e-7):
            raise RuntimeError(f"L429 bridged prediction differs in {metric}")
    branch.restore(END)
    while branch.round < END:
        if time.time() + 480 >= args.deadline:
            raise SystemExit("insufficient time for another full B32")
        branch.step()
        print(branch.progress(), flush=True)
    summary = []
    for index in range(START, END + 1):
        root = branch.root / f"round_{index:02d}"
        fit = read(root / "fit_receipt.json")
        summary.append({
            "budget": fit["active_labels"], "development": fit["validation"],
            "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
            "fit_receipt_sha256": history.sha(root / "fit_receipt.json"),
            "fit_wall_seconds": fit["fit_wall_seconds"],
            "acquisition": read(root / "acquisition_artifacts" / "contract.json")["audit"]
            if index < END else None,
        })
    once(path / f"seed_{args.seed}_complete.json", {"contract": metadata, "curve": summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "stage-a", "anchor-root", "lease-root", "parity", "admission"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--seed", type=int, choices=history.SEEDS, required=True)
    parser.add_argument("--deadline", required=True, type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.output.is_relative_to(args.source) or args.source.is_relative_to(args.output):
        parser.error("run output must be disjoint from original Task D")
    gpu = cuda.bind_cuda_before_runtime(args.gpu)
    original.check_inputs()
    _, packages = cuda.legacy_adapter().frozen_inputs()
    contract = admitted_device(args.source, packages, gpu, args.parity)
    locks = list(args.lease_root.glob('physical-gpu-*.lock'))
    if args.lease_root.name != gpu or len(locks) != 1 or not locks[0].is_file():
        parser.error("the lock must be the canonical physical GPU lock")
    if args.check_only:
        print({"physical_gpu_uuid": gpu, "packages": packages, "archive_contract": "PASS",
               "lease": locks[0].name}, flush=True)
        return
    with physical_lease(locks[0], gpu):
        legacy = cuda.legacy_adapter()
        device = legacy.configure_device()
        cuda.verified_cuda_uuid(device, gpu)
        with legacy.cuda_adapter(device), threadpool_limits(2):
            run_seed(args, contract, packages, gpu)


if __name__ == "__main__":
    main()
