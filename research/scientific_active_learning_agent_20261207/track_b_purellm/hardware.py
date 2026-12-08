"""Qualify another A100 against all five frozen Task D P0 L365 fits."""

import argparse
import fcntl
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from studies.active_learning.numerical_al_v3_long_horizon_20261129 import qualify_second_a100 as replay

from .runner import SEEDS, once, read, sha, source


METHOD = source.ARMS["B"]
ROUND = 1


def prepared_replay(args, seed, output):
    context = source.seq.SequentialSeedContext(seed, source.admission.formal_partition(seed),
                                               output / "context", source.PREREG)
    root = args.source / "phase_D" / "rounds" / f"B-{seed}"
    history = read(root / "source.json")
    round0, round1 = (root / f"round_{round_index:02d}" for round_index in (0, ROUND))
    reference_fit_path = round1 / "fit_receipt.json"
    reference_fit = read(reference_fit_path)
    l0, u0, validation = (context.roles[name] for name in ("l0", "u0", "validation"))
    identity = {"method": METHOD, "seed": seed, "round": 0, "active_labels": 333,
                "test_truth_access_count": 0}
    labeled, pool, auxiliary = source.phase_integrity.verify_transition(
        round0, history, identity, round0 / "fit_receipt.json", l0, u0,
        context.data.sample_id.astype(str).to_numpy(), validation,
    )
    if (auxiliary or history["context_hash"] != source.stable_hash(context.context_contract)
            or history["target_scales"] != context.preprocessing["target_scales"]
            or history["training"] != context.training_config(0)
            or any(reference_fit.get(key) != value for key, value in {**identity, "round": ROUND, "active_labels": 365}.items())
            or reference_fit["labeled_ids_hash"] != source.stable_hash(context.ids(labeled))
            or reference_fit["pool_ids_hash"] != source.stable_hash(context.ids(pool))):
        raise RuntimeError(f"seed {seed}: reference fit failed lineage validation")
    source.v3.verify_files(round1, reference_fit["files"])
    store = context.new_method_store()
    selected = context.ids(labeled[len(l0):])
    store.freeze_acquisitions(selected)
    truth = np.vstack((context.l0_truth, store.reveal(selected, "after_acquisition_fit")))
    source.admission._verify_fit(round1, context, history["context_hash"], labeled, truth, reference_fit)
    return replay.Replay(context, labeled, truth, round1 / "model/best.pt", reference_fit["fit"],
                         reference_fit["validation"], {
                             "seed": seed, "method": METHOD, "budget": 365,
                             "fit_receipt_sha256": sha(reference_fit_path),
                             "selection_receipt_sha256": sha(round0 / "selection_receipt.json"),
                             "reveal_receipt_sha256": sha(round0 / "reveal_receipt.json"),
                         }, store.audit)


def qualify(args):
    if args.output.is_relative_to(args.source) or args.source.is_relative_to(args.output):
        raise ValueError("parity output must be disjoint from archived Task D")
    if sha(replay.parity.CONFIG_FILE) != replay.parity.CONFIG_SHA256:
        raise RuntimeError("historical parity thresholds have changed")
    config = read(replay.parity.CONFIG_FILE)
    reference_contract_path = args.source / "contract.json"
    reference = read(reference_contract_path)
    if (reference["arms"]["B"] != METHOD or reference["seeds"] != list(SEEDS)
            or reference["test_truth_access_count"] != 0 or reference["training_source"] != source.seq.code_hashes()):
        raise RuntimeError("archived Task D environment does not match the replay protocol")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    source.check_inputs()
    cuda = source.cuda
    gpu = cuda.bind_cuda_before_runtime(args.gpu)
    if args.lease_root.name != gpu:
        raise RuntimeError("the active A100 must match the shared physical lease")
    legacy = cuda.legacy_adapter()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".parity.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with cuda.physical_gpu_lease(args.lease_root, args.gpu):
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, gpu)
            if packages != reference["packages"] or torch.cuda.get_device_capability(device) != (8, 0):
                raise RuntimeError("parity requires the frozen software and A100 architecture")
            binding = {"gpu_uuid": gpu, "reference_gpu_uuid": reference["gpu_uuid"], "seeds": list(SEEDS),
                       "source_contract_sha256": sha(reference_contract_path),
                       "config_sha256": replay.parity.CONFIG_SHA256, "packages": packages,
                       "training_source": reference["training_source"], "test_truth_access_count": 0}
            once(args.output / "qualification_contract.json", binding)
            records = []
            with legacy.cuda_adapter(device), patch.object(replay, "METHOD", METHOD), patch.object(replay, "ROUND", ROUND):
                for seed in SEEDS:
                    directory = args.output / f"seed_{seed}"
                    plan = prepared_replay(args, seed, directory)
                    runtime = directory / "model"
                    if not (directory / "seed_parity.json").is_file() and cuda.fit_recovery_status(runtime) == "partial":
                        source.v3.seal_attempt(runtime, args.output / "attempts" / directory.name, "partial_task_d_parity_fit")
                    records.append(replay.replay_seed(plan, directory, config))
    status, passed, mean_delta = replay.decide(records, config)
    once(args.output / "hardware_parity.json", {
        **binding, "status": status, "passed_seeds": passed, "parity_refits": len(records),
        "mean_absolute_combined_nrmse_delta": mean_delta, "newly_revealed_candidate_labels": 0,
        "per_seed_receipts_sha256": {str(seed): sha(args.output / f"seed_{seed}" / "seed_parity.json") for seed in SEEDS},
    })
    print(f"Task D L365 hardware parity {status}: {len(passed)}/{len(SEEDS)} seeds, mean NRMSE delta {mean_delta:.8g}")
    return 0 if status == "PASS" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "lease-root", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    return qualify(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
