"""Stage eligible archived row banks without changing live selection or fit contracts."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import time
from uuid import uuid4

import numpy as np

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from ..numerical_al_v2_20261127 import run_cuda as cuda
from ..numerical_al_v2_20261127.states import PREREG
from ..numerical_al_v3_long_horizon_20261129 import admission, phase_integrity, run_v3

SEEDS = (157, 887, 2357, 6101, 12203)
METHOD = "gradient_ivr32"
BANK = "acquisition_artifacts/gradient_bank.npy"


def checked_bank(root):
    path = root / BANK
    fit_path = root / "fit_receipt.json"
    fit = seq._json(fit_path)
    selection = seq._json(root / "selection_receipt.json")
    audit = selection["acquisition_contract"]["audit"]
    digest = sha256_file(path)
    if (fit["test_truth_access_count"] or selection["test_truth_access_count"]
            or sha256_file(fit_path) != selection["fit_receipt_sha256"]
            or sha256_file(root / "model/best.pt") != fit["fit"]["checkpoint_sha256"]
            or digest != selection["files"][BANK]
            or digest != selection["acquisition_contract"]["files"][BANK]):
        raise RuntimeError(f"Gradient bank detached from original L/U or checkpoint: {path}")
    return path, digest, fit, audit


def gate(args, seed):
    active = args.card / "residual" / "rounds" / f"R0-{seed}"
    origin = args.n0 / "trajectories" / f"N0-{seed}" / "round_00"
    previous = args.stage_a / "windows" / f"{METHOD}-{seed}" / "round_01" / "round_receipt.json"
    after = active / "round_01/fit_receipt.json"
    if not after.is_file():
        return None
    _, own_sha, own, own_audit = checked_bank(active / "round_00")
    _, old_sha, old, _ = checked_bank(origin)
    fresh = seq._json(after)
    archived = seq._json(previous)
    exact = (
        own_sha == old_sha and not own_audit["gradient_cache_reused"]
        and own_audit["gradient_backend"]["engine"] == "row"
        and own["fit"]["checkpoint_sha256"] == old["fit"]["checkpoint_sha256"]
        and (own["labeled_ids_hash"], own["pool_ids_hash"]) == (old["labeled_ids_hash"], old["pool_ids_hash"])
        and fresh["fit"]["checkpoint_state_hash"] == archived["fit"]["checkpoint_state_hash"]
        and sha256_file(active / "round_01/model/best.pt") == fresh["fit"]["checkpoint_sha256"]
    )
    return {"seed": seed, "exact_common_gpu_bank_and_l365_refit": exact, "common_bank_sha256": own_sha,
            "qualified_refit_receipt_sha256": sha256_file(after), "archived_refit_receipt_sha256": sha256_file(previous)}


def store_bank(cache, archive, raw, identity, evidence):
    stem = cache / stable_hash(identity)
    receipt = stem.with_suffix(".json")
    with stem.with_suffix(".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "currently_computing"
        if receipt.is_file():
            return "present"
        temporary = stem.with_suffix(f".{uuid4().hex}.npy")
        raw_path = stem.with_suffix(".npy")
        np.save(temporary, raw, allow_pickle=False)
        temporary.replace(raw_path)
        seq._write_json_once(receipt, {"input": identity, "matrix_sha256": sha256_file(raw_path), "backend": {
            "engine": "archived_exact_row", "original_normalized_bank_sha256": archive,
            "physical_gpu_boundary_proof": evidence,
        }})
    return "staged"


def prepare_seed(args, seed, hardware, evidence):
    context = seq.SequentialSeedContext(seed, admission.formal_partition(seed), args.output / "contexts" / str(seed), PREREG)
    scales = np.asarray([context.preprocessing["target_scales"][name] for name in ("V1", "V2")])
    route = args.v3 / "rounds" / f"{METHOD}-{seed}"
    cache = args.card / "gradient_cache"
    gradient = cuda.CONFIG["acquisition"]["gradient"]
    results = []
    for index in range(args.first_round, args.last_round + 1):
        directory = route / f"round_{index:02d}"
        path, digest, fit, audit = checked_bank(directory)
        if audit["gradient_backend"]["engine"] != "row":
            continue
        labeled = phase_integrity.checked_array(directory, fit, "labeled_indices")
        pool = phase_integrity.checked_array(directory, fit, "unlabeled_indices")
        normalized = np.load(path, allow_pickle=False)
        if (len(labeled) != 333 + 32 * index or not np.array_equal(labeled[:333], context.roles["l0"])
                or stable_hash(context.ids(labeled)) != fit["labeled_ids_hash"]
                or stable_hash(context.ids(pool)) != fit["pool_ids_hash"]
                or not np.array_equal(np.sort(np.r_[labeled, pool]), np.sort(context.outer))
                or normalized.shape != (len(labeled) + len(pool), 2, gradient["sketch_dimension"])
                or not np.isfinite(normalized).all()):
            raise RuntimeError("Historical canonical bank support differs")
        raw = (normalized * scales[None, :, None]).astype(np.float32)
        if not np.array_equal(raw / scales[None, :, None], normalized):
            continue
        identity = {
            "ordered_ids_hash": stable_hash(context.ids(np.r_[labeled, pool])),
            "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
            "mapping": [gradient["sketch_dimension"], seed + gradient["projection_seed_offset"]],
            "code_sha256": sha256_file(cuda.STUDY / "gradients.py"),
            "device_uuid": hardware["gpu_uuid"].removeprefix("GPU-"),
            "torch_version": hardware["packages"]["torch"],
        }
        status = store_bank(cache, digest, raw, identity, evidence)
        results.append({"round": index, "status": status, "source_bank_sha256": digest, "input": identity})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("card", "v3", "stage-a", "n0", "authorization", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--first-round", type=int, default=3)
    parser.add_argument("--last-round", type=int, default=20)
    args = parser.parse_args()
    if not 3 <= args.first_round <= args.last_round <= 35:
        parser.error("Use a sealed intermediate V3 B32 round (3..35)")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.resolve().is_relative_to(archive.resolve()) for archive in (args.v3, args.stage_a, args.n0)):
        parser.error("Outputs must remain outside all historical archives")
    path, phase = phase_integrity.phase_completion(args.v3, 1485, run_v3.METHODS)
    phase_integrity.verify_extension_completion(args.v3, phase, args.authorization)
    hardware = seq._json(args.card / "residual/trajectory_contract.json")["qualified_device"]
    pending = set(SEEDS)
    while pending:
        for seed in sorted(pending):
            evidence = gate(args, seed)
            if evidence is None:
                continue
            if evidence["exact_common_gpu_bank_and_l365_refit"]:
                evidence["eligible_archived_banks"] = prepare_seed(args, seed, hardware, evidence.copy())
            seq._write_json_once(args.output / f"seed_{seed}.json", {
                **evidence, "v3_terminal_sha256": sha256_file(path), "test_truth_access_count": 0,
            })
            pending.remove(seed)
        if pending:
            time.sleep(30)


if __name__ == "__main__":
    main()
