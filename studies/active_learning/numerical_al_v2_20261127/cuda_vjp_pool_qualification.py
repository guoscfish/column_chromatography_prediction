"""Compare faster CUDA VJPs to sealed full-pool row-oracle banks."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .emcm import emcm_mse
from .gradients import extract_bank
from .posterior import gradient_ivr
from .run_cuda import bind_cuda_before_runtime, legacy_adapter, physical_gpu_lease, verified_cuda_uuid
from .states import CONFIG, PREREG, STUDY, check_inputs, load_model, snapshot

ENGINE = "batched_vjp"
FORWARD_ROWS = 4
BLOCK_VJPS = 4
RELATIVE_FROBENIUS_MAX = 1e-5
SINGLETON_RELATIVE_MAX = 1e-5
SEEDS = (157, 887)


def relative_error(estimate, oracle):
    return float(np.linalg.norm(estimate - oracle) / max(np.linalg.norm(oracle), 1e-30))


def score(bank, n, q50):
    config = CONFIG["acquisition"]
    loss = config["endpoint_weights_on_standardized_q50"]
    ivr = gradient_ivr(bank[n:], bank[:n], bank[n:], prior_precision=config["gradient"]["prior_precision"],
                       observation_noise=config["observation_noise_standardized"], risk_weights=loss)
    change = emcm_mse(q50[0], bank[n:], q50, risk_weights=loss)
    return ivr, change


def compare_seed(args, seed, device):
    output = args.output / f"seed_{seed}"
    context = seq.SequentialSeedContext(seed, seq._partition(seed), output / "context", PREREG)
    labeled, pool, checkpoint, anchor = snapshot(context, args.anchor_root, 0)
    stage = args.stage_a_windows
    round_ivr = stage / f"gradient_ivr32-{seed}" / "round_00"
    round_qbc = stage / f"qbc32-{seed}" / "round_00"
    ivr = seq._json(round_ivr / "round_receipt.json")
    qbc = seq._json(round_qbc / "round_receipt.json")
    selected = seq._json(round_ivr / "acquisition_artifacts/contract.json")
    for arm, receipt in ((round_ivr, ivr), (round_qbc, qbc)):
        seq._assert_protected(arm, receipt["files"])
    for receipt in (ivr, qbc):
        if (receipt["fit"]["checkpoint_sha256"] != anchor["checkpoint_sha256"]
                or receipt["fit"]["checkpoint_state_hash"] != anchor["checkpoint_state_hash"]
                or receipt["labeled_ids_hash"] != anchor["input"]["L_t_ids_hash"]
                or receipt["pool_ids_hash"] != anchor["input"]["U_t_ids_hash"]
                or receipt["test_truth_access_count"] != 0):
            raise RuntimeError("row oracle or ensemble differs from frozen L333 state")
    if (stable_hash(selected) != ivr["acquisition_contract_hash"]
            or selected["ordered_pool_ids_hash"] != anchor["input"]["ordered_U_t_hash"]):
        raise RuntimeError("row oracle is not bound to the archived acquisition")
    oracle_path = round_ivr / "acquisition_artifacts/gradient_bank.npy"
    oracle = np.load(oracle_path, allow_pickle=False)
    scale = np.array([context.preprocessing["target_scales"][t] for t in ("V1", "V2")])
    q50 = np.load(round_qbc / "acquisition_artifacts/member_predictions.npy", allow_pickle=False)[..., [1, 4]] / scale
    current = np.r_[labeled, pool]
    setting = CONFIG["acquisition"]["gradient"]
    key = (setting["sketch_dimension"], seed + setting["projection_seed_offset"])
    model = load_model(checkpoint, anchor["checkpoint_state_hash"])
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    candidate = extract_bank(
        model, zip(*runner.loader_pair(context.atom, context.angle, current, FORWARD_ROWS)),
        current, maps=[key], engine=ENGINE, block_size=BLOCK_VJPS,
    )[key] / scale[None, :, None]
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device)
    error = relative_error(candidate, oracle)
    result = []
    for name, base, fast in zip(("gradient_ivr32", "emcm_mse32"), score(oracle, len(labeled), q50),
                                score(candidate, len(labeled), q50), strict=True):
        base_ids = np.asarray(base["selected_candidate_positions"])
        fast_ids = np.asarray(fast["selected_candidate_positions"])
        result.append({"method": name, "ordered_b32_equal": bool(np.array_equal(base_ids, fast_ids)),
                       "overlap_count": len(set(base_ids) & set(fast_ids)),
                       "singleton_relative_frobenius_error":
                           relative_error(fast["initial_scores"], base["initial_scores"])})
    return {
        "seed": seed, "anchor_checkpoint_sha256": anchor["checkpoint_sha256"],
        "oracle_bank_sha256": sha256_file(oracle_path),
        "oracle_round_receipt_sha256": sha256_file(round_ivr / "round_receipt.json"),
        "canonical_rows": len(current), "relative_frobenius_error": error,
        "max_absolute_error": float(np.max(np.abs(candidate - oracle))),
        "historical_row_oracle_seconds": selected["audit"]["gradient_bank_seconds"],
        "batched_vjp_seconds": seconds, "peak_cuda_allocated_bytes": peak, "selectors": result,
        "pass": error <= RELATIVE_FROBENIUS_MAX and all(
            row["ordered_b32_equal"] and row["singleton_relative_frobenius_error"] <= SINGLETON_RELATIVE_MAX
            for row in result),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, type=int)
    for name in ("anchor-root", "lease-root", "stage-a-windows", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    bind_cuda_before_runtime(args.gpu)
    check_inputs()
    legacy = legacy_adapter()
    args.output.mkdir(parents=True, exist_ok=True)
    with physical_gpu_lease(args.lease_root, args.gpu) as uuid:
        _, _ = legacy.frozen_inputs()
        device = legacy.configure_device()
        verified_cuda_uuid(device, uuid)
        with legacy.cuda_adapter(device):
            results = []
            for seed in SEEDS:
                result = compare_seed(args, seed, device)
                results.append(result)
                atomic_json(args.output / f"seed_{seed}/comparison.json", result)
                print(f"POOL VJP seed {seed}, passed={result['pass']}, "
                      f"{result['batched_vjp_seconds']:.1f} sec", flush=True)
            passed = all(result["pass"] for result in results)
            atomic_json(args.output / "pool_vjp_qualification.json", {
                "status": "PASS" if passed else "NO_GO", "results": results, "seeds": list(SEEDS),
                "gpu_model": torch.cuda.get_device_name(device), "config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"),
                "gradients_sha256": sha256_file(STUDY / "gradients.py"),
                "engine": ENGINE, "forward_rows": FORWARD_ROWS, "vjp_block_size": BLOCK_VJPS,
                "relative_frobenius_max": RELATIVE_FROBENIUS_MAX,
                "singleton_relative_max": SINGLETON_RELATIVE_MAX, "new_fits": 0, "test_truth_access_count": 0,
            })
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
