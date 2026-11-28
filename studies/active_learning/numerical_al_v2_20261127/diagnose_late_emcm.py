"""Replay EMCM-MSE on the same late Random states with source-bound K3 predictions."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.benchmark_protocol import initialization_seed, seed_config
from src.qgeognn_al.active_learning_v2.cache import array_hash
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .diagnose_late_posteriors import (
    BATCH, FROZEN, FROZEN_SHA256, GRADIENT, RISK, ROUNDS, SEEDS,
    common_binding, get_capture, same_partition, state_path,
)
from .emcm import emcm_mse
from .ensemble_diagnostics import _corr
from .posterior import ensemble_factors, posterior_ivr, qbc_scores
from .states import STUDY, check_inputs

MATCH_ATOL_ML = 0.0005
MATCH_RTOL = 1e-5
OUTPUT_COLUMNS = [f"V{i}_{q}" for i in (1, 2) for q in ("q10", "q50", "q90")]


def load_state(seed, source_round, capture_path, ensemble_path, core):
    binding = common_binding(seed, source_round)
    gradient_receipt, base = get_capture(
        capture_path, binding, ("labeled", "pool", "validation", "gradient_sketch", "predictions")
    )
    ensemble_receipt, ensemble = get_capture(
        ensemble_path, binding, ("labeled", "pool", "validation", "labeled_ids",
                                 "pool_ids", "validation_ids", "predictions")
    )
    if (
        core["binding"] != binding or core["capture_arrays_sha256"] != gradient_receipt["arrays_sha256"]
        or core["capture_receipt_sha256"] != sha256_file(capture_path / "receipt.json")
        or not all(np.array_equal(ensemble[key], base[key]) for key in ("labeled", "pool", "validation"))
    ):
        raise RuntimeError("gradient/committee receipts refer to different frozen states")
    if (
        gradient_receipt["member_checkpoint_sha256"] != [binding["source_checkpoint_sha256"]]
        or gradient_receipt["new_code_sha256"]["gradients.py"] != sha256_file(STUDY / "gradients.py")
        or gradient_receipt["new_code_sha256"]["FROZEN_CONFIG.json"] != sha256_file(STUDY / "FROZEN_CONFIG.json")
        or gradient_receipt["cpu_fits_performed"] or gradient_receipt["cuda_fits_performed"]
    ):
        raise RuntimeError("invalid no-fit raw gradient capture")
    partition = seq._partition(seed).set_index("canonical_index", verify_integrity=True)
    l, u, v = (partition.loc[base[key], "sample_id"].astype(str).tolist()
               for key in ("labeled", "pool", "validation"))
    same_partition(ensemble, seed, u, l, v)
    if (
        len(l) != binding["labels"] or len(u) != binding["pool_rows"]
        or stable_hash(l) != binding["ordered_L_t_hash"] or stable_hash(u) != binding["ordered_U_t_hash"]
        or ids_hash(l) != binding["L_t_ids_hash"] or ids_hash(u) != binding["U_t_ids_hash"]
        or ids_hash(v) != ensemble_receipt["validation_ids_hash"]
        or stable_hash(v) != ensemble_receipt["ordered_validation_ids_hash"]
        or len(set(l + u + v)) != len(l) + len(u) + len(v)
    ):
        raise RuntimeError("ordered candidate, labeled or validation identities differ")

    raw = ensemble["predictions"]
    k = 3
    members = ensemble_receipt["members"]
    checkpoints = ensemble_receipt["member_checkpoint_sha256"]
    if (
        base["predictions"].shape != (1, len(u) + len(v), 6)
        or base["gradient_sketch"].shape != (len(l) + len(u), 2, GRADIENT["sketch_dimension"])
        or raw.shape != (k, len(u) + len(v), 6) or not np.isfinite(raw).all()
        or len(members) != k or len(checkpoints) != k or len(set(checkpoints)) != k
        or checkpoints[0] != binding["source_checkpoint_sha256"]
        or members[0]["checkpoint_state_hash"] != binding["source_checkpoint_state_hash"]
        or ensemble_receipt["ensemble_size"] != k or ensemble_receipt["prediction_units"] != "mL"
        or ensemble_receipt["prediction_columns"] != OUTPUT_COLUMNS
        or ensemble_receipt["prediction_role"] != "current_U_t_then_validation"
        or not ensemble_receipt["deterministic_algorithms"]
        or not ensemble_receipt["gpu_name"].startswith("NVIDIA A100")
    ):
        raise RuntimeError("missing or incompatible raw gradient or real A100 K3 prediction evidence")
    auxiliary_origin = "a100_stage_b_hybrid_reuse" if source_round == 15 else "diagnostic_a100_fit"
    for i, member in enumerate(members):
        origin = auxiliary_origin if i else "historical_random_cuda_anchor"
        if (
            member["member"] != i or member["seed"] != seed or member["source_round"] != source_round
            or member["origin"] != origin or member["reused"] != (i == 0 or source_round == 15)
            or member["test_truth_access_count"] or member["checkpoint_sha256"] != checkpoints[i]
            or member["initialization_seed"] != initialization_seed(seed, i)
            or member["training_seed"] != seed_config(seed, i)["seed"]
            or member["train_ids_hash"] != binding["L_t_ids_hash"] or member["validation_ids_hash"] != ids_hash(v)
            or member["ordered_prediction_ids_hash"] != stable_hash(u + v)
            or member["prediction_sha256"] != array_hash(raw[i])
        ):
            raise RuntimeError(f"committee member {i} is not a sealed prediction from this state")
    if source_round == 15 and any(not ensemble_receipt.get(field) for field in (
        "stage_b_queue_contract_sha256", "stage_b_run_contract_sha256", "stage_b_round_receipt_sha256",
        "stage_b_acquisition_contract_sha256",
    )):
        raise RuntimeError("L813 K3 reuse is missing sealed Stage B evidence")
    cpu = base["predictions"][0, :len(u)][:, [1, 4]]
    member_q50 = raw[:, :len(u), [1, 4]].astype(np.float64)
    if not np.allclose(cpu, member_q50[0], rtol=MATCH_RTOL, atol=MATCH_ATOL_ML):
        raise RuntimeError("member-zero q50 differs between the CPU gradient and A100 committee captures")
    scales = np.asarray([binding["endpoint_scales"][key] for key in ("V1", "V2")])
    return {
        "binding": binding, "pool_ids": np.asarray(u), "pool_indices": base["pool"],
        "q50": member_q50 / scales, "cpu_main_q50": cpu / scales,
        "gradient": base["gradient_sketch"][len(l):].astype(np.float64) / scales[None, :, None],
        "max_abs_member0_cpu_a100_q50_delta_ml": float(np.max(np.abs(cpu - member_q50[0]))),
        "gradient_receipt_sha256": core["capture_receipt_sha256"],
        "gradient_arrays_sha256": gradient_receipt["arrays_sha256"],
        "committee_receipt_sha256": sha256_file(ensemble_path / "receipt.json"),
        "committee_arrays_sha256": ensemble_receipt["arrays_sha256"],
        "member_checkpoint_sha256": checkpoints,
    }


def stable_rank(scores):
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return order, ranks


def analyze(state, grad_ivrs, noise):
    q50 = state["q50"]
    posterior = ensemble_factors(q50)
    qbc = qbc_scores(posterior, risk_weights=RISK)
    ivr = posterior_ivr(posterior, posterior, BATCH, observation_noise=noise, risk_weights=RISK)
    emcm = emcm_mse(q50[0], state["gradient"], q50, BATCH, risk_weights=RISK)
    cpu_sensitivity = emcm_mse(state["cpu_main_q50"], state["gradient"], q50, BATCH, risk_weights=RISK)
    choices = np.asarray(emcm["selected_candidate_positions"])
    qbc_order, qbc_ranking = stable_rank(qbc)
    _, ivr_ranking = stable_rank(ivr["initial_scores"])
    _, emcm_ranking = stable_rank(emcm["initial_scores"])
    reduction = posterior_ivr(
        posterior, posterior, BATCH, observation_noise=noise, risk_weights=RISK,
        selected_candidate_positions=choices,
    )["audit"]
    def overlap(left, right):
        return len(set(left) & set(right))

    initial = reduction["initial_risk"]
    binding = state["binding"]
    identity = {key: binding[key] for key in ("seed", "source_round", "labels")}
    pool = pd.DataFrame({
        **identity, "candidate_position": np.arange(len(qbc)), "canonical_index": state["pool_indices"],
        "sample_id": state["pool_ids"], "emcm_score": emcm["initial_scores"], "emcm_rank": emcm_ranking,
        "expected_direction_norm": emcm["expected_gradient_direction_norm"],
        "qbc_score": qbc, "qbc_rank": qbc_ranking,
        "ensemble_ivr_singleton_score": ivr["initial_scores"], "ensemble_ivr_singleton_rank": ivr_ranking,
    })
    selected = pool.iloc[choices].copy()
    selected["batch_rank"] = np.arange(1, BATCH + 1)
    summary = {
        **identity, **emcm["audit"],
        "mean_B32_expected_norm": float(selected.emcm_score.mean()),
        "mean_B32_norm_of_expected_direction": float(selected.expected_direction_norm.mean()),
        "EMCM_QBC_Spearman": _corr(emcm["initial_scores"], qbc),
        "EMCM_ensemble_IVR_singleton_Spearman": _corr(emcm["initial_scores"], ivr["initial_scores"]),
        "B32_overlap_QBC": overlap(choices, qbc_order[:BATCH]),
        "B32_overlap_ensemble_IVR": overlap(choices, ivr["selected_candidate_positions"]),
        "B32_overlap_gradient_IVR": overlap(selected.sample_id, grad_ivrs),
        "same_posterior_EMCM_fraction_risk_reduced": 1 - reduction["final_risk"] / initial if initial else None,
        "same_posterior_IVR_fraction_risk_reduced": 1 - ivr["audit"]["final_risk"] / initial if initial else None,
        "CPU_main_q50_sensitivity_B32_overlap": overlap(choices, cpu_sensitivity["selected_candidate_positions"]),
        "CPU_main_q50_sensitivity_order_equal": choices.tolist() == cpu_sensitivity["selected_candidate_positions"],
        "max_abs_member0_cpu_a100_q50_delta_ml": state["max_abs_member0_cpu_a100_q50_delta_ml"],
        "selection_id_ordered_hash": stable_hash(selected.sample_id.tolist()),
    }
    return summary, pool, selected, emcm["expected_gradient_direction"][choices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture-root", "ensemble-root", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--late-core", type=Path, default=STUDY / "late_posteriors")
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--round", type=int, choices=ROUNDS, action="append")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if any(args.output.is_relative_to(path.resolve()) for path in (
        args.capture_root, args.ensemble_root, args.late_core,
    )):
        parser.error("use an output directory separate from the sealed input bundles")
    if sha256_file(FROZEN) != FROZEN_SHA256:
        raise RuntimeError("the frozen late-state design changed")
    check_inputs()
    config = seq._json(FROZEN)
    noise = np.asarray(config["ensemble"]["noise"])
    core = seq._json(args.late_core / "receipt.json")
    if core["source_sha256"][FROZEN.name] != FROZEN_SHA256:
        raise RuntimeError("core result uses a different diagnostic design")
    selected_path = args.late_core / "selected.csv"
    if sha256_file(selected_path) != core["artifact_sha256"]["selected.csv"]:
        raise RuntimeError("the late core selected-row artifact changed")
    core_by_key = {(s["binding"]["seed"], s["binding"]["source_round"]): s for s in core["states"]}
    grad = pd.read_csv(selected_path, dtype={"sample_id": str})
    grad = grad[grad.scenario.eq("stage_a_raw_no_rms")]
    results, pools, selected, directions, status = [], [], [], {}, []
    started = time.perf_counter()
    for seed in args.seed or SEEDS:
        for source_round in args.round or ROUNDS:
            key = (seed, source_round)
            capture = state_path(args.capture_root, *key)
            ensemble = state_path(args.ensemble_root, *key)
            if not (ensemble / "receipt.json").exists():
                status.append({"seed": seed, "source_round": source_round, "status": "NOT RUN_NO_MATCHED_K3_CAPTURE"})
                continue
            state = load_state(*key, capture, ensemble, core_by_key[key])
            rows = grad[(grad.seed == seed) & (grad.source_round == source_round)].sort_values("rank")
            if len(rows) != BATCH or rows.sample_id.nunique() != BATCH or not set(rows.sample_id) <= set(state["pool_ids"]):
                raise RuntimeError("core Gradient-IVR does not supply a valid B32 from the same state")
            summary, pool, batch, direction = analyze(state, rows.sample_id.tolist(), noise)
            results.append(summary)
            pools.append(pool)
            selected.append(batch)
            directions[capture.name] = direction
            status.append({
                "status": "REPLAYED_MATCHED_K3",
                **{key: value for key, value in state.items() if key.endswith("_sha256") or key == "binding"},
                "selection_id_ordered_hash": summary["selection_id_ordered_hash"],
            })
            print(f"EMCM-MSE replay {capture.name}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    receipt_path = args.output / "receipt.json"
    if receipt_path.exists():
        previous = seq._json(receipt_path)
        previous_matches = {
            (row["binding"]["seed"], row["binding"]["source_round"])
            for row in previous["states"] if row["status"] == "REPLAYED_MATCHED_K3"
        }
        current_matches = {(row["seed"], row["source_round"]) for row in results}
        if not previous_matches <= current_matches:
            raise RuntimeError("use a separate output directory for a subset of existing matched states")
    artifacts = {}
    if results:
        for name, table in (("summary", pd.DataFrame(results)), ("pool_rankings", pd.concat(pools)),
                            ("selected", pd.concat(selected))):
            path = args.output / f"{name}.csv"
            table.to_csv(path, index=False)
            artifacts[path.name] = sha256_file(path)
        path = args.output / "selected_expected_directions.npz"
        np.savez_compressed(path, **directions)
        artifacts[path.name] = sha256_file(path)
    atomic_json(receipt_path, {
        "status": "COMPLETE" if len(results) == len(status) else "PARTIAL" if results else "NOT RUN",
        "states": status, "completed": len(results), "test_truth_accesses": 0, "unrevealed_candidate_label_accesses": 0,
        "new_qgeognn_fits": 0, "gpu_kernels_launched": 0, "cpu_seconds": time.perf_counter() - started,
        "core_receipt_sha256": sha256_file(args.late_core / "receipt.json"), "artifact_sha256": artifacts,
        "source_sha256": {name: sha256_file(STUDY / name) for name in (
            Path(__file__).name, "diagnose_late_posteriors.py", "emcm.py", "posterior.py", "gradients.py", FROZEN.name,
        )},
        "boundary": "Frozen selection replay on historical member zero and independently fit or sealed reused A100 members.",
        "main_q50_cpu_a100_matching_tolerance": {"absolute_mL": MATCH_ATOL_ML, "relative": MATCH_RTOL},
    })


if __name__ == "__main__":
    main()
