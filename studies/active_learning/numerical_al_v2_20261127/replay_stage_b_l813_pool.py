"""Score the sealed Stage B Hybrid L813 committee on its own A100 acquisition support."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.benchmark_protocol import initialization_seed
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .diagnose_late_emcm import MATCH_ATOL_ML, MATCH_RTOL, stable_rank
from .diagnose_late_posteriors import (
    BATCH, FROZEN, FROZEN_SHA256, GRADIENT, RISK, SEEDS,
    common_binding, factor_record, get_capture, state_path,
)
from .emcm import emcm_mse
from .ensemble_diagnostics import _corr, _dev_checks, _pool_cross_row
from .posterior import ensemble_factors, gaussian_epig_scores, posterior_ivr, qbc_scores
from .run_a100_ensemble_diagnostics import check_plan, protected_file, same_uuid, verify_member_fit, verify_stage_a, verify_stage_b_queue
from .run_cuda import verify_outgoing
from .states import CONFIG, PREREG, STUDY, archive_record, check_inputs, load_model, snapshot

ROUND = CONFIG["stage_b"]["source_round"]
A100_STAGE_A = STUDY / "receipts/a100_stage_a/full/queue_contract.json"


def load_stage_b_state(root, capture_root, queue, seed):
    binding = common_binding(seed, ROUND)
    anchor = archive_record(seed, "random", f"round_{ROUND:02d}/contract.json")
    source = anchor["input"]
    captured = state_path(capture_root, seed, ROUND)
    gradient_receipt, arrays = get_capture(
        captured, binding, ("labeled", "pool", "validation", "gradient_sketch", "predictions")
    )
    if (
        gradient_receipt["member_checkpoint_sha256"] != [anchor["checkpoint_sha256"]]
        or gradient_receipt["new_code_sha256"]["gradients.py"] != sha256_file(STUDY / "gradients.py")
        or gradient_receipt["new_code_sha256"]["FROZEN_CONFIG.json"] != sha256_file(STUDY / "FROZEN_CONFIG.json")
        or gradient_receipt["cuda_fits_performed"] or gradient_receipt["cpu_fits_performed"]
    ):
        raise RuntimeError("the CPU gradient bank must be a frozen historical checkpoint capture")
    partition = seq._partition(seed).set_index("canonical_index", verify_integrity=True)
    l, u, v = (partition.loc[arrays[key], "sample_id"].astype(str).tolist()
               for key in ("labeled", "pool", "validation"))
    if (
        len(l) != binding["labels"] or len(u) != binding["pool_rows"] or len(v) != 416
        or stable_hash(l) != binding["ordered_L_t_hash"] or stable_hash(u) != binding["ordered_U_t_hash"]
        or ids_hash(l) != binding["L_t_ids_hash"] or ids_hash(u) != binding["U_t_ids_hash"]
        or len(set(l + u + v)) != len(l) + len(u) + len(v)
        or set(partition.loc[arrays["validation"], "role"]) != {"validation"}
        or arrays["gradient_sketch"].shape != (len(l) + len(u), 2, GRADIENT["sketch_dimension"])
        or arrays["predictions"].shape != (1, len(u) + len(v), 6)
    ):
        raise RuntimeError("CPU gradients or QGeoGNN predictions do not match the ordered L813 state")

    window = root / "windows" / f"hybrid-{seed}"
    directory = window / f"round_{ROUND:02d}"
    run_path, round_path = window / "run_contract.json", directory / "round_receipt.json"
    run, receipt = seq._json(run_path), seq._json(round_path)
    if (
        (run["seed"], run["method"], run["stage"]) != (seed, "hybrid", "B")
        or run["source_checkpoint_sha256"] != anchor["checkpoint_sha256"]
        or queue["anchor_checkpoint_sha256"][str(seed)] != anchor["checkpoint_sha256"]
        or run["source_round_hash"] != binding["source_receipt_hash"]
        or run["gpu"] != queue["gpu"] or not same_uuid(run["gpu_uuid"], queue["gpu_uuid"])
        or run["cuda_environment"] != queue["packages"] or run["training"] != source["training_config"]
        or run["protocol_sha256"] != queue["frozen_config_sha256"] or run["budgets"] != queue["budgets"]
        or run["vjp_proof_sha256"] is not None or run["test_label_access_count"]
        or (receipt["seed"], receipt["method"], receipt["stage"]) != (seed, "hybrid", "B")
        or receipt["active_labels"] != len(l) or receipt["fit"] != anchor or receipt["test_truth_access_count"]
        or receipt["labeled_ids_hash"] != ids_hash(l) or receipt["pool_ids_hash"] != ids_hash(u)
    ):
        raise RuntimeError("Stage B Hybrid window does not bind the same GPU, protocol, and Random L813 state")
    acquire_path = protected_file(directory, receipt["files"], "acquisition_artifacts/contract.json")
    selected_key = "acquisition_artifacts/selected_next_batch.csv"
    selected_path = protected_file(directory, receipt["files"], selected_key)
    acquisition = seq._json(acquire_path)
    verify_outgoing(directory, receipt)
    if (
        (acquisition["method"], acquisition["outer_seed"], acquisition["source_round"]) != ("hybrid", seed, ROUND)
        or acquisition["source_checkpoint_sha256"] != anchor["checkpoint_sha256"]
        or acquisition["source_checkpoint_state_hash"] != anchor["checkpoint_state_hash"]
        or acquisition["ordered_labeled_ids_hash"] != binding["ordered_L_t_hash"]
        or acquisition["ordered_pool_ids_hash"] != binding["ordered_U_t_hash"]
    ):
        raise RuntimeError("saved acquisition metadata changes the frozen state")
    prediction_key = "acquisition_artifacts/member_predictions.npy"
    path = protected_file(directory, receipt["files"], prediction_key)
    if sha256_file(path) != acquisition["files"][prediction_key]:
        raise RuntimeError("actual A100 committee array differs from the acquisition contract")
    predictions = np.load(path, allow_pickle=False)
    if predictions.shape != (3, len(u), 6) or predictions.dtype != np.float32 or not np.isfinite(predictions).all():
        raise RuntimeError("the sealed committee array must be finite K3 × U × six outputs")
    selected = pd.read_csv(selected_path, dtype={"sample_id": str})
    positions = selected.pool_position.to_numpy(dtype=int)
    if (
        len(positions) != BATCH or len(set(positions)) != BATCH or not np.all((0 <= positions) & (positions < len(u)))
        or selected.selection_order.to_numpy().tolist() != list(range(BATCH))
        or selected.canonical_index.tolist() != arrays["pool"][positions].tolist()
        or selected.sample_id.tolist() != [u[i] for i in positions]
    ):
        raise RuntimeError("actual Hybrid B32 does not align with the candidate tensor")
    fit_audits, fit_provenance = [], []
    if len(receipt["auxiliary_fits"]) != 2:
        raise RuntimeError("K3 must have exactly two freshly fitted Stage B L813 auxiliary members")
    for member, enrolled in enumerate(receipt["auxiliary_fits"], 1):
        relative = f"acquisition_artifacts/ensemble_member_{member}/fit_audit.json"
        audit_path = protected_file(directory, receipt["files"], relative)
        fit = seq._json(audit_path)
        if (
            enrolled["reused"] or enrolled["member"] != member or enrolled["round"] != ROUND
            or enrolled["method"] != "hybrid" or enrolled["outer_seed"] != seed
            or any(enrolled[k] != v for k, v in fit.items())
            or fit["train_rows"] != len(l) or fit["train_ids_hash"] != ids_hash(l)
            or fit["validation_rows"] != len(v) or fit["validation_ids_hash"] != ids_hash(v)
            or fit["prediction_rows"] != len(u) or fit["test_labels_used_for_fit_or_checkpoint_selection"]
            or fit["test_graph_label_state"] != "zero_sentinel"
            or fit["initialization_seed"] != initialization_seed(seed, member)
            or fit["model_variant"] != "qgeognn_v2" or fit["parameter_count"] != 458952
        ):
            raise RuntimeError("the actual Stage B ensemble member fit differs from the L813 contract")
        fit_audits.append(fit)
        fit_provenance.append({
            "member": member, "training_device": queue["gpu"], "fit_audit_sha256": sha256_file(audit_path),
            "checkpoint_sha256": fit["checkpoint_sha256"], "checkpoint_state_hash": fit["checkpoint_state_hash"],
            "historical_fit_seconds": fit["training_seconds"],
        })
    if len({anchor["checkpoint_sha256"], *(fit["checkpoint_sha256"] for fit in fit_audits)}) != 3:
        raise RuntimeError("the actual K3 must contain three distinct checkpoints")
    scales = np.array([binding["endpoint_scales"][name] for name in ("V1", "V2")])
    q50_a100 = predictions[:, :, [1, 4]].astype(np.float64)
    q50_cpu = arrays["predictions"][0, :len(u)][:, [1, 4]]
    if not np.allclose(q50_cpu, q50_a100[0], rtol=MATCH_RTOL, atol=MATCH_ATOL_ML):
        raise RuntimeError("A100 member zero and CPU gradients' anchor q50 predictions disagree")
    return {
        "binding": binding, "anchor": anchor, "partition": partition, "directory": directory,
        "files": receipt["files"], "labeled": arrays["labeled"], "pool": arrays["pool"],
        "validation": arrays["validation"], "pool_ids": np.asarray(u), "scales": scales,
        "q50": q50_a100 / scales, "validation_main_q50_cpu": arrays["predictions"][0, len(u):][:, [1, 4]] / scales,
        "gradient": arrays["gradient_sketch"][len(l):] / scales[None, :, None],
        "hybrid_positions": positions, "fit_audits": fit_audits,
        "provenance": {
            **binding, "stage_b_window_contract_sha256": sha256_file(run_path),
            "stage_b_round_receipt_sha256": sha256_file(round_path),
            "stage_b_acquisition_contract_sha256": sha256_file(acquire_path),
            "a100_member_predictions_sha256": sha256_file(path),
            "cpu_gradient_arrays_sha256": gradient_receipt["arrays_sha256"],
            "cpu_gradient_receipt_sha256": sha256_file(captured / "receipt.json"),
            "max_abs_member0_cpu_a100_q50_delta_ml": float(np.max(np.abs(q50_cpu - q50_a100[0]))),
            "members": [{"member": 0, "training_device": "historical RTX 3090",
                         "checkpoint_sha256": anchor["checkpoint_sha256"],
                         "checkpoint_state_hash": anchor["checkpoint_state_hash"]}, *fit_provenance],
        },
    }


def analyze_pool(state, setup):
    seed = state["binding"]["seed"]
    q50 = state["q50"]
    f = ensemble_factors(q50)
    noise = np.asarray(setup["ensemble"]["noise"])
    ivr = posterior_ivr(f, f, BATCH, observation_noise=noise, risk_weights=RISK)
    rng = np.random.default_rng(seed + setup["ensemble"]["epig_reference_seed_offset"])
    reference = np.sort(rng.choice(len(f), setup["ensemble"]["epig_reference_size"], replace=False))
    emcm = emcm_mse(q50[0], state["gradient"], q50, BATCH, risk_weights=RISK)
    scores = {
        "qbc": qbc_scores(f, risk_weights=RISK),
        "ensemble_ivr": ivr["initial_scores"],
        "gaussian_epig": gaussian_epig_scores(f, f[reference], observation_noise=noise),
        "emcm_mse": emcm["initial_scores"],
    }
    rankings = {name: stable_rank(score) for name, score in scores.items()}
    positions = {
        "qbc": rankings["qbc"][0][:BATCH],
        "ensemble_ivr": ivr["selected_candidate_positions"],
        "gaussian_epig": rankings["gaussian_epig"][0][:BATCH],
        "emcm_mse": emcm["selected_candidate_positions"],
        "hybrid_sealed": state["hybrid_positions"],
    }
    pool = pd.DataFrame({
        "seed": seed, "source_round": ROUND, "labels": state["binding"]["labels"],
        "candidate_position": np.arange(len(f)), "canonical_index": state["pool"],
        "sample_id": state["pool_ids"], "expected_emcm_direction_norm": emcm["expected_gradient_direction_norm"],
    })
    for name, values in scores.items():
        pool[f"{name}_singleton_score"] = values
        pool[f"{name}_singleton_rank"] = rankings[name][1]
    summary = {
        "seed": seed, "source_round": ROUND, "labels": state["binding"]["labels"],
        **factor_record(f, noise, ivr, ivr), **_pool_cross_row(seed, f), **emcm["audit"],
        "emcm_qbc_spearman": _corr(scores["emcm_mse"], scores["qbc"]),
        "emcm_ivr_singleton_spearman": _corr(scores["emcm_mse"], scores["ensemble_ivr"]),
        "qbc_ivr_singleton_spearman": _corr(scores["qbc"], scores["ensemble_ivr"]),
        "gaussian_epig_ivr_singleton_spearman": _corr(scores["gaussian_epig"], scores["ensemble_ivr"]),
        "epig_reference_ids_hash": stable_hash(state["pool_ids"][reference].tolist()),
        "hybrid_emcm_B32_overlap": len(set(positions["hybrid_sealed"]) & set(positions["emcm_mse"])),
        "hybrid_ensemble_ivr_B32_overlap": len(set(positions["hybrid_sealed"]) & set(positions["ensemble_ivr"])),
    }
    batches, residual = [], []
    for name, selected in positions.items():
        frame = pool.iloc[list(selected)].copy()
        frame.insert(3, "method", name)
        frame.insert(4, "batch_position", np.arange(1, BATCH + 1))
        batches.append(frame)
        result = ivr if name == "ensemble_ivr" else posterior_ivr(
            f, f, BATCH, observation_noise=noise, risk_weights=RISK, selected_candidate_positions=selected,
        )
        risk = result["audit"]
        residual.append({
            "seed": seed, "method": name, "initial_risk": risk["initial_risk"], "final_risk": risk["final_risk"],
            "own_K3_risk_reduction_fraction": 1 - risk["final_risk"] / risk["initial_risk"] if risk["initial_risk"] else None,
            "B32_ids_ordered_hash": stable_hash(frame.sample_id.tolist()),
        })
    return summary, pool, batches, residual, emcm["expected_gradient_direction"][positions["emcm_mse"]]


def cpu_validation(state, anchor_root, work):
    seed = state["binding"]["seed"]
    context = seq.SequentialSeedContext(seed, seq._partition(seed), work / f"context_{seed}", PREREG)
    labeled, pool, _, original = snapshot(context, anchor_root, ROUND)
    if not np.array_equal(labeled, state["labeled"]) or not np.array_equal(pool, state["pool"]) or original != state["anchor"]:
        raise RuntimeError("CPU validation roster differs from the protected Stage B state")
    v = context.roles["validation"]
    if not np.array_equal(v, state["validation"]):
        raise RuntimeError("CPU validation would evaluate a different set")
    outputs = [state["validation_main_q50_cpu"]]
    for i, fit in enumerate(state["fit_audits"], 1):
        path = protected_file(state["directory"], state["files"], f"acquisition_artifacts/ensemble_member_{i}/best.pt")
        verify_member_fit(fit, path, context, labeled, i, len(pool))
        model = load_model(path, fit["checkpoint_state_hash"])
        predictions, order = runner.predict_outputs(model, context.atom, context.angle, v, batch_size=128)
        if not np.array_equal(order, v):
            raise RuntimeError("CPU validation inference changed the canonical row order")
        outputs.append(predictions[:, [1, 4]] / state["scales"])
    q50 = np.stack(outputs)
    factors = ensemble_factors(q50)
    groups = state["partition"].loc[v, "canonical_smiles"].astype(str).to_numpy()
    truth = context.validation_truth / state["scales"]
    endpoint, joint = _dev_checks(seed, "K3_reused_Stage_B_CPU_validation", q50.mean(axis=0), factors, truth, groups)
    return endpoint, joint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage-b-root", "capture-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--anchor-root", type=Path, help="Required only for optional CPU validation inference")
    parser.add_argument("--cpu-validation", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    args = parser.parse_args()
    if args.cpu_validation and args.anchor_root is None:
        parser.error("--cpu-validation requires --anchor-root")
    if any(args.output.resolve().is_relative_to(path.resolve()) for path in (
        args.stage_b_root, args.capture_root, *([args.anchor_root] if args.anchor_root is not None else []),
    )):
        parser.error("use an output directory separate from the sealed inputs")
    check_inputs()
    plan = check_plan()
    packages, stage_a_hash = verify_stage_a(A100_STAGE_A, plan)
    hardware = {"frozen_config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"), "packages": packages,
                "gpu_name": plan["gpu_model"], "gpu_uuid": plan["gpu_uuid"]}
    queue, queue_hash = verify_stage_b_queue(args.stage_b_root, plan, hardware)
    if sha256_file(FROZEN) != FROZEN_SHA256:
        raise RuntimeError("frozen late-state settings differ")
    setup = seq._json(FROZEN)
    started = time.perf_counter()
    torch.set_num_threads(2)
    summaries, pools, batches, risks, provenance, endpoints, joint, directions = [], [], [], [], [], [], [], {}
    with tempfile.TemporaryDirectory(prefix="numerical-l813-cpu-val-") as work:
        for seed in args.seed or SEEDS:
            state = load_stage_b_state(args.stage_b_root, args.capture_root, queue, seed)
            summary, pool, selected, risk, direction = analyze_pool(state, setup)
            summaries.append(summary)
            pools.append(pool)
            batches.extend(selected)
            risks.extend(risk)
            provenance.append(state["provenance"])
            directions[f"seed_{seed}"] = direction
            if args.cpu_validation:
                marginal, conditional = cpu_validation(state, args.anchor_root, Path(work))
                endpoints.extend(marginal)
                joint.append(conditional)
            print(f"Replayed sealed Stage B L813 seed {seed}; CPU validation={args.cpu_validation}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {"spectrum_and_stability": pd.DataFrame(summaries), "pool_rankings": pd.concat(pools),
              "selected_batches": pd.concat(batches), "same_posterior_batch_risk": pd.DataFrame(risks)}
    if args.cpu_validation:
        tables.update(development_folds=pd.DataFrame(endpoints), development_folds_joint=pd.DataFrame(joint))
    hashes = {}
    for name, table in tables.items():
        output = args.output / f"{name}.csv"
        table.to_csv(output, index=False)
        hashes[output.name] = sha256_file(output)
    vectors = args.output / "selected_emcm_directions.npz"
    np.savez_compressed(vectors, **directions)
    hashes[vectors.name] = sha256_file(vectors)
    atomic_json(args.output / "receipt.json", {
        "source": "Immutable round-15 Hybrid acquisition from the same A100 Stage B experiment",
        "pool_prediction_device": queue["gpu"], "pool_prediction_gpu_uuid": queue["gpu_uuid"],
        "gradient_device": "CPU on the historical main Random checkpoint",
        "validation_prediction_device": "CPU for all three members" if args.cpu_validation else "NOT RUN",
        "qualification": "Exploratory reused-development and frozen pool proxies. No independent qualification.",
        "gpu_kernels_launched": 0, "new_main_fits": 0, "new_auxiliary_fits": 0,
        "test_truth_accesses": 0, "unrevealed_candidate_label_accesses": 0,
        "cpu_auxiliary_validation_inferences": 2 * len(provenance) if args.cpu_validation else 0,
        "cpu_seconds": time.perf_counter() - started, "states": provenance,
        "a100_stage_a_queue_contract_sha256": stage_a_hash, "a100_stage_b_queue_contract_sha256": queue_hash,
        "artifact_sha256": hashes,
        "source_sha256": {name: sha256_file(STUDY / name) for name in (
            Path(__file__).name, "diagnose_late_emcm.py", "diagnose_late_posteriors.py",
            "run_a100_ensemble_diagnostics.py", "ensemble_diagnostics.py", "posterior.py", "emcm.py", FROZEN.name,
        )},
    })


if __name__ == "__main__":
    main()
