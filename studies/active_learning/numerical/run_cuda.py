"""Run one isolated validation-only B32 window on the qualified CUDA adapter."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import coverage, runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.sequential_acquisition import random_round_batch, validate_trajectory_transition
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.training.predictor import atomic_json

from .emcm import emcm_mse
from .gradients import extract_bank
from .numerical_selectors import population_qbc
from .posterior import ensemble_factors, gradient_ivr, posterior_ivr
from .states import CONFIG, LEGACY_INPUT, PREREG, STUDY, check_inputs, hybrid_anchor_paths, load_model, snapshot


def physical_gpu_uuid(slot):
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    return dict(line.split(", ") for line in listing.splitlines())[str(slot)]


def bind_cuda_before_runtime(slot):
    """Restart with a physical UUID in the environment before importing PyTorch."""
    device_uuid = physical_gpu_uuid(slot)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != device_uuid:
        main = sys.modules["__main__"].__spec__
        if main is None:
            raise RuntimeError("CUDA workers must be launched as Python modules")
        command = [sys.executable, "-m", main.name, *sys.argv[1:]]
        os.execve(sys.executable, command, {**os.environ, "CUDA_VISIBLE_DEVICES": device_uuid})
    return device_uuid


def verified_cuda_uuid(device, expected):
    actual = str(torch.cuda.get_device_properties(device).uuid)
    if actual.lower().removeprefix("gpu-") != expected.lower().removeprefix("gpu-"):
        raise RuntimeError(f"CUDA resolved {actual}; physical lease is for {expected}")
    return actual


@contextmanager
def physical_gpu_lease(lease_root, slot):
    device_uuid = physical_gpu_uuid(slot)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != device_uuid:
        raise RuntimeError("CUDA visibility must be set before entering the GPU lease")
    with (lease_root / f"physical-gpu-{slot}.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"physical GPU {slot} has an active shared lease") from error
        processes = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True
        )
        if any(line.split(",")[0].strip() == device_uuid for line in processes.splitlines()):
            raise RuntimeError(f"physical GPU {slot} has an active compute process")
        yield device_uuid


def legacy_adapter():
    from scripts.studies import run_qgeognn_cuda_three_methods as legacy
    from scripts import benchmark_qgeognn_cuda as benchmark

    for module in (legacy, benchmark):
        path = Path(module.__file__)
        key = str(path.relative_to(legacy.ROOT))
        if sha256_file(path) != LEGACY_INPUT["sha256"][key]:
            raise RuntimeError(f"qualified CUDA adapter source differs: {key}")
    return legacy


def predict(model, context, rows):
    outputs, order = runner.predict_outputs(model, context.atom, context.angle, rows)
    if not np.array_equal(order, rows):
        raise RuntimeError("prediction row order changed")
    return outputs


def verified_vjp_proof(path, gpu_name):
    if path is None:
        return None
    evidence = seq._json(path)
    if (evidence["status"] != "PASS" or evidence["gpu_model"] != gpu_name
            or evidence["config_sha256"] != sha256_file(STUDY / "FROZEN_CONFIG.json")
            or evidence["gradients_sha256"] != sha256_file(STUDY / "gradients.py")
            or evidence["new_fits"] != 0 or evidence["test_truth_access_count"] != 0
            or evidence["engine"] != "batched_vjp" or evidence["forward_rows"] != 4
            or evidence["vjp_block_size"] != 4 or set(evidence["seeds"]) != {157, 887}):
        raise RuntimeError("unqualified VJP acceleration receipt")
    return evidence


def current_gradient_bank(model, context, current, key, checkpoint_hash, *, cache_root=None, proof=None):
    inputs = {
        "ordered_ids_hash": stable_hash(context.ids(current)),
        "checkpoint_sha256": checkpoint_hash,
        "mapping": list(key),
        "code_sha256": sha256_file(STUDY / "gradients.py"),
        "device_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch_version": str(torch.__version__),
    }

    def extract(positions, batch_size, engine, block_size=4):
        return extract_bank(model, zip(*runner.loader_pair(context.atom, context.angle, positions, batch_size)),
                            positions, maps=[key], engine=engine, block_size=block_size)[key]

    def compute():
        if proof is None:
            return extract(current, 1, "row"), {"engine": "row"}
        try:
            fast = extract(current, proof["forward_rows"], proof["engine"], proof["vjp_block_size"])
        except (NotImplementedError, RuntimeError) as error:
            return extract(current, 1, "row"), {"engine": "row_fallback", "failed_engine": str(error)}
        spots = np.linspace(0, len(current) - 1, num=min(32, len(current)), dtype=int)
        oracle = extract(current[spots], 1, "row")
        audited = fast[spots]
        error = float(np.linalg.norm(audited - oracle) / max(np.linalg.norm(oracle), 1e-30))
        if error > proof["relative_frobenius_max"] or not np.allclose(audited, oracle, atol=1e-4, rtol=1e-4):
            return extract(current, 1, "row"), {"engine": "row_fallback", "probe_relative_frobenius_error": error}
        return fast, {"engine": proof["engine"], "probe_relative_frobenius_error": error}

    if cache_root is None:
        gradient, backend = compute()
        return gradient, False, backend
    cache_root.mkdir(parents=True, exist_ok=True)
    stem = cache_root / stable_hash(inputs)
    matrix, receipt = stem.with_suffix(".npy"), stem.with_suffix(".json")
    with stem.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt.exists():
            saved = seq._json(receipt)
            if saved["input"] != inputs or saved["matrix_sha256"] != sha256_file(matrix):
                raise RuntimeError("frozen shared A100 gradient bank differs")
            backend = saved.get("backend", {"engine": "row"})
            if backend["engine"] == "batched_vjp" and proof is None:
                gradient, backend = compute()
                return gradient, False, backend
            return np.load(matrix, allow_pickle=False), True, backend
        gradient, backend = compute()
        temporary = stem.with_suffix(f".{uuid4().hex}.npy")
        np.save(temporary, gradient, allow_pickle=False)
        temporary.replace(matrix)
        atomic_json(receipt, {"input": inputs, "matrix_sha256": sha256_file(matrix), "backend": backend})
        return gradient, False, backend


def acquire(context, args, round_index, labeled, pool, truth, checkpoint, fit, directory, anchor):
    started = time.perf_counter()
    batch_size = CONFIG["stage_a"]["batch_size"]
    config = CONFIG["acquisition"]
    scale = np.array([context.preprocessing["target_scales"][key] for key in ("V1", "V2")])
    noise, risk = config["observation_noise_standardized"], config["endpoint_weights_on_standardized_q50"]
    main = load_model(checkpoint, fit["checkpoint_state_hash"])
    artifacts = directory / "acquisition_artifacts"
    artifacts.mkdir(exist_ok=True)
    extra_fits = []
    audit = {}
    if args.method == "cw_lcmd":
        from scripts.studies import qgeognn_cuda_cw_lcmd as cw
        source = Path(cw.__file__)
        if sha256_file(source) != LEGACY_INPUT["sha256"]["scripts/studies/qgeognn_cuda_cw_lcmd.py"]:
            raise RuntimeError("historical CW adapter digest differs")
        if not (directory / "model/best.pt").exists():
            (directory / "model").mkdir()
            (directory / "model/best.pt").symlink_to(checkpoint)
        ids, contract, _ = cw.acquire_next(context, round_index, labeled, pool, truth, fit, directory)
        return ids, contract, []
    need_ensemble = args.method in {"qbc32", "ensemble_ivr32", "emcm_mse32", "hybrid"}
    if need_ensemble:
        outputs = [predict(main, context, pool)]
        members = CONFIG["stage_a"]["ensemble_size"]
        if round_index == 0:
            saved_members = list(hybrid_anchor_paths(context, args.anchor_root, labeled, pool, anchor))
        else:
            saved_members = []
        for member in range(1, members):
            if member <= len(saved_members):
                path, member_fit = saved_members[member - 1]
                extra_fits.append({"member": member, "reused": True, **member_fit})
            else:
                runtime = artifacts / f"ensemble_member_{member}"
                member_fit = context.fit(
                    method=args.method, round_index=round_index, labeled_indices=labeled, labeled_truth=truth,
                    runtime=runtime, member=member, prediction_indices=pool,
                )
                extra_fits.append({"reused": False, **member_fit})
                path = runtime / "best.pt"
            outputs.append(predict(load_model(path, member_fit["checkpoint_state_hash"]), context, pool))
        outputs = np.stack(outputs)
        q50 = outputs[..., [1, 4]] / scale
        np.save(artifacts / "member_predictions.npy", outputs)
    if args.method in {"gradient_ivr32", "emcm_mse32"}:
        current = np.r_[labeled, pool]
        dimension = config["gradient"]["sketch_dimension"]
        key = (dimension, context.seed + config["gradient"]["projection_seed_offset"])
        gradient_started = time.perf_counter()
        proof = verified_vjp_proof(args.vjp_proof, torch.cuda.get_device_name(0))
        raw, reused, backend = current_gradient_bank(
            main, context, current, key, fit["checkpoint_sha256"],
            cache_root=args.anchor_cache if round_index == 0 else None, proof=proof,
        )
        bank = raw / scale[None, :, None]
        audit.update({"gradient_cache_reused": reused, "gradient_backend": backend,
                      "gradient_bank_seconds": time.perf_counter() - gradient_started})
        np.save(artifacts / "gradient_bank.npy", bank)
    if args.method == "random":
        pool_ids = context.ids(pool)
        random_ids = random_round_batch(context.ids(context.roles["u0"]), pool_ids, context.seed, round_index + 1)
        position_by_id = {sample_id: position for position, sample_id in enumerate(pool_ids)}
        positions = [position_by_id[sample_id] for sample_id in random_ids]
        scores = None
    elif args.method == "qbc32":
        scores = population_qbc(outputs, scale)
        positions = np.argsort(-scores, kind="stable")[:batch_size]
    elif args.method in {"core_set32", "hybrid"}:
        latent = coverage.extract_representations(main, context.atom, context.angle, np.r_[labeled, pool])
        if args.method == "core_set32":
            positions = coverage.coreset_tp_select(latent[len(labeled):], latent[:len(labeled)], batch_size)
            scores = None
        else:
            from .numerical_selectors import hybrid_top25_v2
            selected = hybrid_top25_v2(latent, outputs, len(labeled), scale, batch_size)
            positions, scores = selected["selected_pool_positions"], selected["uncertainty_scores"]
        np.save(artifacts / "latent.npy", latent)
    else:
        if args.method == "gradient_ivr32":
            candidate = bank[len(labeled):]
            result = gradient_ivr(candidate, bank[:len(labeled)], candidate, batch_size,
                                  prior_precision=config["gradient"]["prior_precision"],
                                  observation_noise=noise, risk_weights=risk)
        elif args.method == "ensemble_ivr32":
            factors = ensemble_factors(q50)
            result = posterior_ivr(factors, factors, batch_size, observation_noise=noise, risk_weights=risk)
        elif args.method == "emcm_mse32":
            result = emcm_mse(q50[0], bank[len(labeled):], q50, batch_size, risk_weights=risk)
        else:
            raise ValueError(f"unrecognized method: {args.method}")
        positions, scores = result["selected_candidate_positions"], result["initial_scores"]
        audit.update(result["audit"])
        if args.method == "emcm_mse32":
            np.save(artifacts / "expected_gradient_direction.npy", result["expected_gradient_direction"])
            pd.DataFrame({"sample_id": context.ids(pool), "expected_gradient_norm": scores,
                          "norm_of_expected_gradient": result["expected_gradient_direction_norm"]}).to_csv(
                artifacts / "emcm_directions.csv", index=False)
        atomic_json(artifacts / "score_trace.json", result["trace"])
    positions = np.asarray(positions, dtype=int)
    if len(positions) != batch_size or len(set(positions)) != batch_size or not np.all((0 <= positions) & (positions < len(pool))):
        raise RuntimeError("selection does not supply a legal unique current-U batch")
    ids = context.ids(pool[positions])
    table = pd.DataFrame({"selection_order": range(batch_size), "pool_position": positions,
                          "canonical_index": pool[positions], "sample_id": ids})
    if scores is not None:
        pd.DataFrame({"sample_id": context.ids(pool), "singleton_score": scores}).to_csv(
            artifacts / "singleton_scores.csv", index=False)
    table.to_csv(artifacts / "selected_next_batch.csv", index=False)
    atomic_json(artifacts / "auxiliary_fits.json", extra_fits)
    contract = {
        "method": args.method, "outer_seed": args.seed, "source_round": round_index,
        "selected_ids_ordered_hash": stable_hash(ids),
        "ordered_labeled_ids_hash": stable_hash(context.ids(labeled)),
        "ordered_pool_ids_hash": stable_hash(context.ids(pool)),
        "source_checkpoint_sha256": fit["checkpoint_sha256"],
        "source_checkpoint_state_hash": fit["checkpoint_state_hash"],
        "elapsed_seconds": time.perf_counter() - started, "audit": audit,
        "files": {str(path.relative_to(directory)): sha256_file(path)
                  for path in sorted(artifacts.glob("*")) if path.is_file()},
    }
    seq._write_json_once(artifacts / "contract.json", contract)
    return ids, contract, extra_fits


def verify_outgoing(directory, record):
    ids = record["outgoing_ids"]
    acquisition_hash = record["acquisition_contract_hash"]
    if not ids:
        if acquisition_hash is not None:
            raise RuntimeError("terminal round has an unexpected acquisition receipt")
        return
    artifacts = directory / "acquisition_artifacts"
    acquisition = seq._json(artifacts / "contract.json")
    selected = pd.read_csv(artifacts / "selected_next_batch.csv", dtype={"sample_id": str}).sample_id.tolist()
    if (ids != selected or acquisition_hash != stable_hash(acquisition)
            or stable_hash(ids) != acquisition["selected_ids_ordered_hash"]):
        raise RuntimeError("outgoing IDs are not bound to the sealed ordered selection")


def interrupted_fit_directories(directory):
    return [directory / "model", *(directory / "acquisition_artifacts").glob("ensemble_member_*")]


def fit_recovery_status(directory):
    required = ("best.pt", "predictions.csv.gz", "fit_audit.json", "history.csv", "timing.json")
    if all((directory / name).is_file() for name in required):
        return "complete"
    if any((directory / name).exists() for name in (*required, "training_progress.json")):
        return "partial"
    return "unstarted"


def archive_unsealed_round(directory, output, anchor_checkpoint=None):
    recoverable = [path for path in interrupted_fit_directories(directory) if path.is_dir()]
    anchor_link = directory / "model/best.pt"
    if (anchor_checkpoint is not None and anchor_link.is_symlink()
            and anchor_link.resolve() == anchor_checkpoint.resolve()
            and list(anchor_link.parent.iterdir()) == [anchor_link]):
        recoverable.remove(anchor_link.parent)
    if any(fit_recovery_status(path) == "partial" for path in recoverable):
        raise RuntimeError("unsealed fit has training artifacts but no complete fit receipt")
    complete = [path.relative_to(directory) for path in recoverable if fit_recovery_status(path) == "complete"]
    archive = output / "interrupted" / f"{directory.name}_{uuid4().hex}"
    archive.parent.mkdir(exist_ok=True)
    directory.rename(archive)
    directory.mkdir()
    for name in complete:
        shutil.copytree(archive / name, directory / name)


def write_window_contract(output, current, hardware_parity=None):
    path = output / "run_contract.json"
    if not path.exists():
        seq._write_json_once(path, current)
        return
    past = seq._json(path)
    if past == current:
        return
    if hardware_parity is None:
        raise RuntimeError("a changed worker environment requires a verified continuation")
    qualification = seq._json(hardware_parity)
    comparable = ("seed", "method", "stage", "budgets", "source_round_hash", "source_checkpoint_sha256",
                  "protocol_sha256", "vjp_proof_sha256", "cuda_environment", "gpu", "training", "test_label_access_count")
    kernels = ("states.py", "emcm.py", "gradients.py", "posterior.py", "numerical_selectors.py")
    if (qualification["status"] != "PASS" or qualification["gpu"] != current["gpu"]
            or qualification["packages"] != current["cuda_environment"]
            or set(qualification["passed_seeds"]) != set(CONFIG["stage_a"]["seeds"])
            or qualification["test_truth_access_count"] != 0
            or any(past.get(key) != current.get(key) for key in comparable)
            or any(past["study_source_sha256"].get(key) != current["study_source_sha256"].get(key) for key in kernels)):
        raise RuntimeError("continued run changes the frozen scientific contract")
    evidence = {
        "prior_run_contract_sha256": sha256_file(path),
        "replacement_hardware_parity_sha256": sha256_file(hardware_parity),
        "run_contract": current,
    }
    seq._write_json_once(output / "continuation_receipts" / f"{stable_hash(evidence)}.json", evidence)


def window(args, device, packages):
    config = CONFIG[f"stage_{args.stage.lower()}"]
    context = seq.SequentialSeedContext(args.seed, seq._partition(args.seed), args.output / "context", PREREG)
    source_round = config["source_round"]
    labeled, pool, checkpoint, anchor = snapshot(context, args.anchor_root, source_round)
    store = context.new_method_store()
    already_revealed = context.ids(labeled[len(context.l0_truth):])
    if already_revealed:
        store.freeze_acquisitions(already_revealed)
        previous_truth = store.reveal(already_revealed, "after_acquisition_fit")
        truth = np.vstack((context.l0_truth, previous_truth))
    else:
        truth = context.l0_truth.copy()
    write_window_contract(args.output, {
        "seed": args.seed, "method": args.method, "stage": args.stage, "budgets": config["budgets"],
        "source_round_hash": stable_hash(anchor), "source_checkpoint_sha256": anchor["checkpoint_sha256"],
        "protocol_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"),
        "vjp_proof_sha256": sha256_file(args.vjp_proof) if args.vjp_proof else None,
        "study_source_sha256": {path.name: sha256_file(path) for path in sorted(STUDY.glob("*.py"))},
        "cuda_environment": packages, "gpu": torch.cuda.get_device_name(device),
        "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid), "training": context.training_config(),
        "test_label_access_count": 0,
    }, args.continue_verified_hardware)
    fit = dict(anchor)
    validation_rows, auxiliary = [], []
    for offset, budget in enumerate(config["budgets"]):
        absolute_round = source_round + offset
        directory = args.output / f"round_{absolute_round:02d}"
        if len(labeled) != budget:
            raise RuntimeError("window budget drift")
        final_receipt = directory / "round_receipt.json"
        if final_receipt.exists():
            record = seq._json(final_receipt)
            seq._assert_protected(directory, record["files"])
            verify_outgoing(directory, record)
            ids = record["outgoing_ids"]
            if (len(ids) != (32 if offset < len(config["budgets"]) - 1 else 0)
                    or not set(ids) <= set(context.ids(pool)) or len(ids) != len(set(ids))
                    or record["labeled_ids_hash"] != ids_hash(context.ids(labeled))
                    or record["pool_ids_hash"] != ids_hash(context.ids(pool))):
                raise RuntimeError("stored round does not match reconstructed L/U")
            fit = record["fit"]
            if offset:
                checkpoint = directory / "model/best.pt"
            if sha256_file(checkpoint) != fit["checkpoint_sha256"]:
                raise RuntimeError("resumed checkpoint changed")
        else:
            if directory.exists():
                anchor_link_target = checkpoint if offset == 0 and args.method == "cw_lcmd" else None
                archive_unsealed_round(directory, args.output, anchor_link_target)
            else:
                directory.mkdir()
            if offset:
                fit = context.fit(
                    method=args.method, round_index=absolute_round, labeled_indices=labeled, labeled_truth=truth,
                    runtime=directory / "model", prediction_indices=context.roles["validation"],
                )
                if fit["initialization_hash"] != anchor["initialization_hash"]:
                    raise RuntimeError("main fit initialization differs from the formal baseline")
                checkpoint = directory / "model/best.pt"
            model = load_model(checkpoint, fit["checkpoint_state_hash"])
            prediction = predict(model, context, context.roles["validation"])
            metrics = point_metrics(context.validation_truth, prediction, context.preprocessing["target_scales"])
            if offset and not np.isclose(metrics["combined_normalized_rmse"],
                                         fit["best_validation_combined_normalized_rmse"], atol=2e-7, rtol=0):
                raise RuntimeError("selected checkpoint and validation history disagree")
            ids, selection, extra = [], None, []
            if offset < len(config["budgets"]) - 1:
                ids, selection, extra = acquire(
                    context, args, absolute_round, labeled, pool, truth, checkpoint, fit, directory, anchor)
            record = {
                "seed": args.seed, "method": args.method, "stage": args.stage, "active_labels": budget,
                "validation": metrics, "outgoing_ids": ids, "auxiliary_fits": extra, "fit": fit,
                "labeled_ids_hash": ids_hash(context.ids(labeled)), "pool_ids_hash": ids_hash(context.ids(pool)),
                "acquisition_contract_hash": stable_hash(selection) if selection else None,
                "test_truth_access_count": 0,
                "files": {str(path.relative_to(directory)): sha256_file(path)
                          for path in sorted(directory.rglob("*")) if path.is_file()},
            }
            verify_outgoing(directory, record)
            seq._write_json_once(final_receipt, record)
        validation_rows.append({"active_labels": budget, **record["validation"]})
        auxiliary.extend(record["auxiliary_fits"])
        if ids:
            old_l, old_u = context.ids(labeled), context.ids(pool)
            mapping = dict(zip(old_u, pool, strict=True))
            next_labeled = np.r_[labeled, [mapping[value] for value in ids]]
            next_pool = pool[~np.isin(pool, next_labeled[len(labeled):])]
            validate_trajectory_transition(old_l, old_u, ids, context.ids(next_labeled), context.ids(next_pool))
            already_revealed.extend(ids)
            store.freeze_acquisitions(already_revealed)
            truth = np.vstack((truth, store.reveal(ids, "after_acquisition_fit")))
            labeled, pool = next_labeled, next_pool
        print(f"FROZEN {args.stage} {args.method} {args.seed} L{budget}", flush=True)
    pd.DataFrame(validation_rows).to_csv(args.output / "validation.csv", index=False)
    atomic_json(args.output / "completed.json", {
        "main_fits": len(validation_rows) - 1,
        "auxiliary_new_fits": sum(not fit["reused"] for fit in auxiliary),
        "auxiliary_reused_fits": sum(fit["reused"] for fit in auxiliary), "label_access_audit": store.audit,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("A", "B"), required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, choices=CONFIG["stage_a"]["seeds"], required=True)
    parser.add_argument("--anchor-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lease-root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--advancement", type=Path)
    parser.add_argument("--anchor-cache", type=Path)
    parser.add_argument("--vjp-proof", type=Path)
    parser.add_argument("--continue-verified-hardware", type=Path)
    args = parser.parse_args()
    allowed = CONFIG["stage_a"]["methods"]
    if args.stage == "B":
        if args.advancement is None:
            parser.error("Stage B requires the sealed Stage A advancement receipt")
        advancement = json.loads(args.advancement.read_text())
        if (advancement.get("frozen_config_sha256") != sha256_file(STUDY / "FROZEN_CONFIG.json")
                or advancement.get("status") != "GO"
                or not set(advancement["methods"]) <= set(allowed)
                or not 1 <= len(set(advancement["methods"])) <= CONFIG["stage_b"]["max_new_methods"]):
            parser.error("Stage A advancement receipt does not authorize the frozen branch")
        allowed = CONFIG["stage_b"]["comparators"] + advancement["methods"]
    if args.method not in allowed:
        parser.error("method is not approved for this stage")
    bind_cuda_before_runtime(args.gpu)
    check_inputs()
    args.output = args.output.resolve()
    if any(args.output.is_relative_to(path.resolve()) for path in (args.anchor_root, args.lease_root, STUDY)):
        parser.error("use a separate numerical window directory")
    if args.output.exists():
        entries = {path.name for path in args.output.iterdir()}
        if entries - {".worker.lock", "context"} and "run_contract.json" not in entries:
            parser.error("existing output does not belong to this runner")
    args.output.mkdir(parents=True, exist_ok=True)
    legacy = legacy_adapter()
    with (args.output / ".worker.lock").open("a") as worker_lock:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with physical_gpu_lease(args.lease_root, args.gpu) as expected_uuid:
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            verified_cuda_uuid(device, expected_uuid)
            with legacy.cuda_adapter(device):
                window(args, device, packages)


if __name__ == "__main__":
    main()
