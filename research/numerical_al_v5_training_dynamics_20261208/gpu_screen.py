"""Execute an isolated, receipt-bound Phase 1 screen on the shared EIT GPU lease."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from research.scientific_active_learning_agent_20261207.track_a_numerical import pilot
from research.scientific_active_learning_agent_20261207.track_b_purellm.runner import _parity_ok
from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.gradient_features import state_dict_hash
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.models.qgeognn_v2 import predictor_checkpoint
from studies.active_learning.numerical_al_v2_20261127 import run_cuda as cuda
from studies.active_learning.numerical_al_v2_20261127.gradients import extract_bank
from studies.active_learning.numerical_al_v2_20261127.states import PREREG, check_inputs, load_model
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

from .selectors import kernel_diagnostics, trajectory_ivr

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "FROZEN_CONFIG.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
SEEDS = CONFIG["pre_result_seeds"]
EPOCHS = (10, 30, 80)
METHODS = ("trajectory_kernel", "trajectory_marginal")
REFIT_METHODS = (*METHODS, "replay_best_512")


@contextmanager
def capture_epochs():
    """Compose the qualified trainer's existing read-only progress hook."""
    train = runner.train_source

    def captured(model, atom, angle, train_rows, validation_rows, preprocessing,
                 config, best_path, progress=None):
        if Path(best_path).parent.name == "observer_control":
            return train(model, atom, angle, train_rows, validation_rows, preprocessing,
                         config, best_path, progress=progress)
        destination = Path(best_path).parent / "trajectory"
        destination.mkdir(exist_ok=True)
        captures = {}

        def observe(record):
            epoch = int(record["epoch"])
            if epoch in EPOCHS:
                payload = predictor_checkpoint(
                    model, preprocessing=preprocessing, training_config=config,
                    provenance={"epoch": epoch, "validation_selection_score": record["validation_score"],
                                "split_sha256": config["split_sha256"]},
                )
                payload["model_state_dict"] = {
                    name: value.detach().cpu().clone() for name, value in payload["model_state_dict"].items()
                }
                path = destination / f"epoch_{epoch}.pt"
                torch.save(payload, path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                captures[str(epoch)] = {"sha256": sha256_file(path), "state_sha256": state_dict_hash(model)}
            if progress is not None:
                progress(record)

        history, best_epoch = train(model, atom, angle, train_rows, validation_rows, preprocessing,
                                    config, best_path, progress=observe)
        seq._write_json_once(destination / "capture.json", {
            "best_epoch": best_epoch, "best_sha256": sha256_file(best_path), "epochs": captures,
            "epochs_run": len(history), "training_config": config,
        })
        return history, best_epoch

    with patch.object(runner, "train_source", captured):
        yield


def archived_transition(args, context, budget):
    round_id = (budget - 333) // 32
    root = args.n0 / "trajectories" / f"N0-{context.seed}"
    before_path, after_path = (root / f"round_{i:02d}" for i in (round_id, round_id + 1))
    before, after = (pilot.bound_round(path, context, expected)
                     for path, expected in ((before_path, budget), (after_path, budget + 32)))
    selection_path, reveal_path = (before_path / f"{name}_receipt.json" for name in ("selection", "reveal"))
    choice, reveal = (pilot.read(path) for path in (selection_path, reveal_path))
    ids = choice["outgoing_ids"]
    labeled, pool = (before["arrays"][f"{role}_indices"] for role in ("labeled", "unlabeled"))
    positions = pilot.cuda_locations(ids, context.ids(pool))
    pilot.require(
        choice["fit_receipt_sha256"] == sha256_file(before["path"])
        and reveal["selection_receipt_sha256"] == sha256_file(selection_path)
        and reveal["selected_ids_ordered_hash"] == stable_hash(ids)
        and reveal["label_access"]["acquisitions_frozen"] and reveal["label_access"]["roles"] == "u0"
        and not choice["test_truth_access_count"] and not reveal["test_truth_access_count"]
        and np.array_equal(np.r_[labeled, pool[positions]], after["arrays"]["labeled_indices"])
        and np.array_equal(np.delete(pool, positions), after["arrays"]["unlabeled_indices"]),
        "Archived N0 B32 or label rights differ",
    )
    return before, after, labeled, pool, positions, {"selection": sha256_file(selection_path), "reveal": sha256_file(reveal_path)}


def historical_labeled_truth(context, labeled):
    store = context.new_method_store()
    known = context.ids(labeled[333:])
    if known:
        store.freeze_acquisitions(known)
        return store, np.vstack((context.l0_truth, store.reveal(known, "after_acquisition_fit")))
    return store, context.l0_truth


def fit_context(context, root, labeled, truth, method, round_index):
    if cuda.fit_recovery_status(root) == "partial":
        from studies.active_learning.numerical_al_v3_long_horizon_20261129.run_v3 import seal_attempt

        seal_attempt(root, root.parent / "attempts", f"partial_V5_{method}")
    return context.fit(method=method, round_index=round_index, labeled_indices=labeled, labeled_truth=truth,
                       runtime=root, prediction_indices=context.roles["validation"])


def extract_best_pair(args, context, stage, ordered, seed):
    """Run the same row oracle with both production maps in one backward pass."""
    path, checkpoint_sha, state_sha = stage
    keys = [(128, seed), (512, seed)]
    identity = {
        "checkpoint_sha256": checkpoint_sha, "state_sha256": state_sha,
        "ordered_ids_sha256": stable_hash(context.ids(ordered)), "maps": [list(key) for key in keys],
        "gradient_code_sha256": sha256_file(cuda.STUDY / "gradients.py"),
        "device": str(torch.cuda.get_device_properties(0).uuid), "torch": str(torch.__version__),
    }
    cache = args.output / "dual_projection_gpu"
    cache.mkdir(exist_ok=True)
    stem = cache / stable_hash(identity)
    data, receipt = stem.with_suffix(".npz"), stem.with_suffix(".json")
    started = time.perf_counter()
    if receipt.is_file():
        record = pilot.read(receipt)
        pilot.require(record["identity"] == identity and record["sha256"] == sha256_file(data),
                      "Best dual-projection data mismatch")
        with np.load(data, allow_pickle=False) as stored:
            blocks = [stored[str(key[0])] for key in keys]
        reused = True
    else:
        deadline(args)
        model = load_model(path, state_sha)
        batches = runner.loader_pair(context.atom, context.angle, ordered, 1)
        bank = extract_bank(model, zip(*batches), ordered, maps=keys, engine="row")
        blocks = [bank[key] for key in keys]
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            staged = Path(temp) / "payload.npz"
            np.savez(staged, **{str(key[0]): block for key, block in zip(keys, blocks)})
            staged.replace(data)
        seq._write_json_once(receipt, {"identity": identity, "sha256": sha256_file(data)})
        reused = False
    audit = [
        {"snapshot_sha256": checkpoint_sha, "width": key[0], "reused": reused,
         "seconds": time.perf_counter() - started if i == 0 else 0.0,
         "backend": {"engine": "row", "shared_backward_with_best_128": i > 0}}
        for i, key in enumerate(keys)
    ]
    print(f"GRADIENT_READY seed={context.seed} L{len(ordered)} stage=best.pt widths=(128, 512)", flush=True)
    return blocks, audit


def load_banks(args, root, context, fit, labeled, pool, proof):
    records = pilot.read(root / "trajectory/capture.json")
    pilot.require(records["best_sha256"] == fit["checkpoint_sha256"], "Replay capture does not bind final fit")
    stages = []
    for epoch in EPOCHS:
        path = root / "trajectory" / f"epoch_{epoch}.pt"
        record = records["epochs"][str(epoch)]
        pilot.require(sha256_file(path) == record["sha256"], f"Stage {epoch} snapshot changed")
        stages.append((path, record["sha256"], record["state_sha256"]))
    stages.append((root / "best.pt", fit["checkpoint_sha256"], fit["checkpoint_state_hash"]))
    if args.gradient_backend == "cpu_chunk":
        from .fast_trajectory_banks import FastTrajectoryQualificationError, cpu_trajectory_banks

        def oracle(stage, rows, keys):
            deadline(args)
            path, _, state = stage
            model = load_model(path, state)
            batches = runner.loader_pair(context.atom, context.angle, rows, 1)
            return extract_bank(model, zip(*batches), rows, maps=keys, engine="row")

        try:
            result = cpu_trajectory_banks(context, stages, labeled, pool, context.seed,
                                          args.output / "qualified_cpu_banks", oracle)
            print(f"CPU_CHUNK_PROBES_PASS seed={context.seed} L{len(labeled)}", flush=True)
            return result
        except FastTrajectoryQualificationError as failure:
            print(f"CPU_CHUNK_PROBES_FAIL seed={context.seed} L{len(labeled)} {failure}", flush=True)
            seq._write_json_once(root.parent / "fast_bank_failure.json", {"detail": str(failure)})
    scale = np.asarray([context.preprocessing["target_scales"][key] for key in ("V1", "V2")])
    gradient_key = CONFIG["trajectory"]["mapping_seed_offset"] + context.seed
    width_stages = list(zip((128, 128, 128, 128, 512), [*stages, stages[-1]]))
    dual = getattr(args, "dual_best_projection", False)
    if dual:
        width_stages = width_stages[:3]
    banks, audit = [], []
    for width, (path, digest, state_hash) in width_stages:
        deadline(args)
        started = time.perf_counter()
        model = load_model(path, state_hash)
        raw, reused, backend = cuda.current_gradient_bank(
            model, context, np.r_[labeled, pool], (width, gradient_key), digest,
            cache_root=args.output / "gradient_cache", proof=proof,
        )
        banks.append(raw / scale[None, :, None])
        audit.append({"snapshot_sha256": digest, "width": width, "reused": reused, "backend": backend,
                      "seconds": time.perf_counter() - started})
        print(f"GRADIENT_READY seed={context.seed} L{len(labeled)} stage={path.name} width={width}", flush=True)
    if dual:
        extra, records = extract_best_pair(args, context, stages[-1], np.r_[labeled, pool], gradient_key)
        banks.extend(block / scale[None, :, None] for block in extra)
        audit.extend(records)
    return banks, audit


def plan(args, root, context, fit, before, labeled, pool, baseline, proof):
    state_root = before["path"].parent
    selection = pilot.read(state_root / "selection_receipt.json")
    gradient_path = state_root / "acquisition_artifacts/gradient_bank.npy"
    contract_path = gradient_path.with_name("contract.json")
    relative = gradient_path.relative_to(state_root).as_posix()
    contract = pilot.read(contract_path)
    pilot.require(
        selection["acquisition_contract"] == contract
        and sha256_file(contract_path) == selection["files"][contract_path.relative_to(state_root).as_posix()]
        and sha256_file(gradient_path) == selection["files"][relative] == contract["files"][relative]
        and contract["source_checkpoint_sha256"] == before["record"]["fit"]["checkpoint_sha256"]
        and contract["ordered_labeled_ids_hash"] == stable_hash(context.ids(labeled))
        and contract["ordered_pool_ids_hash"] == stable_hash(context.ids(pool)),
        "Original A0 gradient bank provenance mismatch",
    )
    archive_a0 = select_gradient_ivr(np.load(gradient_path, allow_pickle=False), labeled, pool)
    pilot.require(np.array_equal(archive_a0["selected_candidate_positions"], baseline),
                  "Original A0 gradient bank did not reproduce archived ordered B32")
    banks, bank_audit = load_banks(args, root / "replay", context, fit, labeled, pool, proof)
    a0 = select_gradient_ivr(banks[-1], labeled, pool)
    a0_exact = bool(np.array_equal(a0["selected_candidate_positions"], baseline))
    choices = {method: trajectory_ivr(method, banks[:-1], labeled, pool) for method in METHODS}
    choices["best_128"] = select_gradient_ivr(banks[-2], labeled, pool)
    choices["replay_best_512"] = a0
    results = {}
    # Seal every candidate choice before running any variant label reveal.
    for method, result in choices.items():
        indices = result["selected_canonical_indices"]
        positions = result["selected_candidate_positions"]
        ids = context.ids(indices)
        pilot.require(positions == pilot.cuda_locations(ids, context.ids(pool)).tolist(), "Invalid canonical replay")
        csv_path = root / f"selection_{method}.csv"
        pd.DataFrame({"pool_position": positions, "canonical_index": indices, "sample_id": ids}).to_csv(csv_path, index=False)
        score_path = root / f"singleton_{method}.npy"
        np.save(score_path, result["initial_scores"], allow_pickle=False)
        risk = select_gradient_ivr(banks[-1], labeled, pool, selected_candidate_positions=positions)
        results[method] = {
            "ids": ids, "positions": positions, "csv_sha256": sha256_file(csv_path),
            "singleton_sha256": sha256_file(score_path), "audit": result["audit"], "trace": result["trace"],
            "a0_overlap": len(set(positions) & set(baseline)), "a0_proxy_final_risk": risk["audit"]["final_risk"],
        }
    sample_rng = np.random.default_rng(context.seed + 7000003)
    li = np.sort(sample_rng.choice(len(labeled), 16, replace=False))
    ui = np.sort(sample_rng.choice(len(pool), 64, replace=False))
    sample = np.r_[li, len(labeled) + ui]
    diagnostics = kernel_diagnostics([bank[sample] for bank in banks[:-1]], labeled[li], pool[ui])
    record = {
        "source_fit_receipt_sha256": sha256_file(before["path"]),
        "archive_checkpoint_sha256": before["record"]["fit"]["checkpoint_sha256"],
        "replayed_checkpoint_sha256": fit["checkpoint_sha256"], "source_state_sha256": fit["checkpoint_state_hash"],
        "ordered_L_sha256": stable_hash(context.ids(labeled)), "ordered_U_sha256": stable_hash(context.ids(pool)),
        "seed": context.seed, "budget": len(labeled), "selected": results, "a0_exact_order": a0_exact,
        "archived_a0_risk": archive_a0["audit"], "archived_a0_bank_sha256": sha256_file(gradient_path),
        "a0_risk": a0["audit"], "bank_audit": bank_audit, "stages": ["epoch_10", "epoch_30", "epoch_80", "best"],
        "diagnostics": diagnostics, "test_truth_access_count": 0, "new_candidate_label_access_count": 0,
    }
    seq._write_json_once(root / "sealed_menu.json", record)
    return record


def deadline(args):
    if time.time() + 240 >= args.deadline_unix:
        raise TimeoutError("Approaching registered lease deadline; stopping before another GPU operation")


def run_case(args, context, budget, proof):
    round_index = (budget - 333) // 32
    root = args.output / f"seed_{context.seed}/L{budget}"
    root.mkdir(parents=True, exist_ok=True)
    before, after, labeled, pool, baseline, archived = archived_transition(args, context, budget)
    archive_fit = before["record"]["fit"]
    if (root / "complete.json").is_file():
        return
    deadline(args)
    _, truth = historical_labeled_truth(context, labeled)
    if args.prior_pilot is not None and context.seed == 157 and budget == 333 and not (root / "replay").exists():
        prior = args.prior_pilot / "seed_157/L333"
        old_contract = pilot.read(args.prior_pilot / "launch_contract.json")
        prior_parity = pilot.read(prior / "parity.json")
        pilot.require(old_contract["gpu_uuid"] == args.device_uuid
                      and old_contract["config_sha256"] == sha256_file(CONFIG_PATH)
                      and prior_parity["observer_exact_same_device"]
                      and prior_parity["source_fit_receipt_sha256"] == sha256_file(before["path"]),
                      "Prior pilot is incompatible with the resumed candidate worker")
        for fit_name in ("replay", "observer_control"):
            shutil.copytree(prior / fit_name, root / fit_name)
        seq._write_json_once(root / "replay_reuse.json", {
            "prior_pilot": str(args.prior_pilot), "parity_sha256": sha256_file(prior / "parity.json"),
            "new_full_fits": 0,
        })
    fit = fit_context(context, root / "replay", labeled, truth, "replay", round_index)
    for name in ("initialization_hash", "initialization_seed"):
        pilot.require(fit[name] == archive_fit[name], f"Source initialization differs at {name}")
    model = load_model(root / "replay/best.pt", fit["checkpoint_state_hash"])
    replay_predictions = cuda.predict(model, context, context.roles["validation"])
    observer = None
    if context.seed == 157 and budget == 333:
        deadline(args)
        observer = fit_context(context, root / "observer_control", labeled, truth, "observer_control", round_index)
        pilot.require(all(fit[k] == observer[k] for k in ("checkpoint_state_hash", "best_epoch", "epochs_run")),
                      "Recording changes same-device train state")
        pilot.require((root / "replay/history.csv").read_bytes() == (root / "observer_control/history.csv").read_bytes(),
                      "Recording changes same-device per-epoch history")
    tolerance = pilot.read(cuda.STUDY / "CUDA_HARDWARE_PARITY_CONFIG.json")
    archived_before = load_model(before["checkpoint"], archive_fit["checkpoint_state_hash"])
    forward_start = pilot.compatibility(context, cuda.predict(archived_before, context, context.roles["validation"]),
                                       before["arrays"]["validation_predictions"], tolerance, "fixed_checkpoint")
    after_fit = after["record"]["fit"]
    archive_model = load_model(after["checkpoint"], after_fit["checkpoint_state_hash"])
    forward_end = pilot.compatibility(context, cuda.predict(archive_model, context, context.roles["validation"]),
                                      after["arrays"]["validation_predictions"], tolerance, "fixed_checkpoint")
    pilot.require(forward_start["passed"] and forward_end["passed"], "Archive forward compatibility failed")
    sensitivity = pilot.compatibility(context, replay_predictions, before["arrays"]["validation_predictions"],
                                      tolerance, "refit")
    seq._write_json_once(root / "parity.json", {
        "archived": archived, "same_L_state_hash": fit["checkpoint_state_hash"],
        "archive_state_exact": fit["checkpoint_state_hash"] == archive_fit["checkpoint_state_hash"],
        "observer_exact_same_device": observer is not None,
        "archive_source_forward": forward_start, "archive_outcome_forward": forward_end,
        "historical_refit_threshold_sensitivity": sensitivity,
        "source_candidate_labels_previously_observed": budget - 333, "new_source_candidate_labels": 0,
        "source_fit_receipt_sha256": sha256_file(before["path"]),
    })
    print(f"PARITY_PASS seed={context.seed} L{budget}", flush=True)
    menu_path = root / "sealed_menu.json"
    menu = pilot.read(menu_path) if menu_path.is_file() else plan(args, root, context, fit, before, labeled, pool, baseline, proof)
    pilot.require(menu["ordered_L_sha256"] == stable_hash(context.ids(labeled))
                  and menu["ordered_U_sha256"] == stable_hash(context.ids(pool))
                  and menu["replayed_checkpoint_sha256"] == fit["checkpoint_sha256"], "Menu provenance changed")
    all_results = {}
    for name in REFIT_METHODS:
        choice = menu["selected"][name]
        ids, positions = choice["ids"], choice["positions"]
        choice_path = root / f"selection_{name}.csv"
        pilot.require(sha256_file(choice_path) == choice["csv_sha256"]
                      and pilot.cuda_locations(ids, context.ids(pool)).tolist() == positions
                      and pd.read_csv(choice_path, dtype={"sample_id": str}).sample_id.tolist() == ids,
                      "Sealed B32 content or order changed")
        target = root / name
        target.mkdir(exist_ok=True)
        result_path = target / "result.json"
        if result_path.is_file():
            all_results[name] = pilot.read(result_path)
            continue
        reused = np.array_equal(positions, baseline) and sensitivity["passed"]
        previous_arm = next((old for old in all_results if menu["selected"][old]["ids"] == ids), None)
        if previous_arm:
            previous = all_results[previous_arm]
            prediction = np.load(root / previous_arm / "validation_predictions.npy", allow_pickle=False)
            audit = {"checkpoint_sha256": previous["checkpoint_sha256"], "training_seconds": 0}
        elif reused:
            prediction = after["arrays"]["validation_predictions"]
            audit = after_fit
        else:
            deadline(args)
            store, known = historical_labeled_truth(context, labeled)
            store.freeze_acquisitions(ids)
            truth_batch = store.reveal(ids, "after_acquisition_fit")
            seq._write_json_once(target / "reveal_receipt.json", {
                "sealed_menu_sha256": sha256_file(menu_path), "selection_sha256": choice["csv_sha256"],
                "selected_ids_ordered_hash": stable_hash(ids), "label_access": store.audit[-1],
                "test_truth_access_count": 0,
            })
            audit = fit_context(context, target / "model", np.r_[labeled, pool[positions]], np.vstack((known, truth_batch)),
                                name, round_index + 1)
            prediction = cuda.predict(load_model(target / "model/best.pt", audit["checkpoint_state_hash"]),
                                      context, context.roles["validation"])
        np.save(target / "validation_predictions.npy", prediction, allow_pickle=False)
        original = after["arrays"]["validation_predictions"]
        result = {
            "seed": context.seed, "source_budget": budget, "method": name, "reused_baseline": bool(reused),
            "checkpoint_sha256": audit["checkpoint_sha256"], "new_full_fits": int(not reused and previous_arm is None),
            "training_seconds": 0 if reused else audit["training_seconds"], "a0_overlap": choice["a0_overlap"],
            "same_B32_reuse": previous_arm, "historical_refit_sensitivity_passed": sensitivity["passed"],
            "current_U": pilot.point(context, original), "candidate": pilot.point(context, prediction),
            "start": pilot.point(context, replay_predictions),
            "predictions_sha256": sha256_file(target / "validation_predictions.npy"),
        }
        seq._write_json_once(result_path, result)
        all_results[name] = result
        print(f"REFIT_SEALED seed={context.seed} L{budget} method={name}", flush=True)
    seq._write_json_once(root / "complete.json", {
        "seed": context.seed, "budget": budget, "sealed_menu_sha256": sha256_file(menu_path),
        "n0_replay_full_fits": int(not (root / "replay_reuse.json").exists()),
        "new_candidate_full_fits": sum(v["new_full_fits"] for v in all_results.values()),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("n0", "output", "lease-root", "hardware-parity", "parity-source", "vjp-proof"):
        parser.add_argument(f"--{name}", type=Path, required=name != "vjp-proof")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--deadline-unix", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--gradient-backend", choices=("cuda_row", "cpu_chunk"), default="cuda_row")
    parser.add_argument("--prior-pilot", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dual-best-projection", action="store_true")
    args = parser.parse_args()
    if args.seeds != SEEDS[:len(args.seeds)]:
        parser.error("Run the frozen ordered prefix of the cohort")
    for archive in (args.n0, args.lease_root, args.parity_source):
        if args.output.resolve().is_relative_to(archive.resolve()) or archive.resolve().is_relative_to(args.output.resolve()):
            parser.error("V5 output must be independent from prior experiments and leases")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    uuid = cuda.bind_cuda_before_runtime(args.gpu)
    args.device_uuid = uuid
    deadline(args)
    check_inputs()
    if args.lease_root.name != uuid:
        parser.error("Wrong physical lease")
    legacy = cuda.legacy_adapter()
    with cuda.physical_gpu_lease(args.lease_root, args.gpu):
        _, packages = legacy.frozen_inputs()
        options = SimpleNamespace(source=args.parity_source, hardware_parity=args.hardware_parity)
        qualified = pilot.read(args.hardware_parity)
        if qualified["packages"] != packages or not _parity_ok(options, uuid, pilot.read(args.parity_source / "contract.json")):
            raise RuntimeError("Five-seed device release/qualification mismatch")
        device = legacy.configure_device()
        cuda.verified_cuda_uuid(device, uuid)
        proof = cuda.verified_vjp_proof(args.vjp_proof, torch.cuda.get_device_properties(device).name)
        args.output.mkdir(parents=True, exist_ok=True)
        contract_path = args.output / "launch_contract.json"
        contract = {
            "config_sha256": sha256_file(CONFIG_PATH), "worker_sha256": sha256_file(Path(__file__)),
            "selectors_sha256": sha256_file(HERE / "selectors.py"), "seeds": args.seeds,
            "deadline_unix": args.deadline_unix, "gpu_uuid": uuid, "packages": packages,
            "parity_sha256": sha256_file(args.hardware_parity), "gradient_backend": args.gradient_backend,
            "dual_best_projection": args.dual_best_projection,
        }
        if args.resume:
            prior = pilot.read(contract_path)
            required = ("config_sha256", "selectors_sha256", "seeds", "gpu_uuid", "packages", "parity_sha256")
            pilot.require(all(prior[k] == contract[k] for k in required), "Resume differs from frozen GPU contract")
            contract["prior_launch_sha256"] = sha256_file(contract_path)
            contract_path = args.output / "resume_contracts" / f"deadline_{args.deadline_unix}.json"
        seq._write_json_once(contract_path, contract)
        print(f"LEASED {uuid} qualified for {args.seeds}", flush=True)
        with capture_epochs(), legacy.cuda_adapter(device), threadpool_limits(2):
            for seed in args.seeds:
                context = seq.SequentialSeedContext(seed, seq._partition(seed), args.output / "contexts" / str(seed), PREREG)
                for budget in (333, 525):
                    run_case(args, context, budget, proof)


if __name__ == "__main__":
    main()
