"""Run the four-arm, validation-only Task B continuation on one physical GPU."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.sequential_acquisition import deterministic_random_permutation
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.training.predictor import atomic_json
from studies.active_learning.numerical_al_v2_20261127 import run_cuda as cuda
from studies.active_learning.numerical_al_v2_20261127.states import PREREG, check_inputs, load_model
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import admission, run_v3 as v3
from studies.active_learning.numerical_al_v4_method_improvement_20261202.run_v4 import PairedTrajectory


SEEDS = (157, 887, 2357, 6101, 12203)
METHODS = ("historical_replay", "current_ivr", "handoff_ivr", "handoff_random")
FIRST = 6
LAST = 15
BATCH = 32
PREDICTIONS = [f"V{end}_q{level}" for end in (1, 2) for level in (10, 50, 90)]
READ = seq._json
REQUIRE = admission.require


def any_file(path, expected):
    REQUIRE(sha256_file(path) == expected, f"Task B input differs: {path}")
    return path


def state_hash(context, labeled, pool):
    return (stable_hash(context.ids(labeled)), stable_hash(context.ids(pool)))


def history_anchor(context, folder, proof):
    receipt = proof["historical_purellm_A7_M2_with_external_repairs"]
    source = folder / "historical"
    fit = READ(source / "fit_audit.json")
    scope = READ(source / "fit_scope.json")
    checkpoint = any_file(source / "best.pt", receipt["checkpoint_sha256"])
    choices = READ(source / "choices.json")
    batches = []
    labeled, pool = context.roles["l0"], context.roles["u0"]
    store = context.new_method_store()
    expected_feedback = receipt["archived_feedback_and_freeze_by_postfit_budget"]
    truth = context.l0_truth.copy()
    for index, choice in enumerate(choices):
        ids = [item["frozen_candidate_id"] for item in choice["ordered_choices"]]
        budget = 333 + BATCH * (index + 1)
        batches.append({"outgoing_ids": ids, "origin": choice["provenance"],
                        "first_recorded_decision": choice["first_recorded_decision"]})
        if index >= FIRST:
            continue
        expected = expected_feedback[str(budget)]
        freeze = any_file(source / f"L{budget}_batch_freeze.json", expected["batch_freeze_sha256"])
        feedback = any_file(source / f"L{budget}_authorized_feedback.json", expected["authorized_feedback_file_sha256"])
        rows = READ(feedback)["records"]
        REQUIRE(READ(freeze)["batch_ids"] == ids == [row["candidate_id"] for row in rows]
                and stable_hash(ids) == expected["ordered_batch_sha256"], f"{context.seed}/L{budget}: feedback order")
        pos = v3.b32_positions(ids, context.ids(pool))
        labeled = np.r_[labeled, pool[pos]]
        pool = np.delete(pool, pos)
        store.freeze_acquisitions(context.ids(labeled[333:]))
        revealed = store.reveal(ids, "after_acquisition_fit")
        archived = np.asarray([[row["true_V1_ml"], row["true_V2_ml"]] for row in rows], dtype=np.float32)
        REQUIRE(np.array_equal(revealed, archived), f"{context.seed}/L{budget}: archived feedback values")
        truth = np.vstack((truth, revealed))
    REQUIRE(state_hash(context, labeled, pool) == (receipt["ordered_L_sha256"], receipt["ordered_U_sha256"])
            == (scope["labeled_order_sha256"], scope["unlabeled_order_sha256"]), "historical L525 ID order")
    REQUIRE(fit["fit_contract_hash"] == receipt["fit_contract_sha256"]
            and fit["checkpoint_sha256"] == receipt["checkpoint_sha256"]
            and fit["checkpoint_state_hash"] == receipt["checkpoint_state_sha256"], "historical L525 fit binding")
    REQUIRE(batches[FIRST]["origin"]["previous_checkpoint_sha256"] == fit["checkpoint_sha256"],
            "historical continuation must start from archived L525")
    return {"labeled": labeled, "pool": pool, "checkpoint": checkpoint, "fit": fit,
            "origin": "historical_A7_M2_L525", "source_receipt_sha256": sha256_file(source / "fit_audit.json")}, truth, batches


def numerical_anchor(context, folder, proof):
    receipt = proof["current_U_gradient_IVR_own_path"]
    source = folder / "numerical"
    path = any_file(source / "v4_fit_receipt.json", receipt["phase_A_fit_receipt_sha256"])
    record = READ(path)
    labeled = np.load(any_file(source / "labeled_indices.npy", record["files"]["labeled_indices.npy"]), allow_pickle=False)
    pool = np.load(any_file(source / "unlabeled_indices.npy", record["files"]["unlabeled_indices.npy"]), allow_pickle=False)
    REQUIRE(state_hash(context, labeled, pool) == (receipt["ordered_L_sha256"], receipt["ordered_U_sha256"])
            == (record["labeled_ids_hash"], record["pool_ids_hash"]), "numerical L525 ID order")
    fit = record["fit"]
    checkpoint = any_file(source / "best.pt", receipt["L525_checkpoint_sha256"])
    REQUIRE(fit["checkpoint_state_hash"] == receipt["L525_checkpoint_state_sha256"], "numerical L525 tensor digest")
    return {"labeled": labeled, "pool": pool, "fit": fit, "checkpoint": checkpoint,
            "origin": "V4_Current_U_L525", "source_receipt_sha256": sha256_file(path)}, record["validation"]


def verify_anchor(context, admitted, proof):
    labeled, pool, fit = admitted["labeled"], admitted["pool"], admitted["fit"]
    REQUIRE(len(labeled) == 525 and len(pool) == 2805 and np.array_equal(labeled[:333], context.roles["l0"])
            and np.array_equal(np.sort(np.r_[labeled, pool]), np.sort(context.outer)), "outer ordered support mismatch")
    REQUIRE(fit["train_ids_hash"] == ids_hash(context.ids(labeled))
            and fit["validation_ids_hash"] == ids_hash(context.ids(context.roles["validation"]))
            == proof["development_ids_membership_sha256"]
            and fit["initialization_hash"] == proof["initialization_state_sha256"]
            and fit["initialization_seed"] == proof["initialization_seed"]
            and fit["test_labels_used_for_fit_or_checkpoint_selection"] == 0, "anchor training support mismatch")


def qualification(context, admitted, historical_metrics, archive_prediction=None):
    started = perf_counter()
    model = load_model(admitted["checkpoint"], admitted["fit"]["checkpoint_state_hash"])
    validation = context.roles["validation"]
    scales = context.preprocessing["target_scales"]
    development = cuda.predict(model, context, validation)
    metrics = point_metrics(context.validation_truth, development, scales)
    normalized_delta = {f"{end}_{metric}": abs(metrics[f"{end}_{metric}"] - historical_metrics[f"{end}_{metric}"])
                        / (1 if metric == "r2" else scales[end])
                        for end in ("V1", "V2") for metric in ("rmse", "mae", "r2")}
    score = "combined_normalized_rmse"
    delta = abs(metrics[score] - historical_metrics[score])
    accepted = metrics["all_outputs_finite"] and delta <= 1e-5 and max(normalized_delta.values()) <= 1e-4
    differences = None
    if archive_prediction is not None:
        pool = admitted["pool"]
        expected = pd.read_csv(archive_prediction, dtype={"sample_id": str})
        REQUIRE(expected.sample_id.tolist() == context.ids(pool), "archived U525 prediction order mismatch")
        prev = expected[PREDICTIONS].to_numpy(dtype=float)
        now = cuda.predict(model, context, pool).astype(float)
        REQUIRE(np.isfinite(now).all(), "nonfinite U525 prediction")
        differences = now[:, [1, 4]] - prev[:, [1, 4]]
    return {"pass": bool(accepted), "validation": metrics, "combined_nrmse_absolute_delta": delta,
            "normalized_endpoint_deltas": normalized_delta, "checkpoint_sha256": admitted["fit"]["checkpoint_sha256"],
            "checkpoint_state_hash": admitted["fit"]["checkpoint_state_hash"],
            "wall_seconds": perf_counter() - started}, differences


def verified_origins(context, folder, proof, directory, allow_bridge):
    historical, truth, batches = history_anchor(context, folder, proof)
    numerical, numerical_metrics = numerical_anchor(context, folder, proof)
    for origin in (historical, numerical):
        verify_anchor(context, origin, proof)
    REQUIRE(context.preprocessing["target_scales"] == proof["endpoint_scale_ml"], "fixed L333 scales changed")
    directory.mkdir(parents=True, exist_ok=True)
    qualified = directory / "qualification.json"
    if qualified.is_file():
        result = READ(qualified)
        REQUIRE(result["historical"]["checkpoint_sha256"] == historical["fit"]["checkpoint_sha256"]
                and result["numerical"]["checkpoint_sha256"] == numerical["fit"]["checkpoint_sha256"],
                "archived admission qualification scope changed")
    else:
        source = folder / "historical"
        prediction = any_file(source / "predictions.csv.gz", historical["fit"]["prediction_sha256"])
        history, delta = qualification(context, historical, READ(source / "validation_metrics.json"), prediction)
        control, _ = qualification(context, numerical, numerical_metrics)
        pd.DataFrame(delta, columns=("V1_q50_delta_ml", "V2_q50_delta_ml")).assign(
            sample_id=context.ids(historical["pool"])).to_csv(directory / "historical_U_q50_deltas.csv", index=False)
        result = {"historical": history, "numerical": control, "test_truth_access_count": 0}
        seq._write_json_once(qualified, result)
    REQUIRE(result["numerical"]["pass"], f"{context.seed}: Current-U archived L525 GPU inference parity failed")
    if not result["historical"]["pass"]:
        REQUIRE(allow_bridge, f"{context.seed}: historical L525 requires same-card bridge")
        bridge = directory / "bridge_fit"
        charge_attempt(directory.parent / "bridge_attempts", str(context.seed), 10, bridge)
        if cuda.fit_recovery_status(bridge) == "partial":
            v3.seal_attempt(bridge, directory / "attempts", "partial_Task_B_bridge")
        fit = context.fit(method="historical_l525_bridge", round_index=FIRST, labeled_indices=historical["labeled"],
                          labeled_truth=truth, runtime=bridge, prediction_indices=context.roles["validation"])
        model = load_model(bridge / "best.pt", fit["checkpoint_state_hash"])
        prediction = cuda.predict(model, context, context.roles["validation"])
        actual = point_metrics(context.validation_truth, prediction, context.preprocessing["target_scales"])
        REQUIRE(actual["all_outputs_finite"] and np.isclose(actual["combined_normalized_rmse"],
                fit["best_validation_combined_normalized_rmse"], rtol=0, atol=2e-7), "bridge checkpoint metric mismatch")
        receipt = {"fit": fit, "validation": actual, "historical_source": historical["source_receipt_sha256"]}
        seq._write_json_once(directory / "bridge_receipt.json", receipt)
        historical.update(checkpoint=bridge / "best.pt", fit=fit, origin="historical_A7_M2_L525_bridge",
                          source_receipt_sha256=sha256_file(directory / "bridge_receipt.json"))
        verify_anchor(context, historical, proof)
    return historical, numerical, batches


def charge_attempt(root, key, total, fit_directory=None):
    if fit_directory is not None and cuda.fit_recovery_status(fit_directory) == "complete":
        return
    root.mkdir(parents=True, exist_ok=True)
    files = list(root.glob("*.json"))
    attempts = [path for path in files if path.stem.rsplit("_", 1)[0] == key]
    REQUIRE(len(files) < total and len(attempts) < 2, f"attempt budget exhausted: {key}")
    seq._write_json_once(root / f"{key}_{len(attempts)}.json", {"key": key, "utc": v3.now()})


class StagewiseTrajectory(PairedTrajectory):
    def fit_current(self):
        if self.round > FIRST and not (self.directory / "fit_receipt.json").is_file():
            charge_attempt(self.root.parents[1] / "fit_attempts", f"{self.id}-L{len(self.labeled)}", 180,
                           self.directory / "model")
        return super().fit_current()

    def acquisition(self, fit):
        if self.method in ("current_ivr", "handoff_ivr"):
            seal = self.directory / "acquisition_artifacts/contract.json"
            if not seal.is_file():
                charge_attempt(self.root.parents[1] / "gradient_attempts", f"{self.id}-L{len(self.labeled)}", 90)
            if self.method == "current_ivr":
                return super().acquisition(fit)
            # V4's numerical selector is method-independent for this pair. Its
            # method field is checked by V3, so seal the correct arm identity.
            subclass_method = self.method
            self.method = "current_ivr"
            try:
                ids, contract, extra = super().acquisition(fit)
            finally:
                self.method = subclass_method
            return ids, {**contract, "method": subclass_method}, extra
        current = self.round - FIRST
        if self.method == "historical_replay":
            entry = self.options["batches"][current]
            ids = entry["outgoing_ids"]
            audit = {"historical_source": entry, "intervention_audit_sha256": self.options["intervention_audit_sha256"]}
        else:
            ids = self.options["permutation"][current * BATCH:(current + 1) * BATCH]
            audit = {"permutation_sha256": stable_hash(self.options["permutation"]), "local_round": current}
        v3.b32_positions(ids, self.context.ids(self.pool))
        contract = {"method": self.method, "outer_seed": self.seed, "source_round": self.round,
                    "source_checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
                    "selected_ids_ordered_hash": stable_hash(ids), "audit": audit}
        seq._write_json_once(self.directory / "acquisition_artifacts/contract.json", contract)
        return ids, contract, []


def run(args, packages, gpu_uuid):
    manifest = READ(args.inputs / "manifest.json")
    for relative, expected in manifest.items():
        any_file(args.inputs / relative, expected)
    packet = READ(args.inputs / "stagewise_anchor_evidence.json")
    REQUIRE([seed["seed"] for seed in packet["seeds"]] == list(SEEDS), "Task B input seed set mismatch")
    seq._write_json_once(args.output / "contract.json", {
        "task": "B", "seed_order": list(SEEDS), "arm_order": list(METHODS), "first_budget": 525,
        "final_budget": 813, "main_fits_cap": 180, "bridge_fits_cap": 10, "gradient_banks_cap": 90, "api_cap": 0,
        "gpu_uuid": gpu_uuid, "packages": packages, "source_sha256": sha256_file(Path(__file__)),
        "packet_sha256": sha256_file(args.inputs / "manifest.json"), "allow_bridge": args.allow_bridge,
        "test_truth_access_count": 0,
    })
    target_round = (args.target - 333) // BATCH
    states = {}

    def status(state, active=None, error=None):
        progress = {key: trajectory.progress() for key, trajectory in states.items()}
        synchronized = min((row["active_labels"] - (0 if row["fit_sealed"] else BATCH)
                            for row in progress.values()), default=0) if len(progress) == 20 else None
        atomic_json(args.output / "status.json", {"status": state, "target": args.target, "utc": v3.now(),
                    "pid": os.getpid(), "gpu_uuid": gpu_uuid, "active": active, "error": error,
                    "progress": progress, "synchronized_budget": synchronized,
                    "main_fits": sum(row["main_fits"] for row in progress.values()), "test_truth_access_count": 0,
                    "new_llm_calls": 0})

    active = None
    try:
        for proof in packet["seeds"]:
            seed = proof["seed"]
            active = {"qualification_seed": seed}
            status("QUALIFYING", active)
            context = seq.SequentialSeedContext(seed, admission.formal_partition(seed), args.output / "contexts" / str(seed), PREREG)
            historical, numerical, batches = verified_origins(context, args.inputs / f"seed_{seed}", proof,
                                                               args.output / "qualifications" / str(seed), args.allow_bridge)
            permutation = deterministic_random_permutation(context.ids(historical["pool"]), seed)
            audit_hash = manifest["historical_intervention_audit.md"]
            options = {"historical_replay": {"batches": batches[FIRST:], "intervention_audit_sha256": audit_hash},
                       "current_ivr": {}, "handoff_ivr": {}, "handoff_random": {"permutation": list(permutation)}}
            for method in METHODS:
                key = f"{method}-{seed}"
                state = StagewiseTrajectory(method, context, args.output / "rounds" / key, args.inputs,
                                            numerical if method == "current_ivr" else historical, FIRST, options[method])
                state.restore(LAST)
                states[key] = state
        for index in range(FIRST, target_round):
            for key, state in states.items():
                if state.round > index:
                    continue
                active = {"trajectory": key, "source_budget": len(state.labeled)}
                status("RUNNING", active)
                state.step()
                print(f"Task B {key} sealed L{len(state.labeled)}", flush=True)
        status("COMPLETE" if target_round == LAST else "PAUSED")
    except (Exception, KeyboardInterrupt) as error:
        status("PARTIAL", active, f"{type(error).__name__}: {error}")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "output", "lease-root"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--target", type=int, choices=tuple(range(557, 814, 32)), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--allow-bridge", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    gpu_uuid = cuda.bind_cuda_before_runtime(args.gpu)
    REQUIRE(args.lease_root.name == gpu_uuid and os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8",
            "Task B requires the selected physical GPU lease and the historical cuBLAS configuration")
    REQUIRE(not args.output.is_relative_to(args.inputs) and not args.inputs.is_relative_to(args.output), "use isolated outputs")
    check_inputs()
    legacy = cuda.legacy_adapter()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with cuda.physical_gpu_lease(args.lease_root, args.gpu):
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, gpu_uuid)
            REQUIRE(torch.cuda.get_device_capability(device) == (8, 0), "Task B requires a qualified A100")
            with legacy.cuda_adapter(device):
                run(args, packages, gpu_uuid)


if __name__ == "__main__":
    main()
