"""Freeze and run the five-seed, one-replacement L333→365 pilot without API."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = ROOT / "research/purellm_protocol_value_audit_20261205"
V4 = ROOT / "studies/active_learning/numerical_al_v4_method_improvement_20261202"
SEEDS = (157, 887, 2357, 6101, 12203)
ARMS = ("A", "B", "C")
ALT_12203 = "6b5982c6e1bbaadd6a95"
TAILS = ("p95", "p99", "max")
LIMIT_PCT = 1.0
ARCHIVE = "1dbbdee0a732fad48156d957805c6b8a115bc575"


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def hash_file(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def seal(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f"immutable receipt changed: {path}")
        return
    atomic(path, value)


def atomic(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def swap(batch, outgoing, incoming):
    if len(batch) != 32 or len(set(batch)) != 32 or outgoing not in batch or incoming in batch:
        raise RuntimeError("invalid one-slot replacement")
    return [incoming if value == outgoing else value for value in batch]


def archive_choice(seed, source, incoming, reason):
    relative = f"reports/purellm_a7_final_20261130/selections/seed_{seed}_accepted_rounds.jsonl"
    raw = subprocess.check_output(["git", "show", f"{ARCHIVE}:{relative}"], cwd=ROOT)
    if sha256(raw).hexdigest() != source["old_purellm"]["accepted_rounds_sha256"]:
        raise RuntimeError(f"{seed}: historical choices fail checksum")
    first = json.loads(raw.splitlines()[0])
    selected, = [row for row in first["ordered_choices"] if row["frozen_candidate_id"] == incoming]
    if (first["provenance"]["previous_checkpoint_sha256"] != source["checkpoint_sha256"]
            or first["provenance"]["selection_sha256"] != source["old_purellm"]["selection_sha256"]
            or selected["reason"] != reason):
        raise RuntimeError(f"{seed}: source historical reason or starting state drift")
    return selected


def freeze(output):
    screen = AUDIT / "ivr_pilot_screening.csv"
    witnesses = AUDIT / "ivr_receipt.json"
    provenance = AUDIT / "l333_provenance.json"
    audited = {row["seed"]: row for row in read(witnesses)["seeds"]}
    source = {row["seed"]: row for row in read(provenance)["seeds"]}
    old_rows = [row for row in csv_rows(screen) if row["source"] == "purellm_old"]
    candidates = {}
    for seed in SEEDS:
        rule = "historical_candidate_reason_present"
        if seed == 12203:
            rule = "lowest_cost_with_strict_axis_comparator_within_0.05pp"
        rows = [row for row in old_rows if int(row["seed"]) == seed]
        chosen, = [row for row in rows if row["screen_result"] == rule]
        incoming = chosen["candidate_id"]
        if seed == 12203 and incoming != ALT_12203:
            raise RuntimeError("12203 predeclared strict-match alternate changed")
        outgoing = chosen["outgoing_id"]
        control = chosen["numeric_strict_axis_match_incoming_id"]
        archived_reason = archive_choice(seed, source[seed], incoming, chosen["archived_candidate_reason"])
        ids = audited[seed]["ordered_frozen_b32"]
        if digest(ids) != source[seed]["ordered_batch_sha256"]["gradient_ivr32"]:
            raise RuntimeError(f"{seed}: original IVR ordered batch no longer matches its receipt")
        batches = {"A": ids, "B": swap(ids, outgoing, incoming), "C": swap(ids, outgoing, control)}
        risk = dict(A=0.0, B=float(chosen["ivr_reduction_cost_pct"]),
                    C=float(chosen["numeric_strict_axis_match_ivr_reduction_cost_pct"]))
        coverage = {
            arm: {f"{space}_{tail}": float(chosen[f"{prefix}{space}_{tail}_delta"])
                  for space in ("chemical", "latent") for tail in TAILS}
            for arm, prefix in (("B", ""), ("C", "numeric_strict_axis_match_"))
        }
        contrasts = {arm: json.loads(chosen[f"{prefix}added_strict_contrasts"])
                     for arm, prefix in (("B", ""), ("C", "numeric_strict_axis_match_"))}
        if (max(risk.values()) > LIMIT_PCT or any(value > 1e-10 for row in coverage.values() for value in row.values())
                or any(not any(edge["axis"] in ("ea", "sample_volume") for edge in row) for row in contrasts.values())):
            raise RuntimeError(f"{seed}: constrained swap is no longer eligible")
        candidates[str(seed)] = {
            "source": source[seed],
            "source_candidate_choice": archived_reason,
            "batches": batches,
            "ordered_batch_sha256": {arm: digest(batch) for arm, batch in batches.items()},
            "removed_id": outgoing,
            "incoming_ids": {"B": incoming, "C": control},
            "all_preregistered_screening_rows": rows,
            "archive_cpu_bank": audited[seed]["risk_bank"],
            "cpu_relative_risk_loss_pct": risk,
            "cpu_B_vs_C_risk_gap_percentage_points": abs(risk["B"] - risk["C"]),
            "coverage_tail_delta_from_A": coverage,
            "strict_edges": contrasts,
        }
    seal(output, {
        "study": "Task C single replacement, five paired seeds, L333–365",
        "threshold_pct": LIMIT_PCT,
        "development_only": True,
        "new_api_calls": 0,
        "choice_rule": "Use the archived first eligible strict pairs for four seeds and the preregistered 12203 oxime match",
        "coverage_tolerance": 1e-10,
        "risk_gate": "Recheck all preselected batches on the sealed V4 CUDA bank before training",
        "source_sha256": {path.name: hash_file(path) for path in
                          (screen, witnesses, provenance, AUDIT / "pilot.md", AUDIT / "ivr_all_single_swaps.csv.gz")},
        "seeds": candidates,
    })


def check_cuda_bank(phase_a, seed, item, context, labeled, pool, physical):
    import numpy as np
    from studies.active_learning.numerical_al_v2_20261127.audit_purellm import PHYSICAL_KEYS
    from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_posterior_factors
    from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

    source = item["source"]
    directory = phase_a / "rounds" / f"common-current_ivr-{seed}" / "round_00"
    selected = read(directory / "selection_receipt.json")
    binding = selected["acquisition_contract"]
    phase = read(phase_a / "contract.json")
    if (phase["phase"] != "A" or phase["test_truth_access_count"] != 0
            or phase["software_sha256"]["ivr.py"] != hash_file(V4 / "ivr.py")
            or phase["software_sha256"]["FROZEN_CONFIG.json"] != hash_file(V4 / "FROZEN_CONFIG.json")
            or selected["seed"] != seed or selected["test_truth_access_count"] != 0
            or selected["outgoing_ids"] != item["batches"]["A"]
            or binding["source_checkpoint_sha256"] != source["checkpoint_sha256"]
            or binding["source_checkpoint_state_hash"] != source["checkpoint_state_hash"]
            or binding["ordered_labeled_ids_hash"] != source["ordered_L_sha256"]
            or binding["ordered_pool_ids_hash"] != source["ordered_U_sha256"]
            or binding["ordered_reference_ids_hash"] != source["ordered_U_sha256"]
            or binding["audit"]["reference"] != "current_u"
            or binding["selected_ids_ordered_hash"] != item["ordered_batch_sha256"]["A"]):
        raise RuntimeError(f"{seed}: CUDA bank source provenance differs")
    path = directory / "acquisition_artifacts" / "gradient_bank.npy"
    bank_hash = hash_file(path)
    if bank_hash != binding["files"]["acquisition_artifacts/gradient_bank.npy"]:
        raise RuntimeError(f"{seed}: CUDA bank digest mismatch")
    bank = np.load(path, allow_pickle=False)
    if bank.shape != (3330, 2, 512) or not np.isfinite(bank).all():
        raise RuntimeError(f"{seed}: unexpected CUDA bank")
    positions = {key: index for index, key in enumerate(context.ids(pool))}
    factors = gradient_posterior_factors(bank[len(labeled):], bank[:len(labeled)],
                                         prior_precision=1, observation_noise=np.eye(2))
    vectors = factors.reshape(-1, factors.shape[-1])
    moment = (vectors.T @ vectors) / len(vectors)
    reductions = {}
    for arm, batch in item["batches"].items():
        indices = [positions[key] for key in batch]
        result = select_gradient_ivr(bank, labeled, pool, selected_candidate_positions=indices)["audit"]
        reduction = result["initial_risk"] - result["final_risk"]
        chosen = factors[indices].reshape(-1, factors.shape[-1])
        direct = float(np.trace(np.linalg.solve(
            np.eye(len(chosen)) + chosen @ chosen.T, (chosen @ moment) @ chosen.T)))
        if not np.isclose(direct, reduction, atol=1e-10, rtol=1e-9):
            raise RuntimeError(f"{seed}/{arm}: independent full-batch IVR checks disagree")
        reductions[arm] = float(reduction)
    archived = binding["audit"]
    archived_gain = archived["initial_risk"] - archived["final_risk"]
    if not np.isclose(archived_gain, reductions["A"], atol=1e-10, rtol=1e-9):
        raise RuntimeError(f"{seed}: CUDA original B32 gain differs from its V4 receipt")
    losses = {arm: 100 * (1 - gain / reductions["A"]) for arm, gain in reductions.items()}
    if max(losses.values()) > LIMIT_PCT:
        raise RuntimeError(f"{seed}: one or more frozen swaps exceeded 1 percent on archived CUDA")
    kept = set(item["batches"]["A"]) - {item["removed_id"]}
    by_id = physical.set_index("sample_id").loc[:, list(PHYSICAL_KEYS)]
    for arm, edges in item["strict_edges"].items():
        row = by_id.loc[item["incoming_ids"][arm]]
        for edge in edges:
            counter = by_id.loc[edge["counterpart_id"]]
            axis = {"ea": "EA_fraction", "sample_volume": "V/ul"}[edge["axis"]]
            available = set(context.ids(labeled)) if edge["counterpart_role"] == "L333" else kept
            if (edge["counterpart_id"] not in available or row.isna().any() or counter.isna().any()
                    or row[axis] == counter[axis] or not row.drop(axis).equals(counter.drop(axis))
                    or not np.isclose(float(edge["row_level"]), row[axis], atol=1e-12, rtol=1e-12)
                    or not np.isclose(float(edge["counterpart_level"]), counter[axis], atol=1e-12, rtol=1e-12)):
                raise RuntimeError(f"{seed}/{arm}: strict condition edge changed")
    return {"bank_source": "archived_CUDA_V4_current_u", "bank_sha256": bank_hash,
            "bank_selection_receipt_sha256": hash_file(directory / "selection_receipt.json"),
            "bank_physical_gpu_uuid": phase["physical_gpu_uuid"],
            "archived_cuda_IVR_gain": reductions, "archived_cuda_relative_risk_loss_pct": losses,
            "archived_cuda_B_vs_C_risk_gap_percentage_points": abs(losses["B"] - losses["C"]),
            "coverage_tail_delta_from_A": item["coverage_tail_delta_from_A"],
            "strict_edges": item["strict_edges"], "new_banks": 0, "test_truth_access_count": 0}


def run(args):
    import fcntl
    import numpy as np
    import torch
    from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
    from src.qgeognn_al.active_learning_v2.benchmark_protocol import initialization_seed
    from src.qgeognn_al.active_learning_v2.runner import fit_from_same_initialization
    from src.qgeognn_al.evaluation.point import point_metrics
    from studies.active_learning.numerical_al_v2_20261127 import run_cuda as cuda
    from studies.active_learning.numerical_al_v2_20261127.audit_purellm import validation_response
    from studies.active_learning.numerical_al_v2_20261127.states import PREREG, check_inputs, load_model, snapshot
    from studies.active_learning.numerical_al_v2_20261127.summarize_local_response import features
    from studies.active_learning.numerical_al_v3_long_horizon_20261129 import run_v3
    from studies.active_learning.numerical_al_v3_long_horizon_20261129.admission import formal_partition

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    gpu_uuid = cuda.bind_cuda_before_runtime(args.gpu)
    if args.lease_root.name != gpu_uuid:
        raise RuntimeError("the physical GPU lease is not keyed to the requested UUID")
    reference_hardware = read(args.hardware)
    if (reference_hardware["status"] != "PASS" or reference_hardware["passed_seeds"] != list(SEEDS)
            or reference_hardware["test_truth_access_count"] != 0):
        raise RuntimeError("missing original A100 hardware qualification")
    audit = read(args.contract)
    args.output.mkdir(parents=True, exist_ok=True)
    allowed = {"test_truth_access_count": 0, "new_api_calls": 0, "new_gradient_banks": 0}
    with (args.output / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with cuda.physical_gpu_lease(args.lease_root, args.gpu):
            check_inputs()
            legacy = cuda.legacy_adapter()
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, gpu_uuid)
            card = torch.cuda.get_device_name(device)
            driver = subprocess.check_output(["nvidia-smi", "-i", gpu_uuid, "--query-gpu=driver_version",
                                              "--format=csv,noheader"], text=True).strip()
            if (card != "NVIDIA A100-SXM4-80GB" or packages != reference_hardware["packages"]
                    or tuple(torch.cuda.get_device_capability(device)) != (8, 0) or driver != "595.91.07"):
                raise RuntimeError("target device/software differs from the frozen A100 environment")
            seal(args.output / "run_contract.json", {
                **allowed, "batch_contract_sha256": hash_file(args.contract), "runner_sha256": hash_file(Path(__file__)),
                "gpu_uuid": gpu_uuid, "gpu_model": card, "driver": driver, "packages": packages,
                "qualification_reference_sha256": hash_file(args.hardware),
                "seed_count": len(SEEDS), "arms": list(ARMS), "expected_new_fits": 15,
                "validation_only": True, "frozen_v4_bank_path": str(args.v4_phase_a),
            })
            physical = features()
            contexts = {}
            with legacy.cuda_adapter(device):
                # All candidates and gates are verified before the first acquisition label is read.
                for seed in SEEDS:
                    context = seq.SequentialSeedContext(seed, formal_partition(seed),
                                                        args.output / "contexts" / str(seed), PREREG)
                    labeled, pool, anchor_path, anchor = snapshot(context, args.anchor_root, 0)
                    item = audit["seeds"][str(seed)]
                    if (anchor["checkpoint_sha256"] != item["source"]["checkpoint_sha256"]
                            or anchor["checkpoint_state_hash"] != item["source"]["checkpoint_state_hash"]
                            or digest(context.ids(labeled)) != item["source"]["ordered_L_sha256"]
                            or digest(context.ids(pool)) != item["source"]["ordered_U_sha256"]):
                        raise RuntimeError(f"{seed}: L333 state differs from frozen candidate conditions")
                    qual = check_cuda_bank(args.v4_phase_a, seed, item, context, labeled, pool, physical)
                    model = load_model(anchor_path, anchor["checkpoint_state_hash"])
                    prediction = cuda.predict(model, context, context.roles["validation"])
                    metrics = point_metrics(context.validation_truth, prediction, context.preprocessing["target_scales"])
                    source_round = args.v4_phase_a / "rounds" / f"common-current_ivr-{seed}" / "round_00"
                    source_receipt = read(source_round / "fit_receipt.json")
                    prediction_path = source_round / "validation_predictions.npy"
                    if hash_file(prediction_path) != source_receipt["files"]["validation_predictions.npy"]:
                        raise RuntimeError(f"{seed}: L333 reference predictions fail checksum")
                    prior_prediction = np.load(prediction_path, allow_pickle=False)
                    max_q50 = float(np.max(np.abs(prediction[:, [1, 4]] - prior_prediction[:, [1, 4]])))
                    delta_nrmse = abs(metrics["combined_normalized_rmse"]
                                      - source_receipt["validation"]["combined_normalized_rmse"])
                    if not metrics["all_outputs_finite"] or delta_nrmse > 1e-5 or max_q50 > 1e-3:
                        raise RuntimeError(f"{seed}: L333 target hardware inference qualification failed")
                    qual.update({"L333_validation": metrics, "L333_max_q50_difference_ml": max_q50,
                                 "L333_abs_NRMSE_difference": delta_nrmse,
                                 "anchor_checkpoint_sha256": anchor["checkpoint_sha256"],
                                 "ordered_development_ids_sha256": digest(context.ids(context.roles["validation"])),
                                 "target_scales": context.preprocessing["target_scales"],
                                 "initialization_hash": anchor["initialization_hash"]})
                    seal(args.output / "qualification" / f"seed_{seed}.json", qual)
                    contexts[seed] = (context, labeled, pool, anchor, item)
                completed = {}
                new_fits = 0
                for index, seed in enumerate(SEEDS):
                    context, labeled, pool, anchor, item = contexts[seed]
                    order = ARMS[index % 3:] + ARMS[:index % 3]
                    for arm in order:
                        identifier = f"{seed}/{arm}"
                        destination = args.output / "fits" / str(seed) / arm
                        if (destination / "complete.json").is_file():
                            record = read(destination / "complete.json")
                            if any(hash_file(destination / filename) != expected
                                   for filename, expected in record["files"].items()):
                                raise RuntimeError(f"{identifier}: resumed fit files do not match terminal seal")
                            completed[identifier] = record
                            continue
                        if args.stop_after_new_fits is not None and new_fits >= args.stop_after_new_fits:
                            atomic(args.output / "status.json", {**allowed, "status": "PAUSED", "completed": list(completed),
                                                                "new_fits_this_invocation": new_fits})
                            return
                        atomic(args.output / "status.json", {**allowed, "status": "RUNNING", "completed": list(completed),
                                                            "active": identifier, "new_fits_this_invocation": new_fits})
                        batch = item["batches"][arm]
                        selection = {"batch": batch, "ordered_b32_sha256": item["ordered_batch_sha256"][arm],
                                     "qualification_sha256": hash_file(args.output / "qualification" / f"seed_{seed}.json"),
                                     "seed": seed, "arm": arm}
                        indices = run_v3.b32_positions(batch, context.ids(pool))
                        next_labeled = np.r_[labeled, pool[indices]]
                        seal(destination / "selection.json", selection)
                        store = context.new_method_store()
                        store.freeze_acquisitions(batch)
                        revealed = store.reveal(batch, "after_acquisition_fit")
                        seal(destination / "reveal.json", {"selection_sha256": hash_file(destination / "selection.json"),
                                                          "label_access": store.audit[-1]})
                        model_dir = destination / "model"
                        if cuda.fit_recovery_status(model_dir) == "partial":
                            run_v3.seal_attempt(model_dir, destination / "attempts", "partial_task_c_main_fit")
                        valid = context.roles["validation"]
                        start = perf_counter()
                        fit = fit_from_same_initialization(
                            atom_base=context.atom, angle=context.angle, normalization=context.normalization,
                            preprocessing=context.preprocessing, train_indices=next_labeled,
                            train_truth=np.vstack((context.l0_truth, revealed)), validation_indices=valid,
                            validation_truth=context.validation_truth, prediction_indices=valid,
                            prediction_sample_ids=context.ids(valid), initialization_seed=initialization_seed(seed),
                            training_config=context.training_config(0), runtime=model_dir,
                            contract={"study": "Task C", "method": arm, "round": 1, "outer_seed": seed,
                                      "context_hash": digest(context.context_contract), "prediction_role": "development",
                                      "train_sample_ids": context.ids(next_labeled),
                                      "validation_sample_ids": context.ids(valid),
                                      "ordered_b32_sha256": selection["ordered_b32_sha256"],
                                      "physical_gpu_uuid": gpu_uuid})
                        if (fit["initialization_hash"] != anchor["initialization_hash"]
                                or fit["test_labels_used_for_fit_or_checkpoint_selection"] != 0):
                            raise RuntimeError(f"{identifier}: fixed initialization/test contract drift")
                        model = load_model(model_dir / "best.pt", fit["checkpoint_state_hash"])
                        prediction = cuda.predict(model, context, valid)
                        metrics = point_metrics(context.validation_truth, prediction, context.preprocessing["target_scales"])
                        if (not metrics["all_outputs_finite"]
                                or abs(metrics["combined_normalized_rmse"]
                                       - fit["best_validation_combined_normalized_rmse"]) > 2e-7):
                            raise RuntimeError(f"{identifier}: fit and checkpoint development metric disagree")
                        response = validation_response(physical, valid, context.validation_truth, prediction[:, [1, 4]])
                        for row in response:
                            row["true_change_at_least_0p1ml"] = int(row["true_change_at_least_0p1ml"])
                        record = {**allowed, "seed": seed, "arm": arm, "budget": 365,
                                  "validation": metrics, "condition_response": response, "fit": fit,
                                  "elapsed_seconds": perf_counter() - start,
                                  "files": {name: hash_file(destination / name) for name in
                                            ("selection.json", "reveal.json", "model/best.pt", "model/fit_audit.json",
                                             "model/predictions.csv.gz", "model/timing.json")}}
                        seal(destination / "complete.json", record)
                        completed[identifier] = record
                        new_fits += 1
                        print(f"Task C sealed {identifier}, development NRMSE={metrics['combined_normalized_rmse']:.9f}",
                              flush=True)
                seal(args.output / "completed_fits.json", completed)
                atomic(args.output / "status.json", {**allowed, "status": "COMPLETE", "completed": list(completed),
                                                    "new_fits_this_invocation": new_fits})


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    freezing = command.add_parser("freeze")
    freezing.add_argument("--output", type=Path, default=HERE / "task_c_batches.json")
    running = command.add_parser("run")
    for name in ("contract", "output", "anchor-root", "lease-root", "hardware"):
        running.add_argument(f"--{name}", type=Path, required=True)
    running.add_argument("--v4-phase-a", type=Path, required=True)
    running.add_argument("--gpu", type=int, required=True)
    running.add_argument("--stop-after-new-fits", type=int)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.output)
    else:
        run(args)


if __name__ == "__main__":
    cli()
