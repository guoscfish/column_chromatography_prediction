"""Run legal same-state contrast and scenario B32 refits on the qualified EIT GPU."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.coverage import coreset_tp_select
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import validation_response
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

from . import gpu_screen as g
from .condition_contrast_ivr import AXES, TARGET_WEIGHTS, load_public_conditions, select_condition_contrast_ivr
from .online_teacher import fit_teacher
from .scenario_rerank import covariance_from_feedback, rank_menu

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "FOLLOWUP_FROZEN_CONFIG.json"
CONFIG = g.pilot.read(CONFIG_PATH)
SEEDS = CONFIG["seeds"]
BUDGET = CONFIG["source_budget"]
N = CONFIG["batch_size"]
ARMS = CONFIG["candidate_menu"]
RECIPE = CONFIG["scenario"]
METRIC = "combined_normalized_rmse"


def feedback_covariance(path, context, labeled):
    columns = ["V1_q50_residual_l333_sd", "V2_q50_residual_l333_sd"]
    table = pd.read_csv(path, usecols=["seed", "preselection_budget", "sample_id", *columns])
    known = table.loc[table.seed.eq(context.seed)]
    previous_rounds = list(range(333, BUDGET, N))
    known_ids = context.ids(labeled[len(context.roles["l0"]):])
    ledger = known.groupby("preselection_budget").size().to_dict()
    if (ledger != dict.fromkeys(previous_rounds, N) or known.sample_id.tolist() != known_ids
            or len(set(known_ids)) != len(known_ids)):
        raise RuntimeError("Prequential evidence needs exactly this N0 seed's L525 acquisition history")
    stats = covariance_from_feedback(known[columns], RECIPE["covariance_diagonal_shrinkage"], RECIPE["eigenvalue_floor"])
    return stats, {"prior_budgets": previous_rounds, "prequential_labels_already_in_L": len(known),
                   "feedback_ids_sha256": stable_hash(known_ids), "covariance": stats.tolist()}


def archived_design(args, context):
    root = args.n0 / "trajectories" / f"N0-{context.seed}" / "round_06"
    before = g.pilot.bound_round(root, context, BUDGET)
    selection_path = root / "selection_receipt.json"
    selection = g.pilot.read(selection_path)
    fit = before["record"]["fit"]
    l, u = (before["arrays"][f"{role}_indices"] for role in ("labeled", "unlabeled"))
    name = "acquisition_artifacts/gradient_bank.npy"
    bank_path = root / name
    bank_sha = sha256_file(bank_path)
    acquisition = selection["acquisition_contract"]
    g.pilot.require(
        selection["fit_receipt_sha256"] == sha256_file(before["path"])
        and not selection["test_truth_access_count"]
        and acquisition["source_checkpoint_sha256"] == fit["checkpoint_sha256"]
        and acquisition["ordered_labeled_ids_hash"] == stable_hash(context.ids(l))
        and acquisition["ordered_pool_ids_hash"] == stable_hash(context.ids(u))
        and bank_sha == selection["files"][name] == acquisition["files"][name],
        "Archived bank source or coordinates differ",
    )
    bank = np.load(bank_path, allow_pickle=False)
    a0 = select_gradient_ivr(bank, l, u)
    archived = g.pilot.cuda_locations(selection["outgoing_ids"], context.ids(u))
    g.pilot.require(np.array_equal(archived, a0["selected_candidate_positions"]), "Frozen A0 replay differs")
    return before, l, u, bank, archived, {"bank_sha256": bank_sha, "archive_selection_sha256": sha256_file(selection_path)}


def prepare(args, context, public):
    directory = args.output / f"seed_{context.seed}"
    directory.mkdir(exist_ok=True)
    path = directory / "menu.json"
    plan_started = time.perf_counter()
    before, labeled, pool, bank, a0, source = archived_design(args, context)
    checkpoint = before["record"]["fit"]
    if path.is_file():
        menu = g.pilot.read(path)
        g.pilot.require(menu["source"] == source and menu["checkpoint_sha256"] == checkpoint["checkpoint_sha256"]
                        and menu["ordered_U_sha256"] == stable_hash(context.ids(pool)), "Incompatible prior menu")
        return
    g.deadline(args)
    model = g.load_model(before["checkpoint"], checkpoint["checkpoint_state_hash"])
    q50 = g.cuda.predict(model, context, pool)[:, (1, 4)]
    latent_path = before["path"].parent / "latent.npy"
    if sha256_file(latent_path) != before["record"]["files"]["latent.npy"]:
        raise RuntimeError("Archived Core-set representation checksum differs")
    latent = np.load(latent_path, allow_pickle=False)
    if latent.shape != (len(labeled) + len(pool), 128):
        raise RuntimeError("Archived Core-set representations have invalid geometry")
    core = coreset_tp_select(latent[len(labeled):], latent[:len(labeled)], N)
    random = np.random.default_rng(context.seed + CONFIG["random_seed_offset"]).choice(len(pool), N, replace=False)
    contrast = select_condition_contrast_ivr(bank, labeled, pool, public, batch_size=N,
                                              max_trace_scale=CONFIG["contrast_max_trace_scale"])
    batches = dict(zip(ARMS, (a0, contrast["selected_candidate_positions"], core, random), strict=True))
    _, known_truth = g.historical_labeled_truth(context, labeled)
    reference_teacher, teacher_audit = fit_teacher(
        context.data.iloc[labeled], known_truth, context.data.iloc[pool], context.seed,
    )
    covariance, feedback_audit = feedback_covariance(args.feedback, context, labeled)
    scales = np.array([context.preprocessing["target_scales"][end] for end in ("V1", "V2")])
    rank = rank_menu(bank, len(labeled), batches, q50 / scales, reference_teacher / scales, covariance,
                     mean_mix=RECIPE["candidate_teacher_mean_mix"], endpoint_scale=RECIPE["endpoint_update_scale"])
    inputs_path = directory / "scenario_inputs.npz"
    np.savez_compressed(inputs_path, positions=pool, q50=q50, teacher=reference_teacher, scales=scales)
    entries = {}
    for name, positions in batches.items():
        ids = context.ids(pool[positions])
        if len(positions) != N or not np.array_equal(g.pilot.cuda_locations(ids, context.ids(pool)), positions):
            raise RuntimeError(f"Malformed sealed choice {name}")
        entries[name] = {"ids": ids, "ids_sha256": stable_hash(ids), "positions": np.asarray(positions).tolist(),
                         "overlap_with_a0": len(set(positions) & set(a0))}
    g.seq._write_json_once(path, {
        "seed": context.seed, "source_budget": BUDGET, "source": source,
        "source_fit_receipt_sha256": sha256_file(before["path"]),
        "checkpoint_sha256": checkpoint["checkpoint_sha256"], "ordered_L_sha256": stable_hash(context.ids(labeled)),
        "ordered_U_sha256": stable_hash(context.ids(pool)), "menu": entries, "contrast_audit": contrast["audit"],
        "scenario": rank, "scenario_inputs_sha256": sha256_file(inputs_path), "teacher_audit": teacher_audit,
        "feedback_audit": feedback_audit, "wall_seconds": time.perf_counter() - plan_started,
        "current_U_labels_read": 0, "direct_risk_reference_labels_read": 0, "sealed_test_label_access": 0,
    })
    print(f"MENU_SEALED seed={context.seed} rankings={rank['rankings']}", flush=True)


def evaluate(args, context, public, cohort_menu):
    root = args.output / f"seed_{context.seed}"
    menu_path = root / "menu.json"
    menu = g.pilot.read(menu_path)
    before, after, labeled, pool, archived_b32, archive_binding = g.archived_transition(args, context, BUDGET)
    anchor_fit = before["record"]["fit"]
    g.pilot.require(
        sha256_file(menu_path) == cohort_menu[str(context.seed)]
        and menu["source_fit_receipt_sha256"] == sha256_file(before["path"])
        and menu["source"]["archive_selection_sha256"] == archive_binding["selection"]
        and stable_hash(context.ids(labeled)) == menu["ordered_L_sha256"]
        and stable_hash(context.ids(pool)) == menu["ordered_U_sha256"]
        and np.array_equal(menu["menu"]["current_ivr"]["positions"], archived_b32),
        "Cohort menu or A0 is unbound",
    )
    truth_path = context.roles["validation"]
    for artifact in (before, after):
        reference_model = g.load_model(artifact["checkpoint"], artifact["record"]["fit"]["checkpoint_state_hash"])
        if not np.array_equal(g.cuda.predict(reference_model, context, truth_path)[:, (1, 4)],
                              artifact["arrays"]["validation_predictions"][:, (1, 4)]):
            raise RuntimeError("Archived L525/L557 q50 forward qualification differs")
    prior = g.pilot.point(context, before["arrays"]["validation_predictions"])
    results = {}
    fitted = {}
    for name in ARMS:
        data = menu["menu"][name]
        ids = data["ids"]
        positions = g.pilot.cuda_locations(ids, context.ids(pool))
        g.pilot.require(positions.tolist() == data["positions"] and stable_hash(ids) == data["ids_sha256"],
                        "Changed batch before reveal")
        arm = root / name
        arm.mkdir(exist_ok=True)
        result_path = arm / "result.json"
        if result_path.is_file():
            record = g.pilot.read(result_path)
            if record["menu_sha256"] != sha256_file(menu_path) or sha256_file(arm / "validation_predictions.npy") != record["validation_predictions_sha256"]:
                raise RuntimeError("Invalid existing fit artifact")
        else:
            existing = fitted.get(tuple(ids))
            if name == "current_ivr":
                predicted = after["arrays"]["validation_predictions"]
                fit = after["record"]["fit"]
                new_fit, elapsed, reuse = 0, 0, "verified_archive_a0"
            elif existing:
                predicted = np.load(root / existing / "validation_predictions.npy", allow_pickle=False)
                fit = results[existing]
                new_fit, elapsed, reuse = 0, 0, existing
            else:
                g.deadline(args)
                store, known = g.historical_labeled_truth(context, labeled)
                store.freeze_acquisitions(ids)
                truth = store.reveal(ids, "after_acquisition_fit")
                g.seq._write_json_once(arm / "reveal.json", {"menu_sha256": sha256_file(menu_path),
                    "cohort_sha256": sha256_file(args.output / "cohort_seal.json"),
                    "selected_ids_sha256": data["ids_sha256"], "access": store.audit[-1], "test_truth_access_count": 0})
                fit = g.fit_context(context, arm / "model", np.r_[labeled, pool[positions]], np.vstack((known, truth)),
                                    f"v5_followup_{name}", (BUDGET - 333) // N + 1)
                g.pilot.require(fit["initialization_hash"] == anchor_fit["initialization_hash"] and
                                fit["train_ids_hash"] == ids_hash(context.ids(np.r_[labeled, pool[positions]])),
                                "Refit departed from the frozen initialization or ordered training IDs")
                model = g.load_model(arm / "model/best.pt", fit["checkpoint_state_hash"])
                predicted = g.cuda.predict(model, context, truth_path)
                new_fit, elapsed, reuse = 1, fit["training_seconds"], None
            np.save(arm / "validation_predictions.npy", predicted, allow_pickle=False)
            response = validation_response(public, truth_path, context.validation_truth, predicted[:, (1, 4)])
            for entry in response:
                entry["true_change_at_least_0p1ml"] = int(entry["true_change_at_least_0p1ml"])
            record = {
                "seed": context.seed, "choice": name, "source_budget": BUDGET,
                "checkpoint_sha256": fit["checkpoint_sha256"], "menu_sha256": sha256_file(menu_path),
                "new_full_fits": new_fit, "training_seconds": elapsed, "reuse": reuse,
                "validation_predictions_sha256": sha256_file(arm / "validation_predictions.npy"),
                "condition_response": response, **g.pilot.point(context, predicted),
            }
            g.seq._write_json_once(result_path, record)
            print(f"FIT_SEALED seed={context.seed} choice={name} nrmse={record[METRIC]:.8f} reuse={reuse}", flush=True)
        results[name] = record
        fitted[tuple(ids)] = name
    g.seq._write_json_once(root / "complete.json", {
        "seed": context.seed, "preselection": prior, "source_budget": BUDGET,
        "menu_sha256": sha256_file(menu_path), "arm_results": {arm: sha256_file(root / arm / "result.json") for arm in ARMS},
        "new_full_fits": sum(row["new_full_fits"] for row in results.values()), "sealed_test_label_access": 0,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("n0", "output", "lease-root", "hardware-parity", "parity-source", "feedback"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--deadline-unix", type=int, required=True)
    args = parser.parse_args()
    for path in (args.n0, args.lease_root, args.parity_source):
        if args.output.resolve().is_relative_to(path.resolve()) or path.resolve().is_relative_to(args.output.resolve()):
            parser.error("Output must be separate from the protected source artifacts")
    g.pilot.require(sha256_file(args.feedback) == RECIPE["feedback_sha256"], "Frozen feedback file changed")
    g.pilot.require(dict(zip(("current_U", *AXES), TARGET_WEIGHTS, strict=True)) == CONFIG["contrast_axis_weights"],
                    "Condition target configuration changed")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    uuid = g.cuda.bind_cuda_before_runtime(args.gpu)
    g.deadline(args)
    g.check_inputs()
    if args.lease_root.name != uuid:
        parser.error("Wrong physical GPU lease")
    legacy = g.cuda.legacy_adapter()
    with g.cuda.physical_gpu_lease(args.lease_root, args.gpu):
        _, packages = legacy.frozen_inputs()
        options = SimpleNamespace(source=args.parity_source, hardware_parity=args.hardware_parity)
        parity = g.pilot.read(args.hardware_parity)
        g.pilot.require(parity["packages"] == packages and
                        g._parity_ok(options, uuid, g.pilot.read(args.parity_source / "contract.json")),
                        "Five-seed device qualification differs")
        device = legacy.configure_device()
        g.cuda.verified_cuda_uuid(device, uuid)
        args.output.mkdir(parents=True, exist_ok=True)
        hashes = {name: sha256_file(HERE / name) for name in (
            Path(__file__).name, "FOLLOWUP_FROZEN_CONFIG.json", "scenario_rerank.py",
            "condition_contrast_ivr.py", "online_teacher.py",
        )}
        g.seq._write_json_once(args.output / "launch.json", {
            "hashes": hashes, "gpu_uuid": uuid, "packages": packages,
            "qualification_sha256": sha256_file(args.hardware_parity), "candidate_fit_cap": CONFIG["new_full_fit_cap"],
            "source_budget": BUDGET, "new_paid_compute_instances": 0, "paid_llm_calls": 0,
        })
        print(f"QUALIFIED_DEVICE uuid={uuid} L{BUDGET}", flush=True)
        public = load_public_conditions()
        with legacy.cuda_adapter(device), threadpool_limits(2):
            for seed in SEEDS:
                g.deadline(args)
                context = g.seq.SequentialSeedContext(seed, g.seq._partition(seed), args.output / "contexts" / str(seed), g.PREREG)
                g.pilot.require(public.sample_id.tolist() == context.data.sample_id.tolist(), "Public canonical row order differs")
                prepare(args, context, public)
                del context
            menus = {str(seed): sha256_file(args.output / f"seed_{seed}" / "menu.json") for seed in SEEDS}
            g.seq._write_json_once(args.output / "cohort_seal.json", {
                "frozen_config_sha256": hashes["FOLLOWUP_FROZEN_CONFIG.json"], "ordered_seeds": SEEDS,
                "menus": menus, "current_candidate_labels_read_during_selection": 0,
            })
            print("COHORT_SEALED all five pre-reveal menus", flush=True)
            for seed in SEEDS:
                g.deadline(args)
                context = g.seq.SequentialSeedContext(seed, g.seq._partition(seed), args.output / "contexts" / str(seed), g.PREREG)
                evaluate(args, context, public, menus)
                del context
        cases = {str(seed): sha256_file(args.output / f"seed_{seed}" / "complete.json") for seed in SEEDS}
        g.seq._write_json_once(args.output / "complete.json", {
            "cases": cases, "cohort_seal_sha256": sha256_file(args.output / "cohort_seal.json"),
            "paid_llm_calls": 0, "test_truth_access": 0,
        })
        print("FOLLOWUP_ALL_REFITS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
