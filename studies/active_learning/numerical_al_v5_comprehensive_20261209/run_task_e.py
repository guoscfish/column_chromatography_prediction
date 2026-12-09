"""Run Task E's archive-bound common-state menus under the shared EIT lease."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from src.qgeognn_al.active_learning_v2 import coverage, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from ..numerical_al_v2_20261127 import run_cuda as cuda
from ..numerical_al_v2_20261127.audit_purellm import validation_response
from ..numerical_al_v2_20261127.run_a100_ensemble_diagnostics import atomic_array
from ..numerical_al_v2_20261127.states import PREREG, load_model
from ..numerical_al_v2_20261127.summarize_local_response import features
from ..numerical_al_v3_long_horizon_20261129 import admission, phase_integrity, run_v3
from .ensemble import capture_committee
from .run_fixed_reference import admit_v3_gradient_origin, admitted_common
from .runtime import add_device_arguments, qualified_device
from .utility_menu import CONFIG, PROTOCOL, build_menu

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "FROZEN_CONFIG.json"
SEEDS = tuple(json.loads(FROZEN.read_text())["seeds"])
BUDGETS = tuple(json.loads(FROZEN.read_text())["utility"]["common_budgets"])
METHOD = "gradient_ivr32"
MIN_COMPUTE_SECONDS = 420


def read(path):
    return json.loads(path.read_text())


def check_deadline(args):
    if args.deadline_unix is not None and time.time() + MIN_COMPUTE_SECONDS >= args.deadline_unix:
        raise TimeoutError("Task E reached the pre-operation cutoff; rerun the same shard to resume")


def _early_source(args, context, hardware):
    source = admitted_common(args, context)
    target = args.stage_a / f"windows/{METHOD}-{context.seed}/round_00"
    receipt_file = target / "round_receipt.json"
    _, hashes, _ = admission._archive_rounds(METHOD, context.seed)
    if sha256_file(receipt_file) != hashes[0]:
        raise ValueError("Stage A common origin has a different archived round receipt")
    receipt = read(receipt_file)
    l, u = source["labeled"], source["pool"]
    admission._verify_selection(target, receipt, context, l, u, 0)
    reported = receipt["fit"]
    if any(reported[name] != source["fit"][name]
           for name in ("checkpoint_sha256", "checkpoint_state_hash", "initialization_hash")):
        raise ValueError("Current-U acquisition did not use the common L333 model")
    name = "acquisition_artifacts/gradient_bank.npy"
    path = target / name
    archive_ids = receipt["outgoing_ids"]
    if path.is_file():
        bank_sha = sha256_file(path)
        if bank_sha != receipt["files"][name]:
            raise RuntimeError("Stage A normalized gradient bank bytes changed")
        normalized = np.load(path, allow_pickle=False)
        origin = "verified_Stage_A_L333"
        exact_replay_ids = archive_ids
    else:
        model = load_model(source["checkpoint"], source["fit"]["checkpoint_state_hash"])
        g = cuda.CONFIG["acquisition"]["gradient"]
        raw, _, backend = cuda.current_gradient_bank(
            model, context, np.r_[l, u], (g["sketch_dimension"], context.seed + g["projection_seed_offset"]),
            source["fit"]["checkpoint_sha256"], cache_root=args.output / "common_gradient_cache",
        )
        normalized = raw / _scales(context)[None, :, None]
        bank_sha = stable_hash({"sha256_raw": sha256(raw.tobytes()).hexdigest(),
                                "device": hardware["gpu_uuid"], "backend": backend["engine"]})
        origin = "qualified_current_device_row_reextraction_L333"
        exact_replay_ids = None
    return source, normalized, exact_replay_ids, {
        "origin": origin, "selection_sha256": sha256_file(receipt_file), "bank_sha256": bank_sha,
        "historical_a0_order_sha256": stable_hash(archive_ids),
        "assert_exact_order_to_historical_a0": exact_replay_ids is not None,
    }


def _source(args, context, hardware, stage, completion, budget):
    if budget == 333:
        return _early_source(args, context, hardware)
    admitted, raw, bank_sha = admit_v3_gradient_origin(args, context, stage, completion, budget)
    path = admitted["checkpoint"].parent.parent / "selection_receipt.json"
    return admitted, raw / _scales(context)[None, :, None], read(path)["outgoing_ids"], {
        "origin": f"V3_GPU_archive_L{budget}", "selection_sha256": sha256_file(path), "bank_sha256": bank_sha,
    }


def _scales(context):
    return np.array([context.preprocessing["target_scales"][e] for e in ("V1", "V2")])


def _known_archive(context, labeled):
    initial = context.roles["l0"]
    if not np.array_equal(initial, labeled[:len(initial)]):
        raise ValueError("The source lacks the initial formal L333 ordered prefix")
    store = context.new_method_store()
    ids = context.ids(labeled[len(initial):])
    if not ids:
        return store, context.l0_truth, []
    store.freeze_acquisitions(ids)
    truth = store.reveal(ids, "after_acquisition_fit")
    return store, np.vstack((context.l0_truth, truth)), list(store.audit)


def _artifacts(source, binding, context, budget):
    return {
        **binding, "budget": budget, "seed": context.seed,
        "source_checkpoint_sha256": sha256_file(source["checkpoint"]),
        "source_checkpoint_state_hash": source["fit"]["checkpoint_state_hash"],
        "source_fit_receipt_sha256": source["source_receipt_sha256"],
        "ordered_labeled_sha256": stable_hash(context.ids(source["labeled"])),
        "ordered_pool_sha256": stable_hash(context.ids(source["pool"])),
        "fixed_training_sha256": stable_hash(context.training_config(0)),
        "target_scales": _scales(context).tolist(),
    }


def _bind_menu(path, identity, context, pool):
    record = read(path)
    if record["source"] != identity or record["current_U_truth_access_count"] or record["sealed_test_label_access_count"]:
        raise ValueError("Existing candidate seal has incompatible coordinates/rights")
    ids = context.ids(pool)
    sets = set()
    for _, entry in record["menu"].items():
        positions = run_v3.b32_positions(entry["ids"], ids)
        if (positions.tolist() != entry["positions"] or stable_hash(entry["ids"]) != entry["ordered_ids_sha256"]
            or entry["canonical_indices"] != pool[positions].tolist()
            or stable_hash(sorted(entry["ids"])) != entry["set_sha256"]
            or entry["set_sha256"] in sets):
            raise ValueError("Existing candidate seal differs or contains an equivalent batch")
        sets.add(entry["set_sha256"])
    if len(sets) != CONFIG["menu_size"]:
        raise ValueError("Existing menu does not have twelve distinct B32s")
    for name, digest in record["files"].items():
        if sha256_file(path.parent / name) != digest:
            raise ValueError("Frozen preselection artifact changed")
    return record


def prepare(args, context, public, hardware, stage, completion, budget):
    root = args.output / f"seed_{context.seed}" / f"L{budget}"
    root.mkdir(parents=True, exist_ok=True)
    seal = root / "menu.json"
    source, bank, archived, binding = _source(args, context, hardware, stage, completion, budget)
    identity = _artifacts(source, binding, context, budget)
    l, u = source["labeled"], source["pool"]
    if seal.is_file():
        _bind_menu(seal, identity, context, u)
        return seal, source, identity
    check_deadline(args)
    known_store, known, past_access = _known_archive(context, l)
    del known_store
    round_id = (budget - 333) // 32
    # Committee auxiliary fits receive only admitted current-L labels. No method sees the development labels.
    committee = capture_committee(
        context, round_index=round_id, labeled=l, pool=u, truth=known,
        main_checkpoint=source["checkpoint"], main_fit=source["fit"], member_count=CONFIG["committee_members"],
        cache_root=args.committee_cache, device_binding=hardware,
    )
    model = load_model(source["checkpoint"], source["fit"]["checkpoint_state_hash"])
    latent = coverage.extract_representations(model, context.atom, context.angle, np.r_[l, u])
    predictions = committee["pool_predictions"]
    menu, audit = build_menu(
        bank=bank, latent=latent, public=public, labeled=l, pool=u, observed_labeled_truth=known,
        predictions=predictions, scales=_scales(context), seed=context.seed, archived_a0_ids=archived,
    )
    audit["historical_a0_order_equal"] = (
        menu["current_ivr"]["ordered_ids_sha256"] == binding["historical_a0_order_sha256"]
        if "historical_a0_order_sha256" in binding else True
    )
    for name, arr in (("features_u_member_predictions.npy", predictions),
                      ("labeled_canonical_indices.npy", l), ("unlabeled_canonical_indices.npy", u)):
        atomic_array(root / name, arr)
    files = {name: sha256_file(root / name) for name in
             ("features_u_member_predictions.npy", "labeled_canonical_indices.npy", "unlabeled_canonical_indices.npy")}
    seq._write_json_once(seal, {
        "source": identity, "menu": menu, "design_audit": audit,
        "committee_members": committee["member_receipts"],
        "archive_support_access": past_access, "files": files,
        "current_U_truth_access_count": 0, "development_truth_used_for_acquisition": False,
        "sealed_test_label_access_count": 0,
    })
    _bind_menu(seal, identity, context, u)
    print(f"TASK_E_MENU_SEALED seed={context.seed} L{budget} arms={list(menu)}", flush=True)
    return seal, source, identity


def _point(context, predictions):
    scores = point_metrics(context.validation_truth, predictions, context.preprocessing["target_scales"])
    if not scores["all_outputs_finite"] or not np.isfinite(scores["combined_normalized_rmse"]):
        raise ValueError("Nonfinite formal development score")
    return scores


def evaluate(args, context, public, seal_info, cohort_file):
    menu_path, source, identity = seal_info
    root = menu_path.parent
    l, u = source["labeled"], source["pool"]
    menu = _bind_menu(menu_path, identity, context, u)
    cohort = read(cohort_file)
    key = f"{context.seed}:{len(l)}"
    if cohort["menus"][key] != sha256_file(menu_path):
        raise ValueError("Refits require the intact pre-reveal cohort seal")

    before_path = root / "source_validation_predictions.npy"
    model = load_model(source["checkpoint"], source["fit"]["checkpoint_state_hash"])
    validation = context.roles["validation"]
    initial = cuda.predict(model, context, validation)
    if not before_path.is_file():
        atomic_array(before_path, initial)
    elif not np.array_equal(np.load(before_path, allow_pickle=False), initial):
        raise ValueError("Source development state changed at resumed evaluation")
    before = _point(context, initial)
    completed = {}
    for arm, entry in menu["menu"].items():
        directory = root / arm
        directory.mkdir(exist_ok=True)
        result_path = directory / "result.json"
        if result_path.is_file():
            existing = read(result_path)
            if (existing["menu_sha256"] != sha256_file(menu_path) or
                existing["selected_ids_sha256"] != entry["ordered_ids_sha256"] or
                sha256_file(directory / "fit/best.pt") != existing["outcome_checkpoint_sha256"] or
                sha256_file(directory / "validation_predictions.npy") != existing["validation_predictions_sha256"]):
                raise ValueError("Frozen Task E refit changed")
            for name, digest in existing["files"].items():
                if sha256_file(directory / name) != digest:
                    raise ValueError("Preserved Task E fit artifact changed")
            completed[arm] = sha256_file(result_path)
            continue
        check_deadline(args)
        if cuda.fit_recovery_status(directory / "fit") == "partial":
            run_v3.seal_attempt(directory / "fit", directory / "attempts", "interrupted_Task_E_fit")
        selected_ids = entry["ids"]
        positions = np.asarray(entry["positions"], dtype=int)
        store, known, _ = _known_archive(context, l)
        store.freeze_acquisitions(selected_ids)
        new = store.reveal(selected_ids, "after_acquisition_fit")
        seq._write_json_once(directory / "reveal.json", {
            "cohort_sha256": sha256_file(cohort_file), "menu_sha256": sha256_file(menu_path),
            "selected_ids_sha256": entry["ordered_ids_sha256"], "access": store.audit[-1],
            "sealed_test_label_access_count": 0,
        })
        train = np.r_[l, u[positions]]
        fit = context.fit(method=f"v5_E_{arm}", round_index=(len(l) - 333) // 32 + 1, member=0,
                          labeled_indices=train, labeled_truth=np.vstack((known, new)),
                          runtime=directory / "fit", prediction_indices=validation)
        if (fit["initialization_hash"] != source["fit"]["initialization_hash"] or
            fit["train_ids_hash"] != ids_hash(context.ids(train)) or fit["test_labels_used_for_fit_or_checkpoint_selection"] or
            sha256_file(directory / "fit/best.pt") != fit["checkpoint_sha256"]):
            raise ValueError("Counterfactual fit departed from the admitted Row contract")
        model = load_model(directory / "fit/best.pt", fit["checkpoint_state_hash"])
        predicted = cuda.predict(model, context, validation)
        atomic_array(directory / "validation_predictions.npy", predicted)
        scores = _point(context, predicted)
        response = validation_response(public, validation, context.validation_truth, predicted[:, [1, 4]])
        for row in response:
            row["true_change_at_least_0p1ml"] = int(row["true_change_at_least_0p1ml"])
        audit_paths = ("reveal.json", "fit/best.pt", "fit/history.csv", "fit/predictions.csv.gz",
                       "fit/fit_audit.json", "fit/timing.json", "validation_predictions.npy")
        seq._write_json_once(result_path, {
            "arm": arm, "seed": context.seed, "source_budget": len(l),
            "menu_sha256": sha256_file(menu_path), "selected_ids_sha256": entry["ordered_ids_sha256"],
            "validation_predictions_sha256": sha256_file(directory / "validation_predictions.npy"),
            "outcome_checkpoint_sha256": fit["checkpoint_sha256"], "training_seconds": fit["training_seconds"],
            "best_epoch": fit["best_epoch"], "epochs_run": fit["epochs_run"], "member": 0,
            "formal_before": before, "formal_after": scores, "condition_response": response,
            "formal_nrmse_gain": before["combined_normalized_rmse"] - scores["combined_normalized_rmse"],
            "new_refits": 1, "sealed_test_label_access_count": 0,
            "files": {name: sha256_file(directory / name) for name in audit_paths},
        })
        completed[arm] = sha256_file(result_path)
        print(f"TASK_E_FIT_SEALED seed={context.seed} L{len(l)} arm={arm} nrmse={scores['combined_normalized_rmse']:.8f}",
              flush=True)
    seq._write_json_once(root / "complete.json", {"seed": context.seed, "source_budget": len(l),
        "arm_files": completed, "source_validation_predictions_sha256": sha256_file(before_path),
        "completed_refits": len(completed), "sealed_test_label_access_count": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_arguments(parser)
    for key in ("stage-a", "anchor-root", "output", "committee-cache"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("v3", "archive-authorization"):
        parser.add_argument(f"--{key}", type=Path, help="Required for L653 or L1005 shards")
    parser.add_argument("--deadline-unix", type=int,
                        help="Optional elapsed lease cutoff; omission leaves the shard active until completion")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not set(args.seeds) <= set(SEEDS) or not set(args.budgets) <= set(BUDGETS) or (
        len(args.seeds) != len(set(args.seeds)) or len(args.budgets) != len(set(args.budgets))
    ):
        parser.error("Use unique frozen Task E seeds and budgets")
    late = any(budget > 333 for budget in args.budgets)
    if late and (args.v3 is None or args.archive_authorization is None):
        parser.error("L653/L1005 require the completed V3 archive and its extension authorization")
    for destination in (args.output, args.committee_cache):
        for ref in (args.v3, args.stage_a, args.anchor_root, args.parity_source, args.lease_file.parent):
            if ref is not None and (
                destination.resolve().is_relative_to(ref.resolve()) or ref.resolve().is_relative_to(destination.resolve())
            ):
                parser.error("Task E writable outputs and caches must be independent of protected inputs")
    check_deadline(args)
    with qualified_device(args) as hardware:
        stage = read(args.stage_a / "queue_contract.json")
        run_v3.verify_frozen_config(stage)
        finish = None
        if late:
            _, finish = phase_integrity.phase_completion(args.v3, 1485, run_v3.METHODS)
            phase_integrity.verify_extension_completion(args.v3, finish, args.archive_authorization)
        args.output.mkdir(parents=True, exist_ok=True)
        public = features()
        plan = {
            "protocol_sha256": sha256_file(PROTOCOL), "frozen_comprehensive_sha256": sha256_file(FROZEN),
            "menu_code_sha256": sha256_file(HERE / "utility_menu.py"), "worker_code_sha256": sha256_file(Path(__file__)),
            "hardware": hardware, "seeds": list(args.seeds), "budgets": list(args.budgets),
            "stage_a_queue_sha256": sha256_file(args.stage_a / "queue_contract.json"),
            "v3_extension_authorization_sha256": sha256_file(args.archive_authorization) if late else None,
            "main_fits_cap": len(args.seeds) * len(args.budgets) * CONFIG["menu_size"],
            "auxiliary_fits_upper_bound": len(args.seeds) * len(args.budgets) * (CONFIG["committee_members"] - 1),
            "new_paid_llm_calls": 0, "sealed_test_label_access_count": 0,
        }
        seq._write_json_once(args.output / "run_contract.json", plan)
        contexts = {}
        for seed in args.seeds:
            context = seq.SequentialSeedContext(seed, admission.formal_partition(seed), args.output / "contexts" / str(seed), PREREG)
            if public.sample_id.tolist() != context.data.sample_id.tolist():
                raise ValueError("Public metadata order does not match the registered split")
            contexts[seed] = context
        staged = {(seed, b): prepare(args, contexts[seed], public, hardware, stage, finish, b)
                  for seed in args.seeds for b in args.budgets}
        cohort = args.output / "pre_reveal_cohort.json"
        seq._write_json_once(cohort, {"menus": {f"{s}:{b}": sha256_file(info[0])
                             for (s, b), info in staged.items()}, "contract_sha256": sha256_file(args.output / "run_contract.json")})
        if not args.prepare_only:
            for (seed, _), info in staged.items():
                evaluate(args, contexts[seed], public, info, cohort)
            complete = {f"{seed}:{budget}": info[0].parent / "complete.json"
                        for (seed, budget), info in staged.items()}
            fits = sum(read(path)["completed_refits"] for path in complete.values())
            if fits != plan["main_fits_cap"]:
                raise RuntimeError("Task E shard does not have the complete expected refit denominator")
            seq._write_json_once(args.output / "run_completion.json", {
                "run_contract_sha256": sha256_file(args.output / "run_contract.json"),
                "pre_reveal_cohort_sha256": sha256_file(cohort),
                "completed_menu_receipts": {key: sha256_file(path) for key, path in complete.items()},
                "main_fits": fits, "sealed_test_label_access_count": 0, "new_llm_calls": 0,
            })


if __name__ == "__main__":
    main()
