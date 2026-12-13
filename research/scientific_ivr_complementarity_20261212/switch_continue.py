"""Admit the sealed Scientific L429→Current-U L493 branch, then append up to five real fits."""

import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from research.lmabo_adaptive_acquisition_20261209 import numerical_short_window as short
from . import switch_guard as guard
from .switch_guard import BUDGETS, START, END, match, require

history, original = short.history, short.original
cuda, seq, v3, v4 = short.cuda, short.seq, short.v3, short.v4
read, once, sha = short.read, short.once, history.sha
integrity = original.phase_integrity


def audit_transition(root, source, row, context, labeled, pool):
    """Verify the original frozen selection, reveal and index order before admitting the next L."""
    directory = root / f"round_{row['round']:02d}"
    selection = read(directory / "selection_receipt.json")
    contract = read(directory / "acquisition_artifacts/contract.json")
    guard.check_step(row, selection, contract)
    v3.verify_files(directory, selection["files"])
    v3.verify_files(directory, contract["files"])
    identity = {key: row[key] for key in ("seed", "method", "round", "active_labels",
                                         "labeled_ids_hash", "pool_ids_hash", "test_truth_access_count")}
    return integrity.verify_transition(
        directory, source, identity, directory / "fit_receipt.json", labeled, pool,
        context.data.sample_id.astype(str).to_numpy(), context.roles["validation"],
    )[:2]


def verify_training(context, directory, row, labeled, truth):
    match(row["fit"], outer_seed=context.seed, method="current_ivr", member=0, round=row["round"],
          train_rows=len(labeled), validation_rows=416, test_labels_used_for_fit_or_checkpoint_selection=0)
    original.admission._verify_fit(directory, context, original.stable_hash(context.context_contract),
                                   labeled, truth, row)


def admit_short(args, packages):
    seed, short_root = args.seed, args.short_root
    path = short_root / f"seed_{seed}_complete.json"
    finish = read(path)
    guard.check_prefix(seed, sha(path), finish)
    meta = finish["contract"]
    require(meta == read(short_root / f"seed_{seed}_contract.json"), "unsealed short window")
    contract = read(args.source / "contract.json")
    short.admitted_device(args.source, packages, contract["gpu_uuid"], None)
    match(meta, task_d_contract_sha256=sha(args.source / "contract.json"), packages=packages,
          source_gpu_uuid=contract["gpu_uuid"], runner_sha256=sha(Path(short.__file__)),
          archive_admission_sha256=sha(args.admission),
          gradient_configuration=cuda.CONFIG["acquisition"]["gradient"],
          ivr_source_sha256={name: sha(v4.STUDY / name) for name in v4.SOURCE_FILES})
    stage = read(args.stage_a / "queue_contract.json")
    v3.verify_frozen_config(stage)
    context = seq.SequentialSeedContext(seed, original.admission.formal_partition(seed),
                                        args.output / "contexts" / str(seed), original.PREREG)
    start, _, _, bindings = history.read_origin(args, context, stage)
    match(meta, source_fit_receipts=bindings, checkpoint=start["fit"]["checkpoint_sha256"])
    archive = read(args.admission)
    entry, = [s for s in archive["states"] if s["origin"] == "S" and s["seed"] == seed]
    match(entry, archive_status="VERIFIED", a1_prefix_status="VERIFIED")
    match(entry["task_d_fit_nodes"]["429"], fit_receipt_sha256=start["source_receipt_sha256"])
    root = short_root / "rounds" / f"N-{seed}"
    source = read(root / "source.json")
    match(source, source_origin=start["origin"], source_receipt_sha256=start["source_receipt_sha256"],
          checkpoint_sha256=meta["checkpoint"], context_hash=original.stable_hash(context.context_contract),
          training=context.training_config(0), target_scales=context.preprocessing["target_scales"],
          method="current_ivr", round=3, seed=seed, test_truth_access_count=0)
    labeled, pool = start["labeled"], start["pool"]
    nodes = []
    store = context.new_method_store()
    for index, node in enumerate(finish["curve"], 3):
        directory = root / f"round_{index:02d}"
        fit_path = directory / "fit_receipt.json"
        row = read(fit_path)
        match(node, checkpoint_sha256=sha(directory / "model/best.pt"), fit_receipt_sha256=sha(fit_path),
              development=row["validation"])
        match(row, seed=seed, method="current_ivr", round=index, active_labels=BUDGETS[index],
              labeled_ids_hash=original.stable_hash(context.ids(labeled)),
              pool_ids_hash=original.stable_hash(context.ids(pool)), reused_stage_a=index == 3,
              test_truth_access_count=0)
        match(row["fit"], checkpoint_sha256=node["checkpoint_sha256"],
              initialization_hash=start["fit"]["initialization_hash"],
              initialization_seed=start["fit"]["initialization_seed"])
        v3.verify_files(directory, row["files"])
        for name, expected in (("labeled_indices", labeled), ("unlabeled_indices", pool),
                               ("validation_indices", context.roles["validation"])):
            require(np.array_equal(integrity.checked_array(directory, row, name), expected),
                    f"ordered support mismatch: {name}")
        if index == 3:
            require(row["fit"] == start["fit"] and row["source_fit_receipt_sha256"] == bindings[-1],
                    "different Scientific fork")
        else:
            # Reconstitute only the history already certified by all preceding acquisition receipts.
            revealed = context.ids(labeled[333:])
            store.freeze_acquisitions(revealed)
            truth = np.vstack((context.l0_truth, store.reveal(revealed, "after_acquisition_fit")))
            verify_training(context, directory, row, labeled, truth)
        status = dict(budget=BUDGETS[index], checkpoint_sha256=node["checkpoint_sha256"],
                      fit_receipt_sha256=sha(fit_path), labeled_ids_hash=row["labeled_ids_hash"],
                      pool_ids_hash=row["pool_ids_hash"], fit_wall_seconds=row["fit_wall_seconds"])
        if index < START:
            next_l, next_u = audit_transition(root, source, row, context, labeled, pool)
            batch = read(directory / "selection_receipt.json")
            match(batch["acquisition_contract"], audit=node["acquisition"])
            bank = np.load(directory / "acquisition_artifacts/gradient_bank.npy", allow_pickle=False)
            replay = v4.select_gradient_ivr(bank, labeled, pool)
            require(context.ids(replay["selected_canonical_indices"]) == batch["outgoing_ids"],
                    "offline Current-U replay changed the ordered B32")
            for key in ("initial_risk", "final_risk"):
                require(np.isclose(replay["audit"][key], node["acquisition"][key], rtol=1e-10, atol=1e-10),
                        "offline Current-U replay changed the scores")
            status.update(selection_sha256=sha(directory / "selection_receipt.json"),
                          reveal_sha256=sha(directory / "reveal_receipt.json"),
                          selection_wall_seconds=batch["elapsed_seconds"],
                          acquisition=node["acquisition"], b32_replay="PASS")
            labeled, pool = next_l, next_u
        nodes.append(status)
    original.admission._bound_state("S3→N2", directory / "model/best.pt", row["fit"]["checkpoint_state_hash"])
    once(args.output / "audit" / f"seed_{seed}.json", {
        "seed": seed, "status": "PASS", "short_complete_sha256": sha(path), "nodes": nodes,
        "task_d_L429_sha256": bindings[-1], "physical_gpu_uuid": meta["physical_gpu_uuid"],
        "bridge_sha256": meta["bridge_sha256"], "training": source["training"],
        "target_scales": source["target_scales"], "test_truth_access_count": 0, "api_requests": 0,
    })
    return context, dict(labeled=labeled, pool=pool, fit=row["fit"], checkpoint=directory / "model/best.pt",
                         origin="scientific_L429_then_current_ivr_L493", source_receipt_sha256=sha(fit_path)), row


def run(args, context, admitted, archived, packages, gpu):
    root = args.output / "continuation" / "rounds" / f"N-{args.seed}"
    target = BUDGETS.index(args.target)
    contract = args.output / "contracts" / f"seed_{args.seed}.json"
    once(contract, {
        "seed": args.seed, "start_round": START, "terminal_round": END, "method": "current_ivr",
        "budgets": BUDGETS[START:], "main_fit_cap": END-START, "gradient_configuration": cuda.CONFIG["acquisition"]["gradient"],
        "prefix_admission_sha256": sha(args.output / "audit" / f"seed_{args.seed}.json"),
        "source_receipt_sha256": admitted["source_receipt_sha256"], "packages": packages,
        "program": {path.name: sha(path) for path in (Path(__file__), Path(guard.__file__),
                    Path(cuda.__file__), cuda.STUDY / "gradients.py", Path(history.__file__))},
        "test_truth_access_count": 0, "api_requests": 0,
    })
    branch = v4.PairedTrajectory("current_ivr", context, root, args.anchor_root, admitted, START, {})
    start_fit = branch.fit_current()
    require(start_fit["fit"] == archived["fit"] and all(
        np.isclose(value, start_fit["validation"][name], atol=2e-7, rtol=0)
        for name, value in archived["validation"].items()), "L493 prediction did not survive the device bridge")
    source = read(root / "source.json")
    bridge = None if gpu == read(args.source / "contract.json")["gpu_uuid"] else sha(args.parity)
    for index in range(START+1, target+1):
        previous = branch.directory
        prev_fit = branch.fit_current()
        destination = root / f"round_{index:02d}"
        fit_path = destination / "fit_receipt.json"
        intent = args.output / "intents" / f"seed_{args.seed}_L{BUDGETS[index]}.json"
        if not fit_path.is_file():
            require(time.time()+480 < args.deadline, "insufficient time for a full B32")
            require(cuda.fit_recovery_status(destination / "model") != "partial",
                    "incomplete fit: no automatic retraining beyond the fixed budget")
            once(intent, dict(contract_sha256=sha(contract), physical_gpu_uuid=gpu, bridge_sha256=bridge,
                              source_fit_receipt_sha256=sha(previous / "fit_receipt.json")))
        else:
            require((previous / "reveal_receipt.json").exists(), "sealed fit has no preceding reveal")
        meta = read(intent)
        match(meta, contract_sha256=sha(contract), source_fit_receipt_sha256=sha(previous / "fit_receipt.json"))
        # This is the original V3 step sequence with an explicit gate before revealing B32.
        selection = branch.select(prev_fit)
        guard.check_step(prev_fit, selection, read(previous / "acquisition_artifacts/contract.json"))
        branch.reveal_next(selection)
        new_l, new_u = audit_transition(root, source, prev_fit, context, *(
            integrity.checked_array(previous, prev_fit, name) for name in ("labeled_indices", "unlabeled_indices")))
        require(np.array_equal(new_l, branch.labeled) and np.array_equal(new_u, branch.pool), "transition changed")
        fit = branch.fit_current()
        verify_training(context, destination, fit, branch.labeled, branch.truth)
        match(fit, reused_stage_a=False, round=index, active_labels=BUDGETS[index], test_truth_access_count=0)
        summary = {
            "seed": args.seed, "budget": BUDGETS[index], **meta, "fit_receipt_sha256": sha(fit_path),
            "checkpoint_sha256": fit["fit"]["checkpoint_sha256"], "development": fit["validation"],
            "labeled_ids_hash": fit["labeled_ids_hash"], "pool_ids_hash": fit["pool_ids_hash"],
            "fit_wall_seconds": fit["fit_wall_seconds"], "diagnostic_wall_seconds": fit["diagnostic_wall_seconds"],
            "selection_wall_seconds": selection["elapsed_seconds"], "acquisition": selection["acquisition_contract"]["audit"],
            "selection_sha256": sha(previous / "selection_receipt.json"),
            "reveal_sha256": sha(previous / "reveal_receipt.json"),
            "test_truth_access_count": 0, "api_requests": 0,
        }
        once(args.output / "receipts" / f"seed_{args.seed}_L{BUDGETS[index]}.json", summary)
        print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "short-root", "admission", "stage-a", "anchor-root", "output", "lease-root", "parity"):
        parser.add_argument(f"--{name}", required=name not in ("lease-root", "parity"),
                            type=lambda value: Path(value).resolve())
    parser.add_argument("--seed", choices=tuple(guard.SHORT_SHA256), type=int, required=True)
    parser.add_argument("--target", type=int, choices=BUDGETS[START+1:], default=525)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--deadline", type=int)
    parser.add_argument("--audit-only", action="store_true", help="replay the certified short window on CPU")
    parser.add_argument("--check-only", action="store_true", help="check qualification, leases and prefix")
    args = parser.parse_args()
    if (args.anchor_root / "trajectories").is_dir():
        args.anchor_root /= "trajectories"
    guard.isolated(args.output, args.source, args.short_root.parent, args.stage_a, args.anchor_root)
    original.check_inputs()
    legacy = cuda.legacy_adapter()
    _, packages = legacy.frozen_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.audit_only:
        if None in (args.gpu, args.deadline, args.lease_root, args.parity):
            parser.error("GPU execution requires --gpu, --lease-root, --parity and --deadline")
        gpu = cuda.bind_cuda_before_runtime(args.gpu)
        short.admitted_device(args.source, packages, gpu, args.parity)
        locks = list(args.lease_root.glob("physical-gpu-*.lock"))
        require(args.lease_root.name == gpu and len(locks) == 1 and locks[0].is_file(), "physical lock mismatch")
    with (args.output / f".seed_{args.seed}.lock").open("a") as lock, threadpool_limits(2):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        context, admitted, archived = admit_short(args, packages)
        print(json.dumps(dict(seed=args.seed, prefix="PASS", checkpoint=archived["fit"]["checkpoint_sha256"],
                              device="cpu" if args.audit_only else gpu)), flush=True)
        if args.audit_only or args.check_only:
            return
        with short.physical_lease(locks[0], gpu):
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, gpu)
            with legacy.cuda_adapter(device):
                run(args, context, admitted, archived, packages, gpu)


if __name__ == "__main__":
    main()
