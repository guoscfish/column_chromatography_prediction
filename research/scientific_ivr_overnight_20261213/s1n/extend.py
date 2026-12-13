"""S1N extension from original Task D L365, using the audited S3N transition loop."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from research.lmabo_adaptive_acquisition_20261209 import numerical_short_window as short
from . import guard
from .guard import BUDGETS, START, END, match, require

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


def admit(args,packages):
    from research.scientific_ivr_complementarity_20261212 import revision_replay as audit
    seed=args.seed
    archive=Path(__file__).with_name("origins.json")
    expected=read(archive)[str(seed)]
    meta=read(args.source/"contract.json")
    short.admitted_device(args.source,packages,meta["gpu_uuid"],None)
    v3.verify_frozen_config(read(args.stage_a/"queue_contract.json"))
    part=original.admission.formal_partition(seed)
    context=seq.SequentialSeedContext(seed,part,args.output/"contexts"/str(seed),original.PREREG)
    root=args.source/"phase_D"/"rounds"/f"B-{seed}"
    anchor=read(root/"source.json")
    match(anchor,training=context.training_config(0),target_scales=context.preprocessing["target_scales"],
          context_hash=original.stable_hash(context.context_contract))
    ids=part.sample_id.astype(str).to_numpy()
    labeled,pool,val=(part.loc[part.role.eq(k),"canonical_index"].to_numpy(int) for k in ("l0","u0","validation"))
    require((len(labeled),len(pool),len(val))==(333,2997,416),"support drift")
    initial=root/"round_00"
    current=root/"round_01"
    prior,sel,labeled,pool=audit.source_node(initial,seed,0,history.METHOD,ids,val,labeled,pool)
    proposal=read(initial/"proposal_receipt.json")
    require(proposal["valid"] and proposal["canonical_ids"]==sel["outgoing_ids"]==context.ids(labeled[333:]),"invalid first S")
    match(expected[1],selection_sha256=sha(initial/"selection_receipt.json"),reveal_sha256=sha(initial/"reveal_receipt.json"))
    row=audit.source_node(current,seed,1,history.METHOD,ids,val,labeled,pool,transition=False)
    for n,(node,fit) in enumerate(((initial,prior),(current,row))):
        match(expected[n],budget=BUDGETS[n],seed=seed,fit_receipt_sha256=sha(node/"fit_receipt.json"),
              labeled_ids_hash=fit["labeled_ids_hash"],pool_ids_hash=fit["pool_ids_hash"],
              checkpoint_sha256=fit["fit"]["checkpoint_sha256"],init_sha256=fit["fit"]["initialization_hash"])
        v3.verify_files(node,fit["files"])
    store=context.new_method_store()
    store.freeze_acquisitions(sel["outgoing_ids"])
    truth=np.vstack((context.l0_truth,store.reveal(sel["outgoing_ids"],"after_acquisition_fit")))
    original.admission._verify_fit(current,context,original.stable_hash(context.context_contract),labeled,truth,row)
    original.admission._bound_state("S1", current/"model/best.pt",row["fit"]["checkpoint_state_hash"])
    once(args.output/"audit"/f"seed_{seed}.json",dict(seed=seed,status="PASS",prefix=expected,
         training=anchor["training"],target_scales=anchor["target_scales"],test_truth_access_count=0,api_requests=0,
         contract_sha256=sha(Path(__file__).with_name("CONTRACT.md")),origins_sha256=sha(archive),
         ivr_source_sha256={name:sha(v4.STUDY/name) for name in v4.SOURCE_FILES},task_d_sha256=sha(args.source/"contract.json")))
    return context,dict(labeled=labeled,pool=pool,fit=row["fit"],checkpoint=current/"model/best.pt",
           origin="scientific_L365",source_receipt_sha256=sha(current/"fit_receipt.json")),row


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
        for name, value in archived["validation"].items()), "L365 prediction did not survive the device bridge")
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
    for name in ("source", "stage-a", "anchor-root", "output", "lease-root", "parity"):
        parser.add_argument(f"--{name}", required=name not in ("lease-root", "parity"),
                            type=lambda value: Path(value).resolve())
    parser.add_argument("--seed", choices=tuple(guard.SEEDS), type=int, required=True)
    parser.add_argument("--target", type=int, choices=BUDGETS[START+1:], default=397)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--deadline", type=int)
    parser.add_argument("--audit-only", action="store_true", help="replay the first Scientific transition on CPU")
    parser.add_argument("--check-only", action="store_true", help="check qualification, leases and prefix")
    args = parser.parse_args()
    if (args.anchor_root / "trajectories").is_dir():
        args.anchor_root /= "trajectories"
    guard.isolated(args.output, args.source, args.stage_a, args.anchor_root)
    original.check_inputs()
    legacy = cuda.legacy_adapter()
    _, packages = legacy.frozen_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.audit_only:
        if None in (args.gpu, args.deadline, args.lease_root, args.parity):
            parser.error("GPU execution requires --gpu, --lease-root, --parity and --deadline")
        if args.seed!=157:
            require((args.output/"receipts/seed_157_L397.json").is_file(),"first run 157")
        gpu = cuda.bind_cuda_before_runtime(args.gpu)
        require(args.lease_root==(args.anchor_root.parent/"physical_gpu_leases"/gpu).resolve(),"wrong lock")
        short.admitted_device(args.source, packages, gpu, args.parity)
        locks = list(args.lease_root.glob("physical-gpu-*.lock"))
        require(args.lease_root.name == gpu and len(locks) == 1 and locks[0].is_file(), "physical lock mismatch")
    with (args.output / f".seed_{args.seed}.lock").open("a") as lock, threadpool_limits(2):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        context, admitted, archived = admit(args, packages)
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
