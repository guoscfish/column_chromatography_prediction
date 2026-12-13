"""Execute one already-sealed D intervention at S L429 or S L525 only."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from research.lmabo_adaptive_acquisition_20261209 import numerical_short_window as short
from . import revision_replay as replay
from .revision_replay import GPFS, SEEDS, STUDY, check, hist, once, orig, read, sha


def admit(args, p):
    certificate = args.gpfs / STUDY / "revision_audit" / "L333_pass.json"
    check(read(certificate) == replay.certification(args.gpfs), "historical D not certified")
    decision = p.audit / "decision.json"
    check(decision.is_file(), "decision must be sealed offline")
    decision_sha = sha(decision)
    check(replay.replay(p) == decision_sha, "offline decision has changed")
    d = read(decision)
    replay.validate_decision(d)
    context = hist.seq.SequentialSeedContext(
        p.seed, orig.admission.formal_partition(p.seed), p.output / "context", orig.PREREG)
    root = p.scientific
    anchor = read(root.parent / "source.json")
    check(anchor["training"] == context.training_config(0)
          and anchor["context_hash"] == orig.stable_hash(context.context_contract)
          and anchor["target_scales"] == context.preprocessing["target_scales"],
          "inconsistent training, normalization or split")
    fit = read(root / "fit_receipt.json")
    labeled, pool = (orig.phase_integrity.checked_array(root, fit, name)
                     for name in ("labeled_indices", "unlabeled_indices"))
    check(sha(root / "fit_receipt.json") == d["source"]["start_fit_sha256"]
          and d["batch_ids"] == context.ids(pool[d["batch"]]), "decision detached from archived state")
    admitted = dict(labeled=labeled, pool=pool, checkpoint=root / "model/best.pt",
                    fit=fit["fit"], origin=f"scientific_L{p.budget}",
                    source_receipt_sha256=d["source"]["start_fit_sha256"])
    orig.admission._bound_state(admitted["origin"], admitted["checkpoint"], fit["fit"]["checkpoint_state_hash"])
    return d, decision_sha, context, admitted, fit


def run_one(args, p, gpu, packages, formal, bridge, prepared):
    d, decision_sha, context, admitted, baseline = prepared
    contract = p.output / "contract.json"
    once(contract, dict(
        seed=p.seed, budget=p.budget, target=p.budget+32, decision_sha256=decision_sha,
        source_sha256=admitted["source_receipt_sha256"], maximum_new_fits=1, packages=packages,
        test_truth_access_count=0, api_requests=0, new_gradient_banks=0,
        code={f.name:sha(f) for f in (Path(__file__), Path(replay.__file__), Path(hist.__file__),
                                    Path(replay.revision.__file__), Path(hist.v4.__file__))}))
    n = p.index
    if d["no_swap"]:
        check(d["batch_ids"] == read(p.scientific / "selection_receipt.json")["outgoing_ids"],
              "no-swap reuse requires the same ordered batch")
        destination = p.scientific.parent / f"round_{n+1:02d}"
        fit = read(destination / "fit_receipt.json")
        hist.v3.verify_files(destination, fit["files"])
        new_fits = 0
        device = {"physical_gpu_uuid": None, "bridge_sha256": None}
    else:
        state = hist.v4.PairedTrajectory(
            "purellm_replay", context, p.output / "trajectory", formal / "trajectories", admitted, n,
            {"outgoing_ids": d["batch_ids"], "source_sha256": decision_sha})
        prior_node = state.directory
        anchor = state.fit_current()
        check(anchor["fit"] == baseline["fit"] and all(
            np.isclose(anchor["validation"][key], value, rtol=0, atol=2e-7)
            for key, value in baseline["validation"].items()), "anchor prediction drift")
        selection = state.select(anchor)
        check(selection["outgoing_ids"] == d["batch_ids"]
              and selection["acquisition_contract"]["audit"]["archived_B32_source_sha256"] == decision_sha,
              "selection and sealed revision differ")
        state.reveal_next(selection)
        destination = state.directory
        intent = p.output / "intent.json"
        if not (destination / "fit_receipt.json").exists():
            check(time.time() + 150 < args.deadline, "insufficient time")
            check(hist.cuda.fit_recovery_status(destination / "model") != "partial",
                  "partial fit: automatic extra training disabled")
            once(intent, dict(physical_gpu_uuid=gpu, bridge_sha256=bridge,
                              contract_sha256=sha(contract), selection_sha256=sha(prior_node / "selection_receipt.json"),
                              reveal_sha256=sha(prior_node / "reveal_receipt.json")))
        device = read(intent)
        check(device["contract_sha256"] == sha(contract)
              and device["selection_sha256"] == sha(prior_node / "selection_receipt.json")
              and device["reveal_sha256"] == sha(prior_node / "reveal_receipt.json"), "fit intent mismatch")
        fit = state.fit_current()
        state.verify_fit(fit)
        check(not fit["reused_stage_a"] and fit["active_labels"] == p.budget+32
              and fit["test_truth_access_count"] == 0 and fit["fit"]["validation_rows"] == 416
              and fit["fit"]["test_labels_used_for_fit_or_checkpoint_selection"] == 0,
              "invalid intervention fit")
        orig.admission._verify_fit(destination, context, orig.stable_hash(context.context_contract),
                                   state.labeled, state.truth, fit)
        new_fits = 1
    result = dict(
        seed=p.seed, budget=p.budget, target=p.budget+32, metrics=fit["validation"],
        training_seconds=fit["training_timing"]["training_validation_checkpoint_seconds"] if new_fits else 0,
        fit_wall_seconds=fit["fit_wall_seconds"] if new_fits else 0,
        diagnostic_wall_seconds=fit["diagnostic_wall_seconds"] if new_fits else 0,
        new_fits=new_fits, decision_sha256=decision_sha,
        fit_receipt_sha256=sha(destination / "fit_receipt.json"), checkpoint_sha256=fit["fit"]["checkpoint_sha256"],
        test_truth_access_count=0, api_requests=0, new_gradient_banks=0, **device)
    once(p.output / "result.json", result)
    print("SEALED", result, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "smoke"])
    parser.add_argument("--gpfs", type=Path, default=GPFS)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--budget", type=int, choices=[429, 525], required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--lease-root", type=Path)
    parser.add_argument("--parity", type=Path)
    parser.add_argument("--deadline", type=int)
    args = parser.parse_args()
    p = replay.paths(args.gpfs, args.seed, args.budget)
    formal = args.gpfs / "formal_cuda/row4g_b32_20261124"
    if args.mode == "fit":
        if None in (args.gpu, args.lease_root, args.deadline):
            parser.error("fit requires --gpu --lease-root --deadline and alternate GPU parity where applicable")
        gpu = hist.cuda.bind_cuda_before_runtime(args.gpu)
        locks = list(args.lease_root.glob("physical-gpu-*.lock"))
        check(args.lease_root.resolve() == (formal / "physical_gpu_leases" / gpu).resolve()
              and len(locks) == 1 and locks[0].is_file(), "GPU lock mismatch")
        if args.seed != 157:
            pilot = replay.paths(args.gpfs, 157, args.budget)
            check(read(pilot.output / "result.json")["decision_sha256"] == sha(pilot.audit / "decision.json"),
                  "seed 157 must be sealed first at this stage")
    orig.check_inputs()
    stage = args.gpfs / "numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
    hist.v3.verify_frozen_config(read(stage / "queue_contract.json"))
    legacy = hist.cuda.legacy_adapter()
    _, packages = legacy.frozen_inputs()
    p.output.mkdir(parents=True, exist_ok=True)
    with (p.output / ".worker.lock").open("a") as lock, threadpool_limits(2):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepared = admit(args, p)
        if args.mode == "smoke":
            print("CPU PASS", p.seed, p.budget, prepared[1], flush=True)
            return
        reference = short.admitted_device(p.task, packages, gpu, args.parity)
        bridge = None if gpu == reference["gpu_uuid"] else sha(args.parity)
        with short.physical_lease(locks[0], gpu):
            device = legacy.configure_device()
            hist.cuda.verified_cuda_uuid(device, gpu)
            with legacy.cuda_adapter(device):
                run_one(args, p, gpu, packages, formal, bridge, prepared)


if __name__ == "__main__":
    main()
