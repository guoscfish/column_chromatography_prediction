"""Replay, smoke-test, fit or verify the sealed Sol one-step revision."""
from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter, time
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from sol_replay import (BRIDGE, FORMAL, GPFS, GPU, ROOT, SEEDS, case, check, cuda, decide,
                        hist, once, orig, prior, qualified, read, runner, sha)


def prepare(p, decision):
    d, digest = decision
    context = hist.seq.SequentialSeedContext(
        p.seed, orig.admission.formal_partition(p.seed), p.output / "context", orig.PREREG)
    anchor = read(p.scientific.parent / "source.json")
    fit = read(p.scientific / "fit_receipt.json")
    check(anchor["training"] == context.training_config(0)
          and anchor["context_hash"] == orig.stable_hash(context.context_contract)
          and anchor["target_scales"] == context.preprocessing["target_scales"],
          "formal preprocessing or split mismatch")
    l, u = (orig.phase_integrity.checked_array(p.scientific, fit, name)
            for name in ("labeled_indices", "unlabeled_indices"))
    check(sha(p.scientific / "fit_receipt.json") == d["source"]["start_fit_sha256"]
          and d["batch_ids"] == context.ids(u[d["batch"]]) and (len(l), len(u)) == (333,2997),
          "sealed order detached from Sol checkpoint")
    admitted = dict(labeled=l, pool=u, checkpoint=p.scientific / "model/best.pt", fit=fit["fit"],
                    origin="Sol_L333_D", source_receipt_sha256=d["source"]["start_fit_sha256"])
    orig.admission._bound_state(admitted["origin"], admitted["checkpoint"], fit["fit"]["checkpoint_state_hash"])
    return d, digest, context, admitted, fit


def smoke_record(p, digest):
    return dict(seed=p.seed, status="PASS", decision_sha256=digest, inputs_sha256=sha(ROOT / "inputs.json"),
                code_sha256=sha(Path(__file__)), replay_sha256=sha(ROOT / "sol_replay.py"),
                bridge_sha256=sha(BRIDGE), new_fits=0, new_gradient_banks=0, api_requests=0)


def require_smoke():
    for seed in SEEDS:
        p = case(seed)
        check(read(ROOT / f"evidence/seed_{seed}_smoke.json") == smoke_record(p, sha(p.audit / "decision.json")),
              "all five CPU smoke checks must pass before a fit")


def verify(p, packages):
    state, start, _, _ = qualified(p)
    d = read(p.audit / "decision.json")
    prior.validate_decision(d)
    digest = sha(p.audit / "decision.json")
    path = p.output / "result.json"
    result = read(path)
    contract = read(p.output / "contract.json")
    check(result["decision_sha256"] == digest == contract["decision_sha256"]
          and contract["packages"] == packages and contract["maximum_new_fits"] == 1
          and contract["source_sha256"] == d["source"]["start_fit_sha256"]
          and result["budget"] == contract["budget"] == 333 and result["target"] == contract["target"] == 365
          and result["seed"] == contract["seed"] == p.seed
          and all(result[k] == contract[k] == 0 for k in ("new_gradient_banks","api_requests","test_truth_access_count")),
          "fit contract or quota mismatch")
    part = orig.admission.formal_partition(p.seed)
    ids = part.sample_id.astype(str).to_numpy()
    val = part.loc[part.role.eq("validation"), "canonical_index"].to_numpy(int)
    if d["no_swap"]:
        origin = p.scientific
        method = hist.METHOD
        check(result["new_fits"] == 0, "unexpected no-swap fit")
    else:
        method = "purellm_replay"
        origin = p.output / "trajectory/round_00"
        intent = read(p.output / "intent.json")
        anchor = read(origin.parent / "source.json")
        check(result["new_fits"] == 1 and result["physical_gpu_uuid"] == GPU
              and result["bridge_sha256"] == sha(BRIDGE)
              and result["contract_sha256"] == sha(p.output / "contract.json")
              and all(result[k] == v for k,v in intent.items())
              and intent["selection_sha256"] == sha(origin / "selection_receipt.json")
              and intent["reveal_sha256"] == sha(origin / "reveal_receipt.json")
              and anchor["source_receipt_sha256"] == sha(p.scientific / "fit_receipt.json")
              and anchor["options"] == {"outgoing_ids":d["batch_ids"],"source_sha256":digest}
              and all(anchor[k] == read(p.scientific.parent / "source.json")[k]
                      for k in ("target_scales","training","context_hash")), "intent or source mismatch")
    a, sel, labeled, pool = prior.source_node(origin, p.seed, 0, method, ids, val, state.labeled, state.pool)
    check(a["fit"] == start["fit"] and d["batch_ids"] == sel["outgoing_ids"]
          and d["batch_ids"] == ids[state.pool[d["batch"]]].tolist(), "ordered B32 mismatch")
    node = origin.parent / "round_01"
    end = prior.source_node(node, p.seed, 1, method, ids, val, labeled, pool, transition=False)
    hist.v3.verify_files(node, end["files"])
    model = end["fit"]
    check(result["fit_receipt_sha256"] == sha(node / "fit_receipt.json")
          and result["metrics"] == end["validation"] and result["checkpoint_sha256"] == model["checkpoint_sha256"]
          and not end["reused_stage_a"] and model["train_rows"] == 365 and model["validation_rows"] == len(val) == 416
          and model["test_labels_used_for_fit_or_checkpoint_selection"] == 0
          and len(np.unique(np.r_[labeled,pool,val])) == 3746
          and all(start["fit"][k] == model[k] for k in ("initialization_seed","initialization_hash")),
          "invalid training, evaluation or split")
    if result["new_fits"]:
        check(result["training_seconds"] == end["training_timing"]["training_validation_checkpoint_seconds"]
              and result["fit_wall_seconds"] == end["fit_wall_seconds"]
              and result["diagnostic_wall_seconds"] == end["diagnostic_wall_seconds"], "cost mismatch")
    once(ROOT / f"evidence/seed_{p.seed}_result.json", result)
    record = dict(seed=p.seed, status="PASS", result_sha256=sha(path), decision_sha256=digest,
                  ordered_batch_sha256=orig.stable_hash(d["batch_ids"]), fit_receipt_sha256=sha(node / "fit_receipt.json"),
                  code_sha256=sha(Path(__file__)), checkpoint_sha256=model["checkpoint_sha256"])
    once(ROOT / f"evidence/seed_{p.seed}_verify.json", record)
    print(json.dumps(record, sort_keys=True), flush=True)


def fit(p, prepared, legacy, packages):
    require_smoke()
    check(os.environ["CUDA_VISIBLE_DEVICES"] == GPU, "wrong physical device")
    if p.seed != 157:
        verify(case(157), packages)
    if (p.output / "result.json").is_file():
        return
    node = p.output / "trajectory/round_01"
    if (p.output / "intent.json").exists() and not (node / "fit_receipt.json").is_file():
        check(cuda.fit_recovery_status(node / "model") == "complete", "unsealed fit intent requires audit")
    args = SimpleNamespace(deadline=int(os.environ.get("DEADLINE", int(time())+3600)))
    locks = list((FORMAL / "physical_gpu_leases" / GPU).glob("physical-gpu-*.lock"))
    check(len(locks) == 1 and locks[0].is_file(), "missing or ambiguous GPU lease")
    with runner.short.physical_lease(locks[0], GPU):
        device = legacy.configure_device()
        cuda.verified_cuda_uuid(device, GPU)
        with legacy.cuda_adapter(device):
            runner.run_one(args, p, GPU, packages, FORMAL, sha(BRIDGE), prepared)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["replay", "smoke", "fit", "verify"])
    parser.add_argument("seed", choices=["all", *map(str,SEEDS)])
    args = parser.parse_args()
    seeds = SEEDS if args.seed == "all" else (int(args.seed),)
    if args.mode == "fit":
        check(cuda.bind_cuda_before_runtime(1) == GPU, "physical UUID mismatch")
    else:
        check(os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU-only stage")
    orig.check_inputs()
    hist.v3.verify_frozen_config(read(Path(os.environ["STAGE"]) / "queue_contract.json"))
    legacy = cuda.legacy_adapter()
    _, packages = legacy.frozen_inputs()
    for seed in seeds:
        p = case(seed)
        now = perf_counter()
        p.output.mkdir(parents=True, exist_ok=True)
        with (p.output / ".worker.lock").open("a") as f, threadpool_limits(2):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            runner.short.admitted_device(p.task, packages, GPU, BRIDGE)
            if args.mode == "replay":
                decide(p, seal=True)
            elif args.mode == "verify":
                require_smoke()
                decide(p)
                verify(p, packages)
            else:
                prepared = prepare(p, decide(p))
                if args.mode == "smoke":
                    once(ROOT / f"evidence/seed_{seed}_smoke.json", smoke_record(p, prepared[1]))
                else:
                    fit(p, prepared, legacy, packages)
                    verify(p, packages)
        print(seed, args.mode, "PASS elapsed_seconds", round(perf_counter() - now, 3), flush=True)


if __name__ == "__main__":
    main()
