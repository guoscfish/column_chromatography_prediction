"""CPU-only check of sealed one-step D fits. Missing receipts are reported, never filled."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from research.lmabo_adaptive_acquisition_20261209 import numerical_short_window as short
from . import revision_replay as replay
from .revision_replay import GPFS, SEEDS, STUDY, check, hist, orig, read, sha


def verify(gpfs, seed, budget, packages):
    p = replay.paths(gpfs, seed, budget)
    d_path = p.audit / "decision.json"
    decision = read(d_path)
    replay.validate_decision(decision)
    result_path = p.output / "result.json"
    base = dict(seed=seed, budget=budget, decision_sha256=sha(d_path))
    if not result_path.exists():
        return dict(**base, status="NO_RESULT", intent=(p.output / "intent.json").is_file())
    result = read(result_path)
    contract_path = p.output / "contract.json"
    contract = read(contract_path)
    check(all(result[k] == contract[k] == v for k,v in base.items())
          and contract["maximum_new_fits"] == 1 and contract["packages"] == packages
          and contract["source_sha256"] == decision["source"]["start_fit_sha256"]
          and all(result[k] == contract[k] == 0 for k in
                  ("api_requests", "test_truth_access_count", "new_gradient_banks")),
          "D contract-binding mismatch")
    state, start, _, _ = replay.qualify(p)
    part = orig.admission.formal_partition(seed)
    ids = part.sample_id.astype(str).to_numpy()
    val = part.loc[part.role.eq("validation"), "canonical_index"].to_numpy(int)
    if decision["no_swap"]:
        origin = p.scientific
        method = hist.METHOD
        check(result["new_fits"] == 0, "no-swap double charging")
    else:
        check(result["new_fits"] == 1 and result["contract_sha256"] == sha(contract_path),
              "unexpected main fit count or contract")
        gpu = result["physical_gpu_uuid"]
        parity = gpfs / STUDY / "parity" / gpu / "hardware_parity.json"
        reference = short.admitted_device(p.task, packages, gpu, parity)
        if gpu != reference["gpu_uuid"]:
            check(result["bridge_sha256"] == sha(parity), "alternate GPU parity changed")
        method = "purellm_replay"
        origin = p.output / "trajectory" / f"round_{p.index:02d}"
        intent = read(p.output / "intent.json")
        anchor = read(origin.parent / "source.json")
        check(all(result[k] == v for k,v in intent.items())
              and intent["selection_sha256"] == sha(origin / "selection_receipt.json")
              and intent["reveal_sha256"] == sha(origin / "reveal_receipt.json")
              and anchor["source_receipt_sha256"] == sha(p.scientific / "fit_receipt.json")
              and anchor["options"] == {"outgoing_ids":decision["batch_ids"],"source_sha256":sha(d_path)}
              and all(anchor[k] == read(p.scientific.parent / "source.json")[k]
                      for k in ("target_scales","training","context_hash")), "D intent or anchor changed")
    anchored, selection, labeled, pool = replay.source_node(
        origin, seed, p.index, method, ids, val, state.labeled, state.pool)
    check(anchored["fit"] == start["fit"] and decision["batch_ids"] == selection["outgoing_ids"]
          and decision["batch_ids"] == ids[state.pool[decision["batch"]]].tolist(), "D ordered batch mismatch")
    node = origin.parent / f"round_{p.index+1:02d}"
    after = replay.source_node(node,seed,p.index+1,method,ids,val,labeled,pool,transition=False)
    hist.v3.verify_files(node, after["files"])
    model = after["fit"]
    check(result["fit_receipt_sha256"] == sha(node / "fit_receipt.json")
          and result["target"] == budget+32 and result["metrics"] == after["validation"]
          and result["checkpoint_sha256"] == model["checkpoint_sha256"]
          and not after["reused_stage_a"] and model["train_rows"] == budget+32
          and model["validation_rows"] == len(val) == 416 and model["test_labels_used_for_fit_or_checkpoint_selection"] == 0
          and all(start["fit"][k] == model[k] for k in ("initialization_seed","initialization_hash")),
          "D training or evaluation mismatch")
    if result["new_fits"]:
        check(result["training_seconds"] == after["training_timing"]["training_validation_checkpoint_seconds"]
              and result["fit_wall_seconds"] == after["fit_wall_seconds"], "D cost mismatch")
    check(len(np.unique(np.r_[labeled,pool,val])) == 3746, "overlap with validation or repeated row")
    return dict(**base, status="PASS", result_sha256=sha(result_path),
                fit_sha256=sha(node / "fit_receipt.json"), new_fits=result["new_fits"],
                batch_sha256=orig.stable_hash(decision["batch_ids"]), checkpoint_sha256=model["checkpoint_sha256"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpfs", type=Path, default=GPFS)
    args = parser.parse_args()
    _, packages = hist.cuda.legacy_adapter().frozen_inputs()
    with threadpool_limits(2):
        rows = [verify(args.gpfs,seed,budget,packages) for budget in (429,525) for seed in SEEDS]
    print(json.dumps(dict(rows=rows, verified=sum(r["status"]=="PASS" for r in rows),
                          new_fits=sum(r.get("new_fits",0) for r in rows), planned=10),
                     allow_nan=False,sort_keys=True))


if __name__ == "__main__":
    main()
