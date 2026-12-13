"""Verify prior trajectories against their actual transitions and predictions on EIAS."""
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np

from research.llm_numerical_revision_stagewise_20261206 import mechanism as base
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.resources import SOURCE_DATA

HERE = Path(__file__).resolve().parent
GPFS = Path(os.environ["GPFS"])
SEEDS = (157, 887, 2357, 6101, 12203)
ARMS = ("N", "S", "S1N", "S3N", "S6N")
METRIC = "combined_normalized_rmse"
MANIFEST_SHA = "698bb131f653e097f1a7da74646c2ebe5a6a4f601b150d090b706a48f151ed8f"
PROTOCOL_SHA = "6afe7f044506e2abbf909059b11d2236bea2804dadfe6d6371add0922780033d"
check, digest = base.require, base.digest


def validate_manifest():
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    digest(HERE / "CONTRACT.md", PROTOCOL_SHA)
    raw = sys.stdin.buffer.read()
    check(hashlib.sha256(raw).hexdigest() == MANIFEST_SHA, "unexpected curve archive")
    manifest = list(csv.DictReader(io.StringIO(raw.decode())))
    index = {(int(r["seed"]),r["strategy"],int(r["round"])):r for r in manifest}
    check(len(manifest) == len(index) == 275 and set(index) == {
        (s,a,t) for s in SEEDS for a in ARMS for t in range(11)}, "incomplete or duplicate nodes")
    return index


def bind_node(path, split, seed, t, cache):
    if path not in cache:
        loaded = base.load_round(path, split, seed, 333+32*t)
        fit, _, _, dev, _ = loaded
        check(len(dev) == 416 and fit["round"] == t, "wrong development length or round")
        digest(path / "model/best.pt", fit["fit"]["checkpoint_sha256"])
        check(fit["files"]["model/best.pt"] == fit["fit"]["checkpoint_sha256"]
              and (not t or (fit["fit"]["train_rows"] == 333+32*t and fit["fit"]["validation_rows"] == 416
                             and not fit["fit"]["test_labels_used_for_fit_or_checkpoint_selection"])),
              f"invalid checkpoint {path}")
        cache[path] = loaded
    return cache[path]


def bind_series(seed, rows):
    split, anchor = base.split_and_anchor(seed)
    check(np.array_equal(split.canonical_index, np.arange(len(split))),
          "unexpected source indexing")
    cache, states = {}, {}
    for arm in ARMS:
        previous = None
        for t in range(11):
            rec = rows[seed,arm,t]
            path = GPFS / rec["source"]
            current = bind_node(path, split, seed, t, cache)
            fit, labeled, pool, dev, predictions = current
            check(int(rec["budget"]) == len(labeled) == 333+32*t and len(pool)==2997-32*t
                  and rec["fit_receipt_sha256"] == sha256_file(path / "fit_receipt.json")
                  and rec["checkpoint_sha256"] == fit["fit"]["checkpoint_sha256"]
                  and rec["dev_sha256"] == fit["files"]["validation_indices.npy"]
                  and rec["labeled_ids_hash"] == fit["labeled_ids_hash"]
                  and rec["pool_ids_hash"] == fit["pool_ids_hash"]
                  and rec["init_sha256"] == fit["fit"]["initialization_hash"] == anchor["initialization_state_sha256"],
                  f"archived node mismatch {seed} {arm} {t}")
            if not t:
                check(rec["checkpoint_sha256"] == anchor["initial_L333_checkpoint_sha256"]
                      and rec["labeled_ids_hash"] == anchor["initial_ordered_L_sha256"]
                      and rec["pool_ids_hash"] == anchor["initial_ordered_U_sha256"]
                      and fit["fit"]["input"]["endpoint_scales"] == anchor["endpoint_scale_ml"],
                      "different L333 state")
            else:
                # At a fork the acquisition seal belongs to the child branch's
                # own origin, which can have a different fit-receipt hash.
                source = path.parent / f"round_{t-1:02d}"
                before = bind_node(source, split, seed, t-1, cache)
                check(previous[0]["fit"]["checkpoint_sha256"] == before[0]["fit"]["checkpoint_sha256"]
                      and all(np.array_equal(a,b) for a,b in zip(previous[1:4],before[1:4]))
                      and np.allclose(previous[4],before[4],atol=2e-7,rtol=0),
                      f"detached parent at {source}")
                digest(source / "selection_receipt.json", rec["selection_sha256"])
                digest(source / "reveal_receipt.json", rec["reveal_sha256"])
                selected, chosen = base.sealed_selection(source, split, before, current)
                check(rec["b32_sha256"] == stable_hash(selected["outgoing_ids"])
                      and np.array_equal(labeled[-32:], chosen), "B32 order mismatch")
            previous = states[arm,t] = current
    return split, anchor, states, len(cache)


def development(seed, split, anchor, states, rows, out):
    # All five trajectories are frozen and qualified before this one validation-only read.
    dev = states["N",0][3]
    check(np.array_equal(dev, split.loc[split.role.eq("validation"), "canonical_index"]) and len(dev)==416,
          "unexpected validation support")
    ids = split.iloc[dev].sample_id.tolist()
    check(ids_hash(ids) == anchor["development_ids_membership_sha256"], "wrong development IDs")
    store = RestrictedLabelStore(SOURCE_DATA, split)
    truth = store.reveal(ids, "initial_fit")
    check(len(store.audit) == 1 and store.audit[0]["roles"] == "validation"
          and store.audit[0]["requested_rows"] == 416, "truth access outside allowed support")
    scales = anchor["endpoint_scale_ml"]
    scale = np.array([scales["V1"],scales["V2"]], dtype=float)
    errors, labeled = {}, {}
    for (arm,t), state in states.items():
        r = rows[seed,arm,t]
        fit, l, _, validation, pred = state
        check(np.array_equal(validation,dev) and pred.shape==(416,6), "prediction order mismatch")
        actual = point_metrics(truth,pred,scales)
        check(actual["all_outputs_finite"] and fit["validation"]["all_outputs_finite"]
              and r["all_outputs_finite"] == "True", "invalid checkpoint predictions")
        differences = []
        for k, val in actual.items():
            if k != "all_outputs_finite":
                differences.extend([abs(val - float(r[k])),abs(val - fit["validation"][k])])
        check(max(differences) <= 2e-7, f"development mismatch {seed} {arm} {t}: {max(differences)}")
        e = np.mean(np.square((truth.astype(float) - pred[:,[1,4]].astype(float))/scale),axis=1)
        check(abs(np.sqrt(e.mean())-actual[METRIC]) < 3e-7, "float64 row error mismatch")
        errors[arm,t] = e
        labeled[arm,t] = l
        out["nodes"].append(dict(seed=seed,arm=arm,budget=333+32*t,fit_sha256=r["fit_receipt_sha256"],
            checkpoint_sha256=r["checkpoint_sha256"],dev_sha256=r["dev_sha256"],
            prediction_sha256=fit["files"]["validation_predictions.npy"],reported=r[METRIC],
            recalculated=actual[METRIC],row_float64=np.sqrt(e.mean()),max_metric_error=max(differences),
            transition="initial" if t==0 else "PASS"))
    return errors, labeled, dev


def main():
    rows = validate_manifest()
    out = defaultdict(list)
    controls = []
    for seed in SEEDS:
        started = perf_counter()
        split, anchor, states, n = bind_series(seed, rows)
        errors, labeled, dev = development(seed, split, anchor, states, rows, out)
        if "--preflight" not in sys.argv:
            from strata import stratify
            stratify(seed, split.canonical_smiles.to_numpy(), errors, labeled, dev, states["N",0][2], out)
        controls.append(dict(seed=seed,split_sha256=anchor["split_file_sha256"],qualified_nodes=55,
                             source_directories_including_forks=n,role="validation",requested_rows=416))
        print(seed, "PASS", n, "directories incl. forks; 55 node scores; elapsed seconds",
              round(perf_counter()-started,3),flush=True)
    if "--preflight" in sys.argv:
        return
    target = HERE / "aggregate"
    target.mkdir(exist_ok=True)
    for name, records in out.items():
        with (target / f"{name}.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,list(records[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    receipt = dict(sha256_manifest=MANIFEST_SHA, sha256_protocol=PROTOCOL_SHA,
                   code={p.name:sha256_file(p) for p in (Path(__file__),HERE/"strata.py",HERE/"run.sh")},
                   files={k:sha256_file(target/f"{k}.csv") for k in sorted(out)}, controls=controls,
                   records=275, unique_sources=len({r["source"] for r in rows.values()}), new_fits=0,
                   new_gradient_banks=0, api_requests=0, gpu_seconds=0, test_truth_access_count=0)
    (target / "verification.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
