"""Read-only CPU check. Development-only outcomes are accessed after verifying all decisions."""
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.resources import SOURCE_DATA
from .train import GPU, BRIDGE, ROOT, MANIFEST, OUTPUT, inputs, orig, hist, SEEDS, archive
from .replay import read, sha, stable_hash, require

ARMS = ("S", "N", "Sprime", "Nprime")


def metrics_checked(row, truth, prediction, scale):
    metrics = point_metrics(truth, prediction, scale)
    require(metrics["all_outputs_finite"] and all(np.isclose(value, row["validation"][key],
            rtol=0, atol=2e-7) for key, value in metrics.items()), "validation metric mismatch")
    return metrics


def verify_seed(seed, bindings):
    p = archive.paths(archive.GPFS, seed, 333)
    split = orig.admission.formal_partition(seed)
    ids = split.sample_id.astype(str).to_numpy()
    smiles = split.canonical_smiles.to_numpy()
    labeled, pool, valid = [split.loc[split.role.eq(k), "canonical_index"].to_numpy(int)
                            for k in ("l0", "u0", "validation")]
    baseline = read(p.scientific / "fit_receipt.json")
    source = read(p.scientific.parent / "source.json")
    scale = source["target_scales"]
    initial = orig.phase_integrity.checked_array(p.scientific, baseline, "validation_predictions")
    metrics, preds, picked, rows, archives = {}, {"initial": initial}, {}, {}, {}
    for arm in ARMS:
        new = arm.endswith("prime")
        decision, digest = bindings[seed, arm[0]]
        if new:
            directory = OUTPUT / f"seed_{seed}" / arm[0]
            origin = directory / "trajectory/round_00"
            method = "purellm_replay"
            receipt = read(directory / "result.json")
            intent = read(directory / "intent.json")
            require(all(receipt.get(k)==v for k,v in intent.items()) and intent["decision_sha256"]==digest
                    and intent["contract_sha256"]==sha(OUTPUT / "contract.json")
                    and intent["selection_sha256"]==sha(origin / "selection_receipt.json")
                    and intent["reveal_sha256"]==sha(origin / "reveal_receipt.json")
                    and receipt["seed"]==seed and receipt["arm"]==arm[0] and receipt["physical_gpu_uuid"]==GPU
                    and receipt["api_requests"]==receipt["new_gradient_banks"]==receipt["test_truth_access_count"]==0,
                    "changed result receipt")
            expected = decision["batch_ids"]
            bound = read(origin.parent / "source.json")
            require(bound["source_receipt_sha256"] == sha(p.scientific / "fit_receipt.json")
                    and all(bound[k] == source[k] for k in ("context_hash", "target_scales", "training"))
                    and bound["options"] == dict(outgoing_ids=expected,source_sha256=digest), "changed anchor")
        else:
            origin = p.scientific if arm == "S" else p.numeric
            method = hist.METHOD if arm == "S" else "current_ivr"
            expected = ids[pool[decision["original_batches"][arm]]].tolist()
        anchor, selection, new_l, new_u = archive.source_node(origin, seed, 0, method, ids, valid, labeled, pool)
        require(anchor["fit"] == baseline["fit"] and selection["outgoing_ids"] == expected, "wrong branch")
        picked[arm] = new_l[333:]
        dest = origin.parent / "round_01"
        row = archive.source_node(dest, seed, 1, method, ids, valid, new_l, new_u, transition=False)
        hist.v3.verify_files(dest, row["files"])
        fit = row["fit"]
        progress = read(dest / "model/training_progress.json")
        require(all(fit[k] == baseline["fit"][k] for k in ("initialization_hash", "initialization_seed"))
                and not row["reused_stage_a"] and fit["train_rows"] == 365 and fit["validation_rows"] == 416
                and fit["member"] == fit["test_labels_used_for_fit_or_checkpoint_selection"] == 0
                and progress["training_seed"] == source["training"]["seed"], "fit identity drift")
        if new:
            require(receipt["metrics"] == row["validation"] and receipt["fit_sha256"] == sha(dest/"fit_receipt.json")
                    and receipt["checkpoint"] == fit["checkpoint_sha256"]
                    and receipt["fit_seconds"] == row["fit_wall_seconds"]
                    and receipt["training_seconds"] == row["training_timing"]["training_validation_checkpoint_seconds"],
                    "result detached from fit")
            archives[arm] = receipt
        rows[arm] = row
        preds[arm] = orig.phase_integrity.checked_array(dest, row, "validation_predictions")
    for arm in "SN":
        require(np.array_equal(smiles[picked[arm]], smiles[picked[arm+"prime"]])
                and not np.intersect1d(picked[arm+"prime"], np.r_[picked["S"], picked["N"]]).size,
                "molecular slots or row exclusion changed")
    store = RestrictedLabelStore(SOURCE_DATA, split)
    truth = store.reveal(ids[valid].tolist(), "initial_fit")
    require(len(store.audit)==1 and store.audit[0]["roles"]=="validation", "invalid evaluation support")
    errors = {}
    for arm, prediction in preds.items():
        metrics[arm] = metrics_checked(baseline if arm=="initial" else rows[arm], truth, prediction, scale)
        residual = (truth.astype(float) - prediction[:, [1, 4]].astype(float))
        errors[arm] = np.square(residual / np.asarray([scale[k] for k in ("V1","V2")])).mean(axis=1)
    is_s = np.isin(smiles[valid], smiles[picked["S"]])
    is_n = np.isin(smiles[valid], smiles[picked["N"]])
    tail = np.zeros(len(valid), dtype=bool)
    tail[np.argsort(-errors["initial"], kind="stable")[:42]] = True
    masks = {"all":np.ones_like(tail), "tail":tail, "S_only":is_s&~is_n, "N_only":is_n&~is_s,
             "both":is_s&is_n, "neither":~is_s&~is_n, "tail_S_only":tail&is_s&~is_n,
             "tail_N_only":tail&is_n&~is_s, "other_than_tail_S_only":~(tail&is_s&~is_n)}
    groups = []
    for group,mask in masks.items():
        record = dict(seed=seed, group=group, n=int(mask.sum()),
                      **{arm:float(values[mask].sum()) for arm, values in errors.items()})
        for before, after in (("N","S"),("Nprime","Sprime"),("S","Sprime"),("N","Nprime")):
            delta = (errors[before]-errors[after])[mask]
            record[f"{before}_minus_{after}"] = float(delta.sum())
            record[f"better_{after}_vs_{before}"] = int((delta>0).sum())
        groups.append(record)
        if seed==6101 and group=="tail_S_only":
            require(record["n"]==11 and np.allclose([record[k] for k in ("initial","N","S")],
                    [158.902637726879,179.9080021661836,39.905240730668616],atol=1e-9,rtol=0),
                    "historical 11-row definition changed")
    return dict(seed=seed, metrics=metrics, receipts=archives, development=groups)


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU-only verification")
    bindings, packages = inputs()
    meta = read(OUTPUT / "contract.json")
    require(meta["gpu"]==GPU and meta["bridge"]==sha(BRIDGE) and meta["packages"]==packages
            and meta["manifest_sha256"]==sha(MANIFEST) and meta["maximum_fits"]==10
            and meta["programs"]["train.py"]==sha(Path(__file__).with_name("train.py")), "changed contract")
    require(read(OUTPUT/"pilot.json")=={arm:sha(OUTPUT/"seed_157"/arm/"result.json") for arm in "SN"},
            "pilot changed")
    require(len(list(OUTPUT.glob("seed_*/*/trajectory/round_01/model/fit_audit.json")))==10, "fit count changed")
    with threadpool_limits(2):
        result = [verify_seed(seed, bindings) for seed in SEEDS]
    print(json.dumps(dict(status="PASS", source=meta, results=result),allow_nan=False,sort_keys=True))


if __name__ == "__main__":
    main()
