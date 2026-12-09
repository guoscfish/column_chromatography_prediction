"""Offline Adam mechanism diagnostic using only previously revealed batches."""
from __future__ import annotations

import argparse
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, spearmanr

from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training import predictor
from studies.active_learning.numerical_al_v2_20261127.states import PREREG, check_inputs, load_model


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "research/purellm_protocol_value_audit_20261205/l333_frozen_inputs.tar.gz"
EVIDENCE = ROOT / "research/model_misspecification_scientific_al_20261207/results"
V4 = ROOT / "studies/active_learning/numerical_al_v4_method_improvement_20261202/receipts/completed_v4"
ARMS = ("current_ivr", "core_set", "facility_fixed", "purellm_replay")
STEPS = (1, 5, 20)
Q50 = (1, 4)


def run_steps(context, source, state_hash, train, truth, validation, freeze_bn):
    """Follow the Row objective/permutation with a fresh Adam for exactly 20 steps."""
    config = context.training_config()
    model = load_model(source, state_hash)
    predictor.seed_everything(config["seed"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    atom = runner.set_revealed_labels(context.atom, train, truth)
    values = {}
    if len(train) > config["batch_size"]:
        raise RuntimeError("This mechanism diagnostic interprets one epoch as one optimizer step")
    started = time.process_time()
    for step in range(1, max(STEPS) + 1):
        model.train()
        if freeze_bn:
            for layer in model.modules():
                if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        order = np.random.default_rng(config["seed"] * 10000 + step).permutation(train)
        for a, b in zip(*predictor.loader_pair(atom, context.angle, order, config["batch_size"])):
            pred = model(a, b)
            loss = predictor.target_loss(a.y[:, 0], pred[:, :3]) + predictor.target_loss(a.y[:, 1], pred[:, 3:])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite Adam loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if step in STEPS:
            pred, indices = runner.predict_outputs(model, context.atom, context.angle, validation)
            if not np.array_equal(indices, validation) or not np.isfinite(pred).all():
                raise RuntimeError("Invalid mechanism prediction")
            values[step] = pred[:, Q50]
    return values, time.process_time() - started


def score(base, observed, estimated, truth, scales):
    actual = (observed - base) / scales
    update = (estimated - base) / scales
    actual_rms, est_rms = np.sqrt(np.mean(actual**2)), np.sqrt(np.mean(update**2))
    data = {
        "update_error": float(np.sqrt(np.mean((actual - update)**2))),
        "zero_error": float(actual_rms),
        "update_rms_ratio": float(est_rms / actual_rms),
        "estimated_gain": float(np.sqrt(np.mean(((base - truth) / scales)**2))
                                - np.sqrt(np.mean(((estimated - truth) / scales)**2))),
        "cold_gain": float(np.sqrt(np.mean(((base - truth) / scales)**2))
                           - np.sqrt(np.mean(((observed - truth) / scales)**2))),
    }
    for col, endpoint in enumerate(("V1", "V2")):
        a, b = actual[:, col], update[:, col]
        norms = np.linalg.norm(a) * np.linalg.norm(b)
        data[f"{endpoint}_cosine"] = float(a @ b / norms) if norms else None
        data[f"{endpoint}_sign_agreement"] = float(np.mean(np.sign(a) == np.sign(b)))
    return data


def run_seed(seed, output, batch_rows, development, summary):
    started = time.perf_counter()
    context = seq.SequentialSeedContext(seed, seq._partition(seed), output / "context", PREREG)
    outer = V4 / "phase_A/rounds" / f"common-current_ivr-{seed}"
    source_receipt = seq._json(outer / "round_00/fit_receipt.json")
    fit = source_receipt["fit"]
    source = output / "source_best.pt"
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        rel = f"rounds/fixed_chemical32-{seed}/round_00/model/best.pt"
        with archive.extractfile(rel) as item:
            source.write_bytes(item.read())
    if sha256_file(source) != fit["checkpoint_sha256"]:
        raise RuntimeError("L333 checkpoint does not match the V4 archived training receipt")
    validation, train = (context.roles[role] for role in ("validation", "l0"))
    scales = np.array([context.preprocessing["target_scales"][key] for key in ("V1", "V2")])
    checkpoint = torch.load(source, weights_only=False, map_location="cpu")
    if checkpoint["training_config"] != context.training_config() or checkpoint["preprocessing"] != context.preprocessing:
        raise RuntimeError("Archived source differs from frozen split or preprocessing")
    truth_l = context.l0_truth
    v_ids = context.ids(validation)
    mapping = dict(zip(context.ids(context.roles["u0"]), context.roles["u0"]))
    cpu_seconds = 0.0
    predictions, cases = [], []
    controls = {}
    for freeze in (False, True):
        controls[freeze], cpu = run_steps(context, source, fit["checkpoint_state_hash"], train, truth_l, validation, freeze)
        cpu_seconds += cpu
    for tag in ARMS:
        pick = batch_rows.loc[batch_rows.arm.eq(tag)]
        dev = development.loc[development.arm.eq(tag)].set_index("sample_id").loc[v_ids]
        record = summary.loc[summary.arm.eq(tag)].iloc[0]
        phase = "D" if tag == "purellm_replay" else "A"
        roots = V4 / f"phase_{phase}/rounds/common-{tag}-{seed}"
        selection_path = roots / "round_00/selection_receipt.json"
        reveal_path = roots / "round_00/reveal_receipt.json"
        selection, reveal = (seq._json(p) for p in (selection_path, reveal_path))
        ids = pick.sample_id.tolist()
        if (len(ids) != 32 or len(set(ids)) != 32 or selection["outgoing_ids"] != ids
                or reveal["selection_receipt_sha256"] != sha256_file(selection_path)
                or reveal["test_truth_access_count"] or not reveal["label_access"]["acquisitions_frozen"]
                or reveal["selected_ids_ordered_hash"] != stable_hash(ids)
                or record.batch_ordered_hash != stable_hash(ids)
                or record.checkpoint_sha256 != fit["checkpoint_sha256"]
                or record.outcome_checkpoint_sha256 != seq._json(roots / "round_01/fit_receipt.json")["fit"]["checkpoint_sha256"]):
            raise RuntimeError(f"Historical reveal or outcomes do not bind seed {seed}/{tag}")
        batch = np.asarray([mapping[item] for item in ids])
        y = pick[["V1_truth_ml", "V2_truth_ml"]].to_numpy(dtype=np.float32)
        for control in ("baseline", "linear", "full", "truth"):
            dev[control] = list(dev[[f"V1_{control}_ml", f"V2_{control}_ml"]].to_numpy())
        base, static, cold, truth = (np.stack(dev[k]) for k in ("baseline", "linear", "full", "truth"))
        if not np.allclose(truth, context.validation_truth, rtol=0, atol=2e-5):
            raise RuntimeError("Archived evaluation support differs")
        metrics = []
        methods = [("zero", "na", 0, base), ("linear", "na", 0, static)]
        for freeze in (False, True):
            mode = "frozen_statistics" if freeze else "normal"
            estimates, cpu = run_steps(context, source, fit["checkpoint_state_hash"], np.r_[train, batch],
                                       np.vstack((truth_l, y)), validation, freeze)
            cpu_seconds += cpu
            for step in STEPS:
                methods.extend((("adam", mode, step, estimates[step]),
                                ("same_L", mode, step, controls[freeze][step]),
                                ("adam_minus_same_L", mode, step, base + estimates[step] - controls[freeze][step])))
        for method, bn, step, pred in methods:
            metrics.append({"seed": seed, "budget": 333, "arm": tag, "method": method, "bn": bn, "steps": step,
                            **score(base, cold, pred, truth, scales)})
            predictions.extend({"seed": seed, "arm": tag, "method": method, "bn": bn, "steps": step,
                               "sample_id": item, "V1_q50_ml": float(estimate[0]), "V2_q50_ml": float(estimate[1])}
                               for item, estimate in zip(v_ids, pred))
        cases.extend(metrics)
        print(f"finished offline Adam seed={seed} arm={tag}", flush=True)
    results = pd.DataFrame(cases)
    rank = []
    for keys, values in results.groupby(["method", "bn", "steps"]):
        oracle, proxy = values["cold_gain"].to_numpy(), values["estimated_gain"].to_numpy()
        index = int(np.argmax(proxy))
        varying = np.ptp(proxy) > 0
        rank.append({"seed": seed, "method": keys[0], "bn": keys[1], "steps": keys[2],
                     "spearman": float(spearmanr(oracle, proxy).statistic) if varying else None,
                     "kendall": float(kendalltau(oracle, proxy).statistic) if varying else None,
                     "regret_nrmse": float(max(oracle) - oracle[index]) if varying else None})
    results.to_csv(output / "cases.csv", index=False)
    pd.DataFrame(rank).to_csv(output / "ranks.csv", index=False)
    pd.DataFrame(predictions).to_csv(output / "predictions.csv.gz", index=False,
                                    compression={"method": "gzip", "mtime": 0})
    seq._write_json_once(output / "compute.json", {
        "seed": seed, "budget": 333, "wall_seconds": time.perf_counter() - started,
        "optimization_cpu_seconds": cpu_seconds, "finite_adam_runs": 2 * (1 + len(ARMS)),
        "optimizer_steps": 2 * (1 + len(ARMS)) * max(STEPS), "new_full_fits": 0,
        "new_candidate_labels_revealed": 0, "test_labels_read": 0,
        "checkpoint_sha256": fit["checkpoint_sha256"],
        "artifact_sha256": {name: sha256_file(output / name)
                            for name in ("cases.csv", "ranks.csv", "predictions.csv.gz")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    check_inputs()
    names = ("linearization_batch_residuals.csv", "linearization_dev_updates.csv.gz", "linearization_summary.csv")
    tables = [pd.read_csv(EVIDENCE / n) for n in names]
    args.output.mkdir(parents=True, exist_ok=True)
    seq._write_json_once(args.output / "inputs.json", {
        "diagnostic_scope": "offline archival labels only", "source_archive_sha256": sha256_file(ARCHIVE),
        **{n: sha256_file(EVIDENCE / n) for n in names},
    })
    for seed in args.seeds:
        out = args.output / f"seed_{seed}"
        if (out / "compute.json").is_file():
            continue
        out.mkdir(exist_ok=True)
        run_seed(seed, out, *(t.loc[t.seed.eq(seed) & t.budget.eq(333) & t.study.eq("Numerical V4")] for t in tables))


if __name__ == "__main__":
    main()
