"""Residual-conditioned A-vs-C replay on real B32s using frozen inputs and archived retrains."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_state_proxy import (
    ROOT, SEEDS, SOURCE, SPLITS, STUDY, V4, batch_update, frozen_l333_bank, frozen_l333_data,
    ordered_hash, posterior, read_json,
)
from physical_dev_bank import context_indices, extract, raw_inputs
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import (
    FEATURE_COLUMNS, PHYSICAL_KEYS, strict_pairs,
)

NDEV = 416


def verified_dev(path, sha):
    receipt = read_json(path.with_suffix(".json"))
    if receipt["checkpoint_sha256"] != sha or sha256_file(path) != receipt["sha256"]:
        raise ValueError(f"CPU dev input failed checkpoint or byte binding: {path}")
    with np.load(path, allow_pickle=False) as raw:
        return {key: raw[key] for key in ("indices", "ids", "gradient", "q50", "scales")}


def v4_members():
    keys = ("selected_predictions.npy", "validation_indices.npy", "validation_predictions.npy",
            "acquisition_artifacts/selected_next_batch.csv", "acquisition_artifacts/contract.json")
    hashes = {fields[1]: fields[0] for line in (V4 / "results/round_outputs.SHA256SUMS").read_text().splitlines()
              if (fields := line.split(maxsplit=1))}
    result = {}
    with tarfile.open(V4 / "results/round_outputs.tar.gz") as archive:
        for member in archive:
            parts = member.name.split("/")
            if (len(parts) < 7 or parts[2] not in ("phase_A", "phase_D") or parts[5] not in ("round_00", "round_01")
                    or "/".join(parts[6:]) not in keys):
                continue
            content = archive.extractfile(member).read()
            if sha256(content).hexdigest() != hashes[member.name]:
                raise ValueError(member.name)
            result[(parts[4], parts[5], "/".join(parts[6:]))] = content
    return result


def split(seed, features):
    partition = pd.read_csv(SPLITS / f"row_seed_{seed}.csv", dtype={"sample_id": str})
    if not np.array_equal(partition.sample_id, features.sample_id):
        raise ValueError(f"Canonical split mismatch for {seed}")
    dev = partition.loc[partition.role.eq("validation"), "canonical_index"].to_numpy()
    return partition, dev


def rmse(value, axis=0):
    return np.sqrt(np.mean(np.square(value), axis=axis))


def nrmse(truth, pred, scale):
    return rmse((truth-pred)/scale, axis=None)


def contrasts(frame, indices, truth, old, linear, real, meta):
    dev = frame.iloc[indices].dropna(subset=list(PHYSICAL_KEYS))
    lookup = {int(index): pos for pos, index in enumerate(indices)}
    records = []
    for axis, left, right in strict_pairs(dev):
        left_pos = [lookup[i] for i in left]
        right_pos = [lookup[i] for i in right]
        observed, previous, first, last = (x[right_pos].mean(axis=0)-x[left_pos].mean(axis=0)
                                            for x in (truth, old, linear, real))
        for j in range(2):
            records.append({**meta, "axis": axis, "endpoint": f"V{j+1}",
                            "left_ids": "|".join(frame.iloc[left].sample_id),
                            "right_ids": "|".join(frame.iloc[right].sample_id),
                            "observed_contrast_ml": observed[j], "baseline_contrast_ml": previous[j],
                            "frozen_linear_contrast_ml": first[j], "full_retrain_contrast_ml": last[j],
                            "frozen_linear_contrast_delta_ml": first[j]-previous[j],
                            "full_retrain_contrast_delta_ml": last[j]-previous[j]})
    return records


def case_outputs(meta, frame, partition, l, u, cpu_dev, old, real, B_ids, B_prior, bank, *, expected_nrmse=None):
    idx_dev = partition.loc[partition.role.eq("validation"), "canonical_index"].to_numpy()
    if (not np.array_equal(idx_dev, cpu_dev["indices"][:NDEV])
            or not np.array_equal(cpu_dev["ids"][:NDEV], frame.iloc[idx_dev].sample_id)
            or len(B_ids) != len(set(B_ids)) or len(B_ids) != 32 or len(l)+len(u) != len(bank)):
        raise ValueError("Unaligned development or B32 support")
    lookup = {sample: pos for pos, sample in enumerate(frame.iloc[u].sample_id)}
    pick = np.array([lookup[sample] for sample in B_ids], dtype=int)
    store = RestrictedLabelStore(SOURCE, partition)
    dev_ids = frame.iloc[idx_dev].sample_id.tolist()
    truth = store.reveal(dev_ids, "initial_fit").astype(float)
    store.freeze_acquisitions(B_ids)
    batch_truth = store.reveal(B_ids, "after_acquisition_fit").astype(float)
    if store.audit[0]["roles"] != "validation" or store.audit[1]["roles"] != "u0":
        raise ValueError("Unauthorized role in linearization pilot")
    scale = cpu_dev["scales"]
    residual = (batch_truth - B_prior) / scale
    factor = posterior(bank, len(l))
    B_jac = bank[len(l) + pick]
    dev_jac = cpu_dev["gradient"][:NDEV]
    cur_risk, cur_gain, _ = batch_update(factor, B_jac, bank[len(l):])
    dev_risk, dev_gain, linear_normalized = batch_update(factor, B_jac, dev_jac, residual)
    _, _, batch_normalized = batch_update(factor, B_jac, B_jac, residual)
    linear = old + linear_normalized * scale
    actual_delta = real-old
    linear_delta = linear-old
    before_nrmse = nrmse(truth, old, scale)
    linear_nrmse = nrmse(truth, linear, scale)
    real_nrmse = nrmse(truth, real, scale)
    if expected_nrmse is not None and not np.allclose([before_nrmse, real_nrmse], expected_nrmse, atol=3e-7):
        raise ValueError(f"Saved predictions do not reproduce official metric for {meta}")
    t = {**meta, "batch_ordered_hash": ordered_hash(B_ids), "dev_ordered_hash": ordered_hash(dev_ids),
         "L_ordered_hash": ordered_hash(frame.iloc[l].sample_id), "U_ordered_hash": ordered_hash(frame.iloc[u].sample_id),
         "dev_rows": len(idx_dev), "batch_rows": len(B_ids),
         "dev_q50_archive_cpu_max_error_ml": float(np.max(np.abs(old-cpu_dev["q50"][:NDEV]))),
         "current_u_risk": cur_risk, "current_u_gain": cur_gain, "current_u_relative_gain": cur_gain/cur_risk,
         "dev_risk": dev_risk, "dev_gain": dev_gain, "dev_relative_gain": dev_gain/dev_risk,
         "baseline_nrmse": before_nrmse, "frozen_linear_nrmse": linear_nrmse, "full_retrain_nrmse": real_nrmse,
         "linear_learning_gain": before_nrmse-linear_nrmse, "full_learning_gain": before_nrmse-real_nrmse,
         "zero_update_baseline_disagreement_nrmse": rmse(actual_delta/scale, axis=None),
         "linear_full_disagreement_nrmse": rmse((actual_delta-linear_delta)/scale, axis=None)}
    for j in range(2):
        a, b = actual_delta[:, j], linear_delta[:, j]
        t.update({f"V{j+1}_full_update_rms_ml": rmse(a), f"V{j+1}_linear_update_rms_ml": rmse(b),
                  f"V{j+1}_update_error_ml": rmse(a-b), f"V{j+1}_direction_agreement": np.mean(np.sign(a)==np.sign(b)),
                  f"V{j+1}_pearson": np.corrcoef(a, b)[0, 1], f"V{j+1}_spearman": spearmanr(a,b).statistic})
    rows = [dict(zip(("sample_id", "V1_truth_ml", "V2_truth_ml", "V1_baseline_ml", "V2_baseline_ml",
                      "V1_linear_ml", "V2_linear_ml", "V1_full_ml", "V2_full_ml"), values)) | meta
            for values in zip(dev_ids, *truth.T, *old.T, *linear.T, *real.T, strict=True)]
    batch = [dict(zip(("sample_id", "V1_truth_ml", "V2_truth_ml", "V1_before_ml", "V2_before_ml",
                       "V1_frozen_linear_ml", "V2_frozen_linear_ml"), values)) | meta
             for values in zip(B_ids, *batch_truth.T, *B_prior.T, *(B_prior+batch_normalized*scale).T, strict=True)]
    return t, rows, batch, contrasts(frame, idx_dev, truth, old, linear, real, meta)


def early_cases(args, frame):
    v4 = pd.read_csv(V4 / "results/per_round.csv")
    v4 = v4[v4["phase"].isin(("A", "D")) & v4.budget.isin((333, 365))]
    actual = v4.set_index(["seed", "method", "budget"])
    inputs = v4_members()
    orders = frozen_l333_data()
    for seed in SEEDS:
        partition, idx_dev = split(seed, frame)
        bank, receipt = frozen_l333_bank(seed)
        l, u = orders[seed]
        anchor = receipt["checkpoint_sha256"]
        dev = verified_dev(args.dev_l333 / f"seed_{seed}.npz", anchor)
        if (ordered_hash(frame.iloc[l].sample_id) != receipt["ordered_labeled_ids_sha256"]
                or ordered_hash(frame.iloc[u].sample_id) != receipt["ordered_pool_ids_sha256"]):
            raise ValueError("Early L/U gradient bank order found inconsistent")
        for arm in ("current_ivr", "fixed_ivr", "core_set", "facility_fixed", "purellm_replay"):
            details = actual.loc[(seed, arm, 333)]
            final = actual.loc[(seed, arm, 365)]
            stem = f"common-{arm}-{seed}"
            load_array = lambda i, f: np.load(BytesIO(inputs[stem, f"round_{i:02d}", f + ".npy"]), allow_pickle=False)
            contract = json.loads(inputs[stem, "round_00", "acquisition_artifacts/contract.json"])
            picks = pd.read_csv(BytesIO(inputs[stem, "round_00", "acquisition_artifacts/selected_next_batch.csv"]),
                                dtype={"sample_id":str})
            B = picks.sample_id.tolist()
            if (details.checkpoint_sha256 != anchor or contract["source_checkpoint_sha256"] != anchor
                    or json.loads(details.outgoing_ids) != B or not np.array_equal(u[picks.pool_position], picks.canonical_index)
                    or ordered_hash(B) != contract["selected_ids_ordered_hash"]
                    or not np.array_equal(idx_dev, load_array(0, "validation_indices"))
                    or not np.array_equal(idx_dev, load_array(1, "validation_indices"))):
                raise ValueError(f"V4 early evidence misalignment: {stem}")
            old, real = (load_array(i, "validation_predictions")[:, (1, 4)] for i in (0, 1))
            prior = load_array(0, "selected_predictions")[:, (1, 4)]
            meta = {"study": "Numerical V4", "state": "L333 common", "seed": seed, "budget": 333, "arm": arm,
                    "checkpoint_sha256": anchor, "outcome_checkpoint_sha256": final.checkpoint_sha256,
                    "bank_source": "historical CPU reconstruction", "bank_sha256": receipt["bank_sha256"]}
            yield case_outputs(meta, frame, partition, l, u, dev, old, real, B, prior, bank,
                               expected_nrmse=(details.combined_normalized_rmse, final.combined_normalized_rmse))


def load_local_round(directory):
    fit_path = directory / "fit_receipt.json"
    fit = read_json(fit_path)
    arrays = {}
    for key in ("labeled_indices", "unlabeled_indices", "validation_indices", "validation_predictions"):
        path = directory / f"{key}.npy"
        if fit["test_truth_access_count"] or sha256_file(path) != fit["files"][path.name]:
            raise ValueError(f"Local round not verified: {path}")
        arrays[key] = np.load(path, allow_pickle=False)
    return fit, arrays


def sealed_local_transition(before_path, after_path, frame):
    before, arr = load_local_round(before_path)
    after, next_arr = load_local_round(after_path)
    receipt_path = before_path / "selection_receipt.json"
    receipt = read_json(receipt_path)
    reveal = read_json(before_path / "reveal_receipt.json")
    B = receipt["outgoing_ids"]
    l, u = arr["labeled_indices"], arr["unlabeled_indices"]
    index_of = {x: i for i, x in enumerate(frame.sample_id)}
    rows = np.array([index_of[x] for x in B])
    linked = (receipt["fit_receipt_sha256"] == sha256_file(before_path / "fit_receipt.json")
              and reveal["selection_receipt_sha256"] == sha256_file(receipt_path)
              and not (receipt["test_truth_access_count"] or reveal["test_truth_access_count"])
              and reveal["label_access"]["acquisitions_frozen"]
              and reveal["label_access"]["requested_ids_hash"] == ids_hash(B)
              and reveal["selected_ids_ordered_hash"] == ordered_hash(B)
              and np.array_equal(arr["validation_indices"], next_arr["validation_indices"])
              and np.array_equal(np.r_[l, rows], next_arr["labeled_indices"])
              and np.array_equal(u[~np.isin(u, rows)], next_arr["unlabeled_indices"]))
    if not linked:
        raise ValueError(f"Historical transition is not bound to the observed B32: {before_path}")
    return before, after, arr, next_arr, receipt, B, rows


def early_task_d(args, frame, x_data):
    seed = 6101
    partition, idx_dev = split(seed, frame)
    transitions = [sealed_local_transition(
        args.local_case_root / f"task_d/phase_D/rounds/{arm}-{seed}/round_00",
        args.local_case_root / f"task_d/phase_D/rounds/{arm}-{seed}/round_01", frame)
        for arm in "ABC"]
    bank, receipt = frozen_l333_bank(seed)
    anchor = receipt["checkpoint_sha256"]
    l, u = frozen_l333_data()[seed]
    union = np.unique(np.concatenate([case[-1] for case in transitions]))
    path = args.l333_checkpoint_root / f"rounds/fixed_chemical32-{seed}/round_00/model/best.pt"
    if sha256_file(path) != anchor:
        raise ValueError("Task D L333 CPU evaluation checkpoint mismatch")
    idx = context_indices(seed, x_data[0], union)
    pred, grad, scales = extract(path, seed, idx, *x_data, receipt["checkpoint_state_hash"])
    dev = verified_dev(args.dev_l333 / f"seed_{seed}.npz", anchor)
    if not np.array_equal(dev["scales"], scales) or not np.allclose(grad[:NDEV], dev["gradient"], rtol=1e-5, atol=1e-6):
        raise ValueError("Task D extraction disagrees with common reconstructed dev Jacobians")
    positions = {int(i): pos for pos, i in enumerate(idx)}
    for arm, (before, after, arr, next_arr, _, B, rows) in zip("ABC", transitions, strict=True):
        if (before["fit"]["checkpoint_sha256"] != anchor or not np.array_equal(l, arr["labeled_indices"])
                or not np.array_equal(u, arr["unlabeled_indices"]) or not np.array_equal(idx_dev, arr["validation_indices"])):
            raise ValueError("Task D differs from archived L333 common state")
        prior = pred[[positions[int(i)] for i in rows]]
        meta = {"study": "Task D", "state": "L333 Task D common", "seed": seed, "budget": 333, "arm": arm,
                "checkpoint_sha256": anchor, "outcome_checkpoint_sha256": after["fit"]["checkpoint_sha256"],
                "bank_source": "historical CPU reconstruction", "bank_sha256": receipt["bank_sha256"]}
        yield case_outputs(meta, frame, partition, l, u, dev, arr["validation_predictions"][:, (1, 4)],
                           next_arr["validation_predictions"][:, (1, 4)], B, prior, bank,
                           expected_nrmse=(before["validation"]["combined_normalized_rmse"], after["validation"]["combined_normalized_rmse"]))


def late_case(args, frame, origin, x_data=None):
    seed = 157
    partition, idx_dev = split(seed, frame)
    if origin == "historical":
        prefix = args.local_case_root / "task_b/rounds/handoff_ivr-157"
        study, arm, name = "Historical Stagewise", "handoff_ivr", "L525 historical PureLLM origin"
    else:
        prefix = args.v3_root / "trajectories_a100/rounds/gradient_ivr32-157"
        study, arm, name = "Numerical V3", "gradient_ivr32", "L525 Current-U IVR origin"
    before, after, arr, next_arr, selection, B, chosen = sealed_local_transition(
        prefix / "round_06", prefix / "round_07", frame)
    anchor = before["fit"]["checkpoint_sha256"]
    l, u = arr["labeled_indices"], arr["unlabeled_indices"]
    if (not np.array_equal(idx_dev, arr["validation_indices"]) or len(l) != 525
            or not np.array_equal(np.sort(np.r_[l,u]), partition.loc[partition.role.isin(("l0", "u0")), "canonical_index"])
            or ordered_hash(frame.iloc[l].sample_id) != before["labeled_ids_hash"]
            or ordered_hash(frame.iloc[u].sample_id) != before["pool_ids_hash"]):
        raise ValueError(f"Incorrect eligible state: {prefix}")
    if origin == "historical":
        path = args.dev_historical / f"seed_{seed}.npz"
        dev = verified_dev(path, anchor)
        if not np.array_equal(dev["indices"][NDEV:], np.r_[l,u]):
            raise ValueError("Rebuilt historical L525 bank is out of L/U order")
        bank = dev["gradient"][NDEV:]
        bank_source = "CPU reconstruction, historical PureLLM checkpoint"
        bank_sha = read_json(path.with_suffix(".json"))["sha256"]
        prior_all = pd.read_csv(args.packet_root / f"seed_{seed}/historical/predictions.csv.gz",
                                usecols=["sample_id", "V1_q50", "V2_q50"]).set_index("sample_id")
        prior = prior_all.loc[B].to_numpy()
    else:
        path = prefix / "round_06/acquisition_artifacts/gradient_bank.npy"
        bank_sha = sha256_file(path)
        if bank_sha != selection["files"]["acquisition_artifacts/gradient_bank.npy"]:
            raise ValueError("Original V3 bank hash mismatch")
        bank = np.load(path, allow_pickle=False)
        bank_source = "archived CUDA V3"
        path = args.packet_root / f"seed_{seed}/numerical/best.pt"
        if sha256_file(path) != anchor:
            raise ValueError("V3 CPU evaluation checkpoint mismatch")
        ids = context_indices(seed, x_data[0], chosen)
        pred, grad, scales = extract(path, seed, ids, *x_data, before["fit"]["checkpoint_state_hash"])
        dev = {"indices": ids, "ids": frame.iloc[ids].sample_id.to_numpy(), "gradient": grad,
               "q50": pred, "scales": scales}
        prior = pred[NDEV:]
    meta = {"study": study, "state": name, "seed": seed, "budget": 525, "arm": arm,
            "checkpoint_sha256": anchor, "outcome_checkpoint_sha256": after["fit"]["checkpoint_sha256"],
            "bank_source": bank_source, "bank_sha256": bank_sha}
    return case_outputs(meta, frame, partition, l, u, dev, arr["validation_predictions"][:, (1, 4)],
                        next_arr["validation_predictions"][:, (1, 4)], B, prior, bank,
                        expected_nrmse=(before["validation"]["combined_normalized_rmse"], after["validation"]["combined_normalized_rmse"]))


def figure(summary, points, out):
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.9), layout="constrained")
    cases = [("L333 common", "current_ivr"), ("L525 historical PureLLM origin", "handoff_ivr"),
             ("L525 Current-U IVR origin", "gradient_ivr32")]
    for col, (state, arm) in enumerate(cases):
        matching = points[points.state.eq(state) & points.arm.eq(arm) & points.seed.eq(157)]
        if matching.empty:
            continue
        for row, v in enumerate(("V1", "V2")):
            ax = axes[row, col]
            linear = matching[f"{v}_linear_ml"]-matching[f"{v}_baseline_ml"]
            real = matching[f"{v}_full_ml"]-matching[f"{v}_baseline_ml"]
            lim = 1.05 * max(linear.abs().max(), real.abs().max())
            ax.plot([-lim,lim], [-lim,lim], "--", color="#667070", lw=.9)
            color = ("#1d7383", "#92639b")[row]
            ax.scatter(linear, real, s=12, alpha=.58, color=color, edgecolor="none")
            if row == 0:
                ax.set_title(state, loc="left", fontweight="bold", fontsize=10)
            ax.axhline(0, color="#949c9a", lw=.45)
            ax.axvline(0, color="#949c9a", lw=.45)
            ax.set(xlabel=f"{v} residual-conditioned update (mL)", ylabel=f"{v} full-retrain update (mL)",
                   xlim=(-lim,lim), ylim=(-lim,lim))
            rmse_a_c = summary[(summary.state==state)&(summary.arm==arm)&(summary.seed==157)][f"{v}_update_error_ml"].item()
            ax.text(.03,.95,f"RMSE {rmse_a_c:.2f} mL", transform=ax.transAxes, va="top", fontsize=8)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=220)
    plt.close(fig)


def development_regions(points, covariates):
    details = covariates[["sample_id", "EA_fraction", "V/ul", "Density g/ml", "Volume of loading solvent/ul"]].copy()
    details["EA_fraction"] = pd.cut(details["EA_fraction"], [-1, .05, .20, 1],
                                    labels=["EA ≤5%", "EA >5–20%", "EA >20%"])
    details["loading_mass"] = pd.cut(details["V/ul"] * details["Density g/ml"], [-1, 100, 200, np.inf],
                                     labels=["mass ≤100 mg", "mass >100–200 mg", "mass >200 mg"])
    rows = points.merge(details, on="sample_id", validate="many_to_one")
    records = []
    for field in ("EA_fraction", "loading_mass", "Volume of loading solvent/ul"):
        for (study, state, seed, arm, region), group in rows.groupby(
            ["study", "state", "seed", "arm", field], observed=True):
            for v in ("V1", "V2"):
                truth = group[f"{v}_truth_ml"]
                base, linear, full = (rmse(truth-group[f"{v}_{method}_ml"]) for method in ("baseline", "linear", "full"))
                records.append({"study":study, "state":state, "seed":seed, "arm":arm, "region_axis":field,
                                "region":region, "endpoint":v, "development_rows":len(group), "rmse_before_ml":base,
                                "linear_rmse_gain_ml":base-linear, "full_rmse_gain_ml":base-full})
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tx = Path("/private/tmp")
    parser.add_argument("--dev-l333", type=Path, default=tx / "model-misspecification-l333-dev")
    parser.add_argument("--dev-historical", type=Path, default=tx / "model-misspec-proxy-historical-l525")
    parser.add_argument("--l333-checkpoint-root", type=Path, default=tx / "l333-audit-inputs.LZRWk6")
    parser.add_argument("--local-case-root", type=Path, default=tx / "llm-stagewise-mechanism.3D8Hgx")
    parser.add_argument("--v3-root", type=Path, default=tx / "model-misspec-v3-extract")
    parser.add_argument("--packet-root", type=Path, default=tx / "llm-numerical-task-b-packet-20261205")
    parser.add_argument("--early-only", action="store_true")
    parser.add_argument("--output", type=Path, default=STUDY / "results")
    args = parser.parse_args()
    start = time.perf_counter()
    frame = pd.read_csv(SOURCE, usecols=list(FEATURE_COLUMNS), dtype={"sample_id": str})
    ratio = frame["PE/EA"].str.split("/", expand=True).astype(float)
    frame["EA_fraction"] = ratio[1]/ratio.sum(axis=1)
    with threadpool_limits(limits=2):
        cases = list(early_cases(args, frame))
        if not args.early_only:
            x_data = raw_inputs()
            cases.extend(early_task_d(args, frame, x_data))
            cases.append(late_case(args, frame, "historical"))
            cases.append(late_case(args, frame, "ivr", x_data))
    tables = tuple(pd.DataFrame(data) for data in
                   ([c[0] for c in cases], [r for c in cases for r in c[1]], [b for c in cases for b in c[2]],
                    [p for c in cases for p in c[3]]))
    args.output.mkdir(parents=True, exist_ok=True)
    names = ("linearization_summary.csv", "linearization_dev_updates.csv.gz", "linearization_batch_residuals.csv",
             "linearization_strict_pairs.csv.gz")
    for name, table in zip(names, tables, strict=True):
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        table.to_csv(args.output / name, index=False, compression=compression)
    rank = []
    metrics = ["current_u_gain", "dev_gain", "linear_learning_gain"]
    for (state, seed), group in tables[0].groupby(["state", "seed"]):
        if len(group) < 2:
            continue
        for value in metrics:
            x, y = group[value].round(10), group.full_learning_gain.round(10)
            rank.append({"state": state, "seed": seed, "arms": len(group), "metric": value,
                         "spearman_vs_true_NRMSE_learning_gain": spearmanr(x,y).statistic,
                         "best_scored_arm": group.loc[x.idxmax(), "arm"], "best_real_arm": group.loc[y.idxmax(), "arm"],
                         "ranked_arm_regret": y.max()-y.loc[x.idxmax()]})
    pd.DataFrame(rank).to_csv(args.output / "linearization_batch_ranks.csv", index=False)
    development_regions(tables[1], frame).to_csv(args.output / "linearization_development_regions.csv", index=False)
    figure(*tables[:2], STUDY / "figures/linearization_updates")
    receipt = {"wall_seconds": time.perf_counter()-start, "new_model_fits": 0,
               "new_API_calls": 0, "sealed_test_labels_read": 0,
               "warm_start_nonlinear_completed": 0, "same_data_repeat_fit": 0,
               "batches": len(cases), "origin_states": tables[0].checkpoint_sha256.nunique(),
               "canonical_source_sha256": sha256_file(SOURCE),
               "command_args": {key: str(val) for key, val in vars(args).items()},
               "receipt_inputs": {
                   **{f"dev_l333_{seed}": read_json(args.dev_l333/f"seed_{seed}.json") for seed in SEEDS},
                   **({"historical_l525": read_json(args.dev_historical/"seed_157.json")} if not args.early_only else {}),
               },
               "outputs": {name: sha256_file(args.output / name) for name in (
                   *names, "linearization_batch_ranks.csv", "linearization_development_regions.csv")}}
    (args.output / "linearization_compute.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    main()
