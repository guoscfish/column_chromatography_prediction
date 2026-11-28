"""Compare nested L333 A100 committees on an identical, frozen candidate pool."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.qgeognn_al.active_learning_v2.benchmark_protocol import initialization_seed, seed_config
from src.qgeognn_al.active_learning_v2.cache import array_hash
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .ensemble_diagnostics import BASE_NOISE, BATCH_SIZE, RISK, SETUP, SPLITS, _dev_checks, _pool_cross_row
from .posterior import ensemble_factors, factor_diagnostics, gaussian_epig_scores, posterior_ivr, qbc_scores
from .states import CONFIG, STUDY, archive_record


PROTOCOL = STUDY / "NESTED_ENSEMBLE_PROTOCOL.json"
MEMBER_PLAN = STUDY / "A100_ENSEMBLE_DIAGNOSTIC_PLAN.json"
PREFIXES = (3, 5, 10)
SCORE_NAMES = ("qbc", "ivr_singleton", "gaussian_epig_singleton")
PREDICTION_COLUMNS = ("V1_q10", "V1_q50", "V1_q90", "V2_q10", "V2_q50", "V2_q90")


def read_json(path):
    return json.loads(path.read_text())


def finite_nonnegative(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) and value >= 0


def load_state(root, seed, protocol):
    round_index = protocol["source_round"]
    folder = root / f"seed_{seed}_round_{round_index:02d}"
    receipt_path = folder / "receipt.json"
    arrays_path = folder / "arrays.npz"
    receipt = read_json(receipt_path)
    anchor = archive_record(seed, "random", f"round_{round_index:02d}/contract.json")
    source = anchor["input"]
    plan = read_json(MEMBER_PLAN)
    split_path = SPLITS / f"row_seed_{seed}.csv"
    split_manifest = read_json(SPLITS / "split_manifest.json")
    split_hash = next(row["sha256"] for row in split_manifest["splits"] if row["outer_seed"] == seed)
    ids_keys = ("L_t_ids_hash", "U_t_ids_hash", "ordered_L_t_hash", "ordered_U_t_hash", "endpoint_scales")
    if (
        receipt["seed"] != seed or receipt["source_round"] != round_index
        or receipt["labels"] != 333 or receipt["test_truth_access_count"] != 0
        or receipt["arrays_sha256"] != sha256_file(arrays_path)
        or receipt["source_receipt_hash"] != stable_hash(anchor)
        or receipt["source_checkpoint_sha256"] != anchor["checkpoint_sha256"]
        or receipt["source_checkpoint_state_hash"] != anchor["checkpoint_state_hash"]
        or receipt["sequential_code_hash"] != source["code_hash"]
        or receipt["source_data_sha256"] != CONFIG["source_sha256"]
        or receipt["graph_cache_sha256"] != CONFIG["graph_cache_sha256"]
        or receipt["frozen_config_sha256"] != sha256_file(STUDY / "FROZEN_CONFIG.json")
        or receipt["plan_sha256"] != sha256_file(MEMBER_PLAN)
        or receipt["a100_stage_a_queue_contract_sha256"] != plan["stage_a_queue_contract_sha256"]
        or not receipt["deterministic_algorithms"] or receipt["gpu_name"] != plan["gpu_model"]
        or receipt["gpu_uuid"].lower().removeprefix("gpu-") != plan["gpu_uuid"].lower().removeprefix("gpu-")
        or tuple(receipt["evaluate_prefixes"]) != PREFIXES or receipt["ensemble_size"] != max(PREFIXES)
        or receipt["new_main_fits"] != 0 or receipt["new_auxiliary_fits"] != max(PREFIXES) - 1
        or receipt["reused_stage_b_auxiliary_fits"] != 0
        or tuple(receipt["prediction_columns"]) != PREDICTION_COLUMNS
        or receipt["prediction_units"] != "mL" or receipt["prediction_role"] != "current_U_t_then_validation"
        or receipt["split_file_sha256"] != split_hash or sha256_file(split_path) != split_hash
        or [item["roles"] for item in receipt["label_access_audit"]] != ["l0", "validation"]
        or any(receipt[key] != source[key] for key in ids_keys)
    ):
        raise RuntimeError(f"member pack differs from the frozen state: {folder}")
    partition = pd.read_csv(split_path, dtype={"sample_id": str}).set_index("canonical_index", verify_integrity=True)
    state = {}
    with np.load(arrays_path, allow_pickle=False) as arrays:
        for name, role, unordered, ordered in (
            ("labeled", "l0", "L_t_ids_hash", "ordered_L_t_hash"),
            ("pool", "u0", "U_t_ids_hash", "ordered_U_t_hash"),
            ("validation", "validation", "validation_ids_hash", "ordered_validation_ids_hash"),
        ):
            positions = arrays[name]
            ids = arrays[f"{name}_ids"]
            expected = partition.index[partition.role.eq(role)]
            if (
                positions.ndim != 1 or positions.dtype.kind not in "iu"
                or len(positions) != len(expected) or set(positions) != set(expected)
                or ids.shape != positions.shape or ids.dtype.kind != "U"
                or not np.array_equal(ids, partition.loc[positions, "sample_id"].to_numpy())
                or ids_hash(ids.tolist()) != receipt[unordered] or stable_hash(ids.tolist()) != receipt[ordered]
            ):
                raise RuntimeError(f"member pack {name} differs from its canonical split: {folder}")
            state[name] = positions
            state[f"{name}_ids"] = ids
        raw = arrays["predictions"]
        validation_truth = arrays["validation_truth"]
    n_pool, n_val = len(state["pool"]), len(state["validation"])
    if (receipt["pool_rows"] != n_pool or receipt["validation_rows"] != n_val
            or raw.shape != (max(PREFIXES), n_pool + n_val, 6)
            or raw.dtype != np.float32 or not np.isfinite(raw).all()
            or validation_truth.shape != (n_val, 2) or not np.isfinite(validation_truth).all()):
        raise RuntimeError(f"member pack does not contain the requested aligned predictor outputs: {folder}")
    if len({row["checkpoint_sha256"] for row in receipt["members"]}) != len(raw):
        raise RuntimeError(f"committee member checkpoints must be distinct: {folder}")
    if len(receipt["members"]) != len(raw) or len(receipt["member_checkpoint_sha256"]) != len(raw):
        raise RuntimeError(f"committee member records must match the prediction tensor: {folder}")
    ordered_predictions = stable_hash(np.r_[state["pool_ids"], state["validation_ids"]].tolist())
    for index, (member, predictions) in enumerate(zip(receipt["members"], raw, strict=True)):
        origin = "diagnostic_a100_fit" if index else "historical_random_cuda_anchor"
        if (
            member["member"] != index or member["reused"] != (index == 0) or member["origin"] != origin
            or member["seed"] != seed or member["source_round"] != round_index
            or member["prediction_role"] != receipt["prediction_role"]
            or member["training_seed"] != seed_config(seed, index)["seed"]
            or member["initialization_seed"] != initialization_seed(seed, index)
            or member["checkpoint_sha256"] != receipt["member_checkpoint_sha256"][index]
            or member["train_ids_hash"] != receipt["L_t_ids_hash"]
            or member["validation_ids_hash"] != receipt["validation_ids_hash"]
            or member["test_truth_access_count"] != 0
            or member["ordered_prediction_ids_hash"] != ordered_predictions
            or member["prediction_sha256"] != array_hash(predictions)
            or not all(finite_nonnegative(member[key]) for key in (
                "training_seconds", "charged_training_seconds", "inference_seconds",
            ))
            or member["training_seconds"] <= 0
            or member["charged_training_seconds"] != (0 if index == 0 else member["training_seconds"])
            or not all(isinstance(member[key], str) and re.fullmatch(r"[0-9a-f]{64}", member[key]) for key in (
                "initialization_hash", "checkpoint_sha256", "checkpoint_state_hash", "fit_audit_sha256",
                "fit_contract_hash",
            ))
        ):
            raise RuntimeError(f"committee provenance differs for seed {seed}, member {index}")
    anchor_member = receipt["members"][0]
    if (anchor_member["checkpoint_sha256"] != anchor["checkpoint_sha256"]
            or anchor_member["checkpoint_state_hash"] != anchor["checkpoint_state_hash"]
            or anchor_member["fit_audit_sha256"] != anchor["files"]["model/fit_audit.json"]
            or anchor_member["initialization_hash"] != anchor["initialization_hash"]):
        raise RuntimeError(f"seed {seed} member zero must be the frozen historical main checkpoint")
    charge = sum(row["charged_training_seconds"] for row in receipt["members"])
    if not np.isclose(charge, receipt["charged_training_seconds"], rtol=0, atol=1e-9):
        raise RuntimeError(f"seed {seed} member costs do not reconcile with the pack")
    scale = np.asarray([receipt["endpoint_scales"][key] for key in ("V1", "V2")], dtype=np.float64)
    groups = partition.loc[state["validation"], "canonical_smiles"].astype(str).to_numpy()
    state.update(q50=raw[:, :, [1, 4]].astype(np.float64) / scale,
                 truth=validation_truth / scale, groups=groups, receipt=receipt,
                 receipt_sha256=sha256_file(receipt_path))
    return state


def top(scores, size):
    return np.argsort(-scores, kind="stable")[:size]


def rank_metrics(left, right, size):
    if np.ptp(left) == 0 or np.ptp(right) == 0:
        return {"spearman": None, "top_b_overlap": None, "top_b_overlap_fraction": None}
    overlap = len(np.intersect1d(top(left, size), top(right, size), assume_unique=True))
    return {"spearman": float(spearmanr(left, right).statistic),
            "top_b_overlap": overlap, "top_b_overlap_fraction": overlap / size}


def committee_splits(k, repetitions, rng):
    all_members = tuple(range(k))
    if k == 3:
        return [("leave_one_out_vs_full", subset, all_members) for subset in combinations(all_members, 2)]
    partitions = list(combinations(all_members, k // 2))
    if k % 2 == 0:
        partitions = [subset for subset in partitions if 0 in subset]
    chosen = np.sort(rng.choice(len(partitions), min(repetitions, len(partitions)), replace=False))
    return [("disjoint_balanced_halves", partitions[index],
             tuple(member for member in all_members if member not in partitions[index])) for index in chosen]


def perturbation(seed, q50, original, size, protocol):
    """Conditional on the realized committee, perturb member weights or membership."""
    k = len(q50)
    bootstrap_rng = np.random.default_rng(seed + protocol["bootstrap_seed_offset"] + k)
    split_rng = np.random.default_rng(seed + protocol["split_seed_offset"] + k)
    bootstrap, splits, summaries = [], [], []
    inclusion_counts = np.zeros(len(original), dtype=int)
    for repetition in range(protocol["bootstrap_repetitions"]):
        indexes = bootstrap_rng.integers(k, size=k)
        score = qbc_scores(ensemble_factors(q50[indexes]), risk_weights=RISK)
        metrics = rank_metrics(original, score, size)
        bootstrap.append({"seed": seed, "k": k, "repetition": repetition,
                          "drawn_members": " ".join(map(str, indexes)), "unique_members": len(set(indexes)),
                          **metrics})
        if metrics["spearman"] is not None:
            inclusion_counts[top(score, size)] += 1
    for repetition, (mode, left, right) in enumerate(committee_splits(k, protocol["max_balanced_partitions"], split_rng)):
        score_left = qbc_scores(ensemble_factors(q50[list(left)]), risk_weights=RISK)
        score_right = qbc_scores(ensemble_factors(q50[list(right)]), risk_weights=RISK)
        splits.append({"seed": seed, "k": k, "repetition": repetition, "mode": mode,
                       "left_members": " ".join(map(str, left)), "right_members": " ".join(map(str, right)),
                       "left_members_count": len(left), "right_members_count": len(right),
                       **rank_metrics(score_left, score_right, size)})
    modes = (("bootstrap_vs_full", bootstrap), (splits[0]["mode"], splits))
    for mode, replicates in modes:
        defined = [row for row in replicates if row["spearman"] is not None]
        quantiles = {}
        for key in ("spearman", "top_b_overlap_fraction"):
            values = [row[key] for row in defined]
            quantiles.update({
                f"{key}_q{int(q * 100):02d}": float(np.quantile(values, q)) if values else None
                for q in protocol["probe_quantiles"]
            })
        summaries.append({"seed": seed, "k": k, "mode": mode, "replicates": len(replicates),
                          "defined_replicates": len(defined), **quantiles})
    defined_bootstrap = summaries[0]["defined_replicates"]
    inclusion = inclusion_counts / defined_bootstrap if defined_bootstrap else np.full(len(original), np.nan)
    return bootstrap, splits, summaries, inclusion


def shape_diagnostics(seed, k, factors):
    diagnostic = factor_diagnostics(factors)
    flat = factors.reshape(-1, k)
    gram = flat.T @ flat
    eigenvalues = np.linalg.eigvalsh(gram)
    maximum = max(float(eigenvalues[-1]), np.finfo(np.float64).tiny)
    tolerance = CONFIG["qualification"]["absolute_psd_tolerance_relative_to_max_eigenvalue"] * maximum
    block_eigenvalues = np.linalg.eigvalsh(factors @ factors.swapaxes(-1, -2))
    if diagnostic["numerical_rank"] > k - 1 or eigenvalues[0] < -tolerance or block_eigenvalues.min() < -tolerance:
        raise FloatingPointError(f"invalid empirical covariance for seed {seed}, K={k}")
    spectrum = diagnostic.pop("positive_eigenvalues")
    mean_variance = diagnostic.pop("mean_epistemic_variance")
    rows = [{"seed": seed, "k": k, "positive_eigenvalue_rank": rank, "eigenvalue": value}
            for rank, value in enumerate(spectrum, start=1)]
    return {
        "seed": seed, "k": k, "candidate_rows": len(factors), "max_rank": k - 1,
        "min_member_gram_eigenvalue": float(eigenvalues[0]),
        "max_member_gram_eigenvalue": float(eigenvalues[-1]),
        "min_marginal_block_eigenvalue": float(block_eigenvalues.min()),
        "relative_psd_tolerance": CONFIG["qualification"]["absolute_psd_tolerance_relative_to_max_eigenvalue"],
        "mean_epistemic_variance_V1": mean_variance[0], "mean_epistemic_variance_V2": mean_variance[1],
        **diagnostic, **_pool_cross_row(seed, factors),
    }, rows


def risk_audit(factors, size, selected=None):
    return posterior_ivr(factors, factors, size, observation_noise=BASE_NOISE, risk_weights=RISK,
                         selected_candidate_positions=selected)


def reduction(audit):
    return 1 - audit["final_risk"] / audit["initial_risk"] if audit["initial_risk"] > 0 else None


def batch_method(score):
    return "ivr_forward_greedy" if score == "ivr_singleton" else f"{score}_top_b"


def score_state(seed, state, protocol, records):
    pool_ids = state["pool_ids"]
    n_pool, q50 = len(pool_ids), state["q50"]
    rng = np.random.default_rng(seed + SETUP["epig_reference_seed_offset"])
    reference = np.sort(rng.choice(n_pool, SETUP["epig_reference_size"], replace=False))
    record = state["receipt"]
    records["members"].extend({"seed": seed, "member_pack_sha256": record["arrays_sha256"], **item}
                              for item in record["members"])
    bank = {}
    for k in PREFIXES:
        start = time.perf_counter()
        current = q50[:k]
        factors = ensemble_factors(current)
        pool_factors = factors[:n_pool]
        factor_seconds = time.perf_counter() - start
        start = time.perf_counter()
        qbc = qbc_scores(pool_factors, risk_weights=RISK)
        qbc_seconds = time.perf_counter() - start
        ivr = risk_audit(pool_factors, BATCH_SIZE)
        start = time.perf_counter()
        epig = gaussian_epig_scores(pool_factors, pool_factors[reference], observation_noise=BASE_NOISE)
        epig_seconds = time.perf_counter() - start
        scores = dict(zip(SCORE_NAMES, (qbc, ivr["initial_scores"], epig), strict=True))
        selection = {"qbc": top(qbc, BATCH_SIZE), "ivr_singleton": np.asarray(ivr["selected_candidate_positions"]),
                     "gaussian_epig_singleton": top(epig, BATCH_SIZE)}
        bootstrap, splits, stability, inclusion = perturbation(seed, current[:, :n_pool], qbc, BATCH_SIZE, protocol)
        records["bootstrap"].extend(bootstrap)
        records["committee_splits"].extend(splits)
        records["stability_summary"].extend(stability)
        diagnostics, spectrum = shape_diagnostics(seed, k, pool_factors)
        diagnostics["epig_reference_ids_hash"] = stable_hash(pool_ids[reference].tolist())
        diagnostics["epig_reference_rows"] = len(reference)
        diagnostics["qbc_vs_ivr_singleton_spearman"] = rank_metrics(qbc, scores["ivr_singleton"], BATCH_SIZE)["spearman"]
        diagnostics["qbc_vs_epig_spearman"] = rank_metrics(qbc, epig, BATCH_SIZE)["spearman"]
        records["covariance_summary"].append(diagnostics)
        records["spectrum"].extend(spectrum)
        positions = np.arange(n_pool)
        records["pool_scores"].extend(pd.DataFrame({
            "seed": seed, "k": k, "pool_position": positions, "sample_id": pool_ids,
            **scores, "bootstrap_qbc_top_b_inclusion_fraction": inclusion,
            "epig_reference": np.isin(positions, reference),
        }).to_dict("records"))
        if k == PREFIXES[0]:
            k3_shortlist = top(qbc, int(np.ceil(CONFIG["diagnostics"]["hybrid_shortlist_fraction"] * n_pool)))
        costs = dict(zip(SCORE_NAMES, (qbc_seconds, ivr["audit"]["elapsed_seconds"], epig_seconds), strict=True))
        risk_by_policy = {}
        for policy, selected in selection.items():
            audit = ivr["audit"] if policy == "ivr_singleton" else risk_audit(pool_factors, BATCH_SIZE, selected)["audit"]
            risk_by_policy[policy] = audit
            name = batch_method(policy)
            records["risk_and_cost"].append({
                "seed": seed, "k": k, "method": name,
                "initial_risk": audit["initial_risk"], "conditional_residual_risk": audit["final_risk"],
                "risk_reduction_fraction": reduction(audit),
                "conditional_residual_risk_V1_unweighted": audit["endpoint_final_risk_unweighted"][0],
                "conditional_residual_risk_V2_unweighted": audit["endpoint_final_risk_unweighted"][1],
                "conditional_covariance_min_eigenvalue": audit["parameter_covariance_min_eigenvalue"],
                "direct_covariance_max_error": audit["direct_covariance_max_error"],
                "outside_k3_qbc_top25": int(np.count_nonzero(~np.isin(selected, k3_shortlist))),
                "ordered_selection_hash": stable_hash(pool_ids[selected].tolist()),
                "shared_factor_preparation_seconds": factor_seconds,
                "cpu_scoring_seconds": costs[policy],
                "charged_prefix_training_seconds": sum(m["charged_training_seconds"] for m in record["members"][:k]),
                "measured_prefix_inference_seconds": sum(m["inference_seconds"] for m in record["members"][:k]),
                "charged_prefix_member_fits": sum(not m["reused"] for m in record["members"][:k]),
            })
            records["selected_rows"].extend({
                "seed": seed, "k": k, "method": name, "selection_rank": rank,
                "pool_position": int(position), "canonical_index": int(state["pool"][position]),
                "sample_id": pool_ids[position], "singleton_score": scores[policy][position],
            } for rank, position in enumerate(selected, start=1))
        bank[k] = scores, selection, pool_factors, risk_by_policy
        for mean_name, mean in (("fixed_member0_q50", current[0, n_pool:]), ("committee_q50_mean", current[:, n_pool:].mean(axis=0))):
            endpoints, joint = _dev_checks(seed, mean_name, mean, factors[n_pool:], state["truth"], state["groups"])
            records["development_endpoints"].extend({"k": k, **row} for row in endpoints)
            records["development_joint"].append({"k": k, **joint})
    for left, right in combinations(PREFIXES, 2):
        left_scores, left_policy, _, _ = bank[left]
        right_scores, right_policy, right_factors, right_risk = bank[right]
        for metric in SCORE_NAMES:
            observed = len(np.intersect1d(left_policy[metric], right_policy[metric], assume_unique=True))
            base = right_risk[metric]
            replay = risk_audit(right_factors, BATCH_SIZE, left_policy[metric])["audit"]
            records["prefix_comparisons"].append({
                "seed": seed, "k_left": left, "k_right": right,
                "singleton_score": metric, "batch_method": batch_method(metric),
                **rank_metrics(left_scores[metric], right_scores[metric], BATCH_SIZE),
                "selected_b_overlap": observed, "selected_b_overlap_fraction": observed / BATCH_SIZE,
                "right_posterior_reduction_for_left_batch": reduction(replay),
                "right_posterior_reduction_for_right_batch": reduction(base),
                "right_posterior_excess_residual_risk_for_left_batch": replay["final_risk"] - base["final_risk"],
            })


def plot_diagnostics(path, records):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    covariance = pd.DataFrame(records["covariance_summary"])
    stability = pd.DataFrame(records["stability_summary"])
    bootstrap = stability[stability["mode"] == "bootstrap_vs_full"]
    risk = pd.DataFrame(records["risk_and_cost"])
    costs = risk[risk["method"] == "qbc_top_b"]
    for seed, group in covariance.groupby("seed"):
        line, = axes[0, 0].plot(group.k, group.effective_rank, "o-", label=str(seed))
        color = line.get_color()
        rows = bootstrap[bootstrap.seed == seed]
        axes[0, 1].plot(rows.k, rows.top_b_overlap_fraction_q50, "o-", color=color)
        rows = costs[costs.seed == seed]
        axes[1, 1].plot(rows.k, rows.charged_prefix_training_seconds, "o-", color=color)
    policies = {"qbc_top_b": "QBC", "ivr_forward_greedy": "IVR", "gaussian_epig_singleton_top_b": "Gaussian EPIG"}
    for method, group in risk.groupby("method"):
        median = group.groupby("k").risk_reduction_fraction.median()
        axes[1, 0].plot(median.index, median, "o-", label=policies[method])
    axes[0, 0].set_ylabel("Covariance effective rank")
    axes[0, 0].legend(title="Outer seed", frameon=False, fontsize=8)
    axes[0, 1].set_ylabel("Median QBC B32 overlap under resampling")
    axes[0, 1].set_ylim(0, 1.02)
    axes[1, 0].set_ylabel("Median fixed-posterior risk reduction")
    axes[1, 0].set_ylim(0, 1.02)
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 1].set_ylabel("New member training time (seconds)")
    for axis in axes.ravel():
        axis.set_xticks(PREFIXES)
        axis.set_xlabel("Ensemble prefix size K")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.capture_root.resolve(), args.output.resolve()
    if output.is_relative_to(root) or (output.exists() and any(output.iterdir())):
        parser.error("use a new output directory outside the member packs")
    started = time.perf_counter()
    protocol = read_json(PROTOCOL)
    if (protocol["seeds"] != CONFIG["stage_a"]["seeds"] or tuple(protocol["prefixes"]) != PREFIXES
            or protocol["source_round"] != CONFIG["stage_a"]["source_round"]):
        raise RuntimeError("nested diagnostic protocol differs from frozen Stage A states")
    captures = {seed: load_state(root, seed, protocol) for seed in protocol["seeds"]}
    hardware = {(s["receipt"]["gpu_uuid"], s["receipt"]["gpu_name"],
                 stable_hash(s["receipt"]["packages"])) for s in captures.values()}
    if len(hardware) != 1:
        raise RuntimeError("nested analysis expects a single matched A100 device and environment")
    records = {key: [] for key in (
        "members", "covariance_summary", "spectrum", "pool_scores", "selected_rows",
        "risk_and_cost", "bootstrap", "committee_splits", "stability_summary",
        "prefix_comparisons", "development_endpoints", "development_joint",
    )}
    for seed, capture in captures.items():
        score_state(seed, capture, protocol, records)
    output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, rows in records.items():
        path = output / f"{name}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        outputs[path.name] = {"sha256": sha256_file(path), "rows": len(rows)}
    chart = output / "nested_committee_diagnostics.png"
    plot_diagnostics(chart, records)
    outputs[chart.name] = {"sha256": sha256_file(chart)}
    gpu_uuid, gpu_model, packages_hash = hardware.pop()
    atomic_json(output / "receipt.json", {
        "scope": protocol["scope"], "status": "COMPLETE_EXPLORATORY",
        "scientific_claim": protocol["outcome_policy"], "test_truth_access_count": 0,
        "unrevealed_u_truth_access_count": 0, "model_fits_performed_by_this_analysis": 0,
        "input_member_fits_charged": sum(not row["reused"] for row in records["members"]),
        "input_member_training_seconds_charged": sum(row["charged_training_seconds"] for row in records["members"]),
        "input_member_inference_seconds_measured": sum(row["inference_seconds"] for row in records["members"]),
        "cost_basis": "New-fit wall time already includes prediction export; explicit inference seconds cover separate replay only.",
        "a100_uuid": gpu_uuid, "a100_model": gpu_model, "a100_packages_hash": packages_hash,
        "analysis_elapsed_seconds": time.perf_counter() - started,
        "protocol_sha256": sha256_file(PROTOCOL), "code_sha256": sha256_file(Path(__file__)),
        "frozen_config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"),
        "a100_member_plan_sha256": sha256_file(MEMBER_PLAN),
        "shared_diagnostic_config_sha256": sha256_file(STUDY / "ENSEMBLE_DIAGNOSTIC_CONFIG.json"),
        "member_pack_sources": {
            str(seed): {"arrays_sha256": state["receipt"]["arrays_sha256"],
                        "receipt_sha256": state["receipt_sha256"]}
            for seed, state in captures.items()
        },
        "artifacts": outputs,
    })


if __name__ == "__main__":
    main()
