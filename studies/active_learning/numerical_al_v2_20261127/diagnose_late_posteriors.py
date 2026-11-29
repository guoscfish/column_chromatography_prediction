"""Quantify frozen Random posteriors at L525, L813 and L1005 without retraining QGeoGNN."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import coverage, runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.benchmark_protocol import initialization_seed, seed_config
from src.qgeognn_al.active_learning_v2.cache import array_hash
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .ensemble_diagnostics import _corr, _dev_checks, _pool_cross_row
from .gradient_qualification import marginal_metrics
from .gradients import extract_bank
from .posterior import (
    ensemble_factors, factor_diagnostics, gaussian_epig_scores, gradient_posterior_factors,
    latent_blr, posterior_ivr, qbc_scores,
)
from .states import CONFIG, PREREG, STUDY, archive_record, check_inputs, load_model, snapshot

FROZEN = STUDY / "LATE_POSTERIOR_CONFIG.json"
FROZEN_SHA256 = "0ed0706f1eebee077fa09946612181b2b329798fa321dee971253d6eb4956d3c"
SEEDS = CONFIG["stage_a"]["seeds"]
ROUNDS = CONFIG["frozen_states"]["random_rounds"][1:]
BATCH = CONFIG["stage_a"]["batch_size"]
GRADIENT = CONFIG["acquisition"]["gradient"]
RISK = CONFIG["acquisition"]["endpoint_weights_on_standardized_q50"]


def state_path(root, seed, source_round):
    return root / f"seed_{seed}_round_{source_round:02d}"


def common_binding(seed, source_round):
    anchor = archive_record(seed, "random", f"round_{source_round:02d}/contract.json")
    source = anchor["input"]
    if (
        source["outer_seed"] != seed or source["round"] != source_round
        or source["active_label_count"] != 333 + 32 * source_round
        or source["unlabeled_count"] != 3330 - source["active_label_count"]
        or source["test_truth_access_count"] or anchor["test_truth_access_count"]
    ):
        raise RuntimeError("historical Random state differs from the frozen late-state design")
    return {
        "seed": seed, "source_round": source_round, "labels": source["active_label_count"],
        "pool_rows": source["unlabeled_count"], "source_receipt_hash": stable_hash(anchor),
        "source_checkpoint_sha256": anchor["checkpoint_sha256"],
        "source_checkpoint_state_hash": anchor["checkpoint_state_hash"],
        "L_t_ids_hash": source["L_t_ids_hash"], "U_t_ids_hash": source["U_t_ids_hash"],
        "ordered_L_t_hash": source["ordered_L_t_hash"], "ordered_U_t_hash": source["ordered_U_t_hash"],
        "source_data_sha256": CONFIG["source_sha256"], "graph_cache_sha256": CONFIG["graph_cache_sha256"],
        "endpoint_scales": source["endpoint_scales"], "test_truth_access_count": 0,
    }


def get_capture(path, expected, names):
    receipt = seq._json(path / "receipt.json")
    archive = path / "arrays.npz"
    if (
        any(receipt.get(key) != value for key, value in expected.items())
        or sha256_file(archive) != receipt["arrays_sha256"]
    ):
        raise RuntimeError(f"capture is incompatible with the historical Random anchor: {path}")
    with np.load(archive, allow_pickle=False) as data:
        arrays = {key: data[key] for key in names}
    return receipt, arrays


def selections(method, scenario, seed, source_round, result, pool_ids):
    rows = []
    for rank, item in enumerate(result["trace"], 1):
        position = item["candidate_position"]
        rows.append({
            "seed": seed, "source_round": source_round, "labels": 333 + 32 * source_round,
            "posterior": method, "scenario": scenario, "rank": rank,
            "pool_position": position, "sample_id": pool_ids[position],
            **{k: item[k] for k in ("score", "risk_before", "risk_after")},
        })
    return rows


def factor_record(factors, noise, result, reference_result):
    spectrum = factor_diagnostics(factors)
    noise_added = noise + factors @ factors.swapaxes(-1, -2)
    eigenvalues = np.linalg.eigvalsh(noise_added)
    if eigenvalues.min() <= 0 or result["audit"]["parameter_covariance_min_eigenvalue"] <= 0:
        raise FloatingPointError("predictive or conditioned parameter covariance lost positive definiteness")
    risk = result["audit"]
    selected = set(result["selected_candidate_positions"])
    return {
        **spectrum,
        "predictive_min_2x2_eigenvalue": float(eigenvalues.min()),
        "predictive_max_2x2_condition_number": float(np.max(eigenvalues[:, 1] / eigenvalues[:, 0])),
        "initial_risk": risk["initial_risk"], "final_risk": risk["final_risk"],
        "risk_reduction_fraction": 1 - risk["final_risk"] / risk["initial_risk"] if risk["initial_risk"] else None,
        "conditioned_parameter_covariance_min_eigenvalue": risk["parameter_covariance_min_eigenvalue"],
        "direct_covariance_max_error": risk["direct_covariance_max_error"],
        "singleton_rank_spearman_vs_default": _corr(result["initial_scores"], reference_result["initial_scores"]),
        "B32_overlap_with_default": len(selected & set(reference_result["selected_candidate_positions"])),
        "B32_order_matches_default": result["selected_candidate_positions"] == reference_result["selected_candidate_positions"],
        "selection_cpu_seconds": risk["elapsed_seconds"],
    }


def run_core(seed, source_round, capture_path, args, setup, grad_setup, work):
    expected = common_binding(seed, source_round)
    receipt, arrays = get_capture(capture_path, expected, (
        "labeled", "pool", "validation", "l0_truth", "validation_truth", "predictions", "latent", "gradient_sketch",
    ))
    if set(receipt["new_code_sha256"]) != {"FROZEN_CONFIG.json", "states.py", "capture_frozen.py", "gradients.py"}:
        raise RuntimeError("unexpected source capture inventory")
    for name, digest in receipt["new_code_sha256"].items():
        if sha256_file(STUDY / name) != digest:
            raise RuntimeError(f"source capture executable differs: {name}")
    started = time.perf_counter()
    context = seq.SequentialSeedContext(seed, seq._partition(seed), work / f"context_{seed}", PREREG)
    labeled, pool, checkpoint, original = snapshot(context, args.anchor_root, source_round)
    validation = context.roles["validation"]
    if any(not np.array_equal(arrays[key], target) for key, target in (
        ("labeled", labeled), ("pool", pool), ("validation", validation),
        ("l0_truth", context.l0_truth), ("validation_truth", context.validation_truth),
    )):
        raise RuntimeError("frozen gradient capture has incorrect data or partition order")
    if (
        receipt["member_checkpoint_sha256"] != [expected["source_checkpoint_sha256"]]
        or arrays["predictions"].shape != (1, len(pool) + len(validation), 6)
        or arrays["gradient_sketch"].shape != (len(labeled) + len(pool), 2, GRADIENT["sketch_dimension"])
        or arrays["latent"].shape != (len(labeled) + len(pool), 128)
        or receipt["cuda_fits_performed"] or receipt["cpu_fits_performed"]
    ):
        raise RuntimeError("this driver expects the frozen main-checkpoint full-sketch capture")
    if not all(np.isfinite(arrays[key]).all() for key in ("predictions", "gradient_sketch", "latent")):
        raise RuntimeError("model outputs or gradients are nonfinite")
    physical_scales = np.array([expected["endpoint_scales"][key] for key in ("V1", "V2")])
    outputs = arrays["predictions"][0, len(pool):][:, [1, 4]] / physical_scales
    truth = context.validation_truth / physical_scales
    groups = context.partition.iloc[validation].canonical_smiles.to_numpy()
    pool_ids = context.ids(pool)

    model = load_model(checkpoint, original["checkpoint_state_hash"])
    mapping = (GRADIENT["sketch_dimension"], seed + GRADIENT["projection_seed_offset"])
    val_grad = extract_bank(
        model, zip(*runner.loader_pair(context.atom, context.angle, validation, 1), strict=True),
        validation, maps=[mapping],
    )[mapping] / physical_scales[None, :, None]
    validation_latent = coverage.extract_representations(model, context.atom, context.angle, validation, batch_size=128)
    bank = arrays["gradient_sketch"] / physical_scales[None, :, None]
    labeled_gradient, pool_gradient = np.split(bank, [len(labeled)])
    raw_energy = float(np.square(pool_gradient).sum(axis=(1, 2)).mean())
    if not np.isfinite(raw_energy) or raw_energy <= 0:
        raise RuntimeError("nonpositive pool gradient normalization")
    gradient_reference = np.concatenate((pool_gradient, val_grad))
    outputs_spec = {"risk": [], "selected": [], "development_marginal": [], "development_joint": [],
                    "development_folds": [], "development_folds_joint": []}

    def record(method, scenario, rule, mean, factor, gradient_energy=None):
        pool_factor, dev_factor = np.split(factor, [len(pool)])
        noise = np.array(rule["noise"])
        result = posterior_ivr(pool_factor, pool_factor, BATCH, observation_noise=noise, risk_weights=RISK)
        default = baselines.setdefault(method, result)
        identity = {"seed": seed, "source_round": source_round, "labels": len(labeled),
                    "posterior": method, "scenario": scenario}
        outputs_spec["risk"].append({
            **identity, **rule, **factor_record(pool_factor, noise, result, default),
            "raw_standardized_U_gradient_energy": gradient_energy,
        })
        outputs_spec["selected"].extend(selections(method, scenario, seed, source_round, result, pool_ids))
        endpoints, joint = marginal_metrics(seed, rule, grad_setup, truth - mean, mean, dev_factor)
        outputs_spec["development_marginal"].extend({**row, **identity} for row in endpoints)
        outputs_spec["development_joint"].append({**joint, **identity})
        if scenario in setup["development_gradient_scenarios_for_group_folds"] or scenario == "latent_precision_1":
            fold_rows, fold_joint = _dev_checks(seed, method, mean, dev_factor, truth, groups)
            outputs_spec["development_folds"].extend({**row, **identity} for row in fold_rows)
            outputs_spec["development_folds_joint"].append({**fold_joint, **identity})

    baselines = {}
    for scenario, rule in grad_setup["scenarios"].items():
        normalizer = 1 if rule["normalization"] == "none" else np.sqrt(raw_energy)
        factors = gradient_posterior_factors(
            gradient_reference / normalizer, labeled_gradient / normalizer,
            prior_precision=rule["prior_precision"], observation_noise=rule["noise"],
        )
        record("gradient", scenario, rule, outputs, factors, raw_energy)

    # Only the acquired historical L rows enter the conjugate likelihood. The
    # validation truth is read for development diagnostics, never for BLR fitting.
    store = context.new_method_store()
    prior_acquired = context.ids(labeled[len(context.l0_truth):])
    store.freeze_acquisitions(prior_acquired)
    history_truth = store.reveal(prior_acquired, "after_acquisition_fit")
    labeled_truth = np.concatenate((context.l0_truth, history_truth)) / physical_scales
    latent = arrays["latent"].astype(np.float64)
    l_latent, u_latent = np.split(latent, [len(labeled)])
    center = l_latent.mean(axis=0)
    spread = np.sqrt(np.square(l_latent - center).sum(axis=1).mean())
    if not np.isfinite(spread) or spread <= 0:
        raise RuntimeError("nonpositive labeled latent normalization")
    prediction_latent = (np.concatenate((u_latent, validation_latent)) - center) / spread
    for prior in sorted(setup["latent_blr_prior_precisions"], key=lambda x: (x != 1, x)):
        model_blr = latent_blr(
            (l_latent - center) / spread, labeled_truth, prediction_latent,
            prior_precision=prior, observation_noise=setup["latent_blr_noise"],
        )
        name = f"latent_precision_{prior:g}"
        rule = {"prior_precision": prior, "noise": setup["latent_blr_noise"], "normalization": "current_L_latent_rms"}
        record("latent_blr", name, rule, model_blr["mean"][len(pool):], model_blr["latent_factors"])
    return {
        "binding": expected, "capture_arrays_sha256": receipt["arrays_sha256"],
        "checkpoint_and_gradient_capture": receipt, "validation_ids_hash": ids_hash(context.ids(validation)),
        "historical_known_labels_consumed": len(prior_acquired), "label_access_audit": store.audit,
        "latent_blr_solves": len(setup["latent_blr_prior_precisions"]), "gradient_scenarios": len(grad_setup["scenarios"]),
        "analysis_wall_seconds": time.perf_counter() - started, **outputs_spec,
    }


def same_partition(ensemble, seed, pool_ids, labeled_ids, validation_ids):
    ids_by_key = {"pool_ids": pool_ids, "labeled_ids": labeled_ids, "validation_ids": validation_ids}
    for key, ids in ids_by_key.items():
        if ensemble[key].astype(str).tolist() != ids:
            raise RuntimeError(f"ensemble IDs differ from the ordered split: seed {seed} / {key}")


def run_ensemble(seed, source_round, capture_path, ensemble_path, setup):
    started = time.perf_counter()
    expected = common_binding(seed, source_round)
    record, assets = get_capture(ensemble_path, expected, (
        "labeled", "pool", "validation", "labeled_ids", "pool_ids", "validation_ids",
        "validation_truth", "predictions",
    ))
    _, base = get_capture(capture_path, expected, ("labeled", "pool", "validation", "validation_truth", "predictions"))
    if any(not np.array_equal(assets[name], base[name]) for name in ("labeled", "pool", "validation", "validation_truth")):
        raise RuntimeError("late ensemble replay would use a different L/U/validation state")
    partition = seq._partition(seed)
    l, u, v = (partition.iloc[base[key]].sample_id.astype(str).tolist() for key in ("labeled", "pool", "validation"))
    same_partition(assets, seed, u, l, v)
    members = record["members"]
    k = setup["ensemble"]["members"]
    predictions = assets["predictions"]
    if (
        predictions.shape != (k, len(u) + len(v), 6) or not np.isfinite(predictions).all()
        or len(members) != k or len(record["member_checkpoint_sha256"]) != k
        or len(set(record["member_checkpoint_sha256"])) != k
        or not record["deterministic_algorithms"] or not record["gpu_name"].startswith("NVIDIA A100")
        or record["validation_ids_hash"] != ids_hash(v) or record["ordered_validation_ids_hash"] != stable_hash(v)
        or record["member_checkpoint_sha256"][0] != expected["source_checkpoint_sha256"]
    ):
        raise RuntimeError("invalid K3 or source binding for the late ensemble diagnostic")
    for i, member in enumerate(members):
        checkpoint = record["member_checkpoint_sha256"][i]
        origins = {"a100_stage_b_hybrid_reuse"} if source_round == 15 else {"diagnostic_a100_fit"}
        if i == 0:
            origins = {"historical_random_cuda_anchor"}
        if (
            member["member"] != i or member["origin"] not in origins
            or member["reused"] != (i == 0 or source_round == 15)
            or member["training_seed"] != seed_config(seed, i)["seed"]
            or member["checkpoint_sha256"] != checkpoint or member["test_truth_access_count"]
            or member["initialization_seed"] != initialization_seed(seed, i)
            or member["train_ids_hash"] != expected["L_t_ids_hash"] or member["validation_ids_hash"] != ids_hash(v)
            or member["ordered_prediction_ids_hash"] != stable_hash(u + v)
            or member["prediction_sha256"] != array_hash(predictions[i])
        ):
            raise RuntimeError("a K3 member lacks exact same-state checkpoint or prediction evidence")
    if members[0]["checkpoint_state_hash"] != expected["source_checkpoint_state_hash"]:
        raise RuntimeError("ensemble member zero differs from the frozen Random checkpoint state")
    scales = np.array([expected["endpoint_scales"][name] for name in ("V1", "V2")])
    standardized = predictions[:, :, [1, 4]] / scales
    truth = assets["validation_truth"] / scales
    pool_factor, val_factor = np.split(ensemble_factors(standardized), [len(u)])
    noise = np.array(setup["ensemble"]["noise"])
    risk = posterior_ivr(pool_factor, pool_factor, BATCH, observation_noise=noise, risk_weights=RISK)
    qbc = qbc_scores(pool_factor, risk_weights=RISK)
    rng = np.random.default_rng(seed + setup["ensemble"]["epig_reference_seed_offset"])
    ref = np.sort(rng.choice(len(u), setup["ensemble"]["epig_reference_size"], replace=False))
    epig = gaussian_epig_scores(pool_factor, pool_factor[ref], observation_noise=noise)
    qbc_positions, epig_positions = (np.argsort(-scores, kind="stable")[:BATCH] for scores in (qbc, epig))
    summary = {
        "seed": seed, "source_round": source_round, "labels": len(l), "posterior": "empirical_ensemble_k3",
        **factor_record(pool_factor, noise, risk, risk), **_pool_cross_row(seed, pool_factor),
        "qbc_vs_ivr_singleton_spearman": _corr(qbc, risk["initial_scores"]),
        "epig_vs_ivr_singleton_spearman": _corr(epig, risk["initial_scores"]),
        "qbc_B32_overlap_IVR": len(set(qbc_positions) & set(risk["selected_candidate_positions"])),
        "epig_B32_overlap_IVR": len(set(epig_positions) & set(risk["selected_candidate_positions"])),
        "epig_reference_ids_hash": stable_hash([u[i] for i in ref]),
    }
    for key, positions in (("qbc", qbc_positions), ("epig", epig_positions)):
        alternate = posterior_ivr(
            pool_factor, pool_factor, BATCH, observation_noise=noise, risk_weights=RISK,
            selected_candidate_positions=positions,
        )["audit"]
        initial = alternate["initial_risk"]
        summary[f"{key}_B32_risk_reduction_fraction"] = 1 - alternate["final_risk"] / initial if initial else None
    dev, joint_dev = [], []
    groups = partition.iloc[base["validation"]].canonical_smiles.to_numpy()
    for name, mean in (("ensemble_k3_q50_mean", standardized[:, len(u):].mean(axis=0)),
                       ("main_q50_ensemble_k3_covariance", standardized[0, len(u):])):
        marginal, joint = _dev_checks(seed, name, mean, val_factor, truth, groups)
        dev.extend({"source_round": source_round, "labels": len(l), **r} for r in marginal)
        joint_dev.append({"source_round": source_round, "labels": len(l), **joint})
    return {
        "binding": expected, "ensemble_capture": record, "analysis_wall_seconds": time.perf_counter() - started,
        "ensemble_risk": [summary], "ensemble_selected": selections("ensemble_k3", "unit_noise", seed, source_round, risk, u),
        "ensemble_development_folds": dev, "ensemble_development_folds_joint": joint_dev,
    }


def cached_or_run(cache, binding, compute):
    if cache.exists():
        saved = seq._json(cache)
        if saved["inputs"] == binding:
            return saved["outputs"]
        raise RuntimeError(f"refusing to reuse an incompatible state cache: {cache}")
    result = compute()
    atomic_json(cache, {"inputs": binding, "outputs": result})
    return result


def save_tables(output, reports, groups):
    paths = {}
    for name in groups:
        rows = [row for state in reports for row in state[name]]
        for row in rows:
            for k, v in list(row.items()):
                if isinstance(v, (np.floating, float)) and not np.isfinite(v):
                    raise RuntimeError(f"nonfinite summary field in {name}: {k}")
        path = output / f"{name}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        paths[path.name] = sha256_file(path)
    return paths


def plot_summary(output, reports, ensemble):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    risk = pd.DataFrame(row for state in reports for row in state["risk"])
    dev = pd.DataFrame(row for state in reports for row in state["development_marginal"])
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    for scenario, label, color in (
        ("stage_a_raw_no_rms", "Gradient-IVR, fixed acquisition scale", "#216294"),
        ("rms_unit", "Gradient-IVR, RMS sensitivity", "#4f8b8b"),
        ("latent_precision_1", "Latent BLR", "#b66c35"),
    ):
        subset = risk[risk.scenario.eq(scenario)]
        for _, seed_curve in subset.groupby("seed"):
            curve = seed_curve.sort_values("labels")
            axes[0].plot(curve.labels, 100 * curve.risk_reduction_fraction, color=color, alpha=0.18)
        mean = subset.groupby("labels").risk_reduction_fraction.mean()
        axes[0].plot(mean.index, 100 * mean, color=color, marker="o", label=label)
        coverage = dev[dev.scenario.eq(scenario)].groupby(["labels", "endpoint"]).coverage80.mean()
        for endpoint, style in (("V1", "-"), ("V2", "--")):
            series = coverage.xs(endpoint, level="endpoint")
            axes[1].plot(series.index, 100 * series, color=color, linestyle=style, marker="o")
    if ensemble:
        rows = pd.DataFrame(row for state in ensemble for row in state["ensemble_risk"])
        mean = rows.groupby("labels").risk_reduction_fraction.mean()
        axes[0].plot(mean.index, 100 * mean, color="#735092", marker="o", label="Empirical ensemble K=3")
        rows_dev = pd.DataFrame(row for state in ensemble for row in state["ensemble_development_folds"])
        member_mean = rows_dev[rows_dev.model.eq("ensemble_k3_q50_mean")]
        for endpoint, style in (("V1", "-"), ("V2", "--")):
            series = member_mean[member_mean.endpoint.eq(endpoint)].groupby("labels").coverage80_unit_noise.mean()
            axes[1].plot(series.index, 100 * series, color="#735092", linestyle=style, marker="o")
    axes[0].set_title("Risk reduction within each posterior")
    axes[0].set_ylabel("Integrated latent risk reduced by B32 (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    axes[1].set_title("Nominal 80% reused-validation intervals")
    axes[1].set_ylabel("Empirical coverage (%)")
    axes[1].axhspan(75, 85, color="#E3E9EC", alpha=0.6, zorder=-1)
    axes[1].plot([], [], "-", color="#555555", label="V1")
    axes[1].plot([], [], "--", color="#555555", label="V2")
    axes[1].legend(frameon=False, fontsize=8, loc="best")
    for axis in axes:
        axis.set_xlabel("Historical Random labeled rows")
        axis.set_xticks(sorted(risk.labels.unique()))
        axis.grid(axis="y", color="#dbe0e3", linewidth=0.6)
        axis.spines[["right", "top"]].set_visible(False)
    path = output / "late_posteriors.png"
    figure.savefig(path, dpi=170)
    plt.close(figure)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("anchor-root", "capture-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--ensemble-root", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--round", type=int, choices=ROUNDS, action="append")
    args = parser.parse_args()
    if sha256_file(FROZEN) != FROZEN_SHA256:
        raise RuntimeError("late-state diagnostic design differs from its frozen configuration")
    setup = seq._json(FROZEN)
    rules = STUDY / setup["gradient_scenarios_source"]
    if sha256_file(rules) != setup["gradient_scenarios_sha256"] or setup["rounds"] != ROUNDS or setup["seeds"] != SEEDS:
        raise RuntimeError("gradient or state roster differs from the frozen diagnostic")
    if any(args.output.resolve().is_relative_to(root.resolve()) for root in (args.capture_root, args.anchor_root)):
        raise ValueError("diagnostic outputs need a separate directory from protected inputs")
    grad_setup = seq._json(rules)
    check_inputs()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "states"
    cache.mkdir(exist_ok=True)
    source_files = {
        name: sha256_file(STUDY / name) for name in (
            Path(__file__).name, "FROZEN_CONFIG.json", FROZEN.name, rules.name, "states.py", "posterior.py",
            "gradients.py", "ensemble_diagnostics.py", "gradient_qualification.py",
        )
    }
    core_reports, ensemble_reports, states = [], [], []
    with tempfile.TemporaryDirectory(prefix="numerical-al-v2-late-") as temporary:
        for seed in args.seed or SEEDS:
            for source_round in args.round or ROUNDS:
                capture_path = state_path(args.capture_root, seed, source_round)
                key = capture_path.name
                receipt_sha = sha256_file(capture_path / "receipt.json")
                input_sha = sha256_file(capture_path / "arrays.npz")
                binding = {"source_sha256": source_files, "capture_receipt_sha256": receipt_sha,
                           "capture_arrays_sha256": input_sha}
                core = cached_or_run(cache / f"{key}.json", binding, lambda: run_core(
                    seed, source_round, capture_path, args, setup, grad_setup, Path(temporary)
                ))
                core_reports.append(core)
                state = {"binding": core["binding"], "capture_receipt_sha256": receipt_sha,
                         "capture_arrays_sha256": input_sha, "ensemble_status": "NOT RUN_NO_MATCHED_K3_CAPTURE"}
                if args.ensemble_root is not None:
                    ensemble_path = state_path(args.ensemble_root, seed, source_round)
                    if (ensemble_path / "receipt.json").is_file():
                        ensemble_binding = {**binding, "ensemble_receipt_sha256": sha256_file(ensemble_path / "receipt.json"),
                                            "ensemble_arrays_sha256": sha256_file(ensemble_path / "arrays.npz")}
                        ensemble = cached_or_run(cache / f"{key}.ensemble.json", ensemble_binding, lambda: run_ensemble(
                            seed, source_round, capture_path, ensemble_path, setup
                        ))
                        ensemble_reports.append(ensemble)
                        state.update({"ensemble_status": "REPLAYED_MATCHED_K3", **ensemble_binding})
                states.append(state)
                print(f"late posterior analysis {key} gradient + latent BLR; {state['ensemble_status']}", flush=True)
    outputs = save_tables(args.output, core_reports, (
        "risk", "selected", "development_marginal", "development_joint", "development_folds", "development_folds_joint",
    ))
    if ensemble_reports:
        outputs.update(save_tables(args.output, ensemble_reports, (
            "ensemble_risk", "ensemble_selected", "ensemble_development_folds", "ensemble_development_folds_joint",
        )))
    figure = plot_summary(args.output, core_reports, ensemble_reports)
    outputs[figure.name] = sha256_file(figure)
    atomic_json(args.output / "receipt.json", {
        "qualification": setup["qualification"], "states": states, "source_sha256": source_files,
        "artifact_sha256": outputs, "core_analysis_seconds_computed": sum(s["analysis_wall_seconds"] for s in core_reports),
        "ensemble_analysis_seconds_computed": sum(s["analysis_wall_seconds"] for s in ensemble_reports),
        "latent_blr_solves": sum(s["latent_blr_solves"] for s in core_reports),
        "gradient_scenarios": sum(s["gradient_scenarios"] for s in core_reports),
        "new_qgeognn_fit_count": 0, "test_truth_accesses": 0, "unrevealed_candidate_label_accesses": 0,
        "run_boundary": "The receipt counts this CPU analysis. Any input ensemble fits are accounted independently.",
    })


if __name__ == "__main__":
    main()
