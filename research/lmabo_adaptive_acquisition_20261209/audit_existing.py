"""Rebuild Phase 0A tables from named archives of receipts and aggregate metrics."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median


SEEDS = (157, 887, 2357, 6101, 12203)
V3 = Path("studies/active_learning/numerical_al_v3_long_horizon_20261129/reports")
V4 = Path("studies/active_learning/numerical_al_v4_method_improvement_20261202")
OVERNIGHT = Path("research/llm_numerical_overnight_20261205")
TASK_B = OVERNIGHT / "results/task_b/L813"
TASK_C = OVERNIGHT / "results/task_c"
TASK_D = OVERNIGHT / "results/task_d/formal_L429_20261206"
REVISION = Path("research/llm_numerical_revision_stagewise_20261206")
SCIENTIFIC = REVISION / "results/a/five_seed_with_supplemental_2357"
REPORT_AUDIT = Path("research/purellm_protocol_value_audit_20261205")
NEW_RESULTS = Path("research/model_misspecification_scientific_al_20261207/results")
B32 = 32
AXES = {"EA_fraction", "V/ul", "Volume of loading solvent/ul"}
SPLITS = Path("studies/active_learning/qgeognn_v2_row_sequential_b32/splits")


def read_csv(root, path):
    with (root / path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(root, path):
    return json.loads((root / path).read_text(encoding="utf-8"))


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_csv(path, rows):
    columns = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def metric_index(rows, arm="arm", budget="budget"):
    result = {(int(row["seed"]), row[arm], int(row[budget])): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate seed/arm/budget in archive")
    return result


def aulc(values):
    return (sum(values) - (values[0] + values[-1]) / 2) / (len(values) - 1)


def record_pair(rows, state, cohort, seed, start, end, arms):
    s, n = ([rows[seed, arm, budget] for budget in range(start, end + 1, B32)] for arm in arms)
    if s[0]["checkpoint_sha256"] != n[0]["checkpoint_sha256"]:
        raise ValueError(f"{state} selected two different anchor checkpoints")
    left, right = [[float(row["combined_normalized_rmse"]) for row in arm] for arm in (s, n)]
    s_area, n_area = aulc(left), aulc(right)
    return {
        "state_id": state,
        "cohort": cohort,
        "seed": seed,
        "start_budget": start,
        "end_budget": end,
        "round_count": (end - start) // B32,
        "S_arm": arms[0],
        "N_arm": arms[1],
        "anchor_checkpoint_sha256": s[0]["checkpoint_sha256"],
        "start_nrmse": left[0],
        "one_step_gain_S": left[0] - left[1],
        "one_step_gain_N": right[0] - right[1],
        "S_aulc": s_area,
        "N_aulc": n_area,
        "delta_aulc_N_minus_S": n_area - s_area,
        "S_end_nrmse": left[-1],
        "N_end_nrmse": right[-1],
        "delta_end_nrmse_N_minus_S": right[-1] - left[-1],
        "S_end_V1_rmse_ml": s[-1]["V1_rmse"],
        "N_end_V1_rmse_ml": n[-1]["V1_rmse"],
        "S_end_V2_rmse_ml": s[-1]["V2_rmse"],
        "N_end_V2_rmse_ml": n[-1]["V2_rmse"],
        "hindsight_strategy": "N" if n_area < s_area else "S" if s_area < n_area else "TIE",
        "hindsight_aulc": min(s_area, n_area),
        "oracle_gain_vs_S": max(0, s_area - n_area),
        "oracle_gain_vs_N": max(0, n_area - s_area),
    }


def identify_scientific_429(root, seed, science, base):
    """Reconstruct S-origin sequential order from committed selected rows and label-free split."""
    split = read_csv(root, SPLITS / f"row_seed_{seed}.csv")
    partition = sorted(split, key=lambda row: int(row["canonical_index"]))
    labeled = [row["sample_id"] for row in partition if row["role"] == "l0"]
    pool = {row["sample_id"]: None for row in partition if row["role"] == "u0"}
    if (digest(labeled), digest(list(pool))) != (base["initial_ordered_L_sha256"], base["initial_ordered_U_sha256"]):
        raise ValueError(f"Initial ordered L/U mismatch for seed {seed}")
    for r in range(3):
        accepted = sorted(
            (row for row in science
             if int(row["seed"]) == seed and int(row["round"]) == r
             and row["arm"] == "B" and row["final_contains"] == "True"
             and row["stage"] == "SELECTION_COMMITTED"),
            key=lambda row: int(row["rank"]),
        )
        batch = [row["row_id"] for row in accepted]
        if r == 0 and digest(batch) != base["task_d_SC0_ordered_batch_sha256"]:
            raise ValueError(f"Task D round-zero selected order mismatch for seed {seed}")
        if len(batch) != B32 or len(set(batch)) != B32:
            raise ValueError(f"Incomplete Task D scientific batch for seed {seed}, round {r}")
        labeled.extend(batch)
        for row_id in batch:
            del pool[row_id]
    return digest(labeled), digest(list(pool))


def build_inventory(root, task_d, scientific, historic, v4, revision_b, newest):
    base_path = OVERNIGHT / "stagewise_anchor_evidence.json"
    base = {row["seed"]: row for row in read_json(root, base_path)["seeds"]}
    task_d_path = TASK_D / "frozen_contract_snapshot.json"
    task_d_contract = read_json(root, task_d_path)
    task_d_science = read_csv(root, TASK_D / "scientific_candidates.csv")
    historic_path = TASK_B.parent / "L813_execution_receipt.json"
    historic_contract = read_json(root, historic_path)
    c_results_by_seed = metric_index([
        row | {"budget": "365"} for row in read_csv(root, TASK_C / "task_c_curves.csv")
    ])
    scientific_path = REVISION / "results/a/final_L653/a_contract.json"
    scientific_contract = read_json(root, scientific_path)
    v4_receipts = V4 / "receipts/completed_v4"
    c_path = TASK_C / "evidence/run_contract.json"
    c_contract = read_json(root, c_path)
    b_path = REVISION / "results/b/request_pair_audit.json"
    b_receipt = read_json(root, b_path)
    if not b_receipt:
        raise ValueError("Missing B revision request pairing audit")
    inventory = []

    def add(cohort, seed, budget, origin, status, anchor, contract_path, contract, options, artifact, source):
        defaults = base[seed]
        scale = defaults["endpoint_scale_ml"]
        row = {
            "state_id": f"{cohort}-{seed}",
            "source_study": cohort,
            "seed": seed,
            "label_budget": budget,
            "source_strategy": origin,
            "evidence_status": status,
            "checkpoint_sha256": anchor["checkpoint_sha256"],
            "ordered_L_sha256": anchor.get("labeled_ids_hash", ""),
            "ordered_U_sha256": anchor.get("pool_ids_hash", ""),
            "initialization_seed": defaults["initialization_seed"],
            "initialization_sha256": defaults["initialization_state_sha256"],
            "training_rng_seed": defaults["fit_shuffle_seed"],
            "training_settings_source_sha256": defaults["training_config_sha256"],
            "historical_study_or_fit_contract_sha256": anchor.get("study_contract_sha256", ""),
            "training_contract_receipt": str(contract_path),
            "contract_receipt_file_sha256": sha256((root / contract_path).read_bytes()).hexdigest(),
            "physical_gpu_uuid": contract.get("physical_gpu_uuid", contract.get("gpu_uuid", "")),
            "package_versions_sha256": digest(contract["packages"]) if "packages" in contract else "",
            "scale_V1_ml": scale["V1"],
            "scale_V2_ml": scale["V2"],
            "observed_counterfactual_NRMSE": json.dumps(options, ensure_ascii=False, sort_keys=True),
            "continuation_artifacts": artifact,
            "state_receipt_or_evidence": str(source),
        }
        if budget == 333:
            expected = defaults["initial_L333_checkpoint_sha256"]
            if row["checkpoint_sha256"] != expected:
                raise ValueError(f"{cohort} has a different L333 checkpoint for {seed}")
        if anchor.get("target_scales", scale) != scale:
            raise ValueError("L333 endpoint scales changed")
        inventory.append(row)

    for seed in SEEDS:
        entry = base[seed]
        first_scientific = next(
            row for row in newest if row["study"] == "Task D" and row["arm"] == "B" and int(row["seed"]) == seed
        )
        entry["task_d_SC0_ordered_batch_sha256"] = first_scientific["B32_ordered_hash"]
        first = {
            "checkpoint_sha256": entry["initial_L333_checkpoint_sha256"],
            "labeled_ids_hash": entry["initial_ordered_L_sha256"],
            "pool_ids_hash": entry["initial_ordered_U_sha256"],
        }
        v4_a = v4_receipts / f"phase_A/rounds/common-current_ivr-{seed}/source.json"
        v4_d = v4_receipts / f"phase_D/rounds/common-purellm_replay-{seed}/source.json"
        receipts = [read_json(root, path) for path in (v4_a, v4_d)]
        state_keys = ("checkpoint_sha256", "labeled_ids_hash", "pool_ids_hash", "training", "context_hash", "target_scales")
        if any(receipts[0][key] != receipts[1][key] for key in state_keys):
            raise ValueError("V4 A/D source receipt mismatch")
        historical = entry["historical_purellm_A7_M2_with_external_repairs"]
        history_anchor = {
            "checkpoint_sha256": historical["checkpoint_sha256"],
            "labeled_ids_hash": historical["ordered_L_sha256"],
            "pool_ids_hash": historical["ordered_U_sha256"],
            "study_contract_sha256": historical["fit_contract_sha256"],
        }
        handoff_path = REVISION / (
            "results/a/recovery_2357_L653/handoff_seed2357.json" if seed == 2357
            else f"results/a/final_L653/handoffs/{seed}.json"
        )
        handoff = read_json(root, handoff_path)
        for arm in ("pure", "switch"):
            if handoff["checkpoint_sha256"] != scientific[seed, arm, 525]["checkpoint_sha256"]:
                raise ValueError("Scientific L525 handoff mismatch")
        for arm in ("handoff_ivr", "historical_replay", "handoff_random"):
            if history_anchor["checkpoint_sha256"] != historic[seed, arm, 525]["checkpoint_sha256"]:
                raise ValueError("Historical L525 handoff mismatch")

        def endpoints(index, arms, budget, range_start=None):
            budgets = [budget] if range_start is None else range(range_start, budget + 1, B32)
            return {arm: {str(b): index[seed, arm, b]["combined_normalized_rmse"] for b in budgets} for arm in arms}

        add("Task_D_L333", seed, 333, "shared initialization", "HISTORICAL_STRICT",
            first, task_d_path, task_d_contract,
            endpoints(task_d, ("A", "B", "C"), 429, 365),
            "Initial bundle provenance available, confirm current GPFS before fork", base_path)
        for name, arm in (("S", "B"), ("N", "A")):
            anchor = {"checkpoint_sha256": task_d[seed, arm, 429]["checkpoint_sha256"]}
            existing = {}
            if name == "S":
                original, carried = task_d[seed, arm, 429], scientific[seed, "pure", 429]
                if (original["checkpoint_sha256"] != carried["checkpoint_sha256"]
                        or abs(float(original["combined_normalized_rmse"]) - float(carried["combined_normalized_rmse"])) > 1e-12):
                    raise ValueError(f"Task D to Scientific continuation L429 mismatch for {seed}")
                anchor["labeled_ids_hash"], anchor["pool_ids_hash"] = identify_scientific_429(
                    root, seed, task_d_science, entry
                )
                existing = endpoints(scientific, ("pure",), 493, 461)
            add(f"Task_D_L429_{name}", seed, 429, name, "PHASE0B_ANCHOR_UNQUALIFIED", anchor,
                task_d_path, task_d_contract, existing,
                "GPFS checkpoint, order receipts, predictions and observations must pass live preflight",
                TASK_D / ("scientific_candidates.csv" if name == "S" else "per_round.csv"))
        actual_path = (REVISION / "results/a/recovery_2357_L653/a_contract.json" if seed == 2357 else scientific_path)
        actual_contract = read_json(root, actual_path) if seed == 2357 else scientific_contract
        add("Scientific_L525", seed, 525, "Scientific PureLLM", "HISTORICAL_STRICT",
            handoff, actual_path, actual_contract, endpoints(scientific, ("pure", "switch"), 653, 557),
            "11-file L525 handoff manifest; live GPFS verification pending", handoff_path)
        add("Historical_L525", seed, 525, "historical A7/M2", "HISTORICAL_STRICT_REPLAY",
            history_anchor, historic_path, historic_contract["status"],
            endpoints(historic, ("historical_replay", "handoff_ivr", "handoff_random"), 813, 557),
            "Historical archive provenance; live GPFS verification pending", base_path)
        v4_path = v4_receipts / "phase_D/contract.json"
        add("V4_L333", seed, 333, "shared initialization", "HISTORICAL_STRICT_REPLAY",
            receipts[1], v4_path, read_json(root, v4_path),
            endpoints(v4, tuple(f"common/{method}" for method in (
                "purellm_replay", "current_ivr", "core_set", "fixed_ivr", "facility_fixed"
            )), 365),
            "Production receipt set; predictor bytes and GPFS availability unverified", v4_d)
        for origin, arms in (("gradient_ivr32", ("current_ivr", "fixed_ivr", "facility_fixed")),
                             ("core_set32", ("core_set", "facility_fixed"))):
            v4_path = v4_receipts / "phase_B/contract.json"
            branch_dir = v4_receipts / "phase_B/rounds"
            files = [branch_dir / f"{origin}-{method}-{seed}/source.json" for method in arms]
            sources = [read_json(root, path) for path in files]
            if any({k: source[k] for k in state_keys} != {k: sources[0][k] for k in state_keys} for source in sources):
                raise ValueError("V4 L813 numerical arms are not matched")
            add(f"V4_L813_{origin}", seed, 813, origin, "HISTORICAL_STRICT_NUMERICAL",
                sources[0], v4_path, read_json(root, v4_path),
                {
                    method: {str(b): v4[seed, f"{origin}/{method}", b]["combined_normalized_rmse"]
                             for b in (845, 877, 909)} for method in arms
                },
                "Production receipt set; only numerical alternatives observed", files[0])
        c_results = {
            arm: {"365": c_results_by_seed[seed, arm, 365]["L365_NRMSE"]} for arm in "ABC"
        }
        c_state = read_json(root, TASK_C / f"evidence/qualification/seed_{seed}.json")
        if c_state["anchor_checkpoint_sha256"] != first["checkpoint_sha256"]:
            raise ValueError("Task C L333 qualification mismatch")
        add("Task_C_L333", seed, 333, "shared initialization", "HISTORICAL_STRICT_SUBSTITUTIONS",
            first, c_path, c_contract, c_results, "Scope is limited to matched single-row changes", TASK_C / "evidence/completed_fits.json")
        add("Revision_B_L333", seed, 333, "Task D L333", "HISTORICAL_STRICT_REVISIONS",
            first, task_d_path, task_d_contract, {
                arm: {"365": revision_b[seed, arm, 365]["combined_normalized_rmse"]} for arm in "ABCDEF"
            }, "A/B/C are Task D reused controls; D/E/F are revision fits or qualified no-change reuse", b_path)
    return inventory


def build_pairs(task_d, scientific, historic, v4):
    result = []
    # The first three Task D rounds form one starting-state policy comparison.
    # Later nodes in those arms are different states.
    designs = (
        (task_d, "Task_D_L333", 333, (1, 2, 3), ("B", "A"), "scientific"),
        (scientific, "Scientific_L525", 525, (1, 2, 4), ("pure", "switch"), "scientific"),
        (historic, "Historical_L525", 525, (1, 2, 4, 9), ("historical_replay", "handoff_ivr"), "replay"),
        (v4, "V4_L333", 333, (1,), ("common/purellm_replay", "common/current_ivr"), "replay"),
    )
    for index, cohort, start, windows, arms, science_version in designs:
        for count in windows:
            for seed in SEEDS:
                pair = record_pair(index, f"{cohort}-{seed}", cohort, seed, start, start + count * B32, arms)
                result.append(pair | {"scientific_arm_type": science_version})
    return result


def curves(index, cohort, arms, start, end):
    return [
        {"cohort": cohort, "seed": seed, "arm": arm, "budget": budget} | {
            field: index[seed, arm, budget].get(field, "")
            for field in ("combined_normalized_rmse", "V1_rmse", "V2_rmse", "V1_mae", "V2_mae", "V1_r2", "V2_r2",
                          "checkpoint_sha256", "fit_receipt_sha256", "new_fit", "training_seconds", "gradient_bank_seconds")
        }
        for seed in SEEDS for arm in arms for budget in range(start, end + 1, B32)
    ]


def pair_condition_metrics(pairs, sources):
    result = []
    for row in pairs:
        index = sources[row["cohort"]]
        seed, budget = row["seed"], row["end_budget"]
        for axis in sorted(AXES):
            for endpoint in ("V1", "V2"):
                left = index[seed, row["S_arm"], budget, axis, endpoint]
                right = index[seed, row["N_arm"], budget, axis, endpoint]
                s, n = (float(r["difference_mae_ml"]) if r["difference_mae_ml"] else None for r in (left, right))
                if left["strict_level_pairs"] != right["strict_level_pairs"]:
                    raise ValueError("Paired development support differs")
                result.append({
                    "state_id": row["state_id"], "end_budget": budget, "axis": axis, "endpoint": endpoint,
                    "strict_level_pairs": left["strict_level_pairs"], "S_difference_mae_ml": s,
                    "N_difference_mae_ml": n, "N_minus_S_difference_mae_ml": n - s if None not in (n, s) else None,
                })
    return result


def average_ranks(values):
    counts = Counter(values)
    starts = {}
    offset = 0
    for value, count in sorted(counts.items()):
        starts[value] = offset + (count + 1) / 2
        offset += count
    return [starts[value] for value in values]


def correlation(x, y):
    mean_x, mean_y = mean(x), mean(y)
    dx, dy = [value - mean_x for value in x], [value - mean_y for value in y]
    norm = (sum(value * value for value in dx) * sum(value * value for value in dy)) ** 0.5
    return None if norm == 0 else sum(a * b for a, b in zip(dx, dy)) / norm


def sign(value):
    return (value > 0) - (value < 0)


def loso(x, y, seeds):
    """Exploratory univariate OLS trained without the held seed, compared with train-only constants."""
    result = []
    for i, seed in enumerate(seeds):
        training = [j for j, other in enumerate(seeds) if seed != other]
        x_mean = mean(x[j] for j in training)
        y_mean = mean(y[j] for j in training)
        variance = sum((x[j] - x_mean) ** 2 for j in training)
        if not variance:
            result.append(None)
            continue
        slope = sum((x[j] - x_mean) * (y[j] - y_mean) for j in training) / variance
        result.append((y_mean + slope * (x[i] - x_mean), y_mean))
    return result


def replay_receipts(root, metrics):
    output = []
    rounds = V4 / "receipts/completed_v4/phase_D/rounds"
    for seed in SEEDS:
        route = rounds / f"common-purellm_replay-{seed}"
        before_fit = route / "round_00/fit_receipt.json"
        after_fit = route / "round_01/fit_receipt.json"
        selected = route / "round_00/selection_receipt.json"
        before = read_json(root, before_fit)
        after = read_json(root, after_fit)
        selection = read_json(root, selected)
        reveal = read_json(root, route / "round_00/reveal_receipt.json")
        selected_digest = sha256((root / selected).read_bytes()).hexdigest()
        fit_digest = sha256((root / before_fit).read_bytes()).hexdigest()
        batch = selection["outgoing_ids"]
        report = metrics[seed, "common/purellm_replay", 365]
        if (fit_digest != selection["fit_receipt_sha256"]
                or selected_digest != reveal["selection_receipt_sha256"]
                or len(batch) != B32 or len(set(batch)) != B32
                or digest(batch) != reveal["selected_ids_ordered_hash"]
                or reveal["label_access"]["requested_rows"] != B32
                or not reveal["label_access"]["acquisitions_frozen"]
                or after["fit"]["checkpoint_sha256"] != report["checkpoint_sha256"]
                or abs(after["validation"]["combined_normalized_rmse"] - float(report["combined_normalized_rmse"])) > 1e-12
                or any(r["test_truth_access_count"] != 0 for r in (before, selection, reveal, after))):
            raise ValueError(f"V4 Phase D frozen selection/reveal/fit receipts do not match for seed {seed}")
        output.append({"seed": seed, "anchor_fit_receipt_sha256": fit_digest,
                       "selection_receipt_sha256": selected_digest, "ordered_B32_sha256": digest(batch),
                       "postfit_receipt_sha256": sha256((root / after_fit).read_bytes()).hexdigest()})
    return output


def feature_audit(root, sources, pairs):
    raw = {(row["study"], int(row["seed"]), row["arm"]): row for row in sources}
    task_d = metric_index(read_csv(root, TASK_D / "per_round.csv"))
    geometry = metric_index(read_csv(root, REPORT_AUDIT / "l333_metrics.csv"), arm="method", budget="active_labels")
    diagnostic_hashes = {row["seed"]: row["ordered_batch_sha256"]
                         for row in read_json(root, REPORT_AUDIT / "l333_provenance.json")["seeds"]}
    condition = {
        (int(r["seed"]), r["arm"], int(r["budget"]), r["axis"]): r for r in
        read_csv(root, TASK_D / "batch_condition_pairs.csv")
    }
    metrics = (
        "full_current_u_gain", "relative_current_u_gain", "latent_mean_reduction_fraction",
        "latent_max_reduction_fraction", "chemical_mean_reduction_fraction", "new_batch_molecules",
        "batch_ea_levels", "batch_load_volume_levels",
    )
    observations = []
    for row in pairs:
        if row["round_count"] != 1 or row["cohort"] not in {"Task_D_L333", "Historical_L525", "V4_L333", "Scientific_L525"}:
            continue
        cohort, seed = row["cohort"], row["seed"]
        start = row["start_budget"]
        study, s, n = {
            "Task_D_L333": ("Task D", "B", "A"),
            "Historical_L525": ("Historical Stagewise", "historical_replay", "handoff_ivr"),
            "V4_L333": ("V4 common", "purellm_replay", "current_ivr"),
            "Scientific_L525": ("Scientific Stagewise", "pure", "switch"),
        }[cohort]
        a, b = raw[study, seed, n], raw[study, seed, s]
        target = row["delta_aulc_N_minus_S"]

        def diff(field):
            return float(a[field]) - float(b[field]) if a[field] and b[field] else None

        def add(feature, tier, value):
            observations.append({
                "cohort": cohort, "seed": seed, "start_budget": start, "feature": feature,
                "availability": tier, "value": value, "delta_aulc_N_minus_S": target,
                "anchor_nrmse_diagnostic_only": row["start_nrmse"],
                "observed_winner": row["hindsight_strategy"],
            })

        for field in metrics:
            add(f"N_minus_S_{field}", "FULL_PROPOSAL", diff(field))
        add("remaining_rounds_to_L1485", "LIGHT", (1485 - start) // B32)
        add("anchor_development_NRMSE", "DEVELOPMENT_DIAGNOSTIC_ONLY", row["start_nrmse"])
        if cohort == "Task_D_L333":
            add("anchor_development_normalized_V2_minus_V1", "DEVELOPMENT_DIAGNOSTIC_ONLY",
                float(task_d[seed, n, start]["V2_rmse"]) / row["scale_V2_ml"]
                - float(task_d[seed, n, start]["V1_rmse"]) / row["scale_V1_ml"])
        for axis in sorted(AXES):
            c = condition.get((seed, n, start, axis)) if cohort == "Task_D_L333" else None
            d = condition.get((seed, s, start, axis)) if cohort == "Task_D_L333" else None
            for feature in ("batch_to_L_pairs", "batch_internal_pairs"):
                add(f"N_minus_S_{axis}_{feature}", "FULL_PROPOSAL",
                    int(c[feature]) - int(d[feature]) if c and d else None)
        diagnostic_features = (
            "gradient_ivr_singleton_mean_percentile", "high_V1_q50_selected_rows", "high_V2_q50_selected_rows",
            "latent_p95_reduction_fraction", "latent_p99_reduction_fraction",
        )
        if cohort == "V4_L333":
            archive_n, archive_s = "gradient_ivr32", "purellm_old"
            if (diagnostic_hashes[seed][archive_n], diagnostic_hashes[seed][archive_s]) != (
                a["B32_ordered_hash"], b["B32_ordered_hash"]
            ):
                raise ValueError("L333 diagnostic proposals differ from replayed B32")
            ga, gb = geometry[seed, archive_n, 333], geometry[seed, archive_s, 333]
            for field in diagnostic_features:
                add(f"N_minus_S_{field}", "FULL_PROPOSAL", float(ga[field]) - float(gb[field]))
            for field in ("latent_p95_before", "latent_p99_before"):
                if ga[field] != gb[field]:
                    raise ValueError("Shared L333 latent reference mismatch")
                add(field, "LIGHT_IF_ALREADY_AVAILABLE", float(ga[field]))
        else:
            for field in diagnostic_features:
                add(f"N_minus_S_{field}", "FULL_PROPOSAL", None)
            for field in ("latent_p95_before", "latent_p99_before"):
                add(field, "LIGHT_IF_ALREADY_AVAILABLE", None)
        for feature, tier in (
            ("CW_or_gradient_coverage", "NUMERICAL_EVIDENCE"),
            ("predecision_high_V1_V2_prediction_coverage", "LIGHT_IF_ALREADY_AVAILABLE"),
            ("prior_batch_prequential_feedback_signed_by_endpoint", "LIGHT"),
            ("predecision_scientific_hypothesis_status", "LIGHT"),
        ):
            add(feature, tier, None)

    summaries, held_out = [], []
    groups = {(r["cohort"], r["feature"]) for r in observations}
    for cohort, feature in sorted(groups):
        all_rows = [r for r in observations if r["cohort"] == cohort and r["feature"] == feature]
        observed = [r for r in all_rows if r["value"] is not None]
        summary = {"cohort": cohort, "feature": feature, "availability": all_rows[0]["availability"],
                   "n_expected": len(all_rows), "n_observed": len(observed)}
        if len(observed) < 3:
            summaries.append(summary)
            continue
        x = [r["value"] for r in observed]
        y = [r["delta_aulc_N_minus_S"] for r in observed]
        anchor = [r["anchor_nrmse_diagnostic_only"] for r in observed]
        seeds = [r["seed"] for r in observed]
        predictions = loso(x, y, seeds)
        available = []
        for row, predicted in zip(observed, predictions):
            if predicted is None:
                continue
            chooser = "N" if predicted[0] < 0 else "S"
            constant = "N" if predicted[1] < 0 else "S"
            item = {"cohort": cohort, "feature": feature, "held_out_seed": row["seed"],
                    "predicted_delta": predicted[0], "training_mean_baseline_delta": predicted[1],
                    "real_delta": row["delta_aulc_N_minus_S"], "predicted_strategy": chooser,
                    "baseline_strategy": constant, "hindsight_strategy": row["observed_winner"]}
            available.append(item)
        held_out.extend(available)
        if feature in ("N_minus_S_full_current_u_gain", "N_minus_S_relative_current_u_gain"):
            direction = [sign(proxy) == -sign(actual) for proxy, actual in zip(x, y) if sign(proxy) and sign(actual)]
            summary.update({"gain_sign_agreement": sum(direction), "gain_sign_evaluable": len(direction),
                            "gain_sign_counterexample_seeds": " ".join(
                                str(seed) for seed, proxy, actual in zip(seeds, x, y)
                                if sign(proxy) and sign(actual) and sign(proxy) == sign(actual))})
        summary.update({
            "spearman_with_delta": correlation(average_ranks(x), average_ranks(y)),
            "spearman_with_anchor_development_difficulty": correlation(average_ranks(x), average_ranks(anchor)),
            "budget_varies_within_cohort": False,
            "LOSO_evaluable": len(available),
            "LOSO_correct": sum(r["predicted_strategy"] == r["hindsight_strategy"] for r in available),
            "LOSO_train_mean_correct": sum(r["baseline_strategy"] == r["hindsight_strategy"] for r in available),
        })
        summaries.append(summary)
    return observations, summaries, held_out


def verify_v3(root):
    report = V3 / "sealed_L1485"
    index = metric_index(read_csv(root, report / "per_round.csv"), arm="method", budget="active_labels")
    stages = read_csv(root, report / "stage_aulc.csv")
    paired = read_csv(root, report / "paired_vs_hybrid.csv")
    batches = read_csv(root, report / "batches.csv")
    if len(index) != 6 * len(SEEDS) * 37 or len(stages) != 180 or len(paired) != 150:
        raise ValueError("V3 trajectory or comparison coverage changed")
    areas = {}
    for r in stages:
        key = int(r["seed"]), r["method"], int(r["from_labels"]), int(r["to_labels"])
        seed, method, start, end = key
        value = aulc([float(index[seed, method, b]["combined_normalized_rmse"]) for b in range(start, end + 1, B32)])
        if abs(value - float(r["normalized_aulc"])) > 1e-10:
            raise ValueError(f"V3 AULC mismatch for {key}")
        areas[key] = value
    for r in paired:
        seed, method, start, end = int(r["seed"]), r["method"], int(r["from_labels"]), int(r["to_labels"])
        if abs(float(r["delta_aulc_vs_hybrid"]) - (areas[seed, method, start, end] - areas[seed, "hybrid", start, end])) > 1e-10:
            raise ValueError("V3 paired delta mismatch")
    for r in batches:
        selected = json.loads(r["outgoing_ids"])
        if len(selected) != B32 or len(set(selected)) != B32 or not r["selection_receipt_sha256"]:
            raise ValueError("V3 B32 metadata invalid")
    terminals = []
    for seed in SEEDS:
        for method in sorted({method for _, method, _ in index}):
            p = V3 / f"evidence/terminal_L1485/{method}-{seed}.json"
            receipt = read_json(root, p)
            expected = index[seed, method, 1485]
            receipt_digest = sha256((root / p).read_bytes()).hexdigest()
            if ((receipt["method"], receipt["seed"], receipt["active_labels"], receipt["test_truth_access_count"])
                    != (method, seed, 1485, 0)
                    or receipt_digest != expected["fit_receipt_sha256"]
                    or receipt["fit"]["checkpoint_sha256"] != expected["checkpoint_sha256"]):
                raise ValueError(f"Unbound V3 terminal receipt: {method}/{seed}")
            terminals.append({"method": method, "seed": seed, "file_sha256": receipt_digest})
    volatility = {}
    for count in (1, 2, 4):
        values = [
            abs(float(index[seed, "gradient_ivr32", b + B32 * count]["combined_normalized_rmse"])
                - float(index[seed, "gradient_ivr32", b]["combined_normalized_rmse"]))
            for seed in SEEDS for b in range(429, 653 - B32 * count + 1, B32)
        ]
        volatility[str(count)] = {"median_abs_change": median(values), "observations": len(values)}
    return {
        "model_nodes": len(index),
        "stage_aulcs_verified": len(stages),
        "paired_vs_hybrid_verified": len(paired),
        "B32_selection_receipts_indexed": len(batches),
        "terminal_receipts": terminals,
        "full_window_means": {method: mean(v for (_, m, a, b), v in areas.items() if (m, a, b) == (method, 333, 1485))
                              for method in sorted({m for _, m, _ in index})},
        "early_mid_current_u_V3_development_volatility": volatility,
    }


def numerical_diagnostic(v4):
    pairs = []
    for end in (365, 397, 461, 525):
        for seed in SEEDS:
            row = record_pair(v4, f"V4_L333-{seed}", "V4_L333", seed, 333, end,
                              ("common/core_set", "common/current_ivr"))
            pairs.append({
                "seed": seed, "start_budget": 333, "end_budget": end,
                "Core_set_aulc": row["S_aulc"], "Current_U_IVR_aulc": row["N_aulc"],
                "delta_IVR_minus_Core_set": row["delta_aulc_N_minus_S"],
                "oracle_gain_vs_IVR": row["oracle_gain_vs_N"],
                "oracle_gain_vs_Core_set": row["oracle_gain_vs_S"],
            })
    return pairs


def summarize_pairs(rows):
    result = []
    for cohort, start, end in sorted({(r["cohort"], r["start_budget"], r["end_budget"]) for r in rows}):
        group = [r for r in rows if (r["cohort"], r["start_budget"], r["end_budget"]) == (cohort, start, end)]
        result.append({
            "cohort": cohort, "start_budget": start, "end_budget": end, "seed_n": len(group),
            "N_aulc_wins": sum(r["hindsight_strategy"] == "N" for r in group),
            "S_aulc_wins": sum(r["hindsight_strategy"] == "S" for r in group),
            "N_end_nrmse_wins": sum(r["N_end_nrmse"] < r["S_end_nrmse"] for r in group),
        } | {f"mean_{field}": mean(r[field] for r in group) for field in (
            "N_aulc", "S_aulc", "delta_aulc_N_minus_S", "N_end_nrmse", "S_end_nrmse",
            "delta_end_nrmse_N_minus_S", "hindsight_aulc", "oracle_gain_vs_S", "oracle_gain_vs_N",
        )})
    return result


def apply_gpfs_admission(inventory, report):
    states = {(row["seed"], row["origin"]): row for row in report["states"]}
    for row in inventory:
        study = row["source_study"]
        if study not in ("Task_D_L429_S", "Task_D_L429_N"):
            continue
        origin = study[-1]
        verified = states[int(row["seed"]), origin]
        record = verified["task_d_fit_nodes"]["429"]
        if verified["archive_status"] != "VERIFIED" or row["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise ValueError("live L429 archive and published checkpoint differ")
        row.update(evidence_status="PHASE0B_ARCHIVE_VERIFIED_EXPLORATORY",
                   ordered_L_sha256=record["ordered_l_sha256"], ordered_U_sha256=record["ordered_u_sha256"],
                   continuation_artifacts=("A1 S prefix verified" if origin == "S" else
                                           "V3 N prefix shares exact L429 state, V4 reproduction available"),
                   state_receipt_or_evidence="gpfs_admission_20261211.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--newer-repo-root", type=Path, help="Worktree holding the newest committed mechanism results")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--gpfs-admission", type=Path, default=Path(__file__).with_name("gpfs_admission_20261211.json"))
    args = parser.parse_args()
    root, output = args.repo_root, args.output
    output.mkdir(parents=True, exist_ok=True)
    tables = output / "evidence"
    tables.mkdir(exist_ok=True)
    historic = metric_index(read_csv(root, TASK_B / "per_round.csv"), arm="method")
    task_d = metric_index(read_csv(root, TASK_D / "per_round.csv"))
    scientific = metric_index(read_csv(root, SCIENTIFIC / "a_per_round.csv"))
    v4 = metric_index([
        r | {"arm": f'{r["origin"]}/{r["method"]}'} for r in read_csv(root, V4 / "results/per_round.csv")
    ])
    revision_b = metric_index(read_csv(root, REVISION / "results/b/per_seed.csv"))
    newest = read_csv(args.newer_repo_root or root, NEW_RESULTS / "common_state_retrains.csv")
    inventory = build_inventory(root, task_d, scientific, historic, v4, revision_b, newest)
    if args.gpfs_admission.is_file():
        apply_gpfs_admission(inventory, json.loads(args.gpfs_admission.read_text()))
    states = {r["state_id"]: r for r in inventory}
    pairs = build_pairs(task_d, scientific, historic, v4)
    for pair in pairs:
        anchor = states[pair["state_id"]]
        for field in ("scale_V1_ml", "scale_V2_ml"):
            pair[field] = anchor[field]
    observed, associations, held_out = feature_audit(root, newest, pairs)
    write_csv(output / "common_state_inventory.csv", inventory)
    write_csv(tables / "v4_phase_d_receipts.csv", replay_receipts(root, v4))
    write_csv(tables / "paired_local_outcomes.csv", pairs)
    write_csv(tables / "local_oracle_summary.csv", summarize_pairs(pairs))
    write_csv(tables / "feature_values.csv", observed)
    write_csv(tables / "feature_associations.csv", associations)
    write_csv(tables / "feature_loso.csv", held_out)
    sources = {}
    for cohort, path, key_field in (
        ("Task_D_L333", TASK_D / "condition_response.csv", "arm"),
        ("Scientific_L525", SCIENTIFIC / "a_condition_response.csv", "arm"),
        ("Historical_L525", TASK_B / "condition_response.csv", "method"),
        ("V4_L333", V4 / "results/validation_local_response.csv", "method"),
    ):
        sources[cohort] = {
            (int(r["seed"]), r[key_field] if cohort != "V4_L333" else f'{r["origin"]}/{r[key_field]}',
             int(r["budget"]), r["axis"], r["endpoint"]): r
            for r in read_csv(root, path) if cohort != "V4_L333" or r["origin"] == "common"
        }
    write_csv(tables / "paired_condition_response.csv", pair_condition_metrics(pairs, sources))
    write_csv(tables / "learning_curve_nodes.csv",
              curves(task_d, "Task_D_L333", ("A", "B", "C"), 333, 429)
              + curves(scientific, "Scientific_L525", ("pure", "switch"), 525, 653)
              + curves(historic, "Historical_L525", ("historical_replay", "handoff_ivr", "handoff_random", "current_ivr"), 525, 813)
              + curves(v4, "V4_L333", ("common/purellm_replay", "common/current_ivr"), 333, 365))
    write_csv(tables / "revision_B_measured.csv", list(revision_b.values()))
    write_csv(tables / "task_C_measured.csv", read_csv(root, TASK_C / "task_c_curves.csv"))
    write_csv(tables / "numerical_only_v4_diagnostic.csv", numerical_diagnostic(v4))
    (tables / "v3_integrity.json").write_text(json.dumps(verify_v3(root), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
