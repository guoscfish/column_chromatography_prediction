"""Review sealed Phase A/B/D results without touching the remote runner."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

STUDY = Path(__file__).resolve().parent
CONFIG_PATH = STUDY / "FROZEN_CONFIG.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
SEEDS = CONFIG["seeds"]
BATCH = CONFIG["batch_size"]
SCORE = "combined_normalized_rmse"
ANCHOR_FIELDS = ("source_receipt_sha256", "checkpoint_sha256", "checkpoint_state_hash", "labeled_ids_hash",
                 "pool_ids_hash", "context_hash", "target_scales", "training")
PHASES = ("A", "B", "D")
COMPARISONS = {
    "A": (("common", "fixed_ivr", "current_ivr"), ("common", "facility_fixed", "core_set")),
    "B": (("gradient_ivr32", "fixed_ivr", "current_ivr"),
          ("gradient_ivr32", "facility_fixed", "current_ivr"),
          ("core_set32", "facility_fixed", "core_set")),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text()) if path.is_file() else None


def csv_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def phase_status(run, phase):
    root = run / f"phase_{phase}"
    status, complete, contract = (load(root / name) for name in ("status.json", "complete.json", "contract.json"))
    if status is None:
        if complete is not None:
            raise ValueError(f"Phase {phase}: completion receipt without status")
        return {"status": "QUEUED_OR_UNAVAILABLE", "main_fits": 0}, contract, None
    progress = sum(row["main_fits"] for row in status["progress"].values())
    row = {"status": status["status"], "main_fits": progress, "expected_main_fits": status["expected_main_fits"],
           "utc": status["utc"], "gpu_uuid": status["gpu_uuid"], "failures": status["failures"],
           "status_sha256": digest(root / "status.json"), "completion_verified": False}
    if contract is not None:
        row["contract_sha256"] = digest(root / "contract.json")
    if complete is None:
        return row, contract, None
    if (contract is None or status["status"] != "COMPLETE"
            or complete["contract_sha256"] != digest(root / "contract.json")
            or complete["completed_main_fits"] != progress
            or complete["test_truth_access_count"] or contract["test_truth_access_count"]
            or contract["phase"] != phase or contract["seeds"] != SEEDS
            or contract["physical_gpu_uuid"] != status["gpu_uuid"]
            or contract["expected_main_fits"] != status["expected_main_fits"]
            or progress != status["expected_main_fits"] or status["failures"]):
        raise ValueError(f"Phase {phase}: phase status and completion receipt disagree")
    row.update(completion_verified=True, completion_sha256=digest(root / "complete.json"))
    return row, contract, complete


def sealed_paths(run, phase, contract, complete, round_rows):
    """Return complete, ordered development trajectories keyed by exact branch."""
    start, end = contract["start_budget"], contract["terminal_budget"]
    budgets = list(range(start, end + 1, BATCH))
    if (start, end) != (CONFIG[f"phase_{phase.lower()}"]["start"], CONFIG[f"phase_{phase.lower()}"]["end"]):
        raise ValueError(f"Phase {phase}: budgets differ from the registered contract")
    expected = {f"{origin}-{method}-{seed}": (origin, method, seed)
                for origin, methods in contract["arms"].items() for method in methods for seed in SEEDS}
    terminal_receipts = complete["terminal_fit_receipts"]
    if set(terminal_receipts) != set(expected):
        raise ValueError(f"Phase {phase}: wrong completed routes")
    paths = {key: [] for key in expected.values()}
    for row in round_rows:
        if row["phase"] != phase:
            continue
        key = row["origin"], row["method"], int(row["seed"])
        if key not in paths or row["gpu_uuid"] != contract["physical_gpu_uuid"]:
            raise ValueError(f"Phase {phase}: unregistered route or physical GPU")
        paths[key].append(row)
    for key, rows in paths.items():
        rows.sort(key=lambda r: int(r["budget"]))
        if [int(r["budget"]) for r in rows] != budgets:
            raise ValueError(f"Phase {phase}: missing or duplicated rows for {key}")
        if any(not math.isfinite(float(r[SCORE])) or float(r[SCORE]) < 0 for r in rows):
            raise ValueError(f"Phase {phase}: invalid development metric for {key}")
        origin, method, seed = key
        route = f"{origin}-{method}-{seed}"
        if rows[-1]["fit_receipt_sha256"] != terminal_receipts[route]:
            raise ValueError(f"Phase {phase}: terminal fit receipt mismatch for {key}")
        anchor = load(run / f"phase_{phase}" / "rounds" / route / "source.json")
        if (anchor is None or anchor["checkpoint_sha256"] != rows[0]["checkpoint_sha256"]
                or anchor["test_truth_access_count"] or anchor["active_labels"] != start
                or (anchor["source_origin"], anchor["method"], anchor["seed"]) != key):
            raise ValueError(f"Phase {phase}: missing or mismatched same-state source for {key}")
        rows[0]["source_binding"] = {field: anchor[field] for field in ANCHOR_FIELDS}
    return paths


def comparison(phase, origin, method, control, paths, reference_paths, local_rows):
    per_seed = []
    control_phase = "A" if phase == "D" else phase
    end_budget = int(paths[origin, method, SEEDS[0]][-1]["budget"])

    def aulc(scores):
        return (sum(scores) - (scores[0] + scores[-1]) / 2) / (len(scores) - 1)

    for seed in SEEDS:
        left, all_right = paths[origin, method, seed], reference_paths[origin, control, seed]
        right = [r for r in all_right if int(r["budget"]) <= end_budget]
        if ([r["budget"] for r in left] != [r["budget"] for r in right]
                or left[0]["source_binding"] != right[0]["source_binding"]
                or left[0]["gpu_uuid"] != right[0]["gpu_uuid"]):
            raise ValueError(f"Phase {phase}: {method} and {control} lack common device, budget or checkpoint")
        x, y = ([float(r[SCORE]) for r in rows] for rows in (left, right))

        def local(arm_phase, arm):
            result = {}
            for row in local_rows:
                if (row["phase"] == arm_phase and row["origin"] == origin and row["method"] == arm
                        and int(row["seed"]) == seed and int(row["budget"]) == end_budget
                        and int(row["strict_level_pairs"]) > 0):
                    key = row["axis"], row["endpoint"]
                    if key in result or row["gpu_uuid"] != left[0]["gpu_uuid"]:
                        raise ValueError(f"Phase {phase}: duplicate or inconsistent local response")
                    result[key] = (int(row["strict_level_pairs"]), float(row["difference_mae_ml"]))
            return result

        local_left, local_right = local(phase, method), local(control_phase, control)
        if local_left.keys() != local_right.keys() or any(local_left[k][0] != local_right[k][0] for k in local_left):
            raise ValueError(f"Phase {phase}: different local-response evaluation supports")
        pair = {"seed": seed, "start_nrmse": x[0], "end_nrmse": x[-1], "control_end_nrmse": y[-1],
                "aulc": aulc(x), "control_aulc": aulc(y), "end_nrmse_relative_delta": x[-1] / y[-1] - 1 if y[-1] else None,
                "local_terminal": [{"axis": axis, "endpoint": endpoint, "pairs": n, "mae": mae,
                                    "control_mae": local_right[axis, endpoint][1]}
                                   for (axis, endpoint), (n, mae) in sorted(local_left.items())]}
        for endpoint in ("V1", "V2"):
            column = f"{endpoint}_rmse"
            if not left[-1].get(column) or not right[-1].get(column):
                raise ValueError(f"Phase {phase}: missing {endpoint} development RMSE")
            pair[f"{endpoint}_terminal_rmse_delta"] = float(left[-1][column]) - float(right[-1][column])
        for name, rows in (("standalone_seconds", left), ("control_standalone_seconds", right)):
            seconds = [float(r["standalone_pipeline_seconds"]) for r in rows
                       if r.get("standalone_pipeline_seconds") and math.isfinite(float(r["standalone_pipeline_seconds"]))]
            pair[name] = sum(seconds) if len(seconds) == len(rows) and phase != "D" else None
        per_seed.append(pair)
    nrmse_delta = [r["end_nrmse_relative_delta"] for r in per_seed]
    aulc_control = mean(r["control_aulc"] for r in per_seed)
    times_valid = all(r["standalone_seconds"] is not None for r in per_seed)
    ref_seconds = sum(r["control_standalone_seconds"] for r in per_seed) if times_valid else 0
    local_per_axis = {}
    for row in per_seed:
        for cell in row["local_terminal"]:
            local_per_axis.setdefault((cell["axis"], cell["endpoint"]), []).append(cell)
    local_changes = []
    for (axis, endpoint), cells in sorted(local_per_axis.items()):
        ref = mean(r["control_mae"] for r in cells)
        local_changes.append({"axis": axis, "endpoint": endpoint, "seeds": len(cells),
                              "relative_mae_delta": mean(r["mae"] for r in cells) / ref - 1 if ref else None})
    return {
        "phase": phase, "origin": origin, "method": method, "control": control, "control_phase": control_phase,
        "end_budget": end_budget, "per_seed": per_seed,
        "mean_aulc_relative_improvement": 1 - mean(r["aulc"] for r in per_seed) / aulc_control if aulc_control else None,
        "seed_aulc_wins": sum(r["aulc"] < r["control_aulc"] for r in per_seed),
        "mean_end_nrmse_relative_delta": (mean(r["end_nrmse"] for r in per_seed) /
                                          mean(r["control_end_nrmse"] for r in per_seed) - 1
                                          if all(x is not None for x in nrmse_delta) else None),
        "worst_seed_end_nrmse_relative_delta": max(nrmse_delta) if all(x is not None for x in nrmse_delta) else None,
        "standalone_pipeline_savings": 1 - sum(r["standalone_seconds"] for r in per_seed) / ref_seconds
        if ref_seconds else None,
        "local_terminal_changes": local_changes,
    }


def review(run, analysis):
    phase_records = {phase: phase_status(run, phase) for phase in PHASES}
    pending = {phase: details for phase, (details, _, _) in phase_records.items()}
    round_rows = csv_rows(analysis / "per_round.csv")
    local_rows = csv_rows(analysis / "validation_local_response.csv")
    sealed = {}
    for phase, (_, contract, complete) in phase_records.items():
        if complete and any(row["phase"] == phase for row in round_rows):
            sealed[phase] = sealed_paths(run, phase, contract, complete, round_rows)
    comparisons = [
        comparison(phase, origin, method, control, sealed[phase], sealed[phase], local_rows)
        for phase, pairs in COMPARISONS.items() if phase in sealed
        for origin, method, control in pairs
    ]
    if {"D", "A"} <= sealed.keys():
        comparisons.extend(comparison("D", "common", "purellm_replay", arm, sealed["D"], sealed["A"], local_rows)
                           for arm in ("current_ivr", "core_set", "fixed_ivr", "facility_fixed"))
    return {"phases": pending, "reviewable_phases": list(sealed), "comparisons": comparisons,
            "joint_review_ready": set(sealed) == set(PHASES), "phase_c": "HOLD", "phase_e": "HOLD",
            "frozen_config_sha256": digest(CONFIG_PATH), "frozen_advance_thresholds": CONFIG["decision"],
            "model_training": 0, "label_reveal": 0, "paid_llm_calls": 0, "test_truth_access": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-snapshot", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(args.run_snapshot, args.analysis)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
