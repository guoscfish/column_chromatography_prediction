"""Collect the frozen L333→365 revision comparisons without reading labels."""

import argparse
import csv
from decimal import Decimal
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import mean

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import file_digest, read


SEEDS = (157, 887, 2357, 6101, 12203)
ARMS = ("A", "B", "C", "D", "E", "F")
METRIC = "combined_normalized_rmse"
METRICS = (METRIC, "V1_rmse", "V2_rmse")
CONTRASTS = (("F", "B"), ("F", "D"), ("F", "E"), ("F", "A"), ("D", "B"))
B_PHYSICAL_JOB = re.compile(
    r"(b-formal-([EF])-(157|887|2357|6101|12203)-r0(-repair)?)(-transport-(?:recovery|recheck))?\Z"
)
DEFAULT_BASELINE = (Path(__file__).resolve().parents[1] / "llm_numerical_overnight_20261205" /
                    "results" / "task_d" / "formal_L429_20261206")


def _rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _optional(path):
    return read(path) if path.is_file() else None


def _mean(values):
    return mean(values) if values else None


def _number(value):
    if value is None or value == "":
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("nonfinite evaluation value")
    return value


def _write_csv(path, records, fields=None):
    columns = list(dict.fromkeys(fields or (key for row in records for key in row)))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def report(run, baseline, journal=None):
    original = _rows(baseline / "per_round.csv")
    historical = {(int(row["seed"]), row["arm"], int(row["budget"])): row for row in original
                  if int(row["budget"]) in (333, 365)}
    historical_conditions = _rows(baseline / "condition_response.csv")
    rows, conditions, dependencies, api, changes = [], [], [], [], []
    source_qualification = {}
    for seed in SEEDS:
        root = run / "seeds" / str(seed)
        qualified = _optional(root / "qualification.json")
        old = [historical[seed, arm, 333] for arm in "ABC"]
        start = _number(old[0][METRIC])
        if start is None or any(_number(row[METRIC]) != start for row in old):
            raise ValueError(f"L333 control scores disagree for seed {seed}")
        if qualified and (qualified["test_truth_access_count"] != 0
                          or any(row["checkpoint_sha256"] != qualified["start_checkpoint_sha256"] for row in old)
                          or qualified["start_fit_sha256"] != old[1]["fit_receipt_sha256"]):
            raise ValueError(f"archived controls do not bind the qualified common state for seed {seed}")
        if qualified:
            source_qualification[str(seed)] = {
                **qualified, "qualification_receipt_sha256": file_digest(root / "qualification.json"),
            }
        pure_gain = _number(old[1]["same_state_llm_proxy_gain"])
        for arm in ARMS:
            record = {"arm": arm, "seed": seed, "budget": 365, "nrmse_before": start}
            if arm in "ABC":
                control = historical[seed, arm, 365]
                gain = _number(old["ABC".index(arm)]["proxy_risk_reduction"])
                record.update(
                    status="REUSED_QUALIFIED_CONTROL" if qualified else "ARCHIVED_CONTROL_PENDING_QUALIFICATION",
                    **{key: _number(control[key]) for key in METRICS},
                    fit_receipt_sha256=control["fit_receipt_sha256"],
                    original_training_seconds=_number(control["training_seconds"]), training_seconds=0,
                    actual_swaps=0 if arm == "B" else None,
                    proxy_gain_before=pure_gain,
                    proxy_gain_after=pure_gain if arm == "B" else gain,
                    original_overlap_fraction=1.0 if arm == "B" else _overlap(old[2], arm),
                    new_fits=0,
                )
                cond = repeated_conditions(historical_conditions, seed, arm)
            else:
                cond = []
                decision_path = root / f"{arm}_decision.json"
                decision = _optional(decision_path)
                result = _optional(root / f"{arm}_L365.json")
                status, attempts = revision_api(run, arm, seed)
                api.extend(attempts)
                record["status"] = status
                if decision:
                    if not qualified or decision["qualification_sha256"] != file_digest(root / "qualification.json"):
                        raise ValueError(f"revision qualification has changed for {arm}-{seed}")
                    for name in ("actual_swaps", "no_swap", "original_overlap_fraction", "revision_seconds", "api_job",
                                 "api_recovery_terminal_sha256"):
                        record[name] = decision.get(name)
                    for name, value in (decision.get("api_usage") or {}).items():
                        record[f"api_{name}"] = value
                    record.update(status="DECISION_FROZEN", proxy_gain_before=_number(decision["gain_before"]),
                                  proxy_gain_after=_number(decision["gain_after"]))
                    dependencies.extend({"arm": arm, "seed": seed, "id_kind": "U_position", **entry}
                                        for entry in decision["dependencies"])
                    dependencies.extend({"arm": arm, "seed": seed, "candidate": dep["C_id"],
                                         "required_peer": peer, "status": "added_verified", "id_kind": "C_alias"}
                                        for dep in decision.get("added_dependencies", []) for peer in dep["requires"])
                    changes.extend({
                        "arm": arm, "seed": seed, "slot": entry["slot"],
                        "outgoing": entry.get("outgoing", entry.get("outgoing_id")),
                        "incoming": entry.get("incoming", entry.get("incoming_id")),
                        "id_kind": "U_position" if arm == "D" else "C_alias",
                        "group_size": entry.get("group_size"), "gain_before_group": entry.get("gain_before_group"),
                        "gain_after_group": entry.get("gain_after_group"),
                    } for entry in decision["changes"])
                if result:
                    if (not decision or result["decision_sha256"] != file_digest(decision_path)
                            or (result["arm"], result["seed"], result["budget"], result["test_truth_access_count"])
                            != (arm, seed, 365, 0)
                            or result["reused_original_fit"] != decision["no_swap"]):
                        raise ValueError(f"retrained result does not bind the frozen {arm}-{seed} decision")
                    if result["reused_original_fit"] and (result["fit_receipt_sha256"]
                            != historical[seed, "B", 365]["fit_receipt_sha256"]):
                        raise ValueError(f"no-swap result differs from the original fit for {arm}-{seed}")
                    record.update(
                        status="NO_SWAP_REUSED" if result["reused_original_fit"] else "REFIT_SEALED",
                        **{key: _number(result["metrics"][key]) for key in METRICS},
                        fit_receipt_sha256=result["fit_receipt_sha256"],
                        training_seconds=_number(result["training_seconds"]), new_fits=result["new_fits"],
                    )
                    cond = result["condition_response"]
            if record.get(METRIC) is not None:
                record["delta_real"] = start - record[METRIC]
            if record.get("proxy_gain_before") is not None and record.get("proxy_gain_after") is not None:
                record["proxy_gain_delta"] = record["proxy_gain_after"] - record["proxy_gain_before"]
            rows.append(record)
            conditions.extend({"arm": arm, "seed": seed, "budget": 365, **entry} for entry in cond)
    if journal is not None:
        _merge_physical_attempts(api, journal)
    result = _comparisons(rows, conditions, dependencies, api, changes, journal is not None)
    result[-1]["source_qualification"] = source_qualification
    return result


def revision_api(run, arm, seed):
    if arm == "D":
        return "PENDING", []
    primary = run / "outbox" / f"b-formal-{arm}-{seed}-r0"
    repair = primary.with_name(f"{primary.name}-repair")
    attempts = []
    status = "PENDING"
    for round_dir in (primary, repair):
        if not (round_dir / "request.json").is_file():
            continue
        status = "WAITING_FOR_REPAIR" if round_dir == repair else "WAITING_FOR_REPLY"
        first_attempt = "scientific_repair" if round_dir == repair else "primary"
        for kind, filename in ((first_attempt, "provider_reply.json"),
                               ("transport_recovery", "reconciled_provider_reply.json")):
            reply = _optional(round_dir / filename)
            if reply is None:
                continue
            identity = reply.get("model_identity") or reply.get("sse_terminal") or {}
            attempts.append({"arm": arm, "seed": seed, "job_id": round_dir.name, "attempt_kind": kind,
                             "transport_status": reply["status"], "transport_error": reply.get("error"),
                             "relay_receipt_present": True,
                             "recovery_terminal_sha256": reply.get("recovery_terminal_sha256"),
                             "reported_reasoning_effort": identity.get("reported_reasoning_effort"),
                             "budget_charge_units": reply.get("budget_charge_units"),
                             "estimated_fee_units": reply.get("estimated_fee_units"),
                             "gateway_ledger_verified": reply.get("gateway_ledger_verified"),
                             **(reply.get("usage") or {})})
            if reply["status"] != "completed" or identity.get("reported_reasoning_effort") != "xhigh":
                status = "TRANSPORT_STOPPED"
            elif (round_dir / "validation_failure.json").is_file():
                status = "VALIDATION_FAILED" if round_dir == repair else "NEEDS_REPAIR"
            else:
                status = "REPLY_RECEIVED"
    return status, attempts


def _merge_physical_attempts(attempts, journal):
    """Account for stopped attempts and reservations that have no relay receipt."""
    known = {(row["job_id"], row["attempt_kind"]): row for row in attempts}
    recovered = {(row["job_id"], row.get("recovery_terminal_sha256")): row for row in attempts
                 if row.get("recovery_terminal_sha256")}
    for path in sorted((journal / "jobs").glob("b-formal-*/reservation.json")):
        matched = B_PHYSICAL_JOB.fullmatch(path.parent.name)
        if matched is None:
            continue
        job, arm, seed, repair, recovery = matched.groups()
        terminal = path.with_name("provider_reply.json")
        kind = "scientific_repair" if repair else "primary"
        row = known.get((job, kind))
        if recovery:
            kind = recovery.removeprefix("-").replace("-", "_")
            row = recovered.get((job, file_digest(terminal))) if terminal.is_file() else None
        reservation = read(path)
        if row is None:
            reply = _optional(terminal)
            identity = (reply or {}).get("model_identity") or (reply or {}).get("sse_terminal") or {}
            row = {"arm": arm, "seed": int(seed), "job_id": job, "attempt_kind": kind,
                   "relay_receipt_present": False,
                   "transport_status": reply["status"] if reply else "RESERVED_OR_RUNNING",
                   "transport_error": (reply or {}).get("error"),
                   "reported_reasoning_effort": identity.get("reported_reasoning_effort"),
                   "budget_charge_units": (reply or {}).get("budget_charge_units"),
                   "estimated_fee_units": (reply or {}).get("estimated_fee_units"),
                   "gateway_ledger_verified": (reply or {}).get("gateway_ledger_verified"),
                   **((reply or {}).get("usage") or {})}
            attempts.append(row)
        row.update(attempt_kind=kind, physical_job_id=path.parent.name, reserved_units=reservation["reserved_units"],
                   reservation_sha256=file_digest(path))


def _overlap(fusion, arm):
    column = "raw_ivr_llm_overlap" if arm == "A" else "final_llm_overlap"
    value = _number(fusion[column])
    return None if value is None else value / 32


def repeated_conditions(rows, seed, arm):
    return [{key: (_number(value) if key not in {"axis", "endpoint"} else value) for key, value in row.items()
             if key not in {"arm", "seed", "round", "budget"}}
            for row in rows if (row["arm"], int(row["seed"]), int(row["budget"])) == (arm, seed, 365)]


def _eligible(row):
    return row.get(METRIC) is not None and row["status"] != "ARCHIVED_CONTROL_PENDING_QUALIFICATION"


def _comparisons(rows, conditions, dependencies, api, changes, with_journal):
    indexed = {(row["arm"], row["seed"]): row for row in rows}
    condition_index = {(row["arm"], row["seed"], row["axis"], row["endpoint"]): row for row in conditions}
    scopes = sorted({(row["axis"], row["endpoint"]) for row in conditions})
    pairs, condition_pairs, pair_stats = [], [], {}
    for arm, comparator in CONTRASTS:
        name = f"{arm}-{comparator}"
        complete = []
        for seed in SEEDS:
            left, right = (indexed[(key, seed)] for key in (arm, comparator))
            row = {"contrast": name, "seed": seed, "status": "PENDING",
                   "arm_status": left["status"], "comparator_status": right["status"]}
            if _eligible(left) and _eligible(right):
                row.update(status="PAIRED", **{f"{key}_delta": left[key] - right[key] for key in METRICS},
                           delta_real_difference=left["delta_real"] - right["delta_real"],
                           arm_nrmse=left[METRIC], comparator_nrmse=right[METRIC],
                           relative_nrmse_improvement=(right[METRIC] - left[METRIC]) / right[METRIC])
                complete.append(row)
                for axis, endpoint in scopes:
                    support = [condition_index.get((key, seed, axis, endpoint)) for key in (arm, comparator)]
                    if any(item is None for item in support):
                        continue
                    a, b = support
                    if a["strict_level_pairs"] != b["strict_level_pairs"]:
                        raise ValueError(f"condition support differs for {name}-{seed}")
                    if a["difference_mae_ml"] is not None and b["difference_mae_ml"] is not None:
                        condition_pairs.append({
                            "contrast": name, "seed": seed, "axis": axis, "endpoint": endpoint,
                            "strict_level_pairs": a["strict_level_pairs"],
                            "difference_mae_delta_ml": a["difference_mae_ml"] - b["difference_mae_ml"],
                        })
            pairs.append(row)
        deltas = [row[f"{METRIC}_delta"] for row in complete]
        relative = _mean([row["relative_nrmse_improvement"] for row in complete])
        comparator_mean = _mean([row["comparator_nrmse"] for row in complete])
        improved = [row["seed"] for row in complete if row[f"{METRIC}_delta"] < 0]
        pair_stats[name] = {
            "paired_seeds": [row["seed"] for row in complete], "expected_seed_count": len(SEEDS),
            "mean_nrmse_delta": _mean(deltas),
            "mean_absolute_nrmse_improvement": -mean(deltas) if deltas else None,
            "mean_absolute_pair_difference": _mean(list(map(abs, deltas))),
            "mean_relative_nrmse_improvement": relative,
            "relative_improvement_of_paired_means": -mean(deltas) / comparator_mean if deltas else None,
            "mean_V1_rmse_delta_ml": _mean([row["V1_rmse_delta"] for row in complete]),
            "mean_V2_rmse_delta_ml": _mean([row["V2_rmse_delta"] for row in complete]),
            "improved_seeds": improved,
            "improved_seed_count": len(improved),
            "worse_seeds": [row["seed"] for row in complete if row[f"{METRIC}_delta"] > 0],
            "tied_seeds": [row["seed"] for row in complete if row[f"{METRIC}_delta"] == 0],
            "exploratory_reference_met": len(improved) >= 4 and relative >= .01 if len(complete) == len(SEEDS) else None,
        }
    proxy = []
    for seed in SEEDS:
        same_state = [indexed[(arm, seed)] for arm in ARMS if _eligible(indexed[(arm, seed)])]
        for left, right in combinations(same_state, 2):
            gain = left["proxy_gain_after"] - right["proxy_gain_after"]
            delta = left["delta_real"] - right["delta_real"]
            proxy.append({"seed": seed, "source_budget": 333, "contrast": f'{left["arm"]}-{right["arm"]}',
                          "proxy_gain_difference": gain, "real_learning_gain_difference": delta,
                          "ordering": "tie" if gain == 0 or delta == 0 else
                                      "agree" if gain * delta > 0 else "disagree"})
    summary = {
        "all_revisions_complete": all(_eligible(row) for row in rows if row["arm"] in "DEF"),
        "pair_stats": pair_stats,
        "condition_pair_stats": _condition_summary(condition_pairs),
        "arm_stats": {arm: {
            "completed_seeds": [seed for seed in SEEDS if _eligible(indexed[arm, seed])],
            "mean_nrmse": _mean([indexed[arm, seed][METRIC] for seed in SEEDS if _eligible(indexed[arm, seed])]),
            "mean_real_learning_gain": _mean([indexed[arm, seed]["delta_real"]
                                             for seed in SEEDS if _eligible(indexed[arm, seed])]),
        } for arm in ARMS},
        "new_fits": sum(row.get("new_fits", 0) for row in rows),
        "new_training_seconds": sum(row.get("training_seconds") or 0 for row in rows),
        "accepted_llm_revisions": sum(bool(row.get("api_job")) for row in rows),
        "api_attempt_receipts": len(api),
        "api_accounting_totals": {
            label: str(sum((Decimal(row[field]) for row in api if row.get(field) is not None), Decimal(0)))
            for label, field in (
                ("budget_charged_or_held_units", "budget_charge_units"),
                ("completed_reply_estimated_fee_units", "estimated_fee_units"),
                ("gross_reservation_units", "reserved_units"),
            )
        },
        "api_attempt_receipt_scope": ("Includes physical Mac reservations and replies, delivered or undelivered."
                                      if with_journal else
            "Includes provider replies and delivered recovery receipts. Use the Mac physical billing journal "
            "for unreconciled or undelivered attempts and actual charges."
        ),
        "no_swap_fits_reused": sum(row["status"] == "NO_SWAP_REUSED" for row in rows),
        "d_numerical_selection_seconds": sum(row.get("revision_seconds") or 0 for row in rows),
        "shared_numerical_diagnostics_seconds": None,
        "shared_numerical_diagnostics_timing": "The stage coordinator sealed the per-seed diagnostics without a separate timer.",
        "new_gradient_bank_count": 0,
        "test_truth_access_count": 0,
    }
    return rows, pairs, conditions, condition_pairs, dependencies, proxy, api, changes, summary


def _condition_summary(rows):
    groups = {}
    for row in rows:
        key = (row["contrast"], row["axis"], row["endpoint"])
        groups.setdefault(key, []).append(row)
    return [{"contrast": contrast, "axis": axis, "endpoint": endpoint, "paired_seed_count": len(records),
             "mean_difference_mae_delta_ml": mean(row["difference_mae_delta_ml"] for row in records)}
            for (contrast, axis, endpoint), records in sorted(groups.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--journal", type=Path, help="Mac gateway journal used to account for physical attempts")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = report(args.run, args.baseline, args.journal)
    files = ("per_seed.csv", "paired_effects.csv", "condition_response.csv", "paired_condition_response.csv",
             "science_dependencies.csv", "proxy_real_rank_agreement.csv", "api_attempts.csv", "revision_changes.csv")
    for name, records in zip(files, results[:-1], strict=True):
        _write_csv(args.output / name, records)
    (args.output / "summary.json").write_text(json.dumps(results[-1], indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
