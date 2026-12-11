"""Read published metrics and plan the L429 short window without running either expert."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

STUDY = Path(__file__).resolve().parent
REPO = STUDY.parents[1]
TASK_D = Path("research/llm_numerical_overnight_20261205/results/task_d/formal_L429_20261206")
A1 = Path("research/llm_numerical_revision_stagewise_20261206/results/a/cohort_L493")
V3 = Path("studies/active_learning/numerical_al_v3_long_horizon_20261129/reports/sealed_L1485")
V4 = Path("studies/active_learning/numerical_al_v4_method_improvement_20261202")
SEEDS = (157, 887, 2357, 6101, 12203)
BUDGETS = (429, 461, 493)


def rows(repo, relative):
    with (repo / relative).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def indexed(records, fields):
    result = {}
    for row in records:
        key = tuple(row[field] for field in fields)
        if key in result:
            raise ValueError(f"duplicate published record {key}")
        result[key] = row
    return result


def build_plan(repo):
    task = indexed(rows(repo, TASK_D / "per_round.csv"), ("arm", "seed", "budget"))
    a1 = indexed(
        (r for r in rows(repo, A1 / "a_per_round.csv") if r["arm"] == "pure"),
        ("seed", "budget"),
    )
    states = []
    for seed in map(str, SEEDS):
        for arm, origin in (("B", "S"), ("A", "N")):
            start = task[(arm, seed, "429")]
            prefix = []
            if origin == "S":
                archive = [a1.get((seed, str(budget))) for budget in BUDGETS]
                if (
                    all(archive)
                    and archive[0]["checkpoint_sha256"] == start["checkpoint_sha256"]
                    and archive[0]["source"] == "original Task D"
                    and all(r["all_outputs_finite"] == "True" for r in archive)
                    and all(r["hardware_status"] == "Task_D_qualified_GPU" for r in archive)
                    and all(r["source"] == "new run" and float(r["new_fit"]) == 1 for r in archive[1:])
                ):
                    prefix = [r["checkpoint_sha256"] for r in archive[1:]]
            states.append({
                "seed": int(seed), "origin": origin, "task_d_arm": arm,
                "checkpoint_sha256": start["checkpoint_sha256"],
                "fit_receipt_sha256": start["fit_receipt_sha256"],
                "historical_scientific_prefix_checkpoints": prefix,
                "prefix_status": "ARCHIVE_MATCH_LIVE_UNVERIFIED" if prefix else "NO_CANDIDATE",
                "new_fit_slots_if_archive_admitted": 4 - len(prefix),
                "numerical_bank_slots": 2,
                "scientific_first_requests_if_archive_admitted": 2 - len(prefix),
                "scientific_live_status": "ORIGINAL_CONTINUATION" if origin == "S" else "N_TO_S_MOCK_ONLY",
                "phase1_prospective_status": "EXPLORATORY_KNOWN_S_OUTCOME" if prefix else "CANDIDATE_REQUIRES_AUDIT",
            })
    source = indexed(
        (r for r in rows(repo, V3 / "per_round.csv") if r["method"] == "gradient_ivr32"),
        ("seed", "active_labels"),
    )
    shifts = [
        abs(float(source[(str(seed), str(budget + 32))]["combined_normalized_rmse"])
            - float(source[(str(seed), str(budget))]["combined_normalized_rmse"]))
        for seed in SEEDS for budget in range(429, 653, 32)
    ]
    prior = [r for r in rows(repo, A1 / "a_api_cost.csv") if r["source_budget"] in {"429", "461"}]
    task_study = json.loads((repo / TASK_D / "frozen_contract_snapshot.json").read_text())
    return {
        "status": "NOT_RUN",
        "scope": "archive metrics and receipt digests only; no raw outcome or model artifacts opened",
        "expected_task_d_gpu_uuid": task_study["gpu_uuid"],
        "expected_task_d_packages": task_study["packages"],
        "budget_grid": list(BUDGETS),
        "expected_states": len(states),
        "states": states,
        "resource_counts": {
            "gross_main_fit_slots": 4 * len(states),
            "archive_main_fit_candidates": sum(len(r["historical_scientific_prefix_checkpoints"]) for r in states),
            "new_main_fits_if_candidates_admitted": sum(r["new_fit_slots_if_archive_admitted"] for r in states),
            "numerical_acquisition_slots_before_exact_bank_reuse": sum(r["numerical_bank_slots"] for r in states),
            "scientific_first_requests_if_candidates_admitted": sum(
                r["scientific_first_requests_if_archive_admitted"] for r in states
            ),
            "controller_first_request_slots": len(states),
            "new_paid_calls_this_run": 0,
            "new_fits_this_run": 0,
            "new_gradient_banks_this_run": 0,
        },
        "historical_reference": {
            "v3_ivr_adjacent_nrmse_change_n": len(shifts),
            "v3_ivr_adjacent_nrmse_abs_change_median": median(shifts),
            "historical_a1_l429_l493_physical_attempts": len(prior),
            "historical_a1_l429_l493_estimated_api_units": round(
                sum(float(r["estimated_fee_units"]) for r in prior if r["estimated_fee_units"]), 8
            ),
        },
    }


def reconcile_n_archive(repo, admission_path):
    """Bind V4 Phase A reproductions to the actual Task D and V3 L429 origin."""
    admitted = json.loads(admission_path.read_text())
    v3 = indexed((r for r in rows(repo, V3 / "per_round.csv") if r["method"] == "gradient_ivr32"),
                 ("seed", "active_labels"))
    v3_batches = indexed((r for r in rows(repo, V3.with_name("sealed_L813") / "summary/batches.csv")
                          if r["method"] == "gradient_ivr32"), ("seed", "active_labels"))
    v4 = indexed((r for r in rows(repo, V4 / "results/per_round.csv")
                  if r["phase"] == "A" and r["origin"] == "common" and r["method"] == "current_ivr"),
                 ("seed", "budget"))
    paths = repo / V4 / "receipts/completed_v4/phase_A"
    result = []
    for state in admitted["states"]:
        if state["origin"] != "N":
            continue
        seed = str(state["seed"])
        anchor = state["task_d_fit_nodes"]["429"]
        if (state["archive_status"] != "VERIFIED"
                or state["v3_reconciliation"]["status"] != "EXACT_ARCHIVED_L429_STATE"):
            raise ValueError(f"Task D N source {seed} lacks verified GPFS origin")
        windows = []
        for index, budget in enumerate(map(str, BUDGETS), start=3):
            row, reproduced = v3[seed, budget], v4[seed, budget]
            node = paths / "rounds" / f"common-current_ivr-{seed}" / f"round_{index:02d}"
            fit_bytes = (node / "fit_receipt.json").read_bytes()
            fit = json.loads(fit_bytes)
            checkpoint = row["checkpoint_sha256"]
            if (sha256(fit_bytes).hexdigest() != reproduced["fit_receipt_sha256"]
                    or fit["fit"]["checkpoint_sha256"] != checkpoint or reproduced["checkpoint_sha256"] != checkpoint
                    or float(row["combined_normalized_rmse"]) != float(reproduced["combined_normalized_rmse"])
                    or fit["test_truth_access_count"] != 0):
                raise ValueError(f"V4 did not reproduce the published N path at {seed} L{budget}")
            if index == 3 and (checkpoint != anchor["checkpoint_sha256"]
                               or fit["labeled_ids_hash"] != anchor["ordered_l_sha256"]
                               or fit["pool_ids_hash"] != anchor["ordered_u_sha256"]):
                raise ValueError(f"V4 L429 has different ordered support for seed {seed}")
            if index < 5:
                selection_bytes = (node / "selection_receipt.json").read_bytes()
                selection = json.loads(selection_bytes)
                reveal = json.loads((node / "reveal_receipt.json").read_text())
                original = json.loads(v3_batches[seed, budget]["outgoing_ids"])
                if (len(original) != 32 or original != selection["outgoing_ids"]
                        or selection["fit_receipt_sha256"] != reproduced["fit_receipt_sha256"]
                        or reveal["selection_receipt_sha256"] != sha256(selection_bytes).hexdigest()):
                    raise ValueError(f"archived B32 order/reveal differs for {seed} L{budget}")
            windows.append({"budget": int(budget), "checkpoint_sha256": checkpoint,
                            "combined_normalized_rmse": float(row["combined_normalized_rmse"]),
                            "v3_fit_receipt_sha256": row["fit_receipt_sha256"],
                            "v4_fit_receipt_sha256": reproduced["fit_receipt_sha256"],
                            "v4_gpu_uuid": reproduced["gpu_uuid"]})
        result.append({"seed": int(seed), "existing_ivrs": windows, "confirmation_lane": "historical-development"})
    if len(result) != len(SEEDS):
        raise ValueError("expected all five N-origin states")
    return {"status": "V4_REPRODUCED_V3_L429_L493", "states": result,
            "v4_phase_a_contract_sha256": sha256((paths / "contract.json").read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--reconcile-n", type=Path, help="Reconcile the N archives against this verified GPFS receipt")
    args = parser.parse_args()
    result = reconcile_n_archive(args.repo, args.reconcile_n) if args.reconcile_n else build_plan(args.repo)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
