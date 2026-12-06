"""Verify the new 2357 fits and export the supplemental trajectory for mainline A."""

import argparse
from pathlib import Path
import shutil
from types import SimpleNamespace

import pandas as pd

from . import continuation as base
from . import recover_seed2357 as recovery
from . import summarize_continuation as report


def inspect(run, original):
    contract_path = run / "contract.json"
    closed_path = run / "complete.json"
    contract, closed = base.read(contract_path), base.read(closed_path)
    old_failure = original / "terminal_failures" / "2357.json"
    old_state = original / "pure" / "rounds" / "B-2357" / "round_05"
    base.require(closed["status"] == "COMPLETE" and closed["recovery_seed"] == recovery.SEED
                 and closed["contract_sha256"] == base.sha(contract_path)
                 and closed["gpu_uuid"] == contract["gpu_uuid"] == base.read(original / "contract.json")["gpu_uuid"]
                 and contract["original_contract_sha256"] == base.sha(original / "contract.json")
                 and contract["original_terminal_failure_sha256"] == base.sha(old_failure)
                 == recovery.FROZEN_TERMINAL_SHA
                 and all(base.sha(original / arm / "eligible_complete.json") == expected
                         for arm, expected in contract["original_eligible_completion_sha256"].items())
                 and not (old_state / "selection_receipt.json").is_file()
                 and not (old_state / "reveal_receipt.json").is_file(),
                 "recovery completion or the original sealed research result does not match the recorded lineage")
    handoff_path = run / "handoffs" / "2357" / "manifest.json"
    handoff = base.read(handoff_path)
    base.v3.verify_files(handoff_path.parent, handoff["files"])
    base.require(handoff["study_contract_sha256"] == closed["contract_sha256"]
                 and handoff["round"] == base.SPLIT and handoff["active_labels"] == 525
                 and handoff["test_truth_access_count"] == 0,
                 "the recovery's A2 origin is not the new sealed L525")
    rounds = {"A1": run / "pure" / "rounds" / "B-2357", "A2": run / "switch" / "rounds" / "IVR-2357"}
    counts = {}
    for arm, first in (("A1", base.SPLIT), ("A2", base.SPLIT + 1)):
        counts[arm] = 0
        route = rounds[arm]
        for index in range(first, base.TERMINAL + 1):
            root = route / f"round_{index:02d}"
            fit = base.read(root / "fit_receipt.json")
            selection = base.read(route / f"round_{index - 1:02d}" / "selection_receipt.json")
            reveal_path = route / f"round_{index - 1:02d}" / "reveal_receipt.json"
            reveal = base.read(reveal_path)
            base.v3.verify_files(root, fit["files"])
            base.require((fit["seed"], fit["round"], fit["active_labels"], fit["test_truth_access_count"])
                         == (2357, index, base.BUDGETS[index], 0)
                         and fit["reused_stage_a"] is False
                         and fit["fit"]["test_labels_used_for_fit_or_checkpoint_selection"] == 0
                         and fit["fit"]["test_graph_label_state"] == "zero_sentinel"
                         and selection["test_truth_access_count"] == reveal["test_truth_access_count"] == 0
                         and reveal["label_access"]["requested_rows"] == 32,
                         f"invalid supplemental scientific or training identity: {root}")
            counts[arm] += 1
        base.require(closed["terminal_fit_receipts_sha256"][arm] == base.sha(route / "round_10" / "fit_receipt.json"),
                     "a final supplemental fit receipt changed")
    base.require(counts == {"A1": 5, "A2": 4}, "unexpected supplemental computational scope")
    fit_l525 = base.read(rounds["A1"] / "round_06" / "fit_receipt.json")
    ivr_l525 = base.read(rounds["A2"] / "round_06" / "fit_receipt.json")
    base.require(fit_l525["fit"]["checkpoint_sha256"] == handoff["checkpoint_sha256"]
                 == ivr_l525["fit"]["checkpoint_sha256"], "A2 and A1 do not share the actual new L525 origin")
    proposals = sorted((run / "outbox").glob("*/accepted_proposal.json"))
    banks = sorted((run / "gradient_cache").glob("*.json"))
    base.require(len(proposals) == 5 and len(banks) == 4
                 and all(base.read(path)["valid"] for path in proposals), "incorrect proposal or gradient-bank scope")
    for path in banks:
        base.require(base.read(path)["matrix_sha256"] == base.sha(path.with_suffix(".npy")),
                     "a new recovery gradient bank differs from its sealed matrix")
    replay = run / "outbox" / "a1-formal-B-2357-r5" / "replay_binding.json"
    binding = base.read(replay)
    base.require(binding["identical_scientific_messages_and_binding"] is True
                 and binding["original_request_sha256"] == recovery.FROZEN_REQUEST_SHA
                 and binding["recovery_request_sha256"] == base.sha(replay.with_name("request.json")),
                 "the recovery first request no longer matches the exact frozen scientific request")
    return {
        "status": "COMPLETE", "execution_scope": "independent seed 2357 recovery",
        "seed": 2357, "planned_seed": 2357, "new_main_fits": counts,
        "new_gradient_banks": len(banks), "new_A1_accepted_proposals": len(proposals),
        "new_A2_api_calls": 0, "new_bridge_fits": 0, "test_truth_access_count": 0,
        "gpu_uuid": contract["gpu_uuid"], "packages": contract["packages"],
        "execution_contract_sha256": base.sha(contract_path), "new_completion_sha256": base.sha(closed_path),
        "handoff_sha256": base.sha(handoff_path), "new_L525_checkpoint_sha256": handoff["checkpoint_sha256"],
        "original_terminal_failure_sha256": base.sha(old_failure),
        "original_eligible_completion_sha256": contract["original_eligible_completion_sha256"],
        "replay_binding_sha256": base.sha(replay), "terminal_fit_receipts_sha256": closed["terminal_fit_receipts_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "original", "task-d", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    receipt = inspect(args.run, args.original)
    records, conditions = report.read_grid(SimpleNamespace(run=args.run, task_d=args.task_d, metrics_only=False),
                                           seeds=(2357,))
    points = pd.DataFrame(records)
    points = points[points.arm.isin(("pure", "switch"))].sort_values(["arm", "budget"]).copy()
    prefix = points.arm.eq("pure") & points.budget.le(493)
    prior_selection = points.arm.eq("pure") & points.budget.lt(493)
    points.loc[prefix, ["new_fit", "fit_wall_seconds", "training_seconds", "diagnostic_wall_seconds"]] = 0
    points.loc[prior_selection, "selection_wall_seconds"] = 0
    points.loc[prefix, "source"] = "retained original A1 prefix"
    previous = points.groupby("arm")[report.SCORE].shift()
    points["real_gain_from_previous"] = previous - points[report.SCORE]
    base.require(points.groupby("arm").new_fit.sum().to_dict() == {"pure": 5, "switch": 4},
                 "the supplemental reporting grid must count only the nine newly fitted points")
    args.output.mkdir(parents=True, exist_ok=True)
    points.to_csv(args.output / "a_per_round.csv", index=False)
    condition_frame = pd.DataFrame(conditions)
    condition_frame[condition_frame.arm.isin(("pure", "switch"))].to_csv(
        args.output / "a_condition_response.csv", index=False)
    times = ["new_fit", "fit_wall_seconds", "training_seconds", "diagnostic_wall_seconds",
             "selection_wall_seconds", "new_gradient_bank", "gradient_bank_seconds"]
    points.groupby("arm")[times].sum().to_csv(args.output / "a_gpu_cost.csv")
    base.once(args.output / "a_execution_receipt.json", receipt)
    for src, name in (
        (args.run / "contract.json", "a_contract.json"),
        (args.run / "complete.json", "a_recovery_complete.json"),
        (args.run / "status.json", "status.json"),
        (args.run / "switch_status.json", "switch_status.json"),
        (args.run / "switch/numerical_contract.json", "a_numerical_contract.json"),
        (args.run / "handoffs/2357/manifest.json", "handoff_seed2357.json"),
        (args.original / "terminal_failures/2357.json", "original_terminal_failure_2357.json"),
        (args.run / "outbox/a1-formal-B-2357-r5/replay_binding.json", "replay_binding.json"),
    ):
        shutil.copyfile(src, args.output / name)
    print(receipt)


if __name__ == "__main__":
    main()
