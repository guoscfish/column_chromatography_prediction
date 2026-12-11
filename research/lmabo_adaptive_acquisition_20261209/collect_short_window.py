"""Combine sealed S-origin IVR receipts with the verified archived A1 continuation."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from .preflight import A1, BUDGETS, REPO, SEEDS, STUDY


def load_json(path):
    return json.loads(path.read_text())


def aulc(values):
    return mean((left + right) / 2 for left, right in zip(values, values[1:]))


def collect(result_dir, admission):
    report = load_json(admission)
    s_states = {entry["seed"]: entry for entry in report["states"] if entry["origin"] == "S"}
    with (REPO / A1 / "a_per_round.csv").open(newline="") as stream:
        a1 = {(int(row["seed"]), int(row["budget"])): row for row in csv.DictReader(stream) if row["arm"] == "pure"}
    admission_sha = sha256(admission.read_bytes()).hexdigest()
    curves, pairs, missing = [], [], []
    for seed in SEEDS:
        path = result_dir / f"seed_{seed}_complete.json"
        if not path.exists():
            missing.append({"seed": seed, "arm": "N", "status": "NO_COMPLETION_RECEIPT"})
            continue
        archived = s_states[seed]
        if archived["a1_prefix_status"] != "VERIFIED":
            raise ValueError(f"seed {seed} S prefix has no certificate")
        finish = load_json(path)
        contract = finish["contract"]
        origin = archived["task_d_fit_nodes"]["429"]
        if (contract["seed"] != seed or contract["checkpoint"] != origin["checkpoint_sha256"]
                or contract["archive_admission_sha256"] != admission_sha
                or contract["task_d_contract_sha256"] != report["archive_contract_sha256"]["task_d"]
                or contract["experiment_lane"] != "historical-development"
                or contract["executed_strategy"] != "N" or contract["test_truth_access_count"] != 0
                or contract["api_requests"] != 0 or tuple(n["budget"] for n in finish["curve"]) != BUDGETS):
            raise ValueError(f"seed {seed} outcome does not match its frozen origin")
        s_values, n_values = [], []
        for node in finish["curve"]:
            budget = node["budget"]
            s_node = archived["a1_fit_nodes"][str(budget)]
            archived_row = a1[seed, budget]
            for strategy, checkpoint, receipt, metrics, hardware in (
                ("S", s_node["checkpoint_sha256"], s_node["fit_receipt_sha256"], archived_row, report["archived_gpu_uuid"]),
                ("N", node["checkpoint_sha256"], node["fit_receipt_sha256"], node["development"],
                 contract["physical_gpu_uuid"]),
            ):
                if strategy == "S" and checkpoint != archived_row["checkpoint_sha256"]:
                    raise ValueError(f"seed {seed} public A1 row has different checkpoint")
                metrics = {name: float(metrics[name]) for name in
                           ("combined_normalized_rmse", "V1_rmse", "V2_rmse", "V1_mae", "V2_mae", "V1_r2", "V2_r2")}
                (s_values if strategy == "S" else n_values).append(metrics["combined_normalized_rmse"])
                curves.append({"seed": seed, "strategy": strategy, "budget": budget, **metrics,
                               "checkpoint_sha256": checkpoint, "fit_receipt_sha256": receipt,
                               "hardware": hardware})
        if (abs(s_values[0] - n_values[0]) > 2e-7 or finish["curve"][0]["checkpoint_sha256"] != origin["checkpoint_sha256"]):
            raise ValueError(f"seed {seed} anchor was not accurately reconstructed")
        # Use the identical archived origin value for the paired integral.
        n_values[0] = s_values[0]
        for h in (1, 2):
            s, n = aulc(s_values[:h + 1]), aulc(n_values[:h + 1])
            pairs.append({"seed": seed, "start_budget": BUDGETS[0], "end_budget": BUDGETS[h], "rounds": h,
                          "s_aulc": s, "n_aulc": n, "delta_n_minus_s": n - s, "s_endpoint_nrmse": s_values[h],
                          "n_endpoint_nrmse": n_values[h], "oracle_aulc": min(s, n),
                          "device_bridge_sha256": contract["bridge_sha256"]})
    return curves, pairs, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--admission", type=Path, default=STUDY / "gpfs_admission_20261211.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    curves, pairs, missing = collect(args.receipts, args.admission)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, table in (("s_origin_learning_nodes.csv", curves), ("s_origin_paired.csv", pairs)):
        if table:
            with (args.output / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    print(json.dumps({"completed_s_origin": len(pairs) // 2, "planned": len(SEEDS), "missing": missing}, indent=2))


if __name__ == "__main__":
    main()
