"""Persist an auditable live progress table on GPFS without needing a connected client."""
import csv
import hashlib
import json
from pathlib import Path
import time

BASE = Path("/1/column_chromatography_prediction/numerical_al_v5_training_dynamics_20261208")
PHASE1 = BASE / "phase1.fast.DaCCU6"
METRIC = "combined_normalized_rmse"
METHODS = ("replay_best_512", "trajectory_kernel", "trajectory_marginal")
SEEDS = (157, 887, 2357, 6101, 12203)


def process_alive(path):
    try:
        pid = int(path.read_text())
        status = Path(f"/proc/{pid}/stat").read_text()
        return status.rsplit(") ", maxsplit=1)[1][0] != "Z"
    except (FileNotFoundError, ValueError, IndexError):
        return False


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    complete, rows = [], []
    for seed in SEEDS:
        for budget in (333, 525):
            origin = PHASE1 / f"seed_{seed}/L{budget}"
            receipt = origin / "complete.json"
            if not receipt.is_file():
                continue
            completion = json.loads(receipt.read_text())
            menu_path = origin / "sealed_menu.json"
            if completion["sealed_menu_sha256"] != digest(menu_path):
                raise RuntimeError(f"Candidate menu digest mismatch {origin}")
            menu = json.loads(menu_path.read_text())
            if menu["test_truth_access_count"] or menu["new_candidate_label_access_count"]:
                raise RuntimeError(f"Invalid label scope in sealed menu {origin}")
            cells = [json.loads((origin / method / "result.json").read_text()) for method in METHODS]
            reference = cells[0]["candidate"][METRIC]
            for method, data in zip(METHODS, cells):
                arm = origin / method
                pred = arm / "validation_predictions.npy"
                if digest(pred) != data["predictions_sha256"]:
                    raise RuntimeError(f"Development prediction digest mismatch {arm}")
                if data["new_full_fits"]:
                    reveal = json.loads((arm / "reveal_receipt.json").read_text())
                    if reveal["sealed_menu_sha256"] != completion["sealed_menu_sha256"] or reveal["test_truth_access_count"]:
                        raise RuntimeError(f"Label reveal receipt mismatch {arm}")
                rows.append({
                    "seed": seed, "budget": budget, "method": method,
                    "candidate_nrmse": data["candidate"][METRIC], "matched_a0_nrmse": reference,
                    "paired_delta": data["candidate"][METRIC] - reference,
                    "archive_n0_nrmse": data["current_U"][METRIC],
                    "new_full_fits": data["new_full_fits"], "fit_wall_seconds": data["training_seconds"],
                })
            complete.append({"seed": seed, "budget": budget, "receipt_sha256": digest(receipt)})
    continuation = {}
    for path in sorted(BASE.glob("continuation*/phase*_decision.json"), key=lambda item: item.stat().st_mtime):
        continuation[path.name] = {"path": str(path), **json.loads(path.read_text())}
    return {"complete_origins": complete, "verified_outcomes": rows, "continuation": continuation}


def write_snapshot(directory, state):
    directory.mkdir(parents=True, exist_ok=True)
    if state["verified_outcomes"]:
        csv_path = directory / "phase1_current.csv"
        with csv_path.with_suffix(".tmp").open("w", newline="") as handle:
            csv_writer = csv.DictWriter(handle, fieldnames=list(state["verified_outcomes"][0]))
            csv_writer.writeheader()
            csv_writer.writerows(state["verified_outcomes"])
        csv_path.with_suffix(".tmp").replace(csv_path)
    status = directory / "status.json"
    status.with_suffix(".tmp").write_text(json.dumps(state, indent=2) + "\n")
    status.with_suffix(".tmp").replace(status)


def main():
    dest = BASE / "live_summary"
    before = None
    while True:
        status = collect()
        if status != before:
            write_snapshot(dest, status)
            print(f"V5 sealed origins {len(status['complete_origins'])}/10", flush=True)
            before = status
        holders = [PHASE1 / "worker.pid", BASE / "continuation.E2xJmY/worker.pid", BASE / "overnight.y07zYi/worker.pid"]
        if not any(process_alive(holder) for holder in holders):
            break
        time.sleep(45)


if __name__ == "__main__":
    main()
