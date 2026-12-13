"""Export 30 pre-existing Scientific hardware replays. Read-only, Python stdlib."""
from pathlib import Path
import csv
import json
import hashlib
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(gpfs):
    source = gpfs / "llm_numerical_overnight_20261205/task_d"
    seeds = [157,887,2357,6101,12203]
    agent = gpfs / "scientific_active_learning_agent_20261207/experiment/hardware"
    v5 = gpfs / "numerical_al_v5_comprehensive_20261209/hardware"
    directories = [agent, *sorted(agent.glob("GPU-*")), *sorted(v5.glob("GPU-*"))]
    for directory in directories:
        file = directory/"hardware_parity.json"
        if not file.is_file():
            continue
        bridge = json.loads(file.read_bytes())
        if (bridge.get("source_contract_sha256") != sha(source/"contract.json")
                or sorted(bridge["passed_seeds"]) != seeds or bridge["status"] != "PASS"
                or bridge["test_truth_access_count"] != 0):
            raise RuntimeError(f"Unexpected parity source or status in {file}")
        for seed in seeds:
            receipt_file = directory/f"seed_{seed}/seed_parity.json"
            rec = json.loads(receipt_file.read_bytes())
            trace = rec["source"]
            path = source/f"phase_D/rounds/B-{seed}"
            if (sha(receipt_file) != bridge["per_seed_receipts_sha256"][str(seed)]
                    or trace["fit_receipt_sha256"] != sha(path/"round_01/fit_receipt.json")
                    or trace["selection_receipt_sha256"] != sha(path/"round_00/selection_receipt.json")
                    or trace["reveal_receipt_sha256"] != sha(path/"round_00/reveal_receipt.json")
                    or rec["test_truth_access_count"] or rec["newly_revealed_candidate_labels"]
                    or (trace["seed"],trace["method"],trace["budget"]) != (seed,"scientific_purellm",365)):
                raise RuntimeError(f"Unexpected source in {receipt_file}")
            ckpt = rec["refit"]["checkpoint_sha256"]
            if (sha(receipt_file.parent/"model/best.pt") != ckpt
                    or rec["previous_fit"]["initialization_hash"] != rec["refit"]["initialization_hash"]):
                raise RuntimeError("Unverified repeat checkpoint")
            yield dict(seed=seed, gpu=bridge["gpu_uuid"], source=str(file.relative_to(gpfs)),
                       bridge_sha256=sha(file), replay_sha256=sha(receipt_file), source_fit=trace["fit_receipt_sha256"],
                       replay_checkpoint=ckpt, same_checkpoint=rec["checkpoint_bytes_equal"],
                       replay_nrmse=rec["refit_validation"]["combined_normalized_rmse"],
                       delta=rec["refit_delta"]["combined_normalized_rmse"])


if __name__ == "__main__":
    rows = list(collect(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
