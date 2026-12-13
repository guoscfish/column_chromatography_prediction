"""Read only the sealed repeat artifacts and verify their bound models and early stopping."""
from pathlib import Path
from hashlib import sha256
import csv
import json
from math import isfinite
import sys


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(ok,where):
    if not ok:
        raise ValueError(f"Invalid model evidence in {where}")


def inspect(root,receipt):
    result=read(receipt)
    fitdir=receipt.parent/"model"
    intent=read(receipt.parent/"intent.json")
    audit=read(fitdir/"fit_audit.json")
    timing=read(fitdir/"timing.json")
    progress=read(fitdir/"training_progress.json")
    require(result["intent"]==digest(receipt.parent/"intent.json")
            and intent["run_sha"]==digest(root/"run.json")
            and result["audit"]==digest(fitdir/"fit_audit.json")
            and result["checkpoint_sha256"]==audit["checkpoint_sha256"]==digest(fitdir/"best.pt")
            and result["prediction"]==audit["prediction_sha256"]==digest(fitdir/"predictions.csv.gz")
            and result["training_seed"]==progress["training_seed"]
            and result["initialization"]==audit["initialization_seed"]==intent["initialization_seed"]
            and result["initialization_hash"]==audit["initialization_hash"]
            and result["fit_contract_hash"]==audit["fit_contract_hash"],receipt)
    require(result["target"]==audit["train_rows"] and audit["validation_rows"]==audit["prediction_rows"]==416
            and audit["test_labels_used_for_fit_or_checkpoint_selection"]==0
            and audit["test_graph_label_state"]=="zero_sentinel"
            and timing["first_parameter_max_abs_update"]>0 and timing["peak_allocated_cuda_bytes"]>0,
            receipt)
    with (fitdir/"history.csv").open() as f:
        history=list(csv.DictReader(f))
    scores=[float(x["validation_selection_score"]) for x in history]
    require(len(history)==result["epochs"]==audit["epochs_run"]==timing["epochs"]
            and all(isfinite(v) for v in scores)
            and int(history[scores.index(min(scores))]["epoch"])==result["best_epoch"]==timing["best_epoch"]==audit["best_epoch"]
            and abs(min(scores)-audit["best_validation_combined_normalized_rmse"])<2e-12
            and abs(min(scores)-result["combined_normalized_rmse"])<2e-7
            and result["training_seconds"]==audit["training_seconds"],receipt)
    return dict(seed=result["seed"],target=result["target"],arm=result["arm"],member=result["member"],
                result_sha256=digest(receipt),history_sha256=digest(fitdir/"history.csv"),
                timing_sha256=digest(fitdir/"timing.json"),best_epoch=audit["best_epoch"],epochs=len(history),
                training_seconds=audit["training_seconds"],train_validation_checkpoint_seconds=timing["training_validation_checkpoint_seconds"],
                peak_allocated_cuda_bytes=timing["peak_allocated_cuda_bytes"],
                peak_reserved_cuda_bytes=timing["peak_reserved_cuda_bytes"])


if __name__=="__main__":
    output=Path(sys.argv[1])
    rows=[inspect(output,f) for f in sorted((output/"fits").glob("L*/seed_*/*/member_*/result.json"))]
    if (output/"complete.json").exists():
        require(len(rows)==read(output/"complete.json")["new_fits"]==106,output)
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
