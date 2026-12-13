"""Freeze the already verified member-0 identities, preserving 2357 recovery at L525."""
import csv,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"scientific_ivr_complementarity_20261212"
LATE=BASE/"tables/curves.csv"
STEP=BASE/"revision_results/single_step.csv"

def main():
    cases=[]
    for row in csv.DictReader(STEP.open()):
        for arm in ("S","N","D"):
            cases.append(dict(seed=int(row["seed"]),target=int(row["target"]),arm=arm,
                              fit_sha=row[f"{arm}_fit_receipt_sha256"],nrmse=float(row[f"{arm}_nrmse"]),
                              origin=row["S_origin_checkpoint_sha256"]))
    for row in csv.DictReader(LATE.open()):
        if row["budget"]=="653" and row["strategy"] in ("S3N","S6N"):
            cases.append(dict(seed=int(row["seed"]),target=653,arm=row["strategy"],
                              fit_sha=row["fit_receipt_sha256"],nrmse=float(row["combined_normalized_rmse"]),
                              source=row["source"],checkpoint=row["checkpoint_sha256"]))
    if len(cases)!=55 or len({r["fit_sha"] for r in cases})!=55:
        raise ValueError("Expected 55 distinct frozen outcomes")
    frozen=dict(inputs={str(f.relative_to(BASE)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (STEP,LATE)},cases=cases)
    (HERE/"manifest.json").write_text(json.dumps(frozen,indent=2)+"\n")

if __name__=="__main__":
    main()
