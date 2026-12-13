"""Make an immutable, compact source registry from the existing paired crossover audit."""
from pathlib import Path
import csv
import json
from hashlib import sha256

HERE=Path(__file__).resolve().parent
G=HERE.parent
SEEDS=(157,887,2357,6101,12203)
STARTS=(397,365)
METRIC="combined_normalized_rmse"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def source(seed,start,arm):
    if arm=="S":
        return f"llm_numerical_overnight_20261205/task_d/phase_D/rounds/B-{seed}/round_{(start+32-333)//32:02d}"
    if start==397:
        return f"scientific_ivr_generalization_20261213/crossover/results/continuation/rounds/N-{seed}/round_03"
    return f"scientific_ivr_overnight_20261213/s1n/results/continuation/rounds/N-{seed}/round_02"


def build():
    path=G/"crossover/paired.csv"
    with path.open() as stream:
        records={(int(r["seed"]),int(r["start"])):r for r in csv.DictReader(stream)}
    cases=[]
    for start in STARTS:
        for seed in SEEDS:
            r=records[seed,start]
            assert r["source"].endswith(f"/B-{seed}/round_{(start-333)//32:02d}")
            for a in ("S","N"):
                cases.append(dict(seed=seed,start=start,target=start+32,arm=a,source=source(seed,start,a),
                    fit_sha=r[f"{a}_receipt"],origin=r["checkpoint_sha256"],nrmse=float(r[f"{a}_{METRIC}"]),
                    init_sha256=r["init_sha256"],previous_L=r["labeled_ids_hash"],previous_U=r["pool_ids_hash"],
                    batch=r[f"{a}_batch"]))
    assert len({r["fit_sha"] for r in cases})==20
    return dict(cases=cases,source_sha256=sha(path),contract_sha256=sha(HERE/"CONTRACT.md"))


if __name__=="__main__":
    print(json.dumps(build(),indent=2,sort_keys=True))
