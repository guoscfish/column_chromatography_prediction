"""Recompute the predeclared continuation rule only after all five verified steps."""
from pathlib import Path
from hashlib import sha256
import json
from . import guard

HERE=Path(__file__).resolve().parent


def decision():
    rule=HERE.parent/"FOLLOWUP.md"
    guard.require(sha256(rule.read_bytes()).hexdigest()==guard.FOLLOWUP,"gate edited")
    source=HERE.parent/"crossover/verified.json"
    data=json.loads(source.read_bytes())
    guard.match(data,status="PASS")
    record=guard.decision(data["rows"])
    record.update(receipts={str(r["seed"]):r["receipt"] for r in data["rows"]},
                  source_sha256=sha256(source.read_bytes()).hexdigest())
    return record


if __name__=="__main__":
    record=decision()
    file=HERE/"decision.json"
    if file.exists():
        guard.require(json.loads(file.read_bytes())==record,"prior decision changed")
    else:
        with file.open("x") as f:
            json.dump(record,f,indent=2,allow_nan=False)
            f.write("\n")
    if not record["eligible"]:
        cost=HERE/"cost.json"
        budget=dict(fits=0,new_gradient_banks=0,api_requests=0,GPU_lease_seconds=0.0,GPU_lease_hours=0.0,
                    test_truth_access_count=0,status="NOT_LAUNCHED")
        if cost.exists():
            guard.require(json.loads(cost.read_bytes())==budget,"inconsistent budget")
        else:
            with cost.open("x") as f:
                json.dump(budget,f,indent=2)
                f.write("\n")
    print(json.dumps(record,indent=2))
