"""Bind Task D B L333–429 to S, S3N and S6N, excluding all divergent L397 states."""
from pathlib import Path
import csv
import json
import sys

seed_list = (157,887,2357,6101,12203)
with Path(sys.argv[1]).open() as f:
    table = {(r["strategy"],int(r["seed"]),int(r["round"])):r for r in csv.DictReader(f)}
result = {}
for s in seed_list:
    chain = []
    for i in range(4):
        keys = ("fit_receipt_sha256","checkpoint_sha256","init_sha256","labeled_ids_hash","pool_ids_hash",
                "dev_sha256","selection_sha256","reveal_sha256")
        row = table["S",s,i]
        assert row["source"] == f"llm_numerical_overnight_20261205/task_d/phase_D/rounds/B-{s}/round_{i:02d}"
        assert all(table[k,s,i][name]==row[name] for k in ("S3N","S6N") for name in keys)
        assert int(row["budget"])==333+32*i
        chain.append(dict(seed=s,budget=333+32*i,**{k:row[k] for k in keys}))
    assert all(table[k,s,2]["labeled_ids_hash"]!=chain[2]["labeled_ids_hash"] for k in ("N","S1N"))
    result[s] = chain
print(json.dumps(result,indent=2,sort_keys=True))
