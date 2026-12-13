"""Catch overlapping proposed L365 states created during the first duplicate scan."""
from pathlib import Path
import csv
import json
from hashlib import sha256

D=Path(__file__).resolve().parent
source=D.parent/"order/replay.csv"
with source.open() as f:
    peers=list(csv.DictReader(f))
current=[x for x in json.loads((D/"frozen.json").read_bytes())["rows"] if x["budget"]==333]
same=[x["ordered_next_L"] for x in current if any(x["seed"]==int(y["seed"]) and
      (x["ordered_next_L"]==y["new_L365_sha256"] or x["batch"]==y["batch_sha256"]) for y in peers)]
if len(peers)!=20 or len(current)!=15 or same:
    raise RuntimeError("Overlap with the order experiment or incomplete peer inventory")
print(json.dumps(dict(order_manifest=sha256(source.read_bytes()).hexdigest(),order_rows=len(peers),
                      kernel_rows=len(current),matches=same),sort_keys=True))
