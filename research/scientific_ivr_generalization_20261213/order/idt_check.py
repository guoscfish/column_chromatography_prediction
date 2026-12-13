"""Secondary read-only inventory of L365 ordered trajectory receipts at the other archival site."""
import sys
import os
from pathlib import Path
import json

manifest=json.loads(sys.argv[1])
by_set={r["set_L365_sha256"]:r for r in manifest}
ascending={r["new_L365_sha256"] for r in manifest}
known={r["old_L365_sha256"] for r in manifest}
assert len(ascending)==len(known)==len(by_set)==20
total=budget=shared=original=other=0
same=[]
errors=[]
for root in sorted(Path(".").iterdir()):
    if root.name in {"worktree","wheels","environment"} or not root.is_dir():
        continue
    for folder,dirs,files in os.walk(root,onerror=lambda err:errors.append(err.filename)):
        dirs[:]=[d for d in dirs if d not in {"model","venv","outbox",".git","__pycache__"}]
        if "fit_receipt.json" not in files:
            continue
        total+=1
        f=Path(folder)/"fit_receipt.json"
        try:
            r=json.loads(f.read_bytes())
            if r.get("active_labels")!=365:
                continue
            budget+=1
            if r["labeled_ids_hash"] in ascending:
                same.append(str(f))
            if r.get("fit",{}).get("train_ids_hash") in by_set:
                shared+=1
                if r["labeled_ids_hash"] in known:
                    original+=1
                elif r["labeled_ids_hash"] not in ascending:
                    other+=1
        except (OSError,KeyError,ValueError):
            errors.append(str(f))
print(json.dumps(dict(root=str(Path.cwd()),files=total,L365=budget,same_set=shared,
                      same_original=original,other_order=other,same_ascending=same,errors=errors),
                 sort_keys=True,indent=2))
