"""Search archived fit audit metadata, without loading any model labels or predictions."""
import json
import os
from pathlib import Path
import sys
from collections import Counter

targets=json.loads(sys.argv[1])
keys={(r["train_ids_hash"],r["initialization_seed"]):r for r in targets}
known={r["train_ids_hash"] for r in targets}
assert len(keys)==40 and len(known)==20
counts=Counter()
matches,errors=[],[]
for root in sorted(Path(".").iterdir()):
    if root.name in {"environment","worktree","wheels"} or not root.is_dir():
        continue
    for folder,dirs,files in os.walk(root,onerror=lambda err:errors.append(err.filename)):
        dirs[:]=[d for d in dirs if d not in {".git","venv","__pycache__","outbox","mpl"}]
        if folder=="scientific_ivr_generalization_20261213/crossover_repeats":
            dirs.clear()
            continue
        for name in ("fit_audit.json","fit_receipt.json"):
            if name not in files: continue
            p=Path(folder)/name
            try:
                meta=json.loads(p.read_bytes())
                fit=meta["fit"] if name=="fit_receipt.json" else meta
                counts[name]+=1
                if fit.get("train_rows") not in (397,429):
                    continue
                counts["at_target"]+=1
                if fit.get("train_ids_hash") not in known:
                    continue
                counts["same_set"]+=1
                key=fit["train_ids_hash"],fit["initialization_seed"]
                if key in keys:
                    matches.append(dict(path=str(p),**keys[key]))
            except (OSError,KeyError,ValueError):errors.append(str(p))
print(json.dumps(dict(root=str(Path.cwd()),counts=counts,matches=matches,errors=errors,
                      proposed_fits=len(keys)),sort_keys=True,indent=2))
