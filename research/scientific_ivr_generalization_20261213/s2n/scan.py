"""Search only run metadata, leaving model weights, truths and individual predictions untouched."""
from pathlib import Path
from collections import Counter
import os,sys,json,hashlib

anchors = {str(r["seed"]):r for r in json.loads(sys.argv[1])["rows"]}
by_checkpoint = {row["checkpoint_sha256"]:s for s,row in anchors.items()}
counts = Counter()
hits,banks,acquisitions,errors = [],[],[],[]
def failed(e):
    errors.append(e.filename)
for base in sorted(Path(".").iterdir()):
    if not base.is_dir() or base.name in ("environment","wheels","worktree"):
        continue
    for folder,dirs,files in os.walk(base,onerror=failed):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__","model","venv","mpl","outbox",".git"))
        root = Path(folder)
        if "fit_receipt.json" in files:
            path = root/"fit_receipt.json"
            try:
                raw = path.read_bytes()
                meta = json.loads(raw)
                counts["fits"] += 1
                if meta.get("active_labels")==429:
                    counts["L429"] += 1
                    seed = str(meta["seed"])
                    a = anchors.get(seed)
                    if a and a["labeled_ids_hash"]==meta["labeled_ids_hash"]:
                        hits.append(dict(seed=seed,node=folder,method=meta["method"],
                            identical_receipt=hashlib.sha256(raw).hexdigest()==a["fit_receipt_sha256"],
                            same_checkpoint=meta["fit"]["checkpoint_sha256"]==a["checkpoint_sha256"],
                            same_pool=meta["pool_ids_hash"]==a["pool_ids_hash"],
                            bank=(root/"acquisition_artifacts/gradient_bank.npy").is_file()))
            except (KeyError,OSError,ValueError):errors.append(str(path))
        if "selection_receipt.json" in files:
            path = root/"selection_receipt.json"
            try:
                meta = json.loads(path.read_bytes())
                counts["selections"] += 1
                acq = meta.get("acquisition_contract",{})
                seed = by_checkpoint.get(acq.get("source_checkpoint_sha256"))
                if seed:
                    acquisitions.append(dict(seed=seed,node=folder,method=acq["method"]))
            except (KeyError,OSError,ValueError):errors.append(str(path))
        if "gradient" in root.name:
            for name in sorted(files):
                if not name.endswith(".json") or len(name)!=69:
                    continue
                path=root/name
                try:
                    meta=json.loads(path.read_bytes())
                    counts["gradient_keys"] += 1
                    seed=by_checkpoint.get(meta.get("input",{}).get("checkpoint_sha256"))
                    if seed:
                        banks.append(dict(seed=seed,key=str(path),has_array=path.with_suffix(".npy").is_file()))
                except (KeyError,OSError,ValueError):errors.append(str(path))
print(json.dumps(dict(root=str(Path.cwd()),counts=counts,hits=hits,acquisitions=acquisitions,
                      banks=banks,errors=errors),indent=2,sort_keys=True))
