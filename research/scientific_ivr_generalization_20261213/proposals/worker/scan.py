"""Freeze L365 identity hashes only, before seeing either new batch."""
from pathlib import Path
import json,os,sys
paths=[];count=0
base=Path.cwd()
for root in sorted(base.iterdir()):
    if not root.is_dir() or root.name in {'environment','wheels','worktree','benchmarks','scientific_ivr_generalization_20261213'}:continue
    for folder,dirs,files in os.walk(root):
        dirs[:]=[x for x in dirs if x not in ('gradient_cache','venv','lib','outbox','acquisition_artifacts','model','__pycache__') and not x.startswith(('release','deploy','source_','.'))]
        if "fit_receipt.json" not in files:continue
        p=Path(folder)/"fit_receipt.json"
        d=json.loads(p.read_bytes())
        count+=1
        if d.get('active_labels')!=365 or d.get('labeled_ids_hash') is None:continue
        paths.append([int(d['seed']),d['labeled_ids_hash'],str(p.relative_to(base))])
print(json.dumps(dict(checked=count,identities=sorted(paths)),sort_keys=True))
