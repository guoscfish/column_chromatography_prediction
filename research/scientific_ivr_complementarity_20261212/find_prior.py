"""Find exact ordered candidate states without reading any response values."""
import json
import sys
from pathlib import Path
import os
from collections import Counter


def expected():
    from research.scientific_ivr_complementarity_20261212 import revision_replay as rev
    targets=[]
    for seed in rev.SEEDS:
        ids=rev.orig.admission.formal_partition(seed).sample_id.astype(str).to_numpy()
        for budget in (429,525):
            p=rev.paths(rev.GPFS,seed,budget)
            d=rev.read(p.audit/'decision.json')
            fit=rev.read(p.scientific/'fit_receipt.json')
            l,u=(rev.orig.phase_integrity.checked_array(p.scientific,fit,name) for name in ('labeled_indices','unlabeled_indices'))
            chosen=[ids[i] for i in u[d['batch']]]
            assert d['batch_ids']==chosen
            targets.append(dict(seed=seed,active_labels=budget+32,method='D',
                              labeled_ids_hash=rev.orig.stable_hash(ids[l].tolist()+chosen)))
        for i in range(6,11):
            receipt=rev.GPFS/rev.STUDY/'switch/receipts'/f'seed_{seed}_L{333+i*32}.json'
            if receipt.exists():
                targets.append(dict(seed=seed,active_labels=333+i*32,method='S3N',
                                    labeled_ids_hash=rev.read(receipt)['labeled_ids_hash']))
    print(json.dumps(targets))


def check(gpfs):
    expected=json.load(sys.stdin)
    counts=Counter()
    matches=[]
    errors=[]
    for root in gpfs.iterdir():
        if not root.name.startswith(('numerical_al_','scientific_active_','llm_numerical_','lmabo_','purellm_')):
            continue
        for folder,dirs,files in os.walk(root):
            dirs[:]=[d for d in dirs if not (d.startswith(('release','source_','.','deploy','__pycache__','venv','outbox','wheels','lib','gradient_cache')) or d in ('model','acquisition_artifacts','contexts'))]
            if 'fit_receipt.json' not in files: continue
            path=Path(folder)/'fit_receipt.json'
            try:
                d=json.loads(path.read_bytes())
            except (OSError,ValueError):
                errors.append(str(path.relative_to(gpfs)))
                continue
            if d.get('active_labels') not in (461,525,557,589,621,653): continue
            counts[d['active_labels']]+=1
            for y in expected:
                if all(d.get(k)==y[k] for k in ['seed','active_labels','labeled_ids_hash']):
                    matches.append(dict(**y,source=str(path.relative_to(gpfs))))
    print(json.dumps(dict(studied=len(expected),read_counts=counts,matches=matches,errors=errors)))


if __name__=='__main__':
    if len(sys.argv)==1:
        expected()
    else:
        check(Path(sys.argv[1]))
