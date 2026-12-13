"""Check matching L365 archives and acquisitions without reading response values."""
from pathlib import Path
import os,sys,json
data=json.loads(sys.argv[1])
counts=[0,0];hits=[];errors=[]
for base in Path('.').iterdir():
    if not base.name.startswith(('numerical_al_','scientific_','llm_numerical_','lmabo_','purellm_')):continue
    for folder,dirs,files in os.walk(base):
        dirs[:]=[d for d in dirs if not d.startswith(('release','source_','.','deploy','__pycache__','venv','outbox','wheels','lib','model','acquisition_artifacts','contexts'))]
        if 'fit_receipt.json' not in files:continue
        p=Path(folder)
        try:
            r=json.loads((p/'fit_receipt.json').read_bytes())
            counts[0]+=1
            if r.get('active_labels')!=365:continue
            counts[1]+=1
            s=str(r['seed'])
            if s not in data or r['labeled_ids_hash']!=data[s][1]['labeled_ids_hash']:continue
            hits.append(dict(seed=s,node=str(p),method=r['method'],bank=(p/'acquisition_artifacts/gradient_bank.npy').is_file(),same_checkpoint=r['fit']['checkpoint_sha256']==data[s][1]['checkpoint_sha256'],selection='selection_receipt.json' in files))
        except (KeyError,ValueError,OSError):errors.append(str(p))
print(json.dumps(dict(root=str(Path.cwd()),total=counts[0],l365=counts[1],hits=hits,errors=errors)))
