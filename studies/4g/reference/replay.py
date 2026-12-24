"""Local CPU worker, deterministic and resumable with a protocol/code/input lock."""
from pathlib import Path
from datetime import datetime
from time import perf_counter
from io import BytesIO
import json,os,platform,traceback,sys
import numpy as np
import pandas as pd
import sklearn,rdkit
from panels import HERE,ROOT,CFG,DOMAINS,P,REG,atom,csvwrite,sha,entry,panel,audit,digest
from methods import Predictor,features,splits,protocols

def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def dump(d):
    return json.dumps(d,sort_keys=True,ensure_ascii=False,indent=2)
def key(domain,scheme,seed,fold):
    return {'domain':domain,'split':scheme,'seed':int(seed),'fold':fold}
def scoring(logs,targets):
    """Pure scorer. Decision logs are already finalized, and there is no selector callback."""
    rows=[]
    for line in logs:
        tgt=targets[line['pid']]
        for i,(ratio,sid,v1,v2) in enumerate(tgt):
            a,b=line[f'pred_V1_{i}'],line[f'pred_V2_{i}']
            row={k:v for k,v in line.items() if not k.startswith('pred_')}
            row.update(target=ratio,target_id=sid,V1=v1,V2=v2,pred_V1=a,pred_V2=b,
                       err_V1=abs(v1-a),err_V2=abs(v2-b),err_W=abs((v2-v1)-(b-a)),err_E=0.5*(abs(v1-a)+abs(v2-b)))
            rows.append(row)
    return pd.DataFrame(rows)

def worker(label,el,y,ids,x,t,i,j,tag,out):
    domain=label['domain']; fold=label['fold']; seed=label['seed']; scheme=label['split']
    base=out/f'{domain}_{scheme}_{seed}_{fold}'
    receipt=base/'done.json'
    if receipt.exists():
        prior=json.loads(receipt.read_text())
        assert prior['tag']==tag
        for name,digest0 in prior['hashes'].items():assert sha(base/name)==digest0
        return prior
    stamp=now()
    t0=perf_counter()
    temp_seed=seed+10000*fold
    assert not set(el.pid.iloc[i])&set(el.pid.iloc[j])
    assert not set(ids[i].ravel())&set(ids[j].ravel())
    perm=np.r_[i,j]
    model=Predictor(x[perm],t[np.ix_(perm,perm)],y[i].copy(),temp_seed)
    _,meta,grid=entry(domain)
    archive=BytesIO()
    np.savez_compressed(archive,**model.archive(),train_index=i,eval_index=j)
    atom(base/'fit.npz',archive.getvalue())
    csvwrite(base/'ids.csv',[dict(pid=el.pid[h],sid=el.sid[h],role=role,ratio=g,sample_id=ids[h,a])
        for role,ix in [('history',i),('evaluation',j)] for h in ix for a,g in enumerate(grid)])
    decisions=[]
    for z,h in enumerate(j):
        first=[]
        def reveal(k):
            if not (0<=k<len(meta['queries'])):raise AssertionError('access to hidden target')
            return y[h,k].copy()
        for method,act,k,w in protocols(model.q):
            a,v,pred=model.run(z,method,reveal,act,k)
            if method in ['active','planned2','feedback2']:first.append(a[0])
            d=dict(**label,pid=el.pid[h],sid=el.sid[h],method=method,variant=k,weight=w,n=len(a),V2_proxy=sum(q[1] for q in v.values()))
            for step in [1,2]:
                has=len(a)>=step
                if has: c=a[step-1]
                d.update({f'query{step}':grid[c] if has else '',f'id{step}':ids[h,c] if has else '',
                          f'V1_seen{step}':v[c][0] if has else None,f'V2_seen{step}':v[c][1] if has else None})
            for kt in range(2):d.update({f'pred_V1_{kt}':pred[kt,0],f'pred_V2_{kt}':pred[kt,1]})
            decisions.append(d)
        assert len(first)==3 and len(set(first))==1
    csvwrite(base/'decisions.csv',decisions)
    # Each counterfactual policy has finished before the external scorer is given targets.
    targets={el.pid[h]:[(grid[k],ids[h,k],*y[h,k]) for k in (-2,-1)] for h in j}
    scores=scoring(decisions,targets)
    metrics=['err_V1','err_V2','err_W','err_E','V2_proxy']
    assert np.allclose(scores.groupby(['pid','method']).weight.sum().to_numpy(),2)
    avg=scores[metrics].mul(scores.weight,axis=0).groupby(scores.method).sum()/(2*len(j))
    csvwrite(base/'metrics.csv',avg.reset_index())
    buf=BytesIO()
    scores.to_csv(buf,index=False,float_format='%.14g',compression={'method':'gzip','mtime':1})
    atom(base/'scored.csv.gz',buf.getvalue())
    hashes={p.name:sha(p) for p in [base/n for n in ['fit.npz','ids.csv','decisions.csv','metrics.csv','scored.csv.gz']]}
    metaout=dict(**label,tag=tag,version=CFG['version'],random_state=temp_seed,start=stamp,end=now(),seconds=perf_counter()-t0,
              n_train=len(i),n_eval=len(j),decision_rows=len(decisions),hashes=hashes)
    atom(receipt,dump(metaout))
    return metaout

def main():
    assert __debug__
    versions={k:v.__version__ for k,v in dict(numpy=np,pandas=pd,rdkit=rdkit,sklearn=sklearn).items()}
    versions.update(python=sys.version,platform=platform.platform(),device='CPU')
    files=['panels.py','methods.py','replay.py','smoke.py','protocol_v1.json']
    hashes={f:sha(HERE/f) for f in files}
    hashes.update({r['source_file']:r['source_sha256'] for d,r in REG.items() if d in DOMAINS})
    meta=DOMAINS['4g']
    hashes.update({meta['source']:meta['source_sha'],meta['split']:meta['split_sha']})
    env=dict(environment=versions,hashes=hashes,run='A-local-v1',groups='parent or scaffold',counterfactual=True)
    tag=digest(dump(env),32)
    out=HERE/'runtime'/tag
    out.mkdir(exist_ok=True,parents=True)
    atom(out/'manifest.json',dump(env))
    print(now(),tag,versions,flush=True)
    audit()
    ledger=[]; errors=[]
    for d in [*DOMAINS,'4g_short']:
        try:
            el,y,ids,_,_=panel(d)
            x,t=features(el)
            for scheme,seeds in [('parent',CFG['seeds']),('scaffold',[157])]:
                for seed in seeds:
                    folds=list(splits(el,seed,scheme=='scaffold'))
                    assert sorted(np.concatenate([j for _,j in folds]))==list(range(len(el)))
                    for fold,(i,j) in enumerate(folds,1):
                        label=key(d,scheme,seed,fold)
                        row=worker(label,el,y,ids,x,t,i,j,tag,out)
                        ledger.append({k:v for k,v in row.items() if k!='hashes'})
                        csvwrite(out/'ledger.csv',ledger)
                    print(now(),d,scheme,seed,'complete folds',len(ledger),flush=True)
        except Exception:
            failure=dict(domain=d,time=now(),exception=traceback.format_exc())
            errors.append(failure)
            atom(out/'failures.json',dump(errors))
            print(failure,flush=True)
    if errors: raise RuntimeError('Partial run, see failures.json')
    atom(out/'completed.json',dump(dict(tag=tag,folds=len(ledger),runtime_seconds=sum(z['seconds'] for z in ledger),done=now())))
    atom(HERE/'ACTIVE_RUN.txt',tag+'\n')
    csvwrite(HERE/'fold_ledger.csv',ledger)
    atom(HERE/'ENVIRONMENT.json',dump(env))
if __name__=='__main__':main()
