"""Post hoc absolute baselines on fixed, observed training sets; never score prospective acquisitions."""
import os,json,hashlib,csv
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import pandas as pd,numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
D=Path(__file__).resolve().parent;A=D/'analysis'
A.mkdir(exist_ok=True)
R=D.parent
repo=R.parents[1]
src=repo/'dataset/4g_baseline/canonical_4g.csv'
rd=lambda p:json.loads(p.read_text())
P=rd(R/'FROZEN_v1.json')
assert hashlib.sha256(src.read_bytes()).hexdigest()==P['csv_sha256']
split=pd.read_csv(repo/'studies/active_learning/qgeognn_v2_row_small_batch_benchmark/splits/row_seed_157.csv')
allowed=set(split.loc[split.role.isin(['l0','u0']),'sample_id'])
with src.open(encoding='utf-8-sig') as f:
    X={z['sample_id']:[z[k] for k in ['canonical_smiles','PE/EA','Density g/ml','V/ul','Volume of loading solvent/ul','loading solvent']] for z in csv.DictReader(f) if z['sample_id'] in allowed}
assert len(X)==3330
def truth(ids):
    want=set(ids);assert len(want)==len(ids) and want<=allowed
    with src.open(encoding='utf-8-sig') as f:
        d={z['sample_id']:[float(z['V1_ml']),float(z['V2_ml'])] for z in csv.DictReader(f) if z['sample_id'] in want}
    return np.array([d[i] for i in ids],dtype=np.float32).astype(float)
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
molecules=sorted(set(r[0] for r in X.values()))
F=np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(m)) for m in molecules],float)
H=F@F.T;H/=H.diagonal()[None,:]+H.diagonal()[:,None]-H
smiles={m:i for i,m in enumerate(molecules)}
def features(k):
    s,r,d,v,h,l=X[k]
    a,b=map(float,r.split('/'))
    return smiles[s],r,float(b/(a+b)),float(d)*float(v),float(h),l
scores=[]
def evaluate(s,m,j,label,z,y,groups,sd):
    assert z.shape==y.shape and np.all(np.isfinite(z))
    err=z-y
    e=(err/sd)**2
    macro=np.sqrt(pd.Series(e.mean(axis=1)).groupby(groups).mean().mean())
    r2=1-((err**2).sum(axis=0)/((y-y.mean(axis=0))**2).sum(axis=0))
    scores.append(dict(seed=s,method=m,round=j,model=label,macro=macro,row_nrmse=np.sqrt(e.mean()),mae1=abs(err[:,0]).mean(),mae2=abs(err[:,1]).mean(),V1_R2=r2[0],V2_R2=r2[1]))
    return macro
def run(s):
    root=D/'runs'/str(s)
    u=rd(root/'split.json');train=u['L0'];keys=train+u['U0']+u['outer']
    idx={k:i for i,k in enumerate(keys)}
    assert set(keys)<=allowed and len(set(keys))==len(keys)
    g=pd.read_csv(root/'groups.csv',dtype={'id':str}).set_index('id').parent
    groups=g.loc[u['outer']].to_numpy()
    Xt=pd.DataFrame.from_records([features(x) for x in keys])
    cols=Xt[[2,3,4]].to_numpy(float)
    sd_X=cols[:333].std(0);sd_X[sd_X==0]=1
    scaled=(cols-cols[:333].mean(0))/sd_X
    a=Xt.iloc[:,0].to_numpy(int);solv=Xt.iloc[:,5].to_numpy();ratio=Xt.iloc[:,1].to_numpy()
    def kernel(i,j):
        chem=H[np.ix_(a[i],a[j])]
        cond=np.exp(-.5*(cdist(scaled[i],scaled[j],'sqeuclidean')+(solv[i,None]!=solv[j])))
        return chem+cond+chem*cond
    L0y=truth(train)
    y=truth(u['outer']);o=np.array([idx[i] for i in u['outer']])
    sd=np.array(rd(root/'scales.json')['scales'])
    for name in P['B']['methods']+['cap']:
        L=train.copy();target=L0y.copy()
        for j in range(7):
            d=root/name/f'r{j}';model=d/'fit' if j else root/'initial'
            if j:
                if not (d/'done.json').exists():break
                r=rd(d/'reveal.json')
                assert r['ids']==rd(d/'choice.json')['ids']
                L=L+r['ids'];target=np.vstack([target,r['y']])
            spec=rd(model/'spec.json')
            assert L==spec['train_sample_ids'] and not set(groups)&set(g.loc[L]) and len(set(L))==333+32*j
            assert hashlib.sha256(json.dumps(target.tolist(),sort_keys=True,separators=(',',':')).encode()).hexdigest()==spec['L_target']
            i=np.array([idx[k] for k in L])
            mu=target.mean(0)
            anchor=np.broadcast_to(L0y.mean(0),y.shape)
            current=np.broadcast_to(mu,y.shape)
            by_r={v:target[ratio[i]==v].mean(0) for v in np.unique(ratio[i])}
            simple=np.array([by_r.get(x,mu) for x in ratio[o]])
            fit=solve(kernel(i,i)+.1*np.eye(len(L)),target-mu,assume_a='pos')
            z=mu+kernel(o,i)@fit
            q=np.load(model/'pred.npy')[:,[1,4]]
            for k,pred in [('L0mean',anchor),('current_mean',current),('ratio_mean',simple),('kernel',z),('QGeoGNN',q)]:
                m=evaluate(s,name,j,k,pred,y,groups,sd)
                if k=='QGeoGNN':assert np.isclose(m,rd(model/'result.json')['macro'],atol=1e-7)
with threadpool_limits(1):
    for seed in P['B']['seeds']:run(seed)
df=pd.DataFrame(scores)
df.to_csv(A/'simple_rounds.csv',index=False)
out=[]
for (s,name,label),g in df.groupby(['seed','method','model']):
    for n in (3,6):
        if len(g)<n+1:continue
        q=g.sort_values('round').iloc[:n+1]
        v=q.macro.values
        out.append(dict(seed=s,method=name,model=label,horizon=n,initial=v[0],endpoint=v[-1],auc_macro=(v[:-1]+v[1:]).mean()*.5,
            last_r2_1=q.iloc[-1]['V1_R2'],last_r2_2=q.iloc[-1]['V2_R2']))
z=pd.DataFrame(out)
z.to_csv(A/'simple_areas.csv',index=False)
print('各预测方法使用同一选样策略下的实测记录。')
for n,group in z.groupby('horizon'):
    print(n,group.pivot_table(index='model',columns='method',values='auc_macro').round(5).to_string())
print(df[df['round']==0].groupby('model').macro.mean().to_dict())
