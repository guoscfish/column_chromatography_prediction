"""从已存预测、实测值和选样记录复算误差及耗液量。"""
from pathlib import Path
import csv,json,hashlib,itertools
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
R=D.parent
REPO=R.parents[1]
A=D/'analysis'
A.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def dump(name,frame):
    tmp=A/(name+'.tmp')
    frame.to_csv(tmp,index=False,float_format='%.12g')
    tmp.replace(A/(name+'.csv'))
P=read(R/'FROZEN_v1.json')
# The saved predictions predate the directory move. Match each run to one
# complete set of source versions, including its own selector.
versions = {
    ("437f3688d418f05a1a076a4a2efe48ccfaef625064bc74e33e006f864a3f656b",
     "48340d6a59c404d0f0dd5cc9ba11cfa355ead552a32dbdaf0a9cbe5424c87a04"):
        "d07ca851bd396d788609d2e58824d3dd0699c21fba800cdbaf92fc6cb7dd9c2e",
    (sha(D/"fit.py"), sha(D/"input.sha256")): sha(D/"acquire.py"),
}
methods=P['B']['methods']+['cap']
p=REPO/'studies/active_learning/qgeognn_v2_row_small_batch_benchmark/splits/row_seed_157.csv'
src=REPO/'dataset/4g_baseline/canonical_4g.csv'
assert sha(p)==P['row157_sha256'] and sha(src)==P['csv_sha256']
allow=[r['sample_id'] for r in csv.DictReader(p.open()) if r['role'] in ['l0','u0']]
assert len(set(allow))==3330
set0=set(allow)
def truth(keys):
    want=set(keys)
    assert len(want)==len(keys) and want<=set0
    with src.open(encoding='utf-8-sig') as f:
        cache={r['sample_id']:(float(r['V1_ml']),float(r['V2_ml']),float(r['Flow mL/min']),float(r['t2']),r['source_row_1based']) for r in csv.DictReader(f) if r['sample_id'] in want}
    y=np.array([cache[k][:2] for k in keys])
    v=np.array([cache[k][2] for k in keys])
    assert np.min(v)>0 and np.allclose(y[:,1],v*np.array([cache[k][3] for k in keys])/1200,atol=1e-5)
    return y,v,[cache[k][-1] for k in keys]
def cost(y,v,fill=0):
    bad=(y[:,0]<0)|(y[:,1]<y[:,0])
    z=np.where(bad,fill,y[:,1])
    return z,z/v,bad
def score(y,pred,scale,group,hard):
    e=pred[:,[1,4]].astype(float)-y
    row=np.mean((e/scale)**2,axis=1)
    a=pd.DataFrame({'parent':group,'mse':row,'abs_V1':abs(e[:,0]),'abs_V2':abs(e[:,1]),'bias_V1':e[:,0],'bias_V2':e[:,1]})
    m=a.groupby('parent').mean()
    if hard is None:hard=set(m[m.mse>=m.mse.quantile(.75)].index)
    r={'macro':np.sqrt(m.mse.mean()),'row_nrmse':np.sqrt(row.mean()),'hard':np.sqrt(m.loc[m.index.isin(hard),'mse'].mean()),'n_hard':len(hard),'n_outer_parents':len(m),'n_outer_rows':len(a)}
    for i in range(2):
        k='V'+str(i+1)
        r[k+'_r2']=1-np.square(e[:,i]).sum()/np.square(y[:,i]-y[:,i].mean()).sum()
        r[k+'_rmse']=np.sqrt(np.square(e[:,i]).mean())
        r[k+'_mae']=np.mean(abs(e[:,i]))
        r[k+'_mae_parent']=m['abs_'+k].mean()
    return r,m.reset_index(),hard
def validate_fit(d,ids,val,outer,basehash):
    s=read(d/'spec.json');r=read(d/'result.json');f=r['fit']
    assert r['spec']==digest(s) and ids==s['train_sample_ids'] and s['validation_sample_ids']==val and s['prediction_ids']==outer
    assert f['initialization_hash']==basehash and f['epochs_run']==400 and f['train_rows']==len(ids) and f['test_labels_used_for_fit_or_checkpoint_selection']==0
    assert sha(d/'pred.npy')==r['pred_sha'] and sha(d/'predictions.csv.gz')==f['prediction_sha256']
    if (d/'best.pt').exists():assert sha(d/'best.pt')==f['checkpoint_sha256']
    assert set(read(d/'permutation.json'))==set(ids)
    curve=pd.read_csv(d/'history.csv')
    assert len(curve)==400 and int(curve.validation_selection_score.argmin())+1==f['best_epoch']
    return r
def step(x,y,t):
    if t>x[-1]+1e-9:return np.nan
    return y[np.searchsorted(x,t+1e-10,side='right')-1]
def area(x,y,limit):
    if limit<=0 or limit>x[-1]+1e-9:return np.nan
    return np.diff(np.minimum(x,limit))@y[:-1]/limit
curves=[];selections=[];parents=[]
for seed in P['B']['seeds']:
    root=D/'runs'/str(seed)
    if not (root/'initial/result.json').exists():
        raise FileNotFoundError(f'缺少第 {seed} 组的起始预测，请使用本机保存的 runs 目录。')
    split=read(root/'split.json')
    assert split['protocol']==sha(R/'FROZEN_v1.json')
    selector = versions[split['source'], split['inputs']]
    assert split['seed']==seed and split['uuid']==P['gpu']
    tab=pd.read_csv(root/'groups.csv')
    keys=tab.id.tolist()
    group=dict(zip(keys,tab.parent))
    assert keys==allow
    L0,U0,va,out=[split[k] for k in ['L0','U0','early','outer']]
    assert len(L0)==333 and len(set(L0+U0+va+out))==len(L0+U0+va+out)==3330
    groups=lambda ids:[group[k] for k in ids]
    sets=[set(groups(q)) for q in (L0+U0,va,out)]
    assert all(not x&y for x,y in itertools.combinations(sets,2))
    y0=truth(L0)[0]
    y=truth(out)[0]
    spec=read(root/'scales.json')
    sd=y0.astype('f').std(0).astype(float)
    assert np.allclose(sd,spec['scales'],rtol=1e-6)
    scale=np.array(spec['scales'])
    init=read(root/'initial/result.json')
    initial=init['fit']['initialization_hash']
    r0=validate_fit(root/'initial',L0,va,out,initial)
    m0,a,hard=score(y.astype('f'),np.load(root/'initial/pred.npy'),scale,groups(out),None)
    assert np.isclose(r0['macro'],m0['macro'],atol=1e-7)
    parents.append(a.assign(seed=seed,method='initial',round=0))
    if not (root/'margin.json').exists():continue
    margin=read(root/'margin.json')
    assert margin['l0']==L0 and np.isclose(max(0.,np.percentile(y0.astype('f')[:,1]-np.array(margin['oof']),80)),margin['margin'])
    cal={}
    for k in range(3):
        d=root/f'cal{k}';s=read(d/'spec.json')
        a,b,c=s['train_sample_ids'],s['validation_sample_ids'],s['prediction_ids']
        validate_fit(d,a,b,c,initial)
        assert set(a+b+c)==set(L0) and len(a+b+c)==333 and not set(groups(a+b))&set(groups(c)) and not set(groups(a))&set(groups(b))
        cal.update(dict(zip(c,np.load(d/'pred.npy')[:,4])))
    assert [cal[k] for k in L0]==margin['oof']
    for method in methods:
        L=L0.copy();U=U0.copy();srcdir=root/'initial';r=r0
        mL=mins=raw=fill120=time120=invalid=0.
        curves.append(dict(seed=seed,method=method,round=0,added=0,L=333,mL=0,minutes=0,raw_mL=0,mL120=0,minutes120=0,invalid=0,L0mean=spec['L0meanV2'],**m0))
        for j in range(1,7):
            d=root/method/f'r{j}'
            if not (d/'done.json').exists():break
            seal=read(d/'done.json');sel=read(d/'choice.json');rev=read(d/'reveal.json')
            assert sel['spec']['script']==selector and sel['spec']['L']==L and sel['spec']['U']==U
            assert sel['spec']['source']==r['fit']['checkpoint_sha256'] and sel['spec']['method']==method
            assert sha(d/'choice.json')==rev['selection'] and sel['ids']==rev['ids'] and seal['reveal']==sha(d/'reveal.json')
            assert sha(d/'fit/result.json')==seal['receipt'] and sha(d/'q50.npy')==sel['q50_hash']
            idx=np.array(sel['indices']);ids=sel['ids']
            assert len(ids)==len(set(ids))==32 and [U[i] for i in idx]==ids and sel['id_hash']==digest(ids)
            assert groups(ids)==sel['groups'] and set(ids)<=set(U)
            if method in ['safe','cap']:assert max(pd.Series(groups(ids)).value_counts())<=max(sel['levels'])==2
            q=np.load(d/'q50.npy')
            assert q.shape==(len(U),2) and np.allclose(np.maximum(q[idx,1],spec['floor'])+10,sel['pred_cost'])
            if method=='cheap':assert np.array_equal(np.argsort(np.maximum(q[:,1],spec['floor'])+10,kind='stable')[:32],idx)
            if method=='random':assert np.array_equal(np.random.default_rng(seed+100000*j).choice(len(U),32,replace=False),idx)
            if method=='ivr':assert read(d/'parity.json')['matched_all_32']
            if method not in ('cheap','random'):
                bank=read(srcdir/'bank/seal.json')
                assert bank['spec']['L']==digest(L) and bank['spec']['U']==digest(U) and bank['spec']['source']==sel['spec']['source']
                if (srcdir/'bank/J.npy').exists():assert sha(srcdir/'bank/J.npy')==bank['sha']
            ya,fa,lines=truth(ids);z,t,bad=cost(ya,fa);w,t2,_=cost(ya,fa,120)
            assert np.array_equal(ya.astype('f'),rev['y']) and np.allclose(rev['flow'],fa)
            mL+=z.sum();mins+=t.sum();raw+=ya[:,1].sum();fill120+=w.sum();time120+=t2.sum();invalid+=int(bad.sum())
            for k,uid in enumerate(ids):
                selections.append(dict(seed=seed,method=method,round=j,order=k+1,id=uid,parent=group[uid],source_row=lines[k],q50_V1=q[idx[k],0],q50_V2=q[idx[k],1],
                    predicted_cost=sel['pred_cost'][k],margin=margin['margin'] if method=='safe' else 0.,gain=sel['gains'][k] if sel['gains'] else np.nan,
                    revealed_V1=ya[k,0],revealed_V2=ya[k,1],flow=fa[k],cost=z[k],minutes=t[k],invalid=int(bad[k]),new_parent=group[uid] not in set(groups(L))))
            L+=ids;U=[u for u in U if u not in set(ids)]
            assert seal['L']==digest(L) and seal['U']==digest(U)
            srcdir=d/'fit';r=validate_fit(srcdir,L,va,out,initial)
            assert r['start']>=sel['time']
            v=np.load(srcdir/'pred.npy')
            rr,ind,_=score(y.astype('f'),v,scale,groups(out),hard)
            assert np.isclose(rr['macro'],r['macro'],atol=1e-7) and np.isclose(rr['row_nrmse'],r['outer']['combined_normalized_rmse'],atol=1e-6)
            curves.append(dict(seed=seed,method=method,round=j,added=32*j,L=len(L),mL=mL,minutes=mins,raw_mL=raw,mL120=fill120,minutes120=time120,invalid=invalid,
                L0mean=spec['L0meanV2'],batch_parents=len(set(groups(ids))),seen_parents=len(set(groups(L))),max_same=max(pd.Series(groups(ids)).value_counts()),
                prediction_bias=float(np.mean(q[idx,1]-ya[:,1])),V2_mae_on_batch=float(np.mean(abs(q[idx,1]-ya[:,1]))),
                selection_s=sel['duration']-sel['bank_or_load'],bank_or_load_s=sel['bank_or_load'],fit_s=r['end']-r['start'],**rr))
            parents.append(ind.assign(seed=seed,method=method,round=j))
c=pd.DataFrame(curves)
assert len(c)
for add in [10,30]:
    c['mLplus'+str(add)]=c.mL+c.added*add
c['fixed_duration']=c.added
dump('rounds',c);dump('reveals',pd.DataFrame(selections))
dump('parents',pd.concat(parents))
axes=['mL','minutes','mLplus10','mLplus30','mL120','minutes120','fixed_duration']
areas=[]
# No extrapolation: handle observed count AULC, post-batch staircases and overlap independently.
for end in range(1,7):
    for scope,ms in [('core',methods[:5]),('full',methods)]:
        for seed,block in c[c['round']<=end].groupby('seed'):
            q=block[block.method.isin(ms)]
            if len(q)!=len(ms)*(end+1):continue
            common={ax:float(q.groupby('method')[ax].max().min()) for ax in axes}
            for m in ms:
                z=q[q.method==m].sort_values('round')
                y=z.macro.values
                info=dict(seed=seed,horizon=end,scope=scope,method=m)
                r=dict(**info,endpoint=y[-1],spent=z.mL.iloc[-1],spent_min=z.minutes.iloc[-1],invalid=z.invalid.iloc[-1])
                for name in ['macro','row_nrmse','hard','V1_mae','V2_mae','V1_r2','V2_r2']:
                    zz=z[name].values
                    r['auc_'+name]=float((zz[:-1]+zz[1:]).mean()/2)
                for ax in axes:
                    x=z[ax].values;limit=common[ax]
                    assert np.all(np.diff(x)>=0)
                    r['limit_'+ax]=limit
                    r['step_'+ax]=area(x,y,limit)
                    r['end_'+ax]=step(x,y,limit)
                areas.append(r)
ar=pd.DataFrame(areas)
dump('areas',ar)
print(f"已核对 {c.seed.nunique()} 组划分，共 {len(selections)} 次选样。")
