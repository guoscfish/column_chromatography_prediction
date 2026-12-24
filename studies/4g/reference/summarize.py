"""Load sealed local folds, verify model-independent invariants, compute paired contrasts."""
import json,gzip
import pandas as pd
import numpy as np
from panels import HERE,CFG,DOMAINS,entry,panel,sha,csvwrite,atom
from pathlib import Path
from itertools import combinations

METRICS=['err_V1','err_V2','err_W','err_E','V2_proxy']
GROUP=['domain','split','seed']
UNIT=GROUP+['fold','pid','sid']
METHODS=['median0','structure0','trees0','copy','median','ols','scale','fixed','random','global','active','perm','ols2','fixed2','random2','global2','planned2','feedback2','ols_095','ols_105']
CONTRASTS=[
 ('fixed','structure0'),('active','fixed'),('feedback2','planned2'),
 ('fixed','trees0'),('ols','structure0'),('median','structure0'),('fixed','ols'),('fixed','median'),('fixed','perm'),
 ('random','fixed'),('global','fixed'),('active','global'),('active','ols'),('fixed2','fixed'),
 ('ols2','ols'),('fixed2','ols2'),('feedback2','fixed2'),('feedback2','global2'),('feedback2','active'),
 ('feedback2','ols2'),('ols_095','ols'),('ols_105','ols'),('fixed','hindsight1'),('planned2','hindsight2_same_first'),
 ('fixed2','hindsight2')]
def tagdir():
    tag=(HERE/'ACTIVE_RUN.txt').read_text().strip()
    out=HERE/'runtime'/tag
    assert json.loads((out/'completed.json').read_text())['tag']==tag
    return out
def sealcheck():
    out=tagdir()
    manifest=json.loads((out/'manifest.json').read_text())
    for f,h in manifest['hashes'].items():
        p=HERE/f
        if p.exists():assert sha(p)==h
    ledger=pd.read_csv(out/'ledger.csv')
    assert len(ledger)==120 and (ledger.groupby(GROUP).size()==5).all()
    logs=[]
    for domain,rows in ledger.groupby('domain'):
        el,y,ids,_,_=panel(domain)
        grid=entry(domain)[-1]
        df=pd.DataFrame([dict(index=ids[h,k],pid=el.pid[h],sid=el.sid[h],ratio=g,V1=y[h,k,0],V2=y[h,k,1])
                         for h in range(len(el)) for k,g in enumerate(grid)]).set_index('index')
        for r in rows.itertuples():
            path=out/f'{r.domain}_{r.split}_{r.seed}_{r.fold}'
            done=json.loads((path/'done.json').read_text())
            for f,h in done['hashes'].items():assert sha(path/f)==h
            s=pd.read_csv(path/'scored.csv.gz',dtype={'pid':str,'sid':str,'target_id':str,'id1':str,'id2':str})
            wh=pd.read_csv(path/'ids.csv',dtype=str)
            tr=wh[wh.role=='history']
            te=wh[wh.role=='evaluation']
            assert not set(tr.pid)&set(te.pid)
            assert set(tr.pid)|set(te.pid)==set(el.pid)
            assert set(s.pid)==set(te.pid)
            assert set(s.method)==set(METHODS)
            assert set(s.target)==set(grid[-2:])
            assert s.groupby(['pid','method','target']).weight.sum().sub(1).abs().max()<1e-9
            assert s.groupby('pid').method.nunique().min()==len(METHODS)
            assert np.allclose(s[['id1','id2']].notna().sum(axis=1),s.n)
            assert np.allclose(s.V2_seen1.fillna(0)+s.V2_seen2.fillna(0),s.V2_proxy)
            assert not (s.id1==s.id2).any()
            for field,ratio,vk,wk in [('target_id','target','V1','V2'),('id1','query1','V1_seen1','V2_seen1'),('id2','query2','V1_seen2','V2_seen2')]:
                u=s[s[field].notna()]
                v=df.loc[u[field]]
                assert (v[['pid','sid','ratio']].to_numpy()==u[['pid','sid',ratio]].to_numpy()).all()
                assert np.allclose(v[['V1','V2']].to_numpy(),u[[vk,wk]].to_numpy())
                if field!='target_id':assert not set(u[ratio])&set(grid[-2:])
            assert np.allclose((s.pred_V1-s.V1).abs(),s.err_V1)
            assert np.allclose((s.pred_V2-s.V2).abs(),s.err_V2)
            assert np.allclose(((s.pred_V2-s.pred_V1)-(s.V2-s.V1)).abs(),s.err_W)
            assert np.allclose((s.err_V1+s.err_V2)/2,s.err_E)
            a=s[s.method.isin(['planned2','feedback2','active'])]
            assert a.groupby('pid').id1.nunique().max()==1
            assert (s[s.method=='fixed'].query1==grid[-3]).all()
            # Every selected operational policy must use the exact same predictor as that randomized action.
            b=s[s.method.isin(['random','random2','fixed','global','active','fixed2','global2','planned2','feedback2'])].copy()
            b['pair']=b.apply(lambda a:'|'.join(sorted([a.id1,'-' if pd.isna(a.id2) else a.id2])),axis=1)
            assert b.groupby(['target','pid','pair'])['err_E'].agg(lambda q:q.max()-q.min()).max()<1e-9
            logs.append(s)
        print('PASS',domain,'all IDs, role boundaries, query counts, identical first, identical conditional predictor, endpoint scores and probabilities',flush=True)
    s=pd.concat(logs,ignore_index=True)
    assert (s.groupby(GROUP+['pid']).fold.nunique()==1).all()
    return s

def aggregate(s):
    u=s[UNIT+['method','target']].copy()
    u[METRICS]=s[METRICS].mul(s.weight,axis=0)
    a=u.groupby(UNIT+['method','target'],as_index=False)[METRICS].sum()
    g=a.groupby(UNIT+['method'],as_index=False)[METRICS].mean()
    # Post hoc only, optimistic loss lower bounds for the same fixed predictor.
    random=s[s.method.isin(['random','random2'])].copy().fillna({'query2':'-'})
    random=random.groupby(UNIT+['method','query1','query2'],as_index=False)[METRICS].mean()
    first=s[s.method=='active'][UNIT+['query1']].drop_duplicates().rename(columns={'query1':'first'})
    r=random.merge(first,on=UNIT,validate='many_to_one')
    h=[]
    for label,mask in [('hindsight1',r.method=='random'),('hindsight2',r.method=='random2'),
                       ('hindsight2_same_first',(r.method=='random2')&((r['first']==r.query1)|(r['first']==r.query2)))]:
        z=r[mask].sort_values(['err_E','query1','query2']).drop_duplicates(UNIT).copy()
        z['method']=label
        h.append(z[g.columns])
    g=pd.concat([g,*h],ignore_index=True)
    return g,a,random
def paired(g):
    result=[]
    for keys,z in g.groupby(GROUP):
        tx=z.pivot(index=['fold','pid'],columns='method',values=METRICS)
        assert tx.notna().all().all()
        n=len(tx)
        folds=tx.index.get_level_values('fold').values
        rng=np.random.default_rng(157)
        ix=rng.integers(n,size=(5000,n))
        for new,ref in CONTRASTS:
            for m in METRICS:
                x=tx[m][new].values
                y=tx[m][ref].values
                delta=x-y
                ci=np.quantile(delta[ix].mean(axis=1),[0.025,0.975])
                leave=[delta[folds!=k].mean() for k in sorted(set(folds))]
                loo=(delta.sum()-delta)/(n-1)
                v=(x.mean()/y.mean()-1)*100 if y.mean()>0 else np.nan
                result.append(dict(**dict(zip(GROUP,keys)),method=new,reference=ref,metric=m,parents=n,
                             mean_new=x.mean(),mean_ref=y.mean(),difference=delta.mean(),relative_pct=v,
                             n_better=(delta<-1e-9).sum(),n_same=(np.abs(delta)<=1e-9).sum(),n_worse=(delta>1e-9).sum(),
                             median_delta=np.median(delta),ci_low=ci[0],ci_high=ci[1],drop_fold_min=min(leave),
                             drop_fold_max=max(leave),drop_parent_min=loo.min(),drop_parent_max=loo.max(),
                             **{'w_o_fold_'+str(i):x for i,x in enumerate(leave,1)}))
    return pd.DataFrame(result)
def writez(p,d):
    atom(HERE/p,gzip.compress(d.to_csv(index=False,float_format='%.12g').encode(),mtime=0))
def main():
    if (HERE/'ACTIVE_RUN.txt').exists():
        s=sealcheck()
    else:
        s=pd.read_csv(HERE/'actions_all.csv.gz',dtype={'pid':str,'sid':str,'id1':str,'id2':str,'target_id':str})
        assert not s.empty and set(s.method)==set(METHODS)
        assert np.allclose((s.pred_V1-s.V1).abs(),s.err_V1)
        assert np.allclose((s.pred_V2-s.V2).abs(),s.err_V2)
    g,a,r=aggregate(s)
    diff=paired(g)
    def primary(x):return x[(x.split=='parent')&(x.seed==157)]
    f=primary(s)
    csvwrite(HERE/'actions_157.csv',f)
    if (HERE/'ACTIVE_RUN.txt').exists():
        writez('actions_all.csv.gz',s)
    csvwrite(HERE/'parent_errors.csv',g)
    csvwrite(HERE/'paired.csv',diff)
    csvwrite(HERE/'per_target.csv',a.groupby(GROUP+['method','target'],as_index=False)[METRICS].mean())
    csvwrite(HERE/'per_action.csv',r.groupby(GROUP+['method','query1','query2'],as_index=False)[METRICS].mean())
    by=g.groupby(GROUP+['method'],as_index=False)[METRICS].mean()
    by['parents']=g.groupby(GROUP+['method']).pid.nunique().values
    csvwrite(HERE/'overview.csv',by)
    csvwrite(HERE/'primary.csv',primary(by))
    csvwrite(HERE/'decisions_by_condition.csv',f[f.method.isin(['active','global','global2','planned2','feedback2'])].groupby(
        ['domain','method','query1','query2'],dropna=False).pid.nunique().reset_index(name='n'))
    w=f[f.method.isin(['active','fixed','fixed2','planned2','feedback2','ols','structure0'])].fillna({'query1':'-','query2':'-'})
    w=w.groupby(['domain','pid','fold','method','query1','query2'],as_index=False)[METRICS].mean()
    both=w.pivot(index=['domain','pid','fold'],columns='method',values=METRICS+['query1','query2'])
    both.columns=['_'.join(v) for v in both.columns]
    both['delta_one_vs_zero']=both.err_E_fixed-both.err_E_structure0
    both['delta_active_vs_fixed']=both.err_E_active-both.err_E_fixed
    both['delta_feedback_vs_plan']=both.err_E_feedback2-both.err_E_planned2
    csvwrite(HERE/'cases_157.csv',both.reset_index())
    print('PASS',len(s),'action-target logs;',g.groupby(GROUP).pid.nunique().sum(),'parent evaluations including repeated splits')
    print(primary(by).pivot(index='method',columns='domain',values='err_E').round(3).to_string())
if __name__=='__main__':main()
