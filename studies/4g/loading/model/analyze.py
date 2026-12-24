"""Re-score only atomically sealed pairs. This program is independent of the training API."""
import argparse, json, hashlib, os
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import combinations
O=Path(__file__).resolve().parent
I=O/'input'
T=O/'tables'
T.mkdir(exist_ok=True)
Y=['V1','V2','C','W']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def write(name,x):
    df=pd.DataFrame(x);tmp=T/(name+'.tmp')
    df.to_csv(tmp,index=False,float_format='%.12g')
    tmp.replace(T/(name+'.csv')); return df
def load_pred(f,ids):
    x=pd.read_csv(f,dtype={'sample_id':str}).set_index('sample_id')
    assert x.index.tolist()==ids and np.isfinite(x.values).all()
    return x[['V1_q50','V2_q50']].astype(float).to_numpy()
def four(x):
    return np.column_stack([x,x.mean(1),x[:,1]-x[:,0]])
def row_metric(y,p,sc):
    mse=((y-p)**2).mean(0)
    return dict(n=len(y),nrmse=float(np.sqrt(np.mean(mse/(sc**2)))),**{
        'mae_'+k:v for k,v in zip(Y,abs(four(p)-four(y)).mean(0))},
        **{'r2_'+k:v for k,v in zip(Y,1-mse/y.var(0))})
def gaps(values,ids,pairs):
    a=pd.DataFrame(values,index=ids)
    return np.vstack([(a.loc[p['high']].mean()-a.loc[p['low']].mean()).to_numpy() for p in pairs])
def repeats(meta,y,seed):
    rec=[]
    for key,x in meta.groupby('exact'):
        if len(x)<2:continue
        for i,j in combinations(sorted(x.index),2):
            a,b=x.loc[i,'section'],x.loc[j,'section']
            domain='H' if 'validation' not in (a,b) else ('validation' if a==b else 'mixed')
            rec.append(dict(seed=seed,domain=domain,molecule=x.canonical_smiles.iloc[0],exact=key,low_id=i,high_id=j,
                **dict(zip(Y,abs(four((y.loc[j]-y.loc[i]).to_numpy()[None,:])[0])))))
    return rec
def one_seed(seed):
    f=O/'fits'/str(seed);d=I/str(seed)
    done=load(f/'done.json')
    assert done['status']=='PAIRED_COMPLETE' and done['paired_fits']==2 and done['training_steps_per_arm']==1000
    assert done['initial_hash']['A']==done['initial_hash']['B']
    # Preserve the dependency list sealed with the original fits, even after relocation.
    for k,v in done['contract']['ref'].items():
        original=O/'training_dependencies.json'
        if k=='dependency_hashes.json' and v==sha(original):
            continue
        assert sha(O/k)==v,k
    for k,v in done['hashes'].items():
        if (f/k).exists():assert sha(f/k)==v,k
        else:assert k.endswith('.pt')
    plan=load(d/'frozen.json');ids=plan['ids']; pairs=plan['pairs']
    meta=pd.read_csv(d/'meta.csv',dtype={'sample_id':str}).set_index('sample_id')
    sets={k:set(meta.loc[ids[k]].broad) for k in ids}
    assert not sets['check']&(sets['train']|sets['validation'])
    for k,x in pairs.items():
        group=meta.loc[ids[k]]
        expected=[]
        for key,sub in group.groupby('strict'):
            byvolume=[tuple(sorted(v.index)) for _,v in sub.groupby('V/ul')]
            expected.extend(zip(byvolume,byvolume[1:]))
        assert expected==[(tuple(r['low']),tuple(r['high'])) for r in x]
    y={k:np.load(d/(k+'_y.npy')).astype(float) for k in ids}
    pool=pd.concat([pd.DataFrame(y[k],index=ids[k]) for k in ids])
    rr=repeats(meta,pool,seed)
    history=pd.read_csv(f/'history.csv')
    assert len(history)==2000 and history.order_hash.nunique()==1000
    assert history.groupby('epoch').order_hash.nunique().max()==1
    expected_hashes=[hashlib.sha256(np.random.default_rng((seed+3000017)*10000+e).permutation(len(ids['train'])).tobytes()).hexdigest() for e in range(1,1001)]
    for arm in ['A','B']:
        hh=history[history.arm==arm]
        assert hh.order_hash.tolist()==expected_hashes
        assert np.allclose(hh.train_loss,hh.main+(hh.extra if arm=='B' else 0))
        best=1e12;ep=0
        for r in hh.itertuples():
            if r.combined_normalized_rmse<best:best=r.combined_normalized_rmse;ep=r.epoch
            if r.epoch-ep>=100:break
        assert ep==done['best'][arm]['step']
    q=pairs['train'];z=pairs['check']
    dv=lambda a:np.array([p['v_high']-p['v_low'] for p in a])
    slopes=pd.DataFrame(gaps(y['train'],ids['train'],q)/dv(q)[:,None])
    slopes['molecule']=[p['molecule'] for p in q]
    coef=slopes.groupby('molecule').median().median().to_numpy()
    train_mols=set(meta.loc[ids['train']].canonical_smiles)
    valid_mols=set(meta.loc[ids['validation']].canonical_smiles)
    check=meta.loc[ids['check']]
    val=meta.loc[ids['validation']]
    train=meta.loc[ids['train']]
    masks={'all':np.ones(len(val),bool),'no_train_exact':~val.exact.isin(train.exact).to_numpy(),'no_train_broad':~val.broad.isin(train.broad).to_numpy()}
    s=plan['preprocessing']['target_scales'];sc=np.array([s['V1'],s['V2']])
    glob=[]; mech=[]; rows=[]
    tru=four(gaps(y['check'],ids['check'],z))
    for stage in ('selected','final'):
        for arm in ('zero','slope','A','B'):
            if arm=='zero':delta=np.zeros_like(tru)
            elif arm=='slope':delta=four(dv(z)[:,None]*coef)
            else:
                pv=load_pred(f/(arm+'_'+stage+'_validation.csv'),ids['validation'])
                pc=load_pred(f/(arm+'_'+stage+'_check.csv'),ids['check'])
                delta=four(gaps(pc,ids['check'],z))
                for name,mask in masks.items():
                    metrics=row_metric(y['validation'][mask],pv[mask],sc)
                    if name=='all' and stage=='selected':assert abs(metrics['nrmse']-done['best'][arm]['score'])<1e-5
                    glob.append(dict(seed=seed,arm=arm,stage=stage,set='validation_'+name,**metrics))
                glob.append(dict(seed=seed,arm=arm,stage=stage,set='check',**row_metric(y['check'],pc,sc)))
                if stage=='selected':
                    m=pd.read_csv(f/(arm+'_selected_mechanism.csv'))
                    m['seed']=seed;m['arm']=arm
                    assert np.allclose([delta[r.pair,Y.index(r.target)] for r in m.itertuples()],m.actual_delta,atol=3e-5)
                    assert all((m.graph_equal&m.both_open&(m.shared_gradient_max<=1e-7)&(m.abs_error<=1e-4))==m.cancelled)
                    mech.append(m)
            for j,p in enumerate(z):
                for t,key in enumerate(Y):
                    true=tru[j,t];pred=delta[j,t]
                    strong=abs(true)>0.5
                    flat=abs(pred)<0.1
                    correct=not flat and pred*true>0
                    rows.append(dict(seed=seed,arm=arm,stage=stage,pair=j,target=key,molecule=p['molecule'],series=p['series'],
                        seen=p['molecule'] in train_mols,val_molecule=p['molecule'] in valid_mols,
                        low_ids='|'.join(p['low']),high_ids='|'.join(p['high']),v_low=p['v_low'],v_high=p['v_high'],
                        true_delta=true,pred_delta=pred,abs_true=abs(true),abs_pred=abs(pred),mae=abs(pred-true),strong=strong,
                        flat=float(flat) if strong else np.nan,correct=float(correct) if strong else np.nan,reverse=float(not flat and not correct) if strong else np.nan))
    return (pd.DataFrame(glob),pd.concat(mech),pd.DataFrame(rows),pd.DataFrame(rr),
             pd.DataFrame([dict(seed=seed,V1_ml_per_ul=coef[0],V2_ml_per_ul=coef[1])]))
def summary(rows):
    keys=['seed','stage','arm','target']
    cols=['mae','abs_true','abs_pred','flat','correct','reverse']
    mol=rows.groupby(keys+['molecule'])[cols].mean().reset_index()
    details=[]
    for subset,f in [('all',rows),('seen',rows[rows.seen]),('no_validation_mol',rows[~rows.val_molecule])]:
        for vals,g in f.groupby(keys):
            a=g.groupby('molecule')[cols].mean()
            rec=a.mean().to_dict()
            details.append(dict(zip(keys,vals),subset=subset,molecules=len(a),pairs=len(g),direction_pairs=int(g.strong.sum()),
              direction_mols=int(a['flat'].notna().sum()),amplitude_ratio=rec['abs_pred']/rec['abs_true'],**rec))
    ends=pd.DataFrame(details)
    merged=ends[ends.target.isin(['V1','V2'])].groupby(['seed','stage','arm','subset'])[cols].mean().reset_index()
    merged['target']='V12';merged['amplitude_ratio']=merged.abs_pred/merged.abs_true
    return pd.concat([ends,merged],ignore_index=True),mol
def compare(seeds,glob,mol,mech):
    def multi(df,fields,index):
        z=df.pivot(index=index,columns='arm',values=fields)
        z.columns=['_'.join(xx) for xx in z.columns]
        return z.reset_index()
    ms=mol[mol.target.isin(['V1','V2'])].groupby(['seed','arm','stage','molecule']).mae.mean().reset_index()
    md=multi(ms,['mae'],['seed','stage','molecule'])
    md['B_minus_A']=md.mae_B-md.mae_A
    write('molecule_differences',md)
    vals=seeds[(seeds.target=='V12')&(seeds.subset=='all')]
    comp=multi(vals,['mae','flat','correct','reverse','amplitude_ratio'],['seed','stage'])
    comp=comp.merge(multi(glob[glob.set=='validation_all'],['nrmse'],['seed','stage']),on=['seed','stage'])
    comp['relative_gain']=1-comp.mae_B/comp.mae_A
    comp['relative_nrmse_change']=comp.nrmse_B/comp.nrmse_A-1
    for k in ['flat','correct','reverse']:
        comp[k+'_change']=comp[k+'_B']-comp[k+'_A']
    write('seed_primary',comp)
    mech['active_share']=mech.both_open.astype(float)
    bymol=mech.groupby(['seed','arm','molecule'])[['cancelled','graph_equal','active_share','shared_gradient_max','abs_error']].mean().reset_index()
    write('mechanism_molecules',bymol)
    byseed=bymol.groupby(['seed','arm'])[['cancelled','graph_equal','active_share']].mean().reset_index()
    byseed=byseed.merge(mech.groupby(['seed','arm'])[['shared_gradient_max','pool_delta_max','abs_error']].max().reset_index(),on=['seed','arm'])
    write('mechanism_seeds',byseed)
    s=comp[comp.stage=='selected']
    ci=md[md.stage=='selected'];mols=sorted(ci.molecule.unique())
    draws=np.random.default_rng(157).multinomial(len(mols),[1/len(mols)]*len(mols),size=2000)
    boots=[]
    for seed,g in ci.groupby('seed'):
        a=g.set_index('molecule').reindex(mols)[['mae_A','mae_B']].fillna(0).to_numpy()
        pred=draws@a
        boots.append(1-pred[:,1]/np.maximum(1e-16,pred[:,0]))
    quantiles=np.quantile(np.mean(boots,axis=0),[.025,.975]).tolist()
    write('sensitivity', [dict(drop=remove,**s[s.seed!=remove][['relative_gain','relative_nrmse_change','mae_A','mae_B','flat_change','reverse_change','correct_change']].mean().to_dict()) for remove in [0]+list(s.seed)])
    mm=s.mean(numeric_only=True)
    gate=dict(paired_seeds=len(s),wins=int((s.mae_B<s.mae_A).sum()),mae_gain=float(mm.relative_gain),gain_ci=quantiles,
        global_change=float(mm.relative_nrmse_change),direction_ok=bool(mm.correct_change>=0 and mm.reverse_change<=0 and mm.flat_change<0),
        unique_check_molecules=len(mols),molecule_events=len(ci),event_wins=int((ci.B_minus_A<0).sum()),event_losses=int((ci.B_minus_A>0).sum()),
        cancellation_min_A=float(byseed[byseed.arm=='A'].cancelled.min()))
    gate['C_pass']=bool(len(s)==5 and gate['wins']>=4 and mm.relative_gain>=0.2 and mm.relative_nrmse_change<=.01 and gate['direction_ok'])
    gate['extra_pass']=bool(len(s)==5 and gate['cancellation_min_A']>=.95)
    temp=T/'gate.tmp'
    temp.write_text(json.dumps(gate,indent=1,allow_nan=False)+'\n');temp.replace(T/'gate.json')
    print(json.dumps(gate,indent=1))
def main():
    assert sha(O/'protocol.v1.json')==(O/'protocol.sha256').read_text().split()[0]
    for p,h in load(O/'input_hashes.json').items():assert sha(O/p)==h
    plan=load(O/'protocol.v1.json')
    seeds=[s for s in plan['outer'] if (O/'fits'/str(s)/'done.json').is_file()]
    if not seeds:print('NO COMPLETE PAIRS');return
    glob,mech,rows,rr,slopes=[pd.concat(x,ignore_index=True) for x in zip(*(one_seed(s) for s in seeds))]
    for n,x in [('global',glob),('mechanism_pairs',mech),('local_pairs',rows),('repeats',rr),('slope_train',slopes)]:
        write(n,x)
    if len(rr):write('repeat_unique',rr.drop_duplicates(['domain','low_id','high_id']))
    scores,mol=summary(rows)
    write('local_scores',scores);write('local_molecules',mol)
    compare(scores,glob,mol,mech)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--tables-only',action='store_true')
    parser.parse_args();main()
