"""Cross-check EIAS/IDT publications. Never impute across phases or seeds."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEEDS = (157,887,2357,6101,12203)
V = HERE/'evidence/v5'
OUT = HERE/'tables'
BASE = {'residual':'R0','hybrid':'hybrid_k3','ensemble_early':'ensemble_ivr_k3',
        'ensemble_middle':'ensemble_ivr_k3','fusion_core':'fusion_coreset_050','fusion_fl':'latent_facility'}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
hashes = lambda p: {name.removeprefix('./'):digest for digest,name in (s.split() for s in p.read_text().splitlines())}


def check():
    OUT.mkdir(exist_ok=True)
    idt = hashes(V/'idt_sha256.txt')
    agents = json.loads((HERE/'evidence/archives.json').read_bytes())
    hybrid = hashes(V/'hybrid_sha256.txt')
    summary,paired,loo = [],[],[]
    for phase,ref in BASE.items():
        root = V/phase
        assert (V/(phase+'.finished')).is_file()
        if phase=='residual':
            receipt = json.loads((root/'merge_receipt.json').read_bytes())
            assert receipt['test_truth_access_count']==0 and receipt['seeds']['12203']['report_sha256']==idt['residual_12203/report.json']
            digests=receipt['files']
        elif phase!='hybrid':
            digests=hashes(root/'manifest.sha256')
            assert sha(root/'idt_complete.json')==digests['idt_complete.json']
            if phase!='ensemble_early':
                for name in ['rounds.csv','manifest.sha256']:
                    assert sha(root/name)==idt[phase+'/'+name]
        if phase!='hybrid':
            for name in ['rounds.csv','aulc.csv']:
                assert sha(root/name)==digests[name]
        df=pd.read_csv(root/'rounds.csv')
        areas=pd.read_csv(root/'aulc.csv')
        if phase=='hybrid':
            assert sorted(hybrid.values())==sorted(df.fit_receipt_sha256)
        assert df.all_outputs_finite.all() and df.fit_receipt_sha256.str.fullmatch('[a-f0-9]{64}').all()
        assert not areas.duplicated(['seed','method','start','end']).any()
        for t in areas.itertuples():
            part=df[(df.seed==t.seed)&(df.method==t.method)&df.active_labels.between(t.start,t.end)].sort_values('active_labels')
            assert part.active_labels.tolist()==list(range(t.start,t.end+1,32))
            auc=np.trapezoid(part.combined_normalized_rmse,dx=32)
            assert abs(auc-t.raw_aulc)<1e-9 and abs(auc/(t.end-t.start)-t.mean_nrmse)<1e-12
        start,end=df.active_labels.min(),df.active_labels.max()
        full=areas[(areas.start==start)&(areas.end==end)].pivot(index='seed',columns='method',values='mean_nrmse')
        assert tuple(full.index)==SEEDS and full.notna().all().all()
        for name,sub in df.groupby('method'):
            assert len(sub)==5*(1+(end-start)//32)
            delta=full[name]-full[ref]
            summary.append(dict(phase=phase,method=name,status='COMPLETE',start=start,end=end,
                        seeds=5,planned_fits=5*(end-start)//32,main_fits=int(sub.main_fit_count.sum()),
                        aux_fits_in_rounds=int(sub.auxiliary_fit_count.sum()),mean_auc=full[name].mean(),
                        median_auc=full[name].median(),endpoint=sub[sub.active_labels==end].combined_normalized_rmse.mean(),
                        reference=ref,mean_delta=delta.mean(),median_delta=delta.median(),wins=(delta<0).sum(),worst=delta.max()))
            for seed in SEEDS:
                paired.append(dict(phase=phase,method=name,seed=seed,auc=full.at[seed,name],ref=ref,delta=delta[seed]))
                loo.append(dict(phase=phase,method=name,omit=seed,ref=ref,mean_delta=delta.drop(seed).mean()))
    idt=hashes(V/'idt_agents.txt')
    nodes=[]
    for track in ['P1','H1','A1']:
        total=0
        for seed in SEEDS:
            path=agents[str(seed)][track]
            for row in path:
                key='/'.join(row['source'].split('/')[-2:])+'/fit_receipt.json'
                assert idt.pop(key)==row['fit_receipt_sha256']
                nodes.append(dict(method=track,**row))
            total+=len(path)-1
        summary.append(dict(phase='agent',method=track,status='PARTIAL_IDLE',start=333,end=653,
                            seeds=0,planned_fits=50,main_fits=total))
    assert not idt
    nodes=pd.DataFrame(nodes)
    legacy=pd.read_csv(HERE.parent/'state_dependent_policy_value_20261210/scientific_progress.csv')
    legacy=legacy[legacy.track.isin(['P1','H1','A1'])]
    assert set(legacy.fit_receipt_sha256)==set(nodes[nodes.budget>333].fit_receipt_sha256)
    nodes.to_csv(OUT/'agent_rounds.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'archive_inventory.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'v5_paired.csv',index=False)
    pd.DataFrame(loo).to_csv(OUT/'v5_delete_one.csv',index=False)
    print('PASS',len(paired),'complete V5 method/seed pairs,', len(legacy),'agent refits')


if __name__=='__main__':
    check()
