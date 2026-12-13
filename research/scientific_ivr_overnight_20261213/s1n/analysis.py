"""Paired comparisons over fixed seeds. Stop at any missing study node."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = HERE/'tables'
SEEDS = [157,887,2357,6101,12203]
GRID = np.arange(333,654,32)
ARMS = ('S1N','S3N','S6N','N','S')
METRIC = 'combined_normalized_rmse'
METRICS = [METRIC, 'V1_rmse','V2_rmse','V1_r2','V2_r2']
HIST = HERE.parents[1]/'llm_numerical_revision_stagewise_20261206/results/a/five_seed_with_supplemental_2357'
TASK = HERE.parents[1]/'llm_numerical_overnight_20261205/results/task_d/formal_L429_20261206'
load = lambda path:json.loads(path.read_bytes())


def area(x, y):
    assert np.array_equal(x,GRID)
    assert np.isfinite(y).all()
    return np.trapezoid(y,x)/(x[-1]-x[0])


def first(y,target):
    matches=np.flatnonzero(y<=target)
    return int(GRID[matches[0]]) if len(matches) else None



OLD = HERE.parents[1]/'scientific_ivr_complementarity_20261212'


def read_nodes():
    data=pd.read_csv(OLD/'tables/curves.csv',float_precision='round_trip')
    assert len(data)==220
    data['new_fit']=0
    origins=load(HERE/'origins.json')
    audit=load(HERE/'verified.json')
    assert audit['complete'] and audit['expected_fits']==audit['verified_fits']==45
    extra=[]
    for seed in SEEDS:
        prefix=data[(data.strategy=='S')&(data.seed==seed)&(data.budget<=365)].copy()
        prefix['strategy']='S1N'
        nodes=prefix.sort_values('round').to_dict('records')
        assert len(nodes)==2
        for node,bound in zip(nodes,origins[str(seed)]):
            assert all(node[k]==v for k,v in bound.items())
        for i,item in enumerate(audit['rows'][str(seed)],2):
            assert item['seed']==seed and item['budget']==GRID[i] and item['b32_replay']=='PASS'
            assert item['test_truth_access_count']==item['api_requests']==0
            acq=item['acquisition']
            assert acq['reference']=='current_u' and acq['reference_rows']==3330-GRID[i-1]
            assert acq['labeled_rows']==GRID[i-1] and item['development']['all_outputs_finite']
            nodes.append({**item['development'], **{k:item[k] for k in ('seed','budget','fit_receipt_sha256',
                        'checkpoint_sha256','labeled_ids_hash','pool_ids_hash','fit_wall_seconds',
                        'selection_sha256','reveal_sha256','b32_sha256','physical_gpu_uuid')},
                        'strategy':'S1N','round':i,'new_fit':1,'acquisition':'N',
                        'init_sha256':nodes[-1]['init_sha256'],'dev_sha256':nodes[-1]['dev_sha256'],
                        'selection_seconds':item['selection_wall_seconds'],'train_seconds':item['training_seconds'],
                        'diagnostic_seconds':item['diagnostic_wall_seconds'],'gradient_seconds':acq['gradient_bank_seconds'],
                        'cached':acq['gradient_cache_reused'],'source':f'scientific_ivr_overnight_20261213/s1n/results/continuation/rounds/N-{seed}/round_{i:02d}'})
        assert [v['budget'] for v in nodes]==list(GRID)
        extra.extend(nodes)
    return pd.concat([data,pd.DataFrame(extra)],ignore_index=True)


def paired(frame):
    pairs,summary,sensitivity=[],[],[]
    for a,b in combinations(ARMS,2):
        for metric in ['aulc']+METRICS:
            vals=frame.pivot(index='seed',columns='strategy',values=metric)
            assert list(vals.index)==SEEDS
            delta=vals[a]-vals[b]
            benefit=delta if metric.endswith('r2') else -delta
            prefix=dict(left=a,right=b,metric=metric)
            for seed in SEEDS:
                pairs.append(dict(**prefix,seed=seed,left_value=vals.at[seed,a],right_value=vals.at[seed,b],
                                  delta=delta[seed],improved=benefit[seed]>0))
                sub=delta.drop(seed)
                sensitivity.append(dict(**prefix,omit=seed,mean=sub.mean(),median=sub.median(),wins=(benefit.drop(seed)>0).sum()))
            # Descriptive exact empirical paired bootstrap, enumerating all 5^5 resamples.
            boot=np.asarray(np.meshgrid(*([delta.to_numpy()]*5))).reshape(5,-1).mean(axis=0)
            lo,hi=np.quantile(boot,[0.025,0.975])
            summary.append(dict(**prefix,mean=delta.mean(),median=delta.median(),wins=(benefit>0).sum(),
                                worst_delta=delta[benefit.idxmin()],worst_seed=benefit.idxmin(),
                                worst_degradation=max(0,-benefit.min()),bootstrap_lo=lo,bootstrap_hi=hi,
                                loo_min=min(delta.drop(s).mean() for s in SEEDS),loo_max=max(delta.drop(s).mean() for s in SEEDS)))
    for name,rows in [('paired',pairs),('summary',summary),('delete_one',sensitivity)]:
        pd.DataFrame(rows).to_csv(TABLES/f'switch_{name}.csv',index=False)


def api():
    original=load(TASK/'api_through_L429.json')['physical_attempts']
    bills=[dict(seed=j['seed'],source_budget=333+32*j['round'],estimated_fee_units=float(j['estimated_fee_units']),
                budget_charge_or_reservation_units=float(j['budget_hold_units']),status=j['status'],job_id=j['job_id'])
           for j in original if j['kind']=='formal' and j['arm'] in ['shared','B'] and j['dispatch_started']]
    later=pd.read_csv(HIST/'a_api_cost.csv')
    return pd.concat([pd.DataFrame(bills),later],ignore_index=True)


def analyze(nodes):
    TABLES.mkdir(exist_ok=True)
    assert len(nodes)==275 and not nodes.duplicated(['seed','strategy','budget']).any()
    nodes.to_csv(TABLES/'curves.csv',index=False)
    grouped=nodes.groupby(['strategy','budget'])[METRICS]
    grouped.agg(['mean','median']).pipe(lambda t:t.set_axis(['_'.join(k) for k in t.columns],axis=1)).to_csv(TABLES/'curve_summary.csv')
    results,thresholds,cost=[],[],[]
    bill=api()
    for (seed,arm),data in nodes.groupby(['seed','strategy']):
        data=data.sort_values('budget')
        y=data[METRIC].to_numpy()
        results.append(dict(seed=seed,strategy=arm,aulc=area(data.budget.to_numpy(),y),**data.iloc[-1][METRICS].to_dict()))
        ref=nodes[(nodes.seed==seed)&(nodes.strategy=='N')&(nodes.budget==653)][METRIC].item()
        for name,target in [('N653',ref)]+[(str(t),t) for t in (.60,.55,.50,.45)]:
            hit=first(y,target)
            thresholds.append(dict(seed=seed,strategy=arm,threshold=name,target=target,
                                   first_labels=hit,censored=hit is None,saved_vs_653=None if hit is None else 653-hit))
        data=data.iloc[1:]
        n_s=(data.acquisition=='S').sum()
        usage=bill[(bill.seed==seed)&(bill.source_budget<333+32*n_s)]
        cost.append(dict(seed=seed,strategy=arm,S_batches=n_s,N_batches=10-n_s,training_seconds=data.train_seconds.sum(),
                         fit_wall_seconds=data.fit_wall_seconds.sum(),selection_including_bank_seconds=data.selection_seconds.sum(),
                         diagnostic_seconds=data.diagnostic_seconds.sum(),gradient_bank_seconds=data.gradient_seconds.sum(),
                         estimated_gpu_occupied_hours=data[['fit_wall_seconds','selection_seconds','diagnostic_seconds']].sum().sum()/3600,
                         API_attempts=len(usage),estimated_fee_completed=usage.estimated_fee_units.sum(),
                         reservation_including_stops=usage.budget_charge_or_reservation_units.sum()))
    result=pd.DataFrame(results)
    result.to_csv(TABLES/'endpoints.csv',index=False)
    result.groupby('strategy')[['aulc']+METRICS].agg(['mean','median']).pipe(
        lambda t:t.set_axis(['_'.join(k) for k in t.columns],axis=1)).to_csv(TABLES/'endpoints_summary.csv')
    times=pd.DataFrame(thresholds)
    times.to_csv(TABLES/'first_hit.csv',index=False)
    times.groupby(['threshold','strategy']).first_labels.agg(['count','mean','median']).to_csv(TABLES/'first_hit_summary.csv')
    expenses=pd.DataFrame(cost)
    expenses.to_csv(TABLES/'strategy_cost.csv',index=False)
    expenses.drop(columns='seed').groupby('strategy').sum().to_csv(TABLES/'strategy_cost_summary.csv')
    paired(result)
    steps=nodes.pivot(index=['seed','budget'],columns='strategy',values=METRIC)
    for ref in ARMS[1:]:steps['S1N_minus_'+ref]=steps['S1N']-steps[ref]
    steps.to_csv(TABLES/'paired_steps.csv')
    bill[bill.source_budget==333].to_csv(TABLES/'historical_first_api.csv',index=False)


if __name__=='__main__':
    analyze(read_nodes())
