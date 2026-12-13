"""Retrospective ceiling from frozen S/N decisions. No selector is fitted or validated."""
from pathlib import Path
from statistics import mean
import csv
from itertools import product
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'repeats/tables/paired.csv'
SEEDS=(157,887,2357,6101,12203)
TARGETS=(365,461,557)
STAGE={365:'S',461:'N',557:'N'}

def calculate(source=SOURCE):
    with source.open() as f:
        rows=[i for i in csv.DictReader(f) if i['contrast']=='S-N']
    paired={(int(i['seed']),int(i['target']),int(i['member'])):dict(S=float(i['left']),N=float(i['right'])) for i in rows}
    assert len(rows)==len(paired)==45 and set(paired)==set(product(SEEDS,TARGETS,range(3)))
    nodes=[];stats=[]
    for name,members in [('member0',[0]),('additional',[1,2]),('all',[0,1,2])]:
        for seed,t in product(SEEDS,TARGETS):
            values=[paired[seed,t,m] for m in members]
            means={k:mean(v[k] for v in values) for k in ('S','N')}
            fixed=means[STAGE[t]]
            oracle=min(means.values())
            member_oracle=mean(min(v.values()) for v in values)
            assert member_oracle<=oracle+1e-12<=fixed+1e-12
            nodes.append(dict(sample=name,seed=seed,origin=t-32,**means,stage=fixed,state_oracle=oracle,
                              realized_oracle=member_oracle,advantage_over_stage=fixed-oracle,
                              S_wins=sum(v['S']<v['N'] for v in values),members=len(values),
                              discordant=int(len({v['S']<v['N'] for v in values})>1)))
        for omitted,t in product((None,*SEEDS),(None,*TARGETS)):
            v=[i for i in nodes if i['sample']==name and i['seed']!=omitted and (not t or i['origin']==t-32)]
            mu={k:mean(i[k] for i in v) for k in ['S','N','stage','state_oracle','realized_oracle']}
            best=min(mu['S'],mu['N'])
            by_stage=mean(min(mean(i[k] for i in v if i['origin']==b) for k in ['S','N']) for b in sorted({i['origin'] for i in v}))
            stats.append(dict(sample=name,omit=omitted,origin=t-32 if t else 'equal',n_states=len(v),**mu,
                              best_fixed=best,best_by_stage=by_stage,gap_fixed=best-mu['state_oracle'],
                              gap_stage=by_stage-mu['state_oracle'],gap_SNN=mu['stage']-mu['state_oracle'],
                              discordant_states=sum(i['discordant'] for i in v)))
    assert abs(stats[0]['gap_stage']-.005668)<1e-6
    return nodes,stats

if __name__=='__main__':
    nodes,stats=calculate()
    for name,items in [('states',nodes),('summary',stats)]:
        with (HERE/f'oracle_{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,items[0].keys());w.writeheader();w.writerows(items)
    for v in stats:
        if not v['omit'] and (v['sample']=='all' or v['origin']=='equal'):
            print(*(v[k] for k in ['sample','origin','gap_fixed','gap_stage','gap_SNN','state_oracle','realized_oracle','discordant_states']))
