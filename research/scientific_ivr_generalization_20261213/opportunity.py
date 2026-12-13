"""Empirical headroom on five common states per split. No optimization or predictor fitted."""
from pathlib import Path
import csv,statistics as st
HERE=Path(__file__).resolve().parent
SEEDS=(157,887,2357,6101,12203)
STAGES=(333,365,397,429,525)
KEY='combined_normalized_rmse'
def write(name,rows):
    with (HERE/f'{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)


def compute(pairs):
    if len(pairs)!=25 or set(pairs)!={(s,t) for s in SEEDS for t in STAGES}:
        raise ValueError('five matched states per seed required')
    rows=[];detailed=[]
    for omit in [None,*SEEDS]:
        seeds=[s for s in SEEDS if s!=omit]
        best={t:min('SN', key=lambda a:st.mean(pairs[s,t][a] for s in seeds)) for t in STAGES}
        for stage in (*STAGES,None):
            stages=[stage] if stage is not None else STAGES
            per_seed=[]
            for s in seeds:
                v=[pairs[s,t] for t in stages]
                origin={k:st.mean(p[k] for p in v) for k in 'SN'}
                fixed=st.mean(p['S' if t<429 else 'N'] for t,p in zip(stages,v))
                same_stage=st.mean(p[best[t]] for t,p in zip(stages,v))
                oracle=st.mean(min(p.values()) for p in v)
                per_seed.append(dict(seed=s,stage=stage or 'equal',**origin,switch429=fixed,stage_best=same_stage,
                                     perfect=oracle,room_after429=fixed-oracle,room_after_stage_best=same_stage-oracle))
                if omit is None:detailed.append(per_seed[-1])
            def avg(k):return st.mean(r[k] for r in per_seed)
            gains=[r['room_after_stage_best'] for r in per_seed]
            row=dict(omit=omit,stage=stage or 'equal',seeds=len(seeds),S=avg('S'),N=avg('N'),
                     switch429=avg('switch429'),stage_arms=''.join(best[t] for t in stages),
                     stage_best=avg('stage_best'),perfect=avg('perfect'),
                     room_over_fixed=min(avg('S'),avg('N'))-avg('perfect'),
                     room_after429=avg('room_after429'),room_after_stage_best=avg('room_after_stage_best'),
                     median_room=st.median(gains),strictly_improved=sum(x>0 for x in gains),maximum_room=max(gains))
            assert -1e-12<=row['room_after_stage_best']<=row['room_over_fixed']+1e-12
            assert row['room_after_stage_best']<=row['room_after429']+1e-12
            rows.append(row)
    return rows,detailed


if __name__=='__main__':
    with (HERE/'crossover/paired.csv').open() as f:
        records=list(csv.DictReader(f))
    assert len(records)==25
    pairs={(int(r['seed']),int(r['start'])):{k:float(r[k+'_'+KEY]) for k in 'SN'} for r in records}
    rows,detail=compute(pairs)
    write('headroom',rows)
    write('headroom_seed',detail)
    print('Five nominal one-step budgets, no rollout or selection training')
    for r in rows[:6]:print(r['stage'],r['stage_arms'],f"{r['room_after_stage_best']:.6f}",f"{r['room_after429']:.6f}")
