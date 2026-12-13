"""Compare post hoc headroom across the same 25 state pairs and different technical repeats."""
import math,csv,statistics as st
from opportunity import write, compute, KEY, HERE, SEEDS, STAGES
OLD=HERE.parent/'scientific_ivr_overnight_20261213'


def read(f):
    with f.open() as h:return list(csv.DictReader(h))


def audit():
    original=read(HERE/'crossover/paired.csv')
    old=read(OLD/'repeats/tables/fits.csv')
    more=read(HERE/'crossover_repeats/tech.csv')
    assert len(more)==60
    ix={}
    for raw in old+more:
        if raw['arm'] not in ['N','S']:continue
        t=int(raw['target'])-32 if 'target' in raw else int(raw['start'])
        key=int(raw['seed']),t,raw['arm'],int(raw['member'])
        assert key not in ix and math.isfinite(float(raw[KEY]))
        ix[key]=float(raw[KEY])
    assert len(ix)==150
    triples={(s,t):{k:[ix[s,t,k,j] for j in range(3)] for k in 'SN'} for t in STAGES for s in SEEDS}
    for r in original:
        for k,l in triples[int(r['seed']),int(r['start'])].items():
            assert abs(l[0]-float(r[k+'_'+KEY]))<1e-10
    pairs={k:{a:st.mean(z) for a,z in v.items()} for k,v in triples.items()}
    result,detail=compute(pairs)
    items=[]
    for (s,t),g in triples.items():
        v=pairs[s,t]
        gap=[n-a for n,a in zip(g['N'],g['S'])]
        upper=st.mean(min(a,b) for a,b in zip(g['S'],g['N']))
        state=min(v.values())
        assert upper<=state+1e-10
        items.append(dict(seed=s,start=t,S=v['S'],N=v['N'],N_minus_S=v['N']-v['S'],
                          member0=gap[0],member1=gap[1],member2=gap[2],N_better=sum(x<0 for x in gap),
                          disagreement=int(min(gap)<0<max(gap)),state_oracle=state,realized_oracle=upper,
                          realization_extra=state-upper))
    for r in result:
        selected=[x for x in items if (r['stage']==x['start'] or r['stage']=='equal') and r['omit']!=x['seed']]
        n_best=sum(x['N_minus_S']<0 for x in selected)
        assert math.isclose(st.mean(x['state_oracle'] for x in selected),r['perfect'],abs_tol=1e-12)
        r.update(member_flip_states=sum(x['disagreement'] for x in selected),matched_states=len(selected),
                 N_better_count=n_best,realization_extra=st.mean(x['realization_extra'] for x in selected))
    # Historical three-stage oracle is an immutable external check on the pairing.
    for r in read(OLD/'oracle_states.csv'):
        if int(r['members'])!=3:continue
        pair=pairs[int(r['seed']),int(r['origin'])]
        assert all(abs(float(r[k])-pair[k])<1e-12 for k in 'SN')
    write('replicated_states',items)
    write('replicated_headroom',result)
    write('replicated_by_seed',detail)
    print('PASS 25 states x 2 arms x 3 technical members')
    for r in result[:6]:
        print(r['stage'],r['stage_arms'],r['N_better_count'],r['member_flip_states'],
              'remaining',round(r['room_after_stage_best'],6),'after429',round(r['room_after429'],6))
    print('leave-one-split-out')
    for t in [397,'equal']:
        x=[r['room_after_stage_best'] for r in result if r['stage']==t and r['omit']]
        print(t,min(x),max(x))


if __name__=='__main__':audit()
