"""Post hoc rank comparison, no fitting, thresholds, model selection or independent validation."""
import csv,math,statistics as st
from pathlib import Path
from opportunity import HERE,STAGES,SEEDS,KEY,write
from itertools import combinations

def read(p):
    with p.open() as f:return list(csv.DictReader(f))


def stats(rows):
    # A high S/N gain ratio would favor S if this proxy orders the relative advantage correctly.
    pairs=list(combinations(rows,2))
    across=[(i,j) for i,j in pairs if i['N_minus_S']*j['N_minus_S']<0]
    def concordant(i,j):
        return (i['S_over_N']-j['S_over_N'])*(i['N_minus_S']-j['N_minus_S'])>0
    assert len({r['S_over_N'] for r in rows})==len({r['N_minus_S'] for r in rows})==len(rows)
    return dict(n=len(rows),pairs=len(pairs),concordant=sum(concordant(i,j) for i,j in pairs),
                winner_different=len(across),concordant_different=sum(concordant(i,j) for i,j in across))


def main():
    idx={(int(x['seed']),int(x['start'])):x for x in read(HERE/'replicated_states.csv')}
    cross={(int(x['seed']),int(x['start'])):x for x in read(HERE/'crossover/paired.csv')}
    gains={}
    for r in read(HERE.parent/'scientific_ivr_complementarity_20261212/revision_results/single_step.csv'):
        key=int(r['seed']),int(r['budget'])
        row=cross[key]
        assert row['checkpoint_sha256']==r['S_origin_checkpoint_sha256']
        assert all(math.isclose(float(row[k+'_'+KEY]),float(r[k+'_nrmse']),abs_tol=1e-10) for k in 'SN')
        gains[key]=(float(r['proxy_S']),float(r['proxy_N']))
    for start,f in [(397,'proxy.csv'),(365,'proxy365.csv')]:
        for r in read(HERE/'crossover_repeats'/f):
            key=int(r['seed']),int(r['start'])
            assert key[1]==start and float(r['N_gain_replay_abs_error'])<1e-9 and key not in gains
            assert abs(float(r['N_minus_S'])-float(idx[key]['N_minus_S']))<1e-10
            gains[key]=(float(r['S_gain']),float(r['N_gain']))
    assert len(gains)==len(idx)==25
    states=[];out=[]
    for t in STAGES:
        rr=[]
        for s in SEEDS:
            a,b=gains[s,t]
            assert a>0 and b>0
            rr.append(dict(start=t,seed=s,S_gain=a,N_gain=b,S_over_N=a/b,N_minus_S=float(idx[s,t]['N_minus_S'])))
        states.extend(rr)
        for omit in [None,*SEEDS]:
            out.append(dict(start=t,omit=omit,**stats([x for x in rr if x['seed']!=omit])))
    write('proxy_states',states)
    write('proxy_ordering',out)
    print('N has larger nominal gains',sum(x['S_over_N']<1 for x in states))
    for r in out[::6]:print(r)


if __name__=='__main__':main()
