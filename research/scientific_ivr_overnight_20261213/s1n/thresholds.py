"""Check threshold sensitivity and the newly available L365 shared-state step."""
import csv
from statistics import mean,median
from pathlib import Path
from itertools import product
here=Path(__file__).resolve().parent/'tables'
seeds=[157,887,2357,6101,12203]
arms=('N','S','S1N','S3N','S6N')

def write(name,rows):
    with (here/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def analyze():
    with (here/'curves.csv').open() as f:
        y={(int(i['seed']),i['strategy'],int(i['budget'])):float(i['combined_normalized_rmse']) for i in csv.DictReader(f)}
    assert len(y)==275
    grid=list(range(333,654,32))
    rows=[];summary=[]
    for s,arm,z in product(seeds,arms,[.60,.55,.50,.45]):
        hits=[b for b in grid if y[s,arm,b]<=z]
        persistent=[b for b in hits if all(u in hits for u in grid if u>=b)]
        rows.append(dict(seed=s,strategy=arm,threshold=z,first=min(hits,default=None),
                    sustained_through_653=min(persistent,default=None),
                    n_above_after_first=sum(u not in hits for u in grid if u>min(hits,default=654))))
    for a,z in product(arms,[.60,.55,.50,.45]):
        r=[v for v in rows if v['strategy']==a and v['threshold']==z]
        for k in ['first','sustained_through_653']:
            values=[i[k] for i in r if i[k]]
            summary.append(dict(strategy=a,threshold=z,measure=k,met=len(values),mean_if_all=mean(values) if len(values)==5 else None,
                                median_if_all=median(values) if len(values)==5 else None))
    write('threshold_robustness.csv',rows);write('threshold_summary.csv',summary)
    comp={s:y[s,'S1N',397]-y[s,'S',397] for s in seeds}
    vals=[]
    for omit in [None,*seeds]:
        d={s:v for s,v in comp.items() if s!=omit}
        vals.append(dict(omit=omit,n=len(d),mean=mean(d.values()),median=median(d.values()),
                  wins=sum(x<0 for x in d.values()),worst=max(d.values()),worst_seed=max(d,key=d.get),
                  perfect_over_best= min(mean(y[s,a,397] for s in d) for a in ['S','S1N'])-
                  mean(min(y[s,a,397] for a in ['S','S1N']) for s in d)))
    write('one_step_365.csv',vals)

if __name__=='__main__':analyze()
