"""Offline paired analysis. Requires public receipts only. Does not call either API or CUDA."""
from pathlib import Path
import csv, json, math, statistics as st
from hashlib import sha256

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/'scientific_ivr_overnight_20261213'/'sol'
OUT=HERE/'results'
SEEDS=(157,887,2357,6101,12203)
METRIC='combined_normalized_rmse'
ENDPOINTS=(METRIC,'V1_rmse','V2_rmse','V1_r2','V2_r2')
def check(cond,msg):
    if not cond:raise ValueError(msg)
def read(p):return json.loads(p.read_bytes())
def sha(p):return sha256(p.read_bytes()).hexdigest()
def write(name,rows):
    with (OUT/f'{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def compare(a,b,ga,gb):
    check(all(math.isfinite(x) for x in (a,b,ga,gb)),'nonfinite')
    win='a' if ga>=gb else 'b'
    v=a if win=='a' else b
    return dict(a=a,b=b,selected=win,chosen=v,equal_mix=(a+b)/2,best=min(a,b),
                delta=v-(a+b)/2,regret=v-min(a,b),potential=abs(a-b)/2,
                ivr_gap=abs(ga-gb),actual_gap=abs(a-b),correct=int(v<max(a,b)))


def stats(d,omit=None):
    dd={s:x for s,x in d.items() if s!=omit and x is not None}
    if not dd:return dict(n=0)
    values=list(dd.values())
    return dict(n=len(values),mean=st.mean(values),median=st.median(values),wins=sum(x<0 for x in values),
                ties=values.count(0),max_diff=max(values),worst_seed=max(dd,key=dd.get),worst_loss=max(0,max(values)))


def gate(diff):
    x=stats(diff)
    return bool(set(diff)==set(SEEDS) and x['n']==5 and x['mean']<0 and x['wins']>=4)


def checked_result(seed,k,p,m,r):
    f=HERE/'receipts'/f'{seed}-{k}.json'
    check(f.is_file()==m['accepted'],'missing accepted evidence or unauthorized fit')
    if not m['accepted']:
        check(m['repair'] and m['error_codes'] and len(m['replies'])==2,'missing rejection')
        return {}
    obj=read(f)
    check((obj['seed'],obj['draw'],obj['round'],obj['budget'])==(seed,k,1,365)
          and obj['score_sha256']==sha(p) and obj['accepted_sha256']==m['validation_sha256']
          and obj['source_checkpoint_sha256']==r['checkpoint'] and obj['ordered_batch_sha256']==m['batch_sha256']
          and obj['labeled_ids_hash']==m['target_labeled_sha256'] and obj['accepted_after_repair']==m['repair']
          and obj['model']=='gpt-6.2-sol' and obj['effort']=='max' and obj['test_truth_access_count']==0
          and obj['new_gradient_banks']==0 and obj['accepted_reply_sha256']==m['replies'][-1]
          and obj['primary_request_sha256']==m['primary_sha256'],'broken fit chain')
    return {x:obj['development'][x] for x in ENDPOINTS}


def main():
    OUT.mkdir(exist_ok=True)
    ready={r['job_id']:r for r in [json.loads(s) for s in (HERE/'logs/smoke.log').read_text().splitlines() if s.startswith('{')]}
    check(len(ready)==10,'missing smoke')
    with (OLD/'first_round/metrics.csv').open() as stream:
        historical={(int(row['seed']),row['arm']):{k:float(row[k]) for k in ENDPOINTS} for row in csv.DictReader(stream)}
    calls=list(csv.DictReader((OUT/'cost_api.csv').open()))
    deltas={};pairs=[];receipts=[];arm_results=[]
    for s in SEEDS:
        p=HERE/'scores'/f'{s}.json'
        r=read(p)
        check(r['seed']==s and r['contract_sha256']==sha(HERE/'PROTOCOL.md') and r['source_sha256']==sha(HERE/'worker/score.py')
              and r['history_sha256']==sha(HERE/'worker/prior.json') and r['test_truth_access_count']==r['new_gradient_banks']==0
              and max(r['score_replay_error'].values())<1e-9 and set(r['arms'])=={'a','b'},'score mismatch')
        g=r['gains']
        vals={k:historical[s,k][METRIC] for k in ['initial','S','N','Sol']}
        for k in ('S','N','Sol'):
            arm_results.append(dict(seed=s,arm=k,**historical[s,k],gain=g['prior_sol' if k=='Sol' else k]))
        for k,m in sorted(r['arms'].items()):
            req=ready[f'sol-pair-{s}-r0-{k}']
            tx=[c for c in calls if int(c['seed'])==s and c['draw']==k]
            check(req['request_sha256']==m['primary_sha256'] and req['checkpoint_sha256']==r['checkpoint']
                  and sorted(c['reply_sha256'] for c in tx if c.get('reply_sha256'))==sorted(m['replies'])
                  and all(c['request_sha256']==req['request_sha256'] for c in tx if c['repair']=='0'),'dispatch mismatch')
            metrics=checked_result(s,k,p,m,r)
            rec=dict(seed=s,arm=k,accepted=m['accepted'],repair=m['repair'],status=r['statuses'][k],
                     error_codes='|'.join(m.get('error_codes',[])),gain=g.get(k),**metrics,
                     physical_calls=len(tx),posted_units=round(sum(float(c.get('posted_units') or 0) for c in tx),8))
            if metrics:
                rec.update(molecules=m['molecules'],new_molecules=m['new_molecules'],gain_fraction_N=g[k]/g['N'])
                for ref,overlap in m['overlaps'].items():
                    if ref in 'ab':ref='other'
                    rec['rows_vs_'+ref]=overlap
                for ref,overlap in m['molecule_overlap'].items():
                    if ref in 'ab':ref='other'
                    rec['molecules_vs_'+ref]=overlap
                vals[k]=metrics[METRIC]
            receipts.append(rec)
            arm_results.append(dict(seed=s,arm=k,**metrics,gain=g.get(k)))
        both='a' in vals and 'b' in vals
        row=dict(seed=s,paired=both,**vals)
        if both:
            comp=compare(vals['a'],vals['b'],g['a'],g['b'])
            check(r['selected']==comp['selected'],'post hoc change of selector')
            meta=r['arms']['a']
            row.update(comp,overlap=meta['overlaps']['b'],molecule_overlap=meta['molecule_overlap']['b'],
                       same_set=meta['set_sha256']==r['arms']['b']['set_sha256'])
            vals.update({k:comp[k] for k in ('chosen','equal_mix','best')})
        else:check(r['selected'] is None,'incomplete pair ranked')
        for left,right in [('chosen','equal_mix'),('chosen','a'),('chosen','b'),('chosen','best'),('best','equal_mix'),
                           *[(l,t) for l in ['a','b','chosen','equal_mix','best'] for t in ['N','S','Sol']]]:
            diff=vals[left]-vals[right] if left in vals and right in vals else None
            col=f'{left}_minus_{right}'
            deltas.setdefault(col,{})[s]=row[col]=diff
        pairs.append(row)
    write('proposals',receipts);write('metrics',arm_results);write('pairs',pairs)
    write('paired_summary',[dict(contrast=k,omit=om,**stats(dd,om)) for k,dd in deltas.items() for om in (None,*SEEDS)])
    valid=[p for p in pairs if p['paired']]
    brief=dict(accepted=sum(x['accepted'] for x in receipts),paired=len(valid),correct=sum(p['correct'] for p in valid),
               main=stats(deltas['chosen_minus_equal_mix']),progression=gate(deltas['chosen_minus_equal_mix']),
               chosen_minus_N=stats(deltas['chosen_minus_N']),best_minus_N=stats(deltas['best_minus_N']))
    (OUT/'decision.json').write_text(json.dumps(brief,indent=2)+'\n')
    print(json.dumps(brief))


if __name__=='__main__':main()
