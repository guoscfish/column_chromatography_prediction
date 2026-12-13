"""Post hoc strata, exact additive checks and whole-seed omissions."""
import json,csv,statistics as st,math
from pathlib import Path
here=Path(__file__).parent
seeds=(157,887,2357,6101,12203)
def write(stem,rows):
    with (here/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def main():
    rows=json.loads((here/'all.json').read_text())
    old=json.loads((here/'history.json').read_text())
    assert all(x in rows for x in old)
    ix={(x['seed'],x['arm'],x['group']):x for x in rows}
    assert len(ix)==len(rows)
    sums=[]
    for seed in seeds:
        pair=json.loads((here.parent/'proposals/scores'/f'{seed}.json').read_text())
        for a in ['initial','N','S','Sol','a','b','I','C','E']:
            if a in ('a','b'):
                assert ((seed,a,'all') in ix)==pair['arms'][a]['accepted']
                if (seed,a,'all') not in ix:continue
                ref=json.loads((here.parent/'proposals/receipts'/f'{seed}-{a}.json').read_text())
                assert ix[seed,a,'all']['fit_sha256']==ref['fit_receipt_sha256']
            r=ix[seed,a,'all']
            for k in ['rows','sse','contribution']:
                assert math.isclose(r[k],ix[seed,a,'rest'][k]+ix[seed,a,'hard'][k],abs_tol=1e-10)
                if seed==6101:
                    assert math.isclose(ix[seed,a,'fixed'][k],ix[seed,a,'fixed_seen'][k]+ix[seed,a,'fixed_new'][k],abs_tol=1e-10)
            assert abs(r['versus_N']-r['contribution'])<1e-12
    for a in ['initial','S','Sol','a','b','I','C','E']:
        for part in ['all','hard','rest']:
            for omit in (None,*seeds):
                vals={s:ix[s,a,part]['contribution'] for s in seeds if (s,a,part) in ix and s!=omit}
                if not vals:continue
                sums.append(dict(arm=a,group=part,omit=omit,n=len(vals),mean=st.mean(vals.values()),median=st.median(vals.values()),
                                 improved=sum(v<0 for v in vals.values()),worst_delta=max(vals.values()),worst_loss=max(0,max(vals.values()))))
    write('decomposition',rows)
    write('summary',sums)
    effects=[]
    for a in ['N','Sol','a','b','I','E','C']:
        if (6101,a,'all') not in ix:continue
        total=ix[6101,a,'all']['sse']-ix[6101,'S','all']['sse']
        for part in ('all','fixed','fixed_seen','fixed_new','omit9'):
            row=ix[6101,a,part]
            s=ix[6101,'S',part]
            diff=row['sse']-s['sse']
            effects.append(dict(arm=a,group=part,rows=row['rows'],SSE_arm_minus_S=diff,
                               signed_fraction_of_full_SSE_gap=diff/total if total else None,
                               NRMSE_arm_minus_S=row['within']-s['within']))
    write('comparison_to_S',effects)
    write('special_6101' ,[x for x in rows if x['seed']==6101])
    print('PASS',len(ix),'aggregate groups, historical, additive and membership audits')


if __name__=='__main__':main()
