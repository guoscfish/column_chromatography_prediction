"""Read-only offline verification across independent branches. Requires no providers, training or labels."""
import csv, json, math, hashlib, statistics as st, re, sys
from pathlib import Path
from opportunity import SEEDS,STAGES,KEY,compute
from accounting import read,audit,HERE
from proposals import analyze as pair

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b,tol=1e-10):
    assert abs(float(a)-float(b))<tol,(a,b)
def old(p):
    for r in (p/'SHA256SUMS').read_text().splitlines():
        digest,name=r.split('  ',1)
        assert sha(p/name)==digest,name
    print(p.name,'unchanged')


def historical():
    for f in ('scientific_ivr_complementarity_20261212','scientific_ivr_overnight_20261213'):old(HERE.parent/f)
    history=read('strata/aggregate/nodes.csv')
    assert len(history)==275 and all(float(r['max_metric_error'])<2e-7 for r in history)
    assert max(abs(float(r['residual'])) for r in read('strata/contribution_nodes.csv'))<1e-12
    ct=read('strata/aggregate/verification.json')['controls']
    assert len(ct)==5 and all(r['requested_rows']==416 and r['qualified_nodes']==55 and r['role']=='validation' for r in ct)
    print('275 original metrics, fixed strata decomposition')
    cross=read('crossover/paired.csv')
    assert len(cross)==25
    pairs={(int(r['seed']),int(r['start'])):{k:float(r[k+'_'+KEY]) for k in 'SN'} for r in cross}
    indexes=compute(pairs)[0]
    for row,ref in zip(read('headroom.csv'),indexes,strict=True):
        for field in ('S','N','room_over_fixed','room_after429','room_after_stage_best'):close(row[field],ref[field])
    assert len(read('order/cost.csv'))==20 and len({r['fit_sha256'] for r in read('order/cost.csv')})==20
    for row in read('order/metrics.csv'):
        if row['arm'] in 'SN' and row['order']=='original':close(row[KEY],pairs[int(row['seed']),333][row['arm']])
    d=read('s2n/decision.json')
    assert d['eligible'] is False and d['wins']==sum(pairs[s,397]['N']<pairs[s,397]['S'] for s in SEEDS)==2
    print('20 ordered refits, 25 common states including five new IVR steps, no continuation')
    once={(int(r['seed']),int(r['budget']),r['arm']):r for r in read('kernel/tables/fits.csv')}
    assert len(once)==90
    for (s,b,a),r in once.items():
        if a in ('S','N'):close(pairs[s,b][a],r[KEY])
    lines=read('kernel_curve/tables/curves.csv')
    assert len(lines)==80
    areas={}
    for s in SEEDS:
        for k in 'SNIC':
            curve=sorted([r for r in lines if int(r['seed'])==s and r['arm']==k],key=lambda r:int(r['budget']))
            assert [int(x['budget']) for x in curve]==[333,365,397,429]
            close(curve[1][KEY],once[s,333,k][KEY])
            if k in 'IC':
                assert curve[1]['checkpoint']==once[s,333,k]['checkpoint']
            errors=list(map(lambda x:float(x[KEY]),curve))
            areas[s,k]=(sum(errors)-(errors[0]+errors[-1])/2)/3
    for row in read('kernel_curve/tables/aulc.csv'):close(row['AULC'],areas[int(row['seed']),row['arm']])
    assert all(areas[s,'C']>areas[s,'N'] for s in SEEDS) and read('kernel_curve/tables/gate.csv')[0]['pass_all']=='False'
    print('45 kernel interventions and 20 real continuations')
    return pairs,once


def followup(pairs,once):
    tri=read('replicated_states.csv')
    assert len(tri)==25
    for r in tri:
        v=pairs[int(r['seed']),int(r['start'])]
        close(r['member0'],v['N']-v['S'])
        close(st.mean(float(r['member'+str(i)]) for i in range(3)),r['N_minus_S'])
    validation=[json.loads(row) for row in (HERE/'proposals/logs/replay_all.log').read_text().splitlines() if row.startswith('{')]
    evidence={(r['seed'],r['draw']):r for r in validation if 'draw' in r}
    assert len(evidence)==10 and sum(r['status']=='SCORED' for r in validation)==5
    results=read('proposals/results/decision.json')
    measured={(int(x['seed']),x['arm'],int(x['member'])):x for x in read('proposal_repeats/results/measurements.csv')}
    assert len(measured)==60
    delta={}
    for s in SEEDS:
        p=HERE/f'proposals/scores/{s}.json'
        record=json.loads(p.read_bytes())
        assert record['seed']==s and record['contract_sha256']==sha(HERE/'proposals/PROTOCOL.md')
        assert record['source_sha256']==sha(HERE/'proposals/worker/score.py')
        assert max(record['score_replay_error'].values())<1e-9
        assert record['checkpoint']==next(x['checkpoint_sha256'] for x in read('crossover/paired.csv')
                                         if int(x['seed'])==s and int(x['start'])==333)
        x={}
        for k,m in record['arms'].items():
            ref=evidence[s,k]
            assert ref['score_sha256']==sha(p) and ref['validator_sha256']==m['validation_sha256']
            values=pair.checked_result(s,k,p,m,record)
            if not values:
                assert ref['status']=='SCIENTIFIC_REJECTED'
                assert not any(measured[s,k,j][KEY] for j in range(3))
                continue
            assert ref['summary_sha256']==sha(HERE/f'proposals/receipts/{s}-{k}.json')
            close(values[KEY],measured[s,k,0][KEY])
            for j in range(3):
                assert measured[s,k,j]['batch']==m['batch_sha256'] and math.isfinite(float(measured[s,k,j][KEY]))
            x[k]=values[KEY]
        if len(x)==2:
            z=pair.compare(x['a'],x['b'],record['gains']['a'],record['gains']['b'])
            assert z['selected']==record['selected']
            delta[s]=z['delta']
        else:assert record['selected'] is None
    assert results['progression']==pair.gate(delta) and results['paired']==len(delta)
    if delta:close(st.mean(delta.values()),results['main']['mean'])
    print('Independent Sol proposals, original scores, signed replays and members')
    for t in read('tails/decomposition.csv'):
        if t['group']!='all':continue
        s,k=int(t['seed']),t['arm']
        if k in ('S','N','I','C','E'):close(t['within'],once[s,333,k][KEY],3e-7)
        if k in ('a','b'):close(t['within'],measured[s,k,0][KEY],3e-7)
        close(t['contribution'],t['versus_N'])
    ledger,totals=audit()
    assert read('cost.json')==totals
    print('Verified all post hoc groups and incremental costs',totals)


def links():
    count=0
    for p in HERE.rglob('*.md'):
        for dest in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if dest.startswith(('http','#')):continue
            assert (p.parent/dest.split('#')[0]).exists(),(p,dest)
            count+=1
    print('Valid local links',count)


if __name__=='__main__':
    assert __debug__,'run without -O'
    p,r=historical()
    if '--history' not in sys.argv:followup(p,r)
    links()
