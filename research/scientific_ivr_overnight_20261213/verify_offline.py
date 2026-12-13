"""Final independent checks. Uses only redacted project artifacts."""
from pathlib import Path
import csv,json,math,statistics as st
from hashlib import sha256
from check_cost import check
from oracle import calculate

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'scientific_ivr_complementarity_20261212'
seeds=[157,887,2357,6101,12203]
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def close(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-12,rel_tol=0),(a,b)
def audit():
    for entry in (OLD/'SHA256SUMS').read_text().splitlines():
        h,p=entry.split(maxsplit=1)
        assert h==sha256((OLD/p).read_bytes()).hexdigest()
    assert len(check())==45
    d=HERE/'s1n/tables'
    curves=rows(d/'curves.csv')
    by_key=lambda r:(int(r['seed']),r['strategy'],int(r['budget']))
    nodes={by_key(r):r for r in curves}
    m='combined_normalized_rmse'
    assert len(curves)==len(nodes)==275
    for r in rows(OLD/'tables/curves.csv'):
        a=nodes[by_key(r)]
        for k in ['labeled_ids_hash','pool_ids_hash','checkpoint_sha256','fit_receipt_sha256']:assert a[k]==r[k]
        close(a[m],r[m])
    for r in rows(d/'endpoints.csv'):
        s=int(r['seed'])
        arm=r['strategy']
        y=[float(nodes[s,arm,b][m]) for b in range(333,654,32)]
        close((sum(y)-.5*(y[0]+y[-1]))/10,r['aulc']);close(y[-1],r[m])
        if arm=='S1N':
            assert nodes[s,arm,365]['checkpoint_sha256']==nodes[s,'S',365]['checkpoint_sha256']
            for b in range(397,654,32):
                assert nodes[s,arm,b]['checkpoint_sha256'] not in [nodes[s,ref,b]['checkpoint_sha256'] for ref in ('N','S','S3N','S6N')]
    sol=HERE/'sol/results'
    known=0;missing=[]
    for r in rows(sol/'early.csv'):
        b=int(r['end'])
        if b==365:known+=float(nodes[int(r['seed']),'S',333][m])
        if r['Sol_nrmse']:known+=float(r['Sol_nrmse'])*(1 if b==429 else 2)
        else:missing.append((int(r['seed']),b))
    assert missing==[(6101,429)]
    bound=json.loads((sol/'gate_bound.json').read_bytes())
    close(known/30,bound['constant'])
    assert bound['constant']>bound['required_upper_bound'] and not bound['pass_mathematically_possible']
    calls=rows(sol/'cost_api.csv')
    assert len(calls)==19 and sum(x['status'].startswith('completed') for x in calls)==18
    close(sum(float(x['posted_units']) for x in calls),5.66314)
    assert all(x['requested_effort']=='max' and x['model']=='gpt-6.2-sol' for x in calls)
    assert sum(x['reported_effort']=='max' for x in calls)==18
    assert len(list((HERE/'sol/receipts').glob('*.json')))==14
    assert len(rows(HERE/'repeats/tables/fits.csv'))==165
    states,summary=calculate()
    assert len(states)==45 and len(summary)==72
    close(next(r['gap_stage'] for r in summary if r['sample']=='all' and not r['omit'] and r['origin']=='equal'),.00321275924402864)
    print('PASS original checksums, 275 nodes, 45 verified IVR transitions, independent area sums, prefix isolation, Sol gate, charge ledger, repeats and oracle')

if __name__=='__main__':audit()
