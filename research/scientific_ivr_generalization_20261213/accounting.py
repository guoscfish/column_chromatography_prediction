"""Account for the incremental work once, separating gradient extraction from bank replay."""
from pathlib import Path
import csv,json
from decimal import Decimal
HERE=Path(__file__).resolve().parent


def read(name):
    p=HERE/name
    if p.suffix=='.json':return json.loads(p.read_bytes())
    with p.open() as f:return list(csv.DictReader(f))


def total(rows,k):
    return sum(float(r[k]) for r in rows)


def audit():
    ledger=[]
    def add(arm,rows,n,lease=None,*,bank=False,calls=0,debit=0):
        assert len(rows)==n
        assert all(float(r['training_seconds'])>0 and int(r.get('test_truth_access_count',0))==0 for r in rows)
        fit=total(rows,'training_seconds')
        gradient=total(rows,'bank_seconds') if bank else 0
        if lease is not None:assert lease>fit+gradient-1e-6
        ledger.append(dict(study=arm,new_fits=n,training_seconds=fit,new_gradient_banks=n if bank else 0,
                      bank_seconds=gradient,training_plus_bank_hours=(fit+gradient)/3600,
                      measured_lease_seconds=lease,api_dispatches=calls,posted_units=str(debit),test_labels=0))
    add('order',read('order/cost.csv'),20,read('order/cost.json')['GPU_lease_seconds'])
    for part,n in [('kernel',45),('kernel_curve',20)]:
        data=read(part+'/tables/cost.csv')
        assert len({r['fit_receipt'] for r in data})==n
        add(part,data,n,total(read(part+'/tables/run_time.csv'),'lease_seconds'))
    step=read('crossover/cost.csv')
    add('crossover',step,5,total(step,'GPU_lease_seconds'),bank=True)
    assert read('s2n/cost.json')['fits']==read('s2n/cost.json')['new_gradient_banks']==0
    add('s2n',[],0,0)
    add('crossover_repeats',read('crossover_repeats/cost.csv'),40,read('crossover_repeats/cost.json')['GPU_lease_seconds'])
    q=read('proposals/results/cost.json')
    api=read('proposals/results/cost_api.csv')
    assert q['training_receipts']<=10 and q['physical_attempts']==len(api)<=24
    assert sum(Decimal(r.get('posted_units') or '0') for r in api)==Decimal(q['posted_units'])<=8
    assert all(c['model']=='gpt-6.2-sol' and c['requested_effort']=='max' and c['status']!='pending' for c in api)
    assert q['completed']==q['distinct_completed_responses']==sum(bool(c.get('reply_sha256')) for c in api)
    assert all(c['reported_effort']=='max' for c in api if c.get('reply_sha256'))
    add('proposals',[r for r in read('proposals/results/cost_fits.csv') if int(r['new_fits'])],q['new_fits'],
        calls=len(api),debit=q['posted_units'])
    repeat=read('proposal_repeats/results/cost.json')
    assert repeat['unresolved']==0 and repeat['new_fits']<=20 and repeat['intents']==repeat['new_fits']
    add('proposal_repeats',[r for r in read('proposal_repeats/results/cost.csv') if r['kind']=='new'],repeat['new_fits'])
    summary={k:sum(x[k] for x in ledger) for k in ('new_fits','training_seconds','new_gradient_banks','bank_seconds',
                'training_plus_bank_hours','api_dispatches','test_labels')}
    assert summary['new_fits']<=160 and summary['new_gradient_banks']==5
    summary.update(posted_units=q['posted_units'],completed_responses=q['completed'],
                   usage_reviews=q['usage_reviews'],recovery=q['transport_recoveries'],repairs=q['repair_attempts'])
    return ledger,summary


if __name__=='__main__':
    ledger,summary=audit()
    with (HERE/'cost.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,ledger[0].keys())
        w.writeheader();w.writerows(ledger)
    (HERE/'cost.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))
