"""Aggregate disjoint post-main runs using measured times and sealed receipts."""
from pathlib import Path
from hashlib import sha256
import json,csv,math

ROOT=Path(__file__).resolve().parent
X=ROOT/'s1n'
DATA=X/'evidence/results'
read=lambda p:json.loads(p.read_bytes())
digest=lambda p:sha256(p.read_bytes()).hexdigest()

def check():
    v=read(X/'verified.json')
    assert v['complete'] and v['verified_fits']==45
    for s,rows in v['rows'].items():
        audit=DATA/'audit'/f'seed_{s}.json'
        contract=DATA/'contracts'/audit.name
        c=read(contract)
        assert c['prefix_admission_sha256']==digest(audit) and len(rows)==c['main_fit_cap']==9
        assert read(audit)['origins_sha256']==digest(X/'origins.json') and read(audit)['contract_sha256']==digest(X/'CONTRACT.md')
        for f in ('guard.py','extend.py'):
            assert c['program'][f]==digest(X/f)
        for b,i in zip(range(397,654,32),rows,strict=True):
            name=f'seed_{s}_L{b}.json'
            assert i['receipt_sha256']==digest(DATA/'receipts'/name) and i['contract_sha256']==digest(contract)
            assert all(i[k]==x for k,x in read(DATA/'intents'/name).items())
            assert i['b32_replay']=='PASS' and i['api_requests']==i['test_truth_access_count']==0
            assert i['budget']==b and not i['acquisition']['gradient_cache_reused']
    return [i for rows in v['rows'].values() for i in rows]


def table():
    rec=check()
    sol=read(ROOT/'sol/results/cost.json')
    cov=read(ROOT/'coverage/cost.json')
    d=read(ROOT/'sol_revision/cost.json')
    with (ROOT/'repeats/tables/resources.csv').open() as f:
        rep=next(i for i in csv.DictReader(f) if i['target']=='total')
    with (ROOT/'sol/results/cost_api.csv').open() as f:
        charges=list(csv.DictReader(f))
    assert sol['debits']==sol['physical_attempts']==len(charges)==19 and all(i['requested_effort']=='max' for i in charges)
    assert sum(i['reported_effort']=='max' for i in charges)==18
    rows=[]
    def add(name,n,fit,diagnosis=None,sel=None,gradient=0,seconds=0,api=0,cost=0):
        rows.append(dict(study=name,new_fits=n,fit_wall_seconds=fit,diagnostic_seconds=diagnosis,
                     selection_seconds_including_bank=sel,gradient_banks=gradient,gradient_seconds=seconds,
                     measured_seconds=fit+(diagnosis or 0)+(sel or 0),api_attempts=api,posted_units=float(cost)))
    add('Sol_max',sol['new_fits'],sol['fit_wall_seconds'],sol['diagnostic_wall_seconds'],sol['selection_wall_seconds'],
        api=sol['physical_attempts'],cost=sol['posted_units'])
    add('fixed_batch',int(rep['new_fits']),float(rep['training_seconds']))
    add('condition_change',cov['fits'],cov['fit_seconds'],cov['diagnostic_seconds'],cov['selection_seconds'])
    add('D_Sol',d['new_fits'],d['fit_wall_seconds'],d['diagnostic_wall_seconds'])
    total=lambda k:sum(i[k] for i in rec)
    add('S1N',len(rec),total('fit_wall_seconds'),total('diagnostic_wall_seconds'),total('selection_wall_seconds'),
        len(rec),sum(i['acquisition']['gradient_bank_seconds'] for i in rec))
    rows.append(dict(study='total',**{k:sum((r[k] or 0) for r in rows) for k in rows[0] if k!='study'}))
    assert rows[-1]['new_fits']==180
    with (ROOT/'cost.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    print(rows[-1],rows[-1]['measured_seconds']/3600)

if __name__=='__main__':table()
