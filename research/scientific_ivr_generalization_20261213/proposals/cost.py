"""Read-only audit of local Sol receipts. No keys, message text or raw identifiers exported."""
from decimal import Decimal
import csv
import json
from pathlib import Path
from hashlib import sha256
import re

HERE=Path(__file__).resolve().parent
J=Path.home()/'.config/purellm/sol-draws-20261213/journal'
OUT=HERE/'results'
MODEL='gpt-6.2-sol'

def sha(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def check(ok,reason):
    if not ok:raise ValueError(reason)


def audit(j=J):
    auth=read(j/'authorization.json')
    lock=read(j/'provider_model_lock.json')
    check(sha(HERE/'PROTOCOL.md')==auth['protocol_sha256'] and auth['model']==lock['requested_model']==lock['served_model']==MODEL
          and auth['reasoning']==lock['requested_reasoning_effort']==lock['reported_reasoning_effort']=='max','scope drift')
    calls=[];bindings=set(); primary={}; response_ids=set(); client_ids=set()
    for f in sorted((j/'jobs').glob('*/reservation.json')):
        p=f.parent
        r=read(f)
        req=read(p/'dispatched_request.json')
        payload=req['payload']
        check(r['physical_job_id']==p.name and r['request_sha256']==sha(j/'jobs'/r['job_id']/'eit_request.json')
              and r['client_request_id']==req['request_id'] and payload['model']==MODEL and payload['reasoning']['effort']=='max'
              and r['wire_mode']=='responses_stream','wrong packet')
        match=re.fullmatch(r'sol-pair-(157|887|2357|6101|12203)-r(0)-[ab](-repair)?(-transport-recovery)?',p.name)
        check(match,'unexpected physical job')
        seed,t=int(match[1]),int(match[2])
        draw=p.name.split('-')[4]
        check(req['request_id'] not in client_ids,'physical request repeated')
        client_ids.add(req['request_id'])
        if not match[3]:
            check(primary.setdefault(seed,payload)==payload,'wire input changed')
        row=dict(job=p.name,seed=seed,draw=draw,source_L=333+32*t,repair=int(bool(match[3])),transport_recovery=int(bool(match[4])),
                 model=MODEL,requested_effort='max',request_sha256=r['request_sha256'])
        terminal=p/'attempt_reply.json'
        if terminal.exists():
            a=read(terminal)
            check(all(a[k]==v for k,v in r.items()),'mismatched attempt')
            row.update(status=a['status'],error=a.get('error',''))
            if (p/'usage_review.json').exists():
                reviewed=read(j/'jobs'/r['job_id']/'provider_reply.json')
                check(reviewed['usage_review_sha256']==sha(p/'usage_review.json') and
                      read(p/'usage_review.json')['original_stop_sha256']==sha(terminal) and
                      all(reviewed[k]==v for k,v in r.items()),'review mismatch')
                a=reviewed
                row.update(status='completed_after_usage_review')
            if a['status']=='completed':
                reply=j/'jobs'/r['job_id']/'provider_reply.json'
                check(a['model_identity']==lock and a['model']==MODEL and a==read(reply),'model or response drift')
                check(a.get('response_id') and a['response_id'] not in response_ids,'duplicated provider response')
                response_ids.add(a['response_id'])
                row.update(reported_effort=lock['reported_reasoning_effort'],reply_sha256=sha(reply))
                bindings.add((r['request_sha256'],sha(reply)))
                u=a['usage']
                check(u['input_tokens']+u['output_tokens']==u['total_tokens'],'token mismatch')
                for k in ('input_tokens','cached_tokens','output_tokens','reasoning_tokens','total_tokens'):
                    row[k]=u.get(k)
            if (p/'sse_terminal.json').exists():row['terminal_seconds']=read(p/'sse_terminal.json').get('elapsed_seconds')
        else:row.update(status='pending')
        if (p/'debit.json').exists():
            d=read(p/'debit.json')
            check(d['reservation_sha256']==sha(f) and Decimal('0')<=Decimal(d['posted_units'])<=Decimal(r['budget_charge_units']),'invalid debit')
            row.update(posted_units=d['posted_units'],debit_sha256=sha(p/'debit.json'))
        calls.append(row)
    fits=[]
    for f in sorted((HERE/'receipts').glob('*-?.json')):
        m=read(f)
        check((m['accepted_request_sha256'],m['accepted_reply_sha256']) in bindings and m['test_truth_access_count']==0,'unbound training')
        check(m['score_sha256']==sha(HERE/'scores'/f"{m['seed']}.json") and m['budget']==365,'bad score')
        fits.append({k:m[k] for k in ['draw','seed' ,'budget','new_fits','fit_wall_seconds','diagnostic_wall_seconds',
                                         'selection_wall_seconds','training_seconds','new_gradient_banks','accepted_after_repair']})
    total=sum(Decimal(c.get('posted_units','0')) for c in calls)
    check(len(calls)<=auth['max_physical_attempts'] and total<=Decimal(auth['max_spend_units']) and len(fits)<=10,'over cap')
    for f in (HERE/'scores').glob('*.json'):
        result=read(f)
        for draw,m in result['arms'].items():
            ids=[c.get('reply_sha256') for c in calls if c['draw']==draw and c['seed']==result['seed'] and c.get('reply_sha256')]
            check(sorted(ids)==sorted(m['replies']),'response not bound to both accepted and rejected proposals')
    summary=dict(distinct_completed_responses=len(response_ids),primary_inputs=len(primary),physical_attempts=len(calls),completed=sum(x['status'].startswith('completed') for x in calls),usage_reviews=sum(x['status']=='completed_after_usage_review' for x in calls),
                 repair_attempts=sum(x['repair'] for x in calls),transport_recoveries=sum(x['transport_recovery'] for x in calls),
                 posted_units=str(total),debits=sum('posted_units' in x for x in calls),
                 tool_model=MODEL,reasoning='max',training_receipts=len(fits),
                 **{k:sum(x.get(k) or 0 for x in calls) for k in ('input_tokens','output_tokens','total_tokens','terminal_seconds')},
                 **{k:sum(x[k] for x in fits) for k in ['new_fits','fit_wall_seconds','diagnostic_wall_seconds','selection_wall_seconds','training_seconds','new_gradient_banks']})
    return calls,fits,summary


if __name__=='__main__':
    calls,fits,summary=audit()
    OUT.mkdir(exist_ok=True,parents=True)
    for name,rows in [('api',calls),('fits',fits)]:
        if rows:
            with (OUT/f'cost_{name}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
                w.writeheader();w.writerows(rows)
    (OUT/'cost.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
