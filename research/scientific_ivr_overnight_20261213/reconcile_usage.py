"""Recover a single, already billed Sol completion with over-limit reasoning usage."""
from decimal import Decimal
from pathlib import Path
from research.lmabo_adaptive_acquisition_20261209 import live_scientific as api


def ensure(ok,msg):
    if not ok:raise ValueError(msg)


def usage_check(u,terminal):
    keys={'input_tokens','output_tokens','reasoning_tokens','total_tokens'}
    ensure(keys<=set(u) and all(type(v) is int and v>=0 for v in u.values()) and
           all(terminal[k]==v for k,v in u.items()),'inconsistent usage evidence')
    ensure(u['input_tokens']+u['output_tokens']==u['total_tokens']<=api.CONTEXT and
           0<=u['output_tokens']-u['reasoning_tokens']<=api.MAX_OUTPUT<u['output_tokens'] and
           u.get('cached_tokens',0)<=u['input_tokens'],'outside reconciled usage limits')


def recover(j,p,auth,candidates):
    read=lambda fname:api.read(p/(fname+'.json'))
    record,stop,debit=map(read,['reservation','attempt_reply','debit'])
    cfg=read('dispatched_request')
    started,terminal=read('sse_created'),read('sse_terminal')
    raw,meta=read('raw_provider_response'),read('raw_provider_receipt')
    response,identity=api.old.recover_completed_response(raw,api.PROFILE,model_lock=j/'provider_model_lock.json',metadata=meta)
    api._check_route(identity)
    expected=read('reservation')
    original=api.read(j/'jobs'/expected['job_id']/'eit_request.json')
    ensure(cfg==api.make_request({**original['binding'],'study_job_id':p.name},0,original['messages'],api.PROFILE)
           and cfg['payload']['max_output_tokens']==api.MAX_OUTPUT and cfg['payload']['reasoning']['effort']=='max','request drift')
    ensure(record['authorization_sha256']==api.digest(auth) and all(stop[k]==v for k,v in record.items())
           and stop['status']=='stopped' and stop['error']=='invalid_or_out_of_contract_usage'
           and record['physical_job_id']==p.name==debit['physical_job_id']
           and debit['reservation_sha256']==api.file_digest(p/'reservation.json')
           and Decimal('0')<=Decimal(debit['posted_units'])<=Decimal(record['budget_charge_units'])
           and debit['request_id_sha256'] in {api.digest(d[k]) for d in [read('http_headers'),started,terminal]
              for k in ['oneapi_request_id','provider_request_id'] if d.get(k)},'invalid debit')
    ensure(cfg['request_id']==started['client_request_id']==terminal['client_request_id']==record['client_request_id']
           and started['response_id']==terminal['response_id']==response.response_id and response.response_id
           and terminal['response_status']==response.status=='completed' and response.text
           and terminal['provider_request_id']==response.provider_request_id
           and terminal['model']==response.served_model==api.MODEL and terminal['reported_reasoning_effort']=='max','wrong response')
    usage_check(response.usage,terminal)
    try:
        parsed=api.science.parse_response(response.text)
        if isinstance(parsed,dict) and 'candidate_ids' in parsed:
            ids=[c['candidate_id'] for c in api.science._decode_main(parsed)['choices']]
            valid=len(ids)==len(set(ids))==api.BATCH and set(ids)<=candidates
        else:valid=None if record['job_id'].endswith('-repair') else False
    except (KeyError,TypeError,ValueError,RecursionError):valid=False
    evidence=dict(original_stop_sha256=api.file_digest(p/'attempt_reply.json'),raw_sha256=api.digest(raw),
                  debit_sha256=api.file_digest(p/'debit.json'),rule_sha256=api.file_digest(Path(__file__).with_name('TRANSPORT.md')),
                  non_reasoning_output=response.usage['output_tokens']-response.usage['reasoning_tokens'])
    api.once(p/'usage_review.json',evidence)
    return dict(**record,status='completed',model=api.MODEL,model_identity=identity,text=response.text,
                response_id=response.response_id,provider_request_id=response.provider_request_id,usage=response.usage,
                primary_b32_ids_pass=valid,estimated_fee_units=auth['pricing']['fixed_per_physical_attempt_units'],
                gateway_ledger_verified=True,usage_review_sha256=api.file_digest(p/'usage_review.json'))
