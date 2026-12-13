"""Mac-only, scoped Sol/max relay for frozen Scientific PureLLM, no other provider."""
import json, os, re, sys, time
from decimal import Decimal
from pathlib import Path
from hashlib import sha256
from research.lmabo_adaptive_acquisition_20261209 import live_scientific as api
from .sol.stage_first import HASHES,SEEDS

os.umask(0o077)
HERE=Path(__file__).resolve().parent
PRIVATE=Path.home()/'.config/purellm/scientific-sol-20261213'
J=PRIVATE/'journal'
O=PRIVATE/'outbox'
read,once,sha,digest=api.read,api.once,api.file_digest,api.digest
NAME=re.compile(r'sol-l333-(157|887|2357|6101|12203)-r([0-9])(-repair)?$')
RELEASE=read(HERE.parent/'lmabo_adaptive_acquisition_20261209/evidence/sol_max_synthetic_probe_20261211.json')
def require(condition,error):
    if not condition: raise ValueError(error)


def authorize():
    require(api.MODEL=='gpt-6.2-sol' and api.PROFILE.reasoning_effort=='max' and RELEASE['status']=='PASS','model')
    api._check_route(RELEASE['identity'])
    require(all(p.stat().st_uid==os.geteuid() and p.stat().st_mode & 0o077==0 for p in (PRIVATE,J,O)),'private permissions')
    with api.key_text(api._qualified_key_path()) as key:
        fingerprint=api.credential_binding(key)
    scope=J/'authorization.json'
    auth=dict(scope='scientific-4g-L333-sol-max-20261213',authorization_reference='User 2026-12-13 L333 five seeds Sol/max, overnight experiments',
              max_spend_units='20',pricing={'fixed_per_physical_attempt_units':'1.5'},max_physical_attempts=110,
              expires_unix=read(scope)['expires_unix'] if scope.exists() else int(time.time())+24*3600,
              journal_path_sha256=digest(str(J.resolve())),credential_binding_sha256=fingerprint,
              protocol_sha256=sha(HERE/'PROTOCOL.md'),job_prefix='sol-l333',approved_seeds=list(SEEDS),
              model=api.MODEL,reasoning='max',wire_mode=api.PROFILE.wire_mode)
    once(scope,auth)
    once(J/'provider_model_lock.json',RELEASE['identity'])
    return auth


def roles(w,seed,t):
    n=333+32*t
    require([w[k] for k in ('seed','round','selection_count','observed_count','candidate_count')]==[seed,t,32,n,3330-n]
            and w['memory']['mode']=='M2','support')
    parts=[]
    for role,regex,count in [('observed',api.OBSERVED,n),('candidates',api.CANDIDATE,3330-n)]:
        index=w['table_columns'][role].index('id')
        ids=[x[index] for g in w['molecules'].values() for x in g[role]]
        require(len(ids)==len(set(ids))==count and all(regex.fullmatch(i) for i in ids),'role ids')
        parts.append(set(ids))
    require(not {v[2:] for v in parts[0]} & {v[2:] for v in parts[1]},'overlap')
    return parts


def check(name):
    match=NAME.fullmatch(name)
    require(match is not None,'unknown job')
    seed,t,repair=int(match[1]),int(match[2]),bool(match[3])
    path=O/name/'request.json'
    require(path.is_file() and not path.is_symlink() and not path.stat().st_mode & 0o077,'private packet')
    j=read(path);ready=read(path.with_name('ready.json'));b=j['binding'];m=j['messages']
    require(set(j)==api.old.JOB_FIELDS and j['job_id']==name and j['kind']=='formal' and j['attempt']==int(repair),'envelope')
    require(all(ready[k]==v for k,v in dict(job_id=name,seed=seed,round=t,request_sha256=sha(path),test_truth_access_count=0).items()),'handoff')
    require((b['seed'],b['round'],b['schema_version'],b['prompt_version'],b['arm'])==
            (seed,t,api.science.SCHEMA,api.science.SCHEMA,'Task-D-LLM-proposal'),'binding')
    require(set(b)==(api.BINDING_FIELDS-{'switch_provenance_sha256'})|(api.REPAIR_FIELDS if repair else set()),'fields')
    prompt=api.science.PROMPT.read_text().strip()
    require([v['role'] for v in m]==['system','user']+['user']*repair and m[0]['content']==prompt
            and all(set(x)=={'role','content'} for x in m) and b['prompt_sha256']==digest(prompt)
            and b['base_messages_sha256']==digest(m[:2]),'prompt')
    w=json.loads(m[1]['content'])
    obs,cands=roles(w,seed,t)
    require(digest(w)==b['wire_packet_sha256'] and digest(api.baseline_wire.unpack_baseline_packet(w))==b['display_packet_sha256'],'packet')
    if not repair and t==0:
        encoded=(api.dumps(dict(j,job_id=f'd-formal-shared-{seed}-r0'),sort_keys=True)+'\n').encode()
        require(sha256(encoded).hexdigest()==HASHES[seed]==ready['original_request_sha256'],'not P0 initial packet')
    else:
        parent=f'sol-l333-{seed}-r{t if repair else t-1}'
        matches=[]
        for tag in ([parent] if repair else [parent,parent+'-repair']):
            pp=J/'jobs'/tag/'provider_reply.json'
            if pp.exists() and sha(pp)==ready['previous_reply_file_sha256'] and read(pp)['request_sha256']==ready['previous_request_sha256']:
                matches.append(pp)
        require(len(matches)==1,'previous reply')
        prev=read(matches[0].with_name('eit_request.json'))
        if repair:
            api._check_repair(j,prev,read(matches[0]),ready)
        else:
            old=json.loads(prev['messages'][1]['content']);a,u=roles(old,seed,t-1)
            require(ready['checkpoint_sha256']==b['checkpoint_sha256'] and b['split_sha256']==prev['binding']['split_sha256']
                    and a<=obs and cands<=u and obs-a=={'O-'+i[2:] for i in u-cands}==set(w['memory']['latest_feedback_ids'])
                    and w['table_columns']==old['table_columns'] and w['initial_L333_scales_ml']==old['initial_L333_scales_ml'],'successor')
    return path,j,cands


def settle(saved,auth):
    dest=saved/'debit.json'
    if dest.exists():return read(dest)
    record=read(saved/'reservation.json')
    known=set()
    for filename in ('http_headers.json','sse_created.json','sse_terminal.json','attempt_reply.json'):
        if (saved/filename).is_file():
            known.update(v for k,v in read(saved/filename).items() if k in ('provider_request_id','oneapi_request_id') and isinstance(v,str) and v)
    with api.key_text(api._qualified_key_path()) as key:
        require(api.credential_binding(key)==auth['credential_binding_sha256'],'credential drift')
        raw,at=api._get(api.build_opener(api.ProxyHandler({}),api.NoRedirect()),api.LOG_URL,key,limit=api.MAX_LOG_BYTES,timeout=45)
    log=json.loads(raw)
    require(log['success'] is True and isinstance(log['data'],list),'debit log')
    hits=[v for v in log['data'] if v.get('type')==2 and v.get('request_id') in known and v.get('model_name',v.get('model'))==api.MODEL]
    if not hits: return None
    require(len(hits)==1 and type(hits[0]['quota']) is int and hits[0]['quota']>=0,'ambiguous debit')
    row=hits[0]
    value=dict(physical_job_id=saved.name,reservation_sha256=sha(saved/'reservation.json'),request_id_sha256=digest(row['request_id']),
               posted_units=api.quota_units(row['quota']),quota=row['quota'],observed_unix=at,log_body_sha256=sha256(raw).hexdigest())
    once(dest,value)
    require(Decimal(value['posted_units'])<=Decimal(record['budget_charge_units']),'hold exceeded')
    return value


def dispatch(name):
    path,j,cands=check(name)
    with api.operation_lock(J):
        auth=authorize()
        saved=J/'jobs'/name
        once(saved/'eit_request.json',j)
        for recovery in (False,True):
            result=api._run_attempt(J,path,j,sha(path),cands,auth,recovery=recovery)
            physical=J/'jobs'/result['physical_job_id']
            debit=None
            if not result.get('safe_retry'):
                for wait in (0,5,15,30,60):
                    time.sleep(wait)
                    debit=settle(physical,auth)
                    if debit:break
                require(debit,'unsettled request')
            if debit and result.get('error')=='invalid_or_out_of_contract_usage':
                from .reconcile_usage import recover
                result=recover(J,physical,auth,cands)
            if result['status']=='completed':
                api._check_route(result['model_identity'])
                once(saved/'provider_reply.json',result)
                once(path.with_name('provider_reply.json'),result)
                return dict(name=name,status='completed',attempt=physical.name,usage=result['usage'],posted=debit['posted_units'])
            # Also cover a settled terminal SSE error with no retained response.
            terminal=physical/'sse_terminal.json'
            settled_error=(debit and result.get('error')=='error' and terminal.is_file()
                       and read(terminal)['event_type']=='error' and read(terminal)['client_request_id']==result['client_request_id']
                       and not (physical/'raw_provider_response.json').exists()
                       and not (physical/'provider_reply.json').exists()
                       and read(physical/'sse_created.json')['model']==api.MODEL
                       and read(physical/'dispatched_request.json')['payload']['reasoning']['effort']=='max'
                       and not result.get('retained_identity'))
            if recovery or not (settled_error or result.get('safe_retry') or (debit and result.get('error') in api.RECONCILED_RECOVERABLE)):
                raise RuntimeError((name,result.get('error'),'transport stopped'))
            once(saved/'transport_recovery.json',dict(request_sha256=sha(path),reason=result['error']))


if __name__=='__main__':
    for name in sys.argv[2:]:
        if sys.argv[1]=='check':
            p,j,c=check(name)
            print(name,sha(p),len(c))
        elif sys.argv[1]=='dispatch':
            print(dispatch(name),flush=True)
