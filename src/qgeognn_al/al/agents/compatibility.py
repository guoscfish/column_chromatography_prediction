"""Versioned, finite offline replay of historical transport decisions.

No client, credential lookup, clock, sleep or dispatch exists here. A WOULD_RETRY
result describes the frozen controller, including its unconfirmed-outcome risk;
it never authorizes an online request. Online execution keeps DurableTransport's
started-only fail-closed rule and an explicit finite call budget. These identities
do not override AgentProfile prompts/correction quotas. Later NoCW hash-hint
amendments and external controller scheduling require their own full transcripts;
answer_attempts records a source limit, not an executable correction loop.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import hashlib
import json
import re

SOURCE_COMMIT = 'b1a6ed7a7bdca05487eb13ddd7b62c8a70870b28'
_CW = 'studies/active_learning/free_cw_sol61_xhigh_five_to1485_20261101/'


@dataclass(frozen=True)
class TransportPolicy:
    name: str
    source_path: str
    source_sha256: str
    parent: str | None
    transport_attempts: int | None
    answer_attempts: int | None
    backoff: tuple[int, ...]
    reclassify_5xx: bool = False
    retry_403: bool = False
    terminal_retry_codes: tuple[str, ...] = ('server_error', 'rate_limit_exceeded')
    reconcile_dead_owner: bool = False
    family: str = 'cw'
    source_commit: str = SOURCE_COMMIT


_BASE = TransportPolicy('cw_direct_sse_20261101', 'scripts/studies/run_free_cw_sol61_five_20261101.py',
    'd9f2276833367c735871c0fbe4556f2fbe1b234596737887ea24f5bdd79d2b61', None, 4, 8, (2, 10, 60))
_PARALLEL = replace(_BASE, name='cw_parallel_20261101', parent=_BASE.name,
    source_path='scripts/studies/run_free_cw_parallel_20261101.py',
    source_sha256='bb55033d833c21e090a7a82cacfdc89d9c0cf04c271931a0190ca84a3127238c',
    backoff=(2, 10, 60, 120, 120, 300, 600), reclassify_5xx=True)
_PERSIST = replace(_PARALLEL, name='cw_persistent_v2_20261102', parent=_PARALLEL.name,
    source_path='scripts/studies/run_free_cw_persistent_20261102.py',
    source_sha256='422ba10c872e44c63924d98ac256c655f9ea62ac2a1788d0c3b2f7698f0525e7',
    transport_attempts=None, answer_attempts=None, backoff=(2, 10, 60, 120, 300, 600), reconcile_dead_owner=True)
_H2 = replace(_PERSIST, name='cw_h2_20261102', parent=_PERSIST.name,
    source_path=_CW+'transport_recovery_20261102/upstream_h2_worker.py',
    source_sha256='fb813e5dd4e170d03a7f7b60dc98daa326459b49c3f6594382d6895460ce1bbd',
    terminal_retry_codes=(*_PERSIST.terminal_retry_codes, 'upstream_http2_stream_error'))
_403 = replace(_H2, name='cw_http403_20261102', parent=_H2.name,
    source_path=_CW+'http403_recovery_20261102/controller_overlay.py',
    source_sha256='c8c7fb7674ae9c6d7489f914259d83f45f62d68259efd927167d3744687fa16b', retry_403=True)
_IMMEDIATE = replace(_403, name='cw_immediate_20261102', parent=_403.name,
    source_path=_CW+'immediate_retry_20261102/controller_overlay.py',
    source_sha256='bd5855ad636e62531f8b53c84d6d0c3141e653e85fe633aa5c154ea93d0f9ec3', backoff=(0,))
_UPSTREAM = replace(_IMMEDIATE, name='cw_upstream_20261104', parent=_IMMEDIATE.name,
    source_path=_CW+'upstream_error_recovery_20261104/controller_overlay.py',
    source_sha256='e867e0a965ea790568313e79a8513545fe69d593df1a4c3e09c7eab9ec15581f',
    terminal_retry_codes=(*_IMMEDIATE.terminal_retry_codes, 'upstream_error'))
_MANUAL = replace(_UPSTREAM, name='cw_manual401_20261109', parent=_UPSTREAM.name,
    source_path=_CW+'manual_resume_20261109/controller_overlay.py',
    source_sha256='9be9e1d83c350d0546fe07f42ad46ba5d26c72bc8deb8ddd50dac7e8e15659e1',
    source_commit='44be2c0070219d71b2560604f8234a390cc14304')
_NOCW = replace(_BASE, name='nocw_audited_sse_v1', parent=None,
    source_path='scripts/studies/run_qgeognn_v2_row_llm_nocw_stream.py',
    source_sha256='b4afd4ba595ca604e613928ee803db93109dfcaab8d564cc6a87bc771e4372bc',
    transport_attempts=None, answer_attempts=3, backoff=(30, 60, 120, 240, 300), family='nocw')
_NOCW_UNBOUNDED = replace(_NOCW, name='nocw_unbounded_v2_20261031', parent=_NOCW.name,
    source_path='scripts/studies/run_qgeognn_v2_row_llm_nocw_unbounded_v2.py',
    source_sha256='cc538b10c558bf22d3726607380168a877f9e65f894ea69ae04b0e1809c9684c', answer_attempts=None)
_NOCW_V3 = replace(_NOCW_UNBOUNDED, name='nocw_unbounded_v3_20261031', parent=_NOCW_UNBOUNDED.name,
    source_path='scripts/studies/run_qgeognn_v2_row_llm_nocw_unbounded_v3.py',
    source_sha256='9738a63c27626a1958c5f0ac1d3876ff1a038a7c01db31be307851aa8ddf7a6e')
_POLICIES = {p.name:p for p in (_BASE, _PARALLEL, _PERSIST, _H2, _403, _IMMEDIATE,
                              _UPSTREAM, _MANUAL, _NOCW, _NOCW_UNBOUNDED, _NOCW_V3)}


def policy_names():
    return tuple(_POLICIES)


def get_transport_policy(name):
    if isinstance(name, TransportPolicy):
        if _POLICIES.get(name.name) != name:
            raise ValueError('unregistered transport revision')
        return name
    try:
        return _POLICIES[name]
    except (KeyError, TypeError) as error:
        raise ValueError('explicit frozen transport revision required') from error


def lineage(name):
    policy=get_transport_policy(name)
    return (*lineage(policy.parent), policy) if policy.parent else (policy,)


def historical_fingerprint(record):
    """Nov9 receipt fingerprint; full pinned record, not only its HTTP status."""
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False).encode()).hexdigest()


def legacy_request_body(messages, config):
    """Pure original direct-SSE body_for; retries stay in the request hash only."""
    return {'model':config['model'], 'input':messages, 'reasoning':{'effort':config['reasoning_effort']},
            'tools':[], 'store':False, 'max_output_tokens':config['max_output_tokens'],
            **config['sampling_parameters'], 'stream':True}


def completed_response(response, requested_model, *, locked_model=None):
    """Validate a sanitized historical response, excluding raw reasoning text."""
    if not isinstance(response, dict) or set(response)-{'id','model','status','usage','output'}:
        raise ValueError('only sanitized completed response fields allowed')
    model=response.get('model')
    if (response.get('status')!='completed' or not isinstance(model,str)
            or not (model==requested_model or model.startswith(requested_model+'-'))
            or not isinstance(response.get('id'),str) or not response['id']):
        raise ValueError('incomplete/wrong-model/missing-response-id response')
    if locked_model is not None and model!=locked_model:
        raise ValueError('served model differs from first locked identity')
    output=response.get('output',[])
    if not isinstance(output,list):raise ValueError('invalid output')
    text=[]
    for item in output:
        if not isinstance(item,dict) or item.get('type') not in ('message','reasoning'):
            raise ValueError('native tool output rejected')
        if item['type']=='reasoning':
            if set(item)!={'type'}:raise ValueError('raw reasoning is outside replay schema')
            continue
        if set(item)-{'type','id','status','role','content'}:raise ValueError('invalid message item')
        for part in item.get('content',[]):
            if not isinstance(part,dict) or set(part)-{'type','text','annotations','logprobs'}:
                raise ValueError('invalid output content')
            if part.get('type')=='output_text':
                if not isinstance(part.get('text'),str):raise ValueError('invalid output text')
                text.append(part['text'])
    answer=''.join(text)
    if not answer.strip():raise ValueError('empty provider response')
    return answer, {'response_id':response['id'], 'served_model':model,
                    'usage':response.get('usage'), 'native_tool_calls':0}


def _retryable(policy, record, pinned_401):
    if record.get('fatal_protocol_error'):
        reason=record.get('reason')
        if policy.name==_MANUAL.name and reason=='provider HTTP 401':
            return historical_fingerprint(record) in pinned_401
        if reason in tuple('provider terminal code: '+c for c in policy.terminal_retry_codes):
            # server_error/rate_limit are already TransportError in the base, not
            # persisted fatal records. Only explicit later overlays reclassify.
            return reason not in ('provider terminal code: server_error',
                                  'provider terminal code: rate_limit_exceeded')
        if policy.retry_403 and reason=='provider HTTP 403':return True
        match=re.fullmatch(r'provider HTTP (\d{3})',reason or '')
        return bool(policy.reclassify_5xx and match and 500<=int(match[1])<=599)
    status=record.get('http_status')
    if status is not None:
        if policy.family=='nocw':return status not in (400,401,403,404,405,422)
        return status in (408,409,429) or (type(status) is int and
            (500<=status<=599 if policy.reclassify_5xx else status in (500,502,503,504)))
    allowed=('TransportError','ConnectError','ReadError','ReadTimeout','ConnectTimeout',
             'RemoteProtocolError','WriteError','WriteTimeout','PoolTimeout',
             'InterruptedWorkerWithoutLocalCompletion')
    return record.get('error_type') in allowed or (
        policy.transport_attempts is None and record.get('error_type')=='JSONDecodeError')


def decide_attempt(name, record, *, attempt_index, round_index=0, turn=0,
                   pinned_401_fingerprints=(), online_budget=None, resuming=False,
                   consecutive_new_failures=None):
    """Return a finite decision, never dispatch. A record is one ledger outcome.

    online_budget changes the *reported* decision to the current stricter policy;
    it does not authorize execution. Historic dead-owner retry remains explicitly
    unconfirmed and is forbidden by the controlled-online policy.
    """
    policy=get_transport_policy(name)
    if any(type(i) is not int or i<0 for i in (attempt_index,round_index,turn)):
        raise ValueError('nonnegative exact ledger indices required')
    if online_budget is not None and (type(online_budget) is not int or not 1<=online_budget<=16):
        raise ValueError('controlled online decisions require a finite budget 1..16')
    if type(resuming) is not bool or (consecutive_new_failures is not None and (
            type(consecutive_new_failures) is not int or consecutive_new_failures<1)):
        raise ValueError('explicit resume state and positive new-failure count required')
    if any(not re.fullmatch('[0-9a-f]{64}',p) for p in pinned_401_fingerprints):
        raise ValueError('manual 401 requires exact pinned receipt fingerprints')
    if not isinstance(record,dict):raise ValueError('ledger record required')
    if record.get('success') is True:
        return {'action':'REUSE_COMPLETED','delay_seconds':0,'provider_outcome':'confirmed_local_success'}
    if record.get('started_only') is True:
        if online_budget is not None or not policy.reconcile_dead_owner or not (
                record.get('seed_lease_held') is True and record.get('owner_alive') is False):
            return {'action':'STOP_AMBIGUOUS','delay_seconds':0,'provider_outcome':'unconfirmed'}
        return {'action':'WOULD_RECONCILE_THEN_RETRY','delay_seconds':0,'provider_outcome':'unconfirmed'}
    # Source resume loops skip any persisted nonfatal failure without sleeping;
    # fresh failures are classified and back off before another physical call.
    if not (resuming and record.get('success') is False and not record.get('fatal_protocol_error')) and not _retryable(policy,record,pinned_401_fingerprints):
        return {'action':'STOP_FATAL','delay_seconds':0,'provider_outcome':'failed_or_unconfirmed'}
    cap=8 if policy.name==_PARALLEL.name and round_index==0 and turn==0 else policy.transport_attempts
    if online_budget is not None:cap=online_budget if cap is None else min(cap,online_budget)
    if cap is not None and attempt_index+1>=cap:
        return {'action':'STOP_BUDGET','delay_seconds':0,'provider_outcome':'failed_or_unconfirmed'}
    backoff_index=(consecutive_new_failures-1 if policy.family=='nocw' and consecutive_new_failures is not None else attempt_index)
    return {'action':'WOULD_RETRY','delay_seconds':0 if resuming else policy.backoff[min(backoff_index,len(policy.backoff)-1)],
            'provider_outcome':'failed_or_unconfirmed'}


def replay_sse_events(name, events, *, requested_model, locked_model=None):
    """Consume a finite sanitized event recording, never raw provider streams.

    Actual source-visible answers and harmless metadata may be replayed. Original
    reasoning, HTTP headers and credentials are deliberately outside this API.
    The first validated completion wins, including an already completed stream
    whose trailer or connection close later failed.
    """
    policy=get_transport_policy(name)
    if not isinstance(events,(list,tuple)) or len(events)>10000:
        raise ValueError('finite explicit event recording required')
    for index,event in enumerate(events):
        if not isinstance(event,dict) or set(event)-{'type','sequence_number','response','code'}:
            raise ValueError('event outside sanitized replay schema')
        kind=event.get('type')
        if kind=='response.completed':
            answer,provenance=completed_response(event.get('response'),requested_model,locked_model=locked_model)
            return {'status':'COMPLETED','answer':answer,'provenance':provenance,'events_consumed':index+1}
        if kind in ('response.failed','response.incomplete','error'):
            response=event.get('response',{})
            if not isinstance(response,dict) or set(response)-{'id','status','error'}:
                raise ValueError('terminal event outside sanitized schema')
            error=response.get('error',{})
            if not isinstance(error,dict) or set(error)-{'code'}:
                raise ValueError('terminal error must contain code only')
            code=error.get('code',event.get('code','unknown'))
            if policy.family=='nocw':
                transient=(kind=='response.failed' and code in ('server_error','rate_limit_exceeded')) or (
                    kind=='error' and code not in ('invalid_api_key','insufficient_quota','model_not_found','invalid_request_error'))
            else:transient=code in policy.terminal_retry_codes
            return {'status':'TRANSIENT_FAILURE' if transient else 'FATAL_FAILURE',
                    'code':code,'events_consumed':index+1}
        response=event.get('response',{})
        if not isinstance(response,dict) or set(response)-{'id','status','model'}:
            raise ValueError('nonterminal event must contain metadata only')
    return {'status':'TRANSIENT_FAILURE','code':'stream_ended_before_completed','events_consumed':len(events)}


def replay_attempt_ledger(name, records, *, request_sha256, requested_model,
                          locked_model=None, pinned_401_fingerprints=(), online_budget=None,
                          round_index=0, turn=0, resuming=True):
    """Replay finite source receipts, returning success before any later outcome.

    Records must already be an authorized hash-verified snapshot. This validates
    request/model binding; it is not a snapshot reader or an online retry engine.
    """
    if not isinstance(request_sha256,str) or not re.fullmatch('[0-9a-f]{64}',request_sha256):
        raise ValueError('exact original request SHA256 required')
    if not isinstance(records,(list,tuple)) or len(records)>10000:
        raise ValueError('finite ledger recording required')
    decisions=[]
    for index,record in enumerate(records):
        if not isinstance(record,dict) or record.get('request_sha256')!=request_sha256:
            raise ValueError('historical ledger request drift')
        if record.get('success') is True:
            provenance=record.get('provenance',{})
            # A completed receipt contains final text only, not raw reasoning.
            response={'status':'completed','id':provenance.get('response_id'),
                'model':provenance.get('served_model'),'usage':provenance.get('usage'),
                'output':[{'type':'message','content':[{'type':'output_text','text':record.get('answer')}]}]}
            completed_response(response,requested_model,locked_model=locked_model)
        decision=decide_attempt(name,record,attempt_index=index,round_index=round_index,turn=turn,
            pinned_401_fingerprints=pinned_401_fingerprints,online_budget=online_budget,resuming=resuming)
        decisions.append(decision)
        if decision['action'] not in ('WOULD_RETRY','WOULD_RECONCILE_THEN_RETRY'):
            return {'decision':decision,'decisions':decisions,'records_consumed':index+1,
                    'provider_calls':0,'scope':'OFFLINE_TRANSPORT_DECISIONS_ONLY'}
    return {'decision':{'action':'AWAIT_RECORDED_OUTCOME'},'decisions':decisions,
            'records_consumed':len(records),'provider_calls':0,'scope':'OFFLINE_TRANSPORT_DECISIONS_ONLY'}
