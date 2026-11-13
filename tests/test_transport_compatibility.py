"""Source-version boundaries and completion durability; never invoke a provider."""
import copy
import hashlib
import json
from types import SimpleNamespace
import pytest
from src.qgeognn_al.al.agents.compatibility import (get_transport_policy, lineage,
    policy_names, decide_attempt, completed_response, replay_sse_events,
    historical_fingerprint, legacy_request_body, replay_attempt_ledger)
from src.qgeognn_al.al.agents.transport import (ResponsesTransport, DurableTransport,
    ProviderConfig, request_hash)
from src.qgeognn_al.al.workflow.state import write_envelope, read_envelope

BASE='cw_direct_sse_20261101'
PERSIST='cw_persistent_v2_20261102'
H2='cw_h2_20261102'
HTTP403='cw_http403_20261102'
IMMEDIATE='cw_immediate_20261102'
UPSTREAM='cw_upstream_20261104'
MANUAL='cw_manual401_20261109'
NOCW='nocw_audited_sse_v1'
CONFIG=ProviderConfig('gpt-6.1-sol','xhigh','https://example.invalid/v1',max_output_tokens=32768)
MESSAGES=[{'role':'system','content':'frozen full prompt'}, {'role':'user','content':'frozen full packet'}]


def fatal(reason):
    return {'success':False,'fatal_protocol_error':True,'reason':reason}


def response(model='gpt-6.1-sol'):
    return {'status':'completed','id':'original-response','model':model,'usage':{},
            'output':[{'type':'reasoning'},{'type':'message','content':[{'type':'output_text','text':'{"ok":true}'}]}]}


def test_explicit_version_lineage_and_hashes():
    assert len(policy_names())==11
    assert [p.name for p in lineage(UPSTREAM)]==[BASE,'cw_parallel_20261101',PERSIST,H2,HTTP403,IMMEDIATE,UPSTREAM]
    assert all(len(p.source_sha256)==64 for name in policy_names() for p in lineage(name))
    assert get_transport_policy(BASE).answer_attempts==8
    assert get_transport_policy(NOCW).answer_attempts==3
    assert get_transport_policy(PERSIST).transport_attempts is None
    assert get_transport_policy('nocw_unbounded_v2_20261031').answer_attempts is None
    with pytest.raises(ValueError):get_transport_policy('free32')


@pytest.mark.parametrize('version,reason,expected',[
    (BASE,'provider HTTP 522','STOP_FATAL'),
    ('cw_parallel_20261101','provider HTTP 522','WOULD_RETRY'),
    (PERSIST,'provider terminal code: upstream_http2_stream_error','STOP_FATAL'),
    (H2,'provider terminal code: upstream_http2_stream_error','WOULD_RETRY'),
    (H2,'provider terminal code: upstream_http2_stream_error_other','STOP_FATAL'),
    (H2,'provider HTTP 403','STOP_FATAL'),
    (HTTP403,'provider HTTP 403','WOULD_RETRY'),
    (HTTP403,'provider HTTP 403 other','STOP_FATAL'),
    (HTTP403,'provider HTTP 401','STOP_FATAL'),
    (IMMEDIATE,'provider terminal code: upstream_error','STOP_FATAL'),
    (UPSTREAM,'provider terminal code: upstream_error','WOULD_RETRY'),
    (UPSTREAM,'provider terminal code: upstream_error_extra','STOP_FATAL'),
    (MANUAL,'provider HTTP 401','STOP_FATAL'),
    (UPSTREAM,'wrong model','STOP_FATAL'),
])
def test_exact_reclassification_boundaries(version,reason,expected):
    assert decide_attempt(version,fatal(reason),attempt_index=0)['action']==expected


def test_bounded_parallel_initial_override_and_unbounded_offline_only():
    failed={'success':False,'error_type':'ReadTimeout'}
    assert decide_attempt(BASE,failed,attempt_index=3)['action']=='STOP_BUDGET'
    assert decide_attempt('cw_parallel_20261101',failed,attempt_index=3)['action']=='WOULD_RETRY'
    assert decide_attempt('cw_parallel_20261101',failed,attempt_index=3,round_index=1)['action']=='STOP_BUDGET'
    assert decide_attempt(PERSIST,failed,attempt_index=100000)['delay_seconds']==600
    assert decide_attempt(IMMEDIATE,failed,attempt_index=100000)['delay_seconds']==0
    assert decide_attempt(PERSIST,failed,attempt_index=2,online_budget=3)['action']=='STOP_BUDGET'
    for budget in (0,17,True):
        with pytest.raises(ValueError):decide_attempt(PERSIST,failed,attempt_index=0,online_budget=budget)


def test_historical_dead_owner_retry_risk_is_not_online_authorization():
    started={'started_only':True,'seed_lease_held':True,'owner_alive':False}
    assert decide_attempt(BASE,started,attempt_index=0)['action']=='STOP_AMBIGUOUS'
    decision=decide_attempt(PERSIST,started,attempt_index=0)
    assert decision['action']=='WOULD_RECONCILE_THEN_RETRY' and decision['provider_outcome']=='unconfirmed'
    assert decide_attempt(PERSIST,started,attempt_index=0,online_budget=5)['action']=='STOP_AMBIGUOUS'
    assert decide_attempt(PERSIST,{**started,'owner_alive':True},attempt_index=0)['action']=='STOP_AMBIGUOUS'
    assert decide_attempt(PERSIST,{**started,'seed_lease_held':False},attempt_index=0)['action']=='STOP_AMBIGUOUS'


def test_manual401_is_exact_pinned_old_receipt_only():
    receipt={**fatal('provider HTTP 401'),'elapsed_seconds':7,'request_sha256':'a'*64}
    fingerprint=historical_fingerprint(receipt)
    assert fingerprint==hashlib.sha256(json.dumps(receipt,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    assert decide_attempt(MANUAL,receipt,attempt_index=0,pinned_401_fingerprints=[fingerprint])['action']=='WOULD_RETRY'
    assert decide_attempt(MANUAL,{**receipt,'elapsed_seconds':8},attempt_index=0,pinned_401_fingerprints=[fingerprint])['action']=='STOP_FATAL'


@pytest.mark.parametrize('version,kind,code,expected',[
    (BASE,'response.failed','server_error','TRANSIENT_FAILURE'),
    (BASE,'response.failed','upstream_http2_stream_error','FATAL_FAILURE'),
    (H2,'response.failed','upstream_http2_stream_error','TRANSIENT_FAILURE'),
    (UPSTREAM,'error','upstream_error','TRANSIENT_FAILURE'),
    (NOCW,'response.incomplete','server_error','FATAL_FAILURE'),
    (NOCW,'error','unknown','TRANSIENT_FAILURE'),
    (NOCW,'error','invalid_api_key','FATAL_FAILURE'),
])
def test_sanitized_event_versions(version,kind,code,expected):
    event={'type':kind,'response':{'error':{'code':code}}}
    assert replay_sse_events(version,[event],requested_model=CONFIG.model)['status']==expected


def test_success_survives_bad_trailer_and_binding_and_model_are_strict():
    events=[{'type':'response.created','response':{'id':'original-response'}},
            {'type':'response.completed','response':response()}, {'headers':'never read after success'}]
    got=replay_sse_events(BASE,events,requested_model=CONFIG.model)
    assert got['status']=='COMPLETED' and got['events_consumed']==2
    key='a'*64
    success={'request_sha256':key,'success':True,'answer':got['answer'],'provenance':got['provenance']}
    replay=replay_attempt_ledger(PERSIST,[success,{'request_sha256':'wrong'}],request_sha256=key,requested_model=CONFIG.model)
    assert replay['records_consumed']==1 and replay['decision']['action']=='REUSE_COMPLETED'
    with pytest.raises(ValueError,match='request drift'):
        replay_attempt_ledger(PERSIST,[success],request_sha256='b'*64,requested_model=CONFIG.model)
    with pytest.raises(ValueError,match='locked'):
        completed_response(response('gpt-6.1-sol-different'),CONFIG.model,locked_model=CONFIG.model)
    for mutate in ('tool','reasoning','empty','id'):
        bad=response()
        if mutate=='tool':bad['output']=[{'type':'function_call'}]
        elif mutate=='reasoning':bad['output'][0]['summary']='raw reasoning prohibited'
        elif mutate=='empty':bad['output'][1]['content'][0]['text']=' '
        else:bad['id']=''
        with pytest.raises(ValueError):completed_response(bad,CONFIG.model)


def test_legacy_wire_body_retains_complete_messages_and_original_parameters():
    config={'model':CONFIG.model,'reasoning_effort':'xhigh','max_output_tokens':32768,
            'sampling_parameters':{},'transport_attempts':4,'selection_attempts':8}
    original=copy.deepcopy((MESSAGES,config));body=legacy_request_body(MESSAGES,config)
    assert body=={'model':CONFIG.model,'input':MESSAGES,'reasoning':{'effort':'xhigh'},
                  'tools':[],'store':False,'max_output_tokens':32768,'stream':True}
    assert (MESSAGES,config)==original and 'temperature' not in body and 'top_p' not in body


def fake_client(*, close_fails=False, observe=None):
    value=SimpleNamespace(status='completed',id='original-response',model=CONFIG.model,
        output=[SimpleNamespace(type='message')],output_text='{"ok":true}',usage=None)
    class Stream:
        def __enter__(self):return self
        def __exit__(self,*args):
            if observe:observe()
            if close_fails:raise OSError('closed after complete')
        def get_final_response(self):return value
    class Client:
        calls=0
        def __init__(self,**kwargs):self.responses=self
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def stream(self,**kwargs):Client.calls+=1;return Stream()
    return Client


def test_completed_sdk_response_durable_before_close_and_reused(monkeypatch,tmp_path):
    monkeypatch.setenv('SCIENTIST_API_KEY','owned-test-value')
    directory=tmp_path/'request'
    def observe():
        assert read_envelope(directory/'turn_00.completed.json')['payload']['validated_completed']
    client=fake_client(close_fails=True,observe=observe)
    transport=ResponsesTransport(allow_provider=True,client_factory=client)
    durable=DurableTransport(transport,directory)
    first=durable.call(MESSAGES,CONFIG,turn=0)
    assert client.calls==1
    (directory/'turn_00.json').unlink()  # crash after completion, before logical receipt
    assert DurableTransport(transport,directory).call(MESSAGES,CONFIG,turn=0)==first
    assert client.calls==1
    with pytest.raises(ValueError,match='changed'):
        durable.call(MESSAGES,ProviderConfig(CONFIG.model,'high',CONFIG.base_url),turn=0)


def test_orphan_or_mismatched_completed_record_never_dispatches(tmp_path):
    client=fake_client()
    transport=ResponsesTransport(allow_provider=True,client_factory=client)
    directory=tmp_path/'request';directory.mkdir()
    payload={'request_sha256':request_hash(MESSAGES,CONFIG),'answer':'{"ok":true}',
             'provenance':{'served_model':CONFIG.model,'response_id':'r','native_tool_calls':0},'validated_completed':True}
    write_envelope(directory/'turn_00.completed.json',payload,exclusive=True)
    with pytest.raises(ValueError,match='dispatch marker'):
        DurableTransport(transport,directory).call(MESSAGES,CONFIG,turn=0)
    write_envelope(directory/'turn_00.started.json',{'request_sha256':'wrong'},exclusive=True)
    with pytest.raises(ValueError,match='dispatch marker'):
        DurableTransport(transport,directory).call(MESSAGES,CONFIG,turn=0)
    assert client.calls==0


def test_recorded_resume_skips_backoff_but_new_nocw_failure_count_restarts():
    record={'success':False,'error_type':'ReadTimeout'}
    assert decide_attempt(PERSIST,record,attempt_index=99,resuming=True)['delay_seconds']==0
    assert decide_attempt(NOCW,record,attempt_index=99,consecutive_new_failures=1)['delay_seconds']==30
    assert decide_attempt(NOCW,record,attempt_index=99,consecutive_new_failures=3)['delay_seconds']==120
    assert decide_attempt(NOCW,record,attempt_index=99)['delay_seconds']==300


@pytest.mark.parametrize('event',[{'headers':{'Authorization':'forbidden'}},
    {'type':'response.in_progress','response':{'output':[{'type':'reasoning','summary':'forbidden'}]}},
    {'type':'response.failed','response':{'error':{'code':'server_error','message':'forbidden body'}}}])
def test_replay_schema_rejects_headers_and_reasoning_before_any_dispatch(event):
    with pytest.raises(ValueError):replay_sse_events(BASE,[event],requested_model=CONFIG.model)
