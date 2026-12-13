"""Seal a blind decision across two complete Scientific proposals before any fit."""
import json,sys,os
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from sol_state import (GPFS,SEEDS,check,orig,prior,read,sha,once,hist,check_reply)
from stage_first import HASHES
PAIR=Path(os.environ["PAIR"])
HERE=Path(__file__).resolve().parent
OLD=Path(os.environ["BASE"])


def arm(seed,k):
    return PAIR/k/'outbox'/f'sol-pair-{seed}-r0-{k}'


def choice(gains):
    if len(gains)<2:return None
    return 'a' if gains['a']>=gains['b'] else 'b'


def assess(seed,k,p,fit,ids):
    path=arm(seed,k)
    request=read(path/'request.json')
    check(request==dict(read(p.request),job_id=path.name) and sha(p.request)==HASHES[seed]
          and request['binding']['checkpoint_sha256']==fit['fit']['checkpoint_sha256'],'different request or checkpoint')
    ok=path/'accepted_proposal.json'
    reject=path/'scientific_rejection.json'
    check(ok.is_file()!=reject.is_file(),'ambiguous validation')
    f=ok if ok.exists() else reject
    rec=read(f)
    check(1<=len(rec['attempts'])<=2,'attempt count')
    for index,a in enumerate(rec['attempts']):
        check_reply(path if index==0 else path.with_name(path.name+'-repair'),a)
    meta=dict(validation_sha256=sha(f),primary_sha256=sha(path/'request.json'),
              accepted=ok.exists(),repair=len(rec['attempts'])==2,
              replies=[x['reply_file_sha256'] for x in rec['attempts']])
    if not ok.exists():
        check(rec['errors'] and meta['repair'],'must be a terminal rejection')
        meta['error_codes']=[x['code'] for x in rec['errors']]
        return meta,None
    check(rec['route']=='scientific-sol-pair-20261213-'+k and rec['valid'] and not rec['errors']
          and rec['binding_sha256']==orig.digest(request['binding']) and rec['reply_file_sha256']==meta['replies'][-1],
          'invalid accepted plan')
    batch=hist.v3.b32_positions(rec['canonical_ids'],ids).tolist()
    check(len(set(batch))==len(batch)==32,'not B32')
    meta['batch_sha256']=orig.stable_hash(rec['canonical_ids'])
    meta['set_sha256']=orig.stable_hash(sorted(rec['canonical_ids']))
    return meta,batch


def score(seed,smoke=False):
    check(seed in SEEDS,'seed')
    p=prior.paths(GPFS,seed,333)
    state,fit,s,n=prior.qualify(p)
    ids=state.context.ids(state.pool)
    bank,binding,expected=prior.bank_from_archive(p,state,fit,n)
    s0=hist.v3.b32_positions(s["outgoing_ids"],ids).tolist()
    n0=hist.v3.b32_positions(n["outgoing_ids"],ids).tolist()
    oldroot=OLD/f'rounds/S-{seed}/round_00'
    previous=read(oldroot/'selection_receipt.json')
    check(previous['acquisition_contract']['source_checkpoint_sha256']==fit['fit']['checkpoint_sha256'],'historical Sol origin')
    old=hist.v3.b32_positions(previous['outgoing_ids'],ids).tolist()
    checks=dict(S=s0,N=n0,prior_sol=old)
    methods={};batches={};statuses={}
    part=orig.admission.formal_partition(seed)
    mol=part.canonical_smiles.astype(str).to_numpy()
    m=mol[state.pool]
    known=set(mol[state.labeled])
    history=read(HERE/'prior.json')
    if not smoke:
        for k in 'ab':
            meta,batch=assess(seed,k,p,fit,ids)
            statuses[k]='ACCEPTED' if meta['accepted'] else 'SCIENTIFIC_REJECTED'
            methods[k]=meta
            if batch is None:continue
            target=orig.stable_hash(state.context.ids(state.labeled)+[ids[i] for i in batch])
            meta['target_labeled_sha256']=target
            meta['historical_hit']=[seed,target] in history
            if meta['historical_hit']:
                check(batch in checks.values(),'unrecognized historical match, review before launching')
            batches[k]=batch
    all_batches={**checks,**batches}
    support=sorted({i for v in all_batches.values() for i in v})
    evaluate=prior.BatchEvaluator(bank,333,support)
    gains={k:float(evaluate(v)) for k,v in all_batches.items()}
    errors={}
    for k,v in all_batches.items():
        a=hist.v4.select_gradient_ivr(bank,state.labeled,state.pool,selected_candidate_positions=v)['audit']
        errors[k]=abs(a['initial_risk']-a['final_risk']-gains[k])
        check(errors[k]<1e-9,'IVR replay drift')
    check(np.isclose(expected,gains['N'],rtol=1e-10,atol=1e-10),'cached bank')
    if smoke:
        print(json.dumps(dict(status='PASS',seed=seed,gains=gains,max_error=max(errors.values()))))
        return
    for k,v in batches.items():
        methods[k].update(molecules=len(set(m[v])),new_molecules=len(set(m[v])-known),
               overlaps={j:len(set(v)&set(u)) for j,u in all_batches.items() if j!=k},
               molecule_overlap={j:len(set(m[v])&set(m[u])) for j,u in all_batches.items() if j!=k})
    valid={k:gains[k] for k in batches}
    selected=choice(valid)
    out=dict(seed=seed,arms=methods,statuses=statuses,selected=selected,gains=gains,
             score_replay_error=errors,checkpoint=fit['fit']['checkpoint_sha256'],
             labeled=fit['labeled_ids_hash'],pool=fit['pool_ids_hash'],bank_sha256=binding,
             source_sha256=sha(HERE/'score.py'),contract_sha256=sha(PAIR/'PROTOCOL.md'),
             history_sha256=sha(HERE/'prior.json'),test_truth_access_count=0,new_gradient_banks=0)
    path=PAIR/'scores'/f'{seed}.json'
    once(path,out)
    print(json.dumps(dict(seed=seed,status='SCORED',statuses=statuses,score_sha256=sha(path))))


if __name__=='__main__':
    with threadpool_limits(2):score(int(sys.argv[1]),'--smoke' in sys.argv)
