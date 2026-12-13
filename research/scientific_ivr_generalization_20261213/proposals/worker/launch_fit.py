"""Fit both blind-scored proposals under the original parity and physical leases."""
import os, sys, json, fcntl, subprocess
from pathlib import Path
from threadpoolctl import threadpool_limits

SLOT = subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader','-i','1'],text=True).strip()
os.environ['CUDA_VISIBLE_DEVICES']=SLOT
import sol_state as ss
from sol_state import check, read, sha, once
import score
from train import fit_one

PAIR=score.PAIR
DRAW=os.environ['DRAW']


def receipt(seed, draw):
    return PAIR/'summaries'/f'{seed}-{draw}.json'


def fit(seed):
    check(ss.GPU==SLOT and seed in ss.SEEDS and DRAW in ('a','b') and ss.ROOT==PAIR/DRAW,'bad configuration')
    if seed!=157:
        pilot=PAIR/'scores/157.json'
        for k,v in read(pilot)['statuses'].items():
            if v=='ACCEPTED':check(read(receipt(157,k))['score_sha256']==sha(pilot),'pilot not complete')
    file=PAIR/'scores'/f'{seed}.json'
    r=read(file)
    check(r['seed']==seed and r['contract_sha256']==sha(PAIR/'PROTOCOL.md')
          and r['source_sha256']==sha(Path(score.__file__)) and r['history_sha256']==sha(Path(__file__).with_name('prior.json'))
          and r['selected']==score.choice({k:r['gains'][k] for k,v in r['arms'].items() if v['accepted']}),'unsealed score')
    m=r['arms'][DRAW]
    stage,path,request=ss.stage_request(seed,0)
    decision,rec,status=ss.receive(stage,path,request)
    check(status==r['statuses'][DRAW]=='ACCEPTED' and m['accepted']
          and m['validation_sha256']==sha(path.parent/'accepted_proposal.json')
          and m['primary_sha256']==sha(path) and m['batch_sha256']==ss.orig.stable_hash(decision.canonical_ids)
          and r['checkpoint']==stage.binding['checkpoint_sha256'],'changed proposal')
    if m['historical_hit']:
        raise RuntimeError('historical match requires binding original receipt, never refit')
    reused=DRAW=='b' and m['batch_sha256']==r['arms']['a'].get('batch_sha256')
    if reused:
        a=read(receipt(seed,'a'))
        check(a['score_sha256']==sha(file) and a['ordered_batch_sha256']==m['batch_sha256'],'duplicate mismatch')
        summary=dict(a,draw=DRAW,reuse_from='a',new_fits=0,fit_wall_seconds=0,training_seconds=0,
                     diagnostic_wall_seconds=0,selection_wall_seconds=0,accepted_after_repair=m['repair'],
                     primary_request_sha256=sha(path),accepted_sha256=m['validation_sha256'],
                     accepted_reply_sha256=rec['reply_file_sha256'],accepted_request_sha256=rec['request_sha256'])
    else:
        s=fit_one(seed,0,stage,decision,rec)
        _,_,found=ss.source(seed,1)
        check(read(ss.trajectory(seed)/'contract.json')['score_sha256']==sha(file)
              and s['fit_receipt_sha256']==sha(ss.trajectory(seed)/'round_01/fit_receipt.json')
              and found['labeled_ids_hash']==m['target_labeled_sha256']
              and s['ordered_batch_sha256']==m['batch_sha256'] and s['source_checkpoint_sha256']==r['checkpoint']
              and s['accepted_sha256']==m['validation_sha256'] and s['development']==found['validation'],'fit mismatch')
        summary=dict(s,draw=DRAW,receipt_sha256=sha(ss.receipt_path(seed,1)),score_sha256=sha(file))
    p=receipt(seed,DRAW)
    once(p,summary)
    return dict(seed=seed,status='REUSED' if reused else 'COMPLETE',result_sha256=sha(p))


if __name__=='__main__':
    seed=int(sys.argv[1])
    with (ss.ROOT/f'.seed_{seed}.lock').open('a') as lock,threadpool_limits(2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(json.dumps(fit(seed)),flush=True)
