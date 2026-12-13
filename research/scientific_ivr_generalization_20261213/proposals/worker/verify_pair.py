"""CPU-only end-to-end verification of one complete proposal pair on EIAS."""
import sys,os,json
from pathlib import Path
from threadpoolctl import threadpool_limits
import sol_state as ss
from sol_state import check, read, sha
import score

PAIR=score.PAIR
draw=os.environ['DRAW']


def audit(s):
    file=PAIR/'scores'/f'{s}.json'
    rec=read(file)
    # Do not create missing scores or validation files during verification.
    m=rec['arms'][draw]
    out=PAIR/'summaries'/f'{s}-{draw}.json'
    check(out.is_file()==m['accepted'],'incomplete result')
    stage,path,request=ss.stage_request(s,0)
    decision,evidence,status=ss.receive(stage,path,request)
    check(rec['statuses'][draw]==status,'re-scored status differs')
    root=path.parent
    f=root/('accepted_proposal.json' if m['accepted'] else 'scientific_rejection.json')
    check(m['validation_sha256']==sha(f) and rec['checkpoint']==stage.binding['checkpoint_sha256']
          and m['primary_sha256']==sha(path),'changed validation')
    summary=dict(seed=s,draw=draw,status=status,score_sha256=sha(file),validator_sha256=sha(f))
    if m['accepted']:
        x=read(out)
        check(x['score_sha256']==sha(file) and x['accepted_sha256']==sha(f) and
              x['ordered_batch_sha256']==ss.orig.stable_hash(decision.canonical_ids)==m['batch_sha256']
              and x['source_checkpoint_sha256']==rec['checkpoint'],'changed selection')
        if x['new_fits']:
            p,state,fit=ss.source(s,1)
            check(x['receipt_sha256']==sha(ss.receipt_path(s,1)) and
                  all(x[k]==v for k,v in read(ss.receipt_path(s,1)).items()) and
                  read(ss.trajectory(s)/'contract.json')['score_sha256']==sha(file)
                  and fit['labeled_ids_hash']==m['target_labeled_sha256']
                  and fit['fit']['checkpoint_sha256']==x['checkpoint_sha256']
                  and fit['validation']==x['development'],'altered result')
        else:
            a=read(PAIR/'summaries'/f'{s}-a.json')
            check(draw=='b' and x['reuse_from']=='a' and all(a[k]==x[k] for k in
                  ('ordered_batch_sha256','labeled_ids_hash','development','checkpoint_sha256','fit_receipt_sha256')),'bad reuse')
        summary['summary_sha256']=sha(out)
    if draw=='a':score.score(s)
    print(json.dumps(summary,sort_keys=True),flush=True)


if __name__=='__main__':
    with threadpool_limits(2):
        for seed in ss.SEEDS if sys.argv[1]=='all' else [int(sys.argv[1])]:audit(seed)
