"""Resume matching immutable requests, serializing the API and GPU independently."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import time, os, subprocess, shlex, json, sys, fcntl
from pathlib import Path
from . import gateway as g

ROOT='/1/column_chromatography_prediction/scientific_ivr_generalization_20261213/proposals'
SSH=['ssh','-o','BatchMode=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=6',
     '-o','ConnectTimeout=12','-o','StrictHostKeyChecking=yes','-o','HostKeyAlgorithms=ssh-ed25519',
     '-o','IdentitiesOnly=yes','--',os.environ['EIAS_HOST']]
SOL=g.HERE
RESULTS=SOL/'receipts'
RESULTS.mkdir(exist_ok=True)
SEEDS=(157,887,2357,6101,12203)
METRIC='combined_normalized_rmse'
OK=('SEALED','COMPLETE')
def log(*items):print(time.strftime('%Y-%m-%dT%H:%M:%S%z'),*items,flush=True)


def ssh(cmd,data=None):
    for wait in (0,5,15,35):
        time.sleep(wait)
        proc=subprocess.run(SSH+[f'cd {ROOT} && '+cmd],input=data,stdout=subprocess.PIPE)
        if proc.returncode==0:return proc.stdout
        if proc.returncode!=255 or wait==35: raise RuntimeError(f'EIAS exit {proc.returncode}')


def save_local(file,data):
    file.parent.mkdir(exist_ok=True,parents=True,mode=0o700)
    if not file.exists():
        tmp=file.with_suffix('.part');tmp.write_bytes(data);os.link(tmp,file);tmp.unlink()
    g.require(file.read_bytes()==data,'sealed bytes changed')


def get_job(name,draw):
    path=g.O/name
    for label in ('request.json','ready.json'):
        if not (path/label).exists():
            save_local(path/label,ssh(f'cat {draw}/outbox/{name}/{label}'))
    g.check(name)
    log('checking',name)
    report=g.dispatch(name)
    log('dispatched',report)
    reply=path/'provider_reply.json'
    code="""import os,sys,hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
f=Path('provider_reply.json')
payload=sys.stdin.buffer.read()
assert hashlib.sha256(payload).hexdigest()==sys.argv[1]
assert hashlib.sha256(Path('request.json').read_bytes()).hexdigest()==sys.argv[2]
with NamedTemporaryFile(dir='.') as tmp:
    tmp.write(payload)
    tmp.flush()
    try:os.link(tmp.name,f)
    except FileExistsError:assert f.read_bytes()==payload
"""
    ssh(f'cd {draw}/outbox/{name} && python3 -c {shlex.quote(code)} {g.sha(reply)} {g.sha(path/"request.json")}',reply.read_bytes())


def run_worker(seed,draw,mode,suffix):
    work=f'logs/{seed}-{draw}-{mode}-{suffix}'
    cmd=f"""set -eu
umask 077
exec 8>{work}.lock
flock -w 900 8
if [ ! -s {work}.done ]; then
  f=$(mktemp logs/worker.XXXXXX)
  if bash worker/run.sh {draw} {mode} {seed} > "$f" 2>&1; then
    tail -1 "$f" > {work}.tmp
    mv {work}.tmp {work}.done
  else echo "failed $f" >&2; exit 3; fi
fi
cat {work}.done"""
    r=json.loads(ssh('nohup bash -c '+shlex.quote(cmd)+' </dev/null'))
    g.require(r['seed']==seed,'seed')
    log(seed,draw,mode,r['status'])
    return r


def prepare(seed):
    statuses={}
    for draw in 'ab':
        name=f'sol-pair-{seed}-r0-{draw}'
        for suffix in ('','-repair'):
            get_job(name+suffix,draw)
            r=run_worker(seed,draw,'accept','patch' if suffix else 'first')
            g.require(r['job_id']==name and not r['round'],'round')
            if r['status'] in ('ACCEPTED','SCIENTIFIC_REJECTED'):
                statuses[draw]=r['status']
                break
            g.require(r['status']=='WAITING_FOR_REPAIR' and not suffix,'further repairs are not permitted')
    g.require(len(statuses)==2,'missing status')
    score=run_worker(seed,'a','score','pair')
    g.require(score['statuses']==statuses,'inconsistent assessment')
    save_local(SOL/'scores'/f'{seed}.json',ssh(f'cat scores/{seed}.json'))
    return score


def train_pair(score):
    seed=score['seed']
    g.require(g.sha(SOL/'scores'/f'{seed}.json')==score['score_sha256'],'score drift')
    for draw in 'ab':
        if score['statuses'][draw]!='ACCEPTED':continue
        result=run_worker(seed,draw,'fit','sealed')
        g.require(result['status'] in ('REUSED','COMPLETE'),'incomplete fit')
        data=ssh(f'cat summaries/{seed}-{draw}.json')
        f=RESULTS/f'{seed}-{draw}.json'
        save_local(f,data)
        g.require(g.sha(f)==result['result_sha256'] and g.read(f)['score_sha256']==score['score_sha256'],'fit drift')
    log('sealed',seed)


def run():
    with (g.PRIVATE/'queue.lock').open('a') as lock,ThreadPoolExecutor(1) as gpu:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pilot=prepare(157)
        train_pair(pilot)
        jobs=[]
        for seed in SEEDS[1:]:
            for j in jobs:
                if j.done():j.result()
            jobs.append(gpu.submit(train_pair,prepare(seed)))
        for j in jobs:j.result()
        log('END')


if __name__=='__main__':run()
