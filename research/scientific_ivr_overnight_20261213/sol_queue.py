"""Resume matching immutable requests, serializing the API and GPU independently."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import time, os, subprocess, shlex, json, sys, fcntl
from pathlib import Path
from . import sol_gateway as g

ROOT='/1/column_chromatography_prediction/scientific_ivr_overnight_20261213/sol'
SSH=['ssh','-o','BatchMode=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=6',
     '-o','ConnectTimeout=12','-o','StrictHostKeyChecking=yes','-o','HostKeyAlgorithms=ssh-ed25519',
     '-o','IdentitiesOnly=yes','--',os.environ['EIAS_HOST']]
SOL=g.HERE/'sol'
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


def get_job(name):
    path=g.O/name
    for label in ('request.json','ready.json'):
        if not (path/label).exists():
            save_local(path/label,ssh(f'cat outbox/{name}/{label}'))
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
    ssh(f'cd outbox/{name} && python3 -c {shlex.quote(code)} {g.sha(reply)} {g.sha(path/"request.json")}',reply.read_bytes())


def fit(name,seed,t):
    log('fit/validate',name)
    # Never let a dropped SSH connection terminate a fit. The per-job lock is also checked by the worker.
    work=f'logs/{name}'
    command=f"""set -e
umask 077
mkdir -p logs
exec 8>{work}.lock
flock -w 900 8
if [ ! -s {work}.final ]; then
  job=$(mktemp logs/{name}.XXXXXX)
  if bash run.sh fit {seed} {t} > "$job" 2>&1; then
    tail -1 "$job" >{work}.final
  else tail -20 "$job" >&2; exit 2; fi
fi
cat {work}.final"""
    result=json.loads(ssh('nohup bash -c '+shlex.quote(command)+' </dev/null'))
    g.require(result['job_id']==f'sol-l333-{seed}-r{t}' and result['seed']==seed and result['round']==t,'wrong stage')
    if result['status'] in OK:
        filename=f'seed_{seed}_L{333+32*(t+1)}.json'
        save_local(RESULTS/filename,ssh('cat receipts/'+filename))
        row=g.read(RESULTS/filename)
        g.require(row['model']==g.api.MODEL and row['effort']=='max' and g.sha(RESULTS/filename)==result['receipt_sha256']
                  and row['test_truth_access_count']==0 and row['new_fits']==1,'bad fit receipt')
    log(name,result['status'])
    return result['status']


def step(seed,t,api_pool,gpu_pool):
    name=f'sol-l333-{seed}-r{t}'
    path=RESULTS/f'seed_{seed}_L{333+32*(t+1)}.json'
    if path.is_file():return True
    for job in [name,name+'-repair']:
        api_pool.submit(get_job,job).result()
        status=gpu_pool.submit(fit,job,seed,t).result()
        if status in OK:return True
        if status=='SCIENTIFIC_REJECTED':
            log('terminal rejection',name)
            return False
        g.require(status=='WAITING_FOR_REPAIR' and job==name,'unexpected EIAS status')
    return False


def gate():
    origin=g.read(g.HERE.parent/'scientific_ivr_complementarity_20261212/evidence/archives.json')
    a={k:[] for k in ('S','N','Sol')}
    for s in SEEDS:
        curves=origin[str(s)]
        for arm in a:
            y=[x[METRIC] for x in curves['S' if arm=='Sol' else arm][:4]]
            if arm=='Sol':
                y[1:]=[g.read(RESULTS/f'seed_{s}_L{b}.json')['development'][METRIC] for b in [365,397,429]]
            a[arm].append(sum((x+y)/6 for x,y in zip(y,y[1:])))
    means={arm:sum(v)/5 for arm,v in a.items()}
    passed=means['Sol']<=means['N'] and means['Sol']<=1.02*means['S']
    g.once(SOL/'continue_gate.json',dict(means=means,seeds=list(SEEDS),scores=a,passed=passed))
    log('gate',means,passed)
    return passed


def run(pilot):
    active=list(SEEDS)
    with ThreadPoolExecutor(1) as agent, ThreadPoolExecutor(1) as gpu,ThreadPoolExecutor(5) as workers:
        if not step(157,0,agent,gpu):active.remove(157)
        if pilot:return
        for t in range(10):
            if t==3 and (len(active)!=5 or not gate()):break
            jobs={workers.submit(step,s,t,agent,gpu):s for s in active}
            for f in as_completed(jobs):
                if not f.result():active.remove(jobs[f])
            log('round',t+1,'active',active)
    log('END')


if __name__=='__main__':
    with (g.PRIVATE/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run('--pilot' in sys.argv)
