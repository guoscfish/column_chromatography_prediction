"""Scientific Sol/max A7/M2, fixed L333 origin and exactly one transition per fit command."""
from argparse import ArgumentParser
import fcntl
import json
import os

from threadpoolctl import threadpool_limits

from sol_state import ROOT, END, SEEDS, check, receipt_path, read, receive, sha, source, stage_request


def dispatch(mode, seed, index):
    if mode=="verify":
        n = sum(receipt_path(seed,t).exists() for t in range(1,END+1))
        _,_,fit = source(seed,n)
        return dict(status="VERIFIED",seed=seed,round=n,budget=fit["active_labels"],
                    checkpoint_sha256=fit["fit"]["checkpoint_sha256"],new_fits=n)
    stage, path, request = stage_request(seed,index)
    summary = dict(seed=seed,round=index,job_id=request["job_id"],request_sha256=sha(path))
    if mode=="stage":
        return dict(**summary,status="STAGED")
    decision,receipt,status = receive(stage,path,request)
    if status != "ACCEPTED" or mode=="accept":
        return dict(**summary,status=status)
    from train import fit_one
    result = fit_one(seed,index,stage,decision,receipt)
    if index+1 < END:
        _,next_path,_ = stage_request(seed,index+1)
        summary["next_request_sha256"] = sha(next_path)
    return dict(**summary,status="COMPLETE" if index+1==END else "SEALED",
                target=result["budget"],receipt_sha256=sha(receipt_path(seed,index+1)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("stage","accept","smoke","fit","verify"))
    parser.add_argument("seed")
    parser.add_argument("index",type=int,choices=range(END))
    args = parser.parse_args()
    os.umask(0o077)
    seeds = SEEDS if args.seed=="all" else [int(args.seed)]
    check(set(seeds)<=set(SEEDS),"unknown seed")
    if args.mode=="smoke":
        from smoke import main as run_smoke
        run_smoke(seeds)
        return
    if args.mode=="fit":
        check(len(seeds)==1,"fit handles one seed and one round only")
    for seed in seeds:
        with (ROOT/f".seed_{seed}.lock").open("a") as lock,threadpool_limits(2):
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = dispatch(args.mode,seed,args.index)
            print(json.dumps(result,sort_keys=True),flush=True)


if __name__=="__main__":
    main()
