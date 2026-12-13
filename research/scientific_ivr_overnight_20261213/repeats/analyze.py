"""Summarize archived and new fits strictly as paired technical repeats."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
SEEDS=(157,887,2357,6101,12203)
TARGETS=(365,461,557,653)
ERR="combined_normalized_rmse"
GROUPS={"original":[0],"additional":[1,2],"all":[0,1,2]}
KEY=["target","seed","member"]


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def load(root,partial=False):
    controls=read(root/"controls.json")
    check(controls["manifest"]==sha(root/"manifest.json") and controls["contract"]==sha(root/"CONTRACT.md"),
          "frozen inputs changed")
    rows=list(controls["rows"])
    check(len(rows)==59,"missing controls")
    runpath=root/"receipts/run.json"
    if runpath.exists():
        run=read(runpath)
        check(run["controls"]==sha(root/"controls.json")
              and run["code"]=={f:sha(root/f) for f in ("fit.py","repeat.py")}
              and run["gpu"]=="GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6" and run["max_new_fits"]==106,
              "run digest, quota or control drift")
        for path in sorted((root/"receipts/fits").glob("L*/seed_*/*/member_*/result.json")):
            intent=path.parent/"intent.json"
            result=read(path)
            check(result["intent"]==sha(intent) and read(intent)["run_sha"]==sha(runpath),"intent mismatch")
            for key in ("seed","target","member","arm","fit0_sha256","L","U"):
                check(read(intent)[key]==result[key],f"{key} mismatch")
            rows.append(result)
    if not partial:
        check(len(rows)==165 and len(list((root/"receipts/fits").glob("L*/seed_*/*/member_*/intent.json")))==106,
              "missing or unexpected attempts")
        final=read(root/"receipts/complete.json")
        check(final["run_sha"]==sha(runpath) and final["new_fits"]==106 and len(final["groups"])==20,
              "run incomplete")
        for path,digest in final["groups"].items():
            seal=root/"receipts"/path
            check(sha(seal)==digest and read(seal)["run_sha"]==sha(runpath)
                  and all(row in rows for row in read(seal)["rows"]),"group seal mismatch")
        audit=pd.read_csv(root/"receipts/fit_audit.csv")
        check(len(audit)==106 and audit.result_sha256.nunique()==106, "GPFS verification incomplete")
        for f in audit.itertuples():
            receipt=root/f"receipts/fits/L{f.target}/seed_{f.seed}/{f.arm}/member_{f.member}/result.json"
            check(sha(receipt)==f.result_sha256, "Model fingerprint differs from GPFS")
    return pd.DataFrame(rows)


def validate(frame,partial=False):
    check(not frame.duplicated(KEY+["arm"]).any(),"duplicate model")
    check(frame[["test_truth_access_count","unlabeled_truth_count","api_calls","gradient_banks"]].eq(0).all().all(),
          "invalid data access")
    check(np.isfinite(frame[[ERR,"V1_rmse","V2_rmse","V1_r2","V2_r2"]]).all().all(),"invalid scores")
    check((frame.initialization==frame.seed+2000003+1000033*frame.member).all() and
          (frame.training_seed==frame.seed+3000017+1000033*frame.member).all(),"RNG mismatch")
    check(frame.groupby(["seed","member"]).initialization_hash.nunique().eq(1).all(),"initialization mismatch")
    for (seed,target,arm), block in frame.groupby(["seed","target","arm"]):
        check(seed in SEEDS and target in TARGETS
              and arm in (("S","N","D") if target!=653 else ("S3N","S6N")),"foreign group")
        check(all(block[key].nunique()==1 for key in ("fit0_sha256","context","L","U","batch","selection_sha256")),
              "cross-trajectory substitution")
        if not partial:
            check(set(block.member)=={0,1,2} and block.initialization_hash.nunique()==3,"missing repeat")
    if not partial:
        check(frame.kind.value_counts().to_dict()==dict(new=106,member0=55,task_e=4),
              "Incorrect repeat provenance")
    for _,block in frame[frame.target!=653].groupby(["seed","target"]):
        check(all(block[k].nunique()==1 for k in ("origin_ckpt","previous_L","previous_U")),"foreign origin")


def paired(frame):
    rows=[]
    for (target,seed,m),g in frame.groupby(KEY):
        arms=("S","N","D") if target!=653 else ("S3N","S6N")
        if set(g.arm)!=set(arms):
            continue
        y=g.set_index("arm")[ERR].to_dict()
        pairs=[("S","N"),("D","S"),("D","N")] if target!=653 else [("S3N","S6N")]
        for a,b in pairs:
            rows.append(dict(target=target,seed=seed,member=m,contrast=f"{a}-{b}",left=y[a],right=y[b],
                             delta=y[a]-y[b],best_arm=min(y,key=y.get),
                             D_beats_both=(y["D"]<min(y["N"],y["S"])) if target!=653 else None))
    return pd.DataFrame(rows)


def average(pairs):
    rows=[]
    for (target,seed,contrast),g in pairs.groupby(["target","seed","contrast"]):
        reference=g[g.member==0].delta.iloc[0]
        for group,members in GROUPS.items():
            mix=g[g.member.isin(members)]
            if len(mix)!=len(members):
                continue
            d=mix.delta
            rows.append(dict(target=target,seed=seed,contrast=contrast,members=group,n_members=len(mix),
                             left_mean=mix.left.mean(),right_mean=mix.right.mean(),delta=d.mean(),
                             median=d.median(),sd=d.std() if len(mix)>1 else None,
                             minimum=d.min(),maximum=d.max(),span=d.max()-d.min(),improved=(d<0).sum(),
                             flips_vs_member0=((d*reference)<0).sum(),has_both_signs=(d.min()<0<d.max()),
                             D_beats_both=sum(bool(v) for v in mix.D_beats_both) if target!=653 else None))
    return pd.DataFrame(rows)


def summarize(means):
    rows=[]
    for (target,contrast,members),g in means.groupby(["target","contrast","members"]):
        if set(g.seed)!=set(SEEDS):
            continue
        for drop in (0,*SEEDS):
            x=g[g.seed!=drop]
            d=x.delta
            rows.append(dict(target=target,contrast=contrast,members=members,omitted=drop or "none",
                             n_seed=len(x),left_mean=x.left_mean.mean(),right_mean=x.right_mean.mean(),
                             mean=d.mean(),median=d.median(),improved=(d<0).sum(),
                             worst_signed=d.max(),worst_degradation=max(0,d.max()),
                             n_seed_with_flip=(x.flips_vs_member0>0).sum(),
                             n_seed_all_improve=(x.improved==x.n_members).sum()))
    return pd.DataFrame(rows)


def winners(frame):
    rows=[]
    for (target,seed),block in frame[frame.target!=653].groupby(["target","seed"]):
        pivot=block.pivot(index="member",columns="arm",values=ERR)
        for group,members in GROUPS.items():
            scores=pivot.reindex(index=members,columns=list("SND"))
            if scores.isna().any().any():
                continue
            wins=scores.idxmin(axis=1)
            avg=scores.mean()
            rows.append(dict(target=target,seed=seed,members=group,mean_S=avg.S,mean_N=avg.N,mean_D=avg.D,
                mean_winner=avg.idxmin(),D_beats_both_in_mean=(avg.D<min(avg.S,avg.N)),
                D_count=int((wins=="D").sum()),S_count=int((wins=="S").sum()),N_count=int((wins=="N").sum()),
                unanimous=wins.nunique()==1))
    return pd.DataFrame(rows)


def resource_ledger(root,frame):
    """Reconcile unique starts against GPFS timing records. Charge no historical time."""
    audit=pd.read_csv(root/"receipts/fit_audit.csv")
    result=frame[frame.kind=="new"].merge(audit,on=KEY+["arm"],validate="one_to_one",suffixes=("","_gpfs"))
    check(len(result)==len(audit)==106 and all(
        np.allclose(result[k],result[k+"_gpfs"],rtol=0,atol=1e-10)
        for k in ("training_seconds","best_epoch","epochs")),"inconsistent GPU timings")
    log=(root/"logs/repeat_0250.log").read_text().splitlines()
    check(log.count("Exit 0")==1,"worker has not exited successfully")
    start,end=map(datetime.fromisoformat,(log[0],log[-1]))
    scores=result.set_index(KEY+["arm"])[ERR].to_dict()
    starts,cache=set(),set()
    for line in log:
        if not line.startswith("SEALED "):
            continue
        _,s,t,a,m,y,status,_=line.split()
        key=int(t),int(s),int(m),a
        check(abs(scores[key]-float(y))<1e-7,"logged score mismatch")
        if status=="unstarted":
            check(key not in starts,"duplicate training start")
            starts.add(key)
        else:
            check(status=="complete" and key in starts and key not in cache,"unexpected cache hit")
            cache.add(key)
    check(starts==set(scores) and cache=={(365,157,m,a) for m in (1,2) for a in ("S","D")},
          "expected 106 starts and 4 pilot rechecks")
    out=[]
    for name,group in [*result.groupby("target"),("total",result)]:
        total=name=="total"
        train=group.training_seconds.sum()
        out.append(dict(target=name,physical_device=0,new_fits=len(group),
            cache_rechecks=sum(k[0]==name or total for k in cache),
            training_seconds=train,training_gpu_hours=train/3600,
            train_validation_checkpoint_seconds=group.train_validation_checkpoint_seconds.sum(),
            epochs=group.epochs.sum(),peak_allocated_cuda_bytes=group.peak_allocated_cuda_bytes.max(),
            peak_reserved_cuda_bytes=group.peak_reserved_cuda_bytes.max(),
            workflow_start=start.isoformat() if total else None,
            workflow_end=end.isoformat() if total else None,
            workflow_wall_seconds=(end-start).total_seconds() if total else None,
            gradient_banks=group.gradient_banks.sum(),api_calls=group.api_calls.sum()))
    return pd.DataFrame(out)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    frame=load(HERE,args.partial)
    validate(frame,args.partial)
    out=HERE/("partial" if args.partial else "tables")
    out.mkdir(exist_ok=True)
    if not args.partial:
        ledger=resource_ledger(HERE,frame)
        ledger.to_csv(out/"resources.csv",index=False)
        print(ledger.to_string(index=False))
    frame.sort_values(KEY+["arm"]).to_csv(out/"fits.csv",index=False)
    diffs=paired(frame)
    means=average(diffs)
    summary=summarize(means)
    diffs.to_csv(out/"paired.csv",index=False)
    means.to_csv(out/"per_seed.csv",index=False)
    summary.to_csv(out/"summary_and_loo.csv",index=False)
    winners(frame).to_csv(out/"winners.csv",index=False)
    costs=frame.groupby(["target","kind"]).agg(count=("seed","size"),new_training_seconds=("training_seconds","sum"),
            gradient_banks=("gradient_banks","sum"),api_calls=("api_calls","sum"))
    costs.to_csv(out/"cost.csv")
    print(costs.to_string())
    print("Primary 6101 L365")
    print(diffs[(diffs.seed==6101)&(diffs.target==365)].to_string(index=False))
    print(summary[summary.omitted=="none"].to_string(index=False))


if __name__=="__main__":
    main()
