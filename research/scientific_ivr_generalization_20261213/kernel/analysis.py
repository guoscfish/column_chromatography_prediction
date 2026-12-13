"""Offline downstream statistics over verified sealed predictions and training receipts."""
import json
from pathlib import Path
from hashlib import sha256
from datetime import datetime
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SEEDS=[157,887,2357,6101,12203]
BUDGETS=[333,429,525]
ARMS=["I","E","C"]
ERR="combined_normalized_rmse"
PAIRS=[("E","N"),("E","S"),("I","N"),("I","S"),("C","N"),("C","S"),
       ("E","I"),("C","I"),("E","C"),("S","N")]
FIELDS=[ERR,"seen_nrmse","unseen_nrmse","V1_rmse","V2_rmse","V1_r2","V2_r2"]


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(file):
    return json.loads(Path(file).read_bytes())


def sha(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def stats(rows):
    """Require paired outer seeds, report signs in the original metric's direction."""
    reports=[]
    for (budget,field,contrast),g in rows.groupby(["budget","metric","contrast"]):
        check(sorted(g.seed.tolist())==SEEDS, "missing or duplicate outer seeds")
        for omit in (0,*SEEDS):
            x=g[g.seed!=omit]
            d=x.delta
            losses=-d if field.endswith("_r2") else d
            reports.append(dict(budget=budget,metric=field,contrast=contrast,omitted=omit or "none",n=len(x),
                left_mean=x.left.mean(),right_mean=x.right.mean(),mean=d.mean(),median=d.median(),
                improved=int((losses<0).sum()),ties=int((losses==0).sum()),
                worst_degradation=max(0,losses.max()),worst_seed=int(x.loc[losses.idxmax(),"seed"])))
    return pd.DataFrame(reports)


def pair(frame,pairs=PAIRS,fields=FIELDS):
    rows=[]
    for (seed,budget),g in frame.groupby(["seed","budget"]):
        check(not g.arm.duplicated().any(), "duplicate arm")
        arms=g.set_index("arm")
        for a,b in pairs:
            for field in fields:
                x,y=arms.loc[a,field],arms.loc[b,field]
                check(np.isfinite([x,y]).all(),"non-finite endpoint")
                rows.append(dict(seed=seed,budget=budget,metric=field,contrast=f"{a}-{b}",
                                 left=x,right=y,delta=x-y))
    return pd.DataFrame(rows)


def load():
    contract=read(HERE/"training/contract.json")
    final=read(HERE/"training/complete.json")
    check(sha(HERE/"training/contract.json")==final["run"] and len(final["groups"])==15
          and contract["admission"]==sha(HERE/"admission.json")
          and contract["worker"]==sha(HERE/"worker.py") and contract["frozen"]==sha(HERE/"frozen.json"),
          "contract drift")
    frozen=read(HERE/"frozen.json")
    check(all(sha(HERE/name)==value for name,value in frozen["program"].items()) and
          frozen["prior"]["matches"]==frozen["prior"]["errors"]==[], "code or dedup drift")
    verified=read(HERE/"verified.json")
    check(verified["run"]==final["run"] and verified["source"]==sha(HERE/"verify.py"),"CPU verification drift")
    fits=pd.DataFrame(verified["verified"])
    decisions=pd.DataFrame(frozen["rows"])
    historical=pd.read_csv(HERE.parents[1]/"scientific_ivr_complementarity_20261212/revision_results/single_step.csv")
    check(len(fits)==90 and len(decisions)==45 and len(historical)==15,"wrong row count")
    money=[]
    for (seed,budget),g in fits.groupby(["seed","budget"]):
        check(seed in SEEDS and budget in BUDGETS and set(g.arm)==set(["S","N","start",*ARMS])
              and g.initialization.nunique()==1 and g.seen_rows.nunique()==g.unseen_rows.nunique()==1
              and (g.seen_rows+g.unseen_rows).eq(416).all() and np.allclose(
                  np.sqrt((g.seen_sse+g.unseen_sse)/416),g[ERR],rtol=0,atol=3e-7), "state mismatch")
        h=historical[(historical.seed==seed)&(historical.budget==budget)].iloc[0]
        a=g.set_index("arm")
        check(h.S_origin_checkpoint_sha256==a.loc["start","checkpoint"]
              and abs(h.start_nrmse-a.loc["start",ERR])<2e-7
              and all(h[arm+"_fit_receipt_sha256"]==a.loc[arm,"fit_receipt_sha"] and
                      abs(h[arm+"_nrmse"]-a.loc[arm,ERR])<2e-7 for arm in ("S","N")),"wrong historical state")
        check(a.loc["C","new_to_L"]==a.loc["I","new_to_L"],"slots differ")
        for arm in ARMS:
            root=HERE/"training"/f"L{budget}"/f"seed_{seed}"/arm
            rec=read(root/"result.json")
            decision=decisions[(decisions.seed==seed)&(decisions.budget==budget)&(decisions.arm==arm)].iloc[0]
            case=a.loc[arm]
            check(rec["run"]==final["run"] and all(rec.get(k)==v for k,v in read(root/"intent.json").items())
                  and sha(root/"intent.json")==case.intent==rec["intent"]
                  and sha(root/"result.json")==final["groups"][f"{seed}_{budget}"][arm]==case.result
                  and rec["fit_receipt"]==case.fit_receipt_sha and rec["decision"]==decision.decision_sha==case.decision
                  and rec["checkpoint"]==case.checkpoint and rec["initialization"]==case.initialization
                  and rec["training_seed"]==seed+3000017 and rec["gpu"]==contract["gpu"]
                  and decision.source_checkpoint==a.loc["start","checkpoint"]
                  and decision.L==a.loc["start","L"] and decision.U==a.loc["start","U"]
                  and decision.ordered_next_L==case.L and decision.ordered_next_U==case.U
                  and decision.unseen_molecules==case.new_to_L
                  and rec["gradient_banks"]==rec["api_calls"]==rec["test_truth_access_count"]==0,
                  "model, lineage, RNG or receipt differs")
            money.append({k:v for k,v in rec.items() if k not in ("metrics",)})
    return fits,decisions,pd.DataFrame(money)


def account(cost,logs):
    timing=[]
    for file in logs:
        lines=file.read_text().splitlines()
        times=[datetime.fromisoformat(line) for line in lines if line[:4].isdigit() and "T" in line and len(line)==25]
        lease=sum(float(x.split()[1]) for x in lines if x.startswith("LEASE_SECONDS "))
        timing.append(dict(log=file.name,start=times[0].isoformat(),finish=times[-1].isoformat(),
             seconds=(times[-1]-times[0]).total_seconds(),lease_seconds=lease,
             leases_hours=lease/3600,attempts=sum(" unstarted " in line and line.startswith("SEALED ") for line in lines)))
    check(sum(row["attempts"] for row in timing)==len(cost),"wrong number of training starts")
    return pd.DataFrame(timing)


def main():
    out=HERE/"tables"
    out.mkdir(exist_ok=True)
    fits,decisions,cost=load()
    paired=pair(fits)
    summary=stats(paired)
    winner=[]
    for (seed,budget),g in fits.groupby(["seed","budget"]):
        v=g.set_index("arm")[ERR]
        for a in ARMS:
            winner.append(dict(seed=seed,budget=budget,arm=a,nrmse=v[a],change=v[a]-v.start,
                               beats_both=v[a]<min(v.S,v.N)))
    ledger=account(cost,sorted((HERE/"logs").glob("training*.log")))
    for name,table in (("fits",fits),("decisions",decisions),("paired",paired),("summary_and_loo",summary),
                       ("cost",cost),("run_time",ledger),("wins",pd.DataFrame(winner))):
        table.to_csv(out/(name+".csv"),index=False)
    print(ledger.to_string(index=False))
    print("Training seconds",cost.training_seconds.sum())
    print("GPU hours",cost.training_seconds.sum()/3600)
    print("N/S double wins")
    print(pd.DataFrame(winner).groupby(["budget","arm"]).beats_both.sum())
    print(summary[(summary.omitted=="none")&(summary.metric==ERR)].to_string(index=False))


if __name__=="__main__":
    main()
