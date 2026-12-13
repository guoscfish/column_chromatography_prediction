"""Technical audit, all paired comparisons and the predeclared conditional gate."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
K=HERE.parent/"kernel"
sys.path.insert(0,str(K))
from analysis import (check,read,sha,pair,stats,account,SEEDS,ERR,FIELDS)

ARMS=["S","N","I","C"]
BUDGETS=[333,365,397,429]
PAIRS=[("C","N"),("C","S"),("I","N"),("I","S"),("C","I"),("S","N")]


def load():
    out=HERE/"training"
    meta=read(HERE/"verified.json")
    check(sha(HERE/"evaluate.py")==meta["source"] and sha(HERE/"historical.json")==meta["historical"],
          "evaluation changed")
    h=read(HERE/"historical.json")
    prior=HERE.parents[1]/"scientific_ivr_complementarity_20261212/tables/curves.csv"
    check(sha(prior)==h["source"],"prior S/N curves changed")
    reference=pd.read_csv(prior)
    source=pd.read_csv(K/"tables/fits.csv")
    final=read(out/"complete.json")
    contract=read(out/"contract.json")
    check(sha(out/"contract.json")==final["run"]==meta["run"]
          and len(final["groups"])==5 and sha(HERE/"admission.json")==contract["admission"]
          and sha(K/"training/complete.json")==contract["source"]
          and sha(K/"verified.json")==contract["source_audit"] and contract["maximum_new_fits"]==20
          and sha(HERE/"prior.json")==contract["prior"]
          and all(sha((HERE if (HERE/f).is_file() else K)/f)==digest for f,digest in contract["program"].items()),
          "contract or parent drift")
    data=pd.DataFrame(meta["verified"])
    check(len(data)==80 and set(data.seed)==set(SEEDS) and set(data.arm)==set(ARMS)
          and data.budget.eq(data.active_labels).all() and data.groupby("seed").initialization.nunique().eq(1).all()
          and (data.seen_rows+data.unseen_rows).eq(416).all(),"invalid cohorts or endpoints")
    cost=[]
    for (s,a),g in data.groupby(["seed","arm"]):
        check(sorted(g.budget.tolist())==BUDGETS,"incomplete curve")
        g=g.sort_values("budget")
        for row in g.itertuples():
            b=row.budget
            if a in ("N","S"):
                ref=reference[(reference.seed==s)&(reference.strategy==a)&(reference.budget==b)].iloc[0]
                check(row.fit_receipt_sha==ref.fit_receipt_sha256 and abs(row.combined_normalized_rmse-ref[ERR])<2e-7,
                      "historical curve drift")
            elif b<=365:
                arm="start" if b==333 else a
                ref=source[(source.seed==s)&(source.arm==arm)&(source.budget==333)].iloc[0]
                check(ref.fit_receipt_sha==row.fit_receipt_sha and abs(row.combined_normalized_rmse-ref[ERR])<2e-7,
                      "kernel first round not reused")
            else:
                d=out/f"L{b-32}"/f"seed_{s}"/a
                rec=read(d/"result.json")
                check(row.result==sha(d/"result.json")==final["groups"][str(s)][f"{a}_{b-32}"]
                      and row.prior==g[g.budget==b-32].iloc[0].fit_receipt_sha
                      and rec["intent"]==sha(d/"intent.json")==row.intent
                      and rec["fit_receipt"]==row.fit_receipt_sha and rec["decision"]==row.decision
                      and rec["run"]==final["run"] and rec["gpu"]==contract["gpu"]
                      and rec["training_seed"]==s+3000017 and rec["checkpoint"]==row.checkpoint
                      and rec["api_calls"]==rec["gradient_banks"]==rec["test_truth_access_count"]==0
                      and rec["training_seconds"]==row.training_seconds
                      and all(rec.get(k)==v for k,v in read(d/"intent.json").items()),"broken step binding")
                cost.append({k:v for k,v in rec.items() if k!="metrics"})
    check(len(cost)==20,"wrong fit count")
    return data,pd.DataFrame(cost)


def aulc(df):
    rows=[]
    for (seed,arm),g in df.groupby(["seed","arm"]):
        x=g.sort_values("budget")
        check(x.budget.tolist()==BUDGETS and np.isfinite(x[ERR]).all(),"incomplete curve")
        row=dict(seed=seed,arm=arm,budget="L333-429")
        for key in (ERR,"seen_nrmse","unseen_nrmse"):
            t=x[key].to_numpy()
            row["AULC" if key==ERR else key+"_AULC"]=float(np.sum((t[1:]+t[:-1])/2)/3)
        rows.append(row)
    return pd.DataFrame(rows)


def gate(au):
    g=au.pivot(index="seed",columns="arm",values="AULC")
    check(g.index.tolist()==SEEDS and set(g.columns)==set(ARMS) and np.isfinite(g).all().all(),
          "gate requires five complete cohorts")
    d=g.C-g.N
    result=dict(C_minus_N=float(d.mean()),C_minus_N_without_6101=float(d.drop(6101).mean()),
                improved=int(d.lt(0).sum()),C_minus_S=float((g.C-g.S).mean()))
    result.update(pass_all=(result["C_minus_N"]<0 and result["C_minus_N_without_6101"]<0
                      and result["improved"]>=4 and result["C_minus_S"]<.01),auto_extend=False)
    return result


def main():
    out=HERE/"tables"
    out.mkdir(exist_ok=True)
    data,cost=load()
    area=aulc(data)
    result=gate(area)
    metrics=["AULC","seen_nrmse_AULC","unseen_nrmse_AULC"]
    relative=pair(area,PAIRS,metrics)
    by_round=pair(data,PAIRS,FIELDS)
    summary=pd.concat([stats(relative),stats(by_round)],ignore_index=True)
    ledger=account(cost,sorted((HERE/"logs").glob("training*.log")))
    for name,table in (("curves",data),("aulc",area),("paired",relative),("paired_round",by_round),
                       ("summary_and_loo",summary),("gate",pd.DataFrame([result])),
                       ("cost",cost),("run_time",ledger)):
        table.to_csv(out/(name+".csv"),index=False)
    print(ledger.to_string(index=False))
    print("Training seconds",cost.training_seconds.sum())
    print("GPU hours",cost.training_seconds.sum()/3600)
    print("Gate",result)
    print(summary[(summary.omitted=="none")&(summary.metric=="AULC")].to_string(index=False))


if __name__=="__main__":
    main()
