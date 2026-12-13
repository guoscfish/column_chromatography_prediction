"""Local post-fit analysis for independent Scientific Sol/max trajectories.

Reads approved development receipts only. Never schedules work, sends requests,
or rewrites receipts. An incomplete prefix cannot contribute to later windows.
"""
import argparse
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median


HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "scientific_ivr_complementarity_20261212"
SEEDS = (157, 887, 2357, 6101, 12203)
GRID = tuple(range(333, 654, 32))
ARMS = ("Sol", "Astra", "N")
NRMSE = "combined_normalized_rmse"
METRICS = (NRMSE,"V1_rmse","V2_rmse","V1_r2","V2_r2")
BRIDGE = "GPU-ac1a4c81-6e5d-c41e-1394-218af25c9556"
AULC = "normalized_aulc_from_333"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,keys)
        writer.writeheader()
        writer.writerows(rows)


def area(values):
    """Trapezoid area / total observed label interval, fixed 32-row spacing."""
    if len(values)<2 or any(v is None for v in values):
        return None
    return math.fsum((a+b)/2 for a,b in zip(values,values[1:])) / (len(values)-1)


def check_sol(d,seed,i,previous):
    require((d["seed"],d["round"],d["budget"]) == (seed,i,GRID[i])
            and (d["model"],d["effort"]) == ("gpt-6.2-sol","max")
            and d["test_truth_access_count"]==d["new_gradient_banks"]==0 and d["new_fits"]==1
            and d["physical_gpu_uuid"]==BRIDGE
            and d["source_checkpoint_sha256"]==previous["checkpoint_sha256"],
            f"unbound Sol state {seed} r{i}")
    if i>1:
        require(all(d[k]==previous[k] for k in ("contract_sha256","bridge_sha256"))
                and all(d[k]!=previous[k] for k in ("ordered_batch_sha256","labeled_ids_hash","pool_ids_hash",
                                                     "accepted_reply_sha256","checkpoint_sha256")),
                f"changed contract or repeated transition {seed} r{i}")
    require(all(len(d[k])==64 and all(c in "0123456789abcdef" for c in d[k]) for k in (
        "selection_sha256","reveal_sha256","snapshot_sha256","memory_sha256","intent_sha256","ordered_batch_sha256",
        "primary_request_sha256","accepted_reply_sha256","accepted_request_sha256","fit_receipt_sha256",
        "checkpoint_sha256","accepted_sha256","bridge_sha256","contract_sha256","labeled_ids_hash","pool_ids_hash")),
        f"malformed Sol receipt {seed} r{i}")
    require(d["accepted_after_repair"] == (d["primary_request_sha256"] != d["accepted_request_sha256"]),
            f"repair flag mismatch {seed} r{i}")


def load_data(folder):
    archive = read(OLD / "evidence/archives.json")
    rows = {}
    for seed in SEEDS:
        controls = archive[str(seed)]
        s,n = controls["S"],controls["N"]
        require(all(s[0][k]==n[0][k] for k in ("checkpoint_sha256","init_sha256",
                                                "dev_sha256","labeled_ids_hash","pool_ids_hash",*METRICS)),
                f"different anchors for {seed}")
        require("a_recovery_2357" in s[6]["source"] if seed==2357 else "/a/" in s[6]["source"],
                f"wrong Astra trajectory {seed}")
        previous = s[0]
        gap = False
        histories = {arm:[] for arm in ARMS}
        for i,b in enumerate(GRID):
            path = folder/f"seed_{seed}_L{b}.json"
            receipt = None
            sol_status = "shared_anchor"
            if i:
                if not path.exists():
                    gap = True
                    sol_status = "no_receipt"
                elif gap:
                    sol_status = "excluded_broken_prefix"
                else:
                    receipt = read(path)
                    check_sol(receipt,seed,i,previous)
                    previous = receipt
                    sol_status = "verified_chain"
            for arm in ARMS:
                if arm=="Sol":
                    data = previous if not gap else None
                    status = sol_status
                else:
                    data = (s if arm=="Astra" else n)[i]
                    require((data["seed"],data["budget"])==(seed,b), "misordered historical control")
                    status = "historical" if i else "shared_anchor"
                metrics = data["development"] if arm=="Sol" and i and data else (data or {})
                require(not data or (metrics["all_outputs_finite"] and all(math.isfinite(metrics[k]) for k in METRICS)),
                        "nonfinite development metrics")
                histories[arm].append(metrics.get(NRMSE))
                row = dict(seed=seed,arm=arm,round=i,budget=b,status=status,
                           **{k:metrics.get(k) for k in METRICS},
                           **{AULC:area(histories[arm])})
                for k in ("checkpoint_sha256","fit_receipt_sha256","labeled_ids_hash","pool_ids_hash",
                          "selection_sha256","reveal_sha256","ordered_batch_sha256","accepted_after_repair",
                          "fit_wall_seconds","training_seconds","diagnostic_wall_seconds"):
                    row[k] = (data or {}).get(k)
                if arm!="Sol" and i:
                    row["ordered_batch_sha256"] = data["b32_sha256"]
                    row["training_seconds"] = data["train_seconds"]
                    row["diagnostic_wall_seconds"] = data["diagnostic_seconds"]
                if arm=="Sol" and receipt:
                    row["result_sha256"] = sha(path)
                rows[seed,b,arm] = row
    return rows


def paired(rows):
    pairs = []
    for b in GRID:
        for seed in SEEDS:
            for ref in ARMS[1:]:
                left,right = rows[seed,b,"Sol"],rows[seed,b,ref]
                item = dict(seed=seed,budget=b,reference=ref,sol_status=left["status"])
                for m in (AULC,*METRICS):
                    x,y = left[m],right[m]
                    delta = x-y if x is not None else None
                    item["Sol_"+m],item["control_"+m] = x,y
                    item["delta_"+m] = delta
                    item["improved_"+m] = int(delta>0 if m.endswith("r2") else delta<0) if delta is not None else None
                pairs.append(item)
    return pairs


def interval(deltas):
    if len(deltas)!=5:
        return None,None
    samples = sorted(math.fsum(p)/5 for p in product(deltas,repeat=5))
    def quantile(frac):
        idx = frac*(len(samples)-1)
        lower = int(idx)
        return samples[lower]+(idx-lower)*(samples[lower+1]-samples[lower])
    return quantile(.025),quantile(.975)


def summarize(pairs):
    summaries = []
    for b in GRID[1:]:
        for ref in ARMS[1:]:
            selected = [r for r in pairs if r["budget"]==b and r["reference"]==ref]
            for m in (AULC,*METRICS):
                for omit in (None,*SEEDS):
                    expected = [r for r in selected if r["seed"]!=omit]
                    available = [r for r in expected if r["delta_"+m] is not None]
                    vals = [r["delta_"+m] for r in available]
                    complete = len(available)==len(expected)
                    info = dict(end=b,metric=m,reference=ref,omit_seed=omit,
                                n=len(vals),planned_n=len(expected),complete=complete,
                                paired_seeds=" ".join(str(r["seed"]) for r in available),
                                control_mean_all=mean(r["control_"+m] for r in expected))
                    if available:
                        direction = -1 if m.endswith("r2") else 1
                        worst = max(available,key=lambda r:direction*r["delta_"+m])
                        low,high = interval(vals)
                        info.update(sol_mean_paired=mean(r["Sol_"+m] for r in available),
                                    control_mean_paired=mean(r["control_"+m] for r in available),
                                    sol_median_paired=median(r["Sol_"+m] for r in available),
                                    control_median_paired=median(r["control_"+m] for r in available),
                                    delta_mean=mean(vals),delta_median=median(vals),
                                    wins=sum(v*direction<0 for v in vals),
                                    losses=sum(v*direction>0 for v in vals),ties=vals.count(0),
                                    worst_seed=worst["seed"],worst_delta=worst["delta_"+m],
                                    worst_degradation=max(0,worst["delta_"+m]*direction),
                                    bootstrap_lo=low,bootstrap_hi=high)
                    summaries.append(info)
    return summaries


def gate(rows):
    arm_means = {}
    complete = [s for s in SEEDS if rows[s,429,"Sol"][AULC] is not None]
    for arm in ARMS:
        values = [rows[s,429,arm][AULC] for s in SEEDS]
        arm_means[arm] = mean(values) if all(v is not None for v in values) else None
    ready = len(complete)==len(SEEDS)
    n_ok = arm_means["Sol"] <= arm_means["N"] if ready else None
    astra_limit = arm_means["Astra"]*1.02
    astra_ok = arm_means["Sol"] <= astra_limit if ready else None
    return dict(status=("PASS" if n_ok and astra_ok else "FAIL") if ready else "INCOMPLETE",
                start=333,end=429,metric=AULC,planned_n=len(SEEDS),n=len(complete),
                completed_seeds=complete,missing_seeds=[s for s in SEEDS if s not in complete],
                mean=arm_means,astra_limit=astra_limit,sol_le_n=n_ok,sol_le_astra_x_1p02=astra_ok,
                completed_all_seed_windows=[b for b in GRID[1:] if all(rows[s,b,"Sol"][AULC] is not None for s in SEEDS)])


def plot(rows,decision,dest):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("PingFang SC","PingFang HK","Noto Sans CJK SC","Arial Unicode MS",
                              "Microsoft YaHei","Heiti SC") if f in fonts),None)
    if family is None:
        raise RuntimeError("install a CJK font or pass --no-plot")
    fg,muted = "#1B3449","#426177"
    mpl.rcParams.update({"font.family":["DejaVu Sans",family],"font.size":10,"axes.labelcolor":muted,
                         "text.color":fg,"xtick.color":muted,"ytick.color":muted})
    style = {"Sol":("#087965","o","Sol / max"),"Astra":("#BE6018","D","Astra / xhigh"),
             "N":("#3A5BA0","^","Current-U IVR")}
    longest = max(b for b in GRID if any(rows[s,b,"Sol"][NRMSE] is not None for s in SEEDS))
    end = 653 if longest>429 else 429
    budgets = [b for b in GRID if b<=end]
    y = [r[NRMSE] for r in rows.values() if r["budget"]<=end and r[NRMSE] is not None]
    fig,axes = plt.subplots(2,3,figsize=(14,8.2),sharex=True,sharey=True,dpi=165)
    fig.subplots_adjust(left=.064,right=.977,top=.815,bottom=.114,hspace=.34,wspace=.11)
    fig.text(.04,.94,"Scientific PureLLM 独立复现",fontsize=20,weight="bold")
    fig.text(.04,.887,"4 g 行划分   ·   每轮追加 32 行   ·   开发集 NRMSE 越低越好",color=muted,fontsize=12)
    for ax,seed in zip(axes.flat,(None,*SEEDS)):
        picks = SEEDS if seed is None else [seed]
        target = [rows[s,429,"Sol"][AULC] for s in picks]
        if all(v is not None for v in target):
            value = mean(target)-mean(rows[s,429,"N"][AULC] for s in picks)
            note = f"Δ {value:+.4f}"
        else:
            note = f"L429 完成 {sum(v is not None for v in target)}/{len(picks)}"
        ax.set_title(f"Seed {seed}" if seed else "五个 seed 均值",loc="left",size=13,weight="bold",pad=10,color=fg)
        ax.text(.995,1.045,note,transform=ax.transAxes,ha="right",color=muted)
        for arm in ("N","Astra","Sol"):
            vals=[]
            for b in budgets:
                points = [rows[s,b,arm][NRMSE] for s in picks]
                vals.append(mean(points) if all(v is not None for v in points) else math.nan)
            color,marker,label = style[arm]
            ax.plot(budgets,vals,c=color,marker=marker,label=label,linewidth=2.35 if arm=="Sol" else 1.75,
                    markersize=5.3,markeredgecolor="white",markeredgewidth=.5)
        if end>429:
            ax.axvline(429,ls="--",lw=.9,color="#95AAB8",zorder=0)
        ax.set(xlim=(327,end+6),ylim=(min(y)-.04,max(y)+.04))
        ax.set_xticks(budgets if end==429 else [333,397,429,493,557,621,653])
        ax.tick_params(length=0,pad=6,labelbottom=True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color="#D9E3E8",lw=.7)
        ax.set_axisbelow(True)
        if not seed:
            ax.set_facecolor("#F0F6F8")
    for ax in axes[:,0]:
        ax.set_ylabel("NRMSE")
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles[::-1],labels[::-1],ncol=3,loc="upper right",bbox_to_anchor=(.98,.957),frameon=False)
    fig.text(.04,.035,"横轴为累计标签数。Δ 为 L333–429 归一化 AULC 的 Sol 减 IVR。均值曲线只显示五个 seed 均有回执的节点。",color=muted)
    fig.savefig(dest,facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts",type=Path,default=HERE/"receipts")
    parser.add_argument("--out",type=Path,default=HERE/"results")
    parser.add_argument("--no-plot",action="store_true")
    args = parser.parse_args()
    dest = args.out
    require(dest.resolve()!=args.receipts.resolve(),"output must be separate")
    rows=load_data(args.receipts)
    pairs=paired(rows)
    summaries=summarize(pairs)
    decision=gate(rows)
    dest.mkdir(exist_ok=True,parents=True)
    write_csv(dest/"nodes.csv",list(rows.values()))
    write_csv(dest/"paired.csv",pairs)
    write_csv(dest/"summary.csv",[s for s in summaries if s["omit_seed"] is None])
    write_csv(dest/"complete_windows.csv",[s for s in summaries if s["omit_seed"] is None and s["complete"]])
    write_csv(dest/"leave_one_out.csv",[s for s in summaries if s["omit_seed"] is not None])
    write_csv(dest/"without_6101.csv",[s for s in summaries if s["omit_seed"]==6101])
    if not args.no_plot:
        plot(rows,decision,dest/"curves.png")
    (dest/"gate.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(json.dumps(decision,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
