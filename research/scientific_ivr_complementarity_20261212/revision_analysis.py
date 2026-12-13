"""Analyse three *independent* one-step interventions from archived S states.

Use only sealed decision/result receipts and development aggregates. Positive
real_gain means a drop from the current S error. Negative D_minus_* favors D.
"""
from collections import Counter
import csv
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import mean, median


BASE = Path(__file__).resolve().parent
OUT = BASE / "revision_results"
SEEDS = (157, 887, 2357, 6101, 12203)
STAGES = {333:(0,"N"), 429:(3,"S3N"), 525:(6,"S6N")}
METRIC = "combined_normalized_rmse"


def check(value, msg):
    if not value:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, keys)
        writer.writeheader()
        writer.writerows(rows)


def ordered_digest(ids):
    encoded = json.dumps(ids, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def matched_state(seed, budget, archive):
    index, counterfactual = STAGES[budget]
    prior = archive["S"][index]
    s, n = archive["S"][index+1], archive[counterfactual][index+1]
    rel = Path(f"L{budget}") / f"seed_{seed}"
    path = BASE / "revision_audit" / rel / "decision.json"
    d = read(path)
    check((seed,budget) == (d["seed"],d["budget"]) == (prior["seed"],prior["budget"]), str(path))
    for arm in (s,n):
        check((arm["seed"],arm["budget"]) == (seed,budget+32)
              and all(arm[k] == prior[k] for k in ("init_sha256","dev_sha256")), "wrong comparison arm")
    origin = d["source"]
    # At L429 the joined S curve keeps the Task D terminal receipt whereas the
    # archived proposal starts on its verified anchor copy in stage a.
    check(origin["start_checkpoint_sha256"] == prior["checkpoint_sha256"]
          and origin["ordered_L_sha256"] == prior["labeled_ids_hash"]
          and origin["ordered_U_sha256"] == prior["pool_ids_hash"]
          and origin["scientific_selection_sha256"] == s["selection_sha256"]
          and origin["numeric_selection_sha256"] == n["selection_sha256"]
          and (budget == 429 or origin["start_fit_sha256"] == prior["fit_receipt_sha256"]),
          f"mismatched L{budget} state or transition for {seed}")
    check(len(d["science_batch"]) == len(d["ivr_batch"]) == 32, "expected two B32s")
    swaps = sum(i != j for i,j in zip(d["science_batch"],d["batch"]))
    check(swaps == d["actual_swaps"] == len(d["changes"]) <= 8
          and len(set(d["batch_ids"])) == len(set(d["batch"])) == len(d["batch"]) == 32
          and set(d["batch"]) <= set(d["science_batch"]+d["ivr_batch"])
          and all(x["status"] != "missing_required_peer" for x in d["dependencies"])
          and d["gain_after"] >= d["gain_before"] and d["ivr_gain_error"] < 1e-10, "D seal invalid")
    result_path = BASE / "evidence" / "revision" / rel / "result.json"
    if budget == 333:
        status = "historical_replayed"
        after = archive["D333"][-1]
        check(d["replay"]["ordered_batch_match"] and d["replay"]["max_abs_gain_error"] <= 1e-10
              and after["b32_sha256"] == ordered_digest(d["batch_ids"]), "D333 batch changed")
        fits = 0
    elif result_path.is_file():
        result = read(result_path)
        check((result["seed"],result["budget"],result["target"]) == (seed,budget,budget+32)
              and result["decision_sha256"] == sha(path)
              and result["new_fits"] == int(not d["no_swap"])
              and result["test_truth_access_count"] == result["api_requests"] == result["new_gradient_banks"] == 0,
              f"unbound D result {result_path}")
        for name in ("intent", "contract"):
            other = result_path.with_name(name+".json")
            if other.is_file():
                if name == "intent":
                    check(all(read(other)[k] == result[k] for k in ("contract_sha256","selection_sha256","reveal_sha256")),
                          "D fit intent mismatch")
                else:
                    check(read(other)["decision_sha256"] == sha(path)
                          and read(other)["source_sha256"] == origin["start_fit_sha256"]
                          and (d["no_swap"] or sha(other)==result["contract_sha256"]), "D contract mismatch")
        after = result | result["metrics"]
        fits = result["new_fits"]
        status = "new_fit" if fits else "same_order_reused"
    else:
        after = {}
        fits = None
        status = "no_fit_receipt"
    complete = bool(after)
    if complete:
        check(after["all_outputs_finite"] and math.isfinite(after[METRIC]), "nonfinite D result")
    row = dict(seed=seed, budget=budget, target=budget+32, status=status, new_fits=fits,
               swaps=swaps, overlap_SN=len(set(d["science_batch"]) & set(d["ivr_batch"])),
               dependency_edges=len(d["dependencies"]), trials=d["complete_trial_count"],
               start_nrmse=prior[METRIC], D_minus_S=after[METRIC]-s[METRIC] if complete else None,
               D_minus_N=after[METRIC]-n[METRIC] if complete else None, N_minus_S=n[METRIC]-s[METRIC],
               D_beats_both=int(after[METRIC]<min(s[METRIC],n[METRIC])) if complete else None,
               proxy_S=d["gain_before"], proxy_N=d["ivr_gain"], proxy_D=d["gain_after"],
               proxy_D_minus_S=d["gain_after"]-d["gain_before"], proxy_D_minus_N=d["gain_after"]-d["ivr_gain"],
               proxy_D_over_N=d["gain_after"]/d["ivr_gain"],
               D_fit_wall_seconds=after.get("fit_wall_seconds"),
               D_decision_sha256=sha(path), D_result_sha256=sha(result_path) if result_path.exists() else None,
               S_origin_checkpoint_sha256=prior["checkpoint_sha256"])
    for method, record in (("S",s),("N",n),("D",after)):
        row[f"{method}_nrmse"] = record.get(METRIC)
        row[f"{method}_real_gain"] = prior[METRIC]-record[METRIC] if record else None
        for metric in ("V1_rmse","V2_rmse","V1_r2","V2_r2","fit_receipt_sha256"):
            row[f"{method}_{metric}"] = record.get(metric)
    for method in ("S","N","D"):
        row[f"{method}_paired_nrmse"] = row[f"{method}_nrmse"] if complete else None
    for ref in ("S","N"):
        val = row["D_minus_"+ref]
        row["D_beats_"+ref] = int(val<0) if complete else None
        row["D_real_gain_minus_"+ref] = -val if complete else None
        row["proxy_agrees_vs_"+ref] = int(row["proxy_D_minus_"+ref] * val < 0) if complete else None
        row["D_relative_change_vs_"+ref] = val/row[ref+"_nrmse"] if complete else None
    return row


def stage_difference(data):
    rows = []
    for early, late in combinations(STAGES, 2):
        for seed in SEEDS:
            entry = dict(early=early, late=late, seed=seed)
            for metric in ("D_minus_S", "D_minus_N", "N_minus_S"):
                a,b = (data[start,seed][metric] for start in (early,late))
                entry[metric] = b-a if a is not None and b is not None else None
            rows.append(entry)
    return rows


def stats(values, reference=None):
    n = len(values)
    low = high = None
    if reference and n == len(SEEDS):
        # All 5^5 paired empirical resamples. Same percentile interpolation as curves.py.
        empirical = sorted(sum(t)/n for t in product(values, repeat=n))
        def quantile(p):
            pos = (len(empirical)-1)*p
            i = int(pos)
            return empirical[i]+(pos-i)*(empirical[i+1]-empirical[i])
        low, high = quantile(.025), quantile(.975)
    return dict(n=n, mean=mean(values) if n else None, median=median(values) if n else None,
                bootstrap_lo=low, bootstrap_hi=high,
                min=min(values) if n else None, max=max(values) if n else None,
                improved_n=sum(v < 0 for v in values) if reference and n else None,
                worst_degradation=max(0,max(values)) if reference and n else None)


def summarize(rows, changes):
    result = []
    def emit(where, group, metric, lower=False):
        for omit in (None,*SEEDS):
            vals = [row[metric] for row in group if row["seed"] != omit and row[metric] is not None]
            measured = stats(vals,lower)
            if vals and (metric == "D_beats_both" or metric.startswith("proxy_agrees")):
                measured["successes"] = sum(vals)
            result.append(dict(**where, metric=metric, omit_seed=omit, planned_n=5-int(omit is not None),
                               **measured))
    for budget in STAGES:
        group = [r for r in rows if r["budget"]==budget]
        for metric in ("D_minus_S","D_minus_N","N_minus_S","D_relative_change_vs_S","D_relative_change_vs_N"):
            emit(dict(start=budget, kind="single_step"), group, metric, True)
        for metric in ("D_beats_both","S_nrmse","N_nrmse","D_nrmse","S_real_gain","N_real_gain",
                       "D_real_gain","S_paired_nrmse","N_paired_nrmse","D_paired_nrmse",
                       "proxy_agrees_vs_S","proxy_agrees_vs_N","swaps","proxy_S","proxy_N","proxy_D","proxy_D_minus_S",
                       "proxy_D_minus_N","proxy_D_over_N"):
            emit(dict(start=budget, kind="single_step"), group, metric)
    for early,late in combinations(STAGES, 2):
        group = [r for r in changes if r["early"]==early and r["late"]==late]
        for metric in ("D_minus_S","D_minus_N","N_minus_S"):
            emit(dict(start=early, later=late, kind="later_minus_earlier"), group, metric, True)
    return result


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    fonts = ["/System/Library/Fonts/STHeiti Medium.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
    font = next((f for f in fonts if Path(f).exists()), None)
    if font:
        font_manager.fontManager.addfont(font)
        family = font_manager.FontProperties(fname=font).get_name()
    else:
        family = "Noto Sans CJK SC"
    fg, muted, grid = "#162F43", "#49637A", "#DCE5EC"
    colors = {"S":"#B65D1D","N":"#1969AC","D":"#087C6F"}
    plt.rcParams.update({"font.family":["DejaVu Sans",family],"font.size":10,"text.color":fg,
                         "axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted})
    fig, axes = plt.subplots(1,3,figsize=(13.5,6.4),dpi=165)
    fig.subplots_adjust(left=.067,right=.98,bottom=.22,top=.67,wspace=.27)
    fig.text(.028,.934,"IVR 局部修订后的单步误差变化",size=18,weight="bold")
    fig.text(.028,.878,"三个独立的 Scientific 起点，每次追加 32 行并重训。负差值表示减号左侧方法的误差更低。",size=11,color=muted)
    legend = [Line2D([],[],linestyle="none",marker=marker,markersize=8,color=colors[ref],label=label)
              for ref,marker,label in (("S","o","D − S  相比原始提议"),("N","s","D − N  相比独立 IVR"))]
    legend.append(Line2D([],[],linestyle="none",marker="D",markersize=6,markeredgecolor=muted,
                         markerfacecolor="white",label="N − S  两个原始对照"))
    fig.legend(handles=legend,loc="upper right",bbox_to_anchor=(.99,.975),ncol=3,frameon=False,
               handletextpad=.25,columnspacing=1.4)
    values = [r[k] for r in rows for k in ("D_minus_S","D_minus_N","N_minus_S") if r[k] is not None]
    # A common smooth asinh axis keeps 6101 visible without masking the near-zero pairs.
    low = min([-.1]+values)
    high = max([.03]+values)
    ticks = [x for x in (-.30,-.10,-.01,0,.01,.10,.30)
             if low*1.1 <= x <= high*1.1]
    for ax,budget in zip(axes,STAGES):
        block = [r for r in rows if r["budget"] == budget]
        valid = [r for r in block if r["D_nrmse"] is not None]
        count = len(valid)
        ax.set_title(f"L{budget} → L{budget+32}",size=13.5,weight="bold",pad=38)
        ax.text(.5,1.064,f"三方配对 {count}/5   ·   S 与 N 配对 5/5",transform=ax.transAxes,ha="center",color=muted)
        ax.axvline(0,color="#73889A",lw=1.1,zorder=1)
        ax.axhspan(4.51,5.48,color="#F1F6FA",zorder=0)
        ax.set_xscale("asinh",linear_width=.008)
        ax.set(xlim=(low*1.28,high*1.25),ylim=(5.53,-.54))
        ax.set_yticks(range(6),[str(i) for i in SEEDS]+["均值"])
        ax.set_xticks(ticks, [f"{x:g}".replace("-","−") for x in ticks], size=9)
        ax.minorticks_off()
        ax.grid(axis="x",color=grid,lw=.65,zorder=0)
        ax.tick_params(length=0,pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ref_values = [r["N_minus_S"] for r in block]
        for j,v in enumerate(ref_values+[mean(ref_values)]):
            ax.scatter(v,j+(.22 if count else 0),marker="D",s=37 if j<5 else 51,
                       edgecolor=muted,facecolor="white",zorder=3)
        for ref,marker,dy in (("S","o",-.22),("N","s",0)):
            metric = "D_minus_"+ref
            for j,r in enumerate(block):
                if r[metric] is not None:
                    ax.scatter(r[metric],j+dy,color=colors[ref],s=39,marker=marker,zorder=3)
            if count:
                avg = mean(r[metric] for r in valid)
                ax.scatter(avg,5+dy,color=colors[ref],s=64,marker=marker,zorder=3)
        for j,arm in enumerate(("S","N","D")):
            if arm=="D" and not count:
                label = "D  缺回执"
            else:
                avg = mean(r[arm+"_nrmse"] for r in (valid or block))
                label = f"{arm}  {avg:.4f}"
            ax.text((j+.5)/3,-.23,label,transform=ax.transAxes,ha="center",
                    color=colors[arm],size=10.5,weight="bold")
    fig.text(.028,.026,"横轴为开发集 NRMSE 差值。三栏均用 asinh 非线性刻度放大零点附近，以显示小差异。底部为三方配对均值，无 D 回执时仅列 S、N 均值。",color=muted)
    fig.savefig(OUT / "revision_stages.png",facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    archive = read(BASE / "evidence" / "archives.json")
    data = {(b,s):matched_state(s,b,archive[str(s)]) for b in STAGES for s in SEEDS}
    rows = list(data.values())
    checked = BASE / "evidence" / "revision_verified.json"
    if checked.is_file():
        audit = read(checked)
        records = {(row["budget"],row["seed"]):row for row in audit["rows"]}
        check(len(records)==audit["planned"]==10, "incomplete verification ledger")
        for (b,seed), rec in records.items():
            row = data[b,seed]
            check(rec["decision_sha256"] == row["D_decision_sha256"], "verified decision mismatch")
            if rec["status"] == "PASS":
                check(rec["result_sha256"] == row["D_result_sha256"]
                      and rec["fit_sha256"] == row["D_fit_receipt_sha256"]
                      and rec["new_fits"] == row["new_fits"], "verified D receipt mismatch")
            else:
                check(rec["status"] == "NO_RESULT" and row["D_result_sha256"] is None,
                      "resynchronize the D verification ledger")
    changes = stage_difference(data)
    summary = summarize(rows,changes)
    table(OUT / "single_step.csv",rows)
    table(OUT / "paired_deltas.csv",[{k:r[k] for k in (
        "budget","target","seed","status","swaps","S_nrmse","N_nrmse","D_nrmse",
        "D_minus_S","D_minus_N","N_minus_S","D_beats_both","proxy_D_minus_S","D_real_gain_minus_S",
        "proxy_D_minus_N","D_real_gain_minus_N")} for r in rows])
    table(OUT / "stage_differences.csv",changes)
    table(OUT / "summary.csv",[s for s in summary if s["omit_seed"] is None])
    table(OUT / "leave_one_seed_out.csv",[s for s in summary if s["omit_seed"] is not None])
    plot(rows)
    print(Counter(row["status"] for row in rows))
    for r in summary:
        if r["omit_seed"] is None and r["metric"] in ("D_minus_S","D_minus_N","D_beats_both"):
            print(r)


if __name__ == "__main__":
    main()
