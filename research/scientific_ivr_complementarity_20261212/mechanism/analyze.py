"""Reconcile the five archived first-round contrasts and estimate conditional oracle headroom."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
TASK = RESEARCH / "llm_numerical_overnight_20261205/results/task_d/formal_L429_20261206"
LMABO = RESEARCH / "lmabo_adaptive_acquisition_20261209"
E = RESEARCH / "state_dependent_policy_value_20261210/task_e_results"
SUP = RESEARCH / "llm_numerical_revision_stagewise_20261206/results/a/recovery_2357_L653"
SEEDS = (157, 887, 2357, 6101, 12203)
ERR = "combined_normalized_rmse"
INPUTS = {}


def load(path):
    path = Path(path)
    INPUTS[str(path.relative_to(RESEARCH))] = sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path) if path.suffix == ".csv" else json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def reconcile():
    manifest = {line.split()[1]:line.split()[0] for line in (TASK/"SHA256SUMS").read_text().splitlines()}
    def original(name):
        filename = name+".csv"
        check(sha256((TASK/filename).read_bytes()).hexdigest() == manifest[filename], "Task D hash mismatch")
        d = load(TASK/filename)
        d = d[d.arm.isin(["A","B"])].copy()
        d.arm = d.arm.map({"A":"N","B":"S"})
        return d
    def match(left, right, keys):
        x = left.set_index(keys).sort_index()
        y = right.set_index(keys).sort_index()
        check(x.index.equals(y.index) and x.index.is_unique, f"Key mismatch for {keys}")
        return x,y
    a = HERE/"aggregates"
    archived = original("per_round")
    bind = load(a/"bindings.csv")
    metric = load(a/"metrics.csv")
    check(len(bind)==10 and len(metric)==15, "Incomplete first round")
    for b, which in [(333,"start"), (365,"end")]:
        xx, yy = match(bind, archived[archived.budget == b], ["seed","arm"])
        check((xx[which+"_fit"] == yy.fit_receipt_sha256).all()
              and (xx[which+"_checkpoint"] == yy.checkpoint_sha256).all(), "Task D fit mismatch")
        xx, yy = match(metric[metric.arm != "initial"] if b==365 else metric[metric.arm=="initial"],
                       archived[archived.budget == b] if b==365 else archived[(archived.budget==333) & (archived.arm=="N")],
                       ["seed","arm"] if b==365 else ["seed"])
        for k in (ERR, "V1_rmse", "V2_rmse", "V1_r2", "V2_r2"):
            np.testing.assert_allclose(xx[k], yy[k], rtol=0, atol=1e-10)
    for name, cols, file in [("batch_coverage", ["seed","arm"], "batches"),
                             ("batch_condition_pairs", ["seed","arm","axis"], "pairs")]:
        xx, yy = match(load(a/(file+".csv")), original(name).query("budget==333"), cols)
        for k in yy.columns.intersection(xx.columns):
            np.testing.assert_allclose(xx[k], yy[k], rtol=1e-8, atol=1e-9)
    xx, yy = match(load(a/"initial.csv"),
                   original("batch_overlap").query('arm=="N" and other_arm=="B" and budget==333'), ["seed"])
    check((xx.overlap_rows == yy.common_rows).all(), "overlap mismatch")
    strict = original("condition_response")
    strict.query('budget in [333,365]').to_csv(HERE/"condition_response.csv", index=False)
    e = load(E/"batches.csv").query('arm=="current_ivr" and budget==333').set_index("seed")
    repeat = bind[bind.arm=="N"].set_index("seed").join(
        e[["hardware_uuid","batch_set_sha256","trained_checkpoint_sha256","after_combined"]],rsuffix="_repeat")
    repeat["task_d_nrmse"] = metric[metric.arm=="N"].set_index("seed")[ERR]
    repeat["same_B32"] = repeat.batch_set_sha256.eq(repeat.batch_set_sha256_repeat)
    repeat["same_checkpoint"] = repeat.end_checkpoint.eq(repeat.trained_checkpoint_sha256)
    repeat["repeat_minus_original"] = repeat.after_combined - repeat.task_d_nrmse
    check(repeat.same_B32.all(), "N B32 differs across Task D/E")
    repeat.to_csv(HERE/"same_batch_repeat.csv")
    dev = load(a/"development.csv").query("before=='N' and after=='S'")
    for name in ("initial","S","N"):
        sq = name+"_normalized_sse"
        for axis, block in dev.groupby("axis"):
            z = block.groupby("seed").agg({sq:"sum","n":"sum"}).sort_index()
            check(list(z.index)==list(SEEDS) and (z.n==416).all(), f"incomplete {axis} support")
            expected = metric[metric.arm==name].set_index("seed").sort_index()[ERR]
            np.testing.assert_allclose(np.sqrt(z[sq]/z.n),expected,rtol=1e-6,atol=1e-7)
    parity = load(a/"scientific_repeats.csv").merge(bind[bind.arm=="S"], how="left", on="seed", validate="m:1")
    check(len(parity)==30 and len(parity.drop_duplicates(["gpu","seed"]))==30
          and (parity.source_fit == parity.end_fit).all()
          and (parity.replay_checkpoint == parity.end_checkpoint).all()
          and parity.delta.eq(0).all() and parity.same_checkpoint.all(), "Scientific hardware parity drift")
    pair = parity.merge(repeat.reset_index(), left_on=["gpu","seed"], right_on=["hardware_uuid","seed"])
    check(len(pair)==5 and pair.same_checkpoint_y.all(), "Missing same-card Task E / P0 controls")
    rng = load(E/"optimization_repeats.csv")
    rng.to_csv(HERE/"changed_member.csv", index=False)
    return archived


def windows(frame, inventory, cohort, start, steps):
    """Compute complete-arm local windows. Never move to an outcome from a different lineage."""
    anchors = inventory[inventory.source_study==cohort].set_index("seed")
    check(sorted(anchors.index)==list(SEEDS) and sorted(frame.seed.unique())==list(SEEDS), "missing seed")
    records = []
    for seed in SEEDS:
        arms = frame[frame.seed==seed]
        grid = arms.pivot(index="budget", columns="strategy", values=ERR).sort_index()
        check(list(grid.index)==[start+32*i for i in range(steps+1)] and list(grid)==["N","S"]
              and np.isfinite(grid).all().all(), f"invalid {cohort}/{seed} window")
        anchor = anchors.loc[seed]
        check(anchor.label_budget==start and all(isinstance(anchor[k],str) and len(anchor[k])==64
              for k in ["ordered_L_sha256","ordered_U_sha256","checkpoint_sha256"])
              and set(arms[arms.budget==start].checkpoint_sha256)=={anchor.checkpoint_sha256}
              and abs(grid.N.iloc[0] - grid.S.iloc[0])<1e-10, f"unshared {cohort}/{seed} anchor")
        for h in range(1,steps+1):
            block = grid.iloc[:h+1]
            scores = {"NRMSE": block.iloc[-1], "normalized_AULC": (block.sum()-.5*(block.iloc[0]+block.iloc[-1]))/h}
            for metric, pair in scores.items():
                records.append(dict(cohort=cohort, seed=seed, anchor=anchor.checkpoint_sha256, start=start,
                                    end=start+32*h, steps=h, metric=metric, S=pair.S, N=pair.N,
                                    S_minus_N=pair.S-pair.N, oracle=min(pair), winner=pair.idxmin()))
    return records


def summarize(frame, excluded=None):
    sample = frame if excluded is None else frame[frame.seed != excluded]
    delta = sample.S_minus_N
    fixed = sample[["S","N"]].mean().idxmin()
    return dict(omit=excluded if excluded else "none", n=len(sample), mean_S=sample.S.mean(),
                mean_N=sample.N.mean(), median_S=sample.S.median(), median_N=sample.N.median(),
                mean_S_minus_N=delta.mean(), median_S_minus_N=delta.median(), S_wins=int((delta<0).sum()),
                N_wins=int((delta>0).sum()), worst_S_minus_N=delta.max(), worst_N_minus_S=-delta.min(),
                best_fixed=fixed, mean_oracle=sample.oracle.mean(), mean_headroom=(sample[fixed]-sample.oracle).mean(),
                median_headroom=(sample[fixed]-sample.oracle).median(),
                oracle_beats_fixed=int((sample[fixed] > sample.oracle).sum()))


def oracle(archived):
    history = load(LMABO/"evidence/learning_curve_nodes.csv")
    inventory = load(LMABO/"common_state_inventory.csv")
    late = history.query('cohort=="Scientific_L525"').copy()
    late["strategy"] = late.arm.map({"pure":"S","switch":"N"})
    supplemental = load(SUP/"handoff_seed2357.json")
    check(set(late[(late.seed==2357) & (late.budget==525)].checkpoint_sha256) == {supplemental["checkpoint_sha256"]},
          "2357 recovery binding broken")
    frames = [("Task_D_L333", archived.rename(columns={"arm":"strategy"}),333,3),
              ("Task_D_L429_S", load(LMABO/"evidence/s_origin_learning_nodes.csv"),429,2),
              ("Task_D_L429_N", load(LMABO/"evidence/n_origin_learning_nodes.csv"),429,2),
              ("Scientific_L525", late,525,4)]
    rows = []
    for cohort, data, start, steps in frames:
        rows.extend(windows(data, inventory, cohort, start, steps))
    data = pd.DataFrame(rows)
    groups = ["cohort","start","end","steps","metric"]
    summarized = []
    for key, frame in data.groupby(groups,sort=False):
        entry = summarize(frame)
        fixed = entry["best_fixed"]
        data.loc[frame.index,"best_fixed"] = fixed
        data.loc[frame.index,"headroom"] = frame[fixed] - frame.oracle
        for omit in (None, *SEEDS):
            summarized.append(dict(zip(groups,key)) | summarize(frame,omit))
    data.to_csv(HERE/"oracle_per_seed.csv",index=False)
    pd.DataFrame(summarized).to_csv(HERE/"oracle_summary_and_loo.csv",index=False)
    # Equal-weight, descriptive one-step menu average. The N-origin Sol transfer is separate.
    menu = data[(data.metric=="NRMSE") & (data.steps==1) & (data.cohort!="Task_D_L429_N")]
    macro = []
    for omit in (None,*SEEDS):
        rows = menu[menu.seed != omit]
        check(len(rows)==(12 if omit else 15), "Incomplete decision menu")
        overall = rows[["S","N"]].mean()
        stage = rows.groupby("cohort")[["S","N"]].mean().min(axis=1).mean()
        best = rows.oracle.mean()
        macro.append(dict(omit=omit or "none", n_seed=rows.seed.nunique(), best_fixed=overall.idxmin(),
                          mean_S=overall.S, mean_N=overall.N, mean_stage_best=stage, mean_oracle=best,
                          headroom_vs_fixed=overall.min()-best, headroom_vs_stage_best=stage-best))
    pd.DataFrame(macro).to_csv(HERE/"oracle_macro_one_step.csv",index=False)


if __name__ == "__main__":
    oracle(reconcile())
    (HERE/"inputs.json").write_text(json.dumps(INPUTS,indent=2,sort_keys=True)+"\n")
    print("Checked 10 transitions, 20 fit receipt hashes, both B32 geometries, 30 historical S replays, 5 paired S/N replays, 20 shared states and 110 paired scores.")
