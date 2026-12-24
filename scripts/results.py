"""用已有预测和选样记录生成中文结果表。"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "studies"
AL = STUDIES / "active_learning"
COLUMN = STUDIES / "4g"
OUT = ROOT / "结果"


SAMPLING = {
    "random": "随机", "ivr": "IVR", "cap": "IVR 每批每个母体最多两条",
    "cost": "IVR 按预计耗液量折算", "safe": "折算后加余量并限两条", "cheap": "优先选预计耗液量小的",
}


def save(name, data):
    (OUT / name).parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.9f")


def curves(data, methods):
    table = data.pivot(index=["seed", "L"], columns="method", values="error")[list(methods)]
    table = table.rename(columns=methods).reset_index()
    table.insert(1, "轮次", (table.L - 333) // 32)
    return table.rename(columns={"seed": "划分", "L": "已测条数"})


def selection():
    long_run = AL / "long_horizon/per_round.csv"
    numeric = pd.read_csv(long_run).rename(columns={"active_labels": "L"})
    astra = pd.read_csv(STUDIES / "astra/rounds.csv")
    first = astra[astra.arm == "6.3 Astra/xhigh"].rename(columns={"budget": "L"})
    # 两种选法共用前三批，从第四批起分别用自己的数据。
    early = pd.concat([numeric, first.assign(method="S"), first.assign(method="N")])
    early = early.rename(columns={"combined_normalized_rmse": "error"})
    later = pd.read_csv(STUDIES / "astra/handoff.csv").rename(columns={"arm": "method", "row_dev_nrmse": "error"})
    cols = ["seed", "L", "method", "error"]
    methods = {"gradient_ivr32": "IVR", "S": "全程 Astra 6.3", "N": "Astra 6.3 三轮后换 IVR",
               "hybrid": "混合选样 K3", "core_set32": "核心集", "cw_lcmd": "CW-LCMD",
               "fixed_chemical32": "固定化学覆盖", "random": "随机"}
    save("01_4g选样逐轮误差", curves(pd.concat([early[cols], later[cols]]), methods))

    new = pd.read_csv(COLUMN / "sampling/analysis/rounds.csv").rename(columns={"macro": "error"})
    save("02_新分子建库逐轮误差", curves(new, SAMPLING))


def baselines():
    data = pd.read_csv(COLUMN / "sampling/analysis/simple_areas.csv")
    data = data[data.horizon == 6].copy()
    data["method"] = data.method.map(SAMPLING)
    data["model"] = data.model.map({"L0mean": "固定初始均值", "current_mean": "更新均值",
                                    "ratio_mean": "相同配比的均值", "kernel": "核岭回归", "QGeoGNN": "QGeoGNN"})
    names = {"seed": "划分", "method": "选样", "model": "预测方法", "initial": "起点 NRMSE",
             "auc_macro": "六批过程平均 NRMSE", "endpoint": "第六批结束 NRMSE"}
    save("4g对照/新分子预测方法", data[list(names)].rename(columns=names))


def loading():
    data = pd.read_csv(COLUMN / "loading/model/tables/seed_primary.csv")
    selected = data[data.stage == "selected"].sort_values("seed")
    percent = ["relative_gain", "reverse_A", "reverse_B", "reverse_slope"]
    selected[percent] *= 100
    cols = {"seed": "划分", "mae_zero": "假定不变 MAE（mL）", "mae_slope": "共同斜率 MAE（mL）",
            "mae_A": "原模型 MAE（mL）", "mae_B": "加差分训练 MAE（mL）", "relative_gain": "差分训练后误差降幅（%）",
            "reverse_A": "原模型反向率（%）", "reverse_B": "差分训练后反向率（%）", "reverse_slope": "共同斜率反向率（%）"}
    save("03_上样量变化的预测误差", selected[list(cols)].rename(columns=cols))


def reference():
    folder = COLUMN / "reference"
    methods = {"structure0": "只用结构和实验条件", "trees0": "极端随机树（不做首测）",
               "random": "随机首测后校正", "ols": "先测10∶1再线性换算",
               "fixed": "先测10∶1再校正残差", "active": "按结构选择首测后校正残差"}
    actions = pd.read_csv(folder / "actions_all.csv.gz", usecols=["domain", "split", "seed", "method", "pid", "query1"])
    counts = actions[(actions.domain == "4g") & (actions.query1 == "10/1")].groupby(["split", "seed", "method"]).pid.nunique()
    data = pd.read_csv(folder / "overview.csv")
    data = data[(data.domain == "4g") & data.method.isin(methods)].copy()
    data["method"] = pd.Categorical(data.method, list(methods), ordered=True)
    data = data.sort_values(["split", "seed", "method"])
    data["count"] = [counts.get((r.split, r.seed, r.method), 0) if r.method in ("ols", "fixed", "active") else ""
                     for r in data.itertuples()]
    data["method"] = data.method.map(methods)
    data["split"] = data.split.map({"parent": "按母体分组", "scaffold": "按骨架分组"})
    cols = {"split": "分组方式", "seed": "划分", "parents": "母体数", "method": "方法", "err_V1": "V1 MAE（mL）",
            "err_V2": "V2 MAE（mL）", "err_E": "两端平均 MAE（mL）", "count": "首测选10∶1的母体数"}
    save("04_4g首测后的预测误差", data[list(cols)].rename(columns=cols))


def chiral():
    folder = STUDIES / "chiral/results"
    data = pd.read_csv(folder / "summary.csv")
    scores = data[data.panel == "A1"].set_index(["regime", "seed", "policy"])
    cases = pd.read_csv(folder / "subjects_all.csv")
    cases = cases[cases.panel == "A1"]
    groups = {"primary": "相似结构分组", "strict": "严格骨架分组", "parent": "按母体分组"}
    rows = []
    for group, name in groups.items():
        for seed, samples in cases[cases.regime == group].groupby("seed"):
            fixed = scores.loc[group, seed, "fixed_pair"]
            planned = scores.loc[group, seed, "struct_static"]
            rows.append([name, seed, len(samples), int(fixed.reachable), int(fixed.h1), int(fixed.h2),
                         int(planned.h1), int(planned.h2), int(samples.feedback_score.sum()), samples.switched.sum()])
    names = ["分组方式", "划分", "样品数", "九档中至少一档达标", "固定顺序首针达标", "固定顺序两次内达标",
             "结构预排和反馈法首针达标", "结构预排两次内达标", "按首针评分调整后两次内达标", "根据评分改选第二次的样品数"]
    save("05_手性样品两次内达标数", pd.DataFrame(rows, columns=names))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    selection()
    baselines()
    loading()
    reference()
    chiral()
