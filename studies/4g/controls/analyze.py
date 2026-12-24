"""用历史选样顺序和开发集预测，比较置换分子特征、弱洗脱区误差和上样量对照。"""
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "结果/4g对照"
SEEDS = (157, 887, 2357, 6101, 12203)
SHUFFLES = [f"p{i:02}" for i in range(2, 11)]  # 第一份是探索实验，九份后续置换单独统计。


def read_rows(dev_ids):
    """只取开发集的实测值。配对时固定背景、洗脱配比和上样溶剂体积。"""
    rows, labels = {}, {}
    with (ROOT / "dataset/4g_baseline/canonical_4g.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid = r["sample_id"]
            density = float(r["Density g/ml"])
            background = (r["canonical_smiles"], r["CAS"], r["column_specs"], r["Purity"],
                          density, r["loading solvent"], float(r["Flow mL/min"]))
            pe, ea = map(Fraction, r["PE/EA"].split("/"))
            fixed = (background, pe / ea, float(r["Volume of loading solvent/ul"]))
            rows[sid] = (fixed, density * float(r["V/ul"]))
            if sid in dev_ids:
                labels[sid] = (float(r["V1_ml"]), float(r["V2_ml"]))
    return rows, labels


def compare(data, seed, budget, truth, weak):
    """每个起点各加一批 32 条。只置换两个新增交互项里的分子特征。"""
    prefix = f"{seed}_{budget}_"
    # 每种选样下有三次训练，每次预测 416 行的 V1 和 V2。
    scale = data[f"{seed}_scale"]

    def loss(arm):
        errors = (data[prefix + arm] - truth) / scale
        return (errors ** 2).mean(axis=-1)

    baseline = loss("IVR")
    true_features = loss("true")
    shuffled = np.stack([loss(arm) for arm in SHUFFLES], axis=1)
    # 只换可匹配的上样量、只重排同一批样本，两组保留原重训的开发集 NRMSE。
    dose, order = data[prefix + "dose"], data[prefix + "order"]
    for label, subset in [("原训练", [0]), ("两次追加训练", [1, 2]), ("三次合计", [0, 1, 2])]:
        base = baseline[subset]
        changed = shuffled[subset]
        ref = np.sqrt(base.mean(axis=-1))[:, None]
        scores = np.sqrt(changed.mean(axis=-1))
        # 用平方差公式将整体 NRMSE 的差值按开发行拆开，两部分之和等于总差。
        contribution = (changed - base[:, None, :]) / (scores + ref)[:, :, None]
        yield {
            "起始记录数": budget, "训练范围": label,
            "IVR误差（NRMSE）": ref.mean(),
            "未打乱特征的误差": np.sqrt(true_features[subset].mean(axis=-1)).mean(),
            "置换后误差": scores.mean(), "置换减IVR": (scores - ref).mean(),
            "只换上样量减IVR": (dose[subset] - ref).mean(), "只重排减IVR": (order[subset] - ref).mean(),
            "弱洗脱区记录占比": weak.mean(),
            "弱洗脱区占IVR平方误差比例": (base[:, weak].sum(axis=1) / base.sum(axis=1)).mean(),
            "弱洗脱区贡献": contribution[:, :, weak].sum(axis=-1).mean() / len(weak),
            **dict(zip(SHUFFLES, (scores - ref).mean(axis=0))),
        }


def mass_pairs(ids, rows):
    """同一背景下，只改变样品体积和对应质量。每对实验只数一次。"""
    groups = defaultdict(list)
    for i, sid in enumerate(ids):
        fixed, mass = rows[sid]
        groups[fixed].append((i, mass))
    for (background, _, _), group in groups.items():
        for (i, a), (j, b) in combinations(group, 2):
            if a != b:
                yield i, j, background


def trajectory(data, seed, rows, truth):
    dev_pairs = list(mass_pairs(data[f"{seed}_dev"], rows))
    i, j, backgrounds = zip(*dev_pairs)
    counts = Counter(backgrounds)
    weights = [1 / counts[bg] for bg in backgrounds]

    def amplitude(values):
        # 先平均同一背景的配对，再平均不同背景，避免多档上样量的分子权重过大。
        changes = np.abs(values[list(j)] - values[list(i)])
        return np.average(changes, weights=weights, axis=0)

    measured = amplitude(truth)
    for arm in ("IVR", "Astra", "Sol"):
        order = data[f"{seed}_{arm}_rows"]
        # 后一条实验出现时，才算形成一对。前 333 条是三种方法共有的起点。
        new = np.zeros(1 + (len(order) - 333) // 32, dtype=int)
        for _, end, _ in mass_pairs(order, rows):
            new[max(0, 1 + (end - 333) // 32)] += 1
        for step, count in enumerate(new.cumsum()):
            key = f"{seed}_{arm}_round{step}"
            response = amplitude(data[key].astype(float)) / measured if key in data else (None, None)
            yield {
                "选样方法": arm, "批次": step, "每组记录数": 333 + 32 * step,
                "五组合计对数": count, "比初始新增对数": count - new[0],
                "V1预测变化幅度占实测比例": response[0], "V2预测变化幅度占实测比例": response[1],
            }


def main():
    controls, paths = [], []
    with np.load(HERE / "predictions.npz") as data:
        rows, labels = read_rows({sid for seed in SEEDS for sid in data[f"{seed}_dev"]})
        for seed in SEEDS:
            ids = data[f"{seed}_dev"]
            truth = np.array([labels[sid] for sid in ids], dtype=np.float32).astype(float)
            weak = np.array([rows[sid][0][1] >= 10 for sid in ids])
            for budget in (333, 653):
                controls.extend(compare(data, seed, budget, truth, weak))
            paths.extend(trajectory(data, seed, rows, truth))

    summary = pd.DataFrame(controls).groupby(["起始记录数", "训练范围"], sort=False).mean()
    summary.insert(4, "九份中优于IVR的份数", (summary[SHUFFLES] < 0).sum(axis=1))
    totals = pd.DataFrame(paths).groupby(["批次", "每组记录数", "选样方法"]).agg({
        "五组合计对数": "sum", "比初始新增对数": "sum",
        "V1预测变化幅度占实测比例": "mean", "V2预测变化幅度占实测比例": "mean",
    })
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary.drop(columns=SHUFFLES).to_csv(RESULTS / "置换与弱洗脱.csv", float_format="%.6f")
    totals.to_csv(RESULTS / "上样量配对.csv", float_format="%.6f")


if __name__ == "__main__":
    main()
