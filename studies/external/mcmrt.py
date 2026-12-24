"""按未见母体或骨架分五折，比较两种目标条件下的保留时间。数据来自 doi.org/10.57760/sciencedb.15823。"""
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "结果/外部对照"
TARGETS = [13, 22]


def folds(keys, seed):
    # 先随机打破并列，再把较大的组放入目前最小的折。
    names, counts = np.unique(keys, return_counts=True)
    sizes = dict(zip(names, counts))
    groups = np.empty(len(keys), dtype=int)
    totals = np.zeros(5)
    for name in sorted(np.random.default_rng(seed).permutation(names), key=lambda x: -sizes[x]):
        fold = totals.argmin()
        groups[keys == name] = fold
        totals[fold] += sizes[name]
    for fold in range(5):
        yield np.flatnonzero(groups != fold), np.flatnonzero(groups == fold)


def predict(times, info, kernel, seed, by_scaffold):
    y = times[TARGETS].to_numpy()
    parents = info.parent.to_numpy()
    keys = np.where(info.scaffold != "", info.scaffold, parents) if by_scaffold else parents
    rows = []
    for train, test in folds(keys, seed):
        assert not set(parents[train]) & set(parents[test])
        # 用训练分子的指纹相似度做核岭回归，或用它预测线性换算的残差。
        w = np.linalg.solve(kernel[np.ix_(train, train)] + 0.1 * np.eye(len(train)),
                            kernel[np.ix_(train, test)]).T
        w = w - w.mean(axis=1, keepdims=True) + 1 / len(train)
        estimates = {"只用结构": w @ y[train]}
        for methods in ([6], [6, 19]):
            x = np.column_stack([np.ones(len(times)), times[methods].to_numpy()])
            fit = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
            label = "参考" + "和".join(f"{m:02d}" for m in methods) + "线性换算"
            estimates[label] = x[test] @ fit
            estimates[label + "后按结构纠偏"] = x[test] @ fit + w @ (y[train] - x[train] @ fit)
        for method, estimate in estimates.items():
            errors = pd.DataFrame(np.abs(estimate - y[test]), columns=TARGETS)
            rows.append(errors.assign(method=method, parent=parents[test]))
    # 同一母体如有多个编号，先取均值，保证一个母体只占一份权重。
    scores = pd.concat(rows).groupby(["method", "parent"], sort=False)[TARGETS].mean()
    assert scores.groupby(level=0).size().eq(328).all()
    table = scores.groupby(level=0, sort=False).mean()
    table["平均 MAE（分钟）"] = table.mean(axis=1)
    return table.reset_index().assign(分组="骨架" if by_scaffold else "母体", 划分=seed)


def main():
    df = pd.read_csv(HERE / "mcmrt.csv.gz", keep_default_na=False)
    times = df.pivot(index="id", columns="method", values="rt").dropna()
    info = df.drop_duplicates("id").set_index("id").loc[times.index]
    assert times.shape == (330, 30) and info.parent.nunique() == 328
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fp = np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(x)) for x in info.smiles], float)
    overlap = fp @ fp.T
    kernel = overlap / (overlap.diagonal()[:, None] + overlap.diagonal()[None, :] - overlap)
    with threadpool_limits(1):
        comparisons = [predict(times, info, kernel, seed, scaffold)
                       for seed, scaffold in [(157, False), (887, False), (2357, False), (157, True)]]
    result = pd.concat(comparisons)[["分组", "划分", "method", 13, 22, "平均 MAE（分钟）"]]
    result = result.rename(columns={"method": "预测方法", 13: "方法13 MAE（分钟）", 22: "方法22 MAE（分钟）"})
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "MCMRT保留时间.csv", index=False, encoding="utf-8-sig", float_format="%.9f")


if __name__ == "__main__":
    main()
