"""用 ODH 已有预测和已知实测值，复算陌生母体的保留体积误差。原数据见 doi.org/10.1038/s41467-023-38853-3。"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "结果/外部对照"
METHODS = {"random": "随机", "raw_gradient_lcmd": "LCMD"}
MODELS = {"QGeoGNN": "QGeoGNN", "L0mean": "固定初始均值", "mean": "更新均值",
          "L0median": "固定初始中位数", "median": "更新中位数",
          "ipa_mean": "按配比取近邻均值", "ipa_median": "按配比取近邻中位数"}


def compare(groups, predictions, picks):
    for seed, group in groups.groupby("seed"):
        cohort = group.set_index("odh_row")
        assert cohort.index.is_unique and len(cohort) == cohort.parent.nunique() == 1808
        parts = cohort.role.replace({"L0": "train", "U0": "train"})
        assert parts.groupby(cohort.Literature).nunique().max() == 1
        initial = cohort.loc[cohort.role == "L0", "initial_ml"]
        assert len(initial) == cohort.initial_ml.count() == 333
        pool = set(cohort.index[cohort.role == "U0"])
        test = cohort.index[cohort.role == "outer"]
        scale = initial.std(ddof=0)
        for method in METHODS:
            labels = initial.copy()
            selected = picks[(picks.seed == seed) & (picks.method == method)]
            saved = predictions[(predictions.seed == seed) & (predictions.method == method)]
            for step, budget in enumerate([333, 365, 397, 429]):
                if step:
                    batch = selected[selected["round"] == step].set_index("odh_row")
                    assert batch.index.is_unique and len(batch) == 32 and set(batch.index) <= pool - set(labels.index)
                    labels = pd.concat([labels, batch.rtv_revealed])
                assert len(labels) == budget
                pred = saved[saved.budget == budget].set_index("row")
                assert pred.index.is_unique and set(pred.index) == set(test)
                y = pred.loc[test, "rtv"].to_numpy()
                # 比较异丙醇比例最接近的 32 条，并保留边界上所有并列记录。
                distance = np.abs(cohort.loc[test, "ipa"].to_numpy()[:, None] -
                                  cohort.loc[labels.index, "ipa"].to_numpy()).round(8)
                near = distance <= np.partition(distance, 31, axis=1)[:, 31, None]
                local = np.where(near, labels.to_numpy(), np.nan)
                estimates = {"QGeoGNN": pred.loc[test, "yhat"].to_numpy(),
                             "L0mean": initial.mean(), "L0median": initial.median(),
                             "mean": labels.mean(), "median": labels.median(),
                             "ipa_mean": np.nanmean(local, axis=1), "ipa_median": np.nanmedian(local, axis=1)}
                for model, value in estimates.items():
                    error = value - y
                    rmse = np.sqrt(np.mean(error**2))
                    yield seed, method, model, budget, rmse / scale, rmse, np.mean(np.abs(error))


def main():
    groups, predictions, picks = [pd.read_csv(HERE / f"odh_{key}.csv.gz")
                                  for key in ("groups", "predictions", "picks")]
    assert predictions.groupby(["seed", "row"]).rtv.nunique().eq(1).all()
    data = pd.DataFrame(compare(groups, predictions, picks),
                        columns=["划分", "选样", "预测方法", "已测", "NRMSE", "终点 RMSE（mL）", "终点 MAE（mL）"])
    keys = ["划分", "选样", "预测方法"]
    table = data.pivot(index=keys, columns="已测", values="NRMSE")
    assert table.shape == (70, 4) and table.notna().all().all()
    table["过程平均 NRMSE"] = (table[333] + 2 * table[365] + 2 * table[397] + table[429]) / 6
    result = table.join(data[data["已测"] == 429].set_index(keys).iloc[:, -2:]).reset_index()
    result = result.replace({"选样": METHODS, "预测方法": MODELS})
    result = result.rename(columns={n: f"{n}条 NRMSE" for n in [333, 365, 397, 429]})
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "ODH保留体积.csv", index=False, encoding="utf-8-sig", float_format="%.9f")


if __name__ == "__main__":
    main()
