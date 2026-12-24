"""比较两种手性体系的覆盖率。表 S1 每格取多档配比的最高 Rs，不能换算成针数。

数据来自 Sagrado 等 (2024)，doi:10.1021/acs.analchem.4c02656，表 S1。
体系的前两位为固定相，a、m 分别代表乙腈、甲醇。1 表示最高 Rs ≥ 1.5。
"""
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse.csgraph import connected_components
from scipy.special import comb

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
SYSTEMS = "C1a C2a C3a C4a C5a C1m C2m C3m C4m C5m A1a A3a A1m A3m".split()
OTHER = [s for s in SYSTEMS if not s.startswith("C1")]


def split(samples, seed, scheme):
    """把相似结构放在同一折。额外比较要求骨架也不重叠时的结果。"""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    x = np.array([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in samples.smiles], float)
    gram = x @ x.T
    sim = gram / (np.diag(gram)[None, :] + np.diag(gram)[:, None] - gram)
    edges = sim >= 0.65
    if scheme == "scaffold":
        scaffold = samples.scaffold.to_numpy()
        edges |= (scaffold[:, None] == scaffold[None, :]) & (scaffold[:, None] != "")
    _, group = connected_components(edges, directed=False)
    order = np.random.default_rng(seed).permutation(np.unique(group))
    folds = np.full(len(samples), -1)
    sizes = np.zeros(5)
    for key in sorted(order, key=lambda k: -(group == k).sum()):
        j = np.argmin(sizes)
        folds[group == key] = j
        sizes[j] += (group == key).sum()
    return sim, group, folds


def run(samples, seed, scheme):
    samples = samples.reset_index(drop=True)
    sim, group, folds = split(samples, seed, scheme)
    y = samples[SYSTEMS].to_numpy()
    pairs = np.array(list(permutations(range(len(SYSTEMS)), 2)))
    rows = []
    for fold in range(5):
        train, test = np.where(folds != fold)[0], np.where(folds == fold)[0]
        assert len(test) and not set(group[train]) & set(group[test])
        # 首行让训练样品等权，后续每行按测试样品与训练样品的结构相似度赋权。
        weights = np.ones((1 + len(test), len(train)))
        weights[1:] += 25 * sim[np.ix_(test, train)] ** 3
        one = weights @ y[train]
        two = weights @ np.maximum(y[train][:, pairs[:, 0]], y[train][:, pairs[:, 1]])

        def best(i, first=None):
            eligible = range(len(pairs)) if first is None else np.flatnonzero(pairs[:, 0] == first)
            return pairs[max(eligible, key=lambda k: (two[i, k], one[i, pairs[k, 0]]))]

        greedy = best(0, np.argmax(one[0]))
        fixed = best(0)
        for i, ix in enumerate(test):
            for method, (u, v) in [("greedy", greedy), ("pair", fixed), ("structure", best(i + 1))]:
                first = int(y[ix, u])
                rows.append(dict(
                    seed=seed, scheme=scheme, name=samples.name[ix], parent=samples.parent[ix],
                    fold=fold, group=int(group[ix]), method=method, first=SYSTEMS[u], backup=SYSTEMS[v],
                    second_selected=None if first else SYSTEMS[v], first_hit=first,
                    hit2=first or int(y[ix, v]), attempts=2 - first,
                ))

    # 全部体系只用于事后比较，以及计算随机选两种体系的平均覆盖率。
    n = len(SYSTEMS)
    limits = pd.DataFrame(dict(name=samples.name, oracle=y.max(1), random1=y.mean(1),
                               random2=1 - comb(n - y.sum(1), 2) / comb(n, 2)))
    return pd.DataFrame(rows).merge(limits, on="name", validate="many_to_one")


def overlap(samples):
    structures = pd.read_csv(RESULTS / "structure_keys.csv")
    subjects = pd.read_csv(RESULTS / "A1_subjects.csv")
    shared = samples.merge(
        structures[["name", "parent", "A1", "A2", "A2complete"]].rename(columns={"name": "name12"}),
        on="parent", how="left", validate="one_to_one",
    )
    shared = shared.merge(
        subjects[["name", "first_state", "first", "observed", "oracle", "feedback_score"]]
        .rename(columns={"name": "name12"}), on="name12", how="left", validate="many_to_one",
    )
    shared["any_A3"] = shared[SYSTEMS].max(axis=1)
    shared["other_csp"] = shared[OTHER].max(axis=1)
    shared.to_csv(HERE / "overlap.csv", index=False)
    zero = shared[shared.first_state == "zero"]
    print(f"与 A1 重叠 {shared.A1.sum()} 种，其中按结构选的首针得零分 {len(zero)} 种。")
    print(f"本柱九档 EES 达标 {int(zero.oracle.sum())} 种。其他固定相的历史记录中，"
          f"至少一个体系达标 {zero.other_csp.sum()} 种，单个体系最多 {zero[OTHER].sum().max()} 种。")


def main():
    samples = pd.read_csv(HERE / "A3.csv")
    assert samples.parent.nunique() == len(samples) == 56
    assert samples[SYSTEMS].isin([0, 1]).all().all()
    trials = [run(samples, seed, "basic") for seed in (157, 887, 2357)]
    trials.append(run(samples, 157, "scaffold"))
    # 去掉 Cinildipine 和 Etopropazine 两处按拼写修订的名称，单独检查。
    trials.append(run(samples[samples.name == samples.original], 157, "noAlias"))
    actions = pd.concat(trials, ignore_index=True)
    actions.to_csv(HERE / "actions.csv", index=False)
    metrics = ["first_hit", "hit2", "attempts", "oracle", "random1", "random2"]
    summary = actions.groupby(["scheme", "seed", "method"])[metrics].mean()
    summary.to_csv(HERE / "summary.csv")
    primary = actions.query("scheme == 'basic' and seed == 157")
    print(primary.groupby("method")[["first_hit", "hit2", "oracle"]].sum())
    overlap(samples)


if __name__ == "__main__":
    main()
