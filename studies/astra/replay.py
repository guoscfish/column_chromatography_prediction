"""从 Astra 选中的实验和当时已有的对照，按原定条件重新判断每条假设。"""

import csv
import operator
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "结果" / "Astra选样" / "假设检验.csv"
OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def difference(a, b):
    return a[0] - b[0], a[1] - b[1]


def measure(mode, values, prediction):
    a = values[0]
    if mode == "实测":
        return a
    if mode == "实减预":
        return difference(a, prediction)
    if mode == "预减实":
        return difference(prediction, a)
    b = values[1]
    if mode == "差":
        return difference(a, b)
    if mode == "比例":
        return a[0] / b[0], a[1] / b[1]
    if mode == "近端":
        return tuple(abs(x - z) - abs(x - y) for x, y, z in zip(*values))
    if mode == "衰减":
        x, y, z, w = (row[0] for row in values)
        return x - y, (z - w) - (x - y)
    if mode == "展宽":
        start, end = difference(a, b)
        return start, start - end
    if mode == "末端":
        return a[1] - b[1], a[1] - prediction[1]
    raise ValueError(mode)


def matches(rule, x, pair, scale):
    if rule == "*":
        return True
    if rule == "V1>V2":
        return pair[0] > pair[1]
    if rule == "标准化":
        return abs(pair[0]) / scale[0] > abs(pair[1]) / scale[1]
    if ".." in rule:
        lo, hi = map(float, rule.split(".."))
        return lo <= x <= hi
    absolute, op, limit = re.fullmatch(r"(abs)?(>=|<=|<|>)(-?[0-9.]+)", rule).groups()
    return OPS[op](abs(x) if absolute else x, float(limit))


def evaluate(test, picks):
    # O 是选样前已知的实测对照。C 在下一轮揭晓，误差用该次测量前保存的预测。
    values, selected = [], []
    for entry in test["visible"].split():
        code, initial = entry.split("=")
        if code.startswith("O-"):
            values.append(tuple(map(float, initial.split("/"))))
        else:
            pick = picks[test["seed"], test["r"], code]
            values.append((float(pick["V1"]), float(pick["V2"])))
            selected.append(pick)
    # 误差判据只涉及首个候选，同一批的尺度相同。
    first = selected[0]
    prediction = float(first["hist1"]), float(first["hist2"])
    scale = float(first["sig1"]), float(first["sig2"])
    pair = measure(test["mode"], values, prediction)
    return all(matches(rule, x, pair, scale) for rule, x in zip(test["rule"].split(","), pair, strict=True))


def results():
    picks = {(p["seed"], p["r"], p["C"]): p for p in read("picks.csv")}
    tests = defaultdict(list)
    for t in read("tests.csv"):
        tests[t["seed"], t["H"]].append(t)
    for c in read("claims.csv"):
        parts = tests[c["seed"], c["H"]]
        if len(parts) != int(c["total"]):
            raise ValueError(f"检验项数与假设不符 {c['seed']} {c['H']}")
        names = dict.fromkeys(picks[c["seed"], c["r"], code]["name"] for code in c["selected"].split())
        passed, verdict = "", "未执行"
        if c["need"]:
            passed = sum(evaluate(t, picks) for t in parts)
            verdict = "达到" if passed >= int(c["need"]) else "未达到"
        earlier = "待反馈" if c["r"] == "9" and c["need"] else verdict
        yield [c["seed"], c["r"], c["H"], c["interpretation"], earlier, verdict,
               passed, c["need"], len(parts), "、".join(names), c["selected"], c["family"]]


if __name__ == "__main__":
    rows = list(results())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["数据划分", "提出轮次", "假设编号", "假设", "r9 选样时", "末批实测后",
                         "达标项数", "最少需要", "计划检验项数", "入选分子", "候选编号", "类别"])
        writer.writerows(rows)
    print("，".join(f"{verdict} {n} 条" for verdict, n in Counter(row[5] for row in rows).items()))
