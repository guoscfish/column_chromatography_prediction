"""逐个样品选备选条件，最多能比全体用同一较好备选多改善多少？

room 允许事后知道每个样品的结果。score_only_room 要求首项读数相同的样品选同一备选。
A1、A3 计算最多能多覆盖的样品数，A2 计算平均 |log α| 最多能提升多少。
"""
import csv
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(file):
    with (HERE.parent / file).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write(file, rows):
    with (HERE / file).open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def coverage(name, rows, fields, threshold):
    n = len(rows)
    groups = []

    def hit(row, key):
        return int(float(row[key]) >= threshold)

    for first in fields:
        failed = [row for row in rows if not hit(row, first)]
        for left, right in combinations((key for key in fields if key != first), 2):
            counts = Counter((hit(row, left), hit(row, right)) for row in failed)
            # 全体用同一个备选，至少漏掉只在另一边达标的样品。
            room = min(counts[1, 0], counts[0, 1])
            oracle = n - counts[0, 0]
            fixed = oracle - room
            by_score = defaultdict(lambda: [0, 0])
            for row in failed:
                for i, key in enumerate([left, right]):
                    by_score[float(row[first])][i] += hit(row, key)
            exact = n - len(failed) + sum(max(v) for v in by_score.values())
            assert fixed <= exact <= oracle
            if name == "A3":
                assert fixed == exact  # 未达标的首项记录都是 0。
            groups.append(dict(
                first=first, left=left, right=right, N=n, failed=len(failed),
                left_only=counts[1, 0], right_only=counts[0, 1], both=counts[1, 1], neither=counts[0, 0],
                best_fixed=fixed, oracle=oracle, room=room, score_only_oracle=exact, score_only_room=exact-fixed,
            ))
    assert len(groups) == len(fields) * math.comb(len(fields) - 1, 2)
    write(name + "_all.csv", groups)
    print(f"{name} 共 {len(groups)} 组。逐样品改选也无法多覆盖的有 {sum(x['room'] == 0 for x in groups)} 组，"
          f"只按首项分数改选时有 {sum(x['score_only_room'] == 0 for x in groups)} 组。")


def selectivity(rows):
    fields = list(rows[0])[1:]
    complete = [row for row in rows if all(row[key] for key in fields)]
    n = len(complete)
    assert n == 34
    scores = [{key: abs(math.log(float(row[key]))) for key in fields} for row in complete]
    groups = []

    def room(differences):
        return min(sum(max(x, 0) for x in differences), sum(max(-x, 0) for x in differences))

    for first in fields:
        for left, right in combinations((key for key in fields if key != first), 2):
            deltas = [max(s[first], s[left]) - max(s[first], s[right]) for s in scores]
            # 首项 α 一样的样品必须走同一条路，由此失去一部分改善空间。
            by_value = defaultdict(list)
            for row, delta in zip(complete, deltas):
                by_value[float(row[first])].append(delta)
            loss = sum(room(v) for v in by_value.values())
            best = room(deltas)
            regret = [[max(s.values()) - max(s[first], s[k]) for s in scores] for k in (left, right)]
            fixed = min(map(sum, regret)) / n
            ideal = sum(min(pair) for pair in zip(*regret)) / n
            assert abs(fixed - ideal - best / n) < 1e-10 and 0 <= loss <= best + 1e-9
            groups.append(dict(
                first=first, left=left, right=right, N=n,
                left_better=sum(x > 1e-12 for x in deltas), right_better=sum(x < -1e-12 for x in deltas),
                fixed_regret=fixed, ideal_regret=ideal, room=best / n, score_only_room=max(0, best-loss) / n,
            ))
    assert len(groups) == 660
    write("A2_all.csv", groups)
    print(f"A2 共 {len(groups)} 组，按 {n} 个记录完整的样品计算选择性。")


def main():
    a1 = read("results/A1_matrix.csv")
    a3 = read("A3/overlap.csv")
    systems = [c + s for c in ["C1", "C2", "C3", "C4", "C5", "A1", "A3"] for s in "am"]
    assert len(a1) == 76 and len(a3) == 56
    coverage("A1", a1, list(a1[0])[1:], 1.3)
    selectivity(read("results/A2_alpha_SI_matrix.csv"))
    coverage("A3", a3, systems, 1)

    zero = [x for x in a3 if x["A1"] == "True" and x["first_state"] == "zero"]
    assert len(zero) == 31 and not any(float(x["oracle"]) for x in zero)
    other = [dict(system=s, N=len(zero), covered=sum(int(x[s]) for x in zero))
             for s in systems if not s.startswith("C1")]
    write("overlap_other.csv", other)
    print(f"首针零分的 {len(zero)} 种重叠样品中，其他固定相有过达标记录的有 "
          f"{sum(int(x['other_csp']) for x in zero)} 种，单个体系最多 {max(x['covered'] for x in other)} 种。")


if __name__ == "__main__":
    main()
