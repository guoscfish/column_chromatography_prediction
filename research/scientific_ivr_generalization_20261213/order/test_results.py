import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
import unittest

from research.scientific_ivr_generalization_20261213.order import summarize as stats


HERE = Path(__file__).parent
OLD = HERE.parents[1]/"scientific_ivr_overnight_20261213/coverage"


def rows(name,root=HERE):
    with (root/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


class OrderResultsTest(unittest.TestCase):
    def test_origins(self):
        historical = {(r["seed"],r["arm"]):r for r in rows("metrics",OLD)}
        current = rows("metrics")
        self.assertEqual(len(current),45)
        for r in current:
            if r["order"]=="ascending":
                continue
            orig = historical[r["seed"],r["arm"]]
            for k in stats.METRICS:
                self.assertAlmostEqual(float(r[k]),float(orig[k]),places=8)

    def test_paired(self):
        table = rows("paired")
        self.assertEqual(len(table),25)
        for r in table:
            for a,b in stats.CONTRASTS:
                for kind in ("original","ascending","shift"):
                    self.assertAlmostEqual(float(r[f"{kind}_{a}_minus_{b}"]),
                                           float(r[f"{kind}_{a}"])-float(r[f"{kind}_{b}"]))
            for a in stats.ARMS:
                self.assertAlmostEqual(float(r[f"shift_{a}"]),
                                       float(r[f"ascending_{a}"])-float(r[f"original_{a}"]))

    def test_seed_statistics(self):
        table = rows("paired")
        for filename,n in (("contrasts",80),("leave_one_out",400)):
            stats_rows = rows(filename)
            self.assertEqual(len(stats_rows),n)
            for r in stats_rows:
                values = {p["seed"]:float(p[r["contrast"]]) for p in table
                          if p["metric"]==r["metric"] and p["seed"]!=r.get("omit")}
                self.assertEqual(len(values),4 if "omit" in r else 5)
                self.assertAlmostEqual(float(r["mean"]),mean(values.values()))
                self.assertAlmostEqual(float(r["median"]),median(values.values()))
                higher = r["metric"].endswith("_r2")
                worst = (min if higher else max)(values.values())
                self.assertEqual(int(r["negative"]),sum(v<0 for v in values.values()))
                self.assertAlmostEqual(float(r["worst_delta"]),worst)
                self.assertAlmostEqual(values[r["worst_seed"]],worst)
                self.assertAlmostEqual(float(r["worst_degradation"]),max(0,-worst if higher else worst))

    def test_verification(self):
        manifest = rows("replay")
        self.assertEqual(len(manifest),20)
        self.assertEqual(len({r["new_L365_sha256"] for r in manifest}),20)
        self.assertTrue(all(r["new_L365_sha256"]!=r["old_L365_sha256"] and 0<int(r["moved"])<=32
                            for r in manifest))
        self.assertEqual(stats.read("resolved.json")["eligible"],0)
        self.assertEqual(len(stats.read("resolved.json")["reasons"]),len(stats.read("dedup.json")["matches"]))
        contract = stats.read("training/contract.json")
        self.assertEqual(contract["programs"]["CONTRACT.md"],stats.digest("CONTRACT.md"))
        for name in ("train.py","replay.py","design.py"):
            self.assertEqual(contract["programs"][name],stats.digest(name))
        self.assertEqual(contract["adapter"],sha256((OLD/"train.py").read_bytes()).hexdigest())
        self.assertEqual(stats.read("resolved.json")["program_sha256"],stats.digest("resolve.py"))
        self.assertEqual(stats.read("training/pilot.json"),
                         {a:stats.digest(f"training/seed_157/{a}/result.json") for a in stats.ARMS})

    def test_second_archive(self):
        result=stats.read("idt.json")
        self.assertFalse(result["same_ascending"])
        self.assertFalse(result["errors"])
        self.assertEqual(result["same_original"],result["same_set"])

    def test_trajectory_metadata(self):
        history = rows("training_history")
        self.assertEqual(len(history),20)
        for seed in stats.SEEDS:
            group = [r for r in history if int(r["seed"])==seed]
            self.assertEqual(len(group),4)
            self.assertEqual(len({r["initialization_hash"] for r in group}),1)
            for r in group:
                self.assertEqual(int(r["training_seed"]),seed+3000017)
                self.assertNotEqual(r["original_fit_contract_hash"],r["ascending_fit_contract_hash"])
                for k in stats.ORDERS:
                    self.assertEqual(int(r[k+"_epochs_run"]),min(int(r[k+"_best_epoch"])+100,1000))

    def test_development(self):
        old = {(r["seed"],r["group"]):r for r in rows("development",OLD)}
        all_rows = rows("development")
        self.assertEqual(len(all_rows),15)
        for seed in stats.SEEDS:
            group = {r["group"]:r for r in all_rows if int(r["seed"])==seed}
            self.assertEqual(int(group["all"]["n"]),416)
            if seed==6101:
                self.assertEqual(int(group["tail_S_only"]["n"]),11)
            for a in stats.ARMS:
                for o in stats.ORDERS:
                    k = f"{o}_{a}"
                    self.assertAlmostEqual(float(group["all"][k]),
                              float(group["tail_S_only"][k])+float(group["other_than_tail_S_only"][k]))
                for k,r in group.items():
                    self.assertAlmostEqual(float(r[f"original_{a}"]),float(old[str(seed),k][a]))

    def test_resource_totals(self):
        log = (HERE/"train_01.log").read_text()
        self.assertLess(log.index("PILOT PASS 157"),log.index("PASS 887 S "))
        costs = rows("cost")
        ledger = stats.read("cost.json")
        self.assertEqual(len(costs),20)
        self.assertEqual(len({r["fit_sha256"] for r in costs}),20)
        for k in ("api_requests","test_truth_access_count","new_gradient_banks"):
            self.assertEqual(int(ledger[k]),0)
            self.assertTrue(all(r[k]=="0" for r in costs))
        for k in ("training_seconds","fit_seconds","selection_seconds"):
            self.assertAlmostEqual(sum(float(r[k]) for r in costs),ledger[k])
        self.assertLess(ledger["training_seconds"],ledger["fit_seconds"])
        self.assertLess(ledger["fit_seconds"],ledger["GPU_lease_seconds"])


if __name__=="__main__":
    unittest.main()
