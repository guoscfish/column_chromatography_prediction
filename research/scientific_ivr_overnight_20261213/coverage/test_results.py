"""Cross-check all four arms and the fixed post-hoc tail group."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import unittest

from research.scientific_ivr_overnight_20261213.coverage import summarize as stats


def table(name):
    with Path(__file__).with_name(name+".csv").open() as stream:
        return list(csv.DictReader(stream))


class ResultsTest(unittest.TestCase):
    def test_paired(self):
        rows = table("paired")
        self.assertEqual(len(rows),25)
        for row in rows:
            self.assertAlmostEqual(float(row["difference_in_differences"]),
                                   float(row["Sprime_minus_S"])-float(row["Nprime_minus_N"]))
            self.assertAlmostEqual(float(row["difference_in_differences"]),
                                   float(row["Sprime_minus_Nprime"])-float(row["S_minus_N"]))

    def test_leave_one(self):
        rows = table("paired")
        checks = table("leave_one_out")
        self.assertEqual(len(checks),125)
        for r in checks:
            values = [float(s[r["contrast"]]) for s in rows if r["metric"]==s["metric"] and r["omit"]!=s["seed"]]
            self.assertEqual(len(values),4)
            self.assertAlmostEqual(mean(values),float(r["mean"]))

    def test_sse_groups(self):
        rows = table("development")
        for seed in stats.SEEDS:
            group = {r["group"]:r for r in rows if int(r["seed"])==seed}
            self.assertEqual(int(group["all"]["n"]),416)
            self.assertEqual(int(group["tail"]["n"]),42)
            for x in stats.ARMS:
                total = float(group["all"][x])
                self.assertAlmostEqual(total,sum(float(group[k][x]) for k in ("S_only","N_only","both","neither")))
                self.assertAlmostEqual(total,sum(float(group[k][x]) for k in ("tail_S_only","other_than_tail_S_only")))
            if seed==6101:
                self.assertEqual(int(group["tail_S_only"]["n"]),11)
                self.assertAlmostEqual(float(group["tail_S_only"]["N_minus_S"]),140.00276143551494)

    def test_original_metrics_match(self):
        today = {(r["seed"],r["arm"]):r for r in table("metrics")}
        path = stats.HERE.parents[1]/"scientific_ivr_complementarity_20261212/mechanism/aggregates/metrics.csv"
        with path.open() as stream:
            historical = list(csv.DictReader(stream))
        self.assertEqual(len(historical),15)
        for row in historical:
            for metric in stats.SUMMARY:
                self.assertAlmostEqual(float(row[metric]),float(today[row["seed"],row["arm"]][metric]),places=7)

    def test_local_hardware_and_decisions(self):
        result = json.loads((stats.HERE/"verified.json").read_bytes())
        contract = stats.HERE/"training/contract.json"
        self.assertEqual(result["source"],json.loads(contract.read_bytes()))
        contract_sha = sha256(contract.read_bytes()).hexdigest()
        audits = {r["seed"]:r for r in result["results"]}
        log = (stats.HERE/"train_01.log").read_text().splitlines()
        for row in table("replay"):
            seed, arm = int(row["seed"]), row["arm"]
            folder = stats.HERE/f"training/seed_{seed}"/arm
            receipt = (folder/"result.json").read_bytes()
            intent = json.loads((folder/"intent.json").read_bytes())
            self.assertEqual(audits[seed]["receipts"][arm+"prime"],json.loads(receipt))
            self.assertEqual(intent["contract_sha256"],contract_sha)
            self.assertEqual(intent["decision_sha256"],row["decision_sha256"])
            self.assertIn(f"PASS {seed} {arm} {sha256(receipt).hexdigest()}",log)

    def test_seals(self):
        costs = table("cost")
        self.assertEqual(len(costs),10)
        self.assertEqual(len({r["fit_sha256"] for r in costs}),10)
        self.assertEqual(len({r["decision_sha256"] for r in costs}),10)
        for r in costs:
            self.assertEqual((r["new_gradient_banks"], r["api_requests"], r["test_truth_access_count"]),("0","0","0"))


if __name__=="__main__":
    unittest.main()
