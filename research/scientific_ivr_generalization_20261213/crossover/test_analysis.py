import csv
from statistics import mean,median
import unittest

from research.scientific_ivr_generalization_20261213.crossover import analysis as a


def rows(name):
    with (a.HERE/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


class HistoryTest(unittest.TestCase):
    def test_matching(self):
        known=a.pairs({},historical_only=True)
        self.assertEqual(len(known),20)
        self.assertEqual({r["start"] for r in known},{333,365,429,525})
        for r in known:
            self.assertEqual(len(r["S_batch"]),64)
            self.assertEqual(len(r["N_batch"]),64)
            self.assertEqual(r["new_fit"],0)
            self.assertEqual(r["endpoint"]-r["start"],32)
            if r["start"]==525 and r["seed"]==2357:
                self.assertIn("a_recovery_2357",r["source"])

    def test_known_first_batch(self):
        known=a.pairs({},historical_only=True)
        expected={157:0.0024455045260408648,887:-0.0027942851897778676,2357:0.03989361261750213,
                  6101:0.2911555875344539,12203:-0.018143681947317192}
        for r in known:
            if r["start"]==333:
                self.assertAlmostEqual(r["N_minus_S_"+a.NRMSE],expected[r["seed"]],places=9)
        self.assertEqual(a.summary(known,333,a.NRMSE,None)["N_wins"],2)


class ResultsTest(unittest.TestCase):
    def test_stages(self):
        table=rows("paired")
        self.assertEqual(len(table),25)
        self.assertEqual({(int(r["start"]),int(r["seed"])) for r in table},
                         {(b,s) for b in a.STAGES for s in a.SEEDS})
        self.assertEqual(rows("L397"),[r for r in table if r["start"]=="397"])
        for r in table:
            self.assertEqual(int(r["new_fit"]),int(r["start"]=="397"))
            self.assertEqual(len(r["S_batch"]),64)
            self.assertEqual(len(r["N_batch"]),64)
            self.assertAlmostEqual(float(r["relative_N_minus_S"]),
                                  float(r["N_"+a.NRMSE])/float(r["S_"+a.NRMSE])-1)
            for k in a.METRICS:
                self.assertAlmostEqual(float(r["N_minus_S_"+k]),float(r["N_"+k])-float(r["S_"+k]))

    def test_statistics(self):
        table=rows("paired")
        for filename,n in (("summary",30),("leave_one_out",150)):
            sub=rows(filename)
            self.assertEqual(len(sub),n)
            for r in sub:
                k=r["metric"]
                name=k if k=="relative_N_minus_S" else "N_minus_S_"+k
                v={x["seed"]:float(x[name]) for x in table if x["start"]==r["start"] and x["seed"]!=r["omit"]}
                self.assertEqual(len(v),int(r["n"]))
                self.assertEqual(int(r["n"]),5-int(bool(r["omit"])))
                self.assertAlmostEqual(float(r["mean_difference"]),mean(v.values()))
                self.assertAlmostEqual(float(r["median_difference"]),median(v.values()))
                high=k.endswith("_r2")
                self.assertEqual(int(r["N_wins"]),sum((x>0 if high else x<0) for x in v.values()))
                worst=(min if high else max)(v.values())
                self.assertAlmostEqual(float(r["worst_degradation"]),max(0,-worst if high else worst))
                self.assertAlmostEqual(v[r["worst_seed"]],worst)

    def test_receipts_and_pilot(self):
        out=a.HERE/"results"
        verified=a.read(a.HERE/"verified.json")
        self.assertEqual(verified["rows"][0],a.read(out/"pilot.json"))
        for r in verified["rows"]:
            seed=r["seed"]
            audit=out/"audit"/f"seed_{seed}.json"
            contract=out/"contracts"/f"seed_{seed}.json"
            self.assertEqual(r["contract_sha256"],a.sha(contract))
            self.assertEqual(a.read(contract)["prefix_admission_sha256"],a.sha(audit))
            self.assertEqual(a.read(contract)["budgets"],[397,429])
            for name,digest in a.read(audit)["files"].items():
                self.assertEqual(a.sha(a.HERE/name),digest)
            self.assertTrue(r["verified"])
            self.assertEqual(r["api_requests"],0)
            self.assertEqual(r["test_truth_access_count"],0)
            self.assertEqual(r["acquisition"]["candidate_rows"],2933)
            self.assertEqual(r["acquisition"]["reference"],"current_u")
            self.assertEqual(r["acquisition"]["gradient_backend"],{"engine":"row"})
        timing=rows("cost")
        self.assertEqual(len({r["bank_receipt_sha256"] for r in timing}),5)
        self.assertEqual(len({r["receipt"] for r in timing}),5)
        totals=a.read(a.HERE/"cost.json")
        self.assertEqual(totals["fits"],5)
        self.assertEqual(totals["new_gradient_banks"],5)
        self.assertGreater(totals["GPU_lease_seconds"],totals["fit_wall_seconds"]+totals["selection_wall_seconds"])
        self.assertGreater(totals["selection_wall_seconds"],totals["bank_seconds"])


if __name__=="__main__":
    unittest.main()
