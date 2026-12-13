import csv
import json
from pathlib import Path
from statistics import mean,median
import unittest
from research.scientific_ivr_generalization_20261213.crossover_repeats import analyze as a


def rows(name):
    with (a.HERE/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


class DesignTest(unittest.TestCase):
    def test_frozen(self):
        self.assertEqual(a.build(),a.read(a.HERE/"manifest.json"))
        files=a.read(a.HERE/"preflight.log")["programs"]
        for path,expected in files.items():
            self.assertEqual(a.sha(a.HERE/path),expected)
        frozen=a.build()["cases"]
        ids=a.read(a.HERE/"keys.json")
        self.assertEqual(len(frozen),20)
        self.assertEqual(len(ids),40)
        self.assertEqual(len({(r["train_ids_hash"],r["initialization_seed"]) for r in ids}),40)
        for start in a.STARTS:
            for seed in a.SEEDS:
                pair=[r for r in frozen if r["start"]==start and r["seed"]==seed]
                self.assertEqual(len(pair),2)
                for k in ("previous_L","previous_U","origin","init_sha256"):
                    self.assertEqual(pair[0][k],pair[1][k])
                self.assertNotEqual(pair[0]["batch"],pair[1]["batch"])
        for path in ("eias.json","idt.json"):
            scan=a.read(a.HERE/path)
            self.assertFalse(scan["matches"] or scan["errors"])

    def test_no_oracle_per_member(self):
        # An oracle picking winners inside a replication block would report artificial headroom.
        data={(1,397,"S",m):{"e":e} for m,e in enumerate([0,2,1])}
        data.update({(1,397,"N",m):{"e":e} for m,e in enumerate([2,0,1])})
        block=a.paired(data,397,1,a.MEMBERS,"e")
        self.assertEqual(block,(1,1,0))
        self.assertEqual(a.aggregate({1:block})["room_over_fixed"],0)
        self.assertEqual(a.aggregate({1:block})["ties"],1)

    def test_direction(self):
        z=a.aggregate({1:(0.,2.,2.),2:(1.,0.,-1.)})
        self.assertAlmostEqual(z["room_over_fixed"],.5)
        self.assertEqual(z["best_fixed"],"S")
        self.assertEqual(z["worst_seed"],1)
        z=a.aggregate({1:(0.,2.,2.),2:(1.,0.,-1.)},True)
        self.assertAlmostEqual(z["room_over_fixed"],.5)
        self.assertEqual(z["best_fixed"],"N")
        self.assertEqual(z["worst_seed"],2)


class ReportTest(unittest.TestCase):
    def test_tech(self):
        table=rows("tech")
        self.assertEqual(list(table[0]),["seed","start","arm","member",a.METRIC])
        self.assertEqual(len(table),60)
        data=a.verified()
        support=set()
        for r in table:
            s,b,x,m=int(r["seed"]),int(r["start"]),r["arm"],int(r["member"])
            support.add((s,b,x,m))
            self.assertAlmostEqual(float(r[a.METRIC]),data[s,b,x,m][a.METRIC])
        self.assertEqual(support,set(data))
        for s in a.SEEDS:
            for b in a.STARTS:
                for arm in a.ARMS:
                    states=[data[s,b,arm,m] for m in a.MEMBERS]
                    for name in ("L","U","batch","origin_ckpt","fit0_sha256"):
                        self.assertEqual(len({r[name] for r in states}),1)
                    self.assertEqual(len({r["initialization_hash"] for r in states}),3)
                for m in a.MEMBERS:
                    for name in ("initialization_hash","training_seed","previous_L","previous_U"):
                        self.assertEqual(data[s,b,"S",m][name],data[s,b,"N",m][name])

    def test_estimates(self):
        tech=rows("tech")
        for r in rows("headroom")+[v for v in rows("leave_one_out") if v["metric"]==a.METRIC]:
            seeds=[s for s in a.SEEDS if str(s)!=r.get("omit")]
            selected=[v for v in tech if v["start"]==r["start"] and int(v["member"]) in a.SETS[r["members"]]]
            scores={(s,x):mean(float(z[a.METRIC]) for z in selected if int(z["seed"])==s and z["arm"]==x)
                    for s in seeds for x in a.ARMS}
            delta=[scores[s,"N"]-scores[s,"S"] for s in seeds]
            self.assertEqual(len(seeds),int(r["n"]))
            self.assertAlmostEqual(float(r["N_minus_S"]),mean(delta))
            self.assertAlmostEqual(float(r["median_delta"]),median(delta))
            self.assertAlmostEqual(float(r["worst_delta"]),max(delta))
            self.assertEqual(sum(v<0 for v in delta),int(r["N_wins"]))
            expected=(mean(map(abs,delta))-abs(mean(delta)))/2
            self.assertAlmostEqual(float(r["room_over_fixed"]),expected)
        for r in rows("headroom"):
            if r["members"]=="m0":
                expected={365:.010388138489549004,397:.04421249530206117}[int(r["start"])]
                self.assertAlmostEqual(float(r["room_over_fixed"]),expected)

    def test_flips(self):
        for r in rows("flips"):
            d=[float(r["m"+str(i)]) for i in range(3)]
            self.assertEqual(r["any_sign_change"]=="True",min(d)<0<max(d))
            self.assertEqual(r["all_flips_m0"]=="True",mean(d)*d[0]<0)
            self.assertEqual(int(r["flips_vs_m0"]),sum(v*d[0]<0 for v in d))
            self.assertAlmostEqual(mean(d),float(r["all_mean"]))

    def test_proxy(self):
        s1n=a.read(a.HERE.parent.parent/"scientific_ivr_overnight_20261213/s1n/verified.json")["rows"]
        paired=a.read(a.HERE.parent/"crossover/verified.json")["rows"]
        sources={(int(s),365):r[0] for s,r in s1n.items()}
        sources.update({(r["seed"],397):r for r in paired})
        outcomes={(int(r["seed"]),int(r["start"])):r for r in rows("flips")}
        hashes=set()
        for b,name in [(397,"proxy"),(365,"proxy365")]:
            table=rows(name)
            self.assertEqual([int(r["seed"]) for r in table],list(a.SEEDS))
            for r in table:
                key=(int(r["seed"]),int(r["start"]))
                src,obs=sources[key],outcomes[key]
                self.assertEqual((key[1],src["budget"]),(b,b+32))
                audit=src["acquisition"]
                self.assertEqual(audit["reference_rows"],3330-b)
                expected=audit["initial_risk"]-audit["final_risk"]
                self.assertAlmostEqual(float(r["N_receipt_gain"]),expected,places=12)
                self.assertAlmostEqual(float(r["N_gain"]),expected,places=12)
                self.assertLess(float(r["N_gain_replay_abs_error"]),1e-10)
                self.assertAlmostEqual(float(r["S_over_N_gain"]),float(r["S_gain"])/expected)
                self.assertAlmostEqual(float(r["N_minus_S"]),float(obs["all_mean"]))
                for arm in a.ARMS:
                    self.assertAlmostEqual(float(r[arm+"_three_members"]),float(obs[arm]))
                    self.assertTrue(0<=int(r[arm+"_unseen_molecules"])<=int(r[arm+"_molecules"])<=32)
                if b==397:
                    self.assertEqual(r["bank_sha256"],src["bank_receipt_sha256"])
                hashes.add(r["bank_sha256"])
        self.assertEqual(len(hashes),10)

    def test_costs(self):
        costs=rows("cost")
        self.assertEqual(len(costs),40)
        self.assertEqual(len({r["fit_contract_hash"] for r in costs}),40)
        self.assertEqual(len({r["audit"] for r in costs}),40)
        ledger=a.read(a.HERE/"cost.json")
        self.assertEqual(ledger["fits"],40)
        self.assertEqual(ledger["api_requests"]+ledger["new_gradient_banks"]+ledger["test_truth_access_count"],0)
        self.assertAlmostEqual(ledger["training_seconds"],sum(float(r["training_seconds"]) for r in costs))
        self.assertAlmostEqual(ledger["GPU_lease_seconds"],sum(float(r["GPU_lease_seconds"]) for r in rows("leases")))
        self.assertLess(ledger["training_seconds"],ledger["GPU_lease_seconds"])
        log=(a.HERE/"lane_01.log").read_text()
        self.assertLess(log.index("PILOT PASS 157"),log.index("waiting 887"))
