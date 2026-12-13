import csv
import json
from pathlib import Path
import subprocess
import sys
import unittest

from research.scientific_ivr_generalization_20261213.crossover import guard

HERE=Path(__file__).parent
CURVES=HERE.parents[1]/"scientific_ivr_overnight_20261213/s1n/tables/curves.csv"


class AdmissionTest(unittest.TestCase):
    def test_frozen(self):
        result = subprocess.check_output([sys.executable,"-B",str(HERE/"freeze.py"),str(CURVES)])
        self.assertEqual(result,(HERE/"origins.json").read_bytes())
        self.assertEqual(guard.BUDGETS[guard.START:guard.END+1],(397,429))

    def test_archive(self):
        for filename in ("eias.json","idt.json"):
            audit=json.loads((HERE/filename).read_bytes())
            guard.check_scan(audit)
            for key in ("errors","banks"):
                with self.assertRaises(RuntimeError):
                    guard.check_scan({**audit,key:["unknown"]})
            audit["hits"][0]["same_pool"]=False
            with self.assertRaises(RuntimeError):
                guard.check_scan(audit)

    def test_wrong_branch(self):
        with CURVES.open() as f:
            rows={(r["strategy"],int(r["seed"])):r for r in csv.DictReader(f) if r["budget"]=="397"}
        frozen=json.loads((HERE/"origins.json").read_bytes())
        for seed in guard.SEEDS:
            for policy in ("S","S1N","N"):
                r=rows[policy,seed]
                node=dict(round=2,seed=seed,active_labels=397,method="scientific_purellm",
                          test_truth_access_count=0,labeled_ids_hash=r["labeled_ids_hash"],
                          pool_ids_hash=r["pool_ids_hash"],fit=dict(checkpoint_sha256=r["checkpoint_sha256"],
                          initialization_hash=r["init_sha256"]))
                if policy=="S":
                    guard.identity(seed,2,frozen[str(seed)][2],node)
                else:
                    with self.assertRaises(RuntimeError):
                        guard.identity(seed,2,frozen[str(seed)][2],node)

    def test_only_one_current_u_step(self):
        for i in (0,1,3,4):
            with self.assertRaises(RuntimeError):
                guard.check_step({"round":i,"active_labels":333+32*i}, None,None)
        src=dict(method="current_ivr",seed=157,round=2,active_labels=397,test_truth_access_count=0,
                 labeled_ids_hash="L",pool_ids_hash="U",fit=dict(checkpoint_sha256="x",checkpoint_state_hash="y"))
        acq=dict(method="current_ivr",source_round=2,outer_seed=157,ordered_labeled_ids_hash="L",
                 ordered_pool_ids_hash="U",ordered_reference_ids_hash="U",source_checkpoint_sha256="x",
                 source_checkpoint_state_hash="y",audit=dict(candidate_rows=2933,reference="current_u",
                 reference_previously_acquired_rows=0,labeled_rows=397,reference_rows=2933,factor_dimension=512,
                 noise_covariance=[[1,0],[0,1]],target_loss=[[.5,0],[0,.5]],gradient_backend={"engine":"row"}))
        sel=dict(acquisition_contract=acq,outgoing_ids=list(range(32)))
        guard.check_step(src,sel,acq)
        acq["ordered_reference_ids_hash"]="U0"
        with self.assertRaises(RuntimeError):
            guard.check_step(src,sel,acq)


if __name__=="__main__":
    unittest.main()
