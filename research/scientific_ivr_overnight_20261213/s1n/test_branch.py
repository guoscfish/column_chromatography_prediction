"""No GPU required."""
from pathlib import Path
import csv,json,unittest
from . import guard as g

class TestBranch(unittest.TestCase):
    def setUp(self):
        self.row=dict(seed=157,round=1,method='current_ivr',test_truth_access_count=0,active_labels=365,
            labeled_ids_hash='l',pool_ids_hash='u',fit={'checkpoint_sha256':'S365','checkpoint_state_hash':'w'})
        self.a=dict(method='current_ivr',outer_seed=157,source_round=1,source_checkpoint_sha256='S365',
            source_checkpoint_state_hash='w',ordered_labeled_ids_hash='l',ordered_pool_ids_hash='u',
            ordered_reference_ids_hash='u',audit=dict(reference='current_u',reference_previously_acquired_rows=0,
            labeled_rows=365,reference_rows=2965,factor_dimension=512,noise_covariance=[[1,0],[0,1]],target_loss=[[.5,0],[0,.5]]))
        self.selection=dict(outgoing_ids=list(range(32)),acquisition_contract=self.a)

    def test_origins(self):
        here=Path(__file__).resolve().parent
        data=json.loads((here/'origins.json').read_text())
        with (here.parents[1]/'scientific_ivr_complementarity_20261212/tables/curves.csv').open() as f:
            nodes={(i['strategy'],i['seed'],int(i['round'])):i for i in csv.DictReader(f)}
        self.assertEqual(set(data),set(map(str,g.SEEDS)))
        for seed in data:
            for t,node in enumerate(data[seed]):
                for k,v in node.items():
                    self.assertEqual(str(v),nodes['S',seed,t][k])
            self.assertNotEqual(nodes['S',seed,1]['checkpoint_sha256'],nodes['N',seed,1]['checkpoint_sha256'])

    def test_cap_and_first_transition(self):
        self.assertEqual((g.END-g.START)*len(g.SEEDS),45)
        g.check_step(self.row,self.selection,self.a)

    def test_different_state(self):
        for k in ('source_checkpoint_sha256','ordered_reference_ids_hash','ordered_pool_ids_hash','source_round'):
            with self.assertRaises(RuntimeError):g.check_step(self.row,self.selection,{**self.a,k:'changed'})

    def test_repeat(self):
        with self.assertRaises(RuntimeError):g.check_step(self.row,{**self.selection,'outgoing_ids':[0]*32},self.a)

    def test_prior_search(self):
        for site in ['eias','idt']:
            d=json.loads((Path(__file__).parent/'logs'/f'{site}.json').read_text())
            self.assertFalse(d['errors'])
            self.assertEqual(len(d['hits']),5)
            self.assertTrue(all(x['method']=='scientific_purellm' and x['same_checkpoint'] and not x['bank'] for x in d['hits']))
