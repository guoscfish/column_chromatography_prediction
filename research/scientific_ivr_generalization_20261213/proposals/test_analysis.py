import unittest
import tempfile
from pathlib import Path
from analyze import compare,stats,gate,SEEDS
from worker.stage_first import seal


class TestAnalysis(unittest.TestCase):
    def test_tie_score_is_a_even_if_worse(self):
        r=compare(.75,.5,1,1)
        self.assertEqual((r['selected'],r['delta'],r['correct']),('a',.125,0))

    def test_correct(self):
        r=compare(.8,.6,2,3)
        self.assertLess(r['delta'],0)
        self.assertEqual(r['correct'],1)
        self.assertAlmostEqual(r['regret'],0)

    def test_tie_errors(self):
        r=compare(.5,.5,0,1)
        self.assertEqual((r['selected'],r['correct'],r['delta']),('b',0,0))

    def test_missing_never_counts(self):
        self.assertFalse(gate(dict(zip(SEEDS,[-.2]*4+[None]))))
        self.assertFalse(gate(dict(zip(SEEDS,[-.2]*4))))
        self.assertTrue(gate(dict(zip(SEEDS,[-.2]*4+[.1]))))
        self.assertFalse(gate(dict(zip(SEEDS,[-.2]*4+[.9]))))
        self.assertFalse(gate(dict(zip(SEEDS,[-.2]*3+[0,0]))))

    def test_omit(self):
        r=stats({157:-.4,887:0,2357:.1,6101:-.8,12203:None},6101)
        self.assertAlmostEqual(r['mean'],-.1)
        self.assertEqual((r['median'],r['wins'],r['worst_loss'],r['n']),(0,1,.1,3))

    def test_packet_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'r.json'
            seal(p,dict(x=1))
            seal(p,dict(x=1))
            with self.assertRaises(RuntimeError):seal(p,dict(x=0))

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):compare(.5,float('nan'),1,2)
