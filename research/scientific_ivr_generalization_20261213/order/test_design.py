import unittest
from research.scientific_ivr_generalization_20261213.order.design import reorder


class DesignTest(unittest.TestCase):
    def setUp(self):
        self.l = list(range(333))[::-1]
        self.u = list(range(333,3330))[::-1]

    def test_position_not_numeric_id(self):
        b = list(range(0,64,2))[::-1]
        batch,chosen,l,u,moved = reorder(b,self.l,self.u)
        self.assertEqual(batch,sorted(b))
        self.assertEqual(chosen,sorted([self.u[i] for i in b],reverse=True))
        self.assertEqual(l,self.l+chosen)
        self.assertEqual(u,[x for x in self.u if x not in chosen])
        self.assertEqual(moved,32)
        self.assertEqual(reorder(batch,self.l,self.u)[-1],0)

    def test_invalid(self):
        for b in ([0]*32, list(range(31)),list(range(33)),[-1]+list(range(31)),
                  list(range(31))+[2997],list(range(31))+[31.0]):
            with self.assertRaises(ValueError):
                reorder(b,self.l,self.u)
        with self.assertRaises(ValueError):
            reorder(list(range(32)),self.l,self.u[:2996]+[0])
