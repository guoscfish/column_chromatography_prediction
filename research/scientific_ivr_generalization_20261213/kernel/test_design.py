import unittest
import numpy as np

if __package__:
    from .design import select, length_scale, covariance, posterior, priority
else:
    from design import select, length_scale, covariance, posterior, priority


class TestDesign(unittest.TestCase):
    def setUp(self):
        self.ids = [f"i{i}" for i in range(40)]
        self.mol = np.array(list("ABCA" + "ABCDEA"*6))
        self.x = np.arange(40) % 8 / 7
        self.n = 4

    def pick(self, arm, **kw):
        return select(self.ids, self.mol, self.x, self.n, 157, arm, **kw)

    def test_exact_greedy_every_step(self):
        # Full 40x40 matrix, recomputed from scratch before each slot.
        ref = np.arange(4,40)
        for arm in ("I", "E", "C"):
            slots = self.mol[4:][self.pick("I")["batch"]] if arm == "C" else None
            decision = self.pick(arm, slots=slots)
            dense = covariance(self.x, decision["ell"]) * (self.mol[:,None] == self.mol)
            history = list(range(4))
            for step in decision["trace"]:
                p = posterior(dense, np.array(history), ref)
                gain = np.sum(p*p,axis=0)/((1+np.diag(p))*36)
                ok = ~np.isin(ref,history)
                if slots is not None:
                    ok &= self.mol[4:]==slots[step['slot']]
                row = step["position"]
                self.assertTrue(ok[row])
                self.assertAlmostEqual(gain[ok].max(),step["gain"],12)
                self.assertAlmostEqual(gain[row],step["gain"],12)
                history.append(4+row)
            self.assertEqual(len(set(history)),36)

    def test_no_leak_and_shared_priority(self):
        z = self.pick("I")
        self.assertEqual(z,select(self.ids,self.mol,self.x[::-1],4,157,"I"))
        slots=self.mol[4:][z["batch"]]
        self.assertSequenceEqual(slots.tolist(),self.mol[4:][self.pick("C",slots=slots)["batch"]].tolist())
        self.assertEqual(priority(self.ids,157,333,False).tolist(),priority(self.ids[::-1],157,333,False)[::-1].tolist())

    def test_order_and_empty_block(self):
        mol=["a"]+["b"]*5
        d=select(list("abcdef"),mol,[0,1,1,1,1,1],1,1,"I",batch_size=2,by_order=True)
        self.assertEqual(d["batch"],[0,1])
        self.assertEqual(d["trace"][0]["ties"],5)
        self.assertAlmostEqual(d["initial"]-d["final"],2/3)

    def test_bad_inputs(self):
        for bad in ([1,1],[0,np.nan],[1,2]):
            with self.assertRaises(ValueError): length_scale(bad)
        with self.assertRaises(ValueError): self.pick("C")
        with self.assertRaises(ValueError): self.pick("C",slots=["X"]*32)
        with self.assertRaises(ValueError): self.pick("E",batch_size=37)


if __name__ == "__main__":
    unittest.main()
