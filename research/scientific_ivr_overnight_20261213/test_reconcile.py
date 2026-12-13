import unittest
from .reconcile_usage import usage_check


class Usage(unittest.TestCase):
    def setUp(self):
        self.u=dict(input_tokens=249905,output_tokens=33254,reasoning_tokens=26962,total_tokens=283159,cached_tokens=0)

    def test_reasoning(self):
        usage_check(self.u,self.u.copy())

    def test_visible(self):
        d=dict(self.u,reasoning_tokens=100)
        with self.assertRaises(ValueError):usage_check(d,d.copy())

    def test_mismatch(self):
        with self.assertRaises(ValueError):usage_check(self.u,dict(self.u,total_tokens=0))

    def test_arithmetic(self):
        for k,n in [('cached_tokens',399999),('total_tokens',283160),('reasoning_tokens',True),('reasoning_tokens',35000)]:
            d={**self.u,k:n}
            with self.assertRaises(ValueError):usage_check(d,d.copy())

    def test_ordinary_response_cannot_use_exception(self):
        d=dict(self.u,output_tokens=32768,total_tokens=self.u['input_tokens']+32768)
        with self.assertRaises(ValueError):usage_check(d,d.copy())
