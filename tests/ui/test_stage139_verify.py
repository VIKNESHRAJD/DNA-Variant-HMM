import unittest
import numpy as np
from scripts.stage139_verify import calibrate,decode,digest_obj,timing

class TestVerificationHelpers(unittest.TestCase):
    def test_calibration(self):
        self.assertAlmostEqual(calibrate(.8,{'slope':1,'intercept':0}),.8)
        self.assertAlmostEqual(calibrate(.1,{'slope':0,'intercept':0}),.5)
        self.assertTrue(0<calibrate(0,{'slope':1,'intercept':0})<1)
    def test_decode(self):
        self.assertEqual(decode(np.array([0]*100+[2]+[0]*100)),'A'*100+'G'+'A'*100)
        with self.assertRaises(RuntimeError): decode(np.array([4]*201))
    def test_canonical_digest(self):
        self.assertEqual(digest_obj({'b':2,'a':1}),digest_obj({'a':1,'b':2}))
    def test_timing_summary(self):
        s=timing([1.,2.,3.]); self.assertEqual(s['median_seconds'],2); self.assertEqual(s['n'],3)
