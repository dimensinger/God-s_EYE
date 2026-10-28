"""冻结比较器必须拒绝离散变化与超限浮点差异。"""
import unittest
from scripts.yyf_acceptance import compare,clean
class AcceptanceTests(unittest.TestCase):
    def test_roundoff(self):compare({'pose':[1.]},{'pose':[1.+1e-9]})
    def test_pose_change(self):
        with self.assertRaises(AssertionError):compare(1.,1.0001)
    def test_discrete_change(self):
        for a,b in [(True,False),([1,2],[2,1]),({'color':7},{'color':0}),('U',"U'")]:
            with self.assertRaises(AssertionError):compare(a,b)
    def test_clean_keeps_pose(self):self.assertEqual(clean({'pose':[1.], 'timing_ms':5}),{'pose':[1.]})
