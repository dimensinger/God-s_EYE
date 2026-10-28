"""集合颜色和方向歧义的独立单元检查。"""
import unittest
import numpy as np
from experiments.red_orange_ambiguity.run import mask,orientations
class ObservationTests(unittest.TestCase):
    def test_red_orange_set_is_not_unknown(self):
        self.assertFalse(mask(np.array([4,5]),np.array([5,4])).any())
        self.assertTrue(mask(np.array([3]),np.array([4])).all())
    def test_two_centers_keep_two_orientations(self):
        a=np.full(54,7,np.uint8);a[22]=2;a[13]=4
        opts=orientations(a)
        self.assertEqual(len(opts),2)
        self.assertTrue(all(np.count_nonzero(x!=7)==2 for x in opts))
    def test_single_center_with_sticker_keeps_four(self):
        a=np.full(54,7,np.uint8);a[22]=2;a[18]=0
        self.assertEqual(len(orientations(a)),4)
    def test_equivalent_observations_deduplicated(self):
        a=np.full(54,7,np.uint8);a[22]=2
        self.assertEqual(len(orientations(a)),1)
if __name__=='__main__':unittest.main()
