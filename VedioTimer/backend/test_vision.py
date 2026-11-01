"""检查24旋转、标准面内方向和可见性门控。"""
import unittest
from types import SimpleNamespace
import numpy as np
from .vision import ROTATIONS, mapping_for_rotation, align_measurements, FACE_COLORS, STANDARD_POSITIONS
class AlignmentTests(unittest.TestCase):
    def test_all_rotations(self):
        standard=np.array([(i*5+i//9)%6 for i in range(54)])
        for face,color in enumerate(FACE_COLORS):standard[face*9+4]=color
        self.assertEqual(len(ROTATIONS),24)
        for rotation in ROTATIONS:
            mapping=mapping_for_rotation(rotation)
            obs=SimpleNamespace(colors_array=standard[mapping],facelet_vis_mask=np.ones(54,bool),facelet_confidences=np.ones(54),facelet_sample_pixels=[np.zeros((12,2))]*54)
            samples,reason=align_measurements(obs)
            self.assertFalse(reason)
            self.assertEqual({s['index']:s['color'] for s in samples},dict(enumerate(standard)))
            obs.facelet_vis_mask[:]=False;obs.facelet_vis_mask[4]=True
            self.assertEqual(align_measurements(obs)[0],[])
    def test_standard_orientation(self):
        self.assertTrue(np.all(STANDARD_POSITIONS[27:30,0]==1))
        self.assertTrue(np.all(STANDARD_POSITIONS[6:9,0]==1))
        self.assertTrue(np.all(STANDARD_POSITIONS[[9,12,15],0]==1))
    def test_no_hidden_samples(self):
        obs=SimpleNamespace(colors_array=np.repeat(FACE_COLORS,9),facelet_vis_mask=np.ones(54,bool),facelet_confidences=np.ones(54),facelet_sample_pixels=[np.zeros((12,2)) for _ in range(54)])
        obs.facelet_vis_mask[0]=False;obs.facelet_sample_pixels[1]=None;obs.facelet_confidences[2]=.1
        samples,_=align_measurements(obs)
        self.assertTrue({0,1,2}.isdisjoint(s['index'] for s in samples))
if __name__=='__main__':unittest.main()
