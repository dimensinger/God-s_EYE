"""Contract checks without heavy model loads; frozen geometry tested by validation."""
import unittest
import numpy as np
from core.pipeline.observation import FrameObservation
from .adapter import apply_detection,apply_pose,VideoTop16Detector,VideoTop16GeometrySolver
from core.pipeline.interfaces import BaseDetector,BaseGeometrySolver

class AdapterTests(unittest.TestCase):
    def test_existing_shapes_units_and_clear(self):
        im=np.zeros((100,120,3),np.uint8);o=FrameObservation(1,im,im[:,:,0])
        record=dict(locator_box_xyxy=[10.2,20.5,80.7,90.8],locator_confidence=.9,points=[dict(kind='center',xy_full=[45,55],confidence=.8),dict(kind='vertex',xy_full=[11,21],confidence=.7)])
        apply_detection(o,record)
        self.assertEqual(o.cube_bbox,(10,20,70,70));self.assertEqual(o.raw_detections.shape,(3,6))
        result=dict(prediction=dict(candidates=[dict(rvec=[.1,.2,.3],tvec=[1,2,18],axis='z',theta1_deg=15,theta2_deg=-20)]))
        apply_pose(o,result);self.assertEqual(o.rvec.shape,(3,1));self.assertEqual(o.tvec[2,0],18);self.assertEqual(o.theta2_deg,-20)
        self.assertFalse(hasattr(o,'candidates'));self.assertIsNone(o.cube_mask)
        apply_pose(o,dict(prediction=dict(candidates=[])));self.assertIsNone(o.rvec)
        apply_detection(o,dict(points=[],locator_box_xyxy=None));self.assertIsNone(o.cube_bbox);self.assertEqual(o.centers_2d.shape,(0,2))
    def test_implements_existing_interfaces(self):
        self.assertTrue(issubclass(VideoTop16Detector,BaseDetector));self.assertTrue(issubclass(VideoTop16GeometrySolver,BaseGeometrySolver))

if __name__=='__main__':unittest.main()
