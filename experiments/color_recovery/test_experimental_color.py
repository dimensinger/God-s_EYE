"""实验颜色策略的边界：蓝色保护、非蓝色不覆盖以及原门控语义。"""
import unittest
import cv2
import numpy as np
from core.pipeline.observation import FrameObservation
from extensions.latest.experimental_color import StatisticalSynthesizer
from experiments.color_recovery.search_cached import hsv_id
class FakePredictor:
    def __init__(self,cid):self.cid=cid
    def predict(self,patches):
        p=np.zeros((len(patches),7),np.float32);p[:,self.cid]=1;return p
class ColorTests(unittest.TestCase):
    def synth(self,bgr,cid):
        model=StatisticalSynthesizer.__new__(StatisticalSynthesizer);model.K=np.array([[200,0,128],[0,200,128],[0,0,1.]])
        model.strategy='blue-guard-ro';model.predictor=FakePredictor(cid)
        image=np.full((256,256,3),bgr,np.uint8)
        obs=FrameObservation(0,image,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),cube_bbox=(40,40,176,176),cube_mask=np.full((256,256),255,np.uint8),rvec=np.zeros((3,1)),tvec=np.array([[0.],[0.],[7.]]),axis='z',theta1_deg=0.,theta2_deg=0.)
        model.process(obs);return [c for c in obs.colors_array if c!=7]
    def test_blue_replaces_wrong_green(self):
        c=self.synth((255,0,0),2);self.assertTrue(c);self.assertEqual(set(c),{3})
    def test_non_blue_preserves_cnn_red(self):
        c=self.synth((0,0,255),4);self.assertTrue(c);self.assertEqual(set(c),{4})
    def test_dark_pixels_do_not_force_blue(self):
        c=self.synth((10,0,0),6);self.assertEqual(c,[])
    def test_hsv_bounds(self):
        self.assertEqual(hsv_id(105,210,50),3)
        self.assertEqual(hsv_id(105,110,204),3)
        self.assertEqual(hsv_id(105,20,200),0)
        self.assertEqual(hsv_id(105,210,10),7)
if __name__=='__main__':unittest.main()
