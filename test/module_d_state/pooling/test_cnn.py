"""CNN D的输入契约、几何门控、容量弃权与位板接口。"""
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from core.module_d_state.cnn_runtime import prepare_patch
from core.module_d_state.cnn_synthesizer import crop_facelet, assign_cnn, CNNSynthesizer, physical_colors
from core.module_d_state.bitboard_synthesizer import ALL_ROTATIONS, build_bitboard
from core.pipeline.observation import FrameObservation


class CNNTests(unittest.TestCase):
    def test_rgb_mask_letterbox(self):
        bgr=np.full((8,16,3),[10,20,30],np.uint8);mask=np.full((8,16),255,np.uint8)
        x=prepare_patch(bgr,mask)
        self.assertEqual(x.shape,(4,64,64));np.testing.assert_array_equal(x[:,:16],0)
        np.testing.assert_allclose(x[:,32,32],[30/255,20/255,10/255,1])

    def test_crop_training_contract_and_area_gates(self):
        image=np.arange(40*40*3,dtype=np.uint8).reshape(40,40,3)
        poly=np.array([[5,5],[25,5],[25,25],[5,25]],np.float32)
        mask=np.full((40,40),255,np.uint8)
        bgr,m,pixels=crop_facelet(image,mask,poly,None)
        np.testing.assert_array_equal(bgr,image[5:26,5:26]);self.assertTrue((m==255).all())
        self.assertEqual(len(pixels),441)
        self.assertIsNone(crop_facelet(image,mask,poly,(0,0,1000,1000)))
        mask[:]=0;mask[15,15]=255
        self.assertIsNone(crop_facelet(image,mask,poly,None))
        mask[:]=255;mask[15,15]=0
        self.assertIsNone(crop_facelet(image,mask,poly,None))
        self.assertIsNone(crop_facelet(image,None,poly,None))

    def test_abstention_capacity_and_invalid(self):
        p=np.zeros((54,7),np.float32);p[:,6]=1
        for i in range(12):p[i,6]=.01;p[i,4]=.5+i*.01
        valid=np.ones(54,bool);valid[11]=False
        colors,_,_=assign_cnn(p,valid)
        self.assertEqual(colors.count(4),9)
        self.assertEqual(colors[:2],[7,7]);self.assertEqual(colors[11:], [7]*43)
        self.assertNotIn(6,colors)

    def test_layout_and_bitboard_contract(self):
        for layout,sigma in ALL_ROTATIONS:
            p=np.zeros((54,7),np.float32);valid=np.ones(54,bool)
            for f in range(6):p[f*9:f*9+9,layout[f]]=1
            colors,_,got=assign_cnn(p,valid)
            np.testing.assert_array_equal(got,sigma)
            physical=physical_colors(colors,got)
            self.assertEqual(len(physical),54)
            self.assertEqual(set(build_bitboard(physical,0.,0.)),{'state_1','state_2','state_3','thetas'})
        p=np.zeros((54,7),np.float32);p[:,6]=1;p[4,6]=p[13,6]=0;p[4,0]=p[13,0]=1
        colors,_,sigma=assign_cnn(p,np.ones(54,bool))
        self.assertIsNone(sigma);self.assertEqual(colors[4],0);self.assertEqual(colors[13],0)

    def test_process_does_not_call_statistics(self):
        class Predictor:
            calls=0
            def predict(self,x):
                self.calls+=1
                p=np.zeros((len(x),7),np.float32);p[:,2]=1
                return p
        predictor=Predictor();s=CNNSynthesizer(np.eye(3),predictor=predictor)
        obs=FrameObservation(0,np.ones((20,20,3),np.uint8),np.ones((20,20),np.uint8))
        obs.rvec=np.zeros(3);obs.tvec=np.array([0.,0.,10.]);obs.axis='z';obs.theta1_deg=obs.theta2_deg=0.
        fake=(np.ones((8,8,3),np.uint8),np.full((8,8),255,np.uint8),np.zeros((25,2),np.int32))
        with patch('core.module_d_state.cnn_synthesizer.crop_facelet',return_value=fake), \
             patch('core.module_d_state.bitboard_synthesizer._kmeans2',side_effect=AssertionError('statistics called')):
            s.process(obs)
        self.assertEqual(predictor.calls,1);self.assertEqual(len(obs.colors_array),54)
        self.assertLessEqual(obs.colors_array.count(2),9);self.assertIsNone(obs.facelet_lab)
        self.assertIsNotNone(obs.cube_state)

if __name__=='__main__':unittest.main()
