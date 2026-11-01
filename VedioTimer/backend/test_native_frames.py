"""原生帧必须携带匹配的标定，且不可重复投票。"""
import unittest,uuid,time
from unittest.mock import patch
import numpy as np
import cv2
from .native_frames import NativeFrames,decode_frame

class NativeFrameTests(unittest.TestCase):
    def setUp(self):
        self.jpeg=cv2.imencode('.jpg',np.zeros((72,128,3),np.uint8))[1].tobytes()
        self.meta=dict(version=1,session_id=str(uuid.uuid4()),sequence=1,timestamp_s=1.,width=128,height=72,
            K=[[100.,0,64.],[0,101.,36.],[0,0,1]],intrinsics_source='avfoundation_sample_buffer',
            rotation_degrees=0,mirrored=False,lens_id='test-wide',zoom=1.,geometric_distortion_corrected=True)
    def test_exact_matrix(self):
        frame=decode_frame(self.jpeg,self.meta)
        np.testing.assert_array_equal(frame.K,self.meta['K'])
        self.assertEqual(frame.image.shape,(72,128,3))
    def test_invalid(self):
        for key,value in [('K',None),('K',[[100,0,64],[0,float('nan'),36],[0,0,1]]),('width',129),
                          ('rotation_degrees',90),('mirrored',True),('timestamp_s',float('nan')),
                          ('intrinsics_source','estimated'),('sequence',True)]:
            with self.subTest(key=key,value=value), self.assertRaises(ValueError):
                decode_frame(self.jpeg,{**self.meta,key:value})
    def test_order_sessions_expiry(self):
        store=NativeFrames();frame=decode_frame(self.jpeg,self.meta);store.push(frame)
        self.assertTrue(store.status()['connected'])
        with self.assertRaises(ValueError):store.push(frame)
        with self.assertRaises(ValueError):store.push(decode_frame(self.jpeg,{**self.meta,'session_id':str(uuid.uuid4())}))
        with patch('time.monotonic',return_value=frame.received+4):self.assertIsNone(store.get())
        store.reset();self.assertIsNone(store.get());store.push(frame)

if __name__=='__main__':unittest.main()
