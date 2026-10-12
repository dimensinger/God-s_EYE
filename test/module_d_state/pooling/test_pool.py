import unittest
from unittest.mock import patch
import numpy as np
from core.module_d_state.video_pool import stratified_sample, candidate_reason

class PoolTests(unittest.TestCase):
    def test_sampling(self):
        a=stratified_sample(range(1000),40,42)
        self.assertEqual(a,stratified_sample(range(1000),40,42))
        self.assertEqual(len(set(a)),40)
        self.assertEqual([v//25 for v in a],list(range(40)))
        self.assertEqual(stratified_sample(range(3),40,42),[0,1,2])
    def test_candidates(self):
        d=dict(pose_reliability={'reliable':True},centers_2d=[[1,1]]*2,corners_2d=[[1,1]]*4,
               rvec=[0,0,0],tvec=[0,0,10],axis='z',theta1_deg=5.,theta2_deg=90.)
        r=dict(observation=d,real_mask=True,status='passed')
        with patch('core.module_d_state.video_pool.corner_rms',return_value=24.9):
            self.assertEqual(candidate_reason(r,np.eye(3)),'')
            d['theta1_deg']=5.1;self.assertEqual(candidate_reason(r,np.eye(3)),'non_cubic')
            d['theta1_deg']=0.;r['real_mask']=False
            self.assertEqual(candidate_reason(r,np.eye(3)),'fallback_mask')
            r['real_mask']=True;d['centers_2d']=[]
            self.assertEqual(candidate_reason(r,np.eye(3)),'insufficient_centers')
