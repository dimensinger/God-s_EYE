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
    def test_rendered_cube_calibrates_through_real_sampling(self):
        import tempfile
        from pathlib import Path
        import cv2
        from core.pipeline.geometry_cache import GeometryWriter,GeometryCache
        from core.pipeline.diagnostics import FrameDiagnostic
        from core.pipeline.observation import FrameObservation
        from core.module_d_state.video_pool import build_pool
        from core.module_d_state.video_palette import calibrate
        from core.module_d_state.bitboard_synthesizer import STD_LAB_PALETTE
        from core.shared import (facelet_positions_with_morphology,facelet_uv_axes_with_morphology,
                                 facelet_outward_normals_with_morphology,project_facelet_polygon,get_dynamic_corners)
        K=np.array([[600.,0,240],[0,600.,240],[0,0,1]])
        r=np.array([[.45],[.6],[.1]]);t=np.array([[0.],[0.],[10.]])
        positions=facelet_positions_with_morphology('z',0,0);uv=facelet_uv_axes_with_morphology('z',0,0)
        R=cv2.Rodrigues(r)[0];normals=facelet_outward_normals_with_morphology('z',0,0)
        pc=(R@positions.T).T+t.ravel();nc=(R@normals.T).T
        image=np.full((480,480,3),30,np.uint8);mask=np.zeros((480,480),np.uint8)
        for i in np.argsort(-pc[:,2]):
            if np.dot(nc[i],-pc[i])<=0:continue
            poly=np.int32(project_facelet_polygon(positions[i],uv[i,0],uv[i,1],r,t,K))
            color=cv2.cvtColor(STD_LAB_PALETTE[int(i)%6].reshape(1,1,3),cv2.COLOR_Lab2BGR)[0,0]
            cv2.fillConvexPoly(image,poly,tuple(map(int,np.clip(color*255,0,255))));cv2.fillConvexPoly(mask,poly,255)
        corners=cv2.projectPoints(get_dynamic_corners('z',0,0),r,t,K,None)[0].reshape(-1,2)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'v';video.write_bytes(b'synthetic')
            writer=GeometryWriter(root/'cache',video,K)
            for fid in range(14):
                obs=FrameObservation(fid,image,image[:,:,0],source_frame_id=fid,cube_bbox=cv2.boundingRect(mask),
                                     cube_mask=mask,centers_2d=np.array([[200.,200.],[250.,250.]]),corners_2d=corners,
                                     rvec=r,tvec=t,axis='z',theta1_deg=0.,theta2_deg=0.,pose_reliability={'reliable':True})
                writer.append(FrameDiagnostic(obs,status='passed'),True)
            writer.finish()
            class Reader:
                def read(self):return True,image.copy()
                def release(self):pass
            samples,selection=build_pool(GeometryCache(root/'cache'),video,lambda _:Reader(),root/'pool',count=12)
            self.assertEqual(len(selection['selected_frames']),12)
            model,reason=calibrate(samples,root/'pool')
            self.assertEqual(reason,'');self.assertTrue(np.all(model.counts>=10))
            self.assertTrue((root/'pool'/'cluster_5.jpg').exists())
