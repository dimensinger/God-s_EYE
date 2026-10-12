import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from core.module_d_state.pooled_synthesizer import assign_pooled
from core.module_d_state.video_palette import fit_palette
from test_palette import six_color_samples
from core.pipeline.geometry_cache import GeometryWriter
from core.pipeline.observation import FrameObservation
from core.pipeline.diagnostics import FrameDiagnostic
from core.pipeline.preprocess import process_video

class PooledTests(unittest.TestCase):
    def test_capacity_abstention_and_fixed_model(self):
        model,_=fit_palette(six_color_samples());before=model.centers.copy()
        lab=np.tile(model.centers[2],(54,1));lab[20]=[500,500,500]
        valid=np.zeros(54,bool);valid[:21]=True
        s=SimpleNamespace(lab=lab,valid=valid,dominant_fraction=np.ones(54))
        colors,_,_,_=assign_pooled(s,model)
        self.assertLessEqual(colors.count(2),9);self.assertEqual(colors[20],7)
        np.testing.assert_array_equal(before,model.centers)
    def test_unlocked_gate(self):
        model,_=fit_palette(six_color_samples());model.p95[:]=6.
        lab=np.tile([500.,500.,500.],(54,1));lab[0]=model.centers[0]+[0,4,0]
        s=SimpleNamespace(lab=lab,valid=np.ones(54,bool),dominant_fraction=np.ones(54))
        colors,_,_,_=assign_pooled(s,model)
        self.assertEqual(colors[0],0);self.assertTrue(all(c==7 for c in colors[1:]))
    def test_reuse_no_models_and_whole_run_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'v';video.write_bytes(b'fixture');image=np.zeros((100,100,3),np.uint8)
            K=np.array([[100.,0,50],[0,100.,50],[0,0,1.]])
            writer=GeometryWriter(root/'cache',video,K)
            for fid in range(2):
                obs=FrameObservation(fid,image,image[:,:,0],source_frame_id=fid,
                                     cube_bbox=(0,0,100,100),cube_mask=np.full((100,100),255,np.uint8),
                                     rvec=np.zeros((3,1)),tvec=np.array([[0.],[0.],[10.]]),axis='z',
                                     theta1_deg=0.,theta2_deg=0.,pose_reliability={'reliable':True})
                writer.append(FrameDiagnostic(obs,status='passed'),True)
            writer.finish()
            class Reader:
                def read(self):return True,image.copy()
                def release(self):pass
            import json
            with patch('core.module_a_detection.KeypointDetector',side_effect=AssertionError('A ran')),contextlib.redirect_stdout(io.StringIO()):
                process_video(video,root/'out','seg',None,K,color_mode='video-pool',reuse_geometry=root/'cache',reader_factory=lambda _:Reader())
            summary=json.loads((root/'out'/'timing_summary.json').read_text())
            self.assertEqual(summary['effective_color_mode'],'legacy')
            self.assertEqual(summary['color_fallback_reason'],'empty_color_pool')
            self.assertEqual(len((root/'out'/'color_predictions.jsonl').read_text().splitlines()),2)
            with patch('core.pipeline.pooled_preprocess.build_pool') as pool,contextlib.redirect_stdout(io.StringIO()):
                def fake_pool(cache,video,reader,directory,**kw):
                    directory.mkdir(parents=True);return six_color_samples(),{}
                pool.side_effect=fake_pool
                process_video(video,root/'success','seg',None,K,color_mode='video-pool',reuse_geometry=root/'cache',reader_factory=lambda _:Reader())
            summary=json.loads((root/'success'/'timing_summary.json').read_text())
            self.assertEqual(summary['effective_color_mode'],'video-pool')
    def test_three_stage_calls_geometry_once(self):
        counts={'A':0,'B':0,'C':0}
        image=np.zeros((100,100,3),np.uint8)
        class Reader:
            pos=0
            def read(self):
                self.pos+=1;return (True,image.copy()) if self.pos<=2 else (False,None)
            def get(self,p):return 2 if p==7 else 30
            def release(self):pass
        class Detector:
            def __init__(self,**kw):pass
            def process(self,obs):counts['A']+=1;obs.cube_bbox=(0,0,100,100)
        class Segmenter:
            def process(self,obs):counts['B']+=1;obs.cube_mask=np.full((100,100),255,np.uint8)
        class Solver:
            def __init__(self,*a,**kw):pass
            def process(self,obs):
                counts['C']+=1;obs.rvec=np.zeros((3,1));obs.tvec=np.array([[0.],[0.],[10.]])
                obs.axis='z';obs.theta1_deg=obs.theta2_deg=0.;obs.pose_reliability={'reliable':True}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'v';video.write_bytes(b'fixture')
            with patch('core.module_a_detection.KeypointDetector',Detector),patch('core.pipeline.preprocess.Top16GeometrySolver',Solver),contextlib.redirect_stdout(io.StringIO()):
                process_video(video,root/'out','seg',None,np.eye(3),color_mode='video-pool',
                              reader_factory=lambda _:Reader(),detector_backend=SimpleNamespace(),segmenter=Segmenter())
            self.assertEqual(counts,{'A':2,'B':2,'C':2})
    def test_layout_with_unlocked_facelet(self):
        model,_=fit_palette(six_color_samples());model.p95[:]=6.
        lab=np.zeros((54,3));valid=np.zeros(54,bool)
        for i,c in [(4,0),(22,2),(0,0)]:lab[i]=model.centers[c];valid[i]=True
        lab[0]+=[0,4,0]
        s=SimpleNamespace(lab=lab,valid=valid,dominant_fraction=np.ones(54))
        colors,sigma,locked,_=assign_pooled(s,model)
        self.assertIsNotNone(sigma);self.assertEqual(colors[0],0)
        self.assertNotIn(0,locked)
