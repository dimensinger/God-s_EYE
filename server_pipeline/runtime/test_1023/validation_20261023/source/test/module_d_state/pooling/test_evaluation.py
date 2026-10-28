import unittest
from core.module_d_state.color_evaluation import metrics

class EvaluationTests(unittest.TestCase):
    def test_missing_rejected_unknown_and_human_exclusions(self):
        entries=[dict(key=f'{i}:0',frame_id=i,facelet=0) for i in range(5)]
        labels={f'{i}:0':dict(status='color',color=4) for i in range(3)}
        labels['3:0']=dict(status='projection_error',color=None)
        labels['4:0']=dict(status='unclear',color=None)
        predictions={0:dict(colors=[4]*54,status='passed',seconds=1),
                     1:dict(colors=[5]*54,status='rejected',seconds=2)}
        result=metrics(entries,labels,predictions,list(range(5)))
        self.assertEqual(result['judgable'],3);self.assertEqual(result['unknown'],1)
        self.assertEqual(result['known_accuracy'],.5);self.assertEqual(result['coverage'],2/3)
        self.assertEqual(result['red_as_orange'],1);self.assertEqual(result['rejected_frames'],4)
        self.assertEqual(result['projection_errors'],1);self.assertEqual(result['unclear'],1)
        delivered=metrics(entries,labels,predictions,list(range(5)),True)
        self.assertEqual(delivered['coverage'],1/3)
    def test_end_to_end_report_from_shared_cache(self):
        import tempfile
        import contextlib
        import io
        from pathlib import Path
        from unittest.mock import patch
        import cv2
        import numpy as np
        from core.pipeline.geometry_cache import GeometryWriter,write_json,digest_file
        from core.pipeline.observation import FrameObservation
        from core.pipeline.diagnostics import FrameDiagnostic
        from core.module_d_state.video_palette import fit_palette
        from core.module_d_state.color_validation import prepare_validation,AnnotationStore
        from core.module_d_state.color_evaluation import evaluate
        from test_palette import six_color_samples
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'v';video.write_bytes(b'fixture')
            image=np.full((100,100,3),(27,165,72),np.uint8)
            K=np.array([[100.,0,50],[0,100.,50],[0,0,1.]])
            writer=GeometryWriter(root/'cache',video,K)
            for fid in range(4):
                obs=FrameObservation(fid,image,image[:,:,0],source_frame_id=fid,cube_bbox=(0,0,100,100),
                                     cube_mask=np.full((100,100),255,np.uint8),rvec=np.zeros((3,1)),
                                     tvec=np.array([[0.],[0.],[10.]]),axis='z',theta1_deg=0.,theta2_deg=0.,
                                     pose_reliability={'reliable':True})
                writer.append(FrameDiagnostic(obs,status='passed'),True)
            writer.finish();pool=root/'pool';pool.mkdir()
            write_json(pool/'selection.json',dict(selected_frames=[0,1],video_sha256=digest_file(video),
                       geometry_fingerprint=digest_file(root/'cache'/'manifest.json')))
            model,_=fit_palette(six_color_samples());model.save(pool/'palette.json')
            class Reader:
                def read(self):return True,image.copy()
                def release(self):pass
            with patch('core.module_d_state.color_validation.VideoReader',lambda _:Reader()):
                manifest=prepare_validation(video,root/'cache',pool/'selection.json',root/'validation')
            store=AnnotationStore(root/'validation')
            for entry in store.entries:store.label(entry['key'],'color',2)
            with patch('core.module_d_state.color_evaluation.VideoReader',lambda _:Reader()),contextlib.redirect_stdout(io.StringIO()):
                results=evaluate(video,root/'cache',pool,root/'validation',root/'report')
            self.assertEqual(results['legacy']['total_frames'],2)
            self.assertEqual(results['video-pool']['judgable'],len(manifest['entries']))
            self.assertTrue((root/'report'/'report.md').exists())
            self.assertTrue((root/'report'/'video-pool_confusion.png').exists())
