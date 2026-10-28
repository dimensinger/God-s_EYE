import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from core.pipeline.geometry_cache import write_json,GeometryWriter,digest_file
from core.pipeline.diagnostics import FrameDiagnostic
from core.pipeline.observation import FrameObservation
from core.module_d_state.color_validation import AnnotationStore,render_annotation,prepare_validation
from unittest.mock import patch

class ValidationTests(unittest.TestCase):
    def test_save_undo_resume_and_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cv2.imwrite(str(root/'frame.png'),np.full((100,100,3),120,np.uint8))
            write_json(root/'validation.json',dict(version=1,entries=[dict(key='0:0',frame_id=0,facelet=0,image='frame.png',polygon=[[10,10],[80,10],[80,80],[10,80]])]))
            store=AnnotationStore(root);store.label('0:0','color',4)
            self.assertEqual(AnnotationStore(root).labels['0:0']['color'],4)
            store.label('0:0','projection_error');store.undo();self.assertEqual(store.labels['0:0']['color'],4)
            store.undo();self.assertEqual(store.labels,{})
            self.assertEqual(render_annotation(store,0).shape,(800,1400,3))
    def test_excludes_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'v';video.write_bytes(b'fixture');image=np.full((100,100,3),120,np.uint8)
            K=np.array([[100.,0,50],[0,100.,50],[0,0,1.]])
            writer=GeometryWriter(root/'cache',video,K)
            for fid in range(3):
                obs=FrameObservation(fid,image,image[:,:,0],source_frame_id=fid,rvec=np.zeros((3,1)),tvec=np.array([[0.],[0.],[10.]]),axis='z',theta1_deg=0.,theta2_deg=0.,pose_reliability={'reliable':True})
                writer.append(FrameDiagnostic(obs,status='passed'),True)
            writer.finish();write_json(root/'selection.json',dict(selected_frames=[1],video_sha256=digest_file(video),geometry_fingerprint=digest_file(root/'cache'/'manifest.json')))
            class Reader:
                def read(self):return True,image.copy()
                def release(self):pass
            with patch('core.module_d_state.color_validation.VideoReader',lambda _:Reader()):
                result=prepare_validation(video,root/'cache',root/'selection.json',root/'validation')
            self.assertEqual(result['selected_frames'],[0,2]);self.assertTrue(result['entries'])
