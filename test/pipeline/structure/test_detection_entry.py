"""生产A入口与隔离进程边界，防止整理后重新启用旧权重。"""
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np
from core.module_a_detection import KeypointDetector
from core.pipeline.observation import FrameObservation

ROOT = Path(__file__).resolve().parents[3]

class DetectionEntryTests(unittest.TestCase):
    def test_legacy_weights_are_not_accepted(self):
        with self.assertRaises(TypeError):
            KeypointDetector('models/keypoint_detection/keydetection.pt')
        with self.assertRaises(TypeError):
            KeypointDetector(model_path='old.pt')
        self.assertNotIn('YOLODetector', (ROOT/'core/module_a_detection/__init__.py').read_text())
        self.assertFalse((ROOT/'core/module_a_detection/detector_yolo.py').exists())

    def test_raw_record_is_shared_with_pose_backend(self):
        class Backend: last_record = last_frame_id = None
        backend = Backend()
        record = dict(locator_box_xyxy=[10.,20.,50.,80.], locator_confidence=.9,
                      points=[dict(kind='vertex',xy_full=[20.,30.],confidence=.7)])
        obs = FrameObservation(5,np.zeros((100,100,3),np.uint8),np.zeros((100,100),np.uint8))
        KeypointDetector(backend=backend).process(obs,raw_labels=record)
        self.assertIs(backend.last_record,record)
        self.assertEqual(backend.last_frame_id,5)
        self.assertEqual(obs.cube_bbox,(10,20,40,60))
        np.testing.assert_array_equal(obs.corners_2d,[[20.,30.]])
        with self.assertRaises(ValueError):KeypointDetector().process(obs,raw_labels=object())

    def test_cli_has_no_ignored_detector_options(self):
        result = subprocess.run([sys.executable,str(ROOT/'run.py'),'--help'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertNotIn('--kp-model',result.stdout)
        self.assertNotIn('--batch-size',result.stdout)

    def test_frontend_bridge_keeps_frozen_core_namespace_free(self):
        if not (ROOT/'.venv-video/bin/python').exists():
            self.skipTest('需要本地已部署的OpenVINO隔离环境')
        code = "import sys; from frontend import Frontend; assert 'core' not in sys.modules; import inspect; print(inspect.getfile(Frontend))"
        result = subprocess.run([str(ROOT/'.venv-video/bin/python'),'-c',code],
                                cwd=ROOT/'extensions/video_top16',capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('core/module_a_detection/runtime/frontend.py',result.stdout)

if __name__=='__main__':unittest.main()
