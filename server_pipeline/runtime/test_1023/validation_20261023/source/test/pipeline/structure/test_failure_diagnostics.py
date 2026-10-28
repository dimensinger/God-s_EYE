"""失败帧诊断覆盖与中间结果保存回归。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from core.pipeline.preprocess import process_video, process_observation
from core.pipeline.diagnostics import FrameDiagnostic
from core.pipeline.observation import FrameObservation
from core.module_d_state import bitboard_synthesizer as state_module


class FakeModel:
    def __init__(self, callback):
        self.callback = callback

    def process(self, obs, raw_labels=None):
        self.callback(obs)


class FailureDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name)
        self.diag = self.out / 'diagnostics'
        self.image = np.full((120, 160, 3), 80, dtype=np.uint8)
        self.K = np.array([[160., 0, 80], [0, 160., 60], [0, 0, 1.]])

    def tearDown(self):
        self.temp.cleanup()

    def record(self, fid):
        image = self.diag / f'f{fid}_diag.jpg'
        self.assertTrue(image.exists())
        self.assertIsNotNone(cv2.imread(str(image)))
        return json.loads((self.diag / f'f{fid}_diag.json').read_text())

    def detect(self, obs):
        obs.cube_bbox = (30, 20, 100, 90)
        obs.centers_2d = np.array([[60., 40.], [90., 60.]], dtype=np.float32)
        obs.corners_2d = np.array([[30., 20.], [130., 20.], [30., 110.], [130., 110.]])

    def segment(self, obs):
        obs.cube_mask = np.ones(self.image.shape[:2], dtype=np.uint8) * 255

    def batch(self, detector, segmenter, count=2):
        image = self.image
        class Reader:
            position = 0
            def get(self, prop): return 60. if prop == 5 else count
            def read(self):
                if self.position == count: return False, None
                self.position += 1
                return True, image.copy()
            def release(self): pass
        class Backend:
            last_record = last_frame_id = None
        with patch('core.module_a_detection.KeypointDetector', return_value=detector), \
             patch('core.pipeline.preprocess.BitboardSynthesizer'):
            process_video('unused', self.out, 'unused', 'unused', self.K,
                          diagnostics=True, reader_factory=lambda _: Reader(),
                          detector_backend=Backend(), segmenter=segmenter)
        summary = json.loads((self.out/'timing_summary.json').read_text())
        return dict(ab_fail=summary['processed_frames']-summary['reliable_frames'])

    def test_no_cube_preserves_raw_keypoints_and_every_frame(self):
        def detect(obs):
            obs.raw_centers_2d = np.array([[80., 60.]])
        result = self.batch(FakeModel(detect), FakeModel(self.segment))
        self.assertEqual(result['ab_fail'], 2)
        for fid in range(2):
            data = self.record(fid)
            self.assertEqual(data['reason'], 'no_cube_bbox')
            self.assertEqual(data['observation']['raw_centers_2d'], [[80., 60.]])

    def test_a_exception_preserves_partially_parsed_results(self):
        def detect(obs):
            self.detect(obs)
            raise ValueError('A parse failed')
        result = self.batch(FakeModel(detect), FakeModel(self.segment))
        self.assertEqual(result['ab_fail'], 2)
        self.assertEqual(self.record(0)['observation']['cube_bbox'], [30, 20, 100, 90])
        self.assertEqual(self.record(1)['status'], 'error')

    def test_b_exception_keeps_a_results(self):
        def segment(obs):
            raise ValueError('B failed')
        self.batch(FakeModel(self.detect), FakeModel(segment))
        for fid in range(2):
            data = self.record(fid)
            self.assertEqual(data['stage'], 'B')
            self.assertEqual(len(data['observation']['corners_2d']), 4)

    def test_tiny_bbox_has_diagnostic(self):
        def detect(obs):
            obs.cube_bbox = (20, 20, 3, 3)
        self.batch(FakeModel(detect), FakeModel(self.segment), count=1)
        self.assertEqual(self.record(0)['reason'], 'cube_bbox_too_small')

    def solution(self):
        return dict(rvec=np.array([[.2], [.3], [.1]]), tvec=np.array([[0.], [0.], [12.]]),
                    axis='z', theta1_deg=20., theta2_deg=0., centers_dict={}, center_details={})

    def colors(self, obs):
        obs.colors_array = [7] * 54
        obs.colors_array[4] = 0
        obs.colors_array[13] = 4
        obs.colors_array[22] = 2

    def cd(self, solve=None, synth=None, corners=4, rms=0.):
        from core.module_c_pose.top16_solver import Top16GeometrySolver
        obs = FrameObservation(5, self.image, self.image[:, :, 0])
        self.detect(obs); self.segment(obs)
        obs.corners_2d = obs.corners_2d[:corners]
        def process(solver, current):
            sol=(solve or (lambda *a,**k:self.solution()))()
            for name in ('rvec','tvec','axis','theta1_deg','theta2_deg'):
                setattr(current,name,sol.get(name))
            reason=sol.get('failure_reason','')
            current.pose_reliability=dict(reliable=not reason,reason=reason,
                                          top1_cost=0.,confusion=0.,group_count=1)
        with patch.object(Top16GeometrySolver, 'process', autospec=True, side_effect=process), \
             patch.object(state_module.BitboardSynthesizer, '__init__', return_value=None), \
             patch.object(state_module.BitboardSynthesizer, 'process', side_effect=synth or self.colors), \
             patch('core.pipeline.preprocess.corner_rms', return_value=rms):
            context = FrameDiagnostic(obs)
            ok = False
            try:
                ok = process_observation(context, Top16GeometrySolver(self.K),
                                         state_module.BitboardSynthesizer(self.K),
                                         self.K, self.out, self.diag)
            except Exception as error:
                context.exception(error)
            finally:
                context.emit(self.K, self.diag)
            result = (obs.frame_id, ok, context.timings)
        return result,self.record(5)

    def test_pose_failure_records_solver_details(self):
        def solve(*args, **kwargs):
            return dict(rvec=None, failure_reason='initial_pnp_failed')
        result, data = self.cd(solve=solve)
        self.assertFalse(result[1])
        self.assertEqual(data['stage'], 'C')
        self.assertEqual(data['reason'], 'initial_pnp_failed')

    def test_pose_exception_is_visible(self):
        def solve(*a, **k):
            raise ValueError('LM failed')
        result, data = self.cd(solve=solve)
        self.assertFalse(result[1])
        self.assertIn('LM failed', data['reason'])
        self.assertTrue(data['events'][-1]['traceback'])

    def test_d_exception_preserves_pose_and_partial_sampling(self):
        def synth(obs):
            obs.facelet_lab = np.ones((54, 3))
            raise ValueError('sampling failed')
        result, data = self.cd(synth=synth)
        self.assertFalse(result[1])
        self.assertEqual(data['stage'], 'D')
        self.assertIsNotNone(data['observation']['rvec'])
        self.assertEqual(len(data['observation']['facelet_lab']), 54)

    def test_no_colors_is_not_silently_dropped(self):
        result, data = self.cd(synth=lambda obs: None)
        self.assertFalse(result[1])
        self.assertEqual(data['reason'], 'no_colors_output')

    def test_quality_rejections_keep_complete_result(self):
        for corners, rms, reason in [(4, 30, 'corner_rms_too_large')]:
            with self.subTest(reason=reason):
                result, data = self.cd(corners=corners, rms=rms)
                self.assertFalse(result[1])
                self.assertEqual(data['reason'], reason)
                self.assertIsNotNone(data['observation']['colors_array'])

    def test_known_center_rejection(self):
        def synth(obs):
            obs.colors_array = [7] * 54
            obs.colors_array[4] = 0
        result, data = self.cd(synth=synth)
        self.assertFalse(result[1])
        self.assertEqual(data['reason'], 'insufficient_known_centers')

    def test_success_keeps_large_theta_and_saves_pkl(self):
        result, data = self.cd()
        self.assertTrue(result[1])
        self.assertEqual(data['status'], 'passed')
        self.assertEqual(data['observation']['theta1_deg'], 20.)
        self.assertTrue((self.out / 'f5_data.pkl').exists())
        self.assertGreater(result[2]['diagnostic'], 0.)

    def test_colors_do_not_rerun_pose(self):
        calls=[]
        def solve():
            calls.append(1)
            return self.solution()
        result,data=self.cd(solve=solve)
        self.assertTrue(result[1])
        self.assertEqual(len(calls),1)
        self.assertFalse(any('retry' in a['label'] for a in data['attempts']))

    def test_detector_without_cube_retains_raw_points(self):
        from core.module_a_detection.detector import apply_detection
        obs = FrameObservation(0, self.image, self.image[:, :, 0])
        apply_detection(obs, dict(locator_box_xyxy=None, points=[
            dict(kind='center', xy_full=[15,15], confidence=.8),
            dict(kind='vertex', xy_full=[35,35], confidence=.9)]))
        self.assertIsNone(obs.cube_bbox)
        np.testing.assert_array_equal(obs.raw_centers_2d, [[15,15]])
        np.testing.assert_array_equal(obs.raw_corners_2d, [[35,35]])
        self.assertEqual(obs.raw_detections.shape, (2,6))

    def test_render_exception_falls_back_to_original(self):
        obs = FrameObservation(7, self.image, self.image[:, :, 0])
        context = FrameDiagnostic(obs, stage='A', status='rejected', reason='no_cube_bbox')
        with patch('core.pipeline.diagnostics.render', side_effect=ValueError('draw failed')):
            context.emit(self.K, self.diag)
        self.assertIn('draw failed', self.record(7)['render_errors'][0])

    def test_image_write_failure_is_explicit_and_recorded(self):
        obs = FrameObservation(8, self.image, self.image[:, :, 0])
        context = FrameDiagnostic(obs)
        with patch('cv2.imwrite', return_value=False), self.assertRaises(OSError):
            context.emit(self.K, self.diag)
        data = json.loads((self.diag / 'f8_diag.json').read_text())
        self.assertTrue(data['render_errors'])

    def test_snapshot_json_contains_no_nonstandard_numeric_tokens(self):
        obs = FrameObservation(9, self.image, self.image[:, :, 0])
        obs.facelet_mahal_dist = np.full(54, np.inf)
        context = FrameDiagnostic(obs)
        context.emit(self.K, self.diag)
        text = (self.diag / 'f9_diag.json').read_text()
        self.assertNotIn('Infinity', text)


if __name__ == '__main__':
    unittest.main()
