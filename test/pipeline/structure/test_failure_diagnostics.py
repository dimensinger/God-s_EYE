"""失败帧诊断覆盖与中间结果保存回归。"""
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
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
import run
from core.pipeline.diagnostics import FrameDiagnostic
from core.pipeline.observation import FrameObservation
from core.module_c_pose import geometry_pnp_color as pose_module
from core.module_d_state import bitboard_synthesizer as state_module


class FakeModel:
    def __init__(self, callback):
        self.callback = callback

    def process_batch(self, observations):
        for obs in observations:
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
        import logging
        return run._process_batch(list(range(count)), 'unused', self.out,
            detector, segmenter, self.K, 'unused', [], self.diag,
            logging.getLogger('test'), {i: self.image for i in range(count)})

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
        obs = FrameObservation(5, self.image, self.image[:, :, 0])
        self.detect(obs)
        self.segment(obs)
        obs.corners_2d = obs.corners_2d[:corners]
        args = (5, self.image, obs.centers_2d, obs.corners_2d, obs.cube_bbox,
                obs.cube_mask, self.K, 'unused', 80)
        with patch.object(pose_module, 'solve_pose_color_aware', side_effect=solve or (lambda *a, **k: self.solution())), \
             patch.object(state_module.BitboardSynthesizer, '__init__', return_value=None), \
             patch.object(state_module.BitboardSynthesizer, 'process', side_effect=synth or self.colors), \
             patch.object(state_module, 'check_geo_phys_consistency', return_value=(True, [])), \
             patch.object(pose_module, 'r_corner_color_residual', return_value=np.full(8, rms)), \
             patch('core.shared.cube_model.compute_unreliable_layers', return_value=set()):
            result = run._process_cd(args, self.out, self.diag)
        return result, self.record(5)

    def test_pose_failure_records_solver_details(self):
        def solve(*args, **kwargs):
            kwargs['diagnostic_callback']({'centers_dict': {0: [60, 40]}})
            return dict(rvec=None, failure_reason='initial_pnp_failed')
        result, data = self.cd(solve=solve)
        self.assertFalse(result[1])
        self.assertEqual(data['stage'], 'C')
        self.assertEqual(data['reason'], 'initial_pnp_failed')
        self.assertEqual(data['events'][-2]['centers_dict'], {'0': [60, 40]})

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
        for corners, rms, reason in [(3, 0, 'insufficient_keypoints'),
                                      (4, 30, 'corner_rms_too_large')]:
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

    def test_center_conflict_retry_keeps_both_attempts(self):
        calls = []
        def solve(*a, **k):
            sol = self.solution()
            if not calls:
                sol['centers_dict'] = {0: np.array([60., 40.]), 5: np.array([90., 60.])}
            calls.append(sol)
            return sol
        def synth(obs):
            self.colors(obs)
            if len(calls) == 1:
                obs.colors_array[4] = 2
            else:
                obs.colors_array[22] = 4
        result, data = self.cd(solve=solve, synth=synth)
        self.assertFalse(result[1])
        self.assertEqual(data['reason'], 'center_conflict_after_retry')
        labels = [a['label'] for a in data['attempts']]
        self.assertIn('D_initial', labels)
        self.assertIn('D_center_retry', labels)

    def test_worker_crash_uses_last_checkpoint_and_keeps_other_frames(self):
        class Pool:
            def __init__(self, **kwargs):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def submit(self, fn, args, out, diag):
                obs = FrameObservation(args[0], args[1], args[1][:, :, 0],
                                       centers_2d=args[2], corners_2d=args[3])
                context = FrameDiagnostic(obs, stage='D')
                context.restore(diag)
                context.obs.rvec = np.array([[.2], [.3], [.1]])
                context.obs.tvec = np.array([[0.], [0.], [12.]])
                context.enter('D', diag)
                f = Future()
                f.set_exception(BrokenProcessPool('worker terminated'))
                return f
        with patch('concurrent.futures.ProcessPoolExecutor', Pool):
            result = self.batch(FakeModel(self.detect), FakeModel(lambda obs: None))
        self.assertEqual(result['cd_fail'], 2)
        for fid in range(2):
            data = self.record(fid)
            self.assertEqual(data['stage'], 'D')
            self.assertIsNotNone(data['observation']['rvec'])
            self.assertTrue(any(e['status'] == 'fallback' for e in data['events']))

    def test_pool_initialization_failure_has_diagnostic_for_each_frame(self):
        with patch('concurrent.futures.ProcessPoolExecutor', side_effect=OSError('pool unavailable')):
            result = self.batch(FakeModel(self.detect), FakeModel(self.segment))
        self.assertEqual(result['cd_fail'], 2)
        for fid in range(2):
            self.assertEqual(self.record(fid)['stage'], 'worker_dispatch')
            self.assertIn('pool unavailable', self.record(fid)['reason'])

    def test_decode_exception_produces_placeholder(self):
        class Reader:
            position = 0
            released = False
            def get(self, prop):
                return 4
            def read(reader):
                if reader.position:
                    raise ValueError('decode failed')
                reader.position += 1
                return True, self.image
            def release(reader):
                reader.released = True
        reader = Reader()
        with patch.object(run, '_open_video', return_value=reader), \
             patch('core.module_a_detection.detector_yolo.YOLODetector', return_value=FakeModel(lambda o: None)), \
             patch('core.module_b_segmentation.segmenter_hand.YOLOCubeSegmenter', return_value=FakeModel(self.segment)):
            ok = run.step_preprocess('unused', self.out, 'kp', 'seg', 'unused',
                                     self.K, batch_size=4, diagnostics=True)
        self.assertFalse(ok)
        self.assertTrue(reader.released)
        self.assertEqual(self.record(0)['reason'], 'no_cube_bbox')
        self.assertEqual(self.record(1)['stage'], 'input')
        self.assertTrue(self.record(1)['events'][0]['placeholder'])

    def test_a_model_initialization_failure_keeps_all_decoded_frames(self):
        class Reader:
            position = 0
            def get(self, prop):
                return 2
            def read(reader):
                reader.position += 1
                return (True, self.image) if reader.position <= 2 else (False, None)
            def release(reader):
                pass
        with patch.object(run, '_open_video', return_value=Reader()), \
             patch('core.module_a_detection.detector_yolo.YOLODetector', side_effect=ValueError('invalid checkpoint')), \
             patch('core.module_b_segmentation.segmenter_hand.YOLOCubeSegmenter', return_value=FakeModel(self.segment)):
            ok = run.step_preprocess('unused', self.out, 'kp', 'seg', 'unused',
                                     self.K, batch_size=4, diagnostics=True)
        self.assertFalse(ok)
        for fid in range(2):
            self.assertIn('invalid checkpoint', self.record(fid)['reason'])
        self.assertEqual(json.loads((self.out / 'timing_summary.json').read_text())['diagnostic_images'], 2)

    def test_detector_without_cube_retains_raw_points(self):
        from core.module_a_detection.detector_yolo import YOLODetector
        class Array:
            def __init__(self, value):
                self.value = np.asarray(value)
            def cpu(self):
                return self
            def numpy(self):
                return self.value
        class Boxes:
            xyxy = Array([[10, 10, 20, 20], [30, 30, 40, 40]])
            xywh = Array([[15, 15, 10, 10], [35, 35, 10, 10]])
            cls = Array([1, 2])
            conf = Array([.8, .9])
            def __len__(self):
                return 2
        class Result:
            boxes = Boxes()
        detector = object.__new__(YOLODetector)
        obs = FrameObservation(0, self.image, self.image[:, :, 0])
        detector.process_batch([obs], raw_labels=[Result()])
        self.assertIsNone(obs.cube_bbox)
        np.testing.assert_array_equal(obs.raw_centers_2d, [[15, 15]])
        np.testing.assert_array_equal(obs.raw_corners_2d, [[35, 35]])
        self.assertEqual(obs.raw_detections.shape, (2, 6))

    def test_cache_also_has_complete_diagnostic(self):
        import pickle
        for fid in range(2):
            saved = self.solution()
            saved['colors_array'] = [7] * 54
            (self.out / f'f{fid}_data.pkl').write_bytes(pickle.dumps(saved))
        result = self.batch(FakeModel(self.detect), FakeModel(self.segment))
        self.assertEqual(result['cached'], 2)
        for fid in range(2):
            self.assertEqual(self.record(fid)['status'], 'cached')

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
