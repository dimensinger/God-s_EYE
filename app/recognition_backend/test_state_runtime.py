"""Regression checks for body rotations, face ordering and incomplete scans."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from recognition_backend.state_runtime import (
    CubeCorrector, HEX, PERMUTATIONS, ProbabilityAccumulator, StateRecognizer, hexahedron,
)
from recognition_backend import web_app

FACELETS = 'LBBDUUDRRBBUDRFLFFBDDBFFFFFUUUDDLUUDFLLRLLBBRRRDRBURLL'
IDS = dict(U=0, R=4, F=2, D=1, L=5, B=3)

def internal_colors():
    colors = np.array([IDS[c] for c in FACELETS])
    colors[27:36] = colors[27:36].reshape(3, 3)[::-1].ravel()
    return colors

def probabilities(colors):
    result = np.full((54, 7), .005)
    result[np.arange(54), colors] = .97
    return result

class StateChecks(unittest.TestCase):
    def test_three_unseen_corner_stickers_have_unique_legal_completion(self):
        colors = internal_colors()
        mask = np.ones(54, bool)
        mask[[0, 36, 47]] = False
        accumulator = ProbabilityAccumulator()
        for _ in range(3):
            self.assertTrue(accumulator.add(probabilities(colors), mask))
        result = accumulator.finish()
        self.assertEqual(result['final_colors'], colors.tolist())
        self.assertEqual(result['inferred_indices'], [0, 36, 47])
        self.assertFalse(result['completion_checks']['coverage_ready'])
        self.assertTrue(result['completion_checks']['is_complete'])

    def test_three_missing_edge_colors_are_not_guessed_when_ambiguous(self):
        colors = np.repeat([0, 4, 2, 1, 5, 3], 9)
        mask = np.ones(54, bool)
        mask[[10, 19, 37]] = False
        accumulator = ProbabilityAccumulator()
        for _ in range(3):
            self.assertTrue(accumulator.add(probabilities(colors), mask))
        with self.assertRaisesRegex(RuntimeError, '不唯一'):
            accumulator.finish()

    def test_completion_does_not_override_conflicting_visual_evidence(self):
        colors = internal_colors()
        mask = np.ones(54, bool)
        mask[[0, 36, 47]] = False
        accumulator = ProbabilityAccumulator()
        for _ in range(3):
            accumulator.add(probabilities(colors), mask)
        wrong = colors.copy()
        wrong[0] = (wrong[0] + 1) % 6
        mask[0] = True
        accumulator.add(probabilities(wrong), mask)
        with self.assertRaises(RuntimeError):
            accumulator.finish()

    def test_stops_after_reliable_completion_without_reading_video_tail(self):
        class Reader:
            reads = 0
            def __init__(self, _): self.frame = 0
            def get(self, _): return 100
            def read(self):
                Reader.reads += 1
                self.frame += 1
                return (True, np.zeros((4, 4, 3), np.uint8)) if self.frame <= 100 else (False, None)
            def release(self): pass
        runtime = StateRecognizer()
        runtime.backend = object()
        runtime.color = object()
        def process(current, image, K, solver, synthesizer, accumulator, skipped, log):
            accumulator.add(probabilities(internal_colors()), np.ones(54, bool))
        with tempfile.TemporaryDirectory() as temp, patch('recognition_backend.state_runtime.VideoReader', Reader), patch('recognition_backend.state_runtime.Top16GeometrySolver'), patch('recognition_backend.state_runtime.CNNSynthesizer'), patch.object(runtime, 'process_frame', side_effect=process):
            result = runtime.recognize('unused', Path(temp), dict(frame_stride=1, total_frames=100), lambda **data: None, lambda: None)
        self.assertEqual(Reader.reads, 3)
        self.assertEqual(result['sampled_frames'], 3)

    def test_all_rotations_recover_nontrivial_scramble_and_frontend_order(self):
        colors = internal_colors()
        self.assertEqual(CubeCorrector.verify_solvable(colors.tolist()), 0)
        accumulator = ProbabilityAccumulator()
        self.assertEqual(len(PERMUTATIONS), 24)
        for mapping in PERMUTATIONS:
            self.assertTrue(accumulator.add(probabilities(colors)[mapping], np.ones(54, bool)))
        result = accumulator.finish()
        self.assertEqual(result['final_colors'], colors.tolist())
        face_hex = ''.join(IDS_INV[x] for f in 'URFDLB' for row in result['hexahedron_state'][f] for x in row)
        self.assertEqual(face_hex, FACELETS)

    def test_partial_scan_and_one_face_are_not_reported_as_complete(self):
        accumulator = ProbabilityAccumulator()
        p = probabilities(internal_colors())
        mask = np.arange(54) < 9
        self.assertFalse(accumulator.add(p, mask))
        mask = np.arange(54) < 18
        for _ in range(3):
            self.assertTrue(accumulator.add(p, mask))
        with self.assertRaisesRegex(RuntimeError, '覆盖不足'):
            accumulator.finish()

    def test_invalid_physics_cannot_be_fixed_without_visual_evidence(self):
        colors = internal_colors()
        colors[5], colors[10] = colors[10], colors[5]  # flip one edge
        self.assertNotEqual(CubeCorrector.verify_solvable(colors.tolist()), 0)
        accumulator = ProbabilityAccumulator()
        for _ in range(3):
            self.assertTrue(accumulator.add(probabilities(colors), np.ones(54, bool)))
        with self.assertRaises(RuntimeError):
            accumulator.finish()

    def test_health_and_job_protocol_do_not_require_bfs(self):
        with web_app.app.test_client() as client:
            state = client.get('/health').get_json()
            self.assertFalse(state['beam_search'])
            self.assertTrue(state['ok'])
            self.assertEqual(state['purpose'], 'initial_state')
            self.assertNotIn('bfs_tables', str(state))
        with tempfile.TemporaryDirectory() as temp:
            class FakeRecognizer:
                def recognize(self, video, directory, sampling, update, check_cancel):
                    check_cancel()
                    update(progress=.7, message='checking')
                    return dict(hexahedron_state=hexahedron(internal_colors()), beam_search=False)
            with patch.object(web_app, 'compute_frame_stride', return_value=dict(frame_stride=1)), patch.object(web_app, 'state_recognizer', return_value=FakeRecognizer()), patch.object(web_app, 'SESSIONS_DIR', Path(temp)):
                web_app.set_job('check', status='queued')
                web_app.run_recognition('check', Path(temp) / 'unused.mp4')
                self.assertEqual(web_app.job_snapshot('check')['status'], 'done')
                self.assertIn('hexahedron_state', web_app.job_snapshot('check')['result']['final_state'])
                with web_app.app.test_client() as client:
                    self.assertEqual(client.post('/api/jobs/check/cancel').get_json()['status'], 'canceled')
                    self.assertEqual(client.post('/api/process').status_code, 400)
                web_app.jobs.pop('check')

    def test_refinement_counts_only_new_frames(self):
        class Reader:
            def __init__(self, _): self.frame = 0
            def get(self, _): return 100
            def read(self):
                self.frame += 1
                return (True, np.zeros((4, 4, 3), np.uint8)) if self.frame <= 12 else (False, None)
            def release(self): pass
        runtime = StateRecognizer()
        runtime.backend = object()
        runtime.color = object()
        frames = []
        progress = []
        def process(current, image, K, solver, synthesizer, accumulator, skipped, log):
            frames.append(current)
            mask = np.ones(54, bool)
            mask[[2, 3, 5, 6]] = current % 4 != 0
            accumulator.add(probabilities(internal_colors()), mask)
        with tempfile.TemporaryDirectory() as temp, patch('recognition_backend.state_runtime.VideoReader', Reader), patch('recognition_backend.state_runtime.Top16GeometrySolver'), patch('recognition_backend.state_runtime.CNNSynthesizer'), patch.object(runtime, 'process_frame', side_effect=process):
            result = runtime.recognize('unused', Path(temp), dict(frame_stride=4, total_frames=12), lambda **data: progress.append(data['progress']), lambda: None)
        self.assertEqual(result['sampling_passes'], [4, 2])
        self.assertEqual(len(frames), len(set(frames)))
        self.assertEqual(result['sample_counts'][2], 3)
        self.assertEqual(progress, sorted(progress))

IDS_INV = {HEX[value]: face for face, value in IDS.items()}

if __name__ == '__main__':
    unittest.main()
