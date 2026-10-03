"""顺序预处理的覆盖、截断与空视频回归。"""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import run


class SequentialPreprocessTests(unittest.TestCase):
    def exercise(self, count, limit=0):
        class Reader:
            def __init__(self):
                self.position = 0
                self.released = False

            def get(self, prop):
                return count

            def read(self):
                if self.position == count:
                    return False, None
                image = np.full((2, 2, 3), self.position, dtype=np.uint8)
                self.position += 1
                return True, image

            def set(self, *args):
                raise AssertionError('顺序读取不得 seek')

            def release(self):
                self.released = True

        reader = Reader()
        batches = []

        def process_batch(fids, video, out, det, seg, K, mahal,
                          reliable, diag, logger, pre_read_frames=None):
            batches.append(list(fids))
            for fid in fids:
                self.assertEqual(int(pre_read_frames[fid][0, 0, 0]), fid)
            reliable.extend(fids)
            return {'ok': len(fids), 'ab_fail': 0, 'cd_fail': 0,
                    'cached': 0, 'timing': {}, 'cd_details': []}

        detector_module = types.ModuleType('detector')
        detector_module.YOLODetector = lambda *a, **k: object()
        segmenter_module = types.ModuleType('segmenter')
        segmenter_module.YOLOCubeSegmenter = lambda *a, **k: object()
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(sys.modules, {
                'core.module_a_detection.detector_yolo': detector_module,
                'core.module_b_segmentation.segmenter_hand': segmenter_module,
            }), patch.object(run, '_open_video', return_value=reader), \
                    patch.object(run, '_process_batch', side_effect=process_batch):
                ok = run.step_preprocess('video', Path(temp), 'kp', 'seg',
                                         'mahal', np.eye(3), batch_size=4,
                                         max_valid_frames=limit)
            index = (Path(temp) / 'frame_index.txt').read_text()
            summary = json.loads((Path(temp) / 'timing_summary.json').read_text())
        self.assertTrue(reader.released)
        return ok, batches, index, summary

    def test_every_frame_once_and_final_partial_batch(self):
        ok, batches, index, summary = self.exercise(10)
        self.assertTrue(ok)
        self.assertEqual(batches, [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]])
        self.assertEqual(index, ','.join(map(str, range(10))))
        self.assertEqual(summary['processed_frames'], 10)
        self.assertEqual(summary['reliable_frames'], 10)

    def test_frame_limit_is_exact(self):
        ok, batches, _, summary = self.exercise(10, limit=5)
        self.assertEqual(batches, [[0, 1, 2, 3], [4]])
        self.assertEqual(summary['processed_frames'], 5)

    def test_empty_video_keeps_report_and_does_not_crash(self):
        ok, batches, index, summary = self.exercise(0)
        self.assertFalse(ok)
        self.assertEqual(batches, [])
        self.assertEqual(index, '')
        self.assertIsNone(summary['wall_seconds_per_processed_frame'])


if __name__ == '__main__':
    unittest.main()
