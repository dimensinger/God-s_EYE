"""不依赖模型和视频的 A→B→C→D 编排契约。"""

import unittest

import numpy as np

from core.pipeline.interfaces import (
    BaseBitboardSynthesizer,
    BaseDetector,
    BaseGeometrySolver,
    BaseHandSegmenter,
)
from core.pipeline.orchestrator import PerceptionPipeline
from core.pipeline.observation import FrameObservation


class _Recorder:
    def __init__(self, events):
        self.events = events


class _Detector(_Recorder, BaseDetector):
    def process(self, obs, raw_labels):
        self.events.append(("A", raw_labels))
        obs.centers_2d = np.zeros((1, 2), dtype=float)


class _Segmenter(_Recorder, BaseHandSegmenter):
    def process(self, obs):
        assert obs.centers_2d is not None
        self.events.append(("B", None))
        obs.cube_mask = np.ones(obs.image_gray.shape, dtype=np.uint8)


class _Geometry(_Recorder, BaseGeometrySolver):
    def process(self, obs):
        assert obs.cube_mask is not None
        self.events.append(("C", None))
        obs.rvec = np.zeros((3, 1), dtype=float)
        obs.tvec = np.array([[0.0], [0.0], [10.0]])


class _Synthesizer(_Recorder, BaseBitboardSynthesizer):
    def process(self, obs):
        assert obs.rvec is not None and obs.tvec is not None
        self.events.append(("D", None))
        obs.colors_array = [7] * 54


class PipelineBoundaryTests(unittest.TestCase):
    def test_pipeline_preserves_order_and_one_observation(self):
        events = []
        pipeline = PerceptionPipeline(
            _Detector(events), _Segmenter(events), _Geometry(events), _Synthesizer(events)
        )
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        observation = FrameObservation(0, image, image[:, :, 0])
        result = pipeline.process_frame(observation, raw_labels="fixture")

        self.assertIs(result, observation)
        self.assertEqual(
            events, [("A", "fixture"), ("B", None), ("C", None), ("D", None)]
        )
        self.assertEqual(result.colors_array, [7] * 54)

    def test_unreliable_pose_keeps_diagnostic_pose_and_skips_d(self):
        class Rejected(_Geometry):
            def process(self, obs):
                super().process(obs)
                obs.pose_reliability={'reliable':False,'reason':'pose_explanations_ambiguous'}
        events=[]
        pipeline=PerceptionPipeline(_Detector(events),_Segmenter(events),Rejected(events),_Synthesizer(events))
        image=np.zeros((8,8,3),np.uint8)
        obs=pipeline.process_frame(FrameObservation(0,image,image[:,:,0]))
        self.assertEqual([x[0] for x in events],['A','B','C'])
        self.assertIsNotNone(obs.rvec)
        self.assertIsNone(obs.colors_array)


if __name__ == "__main__":
    unittest.main()
