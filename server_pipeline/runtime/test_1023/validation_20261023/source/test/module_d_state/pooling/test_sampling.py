import unittest
import numpy as np
from core.pipeline.observation import FrameObservation
from core.module_d_state.bitboard_synthesizer import sample_observation

class SamplingTests(unittest.TestCase):
    def test_projected_uniform_cube(self):
        image = np.full((200, 200, 3), (40, 50, 200), np.uint8)
        obs = FrameObservation(0, image, image[:, :, 0], cube_bbox=(0, 0, 200, 200),
                               cube_mask=np.full((200,200),255,np.uint8),
                               rvec=np.array([[.4],[.6],[0.]]), tvec=np.array([[0.],[0.],[10.]]),
                               axis='z', theta1_deg=0., theta2_deg=0.)
        samples = sample_observation(obs, np.array([[300.,0,100],[0,300,100],[0,0,1]]))
        self.assertTrue(samples.valid.any())
        np.testing.assert_allclose(samples.confidences, samples.dominant_fraction)
        self.assertTrue(np.all(samples.cosines[samples.valid] > 0))
        self.assertTrue(all(len(samples.pixels[i]) >= 5 for i in np.flatnonzero(samples.valid)))
        self.assertIsNone(obs.colors_array)
