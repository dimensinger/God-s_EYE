import tempfile
import unittest
from pathlib import Path
import numpy as np
from core.module_d_state.video_palette import fit_palette, VideoPalette
from core.module_d_state.bitboard_synthesizer import STD_LAB_PALETTE

def six_color_samples():
    rng=np.random.default_rng(1)
    return [dict(frame_id=j%4,facelet=c,lab=(STD_LAB_PALETTE[c]+rng.normal(0,.2,3)).tolist())
            for c in range(6) for j in range(20)]

class PaletteTests(unittest.TestCase):
    def test_fit_and_roundtrip(self):
        model,labels=fit_palette(six_color_samples())
        np.testing.assert_array_equal(labels,np.repeat(np.arange(6),20))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'palette.json';model.save(path);other=VideoPalette.load(path)
            np.testing.assert_array_equal(model.centers,other.centers)
    def test_missing_empty_and_overlap(self):
        for samples in [[],six_color_samples()[:100]]:
            with self.assertRaises(ValueError):fit_palette(samples)
        model,_=fit_palette(six_color_samples());model.centers[5]=model.centers[4]
        with self.assertRaisesRegex(ValueError,'overlapping'):model.validate()
    def test_insufficient_frame_coverage(self):
        samples=six_color_samples()
        for sample in samples:sample['frame_id']=0
        with self.assertRaisesRegex(ValueError,'support'):fit_palette(samples)
