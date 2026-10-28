"""Exhaustive RGB8 lookup: original HLG arithmetic, no interpolation/quantization."""
import time
import numpy as np

TABLE = None
BUILD_SECONDS = 0.

def install():
    from core.shared.video_reader import VideoReader
    original = VideoReader._frame_to_bgr
    def convert(self, frame):
        global TABLE, BUILD_SECONDS
        if not self._needs_conversion:
            return original(self, frame)
        if TABLE is None:
            import colour
            start = time.perf_counter()
            values = np.arange(256, dtype=np.uint8).astype(np.float32) / 255.0
            inverse = colour.models.oetf_inverse_BT2100_HLG(values)
            TABLE = np.empty((256**3, 3), dtype=np.uint8)
            for start_index in range(0, 256**3, 256**2):
                ids = np.arange(start_index, start_index+256**2, dtype=np.uint32)
                rgb = np.stack((ids >> 16, (ids >> 8) & 255, ids & 255), axis=1)
                x = colour.RGB_to_RGB(inverse[rgb], self._cs_2020, self._cs_709)
                # The original soft clipping is immediately clipped to [0,1].
                # Keep all arithmetic anyway so equivalence is directly auditable.
                x = np.clip(x, -.05, 1.05)
                over, under = x > 1., x < 0.
                x[over] = 1.+.05*np.tanh((x[over]-1.)/.05)
                x[under] = -.05*np.tanh(-x[under]/.05)
                y = colour.models.oetf_BT709(np.clip(x, 0., 1.))
                TABLE[start_index:start_index+256**2] = np.clip(y*255., 0., 255.).astype(np.uint8)[:, ::-1]
            BUILD_SECONDS = time.perf_counter()-start
        rgb = frame.to_ndarray(format='rgb24')
        ids = rgb[:,:,0].astype(np.uint32)
        ids <<= 16
        ids |= rgb[:,:,1].astype(np.uint32) << 8
        ids |= rgb[:,:,2]
        return TABLE[ids]
    VideoReader._frame_to_bgr = convert
