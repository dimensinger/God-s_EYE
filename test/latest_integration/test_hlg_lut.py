"""穷举256级通道输入验证查表舍入；帧级验证另跑完整视频。"""
import unittest
import numpy as np
import colour
class LUTTests(unittest.TestCase):
    def test_exact_channel_values(self):
        values=np.arange(256,dtype=np.uint8)
        lut=colour.models.oetf_inverse_BT2100_HLG(values.astype(np.float32)/255.0)
        image=np.tile(values,(3,2,1)).transpose(1,2,0)
        reference=colour.models.oetf_inverse_BT2100_HLG(image.astype(np.float32)/255.0)
        np.testing.assert_array_equal(reference,lut[image])
