"""防止规范面内方向、未知损失和视频划分静默错误。"""
import unittest
import numpy as np
import torch
from core.module_d_state.bitboard_synthesizer import ALL_ROTATIONS
from .data import canonicalize,canonical_permutation,CENTER_COLORS,CANONICAL_POSITIONS
from .model import loss_function
from .train import partition

class ContractTest(unittest.TestCase):
    def test_all_rotations(self):
        for layout,sigma in ALL_ROTATIONS:
            labels=np.repeat([layout[i] for i in range(6)],9)
            result=canonicalize(labels,sigma)
            np.testing.assert_array_equal(result,np.repeat(CENTER_COLORS,9))
            self.assertEqual(len(set(canonical_permutation(sigma))),54)
    def test_d_orientation_and_inverse(self):
        self.assertEqual(CANONICAL_POSITIONS[27,0],1)
        values=np.arange(54)
        for _,sigma in ALL_ROTATIONS:
            dest=canonical_permutation(sigma)
            np.testing.assert_array_equal(canonicalize(values,sigma)[dest],values)
    def test_unknown_color_has_no_gradient(self):
        c=torch.randn(2,54,6,requires_grad=True);v=torch.randn(2,54,requires_grad=True)
        y=torch.full((2,54),7);y[0,0]=3
        loss_function(c,v,y,torch.ones(2,54)).backward()
        self.assertEqual(float(c.grad[1].abs().sum()),0)
        self.assertGreater(float(c.grad[0,0].abs().sum()),0)
    def test_video_holdout_and_guard(self):
        rows=[dict(video=v,timestamp_s=t,image_sha256=f'{v}-{t}') for v in ['a','b','c'] for t in range(20)]
        tr,va,te,guard=partition(rows,'c')
        self.assertTrue(all(rows[i]['video']=='c' for i in te))
        for i in tr:
            for j in va:
                if rows[i]['video']==rows[j]['video']:self.assertGreater(abs(rows[i]['timestamp_s']-rows[j]['timestamp_s']),2)

if __name__=='__main__':unittest.main()
