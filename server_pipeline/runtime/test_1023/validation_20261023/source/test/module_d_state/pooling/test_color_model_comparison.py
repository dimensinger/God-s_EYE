"""80/20实验按帧隔离和特征/模型输入契约。"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
from train_color_model_comparison import fixed_split,color_features,MODELS,NAMES,metrics


class ComparisonTests(unittest.TestCase):
    def test_frame_group_split_is_reproducible(self):
        rows=[dict(id=f'{video}_{frame}_{color}',video=video,source_frame_id=frame,label=color) for video in ['a','b'] for frame in range(50) for color in NAMES]
        train,val,seed=fixed_split(rows)
        self.assertEqual((train,val,seed),fixed_split(rows))
        self.assertEqual(len(val),140)
        self.assertFalse({(rows[i]['video'],rows[i]['source_frame_id']) for i in train}&{(rows[i]['video'],rows[i]['source_frame_id']) for i in val})
        self.assertEqual(set(train)|set(val),set(range(len(rows))))

    def test_empty_mask_features_and_all_models_are_finite(self):
        torch.set_num_threads(2)
        features=color_features(np.zeros((4,6,3),np.uint8),np.zeros((4,6),np.uint8))
        self.assertTrue(np.isfinite(features).all())
        for constructor in MODELS.values():
            model=constructor(len(features));model.eval()
            logits=model(torch.zeros(2,4,64,64),torch.zeros(2,len(features)))
            self.assertEqual(tuple(logits.shape),(2,7))
            self.assertTrue(torch.isfinite(logits).all())

    def test_selective_accuracy_and_coverage_have_separate_denominators(self):
        # 真白正确，真红弃权，真uncertain误判蓝：条件准确率1，覆盖率1/2。
        result=metrics(np.eye(7)[[0,6,3]],np.array([0,4,6]))
        self.assertEqual(result['known_color_correct_fraction'],.5)
        self.assertEqual(result['known_color_coverage'],.5)
        self.assertEqual(result['known_color_accuracy'],1.)
        self.assertAlmostEqual(result['accuracy'],1/3)


if __name__=='__main__':unittest.main()
