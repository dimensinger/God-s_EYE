"""检验新架构输出/反传及混帧与时间隔离划分。"""
import json
import unittest
from pathlib import Path
import numpy as np
import torch
from .architectures import MODELS
from .ablation import split_rows,copy_score
from .model import loss_function

class AblationTest(unittest.TestCase):
    def test_architecture_gradients(self):
        torch.set_num_threads(2)
        for name,factory in MODELS.items():
            with self.subTest(name=name):
                model=factory();color,accept=model(torch.rand(2,3,192,192))
                self.assertEqual(color.shape,(2,54,6));self.assertEqual(accept.shape,(2,54))
                labels=torch.full((2,54),7);labels[:,:12]=torch.arange(12)%6
                loss=loss_function(color,accept,labels,torch.ones(2,54));loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
    def test_splits(self):
        rows=[dict(id=f'{v}{i}',video=v,timestamp_s=i*.25,image_sha256=f'{v}{i}') for v in ['a','b','c'] for i in range(100)]
        for mode in ['mixed','temporal']:
            tr,va,te,g=split_rows(rows,mode)
            self.assertEqual(split_rows(rows,mode),(tr,va,te,g))
            for ids in [tr,va,te]:self.assertEqual({rows[i]['video'] for i in ids},{'a','b','c'})
            self.assertFalse(set(tr)&set(te))
            if mode=='temporal':
                for left,right in [(tr,va),(va,te),(tr,te)]:
                    for i in left:
                        for j in right:
                            if rows[i]['video']==rows[j]['video']:self.assertGreater(abs(rows[i]['timestamp_s']-rows[j]['timestamp_s']),1)
    def test_copy_unknown_is_wrong(self):
        truth=np.zeros((1,54),int);prediction=np.full((1,54),7)
        self.assertEqual(copy_score(prediction,truth)['noncenter_color_agreement'],0)

if __name__=='__main__':unittest.main()
