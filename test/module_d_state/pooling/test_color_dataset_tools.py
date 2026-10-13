"""跨视频划分和小分类器的基本契约。"""
import unittest,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
from train_color_patch_model import SmallColorNet,split_source,NAMES,predict

class DatasetToolsTests(unittest.TestCase):
    def test_small_model_seven_logits(self):
        model=SmallColorNet();model.eval()
        self.assertLess(sum(p.numel() for p in model.parameters()),10000)
        self.assertEqual(tuple(model(torch.zeros(2,4,64,64)).shape),(2,7))
    def test_video_split_and_temporal_guard(self):
        rows=[dict(id=f'{video}_{i}',video=video,timestamp_s=i/10) for video in ['a','b'] for i in range(100)]
        train,val,blocks=split_source(rows,'a')
        self.assertTrue(train and val)
        self.assertTrue(all(r['video']=='a' for r in train+val))
        self.assertFalse({r['id'] for r in train}&{r['id'] for r in val})
        for r in train:
            self.assertNotIn(int(r['timestamp_s']//1),blocks)
            for block in blocks:
                self.assertGreater(abs(r['timestamp_s']-block),.12)
                self.assertGreater(abs(r['timestamp_s']-(block+1)),.12)
    def test_abstention_is_counted_in_metrics(self):
        class FixedModel(torch.nn.Module):
            def forward(self, images):
                logits=torch.zeros(3,7)
                logits[0,0]=10  # 正确白色
                logits[1,6]=10  # 真实红色弃权
                logits[2,6]=10  # 正确不确定
                return logits
        metrics,rows=predict(FixedModel(),[(torch.zeros(3,4,64,64),torch.tensor([0,4,6]))],torch.device('cpu'))
        self.assertEqual(metrics['total'],3)
        self.assertAlmostEqual(metrics['accuracy'],2/3)
        self.assertEqual(metrics['known_color_coverage'],.5)
        self.assertEqual(metrics['known_color_accuracy'],1.)
        self.assertEqual(metrics['confusion'][4][6],1)
if __name__=='__main__':unittest.main()
