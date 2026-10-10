"""新主管线的逐帧覆盖、截取与解码失败诊断。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from core.pipeline.preprocess import process_video

class SequentialPreprocessTests(unittest.TestCase):
    def exercise(self,count,limit=0,decode_error=False,start=0.):
        class Reader:
            position=0;released=False;seek=None
            def get(self,prop):return 60. if prop==5 else count
            def set(self,prop,value):self.seek=value
            def read(self):
                if decode_error and self.position==1:raise ValueError('decode failed')
                if self.position==count:return False,None
                image=np.full((12,12,3),self.position,np.uint8);self.position+=1
                return True,image
            def release(self):self.released=True
        reader=Reader();seen=[]
        class Backend:
            last_record=None
        class Detector:
            def __init__(self,backend):pass
            def process(self,obs):obs.cube_bbox=(0,0,12,12)
        class Segmenter:
            def process(self,obs):obs.cube_mask=np.full((12,12),255,np.uint8)
        def cd(context,*args):
            seen.append(context.obs.frame_id)
            self.assertEqual(context.obs.image_bgr[0,0,0],context.obs.frame_id)
            context.obs.pose_reliability=dict(reliable=True)
            context.status='passed';context.stage='save'
            return True
        with tempfile.TemporaryDirectory() as tmp:
            with patch('extensions.video_top16.adapter.VideoTop16Detector',Detector), \
                 patch('core.pipeline.preprocess.BitboardSynthesizer'), \
                 patch('core.pipeline.preprocess.process_observation',side_effect=cd):
                ok=process_video('video',Path(tmp),'seg','stats',np.eye(3),
                                 diagnostics=True,max_frames=limit,start_seconds=start,
                                 reader_factory=lambda _:reader,detector_backend=Backend(),segmenter=Segmenter())
            summary=json.loads((Path(tmp)/'timing_summary.json').read_text())
            index=(Path(tmp)/'frame_index.txt').read_text()
            records=[json.loads(p.read_text()) for p in sorted((Path(tmp)/'diagnostics').glob('*.json'))]
        return ok,seen,index,summary,records,reader
    def test_every_frame_once(self):
        ok,seen,index,s,records,r=self.exercise(10)
        self.assertTrue(ok);self.assertEqual(seen,list(range(10)))
        self.assertEqual(index,','.join(map(str,range(10))))
        self.assertEqual(s['diagnostic_images'],10);self.assertTrue(r.released)
    def test_limit_is_exact(self):
        _,seen,_,s,_,_=self.exercise(10,limit=5)
        self.assertEqual(seen,list(range(5)));self.assertEqual(s['processed_frames'],5)
    def test_empty_video(self):
        ok,seen,index,s,_,r=self.exercise(0)
        self.assertFalse(ok);self.assertEqual(seen,[]);self.assertEqual(index,'')
        self.assertIsNone(s['wall_seconds_per_processed_frame']);self.assertTrue(r.released)
    def test_start_seconds_seeks_once(self):
        *_,reader=self.exercise(2,start=3.)
        self.assertEqual(reader.seek,180)
    def test_decode_failure_is_recorded_and_reader_released(self):
        _,_,_,s,records,r=self.exercise(3,decode_error=True)
        self.assertTrue(r.released);self.assertEqual(s['diagnostic_images'],2)
        self.assertEqual(records[1]['stage'],'input');self.assertEqual(records[1]['status'],'error')
        self.assertEqual(s['failure_counts']['decode_exception'],1)

if __name__=='__main__':unittest.main()
