import tempfile
import unittest
from pathlib import Path
import numpy as np
from core.pipeline.geometry_cache import GeometryWriter, GeometryCache
from core.pipeline.observation import FrameObservation
from core.pipeline.diagnostics import FrameDiagnostic

class CacheTests(unittest.TestCase):
    def test_replay_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'video';video.write_bytes(b'fixture')
            image=np.zeros((10,10,3),np.uint8)
            obs=FrameObservation(0,image,image[:,:,0],source_frame_id=1,source_timestamp_s=1.)
            writer=GeometryWriter(root/'cache',video,np.eye(3));writer.append(FrameDiagnostic(obs),False)
            with self.assertRaises(ValueError): GeometryCache(root/'cache')
            writer.finish();cache=GeometryCache(root/'cache',video,np.eye(3))
            class Reader:
                last_timestamp_s=-1
                def read(self): self.last_timestamp_s+=1;return True,image
                def release(self): pass
            self.assertEqual(len(list(cache.decode(video,lambda _:Reader()))),1)
            image[0,0]=1
            with self.assertRaisesRegex(ValueError,'decoded frame'): list(cache.decode(video,lambda _:Reader()))
            with self.assertRaisesRegex(ValueError,'camera'): GeometryCache(root/'cache',video,np.eye(3)*2)
            video.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'fingerprint'): GeometryCache(root/'cache',video)
    def test_empty_selection_never_opens_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'v';video.write_bytes(b'fixture')
            writer=GeometryWriter(root/'cache',video,np.eye(3));writer.finish()
            cache=GeometryCache(root/'cache')
            def forbidden(_):raise AssertionError('reader opened for empty selection')
            self.assertEqual(list(cache.decode(video,forbidden,set())),[])
