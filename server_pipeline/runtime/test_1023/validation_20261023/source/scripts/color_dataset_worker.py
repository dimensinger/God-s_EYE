"""数据集专用近距离Top16工作进程；不修改生产C的距离域。"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXT=ROOT/'extensions/video_top16'
sys.path.insert(0,str(EXT))
from pose_runtime import PoseRuntime,FusedLookupIndex
import numpy as np
from types import SimpleNamespace
import os
old_init=PoseRuntime.__init__
def initialize(self,minimum_distance=2.):
    old_init(self,minimum_distance=2.)
    library=Path(os.environ['COLOR_DATASET_NEAR_LIBRARY'])
    config=Path(os.environ['COLOR_DATASET_NEAR_CONFIG'])
    self.base.context=SimpleNamespace(config=config,library=library)
    idx=FusedLookupIndex(library,distance_range=(2.,20.))
    def exact(ids,points,kind,fx):
        import cost_variant as cv
        loss_out=np.zeros(len(ids));ids=np.asarray(ids,int)
        for start in range(0,len(ids),8192):
            chosen=ids[start:start+8192];loss=np.zeros(len(chosen))
            for p,k in zip(points,kind):
                lo,hi=(0,8) if k==0 else (8,14)
                distances=np.linalg.norm(idx.xy[chosen,lo:hi]-p,axis=-1)
                distances=np.min(np.where(idx.mask[chosen,lo:hi],distances,np.inf),axis=1)*fx
                loss+=np.where(distances<40.,cv.rho(distances),256.)
            loss_out[start:start+8192]=loss
        return loss_out
    idx._exact_scores=exact;self.base.index=idx
PoseRuntime.__init__=initialize
from worker import serve
if __name__=='__main__':serve()
