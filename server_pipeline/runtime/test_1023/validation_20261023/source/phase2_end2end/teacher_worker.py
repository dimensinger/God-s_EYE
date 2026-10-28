"""加载既有近距离模板实验；只在Phase II教师进程启用。"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'extensions/video_top16'))
import numpy as np
from types import SimpleNamespace
import pose_runtime
Original=pose_runtime.PoseRuntime

class NearRuntime(Original):
    def __init__(self,minimum_distance=2.):
        super().__init__(2.)
        directory=Path(os.environ.get('PHASE2_NEAR_ASSETS',ROOT/'output/finaltest_settings_investigation'))
        library=directory/'near_library'
        self.base.context=SimpleNamespace(config=directory/'near_config.json',library=library)
        index=pose_runtime.FusedLookupIndex(library,distance_range=(2.,20.))
        def exact(ids,points,kind,fx):
            out=np.zeros(len(ids));ids=np.asarray(ids,int)
            for start in range(0,len(ids),8192):
                chosen=ids[start:start+8192];loss=np.zeros(len(chosen))
                for point,k in zip(points,kind):
                    lo,hi=(0,8) if k==0 else (8,14)
                    d=np.linalg.norm(index.xy[chosen,lo:hi]-point,axis=-1)
                    d=np.min(np.where(index.mask[chosen,lo:hi],d,np.inf),axis=1)*fx
                    loss+=np.where(d<40.,pose_runtime.cv.rho(d),256.)
                out[start:start+8192]=loss
            return out
        index._exact_scores=exact
        self.base.index=index
pose_runtime.PoseRuntime=NearRuntime
from worker import serve
if __name__=='__main__':serve()
