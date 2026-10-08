"""Isolated frozen geometry runtime. Import only inside worker processes."""
from pathlib import Path
import sys
from dataclasses import replace
from time import perf_counter
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'frozen'
for path in [BASE/'research_pose_v07_20260928',BASE/'research_pose_v06_20260928',BASE/'research_pose_v05_20260927',BASE/'research_pose_v041_20260927',BASE/'handoff_20260910/rubiks-cube-perception']:
    sys.path.insert(0,str(path))
import cost_variant as cv
from pose_camera_adapter import prepare_observation,camera_metadata
from pose_v07.common import make_pipeline,_short_same_starts
from pose_v07.phase073_budget import Budget,pose_config
from modules.v057.composition import select_composed
from pose_v06.composition_066 import OPTIONS
from L256_R40_selection import FusedLookupIndex

class PoseRuntime:
    def __init__(self,minimum_distance=5.):
        if minimum_distance not in (2.,5.):raise ValueError('Supported lower limits: baseline5 or experimental2')
        self.base=make_pipeline('M_short');b=self.base
        b.short_cfg=pose_config(b.pose_cfg,Budget('M4',True,1,4))
        b.pose_cfg['distance_range']=[minimum_distance,20.]
        b.short_cfg['distance_range']=[minimum_distance,20.]
        idx=FusedLookupIndex.__new__(FusedLookupIndex);idx.__dict__=b.index.__dict__.copy()
        def exact(ids,points,kind,fx):
            out=np.zeros(len(ids));ids=np.asarray(ids,int)
            for start in range(0,len(ids),8192):
                chosen=ids[start:start+8192];loss=np.zeros(len(chosen))
                for p,k in zip(points,kind):
                    a,z=(0,8) if k==0 else (8,14)
                    d=np.linalg.norm(idx.xy[chosen,a:z]-p,axis=-1)
                    d=np.min(np.where(idx.mask[chosen,a:z],d,np.inf),axis=1)*fx
                    loss+=np.where(d<40.,cv.rho(d),256.)
                out[start:start+8192]=loss
            return out
        idx._exact_scores=exact;b.index=idx
        b.components=replace(b.components,jacobian_fn=cv.changed_jacobian(b.components.jacobian_fn))
    def infer(self,observation):
        cv.LAMBDA=256.;t=perf_counter();current=prepare_observation(observation);ready=perf_counter()
        with cv.changed_cost():
            starts,selection=select_composed(current,self.base.context,OPTIONS,index=self.base.index)
            selected=perf_counter();prediction=_short_same_starts(self.base,current,starts)
        end=perf_counter();selection.update(camera_metadata(current))
        return prediction,selection,dict(input_ms=(ready-t)*1000,select_ms=(selected-ready)*1000,adjust_ms=(end-selected)*1000,total_ms=(end-t)*1000)
