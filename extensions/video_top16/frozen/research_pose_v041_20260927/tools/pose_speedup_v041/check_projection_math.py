"""Validate cached ray projection and visibility before A_proj evaluation."""
import json
import numpy as np
from .common import WORK,RUN,write
from .geometry import anchors,ray_rotation,to_camera,project,visible

def main():
    data=WORK/'inputs/size_trial500_d5_20_57mm_f1920'
    obs=[json.loads(x) for x in (data/'observations.jsonl').read_text().splitlines()]
    library=RUN/'P2/M0_d5_40';core=np.load(library/'core.npy',mmap_mode='r')
    xy=np.load(library/'xy.npy',mmap_mode='r');mask=np.load(library/'mask.npy',mmap_mode='r')
    worst=0.;checks=0
    for i in (0,53,98,261):
        o=obs[i];K=np.array(o['K']);anchor=anchors(o['observed_rois'][0]['roi'])[0];Q=ray_rotation(anchor,K)
        for j in (0,5432,87654,294911):
            q=to_camera(core[j],anchor,K);direct,_=project(q,K)
            rays=np.c_[xy[j],np.ones(14)]@Q;h=rays@K.T;cached=h[:,:2]/h[:,2,None]
            valid=mask[j].copy();worst=max(worst,float(np.max(np.abs(cached[valid]-direct[valid]))))
            valid&=(h[:,2]>0)&(cached[:,0]>=0)&(cached[:,0]<1280)&(cached[:,1]>=0)&(cached[:,1]<720)
            assert np.array_equal(valid,visible(q,K,(1280,720)))
            checks+=1
    assert worst<1e-7
    report=dict(projection_visibility_checks=checks,max_projection_difference_px=worst)
    write(WORK/'artifacts/pose_speedup_v041/20260927_f1920_pipeline/projection_math_check.json',report)
    print(report)
if __name__=='__main__':main()
