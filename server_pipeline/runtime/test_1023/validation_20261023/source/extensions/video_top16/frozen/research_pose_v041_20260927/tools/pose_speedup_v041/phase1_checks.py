"""Checks specific to v0.4.1 center and distance contract."""
import numpy as np
from .common import CONFIG,RUN,WORK,read,write
from .geometry import anchors,to_camera
from .refine import input_points,in_distance_domain
from .axis_adapter import check_scene_geometry

def main():
    import json
    cfg=read(CONFIG);assert cfg['distance_range']==[5.,40.] and cfg['anchors']['count']==1
    source=WORK/'inputs/standard500'
    obs=[json.loads(x) for x in (source/'observations.jsonl').read_text(encoding='utf-8').splitlines()]
    gt=[json.loads(x) for x in (source/'hidden_gt.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(obs)==len(gt)==500
    for o,t in zip(obs,gt):
        r=np.asarray(o['observed_rois'][0]['roi']);a=anchors(r);assert a.shape==(1,2) and np.allclose(a[0],(r[:2]+r[2:])/2)
        q=to_camera(np.array([0,0,0,10.,0,0]),a[0],np.asarray(o['K']))
        v=np.asarray(o['K'])@q[3:6];assert np.allclose(v[:2]/v[2],a[0],atol=1e-9)
        assert check_scene_geometry(t['scene'])[0]
        _,state=input_points(o);assert state in ('OK','LOW_INFORMATION','NO_OBSERVATIONS')
    for value,expected in [(5,True),(40,True),(5-1e-6,False),(40+1e-6,False)]:
        assert in_distance_domain(np.r_[0,0,0,0,0,3*value,0,0],cfg)==expected
    # Euclidean range: z alone can be inside while total distance exceeds40.
    assert not in_distance_domain(np.r_[0,0,0,80,0,100,0,0],cfg)
    write(RUN/'P1/checks.json',dict(result='PASS',frames=500,one_anchor=True,anchor_exact_roi_center=True,
        geometry_axes=['x','y','z',None],axis_projection_checked=500,distance_domain=[5,40],
        true_norm_not_tz=True,lower_and_upper_bounds_checked=True,input_schema='original standard500'))
    print('P1_CHECKS_PASS',flush=True)
if __name__=='__main__':main()
