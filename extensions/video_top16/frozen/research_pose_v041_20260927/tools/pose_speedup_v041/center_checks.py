"""Input-protocol and single-center checks independent of distance-grid selection."""
import copy
import numpy as np
from .common import RUN,WORK,read,write
from .geometry import anchors,to_camera,project
from .refine import input_points

def main():
    source=WORK/'inputs/standard500/observations.jsonl'
    records=[__import__('json').loads(s) for s in source.read_text(encoding='utf-8').splitlines() if s.strip()]
    assert len(records)==500
    diffs=[];box_center_diffs=[]
    for obs in records:
        box=obs['observed_rois'][0];roi=np.asarray(box['roi'],float)
        anchor=anchors(roi);assert anchor.shape==(1,2)
        actual=(roi[:2]+roi[2:])/2
        diffs.append(float(np.linalg.norm(anchor[0]-actual)))
        assert np.allclose(roi,np.asarray(obs['observed_roi_xyxy'],float))
        box_center_diffs.append(float(np.linalg.norm(anchor[0]-(np.asarray(box['box_xyxy'][:2])+box['box_xyxy'][2:])/2)))
        data,state=input_points(obs);assert state in ('OK','LOW_INFORMATION','NO_OBSERVATIONS')
        assert len(data['xy'])==sum(len(box['points'].get(k,[])) for k in ('vertex','center'))
        # The candidate center ray is fixed only at initialization; translation stays free.
        q=to_camera(np.array([0.,0.,0.,10.,0.,0.]),anchor[0],np.asarray(obs['K']))
        homogeneous=np.asarray(obs['K'])@q[3:6]
        assert np.allclose(homogeneous[:2]/homogeneous[2],anchor[0],atol=1e-9)
        moved=q.copy();moved[3]+=.1
        h=np.asarray(obs['K'])@moved[3:6]
        assert np.linalg.norm(h[:2]/h[2]-anchor[0])>1e-5
    sample=records[0]
    no=copy.deepcopy(sample);no['observed_rois']=[];assert input_points(no)[1]=='NO_ROI'
    multi=copy.deepcopy(sample);multi['observed_rois']*=2;assert input_points(multi)[1]=='UNSUPPORTED_ROI_COUNT'
    bad=copy.deepcopy(sample);bad['observed_rois'][0]['roi']=[10,20,5,40];assert input_points(bad)[1]=='INVALID_ROI'
    empty=copy.deepcopy(sample);empty['observed_rois'][0]['points']={};assert input_points(empty)[1]=='NO_OBSERVATIONS'
    write(RUN/'P1/center_checks.json',dict(result='PASS',observations=500,anchors_per_roi=1,max_center_error_px=max(diffs),
        roi_protocol='observed_rois[0].roi xyxy; not box_xyxy',box_center_difference_median_px=float(np.median(box_center_diffs)),
        initial_ray_exact=True,continuous_translation_can_leave_ray=True,missing_multi_invalid_empty_states=True,
        distance_configuration_pending=True))
    print('CENTER_CHECKS_PASS',len(records),flush=True)
if __name__=='__main__':main()
