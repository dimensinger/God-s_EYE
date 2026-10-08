"""Deterministic interface stress inputs; no GT scoring or holdout access."""
from __future__ import annotations

import copy
import json
import time
import cv2
import numpy as np
from tools.pose_speedup_v03.l0_retrieval import Index
from tools.pose_speedup_v03.l0_solver import predict
from tools.pose_speedup_v03.phase00 import lines
from .phase00 import RUN,VALID
from .phase01 import write
from .c0_proposal import ProposalIndex

OUT=RUN/'phase05'


def prepare():
    base=copy.deepcopy(next(lines(VALID/'observations.jsonl')))
    roi=base['observed_rois'][0]
    if len(roi['points']['center'])<2 or len(roi['points']['vertex'])<3:
        raise RuntimeError('Preselected first frame does not support deterministic stress cases')
    cases={}
    cases['unchanged_first_frame']=copy.deepcopy(base)
    for name,ncenter,nvertex in [('no_center',0,None),('single_center',1,None),
                                  ('two_total_points',1,1),('empty_points',0,0)]:
        item=copy.deepcopy(base)
        pts=item['observed_rois'][0]['points']
        pts['center']=pts['center'][:ncenter]
        if nvertex is not None:pts['vertex']=pts['vertex'][:nvertex]
        cases[name]=item
    item=copy.deepcopy(base)
    points=item['observed_rois'][0]['points']['vertex']
    added=copy.deepcopy(points[0]);added['xy_full'][0]+=2.;added['xy_roi_norm'][0]+=2./(
        item['observed_rois'][0]['roi'][2]-item['observed_rois'][0]['roi'][0])
    points.append(added)
    cases['duplicate_and_extra_vertex']=item
    item=copy.deepcopy(base)
    box=item['observed_rois'][0]
    old=np.asarray(box['roi'],float)
    delta=-old[:2]
    new_box=np.r_[np.zeros(2),old[2:]-old[:2]]
    for kind in ('vertex','center'):
        for point in box['points'][kind]:
            xy=np.asarray(point['xy_full'],float)+delta
            point['xy_full']=xy.tolist()
            point['xy_roi_norm']=((xy-new_box[:2])/(new_box[2:]-new_box[:2])).tolist()
            point['xy_detector_bbox_norm']=point['xy_roi_norm']
    box['roi']=new_box.tolist()
    box['box_xyxy']=(np.asarray(box['box_xyxy'],float)+[delta[0],delta[1],delta[0],delta[1]]).tolist()
    item['observed_roi_xyxy']=new_box.tolist()
    cases['roi_at_image_edge']=item
    item=copy.deepcopy(base)
    secondary=copy.deepcopy(item['observed_rois'][0])
    secondary['roi_id']=1;secondary['role']='secondary'
    item['observed_rois'].append(secondary)
    cases['two_rois']=item
    return cases


def main():
    cv2.setNumThreads(1)
    cases=prepare()
    write(OUT/'stress_inputs.json',dict(source='first frozen dev observation, fixed transformations',
          cases=cases,gt_read=False,holdout192_read=False))
    algorithms={'B3':Index(RUN/'phase03/B3/index.npz'),
                'C1':ProposalIndex(RUN/'phase04/C1/selected_by_quality.pt')}
    rows=[]
    for name,record in cases.items():
        for variant,algorithm in algorithms.items():
            if variant=='C1':algorithm.last_details={}
            start=time.perf_counter()
            try:
                result=predict(record,algorithm)
                elapsed=1000*(time.perf_counter()-start)
                work=result.get('work_counts',{})
                if len(result['candidates'])>16 or work.get('refined_starts',0)>4:
                    raise RuntimeError('Candidate/refinement budget exceeded')
                if any(not np.isfinite(np.asarray(c['rvec']+c['tvec']+[c['theta1_deg'],c['theta2_deg']])).all()
                       for c in result['candidates']):
                    raise RuntimeError('Non-finite candidate')
                detail=algorithm.last_details if variant=='C1' else None
                if detail and detail.get('p3p_calls',0)>4:
                    raise RuntimeError('P3P call budget exceeded')
                row=dict(case=name,variant=variant,elapsed_ms=elapsed,status=result['status'],
                         candidates=len(result['candidates']),work_counts=work,
                         p3p_calls=detail.get('p3p_calls',0) if detail else None,error=None,
                         output=result)
            except Exception as exc:
                row=dict(case=name,variant=variant,elapsed_ms=1000*(time.perf_counter()-start),
                         status='EXCEPTION',candidates=0,error=dict(type=type(exc).__name__,
                                                                  message=str(exc)))
            rows.append(row)
    write(OUT/'stress_results.json',dict(cases=len(cases),runs=len(rows),rows=rows,
          judgment='interface and cost only; constructed modifications have no valid pose GT'))

if __name__=='__main__':main()
