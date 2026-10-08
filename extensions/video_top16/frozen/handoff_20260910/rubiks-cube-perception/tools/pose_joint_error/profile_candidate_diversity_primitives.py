"""Read-only primitive timing for the bounded candidate-diversity plan."""
import json, os, platform, time
from pathlib import Path
import cv2
import numpy as np
import scipy
from tools.pose_joint_error.reevaluate_four_conditions import RUN,read
from tools.a192_pose_iou_validation.d4_adapter import _modules
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE,visibility_masks
from tools.a192_pose_iou_validation.robust_d4_refine import match_state,project_state
from tools.top64_uniform_error.recall_v2.geometry_metric import candidate_geometry_state

FRAMES=('0115','0171','0500','0000','0100','0200','0300','0400')

def pct(x,p):return float(np.percentile(np.asarray(x,float),p))

def main():
 out=RUN/'p6/candidate_diversity_20ms_v1';out.mkdir(parents=True,exist_ok=True)
 obs={x['frame_key'].split(':')[1]:x for x in read(RUN/'p2/confirmation/J_observed_replacements_v1/observations.jsonl')}
 pred={x['frame_key'].split(':')[1]:x for x in read(RUN/'p6/visibility_full512_v1/predictions.jsonl')}
 geometry=_modules()[2];rows=[]
 for number in FRAMES:
  o=obs[number];p=pred[number];roi=o['observed_rois'][0];v=np.asarray([x['xy_full'] for x in roi['points']['vertex']]);c=np.asarray([x['xy_full'] for x in roi['points']['center']]);K=np.asarray(o['K']);candidate=p['candidates'][0];q=np.r_[candidate['rvec'],candidate['tvec'],np.radians([candidate['theta1_deg'],candidate['theta2_deg']])]
  token=ACTIVE_IMAGE.set(tuple(o['image_size']))
  try:
   samples={k:[] for k in ('project_state','visibility_masks','match_state','candidate_geometry_state')}
   for _ in range(31):
    for name,fn in (
     ('project_state',lambda:project_state(q,K,geometry)),
     ('visibility_masks',lambda:visibility_masks(q,K,geometry)),
     ('match_state',lambda:match_state(q,v,c,K,geometry,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)),
     ('candidate_geometry_state',lambda:candidate_geometry_state(candidate,K))):
     start=time.perf_counter_ns();fn();samples[name].append((time.perf_counter_ns()-start)/1e6)
   rows.append(dict(frame=number,measurements={k:dict(warm_p50_ms=pct(x[1:],50),warm_p95_ms=pct(x[1:],95),warm_max_ms=max(x[1:]),cold_ms=x[0]) for k,x in samples.items()}))
  finally:ACTIVE_IMAGE.reset(token)
 report=dict(environment=dict(platform=platform.platform(),processor=platform.processor(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,opencv=cv2.__version__,logical_cpu_count=os.cpu_count()),frames=list(FRAMES),rows=rows,note='Single process; each primitive called 31 times per frame; first call reported separately.')
 (out/'primitive_timings.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps(report))

if __name__=='__main__':main()
