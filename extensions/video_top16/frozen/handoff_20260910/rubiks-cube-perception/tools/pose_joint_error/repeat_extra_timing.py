"""Quiet single-process repeats of the isolated bounded post-processing time."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np
from tools.pose_joint_error.reevaluate_four_conditions import RUN,read
from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.top64_uniform_error.solver import solve_observation
from tools.a192_pose_iou_validation.d4_adapter import _modules

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--frame',required=True);ap.add_argument('--repeats',type=int,default=10);ap.add_argument('--config',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 cv2.setNumThreads(1);_modules();cfg=json.loads(Path(a.config).read_text());obs=next(x for x in read(RUN/'p2/confirmation/J_observed_replacements_v1/observations.jsonl') if x['frame_key'].split(':')[1]==a.frame);assert len(obs['observed_rois'])==1;record=sub_observation(obs,obs['observed_rois'][0]);rows=[]
 for i in range(a.repeats):
  start=time.perf_counter_ns();result=solve_observation(record,cfg);wall=(time.perf_counter_ns()-start)/1e6;rows.append(dict(repeat=i,wall_ms=wall,extra_ms=result['generation']['candidate_diversity_extra_ms'],sweep=result['generation']['middle_angle_sweep']));print(json.dumps(rows[-1]),flush=True)
 values=np.asarray([x['extra_ms'] for x in rows]);report=dict(frame=a.frame,repeats=a.repeats,rows=rows,extra_ms=dict(p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95)),maximum=float(values.max())))
 Path(a.output).write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__':main()
