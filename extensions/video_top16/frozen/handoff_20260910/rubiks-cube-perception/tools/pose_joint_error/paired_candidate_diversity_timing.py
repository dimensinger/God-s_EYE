"""Single-process alternating paired timing for baseline and bounded variants."""
import argparse,json,time
from pathlib import Path
import cv2
from tools.pose_joint_error.reevaluate_four_conditions import RUN,read
from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.top64_uniform_error.solver import solve_observation
from tools.a192_pose_iou_validation.d4_adapter import _modules

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--frames',default='0115,0171,0468');ap.add_argument('--pairs',type=int,default=3);ap.add_argument('--variant',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 cv2.setNumThreads(1);_modules()
 base=json.loads((RUN/'p6/visibility_full512_v1/config.json').read_text());variant=json.loads(Path(a.variant).read_text())
 wanted=set(a.frames.split(','));observations=[x for x in read(RUN/'p2/confirmation/J_observed_replacements_v1/observations.jsonl') if x['frame_key'].split(':')[1] in wanted]
 rows=[]
 for obs in observations:
  assert len(obs['observed_rois'])==1;record=sub_observation(obs,obs['observed_rois'][0])
  for pair in range(a.pairs):
   order=[('baseline',base),('variant',variant)] if pair%2==0 else [('variant',variant),('baseline',base)]
   result={}
   for name,cfg in order:
    started=time.perf_counter_ns();value=solve_observation(record,cfg);wall=(time.perf_counter_ns()-started)/1e6
    result[name]=dict(wall_ms=wall,solver_ms=value['timings']['total_ms'],initial_ms=value['timings']['initial_ms'],extra_ms=value['generation'].get('candidate_diversity_extra_ms',0.),candidate_ids=[x['candidate_id'] for x in value['candidates']])
   rows.append(dict(frame=obs['frame_key'].split(':')[1],pair=pair,order=[x[0] for x in order],**result));print(json.dumps(rows[-1]),flush=True)
 report=dict(frames=sorted(wanted),pairs=a.pairs,baseline_config=str(RUN/'p6/visibility_full512_v1/config.json'),variant_config=a.variant,rows=rows)
 Path(a.output).write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__':main()
