"""Full 512-observation solve, with paired pre/post-middle candidate judging."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import cv2
from tools.pose_joint_error.reevaluate_four_conditions import RUN,ROOT,read,evaluate
from tools.pose_joint_error import run_p3_baseline as bridge
from tools.top64_uniform_error.solver import solve_observation
from tools.a192_pose_iou_validation.d4_adapter import _modules

OUT=RUN/'p6/middle_refined_full512_v1'

def initialize():
    cv2.setNumThreads(1);_modules()

def worker(task):
    observation,gt,old,cfg=task
    roi_results=[]
    def solve_roi(record,config,trace_dir,trace_key):
        result=solve_observation(record,config)
        roi_results.append(copy.deepcopy(result))
        return result
    bridge.solve_one_roi=solve_roi
    start=time.perf_counter()
    solved=bridge.solve_frame(observation,cfg,None)
    actual_ms=1000*(time.perf_counter()-start)
    result=dict(frame_key=observation['frame_key'],**solved)
    result['timings']['frame_wall_ms']=actual_ms
    stats=[r['generation']['middle_center_refinement'] for r in roi_results]
    result['middle_stats']=dict(attempted=sum(r['attempted'] for r in stats),accepted=sum(r['accepted'] for r in stats),elapsed_ms=sum(r['elapsed_ms'] for r in stats))
    # Same ROI merge code and same original rankings, with the saved pre-repair
    # candidate lists substituted. This is a comparison snapshot, no second solve.
    iterator=iter(roi_results)
    def replay(record,config,trace_dir,trace_key):
        r=copy.deepcopy(next(iterator));r['candidates']=r['generation']['before_middle_candidates'];return r
    bridge.solve_one_roi=replay
    before=dict(frame_key=observation['frame_key'],**bridge.solve_frame(observation,cfg,None))
    scored=evaluate((gt,result,old));previous=evaluate((gt,before,old))
    return dict(prediction=result,before_prediction=before,judge=scored,before_judge=previous)

def main():
    OUT.mkdir(exist_ok=False)
    cfg=json.loads((ROOT/'configs/pose/top64_uniform_error/balanced.json').read_text())
    cfg.update(periodic_angles=True,enable_middle_center_refine=True,middle_center_limit=4,record_before_middle=True)
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    obs=read(RUN/'p2/confirmation/J_empirical_v1/observations.jsonl')
    gt={r['frame_key']:r for r in read(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')}
    old={r['frame_key']:r for r in read(RUN/'p6/judge_continuous_iou_all16_v2/rows.jsonl')}
    old_four={r['frame_key']:r for r in read(RUN/'p6/judge_four_conditions_v1/rows.jsonl')}
    assert len(obs)==len(gt)==len(old)==512
    start=time.perf_counter();rows=[]
    def status(state):
        payload=dict(state=state,completed=len(rows),total=512,hits=sum(r['judge']['top16_hit'] for r in rows),before_middle_hits=sum(r['before_judge']['top16_hit'] for r in rows),elapsed_s=round(time.perf_counter()-start,1))
        (OUT/'status.json').write_text(json.dumps(payload),encoding='utf-8');return payload
    status('RUNNING')
    names={'prediction':'predictions.jsonl','before_prediction':'before_middle_predictions.jsonl','judge':'judge_rows.jsonl','before_judge':'before_middle_judge_rows.jsonl'}
    streams={k:(OUT/v).open('w',encoding='utf-8') for k,v in names.items()}
    try:
        with ProcessPoolExecutor(max_workers=6,initializer=initialize) as pool:
            futures=[pool.submit(worker,(o,gt[o['frame_key']],old[o['frame_key']],cfg)) for o in obs]
            for future in as_completed(futures):
                r=future.result();rows.append(r)
                for k,stream in streams.items():stream.write(json.dumps(r[k])+'\n');stream.flush()
                progress=status('RUNNING')
                print(json.dumps(progress),flush=True)
        assert len({r['judge']['frame_key'] for r in rows})==512
        stats=[r['prediction']['middle_stats'] for r in rows]
        def timing(values):return {str(q):float(np.quantile(values,q)) for q in [.5,.95,1.]}
        summary=dict(total=512,hits=sum(r['judge']['top16_hit'] for r in rows),old_frozen_hits=461,
            angle_fixed_before_middle_hits=sum(r['before_judge']['top16_hit'] for r in rows),
            gained_by_middle=[r['judge']['frame_key'] for r in rows if r['judge']['top16_hit'] and not r['before_judge']['top16_hit']],
            lost_by_middle=[r['judge']['frame_key'] for r in rows if not r['judge']['top16_hit'] and r['before_judge']['top16_hit']],
            gained_vs_frozen=[r['judge']['frame_key'] for r in rows if r['judge']['top16_hit'] and not old_four[r['judge']['frame_key']]['top16_hit']],
            lost_vs_frozen=[r['judge']['frame_key'] for r in rows if not r['judge']['top16_hit'] and old_four[r['judge']['frame_key']]['top16_hit']],
            failures=[r['judge']['frame_key'] for r in rows if not r['judge']['top16_hit']],
            top1_hits=sum(r['judge']['first_hit_rank']==1 for r in rows),
            attempted=sum(r['attempted'] for r in stats),accepted=sum(r['accepted'] for r in stats),
            middle_ms_quantiles=timing([r['elapsed_ms'] for r in stats]),frame_ms_quantiles_under_parallel_load=timing([r['prediction']['timings']['frame_wall_ms'] for r in rows]),
            worker_processes=6,elapsed_s=time.perf_counter()-start)
        (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');status('COMPLETE');print(json.dumps(summary),flush=True)
    except BaseException:status('FAILED');raise
    finally:
        for stream in streams.values():stream.close()

if __name__=='__main__':main()
