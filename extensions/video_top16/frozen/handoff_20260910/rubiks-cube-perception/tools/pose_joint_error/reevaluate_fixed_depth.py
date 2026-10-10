"""Reevaluate saved 512 predictions using corrected triangle depth coverage.

Freeze old main/audit candidate IDs for a paired comparison. No solver rerun.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import cv2
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import prepare_gt,score_candidate
from tools.top64_uniform_error.recall_v2.geometry_metric import candidate_geometry_state

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'artifacts/pose_joint_error_v1/20260922_run001'

def read(path):
    with path.open(encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]

def evaluate(args):
    old,gt,pred=args
    cv2.setNumThreads(1)
    scene=scene_from_gt(gt['scene'])
    prepared=prepare_gt(scene,scales=(1,))
    byid={c['candidate_id']:c for c in pred['candidates']}
    main=old['white_model']['budget_candidate_ids']
    audit=old['white_model']['audit_candidate_ids']
    checked=[];mainhit=False;audithit=False
    for cid in main+audit:
        c=byid[cid]
        if not candidate_geometry_state(c,scene.K)['valid']:
            raise ValueError('illegal stored candidate')
        score=score_candidate(scene,c,prepared)
        scope='main' if cid in main else 'audit'
        checked.append(dict(candidate_id=cid,rank=c['rank'],scope=scope,score=score))
        if score['pass']:
            mainhit=scope=='main';audithit=scope=='audit';break
    return dict(frame_key=old['frame_key'],old_hit=old['state']=='VERIFIED_HIT',
        state='VERIFIED_HIT' if mainhit else 'UNVERIFIED',main_hit=mainhit,audit_hit=audithit,
        eval_ids=prepared[1],grazing_ids=prepared[2],checked=checked,
        budget_candidate_ids=main,audit_candidate_ids=audit,
        empty_candidates=not bool(byid))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--output',type=Path,default=RUN/'p6/judge_corrected_depth_v1')
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    old=read(RUN/'p6/judge_B0_J_empirical_v1/rows.jsonl')
    gt={r['frame_key']:r for r in read(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')}
    pred={r['frame_key']:r for r in read(RUN/'p6/solve_B0/predictions.jsonl')}
    assert len(old)==len(gt)==len(pred)==512
    tasks=[(r,gt[r['frame_key']],pred[r['frame_key']]) for r in old]
    rows=[];start=time.perf_counter()
    def status(state):
        (a.output/'status.json').write_text(json.dumps(dict(state=state,completed=len(rows),expected=512)),encoding='utf-8')
    status('RUNNING')
    try:
        with ProcessPoolExecutor(max_workers=a.workers) as pool, (a.output/'rows.jsonl').open('x',encoding='utf-8') as f:
            for row in pool.map(evaluate,tasks,chunksize=1):
                rows.append(row);f.write(json.dumps(row)+'\n');f.flush()
                if len(rows)%16==0:
                    status('RUNNING')
                    print(json.dumps(dict(done=len(rows),hits=sum(r['main_hit'] for r in rows),elapsed_s=round(time.perf_counter()-start))),flush=True)
        hits=sum(r['main_hit'] for r in rows)
        summary=dict(total=512,old_hits=sum(r['old_hit'] for r in rows),hits=hits,rate=hits/512,
            new_hits=[r['frame_key'] for r in rows if r['main_hit'] and not r['old_hit']],
            lost_hits=[r['frame_key'] for r in rows if r['old_hit'] and not r['main_hit']],
            audit_only=[r['frame_key'] for r in rows if r['audit_hit']],
            empty_frames=[r['frame_key'] for r in rows if r['empty_candidates']],
            elapsed_s=time.perf_counter()-start,
            method='unrounded triangle coverage at native integer pixel samples; existing facelet pixel fill unchanged',
            candidate_selection='identical saved main <=4 and saved audit <=4 IDs; original Top16 unchanged',
            scope='frozen synthetic J_empirical_v1, not unseen real-video accuracy')
        (a.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        status('COMPLETE');print(json.dumps(summary),flush=True)
    except BaseException:
        status('FAILED');raise

if __name__=='__main__':main()
