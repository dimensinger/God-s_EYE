"""GT scoring is separate from the observation-only adjustment benchmark."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.pose_joint_error.reevaluate_four_conditions import RUN,read,evaluate

def main():
    out=RUN/'p6/candidate_adjustment_cost_v1'
    bench=read(out/'rows.jsonl')
    gt={r['frame_key']:r for r in read(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')}
    preds={r['frame_key']:r for r in read(RUN/'p6/solve_B0/predictions.jsonl')}
    old={r['frame_key']:r for r in read(RUN/'p6/judge_continuous_iou_all16_v2/rows.jsonl')}
    baseline={r['frame_key']:r for r in read(RUN/'p6/judge_four_conditions_v1/rows.jsonl')}
    tasks=[];labels=[]
    for frame in bench:
        key=frame['frame_key']
        for mode in ['full_periodic','middle']:
            modified=[]
            for source,entry in zip(preds[key]['candidates'],frame['candidates']):
                q=entry[mode]['q']
                modified.append(dict(source,rvec=q[:3],tvec=q[3:6],theta1_deg=float(np.degrees(q[6])),theta2_deg=float(np.degrees(q[7]))))
            tasks.append((gt[key],dict(preds[key],candidates=modified),old[key]));labels.append((mode,key))
    results=[]
    with ProcessPoolExecutor(max_workers=6) as pool,(out/'accuracy_rows.jsonl').open('w',encoding='utf-8') as f:
        for (mode,key),row in zip(labels,pool.map(evaluate,tasks)):
            result=dict(mode=mode,frame_key=key,before=baseline[key]['top16_hit'],after=row['top16_hit'],detail=row)
            results.append(result);f.write(json.dumps(result)+'\n');f.flush()
            if len(results)%16==0:print('checked',len(results),flush=True)
    summary={}
    for mode in ['full_periodic','middle']:
        rows=[r for r in results if r['mode']==mode]
        summary[mode]=dict(n=len(rows),before=sum(r['before'] for r in rows),after=sum(r['after'] for r in rows),
            gained=[r['frame_key'] for r in rows if r['after'] and not r['before']],lost=[r['frame_key'] for r in rows if r['before'] and not r['after']])
    (out/'accuracy_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
