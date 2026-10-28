"""Paired fixed-work measurement; isolates optional hint code from host drift."""
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
import evaluate_image_edge_refine_round5 as e

def main():
    out=ROOT/'artifacts/pose/image_edge_round5/paired_fixed_work'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'plan.json').exists():raise ValueError('single frozen paired experiment only')
    plan=dict(seed=20261401,cases=50,repetitions=4,order='alternate original/fast within each input',
              purpose='isolate hint implementation speed after untouched point stage also slowed across sessions',
              max_edges=4,max_joint_steps=1,max_added_ms=1000,
              scope='fixed complete edge-stage work, no 5ms early cancellation; excludes point setup, rendering and GT scoring',
              five_ms_online_acceptance=False,independent_gt=False,
              source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                (Path(__file__),ROOT/'core/pose/image_edge_refine.py',ROOT/'core/perception/grid_hints_fast_round5.py')})
    (out/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf8')
    cv2.setNumThreads(1)
    rng=np.random.default_rng(plan['seed']); rows=[]
    configs=[e.ImageEdgeRefineConfig(max_edges=4,max_joint_steps=1,max_added_ms=1000,experimental_fast_hints=f) for f in (False,True)]
    for index in range(50):
        initial,candidates,image,mask,_,_=e.make_case(index,rng)
        b=e.FrameBudget(e.BudgetMode.WEAK,time.perf_counter(),1000,4,2)
        point,association=e.point_candidate(initial,candidates,b)
        reports={0:[],1:[]}; final={}
        for repeat in range(-1,4):
            for arm in ((0,1) if (index+repeat)%2==0 else (1,0)):
                budget=e.FrameBudget(e.BudgetMode.WEAK,time.perf_counter(),1000,4,2)
                budget.reserve_full_refinement() # This comparison begins after the common point result.
                r=e.refine_point_candidate_with_image_edges(point,candidates,association,e.legacy.CAMERA,
                    budget=budget,measurement_timestamp_s=4.,image=image,visible_probability=mask,
                    image_timestamp_s=4.,mask_timestamp_s=4.,config=configs[arm])
                if r.deadline_exceeded or r.added_window_exceeded:raise RuntimeError('fixed work interrupted')
                if repeat>=0:reports[arm].append({'total_ms':r.added_ms,**r.stage_timings_ms})
                final[arm]=r
            for attr in ('rotation','translation','theta_rad'):
                if not np.array_equal(getattr(final[0].selected.state,attr),getattr(final[1].selected.state,attr)):
                    raise AssertionError('paired complete state differs')
        rows.append(dict(case_index=index,input_sha256=hashlib.sha256(image.tobytes()+mask.tobytes()+
                    np.array([c.xy_full_px for c in candidates]).tobytes()).hexdigest(),
                    original=reports[0],fast=reports[1],final_state_exactly_equal=True))
    summary={}
    for arm in ('original','fast'):
        summary[arm]={k:e.percentiles([v[k] for row in rows for v in row[arm]]) for k in rows[0][arm][0]}
    previous=json.loads((out.parent/'fast_equivalent4_one_step.json').read_text(encoding='utf8'))
    assert [r['input_sha256'] for r in rows]==[r['input_sha256'] for r in previous['records']]
    paired_savings=[np.median([v['total_ms'] for v in r['original']])-np.median([v['total_ms'] for v in r['fast']]) for r in rows]
    report=dict(plan=plan,summary=summary,paired_case_median_saving_ms=e.percentiles(paired_savings),
                all50_input_hashes_match=True,all50_final_states_exactly_equal=True,records=rows)
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('records','plan')}))

if __name__=='__main__':main()
