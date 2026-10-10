"""Offline-only replay of regression cases; never creates per-frame solver rules."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import json
from pathlib import Path
from .common import RUN,load,dump
from . import mixed_supplement
from tools.pose_joint_error.run_visibility_validation import judge

def main():
    parent=RUN/'p4/full500_M_supplement_U_v1';summary=json.loads((parent/'summary.json').read_text())
    base={r['frame_key']:r for r in load(RUN/'p3/baseline_full500_v1/results.jsonl')}
    new={r['frame_key']:r for r in load(parent/'results.jsonl')}
    comp={r['frame_key']:r for r in load(parent/'components/M_supplement/results.jsonl')}
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    obs={r['frame_key']:r for r in load(data/'observations.jsonl')}
    gt={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    results=[]
    for key in summary['losses'][:8]:
        reference_rank=base[key]['judge']['first_hit_rank'];reference=base[key]['prediction']['candidates'][reference_rank-1]
        traces=[];old=mixed_supplement.spread
        def trace(candidates,K,protected=()):
            selected=old(candidates,K,protected=protected)
            traces.append(dict(input_ids=[c['candidate_id'] for c in candidates],
                output_ids=[c['candidate_id'] for c in selected],protected_ids=[c['candidate_id'] for c in protected[:4]],
                candidates=[dict(candidate_id=c['candidate_id'],support=c['observation_support'],cost=c['point_cost']) for c in candidates]))
            return selected
        mixed_supplement.spread=trace
        try:
            values,diagnostics=mixed_supplement.predict(obs[key],base[key])
        finally:
            mixed_supplement.spread=old
        chosen=values['M_supplement_U']['candidates']
        saved_ids=[c['candidate_id'] for c in new[key]['prediction']['candidates']]
        current_ids=[c['candidate_id'] for c in chosen]
        before=comp[key]['judge']['first_hit_rank']
        known_pass=comp[key]['prediction']['candidates'][before-1]
        result=dict(frame_key=key,baseline_first_hit_rank=reference_rank,
            component_first_hit_rank=before,known_passing_candidate=known_pass,
            baseline_known_pass=reference,replayed_ids_equal=current_ids==saved_ids,
            known_pass_present_after=known_pass['candidate_id'] in current_ids,
            traces=traces,diagnostics=diagnostics,
            replay_judge=judge(gt[key],dict(candidates=chosen)))
        results.append(result)
    out=RUN/'p4/regression_audit_v1'
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'results.json',results)
    brief=[dict(frame_key=r['frame_key'],baseline_rank=r['baseline_first_hit_rank'],
        component_rank=r['component_first_hit_rank'],replay_equal=r['replayed_ids_equal'],
        retained=r['known_pass_present_after'],trace_sizes=[len(t['input_ids']) for t in r['traces']],
        support=r['known_passing_candidate']['observation_support'],
        cost=r['known_passing_candidate']['point_cost']) for r in results]
    dump(out/'summary.json',brief)
    print(json.dumps(brief),flush=True)
if __name__=='__main__': main()
