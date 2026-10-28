"""Reproduce two failures with intermediate records, without changing solver settings."""
import json
from tools.pose_joint_error.reevaluate_four_conditions import RUN, read
from tools.top64_uniform_error.solver import solve_observation
from tools.top64_uniform_error.recall_improve.lineage import LineageWriter,input_fingerprint

def main():
    cfg=json.loads((RUN/'p6/visibility_full512_v1/config.json').read_text())
    saved={r['frame_key']:r for r in read(RUN/'p6/visibility_full512_v1/predictions.jsonl')}
    observations=read(RUN/'p2/confirmation/J_observed_replacements_v1/observations.jsonl')
    for obs in observations:
        number=obs['frame_key'].split(':')[1]
        if number not in ('0115','0171'):continue
        assert len(obs['observed_rois'])==1
        obs={k:obs[k] for k in ('frame_key','K','image_size','vertices_xy','centers_xy','timestamp_s')}
        out=RUN/'p6/visibility19_analysis_v1'/('trace_'+number)
        if out.exists() and any(out.iterdir()):raise RuntimeError('Refusing to append duplicate trace')
        with LineageWriter(out,obs['frame_key']) as trace:
            trace.input_fp=input_fingerprint(obs)
            result=solve_observation(obs,cfg,trace)
        assert [c['candidate_id'] for c in result['candidates']]==[c['candidate_id'] for c in saved[obs['frame_key']]['candidates']]
        print(number,'reproduced exactly',flush=True)

if __name__=='__main__':main()
