"""Small continuous-GT check of actual anonymous initialization and tracking."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from .sequence_generator import generate_sequence,make_observation
from .temporal_tracker_v2 import CausalBeam
from .white_top5 import prepare_gt,score_pose
from .pool_evaluation import evaluate_frozen_pool
from .statistics import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--frames',type=int,default=20)
    parser.add_argument('--sigma-px',type=float,default=1.)
    parser.add_argument('--modes',nargs='+',default=['translation','layer','dropout'])
    parser.add_argument('--bbox-weight',type=float,default=.25)
    parser.add_argument('--motion-weight',type=float,default=.25)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config.update(record_selection_comparison=False,record_preselection=False)
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/'config.json',{'solver':config,'sigma_px':args.sigma_px,
        'modes':args.modes,'frames':args.frames,'bbox_weight':args.bbox_weight,
        'motion_weight':args.motion_weight,'scope':'development_smoke_not_final_acceptance'})
    rows=[]
    with (args.output/'rows.jsonl').open('x',encoding='utf-8') as stream:
        for mode in args.modes:
            beam = CausalBeam(config,bbox_weight=args.bbox_weight,motion_weight=args.motion_weight)
            for timestamp,scene in generate_sequence(0,2026091300,frames=args.frames,mode=mode):
                obs = make_observation(scene,timestamp,seed=2026091600+scene.scene_id,
                    sigma_px=args.sigma_px,dropout=mode=='dropout' and 8<=scene.scene_id<13)
                write_json(args.output/'observations'/f'{mode}_{scene.scene_id}.json',obs)
                start=time.perf_counter()
                result=beam.step(obs)
                solver_ms=1000*(time.perf_counter()-start)
                write_json(args.output/'unscored'/f'{mode}_{scene.scene_id}.json',result)
                start=time.perf_counter()
                gt=prepare_gt(scene)
                evaluation=evaluate_frozen_pool(result['candidates'],{},lambda o:score_pose(scene,o,gt),64)
                row={'mode':mode,'frame_id':scene.scene_id,'timestamp':timestamp,'solver_ms':solver_ms,
                    'evaluation_ms':1000*(time.perf_counter()-start),'status':result['status'],
                    'global_called':result['global_called'],'evaluation':evaluation}
                rows.append(row)
                stream.write(json.dumps(row)+'\n');stream.flush()
                write_json(args.output/'status.json',{'state':'RUNNING','completed':len(rows),
                    'last_mode':mode,'last_frame':scene.scene_id})
                print(json.dumps({'mode':mode,'frame':scene.scene_id,'status':result['status'],
                    'top64':evaluation['firsts']['native_top_k_pass'],'ms':solver_ms}),flush=True)
    summary={}
    for mode in args.modes:
        group=[r for r in rows if r['mode']==mode]
        summary[mode]={'n':len(group),'top64':sum(r['evaluation']['firsts']['native_top_k_pass'] for r in group),
            'predicted_only':sum(r['status']=='PREDICTED_ONLY' for r in group),
            'global_calls':sum(r['global_called'] for r in group),
            'solver_ms_p50_p95':np.quantile([r['solver_ms'] for r in group],[.5,.95]).tolist()}
    write_json(args.output/'summary.json',summary)
    write_json(args.output/'status.json',{'state':'COMPLETE','completed':len(rows)})


if __name__=='__main__':
    main()
