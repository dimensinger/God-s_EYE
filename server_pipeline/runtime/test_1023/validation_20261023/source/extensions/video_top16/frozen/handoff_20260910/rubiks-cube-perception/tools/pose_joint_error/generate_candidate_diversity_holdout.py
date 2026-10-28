"""Generate the frozen 256-frame empirical-error holdout for this experiment."""
import json
from tools.pose_joint_error.reevaluate_four_conditions import RUN
from tools.pose_joint_error.build_p2_simulation import (
    build_scene_rows,matched_record_pools,read_jsonl,write_jsonl,write_json)

def main():
 cfg=dict(count=256,source_split='confirmation',geometry_seed=2026092301,
          disturbance_seed=2026092301)
 frames=read_jsonl(RUN/'p1/frame_error_bank.jsonl');by_video,by_split=matched_record_pools(frames)
 observations,hidden,migrations=build_scene_rows(
     'candidate_diversity_holdout',cfg,frames,by_video,by_split)
 out=RUN/'p6/candidate_diversity_20ms_v1/holdout256';out.mkdir(parents=True,exist_ok=False)
 group='J_empirical_v1';write_jsonl(out/'observations.jsonl',observations[group]);write_jsonl(out/'hidden_gt.jsonl',hidden[group]);write_jsonl(out/'migration_rows.jsonl',migrations)
 write_json(out/'config.json',{**cfg,'group':group,'purpose':'single-use final check','gt_isolation':'hidden_gt is evaluation-only'})
 print(json.dumps(dict(output=str(out),observations=len(observations[group]),gt=len(hidden[group]),migrations=len(migrations))))

if __name__=='__main__':main()
