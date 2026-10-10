"""Register disjoint scene-seed ranges before any independent sample is drawn."""
import json
from pathlib import Path
from .common import ROOT,RUN,load,dump

def main():
    roots=[ROOT/'artifacts/pose_joint_error_v1',ROOT/'artifacts/pose_joint_error_v2',RUN]
    files=sorted({p for root in roots if root.exists() for p in root.rglob('hidden_gt.jsonl')})
    seen=set();inventory=[]
    for path in files:
        count=0;recognized=0
        with path.open(encoding='utf-8-sig') as handle:
            for line in handle:
                if not line.strip(): continue
                record=json.loads(line);scene=record.get('scene',record);count+=1
                if 'seed' in scene: seen.add(int(scene['seed']));recognized+=1
        inventory.append(dict(path=str(path),rows=count,recognized_scene_seeds=recognized))
    active=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    development={int(r['scene']['seed']) for r in load(active/'hidden_gt.jsonl')}
    old=set(range(2026092341,2026092341+512))
    start=202609240001;error=202709240017;proposed=set(range(start,start+512))
    assert not proposed.intersection(seen), 'Proposed scene interval already used'
    result=dict(state='RESERVED_NOT_GENERATED',count=512,geometry_seed=start,error_seed=error,
        geometry_seed_last=start+511,old_plan_geometry_seed=2026092341,
        old_plan_overlap_with_development=len(old.intersection(development)),
        proposed_overlap_with_known_scenes=len(proposed.intersection(seen)),
        known_unique_scene_seeds=len(seen),inspected_files=inventory,
        scope='Known joint-error v1/v2 and MJP run hidden_gt files; no independence claim for real training videos')
    dump(RUN/'p5/seed_reservation.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='inspected_files'},ensure_ascii=False),flush=True)
if __name__=='__main__': main()
