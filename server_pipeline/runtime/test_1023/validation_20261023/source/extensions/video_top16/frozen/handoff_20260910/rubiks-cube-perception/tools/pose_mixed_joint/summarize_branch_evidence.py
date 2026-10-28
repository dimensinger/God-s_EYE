"""Descriptive breakdown of frozen mixed-branch results; no online decisions."""
import json
from pathlib import Path
from .common import RUN,load,dump

def main():
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    obs={r['frame_key']:r for r in load(data/'observations.jsonl')}
    root=RUN/'p3/frozen_m_full_entries_v1';rows=load(root/'results.jsonl')
    assert len(rows)==95 and not any('exception' in r for r in rows)
    groups={};hits=[]
    for row in rows:
        o=obs[row['frame_key']];nv=len(o['vertices_xy']);nc=len(o['centers_xy'])
        label=f'{nv}v+{nc}c';g=groups.setdefault(label,dict(frames=0,new_pose_hits=0,fallbacks=0))
        g['frames']+=1;g['fallbacks']+=row['fallback_required']
        hit=bool(row.get('judge') and row['judge']['top16_hit']);g['new_pose_hits']+=hit
        if hit:
            rank=row['judge']['first_hit_rank'];candidate=row['prediction']['candidates'][rank-1]
            hits.append(dict(frame_key=row['frame_key'],vertices=nv,centers=nc,rank=rank,
                source=candidate['source'],support=candidate['observation_support']))
    result=dict(frames=95,new_pose_hits=len(hits),groups=groups,passing_frames=sorted(hits,key=lambda r:r['frame_key']),
        hits_with_four_or_fewer_observations=sum(r['vertices']+r['centers']<=4 for r in hits),
        interpretation='Descriptive generated-branch hits; final gains require paired corrected B0.')
    dump(root/'branch_evidence.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__': main()
