"""Compare saved baseline against the fixed 12-frame reproduction."""
import json
from .common import BASE,RUN,load,dump,csv_rows

def main():
    old={r['frame_key']:r for r in load(BASE/'predictions.jsonl')}
    oj={r['frame_key']:r for r in load(BASE/'judge_rows.jsonl')}
    new=load(RUN/'p0/replay12/predictions.jsonl')
    nj={r['frame_key']:r for r in load(RUN/'p0/replay12/judge_rows.jsonl')}
    rows=[]
    for p in new:
        k=p['frame_key']; a=old[k]['candidates']; b=p['candidates']
        rows.append(dict(frame_key=k,old_hit=oj[k]['top16_hit'],new_hit=nj[k]['top16_hit'],
            old_top1=oj[k]['first_hit_rank']==1,new_top1=nj[k]['first_hit_rank']==1,
            identical_ordered_ids=[c['candidate_id'] for c in a]==[c['candidate_id'] for c in b],
            old_candidate_count=len(a),new_candidate_count=len(b)))
    assert len(rows)==12
    csv_rows(RUN/'p0/replay_comparison.csv',rows)
    result=dict(frames=12,old_hits=sum(r['old_hit'] for r in rows),
        new_hits=sum(r['new_hit'] for r in rows),
        identical_ordered_candidates=sum(r['identical_ordered_ids'] for r in rows),
        gains=[r['frame_key'] for r in rows if r['new_hit'] and not r['old_hit']],
        losses=[r['frame_key'] for r in rows if r['old_hit'] and not r['new_hit']])
    dump(RUN/'p0/replay_comparison.json',result); print(json.dumps(result),flush=True)
if __name__=='__main__': main()
