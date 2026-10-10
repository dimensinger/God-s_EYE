"""Read only completed result lines and compare the same frame IDs."""
import json
from .common import RUN,load,dump

def main():
    baseline={r['frame_key']:r for r in load(RUN/'p3/baseline_full500_v1/results.jsonl')}
    folder=RUN/'p4/full500_M_supplement_U_v1';rows=[]
    with (folder/'results.jsonl').open(encoding='utf-8') as f:
        for line in f:
            if not line.endswith('\n'): break
            if line.strip(): rows.append(json.loads(line))
    oldhits=newhits=oldtop=newtop=gains=losses=0
    for r in rows:
        old=baseline[r['frame_key']]['judge'];new=r['judge']
        oldhits+=old['top16_hit'];newhits+=new['top16_hit']
        oldtop+=old['first_hit_rank']==1;newtop+=new['first_hit_rank']==1
        gains+=new['top16_hit'] and not old['top16_hit'];losses+=old['top16_hit'] and not new['top16_hit']
    result=dict(completed=len(rows),total=500,baseline_hits_on_same_completed_frames=oldhits,
        new_hits=newhits,gains=gains,losses=losses,baseline_top1=oldtop,new_top1=newtop,
        errors=sum('exception' in r for r in rows),interpretation='Partial matched-frame comparison; not full500 acceptance')
    dump(folder/'progress_pairwise.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__': main()
