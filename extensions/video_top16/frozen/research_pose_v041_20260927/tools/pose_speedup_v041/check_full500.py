import json
from .common import WORK,read,write
from .full500 import BASE,DATA,judge_until_hit,init
from .run_distance_ab100 import jsonl
def main():
    truths=jsonl(DATA/'hidden_gt.jsonl');observations=jsonl(DATA/'observations.jsonl')
    rows=[]
    for index in (1,6,261):
        r=read(BASE/'coarse_replay/B'/f'{index:04d}.json')
        measured=judge_until_hit(r['prediction'],truths[index])
        assert measured['top16']==r['judgment']['top16'] and measured['top1']==r['judgment']['top1']
        rows.append(dict(frame=index,checked=measured['checked_candidates'],hit=measured['top16']))
    from . import full500
    from tools.pose_speedup_v03.l0_solver import predict
    init('C1');result=predict(observations[1],full500.INDEX)
    assert len(result['candidates'])<=16
    json.dumps(result,allow_nan=False)
    write(BASE/'full500_entry_check.json',dict(judge_equivalence=rows,C1_candidate_count=len(result['candidates'])))
    print('Full500 entry and judge equivalence PASS',rows)
if __name__=='__main__':main()
