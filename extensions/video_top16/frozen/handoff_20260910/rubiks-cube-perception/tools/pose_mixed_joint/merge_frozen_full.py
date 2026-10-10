"""Pair the unchanged-v1 mixed outputs with exactly the same corrected B0."""
import json
from pathlib import Path
from .common import RUN,load,dump,csv_rows

def main():
    basepath=RUN/'p3/baseline_full500_v1';newpath=RUN/'p3/frozen_m_full_entries_v1'
    bsum=json.loads((basepath/'summary.json').read_text());nsum=json.loads((newpath/'summary.json').read_text())
    assert bsum['completed']==500 and bsum['errors']==0
    assert nsum['completed']==nsum['total']==95 and nsum['errors']==0
    base={r['frame_key']:r for r in load(basepath/'results.jsonl')}
    new={r['frame_key']:r for r in load(newpath/'results.jsonl')}
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    obs=load(data/'observations.jsonl');assert len(base)==len(obs)==500 and len(new)==95
    blocked={o['frame_key'] for o in obs if len(o['vertices_xy'])<4 or not len(o['centers_xy'])}
    assert set(new)==blocked
    out=RUN/'p3/frozen_m_full500_v1';out.mkdir(parents=True,exist_ok=False)
    rows=[];table=[];gains=[];losses=[];groups={}
    for o in obs:
        key=o['frame_key'];b=base[key]
        n=new.get(key);changed=n is not None and not n['fallback_required']
        value=n if changed else b;j=value['judge'];old=b['judge']
        assert j is not None
        row=dict(frame_key=key,prediction=value['prediction'],judge=j,
                 origin='frozen_m' if changed else 'same_input_B0')
        rows.append(row)
        if j['top16_hit'] and not old['top16_hit']: gains.append(key)
        if old['top16_hit'] and not j['top16_hit']: losses.append(key)
        table.append(dict(frame_key=key,vertices=len(o['vertices_xy']),centers=len(o['centers_xy']),
            baseline_hit=old['top16_hit'],new_hit=j['top16_hit'],baseline_rank=old['first_hit_rank'],
            new_rank=j['first_hit_rank'],origin=row['origin']))
        label=str((len(o['vertices_xy']),len(o['centers_xy'])))
        group=groups.setdefault(label,dict(frames=0,baseline_hits=0,new_hits=0))
        group['frames']+=1;group['baseline_hits']+=old['top16_hit'];group['new_hits']+=j['top16_hit']
    with (out/'results.jsonl').open('w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,allow_nan=False)+'\n')
    result=dict(frames=500,baseline_hits=bsum['hits'],hits=sum(r['judge']['top16_hit'] for r in rows),
        baseline_top1=bsum['top1'],top1=sum(r['judge']['first_hit_rank']==1 for r in rows),
        gains=sorted(gains),losses=sorted(losses),errors=0,blocked=95,
        branch='unchanged pilot64_v1 mixed generator; no no-center D4 addition',
        candidate_producing_frames=sum(r['origin']=='frozen_m' for r in rows),
        by_point_composition=groups,independent_confirmation_done=False,default_replaced=False)
    result['development_accuracy_pass']=result['hits']>=376 and result['top1']>=result['baseline_top1']
    dump(out/'summary.json',result);csv_rows(out/'paired_comparison.csv',table)
    dump(out/'status.json',dict(state='COMPLETE',**result))
    print(json.dumps(result),flush=True)
if __name__=='__main__': main()
