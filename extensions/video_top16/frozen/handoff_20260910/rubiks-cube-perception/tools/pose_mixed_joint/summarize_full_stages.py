"""Attribute full-development changes across predeclared stages, never online."""
import json
from pathlib import Path
from .common import RUN,load,dump,csv_rows

def main():
    locations=dict(B0='p3/baseline_full500_v1',M_frozen='p3/frozen_m_full500_v1',
        M_supplement='p4/full500_M_supplement_U_v1/components/M_supplement',
        M_supplement_U='p4/full500_M_supplement_U_v1')
    datasets={name:{r['frame_key']:r for r in load(RUN/path/'results.jsonl')} for name,path in locations.items()}
    assert all(len(data)==500 for data in datasets.values())
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    obs=load(data/'observations.jsonl');groups={};table=[]
    for o in obs:
        k=o['frame_key'];nv=len(o['vertices_xy']);nc=len(o['centers_xy'])
        group='no_center' if nc==0 else ('old_entry_blocked' if nv<4 else 'old_entry_eligible')
        g=groups.setdefault(group,dict(frames=0,**{name:0 for name in locations}));g['frames']+=1
        row=dict(frame_key=k,vertices=nv,centers=nc,group=group)
        for name,rows in datasets.items():
            j=rows[k]['judge'];row[name]=j['top16_hit'];row[name+'_rank']=j['first_hit_rank'];g[name]+=j['top16_hit']
        table.append(row)
    transitions={}
    for before,after in (('B0','M_frozen'),('M_frozen','M_supplement'),('M_supplement','M_supplement_U')):
        transitions[before+' -> '+after]=dict(
            gains=[r['frame_key'] for r in table if not r[before] and r[after]],
            losses=[r['frame_key'] for r in table if r[before] and not r[after]])
    primary=list(datasets['M_supplement_U'].values())
    work=[]
    for row in primary:
        d=row.get('diagnostics',{})
        work.append(d.get('generation',{}).get('full_checks',0)+d.get('uncertainty',{}).get('full_checks',0))
    summary=dict(frames=500,groups=groups,transitions=transitions,
        stage_hits={name:sum(r[name] for r in table) for name in locations},
        stage_top1={name:sum(r[name+'_rank']==1 for r in table) for name in locations},
        new_full_checks_max=max(work),new_full_checks_total=sum(work),
        observable_supplement_trigger_frames=sum(r.get('diagnostics',{}).get('trigger',False) for r in primary),
        errors={name:sum('exception' in r for r in rows.values()) for name,rows in datasets.items()},
        caveat='M_frozen versus M_supplement includes no-center support, 128-to-96 generation allocation, and eligible-frame supplements; not a pure one-factor ablation.')
    out=RUN/'p4';dump(out/'full_stage_comparison.json',summary);csv_rows(out/'full_stage_comparison.csv',table)
    print(json.dumps(summary),flush=True)
if __name__=='__main__': main()
