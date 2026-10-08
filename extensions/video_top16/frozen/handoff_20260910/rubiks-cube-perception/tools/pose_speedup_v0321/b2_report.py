"""Summarize actual selected training outcomes; no additional solver runs."""
import numpy as np
import torch
from .common import OLD,RUN,read,write

def main():
    out=RUN/'B2'
    selected={name:read(out/name/'selected.json') for name in ('LA_CTRL_ANGLE','LA_GEO')}
    folders={'C1':OLD/'phase04/C1/quality_selection/epoch_80'}
    folders.update({name:out/name/'evaluation'/f"epoch_{item['selected']['epoch']:03d}" for name,item in selected.items()})
    labels=np.load(OLD/'phase04/C1/tune.npz')
    maximum=np.max(np.abs(np.degrees(labels['angles'][:,0])),axis=-1)
    inputs=read(RUN/'B0/angle_strata.json')['frames']
    results={}; judgments={}
    for name,folder in folders.items():
        scores=[read(folder/'judgments'/f'{i:04d}.json') for i in range(256)]
        predictions=[read(folder/'predictions'/f'{i:04d}.json') for i in range(256)]
        judgments[name]=scores
        groups={}
        for label,ids in [('near_static',np.flatnonzero(maximum<=2)),('large_angle',np.flatnonzero(maximum>25))]+[
            (f'centers_{c}',[i for i,r in enumerate(inputs) if r['centers']==c]) for c in range(4)]:
            groups[label]=dict(frames=len(ids),top16=sum(scores[i]['top16'] for i in ids),top1=sum(scores[i]['top1'] for i in ids))
        calls=[p['proposal_details'].get('p3p_calls',0) for p in predictions]
        roots=[p['proposal_details'].get('system_returned_roots',p['proposal_details'].get('raw_roots',0)) for p in predictions]
        starts=[p['prediction']['work_counts'].get('refined_starts',0) for p in predictions]
        assert max(calls)<=4 and max(roots)<=16 and max(starts)<=4
        results[name]=dict(top16=sum(x['top16'] for x in scores),top1=sum(x['top1'] for x in scores),
            tune64_top16=sum(x['top16'] for x in scores[:64]),strata=groups,
            empty=[i for i,p in enumerate(predictions) if not p['prediction']['candidates']],
            work=dict(p3p_calls_total=sum(calls),p3p_calls_max=max(calls),raw_roots_max=max(roots),refined_starts_total=sum(starts),refined_starts_max=max(starts)),
            failed_refinement_unchanged=sum(not e.get('changed',False) for i,p in enumerate(predictions) if not scores[i]['top16'] for e in p['candidate_trace'] if e['stage']=='refinement'))
    pairs={}
    for a,b in (('C1','LA_CTRL_ANGLE'),('C1','LA_GEO'),('LA_CTRL_ANGLE','LA_GEO')):
        pairs[a+'__'+b]=dict(gained=[i for i in range(256) if judgments[b][i]['top16'] and not judgments[a][i]['top16']],
            lost=[i for i in range(256) if judgments[a][i]['top16'] and not judgments[b][i]['top16']])
    parent=torch.load(OLD/'phase04/C1/selected_by_quality.pt',map_location='cpu',weights_only=True)
    freeze={}
    for name,item in selected.items():
        state=torch.load(item['checkpoint'],map_location='cpu',weights_only=True)
        freeze[name]={k:torch.equal(v,state[k]) for k,v in parent.items() if k.startswith(('local.','point.'))}
        assert all(freeze[name].values())
    write(out/'paired_training_results.json',dict(variants=results,paired=pairs,selected=selected,
        frozen_parameter_checks=freeze,reference_coverage_status='MISSING_TUNE_R_WORK',holdout192_read=False,
        data_role='public tune256; previously used for checkpoint selection, not independent validation'))
    print({k:(v['top16'],v['top1']) for k,v in results.items()})

if __name__=='__main__':main()
