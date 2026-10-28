"""Offline paired inputs. GT/lineage stay outside solver input dictionaries."""
import copy, json
from pathlib import Path
import numpy as np
from .common import ROOT,RUN,load,dump,status

def point(kind,xy,roi,confidence=.75):
    uv=(np.asarray(xy)-roi[:2])/(roi[2:]-roi[:2])
    return dict(kind=kind,xy_full=np.asarray(xy).tolist(),xy_roi_norm=uv.tolist(),
        xy_detector_bbox_norm=uv.tolist(),confidence=float(confidence),
        crop_side_x=float(roi[2]-roi[0]),crop_side_y=float(roi[3]-roi[1]))

def main():
    gate=json.loads((RUN/'p0/status.json').read_text())
    assert gate['state']=='PASS_WITH_DOCUMENTED_CORRECTION',gate
    data=Path(json.loads((RUN/'execution_inputs.json').read_text())['active_data'])
    keys=json.loads((RUN/'p0/diagnostic64_consistent_manifest.json').read_text())['frame_keys']
    om={r['frame_key']:r for r in load(data/'observations.jsonl')}
    gm={r['frame_key']:r for r in load(data/'hidden_gt.jsonl')}
    lm={r['frame_key']:r for r in load(data/'error_lineage.jsonl')}
    bank=ROOT/'artifacts/pose_joint_error_v1/20260922_run001/p1/frame_error_bank.jsonl'
    pools={kind:[] for kind in ('vertex','center')}
    for frame in load(bank):
        for inst in frame.get('instances',[]):
            for e in inst.get('point_events',[]):
                if e.get('kind') in pools and e.get('event_type')=='MATCHED_20PX':
                    if e.get('residual_full_px') is not None:
                        pools[e['kind']].append(e['residual_full_px'])
    rng=np.random.default_rng(2026092332); packs=[]; assumptions=[]
    for key in keys:
        o=om[key]; g=gm[key]['scene']; lineage=lm[key]
        assert len(o['observed_rois'])==1,'Do not merge separate localization regions'
        roi=np.asarray(o['observed_rois'][0]['roi'],float)
        variants={name:copy.deepcopy(o) for name in ('A00','A10','A01','A11')}
        for kind,coord,mask,top,arraykey in (
            ('vertex','corners_xy','visible_corners','vertex_observations','vertices_xy'),
            ('center','centers_xy','visible_centers','center_observations','centers_xy')):
            truth=np.asarray(g[coord],float)[np.asarray(g[mask],bool)].reshape(-1,2)
            d=lineage['kinds'][kind]; original=o['observed_rois'][0]['points'][kind]
            assert len(truth)==d['gt']; known={}
            for j,m in enumerate(d['matched']):
                i=m['gt_index']; res=np.asarray(m['residual_full_px'],float)
                np.testing.assert_allclose(truth[i]+res,original[j]['xy_full'],atol=1e-8,rtol=0)
                known[i]=(res,float(original[j]['confidence']))
            extras=[copy.deepcopy(p) for p in original[len(d['matched']):]]
            assert len(extras)==len(d['extras'])
            for p,e in zip(extras,d['extras']):
                np.testing.assert_allclose(p['xy_full'],e['xy_full'],atol=1e-8,rtol=0)
            results={name:[] for name in ('A00','A10','A01')}
            for i,xy in enumerate(truth):
                if i in known: res,confidence=known[i]
                else:
                    res=np.asarray(pools[kind][int(rng.integers(len(pools[kind])))],float); confidence=.75
                    assumptions.append(dict(frame_key=key,kind=kind,index=i,residual=res.tolist(),
                        rule='counterfactual residual sampled from frozen MATCHED_20PX bank'))
                results['A00'].append(point(kind,xy,roi,confidence))
                moved=np.clip(xy+res,[0.,0.],[g['width']-1.,g['height']-1.])
                results['A10'].append(point(kind,moved,roi,confidence))
                if i in known: results['A01'].append(point(kind,xy,roi,confidence))
            results['A01'].extend(extras)
            for name,pts in results.items():
                variants[name]['observed_rois'][0]['points'][kind]=pts
                variants[name][top]=pts
                variants[name][arraykey]=[p['xy_full'] for p in pts]
        assert variants['A11']==o
        for name,record in variants.items():
            packs.append(dict(condition=name,observation=record,hidden_gt=gm[key]))
    out=RUN/'p1'; out.mkdir(parents=True,exist_ok=True)
    for name in ('A00','A10','A01','A11'):
        target=out/name; target.mkdir(exist_ok=False)
        jobs=[x for x in packs if x['condition']==name]
        for filename,field in [('observations.jsonl','observation'),('hidden_gt.jsonl','hidden_gt')]:
            with (target/filename).open('w',encoding='utf-8') as f:
                for x in jobs: f.write(json.dumps(x[field],ensure_ascii=False)+'\n')
    dump(out/'counterfactual_residuals.json',assumptions)
    dump(out/'paired_conditions_manifest.json',dict(frames_per_condition=64,
        conditions=['A00','A10','A01','A11'],active_data=str(data),frame_keys=keys,
        A11_identical=True,same_geometry_all_conditions=True,
        counterfactual_missing_residual_count=len(assumptions),seed=2026092332))
    status('p1','PAIRED_INPUTS_READY',completed=['64_frames_x_4_inputs'],
           pending=['baseline_solves','constraint_diagnostics'],next='run paired baselines')
if __name__=='__main__': main()
