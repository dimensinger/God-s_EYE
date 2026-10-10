"""Reproducible quality and same-start timing for v0.6.4."""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from tools.pose_speedup_v05.baseline import TIMING_IDS, fixed_100, read_jsonl
from tools.pose_speedup_v041.full500 import judge_until_hit
from .reference import Reference
from .redundancy_064 import adjust, assignment_lower_bound, safe_to_reject

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / 'artifacts' / '064'
CFG = WORK / 'configs' / 'reference.json'


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding='utf-8')


def setup():
    root = json.loads(CFG.read_text(encoding='utf-8'))
    ref = Reference(root['reference_final_config'])
    truths = read_jsonl(Path(root['dataset']) / 'hidden_gt.jsonl')
    old = {r['frame_index']:r for r in read_jsonl(Path(root['reference_results']))}
    return ref, truths, old


def frame_ids(name):
    if name == 'fixed20': return list(TIMING_IDS)
    if name == 'fixed100': return list(fixed_100())
    if name == 'dev500': return list(range(500))
    raise ValueError(name)


def exact_062_judgment(frame: int, frame_key: str, template_ids: list,
                       prediction: dict):
    """Reuse the same offline verdict only for identical serialized candidates.

    The independent v0.6.2 run used the same frozen hidden GT and imported the
    same original judge.  A candidate list comparison includes rank, raw-state
    hash, eight pose parameters, parent index, source, and observation cost.
    Python's float equality is deliberately insufficient here: canonical JSON
    representation must match exactly.  Any uncertainty calls the real judge.
    """
    path=WORK/'artifacts/062/quality500_rows'/f'{frame:04d}.json'
    if not path.exists(): return None
    try:
        prior=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):
        return None
    if (prior.get('frame_index')!=frame or prior.get('frame_key')!=frame_key or
        prior.get('input_contract')!='R1' or
        prior.get('selection_template_ids')!=template_ids or
        prior.get('judgment',{}).get('frame_key')!=frame_key):
        return None
    old_candidates=prior.get('prediction',{}).get('candidates')
    new_candidates=prediction.get('candidates')
    if not isinstance(old_candidates,list) or not isinstance(new_candidates,list):
        return None
    encode=lambda value:json.dumps(value,ensure_ascii=False,allow_nan=False,
                                   separators=(',',':'))
    if encode(old_candidates)!=encode(new_candidates):
        return None
    return prior['judgment']


def compare_predictions(a, b):
    ca, cb = a['candidates'], b['candidates']
    if len(ca) != len(cb):
        return {'equal':False, 'reason':'count', 'a':len(ca), 'b':len(cb)}
    maximum = 0.0
    for x,y in zip(ca,cb):
        for field in ('rank','parent_index','source'):
            if x.get(field) != y.get(field):
                # A/B have the same final source because both use v056 output.
                return {'equal':False,'reason':field,'a':x.get(field),'b':y.get(field)}
        for field in ('rvec','tvec','theta1_deg','theta2_deg','observation_cost'):
            u,v = np.asarray(x[field]),np.asarray(y[field])
            maximum = max(maximum,float(np.max(np.abs(u-v))))
    return {'equal':maximum <= 1e-6,'max_parameter_difference':maximum}


def run_quality(name: str, variant: str, *, compiled: bool,
                compiled_jacobian: bool, audit_bound: bool=False):
    ref, truths, old = setup()
    ids = frame_ids(name)
    destination = OUT / ('compiled' if compiled else 'reference') / variant / ('audit_'+name if audit_bound else name)
    destination.mkdir(parents=True, exist_ok=True)
    rows=[]
    for index, frame in enumerate(ids,1):
        path = destination / 'rows' / f'{frame:04d}.json'
        if path.exists():
            row=json.loads(path.read_text(encoding='utf-8'))
            if (row['frame_index'] != frame or row['variant'] != variant or
                    row.get('audit_bound',False) != audit_bound or
                    row.get('compiled') != compiled or
                    row.get('compiled_jacobian') != compiled_jacobian):
                raise RuntimeError(f'Stale result: {path}')
        else:
            current,starts,selection=ref.select(ref.observations[frame])
            t0=time.perf_counter()
            prediction=adjust(current,starts,ref.pipeline.pose_cfg,
                              batch_settings=ref.pipeline.batch_cfg,
                              variant=variant,compiled_geometry=compiled,
                              compiled_jacobian=compiled_jacobian,
                              audit_bound=audit_bound)
            elapsed=(time.perf_counter()-t0)*1000
            reuse=(exact_062_judgment(frame,ref.observations[frame]['frame_key'],
                                      selection['template_ids'],prediction)
                   if name=='dev500' and variant=='A' and compiled and
                      compiled_jacobian and not audit_bound else None)
            judgment=reuse if reuse is not None else judge_until_hit(prediction,truths[frame])
            counts={stage:prediction.get('stage_counts',{}).get(stage,{})
                    for stage in ('coarse','strict')}
            row=dict(frame_index=frame,frame_key=ref.observations[frame]['frame_key'],
                     variant=variant,compiled=compiled,audit_bound=audit_bound,
                     compiled_jacobian=compiled_jacobian,
                     starts=len(starts),template_ids=selection['template_ids'],
                     prediction=prediction,judgment=judgment,adjust_ms=elapsed,
                     judgment_source=('reused_062_exact_candidates' if reuse is not None
                                      else 'original_judge'),
                     counts=counts,reference_top16=old[frame]['judgment']['top16'])
            write_json(path,row)
        rows.append(row)
        if index % 10 == 0 or index == len(ids):
            print(f'{variant}/{name}: {index}/{len(ids)}',flush=True)
    hits=sum(bool(r['judgment']['top16']) for r in rows)
    gain=[r['frame_index'] for r in rows if r['judgment']['top16'] and not r['reference_top16']]
    loss=[r['frame_index'] for r in rows if not r['judgment']['top16'] and r['reference_top16']]
    totals={key:sum(r['counts'][s].get(key,0) for r in rows for s in ('coarse','strict'))
            for key in ('probe_calls','boundary_fallbacks','matching_evaluations',
                        'bound_checks','bound_skips','bound_ambiguous',
                        'bound_audit_checked','bound_audit_violations',
                        'accepted_steps','rejected_steps')}
    summary=dict(set=name,variant=variant,n=len(rows),top16=hits,
                 reference_top16=sum(r['reference_top16'] for r in rows),
                 gain=gain,loss=loss,counts=totals,
                 median_adjust_ms=float(np.median([r['adjust_ms'] for r in rows])),
                 p95_adjust_ms=float(np.percentile([r['adjust_ms'] for r in rows],95)),
                 original_judge_calls=sum(r.get('judgment_source','original_judge')=='original_judge' for r in rows),
                 exact_062_judgment_reuse=sum(r.get('judgment_source')=='reused_062_exact_candidates' for r in rows),
                 note='Quality run times are diagnostic; use paired timings for speed')
    write_json(destination/'summary.json',summary)
    return summary


def paired20(variants=('reference','A','B'), *, compiled=False,
             compiled_jacobian=False, rounds=3):
    ref,_,_=setup()
    rows=[]
    for frame in TIMING_IDS:
        current,starts,_=ref.select(ref.observations[frame])
        # First call warms the adjustment code and caches, outside timing.
        adjust(current,starts,ref.pipeline.pose_cfg,
               batch_settings=ref.pipeline.batch_cfg,variant='A',
               compiled_geometry=compiled,compiled_jacobian=compiled_jacobian)
    for round_id in range(rounds):
        sequence=variants if round_id%2==0 else tuple(reversed(variants))
        for frame in TIMING_IDS:
            current,starts,_=ref.select(ref.observations[frame])
            for variant in sequence:
                t0=time.perf_counter()
                if variant=='reference':
                    if compiled:
                        from .native_solver import adjust as compiled_adjust
                        prediction=compiled_adjust(current,starts,ref.pipeline.pose_cfg,
                                                   batch_settings=ref.pipeline.batch_cfg,
                                                   compile_jacobian=compiled_jacobian)
                    else:
                        prediction=ref.adjust_same_starts(current,starts)
                else:
                    prediction=adjust(current,starts,ref.pipeline.pose_cfg,
                                      batch_settings=ref.pipeline.batch_cfg,
                                      variant=variant,compiled_geometry=compiled,
                                      compiled_jacobian=compiled_jacobian)
                rows.append(dict(round=round_id+1,frame_index=frame,variant=variant,
                                 adjust_ms=(time.perf_counter()-t0)*1000,
                                 candidates=len(prediction['candidates'])))
        print(f'paired20: round {round_id+1}/{rounds}',flush=True)
    dest=OUT/('compiled' if compiled else 'reference')/'timing20.csv'
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result={variant:{'median':float(np.median([r['adjust_ms'] for r in rows if r['variant']==variant])),
                     'p95':float(np.percentile([r['adjust_ms'] for r in rows if r['variant']==variant],95))}
            for variant in variants}
    by_key={(r['round'],r['frame_index'],r['variant']):r['adjust_ms'] for r in rows}
    pairings={}
    for base,trial in (('reference','A'),('A','B'),('reference','B')):
        if base not in variants or trial not in variants: continue
        ratios=[]; saved=[]
        for round_id in range(1,rounds+1):
            for frame in TIMING_IDS:
                before=by_key[(round_id,frame,base)]
                after=by_key[(round_id,frame,trial)]
                ratios.append(after/before)
                saved.append(before-after)
        pairings[f'{base}_to_{trial}']={
            'median_time_ratio':float(np.median(ratios)),
            'median_saved_ms':float(np.median(saved)),
            'p95_before_ms':result[base]['p95'],
            'p95_after_ms':result[trial]['p95']}
    result['paired']=pairings
    write_json(dest.with_suffix('.json'),result)
    return result


def verify_bound(max_states=40):
    """Audit the lower-bound inequality on actual v0.6.1 visited poses."""
    from modules.v056.geometry_cache import ExactPoseCache
    from tools.pose_speedup_v041.refine import input_points
    ref,_,_=setup()
    traces=np.load(WORK/'artifacts/061/trace.npz',allow_pickle=False)
    qs=traces['q']
    samples=np.unique(np.linspace(0,len(qs)-1,max_states,dtype=int))
    current,_,_=ref.select(ref.observations[17])
    data,state=input_points(current)
    if state not in ('OK','LOW_INFORMATION'):
        raise AssertionError(state)
    cache=ExactPoseCache(data)
    errors=[]
    pass_count=0
    for idx in samples:
        q=qs[idx]
        for phase in ('coarse','strict'):
            lower=assignment_lower_bound(q,data,phase,ref.pipeline.pose_cfg,cache)
            exact,_,_=cache.assign(q,phase,ref.pipeline.pose_cfg)
            if not (np.isfinite(lower) and np.isfinite(exact) and
                    lower <= exact + 1e-12):
                errors.append({'trace_index':int(idx),'phase':phase,
                               'lower':lower,'exact':exact})
            else:
                pass_count+=1
            # A threshold slightly below the true score must never be
            # misclassified as an acceptable trial when the bound rejects.
            for threshold in (0.0,exact/2,exact,exact+1e-10):
                if safe_to_reject(lower,threshold) and exact < threshold:
                    errors.append({'trace_index':int(idx),'phase':phase,
                                   'threshold':threshold,'false_reject':True})
    result={'states':len(samples),'phase_checks':pass_count,
            'errors':errors[:20], 'passed':not errors,
            'source':'v0.6.1 actual pose trajectory; offline; no GT'}
    write_json(OUT/'verify_bound.json',result)
    if errors:
        raise AssertionError(result)
    return result


def compare_ab(name: str, *, compiled: bool):
    """B must preserve every A candidate; its only shortcut is rejection."""
    root=OUT/('compiled' if compiled else 'reference')
    ids=frame_ids(name)
    differences=[]
    for frame in ids:
        first=root/'A'/name/'rows'/f'{frame:04d}.json'
        second=root/'B'/name/'rows'/f'{frame:04d}.json'
        a=json.loads(first.read_text(encoding='utf-8'))
        b=json.loads(second.read_text(encoding='utf-8'))
        if a['frame_key']!=b['frame_key'] or a['template_ids']!=b['template_ids']:
            differences.append({'frame_index':frame,'reason':'different input or starts'})
        elif (a['prediction']['candidates']!=b['prediction']['candidates'] or
              a['prediction']['status']!=b['prediction']['status'] or
              a['judgment']['top16']!=b['judgment']['top16']):
            differences.append({'frame_index':frame,'reason':'candidate or result differs'})
    result={'set':name,'frames':len(ids),'exact_candidate_equal':len(ids)-len(differences),
            'differences':differences,'passed':not differences}
    write_json(root/f'equivalence_{name}.json',result)
    if differences: raise AssertionError(result)
    return result


def compare_062(name: str):
    """Read-only exact candidate comparison against the separate 0.6.2 run."""
    ids=frame_ids(name)
    root=OUT/'compiled'/'A'/name/'rows'
    former=WORK/'artifacts/062/quality500_rows'
    checked=[];equal=[];different=[]
    for frame in ids:
        a_path=root/f'{frame:04d}.json'
        b_path=former/f'{frame:04d}.json'
        if not a_path.exists() or not b_path.exists(): continue
        a=json.loads(a_path.read_text(encoding='utf-8'))
        b=json.loads(b_path.read_text(encoding='utf-8'))
        if (a['frame_key'] != b['frame_key'] or
            a['template_ids'] != b['selection_template_ids']):
            raise AssertionError(f'Frame {frame} source differs')
        checked.append(frame)
        encode=lambda value:json.dumps(value,ensure_ascii=False,allow_nan=False,
                                       separators=(',',':'))
        if encode(a['prediction']['candidates'])==encode(b['prediction']['candidates']):
            equal.append(frame)
        else:
            different.append(frame)
    result={'set':name,'checked':len(checked),'exact_candidate_equal':len(equal),
            'different':different,'reuse_eligible':equal,
            'note':'Read-only comparison; each 064 frame still has its own original judge result'}
    write_json(OUT/'compiled'/f'compare_062_{name}.json',result)
    return {'set':name,'checked':len(checked),'exact_candidate_equal':len(equal),
            'different':different[:50]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('quality','paired20','verify_bound','equivalence','compare_062'))
    parser.add_argument('--set',default='fixed20',choices=('fixed20','fixed100','dev500'))
    parser.add_argument('--variant',default='A',choices=('A','B','B0'))
    parser.add_argument('--audit-bound',action='store_true')
    parser.add_argument('--compiled',action='store_true')
    parser.add_argument('--compiled-jacobian',action='store_true')
    args=parser.parse_args()
    if os.getenv('OPENBLAS_NUM_THREADS')!='1' or os.getenv('OMP_NUM_THREADS')!='1':
        raise RuntimeError('Use run_064.cmd to fix one CPU thread before Python starts')
    if args.mode=='verify_bound': result=verify_bound()
    elif args.mode=='equivalence': result=compare_ab(args.set,compiled=args.compiled)
    elif args.mode=='compare_062': result=compare_062(args.set)
    elif args.mode=='quality':
        result=run_quality(args.set,args.variant,compiled=args.compiled,
                           compiled_jacobian=args.compiled_jacobian,
                           audit_bound=args.audit_bound)
    else: result=paired20(compiled=args.compiled,
                          compiled_jacobian=args.compiled_jacobian)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__': main()
