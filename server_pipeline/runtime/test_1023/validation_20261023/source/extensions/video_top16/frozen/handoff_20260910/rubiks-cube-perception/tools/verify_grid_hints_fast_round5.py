"""Exact hint/edge equivalence on the frozen 50-case development replay."""
from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from core.perception.grid_hints import GridHintConfig,generate_grid_line_search_hints
from core.perception.grid_hints_fast_round5 import generate_grid_line_search_hints_fast
from core.perception.local_refine import search_surface_edges,to_pose_edge_observations
from core.pose.scheduler import BudgetMode,FrameBudget
from tools.evaluate_image_edge_refine_round5 import make_case,point_candidate,legacy


def normalize(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {k:normalize(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [normalize(v) for v in value]
    return value


def assert_hint_edge_equal(state,camera,image,mask,config=None):
    config=config or GridHintConfig(max_edges=4,search_half_width_px=8)
    a=generate_grid_line_search_hints(state,camera,mask,config)
    b=generate_grid_line_search_hints_fast(state,camera,mask,config)
    for field in fields(a):
        if field.name!='hints' and getattr(a,field.name)!=getattr(b,field.name):
            raise AssertionError('hint metadata mismatch: '+field.name)
    if len(a.hints)!=len(b.hints):raise AssertionError('hint count mismatch')
    for first,second in zip(a.hints,b.hints):
        for name in ('endpoints_full_px','endpoints_base_xyz_model'):
            if not np.array_equal(getattr(first,name),getattr(second,name)):
                raise AssertionError('hint array not exactly equal: '+name)
        if normalize(asdict(first))!=normalize(asdict(second)):
            raise AssertionError('hint attributes mismatch')
    results=[search_surface_edges(image,result.hints,visible_probability=mask,timestamp_s=4.,
        search_half_width=config.search_half_width_px,minimum_gradient=8.,minimum_mask_probability=.6,
        variance_reference_px2=1.) for result in (a,b)]
    for name in ('accepted','diagnostics'):
        if results[0][name]!=results[1][name]:raise AssertionError('edge search mismatch: '+name)
    edges=[to_pose_edge_observations(result) for result in results]
    if len(edges[0])!=len(edges[1]):raise AssertionError('edge observation count mismatch')
    for first,second in zip(*edges):
        for name in ('observed_full_px','normal_full_px'):
            if not np.array_equal(getattr(first,name),getattr(second,name)):
                raise AssertionError('edge array not exactly equal: '+name)
        if not np.array_equal(first.body_point.base_xyz_model,second.body_point.base_xyz_model):
            raise AssertionError('edge body arrays mismatch')
        if normalize(asdict(first))!=normalize(asdict(second)):
            raise AssertionError('edge attributes mismatch')
    return {'hints':len(a.hints),'edge_observations':len(edges[0]),'array_equal':True}


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=int,default=50)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if not 1<=args.cases<=50:p.error('cases must be 1..50')
    cv2.setNumThreads(1)
    rng=np.random.default_rng(20261401)
    rows=[]
    for index in range(args.cases):
        initial,candidates,image,mask,_,mode=make_case(index,rng)
        point,_=point_candidate(initial,candidates,FrameBudget(BudgetMode.WEAK,time.perf_counter(),1000.,4,2))
        result=assert_hint_edge_equal(point.state,legacy.CAMERA,image,mask)
        result.update(case_index=index,mask_mode=mode,input_sha256=hashlib.sha256(
            image.tobytes()+mask.tobytes()+np.array([c.xy_full_px for c in candidates]).tobytes()).hexdigest())
        rows.append(result)
    report={'schema':'round5-fast-hint-exact-equivalence-v1','seed':20261401,'case_count':len(rows),
        'all_hint_metadata_arrays_and_edge_observations_exact':True,'records':rows,
        'scope':'Development-only ideal synthetic image equivalence; not an accuracy or latency result.',
        'source_sha256':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__),ROOT/'core/perception/grid_hints.py',ROOT/'core/perception/grid_hints_fast_round5.py')}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'output':str(args.output),'case_count':len(rows),'all_exact':True,
                      'hint_count':sum(r['hints'] for r in rows),'edge_observation_count':sum(r['edge_observations'] for r in rows)}))


if __name__=='__main__':main()
