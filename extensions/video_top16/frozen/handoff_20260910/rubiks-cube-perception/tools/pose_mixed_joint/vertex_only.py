"""Bounded D4 outer-layer solutions with a free middle-layer family."""
import itertools,math,time
import cv2
import numpy as np
from .geometry_adapter import geometry
from .mixed_initializers import ordered
from .mixed_refine import refine_mixed_state
from .candidate_helpers import serialize,select,middle_shift
from tools.a192_pose_iou_validation.d4_adapter import _modules,_solver_constants
from tools.a192_pose_iou_validation.robust_d4_adapter import _solve_square_roots,_candidate_q
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE
from tools.top64_uniform_error.solver import _item,_rank,_legal,_distinct,_subset_quality

DEFAULT=dict(system_limit=192,proposal_limit=512,outer_keep=8,full_checks_limit=128,refine_seeds=4)

def quotient_state(r,t,phi):
    # In quotient coordinates the positive layer is fixed; alpha+beta=phi.
    return _candidate_q(r,t,0.,float(phi))

def generate_vertex_only(record,config=None):
    cfg={**DEFAULT,**(config or {})}
    for name,limit in DEFAULT.items():
        if not 0<=cfg[name]<=limit: raise ValueError('Unapproved vertex budget: '+name)
    v=ordered(record['vertices_xy']);c=ordered(record['centers_xy']);K=np.asarray(record['K'],float)
    counts=dict(d4_calls=0,d4_failures=0,roots=0,projections=0,full_checks=0,refine_seeds=0)
    start=time.perf_counter();pool=[]
    if len(v)<4 or len(c): return dict(candidates=[],checked_pool=[],work_counts=counts,reason='UNSUPPORTED')
    unknown,projective,g=_modules();bank,orbits=_solver_constants()
    bearings_fn=__import__('cube_pnp_polynomial').image_bearings
    recover=__import__('cube_pnp_prototype')._recover_pose
    subsets=sorted(itertools.combinations(range(len(v)),4),key=lambda s:_subset_quality(v,s))
    outer=[];stop=False
    for step in range(len(orbits)):
        for si,subset in enumerate(subsets):
            if counts['d4_calls']>=cfg['system_limit'] or counts['projections']>=cfg['proposal_limit']:
                stop=True;break
            oi=(step+si*67)%len(orbits);corners=v[list(subset)];counts['d4_calls']+=1
            orbit=orbits[oi];system=unknown.build_assignment_system(corners,orbit.representative,K)
            try: roots=np.concatenate(_solve_square_roots(system,projective,bank,'first'))
            except (ArithmeticError,RuntimeError,ValueError,np.linalg.LinAlgError):
                counts['d4_failures']+=1;continue
            bearings=bearings_fn(corners,K);refs=unknown.refs_for_assignment(orbit.representative)
            for ri,z in enumerate(roots):
                counts['roots']+=1
                if counts['projections']>=cfg['proposal_limit']: break
                if np.max(np.abs(z.imag)/(1+np.abs(z.real)))>1e-6: continue
                root=z.real
                if np.any(root[:4]<=0) or not np.isfinite(root).all(): continue
                phi=math.degrees(math.atan2(root[5],root[4]))
                r,t,align=recover(unknown.quotient_corner_points(refs,phi),root[:4,None]*bearings)
                q=quotient_state(r,t,phi)
                if not np.isfinite(q).all() or not _legal(dict(q=q),g): continue
                counts['projections']+=1;pv,_=project_state(q,K,g)
                d=np.linalg.norm(v[:,None]-pv[None,:],axis=2).min(1)
                score=(-int(np.sum(d<=5)),float(np.mean(np.minimum(np.maximum(d-3,0),30)**2)))
                outer.append((score,q,('vertex_quotient',subset,oi,ri)))
        if stop: break
    # Spread outer shapes before spending full visibility checks on angle families.
    parents=[];vectors=[]
    for score,q,key in sorted(outer,key=lambda x:(x[0],str(x[2]))):
        pv,_=project_state(q,K,g);vec=pv[np.lexsort((pv[:,1],pv[:,0]))].ravel()
        if any(np.max(np.abs(vec-old))<.5 for old in vectors): continue
        parents.append((q,key));vectors.append(vec)
        if len(parents)>=cfg['outer_keep']: break
    token=ACTIVE_IMAGE.set(tuple(record['image_size']))
    try:
        for delta in (0.,-30.,30.,-15.,15.,-45.):
            for q,key in parents:
                if counts['full_checks']>=min(48,cfg['full_checks_limit']): break
                child=middle_shift(q,delta);counts['full_checks']+=1
                if _legal(dict(q=child),g): pool.append(_item(child,v,c,K,g,'vertex_D4',(key,delta)))
        for parent in _distinct(pool)[:cfg['refine_seeds']]:
            if counts['full_checks']+20>cfg['full_checks_limit']: break
            counts['refine_seeds']+=1
            result=refine_mixed_state(parent['q'],v,c,K,record['image_size'],max_outer=2,max_nfev=8)
            counts['full_checks']+=result['objective_evaluations']+result['match_calls']
            if result['legal'] and result['changed']:
                counts['full_checks']+=1
                pool.append(_item(result['q'],v,c,K,g,'vertex_D4_refined',('refined',str(parent['source_key']))))
    finally: ACTIVE_IMAGE.reset(token)
    assert counts['full_checks']<=cfg['full_checks_limit']
    return dict(candidates=select(pool),checked_pool=[serialize(x,i+1) for i,x in enumerate(pool)],
        empty_slots=16-len(select(pool)),work_counts=counts,
        timings=dict(total_ms=1000*(time.perf_counter()-start)),reason='FINITE_OUTER_AND_MIDDLE_FAMILIES',
        outer_candidates=len(outer),outer_parents=len(parents))
