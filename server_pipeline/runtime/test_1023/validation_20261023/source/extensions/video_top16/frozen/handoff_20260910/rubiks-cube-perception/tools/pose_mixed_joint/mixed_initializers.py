"""Observation-only bounded P3P proposals for mixed center/corner inputs."""
import itertools,hashlib,time
import cv2
import numpy as np
from .geometry_adapter import geometry,correspondence_templates,plane_angle_proposals
from .mixed_refine import refine_mixed_state
from tools.a192_pose_iou_validation.periodic_angles import canonicalize_q_angles
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE
from tools.a192_pose_iou_validation.robust_d4_refine import project_state
from tools.top64_uniform_error.solver import _item,_rank,_legal,_distinct,_select_bounded_diverse_impl

DEFAULT=dict(p3p_limit=192,proposal_limit=512,raw_full_checks=48,
             full_checks_limit=128,refine_seeds=4,max_outer=2,max_nfev=8,
             observation_triples=12,final_limit=16)
GRID=np.radians([-45.,-30.,-15.,0.,15.,30.])

def ordered(points):
    x=np.asarray(points,float).reshape(-1,2)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite observations')
    return x[np.lexsort((x[:,1],x[:,0]))] if len(x) else x

def triples(v,c,kinds):
    sets={}
    if 'C3' in kinds and len(c)>=3: sets['C3']=[(tuple(ids),c[list(ids)]) for ids in itertools.combinations(range(len(c)),3)]
    if 'C2V' in kinds and len(c)>=2 and len(v):
        sets['C2V']=[((i,j,k),np.vstack((c[i],c[j],v[k]))) for i,j in itertools.combinations(range(len(c)),2) for k in range(len(v))]
    if 'C1V' in kinds and len(c)==1 and len(v)>=2:
        sets['C1V']=[((0,j,k),np.vstack((c[0],v[j],v[k]))) for j,k in itertools.combinations(range(len(v)),2)]
    for values in sets.values():
        values.sort(key=lambda z:(-abs(np.cross(z[1][1]-z[1][0],z[1][2]-z[1][0])),z[0]))
    result=[]
    for i in range(max(map(len,sets.values()),default=0)):
        for kind,values in sets.items():
            if i<len(values): result.append((kind,*values[i]))
    return result

def tasks(selected):
    models={kind:correspondence_templates(kind) for kind,_,_ in selected}
    for step in range(144):
        for index,(kind,ids,xy) in enumerate(selected):
            bank=models[kind];count=len(bank)*(1 if kind=='C3' else len(GRID))
            if step>=count: continue
            t=bank[(step+index*7)%len(bank)]
            angle=0. if kind=='C3' else GRID[(step//len(bank)+index)%len(GRID)]
            yield kind,ids,xy,t,float(angle)

def pose_angles(kind,template,anchor,R,t,K,v,ids):
    base=geometry().get_dynamic_corners('z',0.,0.)
    excluded=() if kind=='C3' else ((ids[2],) if kind=='C2V' else ids[1:])
    proposals=plane_angle_proposals(R,t,K,v,exclude=excluded)
    options={side:[p['angle_rad'] for p in proposals[side][:3]] or GRID.tolist() for side in (1,-1)}
    if kind!='C3':
        vi=template[2] if kind=='C2V' else template[1]
        options[1 if base[vi,2]>0 else -1]=[anchor]
    for a,b in itertools.product(options[1],options[-1]): yield a,b

def generate_mixed(record,config=None):
    cfg={**DEFAULT,**(config or {})}
    for key,limit in DEFAULT.items():
        if not 0<=cfg[key]<=limit: raise ValueError('Budget exceeds approved first-pass bound: '+key)
    v=ordered(record['vertices_xy']);c=ordered(record['centers_xy']);K=np.asarray(record['K'],float)
    if K.shape!=(3,3) or not np.isfinite(K).all(): raise ValueError('Invalid camera matrix')
    kinds=cfg.get('kinds',('C3','C2V','C1V'))
    selected=triples(v,c,kinds)[:cfg['observation_triples']]
    counts=dict(p3p_calls=0,p3p_failures=0,p3p_roots=0,pose_proposals=0,full_checks=0,
                refine_seeds=0,refine_objective_evaluations=0,refine_match_calls=0,
                observation_triples=len(selected),proposal_truncated=False)
    raw=[];seen=set();g=geometry();started=time.perf_counter()
    for kind,ids,xy,template,anchor in tasks(selected):
        if counts['p3p_calls']>=cfg['p3p_limit'] or counts['pose_proposals']>=cfg['proposal_limit']:
            counts['proposal_truncated']=True;break
        counts['p3p_calls']+=1
        corners=np.asarray(g.get_dynamic_corners('z',*np.degrees([anchor,anchor])),float)
        centers=np.asarray(g.CENTERS_3D,float)
        X=centers[list(template)] if kind=='C3' else (
            np.vstack((centers[template[0]],centers[template[1]],corners[template[2]])) if kind=='C2V'
            else np.vstack((centers[template[0]],corners[template[1]],corners[template[2]])))
        if np.linalg.norm(np.cross(X[1]-X[0],X[2]-X[0]))<1e-9: continue
        try:
            n,rs,ts=cv2.solveP3P(np.ascontiguousarray(X).reshape(3,1,3),
                np.ascontiguousarray(xy).reshape(3,1,2),K,None,flags=cv2.SOLVEPNP_AP3P)
        except cv2.error: counts['p3p_failures']+=1;continue
        counts['p3p_roots']+=int(n)
        for root_index,(r,t) in enumerate(zip(rs,ts)):
            if not np.isfinite(r).all() or not np.isfinite(t).all(): continue
            R=cv2.Rodrigues(r)[0];t=t.ravel()
            for a,b in pose_angles(kind,template,anchor,R,t,K,v,ids):
                if counts['pose_proposals']>=cfg['proposal_limit']: break
                counts['pose_proposals']+=1
                q=canonicalize_q_angles(np.r_[r.ravel(),t,a,b])
                fingerprint=np.round(q,7).tobytes()
                if fingerprint in seen: continue
                seen.add(fingerprint)
                provisional=dict(q=q)
                if not _legal(provisional,g): continue
                pv,pc=project_state(q,K,g);dist=[]
                for observed,predicted in ((v,pv),(c,pc)):
                    if len(observed): dist.extend(np.linalg.norm(observed[:,None]-predicted[None,:],axis=2).min(1))
                if not dist: continue
                d=np.asarray(dist);score=(-int(np.sum(d<=5.)),float(np.mean(np.minimum(np.maximum(d-3.,0.),30.)**2)))
                raw.append((score,q,('mixed',kind,ids,template,anchor,root_index,a,b)))
    raw.sort(key=lambda x:(x[0],str(x[2])))
    pool=[];token=ACTIVE_IMAGE.set(tuple(record['image_size']))
    try:
        for _,q,key in raw[:cfg['raw_full_checks']]:
            if counts['full_checks']>=cfg['full_checks_limit']: break
            counts['full_checks']+=1
            try: item=_item(q,v,c,K,g,'mixed_'+key[1],key)
            except (ValueError,cv2.error,np.linalg.LinAlgError): continue
            pool.append(item)
        seeds=_distinct(pool,tol=.5)[:cfg['refine_seeds']]
        for parent in seeds:
            reserve=cfg['max_outer']*cfg['max_nfev']+cfg['max_outer']+2
            if counts['full_checks']+reserve>cfg['full_checks_limit']: break
            counts['refine_seeds']+=1
            r=refine_mixed_state(parent['q'],v,c,K,record['image_size'],
                max_outer=cfg['max_outer'],max_nfev=cfg['max_nfev'])
            counts['refine_objective_evaluations']+=r['objective_evaluations']
            counts['refine_match_calls']+=r['match_calls']
            counts['full_checks']+=r['objective_evaluations']+r['match_calls']
            if r.get('changed') and r['legal']:
                counts['full_checks']+=1
                item=_item(r['q'],v,c,K,g,'mixed_refined',('mixed_refined',str(parent['source_key'])))
                item['nfev']=r['objective_evaluations'];pool.append(item)
        legal=[i for i in pool if _legal(i,g)]
        final=_select_bounded_diverse_impl(legal,limit=cfg['final_limit'],score_slots=4,
            separation_px=3.,representative_limit=32,support_slack=1)
        outputs=[]
        for i,item in enumerate(final,1):
            q=item['q'];m=item['match']
            outputs.append(dict(rank=i,candidate_id=hashlib.sha1(np.ascontiguousarray(q).view(np.uint8)).hexdigest()[:16],
                rvec=q[:3].tolist(),tvec=q[3:6].tolist(),axis='z',theta1_deg=float(np.degrees(q[6])),theta2_deg=float(np.degrees(q[7])),
                source=item['source'],observation_support=m.vertices.correct_count+m.centers.correct_count,
                point_cost=float(item['cost']),function_evaluations=item.get('nfev',0)))
    finally: ACTIVE_IMAGE.reset(token)
    assert counts['full_checks']<=cfg['full_checks_limit']
    return dict(candidates=outputs,empty_slots=16-len(outputs),work_counts=counts,
        observed_point_count=len(v)+len(c),status='EXPERIMENTAL' if outputs else 'NO_SUPPORTED_PROPOSAL',
        timings=dict(total_ms=1000*(time.perf_counter()-started)),raw_retained=len(raw),checked_pool_size=len(pool))
