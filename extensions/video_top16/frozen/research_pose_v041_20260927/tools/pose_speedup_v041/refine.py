"""Independent visible-only partial assignment and continuous 16-start refinement."""
import hashlib,time
from scipy.optimize import linear_sum_assignment,least_squares
from .common import *
from .geometry import *
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from .residuals import vector_huber,vector_unmatched

def input_points(observation):
    boxes=observation.get('observed_rois',[])
    if len(boxes)!=1:return None,'NO_ROI' if not boxes else 'UNSUPPORTED_ROI_COUNT'
    try:roi=np.asarray(boxes[0]['roi'],float)
    except (KeyError,TypeError,ValueError):return None,'INVALID_ROI'
    if roi.shape!=(4,) or not np.isfinite(roi).all() or np.any(roi[2:]<=roi[:2]):return None,'INVALID_ROI'
    if not observation.get('image_size'):raise ValueError('Image size required')
    if np.any(np.asarray(observation.get('distortion_coefficients',[]))!=0):raise ValueError('Non-rectified points unsupported')
    xy=[];kind=[];weight=[]
    for name,k in [('vertex',0),('center',1)]:
        for p in boxes[0].get('points',{}).get(name,[]):
            xy.append(p['xy_full']);kind.append(k);weight.append(p.get('confidence',1.))
    values=dict(xy=np.asarray(xy,float).reshape(-1,2),kind=np.asarray(kind,int),weight=np.clip(np.asarray(weight,float),.05,1.),K=np.asarray(observation['K'],float),image=observation['image_size'],roi=roi)
    if not np.isfinite(values['xy']).all():raise ValueError('Nonfinite observations')
    return values,'NO_OBSERVATIONS' if not xy else ('LOW_INFORMATION' if len(xy)<3 else 'OK')

def rho(distance):
    d=np.asarray(distance)/3.;return np.where(d<=1,.5*d*d,d-.5)
def matched_error_px(q,data,slots):
    ids=np.flatnonzero(slots>=0)
    if not len(ids):return None
    uv,_=project(q,data['K'])
    return float(np.mean(np.linalg.norm(uv[slots[ids]]-data['xy'][ids],axis=1)))
def assign(q,data):
    xy,depth=project(q,data['K']);mask=visible(q,data['K'],data['image']);n=len(data['xy'])
    distance=np.linalg.norm(data['xy'][:,None]-xy[None],axis=-1);compatible=data['kind'][:,None]==(np.arange(14)>=8)[None,:]
    good=compatible&mask[None,:]&(distance<=40.)
    cost=np.full((n,14+n),1e6);cost[:,:14]=np.where(good,rho(distance)*data['weight'][:,None],1e6)
    cost[np.arange(n),14+np.arange(n)]=rho(20.)*data['weight']
    r,c=linear_sum_assignment(cost);slots=np.full(n,-1,int);slots[r[c<14]]=c[c<14]
    return float(cost[r,c].sum()/max(n,1)),slots,int((slots>=0).sum())

def candidate(q,rank=1,source='v041',**extra):
    q=np.asarray(q,float)
    return dict(rank=rank,candidate_id=hashlib.sha1(q.tobytes()).hexdigest()[:16],rvec=q[:3].tolist(),tvec=q[3:6].tolist(),axis='z',
        theta1_deg=float(np.degrees(q[6])),theta2_deg=float(np.degrees(q[7])),source=source,**extra)

def in_distance_domain(q,cfg):
    d=float(np.linalg.norm(np.asarray(q)[3:6])/3.)
    lower,upper=cfg['distance_range']
    return np.isfinite(d) and lower-1e-10<=d<=upper+1e-10

def refine_one(q,data,cfg):
    q=np.asarray(q,float).copy();guard=SurfaceGuard();calls=0;counted_steps=0;updates=0;domain_rejections=0
    if not in_distance_domain(q,cfg) or not guard.valid(candidate(q),'initial'):return None,dict(reason='INVALID_DOMAIN_OR_FULL_SURFACE_DEPTH',residual_calls=0,optimizer_steps=0)
    score,slots,support=assign(q,data);initial=score;initial_support=support
    initial_error=matched_error_px(q,data,slots)
    coarse_report=None
    if cfg.get('coarse',{}).get('enabled',False):
        from .coarse import prepare
        q,coarse_report=prepare(q,data,cfg)
        calls+=coarse_report['residual_calls'];counted_steps+=coarse_report['optimizer_steps']
        score,slots,support=assign(q,data)
        coarse_report['strict_support_after_coarse']=support
    if not support:return q,dict(reason='ALL_UNMATCHED',residual_calls=calls,optimizer_steps=counted_steps,score=score,initial=initial,support=0,initial_support=initial_support,coarse=coarse_report)
    for outer in range(cfg['refinement']['outer']):
        score,slots,support=assign(q,data)
        if not support:break
        origin=q.copy();delta=np.array([np.radians(20)]*3+[max(np.linalg.norm(q[3:6]),3.)*.15]*3+[np.radians(20)]*2)
        def residual(step):
            nonlocal calls,domain_rejections
            calls+=1;state=origin+step*delta
            if not in_distance_domain(state,cfg):
                domain_rejections+=1
                return vector_unmatched(data['weight']).ravel()
            if not guard.valid(candidate(state),'residual'):return vector_unmatched(data['weight']).ravel()
            uv,_=project(state,data['K']);mask=visible(state,data['K'],data['image'])
            out=vector_unmatched(data['weight'])
            ids=np.flatnonzero(slots>=0);ids=ids[mask[slots[ids]]]
            out[ids]=vector_huber(uv[slots[ids]]-data['xy'][ids],data['weight'][ids])
            return out.ravel()
        fit=least_squares(residual,np.zeros(8),bounds=(-np.ones(8),np.ones(8)),max_nfev=cfg['refinement']['max_nfev'],
                          ftol=1e-5,xtol=1e-5,gtol=1e-5)
        counted_steps+=fit.nfev;trial=origin+fit.x*delta;updates+=1
        if not in_distance_domain(trial,cfg):domain_rejections+=1
        elif guard.valid(candidate(trial),'acceptance'):
            new,_,_=assign(trial,data)
            if new<score-1e-10:q=trial;score=new
        if np.linalg.norm(q-origin)<1e-10:break
    final,final_slots,support=assign(q,data)
    return q,dict(reason='COMPLETE',initial=initial,score=final,support=support,initial_support=initial_support,initial_mean_error_px=initial_error,final_mean_error_px=matched_error_px(q,data,final_slots),residual_calls=calls,optimizer_steps=counted_steps,correspondence_updates=updates,
        full_surface_checks=guard.requests,distance_domain_rejections=domain_rejections,coarse=coarse_report)

def solve_starts(observation,starts,cfg):
    beginning=time.perf_counter();data,state=input_points(observation)
    if state in ('NO_ROI','UNSUPPORTED_ROI_COUNT','INVALID_ROI','NO_OBSERVATIONS'):
        return dict(candidates=[],candidate_limit=16,empty_slots=16,status=state,work_counts=dict(refined_starts=0,residual_calls=0),timings=dict(total_ms=(time.perf_counter()-beginning)*1000))
    guard=SurfaceGuard();pool=[];reports=[];seen=set()
    for rank,q in enumerate(starts[:16]):
        q=np.asarray(q,float)
        if not in_distance_domain(q,cfg) or not guard.valid(candidate(q),'parent'):reports.append(dict(reason='INVALID_PARENT'));continue
        score,_,support=assign(q,data)
        if support:pool.append((score,q,rank,'parent'))
        result,report=refine_one(q,data,cfg);reports.append(report)
        if result is not None and report.get('support',0)>0:pool.append((report['score'],result,rank,'refined'))
    output=[]
    # Keep distinct 3D explanations even if their few visible points coincide.
    for score,q,parent,kind in sorted(pool,key=lambda x:(x[0],x[2],x[3])):
        identity=tuple(np.round(q,10))
        if identity in seen:continue
        c=candidate(q,len(output)+1,source='v041_'+kind,parent_index=parent,observation_cost=score)
        if in_distance_domain(q,cfg) and guard.valid(c,'final'):
            seen.add(identity);output.append(c)
        if len(output)==16:break
    return dict(candidates=output,candidate_limit=16,empty_slots=16-len(output),status=state if output else 'NO_SUPPORTED_CANDIDATE',
        work_counts=dict(refined_starts=sum(r.get('reason')!='INVALID_PARENT' for r in reports),residual_calls=sum(r.get('residual_calls',0) for r in reports),
                         distance_domain_rejections=sum(r.get('distance_domain_rejections',0) for r in reports),
                         optimizer_steps=sum(r.get('optimizer_steps',0) for r in reports),actual_start_slots=len(starts[:16])),
        start_reports=reports,timings=dict(total_ms=(time.perf_counter()-beginning)*1000))
