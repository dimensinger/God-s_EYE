"""A uses GT only to choose starts; B consumes observation alone."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from .common import CONFIG,read
from .geometry import anchors,normalize_rays,to_camera,to_core,ray_rotation,project,visible
from .refine import assign,candidate,in_distance_domain,input_points
from .axis_adapter import scene_as_z

def select_A_proj(observation, truth, library):
    """Offline symmetric class-balanced visible-pixel Chamfer nearest16.

    Every template is scored, with no truncation or observed point noise.
    GT selects starts only; refinement still sees observations exclusively.
    This diagnostic does not upper-bound nonlinear refinement success.
    """
    anchor=anchors(observation['observed_rois'][0]['roi'])[0]
    K=np.asarray(observation['K'],float);width,height=observation['image_size']
    qgt=scene_as_z(truth['scene']);target,_=project(qgt,K)
    gt_mask=visible(qgt,K,(width,height))
    xy=np.load(library/'xy.npy',mmap_mode='r');mask=np.load(library/'mask.npy',mmap_mode='r')
    core=np.load(library/'core.npy',mmap_mode='r');Q=ray_rotation(anchor,K)
    scores=np.full(len(core),np.inf);cfg=read(CONFIG)
    for start in range(0,len(core),8192):
        stop=min(start+8192,len(core));v=np.asarray(mask[start:stop]).copy()
        rays=np.concatenate((xy[start:stop],np.ones((stop-start,14,1))),axis=-1)@Q
        h=rays@K.T;uv=h[...,:2]/h[...,2,None]
        v &= (h[...,2]>0)&(uv[...,0]>=0)&(uv[...,0]<width)&(uv[...,1]>=0)&(uv[...,1]<height)
        loss=np.zeros(stop-start)
        for begin,end in ((0,8),(8,14)):
            pts=target[begin:end][gt_mask[begin:end]];vm=v[:,begin:end];count=vm.sum(axis=1)
            if not len(pts):
                loss+=(count>0)*(width**2+height**2)
                continue
            dist=((uv[:,begin:end,None,:]-pts[None,None,:,:])**2).sum(axis=-1)
            forward=np.where(vm[:,:,None],dist,np.inf).min(axis=1).mean(axis=1)
            backward=np.where(vm,dist.min(axis=2),0.).sum(axis=1)/np.maximum(count,1)
            loss+=.5*(forward+backward)
        in_domain=(core[start:stop,3]>=cfg['distance_range'][0]-1e-10)&(core[start:stop,3]<=cfg['distance_range'][1]+1e-10)
        scores[start:stop]=np.where(in_domain,loss,np.inf)
    selected=[];ids=[];guard=SurfaceGuard()
    for index in np.argsort(scores,kind='stable'):
        if not np.isfinite(scores[index]):break
        q=to_camera(core[index],anchor,K)
        if not guard.valid(candidate(q),'A_proj_initial'):continue
        selected.append(q);ids.append(int(index))
        if len(selected)==16:break
    return selected,dict(gt_assisted=True,full_library_scored=len(core),template_ids=ids,
        projection_scores_px2=[float(scores[i]) for i in ids],anchor_count=1,
        metric='sum over classes of symmetric mean squared nearest-visible-point pixel distances; no cutoff',
        diagnostic_not_success_upper_bound=True)

def select_A(observation,truth,library):
    boxes=observation.get('observed_rois',[])
    if len(boxes)!=1:return [],dict(gt_assisted=True,reason='UNSUPPORTED_ROI_COUNT')
    try:center=anchors(boxes[0]['roi'])[0]
    except (ValueError,TypeError,KeyError):return [],dict(gt_assisted=True,reason='INVALID_ROI')
    K=np.asarray(observation['K'],float);qgt=scene_as_z(truth['scene']);qcore=to_core(qgt,center,K)
    grid=np.load(library/'grids.npz');R=Rotation.from_rotvec(grid['rotvec']).as_matrix();target=cv2.Rodrigues(qcore[:3])[0]
    a=grid['angles'];d=grid['distance'];cfg=read(CONFIG)
    ad=((a-qcore[4:6]+np.pi/4)%(np.pi/2)-np.pi/4)
    angle=np.sum((ad/np.radians(15))**2,axis=1)
    angular=np.arccos(np.clip((np.einsum('nij,ij->n',R,target)-1)/2,-1,1))
    rotation=(angular/np.radians(30))**2
    distance=(np.log(d/qcore[3])/cfg.get('A_distance_log_step',np.log(d[1]/d[0])))**2
    score=(angle[:,None,None]+rotation[None,:,None]+distance[None,None,:]).reshape(-1)
    ordered=np.argsort(score,kind='stable');core=np.load(library/'core.npy',mmap_mode='r')
    selected=[];ids=[];guard=SurfaceGuard();rejected=0
    for index in ordered:
        q=to_camera(core[index],center,K)
        if not in_distance_domain(q,cfg) or not guard.valid(candidate(q),'A_initial'):
            rejected+=1;continue
        selected.append(q);ids.append(int(index))
        if len(selected)==16:break
    return selected,dict(gt_assisted=True,full_library_scored=len(score),template_ids=ids,rejected_before_16=rejected,
        true_distance=float(np.linalg.norm(qgt[3:6])/3),anchor_count=1)

def select_B(observation,library):
    """This function has no truth or lineage input."""
    data,state=input_points(observation)
    if state in ('NO_ROI','UNSUPPORTED_ROI_COUNT','INVALID_ROI','NO_OBSERVATIONS'):
        return [],dict(gt_assisted=False,reason=state,pool=0,scan_items=0)
    cfg=read(CONFIG);anchor=anchors(observation['observed_rois'][0]['roi'])[0];normalized=normalize_rays(data['xy'],anchor,data['K'])
    xy=np.load(library/'xy.npy',mmap_mode='r');mask=np.load(library/'mask.npy',mmap_mode='r');core=np.load(library/'core.npy',mmap_mode='r')
    quota=cfg['retrieval']['reference_pool'];winners=[]
    for start in range(0,len(core),8192):
        stop=min(start+8192,len(core));coords=xy[start:stop];valid=mask[start:stop];loss=np.zeros(stop-start)
        for p,kind in zip(normalized,data['kind']):
            begin,end=(0,8) if kind==0 else (8,14)
            dist=np.linalg.norm(coords[:,begin:end]-p,axis=-1)
            dist=np.where(valid[:,begin:end],dist,np.inf)
            loss+=np.minimum(np.min(dist,axis=1)*data['K'][0,0],20.)
        domain=(core[start:stop,3]>=cfg['distance_range'][0]-1e-10)&(core[start:stop,3]<=cfg['distance_range'][1]+1e-10)
        loss=np.where(domain,loss,np.inf)
        keep=np.argsort(loss,kind='stable')[:min(quota,len(loss))]
        winners.extend((float(loss[j]),start+int(j)) for j in keep if np.isfinite(loss[j]))
    winners.sort();pool=winners[:quota];guard=SurfaceGuard();scored=[]
    for cheap,index in pool:
        q=to_camera(core[index],anchor,data['K'])
        if not in_distance_domain(q,cfg) or not guard.valid(candidate(q),'B_reference'):continue
        score,_,support=assign(q,data)
        if support:scored.append((score,index,q))
    scored.sort(key=lambda row:row[:2]);kept=[]
    for row in scored:
        q=row[2]
        if any(np.linalg.norm(q[6:]-r[2][6:])<np.radians(7.5) and np.linalg.norm(q[:3]-r[2][:3])<np.radians(10)
               and np.linalg.norm(q[3:6]-r[2][3:6])/max(np.linalg.norm(q[3:6]),1)<.03 for r in kept):continue
        kept.append(row)
        if len(kept)==16:break
    return [r[2] for r in kept],dict(gt_assisted=False,pool=len(pool),scan_items=len(core),valid_scored=len(scored),
        template_ids=[int(r[1]) for r in kept],anchor_count=1,limited_reference_not_global_optimum=True)
