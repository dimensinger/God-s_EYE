"""GT-free strict retrieval -> actual member Top16 -> physical observed-box lift.

No cross-member synthetic pose is constructed. Each family contributes <=2 real
members selected by the already persisted corner/center maximum-count references.
The cheap rank is a typed injective point assignment in each member's OWN ROI.
Only selected <=16 poses are physically lifted and visibility checked. H remains
fixed. This baseline does not enumerate image shifts/scales or generate proposals.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[_k]='1'
import sys,time,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[3]
SUPPORT=ROOT/'artifacts/pose_family_v1/pointcloud_support_lookup'
sys.path.insert(0,str(SUPPORT/'hull_dilated5'))
sys.path.insert(0,str(ROOT/'artifacts/pose_family_v1/D'))
from fast_dilated_lookup import FastDilatedHullLookup
import solver as S
g=S.g
VERSION='real_refmembers2_ownroi_assignment_top16_physicallift3_v1'


def observation_arrays(query):
    # Explicit online fields only; deliberately never consult diagnostic fields.
    points=query['points'];obs=np.asarray([p['xy'] if 'xy' in p else p['xy_roi'] for p in points],float).reshape(-1,2)
    names={'corner':0,'center':1}
    types=np.asarray([names[p['type']] for p in points],np.int64)
    H=np.asarray(query['H_full_to_roi'],float)
    if not np.array_equal(np.asarray(query['K'],float),g.K):raise ValueError('Only calibrated K1400 supported')
    if not np.isfinite(obs).all() or H.shape!=(3,3) or not np.isfinite(H).all():raise ValueError('Invalid observation')
    if not (H[0,0]>0 and H[1,1]==H[0,0] and H[0,1]==H[1,0]==0 and np.array_equal(H[2],[0,0,1])):raise ValueError('Continuous square H required')
    return obs,types,H


def typed_assignment_score(obs,types,xy,point_types):
    """Mean squared distance with explicit 320^2 penalty per unmatched observation.
    Missing observations do not penalize extra model points. This score is never
    called a feasible match; strict feasibility is independently checked below.
    """
    total=0.;missing=0
    for typ in (0,1):
        a=obs[types==typ];b=xy[point_types==typ]
        if not len(a):continue
        if not len(b):missing+=len(a);continue
        cost=np.sum((a[:,None]-b[None])**2,axis=2)
        rr,cc=linear_sum_assignment(cost);total+=float(cost[rr,cc].sum());missing+=len(a)-len(rr)
    return (total+missing*320.**2)/max(len(obs),1),missing


def project_q(q,H):
    return g.project_fixed_roi_q(q,H)[0]


def visible_q(q,image_wh=(1920,1080)):
    return g.C['_state'](np.asarray(q,float),g.K,np.asarray(image_wh,float),*[g.C[k] for k in ('COORDS','LOCAL','TRI','CORNERS','CENTERS','OWNERS')])[1]


_FAST_MODULES=None
def fast_modules():
    global _FAST_MODULES
    if _FAST_MODULES is None:
        sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
        import model
        import fast_guard
        _FAST_MODULES=(model,fast_guard)
    return _FAST_MODULES


def lift_q_fast(seed,H,roi_margin=1.5,rounds=3):
    """Same physical bbox-size/center updates using exact three-slab24 corners.
    Uses only raw library seed and fixed observed H. Positive-depth perspective
    extrema of each solid layer are attained at the outer slab corners.
    """
    _,guard=fast_modules();q=g.raw_to_internal(seed)
    center=g.apply_H(np.array([[160.,160.]]),np.linalg.inv(H))[0]
    gain=float(np.sqrt(abs(np.linalg.det(H[:2,:2]))));desired=320/(gain*roi_margin)
    for _ in range(rounds):
        box,depth=guard.bbox_q(q,g.K)
        if box is None:raise ValueError('Nonpositive depth during physical lift')
        mid=(box[:2]+box[2:])/2;side=max(box[2:]-box[:2]);q[3:6]*=side/desired
        q[3]+=(center[0]-mid[0])*q[5]/g.K[0,0];q[4]+=(center[1]-mid[1])*q[5]/g.K[1,1]
    return q,dict(method='three_bbox_size_center_physical_translation_steps_exact24corner_support',rounds=rounds,projection_bbox_calls=rounds,
        assumptions='known centered square ROI with declared bbox margin; common camera axes and K; positive-depth solid rigid layers',seed_lift_validated=False,implementation_equivalence_validated=True)


def lift_q_fast_batch(seeds,H,roi_margin=1.5,rounds=3,q_initial=None):
    """Vectorized exact24-vertex version of lift_q_fast for one observed frame."""
    from scipy.spatial.transform import Rotation
    _,guard=fast_modules()
    q=np.stack([g.raw_to_internal(seed) for seed in seeds]) if q_initial is None else np.asarray(q_initial).copy()
    pts=np.broadcast_to(guard.VERTICES,(len(q),24,3)).copy()
    ang=np.where(guard.LAYER[None,:]>0,-q[:,6,None],np.where(guard.LAYER[None,:]<0,q[:,7,None],0))
    c,s=np.cos(ang),np.sin(ang);x=pts[:,:,0].copy();y=pts[:,:,1].copy()
    pts[:,:,0]=c*x-s*y;pts[:,:,1]=s*x+c*y
    rotated=pts@Rotation.from_rotvec(q[:,:3]).as_matrix().transpose(0,2,1)
    center=g.apply_H(np.array([[160.,160.]]),np.linalg.inv(H))[0]
    gain=float(np.sqrt(abs(np.linalg.det(H[:2,:2]))));desired=320/(gain*roi_margin)
    for _ in range(rounds):
        camera=rotated+q[:,None,3:6]
        if np.any(camera[:,:,2]<=1e-6/(56/3)):raise ValueError('Nonpositive depth during physical lift')
        h=camera@g.K.T;xy=h[:,:,:2]/h[:,:,2:];lo=xy.min(1);hi=xy.max(1)
        mid=(lo+hi)/2;side=(hi-lo).max(1);q[:,3:6]*=(side/desired)[:,None]
        q[:,3:5]+=(center-mid)*q[:,5,None]/np.array([g.K[0,0],g.K[1,1]])
    return q,dict(method='three_bbox_size_center_physical_translation_steps_batched_exact24corner_support',rounds=rounds,projection_bbox_calls=rounds,
        assumptions='known centered square ROI with declared bbox margin; common camera axes and K; positive-depth solid rigid layers',seed_lift_validated=False,implementation_equivalence_validated=True)


def validate_q(q,query,eps=5.,fast=False,prepared=None):
    obs,types,H=observation_arrays(query) if prepared is None else prepared
    if fast:
        model,_=fast_modules();uv=model.q_project(q,g.K,H);vis=model.q_visible(q,g.K)
    else:uv=project_q(q,H);vis=visible_q(q,query.get('image_size',(1920,1080)))
    assignment=S.match(uv,vis,obs,types)
    feasible=len(obs)>=4 and S.match(uv,vis,obs,types,eps=eps) is not None
    if assignment is None:max_error=None;rmse=None
    else:
        distances=np.linalg.norm(uv[assignment]-obs,axis=1);max_error=float(distances.max()) if len(distances) else None
        rmse=float(np.sqrt(np.mean(distances**2))) if len(distances) else None
    return dict(strict_all_observed_5px=bool(feasible),max_assignment_error_px=max_error,assignment_rmse_px=rmse,
                matches=None if assignment is None else assignment.tolist(),uv14=uv.tolist(),visible_mask=vis.tolist())


class RetrievedCandidates:
    def __init__(self,directory=SUPPORT,max_candidates=16,fast=False):
        if not 1<=max_candidates<=16:raise ValueError('At most16 candidate states')
        self.directory=Path(directory);self.max_candidates=max_candidates;self.fast=fast
        if fast:fast_modules()
        self.lookup=FastDilatedHullLookup(self.directory/'hull_dilated5')
        for name in ('parameters','member_family','member_point_offsets','member_typed_counts','slot_reference_members','support_xy','support_source_point','representative_id'):
            setattr(self,name,np.load(self.directory/(name+'.npy'),mmap_mode='r',allow_pickle=False))
        # One-time inverse permutation, no member search and no GT. Memory ~54MB.
        self.inverse_source=np.empty(len(self.support_source_point),np.uint32)
        self.inverse_source[self.support_source_point]=np.arange(len(self.support_source_point),dtype=np.uint32)
        self.cache={}

    def member_points(self,member):
        if member not in self.cache:
            a,b=self.member_point_offsets[member:member+2]
            xy=np.asarray(self.support_xy[self.inverse_source[a:b]])
            counts=self.member_typed_counts[member]
            pt=np.repeat(np.arange(2),counts)
            self.cache[member]=(xy,pt)
        return self.cache[member]

    def __call__(self,query):
        start=time.perf_counter();obs,types,H=observation_arrays(query)
        retrieved=self.lookup.query(obs,types+1,robust=False)
        after_lookup=time.perf_counter();ranked=[]
        if not retrieved['skipped']:
            for family in retrieved['family_ids']:
                for member in sorted(set(map(int,self.slot_reference_members[family]))):
                    if not 0<=member<len(self.parameters):continue
                    assert int(self.member_family[member])==family
                    xy,pt=self.member_points(member);score,missing=typed_assignment_score(obs,types,xy,pt)
                    ranked.append((score,missing,int(family),member))
        ranked.sort(key=lambda r:(r[0],r[1],r[2],r[3]));selected=ranked[:self.max_candidates]
        after_rank=time.perf_counter();candidates=[];lift_time=0.;validate_time=0.
        if self.fast and selected:
            t=time.perf_counter();fast_seeds=[self.parameters[row[3]] for row in selected];fast_originals=np.stack([g.raw_to_internal(raw) for raw in fast_seeds]);fast_qs,fast_meta=lift_q_fast_batch(fast_seeds,H,q_initial=fast_originals);lift_time=time.perf_counter()-t
        for rank,(score,missing,family,member) in enumerate(selected,1):
            raw=np.asarray(self.parameters[member]);original_q=fast_originals[rank-1] if self.fast else g.raw_to_internal(raw)
            t=time.perf_counter()
            if self.fast:q,meta=fast_qs[rank-1],fast_meta
            else:
                lifted,meta=S.lift_from_roi(raw,H,roi_margin=1.5,rounds=3);q=S.internal(lifted)
            if not self.fast:lift_time+=time.perf_counter()-t
            t=time.perf_counter();validation=validate_q(q,query,fast=self.fast,prepared=(obs,types,H) if self.fast else None);validate_time+=time.perf_counter()-t
            candidates.append(dict(rank=rank,family_id=family,member_row=member,representative_id=int(self.representative_id[member]),
                ownroi_score_mse=score,ownroi_unmatched_count=missing,raw_seed=raw.tolist(),original_seed_q=original_q.tolist(),q=q.tolist(),
                lift=meta,**validation))
        end=time.perf_counter()
        return dict(id=query['id'],method=VERSION,fast_exact_geometry=self.fast,routing_uses_gt=False,skipped=retrieved['skipped'],
            retrieval=retrieved,actual_representatives_ranked=len(ranked),candidates=candidates,
            timings_ms=dict(lookup=(after_lookup-start)*1000,cheap_rank=(after_rank-after_lookup)*1000,lift=lift_time*1000,
                            projection_visibility_validation=validate_time*1000,total=(end-start)*1000),
            counts=dict(network_calls=0,bbox_projection_calls=3*len(candidates),final_14point_projections=len(candidates),
                        visibility_calls=len(candidates),candidate_count=len(candidates),new_proposals=0))


def generate(queries_path,output_path,max_candidates=16,fast=False):
    queries=[json.loads(line) for line in Path(queries_path).read_text().splitlines() if line.strip()]
    t=time.perf_counter();engine=RetrievedCandidates(max_candidates=max_candidates,fast=fast);load_s=time.perf_counter()-t
    # First query warms native and geometry caches; explicitly excluded from pass.
    t=time.perf_counter();engine(queries[0]);warmup_s=time.perf_counter()-t
    rows=[]
    with Path(output_path).open('w') as handle:
        for query in queries:
            row=engine(query);handle.write(json.dumps(row)+'\n');handle.flush();rows.append(row)
    return rows,dict(load_s=load_s,warmup_s=warmup_s,backend=g.backend_info())

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--queries',required=True);parser.add_argument('--output',required=True);parser.add_argument('--max-candidates',type=int,default=16);parser.add_argument('--fast',action='store_true')
    args=parser.parse_args();rows,meta=generate(args.queries,args.output,args.max_candidates,fast=args.fast)
    summary=dict(meta=meta,frames=len(rows),skipped=sum(r['skipped'] for r in rows),frames_with_families=sum(bool(r['retrieval']['family_ids']) for r in rows),
                 candidates=sum(len(r['candidates']) for r in rows),strict5_frames=sum(any(c['strict_all_observed_5px'] for c in r['candidates']) for r in rows))
    summary['timings_ms']={key:dict(mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95)),max=float(max(v))) for key in rows[0]['timings_ms'] for v in [[r['timings_ms'][key] for r in rows]]}
    Path(args.output).with_suffix('.summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
