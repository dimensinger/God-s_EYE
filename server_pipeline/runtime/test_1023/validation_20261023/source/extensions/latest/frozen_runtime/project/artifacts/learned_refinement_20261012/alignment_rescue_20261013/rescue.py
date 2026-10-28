"""GT-free indexed common-scale/translation seed retrieval. Experimental dev only."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[key]='1'
import sys,json,time,itertools
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
BASE=Path(__file__).resolve().parent; SRC=BASE.parent
sys.path[:0]=[str(SRC),str(SRC/'evaluation')]
from retrieval_candidates import RetrievedCandidates,observation_arrays,lift_q_fast_batch,g


def descriptors(xy,types):
    """Batch [members,points,2] -> all unordered triangles canonical longest edge."""
    n=xy.shape[1];combs=np.array(list(itertools.combinations(range(n),3)))
    p=xy[:,combs];d=np.stack([p[:,:,1]-p[:,:,0],p[:,:,2]-p[:,:,0],p[:,:,2]-p[:,:,1]],2);length=np.sum(d*d,axis=-1)
    longest=length.argmax(2);endpoints=np.array([[0,1,2],[0,2,1],[1,2,0]])[longest]
    ids=np.take_along_axis(np.broadcast_to(combs[None],endpoints.shape),endpoints,2)
    pts=np.take_along_axis(p,endpoints[...,None],2)
    swap=(pts[:,:,1,0]<pts[:,:,0,0]);ids[swap]=ids[swap][:,[1,0,2]];pts[swap]=pts[swap][:,[1,0,2]]
    edge=pts[:,:,1]-pts[:,:,0];third=pts[:,:,2]-pts[:,:,0];L=np.linalg.norm(edge,axis=-1)
    desc=np.concatenate([edge,third],axis=-1)/np.maximum(L[...,None],1e-9)
    ty=np.take_along_axis(np.broadcast_to(types[:,None,:],(len(types),len(combs),n)),ids,2)
    code=ty@np.array([4,2,1]);area=np.abs(edge[:,:,0]*third[:,:,1]-edge[:,:,1]*third[:,:,0]);quality=area # wide, non-collinear anchors
    return desc,code,ids,L,quality


def build_index(per_type=2):
    t=time.perf_counter();r=RetrievedCandidates(fast=True);members=np.unique(r.slot_reference_members);members=members[members<len(r.parameters)]
    features=[];codes=[];memberids=[];anchorids=[];orders=[]
    for n in range(6,11):
        group=members[r.member_typed_counts[members].sum(1)==n]
        for start in range(0,len(group),1024):
            ms=group[start:start+1024];xy=np.stack([r.member_points(int(m))[0] for m in ms]);ty=np.stack([r.member_points(int(m))[1] for m in ms])
            desc,code,ids,L,quality=descriptors(xy,ty)
            for k in range(8):
                score=np.where((code==k)&(L>=60),quality,-1.)
                top=np.argsort(-score,axis=1,kind='stable')[:,:per_type];rows=np.repeat(np.arange(len(ms)),per_type);cols=top.ravel();ok=score[rows,cols]>0
                rows=rows[ok];cols=cols[ok]
                features.append(desc[rows,cols].astype('float32'));codes.append(code[rows,cols].astype('uint8'));memberids.append(ms[rows].astype('int32'));anchorids.append(ids[rows,cols].astype('uint8'));orders.append(np.tile(np.arange(per_type),len(ms))[ok].astype('uint8'))
        print('built n',n,'elapsed',time.perf_counter()-t,flush=True)
    out={k:np.concatenate(v) for k,v in [('features',features),('codes',codes),('members',memberids),('anchors',anchorids),('orders',orders)]}
    np.savez(BASE/'triangle_index.npz',**out)
    meta=dict(entries=len(out['members']),unique_reference_members=len(members),per_type=per_type,max_per_member=8*per_type,bytes=sum(v.nbytes for v in out.values()),build_seconds=time.perf_counter()-t)
    (BASE/'index_meta.json').write_text(json.dumps(meta,indent=2));print(meta)


class AlignmentRescue:
    def __init__(self,base=None,neighbors=8,max_triangles=24,prefit=64,per_type=2,scale_bounds=(.65,1.6),shift_bound=100.,fit_error=20.,prune_counts=False):
        self.base=base or RetrievedCandidates(fast=True);self.neighbors=neighbors;self.max_triangles=max_triangles;self.prefit=prefit;self.scale_bounds=scale_bounds;self.shift_bound=shift_bound;self.fit_error=fit_error;self.prune_counts=prune_counts
        data=np.load(BASE/'triangle_index.npz');keep=data['orders']<per_type;self.data={k:data[k][keep] for k in data.files};self.ids=[];self.trees=[]
        for k in range(8):
            ids=np.flatnonzero(self.data['codes']==k);self.ids.append(ids);self.trees.append(cKDTree(self.data['features'][ids]))
    def proposals(self,obs,types):
        d,code,anchor,L,quality=descriptors(obs[None],types[None]);d,code,anchor,L,quality=[a[0] for a in (d,code,anchor,L,quality)]
        sel=np.argsort(-quality,kind='stable')[:self.max_triangles];sel=sel[L[sel]>=40]
        out=[];distances=[];triples=[]
        for k in range(8):
            ii=sel[code[sel]==k]
            if not len(ii) or not len(self.ids[k]):continue
            distance,nn=self.trees[k].query(d[ii],k=self.neighbors,workers=1)
            distance=np.asarray(distance).reshape(len(ii),-1);nn=np.asarray(nn).reshape(len(ii),-1)
            valid=np.isfinite(distance);rows,cols=np.where(valid)
            out.extend(self.ids[k][nn[rows,cols]]);distances.extend(distance[rows,cols]);triples.extend(anchor[ii[rows]])
        if not out:return [],dict(neighbor_entries_returned=0,distinct_members=0,query_triangles_total=len(d),query_triangles_selected=len(sel),index_entries=len(self.data['members']))
        out=np.asarray(out);triples=np.asarray(triples);members=self.data['members'][out]
        # A batched nearest-point residual is cheap ranking only, never feasibility.
        points=np.zeros((len(out),10,2));pointtypes=np.full((len(out),10),-1)
        for i,m in enumerate(members):
            xy,ty=self.base.member_points(int(m));points[i,:len(xy)]=xy;pointtypes[i,:len(ty)]=ty
        a=points[np.arange(len(out))[:,None],self.data['anchors'][out]];b=obs[triples];am=a.mean(1);bm=b.mean(1);aa=a-am[:,None];bb=b-bm[:,None]
        s=np.sum(aa*bb,axis=(1,2))/np.maximum(np.sum(aa*aa,axis=(1,2)),1e-12);t=bm-s[:,None]*am
        projected=s[:,None,None]*points+t[:,None];cost=((obs[None,:,None]-projected[:,None])**2).sum(-1);cost=np.where(types[None,:,None]==pointtypes[:,None],cost,np.inf);score=cost.min(-1).mean(-1)
        center_shift=t+(s[:,None]-1)*160;good=(s>=self.scale_bounds[0])&(s<=self.scale_bounds[1])&(np.max(np.abs(center_shift),axis=1)<=self.shift_bound)
        alignment_bounds_excluded=int((~good).sum())
        cardinal_ok=np.all(np.stack([(pointtypes==k).sum(1)>=(types==k).sum() for k in (0,1)]),axis=0)
        if self.prune_counts:good &= cardinal_ok
        ranked=np.argsort(np.where(good,score,np.inf),kind='stable');seeds=[];seen=set()
        for i in ranked:
            if not np.isfinite(score[i]) or not good[i]:continue
            m=int(members[i])
            if m in seen:continue
            seen.add(m);seeds.append((float(score[i]),m,float(s[i]),t[i].copy()))
            if len(seeds)>=self.prefit:break
        return seeds,dict(neighbor_entries_returned=len(out),query_triangles_total=len(d),query_triangles_selected=len(sel),index_entries=len(self.data['members']),distinct_members=len(np.unique(members)),proposed_families=len(np.unique(self.base.member_family[members])),bounded_members=len(seen),typed_cardinality_impossible=int((~cardinal_ok).sum()),bounds_excluded=alignment_bounds_excluded,descriptor_distance_max=float(max(distances)))
    def __call__(self,query,initial=None):
        start=time.perf_counter();obs,types,H=observation_arrays(query);initial=initial if initial is not None else self.base(query)
        if initial['retrieval']['family_ids'] or len(obs)<4:
            initial['rescue']=dict(attempted=False);return initial
        t0=time.perf_counter();seeds,stats=self.proposals(obs,types);t1=time.perf_counter();fitted=[]
        for _,m,s,t in seeds:
            xy,ty=self.base.member_points(m);assignment=np.full(len(obs),-1);valid=True
            for _ in range(3):
                for kind in (0,1):
                    rr=np.flatnonzero(types==kind);cc=np.flatnonzero(ty==kind)
                    if len(rr)>len(cc):valid=False;break
                    if not len(rr):continue
                    cost=((obs[rr,None]-(s*xy[cc]+t)[None])**2).sum(2);a,b=linear_sum_assignment(cost);assignment[rr[a]]=cc[b]
                if not valid:break
                x=xy[assignment];xm=x.mean(0);ym=obs.mean(0);xx=x-xm;s=float(np.sum(xx*(obs-ym))/max(np.sum(xx*xx),1e-12));t=ym-s*xm
            if not valid:continue
            residual=np.linalg.norm(s*xy[assignment]+t-obs,axis=1);shift=t+(s-1)*160
            if not self.scale_bounds[0]<=s<=self.scale_bounds[1] or np.max(np.abs(shift))>self.shift_bound or residual.max()>self.fit_error:continue
            fitted.append((float(np.mean(residual**2)),m,s,t,float(residual.max()),assignment.copy()))
        fitted.sort(key=lambda a:(a[0],a[1]));selected=fitted[:16];t2=time.perf_counter();candidates=[];lift_failures=0
        for score,m,s,t,err,assignment in selected:
            T=np.array([[s,0,t[0]],[0,s,t[1]],[0,0,1.]])
            try:
                q,meta=lift_q_fast_batch([self.base.parameters[m]],np.linalg.inv(T)@H)
                if not np.isfinite(q).all():raise ValueError('Nonfinite physical lift')
            except (ValueError,np.linalg.LinAlgError):
                lift_failures+=1;continue
            candidates.append(dict(q=q[0].tolist(),family_id=int(self.base.member_family[m]),member_row=m,similarity_scale=s,similarity_translation=t.tolist(),similarity_center_shift=(t+(s-1)*160).tolist(),coherent_fit_mse=score,coherent_fit_max=err,coherent_assignment=assignment.tolist()))
        end=time.perf_counter();initial=dict(initial);initial['candidates']=candidates
        initial['rescue']=dict(attempted=True,**stats,matched_members=len(fitted),matched_families=len(set(int(self.base.member_family[r[1]]) for r in fitted)),selected=len(selected),physical_lift_failures=lift_failures,selected_families=len(set(int(self.base.member_family[r[1]]) for r in selected)),timing_ms=dict(index=(t1-t0)*1000,coherent_fit=(t2-t1)*1000,physical_lift=(end-t2)*1000,total=(end-t0)*1000))
        return initial

if __name__=='__main__':build_index()
