"""Bounded fallback over an existing frame-local pool; no queries or GT."""
import time
from collections import Counter
import numpy as np
from two_dummy import match
from packed_members import PackedMemberArrays
from compiled_residuals import fixed_residuals
from column_hypotheses import ColumnHypotheses
from native_pool_heap import NativeSearch
from batch_fit_primitives import BatchFitFrame

def fill(candidates,count,occupancy,used):
    best={}
    for c in candidates:
        m=int(c['member'])
        if m in used:continue
        key=(c['exact_score'],c['triangle'],c['entry'],c['hypothesis_index'])
        if m not in best or key<best[m][0]:best[m]=(key,c)
    groups={}
    for _,c in best.values():groups.setdefault(c['family'],[]).append(c)
    for f in groups:groups[f].sort(key=lambda c:(c['exact_score'],c['member'],c['triangle'],c['entry']))
    order=sorted(groups,key=lambda f:(groups[f][0]['exact_score'],f));out=[];counts=Counter(occupancy);pos={f:0 for f in groups}
    for target in (1,2):
        for f in order:
            if len(out)==count:return out
            if counts[f]>=target or pos[f]>=len(groups[f]):continue
            out.append(groups[f][pos[f]]);pos[f]+=1;counts[f]+=1
    return out

def run(columns,obs,kinds,base,fitter,H):
    start=time.perf_counter();n=len(obs);assert n>=6;count=len(columns['member']);assert count<=4096
    mem=PackedMemberArrays(base);nearest=np.empty((count,n))
    for off in range(0,count,256):
        end=min(off+256,count);xy,ty=mem.batch(columns['member'][off:end]);nearest[off:end]=fixed_residuals(xy,ty,obs,kinds,columns['scale'][off:end],columns['translation'][off:end])
    raw=np.sort(nearest,axis=1)[:,:-2].mean(1);need=np.bincount(kinds,minlength=2);deficit=np.maximum(need-columns['typed_counts'],0).sum(1)
    mask=columns['bounded']&(deficit<=2)&np.isfinite(raw);hyps=ColumnHypotheses(columns,mask,raw)
    def exact(h):
        xy,ty=base.member_points(h['member']);return match(obs,kinds,xy,ty,h['scale'],np.array(h['translation']))
    search=NativeSearch(hyps,exact,'two_dummy');search.advance(64,16)
    requests=fill(search.confirmed,16,{},set());counts=Counter(c['family'] for c in requests);used={c['member'] for c in requests};requests+=fill(search.evaluated,16-len(requests),counts,used);assert len(requests)<=16 and len(search.evaluated)<=64
    grouped={}
    for i,c in enumerate(requests):grouped.setdefault(tuple(c['retained_observation_indices']),[]).append((i,c))
    fits=[None]*len(requests);fit_counts=Counter()
    for keep,group in grouped.items():
        keep=np.asarray(keep,int);sub=BatchFitFrame(fitter.member_cache,obs[keep],kinds[keep]);rr=[(c['member'],None,c['scale'],np.asarray(c['translation'])) for _,c in group]
        results=sub.fit_many(rr,(.4,1.3),50.,20.)
        for (i,c),row in zip(group,results):
            if row is None:continue
            assert np.array_equal(row[6],np.arange(n-2));mapped=keep[row[6]];assert mapped.tolist()==c['retained_observation_indices'];assert set(mapped).isdisjoint(c['excluded_observation_indices']);fits[i]=row[:6]+(mapped,i)
        fit_counts.update(sub.counts)
    fitted=[r for r in fits if r is not None];byfam={}
    for r in fitted:byfam.setdefault(int(base.member_family[r[1]]),[]).append(r)
    for f in byfam:byfam[f].sort(key=lambda r:(r[0],r[1]))
    order=sorted(byfam,key=lambda f:(byfam[f][0][0],f));ordered=[]
    for rank in range(2):
        for f in order:
            if rank<len(byfam[f]):ordered.append(byfam[f][rank])
    seeds=[];lift_frame=BatchFitFrame(fitter.member_cache,obs,kinds)
    for row,q in lift_frame.lift_fitted(ordered,H,16):
        score,member,s,t,error,slots,keep,ix=row;c=requests[ix]
        seeds.append(dict(q=q.tolist(),family_id=int(base.member_family[member]),member_row=int(member),similarity_scale=s,similarity_translation=t.tolist(),coherent_fit_mse=score,coherent_fit_max=error,coherent_assignment=slots.tolist(),exclusion_mode='two',excluded_observation_indices=c['excluded_observation_indices'],generation_excluded_observation_indices=c['excluded_observation_indices'],retained_observation_indices=keep.tolist(),supplement_arm='zero_seed_two_dummy',supplement_request_index=ix))
    fit_counts.update(lift_frame.counts)
    out=dict(pool_count=count,eligible_hypotheses=len(hyps),exact_count=len(search.evaluated),fit_count=len(requests),fit_pass=len(fitted),seed_count=len(seeds),no_new_queries=True,fit_counts=dict(fit_counts),wall_s=time.perf_counter()-start,search=search.last_status,seeds=seeds,requests=requests)
    search.close();return out
