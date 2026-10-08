"""Reverse spatial lookup for the unchanged v0.4.1 coarse score.

This module replaces only the first 4096-template selection. The NumPy array
operations run in compiled code, while the small fixed neighboring-cell loop
stays in Python. No GT or frame identifier is accepted by this interface.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np


def reference_coarse_pool(normalized, kind, xy, mask, core, fx, quota=4096, distance_range=(5., 20.)):
    """Independent copy of the old NumPy score, for equivalence checks."""
    winners=[]
    for start in range(0,len(core),8192):
        stop=min(start+8192,len(core));coords=xy[start:stop];valid=mask[start:stop]
        loss=np.zeros(stop-start)
        for p,k in zip(normalized,kind):
            begin,end=(0,8) if k==0 else (8,14)
            dist=np.linalg.norm(coords[:,begin:end]-p,axis=-1)
            dist=np.where(valid[:,begin:end],dist,np.inf)
            loss+=np.minimum(np.min(dist,axis=1)*fx,20.)
        domain=(core[start:stop,3]>=distance_range[0]-1e-10)&(core[start:stop,3]<=distance_range[1]+1e-10)
        loss=np.where(domain,loss,np.inf)
        keep=np.argsort(loss,kind='stable')[:min(quota,len(loss))]
        winners.extend((float(loss[j]),start+int(j)) for j in keep if np.isfinite(loss[j]))
    winners.sort()
    return winners[:quota]


def _keys(x,y):
    """Signed 32-bit cell coordinates packed without key collisions."""
    x=np.asarray(x,dtype=np.int64);y=np.asarray(y,dtype=np.int64)
    if np.any((x<-(1<<31))|(x>=(1<<31))) or np.any((y<-(1<<31))|(y>=(1<<31))):
        raise ValueError('Grid cell outside signed 32-bit range')
    return ((x&0xffffffff)<<np.int64(32))|(y&0xffffffff)


class ReverseLookupIndex:
    def __init__(self,library:Path,cell_width=20./1920.,distance_range=(5.,20.)):
        beginning=perf_counter();self.library=Path(library)
        self.xy=np.load(self.library/'xy.npy',mmap_mode='r')
        self.mask=np.load(self.library/'mask.npy',mmap_mode='r')
        self.core=np.load(self.library/'core.npy',mmap_mode='r')
        self.n=len(self.core);self.cell_width=float(cell_width)
        self.distance_range=tuple(float(x) for x in distance_range)
        if self.xy.shape!=(self.n,14,2) or self.mask.shape!=(self.n,14):
            raise ValueError('Unexpected library shapes')
        self.domain=np.asarray((self.core[:,3]>=self.distance_range[0]-1e-10)&
                               (self.core[:,3]<=self.distance_range[1]+1e-10))
        flat=np.flatnonzero(self.mask.ravel() & np.repeat(self.domain,14))
        points=self.xy.reshape(-1,2)[flat]
        if not np.isfinite(points).all():raise ValueError('Nonfinite visible library point')
        gx=np.floor(points[:,0]/self.cell_width).astype(np.int64)
        gy=np.floor(points[:,1]/self.cell_width).astype(np.int64)
        keys=_keys(gx,gy)
        kind=(flat%14>=8).astype(np.int64)
        # Separate kinds while sorting all entries into contiguous grid cells.
        compound=np.empty(len(keys),dtype=[('kind',np.int8),('key',np.int64)])
        compound['kind']=kind
        compound['key']=keys
        order=np.argsort(compound,kind='stable')
        self.sorted_keys=compound[order]
        self.point_xy=np.ascontiguousarray(points[order])
        self.template_id=np.ascontiguousarray((flat[order]//14).astype(np.int32))
        self.cell_keys,self.offsets=np.unique(self.sorted_keys,return_index=True)
        self.ends=np.r_[self.offsets[1:],len(self.sorted_keys)]
        self.startup_ms=(perf_counter()-beginning)*1000.
        self.index_stats=dict(indexed_points=int(len(flat)),occupied_cells=int(len(self.cell_keys)),
                              retained_array_bytes=int(sum(x.nbytes for x in
                                 (self.sorted_keys,self.point_xy,self.template_id,self.cell_keys,self.offsets,self.ends,self.domain))))

    def _cell_points(self,point,kind,radius):
        w=self.cell_width
        expanded=radius*(1.+1e-12)
        lo=np.floor((point-expanded)/w).astype(np.int64)
        hi=np.floor((point+expanded)/w).astype(np.int64)
        xs=np.arange(lo[0],hi[0]+1,dtype=np.int64)
        ys=np.arange(lo[1],hi[1]+1,dtype=np.int64)
        grid_x,grid_y=np.meshgrid(xs,ys,indexing='ij')
        raw=_keys(grid_x.ravel(),grid_y.ravel())
        search_keys=np.empty(len(raw),dtype=self.cell_keys.dtype)
        search_keys['kind']=kind
        search_keys['key']=raw
        where=np.searchsorted(self.cell_keys,search_keys)
        available=where<len(self.cell_keys)
        available[available]&=self.cell_keys[where[available]]==search_keys[available]
        where=where[available]
        if not len(where):return np.empty(0,np.int64)
        return np.concatenate([np.arange(self.offsets[j],self.ends[j]) for j in where])

    def _exact_scores(self,ids,points,kind,fx):
        ids=np.asarray(ids,dtype=np.int64)
        out=np.zeros(len(ids),dtype=np.float64)
        for start in range(0,len(ids),8192):
            stop=min(start+8192,len(ids));selected=ids[start:stop]
            coords=self.xy[selected];visible=self.mask[selected];loss=np.zeros(len(selected))
            for p,k in zip(points,kind):
                begin,end=(0,8) if k==0 else (8,14)
                dist=np.linalg.norm(coords[:,begin:end]-p,axis=-1)
                dist=np.where(visible[:,begin:end],dist,np.inf)
                loss+=np.minimum(np.min(dist,axis=1)*fx,20.)
            out[start:stop]=loss
        return out

    def query(self,normalized,kind,fx,quota=4096):
        points=np.asarray(normalized,dtype=np.float64).reshape(-1,2)
        kind=np.asarray(kind,dtype=np.int32).reshape(-1)
        if (not len(points) or len(points)!=len(kind) or not np.isfinite(points).all() or
            np.any((kind<0)|(kind>1)) or not np.isfinite(fx) or fx<=0):
            raise ValueError('Invalid observation query')
        quota=min(int(quota),self.n);radius=20./fx
        improvement=np.zeros(self.n,dtype=np.float64)
        best=np.empty(self.n,dtype=np.float64)
        visited=0;touched_total=0
        for point,k in zip(points,kind):
            indices=self._cell_points(point,int(k),radius)
            visited+=len(indices)
            best.fill(np.inf)
            if len(indices):
                delta=self.point_xy[indices]-point
                dist=np.linalg.norm(delta,axis=1)
                near=dist<=radius*(1.+1e-12)
                np.minimum.at(best,self.template_id[indices[near]],dist[near])
            touched=np.flatnonzero(best<radius)
            touched_total+=len(touched)
            improvement[touched]+=20.-best[touched]*fx
        score=20.*len(points)-improvement
        eligible=np.flatnonzero(self.domain)
        if not len(eligible):return [],dict(visited_entries=visited,touched_templates=touched_total,
                                           default_filled=0,exact_rescored=0)
        quota=min(quota,len(eligible))
        eligible_score=score[eligible]
        if len(eligible)>quota:
            partition=np.argpartition(eligible_score,quota-1)[:quota]
            cutoff=np.max(eligible_score[partition])
        else:cutoff=np.max(eligible_score)
        positives=eligible[(improvement[eligible]>0)&(eligible_score<=cutoff+1e-8)]
        if cutoff+1e-8 >= 20.*len(points):
            defaults=eligible[improvement[eligible]==0][:quota]
            near=np.r_[positives,defaults]
        else:near=positives
        if len(near)<quota:
            raise RuntimeError('Index omitted too many candidates at top-quota boundary')
        exact=self._exact_scores(near,points,kind,fx)
        ordering=np.lexsort((near,exact))[:quota]
        ids=near[ordering]
        result=[(float(exact[i]),int(near[i])) for i in ordering]
        return result,dict(visited_entries=visited,touched_templates=touched_total,
                           default_filled=int(np.count_nonzero(improvement[ids]==0)),
                           exact_rescored=int(len(near)))

    def manifest(self):
        return dict(library=str(self.library),library_count=self.n,
                    cell_width=self.cell_width,distance_range=list(self.distance_range),
                    startup_ms=self.startup_ms,**self.index_stats)


def select_B_indexed(observation,index:ReverseLookupIndex):
    """Original B selection with only its initial scan replaced by the index."""
    from tools.pose_speedup_v05.baseline import prepare_legacy_config
    prepare_legacy_config()
    from tools.pose_speedup_v041.common import CONFIG,read
    from tools.pose_speedup_v041.geometry import anchors,normalize_rays,to_camera
    from tools.pose_speedup_v041.refine import candidate,in_distance_domain,input_points,assign
    from tools.pose_speedup_v01.surface_guard import SurfaceGuard
    data,state=input_points(observation)
    if state in ('NO_ROI','UNSUPPORTED_ROI_COUNT','INVALID_ROI','NO_OBSERVATIONS'):
        return [],dict(gt_assisted=False,reason=state,pool=0,scan_items=0)
    cfg=read(CONFIG)
    anchor=anchors(observation['observed_rois'][0]['roi'])[0]
    normalized=normalize_rays(data['xy'],anchor,data['K'])
    lookup_start=perf_counter()
    pool,lookup_stats=index.query(normalized,data['kind'],data['K'][0,0],cfg['retrieval']['reference_pool'])
    lookup_stats['query_ms']=(perf_counter()-lookup_start)*1000.
    guard=SurfaceGuard();scored=[]
    for cheap,template_id in pool:
        q=to_camera(index.core[template_id],anchor,data['K'])
        if not in_distance_domain(q,cfg) or not guard.valid(candidate(q),'B_reference'):continue
        score,_,support=assign(q,data)
        if support:scored.append((score,template_id,q))
    scored.sort(key=lambda row:row[:2]);kept=[]
    for row in scored:
        q=row[2]
        if any(np.linalg.norm(q[6:]-r[2][6:])<np.radians(7.5) and np.linalg.norm(q[:3]-r[2][:3])<np.radians(10)
               and np.linalg.norm(q[3:6]-r[2][3:6])/max(np.linalg.norm(q[3:6]),1)<.03 for r in kept):continue
        kept.append(row)
        if len(kept)==16:break
    return [r[2] for r in kept],dict(gt_assisted=False,pool=len(pool),scan_items=index.n,valid_scored=len(scored),
        template_ids=[int(r[1]) for r in kept],anchor_count=1,limited_reference_not_global_optimum=True,
        lookup_stats=lookup_stats)
