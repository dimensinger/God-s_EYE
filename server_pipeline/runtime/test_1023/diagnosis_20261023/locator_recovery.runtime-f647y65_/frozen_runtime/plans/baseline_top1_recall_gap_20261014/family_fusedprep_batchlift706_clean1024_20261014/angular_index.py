"""Research angular directory: original 4D features and explicit exact/truncated status."""
import os
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[_name]='1'
import json,heapq,time
from pathlib import Path
import numpy as np
LEAVES=64**3;CELLS=8*LEAVES;EPS=64*np.finfo(np.float64).eps
RECORD=np.dtype([('features','<f4',(4,)),('member','<u4'),('anchors','u1',(3,)),('type','u1')])
assert RECORD.itemsize==24
def bins_and_keys(f,c):
    f=np.asarray(f,dtype=np.float64);c=np.asarray(c,dtype=np.int64)
    if not np.isfinite(f).all() or np.any(f[:,0]<0) or np.any(np.abs(f[:,2:])>1) or np.any((c<0)|(c>7)):
        raise ValueError('Out-of-domain stored feature')
    theta=np.arctan2(f[:,1],f[:,0]);assert np.all(np.abs(theta)<=np.pi/2)
    b=np.empty((len(f),3),dtype=np.int64)
    b[:,0]=np.clip(np.floor((theta+np.pi/2)*(64/np.pi)),0,63).astype(np.int64)
    b[:,1:]=np.clip(np.floor((f[:,2:]+1)*32),0,63).astype(np.int64)
    mort=np.zeros(len(f),dtype=np.int64)
    for bit in range(6):
        for axis in range(3):mort |= ((b[:,axis]>>bit)&1)<<(3*bit+2-axis)
    return b,c*LEAVES+mort

class Geometry:
    def bounds(self,b,extent):
            # b can be an Nx3 array or a single 3-vector; all ranges are closed supersets.
            b=np.asarray(b,dtype=np.float64);t0=-np.pi/2+b[...,0]*(np.pi/64)-EPS;t1=-np.pi/2+(b[...,0]+extent)*(np.pi/64)+EPS
            cl=np.minimum(np.cos(t0),np.cos(t1));ch=np.maximum(np.cos(t0),np.cos(t1));ch=np.where((t0<=0)&(t1>=0),1.0,ch)
            sl=np.minimum(np.sin(t0),np.sin(t1));sh=np.maximum(np.sin(t0),np.sin(t1));sl=np.where(t0<=-np.pi/2,-1.0,sl);sh=np.where(t1>=np.pi/2,1.0,sh)
            xl=np.minimum(cl*self.rmin,cl*self.rmax);xh=np.maximum(ch*self.rmin,ch*self.rmax)
            yl=np.minimum(sl*self.rmin,sl*self.rmax);yh=np.maximum(sh*self.rmin,sh*self.rmax)
            low=np.stack([xl,yl,-1+b[...,1]/32,-1+b[...,2]/32],axis=-1)
            high=np.stack([xh,yh,-1+(b[...,1]+extent)/32,-1+(b[...,2]+extent)/32],axis=-1)
            return np.nextafter(low-EPS,-np.inf),np.nextafter(high+EPS,np.inf)
    def lower(self,q,b,extent):
            low,high=self.bounds(b,extent);delta=np.maximum(np.maximum(low-q,q-high),0)
            v=np.sum(delta*delta,axis=-1)
            # Downward safety cushion for double arithmetic; exact containment is also tested.
            return np.maximum(0,np.nextafter(v-EPS*np.maximum(1,v),-np.inf))


def stable_keys(records):
    a=np.sort(records['anchors'].astype(np.uint64),axis=1)
    triple=a[:,0]*100+a[:,1]*10+a[:,2]
    return (records['member'].astype(np.uint64)<<13)|(triple<<3)|records['type'].astype(np.uint64)

class AngularGrid(Geometry):
    def __init__(self,path):
        self.path=Path(path);self.metadata=json.loads((self.path/'metadata.json').read_text())
        if not self.metadata.get('complete'):raise ValueError('Index has not completed validation')
        self.records=np.load(self.path/'records.npy',mmap_mode='r');self.offset=np.load(self.path/'offsets.npy',mmap_mode='r')
        self.rmin,self.rmax=self.metadata['radius_range_outward']
        if self.records.dtype!=RECORD or len(self.records)!=self.metadata['entries']:raise ValueError('Record identity mismatch')
        if len(self.offset)!=CELLS+1 or int(self.offset[-1])!=len(self.records):raise ValueError('Offset identity mismatch')
    @classmethod
    def from_arrays(cls,records,offset,rmin,rmax):
        obj=cls.__new__(cls);obj.records=records;obj.offset=offset;obj.rmin=rmin;obj.rmax=rmax;return obj
    def query_one(self,q,code,k=8,node_budget=200000,cell_budget=50000,entry_budget=200000):
        start=time.perf_counter();q=np.asarray(q,dtype=np.float64)
        if q.shape!=(4,) or not np.isfinite(q).all() or not 0<=int(code)<8:raise ValueError('Invalid query')
        code=int(code)
        if k<1 or any(x<0 for x in (node_budget,cell_budget,entry_budget)):raise ValueError('Invalid k or budget')
        root=code*LEAVES;heap=[]
        if self.offset[root+LEAVES]>self.offset[root]:heap=[(float(self.lower(q,[0,0,0],64)),0,0,0,0,0)]
        ids=np.empty(0,dtype=np.int64);dd=np.empty(0);tie=np.empty(0,dtype=np.uint64);nodes=cells=entries=0;reason=None
        while heap:
            if len(dd)>=k and heap[0][0]>dd[-1]:break
            if nodes>=node_budget:reason='node_budget';break
            lb,depth,prefix,b0,b1,b2=heapq.heappop(heap);nodes+=1
            rem=18-3*depth;lo=root+(prefix<<rem);hi=lo+(1<<rem);beg=int(self.offset[lo]);end=int(self.offset[hi])
            if depth==6:
                if cells>=cell_budget:reason='cell_budget';heapq.heappush(heap,(lb,depth,prefix,b0,b1,b2));break
                cells+=1;take=min(entry_budget-entries,end-beg)
                # A leaf can be dense. Process candidates in bounded chunks.
                for a in range(beg,beg+take,65536):
                    z=min(a+65536,beg+take);rr=self.records[a:z];d=np.sum((rr['features'].astype(np.float64)-q)**2,axis=1);ts=stable_keys(rr)
                    ids,dd,tie=self._merge(ids,dd,tie,np.arange(a,z,dtype=np.int64),d,ts,k)
                entries+=take
                if take<end-beg:reason='entry_budget';heapq.heappush(heap,(lb,depth,prefix,b0,b1,b2));break
            else:
                extent=64>>(depth+1);kids=np.arange(8,dtype=np.int64);bs=np.array([b0,b1,b2])+np.stack(((kids>>2)&1,(kids>>1)&1,kids&1),axis=1)*extent;lbs=self.lower(q,bs,extent)
                for child in range(8):
                    pre=prefix*8+child;rr=18-3*(depth+1);a=root+(pre<<rr);z=a+(1<<rr)
                    if self.offset[z]>self.offset[a] and not (len(dd)>=k and lbs[child]>dd[-1]):heapq.heappush(heap,(float(lbs[child]),depth+1,int(pre),*map(int,bs[child])))
        return dict(ids=ids.tolist(),distances=np.sqrt(dd).tolist(),distance2=dd.tolist(),stable_keys=tie.tolist(),status='truncated' if reason else 'exact',reason=reason,nodes=nodes,cells=cells,entries=entries,seconds=time.perf_counter()-start,frontier_lb2=float(heap[0][0]) if heap else None)
    @staticmethod
    def _merge(ids,dd,tie,ni,nd,nt,k):
        if len(nd)>k:
            threshold=np.partition(nd,k-1)[k-1];ix=np.flatnonzero(nd<=threshold);ni=ni[ix];nd=nd[ix];nt=nt[ix]
        ii=np.concatenate((ids,ni));d=np.concatenate((dd,nd));t=np.concatenate((tie,nt));ix=np.lexsort((ii,t,d))[:k]
        return ii[ix],d[ix],t[ix]
    def query_batch(self,queries,codes,k=8,**budgets):
        if len(queries)!=len(codes):raise ValueError('Query/code length mismatch')
        return [self.query_one(q,c,k=k,**budgets) for q,c in zip(queries,codes)]
    def brute_one(self,q,code,k=8,chunk=65536):
        q=np.asarray(q,dtype=np.float64);lo=int(self.offset[int(code)*LEAVES]);hi=int(self.offset[(int(code)+1)*LEAVES]);ids=np.empty(0,dtype=np.int64);dd=np.empty(0);tie=np.empty(0,dtype=np.uint64)
        for a in range(lo,hi,chunk):
            z=min(a+chunk,hi);rr=self.records[a:z];d=np.sum((rr['features'].astype(np.float64)-q)**2,axis=1)
            ids,dd,tie=self._merge(ids,dd,tie,np.arange(a,z,dtype=np.int64),d,stable_keys(rr),k)
        return dict(ids=ids.tolist(),distance2=dd.tolist(),stable_keys=tie.tolist())
