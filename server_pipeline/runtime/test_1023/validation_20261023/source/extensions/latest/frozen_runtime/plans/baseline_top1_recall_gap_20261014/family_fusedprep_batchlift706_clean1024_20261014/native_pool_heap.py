"""Frame-local native integer admission and exact-key lazy heap. No numerical solver."""
from pathlib import Path
import ctypes
import numpy as np
D=Path(__file__).resolve().parent
lib=ctypes.CDLL(str(D/'pool_heap.so'))
I=ctypes.POINTER(ctypes.c_int64);F=ctypes.POINTER(ctypes.c_double);H=ctypes.c_void_p
lib.ph_error.restype=ctypes.c_char_p
lib.ph_create.argtypes=[ctypes.c_int,F,I,I,I,I];lib.ph_create.restype=H
lib.ph_destroy.argtypes=[H]
lib.ph_begin.argtypes=[H,ctypes.c_int,ctypes.c_int];lib.ph_begin.restype=ctypes.c_int
lib.ph_next.argtypes=[H];lib.ph_next.restype=ctypes.c_int
lib.ph_submit.argtypes=[H,ctypes.c_int,ctypes.c_double];lib.ph_submit.restype=ctypes.c_int
lib.ph_status.argtypes=[H,I];lib.ph_confirmed.argtypes=[H,I]
lib.ph_admit.argtypes=[ctypes.c_int,I,I,I,ctypes.c_int,I,I];lib.ph_admit.restype=ctypes.c_int

def ip(a):return a.ctypes.data_as(I)
def fp(a):return a.ctypes.data_as(F)
def check(code):
 if code<0:raise RuntimeError(lib.ph_error().decode())
 return code

def admit_streams(streams,cap=4096):
 lengths=np.asarray([len(s) for _,s in streams],dtype=np.int64)
 offsets=np.empty(len(streams)+1,dtype=np.int64);offsets[0]=0;np.cumsum(lengths,out=offsets[1:])
 triangles=np.asarray([t for t,_ in streams],dtype=np.int64)
 entries=np.concatenate([np.asarray(s,dtype=np.int64) for _,s in streams]) if streams else np.empty(0,dtype=np.int64)
 out_tri=np.empty(cap,dtype=np.int64);out_entry=np.empty(cap,dtype=np.int64)
 n=check(lib.ph_admit(len(streams),ip(offsets),ip(triangles),ip(entries),cap,ip(out_tri),ip(out_entry)))
 return out_tri[:n],out_entry[:n],int(offsets[-1])

class NativeSearch:
 def __init__(self,hypotheses,exact,phase):
  self.hypotheses=hypotheses;self.exact=exact;self.phase=phase
  c=hypotheses.columns;rows=hypotheses.rows
  keys=[np.ascontiguousarray(c[k][rows],dtype=np.int64) for k in ('family','member','triangle','entry')]
  lb=np.ascontiguousarray(hypotheses.lower,dtype=np.float64)
  self.handle=lib.ph_create(len(rows),fp(lb),*(ip(a) for a in keys))
  if not self.handle:raise RuntimeError(lib.ph_error().decode())
  self.evaluated=[];self.by_index={};self.confirmed=[];self.last_status={}
  self.status_buffer=np.empty(6,dtype=np.int64);self.confirmed_buffer=np.empty(len(rows),dtype=np.int64)
 def close(self):
  if self.handle:lib.ph_destroy(self.handle);self.handle=None
 def __del__(self):
  self.close()
 def advance(self,exact_limit,target):
  check(lib.ph_begin(self.handle,exact_limit,target))
  while True:
   i=lib.ph_next(self.handle)
   if i==-1:break
   check(i)
   assert i not in self.by_index,'An exact hypothesis must not be recomputed'
   h=self.hypotheses[i];answer=self.exact(h);score=float(answer['score'])
   assert np.isfinite(score) and float(h['lower_bound'])<=score
   result=dict(h);result.update(answer);result.update(phase=self.phase,hypothesis_index=i,exact_score=score,hypothesis_id=[int(h['triangle']),int(h['entry'])])
   self.evaluated.append(result);self.by_index[i]=result
   check(lib.ph_submit(self.handle,i,score))
  check(lib.ph_status(self.handle,ip(self.status_buffer)))
  check(lib.ph_confirmed(self.handle,ip(self.confirmed_buffer)))
  reason,certified,total,new_count,nconfirmed,remaining=map(int,self.status_buffer)
  self.confirmed=[self.by_index[int(i)] for i in self.confirmed_buffer[:nconfirmed]]
  self.last_status=dict(phase=self.phase,reason={1:'exact_budget',2:'fixed_pool_family_prefix',3:'fixed_pool_exhausted'}[reason],fixed_score_prefix_certified=bool(certified),exact_hypotheses_total=total,newly_scored=new_count,confirmed_unique_members=nconfirmed,remaining_heap=remaining)
  return self.last_status
