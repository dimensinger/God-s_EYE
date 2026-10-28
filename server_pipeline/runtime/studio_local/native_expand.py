"""Exact native expansion; retain Python replay and observation processing."""
import ctypes, os
from pathlib import Path
import numpy as np

def install():
 import exact_search
 lib=ctypes.CDLL(str(Path(__file__).with_name('native_expand_kernel.so')))
 fn=lib.expand;ptr=ctypes.c_void_p;i=ctypes.c_int64
 fn.argtypes=[ptr]*10+[i]*3+[ctypes.c_int]*2+[ctypes.c_double]+[ptr]*8
 fn.restype=ctypes.c_int
 original_install=exact_search.install;cache={}
 def install_native(ns):
  original_install(ns)
  def expand(beam,table,rows,target,config):
   parents=len(beam);k=config.beam_width;threads=min(parents,len(os.sched_getaffinity(0)),max(1,int(os.environ.get('GODSEYE_SEARCH_THREADS','8'))))
   colors=np.ascontiguousarray([c.colors for c in beam],dtype=np.uint8);scores=np.array([c.score for c in beam],np.float64);lengths=np.array([len(c.path) for c in beam],np.int64)
   if id(table) not in cache:cache[id(table)]=(table,np.ascontiguousarray(table.quarter_turns,dtype=np.int64))
   counts=np.array([np.count_nonzero(a!=7) for a in ns._current_targets],np.int64);vis=np.zeros((len(counts),54),np.int64);targets=np.zeros((len(counts),54),np.uint8)
   for a,t in enumerate(ns._current_targets):v=np.flatnonzero(t!=7);vis[a,:len(v)]=v;targets[a,:len(v)]=t[v]
   inputs=[colors,scores,lengths,table.states,np.ascontiguousarray(rows,dtype=np.int64),cache[id(table)][1],vis,targets,counts,np.ascontiguousarray(ns.observation_loss(np.arange(55),config),dtype=np.float64)]
   size=k*threads;out=[np.empty((size,54),np.uint8),np.empty(size,np.float64),np.empty(size,np.float64)]+[np.empty(size,np.int64) for _ in range(4)]+[np.zeros(threads,np.int64)]
   assert all(x.flags.c_contiguous for x in inputs)
   if fn(*[x.ctypes.data for x in inputs],parents,len(rows),len(counts),k,threads,config.action_cost,*[x.ctypes.data for x in out]):raise MemoryError('Native search allocation failed')
   states,scores,losses,turns,prev,ids,mm,counts=out
   valid=np.concatenate([np.arange(t*k,t*k+counts[t]) for t in range(threads)])
   order=valid[np.lexsort((ids[valid],prev[valid],turns[valid],scores[valid]))]
   keys=np.ascontiguousarray(states[order]).view(np.dtype((np.void,54))).reshape(-1)
   first=np.unique(keys,return_index=True)[1];chosen=order[np.sort(first)[:k]]
   return [((float(scores[j]),int(turns[j]),int(prev[j]),int(ids[j])),states[j].copy(),int(prev[j]),int(ids[j]),int(mm[j]),float(losses[j])) for j in chosen],parents*len(rows)
  ns._expand=expand
 exact_search.install=install_native
