"""Exact integer mismatch counts on CUDA; CPU retains original ranking/tie order."""
import numpy as np
import torch
import triton
import triton.language as tl

@triton.jit
def _counts(STATES,COLORS,TARGETS,TURNS,MAXT,OUT,N:tl.constexpr,A:tl.constexpr,B:tl.constexpr):
 rows=tl.program_id(0)*B+tl.arange(0,B)
 cols=tl.arange(0,64)
 active=(rows<N)&(tl.load(TURNS+rows,rows<N,99)<=MAXT)
 best=tl.full((B,),55,tl.int32)
 if tl.sum(active.to(tl.int32))>0:
  index=tl.load(STATES+rows[:,None]*54+cols[None,:],active[:,None]&(cols[None,:]<54),0).to(tl.int32)
  color=tl.load(COLORS+index)
  for a in range(A):
   target=tl.load(TARGETS+a*54+cols,cols<54,7)
   mm=tl.sum(((color!=target[None,:])&(target[None,:]!=7)&(cols[None,:]<54)).to(tl.int32),axis=1)
   best=tl.minimum(best,mm)
 tl.store(OUT+rows,tl.where(active,best,-1),rows<N)

def install():
 import exact_search
 if getattr(exact_search,'_gpu_installed',False):return
 exact_search._gpu_installed=True
 original=exact_search.bounded_mismatches
 tables={};last=[None,None,-1];scope=[None];turn_max={}
 def bounded(colors,states,rows,turns,vis,targets,counts,costs,score,action_cost,cap):
  # Small expansions run faster without a GPU round trip.
  if len(states)<32768:return original(colors,states,rows,turns,vis,targets,counts,costs,score,action_cost,cap)
  alternatives=np.full((len(counts),54),7,np.uint8)
  for i,n in enumerate(counts):alternatives[i,vis[i,:n]]=targets[i,:n]
  n=scope[0] if scope[0] is not None else len(states)
  key=(id(states),n,colors.tobytes(),alternatives.tobytes())
  if id(turns) not in turn_max:turn_max[id(turns)]=(turns,float(np.max(turns)),torch.as_tensor(np.asarray(turns,dtype=np.int32),device='cuda'))
  tolerance=8*np.finfo(float).eps*(abs(cap)+abs(score)+abs(action_cost)*turn_max[id(turns)][1]+1) if np.isfinite(cap) else 0.
  maxturn=int(np.ceil((cap+tolerance-score)/action_cost)) if np.isfinite(cap) and action_cost>0 else int(turn_max[id(turns)][1])
  if last[0]!=key or maxturn>last[2]:
   if id(states) not in tables:tables[id(states)]=(states,torch.as_tensor(np.array(states,copy=True),device='cuda'))
   output=torch.empty(n,device='cuda',dtype=torch.int32)
   _counts[(triton.cdiv(n,32),)](tables[id(states)][1],torch.as_tensor(colors,device='cuda'),torch.as_tensor(alternatives,device='cuda'),turn_max[id(turns)][2],maxturn,output,n,len(counts),32)
   last[:]=[key,output.cpu().numpy(),maxturn]
  result=last[1][rows].astype(np.int64)
  if np.isfinite(cap):
   result[score+costs[result]+action_cost*turns[rows]>cap+tolerance]=-1
  return result
 exact_search.bounded_mismatches=bounded
 original_install=exact_search.install
 def install_with_scope(ns):
  original_install(ns);base=ns._expand
  def expand(beam,table,rows,target,config):
   previous=scope[0];scope[0]=int(np.max(rows))+1 if len(rows) else 0
   try:return base(beam,table,rows,target,config)
   finally:scope[0]=previous
  ns._expand=expand
 exact_search.install=install_with_scope
