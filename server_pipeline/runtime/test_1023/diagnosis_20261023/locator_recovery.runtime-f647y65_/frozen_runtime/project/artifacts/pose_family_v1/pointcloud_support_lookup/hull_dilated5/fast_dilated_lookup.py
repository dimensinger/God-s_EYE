#!/usr/bin/env python3
"""Separate disk5 dilation of closed convex hulls. No query shifts or extra radius."""
import ctypes,json,time,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from lookup import normalize_observations
class FastDilatedHullLookup:
 def __init__(self,directory=Path(__file__).parent,*,verification_only=False):
  self.directory=Path(directory);self.manifest=json.loads((self.directory/'manifest.json').read_text())
  if not verification_only and self.manifest.get('query_status')!='ACTIVE_CONVEX_HULL_DILATED5':raise RuntimeError('Dilated convex-hull lookup is pending verification')
  self.g=json.loads((self.directory/'grid.json').read_text());assert self.g['radius']==5
  for n in ['hull_xy','hull_offsets','family_slot_offsets','slot_types','slot_family']:setattr(self,n,np.load(self.directory.parent/(n+'.npy'),mmap_mode='r',allow_pickle=False))
  self.hull_cell_offsets=np.load(self.directory/'cell_offsets.npy',mmap_mode='r');self.hull_cell_slots=np.load(self.directory/'cell_slots.npy',mmap_mode='r')
  assert np.max(np.diff(self.family_slot_offsets))<=63
  self.lib=ctypes.CDLL(str((self.directory/'query.so').resolve()));self.fun=self.lib.query_dilated_hulls;self.fun.restype=ctypes.c_int64
  self.fun.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*7+[ctypes.c_double]+[ctypes.c_int]*4+[ctypes.c_void_p]*2
  self.output=np.empty(len(self.family_slot_offsets)-1,np.int32)
 def query(self,xy,types,robust=False):
  start=time.perf_counter();xy,types=normalize_observations(xy,types);xy=np.ascontiguousarray(xy,np.float64);types=np.ascontiguousarray(types,np.uint8);st=np.empty(8,np.float64);g=self.g
  arrays=[self.hull_xy,self.hull_offsets,self.family_slot_offsets,self.slot_types,self.slot_family,self.hull_cell_offsets,self.hull_cell_slots]
  n=self.fun(xy.ctypes.data,types.ctypes.data,len(xy),int(robust),*[a.ctypes.data for a in arrays],g['h'],g['gx'],g['gy'],g['nx'],g['ny'],self.output.ctypes.data,st.ctypes.data)
  if n<0:raise RuntimeError('Native matcher slotcapacity exceeded')
  result=dict(family_ids=self.output[:n].tolist(),proposed=int(st[4]),skipped=len(xy)<4,robust=bool(robust),observations=len(xy),required=max(4,len(xy)-3) if robust else len(xy),timings_ms=dict(index=float(st[0]),containment=float(st[1]),injectivity=float(st[2]),native_total=float(st[3])),containment_tests=int(st[5]),coarse_slot_postings_visited=int(st[6]),matching_families=int(st[7]))
  if len(xy)>10:result['warning']='More than10 observations; no hard rejection'
  result['timings_ms']['total']=(time.perf_counter()-start)*1000
  return result
