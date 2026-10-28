"""One-frame fused pool preparation. All original matching and heap APIs remain."""
from pathlib import Path
import ctypes
import numpy as np
D=Path(__file__).resolve().parent
lib=ctypes.CDLL(str(D/'fused_prepare_kernel.so'))
P=ctypes.c_void_p;I=ctypes.c_int64;N=ctypes.c_int
lib.fused_error.restype=ctypes.c_char_p
lib.fused_prepare.argtypes=[N,P,P,P,P,I,P,I,P,P,P,I,P,P,N,P,I,N]+[P]*14
lib.fused_prepare.restype=N

def ptr(a):return ctypes.c_void_p(a.ctypes.data)
def prepare_columns(index,streams,frame,base):
 records=index.records;assets=base.packed_assets
 assert records.dtype.itemsize==24 and records.dtype.fields['member'][1]==16 and records.dtype.fields['anchors'][1]==20
 assert records.flags.c_contiguous
 lengths=np.asarray([len(s) for _,s in streams],dtype=np.int64)
 offsets=np.empty(len(streams)+1,dtype=np.int64);offsets[0]=0;np.cumsum(lengths,out=offsets[1:])
 stream_tri=np.asarray([t for t,_ in streams],dtype=np.int64)
 entries=np.concatenate([np.asarray(s,dtype=np.int64) for _,s in streams]) if streams else np.empty(0,dtype=np.int64)
 obs=np.ascontiguousarray(frame.obs,dtype=np.float64);kinds=np.ascontiguousarray(frame.types,dtype=np.int64);triangles=np.ascontiguousarray(frame.descriptor_values[2],dtype=np.int64)
 cap=min(4096,int(offsets[-1]));n=len(obs)
 out={k:np.empty(cap,dtype=dt) for k,dt in [('triangle',np.int64),('entry',np.int64),('member',np.uint32),('family',np.int32),('scale',np.float64),('raw_lower_bound',np.float64),('dummy_raw_lower_bound',np.float64),('bounded',bool),('cardinality',bool),('dummy_cardinality',bool)]}
 out['translation']=np.empty((cap,2),dtype=np.float64);out['typed_counts']=np.empty((cap,2),dtype=np.int64);full=np.empty(cap,dtype=bool);dummy=np.empty(cap,dtype=bool)
 args=[len(streams),ptr(offsets),ptr(stream_tri),ptr(entries),ptr(records),len(records),ptr(assets.global_to_local),len(assets.global_to_local),ptr(assets.points),ptr(assets.typed_counts),ptr(assets.family_ids),len(assets.points),ptr(obs),ptr(kinds),n,ptr(triangles),len(triangles),cap]
 keys=['triangle','entry','member','family','scale','translation','raw_lower_bound','dummy_raw_lower_bound','typed_counts','bounded','cardinality','dummy_cardinality']
 count=lib.fused_prepare(*args,*(ptr(out[k]) for k in keys),ptr(full),ptr(dummy))
 if count<0:raise ValueError(lib.fused_error().decode())
 assert count==cap
 return out,full,dummy,int(offsets[-1])
