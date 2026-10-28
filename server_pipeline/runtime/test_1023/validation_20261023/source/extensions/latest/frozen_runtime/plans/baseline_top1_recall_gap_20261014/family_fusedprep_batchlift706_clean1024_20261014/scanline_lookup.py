"""Same public native-hull query over the fixed disk shared-rectangle index."""
import ctypes,json,time,types
from pathlib import Path
import numpy as np

def install(lookup, directory, library_path):
    from fast_dilated_lookup import normalize_observations
    directory=Path(directory);manifest=json.loads((directory/'MANIFEST.json').read_text())
    if manifest.get('status')!='VERIFIED_DISK_COPY' or manifest.get('complete') is not True:
        raise ValueError('Shared hull asset not verified')
    g=lookup.g
    assert all(g[k]==v for k,v in dict(h=2.,gx=22,gy=22,nx=116,ny=116,radius=5.).items())
    F=len(lookup.family_slot_offsets)-1
    assert F==317404 and len(lookup.slot_types)==3136935
    rect=np.load(directory/'slot_rect.npy',mmap_mode='r',allow_pickle=False)
    offsets=np.load(directory/'tree_offsets.npy',mmap_mode='r',allow_pickle=False)
    slots=np.load(directory/'tree_slots.npy',mmap_mode='r',allow_pickle=False)
    assert rect.shape==(3136935,4) and rect.dtype==np.dtype('uint8')
    assert offsets.shape==(131073,) and offsets.dtype==np.dtype('int64')
    assert slots.shape==(50512606,) and slots.dtype==np.dtype('uint32')
    lib=ctypes.CDLL(str(library_path));fun=lib.query_scanline
    p=ctypes.c_void_p;i=ctypes.c_int
    fun.argtypes=[p,p,i,i]+[p]*9+[i,ctypes.c_double]+[i]*4+[p]*2
    fun.restype=ctypes.c_int64
    lookup.shared_rect=rect;lookup.shared_offsets=offsets;lookup.shared_slots=slots
    lookup.lib=lib;lookup.fun=fun
    # Original initializer only maps this file's header; the new query never uses it.
    # Release the obsolete mapping, but never remove or alter its file.
    del lookup.hull_cell_slots
    def query(self,xy,point_types,robust=False):
        start=time.perf_counter();xy,point_types=normalize_observations(xy,point_types)
        xy=np.ascontiguousarray(xy,np.float64);point_types=np.ascontiguousarray(point_types,np.uint8)
        st=np.empty(8,np.float64);g=self.g
        arrays=[self.hull_xy,self.hull_offsets,self.family_slot_offsets,self.slot_types,self.slot_family,
                self.hull_cell_offsets,self.shared_rect,self.shared_offsets,self.shared_slots]
        n=self.fun(xy.ctypes.data,point_types.ctypes.data,len(xy),int(robust),
            *[a.ctypes.data for a in arrays],F,g['h'],g['gx'],g['gy'],g['nx'],g['ny'],self.output.ctypes.data,st.ctypes.data)
        if n<0:raise RuntimeError('Native matcher slotcapacity exceeded')
        result=dict(family_ids=self.output[:n].tolist(),proposed=int(st[4]),skipped=len(xy)<4,
            robust=bool(robust),observations=len(xy),required=max(4,len(xy)-3) if robust else len(xy),
            timings_ms=dict(index=float(st[0]),containment=float(st[1]),injectivity=float(st[2]),native_total=float(st[3])),
            containment_tests=int(st[5]),coarse_slot_postings_visited=int(st[6]),matching_families=int(st[7]))
        if len(xy)>10:result['warning']='More than10 observations; no hard rejection'
        result['timings_ms']['total']=(time.perf_counter()-start)*1000
        return result
    lookup.query=types.MethodType(query,lookup)
    return dict(format='fixed_2d_shared_rectangles_v1',directory=str(directory),slots=50512606,
                metadata_header_verified=True,original_slot_mapping_released=True,query_cache_created=False)
