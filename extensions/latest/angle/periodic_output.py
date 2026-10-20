"""Isolated final-output adapter prototype; not installed in production.
Call after all raw-angle matching/strict/status restoration. Never feed its
canonical q back to the frozen neural input encoder in this proposal.
"""
import numpy as np

def canonicalize(q, base14):
    q=np.asarray(q,dtype=float)
    if q.shape!=(8,) or not np.isfinite(q).all():raise ValueError('finite q[8] required')
    out=q.copy();period=np.pi/2
    turns=np.floor(q[6:]/period).astype(np.int64)
    out[6:]=np.remainder(q[6:],period)
    p=np.arange(14,dtype=int)
    for lo,hi,sign,k in [(0,4,-1,int(turns[0])),(4,8,1,int(turns[1]))]:
        # Integer quarter-turn matrices avoid trigonometric roundoff in IDs.
        matrices=[np.eye(2,dtype=int),np.array([[0,-1],[1,0]]),-np.eye(2,dtype=int),np.array([[0,1],[-1,0]])]
        xy=np.asarray(base14)[lo:hi,:2];rot=xy@matrices[(sign*k)%4].T
        d=np.sum((rot[:,None]-xy[None])**2,axis=2);ids=d.argmin(1)
        if len(set(ids))!=4 or np.max(d[np.arange(4),ids])>1e-20:raise ValueError('Unexpected corner order or geometry')
        p[lo:hi]=lo+ids
    return out,turns,p

def remap_final_status(status, raw_to_canonical):
    """Pure output-only view. Cached typed-cost groups cannot be reused from it."""
    p=np.asarray(raw_to_canonical,dtype=int);inv=np.argsort(p)
    if not np.array_equal(np.sort(p),np.arange(14)):raise ValueError('invalid point permutation')
    result={k:v for k,v in status.items() if not k.startswith('_')}
    for key in ('uv','visible','J'):
        if key in result:result[key]=np.asarray(result[key])[inv].copy()
    for key in ('slots','strict_slots','matched_model_indices'):
        if key in result and result[key] is not None:
            value=np.asarray(result[key],dtype=int)
            if np.any((value<0)|(value>=14)):raise ValueError('invalid model point index')
            result[key]=p[value]
    # retained/excluded observation IDs are deliberately untouched.
    return result
