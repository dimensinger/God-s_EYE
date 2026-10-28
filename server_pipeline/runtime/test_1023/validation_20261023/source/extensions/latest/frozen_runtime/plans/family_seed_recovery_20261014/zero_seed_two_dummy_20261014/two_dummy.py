"""Exactly two shared zero-cost omissions; explicit set-valued metadata."""
import numpy as np
from scipy.optimize import linear_sum_assignment

def match(obs,kinds,xy,types,scale,translation):
    obs=np.asarray(obs,float);kinds=np.asarray(kinds,int);xy=np.asarray(xy,float);types=np.asarray(types,int)
    n,m=len(obs),len(xy)
    out=dict(eligible=False,score=float('inf'),excluded_observation_indices=[],retained_observation_indices=[],slots=[-1]*n,hungarian_calls=0,required_deletions=2)
    assert obs.shape==(n,2) and xy.shape==(m,2)
    assert np.isin(kinds,[0,1]).all() and np.isin(types,[0,1]).all()
    if n<6 or np.maximum(np.bincount(kinds,minlength=2)-np.bincount(types,minlength=2),0).sum()>2:return out
    real=((obs[:,None]-(scale*xy+translation)[None])**2).sum(2)
    c=np.full((n,m+2),np.inf);same=kinds[:,None]==types[None,:];c[:,:m][same]=real[same];c[:,m:]=0
    a,b=linear_sum_assignment(c);assert len(a)==n and np.isfinite(c[a,b]).all()
    for dummy in [v for v in range(m,m+2) if v not in b]:
        chosen=np.flatnonzero(b<m);assert len(chosen) and np.all(c[a[chosen],b[chosen]]==0)
        b[chosen[0]]=dummy
    good=b<m;slots=np.full(n,-1,int);slots[a[good]]=b[good];keep=np.flatnonzero(slots>=0);drop=np.flatnonzero(slots<0)
    assert len(drop)==2 and len(keep)==n-2>=4 and len(set(slots[keep]))==len(keep)
    assert np.array_equal(kinds[keep],types[slots[keep]])
    out.update(eligible=True,score=float(c[a,b].sum()/(n-2)),excluded_observation_indices=drop.tolist(),retained_observation_indices=keep.tolist(),slots=slots.tolist(),hungarian_calls=1,score_denominator=n-2)
    return out

def lower_bound(nearest):
    d=np.sort(np.asarray(nearest,float));assert len(d)>=6
    raw=float(d[:-2].mean());return raw,float(np.nextafter(raw-1e-10*max(1.,abs(raw)),-np.inf)) if np.isfinite(raw) else float('inf')
