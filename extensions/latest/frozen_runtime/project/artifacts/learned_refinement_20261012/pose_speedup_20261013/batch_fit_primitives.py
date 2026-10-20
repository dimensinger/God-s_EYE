"""Independent coherent transforms batched without changing scalar semantics.

Hungarian costs retain Python-float scales and each member's original dtype.
Only equal-length/equal-dtype selected-point transforms share array dispatch.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fit_primitives import FitFrame


def batch_transforms(x, centered_y, ym):
    """Same transform as independent scalar fits, preserving dtype/reductions.

    x: [candidate, retained observation, coordinate], original member dtype.
    centered_y and ym retain the original observation dtype. Inputs are packed
    as contiguous candidate rows; no reductions span the candidate dimension.
    """
    xm=x.mean(axis=1)
    xx=x-xm[:,None]
    product=xx*centered_y
    squared=xx*xx
    # Original np.sum over an [n,2] array reduces its C-order flat contents.
    numerator=np.ascontiguousarray(product).reshape(len(x),-1).sum(axis=1)
    denominator=np.ascontiguousarray(squared).reshape(len(x),-1).sum(axis=1)
    # Preserve the original max(np scalar, Python 1e-12) selection exactly.
    # A maximum on a float32 array would first round the floor to float32.
    denominator=np.asarray([max(value,1e-12) for value in denominator],dtype=numerator.dtype)
    scales=numerator/denominator
    # Scalar original: s=float(...); s*xm preserves xm dtype under NumPy2.
    # Explicit conversion reproduces that before observation-mean subtraction.
    translations=ym-scales.astype(xm.dtype)[:,None]*xm
    return scales,translations


class _FitState:
    __slots__=('member','excluded','keep','yy','rows','ym','centered_y','xy','columns',
               's','t','slots','previous_slots','valid','done')
    def __init__(self,frame,request):
        self.member,self.excluded,self.s,self.t=request
        self.keep,self.yy,kk,self.rows,self.ym,self.centered_y=frame.observation_group(self.excluded)
        self.xy,ty,self.columns=frame.member_cache.member(self.member)
        self.slots=np.full(len(self.yy),-1)
        self.previous_slots=None
        self.valid=True
        self.done=False


class BatchFitFrame(FitFrame):
    def fit_many(self,requests,scale_bounds,shift_bound,fit_error):
        """Return original fit tuple or None at every unchanged request position."""
        result=[None]*len(requests)
        states=[]
        for index,request in enumerate(requests):
            state=_FitState(self,request)
            # The online library/observations are float64. Float32 is supported
            # explicitly; unusual integer/float16 inputs keep the scalar route.
            if state.xy.dtype not in (np.dtype('float32'),np.dtype('float64')) or state.yy.dtype not in (np.dtype('float32'),np.dtype('float64')):
                result[index]=super().fit(*request,scale_bounds,shift_bound,fit_error)
            else:
                states.append((index,state))
                self.counts['coherent_fits']+=1
        for iteration in range(3):
            groups={}
            for index,state in states:
                if not state.valid or state.done:continue
                self.counts['coherent_assignment_rounds']+=1
                for kind in (0,1):
                    rr,cc=state.rows[kind],state.columns[kind]
                    if len(rr)>len(cc):state.valid=False;break
                    if len(rr):
                        # Leave scalar scale multiplication and Hungarian input
                        # order untouched, including float32 weak-scalar rules.
                        cost=((state.yy[rr,None]-(state.s*state.xy[cc]+state.t)[None])**2).sum(2)
                        a,b=linear_sum_assignment(cost)
                        self.counts['hungarian_calls']+=1
                        state.slots[rr[a]]=cc[b]
                if not state.valid:continue
                if state.previous_slots is not None and np.array_equal(state.slots,state.previous_slots):
                    self.counts['fixed_point_transform_reuses']+=1
                    self.counts['fixed_point_remaining_rounds']+=2-iteration
                    state.done=True
                    continue
                key=(len(state.yy),state.xy.dtype.str,state.yy.dtype.str)
                groups.setdefault(key,[]).append(state)
            for group in groups.values():
                x=np.stack([state.xy[state.slots] for state in group])
                centered_y=np.stack([state.centered_y for state in group])
                ym=np.stack([state.ym for state in group])
                scales,translations=batch_transforms(x,centered_y,ym)
                self.counts['coherent_transform_batches']=self.counts.get('coherent_transform_batches',0)+1
                self.counts['coherent_transform_rows']=self.counts.get('coherent_transform_rows',0)+len(group)
                for state,s,t in zip(group,scales,translations):
                    state.s=float(s)
                    state.t=t
                    state.previous_slots=state.slots.copy()
        for index,state in states:
            if not state.valid:continue
            s,t=state.s,state.t
            residual=np.linalg.norm(s*state.xy[state.slots]+t-state.yy,axis=1)
            if (not scale_bounds[0]<=s<=scale_bounds[1]
                    or np.max(np.abs(t+(s-1)*160))>shift_bound
                    or residual.max()>fit_error):continue
            result[index]=(float(np.mean(residual**2)),int(state.member),s,t,
                           float(residual.max()),state.slots,state.keep)
        return result
