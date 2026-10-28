"""Exact search acceleration: preserve beam, transitions, losses and tie order."""
import ast
from pathlib import Path
import numpy as np
import ctypes

_lib=ctypes.CDLL(str(Path(__file__).with_name('exact_search_kernel.so')))
_fn=_lib.bounded
_ptr=ctypes.c_void_p;_i=ctypes.c_int64;_d=ctypes.c_double
_fn.argtypes=[_ptr]*8+[_i,_i,_d,_d,_d,_ptr]
_fn.restype=None
_turns={}

def bounded_mismatches(colors, states, rows, turns, vis, targets, counts, costs, score, action_cost, cap):
    result=np.full(len(rows),-1,np.int64)
    if id(turns) not in _turns:_turns[id(turns)]=(turns,np.ascontiguousarray(turns,dtype=np.int64),float(np.max(turns)))
    arrays=[colors,states,np.ascontiguousarray(rows,dtype=np.int64),_turns[id(turns)][1],vis,targets,counts,costs]
    assert all(x.flags.c_contiguous for x in arrays)
    assert colors.dtype==states.dtype==targets.dtype==np.uint8
    # Conservative floating-point bound; final Python ranks remain authoritative.
    # Nonlinear losses need protection from different addition association in C++.
    if np.isfinite(cap):cap+=8*np.finfo(float).eps*(abs(cap)+abs(score)+abs(action_cost)*_turns[id(turns)][2]+1)
    _fn(*[x.ctypes.data for x in arrays],len(rows),len(counts),score,action_cost,cap,result.ctypes.data)
    return result

def install(ns):
    source=Path(ns.__file__).read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='_expand')
    source=ast.get_source_segment(source,node)
    source=source.replace('visible = np.flatnonzero(target != UNKNOWN)', '''alternatives=_current_targets
    counts=np.array([np.count_nonzero(a!=UNKNOWN) for a in alternatives],dtype=np.int64)
    vis=np.zeros((len(alternatives),54),dtype=np.int64)
    targets=np.zeros((len(alternatives),54),dtype=np.uint8)
    for a,t in enumerate(alternatives):
        v=np.flatnonzero(t!=UNKNOWN);vis[a,:len(v)]=v;targets[a,:len(v)]=t[v]
    costs=observation_loss(np.arange(55),config)''')
    old='''projection = candidate.colors[table.states[chunk[:, None], visible]]
            mismatches = np.count_nonzero(projection != target[visible], axis=1)'''
    new='''evaluated += len(chunk)
            cap=float('inf') if worst_rank is None else worst_rank[0]
            mismatches=_bounded_mismatches(candidate.colors,table.states,chunk,table.quarter_turns,vis,targets,counts,costs,candidate.score,config.action_cost,cap)
            keep=mismatches>=0
            if not np.any(keep):continue
            chunk=chunk[keep];mismatches=mismatches[keep]'''
    assert old in source
    source=source.replace('            evaluated += len(chunk)\n','').replace(old,new)
    ns._bounded_mismatches=bounded_mismatches
    exec(compile(source,__file__,'exec'),ns.__dict__)
