"""Explicit process-local preload, before frozen runtime initialization."""
from pathlib import Path
import sys,hashlib,json,importlib.util

def install(project_root):
    here=Path(__file__).resolve().parent
    base=Path(project_root)/'project/artifacts/learned_refinement_20261012'
    names=('fast_guard','refine','refine_visible_rotation')
    forbidden=names+('refine_exact','pipeline_visible','pipeline_batch_fit')
    loaded=[n for n in forbidden if n in sys.modules]
    if loaded:raise RuntimeError('Must install before runtime imports: '+repr(loaded))
    bindings=json.loads((here/'PATCH_BINDING.json').read_text())
    sys.path[:0]=[str(base/'pose_speedup_20261013'),str(base),str(base.parent/'pose_family_v1/A'),str(base.parent/'pose_family_v1/D')]
    receipts=[]
    for name,b in zip(names,bindings):
        old=base/b['path'];new=here/'isolated_source'/b['path']
        if hashlib.sha256(old.read_bytes()).hexdigest()!=b['original_sha256']:raise RuntimeError('Original source changed: '+str(old))
        if hashlib.sha256(new.read_bytes()).hexdigest()!=b['isolated_sha256']:raise RuntimeError('Patch source changed: '+str(new))
        spec=importlib.util.spec_from_file_location(name,new);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod
        spec.loader.exec_module(mod);receipts.append(dict(module=name,path=str(new),sha256=b['isolated_sha256']))
    import fast_guard,refine,refine_exact,refine_visible_rotation
    assert refine.guard_q is fast_guard.guard_q_compiled
    assert refine_exact.guard_q is fast_guard.guard_q_compiled
    assert refine_visible_rotation.physical_guard is refine_exact.physical_guard
    return receipts

def attach_output_metadata(engine):
    """Keep physical raw q and all matching fields unchanged; metadata only."""
    import types
    from periodic_output import canonicalize
    from model import BASE
    original=engine.infer
    def infer(self,query):
        out=original(query)
        for c in out['candidates']:
            q,k,p=canonicalize(c['q'],BASE)
            c['canonical_q']=q.tolist()
            c['representation_quarterturns']=k.tolist()
            c['raw_to_canonical_model_indices']=p.tolist()
        return out
    engine.infer=types.MethodType(infer,engine)
