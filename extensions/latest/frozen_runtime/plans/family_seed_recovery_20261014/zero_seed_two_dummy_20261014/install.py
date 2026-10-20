"""Isolated zero-seed fallback, with explicit two-exclusion metadata."""
import ast,inspect,textwrap,types
from pathlib import Path
import numpy as np
from consistency import restore_if_complete
from pool_trial import run

def exclusions(c):
    if 'excluded_observation_indices' in c:return c['excluded_observation_indices']
    e=c['excluded_observation_index'];return [] if e is None else [e]

def scalar(c):return c.get('excluded_observation_index')
def extend(c,seed):
    if 'excluded_observation_indices' not in seed:return c
    c.pop('excluded_observation_index');c.update(exclusion_mode=seed['exclusion_mode'],excluded_observation_indices=list(seed['excluded_observation_indices']),generation_excluded_observation_indices=list(seed['generation_excluded_observation_indices']),strict_all_observed_5px=not bool(exclusions(seed)))
    return c

def sort_key(c):return (bool(exclusions(c)),c['observation_cost'],c['parent_index'],c['source'])
def normalize(output,states,obs,kinds,MatchingContext):
    if not any(exclusions(c) for c in output):return output,dict(checked=0,restored=0,additional_projection_calls=0)
    ctx=MatchingContext(obs,kinds);new=[];checked=restored=0
    for c in output:
        if not exclusions(c):new.append(c);continue
        status=states[(c['parent_index'],c['source'])];checked+=1
        if 'excluded_observation_indices' not in c:
            updated,meta=restore_if_complete(c,status['uv'],status['visible'],ctx);restored+=int(meta['restored']);new.append(updated);continue
        uv=status['uv'];visible=status['visible'];slots,groups=ctx.minimum_cost(uv,visible)
        feasible=None if slots is None else ctx.strict(uv,visible,groups=groups)
        if feasible is None:new.append(c);continue
        updated=dict(c);res=uv[slots]-ctx.xy;strictres=uv[feasible]-ctx.xy
        updated.update(generation_retained_observation_indices=list(c['retained_observation_indices']),excluded_observation_indices=[],retained_observation_indices=list(range(len(obs))),observation_cost=float((res*res).mean()),max_point_error_px=float(np.linalg.norm(strictres,axis=1).max()),strict_all_observed_5px=True)
        new.append(updated);restored+=1
    if restored:new.sort(key=sort_key)
    return new,dict(checked=checked,restored=restored,additional_projection_calls=0)

def install(engine,outdir):
    import fused_candidate_layer
    old_select=fused_candidate_layer.select_and_fit;box={'capture':False,'value':None}
    def select(index,streams,obs,kinds,base,ns,fitter):
        out=old_select(index,streams,obs,kinds,base,ns,fitter)
        if box['capture']:box['value']=(out['pool_columns'],obs,kinds,base,fitter)
        return out
    fused_candidate_layer.select_and_fit=select;old_hook=engine._v1_seed_hook
    def hook(self,query,seeds):
        box['value']=None;box['capture']=not seeds and len(query['points'])>=6;self.last_two_dummy_counts=dict(triggered=False,exact_count=0,fit_count=0,seed_count=0)
        try:
            result=old_hook(query,seeds)
            if result or len(query['points'])<6:return result
            assert box['value'] is not None,'Eligible old route did not expose its existing pool'
            columns,obs,kinds,base,fitter=box['value'];r=run(columns,obs,kinds,base,fitter,np.asarray(query['H_full_to_roi']))
            self.last_two_dummy_counts={k:v for k,v in r.items() if k not in ['seeds','requests']};self.last_two_dummy_counts['triggered']=True
            assert r['exact_count']<=64 and r['fit_count']<=16 and r['seed_count']<=16
            return r['seeds']
        finally:box['capture']=False;box['value']=None
    engine._v1_seed_hook=types.MethodType(hook,engine)
    from pipeline_visible import _RotationBatchPipeline
    original=_RotationBatchPipeline.infer;tree=ast.parse(textwrap.dedent(inspect.getsource(original)));counts=dict(seed_scalar=0,append=0,exclusion_compare=0)
    class Patch(ast.NodeTransformer):
        def visit_Call(self,node):
            if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='pool' and node.func.attr=='append':
                node=self.generic_visit(node);node.args[0]=ast.Call(func=ast.Name(id='_extend_two',ctx=ast.Load()),args=[node.args[0],ast.Name(id='seed',ctx=ast.Load())],keywords=[]);counts['append']+=1;return node
            return self.generic_visit(node)
        def visit_Subscript(self,node):
            if isinstance(node.value,ast.Name) and node.value.id=='seed' and isinstance(node.slice,ast.Constant) and node.slice.value=='excluded_observation_index':
                counts['seed_scalar']+=1;return ast.Call(func=ast.Name(id='_scalar_exclusion',ctx=ast.Load()),args=[node.value],keywords=[])
            return self.generic_visit(node)
        def visit_Compare(self,node):
            left=node.left
            if isinstance(left,ast.Subscript) and isinstance(left.value,ast.Name) and left.value.id=='p' and isinstance(left.slice,ast.Constant) and left.slice.value=='excluded_observation_index' and len(node.ops)==1 and isinstance(node.comparators[0],ast.Constant) and node.comparators[0].value is None:
                counts['exclusion_compare']+=1;call=ast.Call(func=ast.Name(id='_has_exclusions',ctx=ast.Load()),args=[left.value],keywords=[])
                return ast.UnaryOp(op=ast.Not(),operand=call) if isinstance(node.ops[0],ast.Is) else call
            return self.generic_visit(node)
    tree=Patch().visit(tree);assert counts==dict(seed_scalar=2,append=1,exclusion_compare=3),counts
    ast.fix_missing_locations(tree);path=Path(outdir)/'pipeline_two_dummy.py';path.write_text(ast.unparse(tree)+'\n');ns=dict(original.__globals__);ns.update(_extend_two=extend,_scalar_exclusion=scalar,_has_exclusions=lambda c:bool(exclusions(c)),_normalize_fixed_output=normalize);exec(compile(tree,str(path),'exec'),ns);_RotationBatchPipeline.infer=ns['infer']
    return dict(changes=counts,trigger='old_complete_seed_hook_empty_and_observed_count_at_least_6',extra_exact_cap=64,extra_fit_cap=16,explicit_two_exclusion_metadata=True,frame_local_pool_references=True)
