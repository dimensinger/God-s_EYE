"""Three surgical AST insertions after frozen backend construction."""
import ast,inspect,textwrap,hashlib
from pathlib import Path
from consistency import restore_if_complete,original_sort_key

def normalize_fixed_output(output,final_status,obs,types,MatchingContext):
    if not any(c['excluded_observation_index'] is not None for c in output):
        return output, dict(checked=0,restored=0,additional_projection_calls=0)
    ctx=MatchingContext(obs,types);new=[];checked=restored=0
    for c in output:
        if c['excluded_observation_index'] is None:new.append(c);continue
        status=final_status[(c['parent_index'],c['source'])]
        cn,meta=restore_if_complete(c,status['uv'],status['visible'],ctx)
        new.append(cn);checked+=1;restored+=int(meta['restored'])
    if restored:new.sort(key=original_sort_key)
    return new,dict(checked=checked,restored=restored,additional_projection_calls=0)

def install(engine,outdir):
    from pipeline_visible import _RotationBatchPipeline
    original=_RotationBatchPipeline.infer
    src=textwrap.dedent(inspect.getsource(original));tree=ast.parse(src);original_dump=ast.dump(tree,include_attributes=False);fn=tree.body[0]
    initial=ast.parse('_final_observation_status = {}').body[0];fn.body.insert(0,initial)
    added=[initial];pool_sites=[]
    def visit_list(nodes):
        for i,node in list(enumerate(nodes)):
            if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and isinstance(node.value.func.value,ast.Name) and node.value.func.value.id=='pool' and node.value.func.attr=='append':pool_sites.append((nodes,i))
            for field,value in ast.iter_fields(node):
                if isinstance(value,list) and value and all(isinstance(x,ast.stmt) for x in value):visit_list(value)
    visit_list(fn.body);assert len(pool_sites)==1
    nodes,index=pool_sites[0];save=ast.parse("_final_observation_status[(idx, source)] = status").body[0];nodes.insert(index,save);added.append(save)
    places=[i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='out' for t in n.targets)];assert len(places)==1
    call=ast.parse('output, self.last_final_observation_counts = _normalize_fixed_output(output, _final_observation_status, obs, types, MatchingContext)').body[0];fn.body.insert(places[0],call);added.append(call)
    # Verify removing precisely these additions reproduces the complete original AST.
    import copy
    verification=copy.deepcopy(tree)
    targets={ast.dump(x,include_attributes=False) for x in added}
    class Remove(ast.NodeTransformer):
        def visit_Assign(self,node):
            if ast.dump(node,include_attributes=False) in targets:return None
            return self.generic_visit(node)
    verification=Remove().visit(verification);assert ast.dump(verification,include_attributes=False)==original_dump
    ast.fix_missing_locations(tree);path=Path(outdir)/'pipeline_final_consistency.py';path.write_text(ast.unparse(tree)+'\n');namespace=dict(original.__globals__);namespace['_normalize_fixed_output']=normalize_fixed_output;exec(compile(tree,str(path),'exec'),namespace);_RotationBatchPipeline.infer=namespace['infer']
    return dict(original_generated_sha256=hashlib.sha256(src.encode()).hexdigest(),integrated_generated_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),original_AST_exact_after_removing_three_insertions=True,changes=['local_final_status_map','save_already_computed_status_reference','normalize_only_after_original_top16_truncation'],no_new_projection=True,no_cross_frame_state=True)
