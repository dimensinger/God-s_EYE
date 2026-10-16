"""Keep same-state matching groups only until final strict completion."""
import ast,inspect,textwrap
from pathlib import Path
CAPTURE=None
COUNTS={'final_strict_calls':0,'reused':0}

def finish_strict(context,status):
    groups=status.pop('_final_strict_groups',None)
    COUNTS['final_strict_calls']+=1;COUNTS['reused']+=int(groups is not None)
    if CAPTURE is not None:
        assert groups is not None
        CAPTURE.append(dict(xy=context.xy,types=context.types,uv=status['uv'],visible=status['visible'],groups=groups))
    return context.strict(status['uv'],status['visible'],groups=groups)

def install(outdir):
    import refine_visible_trial as trial
    import refine_visible_rotation as lm
    original=trial.assignment_preprojected;tree=ast.parse(textwrap.dedent(inspect.getsource(original)));fn=tree.body[0];ret=fn.body[-1];assert isinstance(ret,ast.Return) and isinstance(ret.value,ast.Call)
    # The sole successful status return preserves original expressions and adds one private field.
    ret.value.keywords.append(ast.keyword(arg='_final_strict_groups',value=ast.IfExp(test=ast.Name(id='perform_strict',ctx=ast.Load()),body=ast.Constant(None),orelse=ast.Name(id='groups',ctx=ast.Load()))))
    ast.fix_missing_locations(tree);path=Path(outdir)/'assignment_groups.py';path.write_text(ast.unparse(tree)+'\n');ns=dict(original.__globals__);exec(compile(tree,str(path),'exec'),ns);trial.assignment_preprojected=ns['assignment_preprojected']
    original_lm=lm.short_lm_batch;tree=ast.parse(textwrap.dedent(inspect.getsource(original_lm)));changes=0
    class Patch(ast.NodeTransformer):
        def visit_Call(self,node):
            nonlocal changes
            if isinstance(node.func,ast.Attribute) and node.func.attr=='strict':
                changes+=1;assert len(node.args)==2 and not node.keywords
                return ast.Call(func=ast.Name(id='_finish_strict_groups',ctx=ast.Load()),args=[node.func.value,ast.Name(id='a',ctx=ast.Load())],keywords=[])
            return self.generic_visit(node)
    tree=Patch().visit(tree);assert changes==1;ast.fix_missing_locations(tree);path=Path(outdir)/'lm_groups.py';path.write_text(ast.unparse(tree)+'\n');ns=dict(original_lm.__globals__);ns['_finish_strict_groups']=finish_strict;exec(compile(tree,str(path),'exec'),ns);new=ns['short_lm_batch'];lm.short_lm_batch=new
    import pipeline_visible
    pipeline_visible._RotationBatchPipeline.infer.__globals__['short_lm_batch']=new
    return dict(assignment_private_groups=True,final_strict_call_replaced=1,no_cross_frame_cache=True,arithmetic_and_matching_unchanged=True)
