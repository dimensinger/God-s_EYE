"""Deployment adapter: omit only the old posting mmap discarded by scanline."""
import ast,hashlib,inspect,textwrap
from pathlib import Path
EXPECTED_SOURCE_SHA256='0df0b10984d492b0ff6aea14b86fced9f1fd6e14fea9cfba1e1193e2c70330d5'

def fail_closed_query(self,*args,**kwargs):
    raise RuntimeError('Hull query unavailable until scanline installation completes')

def rewritten_tree(original):
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)));count=0
    for n in ast.walk(tree):
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Attribute) and n.targets[0].attr=='hull_cell_slots':
            assert isinstance(n.targets[0].value,ast.Name) and n.targets[0].value.id=='self'
            assert ast.unparse(n.value)=="np.load(self.directory / 'cell_slots.npy', mmap_mode='r')"
            n.value=ast.Constant(None);count+=1
    assert count==1
    ast.fix_missing_locations(tree)
    return tree

def install(klass,outdir):
    original=klass.__init__;source=Path(inspect.getsourcefile(original))
    assert hashlib.sha256(source.read_bytes()).hexdigest()==EXPECTED_SOURCE_SHA256
    tree=rewritten_tree(original);path=Path(outdir)/'deferred_hull_constructor.py'
    path.write_text(ast.unparse(tree)+'\n');ns=dict(original.__globals__);exec(compile(tree,str(path),'exec'),ns)
    klass.__init__=ns['__init__'];klass.query=fail_closed_query
    return dict(omitted_only='hull_dilated5/cell_slots.npy',all_other_constructor_loads_preserved=True,query_blocked_until_instance_scanline_query=True,original_source_sha256=EXPECTED_SOURCE_SHA256)
