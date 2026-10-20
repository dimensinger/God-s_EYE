"""Start the task audit guard before site/.pth processing, then execute Python code.

Invoke with the real interpreter's -S flag. This narrows task capabilities and
leaves platform security untouched. It is not a native-network sandbox.
"""
import os
import sys
if not sys.flags.no_site:
    raise RuntimeError('Offline bootstrap requires interpreter -S')
if os.environ.get('YYF_OFFLINE_ENFORCE') != '1':
    raise RuntimeError('Explicit YYF_OFFLINE_ENFORCE=1 is required')
import importlib.util
from pathlib import Path
path = Path(__file__).resolve().with_name('sitecustomize.py')
spec = importlib.util.spec_from_file_location('sitecustomize', path)
module = importlib.util.module_from_spec(spec)
sys.modules['sitecustomize'] = module
spec.loader.exec_module(module)
try:
    sys.audit('yyf.offline_guard.verify', os.getpid())
except PermissionError as error:
    if str(error) != 'YYF offline audit hook active': raise
else:
    raise RuntimeError('Offline hook did not install; refusing site initialization')
import site
site.main()
args = sys.argv[1:]
if not args:
    raise ValueError('Expected Python script or -c code')
if args[0] == '-c':
    if len(args)<2: raise ValueError('Missing -c code')
    sys.argv=['-c']+args[2:]
    exec(compile(args[1],'<offline-bootstrap-command>','exec'),{'__name__':'__main__'})
else:
    import runpy
    target=Path(args[0]).resolve()
    sys.argv=[str(target)]+args[1:]
    sys.path.insert(0,str(target.parent))
    runpy.run_path(str(target),run_name='__main__')
