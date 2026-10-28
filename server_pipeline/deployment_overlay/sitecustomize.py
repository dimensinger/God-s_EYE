"""Translate deployment prefixes at process startup; preserve frozen sources."""
import os
if os.environ.get('GODSEYE_PORTABLE_ROOT'):
    import importlib.util,sys
    from pathlib import Path
    root=Path(os.environ['GODSEYE_PORTABLE_ROOT']).resolve()
    source=root/'runtime/studio_local/deployment.py'
    spec=importlib.util.spec_from_file_location('deployment',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    def relocate(value):
        if isinstance(value,str):
            for old in ['/home/galaxy/GodsEye/runtime','/mnt/d/Projects/other/GodsEye']:
                if value==old or value.startswith(old+'/'):return str(root/'runtime')+value[len(old):]
            return value
        if isinstance(value,list):return [relocate(v) for v in value]
        if isinstance(value,dict):return {k:relocate(v) for k,v in value.items()}
        return value
    module.relocate=relocate
    sys.modules['deployment']=module
