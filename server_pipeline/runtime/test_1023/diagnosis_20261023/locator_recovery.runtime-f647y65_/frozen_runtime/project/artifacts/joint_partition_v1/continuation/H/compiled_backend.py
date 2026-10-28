"""Optional, strict scalar-ray acceleration for the research geometry oracle.

The original mode compiles only _ray_hit. An explicit helper mode also compiles
source-identical scalar camera/turn/dot loops. NumPy trigonometry and matrix
multiplications remain in their original Python execution path.
No approximate geometry, tolerance changes, fast-math, or boundary bypasses.
"""
from pathlib import Path
import ast
import hashlib
import importlib.util
import sys
import types

VERSION = 'joint_partition_v1.H.exact_ray.1'
HERE = Path(__file__).resolve().parent
_kernel = None
_helpers = None
HELPER_NAMES = ('_camera', '_turn_z', '_dot')
HELPER_VERSION = 'joint_partition_v1.H.exact_scalar.2'


def _function_ast(path, name):
    node = next(n for n in ast.parse(Path(path).read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    return ast.dump(node, include_attributes=False)


def _load_kernel(source):
    global _kernel
    path = HERE / 'ray_kernel.py'
    if _function_ast(source / 'compiled_core.py', '_ray_hit') != _function_ast(path, '_ray_hit'):
        raise RuntimeError('Compiled ray body differs from the reference source')
    if _kernel is not None:
        return _kernel
    # Workspace-local dependencies preserve the preexisting interpreter packages.
    try:
        import numba
    except ModuleNotFoundError as exc:
        if exc.name != 'numba':
            raise
        deps = HERE / 'deps'
        if not (deps / 'numba').is_dir():
            raise RuntimeError('Numba is unavailable; install H/requirements.txt') from exc
        sys.path.insert(0, str(deps))
        import numba
    name = '_joint_partition_exact_ray_kernel'
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    if mod._ray_hit.targetoptions.get('fastmath') is not False:
        raise RuntimeError('Compiled ray requires fastmath=False')
    _kernel = mod
    return mod


def _load_helpers(source):
    global _helpers
    path = HERE / 'scalar_kernels.py'
    for name in HELPER_NAMES:
        if _function_ast(source / 'compiled_core.py', name) != _function_ast(path, name):
            raise RuntimeError(f'Compiled {name} body differs from the reference source')
    if _helpers is None:
        name = '_joint_partition_exact_scalar_helpers'
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        for fname in HELPER_NAMES:
            if getattr(mod, fname).targetoptions.get('fastmath') is not False:
                raise RuntimeError(f'Compiled {fname} requires fastmath=False')
        _helpers = mod
    return _helpers


def build(reference, source, helpers=False):
    """Clone globals instead of mutating the independently executable oracle."""
    source = Path(source)
    mod = _load_kernel(source)
    namespace = reference.copy()
    for name, value in reference.items():
        if isinstance(value, types.FunctionType) and value.__globals__ is reference:
            cloned = types.FunctionType(value.__code__, namespace, value.__name__,
                                        value.__defaults__, value.__closure__)
            cloned.__kwdefaults__ = value.__kwdefaults__
            cloned.__annotations__ = value.__annotations__.copy()
            namespace[name] = cloned
    namespace['_ray_hit'] = mod._ray_hit
    if helpers:
        helper_mod = _load_helpers(source)
        for name in HELPER_NAMES:
            namespace[name] = getattr(helper_mod, name)
    return namespace


def fingerprint(reference, source, selected):
    """Stable token for a exact-input cache; backend switches invalidate it."""
    import numpy as np
    source = Path(source)
    digest = hashlib.sha256()
    for path in (source / 'compiled_core.py', source / 'geometry_roi.py',
                 source / 'core/utils/cube_model.py', HERE / 'ray_kernel.py', HERE / 'scalar_kernels.py',
                 Path(__file__)):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    for name in ('COORDS', 'LOCAL', 'TRI', 'CORNERS', 'CENTERS', 'OWNERS'):
        value = reference[name]
        digest.update(name.encode())
        digest.update(value.dtype.str.encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes(order='C'))
    numba_version = None
    llvmlite_version = None
    if selected in ('compiled', 'compiled_helpers'):
        import numba
        import llvmlite
        numba_version = numba.__version__
        llvmlite_version = llvmlite.__version__
    version = HELPER_VERSION if selected == 'compiled_helpers' else VERSION
    compiled_names = ['_ray_hit'] if selected in ('compiled', 'compiled_helpers') else []
    if selected == 'compiled_helpers':
        compiled_names += list(HELPER_NAMES)
    unchanged_names = [name for name in ('_rotation', '_camera', '_turn_z', '_cross', '_dot', '_state', '_right_jacobian', '_project_jacobian', '_frozen') if name not in compiled_names]
    token = '|'.join((version, selected, digest.hexdigest(), np.__version__,
                      str(numba_version), str(llvmlite_version)))
    return dict(version=version, backend=selected, compiled_functions=compiled_names,
                unchanged_functions=unchanged_names,
                local_half_width=.5, fastmath=False, source_fingerprint=digest.hexdigest(),
                cache_token=token, numpy_version=np.__version__, numba_version=numba_version,
                llvmlite_version=llvmlite_version)
