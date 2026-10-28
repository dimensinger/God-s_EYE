"""ctypes bridge for the standalone C Newton kernel.

``polish(system, plan, roots)`` modifies all 32 complex roots in place and returns
their square-system residuals. It does not discard roots or silently fall back.
Build with ``python test/module_c_pose/development/solver_lab/native/build_cube_polish.py --cc COMPILER``.
Importing this module does not compile or load the library. ``load_kernel()`` is
the public, cached preload API: call it before entering any numerical retry loop
to surface a missing or incompatible native library directly.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path

import numpy as np


DEFAULT_LIBRARY = Path(__file__).with_name(
    "cube_polish.dll" if os.name == "nt" else "cube_polish_native.so"
)


class Diagnostics(ctypes.Structure):
    _fields_ = [("iterations", ctypes.c_int32), ("failed_root", ctypes.c_int32),
                ("relative_step", ctypes.c_double), ("max_residual", ctypes.c_double),
                ("min_separation", ctypes.c_double)]


STATUS_MESSAGES = {
    1: "invalid polynomial, selected equations, or residual tolerance",
    2: "singular Newton Jacobian",
    3: "non-finite root or intermediate value",
    4: "Newton relative step did not converge",
    5: "square-system residual exceeded tolerance",
    6: "root separation failed",
}


class NativePolishError(RuntimeError):
    def __init__(self, status, diagnostics):
        self.status = status
        self.diagnostics = diagnostics
        super().__init__(
            f"native polish: {STATUS_MESSAGES.get(status, 'unknown failure')} "
            f"(status={status}, root={diagnostics.failed_root}, "
            f"iterations={diagnostics.iterations}, step={diagnostics.relative_step:.3g}, "
            f"residual={diagnostics.max_residual:.3g})")


@lru_cache(maxsize=1)
def load_kernel(path=DEFAULT_LIBRARY):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Native Cube-PnP polish library is missing: {path}. "
            f"Build it with: python {Path(__file__).with_name('build_cube_polish.py')} --cc COMPILER")
    library = ctypes.CDLL(str(path))
    function = library.cube_polish
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integers = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    function.argtypes = [doubles, doubles, doubles, integers, doubles, ctypes.c_double,
                         doubles, ctypes.POINTER(Diagnostics)]
    function.restype = ctypes.c_int
    return library, function


def polish_with_diagnostics(system, plan, roots, residual_tolerance=1e-7):
    """Refine writable C-contiguous complex128 roots and return residuals/diagnostics."""
    if (not isinstance(roots, np.ndarray) or roots.shape != (32, 6) or
            roots.dtype != np.complex128 or not roots.flags.c_contiguous or not roots.flags.writeable):
        raise ValueError("roots must be a writable C-contiguous complex128 array of shape (32, 6)")
    if (system.quadratic.shape != (7, 6, 6) or system.linear.shape != (7, 6) or
            system.constant.shape != (7,)):
        raise ValueError("a full 7x6 polynomial system is required")
    keep = np.ascontiguousarray(plan.equations, dtype=np.int32)
    if keep.shape != (5,):
        raise ValueError("plan.equations must select exactly five distance equations")
    _, function = load_kernel()
    residuals = np.empty(32, dtype=np.float64)
    diagnostics = Diagnostics()
    status = function(np.ascontiguousarray(system.quadratic, dtype=np.float64),
                      np.ascontiguousarray(system.linear, dtype=np.float64),
                      np.ascontiguousarray(system.constant, dtype=np.float64),
                      keep, roots.view(np.float64), residual_tolerance,
                      residuals, ctypes.byref(diagnostics))
    if status:
        raise NativePolishError(status, diagnostics)
    return residuals, diagnostics


def polish(system, plan, roots, residual_tolerance=1e-7):
    """Refine 32 roots in place and return all 32 square-system residuals."""
    return polish_with_diagnostics(system, plan, roots, residual_tolerance)[0]
