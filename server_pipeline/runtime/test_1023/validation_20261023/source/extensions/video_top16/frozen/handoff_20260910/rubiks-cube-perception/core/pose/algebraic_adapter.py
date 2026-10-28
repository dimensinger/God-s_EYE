"""规范 z 轴全根器与三轴生产几何之间的无损坐标适配。

全根器内部使用边长为 3 的规范 z 轴模型。对于物理活动轴 ``a``，令
``X_physical = C_a X_canonical``，其中 ``C_a e_z = e_a``。因此同一相机
坐标满足 ``R_can = R_phys C_a``，平移不随这次本体坐标换基改变。

默认求根器完全从 ``core.pose.algebra`` 加载；仅显式 ``backend="research"``
时才启用逐项校验的研究桥作迁移对照。所有置换均采用“源槽位 -> 目标槽位”
的约定。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import copy
import math
from numbers import Integral
from typing import Iterable, Literal, Sequence

import numpy as np

from core.utils.cube_model import BASE_POSITIONS, CENTERS_3D, CORNERS_3D_BASE


MODEL_EDGE_LENGTH = 3.0
PointKind = Literal["center", "corner", "facelet"]
BackendKind = Literal["production", "research"]

_ROTATIONS = {
    "z": np.eye(3, dtype=np.float64),
    # Ry(+pi/2): +z -> +x。
    "x": np.array([[0.0, 0.0, 1.0],
                   [0.0, 1.0, 0.0],
                   [-1.0, 0.0, 0.0]], dtype=np.float64),
    # Rx(-pi/2): +z -> +y。
    "y": np.array([[1.0, 0.0, 0.0],
                   [0.0, 0.0, 1.0],
                   [0.0, -1.0, 0.0]], dtype=np.float64),
}


def _axis(axis: str) -> str:
    if axis not in _ROTATIONS:
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")
    return axis


def _point_array(points: np.ndarray | Sequence[float]) -> np.ndarray:
    value = np.asarray(points, dtype=np.float64)
    if value.ndim == 0 or value.shape[-1] != 3:
        raise ValueError("points must have shape (..., 3)")
    if not np.all(np.isfinite(value)):
        raise ValueError("points must be finite")
    return value


def _rotation_matrix(rotation: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    value = np.asarray(rotation, dtype=np.float64)
    if value.shape != (3, 3) or not np.all(np.isfinite(value)):
        raise ValueError("rotation must be a finite 3x3 matrix")
    if (not np.allclose(value.T @ value, np.eye(3), atol=1e-8, rtol=0.0)
            or not math.isclose(float(np.linalg.det(value)), 1.0, abs_tol=1e-8)):
        raise ValueError("rotation must be a proper orthonormal matrix")
    return value


def _translation(translation: np.ndarray | Sequence[float]) -> np.ndarray:
    value = np.asarray(translation, dtype=np.float64)
    if value.shape not in ((3,), (3, 1)) or not np.all(np.isfinite(value)):
        raise ValueError("translation must be a finite vector with shape (3,) or (3, 1)")
    return value


def _bijection(points: np.ndarray, rotation: np.ndarray) -> tuple[int, ...]:
    transformed = points @ rotation.T
    distances = np.linalg.norm(transformed[:, None, :] - points[None, :, :], axis=2)
    mapping = tuple(int(index) for index in np.argmin(distances, axis=1))
    errors = distances[np.arange(len(points)), mapping]
    if len(set(mapping)) != len(points) or float(np.max(errors, initial=0.0)) > 1e-12:
        raise RuntimeError("cube coordinate rotation does not induce an exact identity bijection")
    return mapping


def _inverse(mapping: Sequence[int]) -> tuple[int, ...]:
    result = [0] * len(mapping)
    for source, destination in enumerate(mapping):
        result[destination] = source
    return tuple(result)


@dataclass(frozen=True)
class AxisCanonicalization:
    """一个活动轴的固定坐标旋转和模型身份双射。"""

    axis: str
    center_canonical_to_physical: tuple[int, ...]
    center_physical_to_canonical: tuple[int, ...]
    corner_canonical_to_physical: tuple[int, ...]
    corner_physical_to_canonical: tuple[int, ...]
    facelet_canonical_to_physical: tuple[int, ...]
    facelet_physical_to_canonical: tuple[int, ...]

    @property
    def rotation(self) -> np.ndarray:
        """返回新的 ``C_a`` 数组，调用者修改它不会污染全局合同。"""
        return _ROTATIONS[self.axis].copy()

    @property
    def positive_layer_center(self) -> int:
        """物理活动轴正向层的中心索引。"""
        return self.center_canonical_to_physical[0]

    @property
    def negative_layer_center(self) -> int:
        """物理活动轴反向层的中心索引。"""
        return self.center_canonical_to_physical[1]


@dataclass(frozen=True)
class AlgebraicCandidateBatch:
    """固定方形子系统的全部32个复根及其可审计诊断。"""

    roots: np.ndarray
    residuals: np.ndarray
    template_id: str
    attempts: int
    omitted_equation: int
    depth_permutation: tuple[int, ...]
    quotient_dimension: int
    linear_residual: float
    used_fixed4_fallback: bool
    dynamic_fallback: bool
    backend_id: str
    backend_manifest_sha256: str


@dataclass(frozen=True)
class CanonicalPolynomialSystem:
    """生产侧可直接构造的规范 ``7方程 x 6变量`` 二次系统。"""

    quadratic: np.ndarray
    linear: np.ndarray
    constant: np.ndarray
    variable_names: tuple[str, ...] = ("d0", "d1", "d2", "d3", "cos_phi", "sin_phi")

    def __post_init__(self):
        quadratic = np.asarray(self.quadratic, dtype=np.float64).copy()
        linear = np.asarray(self.linear, dtype=np.float64).copy()
        constant = np.asarray(self.constant, dtype=np.float64).copy()
        if (quadratic.shape != (7, 6, 6) or linear.shape != (7, 6)
                or constant.shape != (7,)):
            raise ValueError("canonical polynomial arrays must have shapes (7,6,6), (7,6), (7,)")
        if not (np.all(np.isfinite(quadratic)) and np.all(np.isfinite(linear))
                and np.all(np.isfinite(constant))):
            raise ValueError("canonical polynomial coefficients must be finite")
        if len(self.variable_names) != 6:
            raise ValueError("canonical polynomial system requires six variable names")
        quadratic.setflags(write=False)
        linear.setflags(write=False)
        constant.setflags(write=False)
        object.__setattr__(self, "quadratic", quadratic)
        object.__setattr__(self, "linear", linear)
        object.__setattr__(self, "constant", constant)

    def evaluate(self, variables) -> np.ndarray:
        value = np.asarray(variables)
        if value.shape != (6,):
            raise ValueError("canonical polynomial evaluation requires a six-vector")
        return (np.einsum("i,kij,j->k", value, self.quadratic, value)
                + self.linear @ value + self.constant)

    def jacobian(self, variables) -> np.ndarray:
        value = np.asarray(variables)
        if value.shape != (6,):
            raise ValueError("canonical polynomial Jacobian requires a six-vector")
        return 2.0 * np.einsum("kij,j->ki", self.quadratic, value) + self.linear


class AlgebraicSolveStatus(str, Enum):
    OK = "OK"
    INVALID_INPUT = "INVALID_INPUT"
    RESOURCE_UNAVAILABLE = "RESOURCE_UNAVAILABLE"
    NUMERICAL_FAILURE = "NUMERICAL_FAILURE"


@dataclass(frozen=True)
class AlgebraicSolveOutcome:
    """供在线状态机使用的无异常求解结果。"""

    status: AlgebraicSolveStatus
    candidates: AlgebraicCandidateBatch | None = None
    error_type: str | None = None
    message: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is AlgebraicSolveStatus.OK


class _RestrictedGeometryBank:
    """只保留调用者明确指定的冻结省略式，不生成新路由。"""

    def __init__(self, delegate, omitted_equation: int):
        self._delegate = delegate
        self._omitted_equation = omitted_equation

    def plans(self, system):
        return tuple(plan for plan in self._delegate.plans(system)
                     if plan.omitted == self._omitted_equation)

    def __getattr__(self, name):
        return getattr(self._delegate, name)


def _build_axis(axis: str) -> AxisCanonicalization:
    rotation = _ROTATIONS[axis]
    center = _bijection(CENTERS_3D, rotation)
    corner = _bijection(CORNERS_3D_BASE, rotation)
    facelet = _bijection(BASE_POSITIONS, rotation)
    return AxisCanonicalization(
        axis=axis,
        center_canonical_to_physical=center,
        center_physical_to_canonical=_inverse(center),
        corner_canonical_to_physical=corner,
        corner_physical_to_canonical=_inverse(corner),
        facelet_canonical_to_physical=facelet,
        facelet_physical_to_canonical=_inverse(facelet),
    )


_AXIS_MAPS = {axis: _build_axis(axis) for axis in _ROTATIONS}


def axis_canonicalization(axis: str) -> AxisCanonicalization:
    """返回活动轴的不可变身份映射。"""
    return _AXIS_MAPS[_axis(axis)]


def canonical_to_physical_points(points, axis: str) -> np.ndarray:
    """将规范 z 轴模型点旋转到物理活动轴坐标。"""
    value = _point_array(points)
    return value @ _ROTATIONS[_axis(axis)].T


def physical_to_canonical_points(points, axis: str) -> np.ndarray:
    """将物理活动轴模型点旋转回规范 z 轴坐标。"""
    value = _point_array(points)
    return value @ _ROTATIONS[_axis(axis)]


def physical_pose_to_canonical(rotation, translation, axis: str) -> tuple[np.ndarray, np.ndarray]:
    """把 ``x_cam=R_phys X_phys+t`` 改写成规范模型坐标。"""
    physical = _rotation_matrix(rotation)
    offset = _translation(translation)
    return physical @ _ROTATIONS[_axis(axis)], offset.copy()


def canonical_pose_to_physical(rotation, translation, axis: str) -> tuple[np.ndarray, np.ndarray]:
    """把规范求根器姿态恢复为物理活动轴模型姿态。"""
    canonical = _rotation_matrix(rotation)
    offset = _translation(translation)
    return canonical @ _ROTATIONS[_axis(axis)].T, offset.copy()


def _mapping(kind: PointKind, axis: str, *, inverse: bool) -> tuple[int, ...]:
    info = axis_canonicalization(axis)
    if kind not in ("center", "corner", "facelet"):
        raise ValueError(f"unknown point kind: {kind!r}")
    suffix = "physical_to_canonical" if inverse else "canonical_to_physical"
    return getattr(info, f"{kind}_{suffix}")


def _map_indices(indices: Iterable[int], mapping: Sequence[int]) -> tuple[int, ...]:
    result = []
    for index in indices:
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError("model indices must be integers")
        value = int(index)
        if value < 0 or value >= len(mapping):
            raise IndexError(f"model index {value} outside [0, {len(mapping)})")
        result.append(mapping[value])
    return tuple(result)


def canonical_to_physical_indices(kind: PointKind, indices: Iterable[int], axis: str) -> tuple[int, ...]:
    """将规范中心、角点或色块槽位索引映射到物理坐标。"""
    return _map_indices(indices, _mapping(kind, axis, inverse=False))


def physical_to_canonical_indices(kind: PointKind, indices: Iterable[int], axis: str) -> tuple[int, ...]:
    """将物理中心、角点或色块槽位索引映射回规范坐标。"""
    return _map_indices(indices, _mapping(kind, axis, inverse=True))


def _validated_permutation(permutation: Sequence[int], size: int) -> tuple[int, ...]:
    values = tuple(permutation)
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in values):
        raise TypeError("slot permutation entries must be integers")
    values = tuple(int(value) for value in values)
    if len(values) != size or set(values) != set(range(size)):
        raise ValueError(f"slot permutation must contain every index in [0, {size}) exactly once")
    return values


def conjugate_slot_permutation(permutation: Sequence[int], kind: PointKind, axis: str,
                               *, to_physical: bool = True) -> tuple[int, ...]:
    """在规范和物理身份间共轭累计槽位置换。

    ``permutation[i]`` 表示原在槽位 ``i`` 的物理单元移动到哪个槽位。
    ``to_physical=False`` 执行完全相反的换基。
    """
    relabel = _mapping(kind, axis, inverse=not to_physical)
    values = _validated_permutation(permutation, len(relabel))
    result = [0] * len(values)
    for source, destination in enumerate(values):
        result[relabel[source]] = relabel[destination]
    return tuple(result)


def _edge_length(actual_edge_length: float) -> float:
    value = float(actual_edge_length)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("actual_edge_length must be positive and finite")
    return value


def model_to_physical_length(value, actual_edge_length: float) -> np.ndarray:
    """把边长为3的模型长度或平移换算为用户提供的物理单位。"""
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("model length must be finite")
    return array * (_edge_length(actual_edge_length) / MODEL_EDGE_LENGTH)


def physical_to_model_length(value, actual_edge_length: float) -> np.ndarray:
    """把物理长度或平移换算回边长为3的模型单位。"""
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("physical length must be finite")
    return array * (MODEL_EDGE_LENGTH / _edge_length(actual_edge_length))


def angles_degrees_to_radians(theta1_deg: float, theta2_deg: float) -> tuple[float, float]:
    """旧接口角度转为内部优化使用的弧度；层正负号保持不变。"""
    values = np.asarray((theta1_deg, theta2_deg), dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("layer angles must be finite")
    converted = np.deg2rad(values)
    return float(converted[0]), float(converted[1])


def angles_radians_to_degrees(theta1_rad: float, theta2_rad: float) -> tuple[float, float]:
    """内部弧度转为旧接口角度；层正负号保持不变。"""
    values = np.asarray((theta1_rad, theta2_rad), dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("layer angles must be finite")
    converted = np.rad2deg(values)
    return float(converted[0]), float(converted[1])


@lru_cache(maxsize=8)
def _canonical_backend(native: bool, manifest_key: str | None, backend_kind: BackendKind):
    """缓存已校验句柄，避免把资源校验计入每次在线求根。"""
    if backend_kind == "production":
        from core.pose.algebra.production_loader import (
            DEFAULT_MANIFEST,
            load_production_backend,
        )

        selected = DEFAULT_MANIFEST if manifest_key is None else manifest_key
        return load_production_backend(native=native, manifest_path=selected)
    if backend_kind == "research":
        from core.pose.algebra.research_bridge import DEFAULT_MANIFEST, load_research_backend

        selected = DEFAULT_MANIFEST if manifest_key is None else manifest_key
        return load_research_backend(native=native, manifest_path=selected)
    raise ValueError(f"backend must be 'production' or 'research', got {backend_kind!r}")


def _backend(native: bool, manifest_path, backend_kind: BackendKind):
    key = None if manifest_path is None else str(manifest_path)
    return _canonical_backend(bool(native), key, backend_kind)


def preload_canonical_solver(*, native: bool = True, manifest_path=None,
                             backend: BackendKind = "production"):
    """启动阶段校验并预热；默认使用完全位于 ``core`` 的生产后端。"""
    return _backend(native, manifest_path, backend).provenance


def solve_canonical_full(system, *, native: bool = True, allow_fixed4_fallback: bool = True,
                         depth_scale: float = 16.0, residual_tolerance: float = 1e-7,
                         omitted_equation: int | None = None,
                         manifest_path=None,
                         backend: BackendKind = "production") -> AlgebraicCandidateBatch:
    """调用已校验固定后端，返回规范 z 轴方形子系统的全部32个复根。

    输入是完整 ``7x6`` 角点商系统。``allow_fixed4_fallback`` 只允许已冻结的
    四变量固定模板备用，不允许动态 action-matrix、Macaulay、QR 或 RREF。
    本接口只生成代数候选；正深度、完整七式、中心和像素残差筛选由上层完成。
    """
    if omitted_equation is not None:
        if (isinstance(omitted_equation, bool) or not isinstance(omitted_equation, Integral)
                or not 0 <= int(omitted_equation) < 6):
            raise ValueError("omitted_equation must be an integer in [0, 6)")
        omitted_equation = int(omitted_equation)
    backend_handle = _backend(native, manifest_path, backend)
    bank = backend_handle.bank
    if omitted_equation is not None:
        bank = copy.copy(bank)
        bank.geometry = _RestrictedGeometryBank(backend_handle.bank.geometry, omitted_equation)
    result, details = backend_handle.module.solve_projective_template_full(
        system,
        bank=bank,
        depth_scale=depth_scale,
        residual_tolerance=residual_tolerance,
        native=native,
        fixed_fallback=allow_fixed4_fallback,
    )
    roots = np.asarray(result.roots, dtype=np.complex128)
    residuals = np.asarray(result.residuals, dtype=np.float64)
    if (roots.shape != (32, 6) or residuals.shape != (32,)
            or not np.all(np.isfinite(roots)) or not np.all(np.isfinite(residuals))):
        raise RuntimeError("fixed algebraic backend returned an invalid full-root batch")
    template_id = str(details.template_id)
    if omitted_equation is not None and int(details.omitted_equation) != omitted_equation:
        raise RuntimeError("fixed algebraic backend ignored the requested omitted equation")
    return AlgebraicCandidateBatch(
        roots=roots.copy(),
        residuals=residuals.copy(),
        template_id=template_id,
        attempts=int(details.attempts),
        omitted_equation=int(details.omitted_equation),
        depth_permutation=tuple(int(value) for value in details.permutation),
        quotient_dimension=int(result.diagnostics.quotient_dimension),
        linear_residual=float(details.linear_residual),
        used_fixed4_fallback=template_id.startswith("fixed4:"),
        dynamic_fallback=False,
        backend_id=backend_handle.provenance.backend_id,
        backend_manifest_sha256=backend_handle.provenance.manifest_sha256,
    )


def try_solve_canonical_full(system, **options) -> AlgebraicSolveOutcome:
    """求解并把预期失败转换为稳定状态；编程错误仍原样抛出。"""
    from core.pose.algebra.production_loader import BackendManifestError as ProductionManifestError
    from core.pose.algebra.research_bridge import BackendManifestError as ResearchManifestError

    try:
        candidates = solve_canonical_full(system, **options)
    except (ProductionManifestError, ResearchManifestError) as error:
        return AlgebraicSolveOutcome(
            AlgebraicSolveStatus.RESOURCE_UNAVAILABLE,
            error_type=type(error).__name__, message=str(error))
    except ValueError as error:
        return AlgebraicSolveOutcome(
            AlgebraicSolveStatus.INVALID_INPUT,
            error_type=type(error).__name__, message=str(error))
    except (np.linalg.LinAlgError, RuntimeError, FloatingPointError) as error:
        return AlgebraicSolveOutcome(
            AlgebraicSolveStatus.NUMERICAL_FAILURE,
            error_type=type(error).__name__, message=str(error))
    return AlgebraicSolveOutcome(AlgebraicSolveStatus.OK, candidates=candidates)
