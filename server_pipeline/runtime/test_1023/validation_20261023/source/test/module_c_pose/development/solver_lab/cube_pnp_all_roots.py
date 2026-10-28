"""四点固定对应 Cube-PnP 的稀疏同伦全根后端。

Python 负责构造/回代几何方程，Julia 的 HomotopyContinuation.jl 负责追踪
稀疏系统的全部复路径。本模块仍是研究 oracle，不接入生产 Module C。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Sequence

import cv2
import numpy as np

from core.shared import CENTERS_3D
from cube_pnp_polynomial import QuadraticPolynomialSystem
from cube_pnp_prototype import (
    CubePnPSolution,
    CubePointRef,
    _recover_pose,
    _reprojection_rms,
    model_points,
)


class DegenerateConfigurationError(ValueError):
    """四点身份组合带有已知连续规范自由度，不能作为零维全根问题。"""


@dataclass(frozen=True)
class HomotopyStats:
    paths_tracked: int
    paths_failed: int
    paths_at_infinity: int
    singular_roots: int
    nonsingular_roots: int
    reported_roots: int


@dataclass
class AllRootsReport:
    stats: HomotopyStats
    complex_roots: list[np.ndarray]
    distinct_complex_roots: list[np.ndarray]
    real_roots: list[np.ndarray]
    positive_depth_roots: list[np.ndarray]
    physical_solutions: list[CubePnPSolution]
    backend_output: str
    backend_attempts: int


_STAT_MARKERS = {
    "CUBE_PNP_PATHS_TRACKED": "paths_tracked",
    "CUBE_PNP_PATHS_FAILED": "paths_failed",
    "CUBE_PNP_PATHS_INFINITY": "paths_at_infinity",
    "CUBE_PNP_SINGULAR_ROOTS": "singular_roots",
    "CUBE_PNP_NONSINGULAR_ROOTS": "nonsingular_roots",
    "CUBE_PNP_ROOT_COUNT": "reported_roots",
}


def structural_degeneracy_reason(refs: Sequence[CubePointRef]) -> str | None:
    """识别 z 轴规范下不会破除层角/整体姿态连续规范的身份组合。

    纯动态角点，以及只加入 ±z 轴面心的组合，都无法区分整体绕 z 旋转与
    两层角的反向补偿。至少需要一个不位于 z 轴上的静态中心点。
    """
    for ref in refs:
        if ref.kind == "center":
            center = CENTERS_3D[ref.index]
            if float(np.linalg.norm(center[:2])) > 1e-12:
                return None
    return "missing an off-axis static center; theta/pose has a continuous z-gauge"


def _parse_backend_output(output: str) -> tuple[HomotopyStats, list[np.ndarray]]:
    counts: dict[str, int] = {}
    roots: list[np.ndarray] = []
    for line in output.splitlines():
        fields = line.strip().split()
        if not fields:
            continue
        if fields[0] in _STAT_MARKERS:
            counts[_STAT_MARKERS[fields[0]]] = int(fields[1])
        elif fields[0] == "CUBE_PNP_ROOT":
            values = np.asarray([float(v) for v in fields[2:]], dtype=np.float64)
            if values.size != 16:
                raise RuntimeError(f"invalid root record: {line}")
            roots.append(values[0::2] + 1j * values[1::2])

    missing = set(_STAT_MARKERS.values()) - counts.keys()
    if missing:
        raise RuntimeError(f"homotopy backend omitted statistics: {sorted(missing)}")
    stats = HomotopyStats(**counts)
    if stats.reported_roots != len(roots):
        raise RuntimeError(
            f"backend reported {stats.reported_roots} roots but emitted {len(roots)}"
        )
    return stats, roots


def _distinct_roots(
    roots: Sequence[np.ndarray],
    absolute_tol: float = 1e-7,
    relative_tol: float = 1e-7,
) -> list[np.ndarray]:
    distinct: list[np.ndarray] = []
    for root in roots:
        if not any(
            np.linalg.norm(root - old)
            <= absolute_tol + relative_tol * max(np.linalg.norm(root), np.linalg.norm(old))
            for old in distinct
        ):
            distinct.append(root)
    return distinct


def solve_all_roots(
    system: QuadraticPolynomialSystem,
    image_points: np.ndarray,
    refs: Sequence[CubePointRef],
    K: np.ndarray,
    *,
    julia_bin: str | Path,
    julia_project: str | Path,
    julia_depot: str | Path,
    theta_bounds_deg: tuple[float, float] = (-45.0, 45.0),
    imaginary_tol: float = 1e-8,
    equation_tol: float = 1e-8,
    alignment_tol: float = 1e-7,
    reprojection_tol_px: float = 1e-4,
    timeout_seconds: float = 300.0,
    homotopy_seeds: tuple[int, ...] = (0x00C0FFEE, 0xB20C5CCE, 0x12345678),
) -> AllRootsReport:
    """追踪全部复路径，并逐层筛成实根、正深度根和物理解。"""
    if len(refs) != 4:
        raise ValueError("the all-roots oracle requires exactly four correspondences")
    degeneracy = structural_degeneracy_reason(refs)
    if degeneracy is not None:
        raise DegenerateConfigurationError(degeneracy)
    image_points = np.asarray(image_points, dtype=np.float64).reshape(4, 2)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    script = Path(__file__).with_name("cube_pnp_homotopy.jl")

    with tempfile.TemporaryDirectory(prefix="cube_pnp_homotopy_") as tmpdir:
        sparse_path = Path(tmpdir) / "system.txt"
        system.write_sparse_text(sparse_path)
        env = os.environ.copy()
        env["JULIA_DEPOT_PATH"] = str(julia_depot)
        attempts: list[tuple[HomotopyStats, list[np.ndarray], str]] = []
        for seed in homotopy_seeds:
            command = [
                str(julia_bin),
                f"--project={julia_project}",
                str(script),
                str(sparse_path),
                str(seed),
            ]
            completed = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[4],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"homotopy backend failed with exit code {completed.returncode}:\n"
                    f"{completed.stdout}"
                )
            attempt_stats, attempt_roots = _parse_backend_output(completed.stdout)
            attempts.append((attempt_stats, attempt_roots, completed.stdout))
            if attempt_stats.paths_failed == 0:
                break

    stats, complex_roots, _ = attempts[-1]
    finite_counts = {len(_distinct_roots(roots)) for _, roots, _ in attempts}
    if len(finite_counts) != 1:
        raise RuntimeError(
            f"finite complex root count changed across homotopy retries: {sorted(finite_counts)}"
        )
    distinct_complex = _distinct_roots(complex_roots)
    real_roots: list[np.ndarray] = []
    for root in distinct_complex:
        if float(np.max(np.abs(root.imag))) > imaginary_tol:
            continue
        real_root = root.real
        if float(np.max(np.abs(system.evaluate(real_root)))) <= equation_tol:
            real_roots.append(real_root)

    positive_depth = [root for root in real_roots if np.all(root[:4] > 0.0)]
    physical: list[CubePnPSolution] = []
    lo, hi = theta_bounds_deg
    bearings = _image_bearings(image_points, K)
    for root in positive_depth:
        theta1 = math.degrees(math.atan2(root[5], root[4]))
        theta2 = math.degrees(math.atan2(root[7], root[6]))
        if not (lo - 1e-8 <= theta1 <= hi + 1e-8):
            continue
        if not (lo - 1e-8 <= theta2 <= hi + 1e-8):
            continue

        object_points = model_points(refs, theta1, theta2)
        camera_points = root[:4, None] * bearings
        rvec, tvec, alignment_rms = _recover_pose(object_points, camera_points)
        if alignment_rms > alignment_tol:
            continue
        R, _ = cv2.Rodrigues(rvec)
        depths_z = ((R @ object_points.T).T + tvec.reshape(1, 3))[:, 2]
        if np.any(depths_z <= 0.0):
            continue
        reprojection_rms = _reprojection_rms(
            object_points, image_points, rvec, tvec, K
        )
        if reprojection_rms > reprojection_tol_px:
            continue
        physical.append(CubePnPSolution(
            theta1_deg=theta1,
            theta2_deg=theta2,
            rvec=rvec,
            tvec=tvec,
            depths=root[:4].copy(),
            equation_max_abs=float(np.max(np.abs(system.evaluate(root)))),
            alignment_rms=alignment_rms,
            reprojection_rms_px=reprojection_rms,
        ))

    physical.sort(key=lambda item: (item.reprojection_rms_px, item.equation_max_abs))
    return AllRootsReport(
        stats=stats,
        complex_roots=complex_roots,
        distinct_complex_roots=distinct_complex,
        real_roots=real_roots,
        positive_depth_roots=positive_depth,
        physical_solutions=physical,
        backend_output="\n".join(output for _, _, output in attempts),
        backend_attempts=len(attempts),
    )


def _image_bearings(points_2d: np.ndarray, K: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack([points_2d, np.ones(len(points_2d))])
    bearings = (np.linalg.inv(K) @ homogeneous.T).T
    return bearings / np.linalg.norm(bearings, axis=1, keepdims=True)
