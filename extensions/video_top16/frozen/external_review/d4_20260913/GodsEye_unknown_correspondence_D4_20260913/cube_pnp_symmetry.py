"""规范 z 轴 Cube-PnP 的八阶几何对称群 D4。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np

from cube_geometry import CENTERS_3D, CORNERS_3D_BASE
from cube_pnp_prototype import CubePnPSolution


@dataclass(frozen=True)
class CubeZSymmetry:
    name: str
    matrix: np.ndarray
    center_permutation: np.ndarray
    corner_permutation: np.ndarray
    swaps_layers: bool

    def transform_thetas(self, theta1_deg: float, theta2_deg: float) -> tuple[float, float]:
        if self.swaps_layers:
            return theta2_deg, theta1_deg
        return theta1_deg, theta2_deg

    def transform_maps(
        self,
        center_map: Sequence[int],
        corner_map: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        centers = np.asarray(center_map, dtype=int)
        corners = np.asarray(corner_map, dtype=int)
        transformed_centers = np.where(
            centers >= 0, self.center_permutation[np.maximum(centers, 0)], -1
        )
        transformed_corners = np.where(
            corners >= 0, self.corner_permutation[np.maximum(corners, 0)], -1
        )
        return transformed_centers, transformed_corners

    def transform_pose(
        self,
        rvec: np.ndarray,
        tvec: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        transformed_rvec, _ = cv2.Rodrigues(R @ self.matrix.T)
        return transformed_rvec.reshape(3, 1), np.asarray(tvec, dtype=np.float64).reshape(3, 1).copy()


def _rz(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _permutation(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    transformed = points @ matrix.T
    permutation = []
    for point in transformed:
        distances = np.linalg.norm(points - point, axis=1)
        index = int(np.argmin(distances))
        if distances[index] > 1e-9:
            raise RuntimeError("matrix is not a symmetry of the cube point set")
        permutation.append(index)
    return np.asarray(permutation, dtype=int)


def cube_z_symmetry_group() -> tuple[CubeZSymmetry, ...]:
    """返回保持无向 z 活动轴的八个 proper cube rotations。"""
    Rx_pi = np.diag([1.0, -1.0, -1.0])
    result = []
    for quarter_turns in range(4):
        matrix = _rz(quarter_turns * math.pi / 2.0)
        result.append(CubeZSymmetry(
            name=f"C4^{quarter_turns}",
            matrix=matrix,
            center_permutation=_permutation(CENTERS_3D, matrix),
            corner_permutation=_permutation(CORNERS_3D_BASE, matrix),
            swaps_layers=False,
        ))
    for quarter_turns in range(4):
        matrix = _rz(quarter_turns * math.pi / 2.0) @ Rx_pi
        result.append(CubeZSymmetry(
            name=f"C4^{quarter_turns}*Rx2",
            matrix=matrix,
            center_permutation=_permutation(CENTERS_3D, matrix),
            corner_permutation=_permutation(CORNERS_3D_BASE, matrix),
            swaps_layers=True,
        ))
    return tuple(result)


CUBE_Z_SYMMETRIES = cube_z_symmetry_group()


def mapping_orbit_keys(
    center_map: Sequence[int],
    corner_map: Sequence[int],
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    keys = []
    for symmetry in CUBE_Z_SYMMETRIES:
        centers, corners = symmetry.transform_maps(center_map, corner_map)
        keys.append((tuple(centers.tolist()), tuple(corners.tolist())))
    return tuple(keys)


def canonical_mapping_key(
    center_map: Sequence[int],
    corner_map: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return min(mapping_orbit_keys(center_map, corner_map))


def transform_solution(
    solution: CubePnPSolution,
    symmetry: CubeZSymmetry,
) -> CubePnPSolution:
    rvec, tvec = symmetry.transform_pose(solution.rvec, solution.tvec)
    theta1, theta2 = symmetry.transform_thetas(
        solution.theta1_deg, solution.theta2_deg
    )
    return CubePnPSolution(
        theta1_deg=theta1,
        theta2_deg=theta2,
        rvec=rvec,
        tvec=tvec,
        depths=solution.depths.copy(),
        equation_max_abs=solution.equation_max_abs,
        alignment_rms=solution.alignment_rms,
        reprojection_rms_px=solution.reprojection_rms_px,
    )
