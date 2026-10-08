"""无身份四角/中心点集到全部 D4 等价姿态候选的公开入口。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from cube_2x2_projective_template import ProjectiveTemplateBank, solve_projective_template_full
from cube_2x2_unknown_correspondence import (
    FullPoseCandidate,
    QuotientCandidate,
    assignment_orbits,
    build_assignment_system,
    recover_quotient_candidates,
    redundant_equation_roots,
    split_unknown_center_candidates,
)
from cube_pnp_symmetry import canonical_mapping_key


@dataclass(frozen=True)
class PipelineDiagnostics:
    raw_correspondence_count: int
    d4_orbit_count: int
    algebraic_solves: int
    representative_square_root_count: int
    expanded_square_root_count: int
    representative_full_seven_root_count: int
    expanded_full_seven_root_count: int
    quotient_candidate_count: int
    quotient_orbit_count: int
    full_pose_candidate_count: int
    full_pose_orbit_count: int
    elapsed_ms: float
    native: bool


@dataclass(frozen=True)
class UnknownPoseResult:
    quotient_candidates: tuple[QuotientCandidate, ...]
    full_pose_candidates: tuple[FullPoseCandidate, ...]
    diagnostics: PipelineDiagnostics


def native_library_available() -> bool:
    directory = Path(__file__).resolve().parent / "native"
    return (directory / "cube_polish.dll").is_file() or (
        directory / "cube_polish_native.so"
    ).is_file()


def solve_unknown_points(
    corners_2d: np.ndarray,
    K: np.ndarray,
    centers_2d: np.ndarray | None = None,
    *,
    native: bool | None = None,
) -> UnknownPoseResult:
    """求解4个无身份角点及可选1个无身份离轴中心的全部无噪声候选。

    `centers_2d=None` 时只返回二阶商姿态 `(R_bar,t,phi)` 候选；给出一个中心
    后，同时枚举4个离轴中心身份并返回 `(R,t,theta1,theta2)` 候选。
    """
    corners = np.asarray(corners_2d, dtype=np.float64).reshape(-1, 2)
    intrinsic = np.asarray(K, dtype=np.float64).reshape(3, 3)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("corners_2d must contain exactly four finite image points")
    centers = np.empty((0, 2), dtype=np.float64) if centers_2d is None else np.asarray(
        centers_2d, dtype=np.float64
    ).reshape(-1, 2)
    if len(centers) not in (0, 1) or not np.isfinite(centers).all():
        raise ValueError("the validated package accepts zero or one finite center point")
    use_native = native_library_available() if native is None else bool(native)
    bank = ProjectiveTemplateBank()
    orbits = assignment_orbits()
    started = time.perf_counter()
    quotient_candidates = []
    representative_square_roots = 0
    expanded_square_roots = 0
    representative_full_seven_roots = 0
    expanded_full_seven_roots = 0
    for orbit in orbits:
        system = build_assignment_system(corners, orbit.representative, intrinsic)
        solved, _ = solve_projective_template_full(
            system, bank=bank, native=use_native
        )
        feasible = redundant_equation_roots(system, solved.roots)
        representative_square_roots += len(solved.roots)
        expanded_square_roots += len(solved.roots) * len(orbit.members)
        representative_full_seven_roots += len(feasible)
        expanded_full_seven_roots += len(feasible) * len(orbit.members)
        # 每个 D4 成员代表一个原始身份映射；根可无损复用，姿态按成员恢复。
        for assignment in orbit.members:
            quotient_candidates.extend(recover_quotient_candidates(
                corners, assignment, intrinsic, feasible
            ))
    full_candidates = (
        split_unknown_center_candidates(
            quotient_candidates, centers[0], intrinsic
        )
        if len(centers) else []
    )
    quotient_keys = {
        canonical_mapping_key((), candidate.assignment)
        for candidate in quotient_candidates
    }
    full_keys = {
        canonical_mapping_key((candidate.center_index,), candidate.assignment)
        for candidate in full_candidates
    }
    elapsed_ms = 1000.0 * (time.perf_counter() - started)
    diagnostics = PipelineDiagnostics(
        raw_correspondence_count=1632,
        d4_orbit_count=len(orbits),
        algebraic_solves=len(orbits),
        representative_square_root_count=representative_square_roots,
        expanded_square_root_count=expanded_square_roots,
        representative_full_seven_root_count=representative_full_seven_roots,
        expanded_full_seven_root_count=expanded_full_seven_roots,
        quotient_candidate_count=len(quotient_candidates),
        quotient_orbit_count=len(quotient_keys),
        full_pose_candidate_count=len(full_candidates),
        full_pose_orbit_count=len(full_keys),
        elapsed_ms=elapsed_ms,
        native=use_native,
    )
    return UnknownPoseResult(
        quotient_candidates=tuple(quotient_candidates),
        full_pose_candidates=tuple(full_candidates),
        diagnostics=diagnostics,
    )
