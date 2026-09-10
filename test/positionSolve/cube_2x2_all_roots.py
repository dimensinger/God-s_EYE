"""一角度四角点系统的批量同伦全根参考后端。"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Sequence

import cv2
import numpy as np

from cube_2x2_polynomial import quotient_corner_points
from cube_pnp_polynomial import QuadraticPolynomialSystem, image_bearings
from cube_pnp_prototype import CubePointRef, _recover_pose, _reprojection_rms


@dataclass(frozen=True)
class QuotientHomotopyStats:
    elapsed_seconds: float
    paths_tracked: int
    paths_failed: int
    paths_at_infinity: int
    singular_roots: int
    nonsingular_roots: int
    reported_roots: int


@dataclass(frozen=True)
class QuotientPoseSolution:
    phi_deg: float
    quotient_rvec: np.ndarray
    tvec: np.ndarray
    depths: np.ndarray
    equation_max_abs: float
    alignment_rms: float
    reprojection_rms_px: float


@dataclass
class QuotientAllRootsReport:
    stats: QuotientHomotopyStats
    complex_roots: list[np.ndarray]
    real_roots: list[np.ndarray]
    positive_depth_roots: list[np.ndarray]
    physical_solutions: list[QuotientPoseSolution]
    postprocess_seconds: float = 0.0


def _parse_batch_output(
    output: str, case_count: int
) -> tuple[list[QuotientHomotopyStats], list[list[np.ndarray]]]:
    stats: list[QuotientHomotopyStats | None] = [None] * case_count
    roots: list[list[np.ndarray]] = [[] for _ in range(case_count)]
    for line in output.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "CUBE_2X2_CASE":
            index = int(fields[1]) - 1
            stats[index] = QuotientHomotopyStats(
                elapsed_seconds=float(fields[2]),
                paths_tracked=int(fields[3]),
                paths_failed=int(fields[4]),
                paths_at_infinity=int(fields[5]),
                singular_roots=int(fields[6]),
                nonsingular_roots=int(fields[7]),
                reported_roots=int(fields[8]),
            )
        elif fields[0] == "CUBE_2X2_ROOT":
            index = int(fields[1]) - 1
            values = np.asarray([float(v) for v in fields[2:]], dtype=np.float64)
            if values.size != 12:
                raise RuntimeError(f"invalid quotient root record: {line}")
            roots[index].append(values[0::2] + 1j * values[1::2])
    if any(item is None for item in stats):
        raise RuntimeError("quotient homotopy backend omitted one or more cases")
    typed_stats = [item for item in stats if item is not None]
    for item, case_roots in zip(typed_stats, roots):
        if item.reported_roots != len(case_roots):
            raise RuntimeError("quotient homotopy root count does not match output")
    return typed_stats, roots


def _distinct_roots(roots: Sequence[np.ndarray], tol: float = 1e-7) -> list[np.ndarray]:
    distinct: list[np.ndarray] = []
    for root in roots:
        if not any(
            np.linalg.norm(root - old)
            <= tol * (1.0 + max(np.linalg.norm(root), np.linalg.norm(old)))
            for old in distinct
        ):
            distinct.append(root)
    return distinct


def _recover_report(
    system: QuadraticPolynomialSystem,
    image_points: np.ndarray,
    refs: Sequence[CubePointRef],
    K: np.ndarray,
    stats: QuotientHomotopyStats,
    roots: Sequence[np.ndarray],
    *,
    imaginary_tol: float,
    equation_tol: float,
    alignment_tol: float,
    reprojection_tol_px: float,
) -> QuotientAllRootsReport:
    image_points = np.asarray(image_points, dtype=np.float64).reshape(4, 2)
    bearings = image_bearings(image_points, K)
    complex_roots = _distinct_roots(roots)
    real_roots = [
        root.real for root in complex_roots
        if float(np.max(np.abs(root.imag))) <= imaginary_tol
        and float(np.max(np.abs(system.evaluate(root.real)))) <= equation_tol
    ]
    positive_roots = [root for root in real_roots if np.all(root[:4] > 0.0)]
    physical: list[QuotientPoseSolution] = []
    for root in positive_roots:
        phi = math.degrees(math.atan2(float(root[5]), float(root[4])))
        if not -90.0 - 1e-8 <= phi <= 90.0 + 1e-8:
            continue
        object_points = quotient_corner_points(refs, phi)
        camera_points = root[:4, None] * bearings
        rvec, tvec, alignment_rms = _recover_pose(object_points, camera_points)
        if alignment_rms > alignment_tol:
            continue
        rotation, _ = cv2.Rodrigues(rvec)
        depths_z = (object_points @ rotation.T + tvec.reshape(1, 3))[:, 2]
        if np.any(depths_z <= 0.0):
            continue
        reprojection_rms = _reprojection_rms(
            object_points, image_points, rvec, tvec, K
        )
        if reprojection_rms > reprojection_tol_px:
            continue
        physical.append(QuotientPoseSolution(
            phi_deg=phi,
            quotient_rvec=rvec,
            tvec=tvec,
            depths=root[:4].copy(),
            equation_max_abs=float(np.max(np.abs(system.evaluate(root)))),
            alignment_rms=alignment_rms,
            reprojection_rms_px=reprojection_rms,
        ))
    return QuotientAllRootsReport(
        stats=stats,
        complex_roots=complex_roots,
        real_roots=real_roots,
        positive_depth_roots=positive_roots,
        physical_solutions=physical,
    )


def solve_all_quotient_roots_batch(
    systems: Sequence[QuadraticPolynomialSystem],
    image_points: Sequence[np.ndarray],
    refs: Sequence[Sequence[CubePointRef]],
    K: np.ndarray,
    *,
    julia_bin: str | Path,
    julia_project: str | Path,
    julia_depot: str | Path,
    imaginary_tol: float = 1e-8,
    equation_tol: float = 1e-7,
    alignment_tol: float = 1e-7,
    reprojection_tol_px: float = 1e-4,
    timeout_seconds: float = 300.0,
) -> list[QuotientAllRootsReport]:
    """在一个 Julia 进程内批量追踪多个固定对应商系统。"""
    if not (len(systems) == len(image_points) == len(refs)):
        raise ValueError("systems, image_points and refs must have equal lengths")
    if any(len(item) != 4 for item in refs):
        raise ValueError("each quotient system requires four corner correspondences")
    script = Path(__file__).with_name("cube_2x2_all_roots.jl")
    with tempfile.TemporaryDirectory(prefix="cube_2x2_all_roots_") as tmp:
        paths = []
        for index, system in enumerate(systems):
            path = Path(tmp) / f"case_{index:05d}.txt"
            system.write_sparse_text(path)
            paths.append(path)
        env = os.environ.copy()
        env["JULIA_DEPOT_PATH"] = str(julia_depot)
        completed = subprocess.run(
            [
                str(julia_bin),
                f"--project={julia_project}",
                str(script),
                *(str(path) for path in paths),
            ],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_seconds,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"quotient homotopy backend failed with {completed.returncode}:\n"
                f"{completed.stdout}"
            )
    stats, roots = _parse_batch_output(completed.stdout, len(systems))
    reports = []
    for system, points, item_refs, item_stats, item_roots in zip(
        systems, image_points, refs, stats, roots
    ):
        started = time.perf_counter()
        report = _recover_report(
            system, points, item_refs, K, item_stats, item_roots,
            imaginary_tol=imaginary_tol,
            equation_tol=equation_tol,
            alignment_tol=alignment_tol,
            reprojection_tol_px=reprojection_tol_px,
        )
        report.postprocess_seconds = time.perf_counter() - started
        reports.append(report)
    return reports
