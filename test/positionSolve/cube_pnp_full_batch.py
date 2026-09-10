"""原二角四点系统的单进程批量全根研究后端。"""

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

from cube_pnp_all_roots import AllRootsReport, HomotopyStats, _distinct_roots
from cube_pnp_polynomial import QuadraticPolynomialSystem, image_bearings
from cube_pnp_prototype import (
    CubePnPSolution,
    CubePointRef,
    _recover_pose,
    _reprojection_rms,
    model_points,
)


@dataclass(frozen=True)
class FullBatchStats:
    elapsed_seconds: float
    homotopy: HomotopyStats


def _parse_output(
    output: str, count: int
) -> tuple[list[FullBatchStats], list[list[np.ndarray]]]:
    stats: list[FullBatchStats | None] = [None] * count
    roots: list[list[np.ndarray]] = [[] for _ in range(count)]
    for line in output.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "CUBE_PNP_BATCH_CASE":
            index = int(fields[1]) - 1
            stats[index] = FullBatchStats(
                elapsed_seconds=float(fields[2]),
                homotopy=HomotopyStats(
                    paths_tracked=int(fields[3]),
                    paths_failed=int(fields[4]),
                    paths_at_infinity=int(fields[5]),
                    singular_roots=int(fields[6]),
                    nonsingular_roots=int(fields[7]),
                    reported_roots=int(fields[8]),
                ),
            )
        elif fields[0] == "CUBE_PNP_BATCH_ROOT":
            index = int(fields[1]) - 1
            values = np.asarray([float(v) for v in fields[2:]], dtype=np.float64)
            if values.size != 16:
                raise RuntimeError(f"invalid full root record: {line}")
            roots[index].append(values[0::2] + 1j * values[1::2])
    if any(item is None for item in stats):
        raise RuntimeError("full batch backend omitted one or more cases")
    typed = [item for item in stats if item is not None]
    for item, case_roots in zip(typed, roots):
        if item.homotopy.reported_roots != len(case_roots):
            raise RuntimeError("full batch root count does not match output")
    return typed, roots


def _recover_report(
    system: QuadraticPolynomialSystem,
    pixels: np.ndarray,
    refs: Sequence[CubePointRef],
    K: np.ndarray,
    stats: FullBatchStats,
    roots: Sequence[np.ndarray],
) -> AllRootsReport:
    pixels = np.asarray(pixels, dtype=np.float64).reshape(4, 2)
    distinct = _distinct_roots(roots)
    real_roots = [
        root.real for root in distinct
        if float(np.max(np.abs(root.imag))) <= 1e-8
        and float(np.max(np.abs(system.evaluate(root.real)))) <= 1e-8
    ]
    positive = [root for root in real_roots if np.all(root[:4] > 0.0)]
    bearings = image_bearings(pixels, K)
    physical = []
    for root in positive:
        theta1 = math.degrees(math.atan2(float(root[5]), float(root[4])))
        theta2 = math.degrees(math.atan2(float(root[7]), float(root[6])))
        if not (-45.0 - 1e-8 <= theta1 <= 45.0 + 1e-8):
            continue
        if not (-45.0 - 1e-8 <= theta2 <= 45.0 + 1e-8):
            continue
        objects = model_points(refs, theta1, theta2)
        camera_points = root[:4, None] * bearings
        rvec, tvec, alignment = _recover_pose(objects, camera_points)
        if alignment > 1e-7:
            continue
        rotation, _ = cv2.Rodrigues(rvec)
        if np.any((objects @ rotation.T + tvec.reshape(1, 3))[:, 2] <= 0.0):
            continue
        reprojection = _reprojection_rms(objects, pixels, rvec, tvec, K)
        if reprojection > 1e-4:
            continue
        physical.append(CubePnPSolution(
            theta1_deg=theta1,
            theta2_deg=theta2,
            rvec=rvec,
            tvec=tvec,
            depths=root[:4].copy(),
            equation_max_abs=float(np.max(np.abs(system.evaluate(root)))),
            alignment_rms=alignment,
            reprojection_rms_px=reprojection,
        ))
    return AllRootsReport(
        stats=stats.homotopy,
        complex_roots=list(roots),
        distinct_complex_roots=distinct,
        real_roots=real_roots,
        positive_depth_roots=positive,
        physical_solutions=physical,
        backend_output="batch backend",
        backend_attempts=1,
    )


def solve_all_full_roots_batch(
    systems: Sequence[QuadraticPolynomialSystem],
    pixels: Sequence[np.ndarray],
    refs: Sequence[Sequence[CubePointRef]],
    K: np.ndarray,
    *,
    julia_bin: str | Path,
    julia_project: str | Path,
    julia_depot: str | Path,
    timeout_seconds: float = 600.0,
) -> tuple[list[AllRootsReport], list[FullBatchStats]]:
    if not (len(systems) == len(pixels) == len(refs)):
        raise ValueError("systems, pixels and refs must have equal lengths")
    script = Path(__file__).with_name("cube_pnp_all_roots_batch.jl")
    with tempfile.TemporaryDirectory(prefix="cube_pnp_full_batch_") as tmp:
        paths = []
        for index, system in enumerate(systems):
            path = Path(tmp) / f"case_{index:05d}.txt"
            system.write_sparse_text(path)
            paths.append(path)
        env = os.environ.copy()
        env["JULIA_DEPOT_PATH"] = str(julia_depot)
        completed = subprocess.run(
            [str(julia_bin), f"--project={julia_project}", str(script),
             *(str(path) for path in paths)],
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
                f"full batch backend failed with {completed.returncode}:\n{completed.stdout}"
            )
    batch_stats, roots = _parse_output(completed.stdout, len(systems))
    reports = [
        _recover_report(system, item_pixels, item_refs, K, item_stats, item_roots)
        for system, item_pixels, item_refs, item_stats, item_roots in zip(
            systems, pixels, refs, batch_stats, roots
        )
    ]
    return reports, batch_stats
