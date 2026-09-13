"""比较不同中心/角点配置对 Cube-PnP 局部可辨识性的影响。"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys
from typing import List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import CENTERS_3D, CORNER_NAMES, camera_matrix, visible_faces  # noqa: E402
from cube_pnp_prototype import (  # noqa: E402
    CubePointRef,
    enumerate_fixed_correspondence_solutions,
    model_points,
    scaled_reprojection_jacobian,
)


COLOR_TO_FACE = {"G": "F", "B": "B", "R": "R", "O": "L", "W": "U", "Y": "D"}
CORNER_ADJACENT_FACES = {
    name: tuple(COLOR_TO_FACE[color] for color in name.split("_"))
    for name in CORNER_NAMES
}


def compose_rvec(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    Rx, _ = cv2.Rodrigues(np.array([math.radians(rx_deg), 0.0, 0.0]))
    Ry, _ = cv2.Rodrigues(np.array([0.0, math.radians(ry_deg), 0.0]))
    Rz, _ = cv2.Rodrigues(np.array([0.0, 0.0, math.radians(rz_deg)]))
    rvec, _ = cv2.Rodrigues(Rz @ Ry @ Rx)
    return rvec.reshape(3, 1)


def visible_point_refs(rvec: np.ndarray) -> tuple[List[CubePointRef], List[CubePointRef]]:
    R, _ = cv2.Rodrigues(rvec)
    center_ids = np.where((CENTERS_3D @ R.T)[:, 2] < -1e-6)[0]
    faces = visible_faces(rvec)
    centers = [CubePointRef("center", int(i)) for i in center_ids]
    corners = [
        CubePointRef("corner", i)
        for i, name in enumerate(CORNER_NAMES)
        if any(face in faces for face in CORNER_ADJACENT_FACES[name])
    ]
    return centers, corners


def describe(refs: List[CubePointRef]) -> str:
    prefix = {"center": "M", "corner": "V"}
    return ",".join(f"{prefix[r.kind]}{r.index}" for r in refs)


def rotation_error_deg(rvec_a: np.ndarray, rvec_b: np.ndarray) -> float:
    Ra, _ = cv2.Rodrigues(rvec_a)
    Rb, _ = cv2.Rodrigues(rvec_b)
    delta = Ra @ Rb.T
    cosine = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def main() -> None:
    K = camera_matrix(1920, 1080)
    rvec = compose_rvec(-52.0, -31.0, 8.0)
    tvec = np.array([[0.4], [-0.3], [14.0]])
    theta1, theta2 = 22.0, -15.0
    centers, corners = visible_point_refs(rvec)

    axis_centers = [r for r in centers if r.index in (0, 1)]
    off_axis_centers = [r for r in centers if r.index not in (0, 1)]
    top_corners = [r for r in corners if CORNER_NAMES[r.index].endswith("_W")]
    bottom_corners = [r for r in corners if CORNER_NAMES[r.index].endswith("_Y")]

    configurations = [
        ("centers_only", centers),
        ("top_layer_only", top_corners),
        ("all_corners", corners),
        ("corners+axis_center", corners + axis_centers[:1]),
        ("corners+offaxis_center", corners + off_axis_centers[:1]),
        ("all_visible", centers + corners),
    ]

    print("configuration             n  rank  sigma_min       condition")
    print("-" * 68)
    reports = {}
    for label, refs in configurations:
        if len(refs) < 4:
            continue
        report = scaled_reprojection_jacobian(
            refs, K, rvec, tvec, theta1, theta2
        )
        reports[label] = report
        print(
            f"{label:<25} {len(refs):>2}  {report.rank:>4}  "
            f"{report.singular_values[-1]:>12.4e}  {report.condition_number:>14.4e}"
        )

    if reports["all_corners"].rank >= 8:
        raise SystemExit("expected pure outer corners to be rank deficient")
    if reports["corners+offaxis_center"].rank != 8:
        raise SystemExit("expected an off-axis static center to restore full local rank")
    if reports["all_visible"].rank != 8:
        raise SystemExit("expected all visible points to have full local rank")

    # 在可见点中寻找局部满秩的四点最小配置，并显示条件最好的一组。
    full_rank_quartets = []
    for subset in itertools.combinations(centers + corners, 4):
        refs = list(subset)
        report = scaled_reprojection_jacobian(
            refs, K, rvec, tvec, theta1, theta2
        )
        if report.rank == 8:
            full_rank_quartets.append((report.singular_values[-1], refs, report))
    full_rank_quartets.sort(key=lambda item: item[0], reverse=True)

    print(f"\nfull-rank visible quartets: {len(full_rank_quartets)}")
    if not full_rank_quartets:
        raise SystemExit("no locally identifiable four-point configuration found")
    sigma_min, refs, report = full_rank_quartets[0]
    print(f"best quartet: {describe(refs)}")
    print(f"singular values: {np.array2string(report.singular_values, precision=4)}")
    print(f"weakest direction: {np.array2string(report.weakest_direction, precision=4)}")

    # 直接验证这组局部满秩四点的数值实根集合中包含真值。
    points_3d = model_points(refs, theta1, theta2)
    points_2d, _ = cv2.projectPoints(points_3d, rvec, tvec, K, None)
    roots = enumerate_fixed_correspondence_solutions(
        points_2d.reshape(-1, 2), refs, K
    )
    root_errors = [
        (
            rotation_error_deg(root.rvec, rvec),
            float(np.linalg.norm(root.tvec - tvec)),
            max(abs(root.theta1_deg - theta1), abs(root.theta2_deg - theta2)),
        )
        for root in roots
    ]
    recalled = any(r < 1e-3 and t < 1e-4 and th < 1e-3 for r, t, th in root_errors)
    print(f"quartet roots: {len(roots)}, GT recalled: {recalled}")
    if not recalled:
        raise SystemExit("best full-rank quartet did not recall GT")


if __name__ == "__main__":
    main()
