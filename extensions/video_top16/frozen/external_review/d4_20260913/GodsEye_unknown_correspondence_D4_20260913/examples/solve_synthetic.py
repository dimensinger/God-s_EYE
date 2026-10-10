"""生成一帧无噪声无身份点集，并运行完整未知对应管线。"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cube_geometry import CENTERS_3D, camera_matrix, get_dynamic_corners  # noqa: E402
from pipeline import solve_unknown_points  # noqa: E402


def main() -> None:
    K = camera_matrix(800, 720)
    rvec = np.array([[0.42], [-0.31], [0.18]])
    tvec = np.array([[0.2], [-0.1], [14.0]])
    theta1, theta2 = 23.0, -11.0
    corner_ids = np.array([0, 2, 5, 7])
    center_id = 2
    projected_corners, _ = cv2.projectPoints(
        get_dynamic_corners("z", theta1, theta2)[corner_ids],
        rvec, tvec, K, None,
    )
    projected_center, _ = cv2.projectPoints(
        CENTERS_3D[[center_id]], rvec, tvec, K, None
    )
    order = np.array([2, 0, 3, 1])
    corners = projected_corners.reshape(4, 2)[order]
    true_assignment = tuple(int(corner_ids[index]) for index in order)
    result = solve_unknown_points(
        corners, K, projected_center.reshape(1, 2), native=None
    )
    true_candidates = [
        candidate for candidate in result.full_pose_candidates
        if candidate.assignment == true_assignment
        and candidate.center_index == center_id
    ]
    if not true_candidates:
        raise RuntimeError("ground-truth identity was not recalled")
    payload = {
        "input_corner_count": len(corners),
        "input_center_count": 1,
        "true_assignment": true_assignment,
        "true_candidate_count": len(true_candidates),
        "diagnostics": result.diagnostics.__dict__,
        "first_true_candidate": {
            "theta1_deg": true_candidates[0].theta1_deg,
            "theta2_deg": true_candidates[0].theta2_deg,
            "rvec": true_candidates[0].rvec.reshape(-1).tolist(),
            "tvec": true_candidates[0].tvec.reshape(-1).tolist(),
        },
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
