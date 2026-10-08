"""独立包的最小可迁移回归。"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cube_geometry import CENTERS_3D, camera_matrix, get_dynamic_corners  # noqa: E402
from cube_2x2_unknown_correspondence import assignment_orbits  # noqa: E402
from pipeline import solve_unknown_points  # noqa: E402


class PipelineTest(unittest.TestCase):
    def test_orbit_inventory(self):
        orbits = assignment_orbits()
        self.assertEqual(len(orbits), 204)
        self.assertTrue(all(len(orbit.members) == 8 for orbit in orbits))

    def test_unknown_identity_truth_is_recalled(self):
        K = camera_matrix(800, 720)
        rvec = np.array([[0.42], [-0.31], [0.18]])
        tvec = np.array([[0.2], [-0.1], [14.0]])
        theta1, theta2 = 23.0, -11.0
        ids = np.array([0, 2, 5, 7])
        order = np.array([2, 0, 3, 1])
        corners, _ = cv2.projectPoints(
            get_dynamic_corners("z", theta1, theta2)[ids], rvec, tvec, K, None
        )
        center, _ = cv2.projectPoints(CENTERS_3D[[2]], rvec, tvec, K, None)
        result = solve_unknown_points(
            corners.reshape(4, 2)[order], K, center.reshape(1, 2), native=False
        )
        assignment = tuple(int(ids[index]) for index in order)
        matching = [
            candidate for candidate in result.full_pose_candidates
            if candidate.assignment == assignment and candidate.center_index == 2
        ]
        self.assertTrue(matching)
        self.assertEqual(result.diagnostics.raw_correspondence_count, 1632)
        self.assertEqual(result.diagnostics.algebraic_solves, 204)
        self.assertEqual(result.diagnostics.full_pose_orbit_count, 1)
        self.assertLess(min(
            max(
                abs(candidate.theta1_deg - theta1),
                abs(candidate.theta2_deg - theta2),
                float(np.linalg.norm(candidate.tvec - tvec)),
            )
            for candidate in matching
        ), 1e-4)


if __name__ == "__main__":
    unittest.main()
