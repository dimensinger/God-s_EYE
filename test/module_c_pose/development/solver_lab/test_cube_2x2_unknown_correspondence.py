"""阶段 E：未知四角对应的完整枚举与无损约简回归。"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_2x2_polynomial import ground_truth_variables, quotient_pose  # noqa: E402
from cube_2x2_projective_template import (  # noqa: E402
    ProjectiveTemplateBank,
    solve_projective_template_full,
)
from cube_2x2_unknown_correspondence import (  # noqa: E402
    assignment_orbits,
    build_assignment_system,
    d4_assignment_key,
    distance_polynomial_signature,
    enumerate_cross_layer_assignments,
    recover_quotient_candidates,
    redundant_equation_roots,
    refs_for_assignment,
    split_unknown_center_candidates,
    systems_equal,
)
from cube_pnp_identity_fixtures import generate_identity_fixtures  # noqa: E402
from cube_pnp_prototype import model_points  # noqa: E402


class UnknownCorrespondenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assignments = enumerate_cross_layer_assignments()
        cls.orbits = assignment_orbits(cls.assignments)

    def test_complete_assignment_count(self):
        self.assertEqual(len(self.assignments), 1632)
        self.assertEqual(len(set(self.assignments)), 1632)

    def test_d4_is_free_and_has_204_orbits(self):
        self.assertEqual(len(self.orbits), 204)
        self.assertTrue(all(len(orbit.members) == 8 for orbit in self.orbits))
        self.assertEqual(
            {member for orbit in self.orbits for member in orbit.members},
            set(self.assignments),
        )

    def test_distance_signature_partition_equals_d4(self):
        for orbit in self.orbits:
            signatures = {
                distance_polynomial_signature(member) for member in orbit.members
            }
            self.assertEqual(signatures, {orbit.distance_signature})
        self.assertEqual(
            len({distance_polynomial_signature(item) for item in self.assignments}),
            204,
        )

    def test_orbit_members_build_identical_systems(self):
        points = np.array([
            [113.0, 97.0], [237.0, 181.0],
            [419.0, 266.0], [603.0, 451.0],
        ])
        K = camera_matrix(800, 720)
        for orbit in self.orbits:
            baseline = build_assignment_system(points, orbit.representative, K)
            for member in orbit.members:
                self.assertEqual(d4_assignment_key(member), orbit.representative)
                self.assertTrue(systems_equal(
                    baseline, build_assignment_system(points, member, K)
                ))

    def test_true_root_survives_d4_and_redundant_equation(self):
        fixture = generate_identity_fixtures()[37]
        K = camera_matrix(800, 720)
        projected, _ = cv2.projectPoints(
            model_points(fixture.corner_refs, fixture.theta1_deg, fixture.theta2_deg),
            fixture.rvec, fixture.tvec, K, None,
        )
        order = np.array([2, 0, 3, 1])
        points = projected.reshape(4, 2)[order]
        assignment = tuple(fixture.corner_refs[index].index for index in order)
        canonical = d4_assignment_key(assignment)
        target = ground_truth_variables(
            points, refs_for_assignment(assignment), K,
            quotient_pose(fixture.rvec, fixture.theta1_deg), fixture.tvec,
            fixture.theta1_deg + fixture.theta2_deg,
        )
        bank = ProjectiveTemplateBank()
        system = build_assignment_system(points, assignment, K)
        canonical_system = build_assignment_system(points, canonical, K)
        self.assertTrue(systems_equal(system, canonical_system))
        result, _ = solve_projective_template_full(canonical_system, bank=bank)
        feasible = redundant_equation_roots(canonical_system, result.roots)
        errors = np.linalg.norm(feasible - target, axis=1)
        errors /= 1.0 + np.maximum(
            np.linalg.norm(feasible, axis=1), np.linalg.norm(target)
        )
        self.assertLess(float(np.min(errors)), 1e-7)
        quotient_candidates = recover_quotient_candidates(
            points, assignment, K, feasible
        )
        center, _ = cv2.projectPoints(
            model_points((fixture.center_ref,), fixture.theta1_deg, fixture.theta2_deg),
            fixture.rvec, fixture.tvec, K, None,
        )
        full_candidates = split_unknown_center_candidates(
            quotient_candidates, center.reshape(2), K
        )
        matching = [
            candidate for candidate in full_candidates
            if candidate.center_index == fixture.center_ref.index
        ]
        self.assertTrue(matching)
        self.assertLess(min(
            max(
                abs(candidate.theta1_deg - fixture.theta1_deg),
                abs(candidate.theta2_deg - fixture.theta2_deg),
                float(np.linalg.norm(candidate.tvec - fixture.tvec)),
            )
            for candidate in matching
        ), 1e-4)


if __name__ == "__main__":
    unittest.main()
