"""含噪研究接口：解析导数、不可观测自由度与实根消失样例回归。"""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from core.shared import camera_matrix
from cube_pnp_noisy_candidates import (
    angle_observability, axis_observability, all_quartet_representatives, project_with_jacobian,
    solve_noisy_candidates,
)


class NoisyCandidatesTest(unittest.TestCase):
    def setUp(self):
        self.K = camera_matrix(800, 720)
        self.assignment = (0, 2, 5, 7)
        self.parameters = np.r_[.42, -.31, .18, .35, -.22, 13.5, np.deg2rad([23., -14.])]

    def test_jacobian_matches_finite_difference(self):
        _, jac = project_with_jacobian(self.parameters, self.assignment, self.K, 3)
        numeric = np.column_stack([
            (project_with_jacobian(self.parameters + delta, self.assignment, self.K, 3)[0] -
             project_with_jacobian(self.parameters - delta, self.assignment, self.K, 3)[0]).ravel() / 2e-6
            for delta in np.eye(8) * 1e-6])
        np.testing.assert_allclose(jac, numeric, atol=1e-6, rtol=1e-6)

    def test_missing_layer_does_not_change_any_observation(self):
        assignment = (0, 1, 2, 3)
        reference = project_with_jacobian(self.parameters, assignment, self.K, 3)[0]
        changed = self.parameters.copy()
        changed[7] = .7
        np.testing.assert_allclose(reference, project_with_jacobian(changed, assignment, self.K, 3)[0])
        report = angle_observability(changed, assignment, self.K, 3, 1.)
        self.assertEqual(report['absent_layers'], [False, True])
        self.assertEqual(report['status'][1], 'unobserved')

    def test_no_anchor_gauge_is_exact_and_reported(self):
        delta = .17
        changed = self.parameters.copy()
        c, s = np.cos(delta), np.sin(delta)
        rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        changed[:3] = cv2.Rodrigues(cv2.Rodrigues(changed[:3])[0] @ rz)[0].ravel()
        changed[6] += delta
        changed[7] -= delta
        for center in (None, 0):
            before = project_with_jacobian(self.parameters, self.assignment, self.K, center)[0]
            after = project_with_jacobian(changed, self.assignment, self.K, center)[0]
            np.testing.assert_allclose(before, after, atol=1e-10)
            report = angle_observability(self.parameters, self.assignment, self.K, center, 1.)
            self.assertTrue(report['coupled_sum_only'])
            self.assertEqual(report['individual_identifiable'], [False, False])
            axis_report = axis_observability(self.parameters, self.assignment, self.K, center, 1.)
            self.assertTrue(axis_report['axis_locally_identifiable'])
            self.assertLess(axis_report['axis_linearized_std_deg'], 5.)

    def test_same_layer_hypotheses_are_included(self):
        self.assertEqual(len(all_quartet_representatives()), 210)
        self.assertEqual(sum(all(i < 4 for i in a) for a in all_quartet_representatives()), 6)

    def test_axis_sensitivity_scales_with_noise_not_gauge(self):
        a = axis_observability(self.parameters, self.assignment, self.K, 3, 1.)
        b = axis_observability(self.parameters, self.assignment, self.K, 3, 2.)
        self.assertAlmostEqual(b['axis_linearized_std_deg'], 2*a['axis_linearized_std_deg'])
        self.assertAlmostEqual(a['axis_sensitivity_deg_per_px'], b['axis_sensitivity_deg_per_px'])
        self.assertAlmostEqual(a['axis_local_sigma_budget_10deg_3std_px'] *
                               a['axis_sensitivity_deg_per_px'] * 3, 10.)

    def test_missing_layer_keeps_identifiable_angle_uncertainty(self):
        report = angle_observability(self.parameters, (0, 1, 2, 3), self.K, 3, 1.)
        self.assertEqual(report['individual_identifiable'], [True, False])
        self.assertIsNotNone(report['linearized_std_deg'][0])
        self.assertIsNone(report['linearized_std_deg'][1])

    def test_invalid_noise_is_rejected(self):
        with self.assertRaises(ValueError):
            solve_noisy_candidates(np.zeros((4, 2)), [], self.K, -1.)

    def test_closed_cube_discrete_axis_ambiguity_is_reported(self):
        from benchmark_cube_pnp_noisy_candidates import prepare_observation
        case, _, noisy, sigma, _ = prepare_observation(120, 11, .002)
        candidates, stats = solve_noisy_candidates(noisy[:4], noisy[4:], case['K'], sigma)
        self.assertTrue(candidates)
        self.assertTrue(stats['axis_ambiguous'])
        self.assertEqual(stats['axis_status'], 'multiple_axes_feasible')
        self.assertFalse(stats['candidate_set_complete'])

    def test_one_layer_small_angle_region_remains_feasible(self):
        from benchmark_cube_pnp_noisy_candidates import prepare_observation
        case, _, noisy, sigma, _ = prepare_observation(120, 11, .008, 'top_only')
        candidates, _ = solve_noisy_candidates(noisy[:4], noisy[4:], case['K'], sigma,
                                                assignments=[case['assignment']],
                                                center_indices=[case['center']])
        self.assertTrue(any(abs(c.theta_deg[0]) <= 8+1e-6 for c in candidates))
        self.assertTrue(all(c.reported_theta_deg[1] is None for c in candidates))

    def test_recover_after_real_branch_collision(self):
        observed = project_with_jacobian(self.parameters, self.assignment, self.K, 3)[0]
        rng = np.random.default_rng(3)
        direction = rng.normal(size=(4, 2))
        direction /= np.sqrt(np.mean(direction**2))
        sigma = 6.774124927326692
        observed[:4] += sigma * direction
        candidates, _ = solve_noisy_candidates(observed[:4], observed[4:], self.K, sigma,
                                                assignments=[self.assignment])
        matching = [c for c in candidates if c.center_index == 3]
        self.assertTrue(matching)
        self.assertLess(min(np.max(abs(c.theta_deg - [23., -14.])) for c in matching), 3.)


if __name__ == '__main__':
    unittest.main()
