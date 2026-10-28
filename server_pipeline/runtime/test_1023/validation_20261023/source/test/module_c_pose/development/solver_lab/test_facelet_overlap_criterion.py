"""facelet验收判据的独立几何与反作弊回归。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from facelet_overlap_criterion import (BASE_POSITIONS, FaceletOverlapCriterion,
    OverlapConfig, cube_facelet_permutations, facelet_geometry, polygon_overlap)
from benchmark_cube_pnp_noisy_candidates import fixture
from cube_pnp_symmetry import CUBE_Z_SYMMETRIES
from cube_pnp_noisy_candidates import project_with_jacobian
from core.shared import (facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
                         project_facelet_polygon)


class FaceletOverlapTest(unittest.TestCase):
    def setUp(self):
        self.case = fixture(125)
        self.p = self.case['parameters'].copy()
        self.K = self.case['K']

    def criterion(self, p=None, assignment=None, center='default', config=OverlapConfig()):
        return FaceletOverlapCriterion(self.p if p is None else p,
            self.case['assignment'] if assignment is None else assignment,
            self.case['center'] if center == 'default' else center, self.K, config)

    def test_analytic_polygon_overlap_and_oversize_penalty(self):
        square = np.array([[0.,0.],[1,0],[1,1],[0,1]])
        self.assertAlmostEqual(polygon_overlap(square, square)[0], 1.)
        self.assertEqual(polygon_overlap(square+2, square)[0], 0.)
        self.assertAlmostEqual(polygon_overlap(square+[.2, 0], square)[0], 2/3, places=6)
        iou, coverage = polygon_overlap((square-.5)*2+.5, square)
        self.assertAlmostEqual(iou, .25)
        self.assertAlmostEqual(coverage, 1.)

    def test_rotated_square_uses_polygon_not_bounding_box(self):
        square = np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
        rotation = np.array([[1.,-1.],[1.,1.]])/np.sqrt(2)
        self.assertAlmostEqual(polygon_overlap(square @ rotation.T, square)[0], 1/np.sqrt(2), places=6)

    def test_overlap_invariant_to_pixel_units_and_origin(self):
        a = np.array([[0.,0.],[2,0],[2,1],[0,1]])
        b = a+[.15,.2]
        expected = polygon_overlap(a, b)
        np.testing.assert_allclose(polygon_overlap(a*20+100000,b*20+100000), expected, atol=1e-10)

    def test_projection_matches_shared_model_roi_when_half_side_matches(self):
        theta = np.rad2deg(self.p[6:])
        centers = facelet_positions_with_morphology('z', *theta)
        uv = facelet_uv_axes_with_morphology('z', *theta)
        expected = np.array([project_facelet_polygon(c, u, v, self.p[:3], self.p[3:6], self.K)
                             for c, (u, v) in zip(centers, uv)])
        np.testing.assert_allclose(facelet_geometry(self.p, self.K, .45)['polygons'], expected, atol=1e-10)

    def test_closed_cube_front_surfaces_not_self_occluded(self):
        p = self.p.copy(); p[6:] = 0
        criterion = self.criterion(p=p)
        front = criterion.geometry['facing'] > 0
        np.testing.assert_array_equal(criterion.visibility[front], np.ones(np.sum(front)))

    def test_strict_threshold_not_greater_equal(self):
        self.assertFalse(self.criterion(config=OverlapConfig(threshold=1.)).evaluate(self.p)['passed'])

    def test_local_jacobian_rank_loss_alone_cannot_exclude_faces(self):
        baseline = self.criterion()
        def rank_lost(*args, **kwargs):
            pixels, jac = project_with_jacobian(*args, **kwargs)
            jac[:, 6] = 0
            return pixels, jac
        with patch('facelet_overlap_criterion.project_with_jacobian', side_effect=rank_lost):
            conservative = self.criterion()
        np.testing.assert_array_equal(conservative.eligible, baseline.eligible)

    def test_twisted_self_overlap_all_eligible(self):
        criterion = self.criterion()
        self.assertGreaterEqual(len(criterion.eligible), 9)
        result = criterion.evaluate(self.p)
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['min_iou'], 1., places=5)

    def test_all_benchmark_truths_and_near_identical_polygons(self):
        for index in range(120, 144):
            case = fixture(index)
            criterion = FaceletOverlapCriterion(case['parameters'], case['assignment'], case['center'], case['K'])
            self.assertEqual(criterion.evaluate(case['parameters'])['min_iou'], 1.)
            for p in criterion.geometry['polygons'][criterion.eligible]:
                self.assertGreater(polygon_overlap(p+1e-7, p)[0], .99999)
                self.assertAlmostEqual(polygon_overlap(p[::-1], p)[0], 1., places=10)

    def test_24_permutations_are_bijections(self):
        perms = cube_facelet_permutations()
        self.assertEqual(perms.shape, (24, 54))
        self.assertEqual(len({tuple(p) for p in perms}), 24)
        for p in perms: np.testing.assert_array_equal(np.sort(p), np.arange(54))

    def test_closed_cube_accepts_different_axis(self):
        p = self.p.copy(); p[6:] = 0
        criterion = self.criterion(p=p)
        Q = cv2.Rodrigues(np.array([np.pi/2, 0., 0.]))[0]
        different = p.copy()
        different[:3] = cv2.Rodrigues(cv2.Rodrigues(p[:3])[0] @ Q)[0].ravel()
        axis_dot = abs(cv2.Rodrigues(p[:3])[0][:,2] @ cv2.Rodrigues(different[:3])[0][:,2])
        self.assertLess(axis_dot, 1e-10)
        self.assertTrue(criterion.evaluate(different)['passed'])

    def test_twisted_d4_relabeling_is_exact(self):
        criterion = self.criterion()
        for symmetry in CUBE_Z_SYMMETRIES:
            p = self.p.copy()
            p[:3] = symmetry.transform_pose(p[:3], p[3:6])[0].ravel()
            p[6:] = np.deg2rad(symmetry.transform_thetas(*np.rad2deg(p[6:])))
            self.assertTrue(criterion.evaluate(p)['passed'])

    def test_missing_lower_layer_is_excluded_before_scoring(self):
        criterion = self.criterion(assignment=(0, 1, 2, 3))
        lower = BASE_POSITIONS[:,2] < -.5
        self.assertTrue(np.all(criterion.null_motion[lower] > 1e-4))
        self.assertFalse(np.any(lower[criterion.eligible]))
        p = self.p.copy(); p[7] = .7
        self.assertTrue(criterion.evaluate(p)['passed'])

    def test_no_center_excludes_middle_not_observed_outer_layers(self):
        criterion = self.criterion(center=None)
        outer = abs(BASE_POSITIONS[:,2]) > .5
        self.assertTrue(np.all(criterion.null_motion[outer] < 1e-4))
        self.assertTrue(np.all(criterion.null_motion[~outer] > 1e-4))
        self.assertTrue(np.all(outer[criterion.eligible]))
        self.assertGreater(len(criterion.eligible), 0)

    def test_wrong_pose_is_not_excused_by_own_visibility(self):
        criterion = self.criterion()
        ids = criterion.eligible.copy()
        p = self.p.copy(); p[3] += 10
        self.assertFalse(criterion.evaluate(p)['passed'])
        np.testing.assert_array_equal(criterion.eligible, ids)

    def test_no_eligible_facelets_is_not_a_pass(self):
        criterion = self.criterion(config=OverlapConfig(max_incidence_deg=0.))
        self.assertEqual(criterion.evaluate(self.p)['status'], 'not_evaluable')
        self.assertFalse(criterion.evaluate(self.p)['passed'])

    def test_arbitrary_per_facelet_matching_and_mean_cannot_hide_error(self):
        criterion = self.criterion()
        geometry = facelet_geometry(self.p, self.K)
        geometry['polygons'] = geometry['polygons'].copy()
        # 只把一个本该可评估的块移出图像；其余块仍完美匹配。
        geometry['polygons'][criterion.eligible[0]] += 10000
        with patch('facelet_overlap_criterion.facelet_geometry', return_value=geometry):
            result = criterion.evaluate(self.p)
        self.assertFalse(result['passed'])
        self.assertGreater(result['mean_iou'], .7)
        self.assertEqual(result['min_iou'], 0.)


if __name__ == '__main__':
    unittest.main()
