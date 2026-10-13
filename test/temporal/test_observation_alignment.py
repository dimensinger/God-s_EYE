"""Portable regression tests for model-body -> engine observation alignment.

The oracle below uses independent outside-view integer cubie geometry and pairs
positions with sticker normals. It does not import BASE_POSITIONS, the production
rotation enumerator, external validators, image caches, or a solver. The fixed
nonuniform fixture is synthetic and is unrelated to any evaluation video.
"""
from itertools import permutations, product
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

from core.temporal.beam_core.observation_alignment import (
    align_body_colors,
    body_to_engine_permutation,
)
from core.temporal.beam_core.solver import load_observation

FACES = 'URFDLB'
COLOR_BY_FACE = dict(zip(FACES, (0, 4, 2, 1, 5, 3)))
# A fixed synthetic nonuniform legal cube fixture in outside-view URFDLB order.
SYNTHETIC = np.array([COLOR_BY_FACE[c] for c in
    'BRRDUURDDLBBLRDDLLFFFDFFUUBFFRBDBFFBURUULLDRLUULBBLDRR'], dtype=np.uint8)

# Independent coordinates: +X=R, +Y=U, +Z=F. Rows/columns as viewed from outside.
NORMAL = {'U': (0, 1, 0), 'R': (1, 0, 0), 'F': (0, 0, 1),
          'D': (0, -1, 0), 'L': (-1, 0, 0), 'B': (0, 0, -1)}
RIGHT = {'U': (1, 0, 0), 'R': (0, 0, -1), 'F': (1, 0, 0),
         'D': (1, 0, 0), 'L': (0, 0, 1), 'B': (-1, 0, 0)}
DOWN = {'U': (0, 0, 1), 'R': (0, -1, 0), 'F': (0, -1, 0),
        'D': (0, 0, -1), 'L': (0, -1, 0), 'B': (0, -1, 0)}
ENGINE_GEOMETRY = tuple(
    (tuple(NORMAL[f][k] + (c - 1) * RIGHT[f][k] + (r - 1) * DOWN[f][k]
           for k in range(3)), NORMAL[f])
    for f in FACES for r in range(3) for c in range(3)
)
ENGINE_INDEX = {pair: i for i, pair in enumerate(ENGINE_GEOMETRY)}


def reference_rotations():
    """Exact determinant via permutation parity; no production enumeration."""
    result = []
    for axes in permutations(range(3)):
        parity = (-1) ** sum(axes[i] > axes[j] for i in range(3) for j in range(i + 1, 3))
        for signs in product((-1, 1), repeat=3):
            if parity * signs[0] * signs[1] * signs[2] == 1:
                result.append(tuple(tuple(signs[i] if j == axes[i] else 0
                                          for j in range(3)) for i in range(3)))
    return result


def reference_permutation(sigma):
    """Body source -> engine destination using integer positions AND normals.

    Body coordinate conventions are stated explicitly, independently of the
    production float geometry. In this frame +X=F,+Y=R,+Z=U; body D row0 is B.
    """
    def mv(v):
        return tuple(sum(int(sigma[i][j]) * v[j] for j in range(3)) for i in range(3))
    result = []
    for face in FACES:
        for r in range(3):
            for c in range(3):
                body_position, body_normal = {
                    'U': ((r - 1, c - 1, 1), (0, 0, 1)),
                    'R': ((1 - c, 1, 1 - r), (0, 1, 0)),
                    'F': ((1, c - 1, 1 - r), (1, 0, 0)),
                    'D': ((r - 1, c - 1, -1), (0, 0, -1)),
                    'L': ((c - 1, -1, 1 - r), (0, -1, 0)),
                    'B': ((-1, 1 - c, 1 - r), (-1, 0, 0)),
                }[face]
                p, n = mv(body_position), mv(body_normal)
                # Convert physical body-axis names to the independent axes.
                result.append(ENGINE_INDEX[(p[1], p[2], p[0]), (n[1], n[2], n[0])])
    return np.array(result, dtype=int)


class ObservationAlignmentTests(unittest.TestCase):
    def test_identity_applies_D_row_conversion_exactly_once(self):
        expected = list(range(27)) + [33, 34, 35, 30, 31, 32, 27, 28, 29] + list(range(36, 54))
        self.assertEqual(body_to_engine_permutation(np.eye(3)).tolist(), expected)

    def test_cyclic_axis_rotation_has_explicit_sticker_anchors(self):
        sigma = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        permutation = body_to_engine_permutation(sigma)
        expected = {0: 24, 4: 22, 9: 8, 13: 4, 17: 0, 19: 12,
                    22: 13, 25: 14, 27: 53, 31: 49, 35: 45, 40: 31, 49: 40}
        for source, destination in expected.items():
            self.assertEqual(int(permutation[source]), destination)

    def test_all_24_permutations_match_independent_geometry(self):
        rotations = reference_rotations()
        self.assertEqual(len(rotations), 24)
        for sigma in rotations:
            with self.subTest(sigma=sigma):
                expected = reference_permutation(sigma)
                self.assertEqual(sorted(expected.tolist()), list(range(54)))
                np.testing.assert_array_equal(body_to_engine_permutation(sigma), expected)

    def test_all_24_nonuniform_color_roundtrips(self):
        for sigma in reference_rotations():
            with self.subTest(sigma=sigma):
                raw = SYNTHETIC[reference_permutation(sigma)]
                result, visible, metadata = align_body_colors(raw, cached_sigma=sigma)
                np.testing.assert_array_equal(result, SYNTHETIC)
                self.assertEqual(visible, list(range(54)))
                self.assertEqual(metadata['sigma_source'], 'unique_observed_centers')
                np.testing.assert_array_equal(metadata['sigma'], sigma)

    def test_all_24_unknown_centers_keep_noncenter_colors(self):
        for sigma in reference_rotations():
            with self.subTest(sigma=sigma):
                permutation = reference_permutation(sigma)
                raw = SYNTHETIC[permutation].copy()
                raw[[4, 22, 40, 49]] = 7  # Keep only nonopposite R/D centers.
                result, visible, metadata = align_body_colors(raw)
                self.assertEqual(metadata['status'], 'ok')
                self.assertEqual(len(visible), 50)
                np.testing.assert_array_equal(result[permutation], raw)

    def test_missing_third_visible_center_does_not_drop_face(self):
        sigma = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        permutation = reference_permutation(sigma)
        raw = np.full(54, 7)
        raw[9:36] = SYNTHETIC[permutation][9:36]
        raw[22] = 7
        result, visible, metadata = align_body_colors(raw, cached_sigma=sigma)
        self.assertEqual(metadata['status'], 'ok')
        self.assertEqual(len(visible), 26)
        np.testing.assert_array_equal(result[permutation], raw)

    def test_zero_single_and_opposite_centers_remain_ambiguous_with_cache(self):
        solved = np.repeat([0, 4, 2, 1, 5, 3], 9)
        for centers, count in [([], 24), ([4], 4), ([4, 31], 4)]:
            with self.subTest(centers=centers):
                raw = np.full(54, 7)
                raw[centers] = solved[centers]
                target, visible, metadata = align_body_colors(raw, cached_sigma=np.eye(3))
                self.assertEqual(metadata['status'], 'ambiguous_center_orientation')
                self.assertEqual(metadata['rotation_candidate_count'], count)
                self.assertIsNone(metadata['sigma_source'])
                self.assertEqual(visible, [])
                self.assertTrue(np.all(target == 7))

    def test_inconsistent_centers_are_rejected(self):
        raw = np.full(54, 7)
        raw[4] = raw[13] = 0
        result, visible, metadata = align_body_colors(raw)
        self.assertEqual(metadata['status'], 'inconsistent_center_orientation')
        self.assertEqual(visible, [])
        self.assertTrue(np.all(result == 7))

    def test_invalid_and_conflicting_cached_sigma_are_rejected(self):
        raw = SYNTHETIC[reference_permutation(np.eye(3))]
        cases = [(np.diag([-1, -1, 1]), 'cached_sigma_conflict'),
                 (np.diag([-1, 1, 1]), 'invalid_cached_sigma'),
                 (np.full((3, 3), np.nan), 'invalid_cached_sigma')]
        for sigma, status in cases:
            with self.subTest(status=status):
                target, visible, metadata = align_body_colors(raw, cached_sigma=sigma)
                self.assertEqual(metadata['status'], status)
                self.assertEqual(visible, [])
                self.assertTrue(np.all(target == 7))

    def test_known_color_error_is_permuted_unchanged(self):
        raw = SYNTHETIC[reference_permutation(np.eye(3))].copy()
        raw[0] = (int(raw[0]) + 1) % 6
        before = raw.copy()
        result, _, metadata = align_body_colors(raw)
        self.assertEqual(metadata['status'], 'ok')
        self.assertEqual(int(result[0]), int(raw[0]))
        self.assertNotEqual(int(result[0]), int(SYNTHETIC[0]))
        np.testing.assert_array_equal(raw, before)

    def test_partial_visible_overlap_preserves_all_observations(self):
        sigma = np.diag([-1, -1, 1])
        raw = np.full(54, 7)
        raw[9:36] = SYNTHETIC[reference_permutation(sigma)][9:36]
        target, visible, metadata = align_body_colors(raw, cached_sigma=sigma)
        self.assertEqual(metadata['status'], 'ok')
        self.assertEqual(len(visible), 27)
        self.assertEqual({FACES[i // 9] for i in visible}, set('BDL'))
        self.assertEqual(visible, np.flatnonzero(target != 7).tolist())

    def test_loader_uses_same_known_mask_and_ablation_coordinates(self):
        sigma = np.diag([-1, -1, 1])
        raw = np.full(54, 7)
        raw[9:36] = SYNTHETIC[reference_permutation(sigma)][9:36]
        data = dict(colors_array=raw.tolist(), sigma=sigma, rvec=np.zeros((3, 1)))
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'f0_data.pkl').write_bytes(pickle.dumps(data))
            target, visible = load_observation(directory, 0)
            ablated, ablated_visible = load_observation(directory, 0, ignore_ro=True)
        self.assertEqual(len(visible), 27)
        self.assertEqual(visible, np.flatnonzero(target != 7).tolist())
        expected = target.copy()
        expected[np.isin(expected, [4, 5])] = 7
        np.testing.assert_array_equal(ablated, expected)
        self.assertEqual(ablated_visible, np.flatnonzero(expected != 7).tolist())

    def test_loader_logs_ambiguous_rejection_explicitly(self):
        raw = [7] * 54
        raw[4] = 0
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'f0_data.pkl').write_bytes(pickle.dumps(
                dict(colors_array=raw, sigma=np.eye(3))))
            with self.assertLogs('solver', level='WARNING') as log:
                target, visible = load_observation(directory, 0)
        self.assertTrue(any('ambiguous_center_orientation' in entry for entry in log.output))
        self.assertTrue(np.all(target == 7))
        self.assertEqual(visible, [])

    def test_invalid_color_arrays_are_rejected(self):
        with self.assertRaises(ValueError):
            align_body_colors([7] * 53)
        with self.assertRaises(ValueError):
            align_body_colors([6] * 54)


if __name__ == '__main__':
    unittest.main()
