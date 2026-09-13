"""固定模板回归：全根、秩一双分支、观测置换和在线禁用动态消元。"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import itertools
import unittest
from unittest.mock import patch

import numpy as np

from benchmark_cube_2x2_fixed_templates import cases, system_and_target, set_error, complete_roots
from cube_2x2_fixed_template import (FixedTemplateBank, _geometry_plans,
                                      solve_fixed_template_full, solve_fixed_or_dynamic_full)


class FixedTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = FixedTemplateBank()
        cls.fixtures = cases()

    def test_all_layouts_without_dynamic_operations(self):
        _geometry_plans.cache_clear()
        with ExitStack() as stack:
            for name in ("numpy.linalg.svd", "numpy.linalg.matrix_rank", "scipy.linalg.svd",
                         "scipy.linalg.qr", "scipy.linalg.null_space", "numpy.linalg.pinv",
                         "cube_2x2_action_matrix._ordered_rref",
                         "cube_2x2_fixed_template._geometry_plans",
                         "cube_2x2_action_matrix._macaulay_matrix"):
                stack.enter_context(patch(name, side_effect=AssertionError("forbidden online operation: " + name)))
            for fixture in self.fixtures[::4]:
                with self.subTest(layout=fixture.label):
                    system, target, _ = system_and_target(fixture)
                    result, detail = solve_fixed_template_full(system, bank=self.bank)
                    self.assertEqual(len(result.roots), 32)
                    self.assertFalse(detail.dynamic_fallback)
                    self.assertLess(np.min(np.linalg.norm(result.roots-target, axis=1)) / (1+np.linalg.norm(target)), 1e-7)

    def test_point_permutations_preserve_complete_set(self):
        for index in (0, 56, 144, 208):
            fixture = self.fixtures[index]
            system, _, _ = system_and_target(fixture)
            result, _ = solve_fixed_template_full(system, bank=self.bank)
            expected = complete_roots(system, result.roots)
            for permutation in itertools.permutations(range(4)):
                permuted = replace(fixture, corner_refs=tuple(fixture.corner_refs[k] for k in permutation))
                other, _, _ = system_and_target(permuted)
                roots, _ = solve_fixed_template_full(other, bank=self.bank)
                complete = complete_roots(other, roots.roots)
                complete[:, list(permutation)] = complete[:, :4].copy()
                self.assertLess(set_error(expected, complete), 1e-7)

    def test_offline_geometry_table_equals_canonicalizer(self):
        self.assertEqual(len(self.bank.geometry_routes), 204)
        for key, stored in self.bank.geometry_routes.items():
            expected = [p for p in _geometry_plans(key[:12], key[12:])
                        if p.signature in self.bank.by_signature]
            expected.sort(key=lambda p: self.bank.priority[p.signature])
            self.assertEqual(len(stored), len(expected))
            for first, second in zip(stored, expected):
                for field in ("permutation", "equations", "omitted", "angle_rank", "signature"):
                    self.assertEqual(getattr(first, field), getattr(second, field))
                for field in ("null_rows", "recovery", "support", "angle_null"):
                    np.testing.assert_array_equal(getattr(first, field), getattr(second, field))

    def test_all_rank_one_layouts(self):
        special = {(0, 3, 4, 7), (0, 3, 5, 6), (1, 2, 4, 7), (1, 2, 5, 6)}
        count = 0
        for fixture in self.fixtures:
            if tuple(r.index for r in fixture.corner_refs) not in special:
                continue
            count += 1
            system, _, _ = system_and_target(fixture)
            result, _ = solve_fixed_template_full(system, bank=self.bank)
            self.assertEqual(len(result.roots), 32)
            self.assertEqual(result.diagnostics.quotient_dimension, 16)
            self.assertEqual(len(complete_roots(system, result.roots)), 4)
        self.assertEqual(count, 16)

    def test_missing_template_is_explicit_and_fallback_is_opt_in(self):
        system, _, _ = system_and_target(self.fixtures[0])
        bank = FixedTemplateBank()
        bank.by_signature = {}
        with self.assertRaisesRegex(RuntimeError, "exhausted"):
            solve_fixed_template_full(system, bank=bank)
        result, detail = solve_fixed_or_dynamic_full(system, bank=bank)
        self.assertTrue(detail.dynamic_fallback)
        self.assertEqual(len(result.roots), 32)

    def test_invalid_input(self):
        system, _, _ = system_and_target(self.fixtures[0])
        with self.assertRaises(ValueError):
            solve_fixed_template_full(system, bank=self.bank, depth_scale=0)
        system.constant[6] = -2
        with self.assertRaises(ValueError):
            solve_fixed_template_full(system, bank=self.bank)


if __name__ == "__main__":
    unittest.main()
