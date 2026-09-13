"""Regression gates for fixed projective templates and the native polish path."""
from __future__ import annotations

from contextlib import ExitStack
from copy import copy
from dataclasses import replace
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmark_cube_2x2_fixed_templates import cases, system_and_target, set_error, complete_roots
import cube_2x2_fixed_template as fixed4
import cube_2x2_projective_template as projective
from cube_2x2_projective_experiment import projective_coefficients as reference_coefficients
from native import cube_polish as native_bridge
from review_cube_2x2_projective_charts import camera_at_corner, relative_separation


class RestrictedGeometryBank:
    """Preserve a square subsystem or plan while retaining frozen array access."""
    def __init__(self, original, plans):
        self.original = original
        self.selected = tuple(plans)
        self.by_signature = original.by_signature

    def plans(self, system):
        return self.selected

    def array(self, template, name):
        return self.original.array(template, name)


class ProjectiveTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = projective.ProjectiveTemplateBank()
        cls.fixtures = cases()

    def assert_valid_result(self, system, target, result, detail):
        self.assertEqual(result.roots.shape, (32, 6))
        self.assertTrue(np.all(np.isfinite(result.roots)))
        self.assertFalse(detail.dynamic_fallback)
        self.assertGreaterEqual(relative_separation(result.roots), 1e-9)
        norms = np.linalg.norm(result.roots, axis=1)
        error = np.min(np.linalg.norm(result.roots-target, axis=1) /
                       (1+np.maximum(norms, np.linalg.norm(target))))
        self.assertLess(error, 1e-7)
        keep = [k for k in range(6) if k != detail.omitted_equation] + [6]
        residuals = np.einsum("bi,kij,bj->bk", result.roots, system.quadratic[keep], result.roots)
        residuals += result.roots @ system.linear[keep].T + system.constant[keep]
        self.assertLess(np.max(np.abs(residuals)), 1e-7)

    def test_optimized_coefficients_equal_polynomial_reference(self):
        representatives = {}
        for fixture in self.fixtures[::4]:
            system, _, _ = system_and_target(fixture)
            for plan in self.bank.geometry.plans(system):
                if plan.signature in self.bank.by_signature and plan.signature not in representatives:
                    representatives[plan.signature] = (system, plan)
        self.assertEqual(set(representatives), set(self.bank.by_signature))
        count = 0
        for signature, (system, plan) in representatives.items():
            coefficients, _ = fixed4.reduced_coefficients(system, plan)
            seen = set()
            for template in self.bank.by_signature[signature]:
                key = template.record["chart"], template.record["anchor"]
                if key in seen:
                    continue
                seen.add(key)
                with self.subTest(signature=signature, chart=key[0], anchor=key[1]):
                    expected, expected_h, expected_c, _ = reference_coefficients(
                        coefficients, plan.angle_rank, *key)
                    actual, h, c = projective.projective_coefficients(coefficients, plan.angle_rank, *key)
                    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)
                    np.testing.assert_array_equal(h, expected_h[-10:])
                    self.assertEqual(c, expected_c)
                    count += 1
        self.assertGreaterEqual(count, 32)

    def test_geometry_validation_rejects_malformed_or_nonfinite_equations(self):
        system, _, _ = system_and_target(self.fixtures[0])
        for name in ("shape", "off_support", "diagonal", "linear", "constant", "nan"):
            malformed = copy(system)
            q, linear, constant = system.quadratic.copy(), system.linear.copy(), system.constant.copy()
            if name == "shape":
                linear = linear[:6]
            elif name == "off_support":
                q[0, 2, 3] = 1
            elif name == "diagonal":
                q[0, 0, 0] = 2
            elif name == "linear":
                linear[0, 0] = 1
            elif name == "constant":
                constant[6] = 1
            else:
                q[0, 0, 1] = np.nan
            malformed = replace(system, quadratic=q, linear=linear, constant=constant)
            with self.subTest(name=name), self.assertRaises(ValueError):
                projective.solve_projective_template_full(malformed, bank=self.bank)

    def test_frozen_272_cases_return_all_roots_and_truth(self):
        for fixture in self.fixtures:
            with self.subTest(label=fixture.label):
                system, target, _ = system_and_target(fixture)
                result, detail = projective.solve_projective_template_full(system, bank=self.bank)
                self.assert_valid_result(system, target, result, detail)
                expected, expected_detail = fixed4.solve_fixed_template_full(system, bank=self.bank.geometry)
                # Both routes can choose different square systems.  Some new
                # charts solve a subsystem where every old template fails, so
                # force the new route to the validated old square for the
                # 32-root comparison, while checking the default route above.
                comparison = result
                if detail.omitted_equation != expected_detail.omitted_equation:
                    matched_bank = copy(self.bank)
                    matched_bank.geometry = RestrictedGeometryBank(self.bank.geometry,
                        [p for p in self.bank.geometry.plans(system) if p.omitted == expected_detail.omitted_equation])
                    comparison, comparison_detail = projective.solve_projective_template_full(
                        system, bank=matched_bank, fixed_fallback=False)
                    self.assert_valid_result(system, target, comparison, comparison_detail)
                self.assertLess(set_error(expected.roots, comparison.roots), 1e-7)
                self.assertLess(set_error(complete_roots(system, expected.roots),
                                          complete_roots(system, result.roots)), 1e-7)

    def test_four_rank_one_layouts_keep_both_angle_branches(self):
        special = {(0, 3, 4, 7), (0, 3, 5, 6), (1, 2, 4, 7), (1, 2, 5, 6)}
        count = 0
        for fixture in self.fixtures:
            layout = tuple(ref.index for ref in fixture.corner_refs)
            if layout not in special:
                continue
            for native in (False, True):
                with self.subTest(layout=layout, label=fixture.label, native=native):
                    system, target, _ = system_and_target(fixture)
                    result, detail = projective.solve_projective_template_full(
                        system, bank=self.bank, native=native, fixed_fallback=False)
                    self.assert_valid_result(system, target, result, detail)
                    self.assertEqual(result.diagnostics.quotient_dimension, 8)
                    self.assertEqual(len(complete_roots(system, result.roots)), 4)
            count += 1
        self.assertEqual(count, 16)

    def test_point_permutations_preserve_complete_seven_equation_roots(self):
        for index in (0, 56, 144, 208):
            fixture = self.fixtures[index]
            system, _, _ = system_and_target(fixture)
            result, _ = projective.solve_projective_template_full(system, bank=self.bank)
            expected = complete_roots(system, result.roots)
            for permutation in itertools.permutations(range(4)):
                with self.subTest(label=fixture.label, permutation=permutation):
                    permuted = replace(fixture, corner_refs=tuple(fixture.corner_refs[k] for k in permutation))
                    other, target, _ = system_and_target(permuted)
                    result, detail = projective.solve_projective_template_full(other, bank=self.bank)
                    self.assert_valid_result(other, target, result, detail)
                    complete = complete_roots(other, result.roots)
                    complete[:, list(permutation)] = complete[:, :4].copy()
                    self.assertLess(set_error(expected, complete), 1e-7)

    def test_cold_online_path_never_generates_or_dynamically_eliminates(self):
        fixed4._geometry_plans.cache_clear()
        fixed4.default_bank.cache_clear()
        projective.default_bank.cache_clear()
        native_bridge.load_kernel.cache_clear()
        names = (
            "numpy.linalg.qr", "numpy.linalg.svd", "numpy.linalg.matrix_rank", "numpy.linalg.pinv",
            "scipy.linalg.qr", "scipy.linalg.svd", "scipy.linalg.null_space",
            "cube_2x2_action_matrix._ordered_rref", "cube_2x2_action_matrix._macaulay_matrix",
            "cube_2x2_action_matrix.solve_action_matrix", "cube_2x2_action_matrix.solve_action_matrix_full",
            "cube_2x2_fixed_template._geometry_plans", "cube_2x2_fixed_template.solve_fixed_or_dynamic_full",
            "cube_2x2_projective_experiment.compile_template",
            "cube_2x2_projective_experiment._ordered_rref",
            "generate_cube_2x2_projective_templates.generate",
            "generate_cube_2x2_projective_templates.compile_template",
            "generate_cube_2x2_fixed_templates.compile_template",
            "generate_cube_2x2_fixed_templates.training_system",
        )
        with ExitStack() as stack:
            for name in names:
                stack.enter_context(patch(name, side_effect=AssertionError("forbidden online operation: " + name)))
            # Construct/load the bank inside the forbidden-operation scope.
            bank = projective.ProjectiveTemplateBank()
            for fixture in self.fixtures[::4]:
                with self.subTest(label=fixture.label):
                    system, target, _ = system_and_target(fixture)
                    result, detail = projective.solve_projective_template_full(system, bank=bank)
                    self.assert_valid_result(system, target, result, detail)

    def test_zero_depth_chart_is_rejected_then_fixed_chart_recovers_all_roots(self):
        system, target = camera_at_corner(self.fixtures[0], zero_index=0)
        expected, original_detail = fixed4.solve_fixed_template_full(system, bank=self.bank.geometry)
        signature = next(t["signature"] for t in self.bank.geometry.metadata["templates"]
                         if t["id"] == original_detail.template_id)
        plan = next(p for p in self.bank.geometry.plans(system)
                    if p.signature == signature and p.omitted == original_detail.omitted_equation
                    and p.permutation == original_detail.permutation)
        zero_chart = plan.permutation.index(0)
        candidates = self.bank.by_signature[signature]
        bad = next(t for t in candidates if t.record["chart"] == zero_chart)
        safe = [t for t in candidates if t.record["chart"] != zero_chart]
        bank = projective.ProjectiveTemplateBank(geometry_bank=RestrictedGeometryBank(self.bank.geometry, [plan]))
        for native in (False, True):
            with self.subTest(native=native):
                bank.by_signature = {signature: [bad]}
                with self.assertRaisesRegex(RuntimeError, "exhausted"):
                    projective.solve_projective_template_full(system, bank=bank, native=native, fixed_fallback=False)
                bank.by_signature = {signature: [bad] + safe}
                result, detail = projective.solve_projective_template_full(
                    system, bank=bank, native=native, fixed_fallback=False)
                self.assertGreater(detail.attempts, 1)
                self.assertNotEqual(detail.template_id, bad.record["id"])
                self.assert_valid_result(system, target, result, detail)
                self.assertLess(set_error(expected.roots, result.roots), 1e-7)

    def test_missing_native_library_is_explicit_and_python_remains_available(self):
        system, target, _ = system_and_target(self.fixtures[0])
        real_load = native_bridge.load_kernel
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "cube_polish_missing.dll"
            with patch.object(native_bridge, "load_kernel", side_effect=lambda: real_load(missing)), \
                    patch.object(projective, "solve_fixed_template_full", side_effect=AssertionError("missing DLL must not fall back")):
                with self.assertRaisesRegex(FileNotFoundError, "library is missing"):
                    projective.solve_projective_template_full(system, bank=self.bank, native=True)
                result, detail = projective.solve_projective_template_full(system, bank=self.bank, native=False)
                self.assert_valid_result(system, target, result, detail)

    def test_only_explicit_fixed_fallback_is_allowed(self):
        system, target, _ = system_and_target(self.fixtures[0])
        bank = projective.ProjectiveTemplateBank()
        bank.by_signature = {}
        with ExitStack() as stack:
            for name in ("cube_2x2_action_matrix.solve_action_matrix",
                         "cube_2x2_action_matrix.solve_action_matrix_full",
                         "cube_2x2_fixed_template.solve_fixed_or_dynamic_full",
                         "cube_2x2_action_matrix._macaulay_matrix",
                         "cube_2x2_action_matrix._ordered_rref"):
                stack.enter_context(patch(name, side_effect=AssertionError("dynamic fallback forbidden")))
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                projective.solve_projective_template_full(system, bank=bank, fixed_fallback=False)
            result, detail = projective.solve_projective_template_full(system, bank=bank, fixed_fallback=True)
            self.assertTrue(detail.template_id.startswith("fixed4:"))
            self.assert_valid_result(system, target, result, detail)
            with patch.object(projective, "solve_fixed_template_full", side_effect=RuntimeError("fixed backup exhausted")):
                with self.assertRaisesRegex(RuntimeError, "fixed backup exhausted"):
                    projective.solve_projective_template_full(system, bank=bank, fixed_fallback=True)


if __name__ == "__main__":
    unittest.main()
