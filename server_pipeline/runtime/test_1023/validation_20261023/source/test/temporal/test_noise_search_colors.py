"""Exact color-validation semantics, using the original implementation as oracle."""
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from core.temporal.beam_core import noise_tolerant_search as noise


def original_colors(value, *, observation=False):
    array = np.asarray(value)
    allowed = (0, 1, 2, 3, 4, 5, noise.UNKNOWN) if observation else (0, 1, 2, 3, 4, 5)
    if array.shape != (54,) or not np.all(np.isin(array, allowed)):
        raise ValueError('expected 54 colors in 0..5' + (' or UNKNOWN=7' if observation else ''))
    return array.astype(np.uint8, copy=True)


class NoiseSearchColorsTests(unittest.TestCase):
    def assert_matches_original(self, value, observation=False):
        with warnings.catch_warnings():
            # The unchanged fallback can emit NumPy cast/type warnings, for
            # example on accepted complex values with zero imaginary parts.
            warnings.simplefilter('ignore')
            try:
                expected = original_colors(value, observation=observation)
            except Exception as error:
                with self.assertRaises(type(error)) as caught:
                    noise._colors(value, observation=observation)
                self.assertEqual(str(caught.exception), str(error))
                return
            actual = noise._colors(value, observation=observation)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.dtype(np.uint8))
        self.assertEqual(actual.shape, (54,))
        self.assertFalse(np.shares_memory(actual, np.asarray(value)))
        return actual

    def test_every_uint8_value_in_state_and_observation_modes(self):
        for value in range(256):
            colors = np.arange(54, dtype=np.uint8) % 6
            colors[value % 54] = value
            for observation in (False, True):
                with self.subTest(value=value, observation=observation):
                    actual = self.assert_matches_original(colors, observation)
                    accepted = value <= 5 or (observation and value == noise.UNKNOWN)
                    self.assertEqual(actual is not None, accepted)

    def test_wrong_shapes_are_rejected_before_element_validation(self):
        for shape in ((), (0,), (1,), (53,), (55,), (6, 9), (1, 54), (54, 1), (0, 54)):
            for dtype in (np.uint8, np.int64, np.float64, object):
                for observation in (False, True):
                    with self.subTest(shape=shape, dtype=dtype, observation=observation):
                        colors = np.zeros(shape, dtype=dtype)
                        with patch.object(noise.np, 'isin', side_effect=AssertionError('isin called')):
                            with self.assertRaisesRegex(ValueError, 'expected 54 colors'):
                                noise._colors(colors, observation=observation)

    def test_unknown_seven_is_accepted_only_for_observations_and_six_is_never_valid(self):
        for dtype in (np.uint8, np.int32, np.float64, object):
            for value, observation, accepted in ((6, False, False), (6, True, False),
                                                  (7, False, False), (7, True, True)):
                with self.subTest(dtype=dtype, value=value, observation=observation):
                    colors = np.zeros(54, dtype=dtype)
                    colors[17] = value
                    actual = self.assert_matches_original(colors, observation)
                    self.assertEqual(actual is not None, accepted)

    def test_other_dtypes_retain_original_membership_semantics(self):
        dtypes = (np.bool_, np.int8, np.int16, np.int32, np.int64,
                  np.uint16, np.uint32, np.uint64, np.float16, np.float32, np.float64,
                  np.complex64, np.complex128, object, 'U2', 'S2')
        for dtype in dtypes:
            for observation in (False, True):
                with self.subTest(dtype=dtype, observation=observation):
                    values = (np.arange(54) % 6).astype(dtype)
                    self.assert_matches_original(values, observation)
                    if np.dtype(dtype).kind != 'b':
                        for invalid in (6, 7, 8):
                            changed = values.copy()
                            changed[2] = invalid
                            self.assert_matches_original(changed, observation)
        # Python containers and object arrays still use the original fallback.
        self.assert_matches_original([index % 6 for index in range(54)])
        self.assert_matches_original(tuple(index % 6 for index in range(54)))
        for invalid in (-1, None, '1', 1.5, 1 + 1j):
            values = np.zeros(54, dtype=object)
            values[0] = invalid
            for observation in (False, True):
                with self.subTest(object_value=invalid, observation=observation):
                    self.assert_matches_original(values, observation)

    def test_float_boundaries_fractional_values_nan_and_infinity(self):
        for dtype in (np.float16, np.float32, np.float64):
            values = [dtype(-1), dtype(-0.0), dtype(0), dtype(.5), dtype(1), dtype(4.5),
                      dtype(5), dtype(5.5), dtype(6), dtype(7), dtype(np.nan),
                      dtype(np.inf), dtype(-np.inf)]
            for boundary in (0, 1, 5, 7):
                values.extend([np.nextafter(dtype(boundary), dtype(-np.inf)),
                               np.nextafter(dtype(boundary), dtype(np.inf))])
            for value in values:
                colors = np.zeros(54, dtype=dtype)
                colors[0] = value
                for observation in (False, True):
                    with self.subTest(dtype=dtype, value=value, observation=observation):
                        self.assert_matches_original(colors, observation)

    def test_signed_integer_bounds_are_not_coerced_to_uint8_before_validation(self):
        for dtype in (np.int8, np.int16, np.int32, np.int64):
            for value in (-1, np.iinfo(dtype).min, np.iinfo(dtype).max):
                colors = np.zeros(54, dtype=dtype)
                colors[-1] = value
                for observation in (False, True):
                    with self.subTest(dtype=dtype, value=value, observation=observation):
                        self.assert_matches_original(colors, observation)

    def test_only_uint8_non_observation_uses_the_fast_path(self):
        colors = np.arange(54, dtype=np.uint8) % 6
        with patch.object(noise.np, 'isin', side_effect=AssertionError('isin called')):
            np.testing.assert_array_equal(noise._colors(colors), colors)
            invalid = colors.copy()
            invalid[0] = 255
            with self.assertRaisesRegex(ValueError, 'expected 54 colors'):
                noise._colors(invalid)
        original_isin = np.isin
        for values, observation in ((colors, True), (colors.astype(np.int16), False),
                                    (colors.astype(np.float64), False)):
            with self.subTest(dtype=values.dtype, observation=observation):
                with patch.object(noise.np, 'isin', wraps=original_isin) as membership:
                    noise._colors(values, observation=observation)
                membership.assert_called_once()

    def test_result_always_owns_an_independent_writable_copy(self):
        for dtype in (np.uint8, np.int64, np.float64, object):
            for observation in (False, True):
                for readonly in (False, True):
                    with self.subTest(dtype=dtype, observation=observation, readonly=readonly):
                        backing = (np.arange(108) % 6).astype(dtype)
                        colors = backing[::2]  # non-contiguous input
                        colors.flags.writeable = not readonly
                        before = colors.copy()
                        actual = self.assert_matches_original(colors, observation)
                        self.assertTrue(actual.flags.owndata)
                        self.assertTrue(actual.flags.writeable)
                        actual[0] = 5
                        np.testing.assert_array_equal(colors, before)
                        if not readonly:
                            colors[1] = 5
                            self.assertEqual(actual[1], before[1])


if __name__ == '__main__':
    unittest.main(verbosity=2)
