"""Unit tests for exact KV serving guard arithmetic."""

import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from siliquant.kv_serving_guards import (
    aligned_carry_bit_width,
    check_pd_progress,
    damped_dropout_scale_clamp,
    damped_dropout_scale_clamp_exact,
    dp_paged_kv_admission,
    int2_rotation_witness,
    loop_dropout_second_moment_guard,
    pd_tbt_win_boundary,
    quantize_fp4_e2m1,
    quantize_int2,
    quantize_int3,
    quantize_int4,
    rotated_2x2_psd_cliff_check,
    self_test,
    verify_carry_winner_invariance,
)


class ScalarValidationTests(unittest.TestCase):
    def test_rejects_bool_nonfinite_and_numeric_strings(self):
        bad_values = (True, False, float("nan"), float("inf"), float("-inf"), "1")
        for value in bad_values:
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    check_pd_progress(1, [value])

    def test_progress_boundaries_and_empty_batch(self):
        empty = check_pd_progress(0, [])
        self.assertTrue(empty.can_progress)
        self.assertEqual(empty.required_pages, 0)
        self.assertIsNone(empty.blocking_index)
        exact = check_pd_progress(2, [1, 2])
        self.assertTrue(exact.can_progress)
        self.assertEqual(exact.required_pages, 2)
        blocked = check_pd_progress(2, [1, 3, 4])
        self.assertFalse(blocked.can_progress)
        self.assertEqual(blocked.blocking_index, 1)
        for capacity, requests in ((-1, []), (1, [0]), (1, [True])):
            with self.subTest(capacity=capacity, requests=requests):
                with self.assertRaises((TypeError, ValueError)):
                    check_pd_progress(capacity, requests)


class PDTBTTests(unittest.TestCase):
    def test_domain_and_strict_boundary(self):
        result = pd_tbt_win_boundary(Fraction(2, 3), 3)
        self.assertEqual(result.boundary, Fraction(2, 3))
        self.assertFalse(result.wins)
        self.assertIsNone(result.active_bracket)
        self.assertIsNone(result.split_optimal)
        just_below = pd_tbt_win_boundary(Fraction(2, 3) - Fraction(1, 1000), 3)
        self.assertTrue(just_below.wins)
        for theta, gamma in ((0, 3), (1, 3), (Fraction(1, 2), 0)):
            with self.subTest(theta=theta, gamma=gamma):
                with self.assertRaises(ValueError):
                    pd_tbt_win_boundary(theta, gamma)

    def test_tied_bracket_and_inactive_paths(self):
        paths = [(1, 3, 0), (3, 1, 0), (4, 0, 0)]
        base = pd_tbt_win_boundary(Fraction(1, 2), 3, paths=paths)
        self.assertEqual(base.active_bracket, (Fraction(-1), Fraction(1, 2)))
        self.assertTrue(base.split_optimal)
        with_inactive = pd_tbt_win_boundary(
            Fraction(1, 2), 3, paths=paths + [(0, 0, 0), (0, 0, 1)]
        )
        self.assertEqual(with_inactive.active_bracket, base.active_bracket)
        one_sided = pd_tbt_win_boundary(Fraction(1, 2), 3, paths=[(4, 0, 0)])
        self.assertEqual(one_sided.active_bracket, (Fraction(-1), Fraction(-1)))
        self.assertFalse(one_sided.split_optimal)

    def test_active_slope_excludes_inactive_opposite_slope(self):
        result = pd_tbt_win_boundary(
            Fraction(1, 3),
            3,
            paths=[(1, 1, 2), (0, 2, 0)],
        )
        self.assertEqual(result.active_bracket, (Fraction(-1, 3), Fraction(-1, 3)))
        self.assertFalse(result.split_optimal)
        endpoint = pd_tbt_win_boundary(Fraction(1, 3), 3, paths=[(1, 4, 0)])
        self.assertEqual(endpoint.active_bracket, (Fraction(0), Fraction(0)))
        self.assertTrue(endpoint.split_optimal)

    def test_invalid_paths(self):
        for paths in ([], [(1, -1, 0)], [(1, 2)], [(True, 0, 0)]):
            with self.subTest(paths=paths):
                with self.assertRaises((TypeError, ValueError)):
                    pd_tbt_win_boundary(Fraction(1, 2), 3, paths=paths)


class AdmissionTests(unittest.TestCase):
    @staticmethod
    def _costs(raw, kind):
        if kind == "optimal":
            return math.ceil(raw)
        if kind == "nearest":
            return max(1, math.floor(raw + Fraction(1, 2)))
        return max(1, math.floor(raw))

    def _bruteforce(self, capacity, rows, kind):
        best_key = None
        best_mask = 0
        for mask in range(1 << len(rows)):
            benefit = sum(rows[i][0] for i in range(len(rows)) if mask & (1 << i))
            charged = sum(self._costs(Fraction(rows[i][1]), kind) for i in range(len(rows)) if mask & (1 << i))
            if charged <= capacity:
                key = (benefit, -charged, -mask)
                if best_key is None or key > best_key:
                    best_key = key
                    best_mask = mask
        selected = tuple(i for i in range(len(rows)) if best_mask & (1 << i))
        benefit = sum(rows[i][0] for i in selected)
        charged = sum(self._costs(Fraction(rows[i][1]), kind) for i in selected)
        used = sum(math.ceil(Fraction(rows[i][1])) for i in selected)
        return selected, benefit, charged, used

    def test_small_cases_match_independent_bruteforce(self):
        case_rows = [
            [],
            [(1, Fraction(1, 2))],
            [(2, Fraction(3, 2)), (3, Fraction(5, 4)), (1, 1)],
            [(2, Fraction(3, 2)), (0, Fraction(5, 4)), (1, 1)],
            [(1, Fraction(17, 16)), (1, Fraction(17, 16))],
        ]
        for rows in case_rows:
            for capacity in (0, 1, 2, 3, 10**8):
                with self.subTest(rows=rows, capacity=capacity):
                    result = dp_paged_kv_admission(capacity, rows)
                    for kind in ("optimal", "nearest", "floor"):
                        plan = getattr(result, kind)
                        selected, benefit, charged, used = self._bruteforce(capacity, rows, kind)
                        self.assertEqual(plan.selected, selected)
                        self.assertEqual(plan.benefit, benefit)
                        self.assertEqual(plan.charged_pages, charged)
                        self.assertEqual(plan.used_pages, used)
                        self.assertEqual(plan.overflow, max(0, used - capacity))
                        expected_util = Fraction(used, capacity) if capacity else Fraction(0)
                        self.assertEqual(plan.utilization, expected_util)

    def test_rounding_proxies_and_deterministic_tie(self):
        rows = [(1, Fraction(17, 16)), (1, Fraction(17, 16))]
        result = dp_paged_kv_admission(3, rows)
        self.assertEqual(result.optimal.selected, (0,))
        self.assertEqual(result.optimal.charged_pages, 2)
        self.assertEqual(result.nearest.selected, (0, 1))
        self.assertEqual(result.floor.selected, (0, 1))
        self.assertEqual(result.nearest.used_pages, 4)
        self.assertEqual(result.floor.overflow, 1)
        tie = dp_paged_kv_admission(1, [(1, 1), (1, 1)])
        self.assertEqual(tie.optimal.selected, (0,))
        half_up = dp_paged_kv_admission(2, [(1, Fraction(3, 2))])
        self.assertEqual(half_up.nearest.charged_pages, 2)
        self.assertEqual(half_up.floor.charged_pages, 1)

    def test_float_demand_is_interpreted_as_stored(self):
        tiny = math.nextafter(1.5, 1.0)
        result = dp_paged_kv_admission(2, [(1, tiny)])
        self.assertEqual(result.optimal.charged_pages, 2)
        self.assertEqual(result.floor.charged_pages, 1)
        self.assertEqual(result.nearest.charged_pages, 1)

    def test_invalid_requests(self):
        invalid = [
            (-1, []),
            (1, [(True, 1)]),
            (1, [(-1, 1)]),
            (1, [(1, 0)]),
            (1, [(1, -1)]),
            (1, [(1, float("nan"))]),
            (1, [(1, "1")]),
            (1, [(1,)]),
        ]
        for capacity, rows in invalid:
            with self.subTest(capacity=capacity, rows=rows):
                with self.assertRaises((TypeError, ValueError)):
                    dp_paged_kv_admission(capacity, rows)


class LoopDropoutTests(unittest.TestCase):
    def test_scalar_and_complex_exact_values(self):
        scalar = loop_dropout_second_moment_guard([Fraction(-3, 2)], Fraction(1, 4))
        self.assertEqual(scalar.rho2, 1)
        self.assertEqual(scalar.p_max, Fraction(1, 4))
        self.assertFalse(scalar.stable)
        half = loop_dropout_second_moment_guard([Fraction(-3, 2)], Fraction(1, 2))
        self.assertEqual(half.rho2, Fraction(5, 2))
        complex_result = loop_dropout_second_moment_guard([-1 + 0.5j], Fraction(3, 8))
        self.assertEqual(complex_result.rho2, 1)
        self.assertEqual(complex_result.p_max, Fraction(3, 8))
        self.assertFalse(complex_result.stable)
        negative_ceiling = loop_dropout_second_moment_guard([-3], 0)
        self.assertEqual(negative_ceiling.p_max, Fraction(-1, 2))

    def test_multi_eigenvalue_spectrum_and_order(self):
        spectrum = [Fraction(-1, 2), -1 + 0.5j, Fraction(-3, 2)]
        at_zero = loop_dropout_second_moment_guard(spectrum, 0)
        self.assertEqual(at_zero.rho2, Fraction(1, 4))
        self.assertEqual(at_zero.p_max, Fraction(1, 4))
        at_half = loop_dropout_second_moment_guard(list(reversed(spectrum)), Fraction(1, 2))
        self.assertEqual(at_half.rho2, Fraction(5, 2))
        self.assertEqual(at_half.p_max, Fraction(1, 4))
        for values in ((0, Fraction(-3, 2)), (Fraction(-3, 2), 0)):
            with self.subTest(values=values):
                result = loop_dropout_second_moment_guard(values, 0)
                self.assertIsNone(result.p_max)

    def test_nonnegative_real_part_and_stability(self):
        for z in (0, Fraction(1, 4), 0 + 0j):
            with self.subTest(z=z):
                result = loop_dropout_second_moment_guard([z], 0)
                self.assertIsNone(result.p_max)
                self.assertFalse(result.stable)
        stable = loop_dropout_second_moment_guard([Fraction(-3, 2)], Fraction(1, 8))
        self.assertLess(stable.rho2, 1)
        self.assertTrue(stable.stable)

    def test_invalid_loop_inputs(self):
        for values, p in (
            ([], 0),
            ([float("nan")], 0),
            ([float("inf")], 0),
            ([complex(float("nan"), 0)], 0),
            ([True], 0),
            ([-1], -Fraction(1, 2)),
            ([-1], 1),
        ):
            with self.subTest(values=values, p=p):
                with self.assertRaises((TypeError, ValueError)):
                    loop_dropout_second_moment_guard(values, p)

    def test_clamp_exact_and_float_rounding(self):
        exact = damped_dropout_scale_clamp_exact(Fraction(1, 2), Fraction(1, 2))
        self.assertEqual(exact, Fraction(7, 6))
        exact_type = damped_dropout_scale_clamp(Fraction(1, 2), Fraction(1, 2))
        self.assertIsInstance(exact_type, Fraction)
        cases = [
            (0.5, 0.5),
            (math.nextafter(0.5, 0.0), 0.5),
            (0.1, math.nextafter(0.0, 1.0)),
            (float.fromhex("0x0.0000000000001p-1022"), 0.25),
        ]
        for p, eta in cases:
            with self.subTest(p=p, eta=eta):
                value = damped_dropout_scale_clamp(p, eta)
                self.assertIsInstance(value, float)
                ceiling = damped_dropout_scale_clamp_exact(Fraction(p), Fraction(eta))
                self.assertLessEqual(Fraction(value), ceiling)
                self.assertGreaterEqual(Fraction(math.nextafter(value, math.inf)), ceiling)
        for p, eta in ((-1, 0.5), (1, 0.5), (0.5, 0), (0.5, 1)):
            with self.subTest(p=p, eta=eta):
                with self.assertRaises(ValueError):
                    damped_dropout_scale_clamp(p, eta)


class QuantizerTests(unittest.TestCase):
    def test_uniform_codebook_midpoint_ties_both_signs(self):
        for func, maximum in ((quantize_int2, 1), (quantize_int3, 3), (quantize_int4, 7)):
            for code in range(maximum):
                midpoint = Fraction(2 * code + 1, 2)
                expected = code + code % 2
                for sign in (1, -1):
                    with self.subTest(func=func.__name__, code=code, sign=sign):
                        self.assertEqual(func(sign * midpoint), sign * expected)

    def test_saturation_and_positive_scale(self):
        self.assertEqual(quantize_int2(100), 1)
        self.assertEqual(quantize_int2(-100), -1)
        self.assertEqual(quantize_int3(100), 3)
        self.assertEqual(quantize_int4(100), 7)
        self.assertEqual(quantize_int2(Fraction(3, 4), scale=Fraction(1, 2)), Fraction(1, 2))
        self.assertEqual(quantize_int2(Fraction(-3, 4), scale=Fraction(1, 2)), Fraction(-1, 2))
        for scale in (0, -1, float("nan"), True):
            with self.subTest(scale=scale):
                with self.assertRaises((TypeError, ValueError)):
                    quantize_int2(1, scale=scale)

    def test_fp4_levels_midpoints_saturation_and_signs(self):
        cases = [
            (Fraction(1, 4), Fraction(0)),
            (Fraction(3, 4), Fraction(1)),
            (Fraction(5, 4), Fraction(1)),
            (Fraction(7, 4), Fraction(2)),
            (Fraction(5, 2), Fraction(2)),
            (Fraction(7, 2), Fraction(4)),
            (Fraction(5), Fraction(4)),
            (Fraction(100), Fraction(6)),
        ]
        for value, expected in cases:
            for sign in (1, -1):
                with self.subTest(value=value, sign=sign):
                    self.assertEqual(quantize_fp4_e2m1(sign * value), sign * expected)
        self.assertEqual(quantize_fp4_e2m1(Fraction(1, 2), scale=Fraction(1, 4)), Fraction(1, 2))

    def test_subnormal_input_exactly_rounds_to_zero(self):
        subnormal = float.fromhex("0x0.0000000000001p-1022")
        self.assertEqual(quantize_int2(subnormal), 0)
        self.assertEqual(quantize_fp4_e2m1(-subnormal), 0)


class RotatedPSDTests(unittest.TestCase):
    def test_negative_diagonal_and_nonfinite_quantizer_output(self):
        negative = rotated_2x2_psd_cliff_check(-1, 0, -1, quantize_int2)
        self.assertFalse(negative.is_pd)
        self.assertFalse(negative.is_psd)
        self.assertTrue(negative.non_pd)
        with self.assertRaises(ValueError):
            rotated_2x2_psd_cliff_check(1, 0, 1, lambda x: float("nan"))

    def test_direct_stored_psd_classification_table(self):
        cases = [
            ((2, 1, 2), True, True),
            ((1, 1, 1), False, True),
            ((0, 1, 0), False, False),
            ((-1, 0, -1), False, False),
        ]
        for entries, expected_pd, expected_psd in cases:
            with self.subTest(entries=entries):
                result = rotated_2x2_psd_cliff_check(*entries, lambda value: value)
                self.assertEqual(result.is_pd, expected_pd)
                self.assertEqual(result.is_psd, expected_psd)
                self.assertEqual(result.non_pd, not expected_pd)
        negative = rotated_2x2_psd_cliff_check(-1, 0, -1, lambda value: value)
        self.assertGreater(negative.determinant, 0)
        self.assertFalse(negative.is_pd)
        self.assertFalse(negative.is_psd)

    def test_quantizer_applied_exactly_once_per_entry(self):
        calls = []

        def counting(value):
            calls.append(value)
            return value

        result = rotated_2x2_psd_cliff_check(1, 2, 3, counting)
        self.assertEqual(calls, [Fraction(1), Fraction(2), Fraction(3)])
        self.assertEqual(result.source, (1, 2, 3))
        self.assertEqual(result.stored, (1, 2, 3))
        self.assertEqual(result.determinant, -1)

    def test_int2_witness_polynomial_sides_and_quantizer_midpoint(self):
        below = int2_rotation_witness(Fraction(543, 1000))
        self.assertEqual(below.stored[1], 0)
        self.assertEqual(below.determinant, 0)
        above = int2_rotation_witness(Fraction(544, 1000))
        self.assertEqual(above.stored[1], above.stored[0])
        self.assertEqual(above.determinant, -above.stored[0] * above.stored[0])
        for result, tangent, expected_sign in (
            (below, Fraction(543, 1000), 1),
            (above, Fraction(544, 1000), -1),
        ):
            a, b, _ = result.source
            den = 16 * (1 + tangent * tangent)
            with self.subTest(tangent=tangent):
                self.assertEqual((a - 2 * b) * den, (15 - tangent) ** 2 - 209)
                if expected_sign > 0:
                    self.assertGreater(a - 2 * b, 0)
                else:
                    self.assertLess(a - 2 * b, 0)
        midpoint = int2_rotation_witness(Fraction(1, 2))
        self.assertEqual(midpoint.stored[1], 0)
        self.assertEqual(midpoint.determinant, 0)
        a = midpoint.source[0]
        self.assertEqual(quantize_int2(a / 2, scale=a), 0)
        endpoint = int2_rotation_witness(Fraction(3, 5))
        scale = Fraction(409, 544)
        self.assertEqual(endpoint.source, (scale, Fraction(225, 544), Fraction(169, 544)))
        self.assertEqual(endpoint.stored, (scale, scale, 0))
        for tangent in (-Fraction(1, 1000), Fraction(601, 1000), True):
            with self.subTest(tangent=tangent):
                with self.assertRaises((TypeError, ValueError)):
                    int2_rotation_witness(tangent)

    def test_fp4_witness(self):
        result = rotated_2x2_psd_cliff_check(
            Fraction(112, 26), Fraction(66, 26), Fraction(57, 26), quantize_fp4_e2m1
        )
        self.assertEqual(result.stored, (4, 3, 2))
        self.assertEqual(result.determinant, -1)
        self.assertFalse(result.is_pd)


class CarryTests(unittest.TestCase):
    def test_width_and_given_winner_flip(self):
        result = verify_carry_winner_invariance(((3, 1), (2, 2), (3, 0)), (0, 0), 2)
        self.assertEqual(result.width, 3)
        self.assertEqual(result.carry_bits, 1)
        self.assertEqual(result.exact, (0, 1))
        self.assertEqual(result.safe, (0, 1))
        self.assertEqual(result.naive, (2,))
        self.assertTrue(result.preserved)
        self.assertFalse(result.naive_preserved)
        self.assertEqual(aligned_carry_bit_width(2, 0, 1), 3)

    def test_mixed_shift_maximal_scores_sharp_bitlength(self):
        rows = ((3, 3),)
        mixed = verify_carry_winner_invariance(rows, (0, 1), 2)
        self.assertEqual(mixed.carry_bits, 1)
        self.assertEqual(mixed.width, 4)
        self.assertEqual(mixed.exact, (0,))
        zero_carry = verify_carry_winner_invariance(rows, (0, 2), 2)
        self.assertEqual(zero_carry.carry_bits, 0)
        self.assertEqual(zero_carry.width, 4)
        self.assertTrue(zero_carry.preserved)

    def test_naive_gain_of_tie(self):
        result = verify_carry_winner_invariance(((3, 2), (1, 0)), (0, 0), 2)
        self.assertEqual(result.exact, (0,))
        self.assertEqual(result.naive, (0, 1))
        self.assertFalse(result.naive_preserved)

    def test_invalid_carry_inputs(self):
        invalid = [
            ((), (0,), 2),
            (((1,), ()), (0,), 2),
            (((1,),), (), 2),
            (((1,),), (1,), 2),
            (((1, 2),), (0,), 2),
            (((4,),), (0,), 2),
            (((True,),), (0,), 2),
            (((1,),), (0,), 0),
        ]
        for rows, shifts, bits in invalid:
            with self.subTest(rows=rows, shifts=shifts, bits=bits):
                with self.assertRaises((TypeError, ValueError)):
                    verify_carry_winner_invariance(rows, shifts, bits)
        with self.assertRaises(ValueError):
            aligned_carry_bit_width(1, 0, -1)


class SelfTestTests(unittest.TestCase):
    def test_self_test_executes_predicates(self):
        count = self_test()
        self.assertIsInstance(count, int)
        self.assertGreaterEqual(count, 20)


if __name__ == "__main__":
    unittest.main()
