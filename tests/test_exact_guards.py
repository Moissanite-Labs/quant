#!/usr/bin/env python3
"""Pure-CPU exact-rational unit suite for siliquant.exact_guards.

Strictly CPU-only, pure Python stdlib, zero bare asserts, zero unseeded RNG.
Run with: python3 -I -B tests/test_exact_guards.py
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from siliquant.exact_guards import (  # noqa: E402
    FORMATS,
    Allocation,
    ShiftBoundary,
    aligned_accumulator_width,
    allocate_mixed_precision_dp,
    block_anisotropic_beats_isotropic,
    format_profile,
    grid_level,
    grid_quantise,
    logit_margin_uncertainty_box,
    margin_sign_safe,
    optimal_pcwsc_damping,
    pcwsc_excess_risk,
    snf_input_precision_bits,
    wilkinson_cliff,
    wilkinson_psd_guard,
    woodbury_tikhonov_bound,
)

F = Fraction

# Independent half-grid oracles: nonnegative magnitudes only, nearest-even
# tie parity resolved by independent minimum-distance search.
FP4_GRID = [F(0), F(1, 2), F(1), F(3, 2), F(2), F(3), F(4), F(6)]
INT4_GRID = [F(i) for i in range(8)]


def oracle_nearest_rank(grid, z):
    """Independent nearest-even quantisation rank over a hardcoded grid."""
    best_rank = 0
    best_key = None
    for rank, level in enumerate(grid):
        key = (abs(z - level), rank % 2)
        if best_key is None or key < best_key:
            best_key = key
            best_rank = rank
    return best_rank


def oracle_quantise(grid, z):
    if z >= 0:
        return grid[oracle_nearest_rank(grid, z)]
    return -grid[oracle_nearest_rank(grid, -z)]


def oracle_pd_2x2(d1, off, d2):
    """Independent strict PD check of a 2x2 symmetric matrix."""
    return d1 > 0 and d1 * d2 - off * off > 0


def brute_force_allocation(weights, cs, budget, menus):
    """Independent exhaustive oracle for the bit-allocation DP."""
    best = None
    for combo in product(*menus):
        spend = sum(w * b for w, b in zip(weights, combo))
        if spend > budget:
            continue
        cost = sum(c / 4 ** b for c, b in zip(cs, combo))
        key = (cost, -spend, tuple(combo))
        if best is None or key < best[0]:
            best = (key, combo, spend, cost)
    return best


class TestScalarGuards(unittest.TestCase):
    def test_optimal_pcwsc_damping_exact(self):
        self.assertEqual(optimal_pcwsc_damping(2, 1, F(1, 2)), F(2, 3))
        self.assertEqual(optimal_pcwsc_damping(1, 0, 1), F(1, 3))
        self.assertIsInstance(optimal_pcwsc_damping(0.5, 2, 1), Fraction)
        # Binary float inputs convert through their exact binary value.
        self.assertEqual(optimal_pcwsc_damping(0.5, 0, 1), F(1, 4) / 3)

    def test_optimal_pcwsc_damping_domain(self):
        with self.assertRaises(ValueError):
            optimal_pcwsc_damping(0, 1, 1)
        with self.assertRaises(ValueError):
            optimal_pcwsc_damping(1, 1, -1)
        with self.assertRaises(ValueError):
            optimal_pcwsc_damping(1, -1, 1)
        with self.assertRaises(TypeError):
            optimal_pcwsc_damping(1, True, 1)
        with self.assertRaises(TypeError):
            optimal_pcwsc_damping(1, F(1, 2), 1)
        with self.assertRaises(ValueError):
            optimal_pcwsc_damping(float("nan"), 1, 1)
        with self.assertRaises(ValueError):
            optimal_pcwsc_damping(1, 1, float("inf"))
        with self.assertRaises(TypeError):
            optimal_pcwsc_damping("1", 1, 1)

    def test_pcwsc_excess_risk_matches_direct_risk_difference(self):
        eigs = [F(1), F(2), F(0)]
        star, s = F(1), F(1)

        def risk(a):
            return sum(x * (s * a * a + s * star * x) / (x + a) ** 2 for x in eigs if x)

        for a in (F(0), F(1, 2), F(3)):
            self.assertEqual(pcwsc_excess_risk(eigs, a, star, s), risk(a) - risk(star), msg=f"a={a}")

    def test_pcwsc_excess_risk_attaining_eigenmode_and_null(self):
        # Single nonzero eigenmode attains the closed form exactly.
        self.assertEqual(pcwsc_excess_risk([F(1)], F(0), F(1), F(1)), F(1, 2))
        # Null modes vanish identically, including the range inverse at a = 0.
        self.assertEqual(pcwsc_excess_risk([F(0), F(0)], F(0), F(1), F(1)), F(0))
        self.assertEqual(
            pcwsc_excess_risk([F(0)], F(2), F(1), F(3)),
            pcwsc_excess_risk([], F(2), F(1), F(3)),
        )

    def test_pcwsc_excess_risk_domain(self):
        with self.assertRaises(ValueError):
            pcwsc_excess_risk([F(-1)], F(0), F(1), F(1))
        with self.assertRaises(ValueError):
            pcwsc_excess_risk([F(1)], F(-1), F(1), F(1))
        with self.assertRaises(ValueError):
            pcwsc_excess_risk([F(1)], F(0), F(0), F(1))
        with self.assertRaises(ValueError):
            pcwsc_excess_risk([F(1)], F(0), F(1), F(0))

    def test_block_anisotropic_strict_ratios(self):
        # H extrema (m, L) = (1, 3) with t = 1; candidates are H + D extrema.
        self.assertTrue(block_anisotropic_beats_isotropic(F(5, 2), F(7, 2), F(1), F(3), F(1)))
        # Equality is a tie, not a win.
        self.assertFalse(block_anisotropic_beats_isotropic(F(2), F(4), F(1), F(3), F(1)))
        self.assertFalse(block_anisotropic_beats_isotropic(F(3, 2), F(9, 2), F(1), F(3), F(1)))

    def test_block_anisotropic_zero_mode_and_domain(self):
        # A singular candidate (l_min = 0) cannot win.
        self.assertFalse(block_anisotropic_beats_isotropic(F(0), F(4), F(1), F(3), F(1)))
        # A zero mode in the H lower curvature is still a valid domain input.
        self.assertTrue(block_anisotropic_beats_isotropic(F(5, 2), F(7, 2), F(0), F(3), F(1)))
        with self.assertRaises(ValueError):
            block_anisotropic_beats_isotropic(F(2), F(1), F(1), F(3), F(1))
        with self.assertRaises(ValueError):
            block_anisotropic_beats_isotropic(F(1), F(2), F(1), F(3), F(0))
        with self.assertRaises(ValueError):
            block_anisotropic_beats_isotropic(F(1), F(2), F(3), F(1), F(1))
        with self.assertRaises(ValueError):
            block_anisotropic_beats_isotropic(F(-1), F(2), F(1), F(3), F(1))

    def test_woodbury_tikhonov(self):
        self.assertEqual(woodbury_tikhonov_bound(2, F(1, 2)), F(1, 8))
        self.assertEqual(woodbury_tikhonov_bound(1, 1), F(0))
        self.assertEqual(woodbury_tikhonov_bound(1, 0), F(1, 4))
        with self.assertRaises(ValueError):
            woodbury_tikhonov_bound(1, F(-1, 2))
        with self.assertRaises(ValueError):
            woodbury_tikhonov_bound(1, F(2))
        with self.assertRaises(ValueError):
            woodbury_tikhonov_bound(0, F(1, 2))

    def test_margin_box_corners(self):
        x = [F(1), F(-2)]
        di = [F(1, 2), F(1, 4)]
        dj = [F(1, 4), F(1, 4)]
        self.assertEqual(logit_margin_uncertainty_box(x, di, dj), F(7, 4))
        # Sign matters: negative entries of x contribute through abs only.
        self.assertEqual(logit_margin_uncertainty_box([F(-1)], [F(1)], [F(1)]), F(2))
        self.assertEqual(logit_margin_uncertainty_box([], [], []), F(0))

    def test_margin_box_corner_witness(self):
        # The radius is attained at an independent endpoint corner: the worst
        # corner perturbation of the margin equals minus the box exactly.
        x = [F(1), F(-2)]
        di = [F(1, 2), F(1, 4)]
        dj = [F(1, 4), F(1, 4)]
        worst = None
        for signs in product((1, -1), repeat=4):
            ei = [signs[k] * di[k] for k in range(2)]
            ej = [signs[2 + k] * dj[k] for k in range(2)]
            corner = sum(x[k] * (ei[k] - ej[k]) for k in range(2))
            worst = corner if worst is None else min(worst, corner)
        self.assertEqual(worst, -logit_margin_uncertainty_box(x, di, dj))

    def test_margin_sign_safe_signed_and_tie(self):
        x = [F(1), F(-2)]
        di = [F(1, 2), F(1, 4)]
        dj = [F(1, 4), F(1, 4)]
        # Winner-minus-rival signed margin strictly above the box is safe.
        self.assertTrue(margin_sign_safe(F(2), x, di, dj))
        # Equality admits a tie within the box and is not safe.
        self.assertFalse(margin_sign_safe(F(7, 4), x, di, dj))
        # A negative (rival-winning) margin is never certified.
        self.assertFalse(margin_sign_safe(F(-5), x, di, dj))

    def test_margin_validation(self):
        with self.assertRaises(ValueError):
            logit_margin_uncertainty_box([F(1)], [F(1)], [F(1), F(1)])
        with self.assertRaises(ValueError):
            logit_margin_uncertainty_box([F(1)], [F(-1)], [F(1)])
        with self.assertRaises(ValueError):
            margin_sign_safe(F(1), [F(1)], [F(1)], [F(-1)])
        with self.assertRaises(TypeError):
            logit_margin_uncertainty_box("abc", [F(1)], [F(1)])

    def test_aligned_accumulator_width(self):
        # Three equal negative exponents, b = 2: the aligned maximum sum
        # 3 * (2^2 - 1) = 9 exceeds the naive single-operand capacity of
        # 2 bits but fits the returned width of 4 bits.
        max_sum = 3 * ((1 << 2) - 1)
        self.assertGreater(max_sum, (1 << 2) - 1)
        self.assertLessEqual(max_sum, (1 << 4) - 1)
        self.assertEqual(aligned_accumulator_width(2, [-3, -3, -3]), 4)
        # Alignment is invariant in the relative exponent span.
        self.assertEqual(aligned_accumulator_width(2, [0, 0, 0]), 4)
        # Single operand recovers exactly the mantissa width.
        self.assertEqual(aligned_accumulator_width(2, [5]), 2)
        # Mixed span: (2^2 - 1)(1 + 4) = 15 needs 4 bits.
        self.assertEqual(aligned_accumulator_width(2, [0, 2]), 4)
        with self.assertRaises(ValueError):
            aligned_accumulator_width(0, [0])
        with self.assertRaises(ValueError):
            aligned_accumulator_width(2, [])
        with self.assertRaises(TypeError):
            aligned_accumulator_width(2, [F(1, 2)])

    def test_snf_input_precision_bits(self):
        vals, common = snf_input_precision_bits([0, 1, 6], 4)
        self.assertEqual(vals, (4, 3, 0))
        self.assertEqual(common, 0)
        vals2, common2 = snf_input_precision_bits([1, 2], 4)
        self.assertEqual(vals2, (3, 2))
        self.assertEqual(common2, 2)
        with self.assertRaises(ValueError):
            snf_input_precision_bits([], 4)
        with self.assertRaises(ValueError):
            snf_input_precision_bits([1], 0)
        with self.assertRaises(ValueError):
            snf_input_precision_bits([-1], 4)


class TestFormatGrid(unittest.TestCase):
    def test_fp4_grid_levels(self):
        for rank, expected in enumerate(FP4_GRID):
            self.assertEqual(grid_level("FP4_E2M1", rank), expected)

    def test_int4_grid_levels(self):
        for rank, expected in enumerate(INT4_GRID):
            self.assertEqual(grid_level("INT4", rank), expected)

    def test_nearest_matches_independent_oracle(self):
        for name, grid in (("FP4_E2M1", FP4_GRID), ("INT4", INT4_GRID)):
            top = grid[-1]
            step = F(1, 16)
            z = F(0)
            while z <= top + 1:
                self.assertEqual(grid_quantise(name, z), oracle_quantise(grid, z), msg=f"{name} at {z}")
                self.assertEqual(grid_quantise(name, -z), oracle_quantise(grid, -z), msg=f"{name} at {-z}")
                z += step

    def test_format_constants(self):
        self.assertEqual(format_profile("FP4_E2M1").p, 2)
        self.assertEqual(format_profile("FP8_E4M3").last, 126)
        self.assertEqual(format_profile("INT4").last, 7)
        self.assertEqual(format_profile("FP16").emin, -14)
        self.assertEqual(format_profile("FP64").p, 53)
        # Table is immutable.
        with self.assertRaises(TypeError):
            FORMATS["INT4"] = None
        # Level formula spot checks across floor, subnormal and max.
        self.assertEqual(grid_level("FP4_E2M1", 0), F(0))
        self.assertEqual(grid_level("FP8_E4M3", 126), F(448))
        self.assertEqual(grid_level("INT2", 1), F(1))
        with self.assertRaises(ValueError):
            grid_level("FP4_E2M1", 8)
        with self.assertRaises(ValueError):
            format_profile("MXFP9")

    def test_scale_factor(self):
        self.assertEqual(grid_level("INT4", 3, scale=F(1, 2)), F(3, 2))
        self.assertEqual(grid_quantise("INT4", F(3, 2), scale=F(1, 2)), F(3, 2))
        with self.assertRaises(ValueError):
            grid_level("INT4", 1, scale=0)


class TestWilkinsonCliff(unittest.TestCase):
    def test_fp4_even_rank_power(self):
        # Centre 2 is rank 4 (even) with predecessor 3/2.
        cliff = wilkinson_cliff("FP4_E2M1", F(2))
        self.assertEqual(cliff.d_star, F(1, 4))
        self.assertEqual(cliff.kappa_star, F(8))
        self.assertTrue(cliff.collapse_at_equality)

    def test_fp4_odd_rank(self):
        # Centre 3 is rank 5 (odd) with predecessor 2.
        cliff = wilkinson_cliff("FP4_E2M1", F(3))
        self.assertEqual(cliff.d_star, F(1, 2))
        self.assertEqual(cliff.kappa_star, F(6))
        self.assertFalse(cliff.collapse_at_equality)

    def test_fp4_subnormal_and_floor(self):
        # Centre 1/2 is the least positive subnormal, rank 1 (odd), predecessor 0.
        cliff = wilkinson_cliff("FP4_E2M1", F(1, 2))
        self.assertEqual(cliff.d_star, F(1, 4))
        self.assertEqual(cliff.kappa_star, F(2))
        self.assertFalse(cliff.collapse_at_equality)
        # Centre 1 is the least normal floor, rank 2 (even).
        cliff = wilkinson_cliff("FP4_E2M1", F(1))
        self.assertEqual(cliff.d_star, F(1, 4))
        self.assertEqual(cliff.kappa_star, F(4))
        self.assertTrue(cliff.collapse_at_equality)

    def test_fp4_max(self):
        cliff = wilkinson_cliff("FP4_E2M1", F(6))
        self.assertEqual(cliff.d_star, F(1))
        self.assertEqual(cliff.kappa_star, F(6))
        with self.assertRaises(ValueError):
            wilkinson_cliff("FP4_E2M1", F(7))

    def test_normal_power_kappa(self):
        # For normalised powers of two above the floor the half-gap below is
        # 2^(e-p-1), giving kappa_star = 2^(p+1).
        cliff16 = wilkinson_cliff("FP16", F(8))
        self.assertEqual(cliff16.kappa_star, F(2) ** 12)
        cliff32 = wilkinson_cliff("FP32", F(1))
        self.assertEqual(cliff32.kappa_star, F(2) ** 25)

    def test_e4m3_reserved_max(self):
        # 448 is the final finite E4M3 level (rank 126); 480 lies beyond it.
        cliff = wilkinson_cliff("FP8_E4M3", F(448))
        self.assertEqual(cliff.d_star, F(16))
        self.assertEqual(cliff.kappa_star, F(28))
        self.assertTrue(cliff.collapse_at_equality)
        with self.assertRaises(ValueError):
            wilkinson_cliff("FP8_E4M3", F(480))

    def test_reject_unrepresentable_and_domain(self):
        with self.assertRaises(ValueError):
            wilkinson_cliff("FP4_E2M1", F(5, 3))
        with self.assertRaises(ValueError):
            wilkinson_cliff("FP4_E2M1", F(0))
        with self.assertRaises(ValueError):
            wilkinson_cliff("FP4_E2M1", F(-2))
        with self.assertRaises(ValueError):
            wilkinson_cliff("FP4_E2M1", F(1, 16))

    def test_scaled_format(self):
        # With scale 2 the INT4 grid steps by 2: centre 4 is rank 2.
        cliff = wilkinson_cliff("INT4", F(4), scale=F(2))
        self.assertEqual(cliff.d_star, F(1))
        self.assertEqual(cliff.kappa_star, F(4))


class TestWilkinsonPsdGuard(unittest.TestCase):
    def test_initially_safe_returns_zero_attained(self):
        boundary = wilkinson_psd_guard([[F(2), F(1)], [F(1), F(2)]], "INT4")
        self.assertEqual(boundary.infimum, F(0))
        self.assertTrue(boundary.attained)

    def test_constant_2_matrix_open_onset_half(self):
        # All-entries-2 INT4 matrix: singular unshifted, onset at s = 1/2
        # where 5/2 is the exact midpoint of ranks 2 and 3; ordinary
        # tie-to-even rounds down to 2, so the onset is open.
        boundary = wilkinson_psd_guard([[F(2), F(2)], [F(2), F(2)]], "INT4")
        self.assertEqual(boundary.infimum, F(1, 2))
        self.assertFalse(boundary.attained)
        # At the least tick strictly above 1/2 the stored matrix is safe.
        tick = boundary.least_tick(F(1, 4))
        self.assertEqual(tick, F(3, 4))
        d = oracle_quantise(INT4_GRID, F(2) + tick)
        self.assertTrue(oracle_pd_2x2(d, oracle_quantise(INT4_GRID, F(2)), d))
        # At the predecessor tick the matrix is not strictly PD.
        before = tick - F(1, 4)
        d0 = oracle_quantise(INT4_GRID, F(2) + before)
        self.assertFalse(oracle_pd_2x2(d0, oracle_quantise(INT4_GRID, F(2)), d0))

    def test_constant_1_matrix_closed_onset_half(self):
        # All-entries-1 INT4 matrix: at s = 1/2 the midpoint 3/2 ties to the
        # even rank 2, so the onset at 1/2 is attained (closed).
        boundary = wilkinson_psd_guard([[F(1), F(1)], [F(1), F(1)]], "INT4")
        self.assertEqual(boundary.infimum, F(1, 2))
        self.assertTrue(boundary.attained)
        self.assertEqual(boundary.least_tick(F(1, 4)), F(1, 2))
        self.assertEqual(boundary.least_tick(F(1, 2)), F(1, 2))
        self.assertEqual(boundary.least_tick(F(1)), F(1))

    def test_saturation_at_max_diagonal(self):
        # All-entries-7 INT4 matrix can never become strictly diagonally
        # dominant: the diagonal is saturated at the maximum rank 7.
        boundary = wilkinson_psd_guard([[F(7), F(7)], [F(7), F(7)]], "INT4")
        self.assertIsNone(boundary.infimum)
        self.assertFalse(boundary.attained)
        self.assertIsNone(boundary.least_tick(F(1, 4)))

    def test_all_equal_int4_onset_zero_open(self):
        # All-entries-5/2 matrix: ordinary ties round 5/2 down to the even
        # rank 2 leaving the matrix singular, but any positive right-limit
        # shift rounds the diagonal up, so the infimum is 0 unattained.
        boundary = wilkinson_psd_guard([[F(5, 2), F(5, 2)], [F(5, 2), F(5, 2)]], "INT4")
        self.assertEqual(boundary.infimum, F(0))
        self.assertFalse(boundary.attained)
        # Open boundary: least positive tick even for coarse ticks.
        self.assertEqual(boundary.least_tick(F(1, 4)), F(1, 4))
        self.assertEqual(boundary.least_tick(F(2)), F(2))

    def test_positive_epsilon_shifts_boundary(self):
        # With epsilon 1/2 subtracted after quantisation, the constant-2
        # matrix needs quantised diagonal strictly above 5/2.
        boundary = wilkinson_psd_guard(
            [[F(2), F(2)], [F(2), F(2)]], "INT4", epsilon=F(1, 2)
        )
        self.assertEqual(boundary.infimum, F(1, 2))
        self.assertFalse(boundary.attained)

    def test_storage_can_turn_spd_indefinite(self):
        # Unequal-diagonal SPD matrix whose stored zero-shift determinant is
        # negative: storage alone destroys positive-definiteness, and the
        # guard certifies a positive least tick whose predecessor fails.
        for name, grid, g in (("FP4_E2M1", FP4_GRID, F(1, 2)), ("INT4", INT4_GRID, F(1))):
            with self.subTest(name=name):
                a = F(2)
                x, y, z = a - 3 * g / 4, a - 3 * g / 8, a + g / 4
                matrix = ((x, y), (y, z))
                self.assertTrue(oracle_pd_2x2(x, y, z))

                def det(t):
                    return (
                        oracle_quantise(grid, x + t) * oracle_quantise(grid, z + t)
                        - oracle_quantise(grid, y) ** 2
                    )

                self.assertEqual(det(F(0)), -a * g)
                tick = wilkinson_psd_guard(matrix, name).least_tick(g / 8)
                self.assertIsNotNone(tick)
                self.assertGreater(det(tick), F(0))
                self.assertLessEqual(det(tick - g / 8), F(0))

    def test_three_by_three_strict_pd_event(self):
        # INT4 3x3 with positive epsilon: at the onset s = 1/2 the diagonal
        # values 3/2 and 5/2 sit exactly on midpoints. Ordinary ties map the
        # stored-minus-eps diagonal to (1, 1, 1) with unit adjacent links,
        # which is non-PD; on the right limit the diagonal is (1, 2, 2) with
        # determinant 1 and positive pivots, so the onset is open.
        h = ((F(1), F(3, 4), F(1, 4)), (F(3, 4), F(2), F(3, 4)), (F(1, 4), F(3, 4), F(2)))
        boundary = wilkinson_psd_guard(h, "INT4", epsilon=F(1))
        self.assertEqual(boundary, ShiftBoundary(F(1, 2), False))
        tie_stored = (
            (F(1), F(1), F(0)),
            (F(1), F(1), F(1)),
            (F(0), F(1), F(1)),
        )
        det_tie = (
            tie_stored[0][0] * (tie_stored[1][1] * tie_stored[2][2] - tie_stored[1][2] ** 2)
            - tie_stored[0][1] * (tie_stored[1][0] * tie_stored[2][2] - tie_stored[1][2] * tie_stored[2][0])
        )
        self.assertLessEqual(det_tie, F(0))
        right_stored = (
            (F(1), F(1), F(0)),
            (F(1), F(2), F(1)),
            (F(0), F(1), F(2)),
        )
        det_right = (
            right_stored[0][0] * (right_stored[1][1] * right_stored[2][2] - right_stored[1][2] ** 2)
            - right_stored[0][1] * (right_stored[1][0] * right_stored[2][2] - right_stored[1][2] * right_stored[2][0])
        )
        self.assertEqual(det_right, F(1))

    def test_fp64_ejection_search(self):
        # FP64 spacing above 1 is 2^-52, so the midpoint ejection shift of
        # the all-entries-1 matrix is 2^-53, open because rank of 1 is even.
        boundary = wilkinson_psd_guard(((1, 1), (1, 1)), "FP64")
        self.assertEqual(boundary, ShiftBoundary(F(1, 2 ** 53), False))

    def test_one_by_one_and_fp64(self):
        boundary = wilkinson_psd_guard([[F(1)]], "FP64")
        self.assertEqual(boundary.infimum, F(0))
        self.assertTrue(boundary.attained)
        # Least positive subnormal is exactly representable in FP64.
        tiny = wilkinson_psd_guard([[F(2) ** -1074]], "FP64")
        self.assertEqual(tiny.infimum, F(0))
        # Positive epsilon on a 1x1 matrix: need stored diagonal above eps.
        eps = wilkinson_psd_guard([[F(1)]], "INT4", epsilon=F(1))
        self.assertEqual(eps.infimum, F(1, 2))
        self.assertTrue(eps.attained)
        # Epsilon beyond saturation can never certify.
        doomed = wilkinson_psd_guard([[F(1)]], "INT4", epsilon=F(8))
        self.assertIsNone(doomed.infimum)

    def test_fixed_scale_guard(self):
        # With scale 2 the INT4 grid steps by 2: the all-entries-4 matrix
        # has its midpoint crossing at s = 1 (value 5 is the midpoint of
        # levels 4 and 6).
        boundary = wilkinson_psd_guard([[F(4), F(4)], [F(4), F(4)]], "INT4", scale=F(2))
        self.assertEqual(boundary.infimum, F(1))
        self.assertFalse(boundary.attained)

    def test_invalid_shapes_and_domain(self):
        with self.assertRaises(ValueError):
            wilkinson_psd_guard([], "INT4")
        with self.assertRaises(ValueError):
            wilkinson_psd_guard([[F(1), F(0)]], "INT4")
        with self.assertRaises(ValueError):
            wilkinson_psd_guard([[F(1), F(1)], [F(0), F(1)]], "INT4")
        with self.assertRaises(ValueError):
            wilkinson_psd_guard([[F(-1)]], "INT4")
        with self.assertRaises(ValueError):
            wilkinson_psd_guard([[F(1)]], "INT4", epsilon=F(-1))
        with self.assertRaises(ValueError):
            wilkinson_psd_guard([[F(1)]], "NO_SUCH_FORMAT")
        with self.assertRaises(ValueError):
            ShiftBoundary(F(0), True).least_tick(F(0))
        with self.assertRaises(TypeError):
            wilkinson_psd_guard([[True]], "INT4")


class TestMixedPrecisionDp(unittest.TestCase):
    def test_weighted_tie_lex_least(self):
        # weights (2,2), budget 7, sensitivities (16,1), menu 0..3.
        # The real-valued optimum (11/4, 3/4) rounds to spend 8 (infeasible);
        # the discrete optimum ties (3,0) and (2,1) at cost 5/4, and the
        # lexicographically least vector (2,1) wins. Both beat uniform (1,1)
        # at cost 17/4.
        self.assertGreater(2 * sum(map(round, (F(11, 4), F(3, 4)))), 7)
        out = allocate_mixed_precision_dp([2, 2], [F(16), F(1)], 7, [0, 1, 2, 3])
        self.assertIsInstance(out, Allocation)
        self.assertEqual(out.bits, (2, 1))
        self.assertEqual(out.cost, F(5, 4))
        self.assertEqual(out.slack, 1)
        self.assertEqual(out.ratio_upper, 4)
        uniform_cost = F(16) / 4 + F(1) / 4
        self.assertLess(out.cost, uniform_cost)

    def test_exhaustive_oracle_agreement(self):
        cases = [
            ([1, 2], [F(4), F(9)], 5, [[0, 1, 2], [0, 1, 2]]),
            ([2, 3, 1], [F(16), F(8), F(2)], 9, [[0, 1, 2, 3], [0, 1], [0, 1, 2]]),
            ([1, 1, 1], [F(5), F(5), F(5)], 4, [[0, 1, 2], [0, 1, 2], [0, 1, 2]]),
            ([3, 2], [F(7), F(11)], 6, [0, 1, 2, 3]),
        ]
        for weights, cs, budget, menu in cases:
            menus = [tuple(menu)] * len(weights) if all(isinstance(v, int) for v in menu) else [tuple(m) for m in menu]
            oracle = brute_force_allocation(weights, cs, budget, menus)
            self.assertIsNotNone(oracle)
            _, combo, spend, cost = oracle
            out = allocate_mixed_precision_dp(weights, cs, budget, menu)
            self.assertEqual(out.bits, tuple(combo), msg=f"{weights} {budget}")
            self.assertEqual(out.cost, cost)
            self.assertEqual(out.slack, budget - spend)

    def test_sparse_menus(self):
        # Non-contiguous menus are valid; the envelope ratio is 4^g for the
        # largest adjacent gap g.
        menus = [(0, 2, 5), (1, 4)]
        out = allocate_mixed_precision_dp([1, 3], [F(5), F(1)], 8, menus)
        oracle = brute_force_allocation([1, 3], [F(5), F(1)], 8, menus)
        self.assertIsNotNone(oracle)
        self.assertEqual(out.bits, tuple(oracle[1]))
        self.assertEqual(out.cost, oracle[3])
        self.assertEqual(out.slack, 8 - oracle[2])
        self.assertEqual(out.ratio_upper, 64)
        # Unsorted shared sparse menu with duplicates normalises to (2, 4, 8);
        # budget 6 prices out level 8, and the gap 4 gives ratio 256.
        out2 = allocate_mixed_precision_dp([1], [F(1)], 6, [8, 2, 4, 4])
        self.assertEqual(out2.bits, (4,))
        self.assertEqual(out2.ratio_upper, 256)

    def test_heterogeneous_menus(self):
        out = allocate_mixed_precision_dp([1, 2], [F(16), F(1)], 4, [[0, 1, 2, 3], [0, 1]])
        oracle = brute_force_allocation([1, 2], [F(16), F(1)], 4, [(0, 1, 2, 3), (0, 1)])
        self.assertEqual(out.bits, tuple(oracle[1]))
        self.assertEqual(out.cost, oracle[3])

    def test_all_fixed_ratio_one(self):
        out = allocate_mixed_precision_dp([1, 1], [F(16), F(1)], 3, [[2], [1]])
        self.assertEqual(out.bits, (2, 1))
        self.assertEqual(out.cost, F(5, 4))
        self.assertEqual(out.slack, 0)
        self.assertEqual(out.ratio_upper, 1)

    def test_infeasible_budget(self):
        with self.assertRaises(ValueError):
            allocate_mixed_precision_dp([2, 2], [F(1), F(1)], 1, [[1, 2], [1, 2]])
        with self.assertRaises(ValueError):
            allocate_mixed_precision_dp([1], [F(1)], 0, [1, 2])

    def test_dp_validation(self):
        with self.assertRaises(ValueError):
            allocate_mixed_precision_dp([], [], 0, [0])
        with self.assertRaises(ValueError):
            allocate_mixed_precision_dp([1, -1], [F(1), F(1)], 2, [0, 1])
        with self.assertRaises(ValueError):
            allocate_mixed_precision_dp([1], [F(0)], 2, [0, 1])
        with self.assertRaises(ValueError):
            allocate_mixed_precision_dp([1, 1], [F(1)], 2, [0, 1])
        with self.assertRaises(ValueError):
            allocate_mixed_precision_dp([1], [F(1)], -1, [0, 1])
        with self.assertRaises(ValueError):
            allocate_mixed_precision_dp([1], [F(1)], 2, [])
        with self.assertRaises(ValueError):
            allocate_mixed_precision_dp([1, 1], [F(1), F(1)], 2, [[0, 1]])
        with self.assertRaises(TypeError):
            allocate_mixed_precision_dp([True], [F(1)], 2, [0, 1])
        with self.assertRaises(TypeError):
            allocate_mixed_precision_dp([F(1, 2)], [F(1)], 2, [0, 1])
        with self.assertRaises(ValueError):
            allocate_mixed_precision_dp([1], [F(1)], 2, [-1, 0])


if __name__ == "__main__":
    unittest.main()
