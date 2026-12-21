"""Independent rational checks for bit exchanges, box cuts, pages and stability."""

import math
import sys
import unittest
from fractions import Fraction as Q
from itertools import permutations, product
from pathlib import Path

# Isolated script runs omit both the checkout and PYTHONPATH.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from siliquant.asym_kv_allocator import (
    attention_topk_box_radius,
    compare_page_rounding,
    coupled_kronecker_ms_check,
    nonlinear_asymmetric_boundary_check,
    plan_heterogeneous_kv_pages,
    self_test,
    tangent_asymmetric_allocation_check,
)


class AllocationTests(unittest.TestCase):
    def test_both_directions_against_direct_losses(self):
        for a, b, r in product((0, 1, 4, 5, 16, 17), (0, 1, 4, 5, 16, 17), (1, 2)):
            result = tangent_asymmetric_allocation_check(a, b, r)
            direct = tuple(Q(a, 4 ** (3 + x)) + Q(b, 4 ** (3 - x)) for x in (0, r, -r))
            self.assertEqual(
                (result.symmetric, result.key_heavy, result.value_heavy),
                tuple(64 * loss for loss in direct),
            )
            self.assertEqual(
                result.regime,
                ("symmetric", "key-heavy", "value-heavy")[direct.index(min(direct))],
            )

    def test_exact_exchange_ties(self):
        for r in (1, 3, 9):
            for a, b in ((4**r, 1), (1, 4**r), (0, 0)):
                result = tangent_asymmetric_allocation_check(a, b, r)
                self.assertEqual(result.regime, "symmetric")
                self.assertEqual(min(result.key_heavy, result.value_heavy), result.symmetric)

    def test_no_rounding_at_large_exponents(self):
        epsilon = Q(1, 2**1200)
        result = tangent_asymmetric_allocation_check(4 + epsilon, 1, 1)
        self.assertEqual(result.regime, "key-heavy")
        self.assertEqual(result.symmetric - result.key_heavy, 3 * epsilon / 4)

    def test_binary_floats_keep_their_stored_value(self):
        result = tangent_asymmetric_allocation_check(0.4, Q(1, 10), 1)
        self.assertEqual(result.regime, "key-heavy")
        self.assertEqual(result.symmetric, Q.from_float(0.4) + Q(1, 10))
        self.assertEqual(tangent_asymmetric_allocation_check(0.4, 0.1, 1).regime, "symmetric")

    def test_nonlinear_boundary_and_neighbours(self):
        for delta in (-Q(1, 2**90), Q(0), Q(1, 2**90)):
            # 2/64 * (4*3/4 - 1/2) = 5/64.
            result = nonlinear_asymmetric_boundary_check(
                Q(6, 64) + delta, Q(1, 64), Q(1, 2), Q(3, 4), 2, 3, 1
            )
            self.assertEqual(result.key_saving, Q(5, 64) + delta)
            self.assertEqual(result.value_penalty, Q(5, 64))
            self.assertEqual(result.symmetric - result.shifted, delta)
            self.assertEqual(result.shift_wins, delta > 0)

    def test_ipr_drop_can_offset_key_risk_increase(self):
        result = nonlinear_asymmetric_boundary_check(0, Q(1, 64), 1, Q(1, 16), 1, 2, 1)
        self.assertEqual(result.value_penalty, -Q(3, 64))
        self.assertEqual(result.key_saving, -Q(1, 64))
        self.assertTrue(result.shift_wins)

    def test_zero_value_scale_and_zero_remaining_bits(self):
        result = nonlinear_asymmetric_boundary_check(2, 1, 1, 1, 0, 2, 2)
        self.assertEqual((result.symmetric, result.shifted), (2, 1))
        self.assertTrue(result.shift_wins)

    def test_centred_sign_errors_by_enumeration(self):
        def mean_risk(bits, value_bits):
            errors = []
            for sign, first, second in product((-1, 1), repeat=3):
                p = (1 + Q(sign, 2**bits)) / 2
                a = 2 + Q(first, 2**value_bits)
                b = -2 + Q(second, 2**value_bits)
                errors.append((p * a + (1 - p) * b) ** 2)
            return sum(errors) / 8

        for r in (1, 2):
            x, y = Q(1, 4**3), Q(1, 4 ** (3 + r))
            result = nonlinear_asymmetric_boundary_check(
                4 * x, 4 * y, (1 + x) / 2, (1 + y) / 2, 1, 3, r
            )
            self.assertEqual(result.symmetric, mean_risk(3, 3))
            self.assertEqual(result.shifted, mean_risk(3 + r, 3 - r))

    def test_midpoint_grid_flat_and_merged_heads(self):
        def midpoint(x, bits):
            step = Q(2, 2**bits)
            return (x // step + Q(1, 2)) * step

        values = Q(31, 32), -Q(1, 32)
        for keys, expected, scale in (
            ((0, 0), (1, 9, 49), 1024),
            ((0, Q(1, 16)), (169, 49, 25), 9216),
        ):
            # Query 16 log(2) gives exact masses 2**(16*k).
            p = 1 / (1 + Q(2) ** int(16 * (keys[1] - keys[0])))
            clean = p * values[0] + (1 - p) * values[1]
            losses = []
            for k, v in ((2, 4), (3, 3), (4, 2)):
                self.assertEqual(midpoint(keys[0], k), midpoint(keys[1], k))
                perturbed = sum(midpoint(x, v) for x in values) / 2
                losses.append((perturbed - clean) ** 2)
            self.assertEqual(losses, [Q(n, scale) for n in expected])

    def test_weight_domains(self):
        for bad in (True, "4", None):
            with self.assertRaises(TypeError):
                tangent_asymmetric_allocation_check(bad, 1, 1)
        for bad in (-1, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                tangent_asymmetric_allocation_check(1, bad, 1)
        for bad in (False, 1.0, Q(1)):
            with self.assertRaises(TypeError):
                tangent_asymmetric_allocation_check(0, 1, bad)
        with self.assertRaises(ValueError):
            tangent_asymmetric_allocation_check(1, 1, 0)

    def test_finite_boundary_domains(self):
        for index, bad in enumerate((-1, -1, 0, Q(11, 10), -1, 0, 4)):
            args = [1, 1, 1, 1, 1, 3, 1]
            args[index] = bad
            with self.assertRaises(ValueError):
                nonlinear_asymmetric_boundary_check(*args)


class AttentionTests(unittest.TestCase):
    def test_distant_rival_and_three_cuts(self):
        q = (2, -1, 1, 0)
        keys = [(x, 0, 0, 0) for x in (5, 4, 2, 0)]
        boxes = [(w,) * 4 for w in (1, 1, 6, 12)]
        for k, expected in enumerate((Q(5, 26), Q(1, 7), Q(1, 18)), 1):
            cut = attention_topk_box_radius(q, keys, boxes, k)
            self.assertEqual(cut.top_indices, tuple(range(k)))
            self.assertEqual(cut.radius, expected)
            self.assertTrue(cut.preserves_topk(expected - Q(1, 2**100)))
            self.assertFalse(cut.preserves_topk(expected))
            self.assertFalse(cut.preserves_topk(expected + Q(1, 2**100)))
        self.assertEqual(attention_topk_box_radius(q, keys, boxes, 1).limiting_pair, (0, 3))

    def test_nonsquare_dimension_against_all_corners(self):
        q = (Q(1, 3), -2, Q(1, 2))
        keys = ((-1, 2, 1), (3, -1, 2), (0, 0, 1))
        boxes = ((2, 3, 4), (1, 0, 2), (1, 2, 0))
        cut = attention_topk_box_radius(q, keys, boxes, 2)
        self.assertEqual(cut.top_indices, (1, 2))
        gaps = []
        for i in cut.top_indices:
            raw_gap = sum(x * (a - b) for x, a, b in zip(q, keys[i], keys[0]))
            max_drop = max(
                sum(q[m] * (z[m] * boxes[0][m] - z[m + 3] * boxes[i][m]) for m in range(3))
                for z in product((-1, 1), repeat=6)
            )
            score_gap_sq = raw_gap**2 / len(q)
            gaps.append((score_gap_sq * len(q) / max_drop**2, (i, 0)))
        self.assertEqual((cut.radius_sq, cut.limiting_pair), min(gaps))

    def test_cut_tie_even_without_perturbation(self):
        for q in ((0,), (1,)):
            cut = attention_topk_box_radius(q, [(1,), (1,)], [(0,), (0,)], 1)
            self.assertEqual(cut.top_indices, (0,))
            self.assertEqual(cut.radius, 0)
            self.assertFalse(cut.preserves_topk(0))

    def test_tie_within_top_set_does_not_break_membership(self):
        cut = attention_topk_box_radius([1], [[2], [0], [2]], [[0], [0], [3]], 2)
        self.assertEqual(cut.top_indices, (0, 2))
        self.assertEqual(cut.limiting_pair, (2, 1))
        self.assertEqual(cut.radius, Q(2, 3))

    def test_unbounded_for_orthogonal_boxes_or_empty_complement(self):
        for k in (1, 2):
            cut = attention_topk_box_radius([0, 1], [(0, 2), (9, 1)], [(8, 0), (3, 0)], k)
            self.assertIsNone(cut.radius_sq)
            self.assertIsNone(cut.limiting_pair)
            self.assertTrue(cut.preserves_topk(10**100))
            with self.assertRaises(ValueError):
                cut.preserves_topk(-1)

    def test_exact_tiny_gap_and_huge_scores(self):
        tiny = Q(1, 2**2000)
        cut = attention_topk_box_radius([1], [[10**500], [10**500 + tiny]], [[1], [0]], 1)
        self.assertEqual(cut.top_indices, (1,))
        self.assertEqual(cut.radius, tiny)

    def test_invalid_cuts_and_boxes(self):
        for args in (
            ([], [[]], [[]], 1),
            ([1], [], [], 1),
            ([1], [[0]], [], 1),
            ([1], [[0, 0]], [[0]], 1),
            ([1], [[0]], [[0, 0]], 1),
            ([0], [[0]], [[-1]], 1),
            ([1], [[0]], [[0]], 0),
            ([1], [[0]], [[0]], 2),
            ([1], [[math.nan]], [[0]], 1),
        ):
            with self.assertRaises(ValueError):
                attention_topk_box_radius(*args)
        with self.assertRaises(TypeError):
            attention_topk_box_radius([1], [[0]], [[0]], True)


class PageTests(unittest.TestCase):
    def test_exhaustive_minimum_at_every_capacity(self):
        menus = [
            [(5, 2), (3, Q(7, 3)), (6, Q(1, 2)), (5, 2)],
            [(7, 1), (1, 5), (4, 2), (4, 3)],
            [(0, 8), (4, 2), (9, 0), (3, 3)],
        ]
        brute = []
        for indices in product(*(range(len(menu)) for menu in menus)):
            chosen = [menu[i] for menu, i in zip(menus, indices)]
            brute.append((sum(x[1] for x in chosen), sum(x[0] for x in chosen), indices))
        for cap in range(4, 24):
            expected = min(row for row in brute if row[1] <= cap)
            plan = plan_heterogeneous_kv_pages(cap, menus)
            self.assertEqual((plan.distortion, plan.used_bytes, plan.option_indices), expected)
            self.assertEqual(plan.charged_bytes, plan.used_bytes)
            self.assertEqual(plan.overflow_bytes, 0)

    def test_ties_by_cost_then_input_indices(self):
        menu = [(3, 0), (1, 1), (2, 0), (2, 0)]
        plan = plan_heterogeneous_kv_pages(3, [menu, menu])
        self.assertEqual(plan.option_indices, (1, 2))
        self.assertEqual(plan_heterogeneous_kv_pages(9, [menu]).option_indices, (2,))

    def test_no_greedy_choice_or_fractional_fill(self):
        plan = plan_heterogeneous_kv_pages(
            10, [[(0, 10), (6, 0)], [(0, 8), (5, 0)], [(0, 8), (5, 0)]]
        )
        self.assertEqual(plan.option_indices, (0, 1, 1))
        self.assertEqual(plan.distortion, 10)
        self.assertEqual(plan.used_bytes, 10)

    def test_empty_and_zero_cost_options(self):
        empty = plan_heterogeneous_kv_pages(0, [])
        self.assertEqual((empty.option_indices, empty.distortion, empty.used_bytes), ((), 0, 0))
        plan = plan_heterogeneous_kv_pages(0, [[(0, 3), (0, 2), (1, 0)]] * 4)
        self.assertEqual(plan.option_indices, (1,) * 4)
        self.assertEqual(plan.distortion, 8)

    def test_sparse_huge_capacity_and_tiny_difference(self):
        cost = 10**30
        plan = plan_heterogeneous_kv_pages(cost, [[(1, 1), (cost, 1 - Q(1, 10**80))]])
        self.assertEqual(plan.option_indices, (1,))
        self.assertLess(plan.distortion, 1)

    def test_infeasible_and_empty_layer(self):
        with self.assertRaises(ValueError):
            plan_heterogeneous_kv_pages(4, [[(3, 0)], [(2, 1)]])
        with self.assertRaises(ValueError):
            plan_heterogeneous_kv_pages(4, [[]])

    def test_invalid_costs_and_losses(self):
        for cost in (Q(2), False, 1.0):
            with self.assertRaises(TypeError):
                plan_heterogeneous_kv_pages(4, [[(cost, 0)]])
            with self.assertRaises(TypeError):
                plan_heterogeneous_kv_pages(cost, [])
        for option in ((-1, 0), (1, -1), (5, math.inf), (2,), (2, 1, 0)):
            with self.assertRaises(ValueError):
                plan_heterogeneous_kv_pages(4, [[option]])
        with self.assertRaises(ValueError):
            plan_heterogeneous_kv_pages(-1, [])

    def test_half_up_and_independent_page_charges(self):
        plans = compare_page_rounding(2, [[(1, 1), (2, 0)]], [Q(3, 2)])
        self.assertEqual(plans.optimal, plans.nearest)
        self.assertEqual(plans.floor.charged_bytes, 2)
        self.assertEqual(plans.floor.used_bytes, 4)
        self.assertEqual(plans.floor.overflow_bytes, 2)
        # Both floor charges vanish, but each choice still needs a page.
        plans = compare_page_rounding(2, [[(1, 3), (2, 0)]] * 2, [Q(1, 4)] * 2)
        self.assertEqual(plans.optimal.distortion, 6)
        self.assertEqual(plans.nearest, plans.floor)
        self.assertEqual(plans.floor.charged_bytes, 0)
        self.assertEqual(plans.floor.overflow_bytes, 2)

    def test_invalid_page_demands(self):
        for pages in ([], [-1], [math.inf]):
            with self.assertRaises(ValueError):
                compare_page_rounding(0, [[(1, 0)]], pages)
        with self.assertRaises(ValueError):
            compare_page_rounding(0, [[(-1, 0)]], [0])

    def test_mixed_page_overflows_across_270_budgets(self):
        def loss(m, bits):
            k, v = bits
            return m * Q(1, 4**k) + (1 + Q(1, 4**k)) * Q(1, 2 * 4**v)

        first = ((2, 2), (3, 2), (4, 2), (3, 3), (4, 3))
        second = ((2, 2), (2, 3), (2, 4), (3, 3), (3, 4))
        # One first-layer page and two second-layer pages per bundle.
        # Skipping a request costs more than all four admitted losses,
        # so the objective maximises admission before minimising loss.
        menu = [(0, 100000)]
        for a, b in product(first, second):
            size = 3 * 64 + 32 * (sum(a) + 2 * sum(b))
            risk = 32768 * (loss(4, a) + 2 * loss(Q(1, 4), b))
            menu.append((size, risk))
        self.assertLess(4 * max(risk for _, risk in menu[1:]), menu[0][1])
        pages = [Q(t, 16) for t in (9, 21, 39, 57)]
        overflow = [0, 0, 0]
        used = [0, 0, 0]
        for cap in range(1, 271):
            plans = compare_page_rounding(32 * cap, [menu] * 4, pages)
            for i, plan in enumerate((plans.optimal, plans.nearest, plans.floor)):
                true_bytes = sum(
                    j * menu[index][0] for j, index in enumerate(plan.option_indices, 1)
                )
                self.assertEqual(plan.used_bytes, true_bytes)
                self.assertLessEqual(plan.charged_bytes, 32 * cap)
                self.assertEqual(plan.overflow_bytes, max(0, true_bytes - 32 * cap))
                if true_bytes > 32 * cap:
                    overflow[i] += 1
                else:
                    used[i] += true_bytes // 32
            if cap == 225:
                self.assertEqual(plans.optimal.option_indices, (24, 22, 12, 12))
                self.assertEqual(plans.optimal.distortion, 10098)
        self.assertEqual(overflow, [0, 252, 269])
        self.assertEqual(used, [35470, 270, 270])


class CoupledTests(unittest.TestCase):
    base = ((Q(1, 2), 1), (0, Q(1, 2)))
    correction = ((0, 0), (Q(3, 8), -Q(1, 2)))
    zero = ((0, 0), (0, 0))

    def test_noncommuting_witness(self):
        result = coupled_kronecker_ms_check(self.base, self.correction, Q(3, 4), 4)
        self.assertTrue(result.noncommuting)
        self.assertEqual(result.det_i_minus_m2, -Q(99, 1024))
        self.assertEqual(result.diagonal_ms, Q(3, 4))
        self.assertTrue(result.diagonal_misses_instability)
        self.assertFalse(result.stable)
        self.assertEqual(result.row_sum_bound, Q(39, 16))

    def test_removing_shear_restores_diagonal_cut(self):
        f = ((Q(1, 2), 0), (0, Q(1, 2)))
        for p in (Q(3, 4), Q(4, 5), Q(5, 6)):
            ms = coupled_kronecker_ms_check(f, self.correction, p, 1 / (1 - p))
            self.assertTrue(all(ms.m2[i][j] == 0 for i in range(4) for j in range(i + 1, 4)))
            self.assertFalse(ms.noncommuting)
            self.assertEqual(ms.stable, p < Q(4, 5))
            self.assertFalse(ms.diagonal_misses_instability)

    def test_coupled_boundary_to_arbitrary_precision(self):
        for offset in (-Q(1, 10**60), Q(0), Q(1, 10**60)):
            p = Q(11, 16) + offset
            ms = coupled_kronecker_ms_check(self.base, self.correction, p, 1 / (1 - p))
            self.assertEqual(ms.det_i_minus_m2, Q(1089, 4096) * (1 - Q(5, 11) * p / (1 - p)))
            self.assertEqual(ms.stable, offset < 0)
            self.assertEqual(ms.lyapunov is None, offset == 0)
            self.assertTrue(ms.noncommuting)

    def test_path_expansion_matches_lift(self):
        def apply(matrix, vector):
            return tuple(sum(a * b for a, b in zip(row, vector)) for row in matrix)

        # Direct propagation of all paths uses only two-dimensional states.
        p = Q(3, 4)
        hit = ((Q(1, 2), 1), (Q(3, 2), -Q(3, 2)))
        ms = coupled_kronecker_ms_check(self.base, self.correction, p, 4)
        paths = [(1, (0, 1))]
        lifted = (0, 0, 0, 1)
        for _ in range(5):
            paths = [
                (weight * probability, apply(matrix, x))
                for weight, x in paths
                for probability, matrix in ((p, self.base), (1 - p, hit))
            ]
            lifted = apply(ms.m2, lifted)
            direct = tuple(
                sum(w * x[i] * x[j] for w, x in paths) for i, j in product(range(2), repeat=2)
            )
            self.assertEqual(lifted, direct)

    def test_determinant_against_permutation_expansion(self):
        for f, k, p, s in (
            (self.base, self.correction, Q(1, 5), -3),
            (((1, 1), (1, 0)), self.zero, 1, 0),  # zero leading pivot
            (((0, 2), (-1, 0)), self.base, Q(3, 8), Q(2, 3)),
            (((1, 0), (0, 1)), self.zero, 0, 1),
        ):
            ms = coupled_kronecker_ms_check(f, k, p, s)
            det = 0
            for perm in permutations(range(4)):
                inversions = sum(a > b for i, a in enumerate(perm) for b in perm[i + 1 :])
                det += (-1) ** inversions * math.prod(
                    int(i == j) - ms.m2[i][j] for i, j in enumerate(perm)
                )
            self.assertEqual(ms.det_i_minus_m2, det)

    def test_lyapunov_solution_when_row_sum_exceeds_one(self):
        ms = coupled_kronecker_ms_check(self.base, self.correction, Q(1, 2), 2)
        self.assertGreater(ms.row_sum_bound, 1)
        self.assertTrue(ms.stable)
        a, b = ms.lyapunov
        self.assertEqual(a[1], b[0])
        v = a + b
        self.assertEqual(
            tuple(x - sum(m * y for m, y in zip(row, v)) for x, row in zip(v, ms.m2)),
            (1, 0, 0, 1),
        )

    def test_positive_determinant_can_be_unstable(self):
        ms = coupled_kronecker_ms_check(((2, 0), (0, 2)), self.zero, 1, 0)
        self.assertEqual(ms.det_i_minus_m2, 81)
        self.assertFalse(ms.stable)

    def test_probability_endpoints_and_zero_gain(self):
        correction = ((2, 0), (0, 2))
        for p, gain in ((0, Q(1, 4)), (0, 0), (1, 100)):
            ms = coupled_kronecker_ms_check(self.zero, correction, p, gain)
            self.assertTrue(ms.stable)
            self.assertFalse(ms.noncommuting)
            self.assertEqual(ms.row_sum_bound, (1 - p) * (2 * gain) ** 2)

    def test_shapes_and_domain(self):
        for bad in ([], [[1], [2]], [[1, 0], [2, 3, 4]]):
            with self.assertRaises(ValueError):
                coupled_kronecker_ms_check(bad, self.zero, 0, 1)
            with self.assertRaises(ValueError):
                coupled_kronecker_ms_check(self.zero, bad, 0, 1)
        for p in (-1, Q(11, 10), math.inf):
            with self.assertRaises(ValueError):
                coupled_kronecker_ms_check(self.zero, self.zero, p, 1)
        with self.assertRaises(ValueError):
            coupled_kronecker_ms_check(self.base, self.correction, 0, math.nan)
        with self.assertRaises(TypeError):
            coupled_kronecker_ms_check(self.base, self.correction, True, 1)


class EntrypointTests(unittest.TestCase):
    def test_exact_witnesses(self):
        self.assertGreater(self_test(), 0)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = suite.run(unittest.TestResult())
    if not result.wasSuccessful():
        for case, detail in result.errors + result.failures:
            print(case, detail, file=sys.stderr)
        raise SystemExit(1)
    print(f"PASS {result.testsRun} tests")
