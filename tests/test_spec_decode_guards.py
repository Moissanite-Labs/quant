# SPDX-License-Identifier: Apache-2.0
"""Independent overlap, speed and exhaustive page-allocation checks."""

import math
import sys
import unittest
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from random import Random

# Isolated script runs omit the checkout from the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from siliquant import spec_decode_guards as guards

sys.path.pop(0)


def winners(logits):
    peak = max(logits)
    return {i for i, x in enumerate(logits) if x == peak}


def overlap(first, second):
    return sum(map(min, first, second))


def emissions(alpha, gamma):
    return sum(alpha**j for j in range(gamma + 1))


class TiltTests(unittest.TestCase):
    def test_sharp_swap(self):
        result = guards.evaluate_tilt(3, (Q(1, 4), Q(3, 4)), (3, Q(1, 3)))
        self.assertEqual(result.draft, (Q(3, 4), Q(1, 4)))
        self.assertEqual(result.tv, Q(1, 2))
        self.assertEqual(result.acceptance, Q(1, 2))
        self.assertTrue(result.attained)

    def test_balanced_needs_normalisation(self):
        result = guards.evaluate_tilt(3, (Q(1, 2),) * 2, (3, Q(1, 3)))
        self.assertEqual(result.draft, (Q(9, 10), Q(1, 10)))
        self.assertEqual(result.tv, Q(2, 5))
        self.assertEqual(result.bound, Q(1, 2))
        self.assertFalse(result.attained)

    def test_unit_tilt_and_zero_mass(self):
        p = (0, Q(1, 3), Q(2, 3))
        result = guards.evaluate_tilt(1, p, (1, 1, 1))
        self.assertEqual(result.draft, p)
        self.assertTrue(result.attained)
        self.assertEqual(result.acceptance, 1)

    def test_simplex_grid_including_equality_cases(self):
        for t in (Q(3, 2), Q(2), Q(3), Q(7)):
            for i in range(9):
                for j in range(9 - i):
                    p = (Q(i, 8), Q(j, 8), Q(8 - i - j, 8))
                    for r in product((1 / t, 1, t), repeat=3):
                        result = guards.evaluate_tilt(t, p, r)
                        self.assertEqual(result.acceptance, overlap(p, result.draft))
                        self.assertLessEqual(result.tv, (t - 1) / (1 + t))
                        high = sum(x for x, y in zip(p, r, strict=True) if y == t)
                        ends = all(x == 0 or y != 1 for x, y in zip(p, r, strict=True))
                        self.assertEqual(result.attained, ends and high == 1 / (1 + t))

    def test_float_ceiling_is_tight_and_conservative(self):
        for t in (1, 1 + Q(1, 10**400), math.nextafter(1, 2), 2, 3, 1e300, 10**500):
            bound = (Q(t) - 1) / (Q(t) + 1)
            out = guards.tv_acceptance_bound_float(t)
            self.assertGreaterEqual(out, bound)
            self.assertLess(math.nextafter(out, -math.inf), bound)
            self.assertLessEqual(out, 1)

    def test_invalid_tilt_or_law(self):
        for p, r in (
            ((), ()),
            ((1,), ()),
            ((1, 1), (1, 1)),
            ((-1, 2), (1, 1)),
            ((1,), (Q(1, 3) - Q(1, 10**50),)),
            ((1,), (3 + Q(1, 10**50),)),
        ):
            with self.subTest(p=p, r=r), self.assertRaises(ValueError):
                guards.evaluate_tilt(3, p, r)
        for t in (-1, 0, Q(99, 100)):
            with self.assertRaises(ValueError):
                guards.tv_acceptance_bound_rational(t)


class GreedyTests(unittest.TestCase):
    def test_uniform_tie_limits(self):
        logits = list(product(range(3), repeat=3))
        for x, y in product(logits, repeat=2):
            a, b = winners(x), winners(y)
            p = [Q(int(i in a), len(a)) for i in range(3)]
            q = [Q(int(i in b), len(b)) for i in range(3)]
            self.assertEqual(guards.greedy_acceptance_exact(a, b), overlap(p, q))

    def test_duplicate_labels_are_set_members(self):
        self.assertEqual(guards.greedy_acceptance_exact([2, 2], [1, 2, 3]), Q(1, 3))

    def test_empty_argmax(self):
        for a, b in (([], [1]), ([1], []), ([], [])):
            with self.assertRaises(ValueError):
                guards.greedy_acceptance_exact(a, b)

    def test_box_corners(self):
        for x in product(range(3), repeat=3):
            a = winners(x)
            if len(a) != 1:
                continue
            gap = max(x) - sorted(x)[-2]
            for eps in (0, Q(1, 2), 1, Q(3, 2)):
                corners = [
                    winners([u + v for u, v in zip(x, d, strict=True)])
                    for d in product((-eps, eps), repeat=3)
                ]
                result = guards.greedy_box_safety_check(gap, eps)
                self.assertEqual(result.safe, all(b == a for b in corners))
                self.assertEqual(result.flip_possible, any(a.isdisjoint(b) for b in corners))
                self.assertEqual(result.margin, gap - 2 * eps)

    def test_equality_permits_tie_only(self):
        result = guards.greedy_box_safety_check(Q(2, 7), Q(1, 7))
        self.assertTrue(result.tie_possible)
        self.assertFalse(result.safe)
        self.assertFalse(result.flip_possible)
        self.assertEqual(guards.greedy_acceptance_exact({0}, {0, 1}), Q(1, 2))

    def test_both_sides_of_boundary(self):
        tiny = Q(1, 10**100)
        self.assertTrue(guards.greedy_box_safety_check(2 + tiny, 1).safe)
        self.assertTrue(guards.greedy_box_safety_check(2 - tiny, 1).flip_possible)
        self.assertFalse(guards.greedy_box_safety_check(0, 0).safe)

    def test_invalid_box(self):
        for gap, eps in ((-1, 1), (1, -1)):
            with self.assertRaises(ValueError):
                guards.greedy_box_safety_check(gap, eps)


class SpeedTests(unittest.TestCase):
    def test_direct_sum_and_strict_win(self):
        for i, j in product(range(9), range(11)):
            a, c = Q(i, 8), Q(j, 8)
            for g in range(13):
                score = guards.speculative_speedup(a, c, g)
                self.assertIsInstance(score, Q)
                self.assertEqual(score, emissions(a, g) / (1 + g * c))
                self.assertEqual(score > 1, emissions(a, g) - 1 > g * c)

    def test_full_scan_oracle(self):
        for i, j in product(range(9), range(11)):
            a, c = Q(i, 8), Q(j, 8)
            speeds = [emissions(a, g) / (1 + g * c) for g in range(13)]
            for start in (0, 1, 4, 12):
                best = max(range(start, 13), key=speeds.__getitem__)
                result = guards.optimal_lookahead(a, c, 12, min_gamma=start)
                self.assertEqual((result.gamma, result.speedup), (best, speeds[best]))
                self.assertEqual(result.strict_win, speeds[best] > 1)

    def test_int3_beats_int8(self):
        low = guards.optimal_lookahead(Q(3, 4), Q(1, 8), 32)
        high = guards.optimal_lookahead(Q(7, 8), Q(3, 8), 32)
        self.assertEqual((low.gamma, low.speedup), (4, Q(781, 384)))
        self.assertEqual((high.gamma, high.speedup), (4, Q(15961, 10240)))
        self.assertGreater(low.speedup, high.speedup)

    def test_greedy_rounding_cliff(self):
        head = ((Q(3, 7), Q(3, 7), 0), (Q(4, 7), 0, 1))
        target = tuple(sum(row[:2]) for row in head)
        self.assertEqual(target, (Q(6, 7), Q(4, 7)))

        def rounded(levels):
            return tuple(Q(sum(round(v * levels) for v in row[:2]), levels) for row in head)

        self.assertEqual(rounded(7), target)
        self.assertEqual(rounded(1), (0, 1))
        a4, a2 = (
            guards.greedy_acceptance_exact(winners(target), winners(rounded(n))) for n in (7, 1)
        )
        self.assertEqual((a4, a2), (1, 0))
        preserved = guards.optimal_lookahead(a4, Q(1, 5), 4)
        forced = guards.optimal_lookahead(a2, Q(1, 10), 4, min_gamma=1)
        optional = guards.optimal_lookahead(a2, Q(1, 10), 4)
        self.assertEqual((preserved.gamma, preserved.speedup), (4, Q(25, 9)))
        self.assertEqual((forced.gamma, forced.speedup), (1, Q(10, 11)))
        self.assertEqual((optional.gamma, optional.speedup), (0, 1))

    def test_positive_temperature_cliff(self):
        target = (Q(16, 17), Q(1, 17))
        draft = (Q(1, 16385), Q(16384, 16385))
        a = overlap(target, draft)
        self.assertEqual(a, Q(16402, 278545))
        forced = guards.optimal_lookahead(a, Q(1, 10), 4, min_gamma=1)
        self.assertEqual((forced.gamma, forced.speedup), (1, Q(589894, 612799)))
        self.assertEqual(guards.optimal_lookahead(a, Q(1, 10), 4).gamma, 0)

    def test_shortest_peak_and_exact_break_even(self):
        self.assertEqual(guards.optimal_lookahead(1, 1, 12).gamma, 0)
        self.assertEqual(guards.optimal_lookahead(0, 0, 12, min_gamma=1).gamma, 1)
        self.assertEqual(guards.optimal_lookahead(Q(1, 2), Q(1, 5), 12).gamma, 1)
        self.assertEqual(guards.speculative_speedup(Q(1, 2), Q(3, 8), 2), 1)

    def test_large_cap_and_zero_cap(self):
        self.assertEqual(guards.optimal_lookahead(1, 0, 10**12).gamma, 10**12)
        self.assertEqual(guards.optimal_lookahead(0, 1, 10**12).gamma, 0)
        self.assertEqual(guards.optimal_lookahead(1, 0, 0).speedup, 1)

    def test_binary_float_preserved(self):
        a, c = 0.3, 0.1
        self.assertEqual(guards.speculative_speedup(a, c, 2), emissions(Q(a), 2) / (1 + 2 * Q(c)))
        self.assertEqual(guards.optimal_lookahead(a, a, 8).gamma, 0)
        self.assertEqual(guards.optimal_lookahead(a, math.nextafter(a, 0), 8).gamma, 1)

    def test_float_speed_is_tight_and_conservative(self):
        for a, c, g in (
            (1, 0, 10**500),
            (0, 10**500, 1),
            (0, Q(1, 10**100), 1),
            (Q(3, 4), Q(1, 8), 4),
            (Q(1, 2), Q(3, 8), 2),
        ):
            exact = guards.speculative_speedup(a, c, g)
            out = guards.speculative_speedup_float(a, c, g)
            self.assertLessEqual(out, exact)
            self.assertGreater(math.nextafter(out, math.inf), exact)

    def test_bad_rates_and_intervals(self):
        for a, c in ((-1, 0), (1 + Q(1, 10**40), 1), (0, -1)):
            for func in (guards.optimal_lookahead, guards.speculative_speedup):
                with self.assertRaises(ValueError):
                    func(a, c, 2)
        for start, stop in ((-1, 2), (2, 1), (0, -1)):
            with self.assertRaises(ValueError):
                guards.optimal_lookahead(1, 0, stop, min_gamma=start)
        with self.assertRaises(ValueError):
            guards.speculative_speedup(1, 0, -1)


class BurstTests(unittest.TestCase):
    def test_guaranteed_schedule(self):
        rows = [
            [(0, 1), (0, Q(5, 3)), (0, Q(19, 9)), (1, Q(65, 27))],
            [(0, 1), (1, Q(3, 2)), (1, Q(7, 4)), (1, Q(15, 8))],
        ]
        result = guards.plan_verify_burst_lookaheads(1, rows)
        self.assertEqual(result.optimal.lookaheads, (2, 3))
        self.assertEqual(result.optimal.expected_tokens, Q(287, 72))
        self.assertEqual(result.uniform.lookaheads, (2, 2))
        self.assertEqual(result.optimal.expected_tokens - result.uniform.expected_tokens, Q(1, 8))
        self.assertEqual(result.fixed.lookaheads, (3, 3))
        self.assertEqual(result.fixed.overflow, 1)

    def test_relaxed_choices_are_recharged(self):
        result = guards.plan_verify_burst_lookaheads(1, [[(0, 1), (1, 2)]] * 3)
        self.assertEqual(result.optimal.lookaheads, (0, 0, 1))
        self.assertEqual(result.uniform.lookaheads, (0, 0, 0))
        self.assertEqual(result.fluid.charged_pages, 1)
        self.assertEqual(result.nearest.charged_pages, 0)
        for plan in (result.fluid, result.nearest):
            self.assertEqual(plan.lookaheads, (1, 1, 1))
            self.assertEqual(plan.used_pages, 3)
            self.assertEqual(plan.overflow, 2)

    def test_all_budgets_against_exhaustive_search(self):
        # A five-request batch has 5**5 plans. Integer ticks make all 75,000
        # independent scores exact even for four accepted proposals.
        page_table = ((0, 1, 1, 1, 2), (0, 0, 1, 1, 1), (0, 0, 0, 1, 1))
        overflows = [0] * 5
        cases = wins = 0
        gain = Q(0)
        for seed in range(51000, 51024):
            rng = Random(seed)
            rates = [rng.randrange(9) for _ in range(5)]
            slack = [rng.randrange(3) for _ in rates]
            ticks = [
                [sum(n**j * 8 ** (4 - j) for j in range(g + 1)) for g in range(5)] for n in rates
            ]
            rows = [
                list(zip(page_table[s], [Q(v, 4096) for v in row], strict=True))
                for s, row in zip(slack, ticks, strict=True)
            ]
            candidates = {}
            for gs in product(range(5), repeat=5):
                slots = [max(0, g - s) for g, s in zip(gs, slack, strict=True)]
                pages = sum((n + 2) // 3 for n in slots)
                nearest = sum((n + 1) // 3 for n in slots)
                work = sum(row[g] for row, g in zip(ticks, gs, strict=True))
                candidates[gs] = (pages, nearest, sum(slots), work)

            # Stable sorting preserves the original lexicographic tie order.
            ranked = sorted(candidates, key=lambda gs: -candidates[gs][3])
            uniform = [gs for gs in ranked if len(set(gs)) == 1]
            for cap in range(1 + candidates[(4,) * 5][0]):
                cases += 1
                result = guards.plan_verify_burst_lookaheads(cap, rows)
                expected = (
                    next(gs for gs in ranked if candidates[gs][0] <= cap),
                    next(gs for gs in uniform if candidates[gs][0] <= cap),
                    (3,) * 5,
                    next(gs for gs in ranked if candidates[gs][2] <= 3 * cap),
                    next(gs for gs in ranked if candidates[gs][1] <= cap),
                )
                plans = (result.optimal, result.uniform, result.fixed, result.fluid, result.nearest)
                for i, (plan, gs) in enumerate(zip(plans, expected, strict=True)):
                    used, nearest, slots, work = candidates[gs]
                    self.assertEqual(plan.lookaheads, gs, (seed, cap, i))
                    self.assertEqual(plan.used_pages, used)
                    self.assertEqual(
                        plan.charged_pages, (used, used, used, Q(slots, 3), nearest)[i]
                    )
                    self.assertEqual(plan.expected_tokens, Q(work, 4096))
                    self.assertEqual(plan.overflow, max(0, used - cap))
                    overflows[i] += int(plan.overflow > 0)
                delta = result.optimal.expected_tokens - result.uniform.expected_tokens
                wins += int(delta > 0)
                gain += delta
        self.assertEqual(cases, 184)
        self.assertEqual(overflows, [0, 0, 120, 97, 137])
        self.assertEqual((wins, gain), (159, Q(359899, 1024)))

    def test_arbitrary_ragged_rows(self):
        rows = [
            [(2, Q(8, 3)), (0, 1)],
            [(0, 0), (1, 2), (1, 3), (4, 8)],
            [(1, 1), (0, 1), (0, 2)],
        ]
        for cap in range(8):
            feasible = {}
            for gs in product(*(range(len(row)) for row in rows)):
                selected = [row[g] for row, g in zip(rows, gs, strict=True)]
                if sum(w for w, _ in selected) <= cap:
                    feasible[gs] = sum(v for _, v in selected)
            result = guards.plan_verify_burst_lookaheads(cap, rows)
            self.assertEqual(result.optimal.lookaheads, max(feasible, key=feasible.get))
            self.assertEqual(result.optimal.expected_tokens, max(feasible.values()))
            self.assertEqual(result.optimal.overflow, 0)
            self.assertIsNone(result.fixed)
            self.assertIsNone(result.nearest)
            self.assertIsNone(result.fluid)

    def test_no_uniform_fits(self):
        result = guards.plan_verify_burst_lookaheads(0, [[(1, 2), (0, 1)], [(0, 1), (1, 2)]])
        self.assertIsNone(result.uniform)
        self.assertEqual(result.optimal.lookaheads, (1, 0))

    def test_zero_budget_and_free_slots(self):
        rows = [[(0, 1), (0, Q(3, 2)), (1, 2)]] * 2
        result = guards.plan_verify_burst_lookaheads(0, rows)
        self.assertEqual(result.optimal.lookaheads, (1, 1))
        self.assertEqual(result.optimal, result.uniform)
        self.assertEqual(result.nearest.overflow, 2)
        self.assertEqual(result.fluid.overflow, 0)

    def test_page_size_and_nearest_even(self):
        rows = [[(0, 1), (1, 2), (1, 3), (2, 4)]]
        result = guards.plan_verify_burst_lookaheads(1, rows, page_size=2)
        self.assertEqual(result.nearest.lookaheads, (2,))
        self.assertEqual(result.fixed.overflow, 1)
        self.assertIsNone(guards.plan_verify_burst_lookaheads(1, rows).nearest)

    def test_independent_maxima_fit_large_budget(self):
        rows = [[(0, 1), (2**i, 2), (0, 2)] for i in range(14)]
        result = guards.plan_verify_burst_lookaheads(2**14, rows)
        self.assertEqual(result.optimal.lookaheads, (1,) * 14)
        self.assertEqual(result.optimal.used_pages, 2**14 - 1)

    def test_sparse_capacity_and_exact_margins(self):
        cap = 10**30
        rows = [[(0, 1), (cap, 2 + Q(1, 10**100))], [(0, 1), (1, 2)]]
        result = guards.plan_verify_burst_lookaheads(cap, rows)
        self.assertEqual(result.optimal.lookaheads, (1, 0))
        self.assertEqual(result.optimal.used_pages, cap)

    def test_lexicographic_ties_across_spends(self):
        rows = [[(1, 1), (0, 1)], [(0, 0), (1, 1), (0, 1)]]
        result = guards.plan_verify_burst_lookaheads(1, rows)
        self.assertEqual(result.optimal.lookaheads, (0, 2))
        self.assertEqual(result.uniform.lookaheads, (1, 1))

    def test_empty_batch(self):
        result = guards.plan_verify_burst_lookaheads(0, [])
        self.assertEqual(result.optimal.lookaheads, ())
        self.assertIsInstance(result.optimal.expected_tokens, Q)
        self.assertEqual(result.optimal.expected_tokens, 0)
        self.assertEqual(result.optimal.overflow, 0)

    def test_invalid_or_infeasible_rows(self):
        plan = guards.plan_verify_burst_lookaheads
        for rows in ([[]], [[(-1, 1)]], [[(0, -1)]], [[(1, 1)]] * 2, [[(0, 1, 2)]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                plan(1, rows)
        with self.assertRaises(ValueError):
            plan(-1, [])
        with self.assertRaises(ValueError):
            plan(0, [], page_size=0)


class InputTests(unittest.TestCase):
    def test_nonfinite_and_implicit_conversions(self):
        for x in (math.nan, math.inf, -math.inf, True, "1", None):
            error = ValueError if isinstance(x, float) else TypeError
            with self.assertRaises(error):
                guards.tv_acceptance_bound_float(x)
            with self.assertRaises(error):
                guards.greedy_box_safety_check(1, x)
            with self.assertRaises(error):
                guards.speculative_speedup(x, 0, 0)
            with self.assertRaises(error):
                guards.optimal_lookahead(1, x, 0)
            with self.assertRaises(error):
                guards.plan_verify_burst_lookaheads(0, [[(0, x)]])

    def test_discrete_counts_require_integers(self):
        for x in (1.0, Q(1), True, "1"):
            with self.assertRaises(TypeError):
                guards.speculative_speedup(1, 0, x)
            with self.assertRaises(TypeError):
                guards.optimal_lookahead(1, 0, x)
            with self.assertRaises(TypeError):
                guards.plan_verify_burst_lookaheads(x, [])
            with self.assertRaises(TypeError):
                guards.plan_verify_burst_lookaheads(0, [[(x, 1)]])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = suite.run(unittest.TestResult())
    if not result.wasSuccessful():
        for case, detail in result.errors + result.failures:
            print(case, detail, file=sys.stderr)
        raise SystemExit(1)
    print(f"PASS {result.testsRun} speculative decoding tests")
