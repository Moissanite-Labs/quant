"""Independent corner and assignment searches for the exact router guards."""

import math
import random
import sys
import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from siliquant.moe_router_guards import (
    exact_capacity_assignment_dp,
    fifo_capacity_displacement_check,
    moe_router_box_radius,
    moe_swap_jump_lower_bound,
    recommend_router_preconditioner,
    router_vs_expert_allocation_check,
    self_test,
)


def top_set(scores, k):
    return set(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k])


class RadiusTests(unittest.TestCase):
    def test_index_exchange_reverses_closed_safety(self):
        rows = ((2, 0), (1, 0), (0, -1))
        boxes = ((1, 0), (0, 1), (Q(1, 2), Q(1, 2)))
        for order, kept in (((0, 1, 2), True), ((0, 2, 1), False)):
            result = moe_router_box_radius(
                (2, -1), [rows[i] for i in order], [boxes[i] for i in order], 2
            )
            self.assertEqual(result.top_indices, (0, order[1]))
            self.assertEqual(result.radius, Q(2, 5))
            self.assertEqual(result.limiting_pair, order[1:])
            self.assertEqual(result.boundary_safe, kept)
            self.assertEqual(result.preserves_topk(Q(2, 5)), kept)
            # One attainable corner puts both competing scores at 8/5.
            corner = (4, Q(8, 5), Q(8, 5))
            self.assertEqual(set(result.top_indices) == top_set(corner, 2), kept)

    def test_unsafe_pair_among_simultaneous_cuts(self):
        result = moe_router_box_radius((1,), ((2,), (1,), (2,)), ((1,),) * 3, 2)
        self.assertEqual(result.limiting_pair, (2, 1))
        self.assertTrue(result.preserves_topk(Q(49, 100)))
        self.assertFalse(result.preserves_topk(Q(1, 2)))

    def test_farthest_score_can_limit(self):
        result = moe_router_box_radius((1,), ((7,), (6,), (0,)), ((0,), (1,), (14,)), 1)
        self.assertEqual(result.limiting_pair, (0, 2))
        self.assertEqual(result.radius, Q(1, 2))

    def test_movable_tie(self):
        result = moe_router_box_radius((1,), ((1,), (1,)), ((0,), (1,)), 1)
        self.assertEqual(result.radius, 0)
        self.assertTrue(result.preserves_topk(0))
        self.assertFalse(result.preserves_topk(Q(1, 10**100)))

    def test_permanent_tie_and_other_movable_pair(self):
        result = moe_router_box_radius((1,), ((1,), (1,), (0,)), ((0,), (0,), (2,)), 1)
        self.assertEqual(result.radius, Q(1, 2))
        self.assertTrue(result.boundary_safe)

    def test_no_movable_cut(self):
        for x, k in ((0, 1), (-3, 2)):
            result = moe_router_box_radius((x,), ((1,), (-1,)), ((2,), (3,)), k)
            self.assertIsNone(result.radius)
            self.assertIsNone(result.limiting_pair)
            self.assertTrue(result.preserves_topk(10**500))
            with self.assertRaises(ValueError):
                result.preserves_topk(-1)

    def test_binary_float_on_open_side_of_decimal_cut(self):
        cut = moe_router_box_radius((1,), ((2,), (0,)), ((5,), (0,)), 1)
        self.assertTrue(cut.preserves_topk(Q(2, 5)))
        self.assertFalse(cut.preserves_topk(0.4))
        other = moe_router_box_radius((1.0,), ((0.4,), (0,)), ((1,), (0,)), 1)
        self.assertEqual(other.radius, Q.from_float(0.4))

    def test_invalid_dimensions_and_widths(self):
        for args in (
            ((), ((),), ((),), 1),
            ((0,), (), (), 1),
            ((1,), ((1,),), (), 1),
            ((1,), ((1, 2),), ((1,),), 1),
            ((1,), ((1,),), ((1, 2),), 1),
            ((0,), ((1,),), ((-1,),), 1),
            ((1,), ((1,),), ((1,),), 0),
            ((1,), ((1,),), ((1,),), 2),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                moe_router_box_radius(*args)

    def test_all_corners_of_1458_boxes(self):
        for case in product(range(3), repeat=6):
            scores, widths = case[:3], case[3:]
            rows = [(s,) for s in scores]
            boxes = [(w,) for w in widths]
            for k in (1, 2):
                result = moe_router_box_radius((1,), rows, boxes, k)
                before = top_set(scores, k)
                self.assertEqual(set(result.top_indices), before)
                r = result.radius
                probes = (
                    ((Q(100), True),)
                    if r is None
                    else ((r / 2, True), (r, result.boundary_safe), (r + Q(1, 120), False))
                )
                for scale, expected in probes:
                    # Clear the denominator before sorting each perturbed corner.
                    offsets = [w * scale.numerator for w in widths]
                    base = [s * scale.denominator for s in scores]
                    corners = product(*[(a - b, a + b) for a, b in zip(base, offsets)])
                    safe = all(top_set(c, k) == before for c in corners)
                    self.assertEqual(safe, expected, (case, k, scale))
                    self.assertEqual(result.preserves_topk(scale), safe)


class JumpTests(unittest.TestCase):
    def test_normalised_branch_outputs(self):
        experts = ((2, 1), (3, 4), (0, 0))

        def output(scores):
            selected = top_set(scores, 2)
            mass = sum(1 + scores[i] for i in selected)
            return tuple(
                sum((1 + scores[i]) * experts[i][axis] for i in selected) / mass for axis in (0, 1)
            )

        limit = moe_swap_jump_lower_bound(Q(1, 3), 25)
        self.assertEqual(limit, Q(25, 9))
        for n in range(16):
            t = Q(1, 2**n)
            a = output((3 + 3 * t, 1 + t, 1))
            b = output((3 + 3 * t, 1, 1 + t))
            actual = sum((x - y) ** 2 for x, y in zip(a, b))
            norm = 5 * (2 + t) / (6 + 4 * t)
            self.assertEqual(actual, norm**2)
            self.assertLess(actual, limit)
            self.assertEqual(Q(5, 3) - norm, 5 * t / (18 + 12 * t))

    def test_zero_and_unit_gates(self):
        self.assertEqual(moe_swap_jump_lower_bound(0, 25), 0)
        self.assertEqual(moe_swap_jump_lower_bound(1, 0), 0)
        self.assertEqual(moe_swap_jump_lower_bound(1, Q(1, 7)), Q(1, 7))
        self.assertEqual(moe_swap_jump_lower_bound(0.1, 1), Q.from_float(0.1) ** 2)

    def test_gate_and_norm_domains(self):
        for args in ((-1, 1), (Q(11, 10), 1), (0, -1)):
            with self.assertRaises(ValueError):
                moe_swap_jump_lower_bound(*args)


class AllocationTests(unittest.TestCase):
    def test_three_byte_crossover(self):
        split = (0, 2 * 4200**2)
        aligned = (701**2, 101**2)
        result = router_vs_expert_allocation_check(split, aligned)
        cut = Q(401, 29801)
        self.assertEqual(result.split_mass_threshold, cut)
        for p in (0, cut - Q(1, 10**50), cut, cut + Q(1, 10**50), 1):
            losses = [p * s + (1 - p) * a for s, a in zip(split, aligned)]
            self.assertEqual(result.sse_delta(p), losses[0] - losses[1])
            self.assertEqual(result.router_heavy_wins(p), p > cut)
        self.assertEqual(result.sse_delta(cut), 0)

    def test_reversed_preference(self):
        result = router_vs_expert_allocation_check((4, 1), (1, 2))
        self.assertEqual(result.split_mass_threshold, Q(1, 4))
        self.assertTrue(result.router_heavy_wins(0))
        self.assertFalse(result.router_heavy_wins(Q(1, 4)))
        self.assertFalse(result.router_heavy_wins(1))

    def test_constant_and_out_of_domain_intersections(self):
        for split, aligned, wins in (
            ((1, 1), (0, 0), False),
            ((0, 1), (1, 2), True),
            ((4, 0), (2, 0), False),
        ):
            result = router_vs_expert_allocation_check(split, aligned)
            self.assertIsNone(result.split_mass_threshold)
            self.assertEqual(result.router_heavy_wins(Q(1, 3)), wins)

    def test_endpoint_ties(self):
        for cut in (0, 1):
            result = router_vs_expert_allocation_check((cut, 1), (1 - cut, 1))
            self.assertEqual(result.split_mass_threshold, cut)
            self.assertFalse(result.router_heavy_wins(cut))
            self.assertTrue(result.router_heavy_wins(1 - cut))

    def test_safe_int2_router_counterexample(self):
        half = Q(1, 2)
        box = moe_router_box_radius((1,), ((1,), (-1,)), ((half,), (half,)), 1)
        self.assertEqual(box.radius, 2)
        losses = []
        for levels in (1, 3, 7):
            target = Q(2, 7)
            losses.append(min((target - Q(i, levels)) ** 2 for i in range(-levels, levels + 1)))
        self.assertEqual(losses, [Q(4, 49), Q(1, 441), 0])
        check = router_vs_expert_allocation_check((0, 1), (losses[0], losses[2]))
        self.assertTrue(check.safe_router_counterexample(box, 0))
        self.assertFalse(check.safe_router_counterexample(box, 1))
        self.assertFalse(check.safe_router_counterexample(box, Q(4, 53)))

    def test_sse_alone_does_not_certify_margin(self):
        check = router_vs_expert_allocation_check((1, 0), (1, 0))
        for values, safe in ((((0,), (1,)), False), (((1,), (0,)), True)):
            box = moe_router_box_radius((1,), values, ((1,), (0,)), 1)
            self.assertEqual(check.safe_router_counterexample(box, 0), safe)

    def test_bad_sse_and_masses(self):
        for bad in ((0,), (0, 0, 0), (-1, 0), (0, -1)):
            with self.assertRaises(ValueError):
                router_vs_expert_allocation_check(bad, (1, 1))
        result = router_vs_expert_allocation_check((0, 0), (0, 0))
        for mass in (-1, 2):
            with self.assertRaises(ValueError):
                result.router_heavy_wins(mass)


def exhaustive_assignments(scores, caps, k):
    """Enumerate whole paths, including every partial group and the empty set."""
    options = []
    for row in scores:
        options.append(
            [
                (group, sum(row[j] for j in group))
                for size in range(k + 1)
                for group in combinations(range(len(caps)), size)
            ]
        )
    best = (0, 0)
    for path in product(*options):
        edges = [j for group, _ in path for j in group]
        if all(edges.count(j) <= c for j, c in enumerate(caps)):
            best = max(best, (sum(value for _, value in path), len(edges)))
    return best


class CapacityTests(unittest.TestCase):
    def test_displacement_by_one_changed_score(self):
        eps = Q(1, 1024)
        self.assertEqual((1 + eps) - (1 - eps), Q(1, 512))
        victim = (5, 1)
        self.assertEqual(victim[0] - victim[1], 4)
        weighted = tuple(9 * v for v in victim)
        before = exact_capacity_assignment_dp(((1, 1 + eps), weighted), (1, 1))
        after = exact_capacity_assignment_dp(((1, 1 - eps), weighted), (1, 1))
        self.assertTrue(fifo_capacity_displacement_check(1, 0, 1, 0))
        self.assertEqual(before.fifo_assignment, ((1,), (0,)))
        self.assertEqual(after.fifo_assignment, ((0,), ()))
        self.assertEqual(after.nearest_assignment, ((0,), (1,)))
        self.assertEqual(after.assignment, ((1,), (0,)))
        self.assertEqual(after.ideal_utility, 46)
        self.assertEqual((after.fifo_regret, after.nearest_regret, after.regret), (45, 36, eps))
        self.assertEqual(after.overflow_violations, 0)

    def test_displacement_endpoints_and_cancellation(self):
        for cap, prior, adds in product(range(5), repeat=3):
            for removals in range(prior + 1):
                before = ["old"] * prior + ["victim"]
                after = ["old"] * (prior - removals) + ["new"] * adds + ["victim"]
                expected = "victim" in before[:cap] and "victim" not in after[:cap]
                self.assertEqual(
                    fifo_capacity_displacement_check(cap, prior, adds, removals), expected
                )

    def test_impossible_counts(self):
        for args in ((-1, 0, 0, 0), (1, -1, 0, 0), (1, 0, -1, 0), (1, 0, 1, -1), (1, 1, 1, 2)):
            with self.assertRaises(ValueError):
                fifo_capacity_displacement_check(*args)

    def test_nearest_can_make_a_chain_worse(self):
        scores = ((10, 9, 0), (30, 0, 27), (0, 0, 90))
        result = exact_capacity_assignment_dp(scores, (1, 1, 1))
        self.assertEqual((result.fifo_regret, result.nearest_regret, result.regret), (30, 93, 1))
        self.assertEqual(result.assignment, ((1,), (0,), (2,)))

    def test_top_two_needs_a_reassignment(self):
        scores = ((8, 9, 7), (24, 27, 0), (90, 9, 81))
        result = exact_capacity_assignment_dp(scores, (2, 2, 2), 2)
        self.assertEqual((result.fifo_regret, result.nearest_regret, result.regret), (90, 90, 1))
        self.assertEqual(result.assignment, ((1, 2), (0, 1), (0, 2)))
        self.assertEqual(result.loads, (2, 2, 2))

    def test_utility_precedes_number_served(self):
        scores = ((1, 1, 0), (1, 1, 0), (0, 0, 1))
        result = exact_capacity_assignment_dp(scores, (2, 2, 2), 2)
        self.assertEqual(result.regret, 0)
        self.assertEqual(result.loads, (2, 2, 1))
        self.assertEqual(result.assignment, ((0, 1), (0, 1), (2,)))

    def test_zero_gain_still_fills_a_slot(self):
        scores = ((0, 0, 0),) * 3
        result = exact_capacity_assignment_dp(scores, (1, 2, 3), 2)
        self.assertEqual(result.loads, (1, 2, 3))
        self.assertEqual(result.regret, 0)
        self.assertEqual(result, exact_capacity_assignment_dp(scores, (1, 2, 3), 2))

    def test_empty_batch_and_no_capacity(self):
        empty = exact_capacity_assignment_dp((), (0, 2))
        self.assertEqual(empty.assignment, ())
        self.assertEqual(empty.loads, (0, 0))
        none = exact_capacity_assignment_dp(((4, 5), (7, 8)), (0, 0))
        self.assertEqual(none.assignment, ((), ()))
        self.assertEqual(none.regret, 13)

    def test_fractional_scores_distinguish_tiny_advantage(self):
        eps = Q(1, 10**75)
        scores = ((Q(1, 3), Q(1, 4)), (Q(1, 3) + eps, Q(1, 4)))
        result = exact_capacity_assignment_dp(scores, (1, 1))
        self.assertEqual(result.assignment, ((1,), (0,)))
        self.assertEqual(result.regret, Q(1, 12))
        self.assertEqual(result.nearest_regret - result.regret, eps)

    def test_invalid_score_matrices(self):
        for args in (
            ((), (), 1),
            (((1,),), (1,), 0),
            (((1,),), (1,), 2),
            (((1, 0), (1,)), (1, 1), 1),
            (((1,),), (-1,), 1),
            (((-1,),), (0,), 1),
        ):
            with self.assertRaises(ValueError):
                exact_capacity_assignment_dp(*args)

    def check_optimum(self, scores, caps, k, expected):
        result = exact_capacity_assignment_dp(scores, caps, k)
        ideal = sum(sum(sorted(row, reverse=True)[:k]) for row in scores)
        self.assertEqual(result.ideal_utility, ideal)
        self.assertEqual(result.overflow_violations, 0)
        for path, loss in (
            (result.assignment, result.regret),
            (result.nearest_assignment, result.nearest_regret),
            (result.fifo_assignment, result.fifo_regret),
        ):
            loads = [0] * len(caps)
            gain = 0
            for row, group in zip(scores, path, strict=True):
                self.assertEqual(len(set(group)), len(group))
                self.assertLessEqual(len(group), k)
                for j in group:
                    self.assertIn(j, range(len(caps)))
                    loads[j] += 1
                    self.assertLessEqual(loads[j], caps[j])
                    gain += row[j]
            self.assertEqual(ideal - gain, loss)
            self.assertGreaterEqual(loss, result.regret)
            if path == result.assignment:
                self.assertEqual(result.loads, tuple(loads))
                self.assertEqual((gain, sum(loads)), expected, (scores, caps, k))
        return len(scores) * k - sum(result.loads)

    def test_1536_exhaustive_optima(self):
        # Every nine-bit word represents a possible set of served edges.
        row_masks = (7, 7 << 3, 7 << 6)
        columns = (73, 73 << 1, 73 << 2)
        values = [
            sum((word & mask).bit_count() * 3**i for i, mask in enumerate(row_masks))
            for word in range(512)
        ]
        for k, cap, total_missing in ((1, 1, 0), (2, 2, 36), (2, 1, 1536)):
            legal = [
                mask
                for mask in range(512)
                if all((mask & r).bit_count() <= k for r in row_masks)
                and all((mask & c).bit_count() <= cap for c in columns)
            ]
            missing = 0
            for word in range(512):
                optimum = max((values[word & mask], mask.bit_count()) for mask in legal)
                scores = [[3**i * ((word >> (3 * i + j)) & 1) for j in range(3)] for i in range(3)]
                missing += self.check_optimum(scores, (cap,) * 3, k, optimum)
            self.assertEqual(missing, total_missing)

    def test_unequal_capacities_against_whole_paths(self):
        rng = random.Random(448)
        for _ in range(60):
            n, m = rng.choice(((4, 2), (3, 4), (2, 5), (4, 3)))
            k = rng.randint(1, min(m, 2))
            caps = tuple(rng.randrange(n + 1) for _ in range(m))
            scores = [[Q(rng.randrange(8), rng.randint(1, 5)) for _ in caps] for _ in range(n)]
            self.check_optimum(scores, caps, k, exhaustive_assignments(scores, caps, k))


class PreconditionerTests(unittest.TestCase):
    def test_cross_row_imbalance(self):
        result = recommend_router_preconditioner(((-16, 0, 0, 0), (2, -2, 2, 2)))
        self.assertEqual(result.dynamic_range, 8)
        self.assertEqual(result.row_concentrations, (4, 1))
        self.assertEqual(result.recommendation, "per_row")

    def test_intra_row_spikes(self):
        result = recommend_router_preconditioner(((1, 1, 1, 1), (-1, Q(1, 2), 0, 0)))
        self.assertEqual(result.dynamic_range, 1)
        self.assertEqual(result.max_concentration, Q(16, 5))
        self.assertEqual(result.recommendation, "fwht_per_row")

    def test_tie_prefers_scaling(self):
        result = recommend_router_preconditioner(((2, 0), (1, 1)))
        self.assertEqual(result.dynamic_range, result.max_concentration)
        self.assertEqual(result.recommendation, "per_row")

    def test_zero_peaks(self):
        for value in (0, 1):
            result = recommend_router_preconditioner(((0, 0), (value, value)))
            self.assertIsNone(result.dynamic_range)
            self.assertEqual(result.row_concentrations, (0, value))
            self.assertEqual(result.recommendation, "per_row")

    def test_ill_shaped_rows(self):
        for rows in ((), ((),), ((1, 1), (1,))):
            with self.assertRaises(ValueError):
                recommend_router_preconditioner(rows)


class ValidationTests(unittest.TestCase):
    def test_nonfinite_inputs(self):
        for number in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                moe_router_box_radius((number,), ((0,),), ((1,),), 1)
            with self.assertRaises(ValueError):
                moe_swap_jump_lower_bound(number, 1)
            with self.assertRaises(ValueError):
                router_vs_expert_allocation_check((0, number), (0, 0))
            with self.assertRaises(ValueError):
                exact_capacity_assignment_dp(((number,),), (1,))
            with self.assertRaises(ValueError):
                recommend_router_preconditioner(((number,),))

    def test_invalid_scalar_types(self):
        for value in (True, "1", None, 1j):
            with self.assertRaises(TypeError):
                moe_swap_jump_lower_bound(value, 1)

    def test_counts_are_integers(self):
        for value in (True, Q(1), 1.0):
            with self.assertRaises(TypeError):
                fifo_capacity_displacement_check(value, 0, 0, 0)
            with self.assertRaises(TypeError):
                exact_capacity_assignment_dp(((1,),), (value,))
            with self.assertRaises(TypeError):
                moe_router_box_radius((1,), ((1,),), ((1,),), value)

    def test_frozen_results(self):
        result = moe_router_box_radius((1,), ((1,),), ((0,),), 1)
        with self.assertRaises(FrozenInstanceError):
            result.radius = Q(0)

    def test_self_test(self):
        self.assertEqual(self_test(), 148)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    report = unittest.TestResult()
    suite.run(report)
    if not report.wasSuccessful():
        for test, trace in report.failures + report.errors:
            print(test, trace, file=sys.stderr)
        raise SystemExit(1)
    print(f"PASS {report.testsRun} router tests")
