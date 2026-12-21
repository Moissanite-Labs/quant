# SPDX-License-Identifier: Apache-2.0
"""Independent checks of exact stationarity, spectral escape and moment storage."""

import math
import sys
import unittest
from fractions import Fraction as Q
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from siliquant import training_ns_guards as guards

EPS = Q(1, 10**8)
MUON = "muon_quintic"
VARIANTS = ("cubic", MUON, "hermite_quintic", "rational_variant")
FORMATS = ("INT4", "INT8", "FP8", "log8")
step = guards.guarded_newton_schulz_step
audit = guards.adamw_denominator_cliff_audit
recommend = guards.recommend_second_moment_format


class DescentTests(unittest.TestCase):
    def test_ceilings_scale(self):
        for h in (Q(1, 100), Q(1, 4), Q(1), Q(3, 2), Q(199, 100)):
            for delta in (Q(1), Q(3, 7), Q(1000)):
                b = guards.rtn_vs_sr_bounds(h, delta)
                self.assertEqual(2 * h * b.rtn_bias_ceiling, delta)
                self.assertEqual(4 * h * (2 - h) * b.sr_mse_ceiling, delta**2)
                self.assertEqual(b.crossover_ratio, b.sr_mse_ceiling / b.rtn_bias_ceiling**2)

    def test_worst_case_crossing(self):
        for h in (1 - Q(1, 10**50), Q(1), 1 + Q(1, 10**50)):
            b = guards.rtn_vs_sr_bounds(h, 1)
            self.assertEqual(b.crossover_h, 1)
            self.assertEqual(b.crossover_ratio, h / (2 - h))
            self.assertEqual(b.crossover_ratio > 1, h > 1)
            self.assertEqual(b.crossover_ratio < 1, h < 1)

    def test_small_step_depends_on_start(self):
        one = guards.rtn_vs_sr_witness(Q(1, 4))
        zero = guards.rtn_vs_sr_witness(Q(1, 4), w0=0)
        self.assertEqual((one.rtn_mse, one.sr_mse), (Q(9, 16), Q(3, 16)))
        self.assertEqual((zero.rtn_mse, zero.sr_mse), (Q(1, 16), Q(3, 16)))
        self.assertEqual(one.sr_masses, zero.sr_masses)

    def test_three_state_law(self):
        w = guards.rtn_vs_sr_witness(Q(3, 2))
        self.assertEqual(w.sr_masses, ((-1, Q(1, 28)), (0, Q(19, 28)), (1, Q(8, 28))))
        self.assertEqual((w.rtn_mse, w.sr_mse), (Q(1, 16), Q(29, 112)))

    def test_even_tie_switch(self):
        tie = Q(2, 3)
        tiny = Q(1, 10**100)
        self.assertEqual(guards.rtn_vs_sr_witness(tie - tiny).rtn_cycle, (1,))
        self.assertEqual(guards.rtn_vs_sr_witness(tie).rtn_cycle, (0,))
        self.assertEqual(guards.rtn_vs_sr_witness(tie + tiny).rtn_cycle, (0,))

    def test_two_cycle_is_averaged(self):
        w = guards.rtn_vs_sr_witness(Q(3, 2), w_star=Q(3, 8))
        self.assertEqual(w.rtn_cycle, (1, 0))
        self.assertEqual(w.rtn_mse, Q(17, 64))

    def test_stationarity_by_direct_transition(self):
        # Push each law through the actual floor/ceiling probabilities.
        delta = Q(3, 7)
        for i in range(1, 13):
            h = Q(i, 8)
            for j in range(17):
                target = delta * Q(j, 16)
                w = guards.rtn_vs_sr_witness(h, delta, w_star=target, delta=delta)
                incoming = {}
                for state, mass in w.sr_masses:
                    proposal = (state + h * (target - state)) / delta
                    k = math.floor(proposal)
                    frac = proposal - k
                    for tick, p in ((k, 1 - frac), (k + 1, frac)):
                        if p:
                            key = tick * delta
                            incoming[key] = incoming.get(key, 0) + mass * p
                self.assertEqual(incoming, dict(w.sr_masses))
                self.assertEqual(sum(incoming.values()), 1)
                self.assertEqual(sum(x * p for x, p in incoming.items()), target)
                self.assertEqual(sum((x - target) ** 2 * p for x, p in incoming.items()), w.sr_mse)
                self.assertLessEqual(w.sr_mse, guards.rtn_vs_sr_bounds(h, delta).sr_mse_ceiling)

    def test_bad_domains(self):
        for args in ((0, 1), (2, 1), (-1, 1), (1, 0), (1, -1)):
            with self.assertRaises(ValueError):
                guards.rtn_vs_sr_bounds(*args)
        for args in ({"w0": 2}, {"w_star": -1}, {"delta": 0}, {"w_star": Q(5, 4)}):
            with self.assertRaises(ValueError):
                guards.rtn_vs_sr_witness(1, **args)
        with self.assertRaises(ValueError):
            guards.rtn_vs_sr_witness(Q(8, 5))

    def test_float_and_integer_coercion(self):
        self.assertEqual(guards.rtn_vs_sr_bounds(0.25, 1.0), guards.rtn_vs_sr_bounds(Q(1, 4), 1))
        self.assertIsInstance(guards.rtn_vs_sr_bounds(1, 1).crossover_ratio, Q)
        with self.assertRaises(TypeError):
            guards.rtn_vs_sr_bounds(True, 1)


class EscapeTests(unittest.TestCase):
    def test_cubic_zero_and_escape_are_distinct(self):
        c = guards.newton_schulz_escape_cert("cubic")
        self.assertEqual(c.zero_sq, 3)
        self.assertEqual(c.escape_sq, 5)
        self.assertEqual(step([[1, 1, 1]], "cubic", False), ((0, 0, 0),))
        self.assertEqual(step([[2]], "cubic", False), ((-1,),))
        self.assertFalse(c.exceeds_escape(5))
        self.assertTrue(c.exceeds_escape(5 + Q(1, 2**90)))

    def test_quintic_outer_roots(self):
        for name, y in (("hermite_quintic", Q(7, 3)), ("rational_variant", Q(9, 4))):
            cert = guards.newton_schulz_escape_cert(name)
            self.assertEqual(cert.escape_sq, y)
            a, b, c = cert.coefficients
            self.assertEqual(a + b + c, 1)
            self.assertEqual(a + b * y + c * y * y, 1)
            self.assertGreater(b + 2 * c * y, 0)
            self.assertFalse(cert.exceeds_escape(y))
            self.assertTrue(cert.exceeds_escape(y + Q(1, 2**100)))
        self.assertEqual(step([[Q(3, 2)]], "rational_variant", False), ((Q(3, 2),),))

    def test_muon_integer_isolation(self):
        cert = guards.newton_schulz_escape_cert(MUON)
        self.assertEqual(cert.coefficients, (Q(6889, 2000), Q(-191, 40), Q(4063, 2000)))
        self.assertEqual(cert.f_at_one, Q(701, 1000))
        self.assertEqual(cert.escape_sq, guards.QuadraticSurd(9550, 11746472, 8126))
        lo, hi = cert.escape_interval
        self.assertEqual((lo, hi), (Q("1.26372"), Q("1.26373")))
        for x, sign in ((lo, -1), (hi, 1)):
            y = x**2
            self.assertGreater(8126 * y - 9550, 0)
            self.assertGreater(sign * (4063 * y**2 - 9550 * y + 4889), 0)
            self.assertEqual(cert.exceeds_escape(y), sign > 0)
        self.assertFalse(cert.exceeds_escape(0))

    def test_muon_sub_float_separation(self):
        cert = guards.newton_schulz_escape_cert(MUON)
        scale = 10**75
        n = math.isqrt(11746472 * scale**2)
        lower = Q(9550 * scale + n, 8126 * scale)
        upper = lower + Q(1, 8126 * scale)
        self.assertEqual(float(lower), float(upper))
        self.assertFalse(cert.exceeds_escape(lower))
        self.assertTrue(cert.exceeds_escape(upper))

    def test_exact_scalar_polynomials(self):
        for variant in VARIANTS:
            a, b, c = guards.newton_schulz_escape_cert(variant).coefficients
            for i in range(-10, 11):
                t = Q(i, 6)
                self.assertEqual(step([[t]], variant, False), ((a * t + b * t**3 + c * t**5,),))

    def test_rectangular_gram_product(self):
        # Gram rows (5, 2) and (2, 2) couple the two input rows.
        x = [[1, 2, 0], [0, 1, -1]]
        y = step(x, "cubic", False)
        self.assertEqual(y, ((-1, -3, 1), (-1, Q(-3, 2), Q(-1, 2))))
        self.assertEqual(x, [[1, 2, 0], [0, 1, -1]])
        self.assertTrue(all(isinstance(v, Q) for row in y for v in row))

    def test_tall_exact_steps_commute_with_transpose(self):
        x = [[1, -2], [3, 1], [Q(1, 3), 0], [1, 4]]
        for variant in VARIANTS:
            for guard in (True, False):
                a = step(x, variant, guard)
                b = step(tuple(zip(*x)), variant, guard)
                self.assertEqual(a, tuple(zip(*b)))

    def test_spectral_cap_preserves_identity(self):
        for variant in VARIANTS:
            f = guards.newton_schulz_escape_cert(variant).f_at_one
            self.assertEqual(step([[1, 0], [0, 1]], variant), ((f, 0), (0, f)))

    def test_frobenius_cap_for_row(self):
        self.assertEqual(step([[3, 4]], "cubic"), ((Q(27, 80), Q(9, 20)),))
        self.assertEqual(step([[0], [0]], MUON), ((0,), (0,)))

    def test_finite_float_extremes(self):
        huge, tiny = sys.float_info.max, math.ulp(0.0)
        for variant in VARIANTS:
            y = step([[huge, -huge], [0, tiny]], variant)
            self.assertTrue(
                all(isinstance(t, float) and math.isfinite(t) for row in y for t in row)
            )
            self.assertLessEqual(math.hypot(*y[0]), 1.25)
            self.assertGreater(step([[tiny]], variant)[0][0], 0)

    def test_exact_rounded_gram_crossings(self):
        cases = (
            ("cubic", "FP4", (Q(15, 8), Q(9, 8)), Q(5445, 1024)),
            (MUON, "FP8", (Q(8, 9), Q(8, 9)), Q(222815329, 128000000)),
        )
        for name, fmt, pair, energy in cases:
            cert = guards.newton_schulz_escape_cert(name)
            x = [[t] for t in pair]
            raw = step(x, name, False, gram_format=fmt)
            self.assertEqual(sum(row[0] ** 2 for row in raw), energy)
            self.assertTrue(cert.exceeds_escape(energy))
            for y in (step(x, name, False), step(x, name, gram_format=fmt)):
                self.assertFalse(cert.exceeds_escape(sum(row[0] ** 2 for row in y)))

    def test_residual_backoff_inside_cap(self):
        x = [[Q(1, 2)]]
        y = step(x, MUON, gram_format="FP4")
        self.assertEqual(y, ((Q(6889, 16000),),))
        for n in (1, 2, 3):
            t = [[Q(1, 2**n)]]
            raw = step(t, MUON, False, gram_format="FP4")
            error = abs(raw[0][0] - step(t, MUON, False)[0][0])
            self.assertEqual(error <= Q(1, 25), n == 3)

    def test_repeated_checks_on_96_inputs_per_format(self):
        self.assertEqual(guards._edge_trials("FP8"), (17, 0))
        self.assertEqual(guards._edge_trials("FP4"), (66, 0))

    def test_bad_matrix_and_options(self):
        for x in ([], [[]], [[1], [2, 3]], [[math.inf]], [[math.nan]]):
            with self.assertRaises(ValueError):
                step(x, MUON)
        with self.assertRaises(TypeError):
            step([[True]], "cubic")
        with self.assertRaises(TypeError):
            step([[1]], "cubic", 1)
        with self.assertRaises(ValueError):
            step([[1]], "unknown")
        with self.assertRaises(ValueError):
            step([[1]], "cubic", gram_format="INT8")
        with self.assertRaises(ValueError):
            guards.newton_schulz_escape_cert("cubic").exceeds_escape(-1)


class DenominatorTests(unittest.TestCase):
    def test_int_underflow_witness(self):
        v = Q(1, 2**12)
        for fmt in ("INT4", "INT8"):
            result = audit(v, 1, EPS, fmt)
            self.assertTrue(result.underflow)
            self.assertEqual(result.v_hat, 0)
            self.assertEqual(result.gain, 1562501)
        for fmt in ("FP8", "log8"):
            result = audit(v, 1, EPS, fmt)
            self.assertEqual(result.v_hat, v)
            self.assertEqual(result.gain, 1)

    def test_fp8_underflow_witness(self):
        v = Q(1, 2**24)
        result = audit(v, 1, EPS, "fp8")
        self.assertTrue(result.underflow)
        self.assertEqual(result.gain, Q(390641, 16))
        self.assertEqual(audit(v, 1, EPS, "log8").gain, 1)

    def test_inclusive_zero_cells(self):
        peak = Q(13, 11)
        tiny = Q(1, 10**100)
        for fmt, n in (("INT4", 30), ("INT8", 510), ("FP8", 2**18)):
            tie = peak / n
            for v in (tie - tiny, tie):
                result = audit(v, peak, EPS, fmt)
                self.assertEqual(result.zero_threshold, tie)
                self.assertTrue(result.underflow)
                self.assertEqual(result.v_hat, 0)
            above = audit(tie + tiny, peak, EPS, fmt)
            self.assertFalse(above.underflow)
            self.assertEqual(above.v_hat, 2 * tie)

    def test_linear_half_ties_round_to_even(self):
        for fmt, levels in (("INT4", 15), ("INT8", 255)):
            for i in range(levels):
                v = Q(2 * i + 1, 2 * levels)
                self.assertEqual(audit(v, 1, EPS, fmt).v_hat, Q(i + i % 2, levels))

    def test_fp8_subnormal_to_normal_and_binade_ties(self):
        unit = Q(1, 2**17)
        for k in range(16):
            v = (k + Q(1, 2)) * unit
            self.assertEqual(audit(v, 1, EPS, "FP8").v_hat, (k + k % 2) * unit)
        self.assertEqual(audit(Q(17, 32), 1, EPS, "FP8").v_hat, Q(1, 2))
        self.assertEqual(audit(Q(19, 32), 1, EPS, "FP8").v_hat, Q(5, 8))

    def test_zero_and_peak_are_preserved(self):
        peak = Q(11, 7)
        for fmt in FORMATS:
            for v in (0, peak):
                result = audit(v, peak, EPS, fmt)
                self.assertEqual(result.v_hat, v)
                self.assertFalse(result.underflow)
                self.assertFalse(result.below_log_range)
                self.assertEqual(result.gain, 1)

    def test_irrational_denominator_bounds(self):
        result = audit(Q(1, 256), 1, EPS, "INT8")
        self.assertEqual(result.v_hat, Q(1, 255))
        self.assertIsNone(result.gain)
        lo, hi = result.gain_lower, result.gain_upper
        self.assertLess(lo, hi)
        self.assertLess(hi, 1)
        self.assertLess(hi - lo, Q(1, 2**78))
        # Invert the positive bounds and square to check containment.
        numerator = Q(1, 16) + EPS
        self.assertLess((numerator / hi - EPS) ** 2, result.v_hat)
        self.assertGreater((numerator / lo - EPS) ** 2, result.v_hat)

    def test_irrational_numerator_bounds_across_scales(self):
        for k in (-2048, 0, 2048):
            scale = Q(2) ** k
            v = 2 * scale**2
            eps = scale / 7
            result = audit(v, 1024 * scale**2, eps, "INT8")
            self.assertTrue(result.underflow)
            self.assertLess(((result.gain_lower - 1) * eps) ** 2, v)
            self.assertGreater(((result.gain_upper - 1) * eps) ** 2, v)
            self.assertLess(result.gain_upper - result.gain_lower, Q(1, 2**75))

    def test_log_geometric_midpoint(self):
        n = 10**100
        k = math.isqrt(2 * n**2)
        for j in (1, 12, 254):
            lower = Q(1, 2**j)
            below = lower * Q(k, n)
            above = lower * Q(k + 1, n)
            self.assertEqual(audit(below, 1, EPS, "log8").v_hat, lower)
            self.assertEqual(audit(above, 1, EPS, "log8").v_hat, 2 * lower)

    def test_log_gain_in_range(self):
        for j in range(1, 255):
            for multiplier in (Q(7, 5), Q(10, 7)):
                v = multiplier / 2**j
                result = audit(v, 1, Q(1, 2**256), "log8")
                self.assertFalse(result.below_log_range)
                self.assertGreaterEqual(2 * result.gain_lower**4, 1)
                self.assertLessEqual(result.gain_upper**4, 2)

    def test_log_bottom_saturation_is_distinct_from_underflow(self):
        floor = Q(1, 2**254)
        self.assertFalse(audit(floor, 1, EPS, "log8").below_log_range)
        result = audit(floor / 16, 1, floor, "log8")
        self.assertTrue(result.below_log_range)
        self.assertFalse(result.underflow)
        self.assertEqual(result.v_hat, floor)
        self.assertEqual(result.zero_threshold, 0)
        self.assertLess(result.gain_upper, Q(1, 2))

    def test_scale_invariance(self):
        for fmt in FORMATS:
            a = audit(Q(7, 157), 1, EPS, fmt)
            b = audit(Q(7, 157) * 64, 64, 8 * EPS, fmt)
            self.assertEqual(a.v_hat * 64, b.v_hat)
            self.assertEqual(a.gain_lower, b.gain_lower)
            self.assertEqual(a.gain_upper, b.gain_upper)

    def test_recommendations_and_boundary(self):
        for ratio, fmt in (
            (1, "INT8"),
            (Q(510, 16), "INT8"),
            (32, "FP8"),
            (510, "FP8"),
            (2**12, "FP8"),
            (2**16, "FP8"),
            (2**18, "log8"),
            (2**24, "log8"),
            (2**300, "log8"),
        ):
            self.assertEqual(recommend(1, ratio, EPS), fmt)
            result = audit(1, ratio, EPS, fmt)
            self.assertEqual(result.fmt, fmt)
            self.assertFalse(result.underflow)

    def test_narrow_spectrum_prefers_linear(self):
        v = Q(204, 255)
        self.assertEqual(recommend(v, 1, EPS), "INT8")
        self.assertEqual(audit(v, 1, EPS, "INT8").gain, 1)
        self.assertLess(audit(v, 1, EPS, "log8").gain_upper, 1)

    def test_invalid_moments_and_format(self):
        for args in ((-1, 1, EPS), (0, 0, EPS), (2, 1, EPS), (1, 1, 0), (1, 1, -EPS)):
            with self.assertRaises(ValueError):
                audit(*args, "FP8")
            with self.assertRaises(ValueError):
                recommend(*args)
        with self.assertRaises(ValueError):
            recommend(0, 1, EPS)
        with self.assertRaises(ValueError):
            audit(1, 1, EPS, "uint8")
        with self.assertRaises(TypeError):
            audit(1, 1, EPS, None)

    def test_floats_and_nonfinite_values(self):
        self.assertEqual(audit(2.0**-24, 1.0, EPS, "fp8").gain, Q(390641, 16))
        for value in (math.inf, -math.inf, math.nan):
            with self.assertRaises(ValueError):
                audit(value, 1, EPS, "log8")
            with self.assertRaises(ValueError):
                recommend(1, 1, value)
            with self.assertRaises(ValueError):
                guards.rtn_vs_sr_bounds(value, 1)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = suite.run(unittest.TestResult())
    if not result.wasSuccessful():
        raise AssertionError(result.errors + result.failures)
    print(f"PASS {result.testsRun} tests")
