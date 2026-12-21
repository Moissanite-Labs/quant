"""CPU tests for exact low-rank spectra and scale-normalised energy."""

from fractions import Fraction
from math import inf, nan, ulp
from pathlib import Path
import sys
import unittest

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from siliquant.lowrank_spectral_guards import (
    centered_residual_factors,
    require_precision,
    spectral_energy,
    verify_two_qr,
)


def diagonal(values):
    return tuple(tuple(value if i == j else 0 for j in range(len(values))) for i, value in enumerate(values))


def dense_product(left, right):
    return tuple(
        tuple(sum(row[k] * right[k][j] for k in range(len(right))) for j in range(len(right[0])))
        for row in left
    )


class TestSpectralEnergy(unittest.TestCase):
    def test_equal_spectrum_at_tiny_and_extreme_scales(self):
        for sigma in (Fraction(1, 10**16), 1e-16, ulp(0.0), 1e308, 10**1000):
            result = spectral_energy((0, sigma, sigma))
            self.assertEqual(result.effective_rank, 2)
            self.assertEqual(result.shares, (Fraction(1, 2),) * 2)
            self.assertEqual(result.top_k_share(1), Fraction(1, 2))
            self.assertFalse(result.is_zero)

    def test_normalised_threshold_and_zero(self):
        for scale in (Fraction(1, 10**100), 1, 10**100):
            result = spectral_energy((scale, 2 * scale, 3 * scale), min_relative_energy=Fraction(1, 9))
            self.assertEqual(result.shares, (Fraction(9, 13), Fraction(4, 13)))
            self.assertGreater(result.effective_rank, 1)
            self.assertLess(result.effective_rank, 2)
            self.assertEqual(result.top_k_share(0), 0)
            self.assertEqual(result.top_k_share(5), 1)
        zero = spectral_energy((0, 0.0))
        self.assertTrue(zero.is_zero)
        self.assertEqual(zero.effective_rank, 0)
        self.assertEqual(zero.top_k_share(1), 0)
        extreme = spectral_energy((ulp(0.0), 1e308))
        self.assertGreater(extreme.shares[-1], 0)
        self.assertEqual(extreme.effective_rank, 1)

    def test_invalid_spectra(self):
        for bad in (-1, -0.1, True, inf, nan):
            with self.assertRaises(ValueError):
                spectral_energy((1, bad))
        with self.assertRaises(ValueError):
            spectral_energy((1, 2), min_relative_energy=1)
        with self.assertRaises(ValueError):
            spectral_energy((1, 2)).top_k_share(-1)


class TestFactorSpectrum(unittest.TestCase):
    def test_embedded_frames_and_top_four_share(self):
        q = tuple(row + (0,) for row in diagonal((1,) * 4)) + (
            (0, 0, 0, 0, Fraction(3, 5)),
            (0, 0, 0, 0, Fraction(4, 5)),
        )
        v = ((0, 0, 0, 0, 0), *diagonal((1,) * 5), (0, 0, 0, 0, 0))
        r = diagonal((5, 4, 3, 2, 1))
        s = diagonal((1,) * 5)
        b = dense_product(q, r)
        a = tuple(zip(*v))
        certificate = verify_two_qr(b, a, q, r, v, s)
        self.assertEqual(certificate.energy, 55)
        self.assertEqual(
            certificate.verify_top_k_share((1, 25, 16, 9, 4, 0, 0), 4, Fraction(54, 55)),
            Fraction(54, 55),
        )
        with self.assertRaises(ValueError):
            certificate.verify_top_k_share((25, 16, 9, 4, 1), 4, Fraction(53, 55))
        with self.assertRaises(ValueError):
            certificate.verify_top_k_share((25, 16, 9, 3, 2), 4, Fraction(54, 55))

    def test_nondiagonal_core_and_nonrational_eigenvalues(self):
        identity = diagonal((1, 1))
        r = ((1, 1), (0, 1))
        s = ((2, 1), (0, 3))
        # BA = ((3, 3), (1, 3)), with squared Frobenius norm 28 and det(BA)^2=36.
        certificate = verify_two_qr(r, tuple(zip(*s)), identity, r, identity, s)
        self.assertEqual(certificate.gram_power_sums, (28, 712))
        self.assertEqual(certificate.gram_polynomial, (1, -28, 36))

    def test_zero_and_deficient_factors(self):
        identity = diagonal((1, 1))
        for energy in (0, 4):
            b = diagonal((energy // 2, 0))
            certificate = verify_two_qr(b, identity, identity, b, identity, identity)
            self.assertEqual(certificate.gram_polynomial, (1, -energy, 0))
            self.assertEqual(certificate.verify_top_k_share((energy, 0), 1, int(energy > 0)), int(energy > 0))

    def test_overcomplete_centered_residual_factors(self):
        b0, a0 = ((2,),), ((3,),)
        db, da = ((1,),), ((2,),)
        left, right = centered_residual_factors(b0, a0, db, da, scale=Fraction(1, 3))
        # The unscaled centred residual is 3*5 - 2*3 = 9 at inner width two.
        self.assertEqual(left, ((Fraction(1, 3), Fraction(2, 3)),))
        self.assertEqual(right, ((5,), (2,)))
        self.assertEqual(dense_product(left, right), ((3,),))
        frame = ((1,),)
        certificate = verify_two_qr(left, right, frame, left, frame, tuple(zip(*right)))
        self.assertEqual(certificate.gram_polynomial, (1, -9))
        self.assertEqual(certificate.verify_top_k_share((9,), 1, 1), 1)

    def test_centered_dense_residual_and_rectangular_core(self):
        b0, a0 = ((1,), (0,)), ((2, 1, 0),)
        db, da = ((0,), (1,)), ((1, 0, 2),)
        left, right = centered_residual_factors(b0, a0, db, da)
        self.assertEqual(dense_product(left, right), ((1, 0, 2), (3, 1, 2)))
        q = ((0, 1), (1, 0))
        r = diagonal((1, 1))
        # Use a separate rectangular example with a one-column right frame.
        s, v = ((2, 3),), ((0,), (1,), (0,))
        a = tuple(zip(*dense_product(v, s)))
        certificate = verify_two_qr(left, a, q, r, v, s)
        self.assertEqual(certificate.gram_polynomial, (1, -13))

    def test_rejects_inconsistent_witnesses(self):
        identity = diagonal((1, 1))
        with self.assertRaises(ValueError):
            verify_two_qr(identity, identity, diagonal((2, 1)), identity, identity, identity)
        with self.assertRaises(ValueError):
            verify_two_qr(identity, identity, identity, diagonal((2, 1)), identity, identity)
        with self.assertRaises(ValueError):
            verify_two_qr(identity, identity, identity, ((1, 0), (1, 1)), identity, identity)
        with self.assertRaises(ValueError):
            centered_residual_factors(((1,),), ((1, 2),), ((1, 2),), ((1, 2),))


class TestPrecision(unittest.TestCase):
    def test_unrounded_audit_thresholds(self):
        observed = 4.36e-7
        self.assertGreater(require_precision(observed, 0, max_absolute_error=Fraction(1, 10**5)), 0)
        with self.assertRaises(ValueError):
            require_precision(observed, 0, max_absolute_error=Fraction(1, 10**12))
        limit = Fraction(1, 10**12)
        self.assertEqual(require_precision(limit, 0, max_absolute_error=limit), limit)
        for invalid in (nan, inf, -1):
            with self.assertRaises(ValueError):
                require_precision(observed, 0, max_absolute_error=invalid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
