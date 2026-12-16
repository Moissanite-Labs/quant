"""Byte-level and optimisation checks for the offline SmolLM2 weight stream."""

from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weights as w


class WeightTests(unittest.TestCase):
    def test_rate(self):
        # Count every tied and untied scalar directly from the architecture.
        norms = (2 * 30 + 1) * 576
        matrices = 49152 * 576 + 30 * (2 * 576**2 + 2 * 192 * 576 + 3 * 576 * 1536)
        self.assertEqual(w.PARAMETERS, norms + matrices)
        bits = 4 * 8 + 32 * norms + (matrices // 64) * 16 + (matrices // 3) * 8
        self.assertEqual(w.NBYTES * 8, bits)
        self.assertEqual(w.BPW, Fraction(bits, norms + matrices))
        self.assertLess(w.BPW, 3)

    def test_digits_and_scales(self):
        # Exercise all 216 legal bytes, including triples crossing scale boundaries.
        scales = np.arange(1, 82, dtype="<f2")
        wire = scales.tobytes() + bytes(range(216)) * 8
        y = w._decode(wire, (27, 192))
        levels = (-6, -3, -1, 1, 3, 6)
        truth = [levels[(i // d) % 6] for i in list(range(216)) * 8 for d in (1, 6, 36)]
        expected = np.array(truth).reshape(-1, 64) * scales[:, None]
        np.testing.assert_array_equal(w._rotate(y).reshape(-1, 64), expected)
        np.testing.assert_array_equal(w._ROTATION @ w._ROTATION.T, np.eye(64))
        zeros = np.zeros((2, 192), np.float32)
        np.testing.assert_array_equal(w._decode(w._encode(zeros), zeros.shape), zeros)

    def test_invalid_streams(self):
        data = bytes(70)
        for wire in (data[:-1], data + b"x", data[:-1] + bytes([216]),
                     b"\x00\x7c" + data[2:], b"\x00\xbc" + data[2:]):
            with self.assertRaises(ValueError):
                w._decode(wire, (1, 192))
        for width in (191, 193):
            with self.assertRaises(ValueError):
                w._encode(np.zeros((1, width), np.float32))
        with self.assertRaises(ValueError):
            w._encode(np.full((1, 192), np.inf, np.float32))
        with self.assertRaises(ValueError):
            w._metric(np.zeros((2, 192), np.float32))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truncated.bin"
            path.write_bytes(b"SQW6")
            with self.assertRaises(ValueError):
                w.Packed(path)

    def test_feedback_crosses_block_boundaries(self):
        rng = np.random.default_rng(92)
        inputs = rng.normal(size=(32, 192)).astype(np.float32)
        h, u = w._metric(inputs)
        np.testing.assert_allclose((u.T @ u) @ h, np.eye(192), atol=5e-6)
        x = rng.normal(size=(7, 192)).astype(np.float32)
        _, scale = w._fit(x)
        actual, _ = w._feedback(x, scale, u)
        # Independent, unblocked scalar Cholesky recurrence.
        work = x.astype(np.float64)
        for j in range(x.shape[1]):
            step = scale[:, j // 64, 0]
            choices = step[:, None] * np.array([-6, -3, -1, 1, 3, 6])
            ids = np.abs(work[:, j, None] - choices).argmin(axis=1)
            np.testing.assert_array_equal(ids, actual[:, j])
            err = work[:, j] - choices[np.arange(len(x)), ids]
            work[:, j+1:] -= (err / u[j, j])[:, None] * u[j, j+1:]

    def test_per_row_guarantee(self):
        rng = np.random.default_rng(12)
        inputs = rng.normal(size=(48, 192)).astype(np.float32)
        inputs[:, 0] *= 12
        matrix = rng.normal(size=(16, 192)).astype(np.float32)

        def loss(metric):
            packed = w._encode(matrix, metric)
            error = w._decode(packed, matrix.shape).astype(np.float64) - matrix
            ridge = 0.15 * np.mean(inputs.astype(np.float64)**2)
            return np.mean((error @ inputs.T)**2, axis=1) + ridge * np.sum(error**2, axis=1)

        baseline = loss(None)
        fit = loss(w._metric(inputs))
        self.assertTrue(np.all(fit <= baseline))
        self.assertTrue(np.any(fit < baseline))


if __name__ == "__main__":
    unittest.main()
