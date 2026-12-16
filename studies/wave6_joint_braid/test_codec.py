"""Adversarial wire, alignment, accounting and causality tests."""

from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec import Codec, METHODS, PEELS, budget
from model import attention, phases


class CodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = Codec()
        rng = np.random.default_rng(11)
        cls.k, cls.v = rng.standard_normal((2, 2, 3, 48, 64), dtype=np.float32)
        cls.query = rng.standard_normal((9, 64), dtype=np.float32)
        cls.bias = rng.standard_normal((3, 64), dtype=np.float32)
        cls.phase = phases(48)

    def pack(self, method="d4", peel="pre"):
        return self.codec.pack(self.k, self.v, self.phase, self.bias, method, peel)

    def test_budget(self):
        for method in METHODS:
            for peel in (("none",) if method == "kivi" else PEELS):
                wire = self.pack(method, peel)
                # Two prompts, each with one tag, 192 half biases and two planes.
                self.assertEqual(wire.shape, (2, 1 + 192*2 + 2*48*64))
                self.assertEqual(budget(method, peel, 48),
                                 Fraction(wire.nbytes*8, self.k.size+self.v.size))
                self.assertEqual(budget(method, peel, 480), Fraction(12365, 4608))
                self.assertLess(budget(method, peel, 48), 3)
        self.assertGreater(budget("had", "none", 24), 3)
        with self.assertRaises(ValueError):
            self.pack("kivi", "post")

    def test_invalid_records(self):
        wire = self.pack()
        for bad in (wire[:, :-1].copy(), wire[:, ::-1], wire.view(np.int8), wire[:0]):
            with self.assertRaises(ValueError):
                self.codec.unpack(bad, self.phase)
        for pos, value in ((0, 255), (2, 124), (385+4, 31), (385+58, 192),
                           (385+60, 124), (385+61, wire[0, 385+58])):
            bad = wire.copy()
            bad[:, pos] = value
            with self.assertRaises(ValueError):
                self.codec.unpack(bad, self.phase)
            with self.assertRaises(ValueError):
                self.codec.scores(bad[:1], self.phase, self.query)
        bad = wire.copy()
        bad[1, 1] ^= 1
        with self.assertRaises(ValueError):
            self.codec.unpack(bad, self.phase)

    def test_bad_native_inputs(self):
        for name in METHODS:
            bad = self.k.copy()
            bad[0, 0, -1, -1] = np.nan
            with self.assertRaises(ValueError):
                self.codec.pack(bad, self.v, self.phase, self.bias, name)
        wire = self.pack()
        for k, query in ((self.k[:, :, :24], self.query), (self.k, self.query[:1])):
            with self.assertRaises(ValueError):
                self.codec.benchmark(wire, self.phase, k, query)
        with self.assertRaises(ValueError):
            self.codec.scores(wire[:1], self.phase, self.query[:1])
        with self.assertRaises(ValueError):
            self.codec.unpack(wire, phases(24))

    def test_tile_locality(self):
        for method in METHODS:
            wire = self.pack(method, "none")
            k = self.k.copy()
            k[:, :, 24:] *= 10
            other = self.codec.pack(k, self.v, self.phase, self.bias, method)
            self.assertTrue(np.array_equal(wire[:, :385+24*64], other[:, :385+24*64]))
            # The second tile uses the first tile's sealed K. Its own K stays causal.
            q = np.repeat(self.k, 3, axis=1)
            y = attention(q, self.k, self.v, self.codec.unpack(wire, self.phase))
            k[:, :, 24:40] = self.k[:, :, 24:40]
            z = attention(q, k, self.v, self.codec.unpack(other, self.phase))
            np.testing.assert_array_equal(y[:, :, :40], z[:, :, :40])
            self.assertFalse(np.array_equal(y[:, :, 40:], z[:, :, 40:]))


if __name__ == "__main__":
    unittest.main()
