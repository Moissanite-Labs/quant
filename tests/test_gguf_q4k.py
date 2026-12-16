"""Numerical and byte parity of the optional C11 backend and Python codec."""

from array import array
import math
from pathlib import Path
import random
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from siliquant.gguf import Q4K, dequantize


def spiked():
    # H = I + v v^T, with condition exactly 10^4 before regularization.
    v = [math.sqrt(9999/256) * (-1)**i for i in range(256)]
    return [[(i == j) + a*b for j, b in enumerate(v)] for i, a in enumerate(v)]


class TestQ4K(unittest.TestCase):
    def test_parity(self):
        rng = random.Random(912)
        x = array("f", (rng.gauss(0, 1) * 2**(i % 12 - 6) for i in range(512*3)))
        x.extend([-0.0]*256 + [-4.0]*256 + [2.0**-21]*512 + [9.0]*512)
        imp = [1 + j % 13 for j in range(512)]
        identity = [[float(i == j) for j in range(256)] for i in range(256)]
        for calibration in ({}, {"imatrix": imp}, {"hessian": [spiked(), identity]}):
            c = Q4K(512, **calibration)
            py = Q4K(512, native=False, **calibration)
            data = c.pack(x)
            self.assertEqual(data, py.pack(x))
            self.assertEqual(data, b"".join(c.pack(x[i:i+512]) for i in range(0, len(x), 512)))
            self.assertEqual(len(data)*16, len(x)*9)
            self.assertEqual(c.unpack(data).tobytes(), py.unpack(data).tobytes())
            self.assertEqual(data[6*144:7*144], bytes(144))

    def test_inverse_and_feedback(self):
        h = spiked()
        pc = Q4K(256, hessian=h, mode="legacy")
        shift = 0.15 * h[0][0]
        self.assertEqual(pc._weights[0], h[0][0] + shift)
        # Compare U^T U against the closed-form Sherman-Morrison inverse.
        u = pc._upper
        for i in range(0, 256, 17):
            for j in range(0, 256, 15):
                dot = math.fsum(u[k*256+i]*u[k*256+j] for k in range(min(i, j)+1))
                expected = ((i == j) - (-1)**(i+j) * (9999/256)/(10000+shift)) / (1+shift)
                self.assertAlmostEqual(dot, expected, places=12)
        rng = random.Random(1776)
        x = array("f", (rng.gauss(0, 1) for _ in range(256*12)))
        diagonal = Q4K(256, imatrix=[h[0][0]]*256, mode="legacy")
        plain, full = diagonal.pack(x), pc.pack(x)
        self.assertNotEqual(plain, full)
        # The two paths fit the same headers. Only the residual updates differ.
        for i in range(0, len(full), 144):
            self.assertEqual(plain[i:i+16], full[i:i+16])

        def loss(data):
            delta = [a-b for a, b in zip(x, dequantize(data, "Q4_K"))]
            total = (1 + shift) * sum(e*e for e in delta)
            for start in range(0, len(delta), 256):
                total += 9999/256 * sum((-1)**i * delta[start+i] for i in range(256))**2
            return total

        self.assertLess(loss(full), loss(plain))
        self.assertLess(loss(full), loss(Q4K(256).pack(x)))

    def test_weighted_grid(self):
        x = array("f", (math.sin(i*0.37) + i % 7 for i in range(256)))
        diag = [100 if i % 7 == 0 else 1 for i in range(256)]
        weighted = Q4K(256, imatrix=diag)
        uniform = Q4K(256, imatrix=[1]*256)

        def loss(codec):
            y = codec.unpack(codec.pack(x))
            return sum(w*(a-b)**2 for w, a, b in zip(weighted._weights, x, y))

        self.assertLess(loss(weighted), loss(uniform))
        self.assertLess(loss(weighted), loss(Q4K(256)))

    def test_validation(self):
        with self.assertRaises(ValueError):
            Q4K(255)
        h = spiked()
        h[0][1] = 0
        for kwargs in ({"imatrix": [0]*256}, {"ridge": math.inf}, {"ridge": -1},
                       {"imatrix": [1]*255}, {"imatrix": [1]*256, "hessian": h},
                       {"imatrix": [math.nan]*256}, {"hessian": h}, {"hessian": h[:200]}):
            with self.assertRaises(ValueError):
                Q4K(256, **kwargs)
        h[1][0] = h[0][1] = 100
        for native in (True, False):
            with self.assertRaises(ValueError):
                Q4K(256, hessian=h, native=native)
            codec = Q4K(256, native=native)
            for x in ([0]*255, [math.inf]*256, [math.nan]*256, [1e10]*256):
                with self.assertRaises(ValueError):
                    codec.pack(x)
            for data in (bytes(143), struct.pack("<e", math.inf) + bytes([255])*142):
                with self.assertRaises(ValueError):
                    codec.unpack(data)


if __name__ == "__main__":
    unittest.main()
