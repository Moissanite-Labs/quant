"""Per-block distortion and byte-level checks for both PC-WSC-W wire formats."""

from array import array
import hashlib
import math
import os
from pathlib import Path
import random
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.bench_weighted import upstream_decode
from siliquant.gguf import dequantize, pack
from siliquant.gguf.q4k import Q40, Q4K, pack_q8

CODECS = (("Q4_K", Q4K, 256, 144), ("Q4_0", Q40, 32, 18))


def correlated(n, gain=1):
    v = [gain * (i % 7 - 3) for i in range(n)]
    return [[(i == j) + a*b for j, b in enumerate(v)] for i, a in enumerate(v)]


def losses(kind, x, data, blocks, shift):
    """Evaluate each stored block in the original dense metric, independently of U."""
    n = len(blocks[0])
    y = dequantize(data, kind)
    for start in range(0, len(x), n):
        h = blocks[start // n % len(blocks)]
        e = [x[i] - y[i] for i in range(start, start+n)]
        yield math.fsum(a * (shift*a + math.fsum(b*c for b, c in zip(row, e)))
                        for a, row in zip(e, h))


class TestWeighted(unittest.TestCase):
    def test_diagonal_fit(self):
        for kind, codec, n, _ in CODECS:
            x = array("f", (math.sin(i*0.37) + i % 7 for i in range(n)))
            diag = [100 if i % 7 == 0 else 1 for i in range(n)]
            shift = 0.15 * (sum(diag) / n)

            def cost(importance):
                data = codec(n, imatrix=importance).pack(x)
                y = dequantize(data, kind)
                return sum((w + shift)*(a-b)**2 for w, a, b in zip(diag, x, y))

            self.assertLess(cost(diag), cost([1]*n))

    def test_cholesky_rounding(self):
        # For H_a = c I + v v^T, optimize over the unrounded suffix in
        # closed form. This checks the sign and order of every feedback step.
        rng = random.Random(87)
        for kind, codec, n, size in CODECS:
            x = array("f", (rng.gauss(0, 1) for _ in range(n)))
            h = correlated(n)
            v = [i % 7 - 3 for i in range(n)]
            c = 1 + 0.15 * (sum(h[i][i] for i in range(n)) / n)
            packed = codec(n, hessian=h, mode="cholesky").pack(x)
            header = packed[:size - n//2]
            grid = [dequantize(header + bytes([q | q << 4])*(n//2), kind) for q in range(16)]
            prefix = 0.0
            expected = array("f")
            for i, row in enumerate(zip(*grid)):
                target = x[i] + v[i]*prefix / (c + sum(t*t for t in v[i:]))
                expected.append(min(row, key=lambda value: abs(value - target)))
                prefix += v[i] * (x[i] - expected[-1])
            self.assertEqual(expected, dequantize(packed, kind))

    def test_monotone_on_stored_grid(self):
        rng = random.Random(871)
        for kind, codec, n, size in CODECS:
            blocks = [correlated(n), correlated(n, 3)]
            diag = [row[i] for block in blocks for i, row in enumerate(block)]
            width = 2*n
            shift = 0.15 * (sum(diag) / width)
            x = array("f", (rng.gauss(0, 1) for _ in range(8*width)))
            diagonal = codec(width, hessian=blocks, mode="diagonal").pack(x)
            self.assertEqual(diagonal, codec(width, imatrix=diag).pack(x))
            cholesky = codec(width, hessian=blocks, mode="cholesky").pack(x)
            # Conjugating by a sign matrix changes only off-diagonal entries.
            flipped = [[[(1 - 2*((i + j) % 2))*v for j, v in enumerate(row)]
                        for i, row in enumerate(h)] for h in blocks]
            passes = [codec(width, hessian=blocks, passes=p).pack(x) for p in range(3)]
            self.assertNotEqual(passes[0], codec(width, hessian=flipped, passes=0).pack(x))

            def cost(data):
                return list(losses(kind, x, data, blocks, shift))

            costs = [cost(data) for data in passes]
            baseline = costs[0]
            for candidate in (diagonal, cholesky):
                other = cost(candidate)
                self.assertTrue(all(a <= b for a, b in zip(baseline, other, strict=True)))
                self.assertLess(sum(baseline), sum(other))
            for p in range(2):
                for i, (a, b) in enumerate(zip(costs[p], costs[p+1], strict=True)):
                    block = slice(i*size, (i+1)*size)
                    if passes[p][block] != passes[p+1][block]:
                        self.assertLess(b, a, (kind, i))
            self.assertLess(sum(costs[2]), sum(baseline))

    def test_parity(self):
        rng = random.Random(708)
        for kind, codec, n, size in CODECS:
            h = correlated(n)
            x = array("f", (rng.uniform(-1, 1) * 2**(i % 8) for i in range(2*n)))
            x.extend([0.0]*n + [-3.0]*n + [2**-21]*n)
            for options in (dict(mode="diagonal"), dict(mode="cholesky"), dict(passes=0),
                            dict(passes=1), dict(passes=2)):
                with self.subTest(kind=kind, **options):
                    c = codec(n, hessian=h, **options)
                    py = codec(n, hessian=[h], native=False, **options)
                    data = c.pack(x)
                    self.assertEqual(len(data), 5*size)
                    self.assertEqual(data, py.pack(x))
                    self.assertEqual(c.unpack(data).tobytes(), py.unpack(data).tobytes())
                    self.assertEqual(c.unpack(data).tobytes(), dequantize(data, kind).tobytes())

    def test_legacy_q4k(self):
        # Fixed output of the local six-bit search and inverse-Cholesky feedback.
        x = [((19*i) % 53 - 23)/8 for i in range(256)]
        for native in (True, False):
            data = Q4K(256, hessian=correlated(256), native=native, mode="legacy").pack(x)
            self.assertEqual(hashlib.sha256(data).hexdigest(),
                             "ca5fabe03923b46be8f695bea532774f11107a0474730a2da338c380204ede9c")

    def test_q40_rtn(self):
        x = [*range(-8, 8), *range(7, -9, -1)] + [0.0]*32 + [2**-130]*32
        x += [-v for v in x]
        for native in (True, False):
            self.assertEqual(Q40(64, native=native).pack(x), pack(x, "Q4_0"))

    def test_q8_embedding(self):
        rng = random.Random(191)
        x = array("f", (rng.gauss(0, 1) for _ in range(576*3)))
        x.extend([127, 0.5, -0.5, -1.5] + [-0.0]*28 + [2**-130]*32 + [0.0]*32)
        self.assertEqual(pack_q8(x), pack(x, "Q8_0"))
        for values in (x[:-1], array("f", [math.inf]*32), array("f", [1e10]*32)):
            with self.assertRaises(ValueError):
                pack_q8(values)

    def test_validation(self):
        for _, codec, n, _ in CODECS:
            for options in (dict(mode="unknown"), dict(passes=-1), dict(passes=3)):
                with self.assertRaises(ValueError):
                    codec(n, imatrix=[1]*n, **options)
        with self.assertRaises(ValueError):
            Q40(63)
        for native in (True, False):
            with self.assertRaises(ValueError):
                Q40(32, hessian=[[0]*32], native=native)
            with self.assertRaises(ValueError):
                Q40(32, imatrix=[1e308]*32, native=native)
            h = correlated(32)
            h[0][1] += 1
            with self.assertRaises(ValueError):
                Q40(32, hessian=h, native=native)
            c = Q40(64, native=native)
            for x in ([0]*32, [math.inf]*64, [math.nan]*64, [1e10]*64):
                with self.assertRaises(ValueError):
                    c.pack(x)
            for data in (bytes(18), struct.pack("<e", math.inf) + bytes(34)):
                with self.assertRaises(ValueError):
                    c.unpack(data)

    def test_weighted_range_near_half_overflow(self):
        # A trial with clipped extrema would overflow, but min/max still fits.
        x = ([0, 61800000] + [58710000]*30)*8
        opts = dict(imatrix=[1]*256)
        data = Q4K(256, **opts).pack(x)
        self.assertEqual(data, Q4K(256, native=False, **opts).pack(x))
        self.assertTrue(all(map(math.isfinite, dequantize(data, "Q4_K"))))

    def test_roundoff_and_singular_inverse(self):
        for native in (True, False):
            h = [[1e-30 * (i == j) for j in range(32)] for i in range(32)]
            h[1][0] = 1e-13
            c = Q40(32, hessian=h, native=native)
            self.assertEqual(c._metric[32], c._metric[1])
            # R has diagonal 2^-500 and superdiagonal 2^-475. H=RR^T
            # is representable, but the last column of R^-1 overflows.
            for i in range(31):
                h[i][i] = 2**-1000 + 2**-950
                h[i+1][i] = h[i][i+1] = 2**-975
            h[31][31] = 2**-1000
            with self.assertRaisesRegex(ValueError, "Q4K_SPD"):
                Q40(32, hessian=h, native=native, ridge=0)

    @unittest.skipUnless(os.environ.get("GGML_BASE"), "set GGML_BASE to libggml-base.so")
    def test_upstream_decode(self):
        rng = random.Random(394)
        for kind, codec, n, _ in CODECS:
            c = codec(n, hessian=correlated(n))
            x = array("f", (rng.gauss(0, 1) for _ in range(64*n)))
            data = c.pack(x)
            expected = upstream_decode(kind, data)
            self.assertEqual(c.unpack(data).tobytes(), expected)
            self.assertEqual(dequantize(data, kind).tobytes(), expected)


if __name__ == "__main__":
    unittest.main()
