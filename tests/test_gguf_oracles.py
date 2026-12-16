"""Independent checks of the three 4.5-bit competitors."""

from array import array
from fractions import Fraction
import math
from pathlib import Path
import random
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.gguf_oracles import Oracle, fp4_map
from siliquant import float_to_fp8_e4m3fn_byte_py, fp8_e4m3fn_byte_to_float_py


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def e2m1(code):
    e, m = (code & 7) >> 1, code & 1
    value = (1 + m / 2) * 2 ** (e - 1) if e else m / 2
    return -value if code & 8 else value


def e8_cost(v, step, c):
    # Dynamic program over the parity of each prefix, enumerating all 16 symbols.
    even, odd = 0, math.inf
    for x in v:
        costs = [(x - (2*n + c - 16) * step) ** 2 for n in range(16)]
        a, b = min(costs[::2]), min(costs[1::2])
        even, odd = min(even + a, odd + b), min(odd + a, even + b)
    return even


class TestOracles(unittest.TestCase):
    def test_fp4(self):
        for code in range(16):
            x = e2m1(code)
            byte = fp4_map(code)
            # The existing scalar encoder canonicalizes negative zero.
            ref = 128 if code == 8 else float_to_fp8_e4m3fn_byte_py(x)
            self.assertEqual(byte, ref)
            self.assertEqual(struct.pack("<f", fp8_e4m3fn_byte_to_float_py(byte)),
                             struct.pack("<f", x))
        for code in (-1, 16):
            with self.assertRaises(ValueError):
                fp4_map(code)
        payload = bytes(range(256))
        decoded = Oracle("E2M1").unpack(b"".join(
            struct.pack("<e", 1) + payload[i:i+16] for i in range(0, 256, 16)))
        expected = array("f", (e2m1(n) for b in payload for n in (b & 15, b >> 4)))
        self.assertEqual(decoded.tobytes(), expected.tobytes())

    def test_rational_grid(self):
        oracle = Oracle("PRQ")
        for d in [2**-24, 0.75, 65504]:
            data = struct.pack("<e", d) + bytes(0x10 + 0x22*i for i in range(8)) * 2
            result = oracle.unpack(data)
            for i, x in enumerate(result):
                t = Fraction(2*(i & 7) + 1, 15)
                r = Fraction(-d if i & 8 else d) * 5*t / (9 - 4*abs(t))
                self.assertEqual(x, f32(float(r)))

    def test_e8_cosets(self):
        from siliquant.gguf.convert import unpack_e8y

        rng = random.Random(322)
        x = array("f", (rng.gauss(0, 1) for _ in range(256)))
        x[12] = 20
        oracle = Oracle("SQ4_E8Y")
        data = oracle.pack(x)
        self.assertEqual(oracle.unpack(data), unpack_e8y(data, [1.0] * 256))
        d, *sub, mask = struct.unpack_from("<f8BI", data)
        for g in range(32):
            s = sub[g // 4]
            step = f32(f32(f32(d * s) / 255) / 15.5)
            v = [sum((-1)**(i & j).bit_count() * x[g*8+i] for i in range(8)) / math.sqrt(8)
                 for j in range(8)]
            c = (mask >> g) & 1
            codes = [(data[16 + 4*g + i//2] >> (4*(i % 2))) & 15 for i in range(8)]
            self.assertEqual(sum(codes) % 2, 0)
            cost = sum((u - (2*n + c - 16) * step)**2 for u, n in zip(v, codes))
            self.assertAlmostEqual(cost, min(e8_cost(v, step, b) for b in [0, 1]), places=12)
        with self.assertRaises(ValueError):
            oracle.unpack(data[:16] + bytes([data[16] ^ 1]) + data[17:])

    def test_budget_and_validation(self):
        for kind in ("SQ4_E8Y", "PRQ", "E2M1"):
            oracle = Oracle(kind)
            x = array("f", (math.sin(i) if i < 256 else 0 for i in range(512)))
            packed = oracle.pack(x)
            self.assertEqual(len(packed)*8, len(x)*4.5)
            self.assertEqual(oracle.pack(x), packed)
            y = oracle.unpack(packed)
            self.assertEqual(x[256:], y[256:])
            self.assertLess(sum((a-b)**2 for a, b in zip(x, y)), 3)
            for invalid in ([], x[1:], [math.inf]*256, [math.nan]*256):
                with self.assertRaises(ValueError):
                    oracle.pack(invalid)
            for invalid in (b"", packed[1:], b"\xff"*144):
                with self.assertRaises(ValueError):
                    oracle.unpack(invalid)


if __name__ == "__main__":
    unittest.main()
