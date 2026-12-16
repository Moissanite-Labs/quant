"""Independent readers for the sealed records and ordered FP32 parity tests."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec import Codec, METHODS, PEELS
from geometry import _word, book, transform_matrix
from model import phases, rotate
from verify_exact import nearest


def same(x, y):
    np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))


def mix(rows, method, inverse):
    """Reshaped FP32 butterflies in the order used for the wire."""
    if method == "kivi":
        return rows
    x = rows.copy().reshape(-1, 3, 64)
    gt = method != "had"
    if gt:
        x -= (x[:, 0] + x[:, 1] + x[:, 2])[:, None] * np.float32(2/3)
    for stage in range(6):
        layer = 5-stage if gt and inverse else stage
        gap = 1 << layer
        mask = _word(2*layer) if gt else 0x96D312531335918F
        signs = np.array([1 if mask >> i & 1 else -1 for i in range(64)], np.float32)
        if gt:
            # The exchange must be applied as a sign flip on the upper
            # coordinate to match the sign of zero on exact cancellation.
            switches = _word(2*layer+1)
            signs.reshape(-1, 2, gap)[:, 1] *= np.array(
                [-1 if switches >> i & 1 else 1 for i in range(32)]).reshape(-1, gap)
        if not inverse and (gt or stage == 0):
            x *= signs
        tile = x.reshape(-1, 2, gap)
        a, b = tile[:, 0], tile[:, 1]
        tile[:, 0], tile[:, 1] = a+b, a-b
        if inverse and (gt or stage == 5):
            x *= signs
    return x.reshape(rows.shape) / np.float32(8)


def scalar(records, bulk, peeled):
    sizes = [40, 40, 40, 36, 36] if peeled else [24]*8
    # E5M2 has the same exponent bias as binary16.
    meta = (records[:, 48:48+2*len(sizes)].astype("<u2") << 8).view("<f2")
    meta = meta.astype(np.float32).reshape(len(bulk), -1, 2)
    starts = np.cumsum([0] + sizes[:-1])
    minima = np.minimum.reduceat(bulk, starts, axis=1)
    steps = (np.maximum.reduceat(bulk, starts, axis=1)-minima) / np.float32(3)
    target = np.stack((minima, steps), axis=-1)
    # Search even codes first, including subnormals, to break midpoint ties.
    magnitudes = (np.arange(124, dtype="<u2") << 8).view("<f2").astype(np.float32)
    grid = np.r_[magnitudes[::2], magnitudes[1::2]]
    closest = np.abs(np.abs(target[..., None])-grid).argmin(axis=-1)
    same(meta, np.copysign(grid[closest], target))
    lo, step = np.moveaxis(np.repeat(meta, sizes, axis=1), -1, 0)
    code = (records[:, :48, None] >> np.arange(0, 8, 2)) & 3
    code = code.reshape(bulk.shape).astype(np.float32)
    expected = np.divide(bulk-lo, step, out=np.zeros_like(bulk), where=step != 0)
    np.testing.assert_array_equal(code, np.rint(expected).clip(0, 3))
    return lo + step * code


def lattice(records, bulk, method, peeled):
    table = book(method)
    width = table.shape[1]
    direction_bits = (len(table)-1).bit_length()
    peak = records[:, :4].copy().view("<f4").ravel()
    bits = np.unpackbits(records[:, 4:58 if peeled else 64], axis=1, bitorder="little")
    cursor = 0

    def field(count):
        nonlocal cursor
        start = cursor
        cursor += count
        return bits[:, start:cursor] @ (1 << np.arange(count))

    out = np.empty_like(bulk)
    maxima = np.zeros_like(peak)
    for i in range(0, 192, width):
        group = slice(i, i+width)
        index = field(direction_bits)
        rays = table[index]
        # Independent exact checks on each group of the first record.
        if index[0] != nearest(method, map(float, bulk[0, group])):
            raise ArithmeticError("direction differs from rational nearest")
        r = (10 if width == 4 else 15) - direction_bits - peeled
        if peeled and width == 6 and i < 96:
            r -= 1
        level = field(r).astype(np.float32)
        limit = np.float32((1 << r)-1)
        radial = np.cumsum(bulk[:, group]*rays, axis=1)[:, -1]
        maxima = np.maximum(maxima, radial)
        ratio = np.divide(radial, peak, out=np.zeros_like(peak), where=peak != 0)
        np.testing.assert_array_equal(np.rint(ratio * limit), level)
        out[:, group] = rays * ((level/limit) * peak)[:, None]
    same(maxima, peak)
    if cursor != bits.shape[1]:
        raise ArithmeticError("unconsumed lattice bits")
    return out


def reference(records, rows, method, peel):
    pre = peel.endswith("pre")
    bulk = rows.copy() if pre else mix(rows, method, False)
    peeled = peel != "none"
    if peeled:
        idx = records[:, 58::3]
        values = records[:, 58:].reshape(-1, 2, 3)[:, :, 1:].copy().view("<f2")[:, :, 0]
        if peel.startswith("random"):
            expected = []
            for t in range(len(rows)):
                a, b = _word(12+2*t) % 192, _word(13+2*t) % 191
                expected.append((a, b + (b >= a)))
        else:
            expected = np.argsort(-np.abs(bulk), axis=1, kind="stable")[:, :2]
        np.testing.assert_array_equal(idx, expected)
        slots = np.arange(len(rows))[:, None], idx
        np.testing.assert_array_equal(values, bulk[slots].astype("<f2"))
        bulk[slots] = 0
    if pre:
        bulk = mix(bulk, method, False)
    out = (lattice(records, bulk, method, peeled) if method in ("d4", "cube", "six")
           else scalar(records, bulk, peeled))
    if peeled and not pre:
        out[slots] = values
    out = mix(out, method, True)
    if pre:
        out[slots] = values
    return out


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = Codec()

    def test_basis(self):
        for inverse in (False, True):
            eye = np.eye(192, dtype=np.float32)
            expected = transform_matrix() / 24
            self.assertEqual(self.codec.lib.wave_mix(eye.ctypes.data, 192, 1, inverse), 0)
            target = expected if inverse else expected.T
            self.assertLess(np.max(np.abs(eye-target)), 1e-6)

    def test_wire(self):
        rng = np.random.default_rng(519)
        k, v = rng.standard_normal((2, 1, 3, 24, 64), dtype=np.float32)
        query = rng.standard_normal((9, 64), dtype=np.float32)
        bias = rng.standard_normal((3, 64), dtype=np.float32)
        phase = phases(24)
        offset = rotate(bias.astype("<f2").astype(np.float32)[:, None], phase)
        for method in METHODS:
            for peel in (("none",) if method == "kivi" else PEELS):
                with self.subTest(method=method, peel=peel):
                    wire = self.codec.pack(k, v, phase, bias, method, peel)
                    packed = wire[0, 385:].reshape(2, 24, 64)
                    decoded = self.codec.unpack(wire, phase)
                    for plane, data in enumerate((k[0]-offset, v[0])):
                        channels = method == "kivi" and not plane
                        rows = data.transpose(1, 0, 2).reshape(24, 192)
                        if channels:
                            rows = rows.T.reshape(24, 192)
                        ref = reference(packed[plane], rows, method, peel)
                        if channels:
                            ref = ref.reshape(192, 24).T
                        ref = ref.reshape(24, 3, 64).transpose(1, 0, 2)
                        same(decoded[plane][0], ref if plane else ref + offset)
                    keys = decoded[0][0].repeat(3, axis=0).astype(np.float64)
                    dots = np.cumsum(keys*query[:, None], axis=-1)[:, :, -1].T
                    same(self.codec.scores(wire, phase, query), dots.astype(np.float32))


if __name__ == "__main__":
    unittest.main()
