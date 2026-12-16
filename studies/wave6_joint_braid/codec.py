"""Sealed 3 × 64 KV streams. Each prompt and layer owns its bias header."""

import ctypes as ct
from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from geometry import book
from model import BLOCK, rotate

METHODS = ("d4", "cube", "six", "had", "thorp", "kivi")
PEELS = ("none", "pre", "post", "random_pre", "random_post")
WIDTH, RECORD, HEADER = 192, 64, 385


def budget(method, peel, length):
    """Derive the complete per-layer wire cost from the fields, in bits."""
    if method not in METHODS or peel not in PEELS or length <= 0 or length % BLOCK:
        raise ValueError("invalid method, peeling or sealed length")
    peeled = peel != "none"
    if method == "kivi" and peeled:
        raise ValueError("KIVI uses unmodified channel groups")
    if method in ("d4", "cube"):
        direction = 5 if method == "d4" else 4
        record = 32 + 48 * (direction + (10 - direction - peeled))
    elif method == "six":
        record = 32 + 32 * 10 + 16 * (5 - 2 * peeled) + 16 * (5 - peeled)
    else:
        record = 192 * 2 + (5 if peeled else 8) * 2 * 8
    record += peeled * 2 * (8 + 16)
    bits = 8 + WIDTH * 16 + length * 2 * record
    if bits != 8 * (HEADER + 2 * length * RECORD):
        raise ArithmeticError("field budget differs from physical wire size")
    return Fraction(bits, 2 * WIDTH * length)


def _rows(x):
    data = np.require(x.transpose(0, 2, 1, 3), requirements=["C", "A"])
    return data.reshape(len(x), -1, WIDTH)


def _channels(x, inverse=False):
    """Transpose only within sealed tiles. No scale spans a future tile."""
    shape = (WIDTH, BLOCK) if inverse else (BLOCK, WIDTH)
    tiles = x.reshape(-1, *shape).transpose(0, 2, 1)
    return np.ascontiguousarray(tiles).reshape(x.shape)


def _offset(header, phase, length):
    bias = header[1:].view("<f2").astype(np.float32).reshape(3, 1, 64)
    if not np.isfinite(bias).all():
        raise ValueError("invalid bias")
    c, s = (np.asarray(p[:length], np.float32) for p in phase)
    if any(p.shape != (length, 32) or not (np.abs(p) <= 1).all() for p in (c, s)):
        raise ValueError("expected finite split-half RoPE phases")
    return _rows(rotate(bias, (c, s))[None])[0]


def _tag(method, peel):
    return METHODS.index(method) * len(PEELS) + PEELS.index(peel)


class Codec:
    def __init__(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "kernel.so"
            subprocess.run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                            "-ffp-contract=off", "-shared", "-fPIC",
                            str(Path(__file__).with_name("kernel.c")), "-lm", "-o", str(lib)],
                           check=True)
            self.lib = ct.CDLL(str(lib))
        ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_size_t
        self.lib.wave_mix.argtypes = [ptr, size, integer, integer]
        tail = [size, integer, integer, ptr]
        for fn in (self.lib.wave_pack, self.lib.wave_unpack):
            fn.argtypes = [ptr, ptr, *tail]
        self.lib.wave_score.argtypes = [ptr, ptr, ptr, ptr, *tail]
        self.lib.wave_kivi_score.argtypes = [ptr, ptr, ptr, ptr, size]
        self.tables = {}

    def _args(self, n, method, peel):
        if method in METHODS[:3] and method not in self.tables:
            self.tables[method] = book(method)
        table = self.tables.get(method)
        return (n, METHODS.index(method), PEELS.index(peel),
                table.ctypes.data if table is not None else None)

    def pack(self, k, v, phase, bias, method, peel="none"):
        """Encode post-RoPE K and raw V of shape [batch, 3, length, 64]."""
        batch, heads, length, dim = k.shape
        if (not batch or (heads, dim) != (3, 64) or k.shape != v.shape
                or k.dtype != np.float32 or v.dtype != np.float32
                or bias.shape != (3, 64) or not (np.abs(bias) <= 65504).all()):
            raise ValueError("invalid KV shape, dtype or calibration")
        rate = budget(method, peel, length)
        wire = np.empty((batch, HEADER + 2 * length * RECORD), np.uint8)
        wire[:, 0] = _tag(method, peel)
        wire[:, 1:HEADER] = np.ascontiguousarray(bias, "<f2").reshape(-1).view("u1")
        offset = _offset(wire[0, :HEADER], phase, length)
        keys = _rows(k) - offset
        if method == "kivi":
            keys = _channels(keys)
        args = self._args(length, method, peel)
        for plane, data in enumerate((keys, _rows(v))):
            for x, buf in zip(data, wire[:, HEADER + plane * length * RECORD:]):
                if self.lib.wave_pack(x.ctypes.data, buf.ctypes.data, *args):
                    raise ValueError("invalid KV input")
        if rate != Fraction(wire.nbytes * 8, k.size + v.size):
            raise ArithmeticError("unexpected KV stream size")
        return wire

    @staticmethod
    def _parse(wire, phase):
        if (wire.ndim != 2 or wire.dtype != np.uint8 or not wire.flags.c_contiguous
                or not len(wire) or wire.shape[1] <= HEADER
                or (wire[:, :HEADER] != wire[0, :HEADER]).any()):
            raise ValueError("invalid KV wire or inconsistent headers")
        length, rem = divmod(wire.shape[1] - HEADER, 2 * RECORD)
        code, side = divmod(int(wire[0, 0]), len(PEELS))
        if rem or code >= len(METHODS):
            raise ValueError("invalid KV length or tag")
        method, peel = METHODS[code], PEELS[side]
        budget(method, peel, length)
        return length, method, peel, _offset(wire[0, :HEADER], phase, length)

    def unpack(self, wire, phase):
        length, method, peel, offset = self._parse(wire, phase)
        args = self._args(length, method, peel)
        decoded = []
        for plane in range(2):
            rows = np.empty((len(wire), length, WIDTH), np.float32)
            for buf, x in zip(wire[:, HEADER + plane * length * RECORD:], rows):
                if self.lib.wave_unpack(buf.ctypes.data, x.ctypes.data, *args):
                    raise ValueError("invalid KV payload")
            if not plane:
                if method == "kivi":
                    rows = _channels(rows, inverse=True)
                rows += offset
            decoded.append(rows.reshape(len(wire), length, 3, 64).transpose(0, 2, 1, 3))
        return tuple(decoded)

    def values(self, wire, phase):
        """Read the V plane alone for use after fused K scoring."""
        n, method, peel, _ = self._parse(wire, phase)
        if len(wire) != 1:
            raise ValueError("expected one stream")
        values = np.empty((n, 3, 64), np.float32)
        if self.lib.wave_unpack(wire.ctypes.data + HEADER + n * RECORD, values.ctypes.data,
                                *self._args(n, method, peel)):
            raise ValueError("invalid value plane")
        return values

    def scores(self, wire, phase, query):
        """Decode each key once for nine unscaled grouped-query dot products."""
        length, method, peel, offset = self._parse(wire, phase)
        if len(wire) != 1 or query.shape != (9, 64):
            raise ValueError("fused scores require one stream and nine heads")
        query = np.require(query, dtype=np.float32, requirements=["C", "A"])
        scores = np.empty((length, 9), np.float32)
        fn, args = self._score_args(length, method, peel)
        if fn(wire.ctypes.data + HEADER, query.ctypes.data, offset.ctypes.data,
              scores.ctypes.data, *args):
            raise ValueError("invalid fused score input")
        return scores

    def _score_args(self, length, method, peel):
        if method == "kivi":
            return self.lib.wave_kivi_score, (length,)
        return self.lib.wave_score, self._args(length, method, peel)

    def benchmark(self, wire, phase, k, query):
        """Median native time on one live prompt. Exclude conversion of Python arrays."""
        n, method, peel, offset = self._parse(wire, phase)
        if k.shape != (len(wire), 3, n, 64) or k.dtype != np.float32 or query.shape != (9, 64):
            raise ValueError("benchmark inputs must match the wire")
        args = self._args(n, method, peel)
        x = _rows(k[:1])[0] - offset
        if method == "kivi":
            x = _channels(x)
        buf = np.empty((n, RECORD), np.uint8)
        dest = np.empty_like(x)
        query = np.require(query, dtype=np.float32, requirements=["C", "A"])
        scores = np.empty((n, 9), np.float32)

        def measure(fn, tail, *ptrs):
            samples = []
            for _ in range(7):
                start = time.perf_counter_ns()
                if fn(*ptrs, *tail):
                    raise ArithmeticError("native benchmark failed")
                samples.append((time.perf_counter_ns() - start) / n)
            return float(np.median(samples))

        pack = measure(self.lib.wave_pack, args, x.ctypes.data, buf.ctypes.data)
        if not np.array_equal(buf.ravel(), wire[0, HEADER:HEADER + n * RECORD]):
            raise ArithmeticError("nondeterministic packing")
        decode = measure(self.lib.wave_unpack, args, buf.ctypes.data, dest.ctypes.data)
        stats = dict(pack_ns=pack, decode_ns=decode, decode_Mvec_s=1000 / decode)
        fn, args = self._score_args(n, method, peel)
        stats["score_ns"] = measure(fn, args, buf.ctypes.data, query.ctypes.data,
                                    offset.ctypes.data, scores.ctypes.data)
        if method == "kivi":
            dest = _channels(dest, inverse=True)
        keys = (dest + offset).reshape(n, 3, 64).astype(np.float64)
        ref = np.einsum("nhi,hgi->nhg", keys, query.reshape(3, 3, 64).astype(np.float64))
        err = np.max(np.abs(scores - ref.reshape(n, 9).astype(np.float32)))
        if not err < 1e-6:
            raise ArithmeticError(f"fused score discrepancy {err}")
        stats["score_max_abs"] = float(err)
        return stats
