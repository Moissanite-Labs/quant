"""Direct Q4_K with optional blockwise, trace-regularized error compensation."""

from __future__ import annotations

from array import array
from collections.abc import Iterable
import ctypes as ct
from functools import cache
import math
from pathlib import Path
import struct

from ..codecs._validation import require

_K = 256
_D = ct.POINTER(ct.c_double)
_F = ct.POINTER(ct.c_float)


@cache
def _library():
    path = Path(__file__).resolve().parents[2] / "build" / "libsqgguf.so"
    if not path.is_file():
        raise FileNotFoundError("run make gguf in the checkout or use native=False")
    lib = ct.CDLL(str(path))
    lib.sq_factor.argtypes = [_D, ct.c_double, _D]
    lib.sq_pack.argtypes = [ct.c_size_t, ct.c_size_t, _F, _D, _D, ct.c_void_p]
    lib.sq_unpack.argtypes = [ct.c_size_t, ct.c_char_p, _F]
    return lib


def _pointer(values: array | None):
    if values is None:
        return None
    scalar = ct.c_float if values.typecode == "f" else ct.c_double
    return (scalar * len(values)).from_buffer(values)


def _factor_py(h: array, shift: float) -> array:
    """Reverse Cholesky and triangular solves in binary64, without BLAS."""
    r = [[0.0] * _K for _ in range(_K)]
    u = [[0.0] * _K for _ in range(_K)]
    for i in reversed(range(_K)):
        for j in reversed(range(i, _K)):
            v = h[i*_K+j] + (shift if i == j else 0.0)
            for k in range(j + 1, _K):
                v -= r[i][k] * r[j][k]
            if i == j:
                require(v > 0 and math.isfinite(v), "Q4K_SPD", "H + shift I must be positive definite")
                r[i][i] = math.sqrt(v)
            else:
                r[i][j] = v / r[j][j]
        u[i][i] = 1 / r[i][i]
        for j in range(i + 1, _K):
            v = 0.0
            for k in range(i + 1, j + 1):
                v -= r[i][k] * u[k][j]
            u[i][j] = v / r[i][i]
    return array("d", (v for row in u for v in row))


def _blocks(h, width):
    """Gather only the principal blocks. Never expand a block stack to width²."""
    stacked = len(h) == width // _K
    require(stacked or len(h) == width, "Q4K_SHAPE", "expected a square H or a stack of 256x256 blocks")
    for start in range(0, width, _K):
        rows = h[start // _K] if stacked else h[start:start+_K]
        require(len(rows) == _K and all(len(r) == (_K if stacked else width) for r in rows),
                "Q4K_SHAPE", "bad Hessian row length")
        data = array("d")
        for row in rows:
            data.extend(iter(row if stacked else row[start:start+_K]))
        require(all(map(math.isfinite, data)), "Q4K_FINITE", "nonfinite Hessian")
        for i in range(_K):
            require(all(math.isclose(data[i*_K+j], data[j*_K+i], rel_tol=1e-6, abs_tol=1e-12)
                        for j in range(i)), "Q4K_SYMMETRY", "asymmetric Hessian block")
        yield data


def _nearest(x: float, limit: int) -> int:
    return int(min(limit, max(0.0, x)) + 0.5)


def _code(x, scale, offset):
    return _nearest((x + offset) / scale, 15) if scale else 0


def _refine(group, weights, d, dm, s, m):
    best = math.inf
    pair = s, m
    for a in range(max(0, s-2), min(63, s+2 if d else 0) + 1):
        for b in range(max(0, m-2), min(63, m+2 if dm else 0) + 1):
            err = 0.0
            step, bias = d*a, dm*b
            for x, w in zip(group, weights):
                delta = x - (step*_code(x, step, bias) - bias)
                err += w * delta * delta
            if err < best:
                best, pair = err, (a, b)
    return pair


def _encode(x, weights, u):
    require(all(map(math.isfinite, x)), "Q4K_FINITE", "nonfinite weights")
    groups = [x[i:i+32] for i in range(0, _K, 32)]
    offsets = [max(0.0, -min(g)) for g in groups]
    steps = [(max(g) + m) / 15 for g, m in zip(groups, offsets)]
    try:
        header = struct.pack("<ee", max(0.0, *steps)/63, max(offsets)/63)
    except OverflowError as exc:
        raise ValueError("Q4_K scale overflows FP16") from exc
    d, dm = struct.unpack("<ee", header)
    scales, minima, codes = [], [], []
    work = list(x)
    for g, group in enumerate(groups):
        s = _nearest(steps[g] / d, 63) if d else 0
        m = _nearest(offsets[g] / dm, 63) if dm else 0
        if weights is not None:
            s, m = _refine(group, weights[32*g:32*g+32], d, dm, s, m)
        scales.append(s)
        minima.append(m)
        for i in range(32*g, 32*g+32):
            q = _code(work[i], d*s, dm*m)
            codes.append(q)
            if u is not None:
                decoded, = struct.unpack("<f", struct.pack("<f", d*s*q - dm*m))
                error = (work[i] - decoded) / u[i*_K+i]
                require(math.isfinite(error), "Q4K_FINITE", "nonfinite feedback")
                for j in range(i+1, _K):
                    work[j] -= error * u[i*_K+j]

    fields = bytes(v[i] | ((v[i+4] >> 4) << 6) for v in (scales, minima) for i in range(4))
    fields += bytes((scales[i] & 15) | ((minima[i] & 15) << 4) for i in range(4, 8))
    qs = bytes(codes[j+i] | (codes[j+i+32] << 4) for j in range(0, _K, 64) for i in range(32))
    return header + fields + qs


class Q4K:
    """Reusable calibration for a matrix with 'width' columns, tiled by rows.

    Supply a dense Hessian or its principal 256-column blocks for PC-WSC.
    An imatrix is the diagonal-only case. No calibration selects min/max RTN.
    """

    def __init__(self, width: int, *, hessian=None, imatrix=None, ridge=0.15, native=True):
        require(type(width) is int and width > 0 and width % _K == 0,
                "Q4K_SHAPE", "width must be a positive multiple of 256")
        require(imatrix is None or hessian is None, "Q4K_CALIB", "choose imatrix or Hessian")
        require(math.isfinite(ridge) and ridge >= 0, "Q4K_RIDGE", "expected finite nonnegative ridge")
        self._width = width
        self._lib = _library() if native else None
        self._upper = self._weights = None
        if hessian is None and imatrix is None:
            return
        blocks = list(_blocks(hessian, width)) if hessian is not None else []
        diag = (array("d", (v for h in blocks for v in h[::_K+1])) if blocks else array("d", imatrix))
        require(len(diag) == width and all(v >= 0 and math.isfinite(v) for v in diag),
                "Q4K_DIAG", "expected one nonnegative finite importance per column")
        shift = ridge * (math.fsum(diag) / width)
        self._weights = array("d", (v + shift for v in diag))
        require(all(0 < v < math.inf for v in self._weights), "Q4K_SPD", "nonpositive regularized diagonal")
        if blocks:
            self._upper = array("d")
            for h in blocks:
                if native:
                    u = array("d", [0]) * (_K * _K)
                    rc = self._lib.sq_factor(_pointer(h), shift, _pointer(u))
                    require(rc == 0, "Q4K_SPD", "H + shift I must be positive definite")
                else:
                    u = _factor_py(h, shift)
                self._upper.extend(u)

    def pack(self, values: Iterable[float]) -> bytes:
        """Quantize one or more complete rows into consecutive 144-byte blocks."""
        x = values if isinstance(values, array) and values.typecode == "f" else array("f", values)
        require(len(x) > 0 and len(x) % self._width == 0, "Q4K_SHAPE", "expected complete rows")
        if self._lib:
            out = ct.create_string_buffer(len(x) // _K * 144)
            rc = self._lib.sq_pack(len(x) // self._width, self._width, _pointer(x),
                                   _pointer(self._weights), _pointer(self._upper), out)
            require(rc == 0, "Q4K_RANGE", "nonfinite value or scale overflows FP16")
            return out.raw
        result = bytearray()
        for i in range(0, len(x), _K):
            j = i % self._width
            w = None if self._weights is None else self._weights[j:j+_K]
            u = None if self._upper is None else self._upper[j*_K:(j+_K)*_K]
            result.extend(_encode(x[i:i+_K], w, u))
        return bytes(result)

    def unpack(self, data: bytes) -> array:
        """Decode full rows to FP32."""
        require(isinstance(data, bytes) and len(data) > 0 and len(data) % (self._width//_K*144) == 0,
                "Q4K_SHAPE", "expected complete Q4_K rows")
        if self._lib:
            blocks = len(data) // 144
            out = array("f", [0]) * (blocks*_K)
            rc = self._lib.sq_unpack(blocks, data, _pointer(out))
            require(rc == 0, "Q4K_RANGE", "nonfinite Q4_K scale")
            return out
        from .reader import dequantize

        out = dequantize(data, "Q4_K")
        require(all(map(math.isfinite, out)), "Q4K_RANGE", "nonfinite Q4_K scale")
        return out
