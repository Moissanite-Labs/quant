"""Blockwise PC-WSC-W on standard Q4_K and Q4_0 grids."""

from __future__ import annotations

from array import array
from collections.abc import Iterable
import ctypes as ct
from dataclasses import dataclass
from functools import cache
import math
from pathlib import Path
import struct

from ..codecs._validation import require
from .writer import _f32, pack

_MODES = ("weighted", "diagonal", "cholesky", "legacy")
_D = ct.POINTER(ct.c_double)
_F = ct.POINTER(ct.c_float)


@cache
def _library():
    path = Path(__file__).resolve().parents[2] / "build" / "libsqgguf.so"
    if not path.is_file():
        raise FileNotFoundError("run make gguf in the checkout or use native=False")
    lib = ct.CDLL(str(path))
    lib.sq_factor_n.argtypes = [ct.c_int, _D, ct.c_double, _D]
    lib.sq_pack_q4.argtypes = [ct.c_int, ct.c_size_t, ct.c_size_t, _F, _D, _D, _D,
                               ct.c_int, ct.c_int, ct.c_void_p]
    lib.sq_pack_q8.argtypes = [ct.c_size_t, _F, ct.c_void_p]
    lib.sq_unpack.argtypes = lib.sq_unpack_q40.argtypes = [ct.c_size_t, ct.c_char_p, _F]
    return lib


def _pointer(values: array | None):
    if values is None:
        return None
    scalar = ct.c_float if values.typecode == "f" else ct.c_double
    return (scalar * len(values)).from_buffer(values)


def _factor_py(h: array, shift: float, n: int) -> array:
    """Reverse Cholesky and triangular solves in binary64, without BLAS."""
    r = [[0.0] * n for _ in range(n)]
    u = [[0.0] * n for _ in range(n)]
    for i in reversed(range(n)):
        for j in reversed(range(i, n)):
            v = h[i*n+j] + (shift if i == j else 0.0)
            for k in range(j + 1, n):
                v -= r[i][k] * r[j][k]
            if i == j:
                require(v > 0 and math.isfinite(v), "Q4K_SPD", "H + shift I must be positive definite")
                r[i][i] = math.sqrt(v)
            else:
                r[i][j] = v / r[j][j]
        u[i][i] = 1 / r[i][i]
        for j in range(i + 1, n):
            v = 0.0
            for k in range(i + 1, j + 1):
                v -= r[i][k] * u[k][j]
            u[i][j] = v / r[i][i]
            require(math.isfinite(u[i][j]), "Q4K_SPD", "inverse factor overflows binary64")
    return array("d", (v for row in u for v in row))


def _blocks(h, width, n):
    """Gather only the principal blocks. Never expand a block stack to width²."""
    stacked = len(h) == width // n
    require(stacked or len(h) == width, "Q4K_SHAPE", "expected a square H or a stack of principal blocks")
    for start in range(0, width, n):
        rows = h[start // n] if stacked else h[start:start+n]
        require(hasattr(rows, "__len__") and len(rows) == n and
                all(hasattr(r, "__len__") and len(r) == (n if stacked else width) for r in rows),
                "Q4K_SHAPE", "bad Hessian row length")
        data = array("d")
        for row in rows:
            data.extend(iter(row if stacked else row[start:start+n]))
        require(all(map(math.isfinite, data)), "Q4K_FINITE", "nonfinite Hessian")
        for i in range(n):
            require(all(math.isclose(data[i*n+j], data[j*n+i], rel_tol=1e-6, abs_tol=1e-12)
                        for j in range(i)), "Q4K_SYMMETRY", "asymmetric Hessian block")
            # Factorization uses the upper triangle. Mirror any accepted
            # roundoff so that scoring uses exactly the same symmetric H.
            data[i*n:i*n+i] = data[i:i*n:n]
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


def _half(x):
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError as exc:
        raise ValueError("scale overflows FP16") from exc


def _signed(x, d):
    return _nearest(x/d + 8, 15) - 8 if d else 0


@dataclass
class _Grid:
    d: float
    dm: float
    s: list[int]
    m: list[int]

    def snap(self, i, x):
        if len(self.s) == 1:
            return _signed(x, self.d)
        return _code(x, self.d*self.s[i//32], self.dm*self.m[i//32])

    def decode(self, i, q):
        return _f32(self.d*self.s[i//32]*q - self.dm*self.m[i//32])

    def encode(self, q):
        if len(self.s) == 1:
            return struct.pack("<e", self.d) + bytes((q[i]+8) | ((q[i+16]+8) << 4) for i in range(16))
        fields = bytes(v[i] | ((v[i+4] >> 4) << 6) for v in (self.s, self.m) for i in range(4))
        fields += bytes((self.s[i] & 15) | ((self.m[i] & 15) << 4) for i in range(4, 8))
        qs = bytes(q[j+i] | (q[j+i+32] << 4) for j in range(0, 256, 64) for i in range(32))
        return struct.pack("<ee", self.d, self.dm) + fields + qs


def _fit_group(x, w, base, offset):
    sw = sx = 0.0
    best, pair = math.inf, (base, offset)
    if not base:
        return pair
    for v, weight in zip(x, w):
        sw += weight
        sx += weight*v
    for t in range(-5, 12):
        trial = base*15/(15 + 0.2*t)
        sq = sqq = sxq = 0.0
        for v, weight in zip(x, w):
            q = _code(v, trial, offset)
            sq += weight*q
            sqq += weight*q*q
            sxq += weight*q*v
        det = sw*sqq - sq*sq
        step, bias = base, offset
        if t != -5 and det > 0:
            step = (sw*sxq - sq*sx)/det
            bias = (sq*sxq - sqq*sx)/det
            if bias < 0:
                bias, step = 0.0, sxq/sqq
            if not step > 0 or step >= 65520*63 or bias >= 65520*63:
                continue
        loss = 0.0
        for v, weight in zip(x, w):
            e = v - (step*_code(v, step, bias) - bias)
            loss += weight*e*e
        if loss < best:
            best, pair = loss, (step, bias)
    return pair


def _fit_k(x, w, legacy):
    steps, biases = [], []
    for i in range(0, 256, 32):
        group = x[i:i+32]
        bias = max(0.0, -min(group))
        step = (max(group) + bias)/15
        if w is not None and not legacy:
            step, bias = _fit_group(group, w[i:i+32], step, bias)
        steps.append(step)
        biases.append(bias)
    d, dm = _half(max(0.0, *steps)/63), _half(max(biases)/63)
    p = _Grid(d, dm, [], [])
    for i, (step, bias) in enumerate(zip(steps, biases)):
        s = _nearest(step/d, 63) if d else 0
        m = _nearest(bias/dm, 63) if dm else 0
        if w is not None:
            start = 32*i
            s, m = _refine(x[start:start+32], w[start:start+32], d, dm, s, m)
        p.s.append(s)
        p.m.append(m)
    return p


def _fit_0(x, w):
    d = _f32((max(x, key=abs) or 0.0)/-8)
    p = _Grid(_half(d), 0.0, [1], [0])
    if w is None:
        return p
    best = math.inf
    for t in (*range(-42, -25), *range(26, 43)):
        trial = d*32/t
        qq = xq = 0.0
        for v, weight in zip(x, w):
            q = _signed(v, trial)
            qq += weight*q*q
            xq += weight*q*v
        step = xq/qq if qq else d
        if not abs(step) < 65520:
            continue
        step = _half(step)
        loss = 0.0
        for v, weight in zip(x, w):
            e = v - step*_signed(v, step)
            loss += weight*e*e
        if loss < best:
            best, p.d = loss, step
    return p


def _snap(x, p, u):
    work, codes = list(x), []
    n = len(x)
    for i, v in enumerate(work):
        q = p.snap(i, v)
        codes.append(q)
        if u is not None:
            error = (v - p.decode(i, q))/u[i*n+i]
            require(math.isfinite(error), "Q4K_FINITE", "nonfinite feedback")
            for j in range(i+1, n):
                work[j] -= error*u[i*n+j]
    return codes


def _product(x, h, w):
    if h is None:
        return [a*b for a, b in zip(x, w)]
    n = len(x)
    y = [0.0]*n
    for i, v in enumerate(x):
        for j in range(n):
            y[j] += v*h[i*n+j]
    return y


def _refit(x, w, h, p, codes):
    a = [p.s[i//32]*q for i, q in enumerate(codes)]
    b = [-p.m[i//32] for i in range(len(x))]
    ha, hb = _product(a, h, w), _product(b, h, w)
    aa = ab = bb = ax = bx = 0.0
    for i, v in enumerate(x):
        aa += a[i]*ha[i]
        ax += v*ha[i]
        ab += b[i]*ha[i]
        bb += b[i]*hb[i]
        bx += v*hb[i]
    det = aa*bb - ab*ab
    d, dm = p.d, p.dm
    if det > 0:
        d, dm = (ax*bb - bx*ab)/det, (bx*aa - ax*ab)/det
    elif aa > 0:
        d = (ax - ab*dm)/aa
    elif bb > 0:
        dm = bx/bb
    if (len(x) == 32 or d >= 0) and dm >= 0 and abs(d) < 65520 and dm < 65520:
        d, dm = _half(d), _half(dm)
    else:
        d, dm = p.d, p.dm
    trial = _Grid(d, dm, p.s.copy(), p.m.copy())
    if len(x) == 256:
        for g in range(8):
            i = g*32
            trial.s[g], trial.m[g] = _refine(x[i:i+32], w[i:i+32], d, dm, p.s[g], p.m[g])
    return trial


def _residual(x, p, codes):
    return [v - p.decode(i, codes[i]) for i, v in enumerate(x)]


def _sweep(x, h, p, codes):
    n = len(x)
    y = _product(_residual(x, p, codes), h, None)
    q = codes.copy()
    for i in reversed(range(n)):
        before = p.decode(i, q[i])
        q[i] = p.snap(i, before + y[i]/h[i*n+i])
        change = before - p.decode(i, q[i])
        if change:
            for j in range(n):
                y[j] += change*h[i*n+j]
    return q


def _encode(x, w, u, h, mode, passes):
    require(all(map(math.isfinite, x)), "Q4K_FINITE", "nonfinite weights")
    if len(x) == 32 and w is None:
        try:
            return pack(x, "Q4_0")
        except OverflowError as exc:
            raise ValueError("scale overflows FP16") from exc

    def fit(weights):
        return _fit_0(x, weights) if len(x) == 32 else _fit_k(x, weights, mode == "legacy")

    def loss(grid, q, metric):
        e = _residual(x, grid, q)
        total = 0.0
        for a, b in zip(e, _product(e, metric, w)):
            total += a*b
        require(math.isfinite(total), "Q4K_FINITE", "nonfinite block loss")
        return total

    def consider(grid, q, metric):
        nonlocal cost, p, codes
        value = loss(grid, q, metric)
        if value < cost:
            cost, p, codes = value, grid, q

    p = fit(None if mode == "cholesky" else w)
    if w is None or mode in ("cholesky", "legacy"):
        return p.encode(_snap(x, p, u))
    codes = _snap(x, p, None)
    cost = loss(p, codes, None)
    if len(x) == 256:
        trial = _refit(x, w, None, p, codes)
        consider(trial, _snap(x, trial, None), None)
    if u is not None:
        cost = loss(p, codes, h)
        consider(p, _snap(x, p, u), h)
        trial = fit(None)
        consider(trial, _snap(x, trial, u), h)
        for _ in range(passes):
            trial = _refit(x, w, h, p, codes)
            consider(trial, _snap(x, trial, u), h)
            consider(p, _sweep(x, h, p, codes), h)
    return p.encode(codes)


def pack_q8(values: array) -> bytes:
    """Native reference rounding for uncalibrated Q8_0 embeddings."""
    require(isinstance(values, array) and values.typecode == "f" and len(values) and len(values) % 32 == 0,
            "Q8_SHAPE", "expected complete 32-weight blocks")
    out = ct.create_string_buffer(len(values)//32*34)
    rc = _library().sq_pack_q8(len(values)//32, _pointer(values), out)
    require(rc == 0, "Q8_RANGE", "nonfinite value or scale overflows FP16")
    return out.raw


class _Q4:
    def __init__(self, width: int, *, hessian=None, imatrix=None, ridge=0.15, native=True,
                 mode="weighted", passes=1):
        n = self.block
        require(type(width) is int and width > 0 and width % n == 0,
                "Q4K_SHAPE", f"width must be a positive multiple of {n}")
        require(mode in _MODES and (n == 256 or mode != "legacy") and
                type(passes) is int and 0 <= passes <= 2,
                "Q4K_OPTIONS", "invalid mode or pass count")
        require(imatrix is None or (hessian is None and mode != "cholesky"),
                "Q4K_CALIB", "choose imatrix or Hessian, feedback requires a Hessian")
        require(math.isfinite(ridge) and ridge >= 0, "Q4K_RIDGE", "expected finite nonnegative ridge")
        self._width, self._mode, self._passes = width, mode, passes
        self._lib = _library() if native else None
        self._upper = self._weights = self._metric = None
        if hessian is None and imatrix is None:
            return
        blocks = list(_blocks(hessian, width, n)) if hessian is not None else []
        diag = (array("d", (v for h in blocks for v in h[::n+1])) if blocks else array("d", imatrix))
        require(len(diag) == width and all(v >= 0 and math.isfinite(v) for v in diag),
                "Q4K_DIAG", "expected one nonnegative finite importance per column")
        try:
            shift = ridge * (math.fsum(diag) / width)
        except OverflowError as exc:
            raise ValueError("Hessian trace exceeds binary64 range") from exc
        self._weights = array("d", (v + shift for v in diag))
        require(all(0 < v < math.inf for v in self._weights), "Q4K_SPD", "nonpositive regularized diagonal")
        if blocks and mode != "diagonal":
            self._upper = array("d")
            if mode == "weighted":
                self._metric = array("d")
            for h in blocks:
                if native:
                    u = array("d", [0]) * (n*n)
                    rc = self._lib.sq_factor_n(n, _pointer(h), shift, _pointer(u))
                    require(rc == 0, "Q4K_SPD", "H + shift I must be positive definite")
                else:
                    u = _factor_py(h, shift, n)
                self._upper.extend(u)
                if self._metric is not None:
                    for i in range(0, n*n, n+1):
                        h[i] += shift
                    self._metric.extend(h)

    def pack(self, values: Iterable[float]) -> bytes:
        """Quantize complete rows on the stored FP16 grid."""
        x = values if isinstance(values, array) and values.typecode == "f" else array("f", values)
        require(len(x) > 0 and len(x) % self._width == 0, "Q4K_SHAPE", "expected complete rows")
        n = self.block
        if self._lib:
            out = ct.create_string_buffer(len(x)//n*self.size)
            rc = self._lib.sq_pack_q4(n, len(x)//self._width, self._width, _pointer(x),
                                      _pointer(self._weights), _pointer(self._upper), _pointer(self._metric),
                                      _MODES.index(self._mode), self._passes, out)
            require(rc == 0, "Q4K_RANGE", "nonfinite value or scale overflows FP16")
            return out.raw
        result = bytearray()
        for i in range(0, len(x), n):
            j = i % self._width
            w = None if self._weights is None else self._weights[j:j+n]
            u = None if self._upper is None else self._upper[j*n:(j+n)*n]
            h = None if self._metric is None else self._metric[j*n:(j+n)*n]
            result.extend(_encode(x[i:i+n], w, u, h, self._mode, self._passes))
        return bytes(result)

    def unpack(self, data: bytes) -> array:
        """Decode full rows to FP32."""
        require(isinstance(data, bytes) and data and len(data) % (self._width//self.block*self.size) == 0,
                "Q4K_SHAPE", f"expected complete {self.kind} rows")
        if self._lib:
            blocks = len(data)//self.size
            out = array("f", [0]) * (blocks*self.block)
            decode = self._lib.sq_unpack if self.block == 256 else self._lib.sq_unpack_q40
            require(decode(blocks, data, _pointer(out)) == 0, "Q4K_RANGE", "nonfinite Q4 scale")
            return out
        from .reader import dequantize

        out = dequantize(data, self.kind)
        require(all(map(math.isfinite, out)), "Q4K_RANGE", "nonfinite Q4 scale")
        return out


class Q4K(_Q4):
    """Affine 256-weight blocks. A Hessian enables PC-WSC-W, an imatrix fits
    diagonal scales only, and omitting both selects min/max RTN.
    """

    block, size, kind = 256, 144, "Q4_K"


class Q40(_Q4):
    """Signed 32-weight blocks with the same calibration options as Q4K."""

    block, size, kind = 32, 18, "Q4_0"
