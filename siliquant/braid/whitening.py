"""Binary64 whitening and a blockwise SmolLM2 calibration experiment."""

import ctypes as ct
from functools import cache
import json
import math
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

_HERE = Path(__file__).resolve().parent
_TOL = (1e-2, 1e-3, 1e-6)
_SIZES = (32, 64, 128, 192, 256)


def _lapack():
    """Use one LP64 LAPACKE/CBLAS implementation for all timed methods."""
    try:
        import scipy
    except ImportError:
        pass
    else:
        libs = Path(scipy.__file__).resolve().parent.parent / "scipy.libs"
        for so in sorted(libs.glob("libscipy_openblas-*.so")):
            return ["-DSCIPY_BLAS", str(so), f"-Wl,-rpath,{libs}"]
    return ["-llapacke", "-lopenblas"]


class Whitening:
    """Compile out of tree. The default needs only C11 and libm."""

    def __init__(self, work: Path, lapack=False):
        flags = ["-DUSE_LAPACK", str(_HERE.parent / "gguf/q4k.c"), *_lapack()] if lapack else []
        with TemporaryDirectory(dir=work) as build:
            so = Path(build) / "white.so"
            subprocess.run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                            "-shared", "-fPIC", str(_HERE / "zolotarev_white.c"),
                            *flags, "-lm", "-o", str(so)], check=True)
            self.lib = ct.CDLL(str(so))
        i, d, p, s = ct.c_int, ct.c_double, ct.c_void_p, ct.c_size_t
        self.lib.sq_white.argtypes = [i, p, d, d, i, i, p, p]
        self.lib.sq_white_poly.argtypes = [i, p, d, i, p, p]
        if lapack:
            self.lib.sq_white_eigh.argtypes = [i, p, p, p, p]
            self.lib.sq_factor_n.argtypes = [i, p, d, p]
            self.lib.sq_pack_q4.argtypes = [i, s, s, p, p, p, p, i, i, p]
            self.lib.sq_unpack.argtypes = self.lib.sq_unpack_q40.argtypes = [s, p, p]

    def roots(self, h, degree=10, steps=2):
        """Return (H^-1/2, H^1/2). The live timing assumes known bounds."""
        h = np.require(h, dtype=np.float64, requirements=("C", "A"))
        if (h.ndim != 2 or not 1 <= len(h) <= 256 or h.shape[1] != len(h)
                or not np.isfinite(h).all() or not np.array_equal(h, h.T)):
            raise ValueError("expected a finite symmetric matrix of size 1..256")
        eig = np.linalg.eigvalsh(h)
        inv, root = np.empty_like(h), np.empty_like(h)
        if self.lib.sq_white(len(h), h.ctypes.data, eig[0], eig[-1], degree, steps,
                             inv.ctypes.data, root.ctypes.data):
            raise ValueError("invalid degree, steps or spectrum")
        return inv, root


def _quintic(low, high):
    """Polar Express odd quintic exchange on [low, high]."""
    # Exchange in monomials loses the derivative roots on narrow
    # intervals. Use the limiting Taylor quintic, with cubic error bound.
    width = (high-low)/high
    if width < 1e-3:
        return (15/(8*high), -10/(8*high**3), 3/(8*high**5)), 3*width**3
    x = np.linspace(low, high, 4)
    x[1:3] = (3*low+high)/4, (low+3*high)/4
    signs = np.array([1, -1, 1, -1])
    for _ in range(20):
        m = np.column_stack((x, x**3, x**5, signs))
        a, b, c, e = np.linalg.solve(m, np.ones(4))
        s = math.sqrt(9*b*b - 20*a*c)
        x[1] = math.sqrt((-3*b-s)/(10*c))
        x[2] = math.sqrt((-3*b+s)/(10*c))
        y = x*(a+x*x*(b+x*x*c))
        if np.max(np.abs(y - (1-signs*e))) < 2e-14:
            return (a, b, c), abs(e)
    raise ArithmeticError("quintic exchange failed")


def _prefixes(eig, name):
    """Predict the first passing prefix on the actual spectrum, off clock."""
    s = np.sqrt(eig/eig[-1])
    lo, hi = s[0], 1
    coeff = []
    hits = {}
    for _ in range(64):
        if name == "PE":
            abc, delta = _quintic(lo, hi)
            lo, hi = 1-delta, 1+delta
        else:
            abc = 1.5, -0.5, 0
        coeff.append(abc)
        a, b, c = abc
        s *= a+s*s*(b+c*s*s)
        error = math.sqrt(np.sum((s-1)**2/eig)/np.sum(1/eig))
        for tol in _TOL:
            if error <= tol:
                hits.setdefault(tol, len(coeff))
        if len(hits) == len(_TOL):
            return np.asarray(coeff, dtype=np.float64), hits
    raise ArithmeticError("unresolved control tolerance")


def _timed(fn, *args):
    start = perf_counter_ns()
    rc = fn(*args)
    elapsed = perf_counter_ns()-start
    if rc:
        raise ArithmeticError(f"{fn.__name__} failed")
    return elapsed/1e6


@cache
def _hadamard(n):
    q = np.ones((1, 1))
    while len(q) < n:
        q = np.block([[q, q], [q, -q]])
    return q/math.sqrt(n)


def _rtn(lib, w):
    rows, n = w.shape
    x = np.ascontiguousarray(w, dtype=np.float32)
    data = np.empty(x.size*18//32, dtype=np.uint8)
    out = np.empty_like(x)
    unpack = lib.sq_unpack if n == 256 else lib.sq_unpack_q40
    if (lib.sq_pack_q4(n, rows, n, x.ctypes.data, None, None, None, 0, 0, data.ctypes.data)
            or unpack(rows, data.ctypes.data, out.ctypes.data)):
        raise ArithmeticError("rotation codec failed")
    return out.astype(np.float64)


def _rotation(lib, h, w, eig):
    """Matched Q4 reconstruction loss on the original block metric."""
    n = len(h)
    sqrt_h, z = np.empty_like(h), np.empty_like(h)
    q = _hadamard(n)

    def energy(x):
        return float(np.sum((x@h)*x))

    out = {"energy": energy(w), "RTN": energy(_rtn(lib, w)-w)}
    for name in ("eigh", "Z10"):
        args = n, h.ctypes.data
        dest = z.ctypes.data, sqrt_h.ctypes.data
        if name == "eigh":
            ms = _timed(lib.sq_white_eigh, *args, eig.ctypes.data, *dest)
        else:
            ms = _timed(lib.sq_white, *args, eig[0], eig[-1], 10, 2, *dest)
        restored = _rtn(lib, w@sqrt_h@q)@q.T@z
        out[name] = energy(restored-w)
        out[name+"_roots_ms"] = ms
    return out


def _block(lib, h, w, native):
    n = len(h)
    eig = np.empty(n)
    ref, z = np.empty_like(h), np.empty_like(h)
    args = n, h.ctypes.data
    ms = _timed(lib.sq_white_eigh, *args, eig.ctypes.data, ref.ctypes.data, None)
    out = {"n": n, "kappa": float(eig[-1]/eig[0]), "eigh_ms": ms}
    scale = np.linalg.norm(ref)

    def score(steps, elapsed):
        err = float(np.linalg.norm(z-ref)/scale)
        return {"steps": steps, "ms": elapsed, "error": err}

    for degree in (6, 8, 10):
        ms = _timed(lib.sq_white, *args, eig[0], eig[-1], degree, 2, z.ctypes.data, None)
        out[f"Z{degree}"] = score(2, ms)
    for name in ("NS", "PE"):
        coeff, hits = _prefixes(eig, name)
        scores = {}
        for steps in sorted(set(hits.values())):
            ms = _timed(lib.sq_white_poly, *args, eig[-1], steps, coeff.ctypes.data, z.ctypes.data)
            scores[steps] = score(steps, ms)
        out[name] = {tol: scores[hits[tol]] for tol in _TOL}
    if native:
        out["tri_ms"] = _timed(lib.sq_factor_n, *args, 0, z.ctypes.data)
        out["rotation"] = _rotation(lib, h, w, eig)
    return out


def _summary(rows):
    stats = {}
    for n in _SIZES:
        group = [r for r in rows if r["n"] == n]
        kappa = [r["kappa"] for r in group]
        summary = {"count": len(group), "kappa": [min(kappa), max(kappa)],
                   "eigh_ms": median(r["eigh_ms"] for r in group)}
        if n in (32, 256):
            native = [r for r in group if "tri_ms" in r]
            summary["native_blocks"] = len(native)
            summary["tri_ms"] = median(r["tri_ms"] for r in native)
            summary["native_Z10_ms"] = median(r["Z10"]["ms"] for r in native)
            rot = [r["rotation"] for r in native]
            total = sum(t["energy"] for t in rot)
            summary["rotation"] = {key: sum(t[key] for t in rot)/total
                                   for key in ("RTN", "eigh", "Z10")}
            for key in ("eigh_roots_ms", "Z10_roots_ms"):
                summary[key] = median(t[key] for t in rot)
        for tol in _TOL:
            entries = {}
            for name in ("Z6", "Z8", "Z10", "NS", "PE"):
                values = [r[name] if name.startswith("Z") else r[name][tol] for r in group]
                entries[name] = dict(ms=median(v["ms"] for v in values),
                                     worst=max(v["error"] for v in values),
                                     misses=sum(v["error"] > tol for v in values))
            z = entries["Z10"]["ms"]
            entries["speedup"] = {"eigh": summary["eigh_ms"]/z,
                                  "NS": entries["NS"]["ms"]/z, "PE": entries["PE"]["ms"]/z}
            summary[str(tol)] = entries
        stats[n] = summary
    return stats


def _measure(work, prefixes):
    lib = Whitening(work, lapack=True).lib
    rows = []
    for layer in range(30):
        with np.load(work / f"white-{layer}.npz") as data:
            for prefix in prefixes:
                x = data[prefix+"x"].astype(np.float64)
                w = data[prefix+"w"].astype(np.float64)
                width = 576 if prefix else 1536
                if x.shape != (512, width) or w.shape != (32, width):
                    raise ValueError("invalid calibration sample shape")
                shift = np.mean(x*x)
                for n in _SIZES:
                    if n == 32 and not prefix:
                        continue
                    for j in range(0, width-n+1, n):
                        tile = x[:, j:j+n]
                        gram = tile.T@tile/len(tile)
                        for ridge in (0.05, 0.15):
                            h = gram + np.eye(n)*(ridge*shift)
                            native = n == (32 if prefix else 256)
                            row = _block(lib, h, w[:, j:j+n], native)
                            row.update(layer=layer, role=prefix or "down", start=j, ridge=ridge)
                            rows.append(row)
    return rows


def benchmark(work: Path):
    """Time every full tile of the four distinct inputs, with full-width ridge.

    Q/K/V share an input. Gate/up also share one. Only native Q4_0 and
    Q4_K tiles participate in the triangular and rotated-weight controls.
    """
    rows = _measure(work, ("q", "o", "g", ""))
    result = _summary(rows)
    (work / "white.json").write_text(json.dumps(dict(summary=result, blocks=rows), allow_nan=False))
    return result
