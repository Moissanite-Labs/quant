"""Exhaustive shifted-code search oracle and independent small-matrix checks."""
from functools import cache
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import RESULTS, check, original, writejson
from codec import pack
from fit import encode, factors, scale_fit
from rotation import basis
import polar


@cache
def codes():
    c = polar.dictionary().astype('f8')
    return c, np.einsum('ij,ij->i', c, c)


def ranks():
    # Invert the wire signs and shift using only each vector and its ordinal.
    c, _ = codes()
    rank = np.arange(65536)
    sign = rank >> 8
    parity = np.array([int(i).bit_count() % 2 for i in sign])
    shift = 2*parity - 1
    base = c.astype('i2') - shift[:, None]
    check(((base % 4 == 2).all() and (base.sum(axis=1) % 8 == 0).all()),
          'shifted E8 membership')
    # Verify the finite subset independently from the sign packing.
    threes = (abs(base) == 6).sum(axis=1)
    fives = (abs(base) == 10).sum(axis=1)
    valid = {(0, i) for i in (0, 1, 2, 3, 4, 8)} | {(1, 0), (1, 1), (2, 0)}
    check(np.isin(abs(base), [2, 6, 10]).all() and set(zip(fives, threes)) == valid,
          'magnitude orbits')
    check(len(np.unique(c.view('V64'))) == 65536, 'rank collision')
    negative = (sign ^ (parity << 7))[:, None] & (1 << np.arange(8))
    orbit = base*np.where(negative, -1, 1)
    check(np.array_equal(orbit, polar.table()[rank % 256]), 'wire sign order')

    target = c.reshape(-1, 512).astype('f4')
    y, ids = encode(target, np.ones((len(target), 1), 'f4'), None)
    check(np.array_equal(ids.ravel(), rank) and np.array_equal(y, target), 'rank fixed point')
    # First eight low bytes, then eight high bytes, for each packet.
    buf = polar.packets(ids)
    expected = np.hstack((rank.reshape(-1, 8) % 256, rank.reshape(-1, 8) // 256))
    check(np.array_equal(buf.reshape(-1, 16), expected), 'packet byte order')
    check(np.array_equal(polar.decode(buf), target), 'packet inverse')
    return dict(unique=len(c), fixed_points=ids.size,
                packet_sha256=hashlib.sha256(buf.tobytes()).hexdigest())


def oracle(x, steps, observed=None):
    """Minimize norm² times step minus twice the inner product over all ranks."""
    c, norms = codes()
    winners = []
    for start in range(0, len(x), 16):
        sl = slice(start, start+16)
        d = -2*x[sl].astype('f8') @ c.T
        d += steps[sl, None].astype('f8')*norms
        ids = d.argmin(axis=1)
        if observed is not None:
            i = np.arange(len(ids))
            check(np.array_equal(d[i, observed[sl]], d[i, ids]), 'non-optimal rank')
        winners.append(ids)
    return c[np.concatenate(winners)].astype('i1')


def probes(rng):
    steps = np.array([2.**-18, .003, .25, 1., 4., 13.], 'f4')
    steps = np.resize(steps, (16, 8))
    x = rng.normal(size=(16, 8, 8)).astype('f4') * steps[:, :, None] * 4
    x[0] = 0
    x[1] = steps[1, :, None]
    x[2] *= 12
    real = basis(original(17, 'down'), 17, 'down', 'r', 128)[:16, :64].copy()
    scale = np.sqrt(np.mean(real.reshape(16, 8, 8)**2, axis=2))*.26
    for w, s in [(x.reshape(16, 64), steps), (real, scale)]:
        y, ids = encode(w, s, None)
        oracle(w.reshape(-1, 8), s.ravel(), ids.ravel())
        check(np.array_equal(y, polar.decode(polar.packets(ids))), 'search to bytes')
        q, _ = encode(w, s, None, scalar=True)
        check(np.array_equal(q, polar.decode(pack(2, q, None), True)), 'scalar bytes')
        levels = np.array([-3, -1, 1, 3])
        cost = abs(w[:, :, None] - np.repeat(s, 8, axis=1)[:, :, None]*levels)
        check(np.array_equal(cost.min(axis=2), abs(w - np.repeat(s, 8, axis=1)*q.astype('f8'))),
              'scalar nearest')
    return dict(synthetic=128, real=128, steps=steps[0, :6].tolist())


def reference_feedback(h, b, conditional):
    # For the causal solve, regress each suffix on the entire prefix and
    # retain the coefficient of its last block. This uses no Cholesky code.
    k = len(h)
    f = np.zeros_like(h)
    for j in range(0, k, b):
        sl = slice(j, j+b)
        if conditional:
            f[:, sl] = np.linalg.solve(h[sl, sl], h[sl, :]).T
            f[sl, sl] = 0
        else:
            t = j+b
            f[t:, sl] = np.linalg.solve(h[:t, :t], h[:t, t:])[-b:].T
    return f


def objective(h, w, y, steps):
    e = w.astype('f8') - y*steps.astype('f8')
    return np.einsum('ij,ij->i', e @ h, e)


def sweep(w, s, f, b, h=None, before=None):
    """Dense reference, comparing whole-row energies on conditional proposals."""
    m, k = w.shape
    steps = np.repeat(s, k//s.shape[1], axis=1)
    y = np.zeros((m, k), 'i1') if before is None else before.copy()
    for j in range(k-8, -1, -8):
        sl = slice(j, j+8)
        start = 0 if h is not None else (j//b+1)*b
        e = w - y*steps
        x = w[:, sl] + e[:, start:].astype('f8') @ f[start:, sl]
        trial = y.copy()
        trial[:, sl] = oracle(x, steps[:, j])
        if h is None:
            y = trial
        else:
            use = objective(h, w, trial, steps) < objective(h, w, y, steps)
            y[use] = trial[use]
    return y


def fit_reference(w, h, y, s):
    m, n = s.shape
    # Explicit dense design matrix with disjoint scale directions.
    mask = np.repeat(np.eye(n), w.shape[1]//n, axis=1)
    out = s.copy()
    for i in range(m):
        a = mask*y[i]
        g = a @ h @ a.T
        eps = 1e-5*np.trace(g)/n
        t = np.linalg.solve(g + eps*np.eye(n), a @ h @ w[i] + eps*s[i])
        t = np.clip(t, .25*s[i], 2*s[i])
        def loss(u):
            err = w[i] - u @ a
            return err @ h @ err + eps*np.sum((u - s[i])**2)
        if loss(t) < loss(s[i]):
            out[i] = t
    return out


def updates(rng):
    m, k = 16, 128
    a = rng.normal(size=(192, k))
    h = a.T @ a/len(a) + .1*np.eye(k)
    w = rng.normal(size=(m, k)).astype('f4')
    s = rng.uniform(.19, .32, size=(m, 4)).astype('f4')
    h32 = h.astype('f4')
    results = []
    for b in (64, 8):
        for conditional in (False, True):
            f = factors(h, b, conditional)
            full = f.transpose(1, 0, 2).reshape(k, k)
            ref = reference_feedback(h, b, conditional)
            err = float(abs(full - ref).max())
            check(err < 5e-8, 'feedback matrix')
            results.append(dict(block=b, conditional=conditional, max_abs=err))
            if not conditional:
                y, ids = encode(w, s, f, block=b)
                check(np.array_equal(y, sweep(w, s, ref, b)), 'causal sweep')
                check(np.array_equal(y, polar.decode(polar.packets(ids))), 'causal packet')
    # Revisit the 8-column causal run using the conditional metric.
    y, ids = encode(w, s, factors(h, 8))
    ref = reference_feedback(h, 8, True)
    f = factors(h, 8, conditional=True)
    opt = scale_fit(w, y, h32, w @ h32, s)
    exact = fit_reference(w, h, y, s)
    scale_error = float(abs(opt - exact).max())
    check(scale_error < 1e-6 and np.count_nonzero(opt != s) > 0, 'group scales')
    ref_y = sweep(w, opt, ref, 8, h, y)
    n = int((ref_y != y).reshape(-1, 8).any(axis=1).sum())
    check(n > 0, 'inactive conditional updates')
    z, ids = encode(w, opt, f, revisit=(y, ids, h32))
    check(np.array_equal(ref_y, z), 'conditional revisit')
    check(np.array_equal(z, polar.decode(polar.packets(ids))), 'conditional packet')
    return dict(factors=results, scale_max_abs=scale_error, conditional_changes=n,
                causal_octets=2*m*k//8, conditional_octets=m*k//8)


if __name__ == '__main__':
    rng = np.random.default_rng(99081)
    data = dict(ranks=ranks(), nearest=probes(rng), checks=updates(rng))
    writejson(RESULTS/'numeric.json', data)
    print(data)
