"""Exact-coordinate gauges, covariance transport and optional Schur feedback."""
import numpy as np
from sphere import G, dequantize, numeric, quantize, require


def scales(d, n):
    d = numeric(d)
    require(d.shape == (n,) and (d > 0).all(), "positive diagonal of matching size")
    return d


def transport(w, left, right):
    """Represent y = W x in coordinates y' = left*y, x' = right*x."""
    w = numeric(w)
    require(w.ndim == 2, "matrix")
    l, r = scales(left, len(w)), scales(right, w.shape[1])
    return (w*l[:, None])/r


def covariance(h, d):
    d = numeric(d)
    h = numeric(h)
    require(h.shape == (len(d), len(d)) and np.allclose(h.T, h), "symmetric covariance")
    scales(d, len(d))
    return h*d[:, None]*d


def schur(h, cut):
    h = numeric(h)
    require(h.ndim == 2 and h.shape[0] == h.shape[1] and 0 < cut < len(h), "Schur split")
    b = h[:cut, cut:]
    return h[:cut, :cut] - b @ np.linalg.solve(h[cut:, cut:], h[cut:, :cut])


def balance(a, b, rms=None, *, tie=1, limit=6):
    """A producer row, its activation RMS and a consumer column share one exponent.
    Use normalised peaks to avoid combining unlike units."""
    a, b = numeric(a), numeric(b)
    require(a.ndim == b.ndim == 2 and len(a) == b.shape[1] and tie > 0
            and len(a) % tie == 0 and 0 <= limit <= 30, "incompatible seam")

    def peak(t):
        p = t.reshape(-1, tie).max(axis=1)
        return p / max(float(p.max()), 1.e-30)

    l = peak(np.abs(a).max(axis=1))
    if rms is not None:
        v = numeric(rms)
        require(v.shape == (len(a),) and (v >= 0).all(), "RMS vector")
        l = np.maximum(l, peak(v))
    r = peak(np.abs(b).max(axis=0))
    q = .5*(np.log2(np.maximum(r, 1.e-30))-np.log2(np.maximum(l, 1.e-30)))
    e = np.where((l > 0) & (r > 0), np.clip(np.floor(q+.5), -limit, limit), 0)
    return np.exp2(np.repeat(e, tie))


def collapse_chain(weights, hessians, tie=1):
    """One forward sweep on linear seams. H[l] is the input covariance of W[l]."""
    w = [numeric(a).copy() for a in weights]
    require(w and len(w) == len(hessians) and all(a.ndim == 2 for a in w), "chain")
    d = [np.ones(w[0].shape[1])]
    for i in range(1, len(w)):
        h = numeric(hessians[i])
        require(h.shape == (len(w[i-1]),)*2 and (h.diagonal() >= 0).all(), "input metric")
        s = balance(w[i-1], w[i], np.sqrt(h.diagonal()), tie=tie)
        w[i-1] *= s[:, None]
        w[i] /= s
        d.append(s)
    d.append(np.ones(len(w[-1])))
    return w, [covariance(h, s) for h, s in zip(hessians, d)], d


def schur_quantize(w, h, bits=4, ridge=1.e-4):
    """Optional greedy residual diffusion. Costs one solve per group.
    Returns separate packed tiles and the sum of incurred Schur energies."""
    work, h = numeric(w).copy(), numeric(h).copy()
    require(work.ndim == 2 and work.shape[1] % G == 0 and ridge >= 0
            and h.shape == (work.shape[1],)*2 and np.allclose(h, h.T), "metric")
    h += np.eye(len(h))*ridge
    np.linalg.cholesky(h)
    parts, loss = [], 0.
    while len(h):
        if len(h) == G:
            s = h
        else:
            f = np.linalg.solve(h[G:, G:], h[G:, :G])
            s = h[:G, :G] - h[:G, G:] @ f
        p = quantize(work[:, :G], bits, blocks=s[None])
        parts.append(p)
        e = work[:, :G] - dequantize(p)
        loss += np.sum((e @ s)*e)
        if len(h) > G:
            work[:, G:] += e @ f.T
        work, h = work[:, G:], h[G:, G:]
    # Each tile restarts the seed. Decode tiles separately and concatenate.
    return parts, float(loss)


def residual_quantize(w, bits=3, extra=2):
    """Two separate fixed streams. An unhelpful correction is encoded as gain 0."""
    from sphere import Packed
    base = quantize(w, bits)
    residual = numeric(w)-dequantize(base)
    fine = quantize(residual, extra)
    u = dequantize(fine)
    drop = np.sum(((residual-u)**2-residual**2).reshape(-1, G), axis=1) > 0
    meta = fine.meta.copy()
    meta.flat[drop] = 0
    return base, Packed(extra, fine.seed, False, meta, fine.data)


def guarded(w, samples, bits=4, *, seed=20261227, mixed=False):
    """Select one diagonal wrapper on calibration loss. Returns int8 log2
    input scales and a Packed operand. Apply the scales before the dot."""
    w, x = numeric(w), numeric(samples)
    require(w.ndim == x.ndim == 2 and x.shape[1] == w.shape[1]
            and w.shape[1] % G == 0, "calibration shape")
    k = w.shape[1]
    a = x.reshape(len(x), -1, G)
    h = np.einsum('nji,njk->jik', a, a)/len(a)
    rms = np.sqrt(np.diagonal(h, axis1=1, axis2=2).ravel())
    # Producer is an identity, use its unit row peaks without allocating I.
    d = balance(np.ones((k, 1)), w, rms)
    best = np.inf
    for s in (np.ones(k), d):
        t = s.reshape(-1, G)
        p = quantize(w/s, bits, seed=seed, mixed=mixed, blocks=h*t[:, :, None]*t[:, None, :])
        e = w-dequantize(p)*s
        loss = np.sum((x @ e.T)**2)
        if loss < best:
            best = loss
            pair = (np.log2(s).astype(np.int8), p)
    return pair
