"""Exact nested-codebook distortion at the stored scales, on validation only."""
from itertools import combinations_with_replacement, product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import CACHE, RESULTS, SHAPES, check, original, rss, writejson, book
from codec import read
from rotation import basis, gram, SOURCES

STREAM = 'e15zero_r128G'
STAGES = ['unbounded', 'radius', 'orbits', 'stored']


def norm2(x):
    return np.einsum('ij,ij->i', x, x)


def patterns():
    """First the packed book's orbits, then all remaining ones in the ball."""
    ball = {v for p in (0, 1)
            for v in combinations_with_replacement(range(p, 9, 2), 8)
            if (p or sum(v) % 4 == 0) and sum(a*a for a in v) <= 64}
    finite = set(map(tuple, np.sort(np.abs(book()), axis=1)))
    check(finite < ball and len(finite) == 17 and len(ball) == 41, 'orbit coverage')
    p = np.array(sorted(finite) + sorted(ball - finite), dtype='f8')
    return p, len(finite)


def unbounded(x):
    """Nearest doubled E8 vector via even and odd cosets."""
    def coset(parity):
        z = 2*np.rint((x - parity)/2) + parity
        # A violated sum needs one step of size two. Pick its cheapest lane.
        r = x - z
        i = np.nonzero(z.sum(axis=1) % 4)[0]
        j = np.argmax(abs(r[i]), axis=1)
        z[i, j] += np.where(r[i, j] < 0, -2, 2)
        return z

    a, b = coset(0), coset(1)
    return np.where((norm2(x - a) <= norm2(x - b))[:, None], a, b)


def nearest(x, p, size):
    """Maximize 2*x.z - ||z||² over the ball and over its packed subset."""
    idx = abs(x).argsort(axis=1, kind='stable')
    s = np.where(x < 0, -1, 1)
    a = np.take_along_axis(abs(x), idx, axis=1)
    flip = np.logical_xor((s < 0).sum(axis=1)[:, None] % 2,
                          (p.sum(axis=1) % 4 != 0)[None, :])
    # A parity adjustment in an odd orbit costs four times the product
    # of the smallest magnitudes. Even coordinates need no adjustment.
    flip &= (p[None, :, 0] % 2 != 0)
    score = (2*a) @ p.T - norm2(p)
    score -= (4*a[:, :1])*flip*p[:, 0]

    def select(end):
        rank = score[:, :end].argmax(axis=1)
        z = p[rank]
        z[flip[np.arange(len(rank)), rank], 0] *= -1
        out = np.empty_like(x)
        np.put_along_axis(out, idx, z, axis=1)
        return out*s

    return unbounded(x), select(len(p)), select(size)


def selftest(p, size):
    """Cross-check the fast search against independent exhaustive enumeration."""
    parts = []
    for parity in (0, 1):
        half = np.array(list(product(range(-8+parity, 9, 2), repeat=4)), 'i2')
        lengths = norm2(half)
        sums = half.sum(axis=1)
        for length, rem in product(range(65), (0, 2)):
            u = half[(lengths == length) & (sums % 4 == rem)]
            v = half[(lengths <= 64 - length) & (sums % 4 == rem)]
            if len(u) and len(v):
                parts.append(np.column_stack((np.repeat(u, len(v), axis=0),
                                              np.tile(v, (len(u), 1)))))
    full = np.vstack(parts)
    check(len(full) == 340321, 'complete radius')
    # The closed inner ball and three complete high-peak groups.
    mag, peak = norm2(full), np.max(np.abs(full), axis=1)
    finite = full[(mag <= 32) | ((mag == 40) & (peak == 6)) |
                  ((mag == 48) & (peak == 6)) | ((mag == 64) & (peak == 8))]
    check(set(map(tuple, finite)) == set(map(tuple, book())), 'packed set')
    x = np.random.default_rng(821).normal(size=(32, 8))*np.linspace(0, 5, 32)[:, None]
    i, b, z = nearest(x, p, size)
    corners = np.array(list(product((0, 2), repeat=8)))
    for u, qi, qb, qz in zip(x, i, b, z):
        candidates = np.vstack([2*np.floor((u - t)/2) + t + corners for t in (0, 1)])
        valid = candidates[candidates.sum(axis=1) % 4 == 0]
        for code, points in ((qi, valid), (qb, full), (qz, finite)):
            check(abs(norm2(points - u).min() - np.dot(code - u, code - u)) < 1e-10,
                  'exhaustive nearest mismatch')


def components(w, y, scales, p, size):
    """Error and three differences. A scale spans whole octets."""
    parts = np.empty((4, w.size//8, 8), dtype='f8')
    step = np.repeat(scales.ravel().astype('f8')/32, w.shape[1]//16)[:, None]
    blocks = w.reshape(-1, 8)
    bands = np.zeros((3, 6), dtype='f8')
    for lo in range(0, len(blocks), 8192):
        sl = slice(lo, lo + 8192)
        s, u = step[sl], blocks[sl]
        x = u/s
        qi, qb, qz = nearest(x, p, size)
        q = y.reshape(-1, 8)[sl]
        err = np.array([u - s*code for code in (qi, qb, qz, q)])
        d = np.array([norm2(v) for v in err])
        check(np.min(np.diff(d, axis=0)) >= -1e-12, 'nested error monotonicity')
        parts[0, sl] = err[0]
        parts[1:, sl] = np.diff(err, axis=0)
        band = np.searchsorted([32, 64], norm2(x))
        for j in range(3):
            mask = band == j
            bands[j, :2] += [mask.sum(), norm2(u[mask]).sum()]
            bands[j, 2:] += d[:, mask].sum(axis=1)
    return parts.reshape(4, *w.shape), bands


def check_close(a, b):
    check(np.allclose(a, b, atol=1e-9, rtol=1e-10), 'energy closure')


def measure(layer, name, h, p, size):
    w = basis(original(layer, name).astype('f8'), layer, name, 'r', 128)
    y, s, overrides = read(STREAM, layer, name)
    check(len(overrides) == 0 and s.shape == (len(y), 2), 'payload')
    e, bands = components(w, y, s, p, size)
    cross = np.zeros((4, 4))
    diag = np.zeros(4)
    for i in range(4):
        eh = e[i] @ h
        cross[i] = np.einsum('ij,kij->k', eh, e)
        diag[i] = np.einsum('ij,j,ij->', e[:i+1].sum(axis=0), h.diagonal(),
                            e[:i+1].sum(axis=0))
    check_close(cross, cross.T)
    raw = w - y*np.repeat(s.astype('f8')/32, y.shape[1]//2, axis=1)
    check_close(norm2(raw).sum(), bands[:, -1].sum())
    check_close(np.einsum('ij,ij->', raw @ h, raw), cross.sum())
    return bands, cross, diag


def summary(bands, cross, diag):
    d = bands[:, 2:].sum(axis=0)
    a = np.array([cross[:i+1, :i+1].sum() for i in range(4)])
    return dict(blocks=int(bands[:, 0].sum()), weight_energy=bands[:, 1].sum(),
                weight_sse=d.tolist(), weight_increments=np.diff(d, prepend=0).tolist(),
                validation_sse=a.tolist(), validation_diagonal=diag.tolist(),
                validation_cross=cross.tolist(), by_norm2=bands.tolist())


def main():
    p, size = patterns()
    selftest(p, size)
    rows = []
    for layer in range(30):
        last = None
        for name in SHAPES:
            if SOURCES[name] != last:
                last = SOURCES[name]
                g = np.load(CACHE/'grams'/f'val.{layer}.{last}.npy')[:-1]
                h = gram(g.astype('f8'), layer, name, 'r', 128)
            rows.append((layer, name, *measure(layer, name, h, p, size)))
        print('geometry', layer, rss(), flush=True)

    def reduce(group):
        return summary(*(np.sum(v, axis=0) for v in zip(*[r[2:] for r in group])))

    total = reduce(rows)
    check(len(rows) == 210 and total['blocks'] == 13271040, 'coverage')
    result = dict(stream=STREAM, stages=STAGES, total=total,
                  band_edges=[32, 64], band_columns=['blocks', 'weight_energy'] + STAGES,
                  projections={n: reduce([r for r in rows if r[1] == n]) for n in SHAPES},
                  layers=[reduce([r for r in rows if r[0] == i]) for i in range(30)],
                  rss_kib=rss())
    writejson(RESULTS/'geometry.json', result)
    print(total)


if __name__ == '__main__':
    main()
