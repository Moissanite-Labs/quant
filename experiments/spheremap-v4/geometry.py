"""Deterministic offline construction and shell certificates."""
from math import acos, ceil, pi
import numpy as np
import sphere as sm


def rayleigh(bits):
    """Recreate the frozen circle counts and radii. Codec itself does no fitting."""
    shells = {2: 2, 3: 5, 4: 10}[bits]
    r = np.arange(0., 7., .0005)
    density = r*np.exp(-.5*r*r)
    count = 4**bits
    radius = np.linspace(.22, 3, shells)
    for _ in range(40):
        a = radius*np.exp(-radius**2/8)
        quota = count*a/a.sum()
        n = np.maximum(3, np.rint(quota)).astype(int)
        while n.sum() != count:
            if n.sum() > count:
                n[np.argmax(np.where(n > 3, n-quota, -np.inf))] -= 1
            else:
                n[np.argmin(n-quota)] += 1
        sinc = np.sinc(1/n)
        for _ in range(10):
            j = np.argmin(radius[:, None]**2-2*(radius*sinc)[:, None]*r, axis=0)
            radius = sinc*np.bincount(j, density*r)/np.bincount(j, density)
    return n, radius


def tool_count(radius, tolerance):
    """Fewest sides >=3 with ideal circular sagitta no larger than tolerance."""
    sm.require(np.isfinite(radius) and np.isfinite(tolerance)
               and radius > 0 and 0 < tolerance <= radius, 'radius or tolerance')
    angle = acos(1-tolerance/radius)
    sm.require(angle > 0, 'tolerance below machine precision')
    return max(3, ceil(pi/angle))


def minimax_budget(bits, r, scale):
    """Per-pair squared distortion envelope for nearest polar assignment."""
    counts, radii = sm.RINGS[bits]
    r = np.asarray(r)[..., None]
    t = np.asarray(scale)[..., None]*radii
    return ((r-t)**2+2*r*t*(1-np.cos(np.pi/np.array(counts)))).min(axis=-1)


if __name__ == '__main__':
    for b in (2, 3, 4):
        n, r = rayleigh(b)
        size, table = sm.RINGS[b]
        np.testing.assert_array_equal(n, size)
        np.testing.assert_allclose(r, table, rtol=0, atol=5.1e-9)
        print('LUT', b, 'sectors', n, 'max radius rounding', np.max(abs(r-table)))
