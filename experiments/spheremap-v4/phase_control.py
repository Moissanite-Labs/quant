"""Isolate the effect of shell phase on isotropic pairs with unit scale."""
import json
import numpy as np
from sphere import gyroid_phase, RINGS


def losses(z, b, phase):
    r = np.linalg.norm(z, axis=1)
    angle = np.arctan2(z[:, 1], z[:, 0])
    best = np.full_like(r, np.inf)
    for i, (n, t) in enumerate(zip(*RINGS[b])):
        cell = angle*(n/(2*np.pi))-phase[i]
        delta = (cell-np.rint(cell))*(2*np.pi/n)
        best = np.minimum(best, (r-t)**2+2*r*t*(1-np.cos(delta)))
    return best.mean()/2


def control(b):
    phase = [gyroid_phase(i) for i in range(len(RINGS[b][0]))]
    costs = []
    for seed in range(12):
        rng = np.random.default_rng(92000+seed)
        z = rng.normal(size=(32768, 2))
        costs.append([losses(z, b, p) for p in (phase, rng.permutation(phase), np.zeros(len(phase)))])
    out = np.array(costs)
    d = out[:, 0]-out[:, 1]
    ix = np.random.default_rng(245).integers(0, 12, size=(10000, 12))
    return dict(gyroid_permuted_aligned_mse=out.mean(axis=0).tolist(),
                paired_difference=d.mean(), ci95=np.quantile(d[ix].mean(1), [.025,.975]).tolist(),
                runs=costs)


if __name__ == '__main__':
    print(json.dumps({b: control(b) for b in RINGS}, indent=2))
