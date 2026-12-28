"""Nonlinear CPU controls. Synthetic blocks with no learned model or test fitting."""
import argparse
import json
from pathlib import Path
import numpy as np

from benchmark import baseline, stress
from sphere import DEFAULT_SEED, dequantize, quantize, require


def rope(x):
    n, _, w = x.shape
    theta = np.arange(n)[:, None, None]*10000.**(-np.arange(0, w, 2)/w)
    c, s = np.cos(theta), np.sin(theta)
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((c*a-s*b, s*a+c*b), axis=-1)


def attention(x, w):
    q, k, v = [(x @ a.T).reshape(len(x), -1, 32) for a in w[:3]]
    r = rope(q)
    t = rope(k).repeat(2, axis=1)
    scores = np.einsum('thd,shd->hts', r, t)/np.sqrt(32)
    mask = np.triu_indices(len(x), 1)
    scores[:, mask[0], mask[1]] = -np.inf
    p = np.exp(scores-scores.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    z = np.einsum('hts,shd->thd', p, v.repeat(2, axis=1))
    return z.reshape(len(x), -1) @ w[3].T


def gauges(w, rng):
    # Shared KV seam. Q/K scales commute with the half-split rotation.
    d = np.exp2(rng.integers(-2, 3, (2, 16))).repeat(2, axis=0)
    q = np.tile(d, (1, 2)).ravel()
    k = np.tile(d[::2], (1, 2)).ravel()
    v = np.exp2(rng.integers(-2, 3, (2, 32)))
    return [w[0]*q[:, None], w[1]/k[:, None], w[2]*v.ravel()[:, None],
            w[3]/v.repeat(2, axis=0).ravel()]


def experts(x, w, route):
    """Four disjoint routed experts plus one shared SwiGLU branch."""
    result = np.zeros_like(x)
    for i in range(5):
        idx = np.flatnonzero(route == i) if i < 4 else np.arange(len(x))
        gate, up, down = w[3*i:3*i+3]
        g = x[idx] @ gate.T
        result[idx] += ((g/(1+np.exp(-g)))*(x[idx] @ up.T)) @ down.T
    return result


def encode_all(ws, tag, rep):
    out = []
    for i, w in enumerate(ws):
        seed = DEFAULT_SEED+23*rep+i
        if tag in ('v3', 'NF4', 'RTN', 'H-INT4', 'FP4'):
            a = baseline(w, tag, seed)
        else:
            a = dequantize(quantize(w, int(tag[1]), mixed=tag[0] == 'M', seed=seed))
        out.append(a)
    return out


def cases(reps):
    for rep in range(reps):
        rng = np.random.default_rng(735041+rep)
        x = rng.normal(size=(128, 128))
        router = rng.normal(size=(4, 128))
        route = (x @ router.T).argmax(axis=1)
        target = (3., 5.514122598615043, 30., 300.)[rep%4]

        def mat(role):
            a = stress(rng, role, target)
            return a/np.sqrt(np.sum(a*a)/len(a))

        att = [mat(c) for c in 'QKVO']
        moe = [mat('routed' if i < 12 else 'shared') for i in range(15)]
        ref = attention(x, att)
        ref_m = experts(x, moe, route)
        gauge_err = np.max(abs(attention(x, gauges(att, rng))-ref))
        require(gauge_err < 1.e-11, 'GQA seam')
        arms = {}
        for label in ('v3', 'RTN', 'NF4', 'FP4', 'H-INT4', 'L4', 'M4', 'L3', 'M3'):
            a = attention(x, encode_all(att, label, rep))
            b = experts(x, encode_all(moe, label, rep), route)
            arms[label] = dict(gqa=float(np.sum((a-ref)**2)/np.sum(ref**2)),
                               moe=float(np.sum((b-ref_m)**2)/np.sum(ref_m**2)))
        yield dict(rep=rep, gauge_max=float(gauge_err), target=target,
                   load=np.bincount(route, minlength=4).tolist(), errors=arms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = list(cases(12))
    means = {m: {k: float(np.mean([r['errors'][m][k] for r in runs]))
                 for k in ('gqa','moe')} for m in runs[0]['errors']}
    args.out.write_text(json.dumps(dict(means=means, runs=runs), indent=2, allow_nan=False)+'\n')
    print(json.dumps(means, indent=2))
