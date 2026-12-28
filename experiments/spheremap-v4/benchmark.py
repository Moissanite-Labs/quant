"""Independent seed clusters, paired held-out activation loss, and ablations."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import sphere as sm
from collapse import balance, schur_quantize

ROOT = Path(__file__).resolve().parent
ANCHOR = json.loads((ROOT/'calibration.json').read_text())
NF4 = np.array([-1., -.6961928009986877, -.5250730514526367, -.39491748809814453,
                -.28444138169288635, -.18477343022823334, -.09105003625154495, 0.,
                .07958029955625534, .16093020141124725, .24611230194568634,
                .33791524171829224, .44070982933044434, .5626170039176941,
                .7229568362236023, 1.])
FP4 = np.array([-6., -4., -3., -2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2., 3., 4., 6.])
ROLES = ('Q', 'K', 'V', 'O', 'routed', 'shared')
TARGETS = (3., ANCHOR['dory_pearson']['all'], ANCHOR['dory_pearson']['input'], 30., 100., 300.)


def pearson(w):
    u = w-w.mean()
    return float(np.mean((u*u)**2)/np.mean(u*u)**2)


def spectrum(w):
    s = np.linalg.svd(w, compute_uv=False)**2
    p = s/s.sum()
    return float(p[0]), int(np.searchsorted(np.cumsum(p), .9)+1)


def traced(rng, role, rep):
    # Fit a 128 x 128 spectrum to a real head's top energy and 90% rank.
    k = f'layers.{rep%2}.heads.{(rep//2)%2}.{role.lower()}'
    top, _, rank = ANCHOR['daughter_top1_pearson_rank90'][k]
    u, v = [np.linalg.qr(rng.normal(size=(128, 128)))[0] for _ in range(2)]
    p = np.r_[top, np.full(rank-1, (.901-top)/(rank-1)), np.full(128-rank, .099/(128-rank))]
    return (u*np.sqrt(p)) @ v.T


def stress(rng, role, target):
    n = 64 if role in ('K', 'V') else 128
    w = rng.standard_normal((n, 128))
    if target == 3:
        return w
    # Correlated columns plus sparse extreme entries. A one-dimensional line
    # search fixes the finite-sample fourth moment without using codec scores.
    z = np.zeros_like(w)
    col = rng.choice(128, 4, replace=False)
    z[:, col] = .4*rng.normal(size=(n, 4))
    spike = rng.choice(w.size, max(2, w.size//900), replace=False)
    z.flat[spike] = rng.choice([-8., 8.], len(spike))
    lo, hi = 0., 1.
    while pearson(w+hi*z) < target:
        hi *= 2
        if hi > 256:
            raise RuntimeError('unreachable kurtosis')
    for _ in range(32):
        mid = (lo+hi)/2
        if pearson(w+mid*z) < target:
            lo = mid
        else:
            hi = mid
    return w+hi*z


def samples(seed, role):
    # Fixed covariance per seed and role, independent calibration and test draws.
    latent, train, test = map(np.random.default_rng, seed.spawn(3))
    a = latent.normal(size=(5, 128))*.19
    sigma = np.exp(latent.normal(size=128)*.43)
    router = latent.normal(size=(128, 4))

    def draw(rng, count):
        z = []
        while sum(len(x) for x in z) < count:
            n = count*(5 if role == 'routed' else 1)
            x = (rng.normal(size=(n, 128))+rng.normal(size=(n, 5))@a)*sigma
            if role == 'routed':
                x = x[(x@router).argmax(axis=1) == 0]
            z.append(x)
        return np.vstack(z)[:count]
    return draw(train, 256), draw(test, 512)


def baseline(w, name, seed):
    a = w.reshape(-1, 64)
    d = np.tile(sm.signs(w.shape[1], seed), (len(w), 1))
    rot = name in ('H-INT4', 'v3', 'v3-3')
    z = (a*d) @ sm.H if rot else a
    if name in ('v3', 'v3-3'):
        lut = sm.levels(4 if name == 'v3' else 3)
        s = np.sqrt(np.mean(z*z, axis=1))
        iters = 3
    else:
        lut = {'NF4': NF4, 'FP4': FP4, 'RTN': np.arange(-7., 8.),
               'H-INT4': np.arange(-7., 8.)}[name]
        s = np.max(abs(z), axis=1)/lut[-1]
        iters = 0
    for i in range(iters+1):
        s = s.astype(np.float16).astype(float)[:, None]
        idx = np.searchsorted((lut[:-1]+lut[1:])*.5, z/np.maximum(s, 1.e-8))
        code = lut[idx]
        if i != iters:
            s = (z*code).sum(axis=1)/(code*code).sum(axis=1)
    out = code*s
    return ((out@sm.H)*d if rot else out).reshape(w.shape)


def arms(w, cal, seed, rng):
    for name in ('RTN', 'NF4', 'FP4', 'H-INT4', 'v3', 'v3-3'):
        yield name, baseline(w, name, seed), 3.25 if name == 'v3-3' else 4.25, ''
    # Same two frames and four candidate slots, all Gaussian scalar, two starts.
    null = sm.quantize(w, seed=seed, modes=(0, 1), starts=(1., .88))
    yield 'scalar-null', sm.dequantize(null), null.bpw, ''
    for b, mix, name in [(2, False, 'L2'), (3, False, 'L3'), (4, False, 'L4'),
                         (3, True, 'M3'), (4, True, 'M4')]:
        p = sm.quantize(w, b, seed=seed, mixed=mix)
        share = ((p.meta >> 15).mean()*2 if mix else (p.meta >> 15).mean())
        yield name, sm.dequantize(p), p.bpw, float(share)
    for tag, modes in [('no-H', (0, 2)), ('only-H', (1, 3))]:
        p = sm.quantize(w, seed=seed, modes=modes)
        yield tag, sm.dequantize(p), p.bpw, ''
    h = cal.T @ cal/len(cal)
    hh = np.stack((h[:64, :64], h[64:, 64:]))
    plain = None
    for label, block in [('H-fit', hh), ('H-null', hh)]:
        if label == 'H-null':
            # Shuffle both axes together, retaining eigenvalues and search cost.
            ix = rng.permutation(64)
            block = hh[:, ix][:, :, ix]
        p = sm.quantize(w, blocks=block, seed=seed)
        if label == 'H-fit':
            plain = sm.dequantize(p)
        yield label, sm.dequantize(p), p.bpw, ''
    # Diagonal gauge at a local wrapper with one int8 exponent per input.
    s = balance(np.eye(128), w, np.sqrt(h.diagonal()))
    for label, scale in [('vertical', s), ('scale-null', rng.permutation(s))]:
        u = np.stack([scale[j:j+64] for j in (0, 64)])
        p = sm.quantize(w/scale, seed=seed, blocks=hh*u[:, :, None]*u[:, None, :])
        estimate = sm.dequantize(p)*scale
        yield label, estimate, p.bpw + 8/len(w), ''
        if label == 'vertical':
            use = np.sum((cal @ (w-estimate).T)**2) < np.sum((cal @ (w-plain).T)**2)
            yield 'guarded', estimate if use else plain, p.bpw + 8/len(w), float(use)
    parts, _ = schur_quantize(w, h)
    yield 'Schur', np.hstack([sm.dequantize(p) for p in parts]), 4.25, ''


def run(reps):
    for rep in range(reps):
        for ri, role in enumerate(ROLES):
            seed = np.random.SeedSequence([414141, rep, ri])
            cal, test = samples(seed, role)
            for ti, target in enumerate(TARGETS + (('trace',) if ri < 4 else ())):
                rng = np.random.default_rng(seed.spawn(1)[0])
                w = traced(rng, role, rep) if target == 'trace' else stress(rng, role, target)
                w *= .02/np.sqrt(np.mean(w*w))
                top, rank = spectrum(w)
                info = dict(rep=rep, role=role, target=target, pearson=pearson(w),
                            top1=top, rank90=rank)
                y2 = np.sum((test @ w.T)**2)
                for name, wh, bpw, fraction in arms(w, cal, sm.DEFAULT_SEED+23*rep+ri, rng):
                    e = w-wh
                    yield dict(**info, method=name, bpw=bpw, fraction=fraction,
                               nmse=float(np.sum(e*e)/np.sum(w*w)),
                               held=float(np.sum((test @ e.T)**2)/y2))


def summarize(rows, reps):
    results = {}
    splits = {'all': rows}
    splits.update({r: [a for a in rows if a['role'] == r] for r in ROLES})
    splits.update({str(t): [a for a in rows if a['target'] == t] for t in (*TARGETS, 'trace')})
    ix = np.random.default_rng(451).integers(0, reps, (10000, reps))
    for label, group in splits.items():
        methods = {}
        for m in sorted({a['method'] for a in group}):
            r = [a for a in group if a['method'] == m]
            methods[m] = {k: float(np.mean([a[k] for a in r])) for k in ('nmse','held','bpw')}
            if r[0]['fraction'] != '':
                methods[m]['fraction'] = float(np.mean([a['fraction'] for a in r]))
        diffs = {}
        for m, ref in [('L4', s) for s in ('RTN','NF4','FP4','H-INT4','v3','scalar-null','no-H','only-H')] + [
                ('M4','v3'), ('M4','L4'), ('M3','L3'), ('L3','v3-3'), ('L3','v3'), ('M3','v3-3'), ('H-fit','H-null'),
                ('vertical','scale-null'), ('vertical','L4'), ('guarded','H-fit'), ('Schur','L4')]:
            def values(method, key):
                return np.array([a[key] for a in group if a['method'] == method]).reshape(reps, -1)
            d = values(m, 'held') - values(ref, 'held')
            interval = np.quantile(d.mean(axis=1)[ix].mean(axis=1), [.025, .975])
            diffs[m+' vs '+ref] = dict(delta=float(d.mean()), ci95=interval.tolist(),
                                        wins=int((d < 0).sum()), n=d.size)
        results[label] = dict(means=methods, paired_held=diffs)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reps', type=int, default=12)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sm.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and args.reps >= 2, 'CPU only, >=2 seeds')
    args.out.mkdir(exist_ok=True, parents=True)
    rows = list(run(args.reps))
    with (args.out/'paired.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, args.reps)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary['all'], indent=2))
