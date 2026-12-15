"""Synthetic tropical margin study.
64 inputs, 64 logits, 256 tokens/seed. Seed 600 pilot, 601..624 held out.
Student t5 correlated channels with one spike per 16, population Gram normalized
to mean diagonal one, condition numbers 1e3..1e6. Gaussian identity falsifier.
All arms share inputs and weights. Two joint permutations preserve logits,
one independent Hessian scramble breaks calibration. Compare RTN, centered
Walsh and centered Haar, inverse-Cholesky feedback at a=0 and .15, and hybrid.
For each format compare mean epsilon and paired tube exits vs entries.
Call a gain robust only if epsilon falls on >=20/24 seeds in each permutation
and net exits are positive in each. Report negative results. Gaussian peak
change under 5% and heavy peak reduction over 10% support specificity.
Hard gates: strict cone violations zero, nonempty safe and flipped subsets,
positive bounded thermal collars, matched reference and conditioning checks.
"""

import hashlib
import json
import os
from pathlib import Path
from collections import defaultdict
from itertools import product

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
D = V = 64
N = 256
I = np.eye(D)
WALSH = np.ones((1, 1))
for _ in range(4):
    WALSH = np.kron(WALSH, [[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
WALSH = np.rint(WALSH * 4) / 4
LEVELS = dict(
    INT4=np.arange(-7.0, 8.0),
    FP4=np.array([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6]),
    INT2=np.array([-3.0, -1, 1, 3]),
)
FP8 = np.array([i / 512 if i < 8 else (1 + i % 8 / 8) * 2 ** (i // 8 - 7) for i in range(127)])


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ancillary():
    """Synthetic width control with fixed energy and crest targets."""
    d = 3840
    f = 948.1577083333335 / d
    p = 24.91369479166667**2 / (d * f)
    rng = np.random.default_rng(3840)
    x = rng.normal(size=(512, d))
    x[:, 0] = 0
    energy = (rng.random(len(x)) < p) * (f / p)
    x *= np.sqrt((1 - energy) / (x * x).sum(1))[:, None]
    x[:, 0] = np.sqrt(energy) * rng.choice([-1, 1], len(x))
    stats = peaks(x)
    stats.update(
        crest=np.sqrt(d) * abs(x).max(1).mean(),
        duty=p,
        top_energy_fraction=(x * x).mean(0).max(),
        target_fraction=f,
    )
    return stats


def haar(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(r.diagonal())


def draw(seed, gaussian):
    rng = np.random.default_rng(seed)
    if gaussian:
        return rng.normal(size=(N, D)), rng.normal(size=(V, D)) / 8, I
    # Four high-variance directions. A small dense rotation retains channel spikes.
    k = 10 ** (3 + (seed - 601) % 4)
    ev = np.geomspace(1, 0.04, D)
    ev[::16] = 25
    ev[-1] = 25 / k
    ev /= ev.mean()
    u = np.linalg.qr(I + 0.28 * haar(rng, D))[0]
    h = (u * ev) @ u.T
    require(abs(np.linalg.cond(h) / k - 1) < 1e-8 and np.isclose(h.trace(), D), "Gram")
    x = (rng.standard_t(5, (N, D)) * np.sqrt(0.6 * ev)) @ u.T
    w = rng.normal(size=(V, D))
    w[:, 7::16] *= 5
    return x, w / np.sqrt(np.trace(w @ h @ w.T) / V), h


def quant(w, fmt, h=None, rot=None):
    blocks = w.reshape(V, -1, 16)
    mu = 0
    if rot is not None:
        mu = blocks.mean(2, keepdims=True)
        blocks = (blocks - mu) @ rot
        if h is not None:
            r = np.kron(np.eye(D // 16), rot)
            h = r.T @ h @ r
        # Round DC to BF16 via its normal mantissa.
        m, e = np.frexp(mu)
        mu = np.ldexp(np.rint(m * 256) / 256, e)
    levels = LEVELS[fmt]
    mids = (levels[:-1] + levels[1:]) / 2
    scale = abs(blocks).max(2, keepdims=True) / levels[-1]
    if fmt == "FP4":
        g = scale.max() / 448
        scale = FP8[np.searchsorted((FP8[1:] + FP8[:-1]) / 2, scale / g)] * g
    scale = np.maximum(scale, 1e-12)
    if h is None:
        out = levels[np.searchsorted(mids, blocks / scale)] * scale
    else:
        inv = np.linalg.inv(h)
        u = np.linalg.cholesky((inv + inv.T) / 2).T
        work = blocks.reshape(V, D).copy()
        s = scale[:, :, 0]
        for j in range(D):
            sc = s[:, j // 16]
            q = levels[np.searchsorted(mids, work[:, j] / sc)] * sc
            work[:, j + 1 :] -= ((work[:, j] - q) / u[j, j])[:, None] * u[j, j + 1 :]
            work[:, j] = q
        out = work.reshape(blocks.shape)
    if rot is not None:
        out = out @ rot.T + mu
    return out.reshape(V, D)


def peaks(x):
    b = x.reshape(-1, 16)
    c = b - b.mean(1, keepdims=True)

    def peak(y):
        return np.mean(abs(y).max(1) / np.linalg.norm(y, axis=1))

    return dict(
        raw=peak(b),
        centered=peak(c),
        fwht=peak(c @ WALSH),
        uncentered=peak(b @ WALSH),
        kurtosis=np.mean(x**4) / np.mean(x * x) ** 2,
    )


def reference(z):
    top = z.argmax(1)
    tail = z - z.max(1, keepdims=True)
    tail[np.arange(N), top] = -np.inf
    gap = -tail.max(1)
    require(np.all(gap > 0), "reference tie")
    collars = {}
    for t in (0.1, 0.5, 1.0, 2.0):
        v = t * np.log1p(np.exp(tail / t).sum(1))
        require(np.all((v > 0) & (v <= t * np.log(V))), "LSE")
        collars[str(t)] = [v.min(), v.mean(), v.max(), t * np.log(V)]
    lp = z - np.logaddexp.reduce(z, axis=1, keepdims=True)
    return top, gap, lp, collars


def measure(z, y, ref, base):
    top, gap, lp, _ = ref
    delta = y - z
    eps = abs(delta).max(1)
    safe = gap > 2 * eps
    # Bound subtraction rounding away from the decision threshold.
    require(
        np.all(abs(gap - 2 * eps) > 16 * np.finfo(float).eps * (gap + 2 * eps)),
        "ambiguous boundary",
    )
    flip = y.argmax(1) != top
    require(not np.any(safe & flip), "strict cone violation")
    lq = y - np.logaddexp.reduce(y, axis=1, keepdims=True)
    kl = (np.exp(lp) * (lp - lq)).sum(1)
    require(np.all(kl >= -1e-12), "KL")
    row = dict(
        epsilon=eps.mean(),
        sigma=np.sqrt((delta**2).mean(1)).mean(),
        KL=kl.mean(),
        top1_CE_drift=(lp - lq)[np.arange(N), top].mean(),
        safe=int(safe.sum()),
        flips=int(flip.sum()),
        violations=int((safe & flip).sum()),
    )
    for j, mask in enumerate(
        (gap <= 0.5 * eps, (gap > 0.5 * eps) & (gap <= eps), (gap > eps) & ~safe)
    ):
        row[f"bin{j}"] = int(mask.sum())
        row[f"flip{j}"] = int((mask & flip).sum())
    for key, (other, err) in base.items():
        row[key + "_exit"] = int((~other & safe).sum())
        row[key + "_entry"] = int((other & ~safe).sum())
        row[key + "_tube"] = int((~other).sum())
        row[key + "_win"] = int(eps.mean() < err)
        row[key + "_delta"] = eps.mean() - err
    return row, (safe, eps.mean())


def aggregate(rows):
    out = {}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        out[key] = sum(vals) if isinstance(vals[0], int) else float(np.mean(vals))
    n = len(rows) * N
    out.update(tokens=n, flip_rate=out["flips"] / n, outside=out["safe"] / n)
    require(
        sum(out[f"bin{i}"] for i in range(3)) + out["safe"] == n
        and sum(out[f"flip{i}"] for i in range(3)) == out["flips"],
        "partition",
    )
    for key in list(out):
        if key.endswith("_tube"):
            prefix = key[:-5]
            out[prefix + "_ejection"] = out[prefix + "_exit"] / out[key] if out[key] else None
            out[prefix + "_robust_component"] = (
                (out[prefix + "_win"] >= 20 and out[prefix + "_exit"] > out[prefix + "_entry"])
                if len(rows) == 24
                else None
            )
    return out


def run(seeds, gaussian, pilot=False):
    data = defaultdict(list)
    profile, thermal, conditions, weights = [], [], [], []
    for seed in seeds:
        x, w, h = draw(seed, gaussian)
        z = x @ w.T
        ref = reference(z)
        thermal.append(ref[-1])
        profile.append(peaks(x))
        weights.append(peaks(w))
        conditions.append([np.linalg.cond(h), np.linalg.cond(h + 0.15 * I)])
        rng = np.random.default_rng(seed + 90000)
        rot = haar(rng, 16)
        cases = {"native": np.arange(D)}
        if not (pilot or gaussian):
            cases.update(P1=rng.permutation(D), P2=rng.permutation(D), scrambled=np.arange(D))
        for label, p in cases.items():
            xp, wp = x[:, p], w[:, p]
            require(np.allclose(xp @ wp.T, z, atol=1e-12, rtol=0), "changed reference")
            hp = rng.permutation(D) if label == "scrambled" else p
            gram = h[np.ix_(hp, hp)]
            ridge = gram + 0.15 * I
            arms = dict(
                RTN=(None, None),
                Haar=(None, rot),
                FWHT=(None, WALSH),
                EF0=(gram, None),
                HaarPC=(ridge, rot),
                FW0=(gram, WALSH),
                PC=(ridge, None),
                FWPC=(ridge, WALSH),
            )
            for fmt in LEVELS:
                base = {}
                for arm, args in arms.items():
                    y = xp @ quant(wp, fmt, *args).T
                    row, state = measure(z, y, ref, base)
                    data[f"{label}/{fmt}/{arm}"].append(row)
                    if arm in ("RTN", "FWHT", "Haar", "EF0", "FW0", "HaarPC"):
                        base[arm] = state
    means = {k: float(np.mean([v[k] for v in profile])) for k in profile[0]}
    weight_means = {k: float(np.mean([v[k] for v in weights])) for k in weights[0]}
    means["peak_RMS_raw"] = 4 * means["raw"]
    means["peak_RMS_FWHT"] = 4 * means["fwht"]
    means["peak_drop"] = 1 - means["fwht"] / means["raw"]
    collars = {}
    for t in thermal[0]:
        a, b, c, d = np.array([r[t] for r in thermal]).T
        collars[t] = [min(a), np.mean(b), max(c), d[0]]
    summary = {key: aggregate(rows) for key, rows in data.items()}
    robust = {}
    if not (pilot or gaussian):
        for fmt in LEVELS:
            for arm, other in (
                ("FWHT", "RTN"),
                ("PC", "RTN"),
                ("PC", "EF0"),
                ("PC", "Haar"),
                ("PC", "HaarPC"),
                ("FWHT", "Haar"),
                ("FWPC", "FW0"),
                ("FWPC", "RTN"),
                ("FWPC", "HaarPC"),
            ):
                robust[f"{fmt}/{arm}_vs_{other}"] = all(
                    summary[f"{p}/{fmt}/{arm}"][other + "_robust_component"] for p in ("P1", "P2")
                )
    return dict(
        seeds=list(seeds),
        peaks=means,
        weight_peaks=weight_means,
        kappa_raw_shifted=conditions,
        collar_min_mean_max_bound=collars,
        arms=summary,
        permutation_robust=robust,
    )


def main():
    source = Path(__file__).read_bytes()
    plan = digest(source.split(b"import hashlib")[0])
    require(plan == "e3cd0ee80178ef0a00779093a4e6322054cb82b6a96a92d4515e9286d73a61ca", "plan")
    # Exhaustive integer cube, first maximum wins ties. Equality can flip.
    counts = [0, 0, 0]

    def winner(v):
        return v.index(max(v))

    for z in product(range(5), repeat=3):
        a, b, _ = sorted(z, reverse=True)
        for delta in product((-1, 0, 1), repeat=3):
            y = tuple(i + j for i, j in zip(z, delta))
            diff = a - b - 2 * max(map(abs, delta))
            if winner(z) != winner(y):
                counts[1 + int(diff > 0) - int(diff < 0)] += 1
    require(counts[1] > 0 and counts[2] == 0, "sharpness")
    runs = dict(
        pilot=run([600], False, True),
        heavy=run(range(601, 625), False),
        gaussian=run(range(601, 625), True),
    )
    rows = [r for x in runs.values() for r in x["arms"].values()]
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "tokens",
            "flips",
            "safe",
            "violations",
            "bin0",
            "bin1",
            "bin2",
            "flip0",
            "flip1",
            "flip2",
        )
    }
    require(totals["safe"] > 0 and totals["flips"] > 0 and totals["violations"] == 0, "coverage")
    result = dict(
        all_checks_passed=True,
        source_sha256=digest(source),
        plan_sha256=plan,
        numpy=np.__version__,
        EXACT_SYNTHETIC_BENCHMARK=runs,
        post_plan_width_3840=ancillary(),
        synthetic_arm_token_totals=totals,
        integer_cube_flips_below_equal_above=counts,
        ultrametric_collar_unique_max=0,
        conventions=[
            "float64 simulation, binary64 comparisons, first argmax, T=1 KL and CE in nats",
            "bin0 [0,.25], bin1 (.25,.5], bin2 (.5,1], safe >1 including positive gap with zero error",
            "prefix is paired comparator, delta is mean epsilon difference, exit denominator is comparator tube",
            "peaks are mean block infinity/L2, kurtosis pooled uncentered fourth moment ratio averaged over seeds",
            "P1/P2 joint channel reorder, scrambled permutes Gram alone, PC = EF with .15 shift",
            "no real paired logits, population Gram, weight-only block16, BF16 means, no scale fitting",
        ],
        specificity_supported=bool(
            abs(runs["gaussian"]["peaks"]["peak_drop"]) < 0.05
            and runs["heavy"]["peaks"]["peak_drop"] > 0.1
        ),
    )
    ROOT.joinpath("TROPICAL_MARGIN_CERT.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
