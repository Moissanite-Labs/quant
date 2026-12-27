"""Equal-budget synthetic weight-only routing.
Seeds 67001..67024 per regime, 32 output channels x 3840, block16.
Mixed rows half t5 with one amplified coordinate per block, half spherical
background with one 25% energy spike. Mixed inputs t5 with periodic variance
spikes. Gaussian null iid weights and inputs. 256 calibration + 256 new tokens.
RTN I/F, centered Walsh PC I, PC F, Fisher (alpha .5, unrotated PC I/F),
hybrid, controls random x20 and inverted. Block Gram PC ridge .15 mean diagonal.
Hybrid minimizes max absolute calibration logit error per row (ties I), hence
global calibration maximum. Crest is a diagnostic and tie-independent mechanism
test, never a class label. No guarantee for test mean of token maxima.
Matched random shuffles the mask only. Inversion complements it. Report class
allocation, crest, mean epsilon, exits/entries relative RTN I, safe, flips,
strict violations, forward KL nats. Strict lower seed mean epsilon wins,
random averaged within seed. Gate >=20/24 vs first five and random separately.
Gaussian collapse requires 100% I and zero gain. Report inverted vs all pure.
Hard checks cover codec 4.00 inclusive, routing, geometry, finite scores and
strict cone. Scientific outcomes are separate from verifier integrity.
"""

import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

N, V, B, D = 256, 32, 240, 3840
W = np.ones((1, 1))
for _ in range(4):
    W = np.kron(W, [[1.0, 1.0], [1.0, -1.0]])
W /= 4
I = np.eye(16)
INT = np.arange(-7.0, 8.0)
FP = np.array([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6])
E4 = np.array([i / 512 if i < 8 else (1 + i % 8 / 8) * 2 ** (i // 8 - 7) for i in range(127)])
ARMS = (
    "RTN-INT4",
    "RTN-FP4",
    "FWHT+PC-WSC INT4",
    "PC-WSC FP4",
    "FH-MFQ-Fisher",
    "Hybrid",
    "NULL-RandomRouter",
    "NULL-InvertedRouter",
)
R = np.arange(V)
PLAN = "eff7300f961996a0b0dc1c7536ee8fd8464fc151260967a635495bef4852f3be"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def codec(codes, high, special, table, dc, fmt):
    """15 groups of 16 blocks, 1018 data bits + 6 header bits each.
    90 header bits per row: format 2, exceptional index 8, three FP16
    scales or three E4M3 + FP32 gain, remaining bits reserved zero.
    Walsh DC replaces the known zero coefficient with a 16-state mean.
    """
    rotated = fmt == 2
    width = 15 if rotated else 16
    powers = np.array([15**i for i in range(width)], dtype=np.uint64)
    radix = 15**width * (16 if rotated else 1) * 2
    check(radix**16 <= 2**1018 and radix < 2**64, "capacity")
    digits = codes[..., -width:].astype(np.uint64) @ powers
    if rotated:
        digits = digits * 16 + dc.astype(np.uint64)
    digits = digits * 2 + high.astype(np.uint64)
    decoded = np.empty_like(digits)
    recovered = np.empty((V, B))
    for i, row in enumerate(digits.tolist()):
        header = fmt | (int(special[i]) << 2) | (int(table[i]) << 10)
        buf = bytearray()
        for start in range(0, B, 16):
            val = 0
            for digit in row[start : start + 16]:
                val = val * radix + digit
            buf.extend(((val << 6) | (header & 63)).to_bytes(128, "little"))
            header >>= 6
        check(len(buf) * 8 == D * 4 and header == 0, "row budget")
        for j in range(15):
            val = int.from_bytes(buf[128 * j : 128 * j + 128], "little")
            header |= (val & 63) << (6 * j)
            val >>= 6
            for k in range(15, -1, -1):
                val, digit = divmod(val, radix)
                decoded[i, 16 * j + k] = digit
            check(val == 0, "group padding")
        check(header & 3 == fmt, "format")
        index, payload = (header >> 2) & 255, header >> 10
        if fmt == 1:
            gain = np.uint32(payload >> 24).view(np.float32)
            scales = E4[[(payload >> j) & 255 for j in (0, 8, 16)]] * gain
        else:
            scales = (
                np.array([(payload >> j) & 65535 for j in (0, 16, 32)], dtype=np.uint16)
                .view(np.float16)
                .astype(float)
            )
        recovered[i] = scales[(decoded[i] % 2).astype(int)]
        recovered[i, index] = scales[2]
    decoded //= 2
    if rotated:
        mean = ((decoded % 16).astype(float) - 8) * recovered / 4
        decoded //= 16
    q = (FP if fmt == 1 else INT)[(decoded[..., None] // powers) % 15] * recovered[..., None]
    if rotated:
        q = q @ W[1:] + mean[..., None]
    return q


def quant(w, fmt, gram=None):
    a = w.reshape(V, B, 16)
    levels = FP if fmt == 1 else INT
    dc = None
    if fmt == 2:
        mean = a.mean(2)
        a = (a - mean[..., None]) @ W
        gram = W.T @ gram @ W
    target = abs(a).max(2) / levels[-1]
    special = target.argmax(1)
    # Two regular scales per channel and one for the largest block.
    scales = np.percentile(target, [35, 85, 100], axis=1).T.copy()
    if fmt == 1:
        gain = (scales[:, 2] / 448).astype(np.float32)
        ids = np.searchsorted((E4[1:] + E4[:-1]) / 2, scales / gain[:, None])
        table = (ids @ [1, 256, 65536]) + (gain.view(np.uint32).astype(np.int64) << 24)
        scales = E4[ids] * gain[:, None]
    else:
        half = scales.astype(np.float16)
        table = half.view(np.uint16).astype(np.int64) @ [1, 65536, 4294967296]
        scales = half.astype(float)
    check(scales.min() > 0, "scale underflow")
    high = target > scales[:, :2].mean(1, keepdims=True)
    s = np.where(high, scales[:, 1, None], scales[:, 0, None])
    s[R, special] = scales[:, 2]
    mids = (levels[1:] + levels[:-1]) / 2
    if gram is None:
        codes = np.searchsorted(mids, a / s[..., None])
    else:
        u = np.linalg.cholesky(np.linalg.inv(gram)).transpose(0, 2, 1)
        work = a.copy()
        codes = np.empty(a.shape, dtype=int)
        for j in range(16):
            ids = np.searchsorted(mids, work[:, :, j] / s)
            codes[:, :, j] = ids
            err = (work[:, :, j] - levels[ids] * s) / u[:, j, j]
            work[:, :, j + 1 :] -= err[..., None] * u[:, j, j + 1 :]
    q = levels[codes] * s[..., None]
    if fmt == 2:
        dc = np.clip(np.rint(4 * mean / s), -8, 7).astype(int) + 8
        check(np.all(codes[:, :, 0] == 7), "Walsh DC")
        q = q @ W + ((dc - 8) * s / 4)[..., None]
    decoded = codec(codes, high, special, table, dc, fmt)
    check(np.allclose(decoded, q, rtol=0, atol=1e-15), "codec replay")
    return decoded.reshape(V, D)


def draw(rng, gaussian):
    if gaussian:
        return rng.normal(size=(2 * N, D)), rng.normal(size=(V, D)) / np.sqrt(D)
    x = rng.standard_t(5, (2 * N, D)) * np.sqrt(0.6)
    x[:, ::16] *= 4
    w = rng.standard_t(5, (V, D))
    w[: V // 2, 7::16] *= 8
    sp = rng.normal(size=(V // 2, D))
    idx = (np.arange(V // 2), rng.integers(D, size=V // 2))
    sp[idx] = 0
    sp[idx] = np.linalg.norm(sp, axis=1) / np.sqrt(3) * rng.choice([-1, 1], V // 2)
    w[V // 2 :] = sp
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    check(np.allclose(abs(w[V // 2 :]).max(1), 0.5), "spike fraction")
    return x / np.sqrt(31 / 16), w


def logp(z):
    return z - np.logaddexp.reduce(z, axis=1, keepdims=True)


def average(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def trial(seed, gaussian):
    rng = np.random.default_rng([seed, int(gaussian)])
    data, w = draw(rng, gaussian)
    x, t = np.split(data, 2)
    blocks = x.reshape(N, B, 16).transpose(1, 0, 2)
    gram = blocks.transpose(0, 2, 1) @ blocks / N
    gram += 0.15 * np.trace(gram, axis1=1, axis2=2).mean() / 16 * I
    ri, rf = quant(w, 0), quant(w, 1)
    wi, pf, pi = quant(w, 2, gram), quant(w, 1, gram), quant(w, 0, gram)
    # Empirical diagonal Fisher for teacher-sampled categorical NLL.
    zc = x @ w.T
    p = np.exp(logp(zc))
    labels = (p.cumsum(1) < rng.random((N, 1))).sum(1)
    p[np.arange(N), labels] -= 1
    f = (p * p).T @ (x * x) / N

    def proxy(q):
        d = (q - w) * f**0.25
        return 2 * ((x @ d.T) ** 2).sum(0)

    fisher = proxy(pi) < proxy(pf)

    def worst(q):
        return abs(x @ (q - w).T).max(0)

    a, b = worst(wi), worst(pf)
    mask = a <= b
    check(np.array_equal(np.where(mask, a, b), np.minimum(a, b)), "oracle")
    raw = w.reshape(V, B, 16)
    centered = raw - raw.mean(2, keepdims=True)

    def crest(m):
        return (4 * abs(m).max(2) / np.linalg.norm(m, axis=2)).mean(1)

    before, after = crest(raw), crest(centered @ W)
    groups = (
        {"gaussian": slice(None)}
        if gaussian
        else {"heavy": slice(0, V // 2), "sparse": slice(V // 2, None)}
    )
    diag = {
        k: dict(
            raw=float(before[g].mean()),
            walsh=float(after[g].mean()),
            int_share=float(mask[g].mean()),
            fisher_int=float(fisher[g].mean()),
            cal_max_I=float(a[g].mean()),
            cal_max_F=float(b[g].mean()),
            crest_rule_agreement=float(((after < before) == mask)[g].mean()),
        )
        for k, g in groups.items()
    }
    z = t @ w.T
    top = z.argmax(1)
    gap = z.max(1) - np.partition(z, -2, axis=1)[:, -2]
    lp = logp(z)
    prob = np.exp(lp)
    yr, yf, yi, yp, yn = [t @ q.T for q in (ri, rf, wi, pf, pi)]
    base = gap > 2 * abs(yr - z).max(1)

    def score(y):
        eps = abs(y - z).max(1)
        safe = gap > 2 * eps
        flips = y.argmax(1) != top
        kl = (prob * (lp - logp(y))).sum(1)
        check(np.all((gap > 0) & (abs(gap - 2 * eps) > 1e-13) & (kl >= -1e-12)), "boundary/KL")
        check(not np.any(safe & flips), "strict cone")
        return dict(
            epsilon=float(eps.mean()),
            KL=float(kl.mean()),
            safe=int(safe.sum()),
            exits=int((safe & ~base).sum()),
            entries=int((base & ~safe).sum()),
            flips=int(flips.sum()),
            violations=int((safe & flips).sum()),
        )

    def mixed(m):
        return score(np.where(m, yi, yp))

    random = []
    for _ in range(20):
        m = rng.permutation(mask)
        check(m.sum() == mask.sum(), "split")
        random.append(mixed(m))
    rows = dict(
        zip(
            ARMS,
            [
                score(yr),
                score(yf),
                score(yi),
                score(yp),
                score(np.where(fisher, yn, yp)),
                mixed(mask),
                average(random),
                mixed(~mask),
            ],
            strict=True,
        )
    )
    # Post-plan diagnostics only. Never feed test errors back to the main arms.
    test_i, test_f = abs(yi - z).max(0), abs(yp - z).max(0)
    retrospective = test_i <= test_f
    extra = {"same_token_minimax": mixed(retrospective), "crest_only": mixed(after < before)}
    if not gaussian:
        extra.update(class_inverted=mixed(R >= V // 2), class_predicted=mixed(R < V // 2))
    return dict(
        post_plan=extra,
        seed=seed,
        arms=rows,
        profiles=diag,
        random=random,
        int_rows=np.flatnonzero(mask).tolist(),
        fisher_rows=np.flatnonzero(fisher).tolist(),
    )


def run(gaussian):
    trials = [trial(seed, gaussian) for seed in range(67001, 67025)]
    hybrid = ARMS[5]
    summary = {}
    for name in ARMS:
        rows = [t["arms"][name] for t in trials]
        summary[name] = {
            k: (
                float(np.mean([r[k] for r in rows]))
                if k in ("epsilon", "KL")
                else round(sum(r[k] for r in rows), 3)
            )
            for k in rows[0]
        }
        summary[name]["bpw"] = 4.0
    profiles = {k: average([t["profiles"][k] for t in trials]) for k in trials[0]["profiles"]}
    wins = {
        name: sum(t["arms"][hybrid]["epsilon"] < t["arms"][name]["epsilon"] for t in trials)
        for name in ARMS
        if name != hybrid
    }
    gate = all(wins[k] >= 20 for k in (*ARMS[:5], ARMS[6]))
    worse = [k for k in ARMS[:4] if summary[ARMS[7]]["epsilon"] > summary[k]["epsilon"]]
    counts = [
        r for t in trials for r in [*(t["arms"][k] for k in ARMS if k != ARMS[6]), *t["random"]]
    ]
    totals = {k: sum(r[k] for r in counts) for k in ("safe", "violations", "flips")}
    check(totals["safe"] > 0 and totals["flips"] > 0 and totals["violations"] == 0, "coverage")
    extra = {k: average([t["post_plan"][k] for t in trials]) for k in trials[0]["post_plan"]}
    return dict(
        post_plan_per_seed_means=extra,
        trials=trials,
        summary=summary,
        profiles=profiles,
        hybrid_wins=wins,
        robustness_gate=gate,
        inverted_worse_than=worse,
        totals=totals,
        pure_walsh_int_collapse=all(len(t["int_rows"]) == V for t in trials)
        and summary[hybrid] == summary[ARMS[2]],
    )


def main():
    source = Path(__file__).read_bytes()
    check(sha(source.split(b"import hashlib")[0]) == PLAN, "study_design")
    check(np.array_equal(W.T @ W, I), "Walsh")
    result = dict(
        plan_sha256=PLAN,
        source_sha256=sha(source),
        numpy=np.__version__,
        study_design=__doc__,
        mixed=run(False),
        gaussian=run(True),
        codec="1920 bytes/row including header, all candidates decoded before scoring",
        all_checks_passed=True,
    )
    Path(__file__).with_name("EQUAL_BUDGET_ROUTING_CERT.json").write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
