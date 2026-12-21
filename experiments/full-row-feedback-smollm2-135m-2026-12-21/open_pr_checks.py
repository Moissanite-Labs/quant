"""Small checks on open pull requests, quoted by notes/open-pr-suggestions-2026-12-21.md.

  open_pr_checks.py results_summary.json     (the file of pull request 207)

Standard library only. To get the file:
  git fetch origin pull/207/head
  git show FETCH_HEAD:experiments/tangential-kronecker-l27-clipping-2026-12-20/results_summary.json
"""
import hashlib, json, random, statistics, sys
from fractions import Fraction as Fr


def quantise(row, alpha):
    """2-bit affine rounding of one row, range shrunk by alpha: the rule of pull requests 205 and 207."""
    lo, hi = min(row), max(row)
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * alpha
    step = 2 * half / 3 or 1
    return [mid - half + step * min(3, max(0, round((x - mid + half) / step))) for x in row]


def row_weights():
    rng = random.Random(0)
    grid = [.35 + .05 * i for i in range(14)]
    K, R, N, blocks = 16, 24, 40, 200
    best = lambda v: min(range(len(v)), key=v.__getitem__)
    shared = per_row = 0
    for _ in range(blocks):
        acts = [[rng.gauss(0, 1) * (5 if j == 3 else 1) for j in range(K)] for _ in range(N)]
        S = [[sum(a[i] * a[j] for a in acts) / N for j in range(K)] for i in range(K)]
        W = [[rng.gauss(0, 1) * (3 if rng.random() < .05 else 1) for _ in range(K)] for _ in range(R)]
        w = [rng.lognormvariate(0, 1.5) for _ in range(R)]
        L = []
        for row in W:
            losses = []
            for alpha in grid:
                e = [x - y for x, y in zip(row, quantise(row, alpha))]
                losses.append(sum(e[i] * S[i][j] * e[j] for i in range(K) for j in range(K)))
            L.append(losses)
        plain = best([sum(l[k] for l in L) for k in range(14)])
        weighted = best([sum(c * l[k] for c, l in zip(w, L)) for k in range(14)])
        shared += plain != weighted
        per_row += [best(l) for l in L] != [best([c * x for x in l]) for c, l in zip(w, L)]
    print("1. Row weights in tr(E S E' diag(w)), made-up blocks of %d x %d" % (R, K))
    print("   one clip shared by all rows: the weights change the choice in %d of %d blocks" % (shared, blocks))
    print("   one clip for each row:       the weights change the choice in %d of %d blocks" % (per_row, blocks))


def nulls(path):
    raw = open(path, "rb").read()
    doc = json.loads(raw)
    print("\n2. Pull request 207: the gain beside the spread of its shuffled controls (KL in nats)")
    print("   file sha256 " + hashlib.sha256(raw).hexdigest())
    for m in "BI":
        o = doc["models"][m]["h3"]["objectives"]
        n = [o["SHUFFLED_SIGMA_%d" % i]["test_kl_nats"] for i in range(3)]
        t = o["TANG_KRON"]["test_kl_nats"]
        print("   %s  gain over ACT_DIAG %.4f   gain over best control %.4f   controls %s   their sd %.4f" % (
            m, o["ACT_DIAG"]["test_kl_nats"] - t, min(n) - t, " ".join("%.4f" % x for x in n), statistics.stdev(n)))


def split_rule():
    """Cost w_g 4^-b_g + w_v 4^-b_v at b_g + b_v = 6."""
    cost = lambda wg, wv, bg, bv: Fr(wg) / 4 ** bg + Fr(wv) / 4 ** bv
    print("\n3. Pull request 205: when does gate 4 / value 2 beat 3 / 3?")
    for ratio in (Fr(1, 5), Fr(1, 4), Fr(1), Fr(4), Fr(5)):
        a, b, c = cost(1, ratio, 4, 2), cost(1, ratio, 3, 3), cost(1, ratio, 2, 4)
        word = lambda x: "beats" if x < b else "ties" if x == b else "loses to"
        print("   w_v/w_g = %-4s (4,2) %-8s (3,3);  (2,4) %-8s (3,3)" % (ratio, word(a), word(c)))


def sizes():
    print("\n4. Sizes")
    q, whole = 5.5625, 8.65776
    share = (whole - q) / (16 - q)
    new = q + share * (8.25 - q)
    print("   188: token mixing holds %.1f%% of the 400 linears' weights; at 8.25 bits the whole is %.2f bpw (%.2fx), against %.2f" % (
        100 * share, new, 16 / new, whole))
    print("   208: 95.2e9 weights at 4.0 bpw are %.2f GiB; 41.19 GiB is %.2f bpw" % (
        95.2e9 * 4 / 8 / 2 ** 30, 41.19 * 2 ** 30 * 8 / 95.2e9))


if len(sys.argv) != 2:
    sys.exit(__doc__)
row_weights()
nulls(sys.argv[1])
split_rule()
sizes()
