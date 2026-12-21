"""Print the tables of README.md from results.jsonl. Standard library only."""
import json, os, random
HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "results.jsonl")) as fh:
    ROWS = [json.loads(line) for line in fh]
KEYS = ("span", "ridge", "bits", "ntok", "seq", "grid")
BY = {tuple(r[k] for k in KEYS): r for r in ROWS}
TEXTS = (("11", "Alice"), ("1342", "Pride"))


def arm(span, ridge, bits=4, ntok=4096, seq=0, grid="h"):
    return BY[(span, float(ridge), bits, ntok, seq, grid)]


def name(r):
    return "%s a=%g %db n=%d seq=%d grid=%s" % tuple(r[k] for k in KEYS)


def change(a, b, text, rng):
    """Change of mean KL from b to a, a 95% paired bootstrap interval over windows, windows won."""
    x, y = a[text]["kls"], b[text]["kls"]
    n = len(x)
    boot = []
    for _ in range(5000):
        pick = [rng.randrange(n) for _ in range(n)]
        boot.append(sum(x[i] for i in pick) / sum(y[i] for i in pick) - 1)
    boot.sort()
    return "%+6.1f%% [%+6.1f, %+6.1f] %2d/%d" % (
        100 * (sum(x) / sum(y) - 1), 100 * boot[125], 100 * boot[4874],
        sum(p < q for p, q in zip(x, y)), n)


def main():
    print("1. Every arm: mean KL in nats to the FP32 model, and perplexity\n")
    print("%-46s %10s %10s %10s %10s" % ("arm", "KL Alice", "PPL Alice", "KL Pride", "PPL Pride"))
    for r in sorted(ROWS, key=lambda r: (-r["bits"], r["ntok"], r["span"], r["grid"], r["seq"], r["ridge"])):
        print("%-46s %10.5f %10.3f %10.5f %10.3f" % (
            name(r), r["11"]["kl"], r["11"]["ppl"], r["1342"]["kl"], r["1342"]["ppl"]))
    pairs = (
        ("A. Span of the feedback, ridge and everything else equal", (
            (arm("full", .15), arm("32", .15)), (arm("full", .05), arm("32", .05)),
            (arm("full", .015), arm("32", .015)),
            (arm("full", .15, ntok=512), arm("32", .15, ntok=512)),
            (arm("256", .05), arm("32", .05)), (arm("full", .05), arm("256", .05)),
            (arm("full", .15, 3), arm("32", .15, 3)), (arm("full", .15, 2), arm("32", .15, 2)))),
        ("B. How the scales are fitted, under full-row feedback", (
            (arm("full", .05), arm("full", .05, grid="m")), (arm("full", .15), arm("full", .15, grid="m")),
            (arm("full", .05, grid="c"), arm("full", .05)))),
        ("C. Ridge, against 0.15 at the same bits", tuple(
            (arm("full", a, b), arm("full", .15, b))
            for b, grid in ((4, (.005, .015, .05, .5)), (3, (.015, .05, .5)), (2, (.015, .05, .5, 1.5)))
            for a in grid)),
        ("D. Calibration: more tokens, and inputs from the rounded model", (
            (arm("full", .15), arm("full", .15, ntok=512)), (arm("32", .15), arm("32", .15, ntok=512)),
            (arm("full", .05, seq=1), arm("full", .05)))))
    print("\n2. Paired comparisons: change of KL, 95% bootstrap interval over 16 windows, windows won")
    rng = random.Random(1)
    for title, items in pairs:
        print("\n" + title)
        for a, b in items:
            print("  %s\n    against %s" % (name(a), name(b)))
            for t, label in TEXTS:
                print("      %-6s %s" % (label, change(a, b, t, rng)))


main()
