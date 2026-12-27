"""Emit exact witnesses and per-block errors; pipe stdout to verify.py."""

import json
import runpy
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent
B = ((3, 0), (4, 1))
I = ((1, 0), (0, 1))
GOOD = (((F(-3, 5), F(4, 5)), (F(-4, 5), F(-3, 5))),
        ((-5, F(-4, 5)), (0, F(-3, 5))))
BAD = (((F(-1258291, 2097152), F(-3355443, 4194304)),
        (F(1104543, 4194304), F(4511149, 4194304))),
       ((F(-5242879, 1048576), F(-3355443, 4194304)),
        (F(1, 2097152), F(-5033165, 8388608))))


def qr_cases():
    # Each of the last three violates only one of the guard predicates.
    return [(B, *GOOD), (B, *BAD), (((2, 0), (0, 1)), ((2, 0), (0, 1)), I),
            (B, I, B), (B, I, I)]


def qr_results(guard):
    results = []
    for b, q, r in qr_cases():
        try:
            results.append(list(map(str, guard(b, q, r))))
        except ValueError:
            results.append("reject")
    return results


def measure(codec, xs):
    packet = codec["encode"](xs)
    restored = codec["decode"](packet)
    errors = [codec["uniform_error"](xs), codec["uniform_error"](xs, True),
              codec["energy"]([x-y for x, y in zip(xs, restored, strict=True)])]
    peak, k, pair, codes = packet
    return [str(peak), k, pair, list(codes), list(map(str, (*errors, *codec["control_errors"](xs))))]


def report():
    c = runpy.run_path(str(HERE/"codec.py"))
    rows = []
    for line in (HERE/"blocks.jsonl").read_text().splitlines():
        family, seed, trial, xs, order = json.loads(line)
        rows.append([family, seed, trial, measure(c, xs), measure(c, [xs[i] for i in order])])
    q, r = BAD
    xs = [F(i*i-70, 4) for i in range(16)]
    steps = [F(i-8, 24) for i in range(16)]
    return {
        "census": c["census"](), "qr": qr_results(c["qr_polynomial"]),
        "cut_gap": list(map(str, c["cut_gap"](xs, steps, 1))),
        "grid_counts": c["shift_counts"](list(range(48)), 16, 64),
        "bad_qr10": str(sum(q[1][t]*r[t][0] for t in range(2))),
        "bad_gram00": str(sum(row[0]**2 for row in q)),
        "rays": [measure(c, [1]+[0]*15), measure(c, c["signed"]([1]*16))],
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(report(), separators=(",", ":")))
