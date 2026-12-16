"""Audit the saved factorial without weights. Regenerate the review tables."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from codec import METHODS, budget
import model
from replay import confirmation, plan
import weights

ROOT = Path(__file__).resolve().parent
KEY = ("weights", "method", "peel", "bias")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y):
    return math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)


def audit(result, *, long_context=False):
    batch, length = (1, 2904) if long_context else (2, 504)
    sealed = length - model.BLOCK
    require(result["snapshot_sha256"] == model.SNAPSHOT and result["wiki_sha256"] == model.WIKI,
            "input hashes differ")
    require(result["contexts"] == [batch, length] and result["tile"] == model.BLOCK == 24
            and result["predictions"] == batch * 504 and result["calibration_tokens"] == 1008, "wrong split")
    require(0 < result["peak_kib"] < 900 * 1024, "RSS budget exceeded")
    require(result["parameters"] == weights.PARAMETERS and result["weight_bytes"] == weights.NBYTES
            and weights.BPW == Fraction(8 * result["weight_bytes"], result["parameters"]) < 3,
            "wrong weight budget")
    require(len(set(result["packed_sha256"].values())) == 2, "identical weight streams")
    cells = {}
    for r in result["rows"]:
        key = tuple(r[k] for k in KEY)
        require(key not in cells, f"duplicate {key}")
        cells[key] = r
        w, method, peel, _ = key
        rate = Fraction(r["bpe"])
        require(Fraction(r["bpw"]) == (32 if w == "fp" else weights.BPW), "bpw")
        if method == "fp":
            require(rate == 32, "FP32 KV rate")
        else:
            count = batch * 30 * sealed * 384
            require(rate == budget(method, peel, sealed) == Fraction(8*r["kv_bytes"], count) < 3,
                    "cache accounting")
            require(0 <= r["score_max_abs"] < 1e-6 and r["score_ns"] > 0 and r["pack_ns"] > 0
                    and r["decode_ns"] > 0 and close(r["decode_Mvec_s"]*r["decode_ns"], 1000),
                    "kernel results")
        parts = r["by_prompt_nll_kl_top1"]
        require(len(parts) == batch and all(a >= 0 and b >= 0 and 0 <= c <= 100
                                       and close(c*5.04, round(c*5.04)) for a, b, c in parts),
                "invalid per-prompt score")
        nll, kl, top = (sum(x)/batch for x in zip(*parts, strict=True))
        require(close(math.exp(nll), r["ppl"]) and close(kl, r["kl"]) and close(top, r["top1"]),
                "score aggregation")
    schedule = confirmation() if long_context else plan()
    require(set(cells) == set(schedule) and len(cells) == (12 if long_context else 69),
            "incomplete factorial or nulls")
    if long_context:
        # Reserve the complete active FP32 tile even at its first token.
        for n in range(2400, length):
            past = n - n % model.BLOCK
            bits = 8 * (385 + 128*past) + model.BLOCK * 384 * 32
            require(Fraction(bits, 384*(n+1)) < 3, "active KV exceeds budget")
    ref = cells["fp", "fp", "none", "none"]
    require(ref["kl"] == 0 and ref["top1"] == 100, "invalid teacher")
    return cells


def better(a, b):
    """Require strict gains on both losses at matched rate, with no Top-1 regression."""
    return (a["bpw"] == b["bpw"] and a["bpe"] == b["bpe"] and a["ppl"] < b["ppl"]
            and a["kl"] < b["kl"] and a["top1"] + 1e-12 >= b["top1"])


def frontier(cells):
    pool = {k: v for k, v in cells.items() if k[0] != "fp" and k[1] != "fp"}
    return [k for k, v in pool.items() if not any(better(other, v) for other in pool.values())]


def contrasts(cells):
    """First differences versus no peel, then differences of differences in KL."""
    def delta(w, m, p):
        centre = "own" if w == "pc" else "fp"
        return cells[w, m, p, centre]["kl"] - cells[w, m, "none", centre]["kl"]

    for method in METHODS[:-1]:
        base = cells["pc", method, "none", "own"]
        for peel in ("pre", "post"):
            row = cells["pc", method, peel, "own"]
            null = cells["pc", method, "random_" + peel, "own"]
            bc = delta("pc", method, peel) - delta("pc", "had", peel)
            abc = bc - (delta("rtn", method, peel) - delta("rtn", "had", peel))
            yield (method, peel, row["ppl"]-base["ppl"], row["kl"]-base["kl"],
                   row["top1"]-base["top1"], bc, abc, better(row, base), better(row, null))


def tables(cells, longer):
    lines = [
        "# Matched-rate replay",
        "",
        "The promotion test requires lower PPL and KL with no loss of Top-1 agreement, "
        "at identical bpw and bpe. Latency is reported separately. Including all controls, "
        "the compressed rows that survive this test are",
        "",
        *["- `" + "/".join(key) + "`" for key in frontier(cells)],
        "",
        "## Peeling contrasts",
        "",
        "Each change is peeled minus unpeeled with PC weights and their own bias. "
        "BC subtracts the corresponding Hadamard change in KL. ABC subtracts the "
        "RTN/frozen BC from the PC/recalibrated BC. Positive BC means peeling is "
        "less favourable than with Hadamard. The last columns apply the promotion "
        "test against the unpeeled row and the matched random-index control.",
        "",
        "| KV | Peel | ΔPPL | ΔKL | ΔTop-1 pp | BC | ABC | Beats base | Beats random |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for m, p, dp, dk, dt, bc, abc, base, null in contrasts(cells):
        lines.append(f"| {m} | {p} | {dp:+.3f} | {dk:+.5f} | {dt:+.2f} | {bc:+.5f} | "
                     f"{abc:+.5f} | {'yes' if base else 'no'} | {'yes' if null else 'no'} |")
    lines.extend([
        "", "## All measurements", "",
        "Each row scores the same 1,008 predictions. KL is in nats. Timings are ns per "
        "192-coordinate key record. Score includes decoding, bias restoration and nine "
        "raw dot products. An em dash means no compressed record.", "",
        "| W | KV | Peel | Bias | bpw | Sealed bpe | PPL | KL | Top-1 % | Pack | Decode | Score |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    lines.extend(measurements(cells))
    lines.extend(["", "## Longer prompt", "",
                  "These 504 predictions follow a disjoint 2,400-token prefix. "
                  "The sealed column charges all 2,880 completed tokens at the end. "
                  "Even reserving the entire active tile costs at most 49,207/16,464 bpe "
                  "over the scored positions.", "",
                  "| W | KV | Peel | Bias | bpw | Sealed bpe | PPL | KL | Top-1 % | Pack | Decode | Score |",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    lines.extend(measurements(longer))
    return "\n".join(lines) + "\n"


def measurements(cells):
    for key, row in cells.items():
        times = [f"{row[t]:.1f}" if t in row else "—" for t in ("pack_ns", "decode_ns", "score_ns")]
        fields = [*key, row["bpw"], row["bpe"], f'{row["ppl"]:.4f}', f'{row["kl"]:.6f}',
                  f'{row["top1"]:.2f}', *times]
        yield "| " + " | ".join(fields) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    main_run, holdout = (json.loads((ROOT / f).read_text(encoding="utf-8"))
                         for f in ("results.json", "confirm.json"))
    require(main_run["packed_sha256"] == holdout["packed_sha256"], "weights changed")
    require(main_run["tokens_sha256"][0] == holdout["tokens_sha256"][0], "calibration changed")
    require(main_run["tokens_sha256"][1] != holdout["tokens_sha256"][1], "reused prompt")
    cells = audit(main_run)
    longer = audit(holdout, long_context=True)
    report = tables(cells, longer)
    path = ROOT / "RESULTS.md"
    if args.check:
        require(path.read_text(encoding="utf-8") == report, "stale tables")
    else:
        path.write_text(report, encoding="utf-8")
    print(f"{len(cells)} cells and {len(longer)} longer-context controls verified")


if __name__ == "__main__":
    main()
