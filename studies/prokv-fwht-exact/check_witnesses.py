"""Compare the cleared Lean witnesses with the exact JSON fractions."""

import json
import re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PILLARS = json.loads((ROOT / "PROKV_FWHT_CERT.json").read_text())["pillars"]
TABLE = PILLARS["pillar3_quant_benchmark"]
SOURCE = (ROOT / "lean/ProKvFwhtExact.lean").read_text()
REGIMES = ("raw", "post_rope_centered", "pre_rope_only",
           "fwht_post_rope_only", "prokv_plus_fwht")


def fields(name, predicate):
    match = re.search(
        rf"^theorem {name} :\s+{predicate}\s+([\d\s]+) := by decide$",
        SOURCE, re.MULTILINE,
    )
    if not match:
        raise ValueError(f"Missing witness {name}")
    return list(map(int, match[1].split()))


def compare(name, actual, expected):
    if actual != [Fraction(x) for x in expected]:
        raise ValueError(f"Certificate mismatch at {name}")


def common(name, expected):
    denominator, *nums = fields(name, name + "Bounds")
    compare(name, [Fraction(n, denominator) for n in nums], expected)


configs = [f"d={d},T={t},b={b}" for d in (8, 16) for t in (16, 32) for b in (3, 4)]
for config in configs + ["aggregate_over_8_configs"]:
    for metric in ("key", "logit"):
        name = metric + "_" + config.replace("=", "").replace(",", "_")
        denominator, *nums, p, q = fields(name, "row")
        mse = TABLE[config][metric + "_mse"]
        compare(name, [Fraction(n, denominator) for n in nums], [mse[r] for r in REGIMES])
        compare(name, [Fraction(p, q)], [TABLE[config][metric + "_ratio_post_over_pre"]])

bounds = TABLE["boundary_witnesses"]
for name in ("aggregate_key_ratio", "aggregate_logit_ratio",
             "fast_only_aggregate_key_ratio", "slow_only_b3_key_ratio"):
    predicate = "belowTwo" if name.startswith("slow") else "twoToFour"
    compare(name, [Fraction(*fields(name, predicate))], [bounds[name]])

common("weight", [bounds["pre_key_weight_b4"], bounds["pre_key_weight_b3"]])
common("tamper", [PILLARS["pillar4_tamper_controls"][key]
                  for key in ("correct", "wrong_sign", "position_agnostic")])
print("18 MSE rows and 6 control witnesses match the certificate")
