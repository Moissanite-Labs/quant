#!/usr/bin/env python3
"""Fast integrity verifier for the circuit-aware SwiGLU L27 clipping results.

Pure Python standard library: no PyTorch, no network, no model files. Runs in
under five seconds. Checks, in order:

1. results_complete.json parses and its SHA-256 matches the pinned receipt.
2. Status is COMPLETE for the suite and for both models (B and I).
3. 3x R4 parity: the three archived runs of each model are byte-identical, with
   the SHA-256 receipts recorded in r4_parity (B = 9d20e3ac..., I = 7ff0720a...).
4. Every in-suite cache and down-shortcut verification difference is exactly 0.0.
5. The 2^-2b bit-convexity barrier, as published in Proposition 1 of
   https://www.alphaxiv.org/abs/2612.value-brake-bit-allocation-qwen25: dropping
   one bit (3-bit to 2-bit) in the isolated L24-27 conditions grows prose KL by
   more than the 2^-2b per-bit factor of 4x on both models, gate and value; and
   under the equal-rate quadratic model the uniform (3,3) allocation is the
   equal-budget minimum at equal sensitivities (the asymmetric splits are worse
   by the exact 17/8 = 2.125 convexity factor; an asymmetric split wins only
   above a sensitivity ratio of 4), so G3_V3 must beat G4_V2 and G2_V4 in KL.
6. Hygiene: no bare asserts in run.py or in this file (AST scan).

Output is byte-identical across:
  python3 -I -B verify_results.py
  python3 -I -O -B verify_results.py
  python3 -I -B -W error verify_results.py
"""
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results_complete.json"

EXPECTED_FILE_SHA256 = "48ab95c0f1b623add09c3106979125112004e0a56db4560f9ae63a2c9d5f313a"
EXPECTED_RUN_SHA256 = {
    "B": "9d20e3acdd804f89f52e8fd1fadf821e0760014e256f306467bc5ab649132abc",
    "I": "7ff0720a025a282cfe812bd35e330823dd08f605dc83920b553cdc977e863594",
}
CHECKS = 0


def require(ok, message):
    global CHECKS
    CHECKS += 1
    if not ok:
        raise SystemExit(f"FAIL: {message}")
    print(f"OK {message}")


def walk_floats(node):
    if isinstance(node, dict):
        for value in node.values():
            yield from walk_floats(value)
    elif isinstance(node, list):
        for value in node:
            yield from walk_floats(value)
    elif isinstance(node, float):
        yield node


def main():
    raw = RESULTS.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == EXPECTED_FILE_SHA256, f"results_complete.json sha256 {digest[:12]}... matches pinned receipt")
    data = json.loads(raw)

    require(data.get("status") == "COMPLETE", "suite status COMPLETE")
    require(data.get("suite") == "circuit-aware-swiglu-l27-clipping", "suite label")
    require(data.get("script") == "run.py", "script label")

    for model in ("B", "I"):
        sub = data["models"][model]
        require(sub.get("status") == "COMPLETE", f"model {model} status COMPLETE")
        parity = data["r4_parity"][model]
        runs = parity["runs"]
        require(len(runs) == 3 and len(set(runs.values())) == 1 and parity["identical"] is True,
                f"r4 parity {model}: 3 runs byte-identical")
        require(parity["sha256"] == EXPECTED_RUN_SHA256[model] and set(runs.values()) == {EXPECTED_RUN_SHA256[model]},
                f"r4 parity {model}: sha256 {EXPECTED_RUN_SHA256[model][:12]}... matches receipt")

    diffs = []
    for model in ("B", "I"):
        inner = data["models"][model]["models"][model]
        diffs.extend(walk_floats(inner["verification"]))
    require(len(diffs) == 24 and all(d == 0.0 for d in diffs),
            f"in-suite verification: {len(diffs)} cache/down-shortcut differences, all exactly 0.0")

    slices = (("gate G3->G2", "ISO_L24_27_G3_VFP32", "ISO_L24_27_G2_VFP32"),
              ("value V3->V2", "ISO_L24_27_GFP32_V3", "ISO_L24_27_GFP32_V2"))
    for model in ("B", "I"):
        inner = data["models"][model]["models"][model]
        isolated = inner["isolated"]
        for label, three_bit, two_bit in slices:
            kl3 = isolated[three_bit]["test_kl_nats"]
            kl2 = isolated[two_bit]["test_kl_nats"]
            kl_growth = kl2 / kl3
            require(kl_growth > 4.0,
                    f"2^-2b barrier {model} {label}: KL x{kl_growth:.3f} (>4x per-bit factor)")
        e2 = inner["E2"]
        uniform = e2["L24_27_G3_V3"]["test_kl_nats"]
        for label in ("L24_27_G4_V2", "L24_27_G2_V4"):
            require(uniform < e2[label]["test_kl_nats"],
                    f"equal-bit barrier {model} {label}: G3_V3 KL {uniform:.4f} below {label} KL {e2[label]['test_kl_nats']:.4f}")

    for name in ("run.py", "verify_results.py"):
        tree = ast.parse((HERE / name).read_text(encoding="utf-8"))
        bare = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
        require(bare == 0, f"hygiene: {name} has {bare} bare asserts")

    print(f"ALL CHECKS PASSED ({CHECKS} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
