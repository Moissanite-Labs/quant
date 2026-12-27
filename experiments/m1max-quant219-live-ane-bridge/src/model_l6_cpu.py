"""CPU model of the L6.down_proj ANE arms, plus arms that were never run on the ANE.

The model uses integer Q15.16 accumulation as observed on the H13 ANE:
  1. A product whose unbiased exponents sum to less than -16 is dropped.
  2. Every other product is rounded to 2^-16, halves away from zero.
  3. The row sum is exact, then rounded once to binary16, halves away from zero.

For the ten full-matrix arms of data/l6_down_proj_spike_peel_live_ane.csv the script
hashes the modelled binary16 output and compares it with the hash of the output buffer
that the live run saved (data/l6_raw_output_sha256.csv). It then reports arms that have
no live run, so that the comparison in the README is like for like.

Needs numpy and the pinned Dory-2.0-4B weights. Runs on the CPU only, in about 20 s.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dory_snapshot import find_dory_snapshot
from safetensors_reader import ShardedSafeTensors
from spheremap_quant import quantize_weight_arm

DATA_DIR = HERE.parent / "data"
J1, J2 = 17, 4093
ALPHA = np.uint16(0x3AD1).view(np.float16)
INV_ALPHA = np.float16(1.0 / float(ALPHA))


def f16_half_away(v: np.ndarray) -> np.ndarray:
    """Round float64 to binary16 with halves away from zero."""
    near = v.astype(np.float16)
    near64 = near.astype(np.float64)
    sign_inf = np.where(np.signbit(v), np.float16(-np.inf), np.float16(np.inf)).astype(np.float16)
    outer = np.nextafter(near, sign_inf)
    outer64 = outer.astype(np.float64)
    tie = (np.abs(near64) < np.abs(v)) & (np.abs(v) - np.abs(near64) == np.abs(outer64) - np.abs(v))
    return np.where(tie, outer, near).astype(np.float16)


def exponent(v: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.maximum(np.floor(np.log2(np.abs(v))), -14.0)


def ane_model(w_f16: np.ndarray, x_f16: np.ndarray) -> np.ndarray:
    x = x_f16.astype(np.float64)
    live = x != 0.0
    x = x[live]
    ex = exponent(x)
    out = np.empty(w_f16.shape[0], dtype=np.float64)
    for r0 in range(0, w_f16.shape[0], 256):
        w = w_f16[r0 : r0 + 256][:, live].astype(np.float64)
        prod = w * x
        fixed = np.sign(prod) * np.floor(np.abs(prod) * 65536.0 + 0.5)
        fixed[(exponent(w) + ex) < -16.0] = 0.0
        out[r0 : r0 + 256] = fixed.sum(axis=1) / 65536.0
    return f16_half_away(out)


def activations() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Same synthetic PRNG vectors as run_quant219_live_ane.py: (full, bulk only)."""
    rng = np.random.default_rng(20261226)
    x1 = np.zeros(12288, dtype=np.float16)
    active = rng.random(12288) < 0.10
    x1[active] = rng.uniform(-24.0, 24.0, size=int(np.sum(active))).astype(np.float16)
    x1[J1], x1[J2] = np.float16(160.0), np.float16(-155.0)
    b1 = x1.copy()
    b1[[J1, J2]] = np.float16(0.0)
    b2 = (rng.standard_normal(12288).astype(np.float32) * np.float32(0.012)).astype(np.float16)
    b2[[J1, J2]] = np.float16(0.0)
    x2 = b2.copy()
    x2[J1], x2[J2] = np.float16(160.0), np.float16(-155.0)
    return {"r1": (x1, b1), "r2": (x2, b2)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="compare with data/l6_cpu_model.json instead of writing it")
    args = ap.parse_args()

    with ShardedSafeTensors(find_dory_snapshot()) as st:
        w32 = st.get_fp32("model.layers.6.mixer.down_proj.weight")
    w_fp16 = w32.astype(np.float16)
    w_lut4 = quantize_weight_arm(
        w32, arm="l6_lut4_g64_out", nbits=4, granularity="g64_out", group_size=64, n_iter=10
    ).w_dequant.astype(np.float16)
    row_l1 = np.abs(w_fp16.astype(np.float64)).sum(axis=1)
    worst = int(np.argmax(row_l1))
    with (DATA_DIR / "l6_raw_output_sha256.csv").open(encoding="utf-8", newline="") as fp:
        raw_sha = {r["tag"]: r["ane_output_sha256"] for r in csv.DictReader(fp)}

    alpha = float(ALPHA)
    arms: list[dict[str, Any]] = []

    def add(tag: str, fmt: str, regime: str, arm: str, y: np.ndarray, ref: np.ndarray, ane: np.ndarray | None) -> None:
        err = y - ref
        live = None
        if tag in raw_sha:
            live = hashlib.sha256(ane.tobytes()).hexdigest() == raw_sha[tag]
        arms.append(
            {
                "tag": tag,
                "weight_fmt": fmt,
                "regime": regime,
                "arm": arm,
                "live_output_bit_exact": live,
                "rmse_vs_fp64": round(float(np.sqrt(np.mean(err * err))), 6),
                "linf_vs_fp64": round(float(np.max(np.abs(err))), 6),
                "row1276_val": round(float(y[worst]), 4),
            }
        )

    for regime, (x, bulk) in activations().items():
        for fmt, w in (("fp16", w_fp16), ("lut4", w_lut4)):
            w64 = w.astype(np.float64)
            ref = w64 @ x.astype(np.float64)
            spikes = w64[:, J1] * float(x[J1]) + w64[:, J2] * float(x[J2])
            base = f"l6_{fmt}_{regime}"
            ane = ane_model(w, x)
            add(f"{base}_uncured", fmt, regime, "uncured", ane.astype(np.float64), ref, ane)
            ane = ane_model((w * ALPHA).astype(np.float16), x)
            name = f"{base}_alpha0x3ad1" if fmt == "fp16" else f"{base}_alpha_folded"
            add(name, fmt, regime, "alpha folded into weights", ane.astype(np.float64) / alpha, ref, ane)
            if fmt == "lut4":
                ane = ane_model(w, f16_half_away(x.astype(np.float64) * alpha))
                ane = f16_half_away(ane.astype(np.float64) * float(INV_ALPHA))
                add(f"{base}_alpha0x3ad1", fmt, regime, "alpha by two runtime muls", ane.astype(np.float64), ref, ane)
            ane = ane_model(w, bulk)
            add(f"{base}_2ch_peel", fmt, regime, "peel, spikes added in host FP64", ane.astype(np.float64) + spikes, ref, ane)
            total = (ane + spikes.astype(np.float16)).astype(np.float16).astype(np.float64)
            add(f"{base}_2ch_peel_fp16_add", fmt, regime, "peel, spikes added in FP16", total, ref, None)

    a = np.abs(w_fp16[worst].astype(np.float64))
    bulk_sum = 24.0 * float(a.sum() - a[J1] - a[J2])
    report = {
        "model": "Q15.16 products half away from zero, exponent sum below -16 dropped, binary16 output half away from zero",
        "tensor": "model.layers.6.mixer.down_proj.weight",
        "worst_row": worst,
        "worst_row_l1": round(float(row_l1[worst]), 6),
        "median_row_l1": round(float(np.median(row_l1)), 6),
        "row1276_aligned_bulk24_two_channels_zero": round(bulk_sum, 4),
        "row1276_aligned_bulk24_two_channels_at_160": round(bulk_sum + 160.0 * float(a[J1] + a[J2]), 4),
        "smallbulk_max_abs_x": round(float(np.max(np.abs(activations()["r2"][1]))), 6),
        "arms": arms,
    }
    out = DATA_DIR / "l6_cpu_model.json"
    txt = json.dumps(report, indent=1, sort_keys=True) + "\n"
    exact = [r["live_output_bit_exact"] for r in arms if r["live_output_bit_exact"] is not None]
    print(f"live outputs reproduced bit for bit: {sum(exact)}/{len(exact)}")
    if args.check:
        same = out.read_text(encoding="utf-8") == txt
        print(f"matches {out.name}: {same}")
        return 0 if same and all(exact) else 1
    out.write_text(txt, encoding="utf-8")
    return 0 if all(exact) else 1


if __name__ == "__main__":
    raise SystemExit(main())
