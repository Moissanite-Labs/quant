"""Offline verifier for the live M1 Max ANE bridge. Python 3 standard library only.

It rebuilds every probe input from the #219 vector file, models the ANE as integer
Q15.16 accumulation and the Core ML FLOAT16 GPU/CPU path as a running binary16 sum, and
compares both with the values and raw output bits saved by the live run. The full-matrix
L6 arms need model weights, so here they are compared with data/l6_cpu_model.json, which
src/model_l6_cpu.py regenerates from the pinned weights. README numbers are rendered from
the data files and must appear as whole lines.

`--fault-test` edits copies of the folder, reseals SHA256SUMS and expects a failure.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import struct
import sys
import tempfile
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
VECTORS_SHA256 = "a11252946fc4667b6e4ea6fd3363601b4635e3aaa67e8dd53f3cda39ab13dce3"
CE_CSV = "data/ce1_ce5_live_ane_silicon.csv"
L6_CSV = "data/l6_down_proj_spike_peel_live_ane.csv"
TILE_CSV = "data/packed_lut_tiles_live_ane.csv"
RAW_CSV = "data/packed_lut_tiles_raw_outputs.csv"
BLOB_CSV = "data/packed_lut_weight_blobs.csv"
SHA_CSV = "data/l6_raw_output_sha256.csv"
MODEL_JSON = "data/l6_cpu_model.json"
CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------- number formats
def f16(v: float) -> float:
    return struct.unpack("<e", struct.pack("<e", v))[0]


def f16_bits(v: float) -> int:
    return struct.unpack("<H", struct.pack("<e", v))[0]


def f16_away(v: float) -> float:
    """binary16 rounding with halves away from zero."""
    r = f16(v)
    if abs(r) < abs(v):
        up = struct.unpack("<e", struct.pack("<H", (f16_bits(r) & 0x7FFF) + 1))[0]
        if abs(v) - abs(r) == up - abs(v):
            return math.copysign(up, v)
    return r


def units(v: float) -> int:
    """A binary16 value as an integer count of 2^-24."""
    return int(v * 16777216.0)


def exp_of(n: int) -> int:
    return max(abs(n).bit_length() - 25, -14)


def exact_dot(w: list[float], x: list[float]) -> float:
    return sum(units(a) * units(b) for a, b in zip(w, x)) / float(1 << 48)


def ane_dot(w: list[float], x: list[float]) -> float:
    """Q15.16 sum, then one binary16 rounding. Values at or above 2^15 become infinite."""
    total = 0
    for a, b in zip(w, x):
        ia, ib = units(a), units(b)
        if ia == 0 or ib == 0 or exp_of(ia) + exp_of(ib) < -16:
            continue
        mag = (abs(ia * ib) + (1 << 31)) >> 32
        total += mag if (ia < 0) == (ib < 0) else -mag
    if abs(total) >= 1 << 31:
        return math.copysign(math.inf, total)
    return f16_away(total / 65536.0)


def fp16_running_dot(w: list[float], x: list[float]) -> float:
    s = 0.0
    for a, b in zip(w, x):
        s = f16(s + a * b)
    return s


# ---------------------------------------------------------------- model of the probes
def ce_inputs(vec: dict[str, Any]) -> dict[str, tuple[list[float], list[float]]]:
    ce = vec["q15_16_ane_safety_vectors"]
    ones = [1.0] * 64
    num, den = (int(t) for t in ce["CE3_rna_drift_overflow"]["x_exact_rational"].split("/"))
    w3 = [1.0] * 32 + [0.5] * 17 + [0.0] * 15
    x3 = [1024.0] * 31 + [1023.5, 1.0 - 2.0**-11] + [2.0**-16] * 16 + [0.0] * 15
    pre = ce["CE4_prescale_cure_of_CE2"]
    rng = random.Random(ce["CE5_down_proj_swiglu_spike"]["seed"])
    raw = [rng.gauss(0.0, 0.0245) for _ in range(12288)]
    scale = 240.303 / sum(abs(v) for v in raw)
    row = [f16(v * scale) for v in raw]
    if hashlib.sha256(struct.pack("<12288e", *row)).hexdigest() != ce["CE5_down_proj_swiglu_spike"]["row_f16_sha256"]:
        raise ValueError("CE5 row does not match the #219 hash")
    alpha = struct.unpack("<e", struct.pack("<H", int(ce["CE5_down_proj_swiglu_spike"]["at_amax_160_cured"]["alpha_f16_hex"], 16)))[0]
    x5 = [160.0 if v >= 0 else -160.0 for v in row]
    return {
        "CE1_boundary_safe": (ones, [ce["CE1_boundary_safe"]["x_uniform"]] * 64),
        "CE1_boundary_overflow": (ones, [ce["CE1_boundary_overflow"]["x_uniform"]] * 64),
        "CE3a_direct_fp16_cast": (ones, [f16(num / den)] * 64),
        "CE3b_true_fp16_rna_drift_over": (w3, x3),
        "CE3c_true_fp16_rna_drift_safe": (w3[:48] + [0.0] * 16, x3[:48] + [0.0] * 16),
        "CE4_prescale_cure_of_CE2": (pre["w_scaled_prefix"] + [0.0] * 62, pre["x_prefix"] + [0.0] * 62),
        "CE5_q219_amax160_uncured": (row, x5),
        "CE5_q219_amax160_global_alpha": ([f16(v * alpha) for v in row], x5),
    }


def model_tiles(vec: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    out = {}
    for tile in vec["lut_benchmark_tiles"]:
        x = list(struct.unpack("<128e", base64.b64decode(tile["x_fp16_u16_b64"])))
        for bits in (4, 2):
            p = tile[f"packed_lut{bits}"]
            packed = base64.b64decode(p["packed_u8_b64"])
            idx = [(c >> (bits * k)) & ((1 << bits) - 1) for c in packed for k in range(8 // bits)]
            sc = struct.unpack("<128e", base64.b64decode(p["scales_f16_u16_b64"]))
            book = tile["packed_lut4_codebook_name"] if bits == 4 else "spheremap_s63_lut2"
            cb = [struct.unpack("<e", struct.pack("<H", int(h, 16)))[0] for h in vec["codebooks_fp16"][book]["u16_hex"]]
            res: dict[str, dict[str, list[float]]] = {v: {"ane": [], "cpu": []} for v in "BC"}
            ref = []
            for r in range(64):
                parts: dict[tuple[str, str], list[float]] = {}
                exact = 0.0
                for k in (0, 1):
                    cols = range(64 * k, 64 * k + 64)
                    s = sc[2 * r + k]
                    unit = [cb[idx[128 * r + c]] for c in cols]
                    fold = [f16(u * s) for u in unit]
                    xk = x[64 * k : 64 * k + 64]
                    exact += exact_dot(fold, xk)
                    parts.setdefault(("B", "ane"), []).append(f16_away(ane_dot(unit, xk) * s))
                    parts.setdefault(("C", "ane"), []).append(ane_dot(fold, xk))
                    parts.setdefault(("B", "cpu"), []).append(f16(fp16_running_dot(unit, xk) * s))
                    parts.setdefault(("C", "cpu"), []).append(fp16_running_dot(fold, xk))
                ref.append(exact)
                for (v, dev), g in parts.items():
                    res[v][dev].append(f16_away(g[0] + g[1]) if dev == "ane" else f16(g[0] + g[1]))
            for v in "BC":
                out[(tile["name"], str(bits), v)] = {
                    **res[v],
                    "book": book,
                    "exact_ref": ref,
                    "ref": tile[f"y_fp32_ref_lut{bits}"],
                    "sim": tile["y_q15_16_ane_lut4"] if bits == 4 else None,
                    "wire_ok": hashlib.sha256(packed).hexdigest() == p["packed_u8_sha256"],
                    "u32_ok": [f"0x{q:08x}" for q in struct.unpack("<4I", packed[:16])] == p["first4_u32_le_hex"],
                    "bytes": len(packed),
                }
    return out


def model_of(raw: bytes) -> dict[str, Any]:
    key = hashlib.sha256(raw).hexdigest()
    if key not in CACHE:
        vec = json.loads(raw.decode("utf-8"))
        ce = {}
        for name, (w, x) in ce_inputs(vec).items():
            ce[name] = (len(w), exact_dot(w, x), ane_dot(w, x), fp16_running_dot(w, x))
        CACHE[key] = {"vec": vec, "ce": ce, "tiles": model_tiles(vec)}
    return CACHE[key]


# ---------------------------------------------------------------- checks
def read_csv(root: Path, rel: str) -> list[dict[str, str]]:
    with (root / rel).open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def show(v: float) -> str:
    return "+inf" if v == math.inf else str(round(v, 6))


def check_ce(root: Path, m: dict[str, Any]) -> list[str]:
    bad = []
    rows = {r["case_id"]: r for r in read_csv(root, CE_CSV)}
    cases = m["vec"]["q15_16_ane_safety_vectors"]
    if set(rows) != set(m["ce"]) | {"CE2_watchdog_hang_zero_dot"}:
        return ["case list"]
    for name, (k, dot, ane, run) in m["ce"].items():
        r = rows[name]
        status = "POS_INF" if ane == math.inf else "FINITE"
        want = {
            "K": str(k),
            "probe_dev": "ANE",
            "ane_ops": "6",
            "cpu_ops": "0",
            "expected_status": status,
            "observed_ane_status": status,
            "status_match": "True",
            "exact_real_dot": str(round(dot, 8)),
            "ane_y0": show(ane),
            "ane_y0_f16_hex": "0x7c00" if ane == math.inf else f"0x{f16_bits(ane):04x}",
            "gpu_y0": show(run),
            "cpu_y0": show(run),
            "abs_err_vs_real": "inf" if ane == math.inf else str(round(abs(ane - dot), 6)),
        }
        bad += [f"{name}.{c}" for c, v in want.items() if r[c] != v]
        if not 8.0 <= float(r["ane0_dcs_rd_mib"]) < 11.0:
            bad.append(f"{name}.ane0_dcs_rd_mib")
    for case, key in (("CE1_boundary_safe",) * 2, ("CE1_boundary_overflow",) * 2, ("CE4_prescale_cure_of_CE2",) * 2, ("CE3a_direct_fp16_cast", "CE3_rna_drift_overflow")):
        if cases[key]["expected_ane_status"] != rows[case]["expected_status"]:
            bad.append(f"{case} vs #219")
    skip = rows["CE2_watchdog_hang_zero_dot"]
    for c in ("probe_dev", "ane_y0", "ane_y0_f16_hex", "gpu_y0", "cpu_y0", "abs_err_vs_real"):
        if skip[c] != "SKIPPED":
            bad.append(f"CE2.{c}")
    for c in ("ane_ops", "cpu_ops", "ane0_dcs_rd_mib", "status_match"):
        if skip[c] != "":
            bad.append(f"CE2.{c}")
    ce2 = cases["CE2_watchdog_hang_zero_dot"]
    if exact_dot(ce2["w_prefix"], ce2["x_prefix"]) != 0.0 or skip["exact_real_dot"] != "0.0":
        bad.append("CE2 dot")
    return bad


def check_tiles(root: Path, m: dict[str, Any]) -> list[str]:
    bad = []
    rows = read_csv(root, TILE_CSV)
    raw = {(r["tile"], r["bits"], r["lowering"]): r for r in read_csv(root, RAW_CSV)}
    traps = [r for r in rows if r["lowering"].startswith("loweringA_")]
    live = [r for r in rows if not r["lowering"].startswith("loweringA_")]
    if len(traps) != 2 or len(live) != 20 or len(raw) != 20 or len({(r["tile"], r["bits"], r["lowering"]) for r in live}) != 20:
        return ["row list"]
    for r in rows:
        v = r["lowering"][8]
        mt = m["tiles"][(r["tile"], r["bits"], "B" if v == "A" else v)]
        tag = f"{r['tile']}.{r['bits']}.{v}"
        want = {"codebook": mt["book"], "wire_sha256_ok": str(mt["wire_ok"]), "u32_le_parity_ok": str(mt["u32_ok"]), "ane_finite": "True"}
        if not (mt["wire_ok"] and mt["u32_ok"]):
            bad.append(f"{tag} wire")
        if v == "A":
            want.update(probe_conv_dev="CPU", ane_ops="5", cpu_ops="1")
            want.update({c: "" for c in ("max_abs_err_vs_fp32_ref", "rmse_vs_fp32_ref", "cos_vs_fp32_ref", "max_abs_err_vs_q15_16_sim", "ane_vs_cpu_max_err")})
        else:
            q = raw[(r["tile"], r["bits"], r["lowering"])]
            ane = list(struct.unpack("<64e", bytes.fromhex(q["ane_f16_le_hex"])))
            cpu = list(struct.unpack("<64e", bytes.fromhex(q["cpu_f16_le_hex"])))
            if ane != mt["ane"]:
                bad.append(f"{tag} raw ANE bits vs model")
            if cpu != mt["cpu"]:
                bad.append(f"{tag} raw CPU bits vs model")
            ref = mt["ref"]
            if max(abs(a - b) for a, b in zip(ref, mt["exact_ref"])) > 1e-6:
                bad.append(f"{tag} #219 reference")
            err = [a - b for a, b in zip(ane, ref)]
            norm = math.sqrt(math.fsum(a * a for a in ane) * math.fsum(b * b for b in ref))
            want.update(
                probe_conv_dev="ANE",
                ane_ops="12" if v == "B" else "10",
                cpu_ops="0",
                max_abs_err_vs_fp32_ref=str(round(max(map(abs, err)), 6)),
                rmse_vs_fp32_ref=str(round(math.sqrt(math.fsum(e * e for e in err) / 64.0), 6)),
                cos_vs_fp32_ref=str(round(math.fsum(a * b for a, b in zip(ane, ref)) / norm, 6)),
                max_abs_err_vs_q15_16_sim=str(round(max(abs(a - b) for a, b in zip(ane, mt["sim"])), 6)) if mt["sim"] else "",
                ane_vs_cpu_max_err=str(round(max(abs(a - b) for a, b in zip(ane, cpu)), 6)),
            )
        bad += [f"{tag}.{c}" for c, x in want.items() if r[c] != x]
        if not 8.0 <= float(r["ane0_dcs_rd_mib"]) < 8.2:
            bad.append(f"{tag}.ane0_dcs_rd_mib")
    blobs = read_csv(root, BLOB_CSV)
    if len(blobs) != 22:
        bad.append("blob rows")
    for b in blobs:
        whole = b["lowering"].startswith("loweringA_")
        size = m["tiles"][(b["tile"], b["bits"], "B")]["bytes"] // (1 if whole else 2)
        first, second = int(b["blob_offset_0"]), b["blob_offset_1"]
        if int(b["packed_run_bytes"]) != size or first < 0 or (second != "") == whole or (second and int(second) < first + size):
            bad.append(f"blob {b['tile']}.{b['bits']}.{b['lowering']}")
    return bad


L6_MODEL_TAGS = [f"l6_{f}_{r}_{a}" for r in ("r1", "r2") for f in ("fp16", "lut4") for a in ("uncured", "alpha0x3ad1", "2ch_peel") if (r, a) != ("r2", "uncured")]


def check_l6(root: Path) -> list[str]:
    bad = []
    rows = {r["tag"]: r for r in read_csv(root, L6_CSV)}
    model = json.loads((root / MODEL_JSON).read_text(encoding="utf-8"))
    arms = {a["tag"]: a for a in model["arms"]}
    anchored = {"l6_r1276_aligned160_uncured": 160.0, "l6_r1276_aligned160_alpha0x3ad1": 160.0, "l6_r1276_aligned24_2ch_zeroed": 24.0}
    if set(rows) != set(anchored) | set(L6_MODEL_TAGS) or len(arms) != 18:
        return ["arm list"]
    shas = {r["tag"]: r for r in read_csv(root, SHA_CSV)}
    if set(shas) != set(L6_MODEL_TAGS) or any(r["f16_values"] != "3072" or not re.fullmatch(r"[0-9a-f]{64}", r["ane_output_sha256"]) for r in shas.values()):
        bad.append("raw output hashes")
    alpha = 0.85205078125
    for tag, r in rows.items():
        amp = anchored.get(tag, 160.0)
        if tag.endswith("2ch_peel"):
            amp = 24.0 if "_r1_" in tag else 0.06
        amp *= alpha if "alpha" in tag else 1.0
        for col, l1 in (("s_l1_worst_row1276", model["worst_row_l1"]), ("s_l1_med_row", model["median_row_l1"])):
            if abs(float(r[col]) - l1 * amp) > 0.0051:
                bad.append(f"{tag}.{col}")
        ops = "6" if tag in anchored else ("3" if tag.startswith("l6_lut4") and "alpha" in tag else "1")
        if r["ane_ops"] != ops or r["cpu_ops"] != "0":
            bad.append(f"{tag}.ops")
        lo, hi = (9.9, 10.0) if tag in anchored else ((72.3, 72.5) if tag.startswith("l6_fp16") else (18.4, 18.5))
        if not lo <= float(r["ane0_dcs_rd_mib"]) <= hi:
            bad.append(f"{tag}.ane0_dcs_rd_mib")
        if tag in anchored:
            ref = model["worst_row_l1"] * amp
            if tag.endswith("zeroed"):
                ref = model["row1276_aligned_bulk24_two_channels_zero"]
            want = {"nonfinite_rows": "1", "worst_row1276_val": "+inf", "rmse_vs_fp64": "inf", "linf_vs_fp64": "inf", "cos_vs_fp64": "nan"}
            if ref < 32768.0:
                val = f16_away(ref)
                want = {"nonfinite_rows": "0", "worst_row1276_val": str(val), "cos_vs_fp64": ""}
                for col in ("rmse_vs_fp64", "linf_vs_fp64"):
                    if abs(float(r[col]) - abs(val - ref)) > 0.0001:
                        bad.append(f"{tag}.{col}")
        else:
            a = arms[tag]
            if a["live_output_bit_exact"] is not True:
                bad.append(f"{tag} not bit exact in the CPU model")
            want = {"nonfinite_rows": "0", "cos_vs_fp64": "1.0"}
            want.update({c: str(a[c]) for c in ("rmse_vs_fp64", "linf_vs_fp64")})
            want["worst_row1276_val"] = str(a["row1276_val"])
        bad += [f"{tag}.{c}" for c, v in want.items() if r[c] != v]
    if sum(a["live_output_bit_exact"] is None for a in arms.values()) != 8:
        bad.append("arms without a live run")
    if model["smallbulk_max_abs_x"] >= 0.06:
        bad.append("smallbulk bound")
    return bad


# ---------------------------------------------------------------- README
def readme_lines(root: Path, m: dict[str, Any]) -> dict[str, str]:
    ce = {r["case_id"]: r for r in read_csv(root, CE_CSV)}
    l6 = {r["tag"]: r for r in read_csv(root, L6_CSV)}
    tiles = [r for r in read_csv(root, TILE_CSV)]
    live = [r for r in tiles if r["lowering"][8] != "A"]
    model = json.loads((root / MODEL_JSON).read_text(encoding="utf-8"))
    arms = {a["tag"]: a for a in model["arms"]}
    out: dict[str, str] = {}

    note = {
        "CE1_boundary_safe": "Exact match",
        "CE1_boundary_overflow": "The ANE overflows at `32768`, the FP16 GPU and CPU do not",
        "CE2_watchdog_hang_zero_dot": "Not run, on any device",
        "CE3a_direct_fp16_cast": "`fp16(512 - 2^-17)` is `512.0`, so this repeats `CE1`",
        "CE3b_true_fp16_rna_drift_over": "Real sum `32768 - 2^-13`, 16 products round up and overflow",
        "CE3c_true_fp16_rna_drift_safe": "15 such products leave `32768 - 2^-16`, which is finite",
        "CE4_prescale_cure_of_CE2": "`alpha = 0x37ff` makes `CE2` safe",
        "CE5_q219_amax160_uncured": "Exact sum `38448.4` overflows the ANE",
        "CE5_q219_amax160_global_alpha": "`alpha = 0x3ad1` lowers the exact sum to `32760.1`",
    }
    for name, r in ce.items():
        val = "`SKIPPED`" if r["ane_y0"] == "SKIPPED" else f"`{r['ane_y0']}` (`{r['ane_y0_f16_hex']}`)"
        out[f"ce_{name}"] = f"| `{name}` (`{r['K']}`) | `{r['expected_status']}` | {val} | `{r['gpu_y0']} / {r['cpu_y0']}` | {note[name]} |"

    ran = [r for r in ce.values() if r["ane_y0"] != "SKIPPED"]
    dcs = [float(r["ane0_dcs_rd_mib"]) for r in ran]
    ok = sum(r["status_match"] == "True" for r in ran)
    out["ce_count"] = (
        f"`{ok}` of `{len(ran)}` executed cases gave the expected status and `{len(ce) - len(ran)}` case was skipped. "
        f"Each executed probe ran on the ANE (`cpu_ops = 0`, `ANE0 DCS RD = {min(dcs):.2f}-{max(dcs):.2f} MiB` per iteration, most of it from a parallel 8 MiB anchor convolution)."
    )

    fmt = {"fp16": "FP16", "lut4": "`lut4_g64`"}
    names = {"uncured": "uncured", "alpha0x3ad1": "global alpha", "2ch_peel": "peel, spikes added in host FP64"}
    for tag in L6_MODEL_TAGS:
        _, f, reg, arm = tag.split("_", 3)
        r = l6[tag]
        out[f"l6_{tag}"] = (
            f"| {'bulk <= 24' if reg == 'r1' else 'small bulk'}, {fmt[f]} | {names[arm]} | live | `{r['ane_ops']}/{r['cpu_ops']}` | `{r['p50_us']}` | "
            f"`{r['rmse_vs_fp64']}` | `{r['linf_vs_fp64']}` | `{r['row0_early_zero_prods']}` |"
        )
    names = {"uncured": "uncured", "alpha_folded": "global alpha, folded into the table", "2ch_peel_fp16_add": "peel, spikes added in FP16"}
    for tag, a in arms.items():
        if a["live_output_bit_exact"] is None or tag.endswith("alpha_folded"):
            _, f, reg, arm = tag.split("_", 3)
            out[f"model_{tag}"] = f"| {'bulk <= 24' if reg == 'r1' else 'small bulk'}, {fmt[f]} | {names[arm]} | CPU model | n/a | n/a | `{a['rmse_vs_fp64']}` | `{a['linf_vs_fp64']}` | n/a |"

    e = {t: a["rmse_vs_fp64"] for t, a in arms.items()}

    def ratio(top: str, low: str) -> str:
        return f"{e[top] / e[low]:.2f}x"

    un = {k: l6[k]["worst_row1276_val"] for k in ("l6_r1276_aligned160_uncured", "l6_r1276_aligned160_alpha0x3ad1")}
    zero = l6["l6_r1276_aligned24_2ch_zeroed"]
    out["r1276"] = (
        f"- Row `{model['worst_row']}` has `w_l1 = {model['worst_row_l1']:.3f}`, so it can overflow once every input reaches `{32768 / model['worst_row_l1']:.2f}`. "
        f"With all inputs aligned at `160` the live ANE returned `{un['l6_r1276_aligned160_uncured']}` uncured and `{un['l6_r1276_aligned160_alpha0x3ad1']}` with `alpha = 0x3ad1`."
    )
    out["r1276_24"] = (
        f"- A third run drove the same row at amplitude `24` with channels `17` and `4093` set to zero. It returned `{zero['worst_row1276_val']}`. "
        f"This is not a peel, only a smaller input. With both spikes put back at `160` the exact sum is `{model['row1276_aligned_bulk24_two_channels_at_160']:.1f}`, which is also finite without any peel."
    )
    p50 = [f"`{l6[t]['p50_us']}`" for t in ("l6_r1276_aligned160_uncured", "l6_r1276_aligned160_alpha0x3ad1", "l6_r1276_aligned24_2ch_zeroed")]
    out["r1276_p50"] = f"- The p50 latencies of these three anchored probes were {p50[0]}, {p50[1]} and {p50[2]} us."
    out["peel_live"] = (
        f"- **Against uncured, live:** the gain on bulk <= 24 is only `{ratio('l6_fp16_r1_uncured', 'l6_fp16_r1_2ch_peel')}` (FP16) and `{ratio('l6_lut4_r1_uncured', 'l6_lut4_r1_2ch_peel')}` (`lut4`)."
    )
    out["peel_small"] = (
        f"- **Against uncured, small bulk:** the CPU model gives `{ratio('l6_fp16_r2_uncured', 'l6_fp16_r2_2ch_peel')}` (FP16) and `{ratio('l6_lut4_r2_uncured', 'l6_lut4_r2_2ch_peel')}` (`lut4`)."
    )
    out["peel_alpha"] = (
        f"- **Against global alpha, live:** `{ratio('l6_fp16_r1_alpha0x3ad1', 'l6_fp16_r1_2ch_peel')}` and `{ratio('l6_fp16_r2_alpha0x3ad1', 'l6_fp16_r2_2ch_peel')}` (FP16), "
        f"`{ratio('l6_lut4_r1_alpha0x3ad1', 'l6_lut4_r1_2ch_peel')}` and `{ratio('l6_lut4_r2_alpha0x3ad1', 'l6_lut4_r2_2ch_peel')}` (`lut4`). "
        "The `lut4` baseline is handicapped: it applies alpha with two extra FP16 multiplies at run time."
    )
    out["peel_fair"] = (
        f"- **Against alpha folded into the `lut4` table:** the CPU model lowers those two ratios to `{ratio('l6_lut4_r1_alpha_folded', 'l6_lut4_r1_2ch_peel')}` and `{ratio('l6_lut4_r2_alpha_folded', 'l6_lut4_r2_2ch_peel')}`."
    )
    worse = [100.0 * (e[f"l6_{f}_{r}_2ch_peel_fp16_add"] / e[f"l6_{f}_{r}_uncured"] - 1.0) for f in ("fp16", "lut4") for r in ("r1", "r2")]
    out["peel_fp16"] = (
        f"- **With the spike part also in FP16:** peeling is worse than doing nothing. Modelled RMSE is `{min(worse):.0f}%-{max(worse):.0f}%` higher than uncured in all `{len(worse)}` cases."
    )
    out["model_exact"] = (
        f"`src/model_l6_cpu.py` reproduces the saved ANE outputs bit for bit on `{sum(a['live_output_bit_exact'] is True for a in arms.values())}` of "
        f"`{sum(a['live_output_bit_exact'] is not None for a in arms.values())}` full-matrix arms (`3,072` outputs each). It also supplies the `CPU model` rows, which were never run on the ANE."
    )
    d6 = {f: [float(r["ane0_dcs_rd_mib"]) for t, r in l6.items() if t.startswith(f)] for f in ("l6_fp16", "l6_lut4", "l6_r1276")}
    out["l6_dcs"] = (
        f"`ANE0 DCS RD` per iteration was `{min(d6['l6_fp16']):.2f}-{max(d6['l6_fp16']):.2f} MiB` for FP16, `{min(d6['l6_lut4']):.2f}-{max(d6['l6_lut4']):.2f} MiB` for `lut4` "
        f"and `{min(d6['l6_r1276']):.2f}-{max(d6['l6_r1276']):.2f} MiB` for the row `1276` probes."
    )

    def span(col: str) -> str:
        v = [float(r[col]) for r in live if r[col]]
        return f"{min(v):.6f}-{max(v):.6f}"

    td = [float(r["ane0_dcs_rd_mib"]) for r in live]
    out["tiles_live"] = (
        f"- **Split-K runs on the ANE:** `{len(live)}` of `{len(live)}` runs had `cpu_ops = 0` and `ANE0 DCS RD = {min(td):.2f}-{max(td):.2f} MiB` per iteration. "
        "Lowering B uses shared codebooks plus a post-scale (`12/0` ops). Lowering C folds the scales into per-row tables (`10/0` ops)."
    )
    out["tiles_err"] = (
        f"- **Error:** `max_abs_err = {span('max_abs_err_vs_fp32_ref')}` against the FP32 reference in the vector file, `{span('max_abs_err_vs_q15_16_sim')}` against its Q15.16 simulator (`LUT4` only) "
        f"and `{span('ane_vs_cpu_max_err')}` against Core ML on the CPU. Cosine rounds to `1.000000`."
    )
    return out


def check_readme(root: Path, m: dict[str, Any]) -> list[str]:
    have = (root / "README.md").read_text(encoding="utf-8").splitlines()
    return [k for k, v in readme_lines(root, m).items() if have.count(v) != 1]


# ---------------------------------------------------------------- files
def files_of(root: Path) -> list[str]:
    rel = [p.relative_to(root).as_posix() for p in sorted(root.rglob("*")) if p.is_file()]
    return [r for r in rel if not r.startswith(("bin/", "models/")) and r != "SHA256SUMS" and "__pycache__" not in r]


def check_hygiene(root: Path) -> list[str]:
    host = re.compile("/" + "Users" + "/|/" + "home" + "/[a-zA-Z0-9_.-]+/")
    bad = []
    for rel in files_of(root):
        raw = (root / rel).read_bytes()
        txt = raw.decode("utf-8", errors="replace")
        if b"\r" in raw:
            bad.append(f"{rel}: CR")
        if host.search(txt):
            bad.append(f"{rel}: host path")
        if rel.endswith(".py") and re.search(r"(?m)^\s*assert\b", txt):
            bad.append(f"{rel}: bare assert")
    return bad


def seal(root: Path) -> str:
    return "".join(f"{hashlib.sha256((root / r).read_bytes()).hexdigest()}  {r}\n" for r in files_of(root))


def run_checks(root: Path) -> dict[str, list[str]]:
    raw = (root / "data" / "ane_q15_16_and_lut_vectors.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != VECTORS_SHA256:
        return {"vectors_sha256": ["not the pinned #219 file"]}
    m = model_of(raw)
    jobs: list[tuple[str, Callable[[], list[str]]]] = [
        ("ce_rows_recomputed_from_vectors", lambda: check_ce(root, m)),
        ("tile_rows_recomputed_from_raw_outputs", lambda: check_tiles(root, m)),
        ("l6_rows_match_cpu_model", lambda: check_l6(root)),
        ("readme_lines_rendered_from_data", lambda: check_readme(root, m)),
        ("hygiene", lambda: check_hygiene(root)),
        ("sha256sums_complete", lambda: [] if (root / "SHA256SUMS").read_text(encoding="utf-8") == seal(root) else ["SHA256SUMS"]),
    ]
    res: dict[str, list[str]] = {"vectors_sha256": []}
    for name, fn in jobs:
        try:
            res[name] = fn()
        except (KeyError, ValueError, IndexError, ArithmeticError, OSError, struct.error) as exc:
            res[name] = [f"{type(exc).__name__}: {exc}"]
    return res


# ---------------------------------------------------------------- fault test
def set_cell(rel: str, key: str, col: str, val: str) -> Callable[[Path], None]:
    """Set one column on every row whose joined cells contain `key`."""

    def go(root: Path) -> None:
        rows = read_csv(root, rel)
        hit = [r for r in rows if key in ",".join(r.values())]
        if not hit or all(r[col] == val for r in hit):
            raise RuntimeError(f"fault case changes nothing: {rel} {key} {col}")
        for r in hit:
            r[col] = val
        with (root / rel).open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    return go


def swap(rel: str, old: str, new: str) -> Callable[[Path], None]:
    def go(root: Path) -> None:
        txt = (root / rel).read_text(encoding="utf-8")
        if old not in txt:
            raise RuntimeError(f"fault case text missing: {rel} {old}")
        (root / rel).write_text(txt.replace(old, new, 1), encoding="utf-8")

    return go


FAULTS: list[tuple[str, Callable[[Path], None]]] = [
    ("review: CE5 cured output 1.0", set_cell(CE_CSV, "CE5_q219_amax160_global_alpha", "ane_y0", "1.0")),
    ("review: CE3 exact sums 0", set_cell(CE_CSV, "CE3", "exact_real_dot", "0")),
    ("review: peel RMSE 1e-6", set_cell(L6_CSV, "2ch_peel", "rmse_vs_fp64", "1e-06")),
    ("review: peel S_l1 999999", set_cell(L6_CSV, "2ch_peel", "s_l1_worst_row1276", "999999")),
    ("review: every L6 p50 1", set_cell(L6_CSV, "l6_", "p50_us", "1")),
    ("review: tile error vs sim 999", set_cell(TILE_CSV, "splitK", "max_abs_err_vs_q15_16_sim", "999")),
    ("review: tile error vs CPU 999", set_cell(TILE_CSV, "splitK", "ane_vs_cpu_max_err", "999")),
    ("review: CE2 outputs invented", set_cell(CE_CSV, "CE2_watchdog", "gpu_y0", "0.0")),
    ("review: CE2 status claimed", set_cell(CE_CSV, "CE2_watchdog", "status_match", "True")),
    ("CE hex differs from value", set_cell(CE_CSV, "CE1_boundary_safe", "ane_y0_f16_hex", "0x77fe")),
    ("CE GPU value", set_cell(CE_CSV, "CE5_q219_amax160_uncured", "gpu_y0", "21088.0")),
    ("CE CPU value", set_cell(CE_CSV, "CE5_q219_amax160_global_alpha", "cpu_y0", "32768.0")),
    ("CE absolute error", set_cell(CE_CSV, "CE3c", "abs_err_vs_real", "0.0")),
    ("CE status", set_cell(CE_CSV, "CE3b", "observed_ane_status", "FINITE")),
    ("CE placement", set_cell(CE_CSV, "CE4", "probe_dev", "CPU")),
    ("CE anchor bytes", set_cell(CE_CSV, "CE4", "ane0_dcs_rd_mib", "0.1")),
    ("L6 cos on one scalar", set_cell(L6_CSV, "aligned24", "cos_vs_fp64", "1.0")),
    ("L6 Linf", set_cell(L6_CSV, "l6_lut4_r2_2ch_peel", "linf_vs_fp64", "0.001")),
    ("L6 row 1276 value", set_cell(L6_CSV, "aligned24", "worst_row1276_val", "10472.0")),
    ("L6 overflow hidden", set_cell(L6_CSV, "aligned160_uncured", "nonfinite_rows", "0")),
    ("L6 early-zero count", set_cell(L6_CSV, "l6_fp16_r2_2ch_peel", "row0_early_zero_prods", "1")),
    ("L6 CPU fallback", set_cell(L6_CSV, "l6_lut4_r1_uncured", "cpu_ops", "1")),
    ("model arm RMSE", swap(MODEL_JSON, '"rmse_vs_fp64": 0.003719', '"rmse_vs_fp64": 0.009719')),
    ("model bit-exact flag", swap(MODEL_JSON, '"live_output_bit_exact": true', '"live_output_bit_exact": false')),
    ("raw output hash dropped", set_cell(SHA_CSV, "l6_fp16_r1_uncured", "ane_output_sha256", "")),
    ("raw ANE bits", set_cell(RAW_CSV, "uniform_null_control,4,loweringB", "ane_f16_le_hex", "00" * 128)),
    ("raw CPU bits", set_cell(RAW_CSV, "uniform_null_control,2,loweringC", "cpu_f16_le_hex", "00" * 128)),
    ("tile RMSE", set_cell(TILE_CSV, "uniform_null_control,2,loweringC", "rmse_vs_fp32_ref", "0.00001")),
    ("trap placement", set_cell(TILE_CSV, "loweringA_coreml", "probe_conv_dev", "ANE")),
    ("blob bytes not found", set_cell(BLOB_CSV, "loweringA_coreml", "blob_offset_0", "-1")),
    ("README ratio", swap("README.md", "1.10x", "4.10x")),
    ("README table cell", swap("README.md", "`17808.0 / 17808.0`", "`17809.0 / 17808.0`")),
    ("vector file", swap("data/ane_q15_16_and_lut_vectors.json", "511.75", "511.50")),
]


def fault_test() -> int:
    missed = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (name, fn) in enumerate(FAULTS):
            root = Path(tmp) / str(i)
            shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns("bin", "models", "__pycache__"))
            fn(root)
            (root / "SHA256SUMS").write_text(seal(root), encoding="utf-8")
            if not any(run_checks(root).values()):
                missed.append(name)
            shutil.rmtree(root)
    print(f"fault cases caught: {len(FAULTS) - len(missed)}/{len(FAULTS)}")
    for name in missed:
        print(f"MISSED: {name}")
    return 1 if missed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline verifier for the quant#219 live ANE bridge")
    ap.add_argument("--fault-test", action="store_true")
    args = ap.parse_args(argv)
    if args.fault_test:
        return fault_test()
    res = run_checks(ROOT)
    failed = {k: v[:8] for k, v in res.items() if v}
    print(json.dumps({"suite": "quant219_live_m1max_ane_bridge", "checks": sorted(res), "failed": failed}, indent=2, sort_keys=True))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
