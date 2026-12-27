"""Offline verifier for the ANE SphereMap and three-engine study. Standard library only.

Each result file is checked in one of three ways:
  recomputed    CSVs derived from the raw JSON receipts, the 52-layer projection, pipeline
                ratios, energy per pass, TFLOPS, bits per weight, RMSE.
  cross-checked SNR against MSE through the shared signal power of each layer.
  shown         every number on the README is rendered from the data and must match exactly.

Measured latencies, powers and KL values have no offline source. An edit to one of them is
caught only where another column or the README depends on it.

`--fault-test` edits copies of the folder, reseals SHA256SUMS and expects a failure.
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
CAPS = "data/hw_caps_lut_topologies.json"
SCAN = "data/dory_all23_mlp_outlier_profile.csv"
WEIGHTS = "data/exp_a_dory_quant_weights.csv"
BLOCKS = "data/exp_a_dory_quant_blocks_kl.csv"
STRESS = "data/exp_a_l10_outlier_stress.csv"
RESCUE = "data/exp_a_l10_w8_rescue.json"
BENCH = "data/exp_a_dory_ane_silicon_bench.csv"
LOOP = "data/exp_b_dory_3zone_loop_split"
PROJ = "data/exp_b_dory_52L_projection.csv"
BRAID = "data/exp_c_3engine_braid"
W8 = "arm4_l10_w8_int8_perch_ane_rescue"
UP, DOWN = (12288, 3072), (3072, 12288)
EVAL_LAYERS = ["1", "3", "10", "13", "15", "24", "36", "38", "45", "51"]
MLP_FLOPS = 4 * 12288 * 3072


def read_csv(root: Path, rel: str) -> list[dict[str, str]]:
    with (root / rel).open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def read_json(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def near(a: float, b: float, rel: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


def mean(v: list[float]) -> float:
    return math.fsum(v) / len(v)


# ---------------------------------------------------------------- exact identities
def check_identities(root: Path) -> list[str]:
    bad = []
    h = [[1]]
    while len(h) < 64:
        h = [r + r for r in h] + [r + [-v for v in r] for r in h]
    for i in range(64):
        for j in range(64):
            if sum(h[k][i] * h[k][j] for k in range(64)) != (64 if i == j else 0):
                bad.append("H_64 orthogonality")
    w = [[Fraction(3, 2), Fraction(-5, 4)], [Fraction(7, 8), Fraction(11, 4)]]
    dr, dc, fl = [Fraction(2), Fraction(3, 2)], [Fraction(5, 4), Fraction(7, 3)], [Fraction(13, 5), Fraction(17, 11)]
    for i in range(2):
        for j in range(2):
            if w[i][j] * fl[j] / (dr[i] * dc[j] * fl[j]) != w[i][j] / (dr[i] * dc[j]):
                bad.append("flow gauge")
    return bad


# ---------------------------------------------------------------- experiment A
def signal_spread(rows: list[dict[str, str]], key: Callable[[dict[str, str]], str], mse: str, snr: str) -> tuple[dict[str, float], list[str]]:
    """MSE times SNR is the signal power, which every arm of one layer shares."""
    power: dict[str, list[float]] = {}
    for r in rows:
        power.setdefault(key(r), []).append(float(r[mse]) * 10.0 ** (float(r[snr]) / 10.0))
    bad = [f"{k}: {mse} vs {snr}" for k, v in power.items() if min(v) <= 0 or max(v) / min(v) > 1.0001]
    return {k: mean(v) for k, v in power.items()}, bad


def bits_per_weight(arm: str, m: int, n: int) -> float:
    if arm.startswith("arm3"):
        return 4.25
    bits = 2 if "lut2" in arm else 4
    per_tensor = arm.startswith(("arm2c", "arm2d", "arm2g"))
    table = (1 if per_tensor else m // 64) * (1 << bits)
    scales = m + n if "spheremap" in arm else 0
    return float(bits + Fraction(16 * (table + scales), m * n))


def check_accuracy(root: Path) -> list[str]:
    w, b, scan = read_csv(root, WEIGHTS), read_csv(root, BLOCKS), read_csv(root, SCAN)
    power, bad = signal_spread(w, lambda r: r["layer"] + r["proj"], "mse", "snr_db")
    if len(w) != 208 or len({(r["layer"], r["proj"], r["arm"]) for r in w}) != 208:
        bad.append("weight rows")
    if len(b) != 100 or len({(r["layer"], r["arm"]) for r in b}) != 100:
        bad.append("block rows")
    if len(scan) != 46 or any(int(r["rows"]) * int(r["cols"]) != 12288 * 3072 for r in scan):
        bad.append("scan rows")
    for r in scan:
        k = r["layer"] + r["proj"]
        if k in power and not near(power[k], float(r["w_rms"]) ** 2, 1e-4):
            bad.append(f"{k}: weight power differs between files")
    for r in w:
        if not near(float(r["rmse"]) ** 2, float(r["mse"]), 2e-6):
            bad.append(f"{r['arm']} L{r['layer']} rmse")
        if abs(float(r["bpw_exact"]) - bits_per_weight(r["arm"], *(UP if r["proj"] == "up_proj" else DOWN))) > 6e-6:
            bad.append(f"{r['arm']} L{r['layer']} {r['proj']} bpw")
    bad += signal_spread(b, lambda r: "L" + r["layer"], "act_mse", "act_snr_db")[1]
    for r in b:
        kl, top, top1 = float(r["logit_kl_mean"]), float(r["logit_kl_max"]), float(r["top1_agree"]) * 128
        if not 0 < kl <= top or abs(top1 - round(top1)) > 0.002 or not 0 <= float(r["act_cos_sim"]) <= 1:
            bad.append(f"{r['arm']} L{r['layer']} KL, top-1 or cosine range")
    # relu2 is clipped to 180^2 and scaled by 1/16 before down_proj on the ANE
    for r in scan:
        if r["proj"] == "down_proj" and Fraction(180 * 180, 16) * Fraction(r["w_abs_max"]) >= 32768:
            bad.append(f"L{r['layer']} largest product reaches 32768")
    return bad


def check_stress(root: Path) -> list[str]:
    s, rec = read_csv(root, STRESS), read_json(root, RESCUE)
    bad = signal_spread(s, lambda r: "spike", "spike_act_mse", "spike_act_snr_db")[1]
    w = {r["arm"]: r for r in read_csv(root, WEIGHTS) if r["layer"] == "10" and r["proj"] == "down_proj"}
    if len(s) != 11 or {r["spike_col"] for r in s} != {"3072"}:
        bad.append("stress rows")
    for r in s:
        if r["arm"] == W8:
            bad += [f"rescue {c}" for c in r if r[c] != str(rec[c])]
        elif (r["weight_snr_db"], r["bpw_exact"]) != (w[r["arm"]]["snr_db"], w[r["arm"]]["bpw_exact"]):
            bad.append(f"stress {r['arm']} differs from the weight file")
    if rec["ane_ops"] != 1 or rec["cpu_ops"] != 0:
        bad.append("rescue placement")
    return bad


def check_bench(root: Path) -> list[str]:
    bad = []
    rows = read_csv(root, BENCH)
    if len(rows) != 13:
        bad.append("bench rows")
    for r in rows:
        us, soc, sys_w = float(r["mean_us"]), float(r["smc_psvr_w"]), float(r["smc_pstr_w"])
        want = {
            "tflops": MLP_FLOPS * int(r["seq_len"]) / us / 1e6,
            "soc_mj_per_pass": soc * us / 1e3,
            "sys_mj_per_pass": sys_w * us / 1e3,
            "passes_per_soc_joule": 1e6 / (soc * us),
        }
        bad += [f"{r['model']}.{c}" for c, v in want.items() if not near(float(r[c]), v, 2e-3)]
        if not 0.8 < float(r["p50_us"]) / us < 1.05:
            bad.append(f"{r['model']} median vs mean")
        cpu_only = r["arm"].startswith("arm3")
        if (int(r["ane_ops"]) > 0) == cpu_only or (int(r["cpu_ops"]) > 0) != cpu_only or r["gpu_ops"] != "0":
            bad.append(f"{r['model']} placement")
        if cpu_only and r["v022_silicon_cos_sim"]:
            bad.append("CPU row reports an ANE cosine")
        if r["v022_silicon_cos_sim"] and not (r["v022_silicon_finite"] == "True" and 0.99 < float(r["v022_silicon_cos_sim"]) <= 1.0):
            bad.append(f"{r['model']} cosine")
        if not cpu_only and not near(float(r["ane0_dcs_rd_mib"]), float(r["wbin_mib"]), 0.03):
            bad.append(f"{r['model']} DRAM read vs weight size")
    return bad


def check_caps(root: Path) -> list[str]:
    rows = {r["variant"]: r for r in read_json(root, CAPS)}
    size = {"lut4_g64_out": 18.0, "lut4_per_tensor_spheremap_h64": 18.0, "lut3_g64_out": 18.0, "lut2_g64_out": 9.0, "lut4_per_out_ch": 18.0}
    bad = [] if len(rows) == 8 else ["caps rows"]
    for v, r in rows.items():
        native = v in size
        if (r["counts"]["ANE"] > 0) != native or (r["counts"]["CPU"] > 0) == native or r["counts"]["GPU"]:
            bad.append(f"{v} placement")
        if native and not size[v] < r["ane0_dcs_rd_mib"] < size[v] * 1.1:
            bad.append(f"{v} DRAM read")
        if not native and r["ane0_dcs_rd_mib"] > 0.1:
            bad.append(f"{v} reads weights on the ANE")
    return bad


# ---------------------------------------------------------------- experiment B
STRATEGIES = [
    ("1_all_metal_fp16", "metal_fp16_1L_r1_cold", "metal_fp16_1L_r4_loop"),
    ("2_all_metal_lut4_spill", "metal_lut4_g64_1L_r1_cold", "metal_lut4_g64_2L_r4_loop_spill"),
    ("3_all_metal_lut4_hypothetical_slc", "metal_lut4_g64_1L_r1_cold", "metal_lut4_g64_1L_r4_loop_slc"),
    ("4_all_ane_lut4", "ane_lut4_g64_1L_r1", "ane_lut4_g64_1L_r4_loop"),
    ("5_hybrid_lut4_spill", "ane_lut4_g64_1L_r1", "metal_lut4_g64_2L_r4_loop_spill"),
    ("6_hybrid_lut4_hypothetical_slc", "ane_lut4_g64_1L_r1", "metal_lut4_g64_1L_r4_loop_slc"),
    ("7_all_ane_lut2", "ane_lut2_g64_1L_r1", "ane_lut2_g64_1L_r4_loop"),
    ("8_hybrid_lut2_spill", "ane_lut2_g64_1L_r1", "metal_lut2_g64_4L_r4_loop_spill"),
    ("9_hybrid_lut2_hypothetical_slc", "ane_lut2_g64_1L_r1", "metal_lut2_g64_2L_r4_loop_slc"),
]


def check_loop(root: Path) -> list[str]:
    bad = []
    rows = read_csv(root, LOOP + ".csv")
    arms = {a["arm"]: a for a in read_json(root, LOOP + ".json")["arms"]}
    if len(rows) != 14 or {r["arm"] for r in rows} != set(arms):
        return ["loop rows"]
    for r in rows:
        a = dict(arms[r["arm"]])
        ane = a["engine"] == "ANE_H13_16c"
        a["dcs_rd_mib_per_pass"] = a["ane0_dcs_rd_mib_per_pass" if ane else "gfx_dcs_rd_mib_per_pass"]
        a["slc_hit_rate_dcs"] = a.get("ane0_dcs_slc_hit_rate" if ane else "gfx_dcs_slc_hit_rate")
        for c, v in r.items():
            raw = a.get(c)
            if isinstance(raw, float) or (isinstance(raw, int) and not isinstance(raw, bool)):
                digits = len(v.split(".")[1]) if "." in v and "e" not in v else 0
                same = near(float(v), raw, 6e-4) if "e" in v else abs(float(v) - raw) <= 0.51 * 10.0**-digits
            else:
                same = v == ("" if raw is None else str(raw))
            if not same:
                bad.append(f"{r['arm']}.{c} vs JSON")
        size, us, loops = a["working_set_mib"] / a["layers_per_block"], a["us_per_layer_pass"], a["loops_r"]
        if not near(size, 72 * 2 * a["bits"] / 16, 0.001):
            bad.append(f"{r['arm']} layer size")
        if not near(a["us_per_looped_block"], us * loops * a["layers_per_block"], 1e-6):
            bad.append(f"{r['arm']} block time")
        if not near(a["effective_bw_gb_s"], size * 1048576 / us / 1e3, 1e-3):
            bad.append(f"{r['arm']} bandwidth")
        if not near(a["dcs_x_pass_w"], a["dcs_rd_mib_per_pass"] / size, 1e-3) or not near(a["dcs_x_unique_w"], a["dcs_x_pass_w"] * loops, 1e-6):
            bad.append(f"{r['arm']} DRAM ratio")
        if not ane and a["gpuph_p6_locked"] is not True:
            bad.append(f"{r['arm']} GPU clock")
    proj = read_csv(root, PROJ)
    if [(p["strategy"], p["nonloop_13L_arm"], p["loop4_10L_arm"]) for p in proj] != STRATEGIES:
        return bad + ["projection rows"]
    for p, (_, first, loop) in zip(proj, STRATEGIES):
        def cost(arm: str) -> tuple[float, float, float]:
            a = arms[arm]
            ane = a["engine"] == "ANE_H13_16c"
            mj = a["smc_psvr_w_after"] * a["us_per_layer_pass"] / 1e3 if ane else a["gpu_mj_per_layer_pass"]
            return a["us_per_layer_pass"] / 1e3, a["ane0_dcs_rd_mib_per_pass" if ane else "gfx_dcs_rd_mib_per_pass"], mj

        (t1, d1, e1), (t2, d2, e2) = cost(first), cost(loop)
        ms, mj = 13 * t1 + 40 * t2, 13 * e1 + 40 * e2
        want = [
            ("nonloop_13L_ms", 13 * t1, 3),
            ("loop4_40pass_ms", 40 * t2, 3),
            ("total_53pass_ms", ms, 3),
            ("mlp_tok_per_s", 1000 / ms, 2),
            ("total_dram_rd_mib_per_tok", 13 * d1 + 40 * d2, 2),
            ("est_mlp_mj_per_tok", mj, 2),
            ("est_mlp_tok_per_joule", 1000 / mj, 2),
        ]
        bad += [f"{p['strategy']}.{c}" for c, v, n in want if float(p[c]) != round(v, n)]
    return bad


# ---------------------------------------------------------------- experiment C
def check_braid(root: Path) -> list[str]:
    bad = []
    d = read_json(root, BRAID + ".json")
    rows = read_csv(root, BRAID + ".csv")
    arms = {a["arm"]: a for a in d["arms"]}
    if len(rows) != 9 or {r["arm"] for r in rows} != set(arms):
        return ["braid rows"]
    for r in rows:
        a = arms[r["arm"]]
        for c, v in r.items():
            if v != str(round(a[c], 4) if isinstance(a[c], float) else a[c]):
                bad.append(f"{r['arm']}.{c} vs JSON")
        if not near(a["combined_tflops"], a["ane_tflops"] + a["gpu_tflops"] + a["amx_tflops"], 1e-9):
            bad.append(f"{r['arm']} TFLOPS sum")
        seq = 1 if a["regime"] == "decode" else d["ane_prefill_seq_len"]
        if not near(a["ane_tflops"], a["ane_ips"] * MLP_FLOPS * seq / 1e12, 1e-6) and a["ane_ips"]:
            bad.append(f"{r['arm']} ANE TFLOPS")
        if a["smc_psvr_w"] >= a["smc_pstr_w"]:
            bad.append(f"{r['arm']} SoC power above system power")
    p = d["pipeline_1to1"]
    stages = [p["serial_amx_ms"], p["serial_gpu_ms"], p["serial_ane_ms"]]
    if any(p[k] != 64 for k in ("n_layers_matched", "amx_layers_done", "gpu_layers_done", "ane_layers_done")):
        bad.append("stage counts")
    if not near(p["serial_total_ms"], sum(stages), 0.002):
        bad.append("serial total vs stages")
    if not near(p["speedup_vs_serial"], p["serial_total_ms"] / p["braided_total_ms"], 1e-9):
        bad.append("serial over braided")
    if not near(p["non_bottleneck_hidden_pct"], 100 * (p["serial_total_ms"] - p["braided_total_ms"]) / (sum(stages) - max(stages)), 1e-6):
        bad.append("hidden percentage")
    a = d["wdcsd_audit"]
    if a["fp64_modeA_violations"] or a["fp64_modeB_violations"] or a["fp64_min_anchor_slack"] <= 0 or a["metal_gather_max_fp64_err"] > 1e-6:
        bad.append("WD-CSD audit")
    # Overlap cannot finish before the longest stage. If it does, the README must say so.
    if p["braided_total_ms"] < max(stages) and (root / "README.md").read_text(encoding="utf-8").count(README_FLAG) != 1:
        bad.append("braided run beats its longest serial stage and the README does not flag it")
    return bad


README_FLAG = "**This is not an overlap speedup.**"


# ---------------------------------------------------------------- README
def readme_lines(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    caps = {r["variant"]: r for r in read_json(root, CAPS)}
    base = caps["lut4_g64_out"]["p50_us"]
    notes = {
        "lut4_g64_out": "Runs on the ANE, {cut} less DRAM than FP16 (`72 MiB`)",
        "lut4_per_tensor_spheremap_h64": "Runs on the ANE (`dc -> H_64 -> lut4 -> dr`)",
        "lut3_g64_out": "Runs on the ANE, reads as much DRAM as 4-bit",
        "lut2_g64_out": "Runs on the ANE, {cut} less DRAM than FP16",
        "lut4_per_out_ch": "Runs on the ANE, {slow} the time of `lut4_g64_out`",
        "lut4_g64_in": "Falls back to the CPU, {slow} the time",
        "lut8_vec4_in": "Falls back to the CPU, {slow} the time",
        "int4_blk64_control": "Falls back to the CPU, {slow} the time",
    }
    for v, note in notes.items():
        r = caps[v]
        text = note.format(cut=f"`{72 / max(r['ane0_dcs_rd_mib'], 1e-9):.2f}x`", slow=f"`{r['p50_us'] / base:.1f}x`")
        c = r["counts"]
        out[f"caps_{v}"] = f"| `{v}` | `{c['ANE']} / {c['GPU']} / {c['CPU']}` | `{r['p50_us']:,.1f}` | `{r['ane0_dcs_rd_mib']:.2f}` | `{r['cpu_dcs_rd_mib']:.2f}` | {text} |"

    w, b, bench = read_csv(root, WEIGHTS), read_csv(root, BLOCKS), read_csv(root, BENCH)
    live = {r["arm"]: r for r in bench if r["layer"] == "1" and r["seq_len"] == "1"}

    def avg(rows: list[dict[str, str]], arm: str, col: str) -> float:
        return mean([float(r[col]) for r in rows if r["arm"] == arm])

    arms = list(dict.fromkeys(r["arm"] for r in w))
    for arm in arms:
        cells = [f"{avg(w, arm, 'snr_db'):.2f}"]
        if arm.startswith("arm2g"):
            cells += ["n/a"] * 5
        else:
            cells += [f"{avg(b, arm, 'act_snr_db'):.2f}", f"{avg(b, arm, 'logit_kl_mean'):.4f}", f"{100 * avg(b, arm, 'top1_agree'):.1f}%", f"{avg(b, arm, 'ppl_ratio'):.3f}"]
            r = live.get(arm)
            cells.append(f"{float(r['p50_us']):,.1f}" if r else "n/a")
        r = live.get(arm)
        cells += [f"{float(r['ane0_dcs_rd_mib']):.2f}" if r else "n/a", (r["v022_silicon_cos_sim"] or "n/a") if r else "n/a"]
        out[f"arm_{arm}"] = f"| `{arm}` | `{avg(w, arm, 'bpw_exact'):.3f}` | " + " | ".join(c if c == "n/a" else f"`{c}`" for c in cells) + " |"
    f16 = live["fp16_ref"]
    out["arm_fp16_ref"] = f"| `fp16_ref` | `16.000` | ref | ref | ref | ref | ref | `{float(f16['p50_us']):,.1f}` | `{float(f16['ane0_dcs_rd_mib']):.2f}` | `{f16['v022_silicon_cos_sim']}` |"

    plain, h64, guard, free, best = "arm1a_lut4_g64_out_lm", "arm2a_h64_lut4_g64_out", "arm2d_spheremap_guarded_dc4_lut4", "arm2c_spheremap_unguarded_lut4", "arm2e_spheremap_guarded_dc4_lut4g64"
    kl = {a: avg(b, a, "logit_kl_mean") for a in (plain, h64, guard, free, best)}
    snr = {a: avg(b, a, "act_snr_db") for a in (plain, h64, best)}
    per = {(r["layer"], r["arm"]): float(r["logit_kl_mean"]) for r in b}
    wins = sum(per[(l, best)] < per[(l, h64)] for l in EVAL_LAYERS)
    out["split_h64"] = f"- **`H_64` gives most of the gain:** plain `lut4` to `arm2a` raises activation SNR by `{snr[h64] - snr[plain]:.2f} dB` and lowers KL `{kl[plain] / kl[h64]:.2f}x`."
    out["split_sm"] = f"- **SphereMap adds a smaller step:** `arm2a` to `arm2e` adds `{snr[best] - snr[h64]:.2f} dB` and lowers KL `{kl[h64] / kl[best]:.2f}x`. KL improves on `{wins}` of `{len(EVAL_LAYERS)}` layers."
    out["split_both"] = f"- **Both together:** `{snr[best] - snr[plain]:.2f} dB` and `{kl[plain] / kl[best]:.2f}x` lower KL than plain `lut4`."
    cap_max = [max(float(r["q15_16_wmax"]) for r in w if r["arm"] == a) for a in (free, guard)]
    out["dc_cap"] = (
        f"- **The `dc_cap = 4` guard was not needed here:** the unguarded `arm2c` has the same largest stored weight as `arm2d` (`{cap_max[0]:.3f}` and `{cap_max[1]:.3f}`), "
        f"also passes the Q15.16 check, and scores about the same (KL `{kl[free]:.4f}` and `{kl[guard]:.4f}`)."
    )
    cos = {r["model"]: r["v022_silicon_cos_sim"] for r in bench}
    out["cos"] = (
        f"The live ANE output is closer to an FP64 run of the same decoded weights when SphereMap is used. On `L1` the cosine is `{cos['dory_l1_lut4_g64_out_s1']}` for plain `lut4`, `{cos['dory_l1_h64_lut4_g64_out_s1']}` with `H_64` "
        f"and `{cos['dory_l1_spheremap_dc4_lut4_g64_s1']}` with SphereMap (`arm2e`). On `L10` it rises from `{cos['dory_l10_lut4_g64_out_s1']}` to `{cos['dory_l10_spheremap_dc4_lut4_g64_s1']}`."
    )

    scan = read_csv(root, SCAN)
    dead = [r for r in scan if int(r["dead_cols_lt_1e6"])]
    ratios = [float(r["sinkhorn_raw_dc_ratio"]) for r in dead]
    top = max(scan, key=lambda r: float(r["w_abs_max"]))
    out["scan"] = (
        f"A scan of all `{len(scan)}` Dory MLP matrices finds `{sum(int(r['dead_cols_lt_1e6']) for r in dead)}` columns with RMS below `1e-6`, all in `down_proj` of `L{dead[0]['layer']}` to `L{dead[-1]['layer']}`. "
        f"They push the raw Sinkhorn column ratio to `{min(ratios):.2e}` to `{max(ratios):.2e}`. `L{top['layer']}.{top['proj']}` holds the largest weight (`{float(top['w_abs_max']):.4f}`)."
    )
    s = {r["arm"]: r for r in read_csv(root, STRESS)}
    for arm in (plain, h64, best, "arm3_int4_blk64_cpu_trap", W8):
        r = s[arm]
        out[f"stress_{arm}"] = (
            f"| `{arm}` | `{float(r['bpw_exact']):.3f}` | `{float(r['spike_act_snr_db']):.2f}` | `{float(r['spike_logit_kl']):.3g}` | `{100 * float(r['spike_top1_agree']):.1f}%` | `{float(r['spike_ppl_ratio']):.2f}` |"
        )
    rec = read_json(root, RESCUE)
    out["rescue"] = f"The `int8` matrix ran on the ANE (`{rec['ane_ops']}/{rec['cpu_ops']}` ops) in `{rec['p50_us']:,.1f}` us and read `{rec['ane0_dcs_rd_mib']:.2f} MiB`, half of FP16."
    for n in ("64", "128", "256"):
        r = next(r for r in bench if r["seq_len"] == n)
        out[f"seq_{n}"] = f"| `{n}` | `{float(r['p50_us']):,.1f}` | `{float(r['tflops']):.2f}` | `{float(r['ane0_wr_mib']):.2f}` | `{float(r['ane0_rd_mib']):.2f}` | `{float(r['ane0_dcs_rd_mib']):.2f}` | `{float(r['smc_psvr_w']):.2f}` |"

    loop = {r["arm"]: r for r in read_csv(root, LOOP + ".csv")}
    for arm, r in loop.items():
        g13 = f"`{100 * float(r['group13_slc_hit_rate']):.1f}%`" if r["group13_slc_hit_rate"] else "n/a"
        out[f"loop_{arm}"] = (
            f"| `{arm}` | `{float(r['working_set_mib']):.1f}` | `{float(r['us_per_layer_pass']):,.1f}` | `{float(r['effective_bw_gb_s']):.1f}` | `{float(r['dcs_rd_mib_per_pass']):.2f}` | `{float(r['dcs_x_pass_w']):.3f}` | {g13} |"
        )
    proj = {r["strategy"]: r for r in read_csv(root, PROJ)}
    label = {
        "1_all_metal_fp16": "All Metal, FP16",
        "2_all_metal_lut4_spill": "All Metal, `lut4`",
        "4_all_ane_lut4": "All ANE, `lut4`",
        "5_hybrid_lut4_spill": "Hybrid, `lut4`",
        "7_all_ane_lut2": "All ANE, `lut2`",
        "8_hybrid_lut2_spill": "Hybrid, `lut2`",
        "3_all_metal_lut4_hypothetical_slc": "All Metal, `lut4`",
        "6_hybrid_lut4_hypothetical_slc": "Hybrid, `lut4`",
        "9_hybrid_lut2_hypothetical_slc": "Hybrid, `lut2`",
    }
    for k, r in proj.items():
        sched = "hypothetical SLC reuse" if "hypothetical" in k else "spill"
        out[f"proj_{k}"] = f"| {label[k]} | {sched} | `{float(r['total_53pass_ms']):.2f}` | `{float(r['total_dram_rd_mib_per_tok']):,.0f}` |"

    def cell(k: str, c: str) -> float:
        return float(proj[k][c])

    ms, mib = "total_53pass_ms", "total_dram_rd_mib_per_tok"
    out["proj_dram"] = (
        f"- **No DRAM saving with the schedule the model runs:** hybrid `lut4` reads `{cell('5_hybrid_lut4_spill', mib):,.0f} MiB` per token against `{cell('4_all_ane_lut4', mib):,.0f} MiB` for all-ANE. "
        f"For `lut2` it is `{cell('8_hybrid_lut2_spill', mib):,.0f}` against `{cell('7_all_ane_lut2', mib):,.0f} MiB`."
    )
    out["proj_time"] = (
        f"- **Time:** hybrid `lut4` takes `{cell('5_hybrid_lut4_spill', ms):.2f} ms`, `{cell('4_all_ane_lut4', ms) / cell('5_hybrid_lut4_spill', ms):.2f}x` less than all-ANE. "
        f"All-Metal is faster still at `{cell('2_all_metal_lut4_spill', ms):.2f} ms`, so the hybrid wins only against all-ANE."
    )
    x = {a: float(loop[a]["dcs_rd_mib_per_pass"]) for a in loop}
    out["proj_slc"] = (
        f"- **Hypothetical SLC reuse:** re-reading one layer four times in a row cuts DRAM per pass `{x['ane_lut4_g64_1L_r4_loop'] / x['metal_lut4_g64_1L_r4_loop_slc']:.2f}x` (`lut4`) "
        f"and `{x['ane_lut2_g64_1L_r4_loop'] / x['metal_lut2_g64_1L_r4_loop_slc']:.2f}x` (`lut2`) against the ANE. Dory does not run in that order."
    )

    d = read_json(root, BRAID + ".json")
    p, a = d["pipeline_1to1"], {r["arm"]: r for r in d["arms"]}
    longest = p["serial_ane_ms"]
    warm = {k: 64e3 / a[arm][f"{k}_ips"] for k, arm in (("ane", "dec_1_ane_lut4_ffn_solo"), ("gpu", "dec_2_gpu_wdcsd_gather_solo"), ("amx", "dec_3_amx_wdcsd_screen_solo"))}
    total = sum(warm.values())
    out["pipe_raw"] = (
        f"- **Measured:** the serial arm took `{p['serial_total_ms']:.2f} ms` (AMX `{p['serial_amx_ms']:.2f}`, Metal `{p['serial_gpu_ms']:.2f}`, ANE `{longest:.2f}`). The overlapped arm took `{p['braided_total_ms']:.2f} ms`, a ratio of `{p['speedup_vs_serial']:.2f}x`."
    )
    out["pipe_flag"] = (
        f"- {README_FLAG} The overlapped arm finished before the ANE stage of the serial arm alone. Overlap of these stages could give at most `{p['serial_total_ms'] / longest:.2f}x`, so the calls themselves were slower in the serial arm."
    )
    l1 = next(r for r in bench if r["model"] == "dory_l1_lut4_g64_out_s1")
    out["pipe_why"] = (
        f"- **Likely cause:** each engine idles while the other two run, then has to wake up. A serial ANE call took `{longest / 64:.2f} ms`, but `{float(l1['p50_us']) / 1e3:.2f} ms` back to back."
    )
    out["pipe_warm"] = (
        f"- **Against busy engines the gain almost vanishes:** at the solo rates of the decode arms, 64 calls take `{warm['amx']:.1f} + {warm['gpu']:.1f} + {warm['ane']:.1f} = {total:.1f} ms` in series. "
        f"That is `{total / p['braided_total_ms']:.2f}x` the overlapped time. This is an estimate, because the solo Metal arm batches 16 gathers per command buffer."
    )
    solo = {"ane": a["dec_1_ane_lut4_ffn_solo"], "gpu": a["dec_2_gpu_wdcsd_gather_solo"], "amx": a["dec_3_amx_wdcsd_screen_solo"]}
    every = a["dec_4_3engine_braid_all"]
    ch = [100 * (every[f"{k}_ips"] / solo[k][f"{k}_ips"] - 1) for k in solo]
    out["dec_all"] = (
        f"- **Decode, all engines at once:** ANE `{every['ane_ips']:,.0f}/s`, Metal `{every['gpu_ips']:,.0f}/s` and AMX `{every['amx_ips']:,.0f}/s`, which is `{min(ch):+.1f}%` to `{max(ch):+.1f}%` against each engine alone. SoC power was `{every['smc_psvr_w']:.2f} W`."
    )
    pre = a["pre_5_3engine_braid_all"]
    alone = sum(a[k]["combined_tflops"] for k in ("pre_1_ane_lut4_ffn_prefill_solo", "pre_2_gpu_gqa_fp16_solo", "pre_3_amx_2p_proj_solo"))
    out["pre_all"] = (
        f"- **Prefill, all engines at once:** `{pre['combined_tflops']:.2f} TFLOPS` (ANE `{pre['ane_tflops']:.2f}`, Metal `{pre['gpu_tflops']:.2f}`, AMX `{pre['amx_tflops']:.2f}`), `{100 * pre['combined_tflops'] / alone:.1f}%` of the solo sum, at `{pre['smc_psvr_w']:.2f} W` SoC and `{pre['smc_pstr_w']:.2f} W` system power."
    )
    au = d["wdcsd_audit"]
    out["audit"] = (
        f"- **WD-CSD screen:** `{au['fp64_modeA_violations'] + au['fp64_modeB_violations']}` FP64 certificate violations over `{au['C']:,}` clusters, smallest anchor slack `{au['fp64_min_anchor_slack']:+.4f}`, largest Metal gather error `{au['metal_gather_max_fp64_err']:.2e}`."
    )
    return out


def check_readme(root: Path) -> list[str]:
    have = (root / "README.md").read_text(encoding="utf-8").splitlines()
    return [k for k, v in readme_lines(root).items() if have.count(v) != 1]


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
    jobs: list[tuple[str, Callable[[Path], list[str]]]] = [
        ("exact_identities", check_identities),
        ("caps_placement", check_caps),
        ("a_weights_blocks_scan", check_accuracy),
        ("a_injected_spike_and_rescue", check_stress),
        ("a_ane_bench", check_bench),
        ("b_loop_csv_and_projection", check_loop),
        ("c_braid_csv_and_pipeline", check_braid),
        ("readme_rendered_from_data", check_readme),
        ("hygiene", check_hygiene),
        ("sha256sums_complete", lambda r: [] if (r / "SHA256SUMS").read_text(encoding="utf-8") == seal(r) else ["SHA256SUMS"]),
    ]
    res = {}
    for name, fn in jobs:
        try:
            res[name] = fn(root)
        except (KeyError, ValueError, IndexError, ArithmeticError, StopIteration, OSError, TypeError) as exc:
            res[name] = [f"{type(exc).__name__}: {exc}"]
    return res


# ---------------------------------------------------------------- fault test
def cell(rel: str, key: str, col: str, val: str) -> Callable[[Path], None]:
    def go(root: Path) -> None:
        rows = read_csv(root, rel)
        hit = [r for r in rows if key in ",".join(r.values())]
        if not hit or all(r[col] == val for r in hit):
            raise RuntimeError(f"fault case changes nothing: {rel} {key} {col}")
        for r in hit:
            r[col] = val
        with (root / rel).open("w", newline="", encoding="utf-8") as fp:
            out = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)

    return go


def field(rel: str, path: list[Any], val: Any) -> Callable[[Path], None]:
    def go(root: Path) -> None:
        d = read_json(root, rel)
        node = d
        for k in path[:-1]:
            node = node[k]
        if node[path[-1]] == val:
            raise RuntimeError(f"fault case changes nothing: {rel} {path}")
        node[path[-1]] = val
        (root / rel).write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

    return go


def swap(old: str, new: str) -> Callable[[Path], None]:
    def go(root: Path) -> None:
        txt = (root / "README.md").read_text(encoding="utf-8")
        if old not in txt:
            raise RuntimeError(f"fault case text missing: {old}")
        (root / "README.md").write_text(txt.replace(old, new, 1), encoding="utf-8")

    return go


PIPE = "pipeline_1to1"
FAULTS: list[tuple[str, Callable[[Path], None]]] = [
    ("review: every activation SNR 99", cell(BLOCKS, "arm", "act_snr_db", "99")),
    ("review: every KL 0", cell(BLOCKS, "arm", "logit_kl_mean", "0")),
    ("review: every weight SNR 99", cell(WEIGHTS, "arm", "snr_db", "99")),
    ("review: every ANE latency 1 us", cell(BENCH, "dory", "p50_us", "1")),
    ("review: projected rate 1,000,000", cell(PROJ, "_loop", "mlp_tok_per_s", "1000000")),
    ("review: braided time 1e6", field(BRAID + ".json", [PIPE, "braided_total_ms"], 1e6)),
    ("review: speedup 50", field(BRAID + ".json", [PIPE, "speedup_vs_serial"], 50)),
    ("one KL value", cell(BLOCKS, "51,output_nonloop,arm2e", "logit_kl_mean", "0.001")),
    ("one activation SNR", cell(BLOCKS, "51,output_nonloop,arm2e", "act_snr_db", "30.0")),
    ("one top-1", cell(BLOCKS, "51,output_nonloop,arm2a", "top1_agree", "0.99")),
    ("one weight MSE", cell(WEIGHTS, "3,input_nonloop,up_proj,arm2d", "mse", "1e-06")),
    ("one bits-per-weight", cell(WEIGHTS, "3,input_nonloop,up_proj,arm2d", "bpw_exact", "4.0")),
    ("weight RMS in the scan", cell(SCAN, "36,core_loop4,down_proj", "w_rms", "0.05")),
    ("dead columns", cell(SCAN, "15,core_loop4,down_proj", "dead_cols_lt_1e6", "0")),
    ("injected-spike SNR", cell(STRESS, "arm1a", "spike_act_snr_db", "20")),
    ("rescue JSON", field(RESCUE, ["spike_logit_kl"], 0.5)),
    ("rescue placement", field(RESCUE, ["ane_ops"], 0)),
    ("bench energy", cell(BENCH, "dory_l1_fp16_s1", "soc_mj_per_pass", "1.0")),
    ("bench TFLOPS", cell(BENCH, "dory_l1_lut4_g64_out_s64", "tflops", "70")),
    ("bench cosine", cell(BENCH, "dory_l1_h64", "v022_silicon_cos_sim", "0.999988")),
    ("bench CPU fallback hidden", cell(BENCH, "arm3", "cpu_ops", "0")),
    ("caps placement", field(CAPS, [1, "counts", "ANE"], 1)),
    ("caps latency", field(CAPS, [0, "p50_us"], 400.0)),
    ("loop latency in CSV only", cell(LOOP + ".csv", "metal_lut4_g64_2L_r4_loop_spill", "us_per_layer_pass", "90")),
    ("loop DRAM in JSON only", field(LOOP + ".json", ["arms", 4, "gfx_dcs_rd_mib_per_pass"], 9.0)),
    ("loop clock lock", field(LOOP + ".json", ["arms", 4, "gpuph_p6_locked"], False)),
    ("projection DRAM", cell(PROJ, "5_hybrid_lut4_spill", "total_dram_rd_mib_per_tok", "1335.87")),
    ("projection arm", cell(PROJ, "5_hybrid_lut4_spill", "loop4_10L_arm", "metal_lut4_g64_1L_r4_loop_slc")),
    ("braid TFLOPS in CSV only", cell(BRAID + ".csv", "pre_5", "combined_tflops", "25.0")),
    ("serial ANE stage", field(BRAID + ".json", [PIPE, "serial_ane_ms"], 60.0)),
    ("certificate violation", field(BRAID + ".json", ["wdcsd_audit", "fp64_modeA_violations"], 3)),
    ("README drops the overlap flag", swap(README_FLAG, "This is an overlap speedup.")),
    ("README ratio", swap("2.15x", "2.36x")),
    ("README table cell", swap("`861.1`", "`561.1`")),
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
    ap = argparse.ArgumentParser(description="Offline verifier for the ANE SphereMap and three-engine study")
    ap.add_argument("--fault-test", action="store_true")
    args = ap.parse_args(argv)
    if args.fault_test:
        return fault_test()
    res = run_checks(ROOT)
    failed = {k: v[:8] for k, v in res.items() if v}
    print(json.dumps({"suite": "wave5_priority2_ane_spheremap", "checks": sorted(res), "failed": failed}, indent=2, sort_keys=True))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
