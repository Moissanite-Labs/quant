"""Runs experiments B and C and writes their CSV and JSON files into data/.

  B: Dory-2.0-4B looped MLP layers on Metal and on the ANE, plus the 52-layer projection.
  C: ANE, AMX and Metal at once on prepared inputs. No data passes between the engines.

Needs `make` and the compiled models that exp_a_dory_quant_eval.py leaves in models/.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
WAVE5_ROOT = HERE.parent
DATA_DIR = WAVE5_ROOT / "data"
MODEL_DIR = WAVE5_ROOT / "models" / "dory_real"
BIN_DIR = WAVE5_ROOT / "bin"
RUN_LOCKED = HERE / "run_locked.sh"


def run_exp_b() -> dict[str, Any]:
    """Run Part 2: Metal/SLC vs ANE 4x-looped placement split on real Dory-2.0-4B MLPs."""
    exe = BIN_DIR / "dory_loop_and_gpu_bench"
    cmd = [
        str(RUN_LOCKED),
        str(exe),
        "--ane-fp16-r1", str(MODEL_DIR / "dory_l1_fp16_s1.mlmodelc"),
        "--ane-lut4-r1", str(MODEL_DIR / "dory_l15_lut4_g64_out_r1.mlmodelc"),
        "--ane-lut4-r4", str(MODEL_DIR / "dory_l15_lut4_g64_out_r4.mlmodelc"),
        "--ane-lut2-r1", str(MODEL_DIR / "dory_l15_lut2_g64_out_r1.mlmodelc"),
        "--ane-lut2-r4", str(MODEL_DIR / "dory_l15_lut2_g64_out_r4.mlmodelc"),
    ]
    print("[Exp B] Running dory_loop_and_gpu_bench under .bench_lock...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"dory_loop_and_gpu_bench failed rc={proc.returncode}: {proc.stderr}")
    data = json.loads(proc.stdout)
    (DATA_DIR / "exp_b_dory_3zone_loop_split.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )

    arms = data["arms"]
    cols = [
        "arm", "engine", "bits", "layers_per_block", "loops_r",
        "working_set_mib", "us_per_layer_pass", "us_per_looped_block",
        "effective_bw_gb_s", "dcs_rd_mib_per_pass", "dcs_x_pass_w", "dcs_x_unique_w",
        "slc_hit_rate_dcs", "group13_slc_hit_rate",
        "gpu_avg_watts", "gpu_mj_per_layer_pass", "gpuph_weighted_mhz", "gpuph_p6_locked",
        "smc_psvr_w_after", "smc_pstr_w_after", "hid_tdie0_c_after", "max_fp64_ref_err",
    ]
    rows: list[dict[str, Any]] = []
    by_arm: dict[str, dict[str, Any]] = {}
    for a in arms:
        is_ane = a.get("engine") == "ANE_H13_16c"
        dcs_pass = a.get("ane0_dcs_rd_mib_per_pass" if is_ane else "gfx_dcs_rd_mib_per_pass", 0.0)
        slc_dcs = a.get("ane0_dcs_slc_hit_rate" if is_ane else "gfx_dcs_slc_hit_rate")
        row = {
            "arm": a["arm"],
            "engine": a["engine"],
            "bits": a["bits"],
            "layers_per_block": a["layers_per_block"],
            "loops_r": a["loops_r"],
            "working_set_mib": round(float(a.get("working_set_mib", 0.0)), 2),
            "us_per_layer_pass": round(float(a.get("us_per_layer_pass", 0.0)), 2),
            "us_per_looped_block": round(float(a.get("us_per_looped_block", 0.0)), 2),
            "effective_bw_gb_s": round(float(a.get("effective_bw_gb_s", 0.0)), 2),
            "dcs_rd_mib_per_pass": round(float(dcs_pass), 3),
            "dcs_x_pass_w": round(float(a.get("dcs_x_pass_w", 0.0)), 4),
            "dcs_x_unique_w": round(float(a.get("dcs_x_unique_w", 0.0)), 4),
            "slc_hit_rate_dcs": round(float(slc_dcs), 4) if slc_dcs is not None else "",
            "group13_slc_hit_rate": round(float(a["group13_slc_hit_rate"]), 4) if a.get("group13_slc_hit_rate") is not None else "",
            "gpu_avg_watts": round(float(a["gpu_avg_watts"]), 2) if a.get("gpu_avg_watts") is not None else "",
            "gpu_mj_per_layer_pass": round(float(a["gpu_mj_per_layer_pass"]), 3) if a.get("gpu_mj_per_layer_pass") is not None else "",
            "gpuph_weighted_mhz": round(float(a["gpuph_weighted_mhz"]), 1) if a.get("gpuph_weighted_mhz") is not None else "",
            "gpuph_p6_locked": a.get("gpuph_p6_locked", ""),
            "smc_psvr_w_after": round(float(a["smc_psvr_w_after"]), 2) if a.get("smc_psvr_w_after") is not None else "",
            "smc_pstr_w_after": round(float(a["smc_pstr_w_after"]), 2) if a.get("smc_pstr_w_after") is not None else "",
            "hid_tdie0_c_after": round(float(a["hid_tdie0_c_after"]), 2) if a.get("hid_tdie0_c_after") is not None else "",
            "max_fp64_ref_err": f"{float(a['max_fp64_ref_err']):.3e}" if a.get("max_fp64_ref_err") is not None else "",
        }
        rows.append(row)
        by_arm[a["arm"]] = a
        print(
            f"  [EXP-B] {row['arm']:34s} | {row['us_per_layer_pass']:7.1f} us/pass | "
            f"{row['effective_bw_gb_s']:6.1f} GB/s | DCS={row['dcs_rd_mib_per_pass']:6.2f} MiB/pass "
            f"(xPass={row['dcs_x_pass_w']:.3f}, xUniq={row['dcs_x_unique_w']:.3f}) | "
            f"G13_SLC={str(row['group13_slc_hit_rate']):>6s} | P6={str(row['gpuph_p6_locked']):>5s}",
            flush=True,
        )

    csv_path = DATA_DIR / "exp_b_dory_3zone_loop_split.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # Full 52-layer Dory-2.0-4B MLP stack projection (13 non-looped + 10 x 4 looped = 53 MLP passes/tok)
    proj_rows = _build_52l_projection(by_arm)
    p_csv = DATA_DIR / "exp_b_dory_52L_projection.csv"
    with p_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(proj_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(proj_rows)
    print(f"[Exp B DONE] Saved {csv_path.name} & {p_csv.name}", flush=True)
    return data


def _build_52l_projection(by_arm: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute exact 52-layer Dory-2.0-4B (13 non-looped + 10x4 looped = 53 MLP passes/tok) totals."""
    # The 10 looped MLPs run as one recurrent block (360 MiB at lut4, against 48 MiB of SLC), so
    # weights are evicted between loops. The spill rows apply. The hypothetical_slc rows assume
    # that one or two layers repeat four times back to back, which the model does not do.
    strategies = [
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
    out: list[dict[str, Any]] = []
    for name, nonloop_key, loop_key in strategies:
        if nonloop_key not in by_arm or loop_key not in by_arm:
            continue
        nl = by_arm[nonloop_key]
        lp = by_arm[loop_key]
        nl_is_ane = nl["engine"] == "ANE_H13_16c"
        lp_is_ane = lp["engine"] == "ANE_H13_16c"
        nl_dcs = float(nl["ane0_dcs_rd_mib_per_pass" if nl_is_ane else "gfx_dcs_rd_mib_per_pass"])
        lp_dcs = float(lp["ane0_dcs_rd_mib_per_pass" if lp_is_ane else "gfx_dcs_rd_mib_per_pass"])
        nl_us = float(nl["us_per_layer_pass"])
        lp_us = float(lp["us_per_layer_pass"])
        total_ms = (13.0 * nl_us + 40.0 * lp_us) / 1000.0
        total_dcs_mib = 13.0 * nl_dcs + 40.0 * lp_dcs
        # Energy estimate: Metal uses V020 GPU Energy + baseline; ANE uses SMC PSVR delta
        nl_mj = float(nl["gpu_mj_per_layer_pass"]) if (not nl_is_ane and nl.get("gpu_mj_per_layer_pass")) else (float(nl.get("smc_psvr_w_after") or 12.0) * nl_us / 1e3)
        lp_mj = float(lp["gpu_mj_per_layer_pass"]) if (not lp_is_ane and lp.get("gpu_mj_per_layer_pass")) else (float(lp.get("smc_psvr_w_after") or 12.0) * lp_us / 1e3)
        total_mj = 13.0 * nl_mj + 40.0 * lp_mj
        out.append({
            "strategy": name,
            "nonloop_13L_arm": nonloop_key,
            "loop4_10L_arm": loop_key,
            "nonloop_13L_ms": round(13.0 * nl_us / 1000.0, 3),
            "loop4_40pass_ms": round(40.0 * lp_us / 1000.0, 3),
            "total_53pass_ms": round(total_ms, 3),
            "mlp_tok_per_s": round(1000.0 / max(total_ms, 1e-6), 2),
            "total_dram_rd_mib_per_tok": round(total_dcs_mib, 2),
            "est_mlp_mj_per_tok": round(total_mj, 2),
            "est_mlp_tok_per_joule": round(1000.0 / max(total_mj, 1e-6), 2),
        })
    return out


def run_exp_c() -> dict[str, Any]:
    """Run experiment C: ANE, AMX and Metal at once on prepared inputs."""
    exe = BIN_DIR / "wave5_braided_layer"
    # Choose the fastest prefill S (check S=128 vs S=256 from Stage A2 CSV!)
    s_best = 128
    gflops_best = 2.0 * 2.0 * 12288.0 * 3072.0 * 128.0 / 1e9  # 19.327352832 GFLOPS
    a2_csv = DATA_DIR / "exp_a_dory_ane_silicon_bench.csv"
    if a2_csv.is_file():
        best_tf = -1.0
        with a2_csv.open("r", encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                if row["model"] in ("dory_l1_lut4_g64_out_s64", "dory_l1_lut4_g64_out_s128", "dory_l1_lut4_g64_out_s256"):
                    tf = float(row["tflops"])
                    if tf > best_tf:
                        best_tf = tf
                        s_best = int(row["seq_len"])
                        gflops_best = 2.0 * 2.0 * 12288.0 * 3072.0 * float(s_best) / 1e9

    prefill_mlc = MODEL_DIR / f"dory_l1_lut4_g64_out_s{s_best}.mlmodelc"
    decode_mlc = MODEL_DIR / "dory_l1_lut4_g64_out_s1.mlmodelc"
    print(f"[Exp C] Running wave5_braided_layer under .bench_lock (prefill S={s_best}, {gflops_best:.3f} GF/call)...", flush=True)
    cmd = [
        str(RUN_LOCKED),
        str(exe),
        "--ane-decode", str(decode_mlc),
        "--ane-prefill", str(prefill_mlc),
        "--prefill-gflops", f"{gflops_best:.6f}",
        "--dur", "2.4",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"wave5_braided_layer failed rc={proc.returncode}: {proc.stderr}")
    data = json.loads(proc.stdout)
    data["ane_prefill_seq_len"] = s_best
    (DATA_DIR / "exp_c_3engine_braid.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )

    audit = data["wdcsd_audit"]
    print(
        f"  [WD-CSD FP64 AUDIT] C={audit['C']} (ctx={audit['ctx_len']}, G={audit['G']}) | "
        f"ModeA_viol={audit['fp64_modeA_violations']} ModeB_viol={audit['fp64_modeB_violations']} "
        f"min_slack={audit['fp64_min_anchor_slack']:.4f} | "
        f"pU_A={audit['avg_pU_modeA']*100:.2f}% pU_B={audit['avg_pU_modeB']*100:.2f}% | "
        f"Metal_gather_max_err={audit['metal_gather_max_fp64_err']:.3e}",
        flush=True,
    )
    if "pipeline_1to1" in data:
        p1 = data["pipeline_1to1"]
        print(
            f"  [PREPARED-INPUT OVERLAP ({p1['n_layers_matched']}calls per engine)] "
            f"serial={p1['serial_total_ms']:.2f} ms (AMX={p1['serial_amx_ms']:.1f} + "
            f"GPU={p1['serial_gpu_ms']:.1f} + ANE={p1['serial_ane_ms']:.1f}) -> "
            f"braided={p1['braided_total_ms']:.2f} ms ({p1['speedup_vs_serial']:.2f}x, "
            f"hidden={p1['non_bottleneck_hidden_pct']:.1f}%)",
            flush=True,
        )

    arms = data["arms"]
    cols = [
        "arm", "regime", "dt_s", "ane_ips", "gpu_ips", "amx_ips",
        "ane_tflops", "gpu_tflops", "amx_tflops", "combined_tflops",
        "ane0_dcs_gb_s", "gfx_dcs_gb_s", "cpu_dcs_gb_s", "total_dcs_gb_s",
        "group13_slc_hit_rate", "gpu_avg_watts", "gpuph_weighted_mhz", "gpuph_p6_locked",
        "smc_psvr_w", "smc_pstr_w", "hid_tdie0_c",
    ]
    rows: list[dict[str, Any]] = []
    for a in arms:
        row = {c: (round(float(a[c]), 4) if isinstance(a.get(c), float) else a.get(c, "")) for c in cols}
        rows.append(row)
        print(
            f"  [EXP-C] {row['arm']:30s} | ANE={row['ane_tflops']:6.2f} + GPU={row['gpu_tflops']:5.2f} + "
            f"AMX={row['amx_tflops']:4.2f} = {row['combined_tflops']:6.2f} TF | "
            f"DRAM(ANE/GFX/TOT)={row['ane0_dcs_gb_s']:5.1f}/{row['gfx_dcs_gb_s']:5.1f}/{row['total_dcs_gb_s']:5.1f} GB/s | "
            f"PSTR={str(row['smc_pstr_w']):>6s}W | tdie0={str(row['hid_tdie0_c']):>5s}C | P6={row['gpuph_p6_locked']}",
            flush=True,
        )

    csv_path = DATA_DIR / "exp_c_3engine_braid.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"[Exp C DONE] Saved {csv_path.name}", flush=True)
    return data


def main() -> int:
    run_exp_b()
    run_exp_c()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
