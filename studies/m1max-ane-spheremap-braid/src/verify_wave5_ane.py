"""Portable offline verifier for Wave-5 Priority 2 ANE SphereMap / SiliQuant & 3-Engine Braiding.

Pure Python 3 stdlib (zero third-party packages; runs offline on Linux or macOS).
Zero bare assert statements, zero host-path leaks, byte-identical across:
  - python3 -I -B
  - python3 -I -O -B
  - python3 -I -B -W error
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
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_DIR = ROOT / "data"


def _add_check(
    checks: list[dict[str, Any]],
    name: str,
    ok: bool,
    detail: str,
) -> None:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def verify_exact_math_identities(checks: list[dict[str, Any]]) -> None:
    """Part E (exact integer / rational) identities independent of hardware."""
    # 1. Exact H_64 orthogonality in integer arithmetic: H_64^T * H_64 == 64 * I_64
    h = [[1]]
    while len(h) < 64:
        n = len(h)
        h_next = [[0] * (2 * n) for _ in range(2 * n)]
        for r in range(n):
            for c in range(n):
                v = h[r][c]
                h_next[r][c] = v
                h_next[r][c + n] = v
                h_next[r + n][c] = v
                h_next[r + n][c + n] = -v
        h = h_next
    ortho_ok = True
    for i in range(64):
        for j in range(64):
            dot = sum(h[k][i] * h[k][j] for k in range(64))
            expected = 64 if i == j else 0
            if dot != expected:
                ortho_ok = False
                break
        if not ortho_ok:
            break
    _add_check(checks, "part_e_h64_exact_orthogonality", ortho_ok, "H_64^T H_64 == 64 I_64 (exact int)")

    # 2. Exact CS-08 bpw rational accounting for Dory-2.0-4B [12288, 3072]
    m, n = 12288, 3072
    tot = m * n
    bpw_lut4_g64 = Fraction(tot * 4 + (m // 64) * 16 * 16, tot)
    bpw_lut2_g64 = Fraction(tot * 2 + (m // 64) * 4 * 16, tot)
    bpw_spheremap_pt = Fraction(tot * 4 + 16 * 16 + (m + n) * 16, tot)
    bpw_int4_blk64 = Fraction(tot * 4 + (tot // 64) * 16, tot)
    cs08_ok = (
        abs(float(bpw_lut4_g64) - 4.001302083333333) < 1e-12
        and abs(float(bpw_lut2_g64) - 2.000325520833333) < 1e-12
        and abs(float(bpw_spheremap_pt) - 4.006517198350694) < 1e-12
        and bpw_int4_blk64 == Fraction(17, 4)
    )
    _add_check(
        checks,
        "part_e_cs08_exact_bpw",
        cs08_ok,
        f"lut4_g64={float(bpw_lut4_g64):.6f}, lut2_g64={float(bpw_lut2_g64):.6f}, "
        f"spheremap_pt={float(bpw_spheremap_pt):.6f}, int4_blk64={bpw_int4_blk64}",
    )

    # 3. Exact V018 Group 13 64B GPU beat SLC hit-rate identity
    g13_cold = Fraction(42890000 - 42730000, 42890000 + 42730000)
    g13_full = Fraction(1000 - 0, 1000)
    g13_ok = (g13_full == Fraction(1, 1)) and (abs(float(g13_cold) - 0.001868722261153936) < 1e-12)
    _add_check(checks, "part_e_v018_group13_identity", g13_ok, f"cold={float(g13_cold):.6f}, full={g13_full}")

    # 4. Exact V022 ANE Q15.16 relu2 pre-scale safety bound:
    #    relu(u) clipped to [0, 180] -> relu2 <= 32400; scaled by 2^-4 = 1/16 -> <= 2025;
    #    even with L10.down_proj w_max = 1.734375 -> max |prod| = 3512.109375 < 32768!
    max_relu2 = Fraction(180 * 180, 1)
    prescale = Fraction(1, 16)
    l10_wmax = Fraction(111, 64)  # exact 1.734375 in BF16/FP16
    max_prod = max_relu2 * prescale * l10_wmax
    v022_ok = max_relu2 < Fraction(32768, 1) and max_prod < Fraction(32768, 1)
    _add_check(
        checks,
        "part_e_v022_q15_16_relu2_guard",
        v022_ok,
        f"max_relu2={max_relu2}, scaled_max_prod={float(max_prod):.4f} < 32768",
    )

    # 5. Exact Track S106 H5a Flow-SphereMap algebraic gauge annihilation:
    #    D_r^-1 (W D_flow) (D_c D_flow)^-1 == D_r^-1 W D_c^-1 for all positive D_flow.
    w_toy = [[Fraction(3, 2), Fraction(-5, 4)], [Fraction(7, 8), Fraction(11, 4)]]
    d_r = [Fraction(2, 1), Fraction(3, 2)]
    d_c = [Fraction(5, 4), Fraction(7, 3)]
    d_flow = [Fraction(13, 5), Fraction(17, 11)]
    annih_ok = True
    for i in range(2):
        for j in range(2):
            lhs = (w_toy[i][j] * d_flow[j]) / (d_r[i] * (d_c[j] * d_flow[j]))
            rhs = w_toy[i][j] / (d_r[i] * d_c[j])
            if lhs != rhs:
                annih_ok = False
    _add_check(checks, "part_e_h5a_flow_gauge_annihilation", annih_ok, "exact rational cancellation verified")


def verify_hygiene(checks: list[dict[str, Any]]) -> None:
    """Verify zero host paths, zero bare asserts, LF-only line endings across all committed files."""
    # Build host-path regex dynamically so this file itself contains zero literal host-path prefixes.
    u_pfx = "/" + "Users" + "/"
    h_pfx = "/" + "home" + "/"
    host_pat = re.compile(r"(" + re.escape(u_pfx) + r"|" + re.escape(h_pfx) + r"[a-zA-Z0-9_.-]+/)")
    assert_pat = re.compile(r"^\s*assert\b")
    checked_files = 0
    host_hits: list[str] = []
    assert_hits: list[str] = []
    crlf_hits: list[str] = []

    scan_paths: list[Path] = []
    for sub in ("src", "data"):
        p = ROOT / sub
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix in (".py", ".mm", ".h", ".c", ".csv", ".json", ".md", ".sh"):
                    scan_paths.append(f)
    for top_name in ("Makefile", "r4.sh", "README.md"):
        tp = ROOT / top_name
        if tp.is_file():
            scan_paths.append(tp)

    for f in scan_paths:
        checked_files += 1
        raw = f.read_bytes()
        if b"\r\n" in raw:
            crlf_hits.append(str(f.relative_to(ROOT)))
        txt = raw.decode("utf-8", errors="replace")
        for idx, line in enumerate(txt.splitlines(), 1):
            if host_pat.search(line):
                host_hits.append(f"{f.relative_to(ROOT)}:{idx}")
            if f.suffix == ".py" and assert_pat.search(line):
                assert_hits.append(f"{f.relative_to(ROOT)}:{idx}")

    _add_check(checks, "hygiene_zero_host_paths", len(host_hits) == 0, f"checked={checked_files}, hits={host_hits[:5]}")
    _add_check(checks, "hygiene_zero_bare_asserts", len(assert_hits) == 0, f"hits={assert_hits[:5]}")
    _add_check(checks, "hygiene_lf_only", len(crlf_hits) == 0, f"crlf_files={crlf_hits[:5]}")


def verify_datasets(checks: list[dict[str, Any]]) -> None:
    """Validate every Wave-5 Priority 2 CSV/JSON artifact and its empirical invariants."""
    # 1. HW caps matrix
    hw_caps_p = DATA_DIR / "hw_caps_lut_topologies.json"
    if hw_caps_p.is_file():
        caps = json.loads(hw_caps_p.read_text(encoding="utf-8"))
        by_v = {r["variant"]: r for r in caps}
        caps_ok = (
            len(caps) == 8
            and by_v["lut4_g64_out"]["counts"].get("ANE", 0) == 1
            and by_v["lut4_per_tensor_spheremap_h64"]["counts"].get("ANE", 0) == 10
            and by_v["lut4_per_tensor_spheremap_h64"]["counts"].get("CPU", 0) == 0
            and by_v["lut4_g64_in"]["counts"].get("ANE", 0) == 0
            and by_v["lut8_vec4_in"]["counts"].get("ANE", 0) == 0
            and by_v["int4_blk64_control"]["counts"].get("ANE", 0) == 0
        )
        _add_check(checks, "data_hw_caps_lut_topologies", caps_ok, f"variants={len(caps)}")
    else:
        _add_check(checks, "data_hw_caps_lut_topologies", False, "missing hw_caps_lut_topologies.json")

    # 2. All-23-layer Dory MLP outlier profile
    out23_p = DATA_DIR / "dory_all23_mlp_outlier_profile.csv"
    if out23_p.is_file():
        rows = _read_csv(out23_p)
        l10_dn = [r for r in rows if r["layer"] == "10" and r["proj"] == "down_proj"]
        ok = len(rows) == 46 and len(l10_dn) == 1 and float(l10_dn[0]["w_abs_max"]) > 1.7
        _add_check(checks, "data_dory_all23_outlier_profile", ok, f"rows={len(rows)}, L10_dn_wmax={l10_dn[0]['w_abs_max'] if l10_dn else 'NA'}")
    else:
        _add_check(checks, "data_dory_all23_outlier_profile", False, "missing dory_all23_mlp_outlier_profile.csv")

    # 3. Exp A weights, blocks KL, L10 stress, and live ANE silicon bench
    wa_p = DATA_DIR / "exp_a_dory_quant_weights.csv"
    ba_p = DATA_DIR / "exp_a_dory_quant_blocks_kl.csv"
    sa_p = DATA_DIR / "exp_a_l10_outlier_stress.csv"
    ha_p = DATA_DIR / "exp_a_dory_ane_silicon_bench.csv"

    if wa_p.is_file():
        rows = _read_csv(wa_p)
        finite_ok = all(math.isfinite(float(r["snr_db"])) and math.isfinite(float(r["mse"])) for r in rows)
        _add_check(checks, "data_exp_a_weights", len(rows) >= 200 and finite_ok, f"rows={len(rows)}")
    else:
        _add_check(checks, "data_exp_a_weights", False, "missing exp_a_dory_quant_weights.csv")

    if ba_p.is_file():
        rows = _read_csv(ba_p)
        finite_ok = all(math.isfinite(float(r["logit_kl_mean"])) and math.isfinite(float(r["act_cos_sim"])) for r in rows)
        _add_check(checks, "data_exp_a_blocks_kl", len(rows) >= 100 and finite_ok, f"rows={len(rows)}")
    else:
        _add_check(checks, "data_exp_a_blocks_kl", False, "missing exp_a_dory_quant_blocks_kl.csv")

    if sa_p.is_file():
        rows = _read_csv(sa_p)
        by_s = {r["arm"]: r for r in rows}
        w8 = by_s.get("arm4_l10_w8_int8_perch_ane_rescue")
        w8_j = DATA_DIR / "exp_a_l10_w8_rescue.json"
        w8_hw_ok = False
        if w8_j.is_file():
            jd = json.loads(w8_j.read_text(encoding="utf-8"))
            w8_hw_ok = (
                jd.get("ane_ops") == 1
                and jd.get("cpu_ops") == 0
                and float(jd.get("spike_act_snr_db", 0.0)) > 40.0
                and float(jd.get("spike_top1_agree", 0.0)) >= 0.99
            )
        _add_check(
            checks,
            "data_exp_a_l10_stress_and_w8_rescue",
            len(rows) >= 11 and w8 is not None and w8_hw_ok,
            f"rows={len(rows)}, w8_ane_rescue_ok={w8_hw_ok}",
        )
    else:
        _add_check(checks, "data_exp_a_l10_stress_and_w8_rescue", False, "missing exp_a_l10_outlier_stress.csv")

    if ha_p.is_file():
        rows = _read_csv(ha_p)
        by_m = {r["model"]: r for r in rows}
        trap_ok = (
            "dory_l1_int4_blk64_trap_s1" in by_m
            and int(by_m["dory_l1_int4_blk64_trap_s1"]["ane_ops"]) == 0
        )
        ane_arms_ok = True
        v022_ok = True
        for r in rows:
            if r["model"] != "dory_l1_int4_blk64_trap_s1":
                if int(r["ane_ops"]) <= 0 or int(r["cpu_ops"]) != 0:
                    ane_arms_ok = False
                if r["v022_silicon_cos_sim"]:
                    if r["v022_silicon_finite"] != "True" or float(r["v022_silicon_cos_sim"]) < 0.99:
                        v022_ok = False
            else:
                # CPU fallback row must NOT report a confounded ANE V022 silicon cosine!
                if r["v022_silicon_cos_sim"] != "":
                    v022_ok = False
        _add_check(checks, "data_exp_a_ane_silicon_dispatch", trap_ok and ane_arms_ok, f"rows={len(rows)}, trap_0_ane={trap_ok}")
        _add_check(checks, "data_exp_a_v022_silicon_parity", v022_ok, "all dumped ANE outputs finite with cos_sim >= 0.99")
    else:
        _add_check(checks, "data_exp_a_ane_silicon_dispatch", False, "missing exp_a_dory_ane_silicon_bench.csv")

    # 4. Exp B: 3-zone looped split & 52L projection
    eb_p = DATA_DIR / "exp_b_dory_3zone_loop_split.csv"
    ep_p = DATA_DIR / "exp_b_dory_52L_projection.csv"
    if eb_p.is_file() and ep_p.is_file():
        rows = _read_csv(eb_p)
        proj = _read_csv(ep_p)
        by_a = {r["arm"]: r for r in rows}
        # Confirm Metal lut4/lut2 R=4 loops hit SLC while ANE R=4 stays ~1.0x!
        slc_ok = (
            "metal_lut4_g64_1L_r4_loop_slc" in by_a
            and "metal_lut2_g64_1L_r4_loop_slc" in by_a
            and "ane_lut4_g64_1L_r4_loop" in by_a
            and "ane_lut2_g64_1L_r4_loop" in by_a
            and float(by_a["metal_lut4_g64_1L_r4_loop_slc"]["dcs_x_pass_w"]) < 0.65
            and float(by_a["metal_lut2_g64_1L_r4_loop_slc"]["dcs_x_pass_w"]) < 0.35
            and float(by_a["ane_lut4_g64_1L_r4_loop"]["dcs_x_pass_w"]) > 0.98
            and float(by_a["ane_lut2_g64_1L_r4_loop"]["dcs_x_pass_w"]) > 0.98
        )
        p6_ok = all(
            r["gpuph_p6_locked"] == "True"
            for r in rows
            if r["engine"] == "Metal_GPU_32c"
        )
        _add_check(checks, "data_exp_b_3zone_slc_vs_ane", slc_ok and len(proj) >= 5, f"arms={len(rows)}, proj={len(proj)}")
        _add_check(checks, "data_exp_b_metal_gpuph_p6_lock", p6_ok, "all Metal GPU arms locked at GPUPH P6 (1296 MHz)")
    else:
        _add_check(checks, "data_exp_b_3zone_slc_vs_ane", False, "missing Exp B CSVs")

    # 5. Exp C: 3-engine braided layer + WD-CSD v5 FP64 certificate audit
    ec_j = DATA_DIR / "exp_c_3engine_braid.json"
    ec_c = DATA_DIR / "exp_c_3engine_braid.csv"
    if ec_j.is_file() and ec_c.is_file():
        d = json.loads(ec_j.read_text(encoding="utf-8"))
        aud = d["wdcsd_audit"]
        rows = _read_csv(ec_c)
        cert_ok = (
            aud["fp64_modeA_violations"] == 0
            and aud["fp64_modeB_violations"] == 0
            and float(aud["fp64_min_anchor_slack"]) > 0.0
            and float(aud["metal_gather_max_fp64_err"]) < 1e-3
        )
        by_a = {r["arm"]: r for r in rows}
        pre_all = by_a.get("pre_5_3engine_braid_all")
        tf_ok = pre_all is not None and float(pre_all["combined_tflops"]) > 15.0
        p1 = d.get("pipeline_1to1", {})
        # Require 64 matched layers across all 3 engines, fast split-K Metal (< 1.5 ms/layer = < 96 ms/64L), and > 1.2x speedup!
        p1_ok = (
            int(p1.get("n_layers_matched", 0)) == 64
            and int(p1.get("amx_layers_done", 0)) == 64
            and int(p1.get("gpu_layers_done", 0)) == 64
            and int(p1.get("ane_layers_done", 0)) == 64
            and float(p1.get("serial_gpu_ms", 1e9)) < 96.0
            and float(p1.get("speedup_vs_serial", 0.0)) > 1.20
        )
        _add_check(
            checks,
            "data_exp_c_wdcsd_fp64_audit",
            cert_ok,
            f"violA={aud['fp64_modeA_violations']}, violB={aud['fp64_modeB_violations']}, "
            f"slack={aud['fp64_min_anchor_slack']:.4f}, gather_err={aud['metal_gather_max_fp64_err']:.2e}",
        )
        _add_check(
            checks,
            "data_exp_c_3engine_combined_tflops",
            tf_ok,
            f"prefill_3engine_tflops={pre_all['combined_tflops'] if pre_all else 'NA'}",
        )
        _add_check(
            checks,
            "data_exp_c_1to1_causal_pipeline",
            p1_ok,
            f"matched={p1.get('n_layers_matched')}, speedup={p1.get('speedup_vs_serial')}",
        )
    else:
        _add_check(checks, "data_exp_c_wdcsd_fp64_audit", False, "missing Exp C outputs")


def verify_sha256sums(checks: list[dict[str, Any]]) -> None:
    sums_p = ROOT / "SHA256SUMS"
    if not sums_p.is_file():
        _add_check(checks, "sha256sums_verified", False, "SHA256SUMS not yet generated")
        return
    lines = [ln.strip() for ln in sums_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    mismatches: list[str] = []
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) != 2:
            mismatches.append(f"bad_line:{ln[:30]}")
            continue
        digest, rel = parts[0], parts[1].lstrip("*")
        fpath = ROOT / rel
        if not fpath.is_file():
            mismatches.append(f"missing:{rel}")
            continue
        got = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if got != digest:
            mismatches.append(f"mismatch:{rel}")
    _add_check(checks, "sha256sums_verified", len(lines) > 0 and len(mismatches) == 0, f"files={len(lines)}, bad={mismatches[:5]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Wave-5 Priority 2 ANE SphereMap artifacts")
    ap.add_argument("--out-json", default=None, help="Optional deterministic JSON summary path")
    args = ap.parse_args(argv)

    checks: list[dict[str, Any]] = []
    verify_exact_math_identities(checks)
    verify_hygiene(checks)
    verify_datasets(checks)
    verify_sha256sums(checks)

    passed = sum(1 for c in checks if c["ok"])
    failed = [c["check"] for c in checks if not c["ok"]]
    report = {
        "suite": "wave5_priority2_ane_spheremap",
        "total_checks": len(checks),
        "passed": passed,
        "failed_count": len(failed),
        "failed": failed,
        "checks": checks,
    }
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out_json:
        Path(args.out_json).write_text(encoded, encoding="utf-8")
    else:
        sys.stdout.write(encoded)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
