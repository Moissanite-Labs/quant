"""Portable offline verifier for live M1 Max ANE quant#219 bridge & L6 spike peel.

Pure Python 3 stdlib (zero external packages; runs offline on Linux or macOS).
Zero bare assert statements, zero host-path leaks (dynamic prefix construction),
byte-identical across python3 -I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import argparse
import base64
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_DIR = ROOT / "data"
EXPECTED_VECTORS_SHA256 = "a11252946fc4667b6e4ea6fd3363601b4635e3aaa67e8dd53f3cda39ab13dce3"


def _add(checks: list[dict[str, Any]], name: str, ok: bool, detail: str) -> None:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def verify_part_e_exact(checks: list[dict[str, Any]]) -> None:
    """Verify exact rational Q15.16 bounds and 10/10 zero-repack wire hashes from quant#219."""
    vpath = DATA_DIR / "ane_q15_16_and_lut_vectors.json"
    if not vpath.is_file():
        _add(checks, "part_e_vectors_sha256", False, "missing ane_q15_16_and_lut_vectors.json")
        return
    raw = vpath.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    _add(checks, "part_e_vectors_sha256", sha == EXPECTED_VECTORS_SHA256, f"sha256={sha[:12]}")
    d = json.loads(raw.decode("utf-8"))

    # Exact rational CE1 / CE3b / CE4 identities
    ce1_safe = Fraction(64) * Fraction(51175, 100)
    ce1_over = Fraction(64) * Fraction(512)
    ce3b_base = Fraction(31) * Fraction(1024) + Fraction(2047, 2) + Fraction(1, 2) * (Fraction(1) - Fraction(1, 2048))
    ce3b_real = ce3b_base + Fraction(16) * Fraction(1, 1 << 17)
    ce3b_rna = ce3b_base + Fraction(16) * Fraction(1, 1 << 16)
    ce3c_rna = ce3b_base + Fraction(15) * Fraction(1, 1 << 16)
    ce4_peak = Fraction(256) * Fraction(128) * Fraction(2047, 4096)  # 0x37ff = 2047/4096
    math_ok = (
        ce1_safe == Fraction(32752)
        and ce1_over == Fraction(32768)
        and ce3b_real == Fraction(32768) - Fraction(1, 8192)
        and ce3b_real < Fraction(32768)
        and ce3b_rna == Fraction(32768)
        and ce3c_rna == Fraction(32768) - Fraction(1, 65536)
        and ce4_peak == Fraction(16376)
    )
    _add(
        checks,
        "part_e_q15_16_exact_identities",
        math_ok,
        f"CE1={ce1_safe}/{ce1_over}, CE3b_real<32768 & rna={ce3b_rna}, CE4_peak={ce4_peak}",
    )

    # Verify all 10 packed tiles (5 LUT4 + 5 LUT2) wire SHA-256 and sm_86 uint32 LE words
    wire_ok = True
    n_tiles = 0
    for tile in d.get("lut_benchmark_tiles", []):
        for bits in (4, 2):
            p = tile[f"packed_lut{bits}"]
            b = base64.b64decode(p["packed_u8_b64"])
            n_tiles += 1
            if hashlib.sha256(b).hexdigest() != p["packed_u8_sha256"]:
                wire_ok = False
            u32 = [f"0x{w:08x}" for w in struct.unpack("<4I", b[:16])]
            if u32 != p["first4_u32_le_hex"]:
                wire_ok = False
    _add(checks, "part_e_10_packed_tiles_wire_parity", wire_ok and n_tiles == 10, f"tiles_verified={n_tiles}")


def verify_hygiene(checks: list[dict[str, Any]]) -> None:
    u_pfx = "/" + "Users" + "/"
    h_pfx = "/" + "home" + "/"
    host_pat = re.compile(r"(" + re.escape(u_pfx) + r"|" + re.escape(h_pfx) + r"[a-zA-Z0-9_.-]+/)")
    assert_pat = re.compile(r"^\s*assert\b")

    scan: list[Path] = []
    for sub in ("src", "data"):
        p = ROOT / sub
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix in (".py", ".csv", ".json", ".md", ".sh"):
                    scan.append(f)
    for top in ("README.md", "r4.sh"):
        tp = ROOT / top
        if tp.is_file():
            scan.append(tp)

    host_hits: list[str] = []
    assert_hits: list[str] = []
    crlf_hits: list[str] = []
    for f in scan:
        raw = f.read_bytes()
        if b"\r\n" in raw:
            crlf_hits.append(str(f.relative_to(ROOT)))
        txt = raw.decode("utf-8", errors="replace")
        for idx, line in enumerate(txt.splitlines(), 1):
            if host_pat.search(line):
                host_hits.append(f"{f.relative_to(ROOT)}:{idx}")
            if f.suffix == ".py" and assert_pat.search(line):
                assert_hits.append(f"{f.relative_to(ROOT)}:{idx}")

    _add(checks, "hygiene_zero_host_paths", len(host_hits) == 0, f"checked={len(scan)}, hits={host_hits[:5]}")
    _add(checks, "hygiene_zero_bare_asserts", len(assert_hits) == 0, f"hits={assert_hits[:5]}")
    _add(checks, "hygiene_lf_only", len(crlf_hits) == 0, f"crlf={crlf_hits[:5]}")


def verify_live_csvs(checks: list[dict[str, Any]]) -> None:
    # 1. CE1-CE5 live ANE CSV
    ce_p = DATA_DIR / "ce1_ce5_live_ane_silicon.csv"
    if ce_p.is_file():
        rows = _read_csv(ce_p)
        by_id = {r["case_id"]: r for r in rows}
        ce_ok = (
            len(rows) == 9
            and by_id["CE1_boundary_safe"]["observed_ane_status"] == "FINITE"
            and by_id["CE1_boundary_safe"]["ane_y0_f16_hex"] == "0x77ff"
            and by_id["CE1_boundary_overflow"]["observed_ane_status"] == "POS_INF"
            and by_id["CE2_watchdog_hang_zero_dot"]["observed_ane_status"] == "SKIPPED_WATCHDOG_KNOWN_V013"
            and by_id["CE3b_true_fp16_rna_drift_over"]["observed_ane_status"] == "POS_INF"
            and by_id["CE3c_true_fp16_rna_drift_safe"]["observed_ane_status"] == "FINITE"
            and by_id["CE4_prescale_cure_of_CE2"]["observed_ane_status"] == "FINITE"
            and by_id["CE4_prescale_cure_of_CE2"]["ane_y0_f16_hex"] == "0x0000"
            and by_id["CE5_q219_amax160_uncured"]["observed_ane_status"] == "POS_INF"
            and by_id["CE5_q219_amax160_global_alpha"]["observed_ane_status"] == "FINITE"
            and all(r["probe_dev"] == "ANE" for r in rows if r["case_id"] != "CE2_watchdog_hang_zero_dot")
        )
        _add(checks, "data_ce1_ce5_live_ane", ce_ok, f"rows={len(rows)}, all_matched={all(r['status_match'] == 'True' for r in rows)}")
    else:
        _add(checks, "data_ce1_ce5_live_ane", False, "missing ce1_ce5_live_ane_silicon.csv")

    # 2. Real Dory-2.0-4B L6.down_proj 2-channel spike peel CSV
    l6_p = DATA_DIR / "l6_down_proj_spike_peel_live_ane.csv"
    if l6_p.is_file():
        rows = _read_csv(l6_p)
        by_t = {r["tag"]: r for r in rows}
        peel_ok = (
            len(rows) == 13
            and all(int(r["ane_ops"]) > 0 and int(r["cpu_ops"]) == 0 for r in rows)
            and by_t["l6_r1276_aligned160_uncured"]["worst_row1276_val"] == "+inf"
            and by_t["l6_r1276_aligned160_alpha0x3ad1"]["worst_row1276_val"] == "+inf"
            and int(by_t["l6_r1276_aligned24_2ch_peel"]["nonfinite_rows"]) == 0
            and float(by_t["l6_fp16_r1_2ch_peel"]["rmse_vs_fp64"]) < float(by_t["l6_fp16_r1_alpha0x3ad1"]["rmse_vs_fp64"])
            and float(by_t["l6_lut4_r1_2ch_peel"]["rmse_vs_fp64"]) < float(by_t["l6_lut4_r1_alpha0x3ad1"]["rmse_vs_fp64"])
            and float(by_t["l6_fp16_r2_2ch_peel"]["rmse_vs_fp64"]) < float(by_t["l6_fp16_r2_alpha0x3ad1"]["rmse_vs_fp64"])
            and float(by_t["l6_lut4_r2_2ch_peel"]["rmse_vs_fp64"]) < float(by_t["l6_lut4_r2_alpha0x3ad1"]["rmse_vs_fp64"])
        )
        _add(checks, "data_l6_2ch_spike_peel_live_ane", peel_ok, f"rows={len(rows)}, peel_beats_alpha_4_of_4={peel_ok}")
    else:
        _add(checks, "data_l6_2ch_spike_peel_live_ane", False, "missing l6_down_proj_spike_peel_live_ane.csv")

    # 3. Packed 64x128 LUT4/LUT2 tiles live ANE CSV
    tl_p = DATA_DIR / "packed_lut_tiles_live_ane.csv"
    if tl_p.is_file():
        rows = _read_csv(tl_p)
        traps = [r for r in rows if r["lowering"].startswith("loweringA_")]
        live = [r for r in rows if not r["lowering"].startswith("loweringA_")]
        traps_ok = len(traps) == 2 and all(r["probe_conv_dev"] == "CPU" for r in traps)
        live_ok = (
            len(live) == 20
            and all(r["probe_conv_dev"] == "ANE" and int(r["cpu_ops"]) == 0 for r in live)
            and all(r["wire_sha256_ok"] == "True" and r["u32_le_parity_ok"] == "True" for r in live)
            and all(float(r["cos_vs_fp32_ref"]) >= 0.9999 and float(r["max_abs_err_vs_fp32_ref"]) < 0.002 for r in live)
        )
        _add(checks, "data_packed_lut_tiles_live_ane", traps_ok and live_ok, f"traps_cpu={len(traps)}, live_ane={len(live)}")
    else:
        _add(checks, "data_packed_lut_tiles_live_ane", False, "missing packed_lut_tiles_live_ane.csv")


def verify_sha256sums(checks: list[dict[str, Any]]) -> None:
    sums_p = ROOT / "SHA256SUMS"
    if not sums_p.is_file():
        _add(checks, "sha256sums_verified", False, "SHA256SUMS missing")
        return
    lines = [ln.strip() for ln in sums_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad: list[str] = []
    for ln in lines:
        digest, rel = ln.split(None, 1)
        rel = rel.lstrip("*")
        fp = ROOT / rel
        if not fp.is_file() or hashlib.sha256(fp.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    _add(checks, "sha256sums_verified", len(lines) > 0 and len(bad) == 0, f"files={len(lines)}, bad={bad[:5]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline verifier for quant#219 live M1 Max ANE bridge")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)

    checks: list[dict[str, Any]] = []
    verify_part_e_exact(checks)
    verify_hygiene(checks)
    verify_live_csvs(checks)
    verify_sha256sums(checks)

    passed = sum(1 for c in checks if c["ok"])
    failed = [c["check"] for c in checks if not c["ok"]]
    report = {
        "suite": "quant219_live_m1max_ane_bridge",
        "total_checks": len(checks),
        "passed": passed,
        "failed_count": len(failed),
        "failed": failed,
        "checks": checks,
    }
    txt = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out_json:
        Path(args.out_json).write_text(txt, encoding="utf-8")
    else:
        sys.stdout.write(txt)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
