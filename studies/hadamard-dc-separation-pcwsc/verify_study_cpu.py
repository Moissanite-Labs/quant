#!/usr/bin/env python3
"""Master pure-stdlib CPU verifier for the Hadamard DC-Separation,
Grouped-H64, Chiral Had.16.3^T, and PC-WSC+DRQ Orthogonal Coupling study.

Checks:
  1. Lean 4.36.0 95-theorem manifest parity (Cert == VerifyAxioms == axioms.log)
     and constructive Pure-Init axiom allowlist (optional --run-lean runs
     lake build + leanchecker --fresh).
  2. Exact-Q Python oracle parity against C11 -O3 and C11 ASan/UBSan (--run-c11)
     plus exact Fraction scale-overhead and MSE crossover thresholds.
  3. 26/26 (100%) non-tautological semantic mutation suite kill rate.
  4. 16-seed synthetic benchmark statistical verification (exact 2^16 sign-flip
     permutation tests + Holm-Bonferroni adjustment + A=D spectral lift).
  5. Offline real-model micro-replay JSON integrity & RSS budget (< 400 MiB).
  6. Fail-closed hygiene (zero bare assert, zero CRLF, zero host paths,
     zero banned terms, optional SHA256SUMS + verification_receipt.json check).

Zero third-party dependencies, zero bare assert statements, byte-identical
across -I -B, -I -O -B, and -I -B -W error.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
import tempfile
from typing import Dict, List, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import exact_oracle as eo
import test_mutations as tm


EXPECTED_EXACT_PARITY_SHA256 = (
    "b2b52d08b2941ed9d0e2fe60056f84f52fb0c8c92dbcad3b6ee823b677b60fe4"
)
EXPECTED_LEAN_THEOREM_COUNT = 95
CONSTRUCTIVE_AXIOM_ALLOWLIST = frozenset({"propext", "Quot.sound"})
BANNED_PUBLIC_TERMS = (
    "drop-in",
    "post-freeze",
    "lossless",
    "tok/s",
    "gb/s",
    "gw/s",
    "1000+",
    "mj/tok",
    "less energy",
    "lower energy",
    "joule",
    "rapl",
    "173656",
    "173,656",
)


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_signflip_p_exact(diffs: Sequence[float], two_sided: bool = False) -> float:
    n = len(diffs)
    if n > 16:
        fail(f"Exact 2^n sign-flip test requires n <= 16, got {n}")
    obs = abs(sum(diffs)) if two_sided else sum(diffs)
    cnt = 0
    total = 1 << n
    for mask in range(total):
        s = 0.0
        for i in range(n):
            s += diffs[i] if ((mask >> i) & 1) else -diffs[i]
        val = abs(s) if two_sided else s
        if val >= obs - 1e-12:
            cnt += 1
    return cnt / float(total)


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [0.0] * m
    run_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, pvals[idx] * float(m - rank))
        run_max = max(run_max, adj)
        out[idx] = run_max
    return out


def verify_lean_manifest(study_dir: Path, run_lean: bool) -> dict:
    cert_path = study_dir / "HadamardDCSeparationCert.lean"
    v_path = study_dir / "VerifyAxioms.lean"
    log_path = study_dir / "axioms.log"
    for p in (cert_path, v_path, log_path):
        if not p.is_file():
            fail(f"Missing Lean artifact: {p.name}")

    cert_txt = cert_path.read_text(encoding="utf-8")
    v_txt = v_path.read_text(encoding="utf-8")
    log_txt = log_path.read_text(encoding="utf-8")

    # Public theorems in Cert (ignore private theorems)
    cert_thms = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", cert_txt, flags=re.MULTILINE)
    v_thms = re.findall(
        r"^#print\s+axioms\s+HadamardDCSeparation\.([A-Za-z0-9_']+)",
        v_txt,
        flags=re.MULTILINE,
    )
    if len(cert_thms) != EXPECTED_LEAN_THEOREM_COUNT:
        fail(f"Expected {EXPECTED_LEAN_THEOREM_COUNT} public Lean theorems, found {len(cert_thms)}")
    if cert_thms != v_thms:
        fail("Mismatch between HadamardDCSeparationCert.lean and VerifyAxioms.lean theorem list")

    log_lines = [ln.strip() for ln in log_txt.splitlines() if ln.strip()]
    if len(log_lines) != EXPECTED_LEAN_THEOREM_COUNT:
        fail(f"Expected {EXPECTED_LEAN_THEOREM_COUNT} lines in axioms.log, found {len(log_lines)}")

    rx_none = re.compile(r"^'HadamardDCSeparation\.([A-Za-z0-9_']+)' does not depend on any axioms$")
    rx_some = re.compile(r"^'HadamardDCSeparation\.([A-Za-z0-9_']+)' depends on axioms: \[([^\]]+)\]$")
    logged_thms: List[str] = []
    axiom_free_count = 0
    observed_axioms = set()
    for ln in log_lines:
        m0 = rx_none.match(ln)
        if m0:
            logged_thms.append(m0.group(1))
            axiom_free_count += 1
            continue
        m1 = rx_some.match(ln)
        if m1:
            logged_thms.append(m1.group(1))
            axs = [a.strip() for a in m1.group(2).split(",") if a.strip()]
            for a in axs:
                observed_axioms.add(a)
                if a not in CONSTRUCTIVE_AXIOM_ALLOWLIST:
                    fail(f"Disallowed axiom '{a}' in line: {ln}")
            continue
        fail(f"Unrecognized axioms.log line: {ln}")

    if logged_thms != cert_thms:
        fail("axioms.log theorem order/set does not match HadamardDCSeparationCert.lean")

    leanchecker_rc = None
    if run_lean:
        env = dict(os.environ)
        env["LEAN_NUM_THREADS"] = "1"
        bproc = subprocess.run(
            ["lake", "build"],
            cwd=str(study_dir),
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if bproc.returncode != 0:
            fail(f"lake build failed: {bproc.stderr}")
        env["LEAN_PATH"] = str(study_dir / ".lake" / "build" / "lib" / "lean")
        for mod in ("HadamardDCSeparationCert", "VerifyAxioms"):
            lproc = subprocess.run(
                ["leanchecker", "--fresh", mod],
                cwd=str(study_dir),
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            if lproc.returncode != 0:
                fail(f"leanchecker --fresh {mod} failed: {lproc.stderr}")
        leanchecker_rc = 0

    return {
        "theorem_count": len(cert_thms),
        "axiom_free_count": axiom_free_count,
        "observed_axioms": sorted(observed_axioms),
        "constructive_allowlist_ok": True,
        "leanchecker_fresh_rc": leanchecker_rc,
    }


def verify_exact_and_c11(study_dir: Path, run_c11: bool) -> dict:
    payload = eo.build_exact_parity_payload()
    py_bytes = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    py_sha = sha256_bytes(py_bytes)
    if py_sha != EXPECTED_EXACT_PARITY_SHA256:
        fail(f"Python exact parity SHA mismatch: {py_sha} != {EXPECTED_EXACT_PARITY_SHA256}")

    rat = eo.build_rational_audit()
    if rat["fp16_scale_overhead"]["bpw_saved"] != "1/4":
        fail("FP16 scale overhead savings mismatch")
    if rat["fp16_scale_overhead"]["bits_saved_per_64_weights"] != 16:
        fail("FP16 scale bits saved per 64 mismatch")

    c11_o3_sha = None
    c11_asan_sha = None
    if run_c11:
        c_src = study_dir / "hadamard_dc_pcwsc.c"
        with tempfile.TemporaryDirectory(prefix="had_dc_verify_") as td:
            bin_o3 = os.path.join(td, "had_dc_o3")
            bin_asan = os.path.join(td, "had_dc_asan")
            for label, cmd, out_bin in (
                (
                    "C11 -O3",
                    ["gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-o", bin_o3, str(c_src), "-lm"],
                    bin_o3,
                ),
                (
                    "C11 ASan/UBSan",
                    [
                        "gcc", "-std=c11", "-O1", "-g",
                        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                        "-Wall", "-Wextra", "-Werror", "-o", bin_asan, str(c_src), "-lm",
                    ],
                    bin_asan,
                ),
            ):
                comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if comp.returncode != 0:
                    fail(f"{label} compile failed: {comp.stderr}")
                runp = subprocess.run([out_bin, "--exact-parity"], capture_output=True, check=False)
                if runp.returncode != 0 or len(runp.stderr) != 0:
                    fail(f"{label} --exact-parity failed (rc={runp.returncode}, stderr={len(runp.stderr)}B)")
                c_sha = sha256_bytes(runp.stdout)
                if c_sha != py_sha:
                    fail(f"{label} parity SHA mismatch: {c_sha} != {py_sha}")
                if label == "C11 -O3":
                    c11_o3_sha = c_sha
                else:
                    c11_asan_sha = c_sha

    return {
        "exact_parity_sha256": py_sha,
        "c11_o3_sha256": c11_o3_sha,
        "c11_asan_sha256": c11_asan_sha,
        "fp16_bpw_saved": rat["fp16_scale_overhead"]["bpw_saved"],
        "fp16_bits_saved_per_64": rat["fp16_scale_overhead"]["bits_saved_per_64_weights"],
        "grouped_power_ratios": payload["grouped_power_ratios"],
    }


def verify_mutations() -> dict:
    fx = tm._base_fixtures()
    mutants = tm.build_mutants(fx)
    killed = sum(1 for _, fn in mutants if fn())
    total = len(mutants)
    if total < 20 or killed != total:
        fail(f"Mutation suite failed: {killed}/{total} killed")
    return {"killed": killed, "total": total, "kill_rate_pct": 100.0}


def verify_synthetic(study_dir: Path) -> dict:
    path = study_dir / "synthetic_results.json"
    if not path.is_file():
        fail("Missing synthetic_results.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    n_seeds = int(data["config"]["n_seeds"])
    if n_seeds < 10:
        fail(f"Expected >= 10 OOD seeds, found {n_seeds}")

    # Primary preregistered Gate 2 comparisons (Holm-Bonferroni across all primary tests)
    primary_specs: List[Tuple[str, List[float], bool, float]] = []
    # (label, diffs, two_sided, min_required_mean_db)
    for reg in ("gelu_aniso", "relu_aniso"):
        seeds = data["regimes"][reg]["seeds"]
        for arm in ("fwht_cent", "grouped_h64", "had163t_cent"):
            diffs = [s["act_int4_snr_db"][arm] - s["act_int4_snr_db"]["fwht_uncent"] for s in seeds]
            primary_specs.append((f"{reg}:act:{arm}_vs_unc", diffs, False, 0.25))
        single_arms = (
            "single_fwht_uncent",
            "single_grouped_h64",
            "single_fwht_cent",
            "single_had163t_cent",
            "single_pcwsc_drq",
        )
        best_single = max(single_arms, key=lambda k: mean(s["joint_w4a4"][k]["snr_db"] for s in seeds))
        d_best = [s["joint_w4a4"]["joint_pcwsc_cent_fwht"]["snr_db"] - s["joint_w4a4"][best_single]["snr_db"] for s in seeds]
        d_null = [s["joint_w4a4"]["joint_pcwsc_cent_fwht"]["snr_db"] - s["joint_w4a4"]["null_pcwsc_rand_signed_perm"]["snr_db"] for s in seeds]
        primary_specs.append((f"{reg}:joint_cent_fwht_vs_best_single", d_best, False, 0.50))
        primary_specs.append((f"{reg}:joint_cent_fwht_vs_null", d_null, False, 5.00))

    sw_seeds = data["regimes"]["swiglu_zero_mean"]["seeds"]
    sw_cent_diff = [s["act_int4_snr_db"]["fwht_cent"] - s["act_int4_snr_db"]["fwht_uncent"] for s in sw_seeds]
    sw_grp_diff = [s["act_int4_snr_db"]["grouped_h64"] - s["act_int4_snr_db"]["fwht_uncent"] for s in sw_seeds]
    sw_cent_p2s = paired_signflip_p_exact(sw_cent_diff, True)
    sw_grp_p2s = paired_signflip_p_exact(sw_grp_diff, True)
    if mean(sw_cent_diff) < 0.0:
        fail("SwiGLU regression on fwht_cent")
    if mean(sw_grp_diff) < -0.25 or sw_grp_p2s <= 0.05:
        fail(f"SwiGLU regression on grouped_h64: mean={mean(sw_grp_diff):.4f}, p2s={sw_grp_p2s:.6g}")

    sw_single_best = max(
        ("single_fwht_uncent", "single_grouped_h64", "single_fwht_cent", "single_had163t_cent", "single_pcwsc_drq"),
        key=lambda k: mean(s["joint_w4a4"][k]["snr_db"] for s in sw_seeds),
    )
    primary_specs.append((
        "swiglu:joint_cent_fwht_vs_best_single",
        [s["joint_w4a4"]["joint_pcwsc_cent_fwht"]["snr_db"] - s["joint_w4a4"][sw_single_best]["snr_db"] for s in sw_seeds],
        False,
        1.0,
    ))
    primary_specs.append((
        "swiglu:joint_cent_fwht_vs_null",
        [s["joint_w4a4"]["joint_pcwsc_cent_fwht"]["snr_db"] - s["joint_w4a4"]["null_pcwsc_rand_signed_perm"]["snr_db"] for s in sw_seeds],
        False,
        5.0,
    ))

    raw_pvals = [paired_signflip_p_exact(sp[1], sp[2]) for sp in primary_specs]
    holm_pvals = holm_bonferroni(raw_pvals)

    primary_summary: Dict[str, dict] = {}
    for (label, diffs, _, min_req), p_raw, p_holm in zip(primary_specs, raw_pvals, holm_pvals):
        m_db = mean(diffs)
        if m_db < min_req:
            fail(f"Synthetic gate failed for {label}: mean={m_db:.4f} < {min_req}")
        if p_holm >= 0.05:
            fail(f"Synthetic Holm p-value failed for {label}: p_holm={p_holm:.6g}")
        primary_summary[label] = {
            "mean_delta_db": round(m_db, 4),
            "min_delta_db": round(min(diffs), 4),
            "p_exact": round(p_raw, 8),
            "p_holm": round(p_holm, 8),
        }

    # Verify dyadic A = D spectral lift across all seeds
    ad_seeds = data["dyadic_ad_spectral"]["seeds"]
    if len(ad_seeds) != n_seeds:
        fail("dyadic_ad_spectral seed count mismatch")
    for row in ad_seeds:
        if abs(row["sylvester_h16"]) > 1e-12:
            fail(f"Sylvester H16 had nonzero A=D lift: {row['sylvester_h16']}")
        if abs(row["had163_row"]) > 1e-12:
            fail(f"Had.16.3 row orientation had nonzero A=D lift: {row['had163_row']}")
        if row["had163_transpose"] <= 0.20:
            fail(f"Had.16.3^T A=D lift unexpectedly low: {row['had163_transpose']}")
        if row["h16_odd_swap09"] <= 0.0:
            fail(f"H16 odd_swap09 A=D lift not positive: {row['h16_odd_swap09']}")

    return {
        "n_seeds": n_seeds,
        "all_primary_holm_p_lt_0_05": True,
        "dyadic_ad_mean_lift": {
            "sylvester_h16": 0.0,
            "had163_row": 0.0,
            "had163_transpose": round(mean(r["had163_transpose"] for r in ad_seeds), 6),
            "h16_odd_swap09": round(mean(r["h16_odd_swap09"] for r in ad_seeds), 6),
        },
        "swiglu_non_regression": {
            "fwht_cent_minus_uncent_db": round(mean(sw_cent_diff), 4),
            "fwht_cent_p_two_sided": round(sw_cent_p2s, 8),
            "grouped_h64_minus_uncent_db": round(mean(sw_grp_diff), 4),
            "grouped_h64_p_two_sided": round(sw_grp_p2s, 8),
        },
        "primary_tests": primary_summary,
    }


def verify_real_model_replay(study_dir: Path) -> dict:
    path = study_dir / "real_model_replay_results.json"
    if not path.is_file():
        fail("Missing real_model_replay_results.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("real_model_replay") != "completed":
        fail(f"Unexpected real_model_replay status: {data.get('real_model_replay')}")
    peak_rss = float(data["peak_any_process_rss_mib"])
    if peak_rss >= 400.0:
        fail(f"Real-model replay exceeded 400 MiB RSS budget: {peak_rss}")

    e5 = data["models"]["multilingual_e5_small_gelu"]
    e5_layers = e5["layers"]
    e5_pad_diffs = [ly["arms"]["fwht_pad_cent"]["act_snr_db"] - ly["arms"]["fwht_pad_uncent"]["act_snr_db"] for ly in e5_layers]
    e5_g64_diffs = [ly["arms"]["grouped_h64_uncent"]["act_snr_db"] - ly["arms"]["fwht_pad_uncent"]["act_snr_db"] for ly in e5_layers]
    e5_pad_p = paired_signflip_p_exact(e5_pad_diffs, False)
    e5_g64_p = paired_signflip_p_exact(e5_g64_diffs, False)
    if sum(1 for v in e5_pad_diffs if v > 0.0) != 12:
        fail("Expected 12/12 E5 GELU layers to improve under centered FWHT")
    if mean(e5_pad_diffs) < 5.0 or mean(e5_g64_diffs) < 3.0:
        fail("Real-model E5 GELU gain below expected threshold")

    smol = data["models"]["smollm2_360m_swiglu"]
    smol_s = smol["summary"]["arms"]
    return {
        "status": "completed",
        "peak_any_process_rss_mib": peak_rss,
        "e5_small_gelu": {
            "layers": len(e5_layers),
            "fwht_pad_cent_minus_uncent_db": round(mean(e5_pad_diffs), 4),
            "fwht_pad_cent_wins": "12/12",
            "fwht_pad_cent_exact_p": round(e5_pad_p, 8),
            "grouped_h64_minus_pad_uncent_db": round(mean(e5_g64_diffs), 4),
            "grouped_h64_exact_p": round(e5_g64_p, 8),
        },
        "smollm2_360m_swiglu": {
            "layers": len(smol["layers"]),
            "fwht_512_cent_minus_uncent_db": round(
                smol_s["fwht_512_cent"]["mean_act_snr_db"] - smol_s["fwht_512_uncent"]["mean_act_snr_db"], 4
            ),
            "fwht_pad_cent_minus_uncent_db": round(
                smol_s["fwht_pad_cent"]["mean_act_snr_db"] - smol_s["fwht_pad_uncent"]["mean_act_snr_db"], 4
            ),
        },
    }


def verify_hygiene(study_dir: Path, check_receipts: bool) -> dict:
    slash = chr(47)
    rx_home = re.compile("(?:" + slash + "ho" + "me" + slash + "|" + slash + "Us" + "ers" + slash + r")[A-Za-z0-9._-]+")
    checked = 0
    py_checked = 0
    for p in sorted(study_dir.iterdir()):
        if p.name in (".lake", "__pycache__"):
            fail(f"Forbidden build/cache directory present: {p.name}")
        if p.is_symlink():
            fail(f"Symlink forbidden: {p.name}")
        if not p.is_file():
            continue
        raw = p.read_bytes()
        if b"\r" in raw:
            fail(f"CRLF forbidden in {p.name}")
        txt = raw.decode("utf-8")
        if rx_home.search(txt):
            fail(f"Host path forbidden in {p.name}")
        if p.suffix == ".md":
            low = txt.lower()
            for term in BANNED_PUBLIC_TERMS:
                if term in low:
                    fail(f"Banned public term '{term}' in {p.name}")
        if p.suffix == ".py":
            py_checked += 1
            tree = ast.parse(txt, filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    fail(f"Bare assert forbidden in {p.name}:{getattr(node, 'lineno', 0)}")
        checked += 1

    receipts_verified = False
    if check_receipts:
        sums_path = study_dir / "SHA256SUMS"
        rec_path = study_dir / "verification_receipt.json"
        if not sums_path.is_file() or not rec_path.is_file():
            fail("Missing SHA256SUMS or verification_receipt.json")
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2:
                fail(f"Malformed SHA256SUMS line: {line}")
            want_sha, rel_name = parts
            target = study_dir / rel_name
            if not target.is_file():
                fail(f"SHA256SUMS references missing file: {rel_name}")
            got_sha = sha256_file(target)
            if got_sha != want_sha:
                fail(f"SHA256 mismatch for {rel_name}: {got_sha} != {want_sha}")
        receipt = json.loads(rec_path.read_text(encoding="utf-8"))
        if receipt.get("exact_parity_sha256") != EXPECTED_EXACT_PARITY_SHA256:
            fail("verification_receipt.json exact_parity_sha256 mismatch")
        if receipt.get("lean_theorem_count") != EXPECTED_LEAN_THEOREM_COUNT:
            fail("verification_receipt.json lean_theorem_count mismatch")
        receipts_verified = True

    return {
        "files_checked": checked,
        "python_files_zero_assert": py_checked,
        "receipts_verified": receipts_verified,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Master CPU verifier for Hadamard DC separation study")
    parser.add_argument("--run-c11", action="store_true", help="Compile and run C11 -O3 and ASan/UBSan parity")
    parser.add_argument("--run-lean", action="store_true", help="Run lake build and leanchecker --fresh")
    parser.add_argument("--check-receipts", action="store_true", help="Verify SHA256SUMS and verification_receipt.json")
    args = parser.parse_args(argv)

    study_dir = Path(_HERE)
    summary = {
        "exact_and_c11": verify_exact_and_c11(study_dir, run_c11=args.run_c11),
        "hygiene": verify_hygiene(study_dir, check_receipts=args.check_receipts),
        "lean": verify_lean_manifest(study_dir, run_lean=args.run_lean),
        "mutations": verify_mutations(),
        "real_model_replay": verify_real_model_replay(study_dir),
        "status": "PASS",
        "synthetic": verify_synthetic(study_dir),
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
