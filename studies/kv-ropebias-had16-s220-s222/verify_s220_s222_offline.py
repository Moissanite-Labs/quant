#!/usr/bin/env python3
"""Unified offline CPU verifier for the S220-S222 Linear-RoPE 2-bit / 2.56-bit KV-cache suite.

Pure Python stdlib (zero GPU, zero PyTorch, zero bare asserts). Runs identically under
-I -B, -I -O -B, and -I -B -W error.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent

TRACKS = (
    ("S220", "s220_kv2bit_ropebias", "run_s220_kv2bit_ropebias.py", "PARTIAL_UNLOCK"),
    ("S221", "s221_kv2bit_perch_negative", "run_s221_kv2bit_perch.py", "FALSIFIED"),
    ("S222", "s222_kv_asym_k3v2", "run_s222_kv_asym_k3v2.py", "PARTIAL_UNLOCK"),
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_exact_rope_and_bpw_invariants() -> dict[str, Any]:
    """Independent exact-Q verification of Linear-RoPE decomposition and bitwidth accounting."""
    # Exact Pythagorean rotation R(theta) = [[3/5, -4/5], [4/5, 3/5]] in SO(2, Q)
    c, s = Fraction(3, 5), Fraction(4, 5)
    _require(c * c + s * s == 1, "Rotation not orthogonal")

    def rot(v: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        return (c * v[0] - s * v[1], s * v[0] + c * v[1])

    def rot_t(v: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        return (c * v[0] + s * v[1], -s * v[0] + c * v[1])

    def dot(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * b[0] + a[1] * b[1]

    q = (Fraction(7, 3), Fraction(-5, 4))
    wkh = (Fraction(11, 8), Fraction(-3, 2))
    bk = (Fraction(316, 1), Fraction(-209, 2))

    # Linearity: R_t(W_k h_t + b_k) == R_t(W_k h_t) + R_t(b_k)
    k_full = rot((wkh[0] + bk[0], wkh[1] + bk[1]))
    k_sig = rot(wkh)
    k_bias_rot = rot(bk)
    _require(
        k_full == (k_sig[0] + k_bias_rot[0], k_sig[1] + k_bias_rot[1]),
        "Linear-RoPE additive decomposition failed",
    )
    # Exact 0-bpw attention inner-product identity: q^T k_full == q^T k_sig + (R_t^T q)^T b_k
    lhs = dot(q, k_full)
    rhs = dot(q, k_sig) + dot(rot_t(q), bk)
    _require(lhs == rhs, "0-bpw k_bias attention dot-product identity failed")

    # Exact bitwidth fractions (d_head = 128, L = 2048):
    # S220: 2044 body tokens @ 33 B (32 B 2-bit payload + 1 B scale -> 2.0625 bpw) + 4 BF16 sink @ 256 B
    # Per head K+V? Wait: per K or V tensor (128 elements): 33 B * 8 / 128 = 33/16 = 2.0625 bpw.
    # 2044 * 33 + 4 * 256 = 67452 + 1024 = 68476 B vs BF16 2048 * 256 = 524288 B.
    # bpw = 68476 * 8 / (2048 * 128) = 547808 / 262144 = 17119 / 8192 = 2.0897216796875 bpw!
    s220_bytes = 2044 * 33 + 4 * 256
    bf16_bytes = 2048 * 256
    s220_bpw = Fraction(s220_bytes * 8, 2048 * 128)
    _require(s220_bytes == 68476 and bf16_bytes == 524288, "S220 byte accounting mismatch")
    _require(s220_bpw == Fraction(17119, 8192), f"S220 bpw mismatch: {s220_bpw}")
    s220_ratio = Fraction(bf16_bytes, s220_bytes)

    # S222 primary (3b K / 2b V, sink=0): K = 49/16 = 3.0625 bpw, V = 33/16 = 2.0625 bpw
    # Combined = (49/16 + 33/16) / 2 = 41/16 = 2.5625 bpw, compression = 16 / (41/16) = 256/41
    s222_k_bpw = Fraction(49, 16)
    s222_v_bpw = Fraction(33, 16)
    s222_combined = (s222_k_bpw + s222_v_bpw) / 2
    _require(s222_combined == Fraction(41, 16), f"S222 combined bpw mismatch: {s222_combined}")
    s222_ratio = Fraction(16, 1) / s222_combined

    return {
        "linear_rope_exact_q": True,
        "s220_bytes_per_head": s220_bytes,
        "bf16_bytes_per_head": bf16_bytes,
        "s220_bpw_q": str(s220_bpw),
        "s220_compression_q": str(s220_ratio),
        "s222_combined_bpw_q": str(s222_combined),
        "s222_compression_q": str(s222_ratio),
    }


def verify_all() -> dict[str, Any]:
    invariants = _verify_exact_rope_and_bpw_invariants()
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    track_results: dict[str, Any] = {}
    for tid, subdir, script, expected_decision in TRACKS:
        tdir = HERE / subdir
        _require(tdir.is_dir(), f"Missing track directory {subdir}")
        cmd = [sys.executable, "-I", "-B", script, "--check"]
        proc = subprocess.run(cmd, cwd=str(tdir), env=env, capture_output=True, text=True)
        _require(
            proc.returncode == 0,
            f"{tid} --check failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}",
        )
        verdict = json.loads((tdir / "STAGE1_VERDICT.json").read_text(encoding="utf-8"))
        actual_decision = verdict.get("decision") or verdict.get("verdict")
        _require(
            actual_decision == expected_decision,
            f"{tid}: expected decision {expected_decision}, got {actual_decision}",
        )
        track_results[tid] = {
            "subdir": subdir,
            "decision": actual_decision,
            "check_rc": proc.returncode,
            "prereg_sha256": _sha256_file(tdir / "PREREGISTRATION.md"),
            "report_sha256": _sha256_file(tdir / "STAGE1_REPORT.md"),
            "verdict_sha256": _sha256_file(tdir / "STAGE1_VERDICT.json"),
            "outcomes_sha256": _sha256_file(tdir / "paired_outcomes.json"),
        }

    payload = {
        "schema": "siliquant.kv_ropebias_had16_s220_s222_offline.v1",
        "exact_q_invariants": invariants,
        "tracks": track_results,
        "all_verified": True,
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "receipt_sha256": hashlib.sha256(canon).hexdigest(),
        "payload": payload,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify S220-S222 KV-cache suite offline on CPU")
    parser.add_argument("--json", action="store_true", help="Emit canonical JSON receipt")
    args = parser.parse_args(argv)
    res = verify_all()
    if args.json:
        print(json.dumps(res, sort_keys=True, indent=2))
    else:
        print(
            "S220_S222_OFFLINE_VERIFY PASS "
            f"S220={res['payload']['tracks']['S220']['decision']} "
            f"S221={res['payload']['tracks']['S221']['decision']} "
            f"S222={res['payload']['tracks']['S222']['decision']} "
            f"sha256={res['receipt_sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
