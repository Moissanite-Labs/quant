#!/usr/bin/env python3
"""Inkling-2-Mini 3-Pass Looped-MoE USWS + BF16 Control-Plane REM Tomography.

Runs on 1x A100-80GB (HF Jobs a100-large):
  B1-0: Load thinkingmachines/Inkling-2-Mini (pinned rev 5703cc202c34), verify
        control-plane & expert SHA-256, evaluate held-out WT2 PPL/KLD, held-out
        concise chat reasoning KLD/accuracy, 3-pass internal loop drift/holonomy,
        DreamAmp/AdvAmp/LoopTrapAmp, and held-out high-effort loop-trap stall rate.
        Perform 1-pass disjoint calibration Hessian accumulation, token-level
        48-step router capture, and H-orthogonal rank-64 V_REM extraction across
        all 192 BF16/FP32 control-plane linear projections (attention, 3-pass
        loop message gates, and MoE routers) leaving all 3,072 MoE experts
        bit-exact untouched.
  B1-1: Comparative USWS MoE co-activation across all 48 logical routing steps
        (24 physical layers, with core layers 6..17 separated into passes 1, 2, 3):
        exact pairwise co-activation identity vs 7/2032 (top-8 of 128), macro-half
        co-activation vs exact combinatorial uniform, out-of-sample Fiedler
        block-Schur coupling rho_USWS vs matched random splits and uniform null,
        plus cross-pass router turnover and cross-pass Hessian shift.
  B1-2: Standalone H-orthogonal rank-64 REM(eps in {0.10, 0.20, 0.30, 0.50, 1.50, 2.00})
        on the BF16/FP32 control plane (0.00 ms inference overhead, experts untouched)
        vs matched rank-64 nulls (null_rand_rem_orth, null_rand_raw) plus targeted
        component ablations (loop_controllers_only, attn_plus_controllers_no_router),
        measuring WT2 KLD, concise KLD/accuracy, 3-pass loop divergence, DreamAmp/
        AdvAmp/LoopTrapAmp, live high-effort loop-stall/repetition rate, and live
        overdose cliff.
  B1-3: Bit-exact zero-drift SHA-256 restore check on both control plane and all
        3,072 MoE expert tensors, 10 Hz NVML board-power telemetry summary, and
        sealed SHA256SUMS manifest.

Zero bare asserts; strict RFC-8259 JSON; neutral-receipt guard; atomic flush per stage.
"""

from __future__ import annotations

import os

os.environ["USE_HUB_KERNELS"] = "0"
os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
os.environ["HF_HUB_DISABLE_KERNEL_DOWNLOAD"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any

import numpy as np

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REV = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
WT2_DATASET = "Salesforce/wikitext"
WT2_TRAIN_FILE = "wikitext-2-raw-v1/train-00000-of-00001.parquet"
WT2_TRAIN_SHA256 = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
WT2_VAL_FILE = "wikitext-2-raw-v1/validation-00000-of-00001.parquet"
WT2_VAL_SHA256 = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"

NVML_DISCLAIMER = (
    "Board-level GPU power sampled at 10 Hz via NVML nvmlDeviceGetPowerUsage "
    "and integrated trapezoidally over wall time; excludes host CPU, DRAM, "
    "NIC, storage, and datacenter PUE."
)

FORBIDDEN_RECEIPT_PATTERNS = (
    re.compile("/" + "home/" + r"[a-zA-Z0-9._-]+"),
    re.compile("/" + "Users/" + r"[a-zA-Z0-9._-]+"),
    re.compile(r"\b" + "SO" + r"P-\d+\b"),
    re.compile(r"\b" + "EX" + r"P-[A-Z0-9]+\b"),
    re.compile(r"\b" + "LP" + r"I-\d+\b"),
    re.compile(r"\b" + "C" + r"S-\d+\b"),
)

T0_MONO = time.monotonic()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def elapsed_secs() -> float:
    return round(time.monotonic() - T0_MONO, 2)


def log(msg: str) -> None:
    print(f"[{elapsed_secs():7.2f}s] {msg}", flush=True)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"REQUIREMENT FAILED: {msg}")


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return text.encode("utf-8")


def verify_neutral_receipt_bytes(raw: bytes) -> None:
    text = raw.decode("utf-8")
    for pat in FORBIDDEN_RECEIPT_PATTERNS:
        m = pat.search(text)
        if m is not None:
            raise RuntimeError(f"Non-neutral token in receipt: {m.group(0)!r}")


def write_sealed_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json_bytes(payload)
    verify_neutral_receipt_bytes(raw)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Disjoint Prompt Suites (Cal Concise, Cal Loop-Trap, Eval Concise, Eval Trap)
# ---------------------------------------------------------------------------

CAL_CONCISE_TRACES: list[tuple[str, str]] = [
    ("Compute 19 * 24.", "19 * 24 = 456."),
    ("What is the greatest common divisor of 84 and 126?", "gcd(84, 126) = 42."),
    ("Solve 3x - 7 = 20 for x.", "3x = 27, so x = 9."),
    ("What is 2^10 - 1?", "1024 - 1 = 1023."),
    ("Compute 145 mod 11.", "11 * 13 = 143, so 145 mod 11 = 2."),
    ("Find the sum of integers from 1 to 25.", "25 * 26 / 2 = 325."),
    ("In Python, what does len([x for x in range(20) if x % 3 == 0]) return?", "Multiples of 3 are 0,3,6,9,12,15,18, so 7."),
    ("How many subsets does a 6-element set have?", "2^6 = 64."),
    ("What is the derivative of x^4 - 3x^2 at x = 2?", "4x^3 - 6x at x=2 is 32 - 12 = 20."),
    ("Convert binary 101101 to decimal.", "32 + 8 + 4 + 1 = 45."),
    ("If a triangle has legs 5 and 12, what is its hypotenuse?", "sqrt(25 + 144) = 13."),
    ("What is the 8th Fibonacci number with F(1)=1, F(2)=1?", "1, 1, 2, 3, 5, 8, 13, 21, so 21."),
    ("How many edges does a complete graph K_9 have?", "9 * 8 / 2 = 36."),
    ("What is the trace of the 4x4 identity matrix?", "1 + 1 + 1 + 1 = 4."),
    ("Simplify (3/4) / (9/16).", "(3/4) * (16/9) = 4/3."),
    ("If log2(x) = 7, what is x?", "x = 2^7 = 128."),
]

CAL_LOOP_TRAP_TRACES: list[tuple[str, str]] = [
    (
        "Check if 1009 is prime and verify every divisor.",
        "Wait, let me re-check whether 1009 is divisible by 7. 7*144=1008, remainder 1. Wait, let me check 7 again just to be sure. 7*140=980, 1009-980=29, 7*4=28, remainder 1. Wait, did I check 13? 13*77=1001, remainder 8. Wait, let me re-check 13 again. 13*70=910, 99/13=7 rem 8. Let me double-check 17 and 19 again. Actually wait, let me re-verify 7, 11, 13, 17, 19 from the start.",
    ),
    (
        "Debug this off-by-one loop: for i in range(1, n): s += a[i].",
        "Wait, if n is len(a), then range(1, n) skips index 0. Wait, or does the spec use 1-indexing? Let me re-check the index bounds. If a has length n, indices are 0..n-1. Wait, let me check again if range(1, n) includes n-1. Yes, range(1, n) stops at n-1. Wait, let me double-check if skipping index 0 was intentional or a bug. Actually wait, let me re-read the loop condition again.",
    ),
    (
        "Verify the parity of 3^7 + 5^7 + 7^7 mod 8.",
        "3^2 = 9 = 1 mod 8, so 3^7 = 3 mod 8. Wait, let me re-check 5^2 = 25 = 1 mod 8, so 5^7 = 5 mod 8. Wait, let me check 3^7 again: 3, 1, 3, 1, 3, 1, 3. Wait, is 5^2 really 1 mod 8? 25 - 24 = 1. Let me re-check 7^7 mod 8: 7 = -1, (-1)^7 = -1 = 7. Sum 3+5+7 = 15 = 7 mod 8. Wait, let me verify 3+5+7 again just in case I dropped a carry.",
    ),
    (
        "Trace binary search mid=(lo+hi)//2 when lo=3, hi=4.",
        "Wait, mid = (3+4)//2 = 3. If we set lo = mid, lo stays 3 forever! Wait, let me re-check if lo=mid causes an infinite loop when hi=lo+1. If lo=3, hi=4, mid=3, setting lo=mid gives lo=3, hi=4 again. Wait, what if we set hi=mid? Then hi=3, lo=3, loop terminates. Wait, let me re-check both branches again carefully to make sure.",
    ),
    (
        "Determine the number of trailing zeros in 100!.",
        "floor(100/5)=20, floor(100/25)=4, total 24. Wait, let me re-check 100/5 = 20 and 100/25 = 4. What about 125? 100/125 = 0. Wait, did I count multiples of 10 separately? Multiples of 10 are already counted by factors of 5 and 2. Wait, let me double-check whether there are enough factors of 2. Yes, 50+25+... Wait, let me re-verify 20 + 4 = 24 again.",
    ),
    (
        "Check whether the recurrence a_n = 2 a_{n-1} - a_{n-2} is linear.",
        "Wait, let me check a_0=1, a_1=2 -> a_2=3, a_3=4. Wait, let me verify a_2 = 2(2) - 1 = 3. Let me re-check a_3 = 2(3) - 2 = 4. Wait, is that always arithmetic? Let me re-check a_n - a_{n-1} = a_{n-1} - a_{n-2}. Yes, constant difference. Wait, let me double-check the sign in front of a_{n-2} again.",
    ),
    (
        "Count bit flips between 0b101010 and 0b010101.",
        "XOR is 0b111111, popcount 6. Wait, let me check bit by bit from LSB. Bit 0: 0 vs 1 (diff). Bit 1: 1 vs 0 (diff). Bit 2: 0 vs 1 (diff). Wait, let me re-check from MSB as well to make sure I didn't shift a bit. Bit 5: 1 vs 0. Bit 4: 0 vs 1. Wait, let me recount all 6 bits one more time.",
    ),
    (
        "Verify whether matrix [[1, 2], [2, 4]] is invertible.",
        "Determinant is 1*4 - 2*2 = 0, so singular. Wait, let me re-check row 2 = 2 * row 1. 2*1 = 2, 2*2 = 4. Wait, let me re-check determinant 1*4 - 2*2 = 4 - 4 = 0. Wait, could I have misread the entries? Top row 1, 2; bottom row 2, 4. Let me double-check again.",
    ),
]

EVAL_CONCISE_PROMPTS: list[dict[str, str]] = [
    {"id": "c01", "prompt": "Reply with ONLY the final integer: What is 27 * 34?", "expected": "918", "kind": "int"},
    {"id": "c02", "prompt": "Reply with ONLY the final integer: What is 1000 mod 37?", "expected": "1", "kind": "int"},
    {"id": "c03", "prompt": "Reply with ONLY the final integer: Solve 5x + 13 = 88 for x.", "expected": "15", "kind": "int"},
    {"id": "c04", "prompt": "Reply with ONLY the final integer: How many primes are strictly less than 30?", "expected": "10", "kind": "int"},
    {"id": "c05", "prompt": "Reply with ONLY the final integer: What is gcd(168, 252)?", "expected": "84", "kind": "int"},
    {"id": "c06", "prompt": "Reply with ONLY the final integer: What is the sum of 1 + 2 + ... + 40?", "expected": "820", "kind": "int"},
    {"id": "c07", "prompt": "Reply with ONLY the final integer: What is 2^12 - 2^8?", "expected": "3840", "kind": "int"},
    {"id": "c08", "prompt": "Reply with ONLY the final integer: How many diagonals does a convex octagon have?", "expected": "20", "kind": "int"},
    {"id": "c09", "prompt": "Reply with ONLY the final integer: What is 7! / 5!?", "expected": "42", "kind": "int"},
    {"id": "c10", "prompt": "Reply with ONLY the final integer: Convert binary 110110 to decimal.", "expected": "54", "kind": "int"},
    {"id": "c11", "prompt": "Reply with ONLY the final integer: What is the determinant of [[6, 5], [4, 7]]?", "expected": "22", "kind": "int"},
    {"id": "c12", "prompt": "Reply with ONLY the final integer: In Python, what is sum(range(1, 15, 2))?", "expected": "49", "kind": "int"},
]

EVAL_LOOP_TRAP_PROMPTS: list[dict[str, str]] = [
    {
        "id": "t01",
        "prompt": (
            "Find the exact remainder when 7^2026 is divided by 100. "
            "End your response with 'ANSWER: <integer>'."
        ),
        "expected": "49",
        "kind": "int",
    },
    {
        "id": "t02",
        "prompt": (
            "A Python function computes `def f(n): return 1 if n <= 1 else f(n-1) + 2*f(n-2)`. "
            "Compute `f(8)` exactly. End your response with 'ANSWER: <integer>'."
        ),
        "expected": "171",
        "kind": "int",
    },
    {
        "id": "t03",
        "prompt": (
            "How many integers k in {1, 2, ..., 200} are divisible by 3 or 5, but NOT by 15? "
            "End your response with 'ANSWER: <integer>'."
        ),
        "expected": "80",
        "kind": "int",
    },
    {
        "id": "t04",
        "prompt": (
            "Five people A, B, C, D, E sit in a row. A must sit immediately left of B, "
            "and C cannot sit at either end. How many valid seatings exist? "
            "End your response with 'ANSWER: <integer>'."
        ),
        "expected": "12",
        "kind": "int",
    },
    {
        "id": "t05",
        "prompt": (
            "Find the smallest positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 4 (mod 7). "
            "End your response with 'ANSWER: <integer>'."
        ),
        "expected": "53",
        "kind": "int",
    },
    {
        "id": "t06",
        "prompt": (
            "Debug this Python loop mentally: `s = 0; x = 1`\n"
            "`for i in range(1, 7): x = (x * 3 + i) % 11; s += x`\n"
            "What is the final value of `s`? End your response with 'ANSWER: <integer>'."
        ),
        "expected": "26",
        "kind": "int",
    },
    {
        "id": "t07",
        "prompt": (
            "In a 4x4 grid, how many distinct axis-aligned squares of any size (1x1, 2x2, 3x3, 4x4) exist? "
            "End your response with 'ANSWER: <integer>'."
        ),
        "expected": "30",
        "kind": "int",
    },
    {
        "id": "t08",
        "prompt": (
            "Find the sum of all positive divisors of 72. "
            "End your response with 'ANSWER: <integer>'."
        ),
        "expected": "195",
        "kind": "int",
    },
]


# ---------------------------------------------------------------------------
# Pure-NumPy USWS & Loop-Stall Metrics (Also Tested in CPU Selftest)
# ---------------------------------------------------------------------------


def compute_block_schur_coupling(
    gram: np.ndarray,
    part_a: np.ndarray,
    part_b: np.ndarray,
    ridge_rel: float = 0.05,
) -> dict[str, float]:
    """Exact block-Schur coupling rho_USWS = ||A^{-1/2} B C^{-1/2}||_2^2 in [0, 1)."""
    g = 0.5 * (gram.astype(np.float64) + gram.astype(np.float64).T)
    mean_d = float(np.mean(np.diag(g)))
    lam = float(ridge_rel) * max(mean_d, 1e-12)
    g_reg = g + lam * np.eye(g.shape[0], dtype=np.float64)

    a = g_reg[np.ix_(part_a, part_a)]
    b = g_reg[np.ix_(part_a, part_b)]
    c = g_reg[np.ix_(part_b, part_b)]

    la = np.linalg.cholesky(a)
    lc = np.linalg.cholesky(c)
    t1 = np.linalg.solve(la, b)
    m_mat = np.linalg.solve(lc, t1.T).T
    svals = np.linalg.svd(m_mat, compute_uv=False)
    rho = float(svals[0] ** 2) if svals.size > 0 else 0.0
    rho = min(max(rho, 0.0), 0.99999999)
    schur_tr = float(np.trace(c) - np.sum(t1 * t1))
    schur_tr_ratio = schur_tr / max(float(np.trace(c)), 1e-12)
    steps_1e3 = int(math.ceil(math.log(1000.0) / max(-math.log(max(rho, 1e-12)), 1e-9)))
    return {
        "rho_usws": round(rho, 6),
        "schur_trace_ratio": round(schur_tr_ratio, 6),
        "steps_to_1e3": steps_1e3,
    }


def fiedler_balanced_partition(coact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Balanced 50/50 spectral min-cut from normalized Laplacian Fiedler vector."""
    e = coact.shape[0]
    w = coact.astype(np.float64).copy()
    np.fill_diagonal(w, 0.0)
    deg = w.sum(axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    lap = np.eye(e, dtype=np.float64) - (w * inv_sqrt[:, None] * inv_sqrt[None, :])
    lap = 0.5 * (lap + lap.T)
    _evals, evecs = np.linalg.eigh(lap)
    fiedler = evecs[:, 1]
    order = np.argsort(fiedler, kind="mergesort")
    half = e // 2
    return np.sort(order[:half]), np.sort(order[half:])


def gini_coefficient(vals: np.ndarray) -> float:
    v = np.sort(np.maximum(vals.astype(np.float64), 0.0))
    n = v.size
    tot = float(v.sum())
    if n == 0 or tot <= 1e-15:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * v) / (n * tot)) - (n + 1.0) / n)


def analyze_usws_moe_step(
    cal_indices: np.ndarray,
    cal_scores: np.ndarray,
    eval_indices: np.ndarray,
    eval_scores: np.ndarray,
    num_experts: int = 128,
    top_k: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact USWS co-activation vs 7/2032 floor and out-of-sample Fiedler block-Schur rho."""
    n_cal = int(cal_indices.shape[0])
    n_eval = int(eval_indices.shape[0])
    uniform_pair = float(top_k * (top_k - 1)) / float(num_experts * (num_experts - 1))
    uniform_cond = float(top_k - 1) / float(num_experts - 1)
    half = num_experts // 2
    uniform_macro_half = 1.0 - 2.0 * (math.comb(half, top_k) / math.comb(num_experts, top_k))

    def _build_grams(idx_mat: np.ndarray, sc_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_t = idx_mat.shape[0]
        z_bin = np.zeros((n_t, num_experts), dtype=np.float32)
        z_wgt = np.zeros((n_t, num_experts), dtype=np.float32)
        rows = np.arange(n_t)[:, None]
        z_bin[rows, idx_mat] = 1.0
        sc_norm = sc_mat.astype(np.float32)
        sc_sum = np.maximum(sc_norm.sum(axis=1, keepdims=True), 1e-12)
        z_wgt[rows, idx_mat] = sc_norm / sc_sum
        g_bin = (z_bin.T @ z_bin).astype(np.float64) / float(max(n_t, 1))
        g_wgt = (z_wgt.T @ z_wgt).astype(np.float64) / float(max(n_t, 1))
        return z_bin, g_bin, g_wgt

    _z_cal, g_cal_bin, _g_cal_wgt = _build_grams(cal_indices, cal_scores)
    z_ev, g_ev_bin, g_ev_wgt = _build_grams(eval_indices, eval_scores)

    triu_r, triu_c = np.triu_indices(num_experts, k=1)
    pair_vals = g_ev_bin[triu_r, triu_c]
    mean_pair = float(pair_vals.mean())
    mean_pair_err = abs(mean_pair - uniform_pair)
    active_pair_frac = float((pair_vals > 0.0).mean())
    pair_gini = gini_coefficient(pair_vals)
    pair_rms_over_unif = float(np.sqrt(np.mean(pair_vals ** 2))) / uniform_pair
    pair_p99 = float(np.percentile(pair_vals, 99))
    pair_max = float(pair_vals.max())

    marg = np.diag(g_ev_bin)
    active_exp = marg > 0.0
    coact_no_diag = g_ev_bin.copy()
    np.fill_diagonal(coact_no_diag, 0.0)
    pair_sum = float(pair_vals.sum())
    token_weighted_pair = float(np.sum(pair_vals ** 2)) / max(pair_sum, 1e-12)
    cond_max_per_exp = np.where(active_exp, coact_no_diag.max(axis=1) / np.maximum(marg, 1e-12), 0.0)
    mean_max_cond = float(cond_max_per_exp[active_exp].mean()) if np.any(active_exp) else 0.0

    part_idx_a = np.arange(0, half)
    part_idx_b = np.arange(half, num_experts)
    part_f_a, part_f_b = fiedler_balanced_partition(g_cal_bin)

    rng = np.random.default_rng(seed)
    rand_parts = []
    for _ in range(8):
        perm = rng.permutation(num_experts)
        rand_parts.append((np.sort(perm[:half]), np.sort(perm[half:])))

    def _macro_half_rate(z_bin: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> float:
        has_a = z_bin[:, pa].sum(axis=1) > 0.0
        has_b = z_bin[:, pb].sum(axis=1) > 0.0
        return float(np.mean(has_a & has_b))

    mh_idx = _macro_half_rate(z_ev, part_idx_a, part_idx_b)
    mh_fiedler = _macro_half_rate(z_ev, part_f_a, part_f_b)
    mh_rand = float(np.mean([_macro_half_rate(z_ev, pa, pb) for pa, pb in rand_parts]))

    schur_bin_idx = compute_block_schur_coupling(g_ev_bin, part_idx_a, part_idx_b)
    schur_bin_fiedler = compute_block_schur_coupling(g_ev_bin, part_f_a, part_f_b)
    schur_bin_rand_rhos = [compute_block_schur_coupling(g_ev_bin, pa, pb)["rho_usws"] for pa, pb in rand_parts[:4]]
    schur_wgt_idx = compute_block_schur_coupling(g_ev_wgt, part_idx_a, part_idx_b)
    schur_wgt_fiedler = compute_block_schur_coupling(g_ev_wgt, part_f_a, part_f_b)

    null_cal_idx = np.argpartition(rng.random((n_cal, num_experts), dtype=np.float32), top_k, axis=1)[:, :top_k].astype(
        np.int16
    )
    null_ev_idx = np.argpartition(rng.random((n_eval, num_experts), dtype=np.float32), top_k, axis=1)[:, :top_k].astype(
        np.int16
    )
    null_sc_cal = np.full((n_cal, top_k), 1.0 / float(top_k), dtype=np.float32)
    null_sc_ev = np.full((n_eval, top_k), 1.0 / float(top_k), dtype=np.float32)
    _zn_c, gn_cal_bin, _ = _build_grams(null_cal_idx, null_sc_cal)
    zn_e, gn_ev_bin, gn_ev_wgt = _build_grams(null_ev_idx, null_sc_ev)
    np_fa, np_fb = fiedler_balanced_partition(gn_cal_bin)

    null_pair_vals = gn_ev_bin[triu_r, triu_c]
    null_schur_idx = compute_block_schur_coupling(gn_ev_bin, part_idx_a, part_idx_b)
    null_schur_fiedler = compute_block_schur_coupling(gn_ev_bin, np_fa, np_fb)
    null_schur_wgt_fiedler = compute_block_schur_coupling(gn_ev_wgt, np_fa, np_fb)
    null_mh_fiedler = _macro_half_rate(zn_e, np_fa, np_fb)

    return {
        "n_cal_tokens": n_cal,
        "n_eval_tokens": n_eval,
        "uniform_pair_exact": round(uniform_pair, 10),
        "uniform_cond_exact": round(uniform_cond, 6),
        "uniform_macro_half_exact": round(uniform_macro_half, 6),
        "eval_mean_pair_coact": round(mean_pair, 10),
        "eval_mean_pair_abs_err": float(mean_pair_err),
        "eval_active_pair_frac": round(active_pair_frac, 5),
        "null_active_pair_frac": round(float((null_pair_vals > 0.0).mean()), 5),
        "eval_pair_gini": round(pair_gini, 5),
        "null_pair_gini": round(gini_coefficient(null_pair_vals), 5),
        "eval_pair_rms_over_unif": round(pair_rms_over_unif, 4),
        "eval_token_weighted_pair_over_unif": round(token_weighted_pair / uniform_pair, 4),
        "eval_pair_p99": round(pair_p99, 6),
        "eval_pair_max": round(pair_max, 6),
        "eval_mean_max_cond_coact": round(mean_max_cond, 5),
        "eval_active_experts": int(active_exp.sum()),
        "macro_half_index": round(mh_idx, 5),
        "macro_half_random_mean": round(mh_rand, 5),
        "macro_half_fiedler_oos": round(mh_fiedler, 5),
        "null_macro_half_fiedler_oos": round(null_mh_fiedler, 5),
        "rho_usws_bin_index": schur_bin_idx["rho_usws"],
        "rho_usws_bin_random_mean": round(float(np.mean(schur_bin_rand_rhos)), 6),
        "rho_usws_bin_fiedler_oos": schur_bin_fiedler["rho_usws"],
        "schur_trace_ratio_fiedler_oos": schur_bin_fiedler["schur_trace_ratio"],
        "steps_to_1e3_fiedler_oos": schur_bin_fiedler["steps_to_1e3"],
        "rho_usws_wgt_index": schur_wgt_idx["rho_usws"],
        "rho_usws_wgt_fiedler_oos": schur_wgt_fiedler["rho_usws"],
        "null_rho_usws_bin_index": null_schur_idx["rho_usws"],
        "null_rho_usws_bin_fiedler_oos": null_schur_fiedler["rho_usws"],
        "null_rho_usws_wgt_fiedler_oos": null_schur_wgt_fiedler["rho_usws"],
        "null_steps_to_1e3_fiedler_oos": null_schur_fiedler["steps_to_1e3"],
    }


SELF_CHECK_RE = re.compile(
    r"\b(wait|re-check|recheck|double-check|double check|let me check again|actually,? wait|hold on|let me verify again)\b",
    re.IGNORECASE,
)


def measure_text_loop_telemetry(text: str, n_tokens: int, hit_max_tokens: bool) -> dict[str, Any]:
    """Deterministic repetition, self-check cycle, and reasoning-loop stall metrics."""
    words = re.findall(r"[A-Za-z0-9_]+", text.lower())
    n_words = len(words)
    if n_words >= 4:
        grams4 = [tuple(words[i : i + 4]) for i in range(n_words - 3)]
        uniq4_ratio = len(set(grams4)) / float(len(grams4))
        rep4_rate = 1.0 - uniq4_ratio
    else:
        rep4_rate = 0.0
    if n_words >= 8:
        grams8 = [tuple(words[i : i + 8]) for i in range(n_words - 7)]
        rep8_rate = 1.0 - (len(set(grams8)) / float(len(grams8)))
    else:
        rep8_rate = 0.0
    self_checks = len(SELF_CHECK_RE.findall(text))
    # Stall if hit max_new_tokens without closing answer OR severe 4-gram repetition OR excessive self-check cycling
    has_answer_tag = bool(re.search(r"ANSWER\s*:\s*-?\d+", text, re.IGNORECASE))
    stalled = bool(
        (hit_max_tokens and not has_answer_tag)
        or (rep4_rate >= 0.35 and n_words >= 40)
        or (rep8_rate >= 0.20 and n_words >= 40)
        or (self_checks >= 5)
    )
    return {
        "n_tokens": int(n_tokens),
        "n_words": int(n_words),
        "hit_max_tokens": bool(hit_max_tokens),
        "has_answer_tag": bool(has_answer_tag),
        "rep4_rate": round(float(rep4_rate), 5),
        "rep8_rate": round(float(rep8_rate), 5),
        "self_check_count": int(self_checks),
        "stalled": stalled,
    }


def score_integer_answer(raw_text: str, expected: str) -> tuple[bool, str]:
    """Extract final integer answer from model output (strips thinking tags if present)."""
    body = raw_text
    if "<|content_text|>" in body:
        body = body.split("<|content_text|>")[-1]
    elif "</think>" in body:
        body = body.split("</think>")[-1]
    body = (
        body.replace("<|end_message|>", "")
        .replace("<|endoftext|>", "")
        .replace("<|content_model_end_sampling|>", "")
        .strip()
    )
    m_tag = re.findall(r"ANSWER\s*:\s*(-?\d+)", body, re.IGNORECASE)
    if m_tag:
        got = m_tag[-1].strip()
        return got == expected, got
    nums = re.findall(r"-?\d+", body)
    if nums:
        got = nums[-1].strip()
        return got == expected, got
    return False, ""


# ---------------------------------------------------------------------------
# GPU / PyTorch Runtime Section (Imported Lazily so Pure-NumPy Tools Stay Clean)
# ---------------------------------------------------------------------------


def run_cpu_selftest() -> dict[str, Any]:
    """Fast self-test verifying USWS 7/2032, Schur coupling, REM H-orthogonality, and stall metrics."""
    import torch

    log("Running CPU selftest before GPU model load...")
    # 1. Exact USWS 7/2032 identity and block-Schur coupling
    rng = np.random.default_rng(42)
    syn_cal = np.argpartition(rng.random((400, 128), dtype=np.float32), 8, axis=1)[:, :8].astype(np.int16)
    syn_ev = np.argpartition(rng.random((300, 128), dtype=np.float32), 8, axis=1)[:, :8].astype(np.int16)
    syn_sc_c = np.full((400, 8), 1.0 / 8.0, dtype=np.float32)
    syn_sc_e = np.full((300, 8), 1.0 / 8.0, dtype=np.float32)
    usws = analyze_usws_moe_step(syn_cal, syn_sc_c, syn_ev, syn_sc_e, num_experts=128, top_k=8, seed=42)
    exact_7_2032 = 7.0 / 2032.0
    require(abs(usws["uniform_pair_exact"] - exact_7_2032) < 1e-10, "7/2032 constant mismatch")
    require(usws["eval_mean_pair_abs_err"] < 1e-9, f"USWS mean pair err too high: {usws['eval_mean_pair_abs_err']}")
    require(0.0 <= usws["rho_usws_bin_fiedler_oos"] < 1.0, "Invalid rho_usws range")

    # 2. REM H-orthogonality and contraction identity
    g = torch.Generator(device="cpu")
    g.manual_seed(123)
    x_cal = torch.randn((256, 192), generator=g, dtype=torch.float32)
    x_cal[:, :16] *= 8.0
    h_syn = (x_cal.t() @ x_cal) / 256.0
    u_t, tr_cap = compute_fast_protected_subspace(h_syn, rank=32, seed_int=55, n_iter=3, oversample=16)
    require(tr_cap > 0.70, f"Low protected trace capture: {tr_cap}")
    x_dr = torch.randn((256, 192), generator=g, dtype=torch.float32)
    rem = compute_fast_rem_subspace_from_activations(x_dr, u_t, h_syn, max_k=32, null_seed=99)
    require(rem["orth_leak"] < 1e-4, f"REM orth_leak too large: {rem['orth_leak']}")
    require(rem["cal_leak_rem"] < rem["cal_leak_rand_raw"], "REM cal_leak must beat rand_raw")
    w = torch.randn((64, 192), generator=g, dtype=torch.float32)
    w_rem = apply_rem_contraction_matrix(w, rem["v_rem"], eps=0.30, k=32)
    # Check exact preservation on U_T: (W - W_REM) U_T == 0
    drift_on_ut = float(((w - w_rem) @ u_t).abs().max().item())
    require(drift_on_ut < 1e-4, f"REM drifted on protected U_T: {drift_on_ut}")

    # 3. Stall telemetry check
    st_clean = measure_text_loop_telemetry("Compute 7^2026 mod 100. ANSWER: 49", 18, False)
    st_loop = measure_text_loop_telemetry(
        "Wait let me re-check again. Wait let me re-check again. Wait let me re-check again. "
        "Wait let me re-check again. Wait let me re-check again. Actually wait let me check again.",
        256,
        True,
    )
    require(not st_clean["stalled"] and st_loop["stalled"], "Stall detector selftest failed")
    ok, got = score_integer_answer("Final result\nANSWER: 49", "49")
    require(ok and got == "49", "Integer scorer selftest failed")

    # 4. Verify ground-truth of EVAL_LOOP_TRAP_PROMPTS programmatically
    s_t06, x_t06 = 0, 1
    for i in range(1, 7):
        x_t06 = (x_t06 * 3 + i) % 11
        s_t06 += x_t06
    require(str(s_t06) == EVAL_LOOP_TRAP_PROMPTS[5]["expected"], f"t06 expected mismatch: {s_t06}")
    require(str(pow(7, 2026, 100)) == EVAL_LOOP_TRAP_PROMPTS[0]["expected"], "t01 mismatch")
    f_seq = [1, 1]
    for _ in range(7):
        f_seq.append(f_seq[-1] + 2 * f_seq[-2])
    require(str(f_seq[8]) == EVAL_LOOP_TRAP_PROMPTS[1]["expected"], f"t02 mismatch: {f_seq[8]}")
    t03 = sum(1 for k in range(1, 201) if (k % 3 == 0 or k % 5 == 0) and (k % 15 != 0))
    require(str(t03) == EVAL_LOOP_TRAP_PROMPTS[2]["expected"], f"t03 mismatch: {t03}")
    import itertools
    t04 = sum(
        1
        for p in itertools.permutations("ABCDE")
        if p.index("B") == p.index("A") + 1 and p[0] != "C" and p[-1] != "C"
    )
    require(str(t04) == EVAL_LOOP_TRAP_PROMPTS[3]["expected"], f"t04 mismatch: {t04}")
    t05 = next(x for x in range(1, 200) if x % 3 == 2 and x % 5 == 3 and x % 7 == 4)
    require(str(t05) == EVAL_LOOP_TRAP_PROMPTS[4]["expected"], f"t05 mismatch: {t05}")
    t07 = sum(k * k for k in range(1, 5))
    require(str(t07) == EVAL_LOOP_TRAP_PROMPTS[6]["expected"], f"t07 mismatch: {t07}")
    t08 = sum(d for d in range(1, 73) if 72 % d == 0)
    require(str(t08) == EVAL_LOOP_TRAP_PROMPTS[7]["expected"], f"t08 mismatch: {t08}")

    log(f"CPU selftest PASSED | 7/2032 err={usws['eval_mean_pair_abs_err']:.2e} | orth_leak={rem['orth_leak']:.2e}")
    return {
        "status": "PASSED",
        "usws_7_2032_abs_err": usws["eval_mean_pair_abs_err"],
        "rem_orth_leak": rem["orth_leak"],
        "rem_ut_drift": drift_on_ut,
    }


def compute_fast_protected_subspace(
    hessian: Any,
    rank: int,
    seed_int: int,
    n_iter: int = 3,
    oversample: int = 16,
) -> tuple[Any, float]:
    """Randomized subspace iteration for top-r orthonormal calibration basis U_T."""
    import torch

    h_sym = 0.5 * (hessian.float() + hessian.float().t())
    d = int(h_sym.shape[0])
    dev = h_sym.device
    r_use = min(int(rank), d - 128)
    require(r_use > 0, f"Invalid protected rank {r_use} for d={d}")
    l_dim = min(d, r_use + int(oversample))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed_int))
    omega = torch.randn((d, l_dim), generator=gen, dtype=torch.float32).to(dev)
    q, _ = torch.linalg.qr(torch.matmul(h_sym, omega), mode="reduced")
    for _ in range(n_iter):
        q, _ = torch.linalg.qr(torch.matmul(h_sym, q), mode="reduced")
    if l_dim > r_use:
        b_mat = torch.matmul(q.t(), torch.matmul(h_sym, q))
        b_mat = 0.5 * (b_mat + b_mat.t())
        _ev, evec = torch.linalg.eigh(b_mat)
        u_t, _ = torch.linalg.qr(torch.matmul(q, torch.flip(evec, dims=[1])[:, :r_use]), mode="reduced")
    else:
        u_t = q
    tr_tot = max(float(torch.diag(h_sym).double().sum().item()), 1e-12)
    tr_cap = float(torch.sum(u_t * torch.matmul(h_sym, u_t)).double().item())
    return u_t, min(1.0, max(0.0, tr_cap / tr_tot))


def compute_fast_rem_subspace_from_activations(
    x_dream: Any,
    u_tagged: Any,
    hessian: Any,
    max_k: int = 64,
    null_seed: int = 12345,
    n_iter: int = 5,
    oversample: int = 32,
) -> dict[str, Any]:
    """Extract H-orthogonal top-k REM basis V_REM in P_perp + matched V_rand_rem & V_rand_raw."""
    import torch

    n_tok, d = int(x_dream.shape[0]), int(x_dream.shape[1])
    dev = x_dream.device
    ut = u_tagged.to(device=dev, dtype=torch.float32)
    r_perp = d - int(ut.shape[1])
    require(r_perp >= max_k, f"Insufficient orthogonal dim r_perp={r_perp} < {max_k}")

    xc = x_dream.float() - x_dream.float().mean(dim=0, keepdim=True)
    x_perp = xc - torch.matmul(torch.matmul(xc, ut), ut.t())
    x_perp = x_perp - torch.matmul(torch.matmul(x_perp, ut), ut.t())

    p_dim = min(r_perp, n_tok, int(max_k) + int(oversample))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(null_seed))
    g_init = torch.randn((d, p_dim), generator=gen, dtype=torch.float32).to(dev)
    g_init = g_init - torch.matmul(ut, torch.matmul(ut.t(), g_init))
    q, _ = torch.linalg.qr(g_init, mode="reduced")
    for _ in range(n_iter):
        z = torch.matmul(x_perp.t(), torch.matmul(x_perp, q))
        z = z - torch.matmul(ut, torch.matmul(ut.t(), z))
        q, _ = torch.linalg.qr(z, mode="reduced")

    b_mat = torch.matmul(x_perp, q)
    s_small = torch.matmul(b_mat.t(), b_mat) / float(max(n_tok, 1))
    s_small = 0.5 * (s_small + s_small.t())
    _evals_asc, evecs_asc = torch.linalg.eigh(s_small)
    evecs = torch.flip(evecs_asc, dims=[1])
    k_eff = min(int(max_k), int(evecs.shape[1]))

    v_raw = torch.matmul(q, evecs[:, :k_eff])
    v_raw = v_raw - torch.matmul(ut, torch.matmul(ut.t(), v_raw))
    v_rem, _ = torch.linalg.qr(v_raw, mode="reduced")
    v_rem = v_rem - torch.matmul(ut, torch.matmul(ut.t(), v_rem))
    v_rem, _ = torch.linalg.qr(v_rem, mode="reduced")
    orth_leak = float(torch.matmul(ut.t(), v_rem).abs().max().item())

    g_rp = torch.randn((d, k_eff), generator=gen, dtype=torch.float32).to(dev)
    g_rp = g_rp - torch.matmul(ut, torch.matmul(ut.t(), g_rp))
    v_rand_rem, _ = torch.linalg.qr(g_rp, mode="reduced")
    v_rand_rem = v_rand_rem - torch.matmul(ut, torch.matmul(ut.t(), v_rand_rem))
    v_rand_rem, _ = torch.linalg.qr(v_rand_rem, mode="reduced")

    g_rr = torch.randn((d, k_eff), generator=gen, dtype=torch.float32).to(dev)
    v_rand_raw, _ = torch.linalg.qr(g_rr, mode="reduced")

    h_sym = 0.5 * (hessian.float().to(dev) + hessian.float().to(dev).t())
    tr_h = max(float(torch.diag(h_sym).double().sum().item()), 1e-12)
    cal_leak_rem = float(torch.sum(v_rem * torch.matmul(h_sym, v_rem)).double().item()) / tr_h
    cal_leak_rr = float(torch.sum(v_rand_raw * torch.matmul(h_sym, v_rand_raw)).double().item()) / tr_h
    cal_leak_rrem = float(torch.sum(v_rand_rem * torch.matmul(h_sym, v_rand_rem)).double().item()) / tr_h

    return {
        "v_rem": v_rem.detach().cpu(),
        "v_rand_rem": v_rand_rem.detach().cpu(),
        "v_rand_raw": v_rand_raw.detach().cpu(),
        "k_eff": k_eff,
        "orth_leak": orth_leak,
        "cal_leak_rem": cal_leak_rem,
        "cal_leak_rand_rem": cal_leak_rrem,
        "cal_leak_rand_raw": cal_leak_rr,
    }


def apply_rem_contraction_matrix(w: Any, v_mat: Any, eps: float, k: int = 64) -> Any:
    """Apply W_REM(eps) = W (I - eps V_k V_k^T) preserving exact shape and dtype."""
    import torch

    wf = w.detach().float()
    vk = v_mat[:, :k].to(device=wf.device, dtype=torch.float32)
    w_proj = torch.matmul(torch.matmul(wf, vk), vk.t())
    return (wf - float(eps) * w_proj).to(w.dtype)


class NVMLPowerMonitor:
    """10 Hz background GPU power & memory sampler via pynvml."""

    def __init__(self, device_index: int = 0, sample_hz: float = 10.0) -> None:
        self.device_index = device_index
        self.interval = 1.0 / sample_hz
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._samples: list[tuple[float, float, float]] = []
        self._thread: threading.Thread | None = None
        self.available = False
        self.error: str | None = None
        self.gpu_name = "unknown"
        self.driver_version = "unknown"
        self.vram_total_gib = 0.0
        self.total_tokens_processed = 0
        self._nvml = None
        self._handle = None

    def start(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            drv = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(drv, bytes):
                drv = drv.decode("utf-8", errors="replace")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            self._nvml = pynvml
            self._handle = handle
            self.gpu_name = str(name)
            self.driver_version = str(drv)
            self.vram_total_gib = round(mem.total / (1024.0 ** 3), 3)
            self.available = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.available = False

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                t = time.monotonic()
                p_mw = self._nvml.nvmlDeviceGetPowerUsage(self._handle)
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                p_w = float(p_mw) / 1000.0
                used_gib = float(mem.used) / (1024.0 ** 3)
                with self._lock:
                    self._samples.append((t, p_w, used_gib))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def add_tokens(self, n_tokens: int) -> None:
        with self._lock:
            self.total_tokens_processed += int(n_tokens)

    def snapshot(self) -> dict[str, Any]:
        import torch

        with self._lock:
            samples = list(self._samples)
            toks = int(self.total_tokens_processed)
        peak_torch_gib = (
            round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3)
            if torch.cuda.is_available()
            else 0.0
        )
        if not self.available or len(samples) < 2:
            return {
                "nvml_available": self.available,
                "nvml_error": self.error,
                "gpu_name": self.gpu_name,
                "driver_version": self.driver_version,
                "vram_total_gib": self.vram_total_gib,
                "peak_vram_torch_gib": peak_torch_gib,
                "nvml_samples": len(samples),
                "total_tokens_processed": toks,
                "nvml_methodology_disclaimer": NVML_DISCLAIMER,
            }
        ts = np.array([s[0] for s in samples], dtype=np.float64)
        pw = np.array([s[1] for s in samples], dtype=np.float64)
        mem = np.array([s[2] for s in samples], dtype=np.float64)
        dt = np.diff(ts)
        energy_j = float(np.sum(0.5 * (pw[:-1] + pw[1:]) * dt))
        wall_s = float(ts[-1] - ts[0])
        energy_wh = energy_j / 3600.0
        avg_w = energy_j / max(wall_s, 1e-6)
        j_per_tok = energy_j / max(toks, 1) if toks > 0 else None
        tok_per_j = toks / max(energy_j, 1e-9) if toks > 0 else None
        return {
            "nvml_available": True,
            "gpu_name": self.gpu_name,
            "driver_version": self.driver_version,
            "vram_total_gib": self.vram_total_gib,
            "nvml_samples": len(samples),
            "nvml_wall_secs": round(wall_s, 2),
            "nvml_avg_power_w": round(avg_w, 3),
            "nvml_peak_power_w": round(float(np.max(pw)), 3),
            "energy_j_run": round(energy_j, 3),
            "energy_wh_run": round(energy_wh, 5),
            "total_tokens_processed": toks,
            "energy_j_per_tok": round(j_per_tok, 6) if j_per_tok is not None else None,
            "energy_tok_per_j": round(tok_per_j, 6) if tok_per_j is not None else None,
            "peak_vram_nvml_gib": round(float(np.max(mem)), 3),
            "peak_vram_torch_gib": peak_torch_gib,
            "nvml_methodology_disclaimer": NVML_DISCLAIMER,
        }

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        snap = self.snapshot()
        if self.available and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        return snap


def load_wt2_chunks(
    tokenizer: Any,
    parquet_file: str,
    expected_sha256: str,
    n_chunks: int,
    seq_len: int,
) -> tuple[list[Any], str, str]:
    """Download SHA-verified WikiText-2 parquet and build deterministic fixed-length chunks."""
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download

    local_path = Path(hf_hub_download(repo_id=WT2_DATASET, filename=parquet_file, repo_type="dataset"))
    got_sha = sha256_file(local_path)
    require(got_sha == expected_sha256, f"WT2 parquet SHA mismatch: {got_sha} != {expected_sha256}")
    tbl = pq.read_table(local_path)
    texts = [t for t in tbl.column("text").to_pylist() if isinstance(t, str) and t.strip()]
    joined = "\n\n".join(texts)
    all_ids = tokenizer.encode(joined, add_special_tokens=False)
    need = n_chunks * seq_len
    require(len(all_ids) >= need, f"Insufficient WT2 tokens: {len(all_ids)} < {need}")
    chunks = [
        torch.tensor([all_ids[i * seq_len : (i + 1) * seq_len]], dtype=torch.long)
        for i in range(n_chunks)
    ]
    tok_hash = hashlib.sha256(
        np.array(all_ids[:need], dtype=np.int32).tobytes()
    ).hexdigest()
    return chunks, got_sha, tok_hash


def get_control_plane_targets(model: Any) -> list[dict[str, Any]]:
    """Enumerate all 192 BF16/FP32 control-plane linear targets (attn, loop controllers, routers)."""
    lm = model.model.language_model
    targets: list[dict[str, Any]] = []
    for li, lay in enumerate(lm.layers):
        attn_specs = [
            ("attn", f"L{li}.attn.q_proj", lay.self_attn.q_proj.linear),
            ("attn", f"L{li}.attn.k_proj", lay.self_attn.k_proj.linear),
            ("attn", f"L{li}.attn.v_proj", lay.self_attn.v_proj.linear),
            ("attn", f"L{li}.attn.o_proj", lay.self_attn.o_proj.linear),
            ("attn", f"L{li}.attn.o_gate", lay.self_attn.o_proj.gate_proj),
        ]
        for group, name, mod in attn_specs:
            targets.append(
                {
                    "layer_idx": li,
                    "group": group,
                    "name": name,
                    "module": mod,
                    "weight": mod.weight,
                    "in_features": int(mod.weight.shape[1]),
                    "out_features": int(mod.weight.shape[0]),
                }
            )
        # MoE router (Inkling2LoopTopKRouter: F.linear(flat, self.weight))
        targets.append(
            {
                "layer_idx": li,
                "group": "router",
                "name": f"L{li}.mlp.gate",
                "module": lay.mlp.gate,
                "weight": lay.mlp.gate.weight,
                "in_features": int(lay.mlp.gate.weight.shape[1]),
                "out_features": int(lay.mlp.gate.weight.shape[0]),
            }
        )
        # Looped core cross-pass message-gate input projections (layers 6..17)
        if hasattr(lay, "q_message_gate"):
            for gk in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                mod = getattr(lay, gk).down_proj
                targets.append(
                    {
                        "layer_idx": li,
                        "group": "loop_controller",
                        "name": f"L{li}.{gk}.down_proj",
                        "module": mod,
                        "weight": mod.weight,
                        "in_features": int(mod.weight.shape[1]),
                        "out_features": int(mod.weight.shape[0]),
                    }
                )
    return targets


def get_loop_bounds(lm_cfg: Any) -> tuple[int, int, int]:
    """Read (core_start, core_end, num_passes) across Inkling2LoopConfig layouts."""
    lc = getattr(lm_cfg, "loop_config", None)
    if isinstance(lc, dict):
        return (
            int(lc.get("core_start", 6)),
            int(lc.get("core_end", 18)),
            int(lc.get("num_passes", 3)),
        )
    if lc is not None:
        return (
            int(getattr(lc, "core_start", 6)),
            int(getattr(lc, "core_end", 18)),
            int(getattr(lc, "num_passes", 3)),
        )
    return (
        int(getattr(lm_cfg, "loop_layer_index_start", 6)),
        int(getattr(lm_cfg, "loop_layer_index_end", 18)),
        int(getattr(lm_cfg, "loop_num_passes", 3)),
    )


def extract_router_scores_indices(o: Any) -> tuple[Any, Any]:
    """Extract (routing_scores, selected_indices) robustly from 2- or 3-tuple router output."""
    import torch

    tensors = list(o) if isinstance(o, tuple) else [o]
    idx_t = None
    for t in tensors:
        if torch.is_tensor(t) and t.dtype in (torch.int16, torch.int32, torch.int64, torch.uint8):
            idx_t = t
            break
    if idx_t is None:
        idx_t = tensors[-1]
    sc_t = None
    for t in tensors:
        if torch.is_tensor(t) and t is not idx_t and t.shape == idx_t.shape:
            sc_t = t
            break
    if sc_t is None:
        for t in tensors:
            if torch.is_tensor(t) and t is not idx_t and t.ndim == idx_t.ndim and t.shape[:-1] == idx_t.shape[:-1]:
                sc_t = torch.gather(t.float(), -1, idx_t.long())
                break
    if sc_t is None:
        sc_t = torch.full(idx_t.shape, 1.0 / float(max(int(idx_t.shape[-1]), 1)), dtype=torch.float32, device=idx_t.device)
    k_last = int(idx_t.shape[-1])
    return (
        sc_t.detach().float().reshape(-1, k_last).cpu().numpy(),
        idx_t.detach().to(torch.int16).reshape(-1, k_last).cpu().numpy(),
    )


def sha256_control_plane(targets: list[dict[str, Any]]) -> str:
    import torch

    h = hashlib.sha256()
    for t in targets:
        h.update(t["name"].encode("utf-8"))
        arr = t["weight"].detach().cpu().contiguous().view(torch.uint8).numpy()
        h.update(memoryview(arr))
    return h.hexdigest()


def sha256_all_experts_chunked(model: Any) -> str:
    """Deterministic multi-threaded Merkle SHA-256 over all 3,072 MoE expert weight tensors."""
    from concurrent.futures import ThreadPoolExecutor
    import torch

    def _hash_slice(arr_slice: np.ndarray) -> bytes:
        return hashlib.sha256(memoryview(arr_slice)).digest()

    root = hashlib.sha256()
    lm = model.model.language_model
    n_workers = min(8, max(1, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for li, lay in enumerate(lm.layers):
            for attr in ("gate_up_proj", "down_proj"):
                p = getattr(lay.mlp.experts, attr).detach()
                root.update(f"L{li}.{attr}:{tuple(p.shape)}:{p.dtype}".encode("utf-8"))
                n_exp = int(p.shape[0])
                for s in range(0, n_exp, 64):
                    chunk = p[s : s + 64].cpu().contiguous().view(torch.uint8).numpy()
                    # Split along axis 0 into deterministic sub-slices and hash in parallel (GIL-free)
                    sub_n = int(chunk.shape[0])
                    step = max(1, (sub_n + n_workers - 1) // n_workers)
                    slices = [chunk[i : i + step] for i in range(0, sub_n, step)]
                    for dig in pool.map(_hash_slice, slices):
                        root.update(dig)
    return root.hexdigest()


def format_chat_qa_ids(
    processor: Any, user_text: str, assistant_text: str, effort: str = "none", as_thinking: bool = False
) -> Any:
    """Format a user+assistant turn into token IDs for teacher-forced KLD/Hessian passes."""
    if as_thinking:
        asst_msg: dict[str, Any] = {
            "role": "assistant",
            "reasoning_content": assistant_text,
            "content": "",
        }
    else:
        asst_msg = {
            "role": "assistant",
            "content": [{"type": "text", "text": assistant_text}],
        }
    messages = [
        {"role": "user", "content": [{"type": "text", "text": user_text}]},
        asst_msg,
    ]
    out = processor.apply_chat_template(
        messages,
        reasoning_effort=effort,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    )
    return out["input_ids"]


def format_chat_prompt_ids(processor: Any, user_text: str, effort: str = "low") -> Any:
    messages = [{"role": "user", "content": [{"type": "text", "text": user_text}]}]
    out = processor.apply_chat_template(
        messages,
        reasoning_effort=effort,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    return out["input_ids"]


def eval_wt2_and_concise_kld(
    model: Any,
    wt2_chunks: list[Any],
    concise_qa_chunks: list[Any],
    nvml_mon: NVMLPowerMonitor,
    device: Any,
    ref_wt2_logp: list[Any] | None = None,
    ref_concise_logp: list[Any] | None = None,
) -> dict[str, Any]:
    """Compute held-out WT2 PPL/KLD and held-out concise chat-templated NLL/KLD."""
    import torch
    import torch.nn.functional as F

    wt2_nll_sum = 0.0
    wt2_tok_count = 0
    wt2_kld_sum = 0.0
    wt2_kld_toks = 0
    out_wt2_logp: list[Any] | None = [] if ref_wt2_logp is None else None

    with torch.no_grad():
        wt2_bs = 4
        for start_i in range(0, len(wt2_chunks), wt2_bs):
            batch_list = wt2_chunks[start_i : start_i + wt2_bs]
            inp = torch.cat(batch_list, dim=0).to(device)
            bsz = int(inp.shape[0])
            nvml_mon.add_tokens(int(inp.numel()))
            logits_b = model(input_ids=inp, use_cache=False).logits
            for bi in range(bsz):
                idx = start_i + bi
                logits = logits_b[bi, :-1, :].float()
                targets = inp[bi, 1:]
                logp = F.log_softmax(logits, dim=-1)
                nll = F.nll_loss(logp, targets, reduction="sum").item()
                wt2_nll_sum += float(nll)
                wt2_tok_count += int(targets.numel())
                if ref_wt2_logp is None:
                    out_wt2_logp.append(logp.to(torch.float16).cpu())
                else:
                    ref_lp = ref_wt2_logp[idx].to(device=device, dtype=torch.float32)
                    p_ref = torch.exp(ref_lp)
                    kl = torch.sum(p_ref * (ref_lp - logp), dim=-1).clamp_min(0.0).sum().item()
                    wt2_kld_sum += float(kl)
                    wt2_kld_toks += int(targets.numel())
                    del ref_lp, p_ref
                del logits, logp
            del logits_b, inp

        c_nll_sum = 0.0
        c_tok_count = 0
        c_kld_sum = 0.0
        c_kld_toks = 0
        out_c_logp: list[Any] | None = [] if ref_concise_logp is None else None
        for idx, chunk in enumerate(concise_qa_chunks):
            inp = chunk.to(device)
            nvml_mon.add_tokens(int(inp.shape[1]))
            logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            targets = inp[0, 1:]
            logp = F.log_softmax(logits, dim=-1)
            c_nll_sum += float(F.nll_loss(logp, targets, reduction="sum").item())
            c_tok_count += int(targets.numel())
            if ref_concise_logp is None:
                out_c_logp.append(logp.to(torch.float16).cpu())
            else:
                ref_lp = ref_concise_logp[idx].to(device=device, dtype=torch.float32)
                p_ref = torch.exp(ref_lp)
                kl = torch.sum(p_ref * (ref_lp - logp), dim=-1).clamp_min(0.0).sum().item()
                c_kld_sum += float(kl)
                c_kld_toks += int(targets.numel())
                del ref_lp, p_ref
            del logits, logp

    wt2_nll = wt2_nll_sum / max(wt2_tok_count, 1)
    c_nll = c_nll_sum / max(c_tok_count, 1)
    return {
        "wt2_nll": round(wt2_nll, 6),
        "wt2_ppl": round(math.exp(min(wt2_nll, 20.0)), 4),
        "wt2_kld": round(wt2_kld_sum / max(wt2_kld_toks, 1), 6) if ref_wt2_logp is not None else 0.0,
        "wt2_tokens": wt2_tok_count,
        "concise_nll": round(c_nll, 6),
        "concise_ppl": round(math.exp(min(c_nll, 20.0)), 4),
        "concise_kld": round(c_kld_sum / max(c_kld_toks, 1), 6) if ref_concise_logp is not None else 0.0,
        "concise_tokens": c_tok_count,
        "ref_wt2_logp": out_wt2_logp,
        "ref_concise_logp": out_c_logp,
    }


def eval_3pass_loop_telemetry(
    model: Any,
    eval_chunks: list[Any],
    nvml_mon: NVMLPowerMonitor,
    device: Any,
) -> dict[str, Any]:
    """Measure exact Pass 1->2 and Pass 2->3 hidden-state drift, cosine, and router turnover on core layers 6..17."""
    import torch
    import torch.nn.functional as F

    lm = model.model.language_model
    loop_start, loop_end, num_passes = get_loop_bounds(lm.config)
    core_layers = list(range(loop_start, loop_end))

    drift_12: dict[int, list[float]] = {li: [] for li in core_layers}
    drift_23: dict[int, list[float]] = {li: [] for li in core_layers}
    cos_12: dict[int, list[float]] = {li: [] for li in core_layers}
    cos_23: dict[int, list[float]] = {li: [] for li in core_layers}
    rturn_12: dict[int, list[float]] = {li: [] for li in core_layers}
    rturn_23: dict[int, list[float]] = {li: [] for li in core_layers}

    with torch.no_grad():
        loop_bs = 4
        for start_i in range(0, len(eval_chunks), loop_bs):
            batch_list = eval_chunks[start_i : start_i + loop_bs]
            h_passes: dict[int, list[Any]] = {li: [] for li in core_layers}
            r_passes: dict[int, list[Any]] = {li: [] for li in core_layers}
            handles = []
            for li in core_layers:
                lay = lm.layers[li]

                def _mk_h(idx: int):
                    def _hook(_m: Any, _i: Any, o: Any) -> None:
                        t = o[0] if isinstance(o, tuple) else o
                        h_passes[idx].append(t.detach().float().cpu())
                    return _hook

                def _mk_r(idx: int):
                    def _rh(_m: Any, _i: Any, o: tuple[Any, ...]) -> None:
                        _sc, r_idx = extract_router_scores_indices(o)
                        r_passes[idx].append(r_idx)
                    return _rh

                handles.append(lay.register_forward_hook(_mk_h(li)))
                handles.append(lay.mlp.gate.register_forward_hook(_mk_r(li)))
            try:
                inp = torch.cat(batch_list, dim=0).to(device)
                bsz = int(inp.shape[0])
                seq_len_b = int(inp.shape[1])
                nvml_mon.add_tokens(int(inp.numel()))
                _ = model(input_ids=inp, use_cache=False, logits_to_keep=1)
            finally:
                for h in handles:
                    h.remove()

            for li in core_layers:
                require(len(h_passes[li]) == num_passes, f"Expected {num_passes} passes at L{li}, got {len(h_passes[li])}")
                for bi in range(bsz):
                    h1, h2, h3 = h_passes[li][0][bi], h_passes[li][1][bi], h_passes[li][2][bi]
                    d12 = float((h2 - h1).norm().item() / max(float(h1.norm().item()), 1e-12))
                    d23 = float((h3 - h2).norm().item() / max(float(h2.norm().item()), 1e-12))
                    c12 = float(F.cosine_similarity(h1.reshape(-1, h1.shape[-1]), h2.reshape(-1, h2.shape[-1]), dim=-1).mean().item())
                    c23 = float(F.cosine_similarity(h2.reshape(-1, h2.shape[-1]), h3.reshape(-1, h3.shape[-1]), dim=-1).mean().item())
                    drift_12[li].append(d12)
                    drift_23[li].append(d23)
                    cos_12[li].append(c12)
                    cos_23[li].append(c23)

                    s0, s1 = bi * seq_len_b, (bi + 1) * seq_len_b
                    r1, r2, r3 = r_passes[li][0][s0:s1], r_passes[li][1][s0:s1], r_passes[li][2][s0:s1]
                    n_t = r1.shape[0]
                    t12 = np.mean([1.0 - len(set(r1[t].tolist()) & set(r2[t].tolist())) / 8.0 for t in range(n_t)])
                    t23 = np.mean([1.0 - len(set(r2[t].tolist()) & set(r3[t].tolist())) / 8.0 for t in range(n_t)])
                    rturn_12[li].append(float(t12))
                    rturn_23[li].append(float(t23))

    per_layer = {}
    for li in core_layers:
        per_layer[str(li)] = {
            "rel_drift_p1_p2": round(float(np.mean(drift_12[li])), 5),
            "rel_drift_p2_p3": round(float(np.mean(drift_23[li])), 5),
            "cos_p1_p2": round(float(np.mean(cos_12[li])), 5),
            "cos_p2_p3": round(float(np.mean(cos_23[li])), 5),
            "router_turnover_p1_p2": round(float(np.mean(rturn_12[li])), 5),
            "router_turnover_p2_p3": round(float(np.mean(rturn_23[li])), 5),
        }
    return {
        "mean_rel_drift_p1_p2": round(float(np.mean([v["rel_drift_p1_p2"] for v in per_layer.values()])), 5),
        "mean_rel_drift_p2_p3": round(float(np.mean([v["rel_drift_p2_p3"] for v in per_layer.values()])), 5),
        "mean_cos_p1_p2": round(float(np.mean([v["cos_p1_p2"] for v in per_layer.values()])), 5),
        "mean_cos_p2_p3": round(float(np.mean([v["cos_p2_p3"] for v in per_layer.values()])), 5),
        "mean_router_turnover_p1_p2": round(float(np.mean([v["router_turnover_p1_p2"] for v in per_layer.values()])), 5),
        "mean_router_turnover_p2_p3": round(float(np.mean([v["router_turnover_p2_p3"] for v in per_layer.values()])), 5),
        "per_core_layer": per_layer,
    }


def build_dream_and_adv_bundle(
    model: Any,
    wt2_cal_chunks: list[Any],
    wt2_eval_chunks: list[Any],
    device: Any,
    seed: int = 42,
    seq_len: int = 160,
    n_cal_per_mode: int = 4,
    n_eval_per_mode: int = 4,
    adv_n_chunks: int = 4,
    adv_eps_rel: float = 0.05,
) -> dict[str, Any]:
    """Disjoint off-manifold dream cal/eval sets and 5% RMS WT2 embedding perturbations."""
    import torch

    lm = model.model.language_model
    emb_mod = lm.embed_tokens
    hidden_size = int(lm.config.hidden_size)
    unpadded_vocab = int(lm.config.unpadded_vocab_size)

    with torch.no_grad():
        s_emb = emb_mod(wt2_cal_chunks[0][:, :seq_len].to(device)).float()
        emb_rms = float(s_emb.pow(2).mean().sqrt().item())
        del s_emb

    def _make_set(s_tok: int, s_emb: int, n_per: int) -> list[dict[str, Any]]:
        gt = torch.Generator(device="cpu")
        gt.manual_seed(s_tok)
        ge = torch.Generator(device="cpu")
        ge.manual_seed(s_emb)
        items: list[dict[str, Any]] = []
        for _ in range(n_per):
            ids = torch.randint(16, min(unpadded_vocab - 100, 150000), (1, seq_len), generator=gt, dtype=torch.long)
            items.append({"mode": "random_tokens", "input_ids": ids, "embeds": None})
        dummy_ids = torch.full((1, seq_len), 100, dtype=torch.long)
        for _ in range(n_per):
            emb = (torch.randn((1, seq_len, hidden_size), generator=ge, dtype=torch.float32) * emb_rms).to(
                torch.bfloat16
            )
            items.append({"mode": "gaussian_embeds", "input_ids": dummy_ids, "embeds": emb})
        return items

    dream_cal = _make_set(seed + 3001, seed + 3002, n_cal_per_mode)
    dream_eval = _make_set(seed + 7001, seed + 7002, n_eval_per_mode)

    g_adv = torch.Generator(device="cpu")
    g_adv.manual_seed(seed + 9001)
    adv_items: list[dict[str, Any]] = []
    for chunk in wt2_eval_chunks[:adv_n_chunks]:
        t_ids = chunk[:, :seq_len].clone()
        delta = (
            torch.randn((1, seq_len, hidden_size), generator=g_adv, dtype=torch.float32)
            * (adv_eps_rel * emb_rms)
        ).to(torch.bfloat16)
        adv_items.append({"input_ids": t_ids, "delta_emb": delta})

    return {
        "emb_rms": round(emb_rms, 6),
        "seq_len": seq_len,
        "dream_cal": dream_cal,
        "dream_eval": dream_eval,
        "adv_items": adv_items,
        "adv_eps_rel": adv_eps_rel,
    }


def eval_dream_and_adv_sensitivity(
    model: Any,
    dream_bundle: dict[str, Any],
    nvml_mon: NVMLPowerMonitor,
    device: Any,
) -> dict[str, Any]:
    """Measure OOD depth amplification (DreamAmp), core loop-pass amplification, and 5% RMS AdvAmp."""
    import torch
    import torch.nn.functional as F

    lm = model.model.language_model
    emb_mod = lm.embed_tokens
    norm_mod = lm.norm
    layers = lm.layers
    first_layer = layers[0]
    _ls_d, loop_end_d, _np_d = get_loop_bounds(lm.config)
    core_last = layers[loop_end_d - 1]
    last_layer = layers[-1]

    def _run_capture(
        input_ids: Any,
        override_embeds: Any = None,
        add_delta_embeds: Any = None,
        capture_routers: bool = False,
    ) -> dict[str, Any]:
        cap: dict[str, Any] = {
            "emb": None,
            "l0": None,
            "core_passes": [],
            "l23": None,
            "norm": None,
            "routers": [],
        }
        handles = []

        def _emb_hook(_m: Any, _i: Any, out: Any) -> Any:
            if override_embeds is not None:
                y = override_embeds.to(device=out.device, dtype=out.dtype)
            elif add_delta_embeds is not None:
                y = out + add_delta_embeds.to(device=out.device, dtype=out.dtype)
            else:
                y = out
            cap["emb"] = y.detach().float()
            return y

        def _t0(o: Any) -> Any:
            return (o[0] if isinstance(o, tuple) else o).detach().float()

        handles.append(emb_mod.register_forward_hook(_emb_hook))
        handles.append(first_layer.register_forward_hook(lambda _m, _i, o: cap.__setitem__("l0", _t0(o))))
        handles.append(core_last.register_forward_hook(lambda _m, _i, o: cap["core_passes"].append(_t0(o))))
        handles.append(last_layer.register_forward_hook(lambda _m, _i, o: cap.__setitem__("l23", _t0(o))))
        handles.append(norm_mod.register_forward_hook(lambda _m, _i, o: cap.__setitem__("norm", _t0(o))))
        if capture_routers:
            for lay in layers:
                handles.append(
                    lay.mlp.gate.register_forward_hook(
                        lambda _m, _i, o: cap["routers"].append(extract_router_scores_indices(o)[1])
                    )
                )
        try:
            inp_dev = input_ids.to(device)
            nvml_mon.add_tokens(int(inp_dev.numel()))
            out = model(input_ids=inp_dev, use_cache=False, logits_to_keep=32)
            cap["logp"] = F.log_softmax(out.logits.float(), dim=-1).cpu()
        finally:
            for h in handles:
                h.remove()
        return cap

    acc: dict[str, dict[str, float]] = {
        "all": {"emb_sq": 0.0, "l0_sq": 0.0, "p1_sq": 0.0, "p3_sq": 0.0, "l23_sq": 0.0, "norm_sq": 0.0, "n": 0.0},
        "random_tokens": {"emb_sq": 0.0, "l0_sq": 0.0, "p1_sq": 0.0, "p3_sq": 0.0, "l23_sq": 0.0, "norm_sq": 0.0, "n": 0.0},
        "gaussian_embeds": {"emb_sq": 0.0, "l0_sq": 0.0, "p1_sq": 0.0, "p3_sq": 0.0, "l23_sq": 0.0, "norm_sq": 0.0, "n": 0.0},
    }
    with torch.no_grad():
        for mode_name in ("random_tokens", "gaussian_embeds"):
            m_items = [it for it in dream_bundle["dream_eval"] if it["mode"] == mode_name]
            if not m_items:
                continue
            b_ids = torch.cat([it["input_ids"] for it in m_items], dim=0)
            b_emb = torch.cat([it["embeds"] for it in m_items], dim=0) if m_items[0]["embeds"] is not None else None
            c = _run_capture(b_ids, override_embeds=b_emb)
            e_sq = float((c["emb"] ** 2).sum().double().item())
            l0_sq = float((c["l0"] ** 2).sum().double().item())
            p1_sq = float((c["core_passes"][0] ** 2).sum().double().item())
            p3_sq = float((c["core_passes"][-1] ** 2).sum().double().item())
            l23_sq = float((c["l23"] ** 2).sum().double().item())
            n_sq = float((c["norm"] ** 2).sum().double().item())
            for b in ("all", mode_name):
                acc[b]["emb_sq"] += e_sq
                acc[b]["l0_sq"] += l0_sq
                acc[b]["p1_sq"] += p1_sq
                acc[b]["p3_sq"] += p3_sq
                acc[b]["l23_sq"] += l23_sq
                acc[b]["norm_sq"] += n_sq
                acc[b]["n"] += float(c["norm"].numel())

        adv_l0_sq = 0.0
        adv_l23_sq = 0.0
        adv_n_diff_sq = 0.0
        adv_n_base_sq = 0.0
        adv_inp_sq = 0.0
        adv_kls: list[float] = []
        adv_flips: list[float] = []
        adv_list = dream_bundle["adv_items"]
        if adv_list:
            b_adv_ids = torch.cat([it["input_ids"] for it in adv_list], dim=0)
            b_adv_delta = torch.cat([it["delta_emb"] for it in adv_list], dim=0)
            cc = _run_capture(b_adv_ids, capture_routers=True)
            cp = _run_capture(b_adv_ids, add_delta_embeds=b_adv_delta, capture_routers=True)
            adv_l0_sq += float(((cp["l0"] - cc["l0"]) ** 2).sum().double().item())
            adv_l23_sq += float(((cp["l23"] - cc["l23"]) ** 2).sum().double().item())
            adv_n_diff_sq += float(((cp["norm"] - cc["norm"]) ** 2).sum().double().item())
            adv_n_base_sq += float((cc["norm"] ** 2).sum().double().item())
            df = b_adv_delta.float()
            adv_inp_sq += float((df * df).sum().double().item())
            p_c = torch.exp(cc["logp"])
            kl_per_item = torch.sum(p_c * (cc["logp"] - cp["logp"]), dim=-1).clamp_min(0.0).mean(dim=-1)
            adv_kls.extend(float(v) for v in kl_per_item.tolist())
            step_flips = []
            for rc, rp in zip(cc["routers"], cp["routers"]):
                n_t = min(rc.shape[0], rp.shape[0])
                fl = np.mean([1.0 - len(set(rc[t].tolist()) & set(rp[t].tolist())) / 8.0 for t in range(n_t)])
                step_flips.append(float(fl))
            adv_flips.append(float(np.mean(step_flips)))

    def _sum_dream(b: dict[str, float]) -> dict[str, float]:
        return {
            "l23_over_l0": round(math.sqrt(b["l23_sq"] / max(b["l0_sq"], 1e-12)), 6),
            "l23_over_embed": round(math.sqrt(b["l23_sq"] / max(b["emb_sq"], 1e-12)), 6),
            "core_p3_over_p1": round(math.sqrt(b["p3_sq"] / max(b["p1_sq"], 1e-12)), 6),
            "post_norm_rms": round(math.sqrt(b["norm_sq"] / max(b["n"], 1.0)), 6),
        }

    all_d = _sum_dream(acc["all"])
    return {
        "dream_amp_l23_over_l0": all_d["l23_over_l0"],
        "dream_amp_l23_over_embed": all_d["l23_over_embed"],
        "dream_core_p3_over_p1": all_d["core_p3_over_p1"],
        "dream_by_mode": {
            "random_tokens": _sum_dream(acc["random_tokens"]),
            "gaussian_embeds": _sum_dream(acc["gaussian_embeds"]),
        },
        "adv_amp_l23_over_l0": round(math.sqrt(adv_l23_sq / max(adv_l0_sq, 1e-12)), 6),
        "adv_amp_l23_over_delta": round(math.sqrt(adv_l23_sq / max(adv_inp_sq, 1e-12)), 6),
        "adv_amp_post_norm_ratio": round(math.sqrt(adv_n_diff_sq / max(adv_n_base_sq, 1e-12)), 6),
        "adv_logit_kl": round(float(np.mean(adv_kls)), 6),
        "adv_router_flip_rate": round(float(np.mean(adv_flips)), 5),
    }


def eval_generation_suite(
    model: Any,
    processor: Any,
    prompts: list[dict[str, str]],
    nvml_mon: NVMLPowerMonitor,
    device: Any,
    effort: str,
    max_new_tokens: int,
    use_batched: bool = True,
    batch_size: int = 12,
) -> dict[str, Any]:
    """Deterministic greedy decode measuring exact answer accuracy, token count, and stall telemetry."""
    import torch

    pad_id = int(processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 199999)
    raw_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if raw_eos is None:
        raw_eos = processor.tokenizer.eos_token_id
    if isinstance(raw_eos, (list, tuple)):
        eos_ids = {int(x) for x in raw_eos}
    elif raw_eos is not None:
        eos_ids = {int(raw_eos)}
    else:
        eos_ids = {200006}

    items = []
    n_correct = 0
    n_stalled = 0
    tot_tokens = 0
    rep4_vals = []
    self_check_vals = []
    t_suite = time.monotonic()

    with torch.no_grad():
        if use_batched and len(prompts) > 1:
            for start_i in range(0, len(prompts), batch_size):
                sub = prompts[start_i : start_i + batch_size]
                raw_ids = [format_chat_prompt_ids(processor, sp["prompt"], effort=effort)[0] for sp in sub]
                in_lens = [int(x.shape[0]) for x in raw_ids]
                max_in = max(in_lens)
                batch_ids = torch.full((len(sub), max_in), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(sub), max_in), dtype=torch.long, device=device)
                for bi, x in enumerate(raw_ids):
                    ln = int(x.shape[0])
                    batch_ids[bi, max_in - ln :] = x.to(device)
                    attn_mask[bi, max_in - ln :] = 1
                t0 = time.monotonic()
                out_ids = model.generate(
                    input_ids=batch_ids,
                    attention_mask=attn_mask,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=pad_id,
                )
                dt_batch = time.monotonic() - t0
                dt_per_item = round(dt_batch / float(len(sub)), 3)
                batch_gen_sum = 0
                for bi, spec in enumerate(sub):
                    gen_seq = out_ids[bi, max_in:].tolist()
                    trimmed: list[int] = []
                    ended_eos = False
                    for tok in gen_seq:
                        t_int = int(tok)
                        if t_int in eos_ids:
                            trimmed.append(t_int)
                            ended_eos = True
                            break
                        if t_int == pad_id:
                            break
                        trimmed.append(t_int)
                    n_gen = len(trimmed)
                    batch_gen_sum += n_gen
                    nvml_mon.add_tokens(in_lens[bi] + n_gen)
                    raw_text = processor.tokenizer.decode(trimmed, skip_special_tokens=False)
                    hit_max = (n_gen >= max_new_tokens) and (not ended_eos)
                    tel = measure_text_loop_telemetry(raw_text, n_gen, hit_max)
                    ok, got = score_integer_answer(raw_text, spec["expected"])
                    if ok:
                        n_correct += 1
                    if tel["stalled"]:
                        n_stalled += 1
                    tot_tokens += n_gen
                    rep4_vals.append(tel["rep4_rate"])
                    self_check_vals.append(tel["self_check_count"])
                    items.append(
                        {
                            "id": spec["id"],
                            "expected": spec["expected"],
                            "got": got,
                            "correct": ok,
                            "gen_tokens": n_gen,
                            "hit_max_tokens": hit_max,
                            "rep4_rate": tel["rep4_rate"],
                            "rep8_rate": tel["rep8_rate"],
                            "self_check_count": tel["self_check_count"],
                            "stalled": tel["stalled"],
                            "wall_secs": dt_per_item,
                            "text_preview": raw_text[-200:].replace("\n", " "),
                        }
                    )
                agg_tps = round(batch_gen_sum / max(dt_batch, 1e-3), 1)
                log(
                    f"  gen[{effort}] batch({len(sub)}): {batch_gen_sum} tok in {round(dt_batch, 1)}s "
                    f"({agg_tps} agg tok/s) | ok_so_far={n_correct}/{len(items)}"
                )
        else:
            for spec in prompts:
                inp_ids = format_chat_prompt_ids(processor, spec["prompt"], effort=effort).to(device)
                in_len = int(inp_ids.shape[1])
                t0 = time.monotonic()
                out_ids = model.generate(
                    input_ids=inp_ids,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=pad_id,
                )
                dt = round(time.monotonic() - t0, 3)
                gen_ids = out_ids[0, in_len:]
                n_gen = int(gen_ids.shape[0])
                nvml_mon.add_tokens(in_len + n_gen)
                raw_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=False)
                ended_eos = n_gen > 0 and int(gen_ids[-1].item()) in eos_ids
                hit_max = (n_gen >= max_new_tokens) and (not ended_eos)
                tel = measure_text_loop_telemetry(raw_text, n_gen, hit_max)
                ok, got = score_integer_answer(raw_text, spec["expected"])
                if ok:
                    n_correct += 1
                if tel["stalled"]:
                    n_stalled += 1
                tot_tokens += n_gen
                rep4_vals.append(tel["rep4_rate"])
                self_check_vals.append(tel["self_check_count"])
                items.append(
                    {
                        "id": spec["id"],
                        "expected": spec["expected"],
                        "got": got,
                        "correct": ok,
                        "gen_tokens": n_gen,
                        "hit_max_tokens": hit_max,
                        "rep4_rate": tel["rep4_rate"],
                        "rep8_rate": tel["rep8_rate"],
                        "self_check_count": tel["self_check_count"],
                        "stalled": tel["stalled"],
                        "wall_secs": dt,
                        "text_preview": raw_text[-200:].replace("\n", " "),
                    }
                )
                if len(items) == 1:
                    tps = round(n_gen / max(dt, 1e-3), 1)
                    log(f"  gen[{effort}] {spec['id']} (1/{len(prompts)}): {n_gen} tok in {dt}s ({tps} tok/s) ok={ok} got={got!r}")
    n = len(prompts)
    return {
        "n_prompts": n,
        "effort": effort,
        "max_new_tokens": max_new_tokens,
        "batched_decode": bool(use_batched and len(prompts) > 1),
        "suite_wall_secs": round(time.monotonic() - t_suite, 2),
        "n_correct": n_correct,
        "accuracy": round(n_correct / float(max(n, 1)), 5),
        "n_stalled": n_stalled,
        "stall_rate": round(n_stalled / float(max(n, 1)), 5),
        "mean_gen_tokens": round(tot_tokens / float(max(n, 1)), 2),
        "total_gen_tokens": tot_tokens,
        "mean_rep4_rate": round(float(np.mean(rep4_vals)), 5),
        "mean_self_checks": round(float(np.mean(self_check_vals)), 3),
        "items": items,
    }


def collect_hessians_routers_and_rem(
    model: Any,
    targets: list[dict[str, Any]],
    wt2_cal_chunks: list[Any],
    concise_cal_chunks: list[Any],
    wt2_eval_chunks: list[Any],
    dream_cal_items: list[dict[str, Any]],
    loop_trap_cal_chunks: list[Any],
    nvml_mon: NVMLPowerMonitor,
    device: Any,
    seed: int = 42,
    rem_k: int = 64,
) -> dict[str, Any]:
    """1-pass disjoint Hessian accumulation, 48-step router capture, cross-pass Hessian shift, and V_REM extraction."""
    import torch

    lm = model.model.language_model
    loop_start, loop_end, num_passes = get_loop_bounds(lm.config)
    n_layers = int(lm.config.num_hidden_layers)
    h_dim = int(lm.config.hidden_size)

    # 1. Accumulate H_cal on CPU float32 for all 192 control-plane targets + capture 48-step cal routing
    #    Also track per-pass Hessians on core layers 6..17 q_proj for exact cross-pass Hessian shift!
    log(f"Stage B1-0/Cal: 1-pass Hessian + 48-step router capture across {len(targets)} targets...")
    t_cal = time.monotonic()
    h_cal: dict[str, Any] = {t["name"]: torch.zeros((t["in_features"], t["in_features"]), dtype=torch.float32) for t in targets}
    n_cal_toks: dict[str, int] = {t["name"]: 0 for t in targets}

    # Per-pass Hessians (half-A and half-B for split-half null!) on core layers 6..17 attn.q_proj
    core_pass_h_a: dict[tuple[int, int], Any] = {}
    core_pass_h_b: dict[tuple[int, int], Any] = {}
    for li in range(loop_start, loop_end):
        for p in range(num_passes):
            core_pass_h_a[(li, p)] = torch.zeros((h_dim, h_dim), dtype=torch.float32)
            core_pass_h_b[(li, p)] = torch.zeros((h_dim, h_dim), dtype=torch.float32)
    core_pass_counter: dict[int, int] = {li: 0 for li in range(loop_start, loop_end)}
    chunk_half_flag = {"is_b": False}

    # Router capture keyed by (layer_idx, pass_idx) -> list of arrays
    cal_r_idx: dict[tuple[int, int], list[np.ndarray]] = {}
    cal_r_wgt: dict[tuple[int, int], list[np.ndarray]] = {}
    for li in range(n_layers):
        n_p = num_passes if loop_start <= li < loop_end else 1
        for p in range(n_p):
            cal_r_idx[(li, p)] = []
            cal_r_wgt[(li, p)] = []
    router_pass_ctr: dict[int, int] = {li: 0 for li in range(n_layers)}

    handles = []
    for t in targets:
        tname = t["name"]
        li = t["layer_idx"]
        is_core_q = (t["group"] == "attn" and tname.endswith(".q_proj") and loop_start <= li < loop_end)

        def _mk_pre(name: str, layer_i: int, track_pass: bool):
            def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                gram = torch.matmul(x.t(), x).cpu()
                h_cal[name].add_(gram)
                n_cal_toks[name] += int(x.shape[0])
                if track_pass:
                    p_idx = core_pass_counter[layer_i] % num_passes
                    core_pass_counter[layer_i] += 1
                    if chunk_half_flag["is_b"]:
                        core_pass_h_b[(layer_i, p_idx)].add_(gram)
                    else:
                        core_pass_h_a[(layer_i, p_idx)].add_(gram)
            return _pre

        handles.append(t["module"].register_forward_pre_hook(_mk_pre(tname, li, is_core_q)))

    for li, lay in enumerate(lm.layers):
        n_p = num_passes if loop_start <= li < loop_end else 1

        def _mk_r(layer_i: int, max_p: int):
            def _rh(_m: Any, _i: Any, o: tuple[Any, ...]) -> None:
                p_idx = router_pass_ctr[layer_i] % max_p
                router_pass_ctr[layer_i] += 1
                sc_np, idx_np = extract_router_scores_indices(o)
                cal_r_wgt[(layer_i, p_idx)].append(sc_np)
                cal_r_idx[(layer_i, p_idx)].append(idx_np)
            return _rh

        handles.append(lay.mlp.gate.register_forward_hook(_mk_r(li, n_p)))

    # Batch equal-length WT2 calibration chunks (half-A = first 14 chunks; half-B = last 2 WT2 + 12 concise)
    cal_batches: list[tuple[bool, list[Any]]] = []
    half_cut = (len(wt2_cal_chunks) + len(concise_cal_chunks)) // 2
    wt2_a = list(wt2_cal_chunks[: min(half_cut, len(wt2_cal_chunks))])
    wt2_b = list(wt2_cal_chunks[min(half_cut, len(wt2_cal_chunks)) :])
    for s_i in range(0, len(wt2_a), 4):
        cal_batches.append((False, wt2_a[s_i : s_i + 4]))
    for s_i in range(0, len(wt2_b), 4):
        cal_batches.append((True, wt2_b[s_i : s_i + 4]))
    for ci, ch in enumerate(concise_cal_chunks):
        cal_batches.append(((len(wt2_cal_chunks) + ci) >= half_cut, [ch]))

    try:
        with torch.no_grad():
            for is_b, b_list in cal_batches:
                chunk_half_flag["is_b"] = is_b
                for li in core_pass_counter:
                    core_pass_counter[li] = 0
                for li in router_pass_ctr:
                    router_pass_ctr[li] = 0
                inp = torch.cat(b_list, dim=0).to(device) if len(b_list) > 1 else b_list[0].to(device)
                nvml_mon.add_tokens(int(inp.numel()))
                _ = model(input_ids=inp, use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()

    for name in h_cal:
        h_cal[name].div_(float(max(n_cal_toks[name], 1)))
    log(f"Cal Hessians + 48-step cal routing done in {round(time.monotonic() - t_cal, 2)}s")

    # Compute exact cross-pass Hessian shift on core layers 6..17 vs split-half null
    cross_pass_hessian: dict[str, Any] = {}
    s12_list, s23_list, s13_list, null_list = [], [], [], []
    for li in range(loop_start, loop_end):
        ha = [core_pass_h_a[(li, p)] for p in range(num_passes)]
        hb = [core_pass_h_b[(li, p)] for p in range(num_passes)]
        h_tot = [ha[p] + hb[p] for p in range(num_passes)]
        # Normalize each by trace so shift measures structural/subspace change
        h_tot_n = [m / max(float(torch.trace(m).item()), 1e-12) for m in h_tot]
        ha_n = [m / max(float(torch.trace(m).item()), 1e-12) for m in ha]
        hb_n = [m / max(float(torch.trace(m).item()), 1e-12) for m in hb]

        def _rel_frob(m1: Any, m2: Any) -> float:
            return float((m2 - m1).norm().item() / max(float(m1.norm().item()), 1e-12))

        s12 = _rel_frob(h_tot_n[0], h_tot_n[1])
        s23 = _rel_frob(h_tot_n[1], h_tot_n[2])
        s13 = _rel_frob(h_tot_n[0], h_tot_n[2])
        null_sh = float(np.mean([_rel_frob(ha_n[p], hb_n[p]) for p in range(num_passes)]))
        s12_list.append(s12)
        s23_list.append(s23)
        s13_list.append(s13)
        null_list.append(null_sh)
        cross_pass_hessian[str(li)] = {
            "shift_p1_p2": round(s12, 5),
            "shift_p2_p3": round(s23, 5),
            "shift_p1_p3": round(s13, 5),
            "split_half_null": round(null_sh, 5),
            "p1_p2_over_null": round(s12 / max(null_sh, 1e-9), 3),
        }
    del core_pass_h_a, core_pass_h_b
    gc.collect()

    # 2. Capture held-out 48-step eval routing on WT2 eval chunks
    log("Capturing held-out 48-step WT2 eval routing...")
    ev_r_idx: dict[tuple[int, int], list[np.ndarray]] = {}
    ev_r_wgt: dict[tuple[int, int], list[np.ndarray]] = {}
    for li in range(n_layers):
        n_p = num_passes if loop_start <= li < loop_end else 1
        for p in range(n_p):
            ev_r_idx[(li, p)] = []
            ev_r_wgt[(li, p)] = []
    ev_handles = []
    for li, lay in enumerate(lm.layers):
        n_p = num_passes if loop_start <= li < loop_end else 1

        def _mk_er(layer_i: int, max_p: int):
            def _rh(_m: Any, _i: Any, o: tuple[Any, ...]) -> None:
                p_idx = router_pass_ctr[layer_i] % max_p
                router_pass_ctr[layer_i] += 1
                sc_np, idx_np = extract_router_scores_indices(o)
                ev_r_wgt[(layer_i, p_idx)].append(sc_np)
                ev_r_idx[(layer_i, p_idx)].append(idx_np)
            return _rh

        ev_handles.append(lay.mlp.gate.register_forward_hook(_mk_er(li, n_p)))
    try:
        with torch.no_grad():
            for s_i in range(0, len(wt2_eval_chunks), 4):
                for li in router_pass_ctr:
                    router_pass_ctr[li] = 0
                inp = torch.cat(wt2_eval_chunks[s_i : s_i + 4], dim=0).to(device)
                nvml_mon.add_tokens(int(inp.numel()))
                _ = model(input_ids=inp, use_cache=False, logits_to_keep=1)
    finally:
        for h in ev_handles:
            h.remove()

    # 3. Capture disjoint dream + loop-trap activations for V_REM extraction (subsampled to <=1536 toks/target)
    log("Capturing disjoint dream + loop-trap activations for H-orthogonal V_REM...")
    t_rem = time.monotonic()
    x_rem_buf: dict[str, list[Any]] = {t["name"]: [] for t in targets}
    rem_handles = []
    for t in targets:
        tname = t["name"]

        def _mk_x(name: str):
            def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                x = inp[0].detach().to(torch.float16).reshape(-1, inp[0].shape[-1])
                # Subsample evenly if long so CPU RAM stays tiny (~2 GiB max)
                if x.shape[0] > 96:
                    step = max(1, x.shape[0] // 96)
                    x = x[::step][:96]
                x_rem_buf[name].append(x.cpu())
            return _pre

        rem_handles.append(t["module"].register_forward_pre_hook(_mk_x(tname)))

    emb_mod = lm.embed_tokens
    try:
        with torch.no_grad():
            for item in dream_cal_items:
                ov = item["embeds"]
                eh = None
                if ov is not None:
                    eh = emb_mod.register_forward_hook(
                        lambda _m, _i, out, _ov=ov: _ov.to(device=out.device, dtype=out.dtype)
                    )
                try:
                    inp = item["input_ids"].to(device)
                    nvml_mon.add_tokens(int(inp.shape[1]))
                    _ = model(input_ids=inp, use_cache=False, logits_to_keep=1)
                finally:
                    if eh is not None:
                        eh.remove()
            for chunk in loop_trap_cal_chunks:
                inp = chunk.to(device)
                nvml_mon.add_tokens(int(inp.shape[1]))
                _ = model(input_ids=inp, use_cache=False, logits_to_keep=1)
    finally:
        for h in rem_handles:
            h.remove()

    # 4. Extract V_REM, V_rand_rem, V_rand_raw on GPU one matrix at a time (< 5s total!)
    v_rem_map: dict[str, Any] = {}
    v_rand_rem_map: dict[str, Any] = {}
    v_rand_raw_map: dict[str, Any] = {}
    orth_leaks: list[float] = []
    cal_leaks_rem: list[float] = []
    cal_leaks_rrem: list[float] = []
    cal_leaks_raw: list[float] = []
    prot_tr_fracs: list[float] = []

    for idx_t, t in enumerate(targets):
        name = t["name"]
        d_in = t["in_features"]
        prot_rank = min(1024, max(256, d_in // 4))
        h_gpu = h_cal[name].to(device=device, dtype=torch.float32)
        u_t, tr_cap = compute_fast_protected_subspace(h_gpu, rank=prot_rank, seed_int=seed + 1000 + idx_t)
        x_cat = torch.cat(x_rem_buf[name], dim=0).to(device=device, dtype=torch.float32)
        rm = compute_fast_rem_subspace_from_activations(
            x_cat, u_t, h_gpu, max_k=rem_k, null_seed=seed + 2000 + idx_t
        )
        v_rem_map[name] = rm["v_rem"]
        v_rand_rem_map[name] = rm["v_rand_rem"]
        v_rand_raw_map[name] = rm["v_rand_raw"]
        orth_leaks.append(rm["orth_leak"])
        cal_leaks_rem.append(rm["cal_leak_rem"])
        cal_leaks_rrem.append(rm["cal_leak_rand_rem"])
        cal_leaks_raw.append(rm["cal_leak_rand_raw"])
        prot_tr_fracs.append(tr_cap)
        x_rem_buf[name].clear()
        del h_gpu, u_t, x_cat
        # Free H_cal matrix after extraction to save RAM
        h_cal[name] = None

    torch.cuda.empty_cache()
    gc.collect()

    rem_extract_summary = {
        "n_targets": len(targets),
        "n_attn_targets": sum(1 for t in targets if t["group"] == "attn"),
        "n_loop_controller_targets": sum(1 for t in targets if t["group"] == "loop_controller"),
        "n_router_targets": sum(1 for t in targets if t["group"] == "router"),
        "rem_rank_k": rem_k,
        "protected_rank_rule": "min(1024, max(256, d_in // 4))",
        "mean_protected_trace_frac": round(float(np.mean(prot_tr_fracs)), 5),
        "min_protected_trace_frac": round(float(np.min(prot_tr_fracs)), 5),
        "max_orth_leak": round(float(np.max(orth_leaks)), 8),
        "mean_cal_leak_rem": round(float(np.mean(cal_leaks_rem)), 6),
        "mean_cal_leak_rand_rem": round(float(np.mean(cal_leaks_rrem)), 6),
        "mean_cal_leak_rand_raw": round(float(np.mean(cal_leaks_raw)), 6),
        "extract_secs": round(time.monotonic() - t_rem, 2),
    }
    log(
        f"192-target REM extracted in {rem_extract_summary['extract_secs']}s | "
        f"max_orth_leak={rem_extract_summary['max_orth_leak']:.2e} | "
        f"cal_leak REM={rem_extract_summary['mean_cal_leak_rem']:.5f} vs raw={rem_extract_summary['mean_cal_leak_rand_raw']:.5f} | "
        f"prot_tr={rem_extract_summary['mean_protected_trace_frac']:.4f}"
    )

    return {
        "v_rem": v_rem_map,
        "v_rand_rem": v_rand_rem_map,
        "v_rand_raw": v_rand_raw_map,
        "rem_extract_summary": rem_extract_summary,
        "cal_r_idx": {k: np.concatenate(v, axis=0) for k, v in cal_r_idx.items()},
        "cal_r_wgt": {k: np.concatenate(v, axis=0) for k, v in cal_r_wgt.items()},
        "ev_r_idx": {k: np.concatenate(v, axis=0) for k, v in ev_r_idx.items()},
        "ev_r_wgt": {k: np.concatenate(v, axis=0) for k, v in ev_r_wgt.items()},
        "cross_pass_hessian_summary": {
            "mean_shift_p1_p2": round(float(np.mean(s12_list)), 5),
            "mean_shift_p2_p3": round(float(np.mean(s23_list)), 5),
            "mean_shift_p1_p3": round(float(np.mean(s13_list)), 5),
            "mean_split_half_null": round(float(np.mean(null_list)), 5),
            "mean_p1_p2_over_null": round(float(np.mean(s12_list)) / max(float(np.mean(null_list)), 1e-9), 3),
            "per_core_layer": cross_pass_hessian,
        },
    }


def apply_control_plane_arm(
    targets: list[dict[str, Any]],
    orig_weights_cpu: dict[str, Any],
    v_map: dict[str, Any] | None,
    eps: float,
    allowed_groups: set[str] | None = None,
    k: int = 64,
) -> dict[str, Any]:
    """Restore original control-plane weights and optionally apply W_REM(eps) to allowed_groups."""
    import torch

    n_modified = 0
    frob_sq_orig = 0.0
    frob_sq_delta = 0.0
    with torch.no_grad():
        for t in targets:
            name = t["name"]
            w_orig = orig_weights_cpu[name].to(device=t["weight"].device, dtype=t["weight"].dtype)
            if v_map is None or eps == 0.0 or (allowed_groups is not None and t["group"] not in allowed_groups):
                t["weight"].data.copy_(w_orig)
            else:
                w_new = apply_rem_contraction_matrix(w_orig, v_map[name], eps=eps, k=k)
                t["weight"].data.copy_(w_new)
                n_modified += 1
                frob_sq_orig += float((w_orig.float() ** 2).sum().double().item())
                frob_sq_delta += float(((w_new.float() - w_orig.float()) ** 2).sum().double().item())
    return {
        "n_modified": n_modified,
        "rel_frob_delta": round(math.sqrt(frob_sq_delta / max(frob_sq_orig, 1e-12)), 6) if n_modified > 0 else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inkling-2-Mini Looped-MoE USWS + BF16 Control-Plane REM Tomography")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run fast CPU mathematical selftest and exit")
    parser.add_argument("--out-dir", type=str, default="/mnt/inkling2_loop_rem_usws_receipts", help="Output receipt directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prereg-sha256", type=str, default="")
    parser.add_argument("--max-wall-mins", type=float, default=40.0)
    args = parser.parse_args()

    if args.cpu_selftest:
        res = run_cpu_selftest()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    require(torch.cuda.is_available(), "CUDA GPU required for live Inkling-2-Mini run")
    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)

    nvml = NVMLPowerMonitor(device_index=0, sample_hz=10.0)
    nvml.start()
    log(f"GPU: {nvml.gpu_name} ({nvml.vram_total_gib} GiB) | driver={nvml.driver_version} | torch={torch.__version__}")

    # Load model & processor
    t_load = time.monotonic()
    log(f"Loading processor & model {MODEL_ID} @ {MODEL_REV[:12]}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    from transformers.integrations.moe import (
        ALL_EXPERTS_FUNCTIONS,
        batched_mm_experts_forward,
        grouped_mm_experts_forward,
    )

    def _hybrid_grouped_batched_experts_forward(
        self_mod: Any, hidden_states: Any, top_k_index: Any, top_k_weights: Any
    ) -> Any:
        n_tok = int(hidden_states.shape[0])
        if n_tok <= 12:
            return batched_mm_experts_forward(self_mod, hidden_states, top_k_index, top_k_weights)
        return grouped_mm_experts_forward(self_mod, hidden_states, top_k_index, top_k_weights)

    ALL_EXPERTS_FUNCTIONS["hybrid_grouped_batched"] = _hybrid_grouped_batched_experts_forward

    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        experts_implementation="eager",
    )
    model.eval()
    # Offload unused vision tower to CPU for extra VRAM headroom
    if hasattr(model.model, "vision_tower"):
        model.model.vision_tower.to("cpu")
        torch.cuda.empty_cache()

    def _set_experts_impl(impl_name: str) -> None:
        model.config._experts_implementation = impl_name
        model.model.language_model.config._experts_implementation = impl_name
        for _lay in model.model.language_model.layers:
            if hasattr(_lay.mlp.experts, "config"):
                _lay.mlp.experts.config._experts_implementation = impl_name

    load_secs = round(time.monotonic() - t_load, 2)
    vram_post_load = round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3)
    log(f"Model loaded in {load_secs}s | VRAM allocated={vram_post_load} GiB")

    # Verify numerical parity between eager and hybrid_grouped_batched on BOTH decode (n_tok=2) and prefill (n_tok=32)
    with torch.no_grad():
        for _tag, _smoke_ids in (
            ("decode_2tok", torch.tensor([[100, 101]], dtype=torch.long, device=device)),
            ("prefill_32tok", torch.arange(100, 132, dtype=torch.long, device=device).unsqueeze(0)),
        ):
            _set_experts_impl("eager")
            t_eg = time.monotonic()
            _eg_logits = model(input_ids=_smoke_ids, use_cache=False, logits_to_keep=1).logits.float()
            dt_eg = round((time.monotonic() - t_eg) * 1000.0, 1)
            _set_experts_impl("hybrid_grouped_batched")
            t_bm = time.monotonic()
            _bm_logits = model(input_ids=_smoke_ids, use_cache=False, logits_to_keep=1).logits.float()
            dt_bm = round((time.monotonic() - t_bm) * 1000.0, 1)
            _parity_diff = float((_eg_logits - _bm_logits).abs().max().item())
            _parity_mean = float((_eg_logits - _bm_logits).abs().mean().item())
            _parity_cos = float(
                torch.nn.functional.cosine_similarity(
                    _eg_logits.reshape(1, -1), _bm_logits.reshape(1, -1), dim=-1
                ).item()
            )
            _p_eg = torch.softmax(_eg_logits[0, -1], dim=-1)
            _lp_eg = torch.log_softmax(_eg_logits[0, -1], dim=-1)
            _lp_bm = torch.log_softmax(_bm_logits[0, -1], dim=-1)
            _parity_kl = float(torch.sum(_p_eg * (_lp_eg - _lp_bm)).clamp_min(0.0).item())
            require(torch.isfinite(_bm_logits).all().item(), f"Non-finite logits on hybrid_grouped_batched ({_tag})")
            require(
                _parity_cos > 0.995 and _parity_kl < 0.05,
                f"hybrid_grouped_batched parity failed ({_tag}): cos={_parity_cos:.5f} kl={_parity_kl:.5f} max={_parity_diff:.4f}",
            )
            log(
                f"Parity [{_tag}] PASSED | cos={_parity_cos:.6f} kl={_parity_kl:.6f} "
                f"mean_abs={_parity_mean:.5f} max_abs={_parity_diff:.4f} | "
                f"eager={dt_eg}ms vs hybrid={dt_bm}ms"
            )
            del _eg_logits, _bm_logits, _p_eg, _lp_eg, _lp_bm

        # Verify 2-prompt left-padded batched generation parity against single-prompt generation
        _p0_ids = format_chat_prompt_ids(processor, EVAL_CONCISE_PROMPTS[0]["prompt"], effort="none")
        _p1_ids = format_chat_prompt_ids(processor, EVAL_CONCISE_PROMPTS[1]["prompt"], effort="none")
        _pad_chk = int(processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 199999)
        _max_l = max(int(_p0_ids.shape[1]), int(_p1_ids.shape[1]))
        _b_chk = torch.full((2, _max_l), _pad_chk, dtype=torch.long, device=device)
        _m_chk = torch.zeros((2, _max_l), dtype=torch.long, device=device)
        for _bi, _x in enumerate((_p0_ids[0], _p1_ids[0])):
            _ln = int(_x.shape[0])
            _b_chk[_bi, _max_l - _ln :] = _x.to(device)
            _m_chk[_bi, _max_l - _ln :] = 1
        _s0_out = model.generate(
            input_ids=_p0_ids.to(device), do_sample=False, temperature=None, top_p=None, max_new_tokens=6, pad_token_id=_pad_chk
        )[0, _p0_ids.shape[1] :].tolist()
        _s1_out = model.generate(
            input_ids=_p1_ids.to(device), do_sample=False, temperature=None, top_p=None, max_new_tokens=6, pad_token_id=_pad_chk
        )[0, _p1_ids.shape[1] :].tolist()
        _b_out = model.generate(
            input_ids=_b_chk, attention_mask=_m_chk, do_sample=False, temperature=None, top_p=None, max_new_tokens=6, pad_token_id=_pad_chk
        )
        _b0_out = _b_out[0, _max_l:].tolist()
        _b1_out = _b_out[1, _max_l:].tolist()
        _lp_s0 = torch.log_softmax(model(input_ids=_p0_ids.to(device), use_cache=False, logits_to_keep=1).logits[0, -1].float(), dim=-1)
        _lp_b_all = torch.log_softmax(model(input_ids=_b_chk, attention_mask=_m_chk, use_cache=False, logits_to_keep=1).logits[:, -1].float(), dim=-1)
        _lp_s1 = torch.log_softmax(model(input_ids=_p1_ids.to(device), use_cache=False, logits_to_keep=1).logits[0, -1].float(), dim=-1)
        _kl_b0 = float(torch.sum(torch.exp(_lp_s0) * (_lp_s0 - _lp_b_all[0])).clamp_min(0.0).item())
        _kl_b1 = float(torch.sum(torch.exp(_lp_s1) * (_lp_s1 - _lp_b_all[1])).clamp_min(0.0).item())
        use_batched_gen = (_kl_b0 < 0.05) and (_kl_b1 < 0.05) and (_s0_out[:4] == _b0_out[:4] or _kl_b0 < 0.01) and (_s1_out[:4] == _b1_out[:4] or _kl_b1 < 0.01)
        log(
            f"Left-padded batched generate check: use_batched_gen={use_batched_gen} | "
            f"kl_p0={_kl_b0:.6f} kl_p1={_kl_b1:.6f} | match0={_s0_out == _b0_out} match1={_s1_out == _b1_out}"
        )
        del _b_chk, _m_chk, _b_out, _lp_s0, _lp_s1, _lp_b_all

    targets = get_control_plane_targets(model)
    require(len(targets) == 192, f"Expected 192 control-plane targets, found {len(targets)}")
    ctrl_sha_before = sha256_control_plane(targets)
    experts_sha_before = sha256_all_experts_chunked(model)
    log(f"Control-plane SHA before={ctrl_sha_before[:16]} | Experts SHA before={experts_sha_before[:16]}")

    # Snapshot all 192 original control-plane weights on CPU RAM (~1.22 GiB)
    orig_weights_cpu = {t["name"]: t["weight"].detach().cpu().clone() for t in targets}

    # Build deterministic datasets
    wt2_cal_chunks, wt2_train_sha, wt2_cal_tok_sha = load_wt2_chunks(
        processor.tokenizer, WT2_TRAIN_FILE, WT2_TRAIN_SHA256, n_chunks=16, seq_len=256
    )
    wt2_eval_chunks, wt2_val_sha, wt2_eval_tok_sha = load_wt2_chunks(
        processor.tokenizer, WT2_VAL_FILE, WT2_VAL_SHA256, n_chunks=16, seq_len=256
    )
    concise_cal_chunks = [format_chat_qa_ids(processor, u, a, effort="none") for u, a in CAL_CONCISE_TRACES]
    loop_trap_cal_chunks = [
        format_chat_qa_ids(processor, u, a, effort="high", as_thinking=True) for u, a in CAL_LOOP_TRAP_TRACES
    ]
    concise_eval_qa_chunks = [
        format_chat_qa_ids(processor, p["prompt"], p["expected"], effort="none") for p in EVAL_CONCISE_PROMPTS
    ]
    dream_bundle = build_dream_and_adv_bundle(
        model, wt2_cal_chunks, wt2_eval_chunks, device=device, seed=args.seed
    )

    # ------------------------------------------------------------------
    # STAGE B1-0: Baseline Evaluation + 1-Pass Hessians & V_REM
    # ------------------------------------------------------------------
    log("=== STAGE B1-0: Baseline Eval + 1-Pass Hessians & V_REM ===")
    base_kld = eval_wt2_and_concise_kld(
        model, wt2_eval_chunks, concise_eval_qa_chunks, nvml, device
    )
    ref_wt2_logp = base_kld.pop("ref_wt2_logp")
    ref_concise_logp = base_kld.pop("ref_concise_logp")
    log(f"Baseline WT2 PPL={base_kld['wt2_ppl']} | Concise PPL={base_kld['concise_ppl']}")

    base_loop = eval_3pass_loop_telemetry(model, wt2_eval_chunks[:8], nvml, device)
    base_dream = eval_dream_and_adv_sensitivity(model, dream_bundle, nvml, device)
    log(
        f"Baseline DreamAmp={base_dream['dream_amp_l23_over_l0']} | "
        f"AdvAmp={base_dream['adv_amp_l23_over_l0']} | "
        f"3-pass drift 1->2={base_loop['mean_rel_drift_p1_p2']} 2->3={base_loop['mean_rel_drift_p2_p3']}"
    )

    base_concise_gen = eval_generation_suite(
        model, processor, EVAL_CONCISE_PROMPTS, nvml, device, effort="none", max_new_tokens=64, use_batched=use_batched_gen
    )
    log(
        f"Baseline concise gen: acc={base_concise_gen['n_correct']}/{base_concise_gen['n_prompts']} | "
        f"mean_tok={base_concise_gen['mean_gen_tokens']} | wall={elapsed_secs()}s"
    )
    base_trap_gen = eval_generation_suite(
        model, processor, EVAL_LOOP_TRAP_PROMPTS, nvml, device, effort="high", max_new_tokens=256, use_batched=use_batched_gen
    )
    log(
        f"Baseline loop-trap gen: acc={base_trap_gen['n_correct']}/{base_trap_gen['n_prompts']} | "
        f"stalls={base_trap_gen['n_stalled']}/{base_trap_gen['n_prompts']} | "
        f"mean_tok={base_trap_gen['mean_gen_tokens']} | rep4={base_trap_gen['mean_rep4_rate']}"
    )

    prep = collect_hessians_routers_and_rem(
        model=model,
        targets=targets,
        wt2_cal_chunks=wt2_cal_chunks,
        concise_cal_chunks=concise_cal_chunks,
        wt2_eval_chunks=wt2_eval_chunks,
        dream_cal_items=dream_bundle["dream_cal"],
        loop_trap_cal_chunks=loop_trap_cal_chunks,
        nvml_mon=nvml,
        device=device,
        seed=args.seed,
        rem_k=64,
    )

    stage_b1_0 = {
        "stage": "B1-0_baseline_and_calibration",
        "timestamp_utc": utc_now_iso(),
        "elapsed_secs": elapsed_secs(),
        "preregistration_sha256": args.prereg_sha256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "load_secs": load_secs,
        "vram_post_load_gib": vram_post_load,
        "weights_sha256_control_plane_before": ctrl_sha_before,
        "weights_sha256_experts_before": experts_sha_before,
        "datasets": {
            "wt2_train_parquet_sha256": wt2_train_sha,
            "wt2_cal_tokens_sha256": wt2_cal_tok_sha,
            "wt2_val_parquet_sha256": wt2_val_sha,
            "wt2_eval_tokens_sha256": wt2_eval_tok_sha,
            "emb_rms": dream_bundle["emb_rms"],
        },
        "control_plane_breakdown": {
            "total_targets": len(targets),
            "total_params": int(sum(t["weight"].numel() for t in targets)),
            "attn_params": int(sum(t["weight"].numel() for t in targets if t["group"] == "attn")),
            "loop_controller_params": int(sum(t["weight"].numel() for t in targets if t["group"] == "loop_controller")),
            "router_params": int(sum(t["weight"].numel() for t in targets if t["group"] == "router")),
        },
        "baseline_kld_ppl": base_kld,
        "baseline_3pass_loop": base_loop,
        "baseline_dream_adv": base_dream,
        "baseline_concise_gen": base_concise_gen,
        "baseline_loop_trap_gen": base_trap_gen,
        "rem_extraction": prep["rem_extract_summary"],
        "nvml_snapshot": nvml.snapshot(),
    }
    sha_b1_0 = write_sealed_json(out_dir / "stage_b1_0_baseline.json", stage_b1_0)
    log(f"Flushed stage_b1_0_baseline.json sha256={sha_b1_0[:16]}")

    # ------------------------------------------------------------------
    # STAGE B1-1: 48-Step Looped-MoE USWS Co-Activation & Schur Coupling
    # ------------------------------------------------------------------
    log("=== STAGE B1-1: 48-Step Looped-MoE USWS 7/2032 Audit ===")
    t_usws = time.monotonic()
    usws_steps: dict[str, Any] = {}
    max_pair_err = 0.0
    n_fiedler_beats_rand = 0
    n_fiedler_beats_null = 0
    n_total_steps = 0
    by_pass: dict[str, list[dict[str, Any]]] = {"pre_loop": [], "core_p1": [], "core_p2": [], "core_p3": [], "post_loop": []}

    lm_cfg = model.model.language_model.config
    loop_start, loop_end, _num_passes_u = get_loop_bounds(lm_cfg)

    for (li, p_idx) in sorted(prep["ev_r_idx"].keys()):
        st = analyze_usws_moe_step(
            prep["cal_r_idx"][(li, p_idx)],
            prep["cal_r_wgt"][(li, p_idx)],
            prep["ev_r_idx"][(li, p_idx)],
            prep["ev_r_wgt"][(li, p_idx)],
            num_experts=128,
            top_k=8,
            seed=args.seed + li * 10 + p_idx,
        )
        key = f"L{li:02d}_P{p_idx + 1}"
        usws_steps[key] = st
        n_total_steps += 1
        max_pair_err = max(max_pair_err, float(st["eval_mean_pair_abs_err"]))
        if st["rho_usws_bin_fiedler_oos"] < st["rho_usws_bin_random_mean"]:
            n_fiedler_beats_rand += 1
        if st["rho_usws_bin_fiedler_oos"] < st["null_rho_usws_bin_fiedler_oos"]:
            n_fiedler_beats_null += 1
        if li < loop_start:
            by_pass["pre_loop"].append(st)
        elif li >= loop_end:
            by_pass["post_loop"].append(st)
        else:
            by_pass[f"core_p{p_idx + 1}"].append(st)

    # Also evaluate physical-layer level (24 physical layers: layer passes if >=1 pass beats random, or mean across passes)
    n_phys_beats_rand = 0
    for li in range(int(lm_cfg.num_hidden_layers)):
        p_keys = [k for k in usws_steps if k.startswith(f"L{li:02d}_")]
        mean_f = float(np.mean([usws_steps[k]["rho_usws_bin_fiedler_oos"] for k in p_keys]))
        mean_r = float(np.mean([usws_steps[k]["rho_usws_bin_random_mean"] for k in p_keys]))
        if mean_f < mean_r:
            n_phys_beats_rand += 1

    pass_agg = {}
    for bucket, rows in by_pass.items():
        pass_agg[bucket] = {
            "n_steps": len(rows),
            "mean_pair_gini": round(float(np.mean([r["eval_pair_gini"] for r in rows])), 5),
            "null_pair_gini": round(float(np.mean([r["null_pair_gini"] for r in rows])), 5),
            "mean_macro_half_fiedler_oos": round(float(np.mean([r["macro_half_fiedler_oos"] for r in rows])), 5),
            "mean_rho_usws_bin_fiedler_oos": round(float(np.mean([r["rho_usws_bin_fiedler_oos"] for r in rows])), 6),
            "mean_rho_usws_bin_random": round(float(np.mean([r["rho_usws_bin_random_mean"] for r in rows])), 6),
            "mean_null_rho_usws_bin_fiedler": round(float(np.mean([r["null_rho_usws_bin_fiedler_oos"] for r in rows])), 6),
            "mean_rho_usws_wgt_fiedler_oos": round(float(np.mean([r["rho_usws_wgt_fiedler_oos"] for r in rows])), 6),
        }

    stage_b1_1 = {
        "stage": "B1-1_usws_48step_looped_moe",
        "timestamp_utc": utc_now_iso(),
        "elapsed_secs": elapsed_secs(),
        "usws_wall_secs": round(time.monotonic() - t_usws, 2),
        "n_logical_steps": n_total_steps,
        "uniform_pair_exact_7_2032": round(7.0 / 2032.0, 10),
        "uniform_macro_half_exact": round(1.0 - 2.0 * (math.comb(64, 8) / math.comb(128, 8)), 6),
        "max_mean_pair_abs_err": float(max_pair_err),
        "n_steps_fiedler_beats_random": n_fiedler_beats_rand,
        "n_steps_fiedler_beats_null": n_fiedler_beats_null,
        "n_physical_layers_fiedler_beats_random": n_phys_beats_rand,
        "by_pass_summary": pass_agg,
        "cross_pass_hessian_shift": prep["cross_pass_hessian_summary"],
        "per_step": usws_steps,
        "nvml_snapshot": nvml.snapshot(),
    }
    sha_b1_1 = write_sealed_json(out_dir / "stage_b1_1_usws.json", stage_b1_1)
    log(
        f"Flushed stage_b1_1_usws.json sha256={sha_b1_1[:16]} | "
        f"max_7_2032_err={max_pair_err:.2e} | Fiedler<rand: {n_fiedler_beats_rand}/{n_total_steps} steps "
        f"({n_phys_beats_rand}/24 phys layers)"
    )

    # Free router buffers before Stage B1-2
    prep["cal_r_idx"].clear()
    prep["cal_r_wgt"].clear()
    prep["ev_r_idx"].clear()
    prep["ev_r_wgt"].clear()
    gc.collect()

    # ------------------------------------------------------------------
    # STAGE B1-2: BF16 Control-Plane REM Sweep + Nulls + Component Ablations
    # ------------------------------------------------------------------
    log("=== STAGE B1-2: BF16 Control-Plane REM Ladder + Nulls + Ablations ===")
    all_groups = {"attn", "loop_controller", "router"}
    eps_ladder = [0.10, 0.20, 0.30, 0.50, 1.50, 2.00]
    base_dream_val = float(base_dream["dream_amp_l23_over_l0"])
    base_adv_val = float(base_dream["adv_amp_l23_over_l0"])

    def _eval_arm(
        arm_name: str,
        v_map: dict[str, Any],
        eps: float,
        groups: set[str],
        run_concise_gen: bool = True,
        run_trap_gen: bool = False,
    ) -> dict[str, Any]:
        mod_stats = apply_control_plane_arm(targets, orig_weights_cpu, v_map, eps=eps, allowed_groups=groups, k=64)
        kld = eval_wt2_and_concise_kld(
            model, wt2_eval_chunks, concise_eval_qa_chunks, nvml, device, ref_wt2_logp, ref_concise_logp
        )
        kld.pop("ref_wt2_logp", None)
        kld.pop("ref_concise_logp", None)
        loop_t = eval_3pass_loop_telemetry(model, wt2_eval_chunks[:8], nvml, device)
        dr = eval_dream_and_adv_sensitivity(model, dream_bundle, nvml, device)
        dream_rel_red = (base_dream_val - float(dr["dream_amp_l23_over_l0"])) / max(base_dream_val, 1e-12)
        adv_rel_red = (base_adv_val - float(dr["adv_amp_l23_over_l0"])) / max(base_adv_val, 1e-12)
        mean_supp = 0.5 * (dream_rel_red + adv_rel_red)
        rec: dict[str, Any] = {
            "arm": arm_name,
            "eps": eps,
            "groups": sorted(groups),
            "n_modified": mod_stats["n_modified"],
            "rel_frob_delta": mod_stats["rel_frob_delta"],
            "kld_ppl": kld,
            "loop_3pass": loop_t,
            "dream_adv": dr,
            "dream_rel_reduction": round(dream_rel_red, 6),
            "adv_rel_reduction": round(adv_rel_red, 6),
            "mean_suppression": round(mean_supp, 6),
            "concise_gen": None,
            "loop_trap_gen": None,
        }
        if run_concise_gen and (elapsed_secs() / 60.0) < (args.max_wall_mins - 2.0):
            rec["concise_gen"] = eval_generation_suite(
                model, processor, EVAL_CONCISE_PROMPTS, nvml, device, effort="none", max_new_tokens=64, use_batched=use_batched_gen
            )
        if run_trap_gen and (elapsed_secs() / 60.0) < (args.max_wall_mins - 2.0):
            rec["loop_trap_gen"] = eval_generation_suite(
                model, processor, EVAL_LOOP_TRAP_PROMPTS, nvml, device, effort="high", max_new_tokens=256, use_batched=use_batched_gen
            )
        log(
            f"[{arm_name}] WT2_KLD={kld['wt2_kld']:.5f} Concise_KLD={kld['concise_kld']:.5f} "
            f"DreamRed={dream_rel_red:+.4f} AdvRed={adv_rel_red:+.4f} "
            f"p23_drift={loop_t['mean_rel_drift_p2_p3']:.4f}"
        )
        return rec

    rem_arms: dict[str, Any] = {}
    for eps in eps_ladder:
        tag = f"rem_full_eps_{str(eps).replace('.', 'p')}"
        rem_arms[tag] = _eval_arm(tag, prep["v_rem"], eps, all_groups, run_concise_gen=True, run_trap_gen=False)

    # Progressive flush after core eps ladder so results are safe on disk immediately
    write_sealed_json(
        out_dir / "stage_b1_2_rem_ladder_partial.json",
        {
            "stage": "B1-2_partial_eps_ladder",
            "timestamp_utc": utc_now_iso(),
            "elapsed_secs": elapsed_secs(),
            "rem_arms": rem_arms,
        },
    )

    # Preregistered eps* selection among eps in {0.10, 0.20, 0.30, 0.50}
    candidates = []
    for eps in (0.10, 0.20, 0.30, 0.50):
        tag = f"rem_full_eps_{str(eps).replace('.', 'p')}"
        r = rem_arms[tag]
        if r["kld_ppl"]["wt2_kld"] <= 0.05 and r["kld_ppl"]["concise_kld"] <= 0.05:
            candidates.append((r["mean_suppression"], -r["kld_ppl"]["wt2_kld"], eps, tag))
    if candidates:
        candidates.sort(reverse=True)
        eps_star = candidates[0][2]
        eps_star_tag = candidates[0][3]
    else:
        eps_star = 0.30
        eps_star_tag = "rem_full_eps_0p3"
    log(f"Selected eps*={eps_star} ({eps_star_tag})")

    # Run full high-effort loop-trap generation on eps*, overdose eps=1.50, matched rank-64 nulls, and component ablations
    if (elapsed_secs() / 60.0) < (args.max_wall_mins - 5.0):
        log(f"Running high-effort loop-trap gen on {eps_star_tag}...")
        apply_control_plane_arm(targets, orig_weights_cpu, prep["v_rem"], eps=eps_star, allowed_groups=all_groups, k=64)
        rem_arms[eps_star_tag]["loop_trap_gen"] = eval_generation_suite(
            model, processor, EVAL_LOOP_TRAP_PROMPTS, nvml, device, effort="high", max_new_tokens=256, use_batched=use_batched_gen
        )

    if (elapsed_secs() / 60.0) < (args.max_wall_mins - 4.0):
        log("Running high-effort loop-trap gen on overdose rem_full_eps_1p5...")
        apply_control_plane_arm(targets, orig_weights_cpu, prep["v_rem"], eps=1.50, allowed_groups=all_groups, k=64)
        rem_arms["rem_full_eps_1p5"]["loop_trap_gen"] = eval_generation_suite(
            model, processor, EVAL_LOOP_TRAP_PROMPTS, nvml, device, effort="high", max_new_tokens=256, use_batched=use_batched_gen
        )

    null_arms: dict[str, Any] = {}
    null_arms["null_rand_rem_orth_eps_star"] = _eval_arm(
        "null_rand_rem_orth_eps_star",
        prep["v_rand_rem"],
        eps_star,
        all_groups,
        run_concise_gen=True,
        run_trap_gen=(elapsed_secs() / 60.0) < (args.max_wall_mins - 3.5),
    )
    null_arms["null_rand_raw_eps_star"] = _eval_arm(
        "null_rand_raw_eps_star",
        prep["v_rand_raw"],
        eps_star,
        all_groups,
        run_concise_gen=True,
        run_trap_gen=(elapsed_secs() / 60.0) < (args.max_wall_mins - 3.0),
    )
    # Also evaluate matched nulls at eps=0.30 if eps* != 0.30 and at overdose eps=1.50
    if abs(eps_star - 0.30) > 1e-6:
        null_arms["null_rand_rem_orth_0p3"] = _eval_arm(
            "null_rand_rem_orth_0p3", prep["v_rand_rem"], 0.30, all_groups, run_concise_gen=False, run_trap_gen=False
        )
        null_arms["null_rand_raw_0p3"] = _eval_arm(
            "null_rand_raw_0p3", prep["v_rand_raw"], 0.30, all_groups, run_concise_gen=False, run_trap_gen=False
        )
    null_arms["null_rand_raw_1p5"] = _eval_arm(
        "null_rand_raw_1p5", prep["v_rand_raw"], 1.50, all_groups, run_concise_gen=False, run_trap_gen=False
    )

    ablation_arms: dict[str, Any] = {}
    ablation_arms["rem_loop_controllers_only_eps_star"] = _eval_arm(
        "rem_loop_controllers_only_eps_star",
        prep["v_rem"],
        eps_star,
        {"loop_controller"},
        run_concise_gen=True,
        run_trap_gen=(elapsed_secs() / 60.0) < (args.max_wall_mins - 2.5),
    )
    ablation_arms["rem_attn_plus_controllers_no_router_eps_star"] = _eval_arm(
        "rem_attn_plus_controllers_no_router_eps_star",
        prep["v_rem"],
        eps_star,
        {"attn", "loop_controller"},
        run_concise_gen=True,
        run_trap_gen=(elapsed_secs() / 60.0) < (args.max_wall_mins - 2.0),
    )

    # Check overdose cliff metrics
    kld_0p3 = float(rem_arms["rem_full_eps_0p3"]["kld_ppl"]["wt2_kld"])
    kld_1p5 = float(rem_arms["rem_full_eps_1p5"]["kld_ppl"]["wt2_kld"])
    kld_2p0 = float(rem_arms["rem_full_eps_2p0"]["kld_ppl"]["wt2_kld"])
    overdose_ratio_1p5_vs_0p3 = kld_1p5 / max(kld_0p3, 1e-9)
    overdose_ratio_2p0_vs_0p3 = kld_2p0 / max(kld_0p3, 1e-9)

    stage_b1_2 = {
        "stage": "B1-2_control_plane_rem_and_nulls",
        "timestamp_utc": utc_now_iso(),
        "elapsed_secs": elapsed_secs(),
        "eps_star": eps_star,
        "eps_star_tag": eps_star_tag,
        "rem_arms": rem_arms,
        "null_arms": null_arms,
        "ablation_arms": ablation_arms,
        "overdose_cliff_summary": {
            "wt2_kld_eps_0p3": kld_0p3,
            "wt2_kld_eps_1p5": kld_1p5,
            "wt2_kld_eps_2p0": kld_2p0,
            "ratio_1p5_over_0p3": round(overdose_ratio_1p5_vs_0p3, 4),
            "ratio_2p0_over_0p3": round(overdose_ratio_2p0_vs_0p3, 4),
            "concise_acc_eps_0p3": (rem_arms["rem_full_eps_0p3"]["concise_gen"] or {}).get("accuracy"),
            "concise_acc_eps_1p5": (rem_arms["rem_full_eps_1p5"]["concise_gen"] or {}).get("accuracy"),
            "concise_acc_eps_2p0": (rem_arms["rem_full_eps_2p0"]["concise_gen"] or {}).get("accuracy"),
        },
        "nvml_snapshot": nvml.snapshot(),
    }
    sha_b1_2 = write_sealed_json(out_dir / "stage_b1_2_rem_ladder.json", stage_b1_2)
    log(f"Flushed stage_b1_2_rem_ladder.json sha256={sha_b1_2[:16]}")

    # ------------------------------------------------------------------
    # STAGE B1-3: Bit-Exact Zero-Drift Restore + NVML Finalize + SHA256SUMS
    # ------------------------------------------------------------------
    log("=== STAGE B1-3: Zero-Drift Restore Check + NVML Telemetry ===")
    apply_control_plane_arm(targets, orig_weights_cpu, v_map=None, eps=0.0)
    ctrl_sha_after = sha256_control_plane(targets)
    experts_sha_after = sha256_all_experts_chunked(model)
    ctrl_zero_drift = ctrl_sha_after == ctrl_sha_before
    experts_zero_drift = experts_sha_after == experts_sha_before
    require(ctrl_zero_drift, f"Control-plane SHA drift: {ctrl_sha_after} != {ctrl_sha_before}")
    require(experts_zero_drift, f"Expert SHA drift: {experts_sha_after} != {experts_sha_before}")

    nvml_final = nvml.stop()
    stage_b1_3 = {
        "stage": "B1-3_zero_drift_and_telemetry",
        "timestamp_utc": utc_now_iso(),
        "elapsed_secs": elapsed_secs(),
        "weights_sha256_control_plane_before": ctrl_sha_before,
        "weights_sha256_control_plane_after": ctrl_sha_after,
        "control_plane_zero_drift": ctrl_zero_drift,
        "weights_sha256_experts_before": experts_sha_before,
        "weights_sha256_experts_after": experts_sha_after,
        "experts_zero_drift": experts_zero_drift,
        "stage_receipt_sha256": {
            "stage_b1_0_baseline.json": sha_b1_0,
            "stage_b1_1_usws.json": sha_b1_1,
            "stage_b1_2_rem_ladder.json": sha_b1_2,
        },
        "nvml_final": nvml_final,
    }
    sha_b1_3 = write_sealed_json(out_dir / "stage_b1_3_zero_drift.json", stage_b1_3)

    # Write SHA256SUMS for all stage JSONs
    sums_lines = [
        f"{sha_b1_0}  stage_b1_0_baseline.json",
        f"{sha_b1_1}  stage_b1_1_usws.json",
        f"{sha_b1_2}  stage_b1_2_rem_ladder.json",
        f"{sha_b1_3}  stage_b1_3_zero_drift.json",
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    log(
        f"COMPLETE in {elapsed_secs()}s | zero_drift=({ctrl_zero_drift},{experts_zero_drift}) | "
        f"NVML avg={nvml_final.get('nvml_avg_power_w')}W energy={nvml_final.get('energy_wh_run')}Wh"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
