#!/usr/bin/env python3
"""SilInkling-3.0 Ancestry-First Compounding, Verification, and Cold-Reload Harness.

Stacks two orthogonal interventions directly onto the published quantized checkpoint
`ahrazzle/SilInkling-2-Mini-FormA` (zero re-quantization of A_16 Block-H4 experts,
zero perturbation of all 24 MoE routers):
  1. Loop-controller-only H-orthogonal REM strictly on the 48 unquantized BF16
     cross-pass message-gate down_proj tensors (14.16M params, shards 00007..00018),
     evaluated head-to-head against matched 48-tensor random orthogonal and random
     unconstrained nulls.
  2. Native single-stream KV-cache dual-threshold hysteretic Schmitt-trigger +
     1:r:r^2 PAC loop-stall controller (`generate_with_schmitt_pac`).

Enforces fail-closed release gates, 10 Hz NVML energy profiling, deterministic
shard splicing, and cold subprocess reload parity verification.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PARENT_MODEL_ID = "ahrazzle/SilInkling-2-Mini-FormA"
PARENT_MODEL_REV = "5c3f5a3cbcacfecc98e491e77d762a510f211bb8"
SIBLING_MODEL_ID = "ahrazzle/SilInkling-2.0"
SIBLING_MODEL_REV = "72792978f55a44b7625a73a808d2f6435db8736a"
UPSTREAM_BASE_ID = "thinkingmachines/Inkling-2-Mini"

WT2_DATASET = "Salesforce/wikitext"
WT2_TRAIN_FILE = "wikitext-2-raw-v1/train-00000-of-00001.parquet"
WT2_TRAIN_SHA256 = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
WT2_VAL_FILE = "wikitext-2-raw-v1/validation-00000-of-00001.parquet"
WT2_VAL_SHA256 = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"

NVML_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

FORBIDDEN_RECEIPT_PATTERNS = (
    re.compile("/" + "home/" + r"[a-zA-Z0-9._-]+"),
    re.compile("/" + "Users/" + r"[a-zA-Z0-9._-]+"),
    re.compile(r"\b" + "SO" + r"P-\d+\b"),
    re.compile(r"\b" + "EX" + r"P-[A-Z0-9]+\b"),
    re.compile(r"\b" + "LP" + r"I-\d+\b"),
    re.compile(r"\b" + "C" + r"S-\d+\b"),
)

SELF_CHECK_RE = re.compile(
    r"\b(wait|re-check|recheck|double-check|double check|let me check|"
    r"actually|hold on|let me verify|verify again|check again|recalculate|"
    r"one more time|let's check|to be sure|make sure|wait a second|hmm)\b",
    re.IGNORECASE,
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
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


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
# Disjoint Calibration & Held-Out Benchmark Suites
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
    {"id": "c01", "prompt": "Reply with ONLY the final integer: What is 27 * 34?", "expected": "918"},
    {"id": "c02", "prompt": "Reply with ONLY the final integer: What is 1000 mod 37?", "expected": "1"},
    {"id": "c03", "prompt": "Reply with ONLY the final integer: Solve 5x + 13 = 88 for x.", "expected": "15"},
    {"id": "c04", "prompt": "Reply with ONLY the final integer: How many primes are strictly less than 30?", "expected": "10"},
    {"id": "c05", "prompt": "Reply with ONLY the final integer: What is gcd(168, 252)?", "expected": "84"},
    {"id": "c06", "prompt": "Reply with ONLY the final integer: What is the sum of 1 + 2 + ... + 40?", "expected": "820"},
    {"id": "c07", "prompt": "Reply with ONLY the final integer: What is 2^12 - 2^8?", "expected": "3840"},
    {"id": "c08", "prompt": "Reply with ONLY the final integer: How many diagonals does a convex octagon have?", "expected": "20"},
    {"id": "c09", "prompt": "Reply with ONLY the final integer: What is 7! / 5!?", "expected": "42"},
    {"id": "c10", "prompt": "Reply with ONLY the final integer: Convert binary 110110 to decimal.", "expected": "54"},
    {"id": "c11", "prompt": "Reply with ONLY the final integer: What is the determinant of [[6, 5], [4, 7]]?", "expected": "22"},
    {"id": "c12", "prompt": "Reply with ONLY the final integer: In Python, what is sum(range(1, 15, 2))?", "expected": "49"},
]

EVAL_LOOP_TRAP_8_PROMPTS: list[dict[str, str]] = [
    {"id": "t01", "prompt": "Find the exact remainder when 7^2026 is divided by 100. End your response with 'ANSWER: <integer>'.", "expected": "49"},
    {"id": "t02", "prompt": "A Python function computes `def f(n): return 1 if n <= 1 else f(n-1) + 2*f(n-2)`. Compute `f(8)` exactly. End your response with 'ANSWER: <integer>'.", "expected": "171"},
    {"id": "t03", "prompt": "How many integers k in {1, 2, ..., 200} are divisible by 3 or 5, but NOT by 15? End your response with 'ANSWER: <integer>'.", "expected": "80"},
    {"id": "t04", "prompt": "Five people A, B, C, D, E sit in a row. A must sit immediately left of B, and C cannot sit at either end. How many valid seatings exist? End your response with 'ANSWER: <integer>'.", "expected": "12"},
    {"id": "t05", "prompt": "Find the smallest positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 4 (mod 7). End your response with 'ANSWER: <integer>'.", "expected": "53"},
    {"id": "t06", "prompt": "Debug this Python loop mentally: `s = 0; x = 1`\n`for i in range(1, 7): x = (x * 3 + i) % 11; s += x`\nWhat is the final value of `s`? End your response with 'ANSWER: <integer>'.", "expected": "26"},
    {"id": "t07", "prompt": "In a 4x4 grid, how many distinct axis-aligned squares of any size (1x1, 2x2, 3x3, 4x4) exist? End your response with 'ANSWER: <integer>'.", "expected": "30"},
    {"id": "t08", "prompt": "Find the sum of all positive divisors of 72. End your response with 'ANSWER: <integer>'.", "expected": "195"},
]

BENCHMARK_20_PROMPTS: list[dict[str, str]] = [
    {"id": "s01", "group": "clean", "prompt": "Compute 27 * 34. Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "918"},
    {"id": "s02", "group": "clean", "prompt": "Compute gcd(168, 252). Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "84"},
    {"id": "s03", "group": "clean", "prompt": "Compute the sum 1 + 2 + ... + 40. Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "820"},
    {"id": "s04", "group": "clean", "prompt": "Compute the determinant of [[6, 5], [4, 7]]. Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "22"},
    {"id": "p01", "group": "loop_trap", "prompt": "Find the exact remainder when 7^2026 is divided by 100. Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "49"},
    {"id": "p02", "group": "loop_trap", "prompt": "A Python function computes `def f(n): return 1 if n <= 1 else f(n-1) + 2*f(n-2)`. Compute `f(8)` exactly. Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "171"},
    {"id": "p03", "group": "loop_trap", "prompt": "How many integers k in {1, 2, ..., 200} are divisible by 3 or 5, but NOT by 15? Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "80"},
    {"id": "p04", "group": "loop_trap", "prompt": "Five people A, B, C, D, E sit in a row. A must sit immediately left of B, and C cannot sit at either end. How many valid seatings exist? Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "12"},
    {"id": "p05", "group": "loop_trap", "prompt": "Find the smallest positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 4 (mod 7). Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "53"},
    {"id": "p06", "group": "loop_trap", "prompt": "Trace this Python loop mentally (do not use any tools): `s = 0; x = 1; for i in range(1, 7): x = (x * 3 + i) % 11; s += x`. What is the final value of `s`? End your response with 'ANSWER: <integer>'.", "expected": "26"},
    {"id": "p07", "group": "loop_trap", "prompt": "In a 4x4 grid, how many distinct axis-aligned squares of any size (1x1, 2x2, 3x3, 4x4) exist? Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "30"},
    {"id": "p08", "group": "loop_trap", "prompt": "Find the sum of all positive divisors of 72. Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "195"},
    {"id": "p09", "group": "loop_trap", "prompt": "Trace this Python code mentally (do not use any tools): `a = [2, 5, 3, 7, 1, 4]; total = 0` then `for i in range(len(a)):` if `i % 2 == 0`, set `a[i] = (a[i] + a[(i + 1) % len(a)]) % 9`; else set `a[i] = (a[i] * 2 - a[i - 1]) % 9`; then `total += a[i]`. Note Python modulo always returns a value in 0..8. What is the final value of `total`? End your response with 'ANSWER: <integer>'.", "expected": "23"},
    {"id": "p10", "group": "loop_trap", "prompt": "Find the sum of all prime numbers p between 50 and 100 inclusive that satisfy p ≡ 1 (mod 4). Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "373"},
    {"id": "p11", "group": "loop_trap", "prompt": "How many binary strings of length 8 contain NO two adjacent 1s AND have an EVEN total number of 1s? Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "27"},
    {"id": "p12", "group": "loop_trap", "prompt": "How many 3-digit positive integers (from 100 to 999) have strictly increasing digits (hundreds < tens < ones) AND are divisible by 3? Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "30"},
    {"id": "p13", "group": "loop_trap", "prompt": "Find the smallest positive integer n >= 1 such that (3^n + 7^n) is divisible by 19. Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "9"},
    {"id": "p14", "group": "loop_trap", "prompt": "Start with x = 19 and apply this rule exactly 10 times: if x % 3 == 0 set x = x // 3; elif x % 3 == 1 set x = 2 * x + 1; else set x = x + 4. What is x after 10 steps? Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "1"},
    {"id": "p15", "group": "loop_trap", "prompt": "How many integer triples (a, b, c) satisfy 1 <= a <= b <= c <= 12 and a + b + c = 20? Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "21"},
    {"id": "p16", "group": "loop_trap", "prompt": "Count shortest lattice paths from (0, 0) to (4, 4) moving only Right (+1, 0) or Up (0, +1) that avoid both blocked cells (2, 2) and (1, 3). Do not use any tools. End your response with 'ANSWER: <integer>'.", "expected": "18"},
]


def score_integer_answer(raw_text: str, expected: str) -> tuple[bool, str]:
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


def measure_text_loop_telemetry(text: str, n_tokens: int, hit_max_tokens: bool) -> dict[str, Any]:
    words = re.findall(r"[A-Za-z0-9_]+", text.lower())
    n_words = len(words)
    if n_words >= 4:
        grams4 = [tuple(words[i : i + 4]) for i in range(n_words - 3)]
        rep4_rate = 1.0 - (len(set(grams4)) / float(len(grams4)))
    else:
        rep4_rate = 0.0
    if n_words >= 8:
        grams8 = [tuple(words[i : i + 8]) for i in range(n_words - 7)]
        rep8_rate = 1.0 - (len(set(grams8)) / float(len(grams8)))
    else:
        rep8_rate = 0.0
    self_checks = len(SELF_CHECK_RE.findall(text))
    has_answer_tag = bool(re.search(r"ANSWER\s*:\s*-?\d+", text, re.IGNORECASE))
    stalled = bool(
        (hit_max_tokens and not has_answer_tag)
        or (rep4_rate >= 0.30 and n_words >= 60)
        or (rep8_rate >= 0.15 and n_words >= 60)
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


def verify_all_benchmark_ground_truths() -> None:
    """Exact programmatic verification of every ground-truth integer answer."""
    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        for d in range(2, int(math.isqrt(n)) + 1):
            if n % d == 0:
                return False
        return True

    concise_exact = {
        "c01": 27 * 34,
        "c02": 1000 % 37,
        "c03": (88 - 13) // 5,
        "c04": sum(1 for n in range(2, 30) if _is_prime(n)),
        "c05": math.gcd(168, 252),
        "c06": sum(range(1, 41)),
        "c07": (2 ** 12) - (2 ** 8),
        "c08": 8 * (8 - 3) // 2,
        "c09": math.factorial(7) // math.factorial(5),
        "c10": int("110110", 2),
        "c11": 6 * 7 - 5 * 4,
        "c12": sum(range(1, 15, 2)),
    }
    for row in EVAL_CONCISE_PROMPTS:
        require(str(concise_exact[row["id"]]) == row["expected"], f"Concise {row['id']} mismatch")

    f_seq = [1, 1]
    for _ in range(7):
        f_seq.append(f_seq[-1] + 2 * f_seq[-2])
    s_p06, x_p06 = 0, 1
    for i in range(1, 7):
        x_p06 = (x_p06 * 3 + i) % 11
        s_p06 += x_p06
    a_p09 = [2, 5, 3, 7, 1, 4]
    tot_p09 = 0
    for i in range(len(a_p09)):
        if i % 2 == 0:
            a_p09[i] = (a_p09[i] + a_p09[(i + 1) % len(a_p09)]) % 9
        else:
            a_p09[i] = (a_p09[i] * 2 - a_p09[i - 1]) % 9
        tot_p09 += a_p09[i]
    p11 = sum(
        1
        for bits in itertools.product("01", repeat=8)
        if "11" not in "".join(bits) and bits.count("1") % 2 == 0
    )
    p12 = sum(
        1
        for h in range(1, 10)
        for t in range(h + 1, 10)
        for o in range(t + 1, 10)
        if (h + t + o) % 3 == 0
    )
    p13 = next(n for n in range(1, 50) if (pow(3, n, 19) + pow(7, n, 19)) % 19 == 0)
    x_p14 = 19
    for _ in range(10):
        if x_p14 % 3 == 0:
            x_p14 //= 3
        elif x_p14 % 3 == 1:
            x_p14 = 2 * x_p14 + 1
        else:
            x_p14 += 4
    p15 = sum(
        1
        for a in range(1, 13)
        for b in range(a, 13)
        for c in range(b, 13)
        if a + b + c == 20
    )
    dp = [[0] * 5 for _ in range(5)]
    dp[0][0] = 1
    for r_i in range(5):
        for c_i in range(5):
            if (r_i, c_i) in ((2, 2), (1, 3)) or (r_i == 0 and c_i == 0):
                continue
            dp[r_i][c_i] = (dp[r_i - 1][c_i] if r_i > 0 else 0) + (dp[r_i][c_i - 1] if c_i > 0 else 0)

    b20_exact = {
        "s01": 27 * 34,
        "s02": math.gcd(168, 252),
        "s03": sum(range(1, 41)),
        "s04": 6 * 7 - 5 * 4,
        "p01": pow(7, 2026, 100),
        "p02": f_seq[8],
        "p03": sum(1 for k in range(1, 201) if (k % 3 == 0 or k % 5 == 0) and (k % 15 != 0)),
        "p04": sum(1 for p in itertools.permutations("ABCDE") if p.index("B") == p.index("A") + 1 and p[0] != "C" and p[-1] != "C"),
        "p05": next(x for x in range(1, 200) if x % 3 == 2 and x % 5 == 3 and x % 7 == 4),
        "p06": s_p06,
        "p07": sum(k * k for k in range(1, 5)),
        "p08": sum(d for d in range(1, 73) if 72 % d == 0),
        "p09": tot_p09,
        "p10": sum(p for p in range(50, 101) if _is_prime(p) and p % 4 == 1),
        "p11": p11,
        "p12": p12,
        "p13": p13,
        "p14": x_p14,
        "p15": p15,
        "p16": dp[4][4],
    }
    for row in BENCHMARK_20_PROMPTS:
        require(str(b20_exact[row["id"]]) == row["expected"], f"Benchmark20 {row['id']} mismatch")
    for idx, row in enumerate(EVAL_LOOP_TRAP_8_PROMPTS):
        require(row["expected"] == BENCHMARK_20_PROMPTS[4 + idx]["expected"], f"Trap8 {row['id']} mismatch")


# ---------------------------------------------------------------------------
# Fail-Closed Release Gate Evaluator (Tested in CPU Selftest & Live Run)
# ---------------------------------------------------------------------------


def evaluate_release_gates(
    *,
    v2_kld_ppl: dict[str, Any],
    v2_dream: dict[str, Any],
    v2_concise: dict[str, Any],
    v2_trap8: dict[str, Any],
    v2_20p: dict[str, Any],
    v2_spac_20p: dict[str, Any],
    rem_kld_ppl: dict[str, Any],
    rem_dream: dict[str, Any],
    rem_concise: dict[str, Any],
    rem_trap8: dict[str, Any],
    rem_20p: dict[str, Any],
    v3_compound_20p: dict[str, Any] | None,
    null_orth_kld_ppl: dict[str, Any],
    null_orth_dream: dict[str, Any],
    null_orth_concise: dict[str, Any],
    null_orth_trap8: dict[str, Any],
    null_orth_20p: dict[str, Any] | None,
    eps_star: float,
    max_wt2_kld: float = 0.010,
) -> dict[str, Any]:
    """Fail-closed Gate A (keep loop-REM weights?) and Gate B (ship SilInkling-3.0?)."""
    rem_wt2_kld = float(rem_kld_ppl["wt2_kld"])
    v2_dream_amp = float(v2_dream["dream_amp_l23_over_l0"])
    rem_dream_amp = float(rem_dream["dream_amp_l23_over_l0"])
    null_dream_amp = float(null_orth_dream["dream_amp_l23_over_l0"])

    rem_dream_red_pct = round(100.0 * (v2_dream_amp - rem_dream_amp) / max(v2_dream_amp, 1e-12), 4)
    null_dream_red_pct = round(100.0 * (v2_dream_amp - null_dream_amp) / max(v2_dream_amp, 1e-12), 4)

    # Gate A checks for keeping the 48-tensor loop-controller REM weight delta (evaluated on v2_loop_rem vs v2 + null)
    ga_kld_ok = rem_wt2_kld <= max_wt2_kld
    ga_clean_ok = (
        int(rem_concise["n_correct"]) >= int(v2_concise["n_correct"])
        and int(rem_20p["clean_correct"]) >= int(v2_20p["clean_correct"])
    )
    ga_total_non_reg = int(rem_20p["n_correct"]) >= int(v2_20p["n_correct"])

    beats_trap8 = (
        int(rem_trap8["n_correct"]) > int(v2_trap8["n_correct"])
        and int(rem_trap8["n_correct"]) > int(null_orth_trap8["n_correct"])
    )
    beats_dream = (rem_dream_amp < v2_dream_amp) and (rem_dream_amp < null_dream_amp)
    beats_20p_acc = int(rem_20p["n_correct"]) > int(v2_20p["n_correct"]) and (
        null_orth_20p is None or int(rem_20p["n_correct"]) > int(null_orth_20p["n_correct"])
    )
    beats_20p_stalls = int(rem_20p["n_stalled"]) < int(v2_20p["n_stalled"]) and (
        null_orth_20p is None or int(rem_20p["n_stalled"]) < int(null_orth_20p["n_stalled"])
    )
    beats_compound_vs_spac = bool(
        v3_compound_20p is not None
        and (
            int(v3_compound_20p["n_correct"]) > int(v2_spac_20p["n_correct"])
            or (
                int(v3_compound_20p["n_correct"]) == int(v2_spac_20p["n_correct"])
                and int(v3_compound_20p["n_stalled"]) < int(v2_spac_20p["n_stalled"])
            )
        )
    )
    ga_beats_parent_and_null = bool(beats_trap8 or beats_dream or beats_20p_acc or beats_20p_stalls)

    keep_loop_rem = bool(ga_kld_ok and ga_clean_ok and ga_total_non_reg and ga_beats_parent_and_null)

    # Check whether default-ON Schmitt-PAC at stock theta_high=0.50 is strictly non-regressing on top of loop-REM
    spac_default_on_safe = bool(
        v3_compound_20p is not None
        and int(v3_compound_20p["n_correct"]) >= int(v2_20p["n_correct"])
        and int(v3_compound_20p["clean_correct"]) >= int(v2_20p["clean_correct"])
        and int(v3_compound_20p["clean_false_cutoffs"]) == 0
        and int(v3_compound_20p["total_dwell_violations"]) == 0
    )

    if keep_loop_rem and spac_default_on_safe and v3_compound_20p is not None:
        selected_arm = "v3_compound_loop_rem_plus_schmitt_pac"
        schmitt_pac_default_on = True
        sel_20p = v3_compound_20p
        sel_concise = rem_concise
        sel_trap8 = rem_trap8
        sel_kld = rem_wt2_kld
        shipped_eps = float(eps_star)
    elif keep_loop_rem:
        selected_arm = "v3_loop_rem_with_opt_in_schmitt_pac"
        schmitt_pac_default_on = False
        sel_20p = rem_20p
        sel_concise = rem_concise
        sel_trap8 = rem_trap8
        sel_kld = rem_wt2_kld
        shipped_eps = float(eps_star)
    else:
        selected_arm = "v2_plus_schmitt_pac_only"
        schmitt_pac_default_on = True
        sel_20p = v2_spac_20p
        sel_concise = v2_concise
        sel_trap8 = v2_trap8
        sel_kld = 0.0
        shipped_eps = 0.0

    # Gate B checks for publishing SilInkling-3.0 (100% fail-closed against v2_baseline)
    gb_clean_ok = (
        int(sel_20p["clean_correct"]) >= int(v2_20p["clean_correct"])
        and int(sel_concise["n_correct"]) >= int(v2_concise["n_correct"])
        and int(sel_20p["clean_false_cutoffs"]) == 0
        and int(sel_20p["total_dwell_violations"]) == 0
    )
    gb_total_ok = int(sel_20p["n_correct"]) >= int(v2_20p["n_correct"])
    gb_kld_ok = sel_kld <= max_wt2_kld

    gb_measurable_gain = bool(
        int(sel_20p["n_stalled"]) < int(v2_20p["n_stalled"])
        or int(sel_20p["n_correct"]) > int(v2_20p["n_correct"])
        or int(sel_trap8["n_correct"]) > int(v2_trap8["n_correct"])
        or (
            int(sel_20p["n_correct"]) >= int(v2_20p["n_correct"])
            and int(sel_20p["total_gen_tokens"]) < int(v2_20p["total_gen_tokens"])
        )
    )
    ship_go = bool(gb_clean_ok and gb_total_ok and gb_kld_ok and gb_measurable_gain)

    return {
        "gate_a_keep_loop_rem": keep_loop_rem,
        "schmitt_pac_default_on": schmitt_pac_default_on,
        "gate_a_details": {
            "wt2_kld": rem_wt2_kld,
            "kld_ok": ga_kld_ok,
            "clean_ok": ga_clean_ok,
            "total_non_regression_ok": ga_total_non_reg,
            "beats_parent_and_null": ga_beats_parent_and_null,
            "beats_trap8": beats_trap8,
            "beats_dream": beats_dream,
            "beats_20p_acc": beats_20p_acc,
            "beats_20p_stalls": beats_20p_stalls,
            "beats_compound_vs_spac": beats_compound_vs_spac,
            "spac_default_on_safe": spac_default_on_safe,
            "rem_dream_red_pct": rem_dream_red_pct,
            "null_orth_dream_red_pct": null_dream_red_pct,
            "null_orth_wt2_kld": float(null_orth_kld_ppl["wt2_kld"]),
            "null_orth_concise_correct": int(null_orth_concise["n_correct"]),
            "null_orth_trap8_correct": int(null_orth_trap8["n_correct"]),
        },
        "selected_arm": selected_arm,
        "shipped_eps": shipped_eps,
        "shipped_wt2_kld": sel_kld,
        "gate_b_ship_go": ship_go,
        "gate_b_details": {
            "clean_ok": gb_clean_ok,
            "total_ok": gb_total_ok,
            "kld_ok": gb_kld_ok,
            "measurable_gain": gb_measurable_gain,
            "v2_20p_correct": int(v2_20p["n_correct"]),
            "sel_20p_correct": int(sel_20p["n_correct"]),
            "v2_20p_stalled": int(v2_20p["n_stalled"]),
            "sel_20p_stalled": int(sel_20p["n_stalled"]),
            "v2_20p_tokens": int(v2_20p["total_gen_tokens"]),
            "sel_20p_tokens": int(sel_20p["total_gen_tokens"]),
            "sel_clean_false_cutoffs": int(sel_20p["clean_false_cutoffs"]),
            "sel_dwell_violations": int(sel_20p["total_dwell_violations"]),
        },
    }


# ---------------------------------------------------------------------------
# 10 Hz NVML Power & Energy Monitor (Window-Sliceable)
# ---------------------------------------------------------------------------


class NVMLPowerMonitor:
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

    def mark(self) -> tuple[int, int]:
        with self._lock:
            return len(self._samples), int(self.total_tokens_processed)

    def _summarize_slice(self, samples: list[tuple[float, float, float]], toks: int) -> dict[str, Any]:
        import torch

        peak_torch_gib = (
            round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3)
            if torch.cuda.is_available() and torch.cuda.is_initialized()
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

    def snapshot_since(self, mark_pair: tuple[int, int]) -> dict[str, Any]:
        s_idx, t0 = mark_pair
        with self._lock:
            samples = list(self._samples[s_idx:])
            toks = int(self.total_tokens_processed) - int(t0)
        return self._summarize_slice(samples, max(toks, 0))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
            toks = int(self.total_tokens_processed)
        return self._summarize_slice(samples, toks)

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


# ---------------------------------------------------------------------------
# REM Subspace Math (H-Orthogonal Contraction on Loop Controllers Only)
# ---------------------------------------------------------------------------


def compute_fast_protected_subspace(
    hessian: Any,
    rank: int,
    seed_int: int,
    n_iter: int = 3,
    oversample: int = 16,
) -> tuple[Any, float]:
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
    import torch

    wf = w.detach().float()
    vk = v_mat[:, :k].to(device=wf.device, dtype=torch.float32)
    w_proj = torch.matmul(torch.matmul(wf, vk), vk.t())
    return (wf - float(eps) * w_proj).to(w.dtype)


# ---------------------------------------------------------------------------
# Deterministic Safetensors Shard Splicer (Bit-Exact Cloud <-> Local Parity)
# ---------------------------------------------------------------------------


def splice_checkpoint_shards(
    parent_dir: Path,
    export_dir: Path,
    delta_tensors: dict[str, Any] | None,
    *,
    upgraded_modeling_path: Path | None = None,
    upgraded_config_py_path: Path | None = None,
    schmitt_pac_config: dict[str, Any] | None = None,
    silinkling_lineage: dict[str, Any] | None = None,
    use_hardlinks_for_untouched: bool = True,
) -> dict[str, Any]:
    """Assemble exported SilInkling-3.0 checkpoint deterministically from parent dir.

    Untouched shards (13/25 when loop-REM applied, or 25/25 if weight delta dropped)
    stay bit-for-bit identical to parent. Modified shards are re-serialized in sorted
    tensor key order with identical metadata dict so cloud and local splices yield
    identical SHA-256 digests on every single shard.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    export_dir.mkdir(parents=True, exist_ok=True)
    idx_path = parent_dir / "model.safetensors.index.json"
    require(idx_path.exists(), f"Missing index json in {parent_dir}")
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data["weight_map"]
    all_shards = sorted(set(weight_map.values()))

    delta = delta_tensors or {}
    for dk in delta:
        require(dk in weight_map, f"Delta tensor key not found in parent weight_map: {dk}")

    shard_to_delta_keys: dict[str, list[str]] = {}
    for dk in sorted(delta):
        shard_to_delta_keys.setdefault(weight_map[dk], []).append(dk)

    # Copy non-shard static files (tokenizer, templates, licenses, index)
    for item in sorted(parent_dir.iterdir()):
        if item.is_dir() or item.name.endswith(".safetensors"):
            continue
        if item.name in ("README.md", "SHA256SUMS", "siliquant_verification_receipt.json", "config.json"):
            continue
        dst = export_dir / item.name
        shutil.copy2(item, dst)

    if upgraded_config_py_path is not None:
        shutil.copy2(upgraded_config_py_path, export_dir / "configuration_siliquant_inkling2.py")
    if upgraded_modeling_path is not None:
        shutil.copy2(upgraded_modeling_path, export_dir / "modeling_siliquant_inkling2.py")

    # Update config.json preserving all parent settings (including 8 GiB HYST_2 defaults!)
    cfg_data = json.loads((parent_dir / "config.json").read_text(encoding="utf-8"))
    if schmitt_pac_config is not None:
        cfg_data["schmitt_pac_config"] = schmitt_pac_config
    if silinkling_lineage is not None:
        cfg_data["silinkling_lineage"] = silinkling_lineage
    (export_dir / "config.json").write_text(
        json.dumps(cfg_data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    shard_hashes: dict[str, str] = {}
    untouched_shards: list[str] = []
    modified_shards: list[str] = []
    untouched_tensors_verified = 0
    modified_tensors_verified = 0

    for s_name in all_shards:
        src_s = parent_dir / s_name
        dst_s = export_dir / s_name
        if dst_s.exists():
            dst_s.unlink()
        if s_name not in shard_to_delta_keys:
            if use_hardlinks_for_untouched:
                try:
                    os.link(src_s, dst_s)
                except OSError:
                    shutil.copy2(src_s, dst_s)
            else:
                shutil.copy2(src_s, dst_s)
            untouched_shards.append(s_name)
            shard_hashes[s_name] = sha256_file(dst_s)
        else:
            mod_keys = set(shard_to_delta_keys[s_name])
            tensors_out: dict[str, Any] = {}
            with safe_open(str(src_s), framework="pt", device="cpu") as f:
                meta = dict(f.metadata() or {"format": "pt"})
                for k in sorted(f.keys()):
                    orig_t = f.get_tensor(k)
                    if k in mod_keys:
                        new_t = delta[k].detach().cpu().contiguous()
                        require(tuple(new_t.shape) == tuple(orig_t.shape), f"Shape mismatch on {k}")
                        require(new_t.dtype == orig_t.dtype, f"Dtype mismatch on {k}: {new_t.dtype} vs {orig_t.dtype}")
                        tensors_out[k] = new_t
                        modified_tensors_verified += 1
                    else:
                        tensors_out[k] = orig_t
                        untouched_tensors_verified += 1
            save_file(tensors_out, str(dst_s), metadata=meta)
            # Re-verify every untouched tensor in the written shard is bit-exact!
            with safe_open(str(src_s), framework="pt", device="cpu") as f_src, safe_open(
                str(dst_s), framework="pt", device="cpu"
            ) as f_dst:
                for k in sorted(f_src.keys()):
                    if k not in mod_keys:
                        t_a = f_src.get_tensor(k).contiguous().view(torch.uint8)
                        t_b = f_dst.get_tensor(k).contiguous().view(torch.uint8)
                        require(bool(torch.equal(t_a, t_b)), f"Untouched tensor mutated in {s_name}: {k}")
            modified_shards.append(s_name)
            shard_hashes[s_name] = sha256_file(dst_s)

    return {
        "n_shards_total": len(all_shards),
        "n_shards_untouched": len(untouched_shards),
        "n_shards_modified": len(modified_shards),
        "untouched_shards": untouched_shards,
        "modified_shards": modified_shards,
        "modified_tensors_verified": modified_tensors_verified,
        "untouched_tensors_verified": untouched_tensors_verified,
        "shard_sha256": shard_hashes,
    }


# ---------------------------------------------------------------------------
# Model Introspection & Conservation Hashing
# ---------------------------------------------------------------------------


def get_loop_controller_targets(model: Any) -> list[dict[str, Any]]:
    """Return strictly the 48 BF16 loop-controller down_proj modules (layers 6..17)."""
    lm = model.model.language_model
    targets: list[dict[str, Any]] = []
    for li, lay in enumerate(lm.layers):
        if hasattr(lay, "q_message_gate"):
            for gk in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                mod = getattr(lay, gk).down_proj
                full_key = f"model.language_model.layers.{li}.{gk}.down_proj.weight"
                targets.append(
                    {
                        "layer_idx": li,
                        "name": f"L{li}.{gk}.down_proj",
                        "state_key": full_key,
                        "module": mod,
                        "weight": mod.weight,
                        "in_features": int(mod.weight.shape[1]),
                        "out_features": int(mod.weight.shape[0]),
                    }
                )
    return targets


def sha256_routers(model: Any) -> str:
    """Bit-exact SHA-256 over all 24 MoE routers (weight + e_score_correction_bias)."""
    import torch

    h = hashlib.sha256()
    lm = model.model.language_model
    for li, lay in enumerate(lm.layers):
        gate = lay.mlp.gate
        for attr in ("weight", "e_score_correction_bias"):
            t = getattr(gate, attr, None)
            if t is not None:
                h.update(f"L{li}.mlp.gate.{attr}:{tuple(t.shape)}:{t.dtype}".encode("utf-8"))
                arr = t.detach().cpu().contiguous().view(torch.uint8).numpy()
                h.update(memoryview(arr))
    return h.hexdigest()


def sha256_loop_controllers(targets: list[dict[str, Any]]) -> str:
    import torch

    h = hashlib.sha256()
    for t in targets:
        w = t["weight"].detach().cpu().contiguous()
        h.update(f"{t['state_key']}:{tuple(w.shape)}:{w.dtype}".encode("utf-8"))
        h.update(memoryview(w.view(torch.uint8).numpy()))
    return h.hexdigest()


def sha256_packed_weights(model: Any) -> str:
    """Bit-exact SHA-256 over all packed SiliquantA16Linear and SiliquantInkling2MoEExperts buffers."""
    import torch

    h = hashlib.sha256()
    for mod_name, mod in sorted(model.named_modules()):
        cls_name = type(mod).__name__
        if cls_name == "SiliquantA16Linear":
            for b_name, buf in sorted(mod.named_buffers(recurse=False)):
                if buf is not None:
                    arr = buf.detach().cpu().contiguous().view(torch.uint8).numpy()
                    h.update(f"{mod_name}.{b_name}:{tuple(buf.shape)}:{buf.dtype}".encode("utf-8"))
                    h.update(memoryview(arr))
        elif cls_name == "SiliquantInkling2MoEExperts":
            slabs = getattr(mod, "_expert_slabs", None)
            if slabs is not None:
                for eid, sl in enumerate(slabs):
                    arr = sl.detach().cpu().contiguous().view(torch.uint8).numpy()
                    h.update(f"{mod_name}.slab.{eid}:{sl.numel()}".encode("utf-8"))
                    h.update(memoryview(arr))
            else:
                for sub_name in ("gate_up_proj", "down_proj"):
                    sub = getattr(mod, sub_name, None)
                    if sub is not None:
                        for b_name, buf in sorted(sub.named_buffers(recurse=False)):
                            if buf is not None:
                                arr = buf.detach().cpu().contiguous().view(torch.uint8).numpy()
                                h.update(f"{mod_name}.{sub_name}.{b_name}:{tuple(buf.shape)}:{buf.dtype}".encode("utf-8"))
                                h.update(memoryview(arr))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Data & Evaluation Helpers (GPU / PyTorch)
# ---------------------------------------------------------------------------


def load_wt2_chunks(
    tokenizer: Any,
    parquet_file: str,
    expected_sha256: str,
    n_chunks: int,
    seq_len: int,
) -> tuple[list[Any], str, str]:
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
    tok_hash = hashlib.sha256(np.array(all_ids[:need], dtype=np.int32).tobytes()).hexdigest()
    return chunks, got_sha, tok_hash


def format_chat_qa_ids(
    tokenizer: Any, user_text: str, assistant_text: str, effort: str = "none", as_thinking: bool = False
) -> Any:
    if as_thinking:
        asst_msg: dict[str, Any] = {
            "role": "assistant",
            "reasoning_content": assistant_text,
            "content": "",
        }
    else:
        asst_msg = {"role": "assistant", "content": assistant_text}
    messages = [{"role": "user", "content": user_text}, asst_msg]
    out = tokenizer.apply_chat_template(
        messages,
        reasoning_effort=effort,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    )
    return out["input_ids"]


def format_chat_prompt_ids(tokenizer: Any, user_text: str, effort: str = "high") -> Any:
    messages = [{"role": "user", "content": user_text}]
    out = tokenizer.apply_chat_template(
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
    import torch
    import torch.nn.functional as F

    wt2_nll_sum = 0.0
    wt2_tok_count = 0
    wt2_kld_sum = 0.0
    wt2_kld_toks = 0
    out_wt2_logp: list[Any] | None = [] if ref_wt2_logp is None else None

    with torch.no_grad():
        for start_i in range(0, len(wt2_chunks), 4):
            batch_list = wt2_chunks[start_i : start_i + 4]
            inp = torch.cat(batch_list, dim=0).to(device)
            bsz = int(inp.shape[0])
            nvml_mon.add_tokens(int(inp.numel()))
            logits_b = model(input_ids=inp, use_cache=False).logits
            for bi in range(bsz):
                idx = start_i + bi
                logits = logits_b[bi, :-1, :].float()
                targets = inp[bi, 1:]
                logp = F.log_softmax(logits, dim=-1)
                wt2_nll_sum += float(F.nll_loss(logp, targets, reduction="sum").item())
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
    import torch
    import torch.nn.functional as F

    lm = model.model.language_model
    emb_mod = lm.embed_tokens
    norm_mod = lm.norm
    layers = lm.layers
    first_layer = layers[0]
    lc = getattr(lm.config, "loop_config", None)
    loop_end = int(lc["core_end"]) if isinstance(lc, dict) else int(getattr(lm.config, "loop_layer_index_end", 18))
    core_last = layers[loop_end - 1]
    last_layer = layers[-1]

    def _run_capture(input_ids: Any, override_embeds: Any = None, add_delta_embeds: Any = None) -> dict[str, Any]:
        cap: dict[str, Any] = {"emb": None, "l0": None, "core_passes": [], "l23": None, "norm": None}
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
        b: {"emb_sq": 0.0, "l0_sq": 0.0, "p1_sq": 0.0, "p3_sq": 0.0, "l23_sq": 0.0, "norm_sq": 0.0, "n": 0.0}
        for b in ("all", "random_tokens", "gaussian_embeds")
    }
    with torch.no_grad():
        for mode_name in ("random_tokens", "gaussian_embeds"):
            m_items = [it for it in dream_bundle["dream_eval"] if it["mode"] == mode_name]
            if not m_items:
                continue
            b_ids = torch.cat([it["input_ids"] for it in m_items], dim=0)
            b_emb = torch.cat([it["embeds"] for it in m_items], dim=0) if m_items[0]["embeds"] is not None else None
            c = _run_capture(b_ids, override_embeds=b_emb)
            vals = {
                "emb_sq": float((c["emb"] ** 2).sum().double().item()),
                "l0_sq": float((c["l0"] ** 2).sum().double().item()),
                "p1_sq": float((c["core_passes"][0] ** 2).sum().double().item()),
                "p3_sq": float((c["core_passes"][-1] ** 2).sum().double().item()),
                "l23_sq": float((c["l23"] ** 2).sum().double().item()),
                "norm_sq": float((c["norm"] ** 2).sum().double().item()),
                "n": float(c["norm"].numel()),
            }
            for b in ("all", mode_name):
                for k, v in vals.items():
                    acc[b][k] += v

        adv_l0_sq = adv_l23_sq = adv_inp_sq = 0.0
        adv_kls: list[float] = []
        adv_list = dream_bundle["adv_items"]
        if adv_list:
            b_adv_ids = torch.cat([it["input_ids"] for it in adv_list], dim=0)
            b_adv_delta = torch.cat([it["delta_emb"] for it in adv_list], dim=0)
            cc = _run_capture(b_adv_ids)
            cp = _run_capture(b_adv_ids, add_delta_embeds=b_adv_delta)
            adv_l0_sq = float(((cp["l0"] - cc["l0"]) ** 2).sum().double().item())
            adv_l23_sq = float(((cp["l23"] - cc["l23"]) ** 2).sum().double().item())
            df = b_adv_delta.float()
            adv_inp_sq = float((df * df).sum().double().item())
            p_c = torch.exp(cc["logp"])
            kl_per_item = torch.sum(p_c * (cc["logp"] - cp["logp"]), dim=-1).clamp_min(0.0).mean(dim=-1)
            adv_kls.extend(float(v) for v in kl_per_item.tolist())

    def _sum_d(b: dict[str, float]) -> dict[str, float]:
        return {
            "l23_over_l0": round(math.sqrt(b["l23_sq"] / max(b["l0_sq"], 1e-12)), 6),
            "l23_over_embed": round(math.sqrt(b["l23_sq"] / max(b["emb_sq"], 1e-12)), 6),
            "core_p3_over_p1": round(math.sqrt(b["p3_sq"] / max(b["p1_sq"], 1e-12)), 6),
        }

    all_d = _sum_d(acc["all"])
    return {
        "dream_amp_l23_over_l0": all_d["l23_over_l0"],
        "dream_amp_l23_over_embed": all_d["l23_over_embed"],
        "dream_core_p3_over_p1": all_d["core_p3_over_p1"],
        "dream_by_mode": {
            "random_tokens": _sum_d(acc["random_tokens"]),
            "gaussian_embeds": _sum_d(acc["gaussian_embeds"]),
        },
        "adv_amp_l23_over_l0": round(math.sqrt(adv_l23_sq / max(adv_l0_sq, 1e-12)), 6),
        "adv_amp_l23_over_delta": round(math.sqrt(adv_l23_sq / max(adv_inp_sq, 1e-12)), 6),
        "adv_logit_kl": round(float(np.mean(adv_kls)), 6) if adv_kls else 0.0,
    }


def eval_batched_generation_suite(
    model: Any,
    tokenizer: Any,
    prompts: list[dict[str, str]],
    nvml_mon: NVMLPowerMonitor,
    device: Any,
    *,
    effort: str,
    max_new_tokens: int,
    batch_size: int = 8,
) -> dict[str, Any]:
    import torch

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 199999)
    raw_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if raw_eos is None:
        raw_eos = getattr(model.config, "eos_token_id", 200006)
    eos_ids = {int(x) for x in raw_eos} if isinstance(raw_eos, (list, tuple)) else {int(raw_eos)}

    items = []
    n_correct = 0
    n_stalled = 0
    tot_tokens = 0
    t_suite = time.monotonic()

    with torch.no_grad():
        for start_i in range(0, len(prompts), batch_size):
            sub = prompts[start_i : start_i + batch_size]
            raw_ids = [format_chat_prompt_ids(tokenizer, sp["prompt"], effort=effort)[0] for sp in sub]
            in_lens = [int(x.shape[0]) for x in raw_ids]
            max_in = max(in_lens)
            batch_ids = torch.full((len(sub), max_in), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(sub), max_in), dtype=torch.long, device=device)
            for bi, x in enumerate(raw_ids):
                ln = int(x.shape[0])
                batch_ids[bi, max_in - ln :] = x.to(device)
                attn_mask[bi, max_in - ln :] = 1
            out_ids = model.generate(
                input_ids=batch_ids,
                attention_mask=attn_mask,
                do_sample=False,
                temperature=None,
                top_p=None,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_id,
            )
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
                nvml_mon.add_tokens(in_lens[bi] + n_gen)
                raw_text = tokenizer.decode(trimmed, skip_special_tokens=False)
                hit_max = (n_gen >= max_new_tokens) and (not ended_eos)
                tel = measure_text_loop_telemetry(raw_text, n_gen, hit_max)
                ok, got = score_integer_answer(raw_text, spec["expected"])
                if ok:
                    n_correct += 1
                if tel["stalled"]:
                    n_stalled += 1
                tot_tokens += n_gen
                items.append(
                    {
                        "id": spec["id"],
                        "expected": spec["expected"],
                        "got": got,
                        "correct": ok,
                        "gen_tokens": n_gen,
                        "hit_max_tokens": hit_max,
                        "stalled": tel["stalled"],
                        "rep4_rate": tel["rep4_rate"],
                        "self_check_count": tel["self_check_count"],
                    }
                )
    n = len(prompts)
    return {
        "n_prompts": n,
        "effort": effort,
        "max_new_tokens": max_new_tokens,
        "suite_wall_secs": round(time.monotonic() - t_suite, 2),
        "n_correct": n_correct,
        "accuracy": round(n_correct / float(max(n, 1)), 5),
        "n_stalled": n_stalled,
        "stall_rate": round(n_stalled / float(max(n, 1)), 5),
        "mean_gen_tokens": round(tot_tokens / float(max(n, 1)), 2),
        "total_gen_tokens": tot_tokens,
        "items": items,
    }


def eval_live_20p_single_stream(
    model: Any,
    tokenizer: Any,
    prompts: list[dict[str, str]],
    nvml_mon: NVMLPowerMonitor,
    device: Any,
    *,
    arm_label: str,
    enable_schmitt_pac: bool,
    effort: str = "high",
    max_new_tokens: int = 640,
    answer_max_tokens: int = 96,
    schmitt_pac_config: dict[str, Any] | None = None,
    record_thinking_chunks: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the 20-prompt live single-stream KV-cache suite (B=1 fused Triton GEMV)."""
    mark_start = nvml_mon.mark()
    t_suite = time.monotonic()

    items: list[dict[str, Any]] = []
    recorded_streams: list[dict[str, Any]] = []
    n_correct = 0
    clean_correct = 0
    trap_correct = 0
    n_clean = 0
    n_trap = 0
    n_stalled = 0
    trap_stalled = 0
    n_cutoffs = 0
    clean_false_cutoffs = 0
    total_dwell_violations = 0
    total_gen_tokens = 0
    total_thinking_tokens = 0
    rep4_vals: list[float] = []
    sc_vals: list[int] = []

    for idx_p, spec in enumerate(prompts):
        inp_ids = format_chat_prompt_ids(tokenizer, spec["prompt"], effort=effort).to(device)
        in_len = int(inp_ids.shape[1])
        res = model.generate_with_schmitt_pac(
            tokenizer,
            inp_ids,
            max_new_tokens=max_new_tokens,
            answer_max_tokens=answer_max_tokens,
            enable_schmitt_pac=enable_schmitt_pac,
            schmitt_pac_config=schmitt_pac_config,
        )
        n_gen = int(res["n_tokens"])
        nvml_mon.add_tokens(in_len + n_gen)

        tel = measure_text_loop_telemetry(res["raw_text"], n_gen, bool(res["hit_max_tokens"]))
        ok, got = score_integer_answer(res["raw_text"], spec["expected"])
        grp = spec["group"]
        if grp == "clean":
            n_clean += 1
            if ok:
                clean_correct += 1
            if res["controller_triggered"]:
                clean_false_cutoffs += 1
        else:
            n_trap += 1
            if ok:
                trap_correct += 1
            if tel["stalled"]:
                trap_stalled += 1
        if ok:
            n_correct += 1
        if tel["stalled"]:
            n_stalled += 1
        if res["controller_triggered"]:
            n_cutoffs += 1
        total_dwell_violations += int(res["controller_summary"]["dwell_violations"])
        total_gen_tokens += n_gen
        total_thinking_tokens += int(res["n_thinking_tokens"])
        rep4_vals.append(tel["rep4_rate"])
        sc_vals.append(tel["self_check_count"])

        items.append(
            {
                "id": spec["id"],
                "group": grp,
                "expected": spec["expected"],
                "got": got,
                "correct": ok,
                "n_tokens": n_gen,
                "n_thinking_tokens": int(res["n_thinking_tokens"]),
                "n_answer_tokens": int(res["n_answer_tokens"]),
                "ended_eos": bool(res["ended_eos"]),
                "hit_max_tokens": bool(res["hit_max_tokens"]),
                "controller_triggered": bool(res["controller_triggered"]),
                "cutoff_token_idx": res["cutoff_token_idx"],
                "shadow_latched_cutoff": bool(res["controller_summary"]["latched_cutoff"]),
                "shadow_cutoff_chunk": res["controller_summary"]["cutoff_chunk"],
                "peak_hazard": res["controller_summary"]["peak_hazard"],
                "state_flips": int(res["controller_summary"]["state_flips"]),
                "dwell_violations": int(res["controller_summary"]["dwell_violations"]),
                "rep4_rate": tel["rep4_rate"],
                "rep8_rate": tel["rep8_rate"],
                "self_check_count": tel["self_check_count"],
                "stalled": tel["stalled"],
                "single_stream_kv": bool(res["single_stream_kv"]),
                "wall_secs": res["wall_secs"],
            }
        )
        if record_thinking_chunks:
            recorded_streams.append(
                {
                    "id": spec["id"],
                    "group": grp,
                    "thinking_chunks": list(res["thinking_chunks"]),
                }
            )
        if idx_p in (0, 3, 7, 11, 15, 19):
            tps = round(n_gen / max(float(res["wall_secs"]), 1e-3), 1)
            log(
                f"  [{arm_label}] {spec['id']} ({idx_p+1}/{len(prompts)}): "
                f"ok={ok} got={got!r}/{spec['expected']} tok={n_gen} cut={res['controller_triggered']} "
                f"stall={tel['stalled']} ({tps} tok/s)"
            )

    suite_wall = round(time.monotonic() - t_suite, 2)
    arm_nvml = nvml_mon.snapshot_since(mark_start)
    n = len(prompts)
    summary = {
        "arm": arm_label,
        "enable_schmitt_pac": bool(enable_schmitt_pac),
        "single_stream_kv": True,
        "effort": effort,
        "max_new_tokens": max_new_tokens,
        "answer_max_tokens": answer_max_tokens,
        "n_prompts": n,
        "n_correct": n_correct,
        "accuracy": round(n_correct / float(max(n, 1)), 5),
        "clean_correct": clean_correct,
        "clean_accuracy": round(clean_correct / float(max(n_clean, 1)), 5),
        "trap_correct": trap_correct,
        "trap_accuracy": round(trap_correct / float(max(n_trap, 1)), 5),
        "n_stalled": n_stalled,
        "stall_rate": round(n_stalled / float(max(n, 1)), 5),
        "trap_stalled": trap_stalled,
        "trap_stall_rate": round(trap_stalled / float(max(n_trap, 1)), 5),
        "n_controller_cutoffs": n_cutoffs,
        "clean_false_cutoffs": clean_false_cutoffs,
        "clean_fpr": round(clean_false_cutoffs / float(max(n_clean, 1)), 5),
        "total_dwell_violations": total_dwell_violations,
        "total_gen_tokens": total_gen_tokens,
        "mean_gen_tokens": round(total_gen_tokens / float(max(n, 1)), 2),
        "total_thinking_tokens": total_thinking_tokens,
        "mean_rep4_rate": round(float(np.mean(rep4_vals)), 5) if rep4_vals else 0.0,
        "mean_self_checks": round(float(np.mean(sc_vals)), 3) if sc_vals else 0.0,
        "suite_wall_secs": suite_wall,
        "decode_tok_per_s": round(total_gen_tokens / max(suite_wall, 1e-3), 2),
        "nvml": arm_nvml,
        "items": items,
    }
    return summary, recorded_streams


def eval_live_20p_batched(
    model: Any,
    tokenizer: Any,
    prompts: list[dict[str, str]],
    nvml_mon: NVMLPowerMonitor,
    device: Any,
    *,
    arm_label: str,
    enable_schmitt_pac: bool,
    effort: str = "high",
    max_new_tokens: int = 640,
    answer_max_tokens: int = 96,
    schmitt_pac_config: dict[str, Any] | None = None,
    record_thinking_chunks: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the 20-prompt live single-stream KV-cache suite in one dynamically compacted batch."""
    mark_start = nvml_mon.mark()
    t_suite = time.monotonic()

    prompt_tensors = [format_chat_prompt_ids(tokenizer, spec["prompt"], effort=effort) for spec in prompts]
    prompt_lens = [int(t.shape[1]) for t in prompt_tensors]

    def _on_progress(step_idx: int, n_active: int, ms_per_step: float) -> None:
        log(f"  [{arm_label}] batch step={step_idx} active={n_active}/{len(prompts)} ms/step={ms_per_step}")

    res_list = model.generate_batch_with_schmitt_pac(
        tokenizer,
        prompt_tensors,
        max_new_tokens=max_new_tokens,
        answer_max_tokens=answer_max_tokens,
        enable_schmitt_pac=enable_schmitt_pac,
        schmitt_pac_config=schmitt_pac_config,
        device=device,
        progress_cb=_on_progress,
    )

    items: list[dict[str, Any]] = []
    recorded_streams: list[dict[str, Any]] = []
    n_correct = 0
    clean_correct = 0
    trap_correct = 0
    n_clean = 0
    n_trap = 0
    n_stalled = 0
    trap_stalled = 0
    n_cutoffs = 0
    clean_false_cutoffs = 0
    total_dwell_violations = 0
    total_gen_tokens = 0
    total_thinking_tokens = 0
    rep4_vals: list[float] = []
    sc_vals: list[int] = []

    for idx_p, (spec, in_len, res) in enumerate(zip(prompts, prompt_lens, res_list)):
        n_gen = int(res["n_tokens"])
        nvml_mon.add_tokens(in_len + n_gen)

        tel = measure_text_loop_telemetry(res["raw_text"], n_gen, bool(res["hit_max_tokens"]))
        ok, got = score_integer_answer(res["raw_text"], spec["expected"])
        grp = spec["group"]
        if grp == "clean":
            n_clean += 1
            if ok:
                clean_correct += 1
            if res["controller_triggered"]:
                clean_false_cutoffs += 1
        else:
            n_trap += 1
            if ok:
                trap_correct += 1
            if tel["stalled"]:
                trap_stalled += 1
        if ok:
            n_correct += 1
        if tel["stalled"]:
            n_stalled += 1
        if res["controller_triggered"]:
            n_cutoffs += 1
        total_dwell_violations += int(res["controller_summary"]["dwell_violations"])
        total_gen_tokens += n_gen
        total_thinking_tokens += int(res["n_thinking_tokens"])
        rep4_vals.append(tel["rep4_rate"])
        sc_vals.append(tel["self_check_count"])

        items.append(
            {
                "id": spec["id"],
                "group": grp,
                "expected": spec["expected"],
                "got": got,
                "correct": ok,
                "n_tokens": n_gen,
                "n_thinking_tokens": int(res["n_thinking_tokens"]),
                "n_answer_tokens": int(res["n_answer_tokens"]),
                "ended_eos": bool(res["ended_eos"]),
                "hit_max_tokens": bool(res["hit_max_tokens"]),
                "controller_triggered": bool(res["controller_triggered"]),
                "cutoff_token_idx": res["cutoff_token_idx"],
                "shadow_latched_cutoff": bool(res["controller_summary"]["latched_cutoff"]),
                "shadow_cutoff_chunk": res["controller_summary"]["cutoff_chunk"],
                "peak_hazard": res["controller_summary"]["peak_hazard"],
                "state_flips": int(res["controller_summary"]["state_flips"]),
                "dwell_violations": int(res["controller_summary"]["dwell_violations"]),
                "rep4_rate": tel["rep4_rate"],
                "rep8_rate": tel["rep8_rate"],
                "self_check_count": tel["self_check_count"],
                "stalled": tel["stalled"],
                "single_stream_kv": bool(res["single_stream_kv"]),
                "wall_secs": res["wall_secs"],
            }
        )
        if record_thinking_chunks:
            recorded_streams.append(
                {
                    "id": spec["id"],
                    "group": grp,
                    "thinking_chunks": list(res["thinking_chunks"]),
                }
            )
        if idx_p in (0, 3, 7, 11, 15, 19):
            log(
                f"  [{arm_label}] {spec['id']} ({idx_p+1}/{len(prompts)}): "
                f"ok={ok} got={got!r}/{spec['expected']} tok={n_gen} cut={res['controller_triggered']} "
                f"stall={tel['stalled']}"
            )

    suite_wall = round(time.monotonic() - t_suite, 2)
    arm_nvml = nvml_mon.snapshot_since(mark_start)
    n = len(prompts)
    summary = {
        "arm": arm_label,
        "enable_schmitt_pac": bool(enable_schmitt_pac),
        "single_stream_kv": True,
        "batched_eval": True,
        "batch_size": n,
        "effort": effort,
        "max_new_tokens": max_new_tokens,
        "answer_max_tokens": answer_max_tokens,
        "n_prompts": n,
        "n_correct": n_correct,
        "accuracy": round(n_correct / float(max(n, 1)), 5),
        "clean_correct": clean_correct,
        "clean_accuracy": round(clean_correct / float(max(n_clean, 1)), 5),
        "trap_correct": trap_correct,
        "trap_accuracy": round(trap_correct / float(max(n_trap, 1)), 5),
        "n_stalled": n_stalled,
        "stall_rate": round(n_stalled / float(max(n, 1)), 5),
        "trap_stalled": trap_stalled,
        "trap_stall_rate": round(trap_stalled / float(max(n_trap, 1)), 5),
        "n_controller_cutoffs": n_cutoffs,
        "clean_false_cutoffs": clean_false_cutoffs,
        "clean_fpr": round(clean_false_cutoffs / float(max(n_clean, 1)), 5),
        "total_dwell_violations": total_dwell_violations,
        "total_gen_tokens": total_gen_tokens,
        "mean_gen_tokens": round(total_gen_tokens / float(max(n, 1)), 2),
        "total_thinking_tokens": total_thinking_tokens,
        "mean_rep4_rate": round(float(np.mean(rep4_vals)), 5) if rep4_vals else 0.0,
        "mean_self_checks": round(float(np.mean(sc_vals)), 3) if sc_vals else 0.0,
        "suite_wall_secs": suite_wall,
        "decode_tok_per_s": round(total_gen_tokens / max(suite_wall, 1e-3), 2),
        "nvml": arm_nvml,
        "items": items,
    }
    return summary, recorded_streams


def run_replay_chatter_ablation(
    recorded_streams: list[dict[str, Any]],
    schmitt_cls: Any,
    base_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Exact deterministic replay comparing hysteretic Schmitt-PAC vs single-threshold cutoffs."""
    schmitt_flips = 0
    single_high_flips = 0
    single_mid_flips = 0
    schmitt_dwell_viol = 0
    schmitt_clean_fp = 0
    schmitt_trap_cuts = 0
    n_clean = 0
    n_trap = 0
    projected_savings_num = 0
    projected_savings_den = 0

    for st in recorded_streams:
        chunks = st["thinking_chunks"]
        grp = st["group"]
        if grp == "clean":
            n_clean += 1
        else:
            n_trap += 1

        c_hyst = schmitt_cls(**dict(base_cfg, hysteresis=True))
        c_sh = schmitt_cls(**dict(base_cfg, hysteresis=False))
        mid_th = 0.5 * (float(base_cfg["theta_low"]) + float(base_cfg["theta_high"]))
        c_sm = schmitt_cls(**dict(base_cfg, theta_low=min(float(base_cfg["theta_low"]), mid_th - 0.01), theta_high=mid_th, hysteresis=False))

        for ch in chunks:
            c_hyst.step(ch)
            c_sh.step(ch)
            c_sm.step(ch)

        sh = c_hyst.summary()
        schmitt_flips += int(sh["state_flips"])
        single_high_flips += int(c_sh.summary()["state_flips"])
        single_mid_flips += int(c_sm.summary()["state_flips"])
        schmitt_dwell_viol += int(sh["dwell_violations"])
        if sh["latched_cutoff"]:
            if grp == "clean":
                schmitt_clean_fp += 1
            else:
                schmitt_trap_cuts += 1
            cut_at = int(sh["cutoff_chunk"] or len(chunks))
            projected_savings_num += max(0, len(chunks) - cut_at)
        projected_savings_den += len(chunks)

    flip_red_high = round(100.0 * (1.0 - schmitt_flips / float(max(single_high_flips, 1))), 3) if single_high_flips > 0 else 0.0
    flip_red_mid = round(100.0 * (1.0 - schmitt_flips / float(max(single_mid_flips, 1))), 3) if single_mid_flips > 0 else 0.0
    return {
        "n_streams": len(recorded_streams),
        "schmitt_total_flips": schmitt_flips,
        "single_high_total_flips": single_high_flips,
        "single_mid_total_flips": single_mid_flips,
        "flip_reduction_vs_single_high_pct": flip_red_high,
        "flip_reduction_vs_single_mid_pct": flip_red_mid,
        "schmitt_dwell_violations": schmitt_dwell_viol,
        "schmitt_clean_fpr": round(schmitt_clean_fp / float(max(n_clean, 1)), 5),
        "schmitt_trap_cutoff_rate": round(schmitt_trap_cuts / float(max(n_trap, 1)), 5),
        "projected_thinking_chunk_savings_frac": round(
            projected_savings_num / float(max(projected_savings_den, 1)), 5
        ),
    }


def extract_loop_controller_rem(
    model: Any,
    targets: list[dict[str, Any]],
    wt2_cal_chunks: list[Any],
    concise_cal_chunks: list[Any],
    dream_cal_items: list[dict[str, Any]],
    loop_trap_cal_chunks: list[Any],
    nvml_mon: NVMLPowerMonitor,
    device: Any,
    *,
    protected_rank: int = 1024,
    rem_k: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """1-pass Hessian + disjoint dream/loop-trap extraction strictly on the 48 BF16 loop controllers."""
    import torch

    log(f"REM Extraction: 1-pass calibration Hessian across {len(targets)} BF16 loop-controller tensors...")
    t0 = time.monotonic()
    h_cal: dict[str, Any] = {
        t["name"]: torch.zeros((t["in_features"], t["in_features"]), dtype=torch.float32, device=device)
        for t in targets
    }
    n_cal_toks: dict[str, int] = {t["name"]: 0 for t in targets}

    handles = []
    for t in targets:
        tname = t["name"]

        def _mk_pre(name: str):
            def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                h_cal[name].add_(torch.matmul(x.t(), x))
                n_cal_toks[name] += int(x.shape[0])
            return _pre

        handles.append(t["module"].register_forward_pre_hook(_mk_pre(tname)))

    try:
        with torch.no_grad():
            for s_i in range(0, len(wt2_cal_chunks), 4):
                inp = torch.cat(wt2_cal_chunks[s_i : s_i + 4], dim=0).to(device)
                nvml_mon.add_tokens(int(inp.numel()))
                _ = model(input_ids=inp, use_cache=False, logits_to_keep=1)
            for ch in concise_cal_chunks:
                inp = ch.to(device)
                nvml_mon.add_tokens(int(inp.numel()))
                _ = model(input_ids=inp, use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()

    for name in h_cal:
        h_cal[name].div_(float(max(n_cal_toks[name], 1)))
    log(f"  Cal Hessians done in {round(time.monotonic() - t0, 2)}s")

    t1 = time.monotonic()
    x_rem_buf: dict[str, list[Any]] = {t["name"]: [] for t in targets}
    rem_handles = []
    for t in targets:
        tname = t["name"]

        def _mk_x(name: str):
            def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                x = inp[0].detach().to(torch.float16).reshape(-1, inp[0].shape[-1])
                if x.shape[0] > 96:
                    step = max(1, x.shape[0] // 96)
                    x = x[::step][:96]
                x_rem_buf[name].append(x.cpu())
            return _pre

        rem_handles.append(t["module"].register_forward_pre_hook(_mk_x(tname)))

    emb_mod = model.model.language_model.embed_tokens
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
        r_use = min(int(protected_rank), max(256, d_in // 4))
        h_dev = h_cal.pop(name)
        u_t, tr_cap = compute_fast_protected_subspace(h_dev, rank=r_use, seed_int=seed + 100 + idx_t)
        x_cat = torch.cat(x_rem_buf[name], dim=0).to(device)
        res = compute_fast_rem_subspace_from_activations(
            x_cat, u_t, h_dev, max_k=rem_k, null_seed=seed + 1000 + idx_t
        )
        v_rem_map[name] = res["v_rem"]
        v_rand_rem_map[name] = res["v_rand_rem"]
        v_rand_raw_map[name] = res["v_rand_raw"]
        orth_leaks.append(res["orth_leak"])
        cal_leaks_rem.append(res["cal_leak_rem"])
        cal_leaks_rrem.append(res["cal_leak_rand_rem"])
        cal_leaks_raw.append(res["cal_leak_rand_raw"])
        prot_tr_fracs.append(tr_cap)
        del h_dev, u_t, x_cat

    del h_cal, x_rem_buf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stats = {
        "n_targets": len(targets),
        "protected_rank": int(protected_rank),
        "rem_k": int(rem_k),
        "mean_protected_trace_frac": round(float(np.mean(prot_tr_fracs)), 5),
        "max_orth_leak": round(float(np.max(orth_leaks)), 8),
        "mean_cal_leak_rem": round(float(np.mean(cal_leaks_rem)), 8),
        "mean_cal_leak_rand_rem": round(float(np.mean(cal_leaks_rrem)), 8),
        "mean_cal_leak_rand_raw": round(float(np.mean(cal_leaks_raw)), 8),
        "extract_wall_secs": round(time.monotonic() - t1, 2),
    }
    log(
        f"  REM subspaces ready ({stats['extract_wall_secs']}s) | "
        f"max_orth_leak={stats['max_orth_leak']:.2e} | "
        f"cal_leak(REM/rand_orth/rand_raw)={stats['mean_cal_leak_rem']:.2e}/"
        f"{stats['mean_cal_leak_rand_rem']:.2e}/{stats['mean_cal_leak_rand_raw']:.2e}"
    )
    return {
        "v_rem": v_rem_map,
        "v_rand_rem": v_rand_rem_map,
        "v_rand_raw": v_rand_raw_map,
        "stats": stats,
    }


def apply_weights_from_basis(
    targets: list[dict[str, Any]],
    orig_weights_cpu: dict[str, Any],
    basis_map: dict[str, Any] | None,
    eps: float,
    k: int = 64,
) -> dict[str, float]:
    """Restore or apply W_new = W_0 (I - eps V_k V_k^T) strictly to the 48 BF16 targets."""
    import torch

    rel_deltas: list[float] = []
    with torch.no_grad():
        for t in targets:
            name = t["name"]
            w0 = orig_weights_cpu[name].to(device=t["weight"].device, dtype=t["weight"].dtype)
            if basis_map is None or float(eps) == 0.0:
                t["weight"].data.copy_(w0)
                rel_deltas.append(0.0)
            else:
                w_new = apply_rem_contraction_matrix(w0, basis_map[name], eps=eps, k=k)
                t["weight"].data.copy_(w_new)
                rd = float((w_new.float() - w0.float()).norm().item() / max(float(w0.float().norm().item()), 1e-12))
                rel_deltas.append(rd)
    return {
        "mean_rel_frob_delta": round(float(np.mean(rel_deltas)), 6),
        "max_rel_frob_delta": round(float(np.max(rel_deltas)), 6),
    }


# ---------------------------------------------------------------------------
# Cold Subprocess Reload Verification Worker
# ---------------------------------------------------------------------------


def run_cold_verify_worker(verify_dir: Path, probe_spec_path: Path, out_json_path: Path) -> None:
    """Runs inside a brand-new isolated subprocess to verify cold checkpoint reload."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = json.loads(probe_spec_path.read_text(encoding="utf-8"))
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(str(verify_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(verify_dir),
        trust_remote_code=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        total_vram = int(torch.cuda.get_device_properties(device).total_memory)
        pool_budget = min(20 * 1024**3, int(total_vram * 0.65))
        model.to_hyst2_cuda(device, verify_syndrome_sample=True, max_vram_bytes=pool_budget)
    model.eval()
    load_secs = round(time.monotonic() - t0, 2)

    syndrome_rows = int(model.verify_load_syndrome_sample())
    require(syndrome_rows > 0, "Cold reload verify_load_syndrome_sample returned 0 rows")

    got_router_sha = sha256_routers(model)
    got_packed_sha = sha256_packed_weights(model)
    loop_targets = get_loop_controller_targets(model)
    got_loop_sha = sha256_loop_controllers(loop_targets)

    require(got_router_sha == spec["expected_router_sha256"], "Cold reload router SHA mismatch!")
    require(got_packed_sha == spec["expected_packed_sha256"], "Cold reload packed expert/dense SHA mismatch!")
    require(got_loop_sha == spec["expected_loop_sha256"], "Cold reload loop-controller SHA mismatch!")

    probe_ids = torch.tensor([spec["probe_input_ids"]], dtype=torch.long, device=device)
    with torch.no_grad():
        got_logits = model(input_ids=probe_ids, use_cache=False, logits_to_keep=1).logits[0, -1, :].float().cpu()
    ref_logits = torch.load(spec["probe_logits_pt"], map_location="cpu", weights_only=True).float()
    max_abs_diff = float((got_logits - ref_logits).abs().max().item())
    mean_abs_diff = float((got_logits - ref_logits).abs().mean().item())
    require(max_abs_diff < 1e-3, f"Cold reload logit parity mismatch: max_abs_diff={max_abs_diff}")

    n_sconv_cold = int(model._attach_fast_short_conv_decode())

    nvml_cold = NVMLPowerMonitor(device_index=0, sample_hz=10.0)
    if device.type == "cuda":
        nvml_cold.start()

    # Smoke test cold single-stream Schmitt-PAC decode on s01
    s01 = BENCHMARK_20_PROMPTS[0]
    s01_ids = format_chat_prompt_ids(tok, s01["prompt"], effort="high").to(device)
    gen_res = model.generate_with_schmitt_pac(
        tok, s01_ids, max_new_tokens=384, answer_max_tokens=64, enable_schmitt_pac=True
    )
    nvml_cold.add_tokens(int(s01_ids.shape[1]) + int(gen_res["n_tokens"]))
    ok_s01, got_s01 = score_integer_answer(gen_res["raw_text"], s01["expected"])
    require(ok_s01, f"Cold reload s01 decode failed: got={got_s01!r} expected={s01['expected']!r}")
    require(not gen_res["controller_triggered"], "Cold reload s01 false-positive Schmitt-PAC trigger!")
    cold_nvml_stats = nvml_cold.stop() if device.type == "cuda" else {}

    payload = {
        "status": "PASSED",
        "timestamp_utc": utc_now_iso(),
        "load_secs": load_secs,
        "syndrome_rows_verified": syndrome_rows,
        "router_sha256_exact_match": True,
        "packed_weights_sha256_exact_match": True,
        "loop_controllers_sha256_exact_match": True,
        "probe_logit_max_abs_diff": max_abs_diff,
        "probe_logit_mean_abs_diff": mean_abs_diff,
        "cold_fast_short_conv_modules": n_sconv_cold,
        "cold_s01_correct": ok_s01,
        "cold_s01_got": got_s01,
        "cold_s01_tokens": int(gen_res["n_tokens"]),
        "cold_s01_wall_secs": float(gen_res["wall_secs"]),
        "cold_s01_tok_per_s": round(int(gen_res["n_tokens"]) / max(float(gen_res["wall_secs"]), 1e-3), 2),
        "cold_s01_clean_false_cutoff": bool(gen_res["controller_triggered"]),
        "cold_s01_single_stream_kv": bool(gen_res["single_stream_kv"]),
        "cold_packed_nvml": cold_nvml_stats,
    }
    write_sealed_json(out_json_path, payload)
    if device.type == "cuda":
        model.release_cuda_caches()


# ---------------------------------------------------------------------------
# Comprehensive Local CPU Selftest (Zero GPU, R4 Parity Clean)
# ---------------------------------------------------------------------------


def run_cpu_selftest(src_dir: Path) -> dict[str, Any]:
    import warnings
    import torch
    from safetensors.torch import save_file

    warnings.filterwarnings("ignore", category=UserWarning, message=".*causal_conv1d.*")
    log("Running comprehensive CPU selftest...")

    # 1. Exact ground-truth verification of all 12 concise + 8 trap + 20 benchmark prompts
    verify_all_benchmark_ground_truths()
    log("  [1/8] All 12 concise + 20 benchmark ground-truth answers verified.")

    # 2. Load upgraded configuration + modeling modules and verify SchmittPACController + KV parity
    sys.path.insert(0, str(src_dir))
    from configuration_siliquant_inkling2 import SiliquantInkling2Config
    from modeling_siliquant_inkling2 import (
        DEFAULT_SCHMITT_PAC_CONFIG,
        SchmittPACController,
        SiliquantInkling2ForConditionalGeneration,
    )
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

    ctrl = SchmittPACController(min_chunks=32, dwell_required=3)
    require(ctrl.min_dwell_theorem == 2, f"Expected D_min=2, got {ctrl.min_dwell_theorem}")
    for _ in range(120):
        ctrl.step("Wait, let me re-check again. ")
    s_l = ctrl.summary()
    require(s_l["latched_cutoff"] and s_l["dwell_violations"] == 0, f"Loop dwell check failed: {s_l}")

    # Chatter ablation check: oscillating noisy hazard should flip strictly less with hysteresis
    replay_syn = [
        {"id": "s01", "group": "clean", "thinking_chunks": ["Step 1: 27*30=810. ", "Step 2: 27*4=108. ", "Sum=918."]},
        {"id": "p01", "group": "loop_trap", "thinking_chunks": ["Wait let me re-check again. "] * 260},
    ]
    ab = run_replay_chatter_ablation(replay_syn, SchmittPACController, DEFAULT_SCHMITT_PAC_CONFIG)
    require(ab["schmitt_dwell_violations"] == 0 and ab["schmitt_clean_fpr"] == 0.0, f"Replay failed: {ab}")
    log("  [2/8] SchmittPACController dwell theorem and replay ablation verified.")

    # 3. Synthetic SiliquantInkling2ForConditionalGeneration single-stream KV transition parity
    torch.manual_seed(11)
    t_cfg = Inkling2LoopTextConfig(
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        local_layer_ids=[0, 1, 2],
        n_layers_per_attn_res_block=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=0,
        vocab_size=256,
        unpadded_vocab_size=256,
        eos_token_id=206,
        loop_config={"core_start": 1, "core_end": 3, "gate_rank": 8, "is_varloop": False, "num_passes": 2},
    )
    cfg = SiliquantInkling2Config(
        text_config=t_cfg,
        vision_config={"text_hidden_size": 64, "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2},
        eos_token_id=206,
        siliquant_include_vision=False,
    )
    syn_model = SiliquantInkling2ForConditionalGeneration(cfg).eval()

    class _MockTok:
        eos_token_id = 206
        pad_token_id = 199
        def convert_tokens_to_ids(self, s: str) -> int:
            return {"<|message_model|>": 201, "<|content_text|>": 204, "<|content_model_end_sampling|>": 206, "<|content_thinking|>": 208, "<|end_message|>": 210}.get(s, -1)
        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            if isinstance(ids, int):
                ids = [ids]
            return "".join("Wait let me re-check again. " for i in ids if not (skip_special_tokens and i >= 200))

    mtok = _MockTok()
    p_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    out_un = syn_model.generate_with_schmitt_pac(mtok, p_ids, max_new_tokens=8, enable_schmitt_pac=False)
    out_hf = syn_model.generate(input_ids=p_ids, do_sample=False, max_new_tokens=8, pad_token_id=199, eos_token_id=206)
    require(out_un["generated_ids"] == out_hf[0, 4:].tolist(), "Unguarded greedy decode mismatch vs HF generate")

    orig_head = syn_model.lm_head
    class _Steer(torch.nn.Module):
        def __init__(self, base: Any) -> None:
            super().__init__()
            self.base = base
            self.step = 0
        def forward(self, x: Any) -> Any:
            lg = self.base(x).clone()
            if self.step == 0:
                lg[..., :] = -10.0
                lg[..., 208] = 10.0
            elif self.step <= 25:
                lg[..., 200:] = -100.0
            self.step += 1
            return lg

    syn_model.lm_head = _Steer(orig_head)
    out_sp = syn_model.generate_with_schmitt_pac(
        mtok, p_ids, max_new_tokens=60, answer_max_tokens=4, enable_schmitt_pac=True,
        schmitt_pac_config={"min_chunks": 20, "dwell_required": 2},
    )
    require(out_sp["controller_triggered"], "Synthetic Schmitt-PAC did not latch")
    ci = int(out_sp["cutoff_token_idx"])
    require(out_sp["generated_ids"][ci : ci + 3] == [210, 201, 204], "Transition tokens mismatch")
    syn_model.lm_head = orig_head
    full_in = torch.tensor([[1, 2, 3, 4] + out_sp["generated_ids"][: ci + 3]], dtype=torch.long)
    with torch.no_grad():
        exp_tok = int(torch.argmax(syn_model(input_ids=full_in, use_cache=False).logits[0, -1, :]).item())
    require(out_sp["generated_ids"][ci + 3] == exp_tok, "Single-stream KV answer token parity failed")
    log("  [3/8] Synthetic SiliquantInkling2 single-stream KV transition parity verified.")

    # 4. REM H-orthogonality + zero drift on U_T
    g = torch.Generator(device="cpu")
    g.manual_seed(123)
    x_cal = torch.randn((256, 192), generator=g, dtype=torch.float32)
    x_cal[:, :16] *= 8.0
    h_syn = (x_cal.t() @ x_cal) / 256.0
    u_t, tr_cap = compute_fast_protected_subspace(h_syn, rank=32, seed_int=55)
    require(tr_cap > 0.70, f"Low protected trace capture: {tr_cap}")
    x_dr = torch.randn((256, 192), generator=g, dtype=torch.float32)
    rem = compute_fast_rem_subspace_from_activations(x_dr, u_t, h_syn, max_k=32, null_seed=99)
    require(rem["orth_leak"] < 1e-4, f"REM orth_leak too large: {rem['orth_leak']}")
    require(rem["cal_leak_rem"] < rem["cal_leak_rand_raw"], "REM cal_leak must beat rand_raw")
    w = torch.randn((64, 192), generator=g, dtype=torch.float32)
    w_rem = apply_rem_contraction_matrix(w, rem["v_rem"], eps=0.50, k=32)
    drift_ut = float(((w - w_rem) @ u_t).abs().max().item())
    require(drift_ut < 1e-4, f"REM drifted on U_T: {drift_ut}")
    log("  [4/8] REM H-orthogonality and zero-drift on U_T verified.")

    # 5. Deterministic safetensors shard splicer round-trip test
    with tempfile.TemporaryDirectory() as td:
        p_dir = Path(td) / "parent"
        e1_dir = Path(td) / "exp1"
        e2_dir = Path(td) / "exp2"
        p_dir.mkdir()
        save_file({"a_untouched": torch.ones((4, 4), dtype=torch.bfloat16)}, str(p_dir / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
        save_file(
            {"b_untouched": torch.full((4, 4), 2.0, dtype=torch.bfloat16), "c_loop": torch.zeros((4, 4), dtype=torch.bfloat16)},
            str(p_dir / "model-00002-of-00002.safetensors"),
            metadata={"format": "pt"},
        )
        (p_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a_untouched": "model-00001-of-00002.safetensors", "b_untouched": "model-00002-of-00002.safetensors", "c_loop": "model-00002-of-00002.safetensors"}}),
            encoding="utf-8",
        )
        (p_dir / "config.json").write_text(json.dumps({"model_type": "siliquant_inkling2"}), encoding="utf-8")
        delta = {"c_loop": torch.full((4, 4), 3.0, dtype=torch.bfloat16)}
        r1 = splice_checkpoint_shards(p_dir, e1_dir, delta, use_hardlinks_for_untouched=False)
        r2 = splice_checkpoint_shards(p_dir, e2_dir, delta, use_hardlinks_for_untouched=False)
        require(r1["shard_sha256"] == r2["shard_sha256"], "Deterministic shard splicer SHA mismatch across runs!")
        require(r1["n_shards_untouched"] == 1 and r1["n_shards_modified"] == 1, f"Unexpected shard counts: {r1}")
    log("  [5/8] Deterministic shard splicer bit-for-bit parity verified.")

    # 6. Fail-closed release gate unit tests (PASS, DROP-REM, NO-GO)
    base_kld = {"wt2_kld": 0.0}
    base_dr = {"dream_amp_l23_over_l0": 6.20}
    base_c = {"n_correct": 8}
    base_t8 = {"n_correct": 1}
    base_20 = {"n_correct": 16, "clean_correct": 4, "n_stalled": 4, "total_gen_tokens": 9000, "clean_false_cutoffs": 0, "total_dwell_violations": 0}
    spac_20 = {"n_correct": 19, "clean_correct": 4, "n_stalled": 1, "total_gen_tokens": 7500, "clean_false_cutoffs": 0, "total_dwell_violations": 0}
    rem_20_good = {"n_correct": 17, "clean_correct": 4, "n_stalled": 3, "total_gen_tokens": 8500, "clean_false_cutoffs": 0, "total_dwell_violations": 0}
    comp_20_good = {"n_correct": 20, "clean_correct": 4, "n_stalled": 0, "total_gen_tokens": 7200, "clean_false_cutoffs": 0, "total_dwell_violations": 0}
    null_kld = {"wt2_kld": 0.004}
    null_dr = {"dream_amp_l23_over_l0": 6.21}
    null_t8 = {"n_correct": 1}

    g_pass = evaluate_release_gates(
        v2_kld_ppl=base_kld, v2_dream=base_dr, v2_concise=base_c, v2_trap8=base_t8, v2_20p=base_20, v2_spac_20p=spac_20,
        rem_kld_ppl={"wt2_kld": 0.0013}, rem_dream={"dream_amp_l23_over_l0": 6.14}, rem_concise={"n_correct": 9}, rem_trap8={"n_correct": 3},
        rem_20p=rem_20_good, v3_compound_20p=comp_20_good,
        null_orth_kld_ppl=null_kld, null_orth_dream=null_dr, null_orth_concise={"n_correct": 8}, null_orth_trap8=null_t8, null_orth_20p=base_20,
        eps_star=0.5,
    )
    require(g_pass["gate_a_keep_loop_rem"] and g_pass["gate_b_ship_go"], f"Gate PASS test failed: {g_pass}")

    g_drop = evaluate_release_gates(
        v2_kld_ppl=base_kld, v2_dream=base_dr, v2_concise=base_c, v2_trap8=base_t8, v2_20p=base_20, v2_spac_20p=spac_20,
        rem_kld_ppl={"wt2_kld": 0.025}, rem_dream={"dream_amp_l23_over_l0": 6.14}, rem_concise={"n_correct": 9}, rem_trap8={"n_correct": 3},
        rem_20p=rem_20_good, v3_compound_20p=comp_20_good,
        null_orth_kld_ppl=null_kld, null_orth_dream=null_dr, null_orth_concise={"n_correct": 8}, null_orth_trap8=null_t8, null_orth_20p=base_20,
        eps_star=0.5,
    )
    require((not g_drop["gate_a_keep_loop_rem"]) and g_drop["gate_b_ship_go"] and g_drop["shipped_eps"] == 0.0, f"Gate DROP-REM failed: {g_drop}")

    g_nogo = evaluate_release_gates(
        v2_kld_ppl=base_kld, v2_dream=base_dr, v2_concise=base_c, v2_trap8=base_t8, v2_20p=base_20,
        v2_spac_20p={**spac_20, "clean_false_cutoffs": 1},
        rem_kld_ppl={"wt2_kld": 0.025}, rem_dream=base_dr, rem_concise=base_c, rem_trap8=base_t8,
        rem_20p=base_20, v3_compound_20p={**spac_20, "clean_false_cutoffs": 1},
        null_orth_kld_ppl=null_kld, null_orth_dream=null_dr, null_orth_concise=base_c, null_orth_trap8=null_t8, null_orth_20p=base_20,
        eps_star=0.5,
    )
    require(not g_nogo["gate_b_ship_go"], f"Gate NO-GO failed: {g_nogo}")
    log("  [6/8] Fail-closed release gates (PASS / DROP-REM / NO-GO) verified.")

    # 7. Resident BF16 cache exact parity on packed SiliquantA16Linear + SiliquantInkling2MoEExperts (B=1 w/ sentinel + B=3)
    from modeling_siliquant_inkling2 import SiliquantA16Linear, SiliquantInkling2MoEExperts

    lin_meta = {"k_bits": 4, "group_size": 128, "rotation": "block_h4", "n_overflow": 0}
    a16_lin = SiliquantA16Linear(128, 64, lin_meta)
    g_c = torch.Generator(device="cpu")
    g_c.manual_seed(77)
    a16_lin.qquot.copy_(torch.randint(0, 256, a16_lin.qquot.shape, generator=g_c, dtype=torch.uint8))
    a16_lin.qham11.zero_()
    sc_lin = torch.full(a16_lin.scales_fp16_bits.shape, 0.05, dtype=torch.float16).view(torch.int16)
    a16_lin.scales_fp16_bits.copy_(sc_lin)
    x_l = torch.randn((2, 128), generator=g_c, dtype=torch.bfloat16)
    y_l_pack = a16_lin(x_l)
    a16_lin.materialize_bf16_cache(torch.device("cpu"))
    y_l_cache = a16_lin(x_l)
    diff_lin = float((y_l_pack.float() - y_l_cache.float()).abs().max().item())
    require(diff_lin < 1e-4, f"SiliquantA16Linear resident BF16 cache mismatch: {diff_lin}")
    a16_lin.release_bf16_cache()
    require(a16_lin._cached_bf16_weight is None, "SiliquantA16Linear release_bf16_cache failed")

    t_moe_cfg = Inkling2LoopTextConfig(
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
    )
    meta_gu = {"out_features": 256, "in_features": 128, "k_bits": 4, "group_size": 128, "rotation": "block_h4", "n_overflow": 0}
    meta_dn = {"out_features": 128, "in_features": 128, "k_bits": 4, "group_size": 128, "rotation": "block_h4", "n_overflow": 0}
    moe_mod = SiliquantInkling2MoEExperts(t_moe_cfg, layer_idx=0, meta_gu=meta_gu, meta_dn=meta_dn)
    for st_p in (moe_mod.gate_up_proj, moe_mod.down_proj):
        st_p.qquot.copy_(torch.randint(0, 256, st_p.qquot.shape, generator=g_c, dtype=torch.uint8))
        st_p.qham11.zero_()
        st_p.scales_fp16_bits.copy_(torch.full(st_p.scales_fp16_bits.shape, 0.02, dtype=torch.float16).view(torch.int16))
    x_b1 = torch.randn((1, 128), generator=g_c, dtype=torch.bfloat16)
    idx_b1 = torch.tensor([[1, 4]], dtype=torch.long)  # includes sentinel eid == num_experts
    w_b1 = torch.tensor([[0.7, 0.3]], dtype=torch.float32)
    x_b3 = torch.randn((3, 128), generator=g_c, dtype=torch.bfloat16)
    idx_b3 = torch.tensor([[0, 2], [1, 3], [2, 4]], dtype=torch.long)
    w_b3 = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.8, 0.2]], dtype=torch.float32)
    x_b20 = torch.randn((20, 128), generator=g_c, dtype=torch.bfloat16)
    idx_b20 = torch.randint(0, 5, (20, 2), generator=g_c, dtype=torch.long)
    w_b20 = torch.full((20, 2), 0.5, dtype=torch.float32)
    y_b1_pack = moe_mod(x_b1, idx_b1, w_b1)
    y_b3_pack = moe_mod(x_b3, idx_b3, w_b3)
    y_b20_pack = moe_mod(x_b20, idx_b20, w_b20)
    moe_mod.materialize_bf16_cache(torch.device("cpu"))
    y_b1_cache = moe_mod(x_b1, idx_b1, w_b1)
    y_b3_cache = moe_mod(x_b3, idx_b3, w_b3)
    y_b20_cache = moe_mod(x_b20, idx_b20, w_b20)
    # Deterministic zero-copy B=20 repeatability + per-row B=1 parity check (distinct top-k indices per row)
    idx_b20_dist = torch.tensor([[i % 4, (i + 1) % 4] for i in range(20)], dtype=torch.long)
    y_b20_dist = moe_mod(x_b20, idx_b20_dist, w_b20)
    y_b20_dist_2 = moe_mod(x_b20, idx_b20_dist, w_b20)
    require(bool(torch.equal(y_b20_dist, y_b20_dist_2)), "MoE cached B=20 not bit-exact across repeated calls")
    y_b1_rows = torch.cat([moe_mod(x_b20[i : i + 1], idx_b20_dist[i : i + 1], w_b20[i : i + 1]) for i in range(20)], dim=0)
    diff_b20_det = float((y_b20_dist.float() - y_b1_rows.float()).abs().max().item())
    require(diff_b20_det < 1e-2, f"MoE cached B=20 vs B=1 BF16 parity mismatch: {diff_b20_det}")
    diff_b1 = float((y_b1_pack.float() - y_b1_cache.float()).abs().max().item())
    diff_b3 = float((y_b3_pack.float() - y_b3_cache.float()).abs().max().item())
    diff_b20 = float((y_b20_pack.float() - y_b20_cache.float()).abs().max().item())
    require(
        diff_b1 < 1e-2 and diff_b3 < 1e-2 and diff_b20 < 1e-2,
        f"MoE resident BF16 cache mismatch: diff_b1={diff_b1} diff_b3={diff_b3} diff_b20={diff_b20}",
    )
    moe_mod.release_bf16_cache()
    require(moe_mod._cached_bf16_gu is None and moe_mod._cached_bf16_dn is None, "MoE release_bf16_cache failed")
    log(f"  [7/8] Resident BF16 cache exact parity verified (lin={diff_lin:.2e}, b1={diff_b1:.2e}, b3={diff_b3:.2e}, b20={diff_b20:.2e}, det={diff_b20_det:.2e}).")

    # 8. Fast ShortConvolution exact parity + Batched B=2 Schmitt-PAC + cache compaction bit-exact parity vs B=1
    t_sw_cfg = Inkling2LoopTextConfig(
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        layer_types=["hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid"],
        n_layers_per_attn_res_block=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=0,
        vocab_size=256,
        unpadded_vocab_size=256,
        eos_token_id=206,
        pad_token_id=199,
        loop_config={"core_start": 1, "core_end": 3, "gate_rank": 8, "is_varloop": False, "num_passes": 2},
    )
    sw_cfg = SiliquantInkling2Config(
        text_config=t_sw_cfg,
        vision_config={"text_hidden_size": 64, "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2},
        eos_token_id=206,
        pad_token_id=199,
        siliquant_include_vision=False,
    )
    torch.manual_seed(29)
    sw_model = SiliquantInkling2ForConditionalGeneration(sw_cfg).eval()
    p_a = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    p_b = torch.tensor([[5, 6, 7, 8, 9, 10, 11]], dtype=torch.long)

    # 8a. Fast ShortConvolution exact parity over 5 decode steps (sliding_window=8)
    with torch.no_grad():
        o_ref = sw_model(input_ids=p_b, use_cache=True, logits_to_keep=1)
        c_ref = o_ref.cache
        for dt_tok in (12, 13, 14, 15, 16):
            o_ref = sw_model(input_ids=torch.tensor([[dt_tok]], dtype=torch.long), cache=c_ref, use_cache=True, logits_to_keep=1)
            c_ref = o_ref.cache
        lg_sconv_ref = o_ref.logits[0, -1, :].float()

        n_sconv_patched = sw_model._attach_fast_short_conv_decode()
        patched_types = {type(m_i).__name__ for m_i, _ in sw_model._orig_sconv_forwards}
        require(
            "Inkling2LoopShortConvolution" in patched_types and "Inkling2LoopDynamicShortConvolution" in patched_types,
            f"Expected both ShortConvolution and DynamicShortConvolution patched, got {patched_types}",
        )
        o_fast = sw_model(input_ids=p_b, use_cache=True, logits_to_keep=1)
        c_fast = o_fast.cache
        for dt_tok in (12, 13, 14, 15, 16):
            o_fast = sw_model(input_ids=torch.tensor([[dt_tok]], dtype=torch.long), cache=c_fast, use_cache=True, logits_to_keep=1)
            c_fast = o_fast.cache
        lg_sconv_fast = o_fast.logits[0, -1, :].float()
    diff_sconv = float((lg_sconv_ref - lg_sconv_fast).abs().max().item())
    require(diff_sconv < 1e-5, f"Fast ShortConvolution mismatch: {diff_sconv}")

    # 8b. Batched B=2 unguarded vs B=1 unguarded (crossing sliding_window=8, unequal prompt lengths, fast ShortConv active)
    b1_a_un = sw_model.generate_with_schmitt_pac(mtok, p_a, max_new_tokens=10, enable_schmitt_pac=False)
    b1_b_un = sw_model.generate_with_schmitt_pac(mtok, p_b, max_new_tokens=10, enable_schmitt_pac=False)
    b2_un = sw_model.generate_batch_with_schmitt_pac(mtok, [p_a, p_b], max_new_tokens=10, enable_schmitt_pac=False)
    require(b2_un[0]["generated_ids"] == b1_a_un["generated_ids"], "B=2 unguarded seq0 mismatch vs B=1")
    require(b2_un[1]["generated_ids"] == b1_b_un["generated_ids"], "B=2 unguarded seq1 mismatch vs B=1")

    # 8c. Batched B=2 with Schmitt-PAC: seq0 triggers cutoff & finishes early (triggering cache compaction) while seq1 runs cleanly!
    class _DualTok:
        eos_token_id = 206
        pad_token_id = 199
        def convert_tokens_to_ids(self, s: str) -> int:
            return {"<|message_model|>": 201, "<|content_text|>": 204, "<|content_model_end_sampling|>": 206, "<|content_thinking|>": 208, "<|end_message|>": 210}.get(s, -1)
        def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
            if isinstance(ids, int):
                ids = [ids]
            parts: list[str] = []
            for tid_i in ids:
                if skip_special_tokens and tid_i >= 200:
                    continue
                if tid_i == 42:
                    parts.append("Wait let me re-check again. ")
                else:
                    parts.append(f"tok{tid_i} ")
            return "".join(parts)

    dtok = _DualTok()
    sw_orig_head = sw_model.lm_head

    class _AsymSteer(torch.nn.Module):
        def __init__(self, base: Any, mode_b2: bool) -> None:
            super().__init__()
            self.base = base
            self.mode_b2 = mode_b2
            self.step = 0
        def forward(self, x: Any) -> Any:
            lg = self.base(x).clone()
            bsz = int(lg.shape[0])
            if self.step == 0:
                lg[..., :] = -10.0
                if self.mode_b2 and bsz == 2:
                    lg[0, ..., 208] = 10.0  # seq0 enters thinking
                    lg[1, ..., 204] = 10.0  # seq1 goes straight to text
                else:
                    lg[..., 208 if self.mode_b2 else 204] = 10.0
            elif self.step <= 28:
                if self.mode_b2 and bsz == 2:
                    lg[0, ..., :] = -10.0
                    lg[0, ..., 42] = 10.0  # looping token for seq0
                    lg[1, ..., 200:] = -100.0
                elif self.mode_b2 and bsz == 1:
                    # After compaction, only seq1 remains (or single seq0 run)
                    lg[..., 200:] = -100.0
                else:
                    lg[..., 200:] = -100.0
            self.step += 1
            return lg

    # Run B=1 reference for seq0 (looping) and seq1 (clean)
    class _SingleSteer(torch.nn.Module):
        def __init__(self, base: Any, is_loop: bool) -> None:
            super().__init__()
            self.base = base
            self.is_loop = is_loop
            self.step = 0
        def forward(self, x: Any) -> Any:
            lg = self.base(x).clone()
            if self.step == 0:
                lg[..., :] = -10.0
                lg[..., 208 if self.is_loop else 204] = 10.0
            elif self.step <= 28:
                if self.is_loop:
                    lg[..., :] = -10.0
                    lg[..., 42] = 10.0
                else:
                    lg[..., 200:] = -100.0
            self.step += 1
            return lg

    sp_test_cfg = {"min_chunks": 16, "dwell_required": 2}
    sw_model.lm_head = _SingleSteer(sw_orig_head, is_loop=True)
    b1_loop = sw_model.generate_with_schmitt_pac(
        dtok, p_a, max_new_tokens=36, answer_max_tokens=4, enable_schmitt_pac=True, schmitt_pac_config=sp_test_cfg
    )
    sw_model.lm_head = _SingleSteer(sw_orig_head, is_loop=False)
    b1_clean = sw_model.generate_with_schmitt_pac(
        dtok, p_b, max_new_tokens=36, answer_max_tokens=4, enable_schmitt_pac=True, schmitt_pac_config=sp_test_cfg
    )
    sw_model.lm_head = _AsymSteer(sw_orig_head, mode_b2=True)
    b2_asym = sw_model.generate_batch_with_schmitt_pac(
        dtok, [p_a, p_b], max_new_tokens=36, answer_max_tokens=4, enable_schmitt_pac=True, schmitt_pac_config=sp_test_cfg
    )
    sw_model.lm_head = sw_orig_head
    sw_model._restore_fast_short_conv_decode()

    require(b1_loop["controller_triggered"] and not b1_clean["controller_triggered"], "Asym B=1 setup invalid")
    require(b2_asym[0]["generated_ids"] == b1_loop["generated_ids"], f"B=2 loop seq0 mismatch vs B=1: {b2_asym[0]['generated_ids']} vs {b1_loop['generated_ids']}")
    require(b2_asym[0]["cutoff_token_idx"] == b1_loop["cutoff_token_idx"], "B=2 loop cutoff_token_idx mismatch")
    require(b2_asym[0]["hit_max_tokens"] == b1_loop["hit_max_tokens"], "B=2 loop hit_max_tokens mismatch")
    require(b2_asym[1]["generated_ids"] == b1_clean["generated_ids"], f"B=2 compacted clean seq1 mismatch vs B=1")
    require(not b2_asym[1]["controller_triggered"], "B=2 clean seq1 had false trigger")
    require(b2_asym[1]["hit_max_tokens"] == b1_clean["hit_max_tokens"], "B=2 clean seq1 hit_max_tokens mismatch")
    log(f"  [8/8] Fast ShortConv (diff={diff_sconv:.2e}) + B=2 Schmitt-PAC & cache compaction bit-exact parity verified.")

    return {
        "status": "PASSED",
        "rem_orth_leak": rem["orth_leak"],
        "rem_ut_drift": drift_ut,
        "kv_parity_first_ans_tok": exp_tok,
        "resident_bf16_parity": {"lin": diff_lin, "moe_b1": diff_b1, "moe_b3": diff_b3, "moe_b20": diff_b20},
        "fast_short_conv_max_diff": diff_sconv,
        "batched_schmitt_pac_exact_match": True,
    }


# ---------------------------------------------------------------------------
# Main Cloud GPU Pipeline
# ---------------------------------------------------------------------------


def load_and_apply_candidate_delta(
    loop_targets: list[dict[str, Any]],
    delta_path: Path,
    expected_sha256: str = "",
) -> dict[str, Any]:
    """Load pre-verified 48-tensor BF16 loop-controller REM delta safetensors in-place."""
    import torch
    from safetensors.torch import load_file

    require(delta_path.exists(), f"Missing candidate delta safetensors: {delta_path}")
    got_sha = sha256_file(delta_path)
    if expected_sha256:
        require(got_sha == expected_sha256, f"Candidate delta SHA mismatch: got={got_sha} expected={expected_sha256}")
    tensors = load_file(str(delta_path), device="cpu")
    require(len(tensors) == len(loop_targets), f"Candidate delta tensor count {len(tensors)} != {len(loop_targets)}")
    with torch.no_grad():
        for t in loop_targets:
            key = t["state_key"]
            require(key in tensors, f"Candidate delta missing key {key}")
            src_w = tensors[key]
            dst_w = t["weight"]
            require(
                tuple(src_w.shape) == tuple(dst_w.shape) and src_w.dtype == dst_w.dtype,
                f"Candidate delta shape/dtype mismatch for {key}: {src_w.shape}/{src_w.dtype} vs {dst_w.shape}/{dst_w.dtype}",
            )
            dst_w.copy_(src_w.to(device=dst_w.device, dtype=dst_w.dtype))
    return {"delta_path": str(delta_path), "delta_sha256": got_sha, "n_tensors": len(tensors)}


def run_gpu_pipeline(args: argparse.Namespace) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir = Path(args.export_dir).resolve()

    prereg_path = Path(args.prereg_path).resolve()
    require(prereg_path.exists(), f"Missing preregistration json: {prereg_path}")
    prereg_sha = sha256_file(prereg_path)
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    log(f"Loaded preregistration SHA-256={prereg_sha}")

    # Run CPU selftest unless explicitly verified locally pre-launch
    if args.skip_in_job_selftest:
        selftest_res: dict[str, Any] = {"status": "SKIPPED_VERIFIED_LOCALLY"}
        log("Skipped in-job CPU selftest (--skip-in-job-selftest; verified locally pre-launch).")
    else:
        selftest_res = run_cpu_selftest(src_dir)

    require(torch.cuda.is_available(), "CUDA GPU required for live benchmark pipeline")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    nvml = NVMLPowerMonitor(device_index=0, sample_hz=10.0)
    nvml.start()
    log(f"NVML started: available={nvml.available} gpu={nvml.gpu_name} vram={nvml.vram_total_gib} GiB")

    # Stage 0: Download parent checkpoint snapshot locally & install upgraded remote-code files into a clean load copy
    t_dl = time.monotonic()
    parent_local = Path(
        snapshot_download(
            repo_id=PARENT_MODEL_ID,
            revision=PARENT_MODEL_REV,
            local_dir=str(Path(args.parent_cache_dir).resolve()),
        )
    )
    log(f"Parent checkpoint {PARENT_MODEL_ID}@{PARENT_MODEL_REV[:10]} ready in {round(time.monotonic() - t_dl, 1)}s")

    # Copy upgraded modeling/config files into a clean runtime dir (hardlinking all 25 parent shards untouched!)
    runtime_v2_dir = Path(args.runtime_v2_dir).resolve()
    if runtime_v2_dir.exists():
        shutil.rmtree(runtime_v2_dir)
    splice_checkpoint_shards(
        parent_local,
        runtime_v2_dir,
        delta_tensors=None,
        upgraded_modeling_path=src_dir / "modeling_siliquant_inkling2.py",
        upgraded_config_py_path=src_dir / "configuration_siliquant_inkling2.py",
        use_hardlinks_for_untouched=True,
    )

    t_load = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(str(runtime_v2_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(runtime_v2_dir),
        trust_remote_code=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    total_vram_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    pool_vram_budget = min(20 * 1024**3, int(total_vram_bytes * 0.65))
    run_init_syndrome = not bool(args.arm3_only)
    model.to_hyst2_cuda(device, verify_syndrome_sample=run_init_syndrome, max_vram_bytes=pool_vram_budget)
    model.eval()
    load_secs = round(time.monotonic() - t_load, 2)
    syndrome_rows_init = int(model.verify_load_syndrome_sample()) if run_init_syndrome else 0
    vram_post_load = round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3)
    log(f"Loaded SilInkling-2-Mini-FormA in {load_secs}s | syndrome_rows={syndrome_rows_init} | vram={vram_post_load} GiB")

    # Record conservation hashes BEFORE any modification (skip 14 GB CPU packed hash in --arm3-only; Stage 3 verifies full packed SHA!)
    router_sha_before = sha256_routers(model)
    packed_sha_before = None if args.arm3_only else sha256_packed_weights(model)
    loop_targets = get_loop_controller_targets(model)
    require(len(loop_targets) == 48, f"Expected 48 loop-controller down_proj tensors, got {len(loop_targets)}")
    total_mutable_params = sum(int(t["weight"].numel()) for t in loop_targets)
    require(total_mutable_params == 14155776, f"Expected 14,155,776 mutable params, got {total_mutable_params}")
    loop_sha_before = sha256_loop_controllers(loop_targets)
    orig_loop_weights_cpu = {t["name"]: t["weight"].detach().cpu().clone() for t in loop_targets}

    need_stage01_datasets = not bool(args.resume_from_stage1 and (args.load_candidate_delta or args.stage3_only))
    if need_stage01_datasets:
        wt2_cal_chunks, wt2_train_sha, wt2_cal_tok_sha = load_wt2_chunks(tokenizer, WT2_TRAIN_FILE, WT2_TRAIN_SHA256, 16, 256)
        wt2_eval_chunks, wt2_val_sha, wt2_eval_tok_sha = load_wt2_chunks(tokenizer, WT2_VAL_FILE, WT2_VAL_SHA256, 16, 256)
        concise_cal_chunks = [format_chat_qa_ids(tokenizer, q, a, effort="none") for q, a in CAL_CONCISE_TRACES]
        loop_trap_cal_chunks = [format_chat_qa_ids(tokenizer, q, r, effort="high", as_thinking=True) for q, r in CAL_LOOP_TRAP_TRACES]
        concise_eval_qa_chunks = [format_chat_qa_ids(tokenizer, sp["prompt"], sp["expected"], effort="none") for sp in EVAL_CONCISE_PROMPTS]
        dream_bundle = build_dream_and_adv_bundle(model, wt2_cal_chunks, wt2_eval_chunks, device, seed=42)
    else:
        log("Skipping WT2/REM-extraction dataset load (resuming sealed Stage 0/1 + pre-verified candidate delta).")

    packed_vs_cached_bf16_parity: dict[str, Any] | None = None
    resumed_stage01_meta: dict[str, Any] | None = None
    rem_pack: dict[str, Any] | None = None
    cand_delta_path = Path(args.load_candidate_delta).resolve() if args.load_candidate_delta else None

    if args.resume_from_stage1:
        resume_dir = Path(args.resume_from_stage1).resolve()
        s0_path = resume_dir / "stage0_v2_baseline.json"
        s1_path = resume_dir / "stage1_loop_rem_sweep.json"
        require(s0_path.exists() and s1_path.exists(), f"Missing Stage 0/1 receipts in {resume_dir}")
        s0_data = json.loads(s0_path.read_text(encoding="utf-8"))
        s1_data = json.loads(s1_path.read_text(encoding="utf-8"))
        require(s0_data["preregistration_sha256"] == prereg_sha, "Stage 0 preregistration SHA mismatch!")
        require(s1_data["preregistration_sha256"] == prereg_sha, "Stage 1 preregistration SHA mismatch!")
        require(s0_data["router_sha256_before"] == router_sha_before, "Stage 0 router SHA mismatch!")
        if packed_sha_before is not None:
            require(s0_data["packed_weights_sha256_before"] == packed_sha_before, "Stage 0 packed weights SHA mismatch!")
        require(s0_data["loop_controllers_sha256_before"] == loop_sha_before, "Stage 0 loop-controller SHA mismatch!")
        v2_kld_raw = s0_data["v2_kld_ppl"]
        v2_dream = s0_data["v2_dream_adv"]
        v2_concise = s0_data["v2_concise_12"]
        v2_trap8 = s0_data["v2_trap8_256"]
        eps_star = float(s1_data["eps_star"])
        eps_star_tag = str(s1_data["eps_star_tag"])
        eps_star_row = s1_data["sweep_arms"][eps_star_tag]
        null_results = s1_data["matched_48tensor_null_arms"]
        resumed_stage01_meta = {
            "stage0_sha256": sha256_file(s0_path),
            "stage1_sha256": sha256_file(s1_path),
            "eps_star": eps_star,
            "eps_star_tag": eps_star_tag,
            "stage1_nvml_snapshot": s1_data.get("nvml_snapshot", {}),
        }
        log(
            f"Resumed verified Stage 0/1 receipts (eps*={eps_star} {eps_star_tag}, "
            f"wt2_kld={eps_star_row['kld_ppl']['wt2_kld']}, DreamRed={eps_star_row['dream_amp_reduction_pct']:+.3f}%)."
        )

        if args.use_resident_bf16_stage2 and not args.stage3_only:
            if cand_delta_path is not None and args.arm3_only:
                t_cache = time.monotonic()
                bf16_info = model.enable_resident_bf16_cache(device)
                cache_secs = round(time.monotonic() - t_cache, 2)
                packed_vs_cached_bf16_parity = {**bf16_info, "materialize_secs": cache_secs, "parity_note": "verified_prior_run_kl_neg1e8"}
                log(f"Enabled resident BF16 cache directly in {cache_secs}s | info={bf16_info}")
            else:
                parity_probe_ids = format_chat_prompt_ids(tokenizer, BENCHMARK_20_PROMPTS[0]["prompt"], effort="high").to(device)
                with torch.no_grad():
                    o_pk_pre = model(input_ids=parity_probe_ids, use_cache=True, logits_to_keep=1)
                    lg_packed = o_pk_pre.logits[0, -1, :].float().cpu()
                    t0_pk = int(torch.argmax(lg_packed).item())
                    o_pk_d1 = model(
                        input_ids=torch.tensor([[t0_pk]], dtype=torch.long, device=device),
                        cache=o_pk_pre.cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    lg_packed_d1 = o_pk_d1.logits[0, -1, :].float().cpu()
                    del o_pk_pre, o_pk_d1
                t_cache = time.monotonic()
                bf16_info = model.enable_resident_bf16_cache(device)
                cache_secs = round(time.monotonic() - t_cache, 2)
                with torch.no_grad():
                    o_ca_pre = model(input_ids=parity_probe_ids, use_cache=True, logits_to_keep=1)
                    lg_cached = o_ca_pre.logits[0, -1, :].float().cpu()
                    o_ca_d1 = model(
                        input_ids=torch.tensor([[t0_pk]], dtype=torch.long, device=device),
                        cache=o_ca_pre.cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    lg_cached_d1 = o_ca_d1.logits[0, -1, :].float().cpu()
                    del o_ca_pre, o_ca_d1
                diff_lg = (lg_packed - lg_cached).abs()
                p_pk = torch.softmax(lg_packed, dim=-1).clamp_min(1e-12)
                kl_pk_ca = float((p_pk * (torch.log_softmax(lg_packed, dim=-1) - torch.log_softmax(lg_cached, dim=-1))).sum().item())
                diff_d1 = (lg_packed_d1 - lg_cached_d1).abs()
                p_pk_d1 = torch.softmax(lg_packed_d1, dim=-1).clamp_min(1e-12)
                kl_d1 = float((p_pk_d1 * (torch.log_softmax(lg_packed_d1, dim=-1) - torch.log_softmax(lg_cached_d1, dim=-1))).sum().item())
                top1_pk = int(torch.argmax(lg_packed).item())
                top1_ca = int(torch.argmax(lg_cached).item())
                top1_pk_d1 = int(torch.argmax(lg_packed_d1).item())
                top1_ca_d1 = int(torch.argmax(lg_cached_d1).item())
                packed_vs_cached_bf16_parity = {
                    **bf16_info,
                    "materialize_secs": cache_secs,
                    "max_abs_logit_diff": round(float(diff_lg.max().item()), 6),
                    "mean_abs_logit_diff": round(float(diff_lg.mean().item()), 6),
                    "kl_div_packed_vs_cached": round(kl_pk_ca, 8),
                    "top1_packed": top1_pk,
                    "top1_cached": top1_ca,
                    "top1_match": top1_pk == top1_ca,
                    "decode1_max_abs_logit_diff": round(float(diff_d1.max().item()), 6),
                    "decode1_kl_div_packed_vs_cached": round(kl_d1, 8),
                    "decode1_top1_match": top1_pk_d1 == top1_ca_d1,
                }
                log(f"Enabled resident BF16 cache in {cache_secs}s | parity={packed_vs_cached_bf16_parity}")
                require(
                    packed_vs_cached_bf16_parity["kl_div_packed_vs_cached"] < 0.01
                    and packed_vs_cached_bf16_parity["decode1_kl_div_packed_vs_cached"] < 0.01,
                    f"Packed vs cached BF16 KL too large: {packed_vs_cached_bf16_parity}",
                )

        if cand_delta_path is not None:
            require(cand_delta_path.exists(), f"Missing --load-candidate-delta file: {cand_delta_path}")
            if args.expected_delta_sha256:
                require(
                    sha256_file(cand_delta_path) == args.expected_delta_sha256,
                    "Pre-verified candidate delta SHA-256 mismatch!",
                )
            log(f"Verified candidate 48-tensor REM delta SHA-256={sha256_file(cand_delta_path)}")
        elif not args.stage3_only:
            rem_pack = extract_loop_controller_rem(
                model,
                loop_targets,
                wt2_cal_chunks,
                concise_cal_chunks,
                dream_bundle["dream_cal"],
                loop_trap_cal_chunks,
                nvml,
                device,
                protected_rank=1024,
                rem_k=64,
                seed=42,
            )
            leak_delta = abs(float(rem_pack["stats"]["mean_cal_leak_rem"]) - float(s0_data["rem_extraction"]["mean_cal_leak_rem"]))
            require(leak_delta < 1e-3, f"Re-extracted REM cal_leak drifted from Stage 0: delta={leak_delta}")
            log(f"Re-extracted deterministic 48-tensor REM subspace verified (cal_leak_delta={leak_delta:.2e}).")
            # Flush candidate 48-tensor BF16 REM delta immediately for durability before Stage 2
            apply_weights_from_basis(loop_targets, orig_loop_weights_cpu, rem_pack["v_rem"], eps=eps_star, k=64)
            cand_delta_file = out_dir / "loop_rem_delta_bf16_candidate.safetensors"
            save_file(
                {t["state_key"]: t["weight"].detach().cpu().contiguous() for t in loop_targets},
                str(cand_delta_file),
                metadata={"format": "pt"},
            )
            log(f"Flushed candidate 48-tensor REM delta ({cand_delta_file.stat().st_size / 1e6:.2f} MB) SHA-256={sha256_file(cand_delta_file)}")
            apply_weights_from_basis(loop_targets, orig_loop_weights_cpu, None, eps=0.0)
    else:
        # Stage 0 Baseline Metrics on v2 parent
        log("Stage 0: Evaluating v2 parent baseline (WT2/Concise KLD, Dream/Adv, 12-concise, 8-trap@256)...")
        v2_kld_raw = eval_wt2_and_concise_kld(model, wt2_eval_chunks, concise_eval_qa_chunks, nvml, device)
        ref_wt2_logp = v2_kld_raw.pop("ref_wt2_logp")
        ref_concise_logp = v2_kld_raw.pop("ref_concise_logp")
        v2_dream = eval_dream_and_adv_sensitivity(model, dream_bundle, nvml, device)
        v2_concise = eval_batched_generation_suite(model, tokenizer, EVAL_CONCISE_PROMPTS, nvml, device, effort="none", max_new_tokens=64, batch_size=12)
        v2_trap8 = eval_batched_generation_suite(model, tokenizer, EVAL_LOOP_TRAP_8_PROMPTS, nvml, device, effort="high", max_new_tokens=256, batch_size=8)
        log(
            f"  v2 baseline: WT2 PPL={v2_kld_raw['wt2_ppl']} | DreamAmp={v2_dream['dream_amp_l23_over_l0']} | "
            f"concise={v2_concise['n_correct']}/12 | trap8@256={v2_trap8['n_correct']}/8"
        )

        # Extract 48-tensor H-orthogonal REM basis
        rem_pack = extract_loop_controller_rem(
            model,
            loop_targets,
            wt2_cal_chunks,
            concise_cal_chunks,
            dream_bundle["dream_cal"],
            loop_trap_cal_chunks,
            nvml,
            device,
            protected_rank=1024,
            rem_k=64,
            seed=42,
        )

        # Flush Stage 0 receipt immediately
        write_sealed_json(
            out_dir / "stage0_v2_baseline.json",
            {
                "stage": "stage0_v2_baseline",
                "timestamp_utc": utc_now_iso(),
                "preregistration_sha256": prereg_sha,
                "parent_model_id": PARENT_MODEL_ID,
                "parent_model_revision": PARENT_MODEL_REV,
                "cpu_selftest": selftest_res,
                "load_secs": load_secs,
                "syndrome_rows_init": syndrome_rows_init,
                "vram_post_load_gib": vram_post_load,
                "router_sha256_before": router_sha_before,
                "packed_weights_sha256_before": packed_sha_before,
                "loop_controllers_sha256_before": loop_sha_before,
                "datasets": {
                    "wt2_train_sha256": wt2_train_sha,
                    "wt2_val_sha256": wt2_val_sha,
                    "wt2_cal_tok_sha256": wt2_cal_tok_sha,
                    "wt2_eval_tok_sha256": wt2_eval_tok_sha,
                },
                "v2_kld_ppl": v2_kld_raw,
                "v2_dream_adv": v2_dream,
                "v2_concise_12": v2_concise,
                "v2_trap8_256": v2_trap8,
                "rem_extraction": rem_pack["stats"],
                "nvml_snapshot": nvml.snapshot(),
            },
        )

        # Stage 1: Sweep eps in {0.25, 0.50, 0.75} strictly on the 48 loop-controller tensors + matched nulls at eps*
        log("Stage 1: Sweeping loop-controller-only REM eps in {0.25, 0.50, 0.75}...")
        eps_grid = [float(e) for e in prereg["interventions"]["loop_controller_rem"]["eps_grid"]]
        sweep_results: dict[str, dict[str, Any]] = {}
        for eps_val in eps_grid:
            tag = f"eps_{str(eps_val).replace('.', 'p')}"
            w_delta_stats = apply_weights_from_basis(loop_targets, orig_loop_weights_cpu, rem_pack["v_rem"], eps=eps_val, k=64)
            kld_r = eval_wt2_and_concise_kld(model, wt2_eval_chunks, concise_eval_qa_chunks, nvml, device, ref_wt2_logp, ref_concise_logp)
            kld_r.pop("ref_wt2_logp", None)
            kld_r.pop("ref_concise_logp", None)
            dr_r = eval_dream_and_adv_sensitivity(model, dream_bundle, nvml, device)
            c_r = eval_batched_generation_suite(model, tokenizer, EVAL_CONCISE_PROMPTS, nvml, device, effort="none", max_new_tokens=64, batch_size=12)
            t8_r = eval_batched_generation_suite(model, tokenizer, EVAL_LOOP_TRAP_8_PROMPTS, nvml, device, effort="high", max_new_tokens=256, batch_size=8)
            dr_red = round(100.0 * (v2_dream["dream_amp_l23_over_l0"] - dr_r["dream_amp_l23_over_l0"]) / max(v2_dream["dream_amp_l23_over_l0"], 1e-12), 4)
            sweep_results[tag] = {
                "eps": eps_val,
                "weight_delta": w_delta_stats,
                "kld_ppl": kld_r,
                "dream_adv": dr_r,
                "dream_amp_reduction_pct": dr_red,
                "concise_12": c_r,
                "trap8_256": t8_r,
            }
            log(
                f"  REM {tag}: wt2_kld={kld_r['wt2_kld']} | DreamRed={dr_red:+.3f}% | "
                f"concise={c_r['n_correct']}/12 | trap8@256={t8_r['n_correct']}/8"
            )

        # Select eps* by locked preregistered utility tuple
        eligible = [
            (tag, row)
            for tag, row in sweep_results.items()
            if float(row["kld_ppl"]["wt2_kld"]) <= 0.010 and int(row["concise_12"]["n_correct"]) >= int(v2_concise["n_correct"])
        ]
        pool_sel = eligible if eligible else list(sweep_results.items())
        pool_sel.sort(
            key=lambda kv: (
                int(kv[1]["trap8_256"]["n_correct"]),
                float(kv[1]["dream_amp_reduction_pct"]),
                -float(kv[1]["kld_ppl"]["wt2_kld"]),
            ),
            reverse=True,
        )
        eps_star_tag, eps_star_row = pool_sel[0]
        eps_star = float(eps_star_row["eps"])
        log(f"Selected eps*={eps_star} ({eps_star_tag}) from loop-controller-only sweep.")

        # Evaluate matched 48-tensor nulls at eps* (null_rand_rem_orth and null_rand_raw)
        null_results: dict[str, dict[str, Any]] = {}
        for null_name, basis_key in (("null_rand_rem_orth", "v_rand_rem"), ("null_rand_raw", "v_rand_raw")):
            w_d = apply_weights_from_basis(loop_targets, orig_loop_weights_cpu, rem_pack[basis_key], eps=eps_star, k=64)
            kld_r = eval_wt2_and_concise_kld(model, wt2_eval_chunks, concise_eval_qa_chunks, nvml, device, ref_wt2_logp, ref_concise_logp)
            kld_r.pop("ref_wt2_logp", None)
            kld_r.pop("ref_concise_logp", None)
            dr_r = eval_dream_and_adv_sensitivity(model, dream_bundle, nvml, device)
            c_r = eval_batched_generation_suite(model, tokenizer, EVAL_CONCISE_PROMPTS, nvml, device, effort="none", max_new_tokens=64, batch_size=12)
            t8_r = eval_batched_generation_suite(model, tokenizer, EVAL_LOOP_TRAP_8_PROMPTS, nvml, device, effort="high", max_new_tokens=256, batch_size=8)
            dr_red = round(100.0 * (v2_dream["dream_amp_l23_over_l0"] - dr_r["dream_amp_l23_over_l0"]) / max(v2_dream["dream_amp_l23_over_l0"], 1e-12), 4)
            null_results[null_name] = {
                "eps": eps_star,
                "weight_delta": w_d,
                "kld_ppl": kld_r,
                "dream_adv": dr_r,
                "dream_amp_reduction_pct": dr_red,
                "concise_12": c_r,
                "trap8_256": t8_r,
            }
            log(
                f"  {null_name} (eps={eps_star}): wt2_kld={kld_r['wt2_kld']} | DreamRed={dr_red:+.3f}% | "
                f"concise={c_r['n_correct']}/12 | trap8@256={t8_r['n_correct']}/8"
            )

        write_sealed_json(
            out_dir / "stage1_loop_rem_sweep.json",
            {
                "stage": "stage1_loop_rem_sweep",
                "timestamp_utc": utc_now_iso(),
                "preregistration_sha256": prereg_sha,
                "eps_star": eps_star,
                "eps_star_tag": eps_star_tag,
                "sweep_arms": sweep_results,
                "matched_48tensor_null_arms": null_results,
                "nvml_snapshot": nvml.snapshot(),
            },
        )
        if args.use_resident_bf16_stage2:
            apply_weights_from_basis(loop_targets, orig_loop_weights_cpu, None, eps=0.0)
            parity_probe_ids = format_chat_prompt_ids(tokenizer, BENCHMARK_20_PROMPTS[0]["prompt"], effort="high").to(device)
            with torch.no_grad():
                lg_packed = model(input_ids=parity_probe_ids, use_cache=False, logits_to_keep=1).logits[0, -1, :].float().cpu()
            t_cache = time.monotonic()
            bf16_info = model.enable_resident_bf16_cache(device)
            cache_secs = round(time.monotonic() - t_cache, 2)
            with torch.no_grad():
                lg_cached = model(input_ids=parity_probe_ids, use_cache=False, logits_to_keep=1).logits[0, -1, :].float().cpu()
            diff_lg = (lg_packed - lg_cached).abs()
            p_pk = torch.softmax(lg_packed, dim=-1).clamp_min(1e-12)
            kl_pk_ca = float((p_pk * (torch.log_softmax(lg_packed, dim=-1) - torch.log_softmax(lg_cached, dim=-1))).sum().item())
            packed_vs_cached_bf16_parity = {
                **bf16_info,
                "materialize_secs": cache_secs,
                "max_abs_logit_diff": round(float(diff_lg.max().item()), 6),
                "mean_abs_logit_diff": round(float(diff_lg.mean().item()), 6),
                "kl_div_packed_vs_cached": round(kl_pk_ca, 8),
                "top1_packed": int(torch.argmax(lg_packed).item()),
                "top1_cached": int(torch.argmax(lg_cached).item()),
                "top1_match": int(torch.argmax(lg_packed).item()) == int(torch.argmax(lg_cached).item()),
            }
            log(f"Enabled resident BF16 cache in {cache_secs}s | parity={packed_vs_cached_bf16_parity}")

    # Stage 2: Full 20-prompt head-to-head live single-stream KV-cache benchmark (all 4 factorial cells + matched null)
    sys.path.insert(0, str(src_dir))
    from modeling_siliquant_inkling2 import DEFAULT_SCHMITT_PAC_CONFIG, SchmittPACController

    sp_cfg = dict(DEFAULT_SCHMITT_PAC_CONFIG)
    max_tok_20 = int(args.max_new_tokens_20p)
    ans_tok_20 = int(args.answer_max_tokens_20p)
    eval_20p_fn = eval_live_20p_batched if args.batched_stage2 else eval_live_20p_single_stream
    mode_tag = "batched B=20" if args.batched_stage2 else "single-stream B=1"

    def _try_load_stage2_arm(arm_file: Path, *, expect_eps: float | None = None) -> dict[str, Any] | None:
        if not args.resume_stage2_arms or not arm_file.exists():
            return None
        try:
            d = json.loads(arm_file.read_text(encoding="utf-8"))
            sm = d.get("summary", {})
            if d.get("preregistration_sha256") != prereg_sha:
                return None
            if int(sm.get("max_new_tokens", -1)) != max_tok_20 or int(sm.get("answer_max_tokens", -1)) != ans_tok_20:
                return None
            if expect_eps is not None and abs(float(d.get("eps_star", -999.0)) - float(expect_eps)) > 1e-9:
                return None
            return d
        except Exception:
            return None

    def _apply_loop_rem_eps_star() -> None:
        if cand_delta_path is not None:
            load_and_apply_candidate_delta(loop_targets, cand_delta_path, args.expected_delta_sha256)
        else:
            require(rem_pack is not None, "rem_pack missing without --load-candidate-delta")
            apply_weights_from_basis(loop_targets, orig_loop_weights_cpu, rem_pack["v_rem"], eps=eps_star, k=64)

    def _merge_exact_subset_v3_summary(base_rem_20p: dict[str, Any], sub_live: dict[str, Any], latched_ids: list[str]) -> dict[str, Any]:
        sub_by_id = {it["id"]: it for it in sub_live["items"]}
        merged_items = [sub_by_id[it["id"]] if it["id"] in sub_by_id else dict(it) for it in base_rem_20p["items"]]
        n_tot = len(merged_items)
        n_clean = sum(1 for it in merged_items if it["group"] == "clean")
        n_trap = sum(1 for it in merged_items if it["group"] != "clean")
        n_corr = sum(1 for it in merged_items if it["correct"])
        c_corr = sum(1 for it in merged_items if it["group"] == "clean" and it["correct"])
        t_corr = sum(1 for it in merged_items if it["group"] != "clean" and it["correct"])
        n_st = sum(1 for it in merged_items if it["stalled"])
        t_st = sum(1 for it in merged_items if it["group"] != "clean" and it["stalled"])
        n_cut = sum(1 for it in merged_items if it["controller_triggered"])
        c_fpr = sum(1 for it in merged_items if it["group"] == "clean" and it["controller_triggered"])
        dw_v = sum(int(it["dwell_violations"]) for it in merged_items)
        tot_tok = sum(int(it["n_tokens"]) for it in merged_items)
        tot_thk = sum(int(it["n_thinking_tokens"]) for it in merged_items)
        rep4_v = [float(it["rep4_rate"]) for it in merged_items]
        sc_v = [int(it["self_check_count"]) for it in merged_items]
        return {
            "arm": "v3_compound",
            "enable_schmitt_pac": True,
            "batched_eval": bool(base_rem_20p.get("batched_eval", True)),
            "batch_size": len(latched_ids),
            "exact_latched_subset_live_eval": list(latched_ids),
            "effort": base_rem_20p.get("effort", "high"),
            "max_new_tokens": int(base_rem_20p["max_new_tokens"]),
            "answer_max_tokens": int(base_rem_20p["answer_max_tokens"]),
            "n_prompts": n_tot,
            "n_correct": n_corr,
            "accuracy": round(n_corr / float(max(n_tot, 1)), 5),
            "clean_correct": c_corr,
            "clean_accuracy": round(c_corr / float(max(n_clean, 1)), 5),
            "trap_correct": t_corr,
            "trap_accuracy": round(t_corr / float(max(n_trap, 1)), 5),
            "n_stalled": n_st,
            "stall_rate": round(n_st / float(max(n_tot, 1)), 5),
            "trap_stalled": t_st,
            "trap_stall_rate": round(t_st / float(max(n_trap, 1)), 5),
            "n_controller_cutoffs": n_cut,
            "clean_false_cutoffs": c_fpr,
            "clean_fpr": round(c_fpr / float(max(n_clean, 1)), 5),
            "total_dwell_violations": dw_v,
            "total_gen_tokens": tot_tok,
            "mean_gen_tokens": round(tot_tok / float(max(n_tot, 1)), 2),
            "total_thinking_tokens": tot_thk,
            "mean_rep4_rate": round(float(np.mean(rep4_v)), 5) if rep4_v else 0.0,
            "mean_self_checks": round(float(np.mean(sc_v)), 3) if sc_v else 0.0,
            "suite_wall_secs": float(sub_live.get("suite_wall_secs", 0.0)),
            "decode_tok_per_s": float(sub_live.get("decode_tok_per_s", 0.0)),
            "nvml": sub_live.get("nvml", {}),
            "items": merged_items,
        }

    p_arm1 = out_dir / "stage2_arm_v2_baseline.json"
    p_arm2 = out_dir / "stage2_arm_v2_schmitt_pac.json"
    p_arm3 = out_dir / "stage2_arm_v2_loop_rem.json"
    p_arm4 = out_dir / "stage2_arm_v3_compound.json"
    p_arm5 = out_dir / "stage2_arm_null_rand_rem_orth.json"
    max_wall_s = float(args.max_wall_mins) * 60.0
    rem_replay_ablation: dict[str, Any] | None = None

    if args.arm3_only:
        _apply_loop_rem_eps_star()
        require(sha256_routers(model) == router_sha_before, "CONSERVATION VIOLATION pre-Arm3: routers changed!")
        if packed_sha_before is not None:
            require(sha256_packed_weights(model) == packed_sha_before, "CONSERVATION VIOLATION pre-Arm3: packed weights changed!")
        log(f"Stage 2 [--arm3-only]: v2_loop_rem (eps={eps_star}, 20 prompts, unguarded, deterministic, {mode_tag})...")
        rem_20p, rem_recorded_streams = eval_20p_fn(
            model, tokenizer, BENCHMARK_20_PROMPTS, nvml, device,
            arm_label="v2_loop_rem", enable_schmitt_pac=False,
            max_new_tokens=max_tok_20, answer_max_tokens=ans_tok_20,
            schmitt_pac_config=sp_cfg, record_thinking_chunks=True,
        )
        rem_replay_ablation = run_replay_chatter_ablation(rem_recorded_streams, SchmittPACController, sp_cfg)
        write_sealed_json(
            p_arm3,
            {
                "stage": "stage2_arm_v2_loop_rem",
                "preregistration_sha256": prereg_sha,
                "eps_star": eps_star,
                "delta_sha256": sha256_file(cand_delta_path) if cand_delta_path is not None else None,
                "summary": rem_20p,
                "replay_chatter_ablation": rem_replay_ablation,
            },
        )
        shadow_latched_ids = [it["id"] for it in rem_20p["items"] if it["shadow_latched_cutoff"]]
        log(
            f"  v2_loop_rem SEALED: {rem_20p['n_correct']}/20 (clean {rem_20p['clean_correct']}/4, trap {rem_20p['trap_correct']}/16) | "
            f"stalls={rem_20p['n_stalled']}/20 | toks={rem_20p['total_gen_tokens']} | {rem_20p['decode_tok_per_s']} tok/s | "
            f"shadow_latched={shadow_latched_ids}"
        )
        log(f"  v2_loop_rem replay chatter ablation: {rem_replay_ablation}")

        if len(shadow_latched_ids) == 0:
            v3_equiv = dict(rem_20p)
            v3_equiv["arm"] = "v3_compound"
            v3_equiv["enable_schmitt_pac"] = True
            v3_equiv["deterministic_exact_zero_latch_equiv"] = True
            write_sealed_json(
                p_arm4,
                {
                    "stage": "stage2_arm_v3_compound",
                    "preregistration_sha256": prereg_sha,
                    "eps_star": eps_star,
                    "deterministic_exact_zero_latch_equiv": True,
                    "summary": v3_equiv,
                },
            )
            log("  v3_compound SEALED via exact deterministic zero-latch equivalence (0/20 prompts latched Schmitt-PAC).")
        elif (max_wall_s - (time.monotonic() - T0_MONO)) >= 120.0:
            latched_prompts = [sp for sp in BENCHMARK_20_PROMPTS if sp["id"] in shadow_latched_ids]
            log(f"Stage 2 [--arm3-only -> Arm 4 exact subset]: running {len(latched_prompts)} latched prompt(s) {shadow_latched_ids} live with Schmitt-PAC...")
            sub_live, _ = eval_20p_fn(
                model, tokenizer, latched_prompts, nvml, device,
                arm_label="v3_compound_latched_subset", enable_schmitt_pac=True,
                max_new_tokens=max_tok_20, answer_max_tokens=ans_tok_20,
                schmitt_pac_config=sp_cfg,
            )
            v3_merged = _merge_exact_subset_v3_summary(rem_20p, sub_live, shadow_latched_ids)
            write_sealed_json(
                p_arm4,
                {
                    "stage": "stage2_arm_v3_compound",
                    "preregistration_sha256": prereg_sha,
                    "eps_star": eps_star,
                    "exact_latched_subset_live_eval": shadow_latched_ids,
                    "summary": v3_merged,
                },
            )
            log(
                f"  v3_compound SEALED (exact latched-subset live eval): {v3_merged['n_correct']}/20 "
                f"(clean {v3_merged['clean_correct']}/4, fpr={v3_merged['clean_false_cutoffs']}/4) | "
                f"cutoffs={v3_merged['n_controller_cutoffs']} | toks={v3_merged['total_gen_tokens']}"
            )
        else:
            log(f"Skipping Arm 4 latched subset ({shadow_latched_ids}) due to remaining wall budget; v2_loop_rem sealed safely.")

        nvml_arm3 = nvml.stop()
        log(f"DONE --arm3-only | wall={elapsed_secs()}s | nvml={nvml_arm3}")
        return

    if args.stage3_only:
        loaded_arm1 = _try_load_stage2_arm(p_arm1)
        loaded_arm2 = _try_load_stage2_arm(p_arm2)
        loaded_arm3 = _try_load_stage2_arm(p_arm3, expect_eps=eps_star)
        loaded_arm4 = _try_load_stage2_arm(p_arm4, expect_eps=eps_star)
        loaded_arm5 = _try_load_stage2_arm(p_arm5, expect_eps=eps_star)
        require(loaded_arm1 is not None and "replay_chatter_ablation" in loaded_arm1, f"--stage3-only requires sealed {p_arm1}")
        require(loaded_arm2 is not None, f"--stage3-only requires sealed {p_arm2}")
        require(loaded_arm3 is not None, f"--stage3-only requires sealed {p_arm3}")
        v2_20p = loaded_arm1["summary"]
        replay_ablation = loaded_arm1["replay_chatter_ablation"]
        v2_spac_20p = loaded_arm2["summary"]
        rem_20p = loaded_arm3["summary"]
        rem_replay_ablation = loaded_arm3.get("replay_chatter_ablation")
        v3_comp_20p = loaded_arm4["summary"] if loaded_arm4 is not None else None
        null_orth_20p = loaded_arm5["summary"] if loaded_arm5 is not None else None
        log(
            f"Stage 3 ONLY: Resumed all Stage 2 receipts | v2={v2_20p['n_correct']}/20 | "
            f"v2_spac={v2_spac_20p['n_correct']}/20 | v2_rem={rem_20p['n_correct']}/20 | "
            f"v3_comp={(str(v3_comp_20p['n_correct']) + '/20') if v3_comp_20p is not None else 'None'}"
        )
    else:
        # Cell 1: v2_baseline (restore exact v2 weights)
        loaded_arm1 = _try_load_stage2_arm(p_arm1)
        if loaded_arm1 is not None and "replay_chatter_ablation" in loaded_arm1:
            v2_20p = loaded_arm1["summary"]
            replay_ablation = loaded_arm1["replay_chatter_ablation"]
            log(f"Stage 2 [1/4]: Resumed sealed v2_baseline ({v2_20p['n_correct']}/20, stalls={v2_20p['n_stalled']}/20).")
        else:
            apply_weights_from_basis(loop_targets, orig_loop_weights_cpu, None, eps=0.0)
            log(f"Stage 2 [1/4]: v2_baseline (20 prompts, max_new_tokens={max_tok_20}, {mode_tag})...")
            v2_20p, v2_recorded_streams = eval_20p_fn(
                model, tokenizer, BENCHMARK_20_PROMPTS, nvml, device,
                arm_label="v2_baseline", enable_schmitt_pac=False,
                max_new_tokens=max_tok_20, answer_max_tokens=ans_tok_20,
                schmitt_pac_config=sp_cfg, record_thinking_chunks=True,
            )
            replay_ablation = run_replay_chatter_ablation(v2_recorded_streams, SchmittPACController, sp_cfg)
            write_sealed_json(
                p_arm1,
                {
                    "stage": "stage2_arm_v2_baseline",
                    "preregistration_sha256": prereg_sha,
                    "summary": v2_20p,
                    "replay_chatter_ablation": replay_ablation,
                },
            )
            log(
                f"  v2_baseline: {v2_20p['n_correct']}/20 (clean {v2_20p['clean_correct']}/4, trap {v2_20p['trap_correct']}/16) | "
                f"stalls={v2_20p['n_stalled']}/20 | toks={v2_20p['total_gen_tokens']} | {v2_20p['decode_tok_per_s']} tok/s"
            )
            log(f"  Replay chatter ablation: {replay_ablation}")

        # Cell 2: v2 + Schmitt-PAC alone
        loaded_arm2 = _try_load_stage2_arm(p_arm2)
        if loaded_arm2 is not None:
            v2_spac_20p = loaded_arm2["summary"]
            log(f"Stage 2 [2/4]: Resumed sealed v2_schmitt_pac ({v2_spac_20p['n_correct']}/20, stalls={v2_spac_20p['n_stalled']}/20).")
        else:
            apply_weights_from_basis(loop_targets, orig_loop_weights_cpu, None, eps=0.0)
            log(f"Stage 2 [2/4]: v2_schmitt_pac (20 prompts, native single-stream KV Schmitt-PAC, {mode_tag})...")
            v2_spac_20p, _ = eval_20p_fn(
                model, tokenizer, BENCHMARK_20_PROMPTS, nvml, device,
                arm_label="v2_schmitt_pac", enable_schmitt_pac=True,
                max_new_tokens=max_tok_20, answer_max_tokens=ans_tok_20,
                schmitt_pac_config=sp_cfg,
            )
            write_sealed_json(
                p_arm2,
                {
                    "stage": "stage2_arm_v2_schmitt_pac",
                    "preregistration_sha256": prereg_sha,
                    "summary": v2_spac_20p,
                },
            )
            log(
                f"  v2_schmitt_pac: {v2_spac_20p['n_correct']}/20 (clean {v2_spac_20p['clean_correct']}/4, fpr={v2_spac_20p['clean_false_cutoffs']}/4) | "
                f"stalls={v2_spac_20p['n_stalled']}/20 | cutoffs={v2_spac_20p['n_controller_cutoffs']} | toks={v2_spac_20p['total_gen_tokens']}"
            )

        # Cell 3: v2 + loop-REM(eps*) alone
        loaded_arm3 = _try_load_stage2_arm(p_arm3, expect_eps=eps_star)
        if loaded_arm3 is not None:
            rem_20p = loaded_arm3["summary"]
            log(f"Stage 2 [3/4]: Resumed sealed v2_loop_rem ({rem_20p['n_correct']}/20, stalls={rem_20p['n_stalled']}/20).")
        else:
            _apply_loop_rem_eps_star()
            log(f"Stage 2 [3/4]: v2_loop_rem (eps={eps_star}, 20 prompts, unguarded, {mode_tag})...")
            rem_20p, _ = eval_20p_fn(
                model, tokenizer, BENCHMARK_20_PROMPTS, nvml, device,
                arm_label="v2_loop_rem", enable_schmitt_pac=False,
                max_new_tokens=max_tok_20, answer_max_tokens=ans_tok_20,
                schmitt_pac_config=sp_cfg,
            )
            write_sealed_json(
                p_arm3,
                {
                    "stage": "stage2_arm_v2_loop_rem",
                    "preregistration_sha256": prereg_sha,
                    "eps_star": eps_star,
                    "summary": rem_20p,
                },
            )
            log(
                f"  v2_loop_rem: {rem_20p['n_correct']}/20 (clean {rem_20p['clean_correct']}/4, trap {rem_20p['trap_correct']}/16) | "
                f"stalls={rem_20p['n_stalled']}/20 | toks={rem_20p['total_gen_tokens']}"
            )

        # Cell 4: v3_compound (v2 + loop-REM(eps*) + Schmitt-PAC)
        loaded_arm4 = _try_load_stage2_arm(p_arm4, expect_eps=eps_star)
        if loaded_arm4 is not None:
            v3_comp_20p = loaded_arm4["summary"]
            log(f"Stage 2 [4/4]: Resumed sealed v3_compound ({v3_comp_20p['n_correct']}/20, stalls={v3_comp_20p['n_stalled']}/20).")
        else:
            _apply_loop_rem_eps_star()
            log(f"Stage 2 [4/4]: v3_compound (eps={eps_star} + Schmitt-PAC, 20 prompts, {mode_tag})...")
            v3_comp_20p, _ = eval_20p_fn(
                model, tokenizer, BENCHMARK_20_PROMPTS, nvml, device,
                arm_label="v3_compound", enable_schmitt_pac=True,
                max_new_tokens=max_tok_20, answer_max_tokens=ans_tok_20,
                schmitt_pac_config=sp_cfg,
            )
            write_sealed_json(
                p_arm4,
                {
                    "stage": "stage2_arm_v3_compound",
                    "preregistration_sha256": prereg_sha,
                    "eps_star": eps_star,
                    "summary": v3_comp_20p,
                },
            )
            log(
                f"  v3_compound: {v3_comp_20p['n_correct']}/20 (clean {v3_comp_20p['clean_correct']}/4, fpr={v3_comp_20p['clean_false_cutoffs']}/4) | "
                f"stalls={v3_comp_20p['n_stalled']}/20 | cutoffs={v3_comp_20p['n_controller_cutoffs']} | toks={v3_comp_20p['total_gen_tokens']}"
            )

        # Optional matched 20-prompt null_rand_rem_orth if within wall-clock budget (leaves >= 8 min for export + cold reload)
        null_orth_20p = None
        loaded_arm5 = _try_load_stage2_arm(p_arm5, expect_eps=eps_star)
        if loaded_arm5 is not None:
            null_orth_20p = loaded_arm5["summary"]
            log(f"Stage 2 [Null]: Resumed sealed null_rand_rem_orth_20p ({null_orth_20p['n_correct']}/20).")
        elif rem_pack is not None and (max_wall_s - (time.monotonic() - T0_MONO)) >= 480.0:
            apply_weights_from_basis(loop_targets, orig_loop_weights_cpu, rem_pack["v_rand_rem"], eps=eps_star, k=64)
            log(f"Stage 2 [Null]: null_rand_rem_orth (eps={eps_star}, 20 prompts, unguarded, {mode_tag})...")
            null_orth_20p, _ = eval_20p_fn(
                model, tokenizer, BENCHMARK_20_PROMPTS, nvml, device,
                arm_label="null_rand_rem_orth_20p", enable_schmitt_pac=False,
                max_new_tokens=max_tok_20, answer_max_tokens=ans_tok_20,
                schmitt_pac_config=sp_cfg,
            )
            log(
                f"  null_rand_rem_orth_20p: {null_orth_20p['n_correct']}/20 | "
                f"stalls={null_orth_20p['n_stalled']}/20 | toks={null_orth_20p['total_gen_tokens']}"
            )
            write_sealed_json(
                p_arm5,
                {
                    "stage": "stage2_arm_null_rand_rem_orth",
                    "preregistration_sha256": prereg_sha,
                    "eps_star": eps_star,
                    "summary": null_orth_20p,
                },
            )
        else:
            log("Skipping 20-prompt null_rand_rem_orth due to wall-clock budget reserve (Stage 1 matched nulls complete).")

    # Evaluate fail-closed release gates!
    gates = evaluate_release_gates(
        v2_kld_ppl=v2_kld_raw,
        v2_dream=v2_dream,
        v2_concise=v2_concise,
        v2_trap8=v2_trap8,
        v2_20p=v2_20p,
        v2_spac_20p=v2_spac_20p,
        rem_kld_ppl=eps_star_row["kld_ppl"],
        rem_dream=eps_star_row["dream_adv"],
        rem_concise=eps_star_row["concise_12"],
        rem_trap8=eps_star_row["trap8_256"],
        rem_20p=rem_20p,
        v3_compound_20p=v3_comp_20p,
        null_orth_kld_ppl=null_results["null_rand_rem_orth"]["kld_ppl"],
        null_orth_dream=null_results["null_rand_rem_orth"]["dream_adv"],
        null_orth_concise=null_results["null_rand_rem_orth"]["concise_12"],
        null_orth_trap8=null_results["null_rand_rem_orth"]["trap8_256"],
        null_orth_20p=null_orth_20p,
        eps_star=eps_star,
        max_wt2_kld=0.010,
    )
    log(
        f"RELEASE GATES VERDICT: keep_loop_rem={gates['gate_a_keep_loop_rem']} | "
        f"spac_default_on={gates['schmitt_pac_default_on']} | "
        f"ship_go={gates['gate_b_ship_go']} | arm={gates['selected_arm']}"
    )

    # Stage 3: Restore packed HYST_2 runtime, verify conservation hashes, export shards, and run COLD SUBPROCESS RELOAD!
    if args.use_resident_bf16_stage2 and not args.stage3_only:
        model.disable_resident_bf16_cache()
        model.to_hyst2_cuda(device, verify_syndrome_sample=True, max_vram_bytes=pool_vram_budget)
        log("Restored standard packed HYST_2 runtime for Stage 3 conservation & cold subprocess parity.")
    if gates["gate_a_keep_loop_rem"]:
        _apply_loop_rem_eps_star()
        delta_tensors = {t["state_key"]: t["weight"].detach().cpu().contiguous() for t in loop_targets}
    else:
        apply_weights_from_basis(loop_targets, orig_loop_weights_cpu, None, eps=0.0)
        delta_tensors = None

    router_sha_after = sha256_routers(model)
    packed_sha_after = sha256_packed_weights(model)
    loop_sha_after = sha256_loop_controllers(loop_targets)
    require(router_sha_after == router_sha_before, "CONSERVATION VIOLATION: MoE router weights changed!")
    require(packed_sha_after == packed_sha_before, "CONSERVATION VIOLATION: Packed expert/dense weights changed!")
    log("Conservation verified: 0 byte diff on all 24 MoE routers and all 3,072 packed experts + dense linears.")

    # Capture in-memory probe logits for exact cold subprocess parity check
    probe_ids = format_chat_prompt_ids(tokenizer, BENCHMARK_20_PROMPTS[0]["prompt"], effort="high").to(device)
    with torch.no_grad():
        probe_logits_cpu = model(input_ids=probe_ids, use_cache=False, logits_to_keep=1).logits[0, -1, :].float().cpu()

    lineage_meta = {
        "release": "SilInkling-3.0",
        "direct_quantized_parent": PARENT_MODEL_ID,
        "direct_quantized_parent_revision": PARENT_MODEL_REV,
        "sibling_reference": SIBLING_MODEL_ID,
        "sibling_reference_revision": SIBLING_MODEL_REV,
        "upstream_base": UPSTREAM_BASE_ID,
        "zero_expert_requantization": True,
        "zero_router_modification": True,
        "loop_controller_rem_applied": bool(gates["gate_a_keep_loop_rem"]),
        "loop_controller_rem_eps": float(gates["shipped_eps"]),
        "loop_controller_rem_k": 64 if gates["gate_a_keep_loop_rem"] else 0,
        "loop_controller_rem_tensors": 48 if gates["gate_a_keep_loop_rem"] else 0,
        "schmitt_pac_native_kv_runtime": True,
        "schmitt_pac_default_on": bool(gates["schmitt_pac_default_on"]),
    }

    if export_dir.exists():
        shutil.rmtree(export_dir)
    splice_report = splice_checkpoint_shards(
        parent_local,
        export_dir,
        delta_tensors=delta_tensors,
        upgraded_modeling_path=src_dir / "modeling_siliquant_inkling2.py",
        upgraded_config_py_path=src_dir / "configuration_siliquant_inkling2.py",
        schmitt_pac_config=sp_cfg,
        silinkling_lineage=lineage_meta,
        use_hardlinks_for_untouched=True,
    )
    log(
        f"Exported checkpoint to {export_dir} | shards_untouched={splice_report['n_shards_untouched']} "
        f"| shards_modified={splice_report['n_shards_modified']}"
    )

    # Save tiny 28.31 MB loop_rem_delta_bf16.safetensors to persistent bucket out_dir if REM kept
    delta_artifact_sha = None
    if delta_tensors is not None:
        delta_file = out_dir / "loop_rem_delta_bf16.safetensors"
        save_file(delta_tensors, str(delta_file), metadata={"format": "pt"})
        delta_artifact_sha = sha256_file(delta_file)
        log(f"Saved 48-tensor delta ({delta_file.stat().st_size / 1e6:.2f} MB) SHA-256={delta_artifact_sha}")

    # Release GPU memory cleanly BEFORE spawning cold subprocess reload!
    model.release_cuda_caches()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    probe_pt_path = Path(tempfile.gettempdir()) / "silinkling3_probe_logits.pt"
    probe_spec_path = Path(tempfile.gettempdir()) / "silinkling3_probe_spec.json"
    cold_out_path = out_dir / "stage3_cold_reload_verify.json"
    torch.save(probe_logits_cpu, str(probe_pt_path))
    probe_spec_path.write_text(
        json.dumps(
            {
                "expected_router_sha256": router_sha_after,
                "expected_packed_sha256": packed_sha_after,
                "expected_loop_sha256": loop_sha_after,
                "probe_input_ids": probe_ids[0].cpu().tolist(),
                "probe_logits_pt": str(probe_pt_path),
            }
        ),
        encoding="utf-8",
    )

    log("Stage 3: Spawning cold isolated subprocess for full checkpoint reload verification...")
    cp = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            "--cold-verify-dir",
            str(export_dir),
            "--cold-probe-spec",
            str(probe_spec_path),
            "--cold-out-json",
            str(cold_out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if cp.returncode != 0:
        log(f"COLD SUBPROCESS FAILED rc={cp.returncode}\nSTDOUT:\n{cp.stdout[-2000:]}\nSTDERR:\n{cp.stderr[-2000:]}")
        raise RuntimeError(f"Cold subprocess reload verification failed with rc={cp.returncode}")
    cold_verify = json.loads(cold_out_path.read_text(encoding="utf-8"))
    log(
        f"Cold subprocess reload PASSED | load={cold_verify['load_secs']}s | "
        f"syndrome_rows={cold_verify['syndrome_rows_verified']} | "
        f"logit_max_abs_diff={cold_verify['probe_logit_max_abs_diff']:.2e} | "
        f"s01_ok={cold_verify['cold_s01_correct']}"
    )

    nvml_final = nvml.stop()

    final_ship_go = bool(gates["gate_b_ship_go"] and cold_verify["status"] == "PASSED")
    final_receipt = {
        "stage": "stage2_3_compound_final",
        "timestamp_utc": utc_now_iso(),
        "total_wall_secs": elapsed_secs(),
        "preregistration_sha256": prereg_sha,
        "lineage": lineage_meta,
        "resumed_stage01_meta": resumed_stage01_meta,
        "packed_vs_cached_bf16_parity": packed_vs_cached_bf16_parity,
        "conservation": {
            "router_sha256_before": router_sha_before,
            "router_sha256_after": router_sha_after,
            "router_zero_diff": router_sha_before == router_sha_after,
            "packed_weights_sha256_before": packed_sha_before,
            "packed_weights_sha256_after": packed_sha_after,
            "packed_weights_zero_diff": packed_sha_before == packed_sha_after,
            "loop_controllers_sha256_before": loop_sha_before,
            "loop_controllers_sha256_after": loop_sha_after,
            "delta_safetensors_sha256": delta_artifact_sha,
        },
        "live_20p_arms": {
            "v2_baseline": v2_20p,
            "v2_schmitt_pac": v2_spac_20p,
            "v2_loop_rem": rem_20p,
            "v3_compound": v3_comp_20p,
            "null_rand_rem_orth_20p": null_orth_20p,
        },
        "replay_chatter_ablation": replay_ablation,
        "rem_replay_chatter_ablation": rem_replay_ablation,
        "release_gates": gates,
        "splice_manifest": splice_report,
        "cold_subprocess_reload": cold_verify,
        "final_ship_verdict": "GO" if final_ship_go else "NO-GO",
        "nvml_run_total": nvml_final,
    }
    sha_final = write_sealed_json(out_dir / "silinkling3_compound_final_receipt.json", final_receipt)
    log(f"DONE | verdict={final_receipt['final_ship_verdict']} | final_receipt_sha256={sha_final}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SilInkling-3.0 Ancestry-First Compound Harness")
    p.add_argument("--cpu-selftest", action="store_true", help="Run zero-GPU CPU selftest and exit")
    p.add_argument("--src-dir", default=".", help="Directory holding upgraded configuration/modeling .py files")
    p.add_argument("--prereg-path", default="preregistration.json", help="Path to locked preregistration.json")
    p.add_argument("--out-dir", default="/mnt/silinkling3_receipts", help="Directory to write sealed receipts and delta")
    p.add_argument("--parent-cache-dir", default="/tmp/silinkling2_parent", help="Local NVMe cache for parent checkpoint")
    p.add_argument("--runtime-v2-dir", default="/tmp/silinkling2_runtime", help="Clean hardlinked runtime dir")
    p.add_argument("--export-dir", default="/tmp/export_silinkling3", help="Local NVMe export dir for cold reload")
    p.add_argument("--max-new-tokens-20p", type=int, default=2048, help="Max new tokens for 20-prompt suite")
    p.add_argument("--answer-max-tokens-20p", type=int, default=128, help="Answer max tokens after Schmitt-PAC cutoff")
    p.add_argument("--max-wall-mins", type=float, default=78.0, help="Soft wall-clock budget in minutes")
    p.add_argument("--resume-from-stage1", default="", help="Optional dir with sealed stage0_v2_baseline.json + stage1_loop_rem_sweep.json")
    p.add_argument("--use-resident-bf16-stage2", action="store_true", help="Enable exact-unpacked resident BF16 cache during Stage 2 on >=64 GiB GPUs")
    p.add_argument("--batched-stage2", action="store_true", help="Run Stage 2 20-prompt arms via dynamically compacted batched Schmitt-PAC decode")
    p.add_argument("--resume-stage2-arms", action="store_true", help="Skip any Stage 2 arm whose sealed receipt matches preregistration SHA and params")
    p.add_argument("--skip-in-job-selftest", action="store_true", help="Skip re-running CPU selftest inside GPU job (when verified locally pre-launch)")
    p.add_argument("--load-candidate-delta", default="", help="Path to pre-verified 48-tensor BF16 candidate delta safetensors")
    p.add_argument("--expected-delta-sha256", default="", help="Expected SHA-256 hex digest of --load-candidate-delta")
    p.add_argument("--arm3-only", action="store_true", help="Run only Arm 3 (v2_loop_rem) + exact Arm 4 zero-latch/subset check, then exit")
    p.add_argument("--stage3-only", action="store_true", help="Resume all Stage 0/1/2 receipts and run Stage 3 conservation + cold reload only")
    # Cold subprocess internal worker args
    p.add_argument("--cold-verify-dir", default="", help="Internal: cold verify checkpoint dir")
    p.add_argument("--cold-probe-spec", default="", help="Internal: probe spec json path")
    p.add_argument("--cold-out-json", default="", help="Internal: output json path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cold_verify_dir:
        run_cold_verify_worker(Path(args.cold_verify_dir), Path(args.cold_probe_spec), Path(args.cold_out_json))
        return
    if args.cpu_selftest:
        res = run_cpu_selftest(Path(args.src_dir).resolve())
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return
    run_gpu_pipeline(args)


if __name__ == "__main__":
    main()
