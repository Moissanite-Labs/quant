#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Scaled Nebius Token Factory Trace Synthesizer for Dory 2.0 4B Stage-1B Option B+.

Hard Guardrails:
  - Reads NEBIUS_API_KEY from the environment for live requests
    (utf-8-sig). NEVER prints, logs, echoes, or writes any key material.
  - Atomic SQLite spend ledger (BEGIN IMMEDIATE, synchronous=FULL) debits worst-case
    reservation BEFORE every single API dispatch and reconciles returned prompt/completion
    usage on HTTP 200. Fail-closed on errors; ZERO silent retries.
  - Hard ceiling strictly <= $2.00 (20_000_000 units of $0.0000001 at verified
    Recorded provider pricing: $0.10/1M input, $0.30/1M output).
  - Generates rich, diverse, machine-verified traces across 6 balanced domains:
      math, code (Python/C/C++/CUDA), ifbench, tool (JSON typed), long (2K-7.6K), prose (raw).
  - Zero bare asserts; 3x -I clean; zero host-path literals.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import threading
import time
from typing import Any

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stage1b_inputs import SNAPSHOT as DEFAULT_BASE, STAGE1A_DIR, TEACHER_MODEL as MODEL
DOMAINS = ("math", "code", "ifbench", "tool", "long", "prose")

# Integer units of $0.0000001 ($0.10/1M in = 1 unit/tok, $0.30/1M out = 3 units/tok)
HARD_CAP_UNITS = 20_000_000  # $2.0000000 absolute non-negotiable ceiling
MAX_IN_ENVELOPE = 12288
MAX_OUT_DEFAULT = 640


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# Atomic SQLite Spend Ledger (Fail-Closed, Thread-Safe, Zero Silent Retries)
# ---------------------------------------------------------------------------
class SpendLedger:
    def __init__(self, db_path: str | Path, cap_units: int) -> None:
        require(0 < cap_units <= HARD_CAP_UNITS, f"cap_units {cap_units} exceeds $2.00 hard ceiling")
        self.cap_units = int(cap_units)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(db_path), isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT NOT NULL,
                seed INTEGER NOT NULL,
                reserved_units INTEGER NOT NULL,
                charge_units INTEGER NOT NULL,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                status TEXT NOT NULL,
                ts REAL NOT NULL
            )
            """
        )

    def reserve(self, domain: str, seed: int, est_in: int, max_out: int) -> int:
        est_in_c = min(max(int(est_in), 64), MAX_IN_ENVELOPE)
        max_out_c = max(int(max_out), 16)
        reserve_u = est_in_c + 3 * max_out_c
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                used_u = int(
                    self.db.execute("SELECT coalesce(sum(charge_units), 0) FROM calls").fetchone()[0]
                )
                if used_u + reserve_u > self.cap_units:
                    self.db.rollback()
                    raise RuntimeError(
                        f"BUDGET_CAP_REACHED: used=${used_u/1e7:.6f} + reserve=${reserve_u/1e7:.6f} > cap=${self.cap_units/1e7:.6f}"
                    )
                cur = self.db.execute(
                    "INSERT INTO calls(domain, seed, reserved_units, charge_units, status, ts) VALUES (?,?,?,?,?,?)",
                    (domain, int(seed), reserve_u, reserve_u, "pending", time.time()),
                )
                key = int(cur.lastrowid)
                self.db.commit()
                return key
            except BaseException:
                if self.db.in_transaction:
                    self.db.rollback()
                raise

    def settle(self, key: int, usage: dict[str, Any]) -> int:
        p = int(usage["prompt_tokens"])
        q = int(usage["completion_tokens"])
        tot = int(usage["total_tokens"])
        require(0 < p <= MAX_IN_ENVELOPE * 2 and 0 <= q <= 2048 and p + q == tot, f"bad usage: {usage}")
        actual_u = p + 3 * q
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                cur = self.db.execute(
                    "UPDATE calls SET charge_units=?, prompt_tokens=?, completion_tokens=?, status='settled' WHERE id=? AND status='pending'",
                    (actual_u, p, q, int(key)),
                )
                require(cur.rowcount == 1, f"ledger settle failed for id={key}")
                self.db.commit()
                return actual_u
            except BaseException:
                if self.db.in_transaction:
                    self.db.rollback()
                raise

    def mark_failed(self, key: int, status: str) -> None:
        """Retain conservative reservation on failure (fail-closed, zero silent retry)."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self.db.execute(
                    "UPDATE calls SET status=? WHERE id=? AND status='pending'",
                    (str(status)[:64], int(key)),
                )
                self.db.commit()
            except BaseException:
                if self.db.in_transaction:
                    self.db.rollback()
                raise

    def summary(self) -> dict[str, Any]:
        with self.lock:
            row = self.db.execute(
                """
                SELECT
                    count(*),
                    sum(CASE WHEN status='settled' THEN 1 ELSE 0 END),
                    sum(CASE WHEN status!='settled' THEN 1 ELSE 0 END),
                    coalesce(sum(prompt_tokens), 0),
                    coalesce(sum(completion_tokens), 0),
                    coalesce(sum(charge_units), 0)
                FROM calls
                """
            ).fetchone()
        total_calls, ok_calls, fail_calls, pin, pout, units = [int(x or 0) for x in row]
        return {
            "total_calls": total_calls,
            "settled_calls": ok_calls,
            "failed_or_pending_calls": fail_calls,
            "prompt_tokens": pin,
            "completion_tokens": pout,
            "total_units": units,
            "spend_usd": round(units / 1e7, 6),
            "cap_usd": round(self.cap_units / 1e7, 6),
        }

    def close(self) -> None:
        self.db.close()


# ---------------------------------------------------------------------------
# Rich Procedural Prompt Generators & Deterministic Verifiers
# ---------------------------------------------------------------------------
CODE_TASKS = [
    ("Python", "merge_intervals", "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:",
     "Merge all overlapping closed integer intervals and return them sorted by start."),
    ("Python", "kth_largest_quickselect", "def kth_largest(nums: list[int], k: int) -> int:",
     "Return the k-th largest element (1-indexed) without sorting the full list using Quickselect."),
    ("Python", "longest_nonrepeating", "def longest_unique_substring(s: str) -> int:",
     "Return the length of the longest substring without repeated characters using a sliding window."),
    ("Python", "dijkstra_shortest", "def dijkstra(adj: dict[int, list[tuple[int, int]]], src: int) -> dict[int, int]:",
     "Compute shortest non-negative weighted path distances from src using heapq."),
    ("Python", "lru_cache_dict", "class MiniLRU:",
     "Implement an O(1) LRU cache with get(key) -> int and put(key, val) using OrderedDict."),
    ("Python", "edit_distance_dp", "def edit_distance(a: str, b: str) -> int:",
     "Compute Levenshtein edit distance in O(min(len(a), len(b))) space."),
    ("Python", "topological_sort", "def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:",
     "Return a valid topological order for vertices 0..n-1 using Kahn's algorithm, or [] on cycle."),
    ("Python", "parse_csv_line", "def parse_csv_row(line: str) -> list[str]:",
     "Parse a single RFC-4180 CSV line handling double-quoted fields and escaped quotes."),
    ("Python", "trie_prefix", "class PrefixTrie:",
     "Implement insert(word), search(word), and count_prefix(prefix) cleanly."),
    ("Python", "fenwick_tree", "class FenwickTree:",
     "Implement a 1-indexed Binary Indexed Tree with add(idx, delta) and prefix_sum(idx)."),
    ("Python", "coin_change_min", "def min_coins(coins: list[int], amount: int) -> int:",
     "Return minimum coins needed to make amount using bottom-up DP, or -1 if impossible."),
    ("Python", "matrix_spiral", "def spiral_order(mat: list[list[int]]) -> list[int]:",
     "Traverse an m x n matrix in clockwise spiral order without mutating input."),
    ("C", "ring_buffer", "int rb_push(RingBuf *rb, uint8_t byte)",
     "Implement a lock-free single-producer ring buffer struct with rb_init, rb_push, and rb_pop."),
    ("C", "binary_search_lower", "size_t lower_bound_i32(const int32_t *arr, size_t n, int32_t target)",
     "Implement overflow-safe lower_bound binary search in pure C11."),
    ("C", "popcount_u64", "unsigned int swar_popcount64(uint64_t x)",
     "Implement branchless SWAR 64-bit population count and parity check in pure C11."),
    ("C", "utf8_codepoints", "size_t count_utf8_codepoints(const uint8_t *buf, size_t len)",
     "Count UTF-8 code points by scanning continuation bytes safely in C11."),
    ("C", "q15_mul_sat", "int16_t q15_mul_sat(int16_t a, int16_t b)",
     "Implement saturating Q1.15 fixed-point multiply-accumulate with rounding in C11."),
    ("C", "crc32_bitwise", "uint32_t crc32_ieee(const uint8_t *data, size_t len)",
     "Implement standard reflected IEEE 802.3 CRC-32 without lookup tables in C11."),
    ("C", "inplace_reverse", "void reverse_words(char *s)",
     "Reverse the order of space-separated words in-place in O(n) time and O(1) space in C."),
    ("C", "radix_sort_u32", "void radix_sort_u32(uint32_t *a, uint32_t *tmp, size_t n)",
     "Implement 8-bit LSD radix sort for uint32_t arrays in C11."),
    ("C++", "arena_alloc", "class LinearArena",
     "Implement an aligned bump-pointer LinearArena with allocate(bytes, align) and reset() in C++20."),
    ("C++", "small_vec", "template <typename T, size_t N> class SmallVector",
     "Implement a minimal SmallVector with inline storage up to N elements and heap fallback."),
    ("C++", "interval_map", "class DisjointSet",
     "Implement Union-Find with path compression and union by rank in modern C++."),
    ("C++", "sliding_max", "std::vector<int> sliding_window_max(const std::vector<int>& nums, int k)",
     "Compute sliding window maximum in O(n) using std::deque in C++."),
    ("C++", "lru_cpp", "template <typename K, typename V> class LruCache",
     "Implement O(1) LRU cache using std::list and std::unordered_map in C++."),
    ("C++", "sparse_csr_spmv", "void csr_spmv(int rows, const int* row_ptr, const int* col_idx, const float* vals, const float* x, float* y)",
     "Implement CSR sparse matrix-vector product with Kahan compensation in C++."),
    ("CUDA", "warp_reduce_sum", "__device__ __forceinline__ float warp_reduce_sum(float val)",
     "Implement full-warp butterfly shuffle reduction and block-level sum kernel using __shfl_down_sync."),
    ("CUDA", "rmsnorm_kernel", "__global__ void rmsnorm_fp32_kernel(const float* x, const float* w, float* y, int rows, int cols, float eps)",
     "Implement a fused single-pass RMSNorm CUDA kernel with warp reduction."),
    ("CUDA", "tiled_transpose", "__global__ void transpose_tiled_kernel(const float* in, float* out, int rows, int cols)",
     "Implement shared-memory tiled matrix transpose with +1 padding to eliminate bank conflicts."),
    ("CUDA", "w8_gemv_g128", "__global__ void w8_g128_gemv_kernel(const int8_t* qw, const half* scales, const half* x, half* y, int N, int K)",
     "Implement a warp-per-row symmetric group-128 INT8 GEMV CUDA kernel with FP32 accumulation."),
    ("CUDA", "block_scan_exclusive", "__global__ void exclusive_scan_kernel(const int* in, int* out, int n)",
     "Implement a Blelloch work-efficient shared-memory exclusive prefix scan kernel in CUDA."),
    ("CUDA", "relu2_compact", "__global__ void relu2_compact_kernel(const float* x, int* idx_out, float* val_out, int* count_out, int n)",
     "Implement a warp-ballot compaction kernel emitting indices and values where x[i] > 0 squared."),
]

TOPICS = [
    "memory bandwidth walls in autoregressive GPU decoding",
    "speculative decoding rejection sampling and exact distribution invariance",
    "depthwise causal convolutions in linear-time sequence models",
    "floating-point rounding error and Kahan summation in FP16/BF16 reductions",
    "lock-free ring buffers and acquire-release memory ordering",
    "B-tree vs LSM-tree write amplification in storage engines",
    "TCP congestion control from Cubic to BBR",
    "elliptic curve Diffie-Hellman key exchange and side-channel resistance",
    "cache-oblivious matrix multiplication and Morton Z-order layout",
    "garbage collection trade-offs between generational copying and concurrent mark-sweep",
    "gradient checkpointing and activation recomputation tradeoffs",
    "quantization outlier channels and per-group dynamic range scaling",
    "branch prediction and speculative execution pipelines in superscalar CPUs",
    "RAFT consensus leader election and log compaction",
    "adaptive quadrature and Runge-Kutta stiffness in numerical ODE solvers",
    "fast Walsh-Hadamard transforms and orthogonal signal decorrelation",
    "virtual memory TLB shootdowns and huge page allocation",
    "zero-copy I/O with io_uring submission and completion queues",
    "HTTP/3 QUIC multiplexing and head-of-line blocking elimination",
    "SAT solver conflict-driven clause learning and two-watched literals",
    "Huffman coding vs asymmetric numeral systems entropy compression",
    "spectral graph clustering via normalized Laplacian eigenvectors",
    "Bloom filters, quotient filters, and false-positive rate bounds",
    "CUDA warp divergence, occupancy, and register spilling mitigation",
    "static single assignment form and register allocation by graph coloring",
    "Bayesian optimization with Gaussian process upper confidence bounds",
    "kalman filtering for sensor fusion under Gaussian process noise",
    "SIMD vectorization of finite impulse response digital filters",
    "database MVCC snapshot isolation and write skew anomalies",
    "dynamic programming on trees and heavy-light decomposition",
    "error-correcting Reed-Solomon codes over finite fields GF(2^8)",
    "hydraulic cavitation and boundary-layer separation in turbomachinery",
    "electrochemical lithium plating kinetics in fast-charging batteries",
    "phase-locked loops and jitter transfer functions in clock synthesis",
    "CRISPR-Cas9 guide RNA off-target scoring thermodynamics",
    "atmospheric radiative transfer and greenhouse absorption bands",
    "Monte Carlo variance reduction via antithetic variates and control variates",
    "convex duality, Slater's condition, and KKT optimality certificates",
    "eigenvalue perturbation bounds via Bauer-Fike and Davis-Kahan theorems",
    "state-space recurrence stability and Lyapunov contraction exponents",
]

TOOL_SPECS = [
    (
        "search_records",
        {
            "type": "function",
            "function": {
                "name": "search_records",
                "description": "Search indexed records with typed pagination filters.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "record_id": {"type": "integer"},
                        "active": {"type": "boolean"},
                        "cursor": {"type": ["string", "null"]},
                        "limit": {"type": "integer"},
                    },
                    "required": ["record_id", "active", "cursor", "limit"],
                },
            },
        },
    ),
    (
        "query_metrics",
        {
            "type": "function",
            "function": {
                "name": "query_metrics",
                "description": "Fetch time-series cluster telemetry metrics.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cluster": {"type": "string"},
                        "window_min": {"type": "integer"},
                        "include_outliers": {"type": "boolean"},
                        "tag": {"type": ["string", "null"]},
                    },
                    "required": ["cluster", "window_min", "include_outliers", "tag"],
                },
            },
        },
    ),
    (
        "patch_config",
        {
            "type": "function",
            "function": {
                "name": "patch_config",
                "description": "Apply a validated configuration patch to a service.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "dry_run": {"type": "boolean"},
                        "max_retries": {"type": "integer"},
                        "fallback_host": {"type": ["string", "null"]},
                    },
                    "required": ["service", "dry_run", "max_retries", "fallback_host"],
                },
            },
        },
    ),
    (
        "schedule_job",
        {
            "type": "function",
            "function": {
                "name": "schedule_job",
                "description": "Enqueue a batch compute job with strict budget limits.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "queue": {"type": "string"},
                        "priority": {"type": "integer"},
                        "preemptible": {"type": "boolean"},
                        "checkpoint_uri": {"type": ["string", "null"]},
                    },
                    "required": ["queue", "priority", "preemptible", "checkpoint_uri"],
                },
            },
        },
    ),
]


def make_task(domain: str, seed: int) -> dict[str, Any]:
    """Generate a deterministic, rich, diverse task specification with machine-checkable witness."""
    if domain == "math":
        kind = seed % 6
        if kind == 0:
            a = 2 + (seed % 7)
            x = 4 + ((seed * 3) % 19)
            b = 5 + ((seed * 5) % 23)
            c = a * x + b
            d = 2 + (seed % 4)
            e = 3 + ((seed * 2) % 9)
            ans = d * x * x + e * x
            prompt = (
                f"Solve step by step with clear algebraic reasoning. "
                f"Given that {a}x + {b} = {c}, find the exact value of {d}x^2 + {e}x. "
                f"Show every intermediate arithmetic step and finish your response on the last line with: ANSWER: <integer>"
            )
        elif kind == 1:
            r1 = 12 + (seed % 15)
            h1 = 3 + ((seed // 3) % 6)
            r2 = 16 + ((seed * 5) % 17)
            h2 = 2 + ((seed // 2) % 5)
            waste = 7 + ((seed * 7) % 29)
            ans = r1 * h1 + r2 * h2 - waste
            prompt = (
                f"Solve step by step. An automated assembly line produces {r1} units per hour for {h1} hours, "
                f"then speeds up to {r2} units per hour for {h2} hours. Quality inspection rejects {waste} defective units. "
                f"How many passing units remain? Show full reasoning and end on the last line with: ANSWER: <integer>"
            )
        elif kind == 2:
            n = 8 + (seed % 14)
            a0 = 5 + ((seed * 3) % 13)
            step = 3 + (seed % 7)
            ans = n * (2 * a0 + (n - 1) * step) // 2
            prompt = (
                f"Solve step by step. An arithmetic sequence starts at a_1 = {a0} with common difference d = {step}. "
                f"Compute the exact sum of the first {n} terms. Derive the last term and apply the sum formula, "
                f"then end on the last line with: ANSWER: <integer>"
            )
        elif kind == 3:
            p = 7 + (seed % 19)
            q = 5 + ((seed * 3) % 17)
            s = p + q
            diff = abs(p - q)
            ans = p * q
            prompt = (
                f"Solve step by step. Two positive integers have a sum of {s} and a difference of {diff}. "
                f"Determine both integers by solving the linear system, check your solution, and compute their product. "
                f"End on the last line with: ANSWER: <integer>"
            )
        elif kind == 4:
            m = 13 + (seed % 19)
            u = 17 + ((seed * 5) % 41)
            v = 11 + ((seed * 7) % 37)
            w = 9 + ((seed * 3) % 29)
            ans = (u * v + w) % m
            prompt = (
                f"Solve step by step using modular arithmetic. Compute ({u} * {v} + {w}) mod {m}. "
                f"Show how reducing factors modulo {m} simplifies the computation and verify by direct division. "
                f"End on the last line with: ANSWER: <integer>"
            )
        else:
            n = 6 + (seed % 7)
            k = 2 + (seed % 4)
            if k > n:
                k = 2
            ans = math.comb(n, k)
            prompt = (
                f"Solve step by step. A research lab selects a committee of {k} engineers from a pool of {n} distinct engineers. "
                f"How many distinct committees can be formed? Write out the binomial coefficient simplification carefully "
                f"and end on the last line with: ANSWER: <integer>"
            )
        return {"domain": domain, "seed": seed, "prompt": prompt, "witness": {"answer": ans}, "max_out": 700}

    if domain == "code":
        lang, fn_id, sig, desc = CODE_TASKS[seed % len(CODE_TASKS)]
        variant = seed // len(CODE_TASKS)
        extra_req = [
            "Include brief time/space complexity notes and handle empty or boundary inputs safely.",
            "Include concise inline comments explaining the key invariant and edge-case guards.",
            "Write clean production-quality code plus a 2-sentence explanation of correctness.",
            "Include edge-case validation and explain why the inner loop avoids redundant memory traffic.",
        ][variant % 4]
        prompt = (
            f"Write a clean, self-contained {lang} implementation matching `{sig}`.\n"
            f"Task: {desc}\n"
            f"Requirements: {extra_req} Put the implementation in a fenced code block."
        )
        return {
            "domain": domain,
            "seed": seed,
            "prompt": prompt,
            "witness": {"lang": lang, "fn_id": fn_id, "sig": sig},
            "max_out": 640,
        }

    if domain == "ifbench":
        topic = TOPICS[seed % len(TOPICS)]
        rule = seed % 6
        if rule == 0:
            n_bul = 4 + (seed % 3)
            prompt = (
                f"Explain {topic} using EXACTLY {n_bul} bullet points. "
                f"Each bullet MUST start with '- ' and contain at least 18 words. "
                f"Do not include any title, introduction, or concluding line outside the {n_bul} bullets."
            )
            wit = {"rule": "exact_bullets", "n": n_bul}
        elif rule == 1:
            n_steps = 4 + (seed % 2)
            prompt = (
                f"Provide a structured technical walkthrough of {topic} in EXACTLY {n_steps} numbered items "
                f"formatted as '1. ...' through '{n_steps}. ...' (one item per line, no blank lines, no extra text). "
                f"Make each step detailed and concrete."
            )
            wit = {"rule": "exact_numbered", "n": n_steps}
        elif rule == 2:
            end_tag = f"END-SPEC-{100 + (seed % 900)}"
            prompt = (
                f"Write a concise two-paragraph technical analysis of {topic}. "
                f"Separate the two paragraphs with a single blank line. "
                f"The very last line of your response must be exactly: {end_tag}"
            )
            wit = {"rule": "two_para_endtag", "end_tag": end_tag}
        elif rule == 3:
            prompt = (
                f"Summarize {topic} as a valid JSON object (no markdown fences, no commentary outside JSON) "
                f"with exactly these four keys: \"topic\" (string), \"mechanism\" (string, >=25 words), "
                f"\"bottleneck\" (string, >=15 words), and \"mitigations\" (array of 3 non-empty strings)."
            )
            wit = {"rule": "strict_json"}
        elif rule == 4:
            prompt = (
                f"Compare three engineering approaches to {topic} using a Markdown table with header "
                f"`| Approach | Complexity | Tradeoff |` and EXACTLY 3 data rows, followed by one concise "
                f"summary sentence starting with `Summary:`."
            )
            wit = {"rule": "md_table_summary"}
        else:
            prompt = (
                f"Write an educational technical overview of {topic} structured into EXACTLY three sections "
                f"whose headers are literally `OVERVIEW:`, `MECHANISM:`, and `PRACTICAL IMPACT:` on their own lines, "
                f"with at least 35 words under each section."
            )
            wit = {"rule": "three_sections"}
        return {"domain": domain, "seed": seed, "prompt": prompt, "witness": wit, "max_out": 512}

    if domain == "tool":
        t_idx = seed % len(TOOL_SPECS)
        t_name, t_schema = TOOL_SPECS[t_idx]
        flag = bool(seed % 2)
        use_null = bool((seed // 2) % 2 == 0)
        num_val = 10 + (seed * 7) % 450
        if t_name == "search_records":
            cursor_val = None if use_null else f"cur_{seed % 97:02d}"
            lim = 10 + (seed % 5) * 10
            expected = {"record_id": num_val, "active": flag, "cursor": cursor_val, "limit": lim}
            prompt = (
                f"Call search_records for {'active' if flag else 'inactive'} record {num_val}, "
                f"limit {lim}, with {'a null cursor' if use_null else f'cursor {cursor_val!r}'}. "
                f"Return ONLY a raw JSON object with exact keys: record_id (int), active (bool), cursor (string or null), limit (int)."
            )
        elif t_name == "query_metrics":
            cluster = f"gpu-west-{(seed % 8) + 1}"
            tag = None if use_null else f"v{(seed % 4) + 1}"
            wmin = 5 * (1 + (seed % 12))
            expected = {"cluster": cluster, "window_min": wmin, "include_outliers": flag, "tag": tag}
            prompt = (
                f"Query metrics on cluster '{cluster}' over the last {wmin} minutes, "
                f"{'including' if flag else 'excluding'} outliers, with tag "
                f"{'set to null' if use_null else repr(tag)}. "
                f"Return ONLY a raw JSON object with exact keys: cluster (string), window_min (int), include_outliers (bool), tag (string or null)."
            )
        elif t_name == "patch_config":
            svc = f"worker-{['auth', 'router', 'cache', 'ingest'][seed % 4]}"
            retries = seed % 5
            fb = None if use_null else f"standby-{(seed % 3) + 1}.internal"
            expected = {"service": svc, "dry_run": flag, "max_retries": retries, "fallback_host": fb}
            prompt = (
                f"Patch service '{svc}' with dry_run={'true' if flag else 'false'}, max_retries={retries}, "
                f"and fallback_host={'null' if use_null else repr(fb)}. "
                f"Return ONLY a raw JSON object with exact keys: service (string), dry_run (bool), max_retries (int), fallback_host (string or null)."
            )
        else:
            qname = ["h200-fast", "cpu-verify", "eval-batch", "quant-pack"][seed % 4]
            prio = 1 + (seed % 10)
            uri = None if use_null else f"s3://checkpoints/run-{seed:04d}"
            expected = {"queue": qname, "priority": prio, "preemptible": flag, "checkpoint_uri": uri}
            prompt = (
                f"Schedule a job on queue '{qname}' with priority {prio}, preemptible={'true' if flag else 'false'}, "
                f"and checkpoint_uri={'null' if use_null else repr(uri)}. "
                f"Return ONLY a raw JSON object with exact keys: queue (string), priority (int), preemptible (bool), checkpoint_uri (string or null)."
            )
        return {
            "domain": domain,
            "seed": seed,
            "prompt": prompt,
            "witness": {"tool_name": t_name, "tool_schema": t_schema, "expected": expected},
            "max_out": 200,
        }

    if domain == "long":
        # Each realistic log entry is ~55 Dory tokens -> sweeps ~2.2K to ~7.3K tokens (all <= 7.8K)
        target_blocks = [38, 58, 80, 106, 130][seed % 5]
        a = 14 + (seed * 3) % 83
        b = 19 + (seed * 5) % 79
        c = 11 + (seed * 7) % 67
        tot = a + b + c
        code_a = f"ALFA-{1000 + (seed * 17) % 8999}"
        code_b = f"BETA-{1000 + (seed * 29) % 8999}"
        code_c = f"GAMMA-{1000 + (seed * 43) % 8999}"
        subsystems = ("storage-node", "kv-router", "scheduler", "thermal-bus", "net-fabric", "checksum-daemon")
        statuses = ("nominal", "balanced", "verified", "synced", "within-bounds", "healthy")
        lines = []
        for j in range(target_blocks):
            sub = subsystems[(j + seed) % len(subsystems)]
            st = statuses[(j * 3 + seed) % len(statuses)]
            lat = 1.2 + ((j * 7 + seed) % 45) * 0.1
            mem = 412 + ((j * 13 + seed) % 380)
            lines.append(
                f"[Entry {j:04d} | {sub}-{(j % 9) + 1}] Heartbeat status={st}; p99_latency={lat:.1f}ms; "
                f"resident_pool={mem}MiB; routine audit passed with zero parity faults across shard {(j + 2) % 16}.\n"
            )
        p1 = max(2, int(target_blocks * (0.12 + 0.05 * (seed % 3))))
        p2 = max(p1 + 5, int(target_blocks * (0.45 + 0.06 * ((seed + 1) % 3))))
        p3 = max(p2 + 5, int(target_blocks * (0.80 + 0.04 * ((seed + 2) % 3))))
        lines.insert(p1, f"[CRITICAL ALERT] Incident {code_a}: Zone-North recorded {a} verified packet drops requiring failover.\n")
        lines.insert(p2, f"[CRITICAL ALERT] Incident {code_b}: Zone-Central recorded {b} verified packet drops during checkpoint flush.\n")
        lines.insert(p3, f"[CRITICAL ALERT] Incident {code_c}: Zone-South recorded {c} verified packet drops on link recalibration.\n")
        prompt = (
            "Below is an operational telemetry log containing routine heartbeats and three CRITICAL ALERT incidents.\n\n"
            + "".join(lines)
            + "\nWrite a concise operational incident report (3-5 sentences) summarizing all three CRITICAL ALERT "
            "incidents by code and zone, then end on the final line with EXACTLY: "
            "SUMMARY: CODE1=<c1> N1=<n1> CODE2=<c2> N2=<n2> CODE3=<c3> N3=<n3> TOTAL=<sum>"
        )
        return {
            "domain": domain,
            "seed": seed,
            "prompt": prompt,
            "witness": {
                "codes": [code_a, code_b, code_c],
                "vals": [a, b, c],
                "total": tot,
                "expected_line": f"SUMMARY: CODE1={code_a} N1={a} CODE2={code_b} N2={b} CODE3={code_c} N3={c} TOTAL={tot}",
            },
            "max_out": 320,
        }

    require(domain == "prose", f"unknown domain {domain}")
    topic = TOPICS[(seed * 7 + 3) % len(TOPICS)]
    angle = [
        "first-principles mathematical intuition and concrete engineering numbers",
        "historical design evolution, key failure modes, and modern hardware tradeoffs",
        "step-by-step system mechanics, memory layout, and practical optimization rules",
        "diagnostic methodology, benchmark pitfalls, and principled ablation design",
    ][seed % 4]
    prompt = (
        f"Write a clear, dense, textbook-quality technical article (~260-350 words) on {topic}, "
        f"focusing on {angle}. Write directly in continuous prose paragraphs with no meta-commentary or greetings."
    )
    return {"domain": domain, "seed": seed, "prompt": prompt, "witness": {"min_words": 150}, "max_out": 850}


def verify_and_format(
    spec: dict[str, Any],
    answer: str,
    tok: Tokenizer,
    template: Any,
    source: str,
) -> dict[str, Any]:
    domain = spec["domain"]
    seed = int(spec["seed"])
    wit = spec["witness"]
    text_ans = answer.strip()
    require(len(text_ans) >= 8, "empty answer")

    if domain == "math":
        m = re.search(r"ANSWER\s*:\s*(-?\d+)", text_ans)
        require(m is not None, "missing ANSWER line")
        require(int(m.group(1)) == int(wit["answer"]), f"math wrong: got {m.group(1)} expected {wit['answer']}")
        require(len(text_ans.split()) >= 15, "math derivation too terse")

    elif domain == "code":
        require("```" in text_ans, "missing fenced code block")
        blocks = re.findall(r"```[a-zA-Z0-9_+]*\n(.*?)```", text_ans, flags=re.DOTALL)
        require(bool(blocks), "empty code fence")
        code = blocks[0].strip()
        require(len(code) >= 40, "code too short")
        if wit["lang"] == "Python":
            ast.parse(code)
        else:
            require("{" in code and "}" in code, "malformed C/C++/CUDA block")

    elif domain == "ifbench":
        rule = wit["rule"]
        if rule == "exact_bullets":
            lines = [ln.strip() for ln in text_ans.splitlines() if ln.strip()]
            require(len(lines) == wit["n"] and all(ln.startswith("- ") for ln in lines), "bullet count mismatch")
            require(all(len(ln.split()) >= 12 for ln in lines), "bullet too short")
        elif rule == "exact_numbered":
            lines = [ln.strip() for ln in text_ans.splitlines() if ln.strip()]
            require(
                len(lines) == wit["n"]
                and all(ln.startswith(f"{j + 1}. ") for j, ln in enumerate(lines)),
                "numbered count mismatch",
            )
        elif rule == "two_para_endtag":
            lines = [ln.rstrip() for ln in text_ans.splitlines() if ln.strip() or True]
            non_empty = [ln.strip() for ln in lines if ln.strip()]
            require(non_empty[-1].strip("*` ") == wit["end_tag"], "missing end tag")
            body = "\n".join(lines[: len(lines) - 1]).strip()
            paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
            require(len(paras) == 2 and all(len(p.split()) >= 14 for p in paras), "expected 2 paragraphs")
        elif rule == "strict_json":
            cleaned_j = text_ans
            if cleaned_j.startswith("```"):
                mj = re.search(r"```(?:json)?\n(.*?)```", cleaned_j, flags=re.DOTALL)
                require(mj is not None, "malformed json fence")
                cleaned_j = mj.group(1).strip()
            obj = json.loads(cleaned_j)
            require(
                isinstance(obj, dict)
                and set(obj.keys()) == {"topic", "mechanism", "bottleneck", "mitigations"}
                and isinstance(obj["mitigations"], list)
                and len(obj["mitigations"]) == 3
                and all(isinstance(x, str) and len(x) >= 3 for x in obj["mitigations"]),
                "strict json mismatch",
            )
        elif rule == "md_table_summary":
            lines = [ln.strip() for ln in text_ans.splitlines() if ln.strip()]
            tbl = [ln for ln in lines if ln.startswith("|") and ln.endswith("|")]
            require(len(tbl) == 5, f"expected 5 markdown table lines (hdr+sep+3rows), got {len(tbl)}")
            require(any("Summary:" in ln for ln in lines), "missing Summary: line")
        elif rule == "three_sections":
            for h in ("OVERVIEW:", "MECHANISM:", "PRACTICAL IMPACT:"):
                require(h in text_ans, f"missing section {h}")
            require(len(text_ans.split()) >= 85, "sections too short")

    elif domain == "tool":
        cleaned = text_ans
        if cleaned.startswith("```"):
            m = re.search(r"```(?:json)?\n(.*?)```", cleaned, flags=re.DOTALL)
            require(m is not None, "malformed tool fence")
            cleaned = m.group(1).strip()
        parsed = json.loads(cleaned)
        require(
            json.dumps(parsed, sort_keys=True) == json.dumps(wit["expected"], sort_keys=True),
            "tool args mismatch",
        )

    elif domain == "long":
        plain = text_ans.replace("**", "").replace("`", "")
        require(
            all(c in plain for c in wit["codes"])
            and f"TOTAL={wit['total']}" in plain,
            "long summary witness missing",
        )
        require(len(text_ans.split()) >= 25, "long summary too terse")

    elif domain == "prose":
        require(len(text_ans.split()) >= wit["min_words"], "prose too short")

    # Format into exact Dory token IDs
    if domain == "prose":
        # Raw unformatted continuous prose (matching WT2/C4/raw-completion evaluation regime!)
        enc = tok.encode(text_ans, add_special_tokens=True)
        ids = list(enc.ids)
        if not ids or ids[-1] != 11:
            ids.append(11)
        require(64 <= len(ids) <= 8192, f"prose len {len(ids)}")
        return {
            "source": source,
            "domain": domain,
            "seed": seed,
            "is_raw_prose": True,
            "ids": ids,
            "start": 1,
            "n_tokens": len(ids),
            "n_supervised": len(ids) - 1,
        }

    assistant: dict[str, Any] = {"role": "assistant", "content": ""}
    tools: list[dict[str, Any]] = []
    if domain == "tool":
        assistant["tool_calls"] = [
            {
                "type": "function",
                "function": {"name": wit["tool_name"], "arguments": wit["expected"]},
            }
        ]
        tools = [wit["tool_schema"]]
    else:
        assistant["content"] = text_ans

    messages = [{"role": "user", "content": spec["prompt"]}, assistant]
    rendered = template.render(
        messages=messages,
        tools=tools,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    marker = "<|im_start|>assistant\n"
    require(rendered.count(marker) == 1 and rendered.endswith("<|im_end|>\n"), "bad chat delimiters")
    if tools:
        # Check specifically the assistant tool_call block for leaked Python literals
        asst_block = rendered.split(marker, 1)[1]
        require(
            "\nTrue\n" not in asst_block and "\nFalse\n" not in asst_block and "\nNone\n" not in asst_block,
            "python literal leak in tool template",
        )
    split = rendered.index(marker) + len(marker)
    enc = tok.encode(rendered, add_special_tokens=False)
    start = next(j for j, (left, right) in enumerate(enc.offsets) if left >= split)
    stop = max(j for j, t in enumerate(enc.ids) if t == 11) + 1
    require(enc.offsets[start][0] == split and stop - start >= 6 and stop <= 8192, f"invalid supervision span {start}..{stop}")
    if domain == "long":
        require(start >= 1800, f"long prompt too short: {start}")
    return {
        "source": source,
        "domain": domain,
        "seed": seed,
        "is_raw_prose": False,
        "ids": enc.ids[:stop],
        "start": start,
        "n_tokens": stop,
        "n_supervised": stop - start,
    }


def _mock_answer(spec: dict[str, Any]) -> str:
    d, wit = spec["domain"], spec["witness"]
    if d == "math":
        return (
            "Let us solve the problem carefully step by step.\n"
            "First we isolate the unknown variable using inverse operations and simplify every arithmetic expression cleanly.\n"
            f"Substituting into the target expression yields the exact result.\nANSWER: {wit['answer']}"
        )
    if d == "code":
        if wit["lang"] == "Python":
            return f"Complexity is optimal.\n```python\ndef demo_fn(x):\n    res = x\n    return res\n```\nHandles edge cases cleanly."
        return f"Clean implementation:\n```c\nint demo_fn(int x) {{\n    return x + 1;\n}}\n```\nHandles edge cases."
    if d == "ifbench":
        r = wit["rule"]
        filler = "modern computer architecture relies on careful locality optimization, bandwidth budgeting, and predictable execution schedules across deep memory hierarchies"
        if r == "exact_bullets":
            return "\n".join(f"- Point {j + 1}: {filler} for stage {j + 1}." for j in range(wit["n"]))
        if r == "exact_numbered":
            return "\n".join(f"{j + 1}. Step {j + 1}: {filler}." for j in range(wit["n"]))
        if r == "two_para_endtag":
            return f"Paragraph one explains how {filler}.\n\nParagraph two details why {filler}.\n{wit['end_tag']}"
        if r == "strict_json":
            return json.dumps({"topic": "demo", "mechanism": filler, "bottleneck": filler, "mitigations": ["mit1", "mit2", "mit3"]})
        if r == "md_table_summary":
            return (
                "| Approach | Complexity | Tradeoff |\n"
                "|---|---|---|\n"
                "| A | O(n) | low memory |\n"
                "| B | O(n log n) | balanced |\n"
                "| C | O(1) | extra state |\n"
                "Summary: Choice depends on latency and memory limits."
            )
        return f"OVERVIEW:\n{filler} {filler} {filler}\nMECHANISM:\n{filler} {filler} {filler}\nPRACTICAL IMPACT:\n{filler} {filler} {filler}"
    if d == "tool":
        return json.dumps(wit["expected"])
    if d == "long":
        c1, c2, c3 = wit["codes"]
        return (
            f"The telemetry log recorded three critical packet drop incidents across North ({c1}), Central ({c2}), and South ({c3}). "
            f"All routine heartbeats remained healthy while the three critical zones required failover and recalibration.\n"
            f"{wit['expected_line']}"
        )
    return " ".join(["Technical systems balance bandwidth, compute density, numerical stability, and memory hierarchy efficiency."] * 18)


def call_nebius(spec: dict[str, Any], est_in: int, ledger: SpendLedger, api_key: str) -> str | None:
    ticket = ledger.reserve(spec["domain"], spec["seed"], est_in, spec["max_out"])
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": spec["prompt"]}],
            "max_tokens": int(spec["max_out"]),
            "temperature": 0.2 if spec["domain"] in ("prose", "ifbench", "code") else 0.0,
            "stream": False,
        }
    )
    conn = http.client.HTTPSConnection("api.tokenfactory.nebius.com", timeout=90)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body,
            {"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        )
        reply = conn.getresponse()
        raw = reply.read()
        if reply.status != 200:
            ledger.mark_failed(ticket, f"http_{reply.status}")
            return None
        result = json.loads(raw)
    except Exception as exc:
        ledger.mark_failed(ticket, type(exc).__name__)
        return None
    finally:
        conn.close()
    if result.get("model") != MODEL or "usage" not in result:
        ledger.mark_failed(ticket, "bad_response_schema")
        return None
    ledger.settle(ticket, result["usage"])
    ch = result["choices"][0]
    if ch.get("finish_reason") != "stop":
        return None
    return ch["message"].get("content")


def main() -> int:
    ap = argparse.ArgumentParser(description="Scaled Nebius Trace Synthesizer (<= $2.00 Hard Cap)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    ap.add_argument("--rounds", type=int, default=4, help="Rounds x 6 domains = total target calls")
    ap.add_argument("--max-usd", type=float, default=1.40, help="Spend cap in USD (strictly <= 2.00)")
    ap.add_argument("--workers", type=int, default=8, help="Bounded parallel API workers")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    args = ap.parse_args()

    require(1 <= args.rounds <= 1000, "invalid rounds")
    require(0.01 <= args.max_usd <= 2.00, "max-usd must be <= 2.00")
    require(1 <= args.workers <= 16, "workers must be 1..16")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "stage1b_nebius_traces.jsonl"
    receipt_json = args.out_dir / "NEBIUS_SPEND_RECEIPT.json"
    cap_units = min(HARD_CAP_UNITS, int(round(args.max_usd * 1e7)))

    require(args.base is not None, "set DORY2_SNAPSHOT or pass --base")
    tok = Tokenizer.from_file(str(args.base / "tokenizer.json"))
    template = ImmutableSandboxedEnvironment().from_string(
        (STAGE1A_DIR / "chat_template.jinja").read_text(encoding="utf-8")
    )

    api_key = ""
    if args.live:
        require(not out_jsonl.exists(), f"Refusing overwrite of existing {out_jsonl}")
        require(MODEL, "set DORY2_TEACHER_MODEL to the model covered by the configured rates")
        api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
        require(len(api_key) >= 16, "missing NEBIUS_API_KEY")
        ledger = SpendLedger(args.out_dir / "nebius_spend_ledger.sqlite", cap_units)
    else:
        ledger = SpendLedger(":memory:", cap_units)

    tasks: list[tuple[dict[str, Any], int]] = []
    for r in range(args.rounds):
        for d in DOMAINS:
            sp = make_task(d, r)
            est_in = len(tok.encode(sp["prompt"], add_special_tokens=False).ids) + 64
            tasks.append((sp, est_in))

    t0 = time.monotonic()
    verified_rows: list[dict[str, Any]] = []
    rejected_by_domain: dict[str, int] = {d: 0 for d in DOMAINS}
    budget_stopped = False

    def _run_one(item: tuple[dict[str, Any], int]) -> tuple[str, int, dict[str, Any] | None, str | None]:
        sp, est_in = item
        if args.live:
            ans = call_nebius(sp, est_in, ledger, api_key)
        else:
            ans = _mock_answer(sp)
            q_est = len(tok.encode(ans, add_special_tokens=False).ids)
            ticket = ledger.reserve(sp["domain"], sp["seed"], est_in, sp["max_out"])
            ledger.settle(ticket, {"prompt_tokens": est_in, "completion_tokens": q_est, "total_tokens": est_in + q_est})
        if not isinstance(ans, str):
            return sp["domain"], sp["seed"], None, "api_fail_or_truncated"
        try:
            row = verify_and_format(sp, ans, tok, template, MODEL if args.live else "offline-fixture")
            return sp["domain"], sp["seed"], row, None
        except Exception as exc:
            return sp["domain"], sp["seed"], None, str(exc)[:120]

    if args.live and args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = []
            for item in tasks:
                # Quick pre-check before submitting more tasks
                if ledger.summary()["total_units"] + item[1] + 3 * item[0]["max_out"] > cap_units:
                    budget_stopped = True
                    break
                futs.append(pool.submit(_run_one, item))
            for idx, fut in enumerate(as_completed(futs), 1):
                try:
                    dom, sd, row, err = fut.result()
                except RuntimeError as exc:
                    if "BUDGET_CAP_REACHED" in str(exc):
                        budget_stopped = True
                        continue
                    raise
                if row is not None:
                    verified_rows.append(row)
                else:
                    rejected_by_domain[dom] += 1
                if idx % 100 == 0 or idx == len(futs):
                    s = ledger.summary()
                    print(
                        f"[nebius] done={idx}/{len(futs)} verified={len(verified_rows)} "
                        f"spend=${s['spend_usd']:.4f}/${s['cap_usd']:.2f} wall={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
    else:
        for item in tasks:
            try:
                dom, sd, row, err = _run_one(item)
            except RuntimeError as exc:
                if "BUDGET_CAP_REACHED" in str(exc):
                    budget_stopped = True
                    break
                raise
            if row is not None:
                verified_rows.append(row)
            else:
                rejected_by_domain[dom] += 1

    # Deterministic order by (seed, domain)
    dom_rank = {d: i for i, d in enumerate(DOMAINS)}
    verified_rows.sort(key=lambda r: (r["seed"], dom_rank[r["domain"]]))
    require(len(verified_rows) > 0, "no verified traces produced")

    if args.live:
        with out_jsonl.open("w", encoding="utf-8") as f:
            for row in verified_rows:
                f.write(json.dumps(row) + "\n")
        jsonl_sha = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
        jsonl_bytes = out_jsonl.stat().st_size
    else:
        jsonl_sha = "dry-run-no-file"
        jsonl_bytes = 0

    by_dom: dict[str, dict[str, Any]] = {}
    for d in DOMAINS:
        sub = [r for r in verified_rows if r["domain"] == d]
        by_dom[d] = {
            "verified": len(sub),
            "rejected": rejected_by_domain[d],
            "total_tokens": sum(r["n_tokens"] for r in sub),
            "supervised_tokens": sum(r["n_supervised"] for r in sub),
            "max_len": max((r["n_tokens"] for r in sub), default=0),
        }

    led = ledger.summary()
    receipt = {
        "schema": "dory2.stage1b.nebius_traces.v1",
        "mode": "live" if args.live else "dry-run",
        "model": MODEL,
        "rates_usd_per_1m": {"input": 0.10, "output": 0.30},
        "rounds_requested": args.rounds,
        "verified_rows": len(verified_rows),
        "total_tokens": sum(r["n_tokens"] for r in verified_rows),
        "total_supervised_tokens": sum(r["n_supervised"] for r in verified_rows),
        "by_domain": by_dom,
        "budget_stopped": budget_stopped,
        "ledger": led,
        "spend_usd": led["spend_usd"] if args.live else 0.0,
        "cap_usd": led["cap_usd"],
        "jsonl_bytes": jsonl_bytes,
        "jsonl_sha256": jsonl_sha,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    if args.live:
        receipt_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ledger.close()
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
