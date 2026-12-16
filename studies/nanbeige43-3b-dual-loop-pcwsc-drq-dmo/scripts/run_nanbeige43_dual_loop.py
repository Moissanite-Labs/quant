#!/usr/bin/env python3
"""Dual-Loop PC-WSC + DRQ + DMO Quantization Benchmark for Nanbeige/Nanbeige4.3-3B.

Self-contained PyTorch GPU benchmark measuring:
  - Stage D0: Exact architecture & loop census (22 physical layers x 2 loops = 44 effective),
    BF16 baseline on held-out WikiText-2 validation (32 x 512 tokens) + 16 deterministic
    exact-check prompts, and exact DMO (arXiv:2612.14712) Jensen-gap decomposition
    L_Exp-CE(pi) = L_DMO(pi) + KL(pi || r) verified to machine precision on live tokens.
  - Stage D1: Loop-1 vs Loop-2 activation Hessian covariance shift on strictly disjoint
    WikiText-2 train calibration (32 x 512 tokens) vs matched split-half null (Half-A vs Half-B).
  - Stage D2: Head-to-head 4-bit and 3-bit symmetric per-group (g=128) fake-quant showdown:
    BF16, RTN, Pass-1-only PC-WSC, Joint Dual-Loop PC-WSC, Joint PC-WSC + DRQ (arXiv:2610.11226
    Algorithm 1 / Appendix C), and Attention-BF16 + MLP-3bit-DRQ control ablation.
  - Stage D3: Cross-loop hidden-state error amplification and holonomy tracking across all
    44 virtual layers for 3-bit RTN, Joint PC-WSC, and Joint PC-WSC + DRQ.

Constraints:
  - Zero bare assert statements (explicit RuntimeError guards throughout)
  - Real 10 Hz NVML GPU power/energy telemetry with methodology disclaimer
  - Atomic per-stage JSON receipts with SHA-256 self-hashes and neutral metadata
  - Zero local host paths or private workspace identifiers in emitted receipts
"""

from __future__ import annotations

import os

os.environ["USE_HUB_KERNELS"] = "0"
os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
os.environ["HF_HUB_DISABLE_KERNEL_DOWNLOAD"] = "1"

import argparse
import gc
import hashlib
import json
import math
import random
import re
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
DATASET_ID = "Salesforce/wikitext"
WT2_TRAIN_PARQUET = "wikitext-2-raw-v1/train-00000-of-00001.parquet"
WT2_VAL_PARQUET = "wikitext-2-raw-v1/validation-00000-of-00001.parquet"

NVML_DISCLAIMER = (
    "Board-level GPU power sampled via NVML nvmlDeviceGetPowerUsage at 10 Hz "
    "(trapezoidal integration over wall time); excludes host CPU, DRAM, NIC, "
    "storage, and datacenter PUE overhead."
)

START_MONO = time.monotonic()

EXACT_CHECK_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "arith_01",
        "category": "arithmetic_algebra",
        "prompt": "Compute 37 * 29. Reply with only the integer.",
        "expected": "1073",
        "kind": "number",
    },
    {
        "id": "arith_02",
        "category": "arithmetic_algebra",
        "prompt": "Solve for x: 7x - 19 = 58. Reply with only the integer.",
        "expected": "11",
        "kind": "number",
    },
    {
        "id": "arith_03",
        "category": "arithmetic_algebra",
        "prompt": "What is 2^12 - 1000? Reply with only the integer.",
        "expected": "3096",
        "kind": "number",
    },
    {
        "id": "arith_04",
        "category": "arithmetic_algebra",
        "prompt": "Compute the sum of the first 20 positive integers (1 + 2 + ... + 20). Reply with only the integer.",
        "expected": "210",
        "kind": "number",
    },
    {
        "id": "logic_01",
        "category": "logic_number",
        "prompt": "Which number is bigger, 9.11 or 9.8? Reply with only the bigger number.",
        "expected": "9.8",
        "kind": "decimal",
    },
    {
        "id": "logic_02",
        "category": "logic_number",
        "prompt": "How many prime numbers are strictly between 20 and 40? Reply with only the integer.",
        "expected": "4",
        "kind": "number",
    },
    {
        "id": "logic_03",
        "category": "logic_number",
        "prompt": "What is the 10th Fibonacci number if F(1)=1, F(2)=1, F(3)=2, ...? Reply with only the integer.",
        "expected": "55",
        "kind": "number",
    },
    {
        "id": "logic_04",
        "category": "logic_number",
        "prompt": "If a fair six-sided die is rolled once, how many outcomes are prime numbers? Reply with only the integer.",
        "expected": "3",
        "kind": "number",
    },
    {
        "id": "fact_01",
        "category": "factual_science",
        "prompt": "What is the chemical symbol for Tungsten? Reply with only the symbol.",
        "expected": "w",
        "kind": "word",
    },
    {
        "id": "fact_02",
        "category": "factual_science",
        "prompt": "What is the capital city of Australia? Reply with only the city name.",
        "expected": "canberra",
        "kind": "word",
    },
    {
        "id": "fact_03",
        "category": "factual_science",
        "prompt": "What planet in our solar system has the largest moon, Ganymede? Reply with only the planet name.",
        "expected": "jupiter",
        "kind": "word",
    },
    {
        "id": "fact_04",
        "category": "factual_science",
        "prompt": "What is the SI unit of electrical resistance? Reply with only the unit name.",
        "expected": "ohm",
        "kind": "word",
    },
    {
        "id": "code_01",
        "category": "code_algorithm",
        "prompt": "What does Python evaluate for sum(x * x for x in range(1, 6))? Reply with only the integer.",
        "expected": "55",
        "kind": "number",
    },
    {
        "id": "code_02",
        "category": "code_algorithm",
        "prompt": "What does Python evaluate for len(set('mississippi'))? Reply with only the integer.",
        "expected": "4",
        "kind": "number",
    },
    {
        "id": "code_03",
        "category": "code_algorithm",
        "prompt": "In binary, what is the decimal integer 45? Reply with only the binary digits.",
        "expected": "101101",
        "kind": "binary",
    },
    {
        "id": "code_04",
        "category": "code_algorithm",
        "prompt": "What is the greatest common divisor of 84 and 126? Reply with only the integer.",
        "expected": "42",
        "kind": "number",
    },
]

ATTN_LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
MLP_LINEARS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
ALL_LAYER_LINEARS = ATTN_LINEARS + MLP_LINEARS

LINEAR_TO_SITE = {
    "self_attn.q_proj": "qkv",
    "self_attn.k_proj": "qkv",
    "self_attn.v_proj": "qkv",
    "self_attn.o_proj": "o",
    "mlp.gate_proj": "gateup",
    "mlp.up_proj": "gateup",
    "mlp.down_proj": "down",
}
SITE_HOOK_LINEAR = {
    "qkv": "self_attn.q_proj",
    "o": "self_attn.o_proj",
    "gateup": "mlp.gate_proj",
    "down": "mlp.down_proj",
}
SITES_ORDER = ("qkv", "o", "gateup", "down")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def elapsed_secs() -> float:
    return round(time.monotonic() - START_MONO, 2)


def log(msg: str) -> None:
    print(f"[{utc_now_iso()} | +{elapsed_secs():7.1f}s] {msg}", flush=True)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_sealed_json(path: Path, payload: dict[str, Any]) -> str:
    """Attach canonical self-hash and write atomically."""
    clean = dict(payload)
    clean.pop("receipt_sha256", None)
    body_sha = hashlib.sha256(canonical_json_bytes(clean)).hexdigest()
    clean["receipt_sha256"] = body_sha
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = canonical_json_bytes(clean)
    with tmp.open("wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return body_sha


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_host_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return round(float(line.split()[1]) / (1024.0 * 1024.0), 3)
    except OSError:
        pass
    return 0.0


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


# ---------------------------------------------------------------------------
# Exact Quantization Operators (Symmetric RTN, PC-WSC, DRQ Alg.1 / App.C)
# ---------------------------------------------------------------------------


def rtn_symmetric_2d(w: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    """Per-group symmetric RTN with fp16-cast scale on grid [-qmax, +qmax]."""
    orig_dtype = w.dtype
    wf = w.detach().float()
    rows, cols = wf.shape
    require(cols % group_size == 0, f"cols={cols} must be divisible by group_size={group_size}")
    qmax = float((1 << (bits - 1)) - 1)
    wg = wf.reshape(rows, cols // group_size, group_size)
    sc = (
        (wg.abs().amax(dim=-1, keepdim=True) / qmax)
        .clamp_min(1e-8)
        .to(torch.float16)
        .float()
        .clamp_min(1e-7)
    )
    q = torch.round(wg / sc).clamp(-qmax, qmax)
    return (q * sc).reshape(rows, cols).to(orig_dtype)


def build_pcwsc_chol(hessian: torch.Tensor, a_rel: float = 0.15) -> tuple[torch.Tensor | None, float]:
    """Compute upper-triangular Cholesky factor of (H + a*I)^{-1} with progressive damping fallback."""
    cols = hessian.shape[0]
    device = hessian.device
    h = 0.5 * (hessian.float() + hessian.float().t())
    mean_diag = float(torch.diag(h).mean().item())
    if not math.isfinite(mean_diag) or mean_diag <= 1e-12:
        return None, 0.0
    ridge = a_rel * mean_diag
    idx = torch.arange(cols, device=device)
    for mult in (1.0, 2.0, 10.0, 50.0):
        try:
            h_d = h.clone()
            h_d[idx, idx] += mult * ridge
            l_mat = torch.linalg.cholesky(h_d)
            h_inv = torch.cholesky_inverse(l_mat)
            chol = torch.linalg.cholesky(h_inv, upper=True)
            return chol, mult * a_rel
        except RuntimeError:
            continue
    return None, 0.0


def pcwsc_symmetric_from_chol(
    w: torch.Tensor,
    chol: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact symmetric PC-WSC (ridge-stabilized Cholesky-inverse GPTQ) returning (Q_bf16, scales_f32)."""
    orig_dtype = w.dtype
    wf = w.detach().float().clone()
    rows, cols = wf.shape
    require(cols % group_size == 0, f"cols={cols} must be divisible by group_size={group_size}")
    require(block_size == group_size, "block_size must equal group_size for aligned symmetric scales")
    qmax = float((1 << (bits - 1)) - 1)
    q_out = torch.empty_like(wf)
    scales = torch.empty((rows, cols // group_size), dtype=torch.float32, device=w.device)

    for i1 in range(0, cols, block_size):
        i2 = min(i1 + block_size, cols)
        cnt = i2 - i1
        w_blk = wf[:, i1:i2].clone()
        q_blk = torch.empty_like(w_blk)
        err_blk = torch.empty_like(w_blk)
        hinv_blk = chol[i1:i2, i1:i2]
        hinv_diag_list = torch.diagonal(hinv_blk).detach().cpu().tolist()

        sc = (
            (w_blk.abs().amax(dim=-1) / qmax)
            .clamp_min(1e-8)
            .to(torch.float16)
            .float()
            .clamp_min(1e-7)
        )
        scales[:, i1 // group_size] = sc

        for j in range(cnt):
            wj = w_blk[:, j]
            qj = torch.round(wj / sc).clamp(-qmax, qmax) * sc
            q_blk[:, j] = qj
            d = float(hinv_diag_list[j])
            if abs(d) < 1e-8:
                d = 1e-8 if d >= 0.0 else -1e-8
            err = (wj - qj) / d
            err_blk[:, j] = err
            if j + 1 < cnt:
                w_blk[:, j + 1 :] -= err.unsqueeze(1) * hinv_blk[j, j + 1 :].unsqueeze(0)

        q_out[:, i1:i2] = q_blk
        if i2 < cols:
            wf[:, i2:] -= torch.matmul(err_blk, chol[i1:i2, i2:])

    return q_out.to(orig_dtype), scales


def worst_direction_rayleigh(
    delta: torch.Tensor,
    l_c: torch.Tensor,
    n_iter: int = 15,
) -> tuple[float, torch.Tensor]:
    """Power iteration for lambda_max(C^{-1/2} Delta^T Delta C^{-1/2}) and u with u^T C u = 1."""
    cols = l_c.shape[0]
    z = torch.ones((cols, 1), dtype=delta.dtype, device=delta.device)
    z = z / z.norm().clamp_min(1e-12)
    l_ct = l_c.t()
    for _ in range(n_iter):
        u = torch.linalg.solve_triangular(l_ct, z, upper=True)
        p = torch.matmul(delta, u)
        pn = p.norm().clamp_min(1e-12)
        p = p / pn
        rhs = torch.matmul(delta.t(), p)
        z = torch.linalg.solve_triangular(l_c, rhs, upper=False)
        zn = z.norm().clamp_min(1e-12)
        z = z / zn
    u = torch.linalg.solve_triangular(l_ct, z, upper=True).squeeze(1)
    du = torch.matmul(delta, u)
    lam = float(torch.dot(du, du).item())
    return lam, u


def build_tikhonov_factor(hessian: torch.Tensor, beta: float = 0.10) -> tuple[torch.Tensor, torch.Tensor]:
    """Return trace-normalized H_norm (mean diag = 1) and Cholesky factor L_c of C = (1-beta)H_norm + beta*I."""
    cols = hessian.shape[0]
    device = hessian.device
    h = 0.5 * (hessian.float() + hessian.float().t())
    mean_diag = float(torch.diag(h).mean().item())
    require(math.isfinite(mean_diag) and mean_diag > 1e-12, f"Invalid Hessian mean_diag={mean_diag}")
    h_norm = h / mean_diag
    c_mat = (1.0 - beta) * h_norm
    idx = torch.arange(cols, device=device)
    c_mat[idx, idx] += beta
    l_c = torch.linalg.cholesky(c_mat)
    return h_norm, l_c


def drq_refine_symmetric(
    w: torch.Tensor,
    q_init: torch.Tensor,
    scales: torch.Tensor,
    h_norm: torch.Tensor,
    l_c: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    alpha: float = 0.30,
    max_rounds: int = 3,
    max_cal_inc: float = 0.03,
    top_k_per_row: int = 8,
    power_iters: int = 14,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact DRQ Algorithm 1 / Appendix C (arXiv:2610.11226) integer-code refinement on fixed grid."""
    orig_dtype = w.dtype
    wf = w.detach().float()
    q_cur = q_init.detach().float().clone()
    rows, cols = wf.shape
    qmax = float((1 << (bits - 1)) - 1)
    sc_full = scales.repeat_interleave(group_size, dim=1)[:, :cols]
    h_diag = torch.diag(h_norm)

    d0 = q_cur - wf
    dh_cur = torch.matmul(d0, h_norm)
    l0 = float(torch.sum(dh_cur * d0).item())
    lam0, u_cur = worst_direction_rayleigh(d0, l_c, n_iter=power_iters)
    obj0 = l0 + alpha * lam0

    l_cur = l0
    lam_cur = lam0
    obj_cur = obj0
    accepted_rounds = 0
    total_rows_updated = 0
    total_pairs_used = 0

    for _round in range(max_rounds):
        d_cur = q_cur - wf
        if _round > 0:
            dh_cur = torch.matmul(d_cur, h_norm)
        du = torch.matmul(d_cur, u_cur)
        grad = dh_cur + alpha * torch.outer(du, u_cur)
        a_col = h_diag + alpha * (u_cur * u_cur)

        q_int = torch.round(q_cur / sc_full)
        valid_p = (q_int + 1.0) <= (qmax + 1e-4)
        valid_m = (q_int - 1.0) >= (-qmax - 1e-4)
        sc_sq = sc_full * sc_full
        a_sc_sq = a_col.unsqueeze(0) * sc_sq
        two_g_sc = 2.0 * grad * sc_full

        dj_p = torch.where(valid_p, two_g_sc + a_sc_sq, torch.full_like(two_g_sc, 1e30))
        dj_m = torch.where(valid_m, -two_g_sc + a_sc_sq, torch.full_like(two_g_sc, 1e30))

        take_p = dj_p <= dj_m
        dj_best = torch.where(take_p, dj_p, dj_m)
        step_best = torch.where(take_p, sc_full, -sc_full)

        top_vals, top_cols = torch.topk(-dj_best, k=top_k_per_row, dim=1)
        top_dj = -top_vals
        top_step = torch.gather(step_best, 1, top_cols)

        best_dec = -top_dj[:, 0]
        best_c1 = top_cols[:, 0].clone()
        best_s1 = top_step[:, 0].clone()
        best_is_pair = torch.zeros(rows, dtype=torch.bool, device=wf.device)
        best_c2 = torch.zeros(rows, dtype=torch.long, device=wf.device)
        best_s2 = torch.zeros(rows, dtype=wf.dtype, device=wf.device)

        u_top = u_cur[top_cols]
        for a_idx in range(top_k_per_row):
            ca = top_cols[:, a_idx]
            sa = top_step[:, a_idx]
            dja = top_dj[:, a_idx]
            ua = u_top[:, a_idx]
            for b_idx in range(a_idx + 1, top_k_per_row):
                cb = top_cols[:, b_idx]
                sb = top_step[:, b_idx]
                djb = top_dj[:, b_idx]
                ub = u_top[:, b_idx]
                cross = h_norm[ca, cb] + alpha * ua * ub
                pair_dec = -(dja + djb + 2.0 * cross * sa * sb)
                better = pair_dec > best_dec
                best_dec = torch.where(better, pair_dec, best_dec)
                best_c1 = torch.where(better, ca, best_c1)
                best_s1 = torch.where(better, sa, best_s1)
                best_c2 = torch.where(better, cb, best_c2)
                best_s2 = torch.where(better, sb, best_s2)
                best_is_pair = best_is_pair | better

        pos_rows = torch.nonzero(best_dec > 0.0, as_tuple=False).squeeze(1)
        if pos_rows.numel() == 0:
            break
        order = torch.argsort(best_dec[pos_rows], descending=True)
        ranked_rows = pos_rows[order]

        # Exact O(1)-per-row calibration-MSE delta for every ranked row (zero extra matmul!)
        row_ids = ranked_rows
        c1 = best_c1[row_ids]
        s1 = best_s1[row_ids]
        is_pair = best_is_pair[row_ids]
        c2 = best_c2[row_ids]
        s2 = best_s2[row_ids]

        dl_cal = 2.0 * dh_cur[row_ids, c1] * s1 + h_diag[c1] * (s1 * s1)
        if bool(is_pair.any().item()):
            dl_pair_extra = (
                2.0 * dh_cur[row_ids, c2] * s2
                + h_diag[c2] * (s2 * s2)
                + 2.0 * h_norm[c1, c2] * s1 * s2
            )
            dl_cal = torch.where(is_pair, dl_cal + dl_pair_extra, dl_cal)
        cum_dl_cal = torch.cumsum(dl_cal.double(), dim=0)

        n_pos = int(ranked_rows.numel())
        best_cand = None
        best_cand_obj = obj_cur
        best_cand_l = l_cur
        best_cand_lam = lam_cur
        best_cand_u = u_cur
        best_cnt = 0
        best_pair_cnt = 0

        tested_counts: set[int] = set()
        for frac in (1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0):
            cnt = max(1, int(round(frac * n_pos)))
            if cnt in tested_counts:
                continue
            tested_counts.add(cnt)
            l_cand = l_cur + float(cum_dl_cal[cnt - 1].item())
            if l_cand > l0 * (1.0 + max_cal_inc):
                continue
            sel = ranked_rows[:cnt]
            q_try = q_cur.clone()
            q_try[sel, best_c1[sel]] += best_s1[sel]
            pair_sel = sel[best_is_pair[sel]]
            if pair_sel.numel() > 0:
                q_try[pair_sel, best_c2[pair_sel]] += best_s2[pair_sel]
            d_try = q_try - wf
            lam_t, u_t = worst_direction_rayleigh(d_try, l_c, n_iter=power_iters)
            obj_t = l_cand + alpha * lam_t
            if obj_t < best_cand_obj:
                best_cand_obj = obj_t
                best_cand = q_try
                best_cand_l = l_cand
                best_cand_lam = lam_t
                best_cand_u = u_t
                best_cnt = cnt
                best_pair_cnt = int(pair_sel.numel())

        if best_cand is None:
            break
        q_cur = best_cand
        l_cur = best_cand_l
        lam_cur = best_cand_lam
        obj_cur = best_cand_obj
        u_cur = best_cand_u
        accepted_rounds += 1
        total_rows_updated += best_cnt
        total_pairs_used += best_pair_cnt

    stats = {
        "cal_mse_init": round(l0, 6),
        "cal_mse_final": round(l_cur, 6),
        "cal_mse_rel_delta": round((l_cur - l0) / max(l0, 1e-12), 6),
        "rayleigh_lmax_init": round(lam0, 6),
        "rayleigh_lmax_final": round(lam_cur, 6),
        "rayleigh_lmax_rel_delta": round((lam_cur - lam0) / max(lam0, 1e-12), 6),
        "drq_obj_init": round(obj0, 6),
        "drq_obj_final": round(obj_cur, 6),
        "drq_obj_rel_delta": round((obj_cur - obj0) / max(obj0, 1e-12), 6),
        "accepted_rounds": accepted_rounds,
        "rows_updated": total_rows_updated,
        "pair_updates": total_pairs_used,
    }
    return q_cur.to(orig_dtype), stats


# ---------------------------------------------------------------------------
# Exact DMO (arXiv:2612.14712) Math & Verification
# ---------------------------------------------------------------------------


def compute_dmo_identity_metrics(
    log_p1: np.ndarray,
    log_p2: np.ndarray,
    pi1: float,
) -> dict[str, Any]:
    """Verify L_Exp-CE(pi) = L_DMO(pi) + KL(pi || r) and dL_DMO/dl_d = r_d in float64."""
    require(0.0 < pi1 < 1.0, f"pi1 must be in (0, 1), got {pi1}")
    pi2 = 1.0 - pi1
    lp1 = np.asarray(log_p1, dtype=np.float64)
    lp2 = np.asarray(log_p2, dtype=np.float64)
    require(lp1.shape == lp2.shape and lp1.ndim == 1 and lp1.size > 0, "Invalid log_p shapes")

    log_pi1 = math.log(pi1)
    log_pi2 = math.log(pi2)

    a1 = log_pi1 + lp1
    a2 = log_pi2 + lp2
    m = np.maximum(a1, a2)
    log_mix = m + np.log(np.exp(a1 - m) + np.exp(a2 - m))

    l_exp_ce = -(pi1 * lp1 + pi2 * lp2)
    l_dmo = -log_mix

    log_r1 = a1 - log_mix
    log_r2 = a2 - log_mix
    r1 = np.exp(log_r1)
    r2 = np.exp(log_r2)

    kl_pi_r = pi1 * (log_pi1 - log_r1) + pi2 * (log_pi2 - log_r2)
    residual = np.abs(l_exp_ce - (l_dmo + kl_pi_r))

    # Numerical central-difference check of dL_DMO / d(-log p_1) == r_1 on first 256 tokens
    eps = 1e-6
    n_chk = min(256, lp1.size)
    a1_p = log_pi1 + (lp1[:n_chk] - eps)
    a1_m = log_pi1 + (lp1[:n_chk] + eps)
    a2_c = a2[:n_chk]
    mp = np.maximum(a1_p, a2_c)
    mm = np.maximum(a1_m, a2_c)
    ldmo_p = -(mp + np.log(np.exp(a1_p - mp) + np.exp(a2_c - mp)))
    ldmo_m = -(mm + np.log(np.exp(a1_m - mm) + np.exp(a2_c - mm)))
    fd_grad_l1 = (ldmo_p - ldmo_m) / (2.0 * eps)
    grad_max_err = float(np.max(np.abs(fd_grad_l1 - r1[:n_chk])))

    return {
        "pi": [round(pi1, 6), round(pi2, 6)],
        "n_tokens": int(lp1.size),
        "mean_l_exp_ce": round(float(np.mean(l_exp_ce)), 6),
        "mean_l_dmo": round(float(np.mean(l_dmo)), 6),
        "ppl_dmo_mixture": round(float(math.exp(float(np.mean(l_dmo)))), 6),
        "mean_kl_pi_r_jensen_gap": round(float(np.mean(kl_pi_r)), 6),
        "mean_posterior_r1": round(float(np.mean(r1)), 6),
        "mean_posterior_r2": round(float(np.mean(r2)), 6),
        "frac_tokens_loop2_preferred": round(float(np.mean(lp2 > lp1)), 6),
        "identity_max_abs_err": float(np.max(residual)),
        "identity_mean_abs_err": float(np.mean(residual)),
        "grad_r1_fd_max_abs_err": grad_max_err,
    }


def fit_optimal_dmo_pi1(log_p1: np.ndarray, log_p2: np.ndarray) -> float:
    """Grid + golden-section minimization of calibration L_DMO(pi1, 1-pi1) on (1e-4, 1-1e-4)."""
    lp1 = np.asarray(log_p1, dtype=np.float64)
    lp2 = np.asarray(log_p2, dtype=np.float64)

    def obj(pi1: float) -> float:
        a1 = math.log(pi1) + lp1
        a2 = math.log(1.0 - pi1) + lp2
        m = np.maximum(a1, a2)
        return float(-np.mean(m + np.log(np.exp(a1 - m) + np.exp(a2 - m))))

    grid = np.linspace(0.005, 0.995, 199)
    vals = [obj(float(g)) for g in grid]
    best_idx = int(np.argmin(vals))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(30):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if obj(c) < obj(d):
            hi = d
        else:
            lo = c
    return round(0.5 * (lo + hi), 6)


# ---------------------------------------------------------------------------
# Stage D1 Covariance Shift Metrics
# ---------------------------------------------------------------------------


def generalized_max_eigenvalue(
    h_ref: torch.Tensor,
    h_tgt: torch.Tensor,
    a_rel: float = 0.15,
    n_iter: int = 25,
) -> float:
    """Compute lambda_max((H_ref + a*I)^{-1/2} H_tgt (H_ref + a*I)^{-1/2}) via Cholesky + power iteration."""
    cols = h_ref.shape[0]
    device = h_ref.device
    a_mat = 0.5 * (h_ref.float() + h_ref.float().t())
    b_mat = 0.5 * (h_tgt.float() + h_tgt.float().t())
    mean_diag = float(torch.diag(a_mat).mean().item())
    if not math.isfinite(mean_diag) or mean_diag <= 1e-12:
        return float("nan")
    ridge = a_rel * mean_diag
    idx = torch.arange(cols, device=device)
    a_mat[idx, idx] += ridge
    l_mat = torch.linalg.cholesky(a_mat)
    l_t = l_mat.t()

    z = torch.ones((cols, 1), dtype=torch.float32, device=device)
    z = z / z.norm().clamp_min(1e-12)
    lam = 0.0
    for _ in range(n_iter):
        v = torch.linalg.solve_triangular(l_t, z, upper=True)
        bv = torch.matmul(b_mat, v)
        w = torch.linalg.solve_triangular(l_mat, bv, upper=False)
        lam = float(torch.sum(z * w).item())
        wn = w.norm().clamp_min(1e-12)
        z = w / wn
    return lam


def compute_hessian_pair_metrics(
    h_a: torch.Tensor,
    h_b: torch.Tensor,
    a_rel: float = 0.15,
) -> dict[str, float]:
    """Compute raw & trace-normalized Frobenius shift, cosine similarity, trace ratio, & generalized kappa."""
    a = 0.5 * (h_a.float() + h_a.float().t())
    b = 0.5 * (h_b.float() + h_b.float().t())
    cols = a.shape[0]
    tr_a = float(torch.diag(a).sum().item())
    tr_b = float(torch.diag(b).sum().item())
    norm_a = float(torch.linalg.norm(a, ord="fro").item())
    norm_b = float(torch.linalg.norm(b, ord="fro").item())
    diff_raw = float(torch.linalg.norm(b - a, ord="fro").item())
    rel_frob_raw = diff_raw / max(norm_a, 1e-12)
    cos_sim = float(torch.sum(a * b).item()) / max(norm_a * norm_b, 1e-12)

    a_norm = a / max(tr_a / cols, 1e-12)
    b_norm = b / max(tr_b / cols, 1e-12)
    rel_frob_norm = float(torch.linalg.norm(b_norm - a_norm, ord="fro").item()) / max(
        float(torch.linalg.norm(a_norm, ord="fro").item()), 1e-12
    )

    gen_lmax_raw = generalized_max_eigenvalue(a, b, a_rel=a_rel, n_iter=25)
    gen_lmax_norm = generalized_max_eigenvalue(a_norm, b_norm, a_rel=a_rel, n_iter=25)
    gen_lmax_rev_norm = generalized_max_eigenvalue(b_norm, a_norm, a_rel=a_rel, n_iter=25)

    return {
        "rel_frob_raw": round(rel_frob_raw, 6),
        "rel_frob_trace_norm": round(rel_frob_norm, 6),
        "cosine_sim": round(cos_sim, 6),
        "trace_ratio_b_over_a": round(tr_b / max(tr_a, 1e-12), 6),
        "gen_cond_lmax_raw": round(gen_lmax_raw, 6),
        "gen_cond_lmax_norm": round(gen_lmax_norm, 6),
        "gen_cond_sym_max_norm": round(max(gen_lmax_norm, gen_lmax_rev_norm), 6),
    }


# ---------------------------------------------------------------------------
# Prompt Scoring & Data Loading
# ---------------------------------------------------------------------------


def score_exact_answer(raw_text: str, expected: str, kind: str) -> tuple[bool, str]:
    txt = raw_text.strip()
    if "</think>" in txt:
        txt = txt.split("</think>")[-1].strip()
    txt_clean = txt.strip(" \t\r\n`\"'*.,:;!?()[]{}")
    first_line = txt_clean.splitlines()[0].strip() if txt_clean else ""

    if kind == "number":
        nums = re.findall(r"-?\d+", first_line)
        if not nums:
            nums = re.findall(r"-?\d+", txt_clean)
        pred = nums[-1] if nums else ""
        return (pred == expected), pred
    if kind == "decimal":
        nums = re.findall(r"-?\d+(?:\.\d+)?", first_line)
        if not nums:
            nums = re.findall(r"-?\d+(?:\.\d+)?", txt_clean)
        pred = nums[0] if nums else ""
        return (pred == expected), pred
    if kind == "binary":
        bins = re.findall(r"[01]{4,}", first_line)
        if not bins:
            bins = re.findall(r"[01]{4,}", txt_clean)
        pred = bins[0] if bins else ""
        return (pred == expected), pred
    # word
    words = re.findall(r"[A-Za-z]+", first_line)
    if not words:
        words = re.findall(r"[A-Za-z]+", txt_clean)
    pred = words[0].lower() if words else ""
    if pred == expected.lower():
        return True, pred
    # Also accept exact singular/plural match for unit names like "ohms" vs "ohm"
    if expected.lower() == "ohm" and pred in ("ohm", "ohms"):
        return True, pred
    return False, pred


def load_wt2_chunks(
    tokenizer: Any,
    parquet_relpath: str,
    n_chunks: int = 32,
    seq_len: int = 512,
    cache_dir: str = "/tmp/wt2_cache",
) -> tuple[torch.Tensor, str]:
    """Download WikiText-2 parquet from HF Hub and build deterministic non-overlapping chunks."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    local_pq = hf_hub_download(
        repo_id=DATASET_ID,
        filename=parquet_relpath,
        repo_type="dataset",
        local_dir=cache_dir,
    )
    table = pq.read_table(local_pq, columns=["text"])
    texts = [t.strip() for t in table["text"].to_pylist() if isinstance(t, str) and t.strip()]
    joined = "\n\n".join(texts)
    needed = n_chunks * seq_len
    prefix_chars = max(500_000, needed * 12)
    sample_text = joined[:prefix_chars] if len(joined) > prefix_chars else joined
    token_ids = tokenizer.encode(sample_text, add_special_tokens=False)
    if len(token_ids) < needed and len(sample_text) < len(joined):
        token_ids = tokenizer.encode(joined, add_special_tokens=False)
    require(len(token_ids) >= needed, f"Not enough tokens in {parquet_relpath}: {len(token_ids)} < {needed}")
    arr = np.asarray(token_ids[:needed], dtype=np.int64).reshape(n_chunks, seq_len)
    split_sha = hashlib.sha256(arr.tobytes()).hexdigest()
    return torch.from_numpy(arr), split_sha


def get_submodule_by_path(layer: nn.Module, rel_path: str) -> nn.Linear:
    cur: Any = layer
    for part in rel_path.split("."):
        cur = getattr(cur, part)
    require(isinstance(cur, nn.Linear), f"Expected nn.Linear at {rel_path}, got {type(cur)}")
    return cur


def sha256_decoder_linears(model: nn.Module) -> str:
    """Exact bit-level SHA-256 across all physical decoder linear weights."""
    h = hashlib.sha256()
    for l_idx, layer in enumerate(model.model.layers):
        for rel in ALL_LAYER_LINEARS:
            w = get_submodule_by_path(layer, rel).weight.detach().to("cpu").contiguous()
            h.update(f"L{l_idx}:{rel}:{tuple(w.shape)}:{w.dtype}".encode("utf-8"))
            h.update(memoryview(w.view(torch.uint8).numpy()))
    return h.hexdigest()


def save_original_decoder_weights(model: nn.Module, path: Path) -> str:
    state: dict[str, torch.Tensor] = {}
    for l_idx, layer in enumerate(model.model.layers):
        for rel in ALL_LAYER_LINEARS:
            key = f"layers.{l_idx}.{rel}"
            state[key] = get_submodule_by_path(layer, rel).weight.detach().to("cpu").clone()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return sha256_decoder_linears(model)


def restore_original_decoder_weights(model: nn.Module, path: Path, expected_sha: str) -> None:
    state = torch.load(path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for l_idx, layer in enumerate(model.model.layers):
            for rel in ALL_LAYER_LINEARS:
                key = f"layers.{l_idx}.{rel}"
                lin = get_submodule_by_path(layer, rel)
                lin.weight.data.copy_(state[key].to(device=lin.weight.device, dtype=lin.weight.dtype))
    del state
    got_sha = sha256_decoder_linears(model)
    require(got_sha == expected_sha, f"Weight restoration SHA mismatch: {got_sha} != {expected_sha}")


def compute_effective_bpw(
    model: nn.Module,
    attn_bits: float,
    mlp_bits: float,
    group_size: int = 128,
) -> dict[str, float]:
    """Compute exact parameter-weighted effective bpw for decoder linears and full unique model."""
    scale_overhead = 16.0 / float(group_size)
    attn_eff = 16.0 if attn_bits >= 16.0 else (attn_bits + scale_overhead)
    mlp_eff = 16.0 if mlp_bits >= 16.0 else (mlp_bits + scale_overhead)

    attn_params = 0
    mlp_params = 0
    for layer in model.model.layers:
        for rel in ATTN_LINEARS:
            attn_params += int(get_submodule_by_path(layer, rel).weight.numel())
        for rel in MLP_LINEARS:
            mlp_params += int(get_submodule_by_path(layer, rel).weight.numel())
    total_unique = sum(int(p.numel()) for p in model.parameters())
    other_params = total_unique - attn_params - mlp_params
    dec_bpw = (attn_params * attn_eff + mlp_params * mlp_eff) / max(attn_params + mlp_params, 1)
    all_bpw = (attn_params * attn_eff + mlp_params * mlp_eff + other_params * 16.0) / max(total_unique, 1)
    return {
        "decoder_linear_bpw": round(dec_bpw, 4),
        "all_unique_params_bpw": round(all_bpw, 4),
        "attn_bpw": round(attn_eff, 4),
        "mlp_bpw": round(mlp_eff, 4),
    }


# ---------------------------------------------------------------------------
# Evaluation Helpers (WT2 Exact PPL/KLD/Top1 + 16 Prompts + Stage D3 Hooks)
# ---------------------------------------------------------------------------


def eval_wt2_with_exact_kld(
    model: nn.Module,
    eval_chunks: torch.Tensor,
    nvml_mon: NVMLPowerMonitor,
    device: torch.device,
    ref_h_loop2: list[torch.Tensor] | None = None,
    capture_ref_h: bool = False,
    capture_d3_count: int = 0,
    ref_d3_states: dict[str, list[torch.Tensor]] | None = None,
) -> tuple[dict[str, Any], list[torch.Tensor] | None, dict[str, Any] | None]:
    """Exact full-vocab PPL, KLD vs BF16, top-1 match, plus optional Stage D3 hidden-error capture."""
    n_chunks, seq_len = eval_chunks.shape
    total_nll = 0.0
    total_kld = 0.0
    total_top1 = 0
    total_pred_tokens = 0
    captured_h2: list[torch.Tensor] | None = [] if capture_ref_h else None

    # Optional Stage D3 capture (first capture_d3_count chunks)
    d3_accum_ref: dict[str, list[torch.Tensor]] | None = None
    d3_err_sq: np.ndarray | None = None
    d3_ref_sq: np.ndarray | None = None
    d3_dot: np.ndarray | None = None
    d3_q_sq: np.ndarray | None = None
    d3_loop_diff_sq = 0.0
    d3_loop1_sq = 0.0

    num_phys = len(model.model.layers)
    n_d3_slots = 2 * num_phys + 2  # 0..21 L1 layers, 22..43 L2 layers, 44 norm L1, 45 norm L2

    if capture_d3_count > 0 and ref_d3_states is None:
        d3_accum_ref = {f"slot_{s}": [] for s in range(n_d3_slots)}
    elif capture_d3_count > 0 and ref_d3_states is not None:
        d3_err_sq = np.zeros(n_d3_slots, dtype=np.float64)
        d3_ref_sq = np.zeros(n_d3_slots, dtype=np.float64)
        d3_dot = np.zeros(n_d3_slots, dtype=np.float64)
        d3_q_sq = np.zeros(n_d3_slots, dtype=np.float64)

    with torch.no_grad():
        for idx in range(n_chunks):
            inp = eval_chunks[idx : idx + 1].to(device)
            need_d3 = capture_d3_count > 0 and idx < capture_d3_count
            norm_outputs: list[torch.Tensor] = []
            layer_outputs_per_call: dict[int, list[torch.Tensor]] = {}
            handles = []

            def make_norm_hook():
                def _hook(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    norm_outputs.append(t.detach())
                return _hook

            handles.append(model.model.norm.register_forward_hook(make_norm_hook()))

            if need_d3:
                for l_idx, layer in enumerate(model.model.layers):
                    layer_outputs_per_call[l_idx] = []

                    def make_l_hook(li: int):
                        def _lhook(_mod, _inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            layer_outputs_per_call[li].append(t.detach().to("cpu", dtype=torch.bfloat16))
                        return _lhook

                    handles.append(layer.register_forward_hook(make_l_hook(l_idx)))

            try:
                _ = model.model(input_ids=inp, use_cache=False)
            finally:
                for hnd in handles:
                    hnd.remove()

            require(len(norm_outputs) == 2, f"Expected 2 norm outputs (num_loops=2), got {len(norm_outputs)}")
            h_loop1 = norm_outputs[0]
            h_loop2 = norm_outputs[1]

            if capture_ref_h and captured_h2 is not None:
                captured_h2.append(h_loop2.to("cpu", dtype=torch.bfloat16))

            logits_q = model.lm_head(h_loop2).float()
            shift_logits_q = logits_q[:, :-1, :]
            targets = inp[:, 1:]
            logp_q = F.log_softmax(shift_logits_q, dim=-1)
            nll_tok = -logp_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            total_nll += float(nll_tok.sum().double().item())
            n_tok = int(targets.numel())
            total_pred_tokens += n_tok
            nvml_mon.add_tokens(seq_len)

            if ref_h_loop2 is not None:
                h_ref_gpu = ref_h_loop2[idx].to(device=device, dtype=h_loop2.dtype)
                logits_ref = model.lm_head(h_ref_gpu).float()
                logp_ref = F.log_softmax(logits_ref[:, :-1, :], dim=-1)
                p_ref = torch.exp(logp_ref)
                kl_tok = torch.sum(p_ref * (logp_ref - logp_q), dim=-1).clamp_min(0.0)
                total_kld += float(kl_tok.sum().double().item())
                top1_match = (shift_logits_q.argmax(dim=-1) == logits_ref[:, :-1, :].argmax(dim=-1))
                total_top1 += int(top1_match.sum().item())
                del h_ref_gpu, logits_ref, logp_ref, p_ref, kl_tok

            if need_d3:
                h1_cpu = h_loop1.to("cpu", dtype=torch.bfloat16)
                h2_cpu = h_loop2.to("cpu", dtype=torch.bfloat16)
                d_loop = (h2_cpu.double() - h1_cpu.double())
                d3_loop_diff_sq += float(torch.sum(d_loop * d_loop).item())
                d3_loop1_sq += float(torch.sum(h1_cpu.double() * h1_cpu.double()).item())

                cur_slots: list[torch.Tensor] = [torch.empty(0)] * n_d3_slots
                for l_idx in range(num_phys):
                    calls = layer_outputs_per_call[l_idx]
                    require(len(calls) == 2, f"Layer {l_idx} expected 2 loop calls, got {len(calls)}")
                    cur_slots[l_idx] = calls[0]
                    cur_slots[num_phys + l_idx] = calls[1]
                cur_slots[2 * num_phys] = h1_cpu
                cur_slots[2 * num_phys + 1] = h2_cpu

                if d3_accum_ref is not None:
                    for s in range(n_d3_slots):
                        d3_accum_ref[f"slot_{s}"].append(cur_slots[s])
                elif (
                    ref_d3_states is not None
                    and d3_err_sq is not None
                    and d3_ref_sq is not None
                    and d3_dot is not None
                    and d3_q_sq is not None
                ):
                    for s in range(n_d3_slots):
                        ref_t = ref_d3_states[f"slot_{s}"][idx].double()
                        q_t = cur_slots[s].double()
                        diff = q_t - ref_t
                        d3_err_sq[s] += float(torch.sum(diff * diff).item())
                        d3_ref_sq[s] += float(torch.sum(ref_t * ref_t).item())
                        d3_q_sq[s] += float(torch.sum(q_t * q_t).item())
                        d3_dot[s] += float(torch.sum(q_t * ref_t).item())

            del logits_q, shift_logits_q, logp_q, norm_outputs, layer_outputs_per_call

    mean_nll = total_nll / max(total_pred_tokens, 1)
    metrics: dict[str, Any] = {
        "n_chunks": int(n_chunks),
        "seq_len": int(seq_len),
        "n_pred_tokens": int(total_pred_tokens),
        "wt2_nll": round(mean_nll, 6),
        "wt2_ppl": round(float(math.exp(min(mean_nll, 50.0))), 6),
    }
    if ref_h_loop2 is not None:
        metrics["wt2_kld_vs_bf16"] = round(total_kld / max(total_pred_tokens, 1), 6)
        metrics["top1_match_vs_bf16"] = round(total_top1 / max(total_pred_tokens, 1), 6)
    else:
        metrics["wt2_kld_vs_bf16"] = 0.0
        metrics["top1_match_vs_bf16"] = 1.0

    d3_payload: dict[str, Any] | None = None
    if d3_accum_ref is not None:
        d3_payload = {
            "ref_states": d3_accum_ref,
            "bf16_holonomy_loop_delta_ratio": round(
                math.sqrt(d3_loop_diff_sq / max(d3_loop1_sq, 1e-12)), 6
            ),
        }
    elif (
        d3_err_sq is not None
        and d3_ref_sq is not None
        and d3_dot is not None
        and d3_q_sq is not None
    ):
        rel_l2 = np.sqrt(d3_err_sq / np.maximum(d3_ref_sq, 1e-12))
        cos_sim = d3_dot / np.maximum(np.sqrt(d3_q_sq * d3_ref_sq), 1e-12)
        l1_errs = [round(float(x), 6) for x in rel_l2[:num_phys]]
        l2_errs = [round(float(x), 6) for x in rel_l2[num_phys : 2 * num_phys]]
        l1_cos = [round(float(x), 6) for x in cos_sim[:num_phys]]
        l2_cos = [round(float(x), 6) for x in cos_sim[num_phys : 2 * num_phys]]
        norm_l1_err = float(rel_l2[2 * num_phys])
        norm_l2_err = float(rel_l2[2 * num_phys + 1])
        per_phys_amp = [
            round(float(rel_l2[num_phys + i] / max(rel_l2[i], 1e-12)), 6)
            for i in range(num_phys)
        ]
        d3_payload = {
            "n_chunks": int(capture_d3_count),
            "n_tokens": int(capture_d3_count * seq_len),
            "loop1_layer_rel_l2": l1_errs,
            "loop2_layer_rel_l2": l2_errs,
            "loop1_layer_cosine": l1_cos,
            "loop2_layer_cosine": l2_cos,
            "per_physical_layer_amplification_l2_over_l1": per_phys_amp,
            "loop1_mean_rel_l2": round(float(np.mean(rel_l2[:num_phys])), 6),
            "loop2_mean_rel_l2": round(float(np.mean(rel_l2[num_phys : 2 * num_phys])), 6),
            "mean_amplification_l2_over_l1": round(
                float(np.mean(rel_l2[num_phys : 2 * num_phys]) / max(float(np.mean(rel_l2[:num_phys])), 1e-12)),
                6,
            ),
            "post_norm_loop1_rel_l2": round(norm_l1_err, 6),
            "post_norm_loop2_rel_l2": round(norm_l2_err, 6),
            "post_norm_amplification_l2_over_l1": round(norm_l2_err / max(norm_l1_err, 1e-12), 6),
            "post_norm_loop1_cosine": round(float(cos_sim[2 * num_phys]), 6),
            "post_norm_loop2_cosine": round(float(cos_sim[2 * num_phys + 1]), 6),
            "holonomy_loop_delta_ratio": round(
                math.sqrt(d3_loop_diff_sq / max(d3_loop1_sq, 1e-12)), 6
            ),
        }

    return metrics, captured_h2, d3_payload


def eval_exact_check_prompts(
    model: nn.Module,
    tokenizer: Any,
    nvml_mon: NVMLPowerMonitor,
    device: torch.device,
    use_cache: bool = True,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Run 16 deterministic held-out exact-check prompts with greedy decoding."""
    results: list[dict[str, Any]] = []
    n_correct = 0
    cat_counts: dict[str, list[int]] = {}

    with torch.no_grad():
        for item in EXACT_CHECK_PROMPTS:
            messages = [{"role": "user", "content": item["prompt"]}]
            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt_text = (
                    "<|im_start|>user\n"
                    + item["prompt"]
                    + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
            enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            prompt_len = int(input_ids.shape[1])

            out_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=use_cache,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
                eos_token_id=tokenizer.eos_token_id,
            )
            gen_ids = out_ids[0, prompt_len:]
            nvml_mon.add_tokens(int(out_ids.shape[1]))
            raw_out = tokenizer.decode(gen_ids, skip_special_tokens=True)
            ok, extracted = score_exact_answer(raw_out, item["expected"], item["kind"])
            if ok:
                n_correct += 1
            cat = item["category"]
            if cat not in cat_counts:
                cat_counts[cat] = [0, 0]
            cat_counts[cat][0] += int(ok)
            cat_counts[cat][1] += 1
            results.append(
                {
                    "id": item["id"],
                    "category": cat,
                    "expected": item["expected"],
                    "extracted": extracted,
                    "raw_output": raw_out.strip()[:120],
                    "correct": bool(ok),
                }
            )

    return {
        "n_prompts": len(EXACT_CHECK_PROMPTS),
        "n_correct": n_correct,
        "accuracy": round(n_correct / len(EXACT_CHECK_PROMPTS), 6),
        "by_category": {
            k: {"correct": v[0], "total": v[1], "accuracy": round(v[0] / max(v[1], 1), 6)}
            for k, v in sorted(cat_counts.items())
        },
        "use_cache": bool(use_cache),
        "items": results,
    }


# ---------------------------------------------------------------------------
# Stage D0: Census + BF16 Baseline + Exact DMO Verification
# ---------------------------------------------------------------------------


def collect_loop_logprobs(
    model: nn.Module,
    chunks: torch.Tensor,
    nvml_mon: NVMLPowerMonitor,
    device: torch.device,
) -> dict[str, Any]:
    """Capture Loop-1 and Loop-2 logit-lens target log-probabilities, KL(p2||p1), and hidden cosine."""
    n_chunks, seq_len = chunks.shape
    lp1_list: list[np.ndarray] = []
    lp2_list: list[np.ndarray] = []
    kl_2_to_1_sum = 0.0
    cos_h12_sum = 0.0
    n_pred = 0
    n_tok = 0

    with torch.no_grad():
        for idx in range(n_chunks):
            inp = chunks[idx : idx + 1].to(device)
            norm_outputs: list[torch.Tensor] = []

            def _hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                norm_outputs.append(t.detach())

            hnd = model.model.norm.register_forward_hook(_hook)
            try:
                _ = model.model(input_ids=inp, use_cache=False)
            finally:
                hnd.remove()

            require(len(norm_outputs) == 2, f"Expected 2 loop norm outputs, got {len(norm_outputs)}")
            h1, h2 = norm_outputs[0], norm_outputs[1]

            # Hidden-state cosine similarity between Loop 1 and Loop 2
            c_tok = F.cosine_similarity(h1.float(), h2.float(), dim=-1)
            cos_h12_sum += float(c_tok.sum().double().item())
            n_tok += int(c_tok.numel())

            targets = inp[:, 1:]
            logits1 = model.lm_head(h1).float()[:, :-1, :]
            logits2 = model.lm_head(h2).float()[:, :-1, :]
            logp1_all = F.log_softmax(logits1, dim=-1)
            logp2_all = F.log_softmax(logits2, dim=-1)

            p2 = torch.exp(logp2_all)
            kl_tok = torch.sum(p2 * (logp2_all - logp1_all), dim=-1).clamp_min(0.0)
            kl_2_to_1_sum += float(kl_tok.sum().double().item())

            lp1_t = logp1_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1).reshape(-1)
            lp2_t = logp2_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1).reshape(-1)
            lp1_list.append(lp1_t.double().cpu().numpy())
            lp2_list.append(lp2_t.double().cpu().numpy())
            n_pred += int(targets.numel())
            nvml_mon.add_tokens(seq_len)

            del logits1, logits2, logp1_all, logp2_all, p2, kl_tok

    lp1_arr = np.concatenate(lp1_list, axis=0)
    lp2_arr = np.concatenate(lp2_list, axis=0)
    nll1 = float(-np.mean(lp1_arr))
    nll2 = float(-np.mean(lp2_arr))
    return {
        "log_p1": lp1_arr,
        "log_p2": lp2_arr,
        "loop1_nll": round(nll1, 6),
        "loop1_ppl": round(float(math.exp(min(nll1, 50.0))), 6),
        "loop2_nll": round(nll2, 6),
        "loop2_ppl": round(float(math.exp(min(nll2, 50.0))), 6),
        "loop2_vs_loop1_nll_gain": round(nll1 - nll2, 6),
        "kl_loop2_to_loop1": round(kl_2_to_1_sum / max(n_pred, 1), 6),
        "hidden_cosine_loop1_vs_loop2": round(cos_h12_sum / max(n_tok, 1), 6),
    }


def run_stage_d0(
    model: nn.Module,
    tokenizer: Any,
    calib_chunks: torch.Tensor,
    calib_sha: str,
    eval_chunks: torch.Tensor,
    eval_sha: str,
    nvml_mon: NVMLPowerMonitor,
    device: torch.device,
    load_secs: float,
    d3_eval_chunks: int,
    out_dir: Path,
    meta_common: dict[str, Any],
) -> tuple[dict[str, Any], list[torch.Tensor], dict[str, Any], bool]:
    log("=== STAGE D0: Architecture & Loop Census + BF16 Baseline + Exact DMO Verification ===")
    cfg = model.config
    num_phys = len(model.model.layers)
    num_loops = int(getattr(cfg, "num_loops", 1))
    require(num_phys == 22, f"Expected 22 physical layers, got {num_phys}")
    require(num_loops == 2, f"Expected num_loops=2, got {num_loops}")

    # Exact parameter breakdown
    total_unique = sum(int(p.numel()) for p in model.parameters())
    embed_params = int(model.model.embed_tokens.weight.numel())
    lm_head_params = int(model.lm_head.weight.numel())
    final_norm_params = int(model.model.norm.weight.numel())
    dec_params = sum(int(p.numel()) for p in model.model.layers.parameters())
    dec_linear_params = 0
    attn_linear_params = 0
    mlp_linear_params = 0
    layer0_shapes: dict[str, list[int]] = {}
    for l_idx, layer in enumerate(model.model.layers):
        for rel in ALL_LAYER_LINEARS:
            w = get_submodule_by_path(layer, rel).weight
            n_el = int(w.numel())
            dec_linear_params += n_el
            if rel in ATTN_LINEARS:
                attn_linear_params += n_el
            else:
                mlp_linear_params += n_el
            if l_idx == 0:
                layer0_shapes[rel] = list(w.shape)

    effective_unrolled_params = embed_params + lm_head_params + final_norm_params + num_loops * dec_params

    # Live loop call verification
    call_counts = {"layer0": 0, "norm": 0}
    h1 = model.model.layers[0].register_forward_hook(lambda _m, _i, _o: call_counts.__setitem__("layer0", call_counts["layer0"] + 1))
    h2 = model.model.norm.register_forward_hook(lambda _m, _i, _o: call_counts.__setitem__("norm", call_counts["norm"] + 1))
    try:
        with torch.no_grad():
            _ = model.model(input_ids=eval_chunks[:1, :32].to(device), use_cache=False)
    finally:
        h1.remove()
        h2.remove()
    require(
        call_counts["layer0"] == num_loops and call_counts["norm"] == num_loops,
        f"Live loop call mismatch: {call_counts} vs num_loops={num_loops}",
    )

    # Verify generation cache path once
    use_cache_gen = True
    try:
        with torch.no_grad():
            test_inp = tokenizer("Hello", return_tensors="pt").to(device)
            _ = model.generate(
                **test_inp,
                max_new_tokens=4,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
            )
    except Exception as exc:
        log(f"DynamicCache generate fallback to use_cache=False ({type(exc).__name__}: {exc})")
        use_cache_gen = False

    # BF16 WT2 validation baseline + capture ref_h_loop2 & Stage D3 BF16 states
    wt2_bf16, ref_h_loop2, d3_ref_bundle = eval_wt2_with_exact_kld(
        model=model,
        eval_chunks=eval_chunks,
        nvml_mon=nvml_mon,
        device=device,
        ref_h_loop2=None,
        capture_ref_h=True,
        capture_d3_count=d3_eval_chunks,
        ref_d3_states=None,
    )
    require(ref_h_loop2 is not None and d3_ref_bundle is not None, "Failed to capture BF16 reference states")

    # Exact DMO verification on held-out eval + calibration-fitted optimal pi*
    log("Computing Loop-1 vs Loop-2 logit-lens & exact DMO Jensen-gap decomposition...")
    dmo_cal_raw = collect_loop_logprobs(model, calib_chunks, nvml_mon, device)
    pi1_star = fit_optimal_dmo_pi1(dmo_cal_raw["log_p1"], dmo_cal_raw["log_p2"])
    dmo_eval_raw = collect_loop_logprobs(model, eval_chunks, nvml_mon, device)

    dmo_eval_profiles = {
        "uniform_0p50_0p50": compute_dmo_identity_metrics(dmo_eval_raw["log_p1"], dmo_eval_raw["log_p2"], 0.50),
        "late_0p20_0p80": compute_dmo_identity_metrics(dmo_eval_raw["log_p1"], dmo_eval_raw["log_p2"], 0.20),
        "late_0p05_0p95": compute_dmo_identity_metrics(dmo_eval_raw["log_p1"], dmo_eval_raw["log_p2"], 0.05),
        "calib_fitted_pi_star": compute_dmo_identity_metrics(dmo_eval_raw["log_p1"], dmo_eval_raw["log_p2"], pi1_star),
    }
    max_dmo_err = max(v["identity_max_abs_err"] for v in dmo_eval_profiles.values())
    max_grad_err = max(v["grad_r1_fd_max_abs_err"] for v in dmo_eval_profiles.values())
    require(max_dmo_err < 1e-12, f"DMO identity error too high: {max_dmo_err}")

    # 16 exact-check prompts BF16 baseline
    prompts_bf16 = eval_exact_check_prompts(
        model=model,
        tokenizer=tokenizer,
        nvml_mon=nvml_mon,
        device=device,
        use_cache=use_cache_gen,
    )

    stage_d0 = {
        **meta_common,
        "stage": "D0",
        "ts_utc": utc_now_iso(),
        "elapsed_secs": elapsed_secs(),
        "load_secs": round(load_secs, 3),
        "host_mem_avail_gib": get_host_mem_available_gib(),
        "architecture_census": {
            "architectures": list(getattr(cfg, "architectures", [])),
            "model_type": str(getattr(cfg, "model_type", "")),
            "num_physical_layers": num_phys,
            "num_loops": num_loops,
            "effective_virtual_layers": num_phys * num_loops,
            "hidden_size": int(cfg.hidden_size),
            "intermediate_size": int(cfg.intermediate_size),
            "num_attention_heads": int(cfg.num_attention_heads),
            "num_key_value_heads": int(cfg.num_key_value_heads),
            "head_dim": int(cfg.head_dim),
            "vocab_size": int(cfg.vocab_size),
            "tie_word_embeddings": bool(cfg.tie_word_embeddings),
            "skip_loop_final_norm": bool(getattr(cfg, "skip_loop_final_norm", False)),
            "rope_theta": float(cfg.rope_theta),
            "max_position_embeddings": int(cfg.max_position_embeddings),
            "total_unique_params": total_unique,
            "effective_unrolled_params": effective_unrolled_params,
            "embed_tokens_params": embed_params,
            "lm_head_params": lm_head_params,
            "decoder_physical_params": dec_params,
            "decoder_linear_params": dec_linear_params,
            "attn_linear_params": attn_linear_params,
            "mlp_linear_params": mlp_linear_params,
            "layer0_linear_shapes": layer0_shapes,
            "live_forward_loop_calls_verified": call_counts,
        },
        "splits": {
            "calib_dataset": f"{DATASET_ID}:{WT2_TRAIN_PARQUET}",
            "calib_shape": list(calib_chunks.shape),
            "calib_tokens_sha256": calib_sha,
            "eval_dataset": f"{DATASET_ID}:{WT2_VAL_PARQUET}",
            "eval_shape": list(eval_chunks.shape),
            "eval_tokens_sha256": eval_sha,
            "disjoint_splits_verified": calib_sha != eval_sha,
        },
        "bf16_baseline": {
            "wt2_val": wt2_bf16,
            "prompts_16": prompts_bf16,
            "bf16_holonomy_loop_delta_ratio": d3_ref_bundle["bf16_holonomy_loop_delta_ratio"],
        },
        "dmo_verification": {
            "paper_ref": "arXiv:2612.14712",
            "calib_loop1_ppl": dmo_cal_raw["loop1_ppl"],
            "calib_loop2_ppl": dmo_cal_raw["loop2_ppl"],
            "calib_fitted_pi1_star": pi1_star,
            "eval_loop1_nll": dmo_eval_raw["loop1_nll"],
            "eval_loop1_ppl": dmo_eval_raw["loop1_ppl"],
            "eval_loop2_nll": dmo_eval_raw["loop2_nll"],
            "eval_loop2_ppl": dmo_eval_raw["loop2_ppl"],
            "eval_loop2_vs_loop1_nll_gain": dmo_eval_raw["loop2_vs_loop1_nll_gain"],
            "eval_kl_loop2_to_loop1": dmo_eval_raw["kl_loop2_to_loop1"],
            "eval_hidden_cosine_loop1_vs_loop2": dmo_eval_raw["hidden_cosine_loop1_vs_loop2"],
            "profiles_eval": dmo_eval_profiles,
            "max_jensen_identity_abs_err": max_dmo_err,
            "max_gradient_fd_abs_err": max_grad_err,
            "identity_machine_precision_pass": bool(max_dmo_err < 1e-12),
        },
        "nvml_telemetry": nvml_mon.snapshot(),
    }
    sha_d0 = write_sealed_json(out_dir / "striked_stageD0.json", stage_d0)
    log(
        f"STAGE D0 DONE (sha={sha_d0[:12]}): BF16 WT2_PPL={wt2_bf16['wt2_ppl']:.4f}, "
        f"Loop1_PPL={dmo_eval_raw['loop1_ppl']:.4f}, DMO_err={max_dmo_err:.2e}, "
        f"prompts={prompts_bf16['n_correct']}/{prompts_bf16['n_prompts']}"
    )
    return stage_d0, ref_h_loop2, d3_ref_bundle, use_cache_gen


# ---------------------------------------------------------------------------
# Stage D1: Loop-1 vs Loop-2 Activation Hessian Shift + Matched Split-Half Null
# ---------------------------------------------------------------------------


def run_stage_d1(
    model: nn.Module,
    calib_chunks: torch.Tensor,
    nvml_mon: NVMLPowerMonitor,
    device: torch.device,
    hessian_dir: Path,
    out_dir: Path,
    meta_common: dict[str, Any],
    a_rel: float = 0.15,
    layers_per_chunk: int = 2,
) -> dict[str, Any]:
    log("=== STAGE D1: Loop-1 vs Loop-2 Activation Hessian Shift + Matched Split-Half Null ===")
    hessian_dir.mkdir(parents=True, exist_ok=True)
    num_phys = len(model.model.layers)
    n_seqs, seq_len = calib_chunks.shape
    half_n = n_seqs // 2
    require(n_seqs % 2 == 0 and half_n >= 8, f"Expected even calib chunks >=16, got {n_seqs}")

    per_layer_records: list[dict[str, Any]] = []
    eigvalsh_check: dict[str, Any] = {}

    for start_l in range(0, num_phys, layers_per_chunk):
        chunk_layers = list(range(start_l, min(start_l + layers_per_chunk, num_phys)))
        # Allocate 4 split accumulators per (layer, site): H1_A, H1_B, H2_A, H2_B on GPU fp32
        accum: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        call_seen: dict[tuple[int, str], int] = {}
        current_half = ["A"]
        handles = []

        for l_idx in chunk_layers:
            layer = model.model.layers[l_idx]
            for site in SITES_ORDER:
                lin = get_submodule_by_path(layer, SITE_HOOK_LINEAR[site])
                d_in = int(lin.in_features)
                accum[(l_idx, site)] = {
                    "h1_a": torch.zeros((d_in, d_in), dtype=torch.float32, device=device),
                    "h1_b": torch.zeros((d_in, d_in), dtype=torch.float32, device=device),
                    "h2_a": torch.zeros((d_in, d_in), dtype=torch.float32, device=device),
                    "h2_b": torch.zeros((d_in, d_in), dtype=torch.float32, device=device),
                }
                call_seen[(l_idx, site)] = 0

                def make_pre_hook(li: int, st: str):
                    def _pre(_mod, inputs):
                        x = inputs[0].detach()
                        x2d = x.reshape(-1, x.shape[-1]).float()
                        pass_idx = call_seen[(li, st)]
                        call_seen[(li, st)] = pass_idx + 1
                        key = f"h{pass_idx + 1}_{current_half[0].lower()}"
                        accum[(li, st)][key].addmm_(x2d.t(), x2d)
                    return _pre

                handles.append(lin.register_forward_pre_hook(make_pre_hook(l_idx, site)))

        try:
            with torch.no_grad():
                for s_idx in range(n_seqs):
                    current_half[0] = "A" if s_idx < half_n else "B"
                    for k in call_seen:
                        call_seen[k] = 0
                    inp = calib_chunks[s_idx : s_idx + 1].to(device)
                    _ = model.model(input_ids=inp, use_cache=False)
                    nvml_mon.add_tokens(seq_len)
                    for k, cnt in call_seen.items():
                        require(cnt == 2, f"Expected 2 loop calls for {k}, got {cnt}")
        finally:
            for hnd in handles:
                hnd.remove()

        tok_half = float(half_n * seq_len)
        for l_idx in chunk_layers:
            layer_rec: dict[str, Any] = {"layer": l_idx, "sites": {}}
            to_save: dict[str, dict[str, torch.Tensor]] = {}
            for site in SITES_ORDER:
                bufs = accum.pop((l_idx, site))
                h1_a = bufs.pop("h1_a").div_(tok_half)
                h1_b = bufs.pop("h1_b").div_(tok_half)
                h2_a = bufs.pop("h2_a").div_(tok_half)
                h2_b = bufs.pop("h2_b").div_(tok_half)
                del bufs
                h1 = 0.5 * (h1_a + h1_b)
                h2 = 0.5 * (h2_a + h2_b)

                m_full = compute_hessian_pair_metrics(h1, h2, a_rel=a_rel)
                m_cross_matched_n = compute_hessian_pair_metrics(h1_a, h2_b, a_rel=a_rel)
                m_null_p1 = compute_hessian_pair_metrics(h1_a, h1_b, a_rel=a_rel)
                m_null_p2 = compute_hessian_pair_metrics(h2_a, h2_b, a_rel=a_rel)

                # Exact eigvalsh cross-check on layer 0 qkv (3072x3072)
                if l_idx == 0 and site == "qkv":
                    a_s = 0.5 * (h1 + h1.t())
                    b_s = 0.5 * (h2 + h2.t())
                    a_n = a_s / max(float(torch.diag(a_s).mean().item()), 1e-12)
                    b_n = b_s / max(float(torch.diag(b_s).mean().item()), 1e-12)
                    a_r = a_n + a_rel * torch.eye(a_n.shape[0], device=device)
                    l_chk = torch.linalg.cholesky(a_r)
                    linv_b = torch.linalg.solve_triangular(l_chk, b_n, upper=False)
                    sym_mat = torch.linalg.solve_triangular(l_chk, linv_b.t(), upper=False).t()
                    sym_mat = 0.5 * (sym_mat + sym_mat.t())
                    exact_lmax = float(torch.linalg.eigvalsh(sym_mat)[-1].item())
                    power_lmax = m_full["gen_cond_lmax_norm"]
                    rel_err = abs(exact_lmax - power_lmax) / max(exact_lmax, 1e-12)
                    eigvalsh_check = {
                        "layer": 0,
                        "site": "qkv",
                        "exact_eigvalsh_lmax": round(exact_lmax, 6),
                        "power_iter_lmax": round(power_lmax, 6),
                        "rel_err": round(rel_err, 8),
                    }
                    del a_s, b_s, a_n, b_n, a_r, l_chk, linv_b, sym_mat

                layer_rec["sites"][site] = {
                    "loop1_vs_loop2_full32": m_full,
                    "loop1A_vs_loop2B_matched16": m_cross_matched_n,
                    "null_loop1A_vs_loop1B_16": m_null_p1,
                    "null_loop2A_vs_loop2B_16": m_null_p2,
                    "shift_over_null_frob_norm_ratio": round(
                        m_cross_matched_n["rel_frob_trace_norm"]
                        / max(m_null_p1["rel_frob_trace_norm"], 1e-12),
                        4,
                    ),
                    "shift_over_null_gen_cond_ratio": round(
                        m_cross_matched_n["gen_cond_lmax_norm"]
                        / max(m_null_p1["gen_cond_lmax_norm"], 1e-12),
                        4,
                    ),
                }
                to_save[site] = {
                    "h1": h1.detach().to("cpu", dtype=torch.float32),
                    "h2": h2.detach().to("cpu", dtype=torch.float32),
                }
                del h1_a, h1_b, h2_a, h2_b, h1, h2
                torch.cuda.empty_cache()
            torch.save(to_save, hessian_dir / f"layer_{l_idx:02d}.pt")
            per_layer_records.append(layer_rec)
            del to_save

        del accum
        gc.collect()
        torch.cuda.empty_cache()
        log(f"Stage D1 progress: completed physical layers {chunk_layers[0]}..{chunk_layers[-1]}")

    # Aggregate summary across all 88 (layer, site) pairs and by site
    def summarize_sites(site_filter: str | None = None) -> dict[str, Any]:
        vals_full_frob = []
        vals_m16_frob = []
        vals_null_frob = []
        vals_full_cos = []
        vals_null_cos = []
        vals_full_gcond = []
        vals_m16_gcond = []
        vals_null_gcond = []
        vals_trace_ratio = []
        n_frob_exceed_2x = 0
        n_gcond_exceed_null = 0
        total = 0
        for rec in per_layer_records:
            for st, dat in rec["sites"].items():
                if site_filter is not None and st != site_filter:
                    continue
                total += 1
                f_frob = dat["loop1_vs_loop2_full32"]["rel_frob_trace_norm"]
                m_frob = dat["loop1A_vs_loop2B_matched16"]["rel_frob_trace_norm"]
                n_frob = dat["null_loop1A_vs_loop1B_16"]["rel_frob_trace_norm"]
                f_gc = dat["loop1_vs_loop2_full32"]["gen_cond_lmax_norm"]
                m_gc = dat["loop1A_vs_loop2B_matched16"]["gen_cond_lmax_norm"]
                n_gc = dat["null_loop1A_vs_loop1B_16"]["gen_cond_lmax_norm"]
                vals_full_frob.append(f_frob)
                vals_m16_frob.append(m_frob)
                vals_null_frob.append(n_frob)
                vals_full_cos.append(dat["loop1_vs_loop2_full32"]["cosine_sim"])
                vals_null_cos.append(dat["null_loop1A_vs_loop1B_16"]["cosine_sim"])
                vals_full_gcond.append(f_gc)
                vals_m16_gcond.append(m_gc)
                vals_null_gcond.append(n_gc)
                vals_trace_ratio.append(dat["loop1_vs_loop2_full32"]["trace_ratio_b_over_a"])
                if m_frob >= 2.0 * n_frob:
                    n_frob_exceed_2x += 1
                if m_gc > n_gc:
                    n_gcond_exceed_null += 1
        return {
            "count": total,
            "mean_rel_frob_norm_full32": round(float(np.mean(vals_full_frob)), 6),
            "median_rel_frob_norm_full32": round(float(np.median(vals_full_frob)), 6),
            "mean_rel_frob_norm_matched16": round(float(np.mean(vals_m16_frob)), 6),
            "mean_rel_frob_norm_null16": round(float(np.mean(vals_null_frob)), 6),
            "ratio_matched16_over_null16_frob": round(
                float(np.mean(vals_m16_frob) / max(float(np.mean(vals_null_frob)), 1e-12)), 4
            ),
            "mean_cosine_full32": round(float(np.mean(vals_full_cos)), 6),
            "mean_cosine_null16": round(float(np.mean(vals_null_cos)), 6),
            "mean_gen_cond_norm_full32": round(float(np.mean(vals_full_gcond)), 6),
            "max_gen_cond_norm_full32": round(float(np.max(vals_full_gcond)), 6),
            "mean_gen_cond_norm_matched16": round(float(np.mean(vals_m16_gcond)), 6),
            "mean_gen_cond_norm_null16": round(float(np.mean(vals_null_gcond)), 6),
            "ratio_matched16_over_null16_gen_cond": round(
                float(np.mean(vals_m16_gcond) / max(float(np.mean(vals_null_gcond)), 1e-12)), 4
            ),
            "mean_trace_ratio_l2_over_l1": round(float(np.mean(vals_trace_ratio)), 6),
            "frac_sites_frob_ge_2x_null": round(n_frob_exceed_2x / max(total, 1), 6),
            "frac_sites_gen_cond_gt_null": round(n_gcond_exceed_null / max(total, 1), 6),
        }

    agg_all = summarize_sites(None)
    agg_by_site = {st: summarize_sites(st) for st in SITES_ORDER}

    stage_d1 = {
        **meta_common,
        "stage": "D1",
        "ts_utc": utc_now_iso(),
        "elapsed_secs": elapsed_secs(),
        "host_mem_avail_gib": get_host_mem_available_gib(),
        "calib_seqs_total": int(n_seqs),
        "calib_seqs_per_half": int(half_n),
        "seq_len": int(seq_len),
        "ridge_a_rel": a_rel,
        "eigvalsh_vs_power_iter_check": eigvalsh_check,
        "aggregate_all_88_sites": agg_all,
        "aggregate_by_site": agg_by_site,
        "per_layer_sites": per_layer_records,
        "nvml_telemetry": nvml_mon.snapshot(),
    }
    sha_d1 = write_sealed_json(out_dir / "striked_stageD1.json", stage_d1)
    log(
        f"STAGE D1 DONE (sha={sha_d1[:12]}): mean_frob_matched16={agg_all['mean_rel_frob_norm_matched16']:.4f} "
        f"vs null16={agg_all['mean_rel_frob_norm_null16']:.4f} "
        f"({agg_all['ratio_matched16_over_null16_frob']:.2f}x), "
        f"gen_cond={agg_all['mean_gen_cond_norm_matched16']:.3f} vs null={agg_all['mean_gen_cond_norm_null16']:.3f}"
    )
    return stage_d1


# ---------------------------------------------------------------------------
# Stage D2 + D3: Quantization Showdown & Cross-Loop Error Amplification
# ---------------------------------------------------------------------------


def apply_quant_arm(
    model: nn.Module,
    method: str,
    bits: int,
    hessian_dir: Path,
    device: torch.device,
    group_size: int = 128,
    a_rel: float = 0.15,
    drq_alpha: float = 0.30,
    drq_beta: float = 0.10,
    drq_rounds: int = 3,
    drq_max_cal_inc: float = 0.03,
    quantize_attn: bool = True,
    quantize_mlp: bool = True,
    cached_scales: dict[str, torch.Tensor] | None = None,
    drq_refine_in_place: bool = False,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Quantize decoder linears layer-by-layer (low VRAM) and return telemetry + scales."""
    t0 = time.monotonic()
    scales_out: dict[str, torch.Tensor] = {}
    drq_agg = {
        "n_matrices_refined": 0,
        "n_matrices_improved": 0,
        "mean_cal_mse_rel_delta": 0.0,
        "mean_rayleigh_lmax_rel_delta": 0.0,
        "mean_drq_obj_rel_delta": 0.0,
        "total_rows_updated": 0,
        "total_pair_updates": 0,
    }
    cal_deltas: list[float] = []
    lam_deltas: list[float] = []
    obj_deltas: list[float] = []
    damping_used: list[float] = []

    target_rels: list[str] = []
    if quantize_attn:
        target_rels.extend(ATTN_LINEARS)
    if quantize_mlp:
        target_rels.extend(MLP_LINEARS)

    num_phys = len(model.model.layers)
    for l_idx in range(num_phys):
        layer = model.model.layers[l_idx]
        if method == "rtn":
            with torch.no_grad():
                for rel in target_rels:
                    lin = get_submodule_by_path(layer, rel)
                    lin.weight.data.copy_(rtn_symmetric_2d(lin.weight.data, bits=bits, group_size=group_size))
            continue

        h_bundle = torch.load(hessian_dir / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True)
        needed_sites = sorted({LINEAR_TO_SITE[rel] for rel in target_rels})

        # Precompute per-site Hessian + Cholesky (or Tikhonov L_c for DRQ)
        site_h: dict[str, torch.Tensor] = {}
        site_chol: dict[str, torch.Tensor | None] = {}
        site_hnorm: dict[str, torch.Tensor] = {}
        site_lc: dict[str, torch.Tensor] = {}

        for st in needed_sites:
            h1 = h_bundle[st]["h1"].to(device=device, dtype=torch.float32)
            if method == "pcwsc_p1":
                h_use = h1
            else:
                h2 = h_bundle[st]["h2"].to(device=device, dtype=torch.float32)
                h_use = 0.5 * (h1 + h2)
                del h2
            site_h[st] = h_use
            if not drq_refine_in_place:
                chol, damp = build_pcwsc_chol(h_use, a_rel=a_rel)
                site_chol[st] = chol
                damping_used.append(damp)
            if method == "pcwsc_drq":
                h_n, l_c = build_tikhonov_factor(h_use, beta=drq_beta)
                site_hnorm[st] = h_n
                site_lc[st] = l_c

        with torch.no_grad():
            for rel in target_rels:
                st = LINEAR_TO_SITE[rel]
                lin = get_submodule_by_path(layer, rel)
                key = f"layers.{l_idx}.{rel}"

                if drq_refine_in_place:
                    # lin.weight already holds Q3_pcwsc_joint; original W loaded from backup by caller?
                    # Caller passes original weights in cached_scales? No: better to keep W_orig cleanly!
                    raise RuntimeError("drq_refine_in_place requires original weight reference")

                w_orig = lin.weight.data
                chol = site_chol[st]
                if chol is None:
                    q_base = rtn_symmetric_2d(w_orig, bits=bits, group_size=group_size)
                    qmax = float((1 << (bits - 1)) - 1)
                    wg = w_orig.float().reshape(w_orig.shape[0], -1, group_size)
                    sc = (
                        (wg.abs().amax(dim=-1) / qmax)
                        .clamp_min(1e-8)
                        .to(torch.float16)
                        .float()
                        .clamp_min(1e-7)
                    )
                else:
                    q_base, sc = pcwsc_symmetric_from_chol(
                        w_orig, chol, bits=bits, group_size=group_size, block_size=group_size
                    )

                if method == "pcwsc_drq":
                    q_final, dstats = drq_refine_symmetric(
                        w=w_orig,
                        q_init=q_base,
                        scales=sc,
                        h_norm=site_hnorm[st],
                        l_c=site_lc[st],
                        bits=bits,
                        group_size=group_size,
                        alpha=drq_alpha,
                        max_rounds=drq_rounds,
                        max_cal_inc=drq_max_cal_inc,
                    )
                    lin.weight.data.copy_(q_final)
                    drq_agg["n_matrices_refined"] += 1
                    if dstats["accepted_rounds"] > 0:
                        drq_agg["n_matrices_improved"] += 1
                    cal_deltas.append(dstats["cal_mse_rel_delta"])
                    lam_deltas.append(dstats["rayleigh_lmax_rel_delta"])
                    obj_deltas.append(dstats["drq_obj_rel_delta"])
                    drq_agg["total_rows_updated"] += int(dstats["rows_updated"])
                    drq_agg["total_pair_updates"] += int(dstats["pair_updates"])
                else:
                    lin.weight.data.copy_(q_base)
                scales_out[key] = sc.detach().to("cpu")

        del h_bundle, site_h, site_chol, site_hnorm, site_lc
        torch.cuda.empty_cache()

    if cal_deltas:
        drq_agg["mean_cal_mse_rel_delta"] = round(float(np.mean(cal_deltas)), 6)
        drq_agg["mean_rayleigh_lmax_rel_delta"] = round(float(np.mean(lam_deltas)), 6)
        drq_agg["mean_drq_obj_rel_delta"] = round(float(np.mean(obj_deltas)), 6)

    info: dict[str, Any] = {
        "quant_secs": round(time.monotonic() - t0, 2),
        "n_matrices_quantized": len(target_rels) * num_phys,
        "quantize_attn": bool(quantize_attn),
        "quantize_mlp": bool(quantize_mlp),
    }
    if damping_used:
        info["max_ridge_a_rel_used"] = round(float(max(damping_used)), 4)
    if method == "pcwsc_drq":
        info["drq_refinement_stats"] = drq_agg
    return info, scales_out


def apply_drq_from_q3_and_orig(
    model: nn.Module,
    orig_weights_path: Path,
    q3_scales: dict[str, torch.Tensor],
    bits: int,
    hessian_dir: Path,
    device: torch.device,
    group_size: int = 128,
    drq_alpha: float = 0.30,
    drq_beta: float = 0.10,
    drq_rounds: int = 3,
    drq_max_cal_inc: float = 0.03,
) -> dict[str, Any]:
    """Apply exact DRQ refinement directly on top of already-computed Q3_pcwsc_joint weights & scales."""
    t0 = time.monotonic()
    orig_state = torch.load(orig_weights_path, map_location="cpu", weights_only=True)
    drq_agg = {
        "n_matrices_refined": 0,
        "n_matrices_improved": 0,
        "mean_cal_mse_rel_delta": 0.0,
        "mean_rayleigh_lmax_rel_delta": 0.0,
        "mean_drq_obj_rel_delta": 0.0,
        "total_rows_updated": 0,
        "total_pair_updates": 0,
    }
    cal_deltas: list[float] = []
    lam_deltas: list[float] = []
    obj_deltas: list[float] = []

    num_phys = len(model.model.layers)
    for l_idx in range(num_phys):
        layer = model.model.layers[l_idx]
        h_bundle = torch.load(hessian_dir / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True)
        site_hnorm: dict[str, torch.Tensor] = {}
        site_lc: dict[str, torch.Tensor] = {}
        for st in SITES_ORDER:
            h_joint = 0.5 * (
                h_bundle[st]["h1"].to(device=device, dtype=torch.float32)
                + h_bundle[st]["h2"].to(device=device, dtype=torch.float32)
            )
            h_n, l_c = build_tikhonov_factor(h_joint, beta=drq_beta)
            site_hnorm[st] = h_n
            site_lc[st] = l_c
            del h_joint

        with torch.no_grad():
            for rel in ALL_LAYER_LINEARS:
                st = LINEAR_TO_SITE[rel]
                lin = get_submodule_by_path(layer, rel)
                key = f"layers.{l_idx}.{rel}"
                w_orig = orig_state[key].to(device=device, dtype=lin.weight.dtype)
                q_init = lin.weight.data
                sc = q3_scales[key].to(device=device, dtype=torch.float32)
                q_final, dstats = drq_refine_symmetric(
                    w=w_orig,
                    q_init=q_init,
                    scales=sc,
                    h_norm=site_hnorm[st],
                    l_c=site_lc[st],
                    bits=bits,
                    group_size=group_size,
                    alpha=drq_alpha,
                    max_rounds=drq_rounds,
                    max_cal_inc=drq_max_cal_inc,
                )
                lin.weight.data.copy_(q_final)
                drq_agg["n_matrices_refined"] += 1
                if dstats["accepted_rounds"] > 0:
                    drq_agg["n_matrices_improved"] += 1
                cal_deltas.append(dstats["cal_mse_rel_delta"])
                lam_deltas.append(dstats["rayleigh_lmax_rel_delta"])
                obj_deltas.append(dstats["drq_obj_rel_delta"])
                drq_agg["total_rows_updated"] += int(dstats["rows_updated"])
                drq_agg["total_pair_updates"] += int(dstats["pair_updates"])
                del w_orig, sc

        del h_bundle, site_hnorm, site_lc
        torch.cuda.empty_cache()

    del orig_state
    if cal_deltas:
        drq_agg["mean_cal_mse_rel_delta"] = round(float(np.mean(cal_deltas)), 6)
        drq_agg["mean_rayleigh_lmax_rel_delta"] = round(float(np.mean(lam_deltas)), 6)
        drq_agg["mean_drq_obj_rel_delta"] = round(float(np.mean(obj_deltas)), 6)

    return {
        "quant_secs": round(time.monotonic() - t0, 2),
        "n_matrices_quantized": len(ALL_LAYER_LINEARS) * num_phys,
        "quantize_attn": True,
        "quantize_mlp": True,
        "refined_from_q3_in_place": True,
        "drq_refinement_stats": drq_agg,
    }


def restore_attn_only_to_bf16(model: nn.Module, orig_weights_path: Path) -> None:
    """Restore only attention q/k/v/o projections to exact BF16 (leaves MLP quantized in place)."""
    orig_state = torch.load(orig_weights_path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for l_idx, layer in enumerate(model.model.layers):
            for rel in ATTN_LINEARS:
                key = f"layers.{l_idx}.{rel}"
                lin = get_submodule_by_path(layer, rel)
                lin.weight.data.copy_(orig_state[key].to(device=lin.weight.device, dtype=lin.weight.dtype))
    del orig_state


# ---------------------------------------------------------------------------
# CPU Self-Test Mode (Zero Weights Loaded)
# ---------------------------------------------------------------------------


def run_cpu_selftest() -> None:
    set_all_seeds(42)
    m, n = 128, 256
    u_mat, _ = torch.linalg.qr(torch.randn(n, n))
    eig = torch.arange(1, n + 1, dtype=torch.float32).pow(-1.5)
    eig = eig / eig.mean()
    h1 = (u_mat * eig.unsqueeze(0)) @ u_mat.t()
    u2, _ = torch.linalg.qr(u_mat + 0.3 * torch.randn(n, n))
    h2 = (u2 * eig.unsqueeze(0)) @ u2.t()
    w = torch.randn(m, n) * 0.05

    q_rtn = rtn_symmetric_2d(w, bits=3, group_size=128)
    require(q_rtn.shape == w.shape and torch.isfinite(q_rtn).all().item(), "RTN failed")

    chol, damp = build_pcwsc_chol(0.5 * (h1 + h2), a_rel=0.15)
    require(chol is not None and damp > 0.0, "PC-WSC chol failed")
    q_pc, sc = pcwsc_symmetric_from_chol(w, chol, bits=3, group_size=128, block_size=128)
    require(q_pc.shape == w.shape and sc.shape == (m, n // 128), "PC-WSC shape mismatch")

    h_n, l_c = build_tikhonov_factor(0.5 * (h1 + h2), beta=0.10)
    q_drq, stats = drq_refine_symmetric(w, q_pc, sc, h_n, l_c, bits=3, group_size=128, alpha=0.30, max_rounds=3)
    require(q_drq.shape == w.shape and stats["drq_obj_final"] <= stats["drq_obj_init"] + 1e-9, "DRQ failed")

    # DMO exact identity check
    rng = np.random.default_rng(42)
    lp1 = -rng.uniform(0.1, 8.0, size=512)
    lp2 = -rng.uniform(0.1, 8.0, size=512)
    dmo = compute_dmo_identity_metrics(lp1, lp2, 0.35)
    require(dmo["identity_max_abs_err"] < 1e-12, f"DMO identity err {dmo['identity_max_abs_err']}")
    require(dmo["grad_r1_fd_max_abs_err"] < 1e-8, f"DMO grad err {dmo['grad_r1_fd_max_abs_err']}")

    # Stage D1 metric check
    hm = compute_hessian_pair_metrics(h1, h2, a_rel=0.15)
    require(hm["rel_frob_trace_norm"] > 0.0 and hm["gen_cond_lmax_norm"] > 0.0, "Hessian metrics failed")

    # Prompt scorer check
    for item in EXACT_CHECK_PROMPTS:
        ok, _ = score_exact_answer(item["expected"], item["expected"], item["kind"])
        require(ok, f"Scorer self-check failed on {item['id']}")

    print(
        json.dumps(
            {
                "cpu_selftest": "PASS",
                "dmo_identity_max_abs_err": dmo["identity_max_abs_err"],
                "dmo_grad_fd_max_abs_err": dmo["grad_r1_fd_max_abs_err"],
                "drq_obj_rel_delta": stats["drq_obj_rel_delta"],
                "drq_rayleigh_rel_delta": stats["rayleigh_lmax_rel_delta"],
                "hessian_rel_frob_norm": hm["rel_frob_trace_norm"],
                "n_prompts": len(EXACT_CHECK_PROMPTS),
            },
            indent=2,
            sort_keys=True,
        )
    )


# ---------------------------------------------------------------------------
# Main GPU Benchmark Orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Nanbeige4.3-3B Dual-Loop PC-WSC + DRQ + DMO Benchmark")
    parser.add_argument("--out-dir", type=str, default="/tmp/striked_receipts")
    parser.add_argument("--work-dir", type=str, default="/tmp/striked_work")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calib-chunks", type=int, default=32)
    parser.add_argument("--eval-chunks", type=int, default=32)
    parser.add_argument("--d3-chunks", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--a-rel", type=float, default=0.15)
    parser.add_argument("--drq-alpha", type=float, default=0.30)
    parser.add_argument("--drq-beta", type=float, default=0.10)
    parser.add_argument("--drq-rounds", type=int, default=3)
    parser.add_argument("--drq-max-cal-inc", type=float, default=0.03)
    parser.add_argument("--prereg-sha256", type=str, default="")
    parser.add_argument("--max-wall-mins", type=float, default=36.0)
    parser.add_argument("--cpu-selftest", action="store_true")
    args = parser.parse_args()

    if args.cpu_selftest:
        run_cpu_selftest()
        return

    set_all_seeds(args.seed)
    require(torch.cuda.is_available(), "CUDA GPU is required for benchmark run")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _ = torch.empty(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    hessian_dir = work_dir / "hessians"
    orig_weights_path = work_dir / "orig_decoder_weights.pt"

    script_sha = sha256_file(Path(__file__).resolve())
    nvml_mon = NVMLPowerMonitor(device_index=0, sample_hz=10.0)
    nvml_mon.start()

    import transformers

    meta_common = {
        "benchmark": "nanbeige43_3b_dual_loop_quantization",
        "model_id": MODEL_ID,
        "model_license": "apache-2.0",
        "seed": int(args.seed),
        "script_sha256": script_sha,
        "prereg_sha256": args.prereg_sha256,
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "cuda_version": str(torch.version.cuda),
        "group_size": int(args.group_size),
        "pcwsc_a_rel": float(args.a_rel),
        "drq_alpha": float(args.drq_alpha),
        "drq_beta": float(args.drq_beta),
        "drq_rounds": int(args.drq_rounds),
        "drq_max_cal_inc": float(args.drq_max_cal_inc),
    }

    log(f"Loading tokenizer & BF16 model {MODEL_ID} (transformers={transformers.__version__}, torch={torch.__version__})")
    t_load0 = time.monotonic()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()
    load_secs = time.monotonic() - t_load0
    log(
        f"Loaded {MODEL_ID} in {load_secs:.2f}s | VRAM={torch.cuda.memory_allocated(device)/(1024**3):.2f} GiB | "
        f"HostMemAvail={get_host_mem_available_gib():.2f} GiB"
    )

    # Save exact BF16 decoder linear weights to local SSD for bit-exact restoration between arms
    orig_sha = save_original_decoder_weights(model, orig_weights_path)
    log(f"Saved original BF16 decoder linear weights (sha={orig_sha[:16]})")

    # Load strictly disjoint WikiText-2 train (calibration) & validation (held-out eval)
    calib_chunks, calib_sha = load_wt2_chunks(
        tokenizer, WT2_TRAIN_PARQUET, n_chunks=args.calib_chunks, seq_len=args.seq_len, cache_dir=str(work_dir / "wt2")
    )
    eval_chunks, eval_sha = load_wt2_chunks(
        tokenizer, WT2_VAL_PARQUET, n_chunks=args.eval_chunks, seq_len=args.seq_len, cache_dir=str(work_dir / "wt2")
    )
    require(calib_sha != eval_sha, "Calibration and evaluation splits must be disjoint")

    # Stage D0
    stage_d0, ref_h_loop2, d3_ref_bundle, use_cache_gen = run_stage_d0(
        model=model,
        tokenizer=tokenizer,
        calib_chunks=calib_chunks,
        calib_sha=calib_sha,
        eval_chunks=eval_chunks,
        eval_sha=eval_sha,
        nvml_mon=nvml_mon,
        device=device,
        load_secs=load_secs,
        d3_eval_chunks=args.d3_chunks,
        out_dir=out_dir,
        meta_common=meta_common,
    )

    # Stage D1
    stage_d1 = run_stage_d1(
        model=model,
        calib_chunks=calib_chunks,
        nvml_mon=nvml_mon,
        device=device,
        hessian_dir=hessian_dir,
        out_dir=out_dir,
        meta_common=meta_common,
        a_rel=args.a_rel,
        layers_per_chunk=2,
    )

    # Stage D2 + in-line Stage D3 tracking
    log("=== STAGE D2: Head-to-Head 4-bit & 3-bit Quantization Showdown ===")
    d2_arms: dict[str, Any] = {
        "Q0_bf16": {
            "bits": 16,
            "method": "bf16",
            "effective_bpw": compute_effective_bpw(model, 16.0, 16.0, args.group_size),
            "wt2_val": stage_d0["bf16_baseline"]["wt2_val"],
            "prompts_16": stage_d0["bf16_baseline"]["prompts_16"],
            "quant_info": {"quant_secs": 0.0, "n_matrices_quantized": 0},
        }
    }
    d3_arms: dict[str, Any] = {}
    ref_d3_states = d3_ref_bundle["ref_states"]

    def flush_d2_checkpoint() -> str:
        payload = {
            **meta_common,
            "stage": "D2",
            "ts_utc": utc_now_iso(),
            "elapsed_secs": elapsed_secs(),
            "orig_decoder_weights_sha256": orig_sha,
            "arms": d2_arms,
            "nvml_telemetry": nvml_mon.snapshot(),
        }
        return write_sealed_json(out_dir / "striked_stageD2.json", payload)

    def eval_and_record_arm(
        arm_name: str,
        bits: int,
        method: str,
        attn_bits: float,
        mlp_bits: float,
        quant_info: dict[str, Any],
        capture_d3: bool = False,
    ) -> None:
        wt2_m, _, d3_m = eval_wt2_with_exact_kld(
            model=model,
            eval_chunks=eval_chunks,
            nvml_mon=nvml_mon,
            device=device,
            ref_h_loop2=ref_h_loop2,
            capture_ref_h=False,
            capture_d3_count=args.d3_chunks if capture_d3 else 0,
            ref_d3_states=ref_d3_states if capture_d3 else None,
        )
        pr_m = eval_exact_check_prompts(
            model=model,
            tokenizer=tokenizer,
            nvml_mon=nvml_mon,
            device=device,
            use_cache=use_cache_gen,
        )
        d2_arms[arm_name] = {
            "bits": bits,
            "method": method,
            "effective_bpw": compute_effective_bpw(model, attn_bits, mlp_bits, args.group_size),
            "wt2_val": wt2_m,
            "prompts_16": pr_m,
            "quant_info": quant_info,
        }
        if capture_d3 and d3_m is not None:
            d3_arms[arm_name] = d3_m
        flush_d2_checkpoint()
        log(
            f"ARM {arm_name:24s}: PPL={wt2_m['wt2_ppl']:.4f} | KLD={wt2_m['wt2_kld_vs_bf16']:.5f} | "
            f"Top1={wt2_m['top1_match_vs_bf16']:.4f} | Prompts={pr_m['n_correct']}/{pr_m['n_prompts']} | "
            f"q_secs={quant_info['quant_secs']}s"
        )

    # 1. Q1_rtn_4b
    restore_original_decoder_weights(model, orig_weights_path, orig_sha)
    qinfo, _ = apply_quant_arm(model, "rtn", 4, hessian_dir, device, group_size=args.group_size)
    eval_and_record_arm("Q1_rtn_4b", 4, "rtn", 4.0, 4.0, qinfo, capture_d3=False)

    # 2. Q1_rtn_3b (+ Stage D3 capture)
    restore_original_decoder_weights(model, orig_weights_path, orig_sha)
    qinfo, _ = apply_quant_arm(model, "rtn", 3, hessian_dir, device, group_size=args.group_size)
    eval_and_record_arm("Q1_rtn_3b", 3, "rtn", 3.0, 3.0, qinfo, capture_d3=True)

    # 3. Q2_pcwsc_p1_4b
    restore_original_decoder_weights(model, orig_weights_path, orig_sha)
    qinfo, _ = apply_quant_arm(model, "pcwsc_p1", 4, hessian_dir, device, group_size=args.group_size, a_rel=args.a_rel)
    eval_and_record_arm("Q2_pcwsc_p1_4b", 4, "pcwsc_p1", 4.0, 4.0, qinfo, capture_d3=False)

    # 4. Q2_pcwsc_p1_3b
    restore_original_decoder_weights(model, orig_weights_path, orig_sha)
    qinfo, _ = apply_quant_arm(model, "pcwsc_p1", 3, hessian_dir, device, group_size=args.group_size, a_rel=args.a_rel)
    eval_and_record_arm("Q2_pcwsc_p1_3b", 3, "pcwsc_p1", 3.0, 3.0, qinfo, capture_d3=False)

    # 5. Q3_pcwsc_joint_4b -> 6. Q4_pcwsc_drq_4b (in-place DRQ refinement from Q3!)
    restore_original_decoder_weights(model, orig_weights_path, orig_sha)
    qinfo_q3_4b, q3_scales_4b = apply_quant_arm(
        model, "pcwsc_joint", 4, hessian_dir, device, group_size=args.group_size, a_rel=args.a_rel
    )
    eval_and_record_arm("Q3_pcwsc_joint_4b", 4, "pcwsc_joint", 4.0, 4.0, qinfo_q3_4b, capture_d3=False)

    qinfo_q4_4b = apply_drq_from_q3_and_orig(
        model=model,
        orig_weights_path=orig_weights_path,
        q3_scales=q3_scales_4b,
        bits=4,
        hessian_dir=hessian_dir,
        device=device,
        group_size=args.group_size,
        drq_alpha=args.drq_alpha,
        drq_beta=args.drq_beta,
        drq_rounds=args.drq_rounds,
        drq_max_cal_inc=args.drq_max_cal_inc,
    )
    del q3_scales_4b
    eval_and_record_arm("Q4_pcwsc_drq_4b", 4, "pcwsc_joint_drq", 4.0, 4.0, qinfo_q4_4b, capture_d3=False)

    # 7. Q3_pcwsc_joint_3b (+ Stage D3) -> 8. Q4_pcwsc_drq_3b (+ Stage D3) -> 9. Q5_ablation_control_3b (Attn BF16 + Q4 MLP)
    restore_original_decoder_weights(model, orig_weights_path, orig_sha)
    qinfo_q3_3b, q3_scales_3b = apply_quant_arm(
        model, "pcwsc_joint", 3, hessian_dir, device, group_size=args.group_size, a_rel=args.a_rel
    )
    eval_and_record_arm("Q3_pcwsc_joint_3b", 3, "pcwsc_joint", 3.0, 3.0, qinfo_q3_3b, capture_d3=True)

    qinfo_q4_3b = apply_drq_from_q3_and_orig(
        model=model,
        orig_weights_path=orig_weights_path,
        q3_scales=q3_scales_3b,
        bits=3,
        hessian_dir=hessian_dir,
        device=device,
        group_size=args.group_size,
        drq_alpha=args.drq_alpha,
        drq_beta=args.drq_beta,
        drq_rounds=args.drq_rounds,
        drq_max_cal_inc=args.drq_max_cal_inc,
    )
    del q3_scales_3b
    eval_and_record_arm("Q4_pcwsc_drq_3b", 3, "pcwsc_joint_drq", 3.0, 3.0, qinfo_q4_3b, capture_d3=True)

    # 9. Q5_ablation_control_3b: pin attention q/k/v/o at BF16 while keeping Q4_pcwsc_drq_3b MLP weights!
    t_q5 = time.monotonic()
    restore_attn_only_to_bf16(model, orig_weights_path)
    qinfo_q5 = {
        "quant_secs": round(time.monotonic() - t_q5, 2),
        "n_matrices_quantized": len(MLP_LINEARS) * len(model.model.layers),
        "quantize_attn": False,
        "quantize_mlp": True,
        "mlp_source": "Q4_pcwsc_drq_3b",
        "attn_precision": "bfloat16",
    }
    eval_and_record_arm("Q5_ablation_control_3b", 3, "attn_bf16_mlp_pcwsc_drq", 16.0, 3.0, qinfo_q5, capture_d3=False)

    # Final zero-drift restoration verification
    restore_original_decoder_weights(model, orig_weights_path, orig_sha)
    final_sha = sha256_decoder_linears(model)
    require(final_sha == orig_sha, f"Final weight SHA drift: {final_sha} != {orig_sha}")

    # Flush Stage D3 receipt
    log("=== STAGE D3: Writing Cross-Loop Error Amplification / Holonomy Receipt ===")
    stage_d3 = {
        **meta_common,
        "stage": "D3",
        "ts_utc": utc_now_iso(),
        "elapsed_secs": elapsed_secs(),
        "bf16_holonomy_loop_delta_ratio": d3_ref_bundle["bf16_holonomy_loop_delta_ratio"],
        "arms": d3_arms,
        "nvml_telemetry": nvml_mon.snapshot(),
    }
    sha_d3 = write_sealed_json(out_dir / "striked_stageD3.json", stage_d3)
    log(f"STAGE D3 DONE (sha={sha_d3[:12]})")

    # Evaluate preregistered gates objectively (zero post-hoc threshold edits!)
    kld = {name: arm["wt2_val"]["wt2_kld_vs_bf16"] for name, arm in d2_arms.items()}
    ppl = {name: arm["wt2_val"]["wt2_ppl"] for name, arm in d2_arms.items()}
    acc = {name: arm["prompts_16"]["n_correct"] for name, arm in d2_arms.items()}

    d1_agg = stage_d1["aggregate_all_88_sites"]
    d2_joint_vs_p1_3b_rel_kld_reduction = (
        (kld["Q2_pcwsc_p1_3b"] - kld["Q3_pcwsc_joint_3b"]) / max(kld["Q2_pcwsc_p1_3b"], 1e-12)
    )
    d2_joint_vs_p1_4b_rel_kld_reduction = (
        (kld["Q2_pcwsc_p1_4b"] - kld["Q3_pcwsc_joint_4b"]) / max(kld["Q2_pcwsc_p1_4b"], 1e-12)
    )
    d2_drq_vs_joint_3b_rel_kld_reduction = (
        (kld["Q3_pcwsc_joint_3b"] - kld["Q4_pcwsc_drq_3b"]) / max(kld["Q3_pcwsc_joint_3b"], 1e-12)
    )
    d2_drq_vs_joint_4b_rel_kld_reduction = (
        (kld["Q3_pcwsc_joint_4b"] - kld["Q4_pcwsc_drq_4b"]) / max(kld["Q3_pcwsc_joint_4b"], 1e-12)
    )

    gate_outcomes = {
        "gate_D0_loop_and_dmo_exact": bool(
            stage_d0["dmo_verification"]["identity_machine_precision_pass"]
            and stage_d0["architecture_census"]["num_physical_layers"] == 22
            and stage_d0["architecture_census"]["num_loops"] == 2
        ),
        "gate_D1_hessian_shift_exceeds_null": bool(
            d1_agg["ratio_matched16_over_null16_frob"] >= 1.5
            and d1_agg["mean_gen_cond_norm_matched16"] > d1_agg["mean_gen_cond_norm_null16"]
        ),
        "gate_D2a_joint_beats_p1_3b": bool(kld["Q3_pcwsc_joint_3b"] < kld["Q2_pcwsc_p1_3b"]),
        "gate_D2b_joint_beats_p1_3b_by_10pct": bool(d2_joint_vs_p1_3b_rel_kld_reduction >= 0.10),
        "gate_D2c_joint_beats_p1_4b": bool(kld["Q3_pcwsc_joint_4b"] < kld["Q2_pcwsc_p1_4b"]),
        "gate_D2d_drq_beats_joint_3b": bool(kld["Q4_pcwsc_drq_3b"] < kld["Q3_pcwsc_joint_3b"]),
        "gate_D2e_drq_beats_joint_4b": bool(kld["Q4_pcwsc_drq_4b"] < kld["Q3_pcwsc_joint_4b"]),
        "gate_D2f_pcwsc_beats_rtn_both_widths": bool(
            kld["Q3_pcwsc_joint_4b"] < kld["Q1_rtn_4b"]
            and kld["Q3_pcwsc_joint_3b"] < kld["Q1_rtn_3b"]
        ),
        "gate_D2g_attn_bf16_ablation_beats_all_3b": bool(
            kld["Q5_ablation_control_3b"] < kld["Q4_pcwsc_drq_3b"]
        ),
        "gate_D3_error_tracking_complete": bool(
            all(k in d3_arms for k in ("Q1_rtn_3b", "Q3_pcwsc_joint_3b", "Q4_pcwsc_drq_3b"))
        ),
        "zero_weight_drift_verified": bool(final_sha == orig_sha),
    }

    nvml_final = nvml_mon.stop()

    summary = {
        **meta_common,
        "stage": "summary",
        "ts_utc": utc_now_iso(),
        "total_wall_secs": elapsed_secs(),
        "orig_decoder_weights_sha256": orig_sha,
        "final_decoder_weights_sha256": final_sha,
        "d0_highlights": {
            "num_physical_layers": stage_d0["architecture_census"]["num_physical_layers"],
            "num_loops": stage_d0["architecture_census"]["num_loops"],
            "total_unique_params": stage_d0["architecture_census"]["total_unique_params"],
            "effective_unrolled_params": stage_d0["architecture_census"]["effective_unrolled_params"],
            "bf16_wt2_ppl": ppl["Q0_bf16"],
            "bf16_prompts_16": acc["Q0_bf16"],
            "loop1_logit_lens_ppl": stage_d0["dmo_verification"]["eval_loop1_ppl"],
            "loop2_ppl": stage_d0["dmo_verification"]["eval_loop2_ppl"],
            "dmo_max_identity_abs_err": stage_d0["dmo_verification"]["max_jensen_identity_abs_err"],
            "dmo_calib_pi1_star": stage_d0["dmo_verification"]["calib_fitted_pi1_star"],
        },
        "d1_highlights": d1_agg,
        "d2_comparison_table": {
            name: {
                "decoder_linear_bpw": arm["effective_bpw"]["decoder_linear_bpw"],
                "all_unique_params_bpw": arm["effective_bpw"]["all_unique_params_bpw"],
                "wt2_ppl": arm["wt2_val"]["wt2_ppl"],
                "wt2_kld_vs_bf16": arm["wt2_val"]["wt2_kld_vs_bf16"],
                "top1_match_vs_bf16": arm["wt2_val"]["top1_match_vs_bf16"],
                "prompts_16_correct": arm["prompts_16"]["n_correct"],
                "quant_secs": arm["quant_info"]["quant_secs"],
            }
            for name, arm in d2_arms.items()
        },
        "d2_relative_kld_deltas": {
            "joint_vs_p1_3b_rel_reduction": round(d2_joint_vs_p1_3b_rel_kld_reduction, 6),
            "joint_vs_p1_4b_rel_reduction": round(d2_joint_vs_p1_4b_rel_kld_reduction, 6),
            "drq_vs_joint_3b_rel_reduction": round(d2_drq_vs_joint_3b_rel_kld_reduction, 6),
            "drq_vs_joint_4b_rel_reduction": round(d2_drq_vs_joint_4b_rel_kld_reduction, 6),
            "attn_bf16_vs_all_drq_3b_rel_reduction": round(
                (kld["Q4_pcwsc_drq_3b"] - kld["Q5_ablation_control_3b"]) / max(kld["Q4_pcwsc_drq_3b"], 1e-12),
                6,
            ),
        },
        "d3_highlights": {
            name: {
                "loop1_mean_rel_l2": arm["loop1_mean_rel_l2"],
                "loop2_mean_rel_l2": arm["loop2_mean_rel_l2"],
                "mean_amplification_l2_over_l1": arm["mean_amplification_l2_over_l1"],
                "post_norm_loop1_rel_l2": arm["post_norm_loop1_rel_l2"],
                "post_norm_loop2_rel_l2": arm["post_norm_loop2_rel_l2"],
                "post_norm_amplification_l2_over_l1": arm["post_norm_amplification_l2_over_l1"],
                "holonomy_loop_delta_ratio": arm["holonomy_loop_delta_ratio"],
            }
            for name, arm in d3_arms.items()
        },
        "gate_outcomes": gate_outcomes,
        "nvml_telemetry": nvml_final,
    }
    sha_sum = write_sealed_json(out_dir / "striked_summary.json", summary)

    # Clean temporary scratch on container disk
    shutil.rmtree(hessian_dir, ignore_errors=True)
    if orig_weights_path.exists():
        orig_weights_path.unlink(missing_ok=True)

    log(f"=== BENCHMARK COMPLETE (summary sha={sha_sum[:12]}) in {elapsed_secs():.1f}s ===")
    log(f"Gates: {json.dumps(gate_outcomes, sort_keys=True)}")


if __name__ == "__main__":
    main()
