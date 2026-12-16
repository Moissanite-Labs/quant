#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""TubeGuard-1B: Live Off-Host HF Cloud MoE Router Wilkinson Cliff & Router-TubeGuard Audit
on Qwen/Qwen4-35B-A3B (40 layers: 30 GDN + 10 QSA, E=256 experts, top-8, d=2048).

Tests pre-registered hypotheses:
  - H3a: Per-layer MoE router top-8 flip rate, replacement rate, & Jaccard across
         NVFP4 (block-16 naive / MC-FWHT), INT4 (g64), and INT3 (g64) with
         (weights+router quantized) vs (router kept in FP16, 41.94 MB = 0.06% of 70 GB).
  - H3a-diag: Strictly inference-observable router margin tilde_Delta_router = g_(8) - g_(9)
         AUROC (DeLong 95% CI) & AUPRC vs router entropy baseline for predicting top-8 flips.
  - H3b: Norm-normalized relative activation L2 jump shock ||y_tilde - y||_2 / ||y||_2
         on router-flipped vs router-invariant tokens stratified by
         (3 layer buckets x 3 input-norm terciles), with Mann-Whitney U & stratified
         permutation test (2,000 perms), plus graded shock by number of swapped experts.
  - H3c: Router-TubeGuard (<=5% boundary escalation) vs 5-seed Random-5% null &
         Router-Entropy-5% baseline — BOTH offline flip-capture (McNemar + Wilson CIs)
         AND live causal forward-hook intervention measuring downstream NLL, PPL,
         output argmax match, and H5 false-safe blindspot reduction!
  - H5: Output-head TubeGuard + upstream-drift false-safe blindspot across unguarded vs
         router-FP16 vs live Router-TubeGuard arms.

Zero bare assert statements; 10 Hz real NVML telemetry; atomic JSON receipt flushing.
"""
from __future__ import annotations

import os

# Disable Transformers Hub kernel auto-download BEFORE importing transformers!
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
os.environ["HF_HUB_DISABLE_KERNEL_DOWNLOAD"] = "1"

import argparse
import gc
import hashlib
import inspect
import json
import math
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NVML_DISCLAIMER = (
    "Board-level GPU power sampled via NVML nvmlDeviceGetPowerUsage at 10 Hz "
    "(trapezoidal integration over wall time); excludes host CPU, DRAM, NIC, "
    "storage, and datacenter PUE overhead."
)

START_MONO = time.monotonic()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def elapsed_s() -> float:
    return round(time.monotonic() - START_MONO, 2)


def log(msg: str) -> None:
    print(f"[{utc_now_iso()} | +{elapsed_s():7.1f}s] {msg}", flush=True)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def get_host_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def is_qsa_layer_type(layer_type: str) -> bool:
    tl = str(layer_type).lower()
    return ("full" in tl) or ("indexed" in tl) or ("qsa" in tl) or ("sparse" in tl)


def is_gdn_layer_type(layer_type: str) -> bool:
    tl = str(layer_type).lower()
    return ("linear" in tl) or ("gdn" in tl) or ("delta" in tl)


# ---------------------------------------------------------------------------
# 1. Real 10 Hz NVML GPU Power & Energy Telemetry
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
                p_w = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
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
                "nvml_avg_power_w": None,
                "energy_j_per_tok": None,
                "energy_tok_per_j": None,
                "energy_wh_run": None,
                "nvml_methodology_disclaimer": NVML_DISCLAIMER,
            }
        ts = np.array([s[0] for s in samples], dtype=np.float64)
        pw = np.array([s[1] for s in samples], dtype=np.float64)
        mem = np.array([s[2] for s in samples], dtype=np.float64)
        dt = np.diff(ts)
        energy_j = float(np.sum(0.5 * (pw[:-1] + pw[1:]) * dt))
        wall_s = max(float(ts[-1] - ts[0]), 1e-6)
        avg_w = energy_j / wall_s
        wh = energy_j / 3600.0
        j_per_tok = (energy_j / float(toks)) if toks > 0 else None
        tok_per_j = (float(toks) / energy_j) if (toks > 0 and energy_j > 0.0) else None
        return {
            "nvml_available": True,
            "gpu_name": self.gpu_name,
            "driver_version": self.driver_version,
            "vram_total_gib": self.vram_total_gib,
            "peak_vram_torch_gib": peak_torch_gib,
            "peak_vram_nvml_gib": round(float(np.max(mem)), 3),
            "nvml_samples": len(samples),
            "nvml_wall_seconds": round(wall_s, 2),
            "nvml_avg_power_w": round(avg_w, 3),
            "nvml_peak_power_w": round(float(np.max(pw)), 3),
            "energy_j_total": round(energy_j, 3),
            "energy_wh_run": round(wh, 5),
            "total_tokens_processed": toks,
            "energy_j_per_tok": round(j_per_tok, 6) if j_per_tok is not None else None,
            "energy_tok_per_j": round(tok_per_j, 4) if tok_per_j is not None else None,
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
# 2. Exact Statistical Primitives (Wilson, McNemar, DeLong, Stratified Perm, MWU)
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = k / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / float(n))) / denom
    return round(p, 6), round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    log_half_n = -n * math.log(2.0)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(m + 1)
    ]
    mx = max(log_terms)
    tail = math.exp(mx) * sum(math.exp(lt - mx) for lt in log_terms)
    return float(min(1.0, 2.0 * tail))


def delong_auroc_ci(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    pos_mask = y == 1
    neg_mask = y == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m == 0 or n == 0:
        return {"auroc": None, "ci95_low": None, "ci95_high": None, "auprc": None, "n_pos": m, "n_neg": n}

    def _midranks(arr: np.ndarray) -> np.ndarray:
        idx = np.argsort(arr, kind="mergesort")
        a_s = arr[idx]
        out = np.empty(len(arr), dtype=np.float64)
        # Vectorized tie mid-ranks
        diff = np.empty(len(a_s) + 1, dtype=bool)
        diff[0] = True
        diff[-1] = True
        diff[1:-1] = a_s[1:] != a_s[:-1]
        starts = np.nonzero(diff)[0]
        for s0, s1 in zip(starts[:-1], starts[1:]):
            out[idx[s0:s1]] = 0.5 * (s0 + s1 - 1) + 1.0
        return out

    ranks = _midranks(s)
    r_pos_w = _midranks(s[pos_mask])
    r_neg_w = _midranks(s[neg_mask])
    v10 = (ranks[pos_mask] - r_pos_w) / float(n)
    v01 = 1.0 - (ranks[neg_mask] - r_neg_w) / float(m)
    auc = float(np.mean(v10))
    s10 = float(np.var(v10, ddof=1)) if m > 1 else 0.0
    s01 = float(np.var(v01, ddof=1)) if n > 1 else 0.0
    se = math.sqrt(max(s10 / float(m) + s01 / float(n), 0.0))
    z = 1.959963984540054

    desc = np.argsort(-s, kind="mergesort")
    y_desc = y[desc]
    tp = np.cumsum(y_desc)
    prec = tp / np.arange(1, len(s) + 1, dtype=np.float64)
    auprc = float(np.sum(prec[y_desc == 1]) / float(m))
    return {
        "auroc": round(auc, 6),
        "se_delong": round(se, 6),
        "ci95_low": round(max(0.0, auc - z * se), 6),
        "ci95_high": round(min(1.0, auc + z * se), 6),
        "auprc": round(auprc, 6),
        "n_pos": m,
        "n_neg": n,
    }


def holm_bonferroni(pvals: Mapping[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * float(m - idx))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def mann_whitney_u_pvalue(x_pos: np.ndarray, x_neg: np.ndarray) -> dict[str, Any]:
    """Asymptotic two-sided Mann-Whitney U test (exact tie variance correction)."""
    n1 = len(x_pos)
    n2 = len(x_neg)
    if n1 == 0 or n2 == 0:
        return {"u_stat": None, "z_score": None, "p_value": 1.0, "n_flipped": n1, "n_invariant": n2}
    try:
        from scipy.stats import mannwhitneyu  # type: ignore

        res = mannwhitneyu(x_pos, x_neg, alternative="two-sided")
        return {
            "u_stat": float(res.statistic),
            "p_value": float(res.pvalue),
            "n_flipped": int(n1),
            "n_invariant": int(n2),
        }
    except Exception:
        # Pure numpy normal-approximation fallback
        both = np.concatenate([x_pos, x_neg])
        order = np.argsort(both, kind="mergesort")
        ranks = np.empty(len(both), dtype=np.float64)
        ranks[order] = np.arange(1, len(both) + 1, dtype=np.float64)
        u1 = float(np.sum(ranks[:n1])) - n1 * (n1 + 1) / 2.0
        mu = n1 * n2 / 2.0
        sig = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
        z = (u1 - mu) / max(sig, 1e-12)
        p = math.erfc(abs(z) / math.sqrt(2.0))
        return {"u_stat": u1, "z_score": round(z, 4), "p_value": float(p), "n_flipped": int(n1), "n_invariant": int(n2)}


# ---------------------------------------------------------------------------
# 3. Exact NVFP4 (Block-16 E2M1 + E4M3) & INT4 / INT3 Group Quantizers
# ---------------------------------------------------------------------------

E2M1_LEVELS = (
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
    0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
)
E2M1_MIDS = (
    -5.0, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25,
    0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
)


def make_h16_matrix(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device)
    for _ in range(3):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device))
    return (h / 4.0).contiguous()


def build_e4m3fn_pos_lut(device: torch.device) -> torch.Tensor:
    vals: list[float] = []
    for code in range(1, 127):
        exp = (code >> 3) & 0xF
        man = code & 0x7
        v = ((man / 8.0) * (2.0 ** -6)) if exp == 0 else ((1.0 + man / 8.0) * (2.0 ** (exp - 7)))
        vals.append(v)
    return torch.tensor(vals, dtype=torch.float32, device=device)


def quantize_fp8_e4m3_pos(x: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    xc = x.clamp(min=float(lut[0].item()), max=float(lut[-1].item()))
    idx = torch.bucketize(xc, lut)
    ihi = idx.clamp(max=lut.numel() - 1)
    ilo = (idx - 1).clamp(min=0)
    vlo = lut[ilo]
    vhi = lut[ihi]
    return torch.where((xc - vlo) > (vhi - xc), vhi, vlo)


def nvfp4_block16_quant_dequant(
    w: torch.Tensor,
    *,
    h16: torch.Tensor,
    e4m3_lut: torch.Tensor,
    levels: torch.Tensor,
    mids: torch.Tensor,
    mode: str = "naive",
) -> torch.Tensor:
    orig_shape = w.shape
    orig_dtype = w.dtype
    require(int(orig_shape[-1]) % 16 == 0, f"shape {orig_shape} not div by 16")
    x = w.to(torch.float32).reshape(-1, 16)
    if mode == "naive":
        z = x
        mu = None
    elif mode == "fwht_uncentered":
        z = x @ h16
        mu = None
    elif mode == "fwht_meancentered":
        mu = x.mean(dim=-1, keepdim=True)
        z = (x - mu) @ h16
    else:
        raise RuntimeError(f"bad nvfp4 mode: {mode}")

    amax_blk = z.abs().amax(dim=-1, keepdim=True)
    amax_glb = float(amax_blk.max().item())
    if amax_glb <= 1e-12:
        return w.clone()
    s_glb = amax_glb / (6.0 * 448.0)
    s_ideal = (amax_blk / (6.0 * s_glb)).clamp(min=0.0)
    nz = (amax_blk > 1e-12).squeeze(-1)
    s_q = torch.zeros_like(s_ideal)
    if bool(nz.any()):
        s_q[nz] = quantize_fp8_e4m3_pos(s_ideal[nz], e4m3_lut)
    eff = (s_q * s_glb).clamp(min=1e-12)
    q_idx = torch.bucketize((z / eff).clamp(-6.0, 6.0), mids)
    zq = torch.where(amax_blk > 1e-12, levels[q_idx] * eff, torch.zeros_like(z))

    if mode == "naive":
        xq = zq
    elif mode == "fwht_uncentered":
        xq = zq @ h16
    else:
        xq = (zq @ h16) + mu.to(torch.bfloat16).to(torch.float32)
    return xq.reshape(orig_shape).to(orig_dtype)


def int_group_quant_dequant(w: torch.Tensor, *, bits: int = 4, group_size: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    orig_dtype = w.dtype
    k = int(orig_shape[-1])
    require(k % group_size == 0, f"last dim {k} not div by {group_size}")
    qmax = float((1 << (bits - 1)) - 1)
    x = w.to(torch.float32).reshape(-1, group_size)
    sc = (x.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-8)
    xq = torch.round(x / sc).clamp(-qmax, qmax) * sc
    return xq.reshape(orig_shape).to(orig_dtype)


# ---------------------------------------------------------------------------
# 4. MoE Router + Activation + Output Evaluation Helpers
# ---------------------------------------------------------------------------

def compute_router_metrics_for_arm(
    arm_name: str,
    *,
    layer_types: list[str],
    ref_top8: np.ndarray,         # [L, T, 8] int16
    ref_mlp_out: np.ndarray,      # [L, T, d] float16
    ref_in_norm: np.ndarray,      # [L, T] float32
    ref_out_top1: np.ndarray,     # [T] int64
    ref_out_nll: np.ndarray,      # [T] float32
    ref_out_margin: np.ndarray,   # [T] float32
    cand_top8: np.ndarray,        # [L, T, 8] int16
    cand_r_margin: np.ndarray,    # [L, T] float32 (strictly inference-observable!)
    cand_r_entropy: np.ndarray,   # [L, T] float32 (strictly inference-observable!)
    cand_mlp_out: np.ndarray,     # [L, T, d] float16
    cand_out_top1: np.ndarray,    # [T] int64
    cand_out_nll: np.ndarray,     # [T] float32
    cand_out_margin: np.ndarray,  # [T] float32
    cand_out_entropy: np.ndarray, # [T] float32
) -> dict[str, Any]:
    n_layers, n_tok, k_top = ref_top8.shape
    require(k_top == 8, f"expected top-8, got {k_top}")

    # Vectorized set intersection between ref_top8 [L, T, 8] and cand_top8 [L, T, 8]
    # [L, T, 8, 1] == [L, T, 1, 8] -> sum over last two axes gives exact intersection count!
    inter = np.sum(ref_top8[:, :, :, None] == cand_top8[:, :, None, :], axis=(-1, -2)).astype(np.int32)
    n_swapped = (k_top - inter).astype(np.int32)
    flipped_any = (n_swapped > 0).astype(np.int8)
    repl_rate = n_swapped.astype(np.float64) / float(k_top)
    jaccard = inter.astype(np.float64) / (2.0 * k_top - inter).astype(np.float64)

    # Exact norm-normalized relative L2 activation jump shock ||y_tilde - y||_2 / ||y||_2
    # Compute layer by layer in float32 to keep peak host RAM tiny!
    rel_l2 = np.empty((n_layers, n_tok), dtype=np.float32)
    for l_idx in range(n_layers):
        yr = ref_mlp_out[l_idx].astype(np.float32)
        yc = cand_mlp_out[l_idx].astype(np.float32)
        diff_n = np.linalg.norm(yc - yr, axis=-1)
        ref_n = np.linalg.norm(yr, axis=-1)
        rel_l2[l_idx] = diff_n / np.maximum(ref_n, 1e-6)

    # Per-layer summary + GDN vs QSA breakdown
    per_layer: list[dict[str, Any]] = []
    gdn_flips, qsa_flips = [], []
    for l_idx in range(n_layers):
        fl_l = flipped_any[l_idx]
        f_rate = float(np.mean(fl_l))
        rp_l = float(np.mean(repl_rate[l_idx]))
        jc_l = float(np.mean(jaccard[l_idx]))
        l2_flp = float(np.median(rel_l2[l_idx][fl_l == 1])) if np.any(fl_l == 1) else None
        l2_inv = float(np.median(rel_l2[l_idx][fl_l == 0])) if np.any(fl_l == 0) else None
        per_layer.append({
            "layer": l_idx,
            "type": "QSA" if is_qsa_layer_type(layer_types[l_idx]) else "GDN",
            "any_flip_rate": round(f_rate, 6),
            "mean_replacement_rate": round(rp_l, 6),
            "mean_jaccard": round(jc_l, 6),
            "median_rel_l2_flipped": round(l2_flp, 6) if l2_flp is not None else None,
            "median_rel_l2_invariant": round(l2_inv, 6) if l2_inv is not None else None,
            "jump_ratio": round(l2_flp / max(l2_inv, 1e-8), 4) if (l2_flp is not None and l2_inv is not None) else None,
        })
        if is_qsa_layer_type(layer_types[l_idx]):
            qsa_flips.append(f_rate)
        else:
            gdn_flips.append(f_rate)

    # Pooled strictly inference-observable router margin AUROC (DeLong 95% CI) vs Router Entropy
    flat_flip = flipped_any.reshape(-1)
    flat_rm = cand_r_margin.reshape(-1).astype(np.float64)
    flat_re = cand_r_entropy.reshape(-1).astype(np.float64)
    flat_l2 = rel_l2.reshape(-1).astype(np.float64)
    flat_swap = n_swapped.reshape(-1)

    n_ev = int(len(flat_flip))
    n_flp_ev = int(np.sum(flat_flip))
    ev_fr, ev_lo, ev_hi = wilson_ci(n_flp_ev, n_ev)

    auroc_rm = delong_auroc_ci(flat_flip, -flat_rm)
    auroc_re = delong_auroc_ci(flat_flip, flat_re)

    # H3b: Stratified (3 layer buckets x 3 input-norm terciles) L2 Jump Shock + 2,000-perm test
    b1 = max(1, n_layers // 3)
    b2 = max(b1 + 1, (2 * n_layers) // 3)
    buckets = [
        (0, b1, f"early_0_{b1 - 1}"),
        (b1, b2, f"mid_{b1}_{b2 - 1}"),
        (b2, n_layers, f"late_{b2}_{n_layers - 1}"),
    ]
    strata_rows: list[dict[str, Any]] = []
    strata_arrays: list[tuple[np.ndarray, np.ndarray]] = []
    for l0, l1, bname in buckets:
        if l0 >= l1 or l0 >= n_layers:
            continue
        b_norm = ref_in_norm[l0:l1].reshape(-1)
        if len(b_norm) == 0:
            continue
        b_l2 = rel_l2[l0:l1].reshape(-1).astype(np.float64)
        b_flp = flipped_any[l0:l1].reshape(-1)
        t_edges = np.quantile(b_norm, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
        for ti in range(3):
            if ti < 2:
                sm = (b_norm >= t_edges[ti]) & (b_norm < t_edges[ti + 1])
            else:
                sm = (b_norm >= t_edges[ti]) & (b_norm <= t_edges[ti + 1])
            s_l2 = b_l2[sm]
            s_flp = b_flp[sm]
            pos_v = s_l2[s_flp == 1]
            neg_v = s_l2[s_flp == 0]
            med_p = float(np.median(pos_v)) if len(pos_v) > 0 else None
            med_n = float(np.median(neg_v)) if len(neg_v) > 0 else None
            mwu = mann_whitney_u_pvalue(pos_v, neg_v)
            strata_rows.append({
                "layer_bucket": bname,
                "norm_tercile": ti,
                "n_flipped": int(len(pos_v)),
                "n_invariant": int(len(neg_v)),
                "median_rel_l2_flipped": round(med_p, 6) if med_p is not None else None,
                "median_rel_l2_invariant": round(med_n, 6) if med_n is not None else None,
                "jump_ratio_median": round(med_p / max(med_n, 1e-8), 4) if (med_p is not None and med_n is not None) else None,
                "mwu_p": mwu["p_value"],
            })
            if len(pos_v) > 0 and len(neg_v) > 0:
                # Subsample up to 4000 events per stratum for fast 2000-perm stratified permutation test
                if len(s_l2) > 4000:
                    rng_sub = np.random.default_rng(300 + ti + l0)
                    pick = rng_sub.choice(len(s_l2), size=4000, replace=False)
                    strata_arrays.append((s_l2[pick], s_flp[pick]))
                else:
                    strata_arrays.append((s_l2, s_flp))

    # Stratified permutation test on pooled mean-difference across strata (2,000 perms)
    if strata_arrays:
        obs_stat = float(np.mean([float(np.mean(v[f == 1]) - np.mean(v[f == 0])) for v, f in strata_arrays]))
        rng_perm = np.random.default_rng(4242)
        n_perm = 2000
        ge_cnt = 0
        for _ in range(n_perm):
            diffs_p = []
            for v, f in strata_arrays:
                n1 = int(np.sum(f == 1))
                perm_idx = rng_perm.permutation(len(v))
                p_pos = v[perm_idx[:n1]]
                p_neg = v[perm_idx[n1:]]
                diffs_p.append(float(np.mean(p_pos) - np.mean(p_neg)))
            if abs(float(np.mean(diffs_p))) >= abs(obs_stat):
                ge_cnt += 1
        strat_perm_p = float((1 + ge_cnt) / float(n_perm + 1))
    else:
        obs_stat = 0.0
        strat_perm_p = 1.0

    # Graded jump shock by exact number of swapped experts (0, 1, 2, >=3)
    graded_shock = {}
    for label, mask_g in (
        ("swap_0_invariant", flat_swap == 0),
        ("swap_1_expert", flat_swap == 1),
        ("swap_2_experts", flat_swap == 2),
        ("swap_3plus_experts", flat_swap >= 3),
    ):
        vals = flat_l2[mask_g]
        graded_shock[label] = {
            "count": int(len(vals)),
            "median_rel_l2": round(float(np.median(vals)), 6) if len(vals) > 0 else None,
            "mean_rel_l2": round(float(np.mean(vals)), 6) if len(vals) > 0 else None,
        }

    pooled_pos = flat_l2[flat_flip == 1]
    pooled_neg = flat_l2[flat_flip == 0]
    pooled_med_p = float(np.median(pooled_pos)) if len(pooled_pos) > 0 else None
    pooled_med_n = float(np.median(pooled_neg)) if len(pooled_neg) > 0 else None
    pooled_mwu = mann_whitney_u_pvalue(pooled_pos, pooled_neg)

    # H3c: Offline Router-TubeGuard boundary capture at budgets b in {1%, 2%, 5%, 10%}
    # Selection is per-layer top-b% smallest tilde_Delta_router (matches live deployment!)
    r_budgets: dict[str, Any] = {}
    for b in (0.01, 0.02, 0.05, 0.10):
        b_key = f"{int(round(b * 100))}pct"
        k_per_l = max(1, int(round(b * n_tok)))
        tg_mask = np.zeros((n_layers, n_tok), dtype=bool)
        ent_mask = np.zeros((n_layers, n_tok), dtype=bool)
        for l_idx in range(n_layers):
            tg_idx = np.argpartition(cand_r_margin[l_idx], k_per_l - 1)[:k_per_l]
            ent_idx = np.argpartition(-cand_r_entropy[l_idx], k_per_l - 1)[:k_per_l]
            tg_mask[l_idx, tg_idx] = True
            ent_mask[l_idx, ent_idx] = True

        tg_caught = int(np.sum((flipped_any == 1) & tg_mask))
        ent_caught = int(np.sum((flipped_any == 1) & ent_mask))
        tg_rec, tg_lo, tg_hi = wilson_ci(tg_caught, max(n_flp_ev, 1)) if n_flp_ev > 0 else (1.0, 0.0, 1.0)
        ent_rec, ent_lo, ent_hi = wilson_ci(ent_caught, max(n_flp_ev, 1)) if n_flp_ev > 0 else (1.0, 0.0, 1.0)

        rand_recs = []
        first_r_mask = None
        for sd in (501, 502, 503, 504, 505):
            rng_r = np.random.default_rng(sd)
            rm = np.zeros((n_layers, n_tok), dtype=bool)
            for l_idx in range(n_layers):
                r_idx = rng_r.choice(n_tok, size=k_per_l, replace=False)
                rm[l_idx, r_idx] = True
            rc = int(np.sum((flipped_any == 1) & rm))
            rand_recs.append(rc / float(max(n_flp_ev, 1)) if n_flp_ev > 0 else 1.0)
            if first_r_mask is None:
                first_r_mask = rm

        f_bool = flipped_any == 1
        p_mc_r = exact_mcnemar_pvalue(
            int(np.sum(f_bool & tg_mask & (~first_r_mask))),
            int(np.sum(f_bool & (~tg_mask) & first_r_mask)),
        )
        p_mc_e = exact_mcnemar_pvalue(
            int(np.sum(f_bool & tg_mask & (~ent_mask))),
            int(np.sum(f_bool & (~tg_mask) & ent_mask)),
        )
        r_mean = float(np.mean(rand_recs))
        r_budgets[b_key] = {
            "tubeguard_flip_recall": tg_rec,
            "tubeguard_ci95": [tg_lo, tg_hi],
            "entropy_flip_recall": ent_rec,
            "entropy_ci95": [ent_lo, ent_hi],
            "random_5seed_recall_mean": round(r_mean, 6),
            "random_5seed_recall_std": round(float(np.std(rand_recs)), 6),
            "delta_tg_minus_random_pp": round((tg_rec - r_mean) * 100.0, 3),
            "delta_tg_minus_entropy_pp": round((tg_rec - ent_rec) * 100.0, 3),
            "mcnemar_tg_vs_random_p": p_mc_r,
            "mcnemar_tg_vs_entropy_p": p_mc_e,
        }

    # Output-head TubeGuard + H5 false-safe blindspot on the 8,192 tokens
    out_flipped = (cand_out_top1 != ref_out_top1).astype(np.int8)
    n_out_flips = int(np.sum(out_flipped))
    out_fr, out_lo, out_hi = wilson_ci(n_out_flips, n_tok)
    out_auroc_m = delong_auroc_ci(out_flipped, -cand_out_margin.astype(np.float64))
    out_auroc_e = delong_auroc_ci(out_flipped, cand_out_entropy.astype(np.float64))
    out_auroc_posthoc = delong_auroc_ci(out_flipped, -ref_out_margin.astype(np.float64))
    med_om = float(np.median(cand_out_margin))
    out_fs = int(np.sum((out_flipped == 1) & (cand_out_margin >= med_om)))
    out_fs_rate, out_fs_lo, out_fs_hi = wilson_ci(out_fs, max(n_out_flips, 1)) if n_out_flips > 0 else (0.0, 0.0, 0.0)

    # Output TubeGuard 10% recall vs random 10%
    k10 = max(1, int(round(0.10 * n_tok)))
    otg_idx = np.argsort(cand_out_margin, kind="mergesort")[:k10]
    otg_rec = float(np.sum(out_flipped[otg_idx])) / float(max(n_out_flips, 1)) if n_out_flips > 0 else 1.0
    oent_idx = np.argsort(-cand_out_entropy, kind="mergesort")[:k10]
    oent_rec = float(np.sum(out_flipped[oent_idx])) / float(max(n_out_flips, 1)) if n_out_flips > 0 else 1.0

    ref_nll_val = float(np.mean(ref_out_nll))
    cand_nll_val = float(np.mean(cand_out_nll))
    return {
        "arm": arm_name,
        "n_layers": n_layers,
        "n_tokens": n_tok,
        "n_routing_events": n_ev,
        "router_any_flip_rate": ev_fr,
        "router_any_flip_ci95": [ev_lo, ev_hi],
        "router_mean_replacement_rate": round(float(np.mean(repl_rate)), 6),
        "router_mean_jaccard": round(float(np.mean(jaccard)), 6),
        "gdn_mean_any_flip_rate": round(float(np.mean(gdn_flips)), 6),
        "qsa_mean_any_flip_rate": round(float(np.mean(qsa_flips)), 6),
        "auroc_inference_observable_router_margin": auroc_rm,
        "auroc_inference_observable_router_entropy": auroc_re,
        "activation_l2_jump_shock": {
            "pooled_median_rel_l2_flipped": round(pooled_med_p, 6) if pooled_med_p is not None else None,
            "pooled_median_rel_l2_invariant": round(pooled_med_n, 6) if pooled_med_n is not None else None,
            "pooled_jump_ratio_median": round(pooled_med_p / max(pooled_med_n, 1e-8), 4) if (pooled_med_p is not None and pooled_med_n is not None) else None,
            "pooled_mwu": pooled_mwu,
            "stratified_mean_diff": round(obs_stat, 6),
            "stratified_perm_2000_p": strat_perm_p,
            "graded_by_swapped_experts": graded_shock,
            "strata_3buckets_x_3norm_terciles": strata_rows,
        },
        "router_tubeguard_offline_budgets": r_budgets,
        "output_head_metrics": {
            "ref_nll": round(ref_nll_val, 6),
            "ref_ppl": round(math.exp(min(ref_nll_val, 80.0)), 4),
            "quant_nll": round(cand_nll_val, 6),
            "quant_ppl": round(math.exp(min(cand_nll_val, 80.0)), 4),
            "output_flip_rate": out_fr,
            "output_flip_ci95": [out_lo, out_hi],
            "output_argmax_match": round(1.0 - out_fr, 6),
            "auroc_output_margin": out_auroc_m,
            "auroc_output_entropy": out_auroc_e,
            "auroc_output_posthoc_fp16_margin": out_auroc_posthoc,
            "output_tg10_flip_recall": round(otg_rec, 6),
            "output_ent10_flip_recall": round(oent_rec, 6),
            "h5_false_safe_frac_of_flips": out_fs_rate,
            "h5_false_safe_ci95": [out_fs_lo, out_fs_hi],
        },
        "per_layer_profile": per_layer,
    }


# ---------------------------------------------------------------------------
# 5. CPU Self-Test
# ---------------------------------------------------------------------------

def run_cpu_selftest() -> None:
    log("Running Exp 1B CPU self-test ...")
    dev = torch.device("cpu")
    h16 = make_h16_matrix(dev)
    lut = build_e4m3fn_pos_lut(dev)
    lv = torch.tensor(E2M1_LEVELS, dtype=torch.float32)
    md = torch.tensor(E2M1_MIDS, dtype=torch.float32)
    w = torch.randn((32, 64))
    wq_n = nvfp4_block16_quant_dequant(w, h16=h16, e4m3_lut=lut, levels=lv, mids=md, mode="naive")
    wq_mc = nvfp4_block16_quant_dequant(w, h16=h16, e4m3_lut=lut, levels=lv, mids=md, mode="fwht_meancentered")
    wq_i3 = int_group_quant_dequant(w, bits=3, group_size=64)
    require(wq_n.shape == w.shape and wq_mc.shape == w.shape and wq_i3.shape == w.shape, "shape mismatch")

    # Test compute_router_metrics_for_arm on synthetic 40-layer toy
    rng = np.random.default_rng(11)
    L, T, d = 6, 128, 16
    r_top8 = np.broadcast_to(np.arange(8, dtype=np.int16)[None, None, :], (L, T, 8)).copy()
    c_top8 = r_top8.copy()
    # Flip 20% of routing events with small margin and 5x jump shock!
    flp = rng.random((L, T)) < 0.20
    c_top8[flp, 7] = 9
    r_out = rng.standard_normal((L, T, d)).astype(np.float16)
    c_out = r_out.copy()
    c_out[flp] = (r_out[flp].astype(np.float32) + 2.5 * rng.standard_normal((int(np.sum(flp)), d))).astype(np.float16)
    c_out[~flp] = (r_out[~flp].astype(np.float32) + 0.05 * rng.standard_normal((int(np.sum(~flp)), d))).astype(np.float16)
    c_rm = np.where(flp, 0.05 + 0.02 * rng.random((L, T)), 1.5 + 0.5 * rng.random((L, T))).astype(np.float32)
    c_re = np.where(flp, 2.0, 0.5).astype(np.float32)
    res = compute_router_metrics_for_arm(
        "toy",
        layer_types=["linear_attention", "linear_attention", "full_attention"] * 2,
        ref_top8=r_top8,
        ref_mlp_out=r_out,
        ref_in_norm=np.ones((L, T), dtype=np.float32) + rng.random((L, T)).astype(np.float32),
        ref_out_top1=np.zeros(T, dtype=np.int64),
        ref_out_nll=np.ones(T, dtype=np.float32),
        ref_out_margin=np.ones(T, dtype=np.float32),
        cand_top8=c_top8,
        cand_r_margin=c_rm,
        cand_r_entropy=c_re,
        cand_mlp_out=c_out,
        cand_out_top1=np.zeros(T, dtype=np.int64),
        cand_out_nll=np.ones(T, dtype=np.float32),
        cand_out_margin=np.ones(T, dtype=np.float32),
        cand_out_entropy=np.ones(T, dtype=np.float32),
    )
    require(res["auroc_inference_observable_router_margin"]["auroc"] > 0.99, "toy AUROC failed")
    require(res["activation_l2_jump_shock"]["pooled_jump_ratio_median"] > 10.0, "toy jump shock failed")
    require(res["router_tubeguard_offline_budgets"]["5pct"]["delta_tg_minus_random_pp"] > 15.0, "toy TG5 failed")
    log("Exp 1B CPU self-test PASSED!")


# ---------------------------------------------------------------------------
# 6. Full GPU Run on HF Cloud (H200 141 GB VRAM, 256 GB Host RAM)
# ---------------------------------------------------------------------------

def run_gpu_experiment(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bucket_dir = Path(args.bucket_dir) if args.bucket_dir else None
    if bucket_dir is not None:
        bucket_dir.mkdir(parents=True, exist_ok=True)

    def _flush(name: str, payload: Mapping[str, Any]) -> None:
        atomic_write_json(out_dir / name, payload)
        if bucket_dir is not None:
            atomic_write_json(bucket_dir / name, payload)

    nvml = NVMLPowerMonitor(device_index=0, sample_hz=10.0)
    nvml.start()
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log(
        f"Device: {dev} | GPU: {nvml.gpu_name} ({nvml.vram_total_gib} GiB) | "
        f"Host MemAvail: {get_host_mem_available_gib():.1f} GiB"
    )

    from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

    log(f"Loading {args.model_id} in BF16 (use_kernels=False, experts_implementation=eager) ...")
    t_load = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "experts_implementation": "eager",
    }
    try:
        sig = inspect.signature(Qwen4MoeForConditionalGeneration.from_pretrained)
        if "use_kernels" in sig.parameters:
            load_kwargs["use_kernels"] = False
    except Exception:
        pass
    try:
        model = Qwen4MoeForConditionalGeneration.from_pretrained(args.model_id, **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        model = Qwen4MoeForConditionalGeneration.from_pretrained(args.model_id, **load_kwargs)

    # Detach CPU-resident PLE ngram_embedding before moving 35B text+vision backbone to H200
    saved_ngrams: list[tuple[nn.Module, nn.Embedding]] = []
    for mod in model.modules():
        if hasattr(mod, "ngram_embedding") and isinstance(mod.ngram_embedding, nn.Embedding):
            saved_ngrams.append((mod, mod.ngram_embedding))
            mod.ngram_embedding = None
    require(len(saved_ngrams) >= 1, "Expected at least one PLE ngram_embedding module")
    model.to(dev)
    for mod, emb in saved_ngrams:
        mod.ngram_embedding = emb
    model.eval()
    model.config.text_config.use_cache = False

    layers = model.model.language_model.layers
    layer_types = list(model.config.text_config.layer_types)
    n_layers = len(layers)
    n_gdn = sum(1 for t in layer_types if is_gdn_layer_type(t))
    n_qsa = sum(1 for t in layer_types if is_qsa_layer_type(t))
    require(n_layers == 40 and n_gdn == 30 and n_qsa == 10, f"Unexpected layers: {n_layers} ({n_gdn} GDN, {n_qsa} QSA)")

    # Inspect router config (verify post-top-k vs pre-top-k softmax!)
    gate0 = layers[0].mlp.gate
    norm_topk_prob = bool(getattr(gate0, "norm_topk_prob", True))
    gate_top_k = int(getattr(gate0, "top_k", 8))
    gate_param_total = sum(int(next(l.mlp.gate.parameters()).numel()) for l in layers)
    log(
        f"Loaded in {time.monotonic()-t_load:.1f}s | layers={n_layers} (30 GDN + 10 QSA) | "
        f"gate top_k={gate_top_k}, norm_topk_prob={norm_topk_prob}, router_fp16_MB={gate_param_total*2/1e6:.2f} | "
        f"VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GiB | HostAvail={get_host_mem_available_gib():.1f} GiB"
    )

    # Load held-out Lean 4 theorem/proof dataset (prioritize test_ppl_96 with full proofs, fallback eval_80)
    test_files = [Path(args.test_ppl_file), Path(args.test_eval_file)]
    file_hashes = {p.name: sha256_file(p) for p in test_files if p.exists()}
    all_ids: list[int] = []
    tokenizer = processor.tokenizer
    for tf in test_files:
        if not tf.exists():
            continue
        for ln in tf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            ctx = str(rec.get("context_trimmed", "")).strip()
            sig_s = str(rec.get("statement_signature") or rec.get("theorem_statement") or "").strip()
            body = str(rec.get("proof_body") or rec.get("proof") or "").rstrip()
            if not sig_s:
                continue
            if body:
                txt = f"{ctx}\n\n{sig_s} := by\n{body}\n" if ctx else f"{sig_s} := by\n{body}\n"
            else:
                txt = f"{ctx}\n\n{sig_s} := by\n" if ctx else f"{sig_s} := by\n"
            all_ids.extend(tokenizer.encode(txt, add_special_tokens=False))
    seq_len = int(args.seq_len)
    stride = seq_len + 1
    n_chunks = min(int(args.n_chunks), len(all_ids) // stride)
    require(n_chunks >= 4, f"Not enough tokens ({len(all_ids)}) for chunks")
    chunks = [all_ids[i * stride : (i + 1) * stride] for i in range(n_chunks)]
    n_tok = n_chunks * seq_len
    log(f"Held-out evaluation set: {n_chunks} chunks x {seq_len} = {n_tok} tokens ({n_tok * n_layers:,} MoE routing events)")

    # Backup clean BF16 experts + routers to 256 GB host RAM!
    log("Backing up clean BF16 experts + routers to host RAM ...")
    t_bk = time.monotonic()
    backup_experts: list[tuple[torch.Tensor, torch.Tensor]] = []
    backup_gates: list[torch.Tensor] = []
    for l_idx, layer in enumerate(layers):
        exp = layer.mlp.experts
        backup_experts.append((
            exp.gate_up_proj.detach().to("cpu").clone(),
            exp.down_proj.detach().to("cpu").clone(),
        ))
        g_param = next(layer.mlp.gate.parameters())
        backup_gates.append(g_param.detach().to("cpu").clone())
    log(f"Backups complete in {time.monotonic()-t_bk:.1f}s | HostAvail={get_host_mem_available_gib():.1f} GiB")

    # Reusable forward-pass collector (with optional live causal Router-TubeGuard hook!)
    def _run_eval_pass(
        pass_label: str,
        *,
        live_router_guard: str | None = None,  # None | "tubeguard_5pct" | "entropy_5pct" | "random_5pct"
        guard_budget: float = 0.05,
        guard_seed: int = 701,
    ) -> dict[str, np.ndarray]:
        t_p = time.monotonic()
        d_model = int(model.config.text_config.hidden_size)
        top8_arr = np.empty((n_layers, n_tok, 8), dtype=np.int16)
        rmargin_arr = np.empty((n_layers, n_tok), dtype=np.float32)
        rent_arr = np.empty((n_layers, n_tok), dtype=np.float32)
        mlp_out_arr = np.empty((n_layers, n_tok, d_model), dtype=np.float16)
        in_norm_arr = np.empty((n_layers, n_tok), dtype=np.float32)
        out_top1 = np.empty(n_tok, dtype=np.int64)
        out_nll = np.empty(n_tok, dtype=np.float32)
        out_margin = np.empty(n_tok, dtype=np.float32)
        out_ent = np.empty(n_tok, dtype=np.float32)

        cur_offset = [0]
        rng_g = np.random.default_rng(guard_seed)
        handles = []

        for l_idx, layer in enumerate(layers):
            def make_gate_hook(li: int):
                def gate_hook(mod: nn.Module, inp: tuple[torch.Tensor, ...], out: tuple[torch.Tensor, ...]):
                    r_logits, r_scores, r_indices = out
                    # r_logits: [N, 256], r_indices: [N, 8]
                    rl_f = r_logits.detach().float()
                    n_cur = int(rl_f.shape[0])
                    off0 = cur_offset[0]
                    off1 = off0 + n_cur

                    # Compute strictly inference-observable margin g_(8) - g_(9) & entropy BEFORE any guard
                    top9_v, _ = torch.topk(rl_f, k=9, dim=-1)
                    margin_t = top9_v[:, 7] - top9_v[:, 8]
                    lp_r = F.log_softmax(rl_f, dim=-1)
                    ent_t = -(lp_r.exp() * lp_r).sum(dim=-1)

                    rmargin_arr[li, off0:off1] = margin_t.cpu().numpy()
                    rent_arr[li, off0:off1] = ent_t.cpu().numpy()

                    # Capture input activation L2 norm (for stratified L2 jump shock!)
                    h_in = inp[0].detach().reshape(-1, d_model)
                    in_norm_arr[li, off0:off1] = torch.linalg.vector_norm(h_in.float(), dim=-1).cpu().numpy()

                    if live_router_guard is not None:
                        k_esc = max(1, int(round(guard_budget * n_cur)))
                        if live_router_guard == "tubeguard_5pct":
                            esc_idx = torch.topk(-margin_t, k=k_esc, dim=0).indices
                        elif live_router_guard == "entropy_5pct":
                            esc_idx = torch.topk(ent_t, k=k_esc, dim=0).indices
                        elif live_router_guard == "random_5pct":
                            r_np = rng_g.choice(n_cur, size=k_esc, replace=False)
                            esc_idx = torch.tensor(r_np, dtype=torch.int64, device=r_logits.device)
                        else:
                            raise RuntimeError(f"bad live_router_guard: {live_router_guard}")

                        # Live Response (a): FP16 exact gate recompute ONLY on the <=5% escalated tokens!
                        w_fp16 = backup_gates[li].to(device=r_logits.device, dtype=torch.float32)
                        h_esc = h_in[esc_idx].float()
                        if w_fp16.shape[0] == h_esc.shape[-1] and w_fp16.shape[1] != h_esc.shape[-1]:
                            g_exact = h_esc @ w_fp16
                        else:
                            g_exact = F.linear(h_esc, w_fp16)
                        probs_ex = F.softmax(g_exact, dim=-1)
                        tk = int(getattr(mod, "top_k", 8))
                        tv_ex, ti_ex = torch.topk(probs_ex, tk, dim=-1)
                        if getattr(mod, "norm_topk_prob", True):
                            tv_ex = tv_ex / tv_ex.sum(dim=-1, keepdim=True).clamp_min(1e-12)

                        new_logits = r_logits.clone()
                        new_scores = r_scores.clone()
                        new_indices = r_indices.clone()
                        new_logits[esc_idx] = g_exact.to(r_logits.dtype)
                        new_scores[esc_idx] = tv_ex.to(r_scores.dtype)
                        new_indices[esc_idx] = ti_ex.to(r_indices.dtype)
                        top8_arr[li, off0:off1] = new_indices.detach().to(torch.int16).cpu().numpy()
                        return (new_logits, new_scores, new_indices)

                    top8_arr[li, off0:off1] = r_indices.detach().to(torch.int16).cpu().numpy()
                    return None
                return gate_hook

            def make_mlp_hook(li: int):
                def mlp_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    y_t = out[0] if isinstance(out, tuple) else out
                    y_flat = y_t.detach().reshape(-1, d_model)
                    n_cur = int(y_flat.shape[0])
                    off0 = cur_offset[0]
                    mlp_out_arr[li, off0 : off0 + n_cur] = y_flat.to(device="cpu", dtype=torch.float16).numpy()
                return mlp_hook

            handles.append(layer.mlp.gate.register_forward_hook(make_gate_hook(l_idx)))
            handles.append(layer.mlp.register_forward_hook(make_mlp_hook(l_idx)))

        try:
            bs = int(args.batch_size)
            with torch.no_grad():
                for b0 in range(0, n_chunks, bs):
                    b1 = min(n_chunks, b0 + bs)
                    inp_ids = torch.tensor([c[:-1] for c in chunks[b0:b1]], dtype=torch.int64, device=dev)
                    tgt_ids = torch.tensor([c[1:] for c in chunks[b0:b1]], dtype=torch.int64, device=dev)
                    cur_offset[0] = b0 * seq_len
                    out_m = model(input_ids=inp_ids, use_cache=False)
                    nvml.add_tokens((b1 - b0) * seq_len)
                    logits = out_m.logits.float().reshape(-1, out_m.logits.shape[-1])
                    t2v, t2i = torch.topk(logits, k=2, dim=-1)
                    lp = F.log_softmax(logits, dim=-1)
                    ent = -(lp.exp() * lp).sum(dim=-1)
                    nll = F.nll_loss(lp, tgt_ids.reshape(-1), reduction="none")
                    o0 = b0 * seq_len
                    o1 = b1 * seq_len
                    out_top1[o0:o1] = t2i[:, 0].cpu().numpy()
                    out_margin[o0:o1] = (t2v[:, 0] - t2v[:, 1]).cpu().numpy()
                    out_ent[o0:o1] = ent.cpu().numpy()
                    out_nll[o0:o1] = nll.cpu().numpy()
                    del out_m, logits, lp
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
        finally:
            for h in handles:
                h.remove()

        log(f"  [Pass '{pass_label}'] done in {time.monotonic()-t_p:.1f}s | NLL={float(np.mean(out_nll)):.4f} (PPL={math.exp(min(float(np.mean(out_nll)), 80.0)):.3f})")
        return {
            "top8": top8_arr,
            "r_margin": rmargin_arr,
            "r_entropy": rent_arr,
            "mlp_out": mlp_out_arr,
            "in_norm": in_norm_arr,
            "out_top1": out_top1,
            "out_nll": out_nll,
            "out_margin": out_margin,
            "out_entropy": out_ent,
        }

    # Helpers to apply exact quantization arms from clean CPU BF16 backups
    h16 = make_h16_matrix(dev)
    e4m3_lut = build_e4m3fn_pos_lut(dev)
    e2m1_levels = torch.tensor(E2M1_LEVELS, dtype=torch.float32, device=dev)
    e2m1_mids = torch.tensor(E2M1_MIDS, dtype=torch.float32, device=dev)

    def _quantize_model_arm(quant_scheme: str, *, quantize_router: bool) -> float:
        t_q = time.monotonic()
        with torch.no_grad():
            for l_idx, layer in enumerate(layers):
                exp = layer.mlp.experts
                gu_cpu, dn_cpu = backup_experts[l_idx]
                num_exp = int(gu_cpu.shape[0])
                for e0 in range(0, num_exp, 64):
                    e1 = min(num_exp, e0 + 64)
                    gu_g = gu_cpu[e0:e1].to(device=dev, dtype=exp.gate_up_proj.dtype)
                    dn_g = dn_cpu[e0:e1].to(device=dev, dtype=exp.down_proj.dtype)
                    if quant_scheme == "nvfp4_naive":
                        gu_q = nvfp4_block16_quant_dequant(gu_g, h16=h16, e4m3_lut=e4m3_lut, levels=e2m1_levels, mids=e2m1_mids, mode="naive")
                        dn_q = nvfp4_block16_quant_dequant(dn_g, h16=h16, e4m3_lut=e4m3_lut, levels=e2m1_levels, mids=e2m1_mids, mode="naive")
                    elif quant_scheme == "nvfp4_mcfwht":
                        gu_q = nvfp4_block16_quant_dequant(gu_g, h16=h16, e4m3_lut=e4m3_lut, levels=e2m1_levels, mids=e2m1_mids, mode="fwht_meancentered")
                        dn_q = nvfp4_block16_quant_dequant(dn_g, h16=h16, e4m3_lut=e4m3_lut, levels=e2m1_levels, mids=e2m1_mids, mode="fwht_meancentered")
                    elif quant_scheme == "int4_g64":
                        gu_q = int_group_quant_dequant(gu_g, bits=4, group_size=64)
                        dn_q = int_group_quant_dequant(dn_g, bits=4, group_size=64)
                    elif quant_scheme == "int3_g64":
                        gu_q = int_group_quant_dequant(gu_g, bits=3, group_size=64)
                        dn_q = int_group_quant_dequant(dn_g, bits=3, group_size=64)
                    else:
                        raise RuntimeError(f"bad quant_scheme: {quant_scheme}")
                    exp.gate_up_proj.data[e0:e1].copy_(gu_q)
                    exp.down_proj.data[e0:e1].copy_(dn_q)

                g_param = next(layer.mlp.gate.parameters())
                g_orig = backup_gates[l_idx].to(device=dev, dtype=g_param.dtype)
                if not quantize_router:
                    g_param.data.copy_(g_orig)
                else:
                    if quant_scheme == "nvfp4_naive":
                        gq = nvfp4_block16_quant_dequant(g_orig, h16=h16, e4m3_lut=e4m3_lut, levels=e2m1_levels, mids=e2m1_mids, mode="naive")
                    elif quant_scheme == "nvfp4_mcfwht":
                        gq = nvfp4_block16_quant_dequant(g_orig, h16=h16, e4m3_lut=e4m3_lut, levels=e2m1_levels, mids=e2m1_mids, mode="fwht_meancentered")
                    elif quant_scheme == "int4_g64":
                        gq = int_group_quant_dequant(g_orig, bits=4, group_size=64)
                    else:
                        gq = int_group_quant_dequant(g_orig, bits=3, group_size=64)
                    g_param.data.copy_(gq)
        torch.cuda.synchronize()
        return round(time.monotonic() - t_q, 2)

    def _set_routers_only(quant_scheme: str, *, quantize_router: bool) -> None:
        with torch.no_grad():
            for l_idx, layer in enumerate(layers):
                g_param = next(layer.mlp.gate.parameters())
                g_orig = backup_gates[l_idx].to(device=dev, dtype=g_param.dtype)
                if not quantize_router:
                    g_param.data.copy_(g_orig)
                elif quant_scheme == "nvfp4_naive":
                    g_param.data.copy_(nvfp4_block16_quant_dequant(g_orig, h16=h16, e4m3_lut=e4m3_lut, levels=e2m1_levels, mids=e2m1_mids, mode="naive"))
                elif quant_scheme == "nvfp4_mcfwht":
                    g_param.data.copy_(nvfp4_block16_quant_dequant(g_orig, h16=h16, e4m3_lut=e4m3_lut, levels=e2m1_levels, mids=e2m1_mids, mode="fwht_meancentered"))
                elif quant_scheme == "int4_g64":
                    g_param.data.copy_(int_group_quant_dequant(g_orig, bits=4, group_size=64))
                else:
                    g_param.data.copy_(int_group_quant_dequant(g_orig, bits=3, group_size=64))
        torch.cuda.synchronize()

    # ---- ARM 0: Exact BF16 Reference
    log("=== ARM 0: Exact BF16 Reference ===")
    ref = _run_eval_pass("bf16_ref")

    arm_results: dict[str, Any] = {}
    live_guard_results: dict[str, Any] = {}

    # Run 4 schemes: nvfp4_naive, nvfp4_mcfwht, int4_g64, int3_g64
    # For each scheme: quantize experts ONCE, then test (1) router quantized, (2) router FP16,
    # AND for nvfp4_naive & int3_g64 ALSO run LIVE causal Router-TubeGuard (5%) vs Random-5% vs Entropy-5%!
    for scheme in ("nvfp4_naive", "nvfp4_mcfwht", "int4_g64", "int3_g64"):
        log(f"=== SCHEME: {scheme} ===")
        q_s = _quantize_model_arm(scheme, quantize_router=True)
        log(f"  Quantized 10,240 experts + 40 routers ({scheme}) in {q_s}s")

        # (a) Weights + Router quantized
        cand_all = _run_eval_pass(f"{scheme}_all")
        m_all = compute_router_metrics_for_arm(
            f"{scheme}_all",
            layer_types=layer_types,
            ref_top8=ref["top8"],
            ref_mlp_out=ref["mlp_out"],
            ref_in_norm=ref["in_norm"],
            ref_out_top1=ref["out_top1"],
            ref_out_nll=ref["out_nll"],
            ref_out_margin=ref["out_margin"],
            cand_top8=cand_all["top8"],
            cand_r_margin=cand_all["r_margin"],
            cand_r_entropy=cand_all["r_entropy"],
            cand_mlp_out=cand_all["mlp_out"],
            cand_out_top1=cand_all["out_top1"],
            cand_out_nll=cand_all["out_nll"],
            cand_out_margin=cand_all["out_margin"],
            cand_out_entropy=cand_all["out_entropy"],
        )
        arm_results[f"{scheme}_all"] = m_all
        log(
            f"  [{scheme}_all] rtr_flip={m_all['router_any_flip_rate']*100:.2f}% | "
            f"AUROC(r_margin)={m_all['auroc_inference_observable_router_margin']['auroc']} | "
            f"L2_jump={m_all['activation_l2_jump_shock']['pooled_jump_ratio_median']}x "
            f"(strat_p={m_all['activation_l2_jump_shock']['stratified_perm_2000_p']:.4g}) | "
            f"RTG5-Rand5={m_all['router_tubeguard_offline_budgets']['5pct']['delta_tg_minus_random_pp']:+.2f}pp | "
            f"PPL={m_all['output_head_metrics']['quant_ppl']} | "
            f"H5_false_safe={m_all['output_head_metrics']['h5_false_safe_frac_of_flips']*100:.2f}%"
        )
        del cand_all

        # Live Causal Router-TubeGuard intervention (5% budget) on nvfp4_naive and int3_g64!
        if scheme in ("nvfp4_naive", "int3_g64"):
            lg_entry: dict[str, Any] = {}
            for g_mode in ("tubeguard_5pct", "entropy_5pct"):
                g_pass = _run_eval_pass(f"{scheme}_live_{g_mode}", live_router_guard=g_mode, guard_budget=0.05)
                gm = compute_router_metrics_for_arm(
                    f"{scheme}_live_{g_mode}",
                    layer_types=layer_types,
                    ref_top8=ref["top8"],
                    ref_mlp_out=ref["mlp_out"],
                    ref_in_norm=ref["in_norm"],
                    ref_out_top1=ref["out_top1"],
                    ref_out_nll=ref["out_nll"],
                    ref_out_margin=ref["out_margin"],
                    cand_top8=g_pass["top8"],
                    cand_r_margin=g_pass["r_margin"],
                    cand_r_entropy=g_pass["r_entropy"],
                    cand_mlp_out=g_pass["mlp_out"],
                    cand_out_top1=g_pass["out_top1"],
                    cand_out_nll=g_pass["out_nll"],
                    cand_out_margin=g_pass["out_margin"],
                    cand_out_entropy=g_pass["out_entropy"],
                )
                lg_entry[g_mode] = {
                    "router_any_flip_rate": gm["router_any_flip_rate"],
                    "router_mean_jaccard": gm["router_mean_jaccard"],
                    "output_head_metrics": gm["output_head_metrics"],
                }
                del g_pass

            # 3-seed live Random-5% causal null (each pass takes ~12s -> 36s!)
            r_flips, r_nlls, r_matches = [], [], []
            for r_sd in (701, 702, 703):
                gp = _run_eval_pass(f"{scheme}_live_rand5_s{r_sd}", live_router_guard="random_5pct", guard_budget=0.05, guard_seed=r_sd)
                inter_r = np.sum(ref["top8"][:, :, :, None] == gp["top8"][:, :, None, :], axis=(-1, -2))
                r_flips.append(float(np.mean(inter_r < 8)))
                r_nlls.append(float(np.mean(gp["out_nll"])))
                r_matches.append(float(np.mean(gp["out_top1"] == ref["out_top1"])))
                del gp
            lg_entry["random_5pct_3seed"] = {
                "router_any_flip_rate_mean": round(float(np.mean(r_flips)), 6),
                "router_any_flip_rate_std": round(float(np.std(r_flips)), 6),
                "quant_nll_mean": round(float(np.mean(r_nlls)), 6),
                "quant_ppl_mean": round(math.exp(min(float(np.mean(r_nlls)), 80.0)), 4),
                "output_argmax_match_mean": round(float(np.mean(r_matches)), 6),
            }
            live_guard_results[scheme] = lg_entry
            log(
                f"  [LIVE CAUSAL {scheme}] unguarded_rtr_flip={m_all['router_any_flip_rate']*100:.2f}% -> "
                f"TG5%={lg_entry['tubeguard_5pct']['router_any_flip_rate']*100:.2f}% vs "
                f"Rand5%={lg_entry['random_5pct_3seed']['router_any_flip_rate_mean']*100:.2f}% vs "
                f"Ent5%={lg_entry['entropy_5pct']['router_any_flip_rate']*100:.2f}%"
            )

        # (b) Experts quantized + ALL 40 Routers in FP16 (41.94 MB = 0.06% of 70 GB!)
        _set_routers_only(scheme, quantize_router=False)
        cand_fp16r = _run_eval_pass(f"{scheme}_router_fp16")
        m_fp16r = compute_router_metrics_for_arm(
            f"{scheme}_router_fp16",
            layer_types=layer_types,
            ref_top8=ref["top8"],
            ref_mlp_out=ref["mlp_out"],
            ref_in_norm=ref["in_norm"],
            ref_out_top1=ref["out_top1"],
            ref_out_nll=ref["out_nll"],
            ref_out_margin=ref["out_margin"],
            cand_top8=cand_fp16r["top8"],
            cand_r_margin=cand_fp16r["r_margin"],
            cand_r_entropy=cand_fp16r["r_entropy"],
            cand_mlp_out=cand_fp16r["mlp_out"],
            cand_out_top1=cand_fp16r["out_top1"],
            cand_out_nll=cand_fp16r["out_nll"],
            cand_out_margin=cand_fp16r["out_margin"],
            cand_out_entropy=cand_fp16r["out_entropy"],
        )
        arm_results[f"{scheme}_router_fp16"] = m_fp16r
        log(
            f"  [{scheme}_router_fp16] rtr_flip={m_fp16r['router_any_flip_rate']*100:.2f}% | "
            f"PPL={m_fp16r['output_head_metrics']['quant_ppl']} | "
            f"out_match={m_fp16r['output_head_metrics']['output_argmax_match']*100:.2f}% | "
            f"H5_false_safe={m_fp16r['output_head_metrics']['h5_false_safe_frac_of_flips']*100:.2f}%"
        )
        del cand_fp16r
        gc.collect()
        _flush(f"exp1b_checkpoint_{scheme}.json", {
            "scheme": scheme,
            "all": m_all,
            "router_fp16": m_fp16r,
            "live_guard": live_guard_results.get(scheme),
            "nvml_snapshot": nvml.snapshot(),
        })

    # Holm-Bonferroni across primary Exp 1B tests
    pvals_1b = {
        "nvfp4_naive_strat_l2_jump": float(arm_results["nvfp4_naive_all"]["activation_l2_jump_shock"]["stratified_perm_2000_p"]),
        "nvfp4_naive_rtg5_vs_rand5": float(arm_results["nvfp4_naive_all"]["router_tubeguard_offline_budgets"]["5pct"]["mcnemar_tg_vs_random_p"]),
        "nvfp4_mcfwht_strat_l2_jump": float(arm_results["nvfp4_mcfwht_all"]["activation_l2_jump_shock"]["stratified_perm_2000_p"]),
        "int4_strat_l2_jump": float(arm_results["int4_g64_all"]["activation_l2_jump_shock"]["stratified_perm_2000_p"]),
        "int3_strat_l2_jump": float(arm_results["int3_g64_all"]["activation_l2_jump_shock"]["stratified_perm_2000_p"]),
        "int3_rtg5_vs_rand5": float(arm_results["int3_g64_all"]["router_tubeguard_offline_budgets"]["5pct"]["mcnemar_tg_vs_random_p"]),
    }
    holm_1b = holm_bonferroni(pvals_1b)

    nvml_final = nvml.stop()
    master_receipt = {
        "schema": "wilkinson_tubeguard_1b_qwen4_moe.v1",
        "timestamp_utc": utc_now_iso(),
        "total_wall_seconds": elapsed_s(),
        "model_id": args.model_id,
        "architecture": {
            "num_layers": n_layers,
            "num_gdn_layers": n_gdn,
            "num_qsa_layers": n_qsa,
            "num_experts": 256,
            "top_k": gate_top_k,
            "norm_topk_prob": norm_topk_prob,
            "router_fp16_total_bytes": gate_param_total * 2,
        },
        "data_hashes": file_hashes,
        "n_chunks": n_chunks,
        "seq_len": seq_len,
        "n_tokens": n_tok,
        "nvml_telemetry": nvml_final,
        "arms": arm_results,
        "live_causal_router_tubeguard": live_guard_results,
        "holm_bonferroni_adjusted_pvalues": holm_1b,
    }
    _flush("exp1b_master_receipt.json", master_receipt)
    log(f"TubeGuard-1B COMPLETE in {elapsed_s()}s | NVML avg={nvml_final.get('nvml_avg_power_w')} W, Wh={nvml_final.get('energy_wh_run')}")


def main() -> None:
    p = argparse.ArgumentParser(description="TubeGuard-1B on Qwen/Qwen4-35B-A3B")
    p.add_argument("--cpu-selftest", action="store_true")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--test-eval-file", type=str, default="data/test_eval_80.jsonl")
    p.add_argument("--test-ppl-file", type=str, default="data/test_ppl_96.jsonl")
    p.add_argument("--out-dir", type=str, default="/tmp/exp1b_out")
    p.add_argument("--bucket-dir", type=str, default="")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--n-chunks", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=2)
    args = p.parse_args()
    if args.cpu_selftest:
        run_cpu_selftest()
        return
    run_gpu_experiment(args)


if __name__ == "__main__":
    main()
