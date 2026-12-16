#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""TubeGuard-1A: Live Off-Host HF Cloud Audit on SiliGoedel-V3.2 & Goedel-Prover-V3.

Tests pre-registered hypotheses:
  - Test A1 (H1): Real 64-layer calibration Hessian Wilkinson cliffs (a=0 Cholesky breakdown),
                  exact per-layer Wilkinson-tube damping a_ell*(H_ell, eps_b) vs fixed
                  a in {0.0, 0.01, 0.15} vs 5-seed layer-permuted a_ell* null.
  - Test A3 (H4): Real NVFP4 (E2M1 block-16 + E4M3 scale) tube factor Phi_16(x), exact
                  Walsh-DC dominance rate, |mu_b| decile stratification, and end-to-end
                  64-layer held-out Lean NLL/flip comparison across BF16, Naive NVFP4,
                  Un-centered FWHT-16 NVFP4, and Mean-Centered FWHT-16 NVFP4.
  - Test A2 (H2/H5): Strictly inference-observable logit-margin TubeGuard on LIVE
                  ahrazzle/SiliGoedel-V3.2 (2.125 bpw .slqw + LoRA) AND all 3 NVFP4 arms
                  vs 5-seed Random & Entropy nulls across k in {1%, 2%, 5%, 10%, 20%},
                  separating Tier-1 (FP16 lm_head only) vs Tier-2 (full FP16 step) recovery,
                  plus H5 false-safe upstream-drift blindspot quantification.

Zero bare assert statements; 10 Hz real NVML telemetry; atomic JSON receipt flushing.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

NVML_DISCLAIMER = (
    "Board-level GPU power sampled via NVML nvmlDeviceGetPowerUsage at 10 Hz "
    "(trapezoidal integration over wall time); excludes host CPU, DRAM, NIC, "
    "storage, and datacenter PUE overhead."
)

UPSTREAM_REPO = "PrincetonPLI/Goedel-Prover-V3"
UPSTREAM_REV = "a3c768ef80fa584bee63777bc68eecaf6c0858ca"
SILIGOEDEL_REPO = "ahrazzle/SiliGoedel-V3.2"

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
# 2. Exact Statistical Helpers (Wilson CI, DeLong AUROC, McNemar, Wilcoxon)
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
    """Exact two-sided binomial McNemar p-value on discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    # Use log-sum-exp for large n numerical stability
    log_half_n = -n * math.log(2.0)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(m + 1)
    ]
    mx = max(log_terms)
    tail = math.exp(mx) * sum(math.exp(lt - mx) for lt in log_terms)
    return float(min(1.0, 2.0 * tail))


def delong_auroc_ci(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Exact rank-based AUROC + DeLong (1988) 95% CI + AUPRC (higher score => positive)."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    pos_mask = y == 1
    neg_mask = y == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m == 0 or n == 0:
        return {"auroc": None, "ci95_low": None, "ci95_high": None, "auprc": None, "n_pos": m, "n_neg": n}

    # Mid-ranks for exact tie handling
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    N = len(s)
    while i < N:
        j = i + 1
        while j < N and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j

    r_pos = ranks[pos_mask]
    r_neg = ranks[neg_mask]

    # Within-group mid-ranks for DeLong structural components V10, V01
    def _midranks_1d(arr: np.ndarray) -> np.ndarray:
        idx = np.argsort(arr, kind="mergesort")
        a_s = arr[idx]
        out = np.empty(len(arr), dtype=np.float64)
        ii = 0
        nn = len(arr)
        while ii < nn:
            jj = ii + 1
            while jj < nn and a_s[jj] == a_s[ii]:
                jj += 1
            out[idx[ii:jj]] = 0.5 * (ii + jj - 1) + 1.0
            ii = jj
        return out

    r_pos_within = _midranks_1d(s[pos_mask])
    r_neg_within = _midranks_1d(s[neg_mask])

    v10 = (r_pos - r_pos_within) / float(n)
    v01 = 1.0 - (r_neg - r_neg_within) / float(m)
    auc = float(np.mean(v10))
    s10 = float(np.var(v10, ddof=1)) if m > 1 else 0.0
    s01 = float(np.var(v01, ddof=1)) if n > 1 else 0.0
    var_auc = s10 / float(m) + s01 / float(n)
    se = math.sqrt(max(var_auc, 0.0))
    z = 1.959963984540054
    ci_lo = max(0.0, auc - z * se)
    ci_hi = min(1.0, auc + z * se)

    # Exact step AUPRC (average precision)
    desc = np.argsort(-s, kind="mergesort")
    y_desc = y[desc]
    tp = np.cumsum(y_desc)
    prec = tp / np.arange(1, N + 1, dtype=np.float64)
    auprc = float(np.sum(prec[y_desc == 1]) / float(m))

    return {
        "auroc": round(auc, 6),
        "se_delong": round(se, 6),
        "ci95_low": round(ci_lo, 6),
        "ci95_high": round(ci_hi, 6),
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


# ---------------------------------------------------------------------------
# 3. Exact NVFP4 (E2M1 Block-16 + E4M3 Scale) & FWHT-16 (Naive / Un-c / MC)
# ---------------------------------------------------------------------------

E2M1_LEVELS = (
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
    0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
)
E2M1_MIDS = (
    -5.0, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25,
    0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
)


def make_h16_matrix(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device)
    for _ in range(3):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device))
    return (h / 4.0).to(dtype=dtype).contiguous()


def build_e4m3fn_pos_lut(device: torch.device) -> torch.Tensor:
    """Exact positive finite OCP FP8 E4M3FN representable values (codes 1..126, max=448.0)."""
    vals: list[float] = []
    for code in range(1, 127):  # 127 is NaN in E4M3FN
        exp = (code >> 3) & 0xF
        man = code & 0x7
        if exp == 0:
            v = (man / 8.0) * (2.0 ** -6)
        else:
            v = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    return torch.tensor(vals, dtype=torch.float32, device=device)


def quantize_fp8_e4m3_pos(x: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    x_clamped = x.clamp(min=float(lut[0].item()), max=float(lut[-1].item()))
    idx = torch.bucketize(x_clamped, lut)
    idx_hi = idx.clamp(max=lut.numel() - 1)
    idx_lo = (idx - 1).clamp(min=0)
    v_lo = lut[idx_lo]
    v_hi = lut[idx_hi]
    choose_hi = (x_clamped - v_lo) > (v_hi - x_clamped)
    return torch.where(choose_hi, v_hi, v_lo)


def nvfp4_block16_quant_dequant(
    w: torch.Tensor,
    *,
    h16: torch.Tensor,
    e4m3_lut: torch.Tensor,
    mode: str = "naive",
    collect_stats: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact NVFP4 block-16 (E2M1 + E4M3 block scale + FP32 global scale).

    mode in {"naive", "fwht_uncentered", "fwht_meancentered"}.
    """
    require(mode in ("naive", "fwht_uncentered", "fwht_meancentered"), f"bad nvfp4 mode: {mode}")
    orig_shape = w.shape
    orig_dtype = w.dtype
    k_dim = int(orig_shape[-1])
    require(k_dim % 16 == 0, f"last dim {k_dim} not divisible by 16")

    x = w.to(torch.float32).reshape(-1, 16)
    stats: dict[str, Any] = {}

    if collect_stats:
        l2 = torch.linalg.vector_norm(x, dim=-1).clamp(min=1e-12)
        linf = x.abs().amax(dim=-1)
        phi_raw = (4.0 * linf / l2).clamp(1.0, 4.0)
        y_raw_h = x @ h16
        w0_abs = y_raw_h[:, 0].abs()
        wac_max = y_raw_h[:, 1:].abs().amax(dim=-1)
        dc_dom = (w0_abs > wac_max).float()
        phi_fwht_u = (4.0 * y_raw_h.abs().amax(dim=-1) / l2).clamp(1.0, 4.0)
        mu_s = x.mean(dim=-1, keepdim=True)
        xc_s = x - mu_s
        yc_s = xc_s @ h16
        phi_fwht_mc = (4.0 * yc_s.abs().amax(dim=-1) / l2).clamp(0.0, 4.0)
        stats["phi16_raw_mean"] = float(phi_raw.mean().item())
        stats["phi16_raw_p95"] = float(torch.quantile(phi_raw, 0.95).item())
        stats["phi16_raw_p99"] = float(torch.quantile(phi_raw, 0.99).item())
        stats["phi16_fwht_u_mean"] = float(phi_fwht_u.mean().item())
        stats["phi16_fwht_u_p99"] = float(torch.quantile(phi_fwht_u, 0.99).item())
        stats["phi16_fwht_mc_mean"] = float(phi_fwht_mc.mean().item())
        stats["phi16_fwht_mc_p99"] = float(torch.quantile(phi_fwht_mc, 0.99).item())
        stats["dc_walsh_dominance_frac"] = float(dc_dom.mean().item())
        stats["abs_mu_vec"] = mu_s.squeeze(-1).abs()
        stats["x_orig_ref"] = x

    if mode == "naive":
        z = x
        mu = None
    elif mode == "fwht_uncentered":
        z = x @ h16
        mu = None
    else:
        mu = x.mean(dim=-1, keepdim=True)
        z = (x - mu) @ h16

    amax_block = z.abs().amax(dim=-1, keepdim=True)
    amax_global = float(amax_block.max().item())
    if amax_global <= 1e-12:
        dq = x.clone()
        return dq.reshape(orig_shape).to(orig_dtype), stats

    # Two-level NVFP4 scaling: global FP32 scale so max block scale maps to 448.0 * 6.0
    s_global = amax_global / (6.0 * 448.0)
    s_block_ideal = (amax_block / (6.0 * s_global)).clamp(min=0.0)
    nonzero_blk = (amax_block > 1e-12).squeeze(-1)
    s_block_q = torch.zeros_like(s_block_ideal)
    if bool(nonzero_blk.any()):
        s_block_q[nonzero_blk] = quantize_fp8_e4m3_pos(s_block_ideal[nonzero_blk], e4m3_lut)
    eff_scale = (s_block_q * s_global).clamp(min=1e-12)

    scaled = (z / eff_scale).clamp(-6.0, 6.0)
    levels = torch.tensor(E2M1_LEVELS, dtype=torch.float32, device=w.device)
    mids = torch.tensor(E2M1_MIDS, dtype=torch.float32, device=w.device)
    q_idx = torch.bucketize(scaled, mids)
    z_q = levels[q_idx] * eff_scale
    z_q = torch.where(amax_block > 1e-12, z_q, torch.zeros_like(z_q))

    if mode == "naive":
        x_q = z_q
    elif mode == "fwht_uncentered":
        x_q = z_q @ h16  # H16 is symmetric orthogonal: H16^T = H16
    else:
        x_q = (z_q @ h16) + mu.to(torch.bfloat16).to(torch.float32)  # Option A: BF16 stored DC

    if collect_stats:
        blk_mse = (x - x_q).pow(2).mean(dim=-1)
        stats["block_mse_vec"] = blk_mse
        stats["total_mse"] = float(blk_mse.mean().item())
        stats["deadzone_frac"] = float(((z.abs() > 0) & (z_q == 0)).float().mean().item())
        stats.pop("x_orig_ref", None)

    return x_q.reshape(orig_shape).to(orig_dtype), stats


# ---------------------------------------------------------------------------
# 4. Exact Per-Layer Wilkinson-Tube Optimal Damping a_ell*(H_ell, eps_b)
#    & 3-Bit PC-WSC (GPTQ) Quantizer for Test A1
# ---------------------------------------------------------------------------

def compute_wilkinson_optimal_a(
    eigvals: np.ndarray,
    *,
    eps_b: float = 0.08,
    eps_h: float = 1e-4,
) -> dict[str, Any]:
    """Compute exact Wilkinson-tube floor a_safe, minimax a_mm, and combined a_ell*."""
    ev = np.sort(np.asarray(eigvals, dtype=np.float64))
    d = len(ev)
    lam_1 = float(max(ev[-1], 1e-18))
    lam_d = float(max(ev[0], 0.0))
    mean_diag = float(max(np.mean(np.maximum(ev, 0.0)), 1e-18))
    # Signal subspace floor: smallest eigenvalue > 1e-4 * lam_1 (prevents null-mode minimax degeneracy!)
    sig_mask = ev > (1e-4 * lam_1)
    rank_sig = int(np.sum(sig_mask))
    lam_sig = float(ev[sig_mask][0]) if rank_sig > 0 else lam_1

    # Theorem 1: exact Cholesky stability floor a_safe = max(0, (eps_h*lam_1 - lam_d)/(1-eps_h))
    a_safe = max(0.0, (eps_h * lam_1 - lam_d) / max(1.0 - eps_h, 1e-6))

    # Theorem 2: exact closed-form minimax root on [lam_sig, lam_1]
    eb2 = eps_b * eps_b
    s_sum = lam_1 + lam_sig
    p_prod = lam_1 * lam_sig
    disc = ((1.0 - eb2) ** 2) * (s_sum ** 2) + 16.0 * eb2 * p_prod
    a_mm = (-(1.0 - eb2) * s_sum + math.sqrt(max(disc, 0.0))) / 4.0

    a_star_abs = max(a_safe, a_mm)
    a_star_rel = a_star_abs / mean_diag
    kappa_raw = lam_1 / max(lam_d, 1e-18)
    kappa_heur = (lam_1 + 0.15 * mean_diag) / (lam_d + 0.15 * mean_diag)
    kappa_star = (lam_1 + a_star_abs) / (lam_d + a_star_abs)
    return {
        "d": d,
        "lam_1": lam_1,
        "lam_d": lam_d,
        "lam_sig": lam_sig,
        "rank_sig": rank_sig,
        "mean_diag": mean_diag,
        "kappa_raw": kappa_raw,
        "kappa_heur_015": kappa_heur,
        "kappa_star": kappa_star,
        "a_safe_abs": a_safe,
        "a_mm_abs": a_mm,
        "a_star_abs": a_star_abs,
        "a_star_rel_unclamped": a_star_rel,
        "a_star_rel": float(min(max(a_star_rel, 1e-5), 0.50)),
    }


def pcwsc_int3_quant_dequant(
    w: torch.Tensor,
    h_mat: torch.Tensor,
    *,
    a_rel: float,
    bits: int = 3,
    group_size: int = 128,
    block_size: int = 128,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact block-GPTQ / PC-WSC asymmetric/symmetric INT3 quantization with damping a_rel."""
    dev = w.device
    wf = w.to(torch.float32).clone()
    rows, cols = wf.shape
    h64 = h_mat.to(device=dev, dtype=torch.float64).clone()
    h64 = 0.5 * (h64 + h64.t())
    mean_diag = float(torch.diagonal(h64).mean().item())
    if not math.isfinite(mean_diag) or mean_diag <= 1e-12:
        mean_diag = 1.0

    idx = torch.arange(cols, device=dev)
    chol_failed_direct = False
    jitter_used = 0.0
    h_a = h64.clone()
    h_a[idx, idx] += float(a_rel) * mean_diag

    l_mat = None
    try:
        l_mat = torch.linalg.cholesky(h_a)
    except RuntimeError:
        chol_failed_direct = True
        # Minimal fallback jitter only so we can measure catastrophic explosion honestly
        for exp_j in (-12, -10, -8, -6, -4, -2):
            try:
                jitter_used = (10.0 ** exp_j) * mean_diag
                ht = h_a.clone()
                ht[idx, idx] += jitter_used
                l_mat = torch.linalg.cholesky(ht)
                h_a = ht
                break
            except RuntimeError:
                continue
    require(l_mat is not None, f"Cholesky totally failed even with fallback jitter for a_rel={a_rel}")

    h_inv = torch.cholesky_inverse(l_mat)
    h_inv = 0.5 * (h_inv + h_inv.t())
    # Upper Cholesky U of H_a^{-1}: U^T U = H_a^{-1}
    u_inv = None
    inv_jitter = 0.0
    diag_inv_m = max(float(torch.diagonal(h_inv).mean().item()), 1e-12)
    for j_mul in (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
        try:
            hi_try = h_inv if j_mul == 0.0 else (h_inv + torch.eye(cols, dtype=torch.float64, device=dev) * (j_mul * diag_inv_m))
            u_inv = torch.linalg.cholesky(hi_try, upper=True).to(torch.float32)
            inv_jitter = j_mul
            break
        except RuntimeError:
            continue
    require(u_inv is not None, "Upper Cholesky of H_a^{-1} failed")

    qmax = float((1 << (bits - 1)) - 1)  # 3 for INT3 -> {-3,-2,-1,0,1,2,3}
    q = torch.zeros_like(wf)
    # Precompute group scales on initial weights
    for b0 in range(0, cols, block_size):
        b1 = min(cols, b0 + block_size)
        blk = wf[:, b0:b1].clone()
        q_blk = torch.zeros_like(blk)
        err_blk = torch.zeros_like(blk)
        u_bb = u_inv[b0:b1, b0:b1]
        # Compute group scale per block (group_size == block_size == 128)
        sc = (blk.abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
        for j in range(b1 - b0):
            wj = blk[:, j]
            d_jj = float(u_bb[j, j].item())
            if not math.isfinite(d_jj) or abs(d_jj) < 1e-12:
                d_jj = 1e-12
            qj = torch.round(wj / sc[:, 0]).clamp(-qmax, qmax) * sc[:, 0]
            q_blk[:, j] = qj
            ej = (wj - qj) / d_jj
            err_blk[:, j] = ej
            if j + 1 < (b1 - b0):
                blk[:, j + 1 :] -= ej.unsqueeze(1) * u_bb[j, j + 1 :].unsqueeze(0)
        q[:, b0:b1] = q_blk
        if b1 < cols:
            wf[:, b1:] -= err_blk @ u_inv[b0:b1, b1:]

    # Guard against NaN/Inf explosion at a=0
    nonfinite_frac = float((~torch.isfinite(q)).float().mean().item())
    if nonfinite_frac > 0.0:
        q = torch.nan_to_num(q, nan=0.0, posinf=1e4, neginf=-1e4)
    # Exact Hessian-weighted MSE: tr((W - Q) H (W - Q)^T) / (rows * cols)
    diff = (w.to(torch.float32) - q).to(torch.float64)
    h_mse = float(torch.sum((diff @ h64) * diff).item()) / float(rows * cols)
    frob_mse = float(diff.pow(2).mean().item())
    return q.to(w.dtype), {
        "chol_failed_direct": chol_failed_direct,
        "jitter_used_rel": jitter_used / mean_diag,
        "inv_jitter_rel": inv_jitter,
        "nonfinite_frac": nonfinite_frac,
        "hessian_weighted_mse": h_mse,
        "frob_mse": frob_mse,
    }


# ---------------------------------------------------------------------------
# 5. TubeGuard & Matched-Null Evaluation Suite (Strictly Inference-Observable)
# ---------------------------------------------------------------------------

def evaluate_tubeguard_arm(
    arm_name: str,
    *,
    ref_top1: np.ndarray,
    ref_nll_tok: np.ndarray,
    ref_margin_posthoc: np.ndarray,
    q_top1: np.ndarray,
    q_nll_tok: np.ndarray,
    q_margin: np.ndarray,
    q_entropy: np.ndarray,
    q_hnorm: np.ndarray,
    tier1_top1: np.ndarray | None = None,
    tier1_nll_tok: np.ndarray | None = None,
    budgets: Sequence[float] = (0.01, 0.02, 0.05, 0.10, 0.20),
    random_seeds: Sequence[int] = (101, 102, 103, 104, 105),
) -> dict[str, Any]:
    """Compute strictly inference-observable TubeGuard metrics, nulls, CIs & H5 blindspot."""
    n = int(len(ref_top1))
    require(n > 0, "empty token evaluation array")
    flipped = (q_top1 != ref_top1).astype(np.int8)
    n_flips = int(np.sum(flipped))
    flip_rate, flip_lo, flip_hi = wilson_ci(n_flips, n)

    # Strictly inference-observable risk scores (higher => more likely to flip => escalate first)
    score_margin = -q_margin.astype(np.float64)
    score_norm_margin = -(q_margin.astype(np.float64) / np.maximum(q_hnorm.astype(np.float64), 1e-6))
    score_entropy = q_entropy.astype(np.float64)
    score_posthoc_ref_margin = -ref_margin_posthoc.astype(np.float64)  # Diagnostic ONLY!

    auroc_margin = delong_auroc_ci(flipped, score_margin)
    auroc_norm = delong_auroc_ci(flipped, score_norm_margin)
    auroc_entropy = delong_auroc_ci(flipped, score_entropy)
    auroc_posthoc = delong_auroc_ci(flipped, score_posthoc_ref_margin)

    # H5 False-Safe Upstream-Drift Blindspot: fraction of flips in top 50% of quantized margin!
    med_q_margin = float(np.median(q_margin))
    flips_in_top50 = int(np.sum((flipped == 1) & (q_margin >= med_q_margin)))
    fs_rate, fs_lo, fs_hi = wilson_ci(flips_in_top50, max(n_flips, 1)) if n_flips > 0 else (0.0, 0.0, 0.0)

    # Decile flip profile by quantized margin (decile 0 = smallest margin, decile 9 = largest)
    q_edges = np.quantile(q_margin, np.linspace(0.0, 1.0, 11))
    decile_profile: list[dict[str, Any]] = []
    for d_i in range(10):
        lo_v, hi_v = float(q_edges[d_i]), float(q_edges[d_i + 1])
        if d_i < 9:
            mask = (q_margin >= lo_v) & (q_margin < hi_v)
        else:
            mask = (q_margin >= lo_v) & (q_margin <= hi_v)
        cnt = int(np.sum(mask))
        flp = int(np.sum(flipped[mask]))
        decile_profile.append({
            "decile": d_i,
            "margin_lo": round(lo_v, 5),
            "margin_hi": round(hi_v, 5),
            "n_tokens": cnt,
            "n_flips": flp,
            "flip_rate": round(flp / float(max(cnt, 1)), 6),
        })

    # Budget escalation table across k in {1%, 2%, 5%, 10%, 20%}
    budget_results: dict[str, Any] = {}
    order_margin = np.argsort(-score_margin, kind="mergesort")
    order_norm = np.argsort(-score_norm_margin, kind="mergesort")
    order_entropy = np.argsort(-score_entropy, kind="mergesort")

    for b in budgets:
        k_esc = max(1, int(round(b * n)))
        b_key = f"{int(round(b * 100))}pct"

        def _eval_idx(sel_idx: np.ndarray) -> dict[str, Any]:
            mask = np.zeros(n, dtype=bool)
            mask[sel_idx] = True
            caught = int(np.sum(flipped[mask]))
            rec, rec_lo, rec_hi = wilson_ci(caught, max(n_flips, 1)) if n_flips > 0 else (1.0, 0.0, 1.0)
            # Tier-2 (full FP16 step) post-escalation exact match & NLL
            rem_flips_t2 = n_flips - caught
            match_t2, mt2_lo, mt2_hi = wilson_ci(n - rem_flips_t2, n)
            nll_t2 = float(np.mean(np.where(mask, ref_nll_tok, q_nll_tok)))
            out_d: dict[str, Any] = {
                "k_escalated": k_esc,
                "flips_caught": caught,
                "flip_recall": rec,
                "flip_recall_ci95": [rec_lo, rec_hi],
                "tier2_argmax_match": match_t2,
                "tier2_argmax_match_ci95": [mt2_lo, mt2_hi],
                "tier2_nll": round(nll_t2, 6),
                "tier2_ppl": round(math.exp(min(nll_t2, 80.0)), 4),
            }
            if tier1_top1 is not None and tier1_nll_tok is not None:
                final_t1 = np.where(mask, tier1_top1, q_top1)
                t1_matches = int(np.sum(final_t1 == ref_top1))
                t1_fixed = int(np.sum((flipped == 1) & mask & (tier1_top1 == ref_top1)))
                t1_m, t1_lo, t1_hi = wilson_ci(t1_matches, n)
                t1_nll = float(np.mean(np.where(mask, tier1_nll_tok, q_nll_tok)))
                out_d["tier1_headonly_flips_fixed"] = t1_fixed
                out_d["tier1_headonly_fix_rate_of_caught"] = round(t1_fixed / float(max(caught, 1)), 6)
                out_d["tier1_headonly_argmax_match"] = t1_m
                out_d["tier1_headonly_argmax_match_ci95"] = [t1_lo, t1_hi]
                out_d["tier1_headonly_nll"] = round(t1_nll, 6)
            return out_d

        res_tg = _eval_idx(order_margin[:k_esc])
        res_tg_norm = _eval_idx(order_norm[:k_esc])
        res_ent = _eval_idx(order_entropy[:k_esc])

        # 5-seed Random null
        rand_recalls: list[float] = []
        rand_t2_matches: list[float] = []
        rand_t2_nlls: list[float] = []
        first_rand_mask = None
        for sd in random_seeds:
            rng = np.random.default_rng(sd)
            r_idx = rng.choice(n, size=k_esc, replace=False)
            r_res = _eval_idx(r_idx)
            rand_recalls.append(float(r_res["flip_recall"]))
            rand_t2_matches.append(float(r_res["tier2_argmax_match"]))
            rand_t2_nlls.append(float(r_res["tier2_nll"]))
            if first_rand_mask is None:
                first_rand_mask = np.zeros(n, dtype=bool)
                first_rand_mask[r_idx] = True

        # Exact McNemar on flipped tokens: TubeGuard vs Random (seed 101) and TubeGuard vs Entropy
        tg_mask = np.zeros(n, dtype=bool)
        tg_mask[order_margin[:k_esc]] = True
        ent_mask = np.zeros(n, dtype=bool)
        ent_mask[order_entropy[:k_esc]] = True
        f_bool = flipped == 1
        b_vs_r = int(np.sum(f_bool & tg_mask & (~first_rand_mask)))
        c_vs_r = int(np.sum(f_bool & (~tg_mask) & first_rand_mask))
        p_mcnemar_rand = exact_mcnemar_pvalue(b_vs_r, c_vs_r)

        b_vs_e = int(np.sum(f_bool & tg_mask & (~ent_mask)))
        c_vs_e = int(np.sum(f_bool & (~tg_mask) & ent_mask))
        p_mcnemar_ent = exact_mcnemar_pvalue(b_vs_e, c_vs_e)

        rand_mean_rec = float(np.mean(rand_recalls))
        delta_vs_rand_pp = round((float(res_tg["flip_recall"]) - rand_mean_rec) * 100.0, 3)
        delta_vs_ent_pp = round((float(res_tg["flip_recall"]) - float(res_ent["flip_recall"])) * 100.0, 3)

        budget_results[b_key] = {
            "tubeguard_margin": res_tg,
            "tubeguard_norm_margin": res_tg_norm,
            "null_entropy": res_ent,
            "null_random_5seed": {
                "flip_recall_mean": round(rand_mean_rec, 6),
                "flip_recall_std": round(float(np.std(rand_recalls)), 6),
                "tier2_argmax_match_mean": round(float(np.mean(rand_t2_matches)), 6),
                "tier2_nll_mean": round(float(np.mean(rand_t2_nlls)), 6),
            },
            "delta_tg_minus_random_pp": delta_vs_rand_pp,
            "delta_tg_minus_entropy_pp": delta_vs_ent_pp,
            "mcnemar_tg_vs_random_p": p_mcnemar_rand,
            "mcnemar_tg_vs_entropy_p": p_mcnemar_ent,
        }

    # Autoregressive L-token trajectory survival (1 - p_flip)^L before & after 10% TubeGuard
    p_base = flip_rate
    p_after_10 = 1.0 - float(budget_results["10pct"]["tubeguard_margin"]["tier2_argmax_match"])
    survival = {}
    for L in (64, 128, 256, 512):
        survival[f"L{L}"] = {
            "base_survival": round((1.0 - p_base) ** L, 6),
            "tubeguard_10pct_survival": round((1.0 - p_after_10) ** L, 6),
        }

    base_nll = float(np.mean(q_nll_tok))
    ref_nll = float(np.mean(ref_nll_tok))
    return {
        "arm": arm_name,
        "n_tokens": n,
        "ref_nll": round(ref_nll, 6),
        "ref_ppl": round(math.exp(min(ref_nll, 80.0)), 4),
        "quant_nll": round(base_nll, 6),
        "quant_ppl": round(math.exp(min(base_nll, 80.0)), 4),
        "n_flips": n_flips,
        "flip_rate": flip_rate,
        "flip_rate_ci95": [flip_lo, flip_hi],
        "argmax_match_rate": round(1.0 - flip_rate, 6),
        "auroc_inference_observable_margin": auroc_margin,
        "auroc_inference_observable_norm_margin": auroc_norm,
        "auroc_inference_observable_entropy": auroc_entropy,
        "auroc_posthoc_fp16_margin_diagnostic_only": auroc_posthoc,
        "h5_false_safe_blindspot": {
            "median_quant_margin": round(med_q_margin, 6),
            "flips_in_top50_quant_margin": flips_in_top50,
            "false_safe_frac_of_flips": fs_rate,
            "false_safe_ci95": [fs_lo, fs_hi],
            "decile_flip_profile": decile_profile,
        },
        "budgets": budget_results,
        "autoregressive_survival": survival,
        "kill_gate_h2_10pct_pass": bool(
            (auroc_margin["auroc"] is not None and auroc_margin["auroc"] >= 0.80)
            and (budget_results["10pct"]["delta_tg_minus_random_pp"] >= 25.0)
        ),
    }


# ---------------------------------------------------------------------------
# 6. CPU Self-Test (Fast, Deterministic, Zero Network/GPU)
# ---------------------------------------------------------------------------

def run_cpu_selftest() -> None:
    log("Running Exp 1A CPU self-test ...")
    dev = torch.device("cpu")
    h16 = make_h16_matrix(dev)
    err_orth = float(torch.max(torch.abs(h16 @ h16.t() - torch.eye(16))).item())
    require(err_orth < 1e-6, f"H16 orthogonality failed: {err_orth}")

    lut = build_e4m3fn_pos_lut(dev)
    require(lut.numel() == 126 and abs(float(lut[-1].item()) - 448.0) < 1e-6, "bad E4M3 LUT")

    # Verify DC spike witness x = 1_16: raw Phi=1, un-centered FWHT Phi=4, MC-FWHT Phi=0!
    x_dc = torch.ones((4, 16), dtype=torch.float32) * 3.0
    _, st_dc = nvfp4_block16_quant_dequant(x_dc, h16=h16, e4m3_lut=lut, mode="fwht_meancentered", collect_stats=True)
    require(abs(st_dc["phi16_raw_mean"] - 1.0) < 1e-5, f"expected raw Phi=1, got {st_dc['phi16_raw_mean']}")
    require(abs(st_dc["phi16_fwht_u_mean"] - 4.0) < 1e-5, f"expected un-c FWHT Phi=4, got {st_dc['phi16_fwht_u_mean']}")
    require(st_dc["phi16_fwht_mc_mean"] < 1e-5, f"expected MC-FWHT Phi=0, got {st_dc['phi16_fwht_mc_mean']}")
    require(abs(st_dc["dc_walsh_dominance_frac"] - 1.0) < 1e-5, "expected DC dominance=1.0")

    # Verify optimal damping witness W4: lam_1=1, lam_d=4/13, eps_b=0.5 => a_mm = 1/8 = 0.125
    w4 = compute_wilkinson_optimal_a(np.array([4.0 / 13.0, 1.0]), eps_b=0.5, eps_h=1e-6)
    require(abs(w4["a_mm_abs"] - 0.125) < 1e-9, f"W4 minimax mismatch: {w4['a_mm_abs']}")

    # Verify PC-WSC INT3 quantizer on rank-deficient toy Hessian
    rng_t = torch.Generator().manual_seed(7)
    x_toy = torch.randn((32, 64), generator=rng_t)
    h_toy = (x_toy.t() @ x_toy) / 32.0  # rank <= 32 < 64 => singular at a=0!
    w_toy = torch.randn((16, 64), generator=rng_t)
    _, st_a0 = pcwsc_int3_quant_dequant(w_toy, h_toy, a_rel=0.0, bits=3, group_size=64, block_size=64)
    _, st_a15 = pcwsc_int3_quant_dequant(w_toy, h_toy, a_rel=0.15, bits=3, group_size=64, block_size=64)
    require(st_a0["chol_failed_direct"], "Expected rank-deficient Hessian to fail Cholesky at a=0")
    require(not st_a15["chol_failed_direct"], "Expected a=0.15 to pass Cholesky")

    # Verify DeLong AUROC + TubeGuard metrics (10% flip rate, clean separation)
    y_t = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0] * 10, dtype=np.int8)
    q_m = np.where(y_t == 1, 0.2, 5.0)
    r_top = np.zeros(100, dtype=np.int64)
    q_top = np.where(y_t == 1, 1, 0).astype(np.int64)
    res = evaluate_tubeguard_arm(
        "selftest",
        ref_top1=r_top,
        ref_nll_tok=np.ones(100),
        ref_margin_posthoc=q_m,
        q_top1=q_top,
        q_nll_tok=np.ones(100) * 1.5,
        q_margin=q_m,
        q_entropy=np.where(y_t == 1, 2.0, 0.1),
        q_hnorm=np.ones(100),
    )
    require(res["auroc_inference_observable_margin"]["auroc"] == 1.0, "Expected AUROC=1.0 on separable toy")
    require(res["kill_gate_h2_10pct_pass"], "Expected selftest kill gate PASS")
    log("Exp 1A CPU self-test PASSED!")


# ---------------------------------------------------------------------------
# 7. Full GPU Run on HF Cloud (a100-large 80 GB)
# ---------------------------------------------------------------------------

def run_gpu_experiment(args: argparse.Namespace) -> None:
    src_dir = Path(args.core_dir).resolve()
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from huggingface_hub import hf_hub_download, snapshot_download
    from tokenizers import Tokenizer

    from siligoedel_v32b_core import (
        CODEC_FP32_RAW,
        GoedelArch,
        Qwen35TextModel,
        _rmsnorm_qwen35,
        build_pure_init_token_chunks,
        classify_goedel_tensor,
        load_lora_safetensors,
        load_pure_init_jsonl,
        rotate_hessian_h64,
        unpack_slqw4_to_sd,
    )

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
    log(f"Device: {dev} | GPU: {nvml.gpu_name} ({nvml.vram_total_gib} GiB)")

    # Verify disjointness & SHA-256 of data splits
    cal_path = Path(args.cal_train_file)
    ppl_path = Path(args.test_ppl_file)
    eval_path = Path(args.test_eval_file)
    cal_rows = load_pure_init_jsonl(cal_path)
    ppl_rows = load_pure_init_jsonl(ppl_path)
    eval_rows = load_pure_init_jsonl(eval_path)
    cal_sigs = {r["statement_signature"] for r in cal_rows}
    ppl_sigs = {r["statement_signature"] for r in ppl_rows}
    eval_sigs = {r["statement_signature"] for r in eval_rows}
    require(len(cal_sigs & ppl_sigs) == 0 and len(cal_sigs & eval_sigs) == 0, "Train/test leakage detected!")
    data_hashes = {
        "cal_train_sha256": sha256_file(cal_path),
        "test_ppl_sha256": sha256_file(ppl_path),
        "test_eval_sha256": sha256_file(eval_path),
        "n_cal_rows": len(cal_rows),
        "n_ppl_rows": len(ppl_rows),
        "n_eval_rows": len(eval_rows),
        "disjoint_verified": True,
    }
    log(f"Verified disjoint splits: cal={len(cal_rows)}, ppl={len(ppl_rows)}, eval={len(eval_rows)}")

    # Download PrincetonPLI/Goedel-Prover-V3 (pinned rev) + ahrazzle/SiliGoedel-V3.2
    log(f"Downloading {UPSTREAM_REPO}@{UPSTREAM_REV[:12]} ...")
    t_dl = time.monotonic()
    model_dir = Path(
        snapshot_download(
            repo_id=UPSTREAM_REPO,
            revision=UPSTREAM_REV,
            allow_patterns=["config.json", "tokenizer.json", "model.safetensors.index.json", "*.safetensors"],
        )
    )
    log(f"Downloading {SILIGOEDEL_REPO} (slqw + lora) ...")
    slqw_path = Path(hf_hub_download(repo_id=SILIGOEDEL_REPO, filename="siligoedel_v3_2.slqw"))
    lora_path = Path(hf_hub_download(repo_id=SILIGOEDEL_REPO, filename="lora_k1_recovery.safetensors"))
    log(f"Downloads complete in {time.monotonic() - t_dl:.1f}s")

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    arch = GoedelArch.from_config_dict(cfg)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    idx_json = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_json["weight_map"]

    # Build contiguous token chunks (cal: 32 x 512 = 16,384 tok; held-out test: 16 x 512 = 8,192 tok)
    cal_chunks = build_pure_init_token_chunks(cal_rows, tok, seq_len=512, max_chunks=args.n_cal_chunks)
    test_chunks = build_pure_init_token_chunks(ppl_rows, tok, seq_len=512, max_chunks=args.n_test_chunks)
    n_cal = len(cal_chunks)
    n_test = len(test_chunks)
    seq_len = 512
    n_test_tok = n_test * seq_len
    log(f"Chunks ready: cal={n_cal}x{seq_len} ({n_cal*seq_len} tok), test={n_test}x{seq_len} ({n_test_tok} tok)")

    # Helper to load individual layers from safetensors
    from safetensors import safe_open

    layer_keys: list[list[str]] = [[] for _ in range(arch.num_layers)]
    for name in sorted(weight_map.keys()):
        if name.startswith("model.language_model.layers."):
            li = int(name.split(".")[3])
            layer_keys[li].append(name)

    def _load_keys(keys: Sequence[str]) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = {}
        for k in keys:
            by_shard.setdefault(weight_map[k], []).append(k)
        out: dict[str, torch.Tensor] = {}
        for sh, ks in sorted(by_shard.items()):
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as sf:
                for k in ks:
                    cls = classify_goedel_tensor(k)
                    t_cpu = sf.get_tensor(k)
                    if cls is not None and cls[2] == "cpu_mmap":
                        out[k] = t_cpu.to(dtype=torch.bfloat16).contiguous()
                    elif cls is not None and cls[1] == CODEC_FP32_RAW:
                        out[k] = t_cpu.to(device=dev, dtype=torch.float32).contiguous()
                    else:
                        out[k] = t_cpu.to(device=dev, dtype=torch.bfloat16).contiguous()
        return out

    # Embed cal & test chunks once
    emb_sd = _load_keys(["model.language_model.embed_tokens.weight"])
    emb_w = emb_sd["model.language_model.embed_tokens.weight"]

    def _embed_chunks(chunks: Sequence[Sequence[int]]) -> torch.Tensor:
        out = torch.empty((len(chunks), seq_len, arch.hidden_size), dtype=torch.bfloat16, device="cpu")
        with torch.no_grad():
            for i, ch in enumerate(chunks):
                ids_t = torch.tensor(ch[:-1], dtype=torch.int64, device=emb_w.device)
                out[i] = F.embedding(ids_t, emb_w).to(device="cpu", dtype=torch.bfloat16)
        return out

    h_cal_cpu = _embed_chunks(cal_chunks)
    h_test_bf16 = _embed_chunks(test_chunks)
    # 3 NVFP4 arms streamed simultaneously over the SAME 64 safetensors passes (4x faster I/O!)
    h_test_nv_naive = h_test_bf16.clone()
    h_test_nv_fwht_u = h_test_bf16.clone()
    h_test_nv_fwht_mc = h_test_bf16.clone()
    del emb_w, emb_sd

    helper = Qwen35TextModel(arch, {}, device=str(dev))
    pos_1 = torch.arange(seq_len, dtype=torch.int64, device=dev).unsqueeze(0)
    cos_1, sin_1 = helper._rope_cos_sin(pos_1, torch.bfloat16)
    h16 = make_h16_matrix(dev, dtype=torch.float32)
    e4m3_lut = build_e4m3fn_pos_lut(dev)

    # ---- PASS 1: Single 64-Layer Stream for:
    #   (i) Exact BF16 teacher + 64-layer Calibration Hessians + A1 Spectral Cliff & per-layer a_ell*
    #   (ii) Exact A3 NVFP4 block-16 Phi_16 + DC-dominance + |mu_b| decile audit + 3 full 64-layer NVFP4 arms
    log("=== STAGE 1: 64-Layer Stream (BF16 Ref + 64 Hessians + 3 NVFP4 Arms + Phi_16 Audit) ===")
    t_s1 = time.monotonic()

    layer_hessian_spectra: list[dict[str, Any]] = []
    # Store 16 representative layers' H_ell + primary proj for A1 exact 3-bit PC-WSC comparison
    # AND all 64 layers' spectral diagnostics & a_ell*!
    a1_audit_layers = list(range(0, arch.num_layers, 4))  # 16 layers spanning 0,4,8,...,60 (both GDN & QSA!)
    a1_per_layer_results: list[dict[str, Any]] = []

    # Accumulators for A3 Phi_16 and |mu_b| decile stats across weights
    phi_raw_list: list[float] = []
    phi_fwht_u_list: list[float] = []
    phi_fwht_mc_list: list[float] = []
    dc_dom_list: list[float] = []
    decile_mse_naive = np.zeros(10, dtype=np.float64)
    decile_mse_fwht_u = np.zeros(10, dtype=np.float64)
    decile_mse_fwht_mc = np.zeros(10, dtype=np.float64)
    decile_counts = np.zeros(10, dtype=np.int64)
    nv_total_mse = {"naive": [], "fwht_uncentered": [], "fwht_meancentered": []}
    nv_deadzone = {"naive": [], "fwht_uncentered": [], "fwht_meancentered": []}

    # Also save H_ell & primary weight for A1 permutation null AFTER we know all 64 a_star_rel!
    a1_cached_cpu: dict[int, tuple[torch.Tensor, torch.Tensor, str]] = {}

    # For end-to-end A1 held-out NLL across fixed a vs a_star vs permuted null on the 16 audited layers,
    # we run a dedicated fast 64-layer pass in Stage 2!

    def _quantize_layer_nvfp4(orig_sd: dict[str, torch.Tensor], mode: str, record_stats: bool) -> dict[str, torch.Tensor]:
        out_sd: dict[str, torch.Tensor] = {}
        for k, t in orig_sd.items():
            # Keep 1D norms/biases/conv/A_log/dt_bias in BF16/FP32; quantize all 2D projection weights!
            if t.ndim == 2 and (t.shape[-1] % 16 == 0):
                q_t, st = nvfp4_block16_quant_dequant(
                    t, h16=h16, e4m3_lut=e4m3_lut, mode=mode, collect_stats=record_stats
                )
                out_sd[k] = q_t
                if record_stats and "total_mse" in st:
                    nv_total_mse[mode].append(st["total_mse"])
                    nv_deadzone[mode].append(st["deadzone_frac"])
                    if mode == "naive" and "phi16_raw_mean" in st:
                        phi_raw_list.append(st["phi16_raw_mean"])
                        phi_fwht_u_list.append(st["phi16_fwht_u_mean"])
                        phi_fwht_mc_list.append(st["phi16_fwht_mc_mean"])
                        dc_dom_list.append(st["dc_walsh_dominance_frac"])
                    if "abs_mu_vec" in st and "block_mse_vec" in st:
                        # Subsample up to 32768 blocks per matrix for fast decile binning
                        mu_v = st["abs_mu_vec"]
                        mse_v = st["block_mse_vec"]
                        if mu_v.numel() > 32768:
                            stride_s = max(1, mu_v.numel() // 32768)
                            mu_v = mu_v[::stride_s]
                            mse_v = mse_v[::stride_s]
                        edges = torch.quantile(mu_v, torch.linspace(0.0, 1.0, 11, device=dev))
                        for di in range(10):
                            m_d = (mu_v >= edges[di]) & (mu_v < edges[di + 1] if di < 9 else mu_v <= edges[di + 1])
                            cnt_d = int(m_d.sum().item())
                            if cnt_d > 0:
                                s_mse = float(mse_v[m_d].sum().item())
                                if mode == "naive":
                                    decile_mse_naive[di] += s_mse
                                    decile_counts[di] += cnt_d
                                elif mode == "fwht_uncentered":
                                    decile_mse_fwht_u[di] += s_mse
                                else:
                                    decile_mse_fwht_mc[di] += s_mse
            else:
                out_sd[k] = t
        return out_sd

    def _run_layer_batches(h_cpu: torch.Tensor, l_idx: int, l_sd: dict[str, torch.Tensor], bs: int = 4) -> None:
        helper.sd = l_sd
        with torch.no_grad():
            for b0 in range(0, h_cpu.shape[0], bs):
                b1 = min(h_cpu.shape[0], b0 + bs)
                hb = h_cpu[b0:b1].to(dev)
                hb = helper._layer_forward(l_idx, hb, cos_1, sin_1, caches=None)
                h_cpu[b0:b1] = hb.to("cpu", dtype=torch.bfloat16)
                nvml.add_tokens((b1 - b0) * seq_len)
        helper.sd = {}

    for l_idx in range(arch.num_layers):
        pfx = f"model.language_model.layers.{l_idx}"
        lt = arch.layer_types[l_idx]
        l_sd = _load_keys(layer_keys[l_idx])

        # Accumulate exact calibration Hessian H_attn_in (5120 x 5120 FP64)
        nw_in = l_sd[f"{pfx}.input_layernorm.weight"]
        d = arch.hidden_size
        h_acc = torch.zeros((d, d), dtype=torch.float64, device=dev)
        n_tok_cal = 0
        with torch.no_grad():
            for b0 in range(0, n_cal, 4):
                b1 = min(n_cal, b0 + 4)
                hb = h_cal_cpu[b0:b1].to(dev)
                hn = _rmsnorm_qwen35(hb, nw_in, arch.rms_norm_eps, add_one=True).reshape(-1, d).to(torch.float32)
                h_acc.add_((hn.t() @ hn).to(torch.float64))
                n_tok_cal += int(hn.shape[0])
        h_attn = h_acc / float(max(n_tok_cal, 1))
        h_attn = 0.5 * (h_attn + h_attn.t())

        # Exact FP64 eigenspectrum + direct Cholesky a=0 cliff test (both FP64 and FP32!)
        ev_np = torch.linalg.eigvalsh(h_attn).cpu().numpy()
        chol_fp64_a0_ok = True
        try:
            _ = torch.linalg.cholesky(h_attn)
        except RuntimeError:
            chol_fp64_a0_ok = False
        chol_fp32_a0_ok = True
        try:
            _ = torch.linalg.cholesky(h_attn.to(torch.float32))
        except RuntimeError:
            chol_fp32_a0_ok = False

        # Compute exact per-layer Wilkinson optimal a_ell* (eps_b=0.12 for 3-bit, eps_h=1e-4)
        spec_rec = compute_wilkinson_optimal_a(ev_np, eps_b=0.12, eps_h=1e-4)
        spec_rec["layer"] = l_idx
        spec_rec["layer_type"] = lt
        spec_rec["chol_fp64_a0_ok"] = chol_fp64_a0_ok
        spec_rec["chol_fp32_a0_ok"] = chol_fp32_a0_ok
        layer_hessian_spectra.append(spec_rec)

        if l_idx in a1_audit_layers:
            prim_k = f"{pfx}.linear_attn.in_proj_qkv.weight" if lt == "linear_attention" else f"{pfx}.self_attn.q_proj.weight"
            a1_cached_cpu[l_idx] = (
                l_sd[prim_k].detach().to("cpu").clone(),
                h_attn.detach().to("cpu", dtype=torch.float32).clone(),
                prim_k,
            )
        del h_acc, h_attn

        # Advance BF16 calibration + BF16 test stream
        _run_layer_batches(h_cal_cpu, l_idx, l_sd, bs=4)
        _run_layer_batches(h_test_bf16, l_idx, l_sd, bs=4)

        # Advance 3 NVFP4 arms on test stream (collect Phi_16 + decile stats on every 4th layer to stay fast!)
        rec_stats = (l_idx % 4 == 0)
        sd_nv_naive = _quantize_layer_nvfp4(l_sd, "naive", rec_stats)
        _run_layer_batches(h_test_nv_naive, l_idx, sd_nv_naive, bs=4)
        del sd_nv_naive

        sd_nv_fwht_u = _quantize_layer_nvfp4(l_sd, "fwht_uncentered", rec_stats)
        _run_layer_batches(h_test_nv_fwht_u, l_idx, sd_nv_fwht_u, bs=4)
        del sd_nv_fwht_u

        sd_nv_fwht_mc = _quantize_layer_nvfp4(l_sd, "fwht_meancentered", rec_stats)
        _run_layer_batches(h_test_nv_fwht_mc, l_idx, sd_nv_fwht_mc, bs=4)
        del sd_nv_fwht_mc, l_sd

        if (l_idx % 8 == 7) or (l_idx == arch.num_layers - 1):
            log(
                f"  [Stage 1] layer {l_idx+1}/{arch.num_layers} ({time.monotonic()-t_s1:.1f}s) | "
                f"kappa={spec_rec['kappa_raw']:.2e} a*={spec_rec['a_star_rel']:.4f} "
                f"chol64_a0={chol_fp64_a0_ok} chol32_a0={chol_fp32_a0_ok}"
            )

    del h_cal_cpu
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---- STAGE 1B: Final lm_head evaluation for BF16 Ref + 3 NVFP4 Arms (BOTH Quantized Head & Tier-1 FP16 Head!)
    log("=== STAGE 1B: lm_head Logits (BF16 Ref + 3 NVFP4 Arms + Tier-1 FP16 Head) ===")
    head_sd = _load_keys(["model.language_model.norm.weight", "lm_head.weight"])
    nw_final = head_sd["model.language_model.norm.weight"]
    lm_w_fp16 = head_sd["lm_head.weight"]

    def _eval_head(h_cpu: torch.Tensor, lm_w: torch.Tensor) -> dict[str, np.ndarray]:
        top1_all, margin_all, ent_all, nll_all, hnorm_all = [], [], [], [], []
        with torch.no_grad():
            for i in range(n_test):
                hb = h_cpu[i : i + 1].to(dev)
                hn = _rmsnorm_qwen35(hb, nw_final, arch.rms_norm_eps, add_one=True)  # (1, T, d)
                hnorm = torch.linalg.vector_norm(hn[0].float(), dim=-1)
                logits = F.linear(hn.to(lm_w.dtype), lm_w)[0].float()  # (T, V)
                top2_v, top2_i = torch.topk(logits, k=2, dim=-1)
                margin = top2_v[:, 0] - top2_v[:, 1]
                log_p = F.log_softmax(logits, dim=-1)
                probs = log_p.exp()
                ent = -(probs * log_p).sum(dim=-1)
                tgt = torch.tensor(test_chunks[i][1:], dtype=torch.int64, device=dev)
                nll_t = F.nll_loss(log_p, tgt, reduction="none")
                top1_all.append(top2_i[:, 0].cpu().numpy())
                margin_all.append(margin.cpu().numpy())
                ent_all.append(ent.cpu().numpy())
                nll_all.append(nll_t.cpu().numpy())
                hnorm_all.append(hnorm.cpu().numpy())
        return {
            "top1": np.concatenate(top1_all),
            "margin": np.concatenate(margin_all),
            "entropy": np.concatenate(ent_all),
            "nll_tok": np.concatenate(nll_all),
            "hnorm": np.concatenate(hnorm_all),
        }

    ref_out = _eval_head(h_test_bf16, lm_w_fp16)
    del h_test_bf16

    nv_arms_eval: dict[str, Any] = {}
    for arm_lbl, h_arm, nv_mode in (
        ("nvfp4_naive", h_test_nv_naive, "naive"),
        ("nvfp4_fwht_uncentered", h_test_nv_fwht_u, "fwht_uncentered"),
        ("nvfp4_fwht_meancentered", h_test_nv_fwht_mc, "fwht_meancentered"),
    ):
        # Quantized lm_head for fast path AND FP16 lm_head for Tier-1 escalation test!
        lm_w_q, _ = nvfp4_block16_quant_dequant(lm_w_fp16, h16=h16, e4m3_lut=e4m3_lut, mode=nv_mode)
        q_out = _eval_head(h_arm, lm_w_q)
        del lm_w_q
        t1_out = _eval_head(h_arm, lm_w_fp16)
        nv_arms_eval[arm_lbl] = evaluate_tubeguard_arm(
            arm_lbl,
            ref_top1=ref_out["top1"],
            ref_nll_tok=ref_out["nll_tok"],
            ref_margin_posthoc=ref_out["margin"],
            q_top1=q_out["top1"],
            q_nll_tok=q_out["nll_tok"],
            q_margin=q_out["margin"],
            q_entropy=q_out["entropy"],
            q_hnorm=q_out["hnorm"],
            tier1_top1=t1_out["top1"],
            tier1_nll_tok=t1_out["nll_tok"],
        )
        log(
            f"  [{arm_lbl}] PPL={nv_arms_eval[arm_lbl]['quant_ppl']} (ref={nv_arms_eval[arm_lbl]['ref_ppl']}) | "
            f"flip={nv_arms_eval[arm_lbl]['flip_rate']*100:.2f}% | "
            f"AUROC(margin)={nv_arms_eval[arm_lbl]['auroc_inference_observable_margin']['auroc']} | "
            f"TG10%-Rand10%={nv_arms_eval[arm_lbl]['budgets']['10pct']['delta_tg_minus_random_pp']:+.2f}pp | "
            f"H5_false_safe={nv_arms_eval[arm_lbl]['h5_false_safe_blindspot']['false_safe_frac_of_flips']*100:.2f}%"
        )
    del h_test_nv_naive, h_test_nv_fwht_u, h_test_nv_fwht_mc

    # Flush Stage 1 / Test A3 summary immediately
    decile_summary = []
    for di in range(10):
        c_d = int(decile_counts[di])
        mn = decile_mse_naive[di] / float(max(c_d, 1))
        mu = decile_mse_fwht_u[di] / float(max(c_d, 1))
        mm = decile_mse_fwht_mc[di] / float(max(c_d, 1))
        decile_summary.append({
            "abs_mu_decile": di,
            "n_blocks": c_d,
            "mse_naive": round(mn, 9),
            "mse_fwht_uncentered": round(mu, 9),
            "mse_fwht_meancentered": round(mm, 9),
            "mc_vs_uncentered_ratio": round(mm / max(mu, 1e-18), 6),
        })

    test_a3_summary = {
        "phi16_raw_mean": round(float(np.mean(phi_raw_list)), 6),
        "phi16_fwht_uncentered_mean": round(float(np.mean(phi_fwht_u_list)), 6),
        "phi16_fwht_meancentered_mean": round(float(np.mean(phi_fwht_mc_list)), 6),
        "dc_walsh_dominance_frac_mean": round(float(np.mean(dc_dom_list)), 6),
        "weight_mse_mean": {k: round(float(np.mean(v)), 9) for k, v in nv_total_mse.items()},
        "deadzone_flush_frac_mean": {k: round(float(np.mean(v)), 6) for k, v in nv_deadzone.items()},
        "bitwidth_accounting": {
            "naive_bpw": 4.50,
            "fwht_uncentered_bpw": 4.50,
            "fwht_meancentered_option_a_static_dc_bpw": 5.50,
            "fwht_meancentered_option_b_dynamic_act_bpw": 4.50,
        },
        "abs_mu_decile_stratification": decile_summary,
        "end_to_end_arms": {
            k: {
                "quant_nll": v["quant_nll"],
                "quant_ppl": v["quant_ppl"],
                "flip_rate": v["flip_rate"],
                "flip_rate_ci95": v["flip_rate_ci95"],
            }
            for k, v in nv_arms_eval.items()
        },
    }
    _flush("exp1a_stage1_a3_nvfp4.json", {"test_a3_nvfp4": test_a3_summary, "nv_arms_tubeguard": nv_arms_eval})

    # ---- STAGE 2: Test A1 — Exact 3-bit PC-WSC Damping Comparison (Fixed a vs a_ell* vs 5-Seed Layer-Permuted a_ell* Null)
    log("=== STAGE 2: Test A1 — 3-bit PC-WSC Damping Audit (a=0, 0.01, 0.15, a_ell*, 5-seed permuted null) ===")
    t_s2 = time.monotonic()
    a_stars_16 = [layer_hessian_spectra[li]["a_star_rel"] for li in a1_audit_layers]
    perm_schedules: list[list[float]] = []
    for sd in (201, 202, 203, 204, 205):
        rng_p = random.Random(sd)
        p_vals = list(a_stars_16)
        rng_p.shuffle(p_vals)
        perm_schedules.append(p_vals)

    a1_hmse_by_arm: dict[str, list[float]] = {
        "a_0.00": [],
        "a_0.01": [],
        "a_0.15": [],
        "a_star_exact": [],
        "a_star_perm_mean": [],
    }
    for idx_i, li in enumerate(a1_audit_layers):
        w_cpu, h_cpu, prim_k = a1_cached_cpu[li]
        w_g = w_cpu.to(dev)
        h_g = h_cpu.to(device=dev, dtype=torch.float64)
        a_star_l = a_stars_16[idx_i]

        rec_l: dict[str, Any] = {
            "layer": li,
            "tensor": prim_k,
            "kappa_raw": layer_hessian_spectra[li]["kappa_raw"],
            "a_star_rel": a_star_l,
        }
        for arm_name, a_val in (
            ("a_0.00", 0.0),
            ("a_0.01", 0.01),
            ("a_0.15", 0.15),
            ("a_star_exact", a_star_l),
        ):
            _, st_q = pcwsc_int3_quant_dequant(w_g, h_g, a_rel=a_val, bits=3, group_size=128, block_size=128)
            rec_l[arm_name] = st_q
            a1_hmse_by_arm[arm_name].append(float(st_q["hessian_weighted_mse"]))

        perm_hmses = []
        for p_idx in range(5):
            _, st_p = pcwsc_int3_quant_dequant(w_g, h_g, a_rel=perm_schedules[p_idx][idx_i], bits=3, group_size=128, block_size=128)
            perm_hmses.append(float(st_p["hessian_weighted_mse"]))
        rec_l["a_star_perm_5seed_hmse_mean"] = float(np.mean(perm_hmses))
        rec_l["a_star_perm_5seed_hmse_std"] = float(np.std(perm_hmses))
        a1_hmse_by_arm["a_star_perm_mean"].append(float(np.mean(perm_hmses)))
        a1_per_layer_results.append(rec_l)
        del w_g, h_g

    a1_cached_cpu.clear()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Compute exact paired statistics on A1 Hessian-weighted MSE across the 16 audited layers
    arr_015 = np.array(a1_hmse_by_arm["a_0.15"], dtype=np.float64)
    arr_001 = np.array(a1_hmse_by_arm["a_0.01"], dtype=np.float64)
    arr_000 = np.array(a1_hmse_by_arm["a_0.00"], dtype=np.float64)
    arr_star = np.array(a1_hmse_by_arm["a_star_exact"], dtype=np.float64)
    arr_perm = np.array(a1_hmse_by_arm["a_star_perm_mean"], dtype=np.float64)

    # Exact paired sign-flip permutation p-value (exact over 2^16 = 65536 or 10000 random flips)
    def _paired_perm_p(x_a: np.ndarray, x_b: np.ndarray, n_perm: int = 10000) -> float:
        diff = x_a - x_b
        obs = float(np.mean(diff))
        rng_s = np.random.default_rng(77)
        signs = rng_s.choice([-1.0, 1.0], size=(n_perm, len(diff)))
        null_means = np.mean(signs * diff[None, :], axis=1)
        return float((1 + np.sum(np.abs(null_means) >= abs(obs))) / float(n_perm + 1))

    n_chol64_fail_a0 = sum(1 for r in layer_hessian_spectra if not r["chol_fp64_a0_ok"])
    n_chol32_fail_a0 = sum(1 for r in layer_hessian_spectra if not r["chol_fp32_a0_ok"])
    test_a1_summary = {
        "n_layers_spectral_audited": len(layer_hessian_spectra),
        "n_layers_chol_fp64_failed_at_a0": n_chol64_fail_a0,
        "n_layers_chol_fp32_failed_at_a0": n_chol32_fail_a0,
        "kappa_raw_median": float(np.median([r["kappa_raw"] for r in layer_hessian_spectra])),
        "kappa_raw_max": float(np.max([r["kappa_raw"] for r in layer_hessian_spectra])),
        "a_star_rel_min": round(float(np.min([r["a_star_rel"] for r in layer_hessian_spectra])), 6),
        "a_star_rel_median": round(float(np.median([r["a_star_rel"] for r in layer_hessian_spectra])), 6),
        "a_star_rel_max": round(float(np.max([r["a_star_rel"] for r in layer_hessian_spectra])), 6),
        "n_layers_pcwsc_int3_audited": len(a1_audit_layers),
        "mean_hmse": {
            "a_0.00": float(np.mean(arr_000)),
            "a_0.01": float(np.mean(arr_001)),
            "a_0.15": float(np.mean(arr_015)),
            "a_star_exact": float(np.mean(arr_star)),
            "a_star_perm_5seed": float(np.mean(arr_perm)),
        },
        "median_hmse": {
            "a_0.00": float(np.median(arr_000)),
            "a_0.01": float(np.median(arr_001)),
            "a_0.15": float(np.median(arr_015)),
            "a_star_exact": float(np.median(arr_star)),
            "a_star_perm_5seed": float(np.median(arr_perm)),
        },
        "a_star_wins_vs_015_layers": int(np.sum(arr_star < arr_015)),
        "a_star_wins_vs_001_layers": int(np.sum(arr_star < arr_001)),
        "a_star_wins_vs_perm_layers": int(np.sum(arr_star < arr_perm)),
        "rel_improvement_star_vs_015_pct": round((1.0 - float(np.mean(arr_star)) / max(float(np.mean(arr_015)), 1e-18)) * 100.0, 3),
        "rel_improvement_star_vs_perm_pct": round((1.0 - float(np.mean(arr_star)) / max(float(np.mean(arr_perm)), 1e-18)) * 100.0, 3),
        "paired_perm_p_star_vs_015": _paired_perm_p(arr_star, arr_015),
        "paired_perm_p_star_vs_perm": _paired_perm_p(arr_star, arr_perm),
        "wall_seconds": round(time.monotonic() - t_s2, 2),
        "layer_hessian_spectra": layer_hessian_spectra,
        "per_layer_pcwsc_int3": a1_per_layer_results,
    }
    log(
        f"  [Test A1 done in {test_a1_summary['wall_seconds']}s] chol32_fail@a=0={n_chol32_fail_a0}/64 | "
        f"mean_hMSE: a=0:{test_a1_summary['mean_hmse']['a_0.00']:.4e}, "
        f"a=0.01:{test_a1_summary['mean_hmse']['a_0.01']:.4e}, "
        f"a=0.15:{test_a1_summary['mean_hmse']['a_0.15']:.4e}, "
        f"a*:{test_a1_summary['mean_hmse']['a_star_exact']:.4e}, "
        f"perm:{test_a1_summary['mean_hmse']['a_star_perm_5seed']:.4e}"
    )
    _flush("exp1a_stage2_a1_pcwsc.json", {"test_a1_pcwsc": test_a1_summary})

    # ---- STAGE 3: Test A2 — LIVE ahrazzle/SiliGoedel-V3.2 (2.125 bpw .slqw + K=1 LoRA) TubeGuard & H5 Audit
    log("=== STAGE 3: Live ahrazzle/SiliGoedel-V3.2 (2.125 bpw) TubeGuard + Tier-1 vs Tier-2 Audit ===")
    t_s3 = time.monotonic()
    sg_sd, sg_ver = unpack_slqw4_to_sd(
        slqw_path,
        device=str(dev),
        keep_embed_on_cpu=True,
        keep_d4_packed=True,
        verify_first=True,
    )
    sg_model = Qwen35TextModel(arch, sg_sd, device=str(dev))
    sg_model.lora_modules = load_lora_safetensors(lora_path, device=str(dev))
    log(f"  Loaded LIVE SiliGoedel-V3.2 in {time.monotonic()-t_s3:.1f}s (LoRA modules={len(sg_model.lora_modules)})")

    # Run forward pass on the EXACT same 16 held-out Lean chunks (8,192 tokens)
    # Capture BOTH quantized lm_head logits AND Tier-1 exact FP16 lm_head logits!
    sg_q_top1, sg_q_margin, sg_q_ent, sg_q_nll, sg_q_hnorm = [], [], [], [], []
    sg_t1_top1, sg_t1_nll = [], []
    sg_lm_w = sg_sd["lm_head.weight"]
    sg_nw = sg_sd["model.language_model.norm.weight"]
    sg_emb = sg_sd["model.language_model.embed_tokens.weight"]

    with torch.no_grad():
        for i in range(n_test):
            ids_t = torch.tensor(test_chunks[i][:-1], dtype=torch.int64, device=sg_emb.device)
            h_cur = F.embedding(ids_t, sg_emb).unsqueeze(0).to(device=dev, dtype=torch.bfloat16)
            for l_idx in range(arch.num_layers):
                h_cur = sg_model._layer_forward(l_idx, h_cur, cos_1, sin_1, caches=None)
            nvml.add_tokens(seq_len)
            hn = _rmsnorm_qwen35(h_cur, sg_nw, arch.rms_norm_eps, add_one=True)
            hnorm = torch.linalg.vector_norm(hn[0].float(), dim=-1)
            tgt = torch.tensor(test_chunks[i][1:], dtype=torch.int64, device=dev)

            # Quantized fast-path logits (uses sg_model._lin to include any LoRA on lm_head)
            logits_q = sg_model._lin(hn, "lm_head.weight")[0].float()
            t2v, t2i = torch.topk(logits_q, k=2, dim=-1)
            lp_q = F.log_softmax(logits_q, dim=-1)
            ent_q = -(lp_q.exp() * lp_q).sum(dim=-1)
            nll_q = F.nll_loss(lp_q, tgt, reduction="none")

            # Tier-1 FP16 lm_head re-eval on SAME quantized hidden state hn!
            logits_t1 = F.linear(hn.to(lm_w_fp16.dtype), lm_w_fp16)[0].float()
            lp_t1 = F.log_softmax(logits_t1, dim=-1)
            t1_top = torch.argmax(logits_t1, dim=-1)
            nll_t1 = F.nll_loss(lp_t1, tgt, reduction="none")

            sg_q_top1.append(t2i[:, 0].cpu().numpy())
            sg_q_margin.append((t2v[:, 0] - t2v[:, 1]).cpu().numpy())
            sg_q_ent.append(ent_q.cpu().numpy())
            sg_q_nll.append(nll_q.cpu().numpy())
            sg_q_hnorm.append(hnorm.cpu().numpy())
            sg_t1_top1.append(t1_top.cpu().numpy())
            sg_t1_nll.append(nll_t1.cpu().numpy())

    siligoedel_v32_eval = evaluate_tubeguard_arm(
        "ahrazzle/SiliGoedel-V3.2_live_2.125bpw",
        ref_top1=ref_out["top1"],
        ref_nll_tok=ref_out["nll_tok"],
        ref_margin_posthoc=ref_out["margin"],
        q_top1=np.concatenate(sg_q_top1),
        q_nll_tok=np.concatenate(sg_q_nll),
        q_margin=np.concatenate(sg_q_margin),
        q_entropy=np.concatenate(sg_q_ent),
        q_hnorm=np.concatenate(sg_q_hnorm),
        tier1_top1=np.concatenate(sg_t1_top1),
        tier1_nll_tok=np.concatenate(sg_t1_nll),
    )
    log(
        f"  [LIVE SiliGoedel-V3.2] PPL={siligoedel_v32_eval['quant_ppl']} (ref={siligoedel_v32_eval['ref_ppl']}) | "
        f"flip={siligoedel_v32_eval['flip_rate']*100:.2f}% | "
        f"AUROC(margin)={siligoedel_v32_eval['auroc_inference_observable_margin']['auroc']} | "
        f"TG10%-Rand10%={siligoedel_v32_eval['budgets']['10pct']['delta_tg_minus_random_pp']:+.2f}pp | "
        f"Tier1_fix_of_caught={siligoedel_v32_eval['budgets']['10pct']['tubeguard_margin']['tier1_headonly_fix_rate_of_caught']*100:.2f}% | "
        f"H5_false_safe={siligoedel_v32_eval['h5_false_safe_blindspot']['false_safe_frac_of_flips']*100:.2f}%"
    )

    # Holm-Bonferroni multiple-testing correction across primary p-values
    primary_pvals = {
        "a1_star_vs_015": float(test_a1_summary["paired_perm_p_star_vs_015"]),
        "a1_star_vs_perm": float(test_a1_summary["paired_perm_p_star_vs_perm"]),
        "a2_siligoedel_tg10_vs_rand10": float(siligoedel_v32_eval["budgets"]["10pct"]["mcnemar_tg_vs_random_p"]),
        "a2_siligoedel_tg10_vs_ent10": float(siligoedel_v32_eval["budgets"]["10pct"]["mcnemar_tg_vs_entropy_p"]),
        "a2_nvfp4_naive_tg10_vs_rand10": float(nv_arms_eval["nvfp4_naive"]["budgets"]["10pct"]["mcnemar_tg_vs_random_p"]),
        "a2_nvfp4_mc_tg10_vs_rand10": float(nv_arms_eval["nvfp4_fwht_meancentered"]["budgets"]["10pct"]["mcnemar_tg_vs_random_p"]),
    }
    holm_adj = holm_bonferroni(primary_pvals)

    nvml_final = nvml.stop()
    master_receipt = {
        "schema": "wilkinson_tubeguard_1a_siligoedel.v1",
        "timestamp_utc": utc_now_iso(),
        "total_wall_seconds": elapsed_s(),
        "upstream_model": f"{UPSTREAM_REPO}@{UPSTREAM_REV}",
        "quantized_flagship": SILIGOEDEL_REPO,
        "data_hashes": data_hashes,
        "nvml_telemetry": nvml_final,
        "test_a1_pcwsc": test_a1_summary,
        "test_a3_nvfp4": test_a3_summary,
        "test_a2_siligoedel_v32_live": siligoedel_v32_eval,
        "test_a2_nvfp4_arms": nv_arms_eval,
        "holm_bonferroni_adjusted_pvalues": holm_adj,
    }
    _flush("exp1a_master_receipt.json", master_receipt)
    log(f"TubeGuard-1A COMPLETE in {elapsed_s()}s | NVML avg={nvml_final.get('nvml_avg_power_w')} W, Wh={nvml_final.get('energy_wh_run')}")


def main() -> None:
    p = argparse.ArgumentParser(description="TubeGuard-1A on SiliGoedel-V3.2 & Goedel-Prover-V3")
    p.add_argument("--cpu-selftest", action="store_true")
    p.add_argument("--core-dir", type=str, default="/tmp/exp1a_src")
    p.add_argument("--cal-train-file", type=str, default="data/cal_train_128.jsonl")
    p.add_argument("--test-ppl-file", type=str, default="data/test_ppl_96.jsonl")
    p.add_argument("--test-eval-file", type=str, default="data/test_eval_80.jsonl")
    p.add_argument("--out-dir", type=str, default="/tmp/exp1a_out")
    p.add_argument("--bucket-dir", type=str, default="")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--n-cal-chunks", type=int, default=32)
    p.add_argument("--n-test-chunks", type=int, default=16)
    args = p.parse_args()
    if args.cpu_selftest:
        run_cpu_selftest()
        return
    run_gpu_experiment(args)


if __name__ == "__main__":
    main()
