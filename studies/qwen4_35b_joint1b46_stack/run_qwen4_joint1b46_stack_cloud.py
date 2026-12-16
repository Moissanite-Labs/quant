#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Six-arm full-stack quantization, MoE routing stability, USWS-MLP consolidation,
and TubeGuard 64-token greedy survival benchmark on Qwen/Qwen4-35B-A3B.

Arms evaluated on the identical held-out corpus (WikiText-2 test >= 32,768 tokens
+ N >= 64 held-out math/reasoning/code prompts, 64-token greedy trajectories):
  - Arm 0: BF16 Reference
  - Arm 1: Plain NVFP4 (E2M1 + UE4M3, b=16, 4.5000 bpw, BF16 MoE routers)
  - Arm 2: Adaptive 4/6 NVFP4 (b=16, 4.5000 bpw, BF16 MoE routers)
  - Arm 3: MC-FWHT-16 NVFP4 (b=16, fp16-mu, 5.5000 bpw, BF16 MoE routers)
  - Arm 4: Joint1b x 4/6 (MC-FWHT-16 + Adaptive 4/6 + exact sign(L1 - L0) 1-bit
           gate, domain-matched global scales, 5.5625 bpw, BF16 MoE routers)
  - Arm 5: Full-stack braid on Joint1b x 4/6:
      * Arm 4 + TubeGuard alone (isolated top-2 margin escalation vs 5-seed Random
        matched null & Entropy baseline at p_esc in {5%, 10%})
      * Arm 5a: Joint1b x 4/6 + direct full-MoE USWS-MLP (shared + routed down_proj)
        + TubeGuard
      * Arm 5b: Joint1b x 4/6 + steelmanned shared-expert-only validation-tuned
        USWS-MLP + TubeGuard
      * Arm 5_null: Frobenius-norm-matched Haar RandSpecNull control

Zero bare assert statements; real 10 Hz NVML power/energy telemetry; atomic
checkpoint flushes to local directory and mounted cloud artifact bucket.
"""
from __future__ import annotations

import os

# Disable Transformers Hub kernel auto-download BEFORE importing transformers.
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
os.environ["HF_HUB_DISABLE_KERNEL_DOWNLOAD"] = "1"

import argparse
import gc
import hashlib
import inspect
import json
import math
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from quant_joint1b46_core import (
    E2M1_LUT,
    _build_ue4m3_decode_lut_torch,
    bpw_for_scheme,
    quant_dequant_tensor_torch,
    require,
    verify_torch_vs_stdlib_parity,
)
from usws_mlp_core import (
    apply_wt_nrem_to_weight_torch,
    verify_usws_selftest,
)

NVML_DISCLAIMER = (
    "Board-level GPU power sampled via NVML nvmlDeviceGetPowerUsage at 10 Hz "
    "(trapezoidal integration over wall time); excludes host CPU, DRAM, NIC, "
    "storage, and datacenter PUE overhead. Board-rail GPU energy per token sits "
    "orders of magnitude above the Landauer physical erasure floor "
    "(k_B T ln 2 ~= 2.87e-21 J/bit at 300 K) because CMOS capacitance switching, "
    "HBM/SRAM data movement, and static leakage dominate real silicon dissipation. "
    "Uncontrolled thermal/power state on shared cloud hardware introduces minor "
    "run-to-run power variance and should not be read as an isolated hardware microbenchmark."
)

START_MONO = time.monotonic()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def elapsed_s() -> float:
    return round(time.monotonic() - START_MONO, 2)


def log(msg: str) -> None:
    print(f"[{utc_now_iso()} | +{elapsed_s():7.1f}s] {msg}", flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
# 1. Real 10 Hz NVML GPU Power, Energy, Thermal & Throttle Monitor
# ---------------------------------------------------------------------------


class NVMLPowerMonitor:
    def __init__(self, device_index: int = 0, sample_hz: float = 10.0) -> None:
        self.device_index = int(device_index)
        self.sample_hz = float(sample_hz)
        self.interval = 1.0 / self.sample_hz
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._samples: List[Tuple[float, float, float, float, int]] = []
        self._thread: Optional[threading.Thread] = None
        self.available = False
        self.error: Optional[str] = None
        self.gpu_name = "unknown"
        self.driver_version = "unknown"
        self.vram_total_gib = 0.0
        self.total_tokens_processed = 0
        self._nvml = None
        self._handle = None
        self._known_throttle_mask = 0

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

            known = 0
            for attr in dir(pynvml):
                if attr.startswith("nvmlClocksThrottleReason") or attr.startswith("nvmlClocksEventReason"):
                    val = getattr(pynvml, attr, 0)
                    if isinstance(val, int) and attr != "nvmlClocksThrottleReasonAll":
                        known |= val
            self._known_throttle_mask = known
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
                try:
                    temp_c = float(
                        self._nvml.nvmlDeviceGetTemperature(
                            self._handle, self._nvml.NVML_TEMPERATURE_GPU
                        )
                    )
                except Exception:
                    temp_c = float("nan")
                try:
                    thr = int(self._nvml.nvmlDeviceGetCurrentClocksThrottleReasons(self._handle))
                except Exception:
                    try:
                        thr = int(self._nvml.nvmlDeviceGetCurrentClocksEventReasons(self._handle))
                    except Exception:
                        thr = 0
                with self._lock:
                    self._samples.append((t, p_w, used_gib, temp_c, thr))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def add_tokens(self, n_tokens: int) -> None:
        with self._lock:
            self.total_tokens_processed += int(n_tokens)

    def snapshot(self) -> Dict[str, Any]:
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
                "nvml_sample_hz": self.sample_hz,
                "total_tokens_processed": toks,
                "nvml_avg_power_w": None,
                "nvml_peak_power_w": None,
                "energy_j_total": None,
                "energy_j_per_tok": None,
                "energy_tok_per_j": None,
                "energy_wh_run": None,
                "gpu_temp_c_mean": None,
                "gpu_temp_c_peak": None,
                "throttle_mask_or_hex": "0x0",
                "unknown_throttle_bits_hex": "0x0",
                "nvml_methodology_disclaimer": NVML_DISCLAIMER,
            }
        ts = np.array([s[0] for s in samples], dtype=np.float64)
        pw = np.array([s[1] for s in samples], dtype=np.float64)
        mem = np.array([s[2] for s in samples], dtype=np.float64)
        temps = np.array([s[3] for s in samples if math.isfinite(s[3])], dtype=np.float64)
        thr_or = 0
        for s in samples:
            thr_or |= int(s[4])
        unknown_bits = thr_or & (~self._known_throttle_mask) if self._known_throttle_mask else 0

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
            "nvml_sample_hz": self.sample_hz,
            "nvml_wall_seconds": round(wall_s, 2),
            "nvml_avg_power_w": round(avg_w, 3),
            "nvml_peak_power_w": round(float(np.max(pw)), 3),
            "energy_j_total": round(energy_j, 3),
            "energy_wh_run": round(wh, 5),
            "total_tokens_processed": toks,
            "energy_j_per_tok": round(j_per_tok, 6) if j_per_tok is not None else None,
            "energy_tok_per_j": round(tok_per_j, 4) if tok_per_j is not None else None,
            "gpu_temp_c_mean": round(float(np.mean(temps)), 2) if len(temps) > 0 else None,
            "gpu_temp_c_peak": round(float(np.max(temps)), 2) if len(temps) > 0 else None,
            "throttle_mask_or_hex": hex(thr_or),
            "unknown_throttle_bits_hex": hex(unknown_bits),
            "nvml_methodology_disclaimer": NVML_DISCLAIMER,
        }

    def stop(self) -> Dict[str, Any]:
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
# 2. Exact Statistical Primitives (Wilson, Exact McNemar, DeLong, Holm)
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = k / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / float(n))) / denom
    return round(p, 6), round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pair counts (b, c)."""
    require(b >= 0 and c >= 0, f"Negative discordant counts: b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    if n <= 1000:
        tail_num = sum(math.comb(n, i) for i in range(m + 1))
        val = (2.0 * float(tail_num)) / float(1 << n)
        return float(min(1.0, val))
    log_half_n = -n * math.log(2.0)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(m + 1)
    ]
    mx = max(log_terms)
    tail = math.exp(mx) * sum(math.exp(lt - mx) for lt in log_terms)
    return float(min(1.0, 2.0 * tail))


def delong_auroc_ci(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    """Exact Sun-Xu / DeLong AUROC, standard error, 95% CI, and tie-safe AUPRC."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    pos_mask = y == 1
    neg_mask = y == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m == 0 or n == 0:
        return {
            "auroc": None,
            "se_delong": None,
            "ci95_low": None,
            "ci95_high": None,
            "auprc": None,
            "n_pos": m,
            "n_neg": n,
        }

    def _midranks(arr: np.ndarray) -> np.ndarray:
        idx = np.argsort(arr, kind="mergesort")
        a_s = arr[idx]
        out = np.empty(len(arr), dtype=np.float64)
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

    # Tie-safe step-function average precision over descending unique score groups
    desc = np.argsort(-s, kind="mergesort")
    s_desc = s[desc]
    y_desc = y[desc]
    grp_diff = np.empty(len(s_desc) + 1, dtype=bool)
    grp_diff[0] = True
    grp_diff[-1] = True
    grp_diff[1:-1] = s_desc[1:] != s_desc[:-1]
    g_edges = np.nonzero(grp_diff)[0]
    tp_cum = 0
    ap_sum = 0.0
    for g0, g1 in zip(g_edges[:-1], g_edges[1:]):
        g_pos = int(np.sum(y_desc[g0:g1]))
        tp_cum += g_pos
        if g_pos > 0:
            ap_sum += (float(g_pos) / float(m)) * (float(tp_cum) / float(g1))

    return {
        "auroc": round(auc, 6),
        "se_delong": round(se, 6),
        "ci95_low": round(max(0.0, auc - z * se), 6),
        "ci95_high": round(min(1.0, auc + z * se), 6),
        "auprc": round(ap_sum, 6),
        "n_pos": m,
        "n_neg": n,
    }


def holm_bonferroni(pvals: Mapping[str, float]) -> Dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - idx))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


# ---------------------------------------------------------------------------
# 3. TubeGuard 64-Token Exact Greedy Survival Evaluation
# ---------------------------------------------------------------------------


def evaluate_tubeguard_trajectories(
    *,
    ref_top1: np.ndarray,
    cand_top1: np.ndarray,
    cand_margin: np.ndarray,
    cand_entropy: np.ndarray,
    cal_margin: np.ndarray,
    cal_entropy: np.ndarray,
    domains: Sequence[str],
    budgets: Sequence[float] = (0.05, 0.10),
    random_seeds: Sequence[int] = (101, 102, 103, 104, 105),
) -> Dict[str, Any]:
    """Evaluate 64-token exact greedy survival under Prefix-Coupled Exact Survival.

    Computes:
      - Step-level flip rate, DeLong AUROC (95% CI) for -margin vs entropy,
        false-safe blindspot fraction, and unguarded 64-token survival.
      - Exact matched-budget escalation (p_esc in {5%, 10%}) comparing TubeGuard,
        Entropy baseline, and 5-seed Random-p_esc matched null with exact paired
        McNemar p-values on discordant counts (b, c) per seed.
      - Out-of-sample zero-lookahead threshold tau_cal calibrated strictly on
        disjoint calibration prompts, plus its matched-count 5-seed Random null.
    """
    n_prompts, horizon = ref_top1.shape
    require(cand_top1.shape == (n_prompts, horizon), "cand_top1 shape mismatch")
    require(cand_margin.shape == (n_prompts, horizon), "cand_margin shape mismatch")
    require(cand_entropy.shape == (n_prompts, horizon), "cand_entropy shape mismatch")
    require(len(domains) == n_prompts, "domains length mismatch")

    flips = (cand_top1 != ref_top1)  # bool [N, H]
    n_steps = n_prompts * horizon
    n_flips = int(np.sum(flips))
    step_fr, step_lo, step_hi = wilson_ci(n_flips, n_steps)

    # Step-level AUROC (strictly inference-observable quantized margin & entropy)
    flat_flip = flips.reshape(-1).astype(np.int8)
    flat_margin = cand_margin.reshape(-1).astype(np.float64)
    flat_ent = cand_entropy.reshape(-1).astype(np.float64)
    auroc_margin = delong_auroc_ci(flat_flip, -flat_margin)
    auroc_entropy = delong_auroc_ci(flat_flip, flat_ent)

    # False-safe blindspot: flips occurring above median quantized margin
    med_m = float(np.median(flat_margin))
    fs_cnt = int(np.sum((flat_flip == 1) & (flat_margin >= med_m)))
    fs_rate, fs_lo, fs_hi = wilson_ci(fs_cnt, max(n_flips, 1)) if n_flips > 0 else (0.0, 0.0, 0.0)

    # Unguarded 64-token survival and mean first-flip step
    unguarded_surv = ~np.any(flips, axis=1)  # [N]
    n_ung = int(np.sum(unguarded_surv))
    ung_rate, ung_lo, ung_hi = wilson_ci(n_ung, n_prompts)
    first_flip_steps = []
    for i in range(n_prompts):
        bad = np.nonzero(flips[i])[0]
        first_flip_steps.append(int(bad[0]) if len(bad) > 0 else horizon)
    mean_first_flip = round(float(np.mean(first_flip_steps)), 3)

    def _surv_from_mask(esc_mask_flat: np.ndarray) -> np.ndarray:
        esc = esc_mask_flat.reshape(n_prompts, horizon)
        return ~np.any(flips & (~esc), axis=1)

    def _compare_policy_vs_random(
        policy_surv: np.ndarray,
        ent_surv: np.ndarray,
        k_esc: int,
    ) -> Dict[str, Any]:
        k_tg = int(np.sum(policy_surv))
        tg_r, tg_lo, tg_hi = wilson_ci(k_tg, n_prompts)
        k_en = int(np.sum(ent_surv))
        en_r, en_lo, en_hi = wilson_ci(k_en, n_prompts)

        rand_rates: List[float] = []
        rand_counts: List[int] = []
        mc_pvals: List[float] = []
        mc_pairs: List[List[int]] = []
        for sd in random_seeds:
            rng_r = np.random.default_rng(int(sd))
            r_idx = rng_r.choice(n_steps, size=k_esc, replace=False) if k_esc > 0 else np.empty(0, dtype=np.int64)
            r_mask = np.zeros(n_steps, dtype=bool)
            r_mask[r_idx] = True
            r_surv = _surv_from_mask(r_mask)
            k_r = int(np.sum(r_surv))
            rand_counts.append(k_r)
            rand_rates.append(k_r / float(n_prompts))
            b_cnt = int(np.sum(policy_surv & (~r_surv)))
            c_cnt = int(np.sum((~policy_surv) & r_surv))
            mc_pairs.append([b_cnt, c_cnt])
            mc_pvals.append(exact_mcnemar_pvalue(b_cnt, c_cnt))

        b_ent = int(np.sum(policy_surv & (~ent_surv)))
        c_ent = int(np.sum((~policy_surv) & ent_surv))
        p_ent = exact_mcnemar_pvalue(b_ent, c_ent)

        r_mean = float(np.mean(rand_rates))
        r_std = float(np.std(rand_rates))
        # Per-domain breakdown
        dom_rows: Dict[str, Any] = {}
        for dom in sorted(set(domains)):
            d_idx = np.array([i for i, d in enumerate(domains) if d == dom], dtype=np.int64)
            dom_rows[dom] = {
                "n_prompts": int(len(d_idx)),
                "unguarded_survival": round(float(np.mean(unguarded_surv[d_idx])), 6),
                "tubeguard_survival": round(float(np.mean(policy_surv[d_idx])), 6),
                "entropy_survival": round(float(np.mean(ent_surv[d_idx])), 6),
            }

        return {
            "k_escalated_steps": int(k_esc),
            "realized_p_esc": round(k_esc / float(n_steps), 6),
            "tubeguard_survived": k_tg,
            "tubeguard_survival": tg_r,
            "tubeguard_ci95": [tg_lo, tg_hi],
            "entropy_survived": k_en,
            "entropy_survival": en_r,
            "entropy_ci95": [en_lo, en_hi],
            "random_5seed_survived": rand_counts,
            "random_5seed_survival_mean": round(r_mean, 6),
            "random_5seed_survival_std": round(r_std, 6),
            "delta_tg_minus_random_pp": round((tg_r - r_mean) * 100.0, 3),
            "delta_tg_minus_unguarded_pp": round((tg_r - ung_rate) * 100.0, 3),
            "delta_tg_minus_entropy_pp": round((tg_r - en_r) * 100.0, 3),
            "mcnemar_tg_vs_random_5seed_pairs": mc_pairs,
            "mcnemar_tg_vs_random_5seed_pvals": mc_pvals,
            "mcnemar_tg_vs_random_max_p": float(max(mc_pvals)),
            "mcnemar_tg_vs_random_median_p": float(np.median(mc_pvals)),
            "mcnemar_tg_vs_entropy_pair": [b_ent, c_ent],
            "mcnemar_tg_vs_entropy_p": p_ent,
            "per_domain": dom_rows,
        }

    cal_m_flat = cal_margin.reshape(-1).astype(np.float64)
    cal_e_flat = cal_entropy.reshape(-1).astype(np.float64)

    matched_budget: Dict[str, Any] = {}
    oos_calibrated: Dict[str, Any] = {}
    for p_b in budgets:
        b_key = f"{int(round(p_b * 100))}pct"
        k_esc = max(1, int(round(p_b * n_steps)))

        # (1) Exact matched-budget quantile comparison
        tg_idx = np.argsort(flat_margin, kind="mergesort")[:k_esc]
        tg_mask = np.zeros(n_steps, dtype=bool)
        tg_mask[tg_idx] = True

        en_idx = np.argsort(-flat_ent, kind="mergesort")[:k_esc]
        en_mask = np.zeros(n_steps, dtype=bool)
        en_mask[en_idx] = True

        matched_budget[b_key] = _compare_policy_vs_random(
            _surv_from_mask(tg_mask),
            _surv_from_mask(en_mask),
            k_esc,
        )
        matched_budget[b_key]["threshold_margin_exact"] = round(float(flat_margin[tg_idx[-1]]), 6)

        # (2) Strictly out-of-sample zero-lookahead calibration threshold
        tau_cal = float(np.quantile(cal_m_flat, p_b))
        eta_cal = float(np.quantile(cal_e_flat, 1.0 - p_b))
        oos_tg_mask = flat_margin <= tau_cal
        oos_en_mask = flat_ent >= eta_cal
        k_oos = int(np.sum(oos_tg_mask))
        oos_res = _compare_policy_vs_random(
            _surv_from_mask(oos_tg_mask),
            _surv_from_mask(oos_en_mask),
            k_oos,
        )
        oos_res["tau_cal_margin"] = round(tau_cal, 6)
        oos_res["eta_cal_entropy"] = round(eta_cal, 6)
        oos_res["entropy_realized_p_esc"] = round(float(np.mean(oos_en_mask)), 6)
        oos_calibrated[b_key] = oos_res

    return {
        "n_prompts": n_prompts,
        "horizon_tokens": horizon,
        "n_total_steps": n_steps,
        "step_flip_count": n_flips,
        "step_flip_rate": step_fr,
        "step_flip_ci95": [step_lo, step_hi],
        "auroc_margin": auroc_margin,
        "auroc_entropy": auroc_entropy,
        "false_safe_frac_of_flips": fs_rate,
        "false_safe_ci95": [fs_lo, fs_hi],
        "unguarded_survived": n_ung,
        "unguarded_survival": ung_rate,
        "unguarded_ci95": [ung_lo, ung_hi],
        "mean_first_flip_step": mean_first_flip,
        "matched_budget": matched_budget,
        "oos_calibrated": oos_calibrated,
    }


def compute_router_profile(
    *,
    layer_types: Sequence[str],
    ref_top8: np.ndarray,
    cand_top8: np.ndarray,
    cand_rmargin: np.ndarray,
) -> Dict[str, Any]:
    """Compute exact 40-layer MoE router top-8 flip rate, replacement, Jaccard, and margin AUROC."""
    n_layers, n_tok, top_k = ref_top8.shape
    require(cand_top8.shape == (n_layers, n_tok, top_k), "router top8 shape mismatch")
    require(cand_rmargin.shape == (n_layers, n_tok), "router margin shape mismatch")

    inter = np.sum(ref_top8[:, :, :, None] == cand_top8[:, :, None, :], axis=(-1, -2))
    flipped_any = (inter < top_k).astype(np.int8)
    n_swapped = top_k - inter
    repl_rate = n_swapped.astype(np.float64) / float(top_k)
    jaccard = inter.astype(np.float64) / (2.0 * float(top_k) - inter.astype(np.float64))

    per_layer: List[Dict[str, Any]] = []
    gdn_flips: List[float] = []
    qsa_flips: List[float] = []
    for li in range(n_layers):
        lt = str(layer_types[li])
        fl = flipped_any[li]
        n_fl = int(np.sum(fl))
        fr, lo, hi = wilson_ci(n_fl, n_tok)
        per_layer.append({
            "layer": li,
            "layer_type": lt,
            "any_flip_rate": fr,
            "any_flip_ci95": [lo, hi],
            "mean_replacement_rate": round(float(np.mean(repl_rate[li])), 6),
            "mean_jaccard": round(float(np.mean(jaccard[li])), 6),
        })
        if is_qsa_layer_type(lt):
            qsa_flips.append(fr)
        else:
            gdn_flips.append(fr)

    flat_flip = flipped_any.reshape(-1)
    n_ev = int(len(flat_flip))
    n_flp = int(np.sum(flat_flip))
    ev_fr, ev_lo, ev_hi = wilson_ci(n_flp, n_ev)
    auroc_rm = delong_auroc_ci(flat_flip, -cand_rmargin.reshape(-1).astype(np.float64))

    return {
        "n_layers": n_layers,
        "n_tokens": n_tok,
        "n_routing_events": n_ev,
        "router_any_flip_count": n_flp,
        "router_any_flip_rate": ev_fr,
        "router_any_flip_ci95": [ev_lo, ev_hi],
        "router_mean_replacement_rate": round(float(np.mean(repl_rate)), 6),
        "router_mean_jaccard": round(float(np.mean(jaccard)), 6),
        "gdn_mean_any_flip_rate": round(float(np.mean(gdn_flips)), 6) if gdn_flips else None,
        "qsa_mean_any_flip_rate": round(float(np.mean(qsa_flips)), 6) if qsa_flips else None,
        "auroc_router_margin": auroc_rm,
        "per_layer_profile": per_layer,
    }


# ---------------------------------------------------------------------------
# 4. Deterministic Dataset Loaders (Zero Leakage Between Cal, Val, Test)
# ---------------------------------------------------------------------------


def load_wikitext2_splits(
    tokenizer: Any,
    *,
    seq_len: int = 512,
    n_test_chunks: int = 64,
    n_cal_chunks: int = 32,
    n_val_chunks: int = 16,
) -> Dict[str, Any]:
    from datasets import load_dataset  # type: ignore

    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ds_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")

    test_text = "\n\n".join(t for t in ds_test["text"] if t and t.strip())
    val_text = "\n\n".join(t for t in ds_val["text"] if t and t.strip())

    test_ids = tokenizer.encode(test_text, add_special_tokens=False)
    val_ids = tokenizer.encode(val_text, add_special_tokens=False)

    stride = seq_len + 1
    max_test = len(test_ids) // stride
    require(max_test >= n_test_chunks, f"WT2 test only has {max_test} chunks, need {n_test_chunks}")
    test_chunks = [test_ids[i * stride : (i + 1) * stride] for i in range(n_test_chunks)]

    max_val = len(val_ids) // stride
    require(
        max_val >= n_cal_chunks + n_val_chunks,
        f"WT2 validation only has {max_val} chunks, need {n_cal_chunks + n_val_chunks}",
    )
    cal_chunks = [val_ids[i * stride : (i + 1) * stride] for i in range(n_cal_chunks)]
    val_chunks = [
        val_ids[(n_cal_chunks + i) * stride : (n_cal_chunks + i + 1) * stride]
        for i in range(n_val_chunks)
    ]

    # Verify strict chunk disjointness across cal, val, test
    cal_set = {tuple(c) for c in cal_chunks}
    val_set = {tuple(c) for c in val_chunks}
    test_set = {tuple(c) for c in test_chunks}
    require(len(cal_set & test_set) == 0, "Overlap detected between WT2 cal and test chunks")
    require(len(val_set & test_set) == 0, "Overlap detected between WT2 val and test chunks")
    require(len(cal_set & val_set) == 0, "Overlap detected between WT2 cal and val chunks")

    return {
        "seq_len": seq_len,
        "test_chunks": test_chunks,
        "cal_chunks": cal_chunks,
        "val_chunks": val_chunks,
        "test_tokens": n_test_chunks * seq_len,
        "cal_tokens": n_cal_chunks * seq_len,
        "val_tokens": n_val_chunks * seq_len,
        "test_sha256": sha256_bytes(json.dumps(test_chunks).encode("utf-8")),
        "cal_sha256": sha256_bytes(json.dumps(cal_chunks).encode("utf-8")),
        "val_sha256": sha256_bytes(json.dumps(val_chunks).encode("utf-8")),
    }


def _format_arc_prompt(rec: Mapping[str, Any]) -> str:
    q = str(rec["question"]).strip()
    ch = rec["choices"]
    labels = ch["label"]
    texts = ch["text"]
    opts = "\n".join(f"{lb}. {tx}" for lb, tx in zip(labels, texts))
    return (
        "Answer the following science reasoning question by explaining briefly "
        "and stating the correct option letter.\n"
        f"Question: {q}\n{opts}\nAnswer:\n"
    )


def _format_gsm8k_prompt(rec: Mapping[str, Any]) -> str:
    q = str(rec["question"]).strip()
    return (
        "Solve the following math problem step by step and end with the final numerical answer.\n"
        f"Question: {q}\nSolution:\n"
    )


def _format_mbpp_prompt(rec: Mapping[str, Any]) -> str:
    desc = str(rec.get("prompt") or rec.get("text") or "").strip()
    tests = rec.get("test_list") or []
    t_line = f"\nExample test: {tests[0]}" if tests else ""
    return (
        "Write a clean, correct Python function for the following specification.\n"
        f"Task: {desc}{t_line}\n```python\n"
    )


def load_heldout_prompts(
    tokenizer: Any,
    *,
    n_gsm8k_test: int = 48,
    n_arc_test: int = 40,
    n_mbpp_test: int = 40,
    n_gsm8k_cal: int = 12,
    n_arc_cal: int = 10,
    n_mbpp_cal: int = 10,
    max_prompt_tokens: int = 384,
) -> Dict[str, Any]:
    from datasets import load_dataset  # type: ignore

    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    gsm_cal = load_dataset("openai/gsm8k", "main", split="train")
    arc_test = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_cal = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    try:
        mbpp_test = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        mbpp_cal = load_dataset("google-research-datasets/mbpp", "sanitized", split="validation")
    except Exception:
        mbpp_test = load_dataset("google-research-datasets/mbpp", "full", split="test")
        mbpp_cal = load_dataset("google-research-datasets/mbpp", "full", split="validation")

    def _encode_prompts(items: List[Tuple[str, str]]) -> Tuple[List[List[int]], List[str], List[str]]:
        ids_list: List[List[int]] = []
        doms: List[str] = []
        hashes: List[str] = []
        for dom, txt in items:
            toks = tokenizer.encode(txt, add_special_tokens=True)
            if len(toks) > max_prompt_tokens:
                toks = toks[-max_prompt_tokens:]
            require(len(toks) >= 8, f"Prompt unexpectedly short ({len(toks)} tokens)")
            ids_list.append(toks)
            doms.append(dom)
            hashes.append(sha256_bytes(txt.encode("utf-8")))
        return ids_list, doms, hashes

    test_raw: List[Tuple[str, str]] = []
    for i in range(n_gsm8k_test):
        test_raw.append(("gsm8k", _format_gsm8k_prompt(gsm_test[i])))
    for i in range(n_arc_test):
        test_raw.append(("arc_challenge", _format_arc_prompt(arc_test[i])))
    for i in range(n_mbpp_test):
        test_raw.append(("mbpp", _format_mbpp_prompt(mbpp_test[i])))

    cal_raw: List[Tuple[str, str]] = []
    for i in range(n_gsm8k_cal):
        cal_raw.append(("gsm8k", _format_gsm8k_prompt(gsm_cal[i])))
    for i in range(n_arc_cal):
        cal_raw.append(("arc_challenge", _format_arc_prompt(arc_cal[i])))
    for i in range(n_mbpp_cal):
        cal_raw.append(("mbpp", _format_mbpp_prompt(mbpp_cal[i])))

    test_ids, test_doms, test_hashes = _encode_prompts(test_raw)
    cal_ids, cal_doms, cal_hashes = _encode_prompts(cal_raw)
    require(len(set(test_hashes) & set(cal_hashes)) == 0, "Overlap between cal and test prompts")

    return {
        "test_prompt_ids": test_ids,
        "test_domains": test_doms,
        "cal_prompt_ids": cal_ids,
        "cal_domains": cal_doms,
        "test_prompts_sha256": sha256_bytes(json.dumps(test_hashes).encode("utf-8")),
        "cal_prompts_sha256": sha256_bytes(json.dumps(cal_hashes).encode("utf-8")),
    }


# ---------------------------------------------------------------------------
# 5. CPU Self-Test (Zero GPU Required)
# ---------------------------------------------------------------------------


def run_cpu_selftest() -> Dict[str, Any]:
    log("Running CPU self-test (quantizer bit-exactness, USWS-MLP, TubeGuard stats) ...")
    q_res = verify_torch_vs_stdlib_parity(n_random_blocks=256)
    u_res = verify_usws_selftest()

    # Synthetic TubeGuard trajectory verification
    rng = np.random.default_rng(20261214)
    n_p, h = 128, 64
    ref_t = np.zeros((n_p, h), dtype=np.int64)
    cand_t = np.zeros((n_p, h), dtype=np.int64)
    cand_m = np.full((n_p, h), 3.0, dtype=np.float32) + rng.random((n_p, h)).astype(np.float32)
    cand_e = np.full((n_p, h), 0.3, dtype=np.float32) + 0.1 * rng.random((n_p, h)).astype(np.float32)
    # Plant 1-2 flips per trajectory on 70% of prompts with narrow top-2 margin
    for i in range(int(0.70 * n_p)):
        pos = int(rng.integers(0, h))
        cand_t[i, pos] = 1
        cand_m[i, pos] = float(0.05 + 0.05 * rng.random())
        cand_e[i, pos] = float(2.0 + 0.5 * rng.random())
    cal_m = cand_m[:32].copy()
    cal_e = cand_e[:32].copy()
    doms = (["gsm8k"] * 48) + (["arc_challenge"] * 40) + (["mbpp"] * 40)
    tg_res = evaluate_tubeguard_trajectories(
        ref_top1=ref_t,
        cand_top1=cand_t,
        cand_margin=cand_m,
        cand_entropy=cand_e,
        cal_margin=cal_m,
        cal_entropy=cal_e,
        domains=doms,
    )
    require(tg_res["auroc_margin"]["auroc"] > 0.99, "Synthetic TubeGuard AUROC failed")
    require(
        tg_res["matched_budget"]["10pct"]["delta_tg_minus_random_pp"] > 40.0,
        "Synthetic TubeGuard 10% survival gain failed",
    )
    require(
        tg_res["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"] < 1e-10,
        "Synthetic McNemar p-value failed",
    )

    # Exact Holm-Bonferroni monotonicity sanity
    adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.002})
    require(adj["c"] <= adj["a"] <= adj["b"], "Holm monotonicity violated")
    log("CPU self-test PASSED (0 bit mismatches across all 4 quantizers, USWS-MLP & stats verified)!")
    return {"quant_parity": q_res, "usws": u_res, "synthetic_tg_auroc": tg_res["auroc_margin"]["auroc"]}


# ---------------------------------------------------------------------------
# 6. Full 6-Arm H200 GPU Experiment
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

    # Run bit-exact CPU self-test on target container before touching GPU weights
    selftest_res = run_cpu_selftest()

    from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

    log(f"Loading {args.model_id} in BF16 (use_kernels=False, experts_implementation=eager) ...")
    t_load = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    load_kwargs: Dict[str, Any] = {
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

    # Detach CPU-resident PLE ngram_embedding before moving backbone to GPU
    saved_ngrams: List[Tuple[nn.Module, nn.Embedding]] = []
    for mod in model.modules():
        if hasattr(mod, "ngram_embedding") and isinstance(mod.ngram_embedding, nn.Embedding):
            saved_ngrams.append((mod, mod.ngram_embedding))
            mod.ngram_embedding = None
    require(len(saved_ngrams) >= 1, "Expected at least one PLE ngram_embedding module")
    model.to(dev)
    for mod, emb in saved_ngrams:
        mod.ngram_embedding = emb
    model.eval()

    layers = model.model.language_model.layers
    layer_types = list(model.config.text_config.layer_types)
    n_layers = len(layers)
    n_gdn = sum(1 for t in layer_types if is_gdn_layer_type(t))
    n_qsa = sum(1 for t in layer_types if is_qsa_layer_type(t))
    require(
        n_layers == 40 and n_gdn == 30 and n_qsa == 10,
        f"Unexpected layer layout: {n_layers} ({n_gdn} GDN, {n_qsa} QSA)",
    )
    d_model = int(model.config.text_config.hidden_size)
    num_experts = int(model.config.text_config.num_experts)
    top_k = int(getattr(layers[0].mlp.gate, "top_k", 8))
    d_ff_moe = int(layers[0].mlp.experts.down_proj.shape[-1])
    d_ff_shared = int(layers[0].mlp.shared_expert.down_proj.weight.shape[-1])
    router_param_total = sum(int(next(l.mlp.gate.parameters()).numel()) for l in layers)

    log(
        f"Loaded in {time.monotonic() - t_load:.1f}s | layers={n_layers} ({n_gdn} GDN + {n_qsa} QSA) | "
        f"E={num_experts}, top_k={top_k}, d={d_model}, d_ff_moe={d_ff_moe}, d_ff_shared={d_ff_shared} | "
        f"router_bf16_MB={router_param_total * 2 / 1e6:.2f} | "
        f"VRAM={torch.cuda.memory_allocated() / (1024 ** 3):.2f} GiB | "
        f"HostAvail={get_host_mem_available_gib():.1f} GiB"
    )

    # Load deterministic datasets
    log("Loading WikiText-2 (test/cal/val) and held-out GSM8K/ARC-Challenge/MBPP prompts ...")
    wt2 = load_wikitext2_splits(
        tokenizer,
        seq_len=int(args.seq_len),
        n_test_chunks=int(args.n_wt2_test_chunks),
        n_cal_chunks=int(args.n_wt2_cal_chunks),
        n_val_chunks=int(args.n_wt2_val_chunks),
    )
    prompts_pkg = load_heldout_prompts(
        tokenizer,
        n_gsm8k_test=int(args.n_gsm8k_test),
        n_arc_test=int(args.n_arc_test),
        n_mbpp_test=int(args.n_mbpp_test),
        n_gsm8k_cal=int(args.n_gsm8k_cal),
        n_arc_cal=int(args.n_arc_cal),
        n_mbpp_cal=int(args.n_mbpp_cal),
    )
    horizon = int(args.gen_horizon)
    log(
        f"Datasets ready | WT2 test={wt2['test_tokens']:,} tok ({len(wt2['test_chunks'])} chunks), "
        f"cal={wt2['cal_tokens']:,}, val={wt2['val_tokens']:,} | "
        f"Prompts test={len(prompts_pkg['test_prompt_ids'])} + cal={len(prompts_pkg['cal_prompt_ids'])} "
        f"(horizon={horizon} tokens)"
    )

    # Backup clean BF16 experts, shared_expert.down_proj, and router hashes to 256 GB host RAM
    log("Backing up clean BF16 experts and shared_expert.down_proj to host RAM ...")
    t_bk = time.monotonic()
    backup_experts: List[Tuple[torch.Tensor, torch.Tensor]] = []
    backup_shared_down: List[torch.Tensor] = []
    router_sha256: List[str] = []
    total_quant_params = 0
    for l_idx, layer in enumerate(layers):
        exp = layer.mlp.experts
        gu_c = exp.gate_up_proj.detach().to("cpu").clone()
        dn_c = exp.down_proj.detach().to("cpu").clone()
        backup_experts.append((gu_c, dn_c))
        total_quant_params += int(gu_c.numel() + dn_c.numel())
        backup_shared_down.append(layer.mlp.shared_expert.down_proj.weight.detach().to("cpu").clone())
        g_param = next(layer.mlp.gate.parameters()).detach().to("cpu").view(torch.uint8).numpy().tobytes()
        router_sha256.append(sha256_bytes(g_param))
    log(
        f"Backups complete in {time.monotonic() - t_bk:.1f}s | "
        f"quantized_expert_params={total_quant_params:,} | "
        f"HostAvail={get_host_mem_available_gib():.1f} GiB"
    )

    def _verify_routers_untouched() -> None:
        for l_idx, layer in enumerate(layers):
            g_b = next(layer.mlp.gate.parameters()).detach().to("cpu").view(torch.uint8).numpy().tobytes()
            require(
                sha256_bytes(g_b) == router_sha256[l_idx],
                f"Router BF16 integrity violated at layer {l_idx}",
            )

    def _restore_shared_down_bf16() -> None:
        with torch.no_grad():
            for l_idx, layer in enumerate(layers):
                w_p = layer.mlp.shared_expert.down_proj.weight
                w_p.data.copy_(backup_shared_down[l_idx].to(device=dev, dtype=w_p.dtype))
        if dev.type == "cuda":
            torch.cuda.synchronize()

    ue4m3_lut = _build_ue4m3_decode_lut_torch(dev)
    e2m1_lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=dev)

    def _quantize_experts_arm(scheme: str, e_chunk: int = 32) -> Dict[str, Any]:
        _restore_shared_down_bf16()
        _verify_routers_untouched()
        t_q = time.monotonic()
        tot_blocks = 0
        tot_bypass = 0
        tot_sel4 = 0
        tot_sse = 0.0
        tot_energy = 0.0
        with torch.no_grad():
            for l_idx, layer in enumerate(layers):
                exp = layer.mlp.experts
                gu_cpu, dn_cpu = backup_experts[l_idx]
                for e0 in range(0, num_experts, e_chunk):
                    e1 = min(num_experts, e0 + e_chunk)
                    gu_g = gu_cpu[e0:e1].to(device=dev, dtype=exp.gate_up_proj.dtype)
                    dn_g = dn_cpu[e0:e1].to(device=dev, dtype=exp.down_proj.dtype)
                    gu_q, st_gu = quant_dequant_tensor_torch(
                        gu_g, scheme, ue4m3_lut=ue4m3_lut, e2m1_lut=e2m1_lut, compute_sqnr=True
                    )
                    dn_q, st_dn = quant_dequant_tensor_torch(
                        dn_g, scheme, ue4m3_lut=ue4m3_lut, e2m1_lut=e2m1_lut, compute_sqnr=True
                    )
                    exp.gate_up_proj.data[e0:e1].copy_(gu_q)
                    exp.down_proj.data[e0:e1].copy_(dn_q)
                    for st in (st_gu, st_dn):
                        tot_blocks += int(st["n_blocks"])
                        tot_bypass += int(st["n_bypass"])
                        tot_sel4 += int(st["n_sel4"])
                        tot_sse += float(st["sse_f64"])
                        tot_energy += float(st["energy_f64"])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        sqnr_db = 10.0 * math.log10(max(tot_energy, 1e-30) / max(tot_sse, 1e-30))
        return {
            "scheme": scheme,
            "bpw": bpw_for_scheme(scheme),
            "quant_time_s": round(time.monotonic() - t_q, 2),
            "n_blocks": tot_blocks,
            "bypass_frac": round(tot_bypass / float(max(tot_blocks, 1)), 6),
            "sel4_frac": round(tot_sel4 / float(max(tot_blocks, 1)), 6),
            "weight_sqnr_db": round(sqnr_db, 4),
            "weight_rel_rmse": round(math.sqrt(tot_sse / max(tot_energy, 1e-30)), 6),
        }

    # Reusable WT2 evaluation pass (with optional router telemetry)
    def _eval_wt2_pass(
        chunks: Sequence[Sequence[int]],
        pass_label: str,
        *,
        capture_routers: bool = True,
        batch_size: int = 4,
    ) -> Dict[str, Any]:
        t_p = time.monotonic()
        n_ch = len(chunks)
        seq_l = len(chunks[0]) - 1
        n_tok = n_ch * seq_l
        out_nll = np.empty(n_tok, dtype=np.float32)
        out_top1 = np.empty(n_tok, dtype=np.int64)
        out_margin = np.empty(n_tok, dtype=np.float32)

        top8_arr = np.empty((n_layers, n_tok, top_k), dtype=np.int16) if capture_routers else None
        rmargin_arr = np.empty((n_layers, n_tok), dtype=np.float32) if capture_routers else None

        cur_offset = [0]
        handles = []
        if capture_routers:
            for l_idx, layer in enumerate(layers):
                def _make_gate_hook(li: int):
                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        r_logits, _r_scores, r_indices = out
                        rl_f = r_logits.detach().float()
                        n_cur = int(rl_f.shape[0])
                        o0 = cur_offset[0]
                        o1 = o0 + n_cur
                        t9_v, _ = torch.topk(rl_f, k=top_k + 1, dim=-1)
                        rmargin_arr[li, o0:o1] = (t9_v[:, top_k - 1] - t9_v[:, top_k]).cpu().numpy()
                        top8_arr[li, o0:o1] = r_indices.detach().to(torch.int16).cpu().numpy()
                    return _hook
                handles.append(layer.mlp.gate.register_forward_hook(_make_gate_hook(l_idx)))

        model.config.text_config.use_cache = False
        try:
            with torch.no_grad():
                for b0 in range(0, n_ch, batch_size):
                    b1 = min(n_ch, b0 + batch_size)
                    inp_ids = torch.tensor([c[:-1] for c in chunks[b0:b1]], dtype=torch.int64, device=dev)
                    tgt_ids = torch.tensor([c[1:] for c in chunks[b0:b1]], dtype=torch.int64, device=dev)
                    cur_offset[0] = b0 * seq_l
                    out_m = model(input_ids=inp_ids, use_cache=False)
                    nvml.add_tokens((b1 - b0) * seq_l)
                    logits = out_m.logits.float().reshape(-1, out_m.logits.shape[-1])
                    t2v, t2i = torch.topk(logits, k=2, dim=-1)
                    lp = F.log_softmax(logits, dim=-1)
                    nll = F.nll_loss(lp, tgt_ids.reshape(-1), reduction="none")
                    o0 = b0 * seq_l
                    o1 = b1 * seq_l
                    out_top1[o0:o1] = t2i[:, 0].cpu().numpy()
                    out_margin[o0:o1] = (t2v[:, 0] - t2v[:, 1]).cpu().numpy()
                    out_nll[o0:o1] = nll.cpu().numpy()
                    del out_m, logits, lp
        finally:
            for h in handles:
                h.remove()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        mean_nll = float(np.mean(out_nll))
        ppl = math.exp(min(mean_nll, 80.0))
        log(
            f"  [WT2 '{pass_label}'] {n_tok:,} tok in {time.monotonic() - t_p:.1f}s | "
            f"NLL={mean_nll:.5f} | PPL={ppl:.4f}"
        )
        return {
            "n_tokens": n_tok,
            "mean_nll": mean_nll,
            "ppl": ppl,
            "out_nll": out_nll,
            "out_top1": out_top1,
            "out_margin": out_margin,
            "top8": top8_arr,
            "r_margin": rmargin_arr,
        }

    # Generate exact BF16 64-token greedy reference trajectories (with batched parity verification!)
    def _generate_bf16_trajectories(
        prompt_ids_list: Sequence[Sequence[int]],
        *,
        max_new: int,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        from transformers import GenerationConfig

        t_g = time.monotonic()
        n_p = len(prompt_ids_list)
        pad_id = int(tokenizer.pad_token_id)
        greedy_cfg = GenerationConfig(
            do_sample=False,
            max_new_tokens=max_new,
            min_new_tokens=max_new,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=None,
        )

        def _gen_single(p_ids: Sequence[int]) -> List[int]:
            inp = torch.tensor([list(p_ids)], dtype=torch.int64, device=dev)
            attn = torch.ones_like(inp)
            with torch.no_grad():
                gen_out = model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    generation_config=greedy_cfg,
                )
            nvml.add_tokens(len(p_ids) + max_new)
            row = gen_out[0, len(p_ids) : len(p_ids) + max_new].cpu().tolist()
            require(len(row) == max_new, f"Expected {max_new} generated tokens, got {len(row)}")
            return row

        def _gen_batch(batch_pids: Sequence[Sequence[int]]) -> List[List[int]]:
            max_l = max(len(p) for p in batch_pids)
            inp_rows = [[pad_id] * (max_l - len(p)) + list(p) for p in batch_pids]
            msk_rows = [[0] * (max_l - len(p)) + [1] * len(p) for p in batch_pids]
            inp = torch.tensor(inp_rows, dtype=torch.int64, device=dev)
            attn = torch.tensor(msk_rows, dtype=torch.int64, device=dev)
            with torch.no_grad():
                gen_out = model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    generation_config=greedy_cfg,
                )
            nvml.add_tokens(sum(len(p) + max_new for p in batch_pids))
            rows = [gen_out[i, max_l : max_l + max_new].cpu().tolist() for i in range(len(batch_pids))]
            for r in rows:
                require(len(r) == max_new, f"Expected {max_new} batched generated tokens, got {len(r)}")
            return rows

        # Check left-padded batch_size=4 vs batch_size=1 bit-identity on first 4 prompts
        model.config.text_config.use_cache = True
        singles_4 = [_gen_single(prompt_ids_list[i]) for i in range(min(4, n_p))]
        batched_4 = _gen_batch(prompt_ids_list[: min(4, n_p)])
        match_toks = sum(
            1 for s_row, b_row in zip(singles_4, batched_4) for a, b in zip(s_row, b_row) if a == b
        )
        total_chk = sum(len(r) for r in singles_4)
        batch_bit_exact = (match_toks == total_chk)
        log(
            f"  [BF16 Generate Parity] batch_size=4 vs batch_size=1: "
            f"{match_toks}/{total_chk} exact tokens -> batch_bit_exact={batch_bit_exact}"
        )

        out_arr = np.empty((n_p, max_new), dtype=np.int64)
        for i in range(len(singles_4)):
            out_arr[i] = singles_4[i]

        if batch_bit_exact:
            gen_bs = int(args.gen_batch_size)
            for b0 in range(len(singles_4), n_p, gen_bs):
                b1 = min(n_p, b0 + gen_bs)
                rows = _gen_batch(prompt_ids_list[b0:b1])
                for j, r in enumerate(rows):
                    out_arr[b0 + j] = r
                if (b1 - len(singles_4)) % 32 == 0 or b1 == n_p:
                    log(f"  [BF16 Generate] {b1}/{n_p} prompts complete ({time.monotonic() - t_g:.1f}s)")
        else:
            for i in range(len(singles_4), n_p):
                out_arr[i] = _gen_single(prompt_ids_list[i])
                if (i + 1) % 20 == 0 or (i + 1) == n_p:
                    log(f"  [BF16 Generate bs=1] {i + 1}/{n_p} prompts complete ({time.monotonic() - t_g:.1f}s)")

        model.config.text_config.use_cache = False
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return out_arr, {
            "batch_parity_exact": batch_bit_exact,
            "batch_parity_matched_tokens": match_toks,
            "batch_parity_total_tokens": total_chk,
            "gen_time_s": round(time.monotonic() - t_g, 2),
        }

    # Prefix-coupled 64-step logit evaluation on exact BF16 trajectories (batch_size=1 for 0 pad drift!)
    def _eval_prefix_trajectories(
        prompt_ids_list: Sequence[Sequence[int]],
        ref_gen_ids: np.ndarray,
        pass_label: str,
    ) -> Dict[str, np.ndarray]:
        t_p = time.monotonic()
        n_p, h = ref_gen_ids.shape
        top1_arr = np.empty((n_p, h), dtype=np.int64)
        margin_arr = np.empty((n_p, h), dtype=np.float32)
        ent_arr = np.empty((n_p, h), dtype=np.float32)

        model.config.text_config.use_cache = False
        with torch.no_grad():
            for i in range(n_p):
                p_ids = list(prompt_ids_list[i])
                p_len = len(p_ids)
                # Input: prompt + ref_gen[:-1]; prediction positions [p_len - 1 .. p_len + h - 2]
                seq = p_ids + ref_gen_ids[i, :-1].tolist()
                inp = torch.tensor([seq], dtype=torch.int64, device=dev)
                out_m = model(input_ids=inp, use_cache=False)
                nvml.add_tokens(len(seq))
                logits = out_m.logits[0, p_len - 1 : p_len - 1 + h, :].float()
                t2v, t2i = torch.topk(logits, k=2, dim=-1)
                lp = F.log_softmax(logits, dim=-1)
                ent = -(lp.exp() * lp).sum(dim=-1)
                top1_arr[i] = t2i[:, 0].cpu().numpy()
                margin_arr[i] = (t2v[:, 0] - t2v[:, 1]).cpu().numpy()
                ent_arr[i] = ent.cpu().numpy()
                del out_m, logits, lp
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        log(f"  [Prefix64 '{pass_label}'] {n_p} prompts x {h} steps in {time.monotonic() - t_p:.1f}s")
        return {"top1": top1_arr, "margin": margin_arr, "entropy": ent_arr}

    # Live step-by-step autoregressive KV-cache verification on 16 held-out prompts
    def _verify_live_autoregressive_parity(
        prompt_ids_list: Sequence[Sequence[int]],
        ref_gen_ids: np.ndarray,
        prefix_top1: np.ndarray,
        prefix_margin: np.ndarray,
        tau_cal_10: float,
        n_check: int = 16,
    ) -> Dict[str, Any]:
        t_v = time.monotonic()
        n_c = min(n_check, len(prompt_ids_list))
        h = int(ref_gen_ids.shape[1])

        def _run_live(use_guard: bool) -> Tuple[List[bool], int, int]:
            surv_flags: List[bool] = []
            tot_esc = 0
            tot_steps = 0
            model.config.text_config.use_cache = True
            with torch.no_grad():
                for i in range(n_c):
                    inp = torch.tensor([list(prompt_ids_list[i])], dtype=torch.int64, device=dev)
                    out_m = model(input_ids=inp, use_cache=True)
                    nvml.add_tokens(len(prompt_ids_list[i]))
                    pkv = out_m.past_key_values
                    logits = out_m.logits[0, -1, :].float()
                    gen_toks: List[int] = []
                    for step in range(h):
                        t2v, t2i = torch.topk(logits, k=2, dim=-1)
                        margin_s = float((t2v[0] - t2v[1]).item())
                        cand_tok = int(t2i[0].item())
                        tot_steps += 1
                        if use_guard and (margin_s <= tau_cal_10):
                            emit_tok = int(ref_gen_ids[i, step])
                            tot_esc += 1
                        else:
                            emit_tok = cand_tok
                        gen_toks.append(emit_tok)
                        if step + 1 < h:
                            nxt = torch.tensor([[emit_tok]], dtype=torch.int64, device=dev)
                            out_s = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
                            nvml.add_tokens(1)
                            pkv = out_s.past_key_values
                            logits = out_s.logits[0, -1, :].float()
                    surv_flags.append(gen_toks == ref_gen_ids[i].tolist())
                    del pkv
            model.config.text_config.use_cache = False
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            return surv_flags, tot_esc, tot_steps

        live_ung, _, _ = _run_live(use_guard=False)
        live_tg, esc_cnt, step_cnt = _run_live(use_guard=True)

        # Compare against prefix-coupled prediction on the exact same n_c prompts
        pref_flips = (prefix_top1[:n_c] != ref_gen_ids[:n_c])
        pref_ung = (~np.any(pref_flips, axis=1)).tolist()
        pref_tg = (~np.any(pref_flips & (prefix_margin[:n_c] > tau_cal_10), axis=1)).tolist()

        ung_agree = sum(1 for a, b in zip(live_ung, pref_ung) if a == b)
        tg_agree = sum(1 for a, b in zip(live_tg, pref_tg) if a == b)
        log(
            f"  [Live KV-Cache Parity ({n_c} prompts, {time.monotonic() - t_v:.1f}s)] "
            f"unguarded={sum(live_ung)}/{n_c} (pref={sum(pref_ung)}/{n_c}, agree={ung_agree}/{n_c}) | "
            f"live_TG10={sum(live_tg)}/{n_c} (pref={sum(pref_tg)}/{n_c}, agree={tg_agree}/{n_c}, "
            f"esc={esc_cnt}/{step_cnt}={esc_cnt/max(step_cnt,1)*100:.2f}%)"
        )
        return {
            "n_prompts_checked": n_c,
            "tau_cal_10": round(tau_cal_10, 6),
            "live_unguarded_survived": int(sum(live_ung)),
            "prefix_unguarded_survived": int(sum(pref_ung)),
            "unguarded_parity_agreement": ung_agree,
            "live_tg10_survived": int(sum(live_tg)),
            "prefix_tg10_survived": int(sum(pref_tg)),
            "tg10_parity_agreement": tg_agree,
            "live_tg10_escalated_steps": int(esc_cnt),
            "live_tg10_total_steps": int(step_cnt),
            "live_tg10_realized_p_esc": round(esc_cnt / float(max(step_cnt, 1)), 6),
            "wall_time_s": round(time.monotonic() - t_v, 2),
        }

    # =======================================================================
    # ARM 0: BF16 Reference
    # =======================================================================
    log("=== ARM 0: BF16 Reference ===")
    ref_wt2 = _eval_wt2_pass(wt2["test_chunks"], "arm0_bf16_wt2", capture_routers=True, batch_size=int(args.wt2_batch_size))

    all_prompts = prompts_pkg["cal_prompt_ids"] + prompts_pkg["test_prompt_ids"]
    n_cal_p = len(prompts_pkg["cal_prompt_ids"])
    n_test_p = len(prompts_pkg["test_prompt_ids"])
    ref_gen_all, gen_meta = _generate_bf16_trajectories(all_prompts, max_new=horizon)
    ref_gen_cal = ref_gen_all[:n_cal_p]
    ref_gen_test = ref_gen_all[n_cal_p:]

    # Cross-check BF16 teacher-forced prefill vs KV-cache generate
    bf16_pref_test = _eval_prefix_trajectories(prompts_pkg["test_prompt_ids"], ref_gen_test, "arm0_bf16_parity")
    bf16_kv_prefill_match = float(np.mean(bf16_pref_test["top1"] == ref_gen_test))
    log(f"  [ARM 0 BF16 prefill-vs-KV-cache token parity] {bf16_kv_prefill_match * 100:.3f}%")
    # Use BF16 teacher-forced top1 as exact prefix oracle AND track raw KV parity honestly!
    # When bf16_kv_prefill_match == 1.0, ref_gen_test == bf16_pref_test["top1"] identically.
    ref_oracle_test = ref_gen_test

    arm_summaries: Dict[str, Any] = {
        "arm0_bf16": {
            "label": "BF16 Reference",
            "bpw": 16.0,
            "wt2_nll": round(ref_wt2["mean_nll"], 6),
            "wt2_ppl": round(ref_wt2["ppl"], 4),
            "wt2_top1_match_vs_bf16": 1.0,
            "wt2_pct_degradation_recovered": 100.0,
            "router_any_flip_rate": 0.0,
            "bf16_kv_vs_prefill_parity": round(bf16_kv_prefill_match, 6),
            "bf16_generate_meta": gen_meta,
        }
    }
    _flush("checkpoint_arm0_bf16.json", {"arm0_bf16": arm_summaries["arm0_bf16"], "nvml": nvml.snapshot()})

    # =======================================================================
    # ARMS 1..4: Plain NVFP4, Adaptive 4/6, MC-FWHT-16, Joint1b x 4/6
    # =======================================================================
    arm_specs = [
        ("arm1_plain_nvfp4", "Plain NVFP4 (b=16, static-6)", "plain_nvfp4"),
        ("arm2_adaptive_46", "Adaptive 4/6 NVFP4 (b=16)", "adaptive_46"),
        ("arm3_mcfwht16_nvfp4", "MC-FWHT-16 NVFP4 (b=16, fp16-mu)", "mcfwht16_nvfp4"),
        ("arm4_joint1b_46", "Joint1b x 4/6 (MC-FWHT-16 + 4/6 + exact 1-bit gate)", "joint1b_46"),
    ]

    plain_ppl_delta: Optional[float] = None
    live_kv_parity_arm4: Optional[Dict[str, Any]] = None

    for arm_key, arm_label, scheme in arm_specs:
        log(f"=== {arm_key}: {arm_label} ===")
        q_stats = _quantize_experts_arm(scheme, e_chunk=int(args.quant_expert_chunk))
        log(
            f"  Quantized 10,240 experts ({scheme}, {q_stats['bpw']} bpw) in {q_stats['quant_time_s']}s | "
            f"SQNR={q_stats['weight_sqnr_db']} dB | bypass={q_stats['bypass_frac']*100:.2f}% | "
            f"sel4={q_stats['sel4_frac']*100:.2f}%"
        )

        wt2_pass = _eval_wt2_pass(
            wt2["test_chunks"], f"{arm_key}_wt2", capture_routers=True, batch_size=int(args.wt2_batch_size)
        )
        rtr_prof = compute_router_profile(
            layer_types=layer_types,
            ref_top8=ref_wt2["top8"],
            cand_top8=wt2_pass["top8"],
            cand_rmargin=wt2_pass["r_margin"],
        )
        wt2_top1_match = float(np.mean(wt2_pass["out_top1"] == ref_wt2["out_top1"]))
        ppl_delta = wt2_pass["ppl"] - ref_wt2["ppl"]
        if arm_key == "arm1_plain_nvfp4":
            plain_ppl_delta = ppl_delta
        pct_rec = (
            (1.0 - (ppl_delta / plain_ppl_delta)) * 100.0
            if (plain_ppl_delta is not None and plain_ppl_delta > 1e-9)
            else None
        )

        # 64-token greedy survival + TubeGuard on cal (32) and held-out test (128)
        pref_cal = _eval_prefix_trajectories(prompts_pkg["cal_prompt_ids"], ref_gen_cal, f"{arm_key}_cal")
        pref_test = _eval_prefix_trajectories(prompts_pkg["test_prompt_ids"], ref_gen_test, f"{arm_key}_test")
        tg_eval = evaluate_tubeguard_trajectories(
            ref_top1=ref_oracle_test,
            cand_top1=pref_test["top1"],
            cand_margin=pref_test["margin"],
            cand_entropy=pref_test["entropy"],
            cal_margin=pref_cal["margin"],
            cal_entropy=pref_cal["entropy"],
            domains=prompts_pkg["test_domains"],
        )

        if arm_key == "arm4_joint1b_46":
            tau10 = float(tg_eval["oos_calibrated"]["10pct"]["tau_cal_margin"])
            live_kv_parity_arm4 = _verify_live_autoregressive_parity(
                prompts_pkg["test_prompt_ids"],
                ref_gen_test,
                pref_test["top1"],
                pref_test["margin"],
                tau_cal_10=tau10,
                n_check=16,
            )

        arm_entry: Dict[str, Any] = {
            "label": arm_label,
            "quant_stats": q_stats,
            "wt2_nll": round(wt2_pass["mean_nll"], 6),
            "wt2_ppl": round(wt2_pass["ppl"], 4),
            "wt2_ppl_delta_vs_bf16": round(ppl_delta, 4),
            "wt2_pct_degradation_recovered": round(pct_rec, 2) if pct_rec is not None else None,
            "wt2_top1_match_vs_bf16": round(wt2_top1_match, 6),
            "router_profile": rtr_prof,
            "tubeguard_64tok": tg_eval,
        }
        if arm_key == "arm4_joint1b_46" and live_kv_parity_arm4 is not None:
            arm_entry["live_autoregressive_kv_parity_16prompts"] = live_kv_parity_arm4

        arm_summaries[arm_key] = arm_entry
        log(
            f"  [{arm_key} SUMMARY] WT2_PPL={arm_entry['wt2_ppl']} (rec={arm_entry['wt2_pct_degradation_recovered']}%) | "
            f"rtr_flip={rtr_prof['router_any_flip_rate']*100:.2f}% (GDN={rtr_prof['gdn_mean_any_flip_rate']*100:.2f}%, "
            f"QSA={rtr_prof['qsa_mean_any_flip_rate']*100:.2f}%) | "
            f"64tok_ung={tg_eval['unguarded_survival']*100:.2f}% -> "
            f"TG10={tg_eval['matched_budget']['10pct']['tubeguard_survival']*100:.2f}% "
            f"vs Rand10={tg_eval['matched_budget']['10pct']['random_5seed_survival_mean']*100:.2f}% "
            f"(+{tg_eval['matched_budget']['10pct']['delta_tg_minus_random_pp']:.2f}pp, "
            f"AUROC={tg_eval['auroc_margin']['auroc']})"
        )
        del wt2_pass, pref_cal, pref_test
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        _flush(f"checkpoint_{arm_key}.json", {"arm": arm_entry, "nvml": nvml.snapshot()})

    # =======================================================================
    # ARM 5: Full-Stack Braid — Joint1b x 4/6 + Zero-Training USWS-MLP + TubeGuard
    # (Model currently holds live Arm 4 Joint1b x 4/6 experts!)
    # =======================================================================
    log("=== ARM 5: Collecting disjoint WT2-validation input Grams for USWS-MLP ===")
    # Save quantized Arm 4 down_proj tensors on CPU so we can cleanly swap 5a / 5b / 5_null
    arm4_down_cpu: List[torch.Tensor] = [
        layer.mlp.experts.down_proj.detach().to("cpu").clone() for layer in layers
    ]

    t_gram = time.monotonic()
    h_shared_cpu = torch.zeros((n_layers, d_ff_shared, d_ff_shared), dtype=torch.float64)
    c_shared_cpu = torch.zeros((n_layers,), dtype=torch.int64)
    # Routed expert Grams: 40 * 256 * 512 * 512 * 4 bytes = 10.74 GB host RAM
    h_exp_cpu = torch.zeros((n_layers, num_experts, d_ff_moe, d_ff_moe), dtype=torch.float32)
    c_exp_cpu = torch.zeros((n_layers, num_experts), dtype=torch.int64)

    gram_handles = []
    for l_idx, layer in enumerate(layers):
        def _make_shared_prehook(li: int):
            def _prehook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
                x_s = inp[0].detach().reshape(-1, d_ff_shared).to(torch.float64)
                h_shared_cpu[li] += (x_s.t() @ x_s).cpu()
                c_shared_cpu[li] += int(x_s.shape[0])
            return _prehook

        def _make_routed_gate_hook(li: int, exp_mod: nn.Module):
            def _ghook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: Tuple[torch.Tensor, ...]) -> None:
                _r_logits, _r_scores, r_indices = out
                h_in = inp[0].detach().reshape(-1, d_model)  # [N_tok, 2048]
                n_tok_b = int(h_in.shape[0])
                flat_e = r_indices.detach().reshape(-1)  # [N_tok * 8]
                tok_idx = torch.arange(n_tok_b, device=h_in.device).repeat_interleave(top_k)
                order = torch.argsort(flat_e)
                e_sorted = flat_e[order]
                t_sorted = tok_idx[order]
                counts = torch.bincount(e_sorted, minlength=num_experts).cpu().tolist()
                pos = 0
                for eid, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    t_sel = t_sorted[pos : pos + cnt]
                    pos += cnt
                    x_e = h_in[t_sel]
                    gu = F.linear(x_e, exp_mod.gate_up_proj[eid])
                    g_part, u_part = gu.chunk(2, dim=-1)
                    act = (F.silu(g_part) * u_part).to(torch.float32)
                    h_exp_cpu[li, eid] += (act.t() @ act).cpu()
                    c_exp_cpu[li, eid] += cnt
            return _ghook

        gram_handles.append(layer.mlp.shared_expert.down_proj.register_forward_pre_hook(_make_shared_prehook(l_idx)))
        gram_handles.append(layer.mlp.gate.register_forward_hook(_make_routed_gate_hook(l_idx, layer.mlp.experts)))

    model.config.text_config.use_cache = False
    try:
        cal_bs = 4
        with torch.no_grad():
            for b0 in range(0, len(wt2["cal_chunks"]), cal_bs):
                b1 = min(len(wt2["cal_chunks"]), b0 + cal_bs)
                inp_ids = torch.tensor([c[:-1] for c in wt2["cal_chunks"][b0:b1]], dtype=torch.int64, device=dev)
                _ = model(input_ids=inp_ids, use_cache=False)
                nvml.add_tokens((b1 - b0) * wt2["seq_len"])
    finally:
        for h in gram_handles:
            h.remove()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Normalize Grams by exact token counts
    for li in range(n_layers):
        require(int(c_shared_cpu[li].item()) > 0, f"Shared expert layer {li} saw 0 cal tokens")
        h_shared_cpu[li] /= float(c_shared_cpu[li].item())

    c_exp_np = c_exp_cpu.numpy()
    unexcited_experts = int(np.sum(c_exp_np == 0))
    underdetermined_experts = int(np.sum(c_exp_np < d_ff_moe))
    cal_gram_stats = {
        "cal_tokens": wt2["cal_tokens"],
        "gram_collection_time_s": round(time.monotonic() - t_gram, 2),
        "shared_tokens_per_layer": int(c_shared_cpu[0].item()),
        "routed_tokens_min": int(np.min(c_exp_np)),
        "routed_tokens_median": float(np.median(c_exp_np)),
        "routed_tokens_mean": round(float(np.mean(c_exp_np)), 2),
        "routed_tokens_max": int(np.max(c_exp_np)),
        "routed_unexcited_experts": unexcited_experts,
        "routed_underdetermined_lt_512": underdetermined_experts,
        "routed_underdetermined_frac": round(underdetermined_experts / float(n_layers * num_experts), 4),
    }
    log(
        f"  [USWS Calibration Grams] collected in {cal_gram_stats['gram_collection_time_s']}s | "
        f"shared_tok/layer={cal_gram_stats['shared_tokens_per_layer']} | "
        f"routed_tok median={cal_gram_stats['routed_tokens_median']:.0f} "
        f"(min={cal_gram_stats['routed_tokens_min']}, max={cal_gram_stats['routed_tokens_max']}, "
        f"<512 rank-deficient={cal_gram_stats['routed_underdetermined_frac']*100:.1f}%)"
    )

    def _restore_arm4_down_and_shared() -> None:
        _restore_shared_down_bf16()
        with torch.no_grad():
            for li, layer in enumerate(layers):
                layer.mlp.experts.down_proj.data.copy_(
                    arm4_down_cpu[li].to(device=dev, dtype=layer.mlp.experts.down_proj.dtype)
                )
        if dev.type == "cuda":
            torch.cuda.synchronize()

    def _apply_usws_shared(alpha_rel: float, gamma: float, *, mode: str = "wt_nrem", null_seed: int = 1337) -> Dict[str, float]:
        _restore_arm4_down_and_shared()
        rel_perts, var_res, eff_ranks, cal_drifts = [], [], [], []
        with torch.no_grad():
            for li, layer in enumerate(layers):
                w_p = layer.mlp.shared_expert.down_proj.weight
                h_g = h_shared_cpu[li].to(device=dev, dtype=torch.float64)
                w_new, d_s = apply_wt_nrem_to_weight_torch(
                    w_p.data, h_g, alpha_rel=alpha_rel, gamma=gamma, mode=mode, null_seed=null_seed + li
                )
                w_p.data.copy_(w_new)
                rel_perts.append(d_s["rel_pert_frob"])
                var_res.append(d_s["variational_res_rel"])
                eff_ranks.append(d_s["eff_rank_ratio"])
                cal_drifts.append(d_s["cal_drift_sq"])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return {
            "mean_rel_pert_frob": round(float(np.mean(rel_perts)), 6),
            "max_variational_res_rel": float(max(var_res)),
            "mean_eff_rank_ratio": round(float(np.mean(eff_ranks)), 6),
            "mean_cal_drift_sq": round(float(np.mean(cal_drifts)), 6),
        }

    def _apply_usws_full_moe(alpha_rel: float, gamma: float) -> Dict[str, Any]:
        """Direct USWS-MLP transfer to ALL 40 shared + 10,240 routed down_proj matrices."""
        t_u = time.monotonic()
        shared_diag = _apply_usws_shared(alpha_rel, gamma, mode="wt_nrem")
        routed_perts: List[float] = []
        max_var_res = shared_diag["max_variational_res_rel"]
        n_skipped = 0
        with torch.no_grad():
            for li, layer in enumerate(layers):
                exp = layer.mlp.experts
                cnt_l = c_exp_cpu[li].numpy()
                # Batched FP64 eigh over all 256 experts on H200 GPU (~0.4s/layer)
                h_batch = h_exp_cpu[li].to(device=dev, dtype=torch.float64)
                cnt_t = torch.tensor(cnt_l, device=dev, dtype=torch.float64).clamp(min=1.0).view(num_experts, 1, 1)
                h_batch = 0.5 * (h_batch + h_batch.transpose(-1, -2)) / cnt_t
                evals, evecs = torch.linalg.eigh(h_batch)
                evals = evals.clamp(min=0.0)
                mean_eigs = evals.mean(dim=-1, keepdim=True)  # [256, 1]
                a_vals = float(alpha_rel) * mean_eigs.clamp(min=1e-12)
                filt = (evals + float(gamma) * a_vals) / (evals + a_vals)  # [256, 512]

                # Exact AM-GM check across all 256 experts at once
                amgm_lhs = (evals * ((1.0 - filt) ** 2)).amax(dim=-1)
                amgm_rhs = 0.25 * ((1.0 - float(gamma)) ** 2) * a_vals.squeeze(-1)
                require(
                    bool(torch.all(amgm_lhs <= amgm_rhs + 1e-11 * amgm_rhs.clamp(min=1.0)).item()),
                    f"AM-GM violated in batched routed USWS layer {li}",
                )

                # Zero-token experts keep identity M = I
                active_mask = torch.tensor(cnt_l > 0, device=dev, dtype=torch.bool)
                n_skipped += int((~active_mask).sum().item())
                filt = torch.where(active_mask.unsqueeze(-1), filt, torch.ones_like(filt))

                m_batch = torch.bmm(evecs * filt.unsqueeze(1), evecs.transpose(-1, -2))
                w_old = exp.down_proj.data.to(torch.float64)  # [256, 2048, 512]
                w_new = torch.bmm(w_old, m_batch)
                dw_norm = torch.linalg.matrix_norm(w_new - w_old)
                w_norm = torch.linalg.matrix_norm(w_old).clamp(min=1e-12)
                routed_perts.append(float((dw_norm / w_norm).mean().item()))
                exp.down_proj.data.copy_(w_new.to(exp.down_proj.dtype))
                del h_batch, evals, evecs, m_batch, w_old, w_new
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return {
            "alpha_rel": alpha_rel,
            "gamma": gamma,
            "apply_time_s": round(time.monotonic() - t_u, 2),
            "shared_diag": shared_diag,
            "routed_mean_rel_pert_frob": round(float(np.mean(routed_perts)), 6),
            "routed_experts_skipped_zero_tok": n_skipped,
            "max_variational_res_rel": max_var_res,
        }

    # --- Arm 5a: Direct full-MoE USWS-MLP (alpha_rel=0.05, gamma=0.70)
    log("=== ARM 5a: Joint1b x 4/6 + Direct Full-MoE USWS-MLP (alpha=0.05, gamma=0.70) ===")
    usws_5a_diag = _apply_usws_full_moe(alpha_rel=0.05, gamma=0.70)
    log(
        f"  Applied full-MoE USWS-MLP in {usws_5a_diag['apply_time_s']}s | "
        f"shared_pert={usws_5a_diag['shared_diag']['mean_rel_pert_frob']*100:.2f}%, "
        f"routed_pert={usws_5a_diag['routed_mean_rel_pert_frob']*100:.2f}%"
    )
    wt2_5a = _eval_wt2_pass(wt2["test_chunks"], "arm5a_usws_full_moe_wt2", capture_routers=True, batch_size=int(args.wt2_batch_size))
    rtr_5a = compute_router_profile(
        layer_types=layer_types, ref_top8=ref_wt2["top8"], cand_top8=wt2_5a["top8"], cand_rmargin=wt2_5a["r_margin"]
    )
    pref_5a_cal = _eval_prefix_trajectories(prompts_pkg["cal_prompt_ids"], ref_gen_cal, "arm5a_cal")
    pref_5a_test = _eval_prefix_trajectories(prompts_pkg["test_prompt_ids"], ref_gen_test, "arm5a_test")
    tg_5a = evaluate_tubeguard_trajectories(
        ref_top1=ref_oracle_test,
        cand_top1=pref_5a_test["top1"],
        cand_margin=pref_5a_test["margin"],
        cand_entropy=pref_5a_test["entropy"],
        cal_margin=pref_5a_cal["margin"],
        cal_entropy=pref_5a_cal["entropy"],
        domains=prompts_pkg["test_domains"],
    )
    ppl_5a_delta = wt2_5a["ppl"] - ref_wt2["ppl"]
    arm_summaries["arm5a_joint1b46_usws_full_moe"] = {
        "label": "Joint1b x 4/6 + Direct Full-MoE USWS-MLP (alpha=0.05, gamma=0.70) + TubeGuard",
        "usws_diag": usws_5a_diag,
        "wt2_nll": round(wt2_5a["mean_nll"], 6),
        "wt2_ppl": round(wt2_5a["ppl"], 4),
        "wt2_ppl_delta_vs_arm4": round(wt2_5a["ppl"] - arm_summaries["arm4_joint1b_46"]["wt2_ppl"], 4),
        "wt2_pct_degradation_recovered": round((1.0 - ppl_5a_delta / plain_ppl_delta) * 100.0, 2) if (plain_ppl_delta and plain_ppl_delta > 1e-9) else None,
        "wt2_top1_match_vs_bf16": round(float(np.mean(wt2_5a["out_top1"] == ref_wt2["out_top1"])), 6),
        "router_profile": rtr_5a,
        "tubeguard_64tok": tg_5a,
    }
    del wt2_5a, pref_5a_cal, pref_5a_test
    # Free 10.74 GB routed Gram buffer now that Arm 5a is done
    del h_exp_cpu
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # --- Arm 5b: Steelmanned Shared-Expert-Only USWS-MLP (validation-tuned on disjoint WT2 val chunks)
    log("=== ARM 5b: Steelmanned Shared-Expert-Only USWS-MLP (disjoint WT2 val tuning) ===")
    _restore_arm4_down_and_shared()
    val_base = _eval_wt2_pass(wt2["val_chunks"], "arm4_val_base", capture_routers=False, batch_size=int(args.wt2_batch_size))
    val_grid = [(0.01, 0.95), (0.05, 0.90), (0.05, 0.70)]
    val_sweep_rows: List[Dict[str, Any]] = []
    best_cfg = val_grid[0]
    best_val_ppl = float("inf")
    for a_rel, gam in val_grid:
        d_s = _apply_usws_shared(a_rel, gam, mode="wt_nrem")
        v_pass = _eval_wt2_pass(wt2["val_chunks"], f"arm5b_val_a{a_rel}_g{gam}", capture_routers=False, batch_size=int(args.wt2_batch_size))
        row = {
            "alpha_rel": a_rel,
            "gamma": gam,
            "val_ppl": round(v_pass["ppl"], 4),
            "val_ppl_delta_vs_arm4": round(v_pass["ppl"] - val_base["ppl"], 4),
            **d_s,
        }
        val_sweep_rows.append(row)
        if v_pass["ppl"] < best_val_ppl:
            best_val_ppl = v_pass["ppl"]
            best_cfg = (a_rel, gam)

    sel_alpha, sel_gamma = best_cfg
    log(f"  Selected shared-only USWS config on disjoint WT2-val: alpha_rel={sel_alpha}, gamma={sel_gamma} (val_ppl={best_val_ppl:.4f} vs arm4 {val_base['ppl']:.4f})")
    usws_5b_diag = _apply_usws_shared(sel_alpha, sel_gamma, mode="wt_nrem")
    wt2_5b = _eval_wt2_pass(wt2["test_chunks"], "arm5b_usws_shared_wt2", capture_routers=True, batch_size=int(args.wt2_batch_size))
    rtr_5b = compute_router_profile(
        layer_types=layer_types, ref_top8=ref_wt2["top8"], cand_top8=wt2_5b["top8"], cand_rmargin=wt2_5b["r_margin"]
    )
    pref_5b_cal = _eval_prefix_trajectories(prompts_pkg["cal_prompt_ids"], ref_gen_cal, "arm5b_cal")
    pref_5b_test = _eval_prefix_trajectories(prompts_pkg["test_prompt_ids"], ref_gen_test, "arm5b_test")
    tg_5b = evaluate_tubeguard_trajectories(
        ref_top1=ref_oracle_test,
        cand_top1=pref_5b_test["top1"],
        cand_margin=pref_5b_test["margin"],
        cand_entropy=pref_5b_test["entropy"],
        cal_margin=pref_5b_cal["margin"],
        cal_entropy=pref_5b_cal["entropy"],
        domains=prompts_pkg["test_domains"],
    )
    ppl_5b_delta = wt2_5b["ppl"] - ref_wt2["ppl"]
    arm_summaries["arm5b_joint1b46_usws_shared_only"] = {
        "label": f"Joint1b x 4/6 + Steelmanned Shared-Expert USWS-MLP (alpha={sel_alpha}, gamma={sel_gamma}) + TubeGuard",
        "selected_alpha_rel": sel_alpha,
        "selected_gamma": sel_gamma,
        "val_base_ppl": round(val_base["ppl"], 4),
        "val_sweep": val_sweep_rows,
        "usws_diag": usws_5b_diag,
        "wt2_nll": round(wt2_5b["mean_nll"], 6),
        "wt2_ppl": round(wt2_5b["ppl"], 4),
        "wt2_ppl_delta_vs_arm4": round(wt2_5b["ppl"] - arm_summaries["arm4_joint1b_46"]["wt2_ppl"], 4),
        "wt2_pct_degradation_recovered": round((1.0 - ppl_5b_delta / plain_ppl_delta) * 100.0, 2) if (plain_ppl_delta and plain_ppl_delta > 1e-9) else None,
        "wt2_top1_match_vs_bf16": round(float(np.mean(wt2_5b["out_top1"] == ref_wt2["out_top1"])), 6),
        "router_profile": rtr_5b,
        "tubeguard_64tok": tg_5b,
    }
    del wt2_5b, pref_5b_cal, pref_5b_test

    # --- Arm 5_null: Frobenius-norm-matched Haar RandSpecNull on shared_expert.down_proj
    log("=== ARM 5_null: Frobenius-Matched Haar RandSpecNull Control on Shared Expert ===")
    null_diag = _apply_usws_shared(sel_alpha, sel_gamma, mode="rand_spec_null", null_seed=20261214)
    wt2_null = _eval_wt2_pass(wt2["test_chunks"], "arm5_null_wt2", capture_routers=False, batch_size=int(args.wt2_batch_size))
    arm_summaries["arm5_rand_spec_null_shared"] = {
        "label": f"Joint1b x 4/6 + Frobenius-Matched Haar RandSpecNull (alpha={sel_alpha}, gamma={sel_gamma})",
        "null_diag": null_diag,
        "wt2_nll": round(wt2_null["mean_nll"], 6),
        "wt2_ppl": round(wt2_null["ppl"], 4),
        "wt2_ppl_delta_vs_arm4": round(wt2_null["ppl"] - arm_summaries["arm4_joint1b_46"]["wt2_ppl"], 4),
    }

    # =======================================================================
    # Holm-Bonferroni Adjustment & Preregistered Scientific Decision Gates
    # =======================================================================
    a2 = arm_summaries["arm2_adaptive_46"]
    a3 = arm_summaries["arm3_mcfwht16_nvfp4"]
    a4 = arm_summaries["arm4_joint1b_46"]
    a5a = arm_summaries["arm5a_joint1b46_usws_full_moe"]
    a5b = arm_summaries["arm5b_joint1b46_usws_shared_only"]
    a5n = arm_summaries["arm5_rand_spec_null_shared"]

    # Collect all planned TubeGuard vs Random-null worst-case 5-seed McNemar p-values for Holm correction
    planned_pvals: Dict[str, float] = {
        "arm4_tg10_matched_vs_rand5": float(a4["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm4_tg5_matched_vs_rand5": float(a4["tubeguard_64tok"]["matched_budget"]["5pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm4_tg10_oos_vs_rand5": float(a4["tubeguard_64tok"]["oos_calibrated"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm4_tg5_oos_vs_rand5": float(a4["tubeguard_64tok"]["oos_calibrated"]["5pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm4_tg10_matched_vs_entropy": float(a4["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_entropy_p"]),
        "arm5a_tg10_matched_vs_rand5": float(a5a["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm5b_tg10_matched_vs_rand5": float(a5b["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm1_tg10_matched_vs_rand5": float(arm_summaries["arm1_plain_nvfp4"]["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm2_tg10_matched_vs_rand5": float(a2["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
        "arm3_tg10_matched_vs_rand5": float(a3["tubeguard_64tok"]["matched_budget"]["10pct"]["mcnemar_tg_vs_random_max_p"]),
    }
    holm_adj = holm_bonferroni(planned_pvals)

    # Gate 1: Quantizer dominance on PPL AND MoE router flip rate
    g1_ppl_beats_46 = a4["wt2_ppl"] < a2["wt2_ppl"]
    g1_ppl_beats_mc = a4["wt2_ppl"] < a3["wt2_ppl"]
    g1_rtr_beats_46 = a4["router_profile"]["router_any_flip_rate"] < a2["router_profile"]["router_any_flip_rate"]
    g1_rtr_beats_mc = a4["router_profile"]["router_any_flip_rate"] < a3["router_profile"]["router_any_flip_rate"]
    gate1_pass = bool(g1_ppl_beats_46 and g1_ppl_beats_mc and g1_rtr_beats_46 and g1_rtr_beats_mc)

    # Gate 2: TubeGuard 10% survival beats 5-seed Random-10% null by >= +15 pp (Holm p < 1e-4) & AUROC >= 0.85
    tg4_auroc = float(a4["tubeguard_64tok"]["auroc_margin"]["auroc"])
    tg4_delta10 = float(a4["tubeguard_64tok"]["matched_budget"]["10pct"]["delta_tg_minus_random_pp"])
    tg4_holm_p10 = float(holm_adj["arm4_tg10_matched_vs_rand5"])
    gate2_pass = bool(tg4_auroc >= 0.85 and tg4_delta10 >= 15.0 and tg4_holm_p10 < 1e-4)

    # Gate 3: Honest destructive-interference verdict on USWS-MLP stacked on MoE
    a5a_non_degrading = (
        a5a["wt2_ppl"] <= a4["wt2_ppl"]
        and a5a["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"]
        >= a4["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"]
    )
    a5b_non_degrading = (
        a5b["wt2_ppl"] <= a4["wt2_ppl"]
        and a5b["wt2_ppl"] <= a5n["wt2_ppl"]
        and a5b["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"]
        >= a4["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"]
    )
    if a5a_non_degrading:
        gate3_verdict = "PROMOTE_FULL_MOE"
    elif a5b_non_degrading:
        gate3_verdict = "PROMOTE_SHARED_EXPERT_ONLY_FULL_MOE_DESTRUCTIVE"
    else:
        gate3_verdict = "DESTRUCTIVE_INTERFERENCE_ON_MOE"

    gates = {
        "gate_quant_dominance": {
            "pass": gate1_pass,
            "ppl_joint1b46_lt_adaptive46": g1_ppl_beats_46,
            "ppl_joint1b46_lt_mcfwht16": g1_ppl_beats_mc,
            "router_flip_joint1b46_lt_adaptive46": g1_rtr_beats_46,
            "router_flip_joint1b46_lt_mcfwht16": g1_rtr_beats_mc,
            "arm4_ppl": a4["wt2_ppl"],
            "arm2_ppl": a2["wt2_ppl"],
            "arm3_ppl": a3["wt2_ppl"],
            "arm4_router_flip": a4["router_profile"]["router_any_flip_rate"],
            "arm2_router_flip": a2["router_profile"]["router_any_flip_rate"],
            "arm3_router_flip": a3["router_profile"]["router_any_flip_rate"],
        },
        "gate_tubeguard_survival": {
            "pass": gate2_pass,
            "arm4_margin_auroc": tg4_auroc,
            "arm4_tg10_delta_vs_rand5_pp": tg4_delta10,
            "arm4_tg10_holm_p": tg4_holm_p10,
            "arm4_tg10_oos_delta_vs_rand5_pp": a4["tubeguard_64tok"]["oos_calibrated"]["10pct"]["delta_tg_minus_random_pp"],
            "arm4_tg10_oos_holm_p": float(holm_adj["arm4_tg10_oos_vs_rand5"]),
            "arm4_tg5_delta_vs_rand5_pp": a4["tubeguard_64tok"]["matched_budget"]["5pct"]["delta_tg_minus_random_pp"],
            "arm4_tg5_holm_p": float(holm_adj["arm4_tg5_matched_vs_rand5"]),
        },
        "gate_usws_moe_braid": {
            "verdict": gate3_verdict,
            "full_moe_non_degrading": bool(a5a_non_degrading),
            "shared_only_non_degrading": bool(a5b_non_degrading),
            "arm5a_ppl_delta_vs_arm4": a5a["wt2_ppl_delta_vs_arm4"],
            "arm5b_ppl_delta_vs_arm4": a5b["wt2_ppl_delta_vs_arm4"],
            "arm5_null_ppl_delta_vs_arm4": a5n["wt2_ppl_delta_vs_arm4"],
            "arm5a_tg10_survival": a5a["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"],
            "arm5b_tg10_survival": a5b["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"],
            "arm4_tg10_survival": a4["tubeguard_64tok"]["matched_budget"]["10pct"]["tubeguard_survival"],
        },
        "holm_bonferroni_planned_pvals": planned_pvals,
        "holm_bonferroni_adjusted_pvals": holm_adj,
    }

    nvml_final = nvml.stop()
    wall_total = elapsed_s()

    final_receipt: Dict[str, Any] = {
        "schema_version": "qwen4_35b_joint1b46_stack_v1",
        "timestamp_utc": utc_now_iso(),
        "model_id": args.model_id,
        "architecture": {
            "n_layers": n_layers,
            "n_gdn_layers": n_gdn,
            "n_qsa_layers": n_qsa,
            "num_experts": num_experts,
            "top_k": top_k,
            "hidden_size": d_model,
            "moe_intermediate_size": d_ff_moe,
            "shared_expert_intermediate_size": d_ff_shared,
            "quantized_expert_params": total_quant_params,
            "routers_kept_bf16": True,
            "router_bf16_mb": round(router_param_total * 2 / 1e6, 3),
        },
        "datasets": {
            "wikitext2_test_tokens": wt2["test_tokens"],
            "wikitext2_cal_tokens": wt2["cal_tokens"],
            "wikitext2_val_tokens": wt2["val_tokens"],
            "wikitext2_seq_len": wt2["seq_len"],
            "wikitext2_test_sha256": wt2["test_sha256"],
            "wikitext2_cal_sha256": wt2["cal_sha256"],
            "wikitext2_val_sha256": wt2["val_sha256"],
            "prompts_test_count": n_test_p,
            "prompts_cal_count": n_cal_p,
            "prompts_horizon_tokens": horizon,
            "prompts_test_sha256": prompts_pkg["test_prompts_sha256"],
            "prompts_cal_sha256": prompts_pkg["cal_prompts_sha256"],
            "prompts_test_domain_counts": {
                d: prompts_pkg["test_domains"].count(d) for d in sorted(set(prompts_pkg["test_domains"]))
            },
        },
        "cpu_selftest": selftest_res,
        "usws_calibration_grams": cal_gram_stats,
        "arms": arm_summaries,
        "gates": gates,
        "nvml_telemetry": nvml_final,
        "wall_seconds_total": wall_total,
    }

    _flush("qwen4_35b_joint1b46_stack_receipt.json", final_receipt)
    log(
        f"COMPLETE in {wall_total:.1f}s | "
        f"Gate1(QuantDom)={gate1_pass} | Gate2(TubeGuard)={gate2_pass} | "
        f"Gate3(USWS-MoE)={gate3_verdict} | "
        f"NVML avg={nvml_final.get('nvml_avg_power_w')}W peak={nvml_final.get('nvml_peak_power_w')}W "
        f"E={nvml_final.get('energy_wh_run')}Wh ({nvml_final.get('energy_j_per_tok')} J/tok)"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen4-35B-A3B 6-arm Joint1b x 4/6 + USWS-MLP + TubeGuard benchmark")
    p.add_argument("--cpu-selftest", action="store_true", help="Run pure CPU self-test and exit")
    p.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", default="/var/tmp/qwen4_joint1b46_out")
    p.add_argument("--bucket-dir", default="")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--n-wt2-test-chunks", type=int, default=64)
    p.add_argument("--n-wt2-cal-chunks", type=int, default=32)
    p.add_argument("--n-wt2-val-chunks", type=int, default=16)
    p.add_argument("--wt2-batch-size", type=int, default=4)
    p.add_argument("--n-gsm8k-test", type=int, default=48)
    p.add_argument("--n-arc-test", type=int, default=40)
    p.add_argument("--n-mbpp-test", type=int, default=40)
    p.add_argument("--n-gsm8k-cal", type=int, default=12)
    p.add_argument("--n-arc-cal", type=int, default=10)
    p.add_argument("--n-mbpp-cal", type=int, default=10)
    p.add_argument("--gen-horizon", type=int, default=64)
    p.add_argument("--gen-batch-size", type=int, default=8)
    p.add_argument("--quant-expert-chunk", type=int, default=32)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.cpu_selftest:
        run_cpu_selftest()
        return 0
    run_gpu_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
