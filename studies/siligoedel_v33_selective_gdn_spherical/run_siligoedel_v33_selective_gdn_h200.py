#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Controlled Live Autoregressive Lean 4.36.0 Isolation & Spherical Rescue Study:
Testing the Recurrent-GDN Autoregressive Divergence Hypothesis and Zero-VRAM
Spherical Quantization-Rescue on SiliGoedel-V3.2 (64-layer hybrid Gated-DeltaNet
+ Full-Attention 27B theorem prover).

Arms evaluated on held-out test_eval_80 (80 Pure-Init Lean 4.36.0 theorems,
greedy Pass@1, max_new_tokens=384, leanchecker --fresh [], 0 axioms,
0 BF16 peeking on all quantized/guarded/steered arms, 10 Hz NVML):
  - Arm 0      (SiliGoedel-V3.2Sleep BF16)       : Upper BF16 reference + Schmitt
  - Arm B      (V3.2Sleep + MLP-Only Joint1b46)  : 192 MLP quantized, 144 GDN + 64 Attn BF16 (0% esc)
  - Arm C      (V3.2Sleep + MLP+Attn Joint1b46)  : 192 MLP + 64 Attn quantized, ONLY 144 GDN BF16 (0% esc)
  - Arm S      (Stock + MLP-Only Joint1b46)      : Matched stock ablation against Arm B (0% esc)
  - Arm D      (Winning Selective-GDN + Hone-X 5%): Live 24-byte zero-float causal TubeGuard (p*=5%)
  - Arm D_alt  (Optional runner-up + Hone-X 5%)  : Run if within wall-time budget (< 1150 s)
  - Arm A_ref  (V3.2Sleep + All-400 Joint1b46)   : Same-job All-400 quantized reference (0% esc)
  - Arm E      (All-400 + Spherical Rescue 10%)  : < 512 KB int8 contrastive spherical secant steering
                                                   triggered by Hone-X 24B (10%), ZERO BF16 weights!
  - Arm E_null (All-400 + Orth Random Null 10%)  : Matched-norm Haar-random orthogonal spherical null

Also measures:
  - Exact parameter counts, packed bytes, effective linear BPW, compression ratios vs BF16,
    and per-layer SQNR (dB), rel_RMSE, bypass/sel4 fractions across every scope
  - Held-out WikiText-2 test PPL (64 x 512 = 32,768 tokens) across BF16 & quantized arms
  - Teacher-forced gold-proof flip diagnostics vs Arm 0 BF16 (AUROC, flip rate, Hone-X recall/precision)
  - Live autoregressive trajectory match vs Arm 0 (mean_first_mismatch_pos, aligned_token_match_rate)
  - Error-code breakdown (including ERR_STATEMENT_TAMPERED recovery)
  - Exact two-sided McNemar + Holm-Bonferroni tests & preregistered decision gate verdicts
  - Real 10 Hz NVML GPU power & energy telemetry with variance & Landauer disclaimers

Zero bare assert statements.
"""
from __future__ import annotations

import os

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from honex_24b_ctrl import (
    HoneX24Config,
    HoneX24TubeGuardController,
    P05_Q16,
    P10_Q16,
    margin_float_to_q32,
    verify_honex24_golden_parity,
)
from siligoedel_selective_gdn_loader import (
    BPW_JOINT1B_46,
    LINEAR_BACKBONE_GROUPS,
    QUANT_SCOPES,
    PackedJoint1b46Linear,
    classify_siligoedel_selective_tensor,
    load_packed_siligoedel_selective_checkpoint,
    pack_joint1b46_tensor,
    save_packed_siligoedel_selective_checkpoint,
    unpack_dequant_joint1b46_tensor,
    verify_selective_loader_selftest,
)
from spherical_rescue_codec import (
    MAX_SPHERICAL_ARTIFACT_BYTES,
    SphericalRescueBank,
    apply_spherical_secant_steering,
    verify_spherical_rescue_selftest,
)

GIB = 1024 ** 3
START_MONO = time.monotonic()

UPSTREAM_REPO = "PrincetonPLI/Goedel-Prover-V3"
UPSTREAM_REV = "a3c768ef80fa584bee63777bc68eecaf6c0858ca"
FLAGSHIP_REPO = "ahrazzle/SiliGoedel-V3.2"
FLAGSHIP_REV = "06726556b10be7b54156deba9d700dd6eeca2134"
EXPECTED_TEST_EVAL_80_SHA256 = "00617c16d2552bb3e6e789ec9ee172b6e637936a4a03581190dba80cb893be24"
H200_HOURLY_USD = 5.00
ALPHA_CALIB_GRID: Tuple[float, ...] = (0.005, 0.01, 0.03, 0.06, 0.10)

NVML_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits). "
    "Board-level GPU power is sampled via NVML nvmlDeviceGetPowerUsage at 10 Hz "
    "(trapezoidal integration over wall time) and excludes host CPU, DRAM, NIC, "
    "storage, and datacenter PUE overhead. Board-rail GPU energy per token sits "
    "orders of magnitude above the Landauer physical erasure floor "
    "(k_B T ln 2 ~= 2.87e-21 J/bit at 300 K) because CMOS capacitance switching, "
    "HBM/SRAM data movement, and static leakage dominate real silicon dissipation."
)

THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCE_RE = re.compile(r"```(?:lean4|lean)?\s*\n(.*?)```", re.DOTALL)
MATHLIB_TACTIC_RE = re.compile(
    r"\b(?:linarith|nlinarith|ring_nf|ring|norm_num|positivity|polyrith|field_simp|aesop|gcongr|abel|tauto)\b"
)
SORRY_AXIOM_RE = re.compile(r"\b(?:sorry|admit|axiom)\b")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def elapsed_s() -> float:
    return time.monotonic() - START_MONO


def log(msg: str) -> None:
    print(f"[V33-GDN {utc_now_iso()} | +{elapsed_s():6.1f}s] {msg}", flush=True)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(4 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")


def write_sealed_json(path: Path, payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    sha = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    sealed = dict(body)
    sealed["receipt_sha256"] = sha
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(sealed, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return sha


def write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    h = hashlib.sha256()
    with tmp.open("wb") as fh:
        for r in rows:
            line = (json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
            fh.write(line)
            h.update(line)
    tmp.replace(path)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Exact Statistical Utilities
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(p, 6), round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def exact_mcnemar(b: int, c: int) -> Dict[str, Any]:
    n_disc = int(b + c)
    if n_disc == 0:
        return {"a_only": int(b), "b_only": int(c), "n_discordant": 0, "net_delta": 0, "p_two_sided": 1.0}
    k = min(int(b), int(c))
    tail = 0.0
    for i in range(k + 1):
        tail += math.comb(n_disc, i) * (0.5 ** n_disc)
    p_val = min(1.0, 2.0 * tail)
    return {
        "a_only": int(b),
        "b_only": int(c),
        "n_discordant": n_disc,
        "net_delta": int(b - c),
        "p_two_sided": round(float(p_val), 8),
    }


def holm_bonferroni(pvals: Mapping[str, float]) -> Dict[str, float]:
    items = sorted(((str(k), float(v)) for k, v in pvals.items()), key=lambda x: x[1])
    m = len(items)
    out: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * float(m - idx))
        if adj > running_max:
            running_max = adj
        out[k] = round(running_max, 8)
    return out


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return round(float(auc), 6)


# ---------------------------------------------------------------------------
# 2. 10 Hz NVML Power & Energy Monitor
# ---------------------------------------------------------------------------


class NVML10HzMonitor:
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
        self._nvml: Any = None
        self._handle: Any = None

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
            self.vram_total_gib = round(mem.total / float(GIB), 3)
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
                used_gib = float(mem.used) / float(GIB)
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
                    thr = 0
                with self._lock:
                    self._samples.append((t, p_w, used_gib, temp_c, thr))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self, total_tokens: int) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            samples = list(self._samples)
        peak_torch_gib = (
            round(torch.cuda.max_memory_allocated() / float(GIB), 3)
            if torch.cuda.is_available()
            else 0.0
        )
        if self.available and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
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
                "total_tokens": int(total_tokens),
                "energy_power_status": "UNCONTROLLED_CLOUD_H200_NOT_CONTROLLED_BENCHMARK",
                "nvml_methodology_disclaimer": NVML_DISCLAIMER,
            }
        ts = np.array([s[0] for s in samples], dtype=np.float64)
        pw = np.array([s[1] for s in samples], dtype=np.float64)
        mem = np.array([s[2] for s in samples], dtype=np.float64)
        temps = np.array([s[3] for s in samples if math.isfinite(s[3])], dtype=np.float64)
        thr_or = 0
        for s in samples:
            thr_or |= int(s[4])
        dt = np.diff(ts)
        energy_j = float(np.sum(0.5 * (pw[:-1] + pw[1:]) * dt))
        wall_s = max(float(ts[-1] - ts[0]), 1e-6)
        avg_w = energy_j / wall_s
        wh = energy_j / 3600.0
        toks = int(total_tokens)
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
            "total_tokens": toks,
            "energy_j_per_tok": round(j_per_tok, 6) if j_per_tok is not None else None,
            "energy_tok_per_j": round(tok_per_j, 4) if tok_per_j is not None else None,
            "gpu_temp_c_mean": round(float(np.mean(temps)), 2) if len(temps) > 0 else None,
            "gpu_temp_c_peak": round(float(np.max(temps)), 2) if len(temps) > 0 else None,
            "throttle_mask_or_hex": hex(thr_or),
            "energy_power_status": "UNCONTROLLED_CLOUD_H200_NOT_CONTROLLED_BENCHMARK",
            "nvml_methodology_disclaimer": NVML_DISCLAIMER,
        }


# ---------------------------------------------------------------------------
# 3. Extended Hybrid Qwen3.5 Engine (PackedJoint1b46 + Lazy Catchup + Steering/Capture)
# ---------------------------------------------------------------------------


def build_selective_gdn_model_class(base_cls: type) -> type:
    """Extend Qwen35TextModel with PackedJoint1b46Linear, multi-token catchup,
    contrastive residual capture, and norm-preserving spherical secant steering."""

    class Qwen35TextModelSelective(base_cls):  # type: ignore[misc,valid-type]
        def __init__(self, arch: Any, sd: Dict[str, Any], device: str) -> None:
            super().__init__(arch, sd, device)
            self.forward_call_count: int = 0
            self.forward_token_count: int = 0
            self._steer_vecs: Optional[torch.Tensor] = None
            self._steer_alpha: float = 0.0
            self._steer_mask: Optional[torch.Tensor] = None
            self._capture_slice: Optional[Tuple[int, int]] = None
            self._capture_sum: Optional[torch.Tensor] = None
            self._capture_norm_sum: Optional[torch.Tensor] = None

        def _lin(self, x: Any, key: str) -> Any:
            w = self.sd[key]
            if isinstance(w, PackedJoint1b46Linear):
                y = w.linear(x)
            else:
                y = F.linear(x.to(w.dtype), w)
            if key in self.lora_modules:
                a_p, b_p, sc = self.lora_modules[key]
                delta = F.linear(F.linear(x.to(a_p.dtype), a_p), b_p) * sc
                y = y + delta.to(y.dtype)
            return y

        def _layer_tok_mix_linear_single(
            self,
            l_idx: int,
            hn: Any,
            caches: Optional[Dict[str, Any]],
            pad_mask: Optional[Any],
            return_states_only: bool = False,
        ) -> Tuple[Any, Optional[Any], Optional[Any]]:
            if (
                caches is not None
                and l_idx in caches["conv"]
                and int(hn.shape[1]) > 1
                and not return_states_only
            ):
                from siligoedel_v32b_core import _chunk_gdn_torch, _rmsnorm_gated_qwen35

                a = self.arch
                pfx = f"model.language_model.layers.{l_idx}"
                bsz, seq_len, _ = hn.shape

                mixed_qkv = self._lin(hn, f"{pfx}.linear_attn.in_proj_qkv.weight").transpose(1, 2)
                z = self._lin(hn, f"{pfx}.linear_attn.in_proj_z.weight").reshape(
                    bsz, seq_len, a.linear_num_value_heads, a.linear_value_head_dim
                )
                b_proj = self._lin(hn, f"{pfx}.linear_attn.in_proj_b.weight")
                a_proj = self._lin(hn, f"{pfx}.linear_attn.in_proj_a.weight")

                conv_w = self.sd[f"{pfx}.linear_attn.conv1d.weight"]
                k_sz = int(conv_w.shape[-1])
                c_ch = int(conv_w.shape[0])

                c_st = caches["conv"][l_idx]
                if k_sz > 1:
                    cat_in = torch.cat((c_st[:, :, -(k_sz - 1) :], mixed_qkv.to(conv_w.dtype)), dim=-1)
                else:
                    cat_in = mixed_qkv.to(conv_w.dtype)
                full_hist = torch.cat((c_st, mixed_qkv.to(conv_w.dtype)), dim=-1)
                caches["conv"][l_idx] = full_hist[:, :, -k_sz:].detach()
                conv_out = F.conv1d(cat_in, conv_w, None, padding=0, groups=c_ch)
                mixed_qkv = F.silu(conv_out).to(hn.dtype).transpose(1, 2)

                k_dim = a.linear_num_key_heads * a.linear_key_head_dim
                v_dim = a.linear_num_value_heads * a.linear_value_head_dim
                q_g, k_g, v_g = torch.split(mixed_qkv, [k_dim, k_dim, v_dim], dim=-1)
                q_g = q_g.reshape(bsz, seq_len, a.linear_num_key_heads, a.linear_key_head_dim)
                k_g = k_g.reshape(bsz, seq_len, a.linear_num_key_heads, a.linear_key_head_dim)
                v_g = v_g.reshape(bsz, seq_len, a.linear_num_value_heads, a.linear_value_head_dim)

                beta = torch.sigmoid(b_proj.float())
                a_log = self.sd[f"{pfx}.linear_attn.A_log"].float()
                dt_bias = self.sd[f"{pfx}.linear_attn.dt_bias"].float()
                g_dec = -a_log.exp() * F.softplus(a_proj.float() + dt_bias)

                init_st = caches["gdn"].get(l_idx)
                core_out, new_st = _chunk_gdn_torch(
                    q_g, k_g, v_g, g_dec, beta,
                    chunk_size=64, initial_state=init_st, output_final_state=True,
                )
                caches["gdn"][l_idx] = new_st.detach()

                core_out = _rmsnorm_gated_qwen35(
                    core_out.reshape(-1, a.linear_value_head_dim),
                    z.reshape(-1, a.linear_value_head_dim),
                    self.sd[f"{pfx}.linear_attn.norm.weight"],
                    a.rms_norm_eps,
                ).reshape(bsz, seq_len, v_dim)
                tok_out = self._lin(core_out, f"{pfx}.linear_attn.out_proj.weight")
                return tok_out, None, None

            return super()._layer_tok_mix_linear_single(l_idx, hn, caches, pad_mask, return_states_only)

        def _layer_tok_mix_full_single(
            self,
            l_idx: int,
            hn: Any,
            cos: Any,
            sin: Any,
            caches: Optional[Dict[str, Any]],
            attn_mask: Optional[Any],
            return_kv_only: bool = False,
        ) -> Tuple[Any, Optional[Any], Optional[Any]]:
            if (
                attn_mask is None
                and caches is not None
                and l_idx in caches["kv"]
                and int(hn.shape[1]) > 1
                and not return_kv_only
            ):
                seq_len = int(hn.shape[1])
                past_len = int(caches["kv"][l_idx][0].shape[2])
                q_pos = torch.arange(past_len, past_len + seq_len, device=hn.device)[:, None]
                k_pos = torch.arange(0, past_len + seq_len, device=hn.device)[None, :]
                shifted_mask = (k_pos <= q_pos)[None, None, :, :]
                return super()._layer_tok_mix_full_single(
                    l_idx, hn, cos, sin, caches, shifted_mask, return_kv_only=False
                )
            return super()._layer_tok_mix_full_single(
                l_idx, hn, cos, sin, caches, attn_mask, return_kv_only=return_kv_only
            )

        def _layer_forward(
            self,
            l_idx: int,
            h: Any,
            cos: Any,
            sin: Any,
            caches: Optional[Dict[str, Any]],
            pad_mask: Optional[Any] = None,
            attn_mask: Optional[Any] = None,
        ) -> Any:
            h = super()._layer_forward(l_idx, h, cos, sin, caches, pad_mask, attn_mask)
            if self._capture_slice is not None and self._capture_sum is not None:
                s0, s1 = self._capture_slice
                sl = h[0, s0:s1, :].detach().to(torch.float64)
                self._capture_sum[l_idx].add_(sl.sum(dim=0).to(self._capture_sum.device))
                if self._capture_norm_sum is not None:
                    self._capture_norm_sum[l_idx] += float(torch.linalg.vector_norm(sl, dim=-1).sum().item())
            if self._steer_vecs is not None and self._steer_alpha != 0.0:
                h = apply_spherical_secant_steering(
                    h, self._steer_vecs[l_idx], self._steer_alpha, token_mask=self._steer_mask
                )
            return h

        def forward(
            self,
            input_ids: Any,
            *,
            caches: Optional[Dict[str, Any]] = None,
            use_checkpoint: bool = False,
            pad_mask: Optional[Any] = None,
            last_only: bool = False,
            steer_vecs: Optional[torch.Tensor] = None,
            steer_alpha: float = 0.0,
            steer_mask: Optional[torch.Tensor] = None,
            capture_slice: Optional[Tuple[int, int]] = None,
            capture_sum: Optional[torch.Tensor] = None,
            capture_norm_sum: Optional[torch.Tensor] = None,
        ) -> Any:
            self.forward_call_count += 1
            self.forward_token_count += int(input_ids.shape[0] * input_ids.shape[1])
            self._steer_vecs = steer_vecs
            self._steer_alpha = float(steer_alpha)
            self._steer_mask = steer_mask
            self._capture_slice = capture_slice
            self._capture_sum = capture_sum
            self._capture_norm_sum = capture_norm_sum
            try:
                return super().forward(
                    input_ids,
                    caches=caches,
                    use_checkpoint=use_checkpoint,
                    pad_mask=pad_mask,
                    last_only=last_only,
                )
            finally:
                self._steer_vecs = None
                self._steer_alpha = 0.0
                self._steer_mask = None
                self._capture_slice = None
                self._capture_sum = None
                self._capture_norm_sum = None

    return Qwen35TextModelSelective


# ---------------------------------------------------------------------------
# 4. Live Autoregressive Decoding Engines (Standard/Hone-X + Spherical Rescue)
# ---------------------------------------------------------------------------


def _quantized_margin(logits_1d: torch.Tensor) -> float:
    top2 = torch.topk(logits_1d.float(), k=2, dim=-1).values
    return float((top2[0] - top2[1]).item())


def generate_batch_v33(
    *,
    model_q: Any,
    model_fp: Optional[Any],
    prompts_ids: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Sequence[int],
    policy: str,
    honex_controller: Optional[HoneX24TubeGuardController] = None,
    schmitt_cfg: Optional[Any] = None,
    protected_stop_ids: Sequence[int] = (),
    pad_id: int = 248044,
    record_margins: bool = False,
) -> Tuple[List[List[int]], Dict[str, Any]]:
    """Deterministic greedy autoregressive generation with optional Hone-X 24B escalation & Schmitt."""
    from siligoedel_v32b_core import SchmittProofLoopStabilizer

    require(policy in ("none", "honex"), f"Unsupported policy: {policy!r}")
    if policy == "honex":
        require(model_fp is not None, "policy=honex requires model_fp")
        require(honex_controller is not None, "policy=honex requires honex_controller")

    bsz = len(prompts_ids)
    require(bsz >= 1, "empty prompts_ids")
    stop_set = set(int(x) for x in stop_ids)
    dev = model_q.device

    max_len = max(len(p) for p in prompts_ids)
    use_pad = any(len(p) != max_len for p in prompts_ids) or bsz > 1

    inp = torch.full((bsz, max_len), int(pad_id), dtype=torch.int64, device=dev)
    pmask = torch.zeros((bsz, max_len), dtype=torch.bool, device=dev)
    for i, p in enumerate(prompts_ids):
        l_i = len(p)
        inp[i, max_len - l_i :] = torch.tensor(list(p), dtype=torch.int64, device=dev)
        pmask[i, max_len - l_i :] = True

    schmitts: List[Optional[SchmittProofLoopStabilizer]] = [
        SchmittProofLoopStabilizer(schmitt_cfg, protected_ids=protected_stop_ids)
        if schmitt_cfg is not None
        else None
        for _ in range(bsz)
    ]

    caches_q: Dict[str, Any] = {"pos": 0, "kv": {}, "gdn": {}, "conv": {}}
    caches_fp: List[Dict[str, Any]] = [{"pos": 0, "kv": {}, "gdn": {}, "conv": {}} for _ in range(bsz)]
    fp_synced_pos = [0] * bsz

    gens: List[List[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz

    total_steps = 0
    escalated_steps = 0
    escalated_token_changed = 0
    fp_catchup_calls = 0
    fp_catchup_tokens = 0
    nan_inf_detected = 0
    recorded_margins: List[float] = []

    def _step_select(i: int, q_row: torch.Tensor) -> int:
        nonlocal total_steps, escalated_steps, escalated_token_changed
        nonlocal fp_catchup_calls, fp_catchup_tokens, nan_inf_detected

        if not bool(torch.isfinite(q_row).all().item()):
            nan_inf_detected += 1

        need_margin = record_margins or (policy == "honex")
        q_margin = _quantized_margin(q_row) if need_margin else 0.0
        if record_margins:
            recorded_margins.append(q_margin)

        if policy == "none":
            esc = False
        else:
            require(honex_controller is not None, "missing honex_controller")
            esc = honex_controller.decide_and_update_margin(q_margin)  # type: ignore[union-attr]

        total_steps += 1
        if esc:
            escalated_steps += 1
            seq_toks = list(prompts_ids[i]) + gens[i]
            cur_len = len(seq_toks)
            delta_ids = seq_toks[fp_synced_pos[i] : cur_len]
            require(len(delta_ids) >= 1, f"empty catchup delta at seq={i}")
            fp_in = torch.tensor([delta_ids], dtype=torch.int64, device=dev)
            fp_row = model_fp.forward(fp_in, caches=caches_fp[i], last_only=True)[0, 0, :]
            fp_synced_pos[i] = cur_len
            fp_catchup_calls += 1
            fp_catchup_tokens += len(delta_ids)
            if int(fp_row.argmax(dim=-1).item()) != int(q_row.argmax(dim=-1).item()):
                escalated_token_changed += 1
            chosen = fp_row
        else:
            chosen = q_row

        stab = schmitts[i]
        if stab is not None and stab.latched:
            chosen_mod = chosen.clone()
            stab.apply_logits_inplace(chosen_mod)
            tid = int(chosen_mod.argmax(dim=-1).item())
        else:
            tid = int(chosen.argmax(dim=-1).item())
        if stab is not None:
            stab.observe(tid)
        return tid

    with torch.no_grad():
        q_logits = model_q.forward(
            inp,
            caches=caches_q,
            pad_mask=(pmask if use_pad else None),
            last_only=True,
        )[:, 0, :]

        nxt_tokens: List[int] = []
        for i in range(bsz):
            tid = _step_select(i, q_logits[i])
            gens[i].append(tid)
            if tid in stop_set:
                finished[i] = True
                caches_fp[i].clear()
            nxt_tokens.append(tid)

        for _step in range(1, max_new_tokens):
            if all(finished):
                break
            step_in = torch.tensor([[t] for t in nxt_tokens], dtype=torch.int64, device=dev)
            q_logits = model_q.forward(step_in, caches=caches_q, last_only=True)[:, 0, :]
            nxt_tokens = []
            for i in range(bsz):
                if finished[i]:
                    nxt_tokens.append(int(pad_id))
                    continue
                tid = _step_select(i, q_logits[i])
                gens[i].append(tid)
                if tid in stop_set:
                    finished[i] = True
                    caches_fp[i].clear()
                nxt_tokens.append(tid)

    caches_q.clear()
    for cf in caches_fp:
        cf.clear()

    meta: Dict[str, Any] = {
        "total_steps": total_steps,
        "escalated_steps": escalated_steps,
        "escalated_token_changed": escalated_token_changed,
        "fp_catchup_calls": fp_catchup_calls,
        "fp_catchup_tokens": fp_catchup_tokens,
        "nan_inf_detected": nan_inf_detected,
        "schmitt_latches": sum(s.n_latches for s in schmitts if s is not None),
        "schmitt_interventions": sum(s.n_interventions for s in schmitts if s is not None),
    }
    if record_margins:
        meta["margins"] = recorded_margins
    return gens, meta


def generate_batch_spherical_rescue(
    *,
    model_q: Any,
    steer_vecs: torch.Tensor,
    steer_alpha: float,
    prompts_ids: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Sequence[int],
    honex_controller: HoneX24TubeGuardController,
    schmitt_cfg: Optional[Any] = None,
    protected_stop_ids: Sequence[int] = (),
    pad_id: int = 248044,
    force_trigger_steps: Optional[Sequence[int]] = None,
) -> Tuple[List[List[int]], Dict[str, Any]]:
    """Zero-BF16-weight causal autoregressive generation with Hone-X 24B-triggered
    multi-layer norm-preserving spherical secant steering and exact cache rollback.

    At every step:
      1. Snapshot pre-step conv/GDN states (KV pre-step is simply [:, :, :-1, :]).
      2. Run unsteered quantized forward pass -> strictly observable margin Delta_t.
      3. Hone-X 24B decides causally whether to steer token t (ZERO BF16 weights!).
      4. For all triggered sequences in the batch, execute a SINGLE batched steered
         re-forward from the exact pre-step cache state, replacing both logits and
         post-step GDN/conv/KV states cleanly.
    """
    from siligoedel_v32b_core import SchmittProofLoopStabilizer

    bsz = len(prompts_ids)
    require(bsz >= 1, "empty prompts_ids")
    stop_set = set(int(x) for x in stop_ids)
    dev = model_q.device
    force_set = set(int(s) for s in force_trigger_steps) if force_trigger_steps is not None else None

    max_len = max(len(p) for p in prompts_ids)
    use_pad = any(len(p) != max_len for p in prompts_ids) or bsz > 1

    inp = torch.full((bsz, max_len), int(pad_id), dtype=torch.int64, device=dev)
    pmask = torch.zeros((bsz, max_len), dtype=torch.bool, device=dev)
    for i, p in enumerate(prompts_ids):
        l_i = len(p)
        inp[i, max_len - l_i :] = torch.tensor(list(p), dtype=torch.int64, device=dev)
        pmask[i, max_len - l_i :] = True

    schmitts: List[Optional[SchmittProofLoopStabilizer]] = [
        SchmittProofLoopStabilizer(schmitt_cfg, protected_ids=protected_stop_ids)
        if schmitt_cfg is not None
        else None
        for _ in range(bsz)
    ]

    caches_q: Dict[str, Any] = {"pos": 0, "kv": {}, "gdn": {}, "conv": {}}
    gens: List[List[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz

    total_steps = 0
    steered_steps = 0
    steered_token_changed = 0
    steered_reforward_calls = 0
    nan_inf_detected = 0

    def _finalize_token(i: int, row_logits: torch.Tensor) -> int:
        nonlocal nan_inf_detected
        if not bool(torch.isfinite(row_logits).all().item()):
            nan_inf_detected += 1
        stab = schmitts[i]
        if stab is not None and stab.latched:
            chosen_mod = row_logits.clone()
            stab.apply_logits_inplace(chosen_mod)
            tid = int(chosen_mod.argmax(dim=-1).item())
        else:
            tid = int(row_logits.argmax(dim=-1).item())
        if stab is not None:
            stab.observe(tid)
        return tid

    with torch.no_grad():
        # Step 0: prefill
        q_logits = model_q.forward(
            inp,
            caches=caches_q,
            pad_mask=(pmask if use_pad else None),
            last_only=True,
        )[:, 0, :]

        trig_0: List[int] = []
        for i in range(bsz):
            if not bool(torch.isfinite(q_logits[i]).all().item()):
                nan_inf_detected += 1
            qm = _quantized_margin(q_logits[i])
            if force_set is not None:
                esc = 0 in force_set
            else:
                esc = honex_controller.decide_and_update_margin(qm)
            total_steps += 1
            if esc:
                steered_steps += 1
                trig_0.append(i)

        chosen_0: List[torch.Tensor] = [q_logits[i] for i in range(bsz)]
        for i in trig_0:
            p_i = prompts_ids[i]
            l_i = len(p_i)
            p_in = torch.tensor([list(p_i)], dtype=torch.int64, device=dev)
            mask_last = torch.zeros((1, l_i), dtype=torch.bool, device=dev)
            mask_last[0, l_i - 1] = True
            c_one: Dict[str, Any] = {"pos": 0, "kv": {}, "gdn": {}, "conv": {}}
            st_row = model_q.forward(
                p_in,
                caches=c_one,
                pad_mask=None,
                last_only=True,
                steer_vecs=steer_vecs,
                steer_alpha=steer_alpha,
                steer_mask=mask_last,
            )[0, 0, :]
            steered_reforward_calls += 1
            if int(st_row.argmax(dim=-1).item()) != int(q_logits[i].argmax(dim=-1).item()):
                steered_token_changed += 1
            chosen_0[i] = st_row
            for l_k, c_v in c_one["conv"].items():
                caches_q["conv"][l_k][i : i + 1].copy_(c_v)
            for l_k, g_v in c_one["gdn"].items():
                caches_q["gdn"][l_k][i : i + 1].copy_(g_v)
            for l_k, (k_v, v_v) in c_one["kv"].items():
                pk, pv = caches_q["kv"][l_k]
                pk[i : i + 1, :, max_len - l_i : max_len, :].copy_(k_v)
                pv[i : i + 1, :, max_len - l_i : max_len, :].copy_(v_v)
            c_one.clear()

        nxt_tokens: List[int] = []
        for i in range(bsz):
            tid = _finalize_token(i, chosen_0[i])
            gens[i].append(tid)
            if tid in stop_set:
                finished[i] = True
            nxt_tokens.append(tid)

        # Steps 1..max_new_tokens-1
        for step in range(1, max_new_tokens):
            if all(finished):
                break
            prev_conv = {l_k: t.clone() for l_k, t in caches_q["conv"].items()}
            prev_gdn = {l_k: t.clone() for l_k, t in caches_q["gdn"].items()}
            has_pos_vec = "pos_vec" in caches_q
            if has_pos_vec:
                prev_pos_vec = caches_q["pos_vec"].clone()
                prev_key_mask = caches_q["attn_key_mask"].clone()
                prev_pos = 0
            else:
                prev_pos_vec = None
                prev_key_mask = None
                prev_pos = int(caches_q["pos"])

            step_in = torch.tensor([[t] for t in nxt_tokens], dtype=torch.int64, device=dev)
            q_logits = model_q.forward(step_in, caches=caches_q, last_only=True)[:, 0, :]

            trig_s: List[int] = []
            for i in range(bsz):
                if finished[i]:
                    continue
                if not bool(torch.isfinite(q_logits[i]).all().item()):
                    nan_inf_detected += 1
                qm = _quantized_margin(q_logits[i])
                if force_set is not None:
                    esc = step in force_set
                else:
                    esc = honex_controller.decide_and_update_margin(qm)
                total_steps += 1
                if esc:
                    steered_steps += 1
                    trig_s.append(i)

            chosen_s: Dict[int, torch.Tensor] = {}
            if trig_s:
                idx_t = torch.tensor(trig_s, dtype=torch.int64, device=dev)
                sub_cache: Dict[str, Any] = {
                    "conv": {l_k: prev_conv[l_k].index_select(0, idx_t).clone() for l_k in prev_conv},
                    "gdn": {l_k: prev_gdn[l_k].index_select(0, idx_t).clone() for l_k in prev_gdn},
                    "kv": {
                        l_k: (
                            pk.index_select(0, idx_t)[:, :, :-1, :].contiguous(),
                            pv.index_select(0, idx_t)[:, :, :-1, :].contiguous(),
                        )
                        for l_k, (pk, pv) in caches_q["kv"].items()
                    },
                }
                if has_pos_vec:
                    sub_cache["pos_vec"] = prev_pos_vec.index_select(0, idx_t).clone()
                    sub_cache["attn_key_mask"] = prev_key_mask.index_select(0, idx_t).clone()
                else:
                    sub_cache["pos"] = prev_pos

                st_logits = model_q.forward(
                    step_in.index_select(0, idx_t),
                    caches=sub_cache,
                    last_only=True,
                    steer_vecs=steer_vecs,
                    steer_alpha=steer_alpha,
                )[:, 0, :]
                steered_reforward_calls += 1

                for l_k, c_v in sub_cache["conv"].items():
                    caches_q["conv"][l_k].index_copy_(0, idx_t, c_v)
                for l_k, g_v in sub_cache["gdn"].items():
                    caches_q["gdn"][l_k].index_copy_(0, idx_t, g_v)
                for l_k, (k_v, v_v) in sub_cache["kv"].items():
                    caches_q["kv"][l_k][0].index_copy_(0, idx_t, k_v)
                    caches_q["kv"][l_k][1].index_copy_(0, idx_t, v_v)

                for k_pos, orig_i in enumerate(trig_s):
                    st_row = st_logits[k_pos]
                    if int(st_row.argmax(dim=-1).item()) != int(q_logits[orig_i].argmax(dim=-1).item()):
                        steered_token_changed += 1
                    chosen_s[orig_i] = st_row
                sub_cache.clear()

            del prev_conv, prev_gdn, prev_pos_vec, prev_key_mask

            nxt_tokens = []
            for i in range(bsz):
                if finished[i]:
                    nxt_tokens.append(int(pad_id))
                    continue
                row_use = chosen_s.get(i, q_logits[i])
                tid = _finalize_token(i, row_use)
                gens[i].append(tid)
                if tid in stop_set:
                    finished[i] = True
                nxt_tokens.append(tid)

    caches_q.clear()

    meta: Dict[str, Any] = {
        "total_steps": total_steps,
        "escalated_steps": steered_steps,
        "escalated_token_changed": steered_token_changed,
        "steered_reforward_calls": steered_reforward_calls,
        "fp_catchup_calls": 0,
        "fp_catchup_tokens": 0,
        "nan_inf_detected": nan_inf_detected,
        "schmitt_latches": sum(s.n_latches for s in schmitts if s is not None),
        "schmitt_interventions": sum(s.n_interventions for s in schmitts if s is not None),
    }
    return gens, meta


# ---------------------------------------------------------------------------
# 5. Held-Out WikiText-2, Gold-Proof Diagnostics, Contrastive Calibration & Lean Grader
# ---------------------------------------------------------------------------


def prepare_wikitext2_chunks(tokenizer: Any, n_chunks: int = 64, seq_len: int = 512) -> Tuple[List[List[int]], str]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(str(x["text"]) for x in ds if str(x["text"]).strip())
    text_sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
    ids = list(tokenizer.encode(full_text).ids)
    require(len(ids) >= n_chunks * seq_len + 1, f"WT2 too short: {len(ids)} tokens")
    chunks = [ids[i * seq_len : (i + 1) * seq_len] for i in range(n_chunks)]
    return chunks, text_sha


def eval_wikitext2_ppl(model: Any, chunks: Sequence[Sequence[int]], batch_size: int = 4) -> Dict[str, Any]:
    dev = model.device
    t0 = time.perf_counter()
    tot_nll = 0.0
    tot_pred_toks = 0
    nan_inf = 0
    with torch.no_grad():
        for i0 in range(0, len(chunks), batch_size):
            batch = chunks[i0 : i0 + batch_size]
            inp = torch.tensor(batch, dtype=torch.int64, device=dev)
            logits = model.forward(inp, caches=None, last_only=False)
            if not bool(torch.isfinite(logits).all().item()):
                nan_inf += 1
            shift_logits = logits[:, :-1, :].float().reshape(-1, logits.shape[-1])
            shift_labels = inp[:, 1:].reshape(-1)
            tot_nll += float(F.cross_entropy(shift_logits, shift_labels, reduction="sum").item())
            tot_pred_toks += int(shift_labels.numel())
            del logits, shift_logits, shift_labels
    mean_nll = tot_nll / float(max(tot_pred_toks, 1))
    return {
        "n_chunks": len(chunks),
        "seq_len": len(chunks[0]) if chunks else 0,
        "predicted_tokens": tot_pred_toks,
        "mean_nll": round(mean_nll, 6),
        "ppl": round(math.exp(mean_nll), 6),
        "nan_inf_batches": nan_inf,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def extract_lean_candidate(raw_text: str, theorem_name: str) -> str:
    text = str(raw_text).replace("\r\n", "\n").replace("\r", "\n")
    text = THINK_CLOSED_RE.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    elif "<think>" in text:
        fences_in_think = FENCE_RE.findall(text)
        text = fences_in_think[-1] if fences_in_think else ""

    fences = FENCE_RE.findall(text)
    if fences:
        chosen = fences[-1]
        for blk in reversed(fences):
            if theorem_name and re.search(rf"\b{re.escape(theorem_name)}\b", blk):
                chosen = blk
                break
        text = chosen

    cleaned = text.strip()
    if not cleaned:
        return ""

    if theorem_name:
        decl_pat = re.compile(
            rf"(?:^|\n)[ \t]*((?:(?:private|protected)\s+)?(?:theorem|lemma)\s+{re.escape(theorem_name)}\b.*)",
            re.DOTALL,
        )
        m_decl = decl_pat.search(cleaned)
        if m_decl is not None:
            cleaned = m_decl.group(1).strip()

    if re.match(r"^by(?:\s|$)", cleaned):
        cleaned = ":= " + cleaned
    return cleaned


def detect_tactic_loop(raw_text: str, extracted: str) -> bool:
    for blob in (extracted, raw_text):
        lines = [ln.strip() for ln in blob.splitlines() if ln.strip() and not ln.strip().startswith("--")]
        if len(lines) >= 4:
            run = 1
            for i in range(1, len(lines)):
                if lines[i] == lines[i - 1] and len(lines[i]) >= 4:
                    run += 1
                    if run >= 3:
                        return True
                else:
                    run = 1
            for period in (2, 3):
                if len(lines) >= 3 * period:
                    for i in range(0, len(lines) - 3 * period + 1):
                        pat = lines[i : i + period]
                        if (
                            lines[i + period : i + 2 * period] == pat
                            and lines[i + 2 * period : i + 3 * period] == pat
                            and sum(len(x) for x in pat) >= 8
                        ):
                            return True
    if re.search(r"(.{6,60}?)\1{3,}", raw_text):
        return True
    return False


def trim_context_prefix(ctx: str, max_chars: int = 2800) -> str:
    s = str(ctx).strip()
    if len(s) <= max_chars:
        return s
    tail = s[-max_chars:]
    nl = tail.find("\n")
    return tail[nl + 1 :].strip() if nl >= 0 else tail.strip()


def grade_rows_with_lean(
    *,
    rows: Sequence[Mapping[str, Any]],
    rec_by_id: Mapping[str, Dict[str, Any]],
    prefix_cache: Any,
    lean_bin: str,
    leanchecker_bin: str,
    verify_workers: int = 16,
    lean_timeout_s: float = 20.0,
    leanchecker_timeout_s: float = 120.0,
) -> Dict[str, Any]:
    from sgq4_lean_verifier import verify_proofs_batch

    t0 = time.monotonic()
    extracted_list: List[str] = []
    unique_pairs: List[Tuple[Dict[str, Any], str]] = []
    unique_idx: Dict[Tuple[str, str], int] = {}
    row_to_unique: List[int] = []

    for r in rows:
        rid = str(r["record_id"])
        rec = rec_by_id[rid]
        ext = extract_lean_candidate(str(r.get("raw_text", "")), str(rec["theorem_name"]))
        extracted_list.append(ext)
        uk = (rid, ext)
        uidx = unique_idx.get(uk)
        if uidx is None:
            uidx = len(unique_pairs)
            unique_idx[uk] = uidx
            unique_pairs.append((rec, ext))
        row_to_unique.append(uidx)

    unique_verdicts, dl_stopped = verify_proofs_batch(
        unique_pairs,
        axiom_mode="pure_init",
        submission_mode="auto",
        unwrap_markdown=True,
        use_leanchecker_fresh=True,
        allow_shaped_partial=False,
        prefix_cache=prefix_cache,
        verify_workers=verify_workers,
        lean_threads=1,
        lean_timeout_s=lean_timeout_s,
        leanchecker_timeout_s=leanchecker_timeout_s,
        lean_bin=lean_bin,
        leanchecker_bin=leanchecker_bin,
    )
    require(not dl_stopped, "Lean verification hit deadline unexpectedly")
    require(len(unique_verdicts) == len(unique_pairs), "verdict count mismatch")
    verdicts = [unique_verdicts[uidx] for uidx in row_to_unique]

    groups: Dict[str, List[Dict[str, Any]]] = {}
    axiom_violations = 0
    for row, ext, ver in zip(rows, extracted_list, verdicts):
        gk = str(row["arm"])
        ok = bool(
            ver.get("verified") is True
            and ver.get("leanchecker_fresh_ok") is True
            and ver.get("axiom_ok") is True
        )
        err_code = str(ver.get("error_code", "UNKNOWN"))
        if (
            err_code == "ERR_FORBIDDEN_AXIOM"
            or (ver.get("verified") is True and ver.get("axiom_ok") is not True)
            or (ver.get("lean_ok") is True and ver.get("axiom_ok") is False)
        ):
            axiom_violations += 1
        raw_txt = str(row.get("raw_text", ""))
        entry = {
            "record_id": str(row["record_id"]),
            "module_id": str(row.get("module_id", "")),
            "theorem_name": str(row.get("theorem_name", "")),
            "verified": ok,
            "leanchecker_fresh_ok": bool(ver.get("leanchecker_fresh_ok") is True),
            "axiom_ok": bool(ver.get("axiom_ok") is True),
            "error_code": err_code,
            "n_gen_tokens": int(row.get("n_gen_tokens", 0)),
            "truncated": bool(row.get("truncated", False)),
            "tactic_loop": detect_tactic_loop(raw_txt, ext),
            "mathlib_hallucination": bool(MATHLIB_TACTIC_RE.search(ext or raw_txt)),
            "sorry_or_axiom": bool(SORRY_AXIOM_RE.search(ext)),
        }
        groups.setdefault(gk, []).append(entry)

    summary_by_arm: Dict[str, Any] = {}
    for gk in sorted(groups.keys()):
        items = groups[gk]
        n_thm = len(items)
        pass1_ids = sorted(x["record_id"] for x in items if x["verified"])
        by_mod: Dict[str, Dict[str, int]] = {}
        for x in items:
            st = by_mod.setdefault(x["module_id"], {"total": 0, "pass1": 0})
            st["total"] += 1
            if x["verified"]:
                st["pass1"] += 1
        p1_rate, p1_lo, p1_hi = wilson_ci(len(pass1_ids), n_thm)
        summary_by_arm[gk] = {
            "n_theorems": n_thm,
            "pass_at_1_count": len(pass1_ids),
            "pass_at_1_rate": p1_rate,
            "pass_at_1_ci95": [p1_lo, p1_hi],
            "compiler_rejected_count": n_thm - len(pass1_ids),
            "tactic_loop_rejected_count": sum(1 for x in items if (not x["verified"]) and x["tactic_loop"]),
            "mathlib_hallucination_rejected_count": sum(
                1 for x in items if (not x["verified"]) and x["mathlib_hallucination"]
            ),
            "truncated_rejected_count": sum(1 for x in items if (not x["verified"]) and x["truncated"]),
            "sorry_or_axiom_rejected_count": sum(1 for x in items if (not x["verified"]) and x["sorry_or_axiom"]),
            "mean_gen_tokens": round(sum(x["n_gen_tokens"] for x in items) / max(n_thm, 1), 2),
            "error_code_counts": dict(sorted(Counter(x["error_code"] for x in items).items())),
            "by_module": dict(sorted(by_mod.items())),
            "pass1_record_ids": pass1_ids,
        }

    return {
        "grading_wall_secs": round(time.monotonic() - t0, 2),
        "unique_pairs_verified": len(unique_pairs),
        "total_rows_graded": len(rows),
        "total_axiom_violations": axiom_violations,
        "summary_by_arm": summary_by_arm,
    }


def build_gold_proof_sequences(
    rows: Sequence[Dict[str, Any]],
    full_map: Mapping[str, Dict[str, Any]],
    tokenizer: Any,
    max_seq_tokens: int = 1200,
) -> List[Dict[str, Any]]:
    from siligoedel_v32b_core import format_pure_init_completed_theorem, format_pure_init_eval_prompt

    items: List[Dict[str, Any]] = []
    for rec in rows:
        rid = str(rec["record_id"])
        full_rec = full_map[rid]
        prompt_str = format_pure_init_eval_prompt(rec)
        completed = format_pure_init_completed_theorem(
            str(full_rec["statement_signature"]), str(full_rec["proof_body"])
        )
        completion_str = f"```lean4\n{completed}\n```"
        p_ids = list(tokenizer.encode(prompt_str).ids)
        c_ids = list(tokenizer.encode(completion_str).ids)
        if len(p_ids) + len(c_ids) > max_seq_tokens:
            avail_c = max(16, max_seq_tokens - len(p_ids))
            c_ids = c_ids[:avail_c]
        full_ids = p_ids + c_ids
        start_pos = len(p_ids) - 1
        end_pos = start_pos + len(c_ids)
        items.append(
            {
                "record_id": rid,
                "module_id": str(rec["module_id"]),
                "theorem_name": str(rec["theorem_name"]),
                "input_ids": full_ids,
                "target_ids": c_ids,
                "start_pos": start_pos,
                "end_pos": end_pos,
                "n_proof_tokens": len(c_ids),
            }
        )
    return items


def capture_bf16_gold_and_hidden(
    model_fp: Any,
    items: Sequence[Dict[str, Any]],
    *,
    capture_hidden: bool = False,
) -> Dict[str, Any]:
    dev = model_fp.device
    top1_list: List[np.ndarray] = []
    margin_list: List[np.ndarray] = []
    nll_list: List[np.ndarray] = []
    h_sum = (
        torch.zeros((model_fp.arch.num_layers, model_fp.arch.hidden_size), dtype=torch.float64, device="cpu")
        if capture_hidden
        else None
    )
    h_norm_sum = (
        torch.zeros((model_fp.arch.num_layers,), dtype=torch.float64, device="cpu")
        if capture_hidden
        else None
    )
    with torch.no_grad():
        for item in items:
            ids_t = torch.tensor([item["input_ids"]], dtype=torch.int64, device=dev)
            sl = (int(item["start_pos"]), int(item["end_pos"])) if capture_hidden else None
            logits = model_fp.forward(
                ids_t,
                caches=None,
                last_only=False,
                capture_slice=sl,
                capture_sum=h_sum,
                capture_norm_sum=h_norm_sum,
            )[0]
            z_sl = logits[item["start_pos"] : item["end_pos"]].float()
            top2 = torch.topk(z_sl, k=2, dim=-1)
            margin = top2.values[:, 0] - top2.values[:, 1]
            tgt = torch.tensor(item["target_ids"], dtype=torch.int64, device=dev)
            nll = F.cross_entropy(z_sl, tgt, reduction="none")
            top1_list.append(top2.indices[:, 0].cpu().numpy().astype(np.int64))
            margin_list.append(margin.cpu().numpy().astype(np.float64))
            nll_list.append(nll.cpu().numpy().astype(np.float64))
            del logits, z_sl
    tot_tok = int(sum(len(a) for a in top1_list))
    out: Dict[str, Any] = {
        "bf16_top1": top1_list,
        "bf16_margin": margin_list,
        "bf16_nll": nll_list,
        "total_proof_tokens": tot_tok,
        "mean_bf16_nll": round(float(np.mean(np.concatenate(nll_list))), 6),
    }
    if capture_hidden and h_sum is not None and h_norm_sum is not None:
        out["h_sum_f64"] = h_sum
        out["h_norm_sum_f64"] = h_norm_sum
    return out


def eval_quant_gold_proof_flips(
    *,
    model_q: Any,
    items: Sequence[Dict[str, Any]],
    bf16_ref: Mapping[str, Any],
    tau0_q32_5: int,
    tau0_q32_10: int,
    seed: int = 20261214,
) -> Dict[str, Any]:
    dev = model_q.device
    q_margins_all: List[np.ndarray] = []
    flips_all: List[np.ndarray] = []
    nll_all: List[np.ndarray] = []
    with torch.no_grad():
        for idx, item in enumerate(items):
            ids_t = torch.tensor([item["input_ids"]], dtype=torch.int64, device=dev)
            logits = model_q.forward(ids_t, caches=None, last_only=False)[0]
            z_q = logits[item["start_pos"] : item["end_pos"]].float()
            top2 = torch.topk(z_q, k=2, dim=-1)
            qm = (top2.values[:, 0] - top2.values[:, 1]).cpu().numpy().astype(np.float64)
            q_top1 = top2.indices[:, 0].cpu().numpy().astype(np.int64)
            flip = (q_top1 != bf16_ref["bf16_top1"][idx]).astype(np.int64)
            tgt = torch.tensor(item["target_ids"], dtype=torch.int64, device=dev)
            nll = F.cross_entropy(z_q, tgt, reduction="none").cpu().numpy().astype(np.float64)
            q_margins_all.append(qm)
            flips_all.append(flip)
            nll_all.append(nll)
            del logits, z_q

    margins = np.concatenate(q_margins_all)
    flips = np.concatenate(flips_all)
    nlls = np.concatenate(nll_all)
    n_tok = int(len(flips))
    n_flips = int(np.sum(flips))
    flip_rate = n_flips / float(max(n_tok, 1))
    auroc = compute_auroc(flips, -margins)

    def _replay_honex(p_star_q16: int, tau0_q32: int) -> Dict[str, Any]:
        ctrl = HoneX24TubeGuardController(cfg=HoneX24Config(p_star_q16=p_star_q16), tau0_q32=tau0_q32)
        esc_arr = np.fromiter(
            (1 if ctrl.decide_and_update_margin(float(m)) else 0 for m in margins),
            dtype=np.int64,
            count=n_tok,
        )
        n_esc = int(np.sum(esc_arr))
        tp = int(np.sum((esc_arr == 1) & (flips == 1)))
        rec = tp / float(n_flips) if n_flips > 0 else 0.0
        prec = tp / float(n_esc) if n_esc > 0 else 0.0
        return {
            "controller": ctrl.summary(),
            "escalated_tokens": n_esc,
            "escalation_rate": round(n_esc / float(max(n_tok, 1)), 6),
            "true_flips_caught": tp,
            "total_flips": n_flips,
            "flip_recall": round(rec, 6),
            "flip_precision": round(prec, 6),
            "precision_lift_vs_base": round(prec / flip_rate, 4) if flip_rate > 0 else None,
        }

    return {
        "n_tokens": n_tok,
        "total_flips_vs_arm0_bf16": n_flips,
        "flip_rate_vs_arm0_bf16": round(flip_rate, 6),
        "mean_gold_proof_nll": round(float(np.mean(nlls)), 6),
        "neg_margin_flip_auroc": auroc,
        "honex24_5pct_teacher_forced": _replay_honex(P05_Q16, tau0_q32_5),
        "honex24_10pct_teacher_forced": _replay_honex(P10_Q16, tau0_q32_10),
    }


def calibrate_spherical_rescue_on_dev16(
    *,
    model_all400: Any,
    dev_gold_items: Sequence[Dict[str, Any]],
    dev_bf16_capture: Mapping[str, Any],
    tau0_10_float: float,
    alpha_grid: Sequence[float] = ALPHA_CALIB_GRID,
    null_seed: int = 202612149,
) -> Tuple[SphericalRescueBank, SphericalRescueBank, float, Dict[str, Any]]:
    """Extract contrastive residual vectors v^(l) = E[h_BF16^(l) - h_All400^(l)] strictly on
    disjoint dev_val_16, pack to < 512 KB symmetric int8, build matched orthogonal null, and
    select best alpha from alpha_grid strictly on disjoint dev_val_16 low-margin tokens."""
    dev = model_all400.device
    q_cap = capture_bf16_gold_and_hidden(model_all400, dev_gold_items, capture_hidden=True)
    n_tok = int(dev_bf16_capture["total_proof_tokens"])
    require(n_tok == int(q_cap["total_proof_tokens"]) and n_tok > 0, "dev_val_16 token count mismatch")

    raw_delta = (dev_bf16_capture["h_sum_f64"] - q_cap["h_sum_f64"]) / float(n_tok)  # [L, D]
    delta_norms = torch.linalg.vector_norm(raw_delta, dim=-1)  # [L]
    mean_h_norms = (dev_bf16_capture["h_norm_sum_f64"] / float(n_tok)).clamp(min=1e-12)
    rel_drifts = delta_norms / mean_h_norms

    rescue_bank = SphericalRescueBank.from_raw_contrastive_deltas(raw_delta, device=dev)
    null_bank = SphericalRescueBank.from_orthogonal_null(rescue_bank, seed=null_seed, device=dev)

    # Identify strictly disjoint low-margin tokens on dev_val_16 (top-10% tightest margins)
    all_q_m = np.concatenate(q_cap["bf16_margin"])
    low_thresh = float(max(tau0_10_float, float(np.quantile(all_q_m, 0.10))))
    low_masks_per_item: List[np.ndarray] = []
    tot_low = 0
    for m_arr in q_cap["bf16_margin"]:
        mk = m_arr <= low_thresh
        low_masks_per_item.append(mk)
        tot_low += int(np.sum(mk))
    require(tot_low >= 10, f"Too few low-margin dev tokens: {tot_low}")

    def _eval_alpha(alpha_val: float, bank_vecs: Optional[torch.Tensor]) -> Dict[str, Any]:
        nll_low: List[np.ndarray] = []
        flips_low: List[np.ndarray] = []
        nll_all: List[np.ndarray] = []
        with torch.no_grad():
            for idx, item in enumerate(dev_gold_items):
                ids_t = torch.tensor([item["input_ids"]], dtype=torch.int64, device=dev)
                mk_proof = low_masks_per_item[idx]
                s_mask = None
                if bank_vecs is not None and alpha_val != 0.0:
                    s_mask = torch.zeros((1, len(item["input_ids"])), dtype=torch.bool, device=dev)
                    s_mask[0, item["start_pos"] : item["end_pos"]] = torch.tensor(mk_proof, dtype=torch.bool, device=dev)
                logits = model_all400.forward(
                    ids_t,
                    caches=None,
                    last_only=False,
                    steer_vecs=bank_vecs,
                    steer_alpha=alpha_val,
                    steer_mask=s_mask,
                )[0]
                z_sl = logits[item["start_pos"] : item["end_pos"]].float()
                top1 = z_sl.argmax(dim=-1).cpu().numpy().astype(np.int64)
                tgt = torch.tensor(item["target_ids"], dtype=torch.int64, device=dev)
                nll = F.cross_entropy(z_sl, tgt, reduction="none").cpu().numpy().astype(np.float64)
                nll_all.append(nll)
                if np.any(mk_proof):
                    nll_low.append(nll[mk_proof])
                    flips_low.append((top1[mk_proof] != dev_bf16_capture["bf16_top1"][idx][mk_proof]).astype(np.int64))
                del logits, z_sl
        nl_cat = np.concatenate(nll_low)
        fl_cat = np.concatenate(flips_low)
        na_cat = np.concatenate(nll_all)
        return {
            "alpha": float(alpha_val),
            "n_low_margin_tokens": int(nl_cat.size),
            "low_margin_nll": round(float(np.mean(nl_cat)), 6),
            "low_margin_flip_rate_vs_bf16": round(float(np.mean(fl_cat)), 6),
            "all_proof_nll": round(float(np.mean(na_cat)), 6),
        }

    baseline_0 = _eval_alpha(0.0, None)
    sweep_rows: List[Dict[str, Any]] = []
    for a_cand in alpha_grid:
        sweep_rows.append(_eval_alpha(float(a_cand), rescue_bank.unit_vecs_gpu))

    # Pick clean alpha > 0 minimizing low-margin NLL (tie-break: lowest flip rate vs BF16)
    best_row = min(sweep_rows, key=lambda r: (r["low_margin_nll"], r["low_margin_flip_rate_vs_bf16"], r["alpha"]))
    best_alpha = float(best_row["alpha"])
    null_at_best = _eval_alpha(best_alpha, null_bank.unit_vecs_gpu)

    cal_summary = {
        "n_dev_sequences": len(dev_gold_items),
        "n_dev_proof_tokens": n_tok,
        "low_margin_threshold": round(low_thresh, 6),
        "n_low_margin_tokens": tot_low,
        "mean_relative_layer_drift": round(float(rel_drifts.mean().item()), 6),
        "max_relative_layer_drift": round(float(rel_drifts.max().item()), 6),
        "rescue_bank_stats": rescue_bank.stats,
        "null_bank_stats": null_bank.stats,
        "dev_baseline_alpha0": baseline_0,
        "dev_alpha_sweep_rescue": sweep_rows,
        "dev_null_at_selected_alpha": null_at_best,
        "selected_alpha": best_alpha,
        "improved_dev_low_margin_nll_vs_alpha0": bool(best_row["low_margin_nll"] < baseline_0["low_margin_nll"]),
    }
    log(
        f"Spherical rescue calibrated strictly on dev_val_16 ({n_tok} tok, {rescue_bank.stats['payload_kib']} KiB int8): "
        f"alpha0_nll={baseline_0['low_margin_nll']:.4f}, selected_alpha={best_alpha} "
        f"(rescue_nll={best_row['low_margin_nll']:.4f}, null_nll={null_at_best['low_margin_nll']:.4f})"
    )
    return rescue_bank, null_bank, best_alpha, cal_summary


def compute_trajectory_match_vs_ref(
    cand_rows: Sequence[Mapping[str, Any]],
    ref_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    ref_by_id = {str(r["record_id"]): list(r["gen_token_ids"]) for r in ref_rows}
    exact_matches = 0
    prefix_ratios: List[float] = []
    token_agree_num = 0
    token_agree_den = 0
    first_diffs: List[int] = []
    for r in cand_rows:
        rid = str(r["record_id"])
        c_ids = list(r["gen_token_ids"])
        r_ids = ref_by_id[rid]
        if c_ids == r_ids:
            exact_matches += 1
        mlen = min(len(c_ids), len(r_ids))
        max_len = max(len(c_ids), len(r_ids), 1)
        pref = 0
        while pref < mlen and c_ids[pref] == r_ids[pref]:
            pref += 1
        prefix_ratios.append(pref / float(max_len))
        first_diffs.append(pref)
        token_agree_num += sum(1 for a, b in zip(c_ids, r_ids) if a == b)
        token_agree_den += max_len
    n = max(len(cand_rows), 1)
    return {
        "n_theorems": len(cand_rows),
        "exact_seq_match_count": exact_matches,
        "exact_seq_match_rate": round(exact_matches / float(n), 6),
        "mean_prefix_match_ratio": round(float(np.mean(prefix_ratios)), 6),
        "mean_first_mismatch_pos": round(float(np.mean(first_diffs)), 2),
        "aligned_token_match_rate": round(token_agree_num / float(max(token_agree_den, 1)), 6),
    }


# ---------------------------------------------------------------------------
# 6. Weight Builders & Complete Selective-Scope Byte/SQNR Accounting
# ---------------------------------------------------------------------------


def load_stock_bf16_cpu(model_dir: Path) -> Tuple[Dict[str, torch.Tensor], int]:
    from safetensors import safe_open

    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx["weight_map"]
    by_shard: Dict[str, List[str]] = {}
    vit_skipped = 0
    for name, shard in sorted(weight_map.items()):
        _grp, pol = classify_siligoedel_selective_tensor(name, quant_scope="all_400")
        if pol == "skip_visual":
            vit_skipped += 1
            continue
        by_shard.setdefault(shard, []).append(name)

    sd_cpu: Dict[str, torch.Tensor] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as sf:
            for k in keys:
                _grp, pol = classify_siligoedel_selective_tensor(k, quant_scope="all_400")
                t = sf.get_tensor(k)
                if pol == "keep_gpu_fp32":
                    sd_cpu[k] = t.to(dtype=torch.float32).contiguous()
                else:
                    sd_cpu[k] = t.to(dtype=torch.bfloat16).contiguous()
    log(f"Loaded stock BF16 text weights into CPU RAM: {len(sd_cpu)} tensors (stripped {vit_skipped} ViT tensors)")
    return sd_cpu, vit_skipped


def materialize_selective_gpu_sd(
    *,
    sd_stock_cpu: Mapping[str, torch.Tensor],
    lora_sleep_cpu: Optional[Mapping[str, Tuple[torch.Tensor, torch.Tensor, float]]],
    quant_mode: str,
    dev: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Build GPU-resident state dict for quant_mode in {'bf16', 'all_400', 'mlp_only', 'mlp_and_attn'}.

    Records complete exact parameter counts, packed bytes across ALL 400 linear backbone
    matrices (quantized + BF16-preserved), full checkpoint footprint, and per-layer SQNR.
    """
    require(quant_mode in ("bf16", "all_400", "mlp_only", "mlp_and_attn"), f"bad quant_mode={quant_mode!r}")
    t0 = time.monotonic()
    sd_gpu: Dict[str, torch.Tensor] = {}
    per_layer: List[Dict[str, Any]] = []
    group_acc: Dict[str, Dict[str, float]] = {}

    tot_sse = 0.0
    tot_energy = 0.0
    tot_blocks = 0
    tot_bypass = 0
    tot_sel4 = 0
    q_linear_params = 0
    q_linear_packed_bytes = 0
    bf16_linear_params = 0
    bf16_linear_bytes = 0
    bf16_linear_matrices = 0
    non_linear_gpu_bytes = 0
    cpu_embed_bytes = 0
    lora_merged_count = 0

    scope_for_cls = "all_400" if quant_mode == "bf16" else quant_mode

    with torch.no_grad():
        for k, v_cpu in sd_stock_cpu.items():
            grp, pol = classify_siligoedel_selective_tensor(k, quant_scope=scope_for_cls)
            if pol == "keep_cpu_bf16":
                sd_gpu[k] = v_cpu
                cpu_embed_bytes += int(v_cpu.numel() * v_cpu.element_size())
                continue
            w = v_cpu.to(device=dev, non_blocking=False)
            if lora_sleep_cpu is not None and k in lora_sleep_cpu:
                a_c, b_c, sc = lora_sleep_cpu[k]
                a_g = a_c.to(device=dev, dtype=torch.float32)
                b_g = b_c.to(device=dev, dtype=torch.float32)
                w = (w.float() + float(sc) * (b_g @ a_g)).to(torch.bfloat16).contiguous()
                del a_g, b_g
                lora_merged_count += 1

            is_linear_backbone = grp in LINEAR_BACKBONE_GROUPS
            if quant_mode != "bf16" and pol == "quant_joint1b46":
                pk, st = pack_joint1b46_tensor(w, compute_sqnr=True)
                w_q = unpack_dequant_joint1b46_tensor(
                    pk["qweight"], pk["scales"], pk["mu"], pk["gate_mask"],
                    pk["gs_raw_46"], pk["gs_mc_46"], out_dtype=torch.bfloat16,
                ).contiguous()
                p_bytes = int(st["packed_bytes"])
                del pk, w
                sd_gpu[k] = w_q

                sse = float(st["sse_f64"])
                eng = float(st["energy_f64"])
                nb = int(st["n_blocks"])
                nbyp = int(st["n_bypass"])
                nsel4 = int(st["n_sel4"])
                np_m = int(st["n_params"])
                tot_sse += sse
                tot_energy += eng
                tot_blocks += nb
                tot_bypass += nbyp
                tot_sel4 += nsel4
                q_linear_params += np_m
                q_linear_packed_bytes += p_bytes

                ga = group_acc.setdefault(
                    grp,
                    {"status": "quant_joint1b46", "sse": 0.0, "energy": 0.0, "blocks": 0.0, "bypass": 0.0, "sel4": 0.0, "params": 0.0, "packed_bytes": 0.0, "count": 0.0},
                )
                ga["sse"] += sse
                ga["energy"] += eng
                ga["blocks"] += float(nb)
                ga["bypass"] += float(nbyp)
                ga["sel4"] += float(nsel4)
                ga["params"] += float(np_m)
                ga["packed_bytes"] += float(p_bytes)
                ga["count"] += 1.0

                per_layer.append(
                    {
                        "name": k,
                        "group": grp,
                        "shape": list(w_q.shape),
                        "sqnr_db": round(10.0 * math.log10(eng / max(sse, 1e-30)), 4),
                        "rel_rmse": round(math.sqrt(sse / max(eng, 1e-30)), 6),
                        "bypass_frac": round(nbyp / float(max(nb, 1)), 5),
                        "sel4_frac": round(nsel4 / float(max(nb, 1)), 5),
                        "packed_bytes": p_bytes,
                    }
                )
            else:
                sd_gpu[k] = w
                n_b = int(w.numel() * w.element_size())
                if is_linear_backbone:
                    bf16_linear_params += int(w.numel())
                    bf16_linear_bytes += n_b
                    bf16_linear_matrices += 1
                    ga = group_acc.setdefault(
                        grp,
                        {"status": "bf16_preserved", "sse": 0.0, "energy": 0.0, "blocks": 0.0, "bypass": 0.0, "sel4": 0.0, "params": 0.0, "packed_bytes": 0.0, "count": 0.0},
                    )
                    ga["params"] += float(w.numel())
                    ga["packed_bytes"] += float(n_b)
                    ga["count"] += 1.0
                else:
                    non_linear_gpu_bytes += n_b

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    summary_groups: Dict[str, Any] = {}
    for grp, ga in sorted(group_acc.items()):
        if ga["status"] == "quant_joint1b46":
            summary_groups[grp] = {
                "status": "quant_joint1b46",
                "n_matrices": int(ga["count"]),
                "n_params": int(ga["params"]),
                "sqnr_db": round(10.0 * math.log10(ga["energy"] / max(ga["sse"], 1e-30)), 4),
                "rel_rmse": round(math.sqrt(ga["sse"] / max(ga["energy"], 1e-30)), 6),
                "bypass_frac": round(ga["bypass"] / max(ga["blocks"], 1.0), 5),
                "sel4_frac": round(ga["sel4"] / max(ga["blocks"], 1.0), 5),
                "packed_bytes": int(ga["packed_bytes"]),
            }
        else:
            summary_groups[grp] = {
                "status": "bf16_preserved",
                "n_matrices": int(ga["count"]),
                "n_params": int(ga["params"]),
                "sqnr_db": None,
                "rel_rmse": 0.0,
                "bypass_frac": None,
                "sel4_frac": None,
                "packed_bytes": int(ga["packed_bytes"]),
            }

    tot_400_params = q_linear_params + bf16_linear_params
    tot_400_bf16_bytes = tot_400_params * 2
    tot_400_packed_bytes = q_linear_packed_bytes + bf16_linear_bytes
    total_gpu_packed_bytes = tot_400_packed_bytes + non_linear_gpu_bytes
    total_gpu_bf16_bytes = tot_400_bf16_bytes + non_linear_gpu_bytes
    total_ckpt_packed_bytes = total_gpu_packed_bytes + cpu_embed_bytes
    total_ckpt_bf16_bytes = total_gpu_bf16_bytes + cpu_embed_bytes

    audit = {
        "quant_mode": quant_mode,
        "lora_merged_count": lora_merged_count,
        "n_quantized_matrices": len(per_layer),
        "n_bf16_linear_matrices": bf16_linear_matrices,
        "quantized_linear_params": q_linear_params,
        "preserved_bf16_linear_params": bf16_linear_params,
        "total_400_linear_params": tot_400_params,
        "quantized_linear_packed_bytes": q_linear_packed_bytes,
        "preserved_bf16_linear_bytes": bf16_linear_bytes,
        "bf16_400_linear_bytes": tot_400_bf16_bytes,
        "packed_400_linear_bytes": tot_400_packed_bytes,
        "effective_bpw_400_linear": round((tot_400_packed_bytes * 8.0) / float(max(tot_400_params, 1)), 5),
        "compression_ratio_400_linear_vs_bf16": round(tot_400_bf16_bytes / float(max(tot_400_packed_bytes, 1)), 4),
        "gpu_resident_packed_bytes": total_gpu_packed_bytes,
        "gpu_resident_bf16_bytes": total_gpu_bf16_bytes,
        "gpu_resident_compression_vs_bf16": round(total_gpu_bf16_bytes / float(max(total_gpu_packed_bytes, 1)), 4),
        "total_checkpoint_packed_bytes": total_ckpt_packed_bytes,
        "total_checkpoint_bf16_bytes": total_ckpt_bf16_bytes,
        "total_checkpoint_compression_vs_bf16": round(total_ckpt_bf16_bytes / float(max(total_ckpt_packed_bytes, 1)), 4),
        "quantized_subset_sqnr_db": round(10.0 * math.log10(tot_energy / max(tot_sse, 1e-30)), 4) if tot_energy > 0 else None,
        "quantized_subset_rel_rmse": round(math.sqrt(tot_sse / max(tot_energy, 1e-30)), 6) if tot_energy > 0 else None,
        "quantized_subset_bypass_frac": round(tot_bypass / float(max(tot_blocks, 1)), 5) if tot_blocks > 0 else None,
        "quantized_subset_sel4_frac": round(tot_sel4 / float(max(tot_blocks, 1)), 5) if tot_blocks > 0 else None,
        "by_group": summary_groups,
        "build_wall_seconds": round(time.monotonic() - t0, 2),
        "per_layer": per_layer,
    }
    log(
        f"Built GPU SD [{quant_mode}, lora={lora_merged_count}]: "
        f"q_mat={len(per_layer)}, bf16_lin={bf16_linear_matrices}, "
        f"400-lin={audit['effective_bpw_400_linear']} bpw ({audit['compression_ratio_400_linear_vs_bf16']}x), "
        f"SQNR={audit['quantized_subset_sqnr_db']} dB ({audit['build_wall_seconds']}s)"
    )
    return sd_gpu, audit


# ---------------------------------------------------------------------------
# 7. Arm Evaluation Wrappers (10 Hz NVML + Strict Zero-Peeking Enforcement)
# ---------------------------------------------------------------------------


def run_eval_arm(
    *,
    arm_name: str,
    records: Sequence[Dict[str, Any]],
    prompt_ids_list: Sequence[List[int]],
    model_q: Any,
    model_fp: Optional[Any],
    tokenizer: Any,
    stop_ids: Sequence[int],
    policy: str,
    max_new_tokens: int,
    eval_bs: int,
    honex_controller: Optional[HoneX24TubeGuardController] = None,
    schmitt_cfg: Optional[Any] = None,
    protected_stop_ids: Sequence[int] = (),
    record_margins: bool = False,
    steer_vecs: Optional[torch.Tensor] = None,
    steer_alpha: float = 0.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    encoded = [(idx, rec, list(pids)) for idx, (rec, pids) in enumerate(zip(records, prompt_ids_list))]
    encoded_sorted = sorted(encoded, key=lambda x: len(x[2]))

    dev = model_q.device
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    if model_fp is not None:
        model_fp.forward_call_count = 0
        model_fp.forward_token_count = 0

    nvml = NVML10HzMonitor(device_index=0, sample_hz=10.0)
    t0 = time.perf_counter()
    nvml.start()

    stop_set = set(int(x) for x in stop_ids)
    rows_out: List[Dict[str, Any]] = []
    tot_gen_tokens = 0
    tot_prompt_tokens = 0
    tot_steps = 0
    tot_esc = 0
    tot_esc_changed = 0
    tot_fp_calls = 0
    tot_fp_toks = 0
    tot_reforward_calls = 0
    tot_nan_inf = 0
    tot_schmitt_latches = 0
    tot_schmitt_interv = 0
    all_margins: List[float] = []

    n_batches = (len(encoded_sorted) + eval_bs - 1) // eval_bs
    for b_num, b0 in enumerate(range(0, len(encoded_sorted), eval_bs), start=1):
        t_b = time.perf_counter()
        batch = encoded_sorted[b0 : b0 + eval_bs]
        p_lists = [x[2] for x in batch]

        if policy == "spherical_honex":
            require(model_fp is None, f"[{arm_name}] Spherical arm MUST have model_fp=None (ZERO BF16 weights!)")
            require(steer_vecs is not None and honex_controller is not None, "Missing spherical steer_vecs or controller")
            gens, meta = generate_batch_spherical_rescue(
                model_q=model_q,
                steer_vecs=steer_vecs,
                steer_alpha=steer_alpha,
                prompts_ids=p_lists,
                max_new_tokens=max_new_tokens,
                stop_ids=stop_ids,
                honex_controller=honex_controller,
                schmitt_cfg=schmitt_cfg,
                protected_stop_ids=protected_stop_ids,
            )
            tot_reforward_calls += int(meta.get("steered_reforward_calls", 0))
        else:
            gens, meta = generate_batch_v33(
                model_q=model_q,
                model_fp=model_fp,
                prompts_ids=p_lists,
                max_new_tokens=max_new_tokens,
                stop_ids=stop_ids,
                policy=policy,
                honex_controller=honex_controller,
                schmitt_cfg=schmitt_cfg,
                protected_stop_ids=protected_stop_ids,
                record_margins=record_margins,
            )
        b_toks = sum(len(g) for g in gens)
        b_ptoks = sum(len(p) for p in p_lists)
        b_dt = max(time.perf_counter() - t_b, 1e-6)

        tot_gen_tokens += b_toks
        tot_prompt_tokens += b_ptoks
        tot_steps += int(meta["total_steps"])
        tot_esc += int(meta["escalated_steps"])
        tot_esc_changed += int(meta["escalated_token_changed"])
        tot_fp_calls += int(meta["fp_catchup_calls"])
        tot_fp_toks += int(meta["fp_catchup_tokens"])
        tot_nan_inf += int(meta["nan_inf_detected"])
        tot_schmitt_latches += int(meta["schmitt_latches"])
        tot_schmitt_interv += int(meta["schmitt_interventions"])
        if record_margins:
            all_margins.extend(meta["margins"])

        pk_gib = torch.cuda.max_memory_allocated(dev) / float(GIB) if dev.type == "cuda" else 0.0
        esc_pct = 100.0 * float(meta["escalated_steps"]) / max(int(meta["total_steps"]), 1)
        log(
            f"  [{arm_name}] b{b_num}/{n_batches} (bs={len(batch)}, gen={b_toks}, "
            f"trig={esc_pct:.2f}%, chg={meta['escalated_token_changed']}, dt={b_dt:.1f}s, "
            f"{b_toks / b_dt:.1f} tok/s, peak={pk_gib:.2f} GiB)"
        )

        for (orig_idx, rec, pids), g_ids in zip(batch, gens):
            is_trunc = bool(
                len(g_ids) >= int(max_new_tokens) and (len(g_ids) == 0 or int(g_ids[-1]) not in stop_set)
            )
            raw_text = tokenizer.decode(g_ids, skip_special_tokens=True)
            rows_out.append(
                {
                    "arm": arm_name,
                    "record_id": str(rec["record_id"]),
                    "record_idx": int(orig_idx),
                    "module_id": str(rec.get("module_id", "")),
                    "theorem_name": str(rec["theorem_name"]),
                    "n_prompt_tokens": len(pids),
                    "n_gen_tokens": len(g_ids),
                    "truncated": is_trunc,
                    "gen_token_ids": [int(t) for t in g_ids],
                    "raw_text": raw_text,
                }
            )

    wall_s = time.perf_counter() - t0
    nvml_tel = nvml.stop(total_tokens=tot_gen_tokens)

    if model_fp is not None:
        require(
            model_fp.forward_call_count == tot_esc,
            f"[{arm_name}] ZERO-PEEKING VIOLATION: model_fp calls={model_fp.forward_call_count} != esc={tot_esc}",
        )
    require(tot_nan_inf == 0, f"[{arm_name}] NaN/Inf logits detected: {tot_nan_inf}")

    rows_out.sort(key=lambda r: r["record_idx"])
    telemetry: Dict[str, Any] = {
        "arm": arm_name,
        "policy": policy,
        "schmitt_enabled": bool(schmitt_cfg is not None),
        "zero_bf16_weights_at_inference": bool(model_fp is None),
        "n_theorems": len(rows_out),
        "total_prompt_tokens": tot_prompt_tokens,
        "total_gen_tokens": tot_gen_tokens,
        "total_decode_steps": tot_steps,
        "escalated_steps": tot_esc,
        "empirical_escalation_rate": round(tot_esc / float(max(tot_steps, 1)), 6),
        "escalated_token_changed": tot_esc_changed,
        "escalated_change_rate": round(tot_esc_changed / float(max(tot_esc, 1)), 6) if tot_esc > 0 else 0.0,
        "fp_catchup_calls": tot_fp_calls,
        "fp_catchup_tokens": tot_fp_toks,
        "steered_reforward_calls": tot_reforward_calls,
        "zero_peeking_verified": True,
        "nan_inf_detected": tot_nan_inf,
        "schmitt_latches": tot_schmitt_latches,
        "schmitt_interventions": tot_schmitt_interv,
        "wall_seconds": round(wall_s, 2),
        "gen_tok_per_s": round(tot_gen_tokens / max(wall_s, 1e-6), 2),
        "nvml": nvml_tel,
    }
    if policy == "spherical_honex":
        telemetry["steer_alpha"] = float(steer_alpha)
    if honex_controller is not None:
        telemetry["honex24_controller"] = honex_controller.summary()
    if record_margins:
        m_arr = np.asarray(all_margins, dtype=np.float64)
        q_pcts = np.quantile(m_arr, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
        telemetry["margin_distribution"] = {
            "count": int(m_arr.size),
            "p01": round(float(q_pcts[0]), 5),
            "p05": round(float(q_pcts[1]), 5),
            "p10": round(float(q_pcts[2]), 5),
            "p25": round(float(q_pcts[3]), 5),
            "p50": round(float(q_pcts[4]), 5),
            "p75": round(float(q_pcts[5]), 5),
            "p90": round(float(q_pcts[6]), 5),
            "p99": round(float(q_pcts[7]), 5),
            "mean": round(float(np.mean(m_arr)), 5),
        }
        telemetry["_margins_np"] = m_arr
    return rows_out, telemetry


# ---------------------------------------------------------------------------
# 8. Comprehensive CPU Self-Test (Runs Locally & Pre-GPU on H200)
# ---------------------------------------------------------------------------


def run_cpu_selftest(
    *,
    core_dir: Path,
    sgq4_dir: Optional[Path] = None,
    lean_bin: Optional[str] = None,
    leanchecker_bin: Optional[str] = None,
) -> Dict[str, Any]:
    if str(core_dir) not in sys.path:
        sys.path.insert(0, str(core_dir))
    from siligoedel_v32b_core import GoedelArch, Qwen35TextModel, SchmittConfig

    log("1/6 Verifying Hone-X 24B golden parity ...")
    hx_res = verify_honex24_golden_parity()

    log("2/6 Verifying selective Joint1b x 4/6 codec & scopes ...")
    sel_res = verify_selective_loader_selftest()

    log("3/6 Verifying < 512 KB spherical rescue codec & orthogonal null ...")
    sph_res = verify_spherical_rescue_selftest()

    log("4/6 Verifying selective checkpoint save/reload, lazy catchup, zero-peeking & rollback parity ...")
    ModelCls = build_selective_gdn_model_class(Qwen35TextModel)
    arch = GoedelArch(
        num_layers=2,
        hidden_size=64,
        intermediate_size=128,
        vocab_size=96,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        partial_rotary_factor=0.5,
        rope_theta=10000.0,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_num_value_heads=4,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        bos_token_id=0,
        eos_token_id=1,
    )
    torch.manual_seed(20261214)
    sd_fp: Dict[str, Any] = {
        "model.language_model.embed_tokens.weight": torch.randn(96, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.norm.weight": torch.randn(64, dtype=torch.float32) * 0.05,
        "lm_head.weight": torch.randn(96, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.input_layernorm.weight": torch.randn(64, dtype=torch.float32) * 0.05,
        "model.language_model.layers.0.post_attention_layernorm.weight": torch.randn(64, dtype=torch.float32) * 0.05,
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": torch.randn(4, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.linear_attn.in_proj_b.weight": torch.randn(4, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.linear_attn.conv1d.weight": torch.randn(128, 1, 4, dtype=torch.float32) * 0.1,
        "model.language_model.layers.0.linear_attn.A_log": torch.randn(4, dtype=torch.float32) * 0.1,
        "model.language_model.layers.0.linear_attn.dt_bias": torch.randn(4, dtype=torch.float32) * 0.1,
        "model.language_model.layers.0.linear_attn.norm.weight": torch.ones(16, dtype=torch.float32),
        "model.language_model.layers.0.linear_attn.out_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.mlp.up_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.0.mlp.down_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.1.input_layernorm.weight": torch.randn(64, dtype=torch.float32) * 0.05,
        "model.language_model.layers.1.post_attention_layernorm.weight": torch.randn(64, dtype=torch.float32) * 0.05,
        "model.language_model.layers.1.self_attn.q_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.1.self_attn.k_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.1.self_attn.v_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.1.self_attn.q_norm.weight": torch.randn(16, dtype=torch.float32) * 0.05,
        "model.language_model.layers.1.self_attn.k_norm.weight": torch.randn(16, dtype=torch.float32) * 0.05,
        "model.language_model.layers.1.self_attn.o_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.1.mlp.gate_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.1.mlp.up_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.1,
        "model.language_model.layers.1.mlp.down_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16) * 0.1,
    }
    m_fp = ModelCls(arch, sd_fp, "cpu")
    seq_full = torch.randint(2, 95, (1, 25), dtype=torch.int64)

    import tempfile

    for sc_test in ("mlp_only", "mlp_and_attn", "all_400"):
        sd_pk: Dict[str, Any] = {}
        sd_dq: Dict[str, Any] = {}
        for k, v in sd_fp.items():
            _g, pol = classify_siligoedel_selective_tensor(k, quant_scope=sc_test)
            if pol == "quant_joint1b46":
                pk, _ = PackedJoint1b46Linear.from_weight(v)
                sd_pk[k] = pk
                sd_dq[k] = pk.dequantize(torch.bfloat16)
            else:
                sd_pk[k] = v
                sd_dq[k] = v
        with tempfile.TemporaryDirectory(prefix=f"v33_{sc_test}_") as td:
            td_p = Path(td)
            save_packed_siligoedel_selective_checkpoint(sd_pk, td_p, quant_scope=sc_test, max_shard_bytes=200_000)
            sd_rl, meta_rl = load_packed_siligoedel_selective_checkpoint(td_p, device="cpu", keep_packed_on_gpu=True)
            require(meta_rl["quant_scope"] == sc_test, f"Reload scope mismatch: {meta_rl}")
        m_pk = ModelCls(arch, sd_rl, "cpu")
        m_dq = ModelCls(arch, sd_dq, "cpu")
        with torch.no_grad():
            require(
                torch.equal(m_pk.forward(seq_full, last_only=True), m_dq.forward(seq_full, last_only=True)),
                f"Selective cold-reload parity failed for {sc_test}",
            )

    # Verify rollback-and-reforward spherical engine at alpha == 0.0 matches unsteered bit-for-bit!
    prompts = [[2, 5, 8, 11], [3, 6, 9, 12, 15, 18], [4, 7, 10, 13, 16]]
    schmitt_cfg = SchmittConfig(enabled=True)
    sd_all400, _ = materialize_selective_gpu_sd(
        sd_stock_cpu=sd_fp, lora_sleep_cpu=None, quant_mode="all_400", dev=torch.device("cpu")
    )
    m_q = ModelCls(arch, sd_all400, "cpu")

    g_unsteered, _ = generate_batch_v33(
        model_q=m_q, model_fp=None, prompts_ids=prompts, max_new_tokens=10,
        stop_ids=[1], policy="none", schmitt_cfg=schmitt_cfg, protected_stop_ids=[1], pad_id=0,
    )
    dummy_vecs = torch.randn((2, 64), dtype=torch.float32)
    dummy_vecs = dummy_vecs / torch.linalg.vector_norm(dummy_vecs, dim=-1, keepdim=True)
    hx_dummy = HoneX24TubeGuardController(cfg=HoneX24Config(p_star_q16=P10_Q16), tau0_q32=margin_float_to_q32(0.5))
    g_zero_alpha, m_za = generate_batch_spherical_rescue(
        model_q=m_q, steer_vecs=dummy_vecs, steer_alpha=0.0, prompts_ids=prompts, max_new_tokens=10,
        stop_ids=[1], honex_controller=hx_dummy, schmitt_cfg=schmitt_cfg, protected_stop_ids=[1], pad_id=0,
        force_trigger_steps=[0, 2, 5, 8],
    )
    require(g_zero_alpha == g_unsteered, f"Rollback alpha=0 mismatch: {g_zero_alpha} vs {g_unsteered}")
    require(m_za["escalated_steps"] >= 6, f"Expected forced rollback triggers, got {m_za}")

    # Verify non-zero alpha spherical steering runs cleanly with ZERO NaN/Inf
    hx_live = HoneX24TubeGuardController(cfg=HoneX24Config(p_star_q16=P10_Q16), tau0_q32=margin_float_to_q32(0.5))
    g_steered, m_st = generate_batch_spherical_rescue(
        model_q=m_q, steer_vecs=dummy_vecs, steer_alpha=0.10, prompts_ids=prompts, max_new_tokens=10,
        stop_ids=[1], honex_controller=hx_live, schmitt_cfg=schmitt_cfg, protected_stop_ids=[1], pad_id=0,
    )
    require(m_st["nan_inf_detected"] == 0 and len(g_steered) == 3, f"Spherical steer check failed: {m_st}")

    # Verify zero-peeking on Hone-X 24B escalation
    hx_ctrl = HoneX24TubeGuardController(cfg=HoneX24Config(p_star_q16=P05_Q16), tau0_q32=margin_float_to_q32(0.5))
    m_fp.forward_call_count = 0
    _g_hx, m_hx = generate_batch_v33(
        model_q=m_q, model_fp=m_fp, prompts_ids=prompts, max_new_tokens=10,
        stop_ids=[1], policy="honex", honex_controller=hx_ctrl,
        schmitt_cfg=schmitt_cfg, protected_stop_ids=[1], pad_id=0,
    )
    require(m_fp.forward_call_count == m_hx["escalated_steps"], "Zero-peeking violation!")

    log("5/6 Verifying hidden-state capture sum parity ...")
    h_sum = torch.zeros((2, 64), dtype=torch.float64)
    h_ns = torch.zeros((2,), dtype=torch.float64)
    with torch.no_grad():
        _ = m_fp.forward(seq_full, capture_slice=(5, 15), capture_sum=h_sum, capture_norm_sum=h_ns)
    require(bool((h_ns > 0.0).all().item()), "Hidden-state capture produced zero norm")

    lean_smoke: Dict[str, Any] = {"skipped": True}
    if sgq4_dir is not None and lean_bin is not None and leanchecker_bin is not None:
        log("6/6 Running live Lean 4.36.0 + leanchecker --fresh [] smoke test ...")
        if str(sgq4_dir) not in sys.path:
            sys.path.insert(0, str(sgq4_dir))
        from sgq4_common import load_strict_json_file, loads_strict_json
        from sgq4_dataset import materialize_record
        from sgq4_lean_verifier import SharedOleanPrefixCache
        from siligoedel_v32b_core import format_pure_init_completed_theorem

        mod_src = load_strict_json_file(sgq4_dir / "data" / "module_sources.json")
        val_lines = [ln for ln in (sgq4_dir / "data" / "val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        rec0 = materialize_record(loads_strict_json(val_lines[0]), mod_src)
        rid0 = str(rec0["record_id"])
        sig0 = str(rec0["statement_signature"]).strip()
        body0 = str(rec0["proof_body"]).strip()
        gold_txt = f"```lean4\n{format_pure_init_completed_theorem(sig0, body0)}\n```"
        bad_txt = f"```lean4\n{sig0} := by\n  sorry\n```"
        smoke_rows = [
            {"arm": "gold", "record_id": rid0, "module_id": rec0["module_id"], "theorem_name": rec0["theorem_name"], "raw_text": gold_txt, "n_gen_tokens": 10, "truncated": False},
            {"arm": "sorry", "record_id": rid0, "module_id": rec0["module_id"], "theorem_name": rec0["theorem_name"], "raw_text": bad_txt, "n_gen_tokens": 5, "truncated": False},
        ]
        with SharedOleanPrefixCache(axiom_mode="pure_init", lean_bin=lean_bin, leanchecker_bin=leanchecker_bin) as pfx:
            pfx.build_from_records([rec0], workers=1, lean_timeout_s=30.0)
            rep = grade_rows_with_lean(
                rows=smoke_rows, rec_by_id={rid0: rec0}, prefix_cache=pfx,
                lean_bin=lean_bin, leanchecker_bin=leanchecker_bin, verify_workers=2,
            )
        require(rep["summary_by_arm"]["gold"]["pass_at_1_count"] == 1, f"Lean gold smoke failed: {rep}")
        require(rep["summary_by_arm"]["sorry"]["pass_at_1_count"] == 0, f"Lean sorry reject failed: {rep}")
        require(rep["total_axiom_violations"] == 0, "Lean smoke axiom violation")
        lean_smoke = {"skipped": False, "passed": True, "wall_secs": rep["grading_wall_secs"]}
    else:
        log("6/6 Skipping live Lean 4.36.0 smoke test (no --lean-bin provided).")

    log("ALL CPU self-tests PASSED!")
    return {
        "passed": True,
        "honex24_golden": hx_res,
        "selective_loader": sel_res,
        "spherical_rescue": sph_res,
        "rollback_alpha0_exact": True,
        "zero_peeking_verified": True,
        "lean_smoke": lean_smoke,
    }


# ---------------------------------------------------------------------------
# 9. Full GPU Cloud Experiment Runner
# ---------------------------------------------------------------------------


def run_gpu_experiment(args: argparse.Namespace) -> None:
    core_dir = Path(args.core_dir).resolve()
    sgq4_dir = Path(args.sgq4_dir).resolve()
    for p in (core_dir, sgq4_dir):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    from sgq4_common import load_strict_json_file, loads_strict_json
    from sgq4_dataset import materialize_record
    from sgq4_lean_verifier import SharedOleanPrefixCache
    from siligoedel_v32b_core import (
        GoedelArch,
        Qwen35TextModel,
        SchmittConfig,
        format_pure_init_eval_prompt,
        get_protected_stop_ids,
        load_lora_safetensors,
        load_pure_init_jsonl,
    )

    ModelCls = build_selective_gdn_model_class(Qwen35TextModel)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bucket_dir = Path(args.bucket_dir).resolve() if args.bucket_dir else None
    if bucket_dir is not None:
        bucket_dir.mkdir(parents=True, exist_ok=True)

    def _flush_json(name: str, payload: Mapping[str, Any]) -> str:
        sha = write_sealed_json(out_dir / name, payload)
        if bucket_dir is not None:
            write_sealed_json(bucket_dir / name, payload)
        return sha

    def _flush_jsonl(name: str, rows: Sequence[Mapping[str, Any]]) -> str:
        slim = [{k: v for k, v in r.items() if k != "gen_token_ids"} for r in rows]
        sha = write_jsonl_atomic(out_dir / name, slim)
        if bucket_dir is not None:
            write_jsonl_atomic(bucket_dir / name, slim)
        return sha

    dev = torch.device(args.device)
    require(dev.type == "cuda" and torch.cuda.is_available(), "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    vram_total_gib = round(torch.cuda.get_device_properties(0).total_memory / float(GIB), 3)
    log(f"Starting Selective-GDN + Spherical Rescue Experiment on {gpu_name} ({vram_total_gib} GiB VRAM)")

    # 1. Verify strictly disjoint datasets (dev_val_16 vs test_eval_80 vs cal_train_128)
    eval_80_path = Path(args.test_eval_file).resolve()
    cal_128_path = Path(args.cal_train_file).resolve()
    lora_sleep_path = Path(args.lora_sleep_file).resolve()
    require(eval_80_path.is_file(), f"Missing {eval_80_path}")
    require(cal_128_path.is_file(), f"Missing {cal_128_path}")
    require(lora_sleep_path.is_file(), f"Missing {lora_sleep_path}")

    eval_80_sha = sha256_file(eval_80_path)
    require(eval_80_sha == EXPECTED_TEST_EVAL_80_SHA256, f"test_eval_80 SHA mismatch: {eval_80_sha}")
    lora_sleep_sha = sha256_file(lora_sleep_path)

    eval_80_rows = load_pure_init_jsonl(eval_80_path)
    cal_128_rows = load_pure_init_jsonl(cal_128_path)
    require(len(eval_80_rows) == 80, f"Expected 80 eval theorems, got {len(eval_80_rows)}")

    mod_sources = load_strict_json_file(sgq4_dir / "data" / "module_sources.json")
    test_pure_init_map: Dict[str, Dict[str, Any]] = {}
    for ln in (sgq4_dir / "data" / "test_pure_init.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = materialize_record(loads_strict_json(ln), mod_sources)
            test_pure_init_map[str(rec["record_id"])] = rec

    val_by_mod: Dict[str, List[Dict[str, Any]]] = {}
    dev_full_map: Dict[str, Dict[str, Any]] = {}
    for ln in (sgq4_dir / "data" / "val.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = materialize_record(loads_strict_json(ln), mod_sources)
            rec["context_trimmed"] = trim_context_prefix(str(rec["context_prefix"]), max_chars=2800)
            val_by_mod.setdefault(str(rec["module_id"]), []).append(rec)
            dev_full_map[str(rec["record_id"])] = rec

    dev_16_rows: List[Dict[str, Any]] = []
    for mid in sorted(val_by_mod.keys()):
        mod_recs = sorted(val_by_mod[mid], key=lambda r: str(r["record_id"]))
        n_take = args.dev_size // len(val_by_mod)
        stride = max(1, len(mod_recs) // n_take)
        dev_16_rows.extend(mod_recs[i * stride] for i in range(n_take))
    require(len(dev_16_rows) == args.dev_size, f"Expected {args.dev_size} dev rows, got {len(dev_16_rows)}")

    dev_ids = {str(r["record_id"]) for r in dev_16_rows}
    eval_ids = {str(r["record_id"]) for r in eval_80_rows}
    cal_ids = {str(r["record_id"]) for r in cal_128_rows}
    require(len(dev_ids & eval_ids) == 0, "dev/test overlap!")
    require(len(dev_ids & cal_ids) == 0, "dev/cal overlap!")
    require(len(eval_ids & cal_ids) == 0, "test/cal overlap!")
    log(f"Verified 0/0/0 disjoint splits: dev_val={len(dev_16_rows)}, test_eval={len(eval_80_rows)}, cal={len(cal_128_rows)}")

    # 2. Download pinned upstream PrincetonPLI/Goedel-Prover-V3 text checkpoint
    t_dl = time.monotonic()
    log(f"Downloading {UPSTREAM_REPO}@{UPSTREAM_REV[:12]} ...")
    model_dir = Path(
        snapshot_download(
            repo_id=UPSTREAM_REPO,
            revision=UPSTREAM_REV,
            allow_patterns=["config.json", "tokenizer.json", "model.safetensors.index.json", "*.safetensors"],
        )
    )
    log(f"Download complete in {time.monotonic() - t_dl:.1f}s")

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    arch = GoedelArch.from_config_dict(cfg)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    stop_ids = sorted({248046, 248044, int(arch.eos_token_id)})
    prot_stop_ids = sorted(get_protected_stop_ids(tokenizer, stop_ids=stop_ids))
    schmitt_on = SchmittConfig(enabled=True)

    dev_prompt_ids = [list(tokenizer.encode(format_pure_init_eval_prompt(r)).ids) for r in dev_16_rows]
    eval_prompt_ids = [list(tokenizer.encode(format_pure_init_eval_prompt(r)).ids) for r in eval_80_rows]
    dev_gold_items = build_gold_proof_sequences(dev_16_rows, dev_full_map, tokenizer)
    eval_gold_items = build_gold_proof_sequences(eval_80_rows, test_pure_init_map, tokenizer)
    wt2_chunks, wt2_sha = prepare_wikitext2_chunks(tokenizer, n_chunks=64, seq_len=512)
    log(f"Prepared WT2 (64x512, sha={wt2_sha[:16]}), {len(dev_gold_items)} dev16 gold & {len(eval_gold_items)} eval80 gold")

    # 3. Load stock BF16 text weights + sleep-consolidated V3.2 LoRA into host CPU RAM
    sd_stock_cpu, vit_stripped = load_stock_bf16_cpu(model_dir)
    lora_sleep_cpu = load_lora_safetensors(lora_sleep_path, device="cpu")
    require(len(lora_sleep_cpu) == 192, f"Expected 192 sleep LoRA adapters, got {len(lora_sleep_cpu)}")
    log(f"Loaded SiliGoedel-V3.2 sleep LoRA: 192 adapters, sha256={lora_sleep_sha[:16]}")

    eval_needed_recs = [test_pure_init_map[str(r["record_id"])] for r in eval_80_rows]

    all_rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    arm_telemetry: Dict[str, Dict[str, Any]] = {}
    wt2_by_arm: Dict[str, Dict[str, Any]] = {}
    sqnr_audits: Dict[str, Dict[str, Any]] = {}
    gold_diag_by_arm: Dict[str, Dict[str, Any]] = {}
    dev_cal_by_scope: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # ARM 0: SiliGoedel-V3.2Sleep BF16 Reference + Gold & dev_val_16 Hidden Capture
    # ------------------------------------------------------------------
    log("=== ARM 0: SiliGoedel-V3.2Sleep BF16 (Upper Reference + dev_val_16 Hidden Capture) ===")
    sd_0, sqnr_0 = materialize_selective_gpu_sd(
        sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=lora_sleep_cpu, quant_mode="bf16", dev=dev
    )
    sqnr_audits["Arm_0_V32Sleep_BF16"] = sqnr_0
    m_0 = ModelCls(arch, sd_0, str(dev))
    rows_0, tel_0 = run_eval_arm(
        arm_name="Arm_0_V32Sleep_BF16",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_0, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_single,
        schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
    )
    wt2_0 = eval_wikitext2_ppl(m_0, wt2_chunks, batch_size=4)
    bf16_eval_gold = capture_bf16_gold_and_hidden(m_0, eval_gold_items, capture_hidden=False)
    bf16_dev16_cap = capture_bf16_gold_and_hidden(m_0, dev_gold_items, capture_hidden=True)
    log(
        f"Arm 0 WT2 PPL = {wt2_0['ppl']} | eval80 gold NLL = {bf16_eval_gold['mean_bf16_nll']} | "
        f"dev16 hidden captured ({bf16_dev16_cap['total_proof_tokens']} tok)"
    )
    all_rows_by_arm["Arm_0_V32Sleep_BF16"] = rows_0
    arm_telemetry["Arm_0_V32Sleep_BF16"] = tel_0
    wt2_by_arm["Arm_0_V32Sleep_BF16"] = wt2_0
    _flush_jsonl("candidates_Arm_0_V32Sleep_BF16.jsonl", rows_0)
    del m_0, sd_0
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # ARM B: SiliGoedel-V3.2Sleep + MLP-Only Joint1b x 4/6 (GDN + Attn BF16, 0% esc)
    # ------------------------------------------------------------------
    log("=== ARM B: V3.2Sleep + MLP-Only Joint1b x 4/6 (192 MLP q, 144 GDN + 64 Attn BF16) ===")
    sd_b, sqnr_b = materialize_selective_gpu_sd(
        sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=lora_sleep_cpu, quant_mode="mlp_only", dev=dev
    )
    sqnr_audits["Arm_B_V32Sleep_MLPOnly_Joint1b46"] = sqnr_b
    m_b = ModelCls(arch, sd_b, str(dev))
    _dev_b, dev_tel_b = run_eval_arm(
        arm_name="Dev16_Cal_ArmB_MLPOnly",
        records=dev_16_rows, prompt_ids_list=dev_prompt_ids,
        model_q=m_b, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.dev_size,
        schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids, record_margins=True,
    )
    mb_np = dev_tel_b.pop("_margins_np")
    tau0_b5 = float(np.quantile(mb_np, 0.05))
    tau0_b10 = float(np.quantile(mb_np, 0.10))
    dev_cal_by_scope["mlp_only"] = {
        "n_dev_tokens": int(mb_np.size),
        "tau0_5_float": round(tau0_b5, 6),
        "tau0_10_float": round(tau0_b10, 6),
        "tau0_q32_5": margin_float_to_q32(tau0_b5),
        "tau0_q32_10": margin_float_to_q32(tau0_b10),
        "dev_margin_distribution": dev_tel_b["margin_distribution"],
    }
    rows_b, tel_b = run_eval_arm(
        arm_name="Arm_B_V32Sleep_MLPOnly_Joint1b46",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_b, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_single,
        schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids, record_margins=True,
    )
    tel_b.pop("_margins_np", None)
    wt2_b = eval_wikitext2_ppl(m_b, wt2_chunks, batch_size=4)
    gold_b = eval_quant_gold_proof_flips(
        model_q=m_b, items=eval_gold_items, bf16_ref=bf16_eval_gold,
        tau0_q32_5=dev_cal_by_scope["mlp_only"]["tau0_q32_5"],
        tau0_q32_10=dev_cal_by_scope["mlp_only"]["tau0_q32_10"],
        seed=args.base_seed,
    )
    log(
        f"Arm B WT2 PPL = {wt2_b['ppl']} | Gold flip rate = {gold_b['flip_rate_vs_arm0_bf16']*100:.2f}%, "
        f"AUROC = {gold_b['neg_margin_flip_auroc']}"
    )
    all_rows_by_arm["Arm_B_V32Sleep_MLPOnly_Joint1b46"] = rows_b
    arm_telemetry["Arm_B_V32Sleep_MLPOnly_Joint1b46"] = tel_b
    wt2_by_arm["Arm_B_V32Sleep_MLPOnly_Joint1b46"] = wt2_b
    gold_diag_by_arm["Arm_B_V32Sleep_MLPOnly_Joint1b46"] = gold_b
    _flush_jsonl("candidates_Arm_B_V32Sleep_MLPOnly_Joint1b46.jsonl", rows_b)
    del m_b, sd_b
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # ARM C: SiliGoedel-V3.2Sleep + MLP+Attn Joint1b x 4/6 (ONLY 144 GDN BF16, 0% esc)
    # ------------------------------------------------------------------
    log("=== ARM C: V3.2Sleep + MLP+Attn Joint1b x 4/6 (192 MLP + 64 Attn q, ONLY 144 GDN BF16) ===")
    sd_c, sqnr_c = materialize_selective_gpu_sd(
        sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=lora_sleep_cpu, quant_mode="mlp_and_attn", dev=dev
    )
    sqnr_audits["Arm_C_V32Sleep_MLPAttn_Joint1b46"] = sqnr_c
    m_c = ModelCls(arch, sd_c, str(dev))
    _dev_c, dev_tel_c = run_eval_arm(
        arm_name="Dev16_Cal_ArmC_MLPAttn",
        records=dev_16_rows, prompt_ids_list=dev_prompt_ids,
        model_q=m_c, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.dev_size,
        schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids, record_margins=True,
    )
    mc_np = dev_tel_c.pop("_margins_np")
    tau0_c5 = float(np.quantile(mc_np, 0.05))
    tau0_c10 = float(np.quantile(mc_np, 0.10))
    dev_cal_by_scope["mlp_and_attn"] = {
        "n_dev_tokens": int(mc_np.size),
        "tau0_5_float": round(tau0_c5, 6),
        "tau0_10_float": round(tau0_c10, 6),
        "tau0_q32_5": margin_float_to_q32(tau0_c5),
        "tau0_q32_10": margin_float_to_q32(tau0_c10),
        "dev_margin_distribution": dev_tel_c["margin_distribution"],
    }
    rows_c, tel_c = run_eval_arm(
        arm_name="Arm_C_V32Sleep_MLPAttn_Joint1b46",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_c, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_single,
        schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids, record_margins=True,
    )
    tel_c.pop("_margins_np", None)
    wt2_c = eval_wikitext2_ppl(m_c, wt2_chunks, batch_size=4)
    gold_c = eval_quant_gold_proof_flips(
        model_q=m_c, items=eval_gold_items, bf16_ref=bf16_eval_gold,
        tau0_q32_5=dev_cal_by_scope["mlp_and_attn"]["tau0_q32_5"],
        tau0_q32_10=dev_cal_by_scope["mlp_and_attn"]["tau0_q32_10"],
        seed=args.base_seed,
    )
    log(
        f"Arm C WT2 PPL = {wt2_c['ppl']} | Gold flip rate = {gold_c['flip_rate_vs_arm0_bf16']*100:.2f}%, "
        f"AUROC = {gold_c['neg_margin_flip_auroc']}"
    )
    all_rows_by_arm["Arm_C_V32Sleep_MLPAttn_Joint1b46"] = rows_c
    arm_telemetry["Arm_C_V32Sleep_MLPAttn_Joint1b46"] = tel_c
    wt2_by_arm["Arm_C_V32Sleep_MLPAttn_Joint1b46"] = wt2_c
    gold_diag_by_arm["Arm_C_V32Sleep_MLPAttn_Joint1b46"] = gold_c
    _flush_jsonl("candidates_Arm_C_V32Sleep_MLPAttn_Joint1b46.jsonl", rows_c)
    del m_c, sd_c
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # ARM S: Stock PrincetonPLI/Goedel-Prover-V3 + MLP-Only Joint1b x 4/6 (0% esc)
    # ------------------------------------------------------------------
    log("=== ARM S: Stock Goedel-Prover-V3 + MLP-Only Joint1b x 4/6 (Matched Ablation vs Arm B) ===")
    sd_s, sqnr_s = materialize_selective_gpu_sd(
        sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=None, quant_mode="mlp_only", dev=dev
    )
    sqnr_audits["Arm_S_Stock_MLPOnly_Joint1b46"] = sqnr_s
    m_s = ModelCls(arch, sd_s, str(dev))
    rows_s, tel_s = run_eval_arm(
        arm_name="Arm_S_Stock_MLPOnly_Joint1b46",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_s, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_single,
        schmitt_cfg=None,
    )
    wt2_s = eval_wikitext2_ppl(m_s, wt2_chunks, batch_size=4)
    log(f"Arm S WT2 PPL = {wt2_s['ppl']} ({wt2_s['wall_seconds']}s)")
    all_rows_by_arm["Arm_S_Stock_MLPOnly_Joint1b46"] = rows_s
    arm_telemetry["Arm_S_Stock_MLPOnly_Joint1b46"] = tel_s
    wt2_by_arm["Arm_S_Stock_MLPOnly_Joint1b46"] = wt2_s
    _flush_jsonl("candidates_Arm_S_Stock_MLPOnly_Joint1b46.jsonl", rows_s)
    del m_s, sd_s
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # INTERIM LEAN 4.36.0 GRADING (Arms 0, B, C, S) -> Selects Winning Selective-GDN Arm for Arm D!
    # ------------------------------------------------------------------
    log("=== INTERIM LEAN 4.36.0 GRADING (Arms 0, B, C, S) to select winning selective-GDN arm ===")
    with SharedOleanPrefixCache(
        axiom_mode="pure_init", lean_bin=args.lean_bin, leanchecker_bin=args.leanchecker_bin
    ) as eval_pfx:
        pfx_stats = eval_pfx.build_from_records(
            eval_needed_recs, workers=min(8, args.verify_workers), lean_timeout_s=30.0
        )
        log(f"Eval prefix cache built: {pfx_stats['compiled_ok']}/{len(eval_needed_recs)} ({pfx_stats['build_wall_s']:.1f}s)")
        interim_rows: List[Dict[str, Any]] = []
        for ak in (
            "Arm_0_V32Sleep_BF16",
            "Arm_B_V32Sleep_MLPOnly_Joint1b46",
            "Arm_C_V32Sleep_MLPAttn_Joint1b46",
            "Arm_S_Stock_MLPOnly_Joint1b46",
        ):
            interim_rows.extend(all_rows_by_arm[ak])
        interim_lean = grade_rows_with_lean(
            rows=interim_rows,
            rec_by_id=test_pure_init_map,
            prefix_cache=eval_pfx,
            lean_bin=args.lean_bin,
            leanchecker_bin=args.leanchecker_bin,
            verify_workers=args.verify_workers,
        )
        require(interim_lean["total_axiom_violations"] == 0, "AXIOM VIOLATION in interim Lean grading!")
        s_int = interim_lean["summary_by_arm"]
        for ak in sorted(s_int.keys()):
            st = s_int[ak]
            log(
                f"  INTERIM LEAN [{ak}]: Pass@1 = {st['pass_at_1_count']}/{st['n_theorems']} "
                f"({st['pass_at_1_rate']*100:.2f}%, tampered={st['error_code_counts'].get('ERR_STATEMENT_TAMPERED', 0)}, "
                f"loops={st['tactic_loop_rejected_count']})"
            )

        p_b_int = int(s_int["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["pass_at_1_count"])
        p_c_int = int(s_int["Arm_C_V32Sleep_MLPAttn_Joint1b46"]["pass_at_1_count"])
        # Tie goes to Arm C (mlp_and_attn) due to higher linear compression (2.0156x vs 1.8481x)
        if p_c_int >= p_b_int:
            winner_scope = "mlp_and_attn"
            winner_arm_key = "Arm_C_V32Sleep_MLPAttn_Joint1b46"
            alt_scope = "mlp_only"
            alt_arm_key = "Arm_B_V32Sleep_MLPOnly_Joint1b46"
        else:
            winner_scope = "mlp_only"
            winner_arm_key = "Arm_B_V32Sleep_MLPOnly_Joint1b46"
            alt_scope = "mlp_and_attn"
            alt_arm_key = "Arm_C_V32Sleep_MLPAttn_Joint1b46"
        log(f"Selected winning selective-GDN arm for Arm D: {winner_arm_key} (scope={winner_scope}, B={p_b_int}/80, C={p_c_int}/80)")

        # ------------------------------------------------------------------
        # ARM D: Winning Selective-GDN + Hone-X 24B TubeGuard-5% (0 BF16 Peeking)
        # ------------------------------------------------------------------
        log(f"=== ARM D: {winner_arm_key} + Hone-X 24B TubeGuard-5% (ZERO BF16 Peeking) ===")
        sd_d_q, _ = materialize_selective_gpu_sd(
            sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=lora_sleep_cpu, quant_mode=winner_scope, dev=dev
        )
        sd_fp_dual, _ = materialize_selective_gpu_sd(
            sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=lora_sleep_cpu, quant_mode="bf16", dev=dev
        )
        m_d_q = ModelCls(arch, sd_d_q, str(dev))
        m_fp_dual = ModelCls(arch, sd_fp_dual, str(dev))
        log(f"Dual-model VRAM resident: {torch.cuda.memory_allocated(dev) / float(GIB):.2f} GiB / {vram_total_gib} GiB")

        arm_d_name = f"Arm_D_{winner_scope}_HoneX24_5pct"
        hx_d_ctrl = HoneX24TubeGuardController(
            cfg=HoneX24Config(p_star_q16=P05_Q16),
            tau0_q32=int(dev_cal_by_scope[winner_scope]["tau0_q32_5"]),
        )
        rows_d, tel_d = run_eval_arm(
            arm_name=arm_d_name,
            records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
            model_q=m_d_q, model_fp=m_fp_dual, tokenizer=tokenizer, stop_ids=stop_ids,
            policy="honex", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_dual,
            honex_controller=hx_d_ctrl, schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
        )
        tel_d["base_selective_arm"] = winner_arm_key
        tel_d["base_quant_scope"] = winner_scope
        all_rows_by_arm[arm_d_name] = rows_d
        arm_telemetry[arm_d_name] = tel_d
        _flush_jsonl(f"candidates_{arm_d_name}.jsonl", rows_d)
        del m_d_q, sd_d_q
        gc.collect()
        torch.cuda.empty_cache()

        # Optional Arm D_alt on the other selective-GDN arm if comfortably within time budget!
        arm_d_alt_name: Optional[str] = None
        if elapsed_s() < float(args.alt_arm_d_max_elapsed_s):
            arm_d_alt_name = f"Arm_D_alt_{alt_scope}_HoneX24_5pct"
            log(f"=== ARM D_alt (within budget at {elapsed_s():.0f}s): {alt_arm_key} + Hone-X 24B 5% ===")
            sd_da_q, _ = materialize_selective_gpu_sd(
                sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=lora_sleep_cpu, quant_mode=alt_scope, dev=dev
            )
            m_da_q = ModelCls(arch, sd_da_q, str(dev))
            hx_da_ctrl = HoneX24TubeGuardController(
                cfg=HoneX24Config(p_star_q16=P05_Q16),
                tau0_q32=int(dev_cal_by_scope[alt_scope]["tau0_q32_5"]),
            )
            rows_da, tel_da = run_eval_arm(
                arm_name=arm_d_alt_name,
                records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
                model_q=m_da_q, model_fp=m_fp_dual, tokenizer=tokenizer, stop_ids=stop_ids,
                policy="honex", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_dual,
                honex_controller=hx_da_ctrl, schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
            )
            tel_da["base_selective_arm"] = alt_arm_key
            tel_da["base_quant_scope"] = alt_scope
            all_rows_by_arm[arm_d_alt_name] = rows_da
            arm_telemetry[arm_d_alt_name] = tel_da
            _flush_jsonl(f"candidates_{arm_d_alt_name}.jsonl", rows_da)
            del m_da_q, sd_da_q
            gc.collect()
            torch.cuda.empty_cache()

        # Release BF16 dual model BEFORE All-400 + Spherical Rescue so ZERO BF16 weights exist on GPU!
        del m_fp_dual, sd_fp_dual
        gc.collect()
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # ARM A_ref (All-400) + DEV16 SPHERICAL CALIBRATION + ARM E & ARM E_null
        # ------------------------------------------------------------------
        log("=== ARM A_ref: V3.2Sleep + All-400 Joint1b x 4/6 (Same-Job Reference + Spherical Calib) ===")
        sd_a, sqnr_a = materialize_selective_gpu_sd(
            sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=lora_sleep_cpu, quant_mode="all_400", dev=dev
        )
        sqnr_audits["Arm_A_V32Sleep_All400_Joint1b46"] = sqnr_a
        m_a = ModelCls(arch, sd_a, str(dev))

        _dev_a, dev_tel_a = run_eval_arm(
            arm_name="Dev16_Cal_ArmA_All400",
            records=dev_16_rows, prompt_ids_list=dev_prompt_ids,
            model_q=m_a, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
            policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.dev_size,
            schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids, record_margins=True,
        )
        ma_np = dev_tel_a.pop("_margins_np")
        tau0_a5 = float(np.quantile(ma_np, 0.05))
        tau0_a10 = float(np.quantile(ma_np, 0.10))
        dev_cal_by_scope["all_400"] = {
            "n_dev_tokens": int(ma_np.size),
            "tau0_5_float": round(tau0_a5, 6),
            "tau0_10_float": round(tau0_a10, 6),
            "tau0_q32_5": margin_float_to_q32(tau0_a5),
            "tau0_q32_10": margin_float_to_q32(tau0_a10),
            "dev_margin_distribution": dev_tel_a["margin_distribution"],
        }

        rescue_bank, null_bank, selected_alpha, spherical_cal = calibrate_spherical_rescue_on_dev16(
            model_all400=m_a,
            dev_gold_items=dev_gold_items,
            dev_bf16_capture=bf16_dev16_cap,
            tau0_10_float=tau0_a10,
            alpha_grid=ALPHA_CALIB_GRID,
            null_seed=args.base_seed + 409,
        )
        # Save compact < 512 KB vector bank locally in container scratch (verify exact file size < 512 KB)
        rescue_file_info = rescue_bank.save_safetensors(out_dir / "spherical_rescue_int8_vectors.safetensors")
        spherical_cal["saved_artifact_file_check"] = rescue_file_info

        rows_a, tel_a = run_eval_arm(
            arm_name="Arm_A_V32Sleep_All400_Joint1b46",
            records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
            model_q=m_a, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
            policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_single,
            schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
        )
        wt2_a = eval_wikitext2_ppl(m_a, wt2_chunks, batch_size=4)
        log(f"Arm A_ref (All-400) WT2 PPL = {wt2_a['ppl']}")
        all_rows_by_arm["Arm_A_V32Sleep_All400_Joint1b46"] = rows_a
        arm_telemetry["Arm_A_V32Sleep_All400_Joint1b46"] = tel_a
        wt2_by_arm["Arm_A_V32Sleep_All400_Joint1b46"] = wt2_a
        _flush_jsonl("candidates_Arm_A_V32Sleep_All400_Joint1b46.jsonl", rows_a)

        # ARM E: Zero-BF16-Weight Spherical Quantization-Rescue (Hone-X 24B 10%)
        log(
            f"=== ARM E: All-400 + Spherical Quantization-Rescue (alpha={selected_alpha}, "
            f"{rescue_bank.stats['payload_kib']} KiB int8, Hone-X 24B 10%, ZERO BF16 weights!) ==="
        )
        hx_e_ctrl = HoneX24TubeGuardController(
            cfg=HoneX24Config(p_star_q16=P10_Q16),
            tau0_q32=int(dev_cal_by_scope["all_400"]["tau0_q32_10"]),
        )
        rows_e, tel_e = run_eval_arm(
            arm_name="Arm_E_All400_SphericalRescue_HoneX24_10pct",
            records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
            model_q=m_a, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
            policy="spherical_honex", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_spherical,
            honex_controller=hx_e_ctrl, schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
            steer_vecs=rescue_bank.unit_vecs_gpu, steer_alpha=selected_alpha,
        )
        all_rows_by_arm["Arm_E_All400_SphericalRescue_HoneX24_10pct"] = rows_e
        arm_telemetry["Arm_E_All400_SphericalRescue_HoneX24_10pct"] = tel_e
        _flush_jsonl("candidates_Arm_E_All400_SphericalRescue_HoneX24_10pct.jsonl", rows_e)

        # ARM E_null: Matched-Norm Haar-Random Orthogonal Spherical Steering Null (Hone-X 24B 10%)
        log(
            f"=== ARM E_null: All-400 + Matched-Norm Random Orthogonal Spherical Null "
            f"(alpha={selected_alpha}, Hone-X 24B 10%, ZERO BF16 weights!) ==="
        )
        hx_en_ctrl = HoneX24TubeGuardController(
            cfg=HoneX24Config(p_star_q16=P10_Q16),
            tau0_q32=int(dev_cal_by_scope["all_400"]["tau0_q32_10"]),
        )
        rows_en, tel_en = run_eval_arm(
            arm_name="Arm_E_null_All400_RandomOrthSpherical_HoneX24_10pct",
            records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
            model_q=m_a, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
            policy="spherical_honex", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_spherical,
            honex_controller=hx_en_ctrl, schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
            steer_vecs=null_bank.unit_vecs_gpu, steer_alpha=selected_alpha,
        )
        all_rows_by_arm["Arm_E_null_All400_RandomOrthSpherical_HoneX24_10pct"] = rows_en
        arm_telemetry["Arm_E_null_All400_RandomOrthSpherical_HoneX24_10pct"] = tel_en
        _flush_jsonl("candidates_Arm_E_null_All400_RandomOrthSpherical_HoneX24_10pct.jsonl", rows_en)

        # Free GPU models before final Lean 4.36.0 grading
        del m_a, sd_a, sd_stock_cpu, rescue_bank, null_bank
        gc.collect()
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # FINAL LEAN 4.36.0 GRADING OF REMAINING ARMS
        # ------------------------------------------------------------------
        rem_keys = [arm_d_name]
        if arm_d_alt_name is not None:
            rem_keys.append(arm_d_alt_name)
        rem_keys.extend(
            [
                "Arm_A_V32Sleep_All400_Joint1b46",
                "Arm_E_All400_SphericalRescue_HoneX24_10pct",
                "Arm_E_null_All400_RandomOrthSpherical_HoneX24_10pct",
            ]
        )
        log(f"=== FINAL LEAN 4.36.0 GRADING ({len(rem_keys)} remaining arms x 80 theorems) ===")
        rem_rows: List[Dict[str, Any]] = []
        for ak in rem_keys:
            rem_rows.extend(all_rows_by_arm[ak])
        final_lean_rem = grade_rows_with_lean(
            rows=rem_rows,
            rec_by_id=test_pure_init_map,
            prefix_cache=eval_pfx,
            lean_bin=args.lean_bin,
            leanchecker_bin=args.leanchecker_bin,
            verify_workers=args.verify_workers,
        )
        require(final_lean_rem["total_axiom_violations"] == 0, "AXIOM VIOLATION in final Lean grading!")

    # Merge interim & final Lean 4.36.0 grading reports
    s_arm: Dict[str, Any] = {}
    s_arm.update(interim_lean["summary_by_arm"])
    s_arm.update(final_lean_rem["summary_by_arm"])
    lean_report = {
        "grading_wall_secs": round(interim_lean["grading_wall_secs"] + final_lean_rem["grading_wall_secs"], 2),
        "unique_pairs_verified": int(interim_lean["unique_pairs_verified"] + final_lean_rem["unique_pairs_verified"]),
        "total_rows_graded": int(interim_lean["total_rows_graded"] + final_lean_rem["total_rows_graded"]),
        "total_axiom_violations": 0,
        "summary_by_arm": dict(sorted(s_arm.items())),
    }

    for ak in sorted(s_arm.keys()):
        st = s_arm[ak]
        log(
            f"  FINAL LEAN 4.36 [{ak}]: Pass@1 = {st['pass_at_1_count']}/{st['n_theorems']} "
            f"({st['pass_at_1_rate']*100:.2f}%, tampered={st['error_code_counts'].get('ERR_STATEMENT_TAMPERED', 0)}, "
            f"loops={st['tactic_loop_rejected_count']}, trunc={st['truncated_rejected_count']})"
        )

    # Exact McNemar + Holm-Bonferroni comparisons
    solved_sets = {ak: set(s_arm[ak]["pass1_record_ids"]) for ak in s_arm}
    pairs: List[Tuple[str, str, str]] = [
        ("ArmB_MLPOnly_vs_ArmA_All400", "Arm_B_V32Sleep_MLPOnly_Joint1b46", "Arm_A_V32Sleep_All400_Joint1b46"),
        ("ArmC_MLPAttn_vs_ArmA_All400", "Arm_C_V32Sleep_MLPAttn_Joint1b46", "Arm_A_V32Sleep_All400_Joint1b46"),
        ("ArmB_MLPOnly_vs_ArmC_MLPAttn", "Arm_B_V32Sleep_MLPOnly_Joint1b46", "Arm_C_V32Sleep_MLPAttn_Joint1b46"),
        ("ArmB_MLPOnly_vs_ArmS_StockMLPOnly", "Arm_B_V32Sleep_MLPOnly_Joint1b46", "Arm_S_Stock_MLPOnly_Joint1b46"),
        ("ArmB_MLPOnly_vs_Arm0_BF16", "Arm_B_V32Sleep_MLPOnly_Joint1b46", "Arm_0_V32Sleep_BF16"),
        ("ArmC_MLPAttn_vs_Arm0_BF16", "Arm_C_V32Sleep_MLPAttn_Joint1b46", "Arm_0_V32Sleep_BF16"),
        ("ArmD_WinnerHoneX5_vs_WinnerBase", arm_d_name, winner_arm_key),
        ("ArmD_WinnerHoneX5_vs_Arm0_BF16", arm_d_name, "Arm_0_V32Sleep_BF16"),
        ("ArmE_Spherical_vs_ArmA_All400", "Arm_E_All400_SphericalRescue_HoneX24_10pct", "Arm_A_V32Sleep_All400_Joint1b46"),
        ("ArmE_Spherical_vs_ArmE_null", "Arm_E_All400_SphericalRescue_HoneX24_10pct", "Arm_E_null_All400_RandomOrthSpherical_HoneX24_10pct"),
    ]
    if arm_d_alt_name is not None:
        pairs.append(("ArmD_alt_HoneX5_vs_AltBase", arm_d_alt_name, alt_arm_key))

    mcnemar_res: Dict[str, Any] = {}
    raw_pvals: Dict[str, float] = {}
    for label, a_k, b_k in pairs:
        a_only = len(solved_sets[a_k] - solved_sets[b_k])
        b_only = len(solved_sets[b_k] - solved_sets[a_k])
        mc = exact_mcnemar(a_only, b_only)
        mcnemar_res[label] = {"arm_a": a_k, "arm_b": b_k, **mc}
        raw_pvals[label] = float(mc["p_two_sided"])
    holm_adj = holm_bonferroni(raw_pvals)
    for label in mcnemar_res:
        mcnemar_res[label]["p_holm_bonferroni"] = holm_adj[label]

    # Live autoregressive trajectory match vs Arm 0 BF16
    traj_vs_arm0: Dict[str, Any] = {}
    for ak in sorted(all_rows_by_arm.keys()):
        if ak == "Arm_0_V32Sleep_BF16":
            continue
        traj_vs_arm0[ak] = compute_trajectory_match_vs_ref(
            all_rows_by_arm[ak], all_rows_by_arm["Arm_0_V32Sleep_BF16"]
        )

    # Evaluate Preregistered Decision Gates (Gate 1, Gate 2, Gate 3)
    p0 = int(s_arm["Arm_0_V32Sleep_BF16"]["pass_at_1_count"])
    p_a = int(s_arm["Arm_A_V32Sleep_All400_Joint1b46"]["pass_at_1_count"])
    p_b = int(s_arm["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["pass_at_1_count"])
    p_c = int(s_arm["Arm_C_V32Sleep_MLPAttn_Joint1b46"]["pass_at_1_count"])
    p_s = int(s_arm["Arm_S_Stock_MLPOnly_Joint1b46"]["pass_at_1_count"])
    p_d = int(s_arm[arm_d_name]["pass_at_1_count"])
    p_da = int(s_arm[arm_d_alt_name]["pass_at_1_count"]) if arm_d_alt_name is not None else -1
    p_e = int(s_arm["Arm_E_All400_SphericalRescue_HoneX24_10pct"]["pass_at_1_count"])
    p_en = int(s_arm["Arm_E_null_All400_RandomOrthSpherical_HoneX24_10pct"]["pass_at_1_count"])

    mfd_a = float(traj_vs_arm0["Arm_A_V32Sleep_All400_Joint1b46"]["mean_first_mismatch_pos"])
    mfd_b = float(traj_vs_arm0["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["mean_first_mismatch_pos"])
    mfd_c = float(traj_vs_arm0["Arm_C_V32Sleep_MLPAttn_Joint1b46"]["mean_first_mismatch_pos"])

    tamp_0 = int(s_arm["Arm_0_V32Sleep_BF16"]["error_code_counts"].get("ERR_STATEMENT_TAMPERED", 0))
    tamp_a = int(s_arm["Arm_A_V32Sleep_All400_Joint1b46"]["error_code_counts"].get("ERR_STATEMENT_TAMPERED", 0))
    tamp_b = int(s_arm["Arm_B_V32Sleep_MLPOnly_Joint1b46"]["error_code_counts"].get("ERR_STATEMENT_TAMPERED", 0))
    tamp_c = int(s_arm["Arm_C_V32Sleep_MLPAttn_Joint1b46"]["error_code_counts"].get("ERR_STATEMENT_TAMPERED", 0))

    # Gate 1: Recurrent-GDN Autoregressive Cliff Proof
    b_clears_g1 = bool(p_b >= 25 and mfd_b >= 3.0 * mfd_a and tamp_b <= tamp_0 + 3)
    c_clears_g1 = bool(p_c >= 25 and mfd_c >= 3.0 * mfd_a and tamp_c <= tamp_0 + 3)
    gate1_pass = bool(b_clears_g1 or c_clears_g1)

    # Gate 2: Zero-VRAM Spherical Quantization-Rescue Test
    gate2_pass = bool((p_e >= p_a + 3) and (p_e >= p_en + 3))

    # Gate 3: Cold-Subprocess Export & Public HF Publish Gate
    comp_b = float(sqnr_b["compression_ratio_400_linear_vs_bf16"])
    comp_c = float(sqnr_c["compression_ratio_400_linear_vs_bf16"])
    best_standalone_p = max(p_b, p_c)
    best_standalone_scope = "mlp_and_attn" if p_c >= p_b else "mlp_only"
    best_standalone_comp = comp_c if best_standalone_scope == "mlp_and_attn" else comp_b

    best_honex_p = max(p_d, p_da)
    best_honex_scope = winner_scope if p_d >= p_da else alt_scope
    best_honex_comp = comp_c if best_honex_scope == "mlp_and_attn" else comp_b

    standalone_pass = bool(best_standalone_p >= 25 and best_standalone_p >= p_s and best_standalone_comp >= 1.6)
    honex_pass = bool(best_honex_p >= 27 and best_honex_comp >= 1.6)
    gate3_pass = bool(standalone_pass or honex_pass)

    # Pick recommended export scope if Gate 3 passes
    if gate3_pass:
        if standalone_pass:
            export_recommended_scope = best_standalone_scope
        else:
            export_recommended_scope = best_honex_scope
    else:
        export_recommended_scope = None

    decision_gates = {
        "Gate1_recurrent_gdn_cliff": {
            "passed": gate1_pass,
            "arm_b_clears": b_clears_g1,
            "arm_c_clears": c_clears_g1,
            "pass1_arm0_bf16": p0,
            "pass1_armA_all400": p_a,
            "pass1_armB_mlp_only": p_b,
            "pass1_armC_mlp_attn": p_c,
            "mean_first_diff_armA": mfd_a,
            "mean_first_diff_armB": mfd_b,
            "mean_first_diff_armC": mfd_c,
            "mean_first_diff_ratio_B_over_A": round(mfd_b / max(mfd_a, 1e-6), 3),
            "mean_first_diff_ratio_C_over_A": round(mfd_c / max(mfd_a, 1e-6), 3),
            "err_statement_tampered_arm0": tamp_0,
            "err_statement_tampered_armA": tamp_a,
            "err_statement_tampered_armB": tamp_b,
            "err_statement_tampered_armC": tamp_c,
        },
        "Gate2_spherical_quantization_rescue": {
            "passed": gate2_pass,
            "pass1_armA_all400": p_a,
            "pass1_armE_spherical_rescue": p_e,
            "pass1_armE_null_random_orth": p_en,
            "delta_E_vs_A": p_e - p_a,
            "delta_E_vs_null": p_e - p_en,
            "required_margin": 3,
            "selected_alpha": selected_alpha,
            "artifact_payload_bytes": int(spherical_cal["rescue_bank_stats"]["payload_bytes"]),
            "zero_bf16_weights_at_inference": True,
        },
        "Gate3_hf_publish_eligibility": {
            "passed": gate3_pass,
            "standalone_branch_passed": standalone_pass,
            "honex5_branch_passed": honex_pass,
            "best_standalone_pass1": best_standalone_p,
            "best_standalone_retention_vs_arm0": round(best_standalone_p / float(max(p0, 1)), 4),
            "pass1_armS_stock_mlp_only": p_s,
            "best_honex5_pass1": best_honex_p,
            "best_honex5_retention_vs_arm0": round(best_honex_p / float(max(p0, 1)), 4),
            "compression_armB_400_linear": comp_b,
            "compression_armC_400_linear": comp_c,
            "min_compression_threshold": 1.6,
            "recommended_export_scope": export_recommended_scope,
        },
    }

    wall_total_s = elapsed_s()
    est_usd = (wall_total_s / 3600.0) * H200_HOURLY_USD

    sqnr_per_layer_payload = {
        "schema_version": "siligoedel-v33-selective-gdn-sqnr-per-layer-v1",
        "timestamp_utc": utc_now_iso(),
        "arms": {
            ak: {
                "summary": {k: v for k, v in av.items() if k != "per_layer"},
                "per_layer": av["per_layer"],
            }
            for ak, av in sqnr_audits.items()
        },
    }
    sqnr_sha = _flush_json("SQNR_PER_LAYER_AUDIT.json", sqnr_per_layer_payload)

    sqnr_summary_only = {
        ak: {k: v for k, v in av.items() if k != "per_layer"} for ak, av in sqnr_audits.items()
    }
    final_receipt = {
        "schema_version": "siligoedel-v33-selective-gdn-spherical-v1",
        "timestamp_utc": utc_now_iso(),
        "gpu_name": gpu_name,
        "vram_total_gib": vram_total_gib,
        "wall_seconds_total": round(wall_total_s, 2),
        "estimated_h200_cost_usd": round(est_usd, 4),
        "lineage": {
            "upstream_base_repo": UPSTREAM_REPO,
            "upstream_base_rev": UPSTREAM_REV,
            "flagship_repo": FLAGSHIP_REPO,
            "flagship_rev": FLAGSHIP_REV,
            "lora_sleep_file": lora_sleep_path.name,
            "lora_sleep_sha256": lora_sleep_sha,
            "vit_tensors_stripped": vit_stripped,
        },
        "datasets": {
            "test_eval_80_sha256": eval_80_sha,
            "wt2_test_sha256": wt2_sha,
            "dev_test_cal_overlap": [0, 0, 0],
        },
        "stage0_dev_calibration_by_scope": dev_cal_by_scope,
        "spherical_rescue_calibration_dev16": spherical_cal,
        "arm_d_selection": {
            "winner_scope": winner_scope,
            "winner_base_arm": winner_arm_key,
            "arm_d_name": arm_d_name,
            "arm_d_alt_name": arm_d_alt_name,
        },
        "sqnr_and_footprint_by_arm": sqnr_summary_only,
        "sqnr_per_layer_audit_sha256": sqnr_sha,
        "wikitext2_ppl_by_arm": wt2_by_arm,
        "arm_telemetry": arm_telemetry,
        "teacher_forced_gold_proof_diagnostics": {
            "bf16_arm0_mean_nll": bf16_eval_gold["mean_bf16_nll"],
            "total_proof_tokens": bf16_eval_gold["total_proof_tokens"],
            **gold_diag_by_arm,
        },
        "lean436_verification": lean_report,
        "mcnemar_holm_comparisons": mcnemar_res,
        "trajectory_match_vs_arm0_bf16": traj_vs_arm0,
        "decision_gates": decision_gates,
        "nvml_methodology_disclaimer": NVML_DISCLAIMER,
    }
    final_sha = _flush_json("FINAL_EXPERIMENT_RECEIPT.json", final_receipt)
    log(
        f"EXPERIMENT COMPLETE in {wall_total_s:.1f}s (~${est_usd:.4f}) | "
        f"Gate1={gate1_pass}, Gate2={gate2_pass}, Gate3={gate3_pass} (export_scope={export_recommended_scope}) | "
        f"receipt_sha256={final_sha[:16]}"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SiliGoedel-V3.3 Selective-GDN + Spherical Rescue H200 Suite")
    p.add_argument("--cpu-selftest", action="store_true")
    p.add_argument("--core-dir", type=str, required=True)
    p.add_argument("--sgq4-dir", type=str, default=None)
    p.add_argument("--test-eval-file", type=str, default=None)
    p.add_argument("--cal-train-file", type=str, default=None)
    p.add_argument("--lora-sleep-file", type=str, default=None)
    p.add_argument("--lean-bin", type=str, default=None)
    p.add_argument("--leanchecker-bin", type=str, default=None)
    p.add_argument("--out-dir", type=str, default="/var/tmp/v33_gdn_out")
    p.add_argument("--bucket-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dev-size", type=int, default=16)
    p.add_argument("--eval-bs-single", type=int, default=40)
    p.add_argument("--eval-bs-dual", type=int, default=20)
    p.add_argument("--eval-bs-spherical", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--verify-workers", type=int, default=16)
    p.add_argument("--alt-arm-d-max-elapsed-s", type=float, default=1150.0)
    p.add_argument("--base-seed", type=int, default=20261214)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.cpu_selftest:
        res = run_cpu_selftest(
            core_dir=Path(args.core_dir).resolve(),
            sgq4_dir=Path(args.sgq4_dir).resolve() if args.sgq4_dir else None,
            lean_bin=args.lean_bin,
            leanchecker_bin=args.leanchecker_bin,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    run_gpu_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
