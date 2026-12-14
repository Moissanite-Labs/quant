#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Controlled 7-Arm (+ Stock BF16 Anchor) Live Autoregressive Lean 4.36.0 Experiment:
Stacking Joint1b x 4/6 NVFP4 (5.5625 bpw) + Hone-X 24B Zero-Float Causal TubeGuard
directly onto SiliGoedel-V3.2 Sleep-Consolidated (WT-NREM + USWS-MLP) + Schmitt.

Arms on held-out test_eval_80 (80 Pure-Init Lean 4.36.0 theorems, greedy Pass@1,
max_new_tokens=384, leanchecker --fresh [], zero BF16 peeking on all quantized/guarded arms):
  - Arm 0s (Diagnostic Stock BF16)       : PrincetonPLI/Goedel-Prover-V3 BF16 (no LoRA, no Schmitt)
  - Arm 0  (SiliGoedel-V3.2Sleep BF16)   : W_stock + dW_LoRA_sleep BF16 + Schmitt (upper reference)
  - Arm 1  (Stock + Joint1b x 4/6)       : W_stock + Joint1b x 4/6 NVFP4 (5.5625 bpw, 0% esc)
  - Arm 2  (V3.2Sleep + Plain NVFP4)     : W_v32 + Plain NVFP4 (4.50 bpw, 0% esc) + Schmitt
  - Arm 3  (V3.2Sleep + Joint1b x 4/6)   : W_v32 + Joint1b x 4/6 NVFP4 (5.5625 bpw, 0% esc) + Schmitt
  - Arm 4  (Arm 3 + Hone-X 24B 5%)       : Live 24-byte zero-float causal TubeGuard (p*=5%) -> Arm 0
  - Arm 5  (Arm 3 + Hone-X 24B 10%)      : Live 24-byte zero-float causal TubeGuard (p*=10%) -> Arm 0
  - Arm 6  (Arm 3 + Random-10% Null)     : Seeded Bernoulli matched to Arm 5 empirical rate -> Arm 0

Also measures:
  - Per-layer SQNR (dB), rel_RMSE, bypass fraction, sel4 fraction across all 400 dense linear matrices
  - Held-out WikiText-2 test PPL (64 x 512 = 32,768 tokens) across BF16 & quantized arms
  - Exact margin distribution (Delta = z_(1) - z_(2)) & teacher-forced flip-recall/precision/AUROC
  - Real 10 Hz NVML GPU power & energy telemetry with variance & Landauer disclaimers
  - Exact two-sided McNemar + Holm-Bonferroni tests & preregistered kill-gate verdicts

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
from siligoedel_joint1b46_loader import (
    BPW_JOINT1B_46,
    BPW_PLAIN_NVFP4,
    PackedJoint1b46Linear,
    classify_siligoedel_v33_tensor,
    load_packed_siligoedel_v33_checkpoint,
    pack_joint1b46_tensor,
    quant_dequant_plain_nvfp4_tensor,
    save_packed_siligoedel_v33_checkpoint,
    unpack_dequant_joint1b46_tensor,
    verify_joint1b46_codec_selftest,
)

GIB = 1024 ** 3
START_MONO = time.monotonic()

UPSTREAM_REPO = "PrincetonPLI/Goedel-Prover-V3"
UPSTREAM_REV = "a3c768ef80fa584bee63777bc68eecaf6c0858ca"
FLAGSHIP_REPO = "ahrazzle/SiliGoedel-V3.2"
FLAGSHIP_REV = "06726556b10be7b54156deba9d700dd6eeca2134"
EXPECTED_TEST_EVAL_80_SHA256 = "00617c16d2552bb3e6e789ec9ee172b6e637936a4a03581190dba80cb893be24"
H200_HOURLY_USD = 5.00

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
    print(f"[V33-STACK {utc_now_iso()} | +{elapsed_s():6.1f}s] {msg}", flush=True)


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
# 1. Exact Statistical Utilities (Wilson CI, Exact McNemar, Holm-Bonferroni, AUROC)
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
    """Exact two-sided binomial McNemar test on discordant pairs (b=A_only, c=B_only)."""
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
    """Exact rank-based Mann-Whitney AUROC (higher score predicts y_true == 1)."""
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
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return round(float(auc), 6)


# ---------------------------------------------------------------------------
# 2. 10 Hz NVML Power & Energy Monitor (Trapezoidal Integration + Disclaimers)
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
# 3. Lazy-Catchup Qwen3.5 Hybrid Engine + PackedJoint1b46 + Zero-Peeking Spy
# ---------------------------------------------------------------------------


def build_lazy_catchup_joint1b46_model_class(base_cls: type) -> type:
    """Extend Qwen35TextModel with exact multi-token catchup, PackedJoint1b46Linear, and call counter."""

    class Qwen35TextModelV33(base_cls):  # type: ignore[misc,valid-type]
        def __init__(self, arch: Any, sd: Dict[str, Any], device: str) -> None:
            super().__init__(arch, sd, device)
            self.forward_call_count: int = 0
            self.forward_token_count: int = 0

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

        def forward(
            self,
            input_ids: Any,
            *,
            caches: Optional[Dict[str, Any]] = None,
            use_checkpoint: bool = False,
            pad_mask: Optional[Any] = None,
            last_only: bool = False,
        ) -> Any:
            self.forward_call_count += 1
            self.forward_token_count += int(input_ids.shape[0] * input_ids.shape[1])
            return super().forward(
                input_ids,
                caches=caches,
                use_checkpoint=use_checkpoint,
                pad_mask=pad_mask,
                last_only=last_only,
            )

    return Qwen35TextModelV33


# ---------------------------------------------------------------------------
# 4. Live Autoregressive Escalation Engine (Hone-X 24B + Schmitt + Zero Peeking)
# ---------------------------------------------------------------------------


def _quantized_margin(logits_1d: torch.Tensor) -> float:
    """Strictly inference-observable quantized margin Delta = z_(1) - z_(2)."""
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
    random_rate: Optional[float] = None,
    schmitt_cfg: Optional[Any] = None,
    protected_stop_ids: Sequence[int] = (),
    policy_seeds: Optional[Sequence[int]] = None,
    pad_id: int = 248044,
    record_margins: bool = False,
) -> Tuple[List[List[int]], Dict[str, Any]]:
    """Deterministic greedy autoregressive generation with Hone-X 24B & Schmitt stabilizer.

    Policies:
      - none   : 0% escalation (model_fp never called)
      - always : 100% escalation (exact BF16 anchor)
      - honex  : live 24-byte zero-float Hone-X causal TubeGuard (ZERO BF16 peeking!)
      - random : seeded Bernoulli(random_rate) matched-compute null
    """
    from siligoedel_v32b_core import SchmittProofLoopStabilizer

    require(policy in ("none", "always", "honex", "random"), f"Unsupported policy: {policy!r}")
    if policy != "none":
        require(model_fp is not None, f"policy={policy} requires model_fp")
    if policy == "honex":
        require(honex_controller is not None, "policy=honex requires honex_controller")
    if policy == "random":
        require(random_rate is not None and 0.0 <= random_rate <= 1.0, f"bad random_rate={random_rate}")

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

    pol_rngs: List[torch.Generator] = []
    for i in range(bsz):
        gp = torch.Generator(device="cpu")
        ps_i = int(policy_seeds[i]) if policy_seeds is not None else (77777 + i * 131)
        gp.manual_seed(ps_i & 0x7FFFFFFF)
        pol_rngs.append(gp)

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
        elif policy == "always":
            esc = True
        elif policy == "honex":
            require(honex_controller is not None, "missing honex_controller")
            esc = honex_controller.decide_and_update_margin(q_margin)  # type: ignore[union-attr]
        else:  # random
            u = float(torch.rand((), generator=pol_rngs[i], dtype=torch.float64).item())
            esc = bool(u < float(random_rate))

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

    schmitt_latches = sum(s.n_latches for s in schmitts if s is not None)
    schmitt_interventions = sum(s.n_interventions for s in schmitts if s is not None)

    meta: Dict[str, Any] = {
        "total_steps": total_steps,
        "escalated_steps": escalated_steps,
        "escalated_token_changed": escalated_token_changed,
        "fp_catchup_calls": fp_catchup_calls,
        "fp_catchup_tokens": fp_catchup_tokens,
        "nan_inf_detected": nan_inf_detected,
        "schmitt_latches": schmitt_latches,
        "schmitt_interventions": schmitt_interventions,
    }
    if record_margins:
        meta["margins"] = recorded_margins
    return gens, meta


# ---------------------------------------------------------------------------
# 5. Held-Out WikiText-2 PPL Evaluator & Lean 4.36.0 Grader
# ---------------------------------------------------------------------------


def prepare_wikitext2_chunks(tokenizer: Any, n_chunks: int = 64, seq_len: int = 512) -> Tuple[List[List[int]], str]:
    """Load Salesforce/wikitext wikitext-2-raw-v1 test split into non-overlapping stride-512 chunks."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n\n".join(str(x["text"]) for x in ds if str(x["text"]).strip())
    text_sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
    ids = list(tokenizer.encode(full_text).ids)
    require(len(ids) >= n_chunks * seq_len + 1, f"WT2 too short: {len(ids)} tokens")
    chunks = [ids[i * seq_len : (i + 1) * seq_len] for i in range(n_chunks)]
    return chunks, text_sha


def eval_wikitext2_ppl(model: Any, chunks: Sequence[Sequence[int]], batch_size: int = 4) -> Dict[str, Any]:
    """Compute exact held-out WikiText-2 test perplexity over 64 x 512 chunks (0 NaN/Inf)."""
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
            loss_sum = float(F.cross_entropy(shift_logits, shift_labels, reduction="sum").item())
            tot_nll += loss_sum
            tot_pred_toks += int(shift_labels.numel())
            del logits, shift_logits, shift_labels
    mean_nll = tot_nll / float(max(tot_pred_toks, 1))
    ppl = math.exp(mean_nll)
    return {
        "n_chunks": len(chunks),
        "seq_len": len(chunks[0]) if chunks else 0,
        "predicted_tokens": tot_pred_toks,
        "mean_nll": round(mean_nll, 6),
        "ppl": round(ppl, 6),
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
    """Grade all candidate proofs live via Lean 4.36.0 + leanchecker --fresh [] (0 axioms)."""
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


# ---------------------------------------------------------------------------
# 6. Teacher-Forced Gold-Proof Flip-Recall / Precision / AUROC Diagnostics
# ---------------------------------------------------------------------------


def build_gold_proof_sequences(
    eval_80_rows: Sequence[Dict[str, Any]],
    test_pure_init_map: Mapping[str, Dict[str, Any]],
    tokenizer: Any,
    max_seq_tokens: int = 1200,
) -> List[Dict[str, Any]]:
    from siligoedel_v32b_core import format_pure_init_completed_theorem, format_pure_init_eval_prompt

    items: List[Dict[str, Any]] = []
    for rec in eval_80_rows:
        rid = str(rec["record_id"])
        full_rec = test_pure_init_map[rid]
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


def capture_bf16_gold_proof_top1(model_fp: Any, items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Capture BF16 Arm 0 top-1 token IDs & margins on gold proofs (lightweight, < 2 MB RAM)."""
    dev = model_fp.device
    top1_list: List[np.ndarray] = []
    margin_list: List[np.ndarray] = []
    nll_list: List[np.ndarray] = []
    with torch.no_grad():
        for item in items:
            ids_t = torch.tensor([item["input_ids"]], dtype=torch.int64, device=dev)
            logits = model_fp.forward(ids_t, caches=None, last_only=False)[0]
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
    return {
        "bf16_top1": top1_list,
        "bf16_margin": margin_list,
        "bf16_nll": nll_list,
        "total_proof_tokens": tot_tok,
        "mean_bf16_nll": round(float(np.mean(np.concatenate(nll_list))), 6),
    }


def eval_quant_gold_proof_flips(
    *,
    model_q: Any,
    items: Sequence[Dict[str, Any]],
    bf16_ref: Mapping[str, Any],
    tau0_q32_5: int,
    tau0_q32_10: int,
    seed: int = 20261214,
) -> Dict[str, Any]:
    """Measure exact teacher-forced top-1 flips vs Arm 0 BF16, AUROC, and Hone-X 24B flip-recall/precision."""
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

    hx5 = _replay_honex(P05_Q16, tau0_q32_5)
    hx10 = _replay_honex(P10_Q16, tau0_q32_10)

    rng = np.random.default_rng(seed)
    rand_mask = (rng.random(n_tok) < float(hx10["escalation_rate"])).astype(np.int64)
    n_rand = int(np.sum(rand_mask))
    tp_rand = int(np.sum((rand_mask == 1) & (flips == 1)))
    rand_rec = tp_rand / float(n_flips) if n_flips > 0 else 0.0
    rand_prec = tp_rand / float(n_rand) if n_rand > 0 else 0.0

    q_pcts = np.quantile(margins, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
    return {
        "n_tokens": n_tok,
        "total_flips_vs_arm0_bf16": n_flips,
        "flip_rate_vs_arm0_bf16": round(flip_rate, 6),
        "mean_gold_proof_nll": round(float(np.mean(nlls)), 6),
        "neg_margin_flip_auroc": auroc,
        "margin_quantiles": {
            "p01": round(float(q_pcts[0]), 5),
            "p05": round(float(q_pcts[1]), 5),
            "p10": round(float(q_pcts[2]), 5),
            "p25": round(float(q_pcts[3]), 5),
            "p50": round(float(q_pcts[4]), 5),
            "p75": round(float(q_pcts[5]), 5),
            "p90": round(float(q_pcts[6]), 5),
            "p99": round(float(q_pcts[7]), 5),
            "mean": round(float(np.mean(margins)), 5),
        },
        "honex24_5pct_teacher_forced": hx5,
        "honex24_10pct_teacher_forced": hx10,
        "random_10pct_matched_null": {
            "escalated_tokens": n_rand,
            "escalation_rate": round(n_rand / float(max(n_tok, 1)), 6),
            "true_flips_caught": tp_rand,
            "total_flips": n_flips,
            "flip_recall": round(rand_rec, 6),
            "flip_precision": round(rand_prec, 6),
        },
    }


def compute_trajectory_match_vs_ref(
    cand_rows: Sequence[Mapping[str, Any]],
    ref_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compare live generated token trajectories of an arm against Arm 0 BF16 greedy reference."""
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
        agree = sum(1 for a, b in zip(c_ids, r_ids) if a == b)
        token_agree_num += agree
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
# 7. CPU Self-Test (Bit-Exact Joint1b46, HoneX24 Golden, Catchup, Zero-Peeking, Lean 4.36)
# ---------------------------------------------------------------------------


def run_cpu_selftest(
    *,
    core_dir: Path,
    ref_oracle_dir: Optional[Path] = None,
    sgq4_dir: Optional[Path] = None,
    lean_bin: Optional[str] = None,
    leanchecker_bin: Optional[str] = None,
) -> Dict[str, Any]:
    if str(core_dir) not in sys.path:
        sys.path.insert(0, str(core_dir))
    from siligoedel_v32b_core import GoedelArch, Qwen35TextModel, SchmittConfig

    log("1/6 Verifying Hone-X 24B golden FNV-1a parity (8 traces + 162 fshr64 vectors) ...")
    hx_res = verify_honex24_golden_parity()

    log("2/6 Verifying Joint1b x 4/6 codec pack/unpack, row-chunk & byte budget ...")
    codec_res = verify_joint1b46_codec_selftest()

    stdlib_parity: Dict[str, Any] = {"skipped": True}
    if ref_oracle_dir is not None and (ref_oracle_dir / "quant_joint1b46_core.py").is_file():
        log("3/6 Cross-checking Joint1b x 4/6 & Plain NVFP4 bit-exactness vs independent stdlib oracle ...")
        if str(ref_oracle_dir) not in sys.path:
            sys.path.insert(0, str(ref_oracle_dir))
        import quant_joint1b46_core as q_ref

        torch.manual_seed(20261214)
        blocks_t = torch.randn((32, 64), dtype=torch.float32) * 0.4
        blocks_t[:8, :32] += 1.25
        blocks_t[8:12, 3] = 7.5
        # Compare pack->unpack vs independent pure-stdlib oracle
        pk_t, _ = pack_joint1b46_tensor(blocks_t, compute_sqnr=True)
        dq_j_t = unpack_dequant_joint1b46_tensor(
            pk_t["qweight"], pk_t["scales"], pk_t["mu"], pk_t["gate_mask"],
            pk_t["gs_raw_46"], pk_t["gs_mc_46"], out_dtype=torch.float32,
        )
        dq_j_ref, _ = q_ref.quant_dequant_tensor_torch(blocks_t, "joint1b_46")
        require(torch.equal(dq_j_t, dq_j_ref), "Joint1b x 4/6 pack->unpack != reference oracle!")

        dq_p_t, _ = quant_dequant_plain_nvfp4_tensor(blocks_t, out_dtype=torch.float32)
        dq_p_ref, _ = q_ref.quant_dequant_tensor_torch(blocks_t, "plain_nvfp4")
        require(torch.equal(dq_p_t, dq_p_ref), "Plain NVFP4 != reference oracle!")

        # Also verify stdlib pure-Python parity on small blocks
        ref_check = q_ref.verify_torch_vs_stdlib_parity(n_random_blocks=64, seed=20261214)
        stdlib_parity = {"skipped": False, "zero_mismatches": True, "stdlib_blocks": ref_check["n_blocks_checked"]}
    else:
        log("3/6 Independent stdlib oracle not present in ref_oracle_dir; skipping cross-file check.")

    log("4/6 Verifying Qwen3.5 lazy-catchup, PackedJoint1b46 save/cold-reload & ZERO BF16 peeking ...")
    V33Cls = build_lazy_catchup_joint1b46_model_class(Qwen35TextModel)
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
    m_fp = V33Cls(arch, sd_fp, "cpu")
    seq_full = torch.randint(2, 95, (1, 25), dtype=torch.int64)
    with torch.no_grad():
        logits_full = m_fp.forward(seq_full, caches=None, last_only=True)
        c_inc: Dict[str, Any] = {"pos": 0, "kv": {}, "gdn": {}, "conv": {}}
        splits = [0, 7, 12, 13, 22, 25]
        out_inc = None
        for a_i, b_i in zip(splits[:-1], splits[1:]):
            out_inc = m_fp.forward(seq_full[:, a_i:b_i], caches=c_inc, last_only=True)
    diff_inc = float((logits_full - out_inc).abs().max().item())
    require(diff_inc < 1e-2, f"Lazy catchup parity failed: {diff_inc}")

    # Build packed Joint1b x 4/6 state dict + verify save & cold reload bit-exactness!
    sd_packed: Dict[str, Any] = {}
    sd_unpacked: Dict[str, Any] = {}
    for k, v in sd_fp.items():
        _grp, pol = classify_siligoedel_v33_tensor(k)
        if pol == "quant_joint1b46":
            pk, _ = PackedJoint1b46Linear.from_weight(v)
            sd_packed[k] = pk
            sd_unpacked[k] = pk.dequantize(torch.bfloat16)
        else:
            sd_packed[k] = v
            sd_unpacked[k] = v

    import tempfile

    with tempfile.TemporaryDirectory(prefix="v33_rt_") as td:
        td_path = Path(td)
        save_packed_siligoedel_v33_checkpoint(sd_packed, td_path, max_shard_bytes=200_000)
        sd_reloaded, _meta_rl = load_packed_siligoedel_v33_checkpoint(td_path, device="cpu", keep_packed_on_gpu=True)

    m_q_pk = V33Cls(arch, sd_reloaded, "cpu")
    m_q_unp = V33Cls(arch, sd_unpacked, "cpu")
    with torch.no_grad():
        l_pk = m_q_pk.forward(seq_full, caches=None, last_only=True)
        l_unp = m_q_unp.forward(seq_full, caches=None, last_only=True)
    require(torch.equal(l_pk, l_unp), "Cold-reloaded packed logits != materialized BF16 logits!")

    # Verify ZERO BF16 peeking with live Hone-X 24B + Schmitt!
    prompts = [[2, 5, 8, 11], [3, 6, 9, 12, 15, 18], [4, 7, 10, 13, 16]]
    schmitt_cfg = SchmittConfig(enabled=True)
    m_fp.forward_call_count = 0
    g_none, meta_no = generate_batch_v33(
        model_q=m_q_pk, model_fp=None, prompts_ids=prompts, max_new_tokens=12,
        stop_ids=[1], policy="none", schmitt_cfg=schmitt_cfg, protected_stop_ids=[1], pad_id=0,
    )
    require(m_fp.forward_call_count == 0 and meta_no["escalated_steps"] == 0, "BF16 called under none!")

    hx_ctrl = HoneX24TubeGuardController(cfg=HoneX24Config(p_star_q16=P10_Q16), tau0_q32=margin_float_to_q32(0.5))
    m_fp.forward_call_count = 0
    _g_hx, meta_hx = generate_batch_v33(
        model_q=m_q_pk, model_fp=m_fp, prompts_ids=prompts, max_new_tokens=12,
        stop_ids=[1], policy="honex", honex_controller=hx_ctrl,
        schmitt_cfg=schmitt_cfg, protected_stop_ids=[1], pad_id=0,
    )
    require(
        m_fp.forward_call_count == meta_hx["escalated_steps"],
        f"ZERO-PEEKING VIOLATION: calls={m_fp.forward_call_count} != esc={meta_hx['escalated_steps']}",
    )
    hx_sum = hx_ctrl.summary()
    require(hx_sum["state_bytes"] == 24 and hx_sum["unconditional_budget_theorem"]["passed"], "HoneX24 summary failed")

    log("5/6 Verifying exact statistical helpers (McNemar, Holm-Bonferroni, AUROC) ...")
    mc = exact_mcnemar(10, 0)
    require(abs(mc["p_two_sided"] - (2.0 / 1024.0)) < 1e-8, f"bad McNemar: {mc}")
    hb = holm_bonferroni({"a": 0.01, "b": 0.04})
    require(abs(hb["a"] - 0.02) < 1e-8 and abs(hb["b"] - 0.04) < 1e-8, f"bad Holm: {hb}")
    auc = compute_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    require(auc == 1.0, f"bad AUROC: {auc}")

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
        "joint1b46_codec": codec_res,
        "stdlib_oracle_parity": stdlib_parity,
        "lazy_catchup_max_abs_diff": round(diff_inc, 8),
        "cold_reload_exact_match": True,
        "zero_peeking_verified": True,
        "lean_smoke": lean_smoke,
    }


# ---------------------------------------------------------------------------
# 8. Weight Builders & Full Per-Layer SQNR Audit
# ---------------------------------------------------------------------------


def load_stock_bf16_cpu(model_dir: Path) -> Tuple[Dict[str, torch.Tensor], int]:
    """Load PrincetonPLI/Goedel-Prover-V3 text weights into CPU RAM (stripping 333 ViT tensors)."""
    from safetensors import safe_open

    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx["weight_map"]
    by_shard: Dict[str, List[str]] = {}
    vit_skipped = 0
    for name, shard in sorted(weight_map.items()):
        _grp, pol = classify_siligoedel_v33_tensor(name)
        if pol == "skip_visual":
            vit_skipped += 1
            continue
        by_shard.setdefault(shard, []).append(name)

    sd_cpu: Dict[str, torch.Tensor] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as sf:
            for k in keys:
                _grp, pol = classify_siligoedel_v33_tensor(k)
                t = sf.get_tensor(k)
                if pol == "keep_gpu_fp32":
                    sd_cpu[k] = t.to(dtype=torch.float32).contiguous()
                else:
                    sd_cpu[k] = t.to(dtype=torch.bfloat16).contiguous()
    log(f"Loaded stock BF16 text weights into CPU RAM: {len(sd_cpu)} tensors (stripped {vit_skipped} ViT tensors)")
    return sd_cpu, vit_skipped


def materialize_gpu_sd(
    *,
    sd_stock_cpu: Mapping[str, torch.Tensor],
    lora_sleep_cpu: Optional[Mapping[str, Tuple[torch.Tensor, torch.Tensor, float]]],
    quant_scheme: str,
    dev: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Build GPU-resident state dict (embed_tokens on CPU) for bf16, plain_nvfp4, or joint1b_46.

    For quantized schemes, packs/dequantizes each of the 400 dense 2D linear matrices bit-identically
    to on-the-fly packed inference while running on H200 at native cuBLAS BF16 speed.
    """
    require(quant_scheme in ("bf16", "plain_nvfp4", "joint1b_46"), f"bad scheme {quant_scheme}")
    t0 = time.monotonic()
    sd_gpu: Dict[str, torch.Tensor] = {}
    per_layer: List[Dict[str, Any]] = []
    group_acc: Dict[str, Dict[str, float]] = {}
    tot_sse = 0.0
    tot_energy = 0.0
    tot_blocks = 0
    tot_bypass = 0
    tot_sel4 = 0
    tot_params_q = 0
    tot_packed_bytes = 0
    lora_merged_count = 0

    with torch.no_grad():
        for k, v_cpu in sd_stock_cpu.items():
            grp, pol = classify_siligoedel_v33_tensor(k)
            if pol == "keep_cpu_bf16":
                sd_gpu[k] = v_cpu
                continue
            w = v_cpu.to(device=dev, non_blocking=False)
            if lora_sleep_cpu is not None and k in lora_sleep_cpu:
                a_c, b_c, sc = lora_sleep_cpu[k]
                a_g = a_c.to(device=dev, dtype=torch.float32)
                b_g = b_c.to(device=dev, dtype=torch.float32)
                w = (w.float() + float(sc) * (b_g @ a_g)).to(torch.bfloat16).contiguous()
                del a_g, b_g
                lora_merged_count += 1

            if pol == "quant_joint1b46" and quant_scheme != "bf16":
                if quant_scheme == "plain_nvfp4":
                    w_q, st = quant_dequant_plain_nvfp4_tensor(w, out_dtype=torch.bfloat16, compute_sqnr=True)
                    p_bytes = int(w.shape[0] * (w.shape[1] // 2) + w.shape[0] * (w.shape[1] // 16) + 4)
                else:
                    pk, st = pack_joint1b46_tensor(w, compute_sqnr=True)
                    w_q = unpack_dequant_joint1b46_tensor(
                        pk["qweight"], pk["scales"], pk["mu"], pk["gate_mask"],
                        pk["gs_raw_46"], pk["gs_mc_46"], out_dtype=torch.bfloat16,
                    ).contiguous()
                    p_bytes = int(st["packed_bytes"])
                    del pk
                del w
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
                tot_params_q += np_m
                tot_packed_bytes += p_bytes

                ga = group_acc.setdefault(
                    grp, {"sse": 0.0, "energy": 0.0, "blocks": 0.0, "bypass": 0.0, "sel4": 0.0, "params": 0.0, "packed_bytes": 0.0, "count": 0.0}
                )
                ga["sse"] += sse
                ga["energy"] += eng
                ga["blocks"] += float(nb)
                ga["bypass"] += float(nbyp)
                ga["sel4"] += float(nsel4)
                ga["params"] += float(np_m)
                ga["packed_bytes"] += float(p_bytes)
                ga["count"] += 1.0

                sqnr_m = 10.0 * math.log10(eng / max(sse, 1e-30))
                rel_rmse_m = math.sqrt(sse / max(eng, 1e-30))
                per_layer.append(
                    {
                        "name": k,
                        "group": grp,
                        "shape": list(w_q.shape),
                        "sqnr_db": round(sqnr_m, 4),
                        "rel_rmse": round(rel_rmse_m, 6),
                        "bypass_frac": round(nbyp / float(max(nb, 1)), 5),
                        "sel4_frac": round(nsel4 / float(max(nb, 1)), 5),
                        "packed_bytes": p_bytes,
                    }
                )
            else:
                sd_gpu[k] = w

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    summary_groups: Dict[str, Any] = {}
    for grp, ga in sorted(group_acc.items()):
        sq_g = 10.0 * math.log10(ga["energy"] / max(ga["sse"], 1e-30))
        rr_g = math.sqrt(ga["sse"] / max(ga["energy"], 1e-30))
        summary_groups[grp] = {
            "n_matrices": int(ga["count"]),
            "n_params": int(ga["params"]),
            "sqnr_db": round(sq_g, 4),
            "rel_rmse": round(rr_g, 6),
            "bypass_frac": round(ga["bypass"] / max(ga["blocks"], 1.0), 5),
            "sel4_frac": round(ga["sel4"] / max(ga["blocks"], 1.0), 5),
            "packed_bytes": int(ga["packed_bytes"]),
        }

    overall_sqnr = 10.0 * math.log10(tot_energy / max(tot_sse, 1e-30)) if tot_energy > 0 else None
    overall_rel_rmse = math.sqrt(tot_sse / max(tot_energy, 1e-30)) if tot_energy > 0 else None
    bf16_linear_bytes = tot_params_q * 2
    audit = {
        "scheme": quant_scheme,
        "lora_merged_count": lora_merged_count,
        "n_quantized_matrices": len(per_layer),
        "quantized_params": tot_params_q,
        "bf16_linear_bytes": bf16_linear_bytes,
        "packed_linear_bytes": tot_packed_bytes,
        "linear_compression_ratio_vs_bf16": round(bf16_linear_bytes / float(max(tot_packed_bytes, 1)), 4) if tot_packed_bytes > 0 else 1.0,
        "effective_bpw_linear": round((tot_packed_bytes * 8.0) / float(max(tot_params_q, 1)), 5) if tot_params_q > 0 else 16.0,
        "overall_sqnr_db": round(overall_sqnr, 4) if overall_sqnr is not None else None,
        "overall_rel_rmse": round(overall_rel_rmse, 6) if overall_rel_rmse is not None else None,
        "overall_bypass_frac": round(tot_bypass / float(max(tot_blocks, 1)), 5) if tot_blocks > 0 else None,
        "overall_sel4_frac": round(tot_sel4 / float(max(tot_blocks, 1)), 5) if tot_blocks > 0 else None,
        "by_group": summary_groups,
        "build_wall_seconds": round(time.monotonic() - t0, 2),
        "per_layer": per_layer,
    }
    log(
        f"Built GPU SD [{quant_scheme}, lora={lora_merged_count}]: "
        f"SQNR={audit['overall_sqnr_db']} dB, rel_RMSE={audit['overall_rel_rmse']}, "
        f"bypass={audit['overall_bypass_frac']}, sel4={audit['overall_sel4_frac']}, "
        f"VRAM={torch.cuda.memory_allocated(dev) / float(GIB):.2f} GiB ({audit['build_wall_seconds']}s)"
    )
    return sd_gpu, audit


# ---------------------------------------------------------------------------
# 9. Single Arm Evaluator Wrapper (10 Hz NVML + Zero-Peeking Enforcement)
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
    base_seed: int,
    honex_controller: Optional[HoneX24TubeGuardController] = None,
    random_rate: Optional[float] = None,
    schmitt_cfg: Optional[Any] = None,
    protected_stop_ids: Sequence[int] = (),
    record_margins: bool = False,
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
    tot_nan_inf = 0
    tot_schmitt_latches = 0
    tot_schmitt_interv = 0
    all_margins: List[float] = []

    n_batches = (len(encoded_sorted) + eval_bs - 1) // eval_bs
    for b_num, b0 in enumerate(range(0, len(encoded_sorted), eval_bs), start=1):
        t_b = time.perf_counter()
        batch = encoded_sorted[b0 : b0 + eval_bs]
        p_lists = [x[2] for x in batch]
        pol_seeds = [(base_seed * 2000003 + x[0] * 131) & 0x7FFFFFFF for x in batch]

        gens, meta = generate_batch_v33(
            model_q=model_q,
            model_fp=model_fp,
            prompts_ids=p_lists,
            max_new_tokens=max_new_tokens,
            stop_ids=stop_ids,
            policy=policy,
            honex_controller=honex_controller,
            random_rate=random_rate,
            schmitt_cfg=schmitt_cfg,
            protected_stop_ids=protected_stop_ids,
            policy_seeds=pol_seeds,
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
            f"esc={esc_pct:.2f}%, dt={b_dt:.1f}s, {b_toks / b_dt:.1f} tok/s, peak={pk_gib:.2f} GiB)"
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

    # Strict ZERO-PEEKING enforcement!
    if model_fp is not None:
        require(
            model_fp.forward_call_count == tot_esc,
            f"[{arm_name}] ZERO-PEEKING VIOLATION: model_fp calls={model_fp.forward_call_count} != escalated={tot_esc}",
        )
    require(tot_nan_inf == 0, f"[{arm_name}] NaN/Inf logits detected: {tot_nan_inf}")

    rows_out.sort(key=lambda r: r["record_idx"])
    telemetry: Dict[str, Any] = {
        "arm": arm_name,
        "policy": policy,
        "schmitt_enabled": bool(schmitt_cfg is not None),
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
        "zero_peeking_verified": True,
        "nan_inf_detected": tot_nan_inf,
        "schmitt_latches": tot_schmitt_latches,
        "schmitt_interventions": tot_schmitt_interv,
        "wall_seconds": round(wall_s, 2),
        "gen_tok_per_s": round(tot_gen_tokens / max(wall_s, 1e-6), 2),
        "nvml": nvml_tel,
    }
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
# 10. Full GPU Cloud Experiment Runner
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

    V33Cls = build_lazy_catchup_joint1b46_model_class(Qwen35TextModel)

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
        # Strip gen_token_ids from persisted JSONL to keep receipts compact & crisp
        slim = [{k: v for k, v in r.items() if k != "gen_token_ids"} for r in rows]
        sha = write_jsonl_atomic(out_dir / name, slim)
        if bucket_dir is not None:
            write_jsonl_atomic(bucket_dir / name, slim)
        return sha

    dev = torch.device(args.device)
    require(dev.type == "cuda" and torch.cuda.is_available(), "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    vram_total_gib = round(torch.cuda.get_device_properties(0).total_memory / float(GIB), 3)
    log(f"Starting 7-Arm (+ Stock BF16) SiliGoedel-V3.3 Stack Experiment on {gpu_name} ({vram_total_gib} GiB VRAM)")

    # 1. Verify strictly disjoint datasets (dev_val_16 vs test_eval_80 vs cal_train_128)
    eval_80_path = Path(args.test_eval_file).resolve()
    cal_128_path = Path(args.cal_train_file).resolve()
    lora_sleep_path = Path(args.lora_sleep_file).resolve()
    require(eval_80_path.is_file(), f"Missing {eval_80_path}")
    require(cal_128_path.is_file(), f"Missing {cal_128_path}")
    require(lora_sleep_path.is_file(), f"Missing {lora_sleep_path}")

    eval_80_sha = sha256_file(eval_80_path)
    require(
        eval_80_sha == EXPECTED_TEST_EVAL_80_SHA256,
        f"test_eval_80 SHA-256 mismatch: {eval_80_sha} != {EXPECTED_TEST_EVAL_80_SHA256}",
    )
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
    for ln in (sgq4_dir / "data" / "val.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = materialize_record(loads_strict_json(ln), mod_sources)
            rec["context_trimmed"] = trim_context_prefix(str(rec["context_prefix"]), max_chars=2800)
            val_by_mod.setdefault(str(rec["module_id"]), []).append(rec)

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
    gold_items = build_gold_proof_sequences(eval_80_rows, test_pure_init_map, tokenizer)
    wt2_chunks, wt2_sha = prepare_wikitext2_chunks(tokenizer, n_chunks=64, seq_len=512)
    log(f"Prepared WT2 test (64x512, sha256={wt2_sha[:16]}) & {len(gold_items)} gold proof sequences")

    # 3. Load stock BF16 text weights + sleep-consolidated V3.2 LoRA into host CPU RAM
    sd_stock_cpu, vit_stripped = load_stock_bf16_cpu(model_dir)
    lora_sleep_cpu = load_lora_safetensors(lora_sleep_path, device="cpu")
    require(len(lora_sleep_cpu) == 192, f"Expected 192 sleep LoRA adapters, got {len(lora_sleep_cpu)}")
    log(f"Loaded SiliGoedel-V3.2 sleep-consolidated LoRA: 192 adapters, sha256={lora_sleep_sha[:16]}")

    # 4. Precompile Lean 4.36.0 SharedOleanPrefixCache for test_eval_80
    eval_needed_recs = [test_pure_init_map[str(r["record_id"])] for r in eval_80_rows]

    all_rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    arm_telemetry: Dict[str, Dict[str, Any]] = {}
    wt2_by_arm: Dict[str, Dict[str, Any]] = {}
    sqnr_audits: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # ARM 0s: Diagnostic Stock BF16 (PrincetonPLI/Goedel-Prover-V3)
    # ------------------------------------------------------------------
    log("=== ARM 0s: Stock PrincetonPLI/Goedel-Prover-V3 BF16 (No LoRA, No Schmitt) ===")
    sd_0s, _ = materialize_gpu_sd(sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=None, quant_scheme="bf16", dev=dev)
    m_0s = V33Cls(arch, sd_0s, str(dev))
    rows_0s, tel_0s = run_eval_arm(
        arm_name="Arm_0s_Stock_BF16",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_0s, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_single,
        base_seed=args.base_seed, schmitt_cfg=None,
    )
    wt2_0s = eval_wikitext2_ppl(m_0s, wt2_chunks, batch_size=4)
    log(f"Arm 0s WT2 PPL = {wt2_0s['ppl']} ({wt2_0s['wall_seconds']}s)")
    all_rows_by_arm["Arm_0s_Stock_BF16"] = rows_0s
    arm_telemetry["Arm_0s_Stock_BF16"] = tel_0s
    wt2_by_arm["Arm_0s_Stock_BF16"] = wt2_0s
    _flush_jsonl("candidates_Arm_0s_Stock_BF16.jsonl", rows_0s)
    del m_0s, sd_0s
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # ARM 1: Stock PrincetonPLI/Goedel-Prover-V3 + Joint1b x 4/6 NVFP4 (0% esc)
    # ------------------------------------------------------------------
    log("=== ARM 1: Stock Goedel-Prover-V3 + Joint1b x 4/6 NVFP4 (5.5625 bpw, 0% esc) ===")
    sd_1, sqnr_1 = materialize_gpu_sd(sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=None, quant_scheme="joint1b_46", dev=dev)
    sqnr_audits["Arm_1_Stock_Joint1b46"] = sqnr_1
    m_1 = V33Cls(arch, sd_1, str(dev))
    rows_1, tel_1 = run_eval_arm(
        arm_name="Arm_1_Stock_Joint1b46",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_1, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_single,
        base_seed=args.base_seed, schmitt_cfg=None,
    )
    wt2_1 = eval_wikitext2_ppl(m_1, wt2_chunks, batch_size=4)
    log(f"Arm 1 WT2 PPL = {wt2_1['ppl']} ({wt2_1['wall_seconds']}s)")
    all_rows_by_arm["Arm_1_Stock_Joint1b46"] = rows_1
    arm_telemetry["Arm_1_Stock_Joint1b46"] = tel_1
    wt2_by_arm["Arm_1_Stock_Joint1b46"] = wt2_1
    _flush_jsonl("candidates_Arm_1_Stock_Joint1b46.jsonl", rows_1)
    del m_1, sd_1
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # ARM 0: SiliGoedel-V3.2Sleep BF16 (Upper Reference) + Gold-Proof Teacher Capture
    # ------------------------------------------------------------------
    log("=== ARM 0: SiliGoedel-V3.2Sleep BF16 (W_stock + dW_LoRA_sleep + Schmitt) ===")
    sd_0, _ = materialize_gpu_sd(sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=lora_sleep_cpu, quant_scheme="bf16", dev=dev)
    m_0 = V33Cls(arch, sd_0, str(dev))
    rows_0, tel_0 = run_eval_arm(
        arm_name="Arm_0_V32Sleep_BF16",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_0, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_single,
        base_seed=args.base_seed, schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
    )
    wt2_0 = eval_wikitext2_ppl(m_0, wt2_chunks, batch_size=4)
    bf16_gold_ref = capture_bf16_gold_proof_top1(m_0, gold_items)
    log(f"Arm 0 WT2 PPL = {wt2_0['ppl']} | Gold-proof BF16 NLL = {bf16_gold_ref['mean_bf16_nll']}")
    all_rows_by_arm["Arm_0_V32Sleep_BF16"] = rows_0
    arm_telemetry["Arm_0_V32Sleep_BF16"] = tel_0
    wt2_by_arm["Arm_0_V32Sleep_BF16"] = wt2_0
    _flush_jsonl("candidates_Arm_0_V32Sleep_BF16.jsonl", rows_0)
    del m_0, sd_0
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # ARM 2: SiliGoedel-V3.2Sleep + Plain NVFP4 (4.50 bpw, 0% esc)
    # ------------------------------------------------------------------
    log("=== ARM 2: SiliGoedel-V3.2Sleep + Plain NVFP4 (4.50 bpw, 0% esc + Schmitt) ===")
    sd_2, sqnr_2 = materialize_gpu_sd(sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=lora_sleep_cpu, quant_scheme="plain_nvfp4", dev=dev)
    sqnr_audits["Arm_2_V32Sleep_PlainNVFP4"] = sqnr_2
    m_2 = V33Cls(arch, sd_2, str(dev))
    rows_2, tel_2 = run_eval_arm(
        arm_name="Arm_2_V32Sleep_PlainNVFP4",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_2, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_single,
        base_seed=args.base_seed, schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
    )
    wt2_2 = eval_wikitext2_ppl(m_2, wt2_chunks, batch_size=4)
    log(f"Arm 2 WT2 PPL = {wt2_2['ppl']} ({wt2_2['wall_seconds']}s)")
    all_rows_by_arm["Arm_2_V32Sleep_PlainNVFP4"] = rows_2
    arm_telemetry["Arm_2_V32Sleep_PlainNVFP4"] = tel_2
    wt2_by_arm["Arm_2_V32Sleep_PlainNVFP4"] = wt2_2
    _flush_jsonl("candidates_Arm_2_V32Sleep_PlainNVFP4.jsonl", rows_2)
    # Capture Arm 2 gold-proof flip rate for diagnostic comparison (using dummy tau0 before Stage 0)
    gold_diag_arm2 = eval_quant_gold_proof_flips(
        model_q=m_2, items=gold_items, bf16_ref=bf16_gold_ref,
        tau0_q32_5=margin_float_to_q32(1.0), tau0_q32_10=margin_float_to_q32(2.0), seed=args.base_seed,
    )
    del m_2, sd_2
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # ARM 3 + STAGE 0 DEV CALIBRATION + ARMS 4, 5, 6 (Dual-Model H200)
    # ------------------------------------------------------------------
    log("=== ARM 3: SiliGoedel-V3.2Sleep + Joint1b x 4/6 NVFP4 (5.5625 bpw, 0% esc + Schmitt) ===")
    sd_3, sqnr_3 = materialize_gpu_sd(sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=lora_sleep_cpu, quant_scheme="joint1b_46", dev=dev)
    sqnr_audits["Arm_3_V32Sleep_Joint1b46"] = sqnr_3
    m_3 = V33Cls(arch, sd_3, str(dev))

    # Out-of-sample Hone-X 24B tau0 calibration on strictly disjoint dev_val_16
    log("=== STAGE 0: Out-of-Sample Hone-X 24B Calibration on Disjoint dev_val_16 ===")
    _dev_rows, dev_tel = run_eval_arm(
        arm_name="Dev16_Cal_Arm3",
        records=dev_16_rows, prompt_ids_list=dev_prompt_ids,
        model_q=m_3, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.dev_size,
        base_seed=args.base_seed, schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
        record_margins=True,
    )
    dev_margins_np = dev_tel.pop("_margins_np")
    tau0_5_float = float(np.quantile(dev_margins_np, 0.05))
    tau0_10_float = float(np.quantile(dev_margins_np, 0.10))
    tau0_q32_5 = margin_float_to_q32(tau0_5_float)
    tau0_q32_10 = margin_float_to_q32(tau0_10_float)
    dev_calibration = {
        "n_dev_theorems": len(dev_16_rows),
        "n_dev_tokens": int(dev_margins_np.size),
        "dev_test_overlap": 0,
        "tau0_5_float": round(tau0_5_float, 6),
        "tau0_10_float": round(tau0_10_float, 6),
        "tau0_q32_5": tau0_q32_5,
        "tau0_q32_10": tau0_q32_10,
        "dev_margin_distribution": dev_tel["margin_distribution"],
    }
    log(
        f"Calibrated Hone-X 24B strictly on dev_val_16 ({dev_margins_np.size} tok): "
        f"tau0_5={tau0_5_float:.5f} (q32={tau0_q32_5}), tau0_10={tau0_10_float:.5f} (q32={tau0_q32_10})"
    )

    # Evaluate Arm 3 on test_eval_80 + WT2 + teacher-forced gold-proof flip diagnostics
    rows_3, tel_3 = run_eval_arm(
        arm_name="Arm_3_V32Sleep_Joint1b46",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_3, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="none", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_single,
        base_seed=args.base_seed, schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
        record_margins=True,
    )
    tel_3.pop("_margins_np", None)
    wt2_3 = eval_wikitext2_ppl(m_3, wt2_chunks, batch_size=4)
    gold_diag_arm3 = eval_quant_gold_proof_flips(
        model_q=m_3, items=gold_items, bf16_ref=bf16_gold_ref,
        tau0_q32_5=tau0_q32_5, tau0_q32_10=tau0_q32_10, seed=args.base_seed,
    )
    log(
        f"Arm 3 WT2 PPL = {wt2_3['ppl']} | Gold flips vs Arm0 = {gold_diag_arm3['flip_rate_vs_arm0_bf16']*100:.2f}%, "
        f"AUROC = {gold_diag_arm3['neg_margin_flip_auroc']}, "
        f"HoneX-10% flip-recall = {gold_diag_arm3['honex24_10pct_teacher_forced']['flip_recall']*100:.1f}%"
    )
    all_rows_by_arm["Arm_3_V32Sleep_Joint1b46"] = rows_3
    arm_telemetry["Arm_3_V32Sleep_Joint1b46"] = tel_3
    wt2_by_arm["Arm_3_V32Sleep_Joint1b46"] = wt2_3
    _flush_jsonl("candidates_Arm_3_V32Sleep_Joint1b46.jsonl", rows_3)

    # Co-load Arm 0 BF16 onto H200 alongside Arm 3 for dual-model Arms 4, 5, 6!
    log("Co-loading Arm 0 (V3.2Sleep BF16) onto H200 alongside Arm 3 for live dual-model escalation ...")
    sd_fp_dual, _ = materialize_gpu_sd(sd_stock_cpu=sd_stock_cpu, lora_sleep_cpu=lora_sleep_cpu, quant_scheme="bf16", dev=dev)
    m_fp_dual = V33Cls(arch, sd_fp_dual, str(dev))
    log(f"Dual-model VRAM resident: {torch.cuda.memory_allocated(dev) / float(GIB):.2f} GiB / {vram_total_gib} GiB")

    # ------------------------------------------------------------------
    # ARM 4: Arm 3 + Hone-X 24B TubeGuard-5% (Live Zero-Float 24B Causal)
    # ------------------------------------------------------------------
    log("=== ARM 4: Arm 3 + Hone-X 24B TubeGuard-5% (ZERO BF16 Peeking) ===")
    hx5_ctrl = HoneX24TubeGuardController(cfg=HoneX24Config(p_star_q16=P05_Q16), tau0_q32=tau0_q32_5)
    rows_4, tel_4 = run_eval_arm(
        arm_name="Arm_4_V32Sleep_Joint1b46_HoneX24_5pct",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_3, model_fp=m_fp_dual, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="honex", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_dual,
        base_seed=args.base_seed, honex_controller=hx5_ctrl,
        schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
    )
    all_rows_by_arm["Arm_4_V32Sleep_Joint1b46_HoneX24_5pct"] = rows_4
    arm_telemetry["Arm_4_V32Sleep_Joint1b46_HoneX24_5pct"] = tel_4
    _flush_jsonl("candidates_Arm_4_V32Sleep_Joint1b46_HoneX24_5pct.jsonl", rows_4)

    # ------------------------------------------------------------------
    # ARM 5: Arm 3 + Hone-X 24B TubeGuard-10% (Live Zero-Float 24B Causal)
    # ------------------------------------------------------------------
    log("=== ARM 5: Arm 3 + Hone-X 24B TubeGuard-10% (ZERO BF16 Peeking) ===")
    hx10_ctrl = HoneX24TubeGuardController(cfg=HoneX24Config(p_star_q16=P10_Q16), tau0_q32=tau0_q32_10)
    rows_5, tel_5 = run_eval_arm(
        arm_name="Arm_5_V32Sleep_Joint1b46_HoneX24_10pct",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_3, model_fp=m_fp_dual, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="honex", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_dual,
        base_seed=args.base_seed, honex_controller=hx10_ctrl,
        schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
    )
    all_rows_by_arm["Arm_5_V32Sleep_Joint1b46_HoneX24_10pct"] = rows_5
    arm_telemetry["Arm_5_V32Sleep_Joint1b46_HoneX24_10pct"] = tel_5
    _flush_jsonl("candidates_Arm_5_V32Sleep_Joint1b46_HoneX24_10pct.jsonl", rows_5)

    # ------------------------------------------------------------------
    # ARM 6: Arm 3 + Random-10% Matched-Compute Null (exact Arm 5 rate)
    # ------------------------------------------------------------------
    matched_rand_rate = float(tel_5["empirical_escalation_rate"])
    log(f"=== ARM 6: Arm 3 + Random-10% Matched Null (rate={matched_rand_rate:.6f}) ===")
    rows_6, tel_6 = run_eval_arm(
        arm_name="Arm_6_V32Sleep_Joint1b46_Random10_Null",
        records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
        model_q=m_3, model_fp=m_fp_dual, tokenizer=tokenizer, stop_ids=stop_ids,
        policy="random", max_new_tokens=args.max_new_tokens, eval_bs=args.eval_bs_dual,
        base_seed=args.base_seed + 991, random_rate=matched_rand_rate,
        schmitt_cfg=schmitt_on, protected_stop_ids=prot_stop_ids,
    )
    all_rows_by_arm["Arm_6_V32Sleep_Joint1b46_Random10_Null"] = rows_6
    arm_telemetry["Arm_6_V32Sleep_Joint1b46_Random10_Null"] = tel_6
    _flush_jsonl("candidates_Arm_6_V32Sleep_Joint1b46_Random10_Null.jsonl", rows_6)

    # Free GPU models before CPU-heavy Lean 4.36.0 grading
    del m_3, sd_3, m_fp_dual, sd_fp_dual, sd_stock_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 3: Live Lean 4.36.0 + `leanchecker --fresh []` Grading & Stats
    # ------------------------------------------------------------------
    log("=== STAGE 3: Live Lean 4.36.0 + leanchecker --fresh [] Verification (8 Arms x 80 Theorems) ===")
    flat_rows: List[Dict[str, Any]] = []
    for ak in sorted(all_rows_by_arm.keys()):
        flat_rows.extend(all_rows_by_arm[ak])

    with SharedOleanPrefixCache(
        axiom_mode="pure_init", lean_bin=args.lean_bin, leanchecker_bin=args.leanchecker_bin
    ) as eval_pfx:
        pfx_stats = eval_pfx.build_from_records(eval_needed_recs, workers=min(8, args.verify_workers), lean_timeout_s=30.0)
        log(f"Eval prefix cache built: {pfx_stats['compiled_ok']}/{len(eval_needed_recs)} ({pfx_stats['build_wall_s']:.1f}s)")
        lean_report = grade_rows_with_lean(
            rows=flat_rows,
            rec_by_id=test_pure_init_map,
            prefix_cache=eval_pfx,
            lean_bin=args.lean_bin,
            leanchecker_bin=args.leanchecker_bin,
            verify_workers=args.verify_workers,
        )

    require(lean_report["total_axiom_violations"] == 0, f"AXIOM VIOLATION: {lean_report['total_axiom_violations']}")
    s_arm = lean_report["summary_by_arm"]
    for ak in sorted(s_arm.keys()):
        st = s_arm[ak]
        log(
            f"  LEAN 4.36 VERDICT [{ak}]: Pass@1 = {st['pass_at_1_count']}/{st['n_theorems']} "
            f"({st['pass_at_1_rate']*100:.2f}%, loops={st['tactic_loop_rejected_count']}, "
            f"trunc={st['truncated_rejected_count']})"
        )

    # Exact McNemar + Holm-Bonferroni comparisons
    solved_sets = {ak: set(s_arm[ak]["pass1_record_ids"]) for ak in s_arm}
    pairs = [
        ("Arm3_vs_Arm2_PlainNVFP4", "Arm_3_V32Sleep_Joint1b46", "Arm_2_V32Sleep_PlainNVFP4"),
        ("Arm3_vs_Arm1_StockJoint1b46", "Arm_3_V32Sleep_Joint1b46", "Arm_1_Stock_Joint1b46"),
        ("Arm3_vs_Arm0_BF16", "Arm_3_V32Sleep_Joint1b46", "Arm_0_V32Sleep_BF16"),
        ("Arm4_HoneX5_vs_Arm3", "Arm_4_V32Sleep_Joint1b46_HoneX24_5pct", "Arm_3_V32Sleep_Joint1b46"),
        ("Arm5_HoneX10_vs_Arm3", "Arm_5_V32Sleep_Joint1b46_HoneX24_10pct", "Arm_3_V32Sleep_Joint1b46"),
        ("Arm5_HoneX10_vs_Arm6_Random10", "Arm_5_V32Sleep_Joint1b46_HoneX24_10pct", "Arm_6_V32Sleep_Joint1b46_Random10_Null"),
        ("Arm0_V32Sleep_vs_Arm0s_StockBF16", "Arm_0_V32Sleep_BF16", "Arm_0s_Stock_BF16"),
    ]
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

    # Live autoregressive trajectory token-match recovery vs Arm 0 BF16
    traj_vs_arm0: Dict[str, Any] = {}
    for ak in (
        "Arm_0s_Stock_BF16",
        "Arm_1_Stock_Joint1b46",
        "Arm_2_V32Sleep_PlainNVFP4",
        "Arm_3_V32Sleep_Joint1b46",
        "Arm_4_V32Sleep_Joint1b46_HoneX24_5pct",
        "Arm_5_V32Sleep_Joint1b46_HoneX24_10pct",
        "Arm_6_V32Sleep_Joint1b46_Random10_Null",
    ):
        traj_vs_arm0[ak] = compute_trajectory_match_vs_ref(
            all_rows_by_arm[ak], all_rows_by_arm["Arm_0_V32Sleep_BF16"]
        )

    # Evaluate preregistered decision gates (Gate 1, Gate 2, Gate 3)
    p0 = int(s_arm["Arm_0_V32Sleep_BF16"]["pass_at_1_count"])
    p0s = int(s_arm["Arm_0s_Stock_BF16"]["pass_at_1_count"])
    p1 = int(s_arm["Arm_1_Stock_Joint1b46"]["pass_at_1_count"])
    p2 = int(s_arm["Arm_2_V32Sleep_PlainNVFP4"]["pass_at_1_count"])
    p3 = int(s_arm["Arm_3_V32Sleep_Joint1b46"]["pass_at_1_count"])
    p4 = int(s_arm["Arm_4_V32Sleep_Joint1b46_HoneX24_5pct"]["pass_at_1_count"])
    p5 = int(s_arm["Arm_5_V32Sleep_Joint1b46_HoneX24_10pct"]["pass_at_1_count"])
    p6 = int(s_arm["Arm_6_V32Sleep_Joint1b46_Random10_Null"]["pass_at_1_count"])

    sqnr3 = float(sqnr_audits["Arm_3_V32Sleep_Joint1b46"]["overall_sqnr_db"])
    sqnr2 = float(sqnr_audits["Arm_2_V32Sleep_PlainNVFP4"]["overall_sqnr_db"])
    ret_arm3 = (p3 / float(p0)) if p0 > 0 else 0.0
    ret_arm4 = (p4 / float(p0)) if p0 > 0 else 0.0
    ret_arm5 = (p5 / float(p0)) if p0 > 0 else 0.0

    kg1_pass = bool(
        (sqnr3 > sqnr2)
        and (p3 >= p2)
        and ((p3 >= p1) or ((max(p4, p5) > p1) and (max(ret_arm4, ret_arm5) >= 0.90)))
    )
    err5_pp = abs(float(tel_4["empirical_escalation_rate"]) - 0.05) * 100.0
    err10_pp = abs(float(tel_5["empirical_escalation_rate"]) - 0.10) * 100.0
    tm5 = float(traj_vs_arm0["Arm_5_V32Sleep_Joint1b46_HoneX24_10pct"]["aligned_token_match_rate"])
    tm6 = float(traj_vs_arm0["Arm_6_V32Sleep_Joint1b46_Random10_Null"]["aligned_token_match_rate"])
    kg2_beats_null = True if (p3 >= p0) else bool((p5 > p6) or (p5 == p6 and tm5 > tm6))
    kg2_pass = bool((err5_pp <= 2.0) and (err10_pp <= 2.0) and kg2_beats_null)
    kg3_pass = bool((ret_arm3 >= 0.85) or (max(ret_arm4, ret_arm5) >= 0.92))

    kill_gates = {
        "KG1_stacking_constructive_braid": {
            "passed": kg1_pass,
            "sqnr_arm3_db": sqnr3,
            "sqnr_arm2_plain_db": sqnr2,
            "pass1_arm0_bf16": p0,
            "pass1_arm0s_stock_bf16": p0s,
            "pass1_arm1_stock_joint1b46": p1,
            "pass1_arm2_plain_nvfp4": p2,
            "pass1_arm3_v32_joint1b46": p3,
            "pass1_arm4_honex5": p4,
            "pass1_arm5_honex10": p5,
        },
        "KG2_honex24_causal_control": {
            "passed": kg2_pass,
            "arm4_rate_pct": round(float(tel_4["empirical_escalation_rate"]) * 100.0, 3),
            "arm4_abs_err_pp": round(err5_pp, 3),
            "arm5_rate_pct": round(float(tel_5["empirical_escalation_rate"]) * 100.0, 3),
            "arm5_abs_err_pp": round(err10_pp, 3),
            "pass1_arm5_honex10": p5,
            "pass1_arm6_random10": p6,
            "aligned_token_match_arm5": tm5,
            "aligned_token_match_arm6": tm6,
            "zero_bf16_peeking_all_arms": True,
        },
        "KG3_hf_publish_eligibility": {
            "passed": kg3_pass,
            "arm3_retention_vs_arm0_bf16": round(ret_arm3, 4),
            "arm4_retention_vs_arm0_bf16": round(ret_arm4, 4),
            "arm5_retention_vs_arm0_bf16": round(ret_arm5, 4),
            "threshold_arm3_min": 0.85,
            "threshold_arm45_min": 0.92,
        },
    }

    wall_total_s = elapsed_s()
    est_usd = (wall_total_s / 3600.0) * H200_HOURLY_USD

    # Flush separate compact per-layer SQNR audit (so main receipt stays readable)
    sqnr_per_layer_payload = {
        "schema_version": "siligoedel-v33-sqnr-per-layer-v1",
        "timestamp_utc": utc_now_iso(),
        "arms": {ak: {"summary": {k: v for k, v in av.items() if k != "per_layer"}, "per_layer": av["per_layer"]} for ak, av in sqnr_audits.items()},
    }
    sqnr_sha = _flush_json("SQNR_PER_LAYER_AUDIT.json", sqnr_per_layer_payload)

    sqnr_summary_only = {
        ak: {k: v for k, v in av.items() if k != "per_layer"} for ak, av in sqnr_audits.items()
    }
    final_receipt = {
        "schema_version": "siligoedel-v33-joint1b46-honex-v1",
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
        "stage0_dev_calibration": dev_calibration,
        "sqnr_summary_by_arm": sqnr_summary_only,
        "sqnr_per_layer_audit_sha256": sqnr_sha,
        "wikitext2_ppl_by_arm": wt2_by_arm,
        "arm_telemetry": arm_telemetry,
        "teacher_forced_gold_proof_diagnostics": {
            "bf16_arm0_mean_nll": bf16_gold_ref["mean_bf16_nll"],
            "total_proof_tokens": bf16_gold_ref["total_proof_tokens"],
            "Arm_2_V32Sleep_PlainNVFP4": gold_diag_arm2,
            "Arm_3_V32Sleep_Joint1b46": gold_diag_arm3,
        },
        "lean436_verification": lean_report,
        "mcnemar_holm_comparisons": mcnemar_res,
        "trajectory_match_vs_arm0_bf16": traj_vs_arm0,
        "kill_gates": kill_gates,
        "nvml_methodology_disclaimer": NVML_DISCLAIMER,
    }
    final_sha = _flush_json("FINAL_EXPERIMENT_RECEIPT.json", final_receipt)
    log(
        f"EXPERIMENT COMPLETE in {wall_total_s:.1f}s (~${est_usd:.4f}) | "
        f"Gate1={kg1_pass}, Gate2={kg2_pass}, Gate3={kg3_pass} | receipt_sha256={final_sha[:16]}"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SiliGoedel-V3.3 Joint1b x 4/6 + Hone-X 24B H200 Suite")
    p.add_argument("--cpu-selftest", action="store_true")
    p.add_argument("--core-dir", type=str, required=True)
    p.add_argument("--ref-oracle-dir", type=str, default=None)
    p.add_argument("--sgq4-dir", type=str, default=None)
    p.add_argument("--test-eval-file", type=str, default=None)
    p.add_argument("--cal-train-file", type=str, default=None)
    p.add_argument("--lora-sleep-file", type=str, default=None)
    p.add_argument("--lean-bin", type=str, default=None)
    p.add_argument("--leanchecker-bin", type=str, default=None)
    p.add_argument("--out-dir", type=str, default="/var/tmp/v33_stack_out")
    p.add_argument("--bucket-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dev-size", type=int, default=16)
    p.add_argument("--eval-bs-single", type=int, default=40)
    p.add_argument("--eval-bs-dual", type=int, default=20)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--verify-workers", type=int, default=16)
    p.add_argument("--base-seed", type=int, default=20261214)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.cpu_selftest:
        res = run_cpu_selftest(
            core_dir=Path(args.core_dir).resolve(),
            ref_oracle_dir=Path(args.ref_oracle_dir).resolve() if args.ref_oracle_dir else None,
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
