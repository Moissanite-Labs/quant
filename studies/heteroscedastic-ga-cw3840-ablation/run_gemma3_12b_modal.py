#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live Modal GPU benchmark on Gemma-3-12B (unsloth/gemma-3-12b-it BF16).

Evaluates three preregistered parts on a single Modal H200 / A100-80GB container:
  Part A: Real CW(3840, 100) (Q = (1/10) W) vs block-local I_15 (x) (1/16) H_256
          on all 48 layers of Gemma-3-12B (d_model = 3840):
            - Weight & held-out activation SQNR (dB), crest factor, group-128 RMS balance,
              and cross-block vs block-local outlier diagnostics across all 48 layers.
            - End-to-end WikiText-2 test PPL & KL divergence vs BF16 reference under
              W4-row, W4-g128, W3-g128, W16A4-row, W16A4-g128, and W4A4-g128.
  Part B: Top-<=2% Gather-and-Aggregate (G&A) head protection (7/384 = 1.8229% KV heads)
          + 2-bit sink-4 / asymmetric K3V2 streaming + 0-bpw linear-RoPE k_bias
          (Sloane Had.16.3 * D * H_16 per 128-group + Lloyd-Max + FP8 scales) on
          all 48/48 layers of Gemma-3-12B:
            - Held-out WikiText-2 test PPL & KL divergence vs BF16 reference.
            - Held-out NIAH multi-record retrieval (N=40: 20 medium L~768 + 20 long L~1600
              exceeding Gemma-3 sliding_window=1024), exact-match accuracy + answer-token KL
              + answer NLL, with matched-budget Random-2% and uniform K3V3 (3.0625 bpw) controls.
  Part C: Gemma-3-12B weight verification of isometric (W D) H_8 vs legacy (W H_8) D
          and symmetric Strang (W D^{1/2}) H_8 D^{1/2} on ID (WikiText-2 test) and
          OOD (MBPP code + GSM8K math, plus shifted-channel OOD) SQNR, PPL, and KL.

Safety guards:
  - Modal app name pinned to `siliquant-gemma3-12b-h200-bench`.
  - Modal profile strictly pinned to `ahraz-arifuddin` (rejects `mlabs`).
  - Hard spend cap strictly <= $6.00 USD with internal wall-clock budget watchdog.
  - Real 50ms NVML telemetry with mandatory uncontrollable-variables disclaimer.
  - Zero local GPU/model weight loading; `--cpu-selftest` and `--torch-selftest` spend $0.00.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
from typing import Any

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "pairs_120_100.json"

MODAL_APP_NAME = "siliquant-gemma3-12b-h200-bench"
MODAL_VOLUME_NAME = "siliquant-gemma3-12b-hf-cache"
REQUIRED_MODAL_PROFILE = "ahraz-arifuddin"
FORBIDDEN_MODAL_PROFILES = frozenset({"mlabs"})
HARD_BUDGET_CAP_USD = 6.0
DEFAULT_BUDGET_CAP_USD = 5.0
DEFAULT_TIMEOUT_SECONDS = 1500
MAX_TIMEOUT_SECONDS = 1800

# Modal published GPU rates (USD/hr) + conservative upper bound for spend guard
GPU_RATES_USD_PER_HR: dict[str, tuple[float, float]] = {
    "H200": (4.54, 5.00),
    "A100-80GB": (2.50, 2.80),
}

DEFAULT_MODEL_ID = "unsloth/gemma-3-12b-it"
NVML_TELEMETRY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

# Exact Sloane Had.16.3 matrix (16x16, {-1, +1})
SLOANE_HAD_16_3_STRINGS: tuple[str, ...] = (
    "++++++++++++++++",
    "+-+-+-+-+-+-+-+-",
    "++--++--++--++--",
    "+--++--++--++--+",
    "++++----++++----",
    "+-+--+-++-+--+-+",
    "++----++++----++",
    "+--+-++-+--+-++-",
    "++++++++--------",
    "+++-+------+-+++",
    "++-+---+--+-+++-",
    "++---++---+++--+",
    "+-++-+---+--+-++",
    "+-+---++-+-+++--",
    "+--++-+--++--+-+",
    "+---++-+-+++--+-",
)

# Optimal N(0, 1) symmetric Lloyd-Max centroids for 2-bit (4 levels) and 3-bit (8 levels)
LLOYD_MAX_2BIT: tuple[float, ...] = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
LLOYD_MAX_3BIT: tuple[float, ...] = (
    -2.1519457,
    -1.3439093,
    -0.7560052,
    -0.2450942,
    0.2450942,
    0.7560052,
    1.3439093,
    2.1519457,
)

# Calibration-only distractor sentences (STRICTLY disjoint from eval!)
CAL_DISTRACTORS: tuple[str, ...] = (
    "Northern cedar forests absorb mist along the granite ridge before sunrise.",
    "Copper rivets hold the curved hull plates tight against cold harbor swells.",
    "Astronomers logged three faint transit curves across the southern observatory dome.",
    "Woven reed baskets lined the sunlit courtyard beside earthenware jars.",
    "Barge lanterns drifted slowly past limestone pilings along the quiet canal.",
    "Clockmakers calibrated brass escapements under narrow skylights all afternoon.",
    "Dry steppe winds carried fine red dust over the abandoned telegraph line.",
    "Botanists pressed highland ferns between heavy linen sheets for winter cataloging.",
)

# Held-out evaluation distractor sentences (STRICTLY disjoint from cal!)
EVAL_DISTRACTORS: tuple[str, ...] = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.",
    "Autumn leaves drift slowly across the quiet stone courtyard beneath pale gray clouds.",
    "A wooden sailboat glides past the harbor lighthouse as seagulls circle above the pier.",
    "Morning fog settles over the valley orchard before a gentle breeze clears the hillside.",
    "The library clock ticks softly while rain taps against tall arched windows.",
    "Freshly baked bread cools beside copper kettles on a wide oak kitchen counter.",
    "Small silver minnows dart between smooth pebbles in the shallow mountain creek.",
    "Lantern light flickers along the winding cobble path near the old botanical garden.",
    "Distant thunder rolls across the western ridge while swallows skim above the meadow.",
    "A ceramic teapot rests beside folded maps and brass compasses on the study desk.",
    "Pine needles carpet the narrow forest trail leading toward the northern overlook.",
    "Soft snow falls steadily over cedar rooftops under a calm winter twilight.",
)

CAL_VAULT_NAMES: tuple[str, ...] = (
    "ALDER", "BIRCH", "CEDAR", "DELTA", "ELDER", "FLINT", "GROVE", "HAZEL",
    "IVORY", "JUNIPER", "KELP", "LARCH", "MAPLE", "NACRE", "ONYX", "PINE",
)

EVAL_VAULT_NAMES: tuple[str, ...] = (
    "AMBER", "BASALT", "COBALT", "DRIFT", "EMBER", "FJORD", "GARNET", "HELIOS",
    "INDIGO", "JASPER", "KRYPTON", "LUMEN", "MERCURY", "NEBULA", "OBSIDIAN", "PRISM",
    "QUARTZ", "RADIUM", "SOLSTICE", "TITAN", "UMBRA", "VORTEX", "WILLOW", "XENON",
    "YARROW", "ZENITH", "AURORA", "BERYL", "CIPHER", "DYNAMO",
)


def _require(cond: bool, msg: str, exit_code: int = 2) -> None:
    if not cond:
        sys.stderr.write(f"ERROR: {msg}\n")
        raise SystemExit(exit_code)


def _frac_str(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


def exact_kv_budget_table(total_kv_heads: int = 384) -> dict[str, Any]:
    """Exact-Q bit-rate accounting for both canonical 2% (1/50) and realized Gemma-3-12B heads."""
    _require(total_kv_heads >= 1, "total_kv_heads must be >= 1")
    p_canon = Fraction(1, 50)
    n_prot = total_kv_heads // 50  # floor(total / 50) <= 2%
    p_real = Fraction(n_prot, total_kv_heads)
    _require(p_real <= p_canon, "Realized protection fraction exceeded 1/50 cap")

    bf16 = Fraction(16, 1)
    kv2_stream = Fraction(33, 16)          # 2.0625 bpw (2b + 8/128 FP8 scale)
    kv2_sink4_4dec = Fraction(20897, 10000)
    kv2_sink4_exact = Fraction(2044 * 33 + 4 * 256, 2048 * 128) * 8  # 17119/8192
    k3v2_exact = (Fraction(49, 16) + Fraction(33, 16)) / 2           # 41/16 = 2.5625
    k3v3_exact = Fraction(49, 16)                                    # 3.0625

    def mix(p: Fraction, base: Fraction) -> dict[str, Any]:
        avg = p * bf16 + (Fraction(1) - p) * base
        return {
            "protected_frac_q": _frac_str(p),
            "protected_pct": round(float(p) * 100.0, 4),
            "base_bpw_q": _frac_str(base),
            "avg_bpw_q": _frac_str(avg),
            "avg_bpw_float": round(float(avg), 6),
            "compression_vs_bf16": round(float(bf16 / avg), 4),
        }

    out = {
        "total_kv_heads": total_kv_heads,
        "realized_protected_heads": n_prot,
        "canonical_2pct": {
            "kv2_sink4_4dec": mix(p_canon, kv2_sink4_4dec),
            "kv2_sink4_exact": mix(p_canon, kv2_sink4_exact),
            "k3v2_streaming": mix(p_canon, k3v2_exact),
        },
        "realized_gemma3_12b": {
            "kv2_streaming": mix(p_real, kv2_stream),
            "kv2_sink4_exact": mix(p_real, kv2_sink4_exact),
            "k3v2_streaming": mix(p_real, k3v2_exact),
            "uniform_k3v2_streaming": mix(Fraction(0), k3v2_exact),
            "uniform_k3v3_streaming": mix(Fraction(0), k3v3_exact),
        },
    }
    _require(out["canonical_2pct"]["kv2_sink4_4dec"]["avg_bpw_q"] == "1183953/500000", "4dec mismatch")
    _require(out["canonical_2pct"]["kv2_sink4_exact"]["avg_bpw_q"] == "969903/409600", "exact kv2 mismatch")
    _require(out["canonical_2pct"]["k3v2_streaming"]["avg_bpw_q"] == "453/160", "k3v2 mismatch")
    return out


def load_cw_taps_from_json(path: Path, r: int = 32, b_idx: int = 0, c_idx: int = 0) -> tuple[int, list[tuple[int, int]]]:
    """Load exact CW(120*r, 100) sparse (offset, sign) taps and verify exact 100*delta_0 autocorrelation."""
    _require(path.is_file(), f"Missing pairs_120_100.json at {path}")
    _require(r >= 2, f"Polyphase lift requires r >= 2, got {r}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    m = int(raw["m"])
    _require(m == 120 and int(raw["k"]) == 100, f"Unexpected pairs header in {path}")

    def _dec(pm: dict[str, list[int]]) -> list[int]:
        v = [0] * m
        for i in pm["plus"]:
            v[i] = 1
        for i in pm["minus"]:
            v[i] = -1
        return v

    b_vec = _dec(raw["B"][b_idx])
    c_vec = _dec(raw["C"][c_idx])
    n = 120 * r
    taps: list[tuple[int, int]] = []
    seen: set[int] = set()
    for q in range(120):
        if b_vec[q] != 0:
            idx = q * r
            _require(idx not in seen, f"Tap collision at {idx}")
            seen.add(idx)
            taps.append((idx, b_vec[q]))
        if c_vec[q] != 0:
            idx = q * r + 1
            _require(idx not in seen, f"Tap collision at {idx}")
            seen.add(idx)
            taps.append((idx, c_vec[q]))
    taps.sort(key=lambda pair: pair[0])
    _require(len(taps) == 100, f"Expected 100 taps, got {len(taps)}")
    # Exact integer autocorrelation check
    corr: dict[int, int] = {}
    for d1, s1 in taps:
        for d2, s2 in taps:
            sh = (d2 - d1) % n
            corr[sh] = corr.get(sh, 0) + s1 * s2
    _require(corr.get(0, 0) == 100, f"Autocorr(0) != 100: {corr.get(0, 0)}")
    off_nz = sum(1 for sh, v in corr.items() if sh != 0 and v != 0)
    _require(off_nz == 0, f"Nonzero off-diagonal autocorr shifts: {off_nz}")
    return n, taps


def validate_modal_profile_and_budget(
    modal_profile: str,
    gpu_sku: str,
    budget_cap_usd: float,
    timeout_seconds: int,
    check_cli_profile: bool = False,
) -> dict[str, Any]:
    """Fail-closed Modal profile & hard $6.00 budget guard."""
    env_prof = os.environ.get("MODAL_PROFILE")
    if env_prof is not None and env_prof != REQUIRED_MODAL_PROFILE:
        _require(False, f"MODAL_PROFILE env {env_prof!r} != {REQUIRED_MODAL_PROFILE!r}")
    _require(
        modal_profile == REQUIRED_MODAL_PROFILE and modal_profile not in FORBIDDEN_MODAL_PROFILES,
        f"Modal profile {modal_profile!r} violates pinned {REQUIRED_MODAL_PROFILE!r}",
    )
    _require(gpu_sku in GPU_RATES_USD_PER_HR, f"Unsupported GPU SKU {gpu_sku!r}; choose {sorted(GPU_RATES_USD_PER_HR)}")
    _require(0.0 < budget_cap_usd <= HARD_BUDGET_CAP_USD, f"budget_cap_usd {budget_cap_usd} must be in (0, {HARD_BUDGET_CAP_USD}]")
    _require(60 <= timeout_seconds <= MAX_TIMEOUT_SECONDS, f"timeout_seconds must lie in [60, {MAX_TIMEOUT_SECONDS}]")
    nom_hr, cons_hr = GPU_RATES_USD_PER_HR[gpu_sku]
    max_possible_cons_usd = (timeout_seconds / 3600.0) * cons_hr
    _require(
        max_possible_cons_usd <= HARD_BUDGET_CAP_USD,
        f"timeout {timeout_seconds}s on {gpu_sku} worst-case ${max_possible_cons_usd:.2f} > ${HARD_BUDGET_CAP_USD:.2f} cap",
    )
    active_cli = None
    if check_cli_profile:
        proc = subprocess.run(["modal", "profile", "current"], capture_output=True, text=True, check=False)
        _require(proc.returncode == 0, f"modal profile current failed: {proc.stderr.strip()}")
        active_cli = proc.stdout.strip()
        _require(
            active_cli == REQUIRED_MODAL_PROFILE,
            f"Active modal CLI profile {active_cli!r} != {REQUIRED_MODAL_PROFILE!r}",
        )
    return {
        "app_name": MODAL_APP_NAME,
        "modal_profile": modal_profile,
        "active_cli_profile": active_cli,
        "gpu_sku": gpu_sku,
        "rate_nominal_usd_per_hr": nom_hr,
        "rate_conservative_usd_per_hr": cons_hr,
        "budget_cap_usd": budget_cap_usd,
        "hard_cap_usd": HARD_BUDGET_CAP_USD,
        "timeout_seconds": timeout_seconds,
        "worst_case_conservative_usd": round(max_possible_cons_usd, 4),
    }


# ---------------------------------------------------------------------------
# PyTorch GPU / CPU Mathematical Kernels (Part A, Part B, Part C + NVML)
# ---------------------------------------------------------------------------

class NVMLSampler:
    """50ms background NVML power & energy sampler (fails cleanly with 0 fabricated readings if absent)."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.05) -> None:
        self.device_index = device_index
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.available = False
        self.gpu_name = "unavailable"
        self.samples_w: list[float] = []
        self.timestamps: list[float] = []
        self.error: str | None = None
        self._pynvml: Any = None
        self._handle: Any = None

    def start(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            name_raw = pynvml.nvmlDeviceGetName(handle)
            self.gpu_name = name_raw.decode("utf-8") if isinstance(name_raw, bytes) else str(name_raw)
            # Test one reading
            _ = pynvml.nvmlDeviceGetPowerUsage(handle)
            self._pynvml = pynvml
            self._handle = handle
            self.available = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception as exc:
            self.available = False
            self.error = f"{type(exc).__name__}: {exc}"

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                mw = float(self._pynvml.nvmlDeviceGetPowerUsage(self._handle))
                self.samples_w.append(mw / 1000.0)
                self.timestamps.append(time.monotonic())
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop_and_summarize(self, total_eval_tokens: int) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
        if not self.available or len(self.samples_w) < 2:
            return {
                "nvml_available": False,
                "gpu_name": self.gpu_name,
                "nvml_error": self.error,
                "nvml_samples": len(self.samples_w),
                "nvml_avg_power_w": None,
                "nvml_peak_power_w": None,
                "energy_j_run": None,
                "energy_wh_run": None,
                "total_eval_tokens": int(total_eval_tokens),
                "energy_j_per_tok": None,
                "energy_tok_per_j": None,
                "disclaimer": NVML_TELEMETRY_DISCLAIMER,
            }
        # Trapezoidal integration of power over wall time
        energy_j = 0.0
        for i in range(1, len(self.samples_w)):
            dt = max(self.timestamps[i] - self.timestamps[i - 1], 0.0)
            energy_j += 0.5 * (self.samples_w[i - 1] + self.samples_w[i]) * dt
        dur_s = max(self.timestamps[-1] - self.timestamps[0], 1e-9)
        avg_w = energy_j / dur_s
        peak_w = max(self.samples_w)
        energy_wh = energy_j / 3600.0
        toks = max(int(total_eval_tokens), 1)
        j_per_tok = energy_j / float(toks)
        tok_per_j = float(toks) / max(energy_j, 1e-9)
        return {
            "nvml_available": True,
            "gpu_name": self.gpu_name,
            "nvml_samples": len(self.samples_w),
            "nvml_duration_s": round(dur_s, 3),
            "nvml_avg_power_w": round(avg_w, 3),
            "nvml_peak_power_w": round(peak_w, 3),
            "energy_j_run": round(energy_j, 3),
            "energy_wh_run": round(energy_wh, 5),
            "total_eval_tokens": int(total_eval_tokens),
            "energy_j_per_tok": round(j_per_tok, 6),
            "energy_tok_per_j": round(tok_per_j, 4),
            "disclaimer": NVML_TELEMETRY_DISCLAIMER,
        }


def _build_sylvester_hadamard_torch(order: int, device: Any, dtype: Any) -> Any:
    import torch

    _require(order >= 1 and (order & (order - 1)) == 0, f"Order must be power of 2, got {order}")
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < order:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(order))


def _build_had163_128_torch(seed: int, device: Any) -> Any:
    """Build exact 128D orthogonal operator: (Had.16.3 (x) H_8) * diag(D_rad) @ (I_8 (x) H_16)."""
    import torch

    h16_3 = torch.tensor(
        [[1.0 if ch == "+" else -1.0 for ch in row] for row in SLOANE_HAD_16_3_STRINGS],
        dtype=torch.float64,
    ) / 4.0
    h8 = _build_sylvester_hadamard_torch(8, torch.device("cpu"), torch.float64)
    h16 = _build_sylvester_hadamard_torch(16, torch.device("cpu"), torch.float64)
    outer = torch.kron(h16_3, h8)  # 128 x 128 orthogonal
    inner = torch.kron(torch.eye(8, dtype=torch.float64), h16)  # 128 x 128 orthogonal
    rng = random.Random(seed)
    d_rad = torch.tensor([1.0 if rng.random() < 0.5 else -1.0 for _ in range(128)], dtype=torch.float64)
    r64 = (outer * d_rad.unsqueeze(0)) @ inner
    err = float(torch.linalg.matrix_norm(r64.T @ r64 - torch.eye(128, dtype=torch.float64), ord="fro").item())
    _require(err < 1e-12, f"Had16.3 128D orthogonality err too large: {err}")
    return r64.to(device=device, dtype=torch.float32).contiguous()


def _quant_lloyd_max_128(y: Any, bits: int, centroids: Any, opt_scale_iters: int = 2) -> Any:
    """Per-128-group Lloyd-Max quantize-dequantize with FP8 scale (E5M2 2b / E4M3FN 3b)."""
    import torch

    orig_shape = y.shape
    yg = y.to(torch.float32).reshape(-1, 128)
    n_levels = 1 << bits
    _require(int(centroids.numel()) == n_levels, f"Expected {n_levels} centroids, got {centroids.numel()}")
    ts = [0.5 * (float(centroids[i].item()) + float(centroids[i + 1].item())) for i in range(n_levels - 1)]

    s = yg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    for _ in range(opt_scale_iters):
        yn = yg / s.clamp_min(1e-8)
        q = torch.zeros_like(yn, dtype=torch.long)
        for thr in ts:
            q += (yn >= thr).long()
        c = centroids[q]
        denom = c.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        s = (yg * c).sum(dim=-1, keepdim=True) / denom

    nonzero = yg.abs().amax(dim=-1, keepdim=True) > 0.0
    if bits == 2:
        s_clamped = torch.where(nonzero, s.clamp(2.0**-16, 57344.0), torch.zeros_like(s))
        s_deq = s_clamped.to(torch.float8_e5m2).to(torch.float32)
    else:
        s_clamped = torch.where(nonzero, s.clamp(2.0**-9, 448.0), torch.zeros_like(s))
        s_deq = s_clamped.to(torch.float8_e4m3fn).to(torch.float32)

    s_safe = torch.where(s_deq > 0.0, s_deq, torch.ones_like(s_deq))
    yn_q = yg / s_safe
    q_final = torch.zeros_like(yn_q, dtype=torch.long)
    for thr in ts:
        q_final += (yn_q >= thr).long()
    out = (centroids[q_final] * s_deq).reshape(orig_shape)
    return out


def _quant_sym_midriser_torch(x: Any, bits: int, group_size: int | None) -> Any:
    """Symmetric mid-riser uniform quantizer along last dim (exact match to cw3840 & m2_quantization)."""
    import torch

    orig_shape = x.shape
    d = orig_shape[-1]
    g = d if (group_size is None or group_size >= d) else group_size
    _require(d % g == 0, f"Last dim {d} not divisible by group_size {g}")
    xg = x.reshape(-1, g)
    half_span = ((1 << bits) - 1) / 2.0
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax / half_span, torch.ones_like(amax))
    q = torch.floor(xg / scale) + 0.5
    q = torch.clamp(q, -half_span, half_span)
    return (q * scale).reshape(orig_shape)


class TorchCWTransform:
    """Exact GPU/CPU CW(120r, 100) rational orthogonal transform Q = (1/10) W (FFT + sparse parity)."""

    def __init__(self, taps_path: Path, r: int, device: Any, b_idx: int = 0, c_idx: int = 0) -> None:
        import torch

        self.n, self.taps = load_cw_taps_from_json(taps_path, r=r, b_idx=b_idx, c_idx=c_idx)
        self.r = r
        first_row = torch.zeros(self.n, dtype=torch.float64, device=device)
        for offset, sign in self.taps:
            first_row[offset] = float(sign) * 0.1
        self._first_row = first_row
        self._rfft_fwd64 = torch.conj(torch.fft.rfft(first_row))
        self._rfft_inv64 = torch.fft.rfft(first_row)
        self._rfft_fwd32 = self._rfft_fwd64.to(torch.complex64)
        self._rfft_inv32 = self._rfft_inv64.to(torch.complex64)

    def forward_sparse64(self, x: Any) -> Any:
        import torch

        arr = x.to(torch.float64)
        out = torch.zeros_like(arr)
        for offset, sign in self.taps:
            shifted = torch.roll(arr, shifts=-offset, dims=-1)
            if sign > 0:
                out += shifted
            else:
                out -= shifted
        return out * 0.1

    def forward(self, x: Any, use_f64: bool = False) -> Any:
        import torch

        if use_f64:
            arr = x.to(torch.float64)
            return torch.fft.irfft(torch.fft.rfft(arr, dim=-1) * self._rfft_fwd64, n=self.n, dim=-1)
        arr = x.to(torch.float32)
        return torch.fft.irfft(torch.fft.rfft(arr, dim=-1) * self._rfft_fwd32, n=self.n, dim=-1)

    def inverse(self, y: Any, use_f64: bool = False) -> Any:
        import torch

        if use_f64:
            arr = y.to(torch.float64)
            return torch.fft.irfft(torch.fft.rfft(arr, dim=-1) * self._rfft_inv64, n=self.n, dim=-1)
        arr = y.to(torch.float32)
        return torch.fft.irfft(torch.fft.rfft(arr, dim=-1) * self._rfft_inv32, n=self.n, dim=-1)

    def verify_parity(self, device: Any) -> dict[str, float]:
        import torch

        gen = torch.Generator(device="cpu").manual_seed(20261208)
        probe = torch.randn((4, self.n), generator=gen, dtype=torch.float64).to(device)
        ys = self.forward_sparse64(probe)
        yf = self.forward(probe, use_f64=True)
        xr = self.inverse(yf, use_f64=True)
        sparse_vs_fft = float((ys - yf).abs().max().item())
        roundtrip = float((probe - xr).abs().max().item())
        _require(sparse_vs_fft < 1e-11, f"CW sparse vs FFT mismatch: {sparse_vs_fft}")
        _require(roundtrip < 1e-11, f"CW roundtrip mismatch: {roundtrip}")
        return {
            "sparse_vs_fft_max_abs_err": sparse_vs_fft,
            "roundtrip_max_abs_err": roundtrip,
        }


def _block_h256_transform(x: Any, h256: Any) -> Any:
    """Apply I_{d/256} (x) ((1/16) H_256) along last axis (self-inverse orthogonal)."""
    orig = x.shape
    return (x.to(h256.dtype).reshape(-1, h256.shape[0]) @ h256).reshape(orig)


def _sqnr_db_torch(x: Any, x_hat: Any) -> float:
    import torch

    x64 = x.to(torch.float64)
    e64 = (x - x_hat).to(torch.float64)
    sig = float(x64.pow(2).sum().item())
    err = float(e64.pow(2).sum().item())
    return float(10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30)))


def _crest_factor_torch(z: Any) -> float:
    import torch

    zf = z.to(torch.float32)
    rms = zf.pow(2).mean(dim=-1).sqrt().clamp_min(1e-12)
    peak = zf.abs().amax(dim=-1)
    return float((peak / rms).mean().item())


def _group_rms_imbalance_torch(z: Any, group_size: int = 128) -> float:
    import torch

    zf = z.to(torch.float32).reshape(-1, z.shape[-1] // group_size, group_size)
    g_rms = zf.pow(2).mean(dim=-1).sqrt()
    ratio = g_rms.amax(dim=-1) / g_rms.mean(dim=-1).clamp_min(1e-12)
    return float(ratio.mean().item())


def _get_text_model(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    raise RuntimeError(f"Unable to locate text model layers on {type(model).__name__}")


def _build_niah_prompt(
    rng: random.Random,
    vault_pool: tuple[str, ...],
    distractors: tuple[str, ...],
    target_tokens_approx: int,
    needle_depth_frac: float,
    n_records: int = 8,
    use_chat_tags: bool = True,
) -> dict[str, Any]:
    """Construct a multi-record key-value NIAH retrieval prompt with exact answer string."""
    chosen_vaults = rng.sample(list(vault_pool), k=n_records)
    target_idx = rng.randrange(n_records)
    target_vault = chosen_vaults[target_idx]
    codes = [f"{rng.randint(100000, 999999)}" for _ in range(n_records)]
    target_code = codes[target_idx]

    # Roughly 18 tokens per distractor sentence
    n_filler = max(12, target_tokens_approx // 18)
    lines = [distractors[rng.randrange(len(distractors))] for _ in range(n_filler)]

    # Place target record at exact requested depth fraction; scatter distractor records elsewhere
    target_line_pos = max(1, min(len(lines) - 2, int(round(needle_depth_frac * len(lines)))))
    # Reserve positions for all n_records
    used_positions = {target_line_pos}
    record_entries: list[tuple[int, str]] = [
        (target_line_pos, f"[RECORD {target_vault}]: The access code for vault {target_vault} is {target_code}.")
    ]
    for i in range(n_records):
        if i == target_idx:
            continue
        for _ in range(40):
            p = rng.randrange(1, max(2, len(lines) - 1))
            if p not in used_positions:
                used_positions.add(p)
                record_entries.append(
                    (p, f"[RECORD {chosen_vaults[i]}]: The access code for vault {chosen_vaults[i]} is {codes[i]}.")
                )
                break
    # Insert from back to front so earlier indices stay valid
    for pos, rec in sorted(record_entries, key=lambda x: x[0], reverse=True):
        lines.insert(pos, rec)

    haystack = " ".join(lines)
    needle_str = f"[RECORD {target_vault}]: The access code for vault {target_vault} is {target_code}."
    if use_chat_tags:
        prompt = (
            "<start_of_turn>user\n"
            "Read the archival log below carefully and answer with ONLY the exact 6-digit access code.\n\n"
            f"{haystack}\n\n"
            f"Question: What is the exact 6-digit access code for vault {target_vault}?<end_of_turn>\n"
            "<start_of_turn>model\n"
            "The access code is "
        )
    else:
        prompt = (
            f"{haystack}\n\n"
            f"Question: What is the exact 6-digit access code for vault {target_vault}?\n"
            "Answer: The access code is "
        )
    return {
        "prompt": prompt,
        "target_vault": target_vault,
        "target_code": target_code,
        "needle_str": needle_str,
        "needle_depth_frac": needle_depth_frac,
    }


def _find_subseq_span(full_ids: list[int], needle_ids: list[int]) -> tuple[int, int] | None:
    if not needle_ids or len(needle_ids) > len(full_ids):
        return None
    n = len(needle_ids)
    for i in range(len(full_ids) - n + 1):
        if full_ids[i : i + n] == needle_ids:
            return (i, i + n)
    return None


class Gemma3KVQuantController:
    """Reversible monkey-patch controller on Gemma3Attention.forward for calibration & live KV quantization.

    Supports:
      - mode="bf16": untouched BF16 reference
      - mode="cal_kbias": accumulates pre-RoPE per-(layer, kv_head) mean b_k after k_norm
      - mode="cal_ga": scores each (layer, kv_head) by attention mass placed on target needle span
      - mode="kv_quant": live streaming per-token Had.16.3 * D * H_16 Lloyd-Max KV quantization
        with optional 0-bpw linear-RoPE k_bias separation, sink tokens, and protected G&A KV heads.
    """

    def __init__(self, layers: Any, device: Any) -> None:
        import torch

        self.layers = layers
        self.n_layers = len(layers)
        self.device = device
        attn0 = layers[0].self_attn
        self.head_dim = int(attn0.head_dim)
        self.n_kv_heads = int(attn0.config.num_key_value_heads)
        self.n_q_heads = int(attn0.config.num_attention_heads)
        self.n_groups = self.n_q_heads // self.n_kv_heads
        self._orig_forwards: list[Any] = []
        self._installed = False

        # Runtime mode state
        self.mode = "bf16"
        self.k_bits = 16
        self.v_bits = 16
        self.k_bias_sep = False
        self.sink_tokens = 0
        self.protected_heads: set[tuple[int, int]] = set()
        self.quant_calls = 0

        # Calibration accumulators
        self.kbias_sum = torch.zeros((self.n_layers, self.n_kv_heads, self.head_dim), dtype=torch.float64, device=device)
        self.kbias_count = 0
        self.b_k = torch.zeros((self.n_layers, self.n_kv_heads, self.head_dim), dtype=torch.float32, device=device)

        self.ga_score_sum = torch.zeros((self.n_layers, self.n_kv_heads), dtype=torch.float64, device=device)
        self.ga_score_count = 0
        self.current_needle_span: tuple[int, int] | None = None

        # SQNR accumulators per arm
        self.k_sig_num = torch.zeros(self.n_layers, dtype=torch.float64, device=device)
        self.k_sig_den = torch.zeros(self.n_layers, dtype=torch.float64, device=device)
        self.v_num = torch.zeros(self.n_layers, dtype=torch.float64, device=device)
        self.v_den = torch.zeros(self.n_layers, dtype=torch.float64, device=device)

        # Exact Had.16.3 128D operators (one per layer for K and V)
        _require(self.head_dim % 128 == 0, f"head_dim {self.head_dim} must be divisible by 128")
        self.k_rot: list[Any] = [_build_had163_128_torch(202600 + 2 * l_idx, device) for l_idx in range(self.n_layers)]
        self.v_rot: list[Any] = [_build_had163_128_torch(202600 + 2 * l_idx + 1, device) for l_idx in range(self.n_layers)]
        self.c2 = torch.tensor(LLOYD_MAX_2BIT, device=device, dtype=torch.float32)
        self.c3 = torch.tensor(LLOYD_MAX_3BIT, device=device, dtype=torch.float32)

    def install(self) -> None:
        if self._installed:
            return
        from transformers.models.gemma3.modeling_gemma3 import (
            ALL_ATTENTION_FUNCTIONS,
            apply_rotary_pos_emb,
            eager_attention_forward,
            repeat_kv,
        )
        import torch

        ctrl = self
        for l_idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            self._orig_forwards.append(attn.forward)

            def _make_fwd(layer_idx: int, mod: Any) -> Any:
                def _wrapped_forward(
                    hidden_states: Any,
                    position_embeddings: Any = None,
                    attention_mask: Any = None,
                    cache: Any = None,
                    **kwargs: Any,
                ) -> Any:
                    if ctrl.mode == "bf16":
                        return ctrl._orig_forwards[layer_idx](
                            hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=attention_mask,
                            cache=cache,
                            **kwargs,
                        )

                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, mod.head_dim)

                    query_states = mod.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    key_states = mod.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    value_states = mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    query_states = mod.q_norm(query_states)
                    key_states = mod.k_norm(key_states)

                    cos, sin = position_embeddings

                    if ctrl.mode == "cal_kbias":
                        # Accumulate pre-RoPE key mean per (layer, kv_head)
                        ctrl.kbias_sum[layer_idx] += key_states.to(torch.float64).sum(dim=(0, 2))
                        if layer_idx == 0:
                            ctrl.kbias_count += int(key_states.shape[0] * key_states.shape[2])
                        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                    elif ctrl.mode == "cal_ga":
                        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                        if ctrl.current_needle_span is not None:
                            s0, s1 = ctrl.current_needle_span
                            seq_len = int(key_states.shape[2])
                            s0_c = max(0, min(seq_len, s0))
                            s1_c = max(s0_c, min(seq_len, s1))
                            if s1_c > s0_c:
                                # Score attention mass placed by final 4 query tokens onto the needle span
                                q_tail = query_states[:, :, -4:, :].to(torch.float32)  # [B, Hq, 4, D]
                                k_rep = repeat_kv(key_states, mod.num_key_value_groups).to(torch.float32)
                                scores = torch.matmul(q_tail, k_rep.transpose(-2, -1)) * float(mod.scaling)
                                # Enforce Gemma-3 sliding window if local layer
                                if mod.is_sliding and mod.sliding_window is not None and seq_len > mod.sliding_window:
                                    q_pos = torch.arange(seq_len - 4, seq_len, device=scores.device)[:, None]
                                    k_pos = torch.arange(seq_len, device=scores.device)[None, :]
                                    too_far = (q_pos - k_pos) >= mod.sliding_window
                                    future = k_pos > q_pos
                                    scores = scores.masked_fill((too_far | future)[None, None, :, :], -1e9)
                                else:
                                    q_pos = torch.arange(seq_len - 4, seq_len, device=scores.device)[:, None]
                                    k_pos = torch.arange(seq_len, device=scores.device)[None, :]
                                    scores = scores.masked_fill((k_pos > q_pos)[None, None, :, :], -1e9)
                                probs = torch.softmax(scores, dim=-1)  # [B, Hq, 4, L]
                                # Sum mass on needle span, average over tail queries & batch, max over GQA group
                                needle_mass = probs[:, :, :, s0_c:s1_c].sum(dim=-1).mean(dim=(0, 2))  # [Hq]
                                kv_mass = needle_mass.view(ctrl.n_kv_heads, ctrl.n_groups).amax(dim=-1)
                                ctrl.ga_score_sum[layer_idx] += kv_mass.to(torch.float64)
                                if layer_idx == 0:
                                    ctrl.ga_score_count += 1
                    elif ctrl.mode == "kv_quant":
                        pos_start = int(cache.get_seq_length(layer_idx)) if cache is not None else 0
                        seq_t = int(key_states.shape[2])
                        bk_view = ctrl.b_k[layer_idx].to(key_states.dtype).view(1, ctrl.n_kv_heads, 1, ctrl.head_dim)
                        if ctrl.k_bias_sep:
                            k_sig_pre = key_states - bk_view
                            query_states, k_sig_rot = apply_rotary_pos_emb(query_states, k_sig_pre, cos, sin)
                            _, k_bias_rot = apply_rotary_pos_emb(
                                query_states, bk_view.expand_as(key_states), cos, sin
                            )
                            k_to_quant = k_sig_rot
                        else:
                            query_states, k_full_rot = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                            k_bias_rot = None
                            k_to_quant = k_full_rot

                        # Apply Had.16.3 * D * H_16 per 128-group and Lloyd-Max quantize
                        k_q = ctrl._quant_tensor_kv(k_to_quant, layer_idx, is_key=True, pos_start=pos_start)
                        v_q = ctrl._quant_tensor_kv(value_states, layer_idx, is_key=False, pos_start=pos_start)

                        # Track SQNR on quantized tokens (all heads incl. protected -> true effective SQNR)
                        if seq_t > 0:
                            ctrl.k_sig_num[layer_idx] += k_to_quant.to(torch.float64).pow(2).sum()
                            ctrl.k_sig_den[layer_idx] += (k_to_quant - k_q).to(torch.float64).pow(2).sum()
                            ctrl.v_num[layer_idx] += value_states.to(torch.float64).pow(2).sum()
                            ctrl.v_den[layer_idx] += (value_states - v_q).to(torch.float64).pow(2).sum()

                        key_states = (k_q + k_bias_rot).to(query_states.dtype) if k_bias_rot is not None else k_q.to(query_states.dtype)
                        value_states = v_q.to(query_states.dtype)
                        ctrl.quant_calls += 1

                    if cache is not None:
                        key_states, value_states = cache.update(key_states, value_states, layer_idx, kwargs=kwargs)

                    attn_iface = ALL_ATTENTION_FUNCTIONS.get_interface(
                        mod.config._attn_implementation, eager_attention_forward
                    )
                    attn_output, attn_weights = attn_iface(
                        mod,
                        query_states,
                        key_states,
                        value_states,
                        attention_mask,
                        dropout=0.0,
                        scaling=mod.scaling,
                        sliding_window=mod.sliding_window,
                        **kwargs,
                    )
                    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                    attn_output = mod.o_proj(attn_output)
                    return attn_output, attn_weights

                return _wrapped_forward

            attn.forward = _make_fwd(l_idx, attn)
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        for l_idx, layer in enumerate(self.layers):
            layer.self_attn.forward = self._orig_forwards[l_idx]
        self._orig_forwards.clear()
        self._installed = False

    def _quant_tensor_kv(self, x: Any, layer_idx: int, is_key: bool, pos_start: int) -> Any:
        import torch

        bits = self.k_bits if is_key else self.v_bits
        if bits >= 16:
            return x
        orig_dtype = x.dtype
        b_sz, n_h, seq_t, d_h = x.shape
        rot = self.k_rot[layer_idx] if is_key else self.v_rot[layer_idx]
        centroids = self.c2 if bits == 2 else self.c3

        # Reshape into 128-groups along head_dim (for head_dim=256 -> 2 groups of 128)
        xg = x.to(torch.float32).reshape(b_sz, n_h, seq_t, d_h // 128, 128)
        yr = torch.matmul(xg, rot.T)  # y = x R^T
        yq = _quant_lloyd_max_128(yr, bits=bits, centroids=centroids, opt_scale_iters=2)
        xh = torch.matmul(yq, rot).reshape(b_sz, n_h, seq_t, d_h).to(orig_dtype)

        # Preserve sink tokens in exact BF16 when pos_start < sink_tokens
        if self.sink_tokens > 0 and pos_start < self.sink_tokens:
            keep_n = min(seq_t, self.sink_tokens - pos_start)
            if keep_n > 0:
                xh[:, :, :keep_n, :] = x[:, :, :keep_n, :]

        # Preserve protected G&A KV heads in exact BF16
        if self.protected_heads:
            for h_idx in range(n_h):
                if (layer_idx, h_idx) in self.protected_heads:
                    xh[:, h_idx, :, :] = x[:, h_idx, :, :]

        return xh

    def finalize_kbias(self) -> dict[str, Any]:
        import torch

        _require(self.kbias_count > 0, "finalize_kbias called with 0 tokens")
        self.b_k = (self.kbias_sum / float(self.kbias_count)).to(torch.float32)
        norms = self.b_k.norm(dim=-1)  # [L, H_kv]
        return {
            "cal_tokens": int(self.kbias_count),
            "l0_mean_bk_norm": round(float(norms[0].mean().item()), 4),
            "all_layers_mean_bk_norm": round(float(norms.mean().item()), 4),
            "all_layers_max_bk_norm": round(float(norms.max().item()), 4),
        }

    def finalize_ga_scores(self, cap_frac: Fraction = Fraction(1, 50)) -> dict[str, Any]:
        _require(self.ga_score_count > 0, "finalize_ga_scores called with 0 prompts")
        mean_scores = (self.ga_score_sum / float(self.ga_score_count)).cpu().tolist()
        scored_list: list[tuple[float, int, int]] = []
        for l_idx in range(self.n_layers):
            for h_idx in range(self.n_kv_heads):
                scored_list.append((float(mean_scores[l_idx][h_idx]), l_idx, h_idx))
        # Deterministic sort: highest score first, ties broken by ascending (layer, head)
        scored_list.sort(key=lambda item: (-item[0], item[1], item[2]))
        total = len(scored_list)
        max_prot = (cap_frac.numerator * total) // cap_frac.denominator
        top_heads = [(l_idx, h_idx) for _, l_idx, h_idx in scored_list[:max_prot]]
        return {
            "cal_prompts": int(self.ga_score_count),
            "total_kv_heads": total,
            "max_protected_heads": max_prot,
            "protected_heads": [[l_idx, h_idx] for l_idx, h_idx in top_heads],
            "top_15_scored_heads": [
                {
                    "layer": l_idx,
                    "kv_head": h_idx,
                    "is_global_layer": not bool(self.layers[l_idx].self_attn.is_sliding),
                    "ga_score": round(sc, 6),
                }
                for sc, l_idx, h_idx in scored_list[:15]
            ],
            "median_ga_score": round(scored_list[total // 2][0], 6),
        }

    def reset_arm(
        self,
        *,
        mode: str,
        k_bits: int = 16,
        v_bits: int = 16,
        k_bias_sep: bool = False,
        sink_tokens: int = 0,
        protected_heads: set[tuple[int, int]] | None = None,
    ) -> None:
        self.mode = mode
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.k_bias_sep = k_bias_sep
        self.sink_tokens = sink_tokens
        self.protected_heads = set(protected_heads) if protected_heads else set()
        self.quant_calls = 0
        self.k_sig_num.zero_()
        self.k_sig_den.zero_()
        self.v_num.zero_()
        self.v_den.zero_()

    def sqnr_summary(self) -> dict[str, Any]:
        k_num_all = float(self.k_sig_num.sum().item())
        k_den_all = float(self.k_sig_den.sum().item())
        v_num_all = float(self.v_num.sum().item())
        v_den_all = float(self.v_den.sum().item())
        k_l0 = 10.0 * math.log10(max(float(self.k_sig_num[0].item()), 1e-30) / max(float(self.k_sig_den[0].item()), 1e-30))
        k_all = 10.0 * math.log10(max(k_num_all, 1e-30) / max(k_den_all, 1e-30))
        v_all = 10.0 * math.log10(max(v_num_all, 1e-30) / max(v_den_all, 1e-30))
        return {
            "quant_calls": int(self.quant_calls),
            "k_l0_sqnr_db": round(k_l0, 3),
            "k_pooled_sqnr_db": round(k_all, 3),
            "v_pooled_sqnr_db": round(v_all, 3),
        }


def _eval_lm_ppl_and_kl(
    model: Any,
    sequences: list[Any],
    device: Any,
    ref_logprobs: list[Any] | None = None,
    capture_ref: bool = False,
    chunk_vocab: bool = False,
) -> tuple[dict[str, Any], list[Any] | None]:
    """Evaluate exact token-level NLL, PPL, and KL(P_bf16 || P_arm) across sequences."""
    import torch
    import torch.nn.functional as f_nn

    total_nll = 0.0
    total_kl = 0.0
    total_toks = 0
    captured: list[Any] | None = [] if capture_ref else None

    with torch.no_grad():
        for idx, seq_ids in enumerate(sequences):
            inp = seq_ids.to(device=device, non_blocking=True)
            out = model(input_ids=inp, use_cache=False)
            logits = out.logits[:, :-1, :].to(torch.float32)  # [1, L-1, V]
            targets = inp[:, 1:]  # [1, L-1]
            log_p = f_nn.log_softmax(logits, dim=-1)
            nll = f_nn.nll_loss(log_p.reshape(-1, log_p.shape[-1]), targets.reshape(-1), reduction="sum")
            total_nll += float(nll.item())
            n_tok = int(targets.numel())
            total_toks += n_tok

            if capture_ref and captured is not None:
                # Store FP16 log_probs on CPU (16,384 * 262,208 * 2B ~ 8.5 GB CPU RAM on 128GB H200 host)
                captured.append(log_p.squeeze(0).to(torch.float16).cpu())
            elif ref_logprobs is not None:
                ref_lp = ref_logprobs[idx].to(device=device, dtype=torch.float32)  # [L-1, V]
                arm_lp = log_p.squeeze(0)
                ref_p = ref_lp.exp()
                kl_tok = (ref_p * (ref_lp - arm_lp)).sum(dim=-1).clamp_min(0.0)
                total_kl += float(kl_tok.sum().item())
            del out, logits, log_p

    mean_nll = total_nll / max(total_toks, 1)
    ppl = math.exp(min(mean_nll, 80.0))
    res = {
        "tokens": total_toks,
        "mean_nll": round(mean_nll, 6),
        "ppl": round(ppl, 4),
        "mean_kl": round(total_kl / max(total_toks, 1), 6) if ref_logprobs is not None else 0.0,
    }
    return res, captured


def _eval_niah_suite(
    model: Any,
    tokenizer: Any,
    trials: list[dict[str, Any]],
    device: Any,
    ref_first_logprobs: list[Any] | None = None,
    capture_ref: bool = False,
) -> tuple[dict[str, Any], list[Any] | None]:
    """Run cached prefill + 8-token greedy decode on NIAH trials; compute accuracy, answer KL, and answer NLL."""
    import torch
    import torch.nn.functional as f_nn
    from transformers.cache_utils import DynamicCache

    correct_total = 0
    correct_med = 0
    total_med = 0
    correct_long = 0
    total_long = 0
    kl_sum = 0.0
    ans_nll_sum = 0.0
    ans_toks_sum = 0
    total_tokens_processed = 0
    captured: list[Any] | None = [] if capture_ref else None

    with torch.no_grad():
        for idx, tr in enumerate(trials):
            prompt_ids = tr["prompt_ids"].to(device=device)  # [1, L]
            target_code = str(tr["target_code"])
            code_ids = tr["code_ids"]  # list[int]
            is_long = bool(tr["is_long"])
            total_tokens_processed += int(prompt_ids.shape[1])

            # Step 1: Prefill prompt into fresh DynamicCache (quantizes prompt KV once!)
            cache = DynamicCache()
            out = model(input_ids=prompt_ids, cache=cache, use_cache=True)
            first_logits = out.logits[:, -1, :].to(torch.float32)  # [1, V]
            first_lp = f_nn.log_softmax(first_logits, dim=-1).squeeze(0)  # [V]
            if capture_ref and captured is not None:
                captured.append(first_lp.to(torch.float16).cpu())
            elif ref_first_logprobs is not None:
                ref_lp = ref_first_logprobs[idx].to(device=device, dtype=torch.float32)
                kl_val = float((ref_lp.exp() * (ref_lp - first_lp)).sum().clamp_min(0.0).item())
                kl_sum += kl_val

            # Step 2: Greedy decode up to 8 tokens using quantized cache
            next_tok = int(torch.argmax(first_logits, dim=-1).item())
            gen_ids = [next_tok]
            cur_cache = out.past_key_values
            for _ in range(7):
                step_in = torch.tensor([[next_tok]], device=device, dtype=torch.long)
                step_out = model(input_ids=step_in, cache=cur_cache, use_cache=True)
                next_tok = int(torch.argmax(step_out.logits[:, -1, :], dim=-1).item())
                gen_ids.append(next_tok)
                cur_cache = step_out.past_key_values
                total_tokens_processed += 1

            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            digits_only = "".join(ch for ch in gen_text if ch.isdigit())
            hit = target_code in gen_text or digits_only.startswith(target_code)
            if hit:
                correct_total += 1
            if is_long:
                total_long += 1
                if hit:
                    correct_long += 1
            else:
                total_med += 1
                if hit:
                    correct_med += 1

            # Step 3: Exact teacher-forced NLL on ground-truth code tokens (fast: only len(code_ids) tokens)
            if code_ids:
                ans_nll_sum += float(-first_lp[code_ids[0]].item())
                ans_toks_sum += 1

            del cache, out, cur_cache

    n_all = max(len(trials), 1)
    summary = {
        "n_trials": len(trials),
        "correct": correct_total,
        "accuracy": round(correct_total / n_all, 4),
        "med_context_correct": correct_med,
        "med_context_total": total_med,
        "med_context_acc": round(correct_med / max(total_med, 1), 4),
        "long_context_correct": correct_long,
        "long_context_total": total_long,
        "long_context_acc": round(correct_long / max(total_long, 1), 4),
        "mean_first_answer_kl": round(kl_sum / n_all, 6) if ref_first_logprobs is not None else 0.0,
        "mean_first_answer_nll": round(ans_nll_sum / max(ans_toks_sum, 1), 6),
        "tokens_processed": total_tokens_processed,
    }
    return summary, captured


# ---------------------------------------------------------------------------
# Full Live GPU Benchmark Core (runs inside Modal H200 / A100-80GB container)
# ---------------------------------------------------------------------------

def run_full_gemma3_12b_benchmark_gpu(
    model_id: str,
    pairs_json_path: Path,
    budget_cap_usd: float,
    gpu_sku: str,
    *,
    is_mock_selftest: bool = False,
) -> dict[str, Any]:
    """Execute Parts A, B, and C on real Gemma-3-12B (or tiny synthetic Gemma-3 for --torch-selftest)."""
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.monotonic()
    nom_hr, cons_hr = GPU_RATES_USD_PER_HR.get(gpu_sku, (4.54, 5.00))

    def _check_budget(stage: str) -> float:
        el = time.monotonic() - t_start
        est_cons = (el / 3600.0) * cons_hr
        if est_cons > budget_cap_usd:
            raise RuntimeError(
                f"Budget watchdog triggered at {stage}: elapsed={el:.1f}s est_cons=${est_cons:.2f} > ${budget_cap_usd:.2f}"
            )
        return el

    device = torch.device("cuda:0") if (not is_mock_selftest and torch.cuda.is_available()) else torch.device("cpu")
    nvml = NVMLSampler(device_index=0, interval_s=0.05)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        _ = torch.empty((1,), device=device)
        del _
        torch.cuda.reset_peak_memory_stats(device)
        nvml.start()

    total_eval_tokens = 0
    model_revision = "mock_selftest"
    if is_mock_selftest:
        from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig

        tcfg = Gemma3TextConfig(
            vocab_size=256,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=128,
            sliding_window=32,
            sliding_window_pattern=2,
        )
        vcfg = SiglipVisionConfig(
            hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=2, image_size=28, patch_size=14
        )
        torch.manual_seed(20261208)
        model = Gemma3ForConditionalGeneration(Gemma3Config(text_config=tcfg, vision_config=vcfg)).to(device).eval()
        tokenizer = None
    else:
        print(f"[gemma3-h200] Loading tokenizer & BF16 model: {model_id} on {device}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map={"": device},
            attn_implementation="sdpa",
        ).eval()
        # Capture resolved HF snapshot revision SHA cleanly
        model_revision = str(getattr(model.config, "_commit_hash", "unknown"))

    text_model = _get_text_model(model)
    layers = text_model.layers
    n_layers = len(layers)
    d_model = int(text_model.config.hidden_size)
    d_ffn = int(text_model.config.intermediate_size)
    n_kv_heads = int(text_model.config.num_key_value_heads)
    head_dim = int(text_model.config.head_dim)
    print(
        f"[gemma3-h200] Loaded model: layers={n_layers}, d_model={d_model}, d_ffn={d_ffn}, "
        f"kv_heads={n_kv_heads}, head_dim={head_dim}, elapsed={time.monotonic()-t_start:.1f}s",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Build Disjoint Calibration & Held-Out Evaluation Datasets
    # -----------------------------------------------------------------------
    if is_mock_selftest:
        gen_ds = torch.Generator().manual_seed(1234)
        wt2_cal_seqs = [torch.randint(1, 250, (1, 48), generator=gen_ds) for _ in range(2)]
        wt2_eval_seqs = [torch.randint(1, 250, (1, 48), generator=gen_ds) for _ in range(2)]
        ood_eval_seqs = [torch.randint(1, 250, (1, 48), generator=gen_ds) for _ in range(2)]
        cal_niah = [
            {"prompt_ids": torch.randint(1, 250, (1, 48), generator=gen_ds), "needle_span": (8, 16)}
            for _ in range(2)
        ]
        eval_niah_trials = [
            {
                "prompt_ids": torch.randint(1, 250, (1, 48), generator=gen_ds),
                "target_code": "123456",
                "code_ids": [10, 11],
                "is_long": bool(i % 2 == 1),
            }
            for i in range(2)
        ]
    else:
        print("[gemma3-h200] Loading WikiText-2 (train=cal, test=eval) + MBPP/GSM8K (OOD)...", flush=True)
        wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

        def _pack_chunks(texts: list[str], seq_len: int, n_seqs: int) -> list[Any]:
            joined = "\n\n".join(t for t in texts if t and len(t.strip()) > 20)
            ids = tokenizer.encode(joined, add_special_tokens=False)
            bos = tokenizer.bos_token_id
            chunks: list[Any] = []
            step = seq_len - 1 if bos is not None else seq_len
            for i in range(n_seqs):
                sl = ids[i * step : (i + 1) * step]
                if len(sl) < step:
                    break
                seq = ([bos] + sl) if bos is not None else sl
                chunks.append(torch.tensor([seq], dtype=torch.long))
            _require(len(chunks) == n_seqs, f"Could only build {len(chunks)}/{n_seqs} chunks of len {seq_len}")
            return chunks

        wt2_cal_seqs = _pack_chunks(list(wt_train["text"])[:2000], seq_len=512, n_seqs=16)
        wt2_eval_seqs = _pack_chunks(list(wt_test["text"]), seq_len=512, n_seqs=32)

        # Real held-out OOD domain: MBPP Python code + GSM8K math test splits
        mbpp_test = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        gsm_test = load_dataset("openai/gsm8k", "main", split="test")
        ood_texts: list[str] = []
        for row in mbpp_test:
            ood_texts.append(f"# {row['prompt']}\n{row['code']}\n")
        for row in gsm_test:
            ood_texts.append(f"Problem: {row['question']}\nSolution: {row['answer']}\n")
        ood_eval_seqs = _pack_chunks(ood_texts, seq_len=512, n_seqs=16)

        # Build 16 disjoint CAL NIAH prompts (8 medium L~768 + 8 long L~1600)
        rng_cal = random.Random(2026120801)
        cal_niah = []
        for i in range(16):
            is_long = i >= 8
            target_len = 1550 if is_long else 750
            depth = rng_cal.uniform(0.08, 0.30) if is_long else rng_cal.uniform(0.15, 0.75)
            item = _build_niah_prompt(rng_cal, CAL_VAULT_NAMES, CAL_DISTRACTORS, target_len, depth, n_records=8)
            p_ids = tokenizer.encode(item["prompt"], add_special_tokens=True)
            n_ids = tokenizer.encode(item["needle_str"], add_special_tokens=False)
            span = _find_subseq_span(p_ids, n_ids)
            if span is None and len(n_ids) > 4:
                span = _find_subseq_span(p_ids, n_ids[2:-2])
            if span is None:
                # Fallback approximate span around depth
                approx = int(depth * len(p_ids))
                span = (max(1, approx - 12), min(len(p_ids) - 1, approx + 12))
            cal_niah.append({"prompt_ids": torch.tensor([p_ids], dtype=torch.long), "needle_span": span})

        # Build 40 strictly disjoint EVAL NIAH trials (20 medium L~768 + 20 long L~1600 beyond sliding_window=1024)
        rng_eval = random.Random(2026120899)
        eval_niah_trials = []
        for i in range(40):
            is_long = i >= 20
            target_len = 1580 if is_long else 750
            depth = rng_eval.uniform(0.06, 0.28) if is_long else rng_eval.uniform(0.15, 0.75)
            item = _build_niah_prompt(rng_eval, EVAL_VAULT_NAMES, EVAL_DISTRACTORS, target_len, depth, n_records=8)
            p_ids = tokenizer.encode(item["prompt"], add_special_tokens=True)
            c_ids = tokenizer.encode(item["target_code"], add_special_tokens=False)
            eval_niah_trials.append(
                {
                    "prompt_ids": torch.tensor([p_ids], dtype=torch.long),
                    "target_code": item["target_code"],
                    "code_ids": c_ids,
                    "is_long": is_long,
                    "prompt_len": len(p_ids),
                    "needle_depth_frac": round(depth, 4),
                }
            )
        print(
            f"[gemma3-h200] Datasets ready: cal_wt2={len(wt2_cal_seqs)}x512, eval_wt2={len(wt2_eval_seqs)}x512, "
            f"ood={len(ood_eval_seqs)}x512, cal_niah={len(cal_niah)}, eval_niah={len(eval_niah_trials)} "
            f"(long mean len={sum(t['prompt_len'] for t in eval_niah_trials if t['is_long'])/20:.0f})",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Calibration Phase (Strictly Disjoint CAL Splits Only!)
    # -----------------------------------------------------------------------
    print("[gemma3-h200] Phase 0: Calibration (colscale D, 0-bpw k_bias, Top-2% G&A heads)...", flush=True)
    # 0a. Capture per-layer input activation RMS colscale D for all 7 linear projections
    # Sites sharing identical inputs: (q/k/v -> q_proj), (o -> o_proj), (gate/up -> gate_proj), (down -> down_proj)
    cal_sq_sum: dict[tuple[int, str], Any] = {}
    cal_tok_cnt: dict[tuple[int, str], int] = {}
    hook_handles: list[Any] = []

    def _make_rms_hook(l_idx: int, site: str) -> Any:
        def _hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            x = inputs[0].detach().to(torch.float64)
            x2d = x.reshape(-1, x.shape[-1])
            key = (l_idx, site)
            if key not in cal_sq_sum:
                cal_sq_sum[key] = x2d.pow(2).sum(dim=0)
                cal_tok_cnt[key] = int(x2d.shape[0])
            else:
                cal_sq_sum[key] += x2d.pow(2).sum(dim=0)
                cal_tok_cnt[key] += int(x2d.shape[0])

        return _hook

    for l_idx, layer in enumerate(layers):
        hook_handles.append(layer.self_attn.q_proj.register_forward_pre_hook(_make_rms_hook(l_idx, "qkv")))
        hook_handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_make_rms_hook(l_idx, "o")))
        hook_handles.append(layer.mlp.gate_proj.register_forward_pre_hook(_make_rms_hook(l_idx, "gate_up")))
        hook_handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_rms_hook(l_idx, "down")))

    kv_ctrl = Gemma3KVQuantController(layers, device)
    kv_ctrl.install()
    kv_ctrl.reset_arm(mode="cal_kbias")

    with torch.no_grad():
        for seq_ids in wt2_cal_seqs:
            _ = model(input_ids=seq_ids.to(device), use_cache=False)

    for h in hook_handles:
        h.remove()
    hook_handles.clear()

    colscale_d: dict[tuple[int, str], Any] = {}
    for key, s_vec in cal_sq_sum.items():
        rms = (s_vec / max(cal_tok_cnt[key], 1)).sqrt().clamp_min(1e-5)
        colscale_d[key] = rms.to(torch.float32)  # on device
    kbias_diag = kv_ctrl.finalize_kbias()
    print(f"[gemma3-h200] k_bias calibration done: {kbias_diag}", flush=True)

    # 0b. Score all 384 KV heads on disjoint CAL NIAH prompts for G&A selection
    kv_ctrl.reset_arm(mode="cal_ga")
    with torch.no_grad():
        for item in cal_niah:
            kv_ctrl.current_needle_span = item["needle_span"]
            _ = model(input_ids=item["prompt_ids"].to(device), use_cache=False)
    kv_ctrl.current_needle_span = None
    ga_diag = kv_ctrl.finalize_ga_scores(cap_frac=Fraction(1, 50))
    ga_protected_set = {(int(l_idx), int(h_idx)) for l_idx, h_idx in ga_diag["protected_heads"]}
    # Matched-count deterministic Random-2% control (disjoint from ga_protected_set when possible)
    rng_rand2 = random.Random(2026120877)
    all_kv_keys = [(l_idx, h_idx) for l_idx in range(n_layers) for h_idx in range(n_kv_heads)]
    non_ga_keys = [k for k in all_kv_keys if k not in ga_protected_set]
    rand_protected_set = set(rng_rand2.sample(non_ga_keys, k=len(ga_protected_set)))
    print(
        f"[gemma3-h200] G&A calibration done: top {len(ga_protected_set)}/{n_layers*n_kv_heads} heads = "
        f"{sorted(ga_protected_set)}",
        flush=True,
    )

    # Compute exact BF16 reference logits on WT2 eval, OOD eval, and NIAH eval
    kv_ctrl.reset_arm(mode="bf16")
    bf16_wt2, ref_wt2_logprobs = _eval_lm_ppl_and_kl(model, wt2_eval_seqs, device, capture_ref=True)
    total_eval_tokens += bf16_wt2["tokens"]
    bf16_ood, ref_ood_logprobs = _eval_lm_ppl_and_kl(model, ood_eval_seqs, device, capture_ref=True)
    total_eval_tokens += bf16_ood["tokens"]
    bf16_niah, ref_niah_logprobs = (
        ({"accuracy": 1.0, "n_trials": 0, "tokens_processed": 0}, [])
        if is_mock_selftest and tokenizer is None
        else _eval_niah_suite(model, tokenizer, eval_niah_trials, device, capture_ref=True)
    )
    total_eval_tokens += int(bf16_niah.get("tokens_processed", 0))
    print(
        f"[gemma3-h200] BF16 refs: WT2 PPL={bf16_wt2['ppl']}, OOD PPL={bf16_ood['ppl']}, "
        f"NIAH acc={bf16_niah['accuracy']} ({bf16_niah.get('correct')}/{bf16_niah.get('n_trials')}), "
        f"elapsed={_check_budget('bf16_ref'):.1f}s",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # PART B: Top-2% G&A Head Protection + 2-bit Sink-4 / K3V2 + 0-bpw k_bias
    # (Run Part B BEFORE modifying any model weights in Parts A & C!)
    # -----------------------------------------------------------------------
    print("[gemma3-h200] Phase B: Running 8 live KV quantization arms across all 48 layers...", flush=True)
    exact_budgets = exact_kv_budget_table(total_kv_heads=n_layers * n_kv_heads)
    kv_arms_spec = [
        ("raw_kv2_no_kbias", 2, 2, False, 0, set(), "33/16", 2.0625),
        ("uniform_kv2_sink4_kbias", 2, 2, True, 4, set(), "17119/8192", round(17119 / 8192, 6)),
        (
            "ga2pct_kv2_sink4_kbias",
            2,
            2,
            True,
            4,
            ga_protected_set,
            exact_budgets["realized_gemma3_12b"]["kv2_sink4_exact"]["avg_bpw_q"],
            exact_budgets["realized_gemma3_12b"]["kv2_sink4_exact"]["avg_bpw_float"],
        ),
        ("uniform_k3v2_no_kbias", 3, 2, False, 0, set(), "41/16", 2.5625),
        ("uniform_k3v2_kbias", 3, 2, True, 0, set(), "41/16", 2.5625),
        (
            "ga2pct_k3v2_kbias",
            3,
            2,
            True,
            0,
            ga_protected_set,
            exact_budgets["realized_gemma3_12b"]["k3v2_streaming"]["avg_bpw_q"],
            exact_budgets["realized_gemma3_12b"]["k3v2_streaming"]["avg_bpw_float"],
        ),
        (
            "rand2pct_k3v2_kbias",
            3,
            2,
            True,
            0,
            rand_protected_set,
            exact_budgets["realized_gemma3_12b"]["k3v2_streaming"]["avg_bpw_q"],
            exact_budgets["realized_gemma3_12b"]["k3v2_streaming"]["avg_bpw_float"],
        ),
        ("uniform_k3v3_kbias", 3, 3, True, 0, set(), "49/16", 3.0625),
    ]
    if is_mock_selftest:
        kv_arms_spec = [kv_arms_spec[0], kv_arms_spec[4], kv_arms_spec[5]]

    part_b_arms: dict[str, Any] = {
        "bf16_kv": {
            "bpw_q": "16",
            "bpw_float": 16.0,
            "wt2": bf16_wt2,
            "niah": bf16_niah,
        }
    }
    for arm_name, kb, vb, sep, sink, prot, bpw_q, bpw_f in kv_arms_spec:
        t_arm = time.monotonic()
        kv_ctrl.reset_arm(mode="kv_quant", k_bits=kb, v_bits=vb, k_bias_sep=sep, sink_tokens=sink, protected_heads=prot)
        wt2_res, _ = _eval_lm_ppl_and_kl(model, wt2_eval_seqs, device, ref_logprobs=ref_wt2_logprobs)
        total_eval_tokens += wt2_res["tokens"]
        wt2_sqnr = kv_ctrl.sqnr_summary()

        # Reset SQNR before NIAH or keep combined? Let's log WT2 SQNR and run NIAH
        if is_mock_selftest and tokenizer is None:
            niah_res = {"accuracy": 1.0, "n_trials": 0, "mean_first_answer_kl": 0.0, "tokens_processed": 0}
        else:
            niah_res, _ = _eval_niah_suite(model, tokenizer, eval_niah_trials, device, ref_first_logprobs=ref_niah_logprobs)
            total_eval_tokens += int(niah_res.get("tokens_processed", 0))

        part_b_arms[arm_name] = {
            "k_bits": kb,
            "v_bits": vb,
            "k_bias_sep": sep,
            "sink_tokens": sink,
            "protected_heads_count": len(prot),
            "bpw_q": bpw_q,
            "bpw_float": bpw_f,
            "wt2": wt2_res,
            "niah": niah_res,
            "kv_sqnr_wt2": wt2_sqnr,
            "wall_s": round(time.monotonic() - t_arm, 2),
        }
        print(
            f"  [Part B] {arm_name:28s} bpw={bpw_f:.4f} | WT2 PPL={wt2_res['ppl']:.4f} KL={wt2_res['mean_kl']:.6f} | "
            f"NIAH={niah_res['accuracy']*100:.1f}% (long={niah_res.get('long_context_acc', 0)*100:.1f}%) "
            f"ansKL={niah_res['mean_first_answer_kl']:.5f} | K_SQNR={wt2_sqnr['k_pooled_sqnr_db']:.2f}dB "
            f"({time.monotonic()-t_arm:.1f}s)",
            flush=True,
        )
        _check_budget(f"part_b_{arm_name}")

    # Uninstall KV controller cleanly so Parts A & C run pure native BF16 attention
    kv_ctrl.reset_arm(mode="bf16")
    kv_ctrl.uninstall()

    # Compute Part B kill-gate verdicts honestly
    part_b_gates: dict[str, Any] = {}
    if not is_mock_selftest:
        ref_acc = bf16_niah["accuracy"]
        for pair_label, base_k, ga_k in [
            ("k3v2_streaming", "uniform_k3v2_kbias", "ga2pct_k3v2_kbias"),
            ("kv2_sink4", "uniform_kv2_sink4_kbias", "ga2pct_kv2_sink4_kbias"),
        ]:
            base_drop = max(ref_acc - part_b_arms[base_k]["niah"]["accuracy"], 0.0)
            ga_drop = max(ref_acc - part_b_arms[ga_k]["niah"]["accuracy"], 0.0)
            drop_red_pct = ((base_drop - ga_drop) / base_drop * 100.0) if base_drop > 1e-9 else None
            base_wt2_kl = part_b_arms[base_k]["wt2"]["mean_kl"]
            ga_wt2_kl = part_b_arms[ga_k]["wt2"]["mean_kl"]
            kl_red_pct = ((base_wt2_kl - ga_wt2_kl) / base_wt2_kl * 100.0) if base_wt2_kl > 1e-9 else None
            base_ans_kl = part_b_arms[base_k]["niah"]["mean_first_answer_kl"]
            ga_ans_kl = part_b_arms[ga_k]["niah"]["mean_first_answer_kl"]
            ans_kl_red_pct = ((base_ans_kl - ga_ans_kl) / base_ans_kl * 100.0) if base_ans_kl > 1e-9 else None
            part_b_gates[pair_label] = {
                "wt2_kl_le_0p019999": bool(ga_wt2_kl <= 0.019999),
                "ga_wt2_kl": ga_wt2_kl,
                "base_wt2_kl": base_wt2_kl,
                "wt2_kl_reduction_pct": round(kl_red_pct, 2) if kl_red_pct is not None else None,
                "base_niah_drop": round(base_drop, 4),
                "ga_niah_drop": round(ga_drop, 4),
                "niah_drop_reduction_pct": round(drop_red_pct, 2) if drop_red_pct is not None else None,
                "niah_drop_cut_ge_30pct": bool(drop_red_pct is not None and drop_red_pct >= 30.0),
                "base_ans_kl": base_ans_kl,
                "ga_ans_kl": ga_ans_kl,
                "ans_kl_reduction_pct": round(ans_kl_red_pct, 2) if ans_kl_red_pct is not None else None,
            }

    # -----------------------------------------------------------------------
    # Backup Original BF16 Weights to CPU RAM (allows instant arm swaps in Parts A & C)
    # -----------------------------------------------------------------------
    print("[gemma3-h200] Backing up linear weights to host RAM for exact arm swaps...", flush=True)
    orig_weights_cpu: dict[tuple[int, str], Any] = {}
    linear_names = (
        ("q_proj", lambda lyr: lyr.self_attn.q_proj),
        ("k_proj", lambda lyr: lyr.self_attn.k_proj),
        ("v_proj", lambda lyr: lyr.self_attn.v_proj),
        ("o_proj", lambda lyr: lyr.self_attn.o_proj),
        ("gate_proj", lambda lyr: lyr.mlp.gate_proj),
        ("up_proj", lambda lyr: lyr.mlp.up_proj),
        ("down_proj", lambda lyr: lyr.mlp.down_proj),
    )
    for l_idx, layer in enumerate(layers):
        for lname, getter in linear_names:
            orig_weights_cpu[(l_idx, lname)] = getter(layer).weight.detach().cpu().clone()

    def _restore_all_weights() -> None:
        with torch.no_grad():
            for l_idx, layer in enumerate(layers):
                for lname, getter in linear_names:
                    getter(layer).weight.data.copy_(orig_weights_cpu[(l_idx, lname)], non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # -----------------------------------------------------------------------
    # PART A: Real CW(3840, 100) vs I_15 (x) H_256 on Gemma-3-12B d=3840 Layers
    # -----------------------------------------------------------------------
    print("[gemma3-h200] Phase A: Real CW(3840,100) vs I_15 (x) H_256 on d_model layers...", flush=True)
    if d_model == 3840:
        cw_r = 32
        h_blk_size = 256
    else:
        # Mock selftest mode: verify CW(3840, 100) on synthetic probe AND use compatible small H_blk
        cw_r = 32
        h_blk_size = 256
    cw3840 = TorchCWTransform(pairs_json_path, r=cw_r, device=device, b_idx=0, c_idx=0)
    cw_parity = cw3840.verify_parity(device)
    h256 = _build_sylvester_hadamard_torch(h_blk_size, device, torch.float32)
    h256_f64 = _build_sylvester_hadamard_torch(h_blk_size, device, torch.float64)

    part_a_results: dict[str, Any] = {
        "cw_parity_gpu": cw_parity,
        "layerwise_weight_diagnostics": [],
        "layerwise_activation_diagnostics": [],
        "weight_quant_end_to_end": {},
        "activation_quant_end_to_end": {},
    }

    if d_model == 3840:
        # A1a. Layerwise weight diagnostics across ALL 48 layers (q_proj and gate_proj, in_features=3840)
        w_cw_wins_g128 = 0
        w_cw_wins_row = 0
        w_sum_gain_g128 = 0.0
        w_sum_gain_row = 0.0
        with torch.no_grad():
            for l_idx, layer in enumerate(layers):
                for proj_name, mod in (("q_proj", layer.self_attn.q_proj), ("gate_proj", layer.mlp.gate_proj)):
                    W = mod.weight.detach().to(torch.float32)  # [out, 3840]
                    Z_h = _block_h256_transform(W, h256)
                    Z_c = cw3840.forward(W, use_f64=False)

                    W_id_g = _quant_sym_midriser_torch(W, 4, 128)
                    W_h_g = _block_h256_transform(_quant_sym_midriser_torch(Z_h, 4, 128), h256)
                    W_c_g = cw3840.inverse(_quant_sym_midriser_torch(Z_c, 4, 128), use_f64=False)

                    W_id_r = _quant_sym_midriser_torch(W, 4, None)
                    W_h_r = _block_h256_transform(_quant_sym_midriser_torch(Z_h, 4, None), h256)
                    W_c_r = cw3840.inverse(_quant_sym_midriser_torch(Z_c, 4, None), use_f64=False)

                    sq_id_g, sq_h_g, sq_c_g = _sqnr_db_torch(W, W_id_g), _sqnr_db_torch(W, W_h_g), _sqnr_db_torch(W, W_c_g)
                    sq_id_r, sq_h_r, sq_c_r = _sqnr_db_torch(W, W_id_r), _sqnr_db_torch(W, W_h_r), _sqnr_db_torch(W, W_c_r)
                    gain_g = sq_c_g - sq_h_g
                    gain_r = sq_c_r - sq_h_r
                    if gain_g > 0.0:
                        w_cw_wins_g128 += 1
                    if gain_r > 0.0:
                        w_cw_wins_row += 1
                    w_sum_gain_g128 += gain_g
                    w_sum_gain_row += gain_r

                    part_a_results["layerwise_weight_diagnostics"].append(
                        {
                            "layer": l_idx,
                            "proj": proj_name,
                            "crest_unrot": round(_crest_factor_torch(W), 4),
                            "crest_h256": round(_crest_factor_torch(Z_h), 4),
                            "crest_cw3840": round(_crest_factor_torch(Z_c), 4),
                            "g128_imb_h256": round(_group_rms_imbalance_torch(Z_h, 128), 4),
                            "g128_imb_cw3840": round(_group_rms_imbalance_torch(Z_c, 128), 4),
                            "sqnr_4b_g128_unrot": round(sq_id_g, 4),
                            "sqnr_4b_g128_h256": round(sq_h_g, 4),
                            "sqnr_4b_g128_cw3840": round(sq_c_g, 4),
                            "cw_minus_h256_g128_db": round(gain_g, 4),
                            "sqnr_4b_row_unrot": round(sq_id_r, 4),
                            "sqnr_4b_row_h256": round(sq_h_r, 4),
                            "sqnr_4b_row_cw3840": round(sq_c_r, 4),
                            "cw_minus_h256_row_db": round(gain_r, 4),
                        }
                    )

        n_w_diag = len(part_a_results["layerwise_weight_diagnostics"])
        part_a_results["weight_diagnostics_summary"] = {
            "matrices_tested": n_w_diag,
            "cw_wins_4b_g128": w_cw_wins_g128,
            "cw_wins_4b_row": w_cw_wins_row,
            "mean_cw_minus_h256_g128_db": round(w_sum_gain_g128 / n_w_diag, 4),
            "mean_cw_minus_h256_row_db": round(w_sum_gain_row / n_w_diag, 4),
            "mean_crest_unrot": round(sum(d["crest_unrot"] for d in part_a_results["layerwise_weight_diagnostics"]) / n_w_diag, 4),
            "mean_crest_h256": round(sum(d["crest_h256"] for d in part_a_results["layerwise_weight_diagnostics"]) / n_w_diag, 4),
            "mean_crest_cw3840": round(sum(d["crest_cw3840"] for d in part_a_results["layerwise_weight_diagnostics"]) / n_w_diag, 4),
        }

        # A1b. Layerwise REAL HELD-OUT ACTIVATION diagnostics across ALL 48 layers (2 sites per layer: attn_in, mlp_in)
        act_samples: dict[tuple[int, str], list[Any]] = {}
        act_hooks: list[Any] = []

        def _make_act_capture(l_idx: int, site: str) -> Any:
            def _hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
                x = inputs[0].detach().reshape(-1, d_model)  # [L, 3840]
                act_samples.setdefault((l_idx, site), []).append(x.to(torch.float32))

            return _hook

        for l_idx, layer in enumerate(layers):
            act_hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(_make_act_capture(l_idx, "attn_in")))
            act_hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(_make_act_capture(l_idx, "mlp_in")))

        with torch.no_grad():
            for seq_ids in wt2_eval_seqs[:4]:  # 4 held-out WT2 sequences = 2,048 real tokens across all 48 layers
                _ = model(input_ids=seq_ids.to(device), use_cache=False)

        for h in act_hooks:
            h.remove()
        act_hooks.clear()

        a_cw_wins_g128 = 0
        a_cw_wins_row = 0
        a_sum_gain_g128 = 0.0
        a_sum_gain_row = 0.0
        with torch.no_grad():
            for l_idx in range(n_layers):
                for site in ("attn_in", "mlp_in"):
                    X = torch.cat(act_samples[(l_idx, site)], dim=0)  # [2048, 3840]
                    # Measure cross-block energy concentration before rotation (15 blocks of 256)
                    X_blk = X.reshape(X.shape[0], 15, 256)
                    blk_rms = X_blk.pow(2).mean(dim=-1).sqrt()  # [T, 15]
                    blk_imb_raw = float((blk_rms.amax(dim=-1) / blk_rms.mean(dim=-1).clamp_min(1e-12)).mean().item())
                    # Channel-level spike ratio (top-1 channel squared energy / mean channel squared energy)
                    ch_e = X.pow(2).mean(dim=0)
                    top1_ch_ratio = float((ch_e.max() / ch_e.mean().clamp_min(1e-12)).item())

                    Z_h = _block_h256_transform(X, h256)
                    Z_c = cw3840.forward(X, use_f64=False)

                    X_id_g = _quant_sym_midriser_torch(X, 4, 128)
                    X_h_g = _block_h256_transform(_quant_sym_midriser_torch(Z_h, 4, 128), h256)
                    X_c_g = cw3840.inverse(_quant_sym_midriser_torch(Z_c, 4, 128), use_f64=False)

                    X_id_r = _quant_sym_midriser_torch(X, 4, None)
                    X_h_r = _block_h256_transform(_quant_sym_midriser_torch(Z_h, 4, None), h256)
                    X_c_r = cw3840.inverse(_quant_sym_midriser_torch(Z_c, 4, None), use_f64=False)

                    sq_id_g, sq_h_g, sq_c_g = _sqnr_db_torch(X, X_id_g), _sqnr_db_torch(X, X_h_g), _sqnr_db_torch(X, X_c_g)
                    sq_id_r, sq_h_r, sq_c_r = _sqnr_db_torch(X, X_id_r), _sqnr_db_torch(X, X_h_r), _sqnr_db_torch(X, X_c_r)
                    gain_g = sq_c_g - sq_h_g
                    gain_r = sq_c_r - sq_h_r
                    if gain_g > 0.0:
                        a_cw_wins_g128 += 1
                    if gain_r > 0.0:
                        a_cw_wins_row += 1
                    a_sum_gain_g128 += gain_g
                    a_sum_gain_row += gain_r

                    part_a_results["layerwise_activation_diagnostics"].append(
                        {
                            "layer": l_idx,
                            "site": site,
                            "raw_block256_rms_imbalance": round(blk_imb_raw, 4),
                            "raw_top1_channel_energy_ratio": round(top1_ch_ratio, 2),
                            "crest_unrot": round(_crest_factor_torch(X), 4),
                            "crest_h256": round(_crest_factor_torch(Z_h), 4),
                            "crest_cw3840": round(_crest_factor_torch(Z_c), 4),
                            "g128_imb_h256": round(_group_rms_imbalance_torch(Z_h, 128), 4),
                            "g128_imb_cw3840": round(_group_rms_imbalance_torch(Z_c, 128), 4),
                            "sqnr_4b_g128_unrot": round(sq_id_g, 4),
                            "sqnr_4b_g128_h256": round(sq_h_g, 4),
                            "sqnr_4b_g128_cw3840": round(sq_c_g, 4),
                            "cw_minus_h256_g128_db": round(gain_g, 4),
                            "sqnr_4b_row_unrot": round(sq_id_r, 4),
                            "sqnr_4b_row_h256": round(sq_h_r, 4),
                            "sqnr_4b_row_cw3840": round(sq_c_r, 4),
                            "cw_minus_h256_row_db": round(gain_r, 4),
                        }
                    )
        act_samples.clear()

        n_a_diag = len(part_a_results["layerwise_activation_diagnostics"])
        part_a_results["activation_diagnostics_summary"] = {
            "sites_tested": n_a_diag,
            "cw_wins_4b_g128": a_cw_wins_g128,
            "cw_wins_4b_row": a_cw_wins_row,
            "mean_cw_minus_h256_g128_db": round(a_sum_gain_g128 / n_a_diag, 4),
            "mean_cw_minus_h256_row_db": round(a_sum_gain_row / n_a_diag, 4),
            "max_cw_minus_h256_row_db": round(max(d["cw_minus_h256_row_db"] for d in part_a_results["layerwise_activation_diagnostics"]), 4),
            "min_cw_minus_h256_row_db": round(min(d["cw_minus_h256_row_db"] for d in part_a_results["layerwise_activation_diagnostics"]), 4),
            "mean_crest_unrot": round(sum(d["crest_unrot"] for d in part_a_results["layerwise_activation_diagnostics"]) / n_a_diag, 4),
            "mean_crest_h256": round(sum(d["crest_h256"] for d in part_a_results["layerwise_activation_diagnostics"]) / n_a_diag, 4),
            "mean_crest_cw3840": round(sum(d["crest_cw3840"] for d in part_a_results["layerwise_activation_diagnostics"]) / n_a_diag, 4),
            "mean_g128_imb_h256": round(sum(d["g128_imb_h256"] for d in part_a_results["layerwise_activation_diagnostics"]) / n_a_diag, 4),
            "mean_g128_imb_cw3840": round(sum(d["g128_imb_cw3840"] for d in part_a_results["layerwise_activation_diagnostics"]) / n_a_diag, 4),
        }
        print(
            f"  [Part A diag] Weights CW-H256: g128={part_a_results['weight_diagnostics_summary']['mean_cw_minus_h256_g128_db']:+.4f}dB "
            f"(CW wins {w_cw_wins_g128}/{n_w_diag}), row={part_a_results['weight_diagnostics_summary']['mean_cw_minus_h256_row_db']:+.4f}dB "
            f"(CW wins {w_cw_wins_row}/{n_w_diag}) | Acts CW-H256: g128={part_a_results['activation_diagnostics_summary']['mean_cw_minus_h256_g128_db']:+.4f}dB "
            f"(CW wins {a_cw_wins_g128}/{n_a_diag}), row={part_a_results['activation_diagnostics_summary']['mean_cw_minus_h256_row_db']:+.4f}dB "
            f"(CW wins {a_cw_wins_row}/{n_a_diag})",
            flush=True,
        )

        # A2. End-to-End Downstream WikiText-2 PPL & KL on ALL 240 d_in=3840 weight matrices
        d3840_projs = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
        d3840_getters = {
            "q_proj": lambda lyr: lyr.self_attn.q_proj,
            "k_proj": lambda lyr: lyr.self_attn.k_proj,
            "v_proj": lambda lyr: lyr.self_attn.v_proj,
            "gate_proj": lambda lyr: lyr.mlp.gate_proj,
            "up_proj": lambda lyr: lyr.mlp.up_proj,
        }
        for cfg_name, bits, gsize in (("w4_row", 4, None), ("w4_g128", 4, 128), ("w3_g128", 3, 128)):
            part_a_results["weight_quant_end_to_end"][cfg_name] = {}
            for rot_name in ("unrotated", "i15_x_h256", "cw3840_100"):
                t_arm = time.monotonic()
                _restore_all_weights()
                with torch.no_grad():
                    for l_idx, layer in enumerate(layers):
                        for pname in d3840_projs:
                            mod = d3840_getters[pname](layer)
                            W = mod.weight.data.to(torch.float32)
                            if rot_name == "unrotated":
                                Wh = _quant_sym_midriser_torch(W, bits, gsize)
                            elif rot_name == "i15_x_h256":
                                Z = _block_h256_transform(W, h256)
                                Wh = _block_h256_transform(_quant_sym_midriser_torch(Z, bits, gsize), h256)
                            else:
                                Z = cw3840.forward(W, use_f64=False)
                                Wh = cw3840.inverse(_quant_sym_midriser_torch(Z, bits, gsize), use_f64=False)
                            mod.weight.data.copy_(Wh.to(torch.bfloat16))
                wt2_res, _ = _eval_lm_ppl_and_kl(model, wt2_eval_seqs, device, ref_logprobs=ref_wt2_logprobs)
                total_eval_tokens += wt2_res["tokens"]
                wt2_res["wall_s"] = round(time.monotonic() - t_arm, 2)
                part_a_results["weight_quant_end_to_end"][cfg_name][rot_name] = wt2_res
                print(
                    f"  [Part A {cfg_name}] {rot_name:12s} | WT2 PPL={wt2_res['ppl']:.4f} KL={wt2_res['mean_kl']:.6f} "
                    f"({wt2_res['wall_s']:.1f}s)",
                    flush=True,
                )
            _check_budget(f"part_a_{cfg_name}")

        # A3. End-to-End Activation Quantization (W16A4 per-token row & g128) on ALL 48 layers d=3840
        _restore_all_weights()
        for act_cfg, bits, gsize in (("w16a4_row", 4, None), ("w16a4_g128", 4, 128)):
            part_a_results["activation_quant_end_to_end"][act_cfg] = {}
            for rot_name in ("unrotated", "i15_x_h256", "cw3840_100"):
                t_arm = time.monotonic()
                a_hooks: list[Any] = []

                def _make_aquant_hook(r_name: str, b_w: int, gs: int | None) -> Any:
                    def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                        # Applied to output of input_layernorm & pre_feedforward_layernorm (both feed d=3840 linears!)
                        x = out.to(torch.float32)
                        if r_name == "unrotated":
                            xh = _quant_sym_midriser_torch(x, b_w, gs)
                        elif r_name == "i15_x_h256":
                            z = _block_h256_transform(x, h256)
                            xh = _block_h256_transform(_quant_sym_midriser_torch(z, b_w, gs), h256)
                        else:
                            z = cw3840.forward(x, use_f64=False)
                            xh = cw3840.inverse(_quant_sym_midriser_torch(z, b_w, gs), use_f64=False)
                        return xh.to(out.dtype)

                    return _hook

                for layer in layers:
                    a_hooks.append(layer.input_layernorm.register_forward_hook(_make_aquant_hook(rot_name, bits, gsize)))
                    a_hooks.append(
                        layer.pre_feedforward_layernorm.register_forward_hook(_make_aquant_hook(rot_name, bits, gsize))
                    )
                wt2_res, _ = _eval_lm_ppl_and_kl(model, wt2_eval_seqs, device, ref_logprobs=ref_wt2_logprobs)
                total_eval_tokens += wt2_res["tokens"]
                for h in a_hooks:
                    h.remove()
                wt2_res["wall_s"] = round(time.monotonic() - t_arm, 2)
                part_a_results["activation_quant_end_to_end"][act_cfg][rot_name] = wt2_res
                print(
                    f"  [Part A {act_cfg}] {rot_name:12s} | WT2 PPL={wt2_res['ppl']:.4f} KL={wt2_res['mean_kl']:.6f} "
                    f"({wt2_res['wall_s']:.1f}s)",
                    flush=True,
                )
            _check_budget(f"part_a_{act_cfg}")

        # A4. Joint W4A4-row & W4A4-g128 on all 240 d=3840 projections (tests QuIP#/QuaRot joint basis!)
        for joint_cfg, bits, gsize in (("w4a4_row", 4, None), ("w4a4_g128", 4, 128)):
            part_a_results["activation_quant_end_to_end"][joint_cfg] = {}
            for rot_name in ("unrotated", "i15_x_h256", "cw3840_100"):
                t_arm = time.monotonic()
                _restore_all_weights()
                with torch.no_grad():
                    for l_idx, layer in enumerate(layers):
                        for pname in d3840_projs:
                            mod = d3840_getters[pname](layer)
                            W = mod.weight.data.to(torch.float32)
                            if rot_name == "unrotated":
                                Wh = _quant_sym_midriser_torch(W, bits, gsize)
                            elif rot_name == "i15_x_h256":
                                Z = _block_h256_transform(W, h256)
                                Wh = _block_h256_transform(_quant_sym_midriser_torch(Z, bits, gsize), h256)
                            else:
                                Z = cw3840.forward(W, use_f64=False)
                                Wh = cw3840.inverse(_quant_sym_midriser_torch(Z, bits, gsize), use_f64=False)
                            mod.weight.data.copy_(Wh.to(torch.bfloat16))
                a_hooks = []

                def _make_jhook(r_name: str, b_w: int, gs: int | None) -> Any:
                    def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                        x = out.to(torch.float32)
                        if r_name == "unrotated":
                            xh = _quant_sym_midriser_torch(x, b_w, gs)
                        elif r_name == "i15_x_h256":
                            z = _block_h256_transform(x, h256)
                            xh = _block_h256_transform(_quant_sym_midriser_torch(z, b_w, gs), h256)
                        else:
                            z = cw3840.forward(x, use_f64=False)
                            xh = cw3840.inverse(_quant_sym_midriser_torch(z, b_w, gs), use_f64=False)
                        return xh.to(out.dtype)

                    return _hook

                for layer in layers:
                    a_hooks.append(layer.input_layernorm.register_forward_hook(_make_jhook(rot_name, bits, gsize)))
                    a_hooks.append(layer.pre_feedforward_layernorm.register_forward_hook(_make_jhook(rot_name, bits, gsize)))
                wt2_res, _ = _eval_lm_ppl_and_kl(model, wt2_eval_seqs, device, ref_logprobs=ref_wt2_logprobs)
                total_eval_tokens += wt2_res["tokens"]
                for h in a_hooks:
                    h.remove()
                wt2_res["wall_s"] = round(time.monotonic() - t_arm, 2)
                part_a_results["activation_quant_end_to_end"][joint_cfg][rot_name] = wt2_res
                print(
                    f"  [Part A {joint_cfg}] {rot_name:12s} | WT2 PPL={wt2_res['ppl']:.4f} KL={wt2_res['mean_kl']:.6f} "
                    f"({wt2_res['wall_s']:.1f}s)",
                    flush=True,
                )
            _check_budget(f"part_a_{joint_cfg}")

    # -----------------------------------------------------------------------
    # PART C: Gemma-3-12B Isometric (W D) H_8 vs Legacy (W H_8) D
    # AND Symmetric Strang (W D^{1/2}) H_8 D^{1/2} on ID + OOD
    # -----------------------------------------------------------------------
    print("[gemma3-h200] Phase C: Gemma-3-12B Isometric (W D) H_8 vs Legacy vs Strang (ID & OOD)...", flush=True)
    _restore_all_weights()
    h8 = _build_sylvester_hadamard_torch(8, device, torch.float32)

    def _quant_h8_variant(W: Any, d_vec: Any, variant: str, bits: int, group_size: int) -> Any:
        rows, cols = W.shape
        d_row = d_vec.to(device=W.device, dtype=torch.float32).unsqueeze(0)
        d_half = d_row.sqrt()
        if variant == "raw_rtn":
            return _quant_sym_midriser_torch(W, bits, group_size)
        if variant == "unscaled_H8":
            z = (W.reshape(-1, 8) @ h8).reshape(rows, cols)
            zq = _quant_sym_midriser_torch(z, bits, group_size)
            return (zq.reshape(-1, 8) @ h8).reshape(rows, cols)
        if variant == "legacy_W_H8_D":
            z = (W.reshape(-1, 8) @ h8).reshape(rows, cols) * d_row
            zq = _quant_sym_midriser_torch(z, bits, group_size)
            return ((zq / d_row).reshape(-1, 8) @ h8).reshape(rows, cols)
        if variant == "strang_Dhalf_H8_Dhalf":
            z = ((W * d_half).reshape(-1, 8) @ h8).reshape(rows, cols) * d_half
            zq = _quant_sym_midriser_torch(z, bits, group_size)
            return (((zq / d_half).reshape(-1, 8) @ h8).reshape(rows, cols)) / d_half
        if variant == "isometric_W_D_H8":
            z = ((W * d_row).reshape(-1, 8) @ h8).reshape(rows, cols)
            zq = _quant_sym_midriser_torch(z, bits, group_size)
            return ((zq.reshape(-1, 8) @ h8).reshape(rows, cols)) / d_row
        raise ValueError(f"Unknown Part C variant: {variant}")

    # C1. Layer-level ID (WT2 test), OOD-domain (MBPP+GSM8K), and OOD-channel-shift SQNR on representative layers
    probe_layers = [0, 5, 11, 17, 23, 29, 35, 47] if n_layers >= 48 else list(range(n_layers))
    probe_sites = (
        ("q_proj", "qkv", lambda lyr: lyr.self_attn.q_proj),
        ("o_proj", "o", lambda lyr: lyr.self_attn.o_proj),
        ("gate_proj", "gate_up", lambda lyr: lyr.mlp.gate_proj),
        ("down_proj", "down", lambda lyr: lyr.mlp.down_proj),
    )
    id_acts_c: dict[tuple[int, str], list[Any]] = {}
    ood_acts_c: dict[tuple[int, str], list[Any]] = {}
    c_hooks: list[Any] = []
    cur_bucket = id_acts_c

    def _make_c_hook(l_idx: int, pname: str) -> Any:
        def _hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            cur_bucket.setdefault((l_idx, pname), []).append(x.to(torch.float32))

        return _hook

    for l_idx in probe_layers:
        for pname, _, getter in probe_sites:
            c_hooks.append(getter(layers[l_idx]).register_forward_pre_hook(_make_c_hook(l_idx, pname)))

    with torch.no_grad():
        for seq_ids in wt2_eval_seqs[:2]:
            _ = model(input_ids=seq_ids.to(device), use_cache=False)
        cur_bucket = ood_acts_c
        for seq_ids in ood_eval_seqs[:2]:
            _ = model(input_ids=seq_ids.to(device), use_cache=False)

    for h in c_hooks:
        h.remove()
    c_hooks.clear()

    c_variants = ("raw_rtn", "unscaled_H8", "legacy_W_H8_D", "strang_Dhalf_H8_Dhalf", "isometric_W_D_H8")
    part_c_layer_summary: dict[str, Any] = {}
    with torch.no_grad():
        for bit_cfg, bits, gsize in (("3bit_g8", 3, 8), ("4bit_g128", 4, 128)):
            agg: dict[str, dict[str, list[float]]] = {
                v: {"id_sqnr": [], "ood_domain_sqnr": [], "ood_shift_sqnr": [], "w_sqnr": []} for v in c_variants
            }
            kappa_list: list[float] = []
            for l_idx in probe_layers:
                for pname, site_key, getter in probe_sites:
                    W = getter(layers[l_idx]).weight.detach().to(torch.float32)
                    d_vec = colscale_d[(l_idx, site_key)]
                    kappa_list.append(float((d_vec.max() / d_vec.min().clamp_min(1e-8)).item()))
                    X_id = torch.cat(id_acts_c[(l_idx, pname)], dim=0)
                    X_ood_dom = torch.cat(ood_acts_c[(l_idx, pname)], dim=0)
                    # Channel-shifted OOD: roll within each 8-block by 4 channels (swaps loud/quiet slots inside H_8!)
                    X_ood_sh = torch.roll(X_id.reshape(X_id.shape[0], -1, 8), shifts=4, dims=-1).reshape_as(X_id)
                    Y_id = X_id @ W.T
                    Y_ood_dom = X_ood_dom @ W.T
                    Y_ood_sh = X_ood_sh @ W.T
                    for v in c_variants:
                        Wh = _quant_h8_variant(W, d_vec, v, bits, gsize)
                        agg[v]["id_sqnr"].append(_sqnr_db_torch(Y_id, X_id @ Wh.T))
                        agg[v]["ood_domain_sqnr"].append(_sqnr_db_torch(Y_ood_dom, X_ood_dom @ Wh.T))
                        agg[v]["ood_shift_sqnr"].append(_sqnr_db_torch(Y_ood_sh, X_ood_sh @ Wh.T))
                        agg[v]["w_sqnr"].append(_sqnr_db_torch(W, Wh))
            res_cfg: dict[str, Any] = {
                "matrices_evaluated": len(probe_layers) * len(probe_sites),
                "mean_kappa_D": round(sum(kappa_list) / max(len(kappa_list), 1), 2),
                "max_kappa_D": round(max(kappa_list), 2),
                "variants": {},
            }
            for v in c_variants:
                res_cfg["variants"][v] = {
                    k: round(sum(vals) / max(len(vals), 1), 4) for k, vals in agg[v].items()
                }
            res_cfg["delta_iso_minus_legacy_id_db"] = round(
                res_cfg["variants"]["isometric_W_D_H8"]["id_sqnr"]
                - res_cfg["variants"]["legacy_W_H8_D"]["id_sqnr"],
                4,
            )
            res_cfg["delta_iso_minus_strang_id_db"] = round(
                res_cfg["variants"]["isometric_W_D_H8"]["id_sqnr"]
                - res_cfg["variants"]["strang_Dhalf_H8_Dhalf"]["id_sqnr"],
                4,
            )
            res_cfg["delta_strang_minus_iso_ood_domain_db"] = round(
                res_cfg["variants"]["strang_Dhalf_H8_Dhalf"]["ood_domain_sqnr"]
                - res_cfg["variants"]["isometric_W_D_H8"]["ood_domain_sqnr"],
                4,
            )
            res_cfg["delta_strang_minus_iso_ood_shift_db"] = round(
                res_cfg["variants"]["strang_Dhalf_H8_Dhalf"]["ood_shift_sqnr"]
                - res_cfg["variants"]["isometric_W_D_H8"]["ood_shift_sqnr"],
                4,
            )
            part_c_layer_summary[bit_cfg] = res_cfg
            print(
                f"  [Part C layer {bit_cfg}] iso-leg ID={res_cfg['delta_iso_minus_legacy_id_db']:+.4f}dB | "
                f"iso-str ID={res_cfg['delta_iso_minus_strang_id_db']:+.4f}dB | "
                f"str-iso OOD-dom={res_cfg['delta_strang_minus_iso_ood_domain_db']:+.4f}dB | "
                f"str-iso OOD-shift={res_cfg['delta_strang_minus_iso_ood_shift_db']:+.4f}dB",
                flush=True,
            )

    id_acts_c.clear()
    ood_acts_c.clear()

    # C2. End-to-End Full 336-Linear Gemma-3-12B WT2 (ID) & MBPP+GSM8K (OOD) PPL & KL
    site_map = {
        "q_proj": "qkv",
        "k_proj": "qkv",
        "v_proj": "qkv",
        "o_proj": "o",
        "gate_proj": "gate_up",
        "up_proj": "gate_up",
        "down_proj": "down",
    }
    part_c_e2e: dict[str, Any] = {}
    e2e_bit_cfgs = (("3bit_g128", 3, 128), ("4bit_g128", 4, 128)) if not is_mock_selftest else (("4bit_g128", 4, 128),)
    e2e_vars = ("unscaled_H8", "legacy_W_H8_D", "strang_Dhalf_H8_Dhalf", "isometric_W_D_H8")
    for bit_cfg, bits, gsize in e2e_bit_cfgs:
        part_c_e2e[bit_cfg] = {}
        for v in e2e_vars:
            t_arm = time.monotonic()
            _restore_all_weights()
            with torch.no_grad():
                for l_idx, layer in enumerate(layers):
                    for lname, getter in linear_names:
                        mod = getter(layer)
                        W = mod.weight.data.to(torch.float32)
                        Wh = _quant_h8_variant(W, colscale_d[(l_idx, site_map[lname])], v, bits, gsize)
                        mod.weight.data.copy_(Wh.to(torch.bfloat16))
            wt2_res, _ = _eval_lm_ppl_and_kl(model, wt2_eval_seqs, device, ref_logprobs=ref_wt2_logprobs)
            ood_res, _ = _eval_lm_ppl_and_kl(model, ood_eval_seqs, device, ref_logprobs=ref_ood_logprobs)
            total_eval_tokens += wt2_res["tokens"] + ood_res["tokens"]
            part_c_e2e[bit_cfg][v] = {
                "wt2_id": wt2_res,
                "ood_code_math": ood_res,
                "wall_s": round(time.monotonic() - t_arm, 2),
            }
            print(
                f"  [Part C e2e {bit_cfg}] {v:22s} | WT2 PPL={wt2_res['ppl']:.4f} KL={wt2_res['mean_kl']:.6f} | "
                f"OOD PPL={ood_res['ppl']:.4f} KL={ood_res['mean_kl']:.6f} ({time.monotonic()-t_arm:.1f}s)",
                flush=True,
            )
        _check_budget(f"part_c_{bit_cfg}")

    # Clean teardown & zero-VRAM verification
    _restore_all_weights()
    orig_weights_cpu.clear()
    colscale_d.clear()
    del ref_wt2_logprobs, ref_ood_logprobs, ref_niah_logprobs, text_model, layers, model, kv_ctrl, cw3840, h256, h256_f64, h8
    gc.collect()
    peak_vram_gib = 0.0
    teardown_vram_bytes = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_gib = float(torch.cuda.max_memory_allocated(device) / (1024.0**3))
        torch.cuda.empty_cache()
        gc.collect()
        teardown_vram_bytes = int(torch.cuda.memory_allocated(device))

    nvml_summary = nvml.stop_and_summarize(total_eval_tokens=total_eval_tokens)
    total_wall_s = time.monotonic() - t_start
    est_usd_nom = (total_wall_s / 3600.0) * nom_hr
    est_usd_cons = (total_wall_s / 3600.0) * cons_hr

    receipt: dict[str, Any] = {
        "schema": "siliquant.gemma3_12b_modal_gpu_receipt.v1",
        "mode": "MOCK_TORCH_SELFTEST" if is_mock_selftest else "LIVE_MODAL_GPU",
        "modal_app": MODAL_APP_NAME,
        "modal_profile": REQUIRED_MODAL_PROFILE,
        "gpu_sku": gpu_sku,
        "model": {
            "model_id": "mock_gemma3_4layer" if is_mock_selftest else model_id,
            "revision_sha": model_revision,
            "n_layers": n_layers,
            "d_model": d_model,
            "d_ffn": d_ffn,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "total_kv_heads": n_layers * n_kv_heads,
            "global_layer_indices": [i for i in range(n_layers) if (i + 1) % 6 == 0] if n_layers == 48 else [1, 3],
        },
        "calibration": {
            "wt2_cal_seqs": len(wt2_cal_seqs),
            "niah_cal_prompts": len(cal_niah),
            "kbias_diagnostics": kbias_diag,
            "ga_diagnostics": ga_diag,
            "rand2pct_control_heads": sorted([[l_idx, h_idx] for l_idx, h_idx in rand_protected_set]),
        },
        "references_bf16": {
            "wt2_test": bf16_wt2,
            "ood_mbpp_gsm8k": bf16_ood,
            "niah_40": bf16_niah,
        },
        "part_a_cw3840_vs_i15_h256": part_a_results,
        "part_b_ga2pct_kv_had163": {
            "exact_q_budgets": exact_budgets,
            "arms": part_b_arms,
            "kill_gates": part_b_gates,
        },
        "part_c_h8d_commutator_and_strang": {
            "layerwise_id_ood_sqnr": part_c_layer_summary,
            "end_to_end_336_linears": part_c_e2e,
        },
        "telemetry": {
            "nvml": nvml_summary,
            "peak_vram_gib": round(peak_vram_gib, 4),
            "teardown_vram_bytes": teardown_vram_bytes,
            "total_gpu_wall_s": round(total_wall_s, 3),
            "estimated_cost_usd_nominal": round(est_usd_nom, 4),
            "estimated_cost_usd_conservative": round(est_usd_cons, 4),
            "budget_cap_usd": budget_cap_usd,
            "hard_cap_usd": HARD_BUDGET_CAP_USD,
            "within_hard_cap": bool(est_usd_cons <= HARD_BUDGET_CAP_USD),
        },
    }
    canon = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    return receipt


# ---------------------------------------------------------------------------
# Local Selftests ($0 spend) & Modal Dispatch
# ---------------------------------------------------------------------------

def run_cpu_selftest() -> dict[str, Any]:
    """Pure-CPU $0 selftest verifying guards, exact-Q budgets, CW(3840,100) taps, and NIAH disjointness."""
    guard = validate_modal_profile_and_budget(
        modal_profile=REQUIRED_MODAL_PROFILE,
        gpu_sku="H200",
        budget_cap_usd=DEFAULT_BUDGET_CAP_USD,
        timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
        check_cli_profile=False,
    )
    budgets = exact_kv_budget_table(384)
    n, taps = load_cw_taps_from_json(DATA_PATH, r=32, b_idx=0, c_idx=0)
    _require(n == 3840 and len(taps) == 100, "CW(3840,100) tap count mismatch")
    # Verify cal vs eval NIAH pools are strictly disjoint
    _require(set(CAL_VAULT_NAMES).isdisjoint(set(EVAL_VAULT_NAMES)), "Cal/Eval vault pools overlap")
    _require(set(CAL_DISTRACTORS).isdisjoint(set(EVAL_DISTRACTORS)), "Cal/Eval distractors overlap")
    # Verify H200 forbidden profile fails closed
    rejected = False
    try:
        validate_modal_profile_and_budget("mlabs", "H200", 4.0, 1200)
    except SystemExit as exc:
        rejected = exc.code == 2
    _require(rejected, "Forbidden profile mlabs was not rejected")
    # Verify >$6.00 hard cap fails closed
    cap_rejected = False
    try:
        validate_modal_profile_and_budget(REQUIRED_MODAL_PROFILE, "H200", 6.5, 1200)
    except SystemExit as exc:
        cap_rejected = exc.code == 2
    _require(cap_rejected, "Budget > $6.00 was not rejected")
    return {
        "cpu_selftest": "PASS",
        "guard": guard,
        "exact_kv_budgets": budgets,
        "cw3840_taps": len(taps),
        "cal_eval_disjoint": True,
        "forbidden_profile_rejected": rejected,
        "over_cap_rejected": cap_rejected,
    }


def run_torch_selftest() -> dict[str, Any]:
    """CPU-only PyTorch selftest exercising all hooks, KV cache quant, CW parity, and Part C kernels ($0)."""
    import torch

    res = run_full_gemma3_12b_benchmark_gpu(
        model_id="mock",
        pairs_json_path=DATA_PATH,
        budget_cap_usd=DEFAULT_BUDGET_CAP_USD,
        gpu_sku="H200",
        is_mock_selftest=True,
    )
    _require(res["part_a_cw3840_vs_i15_h256"]["cw_parity_gpu"]["sparse_vs_fft_max_abs_err"] < 1e-11, "CW parity failed")
    _require(res["part_b_ga2pct_kv_had163"]["arms"]["ga2pct_k3v2_kbias"]["kv_sqnr_wt2"]["quant_calls"] > 0, "KV quant_calls == 0")
    _require("4bit_g128" in res["part_c_h8d_commutator_and_strang"]["end_to_end_336_linears"], "Part C e2e missing")
    # Also test cached incremental decode (pos_start != 0) on tiny mock Gemma-3!
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig
    from transformers.cache_utils import DynamicCache

    tcfg = Gemma3TextConfig(
        vocab_size=128, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=128, sliding_window=16, sliding_window_pattern=2,
    )
    vcfg = SiglipVisionConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=2, image_size=28, patch_size=14
    )
    m = Gemma3ForConditionalGeneration(Gemma3Config(text_config=tcfg, vision_config=vcfg)).eval()
    ctrl = Gemma3KVQuantController(_get_text_model(m).layers, torch.device("cpu"))
    ctrl.install()
    ctrl.reset_arm(mode="kv_quant", k_bits=3, v_bits=2, k_bias_sep=True, sink_tokens=4, protected_heads={(1, 0)})
    with torch.no_grad():
        c = DynamicCache()
        out = m(input_ids=torch.randint(1, 120, (1, 24)), cache=c, use_cache=True)
        out2 = m(input_ids=torch.tensor([[5]]), cache=out.past_key_values, use_cache=True)
        out3 = m(input_ids=torch.tensor([[7]]), cache=out2.past_key_values, use_cache=True)
        _require(out3.logits.shape == (1, 1, 128), f"Unexpected decode logits shape: {out3.logits.shape}")
        _require(ctrl.quant_calls == 6, f"Expected 6 quant calls (2 layers x 3 steps), got {ctrl.quant_calls}")
    ctrl.uninstall()
    return {
        "torch_selftest": "PASS",
        "cw_parity": res["part_a_cw3840_vs_i15_h256"]["cw_parity_gpu"],
        "cached_decode_quant_calls": ctrl.quant_calls,
        "receipt_sha256": res["receipt_sha256"],
    }


def dispatch_modal_live(
    model_id: str,
    gpu_sku: str,
    budget_cap_usd: float,
    timeout_seconds: int,
    output_json: Path,
) -> dict[str, Any]:
    """Launch isolated Modal GPU app `siliquant-gemma3-12b-h200-bench` and save verified JSON receipt."""
    guard = validate_modal_profile_and_budget(
        modal_profile=REQUIRED_MODAL_PROFILE,
        gpu_sku=gpu_sku,
        budget_cap_usd=budget_cap_usd,
        timeout_seconds=timeout_seconds,
        check_cli_profile=True,
    )
    _require(DATA_PATH.is_file(), f"Missing {DATA_PATH}")

    import modal  # Lazy import so CPU selftests / CI have zero modal dependency

    app = modal.App(MODAL_APP_NAME)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.15.0",
            "transformers==5.24.0",
            "accelerate",
            "safetensors",
            "numpy",
            "nvidia-ml-py",
            "datasets",
            "hf_transfer",
            "sentencepiece",
            "protobuf",
            "pillow",
        )
        .env(
            {
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "HF_HOME": "/hf_cache",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        .add_local_file(str(DATA_PATH), remote_path="/root/pairs_120_100.json")
        .add_local_file(str(Path(__file__).resolve()), remote_path="/root/run_gemma3_12b_modal.py")
    )
    hf_vol = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=True)

    @app.function(
        image=image,
        gpu=gpu_sku,
        cpu=16,
        memory=131072,
        timeout=timeout_seconds,
        volumes={"/hf_cache": hf_vol},
        serialized=True,
    )
    def run_remote_gemma3_12b(m_id: str, cap_usd: float, sku: str) -> str:
        import sys as _sys
        from pathlib import Path as _Path

        if "/root" not in _sys.path:
            _sys.path.insert(0, "/root")
        from run_gemma3_12b_modal import run_full_gemma3_12b_benchmark_gpu

        receipt_obj = run_full_gemma3_12b_benchmark_gpu(
            model_id=m_id,
            pairs_json_path=_Path("/root/pairs_120_100.json"),
            budget_cap_usd=cap_usd,
            gpu_sku=sku,
            is_mock_selftest=False,
        )
        return json.dumps(receipt_obj, sort_keys=True)

    t_client0 = time.monotonic()
    with modal.enable_output():
        with app.run():
            raw_json = run_remote_gemma3_12b.remote(model_id, budget_cap_usd, gpu_sku)
    client_wall_s = time.monotonic() - t_client0

    receipt = json.loads(raw_json)
    receipt["client_guard"] = guard
    receipt["client_wall_s"] = round(client_wall_s, 3)
    # Recompute outer receipt sha256 cleanly
    receipt_no_sha = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt_no_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modal GPU benchmark on Gemma-3-12B (CW(3840,100), Top-2% G&A KV, H_8-D commutator).")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run $0 CPU selftest.")
    parser.add_argument("--torch-selftest", action="store_true", help="Run $0 CPU PyTorch selftest.")
    parser.add_argument("--execute-live", action="store_true", help="Run live paid Modal GPU benchmark.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--gpu-sku", default="H200", choices=sorted(GPU_RATES_USD_PER_HR))
    parser.add_argument("--budget-cap-usd", type=float, default=DEFAULT_BUDGET_CAP_USD)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--output-json", default=str(HERE / "gemma3_12b_modal_results.json"))
    args = parser.parse_args(argv)

    if args.cpu_selftest:
        sys.stdout.write(json.dumps(run_cpu_selftest(), indent=2, sort_keys=True) + "\n")
        return 0
    if args.torch_selftest:
        sys.stdout.write(json.dumps(run_torch_selftest(), indent=2, sort_keys=True) + "\n")
        return 0
    if args.execute_live:
        _require(
            os.environ.get("SILIQUANT_ALLOW_LIVE_GPU_SPEND") == "1",
            "Set SILIQUANT_ALLOW_LIVE_GPU_SPEND=1 to confirm PI-approved live Modal GPU spend.",
            exit_code=3,
        )
        receipt = dispatch_modal_live(
            model_id=args.model_id,
            gpu_sku=args.gpu_sku,
            budget_cap_usd=args.budget_cap_usd,
            timeout_seconds=args.timeout_seconds,
            output_json=Path(args.output_json),
        )
        sys.stdout.write(
            json.dumps(
                {
                    "status": "LIVE_MODAL_GPU_DONE",
                    "output_json": str(args.output_json),
                    "receipt_sha256": receipt["receipt_sha256"],
                    "telemetry": receipt["telemetry"],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
