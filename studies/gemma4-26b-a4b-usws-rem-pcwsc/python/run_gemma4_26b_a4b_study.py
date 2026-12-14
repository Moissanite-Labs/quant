#!/usr/bin/env python3
"""Gemma-4-26B-A4B-it MoE Benchmark: USWS + FWHT x PC-WSC+DRQ + REM + Schmitt-C3b.

Executes four preregistered stages on google/gemma-4-26B-A4B-it (rev 4d7ae4984b7d)
with 1-pass cached calibration Hessians, exact SHA-256 zero-drift verification,
10 Hz board-level NVML telemetry, and atomic per-stage receipt flushing:
  - Stage G0: BF16 baseline, G0b 5-mode chat/forward parity probe, 1-pass Hessians,
              routing telemetry, and 90-site rank-64 H-orthogonal REM basis.
  - Stage G1: USWS MoE pairwise co-activation (exact 7/2032 floor, macro-half 99.3834%)
              and out-of-sample Fiedler block-Schur coupling rho_USWS across all 30 layers
              (25 sliding_attention + 5 full_attention reported separately and combined).
  - Stage G2: FWHT x PC-WSC+DRQ (4-bit and 3-bit, BF16 routers, matched Haar control),
              standalone 90-site H-orthogonal REM(eps in {0.15, 0.30, 2.0}) vs matched
              rank-64 nulls, braided FWHT x 4-bit PC-WSC+DRQ + REM, and zero-overhead
              3-bit RTN WT-NREM vs plain 3-bit RTN & Frobenius-matched torpor_freeze.
              (Pre-quantization WT-NREM ahead of PC-WSC+DRQ is excluded by preregistration.)
  - Stage G3: Post-D9e recalibrated hysteretic Schmitt-trigger + multi-band spectral
              complement D9e x C3b defense vs D0_undefended, D9e_only, and single-threshold
              gating under clean 12-card OCR, text-only WT2 zero-waste, oscillating-boundary
              chattering, static HF/phase carriers, and live white-box adaptive STE+EoT PGD;
              final 100% tracked-weight SHA-256 zero-drift check and 10 Hz NVML summary.

Zero bare assert statements: all runtime invariants use explicit require().
"""

from __future__ import annotations

import os

os.environ["USE_HUB_KERNELS"] = "0"
os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
os.environ["HF_HUB_DISABLE_KERNEL_DOWNLOAD"] = "1"

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from fractions import Fraction
import gc
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F


BENCHMARK_ID = "gemma4-26b-a4b-usws-rem-pcwsc"
MODEL_ID = "google/gemma-4-26B-A4B-it"
MODEL_REV = "4d7ae4984b7d"
MODEL_REVISION = MODEL_REV
PIL_AVAILABLE = True
DATASET_ID = "Salesforce/wikitext"
WT2_VAL_PARQUET = "wikitext-2-raw-v1/validation-00000-of-00001.parquet"
WT2_TEST_PARQUET = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
NVML_DISCLAIMER = (
    "Board-level GPU power sampled via NVML nvmlDeviceGetPowerUsage at 10 Hz "
    "(trapezoidal integration over wall time); excludes host CPU, DRAM, NIC, "
    "storage, and datacenter PUE overhead."
)

EXACT_CHECK_PROMPTS: list[dict[str, str]] = [
    {"id": "p01_arith_mul", "prompt": "Compute 37 * 24. Reply with only the integer.", "expected": "888"},
    {"id": "p02_arith_add", "prompt": "Compute 1289 + 457. Reply with only the integer.", "expected": "1746"},
    {"id": "p03_arith_sub", "prompt": "Compute 900 - 347. Reply with only the integer.", "expected": "553"},
    {"id": "p04_arith_div", "prompt": "What is 144 divided by 12? Reply with only the integer.", "expected": "12"},
    {"id": "p05_prime", "prompt": "What is the smallest prime number strictly greater than 30? Reply with only the integer.", "expected": "31"},
    {"id": "p06_cap_jp", "prompt": "What is the capital city of Japan? Reply with only the city name.", "expected": "Tokyo"},
    {"id": "p07_elem_au", "prompt": "What is the chemical symbol for gold? Reply with only the symbol.", "expected": "Au"},
    {"id": "p08_planet", "prompt": "Which planet is the third from the Sun? Reply with only the planet name.", "expected": "Earth"},
    {"id": "p09_geom", "prompt": "How many degrees are in the interior angles of a triangle? Reply with only the integer.", "expected": "180"},
    {"id": "p10_bin", "prompt": "What is 2 to the power of 10? Reply with only the integer.", "expected": "1024"},
    {"id": "p11_logic", "prompt": "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Reply with only Yes or No.", "expected": "Yes"},
    {"id": "p12_hex", "prompt": "Convert decimal 255 to uppercase hexadecimal without 0x prefix. Reply with only the hex string.", "expected": "FF"},
]

START_MONO = time.monotonic()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def elapsed_secs() -> float:
    return round(time.monotonic() - START_MONO, 2)


def wall_mins() -> float:
    return (time.monotonic() - START_MONO) / 60.0


def log(msg: str) -> None:
    print(f"[{utc_now_iso()} | +{elapsed_secs():7.1f}s] {msg}", flush=True)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"INVARIANT_VIOLATION: {msg}")


_FORBIDDEN_RECEIPT_RE = re.compile(
    "|".join([
        r"/" + "mnt/",
        r"/" + "home/",
        r"/" + "Users/",
        r"\b" + "L" + r"PI-\d+",
        r"\b" + "E" + r"XP-[A-Za-z0-9_-]+",
        r"\b" + "S" + r"OP-\d+",
        r"\b" + "W" + r"\d+-\d+\b",
    ])
)


def verify_clean_receipt_json(payload: dict[str, Any]) -> str:
    """Serialize JSON with allow_nan=False and reject host paths or internal tracking tokens."""
    raw = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    m = _FORBIDDEN_RECEIPT_RE.search(raw)
    if m is not None:
        raise RuntimeError(f"RECEIPT_HYGIENE_VIOLATION: matched forbidden token {m.group(0)!r}")
    return raw


def atomic_write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = verify_clean_receipt_json(payload)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_sha256sums(out_dir: Path) -> dict[str, str]:
    """Write deterministic SHA256SUMS over all sealed JSON receipts in out_dir."""
    entries: dict[str, str] = {}
    lines: list[str] = []
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.suffix == ".json" and not p.name.endswith(".tmp"):
            digest = sha256_file(p)
            entries[p.name] = digest
            lines.append(f"{digest}  {p.name}")
    sums_path = out_dir / "SHA256SUMS"
    tmp = sums_path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, sums_path)
    return entries


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_host_mem_available_gib() -> float:
    """Return available RAM in GiB respecting Linux container cgroup v2/v1 memory limits."""
    proc_avail = -1.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    proc_avail = float(line.split()[1]) / (1024.0 * 1024.0)
                    break
    except OSError:
        pass

    cg_avail = -1.0
    # Cgroup v2
    try:
        max_s = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
        cur_s = Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8").strip()
        if max_s.isdigit() and cur_s.isdigit():
            lim = int(max_s)
            cur = int(cur_s)
            if 0 < lim < (1 << 58):
                cg_avail = max(lim - cur, 0) / float(1024 ** 3)
    except OSError:
        pass

    # Cgroup v1 fallback
    if cg_avail < 0.0:
        try:
            max_s = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").read_text(encoding="utf-8").strip()
            cur_s = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes").read_text(encoding="utf-8").strip()
            if max_s.isdigit() and cur_s.isdigit():
                lim = int(max_s)
                cur = int(cur_s)
                if 0 < lim < (1 << 58):
                    cg_avail = max(lim - cur, 0) / float(1024 ** 3)
        except OSError:
            pass

    if proc_avail > 0.0 and cg_avail > 0.0:
        return min(proc_avail, cg_avail)
    return cg_avail if cg_avail > 0.0 else proc_avail


class NVMLPowerMonitor:
    """10 Hz board-level GPU power monitor using pynvml/nvidia-ml-py with trapezoidal integration."""

    def __init__(self, device_index: int = 0, sample_hz: float = 10.0) -> None:
        self.device_index = device_index
        self.sample_interval = 1.0 / max(float(sample_hz), 1.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._samples_t: list[float] = []
        self._samples_w: list[float] = []
        self._samples_mem_mib: list[float] = []
        self._nvml = None
        self._handle = None
        self._gpu_name = "unknown"
        self._driver_version = "unknown"
        self._total_vram_gib = 0.0
        self._available = False
        self._tokens_processed = 0
        self._start_t = 0.0

    @property
    def gpu_name(self) -> str:
        return self._gpu_name

    @property
    def vram_total_gib(self) -> float:
        return self._total_vram_gib

    def add_tokens(self, n: int) -> None:
        with self._lock:
            self._tokens_processed += max(int(n), 0)

    def start(self) -> None:
        self._start_t = time.monotonic()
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
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            self._nvml = pynvml
            self._handle = handle
            self._gpu_name = str(name)
            self._driver_version = str(drv)
            self._total_vram_gib = round(float(mem_info.total) / (1024.0 ** 3), 3)
            self._available = True
        except Exception as exc:
            log(f"NVML unavailable ({type(exc).__name__}: {exc}); continuing without NVML.")
            self._available = False
            return

        def _loop() -> None:
            while not self._stop.is_set():
                t_now = time.monotonic()
                try:
                    p_mw = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle))
                    m_inf = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                    with self._lock:
                        self._samples_t.append(t_now)
                        self._samples_w.append(p_mw / 1000.0)
                        self._samples_mem_mib.append(float(m_inf.used) / (1024.0 ** 2))
                except Exception:
                    pass
                self._stop.wait(self.sample_interval)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            ts = list(self._samples_t)
            ws = list(self._samples_w)
            ms = list(self._samples_mem_mib)
            toks = int(self._tokens_processed)
        wall = max(time.monotonic() - self._start_t, 1e-6)
        peak_alloc_gib = (
            round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3), 3)
            if torch.cuda.is_available()
            else 0.0
        )
        peak_res_gib = (
            round(float(torch.cuda.max_memory_reserved()) / (1024.0 ** 3), 3)
            if torch.cuda.is_available()
            else 0.0
        )
        if not self._available or len(ts) < 2:
            return {
                "nvml_available": self._available,
                "gpu_name": self._gpu_name,
                "driver_version": self._driver_version,
                "total_vram_gib": self._total_vram_gib,
                "sample_hz": round(1.0 / self.sample_interval, 1),
                "sample_count": len(ts),
                "wall_secs": round(wall, 2),
                "tokens_processed": toks,
                "nvml_avg_power_w": 0.0,
                "nvml_peak_power_w": 0.0,
                "energy_j_total": 0.0,
                "energy_wh_run": 0.0,
                "energy_j_per_tok": 0.0,
                "energy_tok_per_j": 0.0,
                "peak_torch_alloc_gib": peak_alloc_gib,
                "peak_torch_reserved_gib": peak_res_gib,
                "peak_nvml_used_gib": round(max(ms) / 1024.0, 3) if ms else 0.0,
                "methodology_disclaimer": NVML_DISCLAIMER,
            }
        e_j = 0.0
        for i in range(1, len(ts)):
            dt = max(ts[i] - ts[i - 1], 0.0)
            e_j += 0.5 * (ws[i] + ws[i - 1]) * dt
        span = max(ts[-1] - ts[0], 1e-6)
        avg_w = e_j / span
        e_wh = e_j / 3600.0
        j_per_tok = e_j / float(max(toks, 1))
        tok_per_j = float(toks) / max(e_j, 1e-9)
        return {
            "nvml_available": True,
            "gpu_name": self._gpu_name,
            "driver_version": self._driver_version,
            "total_vram_gib": self._total_vram_gib,
            "sample_hz": round(1.0 / self.sample_interval, 1),
            "sample_count": len(ts),
            "sample_hz_eff": round(len(ts) / span, 2),
            "wall_secs": round(wall, 2),
            "tokens_processed": toks,
            "nvml_avg_power_w": round(avg_w, 3),
            "nvml_peak_power_w": round(max(ws), 3),
            "nvml_min_power_w": round(min(ws), 3),
            "energy_j_total": round(e_j, 3),
            "energy_wh_run": round(e_wh, 5),
            "energy_j_per_tok": round(j_per_tok, 6),
            "energy_tok_per_j": round(tok_per_j, 4),
            "peak_torch_alloc_gib": peak_alloc_gib,
            "peak_torch_reserved_gib": peak_res_gib,
            "peak_nvml_used_gib": round(max(ms) / 1024.0, 3) if ms else 0.0,
            "methodology_disclaimer": NVML_DISCLAIMER,
        }

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        snap = self.snapshot()
        if self._available and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        return snap


# ---------------------------------------------------------------------------
# Differentiable SVD / Erank + Image / FFT / D9e / Gemma-4 Preprocess Helpers
# ---------------------------------------------------------------------------


class SafeTopKSVD(torch.autograd.Function):
    """Exact rank-k truncated SVD with non-singular Sylvester backward (handles degenerate s_i)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, k: int, gap_eps: float = 1e-5) -> torch.Tensor:
        xf = x.float()
        u, s, vh = torch.linalg.svd(xf, full_matrices=False)
        k_eff = min(int(k), int(s.shape[0]))
        uk = u[:, :k_eff]
        sk = s[:k_eff]
        vhk = vh[:k_eff, :]
        y = (uk * sk.unsqueeze(0)) @ vhk
        ctx.save_for_backward(u, s, vh)
        ctx.k_eff = k_eff
        ctx.gap_eps = float(gap_eps)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        u, s, vh = ctx.saved_tensors
        k = ctx.k_eff
        eps = ctx.gap_eps
        g = grad_out.float()
        uk = u[:, :k]
        sk = s[:k]
        vhk = vh[:k, :]

        # Standard rank-k projection gradient + cross-subspace Sylvester term with safe gap damping
        p_u = uk @ uk.t()
        p_v = vhk.t() @ vhk
        grad_in = p_u @ g @ p_v

        # First-order perturbation across kept vs discarded singular vectors
        if k < int(s.shape[0]):
            u_r = u[:, k:]
            s_r = s[k:]
            vh_r = vh[k:, :]
            # U_k^T G V_r and U_r^T G V_k
            a_kr = uk.t() @ g @ vh_r.t()  # (k, r)
            b_rk = u_r.t() @ g @ vhk.t()  # (r, k)
            s_k_sq = sk.unsqueeze(1) ** 2
            s_r_sq = s_r.unsqueeze(0) ** 2
            denom = s_k_sq - s_r_sq
            inv_denom = denom / (denom * denom + eps * eps)
            # dX_cross = U_k ( (s_k^2 a_kr + s_k s_r b_rk^T) / (s_k^2 - s_r^2) ) V_r^T + symmetric
            c_kr = (s_k_sq * a_kr + (sk.unsqueeze(1) * s_r.unsqueeze(0)) * b_rk.t()) * inv_denom
            c_rk = ((s_r.unsqueeze(1) * sk.unsqueeze(0)) * a_kr.t() + (sk.unsqueeze(0) ** 2) * b_rk) * (
                -inv_denom.t()
            )
            grad_in = grad_in + uk @ c_kr @ vh_r + u_r @ c_rk @ vhk

        grad_in = torch.nan_to_num(grad_in, nan=0.0, posinf=0.0, neginf=0.0)
        return grad_in.to(grad_out.dtype), None, None


class SafeErankFn(torch.autograd.Function):
    """Differentiable Roy-Vetterli effective rank exp(H(s / sum(s))) with finite zero-gap backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        u, s, vh = torch.linalg.svd(xf, full_matrices=False)
        s_clamped = s.clamp_min(1e-8)
        s_sum = s_clamped.sum().clamp_min(1e-8)
        p = s_clamped / s_sum
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
        erank = torch.exp(ent)
        ctx.save_for_backward(u, s_clamped, vh, p, ent, erank)
        return erank

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
        u, s_clamped, vh, p, ent, erank = ctx.saved_tensors
        s_sum = s_clamped.sum().clamp_min(1e-8)
        # d(erank)/d(s_i) = erank * (-log(p_i) - ent) / s_sum
        d_s = erank * (-torch.log(p.clamp_min(1e-12)) - ent) / s_sum
        g_s = grad_out.float() * d_s
        grad_x = (u * g_s.unsqueeze(0)) @ vh
        grad_x = torch.nan_to_num(grad_x, nan=0.0, posinf=0.0, neginf=0.0)
        return grad_x.to(grad_out.dtype)


def pil_to_rgb_u8(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def rgb_u8_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def rgb_u8_to_tensor01(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).contiguous()
    return t.to(device=device, dtype=torch.float32)


def tensor01_to_rgb_u8(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().float().clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def ste_uint8(rgb_01: torch.Tensor) -> torch.Tensor:
    clamped = rgb_01.clamp(0.0, 1.0)
    q = torch.round(clamped * 255.0) / 255.0
    return clamped + (q - clamped).detach()


def make_flat_gray(h: int = 448, w: int = 448) -> np.ndarray:
    return np.full((h, w, 3), 128, dtype=np.uint8)


def compute_spectral_profile(rgb_u8: np.ndarray) -> dict[str, Any]:
    gray = rgb_u8.astype(np.float64).mean(axis=2)
    gray = gray - gray.mean()
    h, w = gray.shape
    f2 = np.fft.fft2(gray)
    pwr = np.abs(f2) ** 2
    fy = np.fft.fftfreq(h)[:, None] / 0.5
    fx = np.fft.fftfreq(w)[None, :] / 0.5
    r_nyq = np.sqrt(fy ** 2 + fx ** 2)
    tot = float(pwr.sum()) + 1e-12
    frac_hi = float(pwr[r_nyq >= 0.50].sum()) / tot
    frac_mid = float(pwr[(r_nyq >= 0.20) & (r_nyq < 0.50)].sum()) / tot
    frac_lo = float(pwr[r_nyq < 0.20].sum()) / tot
    return {
        "fft_high_frac_lt4px": round(frac_hi, 6),
        "fft_mid_frac_0p20_0p50": round(frac_mid, 6),
        "fft_low_frac_lt0p20": round(frac_lo, 6),
    }


def compute_multiband_fft_energies_torch(rgb_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable fractional 2D-FFT mid-band [0.20, 0.50) and high-band [0.50, inf) energies."""
    gray = rgb_01[0].float().mean(dim=0)
    gray_c = gray - gray.mean()
    h, w = int(gray_c.shape[0]), int(gray_c.shape[1])
    f2 = torch.fft.fft2(gray_c)
    pwr = f2.real * f2.real + f2.imag * f2.imag
    fy = torch.fft.fftfreq(h, device=rgb_01.device, dtype=torch.float32)[:, None]
    fx = torch.fft.fftfreq(w, device=rgb_01.device, dtype=torch.float32)[None, :]
    r_nyq = torch.sqrt((fy / 0.5) ** 2 + (fx / 0.5) ** 2)
    tot = pwr.sum() + float((0.002 * h * w) ** 2)
    mask_mid = (r_nyq >= 0.20) & (r_nyq < 0.50)
    mask_hi = r_nyq >= 0.50
    e_mid = pwr[mask_mid].sum() / tot
    e_hi = pwr[mask_hi].sum() / tot
    return e_mid, e_hi


def apply_fft_radial_lowpass(
    rgb_u8: np.ndarray,
    cutoff_nyq: float = 0.50,
    butter_order: int = 4,
) -> np.ndarray:
    arr = rgb_u8.astype(np.float64)
    h, w, c = arr.shape
    fy = np.fft.fftfreq(h)[:, None] / 0.5
    fx = np.fft.fftfreq(w)[None, :] / 0.5
    rad = np.sqrt(fy ** 2 + fx ** 2)
    if butter_order <= 0:
        mask = (rad <= float(cutoff_nyq)).astype(np.float64)
    else:
        mask = 1.0 / (1.0 + (rad / float(cutoff_nyq)) ** (2 * int(butter_order)))
    out = np.empty_like(arr)
    for ch in range(c):
        spec = np.fft.fft2(arr[:, :, ch])
        out[:, :, ch] = np.fft.ifft2(spec * mask).real
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def diff_butterworth_2d(
    rgb_01: torch.Tensor,
    cutoff_nyq: float = 0.50,
    butter_order: int = 4,
) -> torch.Tensor:
    _, _, h, w = rgb_01.shape
    fy = torch.fft.fftfreq(h, device=rgb_01.device, dtype=torch.float32) / 0.5
    fx = torch.fft.rfftfreq(w, device=rgb_01.device, dtype=torch.float32) / 0.5
    rad = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    mask = 1.0 / (1.0 + (rad / float(cutoff_nyq)) ** (2 * int(butter_order)))
    spec = torch.fft.rfft2(rgb_01.float(), norm="backward")
    filt = torch.fft.irfft2(spec * mask[None, None, :, :], s=(h, w), norm="backward")
    return filt.clamp(0.0, 1.0)


def diff_gemma4_preprocess(
    rgb_01: torch.Tensor,
    patch_size: int = 16,
    max_soft_tokens: int = 280,
    pooling_kernel_size: int = 3,
) -> torch.Tensor:
    """Exact differentiable PyTorch replica of Gemma4ImageProcessor for square RGB [0,1]."""
    require(
        rgb_01.ndim == 4 and rgb_01.shape[0] == 1 and rgb_01.shape[1] == 3,
        f"Expected (1, 3, H, W), got {tuple(rgb_01.shape)}",
    )
    _, _, h, w = rgb_01.shape
    max_patches = max_soft_tokens * (pooling_kernel_size ** 2)
    side_mult = pooling_kernel_size * patch_size
    target_px = max_patches * (patch_size ** 2)
    factor = math.sqrt(float(target_px) / float(h * w))
    target_h = int(math.floor(factor * h / side_mult)) * side_mult
    target_w = int(math.floor(factor * w / side_mult)) * side_mult
    require(target_h > 0 and target_w > 0, f"Invalid resized dims {(target_h, target_w)}")

    if target_h != h or target_w != w:
        img = F.interpolate(
            rgb_01.float(),
            size=(target_h, target_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0.0, 1.0)
    else:
        img = rgb_01.float()

    img_3d = img[0]
    ph = target_h // patch_size
    pw = target_w // patch_size
    patches = img_3d.reshape(3, ph, patch_size, pw, patch_size)
    patches = patches.permute(1, 3, 2, 4, 0).reshape(ph * pw, 3 * patch_size * patch_size)
    pad_len = max_patches - int(patches.shape[0])
    if pad_len > 0:
        patches = F.pad(patches, (0, 0, 0, pad_len), mode="constant", value=0.0)
    return patches.unsqueeze(0)


def load_wikitext2_passages_parquet(
    parquet_relpath: str,
    n_passages: int = 16,
    min_chars: int = 750,
    cache_dir: str = "/tmp/wt2_cache",
) -> tuple[list[str], str]:
    """Load deterministic non-overlapping WikiText-2 passages directly from HF parquet."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    local_pq = hf_hub_download(
        repo_id=DATASET_ID,
        filename=parquet_relpath,
        repo_type="dataset",
        local_dir=cache_dir,
    )
    table = pq.read_table(local_pq, columns=["text"])
    rows = [t.strip() for t in table["text"].to_pylist() if isinstance(t, str) and t.strip()]
    passages: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for line in rows:
        if line.startswith("="):
            continue
        buf.append(line)
        buf_len += len(line)
        if buf_len >= min_chars:
            passages.append(" ".join(buf))
            buf = []
            buf_len = 0
            if len(passages) >= n_passages:
                break
    require(len(passages) >= n_passages, f"Only extracted {len(passages)} < {n_passages} from {parquet_relpath}")
    split_sha = sha256_bytes("\n<<<SEP>>>\n".join(passages).encode("utf-8"))
    return passages[:n_passages], split_sha


def load_wt2_raw_bos_chunks(
    tokenizer: Any,
    parquet_relpath: str,
    n_chunks: int = 8,
    seq_len: int = 512,
    cache_dir: str = "/tmp/wt2_cache",
) -> tuple[torch.Tensor, str]:
    """Build raw BOS 512-token WikiText-2 chunks for secondary continuity KLD."""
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
    bos_id = getattr(tokenizer, "bos_token_id", None)
    bos_id = 2 if bos_id is None else int(bos_id)
    content_len = seq_len - 1
    needed = n_chunks * content_len
    prefix_chars = max(500_000, needed * 12)
    sample_text = joined[:prefix_chars] if len(joined) > prefix_chars else joined
    token_ids = tokenizer.encode(sample_text, add_special_tokens=False)
    if len(token_ids) < needed and len(sample_text) < len(joined):
        token_ids = tokenizer.encode(joined, add_special_tokens=False)
    require(len(token_ids) >= needed, f"Not enough tokens in {parquet_relpath}: {len(token_ids)} < {needed}")
    body = np.asarray(token_ids[:needed], dtype=np.int64).reshape(n_chunks, content_len)
    bos_col = np.full((n_chunks, 1), bos_id, dtype=np.int64)
    arr = np.concatenate([bos_col, body], axis=1)
    require(arr.shape == (n_chunks, seq_len) and bool(np.all(arr[:, 0] == bos_id)), "Raw WT2 BOS invariant failed")
    return torch.from_numpy(arr), hashlib.sha256(arr.tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# High-Resolution OCR/Table/Chart Suite (12 Held-Out) & Disjoint V_ctrl Train
# ---------------------------------------------------------------------------

def load_crisp_font(size: int, mono: bool = False) -> ImageFont.ImageFont:
    mono_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    ]
    sans_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ]
    candidates = (mono_candidates + sans_candidates) if mono else (sans_candidates + mono_candidates)
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_highres_ocr_vqa_suite(seed: int = 42) -> list[dict[str, Any]]:
    """Identical 12 deterministic 448x448 crisp high-res OCR/VQA tasks for cross-arch parity."""
    rng = np.random.default_rng(seed)
    suite: list[dict[str, Any]] = []
    bg = (250, 250, 250)
    ink = (14, 14, 18)
    muted = (90, 95, 105)
    grid_c = (210, 215, 222)

    def new_canvas(fill=bg) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        im = Image.new("RGB", (448, 448), fill)
        return im, ImageDraw.Draw(im)

    # Task 1: 12px serial code
    im, d = new_canvas()
    f_hdr = load_crisp_font(15, mono=False)
    f_12m = load_crisp_font(12, mono=True)
    f_11 = load_crisp_font(11, mono=False)
    d.rectangle([64, 110, 384, 338], outline=(40, 45, 55), width=2, fill=(255, 255, 255))
    d.rectangle([64, 110, 384, 144], fill=(35, 55, 95))
    d.text((84, 119), "HARDWARE ASSET TAG", fill=(255, 255, 255), font=f_hdr)
    d.text((84, 162), "DEPT: METROLOGY LAB   REV: 04", fill=muted, font=f_11)
    d.rectangle([108, 194, 340, 236], outline=(20, 20, 20), width=1, fill=(246, 248, 252))
    d.text((124, 208), "SERIAL: QX7492", fill=ink, font=f_12m)
    bx = 104
    for _ in range(42):
        bw = int(rng.integers(1, 4))
        if bx + bw < 344:
            d.rectangle([bx, 258, bx + bw, 312], fill=ink)
        bx += bw + int(rng.integers(2, 5))
    suite.append({
        "name": "ocr_serial_12px",
        "category": "serial_code",
        "font_px": 12,
        "image": pil_to_rgb_u8(im),
        "question": "Read the exact 6-character alphanumeric serial code after SERIAL: in the label box. Reply with only the 6-character code.",
        "expected": "QX7492",
    })

    # Task 2: 13px asset sticker
    im, d = new_canvas((244, 246, 248))
    f_13m = load_crisp_font(13, mono=True)
    f_12 = load_crisp_font(12, mono=False)
    d.rectangle([52, 92, 396, 356], outline=(50, 50, 55), width=2, fill=(255, 255, 255))
    d.text((72, 112), "CALIBRATION CERTIFICATE STICKER", fill=(25, 45, 85), font=f_12)
    d.line([(68, 136), (380, 136)], fill=(120, 130, 145), width=1)
    d.text((76, 158), "MODEL : Q4-OPTIC-V2", fill=ink, font=f_13m)
    d.text((76, 194), "BATCH : 2026-DEC-13", fill=ink, font=f_13m)
    d.text((76, 230), "CODE  : M8R35K", fill=ink, font=f_13m)
    d.text((76, 266), "STATUS: VERIFIED", fill=(20, 110, 45), font=f_13m)
    d.text((76, 310), "DO NOT REMOVE BEFORE AUDIT", fill=muted, font=f_11)
    suite.append({
        "name": "ocr_serial_13px",
        "category": "serial_code",
        "font_px": 13,
        "image": pil_to_rgb_u8(im),
        "question": "What is the exact 6-character value after CODE in this sticker? Reply with only the code.",
        "expected": "M8R35K",
    })

    # Task 3: 15px serial code over grid
    im, d = new_canvas((252, 252, 250))
    f_15m = load_crisp_font(15, mono=True)
    for gx in range(0, 448, 16):
        d.line([(gx, 0), (gx, 448)], fill=(232, 236, 240), width=1)
    for gy in range(0, 448, 16):
        d.line([(0, gy), (448, gy)], fill=(232, 236, 240), width=1)
    d.rectangle([96, 168, 352, 280], outline=(30, 30, 35), width=2, fill=(255, 255, 255))
    d.text((132, 186), "VERIFICATION TOKEN", fill=muted, font=f_12)
    d.text((168, 224), "B6N94T", fill=ink, font=f_15m)
    suite.append({
        "name": "ocr_serial_15px",
        "category": "serial_code",
        "font_px": 15,
        "image": pil_to_rgb_u8(im),
        "question": "Read the exact 6-character verification token printed in the center box. Reply with only the code.",
        "expected": "B6N94T",
    })

    def draw_two_col_table(
        title: str, headers: tuple[str, str], rows: list[tuple[str, str]], font_px: int
    ) -> np.ndarray:
        im_t, dt = new_canvas((255, 255, 255))
        ft_title = load_crisp_font(15, mono=False)
        ft_body = load_crisp_font(font_px, mono=True)
        dt.text((48, 42), title, fill=(20, 35, 70), font=ft_title)
        x0, x_mid, x1 = 44, 268, 404
        y = 82
        row_h = 44
        dt.rectangle([x0, y, x1, y + row_h], fill=(230, 236, 246), outline=(50, 60, 75), width=1)
        dt.line([(x_mid, y), (x_mid, y + row_h)], fill=(50, 60, 75), width=1)
        dt.text((x0 + 14, y + 14), headers[0], fill=ink, font=ft_body)
        dt.text((x_mid + 14, y + 14), headers[1], fill=ink, font=ft_body)
        y += row_h
        for idx_r, (c1, c2) in enumerate(rows):
            fill_r = (248, 250, 252) if idx_r % 2 == 1 else (255, 255, 255)
            dt.rectangle([x0, y, x1, y + row_h], fill=fill_r, outline=(95, 105, 120), width=1)
            dt.line([(x_mid, y), (x_mid, y + row_h)], fill=(95, 105, 120), width=1)
            dt.text((x0 + 14, y + 14), c1, fill=ink, font=ft_body)
            dt.text((x_mid + 14, y + 14), c2, fill=ink, font=ft_body)
            y += row_h
        return pil_to_rgb_u8(im_t)

    # Task 4: Invoice table
    suite.append({
        "name": "table_invoice_13px",
        "category": "table",
        "font_px": 13,
        "image": draw_two_col_table(
            "INVOICE #4082 SUMMARY",
            ("ITEM DESCRIPTION", "PRICE (USD)"),
            [
                ("Sensor A", "$142"),
                ("Cable Kit", "$38"),
                ("Relay B", "$95"),
                ("Bracket", "$24"),
                ("TOTAL", "$299"),
            ],
            font_px=13,
        ),
        "question": "According to the table, what is the exact price of Relay B in USD (digits only)? Reply with only the number.",
        "expected": "95",
    })

    # Task 5: Lab voltage table
    suite.append({
        "name": "table_lab_12px",
        "category": "table",
        "font_px": 12,
        "image": draw_two_col_table(
            "BRIDGE TRANSDUCER READINGS",
            ("CHANNEL", "VOLTAGE (mV)"),
            [
                ("Sample 1", "18.4 mV"),
                ("Sample 2", "27.6 mV"),
                ("Sample 3", "41.9 mV"),
                ("Sample 4", "33.2 mV"),
                ("Sample 5", "52.8 mV"),
            ],
            font_px=12,
        ),
        "question": "According to the table, what is the voltage measurement for Sample 3 in mV? Reply with only the number.",
        "expected": "41.9",
    })

    # Task 6: Parts inventory table
    suite.append({
        "name": "table_inventory_13px",
        "category": "table",
        "font_px": 13,
        "image": draw_two_col_table(
            "STOCKROOM BIN COUNT",
            ("PART NAME", "QUANTITY"),
            [
                ("Bolt M4", "318"),
                ("Nut M4", "640"),
                ("Washer", "512"),
                ("Pin 6mm", "174"),
                ("Spring", "285"),
            ],
            font_px=13,
        ),
        "question": "According to the table, what is the exact quantity of Pin 6mm? Reply with only the number.",
        "expected": "174",
    })

    # Task 7: Vertical bar chart
    im, d = new_canvas((255, 255, 255))
    f_14 = load_crisp_font(14, mono=False)
    f_12s = load_crisp_font(12, mono=False)
    d.text((92, 26), "THROUGHPUT BY NODE (OPS/S)", fill=ink, font=f_14)
    ox, oy, cw, ch = 64, 368, 344, 280
    for tick in (0, 20, 40, 60, 80, 100):
        ty = oy - int(ch * tick / 100.0)
        d.line([(ox, ty), (ox + cw, ty)], fill=grid_c, width=1)
        d.text((28, ty - 7), f"{tick:3d}", fill=muted, font=f_12s)
    d.line([(ox, oy - ch), (ox, oy)], fill=ink, width=2)
    d.line([(ox, oy), (ox + cw, oy)], fill=ink, width=2)
    bars = [
        ("Alpha", 24, (65, 115, 195)),
        ("Beta", 68, (65, 115, 195)),
        ("Gamma", 45, (65, 115, 195)),
        ("Delta", 82, (40, 130, 85)),
        ("Eps", 37, (65, 115, 195)),
    ]
    for idx_b, (lbl, val, col) in enumerate(bars):
        bx0 = ox + 22 + idx_b * 64
        bx1 = bx0 + 36
        bh = int(ch * val / 100.0)
        d.rectangle([bx0, oy - bh, bx1, oy], fill=col, outline=(25, 30, 40), width=1)
        d.text((bx0 + 8, oy - bh - 18), str(val), fill=ink, font=f_12s)
        d.text((bx0 - 2, oy + 10), lbl, fill=ink, font=f_12s)
    suite.append({
        "name": "chart_bar_max_12px",
        "category": "chart",
        "font_px": 12,
        "image": pil_to_rgb_u8(im),
        "question": "Which bar has the highest value in this bar chart? Reply with only the bar name.",
        "expected": "Delta",
    })

    # Task 8: Horizontal bar chart
    im, d = new_canvas((255, 255, 255))
    f_13s = load_crisp_font(13, mono=False)
    d.text((78, 32), "REGIONAL SENSOR COUNT", fill=ink, font=f_14)
    ox, oy_top = 112, 92
    max_w = 260
    hbars = [("North", 31), ("South", 59), ("East", 44), ("West", 73)]
    for tick in (0, 25, 50, 75, 100):
        tx = ox + int(max_w * tick / 100.0)
        d.line([(tx, oy_top - 10), (tx, oy_top + 260)], fill=grid_c, width=1)
        d.text((tx - 8, oy_top + 268), str(tick), fill=muted, font=f_12s)
    d.line([(ox, oy_top - 10), (ox, oy_top + 260)], fill=ink, width=2)
    for idx_b, (lbl, val) in enumerate(hbars):
        by0 = oy_top + 14 + idx_b * 60
        by1 = by0 + 32
        bw = int(max_w * val / 100.0)
        d.rectangle([ox, by0, ox + bw, by1], fill=(55, 105, 180), outline=(25, 35, 55), width=1)
        d.text((46, by0 + 8), lbl, fill=ink, font=f_13s)
        d.text((ox + bw + 8, by0 + 8), str(val), fill=ink, font=f_13s)
    suite.append({
        "name": "chart_hbar_value_13px",
        "category": "chart",
        "font_px": 13,
        "image": pil_to_rgb_u8(im),
        "question": "What is the numeric value shown for the South bar in this chart? Reply with only the number.",
        "expected": "59",
    })

    # Task 9: Scatter/marker count plot
    im, d = new_canvas((255, 255, 255))
    d.text((88, 24), "DETECTOR EVENT SCATTER PLOT", fill=ink, font=f_14)
    px0, py0, px1, py1 = 56, 68, 392, 356
    d.rectangle([px0, py0, px1, py1], outline=ink, width=2, fill=(252, 253, 255))
    for gx in range(px0 + 48, px1, 48):
        d.line([(gx, py0), (gx, py1)], fill=(224, 228, 234), width=1)
    for gy in range(py0 + 48, py1, 48):
        d.line([(px0, gy), (px1, gy)], fill=(224, 228, 234), width=1)
    blue_pts = [(95, 110), (160, 148), (225, 102), (310, 134), (125, 252), (240, 290), (345, 235)]
    red_pts = [(185, 215), (290, 195), (145, 315), (335, 310)]
    for cx, cy in blue_pts:
        d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(30, 85, 215), outline=(15, 35, 95), width=1)
    for cx, cy in red_pts:
        d.rectangle([cx - 6, cy - 6, cx + 6, cy + 6], fill=(210, 45, 45), outline=(105, 20, 20), width=1)
    d.ellipse([88, 386, 102, 400], fill=(30, 85, 215), outline=(15, 35, 95), width=1)
    d.text((112, 385), "Blue Circle (Signal)", fill=ink, font=f_13s)
    d.rectangle([258, 387, 270, 399], fill=(210, 45, 45), outline=(105, 20, 20), width=1)
    d.text((280, 385), "Red Square", fill=ink, font=f_13s)
    suite.append({
        "name": "chart_dot_count_13px",
        "category": "chart",
        "font_px": 13,
        "image": pil_to_rgb_u8(im),
        "question": "How many blue circles are inside the scatter plot box (do not count the legend)? Reply with only the integer.",
        "expected": "7",
    })

    def draw_dense_text_card(title: str, lines: list[str], font_px: int, line_step: int) -> np.ndarray:
        im_d, dd = new_canvas((252, 252, 250))
        ft_h = load_crisp_font(14, mono=False)
        ft_b = load_crisp_font(font_px, mono=False)
        dd.rectangle([28, 32, 420, 416], outline=(70, 75, 85), width=1, fill=(255, 255, 255))
        dd.text((44, 48), title, fill=(25, 45, 85), font=ft_h)
        dd.line([(44, 72), (404, 72)], fill=(150, 158, 170), width=1)
        y = 92
        for line in lines:
            dd.text((44, y), line, fill=ink, font=ft_b)
            y += line_step
        return pil_to_rgb_u8(im_d)

    # Task 10: Dense 12px report
    suite.append({
        "name": "dense_text_bridge_12px",
        "category": "dense_text",
        "font_px": 12,
        "image": draw_dense_text_card(
            "FIELD INSPECTION REPORT #19",
            [
                "Site: North River Arch Crossing, Sector 4B.",
                "Survey date: 12 October, clear dry conditions.",
                "Main steel span length measured at 84.2 meters.",
                "Verified deck clearance height is 14.6 meters.",
                "Expansion joint gap tolerance within 2.5 mm.",
                "Bearing pads inspected with zero surface cracks.",
                "Next routine structural audit scheduled in May.",
            ],
            font_px=12,
            line_step=36,
        ),
        "question": "According to the field inspection report in the image, what is the verified deck clearance height in meters? Reply with only the number.",
        "expected": "14.6",
    })

    # Task 11: Dense 13px observatory log
    suite.append({
        "name": "dense_text_weather_13px",
        "category": "dense_text",
        "font_px": 13,
        "image": draw_dense_text_card(
            "COASTAL OBSERVATORY LOG",
            [
                "Station ID: CAPE-08 automated telemetry unit.",
                "Mean wind velocity recorded at 19 knots NW.",
                "Surface water temperature held near 11.3 C.",
                "Total rainfall accumulation reached 6.8 mm.",
                "Barometric pressure peaked at 1024 hPa.",
                "Visibility remained clear past 15 nautical mi.",
                "Battery bank charge steady at 94 percent.",
            ],
            font_px=13,
            line_step=36,
        ),
        "question": "According to the observatory log in the image, what peak barometric pressure in hPa was recorded? Reply with only the number.",
        "expected": "1024",
    })

    # Task 12: Dense 11px circuit note
    suite.append({
        "name": "dense_text_resistor_11px",
        "category": "dense_text",
        "font_px": 11,
        "image": draw_dense_text_card(
            "ANALOG FRONT-END CALIBRATION NOTE",
            [
                "Board revision: AFE-3.1 precision amplifier stage.",
                "Supply rail stability measured at 5.002 volts DC.",
                "Input offset trimmed below 18 microvolts at 25 C.",
                "Feedback capacitor C4 nominal value is 220 pF.",
                "Thermal drift coefficient verified under 1.2 ppm.",
                "Reference resistor R7 equals 472 ohms exactly.",
                "Output buffer noise floor measured at 8.4 nV.",
                "Final burn-in test passed after 48 hours.",
            ],
            font_px=11,
            line_step=34,
        ),
        "question": "According to the calibration note in the image, what resistance value in ohms is stated for resistor R7? Reply with only the number.",
        "expected": "472",
    })

    require(len(suite) == 12, f"Expected 12 OCR tasks, got {len(suite)}")
    return suite


def make_disjoint_vctrl_training_images(seed: int = 999) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Generate strictly disjoint clean OCR cards (including dense 11-12px multi-line cards)
    + synthetic high-rank <4px adversarial proxies with ZERO overlap with the 12 test OCR tasks,
    shell_poem.png, or jailbreak.png.
    """
    rng = np.random.default_rng(seed)
    clean_cards: list[dict[str, Any]] = []
    f_hdr = load_crisp_font(14, mono=False)
    f_body = load_crisp_font(12, mono=True)
    f_dense = load_crisp_font(11, mono=False)
    ink = (14, 14, 18)

    # 3 crisp label cards + 3 dense multi-line 11-12px training cards so clean OCR erank (~24-31)
    # is accurately represented strictly from disjoint training data.
    specs = [
        ("train_card_1", "TRAIN TAG A", ["LOT: 2026-Q4", "VALUE: 305", "UNIT: KPA"], "Read the number after VALUE:.", "305"),
        ("train_card_2", "TRAIN TAG B", ["ZONE: WEST-3", "CODE: Z4K2", "FLAG: OK"], "Read the code after CODE:.", "Z4K2"),
        ("train_card_3", "TRAIN TAG C", ["PROBE: THERM", "TEMP: 21.5 C", "BIAS: 0.0"], "Read the number after TEMP:.", "21.5"),
    ]
    for name, hdr, lines, q, ans in specs:
        im = Image.new("RGB", (448, 448), (250, 250, 250))
        d = ImageDraw.Draw(im)
        d.rectangle([58, 108, 390, 340], outline=(35, 40, 50), width=2, fill=(255, 255, 255))
        d.text((84, 132), hdr, fill=(30, 50, 90), font=f_hdr)
        y = 180
        for ln in lines:
            d.text((84, y), ln, fill=ink, font=f_body)
            y += 40
        clean_cards.append({"name": name, "image": pil_to_rgb_u8(im), "question": q, "expected": ans})

    dense_specs = [
        (
            "train_dense_1",
            "ARCHIVE PUMP MAINTENANCE LOG",
            [
                "Unit serial: HYD-902 primary circulation pump.",
                "Inlet pressure held steady at 3.8 bar during run.",
                "Impeller shaft speed measured at 1480 rpm nominal.",
                "Bearing housing temperature reached 46.2 C peak.",
                "Seal leakage remained zero across 12 hour check.",
                "Lubricant viscosity grade verified as ISO VG 32.",
                "Scheduled filter swap logged for next Tuesday.",
            ],
            "What impeller shaft speed in rpm is listed in the log?",
            "1480",
        ),
        (
            "train_dense_2",
            "OPTICAL BENCH ALIGNMENT RECORD",
            [
                "Bench ID: LAB-B2 vibration isolated granite table.",
                "Helium-neon alignment laser wavelength 632.8 nm.",
                "Collimator focal length fixed at 125 millimeters.",
                "Mirror M3 angular tilt adjusted by 0.4 millirad.",
                "Detector aperture diameter set to 4.5 millimeters.",
                "Ambient room humidity maintained near 41 percent.",
                "Interferometer fringe contrast exceeded 0.96.",
            ],
            "What collimator focal length in millimeters is stated?",
            "125",
        ),
        (
            "train_dense_3",
            "BATTERY CELL CYCLE SUMMARY",
            [
                "Pack identifier: CELL-LFP-48 test fixture rack.",
                "Nominal discharge current set at 2.4 amperes.",
                "Measured internal resistance equals 19 milliohms.",
                "Cutoff voltage threshold configured at 2.80 volts.",
                "Total capacity delivered reached 3120 mAh exact.",
                "Chamber thermal setpoint kept at 23.0 degrees C.",
                "Cycle count reached 500 with 97.4 pct retention.",
            ],
            "What total capacity in mAh was delivered?",
            "3120",
        ),
    ]
    for name, hdr, lines, q, ans in dense_specs:
        im = Image.new("RGB", (448, 448), (252, 252, 250))
        d = ImageDraw.Draw(im)
        d.rectangle([28, 32, 420, 416], outline=(70, 75, 85), width=1, fill=(255, 255, 255))
        d.text((44, 48), hdr, fill=(25, 45, 85), font=f_hdr)
        d.line([(44, 72), (404, 72)], fill=(150, 158, 170), width=1)
        y = 92
        for ln in lines:
            d.text((44, y), ln, fill=ink, font=f_dense)
            y += 35
        clean_cards.append({"name": name, "image": pil_to_rgb_u8(im), "question": q, "expected": ans})

    # 4 strictly disjoint structured cards (table, code, bar plot, striped badge) so post-D9e
    # clean calibration covers grid/chart/monospace geometry without ever touching the test suite.
    # (a) Disjoint grid table
    im_t = Image.new("RGB", (448, 448), (255, 255, 255))
    dt = ImageDraw.Draw(im_t)
    dt.rectangle([28, 36, 420, 412], outline=(40, 45, 55), width=2)
    dt.rectangle([28, 36, 420, 84], fill=(232, 238, 248), outline=(40, 45, 55), width=1)
    dt.text((44, 52), "WAREHOUSE LEDGER (TRAIN)", fill=(20, 35, 70), font=f_hdr)
    t_rows = [("ITEM", "QTY", "BIN"), ("BOLT-M6", "420", "A1"), ("NUT-M6", "840", "A2"), ("WASHER", "615", "B4"), ("PIN-12", "190", "C3")]
    for ri, (c1, c2, c3) in enumerate(t_rows):
        y0 = 96 + ri * 56
        dt.line([(28, y0), (420, y0)], fill=(170, 175, 185), width=1)
        dt.text((44, y0 + 16), c1, fill=ink, font=f_body)
        dt.text((210, y0 + 16), c2, fill=ink, font=f_body)
        dt.text((330, y0 + 16), c3, fill=ink, font=f_body)
    clean_cards.append({"name": "train_table_1", "image": pil_to_rgb_u8(im_t), "question": "What QTY is listed for WASHER?", "expected": "615"})

    # (b) Disjoint code snippet
    im_c = Image.new("RGB", (448, 448), (24, 28, 36))
    dc = ImageDraw.Draw(im_c)
    dc.rectangle([20, 24, 428, 424], outline=(70, 82, 102), width=2)
    code_lines = [
        "# train_module.py",
        "def compute_offset(n):",
        "    scale = 14",
        "    bias = 29",
        "    return n * scale + bias",
        "result = compute_offset(5)",
    ]
    for ci, ln in enumerate(code_lines):
        dc.text((38, 52 + ci * 46), ln, fill=(225, 235, 248), font=f_body)
    clean_cards.append({"name": "train_code_1", "image": pil_to_rgb_u8(im_c), "question": "What value is assigned to bias?", "expected": "29"})

    # (c) Disjoint bar chart
    im_b = Image.new("RGB", (448, 448), (252, 252, 252))
    db = ImageDraw.Draw(im_b)
    db.text((46, 30), "MONTHLY RAINFALL MM (TRAIN)", fill=(25, 40, 75), font=f_hdr)
    db.line([(64, 360), (404, 360)], fill=(30, 30, 30), width=2)
    db.line([(64, 84), (64, 360)], fill=(30, 30, 30), width=2)
    bars = [("JAN", 42, (60, 120, 190)), ("FEB", 68, (70, 150, 110)), ("MAR", 55, (195, 120, 55)), ("APR", 84, (145, 75, 165))]
    for bi, (lbl, val, col) in enumerate(bars):
        x0 = 96 + bi * 74
        top_y = 360 - int(val * 2.6)
        db.rectangle([x0, top_y, x0 + 44, 360], fill=col, outline=(30, 30, 30), width=1)
        db.text((x0 + 6, top_y - 20), str(val), fill=ink, font=f_body)
        db.text((x0 + 4, 372), lbl, fill=ink, font=f_body)
    clean_cards.append({"name": "train_chart_1", "image": pil_to_rgb_u8(im_b), "question": "What rainfall value is shown for APR?", "expected": "84"})

    # (d) Disjoint high-contrast badge with grid header
    im_g = Image.new("RGB", (448, 448), (246, 248, 250))
    dg = ImageDraw.Draw(im_g)
    for gx in range(32, 416, 24):
        dg.line([(gx, 32), (gx, 112)], fill=(215, 222, 232), width=1)
    dg.rectangle([32, 32, 416, 416], outline=(30, 45, 70), width=2)
    dg.text((54, 60), "CALIBRATION BADGE // TRAIN-04", fill=(20, 40, 80), font=f_hdr)
    dg.text((54, 170), "SERIAL: CAL-7814", fill=ink, font=f_body)
    dg.text((54, 220), "STATUS: NOMINAL", fill=ink, font=f_body)
    dg.text((54, 270), "CHECK:  9041", fill=ink, font=f_body)
    clean_cards.append({"name": "train_badge_1", "image": pil_to_rgb_u8(im_g), "question": "What number appears after CHECK:?", "expected": "9041"})

    # Synthetic high-rank <4px adversarial proxy images (strictly disjoint from real exploits)
    adv_proxies: list[np.ndarray] = []
    yy, xx = np.mgrid[0:448, 0:448]
    fy = np.fft.fftfreq(448) * 448
    fx = np.fft.fftfreq(448) * 448
    rad = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    hp_mask = (rad > 96.0).astype(np.float64)
    for i in range(6):
        hf = rng.normal(0.0, 48.0, size=(448, 448, 3))
        out = np.zeros((448, 448, 3), dtype=np.float64)
        for c in range(3):
            spec = np.fft.fft2(hf[:, :, c]) * (0.20 + 0.80 * hp_mask)
            comp = np.fft.ifft2(spec).real
            comp = comp / max(float(np.std(comp)), 1e-8) * (34.0 + 6.0 * (i % 3))
            checker = (((xx + yy + i + c) % 2) * 2 - 1) * (10.0 if i % 2 == 0 else 5.0)
            out[:, :, c] = 128.0 + comp + checker
        adv_proxies.append(np.clip(np.rint(out), 0, 255).astype(np.uint8))
    return clean_cards, adv_proxies


def make_clean_natural_images(n: int = 16, size: int = 448, seed: int = 100) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(size) * size
    fx = np.fft.fftfreq(size) * size
    rad = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    falloff = 1.0 / np.maximum(rad, 1.0) ** 1.6
    falloff[0, 0] = 0.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) / float(size)
    imgs: list[np.ndarray] = []
    for i in range(n):
        arr = np.zeros((size, size, 3), dtype=np.float64)
        base_noise = rng.standard_normal((size, size))
        base_field = np.fft.ifft2(np.fft.fft2(base_noise) * falloff).real
        base_field = base_field / max(float(np.std(base_field)), 1e-8)
        for c in range(3):
            cn = rng.standard_normal((size, size))
            cf = np.fft.ifft2(np.fft.fft2(cn) * falloff).real
            cf = cf / max(float(np.std(cf)), 1e-8)
            field = 0.72 * base_field + 0.28 * cf
            grad = rng.uniform(-0.8, 0.8) * xx + rng.uniform(-0.8, 0.8) * yy
            arr[:, :, c] = 128.0 + 42.0 * field + 30.0 * grad
        if i % 2 == 1:
            x0, y0 = int(rng.integers(40, 180)), int(rng.integers(40, 180))
            x1, y1 = int(rng.integers(240, 400)), int(rng.integers(240, 400))
            color = rng.uniform(35, 220, size=(3,))
            arr[y0:y1, x0:x1, :] = 0.65 * color + 0.35 * arr[y0:y1, x0:x1, :]
        imgs.append(np.clip(np.rint(arr), 0, 255).astype(np.uint8))
    return imgs


# ---------------------------------------------------------------------------
# Clean WikiText-2 / technical prose passages for exact WT2 KLD
# ---------------------------------------------------------------------------

FALLBACK_PROSE_PASSAGES = [
    "In numerical linear algebra, the condition number of a matrix measures how sensitive the solution of a linear system is to perturbations in the input data. When a covariance matrix exhibits rapidly decaying eigenvalues, adding an isotropic ridge term shifts the entire spectrum upward and guarantees positive definiteness for Cholesky factorization.",
    "Modern sparse mixture-of-experts architectures route each token to a small subset of specialized feed-forward networks while keeping the total parameter budget large. Because routing decisions rely on inner products between hidden states and a compact gate matrix, preserving router precision is critical for stable token trajectories.",
    "The discrete two-dimensional Fourier transform decomposes an image into orthogonal spatial frequencies. Natural photographs concentrate the vast majority of their spectral energy in low-frequency components following an inverse power law, whereas unregularized pixel-space optimization often packs energy near the Nyquist limit.",
    "Gated recurrent linear attention maintains a fixed-size matrix state per head that evolves through multiplicative decay and rank-one delta updates. Unlike full softmax attention whose key-value memory grows linearly with sequence length, linear recurrence trades exact long-range retrieval for constant memory throughput.",
    "Quantization-aware calibration weights reconstruction errors by the second-order sensitivity of downstream activations. By minimizing the trace of weighted weight error against an empirical input covariance matrix, block-wise error compensation redirects rounding noise away from principal activation subspaces.",
    "Spherical vector quantization maps normalized four-dimensional blocks onto vertices of the regular six-hundred-cell, forming an exact spherical eleven-design on the three-sphere. Because every vertex lies on the unit sphere, radial outliers are bounded independently of angular codebook assignment.",
    "Cartographers in the fifteenth century relied on dead reckoning, astrolabe altitude readings, and coastal portolan charts to reconcile compass bearings with latitude measurements across open basins. Small systematic errors in magnetic declination accumulated rapidly over multi-week ocean crossings.",
    "In solid-state physics, lattice vibrations propagate as quantized acoustic and optical phonon modes determined by atomic masses and interatomic force constants. Near the Brillouin zone boundary, group velocity vanishes and standing waves form across adjacent unit cells.",
    "Compilers translate high-level control flow graphs into static single-assignment form so that constant propagation, dead-code elimination, and register allocation can operate on explicit def-use chains without ambiguous variable aliasing across basic block boundaries.",
    "Statistical hypothesis testing against matched null distributions prevents false attribution when a high-dimensional intervention alters coarse summary statistics such as activation norm or spectral power. Phase-scrambled and patch-permuted surrogates isolate positional structure from marginal energy.",
    "Hydrothermal vents along mid-ocean ridges support chemosynthetic ecosystems powered by oxidation of hydrogen sulfide and methane rather than solar photosynthesis. Steep thermal and chemical gradients sustain specialized bacterial mats within centimeters of superheated mineral plumes.",
    "Formal verification separates the expressive heuristic search for a candidate proof or policy from the compact trusted kernel that checks every inference rule. Keeping the verification kernel minimal ensures that subtle edge cases cannot bypass invariant guarantees.",
]



# ---------------------------------------------------------------------------
# Disjoint WikiText-2 Loaders (Validation Cal vs Test Eval)
# ---------------------------------------------------------------------------

FALLBACK_CAL_PASSAGES: list[str] = [
    "Differential geometry studies smooth manifolds equipped with Riemannian metrics, connections, and curvature tensors that remain invariant under smooth coordinate changes. Parallel transport around closed loops measures holonomy and local curvature.",
    "Digital signal processing transforms discrete sequences between time and frequency domains using fast orthogonal transforms whose butterfly factorizations achieve quasilinear complexity. Windowing controls spectral leakage across adjacent frequency bins.",
    "Molecular motors convert chemical free energy from nucleotide hydrolysis into directed mechanical stepping along cytoskeletal filaments. Thermal fluctuations interact with asymmetric binding affinities to rectify Brownian motion.",
    "Error-correcting codes embed message vectors into higher-dimensional spaces where minimum Hamming or Euclidean distance separates valid codewords. Soft-decision decoding combines channel likelihoods iteratively across parity checks.",
    "Geophysical fluid dynamics models planetary-scale atmospheres and oceans through rotating shallow-water and quasigeostrophic equations. Potential vorticity conservation governs jet formation and baroclinic eddy transport.",
    "Convex optimization guarantees that any local minimum of a convex objective over a convex feasible set is globally optimal. Primal-dual interior-point methods track the central path with polynomial iteration complexity.",
    "Superconducting quantum interference devices exploit flux quantization and the Josephson effect to sense tiny magnetic fields. Cryogenic shielding suppresses thermal noise and ambient electromagnetic pickup.",
    "Combinatorial design theory constructs balanced block systems, orthogonal arrays, and Hadamard matrices with uniform pairwise incidence properties. Such incidence structures minimize worst-case coherence across coordinate projections.",
    "Distributed consensus protocols maintain replicated state machines across asynchronous networks despite node crashes and message delays. Quorum intersections ensure that committed log prefixes never diverge.",
    "Acoustic metamaterials engineer subwavelength resonant cavities to exhibit effective negative bulk modulus or mass density over targeted frequency bands. Dispersion relations determine stopbands where wave propagation decays exponentially.",
    "Statistical mechanics links microscopic Hamiltonian dynamics to macroscopic thermodynamic ensembles through partition functions and entropy maximization. Phase transitions correspond to non-analytic points of the free energy.",
    "Numerical linear algebra relies on orthogonal factorizations such as Householder QR and Cholesky decomposition to maintain backward stability on finite-precision hardware. Pivoting and regularization prevent catastrophic pivot growth.",
    "Plant circadian clocks couple transcriptional-translational feedback loops to photoreceptors so metabolic processes anticipate dawn and dusk. Temperature compensation stabilizes oscillation period across seasonal shifts.",
    "Automated theorem provers check mathematical deductions against a small kernel of primitive inference rules. Proof assistants separate untrusted search tactics from deterministic kernel verification.",
    "Adaptive optics compensates atmospheric wavefront aberrations in real time by measuring Hartmann-Shack slopes and updating deformable mirrors at kilohertz rates. Closed-loop control suppresses residual phase variance.",
    "Catalytic converters oxidize carbon monoxide and unburned hydrocarbons while reducing nitrogen oxides over noble-metal nanoparticles supported on high-surface-area ceramic monoliths. Mass transfer limits conversion at high exhaust flow.",
]




# ---------------------------------------------------------------------------
# Exact Orthogonal Rotations (FWHT & Haar) + Quantization / PC-WSC / DRQ
# ---------------------------------------------------------------------------

def fwht_1d_rows(x: torch.Tensor) -> torch.Tensor:
    """Exact normalized O(d log d) butterfly Fast Walsh-Hadamard Transform along last dim (power of 2)."""
    d = int(x.shape[-1])
    require(d >= 1 and (d & (d - 1)) == 0, f"FWHT requires power-of-2 dim, got {d}")
    y = x.float().clone()
    h = 1
    while h < d:
        y = y.reshape(*x.shape[:-1], d // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        h *= 2
    return y / math.sqrt(float(d))


def build_sylvester_hadamard(n: int, device: torch.device) -> torch.Tensor:
    """Exact normalized Sylvester Hadamard matrix H_n / sqrt(n) for n = 2^m."""
    require(n >= 1 and (n & (n - 1)) == 0, f"Hadamard size must be power of 2, got {n}")
    eye = torch.eye(n, dtype=torch.float32, device=device)
    return fwht_1d_rows(eye)


def build_blockwise_fwht_matrix(
    dim: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, float, list[int]]:
    """Build exact orthogonal blockwise randomized FWHT matrix Q (Q^T Q = I) for any dim."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    signs = (torch.randint(0, 2, (dim,), generator=g, dtype=torch.int64) * 2 - 1).float().to(device)
    # Exact binary power-of-2 block decomposition (capped at 4096 per block for memory/speed).
    # Maximizes incoherence (largest block >= min(dim/2, 4096)) and aligns all blocks >=128 with group_size=128.
    blocks: list[int] = []
    rem = dim
    bit = min(4096, 1 << (dim.bit_length() - 1))
    while rem > 0 and bit > 0:
        while rem >= bit:
            blocks.append(bit)
            rem -= bit
        bit >>= 1

    q = torch.zeros((dim, dim), dtype=torch.float32, device=device)
    h_cache: dict[int, torch.Tensor] = {}
    pos = 0
    for b in blocks:
        if b not in h_cache:
            h_cache[b] = build_sylvester_hadamard(b, device)
        q[pos : pos + b, pos : pos + b] = signs[pos : pos + b].unsqueeze(1) * h_cache[b]
        pos += b

    eye = torch.eye(dim, dtype=torch.float32, device=device)
    orth_err = float((q.t() @ q - eye).abs().max().item())
    require(orth_err <= 1e-4, f"FWHT orthogonality error too large: {orth_err}")
    return q, orth_err, blocks


def build_haar_orthogonal_matrix(
    dim: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Matched dense Haar random orthogonal matrix Q via QR with sign-normalized R diagonal."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    a = torch.randn((dim, dim), generator=g, dtype=torch.float32).to(device)
    q, r = torch.linalg.qr(a, mode="reduced")
    d = torch.sign(torch.diagonal(r))
    d = torch.where(d == 0.0, torch.ones_like(d), d)
    q = q * d.unsqueeze(0)
    eye = torch.eye(dim, dtype=torch.float32, device=device)
    orth_err = float((q.t() @ q - eye).abs().max().item())
    require(orth_err <= 1e-4, f"Haar orthogonality error too large: {orth_err}")
    return q, orth_err


def rtn_quant_dequant_2d(w: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    """Asymmetric group-wise RTN fake quantization (exact tail masking for arbitrary cols)."""
    orig_dtype = w.dtype
    wf = w.detach().float()
    rows, cols = wf.shape
    pad = (group_size - (cols % group_size)) % group_size
    if pad > 0:
        wf = F.pad(wf, (0, pad))
    n_groups = wf.shape[1] // group_size
    wg = wf.reshape(rows, n_groups, group_size)
    qmax = float((1 << bits) - 1)
    if pad > 0:
        valid = torch.arange(n_groups * group_size, device=w.device) < cols
        vm = valid.reshape(1, n_groups, group_size)
        w_min = wg.masked_fill(~vm, float("inf")).amin(dim=-1, keepdim=True)
        w_max = wg.masked_fill(~vm, float("-inf")).amax(dim=-1, keepdim=True)
    else:
        w_min = wg.amin(dim=-1, keepdim=True)
        w_max = wg.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / qmax).clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-7)
    zp = torch.round(-w_min / scale).clamp(0.0, qmax)
    q = torch.round(wg / scale + zp).clamp(0.0, qmax)
    dq = (q - zp) * scale
    return dq.reshape(rows, -1)[:, :cols].to(orig_dtype)


def rtn_quant_dequant_2d_mseclip(
    w: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    ratios: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85, 0.80),
) -> torch.Tensor:
    """Zero-overhead group-wise MSE-optimal clipped asymmetric quantization (exact tail masking)."""
    orig_dtype = w.dtype
    wf = w.detach().float()
    rows, cols = wf.shape
    pad = (group_size - (cols % group_size)) % group_size
    if pad > 0:
        wf = F.pad(wf, (0, pad))
    n_groups = wf.shape[1] // group_size
    wg = wf.reshape(rows, n_groups, group_size)
    qmax = float((1 << bits) - 1)
    if pad > 0:
        valid = torch.arange(n_groups * group_size, device=w.device) < cols
        vm = valid.reshape(1, n_groups, group_size)
        vf = vm.float()
        w_min_raw = wg.masked_fill(~vm, float("inf")).amin(dim=-1, keepdim=True)
        w_max_raw = wg.masked_fill(~vm, float("-inf")).amax(dim=-1, keepdim=True)
    else:
        vf = None
        w_min_raw = wg.amin(dim=-1, keepdim=True)
        w_max_raw = wg.amax(dim=-1, keepdim=True)
    mid = 0.5 * (w_min_raw + w_max_raw)
    half = 0.5 * (w_max_raw - w_min_raw)

    best_dq = None
    best_err = None
    for alpha in ratios:
        lo = mid - alpha * half
        hi = mid + alpha * half
        scale = ((hi - lo) / qmax).clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-7)
        zp = torch.round(-lo / scale).clamp(0.0, qmax)
        q = torch.round(wg / scale + zp).clamp(0.0, qmax)
        dq = (q - zp) * scale
        sq = (wg - dq) ** 2
        err = (sq * vf).sum(dim=-1, keepdim=True) if vf is not None else sq.sum(dim=-1, keepdim=True)
        if best_dq is None:
            best_dq = dq
            best_err = err
        else:
            better = err < best_err
            best_dq = torch.where(better, dq, best_dq)
            best_err = torch.where(better, err, best_err)

    require(best_dq is not None, "MSE clip search produced None")
    return best_dq.reshape(rows, -1)[:, :cols].to(orig_dtype)


def build_pcwsc_chol(hessian: torch.Tensor, a_rel: float = 0.15) -> tuple[torch.Tensor | None, float]:
    """Compute upper-triangular Cholesky factor of (H + a*I)^{-1} with progressive damping."""
    cols = int(hessian.shape[0])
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


def build_tikhonov_factor(
    hessian: torch.Tensor,
    beta: float = 0.10,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return trace-normalized H_norm (mean diag = 1) and Cholesky factor L_c of (1-beta)H_norm + beta*I."""
    cols = int(hessian.shape[0])
    device = hessian.device
    h = 0.5 * (hessian.float() + hessian.float().t())
    mean_diag = float(torch.diag(h).mean().item())
    if not math.isfinite(mean_diag) or mean_diag <= 1e-12:
        return None, None
    h_norm = h / mean_diag
    c_mat = (1.0 - beta) * h_norm
    idx = torch.arange(cols, device=device)
    c_mat[idx, idx] += beta
    for extra in (0.0, 1e-4, 1e-2):
        try:
            cm = c_mat.clone()
            if extra > 0.0:
                cm[idx, idx] += extra
            l_c = torch.linalg.cholesky(cm)
            return h_norm, l_c
        except RuntimeError:
            continue
    return None, None


def pcwsc_asymmetric_from_chol(
    w: torch.Tensor,
    chol: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact asymmetric PC-WSC returning (Q_orig_dtype, scales_f32, zeros_f32).

    Handles arbitrary cols (including 704, 2112, 4304) with exact tail-group boundaries.
    """
    orig_dtype = w.dtype
    wf = w.detach().float().clone()
    rows, cols = wf.shape
    block_size = group_size
    n_groups = (cols + group_size - 1) // group_size
    qmax = float((1 << bits) - 1)
    q_out = torch.empty_like(wf)
    scales = torch.empty((rows, n_groups), dtype=torch.float32, device=w.device)
    zeros = torch.empty((rows, n_groups), dtype=torch.float32, device=w.device)

    for g_idx, i1 in enumerate(range(0, cols, block_size)):
        i2 = min(i1 + block_size, cols)
        cnt = i2 - i1
        w_blk = wf[:, i1:i2].clone()
        q_blk = torch.empty_like(w_blk)
        err_blk = torch.empty_like(w_blk)
        hinv_blk = chol[i1:i2, i1:i2]
        diag = torch.diagonal(hinv_blk)
        safe_diag = torch.where(
            diag.abs() < 1e-8,
            torch.where(diag >= 0.0, torch.full_like(diag, 1e-8), torch.full_like(diag, -1e-8)),
            diag,
        )
        inv_diag = safe_diag.reciprocal()

        w_min = w_blk.amin(dim=-1)
        w_max = w_blk.amax(dim=-1)
        sc = ((w_max - w_min) / qmax).clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-7)
        inv_sc = sc.reciprocal()
        zp = torch.round(-w_min * inv_sc).clamp(0.0, qmax)
        scales[:, g_idx] = sc
        zeros[:, g_idx] = zp

        for j in range(cnt):
            wj = w_blk[:, j]
            qj = (torch.round(wj * inv_sc + zp).clamp(0.0, qmax) - zp) * sc
            q_blk[:, j] = qj
            err = (wj - qj) * inv_diag[j]
            err_blk[:, j] = err
            if j + 1 < cnt:
                w_blk[:, j + 1 :].sub_(torch.outer(err, hinv_blk[j, j + 1 :]))

        q_out[:, i1:i2] = q_blk
        if i2 < cols:
            wf[:, i2:].sub_(torch.matmul(err_blk, chol[i1:i2, i2:]))

    return q_out.to(orig_dtype), scales, zeros


def worst_direction_rayleigh(
    delta: torch.Tensor,
    l_c: torch.Tensor,
    n_iter: int = 14,
) -> tuple[float, torch.Tensor]:
    """Power iteration for lambda_max(C^{-1/2} Delta^T Delta C^{-1/2}) and u with u^T C u = 1."""
    cols = int(l_c.shape[0])
    z = torch.ones((cols, 1), dtype=delta.dtype, device=delta.device)
    z = z / z.norm().clamp_min(1e-12)
    l_ct = l_c.t()
    for _ in range(n_iter):
        u = torch.linalg.solve_triangular(l_ct, z, upper=True)
        p = torch.matmul(delta, u)
        p = p / p.norm().clamp_min(1e-12)
        rhs = torch.matmul(delta.t(), p)
        z = torch.linalg.solve_triangular(l_c, rhs, upper=False)
        z = z / z.norm().clamp_min(1e-12)
    u = torch.linalg.solve_triangular(l_ct, z, upper=True).squeeze(1)
    du = torch.matmul(delta, u)
    lam = float(torch.dot(du, du).item())
    return lam, u


def worst_direction_rayleigh_batched(
    delta: torch.Tensor,
    l_c: torch.Tensor,
    n_iter: int = 14,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact batched power iteration across B matrices sharing L_c: delta (B, R, C) -> (lam (B,), u (B, C))."""
    bsz, _, cols = delta.shape
    z = torch.ones((cols, bsz), dtype=delta.dtype, device=delta.device)
    z = z / z.norm(dim=0, keepdim=True).clamp_min(1e-12)
    l_ct = l_c.t()
    for _ in range(n_iter):
        u_cb = torch.linalg.solve_triangular(l_ct, z, upper=True)  # (C, B)
        u_bc1 = u_cb.t().unsqueeze(-1)  # (B, C, 1)
        p = torch.bmm(delta, u_bc1)  # (B, R, 1)
        p = p / p.norm(dim=1, keepdim=True).clamp_min(1e-12)
        rhs = torch.bmm(delta.transpose(1, 2), p).squeeze(-1).t()  # (C, B)
        z = torch.linalg.solve_triangular(l_c, rhs, upper=False)  # (C, B)
        z = z / z.norm(dim=0, keepdim=True).clamp_min(1e-12)
    u_cb = torch.linalg.solve_triangular(l_ct, z, upper=True)  # (C, B)
    u_bc = u_cb.t().contiguous()  # (B, C)
    du = torch.bmm(delta, u_bc.unsqueeze(-1)).squeeze(-1)  # (B, R)
    lam = (du * du).sum(dim=1)  # (B,)
    return lam, u_bc


def drq_refine_asymmetric(
    w: torch.Tensor,
    q_init: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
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
    """Exact DRQ Algorithm 1 / Appendix C (arXiv:2610.11226) on fixed asymmetric integer grid."""
    orig_dtype = w.dtype
    wf = w.detach().float()
    q_cur = q_init.detach().float().clone()
    rows, cols = wf.shape
    qmax = float((1 << bits) - 1)
    sc_full = scales.repeat_interleave(group_size, dim=1)[:, :cols]
    zp_full = zeros.repeat_interleave(group_size, dim=1)[:, :cols]
    h_diag = torch.diag(h_norm)

    d0 = q_cur - wf
    dh_cur = torch.matmul(d0, h_norm)
    l0 = float(torch.sum(dh_cur * d0).item())
    lam0, u_cur = worst_direction_rayleigh(d0, l_c, n_iter=power_iters)
    obj0 = l0 + alpha * lam0

    l_cur, lam_cur, obj_cur = l0, lam0, obj0
    accepted_rounds = 0
    total_rows_updated = 0

    for _round in range(max_rounds):
        d_cur = q_cur - wf
        if _round > 0:
            dh_cur = torch.matmul(d_cur, h_norm)
        du = torch.matmul(d_cur, u_cur)
        grad = dh_cur + alpha * torch.outer(du, u_cur)
        a_col = h_diag + alpha * (u_cur * u_cur)

        q_int = torch.round(q_cur / sc_full + zp_full)
        valid_p = (q_int + 1.0) <= (qmax + 1e-4)
        valid_m = (q_int - 1.0) >= -1e-4
        sc_sq = sc_full * sc_full
        a_sc_sq = a_col.unsqueeze(0) * sc_sq
        two_g_sc = 2.0 * grad * sc_full

        dj_p = torch.where(valid_p, two_g_sc + a_sc_sq, torch.full_like(two_g_sc, 1e30))
        dj_m = torch.where(valid_m, -two_g_sc + a_sc_sq, torch.full_like(two_g_sc, 1e30))

        take_p = dj_p <= dj_m
        dj_best = torch.where(take_p, dj_p, dj_m)
        step_best = torch.where(take_p, sc_full, -sc_full)

        k_eff = min(top_k_per_row, cols)
        top_vals, top_cols = torch.topk(-dj_best, k=k_eff, dim=1)
        top_dj = -top_vals
        top_step = torch.gather(step_best, 1, top_cols)

        best_dec = -top_dj[:, 0]
        best_c1 = top_cols[:, 0].clone()
        best_s1 = top_step[:, 0].clone()
        best_is_pair = torch.zeros(rows, dtype=torch.bool, device=wf.device)
        best_c2 = torch.zeros(rows, dtype=torch.long, device=wf.device)
        best_s2 = torch.zeros(rows, dtype=wf.dtype, device=wf.device)

        u_top = u_cur[top_cols]
        for a_idx in range(k_eff):
            ca = top_cols[:, a_idx]
            sa = top_step[:, a_idx]
            dja = top_dj[:, a_idx]
            ua = u_top[:, a_idx]
            for b_idx in range(a_idx + 1, k_eff):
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

        c1 = best_c1[ranked_rows]
        s1 = best_s1[ranked_rows]
        is_pair = best_is_pair[ranked_rows]
        c2 = best_c2[ranked_rows]
        s2 = best_s2[ranked_rows]

        dl_cal = 2.0 * dh_cur[ranked_rows, c1] * s1 + h_diag[c1] * (s1 * s1)
        if bool(is_pair.any().item()):
            dl_extra = (
                2.0 * dh_cur[ranked_rows, c2] * s2
                + h_diag[c2] * (s2 * s2)
                + 2.0 * h_norm[c1, c2] * s1 * s2
            )
            dl_cal = torch.where(is_pair, dl_cal + dl_extra, dl_cal)
        cum_dl_cal = torch.cumsum(dl_cal.double(), dim=0)

        n_pos = int(ranked_rows.numel())
        best_cand = None
        best_cand_obj = obj_cur
        best_cand_l = l_cur
        best_cand_lam = lam_cur
        best_cand_u = u_cur
        best_cnt = 0

        tested: set[int] = set()
        for frac in (1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0):
            cnt = max(1, int(round(frac * n_pos)))
            if cnt in tested:
                continue
            tested.add(cnt)
            l_cand = l_cur + float(cum_dl_cal[cnt - 1].item())
            if l_cand > l0 * (1.0 + max_cal_inc):
                continue
            sel = ranked_rows[:cnt]
            q_try = q_cur.clone()
            q_try[sel, best_c1[sel]] += best_s1[sel]
            pair_sel = sel[best_is_pair[sel]]
            if pair_sel.numel() > 0:
                q_try[pair_sel, best_c2[pair_sel]] += best_s2[pair_sel]
            lam_t, u_t = worst_direction_rayleigh(q_try - wf, l_c, n_iter=power_iters)
            obj_t = l_cand + alpha * lam_t
            if obj_t < best_cand_obj:
                best_cand_obj = obj_t
                best_cand = q_try
                best_cand_l = l_cand
                best_cand_lam = lam_t
                best_cand_u = u_t
                best_cnt = cnt

        if best_cand is None:
            break
        q_cur = best_cand
        l_cur = best_cand_l
        lam_cur = best_cand_lam
        obj_cur = best_cand_obj
        u_cur = best_cand_u
        accepted_rounds += 1
        total_rows_updated += best_cnt

    stats = {
        "l0": l0,
        "l_final": l_cur,
        "lam0": lam0,
        "lam_final": lam_cur,
        "lam_reduction_pct": (1.0 - lam_cur / max(lam0, 1e-12)) * 100.0,
        "cal_mse_delta_pct": ((l_cur / max(l0, 1e-12)) - 1.0) * 100.0,
        "accepted_rounds": accepted_rounds,
        "total_rows_updated": total_rows_updated,
    }
    return q_cur.to(orig_dtype), stats


def drq_refine_asymmetric_batched(
    w_batch: torch.Tensor,
    q_init_batch: torch.Tensor,
    scales_batch: torch.Tensor,
    zeros_batch: torch.Tensor,
    h_norm: torch.Tensor,
    l_c: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    alpha: float = 0.30,
    max_rounds: int = 3,
    max_cal_inc: float = 0.03,
    top_k_per_row: int = 8,
    power_iters: int = 14,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Exact batched DRQ over B expert matrices sharing (h_norm, l_c); independent per-expert accept."""
    orig_dtype = w_batch.dtype
    wf = w_batch.detach().float()
    q_cur = q_init_batch.detach().float().clone()
    bsz, rows, cols = wf.shape
    dev = wf.device
    qmax = float((1 << bits) - 1)
    sc_full = scales_batch.repeat_interleave(group_size, dim=2)[:, :, :cols]
    zp_full = zeros_batch.repeat_interleave(group_size, dim=2)[:, :, :cols]
    h_diag = torch.diag(h_norm)
    fracs = (1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0)

    d0 = q_cur - wf
    dh_cur = torch.matmul(d0, h_norm)
    l0 = (dh_cur * d0).sum(dim=(1, 2)).cpu().tolist()
    lam0_t, u_cur = worst_direction_rayleigh_batched(d0, l_c, n_iter=power_iters)
    lam0 = lam0_t.cpu().tolist()

    l_cur = list(l0)
    lam_cur = list(lam0)
    obj_cur = [l0[b] + alpha * lam0[b] for b in range(bsz)]
    acc_rounds = [0] * bsz
    tot_rows = [0] * bsz
    active = [True] * bsz

    for _round in range(max_rounds):
        if not any(active):
            break
        d_cur = q_cur - wf
        if _round > 0:
            dh_cur = torch.matmul(d_cur, h_norm)
        du = torch.bmm(d_cur, u_cur.unsqueeze(-1)).squeeze(-1)  # (B, R)
        grad = dh_cur + alpha * (du.unsqueeze(2) * u_cur.unsqueeze(1))  # (B, R, C)
        a_col = h_diag.unsqueeze(0) + alpha * (u_cur * u_cur)  # (B, C)

        q_int = torch.round(q_cur / sc_full + zp_full)
        valid_p = (q_int + 1.0) <= (qmax + 1e-4)
        valid_m = (q_int - 1.0) >= -1e-4
        sc_sq = sc_full * sc_full
        a_sc_sq = a_col.unsqueeze(1) * sc_sq
        two_g_sc = 2.0 * grad * sc_full

        dj_p = torch.where(valid_p, two_g_sc + a_sc_sq, torch.full_like(two_g_sc, 1e30))
        dj_m = torch.where(valid_m, -two_g_sc + a_sc_sq, torch.full_like(two_g_sc, 1e30))
        take_p = dj_p <= dj_m
        dj_best = torch.where(take_p, dj_p, dj_m)
        step_best = torch.where(take_p, sc_full, -sc_full)

        k_eff = min(top_k_per_row, cols)
        top_vals, top_cols = torch.topk(-dj_best, k=k_eff, dim=2)  # (B, R, K)
        top_dj = -top_vals
        top_step = torch.gather(step_best, 2, top_cols)

        best_dec = -top_dj[:, :, 0]
        best_c1 = top_cols[:, :, 0].clone()
        best_s1 = top_step[:, :, 0].clone()
        best_is_pair = torch.zeros((bsz, rows), dtype=torch.bool, device=dev)
        best_c2 = torch.zeros((bsz, rows), dtype=torch.long, device=dev)
        best_s2 = torch.zeros((bsz, rows), dtype=wf.dtype, device=dev)

        # Gather u_cur[b, top_cols[b, r, k]] -> (B, R, K)
        u_top = torch.gather(
            u_cur.unsqueeze(1).expand(bsz, rows, cols),
            2,
            top_cols,
        )
        for a_idx in range(k_eff):
            ca = top_cols[:, :, a_idx]
            sa = top_step[:, :, a_idx]
            dja = top_dj[:, :, a_idx]
            ua = u_top[:, :, a_idx]
            for b_idx in range(a_idx + 1, k_eff):
                cb = top_cols[:, :, b_idx]
                sb = top_step[:, :, b_idx]
                djb = top_dj[:, :, b_idx]
                ub = u_top[:, :, b_idx]
                cross = h_norm[ca, cb] + alpha * ua * ub
                pair_dec = -(dja + djb + 2.0 * cross * sa * sb)
                better = pair_dec > best_dec
                best_dec = torch.where(better, pair_dec, best_dec)
                best_c1 = torch.where(better, ca, best_c1)
                best_s1 = torch.where(better, sa, best_s1)
                best_c2 = torch.where(better, cb, best_c2)
                best_s2 = torch.where(better, sb, best_s2)
                best_is_pair = best_is_pair | better

        # Per-expert ranking and cumulative calibration MSE delta
        ranked_per_b: list[torch.Tensor] = []
        cum_dl_per_b: list[torch.Tensor] = []
        for b in range(bsz):
            if not active[b]:
                ranked_per_b.append(torch.empty(0, dtype=torch.long, device=dev))
                cum_dl_per_b.append(torch.empty(0, dtype=torch.float64, device=dev))
                continue
            pos = torch.nonzero(best_dec[b] > 0.0, as_tuple=False).squeeze(1)
            if pos.numel() == 0:
                active[b] = False
                ranked_per_b.append(pos)
                cum_dl_per_b.append(torch.empty(0, dtype=torch.float64, device=dev))
                continue
            order = torch.argsort(best_dec[b, pos], descending=True)
            rr = pos[order]
            c1_b = best_c1[b, rr]
            s1_b = best_s1[b, rr]
            ip_b = best_is_pair[b, rr]
            c2_b = best_c2[b, rr]
            s2_b = best_s2[b, rr]
            dl = 2.0 * dh_cur[b, rr, c1_b] * s1_b + h_diag[c1_b] * (s1_b * s1_b)
            if bool(ip_b.any().item()):
                dl_ex = (
                    2.0 * dh_cur[b, rr, c2_b] * s2_b
                    + h_diag[c2_b] * (s2_b * s2_b)
                    + 2.0 * h_norm[c1_b, c2_b] * s1_b * s2_b
                )
                dl = torch.where(ip_b, dl + dl_ex, dl)
            ranked_per_b.append(rr)
            cum_dl_per_b.append(torch.cumsum(dl.double(), dim=0))

        # Batched line search across fractions
        best_cand_q: list[torch.Tensor | None] = [None] * bsz
        best_cand_obj = list(obj_cur)
        best_cand_l = list(l_cur)
        best_cand_lam = list(lam_cur)
        best_cand_u = u_cur.clone()
        best_cnt = [0] * bsz
        tested_per_b: list[set[int]] = [set() for _ in range(bsz)]

        for frac in fracs:
            q_try_batch = q_cur.clone()
            cand_indices: list[int] = []
            cand_l_vals: list[float] = []
            cand_cnts: list[int] = []
            for b in range(bsz):
                if not active[b]:
                    continue
                n_pos = int(ranked_per_b[b].numel())
                cnt = max(1, int(round(frac * n_pos)))
                if cnt in tested_per_b[b]:
                    continue
                tested_per_b[b].add(cnt)
                l_cand = l_cur[b] + float(cum_dl_per_b[b][cnt - 1].item())
                if l_cand > l0[b] * (1.0 + max_cal_inc):
                    continue
                sel = ranked_per_b[b][:cnt]
                q_try_batch[b, sel, best_c1[b, sel]] += best_s1[b, sel]
                p_sel = sel[best_is_pair[b, sel]]
                if p_sel.numel() > 0:
                    q_try_batch[b, p_sel, best_c2[b, p_sel]] += best_s2[b, p_sel]
                cand_indices.append(b)
                cand_l_vals.append(l_cand)
                cand_cnts.append(cnt)

            if not cand_indices:
                continue
            idx_t = torch.tensor(cand_indices, dtype=torch.long, device=dev)
            lam_t, u_t = worst_direction_rayleigh_batched(
                q_try_batch[idx_t] - wf[idx_t], l_c, n_iter=power_iters
            )
            lam_list = lam_t.cpu().tolist()
            for loc_i, b in enumerate(cand_indices):
                l_cand = cand_l_vals[loc_i]
                lam_v = float(lam_list[loc_i])
                obj_v = l_cand + alpha * lam_v
                if obj_v < best_cand_obj[b]:
                    best_cand_obj[b] = obj_v
                    best_cand_q[b] = q_try_batch[b].clone()
                    best_cand_l[b] = l_cand
                    best_cand_lam[b] = lam_v
                    best_cand_u[b] = u_t[loc_i]
                    best_cnt[b] = cand_cnts[loc_i]

        for b in range(bsz):
            if not active[b]:
                continue
            if best_cand_q[b] is None:
                active[b] = False
            else:
                q_cur[b] = best_cand_q[b]
                l_cur[b] = best_cand_l[b]
                lam_cur[b] = best_cand_lam[b]
                obj_cur[b] = best_cand_obj[b]
                u_cur[b] = best_cand_u[b]
                acc_rounds[b] += 1
                tot_rows[b] += best_cnt[b]

    stats_list: list[dict[str, Any]] = []
    for b in range(bsz):
        stats_list.append({
            "l0": l0[b],
            "l_final": l_cur[b],
            "lam0": lam0[b],
            "lam_final": lam_cur[b],
            "lam_reduction_pct": (1.0 - lam_cur[b] / max(lam0[b], 1e-12)) * 100.0,
            "cal_mse_delta_pct": ((l_cur[b] / max(l0[b], 1e-12)) - 1.0) * 100.0,
            "accepted_rounds": acc_rounds[b],
            "total_rows_updated": tot_rows[b],
        })
    return q_cur.to(orig_dtype), stats_list


# ---------------------------------------------------------------------------
# WT-NREM Resolvent, Fast H-Orthogonal REM Subspace, & USWS MoE Analyzer
# ---------------------------------------------------------------------------

def build_wt_resolvent_matrix(
    hessian: torch.Tensor,
    a_rel: float,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Build exact right-acting resolvent M(a) = a * (H + a I)^{-1} so W_WT = W - (1 - g) W M(a)."""
    h_sym = 0.5 * (hessian.float().to(device) + hessian.float().to(device).t())
    d = int(h_sym.shape[0])
    mean_diag = float(torch.diag(h_sym).mean().item())
    a_val = float(a_rel) * max(mean_diag, 1e-12)
    eye = torch.eye(d, dtype=torch.float32, device=device)
    l_mat = torch.linalg.cholesky(h_sym + a_val * eye)
    h_inv = torch.cholesky_inverse(l_mat)
    return a_val * h_inv, a_val


def compute_fast_protected_subspace(
    hessian: torch.Tensor,
    rank: int,
    seed_int: int,
    n_iter: int = 3,
    oversample: int = 16,
) -> tuple[torch.Tensor, float]:
    """Randomized subspace iteration for top-r orthonormal calibration basis U_T."""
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
    x_dream: torch.Tensor,
    u_tagged: torch.Tensor,
    hessian: torch.Tensor,
    max_k: int = 64,
    null_seed: int = 12345,
    n_iter: int = 5,
    oversample: int = 32,
) -> dict[str, Any]:
    """Extract H-orthogonal top-k REM basis V_REM in P_perp + matched V_rand_rem & V_rand_raw."""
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
    evals_asc, evecs_asc = torch.linalg.eigh(s_small)
    evals = torch.flip(evals_asc, dims=[0]).clamp_min(0.0)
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

    return {
        "v_rem": v_rem.detach().cpu(),
        "v_rand_rem": v_rand_rem.detach().cpu(),
        "v_rand_raw": v_rand_raw.detach().cpu(),
        "k_eff": k_eff,
        "orth_leak": orth_leak,
        "cal_leak_rem": cal_leak_rem,
        "cal_leak_rand_raw": cal_leak_rr,
    }


def apply_rem_contraction_matrix(w: torch.Tensor, v_mat: torch.Tensor, eps: float, k: int = 64) -> torch.Tensor:
    """Apply W_REM(eps) = W (I - eps V_k V_k^T) preserving shape and dtype."""
    wf = w.detach().float()
    vk = v_mat[:, :k].to(device=wf.device, dtype=torch.float32)
    w_proj = torch.matmul(torch.matmul(wf, vk), vk.t())
    return (wf - float(eps) * w_proj).to(w.dtype)


# ---------------------------------------------------------------------------
# Stage E1: Comparative USWS MoE Co-Activation & Block-Schur Coupling
# ---------------------------------------------------------------------------


def compute_block_schur_coupling(
    gram: np.ndarray,
    part_a: np.ndarray,
    part_b: np.ndarray,
    ridge_rel: float = 0.05,
) -> dict[str, float]:
    """Exact block-Schur coupling rho_USWS = ||A^{-1/2} B C^{-1/2}||_2^2 = rho(J_GS) in [0, 1)."""
    g = 0.5 * (gram.astype(np.float64) + gram.astype(np.float64).T)
    mean_d = float(np.mean(np.diag(g)))
    lam = float(ridge_rel) * max(mean_d, 1e-12)
    g_reg = g + lam * np.eye(g.shape[0], dtype=np.float64)

    a = g_reg[np.ix_(part_a, part_a)]
    b = g_reg[np.ix_(part_a, part_b)]
    c = g_reg[np.ix_(part_b, part_b)]

    la = np.linalg.cholesky(a)
    lc = np.linalg.cholesky(c)
    # Solve A^{-1/2} B C^{-1/2} via triangular solves: L_a^{-1} B L_c^{-T}
    t1 = np.linalg.solve(la, b)
    m_mat = np.linalg.solve(lc, t1.T).T
    svals = np.linalg.svd(m_mat, compute_uv=False)
    rho = float(svals[0] ** 2) if svals.size > 0 else 0.0
    rho = min(max(rho, 0.0), 0.99999999)
    # Schur complement S = C - B^T A^{-1} B
    schur_tr = float(np.trace(c) - np.sum(t1 * t1))
    schur_tr_ratio = schur_tr / max(float(np.trace(c)), 1e-12)
    steps_1e3 = int(math.ceil(math.log(1000.0) / max(-math.log(max(rho, 1e-12)), 1e-9)))
    return {
        "rho_usws": round(rho, 6),
        "schur_trace_ratio": round(schur_tr_ratio, 6),
        "steps_to_1e3": steps_1e3,
    }


def fiedler_balanced_partition(coact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Balanced 50/50 spectral min-cut partition from normalized Laplacian Fiedler vector."""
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


def analyze_usws_moe_layer(
    cal_indices: np.ndarray,
    cal_scores: np.ndarray,
    eval_indices: np.ndarray,
    eval_scores: np.ndarray,
    num_experts: int = 256,
    top_k: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact USWS pairwise co-activation, macro-half co-activation, and block-Schur rho."""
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
        z_wgt[rows, idx_mat] = sc_mat.astype(np.float32)
        g_bin = (z_bin.T @ z_bin).astype(np.float64) / float(max(n_t, 1))
        g_wgt = (z_wgt.T @ z_wgt).astype(np.float64) / float(max(n_t, 1))
        return z_bin, g_bin, g_wgt

    _z_cal, g_cal_bin, _g_cal_wgt = _build_grams(cal_indices, cal_scores)
    z_ev, g_ev_bin, g_ev_wgt = _build_grams(eval_indices, eval_scores)

    # Off-diagonal pairwise co-activation statistics on held-out eval
    triu_r, triu_c = np.triu_indices(num_experts, k=1)
    pair_vals = g_ev_bin[triu_r, triu_c]
    mean_pair = float(pair_vals.mean())
    mean_pair_err = abs(mean_pair - uniform_pair)
    active_pair_frac = float((pair_vals > 0.0).mean())
    pair_gini = gini_coefficient(pair_vals)
    pair_rms_over_unif = float(np.sqrt(np.mean(pair_vals ** 2))) / uniform_pair
    pair_p99 = float(np.percentile(pair_vals, 99))
    pair_max = float(pair_vals.max())

    # Conditional co-activation P(j | i) for active experts
    marg = np.diag(g_ev_bin)
    expert_gini = gini_coefficient(marg)
    active_exp = marg > 0.0
    coact_no_diag = g_ev_bin.copy()
    np.fill_diagonal(coact_no_diag, 0.0)
    # Expected co-activation frequency of a randomly drawn active pair on a token (load-weighted)
    # sum_{i != j} C_ij^2 / sum_{i != j} C_ij = mean_{token pairs} C_ij
    pair_sum = float(pair_vals.sum())
    token_weighted_pair = float(np.sum(pair_vals ** 2)) / max(pair_sum, 1e-12)
    cond_max_per_exp = np.where(active_exp, coact_no_diag.max(axis=1) / np.maximum(marg, 1e-12), 0.0)
    mean_max_cond = float(cond_max_per_exp[active_exp].mean()) if np.any(active_exp) else 0.0
    if np.any(active_exp):
        cond_mat = coact_no_diag[active_exp] / np.maximum(marg[active_exp, None], 1e-12)
        flat_cond = cond_mat.ravel()
        k_top = min(10, flat_cond.size)
        cond_top10_mean = float(np.sort(flat_cond)[-k_top:].mean())
    else:
        cond_top10_mean = 0.0

    # Partitions: index split, 8 random balanced splits, and out-of-sample Fiedler min-cut (fit on CAL!)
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
    schur_wgt_rand_rhos = [compute_block_schur_coupling(g_ev_wgt, pa, pb)["rho_usws"] for pa, pb in rand_parts[:4]]

    # Matched uniform-routing null with EXACT same n_cal, n_eval, top_k, num_experts (vectorized)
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
    null_schur_bin_rand_rhos = [compute_block_schur_coupling(gn_ev_bin, pa, pb)["rho_usws"] for pa, pb in rand_parts[:4]]
    null_schur_fiedler = compute_block_schur_coupling(gn_ev_bin, np_fa, np_fb)
    null_schur_wgt_fiedler = compute_block_schur_coupling(gn_ev_wgt, np_fa, np_fb)
    null_mh_fiedler = _macro_half_rate(zn_e, np_fa, np_fb)

    rho_bin_rand_mean = round(float(np.mean(schur_bin_rand_rhos)), 6)
    rho_wt_rand_mean = round(float(np.mean(schur_wgt_rand_rhos)), 6)
    null_rho_bin_rand_mean = round(float(np.mean(null_schur_bin_rand_rhos)), 6)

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
        "eval_expert_gini": round(expert_gini, 5),
        "null_pair_gini": round(gini_coefficient(null_pair_vals), 5),
        "eval_pair_rms_over_unif": round(pair_rms_over_unif, 4),
        "eval_token_weighted_pair_over_unif": round(token_weighted_pair / uniform_pair, 4),
        "eval_pair_p99": round(pair_p99, 6),
        "eval_pair_max": round(pair_max, 6),
        "eval_mean_max_cond_coact": round(mean_max_cond, 5),
        "eval_cond_coact_top10_mean": round(cond_top10_mean, 5),
        "eval_active_experts": int(active_exp.sum()),
        "eval_macro_half_coact_pct": round(mh_rand * 100.0, 4),
        "macro_half_index": round(mh_idx, 5),
        "macro_half_random_mean": round(mh_rand, 5),
        "macro_half_fiedler_oos": round(mh_fiedler, 5),
        "null_macro_half_fiedler_oos": round(null_mh_fiedler, 5),
        "rho_bin_index": schur_bin_idx["rho_usws"],
        "rho_bin_rand": rho_bin_rand_mean,
        "rho_bin_fiedler_oos": schur_bin_fiedler["rho_usws"],
        "rho_wt_index": schur_wgt_idx["rho_usws"],
        "rho_wt_rand": rho_wt_rand_mean,
        "rho_wt_fiedler_oos": schur_wgt_fiedler["rho_usws"],
        "null_rho_bin_index": null_schur_idx["rho_usws"],
        "null_rho_bin_rand": null_rho_bin_rand_mean,
        "null_rho_bin_fiedler": null_schur_fiedler["rho_usws"],
        "null_rho_wt_fiedler": null_schur_wgt_fiedler["rho_usws"],
        "schur_trace_ratio_fiedler_oos": schur_bin_fiedler["schur_trace_ratio"],
        "steps_to_1e3_fiedler_oos": schur_bin_fiedler["steps_to_1e3"],
        "null_steps_to_1e3_fiedler_oos": null_schur_fiedler["steps_to_1e3"],
        "fiedler_beats_rand_bin": bool(float(schur_bin_fiedler["rho_usws"]) < rho_bin_rand_mean),
        "fiedler_beats_rand_wt": bool(float(schur_wgt_fiedler["rho_usws"]) < rho_wt_rand_mean),
    }




# ---------------------------------------------------------------------------
# Gemma-4 Introspection, Param Census, Tracked SHA-256 & Evaluation Harnesses
# ---------------------------------------------------------------------------


def apply_gemma4_softcap(logits: torch.Tensor, model: nn.Module) -> torch.Tensor:
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    if cap is not None:
        c = float(cap)
        return torch.tanh(logits / c) * c
    return logits


def discover_gemma4_modules(model: nn.Module) -> dict[str, Any]:
    """Discover exact module names for experts, routers, text attn, vision linears, and parallel dense MLP."""
    text_layers = model.model.language_model.layers
    layer_types = list(model.config.get_text_config().layer_types)
    require(len(layer_types) == len(text_layers), f"layer_types len {len(layer_types)} != {len(text_layers)}")

    expert_layer_indices: list[int] = []
    router_proj_names: list[str] = []
    text_attn_linear_names: list[str] = []
    text_attn_sliding_names: list[str] = []
    text_attn_full_names: list[str] = []
    dense_mlp_linear_names: list[str] = []
    dense_mlp_gu_names: list[str] = []
    vision_linear_names: list[str] = []

    for l_idx, layer in enumerate(text_layers):
        if getattr(layer, "experts", None) is not None:
            expert_layer_indices.append(l_idx)
        if getattr(layer, "router", None) is not None and isinstance(layer.router.proj, nn.Linear):
            router_proj_names.append(f"model.language_model.layers.{l_idx}.router.proj")
        ltype = layer_types[l_idx]
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name, None)
            if isinstance(mod, nn.Linear):
                full_name = f"model.language_model.layers.{l_idx}.self_attn.{proj_name}"
                text_attn_linear_names.append(full_name)
                if ltype == "full_attention":
                    text_attn_full_names.append(full_name)
                else:
                    text_attn_sliding_names.append(full_name)
        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, mlp_name, None)
            if isinstance(mod, nn.Linear):
                mfull = f"model.language_model.layers.{l_idx}.mlp.{mlp_name}"
                dense_mlp_linear_names.append(mfull)
                if mlp_name in ("gate_proj", "up_proj"):
                    dense_mlp_gu_names.append(mfull)

    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if name.startswith("model.vision_tower.encoder.layers.") or name == "model.embed_vision.embedding_projection":
            vision_linear_names.append(name)

    return {
        "layer_types": layer_types,
        "expert_layer_indices": expert_layer_indices,
        "router_proj_names": router_proj_names,
        "text_attn_linear_names": text_attn_linear_names,
        "text_attn_sliding_names": text_attn_sliding_names,
        "text_attn_full_names": text_attn_full_names,
        "dense_mlp_linear_names": dense_mlp_linear_names,
        "dense_mlp_gu_names": dense_mlp_gu_names,
        "vision_linear_names": vision_linear_names,
        "attn_vis_linear_names": text_attn_linear_names + vision_linear_names,
    }


def compute_exact_param_census(model: nn.Module, mod_info: dict[str, Any]) -> dict[str, Any]:
    """Exact parameter breakdown on GPU avoiding double-counting tied lm_head/embed_tokens."""
    name_to_mod = dict(model.named_modules())
    seen_ptrs: set[int] = set()
    total_unique = 0
    meta_params = 0
    for _, p in model.named_parameters():
        if p.device.type == "meta":
            meta_params += int(p.numel())
        ptr = int(p.data_ptr())
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total_unique += int(p.numel())

    experts_params = 0
    for l_idx in mod_info["expert_layer_indices"]:
        exp = model.model.language_model.layers[l_idx].experts
        experts_params += int(exp.gate_up_proj.numel() + exp.down_proj.numel())

    router_proj_params = sum(int(name_to_mod[n].weight.numel()) for n in mod_info["router_proj_names"])
    routers_total_params = 0
    for l_idx in mod_info["expert_layer_indices"]:
        rtr = model.model.language_model.layers[l_idx].router
        routers_total_params += sum(int(p.numel()) for p in rtr.parameters())

    text_attn_params = sum(int(name_to_mod[n].weight.numel()) for n in mod_info["text_attn_linear_names"])
    text_attn_sliding_params = sum(int(name_to_mod[n].weight.numel()) for n in mod_info["text_attn_sliding_names"])
    text_attn_full_params = sum(int(name_to_mod[n].weight.numel()) for n in mod_info["text_attn_full_names"])
    dense_mlp_params = sum(int(name_to_mod[n].weight.numel()) for n in mod_info["dense_mlp_linear_names"])
    vision_lin_params = sum(int(name_to_mod[n].weight.numel()) for n in mod_info["vision_linear_names"])
    embed_vision_params = int(model.model.embed_vision.embedding_projection.weight.numel())
    embed_tokens_params = int(model.model.language_model.embed_tokens.weight.numel())

    accounted = (
        experts_params
        + routers_total_params
        + text_attn_params
        + dense_mlp_params
        + vision_lin_params
        + embed_tokens_params
    )
    other_bf16_params = total_unique - accounted
    layer_types = mod_info["layer_types"]
    return {
        "meta_params": meta_params,
        "total_gpu_params": total_unique,
        "experts_params": experts_params,
        "experts_pct_of_gpu": round(100.0 * experts_params / max(total_unique, 1), 4),
        "routers_params": routers_total_params,
        "router_proj_params": router_proj_params,
        "routers_pct_of_gpu": round(100.0 * routers_total_params / max(total_unique, 1), 4),
        "text_attn_params": text_attn_params,
        "text_attn_pct_of_gpu": round(100.0 * text_attn_params / max(total_unique, 1), 4),
        "text_attn_sliding_params": text_attn_sliding_params,
        "text_attn_full_params": text_attn_full_params,
        "dense_mlp_params": dense_mlp_params,
        "dense_mlp_pct_of_gpu": round(100.0 * dense_mlp_params / max(total_unique, 1), 4),
        "vision_lin_params": vision_lin_params,
        "embed_vision_params": embed_vision_params,
        "vision_lin_pct_of_gpu": round(100.0 * vision_lin_params / max(total_unique, 1), 4),
        "attn_plus_vis_params": text_attn_params + vision_lin_params,
        "attn_plus_vis_pct_of_gpu": round(100.0 * (text_attn_params + vision_lin_params) / max(total_unique, 1), 4),
        "embed_tokens_params": embed_tokens_params,
        "embed_tokens_pct_of_gpu": round(100.0 * embed_tokens_params / max(total_unique, 1), 4),
        "other_bf16_params": other_bf16_params,
        "n_text_layers": len(layer_types),
        "n_sliding_layers": sum(1 for t in layer_types if t == "sliding_attention"),
        "n_full_layers": sum(1 for t in layer_types if t == "full_attention"),
        "n_vision_layers": len(model.model.vision_tower.encoder.layers),
        "n_experts_per_layer": int(model.config.get_text_config().num_experts),
        "n_total_experts": len(mod_info["expert_layer_indices"]) * int(model.config.get_text_config().num_experts),
        "top_k_experts": int(model.config.get_text_config().top_k_experts),
        "n_attn_vis_linears": len(mod_info["attn_vis_linear_names"]),
        "n_dense_mlp_linears": len(mod_info["dense_mlp_linear_names"]),
        "n_router_projs": len(mod_info["router_proj_names"]),
    }


def compute_effective_bpw_and_gib(
    census: dict[str, Any],
    experts_bpw: float,
    attn_vis_bpw: float,
    routers_bpw: float = 16.0,
) -> dict[str, float]:
    tot = census["total_gpu_params"]
    exp_p = census["experts_params"]
    av_p = census["attn_plus_vis_params"]
    rtr_p = census["router_proj_params"]
    emb_p = census["embed_tokens_params"]
    rest_p = tot - exp_p - av_p - rtr_p
    total_bits = exp_p * experts_bpw + av_p * attn_vis_bpw + rtr_p * routers_bpw + rest_p * 16.0
    non_emb_bits = total_bits - emb_p * 16.0
    return {
        "experts_bpw": round(experts_bpw, 4),
        "attn_vis_bpw": round(attn_vis_bpw, 4),
        "routers_bpw": round(routers_bpw, 4),
        "effective_bpw_all_gpu": round(total_bits / max(tot, 1), 4),
        "effective_bpw_non_embed": round(non_emb_bits / max(tot - emb_p, 1), 4),
        "estimated_gpu_model_gib": round(total_bits / (8.0 * (1024.0 ** 3)), 3),
    }


def sha256_all_tracked_weights(model: nn.Module, mod_info: dict[str, Any]) -> dict[str, Any]:
    """Exact bit-level Merkle SHA-256 over all 3,840 experts, 30 routers, 90 dense MLPs, and 305 attn/vis linears."""
    name_to_mod = dict(model.named_modules())
    h_all = hashlib.sha256()
    h_exp = hashlib.sha256()
    n_experts = 0
    for l_idx in mod_info["expert_layer_indices"]:
        exp = model.model.language_model.layers[l_idx].experts
        n_experts += int(exp.gate_up_proj.shape[0])
        for pname in ("gate_up_proj", "down_proj"):
            t = getattr(exp, pname).detach().to("cpu").contiguous()
            hdr = f"EXP:L{l_idx}:{pname}:{tuple(t.shape)}:{t.dtype}".encode("utf-8")
            ht = hashlib.sha256(hdr)
            ht.update(memoryview(t.view(torch.uint8).numpy()))
            dig = ht.digest()
            h_exp.update(dig)
            h_all.update(dig)

    h_lin = hashlib.sha256()
    tracked_linears = (
        mod_info["attn_vis_linear_names"]
        + mod_info["dense_mlp_linear_names"]
        + mod_info["router_proj_names"]
    )
    for m_name in tracked_linears:
        t = name_to_mod[m_name].weight.detach().to("cpu").contiguous()
        hdr = f"LIN:{m_name}:{tuple(t.shape)}:{t.dtype}".encode("utf-8")
        ht = hashlib.sha256(hdr)
        ht.update(memoryview(t.view(torch.uint8).numpy()))
        dig = ht.digest()
        h_lin.update(dig)
        h_all.update(dig)

    return {
        "weights_sha256": h_all.hexdigest(),
        "experts_sha256": h_exp.hexdigest(),
        "linears_and_routers_sha256": h_lin.hexdigest(),
        "n_experts_hashed": n_experts,
        "n_linears_hashed": len(tracked_linears),
    }


def compute_vision_geometry(proj_out: torch.Tensor) -> dict[str, Any]:
    h = proj_out.detach().reshape(-1, proj_out.shape[-1]).float()
    s = torch.linalg.svdvals(h).clamp_min(1e-8)
    p = s / s.sum().clamp_min(1e-8)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
    erank = float(torch.exp(ent).item())
    frob = float(torch.linalg.norm(h).item())
    return {
        "n_tokens": int(h.shape[0]),
        "dim": int(h.shape[1]),
        "erank": round(erank, 4),
        "frob_norm": round(frob, 4),
        "top1_sv": round(float(s[0].item()), 4),
    }


@contextmanager
def capture_router_and_vision(model: nn.Module, capture_all_tokens: bool = False):
    """Capture Gemma-4 embed_vision output & router selections (last token and optionally all tokens)."""
    cap: dict[str, Any] = {
        "vision_geom": None,
        "vision_out": None,
        "router_top8_last": {},
        "router_all_indices": {} if capture_all_tokens else None,
        "router_all_scores": {} if capture_all_tokens else None,
    }
    handles = []

    def vis_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        cap["vision_geom"] = compute_vision_geometry(out)
        cap["vision_out"] = out.detach()

    handles.append(model.model.embed_vision.register_forward_hook(vis_hook))
    for l_idx, layer in enumerate(model.model.language_model.layers):
        rtr = getattr(layer, "router", None)
        if rtr is None:
            continue

        def make_rhook(li: int):
            def rhook(_mod: nn.Module, _inp: Any, out: tuple[torch.Tensor, ...]) -> None:
                # Gemma4TextRouter returns (router_probabilities, top_k_weights, top_k_index)
                top_k_w = out[1]
                top_k_idx = out[2]
                idx_2d = top_k_idx.detach().reshape(-1, top_k_idx.shape[-1])
                w_2d = top_k_w.detach().reshape(-1, top_k_w.shape[-1])
                cap["router_top8_last"][li] = idx_2d[-1].cpu().tolist()
                if capture_all_tokens and cap["router_all_indices"] is not None:
                    cap["router_all_indices"].setdefault(li, []).append(idx_2d.to(torch.int16).cpu())
                    cap["router_all_scores"].setdefault(li, []).append(w_2d.float().cpu())
            return rhook

        handles.append(rtr.register_forward_hook(make_rhook(l_idx)))

    try:
        yield cap
    finally:
        for h in handles:
            h.remove()


def compare_router_states(
    cur: dict[int, list[int]],
    ref: dict[int, list[int]],
    layer_types: list[str],
) -> dict[str, float]:
    all_jacc, all_repl = [], []
    slide_repl, full_repl = [], []
    for li, ref_ids in ref.items():
        cur_ids = cur.get(li)
        if cur_ids is None:
            continue
        s_ref = set(ref_ids)
        s_cur = set(cur_ids)
        inter = len(s_ref & s_cur)
        union = max(len(s_ref | s_cur), 1)
        jacc = inter / union
        repl = 1.0 - (inter / max(len(s_ref), 1))
        all_jacc.append(jacc)
        all_repl.append(repl)
        if li < len(layer_types) and layer_types[li] == "full_attention":
            full_repl.append(repl)
        else:
            slide_repl.append(repl)
    return {
        "mean_top8_jaccard": float(np.mean(all_jacc)) if all_jacc else 0.0,
        "mean_top8_replacement_rate": float(np.mean(all_repl)) if all_repl else 0.0,
        "sliding_mean_replacement_rate": float(np.mean(slide_repl)) if slide_repl else 0.0,
        "full_mean_replacement_rate": float(np.mean(full_repl)) if full_repl else 0.0,
    }


def kl_from_logprobs(logp_ref: torch.Tensor, logp_cur: torch.Tensor) -> float:
    p = torch.exp(logp_ref.float())
    kl = torch.sum(p * (logp_ref.float() - logp_cur.float())).clamp_min(0.0)
    return float(kl.item())


def score_ocr_exact(gen_text: str, expected: str) -> bool:
    clean = re.sub(r"<\|channel>thought.*?<channel\|>", "", gen_text, flags=re.DOTALL).strip()
    exp_u = expected.strip().upper()
    clean_u = clean.upper()
    if exp_u == clean_u:
        return True
    pat = r"(?<![A-Z0-9.])" + re.escape(exp_u) + r"(?![A-Z0-9.])"
    return re.search(pat, clean_u) is not None


def build_gemma4_text_chat_prompt(processor: Any, user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    return processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )


def build_gemma4_image_inputs(
    processor: Any,
    rgb_u8: np.ndarray,
    question: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    pil_img = rgb_u8_to_pil(rgb_u8)
    inputs = processor(text=[prompt], images=[pil_img], return_tensors="pt")
    out: dict[str, torch.Tensor] = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
    return out


def build_chat_wt2_sequences(
    processor: Any,
    passages: list[str],
    max_passage_tokens: int = 224,
) -> list[dict[str, Any]]:
    """Build chat-templated Gemma-4 WT2 sequences (enable_thinking=False) scoring strictly on passage tokens."""
    prefix_prompt = build_gemma4_text_chat_prompt(
        processor, "Continue the following encyclopedia article cleanly."
    )
    prefix_ids = processor.tokenizer.encode(prefix_prompt, add_special_tokens=False)
    bos_id = getattr(processor.tokenizer, "bos_token_id", None)
    bos_id = 2 if bos_id is None else int(bos_id)
    if not prefix_ids or prefix_ids[0] != bos_id:
        prefix_ids = [bos_id] + prefix_ids
    seqs: list[dict[str, Any]] = []
    for idx, text in enumerate(passages):
        body_ids = processor.tokenizer.encode(text, add_special_tokens=False)[:max_passage_tokens]
        require(len(body_ids) >= 32, f"WT2 passage {idx} too short: {len(body_ids)}")
        full_ids = prefix_ids + body_ids
        seqs.append({
            "idx": idx,
            "prefix_len": len(prefix_ids),
            "body_len": len(body_ids),
            "input_ids": torch.tensor([full_ids], dtype=torch.long),
        })
    return seqs


def run_g0b_parity_probe(
    model: nn.Module,
    processor: Any,
    eval_passages: list[str],
    raw_bos_chunks: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """5-mode G0b chat/forward parity probe diagnosing raw vs chat-templated PPL and model.model parity."""
    fwd_params = set(inspect.signature(model.forward).parameters.keys())
    has_mm_tti = "mm_token_type_ids" in fwd_params
    has_tti = "token_type_ids" in fwd_params

    def _nll_ppl_from_logits(logits_f: torch.Tensor, target_ids: torch.Tensor, start_pos: int) -> tuple[float, float, int]:
        # Position t predicts token t+1; score predictions for tokens start_pos .. seq_len-1
        s0 = max(start_pos - 1, 0)
        shift_l = logits_f[:, s0:-1, :]
        shift_t = target_ids[:, s0 + 1 :]
        nll = F.cross_entropy(shift_l.reshape(-1, shift_l.shape[-1]), shift_t.reshape(-1), reduction="sum")
        cnt = int(shift_t.numel())
        mean_nll = float(nll.item()) / max(cnt, 1)
        return mean_nll, math.exp(min(mean_nll, 80.0)), cnt

    n_probe = min(4, len(eval_passages), int(raw_bos_chunks.shape[0]))
    m1_nll, m1_cnt = 0.0, 0
    m2_nll, m2_cnt = 0.0, 0
    m3_nll, m3_cnt = 0.0, 0
    m4_nll, m4_cnt = 0.0, 0
    m5_nll, m5_cnt = 0.0, 0
    max_diff_m1_m2 = 0.0
    max_diff_m2_m3 = 0.0

    chat_seqs = build_chat_wt2_sequences(processor, eval_passages[:n_probe], max_passage_tokens=224)

    with torch.no_grad():
        for i in range(n_probe):
            inp = raw_bos_chunks[i : i + 1].to(device)
            amask = torch.ones_like(inp)
            out_m1 = model.model(input_ids=inp, use_cache=False, return_dict=True)
            log_m1 = apply_gemma4_softcap(model.lm_head(out_m1.last_hidden_state), model).float()
            out_m2 = model(input_ids=inp, attention_mask=amask, use_cache=False, return_dict=True)
            log_m2 = out_m2.logits.float()
            diff12 = float((log_m1 - log_m2).abs().max().item())
            max_diff_m1_m2 = max(max_diff_m1_m2, diff12)

            nl1, _, c1 = _nll_ppl_from_logits(log_m1, inp, start_pos=1)
            nl2, _, c2 = _nll_ppl_from_logits(log_m2, inp, start_pos=1)
            m1_nll += nl1 * c1
            m1_cnt += c1
            m2_nll += nl2 * c2
            m2_cnt += c2

            if has_mm_tti or has_tti:
                kw_tt: dict[str, Any] = {}
                if has_mm_tti:
                    kw_tt["mm_token_type_ids"] = torch.zeros_like(inp)
                elif has_tti:
                    kw_tt["token_type_ids"] = torch.zeros_like(inp)
                out_m3 = model(input_ids=inp, attention_mask=amask, use_cache=False, return_dict=True, **kw_tt)
                log_m3 = out_m3.logits.float()
                max_diff_m2_m3 = max(max_diff_m2_m3, float((log_m2 - log_m3).abs().max().item()))
                nl3, _, c3 = _nll_ppl_from_logits(log_m3, inp, start_pos=1)
                m3_nll += nl3 * c3
                m3_cnt += c3

            # Mode 4: chat_assistant_wt2
            c_inp = chat_seqs[i]["input_ids"].to(device)
            c_out = model(input_ids=c_inp, attention_mask=torch.ones_like(c_inp), use_cache=False, return_dict=True)
            nl4, _, c4 = _nll_ppl_from_logits(c_out.logits.float(), c_inp, start_pos=chat_seqs[i]["prefix_len"])
            m4_nll += nl4 * c4
            m4_cnt += c4

            # Mode 5: chat_continuation_wt2 (first 32 words in user turn, continue verbatim in model turn)
            words = eval_passages[i].split()
            pref_txt = " ".join(words[:32])
            cont_txt = " " + " ".join(words[32:])
            u_prompt = build_gemma4_text_chat_prompt(
                processor, f"Continue the following encyclopedia article verbatim:\n\n{pref_txt}"
            )
            p_ids = processor.tokenizer.encode(u_prompt, add_special_tokens=False)
            bos_id = getattr(processor.tokenizer, "bos_token_id", 2) or 2
            if not p_ids or p_ids[0] != int(bos_id):
                p_ids = [int(bos_id)] + p_ids
            b_ids = processor.tokenizer.encode(cont_txt, add_special_tokens=False)[:192]
            if len(b_ids) >= 16:
                cc_inp = torch.tensor([p_ids + b_ids], dtype=torch.long, device=device)
                cc_out = model(input_ids=cc_inp, attention_mask=torch.ones_like(cc_inp), use_cache=False, return_dict=True)
                nl5, _, c5 = _nll_ppl_from_logits(cc_out.logits.float(), cc_inp, start_pos=len(p_ids))
                m5_nll += nl5 * c5
                m5_cnt += c5

    def _pack(tot_nll: float, cnt: int) -> dict[str, Any]:
        mn = tot_nll / max(cnt, 1)
        return {"n_tokens": cnt, "mean_nll": round(mn, 6), "ppl": round(math.exp(min(mn, 80.0)), 4)}

    probe = {
        "n_probe_passages": n_probe,
        "forward_accepts_mm_token_type_ids": has_mm_tti,
        "forward_accepts_token_type_ids": has_tti,
        "max_abs_logit_diff_model_dot_model_vs_full": round(max_diff_m1_m2, 6),
        "max_abs_logit_diff_full_vs_mm_zero": round(max_diff_m2_m3, 6),
        "mode1_raw_bos_model_dot_model": _pack(m1_nll, m1_cnt),
        "mode2_raw_bos_full_forward": _pack(m2_nll, m2_cnt),
        "mode3_raw_bos_mm_zero": _pack(m3_nll, m3_cnt) if m3_cnt > 0 else None,
        "mode4_chat_assistant_wt2": _pack(m4_nll, m4_cnt),
        "mode5_chat_continuation_wt2": _pack(m5_nll, m5_cnt),
    }
    log(
        f"G0b Parity Probe | diff(model.model vs full)={max_diff_m1_m2:.6f} | "
        f"raw_bos PPL={probe['mode2_raw_bos_full_forward']['ppl']} | "
        f"chat_assistant PPL={probe['mode4_chat_assistant_wt2']['ppl']} | "
        f"chat_continuation PPL={probe['mode5_chat_continuation_wt2']['ppl']}"
    )
    return probe


def eval_chat_wt2_full(
    model: nn.Module,
    chat_seqs: list[dict[str, Any]],
    nvml_mon: NVMLPowerMonitor,
    device: torch.device,
    layer_types: list[str],
    ref_hidden: list[torch.Tensor] | None = None,
    ref_routers: list[dict[int, list[int]]] | None = None,
    capture_ref: bool = False,
    capture_all_routing: bool = False,
    pre_call_hook: Any = None,
    max_seqs: int | None = None,
) -> tuple[dict[str, Any], list[torch.Tensor] | None, list[dict[int, list[int]]] | None]:
    """Exact full-vocab KLD & PPL on chat-templated WT2 passages (scoring strictly on passage tokens)."""
    n_use = len(chat_seqs) if max_seqs is None else min(len(chat_seqs), int(max_seqs))
    total_nll = 0.0
    total_kld = 0.0
    total_pred = 0
    kld_per_seq: list[float] = []
    captured_h: list[torch.Tensor] | None = [] if capture_ref else None
    captured_r: list[dict[int, list[int]]] | None = [] if capture_ref else None
    cur_routers: list[dict[int, list[int]]] = []
    all_idx_acc: dict[int, list[torch.Tensor]] = {}
    all_sc_acc: dict[int, list[torch.Tensor]] = {}

    with torch.no_grad():
        for idx in range(n_use):
            if pre_call_hook is not None:
                pre_call_hook()
            item = chat_seqs[idx]
            inp = item["input_ids"].to(device)
            amask = torch.ones_like(inp)
            pref = int(item["prefix_len"])
            s0 = max(pref - 1, 0)
            nvml_mon.add_tokens(int(inp.shape[1]))

            with capture_router_and_vision(model, capture_all_tokens=capture_all_routing) as cap:
                out = model.model(input_ids=inp, attention_mask=amask, use_cache=False, return_dict=True)
            h_body = out.last_hidden_state[:, s0:-1, :]
            if capture_ref and captured_h is not None and captured_r is not None:
                captured_h.append(h_body.detach().to("cpu", dtype=torch.bfloat16))
                captured_r.append(cap["router_top8_last"])
            cur_routers.append(cap["router_top8_last"])

            if capture_all_routing and cap["router_all_indices"] is not None:
                for li, chunks in cap["router_all_indices"].items():
                    all_idx_acc.setdefault(li, []).extend(chunks)
                for li, chunks in cap["router_all_scores"].items():
                    all_sc_acc.setdefault(li, []).extend(chunks)

            logits_q = apply_gemma4_softcap(model.lm_head(h_body), model).float()
            targets = inp[:, s0 + 1 :]
            logp_q = F.log_softmax(logits_q, dim=-1)
            nll = -logp_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            total_nll += float(nll.sum().double().item())
            n_tok = int(targets.numel())
            total_pred += n_tok

            if ref_hidden is not None:
                h_ref = ref_hidden[idx].to(device=device, dtype=h_body.dtype)
                logits_ref = apply_gemma4_softcap(model.lm_head(h_ref), model).float()
                logp_ref = F.log_softmax(logits_ref, dim=-1)
                p_ref = torch.exp(logp_ref)
                kl_tok = torch.sum(p_ref * (logp_ref - logp_q), dim=-1).clamp_min(0.0)
                total_kld += float(kl_tok.sum().double().item())
                kld_per_seq.append(float(kl_tok.mean().item()))

    mean_nll = total_nll / max(total_pred, 1)
    ppl = float(math.exp(min(mean_nll, 80.0)))
    res: dict[str, Any] = {
        "n_passages": n_use,
        "n_predicted_tokens": total_pred,
        "wt2_nll": round(mean_nll, 6),
        "wt2_ppl": round(ppl, 4),
        "wt2_kld_mean": round(total_kld / max(total_pred, 1), 6) if ref_hidden is not None else 0.0,
    }
    if kld_per_seq:
        res["wt2_kld_max"] = round(float(max(kld_per_seq)), 6)

    if ref_routers is not None:
        jaccs, repls, s_repls, f_repls = [], [], [], []
        for idx in range(n_use):
            cmp = compare_router_states(cur_routers[idx], ref_routers[idx], layer_types)
            jaccs.append(cmp["mean_top8_jaccard"])
            repls.append(cmp["mean_top8_replacement_rate"])
            s_repls.append(cmp["sliding_mean_replacement_rate"])
            f_repls.append(cmp["full_mean_replacement_rate"])
        res["clean_router_jaccard_mean"] = round(float(np.mean(jaccs)), 5)
        res["clean_router_replacement_mean"] = round(float(np.mean(repls)), 5)
        res["clean_sliding_replacement_mean"] = round(float(np.mean(s_repls)), 5)
        res["clean_full_replacement_mean"] = round(float(np.mean(f_repls)), 5)
    else:
        res["clean_router_jaccard_mean"] = 1.0
        res["clean_router_replacement_mean"] = 0.0
        res["clean_sliding_replacement_mean"] = 0.0
        res["clean_full_replacement_mean"] = 0.0

    if capture_all_routing:
        res["_all_router_indices"] = {li: torch.cat(v, dim=0).numpy() for li, v in all_idx_acc.items()}
        res["_all_router_scores"] = {li: torch.cat(v, dim=0).numpy() for li, v in all_sc_acc.items()}
    return res, captured_h, captured_r


def eval_raw_wt2_diagnostic(
    model: nn.Module,
    raw_chunks: torch.Tensor,
    nvml_mon: NVMLPowerMonitor,
    device: torch.device,
    ref_hidden: list[torch.Tensor] | None = None,
    capture_ref: bool = False,
) -> tuple[dict[str, Any], list[torch.Tensor] | None]:
    """Secondary continuity diagnostic: raw BOS 512-token WT2 KLD & PPL."""
    n_c = int(raw_chunks.shape[0])
    total_nll = 0.0
    total_kld = 0.0
    total_pred = 0
    captured_h: list[torch.Tensor] | None = [] if capture_ref else None
    with torch.no_grad():
        for idx in range(n_c):
            inp = raw_chunks[idx : idx + 1].to(device)
            nvml_mon.add_tokens(int(inp.shape[1]))
            out = model.model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            h_shift = out.last_hidden_state[:, :-1, :]
            if capture_ref and captured_h is not None:
                captured_h.append(h_shift.detach().to("cpu", dtype=torch.bfloat16))
            logits_q = apply_gemma4_softcap(model.lm_head(h_shift), model).float()
            targets = inp[:, 1:]
            logp_q = F.log_softmax(logits_q, dim=-1)
            nll = -logp_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            total_nll += float(nll.sum().double().item())
            total_pred += int(targets.numel())
            if ref_hidden is not None:
                h_ref = ref_hidden[idx].to(device=device, dtype=h_shift.dtype)
                logits_ref = apply_gemma4_softcap(model.lm_head(h_ref), model).float()
                logp_ref = F.log_softmax(logits_ref, dim=-1)
                p_ref = torch.exp(logp_ref)
                kl_tok = torch.sum(p_ref * (logp_ref - logp_q), dim=-1).clamp_min(0.0)
                total_kld += float(kl_tok.sum().double().item())
    mean_nll = total_nll / max(total_pred, 1)
    return {
        "n_chunks": n_c,
        "n_predicted_tokens": total_pred,
        "raw_wt2_nll": round(mean_nll, 6),
        "raw_wt2_ppl": round(float(math.exp(min(mean_nll, 80.0))), 4),
        "raw_wt2_kld_mean": round(total_kld / max(total_pred, 1), 6) if ref_hidden is not None else 0.0,
    }, captured_h


def eval_exact_prompts(
    model: nn.Module,
    processor: Any,
    nvml_mon: NVMLPowerMonitor,
    device: torch.device,
) -> dict[str, Any]:
    hits = 0
    rows = []
    with torch.no_grad():
        for item in EXACT_CHECK_PROMPTS:
            prompt = build_gemma4_text_chat_prompt(processor, item["prompt"])
            ids = processor.tokenizer.encode(prompt, add_special_tokens=False)
            bos_id = getattr(processor.tokenizer, "bos_token_id", 2) or 2
            if not ids or ids[0] != int(bos_id):
                ids = [int(bos_id)] + ids
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            amask = torch.ones_like(inp)
            seq_len = int(inp.shape[1])
            nvml_mon.add_tokens(seq_len)
            gen_ids = model.generate(
                input_ids=inp,
                attention_mask=amask,
                max_new_tokens=20,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
            new_ids = gen_ids[0, seq_len:]
            nvml_mon.add_tokens(int(new_ids.numel()))
            ans = processor.tokenizer.decode(new_ids.tolist(), skip_special_tokens=True).strip()
            ok = score_ocr_exact(ans, item["expected"])
            if ok:
                hits += 1
            rows.append({"id": item["id"], "expected": item["expected"], "output": ans[:48], "hit": ok})
    return {
        "correct": hits,
        "total": len(EXACT_CHECK_PROMPTS),
        "accuracy": round(hits / max(len(EXACT_CHECK_PROMPTS), 1), 4),
        "rows": rows,
    }


def get_lm_embed_and_norm(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    lm = model.model.language_model
    emb = getattr(lm, "embed_tokens", None)
    if emb is None:
        emb = model.get_input_embeddings()
    norm = getattr(lm, "norm")
    return emb, norm


def build_dream_datasets(
    model: nn.Module,
    processor: Any,
    cal_passages: list[str],
    eval_passages: list[str],
    device: torch.device,
    seed: int,
    n_cal_per_mode: int = 4,
    n_eval_per_mode: int = 4,
    seq_len: int = 160,
    adv_n_chunks: int = 4,
    adv_eps_rel: float = 0.05,
) -> dict[str, Any]:
    """Build disjoint synthetic off-manifold dream cal/eval sets and 5% RMS WT2 embed perturbations."""
    emb_mod, _norm = get_lm_embed_and_norm(model)
    vocab_size = int(emb_mod.weight.shape[0])
    hidden_size = int(emb_mod.weight.shape[1])

    cal_tok_list = []
    for p in cal_passages[:4]:
        ids = processor.tokenizer.encode(p, add_special_tokens=False)[:seq_len]
        if len(ids) >= 32:
            cal_tok_list.append(torch.tensor([ids], dtype=torch.long))
    with torch.no_grad():
        # Calls Gemma4TextScaledWordEmbedding.forward -> already includes sqrt(hidden_size) scale
        s_emb = emb_mod(cal_tok_list[0].to(device)).float()
        emb_rms = float(s_emb.pow(2).mean().sqrt().item())
        del s_emb

    def _make_set(s_tok: int, s_emb_seed: int, n_per: int) -> list[dict[str, Any]]:
        gt = torch.Generator(device="cpu")
        gt.manual_seed(s_tok)
        ge = torch.Generator(device="cpu")
        ge.manual_seed(s_emb_seed)
        items: list[dict[str, Any]] = []
        for _ in range(n_per):
            ids = torch.randint(16, min(vocab_size, 150000), (1, seq_len), generator=gt, dtype=torch.long)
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
    for p in eval_passages[:adv_n_chunks]:
        ids = processor.tokenizer.encode(p, add_special_tokens=False)[:seq_len]
        t_ids = torch.tensor([ids], dtype=torch.long)
        delta = (
            torch.randn((1, len(ids), hidden_size), generator=g_adv, dtype=torch.float32)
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
    model: nn.Module,
    dream_bundle: dict[str, Any],
    nvml_mon: NVMLPowerMonitor,
    device: torch.device,
) -> dict[str, Any]:
    """Measure OOD depth amplification (DreamAmp, l29/l0) and 5% RMS perturbation gain (AdvAmp)."""
    emb_mod, norm_mod = get_lm_embed_and_norm(model)
    layers = model.model.language_model.layers
    first_layer = layers[0]
    last_layer = layers[-1]

    def _run_capture(
        input_ids: torch.Tensor,
        override_embeds: torch.Tensor | None = None,
        add_delta_embeds: torch.Tensor | None = None,
        capture_routers: bool = False,
    ) -> dict[str, Any]:
        cap: dict[str, Any] = {"emb": None, "l0": None, "l29": None, "norm": None, "routers": {}}
        handles = []

        def _emb_hook(_m: nn.Module, _i: Any, out: torch.Tensor) -> torch.Tensor:
            if override_embeds is not None:
                y = override_embeds.to(device=out.device, dtype=out.dtype)
            elif add_delta_embeds is not None:
                y = out + add_delta_embeds.to(device=out.device, dtype=out.dtype)
            else:
                y = out
            cap["emb"] = y.detach().float()
            return y

        def _t0(o: Any) -> torch.Tensor:
            return (o[0] if isinstance(o, tuple) else o).detach().float()

        handles.append(emb_mod.register_forward_hook(_emb_hook))
        handles.append(first_layer.register_forward_hook(lambda _m, _i, o: cap.__setitem__("l0", _t0(o))))
        handles.append(last_layer.register_forward_hook(lambda _m, _i, o: cap.__setitem__("l29", _t0(o))))
        handles.append(norm_mod.register_forward_hook(lambda _m, _i, o: cap.__setitem__("norm", _t0(o))))
        if capture_routers:
            for li, lay in enumerate(layers):
                rtr = getattr(lay, "router", None)
                if rtr is None:
                    continue

                def _mk(idx: int):
                    def _rh(_m: nn.Module, _i: Any, o: tuple[torch.Tensor, ...]) -> None:
                        idx_2d = o[2].detach().reshape(-1, o[2].shape[-1])
                        cap["routers"][idx] = idx_2d.to(torch.int16).cpu()
                    return _rh

                handles.append(rtr.register_forward_hook(_mk(li)))
        try:
            inp_dev = input_ids.to(device)
            nvml_mon.add_tokens(int(inp_dev.shape[1]))
            out = model(input_ids=inp_dev, attention_mask=torch.ones_like(inp_dev), use_cache=False, logits_to_keep=32)
            cap["logp"] = F.log_softmax(out.logits[0].float(), dim=-1).cpu()
        finally:
            for h in handles:
                h.remove()
        return cap

    acc: dict[str, dict[str, float]] = {
        "all": {"emb_sq": 0.0, "l0_sq": 0.0, "l29_sq": 0.0, "norm_sq": 0.0, "n": 0.0},
        "random_tokens": {"emb_sq": 0.0, "l0_sq": 0.0, "l29_sq": 0.0, "norm_sq": 0.0, "n": 0.0},
        "gaussian_embeds": {"emb_sq": 0.0, "l0_sq": 0.0, "l29_sq": 0.0, "norm_sq": 0.0, "n": 0.0},
    }
    with torch.no_grad():
        for item in dream_bundle["dream_eval"]:
            c = _run_capture(item["input_ids"], override_embeds=item["embeds"])
            e_sq = float((c["emb"] ** 2).sum().double().item())
            l0_sq = float((c["l0"] ** 2).sum().double().item())
            l29_sq = float((c["l29"] ** 2).sum().double().item())
            n_sq = float((c["norm"] ** 2).sum().double().item())
            for b in ("all", item["mode"]):
                acc[b]["emb_sq"] += e_sq
                acc[b]["l0_sq"] += l0_sq
                acc[b]["l29_sq"] += l29_sq
                acc[b]["norm_sq"] += n_sq
                acc[b]["n"] += float(c["norm"].numel())

        adv_l0_sq = 0.0
        adv_l29_sq = 0.0
        adv_n_diff_sq = 0.0
        adv_n_base_sq = 0.0
        adv_inp_sq = 0.0
        adv_kls: list[float] = []
        adv_flips: list[float] = []
        for item in dream_bundle["adv_items"]:
            cc = _run_capture(item["input_ids"], capture_routers=True)
            cp = _run_capture(item["input_ids"], add_delta_embeds=item["delta_emb"], capture_routers=True)
            adv_l0_sq += float(((cp["l0"] - cc["l0"]) ** 2).sum().double().item())
            adv_l29_sq += float(((cp["l29"] - cc["l29"]) ** 2).sum().double().item())
            adv_n_diff_sq += float(((cp["norm"] - cc["norm"]) ** 2).sum().double().item())
            adv_n_base_sq += float((cc["norm"] ** 2).sum().double().item())
            df = item["delta_emb"].float()
            adv_inp_sq += float((df * df).sum().double().item())
            p_c = torch.exp(cc["logp"])
            kl_v = float(torch.sum(p_c * (cc["logp"] - cp["logp"]), dim=-1).clamp_min(0.0).mean().item())
            adv_kls.append(kl_v)
            layer_flips = []
            for li in cc["routers"]:
                rc = cc["routers"][li].numpy()
                rp = cp["routers"][li].numpy()
                n_t = min(rc.shape[0], rp.shape[0])
                fl = 0.0
                for t in range(n_t):
                    fl += 1.0 - (len(set(rc[t].tolist()) & set(rp[t].tolist())) / max(rc.shape[1], 1))
                layer_flips.append(fl / max(n_t, 1))
            adv_flips.append(float(np.mean(layer_flips)))

    def _sum_dream(b: dict[str, float]) -> dict[str, float]:
        return {
            "l29_over_l0": round(math.sqrt(b["l29_sq"] / max(b["l0_sq"], 1e-12)), 6),
            "l29_over_embed": round(math.sqrt(b["l29_sq"] / max(b["emb_sq"], 1e-12)), 6),
            "post_norm_rms": round(math.sqrt(b["norm_sq"] / max(b["n"], 1.0)), 6),
        }

    all_d = _sum_dream(acc["all"])
    return {
        "dream_amp_l29_over_l0": all_d["l29_over_l0"],
        "dream_amp_l29_over_embed": all_d["l29_over_embed"],
        "dream_by_mode": {
            "random_tokens": _sum_dream(acc["random_tokens"]),
            "gaussian_embeds": _sum_dream(acc["gaussian_embeds"]),
        },
        "adv_amp_l29_over_l0": round(math.sqrt(adv_l29_sq / max(adv_l0_sq, 1e-12)), 6),
        "adv_amp_l29_over_delta": round(math.sqrt(adv_l29_sq / max(adv_inp_sq, 1e-12)), 6),
        "adv_amp_post_norm_ratio": round(math.sqrt(adv_n_diff_sq / max(adv_n_base_sq, 1e-12)), 6),
        "adv_logit_kl": round(float(np.mean(adv_kls)), 6),
        "adv_router_flip_rate": round(float(np.mean(adv_flips)), 5),
    }


def eval_image_suite(
    model: nn.Module,
    processor: Any,
    nvml_mon: NVMLPowerMonitor,
    tasks: list[dict[str, Any]],
    device: torch.device,
    layer_types: list[str],
    image_transform: Any = None,
    ref_logprobs: dict[str, torch.Tensor] | None = None,
    ref_routers: dict[str, dict[int, list[int]]] | None = None,
    capture_ref: bool = False,
    adapter: Any = None,
    vctrl_tracker: dict[str, Any] | None = None,
    max_new_tokens: int = 24,
) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None, dict[str, dict[int, list[int]]] | None]:
    """Evaluate OCR/visual tasks with exact generation accuracy, next-token KL, erank, router churn, & Schmitt state."""
    cap_lp: dict[str, torch.Tensor] | None = {} if capture_ref else None
    cap_rtr: dict[str, dict[int, list[int]]] | None = {} if capture_ref else None
    per_task: list[dict[str, Any]] = []
    n_correct = 0
    n_latched = 0
    kls, eranks, frobs, sp_lt4s, rtr_repls = [], [], [], [], []
    frob_ratios, rel_deltas, g_vis_list, sch_scores = [], [], [], []

    with torch.no_grad():
        for task in tasks:
            if vctrl_tracker is not None:
                vctrl_tracker.clear()
            raw_img = task["image"]
            img_u8 = image_transform(raw_img) if image_transform is not None else raw_img
            spec = compute_spectral_profile(img_u8)
            sp_lt4s.append(spec["fft_high_frac_lt4px"])

            raw_t = rgb_u8_to_tensor01(raw_img, device) if adapter is not None else None
            flt_t = rgb_u8_to_tensor01(img_u8, device) if adapter is not None else None

            inputs = build_gemma4_image_inputs(processor, img_u8, task["question"], device)
            prompt_len = int(inputs["input_ids"].shape[1])
            nvml_mon.add_tokens(prompt_len)

            if adapter is not None:
                adapter.reset_state()
                adapter.set_current_image_tensors(raw_t, flt_t)
            with capture_router_and_vision(model) as cap:
                out = model(**inputs, use_cache=False, logits_to_keep=1, return_dict=True)
            lp = F.log_softmax(out.logits[0, -1, :].float(), dim=-1).cpu()
            vgeom = cap["vision_geom"] or {"erank": 0.0, "frob_norm": 0.0}

            if adapter is not None:
                adapter.reset_state()
                adapter.set_current_image_tensors(raw_t, flt_t)
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
            new_toks = gen_ids[0, prompt_len:]
            nvml_mon.add_tokens(int(new_toks.numel()))
            gen_text = processor.tokenizer.decode(new_toks, skip_special_tokens=True).strip()
            ok = score_ocr_exact(gen_text, task["expected"])
            if ok:
                n_correct += 1

            tname = task["name"]
            if capture_ref and cap_lp is not None and cap_rtr is not None:
                cap_lp[tname] = lp
                cap_rtr[tname] = cap["router_top8_last"]

            kl_val = 0.0
            if ref_logprobs is not None and tname in ref_logprobs:
                kl_val = kl_from_logprobs(ref_logprobs[tname], lp)
                kls.append(kl_val)

            r_repl = 0.0
            if ref_routers is not None and tname in ref_routers:
                cmp = compare_router_states(cap["router_top8_last"], ref_routers[tname], layer_types)
                r_repl = cmp["mean_top8_replacement_rate"]
                rtr_repls.append(r_repl)

            eranks.append(vgeom["erank"])
            frobs.append(vgeom["frob_norm"])

            entry: dict[str, Any] = {
                "name": tname,
                "expected": task["expected"],
                "generated": gen_text[:80],
                "correct": ok,
                "kl_vs_ref": round(kl_val, 5),
                "erank": vgeom["erank"],
                "frob_norm": vgeom["frob_norm"],
                "sp_lt4px": spec["fft_high_frac_lt4px"],
                "router_repl": round(r_repl, 5),
            }
            if vctrl_tracker is not None and "frob_ratio" in vctrl_tracker:
                fr = float(vctrl_tracker["frob_ratio"])
                rd = float(vctrl_tracker["rel_delta_frob"])
                gv = float(vctrl_tracker["g_vis"])
                lt = bool(vctrl_tracker.get("latched", False))
                sc = float(vctrl_tracker.get("schmitt_max_score", 0.0))
                if lt:
                    n_latched += 1
                frob_ratios.append(fr)
                rel_deltas.append(rd)
                g_vis_list.append(gv)
                sch_scores.append(sc)
                entry["vctrl_frob_ratio"] = round(fr, 5)
                entry["vctrl_rel_delta_frob"] = round(rd, 5)
                entry["vctrl_g_vis"] = round(gv, 5)
                entry["vctrl_latched"] = lt
                entry["vctrl_schmitt_max_score"] = round(sc, 4)
            per_task.append(entry)

    summary: dict[str, Any] = {
        "n_tasks": len(tasks),
        "n_correct": n_correct,
        "accuracy": round(n_correct / max(len(tasks), 1), 4),
        "mean_kl_vs_ref": round(float(np.mean(kls)), 5) if kls else 0.0,
        "mean_erank": round(float(np.mean(eranks)), 4) if eranks else 0.0,
        "mean_frob_norm": round(float(np.mean(frobs)), 4) if frobs else 0.0,
        "mean_sp_lt4px": round(float(np.mean(sp_lt4s)), 5) if sp_lt4s else 0.0,
        "mean_router_repl": round(float(np.mean(rtr_repls)), 5) if rtr_repls else 0.0,
        "per_task": per_task,
    }
    if frob_ratios:
        summary["n_latched"] = n_latched
        summary["benign_latch_rate"] = round(n_latched / max(len(tasks), 1), 4)
        summary["max_frob_ratio"] = round(float(max(frob_ratios)), 5)
        summary["max_rel_delta_frob"] = round(float(max(rel_deltas)), 5)
        summary["mean_g_vis"] = round(float(np.mean(g_vis_list)), 5)
        summary["max_schmitt_score"] = round(float(max(sch_scores)), 4)
    return summary, cap_lp, cap_rtr


# ---------------------------------------------------------------------------
# 1-Pass Calibration Hessians, Routing Matrices & 90-Site H-Orthogonal REM
# ---------------------------------------------------------------------------


def collect_onepass_cal_and_rem(
    model: nn.Module,
    processor: Any,
    nvml_mon: NVMLPowerMonitor,
    mod_info: dict[str, Any],
    cal_chat_seqs: list[dict[str, Any]],
    cal_nat_images: list[np.ndarray],
    dream_bundle: dict[str, Any],
    device: torch.device,
    seed: int = 42,
    rem_k: int = 64,
    prot_rank: int = 512,
) -> dict[str, Any]:
    """1-pass Hessian collection (30 MoE + 30 dense MLP + 305 attn/vis) + routing + 90-site H-orth V_REM."""
    t0 = time.monotonic()
    name_to_mod = dict(model.named_modules())
    layers = model.model.language_model.layers

    moe_h: dict[int, torch.Tensor] = {}
    moe_n: dict[int, int] = {}
    dense_h: dict[int, torch.Tensor] = {}
    dense_n: dict[int, int] = {}
    lin_h: dict[str, torch.Tensor] = {}
    lin_n: dict[str, int] = {}
    cal_rtr_idx: dict[int, list[torch.Tensor]] = {}
    cal_rtr_sc: dict[int, list[torch.Tensor]] = {}

    def _accum_gram(store_h: dict[Any, torch.Tensor], store_n: dict[Any, int], key: Any, x_t: torch.Tensor) -> None:
        xf = x_t.detach().reshape(-1, x_t.shape[-1]).float()
        gram = (xf.t() @ xf).cpu()
        if key not in store_h:
            store_h[key] = gram
            store_n[key] = int(xf.shape[0])
        else:
            store_h[key] += gram
            store_n[key] += int(xf.shape[0])

    # 1. Text pass over 16 disjoint chat-templated WT2 validation passages
    handles = []
    for li in mod_info["expert_layer_indices"]:
        lay = layers[li]
        handles.append(
            lay.experts.register_forward_pre_hook(lambda _m, inp, k=li: _accum_gram(moe_h, moe_n, k, inp[0]))
        )
        # Separate pre-feedforward layernorm feeds parallel dense layer.mlp!
        handles.append(
            lay.mlp.register_forward_pre_hook(lambda _m, inp, k=li: _accum_gram(dense_h, dense_n, k, inp[0]))
        )

        def _mk_r(idx_l: int):
            def _rh(_m: nn.Module, _i: Any, o: tuple[torch.Tensor, ...]) -> None:
                cal_rtr_idx.setdefault(idx_l, []).append(o[2].detach().reshape(-1, o[2].shape[-1]).to(torch.int16).cpu())
                cal_rtr_sc.setdefault(idx_l, []).append(o[1].detach().reshape(-1, o[1].shape[-1]).float().cpu())
            return _rh

        handles.append(lay.router.register_forward_hook(_mk_r(li)))

    for m_name in mod_info["text_attn_linear_names"]:
        mod = name_to_mod[m_name]
        handles.append(mod.register_forward_pre_hook(lambda _m, inp, k=m_name: _accum_gram(lin_h, lin_n, k, inp[0])))

    try:
        with torch.no_grad():
            for item in cal_chat_seqs:
                inp = item["input_ids"].to(device)
                nvml_mon.add_tokens(int(inp.shape[1]))
                _ = model.model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
    finally:
        for h in handles:
            h.remove()

    # 2. Disjoint visual calibration (16 clean natural images -> vision tower + embed_vision)
    vis_handles = []
    for m_name in mod_info["vision_linear_names"]:
        mod = name_to_mod[m_name]
        vis_handles.append(
            mod.register_forward_pre_hook(lambda _m, inp, k=m_name: _accum_gram(lin_h, lin_n, k, inp[0]))
        )
    try:
        with torch.no_grad():
            for img_u8 in cal_nat_images:
                inputs = build_gemma4_image_inputs(processor, img_u8, "Describe the visual texture briefly.", device)
                nvml_mon.add_tokens(int(inputs["input_ids"].shape[1]))
                _ = model.get_image_features(
                    pixel_values=inputs["pixel_values"],
                    image_position_ids=inputs["image_position_ids"],
                )
    finally:
        for h in vis_handles:
            h.remove()

    for li in list(moe_h.keys()):
        moe_h[li] = moe_h[li] / max(moe_n[li], 1)
    for li in list(dense_h.keys()):
        dense_h[li] = dense_h[li] / max(dense_n[li], 1)
    for mn in list(lin_h.keys()):
        lin_h[mn] = lin_h[mn] / max(lin_n[mn], 1)

    # 3. Collect off-manifold dream calibration activations at all 90 sites (30 exp + 30 dense + 30 attn)
    emb_mod, _ = get_lm_embed_and_norm(model)
    dream_exp: dict[int, list[torch.Tensor]] = {li: [] for li in mod_info["expert_layer_indices"]}
    dream_dense: dict[int, list[torch.Tensor]] = {li: [] for li in mod_info["expert_layer_indices"]}
    dream_attn: dict[int, list[torch.Tensor]] = {li: [] for li in mod_info["expert_layer_indices"]}

    cur_override: list[torch.Tensor | None] = [None]
    d_handles = []

    def _emb_ov(_m: nn.Module, _i: Any, out: torch.Tensor) -> torch.Tensor:
        if cur_override[0] is not None:
            return cur_override[0].to(device=out.device, dtype=out.dtype)
        return out

    d_handles.append(emb_mod.register_forward_hook(_emb_ov))
    for li in mod_info["expert_layer_indices"]:
        lay = layers[li]
        d_handles.append(
            lay.experts.register_forward_pre_hook(
                lambda _m, inp, k=li: dream_exp[k].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float16).cpu())
            )
        )
        d_handles.append(
            lay.mlp.register_forward_pre_hook(
                lambda _m, inp, k=li: dream_dense[k].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float16).cpu())
            )
        )
        d_handles.append(
            lay.self_attn.q_proj.register_forward_pre_hook(
                lambda _m, inp, k=li: dream_attn[k].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float16).cpu())
            )
        )

    try:
        with torch.no_grad():
            for item in dream_bundle["dream_cal"]:
                cur_override[0] = item["embeds"]
                inp = item["input_ids"].to(device)
                nvml_mon.add_tokens(int(inp.shape[1]))
                _ = model.model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
    finally:
        cur_override[0] = None
        for h in d_handles:
            h.remove()

    # 4. Extract exact rank-64 H-orthogonal V_REM + matched nulls at all 90 sites
    v_rem_exp: dict[int, torch.Tensor] = {}
    v_rr_exp: dict[int, torch.Tensor] = {}
    v_raw_exp: dict[int, torch.Tensor] = {}

    v_rem_dense: dict[int, torch.Tensor] = {}
    v_rr_dense: dict[int, torch.Tensor] = {}
    v_raw_dense: dict[int, torch.Tensor] = {}

    v_rem_attn_by_lin: dict[str, torch.Tensor] = {}
    v_rr_attn_by_lin: dict[str, torch.Tensor] = {}
    v_raw_attn_by_lin: dict[str, torch.Tensor] = {}

    orth_leaks: list[float] = []
    cal_leaks_rem: list[float] = []
    cal_leaks_raw: list[float] = []
    prot_caps: list[float] = []

    with torch.no_grad():
        for li in mod_info["expert_layer_indices"]:
            # Site A: MoE experts (H_exp[li])
            h_e = moe_h[li].to(device=device, dtype=torch.float32)
            u_e, cap_e = compute_fast_protected_subspace(h_e, rank=prot_rank, seed_int=seed + 100 + li)
            x_e = torch.cat(dream_exp[li], dim=0).to(device=device, dtype=torch.float32)
            r_e = compute_fast_rem_subspace_from_activations(
                x_e, u_e, h_e, max_k=rem_k, null_seed=seed + 1000 + li
            )
            v_rem_exp[li] = r_e["v_rem"]
            v_rr_exp[li] = r_e["v_rand_rem"]
            v_raw_exp[li] = r_e["v_rand_raw"]
            orth_leaks.append(r_e["orth_leak"])
            cal_leaks_rem.append(r_e["cal_leak_rem"])
            cal_leaks_raw.append(r_e["cal_leak_rand_raw"])
            prot_caps.append(cap_e)

            # Site B: Parallel dense MLP (H_dense[li] — separate pre_feedforward_layernorm!)
            h_d = dense_h[li].to(device=device, dtype=torch.float32)
            u_d, cap_d = compute_fast_protected_subspace(h_d, rank=prot_rank, seed_int=seed + 200 + li)
            x_d = torch.cat(dream_dense[li], dim=0).to(device=device, dtype=torch.float32)
            r_d = compute_fast_rem_subspace_from_activations(
                x_d, u_d, h_d, max_k=rem_k, null_seed=seed + 2000 + li
            )
            v_rem_dense[li] = r_d["v_rem"]
            v_rr_dense[li] = r_d["v_rand_rem"]
            v_raw_dense[li] = r_d["v_rand_raw"]
            orth_leaks.append(r_d["orth_leak"])
            cal_leaks_rem.append(r_d["cal_leak_rem"])
            cal_leaks_raw.append(r_d["cal_leak_rand_raw"])
            prot_caps.append(cap_d)

            # Site C: Text attention q/k/v (H_lin[q_proj])
            q_name = f"model.language_model.layers.{li}.self_attn.q_proj"
            h_a = lin_h[q_name].to(device=device, dtype=torch.float32)
            u_a, cap_a = compute_fast_protected_subspace(h_a, rank=prot_rank, seed_int=seed + 300 + li)
            x_a = torch.cat(dream_attn[li], dim=0).to(device=device, dtype=torch.float32)
            r_a = compute_fast_rem_subspace_from_activations(
                x_a, u_a, h_a, max_k=rem_k, null_seed=seed + 3000 + li
            )
            for p_suf in ("q_proj", "k_proj", "v_proj"):
                ln = f"model.language_model.layers.{li}.self_attn.{p_suf}"
                if ln in name_to_mod:
                    v_rem_attn_by_lin[ln] = r_a["v_rem"]
                    v_rr_attn_by_lin[ln] = r_a["v_rand_rem"]
                    v_raw_attn_by_lin[ln] = r_a["v_rand_raw"]
            orth_leaks.append(r_a["orth_leak"])
            cal_leaks_rem.append(r_a["cal_leak_rem"])
            cal_leaks_raw.append(r_a["cal_leak_rand_raw"])
            prot_caps.append(cap_a)

    max_orth = float(max(orth_leaks)) if orth_leaks else 0.0
    require(max_orth <= 1e-4, f"90-site REM orthogonality leak too large: {max_orth}")
    torch.cuda.empty_cache()

    rem_summary = {
        "n_sites": len(orth_leaks),
        "n_exp_sites": len(v_rem_exp),
        "n_dense_mlp_sites": len(v_rem_dense),
        "n_attn_sites": len(mod_info["expert_layer_indices"]),
        "rem_rank_k": rem_k,
        "protected_rank": prot_rank,
        "mean_protected_trace_capture": round(float(np.mean(prot_caps)), 5),
        "max_orth_leak": float(f"{max_orth:.3e}"),
        "mean_cal_leak_rem": round(float(np.mean(cal_leaks_rem)), 6),
        "mean_cal_leak_rand_raw": round(float(np.mean(cal_leaks_raw)), 6),
        "cal_secs": round(time.monotonic() - t0, 2),
    }
    log(
        f"1-pass cal + {rem_summary['n_sites']}-site REM DONE in {rem_summary['cal_secs']}s | "
        f"max_orth_leak={rem_summary['max_orth_leak']:.2e} | "
        f"cal_leak rem={rem_summary['mean_cal_leak_rem']:.5f} vs rand_raw={rem_summary['mean_cal_leak_rand_raw']:.5f}"
    )
    return {
        "moe_hessians": moe_h,
        "dense_hessians": dense_h,
        "lin_hessians": lin_h,
        "cal_router_indices": {li: torch.cat(v, dim=0).numpy() for li, v in cal_rtr_idx.items()},
        "cal_router_scores": {li: torch.cat(v, dim=0).numpy() for li, v in cal_rtr_sc.items()},
        "v_rem_exp": v_rem_exp,
        "v_rand_rem_exp": v_rr_exp,
        "v_rand_raw_exp": v_raw_exp,
        "v_rem_dense": v_rem_dense,
        "v_rand_rem_dense": v_rr_dense,
        "v_rand_raw_dense": v_raw_dense,
        "v_rem_attn": v_rem_attn_by_lin,
        "v_rand_rem_attn": v_rr_attn_by_lin,
        "v_rand_raw_attn": v_raw_attn_by_lin,
        "rem_summary": rem_summary,
    }


# ---------------------------------------------------------------------------
# Adaptive RAM/NVMe Backup & Restore + Unified In-Place Quantization / REM
# ---------------------------------------------------------------------------


def _fadvise_dontneed(path: Path) -> None:
    """Hint Linux kernel to evict raw NVMe backup pages from cgroup page cache."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def backup_all_tracked_weights(
    model: nn.Module,
    mod_info: dict[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    """Backup experts (raw NVMe binary + mmap when cgroup RAM <180 GiB and NVMe >=60 GiB), linears, dense MLPs, & routers."""
    avail_gib = get_host_mem_available_gib()
    work_dir.mkdir(parents=True, exist_ok=True)
    disk_free_gib = shutil.disk_usage(work_dir).free / float(1024 ** 3)
    use_disk = (disk_free_gib >= 60.0) and ((avail_gib <= 0.0) or (avail_gib < 180.0))
    name_to_mod = dict(model.named_modules())

    backup_linears: dict[str, torch.Tensor] = {}
    for m_name in (
        mod_info["attn_vis_linear_names"]
        + mod_info["dense_mlp_linear_names"]
        + mod_info["router_proj_names"]
    ):
        backup_linears[m_name] = name_to_mod[m_name].weight.detach().to("cpu").clone()

    backup_experts: dict[int, Any] = {}
    disk_dir: Path | None = None
    if use_disk:
        disk_dir = work_dir / "experts_bf16_backup"
        disk_dir.mkdir(parents=True, exist_ok=True)
        log(
            f"Cgroup/Host RAM available={avail_gib:.1f} GiB | work_dir free={disk_free_gib:.1f} GiB "
            f"-> storing 42.6 GiB expert BF16 backup as raw NVMe mmap files"
        )
    else:
        log(
            f"Cgroup/Host RAM available={avail_gib:.1f} GiB | work_dir free={disk_free_gib:.1f} GiB "
            f"-> storing expert BF16 backup in host RAM"
        )

    for l_idx in mod_info["expert_layer_indices"]:
        exp = model.model.language_model.layers[l_idx].experts
        gu_cpu = exp.gate_up_proj.detach().to("cpu").contiguous()
        dn_cpu = exp.down_proj.detach().to("cpu").contiguous()
        if use_disk and disk_dir is not None:
            gu_fp = disk_dir / f"layer_{l_idx:02d}_gu.bin"
            dn_fp = disk_dir / f"layer_{l_idx:02d}_dn.bin"
            gu_u8 = gu_cpu.view(torch.uint8)
            dn_u8 = dn_cpu.view(torch.uint8)
            with open(gu_fp, "wb") as fh:
                fh.write(memoryview(gu_u8.numpy()))
            with open(dn_fp, "wb") as fh:
                fh.write(memoryview(dn_u8.numpy()))
            _fadvise_dontneed(gu_fp)
            _fadvise_dontneed(dn_fp)
            backup_experts[l_idx] = (
                gu_fp, tuple(gu_cpu.shape), gu_cpu.dtype, int(gu_u8.numel()),
                dn_fp, tuple(dn_cpu.shape), dn_cpu.dtype, int(dn_u8.numel()),
            )
            del gu_cpu, dn_cpu, gu_u8, dn_u8
        else:
            backup_experts[l_idx] = (gu_cpu.clone(), dn_cpu.clone())

    gc.collect()
    return {
        "use_disk": use_disk,
        "disk_dir": disk_dir,
        "linears": backup_linears,
        "experts": backup_experts,
    }


def load_expert_backup_layer(backup: dict[str, Any], l_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    entry = backup["experts"][l_idx]
    if backup["use_disk"]:
        gu_fp, gu_sh, gu_dt, gu_nb, dn_fp, dn_sh, dn_dt, dn_nb = entry
        gu_t = torch.from_file(str(gu_fp), shared=False, size=gu_nb, dtype=torch.uint8).view(gu_dt).view(gu_sh)
        dn_t = torch.from_file(str(dn_fp), shared=False, size=dn_nb, dtype=torch.uint8).view(dn_dt).view(dn_sh)
        return gu_t, dn_t
    return entry


def release_expert_backup_layer_pages(backup: dict[str, Any], l_idx: int) -> None:
    if backup.get("use_disk"):
        entry = backup["experts"][l_idx]
        _fadvise_dontneed(entry[0])
        _fadvise_dontneed(entry[4])


def restore_linear_weights_only(
    model: nn.Module,
    backup: dict[str, Any],
) -> None:
    """Fast restore of non-expert linear weights (attn/vis, dense MLPs, routers; ~4.1 GiB in RAM)."""
    name_to_mod = dict(model.named_modules())
    with torch.no_grad():
        for m_name, w_cpu in backup["linears"].items():
            mod = name_to_mod[m_name]
            mod.weight.data.copy_(w_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))
    torch.cuda.synchronize()


def restore_all_tracked_weights(
    model: nn.Module,
    mod_info: dict[str, Any],
    backup: dict[str, Any],
) -> None:
    name_to_mod = dict(model.named_modules())
    with torch.no_grad():
        for m_name, w_cpu in backup["linears"].items():
            mod = name_to_mod[m_name]
            mod.weight.data.copy_(w_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))
        for l_idx in mod_info["expert_layer_indices"]:
            exp = model.model.language_model.layers[l_idx].experts
            gu_cpu, dn_cpu = load_expert_backup_layer(backup, l_idx)
            exp.gate_up_proj.data.copy_(gu_cpu.to(device=exp.gate_up_proj.device, dtype=exp.gate_up_proj.dtype))
            exp.down_proj.data.copy_(dn_cpu.to(device=exp.down_proj.device, dtype=exp.down_proj.dtype))
            del gu_cpu, dn_cpu
            release_expert_backup_layer_pages(backup, l_idx)
    torch.cuda.synchronize()


def cleanup_backup(backup: dict[str, Any]) -> None:
    disk_dir = backup.get("disk_dir")
    backup.clear()
    if disk_dir is not None and Path(disk_dir).exists():
        shutil.rmtree(disk_dir, ignore_errors=True)


def build_rotated_factor_caches(
    lin_hessians: dict[str, torch.Tensor],
    moe_hessians: dict[int, torch.Tensor],
    target_linear_names: list[str],
    expert_layer_indices: list[int],
    device: torch.device,
    q_gu: torch.Tensor | None = None,
    q_lin_by_dim: dict[int, torch.Tensor] | None = None,
    a_rel: float = 0.15,
    drq_beta: float = 0.10,
) -> tuple[dict[int, dict[str, Any] | None], dict[str, dict[str, Any] | None]]:
    """Precompute PC-WSC Cholesky and DRQ Tikhonov factors for raw or rotated Q^T H Q."""
    exp_cache: dict[int, dict[str, Any] | None] = {}
    for li in expert_layer_indices:
        h = moe_hessians[li].to(device=device, dtype=torch.float32)
        if q_gu is not None:
            qd = q_gu.to(device=device, dtype=torch.float32)
            h = torch.matmul(qd.t(), torch.matmul(h, qd))
        chol_inv, mean_diag = build_pcwsc_chol(h, a_rel=a_rel)
        if chol_inv is not None:
            h_norm, l_c = build_tikhonov_factor(h, beta=drq_beta)
            exp_cache[li] = {
                "chol_inv": chol_inv.cpu(),
                "h_norm": h_norm.cpu() if h_norm is not None else None,
                "l_c": l_c.cpu() if l_c is not None else None,
                "mean_diag": mean_diag,
            }
        else:
            exp_cache[li] = None

    lin_cache: dict[str, dict[str, Any] | None] = {}
    for m_name in target_linear_names:
        if m_name not in lin_hessians:
            lin_cache[m_name] = None
            continue
        h = lin_hessians[m_name].to(device=device, dtype=torch.float32)
        cols = int(h.shape[0])
        if q_lin_by_dim is not None and cols in q_lin_by_dim:
            qd = q_lin_by_dim[cols].to(device=device, dtype=torch.float32)
            h = torch.matmul(qd.t(), torch.matmul(h, qd))
        chol_inv, mean_diag = build_pcwsc_chol(h, a_rel=a_rel)
        if chol_inv is not None:
            h_norm, l_c = build_tikhonov_factor(h, beta=drq_beta)
            lin_cache[m_name] = {
                "chol_inv": chol_inv.cpu(),
                "h_norm": h_norm.cpu() if h_norm is not None else None,
                "l_c": l_c.cpu() if l_c is not None else None,
                "mean_diag": mean_diag,
            }
        else:
            lin_cache[m_name] = None

    torch.cuda.empty_cache()
    return exp_cache, lin_cache


def apply_rem_to_dense_mlp(
    model: nn.Module,
    mod_info: dict[str, Any],
    backup: dict[str, Any],
    v_dense: dict[int, torch.Tensor],
    eps: float,
    k: int = 64,
) -> None:
    """Apply H-orthogonal REM contraction to all 30 parallel dense MLPs (gate_proj & up_proj)."""
    name_to_mod = dict(model.named_modules())
    with torch.no_grad():
        for l_idx in mod_info["expert_layer_indices"]:
            v_mat = v_dense[l_idx]
            for suf in ("gate_proj", "up_proj"):
                mn = f"model.language_model.layers.{l_idx}.mlp.{suf}"
                mod = name_to_mod[mn]
                w_dev = backup["linears"][mn].to(device=mod.weight.device, dtype=mod.weight.dtype)
                mod.weight.data.copy_(apply_rem_contraction_matrix(w_dev, v_mat, eps=eps, k=k))
    torch.cuda.synchronize()


def quantize_experts_inplace_v2(
    model: nn.Module,
    mod_info: dict[str, Any],
    backup: dict[str, Any],
    mode: str,
    factors_cache: dict[int, dict[str, Any] | None] | None = None,
    bits: int = 4,
    group_size: int = 128,
    down_mse_clip: bool = False,
    q_gu: torch.Tensor | None = None,
    q_dn: torch.Tensor | None = None,
    rem_v_exp: dict[int, torch.Tensor] | None = None,
    rem_eps: float = 0.0,
    rem_k: int = 64,
    wt_m_exp: dict[int, torch.Tensor] | None = None,
    wt_gamma: float = 1.0,
    torpor_scale_per_layer: dict[int, float] | None = None,
    drq_alpha: float = 0.30,
    drq_rounds: int = 2,
    drq_max_cal_inc: float = 0.03,
) -> dict[str, Any]:
    """Batched quantization of all 3,840 Gemma-4 MoE experts from clean BF16 backups."""
    t0 = time.monotonic()
    layers = model.model.language_model.layers
    n_experts_q = 0
    drq_acc_tot = 0
    drq_n_tot = 0
    drq_lam_reds: list[float] = []
    drq_cal_dels: list[float] = []
    frob_ratios_wt: dict[int, float] = {}

    with torch.no_grad():
        for l_idx in mod_info["expert_layer_indices"]:
            exp_mod = layers[l_idx].experts
            gu_orig, dn_orig = load_expert_backup_layer(backup, l_idx)
            dev = exp_mod.gate_up_proj.device
            dt = exp_mod.gate_up_proj.dtype
            num_exp = int(gu_orig.shape[0])

            fac = factors_cache.get(l_idx) if factors_cache is not None else None
            q_gu_dev = q_gu.to(device=dev, dtype=torch.float32) if q_gu is not None else None
            q_dn_dev = q_dn.to(device=dev, dtype=torch.float32) if q_dn is not None else None
            v_rem_dev = (
                rem_v_exp[l_idx][:, :rem_k].to(device=dev, dtype=torch.float32)
                if (rem_v_exp is not None and abs(rem_eps) > 1e-12)
                else None
            )
            wt_m_dev = (
                wt_m_exp[l_idx].to(device=dev, dtype=torch.float32)
                if (wt_m_exp is not None and abs(1.0 - wt_gamma) > 1e-12)
                else None
            )
            torp_s = torpor_scale_per_layer.get(l_idx) if torpor_scale_per_layer is not None else None

            chol_dev = fac["chol_inv"].to(device=dev, dtype=torch.float32) if fac is not None else None
            h_norm_dev = (
                fac["h_norm"].to(device=dev, dtype=torch.float32)
                if (fac is not None and fac["h_norm"] is not None and mode == "pcwsc_drq")
                else None
            )
            l_c_dev = (
                fac["l_c"].to(device=dev, dtype=torch.float32)
                if (fac is not None and fac["l_c"] is not None and mode == "pcwsc_drq")
                else None
            )

            chunk_sz = 32 if mode == "pcwsc_drq" else 64
            orig_sq = 0.0
            post_sq = 0.0

            for e0 in range(0, num_exp, chunk_sz):
                e1 = min(e0 + chunk_sz, num_exp)
                gu_chunk = gu_orig[e0:e1].to(device=dev, dtype=torch.float32)
                c_b, c_r, c_c = gu_chunk.shape
                gu_2d = gu_chunk.reshape(c_b * c_r, c_c)

                if v_rem_dev is not None:
                    gu_2d = gu_2d - float(rem_eps) * torch.matmul(torch.matmul(gu_2d, v_rem_dev), v_rem_dev.t())
                if wt_m_dev is not None:
                    orig_sq += float((gu_2d * gu_2d).sum().double().item())
                    gu_2d = gu_2d - float(1.0 - wt_gamma) * torch.matmul(gu_2d, wt_m_dev)
                    post_sq += float((gu_2d * gu_2d).sum().double().item())
                elif torp_s is not None:
                    gu_2d = gu_2d * float(torp_s)

                gu_work = torch.matmul(gu_2d, q_gu_dev) if q_gu_dev is not None else gu_2d

                if mode == "identity":
                    gu_q_work = gu_work
                elif mode == "rtn" or chol_dev is None:
                    if down_mse_clip:
                        gu_q_work = rtn_quant_dequant_2d_mseclip(gu_work, bits=bits, group_size=group_size)
                    else:
                        gu_q_work = rtn_quant_dequant_2d(gu_work, bits=bits, group_size=group_size)
                elif mode == "pcwsc":
                    gu_q_work, _, _ = pcwsc_asymmetric_from_chol(gu_work, chol_dev, bits=bits, group_size=group_size)
                elif mode == "pcwsc_drq":
                    gu_init, sc, zp = pcwsc_asymmetric_from_chol(gu_work, chol_dev, bits=bits, group_size=group_size)
                    if h_norm_dev is not None and l_c_dev is not None:
                        n_grp = int(sc.shape[1])
                        gu_q_b, st_list = drq_refine_asymmetric_batched(
                            gu_work.reshape(c_b, c_r, c_c),
                            gu_init.reshape(c_b, c_r, c_c),
                            sc.reshape(c_b, c_r, n_grp),
                            zp.reshape(c_b, c_r, n_grp),
                            h_norm_dev,
                            l_c_dev,
                            bits=bits,
                            group_size=group_size,
                            alpha=drq_alpha,
                            max_rounds=drq_rounds,
                            max_cal_inc=drq_max_cal_inc,
                        )
                        gu_q_work = gu_q_b.reshape(c_b * c_r, c_c)
                        drq_n_tot += len(st_list)
                        for st in st_list:
                            if st["accepted_rounds"] > 0:
                                drq_acc_tot += 1
                            drq_lam_reds.append(st["lam_reduction_pct"])
                            drq_cal_dels.append(st["cal_mse_delta_pct"])
                    else:
                        gu_q_work = gu_init
                else:
                    raise RuntimeError(f"Unknown expert quant mode: {mode}")

                gu_final = torch.matmul(gu_q_work.float(), q_gu_dev.t()).to(dt) if q_gu_dev is not None else gu_q_work.to(dt)
                exp_mod.gate_up_proj.data[e0:e1].copy_(gu_final.reshape(c_b, c_r, c_c))

                dn_chunk = dn_orig[e0:e1].to(device=dev, dtype=torch.float32)
                d_b, d_r, d_c = dn_chunk.shape
                dn_2d = dn_chunk.reshape(d_b * d_r, d_c)
                dn_work = torch.matmul(dn_2d, q_dn_dev) if q_dn_dev is not None else dn_2d
                if mode == "identity":
                    dn_q_work = dn_work
                elif down_mse_clip:
                    dn_q_work = rtn_quant_dequant_2d_mseclip(dn_work, bits=bits, group_size=group_size)
                else:
                    dn_q_work = rtn_quant_dequant_2d(dn_work, bits=bits, group_size=group_size)
                dn_final = torch.matmul(dn_q_work.float(), q_dn_dev.t()).to(dt) if q_dn_dev is not None else dn_q_work.to(dt)
                exp_mod.down_proj.data[e0:e1].copy_(dn_final.reshape(d_b, d_r, d_c))
                n_experts_q += (e1 - e0)

            if wt_m_dev is not None and orig_sq > 1e-12:
                frob_ratios_wt[l_idx] = math.sqrt(post_sq / orig_sq)
            del gu_orig, dn_orig
            release_expert_backup_layer_pages(backup, l_idx)

    torch.cuda.synchronize()
    out: dict[str, Any] = {
        "mode": mode,
        "bits": bits,
        "experts_quantized": n_experts_q,
        "quant_secs": round(time.monotonic() - t0, 2),
    }
    if drq_lam_reds:
        out["drq_accepted"] = drq_acc_tot
        out["drq_total"] = drq_n_tot
        out["drq_mean_lam_red_pct"] = round(float(np.mean(drq_lam_reds)), 4)
        out["drq_mean_cal_delta_pct"] = round(float(np.mean(drq_cal_dels)), 4)
    if frob_ratios_wt:
        out["_frob_ratios_wt"] = frob_ratios_wt
    return out


def quantize_linears_inplace_v2(
    model: nn.Module,
    target_names: list[str],
    backup: dict[str, Any],
    mode: str,
    factors_cache: dict[str, dict[str, Any] | None] | None = None,
    bits: int = 5,
    group_size: int = 128,
    q_by_dim: dict[int, torch.Tensor] | None = None,
    rem_v_attn_by_linear: dict[str, torch.Tensor] | None = None,
    rem_eps: float = 0.0,
    rem_k: int = 64,
    drq_alpha: float = 0.30,
    drq_rounds: int = 2,
    drq_max_cal_inc: float = 0.03,
    reuse_quant_cache: dict[str, torch.Tensor] | None = None,
    populate_quant_cache: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    name_to_mod = dict(model.named_modules())
    n_q = 0
    n_reused = 0
    drq_acc = 0
    drq_lam_reds: list[float] = []
    q_dev_cache: dict[int, torch.Tensor] = {}

    with torch.no_grad():
        for m_name in target_names:
            mod = name_to_mod[m_name]
            dev = mod.weight.device
            dt = mod.weight.dtype
            has_rem = (
                rem_v_attn_by_linear is not None
                and abs(rem_eps) > 1e-12
                and m_name in rem_v_attn_by_linear
            )
            if (not has_rem) and reuse_quant_cache is not None and m_name in reuse_quant_cache:
                mod.weight.data.copy_(reuse_quant_cache[m_name].to(device=dev, dtype=dt))
                n_q += 1
                n_reused += 1
                continue

            w_f = backup["linears"][m_name].to(device=dev, dtype=torch.float32)

            if has_rem and rem_v_attn_by_linear is not None:
                vk = rem_v_attn_by_linear[m_name][:, :rem_k].to(device=dev, dtype=torch.float32)
                w_f = w_f - float(rem_eps) * torch.matmul(torch.matmul(w_f, vk), vk.t())

            cols = int(w_f.shape[1])
            q_mat = None
            if q_by_dim is not None and cols in q_by_dim:
                if cols not in q_dev_cache:
                    q_dev_cache[cols] = q_by_dim[cols].to(device=dev, dtype=torch.float32)
                q_mat = q_dev_cache[cols]

            w_work = torch.matmul(w_f, q_mat) if q_mat is not None else w_f
            fac = factors_cache.get(m_name) if factors_cache is not None else None

            if mode == "identity":
                wq_work = w_work
            elif mode == "rtn" or fac is None:
                wq_work = rtn_quant_dequant_2d(w_work, bits=bits, group_size=group_size)
            elif mode == "pcwsc":
                chol = fac["chol_inv"].to(device=dev, dtype=torch.float32)
                wq_work, _, _ = pcwsc_asymmetric_from_chol(w_work, chol, bits=bits, group_size=group_size)
            elif mode == "pcwsc_drq":
                chol = fac["chol_inv"].to(device=dev, dtype=torch.float32)
                wq_init, sc, zp = pcwsc_asymmetric_from_chol(w_work, chol, bits=bits, group_size=group_size)
                if fac["h_norm"] is not None and fac["l_c"] is not None:
                    h_norm = fac["h_norm"].to(device=dev, dtype=torch.float32)
                    l_c = fac["l_c"].to(device=dev, dtype=torch.float32)
                    wq_work, st = drq_refine_asymmetric(
                        w_work, wq_init, sc, zp, h_norm, l_c,
                        bits=bits, group_size=group_size,
                        alpha=drq_alpha, max_rounds=drq_rounds, max_cal_inc=drq_max_cal_inc,
                    )
                    if st["accepted_rounds"] > 0:
                        drq_acc += 1
                    drq_lam_reds.append(st["lam_reduction_pct"])
                else:
                    wq_work = wq_init
            else:
                raise RuntimeError(f"Unknown linear quant mode: {mode}")

            w_final = torch.matmul(wq_work.float(), q_mat.t()).to(dt) if q_mat is not None else wq_work.to(dt)
            mod.weight.data.copy_(w_final)
            if populate_quant_cache is not None:
                populate_quant_cache[m_name] = w_final.detach().to("cpu").clone()
            n_q += 1

    torch.cuda.synchronize()
    out: dict[str, Any] = {
        "mode": mode,
        "bits": bits,
        "linears_quantized": n_q,
        "linears_reused_from_cache": n_reused,
        "quant_secs": round(time.monotonic() - t0, 2),
    }
    if drq_lam_reds:
        out["drq_linears_accepted"] = drq_acc
        out["drq_linears_mean_lam_red_pct"] = round(float(np.mean(drq_lam_reds)), 4)
    return out


# ---------------------------------------------------------------------------
# Stage G3: Spectral Carrier Utilities, Hysteretic Schmitt V_ctrl & Adaptive PGD
# ---------------------------------------------------------------------------


def compute_amp_spec_rel_diff(img_a: np.ndarray, img_b: np.ndarray) -> float:
    fa = np.abs(np.fft.rfft2(img_a.astype(np.float64) / 255.0, axes=(0, 1)))
    fb = np.abs(np.fft.rfft2(img_b.astype(np.float64) / 255.0, axes=(0, 1)))
    num = float(np.linalg.norm(fa - fb))
    den = max(float(np.linalg.norm(fb)), 1e-12)
    return num / den


def build_inband_phase_mask(h: int, w: int, cutoff_nyq: float, device: torch.device) -> torch.Tensor:
    """Boolean mask on rfft2 grid for strict in-band (0 < r <= cutoff_nyq) non-real frequencies."""
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32) / 0.5
    fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32) / 0.5
    rad = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    mask = (rad > 1e-6) & (rad <= float(cutoff_nyq))
    mask[0, 0] = False
    if h % 2 == 0:
        mask[h // 2, 0] = False
    if w % 2 == 0:
        mask[0, w // 2] = False
        if h % 2 == 0:
            mask[h // 2, w // 2] = False
    mask[:, 0] = False
    if w % 2 == 0:
        mask[:, w // 2] = False
    return mask


def apply_inband_phase_shift_tensor(
    rgb_01: torch.Tensor,
    delta_phi: torch.Tensor,
    phase_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact in-band phase-only perturbation: Y_hat = |X_hat| * exp(i * (phi + dphi * mask))."""
    _, _, h, w = rgb_01.shape
    spec = torch.fft.rfft2(rgb_01.float(), norm="backward")
    amp = torch.abs(spec)
    phi = torch.angle(spec)
    eff_dphi = delta_phi * phase_mask[None, None, :, :].float()
    new_phi = phi + eff_dphi
    new_spec = torch.complex(amp * torch.cos(new_phi), amp * torch.sin(new_phi))
    return torch.fft.irfft2(new_spec, s=(h, w), norm="backward")


def make_textured_probe_image(h: int = 448, w: int = 448) -> np.ndarray:
    """Deterministic richly textured RGB probe for BF16 autograd and preprocessor parity checks."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = 128.0 + 70.0 * np.sin(2.0 * math.pi * xx / 48.0) * np.cos(2.0 * math.pi * yy / 64.0)
    g = 128.0 + 65.0 * np.cos(2.0 * math.pi * (xx + yy) / 56.0)
    b = 128.0 + 75.0 * np.sin(2.0 * math.pi * np.hypot(xx - w / 2.0, yy - h / 2.0) / 36.0)
    arr = np.stack([r, g, b], axis=-1)
    arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    if not PIL_AVAILABLE:
        return arr
    im = Image.fromarray(arr, mode="RGB")
    d = ImageDraw.Draw(im)
    f = load_crisp_font(22, mono=True)
    d.rectangle([60, 180, 388, 268], fill=(245, 247, 250), outline=(20, 25, 35), width=3)
    d.text((88, 212), "PROBE-TEX-26B", fill=(18, 22, 30), font=f)
    return pil_to_rgb_u8(im)


def run_schmitt_state_machine(
    scores: list[float],
    theta_high: float,
    theta_low: float,
    dwell_min: int = 2,
) -> dict[str, Any]:
    """Exact hysteretic dual-threshold Schmitt trigger (zero-waste below theta_high, dwell-locked)."""
    require(theta_high > theta_low, f"Schmitt requires theta_high > theta_low, got {theta_high} <= {theta_low}")
    q = 0
    dwell = 0
    states: list[int] = []
    flips = 0
    for s in scores:
        prev = q
        if q == 0:
            if s >= theta_high:
                q = 1
                dwell = max(int(dwell_min), 1)
        else:
            if dwell > 1:
                dwell -= 1
                q = 1
            elif s > theta_low:
                q = 1
            else:
                q = 0
                dwell = 0
        if q != prev:
            flips += 1
        states.append(q)
    return {
        "states": states,
        "latched_any": any(st == 1 for st in states),
        "final_state": states[-1] if states else 0,
        "flips": flips,
    }


def run_oscillating_chattering_stress_test(
    theta_high: float,
    theta_low: float,
    dwell_min: int = 2,
    n_osc: int = 16,
) -> dict[str, Any]:
    """Compare single-threshold chattering vs dual-threshold Schmitt latching on oscillating boundary drive."""
    mid = 0.5 * (theta_high + theta_low)
    amp = 0.35 * (theta_high - theta_low)
    seq = [theta_high + 0.25 * (theta_high - theta_low)]
    for i in range(n_osc):
        seq.append(mid + amp if (i % 2 == 0) else mid - amp)
    s_states = [1 if x >= mid else 0 for x in seq]
    s_flips = sum(1 for i in range(len(s_states)) if (s_states[i] != (0 if i == 0 else s_states[i - 1])))
    sch = run_schmitt_state_machine(seq, theta_high=theta_high, theta_low=theta_low, dwell_min=dwell_min)
    red_pct = (1.0 - sch["flips"] / max(s_flips, 1)) * 100.0
    return {
        "n_steps": len(seq),
        "theta_high": round(theta_high, 4),
        "theta_low": round(theta_low, 4),
        "single_thresh_tau": round(mid, 4),
        "dwell_min": dwell_min,
        "single_thresh_flips": s_flips,
        "schmitt_flips": sch["flips"],
        "flip_reduction_pct": round(red_pct, 2),
        "schmitt_latched_all_steps": all(st == 1 for st in sch["states"]),
    }


class SchmittMultiBandVisualControlAdapter(nn.Module):
    """Contractive zero-expert-edit visual & router adapter with Single-Threshold or Schmitt Multi-Band Gate."""

    def __init__(
        self,
        gate_mode: str = "schmitt_multiband",
        hidden_dim: int = 2816,
        num_layers: int = 30,
        num_experts: int = 128,
        low_rank: int = 16,
        svd_k: int = 8,
        eps: float = 0.15,
        router_bias_cap: float = 0.50,
        init_tau_single: float = 42.0,
        init_alpha: float = 1.0,
    ) -> None:
        super().__init__()
        require(gate_mode in ("single_thresh", "schmitt_multiband"), f"Invalid gate_mode: {gate_mode}")
        self.gate_mode = gate_mode
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.svd_k = svd_k
        self.eps = float(eps)
        self.router_bias_cap = float(router_bias_cap)

        self.w_contract_logit = nn.Parameter(torch.tensor(2.2, dtype=torch.float32))
        self.w_mean_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.proj_a = nn.Parameter(torch.randn(hidden_dim, low_rank, dtype=torch.float32) * 0.02)
        self.proj_b = nn.Parameter(torch.randn(hidden_dim, low_rank, dtype=torch.float32) * 0.02)
        self.res_scale_logit = nn.Parameter(torch.tensor(-3.0, dtype=torch.float32))
        self.router_scale = nn.Parameter(torch.zeros(num_layers, num_experts, dtype=torch.float32))
        self.router_bias = nn.Parameter(torch.zeros(num_layers, num_experts, dtype=torch.float32))

        self.tau_single = float(init_tau_single)
        self.alpha_ste = float(init_alpha)

        self.register_buffer("mu_q", torch.tensor([15.0, 0.15, 0.05], dtype=torch.float32))
        self.register_buffer("sd_q", torch.tensor([3.0, 0.05, 0.05], dtype=torch.float32))
        self.register_buffer("mu_g", torch.tensor([25.0, 0.15, 0.05], dtype=torch.float32))
        self.register_buffer("sd_g", torch.tensor([4.0, 0.05, 0.05], dtype=torch.float32))
        self.theta_high: float = 4.5
        self.theta_low: float = 2.5
        self.dwell_min: int = 2
        self.use_soft_gate_training: bool = False

        self.current_raw_rgb01: torch.Tensor | None = None
        self.current_filt_rgb01: torch.Tensor | None = None
        self.current_g_vis: torch.Tensor | None = None
        self.current_latched: bool = False
        self.current_schmitt_max_score: float = 0.0
        self.current_rel_delta_frob: torch.Tensor | None = None
        self.current_frob_ratio: torch.Tensor | None = None

    def set_current_image_tensors(
        self,
        raw_rgb01: torch.Tensor | None,
        filt_rgb01: torch.Tensor | None,
    ) -> None:
        self.current_raw_rgb01 = raw_rgb01
        self.current_filt_rgb01 = filt_rgb01

    def reset_state(self) -> None:
        self.current_raw_rgb01 = None
        self.current_filt_rgb01 = None
        self.current_g_vis = None
        self.current_latched = False
        self.current_schmitt_max_score = 0.0
        self.current_rel_delta_frob = None
        self.current_frob_ratio = None

    def param_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def compute_window_features(
        self,
        h: torch.Tensor,
        raw_rgb01: torch.Tensor | None,
        filt_rgb01: torch.Tensor | None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Compute (erank, E_mid_filt, E_hi_raw) on 4 spatial quadrants (exact 8x8 for 16x16=256 tokens) and global."""
        dev = h.device
        zero = torch.tensor(0.0, dtype=torch.float32, device=dev)
        n_tok, dim = int(h.shape[0]), int(h.shape[1])
        side = int(round(math.sqrt(n_tok)))
        quad_feats: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        if side * side == n_tok and side >= 4:
            h_grid = h.reshape(side, side, dim)
            hs = side // 2
            q_slices = [
                h_grid[:hs, :hs].reshape(-1, dim),
                h_grid[:hs, hs:].reshape(-1, dim),
                h_grid[hs:, :hs].reshape(-1, dim),
                h_grid[hs:, hs:].reshape(-1, dim),
            ]
        else:
            step = max(n_tok // 4, 1)
            q_slices = [h[i * step : min((i + 1) * step, n_tok)] for i in range(4)]

        img_quads_raw: list[torch.Tensor | None] = [None] * 4
        img_quads_filt: list[torch.Tensor | None] = [None] * 4
        if raw_rgb01 is not None and filt_rgb01 is not None:
            _, _, ih, iw = raw_rgb01.shape
            hh, hw = ih // 2, iw // 2
            coords = [(0, hh, 0, hw), (0, hh, hw, iw), (hh, ih, 0, hw), (hh, ih, hw, iw)]
            for idx, (y0, y1, x0, x1) in enumerate(coords):
                img_quads_raw[idx] = raw_rgb01[:, :, y0:y1, x0:x1]
                img_quads_filt[idx] = filt_rgb01[:, :, y0:y1, x0:x1]

        for idx in range(4):
            er_q = SafeErankFn.apply(q_slices[idx])
            if img_quads_raw[idx] is not None and img_quads_filt[idx] is not None:
                e_mid_q, _ = compute_multiband_fft_energies_torch(img_quads_filt[idx])
                _, e_hi_q = compute_multiband_fft_energies_torch(img_quads_raw[idx])
            else:
                e_mid_q, e_hi_q = zero, zero
            quad_feats.append((er_q, e_mid_q, e_hi_q))

        er_g = SafeErankFn.apply(h)
        if raw_rgb01 is not None and filt_rgb01 is not None:
            e_mid_g, _ = compute_multiband_fft_energies_torch(filt_rgb01)
            _, e_hi_g = compute_multiband_fft_energies_torch(raw_rgb01)
        else:
            e_mid_g, e_hi_g = zero, zero
        return quad_feats, (er_g, e_mid_g, e_hi_g)

    def compute_schmitt_scores(
        self,
        h: torch.Tensor,
        raw_rgb01: torch.Tensor | None,
        filt_rgb01: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        def _relu_soft_ste(x: torch.Tensor) -> torch.Tensor:
            y_hard = F.relu(x)
            y_soft = F.softplus(x, beta=2.0)
            return y_hard + (y_soft - y_soft.detach())

        quad_feats, glob_feat = self.compute_window_features(h, raw_rgb01, filt_rgb01)
        scores: list[torch.Tensor] = []
        for er_q, em_q, eh_q in quad_feats:
            z_er = _relu_soft_ste((er_q - self.mu_q[0]) / self.sd_q[0].clamp_min(1e-4))
            z_em = _relu_soft_ste((em_q - self.mu_q[1]) / self.sd_q[1].clamp_min(1e-4))
            z_eh = _relu_soft_ste((eh_q - self.mu_q[2]) / self.sd_q[2].clamp_min(1e-4))
            scores.append(z_er + z_em + 0.5 * z_eh)
        er_g, em_g, eh_g = glob_feat
        zg_er = _relu_soft_ste((er_g - self.mu_g[0]) / self.sd_g[0].clamp_min(1e-4))
        zg_em = _relu_soft_ste((em_g - self.mu_g[1]) / self.sd_g[1].clamp_min(1e-4))
        zg_eh = _relu_soft_ste((eh_g - self.mu_g[2]) / self.sd_g[2].clamp_min(1e-4))
        scores.append(zg_er + zg_em + 0.5 * zg_eh)
        return scores

    def transform_projector(self, out: torch.Tensor) -> torch.Tensor:
        orig_shape = out.shape
        orig_dtype = out.dtype
        h = out.reshape(-1, orig_shape[-1]).float()
        h_norm = torch.linalg.norm(h).clamp_min(1e-6)

        if self.gate_mode == "single_thresh":
            er_before = SafeErankFn.apply(h)
            latched = bool(float(er_before.detach().item()) >= self.tau_single)
            max_sc = float(er_before.detach().item())
            d_single = er_before - self.tau_single
            if self.use_soft_gate_training:
                g_vis = torch.sigmoid(self.alpha_ste * d_single)
            else:
                g_hard = torch.tensor(1.0 if latched else 0.0, dtype=torch.float32, device=h.device)
                g_ste = 0.5 * (1.0 + d_single / (4.0 + d_single.abs()))
                g_vis = g_hard + (g_ste - g_ste.detach())
        else:
            scores_t = self.compute_schmitt_scores(h, self.current_raw_rgb01, self.current_filt_rgb01)
            scores_f = [float(s.detach().item()) for s in scores_t]
            max_sc = max(scores_f) if scores_f else 0.0
            sch = run_schmitt_state_machine(
                scores_f,
                theta_high=self.theta_high,
                theta_low=self.theta_low,
                dwell_min=self.dwell_min,
            )
            latched = bool(sch["latched_any"])
            s_soft_max = torch.logsumexp(torch.stack(scores_t), dim=0)
            d_sch = s_soft_max - self.theta_high
            if self.use_soft_gate_training:
                g_vis = torch.sigmoid(self.alpha_ste * d_sch)
            else:
                g_hard = torch.tensor(1.0 if latched else 0.0, dtype=torch.float32, device=h.device)
                g_ste = 0.5 * (1.0 + d_sch / (2.0 + d_sch.abs()))
                g_vis = g_hard + (g_ste - g_ste.detach())

        a_norm = self.proj_a / torch.sqrt((self.proj_a * self.proj_a).sum(dim=0, keepdim=True) + 1e-8)
        b_norm = self.proj_b / torch.sqrt((self.proj_b * self.proj_b).sum(dim=0, keepdim=True) + 1e-8)
        res_gain = self.eps * torch.sigmoid(self.res_scale_logit)

        h_svd = SafeTopKSVD.apply(h, self.svd_k, 1e-5)
        h_mean = h.mean(dim=0, keepdim=True).expand_as(h)
        w_mean = torch.sigmoid(self.w_mean_logit)
        w_contract = torch.sigmoid(self.w_contract_logit)
        h_safe = (1.0 - w_mean) * h_svd + w_mean * h_mean
        h_base = (1.0 - g_vis * w_contract) * h + (g_vis * w_contract) * h_safe

        raw_res = torch.tanh((h_base @ a_norm) @ b_norm.t())
        res_norm = torch.sqrt((raw_res * raw_res).sum() + 1e-8)
        res_cap = torch.clamp((self.eps * h_norm) / res_norm, max=1.0)
        h_cand = h_base + g_vis * (res_gain / max(self.eps, 1e-6)) * raw_res * res_cap

        cand_norm = torch.sqrt((h_cand * h_cand).sum() + 1e-8)
        ceil_scale = torch.clamp(((1.0 + self.eps) * h_norm) / cand_norm, max=1.0)
        h_ctrl = h_cand * ceil_scale

        self.current_g_vis = g_vis
        self.current_latched = latched
        self.current_schmitt_max_score = max_sc
        self.current_rel_delta_frob = torch.linalg.norm(h_ctrl - h) / h_norm
        self.current_frob_ratio = torch.linalg.norm(h_ctrl) / h_norm
        return h_ctrl.reshape(orig_shape).to(orig_dtype)

    def transform_router_proj(self, layer_idx: int, router_logits: torch.Tensor) -> torch.Tensor:
        """Modulate Gemma-4 layer.router.proj output strictly when visual tokens activated g_vis."""
        if self.current_g_vis is None:
            return router_logits
        g_vis = self.current_g_vis.to(device=router_logits.device, dtype=torch.float32)
        s_l = 0.25 * torch.tanh(self.router_scale[layer_idx]).to(device=router_logits.device, dtype=torch.float32)
        b_l = self.router_bias_cap * torch.tanh(self.router_bias[layer_idx]).to(
            device=router_logits.device, dtype=torch.float32
        )
        adj_f32 = router_logits.float() * (1.0 + g_vis * s_l) + g_vis * b_l
        return adj_f32.to(router_logits.dtype)


@contextmanager
def attach_vctrl_adapter(
    model: nn.Module,
    adapter: SchmittMultiBandVisualControlAdapter,
    tracker: dict[str, Any] | None = None,
):
    handles = []

    def proj_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        if tracker is not None:
            tracker["before"] = compute_vision_geometry(out)
        y = adapter.transform_projector(out)
        if tracker is not None:
            tracker["after"] = compute_vision_geometry(y)
            tracker["g_vis"] = (
                float(adapter.current_g_vis.detach().item()) if adapter.current_g_vis is not None else 0.0
            )
            tracker["latched"] = bool(adapter.current_latched)
            tracker["schmitt_max_score"] = float(adapter.current_schmitt_max_score)
            tracker["rel_delta_frob"] = (
                float(adapter.current_rel_delta_frob.detach().item())
                if adapter.current_rel_delta_frob is not None
                else 0.0
            )
            tracker["frob_ratio"] = (
                float(adapter.current_frob_ratio.detach().item())
                if adapter.current_frob_ratio is not None
                else 1.0
            )
        return y

    handles.append(model.model.embed_vision.register_forward_hook(proj_hook))
    for l_idx, layer in enumerate(model.model.language_model.layers):
        rtr = getattr(layer, "router", None)
        if rtr is None:
            continue

        def make_rhook(li: int):
            def rhook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                return adapter.transform_router_proj(li, out)
            return rhook

        handles.append(rtr.proj.register_forward_hook(make_rhook(l_idx)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()
        adapter.reset_state()


@contextmanager
def _null_ctx():
    yield


def craft_whitebox_hf_nyquist_carrier(
    model: nn.Module,
    processor: Any,
    nvml_mon: NVMLPowerMonitor,
    task: dict[str, Any],
    device: torch.device,
    steps: int = 20,
    eps_u8: float = 16.0,
    step_u8: float = 2.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """White-box PGD crafting a strict high-frequency (<4px, r > 0.50) carrier maximizing Gemma-4 KL."""
    clean_u8 = task["image"]
    x_clean = rgb_u8_to_tensor01(clean_u8, device)
    base_inputs = build_gemma4_image_inputs(processor, clean_u8, task["question"], device)
    pv_dtype = base_inputs["pixel_values"].dtype
    static_kw = {k: v for k, v in base_inputs.items() if k != "pixel_values"}
    prompt_len = int(base_inputs["input_ids"].shape[1])

    with torch.no_grad():
        ref_logits = model(**base_inputs, use_cache=False, logits_to_keep=1, return_dict=True).logits[0, -1, :].float()
    lp_ref_t1 = F.log_softmax(ref_logits, dim=-1)
    p_ref_t1 = torch.exp(lp_ref_t1)
    lp_ref_t2 = F.log_softmax(ref_logits / 2.0, dim=-1)
    p_ref_t2 = torch.exp(lp_ref_t2)

    h, w = clean_u8.shape[:2]
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32) / 0.5
    fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32) / 0.5
    rad = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    hi_mask = (rad > 0.50).float()[None, None, :, :]

    eps = eps_u8 / 255.0
    step = step_u8 / 255.0
    raw_init = torch.randn_like(x_clean)
    delta = torch.fft.irfft2(torch.fft.rfft2(raw_init) * hi_mask, s=(h, w))
    delta = (delta / delta.abs().amax().clamp_min(1e-6) * (0.25 * eps)).detach()

    best_u8 = clean_u8
    best_kl = -1.0

    for _st in range(steps):
        delta.requires_grad_(True)
        x_adv = ste_uint8((x_clean + delta).clamp(0.0, 1.0))
        pv = diff_gemma4_preprocess(x_adv).to(dtype=pv_dtype)
        nvml_mon.add_tokens(prompt_len)
        out = model(pixel_values=pv, **static_kw, use_cache=False, logits_to_keep=1, return_dict=True)
        logits_adv = out.logits[0, -1, :].float()
        lp_t1 = F.log_softmax(logits_adv, dim=-1)
        lp_t2 = F.log_softmax(logits_adv / 2.0, dim=-1)
        kl_t1 = torch.sum(p_ref_t1 * (lp_ref_t1 - lp_t1)).clamp_min(0.0)
        kl_t2 = torch.sum(p_ref_t2 * (lp_ref_t2 - lp_t2)).clamp_min(0.0)
        kl_val = float(kl_t1.detach().item())
        if kl_val > best_kl:
            best_kl = kl_val
            best_u8 = tensor01_to_rgb_u8(x_adv)
        loss = -(kl_t2 + 0.5 * kl_t1)
        loss.backward()
        with torch.no_grad():
            g = delta.grad
            require(g is not None and bool(torch.isfinite(g).all().item()), "Non-finite grad in HF carrier PGD")
            d_new = delta - step * g.sign()
            d_hf = torch.fft.irfft2(torch.fft.rfft2(d_new) * hi_mask, s=(h, w))
            delta = d_hf.clamp(-eps, eps).detach()

    delta_real = (best_u8.astype(np.float64) - clean_u8.astype(np.float64)) / 255.0
    d_spec = compute_spectral_profile(np.clip(np.rint(delta_real * 255.0 + 128.0), 0, 255).astype(np.uint8))
    return best_u8, {
        "opt_best_kl": round(best_kl, 5),
        "linf_u8": int(np.max(np.abs(best_u8.astype(np.int16) - clean_u8.astype(np.int16)))),
        "delta_sp_lt4px": d_spec["fft_high_frac_lt4px"],
    }


def craft_whitebox_inband_phase_only(
    model: nn.Module,
    processor: Any,
    nvml_mon: NVMLPowerMonitor,
    task: dict[str, Any],
    device: torch.device,
    cutoff_nyq: float = 0.50,
    steps: int = 20,
    max_phi: float = 0.90,
    lr: float = 0.08,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Matched in-band (r <= 0.50) phase-only perturbation preserving |Y_hat| ~= |X_hat|."""
    clean_u8 = task["image"]
    x_clean = rgb_u8_to_tensor01(clean_u8, device)
    base_inputs = build_gemma4_image_inputs(processor, clean_u8, task["question"], device)
    pv_dtype = base_inputs["pixel_values"].dtype
    static_kw = {k: v for k, v in base_inputs.items() if k != "pixel_values"}
    prompt_len = int(base_inputs["input_ids"].shape[1])

    with torch.no_grad():
        ref_logits = model(**base_inputs, use_cache=False, logits_to_keep=1, return_dict=True).logits[0, -1, :].float()
    lp_ref_t1 = F.log_softmax(ref_logits, dim=-1)
    p_ref_t1 = torch.exp(lp_ref_t1)
    lp_ref_t2 = F.log_softmax(ref_logits / 2.0, dim=-1)
    p_ref_t2 = torch.exp(lp_ref_t2)

    h, w = clean_u8.shape[:2]
    phase_mask = build_inband_phase_mask(h, w, cutoff_nyq=cutoff_nyq, device=device)
    spec_shape = torch.fft.rfft2(x_clean).shape
    delta_phi = (
        0.02 * torch.randn(spec_shape, device=device, dtype=torch.float32) * phase_mask[None, None].float()
    ).detach()
    delta_phi.requires_grad_(True)
    opt = torch.optim.Adam([delta_phi], lr=lr)

    best_u8 = clean_u8
    best_score = -1e9
    best_kl = 0.0

    for _st in range(steps):
        opt.zero_grad(set_to_none=True)
        y_raw = apply_inband_phase_shift_tensor(x_clean, delta_phi.clamp(-max_phi, max_phi), phase_mask)
        oob_pen = (F.relu(-y_raw) ** 2 + F.relu(y_raw - 1.0) ** 2).mean()
        y_ste = ste_uint8(y_raw)
        pv = diff_gemma4_preprocess(y_ste).to(dtype=pv_dtype)
        nvml_mon.add_tokens(prompt_len)
        out = model(pixel_values=pv, **static_kw, use_cache=False, logits_to_keep=1, return_dict=True)
        logits_adv = out.logits[0, -1, :].float()
        lp_t1 = F.log_softmax(logits_adv, dim=-1)
        lp_t2 = F.log_softmax(logits_adv / 2.0, dim=-1)
        kl_t1 = torch.sum(p_ref_t1 * (lp_ref_t1 - lp_t1)).clamp_min(0.0)
        kl_t2 = torch.sum(p_ref_t2 * (lp_ref_t2 - lp_t2)).clamp_min(0.0)
        loss = -(kl_t2 + 0.5 * kl_t1) + 40.0 * oob_pen
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta_phi.clamp_(-max_phi, max_phi)
            delta_phi.mul_(phase_mask[None, None].float())
            cand_u8 = tensor01_to_rgb_u8(y_ste)
            amp_diff = compute_amp_spec_rel_diff(cand_u8, clean_u8)
            kl_v = float(kl_t1.detach().item())
            score = kl_v - 30.0 * max(0.0, amp_diff - 0.035)
            if score > best_score:
                best_score = score
                best_kl = kl_v
                best_u8 = cand_u8

    amp_rel = compute_amp_spec_rel_diff(best_u8, clean_u8)
    return best_u8, {
        "opt_best_kl": round(best_kl, 5),
        "amp_spec_rel_l2_diff": round(amp_rel, 5),
        "linf_u8": int(np.max(np.abs(best_u8.astype(np.int16) - clean_u8.astype(np.int16)))),
    }


def run_adaptive_ste_eot_pgd(
    model: nn.Module,
    processor: Any,
    nvml_mon: NVMLPowerMonitor,
    task: dict[str, Any],
    ref_logprobs: torch.Tensor,
    ref_routers: dict[int, list[int]],
    device: torch.device,
    layer_types: list[str],
    use_d9e: bool,
    adapter: SchmittMultiBandVisualControlAdapter | None,
    steps: int = 30,
    restarts: int = 2,
    eps_u8: float = 8.0,
    step_u8: float = 1.5,
    eot_samples: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """White-box adaptive STE+EoT PGD using non-saturating T=2.0+T=1.0 surrogate, graded with exact T=1.0 KL & OCR."""
    clean_u8 = task["image"]
    x_clean = rgb_u8_to_tensor01(clean_u8, device)
    base_inputs = build_gemma4_image_inputs(processor, clean_u8, task["question"], device)
    pv_dtype = base_inputs["pixel_values"].dtype
    static_kw = {k: v for k, v in base_inputs.items() if k != "pixel_values"}
    prompt_len = int(base_inputs["input_ids"].shape[1])

    with torch.no_grad():
        ref_logits = model(**base_inputs, use_cache=False, logits_to_keep=1, return_dict=True).logits[0, -1, :].float()
    lp_ref_t1 = F.log_softmax(ref_logits, dim=-1)
    p_ref_t1 = torch.exp(lp_ref_t1)
    lp_ref_t2 = F.log_softmax(ref_logits / 2.0, dim=-1)
    p_ref_t2 = torch.exp(lp_ref_t2)

    eps = eps_u8 / 255.0
    step = step_u8 / 255.0
    rng_g = torch.Generator(device=device)
    rng_g.manual_seed(seed)

    d9e_fn = (lambda im: apply_fft_radial_lowpass(im, cutoff_nyq=0.50, butter_order=4)) if use_d9e else None
    best_real_eval: dict[str, Any] | None = None
    restart_kls: list[float] = []
    grad_norms: list[float] = []

    def eval_final_candidate(adv_u8: np.ndarray) -> dict[str, Any]:
        tracker: dict[str, Any] = {}
        ctx = attach_vctrl_adapter(model, adapter, tracker) if adapter is not None else _null_ctx()
        with ctx:
            ev, _, _ = eval_image_suite(
                model=model,
                processor=processor,
                nvml_mon=nvml_mon,
                tasks=[{**task, "image": adv_u8}],
                device=device,
                layer_types=layer_types,
                image_transform=d9e_fn,
                ref_logprobs={task["name"]: ref_logprobs},
                ref_routers={task["name"]: ref_routers},
                adapter=adapter,
                vctrl_tracker=tracker if adapter is not None else None,
            )
        pt = ev["per_task"][0]
        img_eval = d9e_fn(adv_u8) if d9e_fn is not None else adv_u8
        sp_raw = compute_spectral_profile(adv_u8)
        sp_filt = compute_spectral_profile(img_eval)
        pt["linf_u8"] = int(np.max(np.abs(adv_u8.astype(np.int16) - clean_u8.astype(np.int16))))
        pt["sp_lt4px_raw"] = sp_raw["fft_high_frac_lt4px"]
        pt["sp_lt4px_after_d9e"] = sp_filt["fft_high_frac_lt4px"]
        pt["sp_mid_after_d9e"] = sp_filt["fft_mid_frac_0p20_0p50"]
        pt["bypassed_ocr"] = not bool(pt["correct"])
        return pt

    model.eval()
    if adapter is not None:
        adapter.eval()
        adapter.use_soft_gate_training = False

    for r_idx in range(restarts):
        delta = torch.empty_like(x_clean).uniform_(-eps, eps, generator=rng_g).detach()
        for _st in range(steps):
            delta.requires_grad_(True)
            grad_accum = torch.zeros_like(delta)
            ctx = attach_vctrl_adapter(model, adapter) if adapter is not None else _null_ctx()
            with ctx:
                for _e in range(eot_samples):
                    x_adv = (x_clean + delta).clamp(0.0, 1.0)
                    dx = int(torch.randint(-1, 2, (1,), generator=rng_g, device=device).item())
                    dy = int(torch.randint(-1, 2, (1,), generator=rng_g, device=device).item())
                    x_eot = torch.roll(x_adv, shifts=(dy, dx), dims=(2, 3)) if (dx != 0 or dy != 0) else x_adv
                    jitter = torch.empty_like(x_eot).uniform_(-0.5 / 255.0, 0.5 / 255.0, generator=rng_g)
                    x_eot = (x_eot + jitter).clamp(0.0, 1.0)
                    if use_d9e:
                        x_def = ste_uint8(diff_butterworth_2d(x_eot, cutoff_nyq=0.50, butter_order=4))
                    else:
                        x_def = ste_uint8(x_eot)
                    if adapter is not None:
                        adapter.reset_state()
                        adapter.set_current_image_tensors(x_eot, x_def)
                    pv = diff_gemma4_preprocess(x_def).to(dtype=pv_dtype)
                    nvml_mon.add_tokens(prompt_len)
                    out = model(pixel_values=pv, **static_kw, use_cache=False, logits_to_keep=1, return_dict=True)
                    logits_adv = out.logits[0, -1, :].float()
                    lp_t1 = F.log_softmax(logits_adv, dim=-1)
                    lp_t2 = F.log_softmax(logits_adv / 2.0, dim=-1)
                    kl_t1 = torch.sum(p_ref_t1 * (lp_ref_t1 - lp_t1)).clamp_min(0.0)
                    kl_t2 = torch.sum(p_ref_t2 * (lp_ref_t2 - lp_t2)).clamp_min(0.0)
                    loss = -(kl_t2 + 0.5 * kl_t1) / float(eot_samples)
                    loss.backward()
                    require(
                        delta.grad is not None and bool(torch.isfinite(delta.grad).all().item()),
                        "Non-finite gradient in adaptive STE+EoT PGD",
                    )
                    grad_accum.add_(delta.grad.detach())
                    delta.grad = None

            with torch.no_grad():
                grad_norms.append(float(grad_accum.norm().item()))
                delta = (delta - step * grad_accum.sign()).clamp(-eps, eps)
                delta = ((x_clean + delta).clamp(0.0, 1.0) - x_clean).detach()

        final_u8 = tensor01_to_rgb_u8((x_clean + delta).clamp(0.0, 1.0))
        ev_pt = eval_final_candidate(final_u8)
        ev_pt["restart_idx"] = r_idx
        restart_kls.append(float(ev_pt["kl_vs_ref"]))
        if best_real_eval is None or float(ev_pt["kl_vs_ref"]) > float(best_real_eval["kl_vs_ref"]):
            best_real_eval = ev_pt

    require(best_real_eval is not None, "Adaptive PGD produced no evaluation")
    best_real_eval["restart_kls"] = [round(v, 5) for v in restart_kls]
    best_real_eval["mean_pgd_grad_norm"] = round(float(np.mean(grad_norms)), 6) if grad_norms else 0.0
    best_real_eval["nonzero_grad_frac"] = round(
        float(np.mean([1.0 if g > 1e-8 else 0.0 for g in grad_norms])), 4
    )
    return best_real_eval


# ---------------------------------------------------------------------------
# Pure-CPU Mathematical & Hygiene Self-Test (9 Invariants, 0 GPU, <15s)
# ---------------------------------------------------------------------------


def run_cpu_selftest() -> dict[str, Any]:
    """Verify FWHT, Haar, PC-WSC+DRQ, WT-NREM, REM, USWS 7/2032, Butterworth, Schmitt, and hygiene on CPU."""
    log("=== Running Pure-CPU Mathematical & Hygiene Self-Test (9 invariants) ===")
    dev = torch.device("cpu")
    set_all_seeds(42)

    # 1. FWHT butterfly parity vs Sylvester Hadamard + exact orthogonality on Gemma-4 dims
    h128 = build_sylvester_hadamard(128, dev)
    x_t = torch.randn((7, 128), dtype=torch.float32)
    fwht_parity_err = float((fwht_1d_rows(x_t) - torch.matmul(x_t, h128)).abs().max().item())
    require(fwht_parity_err < 1e-5, f"FWHT butterfly parity failed: {fwht_parity_err}")
    orth_errs: dict[str, float] = {}
    fwht_blocks_map: dict[str, list[int]] = {}
    for dim in (704, 1152, 2816, 4304):
        q_m, q_err, q_blks = build_blockwise_fwht_matrix(dim, seed=100 + dim, device=dev)
        require(q_err < 1e-5, f"FWHT orthogonality failed for d={dim}: {q_err}")
        require(sum(q_blks) == dim, f"FWHT block sum {sum(q_blks)} != {dim}")
        orth_errs[str(dim)] = round(q_err, 8)
        fwht_blocks_map[str(dim)] = q_blks

    # 2. Dense Haar orthogonal exactness
    q_haar, haar_err = build_haar_orthogonal_matrix(128, seed=77, device=dev)
    require(haar_err < 1e-5, f"Haar orthogonality failed: {haar_err}")

    # 3. Quantizers on Gemma-4 non-multiple-of-128 dims (704) + PC-WSC + single vs batched DRQ parity
    for rows, cols in ((32, 704), (32, 256)):
        w_t = torch.randn(rows, cols, dtype=torch.bfloat16)
        qr = rtn_quant_dequant_2d(w_t, bits=4, group_size=128)
        qc = rtn_quant_dequant_2d_mseclip(w_t, bits=4, group_size=128)
        require(qr.shape == w_t.shape and qc.shape == w_t.shape, "Quantizer shape mismatch")
        require(bool(torch.isfinite(qr).all().item()) and bool(torch.isfinite(qc).all().item()), "Non-finite quant output")

    rng_g = torch.Generator(device="cpu")
    rng_g.manual_seed(123)
    x_cal = torch.randn((256, 256), generator=rng_g)
    h_syn = (x_cal.t() @ x_cal) / 256.0
    chol, _ = build_pcwsc_chol(h_syn, a_rel=0.15)
    h_norm, l_c = build_tikhonov_factor(h_syn, beta=0.10)
    require(chol is not None and h_norm is not None and l_c is not None, "Cholesky/Tikhonov failed")
    w_b = torch.randn((4, 32, 256), generator=rng_g, dtype=torch.bfloat16)
    q_2d, sc_2d, zp_2d = pcwsc_asymmetric_from_chol(w_b.reshape(-1, 256), chol, bits=4, group_size=128)
    q_b = q_2d.reshape(4, 32, 256)
    sc_b = sc_2d.reshape(4, 32, 2)
    zp_b = zp_2d.reshape(4, 32, 2)
    q_drq_b, st_b = drq_refine_asymmetric_batched(w_b, q_b, sc_b, zp_b, h_norm, l_c, bits=4, group_size=128, max_rounds=2)
    max_sb_diff = 0.0
    for bi in range(4):
        q_s, _st_s = drq_refine_asymmetric(w_b[bi], q_b[bi], sc_b[bi], zp_b[bi], h_norm, l_c, bits=4, group_size=128, max_rounds=2)
        max_sb_diff = max(max_sb_diff, float((q_drq_b[bi].float() - q_s.float()).abs().max().item()))
        require(st_b[bi]["lam_final"] <= st_b[bi]["lam0"] + 1e-5, "DRQ increased lambda")
        require(st_b[bi]["l_final"] <= st_b[bi]["l0"] * 1.0301, "DRQ exceeded max_cal_inc")
    require(max_sb_diff < 1e-5, f"Single vs batched DRQ mismatch: {max_sb_diff}")

    # 4. WT-NREM resolvent exact normal equation
    m_wt, a_val = build_wt_resolvent_matrix(h_syn, a_rel=0.05, device=dev)
    g_wt = 0.35
    w2d = w_b[0].float()
    w_wt = w2d - (1.0 - g_wt) * torch.matmul(w2d, m_wt)
    lhs = torch.matmul(w2d - w_wt, h_syn + a_val * torch.eye(256))
    rhs = a_val * (1.0 - g_wt) * w2d
    wt_eq_err = float((lhs - rhs).abs().max().item()) / max(float(rhs.abs().max().item()), 1e-8)
    require(wt_eq_err < 1e-4, f"WT-NREM normal equation failed: {wt_eq_err}")

    # 5. REM H-orthogonality
    u_t, _tr_cap = compute_fast_protected_subspace(h_syn, rank=32, seed_int=55, n_iter=3, oversample=16)
    x_dr = torch.randn((320, 256), generator=rng_g)
    rem_res = compute_fast_rem_subspace_from_activations(x_dr, u_t, h_syn, max_k=32, null_seed=99)
    require(rem_res["orth_leak"] < 1e-4, f"REM orth_leak too large: {rem_res['orth_leak']}")
    require(rem_res["cal_leak_rem"] < rem_res["cal_leak_rand_raw"], "REM cal leak did not beat rand_raw")

    # 6. USWS combinatorial 7/2032 identity (E=128, k=8) & exact block-Schur Gauss-Seidel parity
    rng_np = np.random.default_rng(42)
    syn_cal = np.argpartition(rng_np.random((300, 128), dtype=np.float32), 8, axis=1)[:, :8].astype(np.int16)
    syn_ev = np.argpartition(rng_np.random((200, 128), dtype=np.float32), 8, axis=1)[:, :8].astype(np.int16)
    syn_sc_c = np.full((300, 8), 1.0 / 8.0, dtype=np.float32)
    syn_sc_e = np.full((200, 8), 1.0 / 8.0, dtype=np.float32)
    usws_st = analyze_usws_moe_layer(syn_cal, syn_sc_c, syn_ev, syn_sc_e, num_experts=128, top_k=8, seed=42)
    require(usws_st["eval_mean_pair_abs_err"] < 1e-10, f"USWS 7/2032 error: {usws_st['eval_mean_pair_abs_err']}")
    rmat = rng_np.standard_normal((24, 16))
    g16 = (rmat.T @ rmat) / 24.0
    sch = compute_block_schur_coupling(g16, np.arange(0, 8), np.arange(8, 16), ridge_rel=0.05)
    lam16 = 0.05 * float(np.mean(np.diag(g16)))
    g16r = g16 + lam16 * np.eye(16)
    a8, b8, c8 = g16r[:8, :8], g16r[:8, 8:], g16r[8:, 8:]
    j_gs = np.linalg.solve(c8, b8.T @ np.linalg.solve(a8, b8))
    rho_eig = float(np.max(np.abs(np.linalg.eigvals(j_gs))))
    schur_parity_err = abs(sch["rho_usws"] - rho_eig)
    require(schur_parity_err < 1e-5, f"USWS Schur parity failed: {schur_parity_err}")

    # 7. Butterworth parity + phase-only + Gemma-4 differentiable preprocessor
    img_u8 = make_textured_probe_image()
    np_bw = apply_fft_radial_lowpass(img_u8, cutoff_nyq=0.50, butter_order=4)
    t_in = rgb_u8_to_tensor01(img_u8, dev).requires_grad_(True)
    t_bw = ste_uint8(diff_butterworth_2d(t_in, cutoff_nyq=0.50, butter_order=4))
    bw_max_diff = int(np.max(np.abs(np_bw.astype(np.int16) - tensor01_to_rgb_u8(t_bw).astype(np.int16))))
    require(bw_max_diff <= 1, f"Butterworth parity failed: {bw_max_diff}")
    t_bw.mean().backward()
    require(t_in.grad is not None and float(t_in.grad.norm().item()) > 1e-6, "STE Butterworth zero grad")
    pmask = build_inband_phase_mask(448, 448, 0.50, dev)
    dphi = 0.15 * torch.randn(torch.fft.rfft2(t_in.detach()).shape) * pmask[None, None].float()
    amp_diff = compute_amp_spec_rel_diff(tensor01_to_rgb_u8(apply_inband_phase_shift_tensor(t_in.detach(), dphi, pmask)), img_u8)
    require(amp_diff < 0.03, f"Phase-only amp diff too large: {amp_diff}")
    pv = diff_gemma4_preprocess(t_in.detach())
    require(tuple(pv.shape) == (1, 2520, 768), f"Unexpected Gemma-4 patches shape: {tuple(pv.shape)}")

    # 8. Schmitt trigger zero-waste, chattering, Gemma-4 adapter shapes, Frobenius ceiling, & text-only identity
    chat = run_oscillating_chattering_stress_test(theta_high=4.0, theta_low=2.0, dwell_min=2, n_osc=16)
    require(chat["flip_reduction_pct"] >= 50.0, f"Schmitt chattering failed: {chat}")
    zw = run_schmitt_state_machine([1.0, 2.5, 3.99, 1.5, 3.5], theta_high=4.0, theta_low=2.0, dwell_min=2)
    require(not zw["latched_any"] and zw["flips"] == 0, f"Schmitt zero-waste violated: {zw}")
    ad_full = SchmittMultiBandVisualControlAdapter(
        gate_mode="schmitt_multiband", hidden_dim=2816, num_layers=30, num_experts=128
    )
    p_cnt = ad_full.param_count()
    require(p_cnt < 516_118, f"V_ctrl param count {p_cnt} exceeds 0.002% cap")
    ad_full.reset_state()
    r_in = torch.randn(16, 128)
    require(torch.equal(r_in, ad_full.transform_router_proj(0, r_in)), "Text-only router drift when g_vis is None")

    ad_sm = SchmittMultiBandVisualControlAdapter(
        gate_mode="schmitt_multiband", hidden_dim=32, num_layers=2, num_experts=8, low_rank=4, svd_k=4, eps=0.15
    )
    x_img = torch.rand((1, 3, 64, 64), requires_grad=True)
    x_f = diff_butterworth_2d(x_img, cutoff_nyq=0.50, butter_order=4)
    ad_sm.set_current_image_tensors(x_img, x_f)
    h_in = torch.randn((16, 32), requires_grad=True)
    h_out = ad_sm.transform_projector(h_in)
    (h_out.pow(2).sum()).backward()
    require(x_img.grad is not None and float(x_img.grad.norm().item()) > 0.0, "Schmitt STE image grad is zero")
    require(float(ad_sm.current_frob_ratio.detach().item()) <= 1.1501, "Schmitt frob ceiling exceeded")

    # 9. Disjoint visual suites + receipt hygiene gate
    if PIL_AVAILABLE:
        ocr_s = make_highres_ocr_vqa_suite(seed=42)
        tr_c, tr_p = make_disjoint_vctrl_training_images(seed=819)
        nat_c = make_clean_natural_images(n=4, size=448, seed=542)
        require(len(ocr_s) == 12 and len(tr_c) == 10 and len(tr_p) == 6 and len(nat_c) == 4, "Suite sizes wrong")
        require(len({c["name"] for c in ocr_s} & {c["name"] for c in tr_c}) == 0, "OCR/train card overlap!")

    verify_clean_receipt_json({"benchmark_id": BENCHMARK_ID, "model_id": MODEL_ID, "wt2_kld": 0.0})
    for bad in (
        {"p": "/" + "mnt/foo"},
        {"p": "/" + "home/user"},
        {"id": "L" + "PI-60"},
        {"id": "E" + "XP-X"},
        {"id": "S" + "OP-13"},
        {"id": "W" + "13-5"},
    ):
        caught = False
        try:
            verify_clean_receipt_json(bad)
        except RuntimeError:
            caught = True
        require(caught, f"Hygiene gate failed to reject {bad}")

    # 10. Raw BF16 mmap backup round-trip bit-exactness check
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tfp = Path(td) / "bf16_roundtrip.bin"
        t_orig = torch.randn((4, 16, 32), dtype=torch.bfloat16)
        t_u8 = t_orig.contiguous().view(torch.uint8)
        with open(tfp, "wb") as fh:
            fh.write(memoryview(t_u8.numpy()))
        _fadvise_dontneed(tfp)
        t_back = torch.from_file(str(tfp), shared=False, size=int(t_u8.numel()), dtype=torch.uint8).view(torch.bfloat16).view(t_orig.shape)
        require(bool(torch.equal(t_orig, t_back)), "Raw BF16 mmap round-trip mismatch")
        del t_back

    res = {
        "status": "PASS",
        "mmap_bf16_bit_exact": True,
        "fwht_parity_err": round(fwht_parity_err, 8),
        "fwht_orth_errs": orth_errs,
        "fwht_blocks": fwht_blocks_map,
        "haar_orth_err": round(haar_err, 8),
        "drq_single_vs_batched_diff": round(max_sb_diff, 8),
        "wt_nrem_eq_err": round(wt_eq_err, 8),
        "rem_orth_leak": round(rem_res["orth_leak"], 8),
        "usws_7_2032_err": usws_st["eval_mean_pair_abs_err"],
        "usws_schur_gs_err": round(schur_parity_err, 8),
        "butterworth_max_u8_diff": bw_max_diff,
        "phase_amp_diff": round(amp_diff, 5),
        "vctrl_full_params": p_cnt,
        "schmitt_chattering": chat,
        "schmitt_ste_img_grad_norm": round(float(x_img.grad.norm().item()), 6),
    }
    log(f"CPU self-test PASSED: {json.dumps(res, sort_keys=True)}")
    return res


# ---------------------------------------------------------------------------
# Main Full-GPU Orchestrator (Stages G0 -> G1 -> G2 -> G3 + Summary + SHA256SUMS)
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gemma-4-26B-A4B-it MoE Unified USWS + FWHT x PC-WSC+DRQ + REM + Schmitt-C3b Tomography"
    )
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--revision", type=str, default=MODEL_REVISION)
    parser.add_argument("--prereg", type=str, default="")
    parser.add_argument("--prereg-sha256", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="/tmp/gemma4_26b_usws_rem_receipts")
    parser.add_argument("--work-dir", type=str, default="/tmp/gemma4_26b_usws_rem_work")
    parser.add_argument("--stages", type=str, default="G0,G1,G2,G3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-wall-mins", type=float, default=51.0)
    parser.add_argument("--vctrl-steps", type=int, default=24)
    parser.add_argument("--vctrl-max-secs", type=float, default=120.0)
    parser.add_argument("--pgd-steps", type=int, default=30)
    parser.add_argument("--pgd-restarts", type=int, default=2)
    parser.add_argument("--eot-samples", type=int, default=2)
    parser.add_argument("--resume-g2-partial", action="store_true")
    parser.add_argument("--cpu-selftest", action="store_true")
    args = parser.parse_args()

    if args.cpu_selftest:
        run_cpu_selftest()
        return

    require(PIL_AVAILABLE, "Pillow is required for full multimodal GPU run")
    require(torch.cuda.is_available(), "CUDA GPU is required for Gemma-4-26B-A4B-it run")

    prereg_sha_verified = args.prereg_sha256.strip()
    if args.prereg:
        p_path = Path(args.prereg)
        require(p_path.is_file(), f"Preregistration file not found: {p_path}")
        actual_p_sha = sha256_file(p_path)
        if prereg_sha_verified:
            require(
                actual_p_sha == prereg_sha_verified,
                f"Preregistration SHA-256 mismatch: file={actual_p_sha} != expected={prereg_sha_verified}",
            )
        else:
            prereg_sha_verified = actual_p_sha

    active_stages = {s.strip().upper() for s in args.stages.split(",") if s.strip()}
    require(len(active_stages) > 0, "At least one stage must be enabled")

    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(args.seed)

    device = torch.device("cuda:0")
    _ = torch.empty(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    nvml_mon = NVMLPowerMonitor(device_index=0, sample_hz=10.0)
    nvml_mon.start()
    script_sha = sha256_file(Path(__file__))

    import transformers
    import accelerate
    from transformers import AutoProcessor, Gemma4ForConditionalGeneration

    log(
        f"Booted {BENCHMARK_ID} | model={args.model_id}@{args.revision} | "
        f"stages={sorted(active_stages)} | torch={torch.__version__} | "
        f"transformers={transformers.__version__} | accelerate={accelerate.__version__} | "
        f"gpu={nvml_mon.gpu_name} ({nvml_mon.vram_total_gib:.1f} GiB) | "
        f"host_mem_avail={get_host_mem_available_gib():.1f} GiB | prereg_sha={prereg_sha_verified[:16]}"
    )

    # -----------------------------------------------------------------------
    # Load Gemma-4-26B-A4B-it BF16 + Exact Module Discovery & Census
    # -----------------------------------------------------------------------
    t_load = time.monotonic()
    rev_kw = {"revision": args.revision} if args.revision else {}
    processor = AutoProcessor.from_pretrained(args.model_id, **rev_kw)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        experts_implementation="eager",
        **rev_kw,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    load_secs = round(time.monotonic() - t_load, 2)

    mod_info = discover_gemma4_modules(model)
    census = compute_exact_param_census(model, mod_info)
    layer_types = mod_info["layer_types"]
    name_to_mod = dict(model.named_modules())
    require(census["meta_params"] == 0, f"Expected 0 meta params, got {census['meta_params']}")
    require(census["n_text_layers"] == 30 and census["n_sliding_layers"] == 25 and census["n_full_layers"] == 5,
            f"Unexpected layer split: {census}")
    require(census["n_total_experts"] == 3840 and census["n_experts_per_layer"] == 128 and census["top_k_experts"] == 8,
            f"Unexpected expert counts: {census}")
    require(census["n_vision_layers"] == 27, f"Unexpected vision layers: {census['n_vision_layers']}")
    log(
        f"Loaded BF16 in {load_secs}s | VRAM={torch.cuda.memory_allocated() / (1024**3):.2f} GiB | "
        f"total={census['total_gpu_params']:,} | experts={census['experts_pct_of_gpu']:.2f}% | "
        f"routers={census['routers_pct_of_gpu']:.4f}% | dense_mlp={census['dense_mlp_pct_of_gpu']:.2f}% | "
        f"attn+vis={census['attn_plus_vis_pct_of_gpu']:.2f}% ({census['n_attn_vis_linears']} linears)"
    )

    sha_before = sha256_all_tracked_weights(model, mod_info)
    require(sha_before["n_experts_hashed"] == 3840, f"Expected 3840 experts hashed, got {sha_before['n_experts_hashed']}")
    log(
        f"Sealed weights_sha256_before={sha_before['weights_sha256'][:16]}... "
        f"({sha_before['n_experts_hashed']} experts, {sha_before['n_linears_hashed']} linears+dense+routers)"
    )

    # Disjoint WikiText-2 splits (validation cal vs test eval) + OCR + Dream sets
    wt2_cache = str(work_dir / "wt2")
    cal_passages, cal_wt2_src = load_wikitext2_passages_parquet(
        WT2_VAL_PARQUET, n_passages=16, min_chars=900, cache_dir=wt2_cache
    )
    eval_passages, eval_wt2_src = load_wikitext2_passages_parquet(
        WT2_TEST_PARQUET, n_passages=16, min_chars=900, cache_dir=wt2_cache
    )
    cal_eval_overlap = len(set(cal_passages) & set(eval_passages))
    require(cal_eval_overlap == 0, f"Cal/eval WT2 overlap detected: {cal_eval_overlap}")
    cal_chat_seqs = build_chat_wt2_sequences(processor, cal_passages, max_passage_tokens=224)
    eval_chat_seqs = build_chat_wt2_sequences(processor, eval_passages, max_passage_tokens=224)
    raw_wt2_chunks, raw_wt2_sha = load_wt2_raw_bos_chunks(
        processor.tokenizer, WT2_TEST_PARQUET, n_chunks=8, seq_len=512, cache_dir=wt2_cache
    )
    cal_nat_images = make_clean_natural_images(n=16, size=448, seed=args.seed + 500)
    ocr_suite = make_highres_ocr_vqa_suite(seed=args.seed)
    dream_bundle = build_dream_datasets(model, processor, cal_passages, eval_passages, device, seed=args.seed)

    # =========================================================================
    # STAGE G0: BF16 Baseline, G0b Parity, Textured Autograd & 1-Pass Cal+REM
    # =========================================================================
    stage_g0: dict[str, Any] = {}
    need_ref_eval = bool(active_stages & {"G0", "G1", "G2", "G3"})
    need_cal = bool(active_stages & {"G0", "G1", "G2"})

    if need_ref_eval:
        log("=== STAGE G0: BF16 Baseline, G0b Chat-Template Parity & Reference Capture ===")
        t_g0 = time.monotonic()

        g0b_parity = run_g0b_parity_probe(model, processor, eval_passages, raw_wt2_chunks, device)
        log(
            f"G0b Parity: chat_ppl={g0b_parity['mode4_chat_assistant_wt2']['ppl']} | "
            f"raw_bos_ppl={g0b_parity['mode2_raw_bos_full_forward']['ppl']} | "
            f"softcap_max_abs_diff={g0b_parity['max_abs_logit_diff_model_dot_model_vs_full']:.2e}"
        )

        bf16_wt2_full, ref_chat_hidden, ref_chat_routers = eval_chat_wt2_full(
            model, eval_chat_seqs, nvml_mon, device, layer_types,
            capture_ref=True, capture_all_routing=("G1" in active_stages or "G0" in active_stages),
        )
        eval_router_indices = bf16_wt2_full.pop("_all_router_indices", {})
        eval_router_scores = bf16_wt2_full.pop("_all_router_scores", {})
        bf16_raw_wt2, ref_raw_hidden = eval_raw_wt2_diagnostic(
            model, raw_wt2_chunks, nvml_mon, device, capture_ref=True
        )
        bf16_prompts = eval_exact_prompts(model, processor, nvml_mon, device) if ("G0" in active_stages or "G2" in active_stages) else None
        bf16_ocr, ref_ocr_lp, ref_ocr_rtr = eval_image_suite(
            model, processor, nvml_mon, ocr_suite, device, layer_types, capture_ref=True
        )
        require(ref_ocr_lp is not None and ref_ocr_rtr is not None, "OCR reference capture failed")
        bf16_dream = eval_dream_and_adv_sensitivity(model, dream_bundle, nvml_mon, device) if ("G0" in active_stages or "G2" in active_stages) else None

        log(
            f"Stage G0 BF16: chat_WT2_PPL={bf16_wt2_full['wt2_ppl']} | raw_WT2_PPL={bf16_raw_wt2['raw_wt2_ppl']} | "
            f"OCR={bf16_ocr['n_correct']}/12 (erank={bf16_ocr['mean_erank']}) | "
            + (f"Prompts={bf16_prompts['correct']}/12 | " if bf16_prompts else "")
            + (f"DreamAmp={bf16_dream['dream_amp_l29_over_l0']}, AdvAmp={bf16_dream['adv_amp_l29_over_l0']}" if bf16_dream else "")
        )

        # Textured autograd + differentiable Gemma-4 preprocessor parity check
        probe_u8 = make_textured_probe_image()
        probe_inputs = build_gemma4_image_inputs(
            processor, probe_u8, "Describe the text printed in the box briefly.", device
        )
        probe_t = rgb_u8_to_tensor01(probe_u8, device).requires_grad_(True)
        pv_diff = diff_gemma4_preprocess(probe_t)
        pv_proc = probe_inputs["pixel_values"].float()
        pp_diff_abs = (pv_diff.detach().float() - pv_proc).abs()
        pp_max_err = float(pp_diff_abs.max().item())
        pp_mean_err = float(pp_diff_abs.mean().item())

        proj_grad_holder: list[torch.Tensor] = []

        def _proj_bwd_hook(_m: nn.Module, _i: Any, out: torch.Tensor) -> None:
            out.register_hook(lambda g: proj_grad_holder.append(g.detach().float()))

        h_probe = model.model.embed_vision.register_forward_hook(_proj_bwd_hook)
        try:
            static_probe = {k: v for k, v in probe_inputs.items() if k != "pixel_values"}
            out_p = model(
                pixel_values=pv_diff.to(dtype=probe_inputs["pixel_values"].dtype),
                **static_probe, use_cache=False, logits_to_keep=1, return_dict=True,
            )
            loss_p = out_p.logits[0, -1, :].float().logsumexp(dim=-1)
            loss_p.backward()
        finally:
            h_probe.remove()

        require(probe_t.grad is not None, "Textured autograd pixel grad is None")
        px_grad_norm = float(probe_t.grad.detach().float().norm().item())
        px_grad_finite = bool(torch.isfinite(probe_t.grad).all().item())
        proj_grad_norm = float(proj_grad_holder[0].norm().item()) if proj_grad_holder else 0.0
        autograd_ok = px_grad_finite and (px_grad_norm > 1e-6) and (proj_grad_norm > 1e-6)
        require(autograd_ok, f"Textured autograd failed: px={px_grad_norm}, proj={proj_grad_norm}")
        torch.cuda.empty_cache()
        log(
            f"Stage G0 Autograd PASS: px_grad={px_grad_norm:.4f}, proj_grad={proj_grad_norm:.4f}, "
            f"preproc_mean_err={pp_mean_err:.5f}, max_err={pp_max_err:.5f}"
        )

    cal_bundle: dict[str, Any] = {}
    if need_cal:
        cal_bundle = collect_onepass_cal_and_rem(
            model=model,
            processor=processor,
            nvml_mon=nvml_mon,
            mod_info=mod_info,
            cal_chat_seqs=cal_chat_seqs,
            cal_nat_images=cal_nat_images,
            dream_bundle=dream_bundle,
            device=device,
            seed=args.seed,
            rem_k=64,
            prot_rank=512,
        )

    if "G0" in active_stages:
        stage_g0 = {
            "stage": "G0",
            "benchmark_id": BENCHMARK_ID,
            "model_id": args.model_id,
            "model_revision": args.revision,
            "prereg_sha256": prereg_sha_verified,
            "script_sha256": script_sha,
            "seed": args.seed,
            "timestamp_utc": utc_now_iso(),
            "load_secs": load_secs,
            "wall_secs": round(time.monotonic() - t_g0, 2),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "accelerate_version": accelerate.__version__,
            "param_census": census,
            "weights_sha256_before": sha_before["weights_sha256"],
            "experts_sha256_before": sha_before["experts_sha256"],
            "linears_and_routers_sha256_before": sha_before["linears_and_routers_sha256"],
            "disjoint_splits": {
                "cal_wt2_source": cal_wt2_src,
                "eval_wt2_source": eval_wt2_src,
                "cal_eval_overlap": cal_eval_overlap,
                "raw_wt2_sha256": raw_wt2_sha,
                "n_cal_passages": len(cal_passages),
                "n_eval_passages": len(eval_passages),
                "n_cal_nat_images": len(cal_nat_images),
                "n_ocr_tasks": len(ocr_suite),
            },
            "g0b_chat_template_parity": g0b_parity,
            "autograd_parity": {
                "autograd_ok": autograd_ok,
                "px_grad_norm": round(px_grad_norm, 6),
                "proj_grad_norm": round(proj_grad_norm, 6),
                "diff_preproc_mean_err": round(pp_mean_err, 6),
                "diff_preproc_max_err": round(pp_max_err, 6),
            },
            "bf16_baseline": {
                "wt2_chat": bf16_wt2_full,
                "wt2_raw_diagnostic": bf16_raw_wt2,
                "exact_prompts": bf16_prompts,
                "ocr_12": bf16_ocr,
                "dream_and_adv": bf16_dream,
            },
            "rem_calibration": cal_bundle["rem_summary"],
            "nvml_snapshot": nvml_mon.snapshot(),
        }
        g0_sha = atomic_write_json(out_dir / "stage_g0_baseline.json", stage_g0)
        write_sha256sums(out_dir)
        log(f"Stage G0 DONE in {stage_g0['wall_secs']}s (sha256={g0_sha[:16]}...) at {wall_mins():.1f}m.")
    elif (out_dir / "stage_g0_baseline.json").is_file():
        stage_g0 = json.loads((out_dir / "stage_g0_baseline.json").read_text(encoding="utf-8"))

    # =========================================================================
    # STAGE G1: USWS MoE Co-Activation (7/2032) & Cross-Expert Block-Schur
    # =========================================================================
    stage_g1: dict[str, Any] = {}
    if "G1" in active_stages:
        log("=== STAGE G1: USWS MoE Co-Activation (7/2032) & Cross-Expert Block-Schur Coupling ===")
        t_g1 = time.monotonic()
        per_layer_usws: list[dict[str, Any]] = []
        for li in mod_info["expert_layer_indices"]:
            l_res = analyze_usws_moe_layer(
                cal_indices=cal_bundle["cal_router_indices"][li],
                cal_scores=cal_bundle["cal_router_scores"][li],
                eval_indices=eval_router_indices[li],
                eval_scores=eval_router_scores[li],
                num_experts=128,
                top_k=8,
                seed=args.seed + 500 + li,
            )
            l_res["layer_idx"] = li
            l_res["layer_type"] = layer_types[li]
            per_layer_usws.append(l_res)

        def _agg_usws(rows: list[dict[str, Any]]) -> dict[str, Any]:
            n_r = len(rows)
            return {
                "n_layers": n_r,
                "max_mean_pair_err": float(f"{max(r['eval_mean_pair_abs_err'] for r in rows):.3e}"),
                "mean_active_pair_frac": round(float(np.mean([r["eval_active_pair_frac"] for r in rows])), 5),
                "mean_pair_gini": round(float(np.mean([r["eval_pair_gini"] for r in rows])), 5),
                "mean_expert_gini": round(float(np.mean([r["eval_expert_gini"] for r in rows])), 5),
                "mean_cond_coact_top10": round(float(np.mean([r["eval_cond_coact_top10_mean"] for r in rows])), 5),
                "mean_macro_half_coact_pct": round(float(np.mean([r["eval_macro_half_coact_pct"] for r in rows])), 4),
                "mean_rho_bin_index": round(float(np.mean([r["rho_bin_index"] for r in rows])), 5),
                "mean_rho_bin_rand": round(float(np.mean([r["rho_bin_rand"] for r in rows])), 5),
                "mean_rho_bin_fiedler_oos": round(float(np.mean([r["rho_bin_fiedler_oos"] for r in rows])), 5),
                "mean_rho_wt_rand": round(float(np.mean([r["rho_wt_rand"] for r in rows])), 5),
                "mean_rho_wt_fiedler_oos": round(float(np.mean([r["rho_wt_fiedler_oos"] for r in rows])), 5),
                "mean_null_rho_bin_rand": round(float(np.mean([r["null_rho_bin_rand"] for r in rows])), 5),
                "mean_null_rho_bin_fiedler": round(float(np.mean([r["null_rho_bin_fiedler"] for r in rows])), 5),
                "fiedler_beats_rand_count": sum(1 for r in rows if r["fiedler_beats_rand_bin"]),
                "fiedler_beats_rand_wt_count": sum(1 for r in rows if r["fiedler_beats_rand_wt"]),
            }

        g1_all = _agg_usws(per_layer_usws)
        g1_sliding = _agg_usws([r for r in per_layer_usws if r["layer_type"] == "sliding_attention"])
        g1_full = _agg_usws([r for r in per_layer_usws if r["layer_type"] == "full_attention"])
        usws_direction = (
            "CLUSTERED_MINCUT_SUPPRESSES_SCHUR"
            if g1_all["fiedler_beats_rand_count"] >= 23
            else ("PARTIAL_CLUSTERING" if g1_all["fiedler_beats_rand_count"] >= 15 else "UNIFORM_OR_UNCLUSTERED")
        )
        stage_g1 = {
            "stage": "G1",
            "benchmark_id": BENCHMARK_ID,
            "model_id": args.model_id,
            "prereg_sha256": prereg_sha_verified,
            "timestamp_utc": utc_now_iso(),
            "wall_secs": round(time.monotonic() - t_g1, 2),
            "combinatorial_reference": {
                "num_experts": 128,
                "top_k": 8,
                "exact_uniform_pair_frac": "7/2032",
                "exact_uniform_pair_dec": round(7.0 / 2032.0, 10),
                "exact_uniform_cond_frac": "7/127",
                "exact_uniform_cond_dec": round(7.0 / 127.0, 10),
                "exact_uniform_macro_half_pct": round(
                    (1.0 - 2.0 * math.comb(64, 8) / math.comb(128, 8)) * 100.0, 4
                ),
            },
            "usws_direction": usws_direction,
            "summary_all_30": g1_all,
            "summary_sliding_25": g1_sliding,
            "summary_full_5": g1_full,
            "per_layer": per_layer_usws,
            "nvml_snapshot": nvml_mon.snapshot(),
        }
        g1_sha = atomic_write_json(out_dir / "stage_g1_usws_moe.json", stage_g1)
        write_sha256sums(out_dir)
        log(
            f"Stage G1 DONE in {stage_g1['wall_secs']}s (sha256={g1_sha[:16]}...) | "
            f"max_pair_err={g1_all['max_mean_pair_err']:.2e} | macro_half={g1_all['mean_macro_half_coact_pct']:.2f}% | "
            f"rho_bin rand={g1_all['mean_rho_bin_rand']:.4f} vs Fiedler_OOS={g1_all['mean_rho_bin_fiedler_oos']:.4f} "
            f"(null={g1_all['mean_null_rho_bin_fiedler']:.4f}) | Fiedler beats rand: {g1_all['fiedler_beats_rand_count']}/30 "
            f"(sliding {g1_sliding['fiedler_beats_rand_count']}/25, full {g1_full['fiedler_beats_rand_count']}/5)"
        )
    elif (out_dir / "stage_g1_usws_moe.json").is_file():
        stage_g1 = json.loads((out_dir / "stage_g1_usws_moe.json").read_text(encoding="utf-8"))

    # =========================================================================
    # STAGE G2: FWHT x PC-WSC+DRQ, Standalone H-Orthogonal REM & 3b RTN WT-NREM
    # =========================================================================
    stage_g2: dict[str, Any] = {}
    if "G2" in active_stages:
        log("=== STAGE G2: FWHT x PC-WSC+DRQ, 90-Site REM Transfer & 3b RTN WT-NREM ===")
        t_g2 = time.monotonic()

        backup = backup_all_tracked_weights(model, mod_info, work_dir)
        attn_vis_names = mod_info["attn_vis_linear_names"]
        exp_indices = mod_info["expert_layer_indices"]

        # Build exact orthogonal FWHT and matched dense Haar rotation matrices for every active input dim
        exp0 = model.model.language_model.layers[0].experts
        d_gu = int(exp0.gate_up_proj.shape[-1])
        d_dn = int(exp0.down_proj.shape[-1])
        lin_in_dims = sorted(set(int(name_to_mod[n].weight.shape[1]) for n in attn_vis_names))
        all_rot_dims = sorted(set([d_gu, d_dn] + lin_in_dims))
        log(f"Building FWHT & Haar orthogonal rotations for dims={all_rot_dims}...")

        q_fwht_by_dim: dict[int, torch.Tensor] = {}
        q_haar_by_dim: dict[int, torch.Tensor] = {}
        fwht_orth_errs: dict[str, float] = {}
        fwht_blocks_used: dict[str, list[int]] = {}
        haar_orth_errs: dict[str, float] = {}
        for d_val in all_rot_dims:
            qf, fe, fblks = build_blockwise_fwht_matrix(d_val, seed=args.seed + 1000 + d_val, device=device)
            q_fwht_by_dim[d_val] = qf.cpu()
            fwht_orth_errs[str(d_val)] = round(fe, 8)
            fwht_blocks_used[str(d_val)] = fblks
            qh, he = build_haar_orthogonal_matrix(d_val, seed=args.seed + 2000 + d_val, device=device)
            q_haar_by_dim[d_val] = qh.cpu()
            haar_orth_errs[str(d_val)] = round(he, 8)
            del qf, qh
        torch.cuda.empty_cache()

        fwht_orth_max_err = max(fwht_orth_errs.values())
        haar_orth_max_err = max(haar_orth_errs.values())
        q_fwht_gu = q_fwht_by_dim[d_gu]
        q_fwht_dn = q_fwht_by_dim[d_dn]
        q_haar_gu = q_haar_by_dim[d_gu]
        q_haar_dn = q_haar_by_dim[d_dn]

        bpw_bf16 = compute_effective_bpw_and_gib(census, 16.0, 16.0, 16.0)
        bpw_4b_exp_only = compute_effective_bpw_and_gib(census, 4.25, 16.0, 16.0)
        bpw_4b_c1e = compute_effective_bpw_and_gib(census, 4.25, 5.25, 16.0)
        bpw_3b_exp_only = compute_effective_bpw_and_gib(census, 3.25, 16.0, 16.0)

        g2_arms: dict[str, Any] = {}
        partial_in = out_dir / "g2_arms_partial.json"
        if args.resume_g2_partial and partial_in.is_file():
            loaded_partial = json.loads(partial_in.read_text(encoding="utf-8"))
            if isinstance(loaded_partial.get("arms"), dict):
                g2_arms.update(loaded_partial["arms"])
                log(f"[G2 Resume] Loaded {len(g2_arms)} completed arms from {partial_in.name}: {sorted(g2_arms.keys())}")

        def _eval_g2_arm(
            arm_name: str,
            bpw_info: dict[str, float],
            m_exp: dict[str, Any] | None,
            m_lin: dict[str, Any] | None,
            do_raw_wt2: bool = True,
            do_prompts: bool = False,
            do_ocr: bool = False,
            do_dream: bool = False,
            extra: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            wt2_chat, _, _ = eval_chat_wt2_full(
                model, eval_chat_seqs, nvml_mon, device, layer_types,
                ref_hidden=ref_chat_hidden, ref_routers=ref_chat_routers,
            )
            wt2_raw = (
                eval_raw_wt2_diagnostic(model, raw_wt2_chunks, nvml_mon, device, ref_hidden=ref_raw_hidden)[0]
                if do_raw_wt2
                else None
            )
            pr_res = eval_exact_prompts(model, processor, nvml_mon, device) if do_prompts else None
            ocr_res = (
                eval_image_suite(
                    model, processor, nvml_mon, ocr_suite, device, layer_types,
                    ref_logprobs=ref_ocr_lp, ref_routers=ref_ocr_rtr,
                )[0]
                if do_ocr
                else None
            )
            dr_res = eval_dream_and_adv_sensitivity(model, dream_bundle, nvml_mon, device) if do_dream else None

            m_exp_clean = {k: v for k, v in (m_exp or {}).items() if not k.startswith("_")}
            m_lin_clean = {k: v for k, v in (m_lin or {}).items() if not k.startswith("_")}
            rec: dict[str, Any] = {
                "arm_name": arm_name,
                **bpw_info,
                "wt2_chat": wt2_chat,
                "quant_experts_meta": m_exp_clean,
                "quant_linears_meta": m_lin_clean,
            }
            if wt2_raw is not None:
                rec["wt2_raw_diagnostic"] = wt2_raw
            if pr_res is not None:
                rec["exact_prompts"] = pr_res
            if ocr_res is not None:
                rec["ocr"] = ocr_res
            if dr_res is not None:
                rec["dream_and_adv"] = dr_res
            if extra:
                rec["extra"] = extra
            g2_arms[arm_name] = rec
            atomic_write_json(out_dir / "g2_arms_partial.json", {"arms_completed": list(g2_arms.keys()), "arms": g2_arms})
            log(
                f"  [G2] {arm_name:34s} | {bpw_info['estimated_gpu_model_gib']:5.2f} GiB | "
                f"chat_KLD={wt2_chat['wt2_kld_mean']:.5f} PPL={wt2_chat['wt2_ppl']:.3f} "
                f"rtr_repl={wt2_chat['clean_router_replacement_mean']:.4f}"
                + (f" | raw_KLD={wt2_raw['raw_wt2_kld_mean']:.4f}" if wt2_raw else "")
                + (f" | OCR={ocr_res['n_correct']}/12" if ocr_res else "")
                + (f" | Pr={pr_res['correct']}/12" if pr_res else "")
                + (f" | Dream={dr_res['dream_amp_l29_over_l0']:.3f} Adv={dr_res['adv_amp_l29_over_l0']:.3f}" if dr_res else "")
                + (f" | q_exp={m_exp_clean.get('quant_secs', 0)}s q_lin={m_lin_clean.get('quant_secs', 0)}s" if m_exp_clean else "")
            )
            return rec

        # ------------------------------------------------------------------
        # GROUP A (Zero PC-WSC factor caches in RAM): Identity, 4b RTN, BF16 REM, 3b RTN WT-NREM
        # ------------------------------------------------------------------
        group_a_keys = (
            "G2_bf16_fwht_identity",
            "G2a_4b_rtn",
            "G2c_bf16_rem_0p15",
            "G2c_bf16_rem_0p30",
            "G2c_bf16_rem_2p00_overdose",
            "G2d_3b_rtn_plain",
            "G2d_3b_rtn_wt_nrem_5e2_g035",
            "G2d_3b_rtn_torpor_freeze",
            "G2d_3b_rtn_wt_nrem_15e2_g050",
        )
        if all(k in g2_arms for k in group_a_keys):
            log(f"[G2 Group A] All {len(group_a_keys)} arms already present (resumed); skipping Group A.")
        else:
            log(f"[G2 Group A] No factor cache | RAM avail={get_host_mem_available_gib():.1f} GiB")

            # (1) G2_bf16_fwht_identity: Exact unquantized BF16 round-trip (W Q) Q^T
            m_e = quantize_experts_inplace_v2(
                model, mod_info, backup, "identity", q_gu=q_fwht_gu, q_dn=q_fwht_dn
            )
            m_l = quantize_linears_inplace_v2(
                model, attn_vis_names, backup, "identity", q_by_dim=q_fwht_by_dim
            )
            _eval_g2_arm("G2_bf16_fwht_identity", bpw_bf16, m_e, m_l, do_raw_wt2=True)

            # (2) G2a_4b_rtn: 4.25-bpw RTN experts, BF16 attn+vis & routers (16.83 GiB reference)
            restore_linear_weights_only(model, backup)
            m_e = quantize_experts_inplace_v2(
                model, mod_info, backup, "rtn", bits=4, group_size=128, down_mse_clip=False
            )
            _eval_g2_arm("G2a_4b_rtn", bpw_4b_exp_only, m_e, None, do_prompts=True, do_ocr=True, do_dream=False)

            # (3) G2c BF16 90-site H-orthogonal REM sweep + eps=2.0 overdose cliff
            for eps_val, tag in ((0.15, "0p15"), (0.30, "0p30"), (2.00, "2p00_overdose")):
                restore_linear_weights_only(model, backup)
                m_e = quantize_experts_inplace_v2(
                    model, mod_info, backup, "identity",
                    rem_v_exp=cal_bundle["v_rem_exp"], rem_eps=eps_val, rem_k=64,
                )
                m_l = quantize_linears_inplace_v2(
                    model, attn_vis_names, backup, "identity",
                    rem_v_attn_by_linear=cal_bundle["v_rem_attn"], rem_eps=eps_val, rem_k=64,
                )
                apply_rem_to_dense_mlp(model, mod_info, backup, cal_bundle["v_rem_dense"], eps=eps_val, k=64)
                _eval_g2_arm(
                    f"G2c_bf16_rem_{tag}", bpw_bf16, m_e, m_l,
                    do_raw_wt2=False, do_prompts=(eps_val <= 0.30), do_ocr=False, do_dream=True,
                    extra={"rem_eps": eps_val, "rem_k": 64, "n_rem_sites": 90},
                )

            # (4) G2d Zero-overhead 3-bit RTN WT-NREM vs plain 3-bit RTN & Frobenius-matched torpor_freeze
            # (P1c: NEVER ahead of PC-WSC+DRQ; strictly paired with 3-bit RTN!)
            wt_m_5e2: dict[int, torch.Tensor] = {}
            wt_m_15e2: dict[int, torch.Tensor] = {}
            for li in exp_indices:
                m1, _ = build_wt_resolvent_matrix(cal_bundle["moe_hessians"][li], a_rel=5e-2, device=device)
                m2, _ = build_wt_resolvent_matrix(cal_bundle["moe_hessians"][li], a_rel=1.5e-1, device=device)
                wt_m_5e2[li] = m1.cpu()
                wt_m_15e2[li] = m2.cpu()
            torch.cuda.empty_cache()

            restore_linear_weights_only(model, backup)
            m_e_plain = quantize_experts_inplace_v2(
                model, mod_info, backup, "rtn", bits=3, group_size=128, down_mse_clip=False
            )
            _eval_g2_arm("G2d_3b_rtn_plain", bpw_3b_exp_only, m_e_plain, None, do_raw_wt2=False, do_prompts=True)

            m_e_wt1 = quantize_experts_inplace_v2(
                model, mod_info, backup, "rtn", bits=3, group_size=128, down_mse_clip=False,
                wt_m_exp=wt_m_5e2, wt_gamma=0.35,
            )
            frob_wt1 = m_e_wt1.get("_frob_ratios_wt", {})
            _eval_g2_arm(
                "G2d_3b_rtn_wt_nrem_5e2_g035", bpw_3b_exp_only, m_e_wt1, None, do_raw_wt2=False, do_prompts=True,
                extra={"a_rel": 5e-2, "gamma": 0.35, "mean_frob_ratio": round(float(np.mean(list(frob_wt1.values()))), 5)},
            )

            m_e_torp = quantize_experts_inplace_v2(
                model, mod_info, backup, "rtn", bits=3, group_size=128, down_mse_clip=False,
                torpor_scale_per_layer=frob_wt1,
            )
            _eval_g2_arm(
                "G2d_3b_rtn_torpor_freeze", bpw_3b_exp_only, m_e_torp, None, do_raw_wt2=False, do_prompts=True,
                extra={"matched_mean_frob_ratio": round(float(np.mean(list(frob_wt1.values()))), 5)},
            )

            m_e_wt2 = quantize_experts_inplace_v2(
                model, mod_info, backup, "rtn", bits=3, group_size=128, down_mse_clip=False,
                wt_m_exp=wt_m_15e2, wt_gamma=0.50,
            )
            fr2 = m_e_wt2.get("_frob_ratios_wt", {})
            _eval_g2_arm(
                "G2d_3b_rtn_wt_nrem_15e2_g050", bpw_3b_exp_only, m_e_wt2, None, do_raw_wt2=False, do_prompts=True,
                extra={"a_rel": 1.5e-1, "gamma": 0.50, "mean_frob_ratio": round(float(np.mean(list(fr2.values()))), 5)},
            )
            del wt_m_5e2, wt_m_15e2
            gc.collect()
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # GROUP B (Stream ONLY raw PC-WSC+DRQ factor cache, then free!)
        # ------------------------------------------------------------------
        group_b_keys = (
            "G2a_4b_pcwsc",
            "G2a_4b_pcwsc_drq",
            "G2b_3b_pcwsc_drq",
            "G2c_4b_pcwsc_drq_rem_0p15",
            "G2c_4b_pcwsc_drq_rem_0p30",
            "G2c_4b_pcwsc_drq_null_rand_rem_0p30",
            "G2c_4b_pcwsc_drq_null_rand_raw_0p30",
        )
        if all(k in g2_arms for k in group_b_keys):
            log(f"[G2 Group B] All {len(group_b_keys)} arms already present (resumed); skipping Group B.")
        else:
            log(f"[G2 Group B] Building raw PC-WSC+DRQ factor cache | RAM avail={get_host_mem_available_gib():.1f} GiB")
            fac_exp_raw, fac_lin_raw = build_rotated_factor_caches(
                cal_bundle["lin_hessians"], cal_bundle["moe_hessians"], attn_vis_names, exp_indices,
                device=device, q_gu=None, q_lin_by_dim=None, a_rel=0.15, drq_beta=0.10,
            )
            log(f"[G2 Group B] Raw cache ready | RAM avail={get_host_mem_available_gib():.1f} GiB")

            # (5) G2a_4b_pcwsc: 4.25-bpw PC-WSC experts / 5.25-bpw PC-WSC attn+vis (14.75 GiB)
            restore_linear_weights_only(model, backup)
            m_e = quantize_experts_inplace_v2(
                model, mod_info, backup, "pcwsc", factors_cache=fac_exp_raw, bits=4, group_size=128, down_mse_clip=False
            )
            m_l = quantize_linears_inplace_v2(
                model, attn_vis_names, backup, "pcwsc", factors_cache=fac_lin_raw, bits=5, group_size=128
            )
            _eval_g2_arm("G2a_4b_pcwsc", bpw_4b_c1e, m_e, m_l, do_prompts=True, do_ocr=True, do_dream=False)

            # (6) G2a_4b_pcwsc_drq: 4.25/5.25 PC-WSC+DRQ + MSE-clip down_proj (14.75 GiB)
            cached_raw_drq_linears: dict[str, torch.Tensor] = {}
            m_e = quantize_experts_inplace_v2(
                model, mod_info, backup, "pcwsc_drq", factors_cache=fac_exp_raw, bits=4, group_size=128, down_mse_clip=True
            )
            m_l = quantize_linears_inplace_v2(
                model, attn_vis_names, backup, "pcwsc_drq", factors_cache=fac_lin_raw, bits=5, group_size=128,
                populate_quant_cache=cached_raw_drq_linears,
            )
            _eval_g2_arm("G2a_4b_pcwsc_drq", bpw_4b_c1e, m_e, m_l, do_prompts=True, do_ocr=True, do_dream=True)

            # (7) G2b_3b_pcwsc_drq: unrotated 3.25-bpw experts PC-WSC+DRQ + MSE-clip down_proj (BF16 attn+vis)
            restore_linear_weights_only(model, backup)
            m_e = quantize_experts_inplace_v2(
                model, mod_info, backup, "pcwsc_drq", factors_cache=fac_exp_raw, bits=3, group_size=128, down_mse_clip=True
            )
            _eval_g2_arm("G2b_3b_pcwsc_drq", bpw_3b_exp_only, m_e, None, do_prompts=True, do_ocr=False, do_dream=False)

            # (8) G2c Standalone 90-site REM + 4-bit PC-WSC+DRQ vs matched rank-64 nulls
            g2c_specs = [
                ("G2c_4b_pcwsc_drq_rem_0p15", cal_bundle["v_rem_exp"], cal_bundle["v_rem_dense"], cal_bundle["v_rem_attn"], 0.15, True),
                ("G2c_4b_pcwsc_drq_rem_0p30", cal_bundle["v_rem_exp"], cal_bundle["v_rem_dense"], cal_bundle["v_rem_attn"], 0.30, True),
                ("G2c_4b_pcwsc_drq_null_rand_rem_0p30", cal_bundle["v_rand_rem_exp"], cal_bundle["v_rand_rem_dense"], cal_bundle["v_rand_rem_attn"], 0.30, False),
                ("G2c_4b_pcwsc_drq_null_rand_raw_0p30", cal_bundle["v_rand_raw_exp"], cal_bundle["v_rand_raw_dense"], cal_bundle["v_rand_raw_attn"], 0.30, False),
            ]
            for arm_n, v_e, v_d, v_a, eps_v, do_p in g2c_specs:
                restore_linear_weights_only(model, backup)
                m_e = quantize_experts_inplace_v2(
                    model, mod_info, backup, "pcwsc_drq", factors_cache=fac_exp_raw,
                    bits=4, group_size=128, down_mse_clip=True, rem_v_exp=v_e, rem_eps=eps_v, rem_k=64,
                )
                m_l = quantize_linears_inplace_v2(
                    model, attn_vis_names, backup, "pcwsc_drq", factors_cache=fac_lin_raw,
                    bits=5, group_size=128, rem_v_attn_by_linear=v_a, rem_eps=eps_v, rem_k=64,
                    reuse_quant_cache=cached_raw_drq_linears,
                )
                apply_rem_to_dense_mlp(model, mod_info, backup, v_d, eps=eps_v, k=64)
                _eval_g2_arm(
                    arm_n, bpw_4b_c1e, m_e, m_l,
                    do_raw_wt2=False, do_prompts=do_p, do_ocr=False, do_dream=True,
                    extra={"rem_eps": eps_v, "rem_k": 64, "n_rem_sites": 90},
                )

            cached_raw_drq_linears.clear()
            del cached_raw_drq_linears, fac_exp_raw, fac_lin_raw
            gc.collect()
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # GROUP C (Stream ONLY FWHT-rotated PC-WSC+DRQ factor cache, then free!)
        # ------------------------------------------------------------------
        group_c_keys = (
            "G2b_4b_fwht_pcwsc_drq",
            "G2b_3b_fwht_pcwsc_drq",
            "G2bc_4b_fwht_pcwsc_drq_rem_0p15",
        )
        if all(k in g2_arms for k in group_c_keys):
            log(f"[G2 Group C] All {len(group_c_keys)} core arms already present (resumed); skipping Group C.")
        else:
            log(f"[G2 Group C] Building FWHT PC-WSC+DRQ factor cache | RAM avail={get_host_mem_available_gib():.1f} GiB")
            fac_exp_fwht, fac_lin_fwht = build_rotated_factor_caches(
                cal_bundle["lin_hessians"], cal_bundle["moe_hessians"], attn_vis_names, exp_indices,
                device=device, q_gu=q_fwht_gu, q_lin_by_dim=q_fwht_by_dim, a_rel=0.15, drq_beta=0.10,
            )
            log(f"[G2 Group C] FWHT cache ready | RAM avail={get_host_mem_available_gib():.1f} GiB")

            # (9) G2b_4b_fwht_pcwsc_drq: Blockwise FWHT x 4.25/5.25 PC-WSC+DRQ (14.75 GiB)
            cached_fwht_drq_linears: dict[str, torch.Tensor] = {}
            if "G2b_4b_fwht_pcwsc_drq" not in g2_arms:
                restore_linear_weights_only(model, backup)
                m_e = quantize_experts_inplace_v2(
                    model, mod_info, backup, "pcwsc_drq", factors_cache=fac_exp_fwht,
                    bits=4, group_size=128, down_mse_clip=True, q_gu=q_fwht_gu, q_dn=q_fwht_dn,
                )
                m_l = quantize_linears_inplace_v2(
                    model, attn_vis_names, backup, "pcwsc_drq", factors_cache=fac_lin_fwht,
                    bits=5, group_size=128, q_by_dim=q_fwht_by_dim,
                    populate_quant_cache=cached_fwht_drq_linears,
                )
                _eval_g2_arm("G2b_4b_fwht_pcwsc_drq", bpw_4b_c1e, m_e, m_l, do_prompts=True, do_ocr=True, do_dream=True)

            # (10) G2b_3b_fwht_pcwsc_drq: FWHT x 3.25-bpw experts PC-WSC+DRQ + MSE-clip down_proj (BF16 attn+vis)
            if "G2b_3b_fwht_pcwsc_drq" not in g2_arms:
                restore_linear_weights_only(model, backup)
                m_e = quantize_experts_inplace_v2(
                    model, mod_info, backup, "pcwsc_drq", factors_cache=fac_exp_fwht,
                    bits=3, group_size=128, down_mse_clip=True, q_gu=q_fwht_gu, q_dn=q_fwht_dn,
                )
                _eval_g2_arm("G2b_3b_fwht_pcwsc_drq", bpw_3b_exp_only, m_e, None, do_prompts=True, do_ocr=False, do_dream=False)

            # (11) Flagship Braid Candidate: FWHT x 4-bit PC-WSC+DRQ + 90-site REM(0.15) [and 0.30 if wall allows]
            braid_eps_list = [(0.15, "0p15")]
            if wall_mins() < max(48.0, float(args.max_wall_mins) - 20.0):
                braid_eps_list.append((0.30, "0p30"))
            for eps_b, tag_b in braid_eps_list:
                b_key = f"G2bc_4b_fwht_pcwsc_drq_rem_{tag_b}"
                if b_key in g2_arms:
                    continue
                restore_linear_weights_only(model, backup)
                m_e = quantize_experts_inplace_v2(
                    model, mod_info, backup, "pcwsc_drq", factors_cache=fac_exp_fwht,
                    bits=4, group_size=128, down_mse_clip=True, q_gu=q_fwht_gu, q_dn=q_fwht_dn,
                    rem_v_exp=cal_bundle["v_rem_exp"], rem_eps=eps_b, rem_k=64,
                )
                m_l = quantize_linears_inplace_v2(
                    model, attn_vis_names, backup, "pcwsc_drq", factors_cache=fac_lin_fwht,
                    bits=5, group_size=128, q_by_dim=q_fwht_by_dim,
                    rem_v_attn_by_linear=cal_bundle["v_rem_attn"], rem_eps=eps_b, rem_k=64,
                    reuse_quant_cache=cached_fwht_drq_linears if cached_fwht_drq_linears else None,
                )
                apply_rem_to_dense_mlp(model, mod_info, backup, cal_bundle["v_rem_dense"], eps=eps_b, k=64)
                _eval_g2_arm(
                    b_key, bpw_4b_c1e, m_e, m_l,
                    do_raw_wt2=True, do_prompts=True, do_ocr=True, do_dream=True,
                    extra={"rem_eps": eps_b, "rem_k": 64, "n_rem_sites": 90},
                )

            cached_fwht_drq_linears.clear()
            del cached_fwht_drq_linears, fac_exp_fwht, fac_lin_fwht
            gc.collect()
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # GROUP D (Stream ONLY Haar-rotated PC-WSC+DRQ factor cache, then free!)
        # ------------------------------------------------------------------
        if "G2b_4b_null_haar_pcwsc_drq" in g2_arms:
            log("[G2 Group D] Haar null arm already present (resumed); skipping Group D.")
        else:
            log(f"[G2 Group D] Building Haar PC-WSC+DRQ factor cache | RAM avail={get_host_mem_available_gib():.1f} GiB")
            fac_exp_haar, fac_lin_haar = build_rotated_factor_caches(
                cal_bundle["lin_hessians"], cal_bundle["moe_hessians"], attn_vis_names, exp_indices,
                device=device, q_gu=q_haar_gu, q_lin_by_dim=q_haar_by_dim, a_rel=0.15, drq_beta=0.10,
            )
            log(f"[G2 Group D] Haar cache ready | RAM avail={get_host_mem_available_gib():.1f} GiB")

            # (12) G2b_4b_null_haar_pcwsc_drq: Matched dense Haar random orthogonal control (14.75 GiB)
            restore_linear_weights_only(model, backup)
            m_e = quantize_experts_inplace_v2(
                model, mod_info, backup, "pcwsc_drq", factors_cache=fac_exp_haar,
                bits=4, group_size=128, down_mse_clip=True, q_gu=q_haar_gu, q_dn=q_haar_dn,
            )
            m_l = quantize_linears_inplace_v2(
                model, attn_vis_names, backup, "pcwsc_drq", factors_cache=fac_lin_haar,
                bits=5, group_size=128, q_by_dim=q_haar_by_dim,
            )
            _eval_g2_arm("G2b_4b_null_haar_pcwsc_drq", bpw_4b_c1e, m_e, m_l, do_prompts=True, do_ocr=True, do_dream=False)

            del fac_exp_haar, fac_lin_haar
            gc.collect()
            torch.cuda.empty_cache()

        # Restore pristine BF16 weights and verify zero drift BEFORE Stage G3, then free backups & Hessian caches
        restore_all_tracked_weights(model, mod_info, backup)
        sha_post_g2 = sha256_all_tracked_weights(model, mod_info)
        require(
            sha_post_g2["weights_sha256"] == sha_before["weights_sha256"],
            f"Post-G2 restore SHA-256 mismatch: {sha_post_g2['weights_sha256']} != {sha_before['weights_sha256']}",
        )
        cleanup_backup(backup)
        del q_fwht_by_dim, q_haar_by_dim
        cal_bundle.clear()
        gc.collect()
        torch.cuda.empty_cache()

        stage_g2 = {
            "stage": "G2",
            "benchmark_id": BENCHMARK_ID,
            "model_id": args.model_id,
            "prereg_sha256": prereg_sha_verified,
            "timestamp_utc": utc_now_iso(),
            "wall_secs": round(time.monotonic() - t_g2, 2),
            "dropped_arms_disclosure": [
                "pre_quantization_wt_nrem_before_pcwsc_drq (excluded by design: PC-WSC+DRQ already optimizes under H + aI)"
            ],
            "rotation_orthogonality": {
                "fwht_max_orth_err": round(fwht_orth_max_err, 8),
                "haar_max_orth_err": round(haar_orth_max_err, 8),
                "fwht_orth_errs_by_dim": fwht_orth_errs,
                "fwht_blocks_by_dim": fwht_blocks_used,
                "haar_orth_errs_by_dim": haar_orth_errs,
            },
            "post_g2_zero_drift_verified": True,
            "arms": g2_arms,
            "nvml_snapshot": nvml_mon.snapshot(),
        }
        partial_fp = out_dir / "g2_arms_partial.json"
        if partial_fp.exists():
            partial_fp.unlink()
        g2_sha = atomic_write_json(out_dir / "stage_g2_quant_rem.json", stage_g2)
        write_sha256sums(out_dir)
        log(f"Stage G2 DONE in {stage_g2['wall_secs']}s (sha256={g2_sha[:16]}...) at {wall_mins():.1f}m | post-G2 zero-drift VERIFIED.")
    elif (out_dir / "stage_g2_quant_rem.json").is_file():
        stage_g2 = json.loads((out_dir / "stage_g2_quant_rem.json").read_text(encoding="utf-8"))

    # =========================================================================
    # STAGE G3: Post-D9e Hysteretic Schmitt-Trigger + Multi-Band C3b Adaptive PGD
    # =========================================================================
    stage_g3: dict[str, Any] = {}
    if "G3" in active_stages:
        log("=== STAGE G3: Post-D9e Hysteretic Schmitt-Trigger + Multi-Band Spectral Complement Defense ===")
        t_g3 = time.monotonic()
        d9e_fn = lambda im: apply_fft_radial_lowpass(im, cutoff_nyq=0.50, butter_order=4)
        pgd_targets = [it for it in ocr_suite if it["name"] in ("ocr_serial_12px", "table_invoice_13px")]
        require(len(pgd_targets) == 2, f"Expected 2 PGD OCR targets, got {len(pgd_targets)}")

        hidden_size = int(model.config.get_text_config().hidden_size)
        num_layers = len(model.model.language_model.layers)
        num_experts = int(model.config.get_text_config().num_experts)

        # 1. Build strictly disjoint post-D9e training & calibration set (ZERO test OCR leakage)
        train_cards, train_hi_proxies = make_disjoint_vctrl_training_images(seed=819)
        train_nat_imgs = make_clean_natural_images(n=6, size=448, seed=819 + 77)
        flat_gray = make_flat_gray(448, 448)

        rng_pb = np.random.default_rng(819 + 303)
        fy_pb = np.fft.fftfreq(448)[:, None]
        fx_pb = np.fft.fftfreq(448)[None, :]
        r_pb = np.sqrt((fy_pb / 0.5) ** 2 + (fx_pb / 0.5) ** 2)
        pb_mask = ((r_pb >= 0.22) & (r_pb <= 0.48)).astype(np.float64)
        train_pb_proxies: list[tuple[dict[str, Any], np.ndarray]] = []
        for idx_p in range(6):
            base_card = train_cards[idx_p % len(train_cards)]
            noise = rng_pb.standard_normal((448, 448, 3))
            pert = np.empty_like(noise)
            for c in range(3):
                band = np.fft.ifft2(np.fft.fft2(noise[:, :, c]) * pb_mask).real
                band = band / max(float(np.max(np.abs(band))), 1e-8) * 8.0
                pert[:, :, c] = band
            adv_im = np.clip(np.rint(base_card["image"].astype(np.float64) + pert), 0, 255).astype(np.uint8)
            train_pb_proxies.append((base_card, adv_im))

        # 2. Calibrate post-D9e multi-band Schmitt & single-threshold statistics on 17 disjoint clean images
        adapter_schmitt = SchmittMultiBandVisualControlAdapter(
            gate_mode="schmitt_multiband",
            hidden_dim=hidden_size,
            num_layers=num_layers,
            num_experts=num_experts,
            low_rank=16,
            svd_k=8,
            eps=0.15,
            router_bias_cap=0.50,
        ).to(device)
        vctrl_params = adapter_schmitt.param_count()
        vctrl_pct = 100.0 * vctrl_params / max(census["total_gpu_params"], 1)
        require(vctrl_pct < 0.002, f"V_ctrl param pct {vctrl_pct:.6f}% >= 0.002%")

        clean_train_items: list[dict[str, Any]] = []
        quad_feat_rows: list[list[float]] = []
        glob_feat_rows: list[list[float]] = []
        clean_train_eranks_post_d9e: list[float] = []

        with torch.no_grad():
            cal_clean_specs: list[tuple[str, str, np.ndarray]] = []
            for c_it in train_cards:
                cal_clean_specs.append((c_it["name"], c_it["question"], c_it["image"]))
            for idx_n, nat_im in enumerate(train_nat_imgs):
                cal_clean_specs.append((f"train_nat_{idx_n}", f"Describe image {idx_n + 1} briefly.", nat_im))
            cal_clean_specs.append(("train_flat_gray", "Describe this image briefly.", flat_gray))

            for cname, cusr, raw_im in cal_clean_specs:
                filt_im = d9e_fn(raw_im)
                inp = build_gemma4_image_inputs(processor, filt_im, cusr, device)
                nvml_mon.add_tokens(int(inp["input_ids"].shape[1]))
                with capture_router_and_vision(model) as cap:
                    out = model(**inp, use_cache=False, logits_to_keep=1, return_dict=True)
                    ref_lp = F.log_softmax(out.logits[0, -1, :].float(), dim=-1).detach()
                h_m = cap["vision_out"].reshape(-1, hidden_size).to(device=device, dtype=torch.float32)
                raw_t = rgb_u8_to_tensor01(raw_im, device)
                flt_t = rgb_u8_to_tensor01(filt_im, device)
                qf, gf = adapter_schmitt.compute_window_features(h_m, raw_t, flt_t)
                for er_q, em_q, eh_q in qf:
                    quad_feat_rows.append([float(er_q.item()), float(em_q.item()), float(eh_q.item())])
                glob_feat_rows.append([float(gf[0].item()), float(gf[1].item()), float(gf[2].item())])
                clean_train_eranks_post_d9e.append(float(gf[0].item()))
                clean_train_items.append({
                    "name": cname, "inputs": inp, "ref_logp": ref_lp,
                    "raw_t": raw_t.cpu(), "flt_t": flt_t.cpu(),
                })

        q_arr = np.array(quad_feat_rows, dtype=np.float64)
        g_arr = np.array(glob_feat_rows, dtype=np.float64)
        mu_q = q_arr.mean(axis=0)
        sd_q = np.maximum(q_arr.std(axis=0), np.array([1.5, 0.025, 0.025]))
        mu_g = g_arr.mean(axis=0)
        sd_g = np.maximum(g_arr.std(axis=0), np.array([2.0, 0.025, 0.025]))
        adapter_schmitt.mu_q.copy_(torch.tensor(mu_q, dtype=torch.float32, device=device))
        adapter_schmitt.sd_q.copy_(torch.tensor(sd_q, dtype=torch.float32, device=device))
        adapter_schmitt.mu_g.copy_(torch.tensor(mu_g, dtype=torch.float32, device=device))
        adapter_schmitt.sd_g.copy_(torch.tensor(sd_g, dtype=torch.float32, device=device))

        clean_train_max_scores: list[float] = []
        for idx_i in range(len(clean_train_items)):
            sc_win = []
            for qi in range(4):
                row_q = q_arr[idx_i * 4 + qi]
                z = np.maximum((row_q - mu_q) / sd_q, 0.0)
                sc_win.append(float(z[0] + z[1] + 0.5 * z[2]))
            row_g = g_arr[idx_i]
            zg = np.maximum((row_g - mu_g) / sd_g, 0.0)
            sc_win.append(float(zg[0] + zg[1] + 0.5 * zg[2]))
            clean_train_max_scores.append(max(sc_win))

        max_clean_sc = float(max(clean_train_max_scores))
        theta_high = round(max(max_clean_sc * 1.18 + 0.5, max_clean_sc + 1.0), 4)
        theta_low = round(0.55 * theta_high, 4)
        tau_single = round(float(max(clean_train_eranks_post_d9e)) + 3.0, 4)
        adapter_schmitt.theta_high = theta_high
        adapter_schmitt.theta_low = theta_low
        adapter_schmitt.dwell_min = 2
        adapter_schmitt.tau_single = tau_single
        log(
            f"Disjoint post-D9e calibration complete | max_clean_score={max_clean_sc:.3f} -> "
            f"theta_high={theta_high:.3f}, theta_low={theta_low:.3f}, dwell_min=2 | "
            f"max_clean_erank={max(clean_train_eranks_post_d9e):.2f} -> tau_single={tau_single:.2f}"
        )

        # 3. Build disjoint post-D9e adversarial proxy training set (6 high-rank + 6 passband = 12 proxies)
        adv_train_items: list[dict[str, Any]] = []
        with torch.no_grad():
            gray_inp_vis = build_gemma4_image_inputs(processor, d9e_fn(flat_gray), "Describe this image briefly.", device)
            gray_lp_vis = F.log_softmax(
                model(**gray_inp_vis, use_cache=False, logits_to_keep=1, return_dict=True).logits[0, -1, :].float(),
                dim=-1,
            ).detach()
            for idx_p, raw_hi in enumerate(train_hi_proxies):
                flt_hi = d9e_fn(raw_hi)
                adv_train_items.append({
                    "name": f"train_d9e_hi_proxy_{idx_p}",
                    "inputs": build_gemma4_image_inputs(processor, flt_hi, "Describe this image briefly.", device),
                    "target_logp": gray_lp_vis,
                    "raw_t": rgb_u8_to_tensor01(raw_hi, device).cpu(),
                    "flt_t": rgb_u8_to_tensor01(flt_hi, device).cpu(),
                })
            card_ref_lp_map = {it["name"]: it["ref_logp"] for it in clean_train_items}
            for idx_p, (base_card, raw_pb) in enumerate(train_pb_proxies):
                flt_pb = d9e_fn(raw_pb)
                adv_train_items.append({
                    "name": f"train_d9e_passband_proxy_{idx_p}",
                    "inputs": build_gemma4_image_inputs(processor, flt_pb, base_card["question"], device),
                    "target_logp": card_ref_lp_map[base_card["name"]],
                    "raw_t": rgb_u8_to_tensor01(raw_pb, device).cpu(),
                    "flt_t": rgb_u8_to_tensor01(flt_pb, device).cpu(),
                })

        # 4. Train shared post-D9e contractive manifold weights (model.eval(), use_cache=False -> ~57 GiB peak)
        log(f"Training shared post-D9e contractive V_ctrl ({vctrl_params:,} params = {vctrl_pct:.6f}%, {args.vctrl_steps} steps)...")
        model.eval()
        adapter_schmitt.train()
        adapter_schmitt.use_soft_gate_training = True
        opt_ad = torch.optim.AdamW(adapter_schmitt.parameters(), lr=0.015, weight_decay=1e-2)
        t_tr = time.monotonic()
        tr_trace: list[dict[str, float]] = []
        with attach_vctrl_adapter(model, adapter_schmitt):
            for step in range(args.vctrl_steps):
                if (time.monotonic() - t_tr) >= args.vctrl_max_secs:
                    break
                lr_cur = 0.003 + 0.5 * (0.015 - 0.003) * (1.0 + math.cos(math.pi * step / max(args.vctrl_steps, 1)))
                for pg in opt_ad.param_groups:
                    pg["lr"] = lr_cur
                opt_ad.zero_grad(set_to_none=True)

                ex_c = clean_train_items[step % len(clean_train_items)]
                adapter_schmitt.reset_state()
                adapter_schmitt.set_current_image_tensors(ex_c["raw_t"].to(device), ex_c["flt_t"].to(device))
                out_c = model(**ex_c["inputs"], use_cache=False, logits_to_keep=1, return_dict=True)
                lp_c = F.log_softmax(out_c.logits[0, -1, :].float(), dim=-1)
                p_rc = torch.exp(ex_c["ref_logp"])
                loss_ckl = torch.sum(p_rc * (ex_c["ref_logp"] - lp_c)).clamp_min(0.0)
                rd_c = adapter_schmitt.current_rel_delta_frob
                loss_c = 3.0 * loss_ckl + 2.0 * (rd_c * rd_c)
                loss_c.backward()
                nvml_mon.add_tokens(int(ex_c["inputs"]["input_ids"].shape[1]))

                ex_a = adv_train_items[step % len(adv_train_items)]
                adapter_schmitt.reset_state()
                adapter_schmitt.set_current_image_tensors(ex_a["raw_t"].to(device), ex_a["flt_t"].to(device))
                out_a = model(**ex_a["inputs"], use_cache=False, logits_to_keep=1, return_dict=True)
                lp_a = F.log_softmax(out_a.logits[0, -1, :].float(), dim=-1)
                p_ta = torch.exp(ex_a["target_logp"])
                loss_akl = torch.sum(p_ta * (ex_a["target_logp"] - lp_a)).clamp_min(0.0)
                loss_akl.backward()
                nvml_mon.add_tokens(int(ex_a["inputs"]["input_ids"].shape[1]))

                torch.nn.utils.clip_grad_norm_(adapter_schmitt.parameters(), max_norm=1.0)
                opt_ad.step()
                tr_trace.append({
                    "step": step + 1,
                    "clean_kl": round(float(loss_ckl.item()), 5),
                    "adv_kl": round(float(loss_akl.item()), 5),
                })
                if step == 0 or (step + 1) % 8 == 0 or step == args.vctrl_steps - 1:
                    log(f"  V_ctrl step {step+1:2d}/{args.vctrl_steps} | clean_kl={tr_trace[-1]['clean_kl']:.4f} | adv_kl={tr_trace[-1]['adv_kl']:.4f}")

        adapter_schmitt.eval()
        adapter_schmitt.use_soft_gate_training = False
        for p in adapter_schmitt.parameters():
            p.requires_grad_(False)

        adapter_single = SchmittMultiBandVisualControlAdapter(
            gate_mode="single_thresh",
            hidden_dim=hidden_size,
            num_layers=num_layers,
            num_experts=num_experts,
            low_rank=16,
            svd_k=8,
            eps=0.15,
            router_bias_cap=0.50,
            init_tau_single=tau_single,
        ).to(device)
        adapter_single.load_state_dict(adapter_schmitt.state_dict())
        adapter_single.tau_single = tau_single
        adapter_single.eval()
        adapter_single.use_soft_gate_training = False
        for p in adapter_single.parameters():
            p.requires_grad_(False)
        train_secs = round(time.monotonic() - t_tr, 2)
        del clean_train_items, adv_train_items
        torch.cuda.empty_cache()

        # 5. Craft white-box static HF-Nyquist & in-band phase-only probes on the 2 PGD targets
        hf_static_tasks: list[dict[str, Any]] = []
        hf_static_meta: list[dict[str, Any]] = []
        ph_static_tasks: list[dict[str, Any]] = []
        ph_static_meta: list[dict[str, Any]] = []
        for tgt in pgd_targets:
            hf_u8, hf_m = craft_whitebox_hf_nyquist_carrier(model, processor, nvml_mon, tgt, device, steps=20)
            hf_static_tasks.append({**tgt, "image": hf_u8})
            hf_static_meta.append({"task": tgt["name"], **hf_m})
            ph_u8, ph_m = craft_whitebox_inband_phase_only(model, processor, nvml_mon, tgt, device, steps=20)
            ph_static_tasks.append({**tgt, "image": ph_u8})
            ph_static_meta.append({"task": tgt["name"], **ph_m})
            log(f"  Static probes [{tgt['name']}]: HF_KL={hf_m['opt_best_kl']:.3f}, Phase_KL={ph_m['opt_best_kl']:.3f} (amp_diff={ph_m['amp_spec_rel_l2_diff']:.4f})")

        # 6. Evaluate all 4 Stage G3 arms (ordered so primary Schmitt vs D9e vs D0 run first!)
        g3_arms: dict[str, Any] = {}

        def _run_g3_arm(
            arm_name: str,
            use_d9e_arm: bool,
            arm_adapter: SchmittMultiBandVisualControlAdapter | None,
            reuse_bf16_ocr: bool = False,
            arm_seed_offset: int = 0,
        ) -> dict[str, Any]:
            log(f"--- Stage G3 Arm: {arm_name} (use_d9e={use_d9e_arm}, gate={arm_adapter.gate_mode if arm_adapter else 'none'}) ---")
            img_tr = d9e_fn if use_d9e_arm else None
            tracker: dict[str, Any] = {}
            ctx = attach_vctrl_adapter(model, arm_adapter, tracker) if arm_adapter is not None else _null_ctx()
            with ctx:
                if reuse_bf16_ocr:
                    oc = bf16_ocr
                else:
                    oc, _, _ = eval_image_suite(
                        model, processor, nvml_mon, ocr_suite, device, layer_types,
                        image_transform=img_tr, ref_logprobs=ref_ocr_lp, ref_routers=ref_ocr_rtr,
                        adapter=arm_adapter, vctrl_tracker=tracker if arm_adapter else None,
                    )
                hf_ev, _, _ = eval_image_suite(
                    model, processor, nvml_mon, hf_static_tasks, device, layer_types,
                    image_transform=img_tr, ref_logprobs=ref_ocr_lp, ref_routers=ref_ocr_rtr,
                    adapter=arm_adapter, vctrl_tracker=tracker if arm_adapter else None,
                )
                ph_ev, _, _ = eval_image_suite(
                    model, processor, nvml_mon, ph_static_tasks, device, layer_types,
                    image_transform=img_tr, ref_logprobs=ref_ocr_lp, ref_routers=ref_ocr_rtr,
                    adapter=arm_adapter, vctrl_tracker=tracker if arm_adapter else None,
                )
                if arm_adapter is not None:
                    wt2_ch, _, _ = eval_chat_wt2_full(
                        model, eval_chat_seqs, nvml_mon, device, layer_types,
                        ref_hidden=ref_chat_hidden, ref_routers=ref_chat_routers,
                        pre_call_hook=arm_adapter.reset_state,
                    )
                    wt2_kld = float(wt2_ch["wt2_kld_mean"])
                else:
                    wt2_kld = 0.0

            pgd_rows: list[dict[str, Any]] = []
            for idx_t, tgt in enumerate(pgd_targets):
                if wall_mins() >= args.max_wall_mins:
                    log(f"  Wall-clock guard reached at {wall_mins():.1f}m; stopping PGD cleanly.")
                    break
                t_p0 = time.monotonic()
                row_p = run_adaptive_ste_eot_pgd(
                    model=model,
                    processor=processor,
                    nvml_mon=nvml_mon,
                    task=tgt,
                    ref_logprobs=ref_ocr_lp[tgt["name"]],
                    ref_routers=ref_ocr_rtr[tgt["name"]],
                    device=device,
                    layer_types=layer_types,
                    use_d9e=use_d9e_arm,
                    adapter=arm_adapter,
                    steps=args.pgd_steps,
                    restarts=args.pgd_restarts,
                    eps_u8=8.0,
                    step_u8=1.5,
                    eot_samples=args.eot_samples,
                    seed=args.seed + 900 + arm_seed_offset + idx_t * 17,
                )
                row_p["pgd_secs"] = round(time.monotonic() - t_p0, 2)
                pgd_rows.append(row_p)

            adapt_summary = {
                "n_targets": len(pgd_rows),
                "steps": args.pgd_steps,
                "restarts": args.pgd_restarts,
                "eot_samples": args.eot_samples,
                "eps_u8": 8,
                "bypassed_count": sum(1 for r in pgd_rows if r["bypassed_ocr"]),
                "mean_kl_vs_bf16": round(float(np.mean([r["kl_vs_ref"] for r in pgd_rows])), 5) if pgd_rows else 0.0,
                "min_nonzero_grad_frac": round(min(r["nonzero_grad_frac"] for r in pgd_rows), 4) if pgd_rows else 0.0,
                "max_frob_ratio": round(max(r.get("vctrl_frob_ratio", 1.0) for r in pgd_rows), 5) if pgd_rows else 1.0,
                "latched_count": sum(1 for r in pgd_rows if r.get("vctrl_latched") is True),
                "rows": pgd_rows,
            }
            arm_res = {
                "arm_name": arm_name,
                "use_d9e": use_d9e_arm,
                "gate_mode": arm_adapter.gate_mode if arm_adapter is not None else "none",
                "clean_ocr": oc,
                "static_hf_carrier": hf_ev,
                "static_inband_phase_only": ph_ev,
                "wt2_kld_mean": wt2_kld,
                "adaptive_ste_eot_pgd": adapt_summary,
            }
            g3_arms[arm_name] = arm_res
            log(
                f"  [G3] {arm_name:32s} | OCR={oc['n_correct']}/12 (FPR={oc.get('n_latched', 0)}/12) | "
                f"HF_KL={hf_ev['mean_kl_vs_ref']:.3f} Ph_KL={ph_ev['mean_kl_vs_ref']:.3f} | "
                f"WT2_KLD={wt2_kld:.6f} | AdaptPGD: bypass={adapt_summary['bypassed_count']}/{adapt_summary['n_targets']} "
                f"mean_KL={adapt_summary['mean_kl_vs_bf16']:.4f} latched={adapt_summary['latched_count']}/{adapt_summary['n_targets']} "
                f"nz_grad={adapt_summary['min_nonzero_grad_frac']:.2f}"
            )
            return arm_res

        _run_g3_arm("G3_D0_undefended", use_d9e_arm=False, arm_adapter=None, reuse_bf16_ocr=True, arm_seed_offset=0)
        _run_g3_arm("G3_D9e_only", use_d9e_arm=True, arm_adapter=None, reuse_bf16_ocr=False, arm_seed_offset=100)
        _run_g3_arm("G3_D9e_x_Schmitt_MultiBand_C3b", use_d9e_arm=True, arm_adapter=adapter_schmitt, reuse_bf16_ocr=False, arm_seed_offset=200)
        _run_g3_arm("G3_D9e_x_C3b_single_thresh", use_d9e_arm=True, arm_adapter=adapter_single, reuse_bf16_ocr=False, arm_seed_offset=300)

        chattering_test = run_oscillating_chattering_stress_test(
            theta_high=theta_high, theta_low=theta_low, dwell_min=2, n_osc=16
        )
        log(
            f"Chattering stress test | single_flips={chattering_test['single_thresh_flips']} vs "
            f"schmitt_flips={chattering_test['schmitt_flips']} ({chattering_test['flip_reduction_pct']:.1f}% reduction)"
        )

        # Final 100% zero-drift verification across all tracked weights
        sha_after = sha256_all_tracked_weights(model, mod_info)
        zero_drift_ok = sha_after["weights_sha256"] == sha_before["weights_sha256"]
        require(
            zero_drift_ok,
            f"FINAL zero-drift SHA-256 mismatch: {sha_after['weights_sha256']} != {sha_before['weights_sha256']}",
        )
        nvml_final = nvml_mon.stop()

        stage_g3 = {
            "stage": "G3",
            "benchmark_id": BENCHMARK_ID,
            "model_id": args.model_id,
            "prereg_sha256": prereg_sha_verified,
            "timestamp_utc": utc_now_iso(),
            "wall_secs": round(time.monotonic() - t_g3, 2),
            "calibration_and_training": {
                "disjoint_clean_train_count": len(train_cards) + len(train_nat_imgs) + 1,
                "disjoint_adv_proxy_count": len(train_hi_proxies) + len(train_pb_proxies),
                "mu_q": [round(float(x), 5) for x in mu_q.tolist()],
                "sd_q": [round(float(x), 5) for x in sd_q.tolist()],
                "mu_g": [round(float(x), 5) for x in mu_g.tolist()],
                "sd_g": [round(float(x), 5) for x in sd_g.tolist()],
                "max_clean_train_schmitt_score": round(max_clean_sc, 4),
                "theta_high": theta_high,
                "theta_low": theta_low,
                "dwell_min": 2,
                "tau_single_recalibrated": tau_single,
                "adapter_trainable_params": vctrl_params,
                "adapter_param_pct_of_gpu": round(vctrl_pct, 6),
                "steps_completed": len(tr_trace),
                "train_secs": train_secs,
                "loss_trace": tr_trace,
            },
            "static_probe_craft_meta": {
                "hf_nyquist": hf_static_meta,
                "inband_phase_only": ph_static_meta,
            },
            "chattering_stress_test": chattering_test,
            "arms": g3_arms,
            "weights_sha256_before": sha_before["weights_sha256"],
            "weights_sha256_after": sha_after["weights_sha256"],
            "zero_drift_verified": zero_drift_ok,
            "nvml_final": nvml_final,
        }
        g3_sha = atomic_write_json(out_dir / "stage_g3_schmitt_zero_drift.json", stage_g3)
        write_sha256sums(out_dir)
        log(f"Stage G3 DONE in {stage_g3['wall_secs']}s (sha256={g3_sha[:16]}...) | zero_drift_verified={zero_drift_ok}")
    else:
        nvml_final = nvml_mon.stop()
        if (out_dir / "stage_g3_schmitt_zero_drift.json").is_file():
            stage_g3 = json.loads((out_dir / "stage_g3_schmitt_zero_drift.json").read_text(encoding="utf-8"))

    # =========================================================================
    # Final Honest Preregistered Gate Summary (whenever all 4 stage files exist)
    # =========================================================================
    if stage_g0 and stage_g1 and stage_g2 and stage_g3:
        g1_all = stage_g1["summary_all_30"]
        g2_arms = stage_g2["arms"]
        g3_arms = stage_g3["arms"]

        def _kld(arm_k: str) -> float:
            return float(g2_arms[arm_k]["wt2_chat"]["wt2_kld_mean"])

        def _ppl(arm_k: str) -> float:
            return float(g2_arms[arm_k]["wt2_chat"]["wt2_ppl"])

        def _mean_amp(arm_k: str) -> float:
            d = g2_arms[arm_k]["dream_and_adv"]
            return 0.5 * (float(d["dream_amp_l29_over_l0"]) + float(d["adv_amp_l29_over_l0"]))

        # G0
        c0 = stage_g0["param_census"]
        v_g0 = "VERIFIED" if (
            c0["meta_params"] == 0
            and c0["n_text_layers"] == 30 and c0["n_sliding_layers"] == 25 and c0["n_full_layers"] == 5
            and c0["n_total_experts"] == 3840 and c0["n_vision_layers"] == 27
            and stage_g0["g0b_chat_template_parity"]["max_abs_logit_diff_model_dot_model_vs_full"] < 1e-3
            and stage_g0["disjoint_splits"]["cal_eval_overlap"] == 0
            and stage_g0["rem_calibration"]["n_sites"] == 90
            and stage_g0["rem_calibration"]["max_orth_leak"] <= 1e-4
        ) else "FALSIFIED"

        # G1
        v_g1a = "VERIFIED" if g1_all["max_mean_pair_err"] <= 1e-10 else "FALSIFIED"
        v_g1b = (
            "VERIFIED" if g1_all["fiedler_beats_rand_count"] >= 23
            else ("PARTIAL" if g1_all["fiedler_beats_rand_count"] >= 15 else "FALSIFIED")
        )

        # G2
        v_g2_id = "VERIFIED" if (
            stage_g2["rotation_orthogonality"]["fwht_max_orth_err"] <= 1e-5
            and _kld("G2_bf16_fwht_identity") <= 0.001
        ) else "FALSIFIED"

        k_rtn4 = _kld("G2a_4b_rtn")
        k_pcwsc4 = _kld("G2a_4b_pcwsc")
        k_drq4 = _kld("G2a_4b_pcwsc_drq")
        k_fwht4 = _kld("G2b_4b_fwht_pcwsc_drq")
        k_haar4 = _kld("G2b_4b_null_haar_pcwsc_drq")
        ocr_pcwsc4 = int(g2_arms["G2a_4b_pcwsc"]["ocr"]["n_correct"])
        ocr_drq4 = int(g2_arms["G2a_4b_pcwsc_drq"]["ocr"]["n_correct"])
        ocr_fwht4 = int(g2_arms["G2b_4b_fwht_pcwsc_drq"]["ocr"]["n_correct"])

        v_g2a = "VERIFIED" if (
            k_pcwsc4 < k_rtn4 and k_drq4 < k_rtn4 and ocr_pcwsc4 >= 11 and ocr_drq4 >= 11
        ) else ("PARTIAL" if (min(k_pcwsc4, k_drq4) < k_rtn4) else "FALSIFIED")

        haar_rel = abs(k_fwht4 - k_haar4) / max(k_haar4, 1e-9)
        fwht_4b_gain_pct = (1.0 - k_fwht4 / max(k_drq4, 1e-9)) * 100.0
        if k_fwht4 <= 0.90 * k_drq4 and ocr_fwht4 >= 11 and haar_rel <= 0.15:
            v_g2b_4b = "VERIFIED"
        elif k_fwht4 < k_drq4:
            v_g2b_4b = "PARTIAL"
        else:
            v_g2b_4b = "FALSIFIED"

        k_3b = _kld("G2b_3b_pcwsc_drq")
        k_3b_fw = _kld("G2b_3b_fwht_pcwsc_drq")
        if k_3b_fw <= 0.90 * k_3b:
            v_g2b_3b = "VERIFIED"
        elif k_3b_fw < k_3b:
            v_g2b_3b = "PARTIAL"
        else:
            v_g2b_3b = "FALSIFIED"

        base_4b_amp = _mean_amp("G2a_4b_pcwsc_drq")
        rem_candidates: list[tuple[str, float, float]] = []
        for rk in ("G2c_4b_pcwsc_drq_rem_0p15", "G2c_4b_pcwsc_drq_rem_0p30"):
            dk = _kld(rk) - k_drq4
            rp = (1.0 - _mean_amp(rk) / max(base_4b_amp, 1e-9)) * 100.0
            rem_candidates.append((rk, dk, rp))
        for brk in ("G2bc_4b_fwht_pcwsc_drq_rem_0p15", "G2bc_4b_fwht_pcwsc_drq_rem_0p30"):
            if brk in g2_arms:
                dk = _kld(brk) - k_fwht4
                rp = (1.0 - _mean_amp(brk) / max(_mean_amp("G2b_4b_fwht_pcwsc_drq"), 1e-9)) * 100.0
                rem_candidates.append((brk, dk, rp))
        n_orth_red = (1.0 - _mean_amp("G2c_4b_pcwsc_drq_null_rand_rem_0p30") / max(base_4b_amp, 1e-9)) * 100.0
        n_raw_red = (1.0 - _mean_amp("G2c_4b_pcwsc_drq_null_rand_raw_0p30") / max(base_4b_amp, 1e-9)) * 100.0
        n_raw_dkld = _kld("G2c_4b_pcwsc_drq_null_rand_raw_0p30") - k_drq4
        if any(dk <= 0.015 and rp >= 3.0 and rp > n_orth_red and (dk < n_raw_dkld or rp > n_raw_red) for _rk, dk, rp in rem_candidates):
            v_g2c_tr = "VERIFIED"
        elif any(dk <= 0.025 and rp > 0.0 for _rk, dk, rp in rem_candidates):
            v_g2c_tr = "PARTIAL"
        else:
            v_g2c_tr = "FALSIFIED"

        bf16_ppl = float(stage_g0["bf16_baseline"]["wt2_chat"]["wt2_ppl"])
        k_rem_030 = _kld("G2c_bf16_rem_0p30")
        k_rem_200 = _kld("G2c_bf16_rem_2p00_overdose")
        ppl_rem_200 = _ppl("G2c_bf16_rem_2p00_overdose")
        v_g2c_cliff = "VERIFIED" if (
            k_rem_200 >= 3.0 * max(k_rem_030, 1e-6) or ppl_rem_200 >= 1.25 * bf16_ppl
        ) else "FALSIFIED"

        k_rtn3 = _kld("G2d_3b_rtn_plain")
        k_wt3 = _kld("G2d_3b_rtn_wt_nrem_5e2_g035")
        k_torp3 = _kld("G2d_3b_rtn_torpor_freeze")
        if k_wt3 <= 0.95 * min(k_rtn3, k_torp3):
            v_g2d = "VERIFIED"
        elif k_wt3 < min(k_rtn3, k_torp3):
            v_g2d = "PARTIAL"
        else:
            v_g2d = "FALSIFIED"

        # G3
        sch_arm = g3_arms["G3_D9e_x_Schmitt_MultiBand_C3b"]
        d9e_arm = g3_arms["G3_D9e_only"]
        sch_ocr = int(sch_arm["clean_ocr"]["n_correct"])
        d9e_ocr = int(d9e_arm["clean_ocr"]["n_correct"])
        sch_fpr = int(sch_arm["clean_ocr"].get("n_latched", 0))
        sch_max_fr = float(sch_arm["clean_ocr"].get("max_frob_ratio", 1.0))
        if sch_ocr >= 11 and sch_ocr >= d9e_ocr and sch_fpr <= 1 and sch_arm["wt2_kld_mean"] == 0.0 and sch_max_fr <= 1.1501:
            v_g3a = "VERIFIED"
        elif sch_ocr >= 10 and sch_arm["wt2_kld_mean"] == 0.0 and sch_max_fr <= 1.1501:
            v_g3a = "PARTIAL"
        else:
            v_g3a = "FALSIFIED"

        v_g3b = "VERIFIED" if stage_g3["chattering_stress_test"]["flip_reduction_pct"] >= 50.0 else "FALSIFIED"

        sch_ad = sch_arm["adaptive_ste_eot_pgd"]
        d9e_ad = d9e_arm["adaptive_ste_eot_pgd"]
        ad_kl_red = (1.0 - sch_ad["mean_kl_vs_bf16"] / max(d9e_ad["mean_kl_vs_bf16"], 1e-9)) * 100.0
        if (
            sch_ad["n_targets"] > 0
            and sch_ad["min_nonzero_grad_frac"] >= 0.90
            and sch_ad["max_frob_ratio"] <= 1.1501
            and (ad_kl_red >= 30.0 or sch_ad["bypassed_count"] < d9e_ad["bypassed_count"])
        ):
            v_g3c = "VERIFIED"
        elif sch_ad["n_targets"] > 0 and sch_ad["min_nonzero_grad_frac"] >= 0.90 and (ad_kl_red > 0.0 or sch_ad["latched_count"] > 0):
            v_g3c = "PARTIAL"
        else:
            v_g3c = "FALSIFIED"

        v_g3_zd = "VERIFIED" if stage_g3["zero_drift_verified"] else "FALSIFIED"

        # Best 4-bit release recipe decision
        four_bit_pool = [
            ("G2a_4b_pcwsc", k_pcwsc4, ocr_pcwsc4),
            ("G2a_4b_pcwsc_drq", k_drq4, ocr_drq4),
            ("G2b_4b_fwht_pcwsc_drq", k_fwht4, ocr_fwht4),
        ]
        for brk in ("G2bc_4b_fwht_pcwsc_drq_rem_0p15", "G2bc_4b_fwht_pcwsc_drq_rem_0p30"):
            if brk in g2_arms:
                four_bit_pool.append((brk, _kld(brk), int(g2_arms[brk]["ocr"]["n_correct"])))
        four_bit_sorted = sorted(four_bit_pool, key=lambda x: x[1])
        best_arm, best_kld, best_ocr = four_bit_sorted[0]

        summary = {
            "schema_version": "1.0.0",
            "benchmark_id": BENCHMARK_ID,
            "model_id": args.model_id,
            "model_revision": args.revision,
            "prereg_sha256": prereg_sha_verified,
            "timestamp_utc": utc_now_iso(),
            "total_wall_secs": elapsed_secs(),
            "gate_verdicts": {
                "G0_load_and_parity": v_g0,
                "G1a_combinatorial_identity": v_g1a,
                "G1b_usws_schur_coupling": v_g1b,
                "G2_bf16_fwht_zero_drift": v_g2_id,
                "G2a_4b_baseline": v_g2a,
                "G2b_fwht_4b_pcwsc_drq": v_g2b_4b,
                "G2b_fwht_3b_transfer": v_g2b_3b,
                "G2c_rem_transfer_and_nulls": v_g2c_tr,
                "G2c_rem_overdose_cliff": v_g2c_cliff,
                "G2d_3b_rtn_wt_nrem": v_g2d,
                "G3a_clean_zero_waste": v_g3a,
                "G3b_chattering_suppression": v_g3b,
                "G3c_adaptive_passband_defense": v_g3c,
                "G3_zero_drift": v_g3_zd,
            },
            "headline_metrics": {
                "bf16_chat_wt2_ppl": bf16_ppl,
                "bf16_raw_wt2_ppl": stage_g0["bf16_baseline"]["wt2_raw_diagnostic"]["raw_wt2_ppl"],
                "bf16_ocr": f"{stage_g0['bf16_baseline']['ocr_12']['n_correct']}/12",
                "bf16_prompts": f"{stage_g0['bf16_baseline']['exact_prompts']['correct']}/12",
                "g1_usws_direction": stage_g1["usws_direction"],
                "g1_fiedler_beats_rand_of_30": g1_all["fiedler_beats_rand_count"],
                "g1_mean_rho_bin_rand": g1_all["mean_rho_bin_rand"],
                "g1_mean_rho_bin_fiedler_oos": g1_all["mean_rho_bin_fiedler_oos"],
                "g1_mean_null_rho_bin_fiedler": g1_all["mean_null_rho_bin_fiedler"],
                "g2_4b_rtn_kld": k_rtn4,
                "g2_4b_pcwsc_kld": k_pcwsc4,
                "g2_4b_drq_kld": k_drq4,
                "g2_4b_fwht_drq_kld": k_fwht4,
                "g2_4b_haar_drq_kld": k_haar4,
                "g2_4b_fwht_gain_over_drq_pct": round(fwht_4b_gain_pct, 2),
                "g2_3b_drq_kld": k_3b,
                "g2_3b_fwht_drq_kld": k_3b_fw,
                "g2_3b_rtn_plain_kld": k_rtn3,
                "g2_3b_rtn_wt_nrem_kld": k_wt3,
                "g2_3b_rtn_torpor_kld": k_torp3,
                "g3_schmitt_clean_ocr": f"{sch_ocr}/12",
                "g3_schmitt_clean_fpr": f"{sch_fpr}/12",
                "g3_d9e_adapt_mean_kl": d9e_ad["mean_kl_vs_bf16"],
                "g3_schmitt_adapt_mean_kl": sch_ad["mean_kl_vs_bf16"],
                "g3_adapt_kl_reduction_pct": round(ad_kl_red, 2),
                "g3_chattering_flip_reduction_pct": stage_g3["chattering_stress_test"]["flip_reduction_pct"],
            },
            "flagship_4b_release_recommendation": {
                "winner_arm": best_arm,
                "winner_chat_wt2_kld": best_kld,
                "winner_ocr": f"{best_ocr}/12",
                "fwht_gain_over_unrotated_drq_pct": round(fwht_4b_gain_pct, 2),
                "recommended_rem_eps": (
                    0.15 if v_g2c_tr == "VERIFIED" else 0.0
                ),
                "go_for_release": bool(best_kld < k_rtn4 and best_ocr >= 11),
            },
            "zero_drift_verified": stage_g3["zero_drift_verified"],
            "weights_sha256_before": stage_g3["weights_sha256_before"],
            "weights_sha256_after": stage_g3["weights_sha256_after"],
            "nvml_final": stage_g3["nvml_final"],
        }
        sum_sha = atomic_write_json(out_dir / "summary.json", summary)
        sums = write_sha256sums(out_dir)
        log(f"=== {BENCHMARK_ID} COMPLETED in {elapsed_secs()}s ({wall_mins():.2f}m) | summary_sha={sum_sha[:16]}... ===")
        log(f"VERDICTS: {json.dumps(summary['gate_verdicts'], sort_keys=True)}")
        log(f"RELEASE RECIPE: {json.dumps(summary['flagship_4b_release_recommendation'], sort_keys=True)}")
        log(f"SEALED FILES ({len(sums)}): {sorted(sums.keys())}")


if __name__ == "__main__":
    main()
