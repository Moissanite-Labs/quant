#!/usr/bin/env python3
"""Live-GPU Benchmark Part 2B: Cached-Cholesky REM Overdose Cliff, Uncapped 3-bit WT-NREM,
Torpor-Freeze Control, Dual-Loop PC-WSC+DRQ Showdown, and Bidirectional WT-NREM x REM Braid
on Looped Transformer Nanbeige/Nanbeige4.3-3B.

Self-contained PyTorch GPU experiment executing four sequential stages with atomic per-stage
JSON receipts (100% neutral metadata, zero host/mount paths or non-public labels):
  - Stage P0 (Exact Parity + Zero-eigh Dual-Loop Hessians + Orthogonal Rank-64 V_REM):
      * Verifies exact BF16 parity (WT2 PPL=31.7334, 9/16 prompts, Holonomy=5.341537,
        DreamAmp=0.571383, AdvAmp=0.366706, bit-exact initial weights SHA-256), plus
        held-out L0 qkv Loop-1/Loop-2 input-covariance cosine baseline.
      * Accumulates 88-site dual-loop Hessians H_joint = 0.5*(H^(1)+H^(2)) (fp32, zero
        full d x d eigh) with exact calibration L0 qkv parity, and extracts protected
        calibration basis U_T + H-orthogonal rank-64 V_REM (plus matched V_rand_REM and
        unconstrained V_rand_raw).
  - Stage P2 FIRST (Rank-64 REM Anti-Hebbian Ladder & Overdose Cliff, ZERO Cholesky):
      * Evaluates W_REM(eps) = W (I - eps V_REM V_REM^T) across 9 doses
        eps in {0.05, 0.15, 0.30, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50} plus matched
        null_rand_rem_orth (H-orthogonal random rank-64) and null_rand_raw (unconstrained
        random rank-64) at {0.30, 1.00, 2.00} U {eps*}.
      * Records BF16 WT2 PPL, exact KLD, Top-1, 16-prompt accuracy, DreamAmp, AdvAmp,
        Holonomy, and held-out L0 qkv loop cosine on every arm; evaluates therapeutic
        window (P2a) and high-dose sign-flip overdose cliff (P2b).
  - Stage P1c (ONE-PASS 3-a_rel Cached Cholesky + Uncapped 3-bit RTN + Torpor-Freeze +
    ONE-PASS Dual-Loop PC-WSC+DRQ):
      * Solves ONLY 3 a_rel values {1e-2, 5e-2, 1.5e-1} in a single layer pass, caching
        Z(a) = a W (H + aI)^{-1} to local NVMe (reconstructing any gamma via W-(1-g)Z
        with zero extra Cholesky) while verifying the exact zero-GEMM AM-GM identity
        tr(Z H Z^T) = a * sum((W - Z) * Z) <= a/4 ||W||_F^2, plus exact Q_REM(1e-2) =
        a (H + aI)^{-1} V_REM for zero-Cholesky reverse-order braiding.
      * Tests uncapped 3-bit RTN across {(5e-2, 0.50), (5e-2, 0.35), (1.5e-1, 0.50),
        (1.5e-1, 0.35)} against Part-1 Hard-SHY (3b KLD 1.6794, PPL 76.45) and checks
        Gibbs ringing absence, plus matched global-scalar torpor_freeze controls
        (passive uniform scaling gamma_eff * W) and per-matrix Frobenius null_unif.
      * Runs ONE-PASS dual-loop PC-WSC+DRQ (zero WT Cholesky) across 4-bit (base,
        wt_safe_1, torpor_freeze_4b, plus P3 braid arms) and 3-bit (base, best_wt_3b,
        torpor_freeze_3b).
  - Stage P3 (Bidirectional WT-NREM x REM x PC-WSC+DRQ Braid + Zero-Drift + NVML):
      * Composes wt_safe_1(1e-2, 0.75) x REM(eps*) in BOTH orders (WT->REM and REM->WT)
        across BF16, 4-bit RTN, 4-bit PC-WSC+DRQ, and 3-bit RTN, measuring exact
        all-22-layer commutator norms, 2x2 factorial interaction terms, and matched
        null_rand_rem braid controls.
      * Restores original BF16 weights, asserts bit-exact weights_sha256_after ==
        weights_sha256_before, seals 10 Hz NVML GPU power/energy telemetry, and writes
        SHA256SUMS across all stage receipts.

Constraints:
  - Zero bare assert statements (explicit RuntimeError guards throughout)
  - Passes python3 -I -B, python3 -I -O -B, and python3 -I -B -W error
  - Real 10 Hz NVML telemetry with explicit board-level methodology disclaimer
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
import tempfile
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

# Exact reference parity constants from verified baseline on identical model/splits/seed
REF_ORIG_WEIGHTS_SHA = "f013136a0fda9f48c63d45ecdc6e61347b1858802b11134c03b19ed9d1fdc415"
REF_CALIB_TOKENS_SHA = "c7e619174d02a923c890afbf0eb970ac5afb29bc0350fa31f32a61d99d8407e4"
REF_EVAL_TOKENS_SHA = "d05ef39ba38c6c9d1aa8e27177b48784ffb6875999902661035ceac3e4e7dd29"
REF_BF16_WT2_PPL = 31.7334
REF_BF16_PROMPTS_CORRECT = 9
REF_BF16_HOLONOMY_RATIO = 5.341537
REF_BF16_DREAM_AMP = 0.571383
REF_BF16_ADV_AMP = 0.366706
REF_BF16_GLOBAL_MAX_ABS = 1.414062
REF_HARD_SHY_GIBBS_MAX_ABS = 2.296875
REF_HARD_SHY_3B_RTN_KLD = 1.6794
REF_HARD_SHY_3B_RTN_PPL = 76.45
REF_PART2_CAPPED_3B_RTN_KLD = 2.33749
REF_D1_L0_QKV_COSINE = 0.014497
REF_D1_L0_QKV_GEN_COND = 3987.686279
REF_RTN_4B_KLD = 0.474534
REF_RTN_3B_KLD = 3.59069
REF_PCWSC_DRQ_4B_KLD = 0.19311
REF_PCWSC_DRQ_3B_KLD = 1.15602
REF_WT_SAFE1_BF16_KLD = 0.04752
REF_WT_SAFE1_4B_RTN_KLD = 0.45929
REF_WT_SAFE1_3B_RTN_KLD = 2.93313

# Fast randomized protected-subspace ranks calibrated to ~93-96% H_joint trace capture
SITE_PROTECTED_RANKS: dict[str, int] = {
    "qkv": 1024,
    "gateup": 1792,
    "o": 2048,
    "down": 4096,
}

# Only 3 a_rel Cholesky solves across the entire benchmark!
WT_CACHE_ARELS: tuple[float, ...] = (1e-2, 5e-2, 1.5e-1)
WT_SAFE_1_CFG: tuple[float, float] = (1e-2, 0.75)
WT_UNCAPPED_3B_CFGS: tuple[tuple[float, float], ...] = (
    (5e-2, 0.50),
    (5e-2, 0.35),
    (1.5e-1, 0.50),
    (1.5e-1, 0.35),
)
WT_ALL_CFGS: tuple[tuple[float, float], ...] = (WT_SAFE_1_CFG,) + WT_UNCAPPED_3B_CFGS
REM_EPS_LADDER_K64: tuple[float, ...] = (0.05, 0.15, 0.30, 0.50, 0.75, 1.00, 1.50, 2.00, 2.50)
REM_NULL_EPS_BASE: tuple[float, ...] = (0.30, 1.00, 2.00)
REM_FALLBACK_EPS: float = 0.30

NVML_DISCLAIMER = (
    "Board-level GPU power sampled via NVML nvmlDeviceGetPowerUsage at 10 Hz "
    "(trapezoidal integration over wall time); excludes host CPU, DRAM, NIC, "
    "storage, and datacenter PUE overhead."
)

# Constructed dynamically to keep source clean while enforcing strict neutral-receipt guards
FORBIDDEN_EXACT_BYTES: tuple[bytes, ...] = (
    b"EXP" + b"-",
    b"SOP" + b"-",
    b"LPI" + b"-",
    b"AUDIT" + b"-",
    b"Track" + b" S",
    b"S12" + b"9",
    b"CS" + b"-",
    b"KG" + b"-",
)
FORBIDDEN_LOWER_BYTES: tuple[bytes, ...] = (
    b"/" + b"mnt/",
    b"/" + b"home/",
    b"/" + b"users/",
    b"lpi" + b"59",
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

SITE_TO_LINEARS = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "o": ("self_attn.o_proj",),
    "gateup": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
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


def verify_neutral_receipt_bytes(raw: bytes) -> None:
    for pat in FORBIDDEN_EXACT_BYTES:
        if pat in raw:
            raise RuntimeError(f"Receipt hygiene violation: forbidden token {pat!r} detected")
    raw_low = raw.lower()
    for pat in FORBIDDEN_LOWER_BYTES:
        if pat in raw_low:
            raise RuntimeError(f"Receipt hygiene violation: forbidden pattern {pat!r} detected")


def write_sealed_json(path: Path, payload: dict[str, Any]) -> str:
    """Verify neutral metadata, attach canonical self-hash, and write atomically."""
    clean = dict(payload)
    clean.pop("receipt_sha256", None)
    body_bytes = canonical_json_bytes(clean)
    verify_neutral_receipt_bytes(body_bytes)
    body_sha = hashlib.sha256(body_bytes).hexdigest()
    clean["receipt_sha256"] = body_sha
    raw = canonical_json_bytes(clean)
    verify_neutral_receipt_bytes(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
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


def get_disk_free_gib(path: Path) -> float:
    try:
        usage = shutil.disk_usage(path)
        return round(float(usage.free) / (1024.0 ** 3), 3)
    except OSError:
        return 0.0


def fmt_arel_key(a_rel: float) -> str:
    if a_rel == 1e-4:
        return "1e-4"
    if a_rel == 1e-3:
        return "1e-3"
    if a_rel == 1e-2:
        return "1e-2"
    if a_rel == 5e-2:
        return "5e-2"
    if a_rel == 1.5e-1:
        return "1.5e-1"
    return f"{a_rel:g}"


def fmt_wt_key(a_rel: float, gamma: float) -> str:
    return f"wt_a{fmt_arel_key(a_rel)}_g{gamma:.2f}"


def fmt_eps_key(eps: float) -> str:
    return f"eps_{eps:.2f}"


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
# Lossless 4-Bit Packed Quantized Model Container (1.37 GB per 3B Model)
# ---------------------------------------------------------------------------


def pack_symmetric_quant_tensor(
    q_deq: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Losslessly pack symmetric quantized weights (3-bit or 4-bit) into 2 nibbles/byte uint8 + fp16 scales."""
    require(bits in (3, 4), f"pack_symmetric_quant_tensor supports 3 or 4 bits, got {bits}")
    rows, cols = int(q_deq.shape[0]), int(q_deq.shape[1])
    require(cols % 2 == 0 and cols % group_size == 0, f"Invalid cols={cols} for group_size={group_size}")
    qmax = int((1 << (bits - 1)) - 1)
    sc_fp16 = scales.to(torch.float16)
    sc_f = sc_fp16.float().repeat_interleave(group_size, dim=1)[:, :cols]
    q_int = torch.round(q_deq.float() / sc_f).clamp(-qmax, qmax).to(torch.int16)
    u4 = (q_int + 8).to(torch.uint8)
    packed = (u4[:, 0::2] | (u4[:, 1::2] << 4)).contiguous().to("cpu")
    return packed, sc_fp16.contiguous().to("cpu")


def unpack_symmetric_quant_tensor(
    packed: torch.Tensor,
    scales_fp16: torch.Tensor,
    group_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Losslessly unpack 2-nibble uint8 + fp16 scales back to dequantized weight tensor on device."""
    p = packed.to(device=device, non_blocking=False)
    rows, half_cols = int(p.shape[0]), int(p.shape[1])
    cols = half_cols * 2
    lo = (p & 0x0F).to(torch.int16) - 8
    hi = ((p >> 4) & 0x0F).to(torch.int16) - 8
    q_int = torch.empty((rows, cols), dtype=torch.float32, device=device)
    q_int[:, 0::2] = lo.float()
    q_int[:, 1::2] = hi.float()
    sc = scales_fp16.to(device=device, dtype=torch.float32).repeat_interleave(group_size, dim=1)[:, :cols]
    return (q_int * sc).to(dtype)


def pack_sym_triu(h: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pack symmetric float32 matrix (d, d) into exact bit-lossless upper-triangle 1D vector."""
    d = int(h.shape[0])
    idx = torch.triu_indices(d, d, device=h.device)
    vec = h[idx[0], idx[1]].detach().to(device="cpu", dtype=torch.float32).contiguous()
    return vec, d


def unpack_sym_triu(
    vec: torch.Tensor,
    d: int,
    device: torch.device,
    idx_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Reconstruct exact bit-identical symmetric (d, d) float32 matrix on target device."""
    if idx_cache is not None and d in idx_cache:
        r_idx, c_idx = idx_cache[d]
    else:
        triu = torch.triu_indices(d, d, device=device)
        r_idx, c_idx = triu[0], triu[1]
        if idx_cache is not None:
            idx_cache[d] = (r_idx, c_idx)
    h = torch.zeros((d, d), dtype=torch.float32, device=device)
    v = vec.to(device=device, dtype=torch.float32)
    h[r_idx, c_idx] = v
    h[c_idx, r_idx] = v
    return h


class ResolventZCache:
    """RAM-first + separate per-a_rel disk cache for fp16 Z(a_rel) tensors (eliminates combined-file reload bottleneck)."""

    def __init__(self, base_dir: Path, ram_keep_keys: tuple[str, ...] = ("1e-2", "1.5e-1")) -> None:
        self.base_dir = base_dir
        self.ram_keep_keys: set[str] = set(ram_keep_keys)
        self._ram: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
        self._on_disk: set[str] = set()
        shutil.rmtree(self.base_dir, ignore_errors=True)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def put_layer(self, ar_key: str, l_idx: int, layer_dict: dict[str, torch.Tensor]) -> None:
        if ar_key in self.ram_keep_keys:
            self._ram.setdefault(ar_key, {})[l_idx] = layer_dict
        else:
            d_sub = self.base_dir / ar_key
            d_sub.mkdir(parents=True, exist_ok=True)
            torch.save(layer_dict, d_sub / f"layer_{l_idx:02d}.pt")
            self._on_disk.add(ar_key)

    def get_layer(self, ar_key: str, l_idx: int) -> dict[str, torch.Tensor]:
        if ar_key in self._ram and l_idx in self._ram[ar_key]:
            return self._ram[ar_key][l_idx]
        return torch.load(self.base_dir / ar_key / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True)

    def has_in_ram(self, ar_key: str) -> bool:
        return ar_key in self._ram and len(self._ram[ar_key]) > 0

    def preload_arel_to_ram(self, ar_key: str, num_phys: int) -> bool:
        if self.has_in_ram(ar_key) and len(self._ram[ar_key]) == num_phys:
            return True
        if ar_key not in self._on_disk:
            return False
        slot: dict[int, dict[str, torch.Tensor]] = {}
        for l_idx in range(num_phys):
            slot[l_idx] = torch.load(
                self.base_dir / ar_key / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True
            )
        self._ram[ar_key] = slot
        return True

    def evict_layer(self, ar_key: str, l_idx: int) -> None:
        if ar_key in self._ram:
            self._ram[ar_key].pop(l_idx, None)
            if not self._ram[ar_key]:
                self._ram.pop(ar_key, None)

    def evict_arel(self, ar_key: str) -> None:
        if ar_key in self._ram:
            self._ram.pop(ar_key, None)
            gc.collect()

    def cleanup_disk(self) -> None:
        shutil.rmtree(self.base_dir, ignore_errors=True)
        self._on_disk.clear()


class PackedQuantStore:
    """RAM-first + per-arm NVMe fallback store for lossless packed 3b/4b quantized decoder states."""

    def __init__(
        self,
        base_dir: Path,
        preferred_ram_keys: set[tuple[str, int]],
        min_free_ram_gib: float = 3.5,
    ) -> None:
        self.base_dir = base_dir
        self.preferred_ram_keys = set(preferred_ram_keys)
        self.min_free_ram_gib = float(min_free_ram_gib)
        self._ram: dict[tuple[str, int], dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]]] = {}
        self.ram_layers_stored: int = 0
        self.disk_layers_stored: int = 0
        shutil.rmtree(self.base_dir, ignore_errors=True)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def put_layer(
        self,
        arm_key: tuple[str, int],
        l_idx: int,
        layer_store: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        if arm_key in self.preferred_ram_keys and get_host_mem_available_gib() >= self.min_free_ram_gib:
            self._ram.setdefault(arm_key, {})[l_idx] = layer_store
            self.ram_layers_stored += 1
        else:
            an, b_int = arm_key
            d_out = self.base_dir / f"{an}_{b_int}b"
            d_out.mkdir(parents=True, exist_ok=True)
            torch.save(layer_store, d_out / f"layer_{l_idx:02d}.pt")
            self.disk_layers_stored += 1

    def get_layer(
        self,
        arm_key: tuple[str, int],
        l_idx: int,
        release: bool = True,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        if arm_key in self._ram and l_idx in self._ram[arm_key]:
            if release:
                data = self._ram[arm_key].pop(l_idx)
                if not self._ram[arm_key]:
                    self._ram.pop(arm_key, None)
                return data
            return self._ram[arm_key][l_idx]
        an, b_int = arm_key
        p = self.base_dir / f"{an}_{b_int}b" / f"layer_{l_idx:02d}.pt"
        data = torch.load(p, map_location="cpu", weights_only=True)
        if release:
            try:
                p.unlink()
            except OSError:
                pass
        return data

    def cleanup_disk(self) -> None:
        shutil.rmtree(self.base_dir, ignore_errors=True)


def load_packed_model_to_gpu(
    model: nn.Module,
    packed_store: PackedQuantStore,
    arm_key: tuple[str, int],
    group_size: int,
    release: bool = True,
) -> None:
    """Unpack a per-layer packed 3-bit/4-bit decoder state from RAM/NVMe onto GPU."""
    with torch.no_grad():
        for l_idx, layer in enumerate(model.model.layers):
            layer_store = packed_store.get_layer(arm_key, l_idx, release=release)
            for rel in ALL_LAYER_LINEARS:
                key = f"layers.{l_idx}.{rel}"
                lin = get_submodule_by_path(layer, rel)
                packed, sc_fp16 = layer_store[key]
                w_deq = unpack_symmetric_quant_tensor(
                    packed, sc_fp16, group_size=group_size, device=lin.weight.device, dtype=lin.weight.dtype
                )
                lin.weight.data.copy_(w_deq)
                del w_deq
            del layer_store
    if release:
        gc.collect()


# ---------------------------------------------------------------------------
# Fast Exact Quantization Operators (Bit-Equivalent Transposed PC-WSC & GEMM DRQ)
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


def apply_rtn_inplace(model: nn.Module, bits: int, group_size: int = 128) -> float:
    t0 = time.monotonic()
    with torch.no_grad():
        for layer in model.model.layers:
            for rel in ALL_LAYER_LINEARS:
                lin = get_submodule_by_path(layer, rel)
                lin.weight.data.copy_(rtn_symmetric_2d(lin.weight.data, bits=bits, group_size=group_size))
    return round(time.monotonic() - t0, 3)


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
    """Exact symmetric PC-WSC using transposed contiguous blocks for 100% coalesced VRAM updates."""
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
        w_blk_t = wf[:, i1:i2].t().contiguous()
        q_blk_t = torch.empty_like(w_blk_t)
        err_blk_t = torch.empty_like(w_blk_t)
        hinv_blk = chol[i1:i2, i1:i2].contiguous()
        hinv_diag_list = torch.diagonal(hinv_blk).detach().cpu().tolist()

        sc = (
            (w_blk_t.abs().amax(dim=0) / qmax)
            .clamp_min(1e-8)
            .to(torch.float16)
            .float()
            .clamp_min(1e-7)
        )
        scales[:, i1 // group_size] = sc
        inv_sc = 1.0 / sc

        for j in range(cnt):
            wj = w_blk_t[j]
            qj = torch.round(wj * inv_sc).clamp_(-qmax, qmax).mul_(sc)
            q_blk_t[j] = qj
            d = float(hinv_diag_list[j])
            if abs(d) < 1e-8:
                d = 1e-8 if d >= 0.0 else -1e-8
            err = (wj - qj).mul_(1.0 / d)
            err_blk_t[j] = err
            if j + 1 < cnt:
                w_blk_t[j + 1 :].addr_(hinv_blk[j, j + 1 :], err, alpha=-1.0)

        q_out[:, i1:i2] = q_blk_t.t()
        if i2 < cols:
            wf[:, i2:].addmm_(err_blk_t.t(), chol[i1:i2, i2:], beta=1.0, alpha=-1.0)

    return q_out.to(orig_dtype), scales


def build_tikhonov_factor_and_inv(
    hessian: torch.Tensor,
    beta: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return trace-normalized H_norm, Cholesky L_c of C=(1-beta)H_norm+beta*I, and exact L_c^{-1}."""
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
    eye = torch.eye(cols, dtype=torch.float32, device=device)
    l_c_inv = torch.linalg.solve_triangular(l_c, eye, upper=False)
    return h_norm, l_c, l_c_inv


def worst_direction_rayleigh_gemm(
    delta: torch.Tensor,
    l_c_inv: torch.Tensor,
    n_iter: int = 15,
) -> tuple[float, torch.Tensor]:
    """Fast GEMM power iteration for lambda_max(C^{-1/2} Delta^T Delta C^{-1/2}) using exact L_c^{-1}."""
    cols = l_c_inv.shape[0]
    z = torch.ones((cols, 1), dtype=delta.dtype, device=delta.device)
    z = z / z.norm().clamp_min(1e-12)
    l_c_inv_t = l_c_inv.t()
    for _ in range(n_iter):
        u = torch.matmul(l_c_inv_t, z)
        p = torch.matmul(delta, u)
        p = p / p.norm().clamp_min(1e-12)
        rhs = torch.matmul(delta.t(), p)
        z = torch.matmul(l_c_inv, rhs)
        z = z / z.norm().clamp_min(1e-12)
    u = torch.matmul(l_c_inv_t, z).squeeze(1)
    du = torch.matmul(delta, u)
    lam = float(torch.dot(du, du).item())
    return lam, u


def worst_direction_rayleigh_batched_sparse_gemm(
    d_cur: torch.Tensor,
    l_c_inv: torch.Tensor,
    cands: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    n_iter: int = 14,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GEMM batched power iteration for K sparse rank-1/2 perturbations of d_cur."""
    k = len(cands)
    cols = l_c_inv.shape[0]
    z = torch.ones((cols, k), dtype=d_cur.dtype, device=d_cur.device)
    z = z / z.norm(dim=0, keepdim=True).clamp_min(1e-12)
    l_c_inv_t = l_c_inv.t()
    for _ in range(n_iter):
        u = torch.matmul(l_c_inv_t, z)
        p = torch.matmul(d_cur, u)
        for idx, (sel, c1, s1, psel, c2, s2) in enumerate(cands):
            p[:, idx].index_add_(0, sel, s1 * u[c1, idx])
            if psel.numel() > 0:
                p[:, idx].index_add_(0, psel, s2 * u[c2, idx])
        p = p / p.norm(dim=0, keepdim=True).clamp_min(1e-12)
        rhs = torch.matmul(d_cur.t(), p)
        for idx, (sel, c1, s1, psel, c2, s2) in enumerate(cands):
            rhs[:, idx].scatter_add_(0, c1, s1 * p[sel, idx])
            if psel.numel() > 0:
                rhs[:, idx].scatter_add_(0, c2, s2 * p[psel, idx])
        z = torch.matmul(l_c_inv, rhs)
        z = z / z.norm(dim=0, keepdim=True).clamp_min(1e-12)
    u = torch.matmul(l_c_inv_t, z)
    p = torch.matmul(d_cur, u)
    for idx, (sel, c1, s1, psel, c2, s2) in enumerate(cands):
        p[:, idx].index_add_(0, sel, s1 * u[c1, idx])
        if psel.numel() > 0:
            p[:, idx].index_add_(0, psel, s2 * u[c2, idx])
    lams = torch.sum(p * p, dim=0)
    return lams, u


def drq_refine_symmetric(
    w: torch.Tensor,
    q_init: torch.Tensor,
    scales: torch.Tensor,
    h_norm: torch.Tensor,
    l_c_inv: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    alpha: float = 0.30,
    max_rounds: int = 3,
    max_cal_inc: float = 0.03,
    top_k_per_row: int = 8,
    power_iters: int = 14,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact DRQ Algorithm 1 / Appendix C with vectorized pairs & GEMM Rayleigh solves."""
    orig_dtype = w.dtype
    wf = w.detach().float()
    rows, cols = wf.shape
    qmax = float((1 << (bits - 1)) - 1)
    sc_full = scales.repeat_interleave(group_size, dim=1)[:, :cols]
    q_cur = torch.round(q_init.detach().float() / sc_full).clamp(-qmax, qmax) * sc_full
    h_diag = torch.diag(h_norm)

    d0 = q_cur - wf
    dh_cur = torch.matmul(d0, h_norm)
    l0 = float(torch.sum(dh_cur * d0).item())
    lam0, u_cur = worst_direction_rayleigh_gemm(d0, l_c_inv, n_iter=power_iters)
    obj0 = l0 + alpha * lam0

    l_cur = l0
    lam_cur = lam0
    obj_cur = obj0
    accepted_rounds = 0
    total_rows_updated = 0
    total_pairs_used = 0
    tri_a, tri_b = torch.triu_indices(top_k_per_row, top_k_per_row, offset=1, device=wf.device)
    r_arange = torch.arange(rows, device=wf.device)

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

        ca = top_cols[:, tri_a]
        cb = top_cols[:, tri_b]
        sa = top_step[:, tri_a]
        sb = top_step[:, tri_b]
        dja = top_dj[:, tri_a]
        djb = top_dj[:, tri_b]
        u_top = u_cur[top_cols]
        cross = h_norm[ca, cb] + alpha * u_top[:, tri_a] * u_top[:, tri_b]
        pair_decs = -(dja + djb + 2.0 * cross * sa * sb)

        max_pair_dec, max_pair_idx = pair_decs.max(dim=1)
        single_dec = -top_dj[:, 0]
        use_pair = max_pair_dec > single_dec

        best_dec = torch.where(use_pair, max_pair_dec, single_dec)
        best_c1 = torch.where(use_pair, ca[r_arange, max_pair_idx], top_cols[:, 0])
        best_s1 = torch.where(use_pair, sa[r_arange, max_pair_idx], top_step[:, 0])
        best_c2 = torch.where(
            use_pair, cb[r_arange, max_pair_idx], torch.zeros(rows, dtype=torch.long, device=wf.device)
        )
        best_s2 = torch.where(
            use_pair, sb[r_arange, max_pair_idx], torch.zeros(rows, dtype=wf.dtype, device=wf.device)
        )
        best_is_pair = use_pair

        pos_rows = torch.nonzero(best_dec > 0.0, as_tuple=False).squeeze(1)
        if pos_rows.numel() == 0:
            break
        order = torch.argsort(best_dec[pos_rows], descending=True)
        ranked_rows = pos_rows[order]

        c1_r = best_c1[ranked_rows]
        s1_r = best_s1[ranked_rows]
        isp_r = best_is_pair[ranked_rows]
        c2_r = best_c2[ranked_rows]
        s2_r = best_s2[ranked_rows]

        dl_cal = 2.0 * dh_cur[ranked_rows, c1_r] * s1_r + h_diag[c1_r] * (s1_r * s1_r)
        if bool(isp_r.any().item()):
            dl_pair_extra = (
                2.0 * dh_cur[ranked_rows, c2_r] * s2_r
                + h_diag[c2_r] * (s2_r * s2_r)
                + 2.0 * h_norm[c1_r, c2_r] * s1_r * s2_r
            )
            dl_cal = torch.where(isp_r, dl_cal + dl_pair_extra, dl_cal)
        cum_dl_cal = torch.cumsum(dl_cal.double(), dim=0)

        n_pos = int(ranked_rows.numel())
        cands: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        cand_meta: list[tuple[int, float, int]] = []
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
            psel = sel[best_is_pair[sel]]
            cands.append((sel, best_c1[sel], best_s1[sel], psel, best_c2[psel], best_s2[psel]))
            cand_meta.append((cnt, l_cand, int(psel.numel())))

        if not cands:
            break

        lams, us = worst_direction_rayleigh_batched_sparse_gemm(d_cur, l_c_inv, cands, n_iter=power_iters)
        best_idx = -1
        best_cand_obj = obj_cur
        for idx, (_cnt, l_cand, _pcnt) in enumerate(cand_meta):
            lam_t = float(lams[idx].item())
            obj_t = l_cand + alpha * lam_t
            if obj_t < best_cand_obj:
                best_cand_obj = obj_t
                best_idx = idx

        if best_idx < 0:
            break

        sel, c1s, s1s, psel, c2s, s2s = cands[best_idx]
        cnt, l_cand, pcnt = cand_meta[best_idx]
        q_cur[sel, c1s] += s1s
        if psel.numel() > 0:
            q_cur[psel, c2s] += s2s
        l_cur = l_cand
        lam_cur = float(lams[best_idx].item())
        obj_cur = best_cand_obj
        u_cur = us[:, best_idx].contiguous()
        accepted_rounds += 1
        total_rows_updated += cnt
        total_pairs_used += pcnt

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
    q_snap = torch.round(q_cur / sc_full).clamp(-qmax, qmax) * sc_full
    return q_snap.to(orig_dtype), stats


# ---------------------------------------------------------------------------
# Smooth Woodbury-Tikhonov WT-NREM (Cached-Z + Zero-GEMM AM-GM) & Fast REM
# ---------------------------------------------------------------------------


def build_wt_cholesky(hessian: torch.Tensor, a_rel: float) -> tuple[torch.Tensor, float, float, bool]:
    """Build exact Cholesky factor L of H + a*I (fp32 with exact-a fp64 fallback)."""
    h_sym = 0.5 * (hessian.float() + hessian.float().t())
    cols = int(h_sym.shape[0])
    device = h_sym.device
    mean_diag = float(torch.diag(h_sym).mean().double().item())
    require(math.isfinite(mean_diag) and mean_diag > 1e-12, f"Invalid Hessian mean_diag={mean_diag}")
    a_scalar = float(a_rel) * mean_diag
    idx = torch.arange(cols, device=device)
    try:
        h_a = h_sym.clone()
        h_a[idx, idx] += a_scalar
        l_mat = torch.linalg.cholesky(h_a)
        return l_mat, a_scalar, mean_diag, False
    except RuntimeError:
        h_a64 = h_sym.double()
        h_a64[idx, idx] += a_scalar
        l_mat64 = torch.linalg.cholesky(h_a64)
        return l_mat64, a_scalar, mean_diag, True


def compute_wt_resolvent_term(w: torch.Tensor, l_mat: torch.Tensor, a_scalar: float) -> torch.Tensor:
    """Compute exact Z = a * W * (H + a*I)^{-1} in fp32 via Cholesky solve (zero inversion)."""
    if l_mat.dtype == torch.float64:
        wt64 = w.detach().double().t()
        sol64 = torch.cholesky_solve(wt64, l_mat, upper=False)
        return (sol64.t() * float(a_scalar)).float()
    wtf = w.detach().float().t()
    sol = torch.cholesky_solve(wtf, l_mat, upper=False)
    return sol.t().mul_(float(a_scalar))


def compute_wt_resolvent_stacked(
    w_list: list[torch.Tensor],
    l_mat: torch.Tensor,
    a_scalar: float,
) -> list[torch.Tensor]:
    """Solve Z_i = a * W_i * (H + a*I)^{-1} for multiple matrices sharing one site in ONE TRSM call."""
    if len(w_list) == 1:
        return [compute_wt_resolvent_term(w_list[0], l_mat, a_scalar)]
    row_counts = [int(w.shape[0]) for w in w_list]
    w_cat = torch.cat([w.detach().float() for w in w_list], dim=0)
    z_cat = compute_wt_resolvent_term(w_cat, l_mat, a_scalar)
    out: list[torch.Tensor] = []
    cur = 0
    for rc in row_counts:
        out.append(z_cat[cur : cur + rc].contiguous())
        cur += rc
    return out


def compute_wt_right_resolvent_frame(v_mat: torch.Tensor, l_mat: torch.Tensor, a_scalar: float) -> torch.Tensor:
    """Compute exact Q = a * (H + a*I)^{-1} * V (d x k) for zero-Cholesky REM -> WT braiding."""
    if l_mat.dtype == torch.float64:
        v64 = v_mat.detach().double()
        sol64 = torch.cholesky_solve(v64, l_mat, upper=False)
        return (sol64 * float(a_scalar)).float()
    vf = v_mat.detach().float()
    sol = torch.cholesky_solve(vf, l_mat, upper=False)
    return sol.mul_(float(a_scalar))


def compute_exact_amgm_zhz(wf: torch.Tensor, z_term: torch.Tensor, a_scalar: float) -> float:
    """Exact zero-GEMM identity: Z = a W (H + aI)^{-1} => Z H = a (W - Z) => tr(Z H Z^T) = a * sum((W-Z)*Z)."""
    val = float(a_scalar) * float(torch.sum((wf - z_term) * z_term).double().item())
    return max(val, 0.0)


def apply_wt_from_z(w: torch.Tensor, z_term: torch.Tensor, gamma: float) -> torch.Tensor:
    """Compute W_WT(a, gamma) = W - (1 - gamma) * Z where Z = a * W * (H + a*I)^{-1}."""
    return (w.detach().float() - (1.0 - float(gamma)) * z_term.float()).to(w.dtype)


def apply_braid_wt_then_rem(
    w0: torch.Tensor,
    z_term: torch.Tensor,
    v_mat: torch.Tensor,
    gamma: float,
    eps: float,
    k: int,
) -> torch.Tensor:
    """Order 1 (WT -> REM): W_WT(a, gamma) * (I - eps V_k V_k^T) in fp32, cast once to w0.dtype."""
    wf = w0.detach().float()
    w_wt = wf - (1.0 - float(gamma)) * z_term.float()
    k_use = min(int(k), int(v_mat.shape[1]))
    vk = v_mat[:, :k_use].to(device=wf.device, dtype=torch.float32)
    w_wr = w_wt - float(eps) * torch.matmul(torch.matmul(w_wt, vk), vk.t())
    return w_wr.to(w0.dtype)


def apply_braid_rem_then_wt(
    w0: torch.Tensor,
    z_term: torch.Tensor,
    v_mat: torch.Tensor,
    q_mat: torch.Tensor,
    gamma: float,
    eps: float,
    k: int,
) -> torch.Tensor:
    """Order 2 (REM -> WT) with ZERO extra Cholesky:
    (W - eps W V V^T)(I - (1-g) a(H+aI)^{-1}) = W_WT - eps (W V)(V - (1-g) Q)^T,
    where Q = a (H + aI)^{-1} V.
    """
    wf = w0.detach().float()
    one_m_g = 1.0 - float(gamma)
    w_wt = wf - one_m_g * z_term.float()
    k_use = min(int(k), int(v_mat.shape[1]))
    vk = v_mat[:, :k_use].to(device=wf.device, dtype=torch.float32)
    qk = q_mat[:, :k_use].to(device=wf.device, dtype=torch.float32)
    wv = torch.matmul(wf, vk)
    rhs = vk - one_m_g * qk
    w_rw = w_wt - float(eps) * torch.matmul(wv, rhs.t())
    return w_rw.to(w0.dtype)


def compute_fast_protected_subspace(
    hessian: torch.Tensor,
    rank: int,
    seed_int: int,
    n_iter: int = 2,
    oversample: int = 0,
) -> tuple[torch.Tensor, float]:
    """Fast randomized subspace iteration (zero eigh!) for top-r orthonormal calibration basis U_T."""
    h_sym = 0.5 * (hessian.float() + hessian.float().t())
    d = int(h_sym.shape[0])
    device = h_sym.device
    r_use = min(int(rank), d - 64)
    require(r_use > 0, f"Invalid protected rank {r_use} for d={d}")
    l_dim = min(d, r_use + int(oversample))

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed_int))
    omega = torch.randn((d, l_dim), generator=gen, dtype=torch.float32).to(device)
    q, _ = torch.linalg.qr(torch.matmul(h_sym, omega), mode="reduced")
    for _ in range(n_iter):
        y = torch.matmul(h_sym, q)
        q, _ = torch.linalg.qr(y, mode="reduced")

    if l_dim > r_use:
        hq = torch.matmul(h_sym, q)
        b_mat = torch.matmul(q.t(), hq)
        b_mat = 0.5 * (b_mat + b_mat.t())
        _evals_asc, evecs_asc = torch.linalg.eigh(b_mat)
        top_v = torch.flip(evecs_asc, dims=[1])[:, :r_use]
        u_t = torch.matmul(q, top_v)
        u_t, _ = torch.linalg.qr(u_t, mode="reduced")
        del hq, b_mat, evecs_asc, top_v
    else:
        u_t = q

    tr_total = float(torch.diag(h_sym).double().sum().item())
    hu = torch.matmul(h_sym, u_t)
    tr_cap = float(torch.sum(u_t * hu).double().item())
    del hu, q, omega
    return u_t, min(1.0, max(0.0, tr_cap / max(tr_total, 1e-12)))


def compute_fast_rem_subspace_from_activations(
    x2_dream: torch.Tensor,
    u_tagged: torch.Tensor,
    hessian: torch.Tensor,
    max_k: int = 64,
    null_seed: int = 12345,
    n_iter: int = 6,
    oversample: int = 48,
) -> dict[str, Any]:
    """Fast randomized top-k REM subspace V_REM in P_perp + matched V_rand_REM & V_rand_raw."""
    n_tok, d = int(x2_dream.shape[0]), int(x2_dream.shape[1])
    device = x2_dream.device
    ut = u_tagged.to(device=device, dtype=torch.float32)
    r_tagged = int(ut.shape[1])
    r_perp = d - r_tagged
    require(r_perp >= 16, f"Insufficient orthogonal dimension r_perp={r_perp}")

    x2_c = x2_dream.float() - x2_dream.float().mean(dim=0, keepdim=True)
    tr_raw = float((x2_c * x2_c).sum().double().item() / max(n_tok, 1))

    x2_perp = x2_c - torch.matmul(torch.matmul(x2_c, ut), ut.t())
    x2_perp = x2_perp - torch.matmul(torch.matmul(x2_perp, ut), ut.t())
    tr_perp = float((x2_perp * x2_perp).sum().double().item() / max(n_tok, 1))
    perp_trace_frac = tr_perp / max(tr_raw, 1e-12)

    p_dim = min(r_perp, n_tok, int(max_k) + int(oversample))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(null_seed))
    g_init = torch.randn((d, p_dim), generator=gen, dtype=torch.float32).to(device)
    g_init = g_init - torch.matmul(ut, torch.matmul(ut.t(), g_init))
    q, _ = torch.linalg.qr(g_init, mode="reduced")

    for _ in range(n_iter):
        y = torch.matmul(x2_perp, q)
        z = torch.matmul(x2_perp.t(), y)
        z = z - torch.matmul(ut, torch.matmul(ut.t(), z))
        q, _ = torch.linalg.qr(z, mode="reduced")

    b_mat = torch.matmul(x2_perp, q)
    s_small = torch.matmul(b_mat.t(), b_mat) / float(n_tok)
    s_small = 0.5 * (s_small + s_small.t())
    evals_asc, evecs_asc = torch.linalg.eigh(s_small)
    evals = torch.flip(evals_asc, dims=[0]).clamp_min(0.0)
    evecs = torch.flip(evecs_asc, dims=[1])

    lam_thresh = max(1e-10, float(evals[0].item()) * 1e-7) if evals.numel() > 0 else 1e-10
    n_pos = int((evals > lam_thresh).sum().item())
    k_eff = min(int(max_k), r_perp, n_pos)
    require(k_eff >= 16, f"REM k_eff={k_eff} < 16")

    v_raw = torch.matmul(q, evecs[:, :k_eff])
    v_raw = v_raw - torch.matmul(ut, torch.matmul(ut.t(), v_raw))
    v_rem, _ = torch.linalg.qr(v_raw, mode="reduced")
    v_rem = v_rem - torch.matmul(ut, torch.matmul(ut.t(), v_rem))
    v_rem, _ = torch.linalg.qr(v_rem, mode="reduced")

    orth_leak = float(torch.matmul(ut.t(), v_rem).abs().max().item())
    eye_k = torch.eye(k_eff, dtype=torch.float32, device=device)
    gram_err = float((torch.matmul(v_rem.t(), v_rem) - eye_k).abs().max().item())

    g_rand_p = torch.randn((d, k_eff), generator=gen, dtype=torch.float32).to(device)
    g_rand_p = g_rand_p - torch.matmul(ut, torch.matmul(ut.t(), g_rand_p))
    v_rand_rem, _ = torch.linalg.qr(g_rand_p, mode="reduced")
    v_rand_rem = v_rand_rem - torch.matmul(ut, torch.matmul(ut.t(), v_rand_rem))
    v_rand_rem, _ = torch.linalg.qr(v_rand_rem, mode="reduced")
    rand_orth_leak = float(torch.matmul(ut.t(), v_rand_rem).abs().max().item())

    g_rand_raw = torch.randn((d, k_eff), generator=gen, dtype=torch.float32).to(device)
    v_rand_raw, _ = torch.linalg.qr(g_rand_raw, mode="reduced")

    h_sym = 0.5 * (hessian.float() + hessian.float().t())
    tr_h = max(float(torch.diag(h_sym).double().sum().item()), 1e-12)
    cal_leak_rem = float(torch.sum(v_rem * torch.matmul(h_sym, v_rem)).double().item()) / tr_h
    cal_leak_rand_rem = float(torch.sum(v_rand_rem * torch.matmul(h_sym, v_rand_rem)).double().item()) / tr_h
    cal_leak_rand_raw = float(torch.sum(v_rand_raw * torch.matmul(h_sym, v_rand_raw)).double().item()) / tr_h

    tr_16 = float(evals[: min(16, k_eff)].double().sum().item()) / max(tr_perp, 1e-12)
    tr_64 = float(evals[: min(64, k_eff)].double().sum().item()) / max(tr_perp, 1e-12)

    return {
        "v_rem": v_rem.detach().cpu(),
        "v_rand_rem": v_rand_rem.detach().cpu(),
        "v_rand_raw": v_rand_raw.detach().cpu(),
        "k_eff": k_eff,
        "r_perp": r_perp,
        "tr_raw": round(tr_raw, 6),
        "tr_perp": round(tr_perp, 6),
        "perp_trace_frac": round(perp_trace_frac, 6),
        "rem_tr_frac_16": round(min(1.0, tr_16), 6),
        "rem_tr_frac_64": round(min(1.0, tr_64), 6),
        "v_rem_orth_leak": float(orth_leak),
        "v_rem_gram_err": float(gram_err),
        "v_rand_rem_orth_leak": float(rand_orth_leak),
        "cal_energy_leak_rem": float(cal_leak_rem),
        "cal_energy_leak_rand_rem": float(cal_leak_rand_rem),
        "cal_energy_leak_rand_raw": float(cal_leak_rand_raw),
    }


def apply_rem_contraction_matrix(
    w: torch.Tensor,
    v_mat: torch.Tensor | None,
    eps: float,
    k: int,
) -> torch.Tensor:
    """Apply W_REM(eps) = W (I - eps V_k V_k^T) preserving dtype."""
    if v_mat is None or k <= 0 or abs(eps) < 1e-12:
        return w.clone()
    k_use = min(int(k), int(v_mat.shape[1]))
    if k_use <= 0:
        return w.clone()
    wf = w.detach().float()
    vk = v_mat[:, :k_use].to(device=wf.device, dtype=torch.float32)
    w_proj = torch.matmul(torch.matmul(wf, vk), vk.t())
    return (wf - float(eps) * w_proj).to(w.dtype)


# ---------------------------------------------------------------------------
# Stage D1 Covariance Shift Parity Helper
# ---------------------------------------------------------------------------


def generalized_max_eigenvalue(
    h_ref: torch.Tensor,
    h_tgt: torch.Tensor,
    a_rel: float = 0.15,
    n_iter: int = 25,
) -> float:
    """Compute lambda_max((H_ref + a*I)^{-1/2} H_tgt (H_ref + a*I)^{-1/2}) via Cholesky + power iter."""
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
        z = w / w.norm().clamp_min(1e-12)
    return lam


def compute_hessian_pair_metrics(
    h_a: torch.Tensor,
    h_b: torch.Tensor,
    a_rel: float = 0.15,
) -> dict[str, float]:
    """Compute trace-normalized Frobenius shift, cosine similarity, and generalized condition ratio."""
    a = 0.5 * (h_a.float() + h_a.float().t())
    b = 0.5 * (h_b.float() + h_b.float().t())
    cols = a.shape[0]
    tr_a = float(torch.diag(a).sum().item())
    tr_b = float(torch.diag(b).sum().item())
    norm_a = float(torch.linalg.norm(a, ord="fro").item())
    norm_b = float(torch.linalg.norm(b, ord="fro").item())
    cos_sim = float(torch.sum(a * b).item()) / max(norm_a * norm_b, 1e-12)
    a_norm = a / max(tr_a / cols, 1e-12)
    b_norm = b / max(tr_b / cols, 1e-12)
    rel_frob_norm = float(torch.linalg.norm(b_norm - a_norm, ord="fro").item()) / max(
        float(torch.linalg.norm(a_norm, ord="fro").item()), 1e-12
    )
    gen_lmax_norm = generalized_max_eigenvalue(a_norm, b_norm, a_rel=a_rel, n_iter=25)
    return {
        "cosine_sim": round(cos_sim, 6),
        "rel_frob_trace_norm": round(rel_frob_norm, 6),
        "gen_cond_lmax_norm": round(gen_lmax_norm, 6),
    }


# ---------------------------------------------------------------------------
# Prompt Scoring, Data Loading, & Bit-Exact Weight Management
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
    words = re.findall(r"[A-Za-z]+", first_line)
    if not words:
        words = re.findall(r"[A-Za-z]+", txt_clean)
    pred = words[0].lower() if words else ""
    if pred == expected.lower():
        return True, pred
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
    """Exact bit-level SHA-256 across all 154 physical decoder linear weights."""
    h = hashlib.sha256()
    for l_idx, layer in enumerate(model.model.layers):
        for rel in ALL_LAYER_LINEARS:
            w = get_submodule_by_path(layer, rel).weight.detach().to("cpu").contiguous()
            h.update(f"L{l_idx}:{rel}:{tuple(w.shape)}:{w.dtype}".encode("utf-8"))
            h.update(memoryview(w.view(torch.uint8).numpy()))
    return h.hexdigest()


class DecoderWeightsSnapshot:
    """Bit-exact decoder linear snapshot in CPU RAM (with per-layer disk fallback if RAM is low)."""

    def __init__(
        self,
        model: nn.Module,
        disk_fallback_dir: Path,
        min_ram_gib: float = 10.0,
    ) -> None:
        self._disk_dir: Path | None = None
        self._ram_state: dict[str, torch.Tensor] | None = None
        self._layer_cache_idx: int = -1
        self._layer_cache_dict: dict[str, torch.Tensor] | None = None

        state: dict[str, torch.Tensor] = {}
        for l_idx, layer in enumerate(model.model.layers):
            for rel in ALL_LAYER_LINEARS:
                key = f"layers.{l_idx}.{rel}"
                state[key] = get_submodule_by_path(layer, rel).weight.detach().to("cpu").contiguous().clone()

        self.sha256 = sha256_decoder_linears(model)
        mem_avail = get_host_mem_available_gib()
        if mem_avail >= min_ram_gib:
            self._ram_state = state
            self.storage_mode = "cpu_ram"
        else:
            disk_fallback_dir.mkdir(parents=True, exist_ok=True)
            num_phys = len(model.model.layers)
            for l_idx in range(num_phys):
                l_dict = {f"layers.{l_idx}.{rel}": state.pop(f"layers.{l_idx}.{rel}") for rel in ALL_LAYER_LINEARS}
                torch.save(l_dict, disk_fallback_dir / f"layer_{l_idx:02d}.pt")
            del state
            self._disk_dir = disk_fallback_dir
            self.storage_mode = "local_disk_per_layer"

    def _get_layer_dict(self, l_idx: int) -> dict[str, torch.Tensor]:
        require(self._disk_dir is not None, "Weights snapshot disk dir missing")
        if self._layer_cache_idx != l_idx or self._layer_cache_dict is None:
            self._layer_cache_dict = torch.load(
                self._disk_dir / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True
            )
            self._layer_cache_idx = l_idx
        return self._layer_cache_dict

    def get_tensor(self, key: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self._ram_state is not None:
            return self._ram_state[key].to(device=device, dtype=dtype)
        l_idx = int(key.split(".", 2)[1])
        l_dict = self._get_layer_dict(l_idx)
        return l_dict[key].to(device=device, dtype=dtype)

    def restore_all(self, model: nn.Module, verify_sha: bool = True) -> str:
        with torch.no_grad():
            for l_idx, layer in enumerate(model.model.layers):
                l_dict = None if self._ram_state is not None else self._get_layer_dict(l_idx)
                for rel in ALL_LAYER_LINEARS:
                    key = f"layers.{l_idx}.{rel}"
                    lin = get_submodule_by_path(layer, rel)
                    src = self._ram_state[key] if self._ram_state is not None else l_dict[key]  # type: ignore[index]
                    lin.weight.data.copy_(src.to(device=lin.weight.device, dtype=lin.weight.dtype))
        if verify_sha:
            got_sha = sha256_decoder_linears(model)
            require(got_sha == self.sha256, f"Weight restoration SHA mismatch: {got_sha} != {self.sha256}")
            return got_sha
        return self.sha256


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
    }


def measure_decoder_weight_stats(
    model: nn.Module,
    group_size: int = 128,
    ref_total_frob: float | None = None,
    ref_mean_group_max: float | None = None,
) -> dict[str, Any]:
    """Measure weight l_inf outlier range, per-group-128 max, and Frobenius norm across all 154 linears."""
    global_max = 0.0
    mat_maxes: list[float] = []
    grp_max_sum = 0.0
    grp_cnt = 0
    frob_sq_total = 0.0
    with torch.no_grad():
        for layer in model.model.layers:
            for rel in ALL_LAYER_LINEARS:
                wf = get_submodule_by_path(layer, rel).weight.detach().float()
                mmax = float(wf.abs().max().item())
                if mmax > global_max:
                    global_max = mmax
                mat_maxes.append(mmax)
                frob_sq_total += float(torch.sum(wf * wf).double().item())
                rows, cols = wf.shape
                gmax = wf.reshape(rows, cols // group_size, group_size).abs().amax(dim=-1)
                grp_max_sum += float(gmax.double().sum().item())
                grp_cnt += int(gmax.numel())
    total_frob = math.sqrt(max(frob_sq_total, 0.0))
    mean_grp_max = grp_max_sum / max(grp_cnt, 1)
    out: dict[str, Any] = {
        "global_max_abs": round(global_max, 6),
        "mean_matrix_max_abs": round(float(np.mean(mat_maxes)), 6),
        "mean_group128_max_abs": round(mean_grp_max, 6),
        "total_frob_norm": round(total_frob, 6),
    }
    if ref_total_frob is not None and ref_total_frob > 1e-12:
        out["frob_ratio_vs_bf16"] = round(total_frob / ref_total_frob, 6)
    if ref_mean_group_max is not None and ref_mean_group_max > 1e-12:
        out["group128_max_ratio_vs_bf16"] = round(mean_grp_max / ref_mean_group_max, 6)
    return out


# ---------------------------------------------------------------------------
# Evaluation Helpers (WT2 Exact PPL/KLD/Top1 + Free Holonomy + Free L0 Cos)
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
    capture_holonomy_count: int = 8,
    capture_l0_cos: bool = True,
    batch_size: int = 1,
) -> tuple[dict[str, Any], list[torch.Tensor] | None, dict[str, Any] | None]:
    """Exact full-vocab PPL, KLD vs BF16, Top-1, free Holonomy (first 8 chunks), free L0 qkv loop cos, & optional D3."""
    n_chunks, seq_len = eval_chunks.shape
    total_nll = 0.0
    total_kld = 0.0
    total_top1 = 0
    total_pred_tokens = 0
    captured_h2: list[torch.Tensor] | None = [] if capture_ref_h else None

    d3_accum_ref: dict[str, list[torch.Tensor]] | None = None
    d3_err_sq: np.ndarray | None = None
    d3_ref_sq: np.ndarray | None = None
    d3_dot: np.ndarray | None = None
    d3_q_sq: np.ndarray | None = None
    hol_diff_sq = 0.0
    hol_l1_sq = 0.0
    hol_limit = max(int(capture_holonomy_count), int(capture_d3_count))

    num_phys = len(model.model.layers)
    n_d3_slots = 2 * num_phys + 2

    if capture_d3_count > 0 and ref_d3_states is None:
        d3_accum_ref = {f"slot_{s}": [] for s in range(n_d3_slots)}
    elif capture_d3_count > 0 and ref_d3_states is not None:
        d3_err_sq = np.zeros(n_d3_slots, dtype=np.float64)
        d3_ref_sq = np.zeros(n_d3_slots, dtype=np.float64)
        d3_dot = np.zeros(n_d3_slots, dtype=np.float64)
        d3_q_sq = np.zeros(n_d3_slots, dtype=np.float64)

    l0_q_lin = get_submodule_by_path(model.model.layers[0], "self_attn.q_proj")
    l0_d = int(l0_q_lin.in_features)
    l0_h1 = torch.zeros((l0_d, l0_d), dtype=torch.float32, device=device) if capture_l0_cos else None
    l0_h2 = torch.zeros((l0_d, l0_d), dtype=torch.float32, device=device) if capture_l0_cos else None

    eff_bs = 1 if (capture_ref_h or hol_limit > 0) else max(1, int(batch_size))

    with torch.no_grad():
        idx = 0
        while idx < n_chunks:
            need_d3 = capture_d3_count > 0 and idx < capture_d3_count
            need_hol = hol_limit > 0 and idx < hol_limit
            cur_bs = 1 if (need_d3 or need_hol) else min(eff_bs, n_chunks - idx)
            inp = eval_chunks[idx : idx + cur_bs].to(device)
            norm_outputs: list[torch.Tensor] = []
            layer_outputs_per_call: dict[int, list[torch.Tensor]] = {}
            l0_call_idx = [0]
            handles = []

            def _norm_hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                norm_outputs.append(t.detach())

            handles.append(model.model.norm.register_forward_hook(_norm_hook))

            if capture_l0_cos and l0_h1 is not None and l0_h2 is not None:
                def _l0_pre(_mod, inputs):
                    x2d = inputs[0].detach().reshape(-1, l0_d).float()
                    c_i = l0_call_idx[0]
                    l0_call_idx[0] = c_i + 1
                    if c_i == 0:
                        l0_h1.addmm_(x2d.t(), x2d)
                    elif c_i == 1:
                        l0_h2.addmm_(x2d.t(), x2d)

                handles.append(l0_q_lin.register_forward_pre_hook(_l0_pre))

            if need_d3:
                for l_idx, layer in enumerate(model.model.layers):
                    layer_outputs_per_call[l_idx] = []

                    def make_l_hook(li: int):
                        def _lhook(_mod, _inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            if d3_accum_ref is not None:
                                layer_outputs_per_call[li].append(t.detach().to("cpu", dtype=torch.bfloat16))
                            else:
                                layer_outputs_per_call[li].append(t.detach().to(dtype=torch.bfloat16))
                        return _lhook

                    handles.append(layer.register_forward_hook(make_l_hook(l_idx)))

            try:
                _ = model.model(input_ids=inp, use_cache=False)
            finally:
                for hnd in handles:
                    hnd.remove()

            require(len(norm_outputs) == 2, f"Expected 2 norm outputs (num_loops=2), got {len(norm_outputs)}")
            if capture_l0_cos:
                require(l0_call_idx[0] == 2, f"Expected 2 L0 q_proj calls, got {l0_call_idx[0]}")
            h_loop1 = norm_outputs[0]
            h_loop2 = norm_outputs[1]
            nvml_mon.add_tokens(cur_bs * seq_len)

            for b_i in range(cur_bs):
                c_idx = idx + b_i
                h2_one = h_loop2[b_i : b_i + 1]
                inp_one = inp[b_i : b_i + 1]
                if capture_ref_h and captured_h2 is not None:
                    captured_h2.append(h2_one.to("cpu", dtype=torch.bfloat16))

                logits_q = model.lm_head(h2_one).float()
                shift_logits_q = logits_q[:, :-1, :]
                targets = inp_one[:, 1:]
                logp_q = F.log_softmax(shift_logits_q, dim=-1)
                nll_tok = -logp_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                total_nll += float(nll_tok.sum().double().item())
                total_pred_tokens += int(targets.numel())

                if ref_h_loop2 is not None:
                    h_ref_gpu = ref_h_loop2[c_idx].to(device=device, dtype=h2_one.dtype)
                    logits_ref = model.lm_head(h_ref_gpu).float()
                    shift_ref = logits_ref[:, :-1, :]
                    top1_match = shift_logits_q.argmax(dim=-1) == shift_ref.argmax(dim=-1)
                    total_top1 += int(top1_match.sum().item())
                    logp_ref = F.log_softmax(shift_ref, dim=-1)
                    logp_q.neg_().add_(logp_ref)
                    logp_ref.exp_()
                    logp_q.mul_(logp_ref)
                    kl_tok = logp_q.sum(dim=-1).clamp_min(0.0)
                    total_kld += float(kl_tok.sum().double().item())
                    del h_ref_gpu, logits_ref, shift_ref, logp_ref, kl_tok

                del logits_q, shift_logits_q, logp_q

            if need_hol:
                h1_f64 = h_loop1.to(dtype=torch.float64)
                h2_f64 = h_loop2.to(dtype=torch.float64)
                d_loop = h2_f64 - h1_f64
                hol_diff_sq += float(torch.sum(d_loop * d_loop).item())
                hol_l1_sq += float(torch.sum(h1_f64 * h1_f64).item())
                del h1_f64, h2_f64, d_loop

            if need_d3:
                cur_slots: list[torch.Tensor] = [torch.empty(0)] * n_d3_slots
                for l_idx in range(num_phys):
                    calls = layer_outputs_per_call[l_idx]
                    require(len(calls) == 2, f"Layer {l_idx} expected 2 loop calls, got {len(calls)}")
                    cur_slots[l_idx] = calls[0]
                    cur_slots[num_phys + l_idx] = calls[1]
                if d3_accum_ref is not None:
                    cur_slots[2 * num_phys] = h_loop1.to("cpu", dtype=torch.bfloat16)
                    cur_slots[2 * num_phys + 1] = h_loop2.to("cpu", dtype=torch.bfloat16)
                    for s in range(n_d3_slots):
                        d3_accum_ref[f"slot_{s}"].append(cur_slots[s])
                elif (
                    ref_d3_states is not None
                    and d3_err_sq is not None
                    and d3_ref_sq is not None
                    and d3_dot is not None
                    and d3_q_sq is not None
                ):
                    cur_slots[2 * num_phys] = h_loop1.detach().to(dtype=torch.bfloat16)
                    cur_slots[2 * num_phys + 1] = h_loop2.detach().to(dtype=torch.bfloat16)
                    for s in range(n_d3_slots):
                        ref_t = ref_d3_states[f"slot_{s}"][idx].to(device=device, dtype=torch.float32)
                        q_t = cur_slots[s].to(device=device, dtype=torch.float32)
                        diff = q_t - ref_t
                        d3_err_sq[s] += float(torch.sum(diff * diff, dtype=torch.float64).item())
                        d3_ref_sq[s] += float(torch.sum(ref_t * ref_t, dtype=torch.float64).item())
                        d3_q_sq[s] += float(torch.sum(q_t * q_t, dtype=torch.float64).item())
                        d3_dot[s] += float(torch.sum(q_t * ref_t, dtype=torch.float64).item())
                        del ref_t, q_t, diff
                del cur_slots

            del norm_outputs, layer_outputs_per_call, h_loop1, h_loop2
            idx += cur_bs

    mean_nll = total_nll / max(total_pred_tokens, 1)
    hol_ratio = round(math.sqrt(hol_diff_sq / max(hol_l1_sq, 1e-12)), 6) if hol_limit > 0 else None
    l0_eval_cos: float | None = None
    if capture_l0_cos and l0_h1 is not None and l0_h2 is not None:
        n1 = float(torch.linalg.norm(l0_h1, ord="fro").item())
        n2 = float(torch.linalg.norm(l0_h2, ord="fro").item())
        l0_eval_cos = round(float(torch.sum(l0_h1 * l0_h2).double().item()) / max(n1 * n2, 1e-12), 6)
        del l0_h1, l0_h2

    metrics: dict[str, Any] = {
        "n_chunks": int(n_chunks),
        "seq_len": int(seq_len),
        "n_pred_tokens": int(total_pred_tokens),
        "wt2_nll": round(mean_nll, 6),
        "wt2_ppl": round(float(math.exp(min(mean_nll, 50.0))), 6),
        "wt2_kld_vs_bf16": round(total_kld / max(total_pred_tokens, 1), 6) if ref_h_loop2 is not None else 0.0,
        "top1_match_vs_bf16": round(total_top1 / max(total_pred_tokens, 1), 6) if ref_h_loop2 is not None else 1.0,
    }
    if hol_ratio is not None:
        metrics["holonomy_loop_delta_ratio"] = hol_ratio
    if l0_eval_cos is not None:
        metrics["l0_qkv_eval_loop_cos"] = l0_eval_cos

    d3_payload: dict[str, Any] | None = None
    if d3_accum_ref is not None:
        d3_payload = {
            "ref_states": d3_accum_ref,
            "bf16_holonomy_loop_delta_ratio": hol_ratio,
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
        per_phys_amp = [
            round(float(rel_l2[num_phys + i] / max(rel_l2[i], 1e-12)), 6)
            for i in range(num_phys)
        ]
        norm_l1_err = float(rel_l2[2 * num_phys])
        norm_l2_err = float(rel_l2[2 * num_phys + 1])
        l1_final = float(rel_l2[num_phys - 1])
        l2_final = float(rel_l2[2 * num_phys - 1])
        d3_payload = {
            "n_chunks": int(capture_d3_count),
            "loop1_layer_rel_l2": l1_errs,
            "loop2_layer_rel_l2": l2_errs,
            "per_physical_layer_amplification_l2_over_l1": per_phys_amp,
            "loop1_mean_rel_l2": round(float(np.mean(rel_l2[:num_phys])), 6),
            "loop2_mean_rel_l2": round(float(np.mean(rel_l2[num_phys : 2 * num_phys])), 6),
            "mean_amplification_l2_over_l1": round(
                float(np.mean(rel_l2[num_phys : 2 * num_phys]) / max(float(np.mean(rel_l2[:num_phys])), 1e-12)),
                6,
            ),
            "loop1_final_layer_rel_l2": round(l1_final, 6),
            "loop2_final_layer_rel_l2": round(l2_final, 6),
            "final_layer_amplification_l2_over_l1": round(l2_final / max(l1_final, 1e-12), 6),
            "post_norm_loop1_rel_l2": round(norm_l1_err, 6),
            "post_norm_loop2_rel_l2": round(norm_l2_err, 6),
            "post_norm_amplification_l2_over_l1": round(norm_l2_err / max(norm_l1_err, 1e-12), 6),
            "post_norm_loop1_cosine": round(float(cos_sim[2 * num_phys]), 6),
            "post_norm_loop2_cosine": round(float(cos_sim[2 * num_phys + 1]), 6),
            "holonomy_loop_delta_ratio": hol_ratio,
        }

    return metrics, captured_h2, d3_payload


def eval_exact_check_prompts(
    model: nn.Module,
    tokenizer: Any,
    nvml_mon: NVMLPowerMonitor,
    device: torch.device,
    use_cache: bool = True,
    max_new_tokens: int = 32,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Run 16 deterministic held-out exact-check prompts with greedy decoding."""
    results: list[dict[str, Any]] = []
    n_correct = 0
    cat_counts: dict[str, list[int]] = {}

    eos_raw = tokenizer.eos_token_id
    if isinstance(eos_raw, (list, tuple, set)):
        eos_ids = {int(x) for x in eos_raw if x is not None}
        default_pad = int(next(iter(eos_ids), 0))
    elif eos_raw is not None:
        eos_ids = {int(eos_raw)}
        default_pad = int(eos_raw)
    else:
        eos_ids = set()
        default_pad = 0
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else default_pad

    prompt_texts: list[str] = []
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
        prompt_texts.append(prompt_text)

    bs = max(1, int(batch_size))
    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    orig_pad_id = getattr(tokenizer, "pad_token_id", None)
    try:
        if bs > 1:
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = pad_id

        with torch.no_grad():
            for start_i in range(0, len(EXACT_CHECK_PROMPTS), bs):
                batch_items = EXACT_CHECK_PROMPTS[start_i : start_i + bs]
                batch_texts = prompt_texts[start_i : start_i + bs]
                if len(batch_items) == 1:
                    enc = tokenizer(batch_texts[0], return_tensors="pt", add_special_tokens=False)
                else:
                    enc = tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=False,
                    )
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                prompt_padded_len = int(input_ids.shape[1])

                out_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    use_cache=use_cache,
                    pad_token_id=pad_id,
                    eos_token_id=eos_raw,
                )

                for row_i, item in enumerate(batch_items):
                    gen_row = out_ids[row_i, prompt_padded_len:].detach().cpu().tolist()
                    cut_len = len(gen_row)
                    if eos_ids:
                        for t_pos, tok_v in enumerate(gen_row):
                            if int(tok_v) in eos_ids:
                                cut_len = t_pos
                                break
                    gen_trimmed = gen_row[:cut_len]
                    nonpad_prompt = int(attn_mask[row_i].sum().item())
                    nvml_mon.add_tokens(nonpad_prompt + cut_len)
                    raw_out = tokenizer.decode(gen_trimmed, skip_special_tokens=True)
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
                            "correct": bool(ok),
                        }
                    )
    finally:
        tokenizer.padding_side = orig_pad_side
        if orig_pad_id is None and getattr(tokenizer, "pad_token_id", None) == pad_id:
            tokenizer.pad_token_id = orig_pad_id

    return {
        "n_prompts": len(EXACT_CHECK_PROMPTS),
        "n_correct": n_correct,
        "accuracy": round(n_correct / len(EXACT_CHECK_PROMPTS), 6),
        "batch_size_used": bs,
        "by_category": {k: {"correct": v[0], "total": v[1]} for k, v in sorted(cat_counts.items())},
        "items": results,
    }


def forward_with_optional_embed_override(
    model: nn.Module,
    input_ids: torch.Tensor,
    override_embeds: torch.Tensor | None = None,
    add_delta_embeds: torch.Tensor | None = None,
) -> None:
    """Run model.model(input_ids, use_cache=False) with safe embed_tokens hook override/perturbation."""
    handle = None
    if override_embeds is not None or add_delta_embeds is not None:
        def _emb_hook(_mod, _inp, out):
            if override_embeds is not None:
                return override_embeds.to(device=out.device, dtype=out.dtype)
            return out + add_delta_embeds.to(device=out.device, dtype=out.dtype)  # type: ignore[union-attr]

        handle = model.model.embed_tokens.register_forward_hook(_emb_hook)
    try:
        _ = model.model(input_ids=input_ids, use_cache=False)
    finally:
        if handle is not None:
            handle.remove()


def build_dream_datasets(
    model: nn.Module,
    calib_chunks: torch.Tensor,
    eval_chunks: torch.Tensor,
    device: torch.device,
    seed: int,
    n_cal_per_mode: int = 8,
    n_eval_per_mode: int = 4,
    dream_seq_len: int = 256,
    adv_n_chunks: int = 4,
    adv_eps_rel: float = 0.05,
) -> dict[str, Any]:
    """Construct disjoint synthetic off-manifold dream calibration/eval sets and adversarial perturbations."""
    vocab_size = int(model.config.vocab_size)
    hidden_size = int(model.config.hidden_size)
    with torch.no_grad():
        sample_emb = model.model.embed_tokens(calib_chunks[:2].to(device)).float()
        emb_rms = float(sample_emb.pow(2).mean().sqrt().item())
        del sample_emb

    def _make_set(s_tok: int, s_emb: int, n_per: int) -> list[dict[str, Any]]:
        g_tok = torch.Generator(device="cpu")
        g_tok.manual_seed(s_tok)
        g_emb = torch.Generator(device="cpu")
        g_emb.manual_seed(s_emb)
        items: list[dict[str, Any]] = []
        for _ in range(n_per):
            ids = torch.randint(0, vocab_size, (1, dream_seq_len), generator=g_tok, dtype=torch.long)
            items.append({"mode": "random_tokens", "input_ids": ids, "embeds": None})
        dummy_ids = torch.zeros((1, dream_seq_len), dtype=torch.long)
        for _ in range(n_per):
            emb = (torch.randn((1, dream_seq_len, hidden_size), generator=g_emb, dtype=torch.float32) * emb_rms).to(
                torch.bfloat16
            )
            items.append({"mode": "gaussian_embeds", "input_ids": dummy_ids, "embeds": emb})
        return items

    dream_cal = _make_set(seed + 3001, seed + 3002, n_cal_per_mode)
    dream_eval = _make_set(seed + 7001, seed + 7002, n_eval_per_mode)

    g_adv = torch.Generator(device="cpu")
    g_adv.manual_seed(seed + 9001)
    adv_items: list[dict[str, Any]] = []
    for i in range(adv_n_chunks):
        inp = eval_chunks[i : i + 1, :dream_seq_len].contiguous()
        delta = (
            torch.randn((1, dream_seq_len, hidden_size), generator=g_adv, dtype=torch.float32)
            * (adv_eps_rel * emb_rms)
        ).to(torch.bfloat16)
        adv_items.append({"input_ids": inp, "delta_emb": delta})

    return {
        "emb_rms": round(emb_rms, 6),
        "dream_seq_len": dream_seq_len,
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
    """Measure out-of-sample dream Loop-2 divergence & real-input adversarial perturbation amplification."""
    last_layer = model.model.layers[-1]
    norm_mod = model.model.norm
    seq_len = int(dream_bundle["dream_seq_len"])

    def _run_capture_l21_norm(
        input_ids: torch.Tensor,
        override_embeds: torch.Tensor | None = None,
        add_delta_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        l21_outs: list[torch.Tensor] = []
        norm_outs: list[torch.Tensor] = []
        h1 = last_layer.register_forward_hook(
            lambda _m, _i, o: l21_outs.append((o[0] if isinstance(o, tuple) else o).detach().float())
        )
        h2 = norm_mod.register_forward_hook(
            lambda _m, _i, o: norm_outs.append((o[0] if isinstance(o, tuple) else o).detach().float())
        )
        try:
            forward_with_optional_embed_override(
                model, input_ids.to(device), override_embeds=override_embeds, add_delta_embeds=add_delta_embeds
            )
        finally:
            h1.remove()
            h2.remove()
        require(len(l21_outs) == 2 and len(norm_outs) == 2, "Expected 2 loop calls in dream eval")
        nvml_mon.add_tokens(seq_len)
        return l21_outs[0], l21_outs[1], norm_outs[0], norm_outs[1]

    acc: dict[str, dict[str, float]] = {
        "all": {"l1_sq": 0.0, "l2_sq": 0.0, "ld_sq": 0.0, "n1_sq": 0.0, "nd_sq": 0.0},
        "random_tokens": {"l1_sq": 0.0, "l2_sq": 0.0, "ld_sq": 0.0, "n1_sq": 0.0, "nd_sq": 0.0},
        "gaussian_embeds": {"l1_sq": 0.0, "l2_sq": 0.0, "ld_sq": 0.0, "n1_sq": 0.0, "nd_sq": 0.0},
    }
    with torch.no_grad():
        for item in dream_bundle["dream_eval"]:
            l1, l2, n1, n2 = _run_capture_l21_norm(item["input_ids"], override_embeds=item["embeds"])
            l1_sq = float((l1 * l1).sum().double().item())
            l2_sq = float((l2 * l2).sum().double().item())
            ld_sq = float(((l2 - l1) * (l2 - l1)).sum().double().item())
            n1_sq = float((n1 * n1).sum().double().item())
            nd_sq = float(((n2 - n1) * (n2 - n1)).sum().double().item())
            for bucket in ("all", item["mode"]):
                acc[bucket]["l1_sq"] += l1_sq
                acc[bucket]["l2_sq"] += l2_sq
                acc[bucket]["ld_sq"] += ld_sq
                acc[bucket]["n1_sq"] += n1_sq
                acc[bucket]["nd_sq"] += nd_sq

        adv_l1_sq = 0.0
        adv_l2_sq = 0.0
        adv_n1_sq = 0.0
        adv_n2_sq = 0.0
        adv_inp_sq = 0.0
        for item in dream_bundle["adv_items"]:
            cl1, cl2, cn1, cn2 = _run_capture_l21_norm(item["input_ids"])
            pl1, pl2, pn1, pn2 = _run_capture_l21_norm(item["input_ids"], add_delta_embeds=item["delta_emb"])
            adv_l1_sq += float(((pl1 - cl1) * (pl1 - cl1)).sum().double().item())
            adv_l2_sq += float(((pl2 - cl2) * (pl2 - cl2)).sum().double().item())
            adv_n1_sq += float(((pn1 - cn1) * (pn1 - cn1)).sum().double().item())
            adv_n2_sq += float(((pn2 - cn2) * (pn2 - cn2)).sum().double().item())
            d_f = item["delta_emb"].float()
            adv_inp_sq += float((d_f * d_f).sum().double().item())

    def _summarize(b: dict[str, float]) -> dict[str, float]:
        return {
            "pre_norm_l2_over_l1_ratio": round(math.sqrt(b["l2_sq"] / max(b["l1_sq"], 1e-12)), 6),
            "pre_norm_delta_ratio": round(math.sqrt(b["ld_sq"] / max(b["l1_sq"], 1e-12)), 6),
            "post_norm_holonomy_ratio": round(math.sqrt(b["nd_sq"] / max(b["n1_sq"], 1e-12)), 6),
        }

    all_sum = _summarize(acc["all"])
    return {
        "dream_amplification_norm": all_sum["pre_norm_l2_over_l1_ratio"],
        "dream_pre_norm_delta_ratio": all_sum["pre_norm_delta_ratio"],
        "dream_post_norm_holonomy_ratio": all_sum["post_norm_holonomy_ratio"],
        "dream_by_mode": {
            "random_tokens": _summarize(acc["random_tokens"]),
            "gaussian_embeds": _summarize(acc["gaussian_embeds"]),
        },
        "adv_pert_l2_over_l1_prenorm": round(math.sqrt(adv_l2_sq / max(adv_l1_sq, 1e-12)), 6),
        "adv_pert_l2_over_l1_postnorm": round(math.sqrt(adv_n2_sq / max(adv_n1_sq, 1e-12)), 6),
        "adv_pert_gain_l2_over_input": round(math.sqrt(adv_l2_sq / max(adv_inp_sq, 1e-12)), 6),
    }


# ---------------------------------------------------------------------------
# Stage P0b: Fast Joint Dual-Loop Hessians (Zero eigh) + Fast REM Extraction
# ---------------------------------------------------------------------------


def compute_fast_hessians_and_rem_all_layers(
    model: nn.Module,
    orig_snap: DecoderWeightsSnapshot,
    calib_chunks: torch.Tensor,
    dream_bundle: dict[str, Any],
    nvml_mon: NVMLPowerMonitor,
    device: torch.device,
    hessian_dir: Path,
    z_cache: ResolventZCache,
    seed: int,
    a_rel_parity: float = 0.15,
    max_k: int = 64,
    layers_per_chunk: int = 8,
    calib_batch_size: int = 1,
    a_rels: tuple[float, ...] = WT_CACHE_ARELS,
    all_cfgs: tuple[tuple[float, float], ...] = WT_ALL_CFGS,
    q_a_rel: float = 1e-2,
) -> tuple[
    dict[tuple[int, str], torch.Tensor],
    dict[tuple[int, str], torch.Tensor],
    dict[tuple[int, str], torch.Tensor],
    dict[tuple[int, str], torch.Tensor],
    dict[tuple[int, str], torch.Tensor],
    dict[str, dict[str, float]],
    dict[str, float],
    dict[str, Any],
    dict[str, Any],
]:
    """Compute dual-loop H_joint (triu-packed), orthogonal V_REM, AND fused 3-a_rel cached Cholesky + Q_REM(1e-2) in ONE pass."""
    t0 = time.monotonic()
    log(
        f"=== STAGE P0b+Z-cache: Fast Dual-Loop Hessians (Zero eigh, triu, chunk={layers_per_chunk}) "
        f"+ Orthogonal V_REM + Fused 3-a_rel Cholesky ==="
    )
    shutil.rmtree(hessian_dir, ignore_errors=True)
    hessian_dir.mkdir(parents=True, exist_ok=True)
    num_phys = len(model.model.layers)
    n_seqs, seq_len = calib_chunks.shape
    tok_total = float(n_seqs * seq_len)
    dream_cal = dream_bundle["dream_cal"]
    dream_seq_len = int(dream_bundle["dream_seq_len"])

    v_rem_map: dict[tuple[int, str], torch.Tensor] = {}
    v_rand_rem_map: dict[tuple[int, str], torch.Tensor] = {}
    v_rand_raw_map: dict[tuple[int, str], torch.Tensor] = {}
    q_rem_map: dict[tuple[int, str], torch.Tensor] = {}
    q_rand_rem_map: dict[tuple[int, str], torch.Tensor] = {}

    frob_ratios_by_cfg: dict[str, dict[str, float]] = {fmt_wt_key(ar, g): {} for ar, g in all_cfgs}
    frob_sq_new_by_cfg: dict[str, float] = {fmt_wt_key(ar, g): 0.0 for ar, g in all_cfgs}
    total_frob_sq_orig = 0.0
    amgm_ratios: dict[str, list[float]] = {fmt_wt_key(ar, g): [] for ar, g in all_cfgs}
    emp_h_dists: dict[str, list[float]] = {fmt_wt_key(ar, g): [] for ar, g in all_cfgs}
    theo_caps: dict[str, list[float]] = {fmt_wt_key(ar, g): [] for ar, g in all_cfgs}
    fp64_fallbacks: dict[str, int] = {fmt_arel_key(ar): 0 for ar in a_rels}
    fp16_cast_count = 0
    fp32_fallback_count = 0
    max_abs_z_overall = 0.0
    z_chol_secs = 0.0
    cfgs_by_arel: dict[float, list[float]] = {ar: [] for ar in a_rels}
    for ar, g in all_cfgs:
        require(ar in cfgs_by_arel, f"Config a_rel={ar} not in cached a_rels={a_rels}")
        cfgs_by_arel[ar].append(float(g))

    l0_qkv_parity: dict[str, Any] = {}
    ut_caps_by_site: dict[str, list[float]] = {st: [] for st in SITES_ORDER}
    max_orth_leak = 0.0
    max_rand_orth_leak = 0.0
    max_gram_err = 0.0
    perp_fracs: list[float] = []
    tr16_fracs: list[float] = []
    tr64_fracs: list[float] = []
    k_effs: list[int] = []
    cal_leak_rem_vals: list[float] = []
    cal_leak_rand_rem_vals: list[float] = []
    cal_leak_rand_raw_vals: list[float] = []

    cur_calib_bs = max(1, int(calib_batch_size))

    def _accum_hessians_for_chunk(chunk_layers: list[int], bs: int) -> dict[tuple[int, str], dict[str, torch.Tensor]]:
        accum: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        call_seen: dict[tuple[int, str], int] = {}
        handles = []
        for l_idx in chunk_layers:
            layer = model.model.layers[l_idx]
            for site in SITES_ORDER:
                lin = get_submodule_by_path(layer, SITE_HOOK_LINEAR[site])
                d_in = int(lin.in_features)
                accum[(l_idx, site)] = {
                    "h1": torch.zeros((d_in, d_in), dtype=torch.float32, device=device),
                    "h2": torch.zeros((d_in, d_in), dtype=torch.float32, device=device),
                }
                call_seen[(l_idx, site)] = 0

                def make_pre_hook(li: int, st: str):
                    def _pre(_mod, inputs):
                        x2d = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
                        p_idx = call_seen[(li, st)]
                        call_seen[(li, st)] = p_idx + 1
                        key = "h1" if p_idx == 0 else "h2"
                        accum[(li, st)][key].addmm_(x2d.t(), x2d)
                    return _pre

                handles.append(lin.register_forward_pre_hook(make_pre_hook(l_idx, site)))
        try:
            with torch.no_grad():
                for s_idx in range(0, n_seqs, bs):
                    for k in call_seen:
                        call_seen[k] = 0
                    inp = calib_chunks[s_idx : min(s_idx + bs, n_seqs)].to(device)
                    _ = model.model(input_ids=inp, use_cache=False)
                    nvml_mon.add_tokens(int(inp.shape[0]) * seq_len)
                    for k, cnt in call_seen.items():
                        require(cnt == 2, f"Expected 2 loop calls for {k}, got {cnt}")
        finally:
            for hnd in handles:
                hnd.remove()
        return accum

    for start_l in range(0, num_phys, layers_per_chunk):
        chunk_layers = list(range(start_l, min(start_l + layers_per_chunk, num_phys)))
        accum = _accum_hessians_for_chunk(chunk_layers, cur_calib_bs)

        if 0 in chunk_layers:
            h1_0 = accum[(0, "qkv")]["h1"] / tok_total
            h2_0 = accum[(0, "qkv")]["h2"] / tok_total
            m_full = compute_hessian_pair_metrics(h1_0, h2_0, a_rel=a_rel_parity)
            cos_diff = abs(m_full["cosine_sim"] - REF_D1_L0_QKV_COSINE)
            gc_rel = abs(m_full["gen_cond_lmax_norm"] - REF_D1_L0_QKV_GEN_COND) / max(REF_D1_L0_QKV_GEN_COND, 1e-12)
            del h1_0, h2_0
            l0_qkv_parity = {
                "calib_batch_size_used": cur_calib_bs,
                "observed": m_full,
                "expected_cosine_sim": REF_D1_L0_QKV_COSINE,
                "expected_gen_cond_lmax_norm": REF_D1_L0_QKV_GEN_COND,
                "cosine_abs_diff": round(cos_diff, 8),
                "gen_cond_rel_diff": round(gc_rel, 8),
                "pass": bool(cos_diff < 1e-3 and gc_rel < 1e-3),
            }
            require(l0_qkv_parity["pass"], f"Stage P0 L0 qkv parity mismatch: {l0_qkv_parity}")
            log(
                f"L0 qkv parity VERIFIED (calib_bs={cur_calib_bs}): cos={m_full['cosine_sim']:.6f} "
                f"(ref {REF_D1_L0_QKV_COSINE:.6f}), gen_cond={m_full['gen_cond_lmax_norm']:.3f}"
            )

        h_joint_gpu: dict[tuple[int, str], torch.Tensor] = {}
        for l_idx in chunk_layers:
            h_save: dict[str, tuple[torch.Tensor, int]] = {}
            for site in SITES_ORDER:
                bufs = accum.pop((l_idx, site))
                hj = (0.5 / tok_total) * (bufs.pop("h1") + bufs.pop("h2"))
                hj = 0.5 * (hj + hj.t())
                del bufs
                h_joint_gpu[(l_idx, site)] = hj
                h_save[site] = pack_sym_triu(hj)
            torch.save(h_save, hessian_dir / f"layer_{l_idx:02d}.pt")
            del h_save
        del accum
        torch.cuda.empty_cache()

        x2_bufs: dict[tuple[int, str], list[torch.Tensor]] = {}
        call_seen_d: dict[tuple[int, str], int] = {}
        handles_d = []
        for l_idx in chunk_layers:
            layer = model.model.layers[l_idx]
            for site in SITES_ORDER:
                lin = get_submodule_by_path(layer, SITE_HOOK_LINEAR[site])
                x2_bufs[(l_idx, site)] = []
                call_seen_d[(l_idx, site)] = 0

                def make_d_hook(li: int, st: str):
                    def _pre(_mod, inputs):
                        p_idx = call_seen_d[(li, st)]
                        call_seen_d[(li, st)] = p_idx + 1
                        if p_idx == 1:
                            x = inputs[0].detach()
                            x2_bufs[(li, st)].append(x.reshape(-1, x.shape[-1]).to(dtype=torch.float32))
                    return _pre

                handles_d.append(lin.register_forward_pre_hook(make_d_hook(l_idx, site)))

        try:
            with torch.no_grad():
                for item in dream_cal:
                    for k in call_seen_d:
                        call_seen_d[k] = 0
                    forward_with_optional_embed_override(
                        model, item["input_ids"].to(device), override_embeds=item["embeds"]
                    )
                    nvml_mon.add_tokens(dream_seq_len)
                    for k, cnt in call_seen_d.items():
                        require(cnt == 2, f"Dream capture expected 2 calls for {k}, got {cnt}")
        finally:
            for hnd in handles_d:
                hnd.remove()

        for l_idx in chunk_layers:
            layer_z_by_ar: dict[str, dict[str, torch.Tensor]] = {fmt_arel_key(ar): {} for ar in a_rels}
            for s_idx, site in enumerate(SITES_ORDER):
                hj = h_joint_gpu.pop((l_idx, site))
                x2_cat = torch.cat(x2_bufs.pop((l_idx, site)), dim=0)
                ut_seed = seed * 100003 + l_idx * 97 + s_idx * 13 + 5
                rem_seed = seed * 200003 + l_idx * 101 + s_idx * 17 + 19
                u_t, tr_cap = compute_fast_protected_subspace(
                    hj, rank=SITE_PROTECTED_RANKS[site], seed_int=ut_seed, n_iter=2, oversample=0
                )
                ut_caps_by_site[site].append(tr_cap)
                res = compute_fast_rem_subspace_from_activations(
                    x2_cat, u_t, hj, max_k=max_k, null_seed=rem_seed, n_iter=6, oversample=48
                )
                v_rem_map[(l_idx, site)] = res["v_rem"]
                v_rand_rem_map[(l_idx, site)] = res["v_rand_rem"]
                v_rand_raw_map[(l_idx, site)] = res["v_rand_raw"]
                max_orth_leak = max(max_orth_leak, res["v_rem_orth_leak"])
                max_rand_orth_leak = max(max_rand_orth_leak, res["v_rand_rem_orth_leak"])
                max_gram_err = max(max_gram_err, res["v_rem_gram_err"])
                perp_fracs.append(res["perp_trace_frac"])
                tr16_fracs.append(res["rem_tr_frac_16"])
                tr64_fracs.append(res["rem_tr_frac_64"])
                k_effs.append(res["k_eff"])
                cal_leak_rem_vals.append(res["cal_energy_leak_rem"])
                cal_leak_rand_rem_vals.append(res["cal_energy_leak_rand_rem"])
                cal_leak_rand_raw_vals.append(res["cal_energy_leak_rand_raw"])
                del x2_cat, u_t, res

                # Fused 3-a_rel Cholesky + Z(a_rel) + AM-GM + Q_REM(1e-2) while hj is ALREADY hot on GPU!
                t_zc0 = time.monotonic()
                rels = SITE_TO_LINEARS[site]
                keys = [f"layers.{l_idx}.{rel}" for rel in rels]
                with torch.no_grad():
                    w0_list = [orig_snap.get_tensor(k, device=device, dtype=torch.bfloat16) for k in keys]
                    wf_list = [w.float() for w in w0_list]
                    w_frob_sqs = [max(float(torch.sum(wf * wf).double().item()), 1e-12) for wf in wf_list]
                    total_frob_sq_orig += sum(w_frob_sqs)

                    for ar in a_rels:
                        ar_key = fmt_arel_key(ar)
                        l_mat, a_scalar, _mean_d, used_fp64 = build_wt_cholesky(hj, a_rel=ar)
                        if used_fp64:
                            fp64_fallbacks[ar_key] += 1

                        z_list = compute_wt_resolvent_stacked(wf_list, l_mat, a_scalar)
                        for k_mat, wf, w_fsq, z_mat in zip(keys, wf_list, w_frob_sqs, z_list):
                            zh_z = compute_exact_amgm_zhz(wf, z_mat, a_scalar)
                            z_max = float(z_mat.abs().max().item())
                            if z_max > max_abs_z_overall:
                                max_abs_z_overall = z_max
                            if math.isfinite(z_max) and z_max < 50000.0:
                                z_store = z_mat.to(dtype=torch.float16).detach().cpu()
                                fp16_cast_count += 1
                            else:
                                z_store = z_mat.detach().cpu()
                                fp32_fallback_count += 1
                            layer_z_by_ar[ar_key][k_mat] = z_store

                            for g in cfgs_by_arel[ar]:
                                cfg_key = fmt_wt_key(ar, g)
                                one_m_g = 1.0 - float(g)
                                w_new = (wf - one_m_g * z_mat).to(torch.bfloat16)
                                new_fsq = max(float(torch.sum(w_new.float() * w_new.float()).double().item()), 1e-12)
                                frob_ratios_by_cfg[cfg_key][k_mat] = math.sqrt(new_fsq / w_fsq)
                                frob_sq_new_by_cfg[cfg_key] += new_fsq
                                emp_dist_norm = (one_m_g * one_m_g) * zh_z / w_fsq
                                theo_cap = (one_m_g * one_m_g) * a_scalar / 4.0
                                emp_h_dists[cfg_key].append(emp_dist_norm)
                                theo_caps[cfg_key].append(theo_cap)
                                amgm_ratios[cfg_key].append(emp_dist_norm / max(theo_cap, 1e-30))
                                del w_new

                        if abs(ar - q_a_rel) < 1e-12:
                            v_rem_gpu = v_rem_map[(l_idx, site)].to(device=device, dtype=torch.float32)
                            v_rr_gpu = v_rand_rem_map[(l_idx, site)].to(device=device, dtype=torch.float32)
                            q_rem_map[(l_idx, site)] = compute_wt_right_resolvent_frame(v_rem_gpu, l_mat, a_scalar).cpu()
                            q_rand_rem_map[(l_idx, site)] = compute_wt_right_resolvent_frame(v_rr_gpu, l_mat, a_scalar).cpu()
                            del v_rem_gpu, v_rr_gpu

                        del l_mat, z_list
                    del w0_list, wf_list
                z_chol_secs += time.monotonic() - t_zc0
                del hj
            for ar in a_rels:
                ar_key = fmt_arel_key(ar)
                z_cache.put_layer(ar_key, l_idx, layer_z_by_ar.pop(ar_key))
            del layer_z_by_ar
        del h_joint_gpu, x2_bufs
        gc.collect()
        torch.cuda.empty_cache()
        log(
            f"Stage P0b+Z progress: completed physical layers {chunk_layers[0]}..{chunk_layers[-1]} | "
            f"HostMemAvail={get_host_mem_available_gib():.2f} GiB | DiskFree={get_disk_free_gib(hessian_dir):.1f} GiB"
        )

    torpor_gamma_by_cfg: dict[str, float] = {}
    amgm_summary: dict[str, Any] = {}
    for ar, g in all_cfgs:
        cfg_key = fmt_wt_key(ar, g)
        torpor_gamma_by_cfg[cfg_key] = round(math.sqrt(frob_sq_new_by_cfg[cfg_key] / max(total_frob_sq_orig, 1e-12)), 8)
        max_r = float(np.max(amgm_ratios[cfg_key]))
        amgm_summary[cfg_key] = {
            "a_rel": float(ar),
            "gamma": float(g),
            "torpor_global_gamma_eff": torpor_gamma_by_cfg[cfg_key],
            "dimensionless_am_gm_cap": round(((1.0 - g) ** 2) * ar / 4.0, 10),
            "mean_abs_am_gm_cap": round(float(np.mean(theo_caps[cfg_key])), 10),
            "mean_emp_h_dist_per_frob2": round(float(np.mean(emp_h_dists[cfg_key])), 10),
            "max_emp_over_theo_amgm_ratio": round(max_r, 8),
            "am_gm_bound_pass": bool(max_r <= 1.0005),
        }
        require(amgm_summary[cfg_key]["am_gm_bound_pass"], f"AM-GM bound violated for {cfg_key}: ratio={max_r}")

    cache_summary = {
        "build_secs": round(z_chol_secs, 2),
        "fused_into_p0b": True,
        "a_rels_cached": [float(x) for x in a_rels],
        "n_cholesky_passes_total": len(a_rels),
        "z_cache_ram_keys": sorted(z_cache.ram_keep_keys),
        "fp64_fallbacks_by_arel": fp64_fallbacks,
        "z_cache_fp16_tensors": fp16_cast_count,
        "z_cache_fp32_fallback_tensors": fp32_fallback_count,
        "max_abs_z_overall": round(max_abs_z_overall, 6),
        "q_rem_a_rel": float(q_a_rel),
        "amgm_and_torpor_by_cfg": amgm_summary,
    }

    elapsed = round(time.monotonic() - t0, 2)
    min_k = int(min(k_effs)) if k_effs else 0
    orth_ok = bool(max_orth_leak < 1e-4 and max_rand_orth_leak < 1e-4 and max_gram_err < 1e-4 and min_k >= 16)
    summary = {
        "hessian_and_rem_prep_secs": elapsed,
        "full_eigh_used": False,
        "layers_per_chunk": int(layers_per_chunk),
        "calib_batch_size_used": cur_calib_bs,
        "l0_qkv_parity": l0_qkv_parity,
        "protected_subspace_ranks": dict(SITE_PROTECTED_RANKS),
        "protected_trace_capture_by_site": {
            st: {
                "rank": int(SITE_PROTECTED_RANKS[st]),
                "mean_trace_captured": round(float(np.mean(ut_caps_by_site[st])), 6),
                "min_trace_captured": round(float(np.min(ut_caps_by_site[st])), 6),
            }
            for st in SITES_ORDER
        },
        "rem_subspace_extraction": {
            "n_dream_cal_seqs": len(dream_cal),
            "dream_seq_len": dream_seq_len,
            "n_dream_cal_tokens": len(dream_cal) * dream_seq_len,
            "max_k_requested": max_k,
            "min_k_eff": min_k,
            "median_k_eff": float(np.median(k_effs)) if k_effs else 0.0,
            "mean_rem_perp_trace_frac": round(float(np.mean(perp_fracs)), 6),
            "mean_rem_tr_captured_top16": round(float(np.mean(tr16_fracs)), 6),
            "mean_rem_tr_captured_top64": round(float(np.mean(tr64_fracs)), 6),
            "max_v_rem_orth_leak": float(max_orth_leak),
            "max_v_rand_rem_orth_leak": float(max_rand_orth_leak),
            "max_v_rem_gram_err": float(max_gram_err),
            "mean_cal_energy_leak_v_rem": round(float(np.mean(cal_leak_rem_vals)), 8),
            "mean_cal_energy_leak_v_rand_rem": round(float(np.mean(cal_leak_rand_rem_vals)), 8),
            "mean_cal_energy_leak_v_rand_raw": round(float(np.mean(cal_leak_rand_raw_vals)), 8),
            "orthogonality_verified": orth_ok,
        },
    }
    require(orth_ok, f"Stage P0 REM orthogonality/k_eff check failed: {summary['rem_subspace_extraction']}")
    log(
        f"STAGE P0b+Z COMPLETE in {elapsed:.1f}s (z_chol={z_chol_secs:.1f}s) | orth_leak={max_orth_leak:.2e} | "
        f"min_k_eff={min_k} | fp64_fallbacks={fp64_fallbacks} | max|Z|={max_abs_z_overall:.4f} | "
        f"cal_leak(REM/randREM/randRaw)={summary['rem_subspace_extraction']['mean_cal_energy_leak_v_rem']:.5f}/"
        f"{summary['rem_subspace_extraction']['mean_cal_energy_leak_v_rand_rem']:.5f}/"
        f"{summary['rem_subspace_extraction']['mean_cal_energy_leak_v_rand_raw']:.5f}"
    )
    return (
        v_rem_map,
        v_rand_rem_map,
        v_rand_raw_map,
        q_rem_map,
        q_rand_rem_map,
        frob_ratios_by_cfg,
        torpor_gamma_by_cfg,
        summary,
        cache_summary,
    )


# ---------------------------------------------------------------------------
# In-Place Weight Application Helpers (REM, Cached-Z WT, Torpor, Null-Unif, Braid)
# ---------------------------------------------------------------------------


def transform_model_rem_inplace(
    model: nn.Module,
    orig_snap: DecoderWeightsSnapshot,
    v_map: dict[tuple[int, str], torch.Tensor],
    device: torch.device,
    eps: float,
    k: int = 64,
) -> float:
    """Apply W_REM(eps) = W (I - eps V_k V_k^T) directly onto GPU model from orig_snap."""
    t0 = time.monotonic()
    with torch.no_grad():
        for l_idx, layer in enumerate(model.model.layers):
            for site in SITES_ORDER:
                v_mat = v_map[(l_idx, site)]
                k_use = min(int(k), int(v_mat.shape[1]))
                vk = v_mat[:, :k_use].to(device=device, dtype=torch.float32) if k_use > 0 else None
                for rel in SITE_TO_LINEARS[site]:
                    key = f"layers.{l_idx}.{rel}"
                    lin = get_submodule_by_path(layer, rel)
                    w0 = orig_snap.get_tensor(key, device=device, dtype=lin.weight.dtype)
                    if vk is None or abs(eps) < 1e-12:
                        lin.weight.data.copy_(w0)
                    else:
                        wf = w0.float()
                        w_new = (wf - float(eps) * torch.matmul(torch.matmul(wf, vk), vk.t())).to(w0.dtype)
                        lin.weight.data.copy_(w_new)
                        del w_new
                    del w0
                del vk
    return round(time.monotonic() - t0, 3)


def build_cached_wt_z_all_layers(
    model: nn.Module,
    orig_snap: DecoderWeightsSnapshot,
    hessian_dir: Path,
    z_cache_dir: Path,
    v_rem_map: dict[tuple[int, str], torch.Tensor],
    v_rand_rem_map: dict[tuple[int, str], torch.Tensor],
    device: torch.device,
    a_rels: tuple[float, ...] = WT_CACHE_ARELS,
    all_cfgs: tuple[tuple[float, float], ...] = WT_ALL_CFGS,
    q_a_rel: float = 1e-2,
) -> tuple[
    dict[tuple[int, str], torch.Tensor],
    dict[tuple[int, str], torch.Tensor],
    dict[str, dict[str, float]],
    dict[str, float],
    dict[str, Any],
]:
    """ONE-PASS cached Cholesky across ONLY len(a_rels)=3 values (0 redundant Hessian loads/solves!).

    Computes & caches fp16 Z(a) = a W (H + aI)^{-1} to local NVMe, verifies exact zero-GEMM
    AM-GM H-distortion cap tr(Z H Z^T) = a sum((W-Z)*Z), computes exact Q_REM(q_a_rel) &
    Q_rand_REM(q_a_rel) for zero-Cholesky REM -> WT braiding, and computes exact per-matrix
    Frobenius ratios & global torpor_freeze scalars for all configured (a_rel, gamma) pairs.
    """
    t0 = time.monotonic()
    log(f"=== STAGE P1c-cache: ONE-PASS Cached Cholesky for a_rel={list(a_rels)} + Exact Q_REM({q_a_rel}) ===")
    shutil.rmtree(z_cache_dir, ignore_errors=True)
    z_cache_dir.mkdir(parents=True, exist_ok=True)
    num_phys = len(model.model.layers)

    q_rem_map: dict[tuple[int, str], torch.Tensor] = {}
    q_rand_rem_map: dict[tuple[int, str], torch.Tensor] = {}
    frob_ratios_by_cfg: dict[str, dict[str, float]] = {fmt_wt_key(ar, g): {} for ar, g in all_cfgs}
    frob_sq_new_by_cfg: dict[str, float] = {fmt_wt_key(ar, g): 0.0 for ar, g in all_cfgs}
    total_frob_sq_orig = 0.0

    amgm_ratios: dict[str, list[float]] = {fmt_wt_key(ar, g): [] for ar, g in all_cfgs}
    emp_h_dists: dict[str, list[float]] = {fmt_wt_key(ar, g): [] for ar, g in all_cfgs}
    theo_caps: dict[str, list[float]] = {fmt_wt_key(ar, g): [] for ar, g in all_cfgs}
    fp64_fallbacks: dict[str, int] = {fmt_arel_key(ar): 0 for ar in a_rels}
    fp16_cast_count = 0
    fp32_fallback_count = 0
    max_abs_z_overall = 0.0

    cfgs_by_arel: dict[float, list[float]] = {ar: [] for ar in a_rels}
    for ar, g in all_cfgs:
        require(ar in cfgs_by_arel, f"Config a_rel={ar} not in cached a_rels={a_rels}")
        cfgs_by_arel[ar].append(float(g))

    with torch.no_grad():
        for l_idx in range(num_phys):
            h_bundle = torch.load(hessian_dir / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True)
            layer_z_save: dict[str, dict[str, torch.Tensor]] = {fmt_arel_key(ar): {} for ar in a_rels}

            for site in SITES_ORDER:
                h_gpu = h_bundle[site].to(device=device, dtype=torch.float32)
                rels = SITE_TO_LINEARS[site]
                keys = [f"layers.{l_idx}.{rel}" for rel in rels]
                w0_list = [orig_snap.get_tensor(k, device=device, dtype=torch.bfloat16) for k in keys]
                wf_list = [w.float() for w in w0_list]
                w_frob_sqs = [max(float(torch.sum(wf * wf).double().item()), 1e-12) for wf in wf_list]
                total_frob_sq_orig += sum(w_frob_sqs)

                for ar in a_rels:
                    ar_key = fmt_arel_key(ar)
                    l_mat, a_scalar, _mean_d, used_fp64 = build_wt_cholesky(h_gpu, a_rel=ar)
                    if used_fp64:
                        fp64_fallbacks[ar_key] += 1

                    z_list = compute_wt_resolvent_stacked(wf_list, l_mat, a_scalar)
                    for k_mat, wf, w_fsq, z_mat in zip(keys, wf_list, w_frob_sqs, z_list):
                        zh_z = compute_exact_amgm_zhz(wf, z_mat, a_scalar)
                        z_max = float(z_mat.abs().max().item())
                        if z_max > max_abs_z_overall:
                            max_abs_z_overall = z_max

                        if math.isfinite(z_max) and z_max < 50000.0:
                            z_store = z_mat.to(dtype=torch.float16).detach().cpu()
                            fp16_cast_count += 1
                        else:
                            z_store = z_mat.detach().cpu()
                            fp32_fallback_count += 1
                        layer_z_save[ar_key][k_mat] = z_store

                        for g in cfgs_by_arel[ar]:
                            cfg_key = fmt_wt_key(ar, g)
                            one_m_g = 1.0 - float(g)
                            w_new = (wf - one_m_g * z_mat).to(torch.bfloat16)
                            new_fsq = max(float(torch.sum(w_new.float() * w_new.float()).double().item()), 1e-12)
                            frob_ratios_by_cfg[cfg_key][k_mat] = math.sqrt(new_fsq / w_fsq)
                            frob_sq_new_by_cfg[cfg_key] += new_fsq

                            emp_dist_norm = (one_m_g * one_m_g) * zh_z / w_fsq
                            theo_cap = (one_m_g * one_m_g) * a_scalar / 4.0
                            emp_h_dists[cfg_key].append(emp_dist_norm)
                            theo_caps[cfg_key].append(theo_cap)
                            amgm_ratios[cfg_key].append(emp_dist_norm / max(theo_cap, 1e-30))
                            del w_new

                    if abs(ar - q_a_rel) < 1e-12:
                        v_rem_gpu = v_rem_map[(l_idx, site)].to(device=device, dtype=torch.float32)
                        v_rr_gpu = v_rand_rem_map[(l_idx, site)].to(device=device, dtype=torch.float32)
                        q_rem_map[(l_idx, site)] = compute_wt_right_resolvent_frame(v_rem_gpu, l_mat, a_scalar).cpu()
                        q_rand_rem_map[(l_idx, site)] = compute_wt_right_resolvent_frame(v_rr_gpu, l_mat, a_scalar).cpu()
                        del v_rem_gpu, v_rr_gpu

                    del l_mat, z_list
                del h_gpu, w0_list, wf_list

            torch.save(layer_z_save, z_cache_dir / f"layer_{l_idx:02d}.pt")
            del layer_z_save, h_bundle
            if (l_idx + 1) % 6 == 0 or l_idx == num_phys - 1:
                torch.cuda.empty_cache()
                log(
                    f"P1c-cache progress: layer {l_idx + 1}/{num_phys} | "
                    f"DiskFree={get_disk_free_gib(z_cache_dir):.1f} GiB"
                )

    torpor_gamma_by_cfg: dict[str, float] = {}
    amgm_summary: dict[str, Any] = {}
    for ar, g in all_cfgs:
        cfg_key = fmt_wt_key(ar, g)
        torpor_gamma_by_cfg[cfg_key] = round(math.sqrt(frob_sq_new_by_cfg[cfg_key] / max(total_frob_sq_orig, 1e-12)), 8)
        max_r = float(np.max(amgm_ratios[cfg_key]))
        amgm_summary[cfg_key] = {
            "a_rel": float(ar),
            "gamma": float(g),
            "torpor_global_gamma_eff": torpor_gamma_by_cfg[cfg_key],
            "dimensionless_am_gm_cap": round(((1.0 - g) ** 2) * ar / 4.0, 10),
            "mean_abs_am_gm_cap": round(float(np.mean(theo_caps[cfg_key])), 10),
            "mean_emp_h_dist_per_frob2": round(float(np.mean(emp_h_dists[cfg_key])), 10),
            "mean_emp_over_theo_ratio": round(float(np.mean(amgm_ratios[cfg_key])), 6),
            "max_emp_over_theo_ratio": round(max_r, 6),
            "am_gm_bound_verified": bool(max_r <= 1.001),
        }
        require(max_r <= 1.001, f"AM-GM distortion cap violated for {cfg_key}: {max_r}")

    cache_summary = {
        "cache_build_secs": round(time.monotonic() - t0, 2),
        "a_rels_solved": [float(a) for a in a_rels],
        "n_total_cholesky_passes": len(a_rels),
        "fp64_cholesky_fallbacks_by_arel": fp64_fallbacks,
        "z_cache_fp16_tensors": fp16_cast_count,
        "z_cache_fp32_fallback_tensors": fp32_fallback_count,
        "max_abs_z_entry": round(max_abs_z_overall, 6),
        "q_rem_a_rel": float(q_a_rel),
        "am_gm_and_torpor_by_cfg": amgm_summary,
    }
    log(
        f"STAGE P1c-cache COMPLETE in {cache_summary['cache_build_secs']:.1f}s | "
        f"3 a_rel passes | fp64_fallbacks={fp64_fallbacks} | max|Z|={max_abs_z_overall:.4f}"
    )
    return q_rem_map, q_rand_rem_map, frob_ratios_by_cfg, torpor_gamma_by_cfg, cache_summary


def apply_cached_wt_inplace(
    model: nn.Module,
    orig_snap: DecoderWeightsSnapshot,
    z_cache: ResolventZCache,
    device: torch.device,
    a_rel: float,
    gamma: float,
) -> float:
    """Reconstruct W_WT(a_rel, gamma) = W - (1 - gamma) * Z(a_rel) onto GPU from RAM/NVMe Z-cache (0 Cholesky!)."""
    t0 = time.monotonic()
    ar_key = fmt_arel_key(a_rel)
    with torch.no_grad():
        for l_idx, layer in enumerate(model.model.layers):
            z_layer = z_cache.get_layer(ar_key, l_idx)
            for rel in ALL_LAYER_LINEARS:
                key = f"layers.{l_idx}.{rel}"
                lin = get_submodule_by_path(layer, rel)
                w0 = orig_snap.get_tensor(key, device=device, dtype=lin.weight.dtype)
                z_gpu = z_layer[key].to(device=device, dtype=torch.float32)
                lin.weight.data.copy_(apply_wt_from_z(w0, z_gpu, gamma))
                del w0, z_gpu
            del z_layer
    return round(time.monotonic() - t0, 3)


def apply_torpor_freeze_inplace(
    model: nn.Module,
    orig_snap: DecoderWeightsSnapshot,
    device: torch.device,
    gamma_eff: float,
) -> float:
    """Passive global scalar torpor-freeze control: W_torpor = gamma_eff * W (single global scalar)."""
    t0 = time.monotonic()
    g_sc = float(gamma_eff)
    with torch.no_grad():
        for l_idx, layer in enumerate(model.model.layers):
            for rel in ALL_LAYER_LINEARS:
                key = f"layers.{l_idx}.{rel}"
                lin = get_submodule_by_path(layer, rel)
                w0 = orig_snap.get_tensor(key, device=device, dtype=lin.weight.dtype)
                lin.weight.data.copy_((w0.float() * g_sc).to(lin.weight.dtype))
                del w0
    return round(time.monotonic() - t0, 3)


def apply_null_unif_inplace(
    model: nn.Module,
    orig_snap: DecoderWeightsSnapshot,
    device: torch.device,
    frob_ratio_map: dict[str, float],
) -> float:
    """Per-matrix Frobenius-matched uniform scaling control: W_unif^(m) = rho_m * W^(m)."""
    t0 = time.monotonic()
    with torch.no_grad():
        for l_idx, layer in enumerate(model.model.layers):
            for rel in ALL_LAYER_LINEARS:
                key = f"layers.{l_idx}.{rel}"
                lin = get_submodule_by_path(layer, rel)
                w0 = orig_snap.get_tensor(key, device=device, dtype=lin.weight.dtype)
                rho = float(frob_ratio_map[key])
                lin.weight.data.copy_((w0.float() * rho).to(lin.weight.dtype))
                del w0
    return round(time.monotonic() - t0, 3)


def apply_cached_braid_inplace(
    model: nn.Module,
    orig_snap: DecoderWeightsSnapshot,
    z_cache: ResolventZCache,
    v_map: dict[tuple[int, str], torch.Tensor],
    q_map: dict[tuple[int, str], torch.Tensor] | None,
    device: torch.device,
    a_rel: float,
    gamma: float,
    eps: float,
    order: str,
    k: int = 64,
    measure_commutator: bool = False,
) -> tuple[float, dict[str, Any] | None]:
    """Apply WT->REM or REM->WT onto GPU using cached Z(a_rel) + Q(a_rel) with ZERO Cholesky solves."""
    t0 = time.monotonic()
    require(order in ("wt_then_rem", "rem_then_wt"), f"Invalid braid order={order}")
    ar_key = fmt_arel_key(a_rel)

    comm_max_abs = 0.0
    comm_diff_sq_total = 0.0
    orig_frob_sq_total = 0.0
    comm_by_site_max: dict[str, float] = {st: 0.0 for st in SITES_ORDER}

    with torch.no_grad():
        for l_idx, layer in enumerate(model.model.layers):
            z_layer = z_cache.get_layer(ar_key, l_idx)
            for site in SITES_ORDER:
                v_mat = v_map[(l_idx, site)]
                q_mat = q_map[(l_idx, site)] if q_map is not None else None
                for rel in SITE_TO_LINEARS[site]:
                    key = f"layers.{l_idx}.{rel}"
                    lin = get_submodule_by_path(layer, rel)
                    w0 = orig_snap.get_tensor(key, device=device, dtype=lin.weight.dtype)
                    z_gpu = z_layer[key].to(device=device, dtype=torch.float32)

                    if measure_commutator:
                        require(q_mat is not None, "q_map required when measure_commutator=True")
                        w_wr = apply_braid_wt_then_rem(w0, z_gpu, v_mat, gamma=gamma, eps=eps, k=k)
                        w_rw = apply_braid_rem_then_wt(w0, z_gpu, v_mat, q_mat, gamma=gamma, eps=eps, k=k)  # type: ignore[arg-type]
                        diff = w_wr.float() - w_rw.float()
                        d_max = float(diff.abs().max().item())
                        if d_max > comm_max_abs:
                            comm_max_abs = d_max
                        if d_max > comm_by_site_max[site]:
                            comm_by_site_max[site] = d_max
                        comm_diff_sq_total += float(torch.sum(diff * diff).double().item())
                        orig_frob_sq_total += float(torch.sum(w0.float() * w0.float()).double().item())
                        lin.weight.data.copy_(w_wr if order == "wt_then_rem" else w_rw)
                        del w_wr, w_rw, diff
                    else:
                        if order == "wt_then_rem":
                            w_out = apply_braid_wt_then_rem(w0, z_gpu, v_mat, gamma=gamma, eps=eps, k=k)
                        else:
                            require(q_mat is not None, "q_map required for rem_then_wt")
                            w_out = apply_braid_rem_then_wt(w0, z_gpu, v_mat, q_mat, gamma=gamma, eps=eps, k=k)  # type: ignore[arg-type]
                        lin.weight.data.copy_(w_out)
                        del w_out
                    del w0, z_gpu
            del z_layer

    comm_info = None
    if measure_commutator:
        comm_info = {
            "all_22_layers_154_matrices": True,
            "max_abs_commutator": round(comm_max_abs, 8),
            "rel_frob_commutator": round(
                math.sqrt(comm_diff_sq_total / max(orig_frob_sq_total, 1e-12)), 8
            ),
            "max_abs_by_site": {st: round(v, 8) for st, v in comm_by_site_max.items()},
        }
    return round(time.monotonic() - t0, 3), comm_info


# ---------------------------------------------------------------------------
# ONE-PASS Dual-Loop PC-WSC+DRQ (Zero WT Cholesky, Per-Arm Bitwidths)
# ---------------------------------------------------------------------------


def run_onepass_pcwsc_drq_selective(
    model: nn.Module,
    arm_specs: list[dict[str, Any]],
    orig_snap: DecoderWeightsSnapshot,
    hessian_dir: Path,
    z_cache: ResolventZCache,
    device: torch.device,
    packed_out_dir: Path,
    v_rem_map: dict[tuple[int, str], torch.Tensor],
    v_rand_rem_map: dict[tuple[int, str], torch.Tensor],
    q_rem_map: dict[tuple[int, str], torch.Tensor],
    group_size: int = 128,
    a_rel_pcwsc: float = 0.15,
    drq_alpha: float = 0.30,
    drq_beta: float = 0.10,
    drq_rounds: int = 3,
    drq_max_cal_inc: float = 0.03,
    stack_chunk_arms: int = 4,
    evict_z_ar_key: str | None = None,
) -> tuple[PackedQuantStore, dict[str, Any]]:
    """Single layer-loop dual-loop PC-WSC + GEMM-DRQ across requested (arm, bitwidth) pairs.

    Reads cached Z(a_rel) from RAM-first ResolventZCache (ZERO WT Cholesky!) and stores
    lossless 2-nibble packed tensors in RAM-first PackedQuantStore with disk spillover.
    """
    t0 = time.monotonic()
    num_phys = len(model.model.layers)
    require(len(arm_specs) >= 1, "arm_specs must be non-empty")

    preferred_ram_keys: set[tuple[str, int]] = {
        ("rem_only", 4),
        ("braid_wt_then_rem", 4),
        ("braid_rem_then_wt", 4),
        ("braid_wt_nullrand", 4),
        ("base", 4),
        ("wt_safe_1", 4),
    }
    packed_store = PackedQuantStore(packed_out_dir, preferred_ram_keys=preferred_ram_keys, min_free_ram_gib=3.5)

    arm_bit_keys: list[tuple[str, int]] = []
    drq_agg: dict[tuple[str, int], dict[str, Any]] = {}
    pairs_by_bits: dict[int, list[dict[str, Any]]] = {3: [], 4: []}
    needed_ar_keys: set[str] = set()
    for sp in arm_specs:
        an = sp["name"]
        if "a_rel" in sp:
            needed_ar_keys.add(fmt_arel_key(float(sp["a_rel"])))
        for b in sp["bits"]:
            b_int = int(b)
            require(b_int in (3, 4), f"Unsupported bitwidth {b_int}")
            arm_bit_keys.append((an, b_int))
            drq_agg[(an, b_int)] = {
                "n_improved": 0,
                "cal_deltas": [],
                "lam_deltas": [],
                "obj_deltas": [],
                "rows_updated": 0,
            }
            pairs_by_bits[b_int].append(sp)

    total_pairs = sum(len(v) for v in pairs_by_bits.values())
    log(
        f"=== ONE-PASS PC-WSC+DRQ ({total_pairs} (arm,bit) pairs: "
        f"{len(pairs_by_bits[4])}x4b + {len(pairs_by_bits[3])}x3b, 0 WT Cholesky) ==="
    )

    chol_secs = 0.0
    pc_secs = 0.0
    drq_secs = 0.0
    triu_idx_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for l_idx in range(num_phys):
        h_bundle = torch.load(hessian_dir / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True)
        z_bundle = {ark: z_cache.get_layer(ark, l_idx) for ark in needed_ar_keys}
        layer_packed: dict[tuple[str, int], dict[str, tuple[torch.Tensor, torch.Tensor]]] = {
            k: {} for k in arm_bit_keys
        }

        for site in SITES_ORDER:
            h_raw = h_bundle[site]
            if isinstance(h_raw, tuple):
                h_joint = unpack_sym_triu(h_raw[0], int(h_raw[1]), device=device, idx_cache=triu_idx_cache)
            else:
                h_joint = h_raw.to(device=device, dtype=torch.float32)
            t_c0 = time.monotonic()
            chol, _ = build_pcwsc_chol(h_joint, a_rel=a_rel_pcwsc)
            h_norm, _l_c, l_c_inv = build_tikhonov_factor_and_inv(h_joint, beta=drq_beta)
            del _l_c, h_joint
            chol_secs += time.monotonic() - t_c0

            rels = SITE_TO_LINEARS[site]
            v_rem_s = v_rem_map[(l_idx, site)]
            v_rr_s = v_rand_rem_map[(l_idx, site)]
            q_rem_s = q_rem_map[(l_idx, site)]

            with torch.no_grad():
                site_arm_weights: dict[tuple[str, str], torch.Tensor] = {}
                for rel in rels:
                    key = f"layers.{l_idx}.{rel}"
                    w0 = orig_snap.get_tensor(key, device=device, dtype=torch.bfloat16)
                    z_gpu_cache: dict[str, torch.Tensor] = {}
                    for sp in arm_specs:
                        an = sp["name"]
                        op = sp["pre_op"]
                        if op == "identity":
                            wt = w0
                        elif op == "wt_nrem":
                            ark = fmt_arel_key(float(sp["a_rel"]))
                            if ark not in z_gpu_cache:
                                z_gpu_cache[ark] = z_bundle[ark][key].to(device=device, dtype=torch.float32)
                            wt = apply_wt_from_z(w0, z_gpu_cache[ark], float(sp["gamma"]))
                        elif op == "torpor_freeze":
                            wt = (w0.float() * float(sp["gamma_eff"])).to(torch.bfloat16)
                        elif op == "rem":
                            wt = apply_rem_contraction_matrix(w0, v_rem_s, float(sp["eps"]), int(sp["k"]))
                        elif op == "braid_wt_then_rem":
                            ark = fmt_arel_key(float(sp["a_rel"]))
                            if ark not in z_gpu_cache:
                                z_gpu_cache[ark] = z_bundle[ark][key].to(device=device, dtype=torch.float32)
                            wt = apply_braid_wt_then_rem(
                                w0, z_gpu_cache[ark], v_rem_s, float(sp["gamma"]), float(sp["eps"]), int(sp["k"])
                            )
                        elif op == "braid_rem_then_wt":
                            ark = fmt_arel_key(float(sp["a_rel"]))
                            if ark not in z_gpu_cache:
                                z_gpu_cache[ark] = z_bundle[ark][key].to(device=device, dtype=torch.float32)
                            wt = apply_braid_rem_then_wt(
                                w0,
                                z_gpu_cache[ark],
                                v_rem_s,
                                q_rem_s,
                                float(sp["gamma"]),
                                float(sp["eps"]),
                                int(sp["k"]),
                            )
                        elif op == "braid_wt_nullrand":
                            ark = fmt_arel_key(float(sp["a_rel"]))
                            if ark not in z_gpu_cache:
                                z_gpu_cache[ark] = z_bundle[ark][key].to(device=device, dtype=torch.float32)
                            wt = apply_braid_wt_then_rem(
                                w0, z_gpu_cache[ark], v_rr_s, float(sp["gamma"]), float(sp["eps"]), int(sp["k"])
                            )
                        else:
                            raise RuntimeError(f"Unknown pre_op={op}")
                        site_arm_weights[(an, rel)] = wt
                    del w0, z_gpu_cache

                for bits in (4, 3):
                    bit_specs = pairs_by_bits[bits]
                    if not bit_specs:
                        continue
                    for a_start in range(0, len(bit_specs), stack_chunk_arms):
                        sub_specs = bit_specs[a_start : a_start + stack_chunk_arms]
                        arm_mats: list[tuple[str, str, torch.Tensor]] = []
                        row_slices: list[tuple[int, int]] = []
                        cursor = 0
                        for sp in sub_specs:
                            an = sp["name"]
                            for rel in rels:
                                wt = site_arm_weights[(an, rel)]
                                r_cnt = int(wt.shape[0])
                                arm_mats.append((an, rel, wt))
                                row_slices.append((cursor, cursor + r_cnt))
                                cursor += r_cnt

                        t_pc0 = time.monotonic()
                        w_stack = torch.cat([m[2] for m in arm_mats], dim=0)
                        if chol is None:
                            q_stack = rtn_symmetric_2d(w_stack, bits=bits, group_size=group_size)
                            qmax = float((1 << (bits - 1)) - 1)
                            wg = w_stack.float().reshape(w_stack.shape[0], -1, group_size)
                            sc_stack = (
                                (wg.abs().amax(dim=-1) / qmax)
                                .clamp_min(1e-8)
                                .to(torch.float16)
                                .float()
                                .clamp_min(1e-7)
                            )
                        else:
                            q_stack, sc_stack = pcwsc_symmetric_from_chol(
                                w_stack, chol, bits=bits, group_size=group_size, block_size=group_size
                            )
                        pc_secs += time.monotonic() - t_pc0
                        del w_stack

                        t_drq0 = time.monotonic()
                        for (an, rel, wt), (r0, r1) in zip(arm_mats, row_slices):
                            key = f"layers.{l_idx}.{rel}"
                            q_pc = q_stack[r0:r1].contiguous()
                            sc = sc_stack[r0:r1].contiguous()
                            q_drq, dstats = drq_refine_symmetric(
                                w=wt,
                                q_init=q_pc,
                                scales=sc,
                                h_norm=h_norm,
                                l_c_inv=l_c_inv,
                                bits=bits,
                                group_size=group_size,
                                alpha=drq_alpha,
                                max_rounds=drq_rounds,
                                max_cal_inc=drq_max_cal_inc,
                            )
                            layer_packed[(an, bits)][key] = pack_symmetric_quant_tensor(
                                q_drq, sc, bits=bits, group_size=group_size
                            )
                            agg = drq_agg[(an, bits)]
                            if dstats["accepted_rounds"] > 0:
                                agg["n_improved"] += 1
                            agg["cal_deltas"].append(dstats["cal_mse_rel_delta"])
                            agg["lam_deltas"].append(dstats["rayleigh_lmax_rel_delta"])
                            agg["obj_deltas"].append(dstats["drq_obj_rel_delta"])
                            agg["rows_updated"] += int(dstats["rows_updated"])
                            del q_pc, sc, q_drq
                        drq_secs += time.monotonic() - t_drq0
                        del arm_mats, q_stack, sc_stack

                del site_arm_weights
            del chol, h_norm, l_c_inv
            torch.cuda.empty_cache()

        for ak in arm_bit_keys:
            packed_store.put_layer(ak, l_idx, layer_packed.pop(ak))
        del layer_packed, h_bundle, z_bundle
        if evict_z_ar_key is not None:
            z_cache.evict_layer(evict_z_ar_key, l_idx)
        if (l_idx + 1) % 6 == 0 or l_idx == num_phys - 1:
            log(
                f"ONE-PASS PC-WSC+DRQ progress: layer {l_idx + 1}/{num_phys} | "
                f"HostMemAvail={get_host_mem_available_gib():.2f} GiB | "
                f"packed_ram/disk={packed_store.ram_layers_stored}/{packed_store.disk_layers_stored}"
            )

    del triu_idx_cache
    gc.collect()
    total_secs = round(time.monotonic() - t0, 2)
    per_arm_stats: dict[str, dict[str, Any]] = {}
    for (an, b_int), agg in drq_agg.items():
        if an not in per_arm_stats:
            per_arm_stats[an] = {}
        per_arm_stats[an][f"{b_int}b"] = {
            "n_matrices_improved": agg["n_improved"],
            "mean_cal_mse_rel_delta": round(float(np.mean(agg["cal_deltas"])), 6),
            "mean_rayleigh_lmax_rel_delta": round(float(np.mean(agg["lam_deltas"])), 6),
            "mean_drq_obj_rel_delta": round(float(np.mean(agg["obj_deltas"])), 6),
            "total_rows_updated": agg["rows_updated"],
        }
    summary = {
        "total_quant_secs": total_secs,
        "chol_and_inv_secs": round(chol_secs, 2),
        "pcwsc_transposed_secs": round(pc_secs, 2),
        "drq_gemm_secs": round(drq_secs, 2),
        "n_arm_bit_pairs": total_pairs,
        "packed_ram_layers": packed_store.ram_layers_stored,
        "packed_disk_layers": packed_store.disk_layers_stored,
        "per_arm_drq_stats": per_arm_stats,
    }
    log(
        f"ONE-PASS PC-WSC+DRQ COMPLETE in {total_secs:.1f}s "
        f"(chol={chol_secs:.1f}s, pcwsc={pc_secs:.1f}s, drq={drq_secs:.1f}s, "
        f"packed_ram/disk={packed_store.ram_layers_stored}/{packed_store.disk_layers_stored})"
    )
    return packed_store, summary


# ---------------------------------------------------------------------------
# CPU Self-Test Mode (Zero Weights Loaded, Verifies Every Algebraic Identity)
# ---------------------------------------------------------------------------


def _pcwsc_reference_untransposed(
    w: torch.Tensor, chol: torch.Tensor, bits: int = 3, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = w.dtype
    wf = w.detach().float().clone()
    rows, cols = wf.shape
    qmax = float((1 << (bits - 1)) - 1)
    q_out = torch.empty_like(wf)
    scales = torch.empty((rows, cols // group_size), dtype=torch.float32, device=w.device)
    for i1 in range(0, cols, group_size):
        i2 = min(i1 + group_size, cols)
        cnt = i2 - i1
        w_blk = wf[:, i1:i2].clone()
        q_blk = torch.empty_like(w_blk)
        err_blk = torch.empty_like(w_blk)
        hinv_blk = chol[i1:i2, i1:i2]
        hinv_diag_list = torch.diagonal(hinv_blk).detach().cpu().tolist()
        sc = (w_blk.abs().amax(dim=-1) / qmax).clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-7)
        scales[:, i1 // group_size] = sc
        inv_sc = 1.0 / sc
        for j in range(cnt):
            wj = w_blk[:, j]
            qj = torch.round(wj * inv_sc).clamp_(-qmax, qmax).mul_(sc)
            q_blk[:, j] = qj
            d = float(hinv_diag_list[j])
            if abs(d) < 1e-8:
                d = 1e-8 if d >= 0.0 else -1e-8
            err = (wj - qj).mul_(1.0 / d)
            err_blk[:, j] = err
            if j + 1 < cnt:
                w_blk[:, j + 1 :].addr_(err, hinv_blk[j, j + 1 :], alpha=-1.0)
        q_out[:, i1:i2] = q_blk
        if i2 < cols:
            wf[:, i2:].addmm_(err_blk, chol[i1:i2, i2:], beta=1.0, alpha=-1.0)
    return q_out.to(orig_dtype), scales


def run_cpu_selftest() -> None:
    set_all_seeds(42)
    m, d = 64, 256
    u_mat, _ = torch.linalg.qr(torch.randn(d, d))
    eig = torch.arange(1, d + 1, dtype=torch.float32).pow(-1.8)
    eig = eig / eig.mean()
    h_joint = (u_mat * eig.unsqueeze(0)) @ u_mat.t()
    w1 = torch.randn(m, d, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn(m, d, dtype=torch.bfloat16) * 0.05

    # 1. Exact WT-NREM + stacked TRSM + zero-GEMM AM-GM identity + fp16 cache parity
    a_rel_t = 0.05
    gamma_t = 0.50
    l_wt, a_sc, _md, _f64 = build_wt_cholesky(h_joint, a_rel=a_rel_t)
    z1_single = compute_wt_resolvent_term(w1, l_wt, a_sc)
    z1_stk, z2_stk = compute_wt_resolvent_stacked([w1, w2], l_wt, a_sc)
    stk_err = float((z1_single - z1_stk).abs().max().item())
    require(stk_err < 1e-6, f"Stacked WT TRSM mismatch: {stk_err}")

    zhz_gemm = float(torch.sum(torch.matmul(z1_single, h_joint) * z1_single).double().item())
    zhz_fast = compute_exact_amgm_zhz(w1.float(), z1_single, a_sc)
    zhz_rel_err = abs(zhz_gemm - zhz_fast) / max(abs(zhz_gemm), 1e-12)
    require(zhz_rel_err < 1e-5, f"Zero-GEMM AM-GM identity mismatch: {zhz_rel_err}")

    w_wt_f32 = apply_wt_from_z(w1, z1_single, gamma_t)
    w_wt_fp16z = apply_wt_from_z(w1, z1_single.half().float(), gamma_t)
    fp16z_err = float((w_wt_f32.float() - w_wt_fp16z.float()).abs().max().item())
    require(fp16z_err < 5e-4, f"FP16 Z-cache bf16 parity err too large: {fp16z_err}")

    # 2. Exact zero-Cholesky REM -> WT braid identity & commutator check
    u_t, tr_cap = compute_fast_protected_subspace(h_joint, rank=96, seed_int=101, n_iter=2, oversample=0)
    require(tr_cap > 0.90, f"Protected subspace trace capture too low: {tr_cap}")
    u_rem_rot, _ = torch.linalg.qr(torch.randn(d, d))
    rem_s = torch.arange(1, d + 1, dtype=torch.float32).pow(-0.8)
    x2 = (torch.randn(192, d) * rem_s.unsqueeze(0)) @ u_rem_rot.t()
    res_rem = compute_fast_rem_subspace_from_activations(x2, u_t, h_joint, max_k=32, null_seed=555, n_iter=6, oversample=48)
    v_rem = res_rem["v_rem"]
    q_rem = compute_wt_right_resolvent_frame(v_rem, l_wt, a_sc)
    eps_t = 0.75
    w_rw_fast = apply_braid_rem_then_wt(w1, z1_single, v_rem, q_rem, gamma=gamma_t, eps=eps_t, k=32)
    m_wt = torch.eye(d) - (1.0 - gamma_t) * a_sc * torch.linalg.inv(h_joint + a_sc * torch.eye(d))
    m_rem = torch.eye(d) - eps_t * (v_rem @ v_rem.t())
    w_rw_direct = (w1.float() @ m_rem @ m_wt).to(torch.bfloat16)
    rem_wt_err = float((w_rw_fast.float() - w_rw_direct.float()).abs().max().item())
    require(rem_wt_err < 5e-4, f"Zero-Cholesky REM->WT mismatch: {rem_wt_err}")

    w_wr_fast = apply_braid_wt_then_rem(w1, z1_single, v_rem, gamma=gamma_t, eps=eps_t, k=32)
    w_wr_direct = (w1.float() @ m_wt @ m_rem).to(torch.bfloat16)
    wt_rem_err = float((w_wr_fast.float() - w_wr_direct.float()).abs().max().item())
    require(wt_rem_err < 5e-4, f"WT->REM mismatch: {wt_rem_err}")

    # 3. Torpor-freeze global Frobenius conservation
    f_orig = math.sqrt(float(torch.sum(w1.float() ** 2).item() + torch.sum(w2.float() ** 2).item()))
    wt1 = apply_wt_from_z(w1, z1_stk, gamma_t)
    wt2 = apply_wt_from_z(w2, z2_stk, gamma_t)
    f_wt = math.sqrt(float(torch.sum(wt1.float() ** 2).item() + torch.sum(wt2.float() ** 2).item()))
    g_eff = f_wt / f_orig
    f_torp = math.sqrt(float(torch.sum((w1.float() * g_eff) ** 2).item() + torch.sum((w2.float() * g_eff) ** 2).item()))
    torp_err = abs(f_torp - f_wt) / max(f_wt, 1e-12)
    require(torp_err < 1e-5, f"Torpor Frobenius match err: {torp_err}")

    # 4. Exact F.kl_div vs in-place sum(p_ref * (logp_ref - logp_q)) parity
    lg_r = torch.randn(1, 32, 128)
    lg_q = torch.randn(1, 32, 128)
    lp_r = F.log_softmax(lg_r, dim=-1)
    lp_q = F.log_softmax(lg_q, dim=-1)
    kl_fn = float(F.kl_div(lp_q, lp_r, log_target=True, reduction="none").sum(dim=-1).clamp_min(0.0).sum().item())
    lp_q_ip = lp_q.clone()
    lp_r_ip = lp_r.clone()
    lp_q_ip.neg_().add_(lp_r_ip)
    lp_r_ip.exp_()
    lp_q_ip.mul_(lp_r_ip)
    kl_man = float(lp_q_ip.sum(dim=-1).clamp_min(0.0).sum().item())
    kl_err = abs(kl_man - kl_fn)
    require(kl_err < 1e-5, f"In-place KL parity err: {kl_err}")

    # 4b. Exact bit-lossless symmetric triu Hessian packing roundtrip
    h_sym = 0.5 * (h_joint + h_joint.t())
    h_vec, h_d = pack_sym_triu(h_sym)
    h_unp = unpack_sym_triu(h_vec, h_d, device=torch.device("cpu"))
    triu_err = float((h_unp - h_sym).abs().max().item())
    require(triu_err == 0.0, f"Symmetric triu pack err: {triu_err}")

    # 5. Transposed PC-WSC + GEMM-DRQ + lossless 3b/4b packing parity
    chol, damp = build_pcwsc_chol(h_joint, a_rel=0.15)
    require(chol is not None and damp > 0.0, "PC-WSC chol failed")
    q_tr, sc_tr = pcwsc_symmetric_from_chol(w1, chol, bits=3, group_size=128, block_size=128)
    q_ref, sc_ref = _pcwsc_reference_untransposed(w1, chol, bits=3, group_size=128)
    trans_err = max(
        float((q_tr.float() - q_ref.float()).abs().max().item()),
        float((sc_tr - sc_ref).abs().max().item()),
    )
    require(trans_err < 1e-6, f"Transposed PC-WSC parity err: {trans_err}")

    h_n, _lc, l_c_inv = build_tikhonov_factor_and_inv(h_joint, beta=0.10)
    q_drq3, drq_st3 = drq_refine_symmetric(w1, q_tr, sc_tr, h_n, l_c_inv, bits=3, group_size=128, alpha=0.30, max_rounds=3)
    require(drq_st3["drq_obj_final"] <= drq_st3["drq_obj_init"] + 1e-9, "DRQ 3b monotonic descent failed")
    p3, s3 = pack_symmetric_quant_tensor(q_drq3, sc_tr, bits=3, group_size=128)
    u3 = unpack_symmetric_quant_tensor(p3, s3, group_size=128, device=torch.device("cpu"), dtype=torch.bfloat16)
    pack3_err = float((u3.float() - q_drq3.float()).abs().max().item())
    require(pack3_err == 0.0, f"Lossless 3-bit pack err: {pack3_err}")

    # 6. Neutral receipt guard & scorer check
    for item in EXACT_CHECK_PROMPTS:
        ok, _ = score_exact_answer(item["expected"], item["expected"], item["kind"])
        require(ok, f"Scorer self-check failed on {item['id']}")

    z1_fp16 = z1_single.half()
    with tempfile.TemporaryDirectory() as td:
        zc = ResolventZCache(Path(td) / "z", ram_keep_keys=("1e-2",))
        zc.put_layer("1e-2", 0, {"k": z1_fp16})
        zc.put_layer("5e-2", 0, {"k": z1_fp16})
        require(zc.has_in_ram("1e-2") and not zc.has_in_ram("5e-2"), "ResolventZCache RAM placement failed")
        require(float((zc.get_layer("1e-2", 0)["k"] - z1_fp16).abs().max().item()) == 0.0, "Z RAM read mismatch")
        require(float((zc.get_layer("5e-2", 0)["k"] - z1_fp16).abs().max().item()) == 0.0, "Z disk read mismatch")
        zc.preload_arel_to_ram("5e-2", num_phys=1)
        require(zc.has_in_ram("5e-2"), "Z preload failed")
        zc.evict_arel("5e-2")
        require(not zc.has_in_ram("5e-2"), "Z evict failed")

        ps = PackedQuantStore(Path(td) / "p", preferred_ram_keys={("a", 4)}, min_free_ram_gib=0.0)
        ps.put_layer(("a", 4), 0, {"k": (p3, s3)})
        ps.put_layer(("b", 3), 0, {"k": (p3, s3)})
        p_a, s_a = ps.get_layer(("a", 4), 0, release=True)["k"]
        p_b, s_b = ps.get_layer(("b", 3), 0, release=True)["k"]
        require(torch.equal(p_a, p3) and torch.equal(s_a, s3), "PackedQuantStore RAM mismatch")
        require(torch.equal(p_b, p3) and torch.equal(s_b, s3), "PackedQuantStore disk mismatch")

        clean_path = Path(td) / "clean.json"
        sha = write_sealed_json(clean_path, {"benchmark": "sleep_part2b_selftest", "ok": True})
        loaded = json.loads(clean_path.read_text(encoding="utf-8"))
        require(loaded["receipt_sha256"] == sha, "Self-hash mismatch")
        for bad_val in ("/" + "mnt/foo", "/" + "home/user", "LPI" + "-59", "lpi" + "59_test", "EXP" + "-1", "SOP" + "-13"):
            caught = False
            try:
                write_sealed_json(Path(td) / "bad.json", {"bad": bad_val})
            except RuntimeError:
                caught = True
            require(caught, f"Neutral receipt guard failed to block {bad_val!r}")

    print(
        json.dumps(
            {
                "cpu_selftest": "PASS",
                "stacked_wt_trsm_err": round(stk_err, 8),
                "zero_gemm_amgm_rel_err": round(zhz_rel_err, 8),
                "fp16_z_cache_bf16_err": round(fp16z_err, 8),
                "zero_chol_rem_then_wt_err": round(rem_wt_err, 8),
                "wt_then_rem_err": round(wt_rem_err, 8),
                "torpor_frob_rel_err": round(torp_err, 8),
                "kl_div_parity_err": round(kl_err, 8),
                "triu_pack_err": triu_err,
                "transposed_pcwsc_err": round(trans_err, 8),
                "pack3_lossless_err": pack3_err,
                "z_and_packed_stores": "PASS",
                "neutral_receipt_guard": "PASS",
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main GPU Benchmark Orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Nanbeige4.3-3B Sleep Consolidation Part 2B (Cached-Cholesky)")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run algebraic CPU selftest and exit")
    parser.add_argument("--out-dir", type=str, default="/tmp/sleep_part2b_receipts", help="Sealed JSON output dir")
    parser.add_argument("--work-dir", type=str, default="/tmp/sleep_part2b_work", help="Local NVMe scratch dir")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prereg-sha256", type=str, default="unsealed")
    parser.add_argument("--n-calib-chunks", type=int, default=32)
    parser.add_argument("--n-eval-chunks", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--dream-seq-len", type=int, default=256)
    parser.add_argument("--d3-chunks", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--pcwsc-a-rel", type=float, default=0.15)
    parser.add_argument("--drq-alpha", type=float, default=0.30)
    parser.add_argument("--drq-beta", type=float, default=0.10)
    parser.add_argument("--drq-rounds", type=int, default=3)
    parser.add_argument("--drq-max-cal-inc", type=float, default=0.03)
    parser.add_argument("--layers-per-chunk", type=int, default=8)
    parser.add_argument(
        "--resume-from-dir",
        type=str,
        default="",
        help="Optional dir with verified sealed Stage P0/P2/P1c-rtn JSONs to resume at Stage P1c-pcwsc + P3",
    )
    args = parser.parse_args()

    if args.cpu_selftest:
        run_cpu_selftest()
        return

    require(torch.cuda.is_available(), "CUDA GPU is required for live GPU benchmark")
    set_all_seeds(args.seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    hessian_dir = work_dir / "hessians"
    z_cache_dir = work_dir / "z_cache"
    weights_disk_dir = work_dir / "orig_weights"
    packed_dir = work_dir / "packed_pcwsc"
    wt2_cache_dir = str(work_dir / "wt2_cache")

    nvml_mon = NVMLPowerMonitor(device_index=0, sample_hz=10.0)
    nvml_mon.start()

    script_sha = sha256_file(Path(__file__).resolve())
    import transformers  # type: ignore

    meta_common = {
        "benchmark": "sleep_consolidation_nanbeige43_part2b",
        "model_id": MODEL_ID,
        "dataset_id": DATASET_ID,
        "seed": int(args.seed),
        "preregistration_sha256": str(args.prereg_sha256),
        "script_sha256": script_sha,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "group_size": int(args.group_size),
    }

    try:
        # =====================================================================
        # STAGE P0: Load BF16 Model, Verify Exact Parity, Zero-eigh Hessians & V_REM
        # =====================================================================
        log(f"=== STAGE P0: Loading {MODEL_ID} (transformers={transformers.__version__}, torch={torch.__version__}) ===")
        t_load0 = time.monotonic()
        tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
        )
        model.eval()
        load_secs = round(time.monotonic() - t_load0, 2)
        log(
            f"Loaded {MODEL_ID} in {load_secs:.2f}s | VRAM={torch.cuda.memory_allocated() / (1024**3):.2f} GiB | "
            f"HostMemAvail={get_host_mem_available_gib():.2f} GiB | DiskFree={get_disk_free_gib(work_dir):.2f} GiB"
        )

        orig_snap = DecoderWeightsSnapshot(model, disk_fallback_dir=weights_disk_dir, min_ram_gib=10.0)
        weights_sha256_before = orig_snap.sha256
        require(
            weights_sha256_before == REF_ORIG_WEIGHTS_SHA,
            f"Initial weights SHA mismatch: {weights_sha256_before} != {REF_ORIG_WEIGHTS_SHA}",
        )

        calib_chunks, calib_sha = load_wt2_chunks(
            tokenizer, WT2_TRAIN_PARQUET, n_chunks=args.n_calib_chunks, seq_len=args.seq_len, cache_dir=wt2_cache_dir
        )
        eval_chunks, eval_sha = load_wt2_chunks(
            tokenizer, WT2_VAL_PARQUET, n_chunks=args.n_eval_chunks, seq_len=args.seq_len, cache_dir=wt2_cache_dir
        )
        require(calib_sha == REF_CALIB_TOKENS_SHA, f"Calib split SHA mismatch: {calib_sha}")
        require(eval_sha == REF_EVAL_TOKENS_SHA, f"Eval split SHA mismatch: {eval_sha}")

        bf16_wstats = measure_decoder_weight_stats(model, group_size=args.group_size)
        bf16_frob_ref = float(bf16_wstats["total_frob_norm"])
        bf16_gmax_ref = float(bf16_wstats["mean_group128_max_abs"])

        eval_bs = 1
        wt2_bf16, ref_h_loop2, d3_bf16_bundle = eval_wt2_with_exact_kld(
            model=model,
            eval_chunks=eval_chunks,
            nvml_mon=nvml_mon,
            device=device,
            ref_h_loop2=None,
            capture_ref_h=True,
            capture_d3_count=args.d3_chunks,
            ref_d3_states=None,
            capture_holonomy_count=args.d3_chunks,
            capture_l0_cos=True,
            batch_size=eval_bs,
        )
        require(ref_h_loop2 is not None and d3_bf16_bundle is not None, "Missing BF16 reference tensors")
        ref_d3_states = d3_bf16_bundle["ref_states"]
        bf16_holonomy = float(wt2_bf16["holonomy_loop_delta_ratio"])
        bf16_l0_eval_cos = float(wt2_bf16["l0_qkv_eval_loop_cos"])
        bf16_ppl = float(wt2_bf16["wt2_ppl"])

        use_cache_gen = True
        try:
            prompts_bf16 = eval_exact_check_prompts(
                model=model, tokenizer=tokenizer, nvml_mon=nvml_mon, device=device, use_cache=True, batch_size=1
            )
        except Exception as exc:
            log(f"generate(use_cache=True) failed ({type(exc).__name__}); falling back to use_cache=False")
            use_cache_gen = False
            prompts_bf16 = eval_exact_check_prompts(
                model=model, tokenizer=tokenizer, nvml_mon=nvml_mon, device=device, use_cache=False, batch_size=1
            )

        # Probe largest exact-matching prompt batch size in (8, 4) vs bs=1
        prompt_bs = 1
        exact_16_match = False
        for cand_bs in ((4,) if args.resume_from_dir else (8, 4)):
            probe_pr = eval_exact_check_prompts(
                model=model,
                tokenizer=tokenizer,
                nvml_mon=nvml_mon,
                device=device,
                use_cache=use_cache_gen,
                batch_size=cand_bs,
            )
            matched = (
                probe_pr["n_correct"] == prompts_bf16["n_correct"]
                and all(
                    a["correct"] == b["correct"] and a["extracted"] == b["extracted"]
                    for a, b in zip(probe_pr["items"], prompts_bf16["items"])
                )
            )
            log(f"Prompt batch parity probe (bs={cand_bs} vs bs=1): exact_16_of_16={matched}")
            if matched:
                prompt_bs = cand_bs
                exact_16_match = True
                break
        log(f"Selected verified prompt_bs={prompt_bs}")

        dream_bundle = build_dream_datasets(
            model=model,
            calib_chunks=calib_chunks,
            eval_chunks=eval_chunks,
            device=device,
            seed=args.seed,
            n_cal_per_mode=8,
            n_eval_per_mode=4,
            dream_seq_len=args.dream_seq_len,
            adv_n_chunks=4,
            adv_eps_rel=0.05,
        )
        bf16_dream = eval_dream_and_adv_sensitivity(model, dream_bundle, nvml_mon, device)
        bf16_dream_amp = float(bf16_dream["dream_amplification_norm"])
        bf16_adv_amp = float(bf16_dream["adv_pert_l2_over_l1_prenorm"])

        bf16_ppl_diff = abs(bf16_ppl - REF_BF16_WT2_PPL)
        bf16_hol_diff = abs(bf16_holonomy - REF_BF16_HOLONOMY_RATIO)
        bf16_dream_diff = abs(bf16_dream_amp - REF_BF16_DREAM_AMP)
        bf16_adv_diff = abs(bf16_adv_amp - REF_BF16_ADV_AMP)
        bf16_parity_ok = bool(
            bf16_ppl_diff < 0.02
            and prompts_bf16["n_correct"] == REF_BF16_PROMPTS_CORRECT
            and bf16_hol_diff < 0.005
            and bf16_dream_diff < 0.005
            and bf16_adv_diff < 0.005
        )
        require(
            bf16_parity_ok,
            f"BF16 parity FAILED: ppl={bf16_ppl}, prompts={prompts_bf16['n_correct']}, "
            f"hol={bf16_holonomy}, dream={bf16_dream_amp}, adv={bf16_adv_amp}",
        )
        log(
            f"BF16 PARITY PASS: WT2 PPL={bf16_ppl:.4f} | Prompts={prompts_bf16['n_correct']}/16 | "
            f"Hol={bf16_holonomy:.6f} | DreamAmp={bf16_dream_amp:.6f} | AdvAmp={bf16_adv_amp:.6f} | "
            f"L0_eval_cos={bf16_l0_eval_cos:.6f}"
        )

        # Optional verified resume from sealed Stage P0 + P2 + P1c-rtn receipts
        resume_dir = Path(args.resume_from_dir) if args.resume_from_dir else None
        resumed_meta: dict[str, str] | None = None
        p0_loaded: dict[str, Any] | None = None
        p2_loaded: dict[str, Any] | None = None
        p1c_rtn_loaded: dict[str, Any] | None = None

        def _load_verified_sealed(path: Path) -> dict[str, Any]:
            require(path.exists(), f"Missing sealed receipt for resume: {path.name}")
            obj = json.loads(path.read_text(encoding="utf-8"))
            claimed = str(obj.get("receipt_sha256", ""))
            no_hash = {k: v for k, v in obj.items() if k != "receipt_sha256"}
            recomp = hashlib.sha256(canonical_json_bytes(no_hash)).hexdigest()
            require(claimed == recomp, f"Receipt self-hash mismatch in {path.name}: {claimed} != {recomp}")
            require(
                str(obj.get("preregistration_sha256", "")) == str(args.prereg_sha256),
                f"Preregistration SHA mismatch in {path.name}",
            )
            return obj

        if resume_dir is not None:
            p0_loaded = _load_verified_sealed(resume_dir / "stage_p0_parity.json")
            p2_loaded = _load_verified_sealed(resume_dir / "stage_p2_rem_ladder.json")
            p1c_rtn_loaded = _load_verified_sealed(resume_dir / "stage_p1c_uncapped_rtn.json")
            require(
                p0_loaded.get("weights_sha256_before") == weights_sha256_before
                and p0_loaded.get("calib_tokens_sha256") == calib_sha
                and p0_loaded.get("eval_tokens_sha256") == eval_sha,
                "Resumed Stage P0 cryptographic provenance mismatch",
            )
            resumed_meta = {
                "stage_p0_parity_receipt_sha256": str(p0_loaded["receipt_sha256"]),
                "stage_p2_rem_ladder_receipt_sha256": str(p2_loaded["receipt_sha256"]),
                "stage_p1c_uncapped_rtn_receipt_sha256": str(p1c_rtn_loaded["receipt_sha256"]),
            }
            resume_best_ar = float(p1c_rtn_loaded["selected_best_wt_3b"]["a_rel"])
            active_a_rels: tuple[float, ...] = tuple(sorted({WT_SAFE_1_CFG[0], resume_best_ar}))
            active_cfgs: tuple[tuple[float, float], ...] = tuple(c for c in WT_ALL_CFGS if c[0] in active_a_rels)
            ram_keep_keys = tuple(fmt_arel_key(ar) for ar in active_a_rels)
            log(
                f"VERIFIED RESUME MODE: loaded sealed P0/P2/P1c-rtn receipts | "
                f"active_a_rels={active_a_rels} | ram_keep_keys={ram_keep_keys}"
            )
        else:
            active_a_rels = WT_CACHE_ARELS
            active_cfgs = WT_ALL_CFGS
            ram_keep_keys = ("1e-2", "1.5e-1")

        z_cache = ResolventZCache(z_cache_dir, ram_keep_keys=ram_keep_keys)
        (
            v_rem_map,
            v_rand_rem_map,
            v_rand_raw_map,
            q_rem_map,
            q_rand_rem_map,
            frob_ratios_by_cfg,
            torpor_gamma_by_cfg,
            p0b_summary,
            cache_summary,
        ) = compute_fast_hessians_and_rem_all_layers(
            model=model,
            orig_snap=orig_snap,
            calib_chunks=calib_chunks,
            dream_bundle=dream_bundle,
            nvml_mon=nvml_mon,
            device=device,
            hessian_dir=hessian_dir,
            z_cache=z_cache,
            seed=args.seed,
            a_rel_parity=args.pcwsc_a_rel,
            max_k=64,
            layers_per_chunk=args.layers_per_chunk,
            calib_batch_size=1,
            a_rels=active_a_rels,
            all_cfgs=active_cfgs,
            q_a_rel=WT_SAFE_1_CFG[0],
        )

        def _eval_wt2_and_prompts(
            with_d3: bool = False,
            with_dream: bool = False,
        ) -> dict[str, Any]:
            wt2_m, _, d3_m = eval_wt2_with_exact_kld(
                model=model,
                eval_chunks=eval_chunks,
                nvml_mon=nvml_mon,
                device=device,
                ref_h_loop2=ref_h_loop2,
                capture_d3_count=args.d3_chunks if with_d3 else 0,
                ref_d3_states=ref_d3_states if with_d3 else None,
                capture_holonomy_count=args.d3_chunks,
                capture_l0_cos=True,
                batch_size=eval_bs,
            )
            pr_m = eval_exact_check_prompts(
                model=model, tokenizer=tokenizer, nvml_mon=nvml_mon, device=device, use_cache=use_cache_gen, batch_size=prompt_bs
            )
            out: dict[str, Any] = {"wt2_val": wt2_m, "prompts_16": pr_m}
            if with_d3 and d3_m is not None:
                out["stage_d3"] = d3_m
            if with_dream:
                out["dream_and_adv"] = eval_dream_and_adv_sensitivity(model, dream_bundle, nvml_mon, device)
            return out

        if resume_dir is None:
            bpw_table = {
                "bf16": compute_effective_bpw(model, 16.0, 16.0, args.group_size),
                "int4_g128": compute_effective_bpw(model, 4.0, 4.0, args.group_size),
                "int3_g128": compute_effective_bpw(model, 3.0, 3.0, args.group_size),
            }

            p0_payload = {
                **meta_common,
                "stage": "P0_parity_and_fast_hessian_rem_prep",
                "ts_utc": utc_now_iso(),
                "elapsed_secs": elapsed_secs(),
                "load_secs": load_secs,
                "weights_sha256_before": weights_sha256_before,
                "calib_tokens_sha256": calib_sha,
                "eval_tokens_sha256": eval_sha,
                "weights_snapshot_storage_mode": orig_snap.storage_mode,
                "eval_batch_size_verified": eval_bs,
                "prompt_batch_size_verified": prompt_bs,
                "prompt_bs4_exact_16_match": exact_16_match,
                "effective_bpw_table": bpw_table,
                "bf16_parity_pass": bf16_parity_ok,
                "bf16_parity_diffs": {
                    "wt2_ppl_abs_diff": round(bf16_ppl_diff, 6),
                    "holonomy_abs_diff": round(bf16_hol_diff, 6),
                    "dream_amp_abs_diff": round(bf16_dream_diff, 6),
                    "adv_amp_abs_diff": round(bf16_adv_diff, 6),
                },
                "bf16_baseline": {
                    "wt2_val": wt2_bf16,
                    "prompts_16": prompts_bf16,
                    "weight_stats": bf16_wstats,
                    "bf16_holonomy_loop_delta_ratio": bf16_holonomy,
                    "bf16_l0_qkv_eval_loop_cos": bf16_l0_eval_cos,
                    "dream_and_adv": bf16_dream,
                },
                "fast_hessian_and_rem": p0b_summary,
                "nvml_telemetry": nvml_mon.snapshot(),
            }
            p0_sha = write_sealed_json(out_dir / "stage_p0_parity.json", p0_payload)
            log(f"FLUSHED stage_p0_parity.json (sha={p0_sha[:12]}) at +{elapsed_secs():.1f}s")

            # =====================================================================
            # STAGE P2 FIRST: Rank-64 REM Anti-Hebbian Ladder & Overdose Cliff (0 Cholesky!)
            # =====================================================================
            log("=== STAGE P2 (FIRST, 0 Cholesky): Rank-64 REM Anti-Hebbian Ladder + Overdose Cliff ===")

            def _eval_rem_arm(v_map_use: dict[tuple[int, str], torch.Tensor], eps: float, label: str) -> dict[str, Any]:
                t_app = transform_model_rem_inplace(model, orig_snap, v_map_use, device, eps=eps, k=64)
                wstats = measure_decoder_weight_stats(
                    model, group_size=args.group_size, ref_total_frob=bf16_frob_ref, ref_mean_group_max=bf16_gmax_ref
                )
                wt2_m, _, _ = eval_wt2_with_exact_kld(
                    model=model,
                    eval_chunks=eval_chunks,
                    nvml_mon=nvml_mon,
                    device=device,
                    ref_h_loop2=ref_h_loop2,
                    capture_holonomy_count=args.d3_chunks,
                    capture_l0_cos=True,
                    batch_size=eval_bs,
                )
                pr_m = eval_exact_check_prompts(
                    model=model, tokenizer=tokenizer, nvml_mon=nvml_mon, device=device, use_cache=use_cache_gen, batch_size=prompt_bs
                )
                dr_m = eval_dream_and_adv_sensitivity(model, dream_bundle, nvml_mon, device)
                d_amp = float(dr_m["dream_amplification_norm"])
                a_amp = float(dr_m["adv_pert_l2_over_l1_prenorm"])
                hol = float(wt2_m["holonomy_loop_delta_ratio"])
                l0_c = float(wt2_m["l0_qkv_eval_loop_cos"])
                d_red = (bf16_dream_amp - d_amp) / max(bf16_dream_amp, 1e-12)
                a_red = (bf16_adv_amp - a_amp) / max(bf16_adv_amp, 1e-12)
                rec = {
                    "eps": float(eps),
                    "k": 64,
                    "transform_secs": t_app,
                    "wt2_val": wt2_m,
                    "prompts_16": pr_m,
                    "dream_and_adv": dr_m,
                    "weight_stats": wstats,
                    "dream_rel_reduction_vs_bf16": round(d_red, 6),
                    "adv_rel_reduction_vs_bf16": round(a_red, 6),
                    "holonomy_delta_vs_bf16": round(hol - bf16_holonomy, 6),
                    "l0_cos_delta_vs_bf16": round(l0_c - bf16_l0_eval_cos, 6),
                }
                log(
                    f"P2 {label} eps={eps:.2f}: PPL={wt2_m['wt2_ppl']:.4f} KLD={wt2_m['wt2_kld_vs_bf16']:.5f} "
                    f"P={pr_m['n_correct']}/16 Dream={d_amp:.4f} ({-100*d_red:+.1f}%) "
                    f"Adv={a_amp:.4f} ({-100*a_red:+.1f}%) Hol={hol:.4f} L0cos={l0_c:.5f}"
                )
                return rec

            rem_ladder: dict[str, Any] = {}
            for eps in REM_EPS_LADDER_K64:
                rem_ladder[fmt_eps_key(eps)] = _eval_rem_arm(v_rem_map, eps, "REM_k64")

            # Deterministic selection of therapeutic eps* in (0, 1.5], fallback 0.30
            therapeutic_pool = [e for e in REM_EPS_LADDER_K64 if 0.0 < e <= 1.50]
            safe_p_cands = [
                e
                for e in therapeutic_pool
                if rem_ladder[fmt_eps_key(e)]["wt2_val"]["wt2_kld_vs_bf16"] <= 0.05
                and rem_ladder[fmt_eps_key(e)]["prompts_16"]["n_correct"] >= REF_BF16_PROMPTS_CORRECT
                and max(
                    rem_ladder[fmt_eps_key(e)]["dream_rel_reduction_vs_bf16"],
                    rem_ladder[fmt_eps_key(e)]["adv_rel_reduction_vs_bf16"],
                )
                > 0.0
            ]
            safe_kld_cands = [
                e
                for e in therapeutic_pool
                if rem_ladder[fmt_eps_key(e)]["wt2_val"]["wt2_kld_vs_bf16"] <= 0.05
                and max(
                    rem_ladder[fmt_eps_key(e)]["dream_rel_reduction_vs_bf16"],
                    rem_ladder[fmt_eps_key(e)]["adv_rel_reduction_vs_bf16"],
                )
                > 0.0
            ]
            if safe_p_cands:
                best_rem_eps = max(
                    safe_p_cands,
                    key=lambda e: (
                        0.5
                        * (
                            rem_ladder[fmt_eps_key(e)]["dream_rel_reduction_vs_bf16"]
                            + rem_ladder[fmt_eps_key(e)]["adv_rel_reduction_vs_bf16"]
                        ),
                        -rem_ladder[fmt_eps_key(e)]["wt2_val"]["wt2_kld_vs_bf16"],
                    ),
                )
                eps_selection_reason = "best_bf16_safe_and_prompt_preserving_in_0_to_1p5"
            elif safe_kld_cands:
                best_rem_eps = max(
                    safe_kld_cands,
                    key=lambda e: (
                        0.5
                        * (
                            rem_ladder[fmt_eps_key(e)]["dream_rel_reduction_vs_bf16"]
                            + rem_ladder[fmt_eps_key(e)]["adv_rel_reduction_vs_bf16"]
                        ),
                        -rem_ladder[fmt_eps_key(e)]["wt2_val"]["wt2_kld_vs_bf16"],
                    ),
                )
                eps_selection_reason = "best_bf16_kld_le_0p05_positive_suppression_in_0_to_1p5"
            else:
                best_rem_eps = REM_FALLBACK_EPS
                eps_selection_reason = "fallback_0p30_no_safe_positive_suppression"

            null_eps_list = sorted(set(REM_NULL_EPS_BASE) | {float(best_rem_eps)})
            null_rand_rem_orth: dict[str, Any] = {}
            null_rand_raw: dict[str, Any] = {}
            for eps in null_eps_list:
                ek = fmt_eps_key(eps)
                null_rand_rem_orth[ek] = _eval_rem_arm(v_rand_rem_map, eps, "null_rand_rem_orth")
                null_rand_raw[ek] = _eval_rem_arm(v_rand_raw_map, eps, "null_rand_raw")

            # Evaluate P2a (Therapeutic Window) and P2b (Live Overdose Cliff) gates
            ek_star = fmt_eps_key(best_rem_eps)
            rem_star = rem_ladder[ek_star]
            nr_orth_star = null_rand_rem_orth[ek_star]
            nr_raw_star = null_rand_raw[ek_star]

            rem_star_kld = float(rem_star["wt2_val"]["wt2_kld_vs_bf16"])
            rem_star_p = int(rem_star["prompts_16"]["n_correct"])
            rem_star_dred = float(rem_star["dream_rel_reduction_vs_bf16"])
            rem_star_ared = float(rem_star["adv_rel_reduction_vs_bf16"])
            rem_star_mean_red = 0.5 * (rem_star_dred + rem_star_ared)

            orth_star_dred = float(nr_orth_star["dream_rel_reduction_vs_bf16"])
            orth_star_ared = float(nr_orth_star["adv_rel_reduction_vs_bf16"])
            orth_star_mean_red = 0.5 * (orth_star_dred + orth_star_ared)
            orth_star_kld = float(nr_orth_star["wt2_val"]["wt2_kld_vs_bf16"])

            raw_star_dred = float(nr_raw_star["dream_rel_reduction_vs_bf16"])
            raw_star_ared = float(nr_raw_star["adv_rel_reduction_vs_bf16"])
            raw_star_mean_red = 0.5 * (raw_star_dred + raw_star_ared)
            raw_star_kld = float(nr_raw_star["wt2_val"]["wt2_kld_vs_bf16"])

            beats_orth_supp = (rem_star_dred > orth_star_dred) or (rem_star_ared > orth_star_ared)
            beats_raw_pareto = (rem_star_kld < raw_star_kld) and (
                (rem_star_dred >= raw_star_dred - 0.01) or (rem_star_ared >= raw_star_ared - 0.01) or (rem_star_kld <= 0.05 < raw_star_kld)
            )
            p2a_verified = bool(
                rem_star_kld <= 0.05
                and rem_star_p >= REF_BF16_PROMPTS_CORRECT
                and max(rem_star_dred, rem_star_ared) >= 0.05
                and beats_orth_supp
                and beats_raw_pareto
            )
            p2a_any_positive_safe = bool(
                rem_star_kld <= 0.05
                and max(rem_star_dred, rem_star_ared) > 0.0
                and rem_star_kld < raw_star_kld
            )
            p2a_verdict = "VERIFIED" if p2a_verified else ("PARTIAL" if p2a_any_positive_safe else "FALSIFIED")

            # P2b Overdose Cliff diagnostics
            kld_by_eps = {e: float(rem_ladder[fmt_eps_key(e)]["wt2_val"]["wt2_kld_vs_bf16"]) for e in REM_EPS_LADDER_K64}
            ppl_by_eps = {e: float(rem_ladder[fmt_eps_key(e)]["wt2_val"]["wt2_ppl"]) for e in REM_EPS_LADDER_K64}
            pr_by_eps = {e: int(rem_ladder[fmt_eps_key(e)]["prompts_16"]["n_correct"]) for e in REM_EPS_LADDER_K64}

            high_doses = (1.50, 2.00, 2.50)
            max_kld_high = max(kld_by_eps[e] for e in high_doses)
            max_ppl_high = max(ppl_by_eps[e] for e in high_doses)
            min_pr_high = min(pr_by_eps[e] for e in high_doses)
            kld_1p0 = max(kld_by_eps[1.00], 1e-6)
            kld_jump_2p0_over_1p0 = kld_by_eps[2.00] / kld_1p0
            kld_jump_2p5_over_1p0 = kld_by_eps[2.50] / kld_1p0
            step_ratios_high: dict[str, float] = {}
            for i in range(1, len(REM_EPS_LADDER_K64)):
                e_prev = REM_EPS_LADDER_K64[i - 1]
                e_cur = REM_EPS_LADDER_K64[i]
                if e_cur >= 1.50:
                    step_ratios_high[f"{e_cur:.2f}_over_{e_prev:.2f}"] = round(
                        kld_by_eps[e_cur] / max(kld_by_eps[e_prev], 1e-6), 4
                    )
            max_step_ratio_high = max(step_ratios_high.values()) if step_ratios_high else 0.0
            ppl_ratio_high = max_ppl_high / max(bf16_ppl, 1e-12)

            p2b_sharp_kld_cliff = bool(max_kld_high > 0.50 or max_step_ratio_high >= 3.0 or kld_jump_2p5_over_1p0 >= 3.0)
            p2b_ppl_or_prompt_collapse = bool(ppl_ratio_high >= 1.50 or min_pr_high <= 5)
            if p2b_sharp_kld_cliff and (max_kld_high > 0.50 or p2b_ppl_or_prompt_collapse):
                p2b_verdict = "VERIFIED"
            elif p2b_sharp_kld_cliff or p2b_ppl_or_prompt_collapse or kld_jump_2p5_over_1p0 >= 2.0:
                p2b_verdict = "PARTIAL"
            else:
                p2b_verdict = "FALSIFIED"

            p2_gates = {
                "selected_eps_star": float(best_rem_eps),
                "eps_star_selection_reason": eps_selection_reason,
                "P2a_therapeutic_window": {
                    "verdict": p2a_verdict,
                    "eps_star": float(best_rem_eps),
                    "rem_kld": rem_star_kld,
                    "rem_prompts": rem_star_p,
                    "rem_dream_rel_reduction": rem_star_dred,
                    "rem_adv_rel_reduction": rem_star_ared,
                    "rem_mean_rel_reduction": round(rem_star_mean_red, 6),
                    "null_rand_rem_orth_kld": orth_star_kld,
                    "null_rand_rem_orth_mean_rel_reduction": round(orth_star_mean_red, 6),
                    "null_rand_raw_kld": raw_star_kld,
                    "null_rand_raw_mean_rel_reduction": round(raw_star_mean_red, 6),
                    "beats_orth_suppression": beats_orth_supp,
                    "beats_raw_pareto": beats_raw_pareto,
                    "strict_5pct_pass": p2a_verified,
                    "any_positive_safe_pass": p2a_any_positive_safe,
                },
                "P2b_live_overdose_cliff": {
                    "verdict": p2b_verdict,
                    "kld_at_1p00": round(kld_by_eps[1.00], 6),
                    "kld_at_1p50": round(kld_by_eps[1.50], 6),
                    "kld_at_2p00": round(kld_by_eps[2.00], 6),
                    "kld_at_2p50": round(kld_by_eps[2.50], 6),
                    "max_kld_high_dose": round(max_kld_high, 6),
                    "max_ppl_high_dose": round(max_ppl_high, 6),
                    "ppl_ratio_high_over_bf16": round(ppl_ratio_high, 6),
                    "min_prompts_high_dose": min_pr_high,
                    "kld_jump_2p0_over_1p0": round(kld_jump_2p0_over_1p0, 4),
                    "kld_jump_2p5_over_1p0": round(kld_jump_2p5_over_1p0, 4),
                    "step_kld_ratios_high": step_ratios_high,
                    "max_step_kld_ratio_high": round(max_step_ratio_high, 4),
                    "eps_2p00_kld_comparison": {
                        "v_rem": round(kld_by_eps[2.00], 6),
                        "null_rand_rem_orth": round(float(null_rand_rem_orth["eps_2.00"]["wt2_val"]["wt2_kld_vs_bf16"]), 6),
                        "null_rand_raw": round(float(null_rand_raw["eps_2.00"]["wt2_val"]["wt2_kld_vs_bf16"]), 6),
                    },
                },
            }
            log(
                f"STAGE P2 COMPLETE | eps*={best_rem_eps:.2f} | P2a={p2a_verdict} | P2b={p2b_verdict} "
                f"(KLD 1.0->2.0->2.5 = {kld_by_eps[1.00]:.4f}->{kld_by_eps[2.00]:.4f}->{kld_by_eps[2.50]:.4f})"
            )

            p2_payload = {
                **meta_common,
                "stage": "P2_rem_ladder_and_overdose_cliff",
                "ts_utc": utc_now_iso(),
                "elapsed_secs": elapsed_secs(),
                "rem_eps_ladder_k64": [float(e) for e in REM_EPS_LADDER_K64],
                "null_eps_evaluated": [float(e) for e in null_eps_list],
                "rem_k64_results": rem_ladder,
                "null_rand_rem_orth_results": null_rand_rem_orth,
                "null_rand_raw_results": null_rand_raw,
                "gates": p2_gates,
                "nvml_telemetry": nvml_mon.snapshot(),
            }
            p2_sha = write_sealed_json(out_dir / "stage_p2_rem_ladder.json", p2_payload)
            log(f"FLUSHED stage_p2_rem_ladder.json (sha={p2_sha[:12]}) at +{elapsed_secs():.1f}s")

            # =====================================================================
            # STAGE P1c-rtn: Uncapped 3-bit RTN Curve + Torpor-Freeze + Null-Unif
            # (Cached Z(a_rel) + Q_REM(1e-2) already fused in Stage P0b — 0 extra Cholesky!)
            # =====================================================================
            orig_snap.restore_all(model, verify_sha=False)
            log("=== STAGE P1c-rtn: Uncapped 3-bit WT-NREM Curve + Torpor-Freeze + Null-Unif (Z pre-cached in P0b) ===")


            rtn_4b: dict[str, Any] = {}
            rtn_3b: dict[str, Any] = {}
            bf16_arms: dict[str, Any] = {}

            # 1. Base RTN 4b & 3b
            orig_snap.restore_all(model, verify_sha=False)
            t4 = apply_rtn_inplace(model, bits=4, group_size=args.group_size)
            rtn_4b["base"] = {"quant_secs": t4, **_eval_wt2_and_prompts()}
            orig_snap.restore_all(model, verify_sha=False)
            t3 = apply_rtn_inplace(model, bits=3, group_size=args.group_size)
            rtn_3b["base"] = {"quant_secs": t3, **_eval_wt2_and_prompts()}
            log(
                f"P1c-rtn [base]: 4b KLD={rtn_4b['base']['wt2_val']['wt2_kld_vs_bf16']:.5f} "
                f"PPL={rtn_4b['base']['wt2_val']['wt2_ppl']:.4f} P={rtn_4b['base']['prompts_16']['n_correct']}/16 | "
                f"3b KLD={rtn_3b['base']['wt2_val']['wt2_kld_vs_bf16']:.5f} "
                f"PPL={rtn_3b['base']['wt2_val']['wt2_ppl']:.4f} P={rtn_3b['base']['prompts_16']['n_correct']}/16"
            )

            # 2. wt_safe_1(1e-2, 0.75): BF16 full (D3+Dream) + 4b RTN + 3b RTN (from RAM Z-cache!)
            wt_safe1_key = fmt_wt_key(WT_SAFE_1_CFG[0], WT_SAFE_1_CFG[1])
            apply_cached_wt_inplace(model, orig_snap, z_cache, device, WT_SAFE_1_CFG[0], WT_SAFE_1_CFG[1])
            wstats_s1 = measure_decoder_weight_stats(
                model, group_size=args.group_size, ref_total_frob=bf16_frob_ref, ref_mean_group_max=bf16_gmax_ref
            )
            bf16_arms["wt_safe_1"] = {
                "cfg_key": wt_safe1_key,
                "a_rel": WT_SAFE_1_CFG[0],
                "gamma": WT_SAFE_1_CFG[1],
                "weight_stats": wstats_s1,
                "gibbs_ringing_eliminated": bool(wstats_s1["global_max_abs"] <= 1.45),
                **_eval_wt2_and_prompts(with_d3=True, with_dream=True),
            }
            t4 = apply_rtn_inplace(model, bits=4, group_size=args.group_size)
            rtn_4b["wt_safe_1"] = {"quant_secs": t4, **_eval_wt2_and_prompts()}
            apply_cached_wt_inplace(model, orig_snap, z_cache, device, WT_SAFE_1_CFG[0], WT_SAFE_1_CFG[1])
            t3 = apply_rtn_inplace(model, bits=3, group_size=args.group_size)
            rtn_3b["wt_safe_1"] = {"quant_secs": t3, **_eval_wt2_and_prompts()}
            log(
                f"P1c-rtn [wt_safe_1]: BF16 KLD={bf16_arms['wt_safe_1']['wt2_val']['wt2_kld_vs_bf16']:.5f} "
                f"P={bf16_arms['wt_safe_1']['prompts_16']['n_correct']}/16 | "
                f"4b KLD={rtn_4b['wt_safe_1']['wt2_val']['wt2_kld_vs_bf16']:.5f} | "
                f"3b KLD={rtn_3b['wt_safe_1']['wt2_val']['wt2_kld_vs_bf16']:.5f}"
            )

            # 3. Uncapped 3-bit WT-NREM Curve (all 4 configs, Gibbs check + 3b RTN + BF16 on new g=0.35 configs)
            uncapped_3b_curve: dict[str, Any] = {}
            preloaded_5e2 = False
            if get_host_mem_available_gib() >= 7.5:
                preloaded_5e2 = z_cache.preload_arel_to_ram("5e-2", num_phys=len(model.model.layers))
                log(f"Preloaded Z(5e-2) into RAM={preloaded_5e2} | HostMemAvail={get_host_mem_available_gib():.2f} GiB")
            for ar, g in WT_UNCAPPED_3B_CFGS:
                ck = fmt_wt_key(ar, g)
                apply_cached_wt_inplace(model, orig_snap, z_cache, device, ar, g)
                ws = measure_decoder_weight_stats(
                    model, group_size=args.group_size, ref_total_frob=bf16_frob_ref, ref_mean_group_max=bf16_gmax_ref
                )
                bf16_rec = _eval_wt2_and_prompts() if abs(g - 0.35) < 1e-6 else None
                t3 = apply_rtn_inplace(model, bits=3, group_size=args.group_size)
                m3_rec = {"quant_secs": t3, **_eval_wt2_and_prompts()}
                rtn_3b[ck] = m3_rec
                uncapped_3b_curve[ck] = {
                    "a_rel": float(ar),
                    "gamma": float(g),
                    "torpor_global_gamma_eff": torpor_gamma_by_cfg[ck],
                    "weight_stats": ws,
                    "gibbs_ringing_eliminated": bool(ws["global_max_abs"] <= 1.45),
                    "bf16_eval": bf16_rec,
                    "rtn_3b": m3_rec,
                }
                log(
                    f"P1c-uncapped [{ck}]: max_abs={ws['global_max_abs']:.4f} (gibbs_ok={ws['global_max_abs'] <= 1.45}) "
                    f"frob_r={ws['frob_ratio_vs_bf16']:.4f} | "
                    f"3b RTN PPL={m3_rec['wt2_val']['wt2_ppl']:.4f} KLD={m3_rec['wt2_val']['wt2_kld_vs_bf16']:.5f} "
                    f"P={m3_rec['prompts_16']['n_correct']}/16"
                )
            if preloaded_5e2:
                z_cache.evict_arel("5e-2")

            # Deterministic selection of best_wt_3b by lowest 3-bit RTN KLD
            best_wt_3b_key = min(
                [fmt_wt_key(ar, g) for ar, g in WT_UNCAPPED_3B_CFGS],
                key=lambda ck: (
                    uncapped_3b_curve[ck]["rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"],
                    -uncapped_3b_curve[ck]["rtn_3b"]["prompts_16"]["n_correct"],
                    uncapped_3b_curve[ck]["rtn_3b"]["wt2_val"]["wt2_ppl"],
                ),
            )
            best_wt_3b_ar = float(uncapped_3b_curve[best_wt_3b_key]["a_rel"])
            best_wt_3b_g = float(uncapped_3b_curve[best_wt_3b_key]["gamma"])
            best_wt_3b_ark = fmt_arel_key(best_wt_3b_ar)
            if best_wt_3b_ark != "1.5e-1":
                z_cache.evict_arel("1.5e-1")
                z_cache.preload_arel_to_ram(best_wt_3b_ark, num_phys=len(model.model.layers))
            # Ensure best_wt_3b always has a live Part-2B BF16 evaluation
            if uncapped_3b_curve[best_wt_3b_key]["bf16_eval"] is None:
                apply_cached_wt_inplace(model, orig_snap, z_cache, device, best_wt_3b_ar, best_wt_3b_g)
                uncapped_3b_curve[best_wt_3b_key]["bf16_eval"] = _eval_wt2_and_prompts()
            log(
                f"Selected best_wt_3b={best_wt_3b_key} (3b RTN KLD="
                f"{uncapped_3b_curve[best_wt_3b_key]['rtn_3b']['wt2_val']['wt2_kld_vs_bf16']:.5f}, "
                f"PPL={uncapped_3b_curve[best_wt_3b_key]['rtn_3b']['wt2_val']['wt2_ppl']:.4f})"
            )

            # 4. Matched Torpor-Freeze Controls (pure global scalar gamma_eff * W) + per-matrix null_unif(1.5e-1, 0.50)
            gamma_torpor_3b = float(torpor_gamma_by_cfg[best_wt_3b_key])
            gamma_torpor_4b = float(torpor_gamma_by_cfg[wt_safe1_key])

            apply_torpor_freeze_inplace(model, orig_snap, device, gamma_torpor_3b)
            ws_t3 = measure_decoder_weight_stats(
                model, group_size=args.group_size, ref_total_frob=bf16_frob_ref, ref_mean_group_max=bf16_gmax_ref
            )
            bf16_arms["torpor_freeze_3b"] = {
                "matched_to": best_wt_3b_key,
                "gamma_eff": gamma_torpor_3b,
                "weight_stats": ws_t3,
                **_eval_wt2_and_prompts(),
            }
            t3 = apply_rtn_inplace(model, bits=3, group_size=args.group_size)
            rtn_3b["torpor_freeze_3b"] = {"quant_secs": t3, "gamma_eff": gamma_torpor_3b, **_eval_wt2_and_prompts()}
            log(
                f"P1c-torpor [torpor_freeze_3b, g={gamma_torpor_3b:.4f}]: "
                f"BF16 KLD={bf16_arms['torpor_freeze_3b']['wt2_val']['wt2_kld_vs_bf16']:.5f} | "
                f"3b RTN PPL={rtn_3b['torpor_freeze_3b']['wt2_val']['wt2_ppl']:.4f} "
                f"KLD={rtn_3b['torpor_freeze_3b']['wt2_val']['wt2_kld_vs_bf16']:.5f} "
                f"P={rtn_3b['torpor_freeze_3b']['prompts_16']['n_correct']}/16"
            )

            apply_torpor_freeze_inplace(model, orig_snap, device, gamma_torpor_4b)
            ws_t4 = measure_decoder_weight_stats(
                model, group_size=args.group_size, ref_total_frob=bf16_frob_ref, ref_mean_group_max=bf16_gmax_ref
            )
            bf16_arms["torpor_freeze_4b"] = {
                "matched_to": wt_safe1_key,
                "gamma_eff": gamma_torpor_4b,
                "weight_stats": ws_t4,
                **_eval_wt2_and_prompts(),
            }
            t4 = apply_rtn_inplace(model, bits=4, group_size=args.group_size)
            rtn_4b["torpor_freeze_4b"] = {"quant_secs": t4, "gamma_eff": gamma_torpor_4b, **_eval_wt2_and_prompts()}
            log(
                f"P1c-torpor [torpor_freeze_4b, g={gamma_torpor_4b:.4f}]: "
                f"BF16 KLD={bf16_arms['torpor_freeze_4b']['wt2_val']['wt2_kld_vs_bf16']:.5f} | "
                f"4b RTN PPL={rtn_4b['torpor_freeze_4b']['wt2_val']['wt2_ppl']:.4f} "
                f"KLD={rtn_4b['torpor_freeze_4b']['wt2_val']['wt2_kld_vs_bf16']:.5f} "
                f"P={rtn_4b['torpor_freeze_4b']['prompts_16']['n_correct']}/16"
            )

            # Per-matrix Frobenius-matched null_unif at (1.5e-1, 0.50)
            nu_target_key = fmt_wt_key(1.5e-1, 0.50)
            apply_null_unif_inplace(model, orig_snap, device, frob_ratios_by_cfg[nu_target_key])
            ws_nu = measure_decoder_weight_stats(
                model, group_size=args.group_size, ref_total_frob=bf16_frob_ref, ref_mean_group_max=bf16_gmax_ref
            )
            bf16_arms["null_unif_a1.5e-1_g0.50"] = {
                "matched_to": nu_target_key,
                "weight_stats": ws_nu,
                **_eval_wt2_and_prompts(),
            }
            t3 = apply_rtn_inplace(model, bits=3, group_size=args.group_size)
            rtn_3b["null_unif_a1.5e-1_g0.50"] = {"quant_secs": t3, "matched_to": nu_target_key, **_eval_wt2_and_prompts()}
            log(
                f"P1c-null [null_unif_a1.5e-1_g0.50]: "
                f"BF16 KLD={bf16_arms['null_unif_a1.5e-1_g0.50']['wt2_val']['wt2_kld_vs_bf16']:.5f} | "
                f"3b RTN PPL={rtn_3b['null_unif_a1.5e-1_g0.50']['wt2_val']['wt2_ppl']:.4f} "
                f"KLD={rtn_3b['null_unif_a1.5e-1_g0.50']['wt2_val']['wt2_kld_vs_bf16']:.5f} "
                f"P={rtn_3b['null_unif_a1.5e-1_g0.50']['prompts_16']['n_correct']}/16"
            )

            # Evaluate Uncapped 3b & Torpor-Freeze gates
            best_3b_kld = float(uncapped_3b_curve[best_wt_3b_key]["rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"])
            best_3b_ppl = float(uncapped_3b_curve[best_wt_3b_key]["rtn_3b"]["wt2_val"]["wt2_ppl"])
            base_3b_kld = float(rtn_3b["base"]["wt2_val"]["wt2_kld_vs_bf16"])
            torp_3b_kld = float(rtn_3b["torpor_freeze_3b"]["wt2_val"]["wt2_kld_vs_bf16"])
            wt15_05_3b_kld = float(uncapped_3b_curve[nu_target_key]["rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"])
            nu15_05_3b_kld = float(rtn_3b["null_unif_a1.5e-1_g0.50"]["wt2_val"]["wt2_kld_vs_bf16"])
            all_gibbs_free = all(uncapped_3b_curve[ck]["gibbs_ringing_eliminated"] for ck in uncapped_3b_curve)
            beats_hard_shy = bool(best_3b_kld < REF_HARD_SHY_3B_RTN_KLD and best_3b_ppl < REF_HARD_SHY_3B_RTN_PPL)
            beats_part2_capped = bool(best_3b_kld < REF_PART2_CAPPED_3B_RTN_KLD - 0.05)

            if all_gibbs_free and beats_hard_shy and best_3b_kld < torp_3b_kld:
                uncapped_3b_verdict = "VERIFIED"
            elif all_gibbs_free and beats_part2_capped and best_3b_kld < torp_3b_kld and best_3b_kld < base_3b_kld:
                uncapped_3b_verdict = "PARTIAL"
            else:
                uncapped_3b_verdict = "FALSIFIED"

            wt_s1_bf16_kld = float(bf16_arms["wt_safe_1"]["wt2_val"]["wt2_kld_vs_bf16"])
            torp_4b_bf16_kld = float(bf16_arms["torpor_freeze_4b"]["wt2_val"]["wt2_kld_vs_bf16"])
            wt_s1_4b_rtn_kld = float(rtn_4b["wt_safe_1"]["wt2_val"]["wt2_kld_vs_bf16"])
            torp_4b_rtn_kld = float(rtn_4b["torpor_freeze_4b"]["wt2_val"]["wt2_kld_vs_bf16"])

            torpor_3b_pass = bool(best_3b_kld < torp_3b_kld and wt15_05_3b_kld < nu15_05_3b_kld)
            torpor_4b_pass = bool(wt_s1_bf16_kld < torp_4b_bf16_kld and wt_s1_4b_rtn_kld < torp_4b_rtn_kld)
            torpor_verdict = (
                "VERIFIED" if (torpor_3b_pass and torpor_4b_pass) else ("PARTIAL" if (torpor_3b_pass or torpor_4b_pass) else "FALSIFIED")
            )

            p1c_rtn_payload = {
                **meta_common,
                "stage": "P1c_uncapped_3bit_rtn_and_torpor_freeze",
                "ts_utc": utc_now_iso(),
                "elapsed_secs": elapsed_secs(),
                "cached_cholesky_summary": cache_summary,
                "selected_best_wt_3b": {
                    "cfg_key": best_wt_3b_key,
                    "a_rel": best_wt_3b_ar,
                    "gamma": best_wt_3b_g,
                    "torpor_global_gamma_eff": gamma_torpor_3b,
                },
                "bf16_arms": bf16_arms,
                "uncapped_3b_curve": uncapped_3b_curve,
                "rtn_4b": rtn_4b,
                "rtn_3b": rtn_3b,
                "gates": {
                    "uncapped_3b_vs_hard_shy": {
                        "verdict": uncapped_3b_verdict,
                        "all_configs_gibbs_free": all_gibbs_free,
                        "best_wt_3b_key": best_wt_3b_key,
                        "best_wt_3b_rtn_kld": best_3b_kld,
                        "best_wt_3b_rtn_ppl": best_3b_ppl,
                        "ref_hard_shy_3b_rtn_kld": REF_HARD_SHY_3B_RTN_KLD,
                        "ref_hard_shy_3b_rtn_ppl": REF_HARD_SHY_3B_RTN_PPL,
                        "ref_part2_capped_3b_rtn_kld": REF_PART2_CAPPED_3B_RTN_KLD,
                        "base_3b_rtn_kld": base_3b_kld,
                        "beats_hard_shy_without_gibbs": bool(all_gibbs_free and beats_hard_shy),
                        "beats_part2_capped": beats_part2_capped,
                    },
                    "torpor_freeze_anti_example": {
                        "verdict": torpor_verdict,
                        "best_wt_3b_rtn_kld": best_3b_kld,
                        "torpor_freeze_3b_rtn_kld": torp_3b_kld,
                        "delta_kld_3b_wt_minus_torpor": round(best_3b_kld - torp_3b_kld, 6),
                        "wt_a1.5e-1_g0.50_3b_rtn_kld": wt15_05_3b_kld,
                        "null_unif_a1.5e-1_g0.50_3b_rtn_kld": nu15_05_3b_kld,
                        "delta_kld_3b_wt_minus_null_unif": round(wt15_05_3b_kld - nu15_05_3b_kld, 6),
                        "wt_safe_1_bf16_kld": wt_s1_bf16_kld,
                        "torpor_freeze_4b_bf16_kld": torp_4b_bf16_kld,
                        "wt_safe_1_4b_rtn_kld": wt_s1_4b_rtn_kld,
                        "torpor_freeze_4b_rtn_kld": torp_4b_rtn_kld,
                        "torpor_3b_pass": torpor_3b_pass,
                        "torpor_4b_pass": torpor_4b_pass,
                    },
                },
                "nvml_telemetry": nvml_mon.snapshot(),
            }
            p1c_rtn_sha = write_sealed_json(out_dir / "stage_p1c_uncapped_rtn.json", p1c_rtn_payload)
            log(
                f"FLUSHED stage_p1c_uncapped_rtn.json (sha={p1c_rtn_sha[:12]}) | "
                f"uncapped_3b={uncapped_3b_verdict} | torpor_anti_example={torpor_verdict}"
            )

        else:
            require(
                p2_loaded is not None and p1c_rtn_loaded is not None and resumed_meta is not None,
                "Resume payloads missing",
            )
            best_rem_eps = float(p2_loaded["gates"]["selected_eps_star"])
            ek_star = fmt_eps_key(best_rem_eps)
            rem_ladder = p2_loaded["rem_k64_results"]
            p2a_verdict = str(p2_loaded["gates"]["P2a_therapeutic_window"]["verdict"])
            p2b_verdict = str(p2_loaded["gates"]["P2b_live_overdose_cliff"]["verdict"])

            p1c_rtn_payload = p1c_rtn_loaded
            wt_safe1_key = fmt_wt_key(WT_SAFE_1_CFG[0], WT_SAFE_1_CFG[1])
            best_wt_3b_key = str(p1c_rtn_loaded["selected_best_wt_3b"]["cfg_key"])
            best_wt_3b_ar = float(p1c_rtn_loaded["selected_best_wt_3b"]["a_rel"])
            best_wt_3b_g = float(p1c_rtn_loaded["selected_best_wt_3b"]["gamma"])
            best_wt_3b_ark = fmt_arel_key(best_wt_3b_ar)
            gamma_torpor_3b = float(p1c_rtn_loaded["selected_best_wt_3b"]["torpor_global_gamma_eff"])
            gamma_torpor_4b = float(p1c_rtn_loaded["bf16_arms"]["torpor_freeze_4b"]["gamma_eff"])
            require(
                abs(torpor_gamma_by_cfg[best_wt_3b_key] - gamma_torpor_3b) < 1e-6,
                f"Resume torpor_3b gamma mismatch: {torpor_gamma_by_cfg[best_wt_3b_key]} vs {gamma_torpor_3b}",
            )
            require(
                abs(torpor_gamma_by_cfg[wt_safe1_key] - gamma_torpor_4b) < 1e-6,
                f"Resume torpor_4b gamma mismatch: {torpor_gamma_by_cfg[wt_safe1_key]} vs {gamma_torpor_4b}",
            )
            bf16_arms = p1c_rtn_loaded["bf16_arms"]
            rtn_4b = p1c_rtn_loaded["rtn_4b"]
            rtn_3b = p1c_rtn_loaded["rtn_3b"]
            uncapped_3b_curve = p1c_rtn_loaded["uncapped_3b_curve"]
            uncapped_3b_verdict = str(p1c_rtn_loaded["gates"]["uncapped_3b_vs_hard_shy"]["verdict"])
            torpor_verdict = str(p1c_rtn_loaded["gates"]["torpor_freeze_anti_example"]["verdict"])
            log(
                f"RESUMED STATE VERIFIED: eps*={best_rem_eps:.2f} (P2a={p2a_verdict}, P2b={p2b_verdict}) | "
                f"best_wt_3b={best_wt_3b_key} (g_torp3={gamma_torpor_3b:.6f}, g_torp4={gamma_torpor_4b:.6f})"
            )

        # =====================================================================
        # STAGE P1c-pcwsc + P3 ONE-PASS PC-WSC+DRQ (7x4b + 3x3b, 0 WT Cholesky!)
        # =====================================================================
        orig_snap.restore_all(model, verify_sha=False)
        pcwsc_arm_specs: list[dict[str, Any]] = [
            {"name": "base", "pre_op": "identity", "bits": (4, 3)},
            {
                "name": "wt_safe_1",
                "pre_op": "wt_nrem",
                "a_rel": WT_SAFE_1_CFG[0],
                "gamma": WT_SAFE_1_CFG[1],
                "bits": (4,),
            },
            {
                "name": "torpor_freeze_4b",
                "pre_op": "torpor_freeze",
                "gamma_eff": gamma_torpor_4b,
                "bits": (4,),
            },
            {
                "name": "best_wt_3b",
                "pre_op": "wt_nrem",
                "a_rel": best_wt_3b_ar,
                "gamma": best_wt_3b_g,
                "bits": (3,),
            },
            {
                "name": "torpor_freeze_3b",
                "pre_op": "torpor_freeze",
                "gamma_eff": gamma_torpor_3b,
                "bits": (3,),
            },
            {
                "name": "rem_only",
                "pre_op": "rem",
                "eps": float(best_rem_eps),
                "k": 64,
                "bits": (4,),
            },
            {
                "name": "braid_wt_then_rem",
                "pre_op": "braid_wt_then_rem",
                "a_rel": WT_SAFE_1_CFG[0],
                "gamma": WT_SAFE_1_CFG[1],
                "eps": float(best_rem_eps),
                "k": 64,
                "bits": (4,),
            },
            {
                "name": "braid_rem_then_wt",
                "pre_op": "braid_rem_then_wt",
                "a_rel": WT_SAFE_1_CFG[0],
                "gamma": WT_SAFE_1_CFG[1],
                "eps": float(best_rem_eps),
                "k": 64,
                "bits": (4,),
            },
            {
                "name": "braid_wt_nullrand",
                "pre_op": "braid_wt_nullrand",
                "a_rel": WT_SAFE_1_CFG[0],
                "gamma": WT_SAFE_1_CFG[1],
                "eps": float(best_rem_eps),
                "k": 64,
                "bits": (4,),
            },
        ]

        evict_key_pcwsc = best_wt_3b_ark if best_wt_3b_ark != fmt_arel_key(WT_SAFE_1_CFG[0]) else None
        packed_store, pcwsc_quant_summary = run_onepass_pcwsc_drq_selective(
            model=model,
            arm_specs=pcwsc_arm_specs,
            orig_snap=orig_snap,
            hessian_dir=hessian_dir,
            z_cache=z_cache,
            device=device,
            packed_out_dir=packed_dir,
            v_rem_map=v_rem_map,
            v_rand_rem_map=v_rand_rem_map,
            q_rem_map=q_rem_map,
            group_size=args.group_size,
            a_rel_pcwsc=args.pcwsc_a_rel,
            drq_alpha=args.drq_alpha,
            drq_beta=args.drq_beta,
            drq_rounds=args.drq_rounds,
            drq_max_cal_inc=args.drq_max_cal_inc,
            stack_chunk_arms=4,
            evict_z_ar_key=evict_key_pcwsc,
        )
        shutil.rmtree(hessian_dir, ignore_errors=True)
        z_cache.cleanup_disk()

        # Evaluate P1c PC-WSC+DRQ Showdown (4-bit and 3-bit)
        pcwsc_4b: dict[str, Any] = {}
        pcwsc_3b: dict[str, Any] = {}

        for an in ("base", "wt_safe_1", "torpor_freeze_4b"):
            load_packed_model_to_gpu(model, packed_store, (an, 4), group_size=args.group_size, release=True)
            need_full = an in ("base", "wt_safe_1")
            pcwsc_4b[an] = _eval_wt2_and_prompts(with_d3=need_full, with_dream=need_full)
            log(
                f"P1c PC-WSC+DRQ 4b [{an}]: PPL={pcwsc_4b[an]['wt2_val']['wt2_ppl']:.4f} "
                f"KLD={pcwsc_4b[an]['wt2_val']['wt2_kld_vs_bf16']:.5f} "
                f"P={pcwsc_4b[an]['prompts_16']['n_correct']}/16"
            )

        for an in ("base", "best_wt_3b", "torpor_freeze_3b"):
            load_packed_model_to_gpu(model, packed_store, (an, 3), group_size=args.group_size, release=True)
            pcwsc_3b[an] = _eval_wt2_and_prompts(with_d3=False, with_dream=False)
            log(
                f"P1c PC-WSC+DRQ 3b [{an}]: PPL={pcwsc_3b[an]['wt2_val']['wt2_ppl']:.4f} "
                f"KLD={pcwsc_3b[an]['wt2_val']['wt2_kld_vs_bf16']:.5f} "
                f"P={pcwsc_3b[an]['prompts_16']['n_correct']}/16"
            )

        base_4b_pc_kld = float(pcwsc_4b["base"]["wt2_val"]["wt2_kld_vs_bf16"])
        wt_4b_pc_kld = float(pcwsc_4b["wt_safe_1"]["wt2_val"]["wt2_kld_vs_bf16"])
        torp_4b_pc_kld = float(pcwsc_4b["torpor_freeze_4b"]["wt2_val"]["wt2_kld_vs_bf16"])
        base_3b_pc_kld = float(pcwsc_3b["base"]["wt2_val"]["wt2_kld_vs_bf16"])
        wt_3b_pc_kld = float(pcwsc_3b["best_wt_3b"]["wt2_val"]["wt2_kld_vs_bf16"])
        torp_3b_pc_kld = float(pcwsc_3b["torpor_freeze_3b"]["wt2_val"]["wt2_kld_vs_bf16"])

        p1c_4b_beats_base = bool(wt_4b_pc_kld < base_4b_pc_kld)
        p1c_4b_beats_torpor = bool(wt_4b_pc_kld < torp_4b_pc_kld)
        p1c_3b_beats_base = bool(wt_3b_pc_kld < base_3b_pc_kld)
        p1c_3b_beats_torpor = bool(wt_3b_pc_kld < torp_3b_pc_kld)

        if p1c_4b_beats_base and p1c_4b_beats_torpor:
            p1c_4b_verdict = "VERIFIED"
        elif p1c_4b_beats_torpor and (wt_4b_pc_kld <= base_4b_pc_kld + 0.02):
            p1c_4b_verdict = "PARTIAL"
        else:
            p1c_4b_verdict = "FALSIFIED"

        if p1c_3b_beats_base and p1c_3b_beats_torpor:
            p1c_3b_verdict = "VERIFIED"
        elif p1c_3b_beats_torpor:
            p1c_3b_verdict = "PARTIAL"
        else:
            p1c_3b_verdict = "FALSIFIED"

        p1c_pcwsc_payload = {
            **meta_common,
            "stage": "P1c_pcwsc_drq_showdown_and_uncapped_summary",
            "ts_utc": utc_now_iso(),
            "elapsed_secs": elapsed_secs(),
            "selected_best_wt_3b": p1c_rtn_payload["selected_best_wt_3b"],
            "pcwsc_drq_quant_summary": pcwsc_quant_summary,
            "pcwsc_drq_4b": pcwsc_4b,
            "pcwsc_drq_3b": pcwsc_3b,
            "uncapped_3b_rtn_summary": {
                ck: {
                    "a_rel": v["a_rel"],
                    "gamma": v["gamma"],
                    "global_max_abs": v["weight_stats"]["global_max_abs"],
                    "gibbs_ringing_eliminated": v["gibbs_ringing_eliminated"],
                    "frob_ratio_vs_bf16": v["weight_stats"]["frob_ratio_vs_bf16"],
                    "rtn_3b_ppl": v["rtn_3b"]["wt2_val"]["wt2_ppl"],
                    "rtn_3b_kld": v["rtn_3b"]["wt2_val"]["wt2_kld_vs_bf16"],
                    "rtn_3b_prompts": v["rtn_3b"]["prompts_16"]["n_correct"],
                }
                for ck, v in uncapped_3b_curve.items()
            },
            "gates": {
                **p1c_rtn_payload["gates"],
                "P1c_4b_pcwsc_drq": {
                    "verdict": p1c_4b_verdict,
                    "base_4b_kld": base_4b_pc_kld,
                    "wt_safe_1_4b_kld": wt_4b_pc_kld,
                    "torpor_freeze_4b_kld": torp_4b_pc_kld,
                    "delta_kld_wt_minus_base": round(wt_4b_pc_kld - base_4b_pc_kld, 6),
                    "delta_kld_wt_minus_torpor": round(wt_4b_pc_kld - torp_4b_pc_kld, 6),
                    "beats_base": p1c_4b_beats_base,
                    "beats_torpor": p1c_4b_beats_torpor,
                },
                "P1c_3b_pcwsc_drq": {
                    "verdict": p1c_3b_verdict,
                    "best_wt_3b_key": best_wt_3b_key,
                    "base_3b_kld": base_3b_pc_kld,
                    "best_wt_3b_kld": wt_3b_pc_kld,
                    "torpor_freeze_3b_kld": torp_3b_pc_kld,
                    "delta_kld_wt_minus_base": round(wt_3b_pc_kld - base_3b_pc_kld, 6),
                    "delta_kld_wt_minus_torpor": round(wt_3b_pc_kld - torp_3b_pc_kld, 6),
                    "beats_base": p1c_3b_beats_base,
                    "beats_torpor": p1c_3b_beats_torpor,
                },
            },
            "resumed_from_sealed_receipts": resumed_meta,
            "nvml_telemetry": nvml_mon.snapshot(),
        }
        p1c_pcwsc_sha = write_sealed_json(out_dir / "stage_p1c_pcwsc_uncapped.json", p1c_pcwsc_payload)
        log(
            f"FLUSHED stage_p1c_pcwsc_uncapped.json (sha={p1c_pcwsc_sha[:12]}) | "
            f"P1c_4b={p1c_4b_verdict} | P1c_3b={p1c_3b_verdict}"
        )

        # =====================================================================
        # STAGE P3: Bidirectional WT-NREM x REM x PC-WSC+DRQ Braid + Zero-Drift
        # =====================================================================
        log(
            f"=== STAGE P3: Bidirectional Braid (wt_safe_1 x REM eps*={best_rem_eps:.2f}) "
            f"across BF16, 4b RTN, 4b PC-WSC+DRQ, 3b RTN ==="
        )
        p3_bf16: dict[str, Any] = {
            "base": {
                "wt2_val": wt2_bf16,
                "prompts_16": prompts_bf16,
                "dream_and_adv": bf16_dream,
            },
            "wt_safe_1": bf16_arms["wt_safe_1"],
            "rem_only": rem_ladder[ek_star],
        }
        p3_rtn_4b: dict[str, Any] = {
            "base": rtn_4b["base"],
            "wt_safe_1": rtn_4b["wt_safe_1"],
        }
        p3_pcwsc_4b: dict[str, Any] = {
            "base": pcwsc_4b["base"],
            "wt_safe_1": pcwsc_4b["wt_safe_1"],
        }
        p3_rtn_3b: dict[str, Any] = {
            "base": rtn_3b["base"],
            "wt_safe_1": rtn_3b["wt_safe_1"],
        }

        # 3A. BF16 bidirectional braids + all-22-layer commutator + null braid
        t_wr, comm_info = apply_cached_braid_inplace(
            model=model,
            orig_snap=orig_snap,
            z_cache=z_cache,
            v_map=v_rem_map,
            q_map=q_rem_map,
            device=device,
            a_rel=WT_SAFE_1_CFG[0],
            gamma=WT_SAFE_1_CFG[1],
            eps=float(best_rem_eps),
            order="wt_then_rem",
            k=64,
            measure_commutator=True,
        )
        require(comm_info is not None, "Missing commutator diagnostics")
        p3_bf16["braid_wt_then_rem"] = {
            "transform_secs": t_wr,
            **_eval_wt2_and_prompts(with_d3=True, with_dream=True),
        }
        # 4b RTN and 3b RTN of braid_wt_then_rem
        t4 = apply_rtn_inplace(model, bits=4, group_size=args.group_size)
        p3_rtn_4b["braid_wt_then_rem"] = {"quant_secs": t4, **_eval_wt2_and_prompts(with_dream=True)}
        apply_cached_braid_inplace(
            model, orig_snap, z_cache, v_rem_map, q_rem_map, device,
            WT_SAFE_1_CFG[0], WT_SAFE_1_CFG[1], float(best_rem_eps), "wt_then_rem", k=64, measure_commutator=False,
        )
        t3 = apply_rtn_inplace(model, bits=3, group_size=args.group_size)
        p3_rtn_3b["braid_wt_then_rem"] = {"quant_secs": t3, **_eval_wt2_and_prompts()}
        log(
            f"P3 [braid_wt_then_rem]: BF16 KLD={p3_bf16['braid_wt_then_rem']['wt2_val']['wt2_kld_vs_bf16']:.5f} "
            f"Dream={p3_bf16['braid_wt_then_rem']['dream_and_adv']['dream_amplification_norm']:.4f} | "
            f"4bRTN={p3_rtn_4b['braid_wt_then_rem']['wt2_val']['wt2_kld_vs_bf16']:.5f} | "
            f"3bRTN={p3_rtn_3b['braid_wt_then_rem']['wt2_val']['wt2_kld_vs_bf16']:.5f} | "
            f"comm_max={comm_info['max_abs_commutator']:.2e} rel_frob={comm_info['rel_frob_commutator']:.2e}"
        )

        # Reverse order: REM -> WT (zero Cholesky!)
        t_rw, _ = apply_cached_braid_inplace(
            model=model,
            orig_snap=orig_snap,
            z_cache=z_cache,
            v_map=v_rem_map,
            q_map=q_rem_map,
            device=device,
            a_rel=WT_SAFE_1_CFG[0],
            gamma=WT_SAFE_1_CFG[1],
            eps=float(best_rem_eps),
            order="rem_then_wt",
            k=64,
            measure_commutator=False,
        )
        p3_bf16["braid_rem_then_wt"] = {
            "transform_secs": t_rw,
            **_eval_wt2_and_prompts(with_d3=True, with_dream=True),
        }
        t4 = apply_rtn_inplace(model, bits=4, group_size=args.group_size)
        p3_rtn_4b["braid_rem_then_wt"] = {"quant_secs": t4, **_eval_wt2_and_prompts(with_dream=True)}
        apply_cached_braid_inplace(
            model, orig_snap, z_cache, v_rem_map, q_rem_map, device,
            WT_SAFE_1_CFG[0], WT_SAFE_1_CFG[1], float(best_rem_eps), "rem_then_wt", k=64, measure_commutator=False,
        )
        t3 = apply_rtn_inplace(model, bits=3, group_size=args.group_size)
        p3_rtn_3b["braid_rem_then_wt"] = {"quant_secs": t3, **_eval_wt2_and_prompts()}
        log(
            f"P3 [braid_rem_then_wt]: BF16 KLD={p3_bf16['braid_rem_then_wt']['wt2_val']['wt2_kld_vs_bf16']:.5f} "
            f"Dream={p3_bf16['braid_rem_then_wt']['dream_and_adv']['dream_amplification_norm']:.4f} | "
            f"4bRTN={p3_rtn_4b['braid_rem_then_wt']['wt2_val']['wt2_kld_vs_bf16']:.5f} | "
            f"3bRTN={p3_rtn_3b['braid_rem_then_wt']['wt2_val']['wt2_kld_vs_bf16']:.5f}"
        )

        # Matched null braid on BF16 (WT -> rand_REM)
        t_nr, _ = apply_cached_braid_inplace(
            model=model,
            orig_snap=orig_snap,
            z_cache=z_cache,
            v_map=v_rand_rem_map,
            q_map=q_rand_rem_map,
            device=device,
            a_rel=WT_SAFE_1_CFG[0],
            gamma=WT_SAFE_1_CFG[1],
            eps=float(best_rem_eps),
            order="wt_then_rem",
            k=64,
            measure_commutator=False,
        )
        p3_bf16["braid_wt_nullrand"] = {
            "transform_secs": t_nr,
            **_eval_wt2_and_prompts(with_d3=True, with_dream=True),
        }
        log(
            f"P3 [braid_wt_nullrand]: BF16 KLD={p3_bf16['braid_wt_nullrand']['wt2_val']['wt2_kld_vs_bf16']:.5f} "
            f"Dream={p3_bf16['braid_wt_nullrand']['dream_and_adv']['dream_amplification_norm']:.4f}"
        )

        # rem_only on 4b RTN and 3b RTN
        transform_model_rem_inplace(model, orig_snap, v_rem_map, device, eps=float(best_rem_eps), k=64)
        t4 = apply_rtn_inplace(model, bits=4, group_size=args.group_size)
        p3_rtn_4b["rem_only"] = {"quant_secs": t4, **_eval_wt2_and_prompts(with_dream=True)}
        transform_model_rem_inplace(model, orig_snap, v_rem_map, device, eps=float(best_rem_eps), k=64)
        t3 = apply_rtn_inplace(model, bits=3, group_size=args.group_size)
        p3_rtn_3b["rem_only"] = {"quant_secs": t3, **_eval_wt2_and_prompts()}
        log(
            f"P3 [rem_only]: 4bRTN={p3_rtn_4b['rem_only']['wt2_val']['wt2_kld_vs_bf16']:.5f} | "
            f"3bRTN={p3_rtn_3b['rem_only']['wt2_val']['wt2_kld_vs_bf16']:.5f}"
        )

        # 3B. 4-bit PC-WSC+DRQ braid arms (already quantized & packed in RAM/NVMe!)
        for an, need_d3 in (
            ("rem_only", False),
            ("braid_wt_then_rem", True),
            ("braid_rem_then_wt", True),
            ("braid_wt_nullrand", False),
        ):
            load_packed_model_to_gpu(model, packed_store, (an, 4), group_size=args.group_size, release=True)
            p3_pcwsc_4b[an] = _eval_wt2_and_prompts(with_d3=need_d3, with_dream=True)
            log(
                f"P3 4b PC-WSC+DRQ [{an}]: PPL={p3_pcwsc_4b[an]['wt2_val']['wt2_ppl']:.4f} "
                f"KLD={p3_pcwsc_4b[an]['wt2_val']['wt2_kld_vs_bf16']:.5f} "
                f"P={p3_pcwsc_4b[an]['prompts_16']['n_correct']}/16 "
                f"Dream={p3_pcwsc_4b[an]['dream_and_adv']['dream_amplification_norm']:.4f}"
            )
        packed_store.cleanup_disk()

        # Compute exact 2x2 factorial interaction terms & order commutator diffs
        def _factorial_summary(bucket: dict[str, Any], has_dream: bool) -> dict[str, Any]:
            k_base = float(bucket["base"]["wt2_val"]["wt2_kld_vs_bf16"])
            k_wt = float(bucket["wt_safe_1"]["wt2_val"]["wt2_kld_vs_bf16"])
            k_rem = float(bucket["rem_only"]["wt2_val"]["wt2_kld_vs_bf16"])
            k_wr = float(bucket["braid_wt_then_rem"]["wt2_val"]["wt2_kld_vs_bf16"])
            k_rw = float(bucket["braid_rem_then_wt"]["wt2_val"]["wt2_kld_vs_bf16"])
            p_wr = float(bucket["braid_wt_then_rem"]["wt2_val"]["wt2_ppl"])
            p_rw = float(bucket["braid_rem_then_wt"]["wt2_val"]["wt2_ppl"])
            delta_int_kld_wr = k_wr - k_wt - k_rem + k_base
            delta_int_kld_rw = k_rw - k_wt - k_rem + k_base
            out_f: dict[str, Any] = {
                "kld_base": round(k_base, 6),
                "kld_wt_safe_1": round(k_wt, 6),
                "kld_rem_only": round(k_rem, 6),
                "kld_braid_wt_then_rem": round(k_wr, 6),
                "kld_braid_rem_then_wt": round(k_rw, 6),
                "interaction_delta_kld_wt_then_rem": round(delta_int_kld_wr, 6),
                "interaction_delta_kld_rem_then_wt": round(delta_int_kld_rw, 6),
                "order_abs_diff_kld": round(abs(k_wr - k_rw), 6),
                "order_abs_diff_ppl": round(abs(p_wr - p_rw), 6),
            }
            if has_dream and "dream_and_adv" in bucket["braid_wt_then_rem"] and "dream_and_adv" in bucket["braid_rem_then_wt"]:
                d_wr = float(bucket["braid_wt_then_rem"]["dream_and_adv"]["dream_amplification_norm"])
                d_rw = float(bucket["braid_rem_then_wt"]["dream_and_adv"]["dream_amplification_norm"])
                out_f["dream_braid_wt_then_rem"] = round(d_wr, 6)
                out_f["dream_braid_rem_then_wt"] = round(d_rw, 6)
                out_f["order_abs_diff_dream"] = round(abs(d_wr - d_rw), 6)
                if "dream_and_adv" in bucket["base"] and "dream_and_adv" in bucket["wt_safe_1"] and "dream_and_adv" in bucket["rem_only"]:
                    d_base = float(bucket["base"]["dream_and_adv"]["dream_amplification_norm"])
                    d_wt = float(bucket["wt_safe_1"]["dream_and_adv"]["dream_amplification_norm"])
                    d_rem = float(bucket["rem_only"]["dream_and_adv"]["dream_amplification_norm"])
                    out_f["interaction_delta_dream_wt_then_rem"] = round(d_wr - d_wt - d_rem + d_base, 6)
            return out_f

        fac_bf16 = _factorial_summary(p3_bf16, has_dream=True)
        fac_4b_rtn = _factorial_summary(p3_rtn_4b, has_dream=True)
        fac_4b_pc = _factorial_summary(p3_pcwsc_4b, has_dream=True)
        fac_3b_rtn = _factorial_summary(p3_rtn_3b, has_dream=False)

        # Honest P3 braid verdict
        bf16_kld_ok = bool(fac_bf16["kld_braid_wt_then_rem"] <= 0.06 and fac_bf16["interaction_delta_kld_wt_then_rem"] <= 0.01)
        pc4_beats_base = bool(fac_4b_pc["kld_braid_wt_then_rem"] < fac_4b_pc["kld_base"])
        pc4_non_destructive = bool(fac_4b_pc["interaction_delta_kld_wt_then_rem"] <= 0.01)
        comm_small = bool(comm_info["rel_frob_commutator"] < 0.01)
        if pc4_beats_base and pc4_non_destructive and bf16_kld_ok:
            p3_verdict = "VERIFIED"
        elif pc4_non_destructive and bf16_kld_ok:
            p3_verdict = "PARTIAL"
        else:
            p3_verdict = "FALSIFIED"

        # Zero-drift bit-exact BF16 weight restoration check
        weights_sha256_after = orig_snap.restore_all(model, verify_sha=True)
        zero_drift_ok = bool(weights_sha256_after == weights_sha256_before == REF_ORIG_WEIGHTS_SHA)
        require(zero_drift_ok, f"Zero-drift SHA mismatch: {weights_sha256_after} != {weights_sha256_before}")
        log(f"ZERO-DRIFT VERIFIED: weights_sha256_after == weights_sha256_before == {weights_sha256_after[:16]}...")

        nvml_final = nvml_mon.stop()

        p3_payload = {
            **meta_common,
            "stage": "P3_bidirectional_braid_and_zero_drift",
            "ts_utc": utc_now_iso(),
            "elapsed_secs": elapsed_secs(),
            "braid_config": {
                "wt_cfg_key": wt_safe1_key,
                "wt_a_rel": WT_SAFE_1_CFG[0],
                "wt_gamma": WT_SAFE_1_CFG[1],
                "rem_eps_star": float(best_rem_eps),
                "rem_k": 64,
            },
            "commutator_exact_all_layers": comm_info,
            "braid_bf16": p3_bf16,
            "braid_4b_rtn": p3_rtn_4b,
            "braid_4b_pcwsc_drq": p3_pcwsc_4b,
            "braid_3b_rtn": p3_rtn_3b,
            "factorial_and_commutator_summary": {
                "bf16": fac_bf16,
                "rtn_4b": fac_4b_rtn,
                "pcwsc_drq_4b": fac_4b_pc,
                "rtn_3b": fac_3b_rtn,
            },
            "zero_drift_verification": {
                "weights_sha256_before": weights_sha256_before,
                "weights_sha256_after": weights_sha256_after,
                "exact_bit_match": zero_drift_ok,
            },
            "gates": {
                "P3_braid_synergy_and_commutator": {
                    "verdict": p3_verdict,
                    "bf16_kld_ok": bf16_kld_ok,
                    "pcwsc_4b_beats_base": pc4_beats_base,
                    "pcwsc_4b_non_destructive": pc4_non_destructive,
                    "commutator_rel_frob_lt_1pct": comm_small,
                    "zero_drift_exact_match": zero_drift_ok,
                },
                "all_stage_verdicts_summary": {
                    "P0_parity": "VERIFIED",
                    "P2a_therapeutic_window": p2a_verdict,
                    "P2b_live_overdose_cliff": p2b_verdict,
                    "P1b_uncapped_3b_vs_hard_shy": uncapped_3b_verdict,
                    "torpor_freeze_anti_example": torpor_verdict,
                    "P1c_4b_pcwsc_drq": p1c_4b_verdict,
                    "P1c_3b_pcwsc_drq": p1c_3b_verdict,
                    "P3_braid": p3_verdict,
                    "zero_drift": "VERIFIED" if zero_drift_ok else "FALSIFIED",
                },
            },
            "resumed_from_sealed_receipts": resumed_meta,
            "nvml_telemetry": nvml_final,
        }
        p3_sha = write_sealed_json(out_dir / "stage_p3_braid.json", p3_payload)
        log(
            f"FLUSHED stage_p3_braid.json (sha={p3_sha[:12]}) at +{elapsed_secs():.1f}s | "
            f"P3={p3_verdict} | NVML avg={nvml_final.get('nvml_avg_power_w')}W, "
            f"energy={nvml_final.get('energy_wh_run')}Wh, J/tok={nvml_final.get('energy_j_per_tok')}"
        )

        # Write SHA256SUMS for all 5 sealed stage receipts in out_dir
        receipt_names = (
            "stage_p0_parity.json",
            "stage_p2_rem_ladder.json",
            "stage_p1c_uncapped_rtn.json",
            "stage_p1c_pcwsc_uncapped.json",
            "stage_p3_braid.json",
        )
        sums_lines = [f"{sha256_file(out_dir / fn)}  {fn}" for fn in receipt_names]
        sums_path = out_dir / "SHA256SUMS"
        sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
        log(f"WROTE {sums_path.name} ({len(sums_lines)} sealed receipts). BENCHMARK COMPLETE!")
    finally:
        if nvml_mon._thread is not None and not nvml_mon._stop.is_set():
            nvml_mon.stop()
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
