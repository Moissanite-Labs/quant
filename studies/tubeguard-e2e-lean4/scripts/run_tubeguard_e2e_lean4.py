#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live Multi-Step Autoregressive TubeGuard Evaluation on Lean 4.36.0 + H6 Sleep-Margin Test.

Evaluates selective precision escalation directly on end-to-end formal theorem proving with live
`lean 4.36.0` + `leanchecker --fresh` (`[]` axioms, Pure-Init) verification on `test_eval_80`:
  - Stage 0 (Disjoint Dev Calibration Sweep): 16 stratified theorems from disjoint `val.jsonl`
    (zero overlap with `test_eval_80` or `cal_train_128`). Evaluates BF16 anchor
    (`PrincetonPLI/Goedel-Prover-V3`) vs quantized operating points (`siligoedel_v3_2_zs`,
    `nvfp4_e2m1_blk16`, `int3_g64_sym`, `int2_5_g64_sym`, plus `int2_g64_sym` fallback) under
    live `lean 4.36.0` + `leanchecker --fresh`, selects Q* per preregistered drop-power rule,
    and calibrates out-of-sample thresholds tau_10%, tau_5%, tau_H10% strictly on dev tokens.
  - Stage 1 (Full 80/80 Held-Out Greedy Pass@1):
      Arm A:  BF16 full-precision anchor
      Arm B:  Quantized Q* (0% escalation)
      Arm C:  TubeGuard-10% (strictly inference-observable quantized logit margin <= tau_10%)
      Arm C2: TubeGuard-5%  (strictly inference-observable quantized logit margin <= tau_5%)
      Arm D:  Random-10% matched-compute null (Bernoulli at exact empirical rate of Arm C)
      Arm E:  Entropy-10% matched-compute null (quantized Shannon entropy >= tau_H10%)
    Every candidate is graded live via `lean 4.36.0` + `leanchecker --fresh []`.
  - Stage 1b (H6 BF16 Reference Logits): Captures full-vocab BF16 teacher logits on `test_eval_80`
    gold proof tokens into host RAM while BF16 is still GPU-resident.
  - Stage 2 (Round-Robin Pass@k Extension, k=2..4 within wall-clock budget): Extends core 5 arms
    (A, B, C, D, E) with coupled-RNG stochastic rollouts (`T=0.6, top_p=0.95`), checkpointing &
    grading after every completed sample round (`Pass@2`, `Pass@3`, `Pass@4`).
  - Stage 3 (Direct H6 Test on `ahrazzle/SiliGoedel-V3.2`): Compares pre-sleep `V3.2` vs
    zero-training `WT-NREM + USWS-MLP` (`Arm 1`) on `test_eval_80` proof tokens against BF16
    teacher logits to test whether sleep consolidation widens normalized margin Delta / ||dz||_2.

Zero bare `assert` statements; real 10 Hz NVML power telemetry + verbatim disclaimer;
atomic checkpointing after every stage.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable "
    "variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

UPSTREAM_REPO = "PrincetonPLI/Goedel-Prover-V3"
UPSTREAM_REV = "a3c768ef80fa584bee63777bc68eecaf6c0858ca"
SILIGOEDEL_REPO = "ahrazzle/SiliGoedel-V3.2"
SILIGOEDEL_REV = "06726556b10be7b54156deba9d700dd6eeca2134"
V32_SLQW_SHA256 = "9780980f6acde724c7980aca23c158948084169069fae23caab4abb5475b4a73"
V32_LORA_SHA256 = "25f45194381028172e533663125a0dfa239f607dde94beda1ec1dcd839703b93"

GIB = 1024 * 1024 * 1024
START_MONO = time.monotonic()

THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCE_RE = re.compile(r"```(?:lean4|lean)?\s*\n(.*?)```", re.DOTALL)
MATHLIB_TACTIC_RE = re.compile(
    r"(?:^\s*import\s+(?:Mathlib|Aesop)\b|(?<![.\w])(?:ring|ring_nf|linarith|nlinarith|"
    r"norm_num|positivity|aesop|field_simp|polyrith|nia|lra|tauto|abel|group)\b)",
    re.MULTILINE,
)
SORRY_AXIOM_RE = re.compile(r"(?<![.\w])(?:sorry|admit|axiom|native_decide|Classical)\b")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def elapsed_s() -> float:
    return round(time.monotonic() - START_MONO, 2)


def log(msg: str) -> None:
    print(f"[{utc_now_iso()} | +{elapsed_s():7.1f}s] {msg}", flush=True)


def require(cond: bool, msg: str) -> None:
    if cond is not True:
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def write_sealed_json(path: Path, payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    sha = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    body["receipt_sha256"] = sha
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(body, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return sha


def write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return sha256_file(path)


# ---------------------------------------------------------------------------
# 1. Exact Statistical Primitives (Wilson CI, Exact McNemar, Holm, Wilcoxon, Bootstrap)
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    return round(p, 6), round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def exact_mcnemar(b: int, c: int) -> dict[str, Any]:
    """Exact binomial McNemar test on discordant pairs (b = A_only, c = B_only)."""
    require(b >= 0 and c >= 0, f"negative discordant counts: b={b}, c={c}")
    n = b + c
    if n == 0:
        return {
            "b_first_only": 0,
            "c_second_only": 0,
            "net_diff": 0,
            "p_two_sided": 1.0,
            "p_one_sided_first_gt_second": 1.0,
        }
    log_half_n = -n * math.log(2.0)

    def _binom_tail_le(k_max: int) -> float:
        lterms = [
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
            for i in range(k_max + 1)
        ]
        mx = max(lterms)
        return float(min(1.0, math.exp(mx) * sum(math.exp(lt - mx) for lt in lterms)))

    m = min(b, c)
    p_two = min(1.0, 2.0 * _binom_tail_le(m))
    # P(B >= b) = P(Bin(n, 0.5) <= c)
    p_one = _binom_tail_le(c)
    return {
        "b_first_only": int(b),
        "c_second_only": int(c),
        "net_diff": int(b - c),
        "p_two_sided": round(p_two, 12),
        "p_one_sided_first_gt_second": round(p_one, 12),
    }


def holm_bonferroni(pvals: Mapping[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error adjustment."""
    items = sorted(pvals.items(), key=lambda kv: (float(kv[1]), kv[0]))
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - idx))
        if val > running_max:
            running_max = val
        adj[key] = round(running_max, 12)
    return adj


def paired_wilcoxon_and_bootstrap(
    pre: np.ndarray,
    post: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Exact paired Wilcoxon signed-rank + paired bootstrap 95% CI on (post - pre)."""
    from scipy.stats import wilcoxon

    a = np.asarray(pre, dtype=np.float64)
    b = np.asarray(post, dtype=np.float64)
    require(a.shape == b.shape and a.ndim == 1, f"bad paired shapes: {a.shape} vs {b.shape}")
    n = int(a.size)
    if n == 0:
        return {"n": 0, "error": "empty"}
    diff = b - a
    nz = diff[diff != 0.0]
    n_pos = int(np.sum(diff > 0.0))
    n_neg = int(np.sum(diff < 0.0))
    n_zero = int(np.sum(diff == 0.0))

    if nz.size == 0:
        w_stat, p_two, p_gt = 0.0, 1.0, 1.0
    else:
        res_two = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        res_gt = wilcoxon(nz, alternative="greater", zero_method="wilcox")
        w_stat = float(res_two.statistic)
        p_two = float(res_two.pvalue)
        p_gt = float(res_gt.pvalue)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = diff[idx]
    boot_means = np.mean(boot_diffs, axis=1)
    boot_meds = np.median(boot_diffs, axis=1)
    mean_ci = np.quantile(boot_means, [0.025, 0.975])
    med_ci = np.quantile(boot_meds, [0.025, 0.975])

    std_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    cohen_dz = float(np.mean(diff) / std_d) if std_d > 1e-12 else 0.0
    rank_biserial = float((n_pos - n_neg) / max(n_pos + n_neg, 1))

    return {
        "n": n,
        "pre_mean": round(float(np.mean(a)), 6),
        "pre_median": round(float(np.median(a)), 6),
        "post_mean": round(float(np.mean(b)), 6),
        "post_median": round(float(np.median(b)), 6),
        "delta_mean": round(float(np.mean(diff)), 6),
        "delta_mean_boot_ci95": [round(float(mean_ci[0]), 6), round(float(mean_ci[1]), 6)],
        "delta_median": round(float(np.median(diff)), 6),
        "delta_median_boot_ci95": [round(float(med_ci[0]), 6), round(float(med_ci[1]), 6)],
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_zero": n_zero,
        "frac_positive": round(float(n_pos) / float(n), 6),
        "cohen_dz": round(cohen_dz, 6),
        "sign_balance": round(rank_biserial, 6),
        "wilcoxon_stat": round(w_stat, 4),
        "wilcoxon_p_two_sided": float(p_two),
        "wilcoxon_p_greater": float(p_gt),
    }


# ---------------------------------------------------------------------------
# 2. Compact GPU Nibble-Packed Quantized Linear Operators (4-bit Packed uint8)
# ---------------------------------------------------------------------------

E2M1_LUT_16: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
E2M1_POS_VALS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_POS_BOUNDS: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

INT3_LUT_16: tuple[float, ...] = (
    -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
)
INT2_5_LUT_16: tuple[float, ...] = (
    -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
)
INT2_LUT_16: tuple[float, ...] = (
    -1.5, -0.5, 0.5, 1.5, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
)


def _fp8_e4m3fn_byte_to_float(b: int) -> float:
    sign = -1.0 if ((b >> 7) & 1) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 0:
        return sign * (float(mant) / 8.0) * (2.0 ** -6)
    if exp == 15 and mant == 7:
        return float("nan")
    return sign * (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))


FP8_POS_LUT_128: tuple[float, ...] = tuple(
    0.0 if b == 0 else _fp8_e4m3fn_byte_to_float(b) for b in range(127)
) + (0.0,)


class PackedNibbleLinear:
    """Compact 4-bit nibble-packed GPU-resident quantized linear layer (0.5 B/param + group scales).

    Supports:
      - `nvfp4_e2m1_blk16`: 4-bit E2M1 codes + E4M3FN uint8 block-16 scales (4.5 bpw nominal)
      - `int3_g64_sym`:     7-level symmetric {-3..3} + BF16 group-64 scales (3.25 bpw effective)
      - `int2_5_g64_sym`:   6-level symmetric {-2.5..2.5} + BF16 group-64 scales (2.83 bpw effective)
      - `int2_g64_sym`:     4-level symmetric {-1.5..1.5} + BF16 group-64 scales (2.25 bpw effective)
    """

    def __init__(
        self,
        packed_u8: torch.Tensor,
        scales: torch.Tensor,
        shape: tuple[int, int],
        scheme: str,
        group_size: int,
        scale_is_fp8: bool,
    ) -> None:
        self.packed_u8 = packed_u8          # uint8 [M, K // 2]
        self.scales = scales                # uint8 or bfloat16 [M, K // group_size]
        self.shape = (int(shape[0]), int(shape[1]))
        self.scheme = str(scheme)
        self.group_size = int(group_size)
        self.scale_is_fp8 = bool(scale_is_fp8)
        self.dtype = torch.bfloat16

    def nbytes_gpu(self) -> int:
        return int(self.packed_u8.numel() * self.packed_u8.element_size()) + int(
            self.scales.numel() * self.scales.element_size()
        )

    @classmethod
    def from_weight(
        cls,
        w: torch.Tensor,
        scheme: str,
        *,
        row_chunk: int = 16384,
    ) -> "PackedNibbleLinear":
        require(w.ndim == 2, f"expected 2D weight, got {tuple(w.shape)}")
        m_rows, k_cols = int(w.shape[0]), int(w.shape[1])
        dev = w.device

        if scheme == "nvfp4_e2m1_blk16":
            grp = 16
            scale_is_fp8 = True
        elif scheme in ("int3_g64_sym", "int2_5_g64_sym", "int2_g64_sym"):
            grp = 64
            scale_is_fp8 = False
        else:
            raise RuntimeError(f"unsupported quant scheme: {scheme!r}")

        require(k_cols % grp == 0 and k_cols % 2 == 0, f"K={k_cols} not divisible by grp={grp}")
        n_grp = k_cols // grp
        packed_out = torch.empty((m_rows, k_cols // 2), dtype=torch.uint8, device=dev)
        scales_out = torch.empty(
            (m_rows, n_grp),
            dtype=(torch.uint8 if scale_is_fp8 else torch.bfloat16),
            device=dev,
        )

        pos_fp8 = torch.tensor(FP8_POS_LUT_128[1:127], dtype=torch.float32, device=dev) if scale_is_fp8 else None
        e2m1_bounds = torch.tensor(E2M1_POS_BOUNDS, dtype=torch.float32, device=dev) if scale_is_fp8 else None

        with torch.no_grad():
            for r0 in range(0, m_rows, row_chunk):
                r1 = min(m_rows, r0 + row_chunk)
                nr = r1 - r0
                wf = w[r0:r1].to(torch.float32).reshape(nr, n_grp, grp)

                if scheme == "nvfp4_e2m1_blk16":
                    amax = wf.abs().amax(dim=-1).clamp(min=1e-12)
                    s_raw = (amax / 6.0).clamp(min=float(pos_fp8[0].item()), max=448.0)
                    idx_hi = torch.searchsorted(pos_fp8, s_raw).clamp(min=0, max=125)
                    idx_lo = (idx_hi - 1).clamp(min=0)
                    v_lo = pos_fp8[idx_lo]
                    v_hi = pos_fp8[idx_hi]
                    use_hi = (v_hi - s_raw) < (s_raw - v_lo)
                    sb = (torch.where(use_hi, idx_hi, idx_lo) + 1).to(torch.uint8)
                    sc = pos_fp8[(sb.long() - 1)].unsqueeze(-1)
                    scales_out[r0:r1] = sb
                    norm_w = wf / sc
                    sign_bit = (norm_w < 0.0).to(torch.uint8) << 3
                    mag_idx = torch.bucketize(norm_w.abs(), e2m1_bounds).to(torch.uint8)
                    codes = (sign_bit | mag_idx).reshape(nr, k_cols)

                elif scheme == "int3_g64_sym":
                    amax = wf.abs().amax(dim=-1).clamp(min=1e-12)
                    sc = (amax / 3.0).to(torch.bfloat16)
                    scales_out[r0:r1] = sc
                    sc_f = sc.to(torch.float32).clamp(min=1e-12).unsqueeze(-1)
                    q = torch.round(wf / sc_f).clamp(-3.0, 3.0).to(torch.int64)
                    codes = (q + 3).to(torch.uint8).reshape(nr, k_cols)

                elif scheme == "int2_5_g64_sym":
                    # 6-level symmetric mid-riser {-2.5, -1.5, -0.5, 0.5, 1.5, 2.5}
                    amax = wf.abs().amax(dim=-1).clamp(min=1e-12)
                    sc = (amax / 2.5).to(torch.bfloat16)
                    scales_out[r0:r1] = sc
                    sc_f = sc.to(torch.float32).clamp(min=1e-12).unsqueeze(-1)
                    idx_q = torch.floor(wf / sc_f + 3.0).clamp(0.0, 5.0).to(torch.uint8)
                    codes = idx_q.reshape(nr, k_cols)

                else:  # int2_g64_sym: 4-level {-1.5, -0.5, 0.5, 1.5} with 0.85 clipping
                    amax = wf.abs().amax(dim=-1).clamp(min=1e-12)
                    sc = ((amax * 0.85) / 1.5).to(torch.bfloat16)
                    scales_out[r0:r1] = sc
                    sc_f = sc.to(torch.float32).clamp(min=1e-12).unsqueeze(-1)
                    idx_q = torch.floor(wf / sc_f + 2.0).clamp(0.0, 3.0).to(torch.uint8)
                    codes = idx_q.reshape(nr, k_cols)

                lo = codes[:, 0::2] & 0x0F
                hi = (codes[:, 1::2] & 0x0F) << 4
                packed_out[r0:r1] = lo | hi

        return cls(packed_out, scales_out, (m_rows, k_cols), scheme, grp, scale_is_fp8)


UNIFORM_NIBBLE_OFFSET: dict[str, float] = {
    "int3_g64_sym": 3.0,
    "int2_5_g64_sym": 2.5,
    "int2_g64_sym": 1.5,
}


def _dequant_nibble_uniform_eager(
    pk_u8: torch.Tensor,
    scales_bf16: torch.Tensor,
    zero_offset: float,
    group_size: int,
) -> torch.Tensor:
    nr = pk_u8.shape[0]
    k_cols = pk_u8.shape[1] * 2
    n_grp = k_cols // group_size
    lo = (pk_u8 & 0x0F).to(torch.bfloat16) - zero_offset
    hi = (pk_u8 >> 4).to(torch.bfloat16) - zero_offset
    w = torch.stack((lo, hi), dim=-1).reshape(nr, n_grp, group_size)
    return (w * scales_bf16.unsqueeze(-1)).reshape(nr, k_cols)


def _dequant_nibble_nvfp4_eager(
    pk_u8: torch.Tensor,
    scales_u8: torch.Tensor,
    lut_bf16: torch.Tensor,
    fp8_lut_bf16: torch.Tensor,
) -> torch.Tensor:
    nr = pk_u8.shape[0]
    k_cols = pk_u8.shape[1] * 2
    n_grp = k_cols // 16
    lo = lut_bf16[(pk_u8 & 0x0F).to(torch.int64)]
    hi = lut_bf16[(pk_u8 >> 4).to(torch.int64)]
    w = torch.stack((lo, hi), dim=-1).reshape(nr, n_grp, 16)
    sc = fp8_lut_bf16[scales_u8.to(torch.int64)]
    return (w * sc.unsqueeze(-1)).reshape(nr, k_cols)


def _dequant_d4_eager(
    codes_u8: torch.Tensor,
    scale_bytes_u8: torch.Tensor,
    cb_bf16: torch.Tensor,
    pos_lut_bf16: torch.Tensor,
) -> torch.Tensor:
    m_rows = codes_u8.shape[0]
    n_g = codes_u8.shape[1]
    sc = pos_lut_bf16[scale_bytes_u8.to(torch.int64)]
    w_rot = F.embedding(codes_u8.to(torch.int64), cb_bf16)
    return (w_rot * sc.unsqueeze(-1).unsqueeze(-1)).reshape(m_rows, n_g * 64)


_COMPILED_DEQUANT_CACHE: dict[str, Any] = {}
_COMPILED_DEQUANT_WARMED: set[str] = set()


def _run_compiled_dequant(name: str, eager_fn: Any, use_cuda_compile: bool, *args: Any) -> torch.Tensor:
    if not use_cuda_compile:
        return eager_fn(*args)
    fn = _COMPILED_DEQUANT_CACHE.get(name)
    if fn is None:
        try:
            fn = torch.compile(eager_fn, dynamic=True)
        except Exception as exc:
            log(f"[warn] torch.compile setup failed for {name}: {exc}; falling back to eager")
            fn = eager_fn
        _COMPILED_DEQUANT_CACHE[name] = fn
    if name not in _COMPILED_DEQUANT_WARMED:
        try:
            out = fn(*args)
            _COMPILED_DEQUANT_WARMED.add(name)
            return out
        except Exception as exc:
            log(f"[warn] torch.compile runtime failed for {name}: {exc}; falling back to eager")
            _COMPILED_DEQUANT_CACHE[name] = eager_fn
            _COMPILED_DEQUANT_WARMED.add(name)
            return eager_fn(*args)
    return fn(*args)


def dequant_packed_nibble_to_bf16(
    p: PackedNibbleLinear,
    luts_bf16: Mapping[str, torch.Tensor],
    fp8_lut_bf16: torch.Tensor,
    *,
    row_chunk: int = 32768,
) -> torch.Tensor:
    """Materialize exact dequantized BF16 matrix bit-for-bit identical to linear_packed_nibble."""
    m_rows, k_cols = p.shape
    out = torch.empty((m_rows, k_cols), dtype=torch.bfloat16, device=p.packed_u8.device)
    is_unif = p.scheme in UNIFORM_NIBBLE_OFFSET
    z_off = UNIFORM_NIBBLE_OFFSET.get(p.scheme, 0.0)
    lut = luts_bf16[p.scheme]
    for r0 in range(0, m_rows, row_chunk):
        r1 = min(m_rows, r0 + row_chunk)
        if is_unif:
            out[r0:r1] = _dequant_nibble_uniform_eager(p.packed_u8[r0:r1], p.scales[r0:r1], z_off, p.group_size)
        else:
            out[r0:r1] = _dequant_nibble_nvfp4_eager(p.packed_u8[r0:r1], p.scales[r0:r1], lut, fp8_lut_bf16)
    return out


def linear_packed_nibble(
    x: torch.Tensor,
    p: PackedNibbleLinear,
    luts_bf16: Mapping[str, torch.Tensor],
    fp8_lut_bf16: torch.Tensor,
    *,
    row_chunk: int = 16384,
    use_compile: bool = True,
) -> torch.Tensor:
    """Fast GPU dequant+matmul for PackedNibbleLinear (Triton-fused on CUDA, bounded VRAM)."""
    m_rows, _k_cols = p.shape
    lut = luts_bf16[p.scheme]
    x_bf = x.to(torch.bfloat16)
    is_unif = p.scheme in UNIFORM_NIBBLE_OFFSET
    z_off = UNIFORM_NIBBLE_OFFSET.get(p.scheme, 0.0)
    on_cuda = bool(use_compile and p.packed_u8.is_cuda)

    def _chunk_linear(r0: int, r1: int) -> torch.Tensor:
        if is_unif:
            w_dq = _run_compiled_dequant(
                f"nibble_unif_{p.scheme}",
                _dequant_nibble_uniform_eager,
                on_cuda,
                p.packed_u8[r0:r1],
                p.scales[r0:r1],
                z_off,
                p.group_size,
            )
        else:
            w_dq = _run_compiled_dequant(
                f"nibble_fp4_{p.scheme}",
                _dequant_nibble_nvfp4_eager,
                on_cuda,
                p.packed_u8[r0:r1],
                p.scales[r0:r1],
                lut,
                fp8_lut_bf16,
            )
        return F.linear(x_bf, w_dq)

    if m_rows <= row_chunk:
        return _chunk_linear(0, m_rows).to(x.dtype)
    outs = [_chunk_linear(r0, min(m_rows, r0 + row_chunk)) for r0 in range(0, m_rows, row_chunk)]
    return torch.cat(outs, dim=-1).to(x.dtype)


def linear_packed_d4_fast(
    x: torch.Tensor,
    p: Any,
    cb_bf16: torch.Tensor,
    pos_lut_bf16: torch.Tensor,
    h64_bf16: torch.Tensor,
    *,
    use_compile: bool = True,
) -> torch.Tensor:
    """Triton-fused D4+H64 dequant+matmul on CUDA (eager fallback on CPU)."""
    x_rot = torch.matmul(x.to(dtype=cb_bf16.dtype).reshape(-1, 64), h64_bf16).reshape(x.shape)
    on_cuda = bool(use_compile and p.codes.is_cuda)
    w_rot = _run_compiled_dequant(
        "d4_core",
        _dequant_d4_eager,
        on_cuda,
        p.codes,
        p.scale_bytes,
        cb_bf16,
        pos_lut_bf16,
    )
    return F.linear(x_rot, w_rot).to(x.dtype)


# ---------------------------------------------------------------------------
# 3. Exact Lazy-Catchup Qwen3.5 Subclass (Fixes Multi-Token Cached conv1d + SDPA!)
# ---------------------------------------------------------------------------

def build_lazy_catchup_model_class(base_cls: type, packed_d4_cls: type, linear_d4_fn: Any) -> type:
    """Create Qwen35TextModelLazyCatchup subclass with exact multi-token catchup & nibble weights."""

    class Qwen35TextModelLazyCatchup(base_cls):  # type: ignore[misc,valid-type]
        def __init__(self, arch: Any, sd: dict[str, Any], device: str) -> None:
            super().__init__(arch, sd, device)
            self._nibble_luts_bf16: dict[str, torch.Tensor] = {
                "nvfp4_e2m1_blk16": torch.tensor(E2M1_LUT_16, dtype=torch.bfloat16, device=self.device),
                "int3_g64_sym": torch.tensor(INT3_LUT_16, dtype=torch.bfloat16, device=self.device),
                "int2_5_g64_sym": torch.tensor(INT2_5_LUT_16, dtype=torch.bfloat16, device=self.device),
                "int2_g64_sym": torch.tensor(INT2_LUT_16, dtype=torch.bfloat16, device=self.device),
            }
            self._nibble_fp8_lut_bf16 = torch.tensor(FP8_POS_LUT_128, dtype=torch.bfloat16, device=self.device)
            self.forward_call_count: int = 0
            self.forward_token_count: int = 0

        def _lin(self, x: Any, key: str) -> Any:
            w = self.sd[key]
            if isinstance(w, PackedNibbleLinear):
                y = linear_packed_nibble(x, w, self._nibble_luts_bf16, self._nibble_fp8_lut_bf16)
            elif isinstance(w, packed_d4_cls):
                y = linear_packed_d4_fast(x, w, self._d4_cb_bf16, self._fp8_pos_lut_bf16, self._h64_bf16)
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
            caches: dict[str, Any] | None,
            pad_mask: Any | None,
            return_states_only: bool = False,
        ) -> tuple[Any, Any | None, Any | None]:
            # Exact incremental conv1d when caches["conv"][l_idx] exists AND seq_len >= 1!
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

                c_st = caches["conv"][l_idx]  # (B, C, k_sz)
                # Prepend last (k_sz - 1) cached frames so conv1d output has exact length seq_len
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
            caches: dict[str, Any] | None,
            attn_mask: Any | None,
            return_kv_only: bool = False,
        ) -> tuple[Any, Any | None, Any | None]:
            # Exact shifted causal mask when caches["kv"][l_idx] exists AND seq_len > 1!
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
            caches: dict[str, Any] | None = None,
            use_checkpoint: bool = False,
            pad_mask: Any | None = None,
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

    return Qwen35TextModelLazyCatchup


# ---------------------------------------------------------------------------
# 4. Dual-Model Live Autoregressive Escalation Engine (Zero BF16 Peeking!)
# ---------------------------------------------------------------------------

def _quantized_margin_and_entropy(logits_1d: torch.Tensor) -> tuple[float, float]:
    """Strictly inference-observable quantized margin Delta = z_(1) - z_(2) and Shannon entropy H(p)."""
    lf = logits_1d.float()
    top2 = torch.topk(lf, k=2, dim=-1).values
    margin = float((top2[0] - top2[1]).item())
    log_p = F.log_softmax(lf, dim=-1)
    probs = log_p.exp()
    ent = float((-(probs * log_p).sum()).item())
    return margin, ent


class CausalBudgetController:
    """Strictly causal, inference-observable escalation controller (ZERO BF16 / future peeking).

    Takes scalar quantized uncertainty score `u_t` (`-margin_q` for TubeGuard; `+entropy_q` for
    Entropy) computed ONLY from the quantized model's logits at step t, and decides escalation using
    ONLY past quantized scores `u_0..u_{t-1}` (sliding window) + cumulative escalation rate, seeded
    with disjoint dev threshold `init_thresh` during warmup. Guarantees empirical rate <= hard_cap
    even under severe on-trajectory margin shift.
    """

    def __init__(
        self,
        *,
        target_rate: float,
        hard_cap: float,
        init_thresh: float,
        kp: float = 1.5,
        window_size: int = 2048,
        warmup_steps: int = 32,
    ) -> None:
        self.target_rate = float(target_rate)
        self.hard_cap = float(hard_cap)
        self.init_thresh = float(init_thresh)
        self.kp = float(kp)
        self.window_size = int(window_size)
        self.warmup_steps = int(warmup_steps)
        self._hist: deque[float] = deque(maxlen=self.window_size)
        self.steps: int = 0
        self.escalated: int = 0
        self.thresholds_used: list[float] = []

    def decide_and_update(self, u_t: float) -> bool:
        if len(self._hist) < self.warmup_steps:
            tau = self.init_thresh
            warmup_cap_n = max(1, int(math.ceil(self.hard_cap * float(self.warmup_steps))))
            esc = bool(u_t >= tau) and (self.escalated < warmup_cap_n)
        else:
            r_so_far = float(self.escalated) / float(max(self.steps, 1))
            q_eff = max(
                0.0,
                min(1.25 * self.target_rate, self.target_rate - self.kp * (r_so_far - self.target_rate)),
            )
            if q_eff <= 0.0:
                tau = float("inf")
                esc = False
            elif q_eff >= 1.0:
                tau = float("-inf")
                esc = True
            else:
                hist_arr = np.fromiter(self._hist, dtype=np.float64, count=len(self._hist))
                tau = float(np.quantile(hist_arr, 1.0 - q_eff))
                esc = bool(u_t >= tau)
            if esc:
                max_allowed = int(math.floor(self.hard_cap * float(self.steps + 1) + 1e-9))
                if (self.escalated + 1) > max_allowed:
                    esc = False

        self.steps += 1
        if esc:
            self.escalated += 1
        self._hist.append(float(u_t))
        if math.isfinite(tau):
            self.thresholds_used.append(tau)
        return esc

    def summary(self) -> dict[str, Any]:
        taus = np.asarray(self.thresholds_used, dtype=np.float64) if self.thresholds_used else np.array([], dtype=np.float64)
        return {
            "mode": "causal_online_pi_quantile_budget_locked",
            "target_rate": self.target_rate,
            "hard_cap": self.hard_cap,
            "init_thresh": round(self.init_thresh, 6),
            "kp": self.kp,
            "window_size": self.window_size,
            "warmup_steps": self.warmup_steps,
            "steps": self.steps,
            "escalated": self.escalated,
            "empirical_rate": round(float(self.escalated) / float(max(self.steps, 1)), 6),
            "tau_median": round(float(np.median(taus)), 6) if taus.size > 0 else None,
            "tau_final": round(float(taus[-1]), 6) if taus.size > 0 else None,
            "tau_min": round(float(np.min(taus)), 6) if taus.size > 0 else None,
            "tau_max": round(float(np.max(taus)), 6) if taus.size > 0 else None,
        }


def generate_batch_escalated(
    *,
    model_q: Any,
    model_fp: Any | None,
    prompts_ids: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Sequence[int],
    policy: str,
    margin_threshold: float | None = None,
    entropy_threshold: float | None = None,
    random_rate: float | None = None,
    budget_controller: CausalBudgetController | None = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seeds: Sequence[int] | None = None,
    policy_seeds: Sequence[int] | None = None,
    pad_id: int = 248044,
    record_step_stats: bool = False,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Live autoregressive decoding with lazy-catchup exact BF16 Tier-2 escalation.

    Policies:
      - `none`:      0% escalation (model_fp never invoked)
      - `always`:    100% escalation (bit-exact BF16 anchor)
      - `tubeguard`: escalate on low quantized margin (static or CausalBudgetController; ZERO BF16 peeking)
      - `entropy`:   escalate on high quantized entropy (static or CausalBudgetController; ZERO BF16 peeking)
      - `random`:    escalate iff seeded Bernoulli(random_rate) fires (matched-compute null)
    """
    from siligoedel_v32b_core import sample_next_token_coupled

    require(policy in ("none", "always", "tubeguard", "entropy", "random"), f"bad policy: {policy}")
    if policy != "none":
        require(model_fp is not None, f"policy={policy} requires model_fp")
    if policy == "tubeguard" and budget_controller is None:
        require(margin_threshold is not None and math.isfinite(margin_threshold), "bad margin_threshold")
    if policy == "entropy" and budget_controller is None:
        require(entropy_threshold is not None and math.isfinite(entropy_threshold), "bad entropy_threshold")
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

    sample_rngs: list[torch.Generator] = []
    pol_rngs: list[torch.Generator] = []
    for i in range(bsz):
        g = torch.Generator(device="cpu")
        s_i = int(seeds[i]) if seeds is not None else (42 + i)
        g.manual_seed(s_i & 0x7FFFFFFF)
        sample_rngs.append(g)

        gp = torch.Generator(device="cpu")
        ps_i = int(policy_seeds[i]) if policy_seeds is not None else (77777 + s_i * 13)
        gp.manual_seed(ps_i & 0x7FFFFFFF)
        pol_rngs.append(gp)

    caches_q: dict[str, Any] = {"pos": 0, "kv": {}, "gdn": {}, "conv": {}}
    caches_fp: list[dict[str, Any]] = [{"pos": 0, "kv": {}, "gdn": {}, "conv": {}} for _ in range(bsz)]
    fp_synced_pos = [0] * bsz

    gens: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz

    total_steps = 0
    escalated_steps = 0
    escalated_token_changed = 0
    fp_catchup_calls = 0
    fp_catchup_tokens = 0
    per_seq_steps = [0] * bsz
    per_seq_esc = [0] * bsz
    per_seq_changed = [0] * bsz
    recorded_margins: list[float] = []
    recorded_entropies: list[float] = []

    def _step_select(i: int, q_row: torch.Tensor) -> int:
        nonlocal total_steps, escalated_steps, escalated_token_changed, fp_catchup_calls, fp_catchup_tokens

        need_stats = record_step_stats or (policy in ("tubeguard", "entropy"))
        if need_stats:
            q_margin, q_ent = _quantized_margin_and_entropy(q_row)
            if record_step_stats:
                recorded_margins.append(q_margin)
                recorded_entropies.append(q_ent)
        else:
            q_margin, q_ent = 0.0, 0.0

        # Strictly inference-observable escalation decision (ZERO BF16 peeking!)
        if policy == "none":
            esc = False
        elif policy == "always":
            esc = True
        elif policy == "tubeguard":
            if budget_controller is not None:
                esc = budget_controller.decide_and_update(-q_margin)
            else:
                esc = bool(q_margin <= float(margin_threshold))
        elif policy == "entropy":
            if budget_controller is not None:
                esc = budget_controller.decide_and_update(q_ent)
            else:
                esc = bool(q_ent >= float(entropy_threshold))
        else:  # random
            u = float(torch.rand((), generator=pol_rngs[i], dtype=torch.float64).item())
            esc = bool(u < float(random_rate))

        total_steps += 1
        per_seq_steps[i] += 1

        if esc:
            escalated_steps += 1
            per_seq_esc[i] += 1
            # Lazy-catchup exact BF16 forward for sequence i ONLY
            seq_toks = list(prompts_ids[i]) + gens[i]
            cur_len = len(seq_toks)
            delta_ids = seq_toks[fp_synced_pos[i] : cur_len]
            require(len(delta_ids) >= 1, f"empty catchup delta at seq={i} synced={fp_synced_pos[i]} cur={cur_len}")
            fp_in = torch.tensor([delta_ids], dtype=torch.int64, device=dev)
            fp_row = model_fp.forward(fp_in, caches=caches_fp[i], last_only=True)[0, 0, :]
            fp_synced_pos[i] = cur_len
            fp_catchup_calls += 1
            fp_catchup_tokens += len(delta_ids)

            if int(fp_row.argmax(dim=-1).item()) != int(q_row.argmax(dim=-1).item()):
                escalated_token_changed += 1
                per_seq_changed[i] += 1
            chosen = fp_row
        else:
            chosen = q_row

        return sample_next_token_coupled(chosen, temperature=temperature, top_p=top_p, rng=sample_rngs[i])

    with torch.no_grad():
        q_logits = model_q.forward(
            inp,
            caches=caches_q,
            pad_mask=(pmask if use_pad else None),
            last_only=True,
        )[:, 0, :]

        nxt_tokens: list[int] = []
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

    meta: dict[str, Any] = {
        "total_steps": total_steps,
        "escalated_steps": escalated_steps,
        "escalated_token_changed": escalated_token_changed,
        "fp_catchup_calls": fp_catchup_calls,
        "fp_catchup_tokens": fp_catchup_tokens,
        "per_seq_steps": per_seq_steps,
        "per_seq_esc": per_seq_esc,
        "per_seq_changed": per_seq_changed,
    }
    if record_step_stats:
        meta["margins"] = recorded_margins
        meta["entropies"] = recorded_entropies
    return gens, meta


# ---------------------------------------------------------------------------
# 5. Deterministic Lean 4.36.0 + `leanchecker --fresh` Grader (Pure-Init)
# ---------------------------------------------------------------------------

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
    rec_by_id: Mapping[str, dict[str, Any]],
    prefix_cache: Any,
    lean_bin: str,
    leanchecker_bin: str,
    verify_workers: int = 8,
    lean_timeout_s: float = 20.0,
    leanchecker_timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Grade candidate proofs live via Lean 4.36.0 + `leanchecker --fresh` (`[]` axioms)."""
    from sgq4_lean_verifier import verify_proofs_batch

    t0 = time.monotonic()
    extracted_list: list[str] = []
    unique_pairs: list[tuple[dict[str, Any], str]] = []
    unique_idx: dict[tuple[str, str], int] = {}
    row_to_unique: list[int] = []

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

    groups: dict[str, list[dict[str, Any]]] = {}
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
            "sample_index": int(row.get("sample_index", 0)),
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

    summary_by_arm: dict[str, Any] = {}
    for gk in sorted(groups.keys()):
        items = groups[gk]
        by_rec: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            by_rec.setdefault(it["record_id"], []).append(it)
        n_thm = len(by_rec)
        n_att = len(items)
        pass1_ids = sorted(
            rid for rid, rlist in by_rec.items() if any(x["sample_index"] == 0 and x["verified"] for x in rlist)
        )
        passk_ids = sorted(rid for rid, rlist in by_rec.items() if any(x["verified"] for x in rlist))
        verif_att = sum(1 for x in items if x["verified"])
        rej_att = n_att - verif_att

        by_mod: dict[str, dict[str, int]] = {}
        for rid, rlist in by_rec.items():
            mid = rlist[0]["module_id"]
            st = by_mod.setdefault(mid, {"total": 0, "pass1": 0, "passk": 0})
            st["total"] += 1
            if any(x["sample_index"] == 0 and x["verified"] for x in rlist):
                st["pass1"] += 1
            if any(x["verified"] for x in rlist):
                st["passk"] += 1

        p1_rate, p1_lo, p1_hi = wilson_ci(len(pass1_ids), n_thm)
        pk_rate, pk_lo, pk_hi = wilson_ci(len(passk_ids), n_thm)

        summary_by_arm[gk] = {
            "n_theorems": n_thm,
            "n_attempts": n_att,
            "k_per_theorem": round(n_att / max(n_thm, 1), 2),
            "pass_at_1_count": len(pass1_ids),
            "pass_at_1_rate": p1_rate,
            "pass_at_1_ci95": [p1_lo, p1_hi],
            "pass_at_k_count": len(passk_ids),
            "pass_at_k_rate": pk_rate,
            "pass_at_k_ci95": [pk_lo, pk_hi],
            "verified_attempts": verif_att,
            "attempt_pass_rate": round(verif_att / max(n_att, 1), 6),
            "compiler_rejected_count": rej_att,
            "tactic_loop_rejected_count": sum(1 for x in items if (not x["verified"]) and x["tactic_loop"]),
            "mathlib_hallucination_rejected_count": sum(
                1 for x in items if (not x["verified"]) and x["mathlib_hallucination"]
            ),
            "truncated_rejected_count": sum(1 for x in items if (not x["verified"]) and x["truncated"]),
            "sorry_or_axiom_rejected_count": sum(1 for x in items if (not x["verified"]) and x["sorry_or_axiom"]),
            "mean_gen_tokens": round(sum(x["n_gen_tokens"] for x in items) / max(n_att, 1), 2),
            "error_code_counts": dict(sorted(Counter(x["error_code"] for x in items).items())),
            "by_module": dict(sorted(by_mod.items())),
            "pass1_record_ids": pass1_ids,
            "solved_record_ids": passk_ids,
        }

    return {
        "grading_wall_secs": round(time.monotonic() - t0, 2),
        "unique_pairs_verified": len(unique_pairs),
        "total_rows_graded": len(rows),
        "total_axiom_violations": axiom_violations,
        "summary_by_arm": summary_by_arm,
    }


# ---------------------------------------------------------------------------
# 6. CPU Self-Test (Bit-Exact Catchup, Nibble Quant, Zero-Peeking, Lean 4.36 Smoke)
# ---------------------------------------------------------------------------

def run_cpu_selftest(
    *,
    core_dir: Path,
    sgq4_dir: Path | None = None,
    lean_bin: str | None = None,
    leanchecker_bin: str | None = None,
) -> None:
    if str(core_dir) not in sys.path:
        sys.path.insert(0, str(core_dir))
    from siligoedel_v32b_core import GoedelArch, PackedD4Linear, Qwen35TextModel, linear_packed_d4

    log("Running CPU self-test (lazy catchup, nibble quant, zero-peeking, stats) ...")
    torch.manual_seed(20261214)

    # 1. PackedNibbleLinear pack/unpack sanity across all 4 schemes
    w_test = torch.randn((32, 128), dtype=torch.bfloat16) * 0.25
    x_test = torch.randn((2, 5, 128), dtype=torch.bfloat16) * 0.5
    luts = {
        "nvfp4_e2m1_blk16": torch.tensor(E2M1_LUT_16, dtype=torch.bfloat16),
        "int3_g64_sym": torch.tensor(INT3_LUT_16, dtype=torch.bfloat16),
        "int2_5_g64_sym": torch.tensor(INT2_5_LUT_16, dtype=torch.bfloat16),
        "int2_g64_sym": torch.tensor(INT2_LUT_16, dtype=torch.bfloat16),
    }
    fp8_lut = torch.tensor(FP8_POS_LUT_128, dtype=torch.bfloat16)
    ref_y = F.linear(x_test, w_test).float()
    prev_rel = None
    for sc in ("nvfp4_e2m1_blk16", "int3_g64_sym", "int2_5_g64_sym", "int2_g64_sym"):
        pk = PackedNibbleLinear.from_weight(w_test, sc)
        y_q = linear_packed_nibble(x_test, pk, luts, fp8_lut, row_chunk=16, use_compile=False).float()
        w_unp = dequant_packed_nibble_to_bf16(pk, luts, fp8_lut, row_chunk=16)
        y_unp = F.linear(x_test, w_unp).float()
        unp_diff = float((y_q - y_unp).abs().max().item())
        require(unp_diff == 0.0, f"scheme {sc} unpacked != packed: max_diff={unp_diff}")
        rel_err = float((y_q - ref_y).norm().item() / max(float(ref_y.norm().item()), 1e-8))
        require(math.isfinite(rel_err) and rel_err < 0.45, f"scheme {sc} rel_err too high: {rel_err}")
        if prev_rel is not None and sc == "int2_g64_sym":
            require(rel_err > 0.05, f"expected non-trivial INT2 error, got {rel_err}")
        prev_rel = rel_err

    # 2. Exact multi-chunk lazy-catchup parity on hybrid Qwen3.5 (linear_attention + full_attention)
    LazyCls = build_lazy_catchup_model_class(Qwen35TextModel, PackedD4Linear, linear_packed_d4)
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
    sd_fp: dict[str, Any] = {
        "model.language_model.embed_tokens.weight": torch.randn(96, 64) * 0.1,
        "model.language_model.norm.weight": torch.randn(64) * 0.05,
        "lm_head.weight": torch.randn(96, 64) * 0.1,
        "model.language_model.layers.0.input_layernorm.weight": torch.randn(64) * 0.05,
        "model.language_model.layers.0.post_attention_layernorm.weight": torch.randn(64) * 0.05,
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn(128, 64) * 0.1,
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": torch.randn(64, 64) * 0.1,
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": torch.randn(4, 64) * 0.1,
        "model.language_model.layers.0.linear_attn.in_proj_b.weight": torch.randn(4, 64) * 0.1,
        "model.language_model.layers.0.linear_attn.conv1d.weight": torch.randn(128, 1, 4) * 0.1,
        "model.language_model.layers.0.linear_attn.A_log": torch.randn(4) * 0.1,
        "model.language_model.layers.0.linear_attn.dt_bias": torch.randn(4) * 0.1,
        "model.language_model.layers.0.linear_attn.norm.weight": torch.ones(16),
        "model.language_model.layers.0.linear_attn.out_proj.weight": torch.randn(64, 64) * 0.1,
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.randn(128, 64) * 0.1,
        "model.language_model.layers.0.mlp.up_proj.weight": torch.randn(128, 64) * 0.1,
        "model.language_model.layers.0.mlp.down_proj.weight": torch.randn(64, 128) * 0.1,
        "model.language_model.layers.1.input_layernorm.weight": torch.randn(64) * 0.05,
        "model.language_model.layers.1.post_attention_layernorm.weight": torch.randn(64) * 0.05,
        "model.language_model.layers.1.self_attn.q_proj.weight": torch.randn(128, 64) * 0.1,
        "model.language_model.layers.1.self_attn.k_proj.weight": torch.randn(32, 64) * 0.1,
        "model.language_model.layers.1.self_attn.v_proj.weight": torch.randn(32, 64) * 0.1,
        "model.language_model.layers.1.self_attn.q_norm.weight": torch.randn(16) * 0.05,
        "model.language_model.layers.1.self_attn.k_norm.weight": torch.randn(16) * 0.05,
        "model.language_model.layers.1.self_attn.o_proj.weight": torch.randn(64, 64) * 0.1,
        "model.language_model.layers.1.mlp.gate_proj.weight": torch.randn(128, 64) * 0.1,
        "model.language_model.layers.1.mlp.up_proj.weight": torch.randn(128, 64) * 0.1,
        "model.language_model.layers.1.mlp.down_proj.weight": torch.randn(64, 128) * 0.1,
    }
    m_fp = LazyCls(arch, sd_fp, "cpu")
    seq_full = torch.randint(2, 95, (1, 25), dtype=torch.int64)
    with torch.no_grad():
        logits_full = m_fp.forward(seq_full, caches=None, last_only=True)
        c_inc: dict[str, Any] = {"pos": 0, "kv": {}, "gdn": {}, "conv": {}}
        splits = [0, 7, 12, 13, 22, 25]
        out_inc = None
        for a_i, b_i in zip(splits[:-1], splits[1:]):
            out_inc = m_fp.forward(seq_full[:, a_i:b_i], caches=c_inc, last_only=True)
    diff_inc = float((logits_full - out_inc).abs().max().item())
    require(diff_inc < 1e-4, f"lazy catchup parity FAILED: max_abs_diff={diff_inc}")

    # 3. Verify policy='always' == Arm A, policy='none' == Arm B, and ZERO BF16 peeking on non-escalated steps!
    sd_q: dict[str, Any] = {}
    for k, v in sd_fp.items():
        if v.ndim == 2 and k != "model.language_model.embed_tokens.weight" and (v.shape[-1] % 64 == 0):
            sd_q[k] = PackedNibbleLinear.from_weight(v.to(torch.bfloat16), "int2_g64_sym")
        else:
            sd_q[k] = v
    m_q = LazyCls(arch, sd_q, "cpu")

    prompts = [[2, 5, 8, 11], [3, 6, 9, 12, 15, 18], [4, 7, 10, 13, 16]]
    g_a, _ = m_fp.generate_batch(prompts, max_new_tokens=10, stop_ids=[1], temperature=0.0, pad_id=0)
    g_b, _ = m_q.generate_batch(prompts, max_new_tokens=10, stop_ids=[1], temperature=0.0, pad_id=0)

    m_fp.forward_call_count = 0
    g_always, meta_al = generate_batch_escalated(
        model_q=m_q, model_fp=m_fp, prompts_ids=prompts, max_new_tokens=10,
        stop_ids=[1], policy="always", temperature=0.0, pad_id=0,
    )
    require(g_always == g_a, f"always escalation != BF16 anchor: {g_always} vs {g_a}")
    require(m_fp.forward_call_count == meta_al["escalated_steps"], "forward call count mismatch on always")

    m_fp.forward_call_count = 0
    g_none, meta_no = generate_batch_escalated(
        model_q=m_q, model_fp=m_fp, prompts_ids=prompts, max_new_tokens=10,
        stop_ids=[1], policy="none", temperature=0.0, pad_id=0,
    )
    require(g_none == g_b, f"none escalation != Quant anchor: {g_none} vs {g_b}")
    require(m_fp.forward_call_count == 0 and meta_no["escalated_steps"] == 0, "BF16 called on none!")

    # Partial TubeGuard: spy count MUST equal escalated_steps strictly!
    m_fp.forward_call_count = 0
    _, meta_tg = generate_batch_escalated(
        model_q=m_q, model_fp=m_fp, prompts_ids=prompts, max_new_tokens=10,
        stop_ids=[1], policy="tubeguard", margin_threshold=0.08, temperature=0.0, pad_id=0,
    )
    require(
        m_fp.forward_call_count == meta_tg["escalated_steps"],
        f"ZERO-PEEKING VIOLATION: forward_calls={m_fp.forward_call_count} != esc={meta_tg['escalated_steps']}",
    )

    # Verify CausalBudgetController locks shifted distribution strictly <= hard_cap AND keeps ZERO BF16 peeking!
    rng_ctrl = np.random.default_rng(7)
    ctrl_syn = CausalBudgetController(target_rate=0.095, hard_cap=0.100, init_thresh=-3.125)
    # Shifted stream: margins ~ Uniform(0.2, 2.5) so static tau=3.125 would escalate 100%!
    for _ in range(3000):
        m_val = float(rng_ctrl.uniform(0.2, 2.5))
        ctrl_syn.decide_and_update(-m_val)
    syn_rate = ctrl_syn.escalated / float(ctrl_syn.steps)
    require(0.085 <= syn_rate <= 0.100, f"CausalBudgetController rate out of bounds: {syn_rate}")

    ctrl_spy = CausalBudgetController(target_rate=0.095, hard_cap=0.100, init_thresh=-3.125)
    m_fp.forward_call_count = 0
    _, meta_ctrl = generate_batch_escalated(
        model_q=m_q, model_fp=m_fp, prompts_ids=prompts, max_new_tokens=10,
        stop_ids=[1], policy="tubeguard", budget_controller=ctrl_spy, temperature=0.0, pad_id=0,
    )
    require(
        m_fp.forward_call_count == meta_ctrl["escalated_steps"],
        f"ZERO-PEEKING VIOLATION (controller): forward_calls={m_fp.forward_call_count} != esc={meta_ctrl['escalated_steps']}",
    )

    # 4. Exact statistical sanity (McNemar + Holm + Wilcoxon)
    mc = exact_mcnemar(10, 0)
    require(abs(mc["p_two_sided"] - (2.0 / 1024.0)) < 1e-9, f"bad McNemar: {mc}")
    hb = holm_bonferroni({"a": 0.01, "b": 0.04})
    require(abs(hb["a"] - 0.02) < 1e-9 and abs(hb["b"] - 0.04) < 1e-9, f"bad Holm: {hb}")
    wb = paired_wilcoxon_and_bootstrap(np.zeros(20), np.ones(20), n_boot=500)
    require(wb["delta_mean"] == 1.0 and wb["wilcoxon_p_two_sided"] < 0.001, f"bad Wilcoxon: {wb}")

    # 5. Live Lean 4.36.0 + `leanchecker --fresh` smoke test if paths supplied!
    if sgq4_dir is not None and lean_bin is not None and leanchecker_bin is not None:
        log("Running live Lean 4.36.0 + `leanchecker --fresh` smoke test ...")
        if str(sgq4_dir) not in sys.path:
            sys.path.insert(0, str(sgq4_dir))
        from sgq4_common import load_strict_json_file, loads_strict_json
        from sgq4_dataset import materialize_record
        from sgq4_lean_verifier import SharedOleanPrefixCache

        mod_src = load_strict_json_file(sgq4_dir / "data" / "module_sources.json")
        val_lines = [ln for ln in (sgq4_dir / "data" / "val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        rec0 = materialize_record(loads_strict_json(val_lines[0]), mod_src)
        rid0 = str(rec0["record_id"])
        rec_map = {rid0: rec0}
        from siligoedel_v32b_core import format_pure_init_completed_theorem

        sig0 = str(rec0["statement_signature"]).strip()
        body0 = str(rec0["proof_body"]).strip()
        gold_txt = f"```lean4\n{format_pure_init_completed_theorem(sig0, body0)}\n```"
        bad_txt = f"```lean4\n{sig0} := by\n  sorry\n```"
        smoke_rows = [
            {"arm": "gold", "record_id": rid0, "module_id": rec0["module_id"], "theorem_name": rec0["theorem_name"], "sample_index": 0, "raw_text": gold_txt, "n_gen_tokens": 10, "truncated": False},
            {"arm": "sorry", "record_id": rid0, "module_id": rec0["module_id"], "theorem_name": rec0["theorem_name"], "sample_index": 0, "raw_text": bad_txt, "n_gen_tokens": 5, "truncated": False},
        ]
        with SharedOleanPrefixCache(axiom_mode="pure_init", lean_bin=lean_bin, leanchecker_bin=leanchecker_bin) as pfx:
            pfx.build_from_records([rec0], workers=1, lean_timeout_s=30.0)
            rep = grade_rows_with_lean(
                rows=smoke_rows, rec_by_id=rec_map, prefix_cache=pfx,
                lean_bin=lean_bin, leanchecker_bin=leanchecker_bin, verify_workers=2,
            )
        require(rep["summary_by_arm"]["gold"]["pass_at_1_count"] == 1, f"Lean gold smoke FAILED: {rep}")
        require(rep["summary_by_arm"]["sorry"]["pass_at_1_count"] == 0, f"Lean sorry reject FAILED: {rep}")
        require(rep["total_axiom_violations"] == 0, "Lean smoke axiom violation")
        log(f"Live Lean 4.36.0 + leanchecker --fresh smoke PASSED in {rep['grading_wall_secs']}s!")

    log("ALL CPU self-tests PASSED!")


# ---------------------------------------------------------------------------
# 7. Full GPU Cloud Experiment (`a100-large`)
# ---------------------------------------------------------------------------

def load_bf16_goedel_sd(model_dir: Path, arch: Any, dev: torch.device) -> dict[str, Any]:
    """Load PrincetonPLI/Goedel-Prover-V3 text weights into GPU BF16 (embed_tokens on CPU)."""
    from safetensors import safe_open
    from siligoedel_v32b_core import CODEC_FP32_RAW, classify_goedel_tensor

    idx_json = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_json["weight_map"]
    by_shard: dict[str, list[str]] = {}
    vit_skipped = 0
    for name, shard in sorted(weight_map.items()):
        if name.startswith("model.visual."):
            vit_skipped += 1
            continue
        cls = classify_goedel_tensor(name)
        require(cls is not None, f"unclassified tensor {name}")
        by_shard.setdefault(shard, []).append(name)

    sd: dict[str, Any] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as sf:
            for k in keys:
                cls = classify_goedel_tensor(k)
                t_cpu = sf.get_tensor(k)
                if cls is not None and cls[2] == "cpu_mmap":
                    sd[k] = t_cpu.to(dtype=torch.bfloat16).contiguous()
                elif cls is not None and cls[1] == CODEC_FP32_RAW:
                    sd[k] = t_cpu.to(device=dev, dtype=torch.float32).contiguous()
                else:
                    sd[k] = t_cpu.to(device=dev, dtype=torch.bfloat16).contiguous()
    log(f"Loaded BF16 text model: {len(sd)} tensors (skipped {vit_skipped} ViT tensors)")
    return sd


def sd_to_gpu(sd_cpu: Mapping[str, Any], dev: torch.device) -> dict[str, Any]:
    """Copy a host-RAM BF16/FP32 state dict onto GPU (keeping embed_tokens on CPU)."""
    t0 = time.monotonic()
    out: dict[str, Any] = {}
    for k, v in sd_cpu.items():
        if k == "model.language_model.embed_tokens.weight" or not isinstance(v, torch.Tensor):
            out[k] = v
        else:
            out[k] = v.to(device=dev, non_blocking=False)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    log(
        f"Copied BF16 state dict to {dev} ({torch.cuda.memory_allocated(dev) / float(GIB):.2f} GiB VRAM, "
        f"{time.monotonic() - t0:.1f}s)"
    )
    return out


def build_unpacked_quant_bf16_sd(
    sd_fp_cpu: Mapping[str, Any],
    scheme: str,
    dev: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Quantize each 2D matrix via PackedNibbleLinear and materialize exact BF16 weights on GPU.

    Bit-for-bit identical to PackedNibbleLinear on-the-fly dequantization, while running single-model
    arms (Stage 0 dev sweep and Arm B) at native cuBLAS BF16 speed (~7x faster than packed decode).
    """
    t0 = time.monotonic()
    luts_bf16 = {
        "nvfp4_e2m1_blk16": torch.tensor(E2M1_LUT_16, dtype=torch.bfloat16, device=dev),
        "int3_g64_sym": torch.tensor(INT3_LUT_16, dtype=torch.bfloat16, device=dev),
        "int2_5_g64_sym": torch.tensor(INT2_5_LUT_16, dtype=torch.bfloat16, device=dev),
        "int2_g64_sym": torch.tensor(INT2_LUT_16, dtype=torch.bfloat16, device=dev),
    }
    fp8_lut_bf16 = torch.tensor(FP8_POS_LUT_128, dtype=torch.bfloat16, device=dev)

    sd_unp: dict[str, Any] = {}
    n_quant = 0
    packed_bytes = 0
    for k, v in sd_fp_cpu.items():
        if k == "model.language_model.embed_tokens.weight":
            sd_unp[k] = v
            continue
        is_big_2d = (
            isinstance(v, torch.Tensor)
            and v.ndim == 2
            and (v.shape[-1] % 64 == 0)
            and (v.shape[0] >= 512)
        )
        if is_big_2d:
            v_gpu = v.to(device=dev)
            pk = PackedNibbleLinear.from_weight(v_gpu, scheme)
            packed_bytes += pk.nbytes_gpu()
            del v_gpu
            sd_unp[k] = dequant_packed_nibble_to_bf16(pk, luts_bf16, fp8_lut_bf16)
            del pk
            n_quant += 1
        elif isinstance(v, torch.Tensor):
            sd_unp[k] = v.to(device=dev)
        else:
            sd_unp[k] = v
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    info = {
        "scheme": scheme,
        "materialized_bf16": True,
        "n_quantized_matrices": n_quant,
        "equivalent_packed_gib": round(packed_bytes / float(GIB), 3),
        "resident_vram_gib": round(torch.cuda.memory_allocated(dev) / float(GIB), 3) if dev.type == "cuda" else 0.0,
        "build_wall_s": round(time.monotonic() - t0, 2),
    }
    log(
        f"Built unpacked BF16 {scheme}: {n_quant} matrices (packed_eq={info['equivalent_packed_gib']} GiB, "
        f"vram={info['resident_vram_gib']} GiB, {info['build_wall_s']}s)"
    )
    return sd_unp, info


def build_quant_sd_from_bf16(sd_fp: Mapping[str, Any], scheme: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build compact nibble-packed quantized state dict sharing read-only small tensors with sd_fp."""
    t0 = time.monotonic()
    sd_q: dict[str, Any] = {}
    n_quant = 0
    quant_bytes = 0
    shared_bytes = 0
    for k, v in sd_fp.items():
        if k == "model.language_model.embed_tokens.weight":
            sd_q[k] = v
            continue
        # Quantize all big 2D backbone weights + lm_head (keep 1D norms/conv/biases & tiny in_proj_a/b BF16)
        is_big_2d = (
            isinstance(v, torch.Tensor)
            and v.ndim == 2
            and (v.shape[-1] % 64 == 0)
            and (v.shape[0] >= 512)
        )
        if is_big_2d:
            pk = PackedNibbleLinear.from_weight(v, scheme)
            sd_q[k] = pk
            n_quant += 1
            quant_bytes += pk.nbytes_gpu()
        else:
            sd_q[k] = v
            if isinstance(v, torch.Tensor) and v.is_cuda:
                shared_bytes += int(v.numel() * v.element_size())
    info = {
        "scheme": scheme,
        "n_quantized_matrices": n_quant,
        "quant_weights_gib": round(quant_bytes / float(GIB), 3),
        "shared_small_gib": round(shared_bytes / float(GIB), 3),
        "build_wall_s": round(time.monotonic() - t0, 2),
    }
    log(
        f"Built {scheme}: {n_quant} matrices in {info['quant_weights_gib']} GiB VRAM "
        f"({info['build_wall_s']}s)"
    )
    return sd_q, info


def run_arm_eval(
    *,
    arm_name: str,
    records: Sequence[dict[str, Any]],
    prompt_ids_list: Sequence[list[int]],
    model_q: Any,
    model_fp: Any | None,
    tokenizer: Any,
    stop_ids: Sequence[int],
    policy: str,
    sample_idx: int,
    max_new_tokens: int,
    eval_bs: int,
    base_seed: int,
    temperature: float,
    top_p: float,
    margin_threshold: float | None = None,
    entropy_threshold: float | None = None,
    random_rate: float | None = None,
    budget_controller: CausalBudgetController | None = None,
    record_step_stats: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one sample round (e.g. s=0 greedy or s=1..3 stochastic) across all records with 10 Hz NVML."""
    from siligoedel_v32b_core import NVMLPowerMonitor

    encoded = [(idx, rec, list(pids)) for idx, (rec, pids) in enumerate(zip(records, prompt_ids_list))]
    encoded_sorted = sorted(encoded, key=lambda x: len(x[2]))

    dev = model_q.device
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    nvml = NVMLPowerMonitor(device_index=0, poll_hz=10.0)
    t0 = time.perf_counter()
    nvml.start()

    temp_s = 0.0 if sample_idx == 0 else float(temperature)
    top_p_s = 1.0 if sample_idx == 0 else float(top_p)
    stop_set = set(int(x) for x in stop_ids)

    rows_out: list[dict[str, Any]] = []
    tot_gen_tokens = 0
    tot_steps = 0
    tot_esc = 0
    tot_esc_changed = 0
    tot_fp_calls = 0
    tot_fp_toks = 0
    all_margins: list[float] = []
    all_entropies: list[float] = []

    n_batches = (len(encoded_sorted) + eval_bs - 1) // eval_bs
    for b_num, b0 in enumerate(range(0, len(encoded_sorted), eval_bs), start=1):
        t_b = time.perf_counter()
        batch = encoded_sorted[b0 : b0 + eval_bs]
        p_lists = [x[2] for x in batch]
        seeds = [(base_seed * 1000003 + x[0] * 97 + sample_idx * 17) & 0x7FFFFFFF for x in batch]
        pol_seeds = [(base_seed * 2000003 + x[0] * 131 + sample_idx * 31) & 0x7FFFFFFF for x in batch]

        gens, meta = generate_batch_escalated(
            model_q=model_q,
            model_fp=model_fp,
            prompts_ids=p_lists,
            max_new_tokens=max_new_tokens,
            stop_ids=stop_ids,
            policy=policy,
            margin_threshold=margin_threshold,
            entropy_threshold=entropy_threshold,
            random_rate=random_rate,
            budget_controller=budget_controller,
            temperature=temp_s,
            top_p=top_p_s,
            seeds=seeds,
            policy_seeds=pol_seeds,
            record_step_stats=record_step_stats,
        )
        b_toks = sum(len(g) for g in gens)
        b_dt = max(time.perf_counter() - t_b, 1e-6)
        tot_gen_tokens += b_toks
        tot_steps += int(meta["total_steps"])
        tot_esc += int(meta["escalated_steps"])
        tot_esc_changed += int(meta["escalated_token_changed"])
        tot_fp_calls += int(meta["fp_catchup_calls"])
        tot_fp_toks += int(meta["fp_catchup_tokens"])
        if record_step_stats:
            all_margins.extend(meta["margins"])
            all_entropies.extend(meta["entropies"])

        pk_gib = torch.cuda.max_memory_allocated(dev) / float(GIB) if dev.type == "cuda" else 0.0
        esc_pct = 100.0 * float(meta["escalated_steps"]) / max(int(meta["total_steps"]), 1)
        log(
            f"  [{arm_name}] s={sample_idx} b{b_num}/{n_batches} "
            f"(bs={len(batch)}, toks={b_toks}, esc={esc_pct:.2f}%, dt={b_dt:.1f}s, "
            f"{b_toks / b_dt:.1f} tok/s, peak={pk_gib:.2f}GiB)"
        )

        for idx_in_b, ((orig_idx, rec, pids), g_ids) in enumerate(zip(batch, gens)):
            is_trunc = bool(
                len(g_ids) >= int(max_new_tokens) and (len(g_ids) == 0 or int(g_ids[-1]) not in stop_set)
            )
            rows_out.append(
                {
                    "arm": arm_name,
                    "record_id": str(rec["record_id"]),
                    "record_idx": int(orig_idx),
                    "module_id": str(rec.get("module_id", "")),
                    "theorem_name": str(rec["theorem_name"]),
                    "sample_index": int(sample_idx),
                    "greedy": bool(sample_idx == 0),
                    "temperature": temp_s,
                    "top_p": top_p_s,
                    "n_prompt_tokens": len(pids),
                    "n_gen_tokens": len(g_ids),
                    "truncated": is_trunc,
                    "seq_steps": int(meta["per_seq_steps"][idx_in_b]),
                    "seq_escalated": int(meta["per_seq_esc"][idx_in_b]),
                    "seq_esc_changed": int(meta["per_seq_changed"][idx_in_b]),
                    "raw_text": tokenizer.decode(g_ids, skip_special_tokens=True),
                }
            )

    nvml_rep = nvml.stop(tot_gen_tokens)
    nvml_rep["nvml_methodology_disclaimer"] = ENERGY_DISCLAIMER
    wall_s = max(time.perf_counter() - t0, 1e-6)
    rows_out.sort(key=lambda r: (r["record_idx"], r["sample_index"]))
    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / float(GIB), 3) if dev.type == "cuda" else 0.0

    esc_rate = float(tot_esc) / float(max(tot_steps, 1))
    chg_rate = float(tot_esc_changed) / float(max(tot_esc, 1)) if tot_esc > 0 else 0.0

    telem: dict[str, Any] = {
        "arm": arm_name,
        "policy": policy,
        "sample_index": int(sample_idx),
        "eval_bs": int(eval_bs),
        "n_records": len(records),
        "total_gen_tokens": tot_gen_tokens,
        "total_steps": tot_steps,
        "escalated_steps": tot_esc,
        "empirical_escalation_rate": round(esc_rate, 6),
        "escalated_token_changed": tot_esc_changed,
        "escalated_token_change_rate": round(chg_rate, 6),
        "fp_catchup_calls": tot_fp_calls,
        "fp_catchup_tokens": tot_fp_toks,
        "wall_seconds": round(wall_s, 2),
        "throughput_tok_s": round(tot_gen_tokens / wall_s, 2),
        "peak_vram_gib": peak_vram_gib,
        "nvml": nvml_rep,
    }
    if budget_controller is not None:
        telem["controller_summary"] = budget_controller.summary()
    if record_step_stats:
        telem["_margins_np"] = np.asarray(all_margins, dtype=np.float64)
        telem["_entropies_np"] = np.asarray(all_entropies, dtype=np.float64)
    return rows_out, telem


def build_h6_proof_sequences(
    eval_80_rows: Sequence[dict[str, Any]],
    test_pure_init_map: Mapping[str, dict[str, Any]],
    tokenizer: Any,
    max_seq_tokens: int = 1200,
) -> list[dict[str, Any]]:
    """Build exact prompt + gold Pure-Init proof token sequences & assistant proof masks for H6."""
    from siligoedel_v32b_core import format_pure_init_completed_theorem, format_pure_init_eval_prompt

    items: list[dict[str, Any]] = []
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
        # Keep prompt intact up to max_seq_tokens - len(c_ids); if still long, trim completion tail cleanly
        if len(p_ids) + len(c_ids) > max_seq_tokens:
            avail_c = max(16, max_seq_tokens - len(p_ids))
            c_ids = c_ids[:avail_c]
        full_ids = p_ids + c_ids
        # Next-token prediction positions for assistant completion tokens:
        # position (len(p_ids) - 1 + j) predicts c_ids[j] for j = 0 .. len(c_ids)-1
        start_pos = len(p_ids) - 1
        end_pos = start_pos + len(c_ids)  # exclusive in logits[0, start_pos:end_pos]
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


def run_h6_teacher_capture(
    model_fp: Any,
    h6_items: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Capture exact full-vocab BF16 teacher logits for H6 proof tokens into host CPU RAM (float16)."""
    t0 = time.monotonic()
    dev = model_fp.device
    z_list: list[torch.Tensor] = []
    top1_list: list[np.ndarray] = []
    margin_list: list[np.ndarray] = []
    nll_list: list[np.ndarray] = []

    with torch.no_grad():
        for item in h6_items:
            ids_t = torch.tensor([item["input_ids"]], dtype=torch.int64, device=dev)
            logits = model_fp.forward(ids_t, caches=None, last_only=False)[0]  # (T, V)
            z_sl = logits[item["start_pos"] : item["end_pos"]].float()  # (n_p, V)
            top2 = torch.topk(z_sl, k=2, dim=-1)
            margin = top2.values[:, 0] - top2.values[:, 1]
            log_p = F.log_softmax(z_sl, dim=-1)
            tgt = torch.tensor(item["target_ids"], dtype=torch.int64, device=dev)
            nll = F.nll_loss(log_p, tgt, reduction="none")

            z_list.append(z_sl.to(dtype=torch.float16, device="cpu").contiguous())
            top1_list.append(top2.indices[:, 0].cpu().numpy().astype(np.int64))
            margin_list.append(margin.cpu().numpy().astype(np.float64))
            nll_list.append(nll.cpu().numpy().astype(np.float64))
            del logits, z_sl, log_p

    tot_tok = sum(int(x.shape[0]) for x in z_list)
    cpu_gib = sum(int(x.numel() * 2) for x in z_list) / float(GIB)
    log(f"Captured H6 BF16 teacher logits: {len(h6_items)} theorems, {tot_tok} proof tokens, {cpu_gib:.2f} GiB CPU RAM ({time.monotonic() - t0:.1f}s)")
    return {
        "z_cpu_f16": z_list,
        "bf16_top1": top1_list,
        "bf16_margin": margin_list,
        "bf16_nll": nll_list,
        "total_proof_tokens": tot_tok,
    }


def eval_h6_model_pass(
    model_v32: Any,
    h6_items: Sequence[dict[str, Any]],
    bf16_ref: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute exact per-theorem & per-token margin, ||delta z||_2, normalized margin, flips, NLL."""
    dev = model_v32.device
    per_thm: list[dict[str, Any]] = []
    tok_margin: list[np.ndarray] = []
    tok_dz: list[np.ndarray] = []
    tok_norm_margin: list[np.ndarray] = []
    tok_bf16_norm_margin: list[np.ndarray] = []
    tok_flip: list[np.ndarray] = []
    tok_nll: list[np.ndarray] = []

    with torch.no_grad():
        for idx, item in enumerate(h6_items):
            ids_t = torch.tensor([item["input_ids"]], dtype=torch.int64, device=dev)
            logits = model_v32.forward(ids_t, caches=None, last_only=False)[0]
            z_q = logits[item["start_pos"] : item["end_pos"]].float()
            z_ref = bf16_ref["z_cpu_f16"][idx].to(device=dev, dtype=torch.float32)

            dz_l2 = torch.linalg.vector_norm(z_q - z_ref, dim=-1).clamp(min=1e-8)
            top2 = torch.topk(z_q, k=2, dim=-1)
            q_margin = top2.values[:, 0] - top2.values[:, 1]
            norm_m = q_margin / dz_l2

            bf_m_t = torch.tensor(bf16_ref["bf16_margin"][idx], dtype=torch.float32, device=dev)
            bf_norm_m = bf_m_t / dz_l2

            log_p = F.log_softmax(z_q, dim=-1)
            tgt = torch.tensor(item["target_ids"], dtype=torch.int64, device=dev)
            nll = F.nll_loss(log_p, tgt, reduction="none")

            q_top1_np = top2.indices[:, 0].cpu().numpy().astype(np.int64)
            flip_np = (q_top1_np != bf16_ref["bf16_top1"][idx]).astype(np.float64)
            qm_np = q_margin.cpu().numpy().astype(np.float64)
            dz_np = dz_l2.cpu().numpy().astype(np.float64)
            nm_np = norm_m.cpu().numpy().astype(np.float64)
            bnm_np = bf_norm_m.cpu().numpy().astype(np.float64)
            nll_np = nll.cpu().numpy().astype(np.float64)

            per_thm.append(
                {
                    "record_id": item["record_id"],
                    "module_id": item["module_id"],
                    "theorem_name": item["theorem_name"],
                    "n_proof_tokens": item["n_proof_tokens"],
                    "mean_margin": float(np.mean(qm_np)),
                    "median_margin": float(np.median(qm_np)),
                    "mean_dz_l2": float(np.mean(dz_np)),
                    "mean_norm_margin": float(np.mean(nm_np)),
                    "median_norm_margin": float(np.median(nm_np)),
                    "mean_bf16_norm_margin": float(np.mean(bnm_np)),
                    "flip_rate": float(np.mean(flip_np)),
                    "mean_nll": float(np.mean(nll_np)),
                }
            )
            tok_margin.append(qm_np)
            tok_dz.append(dz_np)
            tok_norm_margin.append(nm_np)
            tok_bf16_norm_margin.append(bnm_np)
            tok_flip.append(flip_np)
            tok_nll.append(nll_np)
            del logits, z_q, z_ref, log_p

    return {
        "per_theorem": per_thm,
        "tok_margin": np.concatenate(tok_margin),
        "tok_dz": np.concatenate(tok_dz),
        "tok_norm_margin": np.concatenate(tok_norm_margin),
        "tok_bf16_norm_margin": np.concatenate(tok_bf16_norm_margin),
        "tok_flip": np.concatenate(tok_flip),
        "tok_nll": np.concatenate(tok_nll),
    }


def compute_arm_comparisons(
    summary_by_arm: Mapping[str, Mapping[str, Any]],
    *,
    metric_key: str,
    ids_key: str,
    arm_a: str,
    arm_b: str,
    arm_c: str,
    arm_d: str,
    arm_e: str,
    arm_c2: str | None = None,
) -> dict[str, Any]:
    """Compute exact gap recovery, discordant pairs, exact McNemar, and Holm-Bonferroni."""
    sa = set(summary_by_arm[arm_a][ids_key])
    sb = set(summary_by_arm[arm_b][ids_key])
    sc = set(summary_by_arm[arm_c][ids_key])
    sd = set(summary_by_arm[arm_d][ids_key])
    se = set(summary_by_arm[arm_e][ids_key])

    pa, pb, pc, pd, pe = len(sa), len(sb), len(sc), len(sd), len(se)
    gap = pa - pb
    rec_c = round(float(pc - pb) / float(gap), 6) if gap > 0 else None
    rec_d = round(float(pd - pb) / float(gap), 6) if gap > 0 else None
    rec_e = round(float(pe - pb) / float(gap), 6) if gap > 0 else None

    pairs: dict[str, dict[str, Any]] = {
        "tg10_vs_random10": exact_mcnemar(len(sc - sd), len(sd - sc)),
        "tg10_vs_entropy10": exact_mcnemar(len(sc - se), len(se - sc)),
        "tg10_vs_quant": exact_mcnemar(len(sc - sb), len(sb - sc)),
        "tg10_vs_bf16": exact_mcnemar(len(sc - sa), len(sa - sc)),
        "bf16_vs_quant": exact_mcnemar(len(sa - sb), len(sb - sa)),
        "entropy10_vs_random10": exact_mcnemar(len(se - sd), len(sd - se)),
    }
    rec_c2 = None
    pc2 = None
    if arm_c2 is not None and arm_c2 in summary_by_arm:
        sc2 = set(summary_by_arm[arm_c2][ids_key])
        pc2 = len(sc2)
        rec_c2 = round(float(pc2 - pb) / float(gap), 6) if gap > 0 else None
        pairs["tg5_vs_quant"] = exact_mcnemar(len(sc2 - sb), len(sb - sc2))
        pairs["tg5_vs_random10"] = exact_mcnemar(len(sc2 - sd), len(sd - sc2))

    holm = holm_bonferroni({k: v["p_two_sided"] for k, v in pairs.items()})
    for k, p_adj in holm.items():
        pairs[k]["p_two_sided_holm"] = p_adj

    return {
        "metric": metric_key,
        "counts": {
            "bf16": pa,
            "quant": pb,
            "tubeguard_10": pc,
            "tubeguard_5": pc2,
            "random_10": pd,
            "entropy_10": pe,
        },
        "bf16_minus_quant_gap": gap,
        "gap_recovery_tubeguard_10": rec_c,
        "gap_recovery_tubeguard_5": rec_c2,
        "gap_recovery_random_10": rec_d,
        "gap_recovery_entropy_10": rec_e,
        "mcnemar_exact": pairs,
    }


def run_gpu_experiment(args: argparse.Namespace) -> None:
    core_dir = Path(args.core_dir).resolve()
    sgq4_dir = Path(args.sgq4_dir).resolve()
    for p in (core_dir, sgq4_dir):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from huggingface_hub import hf_hub_download, snapshot_download
    from tokenizers import Tokenizer
    from sgq4_common import load_strict_json_file, loads_strict_json
    from sgq4_dataset import materialize_record
    from sgq4_lean_verifier import SharedOleanPrefixCache
    from siligoedel_v32b_core import (
        GoedelArch,
        PackedD4Linear,
        Qwen35TextModel,
        format_pure_init_eval_prompt,
        get_protected_stop_ids,
        linear_packed_d4,
        load_lora_safetensors,
        load_pure_init_jsonl,
        unpack_slqw4_to_sd,
    )

    LazyCls = build_lazy_catchup_model_class(Qwen35TextModel, PackedD4Linear, linear_packed_d4)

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
        sha = write_jsonl_atomic(out_dir / name, rows)
        if bucket_dir is not None:
            write_jsonl_atomic(bucket_dir / name, rows)
        return sha

    dev = torch.device(args.device)
    require(dev.type == "cuda" and torch.cuda.is_available(), "CUDA GPU required for full experiment")
    gpu_name = torch.cuda.get_device_name(0)
    vram_total_gib = round(torch.cuda.get_device_properties(0).total_memory / float(GIB), 3)
    log(f"Starting TubeGuard E2E Lean 4.36.0 experiment on {gpu_name} ({vram_total_gib} GiB VRAM)")

    # 1. Load & verify strictly disjoint datasets (dev_val_16 vs test_eval_80 vs cal_train_128)
    eval_80_path = Path(args.test_eval_file).resolve()
    cal_128_path = Path(args.cal_train_file).resolve()
    eval_80_rows = load_pure_init_jsonl(eval_80_path)
    cal_128_rows = load_pure_init_jsonl(cal_128_path)
    require(len(eval_80_rows) == 80, f"expected 80 test_eval theorems, got {len(eval_80_rows)}")

    mod_sources = load_strict_json_file(sgq4_dir / "data" / "module_sources.json")
    test_pure_init_map: dict[str, dict[str, Any]] = {}
    for ln in (sgq4_dir / "data" / "test_pure_init.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = materialize_record(loads_strict_json(ln), mod_sources)
            test_pure_init_map[str(rec["record_id"])] = rec

    val_all_map: dict[str, dict[str, Any]] = {}
    val_by_mod: dict[str, list[dict[str, Any]]] = {}
    for ln in (sgq4_dir / "data" / "val.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = materialize_record(loads_strict_json(ln), mod_sources)
            rec["context_trimmed"] = trim_context_prefix(str(rec["context_prefix"]), max_chars=2800)
            val_all_map[str(rec["record_id"])] = rec
            val_by_mod.setdefault(str(rec["module_id"]), []).append(rec)

    # Deterministically select 16 stratified dev theorems from val.jsonl (8 per module, uniform stride)
    dev_16_rows: list[dict[str, Any]] = []
    for mid in sorted(val_by_mod.keys()):
        mod_recs = sorted(val_by_mod[mid], key=lambda r: str(r["record_id"]))
        n_take = args.dev_size // len(val_by_mod)
        stride = max(1, len(mod_recs) // n_take)
        chosen = [mod_recs[i * stride] for i in range(n_take)]
        dev_16_rows.extend(chosen)
    require(len(dev_16_rows) == args.dev_size, f"expected {args.dev_size} dev rows, got {len(dev_16_rows)}")

    dev_ids = {str(r["record_id"]) for r in dev_16_rows}
    eval_ids = {str(r["record_id"]) for r in eval_80_rows}
    cal_ids = {str(r["record_id"]) for r in cal_128_rows}
    require(len(dev_ids & eval_ids) == 0, "dev/test overlap detected!")
    require(len(dev_ids & cal_ids) == 0, "dev/cal overlap detected!")
    require(len(eval_ids & cal_ids) == 0, "test/cal overlap detected!")
    for r in eval_80_rows:
        require(str(r["record_id"]) in test_pure_init_map, f"missing test record {r['record_id']}")

    data_audit = {
        "test_eval_80_sha256": sha256_file(eval_80_path),
        "n_dev_val": len(dev_16_rows),
        "n_test_eval": len(eval_80_rows),
        "dev_record_ids": sorted(dev_ids),
        "dev_test_overlap": 0,
        "dev_cal_overlap": 0,
        "test_cal_overlap": 0,
    }
    log(f"Verified strict disjoint splits: dev_val={len(dev_16_rows)}, test_eval={len(eval_80_rows)}, overlaps=0")

    # 2. Download models (pinned revisions)
    t_dl = time.monotonic()
    log(f"Downloading {UPSTREAM_REPO}@{UPSTREAM_REV[:12]} and {SILIGOEDEL_REPO}@{SILIGOEDEL_REV[:12]} ...")
    model_dir = Path(
        snapshot_download(
            repo_id=UPSTREAM_REPO,
            revision=UPSTREAM_REV,
            allow_patterns=["config.json", "tokenizer.json", "model.safetensors.index.json", "*.safetensors"],
        )
    )
    slqw_path = Path(hf_hub_download(repo_id=SILIGOEDEL_REPO, revision=SILIGOEDEL_REV, filename="siligoedel_v3_2.slqw"))
    lora_v32_path = Path(
        hf_hub_download(repo_id=SILIGOEDEL_REPO, revision=SILIGOEDEL_REV, filename="lora_k1_recovery.safetensors")
    )
    require(sha256_file(slqw_path) == V32_SLQW_SHA256, "V3.2 .slqw SHA-256 mismatch")
    require(sha256_file(lora_v32_path) == V32_LORA_SHA256, "V3.2 LoRA SHA-256 mismatch")
    log(f"Model downloads + SHA-256 checks done in {time.monotonic() - t_dl:.1f}s")

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    arch = GoedelArch.from_config_dict(cfg)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    stop_ids = sorted({248046, 248044, int(arch.eos_token_id)})
    _prot_ids = get_protected_stop_ids(tokenizer, stop_ids=stop_ids)
    log(f"Tokenizer ready | stop_ids={stop_ids}")

    dev_prompt_ids = [list(tokenizer.encode(format_pure_init_eval_prompt(r)).ids) for r in dev_16_rows]
    eval_prompt_ids = [list(tokenizer.encode(format_pure_init_eval_prompt(r)).ids) for r in eval_80_rows]

    # 3. Load BF16 Anchor once into host CPU RAM (47.74 GiB / 142 GB RAM) so Stage 0, Phase 1A,
    #    Phase 1B run as fast single-model native BF16 on GPU, then Phase 1C loads dual-model!
    sd_fp_cpu = load_bf16_goedel_sd(model_dir, arch, torch.device("cpu"))

    # 4. Precompile Lean 4.36.0 `.olean` prefix cache(s)
    eval_needed_recs = [test_pure_init_map[str(r["record_id"])] for r in eval_80_rows]
    dev_needed_recs = [val_all_map[str(r["record_id"])] for r in dev_16_rows]
    reuse_s0_path = Path(args.reuse_stage0_receipt).resolve() if args.reuse_stage0_receipt else None
    use_cached_s0 = bool(reuse_s0_path is not None and reuse_s0_path.is_file())

    with SharedOleanPrefixCache(
        axiom_mode="pure_init", lean_bin=args.lean_bin, leanchecker_bin=args.leanchecker_bin
    ) as eval_pfx:
        log("Building Lean 4.36.0 SharedOleanPrefixCache for test_eval_80 ...")
        eval_pfx_stats = eval_pfx.build_from_records(eval_needed_recs, workers=4, lean_timeout_s=30.0)
        log(f"Eval prefix cache ready: eval={eval_pfx_stats['compiled_ok']}/{len(eval_needed_recs)} ({eval_pfx_stats['build_wall_s']:.1f}s)")

        # ===================================================================
        # STAGE 0: Disjoint Dev Calibration Sweep (or Cryptographically Verified Reuse)
        # ===================================================================
        if use_cached_s0 and reuse_s0_path is not None:
            raw_s0 = json.loads(reuse_s0_path.read_text(encoding="utf-8"))
            claimed_sha = str(raw_s0.get("receipt_sha256", ""))
            check_body = {k: v for k, v in raw_s0.items() if k != "receipt_sha256"}
            actual_sha = hashlib.sha256(
                json.dumps(check_body, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            require(claimed_sha == actual_sha and len(claimed_sha) == 64, "Stage 0 receipt SHA-256 verification FAILED")
            stage0_receipt = check_body
            dev_pfx_stats = stage0_receipt["dev_prefix_cache"]
            selected_scheme = str(stage0_receipt["selected_quant_scheme"])
            selection_reason = str(stage0_receipt["selection_reason"])
            cal_th = stage0_receipt["calibrated_thresholds_out_of_sample"]
            tau_margin_10 = float(cal_th["tau_margin_10"])
            tau_margin_5 = float(cal_th["tau_margin_5"])
            tau_entropy_10 = float(cal_th["tau_entropy_10"])
            log(
                f"=== STAGE 0 REUSED (verified sha256={claimed_sha[:16]}) === Q*={selected_scheme} ({selection_reason}) | "
                f"tau_margin_10={tau_margin_10:.5f} tau_margin_5={tau_margin_5:.5f} tau_entropy_10={tau_entropy_10:.5f}"
            )
        else:
            log("=== STAGE 0: Disjoint Dev Calibration Sweep (16 val.jsonl Theorems, Native BF16 Speed) ===")
            with SharedOleanPrefixCache(
                axiom_mode="pure_init", lean_bin=args.lean_bin, leanchecker_bin=args.leanchecker_bin
            ) as dev_pfx:
                dev_pfx_stats = dev_pfx.build_from_records(dev_needed_recs, workers=4, lean_timeout_s=30.0)
                log(f"Dev prefix cache ready: dev={dev_pfx_stats['compiled_ok']}/{len(dev_needed_recs)} ({dev_pfx_stats['build_wall_s']:.1f}s)")
                dev_all_rows: list[dict[str, Any]] = []
                dev_telem_by_cand: dict[str, dict[str, Any]] = {}
                dev_margins_by_cand: dict[str, np.ndarray] = {}
                dev_entropies_by_cand: dict[str, np.ndarray] = {}

                # Dev Arm A: BF16 anchor
                sd_fp_dev = sd_to_gpu(sd_fp_cpu, dev)
                m_fp_dev = LazyCls(arch, sd_fp_dev, str(dev))
                dev_a_rows, dev_a_tel = run_arm_eval(
                    arm_name="dev_bf16", records=dev_16_rows, prompt_ids_list=dev_prompt_ids,
                    model_q=m_fp_dev, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
                    policy="none", sample_idx=0, max_new_tokens=args.max_new_tokens,
                    eval_bs=args.dev_bs, base_seed=args.base_seed, temperature=0.0, top_p=1.0,
                )
                dev_all_rows.extend(dev_a_rows)
                dev_telem_by_cand["dev_bf16"] = dev_a_tel
                del m_fp_dev, sd_fp_dev
                gc.collect()
                torch.cuda.empty_cache()

                # Dev SiliGoedel-V3.2 pair (unpack .slqw ONCE to native BF16 for both LoRA and zero-shot!)
                sd_v32_dev, _man_dev = unpack_slqw4_to_sd(
                    slqw_path, device=str(dev), keep_embed_on_cpu=True, keep_d4_packed=False, verify_first=False
                )
                m_v32_dev = LazyCls(arch, sd_v32_dev, str(dev))
                for v32_cand, use_lora in (("siligoedel_v3_2_lora", True), ("siligoedel_v3_2_zs", False)):
                    m_v32_dev.lora_modules = load_lora_safetensors(lora_v32_path, device=str(dev)) if use_lora else {}
                    c_rows, c_tel = run_arm_eval(
                        arm_name=f"dev_{v32_cand}", records=dev_16_rows, prompt_ids_list=dev_prompt_ids,
                        model_q=m_v32_dev, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
                        policy="none", sample_idx=0, max_new_tokens=args.max_new_tokens,
                        eval_bs=args.dev_bs, base_seed=args.base_seed, temperature=0.0, top_p=1.0,
                        record_step_stats=True,
                    )
                    dev_margins_by_cand[v32_cand] = c_tel.pop("_margins_np")
                    dev_entropies_by_cand[v32_cand] = c_tel.pop("_entropies_np")
                    dev_all_rows.extend(c_rows)
                    c_tel["quant_build"] = {
                        "scheme": v32_cand,
                        "codec": "D4_SHIFT256_H64+E8_H64+MXFP8_G32",
                        "bpw": 2.5299,
                        "materialized_bf16": True,
                        "with_v32_lora": use_lora,
                    }
                    dev_telem_by_cand[f"dev_{v32_cand}"] = c_tel
                del m_v32_dev, sd_v32_dev
                gc.collect()
                torch.cuda.empty_cache()

                def _eval_dev_nibble_candidate(cand_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
                    sd_cand, c_info = build_unpacked_quant_bf16_sd(sd_fp_cpu, cand_name, dev)
                    m_cand = LazyCls(arch, sd_cand, str(dev))
                    c_rows, c_tel = run_arm_eval(
                        arm_name=f"dev_{cand_name}", records=dev_16_rows, prompt_ids_list=dev_prompt_ids,
                        model_q=m_cand, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
                        policy="none", sample_idx=0, max_new_tokens=args.max_new_tokens,
                        eval_bs=args.dev_bs, base_seed=args.base_seed, temperature=0.0, top_p=1.0,
                        record_step_stats=True,
                    )
                    dev_margins_by_cand[cand_name] = c_tel.pop("_margins_np")
                    dev_entropies_by_cand[cand_name] = c_tel.pop("_entropies_np")
                    dev_all_rows.extend(c_rows)
                    c_tel["quant_build"] = c_info
                    dev_telem_by_cand[f"dev_{cand_name}"] = c_tel
                    del m_cand, sd_cand
                    gc.collect()
                    torch.cuda.empty_cache()
                    return c_tel, c_info

                primary_candidates = [
                    "siligoedel_v3_2_lora",
                    "siligoedel_v3_2_zs",
                    "int3_g64_sym",
                    "int2_5_g64_sym",
                    "nvfp4_e2m1_blk16",
                ]
                for cname in ("int3_g64_sym", "int2_5_g64_sym", "nvfp4_e2m1_blk16"):
                    _eval_dev_nibble_candidate(cname)

                dev_grade = grade_rows_with_lean(
                    rows=dev_all_rows, rec_by_id=val_all_map, prefix_cache=dev_pfx,
                    lean_bin=args.lean_bin, leanchecker_bin=args.leanchecker_bin,
                    verify_workers=args.verify_workers,
                )
                bf16_dev_p1 = int(dev_grade["summary_by_arm"]["dev_bf16"]["pass_at_1_count"])
                log(f"Dev BF16 Pass@1: {bf16_dev_p1}/{len(dev_16_rows)}")

                def _score_candidates(cands: Sequence[str]) -> list[dict[str, Any]]:
                    scored = []
                    for cname in cands:
                        p1_q = int(dev_grade["summary_by_arm"][f"dev_{cname}"]["pass_at_1_count"])
                        rel_drop = float(bf16_dev_p1 - p1_q) / float(max(bf16_dev_p1, 1))
                        scored.append(
                            {
                                "candidate": cname,
                                "dev_pass1_count": p1_q,
                                "dev_bf16_pass1_count": bf16_dev_p1,
                                "abs_drop": bf16_dev_p1 - p1_q,
                                "rel_drop": round(rel_drop, 6),
                                "non_degenerate": bool(p1_q >= 1 and p1_q < bf16_dev_p1),
                                "clears_15pct_drop": bool(p1_q >= 1 and rel_drop >= 0.15 and (bf16_dev_p1 - p1_q) >= 1),
                            }
                        )
                    return scored

                scored_primary = _score_candidates(primary_candidates)
                for sc_r in scored_primary:
                    log(f"  [Dev] {sc_r['candidate']}: {sc_r['dev_pass1_count']}/{len(dev_16_rows)} (rel_drop={sc_r['rel_drop']*100:.1f}%)")

                tested_cands = list(primary_candidates)
                if not any(x["clears_15pct_drop"] for x in scored_primary):
                    log("No primary candidate cleared >= 15% relative drop; running fallback int2_g64_sym on dev ...")
                    _eval_dev_nibble_candidate("int2_g64_sym")
                    tested_cands.append("int2_g64_sym")
                    dev_grade = grade_rows_with_lean(
                        rows=dev_all_rows, rec_by_id=val_all_map, prefix_cache=dev_pfx,
                        lean_bin=args.lean_bin, leanchecker_bin=args.leanchecker_bin,
                        verify_workers=args.verify_workers,
                    )

                scored_all = _score_candidates(tested_cands)
                prio = {
                    "siligoedel_v3_2_lora": 0,
                    "siligoedel_v3_2_zs": 1,
                    "int3_g64_sym": 2,
                    "int2_5_g64_sym": 3,
                    "nvfp4_e2m1_blk16": 4,
                    "int2_g64_sym": 5,
                }
                ideal = [x for x in scored_all if x["non_degenerate"] and 0.15 <= x["rel_drop"] <= 0.85]
                if ideal:
                    ideal.sort(key=lambda x: (abs(x["rel_drop"] - 0.40), prio[x["candidate"]]))
                    selected_scheme = ideal[0]["candidate"]
                    selection_reason = "ideal_non_degenerate_drop_closest_to_40pct"
                else:
                    nondeg = [x for x in scored_all if x["non_degenerate"]]
                    if nondeg:
                        nondeg.sort(key=lambda x: (-x["rel_drop"], prio[x["candidate"]]))
                        selected_scheme = nondeg[0]["candidate"]
                        selection_reason = "fallback_largest_non_degenerate_drop"
                    else:
                        scored_sorted = sorted(scored_all, key=lambda x: (-x["abs_drop"], prio[x["candidate"]]))
                        selected_scheme = scored_sorted[0]["candidate"]
                        selection_reason = "fallback_largest_drop_including_zero_dev"

                dev_m = dev_margins_by_cand[selected_scheme]
                dev_e = dev_entropies_by_cand[selected_scheme]
                q_tg10 = float(args.target_q10)
                q_tg5 = float(args.target_q5)
                tau_margin_10 = float(np.quantile(dev_m, q_tg10))
                tau_margin_5 = float(np.quantile(dev_m, q_tg5))
                tau_entropy_10 = float(np.quantile(dev_e, 1.0 - q_tg10))

                stage0_receipt = {
                    "stage": "stage0_dev_calibration",
                    "utc": utc_now_iso(),
                    "data_audit": data_audit,
                    "dev_prefix_cache": dev_pfx_stats,
                    "dev_bf16_pass1_count": bf16_dev_p1,
                    "candidates_scored": scored_all,
                    "selected_quant_scheme": selected_scheme,
                    "selection_reason": selection_reason,
                    "dev_calibration_tokens": int(dev_m.size),
                    "target_quantiles": {"q_tg10": q_tg10, "q_tg5": q_tg5},
                    "calibrated_thresholds_out_of_sample": {
                        "tau_margin_10": round(tau_margin_10, 6),
                        "tau_margin_5": round(tau_margin_5, 6),
                        "tau_entropy_10": round(tau_entropy_10, 6),
                        "dev_margin_median": round(float(np.median(dev_m)), 6),
                        "dev_entropy_median": round(float(np.median(dev_e)), 6),
                    },
                    "dev_lean_grade": dev_grade,
                    "dev_telemetry": dev_telem_by_cand,
                }
                _flush_json("stage0_dev_calibration_receipt.json", stage0_receipt)
                log(
                    f"Stage 0 SELECTED Q*={selected_scheme} ({selection_reason}) | "
                    f"tau_margin_10={tau_margin_10:.5f} tau_margin_5={tau_margin_5:.5f} tau_entropy_10={tau_entropy_10:.5f}"
                )

        # ===================================================================
        # PHASE 1A: Single-Model Native BF16 Arm A (s=0, 80/80) + H6 Teacher
        # ===================================================================
        log(f"=== PHASE 1A: Arm A BF16 (s=0, 80/80, eval_bs_single={args.eval_bs_single}) + Stage 1B H6 Teacher ===")
        sd_fp_single = sd_to_gpu(sd_fp_cpu, dev)
        model_fp_single = LazyCls(arch, sd_fp_single, str(dev))
        r_a0, t_a0 = run_arm_eval(
            arm_name="Arm_A_BF16", records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
            model_q=model_fp_single, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
            policy="none", sample_idx=0, max_new_tokens=args.max_new_tokens,
            eval_bs=args.eval_bs_single, base_seed=args.base_seed,
            temperature=0.0, top_p=1.0,
        )

        log("=== STAGE 1B: Capturing H6 Full-Vocab BF16 Teacher Logits on test_eval_80 ===")
        h6_items = build_h6_proof_sequences(eval_80_rows, test_pure_init_map, tokenizer)
        bf16_h6_ref = run_h6_teacher_capture(model_fp_single, h6_items)
        del model_fp_single, sd_fp_single
        gc.collect()
        torch.cuda.empty_cache()

        # ===================================================================
        # PHASE 1B: Single-Model Unpacked BF16 Arm B (s=0, 80/80) + STAGE 3 H6!
        # Running Stage 3 H6 right here reuses unpacked .slqw and seals H6 at ~min 14!
        # ===================================================================
        log(f"=== PHASE 1B: Arm B Quant Q*={selected_scheme} (Unpacked BF16, s=0, 80/80, eval_bs_single={args.eval_bs_single}) ===")
        if selected_scheme in ("siligoedel_v3_2_lora", "siligoedel_v3_2_zs"):
            sd_q_unp, _man_unp = unpack_slqw4_to_sd(
                slqw_path, device=str(dev), keep_embed_on_cpu=True, keep_d4_packed=False, verify_first=False
            )
            reusable_v32_unp = True
        else:
            sd_q_unp, _unp_info = build_unpacked_quant_bf16_sd(sd_fp_cpu, selected_scheme, dev)
            reusable_v32_unp = False
        model_q_unp = LazyCls(arch, sd_q_unp, str(dev))
        if selected_scheme == "siligoedel_v3_2_lora":
            model_q_unp.lora_modules = load_lora_safetensors(lora_v32_path, device=str(dev))

        with torch.no_grad():
            _p0_t = torch.tensor([eval_prompt_ids[0]], dtype=torch.int64, device=dev)
            q_unp_ref_logits = model_q_unp.forward(_p0_t, caches=None, last_only=True)[0, -1].float().cpu()
            del _p0_t

        r_b0, t_b0 = run_arm_eval(
            arm_name="Arm_B_Quant", records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
            model_q=model_q_unp, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
            policy="none", sample_idx=0, max_new_tokens=args.max_new_tokens,
            eval_bs=args.eval_bs_single, base_seed=args.base_seed,
            temperature=0.0, top_p=1.0,
        )

        # ===================================================================
        # STAGE 3: Direct H6 Test — Sleep-Phase Consolidation Margin Widening
        # ===================================================================
        log("=== STAGE 3: Direct H6 Test on ahrazzle/SiliGoedel-V3.2 (Pre-Sleep vs WT-NREM + USWS-MLP) ===")
        t_h6 = time.monotonic()
        if reusable_v32_unp:
            model_v32 = model_q_unp
            sd_v32 = sd_q_unp
        else:
            del model_q_unp, sd_q_unp
            gc.collect()
            torch.cuda.empty_cache()
            sd_v32, _man_v32 = unpack_slqw4_to_sd(
                slqw_path, device=str(dev), keep_embed_on_cpu=True, keep_d4_packed=False, verify_first=False
            )
            model_v32 = LazyCls(arch, sd_v32, str(dev))

        lora_pre = load_lora_safetensors(lora_v32_path, device=str(dev))
        model_v32.lora_modules = lora_pre
        h6_pre = eval_h6_model_pass(model_v32, h6_items, bf16_h6_ref)

        arm1_lora_path = Path(args.arm1_usws_lora_file).resolve()
        require(arm1_lora_path.is_file(), f"Missing Arm 1 USWS-MLP LoRA: {arm1_lora_path}")
        arm1_lora_sha = sha256_file(arm1_lora_path)
        lora_post = load_lora_safetensors(arm1_lora_path, device=str(dev))

        changed_keys: list[str] = []
        unchanged_keys: list[str] = []
        for lk in sorted(lora_pre.keys()):
            da = float((lora_post[lk][0].float() - lora_pre[lk][0].float()).abs().max().item())
            db = float((lora_post[lk][1].float() - lora_pre[lk][1].float()).abs().max().item())
            if da > 0.0 or db > 0.0:
                changed_keys.append(lk)
            else:
                unchanged_keys.append(lk)
        all_changed_mlp = all(k.endswith(".mlp.down_proj.weight") for k in changed_keys)
        log(
            f"Arm 1 USWS-MLP audit: changed={len(changed_keys)} (all_mlp_down={all_changed_mlp}), "
            f"unchanged={len(unchanged_keys)}, sha256={arm1_lora_sha[:16]}"
        )

        model_v32.lora_modules = lora_post
        h6_post = eval_h6_model_pass(model_v32, h6_items, bf16_h6_ref)
        del model_v32, sd_v32, lora_pre, lora_post, bf16_h6_ref
        if reusable_v32_unp:
            del model_q_unp, sd_q_unp
        gc.collect()
        torch.cuda.empty_cache()

        v33_report_path = Path(args.v33_lean_report_file).resolve()
        v32_solved_p4: set[str] = set()
        usws_solved_p4: set[str] = set()
        if v33_report_path.is_file():
            v33_rep = json.loads(v33_report_path.read_text(encoding="utf-8"))
            v32_solved_p4 = set(v33_rep["summary_by_group"]["Arm_V32_Anchor_Repro"]["solved_record_ids"])
            usws_solved_p4 = set(v33_rep["summary_by_group"]["Arm_V32_SNREM_USWS"]["solved_record_ids"])

        def _h6_block_stats(indices: Sequence[int]) -> dict[str, Any]:
            if not indices:
                return {"n_theorems": 0}
            pre_t = [h6_pre["per_theorem"][i] for i in indices]
            post_t = [h6_post["per_theorem"][i] for i in indices]
            return {
                "n_theorems": len(indices),
                "norm_margin_mean_per_thm": paired_wilcoxon_and_bootstrap(
                    np.array([x["mean_norm_margin"] for x in pre_t]),
                    np.array([x["mean_norm_margin"] for x in post_t]),
                ),
                "norm_margin_median_per_thm": paired_wilcoxon_and_bootstrap(
                    np.array([x["median_norm_margin"] for x in pre_t]),
                    np.array([x["median_norm_margin"] for x in post_t]),
                ),
                "bf16_norm_margin_mean_per_thm": paired_wilcoxon_and_bootstrap(
                    np.array([x["mean_bf16_norm_margin"] for x in pre_t]),
                    np.array([x["mean_bf16_norm_margin"] for x in post_t]),
                ),
                "raw_margin_mean_per_thm": paired_wilcoxon_and_bootstrap(
                    np.array([x["mean_margin"] for x in pre_t]),
                    np.array([x["mean_margin"] for x in post_t]),
                ),
                "delta_z_l2_mean_per_thm": paired_wilcoxon_and_bootstrap(
                    np.array([x["mean_dz_l2"] for x in pre_t]),
                    np.array([x["mean_dz_l2"] for x in post_t]),
                ),
                "flip_rate_per_thm": paired_wilcoxon_and_bootstrap(
                    np.array([x["flip_rate"] for x in pre_t]),
                    np.array([x["flip_rate"] for x in post_t]),
                ),
                "nll_per_thm": paired_wilcoxon_and_bootstrap(
                    np.array([x["mean_nll"] for x in pre_t]),
                    np.array([x["mean_nll"] for x in post_t]),
                ),
            }

        all_idx = list(range(len(h6_items)))
        h6_overall_thm = _h6_block_stats(all_idx)
        h6_by_module: dict[str, Any] = {}
        for mid in sorted({it["module_id"] for it in h6_items}):
            m_idx = [i for i, it in enumerate(h6_items) if it["module_id"] == mid]
            h6_by_module[mid] = _h6_block_stats(m_idx)

        h6_by_outcome: dict[str, Any] = {}
        if v32_solved_p4 or usws_solved_p4:
            strata = {
                "retained_solved_both": [
                    i for i, it in enumerate(h6_items)
                    if it["record_id"] in v32_solved_p4 and it["record_id"] in usws_solved_p4
                ],
                "gained_by_usws_sleep": [
                    i for i, it in enumerate(h6_items)
                    if it["record_id"] not in v32_solved_p4 and it["record_id"] in usws_solved_p4
                ],
                "lost_by_usws_sleep": [
                    i for i, it in enumerate(h6_items)
                    if it["record_id"] in v32_solved_p4 and it["record_id"] not in usws_solved_p4
                ],
                "unsolved_both": [
                    i for i, it in enumerate(h6_items)
                    if it["record_id"] not in v32_solved_p4 and it["record_id"] not in usws_solved_p4
                ],
            }
            for s_name, s_idx in strata.items():
                h6_by_outcome[s_name] = _h6_block_stats(s_idx)

        h6_token_level = {
            "n_tokens": int(h6_pre["tok_norm_margin"].size),
            "norm_margin": paired_wilcoxon_and_bootstrap(h6_pre["tok_norm_margin"], h6_post["tok_norm_margin"], n_boot=2000),
            "bf16_norm_margin": paired_wilcoxon_and_bootstrap(
                h6_pre["tok_bf16_norm_margin"], h6_post["tok_bf16_norm_margin"], n_boot=2000
            ),
            "raw_margin": paired_wilcoxon_and_bootstrap(h6_pre["tok_margin"], h6_post["tok_margin"], n_boot=2000),
            "delta_z_l2": paired_wilcoxon_and_bootstrap(h6_pre["tok_dz"], h6_post["tok_dz"], n_boot=2000),
            "flip_rate_pre": round(float(np.mean(h6_pre["tok_flip"])), 6),
            "flip_rate_post": round(float(np.mean(h6_post["tok_flip"])), 6),
            "nll_pre": round(float(np.mean(h6_pre["tok_nll"])), 6),
            "nll_post": round(float(np.mean(h6_post["tok_nll"])), 6),
        }

        nm_stat = h6_overall_thm["norm_margin_mean_per_thm"]
        dz_stat = h6_overall_thm["delta_z_l2_mean_per_thm"]
        if (
            nm_stat["delta_mean"] > 0.0
            and nm_stat["wilcoxon_p_two_sided"] < 0.05
            and nm_stat["delta_mean_boot_ci95"][0] > 0.0
        ):
            h6_verdict = "SUPPORTED"
        elif (nm_stat["delta_mean"] > 0.0) or (dz_stat["delta_mean"] < 0.0 and dz_stat["wilcoxon_p_two_sided"] < 0.05):
            h6_verdict = "PARTIAL"
        else:
            h6_verdict = "FALSIFIED"

        h6_receipt = {
            "stage": "stage3_h6_sleep_margin",
            "utc": utc_now_iso(),
            "wall_seconds": round(time.monotonic() - t_h6, 2),
            "v32_slqw_sha256": V32_SLQW_SHA256,
            "v32_lora_sha256": V32_LORA_SHA256,
            "arm1_usws_lora_sha256": arm1_lora_sha,
            "usws_audit": {
                "n_changed_adapters": len(changed_keys),
                "n_unchanged_adapters": len(unchanged_keys),
                "all_changed_are_mlp_down_proj": all_changed_mlp,
            },
            "total_proof_tokens": int(h6_pre["tok_norm_margin"].size),
            "theorem_level_primary": h6_overall_thm,
            "token_level_secondary": h6_token_level,
            "by_module": h6_by_module,
            "by_sleep_outcome": h6_by_outcome,
            "h6_verdict": h6_verdict,
        }
        _flush_json("stage3_h6_sleep_margin_receipt.json", h6_receipt)
        log(
            f"STAGE 3 H6 VERDICT={h6_verdict} | thm norm_margin delta={nm_stat['delta_mean']:+.5f} "
            f"(CI95={nm_stat['delta_mean_boot_ci95']}, p={nm_stat['wilcoxon_p_two_sided']:.4g}) | "
            f"dz_l2 delta={dz_stat['delta_mean']:+.5f} (p={dz_stat['wilcoxon_p_two_sided']:.4g})"
        )

        # Interim observability grade for Arm A vs Arm B Pass@1 (NO peeking!)
        interim_ab_grade = grade_rows_with_lean(
            rows=r_a0 + r_b0,
            rec_by_id=test_pure_init_map,
            prefix_cache=eval_pfx,
            lean_bin=args.lean_bin,
            leanchecker_bin=args.leanchecker_bin,
            verify_workers=args.verify_workers,
        )
        log(
            f"[Interim Held-Out A vs B Pass@1] BF16={interim_ab_grade['summary_by_arm']['Arm_A_BF16']['pass_at_1_count']}/80 | "
            f"Quant({selected_scheme})={interim_ab_grade['summary_by_arm']['Arm_B_Quant']['pass_at_1_count']}/80"
        )

        # ===================================================================
        # PHASE 1C: Dual-Model Resident BF16 + Packed Compiled Q* (C, C2, D, E)
        # ===================================================================
        sd_fp = sd_to_gpu(sd_fp_cpu, dev)
        del sd_fp_cpu
        gc.collect()
        model_fp = LazyCls(arch, sd_fp, str(dev))

        if selected_scheme in ("siligoedel_v3_2_lora", "siligoedel_v3_2_zs"):
            sd_q, _man_q = unpack_slqw4_to_sd(
                slqw_path, device=str(dev), keep_embed_on_cpu=True, keep_d4_packed=True, verify_first=False
            )
            q_build_info = {
                "scheme": selected_scheme,
                "bpw": 2.5299,
                "slqw_sha256": V32_SLQW_SHA256,
                "with_v32_lora": bool(selected_scheme == "siligoedel_v3_2_lora"),
            }
            if selected_scheme == "siligoedel_v3_2_lora":
                q_build_info["v32_lora_sha256"] = V32_LORA_SHA256
        else:
            sd_q, q_build_info = build_quant_sd_from_bf16(sd_fp, selected_scheme)
        model_q = LazyCls(arch, sd_q, str(dev))
        if selected_scheme == "siligoedel_v3_2_lora":
            model_q.lora_modules = load_lora_safetensors(lora_v32_path, device=str(dev))
        dual_vram_gib = torch.cuda.memory_allocated(dev) / float(GIB)
        eff_eval_bs_dual = min(int(args.eval_bs_dual), 12) if dual_vram_gib > 60.0 else int(args.eval_bs_dual)
        log(
            f"Dual-model VRAM (BF16 + {selected_scheme}): {dual_vram_gib:.2f} GiB | "
            f"eff_eval_bs_dual={eff_eval_bs_dual}"
        )

        with torch.no_grad():
            _p0_t = torch.tensor([eval_prompt_ids[0]], dtype=torch.int64, device=dev)
            q_pk_logits = model_q.forward(_p0_t, caches=None, last_only=True)[0, -1].float().cpu()
            del _p0_t
        parity_max_diff = float((q_pk_logits - q_unp_ref_logits).abs().max().item())
        parity_top1_match = bool(int(q_pk_logits.argmax().item()) == int(q_unp_ref_logits.argmax().item()))
        require(math.isfinite(parity_max_diff) and parity_max_diff < 1.0, f"Packed vs unpacked parity failed: {parity_max_diff}")
        q_build_info["packed_vs_unpacked_parity"] = {
            "max_abs_logit_diff": round(parity_max_diff, 6),
            "top1_match": parity_top1_match,
        }
        log(
            f"Live GPU packed-vs-unpacked parity check PASSED: "
            f"max_abs_logit_diff={parity_max_diff:.6f}, top1_match={parity_top1_match}"
        )

        # ===================================================================
        # STAGE 1: Full 80/80 Held-Out Greedy Pass@1 Across All 6 Arms
        # Uses CausalBudgetController (<=10.0% / <=5.0% hard cap, ZERO peeking!)
        # ===================================================================
        log(f"=== STAGE 1: Full 80/80 Held-Out Greedy Pass@1 (C, C2, D, E @ eval_bs_dual={eff_eval_bs_dual}) ===")
        all_eval_rows: list[dict[str, Any]] = []
        arm_telem_rounds: dict[str, list[dict[str, Any]]] = {}

        def _record_round(rows_r: list[dict[str, Any]], tel_r: dict[str, Any]) -> None:
            all_eval_rows.extend(rows_r)
            arm_telem_rounds.setdefault(tel_r["arm"], []).append(tel_r)

        _record_round(r_a0, t_a0)
        _record_round(r_b0, t_b0)

        # Arm C: TubeGuard-10% (causal budget-locked <= 10.0%, ZERO BF16 peeking)
        ctrl_tg10_s0 = CausalBudgetController(target_rate=0.095, hard_cap=0.100, init_thresh=-tau_margin_10)
        r_c0, t_c0 = run_arm_eval(
            arm_name="Arm_C_TubeGuard10", records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
            model_q=model_q, model_fp=model_fp, tokenizer=tokenizer, stop_ids=stop_ids,
            policy="tubeguard", budget_controller=ctrl_tg10_s0, sample_idx=0,
            max_new_tokens=args.max_new_tokens, eval_bs=eff_eval_bs_dual,
            base_seed=args.base_seed, temperature=0.0, top_p=1.0,
        )
        _record_round(r_c0, t_c0)
        matched_rand_rate_s0 = float(t_c0["empirical_escalation_rate"])
        log(
            f"  [Matched-Compute Lock] Arm C empirical escalation rate = {matched_rand_rate_s0*100:.3f}% | "
            f"ctrl={t_c0.get('controller_summary')}"
        )

        # Arm C2: TubeGuard-5% (causal budget-locked <= 5.0%, ZERO BF16 peeking)
        ctrl_tg5_s0 = CausalBudgetController(target_rate=0.048, hard_cap=0.050, init_thresh=-tau_margin_5)
        r_c20, t_c20 = run_arm_eval(
            arm_name="Arm_C2_TubeGuard5", records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
            model_q=model_q, model_fp=model_fp, tokenizer=tokenizer, stop_ids=stop_ids,
            policy="tubeguard", budget_controller=ctrl_tg5_s0, sample_idx=0,
            max_new_tokens=args.max_new_tokens, eval_bs=eff_eval_bs_dual,
            base_seed=args.base_seed, temperature=0.0, top_p=1.0,
        )
        _record_round(r_c20, t_c20)

        # Arm D: Random-10% Matched-Compute Null (exact empirical escalation rate of Arm C!)
        r_d0, t_d0 = run_arm_eval(
            arm_name="Arm_D_Random10", records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
            model_q=model_q, model_fp=model_fp, tokenizer=tokenizer, stop_ids=stop_ids,
            policy="random", random_rate=matched_rand_rate_s0, sample_idx=0,
            max_new_tokens=args.max_new_tokens, eval_bs=eff_eval_bs_dual,
            base_seed=args.base_seed, temperature=0.0, top_p=1.0,
        )
        _record_round(r_d0, t_d0)

        # Arm E: Entropy-10% Matched-Compute Null (IDENTICAL CausalBudgetController <= 10.0%!)
        ctrl_ent10_s0 = CausalBudgetController(target_rate=0.095, hard_cap=0.100, init_thresh=tau_entropy_10)
        r_e0, t_e0 = run_arm_eval(
            arm_name="Arm_E_Entropy10", records=eval_80_rows, prompt_ids_list=eval_prompt_ids,
            model_q=model_q, model_fp=model_fp, tokenizer=tokenizer, stop_ids=stop_ids,
            policy="entropy", budget_controller=ctrl_ent10_s0, sample_idx=0,
            max_new_tokens=args.max_new_tokens, eval_bs=eff_eval_bs_dual,
            base_seed=args.base_seed, temperature=0.0, top_p=1.0,
        )
        _record_round(r_e0, t_e0)

        stage1_cand_sha = _flush_jsonl("candidates_stage1_pass1.jsonl", all_eval_rows)
        stage1_grade = grade_rows_with_lean(
            rows=all_eval_rows, rec_by_id=test_pure_init_map, prefix_cache=eval_pfx,
            lean_bin=args.lean_bin, leanchecker_bin=args.leanchecker_bin,
            verify_workers=args.verify_workers,
        )
        stage1_comp = compute_arm_comparisons(
            stage1_grade["summary_by_arm"],
            metric_key="pass_at_1",
            ids_key="pass1_record_ids",
            arm_a="Arm_A_BF16",
            arm_b="Arm_B_Quant",
            arm_c="Arm_C_TubeGuard10",
            arm_d="Arm_D_Random10",
            arm_e="Arm_E_Entropy10",
            arm_c2="Arm_C2_TubeGuard5",
        )
        stage1_receipt = {
            "stage": "stage1_pass1_test_eval_80",
            "utc": utc_now_iso(),
            "elapsed_s": elapsed_s(),
            "selected_quant_scheme": selected_scheme,
            "candidates_sha256": stage1_cand_sha,
            "lean_grade": stage1_grade,
            "comparisons": stage1_comp,
            "arm_telemetry": {k: v[0] for k, v in arm_telem_rounds.items()},
        }
        _flush_json("stage1_pass1_receipt.json", stage1_receipt)
        log(
            f"STAGE 1 PASS@1 RESULTS (80/80): BF16={stage1_comp['counts']['bf16']}/80 | "
            f"Quant={stage1_comp['counts']['quant']}/80 | "
            f"TG10={stage1_comp['counts']['tubeguard_10']}/80 (rec={stage1_comp['gap_recovery_tubeguard_10']}, esc={t_c0['empirical_escalation_rate']*100:.2f}%) | "
            f"TG5={stage1_comp['counts']['tubeguard_5']}/80 (esc={t_c20['empirical_escalation_rate']*100:.2f}%) | "
            f"Rand10={stage1_comp['counts']['random_10']}/80 (esc={t_d0['empirical_escalation_rate']*100:.2f}%) | "
            f"Ent10={stage1_comp['counts']['entropy_10']}/80 (esc={t_e0['empirical_escalation_rate']*100:.2f}%) | "
            f"McNemar(TG10 vs Rand10) p={stage1_comp['mcnemar_exact']['tg10_vs_random10']['p_two_sided']}"
        )

        # Helper to build & atomically flush master receipt (called after Stage 1 + after each Stage 2 round!)
        def _flush_master(
            cur_k: int,
            s2_n: int,
            s2_ids: list[str],
            cur_s2_grade: Mapping[str, Any],
            cur_s2_comp: Mapping[str, Any],
            s2_rounds: list[dict[str, Any]],
        ) -> str:
            c1 = stage1_comp
            rec1 = c1["gap_recovery_tubeguard_10"]
            mc1_rand = c1["mcnemar_exact"]["tg10_vs_random10"]
            tg10_rate_p1 = float(arm_telem_rounds["Arm_C_TubeGuard10"][0]["empirical_escalation_rate"])

            if c1["bf16_minus_quant_gap"] <= 0:
                primary_verdict = "DEGENERATE_NO_QUANT_GAP"
            elif (
                rec1 is not None
                and rec1 >= 0.60
                and c1["counts"]["tubeguard_10"] > c1["counts"]["random_10"]
                and mc1_rand["p_two_sided"] < 0.05
                and tg10_rate_p1 <= 0.12
            ):
                primary_verdict = "SUPPORTED"
            elif (
                rec1 is not None
                and rec1 >= 0.60
                and c1["counts"]["tubeguard_10"] > c1["counts"]["random_10"]
                and tg10_rate_p1 <= 0.12
            ):
                primary_verdict = "PARTIAL_DIRECTIONAL_P_GE_005"
            elif rec1 is not None and rec1 >= 0.30 and c1["counts"]["tubeguard_10"] > c1["counts"]["random_10"]:
                primary_verdict = "PARTIAL"
            else:
                primary_verdict = "FALSIFIED"

            passk_verdict = None
            if cur_k > 1:
                ck = cur_s2_comp
                reck = ck["gap_recovery_tubeguard_10"]
                mck_rand = ck["mcnemar_exact"]["tg10_vs_random10"]
                if ck["bf16_minus_quant_gap"] <= 0:
                    passk_verdict = "DEGENERATE_NO_QUANT_GAP"
                elif reck is not None and reck >= 0.60 and ck["counts"]["tubeguard_10"] > ck["counts"]["random_10"] and mck_rand["p_two_sided"] < 0.05:
                    passk_verdict = "SUPPORTED"
                elif reck is not None and reck >= 0.60 and ck["counts"]["tubeguard_10"] > ck["counts"]["random_10"]:
                    passk_verdict = "PARTIAL_DIRECTIONAL_P_GE_005"
                elif reck is not None and reck >= 0.30 and ck["counts"]["tubeguard_10"] > ck["counts"]["random_10"]:
                    passk_verdict = "PARTIAL"
                else:
                    passk_verdict = "FALSIFIED"

            agg_arm_telemetry: dict[str, Any] = {}
            for arm_k, rlist in sorted(arm_telem_rounds.items()):
                tot_tok = sum(int(x["total_gen_tokens"]) for x in rlist)
                tot_st = sum(int(x["total_steps"]) for x in rlist)
                tot_es = sum(int(x["escalated_steps"]) for x in rlist)
                tot_ch = sum(int(x["escalated_token_changed"]) for x in rlist)
                tot_w = sum(float(x["wall_seconds"]) for x in rlist)
                tot_ej = sum(float(x["nvml"].get("energy_j_total") or 0.0) for x in rlist)
                avg_pw = (tot_ej / tot_w) if tot_w > 0.0 else None
                agg_arm_telemetry[arm_k] = {
                    "rounds_completed": len(rlist),
                    "total_gen_tokens": tot_tok,
                    "total_steps": tot_st,
                    "escalated_steps": tot_es,
                    "empirical_escalation_rate": round(float(tot_es) / float(max(tot_st, 1)), 6),
                    "escalated_token_changed": tot_ch,
                    "escalated_token_change_rate": round(float(tot_ch) / float(max(tot_es, 1)), 6) if tot_es > 0 else 0.0,
                    "wall_seconds": round(tot_w, 2),
                    "throughput_tok_s": round(float(tot_tok) / max(tot_w, 1e-6), 2),
                    "peak_vram_gib": max(float(x["peak_vram_gib"]) for x in rlist),
                    "nvml_avg_power_w": round(avg_pw, 3) if avg_pw is not None else None,
                    "energy_j_total": round(tot_ej, 3),
                    "energy_wh_run": round(tot_ej / 3600.0, 5),
                    "energy_j_per_tok": round(tot_ej / float(tot_tok), 6) if tot_tok > 0 else None,
                    "energy_tok_per_j": round(float(tot_tok) / tot_ej, 4) if (tot_tok > 0 and tot_ej > 0.0) else None,
                    "nvml_methodology_disclaimer": ENERGY_DISCLAIMER,
                    "per_round": rlist,
                }

            master_receipt = {
                "schema": "tubeguard_e2e_lean4_master_receipt.v1",
                "utc": utc_now_iso(),
                "total_wall_seconds": elapsed_s(),
                "hardware": {
                    "gpu_name": gpu_name,
                    "vram_total_gib": vram_total_gib,
                    "lean_version": "4.36.0",
                    "axiom_mode": "pure_init",
                    "use_leanchecker_fresh": True,
                    "nvml_methodology_disclaimer": ENERGY_DISCLAIMER,
                },
                "models": {
                    "bf16_anchor_repo": UPSTREAM_REPO,
                    "bf16_anchor_rev": UPSTREAM_REV,
                    "siligoedel_v32_repo": SILIGOEDEL_REPO,
                    "siligoedel_v32_rev": SILIGOEDEL_REV,
                    "selected_quant_scheme": selected_scheme,
                    "quant_build_info": q_build_info,
                },
                "preregistered_gates": {
                    "primary_gap_recovery_min": 0.60,
                    "primary_beat_random_mcnemar_alpha": 0.05,
                    "escalation_budget_target": 0.10,
                    "escalation_controller": "causal_online_pi_quantile_budget_locked",
                    "zero_bf16_peeking": True,
                    "disjoint_dev_calibration": True,
                },
                "data_audit": data_audit,
                "prefix_cache_stats": {
                    "dev_16": dev_pfx_stats,
                    "test_eval_80": eval_pfx_stats,
                },
                "stage0_dev_calibration": stage0_receipt,
                "stage1_pass1": {
                    "n_theorems": 80,
                    "comparisons": stage1_comp,
                    "lean_grade_summary": stage1_grade["summary_by_arm"],
                    "total_axiom_violations": stage1_grade["total_axiom_violations"],
                },
                "stage2_passk": {
                    "completed_k": cur_k,
                    "n_theorems": s2_n,
                    "record_ids": s2_ids,
                    "comparisons": cur_s2_comp,
                    "lean_grade_summary": cur_s2_grade["summary_by_arm"],
                    "total_axiom_violations": cur_s2_grade["total_axiom_violations"],
                    "rounds": s2_rounds,
                },
                "arm_telemetry_aggregated": agg_arm_telemetry,
                "stage3_h6_sleep_margin": h6_receipt,
                "verdicts": {
                    "primary_pass1_e2e_tubeguard": primary_verdict,
                    "secondary_passk_e2e_tubeguard": passk_verdict,
                    "h6_sleep_margin_widening": h6_verdict,
                },
            }
            m_sha = _flush_json("tubeguard_e2e_lean4_master_receipt.json", master_receipt)
            log(
                f"Master receipt sealed sha256={m_sha[:16]} | "
                f"primary={primary_verdict} | pass{cur_k}={passk_verdict} (N={s2_n}) | h6={h6_verdict} | "
                f"wall={elapsed_s():.1f}s"
            )
            return m_sha

        # Build deterministic stratified Stage 2 subset (default 40/80 = 8 per module across 5 modules)
        s2_target_n = min(int(args.stage2_eval_size), len(eval_80_rows))
        if s2_target_n >= len(eval_80_rows):
            stage2_indices = list(range(len(eval_80_rows)))
        else:
            by_mod_idx: dict[str, list[int]] = {}
            for i_r, r_item in enumerate(eval_80_rows):
                by_mod_idx.setdefault(str(r_item["module_id"]), []).append(i_r)
            chosen_idx: list[int] = []
            mods_sorted = sorted(by_mod_idx.keys())
            per_m = s2_target_n // len(mods_sorted)
            for mid in mods_sorted:
                idxs = sorted(by_mod_idx[mid], key=lambda ii: str(eval_80_rows[ii]["record_id"]))
                stride = max(1, len(idxs) // max(per_m, 1))
                chosen_idx.extend([idxs[(j * stride) % len(idxs)] for j in range(min(per_m, len(idxs)))])
            chosen_set = set(chosen_idx)
            for ii in range(len(eval_80_rows)):
                if len(chosen_set) >= s2_target_n:
                    break
                if ii not in chosen_set:
                    chosen_set.add(ii)
            stage2_indices = sorted(chosen_set)

        stage2_rows_meta = [eval_80_rows[i] for i in stage2_indices]
        stage2_prompt_ids = [eval_prompt_ids[i] for i in stage2_indices]
        stage2_id_set = {str(r["record_id"]) for r in stage2_rows_meta}
        stage2_id_list = sorted(stage2_id_set)

        # Seed Stage 2 with s=0 rows of those stratified theorems across the 5 core arms
        core5_arms = {"Arm_A_BF16", "Arm_B_Quant", "Arm_C_TubeGuard10", "Arm_D_Random10", "Arm_E_Entropy10"}
        stage2_eval_rows: list[dict[str, Any]] = [
            row for row in all_eval_rows
            if (row["arm"] in core5_arms and str(row["record_id"]) in stage2_id_set)
        ]

        # Immediately flush initial complete master receipt (Stage 0 + Stage 1 80/80 + Stage 3 H6 80/80!)
        completed_k = 1
        latest_s2_grade = stage1_grade
        latest_s2_comp = stage1_comp
        stage2_rounds_summary: list[dict[str, Any]] = []
        _flush_master(1, 80, sorted(eval_ids), latest_s2_grade, latest_s2_comp, stage2_rounds_summary)

        # ===================================================================
        # STAGE 2: Round-Robin Pass@k Extension (s=1..3 on Stratified 40/80)
        # ===================================================================
        soft_cutoff_s = float(args.soft_stage2_cutoff_minutes) * 60.0
        for s_idx in range(1, int(args.max_k_eval)):
            el_now = time.monotonic() - START_MONO
            if el_now >= soft_cutoff_s:
                log(f"Stage 2 soft wall-clock cutoff reached ({el_now/60.0:.1f}m >= {args.soft_stage2_cutoff_minutes}m); stopping cleanly!")
                break
            log(
                f"=== STAGE 2: Pass@{s_idx + 1} Round (s={s_idx}, N={len(stage2_rows_meta)}, "
                f"T=0.6, top_p=0.95 | elapsed={el_now/60.0:.1f}m) ==="
            )

            ra, ta = run_arm_eval(
                arm_name="Arm_A_BF16", records=stage2_rows_meta, prompt_ids_list=stage2_prompt_ids,
                model_q=model_fp, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
                policy="none", sample_idx=s_idx, max_new_tokens=args.max_new_tokens,
                eval_bs=eff_eval_bs_dual, base_seed=args.base_seed, temperature=0.6, top_p=0.95,
            )
            stage2_eval_rows.extend(ra)
            arm_telem_rounds.setdefault(ta["arm"], []).append(ta)

            rb, tb = run_arm_eval(
                arm_name="Arm_B_Quant", records=stage2_rows_meta, prompt_ids_list=stage2_prompt_ids,
                model_q=model_q, model_fp=None, tokenizer=tokenizer, stop_ids=stop_ids,
                policy="none", sample_idx=s_idx, max_new_tokens=args.max_new_tokens,
                eval_bs=eff_eval_bs_dual, base_seed=args.base_seed, temperature=0.6, top_p=0.95,
            )
            stage2_eval_rows.extend(rb)
            arm_telem_rounds.setdefault(tb["arm"], []).append(tb)

            ctrl_tg10_s = CausalBudgetController(target_rate=0.095, hard_cap=0.100, init_thresh=-tau_margin_10)
            rc, tc = run_arm_eval(
                arm_name="Arm_C_TubeGuard10", records=stage2_rows_meta, prompt_ids_list=stage2_prompt_ids,
                model_q=model_q, model_fp=model_fp, tokenizer=tokenizer, stop_ids=stop_ids,
                policy="tubeguard", budget_controller=ctrl_tg10_s, sample_idx=s_idx,
                max_new_tokens=args.max_new_tokens, eval_bs=eff_eval_bs_dual,
                base_seed=args.base_seed, temperature=0.6, top_p=0.95,
            )
            stage2_eval_rows.extend(rc)
            arm_telem_rounds.setdefault(tc["arm"], []).append(tc)
            matched_r_s = float(tc["empirical_escalation_rate"])

            rd, td = run_arm_eval(
                arm_name="Arm_D_Random10", records=stage2_rows_meta, prompt_ids_list=stage2_prompt_ids,
                model_q=model_q, model_fp=model_fp, tokenizer=tokenizer, stop_ids=stop_ids,
                policy="random", random_rate=matched_r_s, sample_idx=s_idx,
                max_new_tokens=args.max_new_tokens, eval_bs=eff_eval_bs_dual,
                base_seed=args.base_seed, temperature=0.6, top_p=0.95,
            )
            stage2_eval_rows.extend(rd)
            arm_telem_rounds.setdefault(td["arm"], []).append(td)

            ctrl_ent10_s = CausalBudgetController(target_rate=0.095, hard_cap=0.100, init_thresh=tau_entropy_10)
            re_r, te = run_arm_eval(
                arm_name="Arm_E_Entropy10", records=stage2_rows_meta, prompt_ids_list=stage2_prompt_ids,
                model_q=model_q, model_fp=model_fp, tokenizer=tokenizer, stop_ids=stop_ids,
                policy="entropy", budget_controller=ctrl_ent10_s, sample_idx=s_idx,
                max_new_tokens=args.max_new_tokens, eval_bs=eff_eval_bs_dual,
                base_seed=args.base_seed, temperature=0.6, top_p=0.95,
            )
            stage2_eval_rows.extend(re_r)
            arm_telem_rounds.setdefault(te["arm"], []).append(te)

            completed_k = s_idx + 1
            cand_sha_k = _flush_jsonl(f"candidates_stage2_n{len(stage2_rows_meta)}_pass{completed_k}.jsonl", stage2_eval_rows)
            latest_s2_grade = grade_rows_with_lean(
                rows=stage2_eval_rows, rec_by_id=test_pure_init_map, prefix_cache=eval_pfx,
                lean_bin=args.lean_bin, leanchecker_bin=args.leanchecker_bin,
                verify_workers=args.verify_workers,
            )
            latest_s2_comp = compute_arm_comparisons(
                latest_s2_grade["summary_by_arm"],
                metric_key=f"pass_at_{completed_k}",
                ids_key="solved_record_ids",
                arm_a="Arm_A_BF16",
                arm_b="Arm_B_Quant",
                arm_c="Arm_C_TubeGuard10",
                arm_d="Arm_D_Random10",
                arm_e="Arm_E_Entropy10",
            )
            rd_sum = {
                "completed_k": completed_k,
                "n_theorems": len(stage2_rows_meta),
                "elapsed_s": elapsed_s(),
                "candidates_sha256": cand_sha_k,
                "comparisons": latest_s2_comp,
                "round_escalation_rates": {
                    "Arm_C_TubeGuard10": tc["empirical_escalation_rate"],
                    "Arm_D_Random10": td["empirical_escalation_rate"],
                    "Arm_E_Entropy10": te["empirical_escalation_rate"],
                },
            }
            stage2_rounds_summary.append(rd_sum)
            _flush_json(f"stage2_pass{completed_k}_receipt.json", {"round": rd_sum, "lean_grade": latest_s2_grade})
            log(
                f"STAGE 2 PASS@{completed_k} (N={len(stage2_rows_meta)}): "
                f"BF16={latest_s2_comp['counts']['bf16']}/{len(stage2_rows_meta)} | "
                f"Quant={latest_s2_comp['counts']['quant']}/{len(stage2_rows_meta)} | "
                f"TG10={latest_s2_comp['counts']['tubeguard_10']}/{len(stage2_rows_meta)} (rec={latest_s2_comp['gap_recovery_tubeguard_10']}) | "
                f"Rand10={latest_s2_comp['counts']['random_10']}/{len(stage2_rows_meta)} | "
                f"Ent10={latest_s2_comp['counts']['entropy_10']}/{len(stage2_rows_meta)} | "
                f"McNemar(TG10 vs Rand10) p={latest_s2_comp['mcnemar_exact']['tg10_vs_random10']['p_two_sided']}"
            )
            _flush_master(
                completed_k, len(stage2_rows_meta), stage2_id_list, latest_s2_grade, latest_s2_comp, stage2_rounds_summary
            )

    del model_q, sd_q, model_fp, sd_fp
    gc.collect()
    torch.cuda.empty_cache()
    log(f"ALL STAGES COMPLETE! Total wall={elapsed_s():.1f}s")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live Autoregressive TubeGuard Lean 4.36.0 + H6 Experiment")
    p.add_argument("--cpu-selftest", action="store_true", help="Run pure-CPU selftest (+ optional Lean smoke)")
    p.add_argument("--core-dir", type=str, default="/mnt/siligoedel_v32_sleep")
    p.add_argument("--sgq4-dir", type=str, default="/mnt/tubeguard_e2e_lean4/sgq4")
    p.add_argument("--test-eval-file", type=str, default="/mnt/siligoedel_v32_data/data_pkg/test_eval_80.jsonl")
    p.add_argument("--cal-train-file", type=str, default="/mnt/siligoedel_v32_data/data_pkg/cal_train_128.jsonl")
    p.add_argument(
        "--arm1-usws-lora-file",
        type=str,
        default="/mnt/siligoedel_v32_sleep/receipts/lora_arm1_snrem_usws.safetensors",
    )
    p.add_argument(
        "--v33-lean-report-file",
        type=str,
        default="/mnt/siligoedel_v32_sleep/receipts/lean_eval_80_report.json",
    )
    p.add_argument("--reuse-stage0-receipt", type=str, default="")
    p.add_argument("--lean-bin", type=str, default="/tmp/lean436/bin/lean")
    p.add_argument("--leanchecker-bin", type=str, default="/tmp/lean436/bin/leanchecker")
    p.add_argument("--out-dir", type=str, default="/tmp/tubeguard_e2e_out")
    p.add_argument("--bucket-dir", type=str, default="/mnt/tubeguard_e2e_lean4/receipts")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dev-size", type=int, default=16)
    p.add_argument("--dev-bs", type=int, default=16)
    p.add_argument("--eval-bs-single", type=int, default=27)
    p.add_argument("--eval-bs-dual", type=int, default=20)
    p.add_argument("--stage2-eval-size", type=int, default=40)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--max-k-eval", type=int, default=4)
    p.add_argument("--verify-workers", type=int, default=8)
    p.add_argument("--base-seed", type=int, default=20261214)
    p.add_argument("--target-q10", type=float, default=0.092)
    p.add_argument("--target-q5", type=float, default=0.046)
    p.add_argument("--soft-stage2-cutoff-minutes", type=float, default=66.0)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cpu_selftest:
        lb = args.lean_bin if (args.lean_bin and Path(args.lean_bin).is_file()) else None
        lcb = args.leanchecker_bin if (args.leanchecker_bin and Path(args.leanchecker_bin).is_file()) else None
        sgq4 = Path(args.sgq4_dir) if Path(args.sgq4_dir).is_dir() else None
        run_cpu_selftest(core_dir=Path(args.core_dir), sgq4_dir=sgq4, lean_bin=lb, leanchecker_bin=lcb)
        return 0
    run_gpu_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
