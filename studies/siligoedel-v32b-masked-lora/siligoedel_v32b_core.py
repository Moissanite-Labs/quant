#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SiliGoedel-V3.2 Core Engine: .slqw v4 Codec/Unpacker, PC-WSC+DRQ, Schmitt Stabilizer & Batched Qwen3.5.

Exact algebraic compounding onto SiliGoedel-V3 (Qwen3.5 27.36B dense hybrid 3:1 GDN + GQA):
  1. Bit-exact .slqw v4 binary format (D4_SHIFT256_H64, E8_H64, MXFP8_G32, FP32_RAW, 0.0 RT err).
  2. Exact H64-basis PC-WSC+DRQ (H_a = H + 0.15 * mean_diag(H) * I) with block-Cholesky b=4 / b=8
     Schur-complement error propagation and monotonic Lattice-DRQ refinement inside .slqw v4.
  3. Exact-integer SchmittProofLoopStabilizer (hysteretic dual-threshold cycle breaker with
     strict zero-modification identity when unlatched).
  4. Exact left-padded batched Qwen35TextModel with per-sequence CPU RNG coupling.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import struct
import sys
import threading
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# 0. Exact Constants, Binary Structs & Fail-Closed Helpers
# ---------------------------------------------------------------------------

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

SLQW_MAGIC = 0x534C5157  # Exact SiliGoedel-V3 / libsili_vertical.so .slqw v4 magic
SLQW_VERSION_V4 = 4
SLQW_V4_HEADER_BYTES = 256
_SLQW4_HDR_STRUCT = struct.Struct("<21I4Q4I32s92s")

CODEC_E8_H64 = 3
CODEC_MXFP8_G32 = 4
CODEC_FP32_RAW = 5
CODEC_D4_SHIFT256_H64 = 8

CODEC_ID_TO_NAME: dict[int, str] = {
    CODEC_FP32_RAW: "FP32_RAW",
    CODEC_D4_SHIFT256_H64: "D4_SHIFT256_H64",
    CODEC_E8_H64: "E8_H64",
    CODEC_MXFP8_G32: "MXFP8_G32",
}

CODEC_BPW_FRAC: dict[int, tuple[int, int]] = {
    CODEC_D4_SHIFT256_H64: (17, 8),   # 2.125 bpw exact
    CODEC_E8_H64: (33, 8),            # 4.125 bpw exact
    CODEC_MXFP8_G32: (33, 4),         # 8.25 bpw exact
    CODEC_FP32_RAW: (32, 1),          # 32.0 bpw exact
}

SKU_ID_B2 = 2
FLAG_KN_APPLIED = 1 << 0
FLAG_DETREDUCE_VERIFIED = 1 << 1
FLAG_VIT_STRIPPED = 1 << 7

ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable "
    "variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

PURE_INIT_LEAN_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "p1_add_comm_assoc",
        "theorem": "theorem p1_add_comm_assoc (a b c : Nat) : a + (b + c) = c + (a + b) := by",
    },
    {
        "id": "p2_mul_add_distrib",
        "theorem": "theorem p2_mul_add_distrib (a b c : Nat) : (a + b) * c = c * a + b * c := by",
    },
    {
        "id": "p3_list_reverse_length",
        "theorem": "theorem p3_list_reverse_length {α : Type} (xs ys : List α) : (xs ++ ys).reverse.length = ys.length + xs.length := by",
    },
    {
        "id": "p4_nat_ineq_omega",
        "theorem": "theorem p4_nat_ineq_omega (n m : Nat) (h1 : 2 * n + m ≤ 10) (h2 : m ≥ 4) : n ≤ 3 := by",
    },
    {
        "id": "p5_bool_demorgan",
        "theorem": "theorem p5_bool_demorgan (a b : Bool) : (!(a && b)) = ((!a) || (!b)) := by",
    },
    {
        "id": "p6_exists_even_square",
        "theorem": "theorem p6_exists_even_square (n : Nat) : ∃ k : Nat, (2 * n) * (2 * n) = 4 * k := by",
    },
)


class SiliGoedelError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        self.message = str(message)
        super().__init__(f"[{self.code}] {self.message}")


def require(cond: bool, code: str, message: str) -> None:
    if cond is not True:
        raise SiliGoedelError(code, message)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", file=sys.stderr, flush=True)


def sanitize_zero_float(x: float) -> float:
    f = float(x)
    require(math.isfinite(f), "NONFINITE_FLOAT", f"non-finite float: {x!r}")
    if f == 0.0 and math.copysign(1.0, f) < 0.0:
        return 0.0
    return f


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def write_sealed_json(path: Path, payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    sha = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    body["receipt_sha256"] = sha
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return sha


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(8 * MIB)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def iris_fmix32_py(h: int) -> int:
    h &= 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def compute_iris_v4(tensor_entries: Sequence[Mapping[str, Any]], payload_crc32: int) -> tuple[int, int]:
    h_step = 0x9E3779B9
    h_full = iris_fmix32_py(payload_crc32 ^ 0x534C5157)
    for ent in tensor_entries:
        name_crc = zlib.crc32(str(ent["name"]).encode("utf-8")) & 0xFFFFFFFF
        h_step = iris_fmix32_py(h_step ^ int(ent["crc32"]) ^ name_crc)
        h_full = iris_fmix32_py(
            h_full ^ ((int(ent["offset"]) & 0xFFFFFFFF) ^ int(ent["nbytes"]) ^ int(ent["crc32"]))
        )
    return h_step, h_full


def fp8_e4m3fn_byte_to_float_py(byte_val: int) -> float:
    sign = -1.0 if ((byte_val >> 7) & 1) else 1.0
    exp = (byte_val >> 3) & 0x0F
    mant = byte_val & 0x07
    if exp == 0:
        return sign * (float(mant) / 8.0) * (2.0 ** -6)
    if exp == 15 and mant == 7:
        return float("nan")
    return sign * (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))


FP8_E4M3FN_LUT: tuple[float, ...] = tuple(fp8_e4m3fn_byte_to_float_py(b) for b in range(256))

_CB_VALS = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
D4_SHIFT256_LUT: tuple[tuple[float, float, float, float], ...] = tuple(
    (a, b, c, d)
    for a in _CB_VALS
    for b in _CB_VALS
    for c in _CB_VALS
    for d in _CB_VALS
    if (int(round(a + b + c + d)) % 2 == 0) and (a * a + b * b + c * c + d * d <= 9.0 + 1e-9)
)
require(len(D4_SHIFT256_LUT) == 256, "BAD_D4_LUT", f"expected 256 D4 points, got {len(D4_SHIFT256_LUT)}")

E8_SHIFT: tuple[float, ...] = tuple(
    (0.5 if i == 0 else 0.0) + 1.37e-6 * (0.31 + (0.66 * i) / 7.0)
    for i in range(8)
)

E8_B: tuple[tuple[float, ...], ...] = (
    (2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0),
    (0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
)


def _build_d4_nn_table(k: int = 8) -> tuple[tuple[int, ...], ...]:
    """Precompute k nearest distinct neighbors for each D4_SHIFT256 codeword (for Lattice-DRQ)."""
    rows: list[tuple[int, ...]] = []
    for i, pi in enumerate(D4_SHIFT256_LUT):
        dists: list[tuple[float, int]] = []
        for j, pj in enumerate(D4_SHIFT256_LUT):
            if i == j:
                continue
            d2 = sum((pi[m] - pj[m]) ** 2 for m in range(4))
            dists.append((d2, j))
        dists.sort()
        rows.append(tuple(idx for _, idx in dists[:k]))
    return tuple(rows)


D4_SHIFT256_NN8: tuple[tuple[int, ...], ...] = _build_d4_nn_table(8)


def expected_packed_bytes(shape: Sequence[int], codec_id: int) -> int:
    n_el = 1
    for d in shape:
        require(type(d) is int and d > 0, "BAD_SHAPE", f"bad dim {d!r} in {shape!r}")
        n_el *= d
    if codec_id == CODEC_FP32_RAW:
        return n_el * 4
    if codec_id == CODEC_MXFP8_G32:
        require((shape[-1] % 32) == 0 and (n_el % 32) == 0, "BAD_DIM_32", f"{shape}")
        return (n_el // 32) * 33
    if codec_id == CODEC_D4_SHIFT256_H64:
        require((shape[-1] % 64) == 0 and (n_el % 64) == 0, "BAD_DIM_64", f"{shape}")
        return (n_el // 64) * 17
    if codec_id == CODEC_E8_H64:
        require((shape[-1] % 64) == 0 and (n_el % 64) == 0, "BAD_DIM_64", f"{shape}")
        return (n_el // 64) * 33
    raise SiliGoedelError("BAD_CODEC", f"unsupported codec_id={codec_id}")


def classify_goedel_tensor(name: str) -> tuple[str, int, str] | None:
    """Return (group, codec_id, residency) or None if dead vision tensor (stripped)."""
    if name.startswith("model.visual."):
        return None
    if name == "model.language_model.embed_tokens.weight":
        return ("embed_tokens", CODEC_MXFP8_G32, "cpu_mmap")
    if name == "lm_head.weight":
        return ("lm_head", CODEC_E8_H64, "gpu_resident")
    if name == "model.language_model.norm.weight":
        return ("norms_and_small", CODEC_FP32_RAW, "gpu_resident")
    if (
        name.endswith(".input_layernorm.weight")
        or name.endswith(".post_attention_layernorm.weight")
        or name.endswith(".q_norm.weight")
        or name.endswith(".k_norm.weight")
        or name.endswith(".linear_attn.norm.weight")
        or name.endswith(".linear_attn.conv1d.weight")
        or name.endswith(".linear_attn.A_log")
        or name.endswith(".linear_attn.dt_bias")
    ):
        return ("norms_and_small", CODEC_FP32_RAW, "gpu_resident")
    if name.endswith(".linear_attn.in_proj_a.weight") or name.endswith(".linear_attn.in_proj_b.weight"):
        return ("gdn_gate_ab_mat", CODEC_MXFP8_G32, "gpu_resident")
    if name.endswith(".self_attn.k_proj.weight") or name.endswith(".self_attn.v_proj.weight"):
        return ("full_attn_kv_mat", CODEC_E8_H64, "gpu_resident")
    if name.endswith(".self_attn.q_proj.weight") or name.endswith(".self_attn.o_proj.weight"):
        return ("full_attn_qo_mat", CODEC_D4_SHIFT256_H64, "gpu_resident")
    if (
        name.endswith(".linear_attn.in_proj_qkv.weight")
        or name.endswith(".linear_attn.in_proj_z.weight")
        or name.endswith(".linear_attn.out_proj.weight")
    ):
        return ("gdn_linear_attn_mat", CODEC_D4_SHIFT256_H64, "gpu_resident")
    if (
        name.endswith(".mlp.gate_proj.weight")
        or name.endswith(".mlp.up_proj.weight")
        or name.endswith(".mlp.down_proj.weight")
    ):
        return ("dense_mlp_mat", CODEC_D4_SHIFT256_H64, "gpu_resident")
    raise SiliGoedelError("UNKNOWN_TENSOR", f"unclassified tensor: {name!r}")


# ---------------------------------------------------------------------------
# 1. Exact Schmitt Proof-Loop Stabilizer (Exact-Integer Hysteresis Trigger)
# ---------------------------------------------------------------------------

def schmitt_step_int(theta_low: int, theta_high: int, latched: bool, val: int) -> bool:
    """Exact-integer Schmitt trigger hysteresis step (theta_low < theta_high)."""
    if latched:
        return val >= theta_low
    return val >= theta_high


@dataclass(frozen=True)
class SchmittConfig:
    enabled: bool = True
    theta_low: int = 4
    theta_high: int = 8
    v_max: int = 32
    step_up: int = 2
    step_down: int = 1
    min_period: int = 3
    max_period: int = 64
    min_match: int = 12
    require_full_period: bool = True
    penalty: float = 10.0
    max_banned: int = 4

    def validate(self) -> None:
        require(0 < self.theta_low < self.theta_high <= self.v_max, "BAD_SCHMITT_THRESH", "require 0 < theta_low < theta_high <= v_max")
        require(self.step_up > 0 and self.step_down > 0, "BAD_SCHMITT_STEP", "step_up/step_down must be positive")
        require(2 <= self.min_period <= self.max_period, "BAD_SCHMITT_PERIOD", "invalid period bounds")
        require(self.min_match >= 4, "BAD_SCHMITT_MATCH", "min_match must be >= 4")
        require(math.isfinite(self.penalty) and 0.0 < self.penalty <= 50.0, "BAD_SCHMITT_PEN", "penalty must be bounded in (0, 50]")
        require(self.max_banned >= 1, "BAD_SCHMITT_MAX_BANNED", "max_banned must be >= 1")


class SchmittProofLoopStabilizer:
    """Per-sequence exact-integer Schmitt trigger for Lean 4 tactic-loop suppression.

    Mathematical Invariant (Zero-False-Positive Identity):
      When latched == False, apply_logits() returns logits completely unmodified (bit-exact).
      When latched == True, apply_logits() subtracts a bounded penalty from exact cycle-continuation
      token IDs while strictly protecting EOS and closing-fence tokens.
    """

    def __init__(self, cfg: SchmittConfig, protected_ids: Sequence[int] = ()) -> None:
        cfg.validate()
        self.cfg = cfg
        self.protected_ids: frozenset[int] = frozenset(int(x) for x in protected_ids)
        self.tokens: list[int] = []
        self.pressure: int = 0
        self.latched: bool = False
        self.active_periods: list[int] = []
        self.banned_window: list[int] = []
        self.n_latches: int = 0
        self.n_interventions: int = 0
        self.max_pressure: int = 0
        self.first_latch_step: int = -1

    def _find_active_periods(self) -> list[int]:
        toks = self.tokens
        n = len(toks)
        c = self.cfg
        if n < c.min_period * 2:
            return []
        max_p = min(c.max_period, n // 2)
        hits: list[int] = []
        for p in range(c.min_period, max_p + 1):
            req = max(p, c.min_match) if c.require_full_period else min(p, c.min_match)
            if n < p + req:
                continue
            ok = True
            for k in range(1, req + 1):
                if toks[n - k] != toks[n - k - p]:
                    ok = False
                    break
            if ok:
                hits.append(p)
        return hits

    def observe(self, token_id: int) -> bool:
        """Update exact-integer pressure and Schmitt hysteresis latch after emitting token_id."""
        self.tokens.append(int(token_id))
        if not self.cfg.enabled:
            return False
        periods = self._find_active_periods()
        self.active_periods = periods
        if periods:
            self.pressure = min(self.cfg.v_max, self.pressure + self.cfg.step_up)
        else:
            self.pressure = max(0, self.pressure - self.cfg.step_down)
        if self.pressure > self.max_pressure:
            self.max_pressure = self.pressure

        prev_latched = self.latched
        self.latched = schmitt_step_int(self.cfg.theta_low, self.cfg.theta_high, prev_latched, self.pressure)
        if self.latched and not prev_latched:
            self.n_latches += 1
            if self.first_latch_step < 0:
                self.first_latch_step = len(self.tokens)
        elif not self.latched and prev_latched:
            self.banned_window.clear()

        if self.latched and periods:
            n = len(self.tokens)
            for p in periods:
                nxt_loop_tok = self.tokens[n - p]
                if nxt_loop_tok not in self.protected_ids and nxt_loop_tok not in self.banned_window:
                    self.banned_window.append(nxt_loop_tok)
                    if len(self.banned_window) > self.cfg.max_banned:
                        self.banned_window.pop(0)
        return self.latched

    def get_banned_tokens(self) -> list[int]:
        if not (self.cfg.enabled and self.latched):
            return []
        toks = self.tokens
        n = len(toks)
        out: list[int] = list(self.banned_window)
        for p in self.active_periods:
            if n >= p:
                cand = toks[n - p]
                if cand not in self.protected_ids and cand not in out:
                    out.append(cand)
        return out[: self.cfg.max_banned]

    def apply_logits_inplace(self, logits_1d: Any) -> bool:
        """Apply bounded suppression to 1D logits ONLY when latched == True."""
        if not (self.cfg.enabled and self.latched):
            return False
        banned = self.get_banned_tokens()
        if not banned:
            return False
        vlen = int(logits_1d.shape[-1])
        applied = False
        for tid in banned:
            if 0 <= tid < vlen:
                logits_1d[tid] = logits_1d[tid] - self.cfg.penalty
                applied = True
        if applied:
            self.n_interventions += 1
        return applied

    def telemetry(self) -> dict[str, Any]:
        return {
            "enabled": self.cfg.enabled,
            "n_latches": self.n_latches,
            "n_interventions": self.n_interventions,
            "max_pressure": self.max_pressure,
            "first_latch_step": self.first_latch_step,
        }


# ---------------------------------------------------------------------------
# 2. Vectorized PyTorch Codecs (Pack + Unpack Bit-Exact with libsili_vertical.so)
# ---------------------------------------------------------------------------

def fwht_orth_torch(x: Any, block_size: int = 64) -> Any:
    import torch

    orig_shape = x.shape
    h = x.reshape(-1, block_size)
    step = 1
    while step < block_size:
        h = h.reshape(-1, block_size // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, block_size)
        step *= 2
    return (h * (1.0 / math.sqrt(float(block_size)))).reshape(orig_shape)


def _quantize_pos_scales_to_fp8_torch(scales: Any, pos_lut: Any) -> tuple[Any, Any]:
    import torch

    clamped = scales.to(pos_lut.dtype).clamp(min=2.0 ** -9, max=448.0)
    idx_hi = torch.searchsorted(pos_lut, clamped).clamp(min=0, max=125)
    idx_lo = (idx_hi - 1).clamp(min=0)
    v_lo = pos_lut[idx_lo]
    v_hi = pos_lut[idx_hi]
    use_hi = (v_hi - clamped) < (clamped - v_lo)
    idx = torch.where(use_hi, idx_hi, idx_lo)
    return (idx + 1).to(torch.uint8), pos_lut[idx]


def _decode_dn_torch(x: Any) -> Any:
    import torch

    f = torch.floor(x + 0.5)
    parity = torch.round(f.sum(dim=-1)).to(torch.int64) & 1
    if not bool(parity.any()):
        return f
    diff = x - f
    worst_idx = diff.abs().argmax(dim=-1, keepdim=True)
    delta = torch.where(torch.gather(diff, -1, worst_idx) >= 0.0, 1.0, -1.0)
    odd_mask = parity.unsqueeze(-1).to(x.dtype)
    return f.scatter_add(-1, worst_idx, delta * odd_mask)


def _decode_e8_torch(x: Any) -> Any:
    import torch

    c1 = _decode_dn_torch(x)
    c2 = _decode_dn_torch(x - 0.5) + 0.5
    d1 = ((x - c1) ** 2).sum(dim=-1, keepdim=True)
    d2 = ((x - c2) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d2 < d1, c2, c1)


def _e8_encode_points_torch(c: Any) -> Any:
    import torch

    dt = c.dtype
    z7 = torch.round(2.0 * c[..., 7]).to(torch.int64)
    hz7 = 0.5 * z7.to(dt)
    z6 = torch.round(c[..., 6] - hz7).to(torch.int64)
    z5 = torch.round(c[..., 5] + z6.to(dt) - hz7).to(torch.int64)
    z4 = torch.round(c[..., 4] + z5.to(dt) - hz7).to(torch.int64)
    z3 = torch.round(c[..., 3] + z4.to(dt) - hz7).to(torch.int64)
    z2 = torch.round(c[..., 2] + z3.to(dt) - hz7).to(torch.int64)
    z1 = torch.round(c[..., 1] + z2.to(dt) - hz7).to(torch.int64)
    z0 = torch.round((c[..., 0] + z1.to(dt) - hz7) * 0.5).to(torch.int64)
    return (torch.stack((z0, z1, z2, z3, z4, z5, z6, z7), dim=-1) & 15).to(torch.uint8)


def _e8_decode_nibbles_torch(nibs: Any, b_mat: Any, shift: Any) -> Any:
    import torch

    x = nibs.to(b_mat.dtype) @ b_mat
    q = _decode_e8_torch((x - shift) / 16.0)
    return x - 16.0 * q


def _quantize_e8_subblock_torch(
    y8: Any,
    e8_b_mat: Any,
    e8_shift: Any,
    rt_tol: float = 1e-6,
) -> tuple[Any, Any, float]:
    """Quantize (..., 8) FP64 scaled vectors into exact modulo-16 Voronoi E8 nibbles (0.0 RT err)."""
    import torch

    c = _decode_e8_torch(y8 + e8_shift)
    in_v = _decode_e8_torch((c - e8_shift) / 16.0).abs().amax(dim=-1) < rt_tol
    if not bool(in_v.all()):
        lo = torch.zeros(y8.shape[:-1] + (1,), dtype=y8.dtype, device=y8.device)
        hi = torch.ones(y8.shape[:-1] + (1,), dtype=y8.dtype, device=y8.device)
        c_ok = torch.where(in_v.unsqueeze(-1), c, torch.zeros_like(c))
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            cm = _decode_e8_torch(mid * y8 + e8_shift)
            ok = (_decode_e8_torch((cm - e8_shift) / 16.0).abs().amax(dim=-1) < rt_tol).unsqueeze(-1)
            need = (~in_v.unsqueeze(-1)) & ok
            c_ok = torch.where(need, cm, c_ok)
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
        c = c_ok
    nibs = _e8_encode_points_torch(c)
    c_dec = _e8_decode_nibbles_torch(nibs, e8_b_mat, e8_shift)
    rt = float((c - c_dec).abs().amax().item())
    return nibs, c_dec - e8_shift, rt


def pack_tensor_torch(
    tensor: Any,
    codec_id: int,
    *,
    chunk_groups: int = 32768,
    return_dq: bool = True,
    d4_work_dtype: str = "float32",
) -> tuple[bytes, Any, float, float]:
    """Quantize & pack a PyTorch tensor to exact libsili_vertical.so .slqw v4 bytes (RTN)."""
    import torch

    orig_shape = tuple(int(d) for d in tensor.shape)
    if codec_id == CODEC_FP32_RAW:
        t32 = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        raw = bytes(t32.numpy().tobytes())
        return raw, (t32.to(tensor.device) if return_dq else None), 120.0, 0.0

    dev = tensor.device
    flat_src = tensor.detach().reshape(-1)
    n_el = int(flat_src.numel())
    if codec_id == CODEC_MXFP8_G32:
        grp_size = 32
        w_dt = torch.float32
    elif codec_id == CODEC_D4_SHIFT256_H64:
        grp_size = 64
        w_dt = torch.float32 if d4_work_dtype == "float32" else torch.float64
    elif codec_id == CODEC_E8_H64:
        grp_size = 64
        w_dt = torch.float64
    else:
        raise SiliGoedelError("BAD_CODEC", f"unsupported codec_id={codec_id}")

    require(n_el % grp_size == 0, "BAD_N_EL", f"numel {n_el} not divisible by {grp_size}")
    total_groups = n_el // grp_size

    pos_lut_1_126 = torch.tensor([FP8_E4M3FN_LUT[b] for b in range(1, 127)], dtype=w_dt, device=dev)
    pos_lut_0_126 = torch.tensor([FP8_E4M3FN_LUT[b] for b in range(0, 127)], dtype=w_dt, device=dev)
    cb_shift256 = torch.tensor(D4_SHIFT256_LUT, dtype=w_dt, device=dev) if codec_id == CODEC_D4_SHIFT256_H64 else None
    cb_shift256_sq = (cb_shift256 * cb_shift256).sum(dim=-1) if cb_shift256 is not None else None
    e8_b_mat = torch.tensor(E8_B, dtype=w_dt, device=dev) if codec_id == CODEC_E8_H64 else None
    e8_shift = torch.tensor(E8_SHIFT, dtype=w_dt, device=dev) if codec_id == CODEC_E8_H64 else None

    packed_parts: list[bytes] = []
    dq_out = torch.empty(n_el, dtype=torch.bfloat16, device=dev) if return_dq else None
    sig_sum = 0.0
    err_sum = 0.0
    max_rt = 0.0

    with torch.no_grad():
        for g0 in range(0, total_groups, chunk_groups):
            g1 = min(total_groups, g0 + chunk_groups)
            n_grp = g1 - g0
            e0 = g0 * grp_size
            e1 = g1 * grp_size
            w_chunk = flat_src[e0:e1].to(device=dev, dtype=w_dt)

            if codec_id == CODEC_MXFP8_G32:
                wg = w_chunk.reshape(n_grp, 32)
                amax = wg.abs().amax(dim=-1, keepdim=True)
                e_exp = torch.where(
                    amax > 0.0,
                    torch.ceil(torch.log2((amax / 448.0).clamp_min(2.0 ** -126))),
                    torch.tensor(-126.0, dtype=w_dt, device=dev),
                ).clamp(min=-126.0, max=127.0)
                ue8m0 = (e_exp.squeeze(-1).to(torch.int64) + 127).to(torch.uint8)
                sc = torch.pow(2.0, e_exp)
                scaled = wg / sc
                abs_s = scaled.abs().clamp(max=448.0)
                idx_hi = torch.searchsorted(pos_lut_0_126, abs_s).clamp(min=0, max=126)
                idx_lo = (idx_hi - 1).clamp(min=0)
                v_lo = pos_lut_0_126[idx_lo]
                v_hi = pos_lut_0_126[idx_hi]
                d_lo = abs_s - v_lo
                d_hi = v_hi - abs_s
                use_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
                mag_idx = torch.where(use_hi, idx_hi, idx_lo).to(torch.uint8)
                sign_bit = torch.where(
                    (scaled < 0.0) & (mag_idx > 0),
                    torch.tensor(0x80, dtype=torch.uint8, device=dev),
                    torch.tensor(0, dtype=torch.uint8, device=dev),
                )
                q_bytes = (mag_idx | sign_bit).to(torch.uint8)
                dq_mag = pos_lut_0_126[mag_idx.to(torch.int64)]
                dq = (torch.where(scaled < 0.0, -dq_mag, dq_mag) * sc).reshape(-1)
                packed_chunk = torch.cat((ue8m0.unsqueeze(-1), q_bytes), dim=-1).to(device="cpu").contiguous()

            elif codec_id == CODEC_D4_SHIFT256_H64:
                rot = fwht_orth_torch(w_chunk.reshape(n_grp, 64), 64)
                rms = torch.sqrt((rot * rot).mean(dim=-1)).clamp_min(1e-12)
                best_mse = torch.full((n_grp,), float("inf"), dtype=w_dt, device=dev)
                best_sb = torch.ones((n_grp,), dtype=torch.uint8, device=dev)
                best_codes = torch.zeros((n_grp, 16), dtype=torch.uint8, device=dev)
                best_dec = torch.zeros_like(rot)
                for mult in (0.65, 0.85, 1.10):
                    sb, sc = _quantize_pos_scales_to_fp8_torch(rms * mult, pos_lut_1_126)
                    y = (rot / sc.unsqueeze(-1)).reshape(-1, 4)
                    dists = (
                        (y * y).sum(dim=-1, keepdim=True)
                        - 2.0 * (y @ cb_shift256.t())
                        + cb_shift256_sq.unsqueeze(0)
                    )
                    codes = torch.argmin(dists, dim=-1).reshape(n_grp, 16).to(torch.uint8)
                    dec_rot = (cb_shift256[codes.to(torch.int64)] * sc.unsqueeze(-1).unsqueeze(-1)).reshape(n_grp, 64)
                    mse = ((rot - dec_rot) ** 2).sum(dim=-1)
                    better = mse < best_mse
                    best_mse = torch.where(better, mse, best_mse)
                    best_sb = torch.where(better, sb, best_sb)
                    best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
                    best_dec = torch.where(better.unsqueeze(-1), dec_rot, best_dec)
                packed_chunk = torch.cat((best_sb.unsqueeze(-1), best_codes), dim=-1).to(device="cpu").contiguous()
                dq = fwht_orth_torch(best_dec, 64).reshape(-1)

            else:  # CODEC_E8_H64
                rot = fwht_orth_torch(w_chunk.reshape(n_grp, 64), 64)
                rms = torch.sqrt((rot * rot).mean(dim=-1)).clamp_min(1e-12)
                base = (2.0 * rms) / 16.0
                best_mse = torch.full((n_grp,), float("inf"), dtype=w_dt, device=dev)
                best_sb = torch.ones((n_grp,), dtype=torch.uint8, device=dev)
                best_nibs = torch.zeros((n_grp, 8, 8), dtype=torch.uint8, device=dev)
                best_dec = torch.zeros_like(rot)
                for mult in (1.6, 2.4, 3.4):
                    sb, sc = _quantize_pos_scales_to_fp8_torch(base * mult, pos_lut_1_126)
                    y = (rot / sc.unsqueeze(-1)).reshape(n_grp, 8, 8)
                    nibs, c_shifted, rt = _quantize_e8_subblock_torch(y, e8_b_mat, e8_shift)
                    if rt > max_rt:
                        max_rt = rt
                    dec_rot = (c_shifted * sc.unsqueeze(-1).unsqueeze(-1)).reshape(n_grp, 64)
                    mse = ((rot - dec_rot) ** 2).sum(dim=-1)
                    better = mse < best_mse
                    best_mse = torch.where(better, mse, best_mse)
                    best_sb = torch.where(better, sb, best_sb)
                    best_nibs = torch.where(better.unsqueeze(-1).unsqueeze(-1), nibs, best_nibs)
                    best_dec = torch.where(better.unsqueeze(-1), dec_rot, best_dec)
                lo_n = best_nibs[..., 0::2] & 15
                hi_n = (best_nibs[..., 1::2] & 15) << 4
                packed_nibs = (lo_n | hi_n).reshape(n_grp, 32).to(torch.uint8)
                packed_chunk = torch.cat((best_sb.unsqueeze(-1), packed_nibs), dim=-1).to(device="cpu").contiguous()
                dq = fwht_orth_torch(best_dec, 64).reshape(-1)

            packed_parts.append(bytes(packed_chunk.numpy().tobytes()))
            sig_sum += float((w_chunk.to(torch.float64) ** 2).sum().item())
            diff_c = w_chunk.to(torch.float64) - dq.to(torch.float64)
            err_sum += float((diff_c * diff_c).sum().item())
            if dq_out is not None:
                dq_out[e0:e1] = dq.to(torch.bfloat16)

    sqnr_db = 120.0 if (sig_sum <= 0.0 or err_sum <= 1e-30) else 10.0 * math.log10(sig_sum / err_sum)
    raw_bytes = b"".join(packed_parts)
    exp_b = expected_packed_bytes(orig_shape, codec_id)
    require(len(raw_bytes) == exp_b, "PACK_LEN_MISMATCH", f"got {len(raw_bytes)} != {exp_b}")
    dq_tensor = dq_out.reshape(orig_shape) if dq_out is not None else None
    return raw_bytes, dq_tensor, float(sqnr_db), float(max_rt)


def unpack_tensor_torch(
    raw_bytes: bytes | memoryview,
    shape: Sequence[int],
    codec_id: int,
    *,
    device: str = "cpu",
    out_dtype: Any = None,
    chunk_groups: int = 32768,
) -> Any:
    """Bit-exact PyTorch decoder for all four .slqw v4 codecs."""
    import numpy as np
    import torch

    orig_shape = tuple(int(d) for d in shape)
    exp_b = expected_packed_bytes(orig_shape, codec_id)
    require(len(raw_bytes) == exp_b, "UNPACK_LEN_MISMATCH", f"got {len(raw_bytes)} != {exp_b}")
    dev = torch.device(device)

    if codec_id == CODEC_FP32_RAW:
        arr = np.frombuffer(raw_bytes, dtype="<f4").copy().reshape(orig_shape)
        t = torch.from_numpy(arr).to(device=dev)
        return t if out_dtype is None else t.to(dtype=out_dtype)

    target_dt = torch.bfloat16 if out_dtype is None else out_dtype
    n_el = 1
    for d in orig_shape:
        n_el *= d

    with torch.no_grad():
        if codec_id == CODEC_MXFP8_G32:
            total_groups = n_el // 32
            raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(total_groups, 33)
            pos_lut = torch.tensor([FP8_E4M3FN_LUT[b] for b in range(0, 127)], dtype=torch.float32, device=dev)
            out = torch.empty(n_el, dtype=target_dt, device=dev)
            for g0 in range(0, total_groups, chunk_groups):
                g1 = min(total_groups, g0 + chunk_groups)
                blk = torch.from_numpy(raw_u8[g0:g1].copy()).to(device=dev)
                ue8m0 = blk[:, 0].to(torch.int64) - 127
                sc = torch.pow(2.0, ue8m0.to(torch.float32)).unsqueeze(-1)
                qb = blk[:, 1:]
                mag = (qb & 0x7F).clamp(max=126).to(torch.int64)
                neg = (qb & 0x80) != 0
                val = pos_lut[mag]
                val = torch.where(neg, -val, val) * sc
                out[g0 * 32 : g1 * 32] = val.reshape(-1).to(target_dt)
            return out.reshape(orig_shape)

        if codec_id == CODEC_D4_SHIFT256_H64:
            total_groups = n_el // 64
            raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(total_groups, 17)
            fp8_lut = torch.tensor(FP8_E4M3FN_LUT, dtype=torch.float32, device=dev)
            cb = torch.tensor(D4_SHIFT256_LUT, dtype=torch.float32, device=dev)
            out = torch.empty(n_el, dtype=target_dt, device=dev)
            for g0 in range(0, total_groups, chunk_groups):
                g1 = min(total_groups, g0 + chunk_groups)
                blk = torch.from_numpy(raw_u8[g0:g1].copy()).to(device=dev)
                sc = fp8_lut[blk[:, 0].to(torch.int64)].unsqueeze(-1).unsqueeze(-1)
                codes = blk[:, 1:].to(torch.int64)
                dec_rot = (cb[codes] * sc).reshape(g1 - g0, 64)
                dq = fwht_orth_torch(dec_rot, 64).reshape(-1)
                out[g0 * 64 : g1 * 64] = dq.to(target_dt)
            return out.reshape(orig_shape)

        if codec_id == CODEC_E8_H64:
            total_groups = n_el // 64
            raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(total_groups, 33)
            fp8_lut = torch.tensor(FP8_E4M3FN_LUT, dtype=torch.float64, device=dev)
            e8_b = torch.tensor(E8_B, dtype=torch.float64, device=dev)
            e8_shift = torch.tensor(E8_SHIFT, dtype=torch.float64, device=dev)
            out = torch.empty(n_el, dtype=target_dt, device=dev)
            for g0 in range(0, total_groups, chunk_groups):
                g1 = min(total_groups, g0 + chunk_groups)
                n_grp = g1 - g0
                blk = torch.from_numpy(raw_u8[g0:g1].copy()).to(device=dev)
                sc = fp8_lut[blk[:, 0].to(torch.int64)].unsqueeze(-1).unsqueeze(-1)
                pn = blk[:, 1:].reshape(n_grp, 8, 4)
                nibs = torch.empty((n_grp, 8, 8), dtype=torch.uint8, device=dev)
                nibs[..., 0::2] = pn & 15
                nibs[..., 1::2] = (pn >> 4) & 15
                c_dec = _e8_decode_nibbles_torch(nibs, e8_b, e8_shift)
                dec_rot = ((c_dec - e8_shift) * sc).reshape(n_grp, 64)
                dq = fwht_orth_torch(dec_rot, 64).reshape(-1)
                out[g0 * 64 : g1 * 64] = dq.to(target_dt)
            return out.reshape(orig_shape)

    raise SiliGoedelError("BAD_CODEC", f"unsupported codec_id={codec_id}")


# ---------------------------------------------------------------------------
# 3. Exact H64-Basis PC-WSC+DRQ inside .slqw v4 (D4_SHIFT256_H64 & E8_H64)
# ---------------------------------------------------------------------------

def rotate_hessian_h64(h_mat: Any, *, work_dtype: Any = None) -> Any:
    """Compute exact Q_64^T H Q_64 in block-64 orthogonal Walsh-Hadamard basis.

    Uses FP64 for K <= 8192 and FP32 for K > 8192 (e.g., 17408x17408 down_proj) where
    PC-WSC conditioning (a=0.15) bounds kappa(H_a) <= O(10^3) and FP32 avoids 1:64 FP64
    bottlenecks while cutting Hessian VRAM in half.
    """
    import torch

    k = int(h_mat.shape[0])
    require(h_mat.ndim == 2 and h_mat.shape[1] == k and (k % 64) == 0, "BAD_H_SHAPE", f"H shape {tuple(h_mat.shape)}")
    dt = work_dtype if work_dtype is not None else (torch.float32 if k > 8192 else torch.float64)
    with torch.no_grad():
        # H is symmetric: Q^T H Q = fwht_rows(fwht_cols(H))
        h1 = fwht_orth_torch(h_mat.to(dt), 64)
        h2 = fwht_orth_torch(h1.t().contiguous(), 64).t().contiguous()
        del h1
        h2.add_(h2.t().clone()).mul_(0.5)
        return h2


def build_pcwsc_upper_chol(
    h_rot: Any,
    *,
    pcwsc_a: float = 0.15,
    base_jitter: float = 1e-6,
    work_dtype: Any = None,
) -> tuple[Any, Any, float]:
    """Build exact upper Cholesky U of H_a^{-1} where H_a = H_rot + a * mean_diag(H_rot) * I.

    Returns (U_on_dev, H_a_on_dev, lambda_a).
    Satisfies U^T U = H_a^{-1} (so H_a = U^{-1} U^{-T}).
    """
    import torch

    k = int(h_rot.shape[0])
    dev = h_rot.device
    dt = work_dtype if work_dtype is not None else (torch.float32 if k > 8192 else torch.float64)
    with torch.no_grad():
        h_a = h_rot.to(dt).clone()
        h_a.add_(h_a.t().clone()).mul_(0.5)
        mean_diag = float(torch.diagonal(h_a).mean().item())
        if not math.isfinite(mean_diag) or mean_diag <= 1e-12:
            mean_diag = 1.0
        lam_a = float(pcwsc_a) * mean_diag
        idx = torch.arange(k, device=dev)
        h_a[idx, idx] += lam_a + base_jitter * mean_diag

        jitter = base_jitter * mean_diag
        l_ha = None
        for _ in range(8):
            try:
                l_ha = torch.linalg.cholesky(h_a)
                break
            except RuntimeError:
                jitter = max(jitter * 10.0, 1e-5 * mean_diag)
                h_a[idx, idx] += jitter
        require(l_ha is not None, "CHOL_FAIL", f"Cholesky failed for H_a shape {k}x{k}")

        h_a_inv = torch.cholesky_inverse(l_ha)
        del l_ha
        h_a_inv.add_(h_a_inv.t().clone()).mul_(0.5)

        # Upper Cholesky U of H_a^{-1}: U^T U = H_a^{-1}
        u_mat = None
        inv_jitter = 0.0
        diag_inv_mean = max(float(torch.diagonal(h_a_inv).mean().item()), 1e-12)
        for _ in range(8):
            try:
                u_mat = torch.linalg.cholesky(h_a_inv, upper=True)
                break
            except RuntimeError:
                inv_jitter = max(inv_jitter * 10.0, 1e-10 * diag_inv_mean)
                h_a_inv[idx, idx] += inv_jitter
        del h_a_inv
        require(u_mat is not None, "CHOL_INV_FAIL", f"Upper Cholesky failed for H_a^-1 shape {k}x{k}")
        return u_mat, h_a, float(lam_a)


def build_tikhonov_inv(h_rot: Any, *, beta: float = 0.10, work_dtype: Any = None) -> Any:
    """Compute H_tik^{-1} = (H_rot + beta * mean_diag(H_rot) * I)^{-1} in FP32 on device."""
    import torch

    k = int(h_rot.shape[0])
    dev = h_rot.device
    dt = work_dtype if work_dtype is not None else (torch.float32 if k > 8192 else torch.float64)
    with torch.no_grad():
        h_tik = h_rot.to(dt).clone()
        h_tik.add_(h_tik.t().clone()).mul_(0.5)
        mean_diag = max(float(torch.diagonal(h_tik).mean().item()), 1e-12)
        idx = torch.arange(k, device=dev)
        h_tik[idx, idx] += float(beta) * mean_diag + 1e-6 * mean_diag
        l_tik = torch.linalg.cholesky(h_tik)
        del h_tik
        inv = torch.cholesky_inverse(l_tik)
        del l_tik
        inv.add_(inv.t().clone()).mul_(0.5)
        return inv.to(torch.float32)


def _rayleigh_top_mode(err: Any, h_tik_inv: Any, *, iters: int = 12) -> tuple[float, Any, Any]:
    """Compute top eigenvalue & singular vectors of E H_tik^{-1} E^T via deterministic power iteration."""
    import torch

    m, k = int(err.shape[0]), int(err.shape[1])
    dev = err.device
    with torch.no_grad():
        # Deterministic seed vector (1/sqrt(m))
        u = torch.ones((m,), dtype=torch.float32, device=dev)
        u = u / u.norm().clamp_min(1e-12)
        lam = 0.0
        v = torch.zeros((k,), dtype=torch.float32, device=dev)
        for _ in range(iters):
            # w = E^T u, z = H_tik^{-1} w, u_new = E z
            w = err.t() @ u
            v = h_tik_inv @ w
            u_new = err @ v
            lam = float(torch.dot(u, u_new).item())
            nrm = u_new.norm()
            if float(nrm.item()) <= 1e-12:
                return 0.0, u, v
            u = u_new / nrm
        # Final Rayleigh quotient u^T E H_tik^{-1} E^T u
        w = err.t() @ u
        v = h_tik_inv @ w
        lam = float(torch.dot(u, err @ v).item())
        return max(lam, 0.0), u, v


def pack_d4_shift256_pcwsc_drq(
    w_tensor: Any,
    h_mat: Any,
    *,
    pcwsc_a: float = 0.15,
    scale_mults: Sequence[float] = (0.65, 0.80, 0.95, 1.15),
    drq_rounds: int = 2,
    drq_alpha: float = 0.30,
    drq_beta: float = 0.10,
    drq_max_cal_inc: float = 0.03,
    row_chunk: int = 18000,
    u_precomputed: Any | None = None,
    h_a_precomputed: Any | None = None,
    h_tik_inv_precomputed: Any | None = None,
) -> tuple[bytes, Any, float, float, dict[str, Any]]:
    """Exact H64-basis PC-WSC (b=4 block-Cholesky) + monotonic Lattice-DRQ for D4_SHIFT256_H64."""
    import torch

    require(w_tensor.ndim == 2, "BAD_W_NDIM", f"expected 2D weight, got {tuple(w_tensor.shape)}")
    m, k = int(w_tensor.shape[0]), int(w_tensor.shape[1])
    require((k % 64) == 0, "BAD_K_64", f"K={k} not divisible by 64")
    dev = w_tensor.device
    n_groups = k // 64
    n_m = len(scale_mults)
    require(n_m >= 1, "BAD_SCALE_MULTS", "empty scale_mults")

    with torch.no_grad():
        h_tik_inv_local = h_tik_inv_precomputed
        if u_precomputed is not None and h_a_precomputed is not None:
            u64 = u_precomputed
            h_a = h_a_precomputed
            lam_a = float(pcwsc_a) * max(float(torch.diagonal(h_a).mean().item()) / (1.0 + pcwsc_a), 1e-12)
        else:
            h_rot = rotate_hessian_h64(h_mat.to(dev))
            u64, h_a, lam_a = build_pcwsc_upper_chol(h_rot, pcwsc_a=pcwsc_a)
            if h_tik_inv_local is None and drq_rounds > 0 and drq_alpha > 0.0:
                h_tik_inv_local = build_tikhonov_inv(h_rot, beta=drq_beta)
            del h_rot

        u32 = u64.to(torch.float32)
        pos_lut_1_126 = torch.tensor([FP8_E4M3FN_LUT[b] for b in range(1, 127)], dtype=torch.float32, device=dev)
        cb = torch.tensor(D4_SHIFT256_LUT, dtype=torch.float32, device=dev)
        cb_t = cb.t().contiguous()
        cb_sq = (cb * cb).sum(dim=-1).unsqueeze(0)
        nn8_lut = torch.tensor(D4_SHIFT256_NN8, dtype=torch.int64, device=dev)
        mults_t = torch.tensor([float(x) for x in scale_mults], dtype=torch.float32, device=dev)

        # Batched single-kernel extraction of all K//4 diagonal 4x4 block inverses U_ss^{-1}
        n_blk4 = k // 4
        u_diag4 = (
            u32.reshape(n_blk4, 4, n_blk4, 4)
            .diagonal(dim1=0, dim2=2)
            .permute(2, 0, 1)
            .contiguous()
        )
        eye4_b = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(n_blk4, 4, 4)
        u_ss_invs_all = torch.linalg.solve_triangular(u_diag4, eye4_b, upper=True).reshape(n_groups, 16, 4, 4)
        u_locs_all = (
            u32.reshape(n_groups, 64, n_groups, 64)
            .diagonal(dim1=0, dim2=2)
            .permute(2, 0, 1)
            .contiguous()
        )

        all_sb = torch.empty((m, n_groups), dtype=torch.uint8, device=dev)
        all_codes = torch.empty((m, n_groups, 16), dtype=torch.uint8, device=dev)
        dec_rot_full = torch.empty((m, k), dtype=torch.float32, device=dev)
        w_rot_full = torch.empty((m, k), dtype=torch.float32, device=dev)
        schur_err_acc = torch.zeros((), dtype=torch.float64, device=dev)

        for r0 in range(0, m, row_chunk):
            r1 = min(m, r0 + row_chunk)
            rm = r1 - r0
            w_rot = fwht_orth_torch(w_tensor[r0:r1].to(torch.float32).reshape(rm, n_groups, 64), 64).reshape(rm, k)
            w_rot_full[r0:r1] = w_rot
            b_work = w_rot.clone()
            row_ar = torch.arange(rm, device=dev)

            for g in range(n_groups):
                c0 = g * 64
                c1 = c0 + 64
                b_init = b_work[:, c0:c1]  # (rm, 64)
                rms = torch.sqrt((b_init * b_init).mean(dim=-1)).clamp_min(1e-12)  # (rm,)
                u_loc = u_locs_all[g]
                invs_g = u_ss_invs_all[g]

                # Vectorize ALL scale_mults in one batched (n_m * rm, 64) pass (exact same algebra, 4x fewer loops!)
                sb_all, sc_all = _quantize_pos_scales_to_fp8_torch(
                    (mults_t[:, None] * rms[None, :]).reshape(-1), pos_lut_1_126
                )
                sc_col = sc_all.unsqueeze(-1)
                inv_sc_col = 1.0 / sc_col
                b_loc = b_init.unsqueeze(0).expand(n_m, rm, 64).reshape(n_m * rm, 64).clone()
                z_loc = torch.empty((n_m * rm, 64), dtype=torch.float32, device=dev)
                q_loc = torch.empty((n_m * rm, 64), dtype=torch.float32, device=dev)
                c_loc = torch.empty((n_m * rm, 16), dtype=torch.uint8, device=dev)

                for s in range(16):
                    s0 = s * 4
                    s1 = s0 + 4
                    y4 = b_loc[:, s0:s1] * inv_sc_col
                    dists = (y4 * y4).sum(dim=-1, keepdim=True) - 2.0 * (y4 @ cb_t) + cb_sq
                    code_s = torch.argmin(dists, dim=-1)
                    q4 = cb[code_s] * sc_col
                    z4 = (b_loc[:, s0:s1] - q4) @ invs_g[s]
                    c_loc[:, s] = code_s.to(torch.uint8)
                    q_loc[:, s0:s1] = q4
                    z_loc[:, s0:s1] = z4
                    if s1 < 64:
                        b_loc[:, s1:64].addmm_(z4, u_loc[s0:s1, s1:64], beta=1.0, alpha=-1.0)

                scores = (z_loc * z_loc).sum(dim=-1).reshape(n_m, rm)
                best_m = torch.argmin(scores, dim=0)  # (rm,)
                best_score = scores[best_m, row_ar]
                best_sb = sb_all.reshape(n_m, rm)[best_m, row_ar]
                best_codes = c_loc.reshape(n_m, rm, 16)[best_m, row_ar]
                best_dec = q_loc.reshape(n_m, rm, 64)[best_m, row_ar]
                best_z = z_loc.reshape(n_m, rm, 64)[best_m, row_ar]

                all_sb[r0:r1, g] = best_sb
                all_codes[r0:r1, g] = best_codes
                dec_rot_full[r0:r1, c0:c1] = best_dec
                schur_err_acc = schur_err_acc + best_score.sum(dtype=torch.float64)

                if c1 < k:
                    b_work[:, c1:k].addmm_(best_z, u32[c0:c1, c1:k], beta=1.0, alpha=-1.0)

        total_schur_err = float(schur_err_acc.item())

        # Optional monotonic Lattice-DRQ refinement on discrete D4_SHIFT256 codes
        h_a32 = h_a.to(torch.float32)
        err = dec_rot_full - w_rot_full
        l_cal_before = float((err * (err @ h_a32)).sum().item())
        l_cal_cur = l_cal_before
        drq_accepted = 0
        drq_flips = 0
        lam_before = 0.0
        lam_after = 0.0

        if drq_rounds > 0 and drq_alpha > 0.0:
            h_tik_inv = h_tik_inv_local if h_tik_inv_local is not None else build_tikhonov_inv(
                h_a - lam_a * torch.eye(k, dtype=h_a.dtype, device=dev), beta=drq_beta
            )
            lam_cur, u_vec, v_vec = _rayleigh_top_mode(err, h_tik_inv, iters=12)
            lam_before = lam_cur
            lam_after = lam_cur
            fp8_lut = torch.tensor(FP8_E4M3FN_LUT, dtype=torch.float32, device=dev)
            scales_mk4 = fp8_lut[all_sb.to(torch.int64)].unsqueeze(-1).expand(m, n_groups, 16).reshape(m, k // 4)
            codes_flat = all_codes.reshape(m, k // 4)

            # Single-op extraction of diagonal 4x4 blocks of H_a for exact 2nd-order local quadratic term
            h_a_blk = (
                h_a32.reshape(n_blk4, 4, n_blk4, 4)
                .diagonal(dim1=0, dim2=2)
                .permute(2, 0, 1)
                .contiguous()
            )  # (K/4, 4, 4)

            for _rnd in range(drq_rounds):
                if lam_cur <= 1e-12:
                    break
                obj_cur = l_cal_cur + float(drq_alpha) * lam_cur
                # Exact 1st-order + local 2nd-order gain wrt dec_rot_full:
                # d(L_cal) = 2 <dq, (E H_a)_j> + dq^T (H_a)_jj dq; d(lam) ~ 2 <dq, u_r v_j>
                g_tot = 2.0 * (err @ h_a32) + (2.0 * float(drq_alpha)) * torch.outer(u_vec, v_vec)
                g_blk = g_tot.reshape(m, k // 4, 4)

                # Row-chunked exact 1st+2nd-order candidate scoring (<400 MiB peak VRAM even on 17408x5120)
                best_gain = torch.empty((m, k // 4), dtype=torch.float32, device=dev)
                best_new_code = torch.empty((m, k // 4), dtype=torch.uint8, device=dev)
                drq_rc = min(m, 2048)
                for rr0 in range(0, m, drq_rc):
                    rr1 = min(m, rr0 + drq_rc)
                    c_i64 = codes_flat[rr0:rr1].to(torch.int64)
                    cur_pts = cb[c_i64]
                    cand_codes = nn8_lut[c_i64]
                    cand_pts = cb[cand_codes]
                    sc_r = scales_mk4[rr0:rr1].unsqueeze(-1).unsqueeze(-1)
                    dq_cand = (cand_pts - cur_pts.unsqueeze(2)) * sc_r
                    lin_g = (dq_cand * g_blk[rr0:rr1].unsqueeze(2)).sum(dim=-1)
                    quad_g = torch.einsum("mbnc,bcd,mbnd->mbn", dq_cand, h_a_blk, dq_cand)
                    bg, bni = (lin_g + quad_g).min(dim=-1)
                    best_gain[rr0:rr1] = bg
                    best_new_code[rr0:rr1] = torch.gather(cand_codes, 2, bni.unsqueeze(-1)).squeeze(-1).to(torch.uint8)

                neg_mask = best_gain < -1e-9
                n_neg = int(neg_mask.sum().item())
                if n_neg == 0:
                    break

                # Try flipping top candidate blocks (halving budget for strict monotonicity)
                flat_gain = best_gain.reshape(-1)
                accepted_round = False
                for frac in (0.005, 0.001, 0.0002):
                    k_flip = min(n_neg, max(1, min(2048, int((m * (k // 4)) * frac))))
                    top_vals, top_idx = torch.topk(flat_gain, k=k_flip, largest=False)
                    keep = top_vals < -1e-9
                    top_idx = top_idx[keep]
                    if int(top_idx.numel()) == 0:
                        continue
                    r_idx = top_idx // (k // 4)
                    b_idx = top_idx % (k // 4)
                    old_c = codes_flat[r_idx, b_idx].clone()
                    new_c = best_new_code[r_idx, b_idx].to(torch.uint8)

                    dec_try = dec_rot_full.clone()
                    dec_try_blk = dec_try.reshape(m, k // 4, 4)
                    dec_try_blk[r_idx, b_idx] = cb[new_c.to(torch.int64)] * scales_mk4[r_idx, b_idx].unsqueeze(-1)
                    err_try = dec_try - w_rot_full
                    l_cal_try = float((err_try * (err_try @ h_a32)).sum().item())
                    lam_try, u_try, v_try = _rayleigh_top_mode(err_try, h_tik_inv, iters=12)
                    obj_try = l_cal_try + float(drq_alpha) * lam_try

                    if obj_try < obj_cur and l_cal_try <= (1.0 + float(drq_max_cal_inc)) * l_cal_before:
                        codes_flat[r_idx, b_idx] = new_c
                        dec_rot_full = dec_try
                        err = err_try
                        l_cal_cur = l_cal_try
                        lam_cur = lam_try
                        u_vec = u_try
                        v_vec = v_try
                        lam_after = lam_try
                        drq_accepted += 1
                        drq_flips += int(top_idx.numel())
                        accepted_round = True
                        break
                    else:
                        codes_flat[r_idx, b_idx] = old_c
                if not accepted_round:
                    break
            all_codes = codes_flat.reshape(m, n_groups, 16)

        # Pack to exact .slqw v4 bytes: (M, K//64, 17)
        packed = torch.cat((all_sb.unsqueeze(-1), all_codes), dim=-1).to(device="cpu").contiguous()
        raw_bytes = bytes(packed.numpy().tobytes())
        exp_b = expected_packed_bytes((m, k), CODEC_D4_SHIFT256_H64)
        require(len(raw_bytes) == exp_b, "D4_PCWSC_LEN", f"got {len(raw_bytes)} != {exp_b}")

        dq = fwht_orth_torch(dec_rot_full.reshape(m, n_groups, 64), 64).reshape(m, k)
        w_f64 = w_tensor.to(torch.float64)
        diff = w_f64 - dq.to(torch.float64)
        sig_sum = float((w_f64 * w_f64).sum().item())
        err_sum = float((diff * diff).sum().item())
        sqnr_db = 120.0 if (sig_sum <= 0.0 or err_sum <= 1e-30) else 10.0 * math.log10(sig_sum / err_sum)

        stats = {
            "pcwsc_a": pcwsc_a,
            "schur_err": round(total_schur_err, 6),
            "l_cal_before_drq": round(l_cal_before, 6),
            "l_cal_after_drq": round(l_cal_cur, 6),
            "rayleigh_before_drq": round(lam_before, 6),
            "rayleigh_after_drq": round(lam_after, 6),
            "drq_accepted_rounds": drq_accepted,
            "drq_total_flips": drq_flips,
        }
        return raw_bytes, dq.to(torch.bfloat16), float(sqnr_db), 0.0, stats


def pack_e8_h64_pcwsc(
    w_tensor: Any,
    h_mat: Any,
    *,
    pcwsc_a: float = 0.15,
    scale_mults: Sequence[float] = (1.6, 2.4, 3.4),
    row_chunk: int = 32768,
    u_precomputed: Any | None = None,
    h_a_precomputed: Any | None = None,
) -> tuple[bytes, Any, float, float, dict[str, Any]]:
    """Exact H64-basis PC-WSC (b=8 block-Cholesky) for E8_H64 (0.0 Voronoi round-trip error)."""
    import torch

    require(w_tensor.ndim == 2, "BAD_W_NDIM", f"expected 2D weight, got {tuple(w_tensor.shape)}")
    m, k = int(w_tensor.shape[0]), int(w_tensor.shape[1])
    require((k % 64) == 0, "BAD_K_64", f"K={k} not divisible by 64")
    dev = w_tensor.device
    n_groups = k // 64
    n_m = len(scale_mults)
    require(n_m >= 1, "BAD_SCALE_MULTS", "empty scale_mults")

    with torch.no_grad():
        if u_precomputed is not None and h_a_precomputed is not None:
            u64 = u_precomputed
        else:
            h_rot = rotate_hessian_h64(h_mat.to(dev))
            u64, _, _ = build_pcwsc_upper_chol(h_rot, pcwsc_a=pcwsc_a)

        pos_lut_1_126 = torch.tensor([FP8_E4M3FN_LUT[b] for b in range(1, 127)], dtype=torch.float64, device=dev)
        e8_b_mat = torch.tensor(E8_B, dtype=torch.float64, device=dev)
        e8_shift = torch.tensor(E8_SHIFT, dtype=torch.float64, device=dev)
        mults_t = torch.tensor([float(x) for x in scale_mults], dtype=torch.float64, device=dev)

        n_blk8 = k // 8
        u_diag8 = (
            u64.reshape(n_blk8, 8, n_blk8, 8)
            .diagonal(dim1=0, dim2=2)
            .permute(2, 0, 1)
            .contiguous()
        )
        eye8_b = torch.eye(8, dtype=torch.float64, device=dev).unsqueeze(0).expand(n_blk8, 8, 8)
        u_ss_invs_all = torch.linalg.solve_triangular(u_diag8, eye8_b, upper=True).reshape(n_groups, 8, 8, 8)
        u_locs_all = (
            u64.reshape(n_groups, 64, n_groups, 64)
            .diagonal(dim1=0, dim2=2)
            .permute(2, 0, 1)
            .contiguous()
        )

        packed_parts: list[bytes] = []
        dq_full = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
        sig_sum = 0.0
        err_sum = 0.0
        max_rt = 0.0
        schur_err_acc = torch.zeros((), dtype=torch.float64, device=dev)

        for r0 in range(0, m, row_chunk):
            r1 = min(m, r0 + row_chunk)
            rm = r1 - r0
            w_sub = w_tensor[r0:r1].to(torch.float64)
            b_work = fwht_orth_torch(w_sub.reshape(rm, n_groups, 64), 64).reshape(rm, k)
            sb_chunk = torch.empty((rm, n_groups), dtype=torch.uint8, device=dev)
            nibs_chunk = torch.empty((rm, n_groups, 8, 8), dtype=torch.uint8, device=dev)
            dec_rot_chunk = torch.empty((rm, k), dtype=torch.float64, device=dev)
            row_ar = torch.arange(rm, device=dev)

            for g in range(n_groups):
                c0 = g * 64
                c1 = c0 + 64
                b_init = b_work[:, c0:c1]
                rms = torch.sqrt((b_init * b_init).mean(dim=-1)).clamp_min(1e-12)
                base = (2.0 * rms) / 16.0
                u_loc = u_locs_all[g]
                invs_g = u_ss_invs_all[g]

                sb_all, sc_all = _quantize_pos_scales_to_fp8_torch(
                    (mults_t[:, None] * base[None, :]).reshape(-1), pos_lut_1_126
                )
                sc_col = sc_all.unsqueeze(-1)
                inv_sc_col = 1.0 / sc_col
                b_loc = b_init.unsqueeze(0).expand(n_m, rm, 64).reshape(n_m * rm, 64).clone()
                z_loc = torch.empty((n_m * rm, 64), dtype=torch.float64, device=dev)
                q_loc = torch.empty((n_m * rm, 64), dtype=torch.float64, device=dev)
                n_loc = torch.empty((n_m * rm, 8, 8), dtype=torch.uint8, device=dev)

                for s in range(8):
                    s0 = s * 8
                    s1 = s0 + 8
                    y8 = b_loc[:, s0:s1] * inv_sc_col
                    nibs_s, c_shifted, rt = _quantize_e8_subblock_torch(y8, e8_b_mat, e8_shift)
                    if rt > max_rt:
                        max_rt = rt
                    q8 = c_shifted * sc_col
                    z8 = (b_loc[:, s0:s1] - q8) @ invs_g[s]
                    n_loc[:, s] = nibs_s
                    q_loc[:, s0:s1] = q8
                    z_loc[:, s0:s1] = z8
                    if s1 < 64:
                        b_loc[:, s1:64].addmm_(z8, u_loc[s0:s1, s1:64], beta=1.0, alpha=-1.0)

                scores = (z_loc * z_loc).sum(dim=-1).reshape(n_m, rm)
                best_m = torch.argmin(scores, dim=0)
                best_score = scores[best_m, row_ar]
                best_sb = sb_all.reshape(n_m, rm)[best_m, row_ar]
                best_nibs = n_loc.reshape(n_m, rm, 8, 8)[best_m, row_ar]
                best_dec = q_loc.reshape(n_m, rm, 64)[best_m, row_ar]
                best_z = z_loc.reshape(n_m, rm, 64)[best_m, row_ar]

                sb_chunk[:, g] = best_sb
                nibs_chunk[:, g] = best_nibs
                dec_rot_chunk[:, c0:c1] = best_dec
                schur_err_acc = schur_err_acc + best_score.sum(dtype=torch.float64)

                if c1 < k:
                    b_work[:, c1:k].addmm_(best_z, u64[c0:c1, c1:k], beta=1.0, alpha=-1.0)

            lo_n = nibs_chunk[..., 0::2] & 15
            hi_n = (nibs_chunk[..., 1::2] & 15) << 4
            packed_nibs = (lo_n | hi_n).reshape(rm, n_groups, 32).to(torch.uint8)
            packed_blk = torch.cat((sb_chunk.unsqueeze(-1), packed_nibs), dim=-1).to(device="cpu").contiguous()
            packed_parts.append(bytes(packed_blk.numpy().tobytes()))

            dq_sub = fwht_orth_torch(dec_rot_chunk.reshape(rm, n_groups, 64), 64).reshape(rm, k)
            dq_full[r0:r1] = dq_sub.to(torch.bfloat16)
            sig_sum += float((w_sub * w_sub).sum().item())
            diff = w_sub - dq_sub
            err_sum += float((diff * diff).sum().item())

        total_schur_err = float(schur_err_acc.item())

        raw_bytes = b"".join(packed_parts)
        exp_b = expected_packed_bytes((m, k), CODEC_E8_H64)
        require(len(raw_bytes) == exp_b, "E8_PCWSC_LEN", f"got {len(raw_bytes)} != {exp_b}")
        sqnr_db = 120.0 if (sig_sum <= 0.0 or err_sum <= 1e-30) else 10.0 * math.log10(sig_sum / err_sum)
        return raw_bytes, dq_full, float(sqnr_db), float(max_rt), {
            "pcwsc_a": pcwsc_a,
            "schur_err": round(total_schur_err, 6),
        }


# ---------------------------------------------------------------------------
# 4. .slqw v4 Streaming Writer, Strict Verifier & Full Unpacker
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GoedelArch:
    num_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    layer_types: tuple[str, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    partial_rotary_factor: float
    rope_theta: float
    linear_num_key_heads: int
    linear_key_head_dim: int
    linear_num_value_heads: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    rms_norm_eps: float
    bos_token_id: int
    eos_token_id: int

    @classmethod
    def from_config_dict(cls, cfg: Mapping[str, Any]) -> "GoedelArch":
        tc = cfg.get("text_config", cfg)
        rp = tc.get("rope_parameters", {})
        eos_raw = tc.get("eos_token_id", 248044)
        eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
        return cls(
            num_layers=int(tc["num_hidden_layers"]),
            hidden_size=int(tc["hidden_size"]),
            intermediate_size=int(tc["intermediate_size"]),
            vocab_size=int(tc["vocab_size"]),
            layer_types=tuple(str(x) for x in tc["layer_types"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            partial_rotary_factor=float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))),
            rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 10000000.0))),
            linear_num_key_heads=int(tc["linear_num_key_heads"]),
            linear_key_head_dim=int(tc["linear_key_head_dim"]),
            linear_num_value_heads=int(tc["linear_num_value_heads"]),
            linear_value_head_dim=int(tc["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            bos_token_id=int(tc.get("bos_token_id", 248044)),
            eos_token_id=eos_id,
        )


def write_slqw4_streaming(
    out_path: Path,
    arch: GoedelArch,
    tensors_with_bytes: Sequence[tuple[Mapping[str, Any], bytes]],
    *,
    flags: int,
    extra_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    payload_crc = 0
    payload_hasher = hashlib.sha256()
    cur_off = 0
    gpu_bytes = 0
    cpu_bytes = 0

    for meta, raw_b in tensors_with_bytes:
        codec_id = int(meta["codec_id"])
        shape = [int(d) for d in meta["shape"]]
        exp_nb = expected_packed_bytes(shape, codec_id)
        require(len(raw_b) == exp_nb, "SLQW_BYTE_MISMATCH", f"{meta['name']}: {len(raw_b)} != {exp_nb}")
        t_crc = zlib.crc32(raw_b) & 0xFFFFFFFF
        bpw_num, bpw_den = CODEC_BPW_FRAC[codec_id]
        entries.append(
            {
                "name": str(meta["name"]),
                "group": str(meta["group"]),
                "codec_id": codec_id,
                "codec": CODEC_ID_TO_NAME[codec_id],
                "residency": str(meta["residency"]),
                "shape": shape,
                "offset": cur_off,
                "nbytes": exp_nb,
                "crc32": t_crc,
                "bpw_num": bpw_num,
                "bpw_den": bpw_den,
                "sqnr_db": round(sanitize_zero_float(float(meta["sqnr_db"])), 4),
                "quant_rt_err": sanitize_zero_float(float(meta["quant_rt_err"])),
            }
        )
        if meta["residency"] == "gpu_resident":
            gpu_bytes += exp_nb
        else:
            cpu_bytes += exp_nb
        payload_crc = zlib.crc32(raw_b, payload_crc) & 0xFFFFFFFF
        payload_hasher.update(raw_b)
        cur_off += exp_nb

    payload_sha_digest = payload_hasher.digest()
    iris_step, iris_full = compute_iris_v4(entries, payload_crc)

    manifest: dict[str, Any] = {
        "schema": "siliqwen4_slqw_manifest.v4",
        "model_family": "siligoedel_v3_1_qwen3_5_dense",
        "sku": "B2",
        "sku_id": SKU_ID_B2,
        "flags": int(flags),
        "architecture": {
            "num_layers": arch.num_layers,
            "hidden_size": arch.hidden_size,
            "intermediate_size": arch.intermediate_size,
            "vocab_size": arch.vocab_size,
            "num_attention_heads": arch.num_attention_heads,
            "num_key_value_heads": arch.num_key_value_heads,
            "head_dim": arch.head_dim,
            "partial_rotary_factor": arch.partial_rotary_factor,
            "rope_theta": arch.rope_theta,
            "linear_num_key_heads": arch.linear_num_key_heads,
            "linear_key_head_dim": arch.linear_key_head_dim,
            "linear_num_value_heads": arch.linear_num_value_heads,
            "linear_value_head_dim": arch.linear_value_head_dim,
            "linear_conv_kernel_dim": arch.linear_conv_kernel_dim,
            "rms_norm_eps": arch.rms_norm_eps,
            "bos_token_id": arch.bos_token_id,
            "eos_token_id": arch.eos_token_id,
            "layer_types": list(arch.layer_types),
            "num_experts": 0,
            "top_k": 0,
            "moe_intermediate_size": 0,
            "hc_count": 0,
            "hc_lowrank": 0,
            "ple_layer_idx": 0,
            "ple_num_heads": 0,
            "ple_head_dim": 0,
        },
        "routed_vram_experts": 0,
        "routed_cpu_experts": 0,
        "num_tensors": len(entries),
        "payload_bytes": cur_off,
        "payload_crc32": payload_crc,
        "payload_sha256": payload_sha_digest.hex(),
        "iris_step_fmix32": f"0x{iris_step:08x}",
        "iris_full_fmix32": f"0x{iris_full:08x}",
        "tensors": entries,
    }
    if extra_manifest is not None:
        for k_m, v_m in extra_manifest.items():
            manifest[str(k_m)] = v_m

    manifest_raw = canonical_json_bytes(manifest)
    m_off = SLQW_V4_HEADER_BYTES
    m_len = len(manifest_raw)
    p_off = ((m_off + m_len + 63) // 64) * 64
    pad = b"\x00" * (p_off - (m_off + m_len))
    m_crc = zlib.crc32(manifest_raw) & 0xFFFFFFFF

    hdr = _SLQW4_HDR_STRUCT.pack(
        SLQW_MAGIC,
        SLQW_VERSION_V4,
        SLQW_V4_HEADER_BYTES,
        SKU_ID_B2,
        int(flags),
        arch.num_layers,
        arch.hidden_size,
        arch.vocab_size,
        0, 0, 0, 0, 0, 0, 0, 0,
        arch.bos_token_id,
        arch.eos_token_id,
        0, 0,
        len(entries),
        m_off,
        m_len,
        p_off,
        cur_off,
        payload_crc & 0xFFFFFFFF,
        iris_step & 0xFFFFFFFF,
        iris_full & 0xFFFFFFFF,
        m_crc & 0xFFFFFFFF,
        payload_sha_digest,
        b"\x00" * 92,
    )
    require(len(hdr) == SLQW_V4_HEADER_BYTES, "BAD_HDR", f"header len {len(hdr)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + f".{os.getpid()}.tmp")
    file_hasher = hashlib.sha256()
    with open(tmp_path, "wb") as fh:
        for chunk in (hdr, manifest_raw, pad):
            fh.write(chunk)
            file_hasher.update(chunk)
        for _, raw_b in tensors_with_bytes:
            fh.write(raw_b)
            file_hasher.update(raw_b)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, out_path)

    return {
        "filename": out_path.name,
        "bytes": p_off + cur_off,
        "gib": round((p_off + cur_off) / float(GIB), 4),
        "gpu_payload_bytes": gpu_bytes,
        "gpu_payload_gib": round(gpu_bytes / float(GIB), 4),
        "cpu_payload_bytes": cpu_bytes,
        "cpu_payload_gib": round(cpu_bytes / float(GIB), 4),
        "num_tensors": len(entries),
        "manifest_bytes": m_len,
        "manifest_crc32": m_crc,
        "payload_offset": p_off,
        "payload_bytes": cur_off,
        "payload_crc32": payload_crc,
        "payload_sha256": payload_sha_digest.hex(),
        "file_sha256": file_hasher.hexdigest(),
        "iris_step_fmix32": f"0x{iris_step:08x}",
        "iris_full_fmix32": f"0x{iris_full:08x}",
    }


def write_slqw4_from_disk_parts(
    out_path: Path,
    arch: GoedelArch,
    staging_bin_path: Path,
    staged_records: Sequence[tuple[Mapping[str, Any], int, int]],
    *,
    flags: int,
    extra_manifest: Mapping[str, Any] | None = None,
    chunk_bytes: int = 16 * MIB,
) -> dict[str, Any]:
    """Assemble an exact .slqw v4 archive streaming directly from a disk staging file (<16 MiB RAM)."""
    entries: list[dict[str, Any]] = []
    payload_crc = 0
    payload_hasher = hashlib.sha256()
    cur_off = 0
    gpu_bytes = 0
    cpu_bytes = 0

    with open(staging_bin_path, "rb") as sfh:
        for meta, src_off, src_nb in staged_records:
            codec_id = int(meta["codec_id"])
            shape = [int(d) for d in meta["shape"]]
            exp_nb = expected_packed_bytes(shape, codec_id)
            require(src_nb == exp_nb, "SLQW_BYTE_MISMATCH", f"{meta['name']}: {src_nb} != {exp_nb}")
            sfh.seek(src_off)
            rem = exp_nb
            t_crc = 0
            while rem > 0:
                blk = sfh.read(min(rem, chunk_bytes))
                require(len(blk) > 0, "SLQW_STAGE_EOF", f"truncated staged tensor {meta['name']}")
                t_crc = zlib.crc32(blk, t_crc) & 0xFFFFFFFF
                payload_crc = zlib.crc32(blk, payload_crc) & 0xFFFFFFFF
                payload_hasher.update(blk)
                rem -= len(blk)
            bpw_num, bpw_den = CODEC_BPW_FRAC[codec_id]
            entries.append(
                {
                    "name": str(meta["name"]),
                    "group": str(meta["group"]),
                    "codec_id": codec_id,
                    "codec": CODEC_ID_TO_NAME[codec_id],
                    "residency": str(meta["residency"]),
                    "shape": shape,
                    "offset": cur_off,
                    "nbytes": exp_nb,
                    "crc32": t_crc,
                    "bpw_num": bpw_num,
                    "bpw_den": bpw_den,
                    "sqnr_db": round(sanitize_zero_float(float(meta["sqnr_db"])), 4),
                    "quant_rt_err": sanitize_zero_float(float(meta["quant_rt_err"])),
                }
            )
            if meta["residency"] == "gpu_resident":
                gpu_bytes += exp_nb
            else:
                cpu_bytes += exp_nb
            cur_off += exp_nb

    payload_sha_digest = payload_hasher.digest()
    iris_step, iris_full = compute_iris_v4(entries, payload_crc)

    manifest: dict[str, Any] = {
        "schema": "siliqwen4_slqw_manifest.v4",
        "model_family": "siligoedel_v3_1_qwen3_5_dense",
        "sku": "B2",
        "sku_id": SKU_ID_B2,
        "flags": int(flags),
        "architecture": {
            "num_layers": arch.num_layers,
            "hidden_size": arch.hidden_size,
            "intermediate_size": arch.intermediate_size,
            "vocab_size": arch.vocab_size,
            "num_attention_heads": arch.num_attention_heads,
            "num_key_value_heads": arch.num_key_value_heads,
            "head_dim": arch.head_dim,
            "partial_rotary_factor": arch.partial_rotary_factor,
            "rope_theta": arch.rope_theta,
            "linear_num_key_heads": arch.linear_num_key_heads,
            "linear_key_head_dim": arch.linear_key_head_dim,
            "linear_num_value_heads": arch.linear_num_value_heads,
            "linear_value_head_dim": arch.linear_value_head_dim,
            "linear_conv_kernel_dim": arch.linear_conv_kernel_dim,
            "rms_norm_eps": arch.rms_norm_eps,
            "bos_token_id": arch.bos_token_id,
            "eos_token_id": arch.eos_token_id,
            "layer_types": list(arch.layer_types),
            "num_experts": 0,
            "top_k": 0,
            "moe_intermediate_size": 0,
            "hc_count": 0,
            "hc_lowrank": 0,
            "ple_layer_idx": 0,
            "ple_num_heads": 0,
            "ple_head_dim": 0,
        },
        "routed_vram_experts": 0,
        "routed_cpu_experts": 0,
        "num_tensors": len(entries),
        "payload_bytes": cur_off,
        "payload_crc32": payload_crc,
        "payload_sha256": payload_sha_digest.hex(),
        "iris_step_fmix32": f"0x{iris_step:08x}",
        "iris_full_fmix32": f"0x{iris_full:08x}",
        "tensors": entries,
    }
    if extra_manifest is not None:
        for k_m, v_m in extra_manifest.items():
            manifest[str(k_m)] = v_m

    manifest_raw = canonical_json_bytes(manifest)
    m_off = SLQW_V4_HEADER_BYTES
    m_len = len(manifest_raw)
    p_off = ((m_off + m_len + 63) // 64) * 64
    pad = b"\x00" * (p_off - (m_off + m_len))
    m_crc = zlib.crc32(manifest_raw) & 0xFFFFFFFF

    hdr = _SLQW4_HDR_STRUCT.pack(
        SLQW_MAGIC,
        SLQW_VERSION_V4,
        SLQW_V4_HEADER_BYTES,
        SKU_ID_B2,
        int(flags),
        arch.num_layers,
        arch.hidden_size,
        arch.vocab_size,
        0, 0, 0, 0, 0, 0, 0, 0,
        arch.bos_token_id,
        arch.eos_token_id,
        0, 0,
        len(entries),
        m_off,
        m_len,
        p_off,
        cur_off,
        payload_crc & 0xFFFFFFFF,
        iris_step & 0xFFFFFFFF,
        iris_full & 0xFFFFFFFF,
        m_crc & 0xFFFFFFFF,
        payload_sha_digest,
        b"\x00" * 92,
    )
    require(len(hdr) == SLQW_V4_HEADER_BYTES, "BAD_HDR", f"header len {len(hdr)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + f".{os.getpid()}.tmp")
    file_hasher = hashlib.sha256()
    with open(tmp_path, "wb") as fh, open(staging_bin_path, "rb") as sfh:
        for chunk in (hdr, manifest_raw, pad):
            fh.write(chunk)
            file_hasher.update(chunk)
        for _, src_off, src_nb in staged_records:
            sfh.seek(src_off)
            rem = src_nb
            while rem > 0:
                blk = sfh.read(min(rem, chunk_bytes))
                require(len(blk) > 0, "SLQW_STAGE_COPY_EOF", "truncated staged read during copy")
                fh.write(blk)
                file_hasher.update(blk)
                rem -= len(blk)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, out_path)

    return {
        "filename": out_path.name,
        "bytes": p_off + cur_off,
        "gib": round((p_off + cur_off) / float(GIB), 4),
        "gpu_payload_bytes": gpu_bytes,
        "gpu_payload_gib": round(gpu_bytes / float(GIB), 4),
        "cpu_payload_bytes": cpu_bytes,
        "cpu_payload_gib": round(cpu_bytes / float(GIB), 4),
        "num_tensors": len(entries),
        "manifest_bytes": m_len,
        "manifest_crc32": m_crc,
        "payload_offset": p_off,
        "payload_bytes": cur_off,
        "payload_crc32": payload_crc,
        "payload_sha256": payload_sha_digest.hex(),
        "file_sha256": file_hasher.hexdigest(),
        "iris_step_fmix32": f"0x{iris_step:08x}",
        "iris_full_fmix32": f"0x{iris_full:08x}",
    }


def verify_slqw4_file(path: Path) -> dict[str, Any]:
    with open(path, "rb") as fh:
        hdr_raw = fh.read(SLQW_V4_HEADER_BYTES)
        require(len(hdr_raw) == SLQW_V4_HEADER_BYTES, "SLQW_TRUNC", "header truncated")
        fields = _SLQW4_HDR_STRUCT.unpack(hdr_raw)
        require(fields[0] == SLQW_MAGIC, "SLQW_MAGIC", f"0x{fields[0]:08x}")
        require(fields[1] == SLQW_VERSION_V4, "SLQW_VER", f"{fields[1]}")
        require(fields[2] == SLQW_V4_HEADER_BYTES, "SLQW_HSZ", f"{fields[2]}")
        require(fields[30] == b"\x00" * 92, "SLQW_RES", "non-zero reserved bytes")
        m_off, m_len, p_off, p_len = fields[21], fields[22], fields[23], fields[24]
        p_crc_hdr, i_step_hdr, i_full_hdr, m_crc_hdr, p_sha_hdr = (
            fields[25], fields[26], fields[27], fields[28], fields[29].hex()
        )
        fh.seek(m_off)
        m_raw = fh.read(m_len)
        require((zlib.crc32(m_raw) & 0xFFFFFFFF) == m_crc_hdr, "SLQW_MCRC", "manifest CRC mismatch")
        pad = fh.read(p_off - (m_off + m_len))
        require(all(b == 0 for b in pad), "SLQW_PAD", "non-zero alignment pad")

        manifest = json.loads(m_raw.decode("utf-8"))
        entries = manifest["tensors"]
        require(len(entries) == fields[20], "SLQW_NTENS", f"{len(entries)} != {fields[20]}")
        i_step_calc, i_full_calc = compute_iris_v4(entries, p_crc_hdr)
        require(i_step_calc == i_step_hdr and i_full_calc == i_full_hdr, "SLQW_IRIS", "IRIS-v4 mismatch")

        crc = 0
        h = hashlib.sha256()
        rem = p_len
        while rem > 0:
            blk = fh.read(min(rem, 16 * MIB))
            require(len(blk) > 0, "SLQW_EOF", "unexpected EOF in payload")
            crc = zlib.crc32(blk, crc) & 0xFFFFFFFF
            h.update(blk)
            rem -= len(blk)
        require(len(fh.read(1)) == 0, "SLQW_TRAIL", "unexpected trailing bytes")
        require(crc == p_crc_hdr, "SLQW_PCRC", "payload CRC mismatch")
        require(h.hexdigest() == p_sha_hdr, "SLQW_PSHA", "payload SHA-256 mismatch")

        return {
            "verify_ok": True,
            "num_tensors": len(entries),
            "payload_offset": p_off,
            "payload_bytes": p_len,
            "payload_crc32": crc,
            "payload_sha256": h.hexdigest(),
            "iris_step_fmix32": f"0x{i_step_calc:08x}",
            "iris_full_fmix32": f"0x{i_full_calc:08x}",
            "manifest": manifest,
        }


class PackedD4Linear:
    """2.125 bpw GPU-resident D4_SHIFT256_H64 linear operator with exact activation-side FWHT-64.

    Algebraic identity (Q_64 is symmetric orthogonal, Q_64^T = Q_64):
        x @ (W_rot @ Q_64^T)^T = (x @ Q_64) @ W_rot^T
    Eliminates weight-side FWHT and holds all 368 D4 backbone matrices in 5.07 GiB VRAM.
    """

    def __init__(self, scale_bytes: Any, codes: Any, shape: tuple[int, int]) -> None:
        import torch

        self.scale_bytes = scale_bytes  # uint8 [M, K//64]
        self.codes = codes              # uint8 [M, K//64, 16]
        self.shape = (int(shape[0]), int(shape[1]))
        self.dtype = torch.bfloat16

    @classmethod
    def from_raw_bytes(cls, raw_bytes: bytes, shape: Sequence[int], *, device: str = "cuda") -> "PackedD4Linear":
        import torch

        m_rows, k_cols = int(shape[0]), int(shape[1])
        require(k_cols % 64 == 0, "D4_K_ALIGN", f"k_cols={k_cols} not divisible by 64")
        n_g = k_cols // 64
        buf = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).reshape(m_rows, n_g, 17)
        sb = buf[:, :, 0].contiguous().to(device=device)
        codes = buf[:, :, 1:].contiguous().to(device=device)
        return cls(sb, codes, (m_rows, k_cols))


def linear_packed_d4(
    x: Any,
    p: PackedD4Linear,
    cb_bf16: Any,
    pos_lut_bf16: Any,
    h64_bf16: Any | None = None,
) -> Any:
    import torch
    import torch.nn.functional as F

    m_rows, k_cols = p.shape
    if h64_bf16 is not None:
        x_rot = torch.matmul(x.to(dtype=cb_bf16.dtype).reshape(-1, 64), h64_bf16).reshape(x.shape)
    else:
        x_rot = fwht_orth_torch(x.float(), 64).to(dtype=cb_bf16.dtype)
    with torch.no_grad():
        sc = pos_lut_bf16[p.scale_bytes.int()]
        w_rot = F.embedding(p.codes.int(), cb_bf16)
        w_rot.mul_(sc.unsqueeze(-1).unsqueeze(-1))
        w_rot = w_rot.reshape(m_rows, k_cols)
    return F.linear(x_rot, w_rot)


def unpack_slqw4_to_sd(
    archive_path: Path,
    *,
    device: str = "cuda",
    keep_embed_on_cpu: bool = True,
    keep_d4_packed: bool = False,
    verify_first: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify and unpack a .slqw v4 archive into a PyTorch state dict (embed_tokens on CPU)."""
    import torch

    ver = verify_slqw4_file(archive_path) if verify_first else None
    with open(archive_path, "rb") as fh:
        if ver is None:
            hdr_raw = fh.read(SLQW_V4_HEADER_BYTES)
            fields = _SLQW4_HDR_STRUCT.unpack(hdr_raw)
            m_off, m_len, p_off = fields[21], fields[22], fields[23]
            fh.seek(m_off)
            manifest = json.loads(fh.read(m_len).decode("utf-8"))
        else:
            p_off = int(ver["payload_offset"])
            manifest = ver["manifest"]

        sd: dict[str, Any] = {}
        for ent in manifest["tensors"]:
            name = str(ent["name"])
            codec_id = int(ent["codec_id"])
            shape = [int(d) for d in ent["shape"]]
            off = int(ent["offset"])
            nb = int(ent["nbytes"])
            fh.seek(p_off + off)
            raw = fh.read(nb)
            require(len(raw) == nb, "SLQW_READ_EOF", f"truncated read for {name}")
            require((zlib.crc32(raw) & 0xFFFFFFFF) == int(ent["crc32"]), "SLQW_TCRC", f"CRC mismatch on {name}")

            if keep_embed_on_cpu and name == "model.language_model.embed_tokens.weight":
                # Decode on device fast if GPU available, then move to CPU BF16
                t_dev = unpack_tensor_torch(raw, shape, codec_id, device=device, out_dtype=torch.bfloat16)
                sd[name] = t_dev.to("cpu", non_blocking=False).contiguous()
                del t_dev
            elif keep_d4_packed and codec_id == CODEC_D4_SHIFT256_H64:
                sd[name] = PackedD4Linear.from_raw_bytes(raw, shape, device=device)
            elif codec_id == CODEC_FP32_RAW:
                sd[name] = unpack_tensor_torch(raw, shape, codec_id, device=device, out_dtype=torch.float32)
            else:
                sd[name] = unpack_tensor_torch(raw, shape, codec_id, device=device, out_dtype=torch.bfloat16)
    return sd, manifest


def load_lora_safetensors(lora_path: Path, device: str = "cuda") -> dict[str, tuple[Any, Any, float]]:
    import torch
    from safetensors import safe_open

    raw_t: dict[str, Any] = {}
    with safe_open(str(lora_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            raw_t[k] = sf.get_tensor(k)
    out: dict[str, tuple[Any, Any, float]] = {}
    for k in sorted(raw_t.keys()):
        if k.endswith(".lora_A"):
            base = k[: -len(".lora_A")]
            a_t = raw_t[f"{base}.lora_A"].to(device=device, dtype=torch.bfloat16).contiguous()
            b_t = raw_t[f"{base}.lora_B"].to(device=device, dtype=torch.bfloat16).contiguous()
            sc = float(raw_t[f"{base}.lora_scale"].item())
            out[base] = (a_t, b_t, sc)
    return out


def save_lora_safetensors(lora_modules: Mapping[str, tuple[Any, Any, float]], out_path: Path) -> tuple[str, int]:
    import torch
    from safetensors.torch import save_file

    tensors: dict[str, Any] = {}
    for tk, (a_p, b_p, sc) in sorted(lora_modules.items()):
        tensors[f"{tk}.lora_A"] = a_p.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        tensors[f"{tk}.lora_B"] = b_p.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        tensors[f"{tk}.lora_scale"] = torch.tensor([float(sc)], dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path))
    raw = out_path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


# ---------------------------------------------------------------------------
# 5. Exact Qwen3_5 Text Engine with Left-Padded Batched Generation + Schmitt
# ---------------------------------------------------------------------------

def _rmsnorm_qwen35(x: Any, w: Any, eps: float, add_one: bool = True) -> Any:
    import torch

    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    scale = (1.0 + w.float()) if add_one else w.float()
    return (out * scale).to(x.dtype)


def _rmsnorm_gated_qwen35(x: Any, gate: Any, w: Any, eps: float) -> Any:
    import torch
    import torch.nn.functional as F

    orig_dt = x.dtype
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = out * w.float()
    out = out * F.silu(gate.float())
    return out.to(orig_dt)


def _rotate_half(x: Any) -> Any:
    import torch

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _l2norm_f32(x: Any, eps: float = 1e-6) -> Any:
    import torch

    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _chunk_gdn_torch(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    *,
    chunk_size: int = 64,
    initial_state: Any | None = None,
    output_final_state: bool = False,
) -> tuple[Any, Any | None]:
    """Exact Qwen3_5 Gated DeltaNet chunked forward."""
    import torch
    import torch.nn.functional as F

    initial_dtype = query.dtype
    nk = key.shape[2]
    nv = value.shape[2]
    if nk != nv:
        rep = nv // nk
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    q = _l2norm_f32(query.float(), 1e-6).transpose(1, 2).contiguous()
    k = _l2norm_f32(key.float(), 1e-6).transpose(1, 2).contiguous()
    v = value.float().transpose(1, 2).contiguous()
    b = beta.float().transpose(1, 2).contiguous()
    gf = g.float().transpose(1, 2).contiguous()

    bsz, n_heads, seq_len, dk = k.shape
    dv = v.shape[-1]
    pad_sz = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad_sz > 0:
        q = F.pad(q, (0, 0, 0, pad_sz))
        k = F.pad(k, (0, 0, 0, pad_sz))
        v = F.pad(v, (0, 0, 0, pad_sz))
        b = F.pad(b, (0, pad_sz))
        gf = F.pad(gf, (0, pad_sz))
    tot_len = seq_len + pad_sz
    q = q * (float(dk) ** -0.5)

    num_chunks = tot_len // chunk_size
    q = q.reshape(bsz, n_heads, num_chunks, chunk_size, dk)
    k = k.reshape(bsz, n_heads, num_chunks, chunk_size, dk)
    v = v.reshape(bsz, n_heads, num_chunks, chunk_size, dv)
    b = b.reshape(bsz, n_heads, num_chunks, chunk_size)
    gf = gf.reshape(bsz, n_heads, num_chunks, chunk_size)

    tril_mask = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=q.device))
    strict_triu = torch.triu(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=q.device), diagonal=0)
    strict_upper = torch.triu(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=q.device), diagonal=1)
    eye = torch.eye(chunk_size, dtype=torch.float32, device=q.device)
    zero_cc = torch.zeros((1, 1, chunk_size, chunk_size), dtype=torch.float32, device=q.device)

    state = (
        torch.zeros((bsz, n_heads, dk, dv), dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.to(torch.float32)
    )

    out_chunks: list[Any] = []
    for i in range(num_chunks):
        q_i = q[:, :, i]
        k_i = k[:, :, i]
        b_i = b[:, :, i].unsqueeze(-1)
        kb_i = k_i * b_i
        vb_i = v[:, :, i] * b_i
        cd_i = gf[:, :, i].cumsum(dim=-1)
        cd_exp_i = cd_i.exp()

        dec_diff_i = cd_i.unsqueeze(-1) - cd_i.unsqueeze(-2)
        dec_mat_i = torch.where(tril_mask, dec_diff_i.clamp(max=30.0).exp(), zero_cc)

        attn_i = -(kb_i @ k_i.transpose(-1, -2)) * dec_mat_i
        attn_i = attn_i.masked_fill(strict_triu, 0.0)
        inv_i = torch.linalg.solve_triangular(eye - attn_i, eye.expand_as(attn_i), upper=False)

        new_vals_i = inv_i @ vb_i
        k_cumdec_i = inv_i @ (kb_i * cd_exp_i.unsqueeze(-1))

        intra_i = ((q_i @ k_i.transpose(-1, -2)) * dec_mat_i).masked_fill(strict_upper, 0.0)
        v_new_i = new_vals_i - k_cumdec_i @ state
        q_scaled_i = q_i * cd_exp_i.unsqueeze(-1)
        out_i = q_scaled_i @ state + intra_i @ v_new_i
        out_chunks.append(out_i)

        k_scaled_i = k_i * (cd_i[..., -1:] - cd_i).exp().unsqueeze(-1)
        chunk_dec_i = cd_i[..., -1].exp()[..., None, None]
        state = state * chunk_dec_i + k_scaled_i.transpose(-1, -2) @ v_new_i

    out = torch.cat(out_chunks, dim=2)[:, :, :seq_len, :].transpose(1, 2).contiguous().to(initial_dtype)
    return out, (state if output_final_state else None)


def _recurrent_gdn_step_torch(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    state: Any,
) -> tuple[Any, Any]:
    import torch

    orig_dt = query.dtype
    nk, dk = key.shape[2], key.shape[3]
    nv = value.shape[2]
    if nk != nv:
        rep = nv // nk
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)
    qt = _l2norm_f32(query[:, 0].float(), 1e-6) * (float(dk) ** -0.5)
    kt = _l2norm_f32(key[:, 0].float(), 1e-6)
    vt = value[:, 0].float()
    dt = g[:, 0].float().exp()[..., None, None]
    bt = beta[:, 0].float().unsqueeze(-1)

    st = state.float() * dt
    kv_mem = (st * kt.unsqueeze(-1)).sum(dim=-2)
    delta = (vt - kv_mem) * bt
    st = st + kt.unsqueeze(-1) * delta.unsqueeze(-2)
    out = (st * qt.unsqueeze(-1)).sum(dim=-2).unsqueeze(1).to(orig_dt)
    return out, st


def sample_next_token_coupled(
    logits_1d: Any,
    *,
    temperature: float,
    top_p: float,
    rng: Any,
) -> int:
    """Deterministic per-sequence inverse-CDF top-p sampler (100% batch-size invariant)."""
    import torch

    if temperature <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())
    scaled = logits_1d.float() / float(temperature)
    probs = torch.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        # Keep tokens up to and including the first crossing of top_p
        keep = (cdf - sorted_p) < float(top_p)
        keep[0] = True
        kept_p = sorted_p * keep.to(sorted_p.dtype)
        kept_p = kept_p / kept_p.sum().clamp_min(1e-12)
        cdf_kept = torch.cumsum(kept_p, dim=-1)
        u = float(torch.rand((), generator=rng, dtype=torch.float64).item())
        pos = int(torch.searchsorted(cdf_kept, torch.tensor(u, dtype=cdf_kept.dtype, device=cdf_kept.device)).clamp(max=kept_p.numel() - 1).item())
        return int(sorted_idx[pos].item())
    cdf = torch.cumsum(probs, dim=-1)
    u = float(torch.rand((), generator=rng, dtype=torch.float64).item())
    pos = int(torch.searchsorted(cdf, torch.tensor(u, dtype=cdf.dtype, device=cdf.device)).clamp(max=probs.numel() - 1).item())
    return pos


class Qwen35TextModel:
    """Exact Qwen3_5 text-only model with BF16, quantized, K=1 LoRA, and left-padded batched generation."""

    def __init__(self, arch: GoedelArch, sd: dict[str, Any], device: str) -> None:
        import torch

        self.arch = arch
        self.sd = sd
        self.device = torch.device(device)
        self.prefill_chunk_bs: int = 16
        self.lora_modules: dict[str, tuple[Any, Any, float]] = {}
        rot_dim = int(arch.head_dim * arch.partial_rotary_factor)
        inv_freq = 1.0 / (
            arch.rope_theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=self.device) / float(rot_dim))
        )
        self.inv_freq = inv_freq
        self.rot_dim = rot_dim
        self._d4_cb_bf16 = torch.tensor(D4_SHIFT256_LUT, dtype=torch.bfloat16, device=self.device)
        self._fp8_pos_lut_bf16 = torch.tensor(
            [fp8_e4m3fn_byte_to_float_py(b) for b in range(128)], dtype=torch.bfloat16, device=self.device
        )
        self._h64_bf16 = fwht_orth_torch(
            torch.eye(64, dtype=torch.float32, device=self.device), 64
        ).to(dtype=torch.bfloat16).contiguous()

    def _lin(self, x: Any, key: str) -> Any:
        import torch.nn.functional as F

        w = self.sd[key]
        if isinstance(w, PackedD4Linear):
            y = linear_packed_d4(x, w, self._d4_cb_bf16, self._fp8_pos_lut_bf16, self._h64_bf16)
        else:
            y = F.linear(x.to(w.dtype), w)
        if key in self.lora_modules:
            a_p, b_p, sc = self.lora_modules[key]
            delta = F.linear(F.linear(x.to(a_p.dtype), a_p), b_p) * sc
            y = y + delta.to(y.dtype)
        return y

    def _rope_cos_sin(self, pos_ids: Any, dtype: Any) -> tuple[Any, Any]:
        import torch

        freqs = pos_ids[..., None].float() * self.inv_freq[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def _layer_tok_mix_linear_single(
        self,
        l_idx: int,
        hn: Any,
        caches: dict[str, Any] | None,
        pad_mask: Any | None,
        return_states_only: bool = False,
    ) -> tuple[Any, Any | None, Any | None]:
        import torch
        import torch.nn.functional as F

        a = self.arch
        pfx = f"model.language_model.layers.{l_idx}"
        bsz, seq_len, _ = hn.shape

        mixed_qkv = self._lin(hn, f"{pfx}.linear_attn.in_proj_qkv.weight").transpose(1, 2)
        z = self._lin(hn, f"{pfx}.linear_attn.in_proj_z.weight").reshape(
            bsz, seq_len, a.linear_num_value_heads, a.linear_value_head_dim
        )
        b_proj = self._lin(hn, f"{pfx}.linear_attn.in_proj_b.weight")
        a_proj = self._lin(hn, f"{pfx}.linear_attn.in_proj_a.weight")

        if pad_mask is not None and seq_len > 1:
            mixed_qkv = mixed_qkv * pad_mask.unsqueeze(1).to(mixed_qkv.dtype)

        conv_w = self.sd[f"{pfx}.linear_attn.conv1d.weight"]
        k_sz = int(conv_w.shape[-1])
        c_ch = int(conv_w.shape[0])

        conv_st_out = None
        if caches is not None and l_idx in caches["conv"] and seq_len == 1 and not return_states_only:
            c_st = caches["conv"][l_idx]
            cat_in = torch.cat((c_st, mixed_qkv), dim=-1).to(conv_w.dtype)
            caches["conv"][l_idx] = cat_in[:, :, -k_sz:].detach()
            conv_out = F.conv1d(cat_in, conv_w, None, padding=0, groups=c_ch)[:, :, -1:]
            mixed_qkv = F.silu(conv_out).to(hn.dtype)
        else:
            if caches is not None or return_states_only:
                pad_st = max(0, k_sz - seq_len)
                conv_st_out = F.pad(mixed_qkv, (pad_st, 0))[:, :, -k_sz:].to(conv_w.dtype).detach()
                if caches is not None and not return_states_only:
                    caches["conv"][l_idx] = conv_st_out
            conv_out = F.conv1d(
                mixed_qkv.to(conv_w.dtype), conv_w, None, padding=k_sz - 1, groups=c_ch
            )[:, :, :seq_len]
            mixed_qkv = F.silu(conv_out).to(hn.dtype)
        del conv_out

        mixed_qkv = mixed_qkv.transpose(1, 2)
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

        if pad_mask is not None and seq_len > 1:
            m_f = pad_mask.unsqueeze(-1).to(torch.float32)
            beta = beta * m_f
            g_dec = g_dec * m_f

        gdn_st_out = None
        if caches is not None and l_idx in caches["gdn"] and seq_len == 1 and not return_states_only:
            core_out, new_st = _recurrent_gdn_step_torch(q_g, k_g, v_g, g_dec, beta, caches["gdn"][l_idx])
            caches["gdn"][l_idx] = new_st.detach()
        else:
            init_st = caches["gdn"].get(l_idx) if (caches is not None and not return_states_only) else None
            need_st = (caches is not None) or return_states_only
            core_out, new_st = _chunk_gdn_torch(
                q_g, k_g, v_g, g_dec, beta,
                chunk_size=64, initial_state=init_st, output_final_state=need_st,
            )
            if new_st is not None:
                gdn_st_out = new_st.detach()
                if caches is not None and not return_states_only:
                    caches["gdn"][l_idx] = gdn_st_out

        core_out = _rmsnorm_gated_qwen35(
            core_out.reshape(-1, a.linear_value_head_dim),
            z.reshape(-1, a.linear_value_head_dim),
            self.sd[f"{pfx}.linear_attn.norm.weight"],
            a.rms_norm_eps,
        ).reshape(bsz, seq_len, v_dim)
        tok_out = self._lin(core_out, f"{pfx}.linear_attn.out_proj.weight")
        return tok_out, conv_st_out, gdn_st_out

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
        import torch
        import torch.nn.functional as F

        a = self.arch
        pfx = f"model.language_model.layers.{l_idx}"
        bsz, seq_len, _ = hn.shape

        q_full = self._lin(hn, f"{pfx}.self_attn.q_proj.weight").view(
            bsz, seq_len, a.num_attention_heads, a.head_dim * 2
        )
        q_st, gate = torch.chunk(q_full, 2, dim=-1)
        gate = gate.reshape(bsz, seq_len, a.num_attention_heads * a.head_dim)

        k_st = self._lin(hn, f"{pfx}.self_attn.k_proj.weight").view(
            bsz, seq_len, a.num_key_value_heads, a.head_dim
        )
        v_st = self._lin(hn, f"{pfx}.self_attn.v_proj.weight").view(
            bsz, seq_len, a.num_key_value_heads, a.head_dim
        )

        q_st = _rmsnorm_qwen35(q_st, self.sd[f"{pfx}.self_attn.q_norm.weight"], a.rms_norm_eps, add_one=True).transpose(1, 2)
        k_st = _rmsnorm_qwen35(k_st, self.sd[f"{pfx}.self_attn.k_norm.weight"], a.rms_norm_eps, add_one=True).transpose(1, 2)
        v_st = v_st.transpose(1, 2)

        r_dim = self.rot_dim
        c_u = cos.unsqueeze(1)
        s_u = sin.unsqueeze(1)
        q_rot = (q_st[..., :r_dim] * c_u) + (_rotate_half(q_st[..., :r_dim]) * s_u)
        k_rot = (k_st[..., :r_dim] * c_u) + (_rotate_half(k_st[..., :r_dim]) * s_u)
        q_st = torch.cat((q_rot, q_st[..., r_dim:]), dim=-1)
        k_st = torch.cat((k_rot, k_st[..., r_dim:]), dim=-1)

        k_out = None
        v_out = None
        if caches is not None and not return_kv_only:
            if l_idx in caches["kv"]:
                pk, pv = caches["kv"][l_idx]
                k_st = torch.cat((pk, k_st), dim=2)
                v_st = torch.cat((pv, v_st), dim=2)
            caches["kv"][l_idx] = (k_st.detach(), v_st.detach())
        elif return_kv_only:
            k_out = k_st.detach()
            v_out = v_st.detach()

        n_rep = a.num_attention_heads // a.num_key_value_heads
        k_exp = k_st.repeat_interleave(n_rep, dim=1)
        v_exp = v_st.repeat_interleave(n_rep, dim=1)
        if attn_mask is not None:
            if seq_len > 1 and bsz > 8:
                chunks_a = []
                for mb in range(0, bsz, 8):
                    chunks_a.append(
                        F.scaled_dot_product_attention(
                            q_st[mb : mb + 8],
                            k_exp[mb : mb + 8],
                            v_exp[mb : mb + 8],
                            attn_mask=attn_mask[mb : mb + 8],
                            is_causal=False,
                        )
                    )
                attn_out = torch.cat(chunks_a, dim=0)
            else:
                attn_out = F.scaled_dot_product_attention(q_st, k_exp, v_exp, attn_mask=attn_mask, is_causal=False)
        else:
            attn_out = F.scaled_dot_product_attention(q_st, k_exp, v_exp, is_causal=(seq_len > 1))
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, a.num_attention_heads * a.head_dim)
        attn_out = attn_out * torch.sigmoid(gate.float()).to(attn_out.dtype)
        tok_out = self._lin(attn_out, f"{pfx}.self_attn.o_proj.weight")
        return tok_out, k_out, v_out

    def _layer_tok_mix(
        self,
        l_idx: int,
        h: Any,
        cos: Any,
        sin: Any,
        caches: dict[str, Any] | None,
        pad_mask: Any | None,
        attn_mask: Any | None,
    ) -> Any:
        import torch

        a = self.arch
        pfx = f"model.language_model.layers.{l_idx}"
        lt = a.layer_types[l_idx]
        bsz, seq_len, _ = h.shape
        hn = _rmsnorm_qwen35(h, self.sd[f"{pfx}.input_layernorm.weight"], a.rms_norm_eps, add_one=True)

        can_chunk = (
            (not torch.is_grad_enabled())
            and seq_len > 1
            and bsz > self.prefill_chunk_bs
            and (
                caches is None
                or (
                    l_idx not in caches["gdn"]
                    and l_idx not in caches["conv"]
                    and l_idx not in caches["kv"]
                )
            )
        )
        if not can_chunk:
            if lt == "linear_attention":
                tok_out, _, _ = self._layer_tok_mix_linear_single(l_idx, hn, caches, pad_mask, return_states_only=False)
            else:
                tok_out, _, _ = self._layer_tok_mix_full_single(l_idx, hn, cos, sin, caches, attn_mask, return_kv_only=False)
            return tok_out

        cb = self.prefill_chunk_bs
        tok_outs: list[Any] = []
        if lt == "linear_attention":
            conv_sts: list[Any] = []
            gdn_sts: list[Any] = []
            for b0 in range(0, bsz, cb):
                b1 = min(bsz, b0 + cb)
                pm_mb = pad_mask[b0:b1] if pad_mask is not None else None
                to_mb, cs_mb, gs_mb = self._layer_tok_mix_linear_single(
                    l_idx, hn[b0:b1], None, pm_mb, return_states_only=(caches is not None)
                )
                tok_outs.append(to_mb)
                if caches is not None:
                    conv_sts.append(cs_mb)
                    gdn_sts.append(gs_mb)
            if caches is not None:
                caches["conv"][l_idx] = torch.cat(conv_sts, dim=0)
                caches["gdn"][l_idx] = torch.cat(gdn_sts, dim=0)
            return torch.cat(tok_outs, dim=0)

        ks: list[Any] = []
        vs: list[Any] = []
        for b0 in range(0, bsz, cb):
            b1 = min(bsz, b0 + cb)
            am_mb = attn_mask[b0:b1] if attn_mask is not None else None
            to_mb, k_mb, v_mb = self._layer_tok_mix_full_single(
                l_idx, hn[b0:b1], cos[b0:b1], sin[b0:b1], None, am_mb, return_kv_only=(caches is not None)
            )
            tok_outs.append(to_mb)
            if caches is not None:
                ks.append(k_mb)
                vs.append(v_mb)
        if caches is not None:
            caches["kv"][l_idx] = (torch.cat(ks, dim=0), torch.cat(vs, dim=0))
        return torch.cat(tok_outs, dim=0)

    def _layer_mlp(self, l_idx: int, h: Any) -> Any:
        import torch
        import torch.nn.functional as F

        a = self.arch
        pfx = f"model.language_model.layers.{l_idx}"
        bsz, seq_len, _ = h.shape
        hn2 = _rmsnorm_qwen35(h, self.sd[f"{pfx}.post_attention_layernorm.weight"], a.rms_norm_eps, add_one=True)

        if torch.is_grad_enabled():
            g_mlp = self._lin(hn2, f"{pfx}.mlp.gate_proj.weight")
            u_mlp = self._lin(hn2, f"{pfx}.mlp.up_proj.weight")
            return self._lin(F.silu(g_mlp) * u_mlp, f"{pfx}.mlp.down_proj.weight")

        if seq_len > 1 and bsz > self.prefill_chunk_bs:
            cb = self.prefill_chunk_bs
            outs: list[Any] = []
            for b0 in range(0, bsz, cb):
                hn_mb = hn2[b0 : min(bsz, b0 + cb)]
                g_mlp = self._lin(hn_mb, f"{pfx}.mlp.gate_proj.weight")
                u_mlp = self._lin(hn_mb, f"{pfx}.mlp.up_proj.weight")
                act = F.silu(g_mlp)
                del g_mlp
                act.mul_(u_mlp)
                del u_mlp
                outs.append(self._lin(act, f"{pfx}.mlp.down_proj.weight"))
                del act
            return torch.cat(outs, dim=0)

        g_mlp = self._lin(hn2, f"{pfx}.mlp.gate_proj.weight")
        u_mlp = self._lin(hn2, f"{pfx}.mlp.up_proj.weight")
        act = F.silu(g_mlp)
        del g_mlp
        act.mul_(u_mlp)
        del u_mlp
        return self._lin(act, f"{pfx}.mlp.down_proj.weight")

    def _layer_forward(
        self,
        l_idx: int,
        h: Any,
        cos: Any,
        sin: Any,
        caches: dict[str, Any] | None,
        pad_mask: Any | None = None,
        attn_mask: Any | None = None,
    ) -> Any:
        # Separate tok-mix and MLP frames so all attention/GDN/conv temporaries are
        # released before MLP allocation under torch.no_grad().
        h = h + self._layer_tok_mix(l_idx, h, cos, sin, caches, pad_mask, attn_mask)
        return h + self._layer_mlp(l_idx, h)

    def forward(
        self,
        input_ids: Any,
        *,
        caches: dict[str, Any] | None = None,
        use_checkpoint: bool = False,
        pad_mask: Any | None = None,
        last_only: bool = False,
    ) -> Any:
        import torch
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint

        bsz, seq_len = input_ids.shape
        attn_mask = None

        if pad_mask is not None:
            # Left-padded prefill
            require(seq_len > 1, "PAD_MASK_SEQ1", "pad_mask only expected on prefill (seq_len > 1)")
            pos_ids = (pad_mask.long().cumsum(dim=1) - 1).clamp(min=0)
            tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=self.device))
            eye = torch.eye(seq_len, dtype=torch.bool, device=self.device)
            # Real query attends to causal real keys; pad query keeps self diagonal to prevent NaN
            attn_mask = (tril.unsqueeze(0) & pad_mask.unsqueeze(1)) | eye.unsqueeze(0)
            attn_mask = attn_mask.unsqueeze(1)  # (B, 1, S, S)
            if caches is not None:
                caches["pos_vec"] = pad_mask.long().sum(dim=1, keepdim=True)
                caches["attn_key_mask"] = pad_mask.clone()
        elif caches is not None and "pos_vec" in caches:
            # Batched decode step (seq_len == 1)
            require(seq_len == 1, "BATCH_DECODE_SEQ", f"expected seq_len==1, got {seq_len}")
            pos_ids = caches["pos_vec"]
            caches["pos_vec"] = pos_ids + 1
            new_col = torch.ones((bsz, 1), dtype=torch.bool, device=self.device)
            key_mask = torch.cat((caches["attn_key_mask"], new_col), dim=1)
            caches["attn_key_mask"] = key_mask
            attn_mask = key_mask[:, None, None, :]  # (B, 1, 1, S_tot)
        else:
            past_len = int(caches["pos"]) if caches is not None else 0
            pos_ids = torch.arange(past_len, past_len + seq_len, dtype=torch.int64, device=self.device).unsqueeze(0).expand(bsz, -1)

        emb_w = self.sd["model.language_model.embed_tokens.weight"]
        if emb_w.device != self.device:
            h = F.embedding(input_ids.to(emb_w.device), emb_w).to(self.device)
        else:
            h = F.embedding(input_ids, emb_w)
        cos, sin = self._rope_cos_sin(pos_ids, h.dtype)

        if use_checkpoint and caches is None:
            for l_idx in range(self.arch.num_layers):
                h = checkpoint(
                    lambda x, _li=l_idx: self._layer_forward(_li, x, cos, sin, None, pad_mask, attn_mask),
                    h,
                    use_reentrant=False,
                )
        else:
            for l_idx in range(self.arch.num_layers):
                h = self._layer_forward(l_idx, h, cos, sin, caches, pad_mask, attn_mask)

        if caches is not None and "pos_vec" not in caches:
            caches["pos"] = int(caches.get("pos", 0)) + seq_len
        if last_only:
            h = h[:, -1:, :]
        h = _rmsnorm_qwen35(h, self.sd["model.language_model.norm.weight"], self.arch.rms_norm_eps, add_one=True)
        return self._lin(h, "lm_head.weight")

    def generate_batch(
        self,
        prompts_ids: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        stop_ids: Sequence[int],
        temperature: float = 0.0,
        top_p: float = 0.95,
        seeds: Sequence[int] | None = None,
        pad_id: int = 248044,
        schmitt_cfg: SchmittConfig | None = None,
        protected_ids: Sequence[int] = (),
    ) -> tuple[list[list[int]], list[dict[str, Any]]]:
        """Exact left-padded batched generation with per-sequence CPU RNG & optional Schmitt stabilizer."""
        import torch

        bsz = len(prompts_ids)
        require(bsz >= 1, "EMPTY_BATCH", "prompts_ids must be non-empty")
        stop_set = set(int(x) for x in stop_ids)
        max_len = max(len(p) for p in prompts_ids)
        use_pad = any(len(p) != max_len for p in prompts_ids) or bsz > 1

        inp = torch.full((bsz, max_len), int(pad_id), dtype=torch.int64, device=self.device)
        pmask = torch.zeros((bsz, max_len), dtype=torch.bool, device=self.device)
        for i, p in enumerate(prompts_ids):
            l_i = len(p)
            inp[i, max_len - l_i :] = torch.tensor(list(p), dtype=torch.int64, device=self.device)
            pmask[i, max_len - l_i :] = True

        rngs: list[Any] = []
        for i in range(bsz):
            g = torch.Generator(device="cpu")
            s_i = int(seeds[i]) if seeds is not None else (42 + i)
            g.manual_seed(s_i & 0x7FFFFFFF)
            rngs.append(g)

        prot_all = tuple(sorted(set(int(x) for x in stop_ids) | set(int(x) for x in protected_ids)))
        stabs = [
            SchmittProofLoopStabilizer(schmitt_cfg, protected_ids=prot_all)
            if (schmitt_cfg is not None and schmitt_cfg.enabled)
            else None
            for _ in range(bsz)
        ]

        caches: dict[str, Any] = {"pos": 0, "kv": {}, "gdn": {}, "conv": {}}
        gens: list[list[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz

        with torch.no_grad():
            logits = self.forward(
                inp,
                caches=caches,
                pad_mask=(pmask if use_pad else None),
                last_only=True,
            )[:, 0, :]  # (B, V)

            nxt_tokens: list[int] = []
            for i in range(bsz):
                row_l = logits[i]
                tid = sample_next_token_coupled(row_l, temperature=temperature, top_p=top_p, rng=rngs[i])
                gens[i].append(tid)
                if stabs[i] is not None:
                    stabs[i].observe(tid)
                if tid in stop_set:
                    finished[i] = True
                nxt_tokens.append(tid)

            for _step in range(1, max_new_tokens):
                if all(finished):
                    break
                step_in = torch.tensor([[t] for t in nxt_tokens], dtype=torch.int64, device=self.device)
                logits = self.forward(step_in, caches=caches, last_only=True)[:, 0, :]
                nxt_tokens = []
                for i in range(bsz):
                    if finished[i]:
                        nxt_tokens.append(int(pad_id))
                        continue
                    row_l = logits[i]
                    if stabs[i] is not None and stabs[i].latched:
                        row_l = row_l.clone()
                        stabs[i].apply_logits_inplace(row_l)
                    tid = sample_next_token_coupled(row_l, temperature=temperature, top_p=top_p, rng=rngs[i])
                    gens[i].append(tid)
                    if stabs[i] is not None:
                        stabs[i].observe(tid)
                    if tid in stop_set:
                        finished[i] = True
                    nxt_tokens.append(tid)

        telem = [
            stabs[i].telemetry()
            if stabs[i] is not None
            else {"enabled": False, "n_latches": 0, "n_interventions": 0, "max_pressure": 0, "first_latch_step": -1}
            for i in range(bsz)
        ]
        return gens, telem


# ---------------------------------------------------------------------------
# 6. Exact 4-Family PostTrain-KN Diagonal Gauge Equilibration (0-Error)
# ---------------------------------------------------------------------------

def _kn_balance_norm_to_linears(
    sd: dict[str, Any],
    norm_key: str,
    lin_keys: Sequence[str],
    *,
    s_min: float = 0.25,
    s_max: float = 4.0,
) -> tuple[int, float, float]:
    import torch

    nw = sd[norm_key]
    eff_n = 1.0 + nw.float()
    col_sq = torch.zeros_like(eff_n)
    for lk in lin_keys:
        w = sd[lk].float()
        col_sq = col_sq + (w * w).sum(dim=0)
    e_before = float((eff_n * eff_n).sum().item() + col_sq.sum().item())
    col_norm = torch.sqrt(col_sq.clamp_min(1e-12))
    n_abs = eff_n.abs().clamp_min(1e-4)
    med_c = torch.median(col_norm).clamp_min(1e-6)
    s = torch.pow((med_c / col_norm).clamp(min=1e-4, max=1e4), 0.35).clamp(min=s_min, max=s_max)
    s = torch.where(n_abs < 1e-2, torch.ones_like(s), s)
    new_eff_n = eff_n / s
    sd[norm_key] = (new_eff_n - 1.0).to(nw.dtype)
    new_col_sq = torch.zeros_like(eff_n)
    for lk in lin_keys:
        w = sd[lk]
        w_new = (w.float() * s.unsqueeze(0)).to(w.dtype)
        sd[lk] = w_new
        new_col_sq = new_col_sq + (w_new.float() ** 2).sum(dim=0)
    e_after = float((new_eff_n * new_eff_n).sum().item() + new_col_sq.sum().item())
    return int(eff_n.numel()), e_before, e_after


def _kn_balance_up_down(
    sd: dict[str, Any],
    up_key: str,
    down_key: str,
    *,
    s_min: float = 0.25,
    s_max: float = 4.0,
) -> tuple[int, float, float]:
    import torch

    uw = sd[up_key]
    dw = sd[down_key]
    u_row = torch.sqrt((uw.float() ** 2).sum(dim=1).clamp_min(1e-12))
    d_col = torch.sqrt((dw.float() ** 2).sum(dim=0).clamp_min(1e-12))
    e_before = float((u_row ** 2).sum().item() + (d_col ** 2).sum().item())
    s = torch.sqrt((d_col / u_row).clamp(min=1e-6, max=1e6)).clamp(min=s_min, max=s_max)
    sd[up_key] = (uw.float() * s.unsqueeze(1)).to(uw.dtype)
    sd[down_key] = (dw.float() / s.unsqueeze(0)).to(dw.dtype)
    u_after = (sd[up_key].float() ** 2).sum().item()
    d_after = (sd[down_key].float() ** 2).sum().item()
    e_after = float(u_after + d_after)
    return int(s.numel()), e_before, e_after


def apply_layer_posttrain_kn(
    layer_sd: dict[str, Any],
    arch: GoedelArch,
    l_idx: int,
    *,
    s_min: float = 0.25,
    s_max: float = 4.0,
) -> tuple[int, float, float]:
    """Exact 0-error layer-local PostTrain-KN diagonal gauge equilibration."""
    import torch

    pfx = f"model.language_model.layers.{l_idx}"
    dofs = 0
    eb = 0.0
    ea = 0.0
    with torch.no_grad():
        if arch.layer_types[l_idx] == "linear_attention":
            d1, b1, a1 = _kn_balance_norm_to_linears(
                layer_sd,
                f"{pfx}.input_layernorm.weight",
                [
                    f"{pfx}.linear_attn.in_proj_qkv.weight",
                    f"{pfx}.linear_attn.in_proj_z.weight",
                    f"{pfx}.linear_attn.in_proj_a.weight",
                    f"{pfx}.linear_attn.in_proj_b.weight",
                ],
                s_min=s_min,
                s_max=s_max,
            )
        else:
            d1, b1, a1 = _kn_balance_norm_to_linears(
                layer_sd,
                f"{pfx}.input_layernorm.weight",
                [
                    f"{pfx}.self_attn.q_proj.weight",
                    f"{pfx}.self_attn.k_proj.weight",
                    f"{pfx}.self_attn.v_proj.weight",
                ],
                s_min=s_min,
                s_max=s_max,
            )
        d2, b2, a2 = _kn_balance_norm_to_linears(
            layer_sd,
            f"{pfx}.post_attention_layernorm.weight",
            [f"{pfx}.mlp.gate_proj.weight", f"{pfx}.mlp.up_proj.weight"],
            s_min=s_min,
            s_max=s_max,
        )
        d3, b3, a3 = _kn_balance_up_down(
            layer_sd,
            f"{pfx}.mlp.up_proj.weight",
            f"{pfx}.mlp.down_proj.weight",
            s_min=s_min,
            s_max=s_max,
        )
        dofs = d1 + d2 + d3
        eb = b1 + b2 + b3
        ea = a1 + a2 + a3
    return dofs, eb, ea


def apply_head_posttrain_kn(
    head_sd: dict[str, Any],
    *,
    s_min: float = 0.25,
    s_max: float = 4.0,
) -> tuple[int, float, float]:
    """Exact 0-error PostTrain-KN on final norm + lm_head."""
    import torch

    with torch.no_grad():
        return _kn_balance_norm_to_linears(
            head_sd,
            "model.language_model.norm.weight",
            ["lm_head.weight"],
            s_min=s_min,
            s_max=s_max,
        )


def apply_goedel_posttrain_kn(
    sd: dict[str, Any],
    arch: GoedelArch,
    *,
    s_min: float = 0.25,
    s_max: float = 4.0,
) -> dict[str, Any]:
    total_dofs = 0
    energy_before = 0.0
    energy_after = 0.0

    for l_idx in range(arch.num_layers):
        d, eb, ea = apply_layer_posttrain_kn(sd, arch, l_idx, s_min=s_min, s_max=s_max)
        total_dofs += d
        energy_before += eb
        energy_after += ea
    dh, ebh, eah = apply_head_posttrain_kn(sd, s_min=s_min, s_max=s_max)
    total_dofs += dh
    energy_before += ebh
    energy_after += eah

    return {
        "dofs_total": total_dofs,
        "s_clamp": [s_min, s_max],
        "energy_before": round(energy_before, 4),
        "energy_after": round(energy_after, 4),
    }


# ---------------------------------------------------------------------------
# 7. Real 10 Hz NVML Telemetry Sampler (Board-Only Power + Verbatim Disclaimer)
# ---------------------------------------------------------------------------

class NVMLPowerMonitor:
    """10 Hz real NVML power/thermal/throttle telemetry monitor."""

    def __init__(self, device_index: int = 0, poll_hz: float = 10.0) -> None:
        self.device_index = int(device_index)
        self.period = 1.0 / max(float(poll_hz), 1.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.power_w: list[float] = []
        self.temps_c: list[float] = []
        self.throttle_mask: int = 0
        self.thr_ok: int = 0
        self.thr_fail: int = 0
        self.t0: float = 0.0
        self.t1: float = 0.0
        self._nvml_ok: bool = False
        self._pynvml: Any = None
        self._handle: Any = None

    def start(self) -> None:
        self.t0 = time.perf_counter()
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml_ok = True
        except Exception:
            self._nvml_ok = False
            return

        def _loop() -> None:
            while not self._stop.is_set():
                try:
                    mw = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)
                    self.power_w.append(float(mw) / 1000.0)
                except Exception:
                    pass
                try:
                    tc = self._pynvml.nvmlDeviceGetTemperature(
                        self._handle, self._pynvml.NVML_TEMPERATURE_GPU
                    )
                    self.temps_c.append(float(tc))
                except Exception:
                    pass
                try:
                    msk = int(self._pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(self._handle))
                    self.throttle_mask |= msk
                    self.thr_ok += 1
                except Exception:
                    self.thr_fail += 1
                self._stop.wait(self.period)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self, n_tokens: int) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.t1 = time.perf_counter()
        dur = max(self.t1 - self.t0, 1e-6)
        if self._nvml_ok and self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
        if not self._nvml_ok or not self.power_w:
            return {
                "nvml_available": False,
                "energy_power_status": "UNAVAILABLE_NO_NVML",
                "energy_disclaimer": ENERGY_DISCLAIMER,
                "duration_s": round(dur, 4),
                "tokens": int(n_tokens),
                "nvml_avg_power_w": None,
                "energy_j_per_tok": None,
                "energy_tok_per_j": None,
                "energy_wh_run": None,
            }
        avg_w = sum(self.power_w) / float(len(self.power_w))
        e_j = avg_w * dur
        tok = max(int(n_tokens), 1)
        unknown_bits = self.throttle_mask & (~0x1FF)
        return {
            "nvml_available": True,
            "energy_power_status": "UNCONTROLLED_CLOUD_BOARD_ONLY_NOT_CLAIMED",
            "energy_disclaimer": ENERGY_DISCLAIMER,
            "duration_s": round(dur, 4),
            "tokens": int(n_tokens),
            "nvml_samples": len(self.power_w),
            "nvml_hz": round(len(self.power_w) / dur, 2),
            "nvml_avg_power_w": round(avg_w, 4),
            "energy_j_total": round(e_j, 4),
            "energy_j_per_tok": round(e_j / float(tok), 4),
            "energy_tok_per_j": round(float(tok) / max(e_j, 1e-9), 6),
            "energy_wh_run": round(e_j / 3600.0, 6),
            "gpu_temp_c": round(max(self.temps_c), 2) if self.temps_c else None,
            "temp_mean_c": round(sum(self.temps_c) / float(len(self.temps_c)), 2) if self.temps_c else None,
            "throttle_mask_hex": f"0x{self.throttle_mask:016x}",
            "unknown_bits": int(unknown_bits),
            "thr_ok_cnt": int(self.thr_ok),
            "thr_fail_cnt": int(self.thr_fail),
        }


# ---------------------------------------------------------------------------
# 8. Data Split Loaders, Prompt Builders & Evaluators
# ---------------------------------------------------------------------------

def load_disjoint_numina_lean_splits(
    parquet_path: Path,
    tokenizer: Any,
    *,
    seq_len: int = 512,
    eval_chunks_n: int = 32,
    val_chunks_n: int = 16,
    cal_chunks_n: int = 96,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(str(parquet_path), columns=["uuid", "formal_ground_truth", "ground_truth_type"])
    uuids_col = tbl["uuid"].to_pylist()
    gts_col = tbl["formal_ground_truth"].to_pylist()
    types_col = tbl["ground_truth_type"].to_pylist()

    need_eval_toks = eval_chunks_n * (seq_len + 1)
    need_val_toks = val_chunks_n * (seq_len + 1)
    need_cal_toks = cal_chunks_n * (seq_len + 1)

    seen_hashes: set[str] = set()
    eval_ids: list[int] = []
    val_ids: list[int] = []
    cal_ids: list[int] = []
    eval_uuids: set[str] = set()
    val_uuids: set[str] = set()
    cal_uuids: set[str] = set()

    stage = "eval"
    for uid, gt, gtype in zip(uuids_col, gts_col, types_col):
        if gtype != "complete" or not isinstance(gt, str):
            continue
        text = gt.strip()
        if len(text) < 120 or "theorem " not in text or ":= by" not in text:
            continue
        low = text.lower()
        if "sorry" in low or "admit" in low:
            continue
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        u_str = str(uid)
        toks = tokenizer.encode(text + "\n").ids
        if len(toks) < 32:
            continue
        if stage == "eval":
            eval_ids.extend(toks)
            eval_uuids.add(u_str)
            if len(eval_ids) >= need_eval_toks:
                stage = "val"
        elif stage == "val":
            val_ids.extend(toks)
            val_uuids.add(u_str)
            if len(val_ids) >= need_val_toks:
                stage = "cal"
        else:
            cal_ids.extend(toks)
            cal_uuids.add(u_str)
            if len(cal_ids) >= need_cal_toks:
                break

    require(len(eval_uuids & val_uuids) == 0, "SPLIT_OVERLAP", "eval/val overlap")
    require(len(eval_uuids & cal_uuids) == 0, "SPLIT_OVERLAP", "eval/cal overlap")
    require(len(val_uuids & cal_uuids) == 0, "SPLIT_OVERLAP", "val/cal overlap")

    def _chunk(ids: list[int], n: int) -> list[list[int]]:
        stride = seq_len + 1
        out = [ids[i * stride : (i + 1) * stride] for i in range(min(n, len(ids) // stride))]
        require(len(out) == n, "SHORT_SPLIT", f"needed {n} chunks, got {len(out)}")
        return out

    return {
        "eval_chunks": _chunk(eval_ids, eval_chunks_n),
        "val_chunks": _chunk(val_ids, val_chunks_n),
        "cal_chunks": _chunk(cal_ids, cal_chunks_n),
        "provenance": {
            "dataset": "project-numina/NuminaMath-LEAN",
            "license": "Apache-2.0",
            "seq_len": seq_len,
            "eval_rows": len(eval_uuids),
            "val_rows": len(val_uuids),
            "cal_rows": len(cal_uuids),
            "eval_tokens": eval_chunks_n * seq_len,
            "val_tokens": val_chunks_n * seq_len,
            "cal_tokens": cal_chunks_n * seq_len,
            "overlap_uuids": 0,
        },
    }


def load_pure_init_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def build_pure_init_token_chunks(
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    seq_len: int = 512,
    max_chunks: int | None = None,
) -> list[list[int]]:
    """Pack Pure-Init verified proofs into contiguous (seq_len + 1) token chunks."""
    ids: list[int] = []
    for rec in records:
        ctx = str(rec.get("context_trimmed", "")).strip()
        sig = str(rec["statement_signature"]).strip()
        body = str(rec["proof_body"]).rstrip()
        txt = f"{ctx}\n\n{sig} := by\n{body}\n" if ctx else f"{sig} := by\n{body}\n"
        ids.extend(tokenizer.encode(txt).ids)
    stride = seq_len + 1
    n_avail = len(ids) // stride
    if max_chunks is not None:
        n_avail = min(n_avail, max_chunks)
    require(n_avail >= 1, "EMPTY_CHUNKS", f"not enough tokens ({len(ids)}) for seq_len={seq_len}")
    return [ids[i * stride : (i + 1) * stride] for i in range(n_avail)]


def format_lean_prompt_p6(theorem_stmt: str) -> str:
    return (
        "<|im_start|>user\n"
        "Complete the following Lean 4 theorem proof using only core Init "
        "(no Mathlib import, no sorry, no axiom). Output only the Lean 4 code block.\n"
        f"```lean4\n{theorem_stmt}\n  sorry\n```<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )


def format_pure_init_completed_theorem(sig: str, body: str) -> str:
    """Join statement_signature and proof_body cleanly without duplicating ':= by'."""
    s = str(sig).strip()
    b = str(body).strip()
    if b.startswith(":="):
        return f"{s} {b}"
    return f"{s}\n{b}"


def format_pure_init_eval_prompt_with_ctx(ctx: str, sig: str) -> str:
    ctx_s = str(ctx).strip()
    sig_s = str(sig).strip()
    formal_code = f"{ctx_s}\n\n{sig_s} := by\n  sorry" if ctx_s else f"{sig_s} := by\n  sorry"
    user_msg = (
        "Complete the following Pure-Init Lean 4.36.0 theorem.\n"
        "STRICT RULES:\n"
        "- Pure Lean 4.36.0 `Init` ONLY. Do NOT use `import Mathlib`, `import Aesop`, "
        "`ring`, `linarith`, `nlinarith`, `norm_num`, `positivity`, `aesop`, `Classical`, "
        "`sorry`, `admit`, `axiom`, or `native_decide`.\n"
        "- Allowed core tactics: `rfl`, `simp`, `rw`, `exact`, `apply`, `intro`, `cases`, "
        "`induction`, `omega`, `decide`, `calc`, `have`, `constructor`, `rcases`, `refine`, "
        "`by_cases`, `unfold`, `change`, `congrArg`, `nomatch`, and any lemmas already defined above.\n"
        "- Output a single ```lean4 ... ``` block containing ONLY the completed theorem "
        "with the exact statement signature unchanged.\n\n"
        f"```lean4\n{formal_code}\n```"
    )
    return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"


def format_pure_init_eval_prompt(rec: Mapping[str, Any]) -> str:
    return format_pure_init_eval_prompt_with_ctx(
        str(rec.get("context_trimmed", "")).strip(),
        str(rec["statement_signature"]).strip(),
    )


def validate_loss_mask_batch(
    chunks: Sequence[Sequence[int]],
    masks: Sequence[Sequence[int]],
    *,
    label: str = "batch",
) -> dict[str, Any]:
    """Fail-closed validation of per-token assistant/proof loss masks."""
    require(len(chunks) >= 1, "EMPTY_MASK_BATCH", f"{label}: empty chunks")
    require(len(chunks) == len(masks), "MASK_LEN_MISMATCH", f"{label}: {len(chunks)} chunks != {len(masks)} masks")
    total_tokens = 0
    masked_tokens = 0
    per_chunk_counts: list[int] = []
    for idx, (ch, m) in enumerate(zip(chunks, masks)):
        seq_len = len(ch) - 1
        require(seq_len >= 1, "SHORT_CHUNK", f"{label}[{idx}]: chunk len {len(ch)} < 2")
        require(len(m) == seq_len, "MASK_SEQ_MISMATCH", f"{label}[{idx}]: mask len {len(m)} != {seq_len}")
        ones = 0
        for v in m:
            require(v in (0, 1), "BAD_MASK_VAL", f"{label}[{idx}]: non-binary mask value {v!r}")
            ones += int(v)
        require(ones >= 1, "EMPTY_MASK_SPAN", f"{label}[{idx}]: 0 masked tokens")
        total_tokens += seq_len
        masked_tokens += ones
        per_chunk_counts.append(ones)
    return {
        "label": label,
        "num_chunks": len(chunks),
        "total_tokens": total_tokens,
        "masked_tokens": masked_tokens,
        "masked_token_fraction": round(masked_tokens / float(max(total_tokens, 1)), 6),
        "min_masked_tokens": min(per_chunk_counts),
        "max_masked_tokens": max(per_chunk_counts),
        "mean_masked_tokens": round(masked_tokens / float(len(per_chunk_counts)), 2),
    }


def _trim_pure_init_ctx_tail(
    ctx: str,
    sig: str,
    tokenizer: Any,
    max_prompt_toks: int,
) -> str:
    if not ctx:
        return ""
    lines = ctx.splitlines()
    lo, hi = 0, len(lines)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = "\n".join(lines[len(lines) - mid :]).strip() if mid > 0 else ""
        n_tok = len(tokenizer.encode(format_pure_init_eval_prompt_with_ctx(cand, sig)).ids)
        if n_tok <= max_prompt_toks:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def build_pure_init_masked_chat_chunks(
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    seq_len: int = 512,
    eos_token_id: int = 248046,
    max_chunks: int | None = None,
    require_complete_fit: bool = False,
    min_ctx_tokens: int = 0,
    min_ctx_reserve: int = 80,
    min_assistant_tokens: int = 16,
    round_robin_by_module: bool = False,
) -> dict[str, Any]:
    """Build chat-formatted Pure-Init chunks with strict assistant-completion loss masks.

    Every prompt/system/user/context/problem-header token up through
    `<|im_start|>assistant\\n<think>\\n</think>\\n` receives `loss_mask == 0`.
    Only the assistant proof completion (` ```lean4\\n{sig} {proof_body}\\n```<|im_end|>`)
    receives `loss_mask == 1`. Right-padding receives `loss_mask == 0`.
    """
    max_total = seq_len + 1
    banned_asst_markers = (
        "<|im_start|>",
        "STRICT RULES",
        "sorry",
        "\nnamespace ",
        "\nimport ",
        "\ndef ",
        "\nprivate def ",
    )
    candidates: list[dict[str, Any]] = []
    for rec in records:
        sig = str(rec["statement_signature"]).strip()
        body = str(rec["proof_body"]).strip()
        ctx = str(rec.get("context_trimmed", "")).strip()
        completed = format_pure_init_completed_theorem(sig, body)
        asst_str = f"```lean4\n{completed}\n```<|im_end|>"
        asst_ids_full = [int(x) for x in tokenizer.encode(asst_str).ids]
        p0_ids = [int(x) for x in tokenizer.encode(format_pure_init_eval_prompt_with_ctx("", sig)).ids]
        avail_after_p0 = max_total - len(p0_ids)
        if avail_after_p0 < min_assistant_tokens:
            continue

        if len(asst_ids_full) <= avail_after_p0:
            max_prompt_toks = max_total - len(asst_ids_full)
            ctx_used = _trim_pure_init_ctx_tail(ctx, sig, tokenizer, max_prompt_toks)
            p_str = format_pure_init_eval_prompt_with_ctx(ctx_used, sig)
            p_ids = [int(x) for x in tokenizer.encode(p_str).ids]
            a_ids = asst_ids_full
            complete_fit = True
        else:
            if require_complete_fit:
                continue
            ctx_room = max(0, min(min_ctx_reserve, avail_after_p0 - 128))
            ctx_used = _trim_pure_init_ctx_tail(ctx, sig, tokenizer, len(p0_ids) + ctx_room)
            p_str = format_pure_init_eval_prompt_with_ctx(ctx_used, sig)
            p_ids = [int(x) for x in tokenizer.encode(p_str).ids]
            a_ids = asst_ids_full[: max_total - len(p_ids)]
            complete_fit = False

        if len(a_ids) < min_assistant_tokens:
            continue
        ctx_tok_len = len(tokenizer.encode(ctx_used).ids) if ctx_used else 0
        if ctx_tok_len < min_ctx_tokens:
            continue

        # Verify zero cross-boundary BPE merge between prompt and assistant completion
        joint_ids = [int(x) for x in tokenizer.encode(p_str + asst_str).ids]
        require(
            joint_ids[: len(p_ids)] == p_ids and joint_ids[len(p_ids) : len(p_ids) + len(a_ids)] == a_ids,
            "PURE_BPE_BOUNDARY",
            f"BPE merge crossed prompt/assistant boundary on record {rec.get('record_id')}",
        )

        full_ids = p_ids + a_ids
        require(len(full_ids) <= max_total, "PURE_CHUNK_OVERFLOW", f"len={len(full_ids)} > {max_total}")
        pad_n = max_total - len(full_ids)
        chunk = full_ids + [int(eos_token_id)] * pad_n
        mask = [0] * (len(p_ids) - 1) + [1] * len(a_ids) + [0] * pad_n
        require(len(mask) == seq_len, "PURE_MASK_LEN", f"mask len {len(mask)} != {seq_len}")
        masked_tgt = [chunk[j + 1] for j in range(seq_len) if mask[j] == 1]
        require(masked_tgt == a_ids, "PURE_MASK_ALIGN", "masked target tokens != assistant ids")
        require(all(mask[j] == 0 for j in range(len(p_ids) - 1)), "PURE_PROMPT_LEAK", "prompt token had mask=1")
        require(
            all(mask[j] == 0 for j in range(len(p_ids) - 1 + len(a_ids), seq_len)),
            "PURE_PAD_LEAK",
            "pad token had mask=1",
        )
        asst_dec = tokenizer.decode(masked_tgt, skip_special_tokens=False)
        for bad_kw in banned_asst_markers:
            require(bad_kw not in asst_dec, "PURE_ASST_BANNED", f"banned marker {bad_kw!r} in masked assistant span")
        if require_complete_fit:
            require((":=" in asst_dec) or ("\n|" in asst_dec), "PURE_NO_PROOF_BODY", "missing proof body in span")

        candidates.append(
            {
                "record_id": str(rec["record_id"]),
                "module_id": str(rec.get("module_id", "")),
                "chunk": chunk,
                "mask": mask,
                "prompt_len": len(p_ids),
                "assistant_len": len(a_ids),
                "ctx_tokens": ctx_tok_len,
                "complete_fit": complete_fit,
            }
        )

    if round_robin_by_module:
        by_mod: dict[str, list[dict[str, Any]]] = {}
        for item in candidates:
            by_mod.setdefault(item["module_id"], []).append(item)
        ordered: list[dict[str, Any]] = []
        mod_keys = sorted(by_mod.keys())
        pos = 0
        while True:
            added = False
            for mk in mod_keys:
                lst = by_mod[mk]
                if pos < len(lst):
                    ordered.append(lst[pos])
                    added = True
            if not added:
                break
            pos += 1
        selected = ordered[:max_chunks] if max_chunks is not None else ordered
    else:
        selected = candidates[:max_chunks] if max_chunks is not None else candidates

    if max_chunks is not None:
        require(
            len(selected) == max_chunks,
            "SHORT_PURE_MASKED",
            f"needed {max_chunks} Pure-Init masked chunks, got {len(selected)}",
        )
    else:
        require(len(selected) >= 1, "EMPTY_PURE_MASKED", "0 Pure-Init masked chunks built")

    chunks = [x["chunk"] for x in selected]
    masks = [x["mask"] for x in selected]
    stats = validate_loss_mask_batch(chunks, masks, label="pure_init_masked")
    stats["complete_fit_count"] = sum(1 for x in selected if x["complete_fit"])
    stats["unique_modules"] = len({x["module_id"] for x in selected})
    stats["mean_ctx_tokens"] = round(sum(x["ctx_tokens"] for x in selected) / float(len(selected)), 2)
    return {
        "chunks": chunks,
        "masks": masks,
        "record_ids": [x["record_id"] for x in selected],
        "prompt_lens": [x["prompt_len"] for x in selected],
        "assistant_lens": [x["assistant_len"] for x in selected],
        "stats": stats,
    }


def _try_build_numina_masked_chunk(
    text: str,
    tokenizer: Any,
    *,
    seq_len: int = 512,
    eos_token_id: int = 248046,
    max_header_tokens: int = 320,
    min_proof_tokens: int = 32,
) -> tuple[list[int], list[int], int, int] | None:
    """Split a NuminaMath-LEAN theorem strictly at the target theorem's `:= by`.

    All import / comment / auxiliary def / theorem-statement header tokens up through
    `:= by` receive `loss_mask == 0`. Strictly proof tactics after `:= by` receive `loss_mask == 1`.
    """
    matches = list(re.finditer(r"(?:^|\n)theorem\b", text))
    if not matches:
        return None
    idx_thm = matches[-1].start()
    idx_by = text.find(":= by", idx_thm)
    if idx_by == -1:
        return None
    split_pos = idx_by + len(":= by")
    if split_pos < len(text) and text[split_pos] == "\n":
        split_pos += 1
    hdr = text[:split_pos]
    proof = text[split_pos:]
    if not proof.strip():
        return None
    banned_proof_markers = ("\ntheorem ", "\nimport ", "\nnamespace ", "\ndef ", "\nprivate def ")
    if any(kw in proof for kw in banned_proof_markers):
        return None
    low_p = proof.lower()
    if "sorry" in low_p or "admit" in low_p:
        return None

    h_ids = [int(x) for x in tokenizer.encode(hdr).ids]
    p_ids = [int(x) for x in tokenizer.encode(proof).ids]
    if len(h_ids) < 2 or len(h_ids) > max_header_tokens:
        return None
    max_total = seq_len + 1
    p_keep = p_ids[: max_total - len(h_ids)]
    if len(p_keep) < min_proof_tokens:
        return None

    joint_ids = [int(x) for x in tokenizer.encode(hdr + proof).ids]
    if joint_ids[: len(h_ids)] != h_ids or joint_ids[len(h_ids) : len(h_ids) + len(p_keep)] != p_keep:
        return None

    full_ids = h_ids + p_keep
    pad_n = max_total - len(full_ids)
    chunk = full_ids + [int(eos_token_id)] * pad_n
    mask = [0] * (len(h_ids) - 1) + [1] * len(p_keep) + [0] * pad_n
    require(len(mask) == seq_len, "NUMINA_MASK_LEN", f"mask len {len(mask)} != {seq_len}")
    masked_tgt = [chunk[j + 1] for j in range(seq_len) if mask[j] == 1]
    require(masked_tgt == p_keep, "NUMINA_MASK_ALIGN", "masked target tokens != proof ids")
    require(all(mask[j] == 0 for j in range(len(h_ids) - 1)), "NUMINA_HDR_LEAK", "header token had mask=1")
    require(
        all(mask[j] == 0 for j in range(len(h_ids) - 1 + len(p_keep), seq_len)),
        "NUMINA_PAD_LEAK",
        "pad token had mask=1",
    )
    return chunk, mask, len(h_ids), len(p_keep)


def load_disjoint_numina_lean_splits_with_masks(
    parquet_path: Path,
    tokenizer: Any,
    *,
    seq_len: int = 512,
    eos_token_id: int = 248046,
    eval_chunks_n: int = 32,
    val_chunks_n: int = 16,
    cal_chunks_n: int = 96,
    eval_masked_n: int = 32,
    val_masked_n: int = 16,
    cal_masked_n: int = 96,
    max_header_tokens: int = 320,
    min_proof_tokens: int = 32,
) -> dict[str, Any]:
    """Load exact-parity full splits AND strictly UUID-disjoint proof-masked NuminaMath-LEAN splits."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(str(parquet_path), columns=["uuid", "formal_ground_truth", "ground_truth_type"])
    uuids_col = tbl["uuid"].to_pylist()
    gts_col = tbl["formal_ground_truth"].to_pylist()
    types_col = tbl["ground_truth_type"].to_pylist()

    need_eval_toks = eval_chunks_n * (seq_len + 1)
    need_val_toks = val_chunks_n * (seq_len + 1)
    need_cal_toks = cal_chunks_n * (seq_len + 1)

    seen_hashes: set[str] = set()
    eval_ids: list[int] = []
    val_ids: list[int] = []
    cal_ids: list[int] = []
    eval_uuids: set[str] = set()
    val_uuids: set[str] = set()
    cal_uuids: set[str] = set()

    eval_m_chunks: list[list[int]] = []
    eval_m_masks: list[list[int]] = []
    val_m_chunks: list[list[int]] = []
    val_m_masks: list[list[int]] = []
    cal_m_chunks: list[list[int]] = []
    cal_m_masks: list[list[int]] = []

    stage = "eval_full"
    for uid, gt, gtype in zip(uuids_col, gts_col, types_col):
        if gtype != "complete" or not isinstance(gt, str):
            continue
        text = gt.strip()
        if len(text) < 120 or "theorem " not in text or ":= by" not in text:
            continue
        low = text.lower()
        if "sorry" in low or "admit" in low:
            continue
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        u_str = str(uid)
        toks = tokenizer.encode(text + "\n").ids
        if len(toks) < 32:
            continue

        if stage == "eval_full":
            eval_ids.extend(toks)
            eval_uuids.add(u_str)
            if len(eval_m_chunks) < eval_masked_n:
                mc = _try_build_numina_masked_chunk(
                    text, tokenizer, seq_len=seq_len, eos_token_id=eos_token_id,
                    max_header_tokens=max_header_tokens, min_proof_tokens=min_proof_tokens,
                )
                if mc is not None:
                    eval_m_chunks.append(mc[0])
                    eval_m_masks.append(mc[1])
            if len(eval_ids) >= need_eval_toks:
                stage = "val_full"
        elif stage == "val_full":
            val_ids.extend(toks)
            val_uuids.add(u_str)
            if len(val_m_chunks) < val_masked_n:
                mc = _try_build_numina_masked_chunk(
                    text, tokenizer, seq_len=seq_len, eos_token_id=eos_token_id,
                    max_header_tokens=max_header_tokens, min_proof_tokens=min_proof_tokens,
                )
                if mc is not None:
                    val_m_chunks.append(mc[0])
                    val_m_masks.append(mc[1])
            if len(val_ids) >= need_val_toks:
                stage = "cal_full"
        elif stage == "cal_full":
            cal_ids.extend(toks)
            cal_uuids.add(u_str)
            if len(cal_m_chunks) < cal_masked_n:
                mc = _try_build_numina_masked_chunk(
                    text, tokenizer, seq_len=seq_len, eos_token_id=eos_token_id,
                    max_header_tokens=max_header_tokens, min_proof_tokens=min_proof_tokens,
                )
                if mc is not None:
                    cal_m_chunks.append(mc[0])
                    cal_m_masks.append(mc[1])
            if len(cal_ids) >= need_cal_toks:
                stage = "topup_masked"
        else:
            # Top up masked splits strictly with fresh disjoint UUIDs (never reusing any prior UUID)
            if u_str in eval_uuids or u_str in val_uuids or u_str in cal_uuids:
                continue
            mc = _try_build_numina_masked_chunk(
                text, tokenizer, seq_len=seq_len, eos_token_id=eos_token_id,
                max_header_tokens=max_header_tokens, min_proof_tokens=min_proof_tokens,
            )
            if mc is None:
                continue
            if len(eval_m_chunks) < eval_masked_n:
                eval_m_chunks.append(mc[0])
                eval_m_masks.append(mc[1])
                eval_uuids.add(u_str)
            elif len(val_m_chunks) < val_masked_n:
                val_m_chunks.append(mc[0])
                val_m_masks.append(mc[1])
                val_uuids.add(u_str)
            elif len(cal_m_chunks) < cal_masked_n:
                cal_m_chunks.append(mc[0])
                cal_m_masks.append(mc[1])
                cal_uuids.add(u_str)
            if (
                len(eval_m_chunks) >= eval_masked_n
                and len(val_m_chunks) >= val_masked_n
                and len(cal_m_chunks) >= cal_masked_n
            ):
                break

    require(len(eval_uuids & val_uuids) == 0, "SPLIT_OVERLAP", "eval/val overlap")
    require(len(eval_uuids & cal_uuids) == 0, "SPLIT_OVERLAP", "eval/cal overlap")
    require(len(val_uuids & cal_uuids) == 0, "SPLIT_OVERLAP", "val/cal overlap")

    def _chunk(ids: list[int], n: int) -> list[list[int]]:
        stride = seq_len + 1
        out = [ids[i * stride : (i + 1) * stride] for i in range(min(n, len(ids) // stride))]
        require(len(out) == n, "SHORT_SPLIT", f"needed {n} chunks, got {len(out)}")
        return out

    require(len(eval_m_chunks) == eval_masked_n, "SHORT_EVAL_MASKED", f"got {len(eval_m_chunks)}/{eval_masked_n}")
    require(len(val_m_chunks) == val_masked_n, "SHORT_VAL_MASKED", f"got {len(val_m_chunks)}/{val_masked_n}")
    require(len(cal_m_chunks) == cal_masked_n, "SHORT_CAL_MASKED", f"got {len(cal_m_chunks)}/{cal_masked_n}")

    eval_m_stats = validate_loss_mask_batch(eval_m_chunks, eval_m_masks, label="numina_eval_masked")
    val_m_stats = validate_loss_mask_batch(val_m_chunks, val_m_masks, label="numina_val_masked")
    cal_m_stats = validate_loss_mask_batch(cal_m_chunks, cal_m_masks, label="numina_cal_masked")

    return {
        "eval_chunks": _chunk(eval_ids, eval_chunks_n),
        "val_chunks": _chunk(val_ids, val_chunks_n),
        "cal_chunks": _chunk(cal_ids, cal_chunks_n),
        "eval_masked_chunks": eval_m_chunks,
        "eval_masked_masks": eval_m_masks,
        "val_masked_chunks": val_m_chunks,
        "val_masked_masks": val_m_masks,
        "cal_masked_chunks": cal_m_chunks,
        "cal_masked_masks": cal_m_masks,
        "masked_stats": {
            "eval_masked": eval_m_stats,
            "val_masked": val_m_stats,
            "cal_masked": cal_m_stats,
        },
        "provenance": {
            "dataset": "project-numina/NuminaMath-LEAN",
            "license": "Apache-2.0",
            "seq_len": seq_len,
            "eval_rows": len(eval_uuids),
            "val_rows": len(val_uuids),
            "cal_rows": len(cal_uuids),
            "eval_tokens": eval_chunks_n * seq_len,
            "val_tokens": val_chunks_n * seq_len,
            "cal_tokens": cal_chunks_n * seq_len,
            "eval_masked_chunks": eval_masked_n,
            "val_masked_chunks": val_masked_n,
            "cal_masked_chunks": cal_masked_n,
            "overlap_uuids": 0,
        },
    }


def get_protected_stop_ids(tokenizer: Any, stop_ids: Sequence[int] = (248046, 248044)) -> tuple[int, ...]:
    prot = set(int(x) for x in stop_ids)
    for snippet in ("```", "\n```", "```\n"):
        for tid in tokenizer.encode(snippet).ids:
            prot.add(int(tid))
    return tuple(sorted(prot))


def eval_nll_and_top64(
    model: Qwen35TextModel,
    chunks: Sequence[Sequence[int]],
    teacher_top64: Sequence[tuple[Any, Any]] | None = None,
    *,
    masks: Sequence[Sequence[int]] | None = None,
    capture_top64: bool = False,
    batch_size: int = 8,
) -> tuple[dict[str, Any], list[tuple[Any, Any]]]:
    import torch
    import torch.nn.functional as F

    if masks is not None:
        validate_loss_mask_batch(chunks, masks, label="eval_nll_and_top64")

    tot_nll = 0.0
    tot_kl = 0.0
    tot_tok = 0
    tot_all_tok = 0
    captured: list[tuple[Any, Any]] = []
    n_chunks = len(chunks)
    bs = max(1, int(batch_size))

    with torch.no_grad():
        ci = 0
        while ci < n_chunks:
            ch0_len = len(chunks[ci])
            end = min(ci + bs, n_chunks)
            while end > ci + 1 and any(len(chunks[k]) != ch0_len for k in range(ci, end)):
                end -= 1
            batch_chunks = chunks[ci:end]
            inp = torch.tensor([c[:-1] for c in batch_chunks], dtype=torch.int64, device=model.device)
            tgt = torch.tensor([c[1:] for c in batch_chunks], dtype=torch.int64, device=model.device)
            logits_b = model.forward(inp, caches=None)  # (B, L, V)
            for bi in range(end - ci):
                logits = logits_b[bi].float()
                log_p = F.log_softmax(logits, dim=-1)
                idx_global = ci + bi
                n_all_i = int(tgt[bi].numel())
                tot_all_tok += n_all_i

                if masks is not None:
                    m_t = torch.tensor(masks[idx_global], dtype=torch.float32, device=model.device)
                    nll_tok = F.nll_loss(log_p, tgt[bi], reduction="none")
                    tot_nll += float((nll_tok * m_t).sum().item())
                    tot_tok += int(round(float(m_t.sum().item())))
                else:
                    m_t = None
                    nll = float(F.nll_loss(log_p, tgt[bi], reduction="sum").item())
                    tot_nll += nll
                    tot_tok += n_all_i

                if capture_top64:
                    tv, ti = torch.topk(log_p, k=64, dim=-1)
                    captured.append((ti.to(device="cpu", dtype=torch.int32), tv.to(device="cpu", dtype=torch.float16)))

                if teacher_top64 is not None:
                    ti_c, tv_c = teacher_top64[idx_global]
                    ti_d = ti_c.to(device=model.device, dtype=torch.int64)
                    t_lp = tv_c.to(device=model.device, dtype=torch.float32)
                    t_p = torch.softmax(t_lp, dim=-1)
                    s_lp = F.log_softmax(log_p.gather(-1, ti_d), dim=-1)
                    kl_tok = (t_p * (torch.log(t_p.clamp_min(1e-12)) - s_lp)).sum(dim=-1)
                    if m_t is not None:
                        tot_kl += float((kl_tok * m_t).sum().item())
                    else:
                        tot_kl += float(kl_tok.sum().item())
            ci = end

    mean_nll = tot_nll / float(max(tot_tok, 1))
    res: dict[str, Any] = {
        "nll": round(mean_nll, 6),
        "ppl": round(math.exp(min(mean_nll, 30.0)), 4),
        "tokens": tot_tok,
    }
    if masks is not None:
        res["total_tokens"] = tot_all_tok
        res["masked_token_fraction"] = round(tot_tok / float(max(tot_all_tok, 1)), 6)
        res["masked"] = True
    if teacher_top64 is not None:
        res["top64_kl_div"] = round(tot_kl / float(max(tot_tok, 1)), 6)
    return res, captured


def run_p6_prompts(
    model: Qwen35TextModel,
    tokenizer: Any,
    *,
    max_new_tokens: int = 128,
    stop_ids: Sequence[int] = (248046, 248044),
    schmitt_cfg: SchmittConfig | None = None,
) -> list[dict[str, Any]]:
    prot_ids = get_protected_stop_ids(tokenizer, stop_ids)
    all_pids = [tokenizer.encode(format_lean_prompt_p6(item["theorem"])).ids for item in PURE_INIT_LEAN_PROMPTS]
    seeds = [1000 + i for i in range(len(PURE_INIT_LEAN_PROMPTS))]
    t0 = time.perf_counter()
    gens, telems = model.generate_batch(
        all_pids,
        max_new_tokens=max_new_tokens,
        stop_ids=stop_ids,
        temperature=0.0,
        top_p=1.0,
        seeds=seeds,
        schmitt_cfg=schmitt_cfg,
        protected_ids=prot_ids,
    )
    dt = max(time.perf_counter() - t0, 1e-6)
    tot_gen = sum(len(g) for g in gens)
    outs: list[dict[str, Any]] = []
    for item, pids, gen_ids, telem in zip(PURE_INIT_LEAN_PROMPTS, all_pids, gens, telems):
        outs.append(
            {
                "id": item["id"],
                "theorem": item["theorem"],
                "prompt_tokens": len(pids),
                "gen_tokens": len(gen_ids),
                "tok_s": round(tot_gen / dt, 2),
                "output_text": tokenizer.decode(gen_ids, skip_special_tokens=True),
                "schmitt": telem,
            }
        )
    return outs


def run_eval_80_arm(
    model: Qwen35TextModel,
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    arm_name: str,
    out_jsonl: Path,
    k_eval: int = 4,
    max_new_tokens: int = 384,
    eval_bs: int = 16,
    base_seed: int = 42,
    temperature: float = 0.6,
    top_p: float = 0.95,
    stop_ids: Sequence[int] = (248046, 248044),
    schmitt_cfg: SchmittConfig | None = None,
) -> dict[str, Any]:
    """Generate k=4 (sample 0 greedy + samples 1..3 stochastic) over test_eval_80 with NVML 10Hz."""
    import torch

    prot_ids = get_protected_stop_ids(tokenizer, stop_ids)
    encoded: list[tuple[int, Mapping[str, Any], list[int]]] = []
    for idx, rec in enumerate(records):
        pids = tokenizer.encode(format_pure_init_eval_prompt(rec)).ids
        encoded.append((idx, rec, pids))
    # Sort by prompt length to minimize left-padding overhead
    encoded_sorted = sorted(encoded, key=lambda x: len(x[2]))

    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    nvml = NVMLPowerMonitor(device_index=0, poll_hz=10.0)
    t0 = time.perf_counter()
    nvml.start()

    rows_out: list[dict[str, Any]] = []
    total_gen_tokens = 0
    total_latches = 0
    total_interventions = 0
    n_candidates_intervened = 0

    for sample_idx in range(k_eval):
        temp_s = 0.0 if sample_idx == 0 else float(temperature)
        top_p_s = 1.0 if sample_idx == 0 else float(top_p)
        n_batches = (len(encoded_sorted) + eval_bs - 1) // eval_bs
        for b_num, b0 in enumerate(range(0, len(encoded_sorted), eval_bs), start=1):
            t_b = time.perf_counter()
            batch = encoded_sorted[b0 : b0 + eval_bs]
            p_lists = [x[2] for x in batch]
            seeds = [(base_seed * 1000003 + x[0] * 97 + sample_idx * 17) & 0x7FFFFFFF for x in batch]
            gens, telems = model.generate_batch(
                p_lists,
                max_new_tokens=max_new_tokens,
                stop_ids=stop_ids,
                temperature=temp_s,
                top_p=top_p_s,
                seeds=seeds,
                schmitt_cfg=schmitt_cfg,
                protected_ids=prot_ids,
            )
            b_toks = sum(len(g) for g in gens)
            b_dt = max(time.perf_counter() - t_b, 1e-6)
            pk_str = ""
            if model.device.type == "cuda":
                pk_gib = torch.cuda.max_memory_allocated(model.device) / float(GIB)
                pk_str = f", peak_vram={pk_gib:.2f}GiB"
            log(
                f"  [{arm_name}] s{sample_idx + 1}/{k_eval} b{b_num}/{n_batches} "
                f"(bs={len(batch)}, toks={b_toks}, dt={b_dt:.1f}s, {b_toks / b_dt:.1f} tok/s{pk_str})"
            )
            for (orig_idx, rec, pids), g_ids, tel in zip(batch, gens, telems):
                total_gen_tokens += len(g_ids)
                total_latches += int(tel["n_latches"])
                total_interventions += int(tel["n_interventions"])
                if int(tel["n_interventions"]) > 0:
                    n_candidates_intervened += 1
                stop_set_eval = set(int(x) for x in stop_ids)
                is_trunc = bool(len(g_ids) >= int(max_new_tokens) and (len(g_ids) == 0 or int(g_ids[-1]) not in stop_set_eval))
                rows_out.append(
                    {
                        "arm": arm_name,
                        "record_id": str(rec["record_id"]),
                        "record_idx": int(orig_idx),
                        "module_id": str(rec.get("module_id", "")),
                        "theorem_name": str(rec["theorem_name"]),
                        "sample_index": int(sample_idx),
                        "sample_idx": int(sample_idx),
                        "greedy": bool(sample_idx == 0),
                        "temperature": temp_s,
                        "top_p": top_p_s,
                        "seed": int((base_seed * 1000003 + orig_idx * 97 + sample_idx * 17) & 0x7FFFFFFF),
                        "n_prompt_tokens": len(pids),
                        "prompt_tokens": len(pids),
                        "n_gen_tokens": len(g_ids),
                        "gen_tokens": len(g_ids),
                        "truncated": is_trunc,
                        "raw_text": tokenizer.decode(g_ids, skip_special_tokens=True),
                        "schmitt": tel,
                    }
                )
        log(
            f"  [{arm_name}] sample {sample_idx + 1}/{k_eval} done "
            f"(gen_toks={total_gen_tokens}, elapsed={time.perf_counter() - t0:.1f}s, "
            f"schmitt_interventions={total_interventions})"
        )

    nvml_rep = nvml.stop(total_gen_tokens)
    wall_s = max(time.perf_counter() - t0, 1e-6)
    rows_out.sort(key=lambda r: (r["record_idx"], r["sample_idx"]))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(out_jsonl.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out_jsonl)

    peak_vram_gib = (
        round(torch.cuda.max_memory_allocated(model.device) / float(GIB), 3)
        if model.device.type == "cuda"
        else 0.0
    )
    return {
        "arm": arm_name,
        "candidates_file": out_jsonl.name,
        "candidates_sha256": sha256_file(out_jsonl),
        "num_candidates": len(rows_out),
        "total_gen_tokens": total_gen_tokens,
        "wall_seconds": round(wall_s, 2),
        "throughput_tok_s": round(total_gen_tokens / wall_s, 2),
        "peak_vram_gib": peak_vram_gib,
        "schmitt_summary": {
            "enabled": bool(schmitt_cfg is not None and schmitt_cfg.enabled),
            "config": asdict(schmitt_cfg) if schmitt_cfg is not None else None,
            "total_latches": total_latches,
            "total_interventions": total_interventions,
            "candidates_intervened": n_candidates_intervened,
        },
        "nvml": nvml_rep,
    }


# ---------------------------------------------------------------------------
# 9. Self-Contained CPU Selftest (Zero GPU, <100 MiB RAM, Fail-Closed)
# ---------------------------------------------------------------------------

def run_core_cpu_selftest() -> None:
    import tempfile
    import torch

    torch.manual_seed(1234)
    # 1. Exact .slqw v4 pack -> unpack round-trip across ALL 4 codecs
    shapes_codecs = [
        ((16, 128), CODEC_D4_SHIFT256_H64, "d4"),
        ((16, 128), CODEC_E8_H64, "e8"),
        ((16, 64), CODEC_MXFP8_G32, "mxfp8"),
        ((32,), CODEC_FP32_RAW, "fp32"),
    ]
    for shp, cid, tag in shapes_codecs:
        w = torch.randn(shp, dtype=torch.float32) * 0.15
        raw, dq_pack, sqnr, max_rt = pack_tensor_torch(w, cid, return_dq=True)
        require(max_rt == 0.0, "RT_ERR", f"{tag} max_rt={max_rt}")
        dq_unpack = unpack_tensor_torch(
            raw, shp, cid, device="cpu", out_dtype=(torch.float32 if cid == CODEC_FP32_RAW else torch.bfloat16)
        )
        max_diff = float((dq_pack.float() - dq_unpack.float()).abs().max().item())
        require(max_diff == 0.0, "UNPACK_MISMATCH", f"{tag} pack vs unpack diff={max_diff}")

    # 2. Exact H64-basis PC-WSC+DRQ algebra & strict improvement over RTN on ill-conditioned SPD H
    m, k = 32, 128
    w = torch.randn((m, k), dtype=torch.float32) * 0.2
    a_fac = torch.randn((k, k), dtype=torch.float64)
    eig_scale = torch.logspace(-2.0, 2.0, k, dtype=torch.float64)
    q_orth, _ = torch.linalg.qr(a_fac)
    h_ill = (q_orth * eig_scale.unsqueeze(0)) @ q_orth.t()
    h_rot = rotate_hessian_h64(h_ill)
    u64, h_a, _ = build_pcwsc_upper_chol(h_rot, pcwsc_a=0.15)
    # Verify U^T U == H_a^{-1}
    u_check = float(((u64.t() @ u64) @ h_a - torch.eye(k, dtype=torch.float64)).abs().max().item())
    require(u_check < 1e-8, "CHOL_IDENTITY", f"||U^T U H_a - I||={u_check}")

    # Compare RTN vs PC-WSC (drq_rounds=0) on exact H_a-weighted error!
    _, dq_rtn, _, _ = pack_tensor_torch(w, CODEC_D4_SHIFT256_H64, return_dq=True)
    raw_d4, dq_pcwsc, _, rt_d4, st_d4 = pack_d4_shift256_pcwsc_drq(w, h_ill, pcwsc_a=0.15, drq_rounds=0)
    require(rt_d4 == 0.0, "D4_PCWSC_RT", f"rt={rt_d4}")
    dq_d4_unp = unpack_tensor_torch(raw_d4, (m, k), CODEC_D4_SHIFT256_H64, device="cpu", out_dtype=torch.bfloat16)
    require(float((dq_pcwsc.float() - dq_d4_unp.float()).abs().max().item()) == 0.0, "D4_UNP", "D4 PCWSC unpack mismatch")

    # Verify exact Schur-complement identity: schur_err == tr((Q - W_rot) H_a (Q - W_rot)^T)
    schur_rel = abs(st_d4["schur_err"] - st_d4["l_cal_before_drq"]) / max(st_d4["l_cal_before_drq"], 1e-9)
    require(schur_rel < 1e-4, "SCHUR_ID", f"Schur distortion mismatch rel={schur_rel}")

    h_a_orig = h_ill + 0.15 * float(torch.diagonal(h_ill).mean().item()) * torch.eye(k, dtype=torch.float64)
    e_rtn = (dq_rtn.to(torch.float64) - w.to(torch.float64))
    e_pc = (dq_pcwsc.to(torch.float64) - w.to(torch.float64))
    l_rtn = float((e_rtn * (e_rtn @ h_a_orig)).sum().item())
    l_pc = float((e_pc * (e_pc @ h_a_orig)).sum().item())
    require(l_pc < l_rtn * 0.90, "PCWSC_D4_GAIN", f"expected PC-WSC < 0.9*RTN, got {l_pc:.4f} vs {l_rtn:.4f}")

    # Test with DRQ enabled (monotonicity check)
    raw_drq, dq_drq, _, rt_drq, st_drq = pack_d4_shift256_pcwsc_drq(w, h_ill, pcwsc_a=0.15, drq_rounds=2, drq_alpha=0.30)
    require(rt_drq == 0.0, "DRQ_RT", "DRQ rt != 0")
    require(st_drq["l_cal_after_drq"] <= 1.0301 * st_drq["l_cal_before_drq"], "DRQ_CAL_CAP", "DRQ exceeded 3% cal cap")
    obj_b = st_drq["l_cal_before_drq"] + 0.30 * st_drq["rayleigh_before_drq"]
    obj_a = st_drq["l_cal_after_drq"] + 0.30 * st_drq["rayleigh_after_drq"]
    require(obj_a <= obj_b + 1e-5, "DRQ_MONO", f"DRQ obj increased {obj_a} > {obj_b}")

    # E8 PC-WSC test
    _, dq_e8_rtn, _, _ = pack_tensor_torch(w, CODEC_E8_H64, return_dq=True)
    raw_e8, dq_e8_pc, _, rt_e8, _ = pack_e8_h64_pcwsc(w, h_ill, pcwsc_a=0.15)
    require(rt_e8 == 0.0, "E8_PCWSC_RT", f"E8 rt={rt_e8}")
    dq_e8_unp = unpack_tensor_torch(raw_e8, (m, k), CODEC_E8_H64, device="cpu", out_dtype=torch.bfloat16)
    require(float((dq_e8_pc.float() - dq_e8_unp.float()).abs().max().item()) == 0.0, "E8_UNP", "E8 PCWSC unpack mismatch")
    e_e8_rtn = dq_e8_rtn.to(torch.float64) - w.to(torch.float64)
    e_e8_pc = dq_e8_pc.to(torch.float64) - w.to(torch.float64)
    l_e8_rtn = float((e_e8_rtn * (e_e8_rtn @ h_a_orig)).sum().item())
    l_e8_pc = float((e_e8_pc * (e_e8_pc @ h_a_orig)).sum().item())
    require(l_e8_pc < l_e8_rtn * 0.90, "PCWSC_E8_GAIN", f"expected E8 PC-WSC < 0.9*RTN, got {l_e8_pc:.4f} vs {l_e8_rtn:.4f}")

    # 3. SchmittProofLoopStabilizer exact unit tests (identity, hysteresis, protected tokens)
    scfg = SchmittConfig()
    stab = SchmittProofLoopStabilizer(scfg, protected_ids=(999,))
    # Non-repeating healthy tokens -> never latches, bit-exact logits identity
    for tid in range(1, 50):
        require(not stab.observe(tid), "SCHMITT_FP", f"false latch at {tid}")
    logits = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    logits_orig = logits.clone()
    require(not stab.apply_logits_inplace(logits), "SCHMITT_NOOP", "applied when unlatched")
    require(torch.equal(logits, logits_orig), "SCHMITT_ID", "modified logits when unlatched")
    # Repeating 12-token cycle -> latches after 4 loop steps past full repeat, suppresses exact loop token
    cyc = list(range(100, 112))
    stab2 = SchmittProofLoopStabilizer(scfg, protected_ids=(100,))
    for tok in cyc + cyc + cyc:
        stab2.observe(tok)
    require(stab2.latched and stab2.n_latches == 1, "SCHMITT_LATCH", "failed to latch on 12-token 3x cycle")
    # Hysteresis persistence: 3 novel tokens keep latch True (pressure decays 32->31->30->29 >= 4)
    stab3 = SchmittProofLoopStabilizer(SchmittConfig(theta_low=4, theta_high=8, v_max=8), protected_ids=(999,))
    for tok in cyc + cyc + cyc[:4]:
        stab3.observe(tok)
    require(stab3.latched and stab3.pressure == 8, "SCHMITT_HYST_INIT", f"p={stab3.pressure}")
    for nov in (501, 502, 503, 504):
        stab3.observe(nov)
    require(stab3.latched and stab3.pressure == 4, "SCHMITT_HYST_HOLD", f"dropped too early p={stab3.pressure}")
    stab3.observe(505)
    require((not stab3.latched) and stab3.pressure == 3, "SCHMITT_HYST_RELEASE", "failed to release below theta_low")
    # Protected token 100 never suppressed
    require(100 not in stab2.get_banned_tokens(), "SCHMITT_PROT", "protected token banned")
    # Fail-closed max_banned >= 1 guard verification
    for bad_mb in (0, -1):
        rejected = False
        try:
            SchmittConfig(max_banned=bad_mb).validate()
        except RuntimeError as exc:
            rejected = "BAD_SCHMITT_MAX_BANNED" in str(exc)
        require(rejected, "SCHMITT_MAX_BANNED_GUARD", f"max_banned={bad_mb} was not rejected")

    # 4. Tiny Qwen3.5 synthetic model: bs=1 vs left-padded bs=3 parity (both GDN + full_attn) + .slqw v4 round-trip
    arch = GoedelArch(
        num_layers=2,
        hidden_size=64,
        intermediate_size=128,
        vocab_size=128,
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
    sd: dict[str, Any] = {
        "model.language_model.embed_tokens.weight": torch.randn(128, 64) * 0.1,
        "model.language_model.norm.weight": torch.randn(64) * 0.05,
        "lm_head.weight": torch.randn(128, 64) * 0.1,
        # Layer 0: linear_attention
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
        # Layer 1: full_attention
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
    model = Qwen35TextModel(arch, sd, device="cpu")
    prompts = [[2, 5, 9], [3, 7, 11, 13, 17, 19], [4, 8, 12, 16]]
    seeds = [101, 202, 303]
    # Test both greedy (T=0) and stochastic (T=0.7) batch-size invariance + prefill chunk parity!
    for temp in (0.0, 0.7):
        model.prefill_chunk_bs = 64
        g_batch, _ = model.generate_batch(prompts, max_new_tokens=8, stop_ids=(1,), temperature=temp, top_p=0.95, seeds=seeds, pad_id=0)
        model.prefill_chunk_bs = 2
        g_chunked, _ = model.generate_batch(prompts, max_new_tokens=8, stop_ids=(1,), temperature=temp, top_p=0.95, seeds=seeds, pad_id=0)
        model.prefill_chunk_bs = 16
        require(g_batch == g_chunked, "PREFILL_CHUNK_PARITY", f"T={temp} chunked={g_chunked} != unchunked={g_batch}")
        for i, p in enumerate(prompts):
            g_single, _ = model.generate_batch([p], max_new_tokens=8, stop_ids=(1,), temperature=temp, top_p=0.95, seeds=[seeds[i]], pad_id=0)
            require(g_batch[i] == g_single[0], "BATCH_PARITY", f"T={temp} seq {i}: batch={g_batch[i]} != single={g_single[0]}")

    # 5. Full .slqw v4 write -> verify -> unpack round-trip on tiny model
    with tempfile.TemporaryDirectory() as td:
        slqw_p = Path(td) / "tiny.slqw"
        packed_list: list[tuple[dict[str, Any], bytes]] = []
        for name, t in sorted(sd.items()):
            grp, cid, res = classify_goedel_tensor(name)  # type: ignore
            raw, _, sqnr, rt = pack_tensor_torch(t, cid, return_dq=False)
            packed_list.append(
                ({"name": name, "group": grp, "codec_id": cid, "residency": res, "shape": list(t.shape), "sqnr_db": sqnr, "quant_rt_err": rt}, raw)
            )
        write_slqw4_streaming(slqw_p, arch, packed_list, flags=(FLAG_KN_APPLIED | FLAG_VIT_STRIPPED))
        sd_reloaded, _ = unpack_slqw4_to_sd(slqw_p, device="cpu", keep_embed_on_cpu=True, keep_d4_packed=False, verify_first=True)
        sd_packed, _ = unpack_slqw4_to_sd(slqw_p, device="cpu", keep_embed_on_cpu=True, keep_d4_packed=True, verify_first=False)
        require(len(sd_reloaded) == len(sd) and len(sd_packed) == len(sd), "SLQW_COUNT", "reloaded tensor count mismatch")
        # Verify exact algebraic activation-side FWHT parity: PackedD4Linear == dense unpacked D4
        m_dense = Qwen35TextModel(arch, sd_reloaded, device="cpu")
        m_pack = Qwen35TextModel(arch, sd_packed, device="cpu")
        inp_t = torch.tensor([[2, 5, 9, 13]], dtype=torch.int64)
        with torch.no_grad():
            ld = m_dense.forward(inp_t, caches=None).float()
            lp = m_pack.forward(inp_t, caches=None).float()
        max_pdiff = float((ld - lp).abs().max().item())
        require(max_pdiff < 0.05, "PACKED_D4_PARITY", f"PackedD4Linear vs dense max_diff={max_pdiff:.6f}")
        # Verify LoRA gradient flow through PackedD4Linear under checkpointing
        tk = "model.language_model.layers.0.mlp.down_proj.weight"
        a_p = torch.nn.Parameter(torch.randn(4, 128) * 0.01)
        b_p = torch.nn.Parameter(torch.randn(64, 4) * 0.01)
        m_pack.lora_modules = {tk: (a_p, b_p, 1.0)}
        loss_p = m_pack.forward(inp_t, caches=None, use_checkpoint=True).float().pow(2).mean()
        loss_p.backward()
        require(a_p.grad is not None and float(a_p.grad.abs().sum().item()) > 0.0, "PACKED_D4_GRAD", "zero LoRA grad through PackedD4Linear")

    print(
        f"CORE_CPU_SELFTEST_OK "
        f"(D4_PCWSC={l_pc:.3f} vs RTN={l_rtn:.3f} [{100*(1-l_pc/l_rtn):.1f}% red], "
        f"E8_PCWSC={l_e8_pc:.4f} vs RTN={l_e8_rtn:.4f} [{100*(1-l_e8_pc/l_e8_rtn):.1f}% red], "
        f"DRQ_accepted={st_drq['drq_accepted_rounds']}, packed_d4_diff={max_pdiff:.5f}, batch_parity=EXACT)"
    )


if __name__ == "__main__":
    if "--cpu-selftest" in sys.argv:
        run_core_cpu_selftest()
    else:
        print("Usage: python3 siligoedel_v32b_core.py --cpu-selftest")
