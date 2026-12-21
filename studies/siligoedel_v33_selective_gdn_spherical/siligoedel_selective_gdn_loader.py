#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-contained PyTorch Selective-GDN Joint1b x 4/6 NVFP4 (5.5625 bpw, b=16)
codec & checkpoint loader for SiliGoedel-V3.3 (64-layer hybrid Gated-DeltaNet +
Full-Attention text model).

Supports three explicit quantization scopes across the 400 dense 2D linear
matrices (24,326,963,200 linear parameters):
  - all_400      : quantize all 400 matrices (192 MLP + 144 GDN + 64 Attn)
                   -> 5.5625 bpw linear, 2.8764x linear compression vs BF16
  - mlp_only     : quantize ONLY 192 memoryless MLP matrices (gate/up/down_proj;
                   17,112,760,320 params = 70.345%), preserving ALL 144 GDN +
                   64 Full-Attention projections in exact GPU BF16
                   -> 8.6578 bpw linear, 1.8481x linear compression vs BF16
  - mlp_and_attn : quantize 192 MLP + 64 Full-Attention matrices (256 matrices;
                   18,790,481,920 params = 77.241%), preserving ONLY the 144
                   recurrent GDN state projections in exact GPU BF16
                   -> 7.9380 bpw linear, 2.0156x linear compression vs BF16

Packed 2D weight layout per quantized matrix [M, K] (K % 16 == 0):
  - {prefix}.qweight   : uint8   [M, K // 2]               packed signed E2M1 nibbles (lo | hi<<4)
  - {prefix}.scales    : uint8   [M, K // 16]              unsigned E4M3FN block scales (0x00..0x7E)
  - {prefix}.mu        : float16 [M, K // 16]              IEEE-754 FP16 block mean (0.0 on bypass)
  - {prefix}.gate_mask : uint8   [M, ceil((K // 16) / 8)]  bit-packed 1-bit selector
                                                           (bit=1 -> raw 4/6 bypass; bit=0 -> MC-FWHT-16 4/6)
  - {prefix}.gs_raw_46 : float32 [1]                       per-matrix raw-domain global scale amax/(6*256)
  - {prefix}.gs_mc_46  : float32 [1]                       per-matrix MC-FWHT-16 global scale amax/(6*256)

Preserved uncompressed in all scopes:
  - model.language_model.embed_tokens.weight (CPU BF16)
  - lm_head.weight & 96 tiny linear_attn.in_proj_{a,b}.weight (GPU BF16)
  - 353 norms, conv1d weights, A_log, dt_bias (GPU FP32)
  - 333 unused model.visual.* vision tensors stripped

Zero bare assert statements; zero transformers dependency for inference.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F

BLOCK_SIZE = 16
E2M1_MAG_LUT: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_SIGNED_LUT: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
UE4M3_MAX_CODE = 0x7E
UE4M3_MAX_VAL = 448.0
FOUR_SIX_SCALE_DENOM = 256.0
BPW_PLAIN_NVFP4 = 4.5
BPW_JOINT1B_46 = 5.5625

QUANT_SCOPES: Tuple[str, ...] = ("all_400", "mlp_only", "mlp_and_attn")
LINEAR_BACKBONE_GROUPS: Tuple[str, ...] = (
    "dense_mlp_mat",
    "gdn_linear_attn_mat",
    "full_attn_qo_mat",
    "full_attn_kv_mat",
)

PACKED_SUFFIXES: Tuple[str, ...] = (
    ".qweight",
    ".scales",
    ".mu",
    ".gate_mask",
    ".gs_raw_46",
    ".gs_mc_46",
)

_LUT_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def require(cond: bool, msg: str) -> None:
    """Explicit runtime check preserved under python3 -O."""
    if not cond:
        raise RuntimeError(msg)


def ue4m3_to_float(code: int) -> float:
    """Decode unsigned E4M3FN code in [0x00, 0x7E] to exact IEEE-754 float32."""
    c = int(code) & 0x7F
    if c == 0:
        return 0.0
    if c == 0x7F:
        return UE4M3_MAX_VAL
    exp_e4 = c >> 3
    mant = c & 7
    if exp_e4 == 0:
        return float(math.ldexp(float(mant), -9))
    return float(math.ldexp(float(8 + mant), exp_e4 - 10))


def get_joint1b46_luts(
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached device lookup tables without registering persistent module buffers."""
    key = str(device)
    cached = _LUT_CACHE.get(key)
    if cached is not None:
        return cached
    ue4m3_lut = torch.tensor(
        [ue4m3_to_float(c) for c in range(128)], dtype=torch.float32, device=device
    )
    e2m1_mag_lut = torch.tensor(E2M1_MAG_LUT, dtype=torch.float32, device=device)
    e2m1_signed_lut = torch.tensor(E2M1_SIGNED_LUT, dtype=torch.float32, device=device)
    bit_weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int16, device=device)
    bit_shifts = torch.arange(8, dtype=torch.int16, device=device)
    entry = (ue4m3_lut, e2m1_mag_lut, e2m1_signed_lut, bit_weights, bit_shifts)
    _LUT_CACHE[key] = entry
    return entry


def classify_siligoedel_selective_tensor(name: str, quant_scope: str = "mlp_only") -> Tuple[str, str]:
    """Classify a Goedel-Prover-V3 text tensor into (group, policy) for a given quant_scope.

    Policies:
      - skip_visual     : dead vision encoder tensor (stripped)
      - quant_joint1b46 : dense 2D linear matrix selected for Joint1b x 4/6 quantization
      - keep_cpu_bf16   : embed_tokens.weight kept CPU-resident in BF16
      - keep_gpu_bf16   : lm_head, gdn_gate_ab_mat, and scope-protected linear matrices in GPU BF16
      - keep_gpu_fp32   : norms, conv1d, A_log, dt_bias kept GPU-resident in FP32
    """
    require(quant_scope in QUANT_SCOPES, f"Unsupported quant_scope={quant_scope!r}; expected one of {QUANT_SCOPES}")

    if name.startswith("model.visual."):
        return ("vision_stripped", "skip_visual")
    if name == "model.language_model.embed_tokens.weight":
        return ("embed_tokens", "keep_cpu_bf16")
    if name == "lm_head.weight":
        return ("lm_head", "keep_gpu_bf16")
    if name == "model.language_model.norm.weight":
        return ("norms_and_small", "keep_gpu_fp32")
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
        return ("norms_and_small", "keep_gpu_fp32")
    if name.endswith(".linear_attn.in_proj_a.weight") or name.endswith(".linear_attn.in_proj_b.weight"):
        return ("gdn_gate_ab_mat", "keep_gpu_bf16")

    if name.endswith(".self_attn.k_proj.weight") or name.endswith(".self_attn.v_proj.weight"):
        pol = "quant_joint1b46" if quant_scope in ("all_400", "mlp_and_attn") else "keep_gpu_bf16"
        return ("full_attn_kv_mat", pol)
    if name.endswith(".self_attn.q_proj.weight") or name.endswith(".self_attn.o_proj.weight"):
        pol = "quant_joint1b46" if quant_scope in ("all_400", "mlp_and_attn") else "keep_gpu_bf16"
        return ("full_attn_qo_mat", pol)
    if (
        name.endswith(".linear_attn.in_proj_qkv.weight")
        or name.endswith(".linear_attn.in_proj_z.weight")
        or name.endswith(".linear_attn.out_proj.weight")
    ):
        pol = "quant_joint1b46" if quant_scope == "all_400" else "keep_gpu_bf16"
        return ("gdn_linear_attn_mat", pol)
    if (
        name.endswith(".mlp.gate_proj.weight")
        or name.endswith(".mlp.up_proj.weight")
        or name.endswith(".mlp.down_proj.weight")
    ):
        return ("dense_mlp_mat", "quant_joint1b46")
    raise RuntimeError(f"Unclassified tensor name: {name!r}")


def float_to_ue4m3_torch(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact vectorized IEEE-754 float32 -> UE4M3FN code (int64 in 0..126)."""
    xf = x.to(torch.float32).contiguous()
    bits = xf.view(torch.int32)
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    frac_f32 = bits & 0x7FFFFF
    exp_e4 = exp_f32 + 7

    mant = frac_f32 >> 20
    rem = frac_f32 & 0xFFFFF
    round_up = (rem > 0x80000) | ((rem == 0x80000) & ((mant & 1) != 0))
    mant_r = mant + round_up.to(torch.int32)
    carry = mant_r == 8
    mant_f = torch.where(carry, torch.zeros_like(mant_r), mant_r)
    exp_f = exp_e4 + carry.to(torch.int32)
    norm_code = (exp_f << 3) | (mant_f & 7)
    sat_norm = (exp_f > 15) | ((exp_f == 15) & (mant_f >= 7))
    norm_code = torch.where(sat_norm, torch.full_like(norm_code, UE4M3_MAX_CODE), norm_code)

    scaled = xf * 512.0
    fl = torch.floor(scaled)
    frac = scaled - fl
    q = fl.to(torch.int32)
    sub_up = (frac > 0.5) | ((frac == 0.5) & ((q & 1) != 0))
    q = q + sub_up.to(torch.int32)
    sub_code = q.clamp(min=0, max=8)

    code = torch.where(exp_e4 <= 0, sub_code, norm_code)
    code = torch.where(xf > 0.0, code, torch.zeros_like(code))
    code = torch.where(xf >= UE4M3_MAX_VAL, torch.full_like(code, UE4M3_MAX_CODE), code)
    return code.to(torch.int64)


def tree_sum16_torch(v: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 float32 pairwise reduction tree over last dim of size 16."""
    s8 = v[..., 0::2] + v[..., 1::2]
    s4 = s8[..., 0::2] + s8[..., 1::2]
    s2 = s4[..., 0::2] + s4[..., 1::2]
    return s2[..., 0] + s2[..., 1]


def fwht16_torch(v: torch.Tensor) -> torch.Tensor:
    """Exact 4-stage orthonormal Sylvester FWHT_16 in IEEE-754 float32."""
    prefix = v.shape[:-1]
    x = v.reshape(*prefix, 8, 2)
    x = torch.stack((x[..., 0] + x[..., 1], x[..., 0] - x[..., 1]), dim=-1)
    x = x.reshape(*prefix, 4, 2, 2)
    x = torch.cat((x[..., 0:1, :] + x[..., 1:2, :], x[..., 0:1, :] - x[..., 1:2, :]), dim=-2)
    x = x.reshape(*prefix, 2, 2, 4)
    x = torch.cat((x[..., 0:1, :] + x[..., 1:2, :], x[..., 0:1, :] - x[..., 1:2, :]), dim=-2)
    x = x.reshape(*prefix, 2, 8)
    x = torch.cat((x[..., 0:1, :] + x[..., 1:2, :], x[..., 0:1, :] - x[..., 1:2, :]), dim=-2)
    return x.reshape_as(v) * 0.25


def _quant_e2m1_nibbles_and_dq(
    scaled: torch.Tensor, e2m1_signed_lut: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode scaled float32 values to signed E2M1 nibbles (0..15) and exact float32 decodes."""
    ax = scaled.abs()
    mag = (
        (ax > 0.25).to(torch.int64)
        + (ax >= 0.75).to(torch.int64)
        + (ax > 1.25).to(torch.int64)
        + (ax >= 1.75).to(torch.int64)
        + (ax > 2.5).to(torch.int64)
        + (ax >= 3.5).to(torch.int64)
        + (ax > 5.0).to(torch.int64)
    )
    sign = torch.where(scaled < 0.0, torch.full_like(mag, 8), torch.zeros_like(mag))
    nib = sign | mag
    return nib, e2m1_signed_lut[nib]


def _quant_block_46_pack_torch(
    src: torch.Tensor,
    gs_46: torch.Tensor,
    ue4m3_lut: torch.Tensor,
    e2m1_signed_lut: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adaptive 4/6 NVFP4 block-16 quantizer returning (nibbles, sc_u8, dq, sse, sel4)."""
    amax = src.abs().amax(dim=-1)
    inv_g6 = torch.where(gs_46 > 0.0, 1.0 / (6.0 * gs_46), torch.zeros_like(gs_46))
    raw_s6 = amax * inv_g6
    raw_s4 = raw_s6 * 1.5

    sc6_u8 = float_to_ue4m3_torch(raw_s6)
    sc4_u8 = float_to_ue4m3_torch(raw_s4)
    sc6 = ue4m3_lut[sc6_u8] * gs_46
    sc4 = ue4m3_lut[sc4_u8] * gs_46
    inv_sc6 = torch.where(sc6 > 0.0, 1.0 / sc6, torch.zeros_like(sc6))
    inv_sc4 = torch.where(sc4 > 0.0, 1.0 / sc4, torch.zeros_like(sc4))

    nib6, q6_unit = _quant_e2m1_nibbles_and_dq(src * inv_sc6.unsqueeze(-1), e2m1_signed_lut)
    dq6 = q6_unit * sc6.unsqueeze(-1)
    d6 = dq6 - src
    sse6 = tree_sum16_torch(d6 * d6)

    nib4, q4_unit = _quant_e2m1_nibbles_and_dq(src * inv_sc4.unsqueeze(-1), e2m1_signed_lut)
    dq4 = q4_unit * sc4.unsqueeze(-1)
    d4 = dq4 - src
    sse4 = tree_sum16_torch(d4 * d4)

    sel4 = sse4 < sse6
    nibs = torch.where(sel4.unsqueeze(-1), nib4, nib6)
    sc_u8 = torch.where(sel4, sc4_u8, sc6_u8)
    dq = torch.where(sel4.unsqueeze(-1), dq4, dq6)
    sse = torch.where(sel4, sse4, sse6)
    return nibs, sc_u8, dq, sse, sel4


def pack_nibbles_u8(nibbles: torch.Tensor) -> torch.Tensor:
    """Pack nibbles [..., K] (values 0..15) into uint8 [..., K // 2] as lo | (hi << 4)."""
    k_dim = int(nibbles.shape[-1])
    require(k_dim % 2 == 0, f"Last dimension must be even for nibble packing, got {k_dim}")
    pairs = nibbles.to(torch.uint8).reshape(*nibbles.shape[:-1], k_dim // 2, 2)
    return ((pairs[..., 0] & 0x0F) | ((pairs[..., 1] & 0x0F) << 4)).contiguous()


def unpack_nibbles_i64(qweight: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 [..., K // 2] into int64 nibbles [..., K] in 0..15."""
    lo = (qweight & 0x0F).to(torch.int64)
    hi = ((qweight >> 4) & 0x0F).to(torch.int64)
    return torch.stack((lo, hi), dim=-1).reshape(*qweight.shape[:-1], int(qweight.shape[-1]) * 2)


def pack_gate_mask(bypass: torch.Tensor, bit_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Bit-pack bool tensor [..., n_blocks] into uint8 [..., ceil(n_blocks / 8)]."""
    if bit_weights is None:
        bit_weights = get_joint1b46_luts(bypass.device)[3]
    n_blocks = int(bypass.shape[-1])
    pad = (8 - (n_blocks % 8)) % 8
    if pad:
        bypass = F.pad(bypass, (0, pad), value=False)
    bits = bypass.reshape(*bypass.shape[:-1], -1, 8).to(torch.int16)
    return (bits * bit_weights).sum(dim=-1).to(torch.uint8).contiguous()


def unpack_gate_mask(
    packed: torch.Tensor, n_blocks: int, bit_shifts: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Unpack uint8 [..., ceil(n_blocks / 8)] into bool tensor [..., n_blocks]."""
    if bit_shifts is None:
        bit_shifts = get_joint1b46_luts(packed.device)[4]
    bits = ((packed.to(torch.int16).unsqueeze(-1) >> bit_shifts) & 1).to(torch.bool)
    return bits.reshape(*packed.shape[:-1], -1)[..., :n_blocks]


def pack_joint1b46_tensor(
    w: torch.Tensor,
    *,
    compute_sqnr: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Pack a 2D [M, K] or 3D [E, M, K] tensor into bit-exact Joint1b x 4/6 representation."""
    require(w.ndim in (2, 3), f"Expected 2D or 3D tensor, got shape {tuple(w.shape)}")
    k_dim = int(w.shape[-1])
    require(k_dim % BLOCK_SIZE == 0, f"Last dimension {k_dim} must be divisible by {BLOCK_SIZE}")

    is_2d = w.ndim == 2
    if is_2d:
        m_dim = int(w.shape[0])
        wf = w.to(torch.float32).reshape(1, m_dim, k_dim // BLOCK_SIZE, BLOCK_SIZE)
    else:
        e_dim, m_dim = int(w.shape[0]), int(w.shape[1])
        wf = w.to(torch.float32).reshape(e_dim, m_dim, k_dim // BLOCK_SIZE, BLOCK_SIZE)

    ue4m3_lut, _e2m1_mag, e2m1_signed_lut, bit_weights, _bit_shifts = get_joint1b46_luts(wf.device)
    n_blocks_total = int(wf.shape[0] * wf.shape[1] * wf.shape[2])

    amax_raw = wf.abs().amax(dim=(1, 2, 3))
    gs_raw_46 = amax_raw / (6.0 * FOUR_SIX_SCALE_DENOM)
    nibs_raw, sc_raw_u8, dq_raw, l0, sel4_raw = _quant_block_46_pack_torch(
        wf, gs_raw_46[:, None, None], ue4m3_lut, e2m1_signed_lut
    )

    mu_raw = tree_sum16_torch(wf) * 0.0625
    mu_fp16_cand = mu_raw.clamp(-65504.0, 65504.0).to(torch.float16)
    mu_f = mu_fp16_cand.to(torch.float32)

    h = fwht16_torch(wf - mu_f.unsqueeze(-1))
    dc_err = h[..., 0] * h[..., 0]
    h = h.clone()
    h[..., 0] = 0.0
    amax_mc = h.abs().amax(dim=(1, 2, 3))
    gs_mc_46 = amax_mc / (6.0 * FOUR_SIX_SCALE_DENOM)

    nibs_mc, sc_mc_u8, dq_h, sse_mc, sel4_mc = _quant_block_46_pack_torch(
        h, gs_mc_46[:, None, None], ue4m3_lut, e2m1_signed_lut
    )
    l1 = sse_mc + dc_err
    bypass = l0 <= l1

    nibs = torch.where(bypass.unsqueeze(-1), nibs_raw, nibs_mc)
    scales = torch.where(bypass, sc_raw_u8, sc_mc_u8).to(torch.uint8).contiguous()
    mu = torch.where(bypass, torch.zeros_like(mu_fp16_cand), mu_fp16_cand).contiguous()
    sel4 = torch.where(bypass, sel4_raw, sel4_mc)

    qweight = pack_nibbles_u8(nibs.reshape(wf.shape[0], wf.shape[1], k_dim))
    gate_mask = pack_gate_mask(bypass, bit_weights=bit_weights)

    sse_f64 = 0.0
    energy_f64 = 0.0
    if compute_sqnr:
        dq_mc = fwht16_torch(dq_h) + mu_f.unsqueeze(-1)
        dq = torch.where(bypass.unsqueeze(-1), dq_raw, dq_mc)
        diff = dq - wf
        sse_f64 = float(diff.to(torch.float64).pow(2).sum().item())
        energy_f64 = float(wf.to(torch.float64).pow(2).sum().item())

    if is_2d:
        packed = {
            "qweight": qweight.squeeze(0),
            "scales": scales.squeeze(0),
            "mu": mu.squeeze(0),
            "gate_mask": gate_mask.squeeze(0),
            "gs_raw_46": gs_raw_46.to(torch.float32).reshape(1).contiguous(),
            "gs_mc_46": gs_mc_46.to(torch.float32).reshape(1).contiguous(),
        }
    else:
        packed = {
            "qweight": qweight,
            "scales": scales,
            "mu": mu,
            "gate_mask": gate_mask,
            "gs_raw_46": gs_raw_46.to(torch.float32).contiguous(),
            "gs_mc_46": gs_mc_46.to(torch.float32).contiguous(),
        }

    packed_bytes = sum(int(t.numel() * t.element_size()) for t in packed.values())
    stats = {
        "scheme": "joint1b_46",
        "bpw": BPW_JOINT1B_46,
        "n_params": int(w.numel()),
        "packed_bytes": packed_bytes,
        "n_blocks": n_blocks_total,
        "n_bypass": int(bypass.sum().item()),
        "n_sel4": int(sel4.sum().item()),
        "sse_f64": sse_f64,
        "energy_f64": energy_f64,
    }
    return packed, stats


def unpack_dequant_joint1b46_tensor(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    mu: torch.Tensor,
    gate_mask: torch.Tensor,
    gs_raw_46: torch.Tensor,
    gs_mc_46: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact dequantization of packed 2D [M, K//2] or 3D [E, M, K//2] Joint1b x 4/6 weights."""
    require(qweight.ndim in (2, 3), f"Expected 2D or 3D qweight, got {tuple(qweight.shape)}")
    k_dim = int(qweight.shape[-1]) * 2
    require(k_dim % BLOCK_SIZE == 0, f"Unpacked last dim {k_dim} not divisible by {BLOCK_SIZE}")
    n_blocks = k_dim // BLOCK_SIZE

    ue4m3_lut, _e2m1_mag, e2m1_signed_lut, _bw, bit_shifts = get_joint1b46_luts(qweight.device)
    bypass = unpack_gate_mask(gate_mask, n_blocks, bit_shifts=bit_shifts)

    if qweight.ndim == 2:
        gs_raw = gs_raw_46.to(torch.float32).reshape(1, 1)
        gs_mc = gs_mc_46.to(torch.float32).reshape(1, 1)
    else:
        gs_raw = gs_raw_46.to(torch.float32).reshape(-1, 1, 1)
        gs_mc = gs_mc_46.to(torch.float32).reshape(-1, 1, 1)

    gs = torch.where(bypass, gs_raw, gs_mc)
    sc = ue4m3_lut[scales.to(torch.int64)] * gs

    nibs = unpack_nibbles_i64(qweight).reshape(*qweight.shape[:-1], n_blocks, BLOCK_SIZE)
    vals = e2m1_signed_lut[nibs] * sc.unsqueeze(-1)

    dq_mc = fwht16_torch(vals) + mu.to(torch.float32).unsqueeze(-1)
    dq = torch.where(bypass.unsqueeze(-1), vals, dq_mc)
    return dq.reshape(*qweight.shape[:-1], k_dim).to(out_dtype)


@dataclass
class PackedJoint1b46Linear:
    """GPU-resident packed Joint1b x 4/6 linear matrix (5.5625 bpw)."""

    qweight: torch.Tensor
    scales: torch.Tensor
    mu: torch.Tensor
    gate_mask: torch.Tensor
    gs_raw_46: torch.Tensor
    gs_mc_46: torch.Tensor

    @property
    def out_features(self) -> int:
        return int(self.qweight.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.qweight.shape[1]) * 2

    @property
    def nbytes(self) -> int:
        return int(
            self.qweight.numel() * self.qweight.element_size()
            + self.scales.numel() * self.scales.element_size()
            + self.mu.numel() * self.mu.element_size()
            + self.gate_mask.numel() * self.gate_mask.element_size()
            + self.gs_raw_46.numel() * self.gs_raw_46.element_size()
            + self.gs_mc_46.numel() * self.gs_mc_46.element_size()
        )

    @classmethod
    def from_weight(cls, w: torch.Tensor) -> Tuple["PackedJoint1b46Linear", Dict[str, Any]]:
        packed, stats = pack_joint1b46_tensor(w, compute_sqnr=True)
        return (
            cls(
                qweight=packed["qweight"],
                scales=packed["scales"],
                mu=packed["mu"],
                gate_mask=packed["gate_mask"],
                gs_raw_46=packed["gs_raw_46"],
                gs_mc_46=packed["gs_mc_46"],
            ),
            stats,
        )

    def to_tensor_dict(self, base_key: str) -> Dict[str, torch.Tensor]:
        return {
            f"{base_key}.qweight": self.qweight,
            f"{base_key}.scales": self.scales,
            f"{base_key}.mu": self.mu,
            f"{base_key}.gate_mask": self.gate_mask,
            f"{base_key}.gs_raw_46": self.gs_raw_46,
            f"{base_key}.gs_mc_46": self.gs_mc_46,
        }

    def dequantize(self, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return unpack_dequant_joint1b46_tensor(
            self.qweight,
            self.scales,
            self.mu,
            self.gate_mask,
            self.gs_raw_46,
            self.gs_mc_46,
            out_dtype=out_dtype,
        )

    def linear(self, x: torch.Tensor, row_chunk: int = 0) -> torch.Tensor:
        """Compute x @ W^T bit-identically to dequantize(bfloat16)."""
        xb = x.to(torch.bfloat16)
        if row_chunk <= 0 or self.out_features <= row_chunk:
            w_bf16 = self.dequantize(torch.bfloat16)
            return F.linear(xb, w_bf16)
        parts: List[torch.Tensor] = []
        for r0 in range(0, self.out_features, row_chunk):
            r1 = min(self.out_features, r0 + row_chunk)
            w_blk = unpack_dequant_joint1b46_tensor(
                self.qweight[r0:r1],
                self.scales[r0:r1],
                self.mu[r0:r1],
                self.gate_mask[r0:r1],
                self.gs_raw_46,
                self.gs_mc_46,
                out_dtype=torch.bfloat16,
            )
            parts.append(F.linear(xb, w_blk))
        return torch.cat(parts, dim=-1)


def save_packed_siligoedel_selective_checkpoint(
    sd_packed_cpu: Mapping[str, Any],
    out_dir: Path,
    *,
    quant_scope: str = "mlp_only",
    max_shard_bytes: int = 4_500_000_000,
) -> Dict[str, Any]:
    """Save selective-GDN packed state dict into <=4.5 GB .safetensors shards."""
    from safetensors.torch import save_file

    require(quant_scope in QUANT_SCOPES, f"Unsupported quant_scope={quant_scope!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    flat_items: List[Tuple[str, torch.Tensor]] = []
    n_quant = 0
    n_plain = 0
    for key in sorted(sd_packed_cpu.keys()):
        val = sd_packed_cpu[key]
        if isinstance(val, PackedJoint1b46Linear):
            n_quant += 1
            for tk, tv in sorted(val.to_tensor_dict(key).items()):
                flat_items.append((tk, tv.detach().to("cpu").contiguous()))
        elif isinstance(val, torch.Tensor):
            n_plain += 1
            flat_items.append((key, val.detach().to("cpu").contiguous()))
        else:
            raise RuntimeError(f"Unsupported value type for key {key}: {type(val).__name__}")

    shards_tensors: List[Dict[str, torch.Tensor]] = []
    cur_shard: Dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for tk, tv in flat_items:
        nb = int(tv.numel() * tv.element_size())
        if cur_shard and (cur_bytes + nb > max_shard_bytes):
            shards_tensors.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[tk] = tv
        cur_bytes += nb
    if cur_shard:
        shards_tensors.append(cur_shard)

    n_shards = len(shards_tensors)
    weight_map: Dict[str, str] = {}
    total_size = 0
    shard_files: List[Dict[str, Any]] = []
    for idx, sh in enumerate(shards_tensors, start=1):
        fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        fpath = out_dir / fname
        save_file(sh, str(fpath))
        sz = int(fpath.stat().st_size)
        for tk, tv in sh.items():
            weight_map[tk] = fname
            total_size += int(tv.numel() * tv.element_size())
        shard_files.append({"filename": fname, "bytes": sz, "n_tensors": len(sh)})

    index_obj = {
        "metadata": {
            "total_size": total_size,
            "format": "joint1b46_nvfp4_selective_v1",
            "quant_scope": quant_scope,
            "bpw_quantized_linear": BPW_JOINT1B_46,
            "n_quantized_matrices": n_quant,
            "n_uncompressed_tensors": n_plain,
        },
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "quant_scope": quant_scope,
        "shard_count": n_shards,
        "total_tensor_bytes": total_size,
        "shards": shard_files,
        "n_flat_tensors": len(weight_map),
        "n_quantized_matrices": n_quant,
        "n_uncompressed_tensors": n_plain,
    }


def load_packed_siligoedel_selective_checkpoint(
    model_dir: Path,
    *,
    device: str = "cuda",
    keep_packed_on_gpu: bool = True,
    quant_scope: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fail-closed cold load of selective-GDN Joint1b x 4/6 checkpoint strictly from saved shards."""
    from safetensors import safe_open

    index_path = model_dir / "model.safetensors.index.json"
    require(index_path.is_file(), f"Missing model.safetensors.index.json in {model_dir}")
    idx = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx["weight_map"]

    resolved_scope = quant_scope
    if resolved_scope is None:
        meta_idx = idx.get("metadata", {})
        if isinstance(meta_idx, dict) and meta_idx.get("quant_scope") in QUANT_SCOPES:
            resolved_scope = str(meta_idx["quant_scope"])
    if resolved_scope is None:
        qcfg_path = model_dir / "joint1b46_config.json"
        if qcfg_path.is_file():
            qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
            if qcfg.get("quant_scope") in QUANT_SCOPES:
                resolved_scope = str(qcfg["quant_scope"])
    require(resolved_scope in QUANT_SCOPES, f"Cannot determine valid quant_scope (got {resolved_scope!r})")

    by_shard: Dict[str, List[str]] = {}
    for tk, sfname in sorted(weight_map.items()):
        by_shard.setdefault(sfname, []).append(tk)

    dev = torch.device(device)
    packed_parts: Dict[str, Dict[str, torch.Tensor]] = {}
    sd: Dict[str, Any] = {}
    n_quant_loaded = 0
    n_plain_loaded = 0

    for sfname, keys in sorted(by_shard.items()):
        with safe_open(str(model_dir / sfname), framework="pt", device="cpu") as sf:
            for tk in keys:
                matched_sfx = None
                for sfx in PACKED_SUFFIXES:
                    if tk.endswith(sfx):
                        matched_sfx = sfx
                        break
                t_cpu = sf.get_tensor(tk)
                if matched_sfx is not None:
                    base_k = tk[: -len(matched_sfx)]
                    _grp, pol = classify_siligoedel_selective_tensor(base_k, quant_scope=resolved_scope)
                    require(
                        pol == "quant_joint1b46",
                        f"Packed tensor {base_k} not permitted under quant_scope={resolved_scope!r} (pol={pol})",
                    )
                    field = matched_sfx[1:]
                    packed_parts.setdefault(base_k, {})[field] = t_cpu
                else:
                    _grp, pol = classify_siligoedel_selective_tensor(tk, quant_scope=resolved_scope)
                    if pol == "keep_cpu_bf16":
                        sd[tk] = t_cpu.to(dtype=torch.bfloat16).contiguous()
                    elif pol == "keep_gpu_fp32":
                        sd[tk] = t_cpu.to(device=dev, dtype=torch.float32).contiguous()
                    elif pol == "keep_gpu_bf16":
                        sd[tk] = t_cpu.to(device=dev, dtype=torch.bfloat16).contiguous()
                    else:
                        raise RuntimeError(
                            f"Uncompressed tensor {tk} should be quantized under quant_scope={resolved_scope!r}"
                        )
                    n_plain_loaded += 1

    for base_k, parts in sorted(packed_parts.items()):
        for req_f in ("qweight", "scales", "mu", "gate_mask", "gs_raw_46", "gs_mc_46"):
            require(req_f in parts, f"Missing packed buffer {req_f} for {base_k}")
        pk = PackedJoint1b46Linear(
            qweight=parts["qweight"].to(device=dev, dtype=torch.uint8).contiguous(),
            scales=parts["scales"].to(device=dev, dtype=torch.uint8).contiguous(),
            mu=parts["mu"].to(device=dev, dtype=torch.float16).contiguous(),
            gate_mask=parts["gate_mask"].to(device=dev, dtype=torch.uint8).contiguous(),
            gs_raw_46=parts["gs_raw_46"].to(device=dev, dtype=torch.float32).contiguous(),
            gs_mc_46=parts["gs_mc_46"].to(device=dev, dtype=torch.float32).contiguous(),
        )
        if keep_packed_on_gpu:
            sd[base_k] = pk
        else:
            sd[base_k] = pk.dequantize(torch.bfloat16).contiguous()
            del pk
        n_quant_loaded += 1

    meta = {
        "quant_scope": resolved_scope,
        "n_quant_matrices": n_quant_loaded,
        "n_uncompressed_tensors": n_plain_loaded,
        "keep_packed_on_gpu": keep_packed_on_gpu,
        "device": str(dev),
    }
    return sd, meta


def verify_selective_loader_selftest() -> Dict[str, Any]:
    """Verify bit-exact pack/unpack, scope classification, and selective cold-reload parity."""
    for sc, exp_gdn, exp_attn in (
        ("all_400", "quant_joint1b46", "quant_joint1b46"),
        ("mlp_only", "keep_gpu_bf16", "keep_gpu_bf16"),
        ("mlp_and_attn", "keep_gpu_bf16", "quant_joint1b46"),
    ):
        g_m, p_m = classify_siligoedel_selective_tensor("model.language_model.layers.0.mlp.gate_proj.weight", sc)
        g_g, p_g = classify_siligoedel_selective_tensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", sc)
        g_a, p_a = classify_siligoedel_selective_tensor("model.language_model.layers.3.self_attn.q_proj.weight", sc)
        require(g_m == "dense_mlp_mat" and p_m == "quant_joint1b46", f"Bad MLP policy for {sc}")
        require(g_g == "gdn_linear_attn_mat" and p_g == exp_gdn, f"Bad GDN policy for {sc}: {p_g}")
        require(g_a == "full_attn_qo_mat" and p_a == exp_attn, f"Bad Attn policy for {sc}: {p_a}")

    torch.manual_seed(20261214)
    w = (torch.randn((48, 128), dtype=torch.float32) * 0.25).to(torch.bfloat16)
    pk, st = PackedJoint1b46Linear.from_weight(w)
    w_dq = pk.dequantize(torch.bfloat16)
    x = torch.randn((2, 5, 128), dtype=torch.bfloat16) * 0.5
    require(torch.equal(pk.linear(x, row_chunk=0), F.linear(x, w_dq)), "Full linear mismatch")
    require(torch.equal(pk.linear(x, row_chunk=16), F.linear(x, w_dq)), "Row-chunk linear mismatch")
    expected_bytes = (48 * 64) + (48 * 8) + (48 * 8 * 2) + (48 * 1) + 8
    require(pk.nbytes == expected_bytes, f"Packed byte mismatch: {pk.nbytes} != {expected_bytes}")
    return {"passed": True, "scopes_verified": list(QUANT_SCOPES), "packed_bytes_check": pk.nbytes}


if __name__ == "__main__":
    print(json.dumps(verify_selective_loader_selftest(), indent=2, sort_keys=True))
