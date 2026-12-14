"""Drop-in Hugging Face Loader for SilInkling (siliquant-hf-v1 + HYST_2 + Schmitt-PAC).

Features:
  - Fused Triton A_16 Block-H4 GEMV for B=1 decode & MoE (no BF16 weight materialization).
  - Global byte-capped HYST_2 3x loop-weighted pool (<= 4,000 MiB packed VRAM default,
    configurable via ``to_hyst2_cuda(max_vram_bytes=...)``) with normalized EMA,
    Kirchhoff byte balance, and on-demand 16B-aligned expert slab staging.
  - Reusable pinned CPU staging ring + dedicated CUDA stream async H2D prefetch
    overlapped with hot expert execution.
  - Load-time [16, 11, 4] SECDED verification sample; per-token decode disables
    per-step syndrome checks (verify_syndrome=False) for throughput.
  - Native single-stream KV-cache dual-threshold hysteretic Schmitt-trigger + 1:r:r^2
    PAC thinking-loop controller (``generate_with_schmitt_pac``) injecting exact
    channel transition tokens directly into the live KV cache without re-prefill.
"""
from __future__ import annotations

from collections import OrderedDict, deque
import math
import re
import time
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForConditionalGeneration,
    Inkling2LoopSoftcappedSwiGLU,
)

try:
    from .configuration_siliquant_inkling2 import SiliquantInkling2Config
except ImportError:
    from configuration_siliquant_inkling2 import SiliquantInkling2Config

try:
    import os as _os
    _os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

A16_INFO_POSITIONS = (3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15)
_CODEBOOK_CACHE: dict[str, torch.Tensor] = {}
_H4_CACHE: dict[str, torch.Tensor] = {}


def _canonical_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device(f"cuda:{idx}")
    return device


def _get_codebook_i8(device: torch.device) -> torch.Tensor:
    dev = _canonical_device(device)
    key = str(dev)
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]
    rows: list[list[int]] = []
    for msg in range(2048):
        b = [0] * 16
        for idx, pos in enumerate(A16_INFO_POSITIONS):
            b[pos] = (msg >> idx) & 1
        b[1] = b[3] ^ b[5] ^ b[7] ^ b[9] ^ b[11] ^ b[13] ^ b[15]
        b[2] = b[3] ^ b[6] ^ b[7] ^ b[10] ^ b[11] ^ b[14] ^ b[15]
        b[4] = b[5] ^ b[6] ^ b[7] ^ b[12] ^ b[13] ^ b[14] ^ b[15]
        b[8] = b[9] ^ b[10] ^ b[11] ^ b[12] ^ b[13] ^ b[14] ^ b[15]
        b[0] = sum(b[1:]) & 1
        rows.append(b)
    t = torch.tensor(rows, dtype=torch.int8, device=dev).contiguous()
    _CODEBOOK_CACHE[key] = t
    return t


def _get_h4_f32(device: torch.device) -> torch.Tensor:
    dev = _canonical_device(device)
    key = str(dev)
    if key in _H4_CACHE:
        return _H4_CACHE[key]
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=dev)
    h4 = (torch.cat([torch.cat([h2, h2], dim=1), torch.cat([h2, -h2], dim=1)], dim=0) * 0.5).contiguous()
    _H4_CACHE[key] = h4
    return h4


if _HAS_TRITON:

    @triton.jit
    def _unpack_a16_h4_triton_kernel(
        qquot_ptr,
        qham11_ptr,
        scales_ptr,
        cws_ptr,
        qov_rp_ptr,
        qov_col_ptr,
        qov_val_ptr,
        out_ptr,
        M: tl.constexpr,
        K: tl.constexpr,
        K_BITS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        USE_H4: tl.constexpr,
        HAS_OV: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK_BLK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_ids = pid * BLOCK_BLK + tl.arange(0, BLOCK_BLK)
        n_blk = M * (K // 16)
        mask = blk_ids < n_blk
        grp = blk_ids // 8
        pos = blk_ids % 8
        g_off = grp.to(tl.int64) * 11
        b0 = tl.load(qham11_ptr + g_off + 0, mask=mask, other=0).to(tl.int64)
        b1 = tl.load(qham11_ptr + g_off + 1, mask=mask, other=0).to(tl.int64)
        b2 = tl.load(qham11_ptr + g_off + 2, mask=mask, other=0).to(tl.int64)
        b3 = tl.load(qham11_ptr + g_off + 3, mask=mask, other=0).to(tl.int64)
        b4 = tl.load(qham11_ptr + g_off + 4, mask=mask, other=0).to(tl.int64)
        b5 = tl.load(qham11_ptr + g_off + 5, mask=mask, other=0).to(tl.int64)
        b6 = tl.load(qham11_ptr + g_off + 6, mask=mask, other=0).to(tl.int64)
        b7 = tl.load(qham11_ptr + g_off + 7, mask=mask, other=0).to(tl.int64)
        b8 = tl.load(qham11_ptr + g_off + 8, mask=mask, other=0).to(tl.int64)
        b9 = tl.load(qham11_ptr + g_off + 9, mask=mask, other=0).to(tl.int64)
        b10 = tl.load(qham11_ptr + g_off + 10, mask=mask, other=0).to(tl.int64)
        lo44 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32) | ((b5 & 0x0F) << 40)
        hi44 = ((b5 >> 4) & 0x0F) | (b6 << 4) | (b7 << 12) | (b8 << 20) | (b9 << 28) | (b10 << 36)
        w44 = tl.where(pos >= 4, hi44, lo44)
        u11 = ((w44 >> ((pos % 4) * 11)) & 0x7FF).to(tl.int32)

        j16 = tl.arange(0, 16)
        c_bits = tl.load(cws_ptr + u11[:, None] * 16 + j16[None, :], mask=mask[:, None], other=0).to(tl.int32)

        if K_BITS == 4:
            byte_idx = blk_ids.to(tl.int64)[:, None] * 8 + (j16[None, :] // 2)
            bval = tl.load(qquot_ptr + byte_idx, mask=mask[:, None], other=0).to(tl.int32)
            k_int = ((bval >> ((j16[None, :] & 1) * 4)) & 0x0F) - 8
        elif K_BITS == 2:
            byte_idx = blk_ids.to(tl.int64)[:, None] * 4 + (j16[None, :] // 4)
            bval = tl.load(qquot_ptr + byte_idx, mask=mask[:, None], other=0).to(tl.int32)
            k_int = ((bval >> ((j16[None, :] % 4) * 2)) & 0x03) - 2
        else:
            q_off = blk_ids.to(tl.int64) * 6
            q0 = tl.load(qquot_ptr + q_off + 0, mask=mask, other=0).to(tl.int32)
            q1 = tl.load(qquot_ptr + q_off + 1, mask=mask, other=0).to(tl.int32)
            q2 = tl.load(qquot_ptr + q_off + 2, mask=mask, other=0).to(tl.int32)
            q3 = tl.load(qquot_ptr + q_off + 3, mask=mask, other=0).to(tl.int32)
            q4 = tl.load(qquot_ptr + q_off + 4, mask=mask, other=0).to(tl.int32)
            q5 = tl.load(qquot_ptr + q_off + 5, mask=mask, other=0).to(tl.int32)
            v24 = tl.where(j16[None, :] < 8, (q0 | (q1 << 8) | (q2 << 16))[:, None], (q3 | (q4 << 8) | (q5 << 16))[:, None])
            k_int = ((v24 >> ((j16 % 8)[None, :] * 3)) & 0x07) - 4

        if HAS_OV:
            blks_per_row = K // 16
            row_ids = blk_ids // blks_per_row
            col_starts = (blk_ids % blks_per_row) * 16
            ov_s = tl.load(qov_rp_ptr + row_ids, mask=mask, other=0)
            ov_e = tl.load(qov_rp_ptr + row_ids + 1, mask=mask, other=0)
            max_len = tl.max(ov_e - ov_s, axis=0)
            idx = 0
            while idx < max_len:
                p_idx = ov_s + idx
                in_r = mask & (p_idx < ov_e)
                oc = tl.load(qov_col_ptr + p_idx, mask=in_r, other=-1).to(tl.int32)
                ov = tl.load(qov_val_ptr + p_idx, mask=in_r, other=0).to(tl.int32)
                match = in_r[:, None] & ((col_starts[:, None] + j16[None, :]) == oc[:, None])
                k_int = tl.where(match, ov[:, None], k_int)
                idx += 1

        y_int = (k_int << 1) + c_bits
        sc_bits = tl.load(scales_ptr + (blk_ids // (GROUP_SIZE // 16)), mask=mask, other=0).to(tl.uint16)
        sc_f32 = sc_bits.to(tl.float16, bitcast=True).to(tl.float32)
        wq = y_int.to(tl.float32) * sc_f32[:, None]
        if USE_H4:
            wq4 = tl.reshape(wq, (BLOCK_BLK, 4, 4))
            idx4 = tl.arange(0, 4)[None, None, :]
            a = tl.sum(tl.where(idx4 == 0, wq4, 0.0), axis=2)
            b = tl.sum(tl.where(idx4 == 1, wq4, 0.0), axis=2)
            c = tl.sum(tl.where(idx4 == 2, wq4, 0.0), axis=2)
            d = tl.sum(tl.where(idx4 == 3, wq4, 0.0), axis=2)
            r0 = 0.5 * ((a + b) + (c + d))
            r1 = 0.5 * ((a - b) + (c - d))
            r2 = 0.5 * ((a + b) - (c + d))
            r3 = 0.5 * ((a - b) - (c - d))
            out4 = tl.where(
                idx4 == 0,
                r0[:, :, None],
                tl.where(idx4 == 1, r1[:, :, None], tl.where(idx4 == 2, r2[:, :, None], r3[:, :, None])),
            )
            wq = tl.reshape(out4, (BLOCK_BLK, 16))
        if OUT_BF16:
            tl.store(out_ptr + blk_ids.to(tl.int64)[:, None] * 16 + j16[None, :], wq.to(tl.bfloat16), mask=mask[:, None])
        else:
            tl.store(out_ptr + blk_ids.to(tl.int64)[:, None] * 16 + j16[None, :], wq, mask=mask[:, None])

    @triton.jit
    def _a16_h4_gemv_b1_triton_kernel(
        x_ptr,
        qquot_ptr,
        qham11_ptr,
        scales_ptr,
        cws_ptr,
        qov_rp_ptr,
        qov_col_ptr,
        qov_val_ptr,
        out_ptr,
        M: tl.constexpr,
        K: tl.constexpr,
        K_BITS: tl.constexpr,
        HAS_OV: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = rows < M
        N_GRP: tl.constexpr = K // 128
        j128 = tl.arange(0, 128)
        blk_in_grp = j128 // 16
        pos_in_blk = j128 % 16
        idx4 = tl.arange(0, 4)[None, :]

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for g_idx in range(0, N_GRP):
            x_raw = tl.load(x_ptr + g_idx * 128 + j128).to(tl.float32)
            x4 = tl.reshape(x_raw, (32, 4))
            xa = tl.sum(tl.where(idx4 == 0, x4, 0.0), axis=1)
            xb = tl.sum(tl.where(idx4 == 1, x4, 0.0), axis=1)
            xc = tl.sum(tl.where(idx4 == 2, x4, 0.0), axis=1)
            xd = tl.sum(tl.where(idx4 == 3, x4, 0.0), axis=1)
            xr0 = 0.5 * ((xa + xb) + (xc + xd))
            xr1 = 0.5 * ((xa - xb) + (xc - xd))
            xr2 = 0.5 * ((xa + xb) - (xc + xd))
            xr3 = 0.5 * ((xa - xb) - (xc - xd))
            x_128 = tl.reshape(
                tl.where(
                    idx4 == 0,
                    xr0[:, None],
                    tl.where(idx4 == 1, xr1[:, None], tl.where(idx4 == 2, xr2[:, None], xr3[:, None])),
                ),
                (128,),
            )

            sc_bits = tl.load(scales_ptr + rows.to(tl.int64) * N_GRP + g_idx, mask=mask_m, other=0).to(tl.uint16)
            sc_f32 = sc_bits.to(tl.float16, bitcast=True).to(tl.float32)

            g_off = (rows.to(tl.int64) * N_GRP + g_idx) * 11
            b0 = tl.load(qham11_ptr + g_off + 0, mask=mask_m, other=0).to(tl.int64)
            b1 = tl.load(qham11_ptr + g_off + 1, mask=mask_m, other=0).to(tl.int64)
            b2 = tl.load(qham11_ptr + g_off + 2, mask=mask_m, other=0).to(tl.int64)
            b3 = tl.load(qham11_ptr + g_off + 3, mask=mask_m, other=0).to(tl.int64)
            b4 = tl.load(qham11_ptr + g_off + 4, mask=mask_m, other=0).to(tl.int64)
            b5 = tl.load(qham11_ptr + g_off + 5, mask=mask_m, other=0).to(tl.int64)
            b6 = tl.load(qham11_ptr + g_off + 6, mask=mask_m, other=0).to(tl.int64)
            b7 = tl.load(qham11_ptr + g_off + 7, mask=mask_m, other=0).to(tl.int64)
            b8 = tl.load(qham11_ptr + g_off + 8, mask=mask_m, other=0).to(tl.int64)
            b9 = tl.load(qham11_ptr + g_off + 9, mask=mask_m, other=0).to(tl.int64)
            b10 = tl.load(qham11_ptr + g_off + 10, mask=mask_m, other=0).to(tl.int64)
            lo44 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32) | ((b5 & 0x0F) << 40)
            hi44 = ((b5 >> 4) & 0x0F) | (b6 << 4) | (b7 << 12) | (b8 << 20) | (b9 << 28) | (b10 << 36)
            w44 = tl.where(blk_in_grp[None, :] >= 4, hi44[:, None], lo44[:, None])
            u11 = ((w44 >> ((blk_in_grp[None, :] % 4) * 11)) & 0x7FF).to(tl.int32)
            c_bits = tl.load(cws_ptr + u11 * 16 + pos_in_blk[None, :], mask=mask_m[:, None], other=0).to(tl.int32)

            if K_BITS == 4:
                q_off = rows.to(tl.int64) * (K // 2) + g_idx * 64
                bval = tl.load(qquot_ptr + q_off[:, None] + (j128[None, :] // 2), mask=mask_m[:, None], other=0).to(tl.int32)
                k_int = ((bval >> ((j128[None, :] & 1) * 4)) & 0x0F) - 8
            elif K_BITS == 2:
                q_off = rows.to(tl.int64) * (K // 4) + g_idx * 32
                bval = tl.load(qquot_ptr + q_off[:, None] + (j128[None, :] // 4), mask=mask_m[:, None], other=0).to(tl.int32)
                k_int = ((bval >> ((j128[None, :] % 4) * 2)) & 0x03) - 2
            else:
                q_off = rows.to(tl.int64) * ((K // 8) * 3) + g_idx * 48
                c_off = (j128 // 8) * 3
                q0 = tl.load(qquot_ptr + q_off[:, None] + c_off[None, :] + 0, mask=mask_m[:, None], other=0).to(tl.int32)
                q1 = tl.load(qquot_ptr + q_off[:, None] + c_off[None, :] + 1, mask=mask_m[:, None], other=0).to(tl.int32)
                q2 = tl.load(qquot_ptr + q_off[:, None] + c_off[None, :] + 2, mask=mask_m[:, None], other=0).to(tl.int32)
                v24 = q0 | (q1 << 8) | (q2 << 16)
                k_int = ((v24 >> ((j128[None, :] % 8) * 3)) & 0x07) - 4

            y_int = (k_int << 1) + c_bits
            dot = tl.sum(y_int.to(tl.float32) * x_128[None, :], axis=1)
            acc += dot * sc_f32

        if HAS_OV:
            ov_s = tl.load(qov_rp_ptr + rows, mask=mask_m, other=0)
            ov_e = tl.load(qov_rp_ptr + rows + 1, mask=mask_m, other=0)
            max_ov = tl.max(ov_e - ov_s, axis=0)
            idx = 0
            while idx < max_ov:
                p_idx = ov_s + idx
                in_r = mask_m & (p_idx < ov_e)
                oc = tl.load(qov_col_ptr + p_idx, mask=in_r, other=0).to(tl.int32)
                ov = tl.load(qov_val_ptr + p_idx, mask=in_r, other=0).to(tl.float32)
                if K_BITS == 4:
                    byte_idx_ov = rows.to(tl.int64) * (K // 2) + (oc // 2).to(tl.int64)
                    bval_ov = tl.load(qquot_ptr + byte_idx_ov, mask=in_r, other=0).to(tl.int32)
                    k_old = ((bval_ov >> ((oc & 1) * 4)) & 0x0F) - 8
                elif K_BITS == 2:
                    byte_idx_ov = rows.to(tl.int64) * (K // 4) + (oc // 4).to(tl.int64)
                    bval_ov = tl.load(qquot_ptr + byte_idx_ov, mask=in_r, other=0).to(tl.int32)
                    k_old = ((bval_ov >> ((oc & 3) * 2)) & 0x03) - 2
                else:
                    q_off_ov = rows.to(tl.int64) * ((K // 8) * 3) + (oc // 8).to(tl.int64) * 3
                    oq0 = tl.load(qquot_ptr + q_off_ov + 0, mask=in_r, other=0).to(tl.int32)
                    oq1 = tl.load(qquot_ptr + q_off_ov + 1, mask=in_r, other=0).to(tl.int32)
                    oq2 = tl.load(qquot_ptr + q_off_ov + 2, mask=in_r, other=0).to(tl.int32)
                    ov24 = oq0 | (oq1 << 8) | (oq2 << 16)
                    k_old = ((ov24 >> ((oc & 7) * 3)) & 0x07) - 4
                sc_ov = (
                    tl.load(scales_ptr + rows.to(tl.int64) * N_GRP + (oc // 128), mask=in_r, other=0)
                    .to(tl.uint16)
                    .to(tl.float16, bitcast=True)
                    .to(tl.float32)
                )
                oc4 = (oc // 4) * 4
                lane = oc % 4
                v0 = tl.load(x_ptr + oc4 + 0, mask=in_r, other=0.0).to(tl.float32)
                v1 = tl.load(x_ptr + oc4 + 1, mask=in_r, other=0.0).to(tl.float32)
                v2 = tl.load(x_ptr + oc4 + 2, mask=in_r, other=0.0).to(tl.float32)
                v3 = tl.load(x_ptr + oc4 + 3, mask=in_r, other=0.0).to(tl.float32)
                s0 = 0.5 * ((v0 + v1) + (v2 + v3))
                s1 = 0.5 * ((v0 - v1) + (v2 - v3))
                s2 = 0.5 * ((v0 + v1) - (v2 + v3))
                s3 = 0.5 * ((v0 - v1) - (v2 - v3))
                xv = tl.where(lane == 0, s0, tl.where(lane == 1, s1, tl.where(lane == 2, s2, s3)))
                acc += (2.0 * (ov - k_old.to(tl.float32)) * sc_ov) * xv
                idx += 1

        if OUT_BF16:
            tl.store(out_ptr + rows, acc.to(tl.bfloat16), mask=mask_m)
        else:
            tl.store(out_ptr + rows, acc, mask=mask_m)


def _validate_k_bits(k_bits: int) -> int:
    kb = int(k_bits)
    if kb not in (2, 3, 4):
        raise ValueError(f"Unsupported SiliQuant k_bits={k_bits}; expected one of (2, 3, 4)")
    return kb


def _validate_csr_metadata(
    m: int,
    k_dim: int,
    qov_rowptr: torch.Tensor | None,
    qov_col: torch.Tensor | None,
    qov_val: torch.Tensor | None,
) -> bool:
    provided = [qov_rowptr is not None, qov_col is not None, qov_val is not None]
    if not any(provided):
        return False
    if not all(provided):
        raise ValueError("Partial CSR overflow buffers provided; require all three of (qov_rowptr, qov_col, qov_val)")
    if qov_rowptr.ndim != 1 or int(qov_rowptr.shape[0]) != m + 1:
        raise ValueError(f"qov_rowptr shape {tuple(qov_rowptr.shape)} != ({m + 1},)")
    if qov_col.ndim != 1 or qov_val.ndim != 1 or int(qov_col.numel()) != int(qov_val.numel()):
        raise ValueError("qov_col and qov_val must be 1D tensors of equal length")
    n_col = int(qov_col.numel())
    rp0 = int(qov_rowptr[0].item())
    rp_end = int(qov_rowptr[-1].item())
    if rp0 != 0 or rp_end != n_col:
        raise ValueError(f"Invalid CSR qov_rowptr bounds: start={rp0}, end={rp_end}, expected n_col={n_col}")
    if bool((qov_rowptr[1:] < qov_rowptr[:-1]).any().item()):
        raise ValueError("Non-monotonic CSR qov_rowptr")
    if n_col == 0:
        return False
    if bool(((qov_col < 0) | (qov_col >= k_dim)).any().item()):
        raise ValueError(f"CSR qov_col coordinate out of [0, {k_dim}) range")
    if n_col > 1:
        row_lengths = (qov_rowptr[1:] - qov_rowptr[:-1]).to(device=qov_col.device, dtype=torch.long)
        row_ids = torch.repeat_interleave(torch.arange(m, dtype=torch.long, device=qov_col.device), row_lengths)
        same_row = row_ids[1:] == row_ids[:-1]
        if bool((same_row & (qov_col[1:] <= qov_col[:-1])).any().item()):
            raise ValueError("Duplicate or unsorted CSR qov_col coordinates within a row")
    return True


def check_a16_syndrome_errors(y_int: torch.Tensor) -> int:
    if y_int.numel() == 0:
        return 0
    bits = (y_int.reshape(-1, 16) & 1).to(torch.int32)
    p0 = bits.sum(dim=1) & 1
    s0 = bits[:, 1::2].sum(dim=1) & 1
    s1 = (bits[:, 2::4].sum(dim=1) + bits[:, 3::4].sum(dim=1)) & 1
    s2 = (bits[:, 4:8].sum(dim=1) + bits[:, 12:16].sum(dim=1)) & 1
    s3 = bits[:, 8:16].sum(dim=1) & 1
    return int(((p0 | s0 | s1 | s2 | s3) != 0).sum().item())


def unpack_a16_tensor(
    qquot: torch.Tensor,
    qham11: torch.Tensor,
    scales_fp16_bits: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    k_bits: int,
    rotation: str = "block_h4",
    group_size: int = 128,
    qov_rowptr: torch.Tensor | None = None,
    qov_col: torch.Tensor | None = None,
    qov_val: torch.Tensor | None = None,
    verify_syndrome: bool = True,
    validate_csr: bool = True,
    target_dtype: torch.dtype = torch.float32,
    out_buf: torch.Tensor | None = None,
    already_contiguous: bool = False,
) -> tuple[torch.Tensor, int]:
    m, k_dim = int(out_features), int(in_features)
    k_bits = _validate_k_bits(k_bits)
    if validate_csr:
        has_csr_ov = _validate_csr_metadata(m, k_dim, qov_rowptr, qov_col, qov_val)
    else:
        has_csr_ov = bool(qov_col is not None and qov_rowptr is not None and qov_val is not None and int(qov_col.numel()) > 0)
    if (
        _HAS_TRITON
        and not verify_syndrome
        and qquot.is_cuda
        and target_dtype in (torch.bfloat16, torch.float32)
        and k_bits in (2, 3, 4)
        and (m * (k_dim // 16)) % 8 == 0
    ):
        cws = _get_codebook_i8(qquot.device)
        out = (
            out_buf
            if (out_buf is not None and out_buf.shape == (m, k_dim) and out_buf.dtype == target_dtype and out_buf.device == qquot.device)
            else torch.empty((m, k_dim), dtype=target_dtype, device=qquot.device)
        )
        has_ov = 1 if has_csr_ov else 0
        rp = qov_rowptr if has_ov else scales_fp16_bits
        oc = qov_col if has_ov else scales_fp16_bits
        ov = qov_val if has_ov else scales_fp16_bits
        n_blk = m * (k_dim // 16)
        grid = ((n_blk + 63) // 64,)
        if already_contiguous:
            _unpack_a16_h4_triton_kernel[grid](
                qquot, qham11, scales_fp16_bits, cws, rp, oc, ov, out,
                M=m, K=k_dim, K_BITS=int(k_bits), GROUP_SIZE=int(group_size),
                USE_H4=1 if rotation == "block_h4" else 0, HAS_OV=has_ov,
                OUT_BF16=1 if target_dtype == torch.bfloat16 else 0, BLOCK_BLK=64,
            )
        else:
            _unpack_a16_h4_triton_kernel[grid](
                qquot.contiguous(),
                qham11.contiguous(),
                scales_fp16_bits.contiguous(),
                cws,
                rp.contiguous(),
                oc.contiguous(),
                ov.contiguous(),
                out,
                M=m,
                K=k_dim,
                K_BITS=int(k_bits),
                GROUP_SIZE=int(group_size),
                USE_H4=1 if rotation == "block_h4" else 0,
                HAS_OV=has_ov,
                OUT_BF16=1 if target_dtype == torch.bfloat16 else 0,
                BLOCK_BLK=64,
            )
        return out, 0

    n_blk = m * (k_dim // 16)
    n_groups = (n_blk + 7) // 8
    raw_h = qham11.reshape(n_groups, 11).to(torch.int64)
    lo44 = raw_h[:, 0] | (raw_h[:, 1] << 8) | (raw_h[:, 2] << 16) | (raw_h[:, 3] << 24) | (raw_h[:, 4] << 32) | ((raw_h[:, 5] & 0x0F) << 40)
    hi44 = ((raw_h[:, 5] >> 4) & 0x0F) | (raw_h[:, 6] << 4) | (raw_h[:, 7] << 12) | (raw_h[:, 8] << 20) | (raw_h[:, 9] << 28) | (raw_h[:, 10] << 36)
    u11 = torch.stack(
        [lo44 & 0x7FF, (lo44 >> 11) & 0x7FF, (lo44 >> 22) & 0x7FF, (lo44 >> 33) & 0x7FF,
         hi44 & 0x7FF, (hi44 >> 11) & 0x7FF, (hi44 >> 22) & 0x7FF, (hi44 >> 33) & 0x7FF],
        dim=1,
    ).reshape(-1)[:n_blk]
    c_bits = _get_codebook_i8(qquot.device).index_select(0, u11).reshape(m, k_dim).to(torch.int32)

    lo_val = -(1 << (k_bits - 1))
    if k_bits == 4:
        r = qquot.to(torch.int16)
        u = torch.empty((m, k_dim), dtype=torch.int16, device=qquot.device)
        u[:, 0::2] = r & 0x0F
        u[:, 1::2] = (r >> 4) & 0x0F
    elif k_bits == 2:
        r = qquot.to(torch.int16)
        u = torch.empty((m, k_dim), dtype=torch.int16, device=qquot.device)
        for j in range(4):
            u[:, j::4] = (r >> (2 * j)) & 0x03
    elif k_bits == 3:
        r = qquot.reshape(m, k_dim // 8, 3).to(torch.int32)
        v24 = r[:, :, 0] | (r[:, :, 1] << 8) | (r[:, :, 2] << 16)
        u = torch.stack([(v24 >> (3 * j)) & 0x07 for j in range(8)], dim=2).reshape(m, k_dim).to(torch.int16)
    else:
        raise ValueError(f"Unsupported SiliQuant k_bits={k_bits}")
    k_int = u + lo_val
    if has_csr_ov:
        rp = qov_rowptr.to(torch.long)
        rows = torch.repeat_interleave(torch.arange(m, dtype=torch.long, device=qquot.device), rp[1:] - rp[:-1])
        k_int[rows, qov_col.to(torch.long)] = qov_val.to(torch.int16)
    y_int = (k_int.to(torch.int32) << 1) + c_bits
    syn = check_a16_syndrome_errors(y_int) if verify_syndrome else 0
    if syn != 0:
        raise ValueError(f"A_16 SECDED syndrome check failed with {syn} errors")
    sc = scales_fp16_bits.view(torch.float16).to(torch.float32)
    wq = (y_int.to(torch.float32).reshape(-1, group_size) * sc.reshape(-1, 1)).reshape(m, k_dim)
    if rotation == "block_h4":
        wq = (wq.reshape(m, -1, 4) @ _get_h4_f32(wq.device)).reshape(m, k_dim)
    if out_buf is not None and out_buf.shape == (m, k_dim) and out_buf.dtype == target_dtype and out_buf.device == qquot.device:
        out_buf.copy_(wq.to(target_dtype))
        return out_buf, syn
    return wq.to(target_dtype), syn


def a16_h4_fused_gemv_b1(
    x_2d: torch.Tensor,
    qquot: torch.Tensor,
    qham11: torch.Tensor,
    scales_fp16_bits: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    k_bits: int,
    rotation: str = "block_h4",
    group_size: int = 128,
    qov_rowptr: torch.Tensor | None = None,
    qov_col: torch.Tensor | None = None,
    qov_val: torch.Tensor | None = None,
    validate_csr: bool = True,
    already_contiguous: bool = False,
) -> torch.Tensor:
    """Fused Triton GEMV for B=1 without BF16 weight materialization."""
    m, k_dim = int(out_features), int(in_features)
    k_bits = _validate_k_bits(k_bits)
    if validate_csr:
        has_csr_ov = _validate_csr_metadata(m, k_dim, qov_rowptr, qov_col, qov_val)
    else:
        has_csr_ov = bool(qov_col is not None and qov_rowptr is not None and qov_val is not None and int(qov_col.numel()) > 0)
    out_dt = x_2d.dtype
    if (
        _HAS_TRITON
        and qquot.is_cuda
        and x_2d.shape[0] == 1
        and rotation == "block_h4"
        and group_size == 128
        and k_dim % 128 == 0
        and k_bits in (2, 3, 4)
        and out_dt in (torch.bfloat16, torch.float32)
    ):
        x_vec = x_2d[0] if (already_contiguous and x_2d.is_contiguous()) else x_2d[0].contiguous()
        cws = _get_codebook_i8(qquot.device)
        out = torch.empty((1, m), dtype=out_dt, device=qquot.device)
        has_ov = 1 if has_csr_ov else 0
        rp = qov_rowptr if has_ov else scales_fp16_bits
        oc = qov_col if has_ov else scales_fp16_bits
        ov = qov_val if has_ov else scales_fp16_bits
        block_m = 4 if m <= 512 else 8
        grid = ((m + block_m - 1) // block_m,)
        if already_contiguous:
            _a16_h4_gemv_b1_triton_kernel[grid](
                x_vec, qquot, qham11, scales_fp16_bits, cws, rp, oc, ov, out[0],
                M=m, K=k_dim, K_BITS=int(k_bits), HAS_OV=has_ov,
                OUT_BF16=1 if out_dt == torch.bfloat16 else 0, BLOCK_M=block_m,
            )
        else:
            _a16_h4_gemv_b1_triton_kernel[grid](
                x_vec,
                qquot.contiguous(),
                qham11.contiguous(),
                scales_fp16_bits.contiguous(),
                cws,
                rp.contiguous(),
                oc.contiguous(),
                ov.contiguous(),
                out[0],
                M=m,
                K=k_dim,
                K_BITS=int(k_bits),
                HAS_OV=has_ov,
                OUT_BF16=1 if out_dt == torch.bfloat16 else 0,
                BLOCK_M=block_m,
            )
        return out
    w, _ = unpack_a16_tensor(
        qquot,
        qham11,
        scales_fp16_bits,
        out_features=m,
        in_features=k_dim,
        k_bits=k_bits,
        rotation=rotation,
        group_size=group_size,
        qov_rowptr=qov_rowptr,
        qov_col=qov_col,
        qov_val=qov_val,
        verify_syndrome=False,
        target_dtype=out_dt,
        validate_csr=False,
    )
    return F.linear(x_2d, w, None)


def dequant_mxfp8_single_expert(
    w_raw: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    deinterleave_dim1: bool,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    sc_exp = w_scale.to(torch.int32) - 127
    scale_f = torch.ldexp(torch.ones_like(sc_exp, dtype=torch.float32), sc_exp)
    wf = w_raw.view(torch.float8_e4m3fn).to(torch.float32)
    out = (wf.reshape(int(wf.shape[0]), -1, 32) * scale_f.unsqueeze(-1)).reshape_as(wf)
    if deinterleave_dim1:
        g, u = out[0::2], out[1::2]
        out = torch.cat([g, u], dim=0)
    return out.to(target_dtype)


class _CpuRamNormedEmbedding(nn.Module):
    """Keeps 883 MiB embed_tokens.weight in CPU RAM while returning embeddings on target GPU.

    Note: forward() executes a synchronous CPU embedding lookup followed by an H2D copy.
    """

    def __init__(self, orig_embed: nn.Module, target_device: torch.device) -> None:
        super().__init__()
        self.register_buffer("weight", orig_embed.weight.detach().to("cpu", dtype=torch.bfloat16))
        self.padding_idx = getattr(orig_embed, "padding_idx", None)
        self.embed_norm = orig_embed.embed_norm.to(device=target_device, dtype=torch.bfloat16)
        self.target_device = target_device
        self._gpu_weight: torch.Tensor | None = None

    def enable_gpu_weight(self, device: torch.device | None = None) -> int:
        dev = _canonical_device(device if device is not None else self.target_device)
        self._gpu_weight = self.weight.to(device=dev, dtype=torch.bfloat16).contiguous()
        return int(self._gpu_weight.nbytes)

    def disable_gpu_weight(self) -> None:
        self._gpu_weight = None

    @property
    def num_embeddings(self) -> int:
        return int(self.weight.shape[0])

    @property
    def embedding_dim(self) -> int:
        return int(self.weight.shape[1])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._gpu_weight is not None and self._gpu_weight.device == input_ids.device:
            return self.embed_norm(F.embedding(input_ids, self._gpu_weight, padding_idx=self.padding_idx))
        emb_cpu = F.embedding(input_ids.to("cpu"), self.weight, padding_idx=self.padding_idx)
        return self.embed_norm(emb_cpu.to(device=self.target_device, dtype=torch.bfloat16))


class SiliquantA16Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, meta: dict) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.k_bits = _validate_k_bits(int(meta["k_bits"]))
        self.group_size = int(meta.get("group_size", 128))
        self.rotation = str(meta.get("rotation", "block_h4"))
        n_blk = (self.out_features * self.in_features) // 16
        qham_bytes = ((n_blk + 7) // 8) * 11
        qquot_cols = (self.in_features * self.k_bits) // 8
        self.register_buffer("qquot", torch.zeros((self.out_features, qquot_cols), dtype=torch.uint8))
        self.register_buffer("qham11", torch.zeros((qham_bytes,), dtype=torch.uint8))
        self.register_buffer("scales_fp16_bits", torch.zeros((self.out_features, self.in_features // self.group_size), dtype=torch.int16))
        if int(meta.get("n_overflow", 0)) > 0:
            n_ov = int(meta["n_overflow"])
            ov_dt = torch.int16 if meta.get("qov_val_dtype") == "int16" else torch.int8
            self.register_buffer("qov_rowptr", torch.zeros((self.out_features + 1,), dtype=torch.int32))
            self.register_buffer("qov_col", torch.zeros((n_ov,), dtype=torch.int16 if self.in_features <= 32767 else torch.int32))
            self.register_buffer("qov_val", torch.zeros((n_ov,), dtype=ov_dt))
        self._csr_validated: bool = False
        self._csr_version_key: tuple | None = None
        self._row_csr_cache: dict[tuple[int, int], tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] = {}
        self._cached_bf16_weight: torch.Tensor | None = None

    def invalidate_csr_cache(self) -> None:
        self._csr_validated = False
        self._csr_version_key = None
        self._row_csr_cache.clear()
        self._cached_bf16_weight = None

    def materialize_bf16_cache(self, device: torch.device | None = None) -> int:
        """Unpack packed A_16 weight once into a resident BF16 tensor for high-VRAM cuBLAS serving."""
        self.validate_csr_once()
        w = self.dequantize(dtype=torch.bfloat16, verify_syndrome=False)
        if device is not None and w.device != _canonical_device(device):
            w = w.to(device=_canonical_device(device))
        self._cached_bf16_weight = w.contiguous()
        return int(self._cached_bf16_weight.nbytes)

    def release_bf16_cache(self) -> None:
        self._cached_bf16_weight = None

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs) -> None:
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        self.invalidate_csr_cache()

    def _csr_fingerprint(self) -> tuple:
        parts = []
        for name in ("qov_rowptr", "qov_col", "qov_val"):
            t = getattr(self, name, None)
            parts.append((id(t), int(t.data_ptr()), str(t.dtype), tuple(t.shape), str(t.device), int(t._version)) if t is not None else None)
        return tuple(parts)

    def validate_csr_once(self) -> None:
        fp = self._csr_fingerprint()
        if self._csr_validated and self._csr_version_key == fp:
            return
        qov_rp = getattr(self, "qov_rowptr", None)
        qov_c = getattr(self, "qov_col", None)
        qov_v = getattr(self, "qov_val", None)
        if any(t is not None for t in (qov_rp, qov_c, qov_v)):
            _validate_csr_metadata(self.out_features, self.in_features, qov_rp, qov_c, qov_v)
        self._row_csr_cache.clear()
        self._csr_version_key = self._csr_fingerprint()
        self._csr_validated = True

    def verify_sample_syndrome(self, max_rows: int = 8) -> int:
        """Verify [16, 11, 4] SECDED syndromes on sampled rows (raises ValueError on error; returns rows verified)."""
        rows_n = min(max(1, int(max_rows)), self.out_features)
        if rows_n <= 0:
            return 0
        _ = self._unpack_rows(0, rows_n, dtype=torch.float32, verify_syndrome=True)
        return rows_n

    def _unpack_rows(self, r0: int, r1: int, dtype: torch.dtype, *, verify_syndrome: bool = False) -> torch.Tensor:
        r0_i, r1_i = int(r0), int(r1)
        if not (0 <= r0_i <= r1_i <= self.out_features):
            raise ValueError(f"Row slice [{r0_i}, {r1_i}) out of bounds for out_features={self.out_features}")
        bpr = self.in_features // 16
        if (r0_i * bpr) % 8 != 0:
            raise ValueError(f"Row slice start r0={r0_i} with bpr={bpr} is not aligned to 8-block qham11 boundary")
        self.validate_csr_once()
        h0 = (r0_i * bpr // 8) * 11
        h1 = ((r1_i * bpr + 7) // 8) * 11
        qov_rp = getattr(self, "qov_rowptr", None)
        ov_rp, ov_c, ov_v = None, None, None
        if qov_rp is not None:
            cached_slice = self._row_csr_cache.get((r0_i, r1_i))
            if cached_slice is None:
                sub_rp = qov_rp[r0_i : r1_i + 1]
                c0 = int(sub_rp[0].item())
                c1 = int(sub_rp[-1].item())
                if c1 > c0:
                    cached_slice = (sub_rp - c0, self.qov_col[c0:c1], self.qov_val[c0:c1])
                else:
                    cached_slice = (None, None, None)
                self._row_csr_cache[(r0_i, r1_i)] = cached_slice
            ov_rp, ov_c, ov_v = cached_slice
        w, _ = unpack_a16_tensor(
            self.qquot[r0_i:r1_i],
            self.qham11[h0:h1],
            self.scales_fp16_bits[r0_i:r1_i],
            out_features=(r1_i - r0_i),
            in_features=self.in_features,
            k_bits=self.k_bits,
            rotation=self.rotation,
            group_size=self.group_size,
            qov_rowptr=ov_rp,
            qov_col=ov_c,
            qov_val=ov_v,
            verify_syndrome=verify_syndrome,
            target_dtype=dtype,
            validate_csr=False,
        )
        return w

    def dequantize(self, dtype: torch.dtype = torch.bfloat16, *, verify_syndrome: bool = True) -> torch.Tensor:
        if not verify_syndrome or self.out_features <= 32768:
            return self._unpack_rows(0, self.out_features, dtype=dtype, verify_syndrome=verify_syndrome)
        chunks = [self._unpack_rows(r0, min(r0 + 32768, self.out_features), dtype=dtype, verify_syndrome=True) for r0 in range(0, self.out_features, 32768)]
        return torch.cat(chunks, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._cached_bf16_weight is not None and self._cached_bf16_weight.device == x.device:
            out = F.linear(x.to(self._cached_bf16_weight.dtype), self._cached_bf16_weight)
            return out.to(x.dtype) if out.dtype != x.dtype else out
        self.validate_csr_once()
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)
        if x_2d.shape[0] == 1 and self.qquot.is_cuda and _HAS_TRITON and self.rotation == "block_h4":
            out = a16_h4_fused_gemv_b1(
                x_2d,
                self.qquot,
                self.qham11,
                self.scales_fp16_bits,
                out_features=self.out_features,
                in_features=self.in_features,
                k_bits=self.k_bits,
                rotation=self.rotation,
                group_size=self.group_size,
                qov_rowptr=getattr(self, "qov_rowptr", None),
                qov_col=getattr(self, "qov_col", None),
                qov_val=getattr(self, "qov_val", None),
                already_contiguous=True,
                validate_csr=False,
            )
            return out.reshape(*orig_shape, self.out_features)
        if self.out_features <= 32768:
            w = self._unpack_rows(0, self.out_features, dtype=x.dtype, verify_syndrome=False)
            return F.linear(x, w, None)
        outs: list[torch.Tensor] = []
        for r0 in range(0, self.out_features, 32768):
            r1 = min(r0 + 32768, self.out_features)
            w_strip = self._unpack_rows(r0, r1, dtype=x.dtype, verify_syndrome=False)
            outs.append(F.linear(x, w_strip, None))
        return torch.cat(outs, dim=-1)


def _align16(n: int) -> int:
    return (n + 15) & ~15


class _PackedExpertStorage(nn.Module):
    """CPU RAM-backed packed siliquant-hf-v1 storage for N_EXPERTS x (out, in)."""

    def __init__(self, num_experts: int, meta: dict) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.out_features = int(meta["out_features"])
        self.in_features = int(meta["in_features"])
        self.k_bits = _validate_k_bits(int(meta["k_bits"]))
        self.group_size = int(meta.get("group_size", 128))
        self.rotation = str(meta.get("rotation", "block_h4"))
        total_rows = self.num_experts * self.out_features
        n_blk_total = (total_rows * self.in_features) // 16
        qham_bytes = ((n_blk_total + 7) // 8) * 11
        qquot_cols = (self.in_features * self.k_bits) // 8
        self.exp_blk = (self.out_features * self.in_features) // 16
        if (self.exp_blk % 8) != 0:
            raise ValueError(f"expert blocks {self.exp_blk} must be divisible by 8")
        self.exp_qham_bytes = (self.exp_blk // 8) * 11
        self.register_buffer("qquot", torch.zeros((total_rows, qquot_cols), dtype=torch.uint8))
        self.register_buffer("qham11", torch.zeros((qham_bytes,), dtype=torch.uint8))
        self.register_buffer("scales_fp16_bits", torch.zeros((total_rows, self.in_features // self.group_size), dtype=torch.int16))
        if int(meta.get("n_overflow", 0)) > 0:
            n_ov = int(meta["n_overflow"])
            ov_dt = torch.int16 if meta.get("qov_val_dtype") == "int16" else torch.int8
            self.register_buffer("qov_rowptr", torch.zeros((total_rows + 1,), dtype=torch.int32))
            self.register_buffer("qov_col", torch.zeros((n_ov,), dtype=torch.int16 if self.in_features <= 32767 else torch.int32))
            self.register_buffer("qov_val", torch.zeros((n_ov,), dtype=ov_dt))
        self._slice_cache: dict[int, tuple[torch.Tensor, ...]] = {}
        self._slice_version_key: tuple | None = None

    def invalidate_slice_cache(self) -> None:
        self._slice_cache.clear()
        self._slice_version_key = None

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs) -> None:
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        self.invalidate_slice_cache()

    def _packed_fingerprint(self) -> tuple:
        parts = []
        for name in ("qquot", "qham11", "scales_fp16_bits", "qov_rowptr", "qov_col", "qov_val"):
            t = getattr(self, name, None)
            parts.append((id(t), int(t.data_ptr()), str(t.dtype), tuple(t.shape), str(t.device), int(t._version)) if t is not None else None)
        return tuple(parts)

    def verify_tuple_sample_syndrome(self, tup: tuple[torch.Tensor | None, ...], max_rows: int = 8, *, validate_csr: bool = False) -> int:
        """Verify [16, 11, 4] SECDED syndromes on sampled head rows of a packed tuple (raises ValueError on error; returns rows verified)."""
        qq, qh, sc, ov_rp, ov_c, ov_v = tup
        if qq is None or qh is None or sc is None:
            return 0
        rows_n = min(max(1, int(max_rows)), self.out_features)
        if rows_n <= 0:
            return 0
        bpr = self.in_features // 16
        h_bytes = ((rows_n * bpr + 7) // 8) * 11
        h_rp, h_c, h_v = None, None, None
        if ov_rp is not None and ov_c is not None and ov_v is not None:
            sub_rp = ov_rp[: rows_n + 1]
            c0 = int(sub_rp[0].item())
            c1 = int(sub_rp[-1].item())
            if c1 > c0:
                h_rp = (sub_rp - c0).contiguous()
                h_c = ov_c[c0:c1]
                h_v = ov_v[c0:c1]
        _, _ = unpack_a16_tensor(
            qq[:rows_n],
            qh[:h_bytes],
            sc[:rows_n],
            out_features=rows_n,
            in_features=self.in_features,
            k_bits=self.k_bits,
            rotation=self.rotation,
            group_size=self.group_size,
            qov_rowptr=h_rp,
            qov_col=h_c,
            qov_val=h_v,
            verify_syndrome=True,
            target_dtype=torch.float32,
            already_contiguous=False,
            validate_csr=(validate_csr and h_rp is not None),
        )
        return rows_n

    def verify_sample_syndrome(self, eid: int = 0, max_rows: int = 8) -> int:
        """Verify [16, 11, 4] SECDED syndromes on sampled expert rows (raises ValueError on error; returns rows verified)."""
        qquot = getattr(self, "qquot", None)
        qham11 = getattr(self, "qham11", None)
        scales = getattr(self, "scales_fp16_bits", None)
        if qquot is None or qham11 is None or scales is None:
            return 0
        rows_n = min(max(1, int(max_rows)), self.out_features)
        if rows_n <= 0:
            return 0
        eid_i = int(eid)
        if not (0 <= eid_i < self.num_experts):
            raise ValueError(f"Expert index eid={eid_i} out of [0, {self.num_experts}) bounds")
        r0 = eid_i * self.out_features
        r1 = r0 + rows_n
        bpr = self.in_features // 16
        h0 = eid_i * self.exp_qham_bytes
        h1 = h0 + ((rows_n * bpr + 7) // 8) * 11
        qov_rp = getattr(self, "qov_rowptr", None)
        qov_c = getattr(self, "qov_col", None)
        qov_v = getattr(self, "qov_val", None)
        ov_rp, ov_c, ov_v = None, None, None
        if qov_rp is not None and qov_c is not None and qov_v is not None:
            sub_rp = qov_rp[r0 : r1 + 1]
            c0 = int(sub_rp[0].item())
            c1 = int(sub_rp[-1].item())
            if c1 > c0:
                ov_rp = (sub_rp - c0).contiguous()
                ov_c = qov_c[c0:c1]
                ov_v = qov_v[c0:c1]
        return self.verify_tuple_sample_syndrome(
            (qquot[r0:r1], qham11[h0:h1], scales[r0:r1], ov_rp, ov_c, ov_v),
            max_rows=rows_n,
            validate_csr=(ov_rp is not None),
        )

    def slice_single_packed(self, eid: int) -> tuple[torch.Tensor, ...]:
        eid_i = int(eid)
        if not (0 <= eid_i < self.num_experts):
            raise ValueError(f"Expert index eid={eid_i} out of [0, {self.num_experts}) bounds")
        fp = self._packed_fingerprint()
        if self._slice_version_key != fp:
            self._slice_cache.clear()
            self._slice_version_key = fp
        cached = self._slice_cache.get(eid_i)
        if cached is not None:
            return cached
        r0 = eid_i * self.out_features
        r1 = r0 + self.out_features
        h0 = eid_i * self.exp_qham_bytes
        h1 = h0 + self.exp_qham_bytes
        qq = self.qquot[r0:r1]
        qh = self.qham11[h0:h1]
        sc = self.scales_fp16_bits[r0:r1]
        qov_rp = getattr(self, "qov_rowptr", None)
        qov_c = getattr(self, "qov_col", None)
        qov_v = getattr(self, "qov_val", None)
        ov_rp, ov_c, ov_v = None, None, None
        if any(t is not None for t in (qov_rp, qov_c, qov_v)):
            if qov_rp is None or qov_c is None or qov_v is None:
                raise ValueError("Partial CSR overflow buffers provided; require all three of (qov_rowptr, qov_col, qov_val)")
            if qov_rp.ndim != 1 or int(qov_rp.shape[0]) != self.num_experts * self.out_features + 1:
                raise ValueError(f"qov_rowptr shape {tuple(qov_rp.shape)} != ({self.num_experts * self.out_features + 1},)")
            sub_rp = qov_rp[r0 : r1 + 1]
            c0 = int(sub_rp[0].item())
            c1 = int(sub_rp[-1].item())
            sub_rp_rel = (sub_rp - c0).contiguous()
            if c0 < 0 or c1 < c0 or c1 > int(qov_c.numel()) or int(qov_c.numel()) != int(qov_v.numel()):
                raise ValueError(f"Invalid expert CSR slice bounds c0={c0}, c1={c1} for eid={eid_i}")
            sub_c = qov_c[c0:c1]
            sub_v = qov_v[c0:c1]
            if _validate_csr_metadata(self.out_features, self.in_features, sub_rp_rel, sub_c, sub_v):
                ov_rp, ov_c, ov_v = sub_rp_rel, sub_c, sub_v
        tup = (qq, qh, sc, ov_rp, ov_c, ov_v)
        self._slice_cache[eid_i] = tup
        return tup

    def unpack_packed_tuple(
        self,
        tup: tuple[torch.Tensor, ...],
        *,
        verify_syndrome: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        out_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qq, qh, sc, ov_rp, ov_c, ov_v = tup
        w, _ = unpack_a16_tensor(
            qq, qh, sc,
            out_features=self.out_features, in_features=self.in_features, k_bits=self.k_bits,
            rotation=self.rotation, group_size=self.group_size,
            qov_rowptr=ov_rp, qov_col=ov_c, qov_val=ov_v,
            verify_syndrome=verify_syndrome, target_dtype=dtype, out_buf=out_buf,
            already_contiguous=True,
            validate_csr=False,
        )
        return w

    def unpack_single(self, eid: int, *, verify_syndrome: bool = False, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return self.unpack_packed_tuple(self.slice_single_packed(eid), verify_syndrome=verify_syndrome, dtype=dtype)


def _pack_expert_pair_to_slab(
    gu_tup: tuple[torch.Tensor, ...],
    dn_tup: tuple[torch.Tensor, ...],
    cpu_buf: torch.Tensor | None,
    *,
    exact_size: bool = False,
) -> tuple[torch.Tensor, list[tuple[int, int, tuple[int, ...], torch.dtype]], list[tuple[int, int, tuple[int, ...], torch.dtype]]]:
    """Copy a pair of packed expert tuples into a 16B-aligned contiguous uint8 slab."""
    specs_gu: list[tuple[torch.Tensor, tuple[int, ...], torch.dtype]] = []
    specs_dn: list[tuple[torch.Tensor, tuple[int, ...], torch.dtype]] = []
    tot_b = 0
    for tup, spec_list in ((gu_tup, specs_gu), (dn_tup, specs_dn)):
        for t in tup:
            if t is None:
                spec_list.append((torch.empty(0), (), torch.uint8))
                continue
            t_u8 = (t if t.is_contiguous() else t.contiguous()).view(torch.uint8).reshape(-1)
            tot_b = _align16(tot_b)
            spec_list.append((t_u8, tuple(t.shape), t.dtype))
            tot_b += int(t_u8.numel())
    tot_b = _align16(tot_b)
    if cpu_buf is None or int(cpu_buf.numel()) < tot_b:
        if exact_size:
            cpu_buf = torch.empty((tot_b,), dtype=torch.uint8)
        else:
            cpu_buf = torch.empty((max(tot_b, 6 * 1024 * 1024),), dtype=torch.uint8, pin_memory=torch.cuda.is_available())
    off = 0
    meta_gu: list[tuple[int, int, tuple[int, ...], torch.dtype]] = []
    meta_dn: list[tuple[int, int, tuple[int, ...], torch.dtype]] = []
    for spec_list, meta_list in ((specs_gu, meta_gu), (specs_dn, meta_dn)):
        for t_u8, shp, dt in spec_list:
            nb = int(t_u8.numel())
            if nb == 0:
                meta_list.append((0, 0, (), dt))
            else:
                off = _align16(off)
                cpu_buf[off : off + nb].copy_(t_u8)
                meta_list.append((off, nb, shp, dt))
                off += nb
    return cpu_buf[:tot_b], meta_gu, meta_dn


def _slab_to_tuples(
    gpu_slab: torch.Tensor,
    meta_gu: list[tuple[int, int, tuple[int, ...], torch.dtype]],
    meta_dn: list[tuple[int, int, tuple[int, ...], torch.dtype]],
) -> tuple[tuple[torch.Tensor | None, ...], tuple[torch.Tensor | None, ...]]:
    out_lists: list[list[torch.Tensor | None]] = [[], []]
    for idx_m, meta_list in enumerate((meta_gu, meta_dn)):
        for off, nb, shp, dt in meta_list:
            if nb == 0:
                out_lists[idx_m].append(None)
            else:
                out_lists[idx_m].append(gpu_slab[off : off + nb].view(dt).reshape(shp))
    return tuple(out_lists[0]), tuple(out_lists[1])


class GlobalHyst2Pool:
    """Global byte-capped HYST_2 3x-loop-weighted pool + shadow LRU + async H2D prefetch."""

    def __init__(
        self,
        *,
        max_vram_bytes: int = 4000 * 1024 * 1024,
        min_ontime_steps: int = 4,
        theta_hi: float = 1.50,
    ) -> None:
        self.max_vram_bytes = int(max_vram_bytes)
        self.min_ontime_steps = max(1, int(min_ontime_steps))
        self.theta_hi = float(theta_hi)
        self.hot_pool: dict[tuple[int, int], tuple[torch.Tensor, tuple, tuple, int]] = {}
        self._hot_by_layer: dict[int, set[int]] = {}
        self.used_bytes = 0
        self.scores: dict[tuple[int, int], float] = {}
        self._scores_by_layer: dict[int, dict[int, float]] = {}
        self.last_touch_tick: dict[tuple[int, int], int] = {}
        self.ontime: dict[tuple[int, int], int] = {}
        self._admit_tick: dict[tuple[int, int], int] = {}
        self.global_tick = 0
        self._evict_cand_cache: list[tuple[float, tuple[int, int]]] = []
        self._evict_cache_tick: int = -100

        self.hits = 0
        self.misses = 0
        self.swaps = 0
        self.kirchhoff_imbalance = 0

        self.lru_shadow: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.lru_used_bytes = 0
        self.lru_swaps = 0
        self.lru_hits = 0

        self.device: torch.device | None = None
        self.prefetch_stream: torch.cuda.Stream | None = None
        self._pinned_ring: list[torch.Tensor] = []
        self._gpu_ring: list[torch.Tensor] = []
        self._dma_events: list[torch.cuda.Event] = []
        self._gpu_use_events: list[torch.cuda.Event] = []
        self._ring_cursor: int = 0
        self._shared_scratch: tuple[torch.Tensor, torch.Tensor] | None = None

    def bind_cuda(self, device: torch.device, inter_dim: int, hidden_dim: int) -> None:
        dev = _canonical_device(device)
        if self.device is not None and self.device != dev:
            self.clear_cuda(reset_stats=True)
        self.device = dev
        if dev.type == "cuda":
            if self.prefetch_stream is None:
                self.prefetch_stream = torch.cuda.Stream(device=dev)
            if not self._pinned_ring:
                self._pinned_ring = [torch.empty((6 * 1024 * 1024,), dtype=torch.uint8, pin_memory=True) for _ in range(16)]
            if not self._gpu_ring:
                self._gpu_ring = [torch.empty((6 * 1024 * 1024,), dtype=torch.uint8, device=dev) for _ in range(16)]
            if not self._dma_events:
                self._dma_events = [torch.cuda.Event() for _ in range(16)]
            if not self._gpu_use_events:
                self._gpu_use_events = [torch.cuda.Event() for _ in range(16)]
            self._ring_cursor = 0
            need_scratch = (
                self._shared_scratch is None
                or self._shared_scratch[0].device != dev
                or tuple(self._shared_scratch[0].shape) != (2 * int(inter_dim), int(hidden_dim))
                or tuple(self._shared_scratch[1].shape) != (int(hidden_dim), int(inter_dim))
            )
            if need_scratch:
                sc_gu = torch.empty((2 * int(inter_dim), int(hidden_dim)), dtype=torch.bfloat16, device=dev)
                sc_dn = torch.empty((int(hidden_dim), int(inter_dim)), dtype=torch.bfloat16, device=dev)
                self._shared_scratch = (sc_gu, sc_dn)

    def step_layer(self, lid: int, active_counts: dict[int, int], total_tokens: int, loop_mult: int) -> None:
        self.global_tick += 1
        ontime = self.ontime
        for eid in self._hot_by_layer.get(lid, ()):
            key = (lid, eid)
            ontime[key] = ontime.get(key, 0) + 1
        l_scores = self._scores_by_layer.get(lid)
        if l_scores is None:
            l_scores = {}
            self._scores_by_layer[lid] = l_scores
        else:
            scores = self.scores
            for eid, val in l_scores.items():
                nv = val * 0.985
                l_scores[eid] = nv
                scores[(lid, eid)] = nv
        delta_w = 0.015 * float(loop_mult) / float(max(1, total_tokens))
        scores = self.scores
        ltt = self.last_touch_tick
        gt = self.global_tick
        for eid, cnt in active_counts.items():
            nv = l_scores.get(eid, 0.0) + delta_w * float(cnt)
            l_scores[eid] = nv
            key = (lid, eid)
            scores[key] = nv
            ltt[key] = gt

    def record_shadow_lru(self, key: tuple[int, int], req_bytes: int) -> None:
        if key in self.lru_shadow:
            self.lru_hits += 1
            self.lru_shadow.move_to_end(key)
            return
        while self.lru_used_bytes + req_bytes > self.max_vram_bytes and self.lru_shadow:
            _ev_k, ev_b = self.lru_shadow.popitem(last=False)
            self.lru_used_bytes -= ev_b
        if self.lru_used_bytes + req_bytes <= self.max_vram_bytes:
            self.lru_shadow[key] = req_bytes
            self.lru_used_bytes += req_bytes
            self.lru_swaps += 1

    def _effective_utility(self, key: tuple[int, int], byte_size: int) -> float:
        age = max(0, self.global_tick - self.last_touch_tick.get(key, self.global_tick))
        stale_factor = 1.0 / (1.0 + 0.025 * float(age))
        return (self.scores.get(key, 0.0) * stale_factor) / (float(max(byte_size, 1)) / 1e6)

    def _admit_commit(
        self,
        key: tuple[int, int],
        gpu_slab_view: torch.Tensor,
        meta_gu: list[tuple[int, int, tuple[int, ...], torch.dtype]],
        meta_dn: list[tuple[int, int, tuple[int, ...], torch.dtype]],
        req_b: int,
    ) -> None:
        perm = gpu_slab_view.clone()
        p_gu, p_dn = _slab_to_tuples(perm, meta_gu, meta_dn)
        old_entry = self.hot_pool.get(key)
        if old_entry is not None:
            self.used_bytes -= old_entry[3]
        self.hot_pool[key] = (perm, p_gu, p_dn, req_b)
        self._hot_by_layer.setdefault(key[0], set()).add(key[1])
        self.ontime[key] = 0
        self._admit_tick[key] = self.global_tick
        self.used_bytes += req_b
        self.swaps += 1
        self._evict_cand_cache.clear()

    def maybe_admit(
        self,
        key: tuple[int, int],
        gpu_slab_view: torch.Tensor,
        meta_gu: list[tuple[int, int, tuple[int, ...], torch.dtype]],
        meta_dn: list[tuple[int, int, tuple[int, ...], torch.dtype]],
    ) -> None:
        if key in self.hot_pool:
            return
        req_b = int(gpu_slab_view.numel())
        if req_b > self.max_vram_bytes:
            return
        if self.used_bytes + req_b <= self.max_vram_bytes:
            self._admit_commit(key, gpu_slab_view, meta_gu, meta_dn, req_b)
        else:
            gt = self.global_tick
            ltt = self.last_touch_tick
            scores = self.scores
            ontime = self.ontime
            admit_tick = self._admit_tick
            mo = self.min_ontime_steps
            mo_global = mo * 8
            new_u = (scores.get(key, 0.0) / (1.0 + 0.025 * float(max(0, gt - ltt.get(key, gt))))) / (float(max(req_b, 1)) / 1e6)
            use_cache = len(self.hot_pool) > 128
            if use_cache and self._evict_cand_cache and (gt - self._evict_cache_tick) < 16:
                min_u, _ = self._evict_cand_cache[0]
                if new_u < self.theta_hi * min_u:
                    return
                elig_pairs = [(u, vk) for u, vk in self._evict_cand_cache if vk in self.hot_pool]
            else:
                elig_pairs = []
                for vk, entry in self.hot_pool.items():
                    if ontime.get(vk, 0) >= mo or (gt - admit_tick.get(vk, gt)) >= mo_global:
                        age = max(0, gt - ltt.get(vk, gt))
                        u_vk = (scores.get(vk, 0.0) / (1.0 + 0.025 * float(age))) / (float(max(entry[3], 1)) / 1e6)
                        elig_pairs.append((u_vk, vk))
                if not elig_pairs:
                    self._evict_cand_cache = []
                    self._evict_cache_tick = gt
                    return
                elig_pairs.sort(key=lambda item: (item[0], item[1][0], item[1][1]))
                if use_cache:
                    self._evict_cand_cache = elig_pairs[:32]
                    self._evict_cache_tick = gt

            if not elig_pairs:
                return
            vics: list[tuple[int, int]] = []
            max_vic_u = 0.0
            freed = self.max_vram_bytes - self.used_bytes
            for u_vk, vk in elig_pairs:
                if u_vk > max_vic_u:
                    max_vic_u = u_vk
                vics.append(vk)
                freed += self.hot_pool[vk][3]
                if freed >= req_b:
                    break
            if freed >= req_b and vics and new_u >= self.theta_hi * max_vic_u:
                for vk in vics:
                    old_entry = self.hot_pool.pop(vk)
                    hl = self._hot_by_layer.get(vk[0])
                    if hl is not None:
                        hl.discard(vk[1])
                    self.used_bytes -= old_entry[3]
                    self.ontime.pop(vk, None)
                    self._admit_tick.pop(vk, None)
                    del old_entry
                self._evict_cand_cache.clear()
                self._admit_commit(key, gpu_slab_view, meta_gu, meta_dn, req_b)
        if self.used_bytes > self.max_vram_bytes:
            self.kirchhoff_imbalance += 1

    def reset_stats(self, *, clear_pool: bool = False) -> None:
        """Reset telemetry counters; pass clear_pool=True to also flush hot/LRU caches."""
        self.hits = 0
        self.misses = 0
        self.swaps = 0
        self.lru_swaps = 0
        self.lru_hits = 0
        self.kirchhoff_imbalance = 0
        if clear_pool:
            for k in list(self.hot_pool):
                del self.hot_pool[k]
            self.hot_pool.clear()
            self._hot_by_layer.clear()
            self._scores_by_layer.clear()
            self.scores.clear()
            self.last_touch_tick.clear()
            self._evict_cand_cache.clear()
            self.used_bytes = 0
            self.ontime.clear()
            self._admit_tick.clear()
            self.lru_shadow.clear()
            self.lru_used_bytes = 0
            self.global_tick = 0
            self._evict_cache_tick = -100

    def get_stats(self) -> dict[str, int | float]:
        tot = self.hits + self.misses
        chatter_cut = (1.0 - float(self.swaps) / float(self.lru_swaps)) if self.lru_swaps > 0 else 0.0
        exact_sum = sum(v[3] for v in self.hot_pool.values())
        imb = self.kirchhoff_imbalance + (1 if exact_sum != self.used_bytes else 0)
        return {
            "hits": self.hits,
            "misses": self.misses,
            "swaps": self.swaps,
            "lru_swaps": self.lru_swaps,
            "chatter_cut_frac": round(chatter_cut, 6),
            "kirchhoff_imbalance": imb,
            "hot_slots_used": len(self.hot_pool),
            "used_vram_bytes": self.used_bytes,
            "max_vram_bytes": self.max_vram_bytes,
            "hit_rate": round(self.hits / float(max(tot, 1)), 6),
        }

    def clear_cuda(self, *, reset_stats: bool = True) -> None:
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.current_stream(self.device).synchronize()
            if self.prefetch_stream is not None:
                self.prefetch_stream.synchronize()
        self._pinned_ring.clear()
        self._gpu_ring.clear()
        self._dma_events.clear()
        self._gpu_use_events.clear()
        self._ring_cursor = 0
        self._shared_scratch = None
        self.prefetch_stream = None
        self.device = None
        if reset_stats:
            self.reset_stats(clear_pool=True)
        else:
            for k in list(self.hot_pool):
                del self.hot_pool[k]
            self.hot_pool.clear()
            self._hot_by_layer.clear()
            self._scores_by_layer.clear()
            self.scores.clear()
            self.last_touch_tick.clear()
            self._evict_cand_cache.clear()
            self.used_bytes = 0
            self.ontime.clear()
            self._admit_tick.clear()
            self.lru_shadow.clear()
            self.lru_used_bytes = 0
            self.global_tick = 0
            self._evict_cache_tick = -100


class SiliquantInkling2MoEExperts(nn.Module):
    """Drop-in Global HYST_2 + Async H2D Prefetch + Fused Triton MoE execution."""

    def __init__(
        self,
        config,
        layer_idx: int,
        meta_gu: dict | None,
        meta_dn: dict | None,
        *,
        is_mxfp8_native: bool = False,
        global_pool: GlobalHyst2Pool | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.num_experts = int(config.n_routed_experts)
        self.hidden_dim = int(config.hidden_size)
        self.inter_dim = int(getattr(config, "moe_intermediate_size", getattr(config, "intermediate_size", 1152)))
        self.act_fn = Inkling2LoopSoftcappedSwiGLU(config)
        self.is_mxfp8_native = bool(is_mxfp8_native)
        self.loop_mult = 3 if (6 <= self.layer_idx < 18) else 1
        self.global_pool = global_pool if global_pool is not None else GlobalHyst2Pool()
        self._expert_slabs: list[torch.Tensor] | None = None
        self._expert_meta: list[tuple[list, list]] | None = None
        self._cached_bf16_gu: torch.Tensor | None = None
        self._cached_bf16_dn: torch.Tensor | None = None
        if self.is_mxfp8_native:
            self.register_buffer("mxfp8_w13_weight", torch.zeros((self.num_experts, 2 * self.inter_dim, self.hidden_dim), dtype=torch.uint8))
            self.register_buffer("mxfp8_w13_weight_scale", torch.zeros((self.num_experts, 2 * self.inter_dim, self.hidden_dim // 32), dtype=torch.uint8))
            self.register_buffer("mxfp8_w2_weight", torch.zeros((self.num_experts, self.hidden_dim, self.inter_dim), dtype=torch.uint8))
            self.register_buffer("mxfp8_w2_weight_scale", torch.zeros((self.num_experts, self.hidden_dim, self.inter_dim // 32), dtype=torch.uint8))
        else:
            if meta_gu is None or meta_dn is None:
                raise ValueError("meta_gu and meta_dn required for packed SiliquantInkling2MoEExperts")
            self.gate_up_proj = _PackedExpertStorage(self.num_experts, meta_gu)
            self.down_proj = _PackedExpertStorage(self.num_experts, meta_dn)

    def build_contiguous_slabs_inplace(self) -> None:
        """Optional explicit helper to pre-pack CPU buffers into contiguous per-expert slabs (clears state_dict buffers)."""
        if self.is_mxfp8_native or self._expert_slabs is not None:
            return
        if getattr(self.gate_up_proj, "qquot", None) is None:
            return
        slabs: list[torch.Tensor] = []
        metas: list[tuple[list, list]] = []
        for eid in range(self.num_experts):
            gu_tup = self.gate_up_proj.slice_single_packed(eid)
            dn_tup = self.down_proj.slice_single_packed(eid)
            slab_e, m_gu, m_dn = _pack_expert_pair_to_slab(gu_tup, dn_tup, None, exact_size=True)
            slabs.append(slab_e)
            metas.append((m_gu, m_dn))
        self._expert_slabs = slabs
        self._expert_meta = metas
        self.gate_up_proj._slice_cache.clear()
        self.down_proj._slice_cache.clear()
        for sub_p in (self.gate_up_proj, self.down_proj):
            for b_name in list(sub_p._buffers.keys()):
                sub_p._buffers[b_name] = None

    def unpack_expert0_syndrome(self, dtype: torch.dtype = torch.float32) -> None:
        if self.is_mxfp8_native:
            return
        if self._expert_slabs is not None and self._expert_meta is not None:
            p_gu, p_dn = _slab_to_tuples(self._expert_slabs[0], *self._expert_meta[0])
            _ = self.gate_up_proj.unpack_packed_tuple(p_gu, verify_syndrome=True, dtype=dtype)
            _ = self.down_proj.unpack_packed_tuple(p_dn, verify_syndrome=True, dtype=dtype)
        else:
            _ = self.gate_up_proj.unpack_single(0, verify_syndrome=True, dtype=dtype)
            _ = self.down_proj.unpack_single(0, verify_syndrome=True, dtype=dtype)

    def materialize_bf16_cache(self, device: torch.device) -> int:
        """Unpack all packed experts once into resident BF16 tensors on ``device`` (zero re-quantization)."""
        if self.is_mxfp8_native:
            return 0
        dev = _canonical_device(device)
        gu_buf = torch.empty((self.num_experts, 2 * self.inter_dim, self.hidden_dim), dtype=torch.bfloat16, device=dev)
        dn_buf = torch.empty((self.num_experts, self.hidden_dim, self.inter_dim), dtype=torch.bfloat16, device=dev)
        for eid in range(self.num_experts):
            if self._expert_slabs is not None and self._expert_meta is not None:
                slab_dev = self._expert_slabs[eid].to(device=dev)
                p_gu, p_dn = _slab_to_tuples(slab_dev, *self._expert_meta[eid])
            else:
                raw_gu = self.gate_up_proj.slice_single_packed(eid)
                raw_dn = self.down_proj.slice_single_packed(eid)
                p_gu = tuple(t.to(device=dev) if t is not None else None for t in raw_gu)
                p_dn = tuple(t.to(device=dev) if t is not None else None for t in raw_dn)
            self.gate_up_proj.unpack_packed_tuple(p_gu, verify_syndrome=False, dtype=torch.bfloat16, out_buf=gu_buf[eid])
            self.down_proj.unpack_packed_tuple(p_dn, verify_syndrome=False, dtype=torch.bfloat16, out_buf=dn_buf[eid])
        self._cached_bf16_gu = gu_buf
        self._cached_bf16_dn = dn_buf
        return int(gu_buf.nbytes + dn_buf.nbytes)

    def release_bf16_cache(self) -> None:
        self._cached_bf16_gu = None
        self._cached_bf16_dn = None

    def _exec_expert_tensors(
        self,
        cur_x: torch.Tensor,
        p_gu: tuple,
        p_dn: tuple,
        pool: GlobalHyst2Pool,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if cur_x.shape[0] == 1 and cur_x.is_cuda and _HAS_TRITON:
            gu = a16_h4_fused_gemv_b1(
                cur_x,
                p_gu[0], p_gu[1], p_gu[2],
                out_features=self.gate_up_proj.out_features,
                in_features=self.gate_up_proj.in_features,
                k_bits=self.gate_up_proj.k_bits,
                rotation=self.gate_up_proj.rotation,
                group_size=self.gate_up_proj.group_size,
                qov_rowptr=p_gu[3], qov_col=p_gu[4], qov_val=p_gu[5],
                already_contiguous=True,
                validate_csr=False,
            )
            g, u = gu.chunk(2, dim=-1)
            mid = self.act_fn(g, u)
            return a16_h4_fused_gemv_b1(
                mid,
                p_dn[0], p_dn[1], p_dn[2],
                out_features=self.down_proj.out_features,
                in_features=self.down_proj.in_features,
                k_bits=self.down_proj.k_bits,
                rotation=self.down_proj.rotation,
                group_size=self.down_proj.group_size,
                qov_rowptr=p_dn[3], qov_col=p_dn[4], qov_val=p_dn[5],
                already_contiguous=True,
                validate_csr=False,
            )
        sc_gu = pool._shared_scratch[0] if (pool._shared_scratch is not None and pool._shared_scratch[0].device == cur_x.device and pool._shared_scratch[0].dtype == dtype) else None
        sc_dn = pool._shared_scratch[1] if (pool._shared_scratch is not None and pool._shared_scratch[1].device == cur_x.device and pool._shared_scratch[1].dtype == dtype) else None
        w_gu = self.gate_up_proj.unpack_packed_tuple(p_gu, verify_syndrome=False, dtype=dtype, out_buf=sc_gu)
        gu = F.linear(cur_x, w_gu)
        g, u = gu.chunk(2, dim=-1)
        mid = self.act_fn(g, u)
        w_dn = self.down_proj.unpack_packed_tuple(p_dn, verify_syndrome=False, dtype=dtype, out_buf=sc_dn)
        return F.linear(mid, w_dn)

    def _stage_and_enqueue_miss(
        self,
        eid: int,
        pool: GlobalHyst2Pool,
        device: torch.device,
        busy_slots: set[int] | None = None,
    ) -> tuple[torch.Tensor, list, list, int]:
        n_ring = len(pool._gpu_ring)
        slot_idx = -1
        if n_ring > 0:
            busy = busy_slots or set()
            start_c = pool._ring_cursor % n_ring
            for offset in range(n_ring):
                cand = (start_c + offset) % n_ring
                if cand not in busy:
                    slot_idx = cand
                    pool._ring_cursor = (cand + 1) % n_ring
                    break
        if slot_idx >= 0 and device.type == "cuda" and pool._dma_events and slot_idx < len(pool._dma_events):
            pool._dma_events[slot_idx].synchronize()
        if self._expert_slabs is not None and self._expert_meta is not None:
            slab_src = self._expert_slabs[eid]
            m_gu, m_dn = self._expert_meta[eid]
            tot_b = int(slab_src.numel())
            if device.type != "cuda":
                return slab_src, m_gu, m_dn, slot_idx
            if slot_idx >= 0 and pool._pinned_ring and slot_idx < len(pool._pinned_ring):
                if int(pool._pinned_ring[slot_idx].numel()) < tot_b:
                    pool._pinned_ring[slot_idx] = torch.empty((tot_b,), dtype=torch.uint8, pin_memory=True)
                slab_cpu = pool._pinned_ring[slot_idx][:tot_b]
                slab_cpu.copy_(slab_src)
            else:
                slab_cpu = slab_src
        else:
            gu_tup = self.gate_up_proj.slice_single_packed(eid)
            dn_tup = self.down_proj.slice_single_packed(eid)
            cpu_buf = pool._pinned_ring[slot_idx] if (slot_idx >= 0 and pool._pinned_ring and slot_idx < len(pool._pinned_ring)) else None
            slab_cpu, m_gu, m_dn = _pack_expert_pair_to_slab(gu_tup, dn_tup, cpu_buf, exact_size=(slot_idx < 0))
            tot_b = int(slab_cpu.numel())
            if device.type != "cuda":
                return slab_cpu, m_gu, m_dn, slot_idx
            if slot_idx >= 0 and pool._pinned_ring and slot_idx < len(pool._pinned_ring) and int(pool._pinned_ring[slot_idx].numel()) < tot_b:
                pool._pinned_ring[slot_idx] = slab_cpu
        if slot_idx >= 0 and pool._gpu_ring and slot_idx < len(pool._gpu_ring):
            if int(pool._gpu_ring[slot_idx].numel()) < tot_b:
                pool._gpu_ring[slot_idx] = torch.empty((tot_b,), dtype=torch.uint8, device=device)
            gpu_view = pool._gpu_ring[slot_idx][:tot_b]
            stream = pool.prefetch_stream if pool.prefetch_stream is not None else torch.cuda.current_stream(device)
            with torch.cuda.stream(stream):
                if pool._gpu_use_events and slot_idx < len(pool._gpu_use_events):
                    stream.wait_event(pool._gpu_use_events[slot_idx])
                gpu_view.copy_(slab_cpu, non_blocking=True)
                if pool._dma_events and slot_idx < len(pool._dma_events):
                    pool._dma_events[slot_idx].record(stream)
            return gpu_view, m_gu, m_dn, slot_idx
        gpu_view = slab_cpu.to(device=device)
        return gpu_view, m_gu, m_dn, -1

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        pool = self.global_pool
        dev = hidden_states.device
        dt = hidden_states.dtype

        if (
            self._cached_bf16_gu is not None
            and self._cached_bf16_dn is not None
            and self._cached_bf16_gu.device == dev
        ):
            b_sz, k_top = int(top_k_index.shape[0]), int(top_k_index.shape[1])
            x_bf16 = hidden_states.to(torch.bfloat16)
            gu_w = self._cached_bf16_gu
            dn_w = self._cached_bf16_dn
            if b_sz == 1:
                eids = top_k_index[0].tolist()
                valid_pos = [p for p, e in enumerate(eids) if int(e) < self.num_experts]
                if not valid_pos:
                    return torch.zeros_like(hidden_states)
                w_valid = top_k_weights[0].float().index_select(0, torch.tensor(valid_pos, dtype=torch.long, device=dev)).unsqueeze(-1)
                gu_all = torch.cat([F.linear(x_bf16, gu_w[int(eids[p])]) for p in valid_pos], dim=0)
                g, u = gu_all.chunk(2, dim=-1)
                mid_all = self.act_fn(g, u).to(torch.bfloat16)
                out_all = torch.cat([F.linear(mid_all[i : i + 1], dn_w[int(eids[p])]) for i, p in enumerate(valid_pos)], dim=0).float() * w_valid
                return out_all.sum(dim=0, keepdim=True).to(dt)
            flat_eids = top_k_index.reshape(-1)
            order = torch.argsort(flat_eids, stable=True)
            sorted_eids_t = flat_eids[order]
            counts_all_list = torch.bincount(sorted_eids_t, minlength=self.num_experts + 1).tolist()
            n_valid = int(flat_eids.numel()) - int(counts_all_list[self.num_experts])
            if n_valid == 0:
                return torch.zeros_like(hidden_states)
            valid_order = order[:n_valid]
            tok_order = torch.div(valid_order, k_top, rounding_mode="floor")
            w_valid = top_k_weights.reshape(-1).float().index_select(0, valid_order).unsqueeze(-1)
            x_valid = x_bf16.index_select(0, tok_order)
            nz_eids = [eid for eid in range(self.num_experts) if counts_all_list[eid] > 0]
            nz_counts = [counts_all_list[eid] for eid in nz_eids]
            x_chunks = torch.split(x_valid, nz_counts, dim=0)
            gu_all = torch.cat([F.linear(x_c, gu_w[eid]) for eid, x_c in zip(nz_eids, x_chunks)], dim=0)
            g, u = gu_all.chunk(2, dim=-1)
            mid_all = self.act_fn(g, u).to(torch.bfloat16)
            mid_chunks = torch.split(mid_all, nz_counts, dim=0)
            out_all = torch.cat([F.linear(m_c, dn_w[eid]) for eid, m_c in zip(nz_eids, mid_chunks)], dim=0).float() * w_valid
            out_slot = torch.zeros((b_sz * k_top, int(hidden_states.shape[-1])), dtype=torch.float32, device=dev)
            out_slot.index_copy_(0, valid_order, out_all)
            return out_slot.view(b_sz, k_top, -1).sum(dim=1).to(dt)

        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)

        if hidden_states.shape[0] == 1:
            eids = top_k_index[0].tolist()
            w_list = top_k_weights[0].float().tolist()
            counts: dict[int, int] = {}
            pos_map: dict[int, list[int]] = {}
            for pos_i, eid in enumerate(eids):
                if eid == self.num_experts:
                    continue
                counts[eid] = counts.get(eid, 0) + 1
                pos_map.setdefault(eid, []).append(pos_i)
            pool.step_layer(self.layer_idx, counts, 1, self.loop_mult)

            hits: list[int] = []
            misses: list[int] = []
            for eid in pos_map:
                if (self.layer_idx, eid) in pool.hot_pool:
                    hits.append(eid)
                else:
                    misses.append(eid)

            if self.is_mxfp8_native:
                for eid in pos_map:
                    w13_r = self.mxfp8_w13_weight[eid].to(dev)
                    w13_s = self.mxfp8_w13_weight_scale[eid].to(dev)
                    w2_r = self.mxfp8_w2_weight[eid].to(dev)
                    w2_s = self.mxfp8_w2_weight_scale[eid].to(dev)
                    w_gu = dequant_mxfp8_single_expert(w13_r, w13_s, deinterleave_dim1=True, target_dtype=dt)
                    w_dn = dequant_mxfp8_single_expert(w2_r, w2_s, deinterleave_dim1=False, target_dtype=dt)
                    gu = F.linear(hidden_states, w_gu)
                    g, u = gu.chunk(2, dim=-1)
                    out = F.linear(self.act_fn(g, u), w_dn)
                    out_f32 = out[0].float()
                    for p_i in pos_map[eid]:
                        final_hidden_states[0].add_(out_f32, alpha=float(w_list[p_i]))
                return final_hidden_states.to(dt)

            sorted_eids = sorted(pos_map)
            misses = [eid for eid in sorted_eids if (self.layer_idx, eid) not in pool.hot_pool]
            chunk_sz = max(len(pool._gpu_ring) // 2, 1)
            cur_stream = torch.cuda.current_stream(dev) if dev.type == "cuda" else None
            miss_cursor = 0
            ready_misses: dict[int, tuple[torch.Tensor, list, list, int, bool]] = {}

            def _prefetch_b1_batch() -> None:
                nonlocal miss_cursor
                batch_eids = misses[miss_cursor : miss_cursor + chunk_sz]
                miss_cursor += len(batch_eids)
                busy = {v[3] for v in ready_misses.values() if v[3] >= 0}
                for m_eid in batch_eids:
                    gv, mg, md, s_idx = self._stage_and_enqueue_miss(m_eid, pool, dev, busy_slots=busy)
                    if s_idx >= 0:
                        busy.add(s_idx)
                    ready_misses[m_eid] = (gv, mg, md, s_idx, False)

            if misses:
                _prefetch_b1_batch()

            for eid in sorted_eids:
                key = (self.layer_idx, eid)
                if eid not in ready_misses and key in pool.hot_pool:
                    _slab, p_gu, p_dn, req_b = pool.hot_pool[key]
                    pool.hits += 1
                    pool.record_shadow_lru(key, req_b)
                    out = self._exec_expert_tensors(hidden_states, p_gu, p_dn, pool, dt)
                    out_f32 = out[0].float()
                    for p_i in pos_map[eid]:
                        final_hidden_states[0].add_(out_f32, alpha=float(w_list[p_i]))
                else:
                    if eid not in ready_misses:
                        busy = {v[3] for v in ready_misses.values() if v[3] >= 0}
                        gv_d, mg_d, md_d, si_d = self._stage_and_enqueue_miss(eid, pool, dev, busy_slots=busy)
                        ready_misses[eid] = (gv_d, mg_d, md_d, si_d, si_d < 0)
                    gv, mg, md, s_idx, waited = ready_misses.pop(eid)
                    if not waited and s_idx >= 0 and cur_stream is not None and pool.prefetch_stream is not None:
                        cur_stream.wait_stream(pool.prefetch_stream)
                        for rem_k, rem_v in list(ready_misses.items()):
                            ready_misses[rem_k] = (rem_v[0], rem_v[1], rem_v[2], rem_v[3], True)
                    req_b = int(gv.numel())
                    pool.misses += 1
                    pool.record_shadow_lru(key, req_b)
                    p_gu, p_dn = _slab_to_tuples(gv, mg, md)
                    out = self._exec_expert_tensors(hidden_states, p_gu, p_dn, pool, dt)
                    out_f32 = out[0].float()
                    for p_i in pos_map[eid]:
                        final_hidden_states[0].add_(out_f32, alpha=float(w_list[p_i]))
                    pool.maybe_admit(key, gv, mg, md)
                    if s_idx >= 0 and cur_stream is not None and pool._gpu_use_events and s_idx < len(pool._gpu_use_events):
                        pool._gpu_use_events[s_idx].record(cur_stream)
                    if not ready_misses and miss_cursor < len(misses):
                        _prefetch_b1_batch()
            return final_hidden_states.to(dt)

        with torch.no_grad():
            k_top = int(top_k_index.shape[1])
            flat_eids = top_k_index.reshape(-1)
            order = torch.argsort(flat_eids, stable=True)
            sorted_eids_t = flat_eids[order]
            counts_all = torch.bincount(sorted_eids_t, minlength=self.num_experts + 1)
            counts_all_list = counts_all.tolist()
            tok_order = torch.div(order, k_top, rounding_mode="floor")
            k_order = order.remainder(k_top)
            tok_chunks = torch.split(tok_order, counts_all_list)
            k_chunks = torch.split(k_order, counts_all_list)
        hit_eids = [eid for eid in range(self.num_experts) if counts_all_list[eid] > 0]
        counts = {eid: int(counts_all_list[eid]) for eid in hit_eids}
        pool.step_layer(self.layer_idx, counts, int(hidden_states.shape[0]), self.loop_mult)

        if self.is_mxfp8_native:
            for eid in hit_eids:
                top_k_pos = k_chunks[eid]
                token_idx = tok_chunks[eid]
                cur_x = hidden_states[token_idx]
                w13_r = self.mxfp8_w13_weight[eid].to(dev)
                w13_s = self.mxfp8_w13_weight_scale[eid].to(dev)
                w2_r = self.mxfp8_w2_weight[eid].to(dev)
                w2_s = self.mxfp8_w2_weight_scale[eid].to(dev)
                w_gu = dequant_mxfp8_single_expert(w13_r, w13_s, deinterleave_dim1=True, target_dtype=dt)
                w_dn = dequant_mxfp8_single_expert(w2_r, w2_s, deinterleave_dim1=False, target_dtype=dt)
                gu = F.linear(cur_x, w_gu)
                g, u = gu.chunk(2, dim=-1)
                out = F.linear(self.act_fn(g, u), w_dn) * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out.to(torch.float32))
            return final_hidden_states.to(dt)

        misses_b = [eid for eid in hit_eids if (self.layer_idx, eid) not in pool.hot_pool]
        chunk_sz = max(len(pool._gpu_ring) // 2, 1)
        cur_stream = torch.cuda.current_stream(dev) if dev.type == "cuda" else None
        miss_cursor_b = 0
        ready_misses_b: dict[int, tuple[torch.Tensor, list, list, int, bool]] = {}

        def _prefetch_batch() -> None:
            nonlocal miss_cursor_b
            batch_eids = misses_b[miss_cursor_b : miss_cursor_b + chunk_sz]
            miss_cursor_b += len(batch_eids)
            busy = {v[3] for v in ready_misses_b.values() if v[3] >= 0}
            for m_eid in batch_eids:
                gv, mg, md, s_idx = self._stage_and_enqueue_miss(m_eid, pool, dev, busy_slots=busy)
                if s_idx >= 0:
                    busy.add(s_idx)
                ready_misses_b[m_eid] = (gv, mg, md, s_idx, False)

        if misses_b:
            _prefetch_batch()

        for eid in hit_eids:
            top_k_pos = k_chunks[eid]
            token_idx = tok_chunks[eid]
            cur_x = hidden_states[token_idx]
            key = (self.layer_idx, eid)
            if eid not in ready_misses_b and key in pool.hot_pool:
                _slab, p_gu, p_dn, req_b = pool.hot_pool[key]
                pool.hits += 1
                pool.record_shadow_lru(key, req_b)
                out = self._exec_expert_tensors(cur_x, p_gu, p_dn, pool, dt) * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out.to(torch.float32))
            else:
                if eid not in ready_misses_b:
                    busy = {v[3] for v in ready_misses_b.values() if v[3] >= 0}
                    gv_d, mg_d, md_d, si_d = self._stage_and_enqueue_miss(eid, pool, dev, busy_slots=busy)
                    ready_misses_b[eid] = (gv_d, mg_d, md_d, si_d, si_d < 0)
                gv, mg, md, s_idx, waited = ready_misses_b.pop(eid)
                if not waited and s_idx >= 0 and cur_stream is not None and pool.prefetch_stream is not None:
                    cur_stream.wait_stream(pool.prefetch_stream)
                    for rem_k, rem_v in list(ready_misses_b.items()):
                        ready_misses_b[rem_k] = (rem_v[0], rem_v[1], rem_v[2], rem_v[3], True)
                req_b = int(gv.numel())
                pool.misses += 1
                pool.record_shadow_lru(key, req_b)
                p_gu, p_dn = _slab_to_tuples(gv, mg, md)
                out = self._exec_expert_tensors(cur_x, p_gu, p_dn, pool, dt) * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out.to(torch.float32))
                pool.maybe_admit(key, gv, mg, md)
                if s_idx >= 0 and cur_stream is not None and pool._gpu_use_events and s_idx < len(pool._gpu_use_events):
                    pool._gpu_use_events[s_idx].record(cur_stream)
                if not ready_misses_b and miss_cursor_b < len(misses_b):
                    _prefetch_batch()

        return final_hidden_states.to(dt)


DEFAULT_SCHMITT_PAC_CONFIG: dict[str, Any] = {
    "theta_low": 0.26,
    "theta_high": 0.50,
    "ema_alpha": 0.25,
    "delta_max": 0.20,
    "r": 4,
    "dwell_required": 3,
    "min_chunks": 192,
    "hysteresis": True,
}

_SCHMITT_SELF_CHECK_RE = re.compile(
    r"\b(wait|re-check|recheck|double-check|double check|let me check|"
    r"actually|hold on|let me verify|verify again|check again|recalculate|"
    r"one more time|let's check|to be sure|make sure|wait a second|hmm)\b",
    re.IGNORECASE,
)

_SCHMITT_ANSWER_CAND_RE = re.compile(
    r"\b(so the answer is|therefore.*=\s*-?\d+|final answer|"
    r"total is\s*-?\d+|answer\s*[:=]\s*-?\d+)\b",
    re.IGNORECASE,
)

_SCHMITT_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_SCHMITT_CLAUSE_SPLIT_RE = re.compile(r"[.!?\n;]+")
_SCHMITT_WS_RE = re.compile(r"\s+")


class SchmittPACController:
    """Dual-threshold hysteretic Schmitt-trigger coupled to 1:r:r^2 PAC cadence.

    Formal minimum-dwell guarantee:
      With thresholds ``0 < theta_low < theta_high < 1`` and step-bounded hazard update
      ``|s_{t+1} - s_t| <= delta_max`` (enforced by clamping each EMA step), any upward
      transition from ``<= theta_low`` to ``>= theta_high`` requires at least
      ``D_min = ceil((theta_high - theta_low) / delta_max)`` updates.
      Cutoff latches only after ``dwell_required`` consecutive ``r``-scale PAC ticks
      in HIGH state AND after ``min_chunks`` thinking tokens have elapsed.
    """

    def __init__(
        self,
        theta_low: float = 0.26,
        theta_high: float = 0.50,
        ema_alpha: float = 0.25,
        delta_max: float = 0.20,
        r: int = 4,
        dwell_required: int = 3,
        min_chunks: int = 192,
        hysteresis: bool = True,
    ) -> None:
        if not (0.0 < float(theta_low) < float(theta_high) < 1.0):
            raise ValueError(
                f"Require 0 < theta_low ({theta_low}) < theta_high ({theta_high}) < 1"
            )
        if not (0.0 < float(delta_max) <= 1.0):
            raise ValueError(f"Require 0 < delta_max ({delta_max}) <= 1")
        if not (0.0 < float(ema_alpha) <= 1.0):
            raise ValueError(f"Require 0 < ema_alpha ({ema_alpha}) <= 1")
        if int(r) < 2:
            raise ValueError(f"PAC ratio r must be >= 2, got {r}")
        if int(dwell_required) < 1:
            raise ValueError(f"dwell_required must be >= 1, got {dwell_required}")
        if int(min_chunks) < 0:
            raise ValueError(f"min_chunks must be >= 0, got {min_chunks}")

        self.theta_low = float(theta_low)
        self.theta_high = float(theta_high)
        self.ema_alpha = float(ema_alpha)
        self.delta_max = float(delta_max)
        self.r = int(r)
        self.r2 = int(r * r)
        self.dwell_required = int(dwell_required)
        self.min_chunks = int(min_chunks)
        self.hysteresis = bool(hysteresis)
        self.min_dwell_theorem = int(math.ceil((self.theta_high - self.theta_low) / self.delta_max))
        self.reset()

    def reset(self) -> None:
        self.chunk_idx = 0
        self.text_parts: list[str] = []
        self._full_text: str = ""
        self.fast_score = 0.0
        self.med_score = 0.0
        self.slow_score = 0.0
        self.hazard = 0.0
        self.state = 0
        self.state_flips = 0
        self.high_dwell_streak = 0
        self.latched_cutoff = False
        self.cutoff_chunk: int | None = None
        self.last_low_step: int = 0
        self.dwell_violations: int = 0
        self.peak_hazard: float = 0.0
        self.seen_answer_candidate = False
        self.hazard_trace_sampled: list[float] = []

    def _compute_fast(self) -> float:
        """Fast scale (every 1 token): rolling 4-gram & 6-gram repetition over last 90 words."""
        w = _SCHMITT_WORD_RE.findall(self._full_text[-1400:].lower())[-90:]
        n = len(w)
        if n < 12:
            return 0.0
        g4 = [tuple(w[i : i + 4]) for i in range(n - 3)]
        rep4 = 1.0 - (len(set(g4)) / float(len(g4)))
        g6 = [tuple(w[i : i + 6]) for i in range(n - 5)]
        rep6 = 1.0 - (len(set(g6)) / float(len(g6)))
        return min(1.0, 1.35 * rep4 + 0.85 * rep6)

    def _compute_medium(self) -> float:
        """Medium scale (every r tokens): self-check cycling density + repeated clause check."""
        full = self._full_text
        tail = full[-1600:]
        sc_count = len(_SCHMITT_SELF_CHECK_RE.findall(full))
        sc_tail = len(_SCHMITT_SELF_CHECK_RE.findall(tail))
        clauses = [
            _SCHMITT_WS_RE.sub(" ", c.strip().lower())
            for c in _SCHMITT_CLAUSE_SPLIT_RE.split(tail)
            if len(c.strip()) >= 14
        ]
        if len(clauses) >= 4:
            clause_rep = 1.0 - (len(set(clauses)) / float(len(clauses)))
        else:
            clause_rep = 0.0
        if not self.seen_answer_candidate and _SCHMITT_ANSWER_CAND_RE.search(full):
            self.seen_answer_candidate = True
        sc_pressure = min(1.0, sc_count / 6.0) * 0.65 + min(1.0, sc_tail / 4.0) * 0.35
        return min(1.0, 0.70 * sc_pressure + 0.65 * clause_rep)

    def _compute_slow(self) -> float:
        """Slow scale (every r^2 tokens): novelty collapse & post-candidate looping pressure."""
        words = _SCHMITT_WORD_RE.findall(self._full_text.lower())
        n = len(words)
        if n < 48:
            return 0.0
        recent = words[-32:]
        prior = set(words[:-32])
        if not prior:
            return 0.0
        novelty = sum(1 for w in recent if w not in prior) / float(len(recent))
        stagnation = max(0.0, min(1.0, 1.0 - 2.0 * novelty))
        budget_p = 0.0
        if self.chunk_idx >= self.min_chunks:
            if self.seen_answer_candidate:
                budget_p = min(1.0, (self.chunk_idx - self.min_chunks) / 160.0)
            else:
                budget_p = min(0.75, (self.chunk_idx - self.min_chunks) / 360.0)
        return min(1.0, 0.55 * stagnation + 0.55 * budget_p)

    def step(self, delta_text: str) -> dict[str, Any]:
        self.chunk_idx += 1
        self.text_parts.append(delta_text)
        self._full_text += delta_text

        self.fast_score = self._compute_fast()
        if self.chunk_idx % self.r == 0:
            self.med_score = self._compute_medium()
        if self.chunk_idx % self.r2 == 0:
            self.slow_score = self._compute_slow()

        raw_hazard = min(1.0, max(0.0, 0.35 * self.fast_score + 0.40 * self.med_score + 0.35 * self.slow_score))
        ema_target = (1.0 - self.ema_alpha) * self.hazard + self.ema_alpha * raw_hazard
        delta = ema_target - self.hazard
        if delta > self.delta_max:
            delta = self.delta_max
        elif delta < -self.delta_max:
            delta = -self.delta_max
        self.hazard = min(1.0, max(0.0, self.hazard + delta))
        if self.hazard > self.peak_hazard:
            self.peak_hazard = self.hazard

        prev_state = self.state
        if self.hysteresis:
            if self.state == 0 and self.hazard >= self.theta_high:
                steps_since_low = self.chunk_idx - self.last_low_step
                if steps_since_low < self.min_dwell_theorem:
                    self.dwell_violations += 1
                self.state = 1
            elif self.state == 1 and self.hazard <= self.theta_low:
                self.state = 0
            if self.hazard <= self.theta_low:
                self.last_low_step = self.chunk_idx
        else:
            self.state = 1 if self.hazard >= self.theta_high else 0

        if self.state != prev_state:
            self.state_flips += 1

        if self.chunk_idx % self.r == 0:
            if self.state == 1:
                self.high_dwell_streak += 1
            else:
                self.high_dwell_streak = 0
            if self.chunk_idx % self.r2 == 0:
                self.hazard_trace_sampled.append(round(self.hazard, 4))

        if (
            not self.latched_cutoff
            and self.chunk_idx >= self.min_chunks
            and self.state == 1
            and self.high_dwell_streak >= self.dwell_required
        ):
            self.latched_cutoff = True
            self.cutoff_chunk = self.chunk_idx

        return {
            "chunk_idx": self.chunk_idx,
            "hazard": self.hazard,
            "state": self.state,
            "latched_cutoff": self.latched_cutoff,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "total_chunks": self.chunk_idx,
            "peak_hazard": round(self.peak_hazard, 5),
            "final_hazard": round(self.hazard, 5),
            "state_flips": self.state_flips,
            "latched_cutoff": self.latched_cutoff,
            "cutoff_chunk": self.cutoff_chunk,
            "dwell_violations": self.dwell_violations,
            "min_dwell_theorem": self.min_dwell_theorem,
            "seen_answer_candidate": self.seen_answer_candidate,
            "hazard_trace_r2": self.hazard_trace_sampled[:40],
        }


def _set_dotted_module(root: nn.Module, dotted_path: str, replacement: nn.Module) -> None:
    parts = dotted_path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    setattr(parent, parts[-1], replacement)


class SiliquantInkling2ForConditionalGeneration(Inkling2LoopForConditionalGeneration):
    config_class = SiliquantInkling2Config

    def __init__(self, config: SiliquantInkling2Config) -> None:
        super().__init__(config)
        if not getattr(config, "siliquant_include_vision", False):
            self.model.vision_tower = None
            self.input_modalities = ("text",)
            self.model.input_modalities = ("text",)
        layer_map = getattr(config, "siliquant_layer_map", {}) or {}
        hyst_cfg = getattr(config, "hyst2_cache_config", {}) or {}
        max_vram_b = int(hyst_cfg.get("packed_expert_vram_budget_bytes", 4000 * 1024 * 1024))
        min_ontime = int(hyst_cfg.get("min_ontime_steps", 4))
        theta_hi = float(hyst_cfg.get("theta_hi", 1.50))
        self.hyst2_pool = GlobalHyst2Pool(
            max_vram_bytes=max_vram_b,
            min_ontime_steps=min_ontime,
            theta_hi=theta_hi,
        )

        for _raw_k, meta in layer_map.items():
            hf_mod = meta.get("hf_module")
            if not hf_mod or "num_experts" in meta or meta.get("format") == "mxfp8_native":
                continue
            _set_dotted_module(self, hf_mod, SiliquantA16Linear(meta["in_features"], meta["out_features"], meta))

        num_layers = int(getattr(config.text_config, "num_hidden_layers", 24))
        for lid in range(num_layers):
            mxfp8_key = f"model.language_model.layers.{lid}.mlp.experts.mxfp8"
            gu_key = f"model.language_model.layers.{lid}.mlp.experts.gate_up_proj"
            dn_key = f"model.language_model.layers.{lid}.mlp.experts.down_proj"
            if mxfp8_key in layer_map:
                _set_dotted_module(
                    self,
                    f"model.language_model.layers.{lid}.mlp.experts",
                    SiliquantInkling2MoEExperts(
                        config.text_config, lid, None, None,
                        is_mxfp8_native=True, global_pool=self.hyst2_pool,
                    ),
                )
            elif gu_key in layer_map and dn_key in layer_map:
                _set_dotted_module(
                    self,
                    f"model.language_model.layers.{lid}.mlp.experts",
                    SiliquantInkling2MoEExperts(
                        config.text_config, lid, layer_map[gu_key], layer_map[dn_key],
                        is_mxfp8_native=False, global_pool=self.hyst2_pool,
                    ),
                )

    def get_image_features(self, pixel_values: torch.Tensor, image_grid_thw: torch.LongTensor, **kwargs):
        if self.model.vision_tower is None:
            raise ValueError(
                "This SilInkling checkpoint is a text-only quantized release (siliquant_include_vision=False); "
                "image inputs are not supported."
            )
        return super().get_image_features(pixel_values, image_grid_thw, **kwargs)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict | None = None,
        **kwargs,
    ):
        if self.model.vision_tower is None and (
            pixel_values is not None
            or image_grid_thw is not None
            or (mm_encoder_outputs is not None and any(v is not None for v in (mm_encoder_outputs.values() if isinstance(mm_encoder_outputs, dict) else [mm_encoder_outputs])))
            or any(kwargs.get(k) is not None for k in ("pixel_values_videos", "video_grid_thw", "image_embeds", "video_embeds"))
        ):
            raise ValueError(
                "This SilInkling checkpoint is a text-only quantized release (siliquant_include_vision=False); "
                "multimodal image/video inputs are not supported."
            )
        return super().forward(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    def set_loop_num_passes(self, num_passes: int) -> None:
        val = int(num_passes)
        if val < 1:
            raise ValueError(f"num_passes ({val}) must be at least 1.")
        lm_cfg = self.model.language_model.config
        lm_cfg.loop_num_passes = val
        self.config.text_config.loop_num_passes = val
        for cfg_obj in (lm_cfg, self.config.text_config):
            lc = getattr(cfg_obj, "loop_config", None)
            if isinstance(lc, dict):
                lc["num_passes"] = val
            elif lc is not None and hasattr(lc, "num_passes"):
                lc.num_passes = val

    def verify_load_syndrome_sample(self) -> int:
        """Verify load-time [16, 11, 4] SECDED syndromes across every linear and MoE bank (raises ValueError on error; returns rows verified)."""
        total_rows = 0
        for mod in self.modules():
            if isinstance(mod, SiliquantA16Linear) and mod.out_features >= 1:
                total_rows += mod.verify_sample_syndrome(max_rows=8)
            elif isinstance(mod, SiliquantInkling2MoEExperts) and not mod.is_mxfp8_native:
                if mod._expert_slabs is not None and mod._expert_meta is not None and len(mod._expert_slabs) > 0:
                    p_gu, p_dn = _slab_to_tuples(mod._expert_slabs[0], *mod._expert_meta[0])
                    if mod.gate_up_proj is not None:
                        total_rows += mod.gate_up_proj.verify_tuple_sample_syndrome(p_gu, max_rows=8)
                    if mod.down_proj is not None:
                        total_rows += mod.down_proj.verify_tuple_sample_syndrome(p_dn, max_rows=8)
                else:
                    if mod.gate_up_proj is not None and getattr(mod.gate_up_proj, "qquot", None) is not None:
                        total_rows += mod.gate_up_proj.verify_sample_syndrome(eid=0, max_rows=8)
                    if mod.down_proj is not None and getattr(mod.down_proj, "qquot", None) is not None:
                        total_rows += mod.down_proj.verify_sample_syndrome(eid=0, max_rows=8)
        return total_rows

    def to_hyst2_cuda(
        self,
        device: torch.device | str = "cuda:0",
        *,
        verify_syndrome_sample: bool = True,
        max_vram_bytes: int | None = None,
    ) -> "SiliquantInkling2ForConditionalGeneration":
        dev = _canonical_device(torch.device(device))
        if max_vram_bytes is not None:
            mb = int(max_vram_bytes)
            if mb <= 0:
                raise ValueError(f"max_vram_bytes must be positive, got {mb}")
            self.hyst2_pool.max_vram_bytes = mb
        keep_fp32 = tuple(getattr(self, "_keep_in_fp32_modules_strict", []))

        def _move_subtree(mod: nn.Module, prefix: str) -> None:
            for p_name, param in mod.named_parameters():
                full_p = f"{prefix}.{p_name}" if prefix else p_name
                if param.is_floating_point():
                    dt = torch.float32 if any(k in full_p for k in keep_fp32) else torch.bfloat16
                    param.data = param.data.to(device=dev, dtype=dt)
                else:
                    param.data = param.data.to(device=dev)
            for b_name, buf in mod.named_buffers():
                full_b = f"{prefix}.{b_name}" if prefix else b_name
                if buf.is_floating_point():
                    dt = torch.float32 if (buf.dtype == torch.float32 or any(k in full_b for k in keep_fp32)) else torch.bfloat16
                    buf.data = buf.data.to(device=dev, dtype=dt)
                else:
                    buf.data = buf.data.to(device=dev)

        def _move_recursive(mod: nn.Module, prefix: str) -> None:
            if isinstance(mod, SiliquantInkling2MoEExperts):
                mod.cpu()
                return
            if isinstance(mod, _CpuRamNormedEmbedding):
                mod.target_device = dev
                mod.embed_norm.to(device=dev, dtype=torch.bfloat16)
                return
            if isinstance(mod, SiliquantA16Linear):
                mod.validate_csr_once()
            children = list(mod.named_children())
            if not children:
                _move_subtree(mod, prefix)
                return
            for p_name, param in mod.named_parameters(recurse=False):
                full_p = f"{prefix}.{p_name}" if prefix else p_name
                dt = torch.float32 if any(k in full_p for k in keep_fp32) else torch.bfloat16
                param.data = param.data.to(device=dev, dtype=dt) if param.is_floating_point() else param.data.to(device=dev)
            for b_name, buf in mod.named_buffers(recurse=False):
                full_b = f"{prefix}.{b_name}" if prefix else b_name
                if buf.is_floating_point():
                    dt = torch.float32 if (buf.dtype == torch.float32 or any(k in full_b for k in keep_fp32)) else torch.bfloat16
                    buf.data = buf.data.to(device=dev, dtype=dt)
                else:
                    buf.data = buf.data.to(device=dev)
            for c_name, child in children:
                if child is None:
                    continue
                _move_recursive(child, f"{prefix}.{c_name}" if prefix else c_name)

        lm = self.model.language_model
        if not isinstance(lm.embed_tokens, _CpuRamNormedEmbedding):
            lm.embed_tokens = _CpuRamNormedEmbedding(lm.embed_tokens, dev)
        else:
            lm.embed_tokens.target_device = dev
        lm.embed_tokens.embed_norm.to(device=dev, dtype=torch.bfloat16)

        t_cfg = self.config.text_config
        inter_dim = int(getattr(t_cfg, "moe_intermediate_size", getattr(t_cfg, "intermediate_size", 1152)))
        self.hyst2_pool.bind_cuda(dev, inter_dim, int(t_cfg.hidden_size))
        _ = _get_codebook_i8(dev)
        _ = _get_h4_f32(dev)

        for top_name, top_child in self.named_children():
            if top_child is None:
                continue
            if top_name == "model":
                for m_name, m_child in top_child.named_children():
                    if m_child is None or m_name == "vision_tower":
                        continue
                    _move_recursive(m_child, f"model.{m_name}")
            else:
                _move_recursive(top_child, top_name)

        if verify_syndrome_sample:
            self.verify_load_syndrome_sample()
        return self

    def reset_hyst2_stats(self, *, clear_pool: bool = False) -> None:
        self.hyst2_pool.reset_stats(clear_pool=clear_pool)

    def get_hyst2_stats(self) -> dict[str, int | float]:
        return self.hyst2_pool.get_stats()

    def _attach_fast_short_conv_decode(self) -> int:
        self._restore_fast_short_conv_decode()
        orig_list: list[tuple[nn.Module, Any]] = []
        for mod in self.modules():
            if (
                type(mod).__name__ == "Inkling2LoopShortConvolution"
                and hasattr(mod, "conv1d")
                and hasattr(mod, "conv_idx")
                and hasattr(mod, "layer_idx")
                and hasattr(mod, "conv_kernel_size")
            ):
                orig_fwd = mod.forward
                inv_scale = 1.0 / math.sqrt(int(mod.conv_kernel_size) + 1)

                def _make_fast(m_ref: Any, orig_ref: Any, scale_val: float):
                    def _fast_fwd(
                        hidden_states: torch.Tensor,
                        dynamic_input: torch.Tensor | None = None,
                        cache: Any = None,
                        conv_mask: torch.Tensor | None = None,
                        cache_offset: int = 0,
                        **kwargs: Any,
                    ) -> torch.Tensor:
                        if cache is not None and int(hidden_states.shape[1]) == 1 and "past_key_values" not in kwargs:
                            cache_layer_idx = int(m_ref.layer_idx) + int(cache_offset)
                            conv_state = cache.get_conv_state(cache_layer_idx, state_idx=m_ref.conv_idx)
                            if conv_state is not None and not cache.is_recording_past(cache_layer_idx):
                                input_dtype = hidden_states.dtype
                                x_f = hidden_states.float()
                                residual = x_f
                                if conv_mask is not None:
                                    x_f = x_f * conv_mask[:, :, None].to(x_f.dtype)
                                x_t = x_f.transpose(1, 2)
                                w_2d = m_ref.conv1d.weight.squeeze(1)
                                b = m_ref.conv1d.bias
                                state_len = int(conv_state.shape[-1])
                                k_size = int(w_2d.shape[-1])
                                if state_len == k_size:
                                    win = torch.cat((conv_state[:, :, 1:], x_t.to(w_2d.dtype)), dim=-1)
                                    conv_state.copy_(win)
                                else:
                                    full_new = torch.cat((conv_state, x_t.to(w_2d.dtype)), dim=-1)
                                    conv_state.copy_(full_new[:, :, -state_len:])
                                    win = full_new[:, :, -k_size:]
                                y = (win.float() * w_2d.float().unsqueeze(0)).sum(dim=-1)
                                if b is not None:
                                    y = y + b.float().unsqueeze(0)
                                y = y.to(w_2d.dtype).float().unsqueeze(1)
                                out_h = (y + residual) * scale_val
                                return out_h.to(dtype=input_dtype)
                        return orig_ref(
                            hidden_states,
                            dynamic_input=dynamic_input,
                            cache=cache,
                            conv_mask=conv_mask,
                            cache_offset=cache_offset,
                            **kwargs,
                        )

                    return _fast_fwd

                mod.forward = _make_fast(mod, orig_fwd, inv_scale)  # type: ignore[method-assign]
                orig_list.append((mod, orig_fwd))
            elif (
                type(mod).__name__ == "Inkling2LoopDynamicShortConvolution"
                and hasattr(mod, "static_weight")
                and hasattr(mod, "weight_proj")
                and hasattr(mod, "conv_idx")
                and hasattr(mod, "layer_idx")
                and hasattr(mod, "conv_kernel_size")
                and hasattr(mod, "num_heads")
            ):
                orig_fwd = mod.forward
                dyn_denom = math.sqrt(2 * int(mod.conv_kernel_size) + 1)

                def _make_fast_dyn(m_ref: Any, orig_ref: Any, denom_val: float):
                    def _fast_dyn_fwd(
                        hidden_states: torch.Tensor,
                        dynamic_input: torch.Tensor,
                        cache: Any = None,
                        conv_mask: torch.Tensor | None = None,
                        cache_offset: int = 0,
                        **kwargs: Any,
                    ) -> torch.Tensor:
                        if (
                            cache is not None
                            and int(hidden_states.shape[1]) == 1
                            and "past_key_values" not in kwargs
                            and kwargs.get("seq_idx") is None
                        ):
                            cache_layer_idx = int(m_ref.layer_idx) + int(cache_offset)
                            conv_state = cache.get_conv_state(cache_layer_idx, state_idx=m_ref.conv_idx)
                            if conv_state is not None and not cache.is_recording_past(cache_layer_idx):
                                input_dtype = hidden_states.dtype
                                b_sz, _s_len, h_sz = hidden_states.shape
                                k_size = int(m_ref.conv_kernel_size)
                                n_heads = int(m_ref.num_heads)
                                dyn_w = m_ref.weight_proj(dynamic_input).float().view(b_sz, n_heads, 1, k_size)
                                weights = m_ref.static_weight.float().T.view(1, n_heads, -1, k_size) + dyn_w
                                x_f = hidden_states.float()
                                residual = x_f
                                if conv_mask is not None:
                                    x_f = x_f * conv_mask[:, :, None].to(x_f.dtype)
                                x_t = x_f.transpose(1, 2)
                                state_len = int(conv_state.shape[-1])
                                if state_len == k_size:
                                    win = torch.cat((conv_state[:, :, 1:], x_t.to(conv_state.dtype)), dim=-1)
                                    conv_state.copy_(win)
                                else:
                                    full_new = torch.cat((conv_state, x_t.to(conv_state.dtype)), dim=-1)
                                    conv_state.copy_(full_new[:, :, -state_len:])
                                    if int(full_new.shape[-1]) < k_size:
                                        full_new = F.pad(full_new, (k_size - int(full_new.shape[-1]), 0))
                                    win = full_new[:, :, -k_size:]
                                win_lag = win.flip(-1).float().view(b_sz, n_heads, -1, k_size)
                                y = (win_lag * weights).sum(dim=-1).reshape(b_sz, 1, h_sz)
                                out_h = (y + residual) / denom_val
                                return out_h.to(dtype=input_dtype)
                        return orig_ref(
                            hidden_states,
                            dynamic_input,
                            cache=cache,
                            conv_mask=conv_mask,
                            cache_offset=cache_offset,
                            **kwargs,
                        )

                    return _fast_dyn_fwd

                mod.forward = _make_fast_dyn(mod, orig_fwd, dyn_denom)  # type: ignore[method-assign]
                orig_list.append((mod, orig_fwd))
        self._orig_sconv_forwards = orig_list
        return len(orig_list)

    def _restore_fast_short_conv_decode(self) -> None:
        orig_list = getattr(self, "_orig_sconv_forwards", None)
        if orig_list:
            for mod, orig_fwd in orig_list:
                mod.forward = orig_fwd  # type: ignore[method-assign]
            self._orig_sconv_forwards = []

    def enable_resident_bf16_cache(
        self,
        device: str | torch.device = "cuda",
        *,
        min_vram_gib: float = 60.0,
        fast_short_conv: bool = True,
    ) -> dict[str, int | float]:
        """Unpack packed A_16 weights once into resident BF16 GPU memory for high-VRAM (>=64 GiB) serving.

        Preserves all packed A_16 buffers untouched (zero re-quantization) and frees the packed
        HYST_2 GPU pool while active. Call ``disable_resident_bf16_cache()`` to return to packed mode.
        """
        dev = _canonical_device(torch.device(device))
        if dev.type == "cuda" and float(min_vram_gib) > 0.0:
            total_gib = float(torch.cuda.get_device_properties(dev).total_memory) / (1024.0 ** 3)
            if total_gib < float(min_vram_gib):
                raise RuntimeError(
                    f"enable_resident_bf16_cache requires >= {min_vram_gib:.1f} GiB VRAM (found {total_gib:.1f} GiB); "
                    "use to_hyst2_cuda() for packed low-VRAM execution."
                )
        self.hyst2_pool.clear_cuda(reset_stats=False)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        total_bytes = 0
        n_moe = 0
        n_dense = 0
        lm = self.model.language_model
        if isinstance(lm.embed_tokens, _CpuRamNormedEmbedding):
            total_bytes += lm.embed_tokens.enable_gpu_weight(dev)

        for mod in self.modules():
            if isinstance(mod, SiliquantInkling2MoEExperts) and not mod.is_mxfp8_native:
                total_bytes += mod.materialize_bf16_cache(dev)
                n_moe += 1
            elif isinstance(mod, SiliquantA16Linear) and mod.qquot.device == dev:
                total_bytes += mod.materialize_bf16_cache(dev)
                n_dense += 1

        n_sconv = self._attach_fast_short_conv_decode() if fast_short_conv else 0

        return {
            "n_moe_layers_cached": n_moe,
            "n_dense_linears_cached": n_dense,
            "n_short_conv_fastpath": n_sconv,
            "cache_gib": round(total_bytes / (1024.0 ** 3), 3),
        }

    def disable_resident_bf16_cache(self) -> None:
        """Release resident BF16 weight caches and restore packed HYST_2 / Triton execution."""
        self._restore_fast_short_conv_decode()
        lm = getattr(getattr(self, "model", None), "language_model", None)
        if lm is not None and isinstance(getattr(lm, "embed_tokens", None), _CpuRamNormedEmbedding):
            lm.embed_tokens.disable_gpu_weight()
        for mod in self.modules():
            if isinstance(mod, SiliquantInkling2MoEExperts):
                mod.release_bf16_cache()
            elif isinstance(mod, SiliquantA16Linear):
                mod.release_bf16_cache()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def release_cuda_caches(self) -> None:
        self.disable_resident_bf16_cache()
        self.hyst2_pool.clear_cuda(reset_stats=False)
        _CODEBOOK_CACHE.clear()
        _H4_CACHE.clear()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def _resolve_special_tid(self, tokenizer: Any, token_str: str, fallback: int) -> int:
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            tid = tokenizer.convert_tokens_to_ids(token_str)
            if isinstance(tid, int) and tid >= 0:
                return tid
        return int(fallback)

    @torch.inference_mode()
    def generate_with_schmitt_pac(
        self,
        tokenizer: Any,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 640,
        answer_max_tokens: int = 96,
        enable_schmitt_pac: bool = True,
        schmitt_pac_config: dict[str, Any] | None = None,
        eos_token_id: int | list[int] | tuple[int, ...] | None = None,
        thinking_token_id: int | None = None,
        text_token_id: int | None = None,
        end_message_token_id: int | None = None,
        message_model_token_id: int | None = None,
    ) -> dict[str, Any]:
        """Single-stream greedy B=1 decode with optional native KV-cache Schmitt-PAC cutoff.

        When ``enable_schmitt_pac=True`` and the thinking channel latches a loop/stall
        cutoff, injects ``[<|end_message|>, <|message_model|>, <|content_text|>]``
        directly into the live KV cache (zero re-prefill, single continuous stream)
        and decodes up to ``answer_max_tokens`` final answer tokens.
        """
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2 or int(input_ids.shape[0]) != 1:
            raise ValueError(
                f"generate_with_schmitt_pac requires input_ids of shape [1, seq_len], got {tuple(input_ids.shape) if torch.is_tensor(input_ids) else type(input_ids).__name__}"
            )
        max_new = int(max_new_tokens)
        ans_max = int(answer_max_tokens)
        if max_new < 1 or ans_max < 1:
            raise ValueError(f"max_new_tokens ({max_new}) and answer_max_tokens ({ans_max}) must be >= 1")

        thinking_tid = (
            int(thinking_token_id)
            if thinking_token_id is not None
            else self._resolve_special_tid(tokenizer, "<|content_thinking|>", 200008)
        )
        text_tid = (
            int(text_token_id)
            if text_token_id is not None
            else self._resolve_special_tid(tokenizer, "<|content_text|>", 200004)
        )
        end_msg_tid = (
            int(end_message_token_id)
            if end_message_token_id is not None
            else self._resolve_special_tid(tokenizer, "<|end_message|>", 200010)
        )
        msg_model_tid = (
            int(message_model_token_id)
            if message_model_token_id is not None
            else self._resolve_special_tid(tokenizer, "<|message_model|>", 200001)
        )

        raw_eos = eos_token_id
        if raw_eos is None:
            raw_eos = getattr(getattr(self, "generation_config", None), "eos_token_id", None)
        if raw_eos is None:
            raw_eos = getattr(self.config, "eos_token_id", None)
        if raw_eos is None:
            raw_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, (list, tuple, set)):
            eos_ids = {int(x) for x in raw_eos if x is not None}
        elif raw_eos is not None:
            eos_ids = {int(raw_eos)}
        else:
            eos_ids = {200006}

        special_ctrl_ids = {thinking_tid, text_tid, end_msg_tid, msg_model_tid} | eos_ids

        merged_cfg = dict(DEFAULT_SCHMITT_PAC_CONFIG)
        cfg_from_model = getattr(self.config, "schmitt_pac_config", None)
        if isinstance(cfg_from_model, dict):
            for k, v in cfg_from_model.items():
                if k in merged_cfg:
                    merged_cfg[k] = v
        if isinstance(schmitt_pac_config, dict):
            for k, v in schmitt_pac_config.items():
                if k in merged_cfg:
                    merged_cfg[k] = v
        controller = SchmittPACController(**merged_cfg)

        dev = input_ids.device
        t0 = time.monotonic()

        out = self(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        cache = getattr(out, "cache", None)
        if cache is None:
            cache = getattr(out, "past_key_values", None)
        next_logits = out.logits

        generated_ids: list[int] = []
        thinking_ids: list[int] = []
        answer_ids: list[int] = []
        thinking_chunks: list[str] = []
        in_thinking = False
        in_text = False
        ended_eos = False
        controller_triggered = False
        cutoff_token_idx: int | None = None
        ans_steps_run = 0

        for step_idx in range(max_new):
            tid = int(torch.argmax(next_logits[0, -1, :]).item())
            generated_ids.append(tid)
            if tid in eos_ids:
                ended_eos = True
                break

            if tid == thinking_tid:
                in_thinking = True
                in_text = False
            elif tid == text_tid:
                in_thinking = False
                in_text = True
            elif tid == end_msg_tid:
                in_thinking = False
            elif in_thinking and not in_text and tid not in special_ctrl_ids:
                thinking_ids.append(tid)
                lo_idx = max(0, len(thinking_ids) - 16)
                s_prev = (
                    tokenizer.decode(thinking_ids[lo_idx:-1], skip_special_tokens=True)
                    if len(thinking_ids) - 1 > lo_idx
                    else ""
                )
                s_cur = tokenizer.decode(thinking_ids[lo_idx:], skip_special_tokens=True)
                delta_txt = (
                    s_cur[len(s_prev) :]
                    if s_cur.startswith(s_prev)
                    else tokenizer.decode([tid], skip_special_tokens=True)
                )
                thinking_chunks.append(delta_txt)
                controller.step(delta_txt)
            elif in_text and tid not in special_ctrl_ids:
                answer_ids.append(tid)

            if enable_schmitt_pac and in_thinking and not in_text and controller.latched_cutoff and not controller_triggered:
                controller_triggered = True
                cutoff_token_idx = len(generated_ids)
                trans_seq = [tid, end_msg_tid, msg_model_tid, text_tid]
                for t_inj in trans_seq:
                    step_in = torch.tensor([[t_inj]], dtype=torch.long, device=dev)
                    out = self(input_ids=step_in, cache=cache, use_cache=True, logits_to_keep=1)
                    cache = getattr(out, "cache", None)
                    if cache is None:
                        cache = getattr(out, "past_key_values", None)
                    next_logits = out.logits
                generated_ids.extend([end_msg_tid, msg_model_tid, text_tid])
                in_thinking = False
                in_text = True

                for ans_step in range(ans_max):
                    ans_steps_run += 1
                    a_tid = int(torch.argmax(next_logits[0, -1, :]).item())
                    generated_ids.append(a_tid)
                    if a_tid in eos_ids:
                        ended_eos = True
                        break
                    if a_tid not in special_ctrl_ids:
                        answer_ids.append(a_tid)
                    if ans_step + 1 < ans_max:
                        step_in = torch.tensor([[a_tid]], dtype=torch.long, device=dev)
                        out = self(input_ids=step_in, cache=cache, use_cache=True, logits_to_keep=1)
                        cache = getattr(out, "cache", None)
                        if cache is None:
                            cache = getattr(out, "past_key_values", None)
                        next_logits = out.logits
                break

            if step_idx + 1 < max_new:
                step_in = torch.tensor([[tid]], dtype=torch.long, device=dev)
                out = self(input_ids=step_in, cache=cache, use_cache=True, logits_to_keep=1)
                cache = getattr(out, "cache", None)
                if cache is None:
                    cache = getattr(out, "past_key_values", None)
                next_logits = out.logits

        wall_secs = round(time.monotonic() - t0, 3)
        hit_max = (not ended_eos) and (
            (not controller_triggered and len(generated_ids) >= max_new)
            or (controller_triggered and ans_steps_run >= ans_max)
        )
        raw_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
        thinking_text = tokenizer.decode(thinking_ids, skip_special_tokens=True) if thinking_ids else ""
        final_text = tokenizer.decode(answer_ids, skip_special_tokens=True)
        return {
            "generated_ids": generated_ids,
            "raw_text": raw_text,
            "thinking_text": thinking_text,
            "thinking_chunks": thinking_chunks,
            "final_text": final_text,
            "n_tokens": len(generated_ids),
            "n_thinking_tokens": len(thinking_ids),
            "n_answer_tokens": len(answer_ids),
            "ended_eos": ended_eos,
            "hit_max_tokens": hit_max,
            "controller_triggered": controller_triggered,
            "cutoff_token_idx": cutoff_token_idx,
            "controller_summary": controller.summary(),
            "single_stream_kv": True,
            "wall_secs": wall_secs,
        }

    @staticmethod
    def _compact_inkling2_cache(cache: Any, keep_idx: torch.Tensor, *, expected_orig_batch: int) -> None:
        """Compact KV, sliding-window, conv_states, and recurrent_states along batch dim 0."""
        if cache is None:
            return
        if hasattr(cache, "batch_select_indices"):
            cache.batch_select_indices(keep_idx)
        for layer in getattr(cache, "layers", ()):
            conv_states = getattr(layer, "conv_states", None)
            if isinstance(conv_states, dict):
                for k, v in list(conv_states.items()):
                    if torch.is_tensor(v) and int(v.shape[0]) == expected_orig_batch:
                        conv_states[k] = v.index_select(0, keep_idx.to(v.device)).contiguous()
            rec_states = getattr(layer, "recurrent_states", None)
            if isinstance(rec_states, dict):
                for k, v in list(rec_states.items()):
                    if torch.is_tensor(v) and int(v.shape[0]) == expected_orig_batch:
                        rec_states[k] = v.index_select(0, keep_idx.to(v.device)).contiguous()

    @torch.inference_mode()
    def generate_batch_with_schmitt_pac(
        self,
        tokenizer: Any,
        prompt_ids_list: list[list[int] | torch.LongTensor],
        *,
        max_new_tokens: int = 640,
        answer_max_tokens: int = 96,
        enable_schmitt_pac: bool = True,
        schmitt_pac_config: dict[str, Any] | None = None,
        eos_token_id: int | list[int] | tuple[int, ...] | None = None,
        thinking_token_id: int | None = None,
        text_token_id: int | None = None,
        end_message_token_id: int | None = None,
        message_model_token_id: int | None = None,
        device: str | torch.device | None = None,
        progress_cb: Any = None,
    ) -> list[dict[str, Any]]:
        """Batched left-padded single-stream greedy decode with per-sequence KV Schmitt-PAC + dynamic compaction.

        Exact mathematical equivalent to calling ``generate_with_schmitt_pac`` per prompt:
        each sequence maintains its own ``SchmittPACController`` and 3-token forced transition
        queue ``[<|end_message|>, <|message_model|>, <|content_text|>]`` injected inline into
        the live KV/conv cache, and finished sequences are dynamically compacted out of the batch.
        """
        if not prompt_ids_list:
            return []
        max_new = int(max_new_tokens)
        ans_max = int(answer_max_tokens)
        if max_new < 1 or ans_max < 1:
            raise ValueError(f"max_new_tokens ({max_new}) and answer_max_tokens ({ans_max}) must be >= 1")

        norm_prompts: list[list[int]] = []
        inferred_dev: torch.device | None = None
        for item in prompt_ids_list:
            if torch.is_tensor(item):
                if inferred_dev is None:
                    inferred_dev = item.device
                if item.ndim == 2 and int(item.shape[0]) == 1:
                    seq = [int(x) for x in item[0].tolist()]
                elif item.ndim == 1:
                    seq = [int(x) for x in item.tolist()]
                else:
                    raise ValueError(f"Expected 1D or [1, L] prompt tensor, got shape {tuple(item.shape)}")
            else:
                seq = [int(x) for x in item]
            if not seq:
                raise ValueError("Empty prompt sequence passed to generate_batch_with_schmitt_pac")
            norm_prompts.append(seq)

        if device is not None:
            dev = _canonical_device(torch.device(device))
        elif inferred_dev is not None:
            dev = inferred_dev
        else:
            dev = next(self.parameters()).device

        thinking_tid = (
            int(thinking_token_id)
            if thinking_token_id is not None
            else self._resolve_special_tid(tokenizer, "<|content_thinking|>", 200008)
        )
        text_tid = (
            int(text_token_id)
            if text_token_id is not None
            else self._resolve_special_tid(tokenizer, "<|content_text|>", 200004)
        )
        end_msg_tid = (
            int(end_message_token_id)
            if end_message_token_id is not None
            else self._resolve_special_tid(tokenizer, "<|end_message|>", 200010)
        )
        msg_model_tid = (
            int(message_model_token_id)
            if message_model_token_id is not None
            else self._resolve_special_tid(tokenizer, "<|message_model|>", 200001)
        )

        raw_eos = eos_token_id
        if raw_eos is None:
            raw_eos = getattr(getattr(self, "generation_config", None), "eos_token_id", None)
        if raw_eos is None:
            raw_eos = getattr(self.config, "eos_token_id", None)
        if raw_eos is None:
            raw_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, (list, tuple, set)):
            eos_ids = {int(x) for x in raw_eos if x is not None}
        elif raw_eos is not None:
            eos_ids = {int(raw_eos)}
        else:
            eos_ids = {200006}

        special_ctrl_ids = {thinking_tid, text_tid, end_msg_tid, msg_model_tid} | eos_ids

        raw_pad = getattr(tokenizer, "pad_token_id", None)
        if raw_pad is None:
            raw_pad = getattr(self.config, "pad_token_id", None)
        if raw_pad is None:
            raw_pad = next(iter(eos_ids))
        pad_tid = int(raw_pad)

        merged_cfg = dict(DEFAULT_SCHMITT_PAC_CONFIG)
        cfg_from_model = getattr(self.config, "schmitt_pac_config", None)
        if isinstance(cfg_from_model, dict):
            for k, v in cfg_from_model.items():
                if k in merged_cfg:
                    merged_cfg[k] = v
        if isinstance(schmitt_pac_config, dict):
            for k, v in schmitt_pac_config.items():
                if k in merged_cfg:
                    merged_cfg[k] = v

        b_init = len(norm_prompts)
        prompt_lens = [len(s) for s in norm_prompts]
        max_len = max(prompt_lens)
        prefill_ids = torch.full((b_init, max_len), pad_tid, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((b_init, max_len), dtype=torch.long, device=dev)
        for i, seq in enumerate(norm_prompts):
            l_i = len(seq)
            prefill_ids[i, max_len - l_i :] = torch.tensor(seq, dtype=torch.long, device=dev)
            attn_mask[i, max_len - l_i :] = 1
        pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)
        next_pos = torch.tensor(prompt_lens, dtype=torch.long, device=dev).unsqueeze(1)

        states: list[dict[str, Any]] = []
        for _ in range(b_init):
            states.append(
                {
                    "controller": SchmittPACController(**merged_cfg),
                    "generated_ids": [],
                    "thinking_ids": [],
                    "answer_ids": [],
                    "thinking_chunks": [],
                    "in_thinking": False,
                    "in_text": False,
                    "ended_eos": False,
                    "controller_triggered": False,
                    "cutoff_token_idx": None,
                    "normal_steps_run": 0,
                    "ans_steps_run": 0,
                    "mode": "normal",
                    "pending_forced": deque(),
                    "wall_secs": 0.0,
                }
            )

        t0 = time.monotonic()
        out = self(
            input_ids=prefill_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = getattr(out, "cache", None)
        if cache is None:
            cache = getattr(out, "past_key_values", None)
        cur_logits = out.logits

        active_indices = list(range(b_init))
        global_step = 0
        t_last_log = time.monotonic()

        while active_indices:
            argmax_ids = torch.argmax(cur_logits[:, -1, :], dim=-1).tolist()
            next_tokens: list[int] = []
            keep_local: list[int] = []
            new_active: list[int] = []

            for bi, seq_idx in enumerate(active_indices):
                st = states[seq_idx]
                mode = st["mode"]
                if mode == "injecting":
                    f_tok = int(st["pending_forced"].popleft())
                    if not st["pending_forced"]:
                        st["mode"] = "answering"
                    next_tokens.append(f_tok)
                    keep_local.append(bi)
                    new_active.append(seq_idx)
                    continue

                if mode == "answering":
                    a_tid = int(argmax_ids[bi])
                    st["ans_steps_run"] += 1
                    st["generated_ids"].append(a_tid)
                    if a_tid in eos_ids:
                        st["ended_eos"] = True
                        st["mode"] = "done"
                        st["wall_secs"] = round(time.monotonic() - t0, 3)
                        continue
                    if a_tid not in special_ctrl_ids:
                        st["answer_ids"].append(a_tid)
                    if st["ans_steps_run"] >= ans_max:
                        st["mode"] = "done"
                        st["wall_secs"] = round(time.monotonic() - t0, 3)
                        continue
                    next_tokens.append(a_tid)
                    keep_local.append(bi)
                    new_active.append(seq_idx)
                    continue

                # mode == "normal"
                tid = int(argmax_ids[bi])
                st["normal_steps_run"] += 1
                st["generated_ids"].append(tid)
                if tid in eos_ids:
                    st["ended_eos"] = True
                    st["mode"] = "done"
                    st["wall_secs"] = round(time.monotonic() - t0, 3)
                    continue

                if tid == thinking_tid:
                    st["in_thinking"] = True
                    st["in_text"] = False
                elif tid == text_tid:
                    st["in_thinking"] = False
                    st["in_text"] = True
                elif tid == end_msg_tid:
                    st["in_thinking"] = False
                elif st["in_thinking"] and not st["in_text"] and tid not in special_ctrl_ids:
                    t_ids = st["thinking_ids"]
                    t_ids.append(tid)
                    lo_idx = max(0, len(t_ids) - 16)
                    s_prev = (
                        tokenizer.decode(t_ids[lo_idx:-1], skip_special_tokens=True)
                        if len(t_ids) - 1 > lo_idx
                        else ""
                    )
                    s_cur = tokenizer.decode(t_ids[lo_idx:], skip_special_tokens=True)
                    delta_txt = (
                        s_cur[len(s_prev) :]
                        if s_cur.startswith(s_prev)
                        else tokenizer.decode([tid], skip_special_tokens=True)
                    )
                    st["thinking_chunks"].append(delta_txt)
                    st["controller"].step(delta_txt)
                elif st["in_text"] and tid not in special_ctrl_ids:
                    st["answer_ids"].append(tid)

                if (
                    enable_schmitt_pac
                    and st["in_thinking"]
                    and not st["in_text"]
                    and st["controller"].latched_cutoff
                    and not st["controller_triggered"]
                ):
                    st["controller_triggered"] = True
                    st["cutoff_token_idx"] = len(st["generated_ids"])
                    st["generated_ids"].extend([end_msg_tid, msg_model_tid, text_tid])
                    st["in_thinking"] = False
                    st["in_text"] = True
                    st["pending_forced"].extend([end_msg_tid, msg_model_tid, text_tid])
                    st["mode"] = "injecting"
                    next_tokens.append(tid)
                    keep_local.append(bi)
                    new_active.append(seq_idx)
                    continue

                if st["normal_steps_run"] >= max_new:
                    st["mode"] = "done"
                    st["wall_secs"] = round(time.monotonic() - t0, 3)
                    continue

                next_tokens.append(tid)
                keep_local.append(bi)
                new_active.append(seq_idx)

            if not new_active:
                break

            if len(new_active) < len(active_indices):
                orig_b = len(active_indices)
                keep_t = torch.tensor(keep_local, dtype=torch.long, device=dev)
                self._compact_inkling2_cache(cache, keep_t, expected_orig_batch=orig_b)
                attn_mask = attn_mask.index_select(0, keep_t)
                next_pos = next_pos.index_select(0, keep_t)
                active_indices = new_active

            step_in = torch.tensor(next_tokens, dtype=torch.long, device=dev).unsqueeze(1)
            attn_mask = torch.cat(
                (attn_mask, torch.ones((len(active_indices), 1), dtype=attn_mask.dtype, device=dev)),
                dim=1,
            )
            out = self(
                input_ids=step_in,
                attention_mask=attn_mask,
                position_ids=next_pos,
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            next_pos = next_pos + 1
            cache = getattr(out, "cache", None)
            if cache is None:
                cache = getattr(out, "past_key_values", None)
            cur_logits = out.logits
            global_step += 1

            if progress_cb is not None and (global_step % 200 == 0 or global_step == 25):
                now = time.monotonic()
                span = 25 if global_step == 25 else 200
                ms_per_step = round(1000.0 * (now - t_last_log) / float(span), 1)
                t_last_log = now
                progress_cb(global_step, len(active_indices), ms_per_step)

        results: list[dict[str, Any]] = []
        end_wall = round(time.monotonic() - t0, 3)
        for st in states:
            gen_ids = st["generated_ids"]
            ended_eos = bool(st["ended_eos"])
            ctrl_trig = bool(st["controller_triggered"])
            hit_max = (not ended_eos) and (
                (not ctrl_trig and len(gen_ids) >= max_new)
                or (ctrl_trig and int(st["ans_steps_run"]) >= ans_max)
            )
            raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
            thinking_text = tokenizer.decode(st["thinking_ids"], skip_special_tokens=True) if st["thinking_ids"] else ""
            final_text = tokenizer.decode(st["answer_ids"], skip_special_tokens=True)
            results.append(
                {
                    "generated_ids": gen_ids,
                    "raw_text": raw_text,
                    "thinking_text": thinking_text,
                    "thinking_chunks": st["thinking_chunks"],
                    "final_text": final_text,
                    "n_tokens": len(gen_ids),
                    "n_thinking_tokens": len(st["thinking_ids"]),
                    "n_answer_tokens": len(st["answer_ids"]),
                    "ended_eos": ended_eos,
                    "hit_max_tokens": hit_max,
                    "controller_triggered": ctrl_trig,
                    "cutoff_token_idx": st["cutoff_token_idx"],
                    "controller_summary": st["controller"].summary(),
                    "single_stream_kv": True,
                    "wall_secs": st["wall_secs"] if st["wall_secs"] > 0.0 else end_wall,
                }
            )
        return results
