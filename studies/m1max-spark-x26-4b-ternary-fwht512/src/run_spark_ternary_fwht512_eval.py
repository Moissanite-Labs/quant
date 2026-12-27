#!/usr/bin/env python3
"""Real-weight XHToken/Spark-X2.6-4B (Apache-2.0) Ternary 5-Trits/Byte + FWHT-512 Evaluator.

Streams one layer at a time from standard Hugging Face cache (~/.cache/huggingface/hub)
with zero model weights stored in this study directory. Uses FP32 matmul accumulation
(matching Apple7 Metal kernels with zero BF16 weight re-rounding) and a log-scale search
windowed to [-24..+96] around the median Lloyd-Max scale (484 candidates per 128-weight
group). The search is exhaustive inside that window only: spark_ternary_cert.json records
10 edge hits across the 180 matrices. Evaluates:
  1. Exact kurtosis & crest-factor audit across all 180/180 W4 matrices (raw vs H_64+D_64 vs FWHT-512+D_512).
  2. Exact 143/80 (1.7875 bpw on K=2560/10240) and tail-exact 229/128 (1.7891 bpw on K=4096)
     joint-MMSE ternary quantization with log-scale S(s)=2^((s-192)/16) and 2-bit gain LUT.
  3. Isolated L35.down_proj real-activation (248-tok GeGLU, BOS vs non-BOS all-channel & channel-4943 peaks)
     output SQNR, 244-token logit impact, AND 7-seed multi-diagonal stability sweep (21 rows).
  4. Full 36-layer (180-matrix, 244-token, token_ids_sha256: a23fbe31...) zero-shot PTQ evaluation
     and true FP32 binary16-vs-FP32 gain LUT drift (plus BF16 weight-rerounding control).
  5. Live Apple7 Metal real-weight parity checks (--parity-only, 18 rows covering all GEMV PSOs).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

EXPECTED_TOKEN_SHA256 = "a23fbe31d0084082ee58b1a737977956056e84318f9822fe655c550d7673d8e1"
EXPECTED_IH4_MODEL_SHA256 = "c4f277d3641f18db399a2f04814163026f6a0563661842ac4941a91b010eb9c9"
EXPECTED_BASE_SHARD_SHAS = [
    "9ba8a59a47ce4197d5c749c76c04272e0b4b880747b31b9167a82d8757e90665",
    "f0cad973670dda858a177d62a1845f9ec3c3e2a7a1cdbd34f98ab6789fbd452d",
    "479c8aecd24d1d4c6c2243541b36acc6a84df4c0706a7ccaacda748eac46b8e8",
    "766cd843c58676b0be533b465368a76f574f36bea074f4d16f7e37d910423d08",
    "e2cb22cc6aa1dccdc30042170841058a1a8cffb7e9eb57356c86ae14fc4ca0e3",
]

LOG_SCALE_BIAS = 192.0
SCALE_LO_OFF = -24
SCALE_HI_OFF = 96
LOG_S = torch.exp2((torch.arange(256, dtype=torch.float32) - LOG_SCALE_BIAS) / 16.0)
GAINS_F16 = torch.tensor([635.0 / 1024.0, 1761.0 / 2048.0, 1147.0 / 1024.0, 379.0 / 256.0], dtype=torch.float32)
GAINS_F32 = torch.tensor([0.62, 0.86, 1.12, 1.48], dtype=torch.float32)

PROJ_SPECS = [
    ("self_attn.q_k_v_proj", (6144, 2560)),
    ("self_attn.out_proj", (2560, 4096)),
    ("mlp.gate_proj", (10240, 2560)),
    ("mlp.up_proj", (10240, 2560)),
    ("mlp.down_proj", (2560, 10240)),
]

ARMS_36L = [
    "bf16_ref",
    "ternary_unrot_f16lut",
    "ternary_h64_d64_f16lut",
    "ternary_h512_d512_f16lut",
    "ternary_h512_d512_f32lut",
    "ternary_h512_d512_peel2_f16lut",
]

L35_SEVEN_SEEDS = [
    20261227 + 35 * 17 + 4,
    20261227 + 1001,
    20261227 + 2003,
    20261227 + 3007,
    20261227 + 4011,
    20261227 + 5013,
    20261227 + 6017,
]


def req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 22)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def find_hf_snapshot(repo_slug: str, rev: str) -> Path:
    """Return the cached snapshot for exactly rev. Never falls back to another revision."""
    base = Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + repo_slug.replace("/", "--")) / "snapshots"
    snap = base / rev
    if not snap.is_dir():
        raise FileNotFoundError(f"Missing pinned snapshot; run `hf download {repo_slug} --revision {rev}`")
    return snap


def fwht_last(x: torch.Tensor, blk: int) -> torch.Tensor:
    orig = x.shape
    n_blk = orig[-1] // blk
    y = x.reshape(*orig[:-1], n_blk, blk).clone()
    stride = 1
    while stride < blk:
        y = y.reshape(*orig[:-1], n_blk, blk // (2 * stride), 2, stride)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*orig[:-1], n_blk, blk)
        stride <<= 1
    return (y * (1.0 / math.sqrt(float(blk)))).reshape(orig)


def rademacher_diag_i8(k: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randint(0, 2, (k,), generator=g, dtype=torch.int8) * 2 - 1).contiguous()


def kurtosis_metrics(w_f32: torch.Tensor) -> Tuple[float, float, float, float]:
    """Return (global_excess_kurtosis, mean_row_kurtosis, max_row_kurtosis, max_over_row_rms)."""
    mu_g = w_f32.mean()
    xc_g = w_f32 - mu_g
    var_g = float(xc_g.pow(2).mean())
    ex_glob = float(xc_g.pow(4).mean()) / max(var_g * var_g, 1e-30) - 3.0
    mu_r = w_f32.mean(dim=-1, keepdim=True)
    xc_r = w_f32 - mu_r
    var_r = xc_r.pow(2).mean(dim=-1)
    k_row = xc_r.pow(4).mean(dim=-1) / (var_r.pow(2) + 1e-30)
    rms_r = w_f32.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    max_ratio = float((w_f32.abs() / rms_r).max())
    return ex_glob, float(k_row.mean()), float(k_row.max()), max_ratio


def sqnr_db_f32(w_orig: torch.Tensor, w_hat: torch.Tensor) -> float:
    w0 = w_orig.double()
    w1 = w_hat.double()
    sig = float(w0.pow(2).sum())
    err = float((w0 - w1).pow(2).sum())
    return 10.0 * math.log10(sig / max(err, 1e-30))


def peel2_split(w_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    top2_idx = w_f32.abs().topk(2, dim=-1).indices
    top2_val = w_f32.gather(-1, top2_idx)
    w_peel = torch.zeros_like(w_f32)
    w_peel.scatter_(-1, top2_idx, top2_val)
    return w_f32 - w_peel, w_peel, top2_idx.to(torch.uint16).contiguous(), top2_val.float().contiguous()


def quantize_ternary_143_80(
    w_f32: torch.Tensor,
    return_packed: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
    """Joint-MMSE quantizer, exhaustive over the [-24..+96] x 4 gains window (sorted-subblock searchsorted).

    Evaluates 121 log-scale offsets x 4 binary16 gains = 484 scale-gain pairs per 128-weight group
    A best scale on the window edge may be clipped, so edge_hits is counted in artifacts.
    """
    R, K = w_f32.shape
    n_g = K // 128
    deq_f16 = torch.empty((R, K), dtype=torch.float32)
    deq_f32 = torch.empty((R, K), dtype=torch.float32)
    scales_u8 = torch.empty((R, n_g), dtype=torch.uint8) if return_packed else None
    gains_u16 = torch.empty((R, n_g), dtype=torch.uint16) if return_packed else None
    trits_i8 = torch.empty((R, K), dtype=torch.int8) if return_packed else None

    offs = torch.arange(SCALE_LO_OFF, SCALE_HI_OFF + 1, dtype=torch.long)
    n_off = int(offs.numel())
    edge_hits = 0
    chunk = 256

    for r0 in range(0, R, chunk):
        r1 = min(r0 + chunk, R)
        rc = r1 - r0
        sub = w_f32[r0:r1].reshape(rc, n_g, 8, 16)
        sub_abs = sub.abs()
        sa_asc, _ = sub_abs.sort(dim=-1)
        csum = torch.zeros((rc, n_g, 8, 17), dtype=torch.float32)
        csum[..., 1:] = sa_asc.flip(-1).cumsum(dim=-1)

        # 3-step Lloyd-Max anchor per 16-weight sub-block
        sub_w2 = sub.pow(2).sum(dim=-1)
        alpha = (sub_w2.div(16.0).sqrt() * 1.224).clamp(min=1e-7).unsqueeze(-1)
        for _ in range(3):
            m = sub_abs > (0.5 * alpha)
            denom = m.sum(dim=-1, keepdim=True).float().clamp(min=1.0)
            alpha = ((sub_abs * m).sum(dim=-1, keepdim=True) / denom).clamp(min=1e-7)
        med_a = alpha.squeeze(-1).median(dim=-1).values
        s0 = (torch.log2(med_a.clamp(min=1e-7)) * 16.0 + LOG_SCALE_BIAS).round().long().clamp(0, 255)

        sc_idx = (s0.unsqueeze(-1) + offs).clamp(0, 255)  # (rc, n_g, n_off)
        sc = LOG_S[sc_idx]
        eff_all = (sc.unsqueeze(-1) * GAINS_F16).reshape(rc, n_g, n_off * 4)
        thr = (0.5 * eff_all).unsqueeze(2).expand(rc, n_g, 8, n_off * 4).contiguous()
        cnt = 16 - torch.searchsorted(sa_asc.contiguous(), thr, right=True)
        s_abs = csum.gather(-1, cnt)
        eff4 = eff_all.unsqueeze(2)
        delta = (eff4 * (eff4 * cnt.float() - 2.0 * s_abs)).reshape(rc, n_g, 8, n_off, 4)
        best_sub_d, best_sub_g = delta.min(dim=-1)  # (rc, n_g, 8, n_off)
        best_o = best_sub_d.sum(dim=2).argmin(dim=-1)  # (rc, n_g)

        hit_lo = int(((best_o == 0) & (sc_idx[..., 0] > 0)).sum())
        hit_hi = int(((best_o == n_off - 1) & (sc_idx[..., -1] < 255)).sum())
        edge_hits += hit_lo + hit_hi

        best_s = sc_idx.gather(-1, best_o.unsqueeze(-1)).squeeze(-1)
        best_g = best_sub_g.gather(-1, best_o.unsqueeze(-1).unsqueeze(-1).expand(rc, n_g, 8, 1)).squeeze(-1)

        eff_f16 = LOG_S[best_s].unsqueeze(-1) * GAINS_F16[best_g]
        eff_f32 = LOG_S[best_s].unsqueeze(-1) * GAINS_F32[best_g]
        t_best = torch.where(
            sub > 0.5 * eff_f16.unsqueeze(-1),
            1.0,
            torch.where(sub < -0.5 * eff_f16.unsqueeze(-1), -1.0, 0.0),
        )
        deq_f16[r0:r1] = (t_best * eff_f16.unsqueeze(-1)).reshape(rc, K)
        deq_f32[r0:r1] = (t_best * eff_f32.unsqueeze(-1)).reshape(rc, K)

        if return_packed:
            req(scales_u8 is not None and gains_u16 is not None and trits_i8 is not None, "packed buffers missing")
            scales_u8[r0:r1] = best_s.to(torch.uint8)
            g_pack = torch.zeros((rc, n_g), dtype=torch.int32)
            for loc in range(8):
                g_pack |= (best_g[:, :, loc].to(torch.int32) << (2 * loc))
            gains_u16[r0:r1] = g_pack.to(torch.uint16)
            trits_i8[r0:r1] = t_best.reshape(rc, K).to(torch.int8)

    arts: Dict[str, object] = {"edge_hits": edge_hits}
    if return_packed:
        req(scales_u8 is not None and gains_u16 is not None and trits_i8 is not None, "packed buffers missing")
        arts["scales_u8"] = scales_u8.contiguous()
        arts["gains_u16"] = gains_u16.contiguous()
        arts["trits_i8"] = trits_i8.contiguous()
    return deq_f16, deq_f32, arts


def pack_trits_for_metal(trits_i8: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Pack int8 trits {-1, 0, +1} into exact 5-trits/byte uint32 layout and 2-bit uint32 layout."""
    t_np = trits_i8.numpy()
    R, K = t_np.shape
    n_sb640 = K // 640
    k_tail = K - n_sb640 * 640
    row_u32 = n_sb640 * 32 + (k_tail + 19) // 20
    row_bytes = row_u32 * 4
    pad_k = row_bytes * 5
    if pad_k > K:
        t_pad = np.zeros((R, pad_k), dtype=np.int16)
        t_pad[:, :K] = t_np
    else:
        t_pad = t_np.astype(np.int16)
    d = t_pad.reshape(R, row_bytes, 5) + 1
    b5 = (d[:, :, 0] + 3 * d[:, :, 1] + 9 * d[:, :, 2] + 27 * d[:, :, 3] + 81 * d[:, :, 4]).astype(np.uint8)
    trits_5t_u32 = np.ascontiguousarray(b5).view(np.uint32)

    s2 = np.where(t_np == 1, np.uint32(1), np.where(t_np == -1, np.uint32(3), np.uint32(0)))
    s2 = s2.reshape(R, K // 16, 8, 2)
    w2b = np.zeros((R, K // 16), dtype=np.uint32)
    for k in range(8):
        w2b |= (s2[:, :, k, 0] << np.uint32(14 - 2 * k))
        w2b |= (s2[:, :, k, 1] << np.uint32(30 - 2 * k))
    return np.ascontiguousarray(trits_5t_u32), np.ascontiguousarray(w2b)


def decode_w8_tensor(q_i8: torch.Tensor, scales_f16: torch.Tensor) -> torch.Tensor:
    sc = scales_f16.float().unsqueeze(-1)
    res = (q_i8.reshape(*sc.shape[:-1], 64).float() * sc).half().float()
    res = torch.where(sc > 0.0, res, 0.0)
    return res.reshape(q_i8.shape[0], -1)


def rms_norm(x: torch.Tensor, weight_bf16: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return weight_bf16.float() * xf


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def compute_rope(seq_len: int, head_dim: int, theta: float, prf: float) -> Tuple[torch.Tensor, torch.Tensor]:
    rdim = int(head_dim * prf)
    inv_freq = 1.0 / (theta ** (torch.arange(0, rdim, 2, dtype=torch.int64).float() / rdim))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    freqs = torch.cat([freqs, freqs], dim=-1)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rdim = cos.shape[-1]
    xf = x.float()
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    if xf.shape[-1] > rdim:
        xr = xf[..., :rdim] * c + rotate_half(xf[..., :rdim]) * s
        return torch.cat([xr, xf[..., rdim:]], dim=-1)
    return xf * c + rotate_half(xf) * s


def run_spark_layer_passages(
    h_passages: List[torch.Tensor],
    layer_type: str,
    in_norm_w: torch.Tensor,
    post_norm_w: torch.Tensor,
    g_proj_w: torch.Tensor,
    w_qkv: torch.Tensor,
    w_out: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    rope_cache: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]],
    capture_mlp_in: bool = False,
) -> Tuple[List[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]]:
    """FP32 matmul accumulation matching Apple7 Metal kernels (zero BF16 weight re-rounding)."""
    out_passages: List[torch.Tensor] = []
    captured: List[Tuple[torch.Tensor, torch.Tensor]] = []
    scale = 1.0 / math.sqrt(256.0)
    gp_f = g_proj_w.float()
    wq_f = w_qkv.float()
    wo_f = w_out.float()
    wg_f = w_gate.float()
    wu_f = w_up.float()
    wd_f = w_down.float()

    for h_in in h_passages:
        seq_len = h_in.shape[1]
        residual = h_in.float()
        x = rms_norm(residual, in_norm_w)
        qkv = F.linear(x, wq_f)
        q = qkv[..., :4096].view(1, seq_len, 16, 256).transpose(1, 2)
        k = qkv[..., 4096:5120].view(1, seq_len, 4, 256).transpose(1, 2)
        v = qkv[..., 5120:].view(1, seq_len, 4, 256).transpose(1, 2)
        gate_score = F.linear(x, gp_f).view(1, seq_len, 16, 1).transpose(1, 2)

        cos, sin = rope_cache[(layer_type, seq_len)]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        k_rep = k[:, :, None, :, :].expand(1, 4, 4, seq_len, 256).reshape(1, 16, seq_len, 256)
        v_rep = v[:, :, None, :, :].expand(1, 4, 4, seq_len, 256).reshape(1, 16, seq_len, 256)

        scores = torch.matmul(q, k_rep.transpose(2, 3)) * scale
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), dtype=torch.float32), diagonal=1)
        if layer_type == "sliding_attention" and seq_len > 512:
            mask = mask + torch.tril(torch.full((seq_len, seq_len), float("-inf"), dtype=torch.float32), diagonal=-512)
        scores = scores + mask.unsqueeze(0).unsqueeze(0)
        scores = scores - scores.max(dim=-1, keepdim=True).values
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        attn_out = torch.matmul(probs, v_rep)

        gate = torch.sigmoid(gate_score)
        attn_out = (attn_out * gate).transpose(1, 2).contiguous().view(1, seq_len, 4096)
        attn_out = F.linear(attn_out, wo_f)
        h = residual + attn_out

        residual2 = h
        x2 = rms_norm(h, post_norm_w)
        g_act = F.gelu(F.linear(x2, wg_f), approximate="none")
        u_act = F.linear(x2, wu_f)
        mlp_in = g_act * u_act
        if capture_mlp_in:
            captured.append((residual2.clone(), mlp_in.clone()))
        mlp_out = F.linear(mlp_in, wd_f)
        out_passages.append(residual2 + mlp_out)
    return out_passages, captured


def run_metal_verify_real(
    metal_bin: Path,
    lock_runner: Path | None,
    scratch_dir: Path,
    mode: str,
    label: str,
    R: int,
    K: int,
    x_f32: torch.Tensor,
    y_ref_f32: torch.Tensor,
    diag_i8: torch.Tensor | None = None,
    trits_5t_u32: np.ndarray | None = None,
    trits_2b_u32: np.ndarray | None = None,
    scales_u8: torch.Tensor | None = None,
    gains_u16: torch.Tensor | None = None,
    peel_idx: torch.Tensor | None = None,
    peel_val: torch.Tensor | None = None,
    w_bf16: torch.Tensor | None = None,
) -> Dict[str, object]:
    tmp = scratch_dir / f"vreal_{label}_{mode}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        (tmp / "x.f32").write_bytes(x_f32.contiguous().numpy().tobytes())
        (tmp / "y_ref.f32").write_bytes(y_ref_f32.contiguous().numpy().tobytes())
        if mode == "bf16_dense":
            req(w_bf16 is not None, "w_bf16 missing")
            (tmp / "w_bf16.u16").write_bytes(w_bf16.contiguous().view(torch.uint16).numpy().tobytes())
        else:
            req(diag_i8 is not None and scales_u8 is not None and gains_u16 is not None, "ternary metadata missing")
            (tmp / "diag.i8").write_bytes(diag_i8.contiguous().numpy().tobytes())
            (tmp / "scales.u8").write_bytes(scales_u8.contiguous().numpy().tobytes())
            (tmp / "gains.u16").write_bytes(gains_u16.contiguous().numpy().tobytes())
            if mode == "ternary_2b_r8":
                req(trits_2b_u32 is not None, "trits_2b missing")
                (tmp / "trits_2b.u32").write_bytes(trits_2b_u32.tobytes())
            else:
                req(trits_5t_u32 is not None, "trits_5t missing")
                (tmp / "trits_5t.u32").write_bytes(trits_5t_u32.tobytes())
            if mode == "ternary_5t_peel2_r8":
                req(peel_idx is not None and peel_val is not None, "peel2 buffers missing")
                (tmp / "peel_idx.u16").write_bytes(peel_idx.contiguous().numpy().tobytes())
                (tmp / "peel_val.f32").write_bytes(peel_val.contiguous().numpy().tobytes())
        cmd = [str(metal_bin), "verify_real", mode, str(R), str(K), str(tmp)]
        if lock_runner is not None:
            cmd = [str(lock_runner)] + cmd
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        res["tensor"] = label
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--metal-bin", type=Path, required=True)
    ap.add_argument("--lock-runner", type=Path, default=None)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--parity-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    base_dir = find_hf_snapshot("XHToken/Spark-X2.6-4B", "12ccdad6047e5a42fc84915b73ec854b50b6cba5")
    ih4_dir = find_hf_snapshot("ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4", "1df7822565707ead570aa3baae7352e5581b071d")

    # 1. Verify upstream BF16 shards & pinned 244-token corpus
    base_shards = sorted(base_dir.glob("model-*.safetensors"))
    req(len(base_shards) == 5, f"expected 5 BF16 shards, got {len(base_shards)}")
    shard_shas = [sha256_file(p) for p in base_shards]
    req(shard_shas == EXPECTED_BASE_SHARD_SHAS, "BF16 shard SHA mismatch")
    ih4_st_path = ih4_dir / "model.safetensors"
    ih4_sha = sha256_file(ih4_st_path)
    req(ih4_sha == EXPECTED_IH4_MODEL_SHA256, "IH4 model SHA mismatch")

    ev_receipt = json.loads((ih4_dir / "eval_nvml_receipt.json").read_text(encoding="utf-8"))
    cfg = json.loads((ih4_dir / "config.json").read_text(encoding="utf-8"))
    layer_types: List[str] = cfg["layer_types"]
    req(len(layer_types) == 36, "expected 36 layer_types")

    tok = Tokenizer.from_file(str(ih4_dir / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    passages: List[str] = ev_receipt["protocol"]["passages"]
    token_seqs: List[List[int]] = []
    for p in passages:
        enc = tok.encode(p, add_special_tokens=False)
        ids = list(enc.ids if hasattr(enc, "ids") else enc)
        if not ids or ids[0] != 0:
            ids = [0] + ids
        token_seqs.append(ids)
    tok_sha = hashlib.sha256(json.dumps(token_seqs).encode("utf-8")).hexdigest()
    scored_tokens = sum(len(s) - 1 for s in token_seqs)
    req(tok_sha == EXPECTED_TOKEN_SHA256 and scored_tokens == 244, "244-token lock mismatch")
    print(f"[CERT] Shards 5/5 OK, 244 tokens OK ({tok_sha[:12]})", flush=True)

    weight_map: Dict[str, str] = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shard_handles: Dict[str, object] = {}

    def get_bf16(name: str) -> torch.Tensor:
        fn = weight_map[name]
        if fn not in shard_handles:
            shard_handles[fn] = safe_open(base_dir / fn, framework="pt", device="cpu")
        return shard_handles[fn].get_tensor(name)

    ih4_f = safe_open(ih4_st_path, framework="pt", device="cpu")

    # Live Metal real-weight parity helper (18 rows covering 100% of GEMV PSOs)
    if args.parity_only:
        parity_rows: List[Dict[str, object]] = []
        targets = [
            (0, 0, "self_attn.q_k_v_proj", (6144, 2560)),
            (35, 1, "self_attn.out_proj", (2560, 4096)),
            (35, 2, "mlp.gate_proj", (10240, 2560)),
            (35, 4, "mlp.down_proj", (2560, 10240)),
        ]
        for l_idx, p_idx, p_name, (R, K) in targets:
            w_bf = get_bf16(f"model.layers.{l_idx}.{p_name}.weight")
            w_f32 = w_bf.float()
            d_i8 = rademacher_diag_i8(K, 20261227 + l_idx * 17 + p_idx)
            d_f = d_i8.float()
            g_rng = torch.Generator(device="cpu").manual_seed(901 + l_idx * 31 + p_idx)
            x_probe = (torch.randn(K, generator=g_rng, dtype=torch.float32) * 0.5).contiguous()
            x_rot = fwht_last(x_probe * d_f, 512)

            deq_f16, deq_f32, arts = quantize_ternary_143_80(fwht_last(w_f32 * d_f, 512), return_packed=True)
            t5_u32, t2_u32 = pack_trits_for_metal(arts["trits_i8"])
            y_ref_f16 = F.linear(x_rot, deq_f16)
            y_ref_f32 = F.linear(x_rot, deq_f32)
            label = f"L{l_idx}_{p_name}"

            for mode in ("ternary_5t_f16lut_r8", "ternary_5t_f16lut_reg", "ternary_2b_r8"):
                parity_rows.append(run_metal_verify_real(
                    args.metal_bin, args.lock_runner, args.scratch_dir, mode, label, R, K,
                    x_probe, y_ref_f16, d_i8, t5_u32, t2_u32, arts["scales_u8"], arts["gains_u16"],
                ))
            if p_name in ("self_attn.out_proj", "mlp.down_proj"):
                parity_rows.append(run_metal_verify_real(
                    args.metal_bin, args.lock_runner, args.scratch_dir, "ternary_5t_unchecked_r8", label, R, K,
                    x_probe, y_ref_f16, d_i8, t5_u32, t2_u32, arts["scales_u8"], arts["gains_u16"],
                ))
            if p_name in ("self_attn.q_k_v_proj", "mlp.down_proj"):
                y_ref_bf = F.linear(x_probe, w_f32)
                parity_rows.append(run_metal_verify_real(
                    args.metal_bin, args.lock_runner, args.scratch_dir, "bf16_dense", label, R, K,
                    x_probe, y_ref_bf, w_bf16=w_bf,
                ))
            if p_name == "mlp.down_proj":
                parity_rows.append(run_metal_verify_real(
                    args.metal_bin, args.lock_runner, args.scratch_dir, "ternary_5t_f32lut_r8", label, R, K,
                    x_probe, y_ref_f32, d_i8, t5_u32, t2_u32, arts["scales_u8"], arts["gains_u16"],
                ))
                w_rem, _, pi, pv = peel2_split(w_f32)
                deq_p, _, artsp = quantize_ternary_143_80(fwht_last(w_rem * d_f, 512), return_packed=True)
                t5p_u32, t2p_u32 = pack_trits_for_metal(artsp["trits_i8"])
                y_ref_p = F.linear(x_rot, deq_p) + pv[:, 0] * x_probe[pi[:, 0].long()] + pv[:, 1] * x_probe[pi[:, 1].long()]
                parity_rows.append(run_metal_verify_real(
                    args.metal_bin, args.lock_runner, args.scratch_dir, "ternary_5t_peel2_r8", label, R, K,
                    x_probe, y_ref_p, d_i8, t5p_u32, t2p_u32, artsp["scales_u8"], artsp["gains_u16"], pi, pv,
                ))

        args.data_dir.mkdir(parents=True, exist_ok=True)
        with (args.data_dir / "spark_ternary_real_weight_parity.csv").open("w", encoding="utf-8", newline="") as f:
            flds = ["tensor", "mode", "R", "K", "ref_rms", "max_abs_err", "rmse", "rel_rmse", "nan_count", "poison_count"]
            w = csv.DictWriter(f, fieldnames=flds, lineterminator="\n")
            w.writeheader()
            for r in parity_rows:
                w.writerow({k: r[k] for k in flds})
        print(f"[DONE] Wrote {len(parity_rows)} real-weight Metal parity rows in {time.time() - t0:.1f}s.", flush=True)
        return 0

    # Precompute RoPE
    rope_cache: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    for lt in ("sliding_attention", "full_attention"):
        rp = cfg["rope_parameters"][lt]
        for s in token_seqs:
            rope_cache[(lt, len(s))] = compute_rope(len(s), 256, float(rp["rope_theta"]), float(rp["partial_rotary_factor"]))

    # Initial embeddings (BF16->FP32 for ref; shared tied W8->FP32 for all 5 ternary arms)
    emb_bf16 = get_bf16("model.embedding.weight")
    emb_w8_q = ih4_f.get_tensor("model.embedding.qweight_i8")
    emb_w8_s = ih4_f.get_tensor("model.embedding.scales_f16")
    w8_sig, w8_err = 0.0, 0.0
    for st in range(0, 131072, 8192):
        en = min(st + 8192, 131072)
        w0 = emb_bf16[st:en].double()
        w1 = decode_w8_tensor(emb_w8_q[st:en], emb_w8_s[st:en]).double()
        w8_sig += float(w0.pow(2).sum())
        w8_err += float((w0 - w1).pow(2).sum())
    w8_sqnr_db = 10.0 * math.log10(w8_sig / max(w8_err, 1e-30))

    states: Dict[str, List[torch.Tensor]] = {arm: [] for arm in ARMS_36L}
    for seq in token_seqs:
        ids_t = torch.tensor(seq, dtype=torch.long)
        states["bf16_ref"].append(emb_bf16[ids_t].unsqueeze(0).float())
        e_w8 = decode_w8_tensor(emb_w8_q[ids_t], emb_w8_s[ids_t]).unsqueeze(0).float()
        for arm in ARMS_36L[1:]:
            states[arm].append(e_w8.clone())
    del emb_bf16

    layer_rows: List[Dict[str, object]] = []
    l35_captured: List[Tuple[torch.Tensor, torch.Tensor]] = []
    l35_down_weights: Dict[str, torch.Tensor] = {}
    total_edge_hits = 0

    for l_idx in range(36):
        lt = layer_types[l_idx]
        in_norm = get_bf16(f"model.layers.{l_idx}.input_layernorm.weight")
        post_norm = get_bf16(f"model.layers.{l_idx}.post_attention_layernorm.weight")
        g_proj = get_bf16(f"model.layers.{l_idx}.self_attn.g_proj.weight")

        arm_w: Dict[str, Dict[str, torch.Tensor]] = {arm: {} for arm in ARMS_36L}
        for p_idx, (p_name, (R, K)) in enumerate(PROJ_SPECS):
            w_bf = get_bf16(f"model.layers.{l_idx}.{p_name}.weight")
            req(tuple(w_bf.shape) == (R, K), f"shape mismatch L{l_idx} {p_name}")
            w_f32 = w_bf.float()
            is_down = (p_name == "mlp.down_proj")
            arm_w["bf16_ref"][p_name] = w_bf

            d_i8 = rademacher_diag_i8(K, 20261227 + l_idx * 17 + p_idx)
            d_f = d_i8.float()

            ex_raw, rkm_raw, rkmax_raw, mr_raw = kurtosis_metrics(w_f32)
            w_h64 = fwht_last(w_f32 * d_f, 64)
            ex_64, rkm_64, rkmax_64, mr_64 = kurtosis_metrics(w_h64)
            w_h512 = fwht_last(w_f32 * d_f, 512)
            ex_512, rkm_512, rkmax_512, mr_512 = kurtosis_metrics(w_h512)

            # All ternary reconstructions remain in exact FP32 (matching Metal kernel FP32 accumulation!)
            deq_u, _, au = quantize_ternary_143_80(w_f32)
            total_edge_hits += int(au["edge_hits"])
            arm_w["ternary_unrot_f16lut"][p_name] = deq_u

            deq_64_rot, _, a64 = quantize_ternary_143_80(w_h64)
            total_edge_hits += int(a64["edge_hits"])
            w_64_rec = fwht_last(deq_64_rot, 64) * d_f
            arm_w["ternary_h64_d64_f16lut"][p_name] = w_64_rec

            deq_512_f16, deq_512_f32, a512 = quantize_ternary_143_80(w_h512)
            total_edge_hits += int(a512["edge_hits"])
            w_512_f16_rec = fwht_last(deq_512_f16, 512) * d_f
            w_512_f32_rec = fwht_last(deq_512_f32, 512) * d_f
            arm_w["ternary_h512_d512_f16lut"][p_name] = w_512_f16_rec
            arm_w["ternary_h512_d512_f32lut"][p_name] = w_512_f32_rec

            if is_down:
                w_rem, w_p, _, _ = peel2_split(w_f32)
                deq_p_rot, _, ap2 = quantize_ternary_143_80(fwht_last(w_rem * d_f, 512))
                total_edge_hits += int(ap2["edge_hits"])
                w_p_rec = w_p + fwht_last(deq_p_rot, 512) * d_f
            else:
                w_p_rec = w_512_f16_rec
            arm_w["ternary_h512_d512_peel2_f16lut"][p_name] = w_p_rec

            if l_idx == 35 and is_down:
                for arm in ARMS_36L:
                    l35_down_weights[arm] = arm_w[arm][p_name].float().clone()

            layer_rows.append({
                "layer": l_idx,
                "proj": p_name,
                "R": R,
                "K": K,
                "raw_excess_kurt": round(ex_raw, 4),
                "raw_row_kurt_mean": round(rkm_raw, 4),
                "raw_row_kurt_max": round(rkmax_raw, 2),
                "raw_max_over_rms": round(mr_raw, 3),
                "h64_excess_kurt": round(ex_64, 4),
                "h64_row_kurt_max": round(rkmax_64, 2),
                "h64_max_over_rms": round(mr_64, 3),
                "h512_excess_kurt": round(ex_512, 4),
                "h512_row_kurt_mean": round(rkm_512, 4),
                "h512_row_kurt_max": round(rkmax_512, 2),
                "h512_max_over_rms": round(mr_512, 3),
                "sqnr_unrot_db": round(sqnr_db_f32(w_f32, deq_u), 4),
                "sqnr_h64_db": round(sqnr_db_f32(w_f32, w_64_rec), 4),
                "sqnr_h512_f16lut_db": round(sqnr_db_f32(w_f32, w_512_f16_rec), 4),
                "sqnr_h512_f32lut_db": round(sqnr_db_f32(w_f32, w_512_f32_rec), 4),
                "sqnr_h512_peel2_db": round(sqnr_db_f32(w_f32, w_p_rec), 4),
            })

        for arm in ARMS_36L:
            aw = arm_w[arm]
            cap = (l_idx == 35 and arm == "bf16_ref")
            states[arm], cap_list = run_spark_layer_passages(
                states[arm], lt, in_norm, post_norm, g_proj,
                aw["self_attn.q_k_v_proj"], aw["self_attn.out_proj"],
                aw["mlp.gate_proj"], aw["mlp.up_proj"], aw["mlp.down_proj"],
                rope_cache, capture_mlp_in=cap,
            )
            if cap:
                l35_captured = cap_list
        del arm_w
        if (l_idx + 1) % 6 == 0 or l_idx == 35:
            print(f"[LAYER {l_idx + 1:2d}/36] elapsed={time.time() - t0:.1f}s edge_hits={total_edge_hits}", flush=True)

    # Final RMSNorm + tied LM head scoring (exact FP32 accumulation)
    final_norm_w = get_bf16("model.norm.weight")
    emb_bf16 = get_bf16("model.embedding.weight")

    def project_logits(h_list: List[torch.Tensor], use_w8: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        lgs, tgts = [], []
        for h_p, seq in zip(h_list, token_seqs):
            hn = rms_norm(h_p, final_norm_w)[:, :-1, :]
            if not use_w8:
                tiles = [F.linear(hn, emb_bf16[st:min(st + 8192, 131072)].float()) for st in range(0, 131072, 8192)]
                lg = torch.cat(tiles, dim=-1).squeeze(0).float()
            else:
                tiles = [F.linear(hn, decode_w8_tensor(emb_w8_q[st:min(st + 8192, 131072)], emb_w8_s[st:min(st + 8192, 131072)]))
                         for st in range(0, 131072, 8192)]
                lg = torch.cat(tiles, dim=-1).squeeze(0).float()
            lgs.append(lg)
            tgts.append(torch.tensor(seq[1:], dtype=torch.long))
        return torch.cat(lgs, dim=0), torch.cat(tgts, dim=0)

    ref_logits, targets_cat = project_logits(states["bf16_ref"], use_w8=False)
    ref_log_probs = F.log_softmax(ref_logits, dim=-1)
    ref_probs = ref_log_probs.exp()
    ref_top1 = ref_logits.argmax(dim=-1)
    bf16_nll = float(F.cross_entropy(ref_logits, targets_cat, reduction="sum"))
    bf16_ppl = math.exp(bf16_nll / float(scored_tokens))
    print(f"[REF FP32-ACCUM] PPL={bf16_ppl:.4f} (scale_edge_hits={total_edge_hits})", flush=True)

    # Isolated L35.down_proj real-activation evaluation (all 248 AND 244 non-BOS + ch4943 non-BOS!)
    l35_x_cat = torch.cat([m.squeeze(0).float() for _, m in l35_captured], dim=0)  # (248, 10240)
    bos_mask = torch.zeros(l35_x_cat.shape[0], dtype=torch.bool)
    bos_positions: List[int] = []
    pos = 0
    for seq in token_seqs:
        bos_mask[pos] = True
        bos_positions.append(pos)
        pos += len(seq)
    nobos_mask = ~bos_mask
    ch_max = l35_x_cat.abs().max(dim=0).values
    peak_ch = int(ch_max.argmax())
    peak_act = float(ch_max[peak_ch])
    nobos_all_ch_peak_act = float(l35_x_cat[nobos_mask].abs().max())
    nobos_peak_ch_act = float(l35_x_cat[nobos_mask, peak_ch].abs().max())
    y_l35_ref_cat = F.linear(l35_x_cat, l35_down_weights["bf16_ref"])
    all248_sig_rms = float(y_l35_ref_cat.double().pow(2).mean().sqrt())
    nobos_sig_rms = float(y_l35_ref_cat[nobos_mask].double().pow(2).mean().sqrt())
    bos_energy_frac = float(y_l35_ref_cat[bos_mask].double().pow(2).sum() / y_l35_ref_cat.double().pow(2).sum())

    l35_rows: List[Dict[str, object]] = []
    l35_f16_logits = None
    l35_f32_logits = None
    for arm in ARMS_36L:
        w_d = l35_down_weights[arm]
        y_cand_list = [res2 + F.linear(mlp_in, w_d) for res2, mlp_in in l35_captured]
        y_cand_cat = F.linear(l35_x_cat, w_d)
        act_sqnr = 0.0 if arm == "bf16_ref" else sqnr_db_f32(y_l35_ref_cat, y_cand_cat)
        act_rmse = float((y_l35_ref_cat - y_cand_cat).pow(2).mean().sqrt())
        act_max_err = float((y_l35_ref_cat - y_cand_cat).abs().max())
        nobos_sqnr = 0.0 if arm == "bf16_ref" else sqnr_db_f32(y_l35_ref_cat[nobos_mask], y_cand_cat[nobos_mask])
        nobos_rmse = float((y_l35_ref_cat[nobos_mask] - y_cand_cat[nobos_mask]).pow(2).mean().sqrt())
        lg_iso, _ = project_logits(y_cand_list, use_w8=False)
        if arm == "ternary_h512_d512_f16lut":
            l35_f16_logits = lg_iso
        elif arm == "ternary_h512_d512_f32lut":
            l35_f32_logits = lg_iso
        nll = float(F.cross_entropy(lg_iso, targets_cat, reduction="sum"))
        ppl = math.exp(nll / float(scored_tokens))
        top1_m = int((lg_iso.argmax(dim=-1) == ref_top1).sum())
        kl = float((ref_probs * (ref_log_probs - F.log_softmax(lg_iso, dim=-1))).sum(dim=-1).mean())
        lrmse = float((lg_iso - ref_logits).pow(2).mean().sqrt())
        l35_rows.append({
            "arm": arm,
            "act_out_sqnr_db": round(act_sqnr, 4),
            "act_out_rmse": round(act_rmse, 6),
            "act_out_max_abs": round(act_max_err, 4),
            "nobos_out_sqnr_db": round(nobos_sqnr, 4),
            "nobos_out_rmse": round(nobos_rmse, 6),
            "ppl": round(ppl, 4),
            "ppl_delta_pct": round((ppl / bf16_ppl - 1.0) * 100.0, 2),
            "top1_matches": top1_m,
            "top1_pct": round(100.0 * top1_m / float(scored_tokens), 2),
            "kl_vs_bf16": round(kl, 6),
            "logit_rmse_vs_bf16": round(lrmse, 4),
        })
        print(f"[L35.down ISO {arm:30s}] all248={act_sqnr:5.2f} dB (noBOS={nobos_sqnr:5.2f} dB) | max={act_max_err:6.2f} | PPL={ppl:6.2f} | Top1={top1_m}/244 | KL={kl:.4f}", flush=True)

    req(l35_f16_logits is not None and l35_f32_logits is not None, "L35 LUT logits missing")
    l35_lut_drift_rmse = float((l35_f16_logits - l35_f32_logits).pow(2).mean().sqrt())
    l35_lut_drift_max = float((l35_f16_logits - l35_f32_logits).abs().max())
    l35_lut_top1_agree = int((l35_f16_logits.argmax(dim=-1) == l35_f32_logits.argmax(dim=-1)).sum())

    # BF16 weight re-rounding control on isolated L35 (proving BF16 weight cast masks true FP32 LUT drift!)
    w512_f16_bf = l35_down_weights["ternary_h512_d512_f16lut"].to(torch.bfloat16).float()
    w512_f32_bf = l35_down_weights["ternary_h512_d512_f32lut"].to(torch.bfloat16).float()
    lg_bf_f16, _ = project_logits([res2 + F.linear(mlp_in, w512_f16_bf) for res2, mlp_in in l35_captured], use_w8=False)
    lg_bf_f32, _ = project_logits([res2 + F.linear(mlp_in, w512_f32_bf) for res2, mlp_in in l35_captured], use_w8=False)
    l35_bf16_same_lut_rmse = float((l35_f16_logits - lg_bf_f16).pow(2).mean().sqrt())
    l35_bf16_f16_vs_f32_rmse = float((lg_bf_f16 - lg_bf_f32).pow(2).mean().sqrt())

    # 7-diagonal multi-seed stability evaluation on isolated L35.down_proj (21 rows)
    w_l35_orig = l35_down_weights["bf16_ref"]
    w_l35_rem, w_l35_peel, _, _ = peel2_split(w_l35_orig)
    seed7_rows: List[Dict[str, object]] = []
    for s_idx, seed_val in enumerate(L35_SEVEN_SEEDS):
        d_f = rademacher_diag_i8(10240, seed_val).float()
        dq64, _, _ = quantize_ternary_143_80(fwht_last(w_l35_orig * d_f, 64))
        w64 = fwht_last(dq64, 64) * d_f
        dq512, _, _ = quantize_ternary_143_80(fwht_last(w_l35_orig * d_f, 512))
        w512 = fwht_last(dq512, 512) * d_f
        dqp2, _, _ = quantize_ternary_143_80(fwht_last(w_l35_rem * d_f, 512))
        wp2 = w_l35_peel + fwht_last(dqp2, 512) * d_f
        for arm_s, w_s in (
            ("ternary_h64_d64_f16lut", w64),
            ("ternary_h512_d512_f16lut", w512),
            ("ternary_h512_d512_peel2_f16lut", wp2),
        ):
            yc_list = [res2 + F.linear(mlp_in, w_s) for res2, mlp_in in l35_captured]
            yc_cat = F.linear(l35_x_cat, w_s)
            asq = sqnr_db_f32(y_l35_ref_cat, yc_cat)
            armse = float((y_l35_ref_cat - yc_cat).pow(2).mean().sqrt())
            amax = float((y_l35_ref_cat - yc_cat).abs().max())
            nsq = sqnr_db_f32(y_l35_ref_cat[nobos_mask], yc_cat[nobos_mask])
            nrmse = float((y_l35_ref_cat[nobos_mask] - yc_cat[nobos_mask]).pow(2).mean().sqrt())
            lg_s, _ = project_logits(yc_list, use_w8=False)
            nll_s = float(F.cross_entropy(lg_s, targets_cat, reduction="sum"))
            ppl_s = math.exp(nll_s / float(scored_tokens))
            t1_s = int((lg_s.argmax(dim=-1) == ref_top1).sum())
            kl_s = float((ref_probs * (ref_log_probs - F.log_softmax(lg_s, dim=-1))).sum(dim=-1).mean())
            lr_s = float((lg_s - ref_logits).pow(2).mean().sqrt())
            seed7_rows.append({
                "seed_idx": s_idx,
                "seed": seed_val,
                "arm": arm_s,
                "act_out_sqnr_db": round(asq, 4),
                "act_out_rmse": round(armse, 6),
                "act_out_max_abs": round(amax, 4),
                "nobos_out_sqnr_db": round(nsq, 4),
                "nobos_out_rmse": round(nrmse, 6),
                "ppl": round(ppl_s, 4),
                "top1_matches": t1_s,
                "kl_vs_bf16": round(kl_s, 6),
                "logit_rmse_vs_bf16": round(lr_s, 4),
            })
    for arm_s in ("ternary_h64_d64_f16lut", "ternary_h512_d512_f16lut", "ternary_h512_d512_peel2_f16lut"):
        ss = [r for r in seed7_rows if r["arm"] == arm_s]
        sqs = [float(r["act_out_sqnr_db"]) for r in ss]
        ppls = [float(r["ppl"]) for r in ss]
        print(f"[7-SEED {arm_s:30s}] all248 SQNR={min(sqs):.2f}–{max(sqs):.2f} dB | PPL={min(ppls):.2f}–{max(ppls):.2f}", flush=True)

    # Full 36-layer 244-token scoring
    w4_5t_bytes = 36 * (6144 * 572 + 2560 * 916 + 10240 * 572 + 10240 * 572 + 2560 * 2288)
    gproj_bytes = 36 * 16 * 2560 * 2
    lm_w8_bytes = 131072 * (2560 + 40 * 2)
    peel2_bytes = 36 * 2560 * 12
    tot_5t_bytes = w4_5t_bytes + gproj_bytes + lm_w8_bytes
    payload_map = {
        "bf16_ref": 4_112_079_360 * 2,
        "ternary_unrot_f16lut": tot_5t_bytes,
        "ternary_h64_d64_f16lut": tot_5t_bytes,
        "ternary_h512_d512_f16lut": tot_5t_bytes,
        "ternary_h512_d512_f32lut": tot_5t_bytes,
        "ternary_h512_d512_peel2_f16lut": tot_5t_bytes + peel2_bytes,
    }
    sqnr_col_map = {
        "ternary_unrot_f16lut": "sqnr_unrot_db",
        "ternary_h64_d64_f16lut": "sqnr_h64_db",
        "ternary_h512_d512_f16lut": "sqnr_h512_f16lut_db",
        "ternary_h512_d512_f32lut": "sqnr_h512_f32lut_db",
        "ternary_h512_d512_peel2_f16lut": "sqnr_h512_peel2_db",
    }

    eval_36l_rows: List[Dict[str, object]] = []
    full_f16_logits = None
    full_f32_logits = None
    for arm in ARMS_36L:
        if arm == "bf16_ref":
            lg = ref_logits
            w4_m = dp_m = l35_d = min_w = 0.0
        else:
            lg, _ = project_logits(states[arm], use_w8=True)
            if arm == "ternary_h512_d512_f16lut":
                full_f16_logits = lg
            elif arm == "ternary_h512_d512_f32lut":
                full_f32_logits = lg
            col = sqnr_col_map[arm]
            vals = [float(r[col]) for r in layer_rows]
            dp_vals = [float(r[col]) for r in layer_rows if r["proj"] == "mlp.down_proj"]
            l35_d = [float(r[col]) for r in layer_rows if r["layer"] == 35 and r["proj"] == "mlp.down_proj"][0]
            w4_m = sum(vals) / len(vals)
            dp_m = sum(dp_vals) / len(dp_vals)
            min_w = min(vals)
        nonfin = int((~torch.isfinite(lg)).sum())
        nll = float(F.cross_entropy(lg, targets_cat, reduction="sum"))
        ppl = math.exp(min(nll / float(scored_tokens), 60.0))
        top1_m = int((lg.argmax(dim=-1) == ref_top1).sum())
        kl = float((ref_probs * (ref_log_probs - F.log_softmax(lg, dim=-1))).sum(dim=-1).mean())
        lrmse = float((lg - ref_logits).pow(2).mean().sqrt())
        eval_36l_rows.append({
            "arm": arm,
            "payload_bytes": payload_map[arm],
            "payload_gib": round(payload_map[arm] / (1024.0 ** 3), 4),
            "w4_mean_sqnr_db": round(w4_m, 4),
            "down_proj_mean_sqnr_db": round(dp_m, 4),
            "l35_down_proj_sqnr_db": round(l35_d, 4),
            "min_w4_sqnr_db": round(min_w, 4),
            "nll_sum": round(nll, 4),
            "ppl": round(ppl, 4),
            "top1_matches": top1_m,
            "top1_pct": round(100.0 * top1_m / float(scored_tokens), 2),
            "kl_vs_bf16": round(kl, 6),
            "logit_rmse_vs_bf16": round(lrmse, 4),
            "nonfinite_logits": nonfin,
        })
        print(f"[36L {arm:30s}] W4={w4_m:5.2f} dB (L35={l35_d:5.2f}) | PPL={ppl:10.2f} | Top1={top1_m}/244 | KL={kl:.4f} | LogitRMSE={lrmse:.4f}", flush=True)

    req(full_f16_logits is not None and full_f32_logits is not None, "36L LUT logits missing")
    full_lut_drift_rmse = float((full_f16_logits - full_f32_logits).pow(2).mean().sqrt())
    full_lut_drift_max = float((full_f16_logits - full_f32_logits).abs().max())
    full_lut_top1_agree = int((full_f16_logits.argmax(dim=-1) == full_f32_logits.argmax(dim=-1)).sum())
    print(
        f"[TRUE FP32 LUT DRIFT] L35-iso RMSE={l35_lut_drift_rmse:.6f} (max={l35_lut_drift_max:.5f}, agree={l35_lut_top1_agree}/244) "
        f"| BF16-reround ctrl={l35_bf16_same_lut_rmse:.5f} (f16v32={l35_bf16_f16_vs_f32_rmse:.5f}) "
        f"| 36L RMSE={full_lut_drift_rmse:.6f} (max={full_lut_drift_max:.5f}, agree={full_lut_top1_agree}/244)",
        flush=True,
    )

    # Save CSVs & cert JSON
    args.data_dir.mkdir(parents=True, exist_ok=True)
    with (args.data_dir / "spark_180_kurtosis_sqnr.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(layer_rows)

    with (args.data_dir / "spark_l35_down_real_act_eval.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(l35_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(l35_rows)

    with (args.data_dir / "spark_l35_down_7seed.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seed7_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(seed7_rows)

    with (args.data_dir / "spark_36l_ternary_244tok.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eval_36l_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(eval_36l_rows)

    l35_k = [r for r in layer_rows if r["layer"] == 35 and r["proj"] == "mlp.down_proj"][0]
    cert = {
        "schema": "spark_x26_4b_ternary_fwht512_cert_v2",
        "upstream_repo": "XHToken/Spark-X2.6-4B",
        "upstream_revision": "12ccdad6047e5a42fc84915b73ec854b50b6cba5",
        "upstream_license": "Apache-2.0",
        "upstream_shard_sha256": shard_shas,
        "ih4_companion_repo": "ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4",
        "ih4_companion_license": "Apache-2.0",
        "ih4_model_safetensors_sha256": ih4_sha,
        "logical_params": 4_112_079_360,
        "w4_matrices": 180,
        "w4_k_divisible_by_512": 180,
        "w4_k_divisible_by_640": 144,
        "w4_out_proj_k4096_tail_exact": 36,
        "ternary_5t_w4_bytes": w4_5t_bytes,
        "ternary_5t_total_stream_bytes": tot_5t_bytes,
        "ternary_5t_peel2_extra_bytes": peel2_bytes,
        "ternary_2b_w4_bytes": 3_774_873_600 * 35 // 128,
        "log_scale_bias": int(LOG_SCALE_BIAS),
        "scale_search_window": [SCALE_LO_OFF, SCALE_HI_OFF],
        "total_scale_window_edge_hits": total_edge_hits,
        "eval_matmul_precision": "fp32_accum_matching_metal",
        "tied_w8_sqnr_db": round(w8_sqnr_db, 4),
        "token_ids_sha256": tok_sha,
        "scored_tokens": scored_tokens,
        "passage_lengths": [len(s) for s in token_seqs],
        "bf16_ref_ppl": round(bf16_ppl, 4),
        "l35_down_peak_channel": peak_ch,
        "l35_down_peak_activation": round(peak_act, 4),
        "l35_down_nobos_all_channels_peak_activation": round(nobos_all_ch_peak_act, 4),
        "l35_down_ch4943_nobos_peak_activation": round(nobos_peak_ch_act, 4),
        "l35_down_bos_positions": bos_positions,
        "l35_down_bos_output_energy_pct": round(bos_energy_frac * 100.0, 2),
        "l35_down_all248_signal_rms": round(all248_sig_rms, 6),
        "l35_down_nobos_signal_rms": round(nobos_sig_rms, 6),
        "l35_down_kurtosis": {
            "raw_excess_kurt": l35_k["raw_excess_kurt"],
            "raw_row_kurt_max": l35_k["raw_row_kurt_max"],
            "raw_max_over_rms": l35_k["raw_max_over_rms"],
            "h64_excess_kurt": l35_k["h64_excess_kurt"],
            "h64_max_over_rms": l35_k["h64_max_over_rms"],
            "h512_excess_kurt": l35_k["h512_excess_kurt"],
            "h512_row_kurt_max": l35_k["h512_row_kurt_max"],
            "h512_max_over_rms": l35_k["h512_max_over_rms"],
        },
        "lut_f16_vs_f32_real_model_drift": {
            "l35_iso_fp32_logit_rmse": round(l35_lut_drift_rmse, 6),
            "l35_iso_fp32_logit_max_abs": round(l35_lut_drift_max, 5),
            "l35_iso_fp32_top1_agree": l35_lut_top1_agree,
            "l35_iso_bf16_reround_same_lut_rmse": round(l35_bf16_same_lut_rmse, 6),
            "l35_iso_bf16_reround_f16_vs_f32_rmse": round(l35_bf16_f16_vs_f32_rmse, 6),
            "full_36l_fp32_logit_rmse": round(full_lut_drift_rmse, 6),
            "full_36l_fp32_logit_max_abs": round(full_lut_drift_max, 5),
            "full_36l_fp32_top1_agree": full_lut_top1_agree,
        },
        "runtime_env": {
            "python_version": ".".join(map(str, sys.version_info[:3])),
            "torch_version": torch.__version__,
        },
    }
    (args.data_dir / "spark_ternary_cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] 36L FP32 uncapped ternary + kurtosis + L35-iso + 7-seed eval completed in {time.time() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
