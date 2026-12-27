#!/usr/bin/env python3
"""Full 36-layer real-weight Spark-X2.6-4B (Apache-2.0) IH-4 vs LUT4 ablation runner.

Streams one layer at a time from standard Hugging Face cache (~/.cache/huggingface/hub)
holding ~1.8 GiB of quantized layer copies per layer (instead of the full 7.66 GiB BF16
checkpoint), and zero model weights are stored inside the study directory.
Evaluates the exact 244-token 4-passage protocol (token_ids_sha256: a23fbe31...) across
BF16 reference, published SphereMap v2 Tier 2 IH-4, and 8 controlled LUT4 (S63) arms
isolating RMS vs 3-step LS scaling, Peel2 outlier peeling, H_64, and H_512 + D_512.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

from safetensors import safe_open
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

GROUP = 64
SEED = 0x9E375A5A & 0x3FFFF
M0 = (0x6A09E667, 0xBB67AE85, 0x3C6EF373, 0xA54FF53B)
M1 = (0x510E527F, 0x9B05688D, 0x1F83D9AB, 0x5BE0CD19)

S63_TUPLE = (
    -2.62109375, -1.9951171875, -1.5615234375, -1.2109375,
    -0.90673828125, -0.63037109375, -0.37109375, -0.1224365234375,
     0.1224365234375,  0.37109375,  0.63037109375,  0.90673828125,
     1.2109375,  1.5615234375,  1.9951171875,  2.62109375,
)
S63 = torch.tensor(S63_TUPLE, dtype=torch.float32)
S63_MIDS = 0.5 * (S63[:-1] + S63[1:])

EXPECTED_TOKEN_SHA256 = "a23fbe31d0084082ee58b1a737977956056e84318f9822fe655c550d7673d8e1"
EXPECTED_IH4_MODEL_SHA256 = "c4f277d3641f18db399a2f04814163026f6a0563661842ac4941a91b010eb9c9"
EXPECTED_BASE_SHARD_SHAS = [
    "9ba8a59a47ce4197d5c749c76c04272e0b4b880747b31b9167a82d8757e90665",
    "f0cad973670dda858a177d62a1845f9ec3c3e2a7a1cdbd34f98ab6789fbd452d",
    "479c8aecd24d1d4c6c2243541b36acc6a84df4c0706a7ccaacda748eac46b8e8",
    "766cd843c58676b0be533b465368a76f574f36bea074f4d16f7e37d910423d08",
    "e2cb22cc6aa1dccdc30042170841058a1a8cffb7e9eb57356c86ae14fc4ca0e3",
]

ARMS = [
    "bf16_ref",
    "ih4_published",
    "lut4_unrot_down_rms",
    "lut4_unrot_down_peel2_rms",
    "lut4_unrot_down_ls3",
    "lut4_unrot_down_peel2_ls3",
    "lut4_h64_nodiag_all180_rms",
    "lut4_h64_d64_all180_ls3",
    "lut4_h512_d512_all180_ls3",
    "lut4_h512_d512_peel2_ls3",
]

PROJ_SPECS = [
    ("self_attn.q_k_v_proj", (6144, 2560)),
    ("self_attn.out_proj", (2560, 4096)),
    ("mlp.gate_proj", (10240, 2560)),
    ("mlp.up_proj", (10240, 2560)),
    ("mlp.down_proj", (2560, 10240)),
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


def hadamard_sum_int64(code: torch.Tensor) -> torch.Tensor:
    lanes = torch.arange(GROUP, device=code.device)
    res = code
    for stride in (1, 2, 4, 8, 16, 32):
        res = torch.where((lanes & stride) != 0, -res, res) + res[..., lanes ^ stride]
    return res


def decode_w8_tensor(q_i8: torch.Tensor, scales_f16: torch.Tensor) -> torch.Tensor:
    sc = scales_f16.float().unsqueeze(-1)
    res = (q_i8.reshape(*sc.shape[:-1], GROUP).float() * sc).half().float()
    res = torch.where(sc > 0.0, res, 0.0)
    return res.reshape(q_i8.shape[0], -1).to(torch.bfloat16)


def decode_ih4_tensor(coarse_u8: torch.Tensor, scales_f16: torch.Tensor, fine_u8: torch.Tensor) -> torch.Tensor:
    sc = scales_f16.float().unsqueeze(-1)
    coarse = coarse_u8.reshape(*sc.shape[:-1], 16).long()
    fine = fine_u8.reshape_as(coarse).long()
    idx = torch.arange(16, dtype=torch.long)
    previous = torch.cat((torch.full_like(coarse[..., :1], SEED & 255), coarse[..., :-1]), dim=-1)
    init_hi = torch.tensor([(SEED >> 8) & 3, SEED & 3], dtype=torch.long)
    high = torch.cat((init_hi.expand(*coarse.shape[:-1], 2), coarse[..., :-2]), dim=-1) & 3
    state = (high << 16) | (previous << 8) | coarse
    m0 = torch.tensor(M0, dtype=torch.long)[idx % 4]
    m1 = torch.tensor(M1, dtype=torch.long)[idx % 4]
    a = (state * m0) & 0xFFFFFFFF
    rot = ((state >> 7) | (state << 11)) & 0x3FFFF
    b = (rot * m1) & 0xFFFFFFFF
    sums = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)
    lane = torch.arange(4, dtype=torch.long)
    code = 2 * (((sums.unsqueeze(-1) >> (lane * 8)) & 255) - 30) + 10 * ((fine.unsqueeze(-1) >> (lane * 2)) & 3) - 15
    code = hadamard_sum_int64(code.reshape(*sc.shape[:-1], GROUP))
    res = code.float() * (sc * 0.0065)
    res = torch.where(sc > 0.0, res, 0.0)
    return res.reshape(coarse_u8.shape[0], -1).to(torch.bfloat16)


def quantize_s63_core(mat_f32: torch.Tensor, use_ls3: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (dequant_f32, qindices_u8_packed, scales_f16) using exact S63 + FP16 rounding."""
    r, k = mat_f32.shape
    g = mat_f32.reshape(r, k // GROUP, GROUP)
    s = g.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-8).half().float()
    if use_ls3:
        for _ in range(3):
            ix = torch.bucketize(g / s.clamp(min=1e-8), S63_MIDS)
            c = S63[ix]
            s = ((g * c).sum(-1, keepdim=True) / c.pow(2).sum(-1, keepdim=True).clamp(min=1e-12)).clamp(min=1e-8).half().float()
    ix = torch.bucketize(g / s.clamp(min=1e-8), S63_MIDS)
    deq = (S63[ix] * s).half().float().reshape(r, k)
    ix_u8 = ix.reshape(r, k // 2, 2).to(torch.uint8)
    packed = (ix_u8[..., 0] & 15) | ((ix_u8[..., 1] & 15) << 4)
    return deq, packed.contiguous(), s.squeeze(-1).half().contiguous()


def rademacher_diag(k: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, 2, (k,), generator=g, dtype=torch.int64).float() * 2.0 - 1.0


def peel2_split(w_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    top2_idx = w_f32.abs().topk(2, dim=-1).indices
    top2_val = w_f32.gather(-1, top2_idx)
    w_peel = torch.zeros_like(w_f32)
    w_peel.scatter_(-1, top2_idx, top2_val)
    return w_f32 - w_peel, w_peel, top2_idx.to(torch.uint16).contiguous(), top2_val.float().contiguous()


def quantize_variant(
    w_f32: torch.Tensor,
    arm: str,
    is_down: bool,
    layer_idx: int,
    proj_idx: int,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Quantize one BF16 matrix into the requested LUT4 ablation arm; return BF16 approx + packed artifacts."""
    k = w_f32.shape[1]
    diag_seed = 20261226 + layer_idx * 17 + proj_idx
    if arm == "lut4_unrot_down_rms":
        if is_down:
            deq, pk, sc = quantize_s63_core(w_f32, use_ls3=False)
            return deq.to(torch.bfloat16), {"qidx": pk, "scales": sc}
        w_rot = fwht_last(w_f32, 64)
        deq_rot, pk, sc = quantize_s63_core(w_rot, use_ls3=False)
        return fwht_last(deq_rot, 64).to(torch.bfloat16), {"qidx": pk, "scales": sc}
    if arm == "lut4_unrot_down_peel2_rms":
        if is_down:
            w_rem, w_p, pi, pv = peel2_split(w_f32)
            deq, pk, sc = quantize_s63_core(w_rem, use_ls3=False)
            return (deq + w_p).to(torch.bfloat16), {"qidx": pk, "scales": sc, "peel_idx": pi, "peel_val": pv}
        w_rot = fwht_last(w_f32, 64)
        deq_rot, pk, sc = quantize_s63_core(w_rot, use_ls3=False)
        return fwht_last(deq_rot, 64).to(torch.bfloat16), {"qidx": pk, "scales": sc}
    if arm == "lut4_unrot_down_ls3":
        if is_down:
            deq, pk, sc = quantize_s63_core(w_f32, use_ls3=True)
            return deq.to(torch.bfloat16), {"qidx": pk, "scales": sc}
        w_rot = fwht_last(w_f32, 64)
        deq_rot, pk, sc = quantize_s63_core(w_rot, use_ls3=True)
        return fwht_last(deq_rot, 64).to(torch.bfloat16), {"qidx": pk, "scales": sc}
    if arm == "lut4_unrot_down_peel2_ls3":
        if is_down:
            w_rem, w_p, pi, pv = peel2_split(w_f32)
            deq, pk, sc = quantize_s63_core(w_rem, use_ls3=True)
            return (deq + w_p).to(torch.bfloat16), {"qidx": pk, "scales": sc, "peel_idx": pi, "peel_val": pv}
        w_rot = fwht_last(w_f32, 64)
        deq_rot, pk, sc = quantize_s63_core(w_rot, use_ls3=True)
        return fwht_last(deq_rot, 64).to(torch.bfloat16), {"qidx": pk, "scales": sc}
    if arm == "lut4_h64_nodiag_all180_rms":
        w_rot = fwht_last(w_f32, 64)
        deq_rot, pk, sc = quantize_s63_core(w_rot, use_ls3=False)
        return fwht_last(deq_rot, 64).to(torch.bfloat16), {"qidx": pk, "scales": sc}
    if arm == "lut4_h64_d64_all180_ls3":
        d = rademacher_diag(k, diag_seed)
        w_rot = fwht_last(w_f32 * d, 64)
        deq_rot, pk, sc = quantize_s63_core(w_rot, use_ls3=True)
        return (fwht_last(deq_rot, 64) * d).to(torch.bfloat16), {"qidx": pk, "scales": sc, "diag": d}
    if arm == "lut4_h512_d512_all180_ls3":
        d = rademacher_diag(k, diag_seed)
        w_rot = fwht_last(w_f32 * d, 512)
        deq_rot, pk, sc = quantize_s63_core(w_rot, use_ls3=True)
        return (fwht_last(deq_rot, 512) * d).to(torch.bfloat16), {"qidx": pk, "scales": sc, "diag": d}
    if arm == "lut4_h512_d512_peel2_ls3":
        d = rademacher_diag(k, diag_seed)
        if is_down:
            w_rem, w_p, pi, pv = peel2_split(w_f32)
            w_rot = fwht_last(w_rem * d, 512)
            deq_rot, pk, sc = quantize_s63_core(w_rot, use_ls3=True)
            return (w_p + fwht_last(deq_rot, 512) * d).to(torch.bfloat16), {
                "qidx": pk, "scales": sc, "diag": d, "peel_idx": pi, "peel_val": pv
            }
        w_rot = fwht_last(w_f32 * d, 512)
        deq_rot, pk, sc = quantize_s63_core(w_rot, use_ls3=True)
        return (fwht_last(deq_rot, 512) * d).to(torch.bfloat16), {"qidx": pk, "scales": sc, "diag": d}
    raise ValueError(f"Unknown arm {arm}")


def sqnr_db(w_orig_f32: torch.Tensor, w_hat_bf16: torch.Tensor) -> float:
    w0 = w_orig_f32.double()
    w1 = w_hat_bf16.double()
    sig = float(w0.pow(2).sum())
    err = float((w0 - w1).pow(2).sum())
    return 10.0 * math.log10(sig / max(err, 1e-30))


# Exact Spark2_5 math matching modeling_spark.py verbatim
def rms_norm(x: torch.Tensor, weight_bf16: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    in_dt = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return (weight_bf16.float() * xf).to(in_dt)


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
        return torch.cat([xr, xf[..., rdim:]], dim=-1).to(x.dtype)
    return (xf * c + rotate_half(xf) * s).to(x.dtype)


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
) -> List[torch.Tensor]:
    out_passages: List[torch.Tensor] = []
    scale = 1.0 / math.sqrt(256.0)
    for h_in in h_passages:
        seq_len = h_in.shape[1]
        residual = h_in  # FP32 residual stream (modeling_spark.py:369)
        x = rms_norm(h_in, in_norm_w).to(torch.bfloat16)

        qkv = F.linear(x, w_qkv)
        q = qkv[..., :4096].view(1, seq_len, 16, 256).transpose(1, 2)
        k = qkv[..., 4096:5120].view(1, seq_len, 4, 256).transpose(1, 2)
        v = qkv[..., 5120:].view(1, seq_len, 4, 256).transpose(1, 2)
        gate_score = F.linear(x, g_proj_w).view(1, seq_len, 16, 1).transpose(1, 2)

        cos, sin = rope_cache[(layer_type, seq_len)]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        k_rep = k[:, :, None, :, :].expand(1, 4, 4, seq_len, 256).reshape(1, 16, seq_len, 256)
        v_rep = v[:, :, None, :, :].expand(1, 4, 4, seq_len, 256).reshape(1, 16, seq_len, 256)

        scores = torch.matmul(q, k_rep.transpose(2, 3)) * scale
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), dtype=scores.dtype), diagonal=1)
        if layer_type == "sliding_attention" and seq_len > 512:
            mask = mask + torch.tril(torch.full((seq_len, seq_len), float("-inf"), dtype=scores.dtype), diagonal=-512)
        scores = scores + mask.unsqueeze(0).unsqueeze(0)
        scores = scores - scores.max(dim=-1, keepdim=True).values
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out = torch.matmul(probs, v_rep)

        gate = torch.sigmoid(gate_score.float()).to(attn_out.dtype)
        attn_out = (attn_out * gate).transpose(1, 2).contiguous().view(1, seq_len, 4096)
        attn_out = F.linear(attn_out, w_out)
        h = residual + attn_out

        residual2 = h
        x2 = rms_norm(h, post_norm_w).to(torch.bfloat16)
        g_act = F.gelu(F.linear(x2, w_gate), approximate="none")
        u_act = F.linear(x2, w_up)
        mlp_out = F.linear(g_act * u_act, w_down)
        out_passages.append(residual2 + mlp_out)
    return out_passages


def run_metal_real_parity(
    metal_bin: Path,
    scratch_dir: Path,
    mode: str,
    label: str,
    r: int,
    k: int,
    x_f32: torch.Tensor,
    y_ref_f32: torch.Tensor,
    artifacts: Dict[str, torch.Tensor],
) -> Dict[str, object]:
    tmp = scratch_dir / f"parity_{label}_{mode}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        (tmp / "x.f32").write_bytes(x_f32.contiguous().numpy().tobytes())
        (tmp / "y_ref.f32").write_bytes(y_ref_f32.contiguous().numpy().tobytes())
        if mode == "ih4":
            (tmp / "coarse.u8").write_bytes(artifacts["coarse"].contiguous().numpy().tobytes())
            (tmp / "fine.u8").write_bytes(artifacts["fine"].contiguous().numpy().tobytes())
            (tmp / "scales.f16").write_bytes(artifacts["scales"].contiguous().view(torch.uint16).numpy().tobytes())
        else:
            (tmp / "qidx.u4").write_bytes(artifacts["qidx"].contiguous().numpy().tobytes())
            (tmp / "scales.f16").write_bytes(artifacts["scales"].contiguous().view(torch.uint16).numpy().tobytes())
            (tmp / "diag.f32").write_bytes(artifacts["diag"].contiguous().numpy().tobytes())
            if mode == "lut4_h512_peel2":
                (tmp / "peel_idx.u16").write_bytes(artifacts["peel_idx"].contiguous().numpy().tobytes())
                (tmp / "peel_val.f32").write_bytes(artifacts["peel_val"].contiguous().numpy().tobytes())
        proc = subprocess.run(
            [str(metal_bin), "verify_real", mode, str(r), str(k), str(tmp)],
            check=True, capture_output=True, text=True,
        )
        res = json.loads(proc.stdout.strip())
        res["tensor"] = label
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--metal-bin", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--base-dir", type=Path, default=None)
    ap.add_argument("--ih4-dir", type=Path, default=None)
    ap.add_argument("--parity-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)

    base_dir = args.base_dir or find_hf_snapshot("XHToken/Spark-X2.6-4B", "12ccdad6047e5a42fc84915b73ec854b50b6cba5")
    ih4_dir = args.ih4_dir or find_hf_snapshot("ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4", "1df7822565707ead570aa3baae7352e5581b071d")

    # 1. Verify upstream BF16 shards & published IH-4 artifact hashes
    base_shards = sorted(base_dir.glob("model-*.safetensors"))
    req(len(base_shards) == 5, f"expected 5 BF16 shards, got {len(base_shards)}")
    shard_shas = [sha256_file(p) for p in base_shards]
    req(shard_shas == EXPECTED_BASE_SHARD_SHAS, f"BF16 shard SHA mismatch: {shard_shas}")
    ih4_st_path = ih4_dir / "model.safetensors"
    ih4_sha = sha256_file(ih4_st_path)
    req(ih4_sha == EXPECTED_IH4_MODEL_SHA256, f"IH4 model.safetensors SHA mismatch: {ih4_sha}")

    ev_receipt = json.loads((ih4_dir / "eval_nvml_receipt.json").read_text(encoding="utf-8"))
    qm_doc = json.loads((ih4_dir / "quant_manifest.json").read_text(encoding="utf-8"))
    cfg = json.loads((ih4_dir / "config.json").read_text(encoding="utf-8"))
    layer_types: List[str] = cfg["layer_types"]
    req(len(layer_types) == 36, "expected 36 layer_types")

    # 2. Exact 244-token 4-passage tokenization + SHA-256 lock
    tok = Tokenizer.from_file(str(ih4_dir / "tokenizer.json"))
    if hasattr(tok, "compile"):  # tokenizers >= 1.0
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
    req(tok_sha == EXPECTED_TOKEN_SHA256, f"token_ids_sha256 mismatch: {tok_sha}")
    req(scored_tokens == 244, f"scored_tokens={scored_tokens} != 244")
    print(f"[CERT] Shards 5/5 OK, IH4 model OK ({ih4_sha[:12]}), 244 tokens OK ({tok_sha[:12]})", flush=True)

    # Precompute RoPE cos/sin for all (layer_type, seq_len) pairs
    rope_cache: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    for lt in ("sliding_attention", "full_attention"):
        rp = cfg["rope_parameters"][lt]
        for s in token_seqs:
            rope_cache[(lt, len(s))] = compute_rope(len(s), 256, float(rp["rope_theta"]), float(rp["partial_rotary_factor"]))

    # Open BF16 index & IH4 safetensors handle
    weight_map: Dict[str, str] = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shard_handles: Dict[str, object] = {}

    def get_bf16(name: str) -> torch.Tensor:
        fn = weight_map[name]
        if fn not in shard_handles:
            shard_handles[fn] = safe_open(base_dir / fn, framework="pt", device="cpu")
        return shard_handles[fn].get_tensor(name)

    ih4_f = safe_open(ih4_st_path, framework="pt", device="cpu")

    if args.parity_only:
        parity_rows_only: List[Dict[str, object]] = []
        ordered_targets = [
            (0, 0, "self_attn.q_k_v_proj", (6144, 2560)),
            (35, 1, "self_attn.out_proj", (2560, 4096)),
            (35, 2, "mlp.gate_proj", (10240, 2560)),
            (35, 4, "mlp.down_proj", (2560, 10240)),
        ]
        for l_idx, p_idx, p_name, p_shape in ordered_targets:
            full_key = f"model.layers.{l_idx}.{p_name}.weight"
            stem = f"model.layers.{l_idx}.{p_name}"
            is_down = (p_name == "mlp.down_proj")
            w_f32 = get_bf16(full_key).float()
            g_rng = torch.Generator(device="cpu").manual_seed(777 + l_idx * 31 + p_idx)
            x_probe = (torch.randn(p_shape[1], generator=g_rng, dtype=torch.float32) * 0.5).contiguous()

            c_u8 = ih4_f.get_tensor(f"{stem}.tfp6_coarse_u8")
            s_f16 = ih4_f.get_tensor(f"{stem}.scales_f16")
            f_u8 = ih4_f.get_tensor(f"{stem}.tfp6_fine_u8")
            sc_u = s_f16.float().unsqueeze(-1)
            c_l = c_u8.reshape(*sc_u.shape[:-1], 16).long()
            f_l = f_u8.reshape_as(c_l).long()
            ix16 = torch.arange(16, dtype=torch.long)
            pr = torch.cat((torch.full_like(c_l[..., :1], SEED & 255), c_l[..., :-1]), dim=-1)
            ih = torch.tensor([(SEED >> 8) & 3, SEED & 3], dtype=torch.long)
            hi = torch.cat((ih.expand(*c_l.shape[:-1], 2), c_l[..., :-2]), dim=-1) & 3
            st_u = (hi << 16) | (pr << 8) | c_l
            aa = (st_u * torch.tensor(M0, dtype=torch.long)[ix16 % 4]) & 0xFFFFFFFF
            rr = ((st_u >> 7) | (st_u << 11)) & 0x3FFFF
            bb = (rr * torch.tensor(M1, dtype=torch.long)[ix16 % 4]) & 0xFFFFFFFF
            ss = (aa & 0x0F0F0F0F) + ((aa >> 4) & 0x0F0F0F0F) + (bb & 0x0F0F0F0F) + ((bb >> 4) & 0x0F0F0F0F)
            ln4 = torch.arange(4, dtype=torch.long)
            cd = 2 * (((ss.unsqueeze(-1) >> (ln4 * 8)) & 255) - 30) + 10 * ((f_l.unsqueeze(-1) >> (ln4 * 2)) & 3) - 15
            cd = hadamard_sum_int64(cd.reshape(*sc_u.shape[:-1], GROUP))
            w_ih4_f32 = torch.where(sc_u > 0.0, cd.float() * (sc_u * 0.0065), 0.0).reshape(p_shape)
            parity_rows_only.append(run_metal_real_parity(
                args.metal_bin, args.scratch_dir, "ih4", f"L{l_idx}_{p_name}",
                p_shape[0], p_shape[1], x_probe, F.linear(x_probe, w_ih4_f32),
                {"coarse": c_u8, "fine": f_u8, "scales": s_f16},
            ))

            _, arts64 = quantize_variant(w_f32, "lut4_h64_d64_all180_ls3", is_down, l_idx, p_idx)
            x_r64 = fwht_last(x_probe * arts64["diag"], 64)
            pk64 = arts64["qidx"]
            qf64 = torch.stack(((pk64 & 15).long(), (pk64 >> 4).long()), dim=-1).reshape(p_shape[0], p_shape[1] // GROUP, GROUP)
            sc64 = arts64["scales"].float().unsqueeze(-1)
            w_r64 = torch.where(sc64 > 0.0, (S63[qf64] * sc64).half().float(), 0.0).reshape(p_shape)
            parity_rows_only.append(run_metal_real_parity(
                args.metal_bin, args.scratch_dir, "lut4_h64", f"L{l_idx}_{p_name}",
                p_shape[0], p_shape[1], x_probe, F.linear(x_r64, w_r64), arts64,
            ))

            _, arts512 = quantize_variant(w_f32, "lut4_h512_d512_all180_ls3", is_down, l_idx, p_idx)
            x_r512 = fwht_last(x_probe * arts512["diag"], 512)
            pk512 = arts512["qidx"]
            qf512 = torch.stack(((pk512 & 15).long(), (pk512 >> 4).long()), dim=-1).reshape(p_shape[0], p_shape[1] // GROUP, GROUP)
            sc512 = arts512["scales"].float().unsqueeze(-1)
            w_r512 = torch.where(sc512 > 0.0, (S63[qf512] * sc512).half().float(), 0.0).reshape(p_shape)
            parity_rows_only.append(run_metal_real_parity(
                args.metal_bin, args.scratch_dir, "lut4_h512", f"L{l_idx}_{p_name}",
                p_shape[0], p_shape[1], x_probe, F.linear(x_r512, w_r512), arts512,
            ))

            if is_down:
                _, artsp = quantize_variant(w_f32, "lut4_h512_d512_peel2_ls3", is_down, l_idx, p_idx)
                x_rp = fwht_last(x_probe * artsp["diag"], 512)
                pkp = artsp["qidx"]
                qfp = torch.stack(((pkp & 15).long(), (pkp >> 4).long()), dim=-1).reshape(p_shape[0], p_shape[1] // GROUP, GROUP)
                scp = artsp["scales"].float().unsqueeze(-1)
                w_rp = torch.where(scp > 0.0, (S63[qfp] * scp).half().float(), 0.0).reshape(p_shape)
                y_lp = F.linear(x_rp, w_rp)
                pi_l = artsp["peel_idx"].long()
                pv_f = artsp["peel_val"].float()
                y_lp = y_lp + pv_f[:, 0] * x_probe[pi_l[:, 0]] + pv_f[:, 1] * x_probe[pi_l[:, 1]]
                parity_rows_only.append(run_metal_real_parity(
                    args.metal_bin, args.scratch_dir, "lut4_h512_peel2", f"L{l_idx}_{p_name}",
                    p_shape[0], p_shape[1], x_probe, y_lp, artsp,
                ))

        with (args.data_dir / "spark_real_weight_metal_parity.csv").open("w", encoding="utf-8", newline="") as f:
            flds = ["tensor", "mode", "R", "K", "max_abs_err", "rmse", "ref_rms", "rel_rmse"]
            w = csv.DictWriter(f, fieldnames=flds, lineterminator="\n")
            w.writeheader()
            for pr in parity_rows_only:
                w.writerow({k: pr[k] for k in flds})
        print(f"[DONE] Wrote {len(parity_rows_only)} live Metal real-weight parity rows in {time.time() - t0:.1f}s.", flush=True)
        return 0

    # 3. Initial token embeddings (BF16 for bf16_ref; tied W8 from IH-4 for all 9 quantized arms)
    emb_bf16 = get_bf16("model.embedding.weight")
    emb_w8_q = ih4_f.get_tensor("model.embedding.qweight_i8")
    emb_w8_s = ih4_f.get_tensor("model.embedding.scales_f16")
    # Compute exact W8 embedding SQNR in tiles to keep RAM low
    w8_sig = 0.0
    w8_err = 0.0
    for st in range(0, 131072, 8192):
        en = min(st + 8192, 131072)
        w0 = emb_bf16[st:en].double()
        w1 = decode_w8_tensor(emb_w8_q[st:en], emb_w8_s[st:en]).double()
        w8_sig += float(w0.pow(2).sum())
        w8_err += float((w0 - w1).pow(2).sum())
    w8_sqnr_db = 10.0 * math.log10(w8_sig / max(w8_err, 1e-30))
    print(f"[EMBED] Tied W8 embedding SQNR = {w8_sqnr_db:.4f} dB", flush=True)

    states: Dict[str, List[torch.Tensor]] = {arm: [] for arm in ARMS}
    for seq in token_seqs:
        ids_t = torch.tensor(seq, dtype=torch.long)
        e_bf = emb_bf16[ids_t].unsqueeze(0).float()
        e_w8 = decode_w8_tensor(emb_w8_q[ids_t], emb_w8_s[ids_t]).unsqueeze(0).float()
        states["bf16_ref"].append(e_bf)
        for arm in ARMS[1:]:
            states[arm].append(e_w8.clone())

    # Free full BF16 embedding until LM-head stage
    del emb_bf16

    # 4. Stream all 36 layers one at a time across all 10 arms!
    layer_sqnr_rows: List[Dict[str, object]] = []
    parity_rows: List[Dict[str, object]] = []
    parity_targets = {
        (0, "self_attn.q_k_v_proj"),
        (35, "self_attn.out_proj"),
        (35, "mlp.gate_proj"),
        (35, "mlp.down_proj"),
    }

    for l_idx in range(36):
        lt = layer_types[l_idx]
        in_norm = get_bf16(f"model.layers.{l_idx}.input_layernorm.weight")
        post_norm = get_bf16(f"model.layers.{l_idx}.post_attention_layernorm.weight")
        g_proj = get_bf16(f"model.layers.{l_idx}.self_attn.g_proj.weight")

        arm_weights: Dict[str, Dict[str, torch.Tensor]] = {arm: {} for arm in ARMS}
        for p_idx, (p_name, p_shape) in enumerate(PROJ_SPECS):
            full_key = f"model.layers.{l_idx}.{p_name}.weight"
            stem = f"model.layers.{l_idx}.{p_name}"
            is_down = (p_name == "mlp.down_proj")
            w_bf = get_bf16(full_key)
            req(tuple(w_bf.shape) == p_shape, f"shape mismatch on {full_key}")
            w_f32 = w_bf.float()
            arm_weights["bf16_ref"][p_name] = w_bf

            # Outlier diagnostics on BF16 matrix
            row_rms = w_f32.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-8)
            ratio = w_f32.abs() / row_rms
            max_ratio = float(ratio.max())
            absmax = float(w_f32.abs().max())
            frac_gt5 = float((ratio > 5.0).float().mean())
            frac_gt10 = float((ratio > 10.0).float().mean())

            # Published IH-4
            c_u8 = ih4_f.get_tensor(f"{stem}.tfp6_coarse_u8")
            s_f16 = ih4_f.get_tensor(f"{stem}.scales_f16")
            f_u8 = ih4_f.get_tensor(f"{stem}.tfp6_fine_u8")
            w_ih4 = decode_ih4_tensor(c_u8, s_f16, f_u8)
            arm_weights["ih4_published"][p_name] = w_ih4

            sq_row: Dict[str, object] = {
                "layer": l_idx,
                "proj": p_name,
                "R": p_shape[0],
                "K": p_shape[1],
                "absmax": round(absmax, 6),
                "max_over_row_rms": round(max_ratio, 3),
                "pct_gt_5x_rms": round(frac_gt5 * 100.0, 5),
                "pct_gt_10x_rms": round(frac_gt10 * 100.0, 5),
                "ih4_published_db": round(sqnr_db(w_f32, w_ih4), 4),
            }

            # Live Metal real-weight parity check on selected real matrices
            do_parity = (l_idx, p_name) in parity_targets
            x_probe = None
            if do_parity:
                g_rng = torch.Generator(device="cpu").manual_seed(777 + l_idx * 31 + p_idx)
                x_probe = (torch.randn(p_shape[1], generator=g_rng, dtype=torch.float32) * 0.5).contiguous()
                y_ih4_ref = F.linear(x_probe, w_ih4.float())
                # Note: gemv_ih4_fused uses FP32 accumulation of code * (scale*0.0065) without intermediate BF16 cast!
                # Compare against exact FP32 decode (before .to(bfloat16))!
                sc_u = s_f16.float().unsqueeze(-1)
                c_l = c_u8.reshape(*sc_u.shape[:-1], 16).long()
                f_l = f_u8.reshape_as(c_l).long()
                ix16 = torch.arange(16, dtype=torch.long)
                pr = torch.cat((torch.full_like(c_l[..., :1], SEED & 255), c_l[..., :-1]), dim=-1)
                ih = torch.tensor([(SEED >> 8) & 3, SEED & 3], dtype=torch.long)
                hi = torch.cat((ih.expand(*c_l.shape[:-1], 2), c_l[..., :-2]), dim=-1) & 3
                st_u = (hi << 16) | (pr << 8) | c_l
                aa = (st_u * torch.tensor(M0, dtype=torch.long)[ix16 % 4]) & 0xFFFFFFFF
                rr = ((st_u >> 7) | (st_u << 11)) & 0x3FFFF
                bb = (rr * torch.tensor(M1, dtype=torch.long)[ix16 % 4]) & 0xFFFFFFFF
                ss = (aa & 0x0F0F0F0F) + ((aa >> 4) & 0x0F0F0F0F) + (bb & 0x0F0F0F0F) + ((bb >> 4) & 0x0F0F0F0F)
                ln4 = torch.arange(4, dtype=torch.long)
                cd = 2 * (((ss.unsqueeze(-1) >> (ln4 * 8)) & 255) - 30) + 10 * ((f_l.unsqueeze(-1) >> (ln4 * 2)) & 3) - 15
                cd = hadamard_sum_int64(cd.reshape(*sc_u.shape[:-1], GROUP))
                w_ih4_f32 = torch.where(sc_u > 0.0, cd.float() * (sc_u * 0.0065), 0.0).reshape(p_shape)
                y_ih4_exact = F.linear(x_probe, w_ih4_f32)
                parity_rows.append(run_metal_real_parity(
                    args.metal_bin, args.scratch_dir, "ih4", f"L{l_idx}_{p_name}",
                    p_shape[0], p_shape[1], x_probe, y_ih4_exact,
                    {"coarse": c_u8, "fine": f_u8, "scales": s_f16},
                ))
                del w_ih4_f32, y_ih4_ref

            for arm in ARMS[2:]:
                w_q, arts = quantize_variant(w_f32, arm, is_down, l_idx, p_idx)
                arm_weights[arm][p_name] = w_q
                sq_row[f"{arm}_db"] = round(sqnr_db(w_f32, w_q), 4)
                if do_parity and arm == "lut4_h64_d64_all180_ls3":
                    d_v = arts["diag"]
                    x_rot = fwht_last(x_probe * d_v, 64)
                    pk = arts["qidx"]
                    q_full = torch.stack(((pk & 15).long(), (pk >> 4).long()), dim=-1).reshape(p_shape[0], p_shape[1] // GROUP, GROUP)
                    sc_l = arts["scales"].float().unsqueeze(-1)
                    w_rot_f16 = torch.where(sc_l > 0.0, (S63[q_full] * sc_l).half().float(), 0.0).reshape(p_shape)
                    y_l64 = F.linear(x_rot, w_rot_f16)
                    parity_rows.append(run_metal_real_parity(
                        args.metal_bin, args.scratch_dir, "lut4_h64", f"L{l_idx}_{p_name}",
                        p_shape[0], p_shape[1], x_probe, y_l64, arts,
                    ))
                if do_parity and arm == "lut4_h512_d512_all180_ls3":
                    d_v = arts["diag"]
                    # Exact FP32 reference matching Metal fused fwht512(d*x) @ lut4_f16
                    x_rot = fwht_last(x_probe * d_v, 512)
                    pk = arts["qidx"]
                    q_lo = (pk & 15).long()
                    q_hi = (pk >> 4).long()
                    q_full = torch.stack((q_lo, q_hi), dim=-1).reshape(p_shape[0], p_shape[1] // GROUP, GROUP)
                    sc_l = arts["scales"].float().unsqueeze(-1)
                    w_rot_f16 = torch.where(sc_l > 0.0, (S63[q_full] * sc_l).half().float(), 0.0).reshape(p_shape)
                    y_l512 = F.linear(x_rot, w_rot_f16)
                    parity_rows.append(run_metal_real_parity(
                        args.metal_bin, args.scratch_dir, "lut4_h512", f"L{l_idx}_{p_name}",
                        p_shape[0], p_shape[1], x_probe, y_l512, arts,
                    ))
                if do_parity and is_down and arm == "lut4_h512_d512_peel2_ls3":
                    d_v = arts["diag"]
                    x_rot = fwht_last(x_probe * d_v, 512)
                    pk = arts["qidx"]
                    q_full = torch.stack(((pk & 15).long(), (pk >> 4).long()), dim=-1).reshape(p_shape[0], p_shape[1] // GROUP, GROUP)
                    sc_l = arts["scales"].float().unsqueeze(-1)
                    w_rot_f16 = torch.where(sc_l > 0.0, (S63[q_full] * sc_l).half().float(), 0.0).reshape(p_shape)
                    y_lp = F.linear(x_rot, w_rot_f16)
                    pi_l = arts["peel_idx"].long()
                    pv_f = arts["peel_val"].float()
                    y_lp = y_lp + pv_f[:, 0] * x_probe[pi_l[:, 0]] + pv_f[:, 1] * x_probe[pi_l[:, 1]]
                    parity_rows.append(run_metal_real_parity(
                        args.metal_bin, args.scratch_dir, "lut4_h512_peel2", f"L{l_idx}_{p_name}",
                        p_shape[0], p_shape[1], x_probe, y_lp, arts,
                    ))

            layer_sqnr_rows.append(sq_row)

        # Propagate all 10 arms through this layer
        for arm in ARMS:
            aw = arm_weights[arm]
            states[arm] = run_spark_layer_passages(
                states[arm], lt, in_norm, post_norm, g_proj,
                aw["self_attn.q_k_v_proj"], aw["self_attn.out_proj"],
                aw["mlp.gate_proj"], aw["mlp.up_proj"], aw["mlp.down_proj"],
                rope_cache,
            )
        del arm_weights
        if (l_idx + 1) % 6 == 0 or l_idx == 35:
            print(f"[LAYER {l_idx + 1:2d}/36] elapsed={time.time() - t0:.1f}s", flush=True)

    # 5. Final RMSNorm + tied LM-head scoring across all 244 tokens
    final_norm_w = get_bf16("model.norm.weight")
    emb_bf16 = get_bf16("model.embedding.weight")

    def project_logits(h_list: List[torch.Tensor], use_w8: bool) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        all_logits: List[torch.Tensor] = []
        all_targets: List[torch.Tensor] = []
        for h_p, seq in zip(h_list, token_seqs):
            hn = rms_norm(h_p, final_norm_w).to(torch.bfloat16)  # (1, S, 2560)
            hn_pred = hn[:, :-1, :]  # (1, S-1, 2560)
            if not use_w8:
                lg = F.linear(hn_pred, emb_bf16).squeeze(0).float()
            else:
                tiles = []
                for st in range(0, 131072, 8192):
                    en = min(st + 8192, 131072)
                    wt = decode_w8_tensor(emb_w8_q[st:en], emb_w8_s[st:en])
                    tiles.append(F.linear(hn_pred, wt))
                lg = torch.cat(tiles, dim=-1).squeeze(0).float()
            all_logits.append(lg)
            all_targets.append(torch.tensor(seq[1:], dtype=torch.long))
        return all_logits, all_targets

    ref_logits_list, targets_list = project_logits(states["bf16_ref"], use_w8=False)
    ref_logits_cat = torch.cat(ref_logits_list, dim=0)  # (244, 131072)
    targets_cat = torch.cat(targets_list, dim=0)
    ref_log_probs = F.log_softmax(ref_logits_cat, dim=-1)
    ref_probs = ref_log_probs.exp()
    ref_top1 = ref_logits_cat.argmax(dim=-1)
    bf16_nll_sum = float(F.cross_entropy(ref_logits_cat, targets_cat, reduction="sum"))
    bf16_ppl = math.exp(bf16_nll_sum / float(scored_tokens))
    print(f"[REF BF16] nll_sum={bf16_nll_sum:.4f} PPL={bf16_ppl:.4f} (receipt: {ev_receipt['reference_corpus']['perplexity']:.4f})", flush=True)

    # Payload calculation (exact bytes: 2,354,754,560 B for IH-4; +32 B for S63 LUT4; +Peel2 on 36 down_proj = 36*2560*12 = 1,105,920 B)
    peel2_down_bytes = 36 * 2560 * 12  # 2x u16 idx + 2x f32 val = 12 B/row on 36 down_proj matrices
    diag_h64_bytes = 0  # deterministic PRNG seed; or if stored: 180*avg_K/8 bytes < 100 KB
    payload_map = {
        "bf16_ref": 4_112_079_360 * 2,
        "ih4_published": 2_354_754_560,
        "lut4_unrot_down_rms": 2_354_754_592,
        "lut4_unrot_down_peel2_rms": 2_354_754_592 + peel2_down_bytes,
        "lut4_unrot_down_ls3": 2_354_754_592,
        "lut4_unrot_down_peel2_ls3": 2_354_754_592 + peel2_down_bytes,
        "lut4_h64_nodiag_all180_rms": 2_354_754_592,
        "lut4_h64_d64_all180_ls3": 2_354_754_592 + diag_h64_bytes,
        "lut4_h512_d512_all180_ls3": 2_354_754_592 + diag_h64_bytes,
        "lut4_h512_d512_peel2_ls3": 2_354_754_592 + peel2_down_bytes,
    }

    ablation_rows: List[Dict[str, object]] = []
    for arm in ARMS:
        if arm == "bf16_ref":
            lg_cat = ref_logits_cat
            w4_mean = down_mean = l35_down = other_mean = min_w4 = 0.0
        else:
            lg_list, _ = project_logits(states[arm], use_w8=True)
            lg_cat = torch.cat(lg_list, dim=0)
            col = f"{arm}_db"
            all_vals = [float(r[col]) for r in layer_sqnr_rows]
            down_vals = [float(r[col]) for r in layer_sqnr_rows if r["proj"] == "mlp.down_proj"]
            other_vals = [float(r[col]) for r in layer_sqnr_rows if r["proj"] != "mlp.down_proj"]
            l35_down = [float(r[col]) for r in layer_sqnr_rows if r["layer"] == 35 and r["proj"] == "mlp.down_proj"][0]
            w4_mean = sum(all_vals) / len(all_vals)
            down_mean = sum(down_vals) / len(down_vals)
            other_mean = sum(other_vals) / len(other_vals)
            min_w4 = min(all_vals)

        nonfin = int((~torch.isfinite(lg_cat)).sum())
        nll_sum = float(F.cross_entropy(lg_cat, targets_cat, reduction="sum"))
        ppl = math.exp(nll_sum / float(scored_tokens))
        ppl_delta_pct = (ppl / bf16_ppl - 1.0) * 100.0
        top1_matches = int((lg_cat.argmax(dim=-1) == ref_top1).sum())
        top1_pct = 100.0 * top1_matches / float(scored_tokens)
        cand_log_probs = F.log_softmax(lg_cat, dim=-1)
        kl = float((ref_probs * (ref_log_probs - cand_log_probs)).sum(dim=-1).mean())
        logit_rmse = float((lg_cat - ref_logits_cat).pow(2).mean().sqrt())

        row = {
            "arm": arm,
            "payload_bytes": payload_map[arm],
            "payload_gib": round(payload_map[arm] / (1024.0 ** 3), 4),
            "w4_mean_sqnr_db": round(w4_mean, 4),
            "down_proj_mean_sqnr_db": round(down_mean, 4),
            "l35_down_proj_sqnr_db": round(l35_down, 4),
            "other_w4_mean_sqnr_db": round(other_mean, 4),
            "min_w4_sqnr_db": round(min_w4, 4),
            "nll_sum": round(nll_sum, 4),
            "ppl": round(ppl, 4),
            "ppl_delta_pct": round(ppl_delta_pct, 2),
            "top1_matches": top1_matches,
            "top1_pct": round(top1_pct, 2),
            "kl_vs_bf16": round(kl, 6),
            "logit_rmse_vs_bf16": round(logit_rmse, 4),
            "nonfinite_logits": nonfin,
        }
        ablation_rows.append(row)
        print(
            f"[ARM {arm:28s}] W4={w4_mean:5.2f} dB (L35_down={l35_down:5.2f}) | "
            f"PPL={ppl:6.2f} ({ppl_delta_pct:+6.2f}%) | Top1={top1_pct:6.2f}% ({top1_matches}/244) | "
            f"KL={kl:.4f} | LogitRMSE={logit_rmse:.4f}",
            flush=True,
        )

    # 6. Write CSVs and certification JSON
    args.data_dir.mkdir(parents=True, exist_ok=True)
    with (args.data_dir / "spark_36l_ablation_244tok.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(ablation_rows)

    with (args.data_dir / "spark_180_layer_sqnr.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(layer_sqnr_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(layer_sqnr_rows)

    with (args.data_dir / "spark_real_weight_metal_parity.csv").open("w", encoding="utf-8", newline="") as f:
        flds = ["tensor", "mode", "R", "K", "max_abs_err", "rmse", "ref_rms", "rel_rmse"]
        w = csv.DictWriter(f, fieldnames=flds, lineterminator="\n")
        w.writeheader()
        for pr in parity_rows:
            w.writerow({k: pr[k] for k in flds})

    ih4_row = [r for r in ablation_rows if r["arm"] == "ih4_published"][0]
    cert = {
        "upstream_repo": "XHToken/Spark-X2.6-4B",
        "upstream_revision": "12ccdad6047e5a42fc84915b73ec854b50b6cba5",
        "upstream_license": "Apache-2.0",
        "upstream_shard_sha256": shard_shas,
        "ih4_repo": "ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4",
        "ih4_license": "Apache-2.0",
        "ih4_model_safetensors_sha256": ih4_sha,
        "ih4_payload_bytes": 2_354_754_560,
        "ih4_payload_gib": round(2_354_754_560 / (1024.0 ** 3), 4),
        "logical_params": 4_112_079_360,
        "w4_matrices": 180,
        "w4_all_k_divisible_by_512": True,
        "tied_w8_sqnr_db": round(w8_sqnr_db, 4),
        "token_ids_sha256": tok_sha,
        "scored_tokens": scored_tokens,
        "passage_lengths": [len(s) for s in token_seqs],
        "rtx3080_receipt_reference": {
            "bf16_ppl": round(float(ev_receipt["reference_corpus"]["perplexity"]), 4),
            "ih4_ppl": round(float(ev_receipt["corpus"]["perplexity"]), 4),
            "ih4_top1_pct": round(float(ev_receipt["reference_agreement"]["top1_pct"]), 2),
            "ih4_kl": round(float(ev_receipt["reference_agreement"]["mean_kl_reference_to_candidate"]), 6),
            "ih4_logit_rmse": round(float(ev_receipt["reference_agreement"]["logit_rmse"]), 4),
            "ih4_decode_tok_s": round(float(ev_receipt["generation"]["decode_tok_s"]), 2),
            "ih4_nvml_j_per_tok": round(float(ev_receipt["nvml_telemetry"]["energy_j_per_tok"]), 4),
        },
        "m1max_cpu_reproduction": {
            "bf16_ppl": round(bf16_ppl, 4),
            "ih4_ppl": ih4_row["ppl"],
            "ih4_top1_pct": ih4_row["top1_pct"],
            "ih4_kl": ih4_row["kl_vs_bf16"],
            "ih4_logit_rmse": ih4_row["logit_rmse_vs_bf16"],
            "ih4_w4_mean_sqnr_db": ih4_row["w4_mean_sqnr_db"],
        },
        "runtime_env": {
            "python_version": ".".join(map(str, __import__("sys").version_info[:3])),
            "torch_version": torch.__version__,
        },
    }
    (args.data_dir / "spark_artifact_cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote 10 ablation arms, 180 layer SQNR rows, {len(parity_rows)} live Metal real-weight parity rows in {time.time() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
