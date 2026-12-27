#!/usr/bin/env python3
"""Dual-loop 22L x 2 (44 effective layers) real-weight Nanbeige4.3-3B (Apache-2.0)
IH-4 vs LUT4 ablation and live Metal real-weight parity runner.

Streams one layer at a time from standard Hugging Face cache (~/.cache/huggingface/hub)
across both recurrent loop passes (holding <1.6 GiB of layer variants in memory at once
instead of the full 7.77 GiB BF16 checkpoint), with zero model weights stored inside the
study directory. Evaluates the exact 289-token 4-turn seed-exchange dialogue from
eval_r4_fused_receipt.json (dialogue_ids sha256: edff3d2d...) across BF16 reference,
published SphereMap v2 Tier 2 IH-4, and 8 controlled LUT4 (S63) arms, measuring both
Pass-1 and Pass-2 recurrent hidden-state drift and live Apple7 Metal real-weight parity.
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

EXPECTED_BASE_REV = "1839e48bbb22c1991b1b7ff53122a26d981fc82d"
EXPECTED_BASE_SHARD_SHAS = [
    "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f",
    "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405",
]
EXPECTED_IH4_MODEL_SHA256 = "a1dcaa194296acf7e15a30cc1287ba21ede2c13d6ff33fa7eb51ab14f120217f"
EXPECTED_DIALOGUE_SHA256 = "edff3d2d7f6fa725c0fc93cee905a524480465b203fc5ae4934f1b9aa5be6457"

ARMS = [
    "bf16_ref",
    "ih4_published",
    "lut4_unrot_down_rms",
    "lut4_unrot_down_peel2_rms",
    "lut4_unrot_down_ls3",
    "lut4_unrot_down_peel2_ls3",
    "lut4_h64_nodiag_all154_rms",
    "lut4_h64_d64_all154_ls3",
    "lut4_h512_d512_all154_ls3",
    "lut4_h512_d512_peel2_ls3",
]

PROJ_SPECS = [
    ("self_attn.q_proj", (6144, 3072)),
    ("self_attn.k_proj", (1024, 3072)),
    ("self_attn.v_proj", (1024, 3072)),
    ("self_attn.o_proj", (3072, 6144)),
    ("mlp.gate_proj", (10752, 3072)),
    ("mlp.up_proj", (10752, 3072)),
    ("mlp.down_proj", (3072, 10752)),
]

NUM_LAYERS = 22
NUM_LOOPS = 2
HIDDEN_SIZE = 3072
NUM_HEADS = 48
NUM_KV_HEADS = 8
HEAD_DIM = 128
ROPE_THETA = 120_000_000.0
RMS_EPS = 1e-5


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
    """Return (dequant_f32, qindices_u8_packed, scales_f16) matching exact S63 + FP16 rounding."""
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
    diag_seed = 20261227 + layer_idx * 23 + proj_idx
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
    if arm == "lut4_h64_nodiag_all154_rms":
        w_rot = fwht_last(w_f32, 64)
        deq_rot, pk, sc = quantize_s63_core(w_rot, use_ls3=False)
        return fwht_last(deq_rot, 64).to(torch.bfloat16), {"qidx": pk, "scales": sc}
    if arm == "lut4_h64_d64_all154_ls3":
        d = rademacher_diag(k, diag_seed)
        w_rot = fwht_last(w_f32 * d, 64)
        deq_rot, pk, sc = quantize_s63_core(w_rot, use_ls3=True)
        return (fwht_last(deq_rot, 64) * d).to(torch.bfloat16), {"qidx": pk, "scales": sc, "diag": d}
    if arm == "lut4_h512_d512_all154_ls3":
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


# Exact Nanbeige4.3-3B math matching modeling_nanbeige.py verbatim
def rms_norm(x: torch.Tensor, weight_bf16: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    in_dt = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return weight_bf16 * xf.to(in_dt)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def compute_rope(seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.int64).float() / HEAD_DIM))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return (q * c) + (rotate_half(q) * s), (k * c) + (rotate_half(k) * s)


def run_nanbeige_layer_seqs(
    h_seqs: List[torch.Tensor],
    in_norm_w: torch.Tensor,
    post_norm_w: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    rope_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
) -> List[torch.Tensor]:
    out_seqs: List[torch.Tensor] = []
    scale = 1.0 / math.sqrt(float(HEAD_DIM))
    n_rep = NUM_HEADS // NUM_KV_HEADS
    for h_in in h_seqs:
        seq_len = h_in.shape[1]
        residual = h_in
        x = rms_norm(h_in, in_norm_w)

        q = F.linear(x, w_q).view(1, seq_len, NUM_HEADS, HEAD_DIM).transpose(1, 2)
        k = F.linear(x, w_k).view(1, seq_len, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = F.linear(x, w_v).view(1, seq_len, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)

        cos, sin = rope_cache[seq_len]
        q, k = apply_rope(q, k, cos, sin)

        k_rep = k[:, :, None, :, :].expand(1, NUM_KV_HEADS, n_rep, seq_len, HEAD_DIM).reshape(1, NUM_HEADS, seq_len, HEAD_DIM)
        v_rep = v[:, :, None, :, :].expand(1, NUM_KV_HEADS, n_rep, seq_len, HEAD_DIM).reshape(1, NUM_HEADS, seq_len, HEAD_DIM)

        scores = torch.matmul(q, k_rep.transpose(2, 3)) * scale
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), dtype=scores.dtype), diagonal=1)
        scores = scores + mask.unsqueeze(0).unsqueeze(0)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().view(1, seq_len, NUM_HEADS * HEAD_DIM)
        h = residual + F.linear(attn_out, w_o)

        residual2 = h
        x2 = rms_norm(h, post_norm_w)
        mlp_out = F.linear(F.silu(F.linear(x2, w_gate)) * F.linear(x2, w_up), w_down)
        out_seqs.append(residual2 + mlp_out)
    return out_seqs


class BaseShardReader:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: Dict[str, str] = idx["weight_map"]
        self._handles: Dict[str, object] = {}

    def get(self, key: str) -> torch.Tensor:
        fn = self.weight_map[key]
        if fn not in self._handles:
            self._handles[fn] = safe_open(str(self.base_dir / fn), framework="pt", device="cpu")
        return self._handles[fn].get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


def run_metal_parity_check(
    metal_bin: Path,
    lock_sh: Path | None,
    scratch_dir: Path,
    mode: str,
    r: int,
    k: int,
    x_f32: torch.Tensor,
    y_ref_f32: torch.Tensor,
    tensors: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    try:
        x_f32.contiguous().numpy().tofile(scratch_dir / "x.f32")
        y_ref_f32.contiguous().numpy().tofile(scratch_dir / "y_ref.f32")
        if mode == "ih4":
            tensors["coarse"].contiguous().numpy().tofile(scratch_dir / "coarse.u8")
            tensors["fine"].contiguous().numpy().tofile(scratch_dir / "fine.u8")
            tensors["scales"].contiguous().numpy().tofile(scratch_dir / "scales.f16")
        elif mode == "w8_head":
            tensors["qweight"].contiguous().numpy().tofile(scratch_dir / "qweight.i8")
            tensors["scales"].contiguous().numpy().tofile(scratch_dir / "scales.f16")
        else:
            tensors["qidx"].contiguous().numpy().tofile(scratch_dir / "qidx.u4")
            tensors["scales"].contiguous().numpy().tofile(scratch_dir / "scales.f16")
            tensors["diag"].contiguous().numpy().tofile(scratch_dir / "diag.f32")
            if mode == "lut4_h512_peel2":
                tensors["peel_idx"].contiguous().numpy().tofile(scratch_dir / "peel_idx.u16")
                tensors["peel_val"].contiguous().numpy().tofile(scratch_dir / "peel_val.f32")
        wrapper = [str(lock_sh)] if lock_sh is not None else []
        cmd = wrapper + [str(metal_bin), "verify_real", mode, str(r), str(k), str(scratch_dir)]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return json.loads(res.stdout.strip().splitlines()[-1])
    finally:
        if scratch_dir.exists():
            shutil.rmtree(scratch_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--metal-bin", type=Path, required=True)
    ap.add_argument("--lock-sh", type=Path, default=None, help="optional wrapper script that serialises GPU jobs; the binary runs directly without it")
    ap.add_argument("--parity-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = args.metal_bin.parent / "_tmp_nanbeige_parity"

    base_dir = find_hf_snapshot("Nanbeige/Nanbeige4.3-3B", EXPECTED_BASE_REV)
    ih4_dir = find_hf_snapshot("ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4", "2cbcc0370a14e324f1beb58abc16e58d0d5ba527")
    print(f"Base snapshot: {base_dir.name}")
    print(f"IH-4 snapshot: {ih4_dir.name}")

    # 1. Verify pinned Apache-2.0 artifacts & SHA-256 digests
    base_shards = sorted(base_dir.glob("model-*-of-*.safetensors"))
    req(len(base_shards) == 2, f"Expected 2 base BF16 shards, got {len(base_shards)}")
    shard_shas = [sha256_file(p) for p in base_shards]
    req(shard_shas == EXPECTED_BASE_SHARD_SHAS, f"Base shard SHA mismatch: {shard_shas}")

    ih4_model_path = ih4_dir / "model.safetensors"
    ih4_model_sha = sha256_file(ih4_model_path)
    req(ih4_model_sha == EXPECTED_IH4_MODEL_SHA256, f"IH-4 model.safetensors SHA mismatch: {ih4_model_sha}")

    qm = json.loads((ih4_dir / "quant_manifest.json").read_text(encoding="utf-8"))
    rcpt = json.loads((ih4_dir / "eval_r4_fused_receipt.json").read_text(encoding="utf-8"))
    prot = rcpt["protocol"]
    dialogue_ids: List[int] = list(prot["dialogue_ids"])
    p1_prompt_ids: List[int] = list(prot["modes"]["direct"]["prompt_ids"][0])
    req(len(dialogue_ids) == 290, f"Expected 290 dialogue token IDs, got {len(dialogue_ids)}")
    dialogue_sha = hashlib.sha256(json.dumps(dialogue_ids).encode("utf-8")).hexdigest()
    req(dialogue_sha == EXPECTED_DIALOGUE_SHA256, f"Dialogue SHA mismatch: {dialogue_sha}")

    tok_json = json.loads((ih4_dir / "tokenizer.json").read_text(encoding="utf-8"))
    id_to_tok: Dict[int, str] = {int(v): str(k) for k, v in tok_json["model"]["vocab"].items()}
    for item in tok_json.get("added_tokens", []):
        id_to_tok[int(item["id"])] = str(item["content"])
    print(f"Artifact & 289-token dialogue lock OK: len={len(dialogue_ids)}, sha={dialogue_sha[:12]}...")

    base_rdr = BaseShardReader(base_dir)
    ih4_sf = safe_open(str(ih4_model_path), framework="pt", device="cpu")

    # Decode shared untied W8 embed_tokens & lm_head
    w_emb_bf16 = base_rdr.get("model.embed_tokens.weight").to(torch.bfloat16)
    w_lm_bf16 = base_rdr.get("lm_head.weight").to(torch.bfloat16)
    emb_q8 = ih4_sf.get_tensor("model.embed_tokens.qweight_i8")
    emb_s16 = ih4_sf.get_tensor("model.embed_tokens.scales_f16")
    lm_q8 = ih4_sf.get_tensor("lm_head.qweight_i8")
    lm_s16 = ih4_sf.get_tensor("lm_head.scales_f16")
    w_emb_w8 = decode_w8_tensor(emb_q8, emb_s16)
    w_lm_w8 = decode_w8_tensor(lm_q8, lm_s16)
    emb_w8_sqnr = sqnr_db(w_emb_bf16.float(), w_emb_w8)
    lm_w8_sqnr = sqnr_db(w_lm_bf16.float(), w_lm_w8)
    print(f"Untied W8 SQNR (after BF16 cast): embed={emb_w8_sqnr:.4f} dB, lm_head={lm_w8_sqnr:.4f} dB")

    # Live real-weight Metal parity targets (all 5 unique W4 shapes + untied W8 lm_head = 17 rows)
    parity_targets = [
        (0, 0, "self_attn.q_proj", (6144, 3072), ("ih4", "lut4_h64", "lut4_h512")),
        (0, 1, "self_attn.k_proj", (1024, 3072), ("ih4", "lut4_h64", "lut4_h512")),
        (21, 3, "self_attn.o_proj", (3072, 6144), ("ih4", "lut4_h64", "lut4_h512")),
        (21, 4, "mlp.gate_proj", (10752, 3072), ("ih4", "lut4_h64", "lut4_h512")),
        (21, 6, "mlp.down_proj", (3072, 10752), ("ih4", "lut4_h64", "lut4_h512", "lut4_h512_peel2")),
    ]
    parity_rows: List[Dict[str, object]] = []

    def run_all_parity() -> None:
        g_par = torch.Generator(device="cpu").manual_seed(20261227)
        for ly, pi, pr, (r, k), modes in parity_targets:
            stem = f"model.layers.{ly}.{pr}"
            w_orig_f32 = base_rdr.get(f"{stem}.weight").float()
            x_probe = torch.randn((k,), generator=g_par, dtype=torch.float32) * 0.25
            for mode in modes:
                if mode == "ih4":
                    c = ih4_sf.get_tensor(f"{stem}.tfp6_coarse_u8")
                    f_t = ih4_sf.get_tensor(f"{stem}.tfp6_fine_u8")
                    s = ih4_sf.get_tensor(f"{stem}.scales_f16")
                    # Exact FP32 decoded weight (before BF16 cast) matches Metal FP32 fused kernel
                    sc = s.float().unsqueeze(-1)
                    coarse = c.reshape(*sc.shape[:-1], 16).long()
                    fine = f_t.reshape_as(coarse).long()
                    idx = torch.arange(16, dtype=torch.long)
                    prev = torch.cat((torch.full_like(coarse[..., :1], SEED & 255), coarse[..., :-1]), dim=-1)
                    ih = torch.tensor([(SEED >> 8) & 3, SEED & 3], dtype=torch.long)
                    hi = torch.cat((ih.expand(*coarse.shape[:-1], 2), coarse[..., :-2]), dim=-1) & 3
                    st = (hi << 16) | (prev << 8) | coarse
                    a = (st * torch.tensor(M0, dtype=torch.long)[idx % 4]) & 0xFFFFFFFF
                    rot = ((st >> 7) | (st << 11)) & 0x3FFFF
                    b = (rot * torch.tensor(M1, dtype=torch.long)[idx % 4]) & 0xFFFFFFFF
                    sums = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)
                    ln = torch.arange(4, dtype=torch.long)
                    code = 2 * (((sums.unsqueeze(-1) >> (ln * 8)) & 255) - 30) + 10 * ((fine.unsqueeze(-1) >> (ln * 2)) & 3) - 15
                    code = hadamard_sum_int64(code.reshape(*sc.shape[:-1], GROUP))
                    w_f32 = torch.where(sc > 0.0, code.float() * (sc * 0.0065), 0.0).reshape(r, k)
                    y_ref = torch.mv(w_f32, x_probe)
                    res = run_metal_parity_check(
                        args.metal_bin, args.lock_sh, scratch_dir, "ih4", r, k, x_probe, y_ref,
                        {"coarse": c, "fine": f_t, "scales": s},
                    )
                else:
                    arm_map = {
                        "lut4_h64": "lut4_h64_d64_all154_ls3",
                        "lut4_h512": "lut4_h512_d512_all154_ls3",
                        "lut4_h512_peel2": "lut4_h512_d512_peel2_ls3",
                    }
                    _, arts = quantize_variant(w_orig_f32, arm_map[mode], pr == "mlp.down_proj", ly, pi)
                    # Exact FP32 dequant in rotated domain matching Metal kernel
                    d = arts["diag"]
                    blk = 64 if mode == "lut4_h64" else 512
                    x_rot = fwht_last((x_probe * d).unsqueeze(0), blk).squeeze(0)
                    pk = arts["qidx"].long()
                    ix = torch.stack((pk & 15, pk >> 4), dim=-1).reshape(r, k // GROUP, GROUP)
                    sc = arts["scales"].float().unsqueeze(-1)
                    w_rot_f32 = torch.where(sc > 0.0, (S63[ix] * sc).half().float(), 0.0).reshape(r, k)
                    y_ref = torch.mv(w_rot_f32, x_rot)
                    if mode == "lut4_h512_peel2":
                        pi_t = arts["peel_idx"].long()
                        pv_t = arts["peel_val"].float()
                        y_ref = y_ref + pv_t[:, 0] * x_probe[pi_t[:, 0]] + pv_t[:, 1] * x_probe[pi_t[:, 1]]
                    res = run_metal_parity_check(
                        args.metal_bin, args.lock_sh, scratch_dir, mode, r, k, x_probe, y_ref, arts
                    )
                t_label = f"L{ly}_{pr}"
                print(f"  [PARITY {t_label} {mode}] max_abs={res['max_abs_err']:.3e} rel_rmse={res['rel_rmse']:.3e}")
                parity_rows.append({
                    "tensor": t_label,
                    "mode": mode,
                    "R": r,
                    "K": k,
                    "max_abs_err": f"{res['max_abs_err']:.6e}",
                    "rmse": f"{res['rmse']:.6e}",
                    "ref_rms": f"{res['ref_rms']:.6e}",
                    "rel_rmse": f"{res['rel_rmse']:.6e}",
                })
        # Untied W8 lm_head parity
        x_lm = torch.randn((HIDDEN_SIZE,), generator=g_par, dtype=torch.float32) * 0.25
        sc_lm = lm_s16.float().unsqueeze(-1)
        w_lm_f32 = torch.where(
            sc_lm > 0.0, (lm_q8.reshape(*sc_lm.shape[:-1], GROUP).float() * sc_lm).half().float(), 0.0
        ).reshape(166144, HIDDEN_SIZE)
        y_lm_ref = torch.mv(w_lm_f32, x_lm)
        res_lm = run_metal_parity_check(
            args.metal_bin, args.lock_sh, scratch_dir, "w8_head", 166144, HIDDEN_SIZE, x_lm, y_lm_ref,
            {"qweight": lm_q8, "scales": lm_s16},
        )
        print(f"  [PARITY lm_head w8_head] max_abs={res_lm['max_abs_err']:.3e} rel_rmse={res_lm['rel_rmse']:.3e}")
        parity_rows.append({
            "tensor": "lm_head",
            "mode": "w8_head",
            "R": 166144,
            "K": HIDDEN_SIZE,
            "max_abs_err": f"{res_lm['max_abs_err']:.6e}",
            "rmse": f"{res_lm['rmse']:.6e}",
            "ref_rms": f"{res_lm['ref_rms']:.6e}",
            "rel_rmse": f"{res_lm['rel_rmse']:.6e}",
        })

        with (out_dir / "nanbeige_real_weight_metal_parity.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["tensor", "mode", "R", "K", "max_abs_err", "rmse", "ref_rms", "rel_rmse"], lineterminator="\n"
            )
            w.writeheader()
            w.writerows(parity_rows)

    print("=== Running 17 Live Real-Weight Metal Parity Probes ===")
    run_all_parity()
    if args.parity_only:
        return 0

    # 2. Full Dual-Loop 22L x 2 (44 Effective Layers) Streaming Eval across all 10 arms
    print("=== Running Dual-Loop 22L x 2 Streaming Eval (289 dialogue tokens + P1 prompt) ===")
    in_dialogue = torch.tensor([dialogue_ids[:-1]], dtype=torch.long)  # [1, 289]
    tgt_dialogue = torch.tensor(dialogue_ids[1:], dtype=torch.long)    # [289]
    in_p1 = torch.tensor([p1_prompt_ids], dtype=torch.long)            # [1, 50]
    rope_cache = {in_dialogue.shape[1]: compute_rope(in_dialogue.shape[1]), in_p1.shape[1]: compute_rope(in_p1.shape[1])}

    h_state: Dict[str, List[torch.Tensor]] = {}
    for arm in ARMS:
        emb_w = w_emb_bf16 if arm == "bf16_ref" else w_emb_w8
        h_state[arm] = [F.embedding(in_dialogue, emb_w), F.embedding(in_p1, emb_w)]

    final_norm_w = base_rdr.get("model.norm.weight").to(torch.bfloat16)
    layer_sqnr_rows: List[Dict[str, object]] = []
    loop1_rel_rmse: Dict[str, float] = {}
    loop1_cos: Dict[str, float] = {}
    loop2_rel_rmse: Dict[str, float] = {}
    loop2_cos: Dict[str, float] = {}

    for loop_idx in range(NUM_LOOPS):
        t_loop = time.time()
        print(f"--- Dual-Loop Pass {loop_idx + 1}/{NUM_LOOPS} (Layers 0..21) ---")
        for ly in range(NUM_LAYERS):
            in_norm_w = base_rdr.get(f"model.layers.{ly}.input_layernorm.weight").to(torch.bfloat16)
            post_norm_w = base_rdr.get(f"model.layers.{ly}.post_attention_layernorm.weight").to(torch.bfloat16)

            arm_weights: Dict[str, List[torch.Tensor]] = {arm: [] for arm in ARMS}
            for pi, (pr, (exp_r, exp_k)) in enumerate(PROJ_SPECS):
                stem = f"model.layers.{ly}.{pr}"
                w_bf16 = base_rdr.get(f"{stem}.weight").to(torch.bfloat16)
                req(tuple(w_bf16.shape) == (exp_r, exp_k), f"Shape mismatch on {stem}: {tuple(w_bf16.shape)}")
                w_f32 = w_bf16.float()
                arm_weights["bf16_ref"].append(w_bf16)

                # Published IH-4
                w_ih4 = decode_ih4_tensor(
                    ih4_sf.get_tensor(f"{stem}.tfp6_coarse_u8"),
                    ih4_sf.get_tensor(f"{stem}.scales_f16"),
                    ih4_sf.get_tensor(f"{stem}.tfp6_fine_u8"),
                )
                arm_weights["ih4_published"].append(w_ih4)

                sq_row: Dict[str, object] | None = None
                if loop_idx == 0:
                    w_abs = w_f32.abs()
                    row_rms = w_f32.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
                    ratio = w_abs / row_rms
                    absmax = float(w_abs.max())
                    max_over_rms = float(ratio.max())
                    pct_5 = float((ratio > 5.0).float().mean()) * 100.0
                    pct_10 = float((ratio > 10.0).float().mean()) * 100.0
                    flat = w_f32.double()
                    mu = flat.mean()
                    c = flat - mu
                    m2 = float(c.pow(2).mean())
                    m4 = float(c.pow(4).mean())
                    ex_kurt = (m4 / max(m2 * m2, 1e-30)) - 3.0
                    sq_row = {
                        "layer": ly,
                        "proj": pr,
                        "R": exp_r,
                        "K": exp_k,
                        "absmax": f"{absmax:.6f}",
                        "max_over_row_rms": f"{max_over_rms:.4f}",
                        "pct_gt_5x_rms": f"{pct_5:.6f}",
                        "pct_gt_10x_rms": f"{pct_10:.6f}",
                        "excess_kurtosis": f"{ex_kurt:.4f}",
                        "ih4_published_db": f"{sqnr_db(w_f32, w_ih4):.4f}",
                    }

                is_down = (pr == "mlp.down_proj")
                # Bit-exact reuse on non-down_proj matrices where arms share identical quantization math
                mat_cache: Dict[str, torch.Tensor] = {}
                for arm in ARMS[2:]:
                    if not is_down:
                        if arm in ("lut4_unrot_down_peel2_rms", "lut4_h64_nodiag_all154_rms"):
                            w_q = mat_cache["lut4_unrot_down_rms"]
                        elif arm == "lut4_unrot_down_peel2_ls3":
                            w_q = mat_cache["lut4_unrot_down_ls3"]
                        elif arm == "lut4_h512_d512_peel2_ls3":
                            w_q = mat_cache["lut4_h512_d512_all154_ls3"]
                        else:
                            w_q, _ = quantize_variant(w_f32, arm, is_down, ly, pi)
                            mat_cache[arm] = w_q
                    else:
                        w_q, _ = quantize_variant(w_f32, arm, is_down, ly, pi)
                    arm_weights[arm].append(w_q)
                    if sq_row is not None:
                        sq_row[f"{arm}_db"] = f"{sqnr_db(w_f32, w_q):.4f}"

                if sq_row is not None:
                    layer_sqnr_rows.append(sq_row)

            # Advance all 10 arms through this physical layer
            for arm in ARMS:
                w_q, w_k, w_v, w_o, w_g, w_u, w_d = arm_weights[arm]
                h_state[arm] = run_nanbeige_layer_seqs(
                    h_state[arm], in_norm_w, post_norm_w, w_q, w_k, w_v, w_o, w_g, w_u, w_d, rope_cache
                )
            del arm_weights
            if (ly + 1) % 6 == 0 or ly == NUM_LAYERS - 1:
                print(f"  Pass {loop_idx + 1}: layer {ly + 1}/{NUM_LAYERS} done ({time.time() - t_loop:.1f}s)")

        # Exact modeling_nanbeige.py: skip_loop_final_norm == False -> apply model.norm after EACH loop!
        for arm in ARMS:
            h_state[arm] = [rms_norm(seq, final_norm_w) for seq in h_state[arm]]

        h_ref = h_state["bf16_ref"][0].squeeze(0).double()  # [289, 3072]
        ref_norm = float(h_ref.norm())
        for arm in ARMS:
            h_cur = h_state[arm][0].squeeze(0).double()
            rel = float((h_cur - h_ref).norm()) / max(ref_norm, 1e-12)
            cos = float(F.cosine_similarity(h_cur, h_ref, dim=-1).mean())
            if loop_idx == 0:
                loop1_rel_rmse[arm] = rel
                loop1_cos[arm] = cos
            else:
                loop2_rel_rmse[arm] = rel
                loop2_cos[arm] = cos
        print(
            f"  End Pass {loop_idx + 1} hidden rel_rmse: ih4={ (loop1_rel_rmse if loop_idx==0 else loop2_rel_rmse)['ih4_published']:.4f}, "
            f"unrot={ (loop1_rel_rmse if loop_idx==0 else loop2_rel_rmse)['lut4_unrot_down_rms']:.4f}, "
            f"h64_ls3={ (loop1_rel_rmse if loop_idx==0 else loop2_rel_rmse)['lut4_h64_d64_all154_ls3']:.4f}, "
            f"h512_ls3={ (loop1_rel_rmse if loop_idx==0 else loop2_rel_rmse)['lut4_h512_d512_all154_ls3']:.4f}"
        )

    # Save 154-matrix SQNR + outlier CSV
    sqnr_fields = [
        "layer", "proj", "R", "K", "absmax", "max_over_row_rms", "pct_gt_5x_rms", "pct_gt_10x_rms", "excess_kurtosis"
    ] + [f"{a}_db" for a in ARMS[1:]]
    with (out_dir / "nanbeige_154_layer_sqnr.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sqnr_fields, lineterminator="\n")
        w.writeheader()
        w.writerows(layer_sqnr_rows)

    # Final untied lm_head projection + exact 289-token NLL/PPL/Top-1/KL/RMSE + P1 first token
    print("=== Projecting final logits through untied lm_head (166144x3072) ===")
    logits_bf16 = F.linear(h_state["bf16_ref"][0].squeeze(0), w_lm_bf16).float()
    logp_bf16 = F.log_softmax(logits_bf16, dim=-1)
    p_bf16 = logp_bf16.exp()
    top1_bf16 = logits_bf16.argmax(dim=-1)
    bf_nll_sum = float(F.cross_entropy(logits_bf16, tgt_dialogue, reduction="sum"))
    bf_ppl = math.exp(bf_nll_sum / 289.0)

    # Exact byte payloads (full model checkpoint payloads: 154 W4 + 2 W8 tables + 45 BF16 norms)
    total_params = 4_169_800_704
    ih4_payload = 2_725_804_032
    lut4_payload = ih4_payload  # same 4.25 bpw for all 154 W4 + W8 + norms (excl. 32 B LUT table)
    peel2_down_bytes = 22 * 3072 * 12  # 22 down_proj x 3072 rows x (2*u16 + 2*f32) = 811,008 B
    payload_map = {
        "bf16_ref": total_params * 2,
        "ih4_published": ih4_payload,
        "lut4_unrot_down_rms": lut4_payload,
        "lut4_unrot_down_peel2_rms": lut4_payload + peel2_down_bytes,
        "lut4_unrot_down_ls3": lut4_payload,
        "lut4_unrot_down_peel2_ls3": lut4_payload + peel2_down_bytes,
        "lut4_h64_nodiag_all154_rms": lut4_payload,
        "lut4_h64_d64_all154_ls3": lut4_payload,
        "lut4_h512_d512_all154_ls3": lut4_payload,
        "lut4_h512_d512_peel2_ls3": lut4_payload + peel2_down_bytes,
    }

    ablation_rows: List[Dict[str, object]] = []
    l21_down_row = [r for r in layer_sqnr_rows if int(r["layer"]) == 21 and r["proj"] == "mlp.down_proj"][0]
    for arm in ARMS:
        lm_w = w_lm_bf16 if arm == "bf16_ref" else w_lm_w8
        logits = logits_bf16 if arm == "bf16_ref" else F.linear(h_state[arm][0].squeeze(0), lm_w).float()
        nonfin = int((~torch.isfinite(logits)).sum())
        nll_sum = float(F.cross_entropy(logits, tgt_dialogue, reduction="sum"))
        ppl = math.exp(nll_sum / 289.0)
        ppl_delta = (ppl / bf_ppl - 1.0) * 100.0
        top1 = int((logits.argmax(dim=-1) == top1_bf16).sum())
        top1_pct = 100.0 * top1 / 289.0
        if arm == "bf16_ref":
            kl = 0.0
            lrmse = 0.0
            w4_mean = 0.0
            dn_mean = 0.0
            ot_mean = 0.0
            l21_sq = 0.0
            min_w4 = 0.0
        else:
            logp = F.log_softmax(logits, dim=-1)
            kl = float((p_bf16 * (logp_bf16 - logp)).sum(dim=-1).mean())
            lrmse = float((logits - logits_bf16).pow(2).mean().sqrt())
            col = f"{arm}_db"
            all_v = [float(r[col]) for r in layer_sqnr_rows]
            dn_v = [float(r[col]) for r in layer_sqnr_rows if r["proj"] == "mlp.down_proj"]
            ot_v = [float(r[col]) for r in layer_sqnr_rows if r["proj"] != "mlp.down_proj"]
            w4_mean = sum(all_v) / len(all_v)
            dn_mean = sum(dn_v) / len(dn_v)
            ot_mean = sum(ot_v) / len(ot_v)
            l21_sq = float(l21_down_row[col])
            min_w4 = min(all_v)

        p1_logits = F.linear(h_state[arm][1][:, -1, :], lm_w).float()
        p1_tok_id = int(p1_logits.argmax(dim=-1).item())
        p1_tok_str = id_to_tok.get(p1_tok_id, f"<id:{p1_tok_id}>")

        pb = payload_map[arm]
        l1_r = loop1_rel_rmse[arm]
        l2_r = loop2_rel_rmse[arm]
        amp = 0.0 if arm == "bf16_ref" else (l2_r / max(l1_r, 1e-12))
        log_ppl_ratio = (nll_sum - bf_nll_sum) / 289.0
        target_align = log_ppl_ratio - kl

        row = {
            "arm": arm,
            "payload_bytes": pb,
            "payload_gib": f"{pb / (1024.0 ** 3):.4f}",
            "w4_mean_sqnr_db": f"{w4_mean:.4f}",
            "down_proj_mean_sqnr_db": f"{dn_mean:.4f}",
            "other_w4_mean_sqnr_db": f"{ot_mean:.4f}",
            "l21_down_proj_sqnr_db": f"{l21_sq:.4f}",
            "min_w4_sqnr_db": f"{min_w4:.4f}",
            "loop1_hidden_rel_rmse": f"{l1_r:.6f}",
            "loop2_hidden_rel_rmse": f"{l2_r:.6f}",
            "loop2_over_loop1_ratio": f"{amp:.4f}",
            "loop1_hidden_cos": f"{loop1_cos[arm]:.6f}",
            "loop2_hidden_cos": f"{loop2_cos[arm]:.6f}",
            "nll_sum": f"{nll_sum:.6f}",
            "ppl": f"{ppl:.4f}",
            "ppl_delta_pct": f"{ppl_delta:.2f}",
            "top1_matches": top1,
            "top1_pct": f"{top1_pct:.2f}",
            "kl_vs_bf16": f"{kl:.6f}",
            "log_ppl_ratio_nats": f"{log_ppl_ratio:.6f}",
            "target_alignment_nats": f"{target_align:.6f}",
            "logit_rmse_vs_bf16": f"{lrmse:.4f}",
            "nonfinite_logits": nonfin,
            "p1_first_tok_id": p1_tok_id,
            "p1_first_tok_str": p1_tok_str,
        }
        ablation_rows.append(row)
        print(
            f"  [{arm:26s}] W4={w4_mean:5.2f} L21={l21_sq:5.2f} | L1={l1_r:.4f} -> L2={l2_r:.4f} ({amp:.2f}x) | "
            f"PPL={ppl:7.2f} ({ppl_delta:+6.2f}%) | Top1={top1:3d}/289 | KL={kl:.4f} | RMSE={lrmse:.4f} | P1='{p1_tok_str}'"
        )

    ab_fields = list(ablation_rows[0].keys())
    with (out_dir / "nanbeige_44l_ablation_289tok.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ab_fields, lineterminator="\n")
        w.writeheader()
        w.writerows(ablation_rows)

    # Save artifact certification JSON
    ih4_ab = ablation_rows[1]
    cert = {
        "upstream_repo": "Nanbeige/Nanbeige4.3-3B",
        "upstream_revision": EXPECTED_BASE_REV,
        "upstream_license": "Apache-2.0",
        "upstream_shard_count": 2,
        "upstream_shard_sha256": shard_shas,
        "ih4_repo": "ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4",
        "ih4_license": "Apache-2.0",
        "ih4_model_safetensors_sha256": ih4_model_sha,
        "ih4_model_safetensors_bytes": int(ih4_model_path.stat().st_size),
        "ih4_payload_bytes": int(qm["payload_bytes"]),
        "ih4_payload_gib": round(float(qm["payload_gib"]), 6),
        "logical_params": total_params,
        "num_physical_layers": NUM_LAYERS,
        "num_loops": NUM_LOOPS,
        "effective_layers": NUM_LAYERS * NUM_LOOPS,
        "w4_matrix_count": 154,
        "all_154_k_div_512": True,
        "untied_w8_embed_sqnr_db": round(emb_w8_sqnr, 4),
        "untied_w8_lm_head_sqnr_db": round(lm_w8_sqnr, 4),
        "dialogue_token_count": len(dialogue_ids),
        "scored_tokens": 289,
        "dialogue_ids_sha256": dialogue_sha,
        "rtx3080_receipt_reference": {
            "bf16_ppl_8tok": round(float(rcpt["arms"]["bf16_streaming"]["corpus"]["perplexity"]), 4),
            "bf16_ppl_1tok": round(float(rcpt["arms"]["bf16_streaming"]["autoregressive_corpus"]["perplexity"]), 4),
            "ih4_ppl_8tok": round(float(rcpt["arms"]["tier2_cuda_metal_ih4"]["corpus"]["perplexity"]), 4),
            "ih4_ppl_1tok": round(float(rcpt["arms"]["tier2_cuda_metal_ih4"]["autoregressive_corpus"]["perplexity"]), 4),
            "ih4_top1_pct_8tok": round(float(rcpt["arms"]["tier2_cuda_metal_ih4"]["corpus"]["comparison"]["top1_pct"]), 4),
            "ih4_kl_8tok": round(float(rcpt["arms"]["tier2_cuda_metal_ih4"]["corpus"]["comparison"]["mean_kl_reference_to_candidate"]), 6),
            "ih4_logit_rmse_8tok": round(float(rcpt["arms"]["tier2_cuda_metal_ih4"]["corpus"]["comparison"]["logit_rmse"]), 4),
            "ih4_w4_mean_sqnr_db": round(float(qm["w4_mean_sqnr_db"]), 4),
            "ih4_l21_down_sqnr_db": round(float(qm["per_tensor_sqnr_db"]["model.layers.21.mlp.down_proj.weight"]), 4),
        },
        "m1max_cpu_reproduction": {
            "bf16_ppl": round(bf_ppl, 4),
            "ih4_ppl": round(float(ih4_ab["ppl"]), 4),
            "ih4_top1_pct": round(float(ih4_ab["top1_pct"]), 4),
            "ih4_kl": round(float(ih4_ab["kl_vs_bf16"]), 6),
            "ih4_logit_rmse": round(float(ih4_ab["logit_rmse_vs_bf16"]), 4),
            "ih4_w4_mean_sqnr_db": round(float(ih4_ab["w4_mean_sqnr_db"]), 4),
            "ih4_l21_down_sqnr_db": round(float(ih4_ab["l21_down_proj_sqnr_db"]), 4),
        },
        "runtime_env": {
            "python_version": ".".join(map(str, __import__("sys").version_info[:3])),
            "torch_version": torch.__version__,
        },
    }
    (out_dir / "nanbeige_artifact_cert.json").write_text(json.dumps(cert, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
