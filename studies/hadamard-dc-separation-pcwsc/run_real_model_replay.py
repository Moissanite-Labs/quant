#!/usr/bin/env python3
"""Offline CPU-only real-model micro-replay (< 400 MiB peak RSS).

Streams pretrained layer weights directly from cached safetensors files via
bounded seek/read + NumPy (zero PyTorch import, zero network access,
HF_HUB_OFFLINE=1, CUDA_VISIBLE_DEVICES=""). Evaluates real post-activation
distributions and symmetric per-token INT4 quantization across:
  - intfloat/multilingual-e5-small (12-layer BERT, GELU, K=1536)
  - HuggingFaceTB/SmolLM2-360M (32-layer Llama, SwiGLU, K=2560)

Zero bare assert statements. If local offline cache entries are absent, exits
cleanly with real_model_replay="skipped".
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import struct
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


HAD163_MASKS: Tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666,
    0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C,
    0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)

EVAL_PROMPTS: Tuple[str, ...] = (
    "passage: Quantizing post-activation hidden states under orthogonal rotations redistributes channel outliers across the block.",
    "passage: A positive activation mean concentrates into the constant Hadamard mode with amplitude growing as the square root of dimension.",
    "passage: Subtracting the mean before applying the transform annihilates the DC spike while preserving the orthogonal energy of the residual.",
    "passage: Grouped rotations over sixty-four channels cut worst-case DC amplitude and halve FP16 scale overhead relative to thirty-two channel groups.",
    "passage: Non-dyadic Hadamard matrices in column orientation lift symmetric block-diagonal spectra that stay invariant under Sylvester blocks.",
    "passage: Ridge-regularized Hessian weighting commutes with any orthogonal rotation and preserves the quadratic quantization error form.",
    "passage: Gated activations such as SwiGLU remain near zero mean on typical tokens, avoiding severe DC accumulation under full transforms.",
    "passage: Deterministic verification combines formal proofs, exact rational parity checks, and independent empirical benchmarks across seeds.",
)


def rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def find_cached_snapshot(hub_dir: str, repo_dir: str) -> Optional[str]:
    snaps_root = os.path.join(hub_dir, repo_dir, "snapshots")
    if not os.path.isdir(snaps_root):
        return None
    for entry in sorted(os.listdir(snaps_root)):
        cand = os.path.join(snaps_root, entry)
        if (
            os.path.isfile(os.path.join(cand, "config.json"))
            and os.path.isfile(os.path.join(cand, "model.safetensors"))
            and os.path.isfile(os.path.join(cand, "tokenizer.json"))
        ):
            return cand
    return None


def tokenize_in_child(tokenizer_json: str, prompts: Sequence[str]) -> Tuple[List[List[int]], float]:
    """Run Rust tokenizers in an isolated child process so its RSS is reclaimed."""
    code = (
        "import json, resource, sys\n"
        "from tokenizers import Tokenizer\n"
        "tok = Tokenizer.from_file(sys.argv[1])\n"
        "prompts = json.loads(sys.stdin.read())\n"
        "ids = [tok.encode(p).ids[:64] for p in prompts]\n"
        "rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)\n"
        "sys.stdout.write(json.dumps({'ids': ids, 'rss_mib': rss}))\n"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, tokenizer_json],
        input=json.dumps(list(prompts)),
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Tokenizer child failed (rc={proc.returncode}): {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    return data["ids"], float(data["rss_mib"])


class SafeTensorsStream:
    """Bounded-RSS streaming reader (seek+read, zero mmap page-table bloat)."""

    def __init__(self, path: str) -> None:
        self._fp = open(path, "rb")
        hlen = struct.unpack("<Q", self._fp.read(8))[0]
        self._header = json.loads(self._fp.read(hlen).decode("utf-8"))
        self._data_offset = 8 + hlen

    def close(self) -> None:
        self._fp.close()

    def load_f32(self, key: str) -> np.ndarray:
        meta = self._header[key]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        self._fp.seek(self._data_offset + start)
        raw = self._fp.read(end - start)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32)
        raise RuntimeError(f"Unsupported safetensors dtype {dtype} for {key}")

    def load_rows_f32(self, key: str, row_ids: Sequence[int]) -> np.ndarray:
        meta = self._header[key]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        if len(shape) != 2:
            raise RuntimeError(f"Expected 2D embedding tensor for {key}, got {shape}")
        cols = shape[1]
        start, _ = meta["data_offsets"]
        itemsize = 4 if dtype == "F32" else (2 if dtype == "BF16" else 0)
        if itemsize == 0:
            raise RuntimeError(f"Unsupported embedding dtype {dtype}")
        row_bytes = cols * itemsize
        out = np.empty((len(row_ids), cols), dtype=np.float32)
        for idx, rid in enumerate(row_ids):
            off = self._data_offset + start + int(rid) * row_bytes
            self._fp.seek(off)
            raw = self._fp.read(row_bytes)
            if dtype == "F32":
                out[idx] = np.frombuffer(raw, dtype=np.float32)
            else:
                u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                out[idx] = u32.view(np.float32)
        return out


def exact_gelu(x: np.ndarray) -> np.ndarray:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    # Vectorized erf via math.erf over flat view (exact, zero scipy import)
    flat = x.astype(np.float64).ravel()
    erf_vals = np.fromiter((math.erf(v * inv_sqrt2) for v in flat), dtype=np.float64, count=flat.size)
    return (0.5 * flat * (1.0 + erf_vals)).reshape(x.shape).astype(np.float32)


def exact_silu(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + np.exp(-np.clip(x64, -60.0, 60.0)))).astype(np.float32)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    mean = x64.mean(axis=-1, keepdims=True)
    var = ((x64 - mean) ** 2).mean(axis=-1, keepdims=True)
    y = (x64 - mean) / np.sqrt(var + eps)
    return (y * w.astype(np.float64) + b.astype(np.float64)).astype(np.float32)


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    ms = (x64 * x64).mean(axis=-1, keepdims=True)
    y = x64 / np.sqrt(ms + eps)
    return (y * w.astype(np.float64)).astype(np.float32)


def softmax_last(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    mx = x64.max(axis=-1, keepdims=True)
    ex = np.exp(x64 - mx)
    return ex / ex.sum(axis=-1, keepdims=True)


def fwht_last_axis(x: np.ndarray, block: int) -> np.ndarray:
    """Normalized Sylvester FWHT applied to contiguous blocks along the last axis."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % block != 0:
        raise RuntimeError(f"Dimension {k} not divisible by block {block}")
    y = x.astype(np.float64).reshape(-1, k // block, block).copy()
    h = 1
    while h < block:
        y = y.reshape(-1, block // (2 * h), 2, h)
        u = y[:, :, 0, :].copy()
        v = y[:, :, 1, :].copy()
        y[:, :, 0, :] = u + v
        y[:, :, 1, :] = u - v
        h *= 2
    y = y.reshape(orig_shape) * (1.0 / math.sqrt(float(block)))
    return y


def make_had163t_matrix() -> np.ndarray:
    m = np.empty((16, 16), dtype=np.float64)
    for i in range(16):
        for j in range(16):
            # H163T[i, j] = H163[j, i]
            m[i, j] = -0.25 if ((HAD163_MASKS[j] >> i) & 1) else 0.25
    return m


HAD163T_MAT = make_had163t_matrix()


def apply_had163t_blocks(x: np.ndarray, inverse: bool = False) -> np.ndarray:
    orig_shape = x.shape
    k = orig_shape[-1]
    y = x.astype(np.float64).reshape(-1, k // 16, 16)
    mat = HAD163T_MAT if inverse else HAD163T_MAT.T
    # Forward: y_row = x_row @ H163T^T (i.e. H163T @ x_col); inverse: @ H163T
    out = y @ mat
    return out.reshape(orig_shape)


def quantize_sym_int4_rows(x: np.ndarray) -> np.ndarray:
    """Per-token symmetric INT4 quantization with levels [-7, 7]."""
    amax = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.where(amax > 1e-12, amax / 7.0, 1.0)
    q = np.clip(np.rint(x / scale), -7.0, 7.0)
    return np.where(amax > 1e-12, q * scale, 0.0)


def snr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    if err <= 1e-30:
        return 120.0
    return 10.0 * math.log10(sig / err)


def mean_softmax_kl(ref_logits: np.ndarray, approx_logits: np.ndarray) -> float:
    p = softmax_last(ref_logits)
    q = softmax_last(approx_logits)
    kl = np.sum(p * (np.log(np.maximum(p, 1e-12)) - np.log(np.maximum(q, 1e-12))), axis=-1)
    return float(np.mean(kl))


def evaluate_activation_arms(
    x: np.ndarray,
    w_down: np.ndarray,
    b_down: Optional[np.ndarray],
    pad_dim: int,
    layer_seed: int,
) -> dict:
    """Evaluate all 9 INT4 rotation/centering arms on real layer post-activations."""
    x64 = x.astype(np.float64)
    w64 = w_down.astype(np.float64)
    b64 = b_down.astype(np.float64) if b_down is not None else None
    t_cnt, k_dim = x64.shape

    y_ref = x64 @ w64.T
    if b64 is not None:
        y_ref = y_ref + b64

    # Activation statistics
    tok_mu = x64.mean(axis=-1, keepdims=True)
    tok_std = x64.std(axis=-1, keepdims=True)
    global_mu = float(np.mean(x64))
    global_std = float(np.std(x64))
    dc_power_frac = float(
        np.mean((k_dim * (tok_mu[:, 0] ** 2)) / np.maximum(np.sum(x64 ** 2, axis=-1), 1e-12))
    )
    frac_pos = float(np.mean(x64 > 0.0))

    # Deterministic random signed permutation (per-layer seed)
    rng = np.random.default_rng(1000 + layer_seed)
    perm = rng.permutation(k_dim)
    inv_perm = np.argsort(perm)
    signs = rng.choice(np.array([-1.0, 1.0]), size=k_dim)

    x_cent = x64 - tok_mu
    w_row_sum = np.sum(w64, axis=-1)  # shape (H,)

    def reconstruct_from_centered(x_cent_hat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x_hat = x_cent_hat + tok_mu
        # Exact bias-folded affine output: W @ x_cent_hat + (b + mu * sum(W))
        y_hat = x_cent_hat @ w64.T + tok_mu * w_row_sum[None, :]
        if b64 is not None:
            y_hat = y_hat + b64
        return x_hat, y_hat

    arms_xhat: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    # 1. Unrotated
    xh = quantize_sym_int4_rows(x64)
    yh = xh @ w64.T + (b64 if b64 is not None else 0.0)
    arms_xhat["unrot"] = (xh, yh)

    # 2. Uncentered 512-block FWHT
    r = fwht_last_axis(x64, 512)
    xh = fwht_last_axis(quantize_sym_int4_rows(r), 512)
    yh = xh @ w64.T + (b64 if b64 is not None else 0.0)
    arms_xhat["fwht_512_uncent"] = (xh, yh)

    # 3. Uncentered full power-of-2 padded FWHT
    xp = np.zeros((t_cnt, pad_dim), dtype=np.float64)
    xp[:, :k_dim] = x64
    r = fwht_last_axis(xp, pad_dim)
    xh = fwht_last_axis(quantize_sym_int4_rows(r), pad_dim)[:, :k_dim]
    yh = xh @ w64.T + (b64 if b64 is not None else 0.0)
    arms_xhat["fwht_pad_uncent"] = (xh, yh)

    # 4. Uncentered grouped H_64
    r = fwht_last_axis(x64, 64)
    xh = fwht_last_axis(quantize_sym_int4_rows(r), 64)
    yh = xh @ w64.T + (b64 if b64 is not None else 0.0)
    arms_xhat["grouped_h64_uncent"] = (xh, yh)

    # 5. Centered grouped H_64 (per-group mean centering + exact block bias fold)
    n_grp = k_dim // 64
    xg = x64.reshape(t_cnt, n_grp, 64)
    grp_mu = xg.mean(axis=-1, keepdims=True)
    xg_c = (xg - grp_mu).reshape(t_cnt, k_dim)
    r = fwht_last_axis(xg_c, 64)
    xg_c_hat = fwht_last_axis(quantize_sym_int4_rows(r), 64)
    xh = (xg_c_hat.reshape(t_cnt, n_grp, 64) + grp_mu).reshape(t_cnt, k_dim)
    # Exact group bias fold equals W @ xh + b
    yh = xh @ w64.T + (b64 if b64 is not None else 0.0)
    arms_xhat["grouped_h64_cent"] = (xh, yh)

    # 6. Centered 512-block FWHT (global token mean centered, exact bias fold)
    r = fwht_last_axis(x_cent, 512)
    xc_hat = fwht_last_axis(quantize_sym_int4_rows(r), 512)
    arms_xhat["fwht_512_cent"] = reconstruct_from_centered(xc_hat)

    # 7. Centered full power-of-2 padded FWHT
    xp_c = np.zeros((t_cnt, pad_dim), dtype=np.float64)
    xp_c[:, :k_dim] = x_cent
    r = fwht_last_axis(xp_c, pad_dim)
    xc_hat = fwht_last_axis(quantize_sym_int4_rows(r), pad_dim)[:, :k_dim]
    arms_xhat["fwht_pad_cent"] = reconstruct_from_centered(xc_hat)

    # 8. Centered grouped chiral Had.16.3^T
    r = apply_had163t_blocks(x_cent, inverse=False)
    xc_hat = apply_had163t_blocks(quantize_sym_int4_rows(r), inverse=True)
    arms_xhat["had163t_cent"] = reconstruct_from_centered(xc_hat)

    # 9. Matched random signed-permutation null
    r = x64[:, perm] * signs[None, :]
    rq = quantize_sym_int4_rows(r)
    xh = (rq * signs[None, :])[:, inv_perm]
    yh = xh @ w64.T + (b64 if b64 is not None else 0.0)
    arms_xhat["rand_signed_perm_null"] = (xh, yh)

    metrics: Dict[str, dict] = {}
    for name, (x_hat, y_hat) in arms_xhat.items():
        metrics[name] = {
            "act_snr_db": round(snr_db(x64, x_hat), 6),
            "out_snr_db": round(snr_db(y_ref, y_hat), 6),
            "out_kl": round(mean_softmax_kl(y_ref, y_hat), 8),
        }

    return {
        "global_mu": round(global_mu, 6),
        "global_std": round(global_std, 6),
        "abs_mu_over_sigma": round(abs(global_mu) / max(global_std, 1e-12), 6),
        "mean_tok_abs_mu_over_sigma": round(
            float(np.mean(np.abs(tok_mu) / np.maximum(tok_std, 1e-12))), 6
        ),
        "dc_power_frac": round(dc_power_frac, 6),
        "frac_positive": round(frac_pos, 6),
        "arms": metrics,
    }


def replay_e5_small(snap_dir: str) -> dict:
    with open(os.path.join(snap_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    token_seqs, tok_rss = tokenize_in_child(os.path.join(snap_dir, "tokenizer.json"), EVAL_PROMPTS)

    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    head_dim = hidden // n_heads
    eps = float(cfg["layer_norm_eps"])

    st = SafeTensorsStream(os.path.join(snap_dir, "model.safetensors"))
    try:
        # Build initial sequence hidden states
        pos_w = st.load_f32("embeddings.position_embeddings.weight")
        tt_w = st.load_f32("embeddings.token_type_embeddings.weight")
        ln_w = st.load_f32("embeddings.LayerNorm.weight")
        ln_b = st.load_f32("embeddings.LayerNorm.bias")

        seq_states: List[np.ndarray] = []
        for ids in token_seqs:
            t_len = len(ids)
            w_emb = st.load_rows_f32("embeddings.word_embeddings.weight", ids)
            h = w_emb + pos_w[:t_len] + tt_w[0:1]
            h = layer_norm(h, ln_w, ln_b, eps)
            seq_states.append(h)
        del pos_w, tt_w, ln_w, ln_b
        gc.collect()

        layers_out = []
        for l_idx in range(n_layers):
            pfx = f"encoder.layer.{l_idx}."
            wq = st.load_f32(pfx + "attention.self.query.weight")
            bq = st.load_f32(pfx + "attention.self.query.bias")
            wk = st.load_f32(pfx + "attention.self.key.weight")
            bk = st.load_f32(pfx + "attention.self.key.bias")
            wv = st.load_f32(pfx + "attention.self.value.weight")
            bv = st.load_f32(pfx + "attention.self.value.bias")
            wo = st.load_f32(pfx + "attention.output.dense.weight")
            bo = st.load_f32(pfx + "attention.output.dense.bias")
            aln_w = st.load_f32(pfx + "attention.output.LayerNorm.weight")
            aln_b = st.load_f32(pfx + "attention.output.LayerNorm.bias")
            wi = st.load_f32(pfx + "intermediate.dense.weight")
            bi = st.load_f32(pfx + "intermediate.dense.bias")
            wd = st.load_f32(pfx + "output.dense.weight")
            bd = st.load_f32(pfx + "output.dense.bias")
            oln_w = st.load_f32(pfx + "output.LayerNorm.weight")
            oln_b = st.load_f32(pfx + "output.LayerNorm.bias")

            gelu_batches: List[np.ndarray] = []
            next_states: List[np.ndarray] = []
            scale = 1.0 / math.sqrt(float(head_dim))

            for h in seq_states:
                t_len = h.shape[0]
                q = (h @ wq.T + bq).reshape(t_len, n_heads, head_dim).transpose(1, 0, 2)
                k = (h @ wk.T + bk).reshape(t_len, n_heads, head_dim).transpose(1, 0, 2)
                v = (h @ wv.T + bv).reshape(t_len, n_heads, head_dim).transpose(1, 0, 2)
                scores = np.matmul(q, k.transpose(0, 2, 1)) * scale
                probs = softmax_last(scores).astype(np.float32)
                ctx = np.matmul(probs, v).transpose(1, 0, 2).reshape(t_len, hidden)
                attn_out = layer_norm(h + (ctx @ wo.T + bo), aln_w, aln_b, eps)
                post_gelu = exact_gelu(attn_out @ wi.T + bi)
                gelu_batches.append(post_gelu)
                mlp_out = post_gelu @ wd.T + bd
                next_states.append(layer_norm(attn_out + mlp_out, oln_w, oln_b, eps))

            all_x = np.concatenate(gelu_batches, axis=0)
            layer_res = evaluate_activation_arms(all_x, wd, bd, pad_dim=2048, layer_seed=l_idx)
            layer_res["layer"] = l_idx
            layers_out.append(layer_res)

            seq_states = next_states
            del wq, bq, wk, bk, wv, bv, wo, bo, aln_w, aln_b, wi, bi, wd, bd, oln_w, oln_b, gelu_batches, all_x
            gc.collect()
    finally:
        st.close()

    return {
        "model_id": "intfloat/multilingual-e5-small",
        "architecture": "BertModel",
        "activation": "gelu",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_layers": n_layers,
        "num_sequences": len(token_seqs),
        "total_tokens": sum(len(s) for s in token_seqs),
        "tokenizer_child_rss_mib": tok_rss,
        "layers": layers_out,
    }


def apply_rope(x: np.ndarray, theta: float) -> np.ndarray:
    """Non-interleaved Llama RoPE on shape (heads, T, head_dim)."""
    _, t_len, d = x.shape
    half = d // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / float(d)))
    pos = np.arange(t_len, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    cos = np.cos(freqs)[None, :, :]
    sin = np.sin(freqs)[None, :, :]
    x64 = x.astype(np.float64)
    x1 = x64[:, :, :half]
    x2 = x64[:, :, half:]
    out = np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return out.astype(np.float32)


def replay_smollm2_360m(snap_dir: str) -> dict:
    with open(os.path.join(snap_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    token_seqs, tok_rss = tokenize_in_child(os.path.join(snap_dir, "tokenizer.json"), EVAL_PROMPTS)

    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = hidden // n_heads
    rep = n_heads // n_kv
    eps = float(cfg["rms_norm_eps"])
    theta = float(cfg["rope_theta"])

    st = SafeTensorsStream(os.path.join(snap_dir, "model.safetensors"))
    try:
        seq_states: List[np.ndarray] = [
            st.load_rows_f32("model.embed_tokens.weight", ids) for ids in token_seqs
        ]

        layers_out = []
        for l_idx in range(n_layers):
            pfx = f"model.layers.{l_idx}."
            in_ln = st.load_f32(pfx + "input_layernorm.weight")
            wq = st.load_f32(pfx + "self_attn.q_proj.weight")
            wk = st.load_f32(pfx + "self_attn.k_proj.weight")
            wv = st.load_f32(pfx + "self_attn.v_proj.weight")
            wo = st.load_f32(pfx + "self_attn.o_proj.weight")
            post_ln = st.load_f32(pfx + "post_attention_layernorm.weight")
            w_gate = st.load_f32(pfx + "mlp.gate_proj.weight")
            w_up = st.load_f32(pfx + "mlp.up_proj.weight")
            w_down = st.load_f32(pfx + "mlp.down_proj.weight")

            swiglu_batches: List[np.ndarray] = []
            next_states: List[np.ndarray] = []
            scale = 1.0 / math.sqrt(float(head_dim))

            for h in seq_states:
                t_len = h.shape[0]
                hn = rms_norm(h, in_ln, eps)
                q = (hn @ wq.T).reshape(t_len, n_heads, head_dim).transpose(1, 0, 2)
                k = (hn @ wk.T).reshape(t_len, n_kv, head_dim).transpose(1, 0, 2)
                v = (hn @ wv.T).reshape(t_len, n_kv, head_dim).transpose(1, 0, 2)
                q = apply_rope(q, theta)
                k = apply_rope(k, theta)
                k_rep = np.repeat(k, rep, axis=0)
                v_rep = np.repeat(v, rep, axis=0)
                scores = np.matmul(q, k_rep.transpose(0, 2, 1)) * scale
                causal = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)
                probs = softmax_last(scores + causal[None, :, :]).astype(np.float32)
                ctx = np.matmul(probs, v_rep).transpose(1, 0, 2).reshape(t_len, hidden)
                h_mid = h + (ctx @ wo.T)
                hn2 = rms_norm(h_mid, post_ln, eps)
                post_swiglu = exact_silu(hn2 @ w_gate.T) * (hn2 @ w_up.T)
                swiglu_batches.append(post_swiglu)
                next_states.append(h_mid + (post_swiglu @ w_down.T))

            all_x = np.concatenate(swiglu_batches, axis=0)
            layer_res = evaluate_activation_arms(all_x, w_down, None, pad_dim=4096, layer_seed=100 + l_idx)
            layer_res["layer"] = l_idx
            layers_out.append(layer_res)

            seq_states = next_states
            del in_ln, wq, wk, wv, wo, post_ln, w_gate, w_up, w_down, swiglu_batches, all_x
            gc.collect()
    finally:
        st.close()

    return {
        "model_id": "HuggingFaceTB/SmolLM2-360M",
        "architecture": "LlamaForCausalLM",
        "activation": "swiglu",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_layers": n_layers,
        "num_sequences": len(token_seqs),
        "total_tokens": sum(len(s) for s in token_seqs),
        "tokenizer_child_rss_mib": tok_rss,
        "layers": layers_out,
    }


def summarize_model(m: dict) -> dict:
    layers = m["layers"]
    arm_names = list(layers[0]["arms"].keys())
    summary_arms = {}
    for a in arm_names:
        act_vals = [ly["arms"][a]["act_snr_db"] for ly in layers]
        out_vals = [ly["arms"][a]["out_snr_db"] for ly in layers]
        kl_vals = [ly["arms"][a]["out_kl"] for ly in layers]
        summary_arms[a] = {
            "mean_act_snr_db": round(float(np.mean(act_vals)), 4),
            "min_act_snr_db": round(float(np.min(act_vals)), 4),
            "max_act_snr_db": round(float(np.max(act_vals)), 4),
            "mean_out_snr_db": round(float(np.mean(out_vals)), 4),
            "mean_out_kl": round(float(np.mean(kl_vals)), 8),
        }
    return {
        "mean_global_mu": round(float(np.mean([ly["global_mu"] for ly in layers])), 6),
        "mean_abs_mu_over_sigma": round(float(np.mean([ly["abs_mu_over_sigma"] for ly in layers])), 6),
        "mean_tok_abs_mu_over_sigma": round(
            float(np.mean([ly["mean_tok_abs_mu_over_sigma"] for ly in layers])), 6
        ),
        "mean_dc_power_frac": round(float(np.mean([ly["dc_power_frac"] for ly in layers])), 6),
        "mean_frac_positive": round(float(np.mean([ly["frac_positive"] for ly in layers])), 6),
        "arms": summary_arms,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline CPU real-model micro-replay (<400 MiB RSS)")
    parser.add_argument(
        "--hf-hub-cache",
        default=os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"),
        help="Path to local Hugging Face hub cache",
    )
    parser.add_argument("--out", default="", help="Optional path to write JSON output")
    args = parser.parse_args(argv)

    e5_snap = find_cached_snapshot(args.hf_hub_cache, "models--intfloat--multilingual-e5-small")
    smol_snap = find_cached_snapshot(args.hf_hub_cache, "models--HuggingFaceTB--SmolLM2-360M")

    if e5_snap is None and smol_snap is None:
        payload = {
            "real_model_replay": "skipped (no <=0.5B offline cache)",
            "parent_peak_rss_mib": rss_mib(),
        }
        txt = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(txt)
        sys.stdout.write(txt)
        return 0

    models_res = {}
    max_child_rss = 0.0
    if e5_snap is not None:
        e5_res = replay_e5_small(e5_snap)
        e5_res["summary"] = summarize_model(e5_res)
        max_child_rss = max(max_child_rss, e5_res["tokenizer_child_rss_mib"])
        models_res["multilingual_e5_small_gelu"] = e5_res
    if smol_snap is not None:
        smol_res = replay_smollm2_360m(smol_snap)
        smol_res["summary"] = summarize_model(smol_res)
        max_child_rss = max(max_child_rss, smol_res["tokenizer_child_rss_mib"])
        models_res["smollm2_360m_swiglu"] = smol_res

    parent_rss = rss_mib()
    peak_any_rss = max(parent_rss, max_child_rss)
    if peak_any_rss >= 400.0:
        raise RuntimeError(f"Exceeded 400 MiB peak RSS budget: {peak_any_rss} MiB")

    payload = {
        "real_model_replay": "completed",
        "offline_mode": True,
        "cpu_only": True,
        "parent_peak_rss_mib": parent_rss,
        "max_child_rss_mib": max_child_rss,
        "peak_any_process_rss_mib": peak_any_rss,
        "rss_budget_mib": 400.0,
        "models": models_res,
    }
    txt = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt)
    else:
        sys.stdout.write(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
