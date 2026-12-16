"""Layer-streamed FP32 replay with grouped query attention and sealed past tiles."""

import math

import numpy as np

from siliquant.gguf import Q40, Q4K, read_gguf
from siliquant.gguf.convert import _sources

LAYERS, HEADS, KV_HEADS, DIM, BLOCK = 30, 9, 3, 64, 64
NAMES = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def split_pairs(w):
    """Undo the GGUF Q/K row permutation for split-half RoPE."""
    return w.reshape(-1, DIM // 2, 2, w.shape[1]).swapaxes(1, 2).reshape(w.shape)


def decode_q4(kind, data, shape, verify):
    codec = {"Q4_K": Q4K, "Q4_0": Q40}[kind]
    values = codec(shape[1]).unpack(data)
    if verify:
        oracle = codec(shape[1], native=False).unpack(data)
        if values.tobytes() != oracle.tobytes():
            raise ArithmeticError(f"{kind} decoder mismatch")
    return np.frombuffer(values, np.float32).reshape(shape)


class Checkpoint:
    """Only the tied embedding persists between layers."""

    def __init__(self, path):
        if path.is_dir():
            self.gguf = None
            self.tensors = _sources(path, path)
            self.embedding = self._hf("model.embed_tokens")
            self.final = self._hf("model.norm")
        else:
            self.gguf = read_gguf(path)
            self.tensors = self.gguf.tensors
            name = "token_embd.weight"
            info = self.tensors[name]
            if info.kind != "Q8_0":
                raise ValueError("expected a Q8_0 tied embedding")
            data = np.fromfile(path, dtype=[("d", "<f2"), ("q", "i1", 32)],
                               count=info.nbytes // 34, offset=info.offset)
            self.embedding = (data["d"][:, None].astype(np.float32) * data["q"]).reshape(info.shape)
            self.final = self._gguf("output_norm")

    def _hf(self, key):
        t = self.tensors[key + ".weight"]
        if t.dtype != "BF16":
            raise ValueError("expected BF16 SmolLM2 source")
        raw = np.fromfile(t.path, "<u2", math.prod(t.shape), offset=t.offset)
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(t.shape)

    def _gguf(self, key, verify=False):
        name = key + ".weight"
        info, data = self.tensors[name], self.gguf.read(name)
        if info.kind == "F32":
            return np.frombuffer(data, "<f4").reshape(info.shape)
        return decode_q4(info.kind, data, info.shape, verify)

    def layer(self, i, verify=False):
        if self.gguf is None:
            return {k: self._hf(f"model.layers.{i}.{v}") for k, v in NAMES.items()}
        result = {}
        for k in NAMES:
            w = self._gguf(f"blk.{i}.{k}", verify)
            result[k] = split_pairs(w) if k in ("attn_q", "attn_k") else w
        return result


def phases(length):
    freqs = 1 / (100000.0 ** (np.arange(0, DIM, 2, dtype=np.float32) / DIM))
    angle = np.arange(length, dtype=np.float32)[:, None] * freqs
    return np.cos(angle), np.sin(angle)


def rotate(x, phase):
    a, b = np.split(x, 2, axis=-1)
    c, s = phase
    return np.concatenate((a*c - b*s, a*s + b*c), axis=-1)


def attention(q, k, v, sealed):
    """Each query sees only *previous* sealed blocks and its own causal FP32 block."""
    batch, _, length, _ = q.shape
    if not length or length % BLOCK:
        raise ValueError("expected complete 64-token blocks")
    group = HEADS // KV_HEADS
    mask = np.triu(np.full((BLOCK, BLOCK), -np.inf, np.float32), 1)
    out = np.empty_like(q)
    # One physical copy per KV head. Group queries sharing it into a single GEMM.
    keys, values = np.ascontiguousarray(k), np.ascontiguousarray(v)
    if sealed is not None:
        keys, values = keys.copy(), values.copy()
    for start in range(0, length, BLOCK):
        end = start + BLOCK
        rows = q[:, :, start:end].reshape(batch, KV_HEADS, group * BLOCK, DIM)
        scores = rows @ keys[:, :, :end].swapaxes(-2, -1)
        scores *= 1 / math.sqrt(DIM)
        scores.reshape(batch, KV_HEADS, group, BLOCK, end)[..., start:] += mask
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        y = scores @ values[:, :, :end]
        out[:, :, start:end] = y.reshape(batch, HEADS, BLOCK, DIM)
        if sealed is not None and end < length:
            keys[:, :, start:end] = sealed[0][:, :, start:end]
            values[:, :, start:end] = sealed[1][:, :, start:end]
    return out


def norm(x, weight):
    return weight * (x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5))


def forward(model, tokens, *, cache=None, observe=None, capture=None, verify=False):
    """Pass past post-RoPE keys to the codec. Capture sees calibration inputs."""
    batch, length = tokens.shape
    phase = phases(length)
    x = model.embedding[tokens]
    for i in range(LAYERS):
        w = model.layer(i, verify)

        def project(name):
            y = a @ w[name].T
            return y.reshape(batch, length, -1, DIM).swapaxes(1, 2)

        a = norm(x, w["attn_norm"])
        q = rotate(project("attn_q"), phase)
        pre, v = project("attn_k"), project("attn_v")
        k = rotate(pre, phase)
        sealed = None if cache is None else cache(i, k[:, :, :-BLOCK], v[:, :, :-BLOCK], phase)
        y = attention(q, k, v, sealed)
        if observe is not None:
            observe(i, y)
        attn = y.swapaxes(1, 2).reshape(batch, length, -1)
        x += attn @ w["attn_output"].T
        z = norm(x, w["ffn_norm"])
        gate = z @ w["ffn_gate"].T
        hidden = (gate / (1 + np.exp(-gate))) * (z @ w["ffn_up"].T)
        if capture is not None:
            capture(i, pre, a, attn, z, hidden, w)
        x += hidden @ w["ffn_down"].T
    return norm(x, model.final)


def calibrate(model, tokens, *, white_dir=None, verify=False):
    """Measure drift before FP16 header rounding. RMS uses the same pre-RoPE center."""
    means, scales = [], []

    def collect(i, keys, a, attn, z, hidden, w):
        mean = keys.mean(axis=(0, 2), dtype=np.float64)
        residual = keys - mean[None, :, None]
        means.append(mean)
        scales.append(np.sqrt(np.mean(residual**2, axis=(0, 2, 3))))
        if white_dir is not None:
            np.savez(white_dir / f"white-{i}.npz", x=hidden[0], w=w["ffn_down"][:32],
                     qx=a[0], qw=w["attn_q"][:32], ox=attn[0], ow=w["attn_output"][:32],
                     gx=z[0], gw=w["ffn_gate"][:32])

    forward(model, tokens, capture=collect, verify=verify)
    return np.stack(means), np.stack(scales)
