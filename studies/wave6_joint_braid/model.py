"""Offline SmolLM2-135M. Adapted from the layer replay in siliquant PR #154."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

LAYERS, HEADS, KV_HEADS, DIM, BLOCK = 30, 9, 3, 64, 24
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


SNAPSHOT = {
    "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
}
WIKI = {
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
DEFAULT_WIKI = (Path.home() / ".cache/huggingface/hub/datasets--Salesforce--wikitext"
                / "snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(snapshot, wiki, *, long_context=False):
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq

    if any(digest(snapshot / k) != v for k, v in SNAPSHOT.items()):
        raise ValueError("unexpected SmolLM2-135M snapshot")
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))

    def tokens(split, count):
        path = wiki / f"{split}-00000-of-00001.parquet"
        if digest(path) != WIKI[split]:
            raise ValueError(f"unexpected WikiText-2 {split} split")
        rows = pq.read_table(path, columns=["text"], use_threads=False)["text"]
        text = "\n\n".join(rows.slice(0, 256).to_pylist())
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        return np.array(ids[:count], dtype="<i4")

    cal = tokens("validation", 1008).reshape(2, 504)
    if long_context:
        return cal, tokens("test", 1010 + 2905)[1010:].reshape(1, 2905)
    return cal, tokens("test", 1010).reshape(2, 505)


class Checkpoint:
    """Only the tied embedding persists between layers. Input hashes checked by inputs."""

    def __init__(self, snapshot):
        self.path = snapshot / "model.safetensors"
        with self.path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            self.tensors = json.loads(f.read(size))
            self.base = f.tell()
        self.embedding = self._read("model.embed_tokens")
        self.final = self._read("model.norm")

    def _read(self, key):
        t = self.tensors[key + ".weight"]
        start, end = t["data_offsets"]
        count = math.prod(t["shape"])
        if t["dtype"] != "BF16" or end - start != 2 * count:
            raise ValueError("expected BF16 tensor")
        raw = np.fromfile(self.path, "<u2", count, offset=self.base + start)
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])

    def layer(self, i):
        return {k: self._read(f"model.layers.{i}.{v}") for k, v in NAMES.items()}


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
        raise ValueError("expected complete 24-token blocks")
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


def forward(model, tokens, *, cache=None, capture=None, attend=None, start=0):
    """Pass past post-RoPE keys to the codec. Capture sees calibration inputs."""
    batch, length = tokens.shape
    phase = tuple(p[start:] for p in phases(start + length))
    x = model.embedding[tokens]
    for i in range(LAYERS):
        w = model.layer(i)

        def project(name):
            y = a @ w[name].T
            return y.reshape(batch, length, -1, DIM).swapaxes(1, 2)

        a = norm(x, w["attn_norm"])
        q = rotate(project("attn_q"), phase)
        pre, v = project("attn_k"), project("attn_v")
        k = rotate(pre, phase)
        if attend is None:
            sealed = (None if cache is None else
                      cache(i, k[:, :, :-BLOCK], v[:, :, :-BLOCK], phase, q))
            y = attention(q, k, v, sealed)
        else:
            y = attend(i, q, k, v, phase)
        attn = y.swapaxes(1, 2).reshape(batch, length, -1)
        x += attn @ w["attn_output"].T
        z = norm(x, w["ffn_norm"])
        gate = z @ w["ffn_gate"].T
        with np.errstate(over="ignore"):
            hidden = (gate / (1 + np.exp(-gate))) * (z @ w["ffn_up"].T)
        if capture is not None:
            capture(i, pre, a, attn, z, hidden, w)
        x += hidden @ w["ffn_down"].T
    return norm(x, model.final)


def calibrate(model, tokens):
    means = []

    def collect(i, keys, *unused):
        means.append(keys.mean(axis=(0, 2), dtype=np.float64))

    forward(model, tokens, capture=collect)
    return np.stack(means).astype("<f2")
