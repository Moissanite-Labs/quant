"""Layerwise CPU activation capture for dense HF decoders, in original HF row order.

Only the current layer's projection inputs live alongside the residual stream.
Compute the principal blocks of X.T X / N on demand. The encoder applies a
single trace-scaled shift across all blocks of each projection.
"""

from __future__ import annotations

from array import array
import ctypes as ct
from functools import cache
import gc
import math

from ..codecs._validation import require
from .hf_export import _architecture, llama3_factors
from .q4k import _D, _F, _library, _pointer


@cache
def _kernels():
    lib = _library()
    for func, sizes, arrays in (
        (lib.sq_project, 5, [_F, _F, _F]),
        (lib.sq_gram_tile_sized, 5, [_F, _D]),
        (lib.sq_attention, 5, [_F, _F, _F, _F, _D]),
    ):
        func.argtypes = [ct.c_size_t] * sizes + arrays
        func.restype = None
    return lib


def _moment(left, right):
    # Match the sequential binary64 accumulation in the C11 kernel. Python
    # 3.12 and newer use a compensated summation algorithm for sum(floats).
    total = 0.0
    for a, b in zip(left, right):
        total += a*b
    return total / len(left)


def gram_tiles(x: array, width: int, *, native=True, principal_only=False, block_size=256):
    """Yield (row, column, tile) for the upper block triangle of X.T X / N.

    Rows of X are contiguous. Tiles have side length 32 or 256, with partial
    edges for arbitrary projection widths. Transpose to recover the lower half.
    """
    require(type(width) is int and width > 0 and isinstance(x, array) and
            x.typecode == "f" and len(x) and len(x) % width == 0,
            "CAL_SHAPE", "expected complete FP32 rows")
    require(type(block_size) is int and block_size in (32, 256),
            "CAL_SHAPE", "expected a block size of 32 or 256")
    n = len(x) // width
    for a in range(0, width, block_size):
        rows = min(block_size, width - a)
        for b in range(a, a + 1 if principal_only else width, block_size):
            cols = min(block_size, width - b)
            if native:
                h = array("d", [0]) * (rows * cols)
                _kernels().sq_gram_tile_sized(n, width, a, b, block_size, _pointer(x), _pointer(h))
                tile = [h[i:i + cols] for i in range(0, len(h), cols)]
            else:
                left = [x[j::width] for j in range(a, a + rows)]
                right = [x[j::width] for j in range(b, b + cols)]
                tile = [array("d", (_moment(u, v) for v in right)) for u in left]
            yield a, b, tile


def gram_blocks(x: array, width: int, *, native=True, block_size=256):
    """Principal blocks only, sufficient for the Q4 fit and global trace."""
    require(type(width) is int and type(block_size) is int and block_size in (32, 256)
            and width % block_size == 0, "CAL_SHAPE", "expected whole 32 or 256 column blocks")
    return [h for _, _, h in gram_tiles(x, width, native=native, principal_only=True, block_size=block_size)]


def _attention(n, heads, kv, dim, window, q, k, v, native):
    require(len(q) == n*heads*dim and len(k) == len(v) == n*kv*dim,
            "CAL_SHAPE", "inconsistent grouped attention dimensions")
    y = array("f", [0]) * len(q)
    if native:
        scores = array("d", [0]) * n
        _kernels().sq_attention(n, heads, kv, dim, window, _pointer(q), _pointer(k),
                                _pointer(v), _pointer(y), _pointer(scores))
        return y
    for pos in range(n):
        for head in range(heads):
            offset = (pos * heads + head) * dim
            group = head // (heads // kv)
            keys = [(j*kv + group)*dim for j in range(max(0, pos+1-window), pos+1)]
            scores = [sum(q[offset+a]*k[j+a] for a in range(dim)) / math.sqrt(dim)
                      for j in keys]
            peak = max(scores)
            weights = [math.exp(s - peak) for s in scores]
            total = sum(weights)
            for a in range(dim):
                y[offset+a] = sum(w*v[j+a] for w, j in zip(weights, keys)) / total
    return y


def _sum(x, y):
    return array("f", (a+b for a, b in zip(x, y, strict=True)))


class Calibration:
    """Advance monotonically through the original safetensors, one prompt at a time.

    Pass the unpermuted slices validated by hf_export.prepare. Inputs are shared
    between Q/K/V and between gate/up. The embedding is a lookup, so only the
    decoder projections and an optional untied output head need Grams.
    """

    def __init__(self, config, tensors, ids, native=True):
        _, fields, rope = _architecture(config)
        self.n = len(ids)
        require(0 < self.n <= fields["context_length"] and
                all(type(i) is int and 0 <= i < fields["vocab_size"] for i in ids),
                "CAL_IDS", "expected in-vocabulary tokens fitting one context")
        self.tensors = tensors
        self.native = native
        self.layers = fields["block_count"]
        self.heads = fields["attention.head_count"]
        self.kv = fields["attention.head_count_kv"]
        self.dim = fields["attention.key_length"]
        self.eps = fields["attention.layer_norm_rms_epsilon"]
        self.window = fields.get("attention.sliding_window", self.n)
        self.layer = -1
        self.captured = {}
        theta = fields["rope.freq_base"]
        factors = (llama3_factors(rope, self.dim, theta) if rope else
                   [fields.get("rope.scaling.factor", 1.0)] * (self.dim // 2))
        frequencies = [theta ** (-2*j / self.dim) / f for j, f in enumerate(factors)]
        self.cos = array("f", (math.cos(i*f) for i in range(self.n) for f in frequencies))
        self.sin = array("f", (math.sin(i*f) for i in range(self.n) for f in frequencies))
        width = fields["embedding_length"]
        embedding = tensors["model.embed_tokens.weight"]
        self.hidden = array("f")
        for idx in ids:
            self.hidden.extend(embedding.read(idx * width, width))

    def _norm(self, x, key):
        tensor = self.tensors[key]
        width, = tensor.shape
        scale = tensor.read(0, width)
        out = array("f")
        for start in range(0, len(x), width):
            row = x[start:start + width]
            inv = 1 / math.sqrt(sum(v*v for v in row) / width + self.eps)
            out.extend(v*inv*w for v, w in zip(row, scale, strict=True))
        return out

    def _linear(self, x, prefix):
        key = prefix + ".weight"
        tensor = self.tensors[key]
        m, k = tensor.shape
        require(len(x) == self.n*k, "CAL_SHAPE", f"wrong input width for {key}")
        self.captured[key] = x
        out = array("f", [0]) * (self.n*m)
        for start in range(0, m, 64):
            rows = min(64, m-start)
            w = tensor.read(start*k, rows*k)
            require(isinstance(w, array) and w.typecode == "f" and len(w) == rows*k,
                    "CAL_SHAPE", f"invalid tile from {key}")
            if self.native:
                _kernels().sq_project(self.n, k, m, start, rows,
                                      _pointer(x), _pointer(w), _pointer(out))
            else:
                for i in range(self.n):
                    src = x[i*k:(i+1)*k]
                    for j in range(rows):
                        out[i*m+start+j] = sum(a*b for a, b in zip(src, w[j*k:(j+1)*k]))
        if prefix + ".bias" in self.tensors:
            bias = self.tensors[prefix + ".bias"].read(0, m)
            for i, value in enumerate(out):
                out[i] = value + bias[i % m]
        return out

    def _rotate(self, x, heads, norm):
        if norm in self.tensors:
            x = self._norm(x, norm)
        half = self.dim // 2
        for i in range(self.n):
            c = self.cos[i*half:(i+1)*half]
            s = self.sin[i*half:(i+1)*half]
            for head in range(heads):
                off = (i*heads+head) * self.dim
                for j in range(half):
                    a, b = x[off+j], x[off+j+half]
                    x[off+j], x[off+j+half] = a*c[j]-b*s[j], a*s[j]+b*c[j]
        return x

    def _forward(self, i):
        layer = f"model.layers.{i}."
        attn, mlp = layer + "self_attn.", layer + "mlp."
        z = self._norm(self.hidden, layer + "input_layernorm.weight")
        q = self._rotate(self._linear(z, attn + "q_proj"), self.heads, attn + "q_norm.weight")
        k = self._rotate(self._linear(z, attn + "k_proj"), self.kv, attn + "k_norm.weight")
        v = self._linear(z, attn + "v_proj")
        a = _attention(self.n, self.heads, self.kv, self.dim, self.window, q, k, v, self.native)
        del q, k, v
        residual = _sum(self.hidden, self._linear(a, attn + "o_proj"))
        z = self._norm(residual, layer + "post_attention_layernorm.weight")
        gate = self._linear(z, mlp + "gate_proj")
        up = self._linear(z, mlp + "up_proj")
        for j, t in enumerate(gate):
            up[j] *= t / (1 + math.exp(-t)) if t > -100 else 0
        del gate
        self.hidden = _sum(residual, self._linear(up, mlp + "down_proj"))

    def inputs(self, key: str) -> array:
        """Return [N, K] FP32 projection inputs flattened by row, in layer order."""
        if key == "lm_head.weight":
            target = self.layers
        else:
            parts = key.split(".")
            require(len(parts) >= 4 and parts[:2] == ["model", "layers"] and
                    parts[2].isdigit() and int(parts[2]) < self.layers,
                    "CAL_KEY", f"invalid projection {key}")
            target = int(parts[2])
        require(target >= self.layer, "CAL_ORDER", "visit projection inputs in layer order")
        while self.layer < target:
            self.captured.clear()
            self.layer += 1
            if self.layer == self.layers:
                self.captured[key] = self._norm(self.hidden, "model.norm.weight")
            else:
                self._forward(self.layer)
            gc.collect()
        require(key in self.captured, "CAL_KEY", f"no projection input for {key}")
        return self.captured[key]

    def blocks(self, key: str, *, block_size=None):
        """Fetch an unshifted Gram stack using the selected Q4 block width."""
        if key == "model.embed_tokens.weight":
            return None
        width = self.tensors[key].shape[-1]
        if width % 32:
            return None
        if block_size is None:
            block_size = 32 if width % 256 else 256
        return gram_blocks(self.inputs(key), width, native=self.native, block_size=block_size)
