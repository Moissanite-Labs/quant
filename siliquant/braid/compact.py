"""Separate sub-four-bit control. A fixed SmolLM2 layout, not a GGUF type."""

import math
import struct

import numpy as np

from siliquant.gguf import read_gguf
from .model import Checkpoint, LAYERS, decode_q4, split_pairs

_HEADER = struct.Struct("<4sIII")
_METADATA = ("config.json", "tokenizer.json", "tokenizer_config.json")
_EMBED = (49152, 576)
# Wire order is fixed by the magic. Q/K use the same row order as GGUF.
_LAYER = (
    ("attn_norm", "f32", (576,)),
    ("attn_q", "Q4_0", (576, 576)),
    ("attn_k", "Q4_0", (192, 576)),
    ("attn_v", "Q4_0", (192, 576)),
    ("attn_output", "Q3", (576, 576)),
    ("ffn_norm", "f32", (576,)),
    ("ffn_gate", "Q3", (1536, 576)),
    ("ffn_up", "Q3", (1536, 576)),
    ("ffn_down", "Q4_K", (576, 1536)),
)


def _size(kind, shape):
    return {"Q3": 14, "Q4_0": 18, "Q4_K": 18, "f32": 128}[kind] * math.prod(shape) // 32


def pack_compact(hf, pc1, output, codec):
    """Fit Q3 directly on the source, retaining calibrated Q/K/V and down payloads."""
    source, mixed = Checkpoint(hf), read_gguf(pc1)
    metadata = [(hf / key).read_bytes() for key in _METADATA]
    with output.open("wb") as f:
        f.write(_HEADER.pack(b"SQB1", *map(len, metadata)))
        for data in metadata:
            f.write(data)
        f.write(codec.pack(source.embedding))
        f.write(mixed.read("output_norm.weight"))
        for i in range(LAYERS):
            weights = source.layer(i)
            for name, kind, shape in _LAYER:
                key = f"blk.{i}.{name}.weight"
                t = mixed.tensors[key]
                if t.shape != shape or (kind != "Q3" and t.kind != kind.upper()):
                    raise ValueError(f"unexpected PC tensor {key}")
                f.write(codec.pack(weights[name]) if kind == "Q3" else mixed.read(key))


class Compact:
    """Decode a packed checkpoint without consulting either source model."""

    def __init__(self, path, codec):
        self.path, self.codec = path, codec
        self.stride = sum(_size(kind, shape) for _, kind, shape in _LAYER)
        with path.open("rb") as f:
            header = f.read(_HEADER.size)
            if len(header) != _HEADER.size:
                raise ValueError("short compact header")
            magic, *lengths = _HEADER.unpack(header)
            offset = _HEADER.size + sum(lengths)
            self.start = offset + _size("Q3", _EMBED) + 4*576
            if (magic != b"SQB1" or min(lengths) == 0 or
                    self.start + LAYERS*self.stride != path.stat().st_size):
                raise ValueError("invalid compact checkpoint")
            f.seek(offset)
            self.embedding = codec.unpack(f.read(_size("Q3", _EMBED)), _EMBED)
            self.final = np.frombuffer(f.read(4*576), "<f4")

    def layer(self, i, verify=False):
        if not 0 <= i < LAYERS:
            raise ValueError("invalid layer")
        weights = {}
        with self.path.open("rb") as f:
            f.seek(self.start + i*self.stride)
            for name, kind, shape in _LAYER:
                data = f.read(_size(kind, shape))
                if kind == "Q3":
                    w = self.codec.unpack(data, shape)
                elif kind == "f32":
                    w = np.frombuffer(data, "<f4")
                else:
                    w = decode_q4(kind, data, shape, verify)
                weights[name] = split_pairs(w) if name in ("attn_q", "attn_k") else w
        return weights
