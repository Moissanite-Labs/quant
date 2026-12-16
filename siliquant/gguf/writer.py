"""Streaming little-endian GGUF v3 writer and reference scalar block encoders."""

from __future__ import annotations

from array import array
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import islice
import math
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile
from typing import BinaryIO

from ..codecs._validation import require

# GGML type, values per block, bytes per block.
_LAYOUT = {
    "F32": (0, 1, 4), "F16": (1, 1, 2), "Q4_0": (2, 32, 18),
    "Q8_0": (8, 32, 34), "Q4_K": (12, 256, 144),
}
_FIELDS = {
    "UINT8": (0, "B"), "INT8": (1, "b"), "UINT16": (2, "H"), "INT16": (3, "h"),
    "UINT32": (4, "I"), "INT32": (5, "i"), "FLOAT32": (6, "f"), "BOOL": (7, "?"),
    "STRING": (8, ""), "UINT64": (10, "Q"), "INT64": (11, "q"), "FLOAT64": (12, "d"),
}


@dataclass(frozen=True)
class Tensor:
    """Shape is in normal row-major order. Only the descriptor reverses it."""

    name: str
    shape: tuple[int, ...]
    kind: str
    data: bytes | Iterable[bytes]


@dataclass(frozen=True)
class Value:
    """Explicit GGUF scalar or array element type, e.g. Value("UINT16", [2, 3])."""

    kind: str
    value: object


def _typed(value: object) -> Value:
    if isinstance(value, Value):
        return value
    items = value if isinstance(value, (list, tuple)) else [value]
    require(bool(items), "GGUF_ARRAY", "empty arrays need an explicit element type")
    kind = {str: "STRING", bool: "BOOL", float: "FLOAT32", int: "UINT32"}.get(type(items[0]))
    require(kind is not None, "GGUF_TYPE", "expected a scalar or flat array")
    if kind == "UINT32" and all(type(x) is int for x in items) and min(items) < 0:
        kind = "INT32"
    return Value(kind, value)


def _string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_field(stream: BinaryIO, key: str, field: Value) -> None:
    require(isinstance(key, str) and 0 < len(key) <= 65535 and key.isascii() and "\0" not in key,
            "GGUF_KEY", "invalid metadata key")
    require(field.kind in _FIELDS, "GGUF_TYPE", f"unknown metadata type for {key}")
    tag, fmt = _FIELDS[field.kind]
    stream.write(_string(key))
    if isinstance(field.value, (list, tuple)):
        items = field.value
        stream.write(struct.pack("<IIQ", 9, tag, len(items)))
    else:
        items = (field.value,)
        stream.write(struct.pack("<I", tag))
    expected = {"": str, "?": bool, "f": float, "d": float}.get(fmt, int)
    for item in items:
        require(type(item) is expected, "GGUF_TYPE", f"{key} requires {field.kind} values")
        try:
            stream.write(struct.pack("<" + fmt, item) if fmt else _string(item))
        except (struct.error, OverflowError) as exc:
            raise ValueError(f"{key} exceeds {field.kind}") from exc


def _write(stream: BinaryIO, tensors: list[Tensor], fields: dict[str, Value]) -> None:
    if any(t.kind.startswith("Q") for t in tensors):
        fields.setdefault("general.quantization_version", Value("UINT32", 2))
    align = fields.get("general.alignment", Value("UINT32", 32))
    a = align.value
    require(align.kind == "UINT32" and type(a) is int and 8 <= a <= 65536 and not a & (a - 1),
            "GGUF_ALIGNMENT", "expected a power-of-two UINT32 alignment from 8 to 65536")
    stream.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields)))
    for key, field in fields.items():
        _write_field(stream, key, field)

    sizes = {}
    offset = 0
    for t in tensors:
        require(t.name and "\0" not in t.name and len(t.name.encode()) < 64 and t.name not in sizes,
                "GGUF_NAME", f"invalid or duplicate tensor name {t.name!r}")
        require(t.kind in _LAYOUT, "GGUF_TYPE", f"unsupported tensor type {t.kind}")
        tag, block, width = _LAYOUT[t.kind]
        rank = len(t.shape)
        require(1 <= rank <= 4 and all(type(x) is int and x > 0 for x in t.shape)
                and t.shape[-1] % block == 0 and math.prod(t.shape) < 2**63,
                "GGUF_SHAPE", f"invalid {t.kind} shape for {t.name}")
        size = math.prod(t.shape) // block * width
        require(offset + size < 2**63, "GGUF_SIZE", "tensor data exceeds signed offset range")
        stream.write(_string(t.name))
        stream.write(struct.pack(f"<I{rank}QIQ", rank, *reversed(t.shape), tag, offset))
        sizes[t.name] = size
        offset += size + (-size % a)

    stream.write(bytes(-stream.tell() % a))
    for t in tensors:
        remaining = sizes[t.name]
        chunks = (t.data,) if isinstance(t.data, (bytes, bytearray, memoryview)) else t.data
        for chunk in chunks:
            data = memoryview(chunk).cast("B")
            remaining -= len(data)
            require(remaining >= 0, "GGUF_SIZE", f"too much data for {t.name}")
            stream.write(data)
        require(remaining == 0, "GGUF_SIZE", f"missing data for {t.name}")
        stream.write(bytes(-sizes[t.name] % a))


def write_gguf(path: str | Path, tensors: Iterable[Tensor], metadata: Mapping[str, object]) -> None:
    """Write descriptors, then consume each payload once. Publish only a complete file."""
    target = Path(path)
    stream = NamedTemporaryFile(dir=target.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            _write(stream, list(tensors), {k: _typed(v) for k, v in metadata.items()})
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def pack(values: Iterable[float], kind: str) -> bytes:
    """Pack a flat chunk of F32, F16, Q4_0 or Q8_0. Match GGML's float32 intermediates."""
    require(kind in ("F32", "F16", "Q4_0", "Q8_0"), "GGUF_TYPE", f"cannot pack {kind}")
    xs = array("f", values)
    require(all(map(math.isfinite, xs)), "GGUF_FINITE", "expected finite FP32 inputs")
    if kind == "F32":
        if sys.byteorder != "little":
            xs.byteswap()
        return xs.tobytes()
    if kind == "F16":
        return struct.pack(f"<{len(xs)}e", *xs)
    require(len(xs) % 32 == 0, "GGUF_SHAPE", "expected whole 32-weight blocks")
    out = bytearray()
    it = iter(xs)
    while block := list(islice(it, 32)):
        peak = max(block, key=abs) or 0.0
        d = _f32(peak / -8 if kind == "Q4_0" else abs(peak) / 127)
        out.extend(struct.pack("<e", d))
        if 0 < abs(d) <= 2**-128:
            # FP32 reciprocal overflows. The stored half is already signed zero.
            out.extend(bytes(16 if kind == "Q4_0" else 32))
            continue
        inv = _f32(1 / d) if d else 0.0
        scaled = [_f32(x * inv) for x in block]
        if kind == "Q4_0":
            codes = [min(15, int(_f32(y + 8.5))) for y in scaled]
            out.extend(lo | hi << 4 for lo, hi in zip(codes[:16], codes[16:]))
        else:
            # C roundf breaks ties away from zero.
            out.extend(int(y + math.copysign(0.5, y)) & 255 for y in scaled)
    return bytes(out)
