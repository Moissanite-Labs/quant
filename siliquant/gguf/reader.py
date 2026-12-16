"""Independent little-endian GGUF v3 parser and GGML dequantization oracle."""

from __future__ import annotations

from array import array
from collections.abc import Iterator
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
from typing import BinaryIO

# The reader deliberately has no import of the encoders or their layout tables.
_TAGS = ("UINT8", "INT8", "UINT16", "INT16", "UINT32", "INT32", "FLOAT32", "BOOL",
         "STRING", "ARRAY", "UINT64", "INT64", "FLOAT64")
_FORMAT = "BbHhIifB  Qqd"
_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K"}
_BLOCK = {"F32": (1, 4), "F16": (1, 2), "Q4_0": (32, 18), "Q8_0": (32, 34), "Q4_K": (256, 144)}


@dataclass(frozen=True)
class TensorInfo:
    shape: tuple[int, ...]
    kind: str
    offset: int  # absolute byte position
    nbytes: int


@dataclass(frozen=True)
class GGUF:
    path: Path
    metadata: dict[str, object]
    types: dict[str, str]  # scalar type or array element type
    tensors: dict[str, TensorInfo]

    def chunks(self, name: str, chunk_bytes: int = 1 << 20) -> Iterator[bytes]:
        """Stream the exact payload, excluding alignment padding."""
        if chunk_bytes <= 0:
            raise ValueError("chunk size must be positive")
        info = self.tensors[name]
        with self.path.open("rb") as stream:
            stream.seek(info.offset)
            left = info.nbytes
            while left:
                chunk = stream.read(min(left, chunk_bytes))
                if not chunk:
                    raise ValueError(f"truncated tensor {name}")
                yield chunk
                left -= len(chunk)

    def read(self, name: str) -> bytes:
        return b"".join(self.chunks(name))


class _Header:
    def __init__(self, stream: BinaryIO):
        self.stream = stream
        self.size = os.fstat(stream.fileno()).st_size
        magic, version, self.count, nkeys = self.unpack("4sIQQ")
        if magic != b"GGUF" or version != 3:
            raise ValueError("expected little-endian GGUF v3")
        # Bound Python object allocation even for a large or sparse input file.
        if self.count > 200_000 or nkeys > 100_000:
            raise ValueError("GGUF directory exceeds reader limits")
        self.metadata, self.types = {}, {}
        remaining = 4_000_000
        for _ in range(nkeys):
            key = self.string(65535)
            if not key or not key.isascii() or "\0" in key or key in self.metadata:
                raise ValueError("invalid or duplicate metadata key")
            tag, = self.unpack("I")
            if tag == 9:
                tag, n = self.unpack("IQ")
                remaining -= n
                if remaining < 0:
                    raise ValueError("too many GGUF array elements")
            else:
                n = None
            if tag >= len(_TAGS) or tag == 9:
                raise ValueError("invalid scalar or array element type")
            self.types[key] = _TAGS[tag]
            self.metadata[key] = self.scalar(tag) if n is None else [self.scalar(tag) for _ in range(n)]

        a = self.metadata.get("general.alignment", 32)
        if (self.types.get("general.alignment", "UINT32") != "UINT32" or type(a) is not int
                or not 8 <= a <= 65536 or a & (a - 1)):
            raise ValueError("invalid GGUF alignment")
        self.alignment = a

    def take(self, n: int) -> bytes:
        if self.stream.tell() + n > min(self.size, 128 << 20):
            raise ValueError("truncated GGUF header or directory larger than 128 MiB")
        data = self.stream.read(n)
        if len(data) != n:
            raise ValueError("short GGUF read")
        return data

    def unpack(self, fmt: str) -> tuple:
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))

    def string(self, limit: int = 128 << 20) -> str:
        n, = self.unpack("Q")
        if n > limit:
            raise ValueError("oversized GGUF string")
        return self.take(n).decode("utf-8")

    def scalar(self, tag: int):
        if tag == 8:
            return self.string()
        value, = self.unpack(_FORMAT[tag])
        if tag == 7:
            if value > 1:
                raise ValueError("invalid GGUF boolean")
            return bool(value)
        return value

    def directory(self) -> dict[str, TensorInfo]:
        entries = {}
        end = 0
        a = self.alignment
        for _ in range(self.count):
            name = self.string(63)
            rank, = self.unpack("I")
            if not name or "\0" in name or name in entries or not 1 <= rank <= 4:
                raise ValueError("invalid tensor name, duplicate or invalid rank")
            shape = self.unpack(f"{rank}Q")[::-1]
            tag, offset = self.unpack("IQ")
            if tag not in _NAMES or offset != end:
                raise ValueError(f"unsupported type or noncontiguous offset for {name}")
            kind = _NAMES[tag]
            block, width = _BLOCK[kind]
            count = math.prod(shape)
            if min(shape) == 0 or shape[-1] % block or count >= 2**63:
                raise ValueError(f"invalid tensor shape for {name}")
            nbytes = count // block * width
            entries[name] = (shape, kind, offset, nbytes)
            end = (offset + nbytes + a - 1) & -a

        start = (self.stream.tell() + a - 1) & -a
        if entries and start + end > self.size:
            raise ValueError("truncated GGUF tensor data")
        return {k: TensorInfo(shape, kind, start + off, size)
                for k, (shape, kind, off, size) in entries.items()}


def read_metadata(path: str | Path) -> tuple[dict[str, object], dict[str, str]]:
    """Read values and element types without requiring support for the tensor types."""
    with Path(path).open("rb") as stream:
        header = _Header(stream)
        return header.metadata, header.types


def read_gguf(path: str | Path) -> GGUF:
    """Validate the tensor directory without loading any payloads."""
    path = Path(path).absolute()
    with path.open("rb") as stream:
        header = _Header(stream)
        return GGUF(path, header.metadata, header.types, header.directory())


def dequantize(data: bytes, kind: str) -> array:
    """Decode whole blocks into flat, native-order float32 values."""
    if kind not in _BLOCK or len(data) % _BLOCK[kind][1]:
        raise ValueError(f"unsupported type or incomplete {kind} block")
    out = array("f")
    if kind in ("F32", "F16"):
        out.extend(x for x, in struct.iter_unpack("<f" if kind == "F32" else "<e", data))
    elif kind == "Q8_0":
        for d, *codes in struct.iter_unpack("<e32b", data):
            out.extend(d * x for x in codes)
    elif kind == "Q4_0":
        for d, codes in struct.iter_unpack("<e16s", data):
            for shift in (0, 4):
                out.extend(d * (((x >> shift) & 15) - 8) for x in codes)
    else:
        for d, dmin, s, codes in struct.iter_unpack("<ee12s128s", data):
            for g in range(8):
                if g < 4:
                    scale, minimum = s[g] & 63, s[g + 4] & 63
                else:
                    scale = (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4)
                    minimum = (s[g + 4] >> 4) | ((s[g] >> 6) << 4)
                start = (g // 2) * 32
                shift = (g % 2) * 4
                out.extend(d * scale * ((q >> shift) & 15) - dmin * minimum
                           for q in codes[start:start + 32])
    return out
