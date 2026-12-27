"""Minimal zero-dependency mmap safetensors reader (BF16/FP16/FP32/I8/U8).

Pure Python 3 stdlib + NumPy (when loading tensors). Safe under python3 -I -B,
-I -O -B, and -I -B -W error. No bare assert statements and no host paths.
"""

from __future__ import annotations

import json
import mmap
from pathlib import Path
import struct
from typing import Any

import numpy as np


_DTYPE_MAP: dict[str, tuple[np.dtype[Any], int]] = {
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "I8": (np.dtype("<i1"), 1),
    "U8": (np.dtype("<u1"), 1),
    "I32": (np.dtype("<i4"), 4),
    "I64": (np.dtype("<i8"), 8),
}


def bf16_u16_to_fp32(u16: np.ndarray) -> np.ndarray:
    """Convert little-endian uint16 BF16 storage exactly to IEEE-754 float32."""
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def fp32_to_bf16_u16_rne(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> BF16 uint16 (IEEE-754 compliant)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Handle NaN by preserving quiet NaN; RNE bias = 0x7FFF + ((u32 >> 16) & 1)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    out = (rounded >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        out = np.where(is_nan, np.uint16(0x7FC0), out)
    return out


def fp32_round_bf16(arr: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 precision and return as float32."""
    return bf16_u16_to_fp32(fp32_to_bf16_u16_rne(arr))


class SafeTensorsFile:
    """Read-only memory-mapped single .safetensors shard."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fp = self.path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self._mm) < 8:
            self.close()
            raise ValueError(f"Truncated safetensors file: {self.path.name}")
        hdr_len = struct.unpack("<Q", self._mm[:8])[0]
        if 8 + hdr_len > len(self._mm):
            self.close()
            raise ValueError(f"Invalid safetensors header length: {hdr_len}")
        self._data_offset = 8 + hdr_len
        raw_hdr = self._mm[8 : 8 + hdr_len].decode("utf-8")
        hdr = json.loads(raw_hdr)
        self.metadata: dict[str, Any] = hdr.pop("__metadata__", {})
        self.tensors: dict[str, dict[str, Any]] = hdr

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None  # type: ignore[assignment]

    def __enter__(self) -> SafeTensorsFile:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def keys(self) -> list[str]:
        return list(self.tensors.keys())

    def tensor_info(self, name: str) -> dict[str, Any]:
        if name not in self.tensors:
            raise KeyError(f"Tensor {name!r} not in {self.path.name}")
        return self.tensors[name]

    def get_fp32(self, name: str, row_slice: slice | None = None) -> np.ndarray:
        """Load tensor (or optional leading-axis row slice) as contiguous float32."""
        info = self.tensor_info(name)
        dtype_str = info["dtype"]
        shape = list(info["shape"])
        start, end = info["data_offsets"]
        if dtype_str not in _DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name}")
        np_dt, elem_bytes = _DTYPE_MAP[dtype_str]

        total_elems = 1
        for d in shape:
            if int(d) < 0:
                raise ValueError(f"Negative dimension in shape {shape} for {name}")
            total_elems *= int(d)
        expected_bytes = total_elems * elem_bytes
        if start < 0 or end < start or (end - start) != expected_bytes:
            raise ValueError(f"Corrupt data_offsets [{start}, {end}) vs shape {shape} for {name}")
        tensor_abs_start = self._data_offset + start
        tensor_abs_end = self._data_offset + end
        if tensor_abs_end > len(self._mm):
            raise ValueError(f"Tensor {name} extends past EOF ({tensor_abs_end} > {len(self._mm)})")

        if row_slice is not None and len(shape) >= 1:
            if row_slice.step not in (None, 1):
                raise ValueError("row_slice step must be 1")
            r0_raw = 0 if row_slice.start is None else int(row_slice.start)
            r1_raw = int(shape[0]) if row_slice.stop is None else int(row_slice.stop)
            if r0_raw < 0 or r1_raw < r0_raw or r1_raw > int(shape[0]):
                raise ValueError(f"row_slice [{r0_raw}:{r1_raw}] out of bounds for axis 0 len {shape[0]}")
            row_elems = 1
            for d in shape[1:]:
                row_elems *= int(d)
            byte_start = tensor_abs_start + r0_raw * row_elems * elem_bytes
            byte_end = tensor_abs_start + r1_raw * row_elems * elem_bytes
            if byte_end > tensor_abs_end:
                raise ValueError(f"row_slice byte_end {byte_end} exceeds tensor end {tensor_abs_end}")
            sub_shape = [r1_raw - r0_raw] + shape[1:]
            buf = self._mm[byte_start:byte_end]
            arr = np.frombuffer(buf, dtype=np_dt).reshape(sub_shape)
        else:
            buf = self._mm[tensor_abs_start:tensor_abs_end]
            arr = np.frombuffer(buf, dtype=np_dt).reshape(shape)

        if dtype_str == "BF16":
            return bf16_u16_to_fp32(arr)
        return np.array(arr, dtype=np.float32, copy=True)


class ShardedSafeTensors:
    """Unified read-only loader for a HuggingFace snapshot directory."""

    def __init__(self, snapshot_dir: str | Path) -> None:
        self.root = Path(snapshot_dir)
        index_path = self.root / "model.safetensors.index.json"
        single_path = self.root / "model.safetensors"
        self._weight_map: dict[str, str] = {}
        if index_path.is_file():
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            self._weight_map = dict(idx["weight_map"])
        elif single_path.is_file():
            with SafeTensorsFile(single_path) as sf:
                for k in sf.keys():
                    self._weight_map[k] = "model.safetensors"
        else:
            raise FileNotFoundError(
                f"No model.safetensors[.index.json] found in {self.root}"
            )
        self._open_files: dict[str, SafeTensorsFile] = {}

    def close(self) -> None:
        for sf in self._open_files.values():
            sf.close()
        self._open_files.clear()

    def __enter__(self) -> ShardedSafeTensors:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def keys(self) -> list[str]:
        return list(self._weight_map.keys())

    def has_shard(self, tensor_name: str) -> bool:
        fname = self._weight_map.get(tensor_name)
        if fname is None:
            return False
        return (self.root / fname).is_file()

    def _get_file(self, tensor_name: str) -> SafeTensorsFile:
        fname = self._weight_map.get(tensor_name)
        if fname is None:
            raise KeyError(f"Tensor {tensor_name!r} not in weight_map")
        if fname not in self._open_files:
            fpath = self.root / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing shard {fname} for {tensor_name}")
            self._open_files[fname] = SafeTensorsFile(fpath)
        return self._open_files[fname]

    def tensor_info(self, tensor_name: str) -> dict[str, Any]:
        return self._get_file(tensor_name).tensor_info(tensor_name)

    def get_fp32(self, tensor_name: str, row_slice: slice | None = None) -> np.ndarray:
        return self._get_file(tensor_name).get_fp32(tensor_name, row_slice=row_slice)
