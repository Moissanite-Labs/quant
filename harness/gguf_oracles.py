"""Single-threaded 4.5-bit references used by the GGUF distortion benchmark."""

from __future__ import annotations

from array import array
import ctypes as ct
from functools import cache
from pathlib import Path


@cache
def _library():
    lib = ct.CDLL(str(Path(__file__).resolve().parents[1] / "build" / "libgguf_oracles.so"))
    floats = ct.POINTER(ct.c_float)
    lib.sq_oracle_pack.argtypes = ct.c_uint, floats, ct.c_size_t, ct.POINTER(ct.c_ubyte)
    lib.sq_oracle_unpack.argtypes = ct.c_uint, ct.c_char_p, ct.c_size_t, floats
    lib.sq_oracle_pack.restype = lib.sq_oracle_unpack.restype = ct.c_int
    lib.sq_fp4x4.argtypes = (ct.c_uint32,)
    lib.sq_fp4x4.restype = ct.c_uint32
    return lib


def fp4_map(code: int) -> int:
    """Return the E4M3 byte corresponding to an E2M1 nibble, including –0."""
    if type(code) is not int or not 0 <= code <= 15:
        raise ValueError("expected one 4-bit pattern")
    return _library().sq_fp4x4(code) & 255


class Oracle:
    """Pack a flat row-major sequence and decode to native binary32."""

    def __init__(self, kind: str):
        self.kind = ("SQ4_E8Y", "PRQ", "E2M1").index(kind)
        self.lib = _library()

    def pack(self, values: array) -> bytes:
        if not isinstance(values, array) or values.typecode != "f":
            values = array("f", values)
        src = (ct.c_float * len(values)).from_buffer(values)
        dst = (ct.c_ubyte * (len(values) * 9 // 16))()
        if self.lib.sq_oracle_pack(self.kind, src, len(values), dst):
            raise ValueError("expected complete groups of finite weights with representable scales")
        return bytes(dst)

    def unpack(self, data: bytes) -> array:
        if not isinstance(data, bytes):
            raise TypeError("expected bytes")
        result = array("f", [0]) * (len(data) * 16 // 9)
        dst = (ct.c_float * len(result)).from_buffer(result)
        if self.lib.sq_oracle_unpack(self.kind, data, len(data), dst):
            raise ValueError("invalid block size, scale or lattice parity")
        return result
