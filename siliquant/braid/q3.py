"""Signed groupwise three-bit weights with 16 scale bits per 32 entries."""

import ctypes as ct
import operator
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def _blocks(shape):
    rows, width = map(operator.index, shape)
    if rows < 1 or width < 1 or width % 32:
        raise ValueError("expected a nonempty matrix with full 32-weight groups")
    return rows * width // 32


class Q3:
    def __init__(self, directory):
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            path = Path(tmp).resolve() / "q3.so"
            subprocess.run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                            "-ffp-contract=off", "-fPIC", "-shared",
                            str(Path(__file__).with_suffix(".c")), "-lm", "-o", str(path)],
                           check=True)
            self.lib = ct.CDLL(str(path))
        for fn in (self.lib.braid_pack3, self.lib.braid_unpack3):
            fn.argtypes = [ct.c_size_t, ct.c_void_p, ct.c_void_p]

    def pack(self, x):
        blocks = _blocks(x.shape)
        if x.dtype != np.float32:
            raise ValueError("expected FP32 weights")
        x = np.require(x, requirements=["C", "A"])
        data = np.empty(blocks * 14, dtype=np.uint8)
        if self.lib.braid_pack3(blocks, x.ctypes.data, data.ctypes.data):
            raise ValueError("invalid Q3 weights")
        return data.tobytes()

    def unpack(self, data, shape):
        blocks = _blocks(shape)
        src = np.frombuffer(data, dtype=np.uint8)
        if src.size != blocks * 14:
            raise ValueError("invalid Q3 payload length")
        x = np.empty(shape, dtype=np.float32)
        if self.lib.braid_unpack3(blocks, src.ctypes.data, x.ctypes.data):
            raise ValueError("invalid Q3 scale")
        return x
