"""Sealed CPU KV records for the 3 x 64 SmolLM2 layout."""

import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np


METHODS = ("kivi", "centered_kivi", "hadamard", "gt_fwht", "thorp1", "thorp2",
           "balanced1", "balanced2")
_MIX = {"hadamard": 0, "gt_fwht": 1, "thorp1": 2, "thorp2": 3,
        "balanced1": 2, "balanced2": 3}
_RECORD = 1200
_STRIDE = 1212
BPE = 8 * _STRIDE / (64 * 64)


def _header(method, bias, rms):
    header = bytearray([METHODS.index(method)])
    if method != "kivi":
        for data, shape in ((bias, (3, 64)), (rms, (3,))):
            x = np.asarray(data)
            if x.shape != shape or not (np.abs(x) <= 65504).all():
                raise ValueError("invalid calibration data")
            header.extend(x.astype("<f2").tobytes())
            if not method.startswith("balanced"):
                break
    return np.frombuffer(header, dtype=np.uint8)


def _params(tail, phase, length):
    # Require one canonical header per prompt, including the method byte.
    code = int(tail[0, 0])
    if code >= len(METHODS) or (tail != tail[0]).any():
        raise ValueError("invalid KV method or inconsistent prompt headers")
    method = METHODS[code]
    balanced = method.startswith("balanced")
    size = 1 + (384 if code else 0) + (6 if balanced else 0)
    if tail.shape[1] < size or tail[:, size:].any():
        raise ValueError("insufficient sealed space or nonzero padding")
    if method == "kivi":
        return method, None, None
    params = tail[0, 1:size].view("<f2").astype(np.float32)
    if not np.isfinite(params).all():
        raise ValueError("nonfinite calibration")
    bias = params[:192].reshape(3, 64)
    rms = params[192:].reshape(3, 1) if balanced else None
    if balanced and (rms <= 0).any():
        raise ValueError("each head needs a positive FP16 RMS")
    cos, sin = (np.asarray(p, np.float32)[:length] for p in phase)
    if any(p.shape != (length, 32) or not (np.abs(p) <= 1).all() for p in (cos, sin)):
        raise ValueError("expected split-half RoPE phases")
    c, s = cos[:, None, :], sin[:, None, :]
    a, b = bias[:, :32], bias[:, 32:]
    offset = np.concatenate((a*c - b*s, b*c + a*s), axis=-1)
    return method, offset.reshape(-1, 64, 3, 64)[:, 1:], rms


class Codec:
    """Build the independent C11 kernel into a private working directory."""

    def __init__(self, directory):
        # A new pathname avoids clobbering an earlier dlopen in the same workspace.
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            path = Path(tmp).resolve() / "gt_thorp192.so"
            subprocess.run(["cc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-ffp-contract=off", "-fPIC", "-shared",
                            str(Path(__file__).with_name("gt_thorp192.c")), "-lm",
                            "-o", str(path)], check=True)
            self.lib = ct.CDLL(str(path))
        ptr = ct.c_void_p
        for fn in (self.lib.braid_encode, self.lib.braid_decode):
            fn.argtypes = [ptr, ptr, ct.c_size_t, ct.c_int]
        for fn in (self.lib.braid_f32, self.lib.braid_f64):
            fn.argtypes = [ptr, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int]

    def transform(self, x, method, inverse=False, *, anchors=False):
        """Apply the transform in place to contiguous rows of 192 coordinates."""
        if (x.ndim != 2 or x.shape[1] != 192 or not x.flags.c_contiguous
                or not x.flags.writeable or not x.flags.aligned
                or x.dtype not in (np.float32, np.float64) or method not in _MIX):
            raise ValueError("expected aligned writable rows and a known mix")
        fn = self.lib.braid_f32 if x.dtype == np.float32 else self.lib.braid_f64
        if fn(x.ctypes.data, len(x), _MIX[method], inverse, anchors):
            raise ValueError("invalid transform arguments")

    def pack(self, k, v, phase, bias, rms, method):
        """Seal a [batch,3,length,64] past prefix. K is already rotated."""
        batch, heads, length, dim = k.shape
        blocks, rem = divmod(length, 64)
        if (k.shape != v.shape or not batch or not blocks or rem or heads != 3
                or dim != 64 or k.dtype != np.float32 or v.dtype != np.float32):
            raise ValueError("expected complete FP32 KV blocks")
        wire = np.zeros((batch, 2, 3 * blocks * _STRIDE), dtype=np.uint8)
        tail = wire[:, 0, 3 * blocks * _RECORD:]
        header = _header(method, bias, rms)
        if len(header) > tail.shape[1]:
            raise ValueError("too few sealed blocks to carry the calibration data")
        tail[:, :len(header)] = header
        _, offset, scales = _params(tail, phase, length)
        for plane, data in enumerate((k, v)):
            x = data.transpose(0, 2, 1, 3).copy().reshape(batch, blocks, 64, 3, 64)
            if not plane and offset is not None:
                x[:, :, 1:] -= offset
                if scales is not None:
                    x[:, :, 1:] /= scales
            if method in _MIX:
                self.transform(x.reshape(-1, 192), method, anchors=True)
            channel = not plane and method.endswith("kivi")
            for rows, buf in zip(x, wire[:, plane]):
                if self.lib.braid_encode(rows.ctypes.data, buf.ctypes.data, blocks, channel):
                    raise ValueError("invalid KV input")
        if wire.nbytes * 8 != BPE * (k.size + v.size):
            raise RuntimeError("KV budget mismatch")
        return wire

    def unpack(self, wire, phase):
        """Read K and V using only sealed bytes and the model's RoPE phases."""
        batch, planes, size = wire.shape
        blocks, rem = divmod(size, 3 * _STRIDE)
        if (not batch or planes != 2 or not blocks or rem or wire.dtype != np.uint8
                or not wire.flags.c_contiguous or wire[:, 1, 3*blocks*_RECORD:].any()):
            raise ValueError("invalid KV stream")
        method, offset, scales = _params(wire[:, 0, 3*blocks*_RECORD:], phase, blocks*64)
        decoded = []
        for plane in range(2):
            x = np.empty((batch, blocks, 64, 3, 64), dtype=np.float32)
            channel = not plane and method.endswith("kivi")
            for buf, rows in zip(wire[:, plane], x):
                if self.lib.braid_decode(buf.ctypes.data, rows.ctypes.data, blocks, channel):
                    raise ValueError("invalid KV record")
            if method in _MIX:
                self.transform(x.reshape(-1, 192), method, inverse=True, anchors=True)
            if not plane and offset is not None:
                if scales is not None:
                    x[:, :, 1:] *= scales
                x[:, :, 1:] += offset
            decoded.append(x.reshape(batch, blocks*64, 3, 64).transpose(0, 2, 1, 3))
        return tuple(decoded)

    def roundtrip(self, k, v, phase, bias, rms, method):
        return self.unpack(self.pack(k, v, phase, bias, rms, method), phase)

    def benchmark(self):
        """Max absolute basis residuals and FP32 read + write GB/s."""
        results = {}
        x = np.random.default_rng(71).standard_normal((4096, 192), dtype=np.float32)
        for method in ("hadamard", "gt_fwht", "thorp1", "thorp2"):
            stats = results[method] = {}
            for dtype, tol in ((np.float32, 1e-6), (np.float64, 1e-14)):
                eye = np.eye(192, dtype=dtype)
                u = eye.copy()
                self.transform(u, method)
                # Accumulate the Gram in double to isolate transform error.
                z = u.astype(np.float64)
                gram = float(np.max(np.abs(z @ z.T - eye)))
                self.transform(u, method, inverse=True)
                err = float(np.max(np.abs(u - eye)))
                stats[np.dtype(dtype).name] = dict(gram=gram, roundtrip=err,
                                                   coherence=float(np.max(np.abs(z))))
                if not max(gram, err) < tol:
                    raise ArithmeticError("orthogonality check failed")
            samples = []
            for _ in range(9):
                start = time.perf_counter_ns()
                self.transform(x, method)
                samples.append((time.perf_counter_ns() - start) / len(x))
                self.transform(x, method, inverse=True)
            ns = float(np.median(samples))
            stats.update(ns_per_token=ns, GB_s=2*192*4/ns)
        return results
