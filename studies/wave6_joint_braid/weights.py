"""Fixed SmolLM2-135M weight stream, including the tied embedding and all norms.

Both encoders share the same decoder. Each projection stores little-endian
binary16 scales in row order, then one byte per triple of radix-six digits.
Crossing scale boundaries inside a byte leaves no padding at row ends.
The embedding uses 48 consecutive records of 1024 rows each.
"""

from fractions import Fraction
from math import prod
from pathlib import Path

import numpy as np

_MAGIC = b"SQW6"
_BLOCK = 64
_EMBED = (49152, 576)
_LAYERS = 30
_LAYER = {
    "attn_norm": (576,),
    "ffn_norm": (576,),
    "attn_q": (576, 576),
    "attn_k": (192, 576),
    "attn_v": (192, 576),
    "attn_output": (576, 576),
    "ffn_gate": (1536, 576),
    "ffn_up": (1536, 576),
    "ffn_down": (576, 1536),
}
_LEVELS = np.array([-6, -3, -1, 1, 3, 6], np.float32)
_CUTS = (_LEVELS[:-1] + _LEVELS[1:]) / 2
_TRIPLES = _LEVELS[np.arange(216)[:, None] // [1, 6, 36] % 6]


def _mix():
    h = np.ones((1, 1), np.float32)
    while len(h) < _BLOCK:
        h = np.block([[h, h], [h, -h]])
    # The sign mask is part of the format. No seed or matrix sidecar.
    for i in range(_BLOCK):
        if (0x1d_36_e9_77_4b_28_a5_cf >> i) & 1:
            h[i] *= -1
    return h / 8


_ROTATION = _mix()


def _rotate(x, inverse=False):
    h = _ROTATION.T if inverse else _ROTATION
    return (x.reshape(-1, _BLOCK) @ h).reshape(x.shape)


def _size(shape):
    if len(shape) == 1:
        return 4 * prod(shape)
    if len(shape) != 2 or shape[1] % 192:
        raise ValueError("incomplete scale or digit group")
    return 2 * (prod(shape) // _BLOCK) + prod(shape) // 3


_PREFIX = len(_MAGIC) + _size(_EMBED) + _size((576,))
_STRIDE = sum(map(_size, _LAYER.values()))
NBYTES = _PREFIX + _LAYERS * _STRIDE
PARAMETERS = prod(_EMBED) + 576 + _LAYERS * sum(map(prod, _LAYER.values()))
BPW = Fraction(8 * NBYTES, PARAMETERS)


def _metric(inputs):
    """Trace-scaled ridge on the full input Gram in the coding basis."""
    x = _rotate(inputs.reshape(-1, inputs.shape[-1])).astype(np.float64)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("expected finite calibration rows")
    h = (x.T @ x) / len(x)
    ridge = 0.15 * np.trace(h) / len(h)
    if ridge <= 0:
        raise ValueError("zero activation energy")
    h.flat[::len(h) + 1] += ridge
    # U.T @ U = inv(H). The upper triangle propagates errors forward.
    u = np.linalg.cholesky(np.linalg.inv(h)).T
    return h, u.astype(np.float32)


def _fp16(x):
    return np.clip(x, 0, 65504).astype("<f2").astype(np.float32)


def _snap(x, scale):
    return np.searchsorted(_CUTS, x / np.maximum(scale, 2.0**-24), side="right").astype(np.uint8)


def _fit(x, diagonal=1):
    """Two least-squares scale updates with assignments fixed at each step."""
    blocks = x.reshape(len(x), -1, _BLOCK)
    scale = 0.32 * np.sqrt(np.mean(blocks * blocks, axis=-1, keepdims=True))
    for _ in range(2):
        q = _LEVELS[_snap(blocks, scale)]
        weighted = q * diagonal
        scale = np.sum(weighted * blocks, axis=-1, keepdims=True) / np.sum(
            weighted * q, axis=-1, keepdims=True
        )
    scale = _fp16(scale)
    return _snap(blocks, scale).reshape(x.shape), scale


def _feedback(x, scale, u):
    """Sequential Cholesky compensation, batching updates to distant columns."""
    work = x.T.copy()
    digits = np.empty_like(work, dtype=np.uint8)
    for start in range(0, len(work), _BLOCK):
        stop = start + _BLOCK
        step = scale[:, start // _BLOCK, 0]
        error = np.empty_like(work[start:stop])
        for i in range(start, stop):
            digits[i] = _snap(work[i], step)
            e = (work[i] - _LEVELS[digits[i]] * step) / u[i, i]
            error[i - start] = e
            work[i+1:stop] -= u[i, i+1:stop, None] * e
        work[stop:] -= u[start:stop, stop:].T @ error
    return digits.T.copy(), scale


def _loss(x, h, candidate):
    digits, scale = candidate
    decoded = _LEVELS[digits].reshape(len(x), -1, _BLOCK) * scale
    e = x.astype(np.float64) - decoded.reshape(x.shape)
    return np.einsum("ij,ij->i", e @ h, e)


def _encode(matrix, metric=None):
    """RTN or PC-WSC-W adapted to the six-level grid, with whole-row acceptance."""
    _size(matrix.shape)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("expected a finite weight matrix")
    x = _rotate(matrix)
    digits, scale = _fit(x)
    if metric is not None:
        h, u = metric
        best = _loss(x, h, (digits, scale))
        weighted = _fit(x, np.diag(h).astype(np.float32).reshape(1, -1, _BLOCK))
        # Preserve the RTN grid for feedback even if weighted rounding wins.
        for trial in (weighted, _feedback(x, scale.copy(), u), _feedback(x, weighted[1], u)):
            loss = _loss(x, h, trial)
            take = loss < best
            digits[take], scale[take], best[take] = trial[0][take], trial[1][take], loss[take]
    a, b, c = digits.reshape(-1, 3).T
    return scale.astype("<f2").tobytes() + (a + 6 * b + 36 * c).tobytes()


def _decode(data, shape):
    if len(data) != _size(shape):
        raise ValueError("wrong weight record size")
    if len(shape) == 1:
        values = np.frombuffer(data, "<f4")
        if not np.isfinite(values).all():
            raise ValueError("invalid norm")
        return values
    n = prod(shape) // _BLOCK
    scales = np.frombuffer(data, "<f2", n)
    codes = np.frombuffer(data, np.uint8, offset=2*n)
    if not np.isfinite(scales).all() or np.signbit(scales).any() or np.any(codes >= 216):
        raise ValueError("invalid weight record")
    blocks = _TRIPLES[codes].reshape(n, _BLOCK)
    blocks *= scales[:, None].astype(np.float32)
    return _rotate(blocks.reshape(shape), inverse=True)


def _norm_bytes(x):
    if x.shape != (576,) or not np.isfinite(x).all():
        raise ValueError("invalid RMSNorm vector")
    return x.astype("<f4").tobytes()


def build(model, calibration, forward, path, pc):
    """Write one complete local checkpoint. PC captures only one layer at a time."""
    if model.embedding.shape != _EMBED:
        raise ValueError("expected the tied SmolLM2-135M embedding")
    with Path(path).open("xb") as stream:
        stream.write(_MAGIC)
        for part in np.split(model.embedding, 48):
            stream.write(_encode(part))
        stream.write(_norm_bytes(model.final))
        count = 0

        def capture(i, pre, a, attn, z, hidden, weights):
            nonlocal count
            if i != count or any(weights[k].shape != shape for k, shape in _LAYER.items()):
                raise ValueError("unexpected layer order or shape")
            for name in ("attn_norm", "ffn_norm"):
                stream.write(_norm_bytes(weights[name]))
            groups = (
                (a, ("attn_q", "attn_k", "attn_v")),
                (attn, ("attn_output",)),
                (z, ("ffn_gate", "ffn_up")),
                (hidden, ("ffn_down",)),
            )
            for inputs, names in groups:
                metric = _metric(inputs) if pc else None
                for name in names:
                    stream.write(_encode(weights[name], metric))
            count += 1

        if pc:
            forward(model, calibration, capture=capture)
        else:
            for i in range(_LAYERS):
                capture(i, None, None, None, None, None, model.layer(i))
        if count != _LAYERS or stream.tell() != NBYTES:
            raise ArithmeticError("incomplete weight stream")


class Packed:
    """Stream the seven projections and two norms of each layer on demand."""

    bpw = BPW

    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as stream:
            if self.path.stat().st_size != NBYTES or stream.read(len(_MAGIC)) != _MAGIC:
                raise ValueError("invalid weight stream")
            self.embedding = np.empty(_EMBED, np.float32)
            for part in np.split(self.embedding, 48):
                part[:] = _decode(stream.read(_size(part.shape)), part.shape)
            self.final = _decode(stream.read(4 * 576), (576,))

    def layer(self, i):
        if not 0 <= i < _LAYERS:
            raise ValueError("layer out of range")
        with self.path.open("rb") as stream:
            stream.seek(_PREFIX + i * _STRIDE)
            return {name: _decode(stream.read(_size(shape)), shape) for name, shape in _LAYER.items()}
