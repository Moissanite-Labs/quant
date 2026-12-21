# SPDX-License-Identifier: Apache-2.0
"""Packed SQ4_E8Y-PCWSC-v2 inference. Also usable as a standalone checkpoint module."""

from __future__ import annotations

import ctypes
import functools
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

_H8_BASE = torch.tensor(
    [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, -1, 1, -1, 1, -1, 1, -1],
        [1, 1, -1, -1, 1, 1, -1, -1],
        [1, -1, -1, 1, 1, -1, -1, 1],
        [1, 1, 1, 1, -1, -1, -1, -1],
        [1, -1, 1, -1, -1, 1, -1, 1],
        [1, 1, -1, -1, -1, -1, 1, 1],
        [1, -1, -1, 1, -1, 1, 1, -1],
    ],
    dtype=torch.float32,
) / math.sqrt(8.0)


def apply_h8_right(mat: torch.Tensor) -> torch.Tensor:
    m, k = mat.shape
    h8 = _H8_BASE.to(device=mat.device, dtype=mat.dtype)
    return torch.matmul(mat.view(m, k // 8, 8), h8).reshape(m, k)


def unpack_sq4_e8y(
    packed_u8: torch.Tensor, col_inv_scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, int]:
    """Unpack [M, n_sb, 144] uint8 SQ4_E8Y tensor and invert exact (W D_a) H_8 preconditioning."""
    _validate(packed_u8, col_inv_scale)
    m, n_sb, _ = packed_u8.shape
    arr = packed_u8.contiguous().cpu().numpy()
    d_super = arr[:, :, 0:4].copy().view("<f4").reshape(m, n_sb)
    sc_sub = arr[:, :, 4:12].astype(np.float32)
    cosets_u32 = arr[:, :, 12:16].copy().view("<u4").reshape(m, n_sb)
    qs = arr[:, :, 16:144]

    n_all = np.empty((m, n_sb, 256), dtype=np.uint8)
    n_all[:, :, 0::2] = qs & 0x0F
    n_all[:, :, 1::2] = (qs >> 4) & 0x0F
    n_e8 = n_all.reshape(m, n_sb, 32, 8)
    parity_violations = int((n_e8.sum(axis=-1) & 1).sum())

    bits = ((cosets_u32[:, :, None] >> np.arange(32, dtype=np.uint32)[None, None, :]) & 1).astype(
        np.float32
    )
    scale_sub = d_super[:, :, None] * sc_sub / 255.0
    step_scale = np.maximum(scale_sub / 15.5, 1e-12)
    ss_e8 = np.repeat(step_scale, 4, axis=2)[:, :, :, None]
    z = 2.0 * n_e8.astype(np.float32) + bits[:, :, :, None] - 16.0
    w_rot = np.where(np.repeat(sc_sub == 0, 4, axis=2)[:, :, :, None], 0.0, z * ss_e8).reshape(
        m, n_sb * 256
    )

    w_t = apply_h8_right(torch.from_numpy(w_rot))
    w_t = w_t * col_inv_scale.cpu().float().unsqueeze(0)
    return w_t.to(dtype), parity_violations


def _validate(packed: torch.Tensor, inv: torch.Tensor) -> None:
    if (
        packed.dtype != torch.uint8
        or packed.ndim != 3
        or packed.shape[2] != 144
        or not packed.shape[0]
        or not packed.shape[1]
    ):
        raise ValueError("Expected non-empty uint8 [M, K/256, 144] SQ4_E8Y weights")
    if inv.shape != (packed.shape[1] * 256,) or not inv.is_floating_point():
        raise ValueError("Expected K floating point inverse scales")


def _violations(packed: torch.Tensor) -> int:
    # Only bit 0 of each nibble contributes to the sum modulo 2.
    count = 0
    for rows in packed.split(128):
        raw = rows.cpu().numpy()
        if not np.isfinite(raw[..., :4].copy().view("<f4")).all():
            raise ValueError("Non-finite superblock scale")
        payload = raw[..., 16:].reshape(-1, 4)
        folded = np.bitwise_xor.reduce(payload, axis=1)
        count += int(np.count_nonzero((folded ^ (folded >> 4)) & 1))
    return count


def transform_activations(x: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """Right multiply by D_a^-1 first, then H8 in Sylvester order."""
    y = x.float() * inv.float()
    for stride in (1, 2, 4):
        a, b = y.reshape(-1, 2, stride).unbind(1)
        y = torch.stack((a + b, a - b), 1)
    return y.reshape_as(x) * (1.0 / math.sqrt(8.0))


def _torch_linear(x: torch.Tensor, packed: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """Portable fallback. Decode bounded row tiles in the rotated basis."""
    xt = transform_activations(x, inv)
    shifts = torch.arange(32, device=x.device, dtype=torch.int32)
    outputs = []
    for p in packed.split(128):
        # Clone the headers to allow unaligned byte offsets in sliced tensors.
        d = p[..., :4].clone(memory_format=torch.contiguous_format).view(torch.float32)
        sub = p[..., 4:12].float()
        step = ((d * sub / 255.0) / 15.5).clamp_min(1e-12).masked_fill_(sub == 0, 0)
        mask = p[..., 12:16].clone(memory_format=torch.contiguous_format).view(torch.int32)
        bits = ((mask >> shifts) & 1).unsqueeze(-1)
        qs = p[..., 16:]
        n = torch.stack((qs & 15, qs >> 4), -1).reshape(*p.shape[:2], 32, 8)
        z = 2.0 * n.float() + bits - 16.0
        q = z.reshape(*p.shape[:2], 8, 32) * step.unsqueeze(-1)
        outputs.append(F.linear(xt, q.flatten(1)))
    return torch.cat(outputs, dim=-1)


def _reference_linear(x, packed, inv, bias):
    # Compatibility with checkpoints whose weights were rounded *before* GEMM.
    outputs = []
    for i, p in enumerate(packed.split(128)):
        weight, _ = unpack_sq4_e8y(p, inv, x.dtype)
        b = None if bias is None else bias[i * 128 : i * 128 + len(p)].to(x.dtype)
        outputs.append(F.linear(x, weight.to(x.device), b))
    return torch.cat(outputs, dim=-1)


@functools.lru_cache(maxsize=1)
def _native():
    path = Path(__file__).with_name("libsq4e8y.so")
    if not path.is_file():
        return None
    lib = ctypes.CDLL(str(path.resolve()))
    lib.sq4_e8y_linear.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_size_t] * 3 + [ctypes.c_int] * 2
    lib.sq4_e8y_linear.restype = ctypes.c_int
    lib.sq4_e8y_isa.argtypes = []
    lib.sq4_e8y_isa.restype = ctypes.c_int
    return lib


def _cpu_linear(lib, x, packed, inv, isa, threads):
    out = x.new_empty((len(x), len(packed)))
    scratch = torch.empty_like(x)
    status = lib.sq4_e8y_linear(
        packed.data_ptr(),
        inv.data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        scratch.data_ptr(),
        len(packed),
        x.shape[1],
        len(x),
        isa,
        threads,
    )
    if status:
        raise RuntimeError(f"sq4_e8y_linear status {status} (isa={isa}, threads={threads})")
    return out


def _triton_linear():
    if __package__:
        from .sq4_e8y_triton import linear
    else:
        from sq4_e8y_triton import linear
    return linear


class SiliQuantE8YLinear(nn.Module):
    """Frozen linear projection with checkpoint-compatible packed buffers."""

    def __init__(
        self, weight_e8y, col_inv_scale, bias=None, *, backend="auto", threads=None, isa=0, verify=True
    ):
        super().__init__()
        _validate(weight_e8y, col_inv_scale)
        self.out_features = weight_e8y.shape[0]
        self.in_features = weight_e8y.shape[1] * 256
        if bias is not None and (bias.shape != (self.out_features,) or not bias.is_floating_point()):
            raise ValueError("Expected floating point bias of length M")
        if backend not in ("auto", "cpu", "triton", "torch", "reference"):
            raise ValueError(f"Unknown backend {backend}")
        if threads is None:
            threads = int(os.environ.get("OMP_NUM_THREADS", "1").split(",")[0])
        if (
            type(threads) is not int
            or not 1 <= threads <= 1024
            or type(isa) is not int
            or isa not in range(4)
        ):
            raise ValueError("Invalid thread count or ISA")
        if verify:
            errors = _violations(weight_e8y)
            if errors:
                raise ValueError(f"E_8 parity integrity failure: {errors} violations")
            if not torch.isfinite(col_inv_scale).all():
                raise ValueError("Non-finite inverse scales")
        self.backend, self.threads, self.isa = backend, threads, isa
        self.register_buffer("weight_e8y", weight_e8y.detach().resolve_neg().contiguous())
        self.register_buffer("col_inv_scale", col_inv_scale.detach().float().contiguous())
        self.register_buffer("bias", None if bias is None else bias.detach())

    def _apply(self, fn, recurse=True):
        # Model.bfloat16() must not round the stored FP16 inverse scales.
        inv = self.col_inv_scale
        super()._apply(fn, recurse)
        self.col_inv_scale = inv.to(self.weight_e8y.device)
        return self

    def forward(self, x):
        packed, inv = self.weight_e8y, self.col_inv_scale
        _validate(packed, inv)
        if not x.ndim or x.shape[-1] != packed.shape[1] * 256:
            raise ValueError("Input width must match K")
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError("Expected a BF16, FP16 or FP32 input")
        if x.device != packed.device or x.device != inv.device:
            raise ValueError("Move the module and input to the same device")
        if not x.numel():
            return x.new_empty((*x.shape[:-1], len(packed)))
        flat = x.reshape(-1, x.shape[-1])
        with torch.autocast(x.device.type, enabled=False):
            if self.backend == "reference":
                result = _reference_linear(flat, packed, inv, self.bias)
            else:
                result = self._project(flat.resolve_neg().contiguous(), packed, inv)
                if self.bias is not None:
                    result = result + self.bias.float()
        return result.to(x.dtype).view(*x.shape[:-1], len(packed))

    def _project(self, x, packed, inv):
        backend = self.backend
        if torch.is_grad_enabled() and x.requires_grad:
            if backend in ("cpu", "triton"):
                raise RuntimeError("Native SQ4_E8Y kernels support inference only")
            backend = "torch"
        if (backend == "triton" and not x.is_cuda) or (backend == "cpu" and x.device.type != "cpu"):
            raise ValueError(f"Backend {backend} does not support {x.device}")
        packed = packed.contiguous()
        inv = inv.float().resolve_neg().contiguous()
        # The Triton CUDA kernels are opt-in until a hardware parity receipt exists.
        if x.is_cuda and backend == "triton":
            if torch.version.cuda and torch.cuda.get_device_capability(x.device)[0] >= 8:
                try:
                    linear = _triton_linear()
                except ImportError:
                    if backend == "triton":
                        raise
                else:
                    return linear(x, packed, inv)
            elif backend == "triton":
                raise RuntimeError("Triton SQ4_E8Y requires CUDA sm80 or newer")
        x = x.float()
        if x.device.type == "cpu" and backend in ("auto", "cpu"):
            try:
                lib = _native()
            except OSError:
                if backend == "cpu":
                    raise
                lib = None
            if lib is not None:
                return _cpu_linear(lib, x, packed, inv, self.isa, self.threads)
            if backend == "cpu":
                raise RuntimeError("Build libsq4e8y.so with make e8y")
        return _torch_linear(x, packed, inv)


def _checkpoint(root: Path):
    manifest = json.loads((root / "siliquant_e8y_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "SQ4_E8Y-PCWSC-v2":
        raise ValueError("Expected SQ4_E8Y-PCWSC-v2")
    paths = sorted(root.glob("model*.safetensors"))
    if not paths or sorted(manifest.get("shards", [])) != [p.name for p in paths]:
        raise ValueError("Missing or unexpected safetensors shards")
    state = {}
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as shard:
            for key in shard.keys():  # noqa: SIM118 (safe_open is not iterable)
                if key in state:
                    raise ValueError(f"Duplicate tensor {key}")
                state[key] = shard.get_tensor(key)  # CPU mmap, no copy
    prefixes = [k.removesuffix(".weight_e8y") for k in state if k.endswith(".weight_e8y")]
    if not prefixes or len(prefixes) != manifest["quantized_layers"]:
        raise ValueError(f"Unexpected packed layer count {len(prefixes)}")
    for name in prefixes:
        inv = state.get(name + ".col_inv_scale")
        if inv is None or not torch.isfinite(inv).all():
            raise ValueError(f"Missing or non-finite inverse scales for {name}")
        _validate(state[name + ".weight_e8y"], inv)
    return manifest, state, prefixes


def _install(model, state, prefixes, dtype, backend, threads):
    for name in prefixes:
        old = model.get_submodule(name)
        packed = state[name + ".weight_e8y"]
        inv = state[name + ".col_inv_scale"]
        bias = state.get(name + ".bias")
        if (
            not isinstance(old, nn.Linear)
            or old.in_features != inv.numel()
            or old.out_features != len(packed)
            or (old.bias is None) != (bias is None)
        ):
            raise ValueError(f"Checkpoint does not match linear projection {name}")
        layer = SiliQuantE8YLinear(packed, inv, bias, backend=backend, threads=threads)
        parent, _, attr = name.rpartition(".")
        setattr(model.get_submodule(parent), attr, layer)
        state[name + ".col_inv_scale"] = layer.col_inv_scale

    for name, value in state.items():
        if value.is_floating_point() and not name.endswith(".col_inv_scale"):
            state[name] = value.to(dtype)
    model.load_state_dict(state, strict=True, assign=True)


def load_siliquant_e8y_model(
    repo_dir: str | Path,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    *,
    backend="auto",
    threads=None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a packed release without allocating dense projection parameters."""
    from accelerate import init_empty_weights
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        GenerationConfig,
    )

    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("Expected BF16, FP16 or FP32 model dtype")
    root = Path(repo_dir)
    manifest, state, prefixes = _checkpoint(root)
    cfg = AutoConfig.from_pretrained(root)
    factory = AutoModelForImageTextToText if cfg.model_type == "gemma4" else AutoModelForCausalLM
    # Leave nonpersistent buffers (e.g. rotary frequencies) on the CPU.
    with init_empty_weights(include_buffers=False):
        model = factory.from_config(cfg, dtype=dtype)
    _install(model, state, prefixes, dtype, backend, threads)
    del state
    model.tie_weights()
    if (root / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(root)
    # Frozen embeddings also keep a plain model(tokens) on the inference path.
    model = model.to(device).requires_grad_(False).eval()
    model.tie_weights()
    return model, {
        "parity_violations": 0,
        "missing_keys": 0,
        "unexpected_keys": 0,
        "architecture": manifest.get("architecture") or "",
        "quantized_layers": len(prefixes),
    }


def verify_directory(repo_dir: str | Path) -> int:
    _, state, prefixes = _checkpoint(Path(repo_dir))
    weights = [state[name + ".weight_e8y"] for name in prefixes]
    errors = sum(_violations(w) for w in weights)
    blocks = sum(w.numel() // 144 * 32 for w in weights)
    print(f"VERIFIED SQ4_E8Y: quant_layers={len(weights)} e8_blocks={blocks} parity_violations={errors}")
    return int(errors != 0)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "verify":
        raise SystemExit(verify_directory(sys.argv[2]))
    raise SystemExit("Usage: python3 -B siliquant_e8y_runtime.py verify <dir>")
