#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compact (< 512 KB, zero BF16 weights) Spherical Quantization-Rescue Codec &
Norm-Preserving Spherical Secant Steering Operator.

Given a disjoint calibration set of hidden states from a BF16 reference model
and an All-400 Joint1b x 4/6 quantized model:
  1. Per-layer mean contrastive residual:
       v^(l) = E[ h_BF16^(l) - h_Q^(l) ]
  2. Unit normalization:
       v_hat^(l) = v^(l) / ||v^(l)||_2
  3. Compact symmetric int8 serialization (64 x 5120 int8 + 64 fp32 scales =
     327,936 bytes = 320.25 KiB < 512 KiB; cosine fidelity > 0.99995; ZERO
     BF16 model weights stored or loaded at inference!).
  4. Norm-preserving spherical secant steering applied ONLY on Hone-X 24B
     flagged low-margin tokens:
       h_hat  = h / ||h||_2
       h_tilt = h_hat + alpha * v_hat^(l)
       h'     = ||h||_2 * (h_tilt / ||h_tilt||_2)
     preserving ||h'||_2 == ||h||_2 identically.
  5. Matched-norm Haar-random orthogonal null:
       g^(l) ~ N(0, I_d),  u_tilde^(l) = g^(l) - <g^(l), v_hat^(l)> v_hat^(l),
       u_rand^(l) = u_tilde^(l) / ||u_tilde^(l)||_2,
     packed through the exact same int8 codec so byte footprint, precision,
     steering norm alpha, and trigger budget match the contrastive rescue arm.

Zero bare assert statements.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

MAX_SPHERICAL_ARTIFACT_BYTES = 512 * 1024  # 524,288 B hard ceiling


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def pack_unit_vectors_int8(unit_vecs_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Pack [L, D] float32 unit vectors into symmetric int8 + float32 per-layer scales."""
    require(unit_vecs_f32.ndim == 2, f"Expected 2D [L, D] tensor, got {tuple(unit_vecs_f32.shape)}")
    v = unit_vecs_f32.detach().to(device="cpu", dtype=torch.float32)
    norms = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp(min=1e-12)
    v_unit = v / norms

    amax = v_unit.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scales = (amax / 127.0).squeeze(-1).to(torch.float32).contiguous()  # [L]
    q_i8 = torch.round(v_unit / scales.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()

    v_dec = unpack_unit_vectors_int8(q_i8, scales)
    cosines = (v_unit * v_dec).sum(dim=-1)
    min_cos = float(cosines.min().item())
    mean_cos = float(cosines.mean().item())
    payload_bytes = int(q_i8.numel() * q_i8.element_size() + scales.numel() * scales.element_size())
    require(
        payload_bytes < MAX_SPHERICAL_ARTIFACT_BYTES,
        f"Spherical rescue artifact exceeds 512 KB ceiling: {payload_bytes} B",
    )
    stats = {
        "n_layers": int(v.shape[0]),
        "hidden_size": int(v.shape[1]),
        "dtype": "int8_symmetric_unit",
        "payload_bytes": payload_bytes,
        "payload_kib": round(payload_bytes / 1024.0, 3),
        "min_int8_cosine_fidelity": round(min_cos, 6),
        "mean_int8_cosine_fidelity": round(mean_cos, 6),
        "payload_sha256": hashlib.sha256(
            q_i8.numpy().tobytes() + scales.numpy().tobytes()
        ).hexdigest(),
    }
    return q_i8, scales, stats


def unpack_unit_vectors_int8(
    vectors_i8: torch.Tensor,
    scales_f32: torch.Tensor,
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Decode symmetric int8 packed vectors back to exact float32 unit vectors [L, D]."""
    require(vectors_i8.ndim == 2, f"Expected 2D int8 tensor, got {tuple(vectors_i8.shape)}")
    require(
        scales_f32.ndim == 1 and int(scales_f32.shape[0]) == int(vectors_i8.shape[0]),
        f"Scale shape mismatch: {tuple(scales_f32.shape)} vs {tuple(vectors_i8.shape)}",
    )
    v = vectors_i8.to(dtype=torch.float32) * scales_f32.to(dtype=torch.float32).unsqueeze(-1)
    norms = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp(min=1e-12)
    v_unit = (v / norms).contiguous()
    if device is not None:
        v_unit = v_unit.to(device=device)
    return v_unit


def build_matched_orthogonal_null_vectors(
    rescue_unit_f32: torch.Tensor,
    *,
    seed: int = 202612149,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Build deterministic Haar-random per-layer unit vectors orthogonal to rescue_unit_f32,
    packed through the exact same symmetric int8 codec."""
    require(rescue_unit_f32.ndim == 2, f"Expected 2D [L, D], got {tuple(rescue_unit_f32.shape)}")
    v_ref = rescue_unit_f32.detach().to(device="cpu", dtype=torch.float32)
    v_ref = v_ref / torch.linalg.vector_norm(v_ref, dim=-1, keepdim=True).clamp(min=1e-12)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    g = torch.randn(v_ref.shape, generator=gen, dtype=torch.float32)
    proj = (g * v_ref).sum(dim=-1, keepdim=True) * v_ref
    u_orth = g - proj
    u_norms = torch.linalg.vector_norm(u_orth, dim=-1, keepdim=True)
    require(bool((u_norms > 1e-6).all().item()), "Degenerate orthogonal random draw")
    u_unit = u_orth / u_norms

    q_i8, scales, stats = pack_unit_vectors_int8(u_unit)
    u_dec = unpack_unit_vectors_int8(q_i8, scales)
    max_abs_dot = float((u_dec * v_ref).sum(dim=-1).abs().max().item())
    require(max_abs_dot < 0.02, f"Orthogonal null correlation too high after int8 pack: {max_abs_dot}")
    stats["seed"] = int(seed)
    stats["max_abs_cosine_to_rescue"] = round(max_abs_dot, 6)
    return q_i8, scales, stats


def apply_spherical_secant_steering(
    h: torch.Tensor,
    v_hat_1d: torch.Tensor,
    alpha: float,
    token_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply exact norm-preserving spherical secant steering to residual tensor h [B, S, D]:

        h_hat  = h / ||h||_2
        h_tilt = h_hat + alpha * v_hat
        h'     = ||h||_2 * (h_tilt / ||h_tilt||_2)

    If alpha == 0.0, returns h unchanged.
    If token_mask is provided (bool tensor broadcastable to [B, S, 1]), steers ONLY masked positions.
    """
    a = float(alpha)
    if a == 0.0:
        return h
    orig_dtype = h.dtype
    hf = h.to(torch.float32)
    norm_h = torch.linalg.vector_norm(hf, dim=-1, keepdim=True)
    safe_norm = norm_h.clamp(min=1e-12)
    h_hat = hf / safe_norm
    v_b = v_hat_1d.to(device=hf.device, dtype=torch.float32).view(1, 1, -1)
    h_tilt = h_hat + a * v_b
    norm_tilt = torch.linalg.vector_norm(h_tilt, dim=-1, keepdim=True).clamp(min=1e-12)
    h_steered = norm_h * (h_tilt / norm_tilt)
    h_steered = torch.where(norm_h > 1e-12, h_steered, hf).to(orig_dtype)
    if token_mask is None:
        return h_steered
    m = token_mask.to(device=h.device, dtype=torch.bool)
    if m.ndim == 2:
        m = m.unsqueeze(-1)
    return torch.where(m, h_steered, h)


@dataclass
class SphericalRescueBank:
    """In-memory decoded unit-vector bank backed by a verified < 512 KB int8 artifact."""

    vectors_i8: torch.Tensor
    scales_f32: torch.Tensor
    unit_vecs_gpu: torch.Tensor
    stats: Dict[str, Any]

    @classmethod
    def from_raw_contrastive_deltas(
        cls,
        raw_mean_deltas_f64: torch.Tensor,
        *,
        device: torch.device,
    ) -> "SphericalRescueBank":
        require(raw_mean_deltas_f64.ndim == 2, f"Expected [L, D], got {tuple(raw_mean_deltas_f64.shape)}")
        raw_norms = torch.linalg.vector_norm(raw_mean_deltas_f64, dim=-1)
        require(bool((raw_norms > 1e-12).all().item()), "Zero-norm contrastive layer delta detected")
        unit_f32 = (raw_mean_deltas_f64 / raw_norms.unsqueeze(-1)).to(torch.float32)
        q_i8, scales, stats = pack_unit_vectors_int8(unit_f32)
        u_gpu = unpack_unit_vectors_int8(q_i8, scales, device=device)
        return cls(vectors_i8=q_i8, scales_f32=scales, unit_vecs_gpu=u_gpu, stats=stats)

    @classmethod
    def from_orthogonal_null(
        cls,
        rescue_bank: "SphericalRescueBank",
        *,
        seed: int,
        device: torch.device,
    ) -> "SphericalRescueBank":
        rescue_cpu = unpack_unit_vectors_int8(rescue_bank.vectors_i8, rescue_bank.scales_f32)
        q_i8, scales, stats = build_matched_orthogonal_null_vectors(rescue_cpu, seed=seed)
        u_gpu = unpack_unit_vectors_int8(q_i8, scales, device=device)
        return cls(vectors_i8=q_i8, scales_f32=scales, unit_vecs_gpu=u_gpu, stats=stats)

    def save_safetensors(self, path: Path) -> Dict[str, Any]:
        from safetensors.torch import save_file

        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {
                "vectors_i8": self.vectors_i8.detach().to("cpu").contiguous(),
                "scales_f32": self.scales_f32.detach().to("cpu").contiguous(),
            },
            str(path),
        )
        sz = int(path.stat().st_size)
        require(sz < MAX_SPHERICAL_ARTIFACT_BYTES, f"Saved artifact {path.name} exceeds 512 KB: {sz} B")
        return {
            "filename": path.name,
            "file_bytes": sz,
            "file_kib": round(sz / 1024.0, 3),
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }


def verify_spherical_rescue_selftest() -> Dict[str, Any]:
    """Verify exact norm preservation, < 512 KB int8 footprint, cosine fidelity, and orthogonal null."""
    torch.manual_seed(20261214)
    raw = torch.randn((64, 5120), dtype=torch.float64) * 0.05
    bank = SphericalRescueBank.from_raw_contrastive_deltas(raw, device=torch.device("cpu"))
    null_bank = SphericalRescueBank.from_orthogonal_null(bank, seed=202612149, device=torch.device("cpu"))

    require(bank.stats["payload_bytes"] == 64 * 5120 + 64 * 4, f"Bad payload bytes: {bank.stats}")
    require(bank.stats["payload_bytes"] < MAX_SPHERICAL_ARTIFACT_BYTES, "Exceeded 512 KB ceiling")
    require(bank.stats["min_int8_cosine_fidelity"] > 0.9999, f"Low int8 fidelity: {bank.stats}")
    require(null_bank.stats["max_abs_cosine_to_rescue"] < 0.01, f"Null not orthogonal: {null_bank.stats}")

    h = torch.randn((3, 7, 5120), dtype=torch.float32) * 3.2
    v0 = bank.unit_vecs_gpu[0]
    h_zero = apply_spherical_secant_steering(h, v0, 0.0)
    require(torch.equal(h, h_zero), "alpha=0 must be bit-identical identity")

    h_st = apply_spherical_secant_steering(h, v0, 0.06)
    n_before = torch.linalg.vector_norm(h, dim=-1)
    n_after = torch.linalg.vector_norm(h_st, dim=-1)
    max_rel_norm_err = float(((n_after - n_before).abs() / n_before.clamp(min=1e-12)).max().item())
    require(max_rel_norm_err < 1e-5, f"Norm not preserved: max_rel_err={max_rel_norm_err}")

    # Verify cosine moves strictly toward v0 when h is not already parallel to v0
    cos_before = ((h / n_before.unsqueeze(-1)) * v0).sum(dim=-1)
    cos_after = ((h_st / n_after.unsqueeze(-1)) * v0).sum(dim=-1)
    require(bool((cos_after > cos_before).all().item()), "Spherical secant failed to move toward v_hat")

    # Verify masked steering touches ONLY masked positions
    mask = torch.zeros((3, 7), dtype=torch.bool)
    mask[0, 2] = True
    mask[2, 5] = True
    h_masked = apply_spherical_secant_steering(h, v0, 0.06, token_mask=mask)
    require(torch.equal(h_masked[~mask], h[~mask]), "Unmasked positions altered!")
    require(torch.equal(h_masked[mask], h_st[mask]), "Masked positions mismatch full steering!")

    return {
        "passed": True,
        "payload_bytes": bank.stats["payload_bytes"],
        "payload_kib": bank.stats["payload_kib"],
        "min_int8_cosine_fidelity": bank.stats["min_int8_cosine_fidelity"],
        "null_max_abs_cosine": null_bank.stats["max_abs_cosine_to_rescue"],
        "max_rel_norm_err": round(max_rel_norm_err, 9),
    }


if __name__ == "__main__":
    print(json.dumps(verify_spherical_rescue_selftest(), indent=2, sort_keys=True))
