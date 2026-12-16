#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SiliGoedel-V3.3 Core Operators: Mean-Centered H64 FWHT DC-AC LoRA & WT-NREM/USWS Sleep Consolidation.

Cleanly extends siligoedel_v32b_core.py (bit-exact .slqw v4 codec, Qwen3.5 runtime, Schmitt stabilizer)
with exact algebraic operators:
  1. Block-64 Walsh-Hadamard (H64) orthogonal DC-AC projection P_AC + P_DC = I_K, P_AC P_DC = 0,
     enforcing (Q_64 z)_0 == 0 on the AC residual branch while separating the sqrt(64)=8x DC coordinate
     into a dedicated decoupled branch with zero initialization drift and zero-error r=32 export.
  2. Exact subspace Woodbury-Tikhonov smooth spectral consolidation (WT-NREM):
       M = I_r - (1 - gamma) * a * (H_V + a * I_r)^{-1},  a = alpha_rel * tr(H_V) / r,
     with verified AM-GM calibration-drift bound mu * (1 - F(mu))^2 <= 0.25 * (1 - gamma)^2 * a,
     verified variational first-order optimality, Unihemispheric Split-Weight Consolidation (USWS:
     Hemisphere B = 64 mlp.down_proj adapters vs Hemisphere A = 128 attn/GDN adapters), and an exact
     Frobenius-norm-matched random orthogonal spectral perturbation null (RandSpecNull).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from siligoedel_v32b_core import (
    D4_SHIFT256_LUT,
    ENERGY_DISCLAIMER,
    GIB,
    MIB,
    GoedelArch,
    PackedD4Linear,
    Qwen35TextModel,
    SchmittConfig,
    SiliGoedelError,
    fwht_orth_torch,
    linear_packed_d4,
    load_lora_safetensors,
    log,
    require,
    save_lora_safetensors,
)

HEMISPHERE_ATTN = "hemisphere_a_attn_routing"
HEMISPHERE_MLP = "hemisphere_b_mlp_residual"


# ---------------------------------------------------------------------------
# 1. Hemisphere Partitioning & Block-64 FWHT Orthogonal DC-AC Operators
# ---------------------------------------------------------------------------

def classify_lora_hemisphere(weight_key: str) -> str:
    """Partition the 192 Qwen3.5 LoRA targets into Unihemispheric Split hemispheres."""
    if weight_key.endswith(".mlp.down_proj.weight"):
        return HEMISPHERE_MLP
    if (
        weight_key.endswith(".linear_attn.in_proj_qkv.weight")
        or weight_key.endswith(".linear_attn.out_proj.weight")
        or weight_key.endswith(".self_attn.q_proj.weight")
        or weight_key.endswith(".self_attn.o_proj.weight")
    ):
        return HEMISPHERE_ATTN
    raise SiliGoedelError("UNKNOWN_LORA_KEY", f"unexpected LoRA target key: {weight_key!r}")


def select_hemisphere_keys(all_keys: Sequence[str], hemisphere_mode: str) -> list[str]:
    """Return subset of LoRA keys for USWS-MLP, USWS-Attn, or Bilateral consolidation."""
    keys = sorted(str(k) for k in all_keys)
    if hemisphere_mode == "usws_mlp":
        return [k for k in keys if classify_lora_hemisphere(k) == HEMISPHERE_MLP]
    if hemisphere_mode == "usws_attn":
        return [k for k in keys if classify_lora_hemisphere(k) == HEMISPHERE_ATTN]
    if hemisphere_mode == "bilateral":
        return keys
    raise SiliGoedelError("BAD_HEMISPHERE_MODE", f"unsupported hemisphere_mode={hemisphere_mode!r}")


def project_h64_dc(x: Any, block_size: int = 64) -> Any:
    """Compute x P_DC: replace each contiguous block_size slice along dim=-1 by its block mean."""
    k = int(x.shape[-1])
    require(k % block_size == 0, "BAD_H64_DIM", f"last dim {k} not divisible by {block_size}")
    orig_shape = x.shape
    blk = x.reshape(*orig_shape[:-1], k // block_size, block_size)
    mu = blk.mean(dim=-1, keepdim=True)
    return mu.expand_as(blk).reshape(orig_shape)


def project_h64_ac(x: Any, block_size: int = 64) -> Any:
    """Compute x P_AC = x - x P_DC so that every 64-block satisfies (Q_64 z)_0 == 0."""
    k = int(x.shape[-1])
    require(k % block_size == 0, "BAD_H64_DIM", f"last dim {k} not divisible by {block_size}")
    orig_shape = x.shape
    blk = x.reshape(*orig_shape[:-1], k // block_size, block_size)
    mu = blk.mean(dim=-1, keepdim=True)
    return (blk - mu).reshape(orig_shape)


def fwht_dc0_coords(x: Any, block_size: int = 64) -> Any:
    """Exact orthogonal FWHT DC-0 coordinate (Q_64 x)_0 = sqrt(block_size) * block_mean(x)."""
    k = int(x.shape[-1])
    require(k % block_size == 0, "BAD_H64_DIM", f"last dim {k} not divisible by {block_size}")
    orig_shape = x.shape
    blk = x.reshape(*orig_shape[:-1], k // block_size, block_size)
    return blk.mean(dim=-1) * math.sqrt(float(block_size))


def expand_dc0_to_full(a_dc_hat: Any, block_size: int = 64) -> Any:
    """Map DC-0 weights [r, K//64] to exact equivalent full weights [r, K] via repeat / sqrt(64)."""
    inv_sqrt = 1.0 / math.sqrt(float(block_size))
    return (a_dc_hat * inv_sqrt).repeat_interleave(block_size, dim=-1)


def compute_h64_dc_energy_stats(x: Any, block_size: int = 64) -> tuple[float, float]:
    """Return (dc_energy_sum, total_energy_sum) in FP64 for exact block-64 DC energy fraction."""
    import torch

    xf = x.detach().to(dtype=torch.float32)
    k = int(xf.shape[-1])
    require(k % block_size == 0, "BAD_H64_DIM", f"last dim {k} not divisible by {block_size}")
    blk = xf.reshape(-1, k // block_size, block_size)
    tot_e = float((blk.to(torch.float64) ** 2).sum().item())
    dc0 = blk.mean(dim=-1).to(torch.float64) * math.sqrt(float(block_size))
    dc_e = float((dc0 * dc0).sum().item())
    return dc_e, tot_e


# ---------------------------------------------------------------------------
# 2. Exact Subspace WT-NREM Smooth Operator & Causal Random Spectral Null
# ---------------------------------------------------------------------------

def compute_right_subspace_qr(a_mat: Any) -> tuple[Any, Any]:
    """Exact FP64 thin QR factorization A = R @ V^T with V^T V = I_r (V: [K, r], R: [r, r])."""
    import torch

    a64 = a_mat.detach().to(dtype=torch.float64)
    # a64^T has shape (K, r); thin QR gives q: (K, r) orthonormal, r_tri: (r, r)
    v_mat, r_tri = torch.linalg.qr(a64.t(), mode="reduced")
    r_mat = r_tri.t().contiguous()  # A = R @ V^T
    recon_err = float((r_mat @ v_mat.t() - a64).abs().amax().item())
    a_scale = max(float(a64.abs().amax().item()), 1.0)
    require(recon_err <= 1e-10 * a_scale, "QR_RECON_FAIL", f"QR reconstruction err={recon_err:.3e}")
    return v_mat.contiguous(), r_mat


def wt_nrem_filter_matrix(
    h_v: Any,
    *,
    alpha_rel: float,
    gamma: float,
) -> tuple[Any, dict[str, float]]:
    """Exact Woodbury-Tikhonov smooth filter M = I_r - (1 - gamma) * a * (H_V + a I_r)^{-1}.

    Verifies both exact AM-GM upper bound and variational first-order optimality residual.
    """
    import torch

    require(alpha_rel >= 0.0 and math.isfinite(alpha_rel), "BAD_ALPHA", f"alpha_rel={alpha_rel}")
    require(0.0 <= gamma <= 1.0 and math.isfinite(gamma), "BAD_GAMMA", f"gamma={gamma}")
    h64 = 0.5 * (h_v.detach().to(dtype=torch.float64) + h_v.detach().to(dtype=torch.float64).t())
    r = int(h64.shape[0])
    require(h64.shape == (r, r) and r >= 1, "BAD_HV_SHAPE", f"shape={tuple(h64.shape)}")

    evals, evecs = torch.linalg.eigh(h64)
    evals = evals.clamp(min=0.0)
    h_psd = (evecs * evals.unsqueeze(0)) @ evecs.t()
    mean_eig = float(evals.mean().item())
    a_val = float(alpha_rel) * max(mean_eig, 1e-12)

    if alpha_rel == 0.0 or gamma == 1.0:
        eye = torch.eye(r, dtype=torch.float64, device=h64.device)
        return eye, {
            "a_val": 0.0,
            "mean_eig": mean_eig,
            "min_eig": float(evals.min().item()),
            "max_eig": float(evals.max().item()),
            "min_filter": 1.0,
            "max_filter": 1.0,
            "mean_filter": 1.0,
            "amgm_lhs_max": 0.0,
            "amgm_rhs_bound": 0.0,
            "variational_res_rel": 0.0,
        }

    # Exact spectral filter F_WT(mu) = (mu + gamma * a) / (mu + a) = 1 - (1 - gamma)*a/(mu + a)
    filt = (evals + float(gamma) * a_val) / (evals + a_val)
    m_mat = (evecs * filt.unsqueeze(0)) @ evecs.t()
    m_mat = 0.5 * (m_mat + m_mat.t())

    # Exact AM-GM bound check: mu * (1 - F(mu))^2 <= 0.25 * (1 - gamma)^2 * a
    amgm_lhs = float((evals * ((1.0 - filt) ** 2)).max().item())
    amgm_rhs = 0.25 * ((1.0 - float(gamma)) ** 2) * a_val
    require(
        amgm_lhs <= amgm_rhs + 1e-12 * max(amgm_rhs, 1.0),
        "AMGM_BOUND_VIOLATION",
        f"AM-GM violated: lhs={amgm_lhs:.6e} > rhs={amgm_rhs:.6e}",
    )

    # Exact variational optimality check: (M - I) H_psd + a (M - gamma I) == 0
    eye = torch.eye(r, dtype=torch.float64, device=h64.device)
    var_res = float(torch.linalg.norm((m_mat - eye) @ h_psd + a_val * (m_mat - float(gamma) * eye)).item())
    var_scale = max(float(torch.linalg.norm(h_psd).item()) + a_val * math.sqrt(float(r)), 1e-12)
    var_rel = var_res / var_scale
    require(var_rel <= 1e-9, "VARIATIONAL_RES_FAIL", f"variational residual rel={var_rel:.3e}")

    return m_mat, {
        "a_val": a_val,
        "mean_eig": mean_eig,
        "min_eig": float(evals.min().item()),
        "max_eig": float(evals.max().item()),
        "min_filter": float(filt.min().item()),
        "max_filter": float(filt.max().item()),
        "mean_filter": float(filt.mean().item()),
        "amgm_lhs_max": amgm_lhs,
        "amgm_rhs_bound": amgm_rhs,
        "variational_res_rel": var_rel,
    }


def apply_wt_nrem_to_adapter(
    a_p: Any,
    b_p: Any,
    scale: float,
    h_v: Any,
    *,
    v_mat: Any | None = None,
    r_mat: Any | None = None,
    alpha_rel: float,
    gamma: float,
    mode: str = "wt_nrem",
    null_seed: int = 1337,
    enforce_zero_dc: bool = False,
) -> tuple[Any, Any, float, dict[str, float]]:
    """Apply exact right-subspace WT-NREM (or Frobenius-matched random spectral null) to (A, B, scale).

    Updates strictly A_new = R @ M @ V^T while keeping B untouched so that
      DeltaW_new = scale * B @ A_new == DeltaW @ (I_K - (1 - gamma) a V (H_V + a I)^{-1} V^T)
    identically, preserving exact rank r and zero-DC AC membership when enforce_zero_dc=True.
    """
    import torch

    dev = a_p.device
    orig_dt = a_p.dtype
    if v_mat is None or r_mat is None:
        v_mat, r_mat = compute_right_subspace_qr(a_p)
    v64 = v_mat.to(device=dev, dtype=torch.float64)
    r64 = r_mat.to(device=dev, dtype=torch.float64)
    b64 = b_p.detach().to(device=dev, dtype=torch.float64)
    h64 = 0.5 * (h_v.detach().to(device=dev, dtype=torch.float64) + h_v.detach().to(device=dev, dtype=torch.float64).t())
    r = int(r64.shape[0])

    m_wt, diag = wt_nrem_filter_matrix(h64, alpha_rel=alpha_rel, gamma=gamma)
    eye = torch.eye(r, dtype=torch.float64, device=dev)

    # Exact Frobenius norm of full DeltaW and WT-NREM perturbation via (B^T B) and (R M R^T)
    # ||s B R (M - I) V^T||_F^2 = s^2 * tr((B^T B) R (M - I)^2 R^T) since V^T V = I_r!
    btb = b64.t() @ b64
    s2 = float(scale) * float(scale)
    dw_norm_sq = max(float(s2 * torch.sum(btb * (r64 @ r64.t())).item()), 1e-30)

    def _pert_frob_sq(m_cand: Any) -> float:
        dm = m_cand - eye
        core = r64 @ (dm @ dm.t()) @ r64.t()
        return max(float(s2 * torch.sum(btb * core).item()), 0.0)

    def _cal_drift_sq(m_cand: Any) -> float:
        # ||(DeltaW_new - DeltaW) X^T||_F^2 / N = s^2 * tr((B^T B) R (M - I) H_V (M - I)^T R^T)
        dm = m_cand - eye
        core = r64 @ (dm @ h64 @ dm.t()) @ r64.t()
        return max(float(s2 * torch.sum(btb * core).item()), 0.0)

    wt_pert_sq = _pert_frob_sq(m_wt)
    wt_cal_drift = _cal_drift_sq(m_wt)

    if mode == "wt_nrem":
        m_use = m_wt
    elif mode == "rand_spec_null":
        # Same filter eigenvalue spectrum rotated by a Haar random orthogonal Q_rand in O(r),
        # then scaled along (M_null - I) to match exact Frobenius perturbation ||DeltaW_null - DeltaW||_F!
        evals_f, _ = torch.linalg.eigh(m_wt)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(null_seed) & 0x7FFFFFFF)
        g_mat = torch.randn((r, r), generator=gen, dtype=torch.float64)
        q_rand, r_rand = torch.linalg.qr(g_mat)
        # Haar sign normalization
        signs = torch.sign(torch.diag(r_rand))
        signs = torch.where(signs == 0.0, torch.ones_like(signs), signs)
        q_rand = (q_rand * signs.unsqueeze(0)).to(device=dev)
        m_raw = (q_rand * evals_f.unsqueeze(0)) @ q_rand.t()
        m_raw = 0.5 * (m_raw + m_raw.t())
        raw_pert_sq = _pert_frob_sq(m_raw)
        if wt_pert_sq > 0.0 and raw_pert_sq > 1e-30:
            c_match = math.sqrt(wt_pert_sq / raw_pert_sq)
            m_use = eye + c_match * (m_raw - eye)
        else:
            m_use = eye
    else:
        raise SiliGoedelError("BAD_NREM_MODE", f"unsupported mode={mode!r}")

    a_new64 = (r64 @ m_use) @ v64.t()
    if enforce_zero_dc:
        a_new64 = project_h64_ac(a_new64, block_size=64)

    use_pert_sq = _pert_frob_sq(m_use)
    use_cal_drift = _cal_drift_sq(m_use)
    new_norm_sq = max(float(s2 * torch.sum(btb * (r64 @ (m_use @ m_use.t()) @ r64.t())).item()), 0.0)
    dc_res = float(fwht_dc0_coords(a_new64, 64).abs().amax().item()) if enforce_zero_dc else 0.0

    diag_out = {
        **diag,
        "mode": mode,
        "dw_frob_before": math.sqrt(dw_norm_sq),
        "dw_frob_after": math.sqrt(new_norm_sq),
        "frob_ratio": math.sqrt(new_norm_sq / dw_norm_sq),
        "pert_frob": math.sqrt(use_pert_sq),
        "wt_pert_frob": math.sqrt(wt_pert_sq),
        "cal_drift_sq": use_cal_drift,
        "wt_cal_drift_sq": wt_cal_drift,
        "dc_max_abs_after": dc_res,
    }
    return a_new64.to(device=dev, dtype=orig_dt).contiguous(), b_p.detach().clone(), float(scale), diag_out


# ---------------------------------------------------------------------------
# 3. Decoupled Mean-Centered FWHT DC-AC LoRA Adapter & Extended Model Runtime
# ---------------------------------------------------------------------------

class DecoupledFWHTDCLoRA:
    """Exact orthogonal block-64 FWHT DC-AC LoRA wrapper initialized losslessly from V3.2 (r=16).

    For input x in R^{... x K} (K % 64 == 0):
      y_delta = scale * [ ((x P_AC) A_ac^T) B_ac^T + (u_dc(x) A_dc_hat^T) B_dc^T ]
    where:
      - A_ac in R^{r x K} satisfies (Q_64 A_ac^T)_0 == 0 (enforced after every step)
      - u_dc(x) = (Q_64 x)_0 = 8 * block_mean_64(x) in R^{... x (K//64)}
      - A_dc_hat in R^{r x (K//64)} is initialized to (Q_64 A_0^T)_0^T
      - At initialization: y_delta(x) == scale * (x A_0^T) B_0^T with 0.0 drift!
      - On export: concatenates [A_ac; expand_dc0(A_dc_hat)] (32 x K) and [B_ac, B_dc] (M x 32)
        for exact zero-error loading by standard load_lora_safetensors()!
    """

    def __init__(self, a_init: Any, b_init: Any, scale: float, *, block_size: int = 64) -> None:
        import torch
        import torch.nn as nn

        r, k = int(a_init.shape[0]), int(a_init.shape[1])
        m, r_b = int(b_init.shape[0]), int(b_init.shape[1])
        require(r == r_b and (k % block_size) == 0, "BAD_DC_AC_SHAPE", f"A={tuple(a_init.shape)} B={tuple(b_init.shape)}")
        self.rank_branch = r
        self.in_features = k
        self.out_features = m
        self.block_size = int(block_size)
        self.scale = float(scale)

        a32 = a_init.detach().to(dtype=torch.float32)
        b32 = b_init.detach().to(dtype=torch.float32)

        a_ac_0 = project_h64_ac(a32, block_size=self.block_size).contiguous()
        a_dc_hat_0 = fwht_dc0_coords(a32, block_size=self.block_size).contiguous()

        self.a_ac = nn.Parameter(a_ac_0.clone())
        self.b_ac = nn.Parameter(b32.clone())
        self.a_dc_hat = nn.Parameter(a_dc_hat_0.clone())
        self.b_dc = nn.Parameter(b32.clone())

    def forward(self, x: Any) -> Any:
        import torch.nn.functional as F

        xf = x.to(self.a_ac.dtype)
        x_ac = project_h64_ac(xf, block_size=self.block_size)
        u_dc = fwht_dc0_coords(xf, block_size=self.block_size).to(self.a_dc_hat.dtype)
        y_ac = F.linear(F.linear(x_ac, self.a_ac), self.b_ac)
        y_dc = F.linear(F.linear(u_dc, self.a_dc_hat), self.b_dc)
        return (y_ac + y_dc) * self.scale

    def ac_parameters(self) -> list[Any]:
        return [self.a_ac, self.b_ac]

    def dc_parameters(self) -> list[Any]:
        return [self.a_dc_hat, self.b_dc]

    def all_parameters(self) -> list[Any]:
        return [self.a_ac, self.b_ac, self.a_dc_hat, self.b_dc]

    def enforce_zero_dc_inplace(self) -> float:
        """Project A_ac onto im(P_AC) in-place and return residual max abs DC coordinate."""
        import torch

        with torch.no_grad():
            self.a_ac.data.copy_(project_h64_ac(self.a_ac.data, block_size=self.block_size))
            return float(fwht_dc0_coords(self.a_ac.data, block_size=self.block_size).abs().amax().item())

    def snapshot_cpu(self) -> tuple[Any, Any, Any, Any, float]:
        return (
            self.a_ac.detach().cpu().clone(),
            self.b_ac.detach().cpu().clone(),
            self.a_dc_hat.detach().cpu().clone(),
            self.b_dc.detach().cpu().clone(),
            self.scale,
        )

    def load_snapshot(self, snap: tuple[Any, Any, Any, Any, float]) -> None:
        import torch

        a_ac_c, b_ac_c, a_dc_c, b_dc_c, sc = snap
        with torch.no_grad():
            self.a_ac.data.copy_(a_ac_c.to(device=self.a_ac.device, dtype=self.a_ac.dtype))
            self.b_ac.data.copy_(b_ac_c.to(device=self.b_ac.device, dtype=self.b_ac.dtype))
            self.a_dc_hat.data.copy_(a_dc_c.to(device=self.a_dc_hat.device, dtype=self.a_dc_hat.dtype))
            self.b_dc.data.copy_(b_dc_c.to(device=self.b_dc.device, dtype=self.b_dc.dtype))
            self.scale = float(sc)

    def export_merged_r32(self) -> tuple[Any, Any, float]:
        """Lossless exact merge into standard (A [2r, K], B [M, 2r], scale) LoRA tuple."""
        import torch

        with torch.no_grad():
            a_ac_clean = project_h64_ac(self.a_ac.detach(), block_size=self.block_size)
            a_dc_full = expand_dc0_to_full(self.a_dc_hat.detach(), block_size=self.block_size)
            a_merged = torch.cat((a_ac_clean, a_dc_full), dim=0).contiguous()
            b_merged = torch.cat((self.b_ac.detach(), self.b_dc.detach()), dim=1).contiguous()
            return a_merged, b_merged, float(self.scale)


class Qwen35TextModelV33(Qwen35TextModel):
    """Subclass of Qwen35TextModel supporting DecoupledFWHTDCLoRA + input-Gram capture hooks."""

    def __init__(self, arch: GoedelArch, sd: dict[str, Any], device: str) -> None:
        super().__init__(arch, sd, device)
        self.decoupled_lora_modules: dict[str, DecoupledFWHTDCLoRA] = {}
        self._input_capture_hook: Callable[[str, Any], None] | None = None

    def _lin(self, x: Any, key: str) -> Any:
        import torch.nn.functional as F

        if self._input_capture_hook is not None:
            self._input_capture_hook(key, x)
        w = self.sd[key]
        if isinstance(w, PackedD4Linear):
            y = linear_packed_d4(x, w, self._d4_cb_bf16, self._fp8_pos_lut_bf16, self._h64_bf16)
        else:
            y = F.linear(x.to(w.dtype), w)
        if key in self.decoupled_lora_modules:
            delta = self.decoupled_lora_modules[key].forward(x)
            y = y + delta.to(y.dtype)
        elif key in self.lora_modules:
            a_p, b_p, sc = self.lora_modules[key]
            delta = F.linear(F.linear(x.to(a_p.dtype), a_p), b_p) * sc
            y = y + delta.to(y.dtype)
        return y


# ---------------------------------------------------------------------------
# 4. Exact Single-Pass Subspace Gram & DC-Energy Accumulator (Zero Extra VRAM!)
# ---------------------------------------------------------------------------

def accumulate_lora_subspace_grams(
    model: Qwen35TextModelV33,
    chunks: Sequence[Sequence[int]],
    basis_by_key: Mapping[str, Any],
    *,
    batch_size: int = 4,
    masks: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Accumulate exact FP64 subspace Grams H_V and centered H_{c,V} + H64 DC energy fraction.

    Projects activations directly into each adapter's orthonormal right subspace V in R^{K x r}
    so total storage for all 192 adapters at r=16 is only 192 * 16 * 16 * 8 B < 0.4 MiB!
    If masks is provided, weights strictly token positions where mask == 1 (assistant proof tokens).
    """
    import torch

    target_set = set(basis_by_key.keys())
    v_dev: dict[str, Any] = {
        k: v.to(device=model.device, dtype=torch.float32) for k, v in basis_by_key.items()
    }
    h_raw: dict[str, Any] = {}
    h_cen: dict[str, Any] = {}
    tok_cnt: dict[str, int] = {}
    dc_e_sum: dict[str, float] = {}
    tot_e_sum: dict[str, float] = {}

    for k, v in v_dev.items():
        r = int(v.shape[1])
        h_raw[k] = torch.zeros((r, r), dtype=torch.float64, device=model.device)
        h_cen[k] = torch.zeros((r, r), dtype=torch.float64, device=model.device)
        tok_cnt[k] = 0
        dc_e_sum[k] = 0.0
        tot_e_sum[k] = 0.0

    active_mask_flat: list[Any] = [None]

    def _hook(key: str, x: Any) -> None:
        if key not in target_set:
            return
        with torch.no_grad():
            xf = x.detach().reshape(-1, int(x.shape[-1])).to(dtype=torch.float32)
            mf = active_mask_flat[0]
            if mf is not None and int(mf.numel()) == int(xf.shape[0]):
                xf = xf[mf]
            if int(xf.shape[0]) == 0:
                return
            v = v_dev[key]
            # Raw subspace projection X V
            xv = xf @ v
            h_raw[key].add_((xv.t() @ xv).to(torch.float64))
            # Centered (H64 AC) subspace projection (X P_AC) V
            x_ac = project_h64_ac(xf, block_size=64)
            xac_v = x_ac @ v
            h_cen[key].add_((xac_v.t() @ xac_v).to(torch.float64))
            tok_cnt[key] += int(xf.shape[0])
            de, te = compute_h64_dc_energy_stats(xf, block_size=64)
            dc_e_sum[key] += de
            tot_e_sum[key] += te

    prev_hook = model._input_capture_hook
    model._input_capture_hook = _hook
    try:
        with torch.no_grad():
            n_ch = len(chunks)
            bs = max(1, int(batch_size))
            for i0 in range(0, n_ch, bs):
                i1 = min(n_ch, i0 + bs)
                batch = chunks[i0:i1]
                inp = torch.tensor([c[:-1] for c in batch], dtype=torch.int64, device=model.device)
                if masks is not None:
                    active_mask_flat[0] = torch.tensor(
                        [m for m in masks[i0:i1]], dtype=torch.bool, device=model.device
                    ).reshape(-1)
                else:
                    active_mask_flat[0] = None
                _ = model.forward(inp, caches=None)
    finally:
        model._input_capture_hook = prev_hook
        active_mask_flat[0] = None

    grams_raw: dict[str, Any] = {}
    grams_cen: dict[str, Any] = {}
    dc_frac_by_key: dict[str, float] = {}
    hemi_dc: dict[str, list[float]] = {HEMISPHERE_ATTN: [], HEMISPHERE_MLP: []}

    for k in sorted(target_set):
        cnt = max(tok_cnt[k], 1)
        grams_raw[k] = (h_raw[k] / float(cnt)).to(device="cpu")
        grams_cen[k] = (h_cen[k] / float(cnt)).to(device="cpu")
        frac = dc_e_sum[k] / max(tot_e_sum[k], 1e-30)
        dc_frac_by_key[k] = round(frac, 6)
        hemi_dc[classify_lora_hemisphere(k)].append(frac)

    summary_dc = {}
    for h_name, vals in hemi_dc.items():
        if vals:
            summary_dc[h_name] = {
                "count": len(vals),
                "mean_dc_energy_fraction": round(sum(vals) / float(len(vals)), 6),
                "min_dc_energy_fraction": round(min(vals), 6),
                "max_dc_energy_fraction": round(max(vals), 6),
            }
    return {
        "grams_raw": grams_raw,
        "grams_centered": grams_cen,
        "tokens_by_key": tok_cnt,
        "dc_energy_fraction_by_key": dc_frac_by_key,
        "dc_energy_summary_by_hemisphere": summary_dc,
    }


def build_matched_r32_null_from_v32(
    v32_lora: Mapping[str, tuple[Any, Any, float]],
    *,
    device: str,
    seed: int = 20261214,
) -> dict[str, tuple[Any, Any, float]]:
    """Build exact zero-drift r=32 standard LoRA from V3.2 r=16 (16 warm + 16 zero-B/Kaiming-A)."""
    import torch
    import torch.nn as nn

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    out: dict[str, tuple[Any, Any, float]] = {}
    for tk in sorted(v32_lora.keys()):
        a0, b0, sc = v32_lora[tk]
        r0, in_f = int(a0.shape[0]), int(a0.shape[1])
        out_f = int(b0.shape[0])
        a_extra = torch.empty((r0, in_f), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_extra, a=math.sqrt(5.0), generator=gen)
        b_extra = torch.zeros((out_f, r0), dtype=torch.float32)
        a_full = torch.cat((a0.detach().to(device="cpu", dtype=torch.float32), a_extra), dim=0)
        b_full = torch.cat((b0.detach().to(device="cpu", dtype=torch.float32), b_extra), dim=1)
        out[tk] = (
            nn.Parameter(a_full.to(device=device).contiguous()),
            nn.Parameter(b_full.to(device=device).contiguous()),
            float(sc),
        )
    return out


# ---------------------------------------------------------------------------
# 5. Self-Contained CPU Selftest for V3.3 Exact Operators
# ---------------------------------------------------------------------------

def run_v33_core_cpu_selftest() -> dict[str, Any]:
    """Fail-closed CPU verification of all H64 FWHT DC-AC and WT-NREM/USWS mathematical invariants."""
    import torch

    torch.manual_seed(314159)

    # 1. Exact H64 DC-AC projector algebra & FWHT DC-0 coordinate identity
    x = torch.randn(4, 12, 128, dtype=torch.float64) + 2.5
    x_dc = project_h64_dc(x, 64)
    x_ac = project_h64_ac(x, 64)
    require(float((x_dc + x_ac - x).abs().amax().item()) < 1e-13, "H64_SUM_ID", "P_DC + P_AC != I")
    require(float(project_h64_dc(x_ac, 64).abs().amax().item()) < 1e-13, "H64_ORTHO", "P_DC P_AC != 0")
    require(float(project_h64_ac(x_dc, 64).abs().amax().item()) < 1e-13, "H64_ORTHO2", "P_AC P_DC != 0")

    q_x = fwht_orth_torch(x, 64).reshape(4, 12, 2, 64)
    q_xac = fwht_orth_torch(x_ac, 64).reshape(4, 12, 2, 64)
    dc0 = fwht_dc0_coords(x, 64)
    require(float(q_xac[..., 0].abs().amax().item()) < 1e-13, "H64_ZERO_DC", "(Q_64 x_ac)_0 != 0")
    require(float((dc0 - q_x[..., 0]).abs().amax().item()) < 1e-13, "H64_DC0_MATCH", "u_dc != (Q_64 x)_0")

    # 2. Exact DecoupledFWHTDCLoRA zero-drift init & zero-error r=32 folding parity
    a0 = torch.randn(8, 128, dtype=torch.float32) * 0.1 + 0.05
    b0 = torch.randn(64, 8, dtype=torch.float32) * 0.1
    sc0 = 1.0 / math.sqrt(8.0)
    dec = DecoupledFWHTDCLoRA(a0, b0, sc0, block_size=64)
    x32 = x.to(torch.float32)
    y_ref = torch.nn.functional.linear(torch.nn.functional.linear(x32, a0), b0) * sc0
    y_dec = dec.forward(x32)
    init_err = float((y_ref - y_dec).abs().amax().item())
    require(init_err < 1e-5, "DECOUPLED_INIT_DRIFT", f"init drift={init_err:.3e}")

    # Perturb AC and DC branches independently, enforce zero-DC, check lossless r=32 export
    with torch.no_grad():
        dec.a_ac.add_(torch.randn_like(dec.a_ac) * 0.03)
        dec.b_ac.add_(torch.randn_like(dec.b_ac) * 0.03)
        dec.a_dc_hat.add_(torch.randn_like(dec.a_dc_hat) * 0.04)
        dec.b_dc.add_(torch.randn_like(dec.b_dc) * 0.04)
    dc_res = dec.enforce_zero_dc_inplace()
    require(dc_res < 1e-6, "ZERO_DC_RES", f"dc_res={dc_res:.3e}")

    y_after = dec.forward(x32)
    a_m, b_m, sc_m = dec.export_merged_r32()
    require(a_m.shape == (16, 128) and b_m.shape == (64, 16) and sc_m == sc0, "MERGE_SHAPE", "bad merged shape")
    y_merged = torch.nn.functional.linear(torch.nn.functional.linear(x32, a_m), b_m) * sc_m
    fold_err = float((y_after - y_merged).abs().amax().item())
    require(fold_err < 1e-5, "MERGE_FOLD_ERR", f"fold err={fold_err:.3e}")

    # 3. Exact WT-NREM smooth operator, AM-GM bound, variational optimality & matched-Frobenius random null
    v_mat, r_mat = compute_right_subspace_qr(dec.a_ac.detach())
    x_flat = x32.reshape(-1, 128).to(torch.float64)
    x_ac_flat = project_h64_ac(x_flat, 64)
    xv = x_ac_flat @ v_mat
    h_cv = (xv.t() @ xv) / float(x_flat.shape[0])

    a_wt, b_wt, sc_wt, d_wt = apply_wt_nrem_to_adapter(
        dec.a_ac.detach(), dec.b_ac.detach(), sc0, h_cv,
        v_mat=v_mat, r_mat=r_mat, alpha_rel=0.15, gamma=0.40, mode="wt_nrem", enforce_zero_dc=True,
    )
    a_null, b_null, sc_null, d_null = apply_wt_nrem_to_adapter(
        dec.a_ac.detach(), dec.b_ac.detach(), sc0, h_cv,
        v_mat=v_mat, r_mat=r_mat, alpha_rel=0.15, gamma=0.40, mode="rand_spec_null", null_seed=77, enforce_zero_dc=True,
    )
    require(d_wt["dc_max_abs_after"] < 1e-6, "WT_DC_LEAK", f"dc={d_wt['dc_max_abs_after']}")
    require(d_wt["frob_ratio"] < 1.0, "WT_NO_SHRINK", f"frob_ratio={d_wt['frob_ratio']}")
    # Exact Frobenius perturbation match between WT-NREM and Random Spectral Null
    frob_diff = abs(d_wt["pert_frob"] - d_null["pert_frob"]) / max(d_wt["pert_frob"], 1e-12)
    require(frob_diff < 1e-9, "NULL_FROB_MISMATCH", f"frob_diff={frob_diff:.3e}")
    # Verify exact direct calibration drift matches analytic cal_drift_sq!
    dw_before = (dec.b_ac.detach().to(torch.float64) @ dec.a_ac.detach().to(torch.float64)) * sc0
    dw_after = (b_wt.to(torch.float64) @ a_wt.to(torch.float64)) * sc_wt
    emp_drift = float((((dw_after - dw_before) @ x_ac_flat.t()) ** 2).sum().item()) / float(x_flat.shape[0])
    drift_rel = abs(emp_drift - d_wt["cal_drift_sq"]) / max(emp_drift, 1e-12)
    require(drift_rel < 1e-4, "CAL_DRIFT_PARITY", f"emp={emp_drift:.6e} vs ana={d_wt['cal_drift_sq']:.6e}")
    # Verify variational optimality: WT-NREM strictly beats random null on calibration drift at equal Frobenius norm!
    require(
        d_wt["cal_drift_sq"] <= d_null["cal_drift_sq"] + 1e-12,
        "WT_NOT_BETTER_THAN_NULL",
        f"wt={d_wt['cal_drift_sq']:.6e} > null={d_null['cal_drift_sq']:.6e}",
    )

    # 4. Matched r=32 null zero-drift init check
    null_r32 = build_matched_r32_null_from_v32({"k": (a0, b0, sc0)}, device="cpu")
    a_n32, b_n32, sc_n32 = null_r32["k"]
    y_n32 = torch.nn.functional.linear(torch.nn.functional.linear(x32, a_n32), b_n32) * sc_n32
    null_init_err = float((y_ref - y_n32).abs().amax().item())
    require(null_init_err < 1e-6, "NULL_R32_INIT_DRIFT", f"err={null_init_err:.3e}")

    # 5. Hemisphere partition sanity
    require(classify_lora_hemisphere("model.language_model.layers.0.mlp.down_proj.weight") == HEMISPHERE_MLP, "HEMI_B", "bad")
    require(classify_lora_hemisphere("model.language_model.layers.0.linear_attn.in_proj_qkv.weight") == HEMISPHERE_ATTN, "HEMI_A", "bad")
    require(classify_lora_hemisphere("model.language_model.layers.3.self_attn.q_proj.weight") == HEMISPHERE_ATTN, "HEMI_A2", "bad")

    return {
        "h64_dc_ac_identities": "EXACT",
        "decoupled_init_err": init_err,
        "zero_dc_residual": dc_res,
        "r32_fold_err": fold_err,
        "wt_nrem_frob_ratio": round(d_wt["frob_ratio"], 6),
        "wt_nrem_cal_drift_sq": d_wt["cal_drift_sq"],
        "rand_null_cal_drift_sq": d_null["cal_drift_sq"],
        "wt_beats_rand_null_cal_drift": bool(d_wt["cal_drift_sq"] < d_null["cal_drift_sq"]),
        "null_r32_init_err": null_init_err,
    }
