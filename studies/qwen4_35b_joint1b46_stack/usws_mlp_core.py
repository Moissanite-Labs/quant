#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-training Woodbury-Tikhonov smooth spectral consolidation (WT-NREM / USWS-MLP).

Implements the exact right-subspace spectral shrinkage operator:
    M = I_d - (1 - gamma) * a * (H_V + a * I_d)^{-1},    a = alpha_rel * tr(H_V) / d
with spectral transfer function F(mu) = (mu + gamma * a) / (mu + a), verified
against both:
  1. Exact AM-GM calibration-drift upper bound:
       mu * (1 - F(mu))^2 <= 0.25 * (1 - gamma)^2 * a   for all mu >= 0.
  2. Exact variational first-order optimality residual:
       (M - I_d) H_V + a * (M - gamma * I_d) = 0.
  3. Exact Frobenius-norm-matched Haar random orthogonal spectral null (RandSpecNull)
     matching ||W (M_null - I)||_F == ||W (M - I)||_F.

Provides pure-stdlib algebraic verification helpers for offline CPU replay and
FP64 PyTorch matrix operators for live MoE weight consolidation.
Zero bare assert statements.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple


def require(cond: bool, msg: str) -> None:
    """Explicit invariant check preserved under python3 -O."""
    if not cond:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Exact Spectral Filter & AM-GM Bound Verifier
# ---------------------------------------------------------------------------


def wt_nrem_scalar_filter(mu: float, a_val: float, gamma: float) -> float:
    """Exact eigenvalue transfer F_WT(mu) = (mu + gamma * a) / (mu + a)."""
    require(mu >= 0.0 and math.isfinite(mu), f"Bad eigenvalue mu={mu}")
    require(a_val >= 0.0 and math.isfinite(a_val), f"Bad ridge a={a_val}")
    require(0.0 <= gamma <= 1.0 and math.isfinite(gamma), f"Bad gamma={gamma}")
    if a_val == 0.0 or gamma == 1.0:
        return 1.0
    return (mu + gamma * a_val) / (mu + a_val)


def verify_amgm_bound_scalar(evals: Sequence[float], alpha_rel: float, gamma: float) -> Dict[str, float]:
    """Pure-stdlib verification of the exact AM-GM calibration-drift bound."""
    require(len(evals) >= 1, "Need at least one eigenvalue")
    require(alpha_rel >= 0.0 and math.isfinite(alpha_rel), f"Bad alpha_rel={alpha_rel}")
    require(0.0 <= gamma <= 1.0 and math.isfinite(gamma), f"Bad gamma={gamma}")
    clamped = [max(0.0, float(v)) for v in evals]
    mean_eig = sum(clamped) / float(len(clamped))
    a_val = float(alpha_rel) * max(mean_eig, 1e-12)
    rhs = 0.25 * ((1.0 - gamma) ** 2) * a_val
    lhs_max = 0.0
    filts = []
    for mu in clamped:
        f_mu = wt_nrem_scalar_filter(mu, a_val, gamma)
        filts.append(f_mu)
        lhs = mu * ((1.0 - f_mu) ** 2)
        if lhs > lhs_max:
            lhs_max = lhs
    require(
        lhs_max <= rhs + 1e-12 * max(rhs, 1.0),
        f"AM-GM bound violated: lhs={lhs_max:.6e} > rhs={rhs:.6e}",
    )
    return {
        "a_val": a_val,
        "mean_eig": mean_eig,
        "min_filter": min(filts),
        "max_filter": max(filts),
        "amgm_lhs_max": lhs_max,
        "amgm_rhs_bound": rhs,
    }


# ---------------------------------------------------------------------------
# 2. Exact FP64 PyTorch WT-NREM Filter & Frobenius-Matched RandSpecNull
# ---------------------------------------------------------------------------


def wt_nrem_filter_matrix_torch(
    h_gram: Any,
    *,
    alpha_rel: float,
    gamma: float,
) -> Tuple[Any, Dict[str, float]]:
    """Compute exact FP64 filter M = I_d - (1 - gamma) * a * (H_V + a * I_d)^{-1}."""
    import torch

    require(alpha_rel >= 0.0 and math.isfinite(alpha_rel), f"Bad alpha_rel={alpha_rel}")
    require(0.0 <= gamma <= 1.0 and math.isfinite(gamma), f"Bad gamma={gamma}")
    h64 = h_gram.detach().to(dtype=torch.float64)
    h64 = 0.5 * (h64 + h64.t())
    d = int(h64.shape[0])
    require(h64.shape == (d, d) and d >= 1, f"Bad Gram shape: {tuple(h64.shape)}")

    evals, evecs = torch.linalg.eigh(h64)
    evals = evals.clamp(min=0.0)
    h_psd = (evecs * evals.unsqueeze(0)) @ evecs.t()
    mean_eig = float(evals.mean().item())
    a_val = float(alpha_rel) * max(mean_eig, 1e-12)
    eye = torch.eye(d, dtype=torch.float64, device=h64.device)

    if alpha_rel == 0.0 or gamma == 1.0 or mean_eig <= 0.0:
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
            "eff_rank_ratio": 0.0,
        }

    filt = (evals + float(gamma) * a_val) / (evals + a_val)
    m_mat = (evecs * filt.unsqueeze(0)) @ evecs.t()
    m_mat = 0.5 * (m_mat + m_mat.t())

    amgm_lhs = float((evals * ((1.0 - filt) ** 2)).max().item())
    amgm_rhs = 0.25 * ((1.0 - float(gamma)) ** 2) * a_val
    require(
        amgm_lhs <= amgm_rhs + 1e-12 * max(amgm_rhs, 1.0),
        f"AM-GM violated: lhs={amgm_lhs:.6e} > rhs={amgm_rhs:.6e}",
    )

    var_res = float(torch.linalg.norm((m_mat - eye) @ h_psd + a_val * (m_mat - float(gamma) * eye)).item())
    var_scale = max(float(torch.linalg.norm(h_psd).item()) + a_val * math.sqrt(float(d)), 1e-12)
    var_rel = var_res / var_scale
    require(var_rel <= 1e-9, f"Variational optimality residual too large: {var_rel:.3e}")

    # Participation ratio / effective rank fraction
    e_sum = float(evals.sum().item())
    e_sq_sum = float((evals * evals).sum().item())
    eff_rank = ((e_sum * e_sum) / max(e_sq_sum, 1e-30)) if e_sum > 0.0 else 0.0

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
        "eff_rank_ratio": eff_rank / float(d),
    }


def apply_wt_nrem_to_weight_torch(
    w_mat: Any,
    h_gram: Any,
    *,
    alpha_rel: float,
    gamma: float,
    mode: str = "wt_nrem",
    null_seed: int = 1337,
) -> Tuple[Any, Dict[str, float]]:
    """Apply right-subspace WT-NREM (or Frobenius-matched Haar RandSpecNull) to W [out, in]."""
    import torch

    require(mode in ("wt_nrem", "rand_spec_null"), f"Unsupported mode: {mode!r}")
    require(w_mat.ndim == 2, f"Expected 2D weight matrix, got {tuple(w_mat.shape)}")
    orig_dtype = w_mat.dtype
    dev = w_mat.device
    w64 = w_mat.detach().to(device=dev, dtype=torch.float64)
    h64 = h_gram.detach().to(device=dev, dtype=torch.float64)
    h64 = 0.5 * (h64 + h64.t())
    d = int(w64.shape[1])
    require(h64.shape == (d, d), f"Gram shape {tuple(h64.shape)} != ({d}, {d})")

    m_wt, diag = wt_nrem_filter_matrix_torch(h64, alpha_rel=alpha_rel, gamma=gamma)
    eye = torch.eye(d, dtype=torch.float64, device=dev)

    w_norm_sq = max(float((w64 * w64).sum().item()), 1e-30)
    dw_wt = w64 @ (m_wt - eye)
    wt_pert_sq = max(float((dw_wt * dw_wt).sum().item()), 0.0)
    wt_cal_drift = max(float(torch.sum(dw_wt * (dw_wt @ h64)).item()), 0.0)

    if mode == "wt_nrem":
        m_use = m_wt
    else:
        evals_f, _ = torch.linalg.eigh(m_wt)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(null_seed) & 0x7FFFFFFF)
        g_mat = torch.randn((d, d), generator=gen, dtype=torch.float64)
        q_rand, r_rand = torch.linalg.qr(g_mat)
        signs = torch.sign(torch.diag(r_rand))
        signs = torch.where(signs == 0.0, torch.ones_like(signs), signs)
        q_rand = (q_rand * signs.unsqueeze(0)).to(device=dev)
        m_raw = (q_rand * evals_f.unsqueeze(0)) @ q_rand.t()
        m_raw = 0.5 * (m_raw + m_raw.t())
        dw_raw = w64 @ (m_raw - eye)
        raw_pert_sq = max(float((dw_raw * dw_raw).sum().item()), 0.0)
        if wt_pert_sq > 0.0 and raw_pert_sq > 1e-30:
            c_match = math.sqrt(wt_pert_sq / raw_pert_sq)
            m_use = eye + c_match * (m_raw - eye)
        else:
            m_use = eye

    w_new64 = w64 @ m_use
    dw_use = w_new64 - w64
    use_pert_sq = max(float((dw_use * dw_use).sum().item()), 0.0)
    use_cal_drift = max(float(torch.sum(dw_use * (dw_use @ h64)).item()), 0.0)

    if mode == "rand_spec_null" and wt_pert_sq > 1e-24:
        rel_frob_gap = abs(math.sqrt(use_pert_sq) - math.sqrt(wt_pert_sq)) / math.sqrt(wt_pert_sq)
        require(rel_frob_gap <= 1e-9, f"RandSpecNull Frobenius match failed: gap={rel_frob_gap:.3e}")

    out_diag = {
        **diag,
        "rel_pert_frob": math.sqrt(use_pert_sq / w_norm_sq),
        "wt_rel_pert_frob": math.sqrt(wt_pert_sq / w_norm_sq),
        "cal_drift_sq": use_cal_drift,
        "wt_cal_drift_sq": wt_cal_drift,
    }
    return w_new64.to(device=dev, dtype=orig_dtype).contiguous(), out_diag


def verify_usws_selftest(seed: int = 20261214) -> Dict[str, Any]:
    """CPU self-test verifying AM-GM bound, variational residual, and Frobenius-matched null."""
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    x = torch.randn((256, 32), generator=gen, dtype=torch.float64)
    # Construct skewed spectrum (strong low-rank signal + small isotropic noise)
    x[:, :6] *= 5.0
    x[:, 6:] *= 0.25
    h_gram = (x.t() @ x) / float(x.shape[0])
    w = torch.randn((48, 32), generator=gen, dtype=torch.float64) * 0.1

    _, d_wt = apply_wt_nrem_to_weight_torch(w, h_gram, alpha_rel=0.05, gamma=0.70, mode="wt_nrem")
    _, d_null = apply_wt_nrem_to_weight_torch(
        w, h_gram, alpha_rel=0.05, gamma=0.70, mode="rand_spec_null", null_seed=seed + 1
    )
    # WT-NREM must incur strictly lower calibration drift than Frobenius-matched RandSpecNull!
    require(
        d_wt["cal_drift_sq"] < d_null["cal_drift_sq"],
        f"WT-NREM cal drift ({d_wt['cal_drift_sq']}) did not beat RandSpecNull ({d_null['cal_drift_sq']})",
    )
    frob_gap = abs(d_wt["rel_pert_frob"] - d_null["rel_pert_frob"])
    require(frob_gap <= 1e-10, f"Frobenius match gap {frob_gap}")
    return {
        "variational_res_rel": d_wt["variational_res_rel"],
        "amgm_lhs_max": d_wt["amgm_lhs_max"],
        "amgm_rhs_bound": d_wt["amgm_rhs_bound"],
        "wt_cal_drift_sq": d_wt["cal_drift_sq"],
        "null_cal_drift_sq": d_null["cal_drift_sq"],
        "drift_ratio_null_over_wt": d_null["cal_drift_sq"] / max(d_wt["cal_drift_sq"], 1e-30),
    }
