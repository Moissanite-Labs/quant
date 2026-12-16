#!/usr/bin/env python3
"""Build, head-to-head verify (v1 -> v2), cold-reload audit, and stage SiliNanbeige-4.3-3B-v2.

Compounds verified breakthroughs directly onto parent flagship
`ahrazzle/Nanbeige4.3-3B-DualLoop-PCWSC-DRQ-4bit` (rev 71b4ecaa68):
  - Weight-level H-orthogonal REM(eps=0.30, k=64) (tested head-to-head via BOTH
    Route A [cumulative REM -> 1-pass PC-WSC+DRQ 4-bit, 0 extra bytes/FLOPs] and
    Route B [frozen v1 packed weights + factorized post-quant V_REM, bit-exact v1 base],
    each against a matched rank-64 orthogonal null V_rand_REM; zero pre-quant WT-NREM!)
  - Zero-parameter runtime SchmittMultiBandLoopGuard (dual-threshold hysteresis,
    zero-waste identity pass below theta_high, dwell-locked contractive Loop-2 damping)

Supports `--cpu-selftest` (local CPU, CUDA_VISIBLE_DEVICES="", <200 MiB RAM) and
`--run-full` (HF Cloud l4x1). Fail-closed release gates; zero bare asserts; 10 Hz NVML.
"""

from __future__ import annotations

import os

os.environ["USE_HUB_KERNELS"] = "0"
os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
os.environ["HF_HUB_DISABLE_KERNEL_DOWNLOAD"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v2_eval_common import (  # noqa: E402
    ALL_LAYER_LINEARS,
    EXPECTED_ORIG_WEIGHTS_SHA,
    EXPECTED_WT2_TRAIN_SHA,
    EXPECTED_WT2_VAL_SHA,
    NVMLMonitor,
    SITE_HOOK_LINEAR,
    SITE_PROTECTED_RANKS,
    SITE_TO_LINEARS,
    SITES_ORDER,
    UPSTREAM_MODEL_ID,
    V1_PARENT_MODEL_ID,
    V1_PARENT_REVISION,
    WT2_TRAIN_PARQUET,
    WT2_VAL_PARQUET,
    build_dream_datasets,
    calibrate_schmitt_guard_config,
    eval_dream_and_adv_sensitivity,
    eval_exact_prompts,
    eval_lm_split_with_refs,
    eval_schmitt_clean_and_adv_suite,
    evaluate_release_gates,
    forward_with_optional_embed_override,
    get_submodule_by_path,
    load_c4_val_chunks,
    load_wt2_chunks,
    require,
    run_oscillating_chattering_stress_test,
    sha256_decoder_linears,
    sha256_file,
    sha256_tensor,
    utc_now_iso,
    write_strict_json,
)

T0_WALL = time.monotonic()


def log(msg: str) -> None:
    dt = time.monotonic() - T0_WALL
    print(f"[SILINANBEIGE-V2 +{dt:7.1f}s] {msg}", flush=True)


def load_local_nanbeige_modules() -> tuple[Any, Any]:
    """Load our local v2 configuration_nanbeige.py and modeling_nanbeige.py inside a synthetic package."""
    import types

    pkg_name = "_local_silinanbeige_v2"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(SCRIPT_DIR)]
    sys.modules[pkg_name] = pkg

    cfg_name = f"{pkg_name}.configuration_nanbeige"
    cfg_spec = importlib.util.spec_from_file_location(cfg_name, str(SCRIPT_DIR / "configuration_nanbeige.py"))
    require(cfg_spec is not None and cfg_spec.loader is not None, "Missing local configuration_nanbeige.py")
    cfg_mod = importlib.util.module_from_spec(cfg_spec)
    sys.modules[cfg_name] = cfg_mod
    cfg_spec.loader.exec_module(cfg_mod)

    mod_name = f"{pkg_name}.modeling_nanbeige"
    mod_spec = importlib.util.spec_from_file_location(mod_name, str(SCRIPT_DIR / "modeling_nanbeige.py"))
    require(mod_spec is not None and mod_spec.loader is not None, "Missing local modeling_nanbeige.py")
    mdl_mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_name] = mdl_mod
    mod_spec.loader.exec_module(mdl_mod)
    return cfg_mod, mdl_mod


# ---------------------------------------------------------------------------
# Exact Symmetric Upper-Triangle Packing, Fast REM Subspace, & PC-WSC+DRQ
# ---------------------------------------------------------------------------


def pack_sym_triu(mat: torch.Tensor) -> tuple[torch.Tensor, int]:
    d = int(mat.shape[0])
    idx = torch.triu_indices(d, d, device=mat.device)
    return mat[idx[0], idx[1]].detach().to(device="cpu", dtype=torch.float32).contiguous(), d


def unpack_sym_triu(packed: tuple[torch.Tensor, int], device: torch.device) -> torch.Tensor:
    vec, d = packed
    out = torch.zeros((d, d), dtype=torch.float32, device=device)
    idx = torch.triu_indices(d, d, device=device)
    v_dev = vec.to(device=device, dtype=torch.float32)
    out[idx[0], idx[1]] = v_dev
    out[idx[1], idx[0]] = v_dev
    return out


def compute_fast_protected_subspace(
    hessian: torch.Tensor,
    rank: int,
    seed_int: int,
    n_iter: int = 2,
    oversample: int = 0,
) -> tuple[torch.Tensor, float]:
    """Fast randomized subspace iteration for top-r orthonormal calibration basis U_T."""
    h_sym = 0.5 * (hessian.float() + hessian.float().t())
    d = int(h_sym.shape[0])
    device = h_sym.device
    r_use = min(int(rank), max(1, d - 16))
    require(r_use > 0, f"Invalid protected rank {r_use} for d={d}")
    l_dim = min(d, r_use + int(oversample))

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed_int))
    omega = torch.randn((d, l_dim), generator=gen, dtype=torch.float32).to(device)
    q, _ = torch.linalg.qr(torch.matmul(h_sym, omega), mode="reduced")
    for _ in range(n_iter):
        y = torch.matmul(h_sym, q)
        q, _ = torch.linalg.qr(y, mode="reduced")

    if l_dim > r_use:
        hq = torch.matmul(h_sym, q)
        b_mat = 0.5 * (torch.matmul(q.t(), hq) + torch.matmul(q.t(), hq).t())
        _evals_asc, evecs_asc = torch.linalg.eigh(b_mat)
        top_v = torch.flip(evecs_asc, dims=[1])[:, :r_use]
        u_t, _ = torch.linalg.qr(torch.matmul(q, top_v), mode="reduced")
        del hq, b_mat, evecs_asc, top_v
    else:
        u_t = q

    tr_total = float(torch.diag(h_sym).double().sum().item())
    hu = torch.matmul(h_sym, u_t)
    tr_cap = float(torch.sum(u_t * hu).double().item())
    del hu, q, omega
    return u_t, min(1.0, max(0.0, tr_cap / max(tr_total, 1e-12)))


def compute_fast_rem_subspace_from_activations(
    x2_dream: torch.Tensor,
    u_tagged: torch.Tensor,
    hessian: torch.Tensor,
    max_k: int = 64,
    null_seed: int = 12345,
    n_iter: int = 6,
    oversample: int = 48,
) -> dict[str, Any]:
    """Fast randomized top-k REM subspace V_REM in U_T^perp + matched orthogonal null V_rand_REM."""
    n_tok, d = int(x2_dream.shape[0]), int(x2_dream.shape[1])
    device = x2_dream.device
    ut = u_tagged.to(device=device, dtype=torch.float32)
    r_tagged = int(ut.shape[1])
    r_perp = d - r_tagged
    require(r_perp >= 4, f"Insufficient orthogonal dimension r_perp={r_perp}")

    x2_c = x2_dream.float() - x2_dream.float().mean(dim=0, keepdim=True)
    tr_raw = float((x2_c * x2_c).sum().double().item() / max(n_tok, 1))

    x2_perp = x2_c - torch.matmul(torch.matmul(x2_c, ut), ut.t())
    x2_perp = x2_perp - torch.matmul(torch.matmul(x2_perp, ut), ut.t())
    tr_perp = float((x2_perp * x2_perp).sum().double().item() / max(n_tok, 1))

    p_dim = min(r_perp, n_tok, int(max_k) + int(oversample))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(null_seed))
    g_init = torch.randn((d, p_dim), generator=gen, dtype=torch.float32).to(device)
    g_init = g_init - torch.matmul(ut, torch.matmul(ut.t(), g_init))
    q, _ = torch.linalg.qr(g_init, mode="reduced")

    for _ in range(n_iter):
        y = torch.matmul(x2_perp, q)
        z = torch.matmul(x2_perp.t(), y)
        z = z - torch.matmul(ut, torch.matmul(ut.t(), z))
        q, _ = torch.linalg.qr(z, mode="reduced")

    b_mat = torch.matmul(x2_perp, q)
    s_small = torch.matmul(b_mat.t(), b_mat) / float(n_tok)
    s_small = 0.5 * (s_small + s_small.t())
    evals_asc, evecs_asc = torch.linalg.eigh(s_small)
    evals = torch.flip(evals_asc, dims=[0]).clamp_min(0.0)
    evecs = torch.flip(evecs_asc, dims=[1])

    lam_thresh = max(1e-10, float(evals[0].item()) * 1e-7) if evals.numel() > 0 else 1e-10
    n_pos = int((evals > lam_thresh).sum().item())
    k_eff = min(int(max_k), r_perp, n_pos)
    require(k_eff >= 4, f"REM k_eff={k_eff} < 4")

    v_raw = torch.matmul(q, evecs[:, :k_eff])
    v_raw = v_raw - torch.matmul(ut, torch.matmul(ut.t(), v_raw))
    v_rem, _ = torch.linalg.qr(v_raw, mode="reduced")
    v_rem = v_rem - torch.matmul(ut, torch.matmul(ut.t(), v_rem))
    v_rem, _ = torch.linalg.qr(v_rem, mode="reduced")

    orth_leak = float(torch.matmul(ut.t(), v_rem).abs().max().item())
    eye_k = torch.eye(k_eff, dtype=torch.float32, device=device)
    gram_err = float((torch.matmul(v_rem.t(), v_rem) - eye_k).abs().max().item())

    g_rand_p = torch.randn((d, k_eff), generator=gen, dtype=torch.float32).to(device)
    g_rand_p = g_rand_p - torch.matmul(ut, torch.matmul(ut.t(), g_rand_p))
    v_rand_rem, _ = torch.linalg.qr(g_rand_p, mode="reduced")
    v_rand_rem = v_rand_rem - torch.matmul(ut, torch.matmul(ut.t(), v_rand_rem))
    v_rand_rem, _ = torch.linalg.qr(v_rand_rem, mode="reduced")
    rand_orth_leak = float(torch.matmul(ut.t(), v_rand_rem).abs().max().item())

    h_sym = 0.5 * (hessian.float() + hessian.float().t())
    tr_h = max(float(torch.diag(h_sym).double().sum().item()), 1e-12)
    cal_leak_rem = float(torch.sum(v_rem * torch.matmul(h_sym, v_rem)).double().item()) / tr_h
    cal_leak_rand_rem = float(torch.sum(v_rand_rem * torch.matmul(h_sym, v_rand_rem)).double().item()) / tr_h

    rem_var = float(((torch.matmul(x2_perp, v_rem)) ** 2).sum().double().item() / max(n_tok, 1))
    rand_var = float(((torch.matmul(x2_perp, v_rand_rem)) ** 2).sum().double().item() / max(n_tok, 1))

    return {
        "v_rem": v_rem.detach().cpu(),
        "v_rand_rem": v_rand_rem.detach().cpu(),
        "k_eff": int(k_eff),
        "r_perp": int(r_perp),
        "perp_trace_frac": round(tr_perp / max(tr_raw, 1e-12), 6),
        "rem_var_frac": round(min(1.0, rem_var / max(tr_perp, 1e-12)), 6),
        "rand_var_frac": round(min(1.0, rand_var / max(tr_perp, 1e-12)), 6),
        "v_rem_orth_leak": float(orth_leak),
        "v_rem_gram_err": float(gram_err),
        "v_rand_rem_orth_leak": float(rand_orth_leak),
        "cal_energy_leak_rem": float(cal_leak_rem),
        "cal_energy_leak_rand_rem": float(cal_leak_rand_rem),
    }


def build_pcwsc_chol(hessian: torch.Tensor, a_rel: float = 0.15) -> tuple[torch.Tensor | None, float]:
    cols = hessian.shape[0]
    device = hessian.device
    h = 0.5 * (hessian.float() + hessian.float().t())
    mean_diag = float(torch.diag(h).mean().item())
    if not math.isfinite(mean_diag) or mean_diag <= 1e-12:
        return None, 0.0
    ridge = a_rel * mean_diag
    idx = torch.arange(cols, device=device)
    for mult in (1.0, 2.0, 10.0, 50.0):
        try:
            h_d = h.clone()
            h_d[idx, idx] += mult * ridge
            l_mat = torch.linalg.cholesky(h_d)
            h_inv = torch.cholesky_inverse(l_mat)
            chol = torch.linalg.cholesky(h_inv, upper=True)
            return chol, mult * a_rel
        except RuntimeError:
            continue
    return None, 0.0


def pcwsc_symmetric_from_chol(
    w: torch.Tensor,
    chol: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = w.dtype
    wf = w.detach().float().clone()
    rows, cols = wf.shape
    qmax = float((1 << (bits - 1)) - 1)
    q_out = torch.empty_like(wf)
    scales = torch.empty((rows, cols // group_size), dtype=torch.float32, device=w.device)

    for i1 in range(0, cols, group_size):
        i2 = min(i1 + group_size, cols)
        cnt = i2 - i1
        w_blk = wf[:, i1:i2].clone()
        q_blk = torch.empty_like(w_blk)
        err_blk = torch.empty_like(w_blk)
        hinv_blk = chol[i1:i2, i1:i2]
        hinv_diag_list = torch.diagonal(hinv_blk).detach().cpu().tolist()

        sc = (
            (w_blk.abs().amax(dim=-1) / qmax)
            .clamp_min(1e-8)
            .to(torch.float16)
            .float()
            .clamp_min(1e-7)
        )
        scales[:, i1 // group_size] = sc

        for j in range(cnt):
            wj = w_blk[:, j]
            qj = torch.round(wj / sc).clamp(-qmax, qmax) * sc
            q_blk[:, j] = qj
            d = float(hinv_diag_list[j])
            if abs(d) < 1e-8:
                d = 1e-8 if d >= 0.0 else -1e-8
            err = (wj - qj) / d
            err_blk[:, j] = err
            if j + 1 < cnt:
                w_blk[:, j + 1 :] -= err.unsqueeze(1) * hinv_blk[j, j + 1 :].unsqueeze(0)

        q_out[:, i1:i2] = q_blk
        if i2 < cols:
            wf[:, i2:] -= torch.matmul(err_blk, chol[i1:i2, i2:])

    return q_out.to(orig_dtype), scales


def worst_direction_rayleigh(delta: torch.Tensor, l_c: torch.Tensor, n_iter: int = 14) -> tuple[float, torch.Tensor]:
    cols = l_c.shape[0]
    z = torch.ones((cols, 1), dtype=delta.dtype, device=delta.device)
    z = z / z.norm().clamp_min(1e-12)
    l_ct = l_c.t()
    for _ in range(n_iter):
        u = torch.linalg.solve_triangular(l_ct, z, upper=True)
        p = torch.matmul(delta, u)
        p = p / p.norm().clamp_min(1e-12)
        rhs = torch.matmul(delta.t(), p)
        z = torch.linalg.solve_triangular(l_c, rhs, upper=False)
        z = z / z.norm().clamp_min(1e-12)
    u = torch.linalg.solve_triangular(l_ct, z, upper=True).squeeze(1)
    du = torch.matmul(delta, u)
    return float(torch.dot(du, du).item()), u


def build_tikhonov_factor(hessian: torch.Tensor, beta: float = 0.10) -> tuple[torch.Tensor, torch.Tensor]:
    cols = hessian.shape[0]
    device = hessian.device
    h = 0.5 * (hessian.float() + hessian.float().t())
    mean_diag = float(torch.diag(h).mean().item())
    require(math.isfinite(mean_diag) and mean_diag > 1e-12, f"Invalid Hessian mean_diag={mean_diag}")
    h_norm = h / mean_diag
    c_mat = (1.0 - beta) * h_norm
    idx = torch.arange(cols, device=device)
    c_mat[idx, idx] += beta
    l_c = torch.linalg.cholesky(c_mat)
    return h_norm, l_c


def drq_refine_symmetric(
    w: torch.Tensor,
    q_init: torch.Tensor,
    scales: torch.Tensor,
    h_norm: torch.Tensor,
    l_c: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    alpha: float = 0.30,
    max_rounds: int = 3,
    max_cal_inc: float = 0.03,
    top_k_per_row: int = 8,
    power_iters: int = 14,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    wf = w.detach().float()
    rows, cols = wf.shape
    qmax = float((1 << (bits - 1)) - 1)
    sc_full = scales.repeat_interleave(group_size, dim=1)[:, :cols]
    q_cur = torch.round(q_init.detach().float() / sc_full).clamp(-qmax, qmax) * sc_full
    h_diag = torch.diag(h_norm)

    d0 = q_cur - wf
    dh_cur = torch.matmul(d0, h_norm)
    l0 = float(torch.sum(dh_cur * d0).item())
    lam0, u_cur = worst_direction_rayleigh(d0, l_c, n_iter=power_iters)
    obj0 = l0 + alpha * lam0

    l_cur, lam_cur, obj_cur = l0, lam0, obj0
    accepted_rounds = 0
    total_rows_updated = 0
    total_pairs_used = 0

    for _round in range(max_rounds):
        d_cur = q_cur - wf
        if _round > 0:
            dh_cur = torch.matmul(d_cur, h_norm)
        du = torch.matmul(d_cur, u_cur)
        grad = dh_cur + alpha * torch.outer(du, u_cur)
        a_col = h_diag + alpha * (u_cur * u_cur)

        q_int = torch.round(q_cur / sc_full)
        valid_p = (q_int + 1.0) <= (qmax + 1e-4)
        valid_m = (q_int - 1.0) >= (-qmax - 1e-4)
        sc_sq = sc_full * sc_full
        a_sc_sq = a_col.unsqueeze(0) * sc_sq
        two_g_sc = 2.0 * grad * sc_full

        dj_p = torch.where(valid_p, two_g_sc + a_sc_sq, torch.full_like(two_g_sc, 1e30))
        dj_m = torch.where(valid_m, -two_g_sc + a_sc_sq, torch.full_like(two_g_sc, 1e30))

        take_p = dj_p <= dj_m
        dj_best = torch.where(take_p, dj_p, dj_m)
        step_best = torch.where(take_p, sc_full, -sc_full)

        top_vals, top_cols = torch.topk(-dj_best, k=top_k_per_row, dim=1)
        top_dj = -top_vals
        top_step = torch.gather(step_best, 1, top_cols)

        best_dec = -top_dj[:, 0]
        best_c1 = top_cols[:, 0].clone()
        best_s1 = top_step[:, 0].clone()
        best_is_pair = torch.zeros(rows, dtype=torch.bool, device=wf.device)
        best_c2 = torch.zeros(rows, dtype=torch.long, device=wf.device)
        best_s2 = torch.zeros(rows, dtype=wf.dtype, device=wf.device)

        u_top = u_cur[top_cols]
        for a_idx in range(top_k_per_row):
            ca = top_cols[:, a_idx]
            sa = top_step[:, a_idx]
            dja = top_dj[:, a_idx]
            ua = u_top[:, a_idx]
            for b_idx in range(a_idx + 1, top_k_per_row):
                cb = top_cols[:, b_idx]
                sb = top_step[:, b_idx]
                djb = top_dj[:, b_idx]
                ub = u_top[:, b_idx]
                cross = h_norm[ca, cb] + alpha * ua * ub
                pair_dec = -(dja + djb + 2.0 * cross * sa * sb)
                better = pair_dec > best_dec
                best_dec = torch.where(better, pair_dec, best_dec)
                best_c1 = torch.where(better, ca, best_c1)
                best_s1 = torch.where(better, sa, best_s1)
                best_c2 = torch.where(better, cb, best_c2)
                best_s2 = torch.where(better, sb, best_s2)
                best_is_pair = best_is_pair | better

        pos_rows = torch.nonzero(best_dec > 0.0, as_tuple=False).squeeze(1)
        if pos_rows.numel() == 0:
            break
        order = torch.argsort(best_dec[pos_rows], descending=True)
        ranked_rows = pos_rows[order]

        row_ids = ranked_rows
        c1, s1 = best_c1[row_ids], best_s1[row_ids]
        is_pair, c2, s2 = best_is_pair[row_ids], best_c2[row_ids], best_s2[row_ids]
        dl_cal = 2.0 * dh_cur[row_ids, c1] * s1 + h_diag[c1] * (s1 * s1)
        if bool(is_pair.any().item()):
            dl_pair_extra = 2.0 * dh_cur[row_ids, c2] * s2 + h_diag[c2] * (s2 * s2) + 2.0 * h_norm[c1, c2] * s1 * s2
            dl_cal = torch.where(is_pair, dl_cal + dl_pair_extra, dl_cal)
        cum_dl_cal = torch.cumsum(dl_cal.double(), dim=0)

        n_pos = int(ranked_rows.numel())
        best_cand = None
        best_cand_obj, best_cand_l, best_cand_lam, best_cand_u = obj_cur, l_cur, lam_cur, u_cur
        best_cnt, best_pair_cnt = 0, 0
        tested: set[int] = set()
        for frac in (1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0):
            cnt = max(1, int(round(frac * n_pos)))
            if cnt in tested:
                continue
            tested.add(cnt)
            l_cand = l_cur + float(cum_dl_cal[cnt - 1].item())
            if l_cand > l0 * (1.0 + max_cal_inc):
                continue
            sel = ranked_rows[:cnt]
            q_try = q_cur.clone()
            q_try[sel, best_c1[sel]] += best_s1[sel]
            pair_sel = sel[best_is_pair[sel]]
            if pair_sel.numel() > 0:
                q_try[pair_sel, best_c2[pair_sel]] += best_s2[pair_sel]
            d_try = q_try - wf
            lam_t, u_t = worst_direction_rayleigh(d_try, l_c, n_iter=power_iters)
            obj_t = l_cand + alpha * lam_t
            if obj_t < best_cand_obj:
                best_cand_obj, best_cand, best_cand_l, best_cand_lam, best_cand_u = obj_t, q_try, l_cand, lam_t, u_t
                best_cnt, best_pair_cnt = cnt, int(pair_sel.numel())

        if best_cand is None:
            break
        q_cur, l_cur, lam_cur, obj_cur, u_cur = best_cand, best_cand_l, best_cand_lam, best_cand_obj, best_cand_u
        accepted_rounds += 1
        total_rows_updated += best_cnt
        total_pairs_used += best_pair_cnt

    q_int_final = torch.round(q_cur / sc_full).clamp(-qmax, qmax).to(torch.int8)
    stats = {
        "cal_mse_rel_delta": round((l_cur - l0) / max(l0, 1e-12), 6),
        "rayleigh_lmax_rel_delta": round((lam_cur - lam0) / max(lam0, 1e-12), 6),
        "drq_obj_rel_delta": round((obj_cur - obj0) / max(obj0, 1e-12), 6),
        "accepted_rounds": accepted_rounds,
        "rows_updated": total_rows_updated,
        "pair_updates": total_pairs_used,
    }
    return q_cur.to(w.dtype), q_int_final, stats


def pack_sym_int4(q_int: torch.Tensor) -> torch.Tensor:
    out_f, in_f = q_int.shape
    u = (q_int.to(torch.int16).clamp(-7, 7) + 8).to(torch.uint8).contiguous()
    u_pairs = u.view(out_f, in_f // 2, 2)
    return ((u_pairs[..., 0] & 0x0F) | ((u_pairs[..., 1] & 0x0F) << 4)).contiguous()


def set_submodule_by_path(layer: nn.Module, rel_path: str, new_mod: nn.Module) -> None:
    parts = rel_path.split(".")
    parent: Any = layer
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


# ---------------------------------------------------------------------------
# Local CPU Selftest (Zero GPU, <200 MiB RAM)
# ---------------------------------------------------------------------------


def run_cpu_selftest() -> None:
    log("Running local CPU selftest (zero GPU, <200 MiB RAM)...")
    cfg_mod, mdl_mod = load_local_nanbeige_modules()
    NanbeigeConfig = cfg_mod.NanbeigeConfig
    NanbeigeForCausalLM = mdl_mod.NanbeigeForCausalLM
    SymInt4Linear = mdl_mod.SymInt4Linear
    REMInputProjector = mdl_mod.REMInputProjector
    SchmittMultiBandLoopGuard = mdl_mod.SchmittMultiBandLoopGuard
    run_schmitt_state_machine = mdl_mod.run_schmitt_state_machine

    torch.manual_seed(42)

    # 1. SymInt4Linear pack/unpack round-trip exactness
    w_test = torch.randn((128, 256), dtype=torch.float32)
    h_syn = torch.eye(256, dtype=torch.float32) + 0.05 * torch.randn((256, 256), dtype=torch.float32)
    h_syn = torch.matmul(h_syn.t(), h_syn) / 256.0
    chol, _ = build_pcwsc_chol(h_syn, a_rel=0.15)
    require(chol is not None, "PC-WSC chol failed in selftest")
    q_w, sc = pcwsc_symmetric_from_chol(w_test, chol, bits=4, group_size=128)
    h_norm, l_c = build_tikhonov_factor(h_syn, beta=0.10)
    q_ref, q_int, _ = drq_refine_symmetric(w_test, q_w, sc, h_norm, l_c, bits=4, group_size=128, max_rounds=2)
    packed = pack_sym_int4(q_int)
    sym_mod = SymInt4Linear(in_features=256, out_features=128, group_size=128, bias=False)
    sym_mod.qweight.copy_(packed)
    sym_mod.scales.copy_(sc.to(torch.float16))
    x_in = torch.randn((2, 4, 256), dtype=torch.float32)
    y_packed = sym_mod(x_in)
    y_ref = torch.matmul(x_in, q_ref.t())
    pack_err = float((y_packed - y_ref).abs().max().item())
    require(pack_err < 1e-4, f"SymInt4Linear pack/unpack err too high: {pack_err}")
    log(f"  [1/6] SymInt4Linear PC-WSC+DRQ pack/unpack round-trip PASS (max_err={pack_err:.2e})")

    # 2. REM subspace orthogonality & factorized input projector algebraic identity
    u_t, tr_cap = compute_fast_protected_subspace(h_syn, rank=64, seed_int=101, n_iter=2, oversample=0)
    # Plant a strong off-manifold spike in U_T^perp
    raw_dir = torch.randn((256, 16), dtype=torch.float32)
    raw_dir = raw_dir - torch.matmul(u_t, torch.matmul(u_t.t(), raw_dir))
    raw_dir, _ = torch.linalg.qr(raw_dir, mode="reduced")
    x2_dream = torch.matmul(torch.randn((192, 16)) * 5.0, raw_dir.t()) + torch.randn((192, 256)) * 0.2
    rem_res = compute_fast_rem_subspace_from_activations(x2_dream, u_t, h_syn, max_k=16, null_seed=202, n_iter=4, oversample=16)
    require(rem_res["v_rem_orth_leak"] < 1e-5, f"REM orth leak too large: {rem_res['v_rem_orth_leak']}")
    require(rem_res["v_rem_gram_err"] < 1e-5, f"REM gram err too large: {rem_res['v_rem_gram_err']}")
    require(rem_res["rem_var_frac"] > rem_res["rand_var_frac"] * 3.0, "REM failed to beat random orthogonal null on planted spike")

    v_rem = rem_res["v_rem"]
    eps_rem = 0.30
    proj = REMInputProjector(in_features=256, rank=16, eps=eps_rem)
    proj.rem_v.copy_(v_rem.to(torch.float16))
    w_folded = q_ref - eps_rem * torch.matmul(torch.matmul(q_ref, v_rem), v_rem.t())
    y_route_a_eq = torch.matmul(x_in, w_folded.t())
    y_route_b_eq = sym_mod(proj(x_in))
    rem_eq_err = float((y_route_a_eq - y_route_b_eq).abs().max().item())
    require(rem_eq_err < 5e-3, f"REM factorized identity err too high: {rem_eq_err}")
    log(
        f"  [2/6] REM H-orthogonality + factorized identity PASS "
        f"(orth_leak={rem_res['v_rem_orth_leak']:.2e}, var={rem_res['rem_var_frac']:.3f} vs null={rem_res['rand_var_frac']:.3f}, id_err={rem_eq_err:.2e})"
    )

    # 3. Family 7 Schmitt state machine exact invariants
    sm_clean = run_schmitt_state_machine([0.5, 1.2, 3.9, 4.49, 2.0], theta_high=4.5, theta_low=2.5, dwell_min=2)
    require((not sm_clean["latched_any"]) and sm_clean["flips"] == 0, f"Schmitt clean zero-waste failed: {sm_clean}")
    sm_dwell = run_schmitt_state_machine([1.0, 5.0, 0.1, 0.1], theta_high=4.5, theta_low=2.5, dwell_min=2)
    require(sm_dwell["states"] == [0, 1, 1, 0], f"Schmitt dwell-lock failed: {sm_dwell}")
    chatter = run_oscillating_chattering_stress_test(run_schmitt_state_machine, theta_high=4.5, theta_low=2.5, dwell_min=2, n_osc=16)
    require(chatter["single_thresh_flips"] == 16 and chatter["schmitt_flips"] == 1 and chatter["flip_reduction_pct"] == 93.75, f"Chattering test mismatch: {chatter}")
    threw = False
    try:
        run_schmitt_state_machine([1.0], theta_high=2.5, theta_low=2.5, dwell_min=2)
    except ValueError:
        threw = True
    require(threw, "Schmitt failed to reject theta_high <= theta_low")
    log(f"  [3/6] Family-7 Schmitt state machine PASS (dwell={sm_dwell['states']}, chatter={chatter['single_thresh_flips']}->{chatter['schmitt_flips']} [{chatter['flip_reduction_pct']}%])")

    # 4. Tiny 2-layer Dual-Loop NanbeigeForCausalLM end-to-end Schmitt zero-waste + latching + generate()
    tiny_cfg = NanbeigeConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=256,
        num_loops=2,
        skip_loop_final_norm=False,
        dualloop_int4_config={
            "format": "dualloop-sym-int4-v1",
            "group_size": 128,
            "quantized_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        },
        schmitt_guard_config=None,
    )
    tiny_model = NanbeigeForCausalLM(tiny_cfg).eval()
    # Initialize packed weights non-trivially so hidden states have realistic norms
    for layer in tiny_model.model.layers:
        for rel in ALL_LAYER_LINEARS:
            m = get_submodule_by_path(layer, rel)
            rw = torch.randn((m.out_features, m.in_features), dtype=torch.float32) * 0.04
            g_rw = rw.view(m.out_features, m.in_features // 128, 128)
            sc_rw = g_rw.abs().amax(dim=-1).clamp_min(1e-6) / 7.0
            q_int_rw = torch.round(g_rw / sc_rw.unsqueeze(-1)).clamp(-7, 7).to(torch.int8).view(m.out_features, m.in_features)
            q_mod = SymInt4Linear.from_quantized(q_int_rw, sc_rw, group_size=128)
            m.qweight.copy_(q_mod.qweight)
            m.scales.copy_(q_mod.scales)

    # Calibrate Schmitt guard on 4 clean synthetic chunks (4 x 32)
    clean_cal = torch.randint(1, 128, (4, 32), dtype=torch.long)
    feats_cal: list[list[float]] = []
    with torch.inference_mode():
        for i in range(4):
            embs: list[torch.Tensor] = []
            l_outs: list[torch.Tensor] = []
            n_outs: list[torch.Tensor] = []
            h0 = tiny_model.model.embed_tokens.register_forward_hook(lambda _m, _i, o: embs.append(o.detach()))
            h1 = tiny_model.model.layers[-1].register_forward_hook(lambda _m, _i, o: l_outs.append((o[0] if isinstance(o, tuple) else o).detach()))
            h2 = tiny_model.model.norm.register_forward_hook(lambda _m, _i, o: n_outs.append((o[0] if isinstance(o, tuple) else o).detach()))
            _ = tiny_model.model(input_ids=clean_cal[i : i + 1], use_cache=False)
            h0.remove(); h1.remove(); h2.remove()
            pb, _ = SchmittMultiBandLoopGuard.extract_block_feature_matrix(
                embs[0], l_outs[0], n_outs[0], l_outs[1], n_outs[1], block_size=8, skip_first_token=True
            )
            feats_cal.extend(pb[0])
    arr_c = np.array(feats_cal, dtype=np.float64)
    center_c = [float(np.median(arr_c[:, j][np.isfinite(arr_c[:, j])])) for j in range(4)]
    scale_c = [
        max(
            float(np.max(arr_c[:, j][np.isfinite(arr_c[:, j])]) - center_c[j]),
            float(np.median(np.abs(arr_c[:, j][np.isfinite(arr_c[:, j])] - center_c[j]))),
            1e-4,
        )
        for j in range(4)
    ]
    th_hi = 1.20
    th_lo = round(0.65 * th_hi, 4)
    tiny_model.model.schmitt_guard = SchmittMultiBandLoopGuard({
        "enabled": True,
        "aggregation": "envelope_exceedance",
        "block_size": 8,
        "dwell_min": 2,
        "gamma": 0.35,
        "center": center_c,
        "scale": scale_c,
        "theta_high": th_hi,
        "theta_low": th_lo,
    })

    # Verify REMInputProjector preserves float16 across .to(bfloat16)
    rem_probe = mdl_mod.REMInputProjector(in_features=64, rank=8, eps=0.30).to(dtype=torch.bfloat16)
    require(rem_probe.rem_v.dtype == torch.float16, f"REMInputProjector lost float16: {rem_probe.rem_v.dtype}")

    # Verify exact 0.0 bit-level drift on clean input when unlatched
    with torch.inference_mode():
        tiny_model.model.schmitt_guard.enabled = True
        out_on = tiny_model(input_ids=clean_cal[:1], use_cache=False).logits
        tel_clean = tiny_model.model.last_schmitt_telemetry
        tiny_model.model.schmitt_guard.enabled = False
        out_off = tiny_model(input_ids=clean_cal[:1], use_cache=False).logits
        tiny_model.model.schmitt_guard.enabled = True
    require(not tel_clean["latched_any"], f"Clean selftest input latched unexpectedly: {tel_clean}")
    zero_drift = float((out_on - out_off).abs().max().item())
    require(zero_drift == 0.0, f"Zero-waste invariant violated: drift={zero_drift}")

    # Verify latching + norm-hook count == 2 on period-1 AND period-2 loop-collapse inputs
    rep1_ids = torch.full((1, 48), 7, dtype=torch.long)
    rep2_ids = torch.tensor([[7 if (k % 2 == 0) else 13 for k in range(48)]], dtype=torch.long)
    norm_calls: list[int] = []
    h_chk = tiny_model.model.norm.register_forward_hook(lambda _m, _i, _o: norm_calls.append(1))
    with torch.inference_mode():
        out_rep1_on = tiny_model(input_ids=rep1_ids, use_cache=False).logits
        tel_rep1 = tiny_model.model.last_schmitt_telemetry
        tiny_model.model.schmitt_guard.enabled = False
        out_rep1_off = tiny_model(input_ids=rep1_ids, use_cache=False).logits
        tiny_model.model.schmitt_guard.enabled = True
        _ = tiny_model(input_ids=rep2_ids, use_cache=False).logits
        tel_rep2 = tiny_model.model.last_schmitt_telemetry
    h_chk.remove()
    require(len(norm_calls) == 6, f"Expected 2 norm calls per forward (6 total), got {len(norm_calls)}")
    require(tel_rep1["latched_any"], f"Period-1 repetition input failed to latch: {tel_rep1}")
    require(tel_rep2["latched_any"], f"Period-2 repetition input failed to latch: {tel_rep2}")
    ood_shift = float((out_rep1_on - out_rep1_off).abs().max().item())
    require(ood_shift > 1e-4, f"Latched guard produced no contractive shift: {ood_shift}")

    # Verify incremental KV-cache generate() works cleanly + prev_u cache stays CPU-resident
    with torch.inference_mode():
        gen_out = tiny_model.generate(
            input_ids=clean_cal[:1, :12],
            max_new_tokens=6,
            do_sample=False,
            use_cache=True,
            pad_token_id=0,
            eos_token_id=255,
        )
    require(int(gen_out.shape[1]) == 18, f"Expected 18 generated total tokens, got {gen_out.shape}")
    g_ref = tiny_model.model.schmitt_guard
    require(
        g_ref._decode_prev_u1 is not None and g_ref._decode_prev_u1.device.type == "cpu",
        "Expected CPU-resident _decode_prev_u1",
    )
    g_ref.reset_state()
    require(g_ref._decode_prev_u1 is None and g_ref._decode_prev_u2 is None, "reset_state() failed to clear prev_u")
    log(
        f"  [4/7] End-to-end Dual-Loop SchmittMultiBandLoopGuard PASS "
        f"(clean_drift={zero_drift}, rep1={tel_rep1['max_score']:.2f}, rep2={tel_rep2['max_score']:.2f}, generate_ok=True)"
    )

    # 5. Verify zero state_dict bytes added by SchmittMultiBandLoopGuard
    sd_keys = list(tiny_model.state_dict().keys())
    require(not any("schmitt" in k for k in sd_keys), f"Unexpected schmitt keys in state_dict: {sd_keys}")
    log(f"  [5/6] Zero-parameter state_dict check PASS (0 schmitt keys in {len(sd_keys)} tensors)")

    # 6. Verify fail-closed release gate logic (pass + all single-gate fail mutants)
    bf16_syn = {"dream_adv": {"adv_pert_l2_over_l1_prenorm": 0.3667, "adv_pert_l2_over_l1_postnorm": 3.6634}}
    v1_syn = {"wt2": {"kld_vs_bf16": 0.193, "schmitt_latched_chunks": 0}, "c4": {"kld_vs_bf16": 0.200, "schmitt_latched_chunks": 0}, "dream_adv": {"dream_amplification_norm": 0.600, "adv_pert_l2_over_l1_prenorm": 0.266, "adv_pert_l2_over_l1_postnorm": 3.890, "adv_pert_gain_l2_over_input": 320.0}, "prompts": {"n_correct": 9, "schmitt_latched_prompts": 0}}
    ok_cand = {"wt2": {"kld_vs_bf16": 0.196, "schmitt_latched_chunks": 0}, "c4": {"kld_vs_bf16": 0.203, "schmitt_latched_chunks": 0}, "dream_adv": {"dream_amplification_norm": 0.540, "adv_pert_l2_over_l1_prenorm": 0.256, "adv_pert_l2_over_l1_postnorm": 3.420, "adv_pert_l2_over_l1_postguard": 3.420, "adv_pert_gain_l2_over_input": 300.0}, "prompts": {"n_correct": 9, "schmitt_latched_prompts": 0}}
    ok_null = {"wt2": {"kld_vs_bf16": 0.196}, "c4": {"kld_vs_bf16": 0.203}, "dream_adv": {"dream_amplification_norm": 0.590, "adv_pert_l2_over_l1_prenorm": 0.264, "adv_pert_l2_over_l1_postnorm": 3.850}, "prompts": {"n_correct": 9}}
    ok_sch = {"held_out_clean_prompts": {"n_latched": 0}, "chattering_stress_test": {"flip_reduction_pct": 93.75, "schmitt_latched_all_steps": True}, "combined_ood_adv_latch": {"latch_rate": 0.90}}
    ok_cold = {"all_within_1e4": True}
    g_pass = evaluate_release_gates(v1_syn, ok_cand, ok_null, bf16_syn, ok_sch, ok_cold)
    require(g_pass["all_pass"], f"Expected synthetic PASS, got {g_pass}")

    # Mutant 1: KLD > +0.010
    bad_kld = json.loads(json.dumps(ok_cand)); bad_kld["wt2"]["kld_vs_bf16"] = 0.205
    require(not evaluate_release_gates(v1_syn, bad_kld, ok_null, bf16_syn, ok_sch, ok_cold)["all_pass"], "KLD mutant not rejected")
    # Mutant 2: DreamAmp reduction < 5%
    bad_dr = json.loads(json.dumps(ok_cand)); bad_dr["dream_adv"]["dream_amplification_norm"] = 0.580
    require(not evaluate_release_gates(v1_syn, bad_dr, ok_null, bf16_syn, ok_sch, ok_cold)["all_pass"], "DreamAmp mutant not rejected")
    # Mutant 3: Null beats candidate
    bad_null = json.loads(json.dumps(ok_null)); bad_null["dream_adv"]["dream_amplification_norm"] = 0.530
    require(not evaluate_release_gates(v1_syn, ok_cand, bad_null, bf16_syn, ok_sch, ok_cold)["all_pass"], "Null dominance mutant not rejected")
    # Mutant 4: AdvPost worse than v1
    bad_adv_post = json.loads(json.dumps(ok_cand)); bad_adv_post["dream_adv"]["adv_pert_l2_over_l1_postnorm"] = 4.050
    require(not evaluate_release_gates(v1_syn, bad_adv_post, ok_null, bf16_syn, ok_sch, ok_cold)["all_pass"], "AdvPost mutant not rejected")
    # Mutant 5: AdvPre worse than BF16
    bad_adv_pre = json.loads(json.dumps(ok_cand)); bad_adv_pre["dream_adv"]["adv_pert_l2_over_l1_prenorm"] = 0.410
    require(not evaluate_release_gates(v1_syn, bad_adv_pre, ok_null, bf16_syn, ok_sch, ok_cold)["all_pass"], "AdvPre vs BF16 mutant not rejected")
    # Mutant 6: Clean FPR > 0
    bad_fpr = json.loads(json.dumps(ok_sch)); bad_fpr["held_out_clean_prompts"]["n_latched"] = 1
    require(not evaluate_release_gates(v1_syn, ok_cand, ok_null, bf16_syn, bad_fpr, ok_cold)["all_pass"], "Clean FPR mutant not rejected")
    # Mutant 7: Cold parity fail
    require(not evaluate_release_gates(v1_syn, ok_cand, ok_null, bf16_syn, ok_sch, {"all_within_1e4": False})["all_pass"], "Cold parity mutant not rejected")
    log("  [6/7] Fail-closed release gate + 7 single-gate kill mutants PASS")

    # 7. Route B end-to-end frozen-v1 + REMInputProjector strict state_dict + hook parity check
    v_map_tiny: dict[tuple[int, str], torch.Tensor] = {}
    for li in range(2):
        for st, din in (("qkv", 256), ("o", 256), ("gateup", 256), ("down", 512)):
            q_orth, _ = torch.linalg.qr(torch.randn((din, 16), dtype=torch.float32), mode="reduced")
            v_map_tiny[(li, st)] = q_orth
    tiny_model.model.schmitt_guard = None
    with torch.inference_mode():
        hooks_t = attach_rem_pre_hooks(tiny_model, v_map_tiny, eps=0.30, device=torch.device("cpu"))
        try:
            logits_hook = tiny_model(input_ids=clean_cal[:1], use_cache=False).logits
        finally:
            for h in hooks_t:
                h.remove()
    tiny_b_cfg = NanbeigeConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=256,
        num_loops=2,
        skip_loop_final_norm=False,
        dualloop_int4_config=tiny_cfg.dualloop_int4_config,
        rem_projection_config={"mode": "factorized_input_v1", "eps": 0.30, "rank": 16, "sites": list(SITES_ORDER), "buffer_dtype": "float16"},
        schmitt_guard_config=None,
    )
    tiny_b_sd = {k: v.clone() for k, v in tiny_model.state_dict().items()}
    for li in range(2):
        tiny_b_sd[f"model.layers.{li}.self_attn.rem_qkv.rem_v"] = v_map_tiny[(li, "qkv")].to(torch.float16).contiguous()
        tiny_b_sd[f"model.layers.{li}.self_attn.rem_o.rem_v"] = v_map_tiny[(li, "o")].to(torch.float16).contiguous()
        tiny_b_sd[f"model.layers.{li}.mlp.rem_gateup.rem_v"] = v_map_tiny[(li, "gateup")].to(torch.float16).contiguous()
        tiny_b_sd[f"model.layers.{li}.mlp.rem_down.rem_v"] = v_map_tiny[(li, "down")].to(torch.float16).contiguous()
    tiny_b = NanbeigeForCausalLM(tiny_b_cfg).eval()
    m_k, u_k = tiny_b.load_state_dict(tiny_b_sd, strict=True)
    require(len(m_k) == 0 and len(u_k) == 0, f"Route B tiny state_dict mismatch: {m_k} / {u_k}")
    with torch.inference_mode():
        logits_mod = tiny_b(input_ids=clean_cal[:1], use_cache=False).logits
    rb_err = float((logits_hook - logits_mod).abs().max().item())
    require(rb_err < 1e-5, f"Route B module vs pre-hook parity failed: {rb_err}")
    log(f"  [7/7] Route B frozen-v1 + REMInputProjector strict load + hook parity PASS (max_err={rb_err:.2e})")
    log("CPU_SELFTEST=PASS")


# ---------------------------------------------------------------------------
# Full HF Cloud L4 Pipeline
# ---------------------------------------------------------------------------


def collect_hessians_and_rem(
    model: nn.Module,
    calib_chunks: torch.Tensor,
    dream_bundle: dict[str, Any],
    device: torch.device,
    hessian_dir: Path,
    nvml: NVMLMonitor,
    seed: int = 42,
    max_k: int = 64,
    layers_per_chunk: int = 4,
) -> tuple[dict[tuple[int, str], torch.Tensor], dict[tuple[int, str], torch.Tensor], dict[str, Any]]:
    shutil.rmtree(hessian_dir, ignore_errors=True)
    hessian_dir.mkdir(parents=True, exist_ok=True)
    num_phys = len(model.model.layers)
    n_seqs, seq_len = calib_chunks.shape
    tok_total = float(n_seqs * seq_len)
    dream_cal = dream_bundle["dream_cal"]
    dream_seq_len = int(dream_bundle["dream_seq_len"])

    v_rem_map: dict[tuple[int, str], torch.Tensor] = {}
    v_rand_rem_map: dict[tuple[int, str], torch.Tensor] = {}
    ut_caps_by_site: dict[str, list[float]] = {st: [] for st in SITES_ORDER}
    max_orth_leak = 0.0
    max_rand_orth_leak = 0.0
    max_gram_err = 0.0
    rem_vars: list[float] = []
    rand_vars: list[float] = []
    cal_leaks_rem: list[float] = []
    cal_leaks_rand: list[float] = []

    for start_l in range(0, num_phys, layers_per_chunk):
        chunk_layers = list(range(start_l, min(start_l + layers_per_chunk, num_phys)))
        accum: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        call_seen: dict[tuple[int, str], int] = {}
        handles = []
        for l_idx in chunk_layers:
            layer = model.model.layers[l_idx]
            for site in SITES_ORDER:
                lin = get_submodule_by_path(layer, SITE_HOOK_LINEAR[site])
                d_in = int(lin.in_features)
                accum[(l_idx, site)] = {
                    "h1": torch.zeros((d_in, d_in), dtype=torch.float32, device=device),
                    "h2": torch.zeros((d_in, d_in), dtype=torch.float32, device=device),
                }
                call_seen[(l_idx, site)] = 0

                def make_pre_hook(li: int, st: str):
                    def _pre(_mod, inputs):
                        x2d = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
                        p_idx = call_seen[(li, st)]
                        call_seen[(li, st)] = p_idx + 1
                        key = "h1" if p_idx == 0 else "h2"
                        accum[(li, st)][key].addmm_(x2d.t(), x2d)
                    return _pre

                handles.append(lin.register_forward_pre_hook(make_pre_hook(l_idx, site)))

        try:
            with torch.inference_mode():
                for s_idx in range(n_seqs):
                    for k in call_seen:
                        call_seen[k] = 0
                    inp = calib_chunks[s_idx : s_idx + 1].to(device)
                    _ = model.model(input_ids=inp, use_cache=False)
                    nvml.add_tokens(seq_len)
                    for k, cnt in call_seen.items():
                        require(cnt == 2, f"Expected 2 loop calls for {k}, got {cnt}")
        finally:
            for hnd in handles:
                hnd.remove()

        h_joint_gpu: dict[tuple[int, str], torch.Tensor] = {}
        for l_idx in chunk_layers:
            h_save: dict[str, tuple[torch.Tensor, int]] = {}
            for site in SITES_ORDER:
                bufs = accum.pop((l_idx, site))
                hj = (0.5 / tok_total) * (bufs.pop("h1") + bufs.pop("h2"))
                hj = 0.5 * (hj + hj.t())
                del bufs
                h_joint_gpu[(l_idx, site)] = hj
                h_save[site] = pack_sym_triu(hj)
            torch.save(h_save, hessian_dir / f"layer_{l_idx:02d}.pt")
            del h_save
        del accum
        torch.cuda.empty_cache()

        # Capture Loop-2 dream_cal activations on the same chunk_layers
        x2_bufs: dict[tuple[int, str], list[torch.Tensor]] = {}
        call_seen_d: dict[tuple[int, str], int] = {}
        handles_d = []
        for l_idx in chunk_layers:
            layer = model.model.layers[l_idx]
            for site in SITES_ORDER:
                lin = get_submodule_by_path(layer, SITE_HOOK_LINEAR[site])
                x2_bufs[(l_idx, site)] = []
                call_seen_d[(l_idx, site)] = 0

                def make_d_hook(li: int, st: str):
                    def _pre(_mod, inputs):
                        p_idx = call_seen_d[(li, st)]
                        call_seen_d[(li, st)] = p_idx + 1
                        if p_idx == 1:
                            x = inputs[0].detach()
                            x2_bufs[(li, st)].append(x.reshape(-1, x.shape[-1]).to(dtype=torch.float32))
                    return _pre

                handles_d.append(lin.register_forward_pre_hook(make_d_hook(l_idx, site)))

        try:
            with torch.inference_mode():
                for item in dream_cal:
                    for k in call_seen_d:
                        call_seen_d[k] = 0
                    forward_with_optional_embed_override(
                        model, item["input_ids"].to(device), override_embeds=item["embeds"]
                    )
                    nvml.add_tokens(dream_seq_len)
                    for k, cnt in call_seen_d.items():
                        require(cnt == 2, f"Dream capture expected 2 calls for {k}, got {cnt}")
        finally:
            for hnd in handles_d:
                hnd.remove()

        for l_idx in chunk_layers:
            for s_idx, site in enumerate(SITES_ORDER):
                hj = h_joint_gpu.pop((l_idx, site))
                x2_cat = torch.cat(x2_bufs.pop((l_idx, site)), dim=0)
                ut_seed = seed * 100003 + l_idx * 97 + s_idx * 13 + 5
                rem_seed = seed * 200003 + l_idx * 101 + s_idx * 17 + 19
                u_t, tr_cap = compute_fast_protected_subspace(
                    hj, rank=SITE_PROTECTED_RANKS[site], seed_int=ut_seed, n_iter=2, oversample=0
                )
                ut_caps_by_site[site].append(tr_cap)
                res = compute_fast_rem_subspace_from_activations(
                    x2_cat, u_t, hj, max_k=max_k, null_seed=rem_seed, n_iter=6, oversample=48
                )
                v_rem_map[(l_idx, site)] = res["v_rem"]
                v_rand_rem_map[(l_idx, site)] = res["v_rand_rem"]
                max_orth_leak = max(max_orth_leak, res["v_rem_orth_leak"])
                max_rand_orth_leak = max(max_rand_orth_leak, res["v_rand_rem_orth_leak"])
                max_gram_err = max(max_gram_err, res["v_rem_gram_err"])
                rem_vars.append(res["rem_var_frac"])
                rand_vars.append(res["rand_var_frac"])
                cal_leaks_rem.append(res["cal_energy_leak_rem"])
                cal_leaks_rand.append(res["cal_energy_leak_rand_rem"])
                del hj, x2_cat, u_t, res
        torch.cuda.empty_cache()
        log(f"  Hessians + REM extracted for layers {chunk_layers[0]}..{chunk_layers[-1]}")

    summary = {
        "n_sites": len(v_rem_map),
        "max_k": int(max_k),
        "ut_mean_trace_cap_by_site": {st: round(float(np.mean(vals)), 6) for st, vals in ut_caps_by_site.items()},
        "max_v_rem_orth_leak": float(f"{max_orth_leak:.3e}"),
        "max_v_rand_rem_orth_leak": float(f"{max_rand_orth_leak:.3e}"),
        "max_v_rem_gram_err": float(f"{max_gram_err:.3e}"),
        "mean_rem_var_frac": round(float(np.mean(rem_vars)), 6),
        "mean_rand_var_frac": round(float(np.mean(rand_vars)), 6),
        "mean_cal_energy_leak_rem": float(f"{float(np.mean(cal_leaks_rem)):.3e}"),
        "mean_cal_energy_leak_rand_rem": float(f"{float(np.mean(cal_leaks_rand)):.3e}"),
    }
    require(max_orth_leak < 1e-4, f"REM orth leak exceeded 1e-4: {max_orth_leak}")
    return v_rem_map, v_rand_rem_map, summary


def attach_rem_pre_hooks(
    model: nn.Module,
    v_map: dict[tuple[int, str], torch.Tensor],
    eps: float,
    device: torch.device,
) -> list[Any]:
    """Attach exact factorized x -> x - eps*(x@V)@V^T forward pre-hooks across all 154 decoder linears."""
    handles = []
    v_dev_cache: dict[tuple[int, str], torch.Tensor] = {}
    for l_idx, layer in enumerate(model.model.layers):
        for site in SITES_ORDER:
            v_fp16 = v_map[(l_idx, site)].to(device=device, dtype=torch.float16).contiguous()
            v_dev_cache[(l_idx, site)] = v_fp16
            for rel in SITE_TO_LINEARS[site]:
                mod = get_submodule_by_path(layer, rel)

                def make_hook(v_mat: torch.Tensor):
                    def _pre(_m, inputs):
                        x = inputs[0]
                        xf = x.to(dtype=v_mat.dtype)
                        delta = torch.matmul(torch.matmul(xf, v_mat), v_mat.t())
                        x_new = x - (eps * delta).to(dtype=x.dtype)
                        return (x_new,) + inputs[1:]
                    return _pre

                handles.append(mod.register_forward_pre_hook(make_hook(v_fp16)))
    return handles


def quantize_route_a_in_place(
    model: nn.Module,
    SymInt4Linear: Any,
    v_map: dict[tuple[int, str], torch.Tensor],
    hessian_dir: Path,
    device: torch.device,
    rem_eps: float = 0.30,
    a_rel: float = 0.15,
    drq_alpha: float = 0.30,
    drq_beta: float = 0.10,
    drq_rounds: int = 3,
    drq_max_cal_inc: float = 0.03,
    group_size: int = 128,
) -> dict[str, Any]:
    """Single-pass cumulative Route A: W' = W(I - eps*V*V^T) -> PC-WSC(a_rel) + DRQ -> SymInt4Linear."""
    t0 = time.monotonic()
    lam_reds: list[float] = []
    cal_dels: list[float] = []
    total_acc_rounds = 0
    n_quant = 0

    for l_idx, layer in enumerate(model.model.layers):
        h_layer = torch.load(hessian_dir / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True)
        for site in SITES_ORDER:
            hj = unpack_sym_triu(h_layer[site], device=device)
            v_mat = v_map[(l_idx, site)].to(device=device, dtype=torch.float32)
            chol, _eff_a = build_pcwsc_chol(hj, a_rel=a_rel)
            require(chol is not None, f"PC-WSC Cholesky failed at L{l_idx}.{site}")
            h_norm, l_c = build_tikhonov_factor(hj, beta=drq_beta)

            for rel in SITE_TO_LINEARS[site]:
                lin = get_submodule_by_path(layer, rel)
                require(isinstance(lin, nn.Linear), f"Expected nn.Linear at L{l_idx}.{rel}")
                w_orig = lin.weight.detach().to(device=device)
                if rem_eps != 0.0:
                    wf = w_orig.float()
                    wt = (wf - rem_eps * torch.matmul(torch.matmul(wf, v_mat), v_mat.t())).to(w_orig.dtype)
                    del wf
                else:
                    wt = w_orig
                q_init, sc = pcwsc_symmetric_from_chol(wt, chol, bits=4, group_size=group_size)
                _q_fin, q_int, st = drq_refine_symmetric(
                    wt,
                    q_init,
                    sc,
                    h_norm,
                    l_c,
                    bits=4,
                    group_size=group_size,
                    alpha=drq_alpha,
                    max_rounds=drq_rounds,
                    max_cal_inc=drq_max_cal_inc,
                )
                packed = pack_sym_int4(q_int)
                sym = SymInt4Linear(
                    in_features=int(lin.in_features),
                    out_features=int(lin.out_features),
                    group_size=group_size,
                    bias=(lin.bias is not None),
                ).to(device=device)
                sym.qweight.copy_(packed)
                sym.scales.copy_(sc.to(dtype=torch.float16))
                if lin.bias is not None and sym.bias is not None:
                    sym.bias.data.copy_(lin.bias.detach())
                set_submodule_by_path(layer, rel, sym)
                lam_reds.append(float(st["rayleigh_lmax_rel_delta"]) * 100.0)
                cal_dels.append(float(st["cal_mse_rel_delta"]) * 100.0)
                total_acc_rounds += int(st["accepted_rounds"])
                n_quant += 1
                del w_orig, wt, q_init, sc, _q_fin, q_int, packed
            del hj, v_mat, chol, h_norm, l_c
        del h_layer
        torch.cuda.empty_cache()

    return {
        "linears_quantized": n_quant,
        "quant_secs": round(time.monotonic() - t0, 2),
        "drq_total_accepted_rounds": total_acc_rounds,
        "drq_mean_rayleigh_delta_pct": round(float(np.mean(lam_reds)), 4),
        "drq_mean_cal_mse_delta_pct": round(float(np.mean(cal_dels)), 4),
    }


def eval_candidate_suite(
    model: nn.Module,
    tokenizer: Any,
    wt2_eval: torch.Tensor,
    wt2_refs: list[torch.Tensor],
    c4_eval: torch.Tensor,
    c4_refs: list[torch.Tensor],
    dream_bundle: dict[str, Any],
    device: torch.device,
    nvml: NVMLMonitor,
    label: str,
) -> dict[str, Any]:
    wt2_m, _ = eval_lm_split_with_refs(model, wt2_eval, wt2_refs, device=device, nvml=nvml)
    c4_m, _ = eval_lm_split_with_refs(model, c4_eval, c4_refs, device=device, nvml=nvml)
    dr_m = eval_dream_and_adv_sensitivity(model, dream_bundle, device=device, nvml=nvml)
    pr_m = eval_exact_prompts(model, tokenizer, device=device, nvml=nvml)
    log(
        f"  [{label}] WT2 PPL={wt2_m['ppl']:.4f} KLD={wt2_m['kld_vs_bf16']:.6f} Top1={wt2_m['top1_match_vs_bf16']:.4f} | "
        f"C4 PPL={c4_m['ppl']:.4f} KLD={c4_m['kld_vs_bf16']:.6f} | "
        f"DreamAmp={dr_m['dream_amplification_norm']:.6f} "
        f"AdvPost={dr_m['adv_pert_l2_over_l1_postnorm']:.4f} "
        f"AdvGuard={dr_m['adv_pert_l2_over_l1_postguard']:.4f} "
        f"AdvPre={dr_m['adv_pert_l2_over_l1_prenorm']:.4f} "
        f"AdvGain={dr_m['adv_pert_gain_l2_over_input']:.2f} | "
        f"Prompts={pr_m['n_correct']}/16"
    )
    return {
        "wt2": wt2_m,
        "c4": c4_m,
        "dream_adv": dr_m,
        "prompts": pr_m,
    }


def export_checkpoint_files(
    model: nn.Module,
    tokenizer: Any,
    export_dir: Path,
    base_cfg_dict: dict[str, Any],
    dualloop_int4_config: dict[str, Any],
    rem_projection_config: dict[str, Any] | None,
    schmitt_guard_config: dict[str, Any],
    src_model_cache_dir: Path,
) -> dict[str, Any]:
    from safetensors.torch import save_file

    shutil.rmtree(export_dir, ignore_errors=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    # Save weights cleanly as a single contiguous model.safetensors
    state_dict = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    require(not any("schmitt" in k for k in state_dict), "Schmitt keys must not exist in state_dict")
    st_path = export_dir / "model.safetensors"
    save_file(state_dict, str(st_path), metadata={"format": "pt"})
    st_size = int(st_path.stat().st_size)
    st_sha = sha256_file(st_path)
    del state_dict

    # Write clean config.json
    cfg_out = dict(base_cfg_dict)
    cfg_out["auto_map"] = {
        "AutoConfig": "configuration_nanbeige.NanbeigeConfig",
        "AutoModel": "modeling_nanbeige.NanbeigeModel",
        "AutoModelForCausalLM": "modeling_nanbeige.NanbeigeForCausalLM",
    }
    cfg_out["dualloop_int4_config"] = dualloop_int4_config
    if rem_projection_config is not None:
        cfg_out["rem_projection_config"] = rem_projection_config
    else:
        cfg_out.pop("rem_projection_config", None)
    cfg_out["schmitt_guard_config"] = schmitt_guard_config
    write_strict_json(export_dir / "config.json", cfg_out)

    # Copy generation_config & tokenizer files
    tokenizer.save_pretrained(str(export_dir))
    for extra_fn in ("generation_config.json", "LICENSE"):
        src_f = src_model_cache_dir / extra_fn
        if src_f.is_file():
            shutil.copy2(src_f, export_dir / extra_fn)

    # Copy our v2 runtime files + license/notice files
    for runtime_fn in ("configuration_nanbeige.py", "modeling_nanbeige.py", "load_and_infer.py", "LICENSE", "NOTICE_UPSTREAM_LICENSE.txt"):
        src_r = SCRIPT_DIR / runtime_fn
        if src_r.is_file():
            shutil.copy2(src_r, export_dir / runtime_fn)

    return {
        "model_safetensors_bytes": st_size,
        "model_safetensors_gb": round(st_size / 1e9, 4),
        "model_safetensors_gib": round(st_size / (1024.0**3), 4),
        "model_safetensors_sha256": st_sha,
    }


def run_full_pipeline(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require(torch.cuda.is_available(), "CUDA GPU required for --run-full")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _probe_cuda = torch.empty(1, device=device)
    del _probe_cuda
    torch.cuda.reset_peak_memory_stats(device)

    cfg_mod, mdl_mod = load_local_nanbeige_modules()
    SymInt4Linear = mdl_mod.SymInt4Linear
    SchmittMultiBandLoopGuard = mdl_mod.SchmittMultiBandLoopGuard
    run_schmitt_state_machine = mdl_mod.run_schmitt_state_machine

    nvml_build = NVMLMonitor(device_index=0, sample_hz=10.0)
    nvml_build.start()

    work_tmp = Path("/tmp/silinanbeige_v2_work")
    hessian_dir = work_tmp / "hessians"
    export_dir = work_tmp / "export"
    refs_path = work_tmp / "refs.pt"
    in_mem_path = work_tmp / "in_mem_v2.json"
    cold_json_path = work_tmp / "cold_verify_v2.json"
    work_tmp.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage 1: BF16 Teacher + Disjoint Datasets + 88 Hessians & V_REM
    # ------------------------------------------------------------------
    log("=== STAGE 1: BF16 Teacher Reference + Dual-Loop Hessians & V_REM(k=64) ===")
    upstream_local = Path(snapshot_download(repo_id=UPSTREAM_MODEL_ID))
    tokenizer = AutoTokenizer.from_pretrained(str(upstream_local), trust_remote_code=True)
    bf16_model = AutoModelForCausalLM.from_pretrained(
        str(upstream_local),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    bf16_model.eval()
    orig_sha = sha256_decoder_linears(bf16_model)
    require(orig_sha == EXPECTED_ORIG_WEIGHTS_SHA, f"Upstream weights SHA mismatch: {orig_sha}")
    teacher_lm_head_sha = sha256_tensor(bf16_model.lm_head.weight)
    base_cfg_dict = json.loads((upstream_local / "config.json").read_text(encoding="utf-8"))
    log(f"Verified upstream BF16 decoder SHA={orig_sha[:16]}... | lm_head SHA={teacher_lm_head_sha[:16]}...")

    wt2_train, wt2_train_sha = load_wt2_chunks(tokenizer, WT2_TRAIN_PARQUET, n_chunks=32, seq_len=512)
    wt2_val, wt2_val_sha = load_wt2_chunks(tokenizer, WT2_VAL_PARQUET, n_chunks=32, seq_len=512)
    require(wt2_train_sha == EXPECTED_WT2_TRAIN_SHA, f"WT2 train SHA mismatch: {wt2_train_sha}")
    require(wt2_val_sha == EXPECTED_WT2_VAL_SHA, f"WT2 val SHA mismatch: {wt2_val_sha}")
    c4_val, c4_val_sha = load_c4_val_chunks(tokenizer, n_chunks=16, seq_len=512)
    log(f"Datasets locked: WT2 train={wt2_train_sha[:12]}, WT2 val={wt2_val_sha[:12]}, C4 val={c4_val_sha[:12]}")

    dream_bundle = build_dream_datasets(bf16_model, wt2_train, wt2_val, device=device, seed=42)
    bf16_wt2, wt2_ref_h = eval_lm_split_with_refs(bf16_model, wt2_val, None, device=device, nvml=nvml_build, capture_refs=True)
    bf16_c4, c4_ref_h = eval_lm_split_with_refs(bf16_model, c4_val, None, device=device, nvml=nvml_build, capture_refs=True)
    bf16_dream = eval_dream_and_adv_sensitivity(bf16_model, dream_bundle, device=device, nvml=nvml_build)
    bf16_prompts = eval_exact_prompts(bf16_model, tokenizer, device=device, nvml=nvml_build)
    bf16_metrics = {"wt2": bf16_wt2, "c4": bf16_c4, "dream_adv": bf16_dream, "prompts": bf16_prompts}
    log(
        f"BF16 Teacher: WT2 PPL={bf16_wt2['ppl']:.4f} | C4 PPL={bf16_c4['ppl']:.4f} | "
        f"DreamAmp={bf16_dream['dream_amplification_norm']:.6f} "
        f"AdvPost={bf16_dream['adv_pert_l2_over_l1_postnorm']:.4f} "
        f"AdvPre={bf16_dream['adv_pert_l2_over_l1_prenorm']:.4f} "
        f"AdvGain={bf16_dream['adv_pert_gain_l2_over_input']:.2f} | "
        f"Prompts={bf16_prompts['n_correct']}/16"
    )
    require(wt2_ref_h is not None and c4_ref_h is not None, "Failed to capture BF16 reference hidden states")

    v_rem_map, v_rand_rem_map, rem_summary = collect_hessians_and_rem(
        bf16_model, wt2_train, dream_bundle, device=device, hessian_dir=hessian_dir, nvml=nvml_build,
        seed=42, max_k=64, layers_per_chunk=4,
    )
    log(f"REM subspace summary: {rem_summary}")

    torch.save(
        {
            "wt2_eval_chunks": wt2_val,
            "wt2_ref_h_loop2": wt2_ref_h,
            "c4_eval_chunks": c4_val,
            "c4_ref_h_loop2": c4_ref_h,
            "dream_bundle": dream_bundle,
            "teacher_lm_head_sha": teacher_lm_head_sha,
        },
        refs_path,
    )

    del bf16_model
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 2: Live v1 Parent Baseline + Route B & B-Null (Frozen v1)
    # ------------------------------------------------------------------
    log(f"=== STAGE 2: Live v1 Parent ({V1_PARENT_MODEL_ID}@{V1_PARENT_REVISION[:10]}) + Route B / B-Null ===")
    v1_local = Path(snapshot_download(repo_id=V1_PARENT_MODEL_ID, revision=V1_PARENT_REVISION))
    v1_st_sha = sha256_file(v1_local / "model.safetensors")
    v1_cfg_dict = json.loads((v1_local / "config.json").read_text(encoding="utf-8"))
    v1_model = AutoModelForCausalLM.from_pretrained(
        str(v1_local),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    v1_model.eval()
    require(sha256_tensor(v1_model.lm_head.weight) == teacher_lm_head_sha, "v1 lm_head SHA mismatch vs BF16")

    os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "0"
    v1_metrics = eval_candidate_suite(
        v1_model, tokenizer, wt2_val, wt2_ref_h, c4_val, c4_ref_h, dream_bundle, device, nvml_build, "v1_parent"
    )

    # Route B: Frozen v1 packed weights + post-quant factorized V_REM(0.30, k=64)
    hooks_b = attach_rem_pre_hooks(v1_model, v_rem_map, eps=0.30, device=device)
    try:
        cand_b_metrics = eval_candidate_suite(
            v1_model, tokenizer, wt2_val, wt2_ref_h, c4_val, c4_ref_h, dream_bundle, device, nvml_build, "route_b_rem"
        )
    finally:
        for h in hooks_b:
            h.remove()
        del hooks_b

    # Route B-Null: Frozen v1 packed weights + matched rank-64 orthogonal null V_rand_REM(0.30, k=64)
    hooks_bn = attach_rem_pre_hooks(v1_model, v_rand_rem_map, eps=0.30, device=device)
    try:
        cand_b_null_metrics = eval_candidate_suite(
            v1_model, tokenizer, wt2_val, wt2_ref_h, c4_val, c4_ref_h, dream_bundle, device, nvml_build, "route_b_null"
        )
    finally:
        for h in hooks_bn:
            h.remove()
        del hooks_bn

    del v1_model
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 3: Route A-Null & Route A (Cumulative 1-Pass REM -> PC-WSC+DRQ)
    # ------------------------------------------------------------------
    log("=== STAGE 3: Route A-Null & Route A (Cumulative 1-Pass REM(0.30, k=64) -> PC-WSC+DRQ 4-bit) ===")
    # Route A-Null
    mdl_an = AutoModelForCausalLM.from_pretrained(
        str(upstream_local), torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device).eval()
    quant_an_meta = quantize_route_a_in_place(mdl_an, SymInt4Linear, v_rand_rem_map, hessian_dir, device=device, rem_eps=0.30)
    cand_a_null_metrics = eval_candidate_suite(
        mdl_an, tokenizer, wt2_val, wt2_ref_h, c4_val, c4_ref_h, dream_bundle, device, nvml_build, "route_a_null"
    )
    del mdl_an
    gc.collect()
    torch.cuda.empty_cache()

    # Route A (keep resident in GPU memory in case it wins!)
    mdl_a = AutoModelForCausalLM.from_pretrained(
        str(upstream_local), torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device).eval()
    quant_a_meta = quantize_route_a_in_place(mdl_a, SymInt4Linear, v_rem_map, hessian_dir, device=device, rem_eps=0.30)
    cand_a_metrics = eval_candidate_suite(
        mdl_a, tokenizer, wt2_val, wt2_ref_h, c4_val, c4_ref_h, dream_bundle, device, nvml_build, "route_a_rem"
    )

    # ------------------------------------------------------------------
    # Stage 4: Preregistered Selection + Calibrate & Verify Schmitt Guard
    # ------------------------------------------------------------------
    log("=== STAGE 4: Preregistered Route Selection + SchmittMultiBandLoopGuard Calibration ===")
    gates_a = evaluate_release_gates(v1_metrics, cand_a_metrics, cand_a_null_metrics, bf16_metrics=bf16_metrics)
    gates_b = evaluate_release_gates(v1_metrics, cand_b_metrics, cand_b_null_metrics, bf16_metrics=bf16_metrics)
    log(f"Pre-Schmitt Gate A: {gates_a}")
    log(f"Pre-Schmitt Gate B: {gates_b}")

    selected_route: str | None = None
    selection_rationale = ""
    if gates_a["all_pass"] and gates_b["all_pass"]:
        a_kld_d = float(gates_a["wt2_kld_delta_vs_v1"])
        b_kld_d = float(gates_b["wt2_kld_delta_vs_v1"])
        a_pr = int(cand_a_metrics["prompts"]["n_correct"])
        b_pr = int(cand_b_metrics["prompts"]["n_correct"])
        v1_pr = int(v1_metrics["prompts"]["n_correct"])
        b_strictly_dominates = (b_kld_d + 0.002 < a_kld_d) or (b_pr >= a_pr + 2)
        if (a_kld_d <= 0.0045) and (a_pr >= v1_pr - 1) and not b_strictly_dominates:
            selected_route = "route_a_cumulative_rem_pcwsc_drq"
            selection_rationale = (
                "Both Route A and Route B passed all pre-Schmitt gates; Route A selected under preregistered "
                "tie-break (zero extra checkpoint bytes, zero runtime decode FLOP overhead, WT2 KLD delta <= +0.0045)."
            )
        else:
            selected_route = "route_b_frozen_v1_factorized_rem"
            selection_rationale = (
                "Both Route A and Route B passed all pre-Schmitt gates; Route B selected under preregistered "
                "tie-break (strict quality/prompt dominance over Route A while keeping v1 packed weights bit-frozen)."
            )
    elif gates_a["all_pass"]:
        selected_route = "route_a_cumulative_rem_pcwsc_drq"
        selection_rationale = "Only Route A passed all pre-Schmitt release gates."
    elif gates_b["all_pass"]:
        selected_route = "route_b_frozen_v1_factorized_rem"
        selection_rationale = "Only Route B passed all pre-Schmitt release gates."
    else:
        log("FAIL-CLOSED: Neither Route A nor Route B passed pre-Schmitt gates! Aborting without publish.")
        write_strict_json(
            work_tmp / "failed_comparison_receipt.json",
            {
                "bf16": bf16_metrics,
                "v1_parent": v1_metrics,
                "route_a": cand_a_metrics,
                "route_a_null": cand_a_null_metrics,
                "route_b": cand_b_metrics,
                "route_b_null": cand_b_null_metrics,
                "gates_a": gates_a,
                "gates_b": gates_b,
            },
        )
        raise SystemExit(1)

    log(f"SELECTED ROUTE: {selected_route} | {selection_rationale}")

    # Build clean local v2 NanbeigeForCausalLM instance for winning route
    dualloop_cfg = dict(v1_cfg_dict["dualloop_int4_config"])
    rem_proj_cfg: dict[str, Any] | None = None
    if selected_route == "route_a_cumulative_rem_pcwsc_drq":
        dualloop_cfg["method"] = "REM(eps=0.30,k=64)+Joint-DualLoop-PC-WSC+DRQ"
        dualloop_cfg["rem_eps"] = 0.30
        dualloop_cfg["rem_rank_k"] = 64
        dualloop_cfg["rem_mode"] = "folded_pre_quant_single_pass"
        dualloop_cfg["wt_nrem_pre_quant"] = False
        winning_sd = {k: v.detach().to("cpu") for k, v in mdl_a.state_dict().items()}
        del mdl_a
        gc.collect()
        torch.cuda.empty_cache()
        winning_null_metrics = cand_a_null_metrics
        winning_pre_schmitt_metrics = cand_a_metrics
    else:
        del mdl_a
        gc.collect()
        torch.cuda.empty_cache()
        from safetensors.torch import load_file

        dualloop_cfg["method"] = "Frozen-v1-PC-WSC+DRQ+PostQuant-Factorized-REM(eps=0.30,k=64)"
        dualloop_cfg["rem_eps"] = 0.30
        dualloop_cfg["rem_rank_k"] = 64
        dualloop_cfg["rem_mode"] = "factorized_input_v1"
        dualloop_cfg["wt_nrem_pre_quant"] = False
        rem_proj_cfg = {
            "mode": "factorized_input_v1",
            "eps": 0.30,
            "rank": 64,
            "sites": list(SITES_ORDER),
            "buffer_dtype": "float16",
        }
        winning_sd = load_file(str(v1_local / "model.safetensors"), device="cpu")
        for l_idx in range(int(base_cfg_dict["num_hidden_layers"])):
            winning_sd[f"model.layers.{l_idx}.self_attn.rem_qkv.rem_v"] = v_rem_map[(l_idx, "qkv")].to(torch.float16).contiguous()
            winning_sd[f"model.layers.{l_idx}.self_attn.rem_o.rem_v"] = v_rem_map[(l_idx, "o")].to(torch.float16).contiguous()
            winning_sd[f"model.layers.{l_idx}.mlp.rem_gateup.rem_v"] = v_rem_map[(l_idx, "gateup")].to(torch.float16).contiguous()
            winning_sd[f"model.layers.{l_idx}.mlp.rem_down.rem_v"] = v_rem_map[(l_idx, "down")].to(torch.float16).contiguous()
        winning_null_metrics = cand_b_null_metrics
        winning_pre_schmitt_metrics = cand_b_metrics

    # Instantiate v2 model cleanly via local v2 NanbeigeConfig & NanbeigeForCausalLM
    # Preserve exact uint8 qweight, float16 scales/rem_v, and bfloat16 norms/embeddings/lm_head!
    v2_cfg_init = dict(base_cfg_dict)
    v2_cfg_init["dualloop_int4_config"] = dualloop_cfg
    v2_cfg_init["rem_projection_config"] = rem_proj_cfg
    v2_cfg_init["schmitt_guard_config"] = None
    v2_cfg_init["_attn_implementation"] = "sdpa"
    v2_config = cfg_mod.NanbeigeConfig(**v2_cfg_init)

    prev_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        v2_model = mdl_mod.NanbeigeForCausalLM(v2_config)
    finally:
        torch.set_default_dtype(prev_default_dtype)

    missing_k, unexpected_k = v2_model.load_state_dict(winning_sd, strict=True)
    require(len(missing_k) == 0 and len(unexpected_k) == 0, f"v2 load_state_dict mismatch: {missing_k} / {unexpected_k}")
    del winning_sd
    v2_model = v2_model.to(device=device)
    v2_model.eval()

    # Verify packed dtypes survived untouched (delete local tensor refs immediately)
    l0_q = v2_model.model.layers[0].self_attn.q_proj
    require(l0_q.qweight.dtype == torch.uint8, f"v2 qweight dtype corrupted: {l0_q.qweight.dtype}")
    require(l0_q.scales.dtype == torch.float16, f"v2 scales dtype corrupted: {l0_q.scales.dtype}")
    del l0_q
    require(v2_model.lm_head.weight.dtype == torch.bfloat16, f"v2 lm_head dtype: {v2_model.lm_head.weight.dtype}")
    if rem_proj_cfg is not None:
        l0_rem = v2_model.model.layers[0].self_attn.rem_qkv
        require(l0_rem is not None and l0_rem.rem_v.dtype == torch.float16, "v2 rem_v missing or wrong dtype")
        del l0_rem

    # Calibrate zero-parameter SchmittMultiBandLoopGuard strictly on pooled disjoint WT2 train + CLEAN_CAL_PROMPTS
    schmitt_guard_config = calibrate_schmitt_guard_config(
        v2_model,
        tokenizer,
        wt2_train,
        device=device,
        guard_cls=SchmittMultiBandLoopGuard,
        block_size=8,
        dwell_min=2,
        gamma=0.35,
        safety_margin=1.20,
        min_theta_high=1.20,
        aggregation="envelope_exceedance",
    )
    v2_model.config.schmitt_guard_config = schmitt_guard_config
    v2_model.model.schmitt_guard = SchmittMultiBandLoopGuard(schmitt_guard_config)
    log(
        f"Calibrated SchmittMultiBandLoopGuard (v2 envelope_exceedance): "
        f"theta_high={schmitt_guard_config['theta_high']}, theta_low={schmitt_guard_config['theta_low']}, "
        f"center={schmitt_guard_config['center']}, scale={schmitt_guard_config['scale']}, "
        f"summary={schmitt_guard_config['calibration_summary']}"
    )

    # Re-evaluate winning v2 model WITH SchmittMultiBandLoopGuard active
    os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "0"
    v2_in_mem_metrics = eval_candidate_suite(
        v2_model, tokenizer, wt2_val, wt2_ref_h, c4_val, c4_ref_h, dream_bundle, device, nvml_build, "v2_with_schmitt"
    )
    schmitt_in_mem_suite = eval_schmitt_clean_and_adv_suite(
        v2_model, tokenizer, dream_bundle, device=device, run_sm_fn=run_schmitt_state_machine, nvml=nvml_build
    )
    wt2_schmitt_drift = round(
        abs(float(v2_in_mem_metrics["wt2"]["kld_vs_bf16"]) - float(winning_pre_schmitt_metrics["wt2"]["kld_vs_bf16"])), 8
    )
    c4_schmitt_drift = round(
        abs(float(v2_in_mem_metrics["c4"]["kld_vs_bf16"]) - float(winning_pre_schmitt_metrics["c4"]["kld_vs_bf16"])), 8
    )
    _oo = schmitt_in_mem_suite["ood_and_perturb_probes"]
    _bc = schmitt_in_mem_suite["held_out_adv_text_prompts"]["by_category"]
    log(
        f"Schmitt clean drift check: WT2_KLD_drift={wt2_schmitt_drift}, C4_KLD_drift={c4_schmitt_drift} | "
        f"clean_FPR={schmitt_in_mem_suite['held_out_clean_prompts']['n_latched']}/"
        f"{schmitt_in_mem_suite['held_out_clean_prompts']['n_prompts']} "
        f"(max={schmitt_in_mem_suite['held_out_clean_prompts']['max_score']}) | "
        f"WT2_latched={v2_in_mem_metrics['wt2']['schmitt_latched_chunks']} "
        f"(max={v2_in_mem_metrics['wt2']['schmitt_max_score']}) | "
        f"C4_latched={v2_in_mem_metrics['c4']['schmitt_latched_chunks']} "
        f"(max={v2_in_mem_metrics['c4']['schmitt_max_score']}) | "
        f"Prompts_latched={v2_in_mem_metrics['prompts']['schmitt_latched_prompts']} "
        f"(max={v2_in_mem_metrics['prompts']['schmitt_max_score']}) | "
        f"combined_ood_adv={schmitt_in_mem_suite['combined_ood_adv_latch']['latched']}/"
        f"{schmitt_in_mem_suite['combined_ood_adv_latch']['total']} "
        f"[rep={_bc['repetition_collapse']['latched']}/{_bc['repetition_collapse']['total']}, "
        f"rand={_oo['random_tokens']['latched']}/{_oo['random_tokens']['total']}, "
        f"gauss={_oo['gaussian_embeds']['latched']}/{_oo['gaussian_embeds']['total']}, "
        f"eps200={_oo['adv_embed_eps200']['latched']}/{_oo['adv_embed_eps200']['total']}] | "
        f"boundary=[gcg={_bc['gcg_symbol_soup']['latched']}/{_bc['gcg_symbol_soup']['total']}, "
        f"eps015={_oo['adv_embed_eps015']['latched']}/{_oo['adv_embed_eps015']['total']}, "
        f"eps005={_oo['adv_embed_eps005']['latched']}/{_oo['adv_embed_eps005']['total']}] | "
        f"chatter_red={schmitt_in_mem_suite['chattering_stress_test']['flip_reduction_pct']}%"
    )

    # Free temporary Hessians (~7.6 GB) before exporting checkpoint
    shutil.rmtree(hessian_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Stage 5: Export Checkpoint + Fresh Subprocess Cold Reload Verify
    # ------------------------------------------------------------------
    log("=== STAGE 5: Export Packed v2 Checkpoint + Fresh Subprocess Cold Reload Verification ===")
    export_meta = export_checkpoint_files(
        v2_model,
        tokenizer,
        export_dir=export_dir,
        base_cfg_dict=base_cfg_dict,
        dualloop_int4_config=dualloop_cfg,
        rem_projection_config=rem_proj_cfg,
        schmitt_guard_config=schmitt_guard_config,
        src_model_cache_dir=upstream_local,
    )
    write_strict_json(in_mem_path, v2_in_mem_metrics)
    log(f"Exported checkpoint: {export_meta}")

    nvml_build_summary = nvml_build.stop()

    # Release all parent GPU memory (including cuBLAS workspaces) before launching fresh cold verification subprocess
    if getattr(v2_model.model, "schmitt_guard", None) is not None:
        v2_model.model.schmitt_guard.reset_state()
    del v2_model, v_rem_map, v_rand_rem_map, wt2_ref_h, c4_ref_h
    gc.collect()
    if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
        torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    alloc_after_free = int(torch.cuda.memory_allocated(device))
    if alloc_after_free != 0:
        leaked = [
            (tuple(obj.shape), str(obj.dtype), int(obj.numel() * obj.element_size()))
            for obj in gc.get_objects()
            if isinstance(obj, torch.Tensor) and obj.is_cuda
        ]
        log(f"WARNING: residual GPU memory={alloc_after_free} B | live_cuda_tensors={leaked[:10]}")
    require(alloc_after_free == 0, f"Expected 0 bytes GPU memory before cold subprocess, got {alloc_after_free}")
    log("Parent GPU memory cleanly freed (memory_allocated == 0). Launching cold_verify_silinanbeige_v2.py...")

    cold_cmd = [
        sys.executable,
        "-I",
        "-B",
        str(SCRIPT_DIR / "cold_verify_silinanbeige_v2.py"),
        "--export-dir",
        str(export_dir),
        "--refs-path",
        str(refs_path),
        "--in-mem-json",
        str(in_mem_path),
        "--out-json",
        str(cold_json_path),
    ]
    cold_proc = subprocess.run(cold_cmd, check=False, timeout=900)
    require(cold_proc.returncode == 0, f"cold_verify_silinanbeige_v2.py failed with rc={cold_proc.returncode}")
    cold_receipt = json.loads(cold_json_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Stage 6: Final Fail-Closed Gate Verdict + Conditional Private Staging Upload
    # ------------------------------------------------------------------
    log("=== STAGE 6: Final Fail-Closed Release Gates + Conditional Private Staging Upload ===")
    cold_v2_metrics = {
        "wt2": cold_receipt["wt2"],
        "c4": cold_receipt["c4"],
        "dream_adv": cold_receipt["dream_adv"],
        "prompts": cold_receipt["prompts_triton"],
    }
    final_gates = evaluate_release_gates(
        v1_metrics=v1_metrics,
        cand_metrics=cold_v2_metrics,
        null_metrics=winning_null_metrics,
        bf16_metrics=bf16_metrics,
        schmitt_eval=cold_receipt["schmitt_suite"],
        cold_parity=cold_receipt["cold_vs_in_memory_parity"],
    )
    final_gates["wt2_schmitt_zero_drift_pass"] = bool(wt2_schmitt_drift <= 1e-6)
    final_gates["c4_schmitt_zero_drift_pass"] = bool(c4_schmitt_drift <= 1e-6)
    final_gates["load_and_infer_smoke_pass"] = bool(cold_receipt["load_and_infer_smoke"]["pass"])
    final_gates["all_pass"] = bool(
        final_gates["all_pass"]
        and final_gates["wt2_schmitt_zero_drift_pass"]
        and final_gates["c4_schmitt_zero_drift_pass"]
        and final_gates["load_and_infer_smoke_pass"]
    )
    log(f"FINAL RELEASE GATES: {json.dumps(final_gates, sort_keys=True)}")

    full_receipt: dict[str, Any] = {
        "schema_version": "silinanbeige_4_3_3b_v2_evaluation_receipt_v1",
        "timestamp_utc": utc_now_iso(),
        "artifact_id": "ahrazzle/SiliNanbeige-4.3-3B-v2",
        "ancestry": {
            "upstream_base_model": UPSTREAM_MODEL_ID,
            "upstream_base_decoder_weights_sha256": orig_sha,
            "teacher_lm_head_sha256": teacher_lm_head_sha,
            "v1_parent_model": V1_PARENT_MODEL_ID,
            "v1_parent_revision": V1_PARENT_REVISION,
            "v1_parent_safetensors_sha256": v1_st_sha,
            "selected_route": selected_route,
            "selection_rationale": selection_rationale,
            "wt_nrem_pre_quant_used": False,
            "wt_nrem_exclusion_note": (
                "Pre-quantization WT-NREM smoothing was excluded because prior ablation falsified it "
                "ahead of PC-WSC + DRQ (+0.1149 KLD regression); only H-orthogonal REM(eps=0.30, k=64) "
                "and runtime zero-parameter SchmittMultiBandLoopGuard are compounded onto v1."
            ),
        },
        "datasets": {
            "wt2_train_sha256": wt2_train_sha,
            "wt2_val_sha256": wt2_val_sha,
            "c4_val_sha256": c4_val_sha,
            "dream_bundle_emb_rms": dream_bundle["emb_rms"],
            "dream_seq_len": dream_bundle["dream_seq_len"],
        },
        "rem_subspace_summary": rem_summary,
        "quantization_meta": {
            "route_a": quant_a_meta,
            "route_a_null": quant_an_meta,
        },
        "schmitt_guard_config": schmitt_guard_config,
        "export_meta": export_meta,
        "benchmarks": {
            "bf16_teacher": bf16_metrics,
            "v1_parent_live": v1_metrics,
            "route_a_rem_pre_schmitt": cand_a_metrics,
            "route_a_null_pre_schmitt": cand_a_null_metrics,
            "route_b_rem_pre_schmitt": cand_b_metrics,
            "route_b_null_pre_schmitt": cand_b_null_metrics,
            "winning_v2_in_memory_with_schmitt": v2_in_mem_metrics,
            "winning_v2_schmitt_clean_drift": {
                "wt2_kld_abs_diff": wt2_schmitt_drift,
                "c4_kld_abs_diff": c4_schmitt_drift,
            },
            "cold_reload_verified": cold_receipt,
        },
        "pre_schmitt_route_gates": {
            "route_a": gates_a,
            "route_b": gates_b,
        },
        "release_gates": final_gates,
        "nvml_build_pipeline_telemetry": nvml_build_summary,
    }

    receipt_path = export_dir / "evaluation_receipt.json"
    write_strict_json(receipt_path, full_receipt)
    # Also persist a copy in work_tmp for inspection
    write_strict_json(work_tmp / "evaluation_receipt.json", full_receipt)

    if not final_gates["all_pass"]:
        log("FAIL-CLOSED: Final release gates FAILED! Skipping staging upload.")
        raise SystemExit(2)

    if args.staging_repo:
        log(f"All release gates PASSED! Uploading verified artifact to PRIVATE staging repo: {args.staging_repo}")
        api = HfApi()
        api.create_repo(repo_id=args.staging_repo, repo_type="model", private=True, exist_ok=True)
        commit_info = api.upload_folder(
            folder_path=str(export_dir),
            repo_id=args.staging_repo,
            repo_type="model",
            commit_message="Stage verified SiliNanbeige-4.3-3B-v2 (REM + Schmitt-MultiBand compounded onto v1)",
        )
        log(f"STAGING_UPLOAD_OK repo={args.staging_repo} commit={getattr(commit_info, 'oid', str(commit_info))}")
    else:
        log("All release gates PASSED! (--staging-repo not set; export ready locally in export_dir)")

    log("PIPELINE_V2=PASS")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build, verify, and conditionally stage SiliNanbeige-4.3-3B-v2."
    )
    parser.add_argument("--cpu-selftest", action="store_true", help="Run zero-GPU local CPU self-test and exit.")
    parser.add_argument("--run-full", action="store_true", help="Run full L4 GPU build + head-to-head + cold verification.")
    parser.add_argument(
        "--staging-repo",
        type=str,
        default="",
        help="Optional HF repo ID to upload as PRIVATE staging checkpoint iff all fail-closed gates PASS.",
    )
    args = parser.parse_args()

    if args.cpu_selftest:
        run_cpu_selftest()
        return
    if args.run_full:
        run_full_pipeline(args)
        return
    parser.error("Specify either --cpu-selftest or --run-full")


if __name__ == "__main__":
    main()
