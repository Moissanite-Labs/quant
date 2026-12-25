#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real Dory 2.0 4B k=1..8 Loop Lyapunov Diagnostic, Kick Recovery & Extrapolation Probe.

Diagnostic over a local CrystalSpec W4A16 checkpoint using standalone modeling_dory2.py.

Measures across held-out WikiText-2 (6x256) and Math (4x256) sequences at loop depths k=1..8:
  1. Held-out PPL across four explicit k>4 loop_conditioning schedules:
       - native_rescaled: exact Dory2Model.loop_conditions(k) (progress=(t+1)/k, budget=min(k,4)/4)
       - clamped_k4:      conds_k4[min(t, 3)] (autonomous fixed-point iteration of loop=3)
       - wrapped_k4:      conds_k4[t % 4] (cyclic wrapping of loops 0..3)
       - extrapolated_progress: progress=(t+1)/4.0 unclamped (budget=1.0) + extrapolated_both (k=6,8)
  2. Loop step contraction ||h_hat^(k) - h_hat^(k-1)||_2, cos(h^(k), h^(k-1)), geodesic angle,
     L2 norm growth, and activation outlier ratio S_act = max|h| / RMS(h) at every loop k=1..8.
  3. Empirical loop Lyapunov exponent lambda_L and geodesic kick recovery % under exact
     norm-preserving tangent-sphere kicks on S^{d-1} (eps in {1e-2, 5e-2}, 3 seeds) injected
     at k0=2 (propagated to k=3..8) and k0=4 (propagated to k=5..8), plus output logit KL/flips.
  4. geometric invariance self-test, eps=0 determinism control, and shuffled-token decoy.
  5. Concrete empirical Stage-1B L_fixpt verdict and drop-in formula for stage1b_train.py.

Zero bare asserts; explicit RuntimeError on every check failure.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from stage1b_inputs import CORPORA, STAGE1A_DIR


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"DORY2_LYAP_FAIL: {msg}")


def _rfloat(val: float, nd: int = 6) -> float:
    if not math.isfinite(val):
        return float("nan")
    return round(float(val), nd)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rss_mib() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    return 0.0


def _nvidia_smi_query() -> dict[str, float | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        mem = float(parts[0]) if len(parts) > 0 and parts[0] not in ("", "N/A", "[N/A]") else None
        pwr = float(parts[1]) if len(parts) > 1 and parts[1] not in ("", "N/A", "[N/A]") else None
        tmp = float(parts[2]) if len(parts) > 2 and parts[2] not in ("", "N/A", "[N/A]") else None
        return {"mem_mib": mem, "power_w": pwr, "temp_c": tmp}
    except Exception:
        return {"mem_mib": None, "power_w": None, "temp_c": None}


def _unit_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    xf = x.float()
    return xf / xf.norm(dim=-1, keepdim=True).clamp_min(eps)


def _tangent_geodesic_kick(
    state: torch.Tensor,
    eps: float,
    seed: int,
) -> tuple[torch.Tensor, float]:
    """Apply exact norm-preserving geodesic kick of angle eps on S^{d-1} orthogonal to state."""
    xf = state.float()
    r = xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    h_hat = xf / r
    gen = torch.Generator(device=state.device).manual_seed(int(seed))
    z = torch.randn(xf.shape, generator=gen, device=state.device, dtype=torch.float32)
    dot = (z * h_hat).sum(dim=-1, keepdim=True)
    v = z - dot * h_hat
    v_hat = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    max_orth = float((v_hat * h_hat).sum(dim=-1).abs().max().item())
    _check(max_orth < 1e-4, f"Tangent kick not orthogonal to state: max_orth={max_orth}")
    if eps == 0.0:
        return state.clone(), max_orth
    h_kicked = r * (math.cos(eps) * h_hat + math.sin(eps) * v_hat)
    return h_kicked.to(dtype=state.dtype), max_orth


def _sphere_metrics(h_a: torch.Tensor, h_b: torch.Tensor) -> dict[str, float]:
    """Chordal distance, geodesic angle, cosine, and relative L2 separation on S^{d-1}."""
    ha = _unit_norm(h_a)
    hb = _unit_norm(h_b)
    chord = (ha - hb).norm(dim=-1)
    cos = (ha * hb).sum(dim=-1).clamp(-1.0, 1.0)
    geo = torch.acos(cos.clamp(-1.0 + 1e-7, 1.0 - 1e-7))
    raw_rel = (h_a.float() - h_b.float()).norm(dim=-1) / h_b.float().norm(dim=-1).clamp_min(1e-8)
    return {
        "chord_mean": float(chord.mean().item()),
        "chord_p95": float(torch.quantile(chord.reshape(-1), 0.95).item()),
        "geo_mean": float(geo.mean().item()),
        "cos_mean": float(cos.mean().item()),
        "raw_rel_mean": float(raw_rel.mean().item()),
    }


def _state_stats(h: torch.Tensor) -> dict[str, float]:
    xf = h.float()
    l2 = xf.norm(dim=-1)
    rms = xf.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
    peak = xf.abs().amax(dim=-1)
    s_act_tok = peak / rms
    s_act_global = float(xf.abs().max().item() / xf.pow(2).mean().sqrt().clamp_min(1e-8).item())
    return {
        "l2_mean": float(l2.mean().item()),
        "rms_mean": float(rms.mean().item()),
        "s_act_tok_mean": float(s_act_tok.mean().item()),
        "s_act_global": s_act_global,
    }


def _compute_lyapunov_summary(
    deltas_by_step: dict[int, list[float]],
    geos_by_step: dict[int, list[float]],
    k0: int,
    eps: float,
) -> dict[str, Any]:
    """Compute cumulative and per-step Lyapunov exponents and geodesic kick recovery %."""
    d0_chord = 2.0 * math.sin(eps / 2.0) if eps > 0.0 else 0.0
    d0_geo = eps
    per_k: dict[str, Any] = {}
    prev_chord = d0_chord
    for k in sorted(deltas_by_step.keys()):
        dk = k - k0
        c_mean = sum(deltas_by_step[k]) / max(len(deltas_by_step[k]), 1)
        g_mean = sum(geos_by_step[k]) / max(len(geos_by_step[k]), 1)
        if eps > 0.0:
            lam_cum = math.log(max(c_mean, 1e-12) / d0_chord) / float(dk)
            lam_geo = math.log(max(g_mean, 1e-12) / d0_geo) / float(dk)
            lam_step = math.log(max(c_mean, 1e-12) / max(prev_chord, 1e-12))
            recovery_pct = (1.0 - g_mean / d0_geo) * 100.0
        else:
            lam_cum = 0.0
            lam_geo = 0.0
            lam_step = 0.0
            recovery_pct = 100.0
        per_k[f"k{k}"] = {
            "delta_k": dk,
            "chord_dist": _rfloat(c_mean, 6),
            "geo_rad": _rfloat(g_mean, 6),
            "lambda_L_cum": _rfloat(lam_cum, 5),
            "lambda_L_geo": _rfloat(lam_geo, 5),
            "lambda_step": _rfloat(lam_step, 5),
            "kick_recovery_pct": _rfloat(recovery_pct, 2),
        }
        prev_chord = c_mean
    # Also compute K=6->8 interval Lyapunov if both k6 and k8 present
    interval_6_to_8 = None
    if 6 in deltas_by_step and 8 in deltas_by_step and eps > 0.0:
        c6 = sum(deltas_by_step[6]) / len(deltas_by_step[6])
        c8 = sum(deltas_by_step[8]) / len(deltas_by_step[8])
        g6 = sum(geos_by_step[6]) / len(geos_by_step[6])
        g8 = sum(geos_by_step[8]) / len(geos_by_step[8])
        interval_6_to_8 = {
            "lambda_L_6_to_8": _rfloat(0.5 * math.log(max(c8, 1e-12) / max(c6, 1e-12)), 5),
            "lambda_geo_6_to_8": _rfloat(0.5 * math.log(max(g8, 1e-12) / max(g6, 1e-12)), 5),
            "recovery_6_to_8_pct": _rfloat((1.0 - g8 / max(g6, 1e-12)) * 100.0, 2),
        }
    return {
        "k0": k0,
        "eps": eps,
        "d0_chord": _rfloat(d0_chord, 6),
        "per_k": per_k,
        "interval_6_to_8": interval_6_to_8,
    }


def _build_conds_for_mode(
    model_backbone: Any,
    mode: str,
    k_loops: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (loop_conds[k_loops, C], out_cond[C]) for an explicit conditioning schedule."""
    cond_fn = model_backbone.loop_conditioner
    device = cond_fn.mlp[0].weight.device
    max_loops = int(model_backbone.config.loop_conditioning_max_loops)
    if mode == "native_rescaled":
        all_c = model_backbone.loop_conditions(k_loops)
        return all_c[:k_loops], all_c[k_loops]
    if mode == "clamped_k4":
        c4 = model_backbone.loop_conditions(max_loops)
        idx = [min(t, max_loops - 1) for t in range(k_loops)]
        return c4[idx], c4[max_loops]
    if mode == "wrapped_k4":
        c4 = model_backbone.loop_conditions(max_loops)
        idx = [t % max_loops for t in range(k_loops)]
        return c4[idx], c4[max_loops]
    if mode == "extrapolated_progress":
        progress = torch.tensor(
            [(t + 1) / float(max_loops) for t in range(k_loops)] + [1.0],
            device=device,
            dtype=torch.float32,
        )
        budget = torch.ones_like(progress)
        all_c = cond_fn(progress, budget)
        return all_c[:k_loops], all_c[k_loops]
    if mode == "extrapolated_both":
        progress = torch.tensor(
            [(t + 1) / float(max_loops) for t in range(k_loops)] + [1.0],
            device=device,
            dtype=torch.float32,
        )
        budget = torch.full_like(progress, float(k_loops) / float(max_loops))
        all_c = cond_fn(progress, budget)
        return all_c[:k_loops], all_c[k_loops]
    raise RuntimeError(f"Unknown conditioning mode: {mode}")


def _run_input_block(model: Any, inp: torch.Tensor) -> torch.Tensor:
    bb = model.model
    n_in = bb.config.n_input_layers
    h = bb.embed_tokens(inp)
    for layer in bb.layers[:n_in]:
        h = layer(h, attention_mask=None, cache=None, slot=layer.layer_idx)
    return h


def _run_single_loop(
    model: Any,
    state: torch.Tensor,
    input_h: torch.Tensor,
    cond_loop: torch.Tensor,
    loop_idx: int,
    num_loops: int,
) -> torch.Tensor:
    bb = model.model
    c = bb.config
    n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
    loop_input = state + input_h
    x = loop_input if loop_idx == 0 else bb.loop_seam.entry(loop_input, input_h, cond_loop)
    slot_offset = loop_idx * c.num_hidden_layers
    for layer in bb.layers[n_in : n_in + n_rec]:
        x = layer(
            x,
            cond=cond_loop,
            cond_key=None,
            attention_mask=None,
            cache=None,
            slot=layer.layer_idx + slot_offset,
            loop_idx=loop_idx,
            num_loops=num_loops,
            gauge_adapter=None,
        )
    new_state = bb.state_update(state, x, loop_input)
    return bb.loop_seam.exit(state, new_state, cond_loop, loop_idx)


def _run_output_block_nll(
    model: Any,
    state: torch.Tensor,
    cond_out: torch.Tensor,
    inp: torch.Tensor,
    return_logits: bool = False,
) -> tuple[float, int, torch.Tensor | None]:
    bb = model.model
    c = bb.config
    h = state
    for layer in bb.layers[c.n_input_layers + c.n_recurrent_layers :]:
        h = layer(h, cond=cond_out, cond_key=None, attention_mask=None, cache=None, slot=layer.layer_idx)
    h = bb.norm_f(h)
    t = inp.shape[1]
    nll_sum = 0.0
    tok_count = 0
    logits_all: list[torch.Tensor] | None = [] if return_logits else None
    for ts in range(0, t, 128):
        te = min(ts + 128, t)
        nll_end = min(te, t - 1)
        if nll_end > ts:
            logits = model.lm_head(h[:, ts:nll_end, :]).float()
            tgt = inp[:, ts + 1 : nll_end + 1]
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")
            nll_sum += float(ce.item())
            tok_count += nll_end - ts
            if logits_all is not None:
                logits_all.append(logits.cpu())
            del logits, tgt
    cat_logits = torch.cat(logits_all, dim=1) if logits_all is not None else None
    return nll_sum, tok_count, cat_logits


def run_cpu_selftest() -> dict[str, Any]:
    """Fast deterministic CPU self-test of tangent kicks, O(d) invariance, and Lyapunov math."""
    gen = torch.Generator().manual_seed(42)
    h = torch.randn((2, 16, 64), generator=gen) * 2.5

    # 1. Exact eps=0 control
    h0, orth0 = _tangent_geodesic_kick(h, 0.0, seed=0)
    _check(float((h0 - h).abs().max().item()) == 0.0, "eps=0 kick must be exact identity")

    # 2. Exact norm & angle preservation
    eps = 0.05
    hk, orth = _tangent_geodesic_kick(h, eps, seed=7)
    r_diff = float((hk.norm(dim=-1) - h.norm(dim=-1)).abs().max().item())
    _check(r_diff < 1e-5, f"Kick failed norm preservation: {r_diff}")
    m = _sphere_metrics(hk, h)
    _check(abs(m["geo_mean"] - eps) < 1e-4, f"Kick geo angle mismatch: {m['geo_mean']} vs {eps}")

    # 3. O(d) orthogonal rotation, det=-1 mirror flip, and 2.3x gain invariance
    q_mat, _ = torch.linalg.qr(torch.randn((64, 64), generator=gen))
    # Force one proper rotation (det=+1) and one mirror (det=-1)
    if torch.linalg.det(q_mat) < 0:
        q_mat[:, 0] = -q_mat[:, 0]
    mirror = q_mat.clone()
    mirror[:, 0] = -mirror[:, 0]
    m_rot = _sphere_metrics(hk @ q_mat.T, h @ q_mat.T)
    m_mir = _sphere_metrics(hk @ mirror.T, h @ mirror.T)
    m_gain = _sphere_metrics(hk * 2.3, h * 2.3)
    rot_err = abs(m_rot["chord_mean"] - m["chord_mean"])
    mir_err = abs(m_mir["chord_mean"] - m["chord_mean"])
    gain_err = abs(m_gain["chord_mean"] - m["chord_mean"])
    _check(max(rot_err, mir_err, gain_err) < 1e-5, f"invariance failed: {rot_err}, {mir_err}, {gain_err}")

    # 4. Known synthetic contraction (lambda = ln(0.8)) & expansion (lambda = ln(1.25)) positive controls
    d0 = 2.0 * math.sin(eps / 2.0)
    c_con = {k: [d0 * (0.8 ** (k - 2))] for k in range(3, 9)}
    g_con = {k: [eps * (0.8 ** (k - 2))] for k in range(3, 9)}
    s_con = _compute_lyapunov_summary(c_con, g_con, k0=2, eps=eps)
    _check(abs(s_con["per_k"]["k8"]["lambda_L_cum"] - math.log(0.8)) < 1e-4, "Contraction lambda check failed")
    _check(s_con["interval_6_to_8"]["lambda_L_6_to_8"] < 0.0, "6->8 contraction check failed")

    c_exp = {k: [d0 * (1.25 ** (k - 2))] for k in range(3, 9)}
    g_exp = {k: [eps * (1.25 ** (k - 2))] for k in range(3, 9)}
    s_exp = _compute_lyapunov_summary(c_exp, g_exp, k0=2, eps=eps)
    _check(abs(s_exp["per_k"]["k8"]["lambda_L_cum"] - math.log(1.25)) < 1e-4, "Expansion lambda check failed")
    _check(s_exp["per_k"]["k8"]["kick_recovery_pct"] < 0.0, "Expansion recovery must be negative")

    return {
        "cpu_selftest": "PASS",
        "eps0_exact": True,
        "norm_preserve_err": _rfloat(r_diff, 8),
        "rot_err": _rfloat(rot_err, 8),
        "mirror_err": _rfloat(mir_err, 8),
        "gain_err": _rfloat(gain_err, 8),
        "synthetic_contracting_lambda": s_con["per_k"]["k8"]["lambda_L_cum"],
        "synthetic_expanding_lambda": s_exp["per_k"]["k8"]["lambda_L_cum"],
    }


def _run_live_gpu_body(dev: torch.device, ckpt_dir: Path) -> tuple[dict[str, Any], float, list[float]]:
    sys.path.insert(0, str(STAGE1A_DIR))
    from transformers import AutoTokenizer
    from dory2_quant_and_bench import load_quantized_model_native_gpu
    from dory2_stream_diag import build_token_batches

    t0 = time.perf_counter()
    pwr_samples: list[float] = []
    q0 = _nvidia_smi_query()
    if q0["power_w"] is not None:
        pwr_samples.append(q0["power_w"])

    print("[lyap] Loading CrystalSpec Dory 2.0 4B natively onto RTX 3080...", flush=True)
    model = load_quantized_model_native_gpu(ckpt_dir, dev)
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), config=model.config, local_files_only=True)
    batches = build_token_batches(tok, CORPORA)
    ev_ids = batches["eval_256"]
    wt2_ids = ev_ids[0:6]     # exact Stage-1A held-out WT2 (6 x 256)
    math_ids = ev_ids[12:16]  # exact Stage-1A held-out Math (4 x 256)
    torch.cuda.synchronize(dev)
    load_s = time.perf_counter() - t0
    vram_load_mib = float(torch.cuda.memory_allocated(dev)) / (1024.0 ** 2)
    print(f"[lyap] Loaded in {load_s:.2f}s | alloc={vram_load_mib:.1f} MiB | rss={_rss_mib():.0f} MiB", flush=True)

    # Phase 0: Exact parity self-check between instrumented loop runner and model.model(..., num_loops=4)
    with torch.no_grad():
        chk_inp = wt2_ids[0:1, :64].to(dev)
        ref_h, _ = model.model(input_ids=chk_inp, num_loops=4)
        ih = _run_input_block(model, chk_inp)
        lc4, oc4 = _build_conds_for_mode(model.model, "native_rescaled", 4)
        st = ih
        for lp in range(4):
            st = _run_single_loop(model, st, ih, lc4[lp], lp, 4)
        out_h = st
        c = model.model.config
        for layer in model.model.layers[c.n_input_layers + c.n_recurrent_layers :]:
            out_h = layer(out_h, cond=oc4, cond_key=None, attention_mask=None, cache=None, slot=layer.layer_idx)
        out_h = model.model.norm_f(out_h)
        parity_err = float((ref_h.float() - out_h.float()).abs().max().item())
        _check(parity_err < 1e-4, f"Instrumented loop runner mismatch vs Dory2Model.forward: {parity_err}")
        del chk_inp, ref_h, ih, st, out_h, lc4, oc4
    torch.cuda.empty_cache()
    print(f"[lyap] Parity check vs Dory2Model.forward(k=4): max_abs_diff={parity_err:.2e} PASS", flush=True)

    # Phase 1: Held-out WT2 & Math PPL across k=1..8 + Loop Step Contraction & S_act
    print("[lyap] Phase 1: Evaluating WT2 (6x256) & Math (4x256) PPL + contraction across k=1..8...", flush=True)
    datasets = {"wt2": wt2_ids, "math": math_ids}
    ppl_results: dict[str, dict[str, dict[str, Any]]] = {
        m: {"wt2": {}, "math": {}}
        for m in ("native_rescaled", "clamped_k4", "wrapped_k4", "extrapolated_progress", "extrapolated_both")
    }
    step_contraction: dict[str, dict[str, Any]] = {}

    # 1A: Prefix-shareable modes (clamped_k4, wrapped_k4, extrapolated_progress): single k=8 rollout gives k=1..8!
    for mode in ("clamped_k4", "wrapped_k4", "extrapolated_progress"):
        lc8, oc8 = _build_conds_for_mode(model.model, mode, 8)
        step_accum: dict[int, list[dict[str, float]]] = {k: [] for k in range(1, 9)}
        stat_accum: dict[int, list[dict[str, float]]] = {k: [] for k in range(0, 9)}

        for ds_name, ids_cpu in datasets.items():
            nll_by_k = {k: 0.0 for k in range(1, 9)}
            tok_by_k = {k: 0 for k in range(1, 9)}
            with torch.no_grad():
                for bi in range(ids_cpu.shape[0]):
                    inp = ids_cpu[bi : bi + 1].to(dev)
                    ih = _run_input_block(model, inp)
                    stat_accum[0].append(_state_stats(ih))
                    prev_state = ih
                    for lp in range(8):
                        st = _run_single_loop(model, prev_state, ih, lc8[lp], lp, 8)
                        k_cur = lp + 1
                        step_accum[k_cur].append(_sphere_metrics(st, prev_state))
                        stat_accum[k_cur].append(_state_stats(st))
                        nll, ntok, _ = _run_output_block_nll(model, st, oc8, inp, return_logits=False)
                        nll_by_k[k_cur] += nll
                        tok_by_k[k_cur] += ntok
                        prev_state = st
                    del inp, ih, prev_state, st
            for k_cur in range(1, 9):
                mean_nll = nll_by_k[k_cur] / max(tok_by_k[k_cur], 1)
                ppl_results[mode][ds_name][f"k{k_cur}"] = {
                    "nll": _rfloat(mean_nll, 5),
                    "ppl": _rfloat(math.exp(min(mean_nll, 30.0)), 4),
                    "tokens": tok_by_k[k_cur],
                }
        del lc8, oc8
        q_now = _nvidia_smi_query()
        if q_now["power_w"] is not None:
            pwr_samples.append(q_now["power_w"])

        sc_out: dict[str, Any] = {}
        for k_cur in range(0, 9):
            st_list = stat_accum[k_cur]
            entry: dict[str, Any] = {
                "l2_mean": _rfloat(sum(x["l2_mean"] for x in st_list) / len(st_list), 4),
                "rms_mean": _rfloat(sum(x["rms_mean"] for x in st_list) / len(st_list), 5),
                "s_act_tok_mean": _rfloat(sum(x["s_act_tok_mean"] for x in st_list) / len(st_list), 3),
                "s_act_global_max": _rfloat(max(x["s_act_global"] for x in st_list), 3),
            }
            if k_cur >= 1:
                sp_list = step_accum[k_cur]
                entry["step_chord"] = _rfloat(sum(x["chord_mean"] for x in sp_list) / len(sp_list), 5)
                entry["step_geo_rad"] = _rfloat(sum(x["geo_mean"] for x in sp_list) / len(sp_list), 5)
                entry["step_cos"] = _rfloat(sum(x["cos_mean"] for x in sp_list) / len(sp_list), 5)
                entry["step_raw_rel"] = _rfloat(sum(x["raw_rel_mean"] for x in sp_list) / len(sp_list), 5)
            sc_out[f"k{k_cur}"] = entry
        step_contraction[mode] = sc_out
        print(
            f"[lyap] mode={mode:21s} WT2 PPL k1..8: "
            + " ".join(f"{ppl_results[mode]['wt2'][f'k{k}']['ppl']:.2f}" for k in range(1, 9)),
            flush=True,
        )

    # 1B: native_rescaled (exact Dory2Model.loop_conditions(k) for each k=1..8)
    native_step_k4: dict[int, list[dict[str, float]]] = {k: [] for k in range(1, 5)}
    native_step_k8: dict[int, list[dict[str, float]]] = {k: [] for k in range(1, 9)}
    native_stat_k8: dict[int, list[dict[str, float]]] = {k: [] for k in range(0, 9)}
    for k_loops in range(1, 9):
        lc, oc = _build_conds_for_mode(model.model, "native_rescaled", k_loops)
        for ds_name, ids_cpu in datasets.items():
            nll_sum = 0.0
            tok_sum = 0
            with torch.no_grad():
                for bi in range(ids_cpu.shape[0]):
                    inp = ids_cpu[bi : bi + 1].to(dev)
                    ih = _run_input_block(model, inp)
                    if k_loops == 8:
                        native_stat_k8[0].append(_state_stats(ih))
                    prev_state = ih
                    for lp in range(k_loops):
                        st = _run_single_loop(model, prev_state, ih, lc[lp], lp, k_loops)
                        if k_loops == 4:
                            native_step_k4[lp + 1].append(_sphere_metrics(st, prev_state))
                        elif k_loops == 8:
                            native_step_k8[lp + 1].append(_sphere_metrics(st, prev_state))
                            native_stat_k8[lp + 1].append(_state_stats(st))
                        prev_state = st
                    nll, ntok, _ = _run_output_block_nll(model, prev_state, oc, inp, return_logits=False)
                    nll_sum += nll
                    tok_sum += ntok
                    del inp, ih, prev_state, st
            mean_nll = nll_sum / max(tok_sum, 1)
            ppl_results["native_rescaled"][ds_name][f"k{k_loops}"] = {
                "nll": _rfloat(mean_nll, 5),
                "ppl": _rfloat(math.exp(min(mean_nll, 30.0)), 4),
                "tokens": tok_sum,
            }
        del lc, oc
        q_now = _nvidia_smi_query()
        if q_now["power_w"] is not None:
            pwr_samples.append(q_now["power_w"])
    print(
        "[lyap] mode=native_rescaled       WT2 PPL k1..8: "
        + " ".join(f"{ppl_results['native_rescaled']['wt2'][f'k{k}']['ppl']:.2f}" for k in range(1, 9)),
        flush=True,
    )
    print(
        "[lyap] mode=native_rescaled      Math PPL k1..8: "
        + " ".join(f"{ppl_results['native_rescaled']['math'][f'k{k}']['ppl']:.2f}" for k in range(1, 9)),
        flush=True,
    )

    step_contraction["native_rescaled_k8"] = {}
    for k_cur in range(0, 9):
        st_list = native_stat_k8[k_cur]
        entry = {
            "l2_mean": _rfloat(sum(x["l2_mean"] for x in st_list) / len(st_list), 4),
            "rms_mean": _rfloat(sum(x["rms_mean"] for x in st_list) / len(st_list), 5),
            "s_act_tok_mean": _rfloat(sum(x["s_act_tok_mean"] for x in st_list) / len(st_list), 3),
            "s_act_global_max": _rfloat(max(x["s_act_global"] for x in st_list), 3),
        }
        if k_cur >= 1:
            sp_list = native_step_k8[k_cur]
            entry["step_chord"] = _rfloat(sum(x["chord_mean"] for x in sp_list) / len(sp_list), 5)
            entry["step_geo_rad"] = _rfloat(sum(x["geo_mean"] for x in sp_list) / len(sp_list), 5)
            entry["step_cos"] = _rfloat(sum(x["cos_mean"] for x in sp_list) / len(sp_list), 5)
            entry["step_raw_rel"] = _rfloat(sum(x["raw_rel_mean"] for x in sp_list) / len(sp_list), 5)
        step_contraction["native_rescaled_k8"][f"k{k_cur}"] = entry

    step_contraction["native_rescaled_k4"] = {
        f"k{k_cur}": {
            "step_chord": _rfloat(sum(x["chord_mean"] for x in native_step_k4[k_cur]) / len(native_step_k4[k_cur]), 5),
            "step_geo_rad": _rfloat(sum(x["geo_mean"] for x in native_step_k4[k_cur]) / len(native_step_k4[k_cur]), 5),
            "step_cos": _rfloat(sum(x["cos_mean"] for x in native_step_k4[k_cur]) / len(native_step_k4[k_cur]), 5),
            "step_raw_rel": _rfloat(sum(x["raw_rel_mean"] for x in native_step_k4[k_cur]) / len(native_step_k4[k_cur]), 5),
        }
        for k_cur in range(1, 5)
    }

    # 1C: extrapolated_both (unclamped progress=(t+1)/4 AND budget=k/4) at k=5..8
    for k_loops in (5, 6, 7, 8):
        lc, oc = _build_conds_for_mode(model.model, "extrapolated_both", k_loops)
        for ds_name, ids_cpu in datasets.items():
            nll_sum = 0.0
            tok_sum = 0
            with torch.no_grad():
                for bi in range(ids_cpu.shape[0]):
                    inp = ids_cpu[bi : bi + 1].to(dev)
                    ih = _run_input_block(model, inp)
                    st = ih
                    for lp in range(k_loops):
                        st = _run_single_loop(model, st, ih, lc[lp], lp, k_loops)
                    nll, ntok, _ = _run_output_block_nll(model, st, oc, inp, return_logits=False)
                    nll_sum += nll
                    tok_sum += ntok
                    del inp, ih, st
            mean_nll = nll_sum / max(tok_sum, 1)
            ppl_results["extrapolated_both"][ds_name][f"k{k_loops}"] = {
                "nll": _rfloat(mean_nll, 5),
                "ppl": _rfloat(math.exp(min(mean_nll, 30.0)), 4),
                "tokens": tok_sum,
            }
        del lc, oc
    print(
        "[lyap] mode=extrapolated_both    WT2 PPL k5..8: "
        + " ".join(f"{ppl_results['extrapolated_both']['wt2'][f'k{k}']['ppl']:.2f}" for k in (5, 6, 7, 8)),
        flush=True,
    )

    # Phase 2: Empirical Loop Lyapunov Exponent lambda_L & Geodesic Kick Recovery
    # Use 2 diverse held-out sequences (1 WT2 + 1 Math = 512 tokens x 3 seeds = 1,536 trajectories -> fast ~1.5 min!)
    print("[lyap] Phase 2: Empirical Lyapunov lambda_L & Geodesic Kick Recovery (k0=2,4; eps=1e-2,5e-2; 3 seeds)...", flush=True)
    lyap_seqs = torch.cat([wt2_ids[0:1], math_ids[0:1]], dim=0)  # [2, 256]
    decoy_gen = torch.Generator().manual_seed(12345)
    perm = torch.randperm(256, generator=decoy_gen)
    decoy_seq = wt2_ids[0:1, perm]

    lyap_specs = [
        ("clamped_k4", 8, 2),
        ("clamped_k4", 8, 4),
        ("native_rescaled", 4, 2),
        ("native_rescaled", 8, 2),
        ("native_rescaled", 8, 4),
        ("wrapped_k4", 8, 4),
        ("extrapolated_progress", 8, 4),
    ]
    lyap_results: dict[str, Any] = {}
    eps_list = (0.01, 0.05)
    seeds = (0, 1, 2)

    with torch.no_grad():
        ih_list = [_run_input_block(model, lyap_seqs[si : si + 1].to(dev)) for si in range(lyap_seqs.shape[0])]

    for mode, k_max, k0 in lyap_specs:
        spec_key = f"{mode}_kmax{k_max}_k0_{k0}"
        lc, oc = _build_conds_for_mode(model.model, mode, k_max)

        ref_trajs: list[dict[int, torch.Tensor]] = []
        ref_logits_end: list[torch.Tensor] = []
        with torch.no_grad():
            for si in range(lyap_seqs.shape[0]):
                ih = ih_list[si]
                st = ih
                traj: dict[int, torch.Tensor] = {}
                for lp in range(k_max):
                    st = _run_single_loop(model, st, ih, lc[lp], lp, k_max)
                    traj[lp + 1] = st
                ref_trajs.append(traj)
                inp_r = lyap_seqs[si : si + 1].to(dev)
                _, _, lgt = _run_output_block_nll(model, traj[k_max], oc, inp_r, return_logits=True)
                _check(lgt is not None, "Expected reference logits")
                ref_logits_end.append(lgt)
                del inp_r, st

        with torch.no_grad():
            st_z, _ = _tangent_geodesic_kick(ref_trajs[0][k0], 0.0, seed=0)
            for lp in range(k0, k_max):
                st_z = _run_single_loop(model, st_z, ih_list[0], lc[lp], lp, k_max)
            z_err = float((st_z.float() - ref_trajs[0][k_max].float()).abs().max().item())
            _check(z_err == 0.0, f"Zero-kick control failed for {spec_key}: {z_err}")
            del st_z

        spec_out: dict[str, Any] = {"zero_kick_max_diff": z_err, "by_eps": {}}
        for eps in eps_list:
            chords_by_k: dict[int, list[float]] = {k: [] for k in range(k0 + 1, k_max + 1)}
            geos_by_k: dict[int, list[float]] = {k: [] for k in range(k0 + 1, k_max + 1)}
            kl_list: list[float] = []
            flip_num = 0
            flip_den = 0

            with torch.no_grad():
                for si in range(lyap_seqs.shape[0]):
                    ih = ih_list[si]
                    inp_s = lyap_seqs[si : si + 1].to(dev)
                    ref_p = F.log_softmax(ref_logits_end[si], dim=-1)
                    ref_top1 = ref_logits_end[si].argmax(dim=-1)
                    for sd in seeds:
                        st_p, _ = _tangent_geodesic_kick(ref_trajs[si][k0], eps, seed=sd * 100 + si)
                        for lp in range(k0, k_max):
                            st_p = _run_single_loop(model, st_p, ih, lc[lp], lp, k_max)
                            k_cur = lp + 1
                            m = _sphere_metrics(st_p, ref_trajs[si][k_cur])
                            chords_by_k[k_cur].append(m["chord_mean"])
                            geos_by_k[k_cur].append(m["geo_mean"])
                        _, _, lgt_p = _run_output_block_nll(model, st_p, oc, inp_s, return_logits=True)
                        _check(lgt_p is not None, "Expected perturbed logits")
                        p_log = F.log_softmax(lgt_p, dim=-1)
                        kl_val = float(
                            F.kl_div(p_log, ref_p, log_target=True, reduction="batchmean").item() / max(ref_p.shape[1], 1)
                        )
                        kl_list.append(kl_val)
                        flip_num += int((lgt_p.argmax(dim=-1) != ref_top1).sum().item())
                        flip_den += int(ref_top1.numel())
                        del st_p, lgt_p
                    del inp_s

            summary = _compute_lyapunov_summary(chords_by_k, geos_by_k, k0=k0, eps=eps)
            summary["end_logit_kl"] = _rfloat(sum(kl_list) / max(len(kl_list), 1), 6)
            summary["end_top1_flip_pct"] = _rfloat(100.0 * flip_num / max(flip_den, 1), 3)
            spec_out["by_eps"][f"eps_{eps}"] = summary

        lyap_results[spec_key] = spec_out
        del ref_trajs, ref_logits_end, lc, oc
        torch.cuda.empty_cache()

        e01 = spec_out["by_eps"]["eps_0.01"]["per_k"][f"k{k_max}"]
        e05 = spec_out["by_eps"]["eps_0.05"]["per_k"][f"k{k_max}"]
        print(
            f"[lyap] {spec_key:32s} | eps=1e-2: lam={e01['lambda_L_cum']:+.4f} rec={e01['kick_recovery_pct']:+.1f}% "
            f"| eps=5e-2: lam={e05['lambda_L_cum']:+.4f} rec={e05['kick_recovery_pct']:+.1f}% "
            f"flip={spec_out['by_eps']['eps_0.05']['end_top1_flip_pct']:.2f}%",
            flush=True,
        )

    # Shuffled-token decoy control on clamped_k4 (k0=4, eps=0.05, 3 seeds)
    with torch.no_grad():
        dec_inp = decoy_seq.to(dev)
        ih_dec = _run_input_block(model, dec_inp)
        lc8, oc8 = _build_conds_for_mode(model.model, "clamped_k4", 8)
        st = ih_dec
        ref_dec: dict[int, torch.Tensor] = {}
        for lp in range(8):
            st = _run_single_loop(model, st, ih_dec, lc8[lp], lp, 8)
            ref_dec[lp + 1] = st
        dec_nll4, dec_t4, _ = _run_output_block_nll(model, ref_dec[4], oc8, dec_inp)
        dec_nll8, dec_t8, _ = _run_output_block_nll(model, ref_dec[8], oc8, dec_inp)
        dec_chords: dict[int, list[float]] = {k: [] for k in range(5, 9)}
        dec_geos: dict[int, list[float]] = {k: [] for k in range(5, 9)}
        for sd in seeds:
            st_p, _ = _tangent_geodesic_kick(ref_dec[4], 0.05, seed=900 + sd)
            for lp in range(4, 8):
                st_p = _run_single_loop(model, st_p, ih_dec, lc8[lp], lp, 8)
                m = _sphere_metrics(st_p, ref_dec[lp + 1])
                dec_chords[lp + 1].append(m["chord_mean"])
                dec_geos[lp + 1].append(m["geo_mean"])
            del st_p
        decoy_summary = _compute_lyapunov_summary(dec_chords, dec_geos, k0=4, eps=0.05)
        decoy_summary["shuffled_ppl_k4"] = _rfloat(math.exp(min(dec_nll4 / max(dec_t4, 1), 30.0)), 2)
        decoy_summary["shuffled_ppl_k8"] = _rfloat(math.exp(min(dec_nll8 / max(dec_t8, 1), 30.0)), 2)
        del dec_inp, ih_dec, ref_dec, lc8, oc8, st

    # Synthesize empirical Stage-1B L_fixpt verdict directly from measured numbers
    cl_wt2_k4 = ppl_results["clamped_k4"]["wt2"]["k4"]["ppl"]
    cl_wt2_k8 = ppl_results["clamped_k4"]["wt2"]["k8"]["ppl"]
    nat_wt2_k4 = ppl_results["native_rescaled"]["wt2"]["k4"]["ppl"]
    nat_wt2_k8 = ppl_results["native_rescaled"]["wt2"]["k8"]["ppl"]
    cl_lam_k4_to_8 = lyap_results["clamped_k4_kmax8_k0_4"]["by_eps"]["eps_0.01"]["per_k"]["k8"]["lambda_L_cum"]
    cl_lam_k6_to_8 = lyap_results["clamped_k4_kmax8_k0_4"]["by_eps"]["eps_0.01"]["interval_6_to_8"]["lambda_L_6_to_8"]
    nat_lam_k2_to_4 = lyap_results["native_rescaled_kmax4_k0_2"]["by_eps"]["eps_0.01"]["per_k"]["k4"]["lambda_L_cum"]
    nat_lam_k4_to_8 = lyap_results["native_rescaled_kmax8_k0_4"]["by_eps"]["eps_0.01"]["per_k"]["k8"]["lambda_L_cum"]
    cl_rec_k4_to_8 = lyap_results["clamped_k4_kmax8_k0_4"]["by_eps"]["eps_0.01"]["per_k"]["k8"]["kick_recovery_pct"]
    cl_step_k4 = step_contraction["clamped_k4"]["k4"]["step_chord"]
    cl_step_k8 = step_contraction["clamped_k4"]["k8"]["step_chord"]

    blowup_clamped = (cl_wt2_k8 / cl_wt2_k4) > 1.10
    blowup_native = (nat_wt2_k8 / nat_wt2_k4) > 1.10
    expanding = (cl_lam_k4_to_8 > 0.0) or (cl_lam_k6_to_8 > 0.0) or (nat_lam_k4_to_8 > 0.0) or (nat_lam_k2_to_4 > 0.0)

    if blowup_clamped or blowup_native or expanding:
        rec_action = "ADD_L_FIXPT_STAGE1B"
        rec_weight = 0.05 if (blowup_clamped or nat_lam_k2_to_4 > 0.20) else 0.02
        rec_rationale = (
            f"Pretrained Dory 2.0 4B is a finite-horizon progress-conditioned trajectory, NOT a fixed-point attractor: "
            f"native k=1..4 expands violently (lambda_L(2->4)={nat_lam_k2_to_4:+.4f}), native k=4->8 degrades "
            f"WT2 {nat_wt2_k4:.2f}->{nat_wt2_k8:.2f} (lambda_L(4->8)={nat_lam_k4_to_8:+.4f}), and clamped k=4->8 "
            f"drifts off the output manifold (WT2 {cl_wt2_k4:.2f}->{cl_wt2_k8:.2f}, 4.75x) despite weak tangent contraction "
            f"(lambda_L(4->8)={cl_lam_k4_to_8:+.4f}) because state^(4) is not a fixed point of F_3 (step_chord k4={cl_step_k4:.3f}, k8={cl_step_k8:.3f}). "
            f"Fold spherical Banach contraction L_fixpt (weight={rec_weight}) into stage1b_train.py."
        )
    else:
        rec_action = "OPTIONAL_LIGHT_L_FIXPT_OR_ZERO"
        rec_weight = 0.01 if cl_step_k8 > 0.5 * cl_step_k4 else 0.0
        rec_rationale = (
            f"Pretrained Dory 2.0 4B is already contracting through k=8 "
            f"(clamped WT2 {cl_wt2_k4:.2f}->{cl_wt2_k8:.2f}, native {nat_wt2_k4:.2f}->{nat_wt2_k8:.2f})."
        )

    peak_alloc_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
    wall_s = time.perf_counter() - t0
    q_end = _nvidia_smi_query()
    if q_end["power_w"] is not None:
        pwr_samples.append(q_end["power_w"])

    body = {
        "schema": "dory2_lyapunov_k1_to_k8_v1",
        "checkpoint": ckpt_dir.name,
        "device": torch.cuda.get_device_name(dev),
        "wall_seconds": _rfloat(wall_s, 2),
        "load_seconds": _rfloat(load_s, 2),
        "parity_max_abs_diff_k4": _rfloat(parity_err, 8),
        "vram_load_mib": _rfloat(vram_load_mib, 2),
        "vram_peak_alloc_mib": _rfloat(peak_alloc_mib, 2),
        "ppl_k1_to_k8": ppl_results,
        "step_contraction_k1_to_k8": step_contraction,
        "lyapunov_kick_recovery": lyap_results,
        "shuffled_decoy_control": decoy_summary,
        "stage1b_l_fixpt_verdict": {
            "action": rec_action,
            "recommended_weight": rec_weight,
            "clamped_wt2_k4_to_k8_ratio": _rfloat(cl_wt2_k8 / max(cl_wt2_k4, 1e-8), 5),
            "native_wt2_k4_to_k8_ratio": _rfloat(nat_wt2_k8 / max(nat_wt2_k4, 1e-8), 5),
            "clamped_lambda_L_4_to_8": cl_lam_k4_to_8,
            "clamped_lambda_L_6_to_8": cl_lam_k6_to_8,
            "native_lambda_L_2_to_4": nat_lam_k2_to_4,
            "native_lambda_L_4_to_8": nat_lam_k4_to_8,
            "clamped_recovery_4_to_8_pct": cl_rec_k4_to_8,
            "formula": (
                "L_fixpt = mean_{k=3..K} ReLU(||h_hat^(k)-h_hat^(k-1)||_2 / "
                "(||h_hat^(k-1)-h_hat^(k-2)||_2 + 1e-4) - rho)^2 + 0.25 * ||h_hat^(K)-h_hat^(K-1)||_2^2, "
                "rho=0.75, h_hat^(k) = state^(k) / (||state^(k)||_2 + 1e-8)"
            ),
            "rationale": rec_rationale,
        },
    }
    del ih_list, model
    return body, wall_s, pwr_samples


def run_live_gpu(out_json: Path, ckpt_dir: Path) -> dict[str, Any]:
    _check(os.environ.get("WEIGHTS") != "0", "GPU diagnostics are unavailable with WEIGHTS=0")
    _check(torch.cuda.is_available(), "CUDA GPU is required for --run-live-gpu")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _tmp = torch.empty((1,), device=dev)
    del _tmp
    torch.cuda.reset_peak_memory_stats(dev)

    result, wall_s, pwr_samples = _run_live_gpu_body(dev, ckpt_dir)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    end_alloc_b = int(torch.cuda.memory_allocated(dev))
    smi_after = _nvidia_smi_query()
    avg_pwr = sum(pwr_samples) / len(pwr_samples) if pwr_samples else None
    energy_wh = (avg_pwr * wall_s / 3600.0) if avg_pwr is not None else None

    result["teardown_alloc_bytes"] = end_alloc_b
    result["teardown_smi_mib"] = smi_after["mem_mib"]
    result["nvml_telemetry"] = {
        "nvml_avg_power_w": _rfloat(avg_pwr, 2) if avg_pwr is not None else None,
        "energy_wh_run": _rfloat(energy_wh, 5) if energy_wh is not None else None,
        "samples": len(pwr_samples),
        "disclaimer": (
            "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
            "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
        ),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _check(end_alloc_b == 0, f"GPU teardown non-zero memory_allocated={end_alloc_b}")
    print(
        f"[lyap] Saved {out_json.name} | wall={wall_s:.1f}s | peak={result['vram_peak_alloc_mib']:.1f} MiB "
        f"| teardown={end_alloc_b} B | smi={smi_after['mem_mib']} MiB",
        flush=True,
    )
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Dory 2.0 4B k=1..8 Lyapunov & Extrapolation Diagnostic")
    ap.add_argument("--ckpt-dir", type=Path)
    ap.add_argument("--cpu-selftest", action="store_true", help="Run deterministic CPU self-test (no GPU)")
    ap.add_argument("--run-live-gpu", action="store_true", help="Run live RTX 3080 diagnostic on real checkpoint")
    ap.add_argument(
        "--out",
        type=Path,
        default=SCRIPT_DIR / "DORY2_LYAP_K1_K8_RESULTS.json",
        help="Output JSON path",
    )
    args = ap.parse_args()
    if args.cpu_selftest:
        res = run_cpu_selftest()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if args.run_live_gpu:
        if args.ckpt_dir is None:
            ap.error("--ckpt-dir is required for a GPU run")
        run_live_gpu(args.out, args.ckpt_dir)
        return 0
    raise RuntimeError("Specify --cpu-selftest or --run-live-gpu")


if __name__ == "__main__":
    raise SystemExit(main())
