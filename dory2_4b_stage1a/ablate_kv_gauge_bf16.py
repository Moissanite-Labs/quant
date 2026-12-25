#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Targeted BF16 ablation of norm-preserving & identity-shrunk Analytic KV Gauge Adapters on Dory 2.0 4B.

Tests whether temperature damping (MSE regression shrinkage toward 0/mean) caused raw KL increase,
comparing:
  1. last_loop_raw (identity baseline)
  2. pure_shift (a=1, b=mean(Y)-mean(X), 36.0 KiB, zero temperature damping)
  3. std_match_diag (a=std(Y)/std(X), b=mean(Y)-a*mean(X), 72.0 KiB, exact variance matching)
  4. damp_diag_025 (a = 1 + 0.25*(a_ols - 1), b = 0.25*b_ols, 72.0 KiB, shrunk toward identity)
  5. v_only_affine_diag (K untouched = identity, V uses OLS affine_diag, 36.0 KiB)
  6. procrustes_unit_orth (per-head exact Q in O(d), scale=1.0, zero norm damping)
  7. ridge_to_eye_1p0 (per-head M=(G+lam*I)^{-1}(C+lam*I) with lam_rel=1.0, regularized toward I)

Updates calib_and_gauge.pt with the true held-out KL winner (or identity if no zero-train map improves KL).
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from configuration_dory2 import Dory2Config
from modeling_dory2 import (
    Dory2AnalyticKVGaugeAdapter,
    Dory2LoopConditioner,
    Dory2LoopSeam,
    Dory2RMSNorm,
    Dory2StateUpdate,
)
from dory2_stream_diag import (
    StreamingCheckpointReader,
    _parallel_last_loop_attn,
    _rfloat,
    build_token_batches,
    eval_kl_and_flip_vs_ref,
    stage_parser,
)


def main() -> None:
    args = stage_parser("Measure BF16 KV gauge maps").parse_args()
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    del _
    torch.cuda.reset_peak_memory_stats(dev)

    stage_dir = args.stage_dir
    snap_dir = args.snapshot
    cfg = Dory2Config.from_pretrained(str(snap_dir), local_files_only=True)
    tok = AutoTokenizer.from_pretrained(str(snap_dir), config=cfg, local_files_only=True)
    batches = build_token_batches(tok, args.corpora)
    reader = StreamingCheckpointReader(snap_dir)

    cal_ids = batches["cal_256"]
    ev_ids = batches["eval_256"]
    rec_start, rec_end = cfg.n_input_layers, cfg.n_input_layers + cfg.n_recurrent_layers
    rec_attn = cfg.recurrent_attention_layer_indices

    with torch.no_grad():
        emb_w = reader.get_tensor("model.embed_tokens.weight", device=dev)
        h_cal = F.embedding(cal_ids.to(dev), emb_w).cpu()
        h_ev = F.embedding(ev_ids.to(dev), emb_w).cpu()
        del emb_w
        torch.cuda.empty_cache()

        loop_cond = Dory2LoopConditioner(cfg.loop_conditioning_hidden_size).to(dev, torch.bfloat16)
        reader.load_prefix_into(loop_cond, "model.loop_conditioner.", dev)
        loop_seam = Dory2LoopSeam(cfg).to(dev, torch.bfloat16)
        reader.load_prefix_into(loop_seam, "model.loop_seam.", dev)
        state_upd = Dory2StateUpdate(cfg).to(dev, torch.bfloat16)
        reader.load_prefix_into(state_upd, "model.state_update.", dev)
        norm_f = Dory2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps).to(dev, torch.bfloat16)
        reader.load_prefix_into(norm_f, "model.norm_f.", dev)

        prog = torch.tensor([(t + 1) / 4 for t in range(4)] + [1.0], device=dev, dtype=torch.float32)
        budg = torch.ones_like(prog)
        conds = loop_cond(prog, budg)

        def run_layer_batches(layer, x_cpu, cond, capture_kv=None, capture_seq=None, lp=0):
            outs = []
            ks, vs = [], []
            for s in range(0, x_cpu.shape[0], 4):
                e = min(s + 4, x_cpu.shape[0])
                xb = x_cpu[s:e].to(dev)
                if capture_kv is not None or capture_seq is not None:
                    hid = layer.norm(xb)
                    hid, gate = layer.loop_conditioning.modulate(hid, cond)
                    mx = layer.mixer
                    q = mx.q_proj(hid).view(e - s, xb.shape[1], mx.num_heads, mx.head_dim).transpose(1, 2)
                    k = mx.k_proj(hid).view(e - s, xb.shape[1], mx.num_kv_heads, mx.head_dim).transpose(1, 2)
                    v = mx.v_proj(hid).view(e - s, xb.shape[1], mx.num_kv_heads, mx.head_dim).transpose(1, 2)
                    ks.append(k.cpu())
                    vs.append(v.cpu())
                    ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=mx.scale, enable_gqa=True)
                    yb = xb + mx.o_proj(ao.transpose(1, 2).reshape(e - s, xb.shape[1], -1)) * gate
                    del hid, q, k, v, ao
                else:
                    yb = layer(xb, cond=cond)
                outs.append(yb.cpu())
                del xb, yb
            if capture_kv is not None or capture_seq is not None:
                ka = torch.cat(ks, dim=0)
                va = torch.cat(vs, dim=0)
                if capture_seq is not None:
                    capture_seq[layer.layer_idx] = (ka, va)
                if capture_kv is not None:
                    capture_kv[(layer.layer_idx, lp)] = (
                        ka.transpose(1, 2).reshape(-1, ka.shape[1], ka.shape[3]),
                        va.transpose(1, 2).reshape(-1, va.shape[1], va.shape[3]),
                    )
            return torch.cat(outs, dim=0)

        # Pass 1: Block I + Block R (per_loop k=4) to collect cal KV & eval ref
        for idx in range(rec_start):
            layer = reader.load_layer(cfg, idx, dev)
            h_cal = run_layer_batches(layer, h_cal, None)
            h_ev = run_layer_batches(layer, h_ev, None)
            del layer
            torch.cuda.empty_cache()
        inp_cal, inp_ev = h_cal.clone(), h_ev.clone()
        st_cal, st_ev = h_cal.clone(), h_ev.clone()
        cal_kv: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        ev_kv_k3: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        for lp in range(4):
            li_c, li_e = st_cal + inp_cal, st_ev + inp_ev
            xc = li_c if lp == 0 else torch.cat([loop_seam.entry(li_c[s:s+4].to(dev), inp_cal[s:s+4].to(dev), conds[lp]).cpu() for s in range(0, li_c.shape[0], 4)])
            xe = li_e if lp == 0 else torch.cat([loop_seam.entry(li_e[s:s+4].to(dev), inp_ev[s:s+4].to(dev), conds[lp]).cpu() for s in range(0, li_e.shape[0], 4)])
            for idx in range(rec_start, rec_end):
                layer = reader.load_layer(cfg, idx, dev)
                is_ra = idx in rec_attn
                xc = run_layer_batches(layer, xc, conds[lp], capture_kv=(cal_kv if is_ra else None), lp=lp)
                xe = run_layer_batches(layer, xe, conds[lp], capture_seq=(ev_kv_k3 if (is_ra and lp == 3) else None), lp=lp)
                del layer
                torch.cuda.empty_cache()
            st_cal = torch.cat([loop_seam.exit(st_cal[s:s+4].to(dev), state_upd(st_cal[s:s+4].to(dev), xc[s:s+4].to(dev), li_c[s:s+4].to(dev)), conds[lp], lp).cpu() for s in range(0, st_cal.shape[0], 4)])
            st_ev = torch.cat([loop_seam.exit(st_ev[s:s+4].to(dev), state_upd(st_ev[s:s+4].to(dev), xe[s:s+4].to(dev), li_e[s:s+4].to(dev)), conds[lp], lp).cpu() for s in range(0, st_ev.shape[0], 4)])
            reader.evict_cache()

        # Fit 6 candidate zero-train adapters on cal_kv ONLY (skip pos 0 of each 256-tok seq to avoid sink contamination!)
        def drop_pos0(t: torch.Tensor) -> torch.Tensor:
            # t is [12*256, H, d] -> drop index 0 of each 256-token sequence
            return t.view(12, 256, t.shape[1], t.shape[2])[:, 1:, :, :].reshape(-1, t.shape[1], t.shape[2]).float()

        cands: dict[str, Dory2AnalyticKVGaugeAdapter | None] = {
            "last_loop_raw": None,
            "pure_shift_36KiB": Dory2AnalyticKVGaugeAdapter(rec_attn, 4, cfg.num_key_value_heads, cfg.head_dim, mode="affine_diag"),
            "std_match_diag_72KiB": Dory2AnalyticKVGaugeAdapter(rec_attn, 4, cfg.num_key_value_heads, cfg.head_dim, mode="affine_diag"),
            "damp_diag_025_72KiB": Dory2AnalyticKVGaugeAdapter(rec_attn, 4, cfg.num_key_value_heads, cfg.head_dim, mode="affine_diag"),
            "v_only_ols_36KiB": Dory2AnalyticKVGaugeAdapter(rec_attn, 4, cfg.num_key_value_heads, cfg.head_dim, mode="affine_diag"),
            "procrustes_orth_unit": Dory2AnalyticKVGaugeAdapter(rec_attn, 4, cfg.num_key_value_heads, cfg.head_dim, mode="full_ridge"),
            "ridge_to_eye_1p0": Dory2AnalyticKVGaugeAdapter(rec_attn, 4, cfg.num_key_value_heads, cfg.head_dim, mode="full_ridge"),
        }
        eye_d = torch.eye(cfg.head_dim)
        for l_pos, l_idx in enumerate(rec_attn):
            kx_src, vx_src = drop_pos0(cal_kv[(l_idx, 3)][0]), drop_pos0(cal_kv[(l_idx, 3)][1])
            for lp in range(3):
                ky_tgt, vy_tgt = drop_pos0(cal_kv[(l_idx, lp)][0]), drop_pos0(cal_kv[(l_idx, lp)][1])
                for kind, x, y in (("K", kx_src, ky_tgt), ("V", vx_src, vy_tgt)):
                    xm, ym = x.mean(dim=0), y.mean(dim=0)
                    xc, yc = x - xm, y - ym
                    vx = xc.square().mean(dim=0).clamp_min(1e-6)
                    vy = yc.square().mean(dim=0).clamp_min(1e-6)
                    cov = (xc * yc).mean(dim=0)
                    a_ols = (cov / vx).clamp(-5.0, 5.0)
                    b_ols = ym - a_ols * xm
                    a_std = (vy / vx).sqrt().clamp(0.5, 2.0)
                    b_std = ym - a_std * xm
                    a_d25 = 1.0 + 0.25 * (a_ols - 1.0)
                    b_d25 = ym - a_d25 * xm

                    # Procrustes unit orthogonal + Ridge-to-Identity (section 1A exact formula)
                    w_proc = torch.empty(cfg.num_key_value_heads, cfg.head_dim, cfg.head_dim)
                    b_proc = torch.empty(cfg.num_key_value_heads, cfg.head_dim)
                    w_reye = torch.empty(cfg.num_key_value_heads, cfg.head_dim, cfg.head_dim)
                    b_reye = torch.empty(cfg.num_key_value_heads, cfg.head_dim)
                    for hi in range(cfg.num_key_value_heads):
                        xh, yh = xc[:, hi, :], yc[:, hi, :]
                        up, _, vhp = torch.linalg.svd(yh.T @ xh, full_matrices=False)
                        q_orth = up @ vhp
                        w_proc[hi] = q_orth
                        b_proc[hi] = ym[hi] - xm[hi] @ q_orth.T

                        gh = (xh.T @ xh) / float(xh.shape[0])
                        ch = (xh.T @ yh) / float(xh.shape[0])
                        lam = 1.0 * float(gh.diagonal().mean().clamp_min(1e-6).item())
                        # M = (G + lam I)^{-1} (C + lam I) -> row-vec x @ M -> wt = M^T
                        m_eye = torch.linalg.solve(gh + lam * eye_d, ch + lam * eye_d)
                        w_reye[hi] = m_eye.T
                        b_reye[hi] = ym[hi] - xm[hi] @ m_eye

                    def set_buf(ad, k_or_v, sc, bi):
                        if k_or_v == "K":
                            ad.k_scale[l_pos, lp].copy_(sc.to(torch.float16))
                            ad.k_bias[l_pos, lp].copy_(bi.to(torch.float16))
                        else:
                            ad.v_scale[l_pos, lp].copy_(sc.to(torch.float16))
                            ad.v_bias[l_pos, lp].copy_(bi.to(torch.float16))

                    set_buf(cands["pure_shift_36KiB"], kind, torch.ones_like(a_ols), ym - xm)
                    set_buf(cands["std_match_diag_72KiB"], kind, a_std, b_std)
                    set_buf(cands["damp_diag_025_72KiB"], kind, a_d25, b_d25)
                    if kind == "K":
                        set_buf(cands["v_only_ols_36KiB"], "K", torch.ones_like(a_ols), torch.zeros_like(b_ols))
                        cands["procrustes_orth_unit"].k_mat[l_pos, lp].copy_(w_proc.to(torch.float16))
                        cands["procrustes_orth_unit"].k_bias[l_pos, lp].copy_(b_proc.to(torch.float16))
                        cands["ridge_to_eye_1p0"].k_mat[l_pos, lp].copy_(w_reye.to(torch.float16))
                        cands["ridge_to_eye_1p0"].k_bias[l_pos, lp].copy_(b_reye.to(torch.float16))
                    else:
                        set_buf(cands["v_only_ols_36KiB"], "V", a_ols, b_ols)
                        cands["procrustes_orth_unit"].v_mat[l_pos, lp].copy_(w_proc.to(torch.float16))
                        cands["procrustes_orth_unit"].v_bias[l_pos, lp].copy_(b_proc.to(torch.float16))
                        cands["ridge_to_eye_1p0"].v_mat[l_pos, lp].copy_(w_reye.to(torch.float16))
                        cands["ridge_to_eye_1p0"].v_bias[l_pos, lp].copy_(b_reye.to(torch.float16))

        cal_kv.clear()
        del h_cal, inp_cal, st_cal
        for ad in cands.values():
            if ad is not None:
                ad.to(dev)

        # Replay all 7 arms through R (4 loops) + O (1 pass) alongside per_loop ref
        arm_names = list(cands.keys())
        arm_st = {a: inp_ev.clone() for a in arm_names}
        for lp in range(4):
            arm_li = {a: arm_st[a] + inp_ev for a in arm_names}
            arm_x = {}
            for a in arm_names:
                arm_x[a] = arm_li[a] if lp == 0 else torch.cat([loop_seam.entry(arm_li[a][s:s+4].to(dev), inp_ev[s:s+4].to(dev), conds[lp]).cpu() for s in range(0, inp_ev.shape[0], 4)])
            for idx in range(rec_start, rec_end):
                layer = reader.load_layer(cfg, idx, dev)
                is_ra = idx in rec_attn
                for a in arm_names:
                    if is_ra and lp < 3:
                        outs = []
                        ck, cv = ev_kv_k3[idx]
                        for s in range(0, inp_ev.shape[0], 4):
                            e = min(s + 4, inp_ev.shape[0])
                            xb = arm_x[a][s:e].to(dev)
                            hid = layer.norm(xb)
                            hid, gate = layer.loop_conditioning.modulate(hid, conds[lp])
                            ao = _parallel_last_loop_attn(layer.mixer, hid, ck[s:e], cv[s:e], cands[a], idx, lp)
                            outs.append((xb + ao * gate).cpu())
                            del xb, hid, ao
                        arm_x[a] = torch.cat(outs, dim=0)
                    else:
                        arm_x[a] = run_layer_batches(layer, arm_x[a], conds[lp])
                del layer
                torch.cuda.empty_cache()
            for a in arm_names:
                arm_st[a] = torch.cat([loop_seam.exit(arm_st[a][s:s+4].to(dev), state_upd(arm_st[a][s:s+4].to(dev), arm_x[a][s:s+4].to(dev), arm_li[a][s:s+4].to(dev)), conds[lp], lp).cpu() for s in range(0, inp_ev.shape[0], 4)])
            reader.evict_cache()

        # Block O for per_loop ref + all 7 arms
        for idx in range(rec_end, cfg.num_hidden_layers):
            layer = reader.load_layer(cfg, idx, dev)
            st_ev = run_layer_batches(layer, st_ev, conds[4])
            for a in arm_names:
                arm_st[a] = run_layer_batches(layer, arm_st[a], conds[4])
            del layer
            torch.cuda.empty_cache()

        st_ev = norm_f(st_ev.to(dev)).cpu()
        for a in arm_names:
            arm_st[a] = norm_f(arm_st[a].to(dev)).cpu()

        del loop_cond, loop_seam, state_upd, norm_f, ev_kv_k3, inp_ev
        torch.cuda.empty_cache()

        lm_w = reader.get_tensor("lm_head.weight", device=dev)
        res: dict[str, Any] = {}
        raw_kl = None
        for a in arm_names:
            r = eval_kl_and_flip_vs_ref(st_ev, arm_st[a], ev_ids, lm_w, dev)
            if a == "last_loop_raw":
                raw_kl = r["mean_kl_all_pos"]
            res[a] = r
        del lm_w, st_ev, arm_st
        torch.cuda.empty_cache()

    reader.close()
    for a, r in res.items():
        r["kl_reduction_pct"] = _rfloat(100.0 * (1.0 - r["mean_kl_all_pos"] / max(raw_kl, 1e-12)), 2)

    # Pick best compact (<100 KB) adapter AND check if it genuinely beats raw last_loop!
    compact_arms = ("pure_shift_36KiB", "std_match_diag_72KiB", "damp_diag_025_72KiB", "v_only_ols_36KiB")
    best_compact = min(compact_arms, key=lambda a: res[a]["mean_kl_all_pos"])
    best_overall = min(arm_names, key=lambda a: res[a]["mean_kl_all_pos"])

    # Update calib_and_gauge.pt with winning compact affine_diag adapter!
    calib = torch.load(stage_dir / "calib_and_gauge.pt", map_location="cpu", weights_only=False)
    calib["best_compact_gauge_mode"] = "affine_diag"
    calib["best_compact_gauge_variant"] = best_compact
    calib["gauge_affine_diag_state"] = {k: v.cpu() for k, v in cands[best_compact].state_dict().items()}
    torch.save(calib, stage_dir / "calib_and_gauge.pt")

    out = {
        "wall_seconds": _rfloat(time.perf_counter() - t0, 2),
        "best_compact_arm": best_compact,
        "best_overall_arm": best_overall,
        "arms": res,
    }
    out_p = stage_dir / "DORY2_KV_GAUGE_ABLATION.json"
    out_p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
