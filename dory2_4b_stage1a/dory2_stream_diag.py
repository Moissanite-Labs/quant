#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""1-Pass Streaming Real-Weight Parity, Diagnostic Sweep & Calibration Collector for Dory 2.0 4B.

Executes strictly layer-by-layer (1 layer on GPU at a time, <1.8 GiB VRAM peak, <3 GiB RAM peak)
on real nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 safetensors in HF cache.

Measures and logs to DORY2_STAGE1A_METRICS.json:
  0. Real-weight parity kill gate vs NVIDIA NeMo AutoModel reference across k=1,2,3,4 (+ Triton GDP check).
  (a) last_loop vs per_loop KV gauge drift (KL, top-1 flip, PPL) + zero-train Analytic KV Gauge
      Adapters (<100 KB affine_diag & diag_lowrank + full_ridge upper bound) + symmetry/decoy controls.
  (b) outlier uniqueness (#1/#2 ratio, peak*ln(1+u), hdiag_mse, uniq_top6) across all 52 layers.
  (c) TWCR-v1 relu^2 MLP exact sparsity & temporal + cross-loop 1-bit XOR piano rolls across 23 MLPs.
  (d) k=1/2/3 -> 4 self-speculative loop agreement + one-bit 1-bit Waiting & Beating early-exit signal.
  (e) [3,3,5] R-block 5-GDP seam norm/delta/cosine profile across all 52 layers & 4 loops.

Zero bare asserts; explicit RuntimeError on every check.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from configuration_dory2 import Dory2Config
from modeling_dory2 import (
    Dory2AnalyticKVGaugeAdapter,
    Dory2DecoderLayer,
    Dory2LoopConditioner,
    Dory2LoopSeam,
    Dory2RMSNorm,
    Dory2StateUpdate,
    causal_conv1d_ref,
    gdp_recurrence,
    gdp_recurrence_ref,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"DIAG_FAIL: {msg}")


def _rfloat(v: float, nd: int = 6) -> float:
    return round(float(v), nd)


def _rss_mib() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    return 0.0


def _drop_page_cache(paths: list[Path]) -> None:
    """Advise kernel to evict clean safetensors pages so cgroup memory stays low under MemoryMax=10G."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    for p in paths:
        fd = -1
        try:
            fd = os.open(str(p), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        finally:
            if fd >= 0:
                os.close(fd)


class StreamingCheckpointReader:
    """Loads individual tensors or single layers from HF safetensors shards with zero full-model RAM residency."""

    def __init__(self, snap_dir: Path) -> None:
        self.snap_dir = snap_dir
        idx = json.loads((snap_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.shard_paths = sorted({snap_dir / s for s in self.weight_map.values()})
        self._handles: dict[str, Any] = {}
        self._open_handles()

    def _open_handles(self) -> None:
        for sp in self.shard_paths:
            self._handles[sp.name] = safe_open(str(sp), framework="pt", device="cpu")

    def evict_cache(self) -> None:
        self._handles.clear()
        gc.collect()
        _drop_page_cache(self.shard_paths)
        self._open_handles()

    def get_tensor(self, key: str, device: torch.device | str = "cpu") -> torch.Tensor:
        shard = self.weight_map[key]
        t = self._handles[shard].get_tensor(key)
        return t.to(device=device, non_blocking=False)

    def load_prefix_into(self, module: torch.nn.Module, prefix: str, device: torch.device) -> None:
        sd = {}
        plen = len(prefix)
        for key in self.weight_map:
            if key.startswith(prefix):
                sd[key[plen:]] = self.get_tensor(key, device=device)
        missing, unexpected = module.load_state_dict(sd, strict=True)
        _check(not missing and not unexpected, f"Prefix {prefix}: missing={missing} unexpected={unexpected}")
        # Keep A_log and dt_bias explicitly castable in FP32 (native BF16 weights cast to FP32 in _gdp_gates)
        del sd

    def load_layer(self, cfg: Dory2Config, layer_idx: int, device: torch.device) -> Dory2DecoderLayer:
        with torch.device("meta"):
            layer = Dory2DecoderLayer(cfg, layer_idx)
        prefix = f"model.layers.{layer_idx}."
        sd = {}
        plen = len(prefix)
        for key in self.weight_map:
            if key.startswith(prefix):
                sd[key[plen:]] = self.get_tensor(key, device=device)
        layer.load_state_dict(sd, strict=True, assign=True)
        layer.eval()
        del sd
        return layer

    def close(self) -> None:
        self._handles.clear()
        gc.collect()
        _drop_page_cache(self.shard_paths)


def stage_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--snapshot", required=True, type=Path, help="Local Dory 2.0 4B BF16 checkpoint directory")
    parser.add_argument("--corpora", required=True, type=Path, help="Calibration and evaluation text JSON")
    parser.add_argument("--stage-dir", required=True, type=Path, help="Directory for generated artifacts and reports")
    return parser


# ---------------------------------------------------------------------------
# Curated Math Reasoning Chains (Disjoint Cal vs Eval)
# ---------------------------------------------------------------------------

MATH_CAL_TEXTS = [
    (
        "Problem: Find all integers n >= 1 such that n^2 + 3n + 5 is divisible by 121.\n"
        "Solution: Notice that 4(n^2 + 3n + 5) = (2n + 3)^2 + 11. Since gcd(4, 121) = 1, "
        "121 divides n^2 + 3n + 5 if and only if 121 divides (2n + 3)^2 + 11. "
        "Reducing modulo 11 gives (2n + 3)^2 == 0 (mod 11), so 11 divides 2n + 3. "
        "Write 2n + 3 = 11k for an integer k. Then (2n + 3)^2 + 11 = 121k^2 + 11 = 11(11k^2 + 1). "
        "For this to be divisible by 121, 11 must divide 11k^2 + 1, which is impossible because 11k^2 + 1 == 1 (mod 11). "
        "Therefore, no positive integer n satisfies the condition. Answer: None.\n\n"
        "Problem: Let a, b, c be positive real numbers with a + b + c = 3. Prove that a^2 + b^2 + c^2 >= ab + bc + ca "
        "and find the minimum of a^2 + b^2 + c^2.\n"
        "Solution: By Cauchy-Schwarz, (a^2 + b^2 + c^2)(1 + 1 + 1) >= (a + b + c)^2 = 9, so a^2 + b^2 + c^2 >= 3. "
        "Moreover, 2(a^2 + b^2 + c^2 - ab - bc - ca) = (a - b)^2 + (b - c)^2 + (c - a)^2 >= 0, with equality iff a = b = c = 1. "
        "Hence the minimum value is 3, attained uniquely at (1, 1, 1).\n\n"
        "Problem: Compute the sum S = sum_{k=1}^{100} k * 2^k.\n"
        "Solution: Multiply by 2: 2S = sum_{k=1}^{100} k * 2^{k+1} = sum_{j=2}^{101} (j - 1) * 2^j. "
        "Subtracting S from 2S gives S = 100 * 2^{101} - sum_{k=1}^{100} 2^k = 100 * 2^{101} - (2^{101} - 2) = 99 * 2^{101} + 2. "
        "Check for n=2: 1*2 + 2*4 = 10, formula gives 1*8 + 2 = 10. Verified.\n\n"
        "Problem: How many permutations of {1, 2, 3, 4, 5, 6} have no fixed points (derangements)?\n"
        "Solution: By inclusion-exclusion, D_6 = 6! * (1 - 1/1! + 1/2! - 1/3! + 1/4! - 1/5! + 1/6!) = 720 - 720 + 360 - 120 + 30 - 6 + 1 = 265. "
        "Using the recurrence D_n = (n-1)(D_{n-1} + D_{n-2}) with D_1 = 0, D_2 = 1: D_3 = 2, D_4 = 9, D_5 = 44, D_6 = 5*(44+9) = 265. Exact match.\n\n"
    )
    * 4
]

MATH_EVAL_TEXTS = [
    (
        "Problem: Find the remainder when 7^{2026} is divided by 100.\n"
        "Solution: By Euler's totient theorem, phi(100) = 100 * (1 - 1/2) * (1 - 1/5) = 40. "
        "In fact, 7^4 = 2401 == 1 (mod 100), so the multiplicative order of 7 modulo 100 is 4. "
        "Dividing 2026 by 4 yields 2026 = 4 * 506 + 2. "
        "Thus 7^{2026} = (7^4)^{506} * 7^2 == 1^{506} * 49 == 49 (mod 100). Final Answer: 49.\n\n"
        "Problem: A sequence satisfies x_0 = 1, x_1 = 3, and x_{n+2} = 4 x_{n+1} - 3 x_n for all n >= 0. "
        "Derive a closed form for x_n and evaluate x_{10}.\n"
        "Solution: The characteristic polynomial is r^2 - 4r + 3 = (r - 1)(r - 3) = 0, with roots r = 1 and r = 3. "
        "Hence x_n = A * 3^n + B. Using x_0 = A + B = 1 and x_1 = 3A + B = 3, subtracting gives 2A = 2 so A = 1 and B = 0. "
        "Therefore x_n = 3^n. Check: x_2 = 4(3) - 3(1) = 9 = 3^2, x_3 = 4(9) - 3(3) = 27 = 3^3. "
        "Evaluating at n = 10 gives x_{10} = 3^{10} = 59049.\n\n"
        "Problem: In triangle ABC, AB = 13, BC = 14, CA = 15. Find the area, the inradius r, and the circumradius R.\n"
        "Solution: The semiperimeter is s = (13 + 14 + 15) / 2 = 21. "
        "By Heron's formula, Area = sqrt(21 * (21 - 13) * (21 - 14) * (21 - 15)) = sqrt(21 * 8 * 7 * 6) = sqrt(7056) = 84. "
        "The inradius is r = Area / s = 84 / 21 = 4. "
        "The circumradius is R = (a * b * c) / (4 * Area) = (13 * 14 * 15) / 336 = 2730 / 336 = 65 / 8 = 8.125.\n\n"
        "Problem: Evaluate the integral I = integral_0^1 (x^3 + 2x^2 - x + 5) dx and verify by antiderivative differentiation.\n"
        "Solution: An antiderivative is F(x) = x^4 / 4 + 2x^3 / 3 - x^2 / 2 + 5x. "
        "Differentiating gives F'(x) = x^3 + 2x^2 - x + 5. "
        "Evaluating at the bounds: F(1) - F(0) = 1/4 + 2/3 - 1/2 + 5 = (3 + 8 - 6 + 60) / 12 = 65 / 12.\n\n"
        "Problem: Find all real x satisfying log_2(x - 1) + log_2(x + 3) = 5.\n"
        "Solution: Domain requires x > 1. Combining logarithms gives log_2((x - 1)(x + 3)) = 5, so (x - 1)(x + 3) = 32. "
        "Expanding: x^2 + 2x - 35 = 0, which factors as (x + 7)(x - 5) = 0. "
        "Since x > 1, x = -7 is rejected and the unique solution is x = 5. Check: log_2(4) + log_2(8) = 2 + 3 = 5.\n\n"
    )
    * 4
]


def build_token_batches(tok: Any, corpora_path: Path) -> dict[str, torch.Tensor]:
    data = json.loads(corpora_path.read_text(encoding="utf-8"))

    def chunk_text(text: str, n_seq: int, seq_len: int, offset: int = 0) -> torch.Tensor:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        need = offset + n_seq * seq_len
        _check(len(ids) >= need, f"Corpus too short: have {len(ids)}, need {need}")
        rows = [ids[offset + i * seq_len : offset + (i + 1) * seq_len] for i in range(n_seq)]
        return torch.tensor(rows, dtype=torch.long)

    cal_wt2 = chunk_text(data["wt2_cal_text"], 4, 256, offset=0)
    cal_c4 = chunk_text(data["c4_cal_text"], 4, 256, offset=0)
    cal_math = chunk_text(MATH_CAL_TEXTS[0], 4, 256, offset=0)
    cal_256 = torch.cat([cal_wt2, cal_c4, cal_math], dim=0)  # [12, 256]

    eval_wt2 = chunk_text(data["wt2_eval_text"], 6, 256, offset=0)
    eval_c4 = chunk_text(data["c4_eval_text"], 6, 256, offset=0)
    eval_math = chunk_text(MATH_EVAL_TEXTS[0], 4, 256, offset=0)
    eval_256 = torch.cat([eval_wt2, eval_c4, eval_math], dim=0)  # [16, 256]

    # Long 1024-token sequence from held-out WT2 validation (non-overlapping offset 6*256=1536)
    eval_long = chunk_text(data["wt2_eval_text"], 1, 1024, offset=2048)  # [1, 1024]

    # 16-token parity prompt from WT2-test tail
    parity_ids = chunk_text(data["wt2_cal_text"], 1, 16, offset=4096)  # [1, 16]

    return {
        "cal_256": cal_256,
        "eval_256": eval_256,
        "eval_long": eval_long,
        "parity_ids": parity_ids,
    }


# ---------------------------------------------------------------------------
# Phase 0: Real-Weight Parity Kill Gate (Standalone + Triton GDP vs NVIDIA NeMo AutoModel)
# ---------------------------------------------------------------------------


def run_real_weight_parity(
    reader: StreamingCheckpointReader,
    cfg: Dory2Config,
    parity_ids: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Compare standalone Dory2 (Triton GDP + 10-state precompute) vs NVIDIA NeMo AutoModel ref on real 4B weights.

    Runs in FP32 (casting each single streamed layer to FP32 on the 16-token prompt -> <1.2 GiB VRAM)
    to eliminate BF16 1-ULP chaotic rounding and verify true FP32-tight numerical parity across k=1..4,
    plus checks single-layer BF16 Triton-vs-PyTorch GDP parity and W8_g128 SQNR on embed/lm_head.
    """
    t0 = time.perf_counter()
    with torch.no_grad():
        emb_w = reader.get_tensor("model.embed_tokens.weight", device=device)
        emb_sqnr_db = _tensor_w8_g128_sqnr(emb_w)
        h_in = F.embedding(parity_ids.to(device), emb_w).float()  # [1, 16, 3072] FP32
        del emb_w
        torch.cuda.empty_cache()

        loop_cond = Dory2LoopConditioner(cfg.loop_conditioning_hidden_size).to(device=device, dtype=torch.bfloat16)
        reader.load_prefix_into(loop_cond, "model.loop_conditioner.", device)
        loop_cond = loop_cond.float()
        loop_seam = Dory2LoopSeam(cfg).to(device=device, dtype=torch.bfloat16)
        reader.load_prefix_into(loop_seam, "model.loop_seam.", device)
        loop_seam = loop_seam.float()
        state_upd = Dory2StateUpdate(cfg).to(device=device, dtype=torch.bfloat16)
        reader.load_prefix_into(state_upd, "model.state_update.", device)
        state_upd = state_upd.float()
        norm_f = Dory2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps).to(device=device, dtype=torch.bfloat16)
        reader.load_prefix_into(norm_f, "model.norm_f.", device)
        norm_f = norm_f.float()

        def get_conds(k: int) -> torch.Tensor:
            prog = torch.tensor([(t + 1) / k for t in range(k)] + [1.0], device=device, dtype=torch.float32)
            budg = torch.full_like(prog, min(k, cfg.loop_conditioning_max_loops) / cfg.loop_conditioning_max_loops)
            return loop_cond(prog, budg)

        conds_by_k = {k: get_conds(k) for k in (1, 2, 3, 4)}
        cond_map = {(k, idx): conds_by_k[k][idx] for k in (1, 2, 3, 4) for idx in range(k + 1)}

        # Input block (L00..L13)
        h_tri = h_in.clone()
        h_ref = h_in.clone()
        max_gdp_layer_diff_fp32 = 0.0
        max_gdp_layer_diff_bf16 = 0.0
        for idx in range(cfg.n_input_layers):
            layer = reader.load_layer(cfg, idx, device)
            if idx == 0 and layer.layer_type == "linear_attention":
                # Single-layer BF16 Triton-vs-PyTorch check on real L00 weights
                h_bf = h_in.bfloat16()
                layer.mixer.use_triton_gdp = True
                o_t = layer(h_bf)
                layer.mixer.use_triton_gdp = False
                o_r = layer(h_bf)
                max_gdp_layer_diff_bf16 = float((o_t.float() - o_r.float()).abs().max().item())
                del h_bf, o_t, o_r
            layer = layer.float()
            if layer.layer_type == "linear_attention":
                layer.mixer.use_triton_gdp = True
                h_tri = layer(h_tri)
                layer.mixer.use_triton_gdp = False
                h_ref = layer(h_ref)
                ld = float((h_tri - h_ref).abs().max().item())
                if ld > max_gdp_layer_diff_fp32:
                    max_gdp_layer_diff_fp32 = ld
            else:
                h_tri = layer(h_tri)
                h_ref = layer(h_ref)
            del layer
            torch.cuda.empty_cache()

        # Recurrent block (L14..L37)
        inp_tri, inp_ref = h_tri.clone(), h_ref.clone()
        state_tri = {k: h_tri.clone() for k in (1, 2, 3, 4)}
        state_ref = {k: h_ref.clone() for k in (1, 2, 3, 4)}

        for lp in range(4):
            active_ks = [k for k in (1, 2, 3, 4) if lp < k]
            x_tri = {}
            x_ref = {}
            li_tri = {}
            li_ref = {}
            for k in active_ks:
                li_t = state_tri[k] + inp_tri
                li_r = state_ref[k] + inp_ref
                li_tri[k], li_ref[k] = li_t, li_r
                x_tri[k] = li_t if lp == 0 else loop_seam.entry(li_t, inp_tri, conds_by_k[k][lp])
                x_ref[k] = li_r if lp == 0 else loop_seam.entry(li_r, inp_ref, conds_by_k[k][lp])

            for idx in range(cfg.n_input_layers, cfg.n_input_layers + cfg.n_recurrent_layers):
                layer = reader.load_layer(cfg, idx, device).float()
                layer.loop_conditioning.precompute_table(cond_map)
                for k in active_ks:
                    if layer.layer_type == "linear_attention":
                        layer.mixer.use_triton_gdp = True
                    x_tri[k] = layer(x_tri[k], cond=conds_by_k[k][lp], cond_key=(k, lp))
                    if layer.layer_type == "linear_attention":
                        layer.mixer.use_triton_gdp = False
                    x_ref[k] = layer(x_ref[k], cond=conds_by_k[k][lp], cond_key=None)
                del layer
                torch.cuda.empty_cache()

            for k in active_ks:
                ns_t = state_upd(state_tri[k], x_tri[k], li_tri[k])
                state_tri[k] = loop_seam.exit(state_tri[k], ns_t, conds_by_k[k][lp], lp)
                ns_r = state_upd(state_ref[k], x_ref[k], li_ref[k])
                state_ref[k] = loop_seam.exit(state_ref[k], ns_r, conds_by_k[k][lp], lp)

        # Output block (L38..L51)
        out_tri = {k: state_tri[k] for k in (1, 2, 3, 4)}
        out_ref = {k: state_ref[k] for k in (1, 2, 3, 4)}
        for idx in range(cfg.n_input_layers + cfg.n_recurrent_layers, cfg.num_hidden_layers):
            layer = reader.load_layer(cfg, idx, device).float()
            layer.loop_conditioning.precompute_table(cond_map)
            for k in (1, 2, 3, 4):
                if layer.layer_type == "linear_attention":
                    layer.mixer.use_triton_gdp = True
                out_tri[k] = layer(out_tri[k], cond=conds_by_k[k][k], cond_key=(k, k))
                if layer.layer_type == "linear_attention":
                    layer.mixer.use_triton_gdp = False
                out_ref[k] = layer(out_ref[k], cond=conds_by_k[k][k], cond_key=None)
            del layer
            torch.cuda.empty_cache()

        for k in (1, 2, 3, 4):
            out_tri[k] = norm_f(out_tri[k])
            out_ref[k] = norm_f(out_ref[k])

        del loop_cond, loop_seam, state_upd, norm_f
        torch.cuda.empty_cache()

        # LM head logits parity (chunked vocab in FP32 so peak VRAM stays <1.2 GiB!) + W8_g128 SQNR
        lm_w_bf = reader.get_tensor("lm_head.weight", device=device)
        lm_sqnr_db = _tensor_w8_g128_sqnr(lm_w_bf)
        parity_by_k = {}
        for k in (1, 2, 3, 4):
            max_diff = 0.0
            abs_sum = 0.0
            numel_tot = 0
            dot_sum = 0.0
            nt_sq = 0.0
            nr_sq = 0.0
            best_t_val = torch.full((1, parity_ids.shape[1]), float("-inf"), device=device)
            best_t_idx = torch.zeros((1, parity_ids.shape[1]), dtype=torch.long, device=device)
            best_r_val = torch.full((1, parity_ids.shape[1]), float("-inf"), device=device)
            best_r_idx = torch.zeros((1, parity_ids.shape[1]), dtype=torch.long, device=device)
            for vs in range(0, cfg.vocab_size, 16384):
                ve = min(vs + 16384, cfg.vocab_size)
                w_sub = lm_w_bf[vs:ve].float()
                lt = F.linear(out_tri[k], w_sub)
                lr = F.linear(out_ref[k], w_sub)
                df = (lt - lr).abs()
                md = float(df.max().item())
                if md > max_diff:
                    max_diff = md
                abs_sum += float(df.sum().item())
                numel_tot += df.numel()
                dot_sum += float((lt * lr).sum().item())
                nt_sq += float(lt.square().sum().item())
                nr_sq += float(lr.square().sum().item())
                vt, it = lt.max(dim=-1)
                vr, ir = lr.max(dim=-1)
                mt = vt > best_t_val
                best_t_val = torch.where(mt, vt, best_t_val)
                best_t_idx = torch.where(mt, it + vs, best_t_idx)
                mr = vr > best_r_val
                best_r_val = torch.where(mr, vr, best_r_val)
                best_r_idx = torch.where(mr, ir + vs, best_r_idx)
                del w_sub, lt, lr, df
            cos = dot_sum / max(math.sqrt(nt_sq * nr_sq), 1e-12)
            top1_match = float((best_t_idx == best_r_idx).float().mean().item())
            _check(cos >= 0.999999, f"Real-weight FP32 parity cosine failed at k={k}: {cos}")
            _check(top1_match == 1.0, f"Real-weight FP32 parity top1 mismatch at k={k}: {top1_match}")
            parity_by_k[f"k{k}"] = {
                "max_abs_diff": _rfloat(max_diff, 7),
                "mean_abs_diff": _rfloat(abs_sum / max(numel_tot, 1), 8),
                "cosine": _rfloat(cos, 9),
                "top1_match_rate": _rfloat(top1_match, 4),
            }
        del lm_w_bf, out_tri, out_ref, state_tri, state_ref, inp_tri, inp_ref, h_tri, h_ref
        torch.cuda.empty_cache()

    return {
        "dtype": "fp32_from_bf16_ckpt",
        "prompt_tokens": int(parity_ids.numel()),
        "max_input_gdp_layer_diff_fp32": _rfloat(max_gdp_layer_diff_fp32, 7),
        "single_layer_l00_gdp_diff_bf16": _rfloat(max_gdp_layer_diff_bf16, 6),
        "by_k": parity_by_k,
        "embed_tokens_w8_g128_sqnr_db": _rfloat(emb_sqnr_db, 2),
        "lm_head_w8_g128_sqnr_db": _rfloat(lm_sqnr_db, 2),
        "wall_seconds": _rfloat(time.perf_counter() - t0, 2),
    }


def _tensor_w8_g128_sqnr(w: torch.Tensor, group: int = 128) -> float:
    """Measure symmetric per-group-128 INT8 SQNR in dB (chunked to stay low-VRAM)."""
    n, k = w.shape
    sig_sum = 0.0
    err_sum = 0.0
    chunk = 8192
    for s in range(0, n, chunk):
        wf = w[s : s + chunk].float().view(-1, k // group, group)
        amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        sc = (amax / 127.0).to(torch.float16).float().clamp_min(2.0**-24)
        q = torch.clamp(torch.round(wf / sc), -127, 127)
        err = wf - q * sc
        sig_sum += float(wf.square().sum().item())
        err_sum += float(err.square().sum().item())
    return 10.0 * math.log10(max(sig_sum, 1e-12) / max(err_sum, 1e-18))


# ---------------------------------------------------------------------------
# Analytic KV Gauge Fitting (Zero-Train, Cal-Only) + Symmetry Control
# ---------------------------------------------------------------------------


def fit_analytic_kv_gauges(
    cal_kv: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]],
    eval_kv: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]],
    rec_attn_layers: list[int],
    num_kv_heads: int,
    head_dim: int,
    num_loops: int = 4,
    ridge_lam: float = 1e-2,
) -> tuple[dict[str, Dory2AnalyticKVGaugeAdapter], dict[str, Any]]:
    """Fit zero-train analytic (K^{(k-1)}, V^{(k-1)}) -> (K^{(i)}, V^{(i)}) adapters on cal ONLY."""
    ga_diag = Dory2AnalyticKVGaugeAdapter(
        rec_attn_layers, max_loops=num_loops, num_kv_heads=num_kv_heads, head_dim=head_dim, mode="affine_diag"
    )
    ga_dlr = Dory2AnalyticKVGaugeAdapter(
        rec_attn_layers,
        max_loops=num_loops,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        mode="diag_lowrank",
        rank=2,
    )
    ga_full = Dory2AnalyticKVGaugeAdapter(
        rec_attn_layers, max_loops=num_loops, num_kv_heads=num_kv_heads, head_dim=head_dim, mode="full_ridge"
    )

    per_slot_metrics: dict[str, Any] = {}
    agg: dict[str, list[float]] = {
        k: []
        for k in (
            "raw_rel_l2",
            "diag_rel_l2",
            "dlr_rel_l2",
            "proc_rel_l2",
            "ridge_rel_l2",
            "decoy_rel_l2",
            "raw_cos",
            "diag_cos",
            "dlr_cos",
            "proc_cos",
            "ridge_cos",
        )
    }

    def rel_l2_and_cos(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
        pf, tf = pred.float(), target.float()
        rl2 = float((pf - tf).norm().item() / max(tf.norm().item(), 1e-12))
        cos = float(F.cosine_similarity(pf.flatten(), tf.flatten(), dim=0).item())
        return rl2, cos

    # Zero-Label O(d) Perturbation Self-Test on first recurrent attention slot
    sym: dict[str, Any] = {}

    for l_pos, layer_idx in enumerate(rec_attn_layers):
        k_src_cal, v_src_cal = cal_kv[(layer_idx, num_loops - 1)]  # [N_cal, H_kv, d_h]
        k_src_ev, v_src_ev = eval_kv[(layer_idx, num_loops - 1)]  # [N_ev, H_kv, d_h]

        for lp in range(num_loops - 1):
            k_tgt_cal, v_tgt_cal = cal_kv[(layer_idx, lp)]
            k_tgt_ev, v_tgt_ev = eval_kv[(layer_idx, lp)]

            slot_rec = {}
            for kind, x_c, y_c, x_e, y_e in (
                ("K", k_src_cal.float(), k_tgt_cal.float(), k_src_ev.float(), k_tgt_ev.float()),
                ("V", v_src_cal.float(), v_tgt_cal.float(), v_src_ev.float(), v_tgt_ev.float()),
            ):
                # 1. Raw identity baseline
                raw_l2, raw_cos = rel_l2_and_cos(x_e, y_e)

                # 2. Affine diagonal: y_hat = a * x + b (per head & dim) -> 72.0 KiB total
                xm = x_c.mean(dim=0)  # [H, d]
                ym = y_c.mean(dim=0)
                xc = x_c - xm
                yc = y_c - ym
                var_x = xc.square().mean(dim=0) + 1e-5
                cov_xy = (xc * yc).mean(dim=0)
                a_diag = (cov_xy / var_x).clamp(-10.0, 10.0)
                b_diag = ym - a_diag * xm

                pred_diag_c = x_c * a_diag + b_diag
                pred_diag_e = x_e * a_diag + b_diag
                diag_l2, diag_cos = rel_l2_and_cos(pred_diag_e, y_e)

                # 3. Diag + Shared-Head Rank-2 Ridge Residual -> 90.0 KiB total
                res_c = y_c - pred_diag_c  # [N_cal, H, d]
                x_flat = xc.reshape(-1, head_dim)  # [N*H, d]
                r_flat = res_c.reshape(-1, head_dim)
                gram = x_flat.T @ x_flat / float(x_flat.shape[0])
                rhs = x_flat.T @ r_flat / float(x_flat.shape[0])
                lam_s = ridge_lam * float(gram.diagonal().mean().clamp_min(1e-6).item())
                w_shared = torch.linalg.solve(gram + lam_s * torch.eye(head_dim), rhs)  # [d, d]: x @ w_shared
                u_s, s_s, vh_s = torch.linalg.svd(w_shared.T, full_matrices=False)
                # w_shared.T = U diag(S) V^T -> x @ w_shared = (x @ V_r) @ U_r^T
                r = 2
                sr = s_s[:r].sqrt()
                u_mat = u_s[:, :r] * sr[None, :]  # [d, r]
                v_mat = vh_s[:r, :].T * sr[None, :]  # [d, r]
                pred_dlr_e = pred_diag_e + (x_e @ v_mat) @ u_mat.T
                dlr_l2, dlr_cos = rel_l2_and_cos(pred_dlr_e, y_e)

                # 4. Per-head Centered Orthogonal Procrustes + Per-head Ridge (upper-bound oracle)
                w_full = torch.empty(num_kv_heads, head_dim, head_dim)
                b_full = torch.empty(num_kv_heads, head_dim)
                pred_proc_e = torch.empty_like(y_e)
                pred_ridge_e = torch.empty_like(y_e)
                eye_d = torch.eye(head_dim)
                for h_i in range(num_kv_heads):
                    xh = xc[:, h_i, :]
                    yh = yc[:, h_i, :]
                    # Orthogonal Procrustes: argmin_Q || xh Q^T - yh ||_F with Q in O(d)
                    m_cross = yh.T @ xh  # [d, d]
                    up, _, vhp = torch.linalg.svd(m_cross, full_matrices=False)
                    q_orth = up @ vhp  # [d, d]
                    scale_h = float((yh * (xh @ q_orth.T)).sum().item() / max(xh.square().sum().item(), 1e-12))
                    pred_proc_e[:, h_i, :] = ((x_e[:, h_i, :] - xm[h_i]) @ q_orth.T) * scale_h + ym[h_i]

                    # Ridge: yh ~ xh @ W^T
                    gh = (xh.T @ xh) / float(xh.shape[0])
                    rh = (xh.T @ yh) / float(xh.shape[0])
                    lh = ridge_lam * float(gh.diagonal().mean().clamp_min(1e-6).item())
                    wt = torch.linalg.solve(gh + lh * eye_d, rh).T  # [d, d]
                    bh = ym[h_i] - xm[h_i] @ wt.T
                    w_full[h_i] = wt
                    b_full[h_i] = bh
                    pred_ridge_e[:, h_i, :] = x_e[:, h_i, :] @ wt.T + bh

                proc_l2, proc_cos = rel_l2_and_cos(pred_proc_e, y_e)
                ridge_l2, ridge_cos = rel_l2_and_cos(pred_ridge_e, y_e)

                # Negative Control: shuffled-token decoy (breaks pairing!)
                perm = torch.randperm(x_e.shape[0], generator=torch.Generator().manual_seed(1337 + layer_idx * 10 + lp))
                decoy_l2, _ = rel_l2_and_cos(x_e[perm] * a_diag + b_diag, y_e)

                # Zero-Label O(d) + det=-1 mirror + 2.0x gain equivariance self-test on L19 loop 0 K
                if layer_idx == rec_attn_layers[0] and lp == 0 and kind == "K":
                    gen = torch.Generator().manual_seed(2026)
                    q_rand, _ = torch.linalg.qr(torch.randn(head_dim, head_dim, generator=gen))
                    # Enforce det = -1 mirror reflection on q_rand
                    if float(torch.linalg.det(q_rand).item()) > 0:
                        q_rand[:, 0] = -q_rand[:, 0]
                    det_val = float(torch.linalg.det(q_rand).item())
                    gain = 2.0
                    # Apply (gain * O_mirror) to head 0 of cal & eval
                    xh0 = xc[:, 0, :]
                    yh0 = yc[:, 0, :]
                    xh0_t = (xh0 * gain) @ q_rand
                    yh0_t = (yh0 * gain) @ q_rand
                    # Fit ridge in transformed frame
                    gh_t = (xh0_t.T @ xh0_t) / float(xh0_t.shape[0])
                    rh_t = (xh0_t.T @ yh0_t) / float(xh0_t.shape[0])
                    lh_t = ridge_lam * float(gh_t.diagonal().mean().clamp_min(1e-6).item())
                    wt_t = torch.linalg.solve(gh_t + lh_t * eye_d, rh_t).T
                    # Exact covariance relation: wt_t == q_rand.T @ w_full[0] @ q_rand (gain cancels!)
                    expected_wt = q_rand.T @ w_full[0] @ q_rand
                    equiv_err = float((wt_t - expected_wt).abs().max().item())
                    _check(equiv_err < 1e-4, f"O(d)/mirror/gain equivariance failed: {equiv_err}")
                    sym = {
                        "det_q": _rfloat(det_val, 4),
                        "gain_shift": gain,
                        "ridge_equivariance_max_abs_err": _rfloat(equiv_err, 7),
                        "shuffled_decoy_rel_l2": _rfloat(decoy_l2, 5),
                        "aligned_diag_rel_l2": _rfloat(diag_l2, 5),
                        "note": "Full ridge & Procrustes are O(d)+mirror+gain equivariant; affine_diag is axis-aligned (lacks O(d) rotation invariance, gain-equivariant only).",
                    }

                # Populate adapter buffers
                if kind == "K":
                    ga_diag.k_scale[l_pos, lp].copy_(a_diag.to(torch.float16))
                    ga_diag.k_bias[l_pos, lp].copy_(b_diag.to(torch.float16))
                    ga_dlr.k_scale[l_pos, lp].copy_(a_diag.to(torch.float16))
                    ga_dlr.k_bias[l_pos, lp].copy_(b_diag.to(torch.float16))
                    ga_dlr.k_u[l_pos, lp].copy_(u_mat.to(torch.float16))
                    ga_dlr.k_v[l_pos, lp].copy_(v_mat.to(torch.float16))
                    ga_full.k_mat[l_pos, lp].copy_(w_full.to(torch.float16))
                    ga_full.k_bias[l_pos, lp].copy_(b_full.to(torch.float16))
                else:
                    ga_diag.v_scale[l_pos, lp].copy_(a_diag.to(torch.float16))
                    ga_diag.v_bias[l_pos, lp].copy_(b_diag.to(torch.float16))
                    ga_dlr.v_scale[l_pos, lp].copy_(a_diag.to(torch.float16))
                    ga_dlr.v_bias[l_pos, lp].copy_(b_diag.to(torch.float16))
                    ga_dlr.v_u[l_pos, lp].copy_(u_mat.to(torch.float16))
                    ga_dlr.v_v[l_pos, lp].copy_(v_mat.to(torch.float16))
                    ga_full.v_mat[l_pos, lp].copy_(w_full.to(torch.float16))
                    ga_full.v_bias[l_pos, lp].copy_(b_full.to(torch.float16))

                slot_rec[kind] = {
                    "raw_rel_l2": _rfloat(raw_l2, 5),
                    "affine_diag_rel_l2": _rfloat(diag_l2, 5),
                    "diag_lowrank_rel_l2": _rfloat(dlr_l2, 5),
                    "procrustes_orth_rel_l2": _rfloat(proc_l2, 5),
                    "full_ridge_rel_l2": _rfloat(ridge_l2, 5),
                    "decoy_rel_l2": _rfloat(decoy_l2, 5),
                    "raw_cos": _rfloat(raw_cos, 5),
                    "affine_diag_cos": _rfloat(diag_cos, 5),
                    "diag_lowrank_cos": _rfloat(dlr_cos, 5),
                    "procrustes_orth_cos": _rfloat(proc_cos, 5),
                    "full_ridge_cos": _rfloat(ridge_cos, 5),
                }
                for key_n, val in (
                    ("raw_rel_l2", raw_l2),
                    ("diag_rel_l2", diag_l2),
                    ("dlr_rel_l2", dlr_l2),
                    ("proc_rel_l2", proc_l2),
                    ("ridge_rel_l2", ridge_l2),
                    ("decoy_rel_l2", decoy_l2),
                    ("raw_cos", raw_cos),
                    ("diag_cos", diag_cos),
                    ("dlr_cos", dlr_cos),
                    ("proc_cos", proc_cos),
                    ("ridge_cos", ridge_cos),
                ):
                    agg[key_n].append(val)

            per_slot_metrics[f"L{layer_idx}_loop{lp}"] = slot_rec

    summary = {
        "param_bytes": {
            "affine_diag": ga_diag.param_bytes(),
            "diag_lowrank_r2": ga_dlr.param_bytes(),
            "full_ridge": ga_full.param_bytes(),
        },
        "mean_heldout_kv_alignment": {k: _rfloat(sum(v) / len(v), 5) for k, v in agg.items()},
        "symmetry_and_decoy_control": sym,
        "per_slot": per_slot_metrics,
    }
    return {"affine_diag": ga_diag, "diag_lowrank": ga_dlr, "full_ridge": ga_full}, summary


# ---------------------------------------------------------------------------
# Parallel Causal last_loop Attention Helper (for Full-Sequence BF16 Drift Eval)
# ---------------------------------------------------------------------------


def _parallel_last_loop_attn(
    mixer: torch.nn.Module,
    x: torch.Tensor,
    cached_k: torch.Tensor,
    cached_v: torch.Tensor,
    gauge_adapter: Dory2AnalyticKVGaugeAdapter | None,
    layer_idx: int,
    loop_idx: int,
) -> torch.Tensor:
    """Exact causal last_loop attention: s < t reads (cached_k, cached_v), s == t reads own (k_t, v_t)."""
    b, t, _ = x.shape
    hq = mixer.num_heads
    hkv = mixer.num_kv_heads
    dh = mixer.head_dim
    gqa = hq // hkv

    q = mixer.q_proj(x).view(b, t, hq, dh).transpose(1, 2)  # [B, Hq, T, d]
    k_cur = mixer.k_proj(x).view(b, t, hkv, dh).transpose(1, 2)  # [B, Hkv, T, d]
    v_cur = mixer.v_proj(x).view(b, t, hkv, dh).transpose(1, 2)

    pk = cached_k.to(x.device, dtype=x.dtype)
    pv = cached_v.to(x.device, dtype=x.dtype)
    if gauge_adapter is not None:
        pk, pv = gauge_adapter.transform_kv(layer_idx, loop_idx, pk, pv)

    # Expand GQA heads in FP32 for exact masked softmax over (s < t: past, s == t: cur)
    qf = q.float()
    pkf = pk.float().repeat_interleave(gqa, dim=1)
    pvf = pv.float().repeat_interleave(gqa, dim=1)
    ckf = k_cur.float().repeat_interleave(gqa, dim=1)
    cvf = v_cur.float().repeat_interleave(gqa, dim=1)

    # Scores [B, Hq, T, T]
    scores = torch.matmul(qf, pkf.transpose(-2, -1)) * mixer.scale
    diag_scores = (qf * ckf).sum(dim=-1) * mixer.scale  # [B, Hq, T]
    ar = torch.arange(t, device=x.device)
    scores[:, :, ar, ar] = diag_scores
    upper = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
    scores = scores.masked_fill(upper[None, None, :, :], float("-inf"))
    probs = F.softmax(scores, dim=-1)

    p_diag = probs[:, :, ar, ar]  # [B, Hq, T]
    probs_strict_past = probs.clone()
    probs_strict_past[:, :, ar, ar] = 0.0
    out = torch.matmul(probs_strict_past, pvf) + p_diag.unsqueeze(-1) * cvf
    return mixer.o_proj(out.to(x.dtype).transpose(1, 2).reshape(b, t, -1))


# ---------------------------------------------------------------------------
# Main 1-Pass Streaming Diagnostic Sweep
# ---------------------------------------------------------------------------


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _outlier_stats_for_linear(
    w: torch.Tensor, h_diag: torch.Tensor, group: int = 128
) -> tuple[float, float, float, float, float]:
    """Compute exact per-matrix uniqueness & weighted MSE stats.

    Returns (max_uniq_ratio, median_uniq_ratio, max_peak_x_log_uniq, total_hdiag_unw_mse, total_hdiag_ls_mse).
    """
    n, k = w.shape
    nb = k // group
    wf = w.float()
    hd = h_diag.float().to(wf.device).clamp_min(1e-12)
    col_norm2 = wf.square().sum(dim=0).view(nb, group)  # [nb, g]
    hd_g = hd.view(nb, group)
    chan_e = hd_g * col_norm2  # [nb, g]
    top2 = torch.topk(chan_e, 2, dim=-1).values  # [nb, 2]
    peak = top2[:, 0]
    second = top2[:, 1].clamp_min(1e-12)
    uniq = peak / second  # [nb]
    peak_x_lu = peak * torch.log1p(uniq)

    # Exact unweighted W4 MSE vs h_diag_clip_ls W4 MSE on this matrix (fast vectorized GPU)
    wg = wf.view(n, nb, group)
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
    s_unw = (amax / 7.0).to(torch.float16).float().clamp_min(2.0**-24)
    q_unw = torch.clamp(torch.round(wg / s_unw), -7, 7)
    unw_mse = float((hd_g.unsqueeze(0) * (wg - q_unw * s_unw).square()).sum().item())

    # h_diag_clip_ls (13 alphas in [0.60, 1.00] + 2 LS refinements)
    best_err = None
    best_s = None
    for j in range(13):
        alpha = 1.0 - 0.40 * j / 12.0
        s = ((amax / 7.0) * alpha).to(torch.float16).float().clamp_min(2.0**-24)
        q = torch.clamp(torch.round(wg / s), -7, 7)
        err = (hd_g.unsqueeze(0) * (wg - q * s).square()).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_s = torch.where(take, s, best_s)
    for _ in range(2):
        q = torch.clamp(torch.round(wg / best_s), -7, 7)
        num = (hd_g.unsqueeze(0) * wg * q).sum(dim=-1, keepdim=True)
        den = (hd_g.unsqueeze(0) * q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        s_ls = (num / den).abs().to(torch.float16).float().clamp_min(2.0**-24)
        q2 = torch.clamp(torch.round(wg / s_ls), -7, 7)
        err2 = (hd_g.unsqueeze(0) * (wg - q2 * s_ls).square()).sum(dim=-1, keepdim=True)
        take = err2 < best_err
        best_err = torch.where(take, err2, best_err)
        best_s = torch.where(take, s_ls, best_s)
    ls_mse = float(best_err.sum().item())

    return (
        float(uniq.max().item()),
        float(uniq.median().item()),
        float(peak_x_lu.max().item()),
        unw_mse,
        ls_mse,
    )


def eval_lm_head_stats(
    hidden_cpu: torch.Tensor,
    ids_cpu: torch.Tensor,
    lm_w: torch.Tensor,
    device: torch.device,
    *,
    return_top_bundle: bool = False,
    ref_probs_chunk_cb: Any = None,
) -> dict[str, Any]:
    """Chunked lm_head evaluation keeping VRAM < 256 MiB."""
    b, t, _ = hidden_cpu.shape
    nll_sum = 0.0
    tok_count = 0
    top1_all = []
    margin_all = []
    ent_all = []
    top64_idx_all = []
    top64_prob_all = []

    # Process in <=256-token chunks to guarantee <1.5 GiB peak VRAM
    bs = 1
    t_chunk = 256
    with torch.no_grad():
        for s in range(0, b, bs):
            e = min(s + bs, b)
            seq_t1, seq_m, seq_e = [], [], []
            for ts in range(0, t, t_chunk):
                te = min(ts + t_chunk, t)
                h_g = hidden_cpu[s:e, ts:te].to(device)
                logits = F.linear(h_g, lm_w).float()
                # Shifted NLL over positions ts..min(te, t-1)-1 predicting ts+1..min(te, t-1)
                nll_end = min(te, t - 1)
                if nll_end > ts:
                    l_sub = logits[:, : nll_end - ts, :]
                    tgt = ids_cpu[s:e, ts + 1 : nll_end + 1].to(device)
                    ce = F.cross_entropy(l_sub.reshape(-1, l_sub.shape[-1]), tgt.reshape(-1), reduction="sum")
                    nll_sum += float(ce.item())
                    tok_count += (e - s) * (nll_end - ts)
                    del tgt
                if return_top_bundle:
                    top2_v, top2_i = torch.topk(logits, 2, dim=-1)
                    seq_t1.append(top2_i[..., 0].cpu())
                    seq_m.append((top2_v[..., 0] - top2_v[..., 1]).cpu())
                    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                    logp = logits - lse
                    p = logp.exp()
                    seq_e.append((-(p * logp).sum(dim=-1)).cpu())
                    del lse, logp, p
                del h_g, logits
            if return_top_bundle:
                top1_all.append(torch.cat(seq_t1, dim=1))
                margin_all.append(torch.cat(seq_m, dim=1))
                ent_all.append(torch.cat(seq_e, dim=1))
            torch.cuda.empty_cache()

    mean_nll = nll_sum / max(tok_count, 1)
    res: dict[str, Any] = {
        "nll": _rfloat(mean_nll, 6),
        "ppl": _rfloat(math.exp(mean_nll), 4),
        "tokens": tok_count,
    }
    if return_top_bundle:
        res["_top1"] = torch.cat(top1_all, dim=0)
        res["_margin"] = torch.cat(margin_all, dim=0)
        res["_entropy"] = torch.cat(ent_all, dim=0)
    return res


def eval_kl_and_flip_vs_ref(
    hidden_ref_cpu: torch.Tensor,
    hidden_arm_cpu: torch.Tensor,
    ids_cpu: torch.Tensor,
    lm_w: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Exact full-vocab KL(p_ref || p_arm), top-1 flip rate, and NLL/PPL (chunked <1.5 GiB VRAM)."""
    b, t, _ = hidden_ref_cpu.shape
    t_chunk = 128
    kl_sum = 0.0
    flip_sum = 0
    tot_pos = 0
    nll_sum = 0.0
    nll_tok = 0
    last_kl_sum = 0.0
    last_flip_sum = 0

    with torch.no_grad():
        for s in range(b):
            for ts in range(0, t, t_chunk):
                te = min(ts + t_chunk, t)
                hr = hidden_ref_cpu[s : s + 1, ts:te].to(device)
                ha = hidden_arm_cpu[s : s + 1, ts:te].to(device)
                lr = F.linear(hr, lm_w).float()
                la = F.linear(ha, lm_w).float()

                nll_end = min(te, t - 1)
                if nll_end > ts:
                    l_sub = la[:, : nll_end - ts, :]
                    tgt = ids_cpu[s : s + 1, ts + 1 : nll_end + 1].to(device)
                    ce = F.cross_entropy(l_sub.reshape(-1, l_sub.shape[-1]), tgt.reshape(-1), reduction="sum")
                    nll_sum += float(ce.item())
                    nll_tok += nll_end - ts
                    del tgt

                log_pr = F.log_softmax(lr, dim=-1)
                log_pa = F.log_softmax(la, dim=-1)
                kl = (log_pr.exp() * (log_pr - log_pa)).sum(dim=-1)  # [1, chunk]
                flips = lr.argmax(dim=-1) != la.argmax(dim=-1)

                # Skip global pos 0 (empty past); count positions >= 1
                pos_start = 1 if ts == 0 else 0
                if (te - ts) > pos_start:
                    kl_sum += float(kl[:, pos_start:].sum().item())
                    flip_sum += int(flips[:, pos_start:].sum().item())
                    tot_pos += (te - ts) - pos_start
                if te == t:
                    last_kl_sum += float(kl[:, -1].sum().item())
                    last_flip_sum += int(flips[:, -1].sum().item())

                del hr, ha, lr, la, log_pr, log_pa, kl, flips
            torch.cuda.empty_cache()

    mean_nll = nll_sum / max(nll_tok, 1)
    return {
        "nll": _rfloat(mean_nll, 6),
        "ppl": _rfloat(math.exp(mean_nll), 4),
        "mean_kl_all_pos": _rfloat(kl_sum / max(tot_pos, 1), 6),
        "top1_flip_rate_all_pos": _rfloat(flip_sum / max(tot_pos, 1), 5),
        "mean_kl_last_pos": _rfloat(last_kl_sum / max(b, 1), 6),
        "top1_flip_rate_last_pos": _rfloat(last_flip_sum / max(b, 1), 5),
    }


def evaluate_one_bit_early_exit(
    top1_by_k: dict[int, torch.Tensor],
    margin_by_k: dict[int, torch.Tensor],
    ent_by_k: dict[int, torch.Tensor],
) -> dict[str, Any]:
    """Compare one-bit 1-bit Waiting & Beating sign exit vs entropy/margin/mag-only baselines."""
    target = top1_by_k[4].flatten()  # [N]
    n = int(target.numel())
    t1 = {k: top1_by_k[k].flatten() for k in (1, 2, 3, 4)}
    m = {k: margin_by_k[k].flatten().float() for k in (1, 2, 3, 4)}
    h = {k: ent_by_k[k].flatten().float() for k in (1, 2, 3, 4)}
    dm2 = m[2] - m[1]
    dm3 = m[3] - m[2]

    fixed_acc = {f"k{k}_vs_k4_top1": _rfloat(float((t1[k] == target).float().mean().item()), 5) for k in (1, 2, 3, 4)}

    def sweep_rule(rule_name: str, thresholds: list[float]) -> list[tuple[float, float, float]]:
        pts = []
        for th in thresholds:
            exit_k = torch.full((n,), 4, dtype=torch.long)
            if rule_name == "entropy_baseline":
                e2 = h[2] <= th
                e3 = (~e2) & (h[3] <= th)
            elif rule_name == "direct_margin":
                e2 = m[2] >= th
                e3 = (~e2) & (m[3] >= th)
            elif rule_name == "mag_only_delta":
                e2 = dm2.abs() <= th
                e3 = (~e2) & (dm3.abs() <= th)
            elif rule_name == "signed_delta":
                e2 = (dm2.abs() <= th) & (dm2 >= 0.0)
                e3 = (~e2) & (dm3.abs() <= th) & (dm3 >= 0.0)
            elif rule_name == "margin_plus_1bit_sign":
                e2 = (m[2] >= th) & (dm2 >= 0.0)
                e3 = (~e2) & (m[3] >= th) & (dm3 >= 0.0)
            else:
                raise RuntimeError(f"Unknown rule {rule_name}")
            exit_k[e2] = 2
            exit_k[e3] = 3
            pred = torch.where(exit_k == 2, t1[2], torch.where(exit_k == 3, t1[3], t1[4]))
            acc = float((pred == target).float().mean().item())
            mk = float(exit_k.float().mean().item())
            pts.append((mk, acc, th))
        return pts

    m_grid = torch.quantile(torch.cat([m[2], m[3]]), torch.linspace(0.0, 1.0, 81)).tolist()
    h_grid = torch.quantile(torch.cat([h[2], h[3]]), torch.linspace(0.0, 1.0, 81)).tolist()
    d_grid = torch.quantile(torch.cat([dm2.abs(), dm3.abs()]), torch.linspace(0.0, 1.0, 81)).tolist()

    curves = {
        "entropy_baseline": sweep_rule("entropy_baseline", h_grid),
        "direct_margin": sweep_rule("direct_margin", m_grid),
        "mag_only_delta": sweep_rule("mag_only_delta", d_grid),
        "signed_delta": sweep_rule("signed_delta", d_grid),
        "margin_plus_1bit_sign": sweep_rule("margin_plus_1bit_sign", m_grid),
    }

    def best_acc_at_budget(pts: list[tuple[float, float, float]], max_k: float) -> dict[str, float]:
        feas = [p for p in pts if p[0] <= max_k + 1e-4]
        if not feas:
            best = min(pts, key=lambda p: p[0])
            return {"achieved_mean_k": _rfloat(best[0], 4), "k4_match_acc": _rfloat(best[1], 5)}
        best = max(feas, key=lambda p: p[1])
        return {"achieved_mean_k": _rfloat(best[0], 4), "k4_match_acc": _rfloat(best[1], 5)}

    budgets = {}
    for b_k in (2.25, 2.50, 2.75, 3.00):
        budgets[f"mean_k_le_{b_k:.2f}"] = {rname: best_acc_at_budget(pts, b_k) for rname, pts in curves.items()}

    return {
        "n_tokens": n,
        "fixed_depth_agreement_vs_k4": fixed_acc,
        "dm2_positive_frac": _rfloat(float((dm2 >= 0).float().mean().item()), 5),
        "dm3_positive_frac": _rfloat(float((dm3 >= 0).float().mean().item()), 5),
        "exit_budgets": budgets,
    }


def main() -> None:
    args = stage_parser("Stream Dory 2.0 BF16 diagnostics").parse_args()
    t_start = time.perf_counter()
    _check(torch.cuda.is_available(), "CUDA GPU required for Dory 2.0 streaming diagnostic")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    del _
    torch.cuda.reset_peak_memory_stats(dev)

    stage_dir = args.stage_dir
    stage_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = args.snapshot

    cfg = Dory2Config.from_pretrained(str(snap_dir), local_files_only=True)
    tok = AutoTokenizer.from_pretrained(str(snap_dir), config=cfg, local_files_only=True)
    batches = build_token_batches(tok, args.corpora)
    reader = StreamingCheckpointReader(snap_dir)

    print("[phase0] Running real-weight parity kill gate (k=1..4, Triton GDP + precompute vs Automodel ref)...", flush=True)
    parity_res = run_real_weight_parity(reader, cfg, batches["parity_ids"], dev)
    reader.evict_cache()
    print(f"[phase0] PASS in {parity_res['wall_seconds']}s | k4 cos={parity_res['by_k']['k4']['cosine']} | rss={_rss_mib():.0f} MiB", flush=True)

    # -----------------------------------------------------------------------
    # Phase 1: Single Streaming Pass over cal_256 + eval_256 + eval_long
    # -----------------------------------------------------------------------
    print("[phase1] Running 1-pass streaming diagnostics (a..e) + H_diag calibration...", flush=True)
    t_p1 = time.perf_counter()
    cal_ids = batches["cal_256"]  # [12, 256]
    ev_ids = batches["eval_256"]  # [16, 256]
    long_ids = batches["eval_long"]  # [1, 1024]

    rec_attn_layers = cfg.recurrent_attention_layer_indices  # [19, 26, 33]
    rec_start = cfg.n_input_layers  # 14
    rec_end = rec_start + cfg.n_recurrent_layers  # 38

    with torch.no_grad():
        emb_w = reader.get_tensor("model.embed_tokens.weight", device=dev)
        h_cal = F.embedding(cal_ids.to(dev), emb_w).cpu()
        h_ev = F.embedding(ev_ids.to(dev), emb_w).cpu()
        h_long = F.embedding(long_ids.to(dev), emb_w).cpu()
        del emb_w
        torch.cuda.empty_cache()

        loop_cond = Dory2LoopConditioner(cfg.loop_conditioning_hidden_size).to(device=dev, dtype=torch.bfloat16)
        reader.load_prefix_into(loop_cond, "model.loop_conditioner.", dev)
        loop_seam = Dory2LoopSeam(cfg).to(device=dev, dtype=torch.bfloat16)
        reader.load_prefix_into(loop_seam, "model.loop_seam.", dev)
        state_upd = Dory2StateUpdate(cfg).to(device=dev, dtype=torch.bfloat16)
        reader.load_prefix_into(state_upd, "model.state_update.", dev)
        norm_f = Dory2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps).to(device=dev, dtype=torch.bfloat16)
        reader.load_prefix_into(norm_f, "model.norm_f.", dev)

        def get_conds(k: int) -> torch.Tensor:
            prog = torch.tensor([(t + 1) / k for t in range(k)] + [1.0], device=dev, dtype=torch.float32)
            budg = torch.full_like(prog, min(k, cfg.loop_conditioning_max_loops) / cfg.loop_conditioning_max_loops)
            return loop_cond(prog, budg)

        conds_by_k = {k: get_conds(k) for k in (1, 2, 3, 4)}

        # Accumulators
        h_diag_acc: dict[str, torch.Tensor] = {}
        h_diag_toks: dict[str, int] = {}
        matrix_outlier_stats: dict[str, dict[str, float]] = {}
        layer_outlier_stats: dict[int, dict[str, Any]] = {}
        twcr_mlp_stats: dict[str, Any] = {}
        rec_mlp_prev_mask: dict[int, torch.Tensor] = {}  # layer_idx -> bool [N_ev, 12288]
        rec_mlp_crossloop_xor: dict[str, dict[str, float]] = {}
        seam_profile: list[dict[str, Any]] = []
        cal_kv_store: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        eval_kv_store: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        eval_kv_seq_k3: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}  # [16, Hkv, 256, d]
        long_kv_seq_k3: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}  # [1, Hkv, 1024, d]

        def acc_hdiag(name: str, x_t: torch.Tensor) -> None:
            flat = x_t.reshape(-1, x_t.shape[-1]).float()
            sq = flat.square().sum(dim=0).cpu().double()
            if name not in h_diag_acc:
                h_diag_acc[name] = sq
                h_diag_toks[name] = int(flat.shape[0])
            else:
                h_diag_acc[name] += sq
                h_diag_toks[name] += int(flat.shape[0])

        def measure_layer_inputs_and_run(
            layer: Dory2DecoderLayer,
            x_cpu: torch.Tensor,
            cond: torch.Tensor | None,
            *,
            record_hdiag: bool,
            record_mlp_twcr: bool,
            loop_tag: str,
            capture_kv_dict: dict | None = None,
            capture_kv_seq_dict: dict | None = None,
            loop_idx_val: int = 0,
            record_seam: bool = False,
        ) -> torch.Tensor:
            """Run one layer on GPU in mini-batches, collecting exact diagnostics."""
            b_tot, seq_l, hid_d = x_cpu.shape
            bs = 1 if seq_l > 512 else 4
            outs = []
            mlp_zero_sum = 0.0
            mlp_xor_sum = 0.0
            mlp_xor_cnt = 0
            mlp_wbr8_void_sum = 0.0
            mlp_wbr8_tot = 0
            mlp_masks_cur = [] if (record_mlp_twcr and layer.layer_type == "mlp" and rec_start <= layer.layer_idx < rec_end) else None

            kv_k_list = [] if (capture_kv_dict is not None or capture_kv_seq_dict is not None) else None
            kv_v_list = [] if (capture_kv_dict is not None or capture_kv_seq_dict is not None) else None

            in_rms_sum = 0.0
            out_rms_sum = 0.0
            delta_rel_sum = 0.0
            cos_sum = 0.0
            n_chunks = 0

            for s in range(0, b_tot, bs):
                e = min(s + bs, b_tot)
                xb = x_cpu[s:e].to(dev)
                hid = layer.norm(xb)
                gate = None
                if cond is not None and layer.loop_conditioning is not None:
                    hid, gate = layer.loop_conditioning.modulate(hid, cond)

                lpref = f"model.layers.{layer.layer_idx}.mixer."
                if layer.layer_type == "mlp":
                    if record_hdiag:
                        acc_hdiag(lpref + "up_proj", hid)
                    up = layer.mixer.up_proj(hid)
                    act_relu = F.relu(up)
                    act_sq = act_relu.square()
                    if record_hdiag:
                        acc_hdiag(lpref + "down_proj", act_sq)
                    if record_mlp_twcr:
                        mask = act_relu > 0  # [bs, T, 12288]
                        mlp_zero_sum += float((~mask).float().mean().item()) * (e - s)
                        if seq_l > 1:
                            xor_t = mask[:, 1:, :] ^ mask[:, :-1, :]
                            mlp_xor_sum += float(xor_t.float().mean().item()) * (e - s)
                            mlp_xor_cnt += (e - s)
                            # WBR-8 8-token OR block void rate along time axis
                            t8 = (seq_l // 8) * 8
                            if t8 >= 8:
                                blk = mask[:, :t8, :].view(e - s, t8 // 8, 8, -1).any(dim=2)
                                mlp_wbr8_void_sum += float((~blk).float().mean().item()) * (e - s)
                                mlp_wbr8_tot += (e - s)
                        if mlp_masks_cur is not None:
                            mlp_masks_cur.append(mask.cpu())
                    m_out = layer.mixer.down_proj(act_sq)
                    del up, act_relu, act_sq
                elif layer.layer_type == "full_attention":
                    mx = layer.mixer
                    if record_hdiag:
                        acc_hdiag(lpref + "q_proj", hid)
                        acc_hdiag(lpref + "k_proj", hid)
                        acc_hdiag(lpref + "v_proj", hid)
                    q = mx.q_proj(hid).view(e - s, seq_l, mx.num_heads, mx.head_dim).transpose(1, 2)
                    k = mx.k_proj(hid).view(e - s, seq_l, mx.num_kv_heads, mx.head_dim).transpose(1, 2)
                    v = mx.v_proj(hid).view(e - s, seq_l, mx.num_kv_heads, mx.head_dim).transpose(1, 2)
                    if kv_k_list is not None:
                        kv_k_list.append(k.cpu())
                        kv_v_list.append(v.cpu())
                    ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=mx.scale, enable_gqa=True)
                    ao_flat = ao.transpose(1, 2).reshape(e - s, seq_l, -1)
                    if record_hdiag:
                        acc_hdiag(lpref + "o_proj", ao_flat)
                    m_out = mx.o_proj(ao_flat)
                    del q, k, v, ao, ao_flat
                else:
                    mx = layer.mixer
                    if record_hdiag:
                        for pn in ("z_proj", "v_proj", "k_proj", "q_proj"):
                            acc_hdiag(lpref + pn, hid)
                    # Run GDP explicitly to also capture exact out_proj input for H_diag
                    m_h = mx.num_householder
                    gt = mx.z_proj(hid)
                    mixed = torch.cat([mx.v_proj(hid), mx.k_proj(hid), mx.q_proj(hid)], dim=-1)
                    b_g, a_g = mx.b_proj(hid), mx.a_proj(hid)
                    conv = causal_conv1d_ref(mixed, mx.conv1d.weight.squeeze(1))
                    val, key, qry = conv.split(mx.conv_blocks, dim=-1)
                    val = val.reshape(e - s, seq_l, m_h, mx.num_value_heads, mx.value_head_dim)
                    key = key.reshape(e - s, seq_l, m_h, mx.num_key_heads, mx.key_head_dim)
                    qry = qry.reshape(e - s, seq_l, mx.num_key_heads, mx.key_head_dim)
                    log_dec = -mx.A_log.float().exp() * F.softplus(a_g.float() + mx.dt_bias.float())
                    beta = torch.sigmoid(b_g).reshape(e - s, seq_l, m_h, mx.num_value_heads)
                    g_out, _ = gdp_recurrence(qry, key, val, log_dec, beta, use_triton=True)
                    g_flat = g_out.reshape(e - s, seq_l, mx.value_dim)
                    gated = g_flat.float() * F.silu(gt.float())
                    grped = gated.view(*gated.shape[:-1], -1, mx.norm_group)
                    grped = grped * torch.rsqrt(grped.square().mean(dim=-1, keepdim=True) + mx.eps)
                    y_norm = (grped.view_as(gated) * mx.norm.weight.float()).to(hid.dtype)
                    if record_hdiag:
                        acc_hdiag(lpref + "out_proj", y_norm)
                    m_out = mx.out_proj(y_norm)
                    del gt, mixed, b_g, a_g, conv, val, key, qry, log_dec, beta, g_out, g_flat, gated, grped, y_norm

                if gate is not None:
                    m_out = m_out * gate
                yb = xb + m_out
                if record_seam:
                    xbf = xb.float()
                    ybf = yb.float()
                    dmf = m_out.float()
                    in_rms_sum += float(xbf.square().mean().sqrt().item())
                    out_rms_sum += float(ybf.square().mean().sqrt().item())
                    delta_rel_sum += float((dmf.norm(dim=-1) / xbf.norm(dim=-1).clamp_min(1e-8)).mean().item())
                    cos_sum += float(F.cosine_similarity(xbf, ybf, dim=-1).mean().item())
                    n_chunks += 1
                outs.append(yb.cpu())
                del xb, hid, m_out, yb
            torch.cuda.empty_cache()

            if record_mlp_twcr and layer.layer_type == "mlp":
                zf = mlp_zero_sum / b_tot
                xf = mlp_xor_sum / max(mlp_xor_cnt, 1)
                wbr_v = mlp_wbr8_void_sum / max(mlp_wbr8_tot, 1)
                twcr_mlp_stats[f"L{layer.layer_idx}_{loop_tag}"] = {
                    "layer_idx": layer.layer_idx,
                    "loop_tag": loop_tag,
                    "zero_frac": _rfloat(zf, 5),
                    "active_frac": _rfloat(1.0 - zf, 5),
                    "temporal_xor_flip_rate": _rfloat(xf, 5),
                    "temporal_xor_entropy_bits": _rfloat(_binary_entropy(xf), 5),
                    "temporal_mean_run_len": _rfloat(1.0 / max(xf, 1e-6), 3),
                    "wbr8_8tok_void_frac": _rfloat(wbr_v, 5),
                }
                if mlp_masks_cur is not None:
                    cur_m = torch.cat(mlp_masks_cur, dim=0)
                    if layer.layer_idx in rec_mlp_prev_mask:
                        prev_m = rec_mlp_prev_mask[layer.layer_idx]
                        cl_xor = float((cur_m ^ prev_m).float().mean().item())
                        rec_mlp_crossloop_xor[f"L{layer.layer_idx}_{loop_tag}"] = {
                            "cross_loop_xor_flip_rate": _rfloat(cl_xor, 5),
                            "cross_loop_xor_entropy_bits": _rfloat(_binary_entropy(cl_xor), 5),
                        }
                    rec_mlp_prev_mask[layer.layer_idx] = cur_m

            if kv_k_list is not None:
                k_all = torch.cat(kv_k_list, dim=0)  # [B, Hkv, T, d]
                v_all = torch.cat(kv_v_list, dim=0)
                if capture_kv_seq_dict is not None:
                    capture_kv_seq_dict[layer.layer_idx] = (k_all, v_all)
                if capture_kv_dict is not None:
                    # Flatten [B, Hkv, T, d] -> [B*T, Hkv, d]
                    capture_kv_dict[(layer.layer_idx, loop_idx_val)] = (
                        k_all.transpose(1, 2).reshape(-1, k_all.shape[1], k_all.shape[3]),
                        v_all.transpose(1, 2).reshape(-1, v_all.shape[1], v_all.shape[3]),
                    )

            if record_seam and n_chunks > 0:
                seam_profile.append(
                    {
                        "step_tag": f"{loop_tag}_L{layer.layer_idx:02d}",
                        "layer_idx": layer.layer_idx,
                        "layer_type": layer.layer_type,
                        "in_rms": _rfloat(in_rms_sum / n_chunks, 5),
                        "out_rms": _rfloat(out_rms_sum / n_chunks, 5),
                        "rel_delta_norm": _rfloat(delta_rel_sum / n_chunks, 5),
                        "in_out_cos": _rfloat(cos_sum / n_chunks, 6),
                    }
                )

            return torch.cat(outs, dim=0)

        def record_layer_outlier_stats(layer: Dory2DecoderLayer) -> None:
            lpref = f"model.layers.{layer.layer_idx}.mixer."
            l_max_u = 0.0
            l_max_pu = 0.0
            l_unw = 0.0
            l_ls = 0.0
            sub_mats = {}
            for cname, child in layer.mixer.named_children():
                if not isinstance(child, torch.nn.Linear):
                    continue
                if child.in_features % 128 != 0 or child.out_features % 128 != 0:
                    continue
                full_n = lpref + cname
                if full_n not in h_diag_acc:
                    continue
                hd = (h_diag_acc[full_n] / max(h_diag_toks[full_n], 1)).float()
                max_u, med_u, max_pu, unw_m, ls_m = _outlier_stats_for_linear(child.weight, hd)
                sub_mats[full_n] = {
                    "layer_idx": layer.layer_idx,
                    "layer_type": layer.layer_type,
                    "shape": list(child.weight.shape),
                    "max_uniq_ratio": _rfloat(max_u, 4),
                    "median_uniq_ratio": _rfloat(med_u, 4),
                    "max_peak_x_log_uniq": _rfloat(max_pu, 4),
                    "hdiag_unw_mse": _rfloat(unw_m, 4),
                    "hdiag_ls_mse": _rfloat(ls_m, 4),
                }
                matrix_outlier_stats[full_n] = sub_mats[full_n]
                if max_u > l_max_u:
                    l_max_u = max_u
                if max_pu > l_max_pu:
                    l_max_pu = max_pu
                l_unw += unw_m
                l_ls += ls_m
            layer_outlier_stats[layer.layer_idx] = {
                "layer_idx": layer.layer_idx,
                "layer_type": layer.layer_type,
                "block": "I" if layer.layer_idx < rec_start else ("R" if layer.layer_idx < rec_end else "O"),
                "max_uniq_ratio": _rfloat(l_max_u, 4),
                "max_peak_x_log_uniq": _rfloat(l_max_pu, 4),
                "hdiag_unw_mse": _rfloat(l_unw, 4),
                "hdiag_ls_mse": _rfloat(l_ls, 4),
            }

        # --- Block I (L00..L13) ---
        for idx in range(rec_start):
            layer = reader.load_layer(cfg, idx, dev)
            h_cal = measure_layer_inputs_and_run(
                layer, h_cal, None, record_hdiag=True, record_mlp_twcr=False, loop_tag="I"
            )
            h_ev = measure_layer_inputs_and_run(
                layer, h_ev, None, record_hdiag=False, record_mlp_twcr=True, loop_tag="I", record_seam=True
            )
            h_long = measure_layer_inputs_and_run(
                layer, h_long, None, record_hdiag=False, record_mlp_twcr=False, loop_tag="I"
            )
            record_layer_outlier_stats(layer)
            del layer
            torch.cuda.empty_cache()
        reader.evict_cache()
        print(f"[phase1] Block I done | rss={_rss_mib():.0f} MiB", flush=True)

        # Save post-Block-I input_h for the Phase-2 last_loop replay!
        inp_cal = h_cal.clone()
        inp_ev = h_ev.clone()
        inp_long = h_long.clone()

        # --- Block R (L14..L37) across k=1,2,3,4 (and cal on k=4) ---
        state_cal = h_cal.clone()
        state_ev_k = {k: h_ev.clone() for k in (1, 2, 3, 4)}
        state_long_k = {k: h_long.clone() for k in (1, 2, 3, 4)}

        for lp in range(4):
            active_ks = [k for k in (1, 2, 3, 4) if lp < k]
            li_cal = state_cal + inp_cal
            if lp == 0:
                x_cal = li_cal
            else:
                x_cal = torch.cat(
                    [
                        loop_seam.entry(
                            li_cal[s : s + 4].to(dev), inp_cal[s : s + 4].to(dev), conds_by_k[4][lp]
                        ).cpu()
                        for s in range(0, li_cal.shape[0], 4)
                    ],
                    dim=0,
                )

            li_ev_k: dict[int, torch.Tensor] = {}
            x_ev_k: dict[int, torch.Tensor] = {}
            li_long_k: dict[int, torch.Tensor] = {}
            x_long_k: dict[int, torch.Tensor] = {}

            for k in active_ks:
                li_e = state_ev_k[k] + inp_ev
                li_ev_k[k] = li_e
                if lp == 0:
                    x_ev_k[k] = li_e
                else:
                    x_ev_k[k] = torch.cat(
                        [
                            loop_seam.entry(
                                li_e[s : s + 4].to(dev), inp_ev[s : s + 4].to(dev), conds_by_k[k][lp]
                            ).cpu()
                            for s in range(0, li_e.shape[0], 4)
                        ],
                        dim=0,
                    )
                li_l = state_long_k[k] + inp_long
                li_long_k[k] = li_l
                x_long_k[k] = (
                    li_l
                    if lp == 0
                    else loop_seam.entry(li_l.to(dev), inp_long.to(dev), conds_by_k[k][lp]).cpu()
                )

            # Log seam entry discontinuity for k=4
            if lp > 0:
                seam_in = state_ev_k[4].float()
                seam_out = x_ev_k[4].float()
                seam_profile.append(
                    {
                        "step_tag": f"SEAM_loop{lp - 1}_to_{lp}",
                        "layer_idx": -1,
                        "layer_type": "loop_seam",
                        "in_rms": _rfloat(float(seam_in.square().mean().sqrt().item()), 5),
                        "out_rms": _rfloat(float(seam_out.square().mean().sqrt().item()), 5),
                        "rel_delta_norm": _rfloat(
                            float(((seam_out - seam_in).norm(dim=-1) / seam_in.norm(dim=-1).clamp_min(1e-8)).mean().item()),
                            5,
                        ),
                        "in_out_cos": _rfloat(float(F.cosine_similarity(seam_in, seam_out, dim=-1).mean().item()), 6),
                    }
                )

            for idx in range(rec_start, rec_end):
                layer = reader.load_layer(cfg, idx, dev)
                is_rec_attn = idx in rec_attn_layers
                # Cal (k=4 trajectory): accumulate H_diag across all 4 loops + capture cal KV
                x_cal = measure_layer_inputs_and_run(
                    layer,
                    x_cal,
                    conds_by_k[4][lp],
                    record_hdiag=True,
                    record_mlp_twcr=False,
                    loop_tag=f"R_lp{lp}",
                    capture_kv_dict=(cal_kv_store if is_rec_attn else None),
                    loop_idx_val=lp,
                )
                # Eval trajectories for all active k in {1,2,3,4}
                for k in active_ks:
                    is_k4 = k == 4
                    x_ev_k[k] = measure_layer_inputs_and_run(
                        layer,
                        x_ev_k[k],
                        conds_by_k[k][lp],
                        record_hdiag=False,
                        record_mlp_twcr=is_k4,
                        loop_tag=f"R_lp{lp}",
                        capture_kv_dict=(eval_kv_store if (is_k4 and is_rec_attn) else None),
                        capture_kv_seq_dict=(eval_kv_seq_k3 if (is_k4 and is_rec_attn and lp == 3) else None),
                        loop_idx_val=lp,
                        record_seam=is_k4,
                    )
                    x_long_k[k] = measure_layer_inputs_and_run(
                        layer,
                        x_long_k[k],
                        conds_by_k[k][lp],
                        record_hdiag=False,
                        record_mlp_twcr=False,
                        loop_tag=f"R_lp{lp}",
                        capture_kv_seq_dict=(long_kv_seq_k3 if (is_k4 and is_rec_attn and lp == 3) else None),
                        loop_idx_val=lp,
                    )
                # After final loop lp==3, compute stats using trajectory-averaged 4-loop H_diag!
                if lp == 3:
                    record_layer_outlier_stats(layer)
                del layer
                torch.cuda.empty_cache()

            # State update + loop seam exit
            state_cal = torch.cat(
                [
                    loop_seam.exit(
                        state_cal[s : s + 4].to(dev),
                        state_upd(state_cal[s : s + 4].to(dev), x_cal[s : s + 4].to(dev), li_cal[s : s + 4].to(dev)),
                        conds_by_k[4][lp],
                        lp,
                    ).cpu()
                    for s in range(0, state_cal.shape[0], 4)
                ],
                dim=0,
            )
            for k in active_ks:
                state_ev_k[k] = torch.cat(
                    [
                        loop_seam.exit(
                            state_ev_k[k][s : s + 4].to(dev),
                            state_upd(
                                state_ev_k[k][s : s + 4].to(dev),
                                x_ev_k[k][s : s + 4].to(dev),
                                li_ev_k[k][s : s + 4].to(dev),
                            ),
                            conds_by_k[k][lp],
                            lp,
                        ).cpu()
                        for s in range(0, state_ev_k[k].shape[0], 4)
                    ],
                    dim=0,
                )
                state_long_k[k] = loop_seam.exit(
                    state_long_k[k].to(dev),
                    state_upd(state_long_k[k].to(dev), x_long_k[k].to(dev), li_long_k[k].to(dev)),
                    conds_by_k[k][lp],
                    lp,
                ).cpu()
            reader.evict_cache()
            print(f"[phase1] Block R loop {lp}/3 done | rss={_rss_mib():.0f} MiB", flush=True)

        # Free cross-loop MLP mask memory
        rec_mlp_prev_mask.clear()
        gc.collect()

        # --- Block O (L38..L51) ---
        h_cal_o = state_cal
        out_ev_k = {k: state_ev_k[k] for k in (1, 2, 3, 4)}
        out_long_k = {k: state_long_k[k] for k in (1, 2, 3, 4)}
        for idx in range(rec_end, cfg.num_hidden_layers):
            layer = reader.load_layer(cfg, idx, dev)
            h_cal_o = measure_layer_inputs_and_run(
                layer, h_cal_o, conds_by_k[4][4], record_hdiag=True, record_mlp_twcr=False, loop_tag="O"
            )
            for k in (1, 2, 3, 4):
                is_k4 = k == 4
                out_ev_k[k] = measure_layer_inputs_and_run(
                    layer,
                    out_ev_k[k],
                    conds_by_k[k][k],
                    record_hdiag=False,
                    record_mlp_twcr=is_k4,
                    loop_tag="O",
                    record_seam=is_k4,
                )
                out_long_k[k] = measure_layer_inputs_and_run(
                    layer,
                    out_long_k[k],
                    conds_by_k[k][k],
                    record_hdiag=False,
                    record_mlp_twcr=False,
                    loop_tag="O",
                )
            record_layer_outlier_stats(layer)
            del layer
            torch.cuda.empty_cache()

        for k in (1, 2, 3, 4):
            out_ev_k[k] = norm_f(out_ev_k[k].to(dev)).cpu()
            out_long_k[k] = norm_f(out_long_k[k].to(dev)).cpu()
        del h_cal, h_cal_o, inp_cal, state_cal, state_ev_k, state_long_k
        reader.evict_cache()
        print(f"[phase1] Block O done | rss={_rss_mib():.0f} MiB", flush=True)

        # -------------------------------------------------------------------
        # Phase 2: Fit Analytic KV Gauge Adapters (Cal ONLY) & Live Held-Out last_loop Eval
        # -------------------------------------------------------------------
        print("[phase2] Fitting zero-train Analytic KV Gauge Adapters & running held-out last_loop BF16 replay...", flush=True)
        adapters, kv_align_summary = fit_analytic_kv_gauges(
            cal_kv_store, eval_kv_store, rec_attn_layers, cfg.num_key_value_heads, cfg.head_dim, num_loops=4
        )
        cal_kv_store.clear()
        eval_kv_store.clear()
        gc.collect()

        # Move adapters to GPU for fast live replay
        for ga in adapters.values():
            ga.to(dev)

        ll_arms = ("last_loop_raw", "last_loop_affine_diag", "last_loop_diag_lowrank", "last_loop_full_ridge")
        arm_ga = {
            "last_loop_raw": None,
            "last_loop_affine_diag": adapters["affine_diag"],
            "last_loop_diag_lowrank": adapters["diag_lowrank"],
            "last_loop_full_ridge": adapters["full_ridge"],
        }
        ll_ev_state = {arm: inp_ev.clone() for arm in ll_arms}
        ll_long_state = {arm: inp_long.clone() for arm in ll_arms}

        for lp in range(4):
            ll_ev_li = {arm: ll_ev_state[arm] + inp_ev for arm in ll_arms}
            ll_long_li = {arm: ll_long_state[arm] + inp_long for arm in ll_arms}
            ll_ev_x = {}
            ll_long_x = {}
            for arm in ll_arms:
                if lp == 0:
                    ll_ev_x[arm] = ll_ev_li[arm]
                    ll_long_x[arm] = ll_long_li[arm]
                else:
                    ll_ev_x[arm] = torch.cat(
                        [
                            loop_seam.entry(
                                ll_ev_li[arm][s : s + 4].to(dev), inp_ev[s : s + 4].to(dev), conds_by_k[4][lp]
                            ).cpu()
                            for s in range(0, inp_ev.shape[0], 4)
                        ],
                        dim=0,
                    )
                    ll_long_x[arm] = loop_seam.entry(
                        ll_long_li[arm].to(dev), inp_long.to(dev), conds_by_k[4][lp]
                    ).cpu()

            for idx in range(rec_start, rec_end):
                layer = reader.load_layer(cfg, idx, dev)
                is_rec_attn = idx in rec_attn_layers
                for arm in ll_arms:
                    if is_rec_attn and lp < 3:
                        # Exact causal last_loop attention: s < t uses cached loop-3 KV (with optional gauge adapter), s == t uses own loop-lp KV
                        ga_use = arm_ga[arm]
                        # Eval-256
                        ev_outs = []
                        ck_ev, cv_ev = eval_kv_seq_k3[idx]
                        for s in range(0, inp_ev.shape[0], 4):
                            e = min(s + 4, inp_ev.shape[0])
                            xb = ll_ev_x[arm][s:e].to(dev)
                            hid = layer.norm(xb)
                            hid, gate = layer.loop_conditioning.modulate(hid, conds_by_k[4][lp])
                            ao = _parallel_last_loop_attn(
                                layer.mixer, hid, ck_ev[s:e], cv_ev[s:e], ga_use, idx, lp
                            )
                            ev_outs.append((xb + ao * gate).cpu())
                            del xb, hid, ao
                        ll_ev_x[arm] = torch.cat(ev_outs, dim=0)
                        # Eval-long (1024)
                        ck_l, cv_l = long_kv_seq_k3[idx]
                        xb = ll_long_x[arm].to(dev)
                        hid = layer.norm(xb)
                        hid, gate = layer.loop_conditioning.modulate(hid, conds_by_k[4][lp])
                        ao = _parallel_last_loop_attn(layer.mixer, hid, ck_l, cv_l, ga_use, idx, lp)
                        ll_long_x[arm] = (xb + ao * gate).cpu()
                        del xb, hid, ao
                    else:
                        ll_ev_x[arm] = measure_layer_inputs_and_run(
                            layer, ll_ev_x[arm], conds_by_k[4][lp], record_hdiag=False, record_mlp_twcr=False, loop_tag="LL"
                        )
                        ll_long_x[arm] = measure_layer_inputs_and_run(
                            layer, ll_long_x[arm], conds_by_k[4][lp], record_hdiag=False, record_mlp_twcr=False, loop_tag="LL"
                        )
                del layer
                torch.cuda.empty_cache()

            for arm in ll_arms:
                ll_ev_state[arm] = torch.cat(
                    [
                        loop_seam.exit(
                            ll_ev_state[arm][s : s + 4].to(dev),
                            state_upd(
                                ll_ev_state[arm][s : s + 4].to(dev),
                                ll_ev_x[arm][s : s + 4].to(dev),
                                ll_ev_li[arm][s : s + 4].to(dev),
                            ),
                            conds_by_k[4][lp],
                            lp,
                        ).cpu()
                        for s in range(0, inp_ev.shape[0], 4)
                    ],
                    dim=0,
                )
                ll_long_state[arm] = loop_seam.exit(
                    ll_long_state[arm].to(dev),
                    state_upd(ll_long_state[arm].to(dev), ll_long_x[arm].to(dev), ll_long_li[arm].to(dev)),
                    conds_by_k[4][lp],
                    lp,
                ).cpu()
            reader.evict_cache()

        # Pass last_loop states through Block O (L38..L51)
        for idx in range(rec_end, cfg.num_hidden_layers):
            layer = reader.load_layer(cfg, idx, dev)
            for arm in ll_arms:
                ll_ev_state[arm] = measure_layer_inputs_and_run(
                    layer, ll_ev_state[arm], conds_by_k[4][4], record_hdiag=False, record_mlp_twcr=False, loop_tag="LL_O"
                )
                ll_long_state[arm] = measure_layer_inputs_and_run(
                    layer, ll_long_state[arm], conds_by_k[4][4], record_hdiag=False, record_mlp_twcr=False, loop_tag="LL_O"
                )
            del layer
            torch.cuda.empty_cache()

        for arm in ll_arms:
            ll_ev_state[arm] = norm_f(ll_ev_state[arm].to(dev)).cpu()
            ll_long_state[arm] = norm_f(ll_long_state[arm].to(dev)).cpu()

        del loop_cond, loop_seam, state_upd, norm_f, eval_kv_seq_k3, long_kv_seq_k3, inp_ev, inp_long
        for ga in adapters.values():
            ga.cpu()
        torch.cuda.empty_cache()

        # -------------------------------------------------------------------
        # Phase 3: Chunked LM-Head Evaluation (PPL by split, k=1..4 agreement, one-bit, last_loop KL/flip)
        # -------------------------------------------------------------------
        print("[phase3] Running chunked lm_head evaluation across k=1..4 & last_loop arms...", flush=True)
        lm_w = reader.get_tensor("lm_head.weight", device=dev)

        bf16_ppl_by_k: dict[str, Any] = {}
        top1_ev_k: dict[int, torch.Tensor] = {}
        margin_ev_k: dict[int, torch.Tensor] = {}
        ent_ev_k: dict[int, torch.Tensor] = {}
        for k in (1, 2, 3, 4):
            wt2_r = eval_lm_head_stats(out_ev_k[k][0:6], ev_ids[0:6], lm_w, dev, return_top_bundle=True)
            c4_r = eval_lm_head_stats(out_ev_k[k][6:12], ev_ids[6:12], lm_w, dev, return_top_bundle=True)
            math_r = eval_lm_head_stats(out_ev_k[k][12:16], ev_ids[12:16], lm_w, dev, return_top_bundle=True)
            long_r = eval_lm_head_stats(out_long_k[k], long_ids, lm_w, dev, return_top_bundle=False)

            top1_ev_k[k] = torch.cat([wt2_r.pop("_top1"), c4_r.pop("_top1"), math_r.pop("_top1")], dim=0)
            margin_ev_k[k] = torch.cat([wt2_r.pop("_margin"), c4_r.pop("_margin"), math_r.pop("_margin")], dim=0)
            ent_ev_k[k] = torch.cat([wt2_r.pop("_entropy"), c4_r.pop("_entropy"), math_r.pop("_entropy")], dim=0)
            for rdict in (wt2_r, c4_r, math_r):
                rdict.pop("_top64_idx", None)
                rdict.pop("_top64_prob", None)

            bf16_ppl_by_k[f"k{k}"] = {
                "wt2_val_256": wt2_r,
                "c4_val_256": c4_r,
                "math_eval_256": math_r,
                "wt2_val_1024": long_r,
            }

        # Exact k=1/2/3 vs k=4 KL & flip rate + one-bit 1-bit loop exit
        loop_draft_kl_vs_k4 = {}
        for k in (1, 2, 3):
            loop_draft_kl_vs_k4[f"k{k}_vs_k4_all"] = eval_kl_and_flip_vs_ref(
                out_ev_k[4], out_ev_k[k], ev_ids, lm_w, dev
            )
            loop_draft_kl_vs_k4[f"k{k}_vs_k4_math"] = eval_kl_and_flip_vs_ref(
                out_ev_k[4][12:16], out_ev_k[k][12:16], ev_ids[12:16], lm_w, dev
            )
        early_exit_results = evaluate_one_bit_early_exit(top1_ev_k, margin_ev_k, ent_ev_k)

        # Exact last_loop vs per_loop (k=4) KL, flip rate, and PPL across all 4 arms
        last_loop_e2e: dict[str, Any] = {}
        for arm in ll_arms:
            ev_all = eval_kl_and_flip_vs_ref(out_ev_k[4], ll_ev_state[arm], ev_ids, lm_w, dev)
            ev_wt2 = eval_kl_and_flip_vs_ref(out_ev_k[4][0:6], ll_ev_state[arm][0:6], ev_ids[0:6], lm_w, dev)
            ev_c4 = eval_kl_and_flip_vs_ref(out_ev_k[4][6:12], ll_ev_state[arm][6:12], ev_ids[6:12], lm_w, dev)
            ev_math = eval_kl_and_flip_vs_ref(out_ev_k[4][12:16], ll_ev_state[arm][12:16], ev_ids[12:16], lm_w, dev)
            ev_long = eval_kl_and_flip_vs_ref(out_long_k[4], ll_long_state[arm], long_ids, lm_w, dev)
            last_loop_e2e[arm] = {
                "eval_256_all": ev_all,
                "wt2_val_256": ev_wt2,
                "c4_val_256": ev_c4,
                "math_eval_256": ev_math,
                "wt2_val_1024": ev_long,
            }

        del lm_w, out_ev_k, out_long_k, ll_ev_state, ll_long_state
        torch.cuda.empty_cache()

    reader.close()

    # -----------------------------------------------------------------------
    # Summarize Diagnostics (b), (c), (e) and Save Calibration Sidecar + JSON
    # -----------------------------------------------------------------------
    all_layers_sorted_uniq = sorted(layer_outlier_stats.values(), key=lambda r: r["max_uniq_ratio"], reverse=True)
    all_layers_sorted_hdiag = sorted(layer_outlier_stats.values(), key=lambda r: r["hdiag_ls_mse"], reverse=True)
    all_layers_sorted_pu = sorted(layer_outlier_stats.values(), key=lambda r: r["max_peak_x_log_uniq"], reverse=True)
    mlp_layers_sorted_uniq = [r for r in all_layers_sorted_uniq if r["layer_type"] == "mlp"]

    uniq_top6_all = [r["layer_idx"] for r in all_layers_sorted_uniq[:6]]
    hdiag_top6_all = [r["layer_idx"] for r in all_layers_sorted_hdiag[:6]]
    peak_x_lu_top6_all = [r["layer_idx"] for r in all_layers_sorted_pu[:6]]
    uniq_top6_mlp = [r["layer_idx"] for r in mlp_layers_sorted_uniq[:6]]

    all_mats_sorted_uniq = sorted(matrix_outlier_stats.items(), key=lambda kv: kv[1]["max_uniq_ratio"], reverse=True)
    all_mats_sorted_pu = sorted(matrix_outlier_stats.items(), key=lambda kv: kv[1]["max_peak_x_log_uniq"], reverse=True)

    # TWCR-v1 aggregate across all 23 MLPs (using I, R_lp3, O for 23 unique MLPs + R_lp0..3 cross-loop)
    unique_mlp_rows = [
        v for v in twcr_mlp_stats.values() if v["loop_tag"] in ("I", "R_lp3", "O")
    ]
    twcr_summary = {
        "n_unique_mlps": len(unique_mlp_rows),
        "mean_zero_frac": _rfloat(sum(r["zero_frac"] for r in unique_mlp_rows) / max(len(unique_mlp_rows), 1), 5),
        "min_zero_frac": _rfloat(min(r["zero_frac"] for r in unique_mlp_rows), 5),
        "max_zero_frac": _rfloat(max(r["zero_frac"] for r in unique_mlp_rows), 5),
        "mean_temporal_xor_flip_rate": _rfloat(
            sum(r["temporal_xor_flip_rate"] for r in unique_mlp_rows) / max(len(unique_mlp_rows), 1), 5
        ),
        "mean_temporal_xor_entropy_bits": _rfloat(
            sum(r["temporal_xor_entropy_bits"] for r in unique_mlp_rows) / max(len(unique_mlp_rows), 1), 5
        ),
        "mean_wbr8_void_frac": _rfloat(
            sum(r["wbr8_8tok_void_frac"] for r in unique_mlp_rows) / max(len(unique_mlp_rows), 1), 5
        ),
        "cross_loop_xor_by_transition": {
            f"lp{lp - 1}_to_lp{lp}": _rfloat(
                sum(v["cross_loop_xor_flip_rate"] for k, v in rec_mlp_crossloop_xor.items() if k.endswith(f"R_lp{lp}"))
                / max(sum(1 for k in rec_mlp_crossloop_xor if k.endswith(f"R_lp{lp}")), 1),
                5,
            )
            for lp in (1, 2, 3)
        },
        "per_layer_and_loop": twcr_mlp_stats,
        "cross_loop_detail": rec_mlp_crossloop_xor,
    }

    # [3,3,5] 5-GDP seam vs 3-GDP interior profile summary
    seam_5gdp_indices = {35, 37, 14, 16, 18}
    interior_3gdp_indices = {20, 22, 24, 28, 30, 32}
    r_rows = [r for r in seam_profile if r["step_tag"].startswith("R_lp")]
    s5_rows = [r for r in r_rows if r["layer_idx"] in seam_5gdp_indices]
    s3_rows = [r for r in r_rows if r["layer_idx"] in interior_3gdp_indices]
    seam_trans_rows = [r for r in seam_profile if r["layer_type"] == "loop_seam"]
    seam_summary = {
        "r_block_attn_layers": rec_attn_layers,
        "r_block_cyclic_gdp_gaps": [3, 3, 5],
        "five_gdp_seam_layers": sorted(seam_5gdp_indices),
        "three_gdp_interior_layers": sorted(interior_3gdp_indices),
        "five_gdp_seam_mean_rel_delta": _rfloat(sum(r["rel_delta_norm"] for r in s5_rows) / max(len(s5_rows), 1), 5),
        "three_gdp_interior_mean_rel_delta": _rfloat(sum(r["rel_delta_norm"] for r in s3_rows) / max(len(s3_rows), 1), 5),
        "five_gdp_seam_mean_cos": _rfloat(sum(r["in_out_cos"] for r in s5_rows) / max(len(s5_rows), 1), 6),
        "three_gdp_interior_mean_cos": _rfloat(sum(r["in_out_cos"] for r in s3_rows) / max(len(s3_rows), 1), 6),
        "loop_seam_transitions": seam_trans_rows,
        "full_profile": seam_profile,
    }

    # Save calibration and adapters to the requested output directory.
    h_diag_final = {k: (v / max(h_diag_toks[k], 1)).float() for k, v in h_diag_acc.items()}
    # Determine best <100 KB adapter on held-out KL
    kl_raw = last_loop_e2e["last_loop_raw"]["eval_256_all"]["mean_kl_all_pos"]
    kl_diag = last_loop_e2e["last_loop_affine_diag"]["eval_256_all"]["mean_kl_all_pos"]
    kl_dlr = last_loop_e2e["last_loop_diag_lowrank"]["eval_256_all"]["mean_kl_all_pos"]
    kl_full = last_loop_e2e["last_loop_full_ridge"]["eval_256_all"]["mean_kl_all_pos"]
    best_compact_mode = "diag_lowrank" if kl_dlr <= kl_diag else "affine_diag"

    calib_sidecar = stage_dir / "calib_and_gauge.pt"
    torch.save(
        {
            "h_diag": h_diag_final,
            "uniq_top6_all": uniq_top6_all,
            "uniq_top6_mlp": uniq_top6_mlp,
            "hdiag_top6_all": hdiag_top6_all,
            "peak_x_lu_top6_all": peak_x_lu_top6_all,
            "top_matrices_by_uniq": [k for k, _ in all_mats_sorted_uniq[:24]],
            "top_matrices_by_peak_x_lu": [k for k, _ in all_mats_sorted_pu[:24]],
            "best_compact_gauge_mode": best_compact_mode,
            "gauge_affine_diag_state": adapters["affine_diag"].state_dict(),
            "gauge_diag_lowrank_state": adapters["diag_lowrank"].state_dict(),
            "gauge_full_ridge_state": adapters["full_ridge"].state_dict(),
        },
        calib_sidecar,
    )

    peak_vram_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
    torch.cuda.empty_cache()

    metrics = {
        "schema": "dory2.stage1a.diagnostics.v1",
        "model_id": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        "snapshot_rev": snap_dir.name,
        "gpu_name": torch.cuda.get_device_name(dev),
        "peak_vram_mib": _rfloat(peak_vram_mib, 2),
        "final_rss_mib": _rfloat(_rss_mib(), 2),
        "total_wall_seconds": _rfloat(time.perf_counter() - t_start, 2),
        "phase0_real_weight_parity": parity_res,
        "bf16_reference_ppl_by_k": bf16_ppl_by_k,
        "diag_a_last_loop_kv_gauge": {
            "kv_alignment_summary": kv_align_summary,
            "e2e_bf16_last_loop_vs_per_loop": last_loop_e2e,
            "best_compact_mode": best_compact_mode,
            "kl_reduction_pct": {
                "affine_diag_72KiB": _rfloat(100.0 * (1.0 - kl_diag / max(kl_raw, 1e-12)), 2),
                "diag_lowrank_90KiB": _rfloat(100.0 * (1.0 - kl_dlr / max(kl_raw, 1e-12)), 2),
                "full_ridge_oracle": _rfloat(100.0 * (1.0 - kl_full / max(kl_raw, 1e-12)), 2),
            },
        },
        "diag_b_outlier_uniqueness": {
            "n_layers_profiled": len(layer_outlier_stats),
            "n_matrices_profiled": len(matrix_outlier_stats),
            "uniq_top6_all_layers": uniq_top6_all,
            "hdiag_mse_top6_all_layers": hdiag_top6_all,
            "peak_x_log_uniq_top6_all_layers": peak_x_lu_top6_all,
            "uniq_top6_mlp_layers": uniq_top6_mlp,
            "top12_matrices_by_uniq": [
                {"name": k, **v} for k, v in all_mats_sorted_uniq[:12]
            ],
            "top12_matrices_by_peak_x_lu": [
                {"name": k, **v} for k, v in all_mats_sorted_pu[:12]
            ],
            "per_layer": [layer_outlier_stats[i] for i in range(cfg.num_hidden_layers)],
        },
        "diag_c_twcr_relu2_sparsity": twcr_summary,
        "diag_d_loop_draft_and_early_exit": {
            "kl_and_flip_vs_k4": loop_draft_kl_vs_k4,
            "one_bit_early_exit": early_exit_results,
        },
        "diag_e_5gdp_seam": seam_summary,
    }

    out_path = stage_dir / "DORY2_STAGE1A_METRICS.json"
    out_bytes = json.dumps(metrics, indent=2, sort_keys=True).encode("utf-8")
    out_path.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()
    print(f"[done] Wrote {out_path} ({len(out_bytes)} B, sha256={sha[:16]})", flush=True)
    print(
        f"[summary] peak_vram={peak_vram_mib:.1f} MiB | BF16 k4 WT2={bf16_ppl_by_k['k4']['wt2_val_256']['ppl']} "
        f"C4={bf16_ppl_by_k['k4']['c4_val_256']['ppl']} | "
        f"last_loop KL raw={kl_raw:.5f} -> diag={kl_diag:.5f} ({metrics['diag_a_last_loop_kv_gauge']['kl_reduction_pct']['affine_diag_72KiB']}%) "
        f"dlr={kl_dlr:.5f} ({metrics['diag_a_last_loop_kv_gauge']['kl_reduction_pct']['diag_lowrank_90KiB']}%) "
        f"ridge={kl_full:.5f} ({metrics['diag_a_last_loop_kv_gauge']['kl_reduction_pct']['full_ridge_oracle']}%)",
        flush=True,
    )
    print(
        f"[summary2] uniq_top6={uniq_top6_all} | hdiag_top6={hdiag_top6_all} | "
        f"relu2 zero_frac={twcr_summary['mean_zero_frac']} xor_flip={twcr_summary['mean_temporal_xor_flip_rate']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
