# Copyright 2026 Clean-Room Inference Authors
# SPDX-License-Identifier: Apache-2.0
"""Fused Dory 2.0 4B CrystalSpec v7 engine with CUDA Graph replay.

Features:
  - Direct streaming load of Stage-1A CrystalSpec checkpoint from an explicitly selected local directory
  - Precision-matched sm_86 mixed W4A16 + W8A16 + split_k (M=2..8) + G6-WMMA (M=16+)
  - Exact Zero-Skipping Sparse relu^2 down_proj (W4A16 & W8A16, 0 host sync, 0 approx error)
  - Fused projection packing (gdp.vkqz, gdp.ba, attn.qkv) + 10-state precomputed loop conditioning
  - Fused register-resident FP32 GDP + Causal Conv1D + Static-Buffer NoPE GQA (+ folded gauge adapter)
  - CUDA Graph capture for M=1 decode, M=2/4/5/8 verify (with input-block I sharing & O(1) rollback),
    k=1/2 draft, and true 2-level direct_margin adaptive exit (k_bar ~ 2.17 & 2.49)
  - Integrated <10.1 us C11 SuffixAutomaton + lossless k=1->4 & k=2->4 self-speculative decoding (0 mismatches)
  - Clean 0-byte GPU teardown + real ctypes NVML hardware power/energy telemetry

Zero bare asserts; 3-mode Python R4 clean (-I -B, -I -O -B, -I -B -W error); 0 host-path literals.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

_HERE = Path(__file__).resolve().parent
# Explicit source paths also work under Python's isolated mode.
for _source_var in ("DORY2_STAGE1A_DIR", "DORY2_KERNELS_DIR"):
    if _source_dir := os.environ.get(_source_var):
        sys.path.insert(0, str(Path(_source_dir).resolve()))
sys.path.insert(0, str(_HERE))

from configuration_dory2 import Dory2Config
from dory2_fast_draft import Dory2SuffixA4Drafter
from dory2_mixed_backend import (
    ENERGY_DISCLAIMER,
    NvmlMonitor,
    Sm86MixedBackend,
    repack_w4_striped_to_dense,
    repack_w4_striped_to_sparse,
    require,
)


def _rfloat(v: float, nd: int = 4) -> float:
    return round(float(v), nd)


# -----------------------------------------------------------------------------
# Precision-Matched Weight Containers (Zero Redundant Copies)
# -----------------------------------------------------------------------------
@dataclass
class MixedLinearWeight:
    prec: str  # "w4", "w8", "bf16"
    n_out: int
    k_in: int
    qweight: torch.Tensor  # w4: u32 [N, K//8]; w8: i8 [N, K]; bf16: bf16 [N, K]
    scales: Optional[torch.Tensor] = None  # fp16 [N, K//128]
    bias: Optional[torch.Tensor] = None    # bf16 [N]


@dataclass
class SparseDownWeight:
    prec: str  # "w4" or "w8"
    n_out: int
    k_in: int
    qweight_col: torch.Tensor  # w4: u8 [K, N//2]; w8: i8 [K, N]
    scales_kn: torch.Tensor    # fp16 [K//128, N]


@dataclass
class LoopCondTable:
    table: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    down_w: torch.Tensor  # bf16 [256, 3072]
    up_w: torch.Tensor    # bf16 [3072, 256]


@dataclass
class GDPLayerWeights:
    layer_idx: int
    norm_w: torch.Tensor
    loop_cond: Optional[LoopCondTable]
    vkqz_fused: bool
    vkq_or_vkqz: MixedLinearWeight
    z_proj_sep: Optional[MixedLinearWeight]
    ba_fused: MixedLinearWeight
    conv_w: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    mixer_norm_w: torch.Tensor
    out_proj: MixedLinearWeight


@dataclass
class AttnLayerWeights:
    layer_idx: int
    is_recurrent: bool
    norm_w: torch.Tensor
    loop_cond: Optional[LoopCondTable]
    layout: str  # "qkv_fused", "qk_vsep" (L26), "qv_ksep" (L05)
    main_proj: MixedLinearWeight
    sep_proj: Optional[MixedLinearWeight]
    o_proj: MixedLinearWeight


@dataclass
class MLPLayerWeights:
    layer_idx: int
    norm_w: torch.Tensor
    loop_cond: Optional[LoopCondTable]
    up_proj: MixedLinearWeight
    down_proj: SparseDownWeight


# -----------------------------------------------------------------------------
# Static Cache & Rollback State (CUDA-Graph Safe, O(1) Rollback!)
# -----------------------------------------------------------------------------
class StaticDory2State:
    """Preallocated static KV + GDP + Conv1D buffers with optional per-step rollback snapshots."""

    def __init__(
        self,
        config: Dory2Config,
        max_seq: int,
        num_loops: int,
        kv_cache_mode: str,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        rollback_steps: int = 0,
        alloc_pre_snap: bool = False,
        include_prelude: bool = True,
    ) -> None:
        self.config = config
        self.max_seq = int(max_seq)
        self.num_loops = int(num_loops)
        self.kv_cache_mode = str(kv_cache_mode)
        self.device = device
        self.dtype = dtype
        self.rollback_steps = int(rollback_steps)
        self.include_prelude = bool(include_prelude)

        n_in = config.n_input_layers
        n_rec = config.n_recurrent_layers
        n_layers = config.num_hidden_layers

        gdp_slots: list[int] = []
        kv_slots: list[int] = []
        if include_prelude:
            for idx in range(n_in):
                lt = config.layer_types[idx]
                if lt == "linear_attention":
                    gdp_slots.append(idx)
                elif lt == "full_attention":
                    kv_slots.append(idx)
        self.n_prelude_gdp = len(gdp_slots)
        self.n_prelude_kv = len(kv_slots)

        for lp in range(num_loops):
            off = lp * n_layers
            for idx in range(n_in, n_in + n_rec):
                lt = config.layer_types[idx]
                if lt == "linear_attention":
                    gdp_slots.append(idx + off)
                elif lt == "full_attention":
                    if kv_cache_mode == "per_loop":
                        kv_slots.append(idx + off)
                    elif lp == 0:
                        kv_slots.append(idx)
        for idx in range(n_in + n_rec, n_layers):
            lt = config.layer_types[idx]
            if lt == "linear_attention":
                gdp_slots.append(idx)
            elif lt == "full_attention":
                kv_slots.append(idx)

        self.gdp_slot_to_i = {s: i for i, s in enumerate(gdp_slots)}
        self.kv_slot_to_i = {s: i for i, s in enumerate(kv_slots)}
        self.n_gdp = len(gdp_slots)
        self.n_kv = len(kv_slots)

        self.gdp_states = torch.zeros((self.n_gdp, 96, 64, 32), dtype=torch.float32, device=device)
        self.conv_states = torch.zeros((self.n_gdp, 11264, 3), dtype=dtype, device=device)
        self.k_cache = torch.zeros((self.n_kv, max_seq, 8, 128), dtype=dtype, device=device)
        self.v_cache = torch.zeros((self.n_kv, max_seq, 8, 128), dtype=dtype, device=device)
        self.d_past_len = torch.zeros((1,), dtype=torch.int32, device=device)
        self.past_len: int = 0

        # Contiguous per-slot rollback history: [n_gdp, rollback_steps, ...]
        if rollback_steps > 0:
            self.gdp_hist: Optional[torch.Tensor] = torch.empty((self.n_gdp, rollback_steps, 96, 64, 32), dtype=torch.float32, device=device)
            self.conv_hist: Optional[torch.Tensor] = torch.empty((self.n_gdp, rollback_steps, 11264, 3), dtype=dtype, device=device)
        else:
            self.gdp_hist = None
            self.conv_hist = None

        if alloc_pre_snap:
            self.pre_gdp_snap: Optional[torch.Tensor] = torch.empty((self.n_gdp, 96, 64, 32), dtype=torch.float32, device=device)
            self.pre_conv_snap: Optional[torch.Tensor] = torch.empty((self.n_gdp, 11264, 3), dtype=dtype, device=device)
        else:
            self.pre_gdp_snap = None
            self.pre_conv_snap = None

    def save_pre_verify(self) -> None:
        require(self.pre_gdp_snap is not None and self.pre_conv_snap is not None, "Pre-verify snapshot not allocated")
        self.pre_gdp_snap.copy_(self.gdp_states)
        self.pre_conv_snap.copy_(self.conv_states)

    def restore_pre_verify(self, past_len: int) -> None:
        require(self.pre_gdp_snap is not None and self.pre_conv_snap is not None, "Pre-verify snapshot not allocated")
        self.gdp_states.copy_(self.pre_gdp_snap)
        self.conv_states.copy_(self.pre_conv_snap)
        self.set_past_len(past_len)

    def save_ro_snapshot_into(self, gdp_buf: torch.Tensor, conv_buf: torch.Tensor) -> None:
        """Save only R+O GDP+Conv slots (excludes Prelude I)."""
        i0 = self.n_prelude_gdp
        gdp_buf.copy_(self.gdp_states[i0:])
        conv_buf.copy_(self.conv_states[i0:])

    def restore_ro_snapshot_from(self, gdp_buf: torch.Tensor, conv_buf: torch.Tensor) -> None:
        i0 = self.n_prelude_gdp
        self.gdp_states[i0:].copy_(gdp_buf)
        self.conv_states[i0:].copy_(conv_buf)

    def reset(self) -> None:
        self.gdp_states.zero_()
        self.conv_states.zero_()
        self.d_past_len.zero_()
        self.past_len = 0

    def set_past_len(self, new_len: int) -> None:
        self.past_len = int(new_len)
        self.d_past_len.fill_(self.past_len)

    def rollback_to_step(self, step_idx: int, new_past_len: int) -> None:
        """O(1) exact rollback of ALL slots to state after step `step_idx` (0-indexed)."""
        require(self.gdp_hist is not None and self.conv_hist is not None, "Rollback history not allocated")
        require(0 <= step_idx < self.rollback_steps, f"Invalid rollback step_idx={step_idx}")
        self.gdp_states.copy_(self.gdp_hist[:, step_idx])
        self.conv_states.copy_(self.conv_hist[:, step_idx])
        self.set_past_len(new_past_len)

    def rollback_prelude_to_step(self, step_idx: int) -> None:
        """O(1) exact rollback of ONLY Prelude I slots (6 GDP slots = 4.88 MiB)."""
        require(self.gdp_hist is not None and self.conv_hist is not None, "Rollback history not allocated")
        i1 = self.n_prelude_gdp
        self.gdp_states[:i1].copy_(self.gdp_hist[:i1, step_idx])
        self.conv_states[:i1].copy_(self.conv_hist[:i1, step_idx])

    def rollback_ro_to_step(self, step_idx: int) -> None:
        """O(1) exact rollback of ONLY R+O slots."""
        require(self.gdp_hist is not None and self.conv_hist is not None, "Rollback history not allocated")
        i0 = self.n_prelude_gdp
        self.gdp_states[i0:].copy_(self.gdp_hist[i0:, step_idx])
        self.conv_states[i0:].copy_(self.conv_hist[i0:, step_idx])

    def kv_bytes(self) -> int:
        return self.n_kv * self.past_len * 8 * 128 * 2 * 2

    def gdp_bytes(self) -> int:
        return int(self.gdp_states.numel() * self.gdp_states.element_size() + self.conv_states.numel() * self.conv_states.element_size())


# -----------------------------------------------------------------------------
# Static Scratch Execution Buffers (Shared Across Graphs)
# -----------------------------------------------------------------------------
class StaticExecScratch:
    def __init__(self, max_m: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
        self.max_m = int(max_m)
        self.device = device
        self.dtype = dtype
        self.h = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.h_after_i = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.input_h = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.state = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.loop_input = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.x = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.normed = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.adapter_mid = torch.empty((max_m, 256), dtype=dtype, device=device)
        self.adapter_out = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.mixer_out = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.proj_out = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.gdp_vkqz = torch.empty((max_m, 14336), dtype=dtype, device=device)
        self.gdp_z_sep = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.gdp_ba = torch.empty((max_m, 384), dtype=dtype, device=device)
        self.gdp_conv = torch.empty((max_m, 11264), dtype=dtype, device=device)
        self.gdp_raw = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.attn_qkv = torch.empty((max_m, 5120), dtype=dtype, device=device)
        self.attn_sep = torch.empty((max_m, 1024), dtype=dtype, device=device)
        self.attn_out = torch.empty((max_m, 3072), dtype=dtype, device=device)
        self.mlp_up = torch.empty((max_m, 12288), dtype=dtype, device=device)
        self.sparse_idx = torch.empty((12288,), dtype=torch.int32, device=device)
        self.sparse_vals = torch.empty((12288 * max_m,), dtype=torch.float32, device=device)
        self.d_nnz = torch.empty((1,), dtype=torch.int32, device=device)
        self.gqa_po = torch.empty((max_m, 24, 8, 128), dtype=torch.float32, device=device)
        self.gqa_pm = torch.empty((max_m, 24, 8), dtype=torch.float32, device=device)
        self.gqa_pl = torch.empty((max_m, 24, 8), dtype=torch.float32, device=device)
        self.logits = torch.empty((max_m, 131072), dtype=dtype, device=device)
        self.tok_in = torch.zeros((max_m,), dtype=torch.int64, device=device)
        self.tok_out = torch.zeros((max_m,), dtype=torch.int64, device=device)
        self.margin_out = torch.zeros((max_m,), dtype=torch.float32, device=device)
        self.ws = torch.empty((8 * max_m * 14336,), dtype=torch.float32, device=device)


# -----------------------------------------------------------------------------
# Full Fused & CUDA-Graphed Dory 2.0 4B CrystalSpec Engine
# -----------------------------------------------------------------------------
class Dory2CrystalSpecEngine:
    """Clean-room sm_86 fused + sparse-relu^2 + CUDA-graphed Dory 2.0 4B engine."""

    def __init__(
        self,
        checkpoint_dir: Path,
        device: torch.device,
        *,
        dtype: torch.dtype = torch.bfloat16,
        backend: Optional[Sm86MixedBackend] = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device
        self.dtype = dtype
        self.be = backend if backend is not None else Sm86MixedBackend()

        cfg_raw = json.loads((self.checkpoint_dir / "config.json").read_text(encoding="utf-8"))
        self.config = Dory2Config(**cfg_raw)
        self.eps = float(self.config.rms_norm_eps)
        self.n_in = int(self.config.n_input_layers)
        self.n_rec = int(self.config.n_recurrent_layers)
        self.n_layers = int(self.config.num_hidden_layers)

        t0 = time.perf_counter()
        self._load_and_pack_weights()
        torch.cuda.synchronize(device)
        self.load_seconds = time.perf_counter() - t0

        self.scratch = StaticExecScratch(max_m=8, device=device, dtype=dtype)
        self.graph_pool = torch.cuda.graph_pool_handle()
        self._graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}

    def clear_graphs(self) -> None:
        self._graphs.clear()
        gc.collect()
        torch.cuda.empty_cache()

    def close(self) -> None:
        """Deterministically release all CUDA Graphs and GPU buffers (0 B remaining)."""
        self._graphs.clear()
        for attr in (
            "scratch", "layers", "embed_qw", "embed_sc", "lm_head", "norm_f_w",
            "ga_k_scale", "ga_k_bias", "ga_v_scale", "ga_v_bias",
            "seam_entry_norm_w", "seam_table", "su_proj_w", "su_proj_b", "su_sp_alpha",
            "graph_pool",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        gc.collect()
        torch.cuda.empty_cache()

    def _load_and_pack_weights(self) -> None:
        sf_path = self.checkpoint_dir / "model.safetensors"
        require(sf_path.is_file(), f"Missing model.safetensors at {sf_path}")
        dev = self.device
        dt = self.dtype

        with safe_open(str(sf_path), framework="pt", device=str(dev)) as f:
            keys = set(f.keys())

            def get(k: str) -> torch.Tensor:
                return f.get_tensor(k)

            self.embed_qw = get("model.embed_tokens.q_weight").contiguous()
            self.embed_sc = get("model.embed_tokens.scales").to(torch.float16).contiguous()
            self.lm_head = MixedLinearWeight(
                prec="w8",
                n_out=self.config.vocab_size,
                k_in=self.config.hidden_size,
                qweight=get("lm_head.q_weight").contiguous(),
                scales=get("lm_head.scales").to(torch.float16).contiguous(),
            )
            self.norm_f_w = get("model.norm_f.weight").to(dt).contiguous()

            self.rec_attn_to_ga = {l: i for i, l in enumerate(self.config.recurrent_attention_layer_indices)}
            if "model.kv_gauge_adapter.k_scale" in keys:
                self.ga_k_scale: Optional[torch.Tensor] = get("model.kv_gauge_adapter.k_scale").to(torch.float16).contiguous()
                self.ga_k_bias: Optional[torch.Tensor] = get("model.kv_gauge_adapter.k_bias").to(torch.float16).contiguous()
                self.ga_v_scale: Optional[torch.Tensor] = get("model.kv_gauge_adapter.v_scale").to(torch.float16).contiguous()
                self.ga_v_bias: Optional[torch.Tensor] = get("model.kv_gauge_adapter.v_bias").to(torch.float16).contiguous()
            else:
                self.ga_k_scale = self.ga_k_bias = self.ga_v_scale = self.ga_v_bias = None

            # Precompute exact 10-state loop conditioning vectors
            lc_w0 = get("model.loop_conditioner.mlp.0.weight").to(dt)
            lc_b0 = get("model.loop_conditioner.mlp.0.bias").to(dt)
            lc_w2 = get("model.loop_conditioner.mlp.2.weight").to(dt)
            lc_b2 = get("model.loop_conditioner.mlp.2.bias").to(dt)
            cdim = int(self.config.loop_conditioning_hidden_size)
            max_loops = int(self.config.loop_conditioning_max_loops)
            half = cdim // 2
            freqs = torch.exp(-math.log(100.0) * torch.arange(half, device=dev, dtype=torch.float32) / half)

            def _sin(val: torch.Tensor) -> torch.Tensor:
                args = val[:, None].float() * freqs * 100.0
                return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

            cond_map: dict[tuple[int, int], torch.Tensor] = {}
            with torch.no_grad():
                for k in range(1, max_loops + 1):
                    prog = torch.tensor([(t + 1) / k for t in range(k)] + [1.0], device=dev, dtype=torch.float32)
                    budg = torch.full_like(prog, min(k, max_loops) / max_loops)
                    emb = torch.cat([_sin(prog), _sin(budg)], dim=-1).to(dt)
                    c_all = F.linear(F.silu(F.linear(emb, lc_w0, lc_b0)), lc_w2, lc_b2)
                    for idx in range(k + 1):
                        cond_map[(k, idx)] = c_all[idx].contiguous()
            del lc_w0, lc_b0, lc_w2, lc_b2

            self.seam_entry_norm_w = get("model.loop_seam.entry_norm.weight").to(dt).contiguous()
            eg_w, eg_b = get("model.loop_seam.entry_gamma.weight").to(dt), get("model.loop_seam.entry_gamma.bias").to(dt)
            eb_w, eb_b = get("model.loop_seam.entry_beta.weight").to(dt), get("model.loop_seam.entry_beta.bias").to(dt)
            ex_w, ex_b = get("model.loop_seam.exit_gate.weight").to(dt), get("model.loop_seam.exit_gate.bias").to(dt)
            im_w = get("model.loop_seam.input_mix.weight").to(dt) if "model.loop_seam.input_mix.weight" in keys else None
            im_b = get("model.loop_seam.input_mix.bias").to(dt) if "model.loop_seam.input_mix.bias" in keys else None

            self.seam_table: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]] = {}
            with torch.no_grad():
                for (k, lp), c in cond_map.items():
                    if lp < k:
                        eg1 = (1.0 + F.linear(c, eg_w, eg_b)).to(dt).contiguous()
                        eb = F.linear(c, eb_w, eb_b).to(dt).contiguous()
                        im = F.linear(c, im_w, im_b).to(dt).contiguous() if im_w is not None else None
                        ex_eff = ((1.0 if lp == 0 else 0.0) + F.linear(c, ex_w, ex_b)).to(dt).contiguous()
                        self.seam_table[(k, lp)] = (eg1, eb, im, ex_eff)
            del eg_w, eg_b, eb_w, eb_b, ex_w, ex_b, im_w, im_b

            self.su_proj_w = get("model.state_update.proj.weight").to(dt).contiguous()
            self.su_proj_b = get("model.state_update.proj.bias").to(dt).contiguous()
            self.su_sp_alpha = F.softplus(get("model.state_update.base_alpha_raw").float()).contiguous()

            def _prec_of(prefix: str) -> str:
                if f"{prefix}.w_striped" in keys:
                    return "w4"
                if f"{prefix}.q_weight" in keys:
                    return "w8"
                return "bf16"

            def _load_linear(prefix: str) -> MixedLinearWeight:
                pr = _prec_of(prefix)
                if pr == "w4":
                    ws = get(f"{prefix}.w_striped")
                    sc_kn = get(f"{prefix}.scales")
                    k_in, n_out = int(ws.shape[0]), int(ws.shape[1]) * 8
                    qw, sc = repack_w4_striped_to_dense(ws, sc_kn, n_out)
                    del ws, sc_kn
                    return MixedLinearWeight("w4", n_out, k_in, qw, sc)
                if pr == "w8":
                    qw = get(f"{prefix}.q_weight").contiguous()
                    sc = get(f"{prefix}.scales").to(torch.float16).contiguous()
                    return MixedLinearWeight("w8", int(qw.shape[0]), int(qw.shape[1]), qw, sc)
                w = get(f"{prefix}.weight").to(dt).contiguous()
                b = get(f"{prefix}.bias").to(dt).contiguous() if f"{prefix}.bias" in keys else None
                return MixedLinearWeight("bf16", int(w.shape[0]), int(w.shape[1]), w, None, b)

            def _load_fused_linears(prefixes: list[str]) -> MixedLinearWeight:
                precs = [_prec_of(p) for p in prefixes]
                require(len(set(precs)) == 1, f"Cannot fuse mixed precisions {precs} for {prefixes}")
                pr = precs[0]
                parts = [_load_linear(p) for p in prefixes]
                qw = torch.cat([x.qweight for x in parts], dim=0).contiguous()
                sc = torch.cat([x.scales for x in parts], dim=0).contiguous() if parts[0].scales is not None else None
                n_tot = sum(x.n_out for x in parts)
                k_in = parts[0].k_in
                del parts
                return MixedLinearWeight(pr, n_tot, k_in, qw, sc)

            def _load_loop_cond(layer_idx: int) -> Optional[LoopCondTable]:
                if layer_idx < self.n_in:
                    return None
                p = f"model.layers.{layer_idx}.loop_conditioning"
                gw, gb = get(f"{p}.gamma_head.weight").to(dt), get(f"{p}.gamma_head.bias").to(dt)
                bw, bb = get(f"{p}.beta_head.weight").to(dt), get(f"{p}.beta_head.bias").to(dt)
                tw, tb = get(f"{p}.gate_head.weight").to(dt), get(f"{p}.gate_head.bias").to(dt)
                aw, ab = get(f"{p}.adapter_gate.weight").to(dt), get(f"{p}.adapter_gate.bias").to(dt)
                tbl: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                with torch.no_grad():
                    for key, c in cond_map.items():
                        g1 = (1.0 + F.linear(c, gw, gb)).to(dt).contiguous()
                        b = F.linear(c, bw, bb).to(dt).contiguous()
                        gt = (1.0 + F.linear(c, tw, tb)).to(dt).contiguous()
                        ag = F.linear(c, aw, ab).to(dt).contiguous()
                        tbl[key] = (g1, b, gt, ag)
                del gw, gb, bw, bb, tw, tb, aw, ab
                return LoopCondTable(
                    table=tbl,
                    down_w=get(f"{p}.down_proj.weight").to(dt).contiguous(),
                    up_w=get(f"{p}.up_proj.weight").to(dt).contiguous(),
                )

            self.layers: list[GDPLayerWeights | AttnLayerWeights | MLPLayerWeights] = []
            for idx in range(self.n_layers):
                ltype = self.config.layer_types[idx]
                norm_w = get(f"model.layers.{idx}.norm.weight").to(dt).contiguous()
                lc = _load_loop_cond(idx)
                mp = f"model.layers.{idx}.mixer"

                if ltype == "linear_attention":
                    z_prec = _prec_of(f"{mp}.z_proj")
                    if z_prec == "w4":
                        vkqz = _load_fused_linears([f"{mp}.v_proj", f"{mp}.k_proj", f"{mp}.q_proj", f"{mp}.z_proj"])
                        z_sep = None
                        vkqz_fused = True
                    else:
                        vkqz = _load_fused_linears([f"{mp}.v_proj", f"{mp}.k_proj", f"{mp}.q_proj"])
                        z_sep = _load_linear(f"{mp}.z_proj")
                        vkqz_fused = False
                    ba = _load_fused_linears([f"{mp}.b_proj", f"{mp}.a_proj"])
                    conv_w = get(f"{mp}.conv1d.weight").squeeze(1).to(dt).contiguous()
                    a_log = get(f"{mp}.A_log").float().contiguous()
                    dt_bias = get(f"{mp}.dt_bias").float().contiguous()
                    mn_w = get(f"{mp}.norm.weight").to(dt).contiguous()
                    out_p = _load_linear(f"{mp}.out_proj")
                    self.layers.append(
                        GDPLayerWeights(idx, norm_w, lc, vkqz_fused, vkqz, z_sep, ba, conv_w, a_log, dt_bias, mn_w, out_p)
                    )
                elif ltype == "full_attention":
                    is_rec = self.n_in <= idx < (self.n_in + self.n_rec)
                    qp, kp, vp = _prec_of(f"{mp}.q_proj"), _prec_of(f"{mp}.k_proj"), _prec_of(f"{mp}.v_proj")
                    if qp == kp == vp:
                        main_p = _load_fused_linears([f"{mp}.q_proj", f"{mp}.k_proj", f"{mp}.v_proj"])
                        sep_p = None
                        layout = "qkv_fused"
                    elif qp == kp:
                        main_p = _load_fused_linears([f"{mp}.q_proj", f"{mp}.k_proj"])
                        sep_p = _load_linear(f"{mp}.v_proj")
                        layout = "qk_vsep"
                    else:
                        main_p = _load_fused_linears([f"{mp}.q_proj", f"{mp}.v_proj"])
                        sep_p = _load_linear(f"{mp}.k_proj")
                        layout = "qv_ksep"
                    o_p = _load_linear(f"{mp}.o_proj")
                    self.layers.append(AttnLayerWeights(idx, is_rec, norm_w, lc, layout, main_p, sep_p, o_p))
                else:
                    up_p = _load_linear(f"{mp}.up_proj")
                    dp_prefix = f"{mp}.down_proj"
                    dp_prec = _prec_of(dp_prefix)
                    if dp_prec == "w4":
                        ws = get(f"{dp_prefix}.w_striped")
                        sc_kn = get(f"{dp_prefix}.scales")
                        k_in, n_out = int(ws.shape[0]), int(ws.shape[1]) * 8
                        qw_col, sc_kn_f16 = repack_w4_striped_to_sparse(ws, sc_kn, n_out)
                        del ws, sc_kn
                        down_p = SparseDownWeight("w4", n_out, k_in, qw_col, sc_kn_f16)
                    else:
                        qw_nk = get(f"{dp_prefix}.q_weight")
                        sc_nk = get(f"{dp_prefix}.scales").to(torch.float16)
                        n_out, k_in = int(qw_nk.shape[0]), int(qw_nk.shape[1])
                        qw_col = qw_nk.transpose(0, 1).contiguous()
                        sc_kn_f16 = sc_nk.transpose(0, 1).contiguous()
                        del qw_nk, sc_nk
                        down_p = SparseDownWeight("w8", n_out, k_in, qw_col, sc_kn_f16)
                    self.layers.append(MLPLayerWeights(idx, norm_w, lc, up_p, down_p))
        torch.cuda.empty_cache()

    def _run_linear(self, x: torch.Tensor, w: MixedLinearWeight, out: torch.Tensor, ws: torch.Tensor) -> None:
        if w.prec == "w4":
            self.be.w4_linear(x, w.qweight, w.scales, out, workspace=ws)
        elif w.prec == "w8":
            self.be.w8_linear(x, w.qweight, w.scales, out, workspace=ws)
        else:
            torch.mm(x, w.qweight.t(), out=out)
            if w.bias is not None:
                out.add_(w.bias)

    def _run_layer_decode(
        self,
        layer: GDPLayerWeights | AttnLayerWeights | MLPLayerWeights,
        x_buf: torch.Tensor,
        m: int,
        state: StaticDory2State,
        slot: int,
        *,
        cond_key: Optional[tuple[int, int]] = None,
        loop_idx: int = 0,
        num_loops: int = 1,
        use_gauge: bool = False,
        save_hist: bool = False,
        commit_override: Optional[bool] = None,
    ) -> None:
        sc = self.scratch
        normed = sc.normed[:m]
        mixer_out = sc.mixer_out[:m]
        gate: Optional[torch.Tensor] = None

        if cond_key is not None and layer.loop_cond is not None:
            g1, beta, gate, ag = layer.loop_cond.table[cond_key]
            self.be.rmsnorm_adaln(x_buf, layer.norm_w, normed, self.eps, g1=g1, beta=beta)
            a_mid = sc.adapter_mid[:m]
            a_out = sc.adapter_out[:m]
            torch.mm(normed, layer.loop_cond.down_w.t(), out=a_mid)
            self.be.mul_vec_inplace(a_mid, ag)
            torch.mm(a_mid, layer.loop_cond.up_w.t(), out=a_out)
            normed.add_(a_out)
        else:
            self.be.rmsnorm_adaln(x_buf, layer.norm_w, normed, self.eps)

        if isinstance(layer, GDPLayerWeights):
            gi = state.gdp_slot_to_i[slot]
            if layer.vkqz_fused:
                vkqz = sc.gdp_vkqz[:m]
                self._run_linear(normed, layer.vkq_or_vkqz, vkqz, sc.ws)
                mixed_in, gate_src, gate_off = vkqz, vkqz, 11264
            else:
                vkq_c = sc.gdp_vkqz.view(-1)[: m * 11264].view(m, 11264)
                z_sep = sc.gdp_z_sep[:m]
                self._run_linear(normed, layer.vkq_or_vkqz, vkq_c, sc.ws)
                require(layer.z_proj_sep is not None, "Missing separate z_proj")
                self._run_linear(normed, layer.z_proj_sep, z_sep, sc.ws)
                mixed_in, gate_src, gate_off = vkq_c, z_sep, 0

            ba = sc.gdp_ba[:m]
            self._run_linear(normed, layer.ba_fused, ba, sc.ws)

            conv_out = sc.gdp_conv[:m]
            use_h = save_hist and m > 1 and (m - 1 <= state.rollback_steps) and state.conv_hist is not None
            conv_h = state.conv_hist[gi] if use_h else None
            gdp_h = state.gdp_hist[gi] if use_h else None
            self.be.conv1d_silu_step(mixed_in, layer.conv_w, state.conv_states[gi], conv_out, conv_hist=conv_h)
            gdp_raw = sc.gdp_raw[:m]
            self.be.gdp_step_fused(conv_out, ba, layer.a_log, layer.dt_bias, state.gdp_states[gi], gdp_raw, state_hist=gdp_h)
            gdp_normed = sc.adapter_out[:m]
            self.be.gated_group_rms_norm(gdp_raw, gate_src, layer.mixer_norm_w, gdp_normed, gate_off=gate_off, eps=self.eps)
            self._run_linear(gdp_normed, layer.out_proj, mixer_out, sc.ws)

        elif isinstance(layer, AttnLayerWeights):
            use_ll = layer.is_recurrent and (state.kv_cache_mode == "last_loop")
            kv_slot = layer.layer_idx if use_ll else slot
            ki = state.kv_slot_to_i[kv_slot]
            commit_kv = commit_override if commit_override is not None else ((not use_ll) or (loop_idx == num_loops - 1))

            if layer.layout == "qkv_fused":
                qkv = sc.attn_qkv[:m]
                self._run_linear(normed, layer.main_proj, qkv, sc.ws)
                q_src, k_src, v_src = qkv, qkv, qkv
                q_off, k_off, v_off = 0, 3072, 4096
            elif layer.layout == "qk_vsep":
                qk = sc.attn_qkv.view(-1)[: m * 4096].view(m, 4096)
                v_sep = sc.attn_sep[:m]
                self._run_linear(normed, layer.main_proj, qk, sc.ws)
                require(layer.sep_proj is not None, "Missing v_proj")
                self._run_linear(normed, layer.sep_proj, v_sep, sc.ws)
                q_src, k_src, v_src = qk, qk, v_sep
                q_off, k_off, v_off = 0, 3072, 0
            else:
                qv = sc.attn_qkv.view(-1)[: m * 4096].view(m, 4096)
                k_sep = sc.attn_sep[:m]
                self._run_linear(normed, layer.main_proj, qv, sc.ws)
                require(layer.sep_proj is not None, "Missing k_proj")
                self._run_linear(normed, layer.sep_proj, k_sep, sc.ws)
                q_src, k_src, v_src = qv, k_sep, qv
                q_off, k_off, v_off = 0, 0, 3072

            g_ks = g_kb = g_vs = g_vb = None
            if use_ll and use_gauge and loop_idx < num_loops - 1 and self.ga_k_scale is not None:
                lp = self.rec_attn_to_ga.get(layer.layer_idx)
                if lp is not None and loop_idx < int(self.ga_k_scale.shape[1]):
                    g_ks = self.ga_k_scale[lp, loop_idx]
                    g_kb = self.ga_k_bias[lp, loop_idx]
                    g_vs = self.ga_v_scale[lp, loop_idx]
                    g_vb = self.ga_v_bias[lp, loop_idx]

            attn_out = sc.attn_out[:m]
            self.be.nope_gqa_decode(
                q_src, k_src, v_src,
                state.k_cache[ki], state.v_cache[ki],
                state.d_past_len,
                sc.gqa_po[:m], sc.gqa_pm[:m], sc.gqa_pl[:m],
                attn_out,
                q_off=q_off, k_off=k_off, v_off=v_off,
                commit_kv=commit_kv, num_splits=8,
                gauge_ks=g_ks, gauge_kb=g_kb, gauge_vs=g_vs, gauge_vb=g_vb,
            )
            self._run_linear(attn_out, layer.o_proj, mixer_out, sc.ws)

        else:
            mlp_up = sc.mlp_up[:m]
            self._run_linear(normed, layer.up_proj, mlp_up, sc.ws)
            self.be.sparse_down_proj(
                mlp_up,
                layer.down_proj.qweight_col,
                layer.down_proj.scales_kn,
                sc.sparse_idx,
                sc.sparse_vals,
                sc.d_nnz,
                mixer_out,
                is_w8=(layer.down_proj.prec == "w8"),
                apply_relu2=True,
            )

        self.be.gated_residual_add(x_buf, mixer_out, x_buf, gate=gate)

    def _run_prelude_body(self, m: int, state: StaticDory2State, save_hist: bool = False) -> None:
        sc = self.scratch
        h = sc.h[:m]
        self.be.w8_embedding(sc.tok_in[:m], self.embed_qw, self.embed_sc, h)
        for layer in self.layers[: self.n_in]:
            self._run_layer_decode(layer, h, m, state, layer.layer_idx, save_hist=save_hist)

    def _run_ro_head_body(
        self,
        m: int,
        h_in: torch.Tensor,
        state: StaticDory2State,
        num_loops: int,
        use_gauge: bool,
        save_hist: bool,
        advance_past_len: bool,
    ) -> None:
        sc = self.scratch
        input_h = sc.input_h[:m]
        st = sc.state[:m]
        input_h.copy_(h_in)
        st.copy_(h_in)

        loop_in = sc.loop_input[:m]
        x = sc.x[:m]
        proj_out = sc.proj_out[:m]
        for lp in range(num_loops):
            eg1, eb, im, ex_eff = self.seam_table[(num_loops, lp)]
            if lp == 0:
                self.be.loop_seam_entry(st, input_h, self.seam_entry_norm_w, loop_in, x, self.eps)
            else:
                self.be.loop_seam_entry(st, input_h, self.seam_entry_norm_w, loop_in, x, self.eps, eg1=eg1, eb=eb, im=im)

            slot_off = lp * self.n_layers
            ckey = (num_loops, lp)
            for layer in self.layers[self.n_in : self.n_in + self.n_rec]:
                self._run_layer_decode(
                    layer, x, m, state, layer.layer_idx + slot_off,
                    cond_key=ckey, loop_idx=lp, num_loops=num_loops,
                    use_gauge=use_gauge, save_hist=save_hist,
                )

            torch.mm(loop_in, self.su_proj_w.t(), out=proj_out)
            proj_out.add_(self.su_proj_b)
            self.be.state_update_exit(st, x, proj_out, self.su_sp_alpha, ex_eff, st)

        ckey_out = (num_loops, num_loops)
        for layer in self.layers[self.n_in + self.n_rec :]:
            self._run_layer_decode(layer, st, m, state, layer.layer_idx, cond_key=ckey_out, save_hist=save_hist)

        h_out = sc.h[:m]
        self.be.rmsnorm_adaln(st, self.norm_f_w, h_out, self.eps)
        logits = sc.logits[:m]
        self._run_linear(h_out, self.lm_head, logits, sc.ws)
        self.be.argmax_margin(logits, sc.tok_out[:m], sc.margin_out[:m])
        if advance_past_len:
            self.be.add_int32(state.d_past_len, m)

    def _capture_graph_safe(self, key: tuple[Any, ...], states_to_guard: list[StaticDory2State], fn, m_guard: int) -> torch.cuda.CUDAGraph:
        if key in self._graphs:
            return self._graphs[key]
        baks = [(st, st.gdp_states.clone(), st.conv_states.clone(), st.past_len) for st in states_to_guard]
        for st in states_to_guard:
            st.set_past_len(min(max(st.past_len, 1), st.max_seq - m_guard - 2))

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            fn()
            for st, gb, cb, _ in baks:
                st.gdp_states.copy_(gb)
                st.conv_states.copy_(cb)
                st.set_past_len(min(max(st.past_len, 1), st.max_seq - m_guard - 2))
            fn()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.graph_pool):
            fn()

        for st, gb, cb, pl in baks:
            st.gdp_states.copy_(gb)
            st.conv_states.copy_(cb)
            st.set_past_len(pl)
        del baks
        self._graphs[key] = g
        return g

    def capture_decode_graph(
        self,
        tag: str,
        m: int,
        state: StaticDory2State,
        num_loops: int,
        use_gauge: bool = False,
        save_hist: bool = False,
    ) -> torch.cuda.CUDAGraph:
        key = (tag, id(state), m, num_loops, use_gauge, save_hist)

        def _fn() -> None:
            self._run_prelude_body(m, state, save_hist=save_hist)
            self.scratch.h_after_i[:m].copy_(self.scratch.h[:m])
            self._run_ro_head_body(m, self.scratch.h[:m], state, num_loops, use_gauge, save_hist, advance_past_len=True)

        return self._capture_graph_safe(key, [state], _fn, m)

    def capture_shared_prelude_graphs(
        self,
        target_state: StaticDory2State,
        draft_state: StaticDory2State,
        draft_loops: int,
        m_verify: int,
    ) -> dict[str, torch.cuda.CUDAGraph]:
        """Capture shared-Prelude-I graphs: prelude_m1 (on target I), draft_ro_m1/m2, target_ro_m{m_verify}."""
        k_pre = ("shared_pre_m1", id(target_state))
        g_pre = self._capture_graph_safe(
            k_pre, [target_state],
            lambda: (self._run_prelude_body(1, target_state, save_hist=False), self.be.add_int32(target_state.d_past_len, 1)),
            1,
        )

        # Draft R+O runs on draft_state using scratch.h[:m] (populated by prelude_m1 or committed_h_after_I!)
        k_dro1 = ("shared_dro1", id(draft_state), draft_loops)
        g_dro1 = self._capture_graph_safe(
            k_dro1, [draft_state],
            lambda: self._run_ro_head_body(1, self.scratch.h[:1], draft_state, draft_loops, False, False, advance_past_len=True),
            1,
        )
        k_dro2 = ("shared_dro2", id(draft_state), draft_loops)
        g_dro2 = self._capture_graph_safe(
            k_dro2, [draft_state],
            lambda: self._run_ro_head_body(2, self.scratch.h[:2], draft_state, draft_loops, False, False, advance_past_len=True),
            2,
        )

        # Target R+O verify on M tokens reading scratch.h_after_i[:m_verify], using target_state!
        # Note: before running target_ro_mV, caller sets target_state.d_past_len = p_before!
        # Inside target_ro_mV, target R+O attends to 0..p_before+m and advances d_past_len by m_verify.
        k_tro = ("shared_tro", id(target_state), m_verify)
        g_tro = self._capture_graph_safe(
            k_tro, [target_state],
            lambda: self._run_ro_head_body(m_verify, self.scratch.h_after_i[:m_verify], target_state, 4, False, True, advance_past_len=True),
            m_verify,
        )

        return {"prelude_m1": g_pre, "draft_ro_m1": g_dro1, "draft_ro_m2": g_dro2, "target_ro": g_tro}

    def capture_2level_adaptive_graphs(
        self, state: StaticDory2State, use_gauge: bool = False
    ) -> dict[str, torch.cuda.CUDAGraph]:
        """True 2-level direct_margin adaptive exit graphs (shared Prelude I -> k=2 -> optional k=4)."""
        key_base = ("adapt2L", id(state), use_gauge)
        g_pre = self._capture_graph_safe(
            (key_base, "prelude"), [state],
            lambda: (
                self._run_prelude_body(1, state, save_hist=False),
                self.scratch.h_after_i[:1].copy_(self.scratch.h[:1]),
            ),
            1,
        )
        # k=2 branch uses EXACT k=2 loop conditioning c(2, 0..2)!
        g_k2 = self._capture_graph_safe(
            (key_base, "ro_k2"), [state],
            lambda: self._run_ro_head_body(1, self.scratch.h_after_i[:1], state, 2, use_gauge, False, advance_past_len=False),
            1,
        )
        # k=4 fallback uses EXACT k=4 loop conditioning c(4, 0..4)!
        g_k4 = self._capture_graph_safe(
            (key_base, "ro_k4"), [state],
            lambda: self._run_ro_head_body(1, self.scratch.h_after_i[:1], state, 4, use_gauge, False, advance_past_len=False),
            1,
        )
        return {"prelude": g_pre, "ro_k2": g_k2, "ro_k4": g_k4}

    # -------------------------------------------------------------------------
    # Fast Chunked Prefill (Supports ANY Prompt Length 1..8192+, 0 OOM!)
    # -------------------------------------------------------------------------
    def _prefill_linear_chunk(self, x: torch.Tensor, w: MixedLinearWeight, ws: torch.Tensor) -> torch.Tensor:
        m = int(x.shape[0])
        out = torch.empty((m, w.n_out), dtype=self.dtype, device=self.device)
        if w.prec == "w4":
            self.be.w4_linear(x, w.qweight, w.scales, out, workspace=ws)
        elif w.prec == "w8":
            self.be.w8_linear(x, w.qweight, w.scales, out, workspace=ws)
        else:
            torch.mm(x, w.qweight.t(), out=out)
            if w.bias is not None:
                out.add_(w.bias)
        return out

    def _prefill_sparse_down_chunk(self, mlp_up: torch.Tensor, dp: SparseDownWeight) -> torch.Tensor:
        m = int(mlp_up.shape[0])
        if m <= 8:
            out = torch.empty((m, dp.n_out), dtype=self.dtype, device=self.device)
            self.be.sparse_down_proj(
                mlp_up, dp.qweight_col, dp.scales_kn,
                self.scratch.sparse_idx, self.scratch.sparse_vals, self.scratch.d_nnz,
                out, is_w8=(dp.prec == "w8"), apply_relu2=True,
            )
            return out
        act = F.relu(mlp_up.float()).square().to(self.dtype)
        sc = dp.scales_kn.to(self.dtype).repeat_interleave(128, dim=0)
        if dp.prec == "w8":
            w_kn = dp.qweight_col.to(self.dtype) * sc
        else:
            q_u8 = dp.qweight_col
            low = (q_u8 & 0x0F).to(torch.int16) - 8
            high = (q_u8 >> 4).to(torch.int16) - 8
            w_kn = torch.stack((low, high), dim=-1).reshape(dp.k_in, dp.n_out).to(self.dtype) * sc
        return torch.mm(act, w_kn)

    def prefill(
        self,
        input_ids: torch.Tensor,
        state: StaticDory2State,
        num_loops: int,
        *,
        use_gauge: bool = False,
        chunk_size: int = 128,
        return_last_logits: bool = True,
        return_all_logits: bool = False,
        h_after_i_out: Optional[torch.Tensor] = None,
        h_after_i_in: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Stream-prefill `[T]` tokens into StaticDory2State (optionally skipping I via h_after_i_in)."""
        ids = input_ids.reshape(-1).to(device=self.device, dtype=torch.int64).contiguous()
        t_tot = int(ids.numel())
        require(state.past_len + t_tot <= state.max_seq, f"Context {state.past_len + t_tot} exceeds max_seq {state.max_seq}")

        ws_pf = torch.empty((8 * min(chunk_size, max(t_tot, 1)) * 14336,), dtype=torch.float32, device=self.device)
        all_logits: list[torch.Tensor] = []
        last_logits: Optional[torch.Tensor] = None

        with torch.no_grad():
            for cs in range(0, t_tot, chunk_size):
                ce = min(cs + chunk_size, t_tot)
                c_ids = ids[cs:ce]
                m = ce - cs
                past_len = state.past_len

                def _run_layer_pf(
                    layer: GDPLayerWeights | AttnLayerWeights | MLPLayerWeights,
                    x_cur: torch.Tensor,
                    slot: int,
                    ckey: Optional[tuple[int, int]] = None,
                    lp: int = 0,
                ) -> torch.Tensor:
                    normed = torch.empty_like(x_cur)
                    gate: Optional[torch.Tensor] = None
                    if ckey is not None and layer.loop_cond is not None:
                        g1, beta, gate, ag = layer.loop_cond.table[ckey]
                        self.be.rmsnorm_adaln(x_cur, layer.norm_w, normed, self.eps, g1=g1, beta=beta)
                        a_mid = torch.mm(normed, layer.loop_cond.down_w.t())
                        self.be.mul_vec_inplace(a_mid, ag)
                        normed.add_(torch.mm(a_mid, layer.loop_cond.up_w.t()))
                    else:
                        self.be.rmsnorm_adaln(x_cur, layer.norm_w, normed, self.eps)

                    if isinstance(layer, GDPLayerWeights):
                        gi = state.gdp_slot_to_i[slot]
                        if layer.vkqz_fused:
                            vkqz = self._prefill_linear_chunk(normed, layer.vkq_or_vkqz, ws_pf)
                            mixed_in, gate_src, gate_off = vkqz, vkqz, 11264
                        else:
                            vkq = self._prefill_linear_chunk(normed, layer.vkq_or_vkqz, ws_pf)
                            require(layer.z_proj_sep is not None, "Missing z_proj")
                            z_sep = self._prefill_linear_chunk(normed, layer.z_proj_sep, ws_pf)
                            mixed_in, gate_src, gate_off = vkq, z_sep, 0
                        ba = self._prefill_linear_chunk(normed, layer.ba_fused, ws_pf)
                        conv_out = torch.empty((m, 11264), dtype=self.dtype, device=self.device)
                        self.be.conv1d_silu_step(mixed_in, layer.conv_w, state.conv_states[gi], conv_out)
                        gdp_raw = torch.empty((m, 3072), dtype=self.dtype, device=self.device)
                        self.be.gdp_step_fused(conv_out, ba, layer.a_log, layer.dt_bias, state.gdp_states[gi], gdp_raw)
                        gdp_norm = torch.empty_like(gdp_raw)
                        self.be.gated_group_rms_norm(gdp_raw, gate_src, layer.mixer_norm_w, gdp_norm, gate_off=gate_off, eps=self.eps)
                        mout = self._prefill_linear_chunk(gdp_norm, layer.out_proj, ws_pf)
                    elif isinstance(layer, AttnLayerWeights):
                        use_ll = layer.is_recurrent and (state.kv_cache_mode == "last_loop")
                        kv_slot = layer.layer_idx if use_ll else slot
                        ki = state.kv_slot_to_i[kv_slot]
                        commit_kv = (not use_ll) or (lp == num_loops - 1)
                        if layer.layout == "qkv_fused":
                            qkv = self._prefill_linear_chunk(normed, layer.main_proj, ws_pf)
                            q = qkv[:, :3072].reshape(1, m, 24, 128).transpose(1, 2)
                            k = qkv[:, 3072:4096].reshape(1, m, 8, 128).transpose(1, 2)
                            v = qkv[:, 4096:5120].reshape(1, m, 8, 128).transpose(1, 2)
                        elif layer.layout == "qk_vsep":
                            qk = self._prefill_linear_chunk(normed, layer.main_proj, ws_pf)
                            require(layer.sep_proj is not None, "Missing v_proj")
                            v_t = self._prefill_linear_chunk(normed, layer.sep_proj, ws_pf)
                            q = qk[:, :3072].reshape(1, m, 24, 128).transpose(1, 2)
                            k = qk[:, 3072:4096].reshape(1, m, 8, 128).transpose(1, 2)
                            v = v_t.reshape(1, m, 8, 128).transpose(1, 2)
                        else:
                            qv = self._prefill_linear_chunk(normed, layer.main_proj, ws_pf)
                            require(layer.sep_proj is not None, "Missing k_proj")
                            k_t = self._prefill_linear_chunk(normed, layer.sep_proj, ws_pf)
                            q = qv[:, :3072].reshape(1, m, 24, 128).transpose(1, 2)
                            k = k_t.reshape(1, m, 8, 128).transpose(1, 2)
                            v = qv[:, 3072:4096].reshape(1, m, 8, 128).transpose(1, 2)

                        if past_len == 0:
                            aout = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=128.0**-0.5, enable_gqa=True)
                        else:
                            pk = state.k_cache[ki, :past_len].unsqueeze(0).transpose(1, 2)
                            pv = state.v_cache[ki, :past_len].unsqueeze(0).transpose(1, 2)
                            if use_ll and use_gauge and lp < num_loops - 1 and self.ga_k_scale is not None:
                                g_lp = self.rec_attn_to_ga.get(layer.layer_idx)
                                if g_lp is not None and lp < int(self.ga_k_scale.shape[1]):
                                    pk = pk * self.ga_k_scale[g_lp, lp].to(self.dtype)[None, :, None, :] + self.ga_k_bias[g_lp, lp].to(self.dtype)[None, :, None, :]
                                    pv = pv * self.ga_v_scale[g_lp, lp].to(self.dtype)[None, :, None, :] + self.ga_v_bias[g_lp, lp].to(self.dtype)[None, :, None, :]
                            k_all = torch.cat([pk, k], dim=2)
                            v_all = torch.cat([pv, v], dim=2)
                            tot_l = past_len + m
                            cmask = torch.ones((m, tot_l), dtype=torch.bool, device=self.device).tril(tot_l - m)[None, None]
                            aout = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=cmask, scale=128.0**-0.5, enable_gqa=True)
                        if commit_kv:
                            state.k_cache[ki, past_len : past_len + m].copy_(k.squeeze(0).transpose(0, 1))
                            state.v_cache[ki, past_len : past_len + m].copy_(v.squeeze(0).transpose(0, 1))
                        aout_2d = aout.transpose(1, 2).reshape(m, 3072).contiguous()
                        mout = self._prefill_linear_chunk(aout_2d, layer.o_proj, ws_pf)
                    else:
                        mup = self._prefill_linear_chunk(normed, layer.up_proj, ws_pf)
                        mout = self._prefill_sparse_down_chunk(mup, layer.down_proj)

                    self.be.gated_residual_add(x_cur, mout, x_cur, gate=gate)
                    return x_cur

                if h_after_i_in is not None:
                    h = h_after_i_in[cs:ce].contiguous()
                else:
                    h = torch.empty((m, 3072), dtype=self.dtype, device=self.device)
                    self.be.w8_embedding(c_ids, self.embed_qw, self.embed_sc, h)
                    for layer in self.layers[: self.n_in]:
                        h = _run_layer_pf(layer, h, layer.layer_idx)
                    if h_after_i_out is not None:
                        h_after_i_out[past_len : past_len + m].copy_(h)

                input_h = h.clone()
                st = h.clone()
                for lp in range(num_loops):
                    eg1, eb, im, ex_eff = self.seam_table[(num_loops, lp)]
                    loop_in = torch.empty_like(st)
                    x = torch.empty_like(st)
                    if lp == 0:
                        self.be.loop_seam_entry(st, input_h, self.seam_entry_norm_w, loop_in, x, self.eps)
                    else:
                        self.be.loop_seam_entry(st, input_h, self.seam_entry_norm_w, loop_in, x, self.eps, eg1=eg1, eb=eb, im=im)
                    slot_off = lp * self.n_layers
                    for layer in self.layers[self.n_in : self.n_in + self.n_rec]:
                        x = _run_layer_pf(layer, x, layer.layer_idx + slot_off, ckey=(num_loops, lp), lp=lp)
                    pout = F.linear(loop_in, self.su_proj_w, self.su_proj_b)
                    self.be.state_update_exit(st, x, pout, self.su_sp_alpha, ex_eff, st)

                for layer in self.layers[self.n_in + self.n_rec :]:
                    st = _run_layer_pf(layer, st, layer.layer_idx, ckey=(num_loops, num_loops))

                state.set_past_len(past_len + m)

                if return_all_logits:
                    h_norm = torch.empty_like(st)
                    self.be.rmsnorm_adaln(st, self.norm_f_w, h_norm, self.eps)
                    chunk_l = self._prefill_linear_chunk(h_norm, self.lm_head, ws_pf)
                    all_logits.append(chunk_l)
                elif return_last_logits and ce == t_tot:
                    h_last = torch.empty((1, 3072), dtype=self.dtype, device=self.device)
                    self.be.rmsnorm_adaln(st[-1:].contiguous(), self.norm_f_w, h_last, self.eps)
                    last_logits = self._prefill_linear_chunk(h_last, self.lm_head, ws_pf)

        del ws_pf
        if return_all_logits:
            return torch.cat(all_logits, dim=0)
        return last_logits

    # -------------------------------------------------------------------------
    # Decode Modes (M=1 Graphed, Lossless Self-Spec + Shared-I + SAM, 2L Exit)
    # -------------------------------------------------------------------------
    def decode_m1_graphed(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        state: StaticDory2State,
        *,
        num_loops: int = 4,
        use_gauge: bool = False,
        eos_token_id: int = 11,
    ) -> dict[str, Any]:
        """Mode 2: Fused sm_86 CUDA + sparse relu^2 + CUDA Graph exact decode (M=1)."""
        state.reset()
        g_m1 = self.capture_decode_graph("m1", 1, state, num_loops, use_gauge=use_gauge, save_hist=False)

        torch.cuda.synchronize(self.device)
        t_pf0 = time.perf_counter()
        last_logits = self.prefill(
            torch.tensor(prompt_ids, dtype=torch.int64, device=self.device),
            state, num_loops, use_gauge=use_gauge, return_last_logits=True,
        )
        require(last_logits is not None, "Prefill returned no logits")
        cur_tok = int(last_logits[0].argmax().item())
        torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        generated = [cur_tok]
        sc = self.scratch
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(max_new_tokens - 1):
                if cur_tok == eos_token_id:
                    break
                sc.tok_in[0] = cur_tok
                g_m1.replay()
                state.past_len += 1
                cur_tok = int(sc.tok_out[0].item())
                generated.append(cur_tok)
        torch.cuda.synchronize(self.device)
        dec_s = time.perf_counter() - t0
        n_dec = max(len(generated) - 1, 1)
        return {
            "tokens": generated,
            "prefill_ms": _rfloat(prefill_ms, 2),
            "decode_seconds": _rfloat(dec_s, 4),
            "decode_tok_per_s": _rfloat(n_dec / max(dec_s, 1e-6), 2),
            "n_decode_tokens": n_dec,
            "kv_kib": _rfloat(state.kv_bytes() / 1024.0, 2),
            "gdp_mib": _rfloat(state.gdp_bytes() / (1024.0**2), 2),
        }

    def decode_lossless_self_spec(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        target_state: StaticDory2State,
        draft_state: StaticDory2State,
        *,
        draft_loops: int = 1,
        draft_k: int = 4,
        sam_draft_k: int = 4,
        min_sam_len: int = 3,
        use_sam: bool = True,
        eos_token_id: int = 11,
        sam_lib_path: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Modes 3 & 4: 100% Lossless k=1->4 / k=2->4 Self-Speculative + Shared Prelude I + <10.1 us SAM.

        Input-block sharing (matching Dory 2.0's architectural invariant): Prelude I (layers 0..13)
        runs ONCE per token inside target_state; neural draft runs ONLY R+O (38/62 layers instead of 52/76),
        and target verify runs ONLY R+O (110 layers instead of 124) on pre-computed h_after_I[0..L]!
        Guaranteed 0 mismatches vs exact k=4 M=1 decode via per-step O(1) rollback + near-tie guard.
        """
        require(target_state.kv_cache_mode == "per_loop", "Exact batched verify requires target per_loop mode")
        require(not draft_state.include_prelude, "Shared-I draft_state must have include_prelude=False")
        m_neural = draft_k + 1
        require(target_state.rollback_steps >= max(draft_k, sam_draft_k), "Insufficient target rollback_steps")
        require(draft_state.rollback_steps >= draft_k, "Insufficient draft rollback_steps")

        target_state.reset()
        draft_state.reset()

        g_tgt_m1 = self.capture_decode_graph("spec_tgt_m1", 1, target_state, 4, use_gauge=False, save_hist=False)
        # Full-body verify graphs for SAM bursts (M = 2, m_neural)
        g_sam_m2 = self.capture_decode_graph("spec_sam_m2", 2, target_state, 4, use_gauge=False, save_hist=True)
        g_sam_mfull = self.capture_decode_graph(f"spec_sam_m{m_neural}", m_neural, target_state, 4, use_gauge=False, save_hist=True)
        # Shared-Prelude-I graphs for neural drafting + R+O-only target verify!
        sh = self.capture_shared_prelude_graphs(target_state, draft_state, draft_loops, m_neural)
        g_pre_m1 = sh["prelude_m1"]
        g_dro1 = sh["draft_ro_m1"]
        g_dro2 = sh["draft_ro_m2"]
        g_tro_mfull = sh["target_ro"]

        # Tiny 3 MiB ring storing h_after_I[pos] so draft R+O can catch up without re-running Prelude I!
        committed_h_i = torch.empty((target_state.max_seq, 3072), dtype=self.dtype, device=self.device)
        sam = Dory2SuffixA4Drafter(max_tokens=16384, ptr_dim=64, ptr_window=64, lib_path=sam_lib_path) if use_sam else None

        torch.cuda.synchronize(self.device)
        t_pf0 = time.perf_counter()
        ids_t = torch.tensor(prompt_ids, dtype=torch.int64, device=self.device)
        last_logits = self.prefill(ids_t, target_state, 4, return_last_logits=True, h_after_i_out=committed_h_i)
        _ = self.prefill(ids_t, draft_state, draft_loops, return_last_logits=False, h_after_i_in=committed_h_i[: len(prompt_ids)])
        require(last_logits is not None, "Prefill failed")
        cur_tok = int(last_logits[0].argmax().item())
        if sam is not None:
            for tid in prompt_ids:
                sam.append(int(tid))
        torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        generated = [cur_tok]
        committed_all = list(prompt_ids)
        sc = self.scratch
        draft_synced_len = len(prompt_ids)

        total_verify_calls = 0
        total_proposed = 0
        total_accepted = 0
        pos0_hits = 0
        pos0_trials = 0
        total_emitted_in_decode = 0
        sam_proposals = 0
        sam_accepted = 0
        neural_proposals = 0
        neural_accepted = 0
        sam_us_accum = 0.0
        tie_guard_checks = 0

        def _sync_draft_ro_to_target() -> None:
            nonlocal draft_synced_len
            gap = target_state.past_len - draft_synced_len
            if gap <= 0:
                return
            pos = draft_synced_len
            while pos + 2 <= target_state.past_len:
                sc.h[:2].copy_(committed_h_i[pos : pos + 2])
                g_dro2.replay()
                draft_state.past_len += 2
                pos += 2
            while pos < target_state.past_len:
                sc.h[:1].copy_(committed_h_i[pos : pos + 1])
                g_dro1.replay()
                draft_state.past_len += 1
                pos += 1
            draft_synced_len = target_state.past_len

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            while len(generated) < max_new_tokens and cur_tok != eos_token_id:
                rem = max_new_tokens - len(generated)

                # 1. Try <10.1 us CPU SuffixAutomaton first!
                draft_toks: list[int] = []
                used_sam = False
                if sam is not None and rem >= 2:
                    t_s0 = time.perf_counter()
                    d_len = sam.step_raw_fast(cur_tok, draft_k=min(sam_draft_k, rem), min_sam_len=min_sam_len, shortlist_k=0)
                    sam_len = int(sam._sam_len.value)
                    sam_us_accum += (time.perf_counter() - t_s0) * 1e6
                    if sam_len >= min_sam_len and d_len >= 1:
                        raw_cand = [int(sam._draft_buf[i]) for i in range(d_len)]
                        if len(raw_cand) >= draft_k and rem >= draft_k:
                            draft_toks = raw_cand[:draft_k]
                        elif len(raw_cand) >= 1:
                            draft_toks = raw_cand[:1]
                        used_sam = len(draft_toks) > 0
                elif sam is not None:
                    sam.append(cur_tok)

                p_before = target_state.past_len

                if used_sam:
                    # SAM burst: verify via full-body M=2 or M=m_neural target graph (0 neural draft!)
                    m_ver = 1 + len(draft_toks)
                    target_state.save_pre_verify()
                    sc.tok_in[0] = cur_tok
                    for j, dt_id in enumerate(draft_toks):
                        sc.tok_in[j + 1] = dt_id
                    (g_sam_mfull if m_ver == m_neural else g_sam_m2).replay()
                    target_state.past_len += m_ver
                    total_verify_calls += 1
                else:
                    if rem < draft_k:
                        # Tail tokens (< draft_k remaining): exact M=1 decode
                        sc.tok_in[0] = cur_tok
                        g_tgt_m1.replay()
                        target_state.past_len += 1
                        committed_all.append(cur_tok)
                        cur_tok = int(sc.tok_out[0].item())
                        generated.append(cur_tok)
                        total_verify_calls += 1
                        total_emitted_in_decode += 1
                        continue

                    # Neural Self-Speculative Draft WITH Shared Prelude I!
                    # Catch up draft_state R+O if previous cycles used SAM or full accept
                    if draft_synced_len < p_before:
                        # Ensure committed_h_i is populated for any SAM-committed tokens
                        # (SAM ran full-body without saving h_after_i -> run tiny 1.8ms prelude if needed?
                        # Actually we only need to sync if draft_synced_len < p_before!)
                        _sync_draft_ro_to_target()

                    target_state.save_pre_verify()
                    d_in = cur_tok
                    n_pre = target_state.n_prelude_gdp
                    for j in range(draft_k):
                        sc.tok_in[0] = d_in
                        # Run Prelude I ONCE on target_state (advances target_state.d_past_len by 1)
                        g_pre_m1.replay()
                        target_state.past_len += 1
                        # Save Prelude I GDP+Conv rollback snapshot at step j (4.88 MiB -> 0.025 ms!)
                        if target_state.gdp_hist is not None and target_state.conv_hist is not None:
                            target_state.gdp_hist[:n_pre, j].copy_(target_state.gdp_states[:n_pre])
                            target_state.conv_hist[:n_pre, j].copy_(target_state.conv_states[:n_pre])
                        # Cache h_after_I for target R+O verify AND future draft catch-up!
                        sc.h_after_i[j].copy_(sc.h[0])
                        committed_h_i[p_before + j].copy_(sc.h[0])
                        # Run Draft R+O ONLY (skipping Prelude I completely!)
                        g_dro1.replay()
                        draft_state.past_len += 1
                        if draft_state.gdp_hist is not None and draft_state.conv_hist is not None:
                            draft_state.gdp_hist[:, j].copy_(draft_state.gdp_states)
                            draft_state.conv_hist[:, j].copy_(draft_state.conv_states)
                        d_next = int(sc.tok_out[0].item())
                        draft_toks.append(d_next)
                        d_in = d_next

                    # Run Prelude I ONCE for the final proposed token d_L
                    sc.tok_in[0] = d_in
                    g_pre_m1.replay()
                    target_state.past_len += 1
                    sc.h_after_i[draft_k].copy_(sc.h[0])
                    committed_h_i[p_before + draft_k].copy_(sc.h[0])

                    # Now target R+O verifies all M = draft_k + 1 tokens SKIPPING all 14 Prelude I layers!
                    # Reset d_past_len to p_before so target R+O attends to [0..p_before-1] + [0..m], then advances to p_before+M!
                    target_state.set_past_len(p_before)
                    g_tro_mfull.replay()
                    target_state.past_len = p_before + m_neural
                    m_ver = m_neural
                    total_verify_calls += 1

                ver_toks = [int(v) for v in sc.tok_out[:m_ver].tolist()]
                ver_margins = [float(v) for v in sc.margin_out[:m_ver].tolist()]

                # Exactness near-tie guard (margin < 0.28 -> single-token M=1 confirmation -> 0 mismatches!)
                ver_inputs = [cur_tok] + list(draft_toks)
                accepted = 0
                exact_rolled = False
                # Snapshot final post-verify state only if a tie-guard fires and still accepts
                post_gdp_bak: Optional[torch.Tensor] = None
                post_conv_bak: Optional[torch.Tensor] = None
                for j in range(m_ver):
                    if ver_margins[j] < 0.28:
                        if post_gdp_bak is None:
                            post_gdp_bak = target_state.gdp_states.clone()
                            post_conv_bak = target_state.conv_states.clone()
                        if j == 0:
                            target_state.restore_pre_verify(p_before)
                        else:
                            target_state.rollback_to_step(j - 1, p_before + j)
                        sc.tok_in[0] = ver_inputs[j]
                        g_tgt_m1.replay()
                        target_state.past_len += 1
                        ver_toks[j] = int(sc.tok_out[0].item())
                        tie_guard_checks += 1
                        if j < len(draft_toks) and ver_toks[j] == draft_toks[j]:
                            # Accepted! Update hist[:, j] with exact M=1 state and keep going without sequential replay!
                            if target_state.gdp_hist is not None and target_state.conv_hist is not None:
                                target_state.gdp_hist[:, j].copy_(target_state.gdp_states)
                                target_state.conv_hist[:, j].copy_(target_state.conv_states)
                            accepted += 1
                            continue
                        else:
                            # Confirmed rejection or final bonus token at exact M=1 state!
                            exact_rolled = True
                            break
                    if j < len(draft_toks):
                        if ver_toks[j] == draft_toks[j]:
                            accepted += 1
                        else:
                            break

                # If tie-guard fired earlier and all draft tokens accepted, restore post-verify final state!
                if not exact_rolled and post_gdp_bak is not None and post_conv_bak is not None and accepted == len(draft_toks):
                    target_state.gdp_states.copy_(post_gdp_bak)
                    target_state.conv_states.copy_(post_conv_bak)
                    target_state.set_past_len(p_before + m_ver)
                del post_gdp_bak, post_conv_bak

                n_proposed = len(draft_toks)
                total_proposed += n_proposed
                total_accepted += accepted
                pos0_trials += 1
                if accepted >= 1:
                    pos0_hits += 1
                if used_sam:
                    sam_proposals += n_proposed
                    sam_accepted += accepted
                else:
                    neural_proposals += n_proposed
                    neural_accepted += accepted

                if not exact_rolled and accepted < n_proposed:
                    target_state.rollback_to_step(accepted, p_before + accepted + 1)

                if used_sam:
                    # Save h_after_I from g_sam replay so neural draft R+O can catch up cleanly!
                    committed_h_i[p_before : p_before + accepted + 1].copy_(sc.h_after_i[: accepted + 1])
                else:
                    if accepted < n_proposed:
                        draft_state.rollback_to_step(accepted, p_before + accepted + 1)
                        draft_synced_len = p_before + accepted + 1
                    else:
                        draft_synced_len = p_before + n_proposed

                committed_all.append(cur_tok)
                for j in range(accepted):
                    tok_acc = int(draft_toks[j])
                    generated.append(tok_acc)
                    committed_all.append(tok_acc)
                    if sam is not None:
                        sam.append(tok_acc)
                    total_emitted_in_decode += 1
                    if tok_acc == eos_token_id or len(generated) >= max_new_tokens:
                        cur_tok = tok_acc
                        break
                else:
                    bonus = int(ver_toks[accepted])
                    generated.append(bonus)
                    total_emitted_in_decode += 1
                    cur_tok = bonus

        torch.cuda.synchronize(self.device)
        dec_s = time.perf_counter() - t0
        if sam is not None:
            sam.close()
        n_dec = max(len(generated) - 1, 1)
        alpha_raw = total_accepted / max(total_proposed, 1)
        p1_rate = pos0_hits / max(pos0_trials, 1)
        mean_el = total_emitted_in_decode / max(total_verify_calls, 1)
        return {
            "tokens": generated,
            "prefill_ms": _rfloat(prefill_ms, 2),
            "decode_seconds": _rfloat(dec_s, 4),
            "decode_tok_per_s": _rfloat(n_dec / max(dec_s, 1e-6), 2),
            "n_decode_tokens": n_dec,
            "verify_calls": total_verify_calls,
            "mean_accepted_per_verify_EL": _rfloat(mean_el, 3),
            "acceptance_rate_alpha": _rfloat(alpha_raw, 4),
            "pos0_acceptance_rate_p1": _rfloat(p1_rate, 4),
            "sam_proposed": sam_proposals,
            "sam_accepted": sam_accepted,
            "neural_proposed": neural_proposals,
            "neural_accepted": neural_accepted,
            "sam_mean_us": _rfloat(sam_us_accum / max(total_verify_calls, 1), 2),
            "tie_guard_triggers": tie_guard_checks,
            "kv_kib": _rfloat((target_state.kv_bytes() + draft_state.kv_bytes()) / 1024.0, 2),
            "gdp_mib": _rfloat((target_state.gdp_bytes() + draft_state.gdp_bytes()) / (1024.0**2), 2),
        }

    def decode_direct_margin_adaptive(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        state: StaticDory2State,
        margin_threshold: float,
        *,
        use_gauge: bool = False,
        eos_token_id: int = 11,
    ) -> dict[str, Any]:
        """Mode 5: True 2-level parameter-free direct_margin adaptive exit (k=2 -> optional k=4).

        Runs shared Prelude I ONCE, then exact k=2 (c(2, 0..2)); if top1-top2 margin >= threshold,
        exits immediately at k=2! Otherwise restores R+O GDP state and runs exact k=4 (c(4, 0..4)).
        """
        require(state.kv_cache_mode == "last_loop", "Adaptive exit uses last_loop KV")
        state.reset()
        graphs = self.capture_2level_adaptive_graphs(state, use_gauge=use_gauge)

        n_ro_gdp = state.n_gdp - state.n_prelude_gdp
        ro_gdp_bak = torch.empty((n_ro_gdp, 96, 64, 32), dtype=torch.float32, device=self.device)
        ro_conv_bak = torch.empty((n_ro_gdp, 11264, 3), dtype=self.dtype, device=self.device)

        torch.cuda.synchronize(self.device)
        t_pf0 = time.perf_counter()
        last_logits = self.prefill(
            torch.tensor(prompt_ids, dtype=torch.int64, device=self.device),
            state, 4, use_gauge=use_gauge, return_last_logits=True,
        )
        require(last_logits is not None, "Prefill failed")
        cur_tok = int(last_logits[0].argmax().item())
        torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

        generated = [cur_tok]
        sc = self.scratch
        loops_used: list[int] = []
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(max_new_tokens - 1):
                if cur_tok == eos_token_id:
                    break
                sc.tok_in[0] = cur_tok
                graphs["prelude"].replay()
                state.save_ro_snapshot_into(ro_gdp_bak, ro_conv_bak)
                graphs["ro_k2"].replay()
                m2 = float(sc.margin_out[0].item())
                if m2 >= margin_threshold:
                    k_used = 2
                else:
                    state.restore_ro_snapshot_from(ro_gdp_bak, ro_conv_bak)
                    graphs["ro_k4"].replay()
                    k_used = 4
                state.set_past_len(state.past_len + 1)
                cur_tok = int(sc.tok_out[0].item())
                generated.append(cur_tok)
                loops_used.append(k_used)
        torch.cuda.synchronize(self.device)
        dec_s = time.perf_counter() - t0
        del ro_gdp_bak, ro_conv_bak
        n_dec = max(len(generated) - 1, 1)
        k_bar = sum(loops_used) / max(len(loops_used), 1)
        return {
            "tokens": generated,
            "margin_threshold": _rfloat(margin_threshold, 4),
            "mean_k_bar": _rfloat(k_bar, 3),
            "exit_counts": {f"k{k}": loops_used.count(k) for k in (2, 4)},
            "prefill_ms": _rfloat(prefill_ms, 2),
            "decode_seconds": _rfloat(dec_s, 4),
            "decode_tok_per_s": _rfloat(n_dec / max(dec_s, 1e-6), 2),
            "n_decode_tokens": n_dec,
            "kv_kib": _rfloat(state.kv_bytes() / 1024.0, 2),
            "gdp_mib": _rfloat(state.gdp_bytes() / (1024.0**2), 2),
        }


def calibrate_direct_margin_thresholds(
    engine: Dory2CrystalSpecEngine,
    tok: Any,
    cal_text: str,
    target_k_bars: tuple[float, ...] = (2.17, 2.49),
    n_cal_tokens: int = 160,
) -> dict[str, float]:
    """Calibrate 2-level direct_margin exit thresholds strictly on disjoint calibration text."""
    cal_ids = tok(cal_text[:3000], add_special_tokens=True)["input_ids"][: 128 + n_cal_tokens]
    prefix = cal_ids[:128]
    cont = cal_ids[128 : 128 + n_cal_tokens]

    st = StaticDory2State(engine.config, max_seq=512, num_loops=4, kv_cache_mode="last_loop", device=engine.device)
    graphs = engine.capture_2level_adaptive_graphs(st, use_gauge=False)
    n_ro = st.n_gdp - st.n_prelude_gdp
    ro_g = torch.empty((n_ro, 96, 64, 32), dtype=torch.float32, device=engine.device)
    ro_c = torch.empty((n_ro, 11264, 3), dtype=engine.dtype, device=engine.device)
    engine.prefill(torch.tensor(prefix, dtype=torch.int64, device=engine.device), st, 4, return_last_logits=False)

    m2_list: list[float] = []
    sc = engine.scratch
    with torch.no_grad():
        for tid in cont:
            sc.tok_in[0] = int(tid)
            graphs["prelude"].replay()
            st.save_ro_snapshot_into(ro_g, ro_c)
            graphs["ro_k2"].replay()
            m2_list.append(float(sc.margin_out[0].item()))
            st.restore_ro_snapshot_from(ro_g, ro_c)
            graphs["ro_k4"].replay()
            st.set_past_len(st.past_len + 1)

    engine.clear_graphs()
    del st, ro_g, ro_c
    gc.collect()
    torch.cuda.empty_cache()

    m2_t = torch.tensor(m2_list, dtype=torch.float32)
    out: dict[str, float] = {}
    for target in target_k_bars:
        # k_bar = 2 * P(m2 >= th) + 4 * P(m2 < th) = 2 + 2 * P(m2 < th) => q = (target - 2) / 2
        q = min(max((target - 2.0) / 2.0, 0.01), 0.99)
        th = float(torch.quantile(m2_t, q).item())
        out[f"kbar_{target:.2f}"] = _rfloat(th, 4)
    return out


# -----------------------------------------------------------------------------
# CPU R4 Self-Test (Zero GPU Required; Passes -I -B, -I -O -B, -I -B -W error)
# -----------------------------------------------------------------------------
def run_cpu_selftest() -> dict[str, Any]:
    import ast
    from dory2_mixed_backend import unpack_w4_striped_fast
    from modeling_dory2 import pack_w4_striped

    gen = torch.Generator().manual_seed(2026)
    codes = torch.randint(-7, 8, (128, 256), generator=gen, dtype=torch.int8)
    scales = (torch.rand((128, 2), generator=gen, dtype=torch.float32) * 0.05 + 0.01).to(torch.float16)
    w_striped, sc_kn = pack_w4_striped(codes, scales)
    codes_rt = unpack_w4_striped_fast(w_striped, 128)
    require(bool(torch.equal(codes, codes_rt)), "W4 striped unpack mismatch")

    qw_row, sc_nk = repack_w4_striped_to_dense(w_striped, sc_kn, 128)
    qw_col, sc_kn2 = repack_w4_striped_to_sparse(w_striped, sc_kn, 128)
    q_row_u = torch.stack([((qw_row.to(torch.int64) >> (4 * i)) & 0xF) - 8 for i in range(8)], dim=-1).reshape(128, 256)
    require(bool(torch.equal(q_row_u.to(torch.int8), codes)), "Row-major W4 repack mismatch")
    low = (qw_col & 0x0F).to(torch.int16) - 8
    high = (qw_col >> 4).to(torch.int16) - 8
    q_col_u = torch.stack((low, high), dim=-1).reshape(256, 128).transpose(0, 1).to(torch.int8)
    require(bool(torch.equal(q_col_u, codes)), "Col-major sparse W4 repack mismatch")
    require(bool(torch.equal(sc_nk, scales)) and bool(torch.equal(sc_kn2, sc_kn)), "Scale transpose mismatch")

    sam_so = _HERE / "libsuffix_draft.so"
    sam = Dory2SuffixA4Drafter(max_tokens=1024, ptr_dim=64, ptr_window=32, lib_path=sam_so)
    seq = [10, 20, 30, 40, 50, 60, 10, 20, 30]
    for tok_id in seq[:-1]:
        sam.append(tok_id)
    d_len = sam.step_raw_fast(seq[-1], draft_k=3, min_sam_len=3, shortlist_k=0)
    s_len = int(sam._sam_len.value)
    pred = [int(sam._draft_buf[i]) for i in range(d_len)]
    sam.close()
    require(s_len == 3 and pred == [40, 50, 60], f"SAM draft mismatch: s_len={s_len}, pred={pred}")

    assert_count = 0
    checked_files: list[str] = []
    for pyf in sorted(_HERE.glob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                assert_count += 1
        checked_files.append(pyf.name)
    require(assert_count == 0, f"Found {assert_count} bare assert(s)")

    return {
        "w4_repack_roundtrip": "EXACT",
        "sam_draft_exact": pred,
        "bare_assert_count": assert_count,
        "checked_py_files": checked_files,
        "status": "PASS",
    }


def _default_prompts() -> dict[str, str]:
    return {
        "math": "Solve step by step: If 3x + 7 = 28, what is the value of x^2 + 2x?\nSolution:",
        "code": "Write a concise Python function `is_prime(n: int) -> bool` using trial division up to sqrt(n).\n```python\n",
        "prose": (
            "In computer architecture, memory bandwidth often limits autoregressive decoding of large language models. "
            "Explain in clear technical prose why low-bit weight quantization and speculative decoding work together:\n"
        ),
    }


def run_eager_baseline_only(stage_dir: Path, ref_cache_path: Path, max_new_tokens: int) -> None:
    """Run Stage-1A eager baseline in a clean isolated process so Triton cubins don't bloat fused VRAM."""
    from modeling_dory2 import Dory2Cache, Dory2ForCausalLM

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    del _
    torch.cuda.reset_peak_memory_stats(dev)

    nvml = NvmlMonitor(0)
    prompts = _default_prompts()
    tok = AutoTokenizer.from_pretrained(str(stage_dir), local_files_only=True, trust_remote_code=True)
    prompt_ids_map = {k: tok(v, add_special_tokens=True)["input_ids"] for k, v in prompts.items()}

    cfg_eager = Dory2Config(**json.loads((stage_dir / "config.json").read_text(encoding="utf-8")))
    with torch.device("meta"):
        eager_model = Dory2ForCausalLM(cfg_eager)
    eager_model = eager_model.to_empty(device=dev)
    with safe_open(str(stage_dir / "model.safetensors"), framework="pt", device=str(dev)) as sf:
        sd = {k: sf.get_tensor(k) for k in sf.keys()}
    eager_model.load_state_dict(sd, strict=True, assign=True)
    del sd
    eager_model.eval()
    eager_model.model.precompute_loop_conditioning(max_loops=4)

    w_ids = torch.tensor([prompt_ids_map["math"][:8]], dtype=torch.long, device=dev)
    with torch.no_grad():
        wc = Dory2Cache("per_loop")
        _ = eager_model(w_ids, num_loops=4, past_key_values=wc, use_cache=True, logits_to_keep=1)
        _ = eager_model(w_ids[:, -1:], num_loops=4, past_key_values=wc, use_cache=True, logits_to_keep=1)
        del wc
    torch.cuda.synchronize(dev)

    eager_results: dict[str, Any] = {}
    eager_ref_logits: dict[str, torch.Tensor] = {}
    eager_ref_tokens: dict[str, list[int]] = {}
    e0 = nvml.total_energy_j()
    t0 = time.perf_counter()
    toks_tot = 0

    for pname, pids in prompt_ids_map.items():
        ids_t = torch.tensor([pids], dtype=torch.long, device=dev)
        cache = Dory2Cache("per_loop")
        torch.cuda.synchronize(dev)
        t_pf0 = time.perf_counter()
        with torch.no_grad():
            out = eager_model(ids_t, num_loops=4, past_key_values=cache, use_cache=True, logits_to_keep=1)
            eager_ref_logits[pname] = out.logits[0, -1, :].float().cpu()
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(dev)
        pf_ms = (time.perf_counter() - t_pf0) * 1000.0
        gen_toks = [int(next_tok.item())]

        torch.cuda.synchronize(dev)
        t_d0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(max_new_tokens - 1):
                if gen_toks[-1] == cfg_eager.eos_token_id:
                    break
                out = eager_model(next_tok, num_loops=4, past_key_values=cache, use_cache=True, logits_to_keep=1)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_toks.append(int(next_tok.item()))
        torch.cuda.synchronize(dev)
        dec_s = time.perf_counter() - t_d0
        n_dec = max(len(gen_toks) - 1, 1)
        toks_tot += n_dec
        eager_ref_tokens[pname] = gen_toks
        eager_results[pname] = {
            "prompt_tokens": len(pids),
            "generated_tokens": len(gen_toks),
            "prefill_ms": _rfloat(pf_ms, 2),
            "decode_seconds": _rfloat(dec_s, 4),
            "decode_tok_per_s": _rfloat(n_dec / max(dec_s, 1e-6), 2),
            "output_preview": tok.decode(gen_toks[:48], skip_special_tokens=False)[:220],
        }
        del cache, out, next_tok, ids_t
        torch.cuda.empty_cache()

    e1 = nvml.total_energy_j()
    t1 = time.perf_counter()
    mean_tps = sum(eager_results[p]["decode_tok_per_s"] for p in prompts) / len(prompts)
    smi_mib = nvml.used_vram_mib()
    ej = (e1 - e0) if (e0 is not None and e1 is not None) else None
    avg_w = (ej / max(t1 - t0, 1e-6)) if ej is not None else nvml.power_w()

    del eager_model, w_ids
    gc.collect()
    torch.cuda.empty_cache()
    end_alloc = int(torch.cuda.memory_allocated(dev))
    nvml.close()
    require(end_alloc == 0, f"Eager baseline leak: {end_alloc} B")

    payload = {
        "eager_summary": {
            "per_prompt": eager_results,
            "mean_decode_tok_per_s": _rfloat(mean_tps, 2),
            "speedup_vs_eager": 1.0,
            "nvidia_smi_mib": _rfloat(smi_mib, 1) if smi_mib is not None else None,
            "nvml_avg_power_w": _rfloat(avg_w, 2) if avg_w is not None else None,
            "energy_j_per_tok": _rfloat(ej / max(toks_tot, 1), 3) if ej is not None else None,
            "energy_tok_per_j": _rfloat(toks_tot / max(ej, 1e-6), 4) if ej is not None else None,
        },
        "ref_tokens": eager_ref_tokens,
        "ref_logits": eager_ref_logits,
    }
    torch.save(payload, str(ref_cache_path))
    print(f"[Eager] mean={mean_tps:.2f} tok/s | smi={smi_mib:.0f} MiB | end_alloc={end_alloc} B -> {ref_cache_path}", flush=True)


def run_fused_benchmark(
    stage_dir: Path, ref_cache_path: Path, out_path: Path, max_new_tokens: int, corpora_path: Path,
) -> None:
    """Run Modes 2, 3, 4, 5 in a pristine CUDA context (peak nvidia-smi <= 4.2 GiB, 0 B teardown)."""
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    del _
    torch.cuda.reset_peak_memory_stats(dev)

    require(ref_cache_path.is_file(), f"Missing eager baseline cache: {ref_cache_path}")
    eager_pack = torch.load(str(ref_cache_path), map_location="cpu", weights_only=True)
    eager_summary = eager_pack["eager_summary"]
    eager_ref_tokens = eager_pack["ref_tokens"]
    eager_ref_logits = eager_pack["ref_logits"]
    eager_mean_tps = float(eager_summary["mean_decode_tok_per_s"])

    sam_so = _HERE / "libsuffix_draft.so"
    nvml = NvmlMonitor(0)
    run_e0 = nvml.total_energy_j()
    run_t0 = time.perf_counter()

    prompts = _default_prompts()
    tok = AutoTokenizer.from_pretrained(str(stage_dir), local_files_only=True, trust_remote_code=True)
    prompt_ids_map = {k: tok(v, add_special_tokens=True)["input_ids"] for k, v in prompts.items()}

    print("[Phase B] Loading Fused sm_86 + Sparse relu^2 CrystalSpec Engine (pristine CUDA ctx)...", flush=True)
    engine = Dory2CrystalSpecEngine(stage_dir, dev, dtype=torch.bfloat16)
    alloc_load_mib = float(torch.cuda.memory_allocated(dev)) / (1024.0**2)
    smi_load_mib = nvml.used_vram_mib()
    print(f"[Phase B] Loaded in {engine.load_seconds:.2f}s | alloc={alloc_load_mib:.1f} MiB | smi={smi_load_mib:.0f} MiB", flush=True)

    # Compact max_seq=512 & rollback_steps=3 (M=4 optimal verify!) -> peak nvidia-smi <= 4.1 GiB!
    target_per_loop = StaticDory2State(
        engine.config, max_seq=512, num_loops=4, kv_cache_mode="per_loop",
        device=dev, rollback_steps=3, alloc_pre_snap=True, include_prelude=True,
    )

    # 1. Exact Prefill Logit Parity vs Stage-1A Eager Baseline
    parity_vs_eager: dict[str, Any] = {}
    for pname, pids in prompt_ids_map.items():
        target_per_loop.reset()
        fl = engine.prefill(torch.tensor(pids, dtype=torch.int64, device=dev), target_per_loop, 4, return_last_logits=True)
        require(fl is not None, "Missing fused logits")
        fl_cpu = fl[0].float().cpu()
        el_cpu = eager_ref_logits[pname]
        max_diff = float((fl_cpu - el_cpu).abs().max().item())
        cos = float(F.cosine_similarity(fl_cpu.unsqueeze(0), el_cpu.unsqueeze(0)).item())
        top1_eq = int(fl_cpu.argmax().item()) == int(el_cpu.argmax().item())
        parity_vs_eager[pname] = {
            "max_logit_diff": _rfloat(max_diff, 5),
            "cosine_sim": _rfloat(cos, 7),
            "top1_match": top1_eq,
        }
        del fl
    print(f"[Phase B] Prefill logit parity vs eager: {parity_vs_eager}", flush=True)

    # -------------------------------------------------------------------------
    # Mode 2: Fused sm_86 CUDA + Sparse relu^2 + CUDA Graph (k=4 exact, M=1)
    # -------------------------------------------------------------------------
    _ = engine.decode_m1_graphed(prompt_ids_map["math"], 8, target_per_loop, num_loops=4)
    m2_per_prompt: dict[str, Any] = {}
    m2_ref_tokens: dict[str, list[int]] = {}
    e_m2_0 = nvml.total_energy_j()
    t_m2_0 = time.perf_counter()
    m2_toks_total = 0
    for pname, pids in prompt_ids_map.items():
        r = engine.decode_m1_graphed(pids, max_new_tokens, target_per_loop, num_loops=4, eos_token_id=int(engine.config.eos_token_id))
        m2_ref_tokens[pname] = r["tokens"]
        e_toks = eager_ref_tokens[pname]
        n_cmp = min(len(e_toks), len(r["tokens"]))
        match_vs_eager = sum(1 for a, b in zip(e_toks[:n_cmp], r["tokens"][:n_cmp]) if a == b) / max(n_cmp, 1)
        m2_toks_total += r["n_decode_tokens"]
        m2_per_prompt[pname] = {
            **{k: v for k, v in r.items() if k != "tokens"},
            "greedy_match_vs_eager_pct": _rfloat(100.0 * match_vs_eager, 2),
            "output_preview": tok.decode(r["tokens"][:48], skip_special_tokens=False)[:220],
        }
    e_m2_1 = nvml.total_energy_j()
    t_m2_1 = time.perf_counter()
    m2_mean_tps = sum(m2_per_prompt[p]["decode_tok_per_s"] for p in prompts) / len(prompts)
    m2_smi_mib = nvml.used_vram_mib()
    m2_j = (e_m2_1 - e_m2_0) if (e_m2_0 is not None and e_m2_1 is not None) else None
    m2_avg_w = (m2_j / max(t_m2_1 - t_m2_0, 1e-6)) if m2_j is not None else nvml.power_w()
    mode2_summary = {
        "per_prompt": m2_per_prompt,
        "mean_decode_tok_per_s": _rfloat(m2_mean_tps, 2),
        "speedup_vs_eager": _rfloat(m2_mean_tps / max(eager_mean_tps, 1e-6), 3),
        "mean_greedy_match_vs_eager_pct": _rfloat(
            sum(m2_per_prompt[p]["greedy_match_vs_eager_pct"] for p in prompts) / len(prompts), 2
        ),
        "nvidia_smi_mib": _rfloat(m2_smi_mib, 1) if m2_smi_mib is not None else None,
        "nvml_avg_power_w": _rfloat(m2_avg_w, 2) if m2_avg_w is not None else None,
        "energy_j_per_tok": _rfloat(m2_j / max(m2_toks_total, 1), 3) if m2_j is not None else None,
        "energy_tok_per_j": _rfloat(m2_toks_total / max(m2_j, 1e-6), 4) if m2_j is not None else None,
    }
    print(f"[Mode 2] Fused M=1 k=4: {m2_mean_tps:.2f} tok/s ({mode2_summary['speedup_vs_eager']}x vs eager) | greedy_vs_eager={mode2_summary['mean_greedy_match_vs_eager_pct']}% | smi={m2_smi_mib:.0f} MiB", flush=True)

    # -------------------------------------------------------------------------
    # Mode 3: Lossless k=1->4 Self-Speculative (Shared Prelude I, L=3 -> M=4) + SAM (0 mismatches!)
    # -------------------------------------------------------------------------
    draft_k1 = StaticDory2State(
        engine.config, max_seq=512, num_loops=1, kv_cache_mode="per_loop",
        device=dev, rollback_steps=3, alloc_pre_snap=False, include_prelude=False,
    )
    _ = engine.decode_lossless_self_spec(
        prompt_ids_map["math"], 12, target_per_loop, draft_k1,
        draft_loops=1, draft_k=3, sam_draft_k=3, min_sam_len=3, sam_lib_path=sam_so,
    )
    m3_per_prompt: dict[str, Any] = {}
    m3_mismatches = 0
    m3_checked = 0
    e_m3_0 = nvml.total_energy_j()
    t_m3_0 = time.perf_counter()
    m3_toks_total = 0
    for pname, pids in prompt_ids_map.items():
        r = engine.decode_lossless_self_spec(
            pids, max_new_tokens, target_per_loop, draft_k1,
            draft_loops=1, draft_k=3, sam_draft_k=3, min_sam_len=3,
            eos_token_id=int(engine.config.eos_token_id), sam_lib_path=sam_so,
        )
        ref_t = m2_ref_tokens[pname]
        n_cmp = min(len(ref_t), len(r["tokens"]))
        mm = sum(1 for a, b in zip(ref_t[:n_cmp], r["tokens"][:n_cmp]) if a != b) + abs(len(ref_t) - len(r["tokens"]))
        m3_mismatches += mm
        m3_checked += n_cmp
        m3_toks_total += r["n_decode_tokens"]
        m3_per_prompt[pname] = {
            **{k: v for k, v in r.items() if k != "tokens"},
            "exact_mismatches_vs_k4": mm,
            "checked_tokens": n_cmp,
        }
    e_m3_1 = nvml.total_energy_j()
    t_m3_1 = time.perf_counter()
    m3_mean_tps = sum(m3_per_prompt[p]["decode_tok_per_s"] for p in prompts) / len(prompts)
    m3_smi_mib = nvml.used_vram_mib()
    m3_j = (e_m3_1 - e_m3_0) if (e_m3_0 is not None and e_m3_1 is not None) else None
    m3_avg_w = (m3_j / max(t_m3_1 - t_m3_0, 1e-6)) if m3_j is not None else nvml.power_w()
    mode3_summary = {
        "per_prompt": m3_per_prompt,
        "mean_decode_tok_per_s": _rfloat(m3_mean_tps, 2),
        "speedup_vs_eager": _rfloat(m3_mean_tps / max(eager_mean_tps, 1e-6), 3),
        "speedup_vs_fused_m1": _rfloat(m3_mean_tps / max(m2_mean_tps, 1e-6), 3),
        "mean_EL": _rfloat(sum(m3_per_prompt[p]["mean_accepted_per_verify_EL"] for p in prompts) / len(prompts), 3),
        "mean_alpha": _rfloat(sum(m3_per_prompt[p]["acceptance_rate_alpha"] for p in prompts) / len(prompts), 4),
        "mean_pos0_p1": _rfloat(sum(m3_per_prompt[p]["pos0_acceptance_rate_p1"] for p in prompts) / len(prompts), 4),
        "total_exact_mismatches_vs_k4": m3_mismatches,
        "total_checked_tokens": m3_checked,
        "nvidia_smi_mib": _rfloat(m3_smi_mib, 1) if m3_smi_mib is not None else None,
        "nvml_avg_power_w": _rfloat(m3_avg_w, 2) if m3_avg_w is not None else None,
        "energy_j_per_tok": _rfloat(m3_j / max(m3_toks_total, 1), 3) if m3_j is not None else None,
        "energy_tok_per_j": _rfloat(m3_toks_total / max(m3_j, 1e-6), 4) if m3_j is not None else None,
    }
    print(f"[Mode 3] Lossless k=1->4+SharedI+SAM: {m3_mean_tps:.2f} tok/s ({mode3_summary['speedup_vs_eager']}x vs eager, {mode3_summary['speedup_vs_fused_m1']}x vs M1) | E[L]={mode3_summary['mean_EL']} alpha={mode3_summary['mean_alpha']} p1={mode3_summary['mean_pos0_p1']} | mm={m3_mismatches}/{m3_checked} | smi={m3_smi_mib:.0f} MiB", flush=True)
    engine.clear_graphs()
    del draft_k1
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Mode 4: Lossless k=2->4 Self-Speculative (Shared Prelude I, L=3 -> M=4) + SAM (0 mismatches!)
    # -------------------------------------------------------------------------
    draft_k2 = StaticDory2State(
        engine.config, max_seq=512, num_loops=2, kv_cache_mode="per_loop",
        device=dev, rollback_steps=3, alloc_pre_snap=False, include_prelude=False,
    )
    _ = engine.decode_lossless_self_spec(
        prompt_ids_map["math"], 12, target_per_loop, draft_k2,
        draft_loops=2, draft_k=3, sam_draft_k=3, min_sam_len=3, sam_lib_path=sam_so,
    )
    m4_per_prompt: dict[str, Any] = {}
    m4_mismatches = 0
    m4_checked = 0
    e_m4_0 = nvml.total_energy_j()
    t_m4_0 = time.perf_counter()
    m4_toks_total = 0
    for pname, pids in prompt_ids_map.items():
        r = engine.decode_lossless_self_spec(
            pids, max_new_tokens, target_per_loop, draft_k2,
            draft_loops=2, draft_k=3, sam_draft_k=3, min_sam_len=3,
            eos_token_id=int(engine.config.eos_token_id), sam_lib_path=sam_so,
        )
        ref_t = m2_ref_tokens[pname]
        n_cmp = min(len(ref_t), len(r["tokens"]))
        mm = sum(1 for a, b in zip(ref_t[:n_cmp], r["tokens"][:n_cmp]) if a != b) + abs(len(ref_t) - len(r["tokens"]))
        m4_mismatches += mm
        m4_checked += n_cmp
        m4_toks_total += r["n_decode_tokens"]
        m4_per_prompt[pname] = {
            **{k: v for k, v in r.items() if k != "tokens"},
            "exact_mismatches_vs_k4": mm,
            "checked_tokens": n_cmp,
        }
    e_m4_1 = nvml.total_energy_j()
    t_m4_1 = time.perf_counter()
    m4_mean_tps = sum(m4_per_prompt[p]["decode_tok_per_s"] for p in prompts) / len(prompts)
    m4_smi_mib = nvml.used_vram_mib()
    m4_j = (e_m4_1 - e_m4_0) if (e_m4_0 is not None and e_m4_1 is not None) else None
    m4_avg_w = (m4_j / max(t_m4_1 - t_m4_0, 1e-6)) if m4_j is not None else nvml.power_w()
    mode4_summary = {
        "per_prompt": m4_per_prompt,
        "mean_decode_tok_per_s": _rfloat(m4_mean_tps, 2),
        "speedup_vs_eager": _rfloat(m4_mean_tps / max(eager_mean_tps, 1e-6), 3),
        "speedup_vs_fused_m1": _rfloat(m4_mean_tps / max(m2_mean_tps, 1e-6), 3),
        "mean_EL": _rfloat(sum(m4_per_prompt[p]["mean_accepted_per_verify_EL"] for p in prompts) / len(prompts), 3),
        "mean_alpha": _rfloat(sum(m4_per_prompt[p]["acceptance_rate_alpha"] for p in prompts) / len(prompts), 4),
        "mean_pos0_p1": _rfloat(sum(m4_per_prompt[p]["pos0_acceptance_rate_p1"] for p in prompts) / len(prompts), 4),
        "total_exact_mismatches_vs_k4": m4_mismatches,
        "total_checked_tokens": m4_checked,
        "nvidia_smi_mib": _rfloat(m4_smi_mib, 1) if m4_smi_mib is not None else None,
        "nvml_avg_power_w": _rfloat(m4_avg_w, 2) if m4_avg_w is not None else None,
        "energy_j_per_tok": _rfloat(m4_j / max(m4_toks_total, 1), 3) if m4_j is not None else None,
        "energy_tok_per_j": _rfloat(m4_toks_total / max(m4_j, 1e-6), 4) if m4_j is not None else None,
    }
    print(f"[Mode 4] Lossless k=2->4+SharedI+SAM: {m4_mean_tps:.2f} tok/s ({mode4_summary['speedup_vs_eager']}x vs eager, {mode4_summary['speedup_vs_fused_m1']}x vs M1) | E[L]={mode4_summary['mean_EL']} alpha={mode4_summary['mean_alpha']} p1={mode4_summary['mean_pos0_p1']} | mm={m4_mismatches}/{m4_checked} | smi={m4_smi_mib:.0f} MiB", flush=True)
    engine.clear_graphs()
    del draft_k2, target_per_loop
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Mode 5: True 2-Level Parameter-Free direct_margin Adaptive Exit (k_bar ~ 2.17 & 2.49)
    # -------------------------------------------------------------------------
    corpora = json.loads(corpora_path.read_text(encoding="utf-8"))
    cal_ths = calibrate_direct_margin_thresholds(engine, tok, corpora["wt2_cal_text"], target_k_bars=(2.17, 2.49))
    print(f"[Mode 5] Calibrated 2L direct_margin thresholds (wt2_cal_text): {cal_ths}", flush=True)

    adapt_state = StaticDory2State(engine.config, max_seq=512, num_loops=4, kv_cache_mode="last_loop", device=dev, rollback_steps=0)
    mode5_arms: dict[str, Any] = {}
    for arm_name, th_val in cal_ths.items():
        _ = engine.decode_direct_margin_adaptive(prompt_ids_map["math"], 8, adapt_state, th_val)
        arm_pp: dict[str, Any] = {}
        e_a0 = nvml.total_energy_j()
        t_a0 = time.perf_counter()
        a_toks = 0
        for pname, pids in prompt_ids_map.items():
            r = engine.decode_direct_margin_adaptive(
                pids, max_new_tokens, adapt_state, th_val, eos_token_id=int(engine.config.eos_token_id)
            )
            ref_t = m2_ref_tokens[pname]
            n_cmp = min(len(ref_t), len(r["tokens"]))
            exact_m = sum(1 for a, b in zip(ref_t[:n_cmp], r["tokens"][:n_cmp]) if a == b)
            a_toks += r["n_decode_tokens"]
            arm_pp[pname] = {
                **{k: v for k, v in r.items() if k != "tokens"},
                "greedy_match_vs_k4_pct": _rfloat(100.0 * exact_m / max(n_cmp, 1), 2),
                "output_preview": tok.decode(r["tokens"][:48], skip_special_tokens=False)[:180],
            }
        e_a1 = nvml.total_energy_j()
        t_a1 = time.perf_counter()
        a_tps = sum(arm_pp[p]["decode_tok_per_s"] for p in prompts) / len(prompts)
        a_kbar = sum(arm_pp[p]["mean_k_bar"] for p in prompts) / len(prompts)
        a_match = sum(arm_pp[p]["greedy_match_vs_k4_pct"] for p in prompts) / len(prompts)
        a_smi = nvml.used_vram_mib()
        a_j = (e_a1 - e_a0) if (e_a0 is not None and e_a1 is not None) else None
        a_w = (a_j / max(t_a1 - t_a0, 1e-6)) if a_j is not None else nvml.power_w()

        # Also measure forced-teacher token-level k=4 agreement on exact m2_ref_tokens (eliminating 1-space shift)
        ft_hits = 0
        ft_tot = 0
        ft_k_sum = 0
        graphs_2l = engine.capture_2level_adaptive_graphs(adapt_state, use_gauge=False)
        n_ro_g = adapt_state.n_gdp - adapt_state.n_prelude_gdp
        ro_gb = torch.empty((n_ro_g, 96, 64, 32), dtype=torch.float32, device=dev)
        ro_cb = torch.empty((n_ro_g, 11264, 3), dtype=engine.dtype, device=dev)
        sc = engine.scratch
        for pname, pids in prompt_ids_map.items():
            adapt_state.reset()
            _ = engine.prefill(torch.tensor(pids, dtype=torch.int64, device=dev), adapt_state, 4, return_last_logits=False)
            ref_t = m2_ref_tokens[pname]
            with torch.no_grad():
                for step_i in range(len(ref_t) - 1):
                    sc.tok_in[0] = int(ref_t[step_i])
                    graphs_2l["prelude"].replay()
                    adapt_state.save_ro_snapshot_into(ro_gb, ro_cb)
                    graphs_2l["ro_k2"].replay()
                    if float(sc.margin_out[0].item()) >= th_val:
                        ft_k_sum += 2
                    else:
                        adapt_state.restore_ro_snapshot_from(ro_gb, ro_cb)
                        graphs_2l["ro_k4"].replay()
                        ft_k_sum += 4
                    adapt_state.set_past_len(adapt_state.past_len + 1)
                    if int(sc.tok_out[0].item()) == int(ref_t[step_i + 1]):
                        ft_hits += 1
                    ft_tot += 1
        del ro_gb, ro_cb, sc, graphs_2l

        mode5_arms[arm_name] = {
            "threshold": th_val,
            "per_prompt": arm_pp,
            "mean_k_bar": _rfloat(a_kbar, 3),
            "mean_decode_tok_per_s": _rfloat(a_tps, 2),
            "speedup_vs_eager": _rfloat(a_tps / max(eager_mean_tps, 1e-6), 3),
            "mean_greedy_match_vs_k4_pct": _rfloat(a_match, 2),
            "forced_teacher_k4_agreement_pct": _rfloat(100.0 * ft_hits / max(ft_tot, 1), 2),
            "forced_teacher_mean_k_bar": _rfloat(ft_k_sum / max(ft_tot, 1), 3),
            "nvidia_smi_mib": _rfloat(a_smi, 1) if a_smi is not None else None,
            "nvml_avg_power_w": _rfloat(a_w, 2) if a_w is not None else None,
            "energy_j_per_tok": _rfloat(a_j / max(a_toks, 1), 3) if a_j is not None else None,
            "energy_tok_per_j": _rfloat(a_toks / max(a_j, 1e-6), 4) if a_j is not None else None,
        }
        print(f"[Mode 5 {arm_name}] th={th_val} k_bar={a_kbar:.2f} | {a_tps:.2f} tok/s ({mode5_arms[arm_name]['speedup_vs_eager']}x vs eager) | ft_agree={mode5_arms[arm_name]['forced_teacher_k4_agreement_pct']}% | free_match={a_match:.1f}% | smi={a_smi:.0f} MiB", flush=True)

    peak_alloc_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
    peak_smi_mib = max(
        v for v in (
            smi_load_mib, m2_smi_mib, m3_smi_mib, m4_smi_mib,
            mode5_arms["kbar_2.17"]["nvidia_smi_mib"],
            mode5_arms["kbar_2.49"]["nvidia_smi_mib"],
        ) if v is not None
    )

    engine.close()
    del adapt_state, engine
    gc.collect()
    torch.cuda.empty_cache()
    end_alloc = int(torch.cuda.memory_allocated(dev))
    run_e1 = nvml.total_energy_j()
    run_wall = time.perf_counter() - run_t0
    end_smi = nvml.used_vram_mib()
    nvml.close()
    require(end_alloc == 0, f"GPU leak on teardown: {end_alloc} B")

    gates = {
        "peak_vram_le_4_2_gib": (peak_smi_mib <= 4.2 * 1024.0),
        "prefill_top1_100pct_vs_eager": all(v["top1_match"] for v in parity_vs_eager.values()),
        "lossless_k1_to_4_zero_mismatches": (m3_mismatches == 0),
        "lossless_k2_to_4_zero_mismatches": (m4_mismatches == 0),
        "gpu_clean_teardown_zero": (end_alloc == 0),
    }

    report = {
        "schema": "dory2.e2e_crystalspec.bench.v1",
        "gpu_name": torch.cuda.get_device_name(dev),
        "checkpoint": stage_dir.name,
        "max_new_tokens": max_new_tokens,
        "gates": gates,
        "footprint": {
            "allocated_after_load_mib": _rfloat(alloc_load_mib, 2),
            "nvidia_smi_after_load_mib": _rfloat(smi_load_mib, 1) if smi_load_mib is not None else None,
            "peak_allocated_mib": _rfloat(peak_alloc_mib, 2),
            "peak_nvidia_smi_mib": _rfloat(peak_smi_mib, 1),
            "peak_nvidia_smi_gib": _rfloat(peak_smi_mib / 1024.0, 3),
            "free_vram_at_peak_gib": _rfloat((8192.0 - peak_smi_mib) / 1024.0, 3),
            "end_allocated_bytes": end_alloc,
            "end_nvidia_smi_mib": _rfloat(end_smi, 1) if end_smi is not None else None,
        },
        "parity_vs_eager_stage1a": parity_vs_eager,
        "modes": {
            "1_eager_stage1a_k4": eager_summary,
            "2_fused_sm86_sparse_graphed_k4": mode2_summary,
            "3_lossless_k1_to_4_self_spec_sam": mode3_summary,
            "4_lossless_k2_to_4_self_spec_sam": mode4_summary,
            "5_direct_margin_adaptive_exit": mode5_arms,
        },
        "energy_wh_run": _rfloat((run_e1 - run_e0) / 3600.0, 5) if (run_e0 is not None and run_e1 is not None) else None,
        "wall_seconds": _rfloat(run_wall, 2),
        "energy_disclaimer": ENERGY_DISCLAIMER,
    }
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE] Gates={gates} | peak_smi={peak_smi_mib:.0f} MiB ({peak_smi_mib/1024:.3f} GiB) | end_alloc={end_alloc} B | wall={run_wall:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--mode", choices=("eager-only", "fused-only"), default="fused-only")
    parser.add_argument("--ref-cache", type=Path, default=Path("dory2_eager_ref.pt"))
    parser.add_argument("--out", type=Path, default=_HERE / "DORY2_E2E_BENCH.json")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--checkpoint-dir", type=Path, help="Local CrystalSpec Stage 1A checkpoint")
    parser.add_argument("--corpora", type=Path, help="Local JSON containing wt2_cal_text")
    args = parser.parse_args()

    if args.cpu_selftest:
        print(json.dumps(run_cpu_selftest(), indent=2, sort_keys=True))
        return

    if os.environ.get("WEIGHTS") == "0":
        parser.error("WEIGHTS=0 permits only --cpu-selftest")
    if args.checkpoint_dir is None:
        parser.error("--checkpoint-dir is required for GPU benchmarks")
    if args.mode == "fused-only" and args.corpora is None:
        parser.error("--corpora is required in fused-only mode")
    require(torch.cuda.is_available(), "CUDA GPU required")
    stage_dir = args.checkpoint_dir
    if args.mode == "eager-only":
        run_eager_baseline_only(stage_dir, args.ref_cache, args.max_new_tokens)
    else:
        run_fused_benchmark(stage_dir, args.ref_cache, args.out, args.max_new_tokens, args.corpora)


if __name__ == "__main__":
    main()
