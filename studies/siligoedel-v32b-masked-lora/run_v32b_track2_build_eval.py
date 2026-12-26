#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SiliGoedel-V3.2b Single-Pass Track 2 PC-WSC+DRQ (.slqw v4) + Assistant-Masked K=1 LoRA + Schmitt Build & Eval.

Causal isolation over SiliGoedel-V3.2: keeps the exact PC-WSC+DRQ base archive and OOM-fixed
chunked-prefill Qwen3.5 runtime while masking K=1 LoRA KL recovery loss strictly to assistant/proof
tokens (0.0 loss on all prompt, system, user, file-context, and theorem-header prefix tokens).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from siligoedel_v32b_core import (  # noqa: E402
    CODEC_D4_SHIFT256_H64,
    CODEC_E8_H64,
    CODEC_FP32_RAW,
    CODEC_MXFP8_G32,
    FLAG_DETREDUCE_VERIFIED,
    FLAG_KN_APPLIED,
    FLAG_VIT_STRIPPED,
    GIB,
    MIB,
    GoedelArch,
    PackedD4Linear,
    Qwen35TextModel,
    SchmittConfig,
    _chunk_gdn_torch,
    _rmsnorm_gated_qwen35,
    _rmsnorm_qwen35,
    _rotate_half,
    apply_goedel_posttrain_kn,
    apply_head_posttrain_kn,
    apply_layer_posttrain_kn,
    build_pcwsc_upper_chol,
    build_pure_init_masked_chat_chunks,
    build_pure_init_token_chunks,
    build_tikhonov_inv,
    classify_goedel_tensor,
    eval_nll_and_top64,
    load_disjoint_numina_lean_splits_with_masks,
    load_lora_safetensors,
    load_pure_init_jsonl,
    log,
    pack_d4_shift256_pcwsc_drq,
    pack_e8_h64_pcwsc,
    pack_tensor_torch,
    require,
    rotate_hessian_h64,
    run_core_cpu_selftest,
    run_eval_80_arm,
    run_p6_prompts,
    save_lora_safetensors,
    sha256_file,
    unpack_slqw4_to_sd,
    validate_loss_mask_batch,
    verify_slqw4_file,
    write_sealed_json,
    write_slqw4_from_disk_parts,
    write_slqw4_streaming,
)

UPSTREAM_REPO = "PrincetonPLI/Goedel-Prover-V3"
UPSTREAM_REV = "a3c768ef80fa584bee63777bc68eecaf6c0858ca"
NUMINA_REPO = "project-numina/NuminaMath-LEAN"
NUMINA_REV = "51fa67f1f647ae1ecd81eef9f19306aa8a7b3a94"
NUMINA_PARQUET = "data/train-00000-of-00001.parquet"


# ---------------------------------------------------------------------------
# 0. Layer-by-Layer Safetensors Shard Reader (Zero 50 GiB Simultaneous Load!)
# ---------------------------------------------------------------------------

class LayerShardReader:
    """Streams individual text layers from sharded safetensors on NVMe (skipping model.visual.*)."""

    def __init__(self, model_dir: Path, weight_map: Mapping[str, str], num_layers: int) -> None:
        self.model_dir = Path(model_dir)
        self.num_layers = int(num_layers)
        self.key_to_shard: dict[str, str] = {}
        self.layer_keys: list[list[str]] = [[] for _ in range(self.num_layers)]
        self.embed_keys: list[str] = []
        self.head_keys: list[str] = []
        self.vit_stripped = 0

        for name, shard in sorted(weight_map.items()):
            if name.startswith("model.visual."):
                self.vit_stripped += 1
                continue
            cls = classify_goedel_tensor(name)
            require(cls is not None, "BAD_CLS", f"unclassified text tensor {name}")
            self.key_to_shard[name] = str(shard)
            if name == "model.language_model.embed_tokens.weight":
                self.embed_keys.append(name)
            elif name in ("model.language_model.norm.weight", "lm_head.weight"):
                self.head_keys.append(name)
            elif name.startswith("model.language_model.layers."):
                parts = name.split(".")
                l_idx = int(parts[3])
                require(0 <= l_idx < self.num_layers, "BAD_LAYER_IDX", f"{name} idx={l_idx}")
                self.layer_keys[l_idx].append(name)
            else:
                raise RuntimeError(f"unexpected text tensor group: {name}")

        require(len(self.embed_keys) == 1, "MISSING_EMBED", f"embed_keys={self.embed_keys}")
        require(len(self.head_keys) == 2, "MISSING_HEAD", f"head_keys={self.head_keys}")

    def total_text_tensors(self) -> int:
        return len(self.key_to_shard)

    def load_keys(self, keys: Sequence[str], *, device: str) -> tuple[dict[str, Any], int]:
        import torch
        from safetensors import safe_open

        shard_groups: dict[str, list[str]] = {}
        for k in keys:
            shard_groups.setdefault(self.key_to_shard[k], []).append(k)

        out: dict[str, Any] = {}
        n_params = 0
        for shard, s_keys in sorted(shard_groups.items()):
            with safe_open(str(self.model_dir / shard), framework="pt", device="cpu") as sf:
                for k in s_keys:
                    cls = classify_goedel_tensor(k)
                    require(cls is not None, "BAD_CLS", f"unclassified {k}")
                    _, cid, res = cls
                    t_cpu = sf.get_tensor(k)
                    n_params += int(t_cpu.numel())
                    if res == "cpu_mmap":
                        out[k] = t_cpu.to(dtype=torch.bfloat16).contiguous()
                    elif cid == CODEC_FP32_RAW:
                        out[k] = t_cpu.to(device=device, dtype=torch.float32).contiguous()
                    else:
                        out[k] = t_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
        return out, n_params

    def load_embed(self, *, device: str) -> tuple[dict[str, Any], int]:
        return self.load_keys(self.embed_keys, device=device)

    def load_layer(self, l_idx: int, *, device: str) -> tuple[dict[str, Any], int]:
        return self.load_keys(self.layer_keys[l_idx], device=device)

    def load_head(self, *, device: str) -> tuple[dict[str, Any], int]:
        return self.load_keys(self.head_keys, device=device)


# ---------------------------------------------------------------------------
# 1. Layer-Streamed BF16 Teacher Pass (<3.5 GiB Peak VRAM, Bit-Exact!)
# ---------------------------------------------------------------------------

def streamed_bf16_teacher_eval_and_top64(
    reader: LayerShardReader,
    arch: GoedelArch,
    splits: Mapping[str, Sequence[Sequence[int]]],
    *,
    masks_by_split: Mapping[str, Sequence[Sequence[int]] | None] | None = None,
    device: str,
    teacher_bs: int = 4,
    top_k: int = 64,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[tuple[Any, Any]]]]:
    """Run exact BF16 teacher NLL/PPL + top-64 logprobs streaming 1 layer at a time."""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    dev = torch.device(device)
    all_chunks: list[Sequence[int]] = []
    split_ranges: list[tuple[str, int, int]] = []
    for s_name, s_chunks in splits.items():
        s_masks = masks_by_split.get(s_name) if masks_by_split is not None else None
        if s_masks is not None:
            validate_loss_mask_batch(s_chunks, s_masks, label=f"teacher:{s_name}")
        s0 = len(all_chunks)
        all_chunks.extend(s_chunks)
        s1 = len(all_chunks)
        split_ranges.append((s_name, s0, s1))

    n_all = len(all_chunks)
    require(n_all >= 1, "EMPTY_TEACHER_SPLITS", "no chunks passed to teacher eval")
    seq_len = len(all_chunks[0]) - 1
    require(
        all(len(ch) == seq_len + 1 for ch in all_chunks),
        "MIXED_SEQ_LEN",
        f"all teacher chunks must have length {seq_len + 1}",
    )

    # Embed all chunks on CPU (~2.9 GiB for 552 x 512 x 5120 BF16)
    emb_sd, _ = reader.load_embed(device=device)
    emb_w = emb_sd["model.language_model.embed_tokens.weight"]
    h_all_cpu = torch.empty((n_all, seq_len, arch.hidden_size), dtype=torch.bfloat16, device="cpu")
    with torch.no_grad():
        for i, ch in enumerate(all_chunks):
            ids_t = torch.tensor(ch[:-1], dtype=torch.int64, device=emb_w.device)
            h_all_cpu[i] = F.embedding(ids_t, emb_w).to(device="cpu", dtype=torch.bfloat16)
    del emb_w, emb_sd

    helper = Qwen35TextModel(arch, {}, device=device)
    pos_1 = torch.arange(seq_len, dtype=torch.int64, device=dev).unsqueeze(0)
    cos_1, sin_1 = helper._rope_cos_sin(pos_1, torch.bfloat16)

    with torch.no_grad():
        for l_idx in range(arch.num_layers):
            layer_sd, _ = reader.load_layer(l_idx, device=device)
            helper.sd = layer_sd
            for b0 in range(0, n_all, teacher_bs):
                b1 = min(n_all, b0 + teacher_bs)
                hb = h_all_cpu[b0:b1].to(dev)
                hb = helper._layer_forward(l_idx, hb, cos_1, sin_1, caches=None)
                h_all_cpu[b0:b1] = hb.to("cpu", dtype=torch.bfloat16)
            helper.sd = {}
            layer_sd.clear()
            del layer_sd
            if (l_idx % 16 == 15) or (l_idx == arch.num_layers - 1):
                log(f"  [BF16 Teacher stream] layer {l_idx + 1}/{arch.num_layers} ({time.perf_counter() - t0:.1f}s)")

        # Final norm + lm_head per chunk
        head_sd, _ = reader.load_head(device=device)
        nw = head_sd["model.language_model.norm.weight"]
        lm_w = head_sd["lm_head.weight"]

        metrics_by_split: dict[str, dict[str, Any]] = {}
        top64_by_split: dict[str, list[tuple[Any, Any]]] = {}

        for s_name, s0, s1 in split_ranges:
            s_masks = masks_by_split.get(s_name) if masks_by_split is not None else None
            tot_nll = 0.0
            tot_tok = 0
            tot_all_tok = 0
            cap_list: list[tuple[Any, Any]] = []
            for local_i, idx in enumerate(range(s0, s1)):
                hb = h_all_cpu[idx : idx + 1].to(dev)
                hn = _rmsnorm_qwen35(hb, nw, arch.rms_norm_eps, add_one=True)
                logits = F.linear(hn.to(lm_w.dtype), lm_w)[0].float()  # (T, V)
                log_p = F.log_softmax(logits, dim=-1)
                tgt = torch.tensor(all_chunks[idx][1:], dtype=torch.int64, device=dev)
                n_all_i = int(tgt.numel())
                tot_all_tok += n_all_i
                if s_masks is not None:
                    m_t = torch.tensor(s_masks[local_i], dtype=torch.float32, device=dev)
                    nll_tok = F.nll_loss(log_p, tgt, reduction="none")
                    tot_nll += float((nll_tok * m_t).sum().item())
                    tot_tok += int(round(float(m_t.sum().item())))
                else:
                    nll_sum = float(F.nll_loss(log_p, tgt, reduction="sum").item())
                    tot_nll += nll_sum
                    tot_tok += n_all_i
                k_eff = min(top_k, int(logits.shape[-1]))
                tv, ti = torch.topk(log_p, k=k_eff, dim=-1)
                cap_list.append((ti.to(device="cpu", dtype=torch.int32), tv.to(device="cpu", dtype=torch.float16)))
            mean_nll = tot_nll / float(max(tot_tok, 1))
            m_rec: dict[str, Any] = {
                "nll": round(mean_nll, 6),
                "ppl": round(math.exp(min(mean_nll, 80.0)), 4),
                "tokens": tot_tok,
            }
            if s_masks is not None:
                m_rec["total_tokens"] = tot_all_tok
                m_rec["masked_token_fraction"] = round(tot_tok / float(max(tot_all_tok, 1)), 6)
                m_rec["masked"] = True
            metrics_by_split[s_name] = m_rec
            top64_by_split[s_name] = cap_list

        head_sd.clear()
        del head_sd, nw, lm_w, h_all_cpu, helper
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    log(f"  [BF16 Teacher stream] ALL {n_all} chunks complete in {time.perf_counter() - t0:.1f}s")
    return metrics_by_split, top64_by_split


# ---------------------------------------------------------------------------
# 2. Layer-Streamed PostTrain-KN + H64-Basis PC-WSC+DRQ Packing into .slqw v4
# ---------------------------------------------------------------------------

def sequential_pcwsc_drq_pack_streamed(
    reader: LayerShardReader,
    arch: GoedelArch,
    cal_chunks: Sequence[Sequence[int]],
    staging_bin_path: Path,
    *,
    device: str,
    keep_d4_packed: bool = True,
    pcwsc_a: float = 0.15,
    drq_rounds: int = 2,
    drq_alpha: float = 0.30,
    drq_beta: float = 0.10,
    drq_max_cal_inc: float = 0.03,
    cal_bs: int = 4,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], int, int]], dict[str, Any], dict[str, Any], int]:
    """Stream layers 0..63 + head from safetensors: PostTrain-KN -> H64 PC-WSC+DRQ -> disk staging + PackedD4Linear."""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    dev = torch.device(device)
    n_cal = len(cal_chunks)
    seq_len = len(cal_chunks[0]) - 1
    require(n_cal >= 1 and seq_len >= 1, "BAD_CAL_CHUNKS", "empty calibration chunks")

    helper = Qwen35TextModel(arch, {}, device=device)
    pos_1 = torch.arange(seq_len, dtype=torch.int64, device=dev).unsqueeze(0)
    cos_1, sin_1 = helper._rope_cos_sin(pos_1, torch.bfloat16)

    q_sd: dict[str, Any] = {}
    staged_by_name: dict[str, tuple[dict[str, Any], int, int]] = {}
    sqnr_by_group: dict[str, list[float]] = {}
    max_lattice_rt_err = 0.0
    total_drq_accepted = 0
    total_drq_flips = 0
    d4_matrices_quantized = 0
    e8_matrices_quantized = 0
    kn_dofs = 0
    kn_e_before = 0.0
    kn_e_after = 0.0
    total_text_params = 0

    staging_bin_path.parent.mkdir(parents=True, exist_ok=True)
    stage_fh = open(staging_bin_path, "wb")
    stage_off = 0

    def _stage_tensor(name: str, shape: Sequence[int], raw_b: bytes, sqnr_db: float, rt_err: float) -> int:
        nonlocal max_lattice_rt_err, stage_off
        cls = classify_goedel_tensor(name)
        require(cls is not None, "UNEXP_VIS", f"unexpected visual tensor {name}")
        grp, cid, res = cls
        if rt_err > max_lattice_rt_err:
            max_lattice_rt_err = rt_err
        sqnr_by_group.setdefault(grp, []).append(float(sqnr_db))
        nb = len(raw_b)
        stage_fh.write(raw_b)
        staged_by_name[name] = (
            {
                "name": name,
                "group": grp,
                "codec_id": cid,
                "residency": res,
                "shape": [int(d) for d in shape],
                "sqnr_db": float(sqnr_db),
                "quant_rt_err": float(rt_err),
            },
            stage_off,
            nb,
        )
        stage_off += nb
        return cid

    def _pack_simple_in_dict(cur_sd: dict[str, Any], name: str) -> None:
        cls = classify_goedel_tensor(name)
        require(cls is not None, "UNEXP_VIS", f"unexpected visual {name}")
        _, cid, _ = cls
        t = cur_sd[name]
        raw_b, dq, sqnr_db, rt_err = pack_tensor_torch(t, cid, return_dq=True)
        _stage_tensor(name, t.shape, raw_b, sqnr_db, rt_err)
        require(dq is not None, "SIMPLE_DQ_NONE", f"dq None for {name}")
        dq_dev = dq.to(device=t.device)
        cur_sd[name] = dq_dev
        q_sd[name] = dq_dev

    def _accum_gram_from_rmsnorm(h_cal_cpu: Any, nw: Any) -> Any:
        d = arch.hidden_size
        h_acc = torch.zeros((d, d), dtype=torch.float64, device=dev)
        n_tok = 0
        with torch.no_grad():
            for b0 in range(0, n_cal, cal_bs):
                b1 = min(n_cal, b0 + cal_bs)
                hb = h_cal_cpu[b0:b1].to(dev)
                hn = _rmsnorm_qwen35(hb, nw, arch.rms_norm_eps, add_one=True).reshape(-1, d).to(torch.float32)
                h_acc.add_((hn.t() @ hn).to(torch.float64))
                n_tok += int(hn.shape[0])
        return h_acc / float(max(n_tok, 1))

    try:
        # ---- Step 0: Embed tokens (CPU-mmap MXFP8) ----
        log("  [PC-WSC stream] Packing embed_tokens (MXFP8_G32, cpu_mmap) ...")
        emb_sd, n_p = reader.load_embed(device=device)
        total_text_params += n_p
        emb_name = "model.language_model.embed_tokens.weight"
        emb_t = emb_sd[emb_name]
        raw_emb, dq_emb, sqnr_emb, rt_emb = pack_tensor_torch(emb_t.to(dev), CODEC_MXFP8_G32, return_dq=True)
        _stage_tensor(emb_name, emb_t.shape, raw_emb, sqnr_emb, rt_emb)
        require(dq_emb is not None, "EMB_DQ_NONE", "dq_emb is None")
        emb_q_cpu = dq_emb.to("cpu").contiguous()
        q_sd[emb_name] = emb_q_cpu
        del emb_sd, emb_t, dq_emb, raw_emb
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Build h_cal_cpu using quantized embed_tokens (335 MiB CPU RAM for 64 x 512 x 5120 BF16)
        h_cal_cpu = torch.empty((n_cal, seq_len, arch.hidden_size), dtype=torch.bfloat16, device="cpu")
        with torch.no_grad():
            for i, ch in enumerate(cal_chunks):
                ids_t = torch.tensor(ch[:-1], dtype=torch.int64, device="cpu")
                h_cal_cpu[i] = F.embedding(ids_t, emb_q_cpu).to(dtype=torch.bfloat16)

        # ---- Walk all 64 layers sequentially (1 BF16 layer at a time!) ----
        for l_idx in range(arch.num_layers):
            t_l = time.perf_counter()
            pfx = f"model.language_model.layers.{l_idx}"
            lt = arch.layer_types[l_idx]

            layer_sd, n_lp = reader.load_layer(l_idx, device=device)
            total_text_params += n_lp

            # Exact 0-error layer-local PostTrain-KN (ZERO pre-quant WT-NREM!)
            d_l, eb_l, ea_l = apply_layer_posttrain_kn(layer_sd, arch, l_idx)
            kn_dofs += d_l
            kn_e_before += eb_l
            kn_e_after += ea_l

            # ---- Step A: Attention/GDN Input Projections ----
            _pack_simple_in_dict(layer_sd, f"{pfx}.input_layernorm.weight")
            h_attn_in = _accum_gram_from_rmsnorm(h_cal_cpu, layer_sd[f"{pfx}.input_layernorm.weight"])
            h_rot = rotate_hessian_h64(h_attn_in)
            del h_attn_in
            u64, h_a, _ = build_pcwsc_upper_chol(h_rot, pcwsc_a=pcwsc_a)
            h_tik_inv = build_tikhonov_inv(h_rot, beta=drq_beta) if drq_rounds > 0 else None
            del h_rot

            if lt == "linear_attention":
                for k_d4 in (f"{pfx}.linear_attn.in_proj_qkv.weight", f"{pfx}.linear_attn.in_proj_z.weight"):
                    shp = tuple(int(x) for x in layer_sd[k_d4].shape)
                    raw_b, dq, sqnr, rt, st = pack_d4_shift256_pcwsc_drq(
                        layer_sd[k_d4], None, pcwsc_a=pcwsc_a, drq_rounds=drq_rounds, drq_alpha=drq_alpha,
                        drq_beta=drq_beta, drq_max_cal_inc=drq_max_cal_inc,
                        u_precomputed=u64, h_a_precomputed=h_a, h_tik_inv_precomputed=h_tik_inv,
                    )
                    _stage_tensor(k_d4, shp, raw_b, sqnr, rt)
                    layer_sd[k_d4] = dq
                    q_sd[k_d4] = PackedD4Linear.from_raw_bytes(raw_b, shp, device=device) if keep_d4_packed else dq
                    total_drq_accepted += int(st["drq_accepted_rounds"])
                    total_drq_flips += int(st["drq_total_flips"])
                    d4_matrices_quantized += 1
                for k_s in (
                    f"{pfx}.linear_attn.in_proj_a.weight",
                    f"{pfx}.linear_attn.in_proj_b.weight",
                    f"{pfx}.linear_attn.conv1d.weight",
                    f"{pfx}.linear_attn.A_log",
                    f"{pfx}.linear_attn.dt_bias",
                    f"{pfx}.linear_attn.norm.weight",
                ):
                    _pack_simple_in_dict(layer_sd, k_s)
            else:
                k_q = f"{pfx}.self_attn.q_proj.weight"
                shp_q = tuple(int(x) for x in layer_sd[k_q].shape)
                raw_b, dq, sqnr, rt, st = pack_d4_shift256_pcwsc_drq(
                    layer_sd[k_q], None, pcwsc_a=pcwsc_a, drq_rounds=drq_rounds, drq_alpha=drq_alpha,
                    drq_beta=drq_beta, drq_max_cal_inc=drq_max_cal_inc,
                    u_precomputed=u64, h_a_precomputed=h_a, h_tik_inv_precomputed=h_tik_inv,
                )
                _stage_tensor(k_q, shp_q, raw_b, sqnr, rt)
                layer_sd[k_q] = dq
                q_sd[k_q] = PackedD4Linear.from_raw_bytes(raw_b, shp_q, device=device) if keep_d4_packed else dq
                total_drq_accepted += int(st["drq_accepted_rounds"])
                total_drq_flips += int(st["drq_total_flips"])
                d4_matrices_quantized += 1

                for k_e8 in (f"{pfx}.self_attn.k_proj.weight", f"{pfx}.self_attn.v_proj.weight"):
                    shp_e = tuple(int(x) for x in layer_sd[k_e8].shape)
                    raw_b, dq, sqnr, rt, _ = pack_e8_h64_pcwsc(
                        layer_sd[k_e8], None, pcwsc_a=pcwsc_a, u_precomputed=u64, h_a_precomputed=h_a,
                    )
                    _stage_tensor(k_e8, shp_e, raw_b, sqnr, rt)
                    layer_sd[k_e8] = dq
                    q_sd[k_e8] = dq
                    e8_matrices_quantized += 1
                for k_s in (f"{pfx}.self_attn.q_norm.weight", f"{pfx}.self_attn.k_norm.weight"):
                    _pack_simple_in_dict(layer_sd, k_s)

            del u64, h_a, h_tik_inv

            # ---- Step B: Run Quantized Attn/GDN Core -> Accumulate H_attn_out -> Pack out_proj/o_proj ----
            out_key = f"{pfx}.linear_attn.out_proj.weight" if lt == "linear_attention" else f"{pfx}.self_attn.o_proj.weight"
            d_out_in = int(layer_sd[out_key].shape[1])
            core_cpu = torch.empty((n_cal, seq_len, d_out_in), dtype=torch.bfloat16, device="cpu")
            h_attn_out = torch.zeros((d_out_in, d_out_in), dtype=torch.float64, device=dev)
            n_tok_o = 0

            with torch.no_grad():
                nw_in = layer_sd[f"{pfx}.input_layernorm.weight"]
                for b0 in range(0, n_cal, cal_bs):
                    b1 = min(n_cal, b0 + cal_bs)
                    bsz_mb = b1 - b0
                    hb = h_cal_cpu[b0:b1].to(dev)
                    hn = _rmsnorm_qwen35(hb, nw_in, arch.rms_norm_eps, add_one=True)
                    if lt == "linear_attention":
                        mixed_qkv = F.linear(hn, layer_sd[f"{pfx}.linear_attn.in_proj_qkv.weight"]).transpose(1, 2)
                        z = F.linear(hn, layer_sd[f"{pfx}.linear_attn.in_proj_z.weight"]).reshape(
                            bsz_mb, seq_len, arch.linear_num_value_heads, arch.linear_value_head_dim
                        )
                        b_proj = F.linear(hn, layer_sd[f"{pfx}.linear_attn.in_proj_b.weight"])
                        a_proj = F.linear(hn, layer_sd[f"{pfx}.linear_attn.in_proj_a.weight"])
                        conv_w = layer_sd[f"{pfx}.linear_attn.conv1d.weight"]
                        k_sz = int(conv_w.shape[-1])
                        c_ch = int(conv_w.shape[0])
                        conv_out = F.conv1d(mixed_qkv.to(conv_w.dtype), conv_w, None, padding=k_sz - 1, groups=c_ch)[:, :, :seq_len]
                        mixed_qkv = F.silu(conv_out).to(hn.dtype).transpose(1, 2)
                        k_dim = arch.linear_num_key_heads * arch.linear_key_head_dim
                        v_dim = arch.linear_num_value_heads * arch.linear_value_head_dim
                        q_g, k_g, v_g = torch.split(mixed_qkv, [k_dim, k_dim, v_dim], dim=-1)
                        q_g = q_g.reshape(bsz_mb, seq_len, arch.linear_num_key_heads, arch.linear_key_head_dim)
                        k_g = k_g.reshape(bsz_mb, seq_len, arch.linear_num_key_heads, arch.linear_key_head_dim)
                        v_g = v_g.reshape(bsz_mb, seq_len, arch.linear_num_value_heads, arch.linear_value_head_dim)
                        beta = torch.sigmoid(b_proj.float())
                        g_dec = -layer_sd[f"{pfx}.linear_attn.A_log"].float().exp() * F.softplus(
                            a_proj.float() + layer_sd[f"{pfx}.linear_attn.dt_bias"].float()
                        )
                        core, _ = _chunk_gdn_torch(q_g, k_g, v_g, g_dec, beta, chunk_size=64)
                        core = _rmsnorm_gated_qwen35(
                            core.reshape(-1, arch.linear_value_head_dim),
                            z.reshape(-1, arch.linear_value_head_dim),
                            layer_sd[f"{pfx}.linear_attn.norm.weight"],
                            arch.rms_norm_eps,
                        ).reshape(bsz_mb, seq_len, v_dim)
                    else:
                        q_full = F.linear(hn, layer_sd[f"{pfx}.self_attn.q_proj.weight"]).view(
                            bsz_mb, seq_len, arch.num_attention_heads, arch.head_dim * 2
                        )
                        q_st, gate = torch.chunk(q_full, 2, dim=-1)
                        gate = gate.reshape(bsz_mb, seq_len, arch.num_attention_heads * arch.head_dim)
                        k_st = F.linear(hn, layer_sd[f"{pfx}.self_attn.k_proj.weight"]).view(
                            bsz_mb, seq_len, arch.num_key_value_heads, arch.head_dim
                        )
                        v_st = F.linear(hn, layer_sd[f"{pfx}.self_attn.v_proj.weight"]).view(
                            bsz_mb, seq_len, arch.num_key_value_heads, arch.head_dim
                        )
                        q_st = _rmsnorm_qwen35(q_st, layer_sd[f"{pfx}.self_attn.q_norm.weight"], arch.rms_norm_eps, add_one=True).transpose(1, 2)
                        k_st = _rmsnorm_qwen35(k_st, layer_sd[f"{pfx}.self_attn.k_norm.weight"], arch.rms_norm_eps, add_one=True).transpose(1, 2)
                        v_st = v_st.transpose(1, 2)
                        r_dim = helper.rot_dim
                        c_u = cos_1.unsqueeze(1)
                        s_u = sin_1.unsqueeze(1)
                        q_st = torch.cat(((q_st[..., :r_dim] * c_u) + (_rotate_half(q_st[..., :r_dim]) * s_u), q_st[..., r_dim:]), dim=-1)
                        k_st = torch.cat(((k_st[..., :r_dim] * c_u) + (_rotate_half(k_st[..., :r_dim]) * s_u), k_st[..., r_dim:]), dim=-1)
                        n_rep = arch.num_attention_heads // arch.num_key_value_heads
                        attn_out = F.scaled_dot_product_attention(
                            q_st, k_st.repeat_interleave(n_rep, dim=1), v_st.repeat_interleave(n_rep, dim=1), is_causal=True
                        )
                        core = attn_out.transpose(1, 2).reshape(bsz_mb, seq_len, arch.num_attention_heads * arch.head_dim)
                        core = core * torch.sigmoid(gate.float()).to(core.dtype)

                    core_cpu[b0:b1] = core.to("cpu", dtype=torch.bfloat16)
                    cf = core.reshape(-1, d_out_in).to(torch.float32)
                    h_attn_out.add_((cf.t() @ cf).to(torch.float64))
                    n_tok_o += int(cf.shape[0])

            h_attn_out /= float(max(n_tok_o, 1))
            shp_o = tuple(int(x) for x in layer_sd[out_key].shape)
            raw_b, dq_out, sqnr, rt, st = pack_d4_shift256_pcwsc_drq(
                layer_sd[out_key], h_attn_out, pcwsc_a=pcwsc_a, drq_rounds=drq_rounds,
                drq_alpha=drq_alpha, drq_beta=drq_beta, drq_max_cal_inc=drq_max_cal_inc,
            )
            _stage_tensor(out_key, shp_o, raw_b, sqnr, rt)
            layer_sd[out_key] = dq_out
            q_sd[out_key] = PackedD4Linear.from_raw_bytes(raw_b, shp_o, device=device) if keep_d4_packed else dq_out
            total_drq_accepted += int(st["drq_accepted_rounds"])
            total_drq_flips += int(st["drq_total_flips"])
            d4_matrices_quantized += 1
            del h_attn_out

            with torch.no_grad():
                for b0 in range(0, n_cal, cal_bs):
                    b1 = min(n_cal, b0 + cal_bs)
                    hb = h_cal_cpu[b0:b1].to(dev)
                    cb = core_cpu[b0:b1].to(dev)
                    h_cal_cpu[b0:b1] = (hb + F.linear(cb, dq_out)).to("cpu", dtype=torch.bfloat16)
            del core_cpu

            # Free attention dense tensors early to keep VRAM low before down_proj 17408x17408
            for k_del in list(layer_sd.keys()):
                if ".mlp." not in k_del and "post_attention_layernorm" not in k_del:
                    del layer_sd[k_del]

            # ---- Step C: MLP Input Projections (gate_proj, up_proj) ----
            _pack_simple_in_dict(layer_sd, f"{pfx}.post_attention_layernorm.weight")
            h_mlp_in = _accum_gram_from_rmsnorm(h_cal_cpu, layer_sd[f"{pfx}.post_attention_layernorm.weight"])
            h_rot = rotate_hessian_h64(h_mlp_in)
            del h_mlp_in
            u64, h_a, _ = build_pcwsc_upper_chol(h_rot, pcwsc_a=pcwsc_a)
            h_tik_inv = build_tikhonov_inv(h_rot, beta=drq_beta) if drq_rounds > 0 else None
            del h_rot

            for k_m in (f"{pfx}.mlp.gate_proj.weight", f"{pfx}.mlp.up_proj.weight"):
                shp_m = tuple(int(x) for x in layer_sd[k_m].shape)
                raw_b, dq, sqnr, rt, st = pack_d4_shift256_pcwsc_drq(
                    layer_sd[k_m], None, pcwsc_a=pcwsc_a, drq_rounds=drq_rounds, drq_alpha=drq_alpha,
                    drq_beta=drq_beta, drq_max_cal_inc=drq_max_cal_inc,
                    u_precomputed=u64, h_a_precomputed=h_a, h_tik_inv_precomputed=h_tik_inv,
                )
                _stage_tensor(k_m, shp_m, raw_b, sqnr, rt)
                layer_sd[k_m] = dq
                q_sd[k_m] = PackedD4Linear.from_raw_bytes(raw_b, shp_m, device=device) if keep_d4_packed else dq
                total_drq_accepted += int(st["drq_accepted_rounds"])
                total_drq_flips += int(st["drq_total_flips"])
                d4_matrices_quantized += 1
            del u64, h_a, h_tik_inv

            # ---- Step D: MLP Down Projection (5120 x 17408, auto-FP32 Cholesky for K>8192!) ----
            down_key = f"{pfx}.mlp.down_proj.weight"
            d_inter = int(layer_sd[down_key].shape[1])
            h_down = torch.zeros((d_inter, d_inter), dtype=torch.float32, device=dev)
            n_tok_d = 0
            with torch.no_grad():
                nw_post = layer_sd[f"{pfx}.post_attention_layernorm.weight"]
                w_gate = layer_sd[f"{pfx}.mlp.gate_proj.weight"]
                w_up = layer_sd[f"{pfx}.mlp.up_proj.weight"]
                for b0 in range(0, n_cal, cal_bs):
                    b1 = min(n_cal, b0 + cal_bs)
                    hb = h_cal_cpu[b0:b1].to(dev)
                    hn2 = _rmsnorm_qwen35(hb, nw_post, arch.rms_norm_eps, add_one=True)
                    act = (F.silu(F.linear(hn2, w_gate)) * F.linear(hn2, w_up)).reshape(-1, d_inter).to(torch.float32)
                    h_down.addmm_(act.t(), act)
                    n_tok_d += int(act.shape[0])
            h_down /= float(max(n_tok_d, 1))

            shp_d = tuple(int(x) for x in layer_sd[down_key].shape)
            raw_b, dq_down, sqnr, rt, st = pack_d4_shift256_pcwsc_drq(
                layer_sd[down_key], h_down, pcwsc_a=pcwsc_a, drq_rounds=drq_rounds,
                drq_alpha=drq_alpha, drq_beta=drq_beta, drq_max_cal_inc=drq_max_cal_inc,
            )
            _stage_tensor(down_key, shp_d, raw_b, sqnr, rt)
            layer_sd[down_key] = dq_down
            q_sd[down_key] = PackedD4Linear.from_raw_bytes(raw_b, shp_d, device=device) if keep_d4_packed else dq_down
            total_drq_accepted += int(st["drq_accepted_rounds"])
            total_drq_flips += int(st["drq_total_flips"])
            d4_matrices_quantized += 1
            del h_down

            # Update h_cal with residual + quantized down_proj
            with torch.no_grad():
                for b0 in range(0, n_cal, cal_bs):
                    b1 = min(n_cal, b0 + cal_bs)
                    hb = h_cal_cpu[b0:b1].to(dev)
                    hn2 = _rmsnorm_qwen35(hb, nw_post, arch.rms_norm_eps, add_one=True)
                    act = F.silu(F.linear(hn2, w_gate)) * F.linear(hn2, w_up)
                    h_cal_cpu[b0:b1] = (hb + F.linear(act, dq_down)).to("cpu", dtype=torch.bfloat16)

            # Free entire BF16/dense layer_sd before moving to next layer!
            layer_sd.clear()
            del layer_sd, nw_post, w_gate, w_up, dq_down
            if dev.type == "cuda" and (l_idx % 4 == 3):
                torch.cuda.empty_cache()
            if (l_idx == 0) or (l_idx % 4 == 3) or (l_idx == arch.num_layers - 1):
                vram_cur = (torch.cuda.memory_allocated() / float(GIB)) if dev.type == "cuda" else 0.0
                log(
                    f"  [PC-WSC layer {l_idx + 1}/{arch.num_layers}] ({lt[:3]}) "
                    f"layer_s={time.perf_counter() - t_l:.2f}s elapsed={time.perf_counter() - t0:.1f}s "
                    f"vram={vram_cur:.2f}GiB drq_acc={total_drq_accepted} flips={total_drq_flips}"
                )

        # ---- Step E: Final norm & lm_head (E8_H64 PC-WSC) ----
        head_sd, n_hp = reader.load_head(device=device)
        total_text_params += n_hp
        dh, ebh, eah = apply_head_posttrain_kn(head_sd)
        kn_dofs += dh
        kn_e_before += ebh
        kn_e_after += eah

        _pack_simple_in_dict(head_sd, "model.language_model.norm.weight")
        log("  [PC-WSC stream] Packing lm_head.weight (E8_H64 PC-WSC, row-chunked) ...")
        h_lm = _accum_gram_from_rmsnorm(h_cal_cpu, head_sd["model.language_model.norm.weight"])
        shp_lm = tuple(int(x) for x in head_sd["lm_head.weight"].shape)
        raw_lm, dq_lm, sqnr_lm, rt_lm, _ = pack_e8_h64_pcwsc(
            head_sd["lm_head.weight"], h_lm, pcwsc_a=pcwsc_a, row_chunk=32768
        )
        _stage_tensor("lm_head.weight", shp_lm, raw_lm, sqnr_lm, rt_lm)
        q_sd["lm_head.weight"] = dq_lm
        e8_matrices_quantized += 1
        head_sd.clear()
        del head_sd, h_lm, h_cal_cpu, helper
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        stage_fh.flush()
        os.fsync(stage_fh.fileno())
    finally:
        stage_fh.close()

    require(
        len(staged_by_name) == reader.total_text_tensors(),
        "PACK_COUNT_MISMATCH",
        f"packed {len(staged_by_name)} != {reader.total_text_tensors()}",
    )
    staged_records = [staged_by_name[k] for k in sorted(staged_by_name.keys())]
    mean_sqnr_by_group = {
        g: round(sum(vals) / float(len(vals)), 4) for g, vals in sorted(sqnr_by_group.items())
    }
    kn_stats = {
        "dofs_total": kn_dofs,
        "s_clamp": [0.25, 4.0],
        "energy_before": round(kn_e_before, 4),
        "energy_after": round(kn_e_after, 4),
    }
    pcwsc_summary = {
        "pcwsc_a": pcwsc_a,
        "drq_rounds": drq_rounds,
        "drq_alpha": drq_alpha,
        "drq_beta": drq_beta,
        "drq_max_cal_inc": drq_max_cal_inc,
        "cal_chunks": n_cal,
        "cal_tokens": n_cal * seq_len,
        "d4_matrices_quantized": d4_matrices_quantized,
        "e8_matrices_quantized": e8_matrices_quantized,
        "total_drq_accepted_rounds": total_drq_accepted,
        "total_drq_flips": total_drq_flips,
        "max_lattice_rt_err": float(max_lattice_rt_err),
        "mean_sqnr_db_by_group": mean_sqnr_by_group,
        "pack_wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return q_sd, staged_records, kn_stats, pcwsc_summary, total_text_params


# ---------------------------------------------------------------------------
# 3. Multi-Corpus K=1 Rank-16 BF16 KL-Distillation LoRA Recovery
# ---------------------------------------------------------------------------

def train_k1_lora_multicorpus(
    model: Qwen35TextModel,
    cal_chunks: Sequence[Sequence[int]],
    cal_teacher_top64: Sequence[tuple[Any, Any]],
    val_chunks: Sequence[Sequence[int]],
    val_teacher_top64: Sequence[tuple[Any, Any]],
    *,
    cal_masks: Sequence[Sequence[int]] | None = None,
    val_masks: Sequence[Sequence[int]] | None = None,
    rank: int = 16,
    epochs: int = 3,
    lr: float = 1.0e-4,
    grad_accum: int = 2,
    max_train_seconds: float = 600.0,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t0 = time.perf_counter()
    cal_mask_stats: dict[str, Any] | None = None
    val_mask_stats: dict[str, Any] | None = None
    if cal_masks is not None:
        cal_mask_stats = validate_loss_mask_batch(cal_chunks, cal_masks, label="lora_cal_masks")
    if val_masks is not None:
        val_mask_stats = validate_loss_mask_batch(val_chunks, val_masks, label="lora_val_masks")

    target_keys: list[str] = []
    for l_idx in range(model.arch.num_layers):
        pfx = f"model.language_model.layers.{l_idx}"
        if model.arch.layer_types[l_idx] == "linear_attention":
            target_keys.append(f"{pfx}.linear_attn.in_proj_qkv.weight")
            target_keys.append(f"{pfx}.linear_attn.out_proj.weight")
        else:
            target_keys.append(f"{pfx}.self_attn.q_proj.weight")
            target_keys.append(f"{pfx}.self_attn.o_proj.weight")
        target_keys.append(f"{pfx}.mlp.down_proj.weight")

    params: list[Any] = []
    lora_dict: dict[str, tuple[Any, Any, float]] = {}
    total_lora_params = 0
    for tk in target_keys:
        out_f, in_f = model.sd[tk].shape
        r = min(rank, int(out_f), int(in_f))
        a_p = nn.Parameter(torch.empty((r, int(in_f)), device=model.device, dtype=torch.float32))
        b_p = nn.Parameter(torch.zeros((int(out_f), r), device=model.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(a_p, a=math.sqrt(5.0))
        lora_dict[tk] = (a_p, b_p, 1.0 / math.sqrt(float(r)))
        params.extend([a_p, b_p])
        total_lora_params += int(a_p.numel() + b_p.numel())

    model.lora_modules = lora_dict
    val_before, _ = eval_nll_and_top64(model, val_chunks, val_teacher_top64, masks=val_masks)
    best_val_nll = float(val_before["nll"])
    best_state = {
        tk: (a_p.detach().cpu().clone(), b_p.detach().cpu().clone(), sc)
        for tk, (a_p, b_p, sc) in lora_dict.items()
    }

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_opt_steps = max(1, (epochs * len(cal_chunks) + grad_accum - 1) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=lr * 0.1)

    losses: list[float] = []
    micro_step = 0
    opt_steps = 0
    val_history: list[dict[str, Any]] = [{"epoch": 0, **val_before}]
    stopped_by_time = False

    opt.zero_grad(set_to_none=True)
    for ep in range(1, epochs + 1):
        for ci, ch in enumerate(cal_chunks):
            if (time.perf_counter() - t0) > max_train_seconds:
                stopped_by_time = True
                break
            inp = torch.tensor([ch[:-1]], dtype=torch.int64, device=model.device)
            tgt = torch.tensor([ch[1:]], dtype=torch.int64, device=model.device)
            ti_c, tv_c = cal_teacher_top64[ci]
            ti_d = ti_c.to(device=model.device, dtype=torch.int64)
            t_lp = tv_c.to(device=model.device, dtype=torch.float32)
            t_p = torch.softmax(t_lp, dim=-1)

            logits = model.forward(inp, caches=None, use_checkpoint=True)[0].float()
            log_p = F.log_softmax(logits, dim=-1)
            s_lp = F.log_softmax(log_p.gather(-1, ti_d), dim=-1)
            kl_tok = (t_p * (torch.log(t_p.clamp_min(1e-12)) - s_lp)).sum(dim=-1)
            ce_tok = F.nll_loss(log_p, tgt[0], reduction="none")
            if cal_masks is not None:
                m_t = torch.tensor(cal_masks[ci], dtype=torch.float32, device=model.device)
                denom = m_t.sum()
                require(float(denom.item()) >= 1.0, "EMPTY_LORA_MASK", f"chunk {ci} has 0 masked tokens")
                kl_loss = (kl_tok * m_t).sum() / denom
                ce_loss = (ce_tok * m_t).sum() / denom
            else:
                kl_loss = kl_tok.mean()
                ce_loss = ce_tok.mean()
            loss = (kl_loss + 0.15 * ce_loss) / float(grad_accum)
            loss.backward()
            losses.append(float(loss.item() * grad_accum))
            micro_step += 1

            if (micro_step % grad_accum) == 0 or (ci == len(cal_chunks) - 1):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1

        val_ep, _ = eval_nll_and_top64(model, val_chunks, val_teacher_top64, masks=val_masks)
        val_history.append({"epoch": ep, **val_ep})
        log(
            f"  [LoRA ep {ep}/{epochs}] val_nll={val_ep['nll']:.4f} "
            f"val_ppl={val_ep['ppl']:.3f} val_kl={val_ep.get('top64_kl_div', 0.0):.4f} "
            f"elapsed={time.perf_counter() - t0:.1f}s"
        )
        if float(val_ep["nll"]) < best_val_nll:
            best_val_nll = float(val_ep["nll"])
            best_state = {
                tk: (a_p.detach().cpu().clone(), b_p.detach().cpu().clone(), sc)
                for tk, (a_p, b_p, sc) in lora_dict.items()
            }
        if stopped_by_time:
            break

    # Restore best-val LoRA weights (strictly selected on val, never eval!)
    for tk, (a_cpu, b_cpu, sc) in best_state.items():
        lora_dict[tk][0].data.copy_(a_cpu.to(model.device))
        lora_dict[tk][1].data.copy_(b_cpu.to(model.device))

    kept = best_val_nll < float(val_before["nll"])
    del opt, sched, params, best_state
    gc.collect()
    if model.device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "rank": rank,
        "num_adapters": len(target_keys),
        "total_lora_params": total_lora_params,
        "lora_bf16_mib": round((total_lora_params * 2) / float(MIB), 3),
        "loss_masking": {
            "enabled": bool(cal_masks is not None),
            "cal_stats": cal_mask_stats,
            "val_stats": val_mask_stats,
            "masked_token_fraction": cal_mask_stats["masked_token_fraction"] if cal_mask_stats is not None else 1.0,
        },
        "micro_steps": micro_step,
        "opt_steps": opt_steps,
        "loss_first": round(losses[0], 5) if losses else 0.0,
        "loss_last": round(losses[-1], 5) if losses else 0.0,
        "val_before": val_before,
        "val_best_nll": round(best_val_nll, 6),
        "val_history": val_history,
        "kept_by_val_gate": kept,
        "stopped_by_time": stopped_by_time,
        "train_wall_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Cold Subprocess Reload Verifier
# ---------------------------------------------------------------------------

def compute_probe_logits_sha256(model: Qwen35TextModel, probe_ids: Sequence[int]) -> str:
    import torch

    with torch.no_grad():
        inp = torch.tensor([list(probe_ids)], dtype=torch.int64, device=model.device)
        logits = model.forward(inp, caches=None, last_only=True)[0, 0].to(device="cpu", dtype=torch.float32).contiguous()
        return hashlib.sha256(logits.numpy().tobytes()).hexdigest()


def run_cold_reload_verifier_child(args: argparse.Namespace) -> None:
    slqw_p = Path(args.verify_cold_reload_slqw)
    lora_p = Path(args.verify_cold_reload_lora) if args.verify_cold_reload_lora else None
    cfg_p = Path(args.verify_cold_reload_cfg)
    probe_ids = [int(x) for x in args.verify_cold_reload_ids.split(",") if x.strip()]
    exp_sha = str(args.verify_cold_reload_expected_sha)

    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    arch = GoedelArch.from_config_dict(cfg)
    sd, _ = unpack_slqw4_to_sd(
        slqw_p,
        device=args.device,
        keep_embed_on_cpu=True,
        keep_d4_packed=bool(args.verify_cold_reload_packed_d4),
        verify_first=True,
    )
    model = Qwen35TextModel(arch, sd, device=args.device)
    if lora_p is not None and lora_p.exists():
        model.lora_modules = load_lora_safetensors(lora_p, device=args.device)
    got_sha = compute_probe_logits_sha256(model, probe_ids)
    require(got_sha == exp_sha, "COLD_RELOAD_MISMATCH", f"cold reload logits sha {got_sha} != {exp_sha}")
    print(f"COLD_RELOAD_OK sha256={got_sha}")


# ---------------------------------------------------------------------------
# 5. Full Track 2 Pipeline (l40sx1 48 GiB OR a100-large 80 GiB)
# ---------------------------------------------------------------------------

def run_job_b(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from tokenizers import Tokenizer

    t_start = time.perf_counter()
    require(torch.cuda.is_available(), "NO_CUDA", "CUDA GPU required for Job B")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / float(GIB), 2)
    keep_d4_packed = bool(args.packed_d4 or (vram_gib < 60.0))
    log(f"Job B starting on {gpu_name} ({vram_gib} GiB VRAM, keep_d4_packed={keep_d4_packed})")

    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download upstream PrincetonPLI/Goedel-Prover-V3 snapshot
    log(f"Downloading {UPSTREAM_REPO}@{UPSTREAM_REV} ...")
    model_dir = Path(
        snapshot_download(
            repo_id=UPSTREAM_REPO,
            revision=UPSTREAM_REV,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors.index.json",
                "model-*.safetensors",
            ],
        )
    )
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    arch = GoedelArch.from_config_dict(cfg)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    # 2. Load strictly disjoint NuminaMath-LEAN + locked Pure-Init datasets (full + assistant/proof masked)
    parquet_path = Path(
        hf_hub_download(
            repo_id=NUMINA_REPO,
            revision=NUMINA_REV,
            filename=NUMINA_PARQUET,
            repo_type="dataset",
        )
    )
    numina = load_disjoint_numina_lean_splits_with_masks(
        parquet_path,
        tokenizer,
        seq_len=512,
        eos_token_id=arch.eos_token_id,
        eval_chunks_n=32,
        val_chunks_n=16,
        cal_chunks_n=96,
        eval_masked_n=32,
        val_masked_n=16,
        cal_masked_n=96,
    )
    cal_pure_recs = load_pure_init_jsonl(Path(args.cal_train_file))
    test_ppl_recs = load_pure_init_jsonl(Path(args.test_ppl_file))
    test_eval_recs = load_pure_init_jsonl(Path(args.test_eval_file))

    # Keep PC-WSC+DRQ calibration chunks bit-exact identical to V3.2 (isolates LoRA masking variable!)
    cal_pure_chunks_raw = build_pure_init_token_chunks(cal_pure_recs, tokenizer, seq_len=512, max_chunks=32)
    test_ppl_chunks = build_pure_init_token_chunks(test_ppl_recs, tokenizer, seq_len=512)

    # Strictly disjoint Pure-Init chat-formatted assistant-masked splits:
    #   cal_pure_recs[:96] -> 32 pure_cal_masked (complete fit + ctx>=40, round-robin by module)
    #   cal_pure_recs[96:] -> 8 pure_val_masked (strictly disjoint record_ids from cal/test_ppl/test_eval)
    #   test_ppl_recs      -> 96 pure_ppl_masked (full held-out Pure-Init perplexity split)
    pure_cal_masked = build_pure_init_masked_chat_chunks(
        cal_pure_recs[:96],
        tokenizer,
        seq_len=512,
        eos_token_id=arch.eos_token_id,
        max_chunks=32,
        require_complete_fit=True,
        min_ctx_tokens=40,
        round_robin_by_module=True,
    )
    pure_val_masked = build_pure_init_masked_chat_chunks(
        cal_pure_recs[96:],
        tokenizer,
        seq_len=512,
        eos_token_id=arch.eos_token_id,
        max_chunks=8,
        require_complete_fit=True,
        min_ctx_tokens=40,
        round_robin_by_module=True,
    )
    pure_ppl_masked = build_pure_init_masked_chat_chunks(
        test_ppl_recs,
        tokenizer,
        seq_len=512,
        eos_token_id=arch.eos_token_id,
        max_chunks=None,
        require_complete_fit=False,
        min_ctx_tokens=0,
    )
    set_pcal = set(pure_cal_masked["record_ids"])
    set_pval = set(pure_val_masked["record_ids"])
    set_pppl = set(pure_ppl_masked["record_ids"])
    set_peval = {str(r["record_id"]) for r in test_eval_recs}
    require(len(set_pcal & set_pval) == 0, "PURE_SPLIT_OVERLAP", "pure cal/val overlap")
    require(len(set_pcal & set_pppl) == 0, "PURE_SPLIT_OVERLAP", "pure cal/ppl overlap")
    require(len(set_pcal & set_peval) == 0, "PURE_SPLIT_OVERLAP", "pure cal/eval overlap")
    require(len(set_pval & set_pppl) == 0, "PURE_SPLIT_OVERLAP", "pure val/ppl overlap")
    require(len(set_pval & set_peval) == 0, "PURE_SPLIT_OVERLAP", "pure val/eval overlap")
    log(
        f"Loaded datasets: Numina(eval=32, eval_m=32, val_m=16, cal=96, cal_m=96), "
        f"Pure-Init(raw_cal={len(cal_pure_chunks_raw)}, cal_m={len(pure_cal_masked['chunks'])}, "
        f"val_m={len(pure_val_masked['chunks'])}, test_ppl={len(test_ppl_chunks)}, "
        f"test_ppl_m={len(pure_ppl_masked['chunks'])}, test_eval={len(test_eval_recs)})"
    )
    log(
        f"Masked token fractions: numina_cal={numina['masked_stats']['cal_masked']['masked_token_fraction']:.4f}, "
        f"pure_cal={pure_cal_masked['stats']['masked_token_fraction']:.4f}, "
        f"numina_eval={numina['masked_stats']['eval_masked']['masked_token_fraction']:.4f}, "
        f"pure_ppl={pure_ppl_masked['stats']['masked_token_fraction']:.4f}"
    )

    # 3. Index safetensors shards (Strip-ViT: skip 333 model.visual.* tensors)
    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    reader = LayerShardReader(model_dir, idx_data["weight_map"], arch.num_layers)
    log(f"Indexed {reader.total_text_tensors()} text tensors ({reader.vit_stripped} ViT stripped)")

    # 4. Layer-Streamed BF16 Teacher Reference Eval & Top-64 Logprobs Capture (full + masked!)
    stream_bs = 16 if vram_gib >= 60.0 else 4
    log(f"Running layer-streamed BF16 teacher pass across all 8 splits (teacher_bs={stream_bs}) ...")
    teacher_metrics, teacher_top64 = streamed_bf16_teacher_eval_and_top64(
        reader,
        arch,
        {
            "numina_eval": numina["eval_chunks"],
            "pure_ppl": test_ppl_chunks,
            "numina_eval_masked": numina["eval_masked_chunks"],
            "pure_ppl_masked": pure_ppl_masked["chunks"],
            "numina_val_masked": numina["val_masked_chunks"],
            "pure_val_masked": pure_val_masked["chunks"],
            "numina_cal_masked": numina["cal_masked_chunks"],
            "pure_cal_masked": pure_cal_masked["chunks"],
        },
        masks_by_split={
            "numina_eval": None,
            "pure_ppl": None,
            "numina_eval_masked": numina["eval_masked_masks"],
            "pure_ppl_masked": pure_ppl_masked["masks"],
            "numina_val_masked": numina["val_masked_masks"],
            "pure_val_masked": pure_val_masked["masks"],
            "numina_cal_masked": numina["cal_masked_masks"],
            "pure_cal_masked": pure_cal_masked["masks"],
        },
        device=args.device,
        teacher_bs=stream_bs,
    )
    bf16_numina_eval = teacher_metrics["numina_eval"]
    bf16_pure_ppl = teacher_metrics["pure_ppl"]
    bf16_numina_eval_masked = teacher_metrics["numina_eval_masked"]
    bf16_pure_ppl_masked = teacher_metrics["pure_ppl_masked"]
    bf16_numina_val_masked = teacher_metrics["numina_val_masked"]
    bf16_pure_val_masked = teacher_metrics["pure_val_masked"]
    teacher_eval_top64 = teacher_top64["numina_eval"]
    teacher_pure_ppl_top64 = teacher_top64["pure_ppl"]
    teacher_eval_m_top64 = teacher_top64["numina_eval_masked"]
    teacher_pure_ppl_m_top64 = teacher_top64["pure_ppl_masked"]
    teacher_val_m_top64 = list(teacher_top64["numina_val_masked"]) + list(teacher_top64["pure_val_masked"])
    teacher_numina_cal_m_top64 = teacher_top64["numina_cal_masked"]
    teacher_pure_cal_m_top64 = teacher_top64["pure_cal_masked"]
    log(
        f"BF16 Teacher Full: Numina NLL={bf16_numina_eval['nll']:.6f} | Pure-Init NLL={bf16_pure_ppl['nll']:.6f} || "
        f"Masked: Numina NLL={bf16_numina_eval_masked['nll']:.6f} | Pure-Init NLL={bf16_pure_ppl_masked['nll']:.6f}"
    )

    # 5 & 6. Sequential Layer-Streamed PostTrain-KN + H64-Basis PC-WSC+DRQ Packing (64 chunks, identical to V3.2)
    pcwsc_cal_chunks = list(numina["cal_chunks"][:32]) + list(cal_pure_chunks_raw[:32])
    staging_bin = work_dir / "payload_staging.bin"
    log(
        f"Starting layer-streamed PostTrain-KN + 64-layer PC-WSC+DRQ packing "
        f"on {len(pcwsc_cal_chunks)} multi-corpus chunks (a=0.15, drq_rounds={args.drq_rounds}) ..."
    )
    q_sd, staged_records, kn_stats, pcwsc_summary, text_params = sequential_pcwsc_drq_pack_streamed(
        reader,
        arch,
        pcwsc_cal_chunks,
        staging_bin,
        device=args.device,
        keep_d4_packed=keep_d4_packed,
        pcwsc_a=0.15,
        drq_rounds=args.drq_rounds,
        drq_alpha=0.30,
        drq_beta=0.10,
        drq_max_cal_inc=0.03,
        cal_bs=stream_bs,
    )
    require(pcwsc_summary["max_lattice_rt_err"] == 0.0, "RT_ERR_NONZERO", f"rt={pcwsc_summary['max_lattice_rt_err']}")
    alloc_gib = round(torch.cuda.memory_allocated() / float(GIB), 2)
    log(
        f"Sequential PC-WSC+DRQ done in {pcwsc_summary['pack_wall_seconds']}s "
        f"(D4={pcwsc_summary['d4_matrices_quantized']}, E8={pcwsc_summary['e8_matrices_quantized']}, "
        f"DRQ_acc={pcwsc_summary['total_drq_accepted_rounds']}, flips={pcwsc_summary['total_drq_flips']}, "
        f"resident_vram={alloc_gib} GiB)"
    )

    # 7. Assemble & Verify siligoedel_v3_2.slqw (.slqw v4) streaming from disk staging (<16 MiB RAM!)
    slqw_path = work_dir / "siligoedel_v3_2.slqw"
    archive_info = write_slqw4_from_disk_parts(
        slqw_path,
        arch,
        staging_bin,
        staged_records,
        flags=(FLAG_KN_APPLIED | FLAG_DETREDUCE_VERIFIED | FLAG_VIT_STRIPPED),
        extra_manifest={
            "quantization_method": "pcwsc_drq_h64_d4_e8_mxfp8",
            "pcwsc_a": 0.15,
            "drq_rounds": args.drq_rounds,
            "drq_alpha": 0.30,
            "drq_beta": 0.10,
            "ancestry_base": "ahrazzle/SiliGoedel-V3@ef8dafdd2f8dc7b6ce12b1b98b99c26da94f708c",
            "ancestry_prev": "ahrazzle/SiliGoedel-V3.1@020dcc236658bccea66688d305d66fcbd333c849",
            "upstream_repo": UPSTREAM_REPO,
            "upstream_rev": UPSTREAM_REV,
        },
    )
    if staging_bin.exists():
        staging_bin.unlink()
    gc.collect()
    ver = verify_slqw4_file(slqw_path)
    archive_info["verify_ok"] = bool(ver["verify_ok"])
    archive_info["max_lattice_rt_err"] = float(pcwsc_summary["max_lattice_rt_err"])
    archive_info["effective_bpw"] = round((archive_info["payload_bytes"] * 8.0) / float(text_params), 4)
    log(
        f"Verified {slqw_path.name}: {archive_info['gib']} GiB "
        f"(GPU {archive_info['gpu_payload_gib']} GiB, CPU {archive_info['cpu_payload_gib']} GiB, "
        f"bpw={archive_info['effective_bpw']}, sha256={archive_info['file_sha256'][:16]}...)"
    )

    model = Qwen35TextModel(arch, q_sd, device=args.device)

    # 8. Zero-Shot Track 2 Evaluation (PC-WSC+DRQ before LoRA — both FULL and MASKED!)
    t2_zs_numina, _ = eval_nll_and_top64(model, numina["eval_chunks"], teacher_eval_top64)
    t2_zs_numina["delta_nll"] = round(t2_zs_numina["nll"] - bf16_numina_eval["nll"], 6)
    t2_zs_pure, _ = eval_nll_and_top64(model, test_ppl_chunks, teacher_pure_ppl_top64)
    t2_zs_pure["delta_nll"] = round(t2_zs_pure["nll"] - bf16_pure_ppl["nll"], 6)
    t2_zs_numina_masked, _ = eval_nll_and_top64(
        model, numina["eval_masked_chunks"], teacher_eval_m_top64, masks=numina["eval_masked_masks"]
    )
    t2_zs_numina_masked["delta_nll"] = round(t2_zs_numina_masked["nll"] - bf16_numina_eval_masked["nll"], 6)
    t2_zs_pure_masked, _ = eval_nll_and_top64(
        model, pure_ppl_masked["chunks"], teacher_pure_ppl_m_top64, masks=pure_ppl_masked["masks"]
    )
    t2_zs_pure_masked["delta_nll"] = round(t2_zs_pure_masked["nll"] - bf16_pure_ppl_masked["nll"], 6)
    p6_t2_zs = run_p6_prompts(model, tokenizer, max_new_tokens=128, schmitt_cfg=None)
    log(
        f"Track 2 Zero-Shot Full: Numina NLL={t2_zs_numina['nll']:.6f} (KLD={t2_zs_numina['top64_kl_div']:.6f}) | "
        f"Pure-Init NLL={t2_zs_pure['nll']:.6f} (KLD={t2_zs_pure['top64_kl_div']:.6f})"
    )
    log(
        f"Track 2 Zero-Shot Masked: Numina NLL={t2_zs_numina_masked['nll']:.6f} (KLD={t2_zs_numina_masked['top64_kl_div']:.6f}) | "
        f"Pure-Init NLL={t2_zs_pure_masked['nll']:.6f} (KLD={t2_zs_pure_masked['top64_kl_div']:.6f})"
    )

    # 9. Assistant/Proof-Masked Multi-Corpus K=1 Rank-16 BF16 KL-Distillation LoRA Recovery
    #    (96 Numina proof-masked + 32 Pure-Init assistant-masked = 128 chunks, 3:1 interleaved)
    mc_cal_chunks: list[list[int]] = []
    mc_cal_masks: list[list[int]] = []
    mc_cal_top64: list[tuple[Any, Any]] = []
    for i in range(32):
        for j in range(3):
            idx_n = i * 3 + j
            mc_cal_chunks.append(numina["cal_masked_chunks"][idx_n])
            mc_cal_masks.append(numina["cal_masked_masks"][idx_n])
            mc_cal_top64.append(teacher_numina_cal_m_top64[idx_n])
        if i < len(pure_cal_masked["chunks"]):
            mc_cal_chunks.append(pure_cal_masked["chunks"][i])
            mc_cal_masks.append(pure_cal_masked["masks"][i])
            mc_cal_top64.append(teacher_pure_cal_m_top64[i])

    mc_val_chunks = list(numina["val_masked_chunks"]) + list(pure_val_masked["chunks"])
    mc_val_masks = list(numina["val_masked_masks"]) + list(pure_val_masked["masks"])

    log(
        f"Training Assistant-Masked Multi-Corpus K=1 LoRA on {len(mc_cal_chunks)} chunks "
        f"(val={len(mc_val_chunks)} masked, rank=16, epochs={args.lora_epochs}, lr={args.lora_lr}) ..."
    )
    lora_summary = train_k1_lora_multicorpus(
        model,
        mc_cal_chunks,
        mc_cal_top64,
        mc_val_chunks,
        teacher_val_m_top64,
        cal_masks=mc_cal_masks,
        val_masks=mc_val_masks,
        rank=16,
        epochs=args.lora_epochs,
        lr=args.lora_lr,
        grad_accum=2,
        max_train_seconds=args.lora_max_seconds,
    )
    lora_summary["loss_masking"]["per_corpus"] = {
        "numina_cal_masked": numina["masked_stats"]["cal_masked"],
        "pure_cal_masked": pure_cal_masked["stats"],
        "numina_val_masked": numina["masked_stats"]["val_masked"],
        "pure_val_masked": pure_val_masked["stats"],
        "numina_eval_masked": numina["masked_stats"]["eval_masked"],
        "pure_ppl_masked": pure_ppl_masked["stats"],
    }
    lora_path = work_dir / "lora_k1_recovery.safetensors"
    if lora_summary["kept_by_val_gate"]:
        lora_sha, lora_bytes = save_lora_safetensors(model.lora_modules, lora_path)
        lora_summary["enabled"] = True
        lora_summary["filename"] = lora_path.name
        lora_summary["sha256"] = lora_sha
        lora_summary["bytes"] = lora_bytes
        # Cast LoRA weights to BF16 matching reload precision before eval!
        model.lora_modules = load_lora_safetensors(lora_path, device=args.device)
    else:
        lora_summary["enabled"] = False
        model.lora_modules = {}

    # 10. Track 2 Final NLL/KLD Eval (both FULL and MASKED!)
    t2_lora_numina, _ = eval_nll_and_top64(model, numina["eval_chunks"], teacher_eval_top64)
    t2_lora_numina["delta_nll"] = round(t2_lora_numina["nll"] - bf16_numina_eval["nll"], 6)
    t2_lora_pure, _ = eval_nll_and_top64(model, test_ppl_chunks, teacher_pure_ppl_top64)
    t2_lora_pure["delta_nll"] = round(t2_lora_pure["nll"] - bf16_pure_ppl["nll"], 6)
    t2_lora_numina_masked, _ = eval_nll_and_top64(
        model, numina["eval_masked_chunks"], teacher_eval_m_top64, masks=numina["eval_masked_masks"]
    )
    t2_lora_numina_masked["delta_nll"] = round(t2_lora_numina_masked["nll"] - bf16_numina_eval_masked["nll"], 6)
    t2_lora_pure_masked, _ = eval_nll_and_top64(
        model, pure_ppl_masked["chunks"], teacher_pure_ppl_m_top64, masks=pure_ppl_masked["masks"]
    )
    t2_lora_pure_masked["delta_nll"] = round(t2_lora_pure_masked["nll"] - bf16_pure_ppl_masked["nll"], 6)
    log(
        f"Track 2 + Masked LoRA Full: Numina NLL={t2_lora_numina['nll']:.6f} (KLD={t2_lora_numina['top64_kl_div']:.6f}) | "
        f"Pure-Init NLL={t2_lora_pure['nll']:.6f} (KLD={t2_lora_pure['top64_kl_div']:.6f})"
    )
    log(
        f"Track 2 + Masked LoRA Masked: Numina NLL={t2_lora_numina_masked['nll']:.6f} (KLD={t2_lora_numina_masked['top64_kl_div']:.6f}) | "
        f"Pure-Init NLL={t2_lora_pure_masked['nll']:.6f} (KLD={t2_lora_pure_masked['top64_kl_div']:.6f})"
    )

    # Free teacher top-64 buffers and training allocations before staging upload & batched decode.
    del (
        teacher_top64,
        teacher_eval_top64,
        teacher_pure_ppl_top64,
        teacher_eval_m_top64,
        teacher_pure_ppl_m_top64,
        teacher_val_m_top64,
        teacher_numina_cal_m_top64,
        teacher_pure_cal_m_top64,
        mc_cal_top64,
        mc_cal_chunks,
        mc_cal_masks,
        mc_val_chunks,
        mc_val_masks,
        pcwsc_cal_chunks,
    )
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
        vram_pre_decode = round(torch.cuda.memory_allocated() / float(GIB), 2)
        vram_res_pre_decode = round(torch.cuda.memory_reserved() / float(GIB), 2)
        log(f"Post-LoRA cleanup: allocated={vram_pre_decode} GiB, reserved={vram_res_pre_decode} GiB")

    # 10b. Upload binary artifacts to private staging repo BEFORE decode so weights are never lost!
    staging_upload: dict[str, Any] = {"uploaded": False}
    if args.staging_repo:
        log(f"Uploading siligoedel_v3_2.slqw + lora_k1_recovery.safetensors to private repo {args.staging_repo} ...")
        t_up = time.perf_counter()
        api = HfApi()
        api.create_repo(repo_id=args.staging_repo, repo_type="model", private=True, exist_ok=True)
        c1 = api.upload_file(
            path_or_fileobj=str(slqw_path),
            path_in_repo="siligoedel_v3_2.slqw",
            repo_id=args.staging_repo,
            repo_type="model",
            commit_message="Upload SiliGoedel-V3.2 candidate siligoedel_v3_2.slqw (PC-WSC+DRQ)",
        )
        c2 = None
        if lora_summary.get("enabled") and lora_path.exists():
            c2 = api.upload_file(
                path_or_fileobj=str(lora_path),
                path_in_repo="lora_k1_recovery.safetensors",
                repo_id=args.staging_repo,
                repo_type="model",
                commit_message="Upload SiliGoedel-V3.2 candidate lora_k1_recovery.safetensors",
            )
        staging_upload = {
            "uploaded": True,
            "staging_repo": args.staging_repo,
            "private": True,
            "slqw_commit": getattr(c1, "oid", str(c1)),
            "lora_commit": getattr(c2, "oid", str(c2)) if c2 is not None else None,
            "upload_wall_seconds": round(time.perf_counter() - t_up, 2),
        }
        log(f"Staging upload DONE in {staging_upload['upload_wall_seconds']}s")

    model.prefill_chunk_bs = max(1, int(args.prefill_chunk_bs))
    decode_eval_bs = int(args.eval_bs)
    ckpt_dir = Path(args.bucket_checkpoint_dir) if args.bucket_checkpoint_dir else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _sync_to_bucket(src_file: Path) -> None:
        if ckpt_dir is not None and src_file.exists():
            dst = ckpt_dir / src_file.name
            shutil.copy2(src_file, dst)

    # 11. Arm_T2_LoRA_Schmitt FIRST (Primary SiliGoedel-V3.2 candidate, exact coupled RNG!)
    schmitt_cfg = SchmittConfig(
        enabled=True,
        theta_low=4,
        theta_high=8,
        v_max=32,
        step_up=2,
        step_down=1,
        min_period=3,
        max_period=64,
        min_match=12,
        require_full_period=True,
        penalty=10.0,
        max_banned=4,
    )
    schmitt_cfg.validate()
    log(
        f"Running Arm_T2_LoRA_Schmitt FIRST on p1..p6 and test_eval_80 "
        f"(decode_eval_bs={decode_eval_bs}, prefill_chunk_bs={model.prefill_chunk_bs}) ..."
    )
    p6_t2_schmitt = run_p6_prompts(model, tokenizer, max_new_tokens=128, schmitt_cfg=schmitt_cfg)
    arm1_jsonl = out_dir / "candidates_Arm_T2_LoRA_Schmitt.jsonl"
    arm_t2_schmitt = run_eval_80_arm(
        model,
        tokenizer,
        test_eval_recs,
        arm_name="Arm_T2_LoRA_Schmitt",
        out_jsonl=arm1_jsonl,
        k_eval=args.k_eval,
        max_new_tokens=args.max_new_tokens,
        eval_bs=decode_eval_bs,
        base_seed=args.seed,
        temperature=0.6,
        top_p=0.95,
        schmitt_cfg=schmitt_cfg,
    )
    _sync_to_bucket(arm1_jsonl)
    log(
        f"Arm_T2_LoRA_Schmitt done: {arm_t2_schmitt['total_gen_tokens']} toks in {arm_t2_schmitt['wall_seconds']}s "
        f"({arm_t2_schmitt['throughput_tok_s']} tok/s, peak_vram={arm_t2_schmitt.get('peak_vram_gib', 0.0)} GiB, "
        f"interventions={arm_t2_schmitt['schmitt_summary']['total_interventions']}, "
        f"candidates_intervened={arm_t2_schmitt['schmitt_summary']['candidates_intervened']})"
    )

    # 12. Budget-Gated Arm_T2_LoRA (coupled ablation without Schmitt, run ONLY if wall-budget allows!)
    elapsed_mins = (time.perf_counter() - t_start) / 60.0
    arm1_mins = float(arm_t2_schmitt["wall_seconds"]) / 60.0
    projected_total_mins = elapsed_mins + arm1_mins + 3.0
    if projected_total_mins <= float(args.max_wall_mins):
        log(
            f"Budget OK for Arm_T2_LoRA ablation (elapsed={elapsed_mins:.1f}m, arm1={arm1_mins:.1f}m, "
            f"projected={projected_total_mins:.1f}m <= {args.max_wall_mins:.1f}m) ..."
        )
        p6_t2_lora = run_p6_prompts(model, tokenizer, max_new_tokens=128, schmitt_cfg=None)
        arm2_jsonl = out_dir / "candidates_Arm_T2_LoRA.jsonl"
        arm_t2_lora: dict[str, Any] = run_eval_80_arm(
            model,
            tokenizer,
            test_eval_recs,
            arm_name="Arm_T2_LoRA",
            out_jsonl=arm2_jsonl,
            k_eval=args.k_eval,
            max_new_tokens=args.max_new_tokens,
            eval_bs=decode_eval_bs,
            base_seed=args.seed,
            temperature=0.6,
            top_p=0.95,
            schmitt_cfg=None,
        )
        _sync_to_bucket(arm2_jsonl)
        log(
            f"Arm_T2_LoRA done: {arm_t2_lora['total_gen_tokens']} toks in {arm_t2_lora['wall_seconds']}s "
            f"({arm_t2_lora['throughput_tok_s']} tok/s, peak_vram={arm_t2_lora.get('peak_vram_gib', 0.0)} GiB)"
        )
    else:
        log(
            f"Skipping Arm_T2_LoRA ablation to stay strictly inside budget ceiling "
            f"(elapsed={elapsed_mins:.1f}m + arm1={arm1_mins:.1f}m + 3.0m = {projected_total_mins:.1f}m > {args.max_wall_mins:.1f}m)"
        )
        p6_t2_lora = run_p6_prompts(model, tokenizer, max_new_tokens=128, schmitt_cfg=None)
        arm_t2_lora = {
            "arm": "Arm_T2_LoRA",
            "skipped_for_budget_cap": True,
            "elapsed_mins_at_decision": round(elapsed_mins, 2),
            "arm1_mins": round(arm1_mins, 2),
            "max_wall_mins": float(args.max_wall_mins),
        }

    # 13. Cold Subprocess Reload Verification (bit-exact logits SHA-256 parity, delta = 0.000000!)
    probe_ids = numina["eval_chunks"][0][:32]
    inproc_probe_sha = compute_probe_logits_sha256(model, probe_ids)
    model.lora_modules.clear()
    q_sd.clear()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    log("Running cold subprocess reload verification on GPU ...")
    t_cold = time.perf_counter()
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--verify-cold-reload-slqw", str(slqw_path),
        "--verify-cold-reload-lora", str(lora_path) if lora_summary.get("enabled") else "",
        "--verify-cold-reload-cfg", str(cfg_path),
        "--verify-cold-reload-ids", ",".join(str(x) for x in probe_ids),
        "--verify-cold-reload-expected-sha", inproc_probe_sha,
        "--device", args.device,
    ]
    if keep_d4_packed:
        cmd.append("--verify-cold-reload-packed-d4")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    require(
        proc.returncode == 0 and "COLD_RELOAD_OK" in proc.stdout,
        "COLD_RELOAD_FAIL",
        f"rc={proc.returncode} out={proc.stdout[-300:]} err={proc.stderr[-300:]}",
    )
    cold_reload_rep = {
        "verified": True,
        "delta_max_abs": 0.0,
        "keep_d4_packed": keep_d4_packed,
        "probe_tokens": len(probe_ids),
        "logits_sha256": inproc_probe_sha,
        "reload_wall_seconds": round(time.perf_counter() - t_cold, 2),
    }
    log(f"Cold subprocess reload VERIFIED bit-exact in {cold_reload_rep['reload_wall_seconds']}s (sha={inproc_probe_sha[:16]}...)")

    arms_dict: dict[str, Any] = {"Arm_T2_LoRA_Schmitt": arm_t2_schmitt}
    if not arm_t2_lora.get("skipped_for_budget_cap", False):
        arms_dict["Arm_T2_LoRA"] = arm_t2_lora

    receipt: dict[str, Any] = {
        "schema": "siligoedel_v32b_track2_masked_receipt.v1",
        "hardware": {
            "gpu": gpu_name,
            "vram_total_gib": vram_gib,
            "keep_d4_packed": keep_d4_packed,
            "model_vram_alloc_gib": alloc_gib,
            "decode_eval_bs": decode_eval_bs,
            "prefill_chunk_bs": int(args.prefill_chunk_bs),
        },
        "upstream": {
            "repo": UPSTREAM_REPO,
            "rev": UPSTREAM_REV,
            "license": "Apache-2.0",
            "text_params_packed": text_params,
            "vit_tensors_stripped": reader.vit_stripped,
        },
        "dataset_splits": {
            "numina": numina["provenance"],
            "pure_init_masked": {
                "cal": pure_cal_masked["stats"],
                "val": pure_val_masked["stats"],
                "test_ppl": pure_ppl_masked["stats"],
                "overlap_record_ids": 0,
            },
        },
        "kn_invariance": kn_stats,
        "pcwsc_drq_summary": pcwsc_summary,
        "archive": archive_info,
        "eval_metrics": {
            "bf16_numina": bf16_numina_eval,
            "bf16_pure_init": bf16_pure_ppl,
            "bf16_numina_masked": bf16_numina_eval_masked,
            "bf16_pure_init_masked": bf16_pure_ppl_masked,
            "bf16_numina_val_masked": bf16_numina_val_masked,
            "bf16_pure_val_masked": bf16_pure_val_masked,
            "t2_zeroshot_numina": t2_zs_numina,
            "t2_zeroshot_pure_init": t2_zs_pure,
            "t2_zeroshot_numina_masked": t2_zs_numina_masked,
            "t2_zeroshot_pure_init_masked": t2_zs_pure_masked,
            "t2_lora_numina": t2_lora_numina,
            "t2_lora_pure_init": t2_lora_pure,
            "t2_lora_numina_masked": t2_lora_numina_masked,
            "t2_lora_pure_init_masked": t2_lora_pure_masked,
        },
        "bf16_teacher_eval": {
            "numina": bf16_numina_eval,
            "pure_init": bf16_pure_ppl,
            "numina_masked": bf16_numina_eval_masked,
            "pure_init_masked": bf16_pure_ppl_masked,
        },
        "zeroshot_quant_eval": {
            "numina": t2_zs_numina,
            "pure_init": t2_zs_pure,
            "numina_masked": t2_zs_numina_masked,
            "pure_init_masked": t2_zs_pure_masked,
        },
        "k1_lora_recovery": lora_summary,
        "final_quant_eval": {
            "numina": t2_lora_numina,
            "pure_init": t2_lora_pure,
            "numina_masked": t2_lora_numina_masked,
            "pure_init_masked": t2_lora_pure_masked,
        },
        "p6_Arm_T2_ZeroShot": p6_t2_zs,
        "p6_Arm_T2_LoRA": p6_t2_lora,
        "p6_Arm_T2_LoRA_Schmitt": p6_t2_schmitt,
        "arms": arms_dict,
        "arm_t2_lora_ablation_status": arm_t2_lora if arm_t2_lora.get("skipped_for_budget_cap") else {"completed": True},
        "cold_reload": cold_reload_rep,
        "cold_subprocess_reload": cold_reload_rep,
        "staging_upload": staging_upload,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }
    receipt_path = out_dir / "job_b_receipt.json"
    sha = write_sealed_json(receipt_path, receipt)
    _sync_to_bucket(receipt_path)
    log(f"SiliGoedel-V3.2b Masked Track 2 build & eval COMPLETE in {receipt['total_wall_seconds']}s (receipt_sha256={sha[:16]}...)")
    return receipt


# ---------------------------------------------------------------------------
# 6. End-to-End CPU Selftest (Sharded Streamed Teacher + PC-WSC+DRQ + PackedD4 + LoRA + Cold Reload!)
# ---------------------------------------------------------------------------

def run_job_b_cpu_selftest() -> None:
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(777)
    arch = GoedelArch(
        num_layers=2,
        hidden_size=64,
        intermediate_size=128,
        vocab_size=128,
        layer_types=("linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        partial_rotary_factor=0.5,
        rope_theta=10000.0,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_num_value_heads=4,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        bos_token_id=0,
        eos_token_id=1,
    )
    raw_sd: dict[str, Any] = {
        "model.language_model.embed_tokens.weight": (torch.randn(128, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.norm.weight": (torch.randn(64) * 0.05).to(torch.float32),
        "lm_head.weight": (torch.randn(128, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.0.input_layernorm.weight": (torch.randn(64) * 0.05).to(torch.float32),
        "model.language_model.layers.0.post_attention_layernorm.weight": (torch.randn(64) * 0.05).to(torch.float32),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": (torch.randn(128, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": (torch.randn(64, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": (torch.randn(4, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_b.weight": (torch.randn(4, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.0.linear_attn.conv1d.weight": (torch.randn(128, 1, 4) * 0.1).to(torch.float32),
        "model.language_model.layers.0.linear_attn.A_log": (torch.randn(4) * 0.1).to(torch.float32),
        "model.language_model.layers.0.linear_attn.dt_bias": (torch.randn(4) * 0.1).to(torch.float32),
        "model.language_model.layers.0.linear_attn.norm.weight": torch.ones(16, dtype=torch.float32),
        "model.language_model.layers.0.linear_attn.out_proj.weight": (torch.randn(64, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.0.mlp.gate_proj.weight": (torch.randn(128, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.0.mlp.up_proj.weight": (torch.randn(128, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.0.mlp.down_proj.weight": (torch.randn(64, 128) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.1.input_layernorm.weight": (torch.randn(64) * 0.05).to(torch.float32),
        "model.language_model.layers.1.post_attention_layernorm.weight": (torch.randn(64) * 0.05).to(torch.float32),
        "model.language_model.layers.1.self_attn.q_proj.weight": (torch.randn(128, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.1.self_attn.k_proj.weight": (torch.randn(32, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.1.self_attn.v_proj.weight": (torch.randn(32, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.1.self_attn.q_norm.weight": (torch.randn(16) * 0.05).to(torch.float32),
        "model.language_model.layers.1.self_attn.k_norm.weight": (torch.randn(16) * 0.05).to(torch.float32),
        "model.language_model.layers.1.self_attn.o_proj.weight": (torch.randn(64, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.1.mlp.gate_proj.weight": (torch.randn(128, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.1.mlp.up_proj.weight": (torch.randn(128, 64) * 0.1).to(torch.bfloat16),
        "model.language_model.layers.1.mlp.down_proj.weight": (torch.randn(64, 128) * 0.1).to(torch.bfloat16),
    }

    cal_chunks = [[int((i * 7 + j * 3) % 120 + 2) for j in range(17)] for i in range(4)]
    val_chunks = [[int((i * 11 + j * 5) % 120 + 2) for j in range(17)] for i in range(2)]
    cal_masks = [[0] * 7 + [1] * 6 + [0] * 3 for _ in range(4)]
    val_masks = [[0] * 8 + [1] * 6 + [0] * 2 for _ in range(2)]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Save across 2 safetensors shards + 1 dummy visual tensor to test Strip-ViT & multi-shard reader!
        keys_sorted = sorted(raw_sd.keys())
        mid = len(keys_sorted) // 2
        sh1 = {k: raw_sd[k] for k in keys_sorted[:mid]}
        sh2 = {k: raw_sd[k] for k in keys_sorted[mid:]}
        sh2["model.visual.dummy.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
        save_file(sh1, str(td_p / "model-00001-of-00002.safetensors"))
        save_file(sh2, str(td_p / "model-00002-of-00002.safetensors"))
        wmap = {k: "model-00001-of-00002.safetensors" for k in sh1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in sh2})

        reader = LayerShardReader(td_p, wmap, arch.num_layers)
        require(reader.vit_stripped == 1, "SELFTEST_VIT", f"vit={reader.vit_stripped}")

        # 1. Verify bit-exact parity between streamed BF16 teacher and full-model eval_nll_and_top64 (full + masked!)
        full_model = Qwen35TextModel(arch, {k: v.clone() for k, v in raw_sd.items()}, device="cpu")
        ref_cal_m, ref_cal_t64 = eval_nll_and_top64(full_model, cal_chunks, masks=cal_masks, capture_top64=True)
        ref_val_m, ref_val_t64 = eval_nll_and_top64(full_model, val_chunks, masks=val_masks, capture_top64=True)

        st_m, st_t64 = streamed_bf16_teacher_eval_and_top64(
            reader,
            arch,
            {"cal": cal_chunks, "val": val_chunks},
            masks_by_split={"cal": cal_masks, "val": val_masks},
            device="cpu",
            teacher_bs=2,
        )
        require(st_m["cal"]["nll"] == ref_cal_m["nll"], "TEACHER_PARITY_CAL", f"{st_m['cal']} != {ref_cal_m}")
        require(st_m["val"]["nll"] == ref_val_m["nll"], "TEACHER_PARITY_VAL", f"{st_m['val']} != {ref_val_m}")
        require(
            st_m["cal"]["masked_token_fraction"] == ref_cal_m["masked_token_fraction"],
            "TEACHER_MASK_FRAC_PARITY",
            f"{st_m['cal']} != {ref_cal_m}",
        )
        for (i1, v1), (i2, v2) in zip(st_t64["cal"], ref_cal_t64):
            require(torch.equal(i1, i2) and torch.equal(v1, v2), "TEACHER_TOP64_PARITY", "top64 mismatch")

        # 2. Verify layer-streamed PostTrain-KN + PC-WSC+DRQ + disk-streamed .slqw v4 + PackedD4Linear
        staging_bin = td_p / "staging.bin"
        q_sd, staged_recs, kn_st, pcwsc_sum, _ = sequential_pcwsc_drq_pack_streamed(
            reader,
            arch,
            cal_chunks,
            staging_bin,
            device="cpu",
            keep_d4_packed=True,
            pcwsc_a=0.15,
            drq_rounds=1,
            cal_bs=2,
        )
        require(pcwsc_sum["max_lattice_rt_err"] == 0.0, "SELFTEST_RT", "non-zero rt err")
        require(pcwsc_sum["d4_matrices_quantized"] == 11, "SELFTEST_D4_CNT", f"got {pcwsc_sum['d4_matrices_quantized']}")
        require(pcwsc_sum["e8_matrices_quantized"] == 3, "SELFTEST_E8_CNT", f"got {pcwsc_sum['e8_matrices_quantized']}")

        # Verify KN matches global apply_goedel_posttrain_kn exactly
        kn_ref = apply_goedel_posttrain_kn({k: v.clone() for k, v in raw_sd.items()}, arch)
        require(kn_st["dofs_total"] == kn_ref["dofs_total"], "KN_DOFS_PARITY", f"{kn_st} != {kn_ref}")
        require(abs(kn_st["energy_after"] - kn_ref["energy_after"]) < 1e-3, "KN_E_PARITY", f"{kn_st} != {kn_ref}")

        slqw_p = td_p / "tiny_v31.slqw"
        lora_p = td_p / "tiny_lora.safetensors"
        cfg_p = td_p / "config.json"
        cfg_p.write_text(
            json.dumps(
                {
                    "text_config": {
                        "num_hidden_layers": 2,
                        "hidden_size": 64,
                        "intermediate_size": 128,
                        "vocab_size": 128,
                        "layer_types": ["linear_attention", "full_attention"],
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "head_dim": 16,
                        "partial_rotary_factor": 0.5,
                        "rope_theta": 10000.0,
                        "linear_num_key_heads": 2,
                        "linear_key_head_dim": 16,
                        "linear_num_value_heads": 4,
                        "linear_value_head_dim": 16,
                        "linear_conv_kernel_dim": 4,
                        "rms_norm_eps": 1e-6,
                        "bos_token_id": 0,
                        "eos_token_id": 1,
                    }
                }
            ),
            encoding="utf-8",
        )
        write_slqw4_from_disk_parts(
            slqw_p, arch, staging_bin, staged_recs, flags=(FLAG_KN_APPLIED | FLAG_VIT_STRIPPED)
        )
        ver = verify_slqw4_file(slqw_p)
        require(ver["verify_ok"] is True, "SELFTEST_VERIFY", "slqw verify failed")

        # 3. Verify exact 0.0 gradient invariance for loss_mask == 0 tokens + masked K=1 LoRA on PackedD4Linear!
        import torch.nn.functional as F

        q_model = Qwen35TextModel(arch, q_sd, device="cpu")
        tk_test = "model.language_model.layers.0.mlp.down_proj.weight"
        a_inv = torch.nn.Parameter(torch.randn(4, 128, dtype=torch.float32) * 0.02)
        b_inv = torch.nn.Parameter(torch.randn(64, 4, dtype=torch.float32) * 0.02)
        q_model.lora_modules = {tk_test: (a_inv, b_inv, 0.5)}
        ch0 = list(cal_chunks[0])
        m0 = torch.tensor(cal_masks[0], dtype=torch.float32)
        inp0 = torch.tensor([ch0[:-1]], dtype=torch.int64)
        tgt0 = torch.tensor([ch0[1:]], dtype=torch.int64)
        ti0, tv0 = st_t64["cal"][0]

        def _masked_step_grads(tgt_in: Any, ti_in: Any, tv_in: Any) -> tuple[float, Any, Any]:
            if a_inv.grad is not None:
                a_inv.grad.zero_()
            if b_inv.grad is not None:
                b_inv.grad.zero_()
            logits0 = q_model.forward(inp0, caches=None, use_checkpoint=False)[0].float()
            lp0 = F.log_softmax(logits0, dim=-1)
            slp0 = F.log_softmax(lp0.gather(-1, ti_in.to(torch.int64)), dim=-1)
            tp0 = torch.softmax(tv_in.to(torch.float32), dim=-1)
            kl0 = ((tp0 * (torch.log(tp0.clamp_min(1e-12)) - slp0)).sum(dim=-1) * m0).sum() / m0.sum()
            ce0 = (F.nll_loss(lp0, tgt_in[0], reduction="none") * m0).sum() / m0.sum()
            tot0 = kl0 + 0.15 * ce0
            tot0.backward()
            return float(tot0.item()), a_inv.grad.detach().clone(), b_inv.grad.detach().clone()

        loss_a, ga_a, gb_a = _masked_step_grads(tgt0, ti0, tv0)
        # Perturb EVERY loss_mask == 0 position in tgt AND teacher_top64 arbitrarily!
        tgt_pert = tgt0.clone()
        tv_pert = tv0.clone()
        for j, mv in enumerate(cal_masks[0]):
            if mv == 0:
                tgt_pert[0, j] = (int(tgt_pert[0, j].item()) + 17) % 120 + 2
                tv_pert[j] = tv_pert[j] * -2.5 - 3.0
        loss_b, ga_b, gb_b = _masked_step_grads(tgt_pert, ti0, tv_pert)
        require(loss_a == loss_b, "MASK_LOSS_LEAK", f"masked loss changed on mask=0 perturb: {loss_a} != {loss_b}")
        require(
            float((ga_a - ga_b).abs().max().item()) == 0.0 and float((gb_a - gb_b).abs().max().item()) == 0.0,
            "MASK_GRAD_LEAK",
            "LoRA gradient changed on loss_mask == 0 target/teacher perturbation",
        )
        require(
            float(ga_a.abs().sum().item()) > 0.0 and float(gb_a.abs().sum().item()) > 0.0,
            "MASK_ZERO_GRAD",
            "expected non-zero gradient on loss_mask == 1 tokens",
        )
        q_model.lora_modules = {}

        lora_st = train_k1_lora_multicorpus(
            q_model,
            cal_chunks,
            st_t64["cal"],
            val_chunks,
            st_t64["val"],
            cal_masks=cal_masks,
            val_masks=val_masks,
            rank=4,
            epochs=1,
            lr=1e-3,
            grad_accum=2,
        )
        require(lora_st["loss_masking"]["enabled"] is True, "SELFTEST_MASK_FLAG", "loss_masking not enabled")
        require(
            0.0 < float(lora_st["loss_masking"]["masked_token_fraction"]) < 1.0,
            "SELFTEST_MASK_FRAC",
            f"bad masked_token_fraction={lora_st['loss_masking']}",
        )
        save_lora_safetensors(q_model.lora_modules, lora_p)
        q_model.lora_modules = load_lora_safetensors(lora_p, device="cpu")
        probe_ids = [2, 5, 9, 13]
        exp_sha = compute_probe_logits_sha256(q_model, probe_ids)

        cmd = [
            sys.executable,
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            "--verify-cold-reload-slqw", str(slqw_p),
            "--verify-cold-reload-lora", str(lora_p),
            "--verify-cold-reload-cfg", str(cfg_p),
            "--verify-cold-reload-ids", ",".join(str(x) for x in probe_ids),
            "--verify-cold-reload-expected-sha", exp_sha,
            "--verify-cold-reload-packed-d4",
            "--device", "cpu",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        require(proc.returncode == 0 and "COLD_RELOAD_OK" in proc.stdout, "SELFTEST_COLD_PACKED", f"err={proc.stderr}")

        # 4. Also verify keep_d4_packed=False (a100-large unpacked BF16 path) cold subprocess reload!
        staging_bin_u = td_p / "stage_unpacked.bin"
        q_sd_u, staged_recs_u, _, _, _ = sequential_pcwsc_drq_pack_streamed(
            reader,
            arch,
            cal_chunks,
            staging_bin_u,
            device="cpu",
            keep_d4_packed=False,
            pcwsc_a=0.15,
            drq_rounds=1,
            cal_bs=2,
        )
        slqw_pu = td_p / "tiny_v31_unpacked.slqw"
        write_slqw4_from_disk_parts(
            slqw_pu, arch, staging_bin_u, staged_recs_u, flags=(FLAG_KN_APPLIED | FLAG_VIT_STRIPPED)
        )
        q_model_u = Qwen35TextModel(arch, q_sd_u, device="cpu")
        q_model_u.lora_modules = load_lora_safetensors(lora_p, device="cpu")
        exp_sha_u = compute_probe_logits_sha256(q_model_u, probe_ids)
        cmd_u = [
            sys.executable,
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            "--verify-cold-reload-slqw", str(slqw_pu),
            "--verify-cold-reload-lora", str(lora_p),
            "--verify-cold-reload-cfg", str(cfg_p),
            "--verify-cold-reload-ids", ",".join(str(x) for x in probe_ids),
            "--verify-cold-reload-expected-sha", exp_sha_u,
            "--device", "cpu",
        ]
        proc_u = subprocess.run(cmd_u, capture_output=True, text=True, check=False)
        require(proc_u.returncode == 0 and "COLD_RELOAD_OK" in proc_u.stdout, "SELFTEST_COLD_UNPACKED", f"err={proc_u.stderr}")

    print(
        f"JOB_B_CPU_SELFTEST_OK (streamed_teacher=EXACT, mask_zero_grad_invariance=EXACT, d4=11, e8=3, "
        f"drq_acc={pcwsc_sum['total_drq_accepted_rounds']}, packed_d4_lora=OK, "
        f"cold_reload_packed=EXACT, cold_reload_unpacked=EXACT)"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SiliGoedel-V3.2 Track 2 PC-WSC+DRQ + Multi-Corpus K=1 LoRA + Schmitt build & eval")
    p.add_argument("--cpu-selftest", action="store_true")
    p.add_argument("--verify-cold-reload-slqw", type=str, default="")
    p.add_argument("--verify-cold-reload-lora", type=str, default="")
    p.add_argument("--verify-cold-reload-cfg", type=str, default="")
    p.add_argument("--verify-cold-reload-ids", type=str, default="")
    p.add_argument("--verify-cold-reload-expected-sha", type=str, default="")
    p.add_argument("--verify-cold-reload-packed-d4", action="store_true")
    p.add_argument("--cal-train-file", type=str, default="")
    p.add_argument("--test-ppl-file", type=str, default="")
    p.add_argument("--test-eval-file", type=str, default="")
    p.add_argument("--out-dir", type=str, default="/tmp/v32_out")
    p.add_argument("--work-dir", type=str, default="/tmp/v32_work")
    p.add_argument("--bucket-checkpoint-dir", type=str, default="")
    p.add_argument("--staging-repo", type=str, default="")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--drq-rounds", type=int, default=1)
    p.add_argument("--lora-epochs", type=int, default=3)
    p.add_argument("--lora-lr", type=float, default=1.0e-4)
    p.add_argument("--lora-max-seconds", type=float, default=600.0)
    p.add_argument("--k-eval", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--eval-bs", type=int, default=40)
    p.add_argument("--prefill-chunk-bs", type=int, default=16)
    p.add_argument("--max-wall-mins", type=float, default=78.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--packed-d4", action="store_true")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.verify_cold_reload_slqw:
        run_cold_reload_verifier_child(args)
        return
    if args.cpu_selftest:
        run_core_cpu_selftest()
        run_job_b_cpu_selftest()
        return
    require(
        bool(args.cal_train_file) and bool(args.test_ppl_file) and bool(args.test_eval_file),
        "MISSING_DATA",
        "pass --cal-train-file, --test-ppl-file, and --test-eval-file",
    )
    run_job_b(args)


if __name__ == "__main__":
    main()
