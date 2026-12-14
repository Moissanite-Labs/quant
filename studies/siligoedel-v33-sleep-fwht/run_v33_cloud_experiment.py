#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SiliGoedel-V3.3 Cloud Experiment: Sleep-Phase Spectral Consolidation (WT-NREM/USWS)
+ Mean-Centered H64 FWHT Orthogonal DC-AC LoRA Stacked Directly on Live ahrazzle/SiliGoedel-V3.2.

Four preregistered arms on identical hardware, dataset splits, and coupled RNG:
  - Arm 0 (Arm_V32_Anchor_Repro): Exact live ahrazzle/SiliGoedel-V3.2 cold-reloaded + Schmitt.
  - Arm 1 (Arm_V32_SNREM_USWS): Zero-training WT-NREM smooth consolidation + USWS-MLP
      (+ val ablation comparing USWS-MLP raw/centered, USWS-Attn, Bilateral, RandSpecNull).
  - Arm 2 (Arm_V33_FWHT_DC_SleepReplay_K2): Mean-Centered H64 FWHT DC-AC split + 2-cycle
      alternating REM-Replay -> NREM-Spectral-Consolidation (strictly on training-only chunks,
      loss_mask == 1 on assistant proof tokens only, lossless r=32 export).
  - Arm 3 (Arm_Null_MatchedCompute_K2): Matched-capacity (r=32), matched-init, matched-data,
      matched-compute causal null WITHOUT H64 FWHT DC-AC split and WITHOUT WT-NREM consolidation.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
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
    CODEC_FP32_RAW,
    ENERGY_DISCLAIMER,
    GIB,
    MIB,
    GoedelArch,
    SchmittConfig,
    SiliGoedelError,
    build_pure_init_masked_chat_chunks,
    build_pure_init_token_chunks,
    classify_goedel_tensor,
    eval_nll_and_top64,
    format_pure_init_eval_prompt,
    get_protected_stop_ids,
    load_disjoint_numina_lean_splits_with_masks,
    load_lora_safetensors,
    load_pure_init_jsonl,
    log,
    require,
    run_eval_80_arm,
    run_p6_prompts,
    save_lora_safetensors,
    sha256_file,
    unpack_slqw4_to_sd,
    validate_loss_mask_batch,
    verify_slqw4_file,
    write_sealed_json,
    _rmsnorm_qwen35,
)
from siligoedel_v33_core import (  # noqa: E402
    HEMISPHERE_ATTN,
    HEMISPHERE_MLP,
    DecoupledFWHTDCLoRA,
    Qwen35TextModelV33,
    accumulate_lora_subspace_grams,
    apply_wt_nrem_to_adapter,
    build_matched_r32_null_from_v32,
    classify_lora_hemisphere,
    compute_right_subspace_qr,
    run_v33_core_cpu_selftest,
    select_hemisphere_keys,
)

V32_REPO = "ahrazzle/SiliGoedel-V3.2"
V32_REV = "06726556b10be7b54156deba9d700dd6eeca2134"
V32_SLQW_SHA256 = "9780980f6acde724c7980aca23c158948084169069fae23caab4abb5475b4a73"
V32_LORA_SHA256 = "25f45194381028172e533663125a0dfa239f607dde94beda1ec1dcd839703b93"
V32_PROBE_LOGITS_SHA256 = "130309cec07a75f26c5a90da412258b560aae5d99cca393004f86949f4df698d"

UPSTREAM_REPO = "PrincetonPLI/Goedel-Prover-V3"
UPSTREAM_REV = "a3c768ef80fa584bee63777bc68eecaf6c0858ca"
NUMINA_REPO = "project-numina/NuminaMath-LEAN"
NUMINA_REV = "51fa67f1f647ae1ecd81eef9f19306aa8a7b3a94"
NUMINA_PARQUET = "data/train-00000-of-00001.parquet"

SNREM_ARM1_GRID: tuple[tuple[float, float], ...] = (
    (0.02, 0.85),
    (0.05, 0.70),
    (0.15, 0.50),
    (0.15, 0.25),
    (0.50, 0.25),
)

NREM_ARM2_GRID: tuple[tuple[float, float], ...] = (
    (0.02, 0.85),
    (0.05, 0.75),
    (0.15, 0.60),
    (0.15, 0.40),
)


def make_v32_schmitt_cfg() -> SchmittConfig:
    cfg = SchmittConfig(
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
    cfg.validate()
    return cfg


# ---------------------------------------------------------------------------
# 1. Layer-Streamed BF16 Teacher Pass (Identical Exact Parity with V3.2)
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
                l_idx = int(name.split(".")[3])
                require(0 <= l_idx < self.num_layers, "BAD_LAYER_IDX", f"{name} idx={l_idx}")
                self.layer_keys[l_idx].append(name)
            else:
                raise SiliGoedelError("UNEXP_TENSOR", f"unexpected text tensor group: {name}")

    def load_keys(self, keys: Sequence[str], *, device: str) -> dict[str, Any]:
        import torch
        from safetensors import safe_open

        shard_groups: dict[str, list[str]] = {}
        for k in keys:
            shard_groups.setdefault(self.key_to_shard[k], []).append(k)
        out: dict[str, Any] = {}
        for shard, s_keys in sorted(shard_groups.items()):
            with safe_open(str(self.model_dir / shard), framework="pt", device="cpu") as sf:
                for k in s_keys:
                    cls = classify_goedel_tensor(k)
                    require(cls is not None, "BAD_CLS", f"unclassified {k}")
                    _, cid, res = cls
                    t_cpu = sf.get_tensor(k)
                    if res == "cpu_mmap":
                        out[k] = t_cpu.to(dtype=torch.bfloat16).contiguous()
                    elif cid == CODEC_FP32_RAW:
                        out[k] = t_cpu.to(device=device, dtype=torch.float32).contiguous()
                    else:
                        out[k] = t_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
        return out


def streamed_bf16_teacher_eval_and_top64(
    reader: LayerShardReader,
    arch: GoedelArch,
    splits: Mapping[str, Sequence[Sequence[int]]],
    *,
    masks_by_split: Mapping[str, Sequence[Sequence[int]] | None] | None = None,
    device: str,
    teacher_bs: int = 16,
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
    require(all(len(ch) == seq_len + 1 for ch in all_chunks), "MIXED_SEQ_LEN", "mixed chunk lengths")

    emb_sd = reader.load_keys(reader.embed_keys, device=device)
    emb_w = emb_sd["model.language_model.embed_tokens.weight"]
    h_all_cpu = torch.empty((n_all, seq_len, arch.hidden_size), dtype=torch.bfloat16, device="cpu")
    with torch.no_grad():
        for i, ch in enumerate(all_chunks):
            ids_t = torch.tensor(ch[:-1], dtype=torch.int64, device=emb_w.device)
            h_all_cpu[i] = F.embedding(ids_t, emb_w).to(device="cpu", dtype=torch.bfloat16)
    del emb_w, emb_sd

    helper = Qwen35TextModelV33(arch, {}, device=device)
    pos_1 = torch.arange(seq_len, dtype=torch.int64, device=dev).unsqueeze(0)
    cos_1, sin_1 = helper._rope_cos_sin(pos_1, torch.bfloat16)

    with torch.no_grad():
        for l_idx in range(arch.num_layers):
            layer_sd = reader.load_keys(reader.layer_keys[l_idx], device=device)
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

        head_sd = reader.load_keys(reader.head_keys, device=device)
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
                logits = F.linear(hn.to(lm_w.dtype), lm_w)[0].float()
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
                    tot_nll += float(F.nll_loss(log_p, tgt, reduction="sum").item())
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
# 2. Training-Only Hard-Failure Mining Rollout (Zero Held-Out Access!)
# ---------------------------------------------------------------------------

def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip())


def _extract_lean_block(raw_text: str) -> str:
    m = re.search(r"```(?:lean4|lean)?\s*\n(.*?)```", raw_text, flags=re.DOTALL)
    if m:
        return m.group(1)
    return raw_text


def mine_hard_training_failures(
    model: Qwen35TextModelV33,
    tokenizer: Any,
    train_recs: Sequence[Mapping[str, Any]],
    train_chunks: Sequence[Sequence[int]],
    train_masks: Sequence[Sequence[int]],
    *,
    eval_bs: int = 40,
    max_new_tokens: int = 256,
    stop_ids: Sequence[int] = (248046, 248044),
    schmitt_cfg: SchmittConfig | None = None,
    hard_weight: float = 1.35,
) -> tuple[list[float], dict[str, Any]]:
    """Run V3.2 greedy rollout + masked NLL strictly on training-only Pure-Init prompts.

    Identifies hard training failures (signature tampering, banned markers, truncation, or
    above-median masked NLL) for prioritized REM-replay without ever touching val or eval splits.
    """
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    n = len(train_recs)
    require(n == len(train_chunks) == len(train_masks), "MINE_LEN", "mismatched train_recs/chunks/masks")

    # 1. Per-chunk initial masked NLL under V3.2
    chunk_nlls: list[float] = []
    with torch.no_grad():
        for i0 in range(0, n, 4):
            i1 = min(n, i0 + 4)
            inp = torch.tensor([c[:-1] for c in train_chunks[i0:i1]], dtype=torch.int64, device=model.device)
            tgt = torch.tensor([c[1:] for c in train_chunks[i0:i1]], dtype=torch.int64, device=model.device)
            logits_b = model.forward(inp, caches=None)
            for bi in range(i1 - i0):
                lp = F.log_softmax(logits_b[bi].float(), dim=-1)
                m_t = torch.tensor(train_masks[i0 + bi], dtype=torch.float32, device=model.device)
                nll_i = float((F.nll_loss(lp, tgt[bi], reduction="none") * m_t).sum().item() / max(float(m_t.sum().item()), 1.0))
                chunk_nlls.append(nll_i)
    sorted_nlls = sorted(chunk_nlls)
    med_nll = sorted_nlls[len(sorted_nlls) // 2]

    # 2. Greedy rollout strictly on training prompts
    prot_ids = get_protected_stop_ids(tokenizer, stop_ids)
    encoded = [(idx, rec, tokenizer.encode(format_pure_init_eval_prompt(rec)).ids) for idx, rec in enumerate(train_recs)]
    encoded_sorted = sorted(encoded, key=lambda x: len(x[2]))
    gen_texts: dict[int, tuple[str, bool]] = {}
    stop_set = set(int(x) for x in stop_ids)
    for b0 in range(0, n, eval_bs):
        batch = encoded_sorted[b0 : b0 + eval_bs]
        gens, _ = model.generate_batch(
            [x[2] for x in batch],
            max_new_tokens=max_new_tokens,
            stop_ids=stop_ids,
            temperature=0.0,
            top_p=1.0,
            seeds=[9000 + x[0] for x in batch],
            schmitt_cfg=schmitt_cfg,
            protected_ids=prot_ids,
        )
        for (orig_idx, _, _), g_ids in zip(batch, gens):
            trunc = bool(len(g_ids) >= max_new_tokens and (len(g_ids) == 0 or int(g_ids[-1]) not in stop_set))
            gen_texts[orig_idx] = (tokenizer.decode(g_ids, skip_special_tokens=True), trunc)

    banned_kws = ("sorry", "admit", "\nimport ", "\ndef ", "\nprivate def ", "\nnamespace ")
    n_tampered = 0
    n_banned = 0
    n_trunc = 0
    n_high_nll = 0
    n_hard = 0
    weights: list[float] = []
    for idx, rec in enumerate(train_recs):
        txt, trunc = gen_texts[idx]
        block = _extract_lean_block(txt)
        sig_norm = _norm_ws(str(rec["statement_signature"]))
        tampered = sig_norm not in _norm_ws(block)
        has_banned = any(kw in block.lower() if kw in ("sorry", "admit") else kw in block for kw in banned_kws)
        high_nll = chunk_nlls[idx] > med_nll
        if tampered:
            n_tampered += 1
        if has_banned:
            n_banned += 1
        if trunc:
            n_trunc += 1
        if high_nll:
            n_high_nll += 1
        is_hard = bool(tampered or has_banned or trunc or high_nll)
        if is_hard:
            n_hard += 1
            weights.append(float(hard_weight))
        else:
            weights.append(1.0)

    summary = {
        "n_train_pure_prompts": n,
        "median_v32_masked_nll": round(med_nll, 6),
        "n_tampered_sig_proxy": n_tampered,
        "n_banned_marker_proxy": n_banned,
        "n_truncated": n_trunc,
        "n_above_median_nll": n_high_nll,
        "n_hard_tagged": n_hard,
        "hard_fraction": round(n_hard / float(max(n, 1)), 4),
        "hard_weight_raw": float(hard_weight),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    log(
        f"  [Train-Only Hard-Failure Mining] {n} prompts in {summary['wall_seconds']}s: "
        f"hard={n_hard}/{n} (tampered_proxy={n_tampered}, banned={n_banned}, trunc={n_trunc}, med_nll={med_nll:.4f})"
    )
    return weights, summary


# ---------------------------------------------------------------------------
# 3. Four-Split Held-Out NLL/KLD Evaluator Helper
# ---------------------------------------------------------------------------

def eval_all_four_splits(
    model: Qwen35TextModelV33,
    *,
    numina_eval: Sequence[Sequence[int]],
    pure_ppl: Sequence[Sequence[int]],
    numina_eval_m: Sequence[Sequence[int]],
    numina_eval_m_masks: Sequence[Sequence[int]],
    pure_ppl_m: Sequence[Sequence[int]],
    pure_ppl_m_masks: Sequence[Sequence[int]],
    t_top64: Mapping[str, Sequence[tuple[Any, Any]]],
    bf16_ref: Mapping[str, Mapping[str, Any]],
    batch_size: int = 4,
) -> dict[str, dict[str, Any]]:
    n_full, _ = eval_nll_and_top64(model, numina_eval, t_top64["numina_eval"], batch_size=batch_size)
    n_full["delta_nll"] = round(n_full["nll"] - float(bf16_ref["numina_eval"]["nll"]), 6)

    p_full, _ = eval_nll_and_top64(model, pure_ppl, t_top64["pure_ppl"], batch_size=batch_size)
    p_full["delta_nll"] = round(p_full["nll"] - float(bf16_ref["pure_ppl"]["nll"]), 6)

    n_m, _ = eval_nll_and_top64(
        model, numina_eval_m, t_top64["numina_eval_masked"], masks=numina_eval_m_masks, batch_size=batch_size
    )
    n_m["delta_nll"] = round(n_m["nll"] - float(bf16_ref["numina_eval_masked"]["nll"]), 6)

    p_m, _ = eval_nll_and_top64(
        model, pure_ppl_m, t_top64["pure_ppl_masked"], masks=pure_ppl_m_masks, batch_size=batch_size
    )
    p_m["delta_nll"] = round(p_m["nll"] - float(bf16_ref["pure_ppl_masked"]["nll"]), 6)

    return {
        "numina": n_full,
        "pure_init": p_full,
        "numina_masked": n_m,
        "pure_init_masked": p_m,
    }


# ---------------------------------------------------------------------------
# 4. Arm 1: Calibration-Only WT-NREM + USWS Sleep Spectral Consolidation
# ---------------------------------------------------------------------------

def run_arm1_snrem_usws_selection(
    model: Qwen35TextModelV33,
    v32_lora_cpu: Mapping[str, tuple[Any, Any, float]],
    gram_chunks: Sequence[Sequence[int]],
    gram_masks: Sequence[Sequence[int]],
    val_chunks: Sequence[Sequence[int]],
    val_masks: Sequence[Sequence[int]],
    val_top64: Sequence[tuple[Any, Any]],
    *,
    grid: Sequence[tuple[float, float]] = SNREM_ARM1_GRID,
    eval_batch_size: int = 4,
) -> tuple[dict[str, tuple[Any, Any, float]], dict[str, Any]]:
    """Run exact subspace Gram accumulation + USWS/Bilateral/RandSpecNull val ablation on V3.2."""
    import torch

    t0 = time.perf_counter()
    dev_str = str(model.device)
    all_keys = sorted(v32_lora_cpu.keys())
    basis_by_key: dict[str, Any] = {}
    rmat_by_key: dict[str, Any] = {}
    for k in all_keys:
        v_m, r_m = compute_right_subspace_qr(v32_lora_cpu[k][0])
        basis_by_key[k] = v_m
        rmat_by_key[k] = r_m

    # Restore exact V3.2 LoRA on GPU and accumulate H_V, H_{c,V}, and H64 DC energy fractions
    model.decoupled_lora_modules = {}
    model.lora_modules = {
        k: (a.to(dev_str, dtype=torch.bfloat16), b.to(dev_str, dtype=torch.bfloat16), sc)
        for k, (a, b, sc) in v32_lora_cpu.items()
    }
    val_anchor, _ = eval_nll_and_top64(model, val_chunks, val_top64, masks=val_masks, batch_size=eval_batch_size)
    gram_pack = accumulate_lora_subspace_grams(
        model, gram_chunks, basis_by_key, batch_size=eval_batch_size, masks=gram_masks
    )
    log(
        f"  [Arm 1 Grams] accumulated in {time.perf_counter() - t0:.1f}s | "
        f"DC_frac={gram_pack['dc_energy_summary_by_hemisphere']}"
    )

    def _build_and_eval_variant(
        hemi_mode: str,
        gram_kind: str,
        alpha_rel: float,
        gamma: float,
        mode: str = "wt_nrem",
        seed_base: int = 1337,
    ) -> tuple[dict[str, tuple[Any, Any, float]], dict[str, Any]]:
        selected_keys = set(select_hemisphere_keys(all_keys, hemi_mode))
        grams = gram_pack["grams_centered"] if gram_kind == "centered" else gram_pack["grams_raw"]
        cand_lora: dict[str, tuple[Any, Any, float]] = {}
        frob_ratios: list[float] = []
        cal_drifts: list[float] = []
        pert_frobs: list[float] = []
        amgm_max_ratio = 0.0
        var_res_max = 0.0
        for idx_k, k in enumerate(all_keys):
            a_c, b_c, sc = v32_lora_cpu[k]
            if k in selected_keys:
                a_n, b_n, sc_n, d_k = apply_wt_nrem_to_adapter(
                    a_c,
                    b_c,
                    sc,
                    grams[k],
                    v_mat=basis_by_key[k],
                    r_mat=rmat_by_key[k],
                    alpha_rel=alpha_rel,
                    gamma=gamma,
                    mode=mode,
                    null_seed=seed_base + idx_k * 31,
                    enforce_zero_dc=False,
                )
                cand_lora[k] = (a_n.to(dev_str, dtype=torch.bfloat16), b_n.to(dev_str, dtype=torch.bfloat16), sc_n)
                frob_ratios.append(d_k["frob_ratio"])
                cal_drifts.append(d_k["cal_drift_sq"])
                pert_frobs.append(d_k["pert_frob"])
                if d_k["amgm_rhs_bound"] > 0.0:
                    amgm_max_ratio = max(amgm_max_ratio, d_k["amgm_lhs_max"] / d_k["amgm_rhs_bound"])
                var_res_max = max(var_res_max, d_k["variational_res_rel"])
            else:
                cand_lora[k] = (a_c.to(dev_str, dtype=torch.bfloat16), b_c.to(dev_str, dtype=torch.bfloat16), sc)

        model.lora_modules = cand_lora
        val_m, _ = eval_nll_and_top64(model, val_chunks, val_top64, masks=val_masks, batch_size=eval_batch_size)
        rec = {
            "hemisphere_mode": hemi_mode,
            "n_adapters_smoothed": len(selected_keys),
            "gram_kind": gram_kind,
            "alpha_rel": float(alpha_rel),
            "gamma": float(gamma),
            "mode": mode,
            "val_nll": val_m["nll"],
            "val_kl": val_m.get("top64_kl_div", 0.0),
            "delta_val_nll_vs_v32": round(val_m["nll"] - val_anchor["nll"], 6),
            "delta_val_kl_vs_v32": round(val_m.get("top64_kl_div", 0.0) - val_anchor.get("top64_kl_div", 0.0), 6),
            "mean_frob_ratio": round(sum(frob_ratios) / float(max(len(frob_ratios), 1)), 6),
            "sum_pert_frob": round(sum(pert_frobs), 6),
            "sum_cal_drift_sq": round(sum(cal_drifts), 6),
            "amgm_max_lhs_over_rhs": round(amgm_max_ratio, 6),
            "max_variational_res_rel": var_res_max,
        }
        return cand_lora, rec

    # Sweep strictly nontrivial USWS-MLP grid (both raw H_V and centered H_{c,V})
    grid_rows: list[dict[str, Any]] = []
    best_rec: dict[str, Any] | None = None
    best_lora_cpu: dict[str, tuple[Any, Any, float]] | None = None
    for gram_kind in ("raw", "centered"):
        for alpha_rel, gamma in grid:
            cand_gpu, rec = _build_and_eval_variant("usws_mlp", gram_kind, alpha_rel, gamma, mode="wt_nrem")
            grid_rows.append(rec)
            log(
                f"  [Arm 1 Grid] usws_mlp gram={gram_kind:8s} a={alpha_rel:.2f} g={gamma:.2f} -> "
                f"val_nll={rec['val_nll']:.6f} (d={rec['delta_val_nll_vs_v32']:+.6f}) "
                f"val_kl={rec['val_kl']:.6f} frob={rec['mean_frob_ratio']:.4f}"
            )
            if best_rec is None or (rec["val_nll"], rec["val_kl"]) < (best_rec["val_nll"], best_rec["val_kl"]):
                best_rec = rec
                best_lora_cpu = {
                    k: (a.detach().cpu().clone(), b.detach().cpu().clone(), sc)
                    for k, (a, b, sc) in cand_gpu.items()
                }

    require(best_rec is not None and best_lora_cpu is not None, "EMPTY_ARM1_GRID", "Arm 1 grid empty")

    # Run causal hemisphere & Hessian-alignment controls at the val-selected (gram_kind, alpha, gamma)!
    b_gk = str(best_rec["gram_kind"])
    b_a = float(best_rec["alpha_rel"])
    b_g = float(best_rec["gamma"])
    _, ctrl_attn = _build_and_eval_variant("usws_attn", b_gk, b_a, b_g, mode="wt_nrem")
    _, ctrl_bilat = _build_and_eval_variant("bilateral", b_gk, b_a, b_g, mode="wt_nrem")
    _, ctrl_rand = _build_and_eval_variant("usws_mlp", b_gk, b_a, b_g, mode="rand_spec_null", seed_base=4242)
    log(
        f"  [Arm 1 Controls @ {b_gk} a={b_a} g={b_g}] "
        f"USWS-MLP={best_rec['val_nll']:.6f} | USWS-Attn={ctrl_attn['val_nll']:.6f} | "
        f"Bilateral={ctrl_bilat['val_nll']:.6f} | RandSpecNull={ctrl_rand['val_nll']:.6f}"
    )

    best_lora_gpu = {
        k: (a.to(dev_str, dtype=torch.bfloat16), b.to(dev_str, dtype=torch.bfloat16), sc)
        for k, (a, b, sc) in best_lora_cpu.items()
    }
    model.lora_modules = best_lora_gpu
    summary = {
        "val_anchor_v32": val_anchor,
        "dc_energy_summary_by_hemisphere": gram_pack["dc_energy_summary_by_hemisphere"],
        "usws_mlp_grid": grid_rows,
        "selected": best_rec,
        "causal_controls_at_selected": {
            "usws_mlp": best_rec,
            "usws_attn_reverse_hemisphere": ctrl_attn,
            "bilateral_all_192": ctrl_bilat,
            "rand_spec_null_matched_frob": ctrl_rand,
            "usws_mlp_beats_rand_null_val_nll": bool(best_rec["val_nll"] < ctrl_rand["val_nll"]),
            "usws_mlp_beats_rand_null_cal_drift": bool(best_rec["sum_cal_drift_sq"] < ctrl_rand["sum_cal_drift_sq"]),
            "usws_mlp_beats_attn_val_nll": bool(best_rec["val_nll"] < ctrl_attn["val_nll"]),
        },
        "selection_wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return best_lora_gpu, summary


# ---------------------------------------------------------------------------
# 5. Shared Masked Batch Step Helper (With OOM Fallback bs=2 -> bs=1)
# ---------------------------------------------------------------------------

def _run_masked_microbatch_backward(
    model: Qwen35TextModelV33,
    batch_chunks: Sequence[Sequence[int]],
    batch_masks: Sequence[Sequence[int]],
    batch_top64: Sequence[tuple[Any, Any]],
    batch_weights: Sequence[float],
    *,
    ce_weight: float,
    loss_scale: float,
    use_checkpoint: bool = True,
) -> float:
    """Compute strictly masked KL + ce_weight * CE backward for a batch (auto-splits on CUDA OOM)."""
    import torch
    import torch.nn.functional as F

    bs = len(batch_chunks)
    try:
        inp = torch.tensor([c[:-1] for c in batch_chunks], dtype=torch.int64, device=model.device)
        tgt = torch.tensor([c[1:] for c in batch_chunks], dtype=torch.int64, device=model.device)
        logits_b = model.forward(inp, caches=None, use_checkpoint=use_checkpoint)
        loss_acc = None
        for bi in range(bs):
            logits = logits_b[bi].float()
            log_p = F.log_softmax(logits, dim=-1)
            ti_c, tv_c = batch_top64[bi]
            ti_d = ti_c.to(device=model.device, dtype=torch.int64)
            t_lp = tv_c.to(device=model.device, dtype=torch.float32)
            t_p = torch.softmax(t_lp, dim=-1)
            s_lp = F.log_softmax(log_p.gather(-1, ti_d), dim=-1)
            kl_tok = (t_p * (torch.log(t_p.clamp_min(1e-12)) - s_lp)).sum(dim=-1)
            ce_tok = F.nll_loss(log_p, tgt[bi], reduction="none")
            m_t = torch.tensor(batch_masks[bi], dtype=torch.float32, device=model.device)
            denom = m_t.sum()
            require(float(denom.item()) >= 1.0, "EMPTY_LORA_MASK", "chunk has 0 masked tokens")
            kl_i = (kl_tok * m_t).sum() / denom
            ce_i = (ce_tok * m_t).sum() / denom
            item_loss = float(batch_weights[bi]) * (kl_i + float(ce_weight) * ce_i)
            loss_acc = item_loss if loss_acc is None else (loss_acc + item_loss)
        require(loss_acc is not None, "EMPTY_BATCH", "empty training microbatch")
        scaled = (loss_acc / float(bs)) * float(loss_scale)
        scaled.backward()
        return float((loss_acc / float(bs)).item())
    except torch.cuda.OutOfMemoryError:
        if bs <= 1:
            raise
        if model.device.type == "cuda":
            torch.cuda.empty_cache()
        log(f"  [OOM fallback] splitting microbatch bs={bs} -> {bs // 2} + {bs - bs // 2}")
        mid = bs // 2
        l1 = _run_masked_microbatch_backward(
            model,
            batch_chunks[:mid],
            batch_masks[:mid],
            batch_top64[:mid],
            batch_weights[:mid],
            ce_weight=ce_weight,
            loss_scale=loss_scale * (float(mid) / float(bs)),
            use_checkpoint=use_checkpoint,
        )
        l2 = _run_masked_microbatch_backward(
            model,
            batch_chunks[mid:],
            batch_masks[mid:],
            batch_top64[mid:],
            batch_weights[mid:],
            ce_weight=ce_weight,
            loss_scale=loss_scale * (float(bs - mid) / float(bs)),
            use_checkpoint=use_checkpoint,
        )
        return (l1 * float(mid) + l2 * float(bs - mid)) / float(bs)


# ---------------------------------------------------------------------------
# 6. Arm 2: Mean-Centered H64 FWHT DC-AC + REM->NREM K=2 Consolidation
# ---------------------------------------------------------------------------

def train_arm2_fwht_dc_sleep_k2(
    model: Qwen35TextModelV33,
    v32_lora_cpu: Mapping[str, tuple[Any, Any, float]],
    train_chunks: Sequence[Sequence[int]],
    train_masks: Sequence[Sequence[int]],
    train_top64: Sequence[tuple[Any, Any]],
    train_weights: Sequence[float],
    nrem_gram_chunks: Sequence[Sequence[int]],
    nrem_gram_masks: Sequence[Sequence[int]],
    val_chunks: Sequence[Sequence[int]],
    val_masks: Sequence[Sequence[int]],
    val_top64: Sequence[tuple[Any, Any]],
    *,
    epochs: int = 2,
    batch_size: int = 2,
    grad_accum: int = 2,
    lr_ac: float = 5.0e-5,
    lr_dc: float = 2.5e-5,
    wd_ac: float = 0.01,
    wd_dc: float = 0.05,
    ce_weight: float = 0.25,
    max_train_seconds: float = 1200.0,
    nrem_grid: Sequence[tuple[float, float]] = NREM_ARM2_GRID,
    use_checkpoint: bool = True,
    eval_batch_size: int = 4,
) -> tuple[dict[str, tuple[Any, Any, float]], dict[str, Any]]:
    """Train DecoupledFWHTDCLoRA over alternating REM-1 -> NREM-1 -> REM-2 -> NREM-2 cycles."""
    import torch

    t0 = time.perf_counter()
    dev_str = str(model.device)
    validate_loss_mask_batch(train_chunks, train_masks, label="arm2_train")
    validate_loss_mask_batch(val_chunks, val_masks, label="arm2_val")

    all_keys = sorted(v32_lora_cpu.keys())
    hemi_b_keys = select_hemisphere_keys(all_keys, "usws_mlp")

    model.lora_modules = {}
    dec_mods: dict[str, DecoupledFWHTDCLoRA] = {}
    ac_params: list[Any] = []
    dc_params: list[Any] = []
    for k in all_keys:
        a0, b0, sc = v32_lora_cpu[k]
        dm = DecoupledFWHTDCLoRA(a0.to(dev_str), b0.to(dev_str), sc, block_size=64)
        dec_mods[k] = dm
        ac_params.extend(dm.ac_parameters())
        dc_params.extend(dm.dc_parameters())
    all_params = ac_params + dc_params
    model.decoupled_lora_modules = dec_mods

    val_init, _ = eval_nll_and_top64(model, val_chunks, val_top64, masks=val_masks, batch_size=eval_batch_size)
    history: list[dict[str, Any]] = [{"phase": "init_v32_decoupled", **val_init}]
    log(f"  [Arm 2 init] val_nll={val_init['nll']:.6f} val_kl={val_init.get('top64_kl_div', 0.0):.6f}")

    opt = torch.optim.AdamW(
        [
            {"params": ac_params, "lr": float(lr_ac), "weight_decay": float(wd_ac)},
            {"params": dc_params, "lr": float(lr_dc), "weight_decay": float(wd_dc)},
        ]
    )
    n_micro_per_ep = (len(train_chunks) + batch_size - 1) // batch_size
    opt_steps_per_ep = (n_micro_per_ep + grad_accum - 1) // grad_accum
    total_opt_steps = max(1, epochs * opt_steps_per_ep)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=lr_ac * 0.1)

    def _run_nrem_phase(phase_name: str, *, allow_identity: bool, reset_ac_momentum: bool) -> dict[str, Any]:
        t_n = time.perf_counter()
        # Snapshot AC Hemisphere-B weights on CPU
        snap_hb = {k: dec_mods[k].a_ac.detach().cpu().clone() for k in hemi_b_keys}
        basis_hb: dict[str, Any] = {}
        rmat_hb: dict[str, Any] = {}
        for k in hemi_b_keys:
            vm, rm = compute_right_subspace_qr(snap_hb[k])
            basis_hb[k] = vm
            rmat_hb[k] = rm

        g_pack = accumulate_lora_subspace_grams(
            model, nrem_gram_chunks, basis_hb, batch_size=eval_batch_size, masks=nrem_gram_masks
        )
        grams_c = g_pack["grams_centered"]
        val_pre, _ = eval_nll_and_top64(model, val_chunks, val_top64, masks=val_masks, batch_size=eval_batch_size)

        cands: list[tuple[float, float]] = list(nrem_grid)
        if allow_identity:
            cands.append((0.0, 1.0))

        rows: list[dict[str, Any]] = []
        best_r: dict[str, Any] | None = None
        best_a_map: dict[str, Any] | None = None
        best_nontrivial: dict[str, Any] | None = None

        for alpha_rel, gamma in cands:
            a_map: dict[str, Any] = {}
            frob_rs: list[float] = []
            drifts: list[float] = []
            dc_max = 0.0
            for k in hemi_b_keys:
                if alpha_rel == 0.0 or gamma == 1.0:
                    a_new = snap_hb[k].to(dev_str, dtype=torch.float32)
                    frob_rs.append(1.0)
                    drifts.append(0.0)
                else:
                    a_new, _, _, dk = apply_wt_nrem_to_adapter(
                        snap_hb[k],
                        dec_mods[k].b_ac.detach().cpu(),
                        dec_mods[k].scale,
                        grams_c[k],
                        v_mat=basis_hb[k],
                        r_mat=rmat_hb[k],
                        alpha_rel=alpha_rel,
                        gamma=gamma,
                        mode="wt_nrem",
                        enforce_zero_dc=True,
                    )
                    frob_rs.append(dk["frob_ratio"])
                    drifts.append(dk["cal_drift_sq"])
                    dc_max = max(dc_max, dk["dc_max_abs_after"])
                    a_new = a_new.to(dev_str, dtype=torch.float32)
                dec_mods[k].a_ac.data.copy_(a_new)
                a_map[k] = a_new.detach().cpu().clone()

            v_m, _ = eval_nll_and_top64(model, val_chunks, val_top64, masks=val_masks, batch_size=eval_batch_size)
            row = {
                "alpha_rel": float(alpha_rel),
                "gamma": float(gamma),
                "val_nll": v_m["nll"],
                "val_kl": v_m.get("top64_kl_div", 0.0),
                "delta_val_nll": round(v_m["nll"] - val_pre["nll"], 6),
                "mean_frob_ratio": round(sum(frob_rs) / float(max(len(frob_rs), 1)), 6),
                "sum_cal_drift_sq": round(sum(drifts), 6),
                "max_dc_res": dc_max,
            }
            rows.append(row)
            if (alpha_rel > 0.0 and gamma < 1.0) and (
                best_nontrivial is None or (row["val_nll"], row["val_kl"]) < (best_nontrivial["val_nll"], best_nontrivial["val_kl"])
            ):
                best_nontrivial = row
            if best_r is None or (row["val_nll"], row["val_kl"]) < (best_r["val_nll"], best_r["val_kl"]):
                best_r = row
                best_a_map = a_map

        require(best_r is not None and best_a_map is not None, "EMPTY_NREM", f"{phase_name} empty")

        # Also evaluate matched-Frobenius Random Spectral Null at best nontrivial (alpha, gamma) for causal log!
        null_rec: dict[str, Any] | None = None
        if best_nontrivial is not None:
            na = float(best_nontrivial["alpha_rel"])
            ng = float(best_nontrivial["gamma"])
            null_drifts: list[float] = []
            for idx_k, k in enumerate(hemi_b_keys):
                a_null, _, _, d_null = apply_wt_nrem_to_adapter(
                    snap_hb[k],
                    dec_mods[k].b_ac.detach().cpu(),
                    dec_mods[k].scale,
                    grams_c[k],
                    v_mat=basis_hb[k],
                    r_mat=rmat_hb[k],
                    alpha_rel=na,
                    gamma=ng,
                    mode="rand_spec_null",
                    null_seed=8800 + idx_k * 29,
                    enforce_zero_dc=True,
                )
                dec_mods[k].a_ac.data.copy_(a_null.to(dev_str, dtype=torch.float32))
                null_drifts.append(d_null["cal_drift_sq"])
            v_null, _ = eval_nll_and_top64(model, val_chunks, val_top64, masks=val_masks, batch_size=eval_batch_size)
            null_rec = {
                "alpha_rel": na,
                "gamma": ng,
                "val_nll": v_null["nll"],
                "val_kl": v_null.get("top64_kl_div", 0.0),
                "sum_cal_drift_sq": round(sum(null_drifts), 6),
                "wt_beats_null_val_nll": bool(best_nontrivial["val_nll"] < v_null["nll"]),
                "wt_beats_null_cal_drift": bool(best_nontrivial["sum_cal_drift_sq"] < sum(null_drifts)),
            }

        # Apply selected best NREM weights to Hemisphere-B AC adapters
        for k in hemi_b_keys:
            dec_mods[k].a_ac.data.copy_(best_a_map[k].to(dev_str, dtype=torch.float32))
            if reset_ac_momentum and dec_mods[k].a_ac in opt.state:
                st_p = opt.state[dec_mods[k].a_ac]
                if "exp_avg" in st_p:
                    st_p["exp_avg"].zero_()

        log(
            f"  [Arm 2 {phase_name}] pre={val_pre['nll']:.6f} -> selected(a={best_r['alpha_rel']}, g={best_r['gamma']}) "
            f"val_nll={best_r['val_nll']:.6f} (frob={best_r['mean_frob_ratio']:.4f}) in {time.perf_counter() - t_n:.1f}s"
        )
        return {
            "phase": phase_name,
            "val_pre": val_pre,
            "grid": rows,
            "selected": best_r,
            "rand_spec_null_at_best_nontrivial": null_rec,
            "dc_energy_summary_hb": g_pack["dc_energy_summary_by_hemisphere"],
            "wall_seconds": round(time.perf_counter() - t_n, 2),
        }

    losses: list[float] = []
    micro_steps = 0
    opt_steps = 0
    stopped_by_time = False
    max_dc_res_after_proj = 0.0
    nrem_reports: list[dict[str, Any]] = []

    best_post_nrem_val = float("inf")
    best_post_nrem_snap: dict[str, tuple[Any, Any, Any, Any, float]] | None = None
    best_post_nrem_phase = ""

    opt.zero_grad(set_to_none=True)
    for ep in range(1, epochs + 1):
        # ---- REM Cycle ep ----
        ep_micro = 0
        for b0 in range(0, len(train_chunks), batch_size):
            if (time.perf_counter() - t0) > max_train_seconds:
                stopped_by_time = True
                break
            b1 = min(len(train_chunks), b0 + batch_size)
            grp_start = (ep_micro // grad_accum) * grad_accum
            grp_size = min(grad_accum, n_micro_per_ep - grp_start)
            loss_val = _run_masked_microbatch_backward(
                model,
                train_chunks[b0:b1],
                train_masks[b0:b1],
                train_top64[b0:b1],
                train_weights[b0:b1],
                ce_weight=ce_weight,
                loss_scale=1.0 / float(max(grp_size, 1)),
                use_checkpoint=use_checkpoint,
            )
            losses.append(loss_val)
            micro_steps += 1
            ep_micro += 1
            if (ep_micro % grad_accum) == 0 or (b1 == len(train_chunks)):
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                # Enforce exact zero-DC invariant (Q_64 A_ac^T)_0 == 0 after EVERY step!
                for dm in dec_mods.values():
                    dc_r = dm.enforce_zero_dc_inplace()
                    if dc_r > max_dc_res_after_proj:
                        max_dc_res_after_proj = dc_r
                opt_steps += 1
        if stopped_by_time and (ep_micro % grad_accum) != 0:
            opt.zero_grad(set_to_none=True)

        val_rem, _ = eval_nll_and_top64(model, val_chunks, val_top64, masks=val_masks, batch_size=eval_batch_size)
        history.append({"phase": f"rem_{ep}", **val_rem})
        log(
            f"  [Arm 2 REM-{ep}/{epochs}] val_nll={val_rem['nll']:.6f} val_kl={val_rem.get('top64_kl_div', 0.0):.6f} "
            f"opt_steps={opt_steps} elapsed={time.perf_counter() - t0:.1f}s"
        )

        # ---- NREM Cycle ep ----
        # NREM-1 is strictly non-trivial (allow_identity=False) so genuine sleep consolidation acts mid-training!
        # NREM-2 allows identity if already optimal after REM-2.
        nrem_rep = _run_nrem_phase(
            f"nrem_{ep}",
            allow_identity=(ep == epochs),
            reset_ac_momentum=(ep < epochs),
        )
        nrem_reports.append(nrem_rep)
        sel_val_nll = float(nrem_rep["selected"]["val_nll"])
        history.append(
            {
                "phase": f"nrem_{ep}",
                "nll": sel_val_nll,
                "top64_kl_div": float(nrem_rep["selected"]["val_kl"]),
            }
        )
        if sel_val_nll < best_post_nrem_val:
            best_post_nrem_val = sel_val_nll
            best_post_nrem_snap = {k: dm.snapshot_cpu() for k, dm in dec_mods.items()}
            best_post_nrem_phase = f"nrem_{ep}"

        if stopped_by_time:
            break

    # Restore best post-NREM checkpoint strictly selected on mc_val_chunks
    require(best_post_nrem_snap is not None, "NO_ARM2_SNAP", "Arm 2 produced no snapshot")
    for k, snap in best_post_nrem_snap.items():
        dec_mods[k].load_snapshot(snap)

    # Lossless export to standard r=32 LoRA tuples & verify exact per-adapter + full-model folding parity!
    with torch.no_grad():
        probe_in = torch.tensor([val_chunks[0][:32]], dtype=torch.int64, device=model.device)
        logits_dec = model.forward(probe_in, caches=None, last_only=True)[0, 0].float()

    merged_r32: dict[str, tuple[Any, Any, float]] = {}
    max_adapter_fold_err = 0.0
    import torch.nn.functional as F_chk

    with torch.no_grad():
        g_chk = torch.Generator(device="cpu")
        g_chk.manual_seed(99991)
        for k in all_keys:
            a_m, b_m, sc_m = dec_mods[k].export_merged_r32()
            merged_r32[k] = (a_m, b_m, sc_m)
            x_probe = torch.randn((2, dec_mods[k].in_features), generator=g_chk, dtype=torch.float32).to(a_m.device)
            y_d = dec_mods[k].forward(x_probe)
            y_m = F_chk.linear(F_chk.linear(x_probe, a_m), b_m) * sc_m
            err_k = float((y_d - y_m).abs().amax().item())
            if err_k > max_adapter_fold_err:
                max_adapter_fold_err = err_k
    require(max_adapter_fold_err < 1e-4, "ARM2_ADAPTER_FOLD_DRIFT", f"adapter fold err={max_adapter_fold_err:.4e}")

    model.decoupled_lora_modules = {}
    model.lora_modules = merged_r32
    with torch.no_grad():
        logits_merged = model.forward(probe_in, caches=None, last_only=True)[0, 0].float()
    fold_max_abs = float((logits_dec - logits_merged).abs().amax().item())
    require(fold_max_abs < 0.25, "ARM2_FOLD_DRIFT", f"r=32 full-model BF16 fold drift={fold_max_abs:.4e}")
    log(
        f"  [Arm 2 Export] selected={best_post_nrem_phase} val_nll={best_post_nrem_val:.6f} "
        f"adapter_fold_err={max_adapter_fold_err:.3e} model_bf16_diff={fold_max_abs:.3e}"
    )

    del opt, sched, dec_mods, ac_params, dc_params, all_params, best_post_nrem_snap
    gc.collect()
    if model.device.type == "cuda":
        torch.cuda.empty_cache()

    return merged_r32, {
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr_ac": lr_ac,
        "lr_dc": lr_dc,
        "wd_ac": wd_ac,
        "wd_dc": wd_dc,
        "ce_weight": ce_weight,
        "micro_steps": micro_steps,
        "opt_steps": opt_steps,
        "loss_first": round(losses[0], 5) if losses else 0.0,
        "loss_last": round(losses[-1], 5) if losses else 0.0,
        "max_zero_dc_residual_after_proj": max_dc_res_after_proj,
        "r32_adapter_max_fold_err": max_adapter_fold_err,
        "r32_fold_logits_max_abs_diff": fold_max_abs,
        "selected_phase": best_post_nrem_phase,
        "val_init": val_init,
        "val_best_nll": round(best_post_nrem_val, 6),
        "val_history": history,
        "nrem_phases": nrem_reports,
        "stopped_by_time": stopped_by_time,
        "train_wall_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 7. Arm 3: Matched-Compute, Matched-Data, Matched-Capacity (r=32) Causal Null
# ---------------------------------------------------------------------------

def train_arm3_matched_compute_null(
    model: Qwen35TextModelV33,
    v32_lora_cpu: Mapping[str, tuple[Any, Any, float]],
    train_chunks: Sequence[Sequence[int]],
    train_masks: Sequence[Sequence[int]],
    train_top64: Sequence[tuple[Any, Any]],
    train_weights: Sequence[float],
    val_chunks: Sequence[Sequence[int]],
    val_masks: Sequence[Sequence[int]],
    val_top64: Sequence[tuple[Any, Any]],
    *,
    epochs: int = 2,
    batch_size: int = 2,
    grad_accum: int = 2,
    lr: float = 5.0e-5,
    wd: float = 0.01,
    ce_weight: float = 0.25,
    max_train_seconds: float = 1200.0,
    use_checkpoint: bool = True,
    eval_batch_size: int = 4,
) -> tuple[dict[str, tuple[Any, Any, float]], dict[str, Any]]:
    """Matched-capacity (r=32) standard LoRA control: NO H64 FWHT DC-AC split, NO WT-NREM."""
    import torch

    t0 = time.perf_counter()
    dev_str = str(model.device)
    validate_loss_mask_batch(train_chunks, train_masks, label="arm3_train")
    validate_loss_mask_batch(val_chunks, val_masks, label="arm3_val")

    model.decoupled_lora_modules = {}
    null_lora = build_matched_r32_null_from_v32(v32_lora_cpu, device=dev_str, seed=20261214)
    model.lora_modules = null_lora
    params: list[Any] = []
    for k in sorted(null_lora.keys()):
        params.extend([null_lora[k][0], null_lora[k][1]])

    val_init, _ = eval_nll_and_top64(model, val_chunks, val_top64, masks=val_masks, batch_size=eval_batch_size)
    best_val_nll = float("inf")
    best_snap: dict[str, tuple[Any, Any, float]] | None = None
    best_ep = 0
    history: list[dict[str, Any]] = [{"epoch": 0, **val_init}]
    log(f"  [Arm 3 Null init] val_nll={val_init['nll']:.6f} val_kl={val_init.get('top64_kl_div', 0.0):.6f}")

    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(wd))
    n_micro_per_ep = (len(train_chunks) + batch_size - 1) // batch_size
    opt_steps_per_ep = (n_micro_per_ep + grad_accum - 1) // grad_accum
    total_opt_steps = max(1, epochs * opt_steps_per_ep)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=lr * 0.1)

    losses: list[float] = []
    micro_steps = 0
    opt_steps = 0
    stopped_by_time = False

    opt.zero_grad(set_to_none=True)
    for ep in range(1, epochs + 1):
        ep_micro = 0
        for b0 in range(0, len(train_chunks), batch_size):
            if (time.perf_counter() - t0) > max_train_seconds:
                stopped_by_time = True
                break
            b1 = min(len(train_chunks), b0 + batch_size)
            grp_start = (ep_micro // grad_accum) * grad_accum
            grp_size = min(grad_accum, n_micro_per_ep - grp_start)
            loss_val = _run_masked_microbatch_backward(
                model,
                train_chunks[b0:b1],
                train_masks[b0:b1],
                train_top64[b0:b1],
                train_weights[b0:b1],
                ce_weight=ce_weight,
                loss_scale=1.0 / float(max(grp_size, 1)),
                use_checkpoint=use_checkpoint,
            )
            losses.append(loss_val)
            micro_steps += 1
            ep_micro += 1
            if (ep_micro % grad_accum) == 0 or (b1 == len(train_chunks)):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
        if stopped_by_time and (ep_micro % grad_accum) != 0:
            opt.zero_grad(set_to_none=True)

        val_ep, _ = eval_nll_and_top64(model, val_chunks, val_top64, masks=val_masks, batch_size=eval_batch_size)
        history.append({"epoch": ep, **val_ep})
        log(
            f"  [Arm 3 Null ep {ep}/{epochs}] val_nll={val_ep['nll']:.6f} val_kl={val_ep.get('top64_kl_div', 0.0):.6f} "
            f"opt_steps={opt_steps} elapsed={time.perf_counter() - t0:.1f}s"
        )
        if float(val_ep["nll"]) < best_val_nll:
            best_val_nll = float(val_ep["nll"])
            best_ep = ep
            best_snap = {
                k: (a.detach().cpu().clone(), b.detach().cpu().clone(), sc)
                for k, (a, b, sc) in null_lora.items()
            }
        if stopped_by_time:
            break

    require(best_snap is not None, "NO_ARM3_SNAP", "Arm 3 produced no snapshot")
    out_lora: dict[str, tuple[Any, Any, float]] = {
        k: (a.to(dev_str), b.to(dev_str), sc) for k, (a, b, sc) in best_snap.items()
    }
    model.lora_modules = out_lora
    del opt, sched, params, null_lora, best_snap
    gc.collect()
    if model.device.type == "cuda":
        torch.cuda.empty_cache()

    return out_lora, {
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "wd": wd,
        "ce_weight": ce_weight,
        "micro_steps": micro_steps,
        "opt_steps": opt_steps,
        "loss_first": round(losses[0], 5) if losses else 0.0,
        "loss_last": round(losses[-1], 5) if losses else 0.0,
        "selected_epoch": best_ep,
        "val_init": val_init,
        "val_best_nll": round(best_val_nll, 6),
        "val_history": history,
        "stopped_by_time": stopped_by_time,
        "train_wall_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 8. Cold Subprocess Reload Verifier
# ---------------------------------------------------------------------------

def compute_probe_logits_sha256(model: Qwen35TextModelV33, probe_ids: Sequence[int]) -> str:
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
    model = Qwen35TextModelV33(arch, sd, device=args.device)
    if lora_p is not None and lora_p.exists():
        model.lora_modules = load_lora_safetensors(lora_p, device=args.device)
    got_sha = compute_probe_logits_sha256(model, probe_ids)
    require(got_sha == exp_sha, "COLD_RELOAD_MISMATCH", f"cold reload logits sha {got_sha} != {exp_sha}")
    print(f"COLD_RELOAD_OK sha256={got_sha}")


# ---------------------------------------------------------------------------
# 9. Full Cloud Experiment Runner (Single a100-large Job <= $6.50 Cap)
# ---------------------------------------------------------------------------

def run_v33_cloud_experiment(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from tokenizers import Tokenizer

    t_start = time.perf_counter()
    require(torch.cuda.is_available(), "NO_CUDA", "CUDA GPU required")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / float(GIB), 2)
    keep_d4_packed = bool(args.packed_d4 or (vram_gib < 60.0))
    log(f"SiliGoedel-V3.3 starting on {gpu_name} ({vram_gib} GiB VRAM, keep_d4_packed={keep_d4_packed})")

    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.bucket_checkpoint_dir) if args.bucket_checkpoint_dir else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _sync_to_bucket(src_file: Path) -> None:
        if ckpt_dir is not None and src_file.exists():
            dst = ckpt_dir / src_file.name
            shutil.copy2(src_file, dst)

    # 1. Download live ahrazzle/SiliGoedel-V3.2@06726556 directly (PI Directive #70!)
    log(f"Downloading live flagship {V32_REPO}@{V32_REV} ...")
    v32_dir = Path(
        snapshot_download(
            repo_id=V32_REPO,
            revision=V32_REV,
            allow_patterns=[
                "siligoedel_v3_2.slqw",
                "lora_k1_recovery.safetensors",
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "generation_config.json",
            ],
        )
    )
    slqw_path = v32_dir / "siligoedel_v3_2.slqw"
    v32_lora_path = v32_dir / "lora_k1_recovery.safetensors"
    cfg_path = v32_dir / "config.json"
    got_slqw_sha = sha256_file(slqw_path)
    got_lora_sha = sha256_file(v32_lora_path)
    require(got_slqw_sha == V32_SLQW_SHA256, "V32_SLQW_SHA", f"got {got_slqw_sha} != {V32_SLQW_SHA256}")
    require(got_lora_sha == V32_LORA_SHA256, "V32_LORA_SHA", f"got {got_lora_sha} != {V32_LORA_SHA256}")
    ver_slqw = verify_slqw4_file(slqw_path)
    require(ver_slqw["verify_ok"] is True, "SLQW_VERIFY", "siligoedel_v3_2.slqw verify failed")
    slqw_file_bytes = int(slqw_path.stat().st_size)
    log(f"Verified live V3.2 base archive ({slqw_file_bytes / float(GIB):.4f} GiB) & lora_k1 SHA-256")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    arch = GoedelArch.from_config_dict(cfg)
    tokenizer = Tokenizer.from_file(str(v32_dir / "tokenizer.json"))

    # 2. Load strictly disjoint NuminaMath-LEAN + Pure-Init datasets (ZERO held-out overlap!)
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

    test_ppl_chunks = build_pure_init_token_chunks(test_ppl_recs, tokenizer, seq_len=512)
    # Keep pure_val_masked 100% identical to V3.2!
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
    val_id_set = set(pure_val_masked["record_ids"])
    non_val_cal_recs = [r for r in cal_pure_recs if str(r["record_id"]) not in val_id_set]
    pure_cal_masked = build_pure_init_masked_chat_chunks(
        non_val_cal_recs,
        tokenizer,
        seq_len=512,
        eos_token_id=arch.eos_token_id,
        max_chunks=None,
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

    # Strict SHA-256 / record_id / statement_signature disjointness verification across ALL splits
    rec_by_id = {str(r["record_id"]): r for r in non_val_cal_recs}
    pure_cal_recs_ordered = [rec_by_id[rid] for rid in pure_cal_masked["record_ids"]]

    set_pcal = set(pure_cal_masked["record_ids"])
    set_pval = set(pure_val_masked["record_ids"])
    set_pppl = set(pure_ppl_masked["record_ids"])
    set_peval = {str(r["record_id"]) for r in test_eval_recs}
    for s_a, s_b, nm in (
        (set_pcal, set_pval, "cal/val"),
        (set_pcal, set_pppl, "cal/ppl"),
        (set_pcal, set_peval, "cal/eval"),
        (set_pval, set_pppl, "val/ppl"),
        (set_pval, set_peval, "val/eval"),
        (set_pppl, set_peval, "ppl/eval"),
    ):
        require(len(s_a & s_b) == 0, "SPLIT_OVERLAP", f"non-zero Pure-Init overlap on {nm}")

    sig_cal = {_norm_ws(str(r["statement_signature"])) for r in pure_cal_recs_ordered}
    sig_eval = {_norm_ws(str(r["statement_signature"])) for r in test_eval_recs}
    sig_ppl = {_norm_ws(str(r["statement_signature"])) for r in test_ppl_recs}
    require(len(sig_cal & sig_eval) == 0, "SIG_OVERLAP_EVAL", "statement signature overlap cal/eval")
    require(len(sig_cal & sig_ppl) == 0, "SIG_OVERLAP_PPL", "statement signature overlap cal/ppl")

    log(
        f"Disjoint datasets verified (0/0 overlap): Numina(eval=32, eval_m=32, val_m=16, cal_m=96) | "
        f"Pure-Init(cal_m={len(pure_cal_masked['chunks'])}, val_m={len(pure_val_masked['chunks'])}, "
        f"test_ppl={len(test_ppl_chunks)}, test_ppl_m={len(pure_ppl_masked['chunks'])}, test_eval={len(test_eval_recs)})"
    )

    # 3. Download upstream BF16 teacher shards and run streamed top-64 teacher pass (<4 min, <3.5 GiB VRAM)
    log(f"Downloading BF16 teacher {UPSTREAM_REPO}@{UPSTREAM_REV} for exact top-64 distillation ...")
    teacher_dir = Path(
        snapshot_download(
            repo_id=UPSTREAM_REPO,
            revision=UPSTREAM_REV,
            allow_patterns=["model.safetensors.index.json", "model-*.safetensors"],
        )
    )
    idx_data = json.loads((teacher_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    reader = LayerShardReader(teacher_dir, idx_data["weight_map"], arch.num_layers)
    stream_bs = 16 if vram_gib >= 60.0 else 4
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
    del reader
    gc.collect()
    torch.cuda.empty_cache()

    mc_val_chunks = list(numina["val_masked_chunks"]) + list(pure_val_masked["chunks"])
    mc_val_masks = list(numina["val_masked_masks"]) + list(pure_val_masked["masks"])
    mc_val_top64 = list(teacher_top64["numina_val_masked"]) + list(teacher_top64["pure_val_masked"])

    # 4. Unpack live siligoedel_v3_2.slqw onto GPU + load live V3.2 lora_k1 onto CPU & GPU
    log(f"Unpacking {slqw_path.name} (keep_d4_packed={keep_d4_packed}) ...")
    t_unp = time.perf_counter()
    q_sd, _ = unpack_slqw4_to_sd(
        slqw_path,
        device=args.device,
        keep_embed_on_cpu=True,
        keep_d4_packed=keep_d4_packed,
        verify_first=False,
    )
    model = Qwen35TextModelV33(arch, q_sd, device=args.device)
    model.prefill_chunk_bs = max(1, int(args.prefill_chunk_bs))
    alloc_gib = round(torch.cuda.memory_allocated() / float(GIB), 2)
    log(f"Unpacked V3.2 base in {time.perf_counter() - t_unp:.1f}s (resident_vram={alloc_gib} GiB)")

    v32_lora_cpu = load_lora_safetensors(v32_lora_path, device="cpu")
    model.lora_modules = {
        k: (a.to(args.device, dtype=torch.bfloat16), b.to(args.device, dtype=torch.bfloat16), sc)
        for k, (a, b, sc) in v32_lora_cpu.items()
    }

    # Verify exact V3.2 cold-reload probe SHA-256
    probe_ids = numina["eval_chunks"][0][:32]
    arm0_probe_sha = compute_probe_logits_sha256(model, probe_ids)
    anchor_exact_match = bool(arm0_probe_sha == V32_PROBE_LOGITS_SHA256)
    log(f"Arm 0 probe logits_sha256={arm0_probe_sha} (matches published V3.2={anchor_exact_match})")

    schmitt_cfg = make_v32_schmitt_cfg()
    eval_bs = int(args.eval_bs)

    # =========================================================================
    # ARM 0: Arm_V32_Anchor_Repro (Exact Live ahrazzle/SiliGoedel-V3.2)
    # =========================================================================
    log("=== ARM 0: Arm_V32_Anchor_Repro ===")
    arm0_nll = eval_all_four_splits(
        model,
        numina_eval=numina["eval_chunks"],
        pure_ppl=test_ppl_chunks,
        numina_eval_m=numina["eval_masked_chunks"],
        numina_eval_m_masks=numina["eval_masked_masks"],
        pure_ppl_m=pure_ppl_masked["chunks"],
        pure_ppl_m_masks=pure_ppl_masked["masks"],
        t_top64=teacher_top64,
        bf16_ref=teacher_metrics,
        batch_size=4,
    )
    log(
        f"Arm 0 NLL: Numina={arm0_nll['numina']['nll']:.6f} (m={arm0_nll['numina_masked']['nll']:.6f}) | "
        f"Pure={arm0_nll['pure_init']['nll']:.6f} (m={arm0_nll['pure_init_masked']['nll']:.6f})"
    )
    p6_arm0 = run_p6_prompts(model, tokenizer, max_new_tokens=128, schmitt_cfg=schmitt_cfg)
    arm0_jsonl = out_dir / "candidates_Arm_V32_Anchor_Repro.jsonl"
    arm0_eval = run_eval_80_arm(
        model,
        tokenizer,
        test_eval_recs,
        arm_name="Arm_V32_Anchor_Repro",
        out_jsonl=arm0_jsonl,
        k_eval=args.k_eval,
        max_new_tokens=args.max_new_tokens,
        eval_bs=eval_bs,
        base_seed=args.seed,
        temperature=0.6,
        top_p=0.95,
        schmitt_cfg=schmitt_cfg,
    )
    _sync_to_bucket(arm0_jsonl)
    write_sealed_json(out_dir / "ckpt_arm0.json", {"nll": arm0_nll, "eval": arm0_eval, "probe_sha256": arm0_probe_sha})
    _sync_to_bucket(out_dir / "ckpt_arm0.json")

    # =========================================================================
    # TRAINING-ONLY HARD-FAILURE MINING ROLLOUT (93 cal_train Pure-Init prompts)
    # =========================================================================
    log("=== Training-Only Hard-Failure Mining Rollout (cal_train_93) ===")
    pure_train_weights, mine_summary = mine_hard_training_failures(
        model,
        tokenizer,
        pure_cal_recs_ordered,
        pure_cal_masked["chunks"],
        pure_cal_masked["masks"],
        eval_bs=eval_bs,
        max_new_tokens=256,
        schmitt_cfg=schmitt_cfg,
        hard_weight=float(args.hard_replay_weight),
    )

    # Build 1:1 interleaved training stream (96 Numina masked + 93 Pure-Init masked = 189 chunks)
    train_chunks: list[list[int]] = []
    train_masks: list[list[int]] = []
    train_top64: list[tuple[Any, Any]] = []
    raw_weights: list[float] = []
    n_num = len(numina["cal_masked_chunks"])
    n_pur = len(pure_cal_masked["chunks"])
    for i in range(max(n_num, n_pur)):
        if i < n_num:
            train_chunks.append(numina["cal_masked_chunks"][i])
            train_masks.append(numina["cal_masked_masks"][i])
            train_top64.append(teacher_top64["numina_cal_masked"][i])
            raw_weights.append(1.0)
        if i < n_pur:
            train_chunks.append(pure_cal_masked["chunks"][i])
            train_masks.append(pure_cal_masked["masks"][i])
            train_top64.append(teacher_top64["pure_cal_masked"][i])
            raw_weights.append(pure_train_weights[i])
    mean_w = sum(raw_weights) / float(len(raw_weights))
    train_weights = [w / mean_w for w in raw_weights]
    train_mask_stats = validate_loss_mask_batch(train_chunks, train_masks, label="v33_interleaved_train")
    log(
        f"Interleaved training corpus: {len(train_chunks)} chunks (96 Numina + {n_pur} Pure-Init, "
        f"masked_tok_frac={train_mask_stats['masked_token_fraction']:.4f}, mean_w_norm=1.0)"
    )

    # =========================================================================
    # ARM 1: Arm_V32_SNREM_USWS (Zero-Training Sleep Spectral Consolidation)
    # =========================================================================
    log("=== ARM 1: Arm_V32_SNREM_USWS (Calibration-Only WT-NREM + USWS-MLP) ===")
    gram_cal_chunks = list(numina["cal_masked_chunks"][:32]) + list(pure_cal_masked["chunks"][:32])
    gram_cal_masks = list(numina["cal_masked_masks"][:32]) + list(pure_cal_masked["masks"][:32])
    arm1_lora_gpu, arm1_sel_summary = run_arm1_snrem_usws_selection(
        model,
        v32_lora_cpu,
        gram_cal_chunks,
        gram_cal_masks,
        mc_val_chunks,
        mc_val_masks,
        mc_val_top64,
        grid=SNREM_ARM1_GRID,
        eval_batch_size=4,
    )
    arm1_lora_path = work_dir / "lora_arm1_snrem_usws.safetensors"
    arm1_lora_sha, arm1_lora_bytes = save_lora_safetensors(arm1_lora_gpu, arm1_lora_path)
    _sync_to_bucket(arm1_lora_path)
    model.lora_modules = load_lora_safetensors(arm1_lora_path, device=args.device)
    arm1_probe_sha = compute_probe_logits_sha256(model, probe_ids)
    arm1_nll = eval_all_four_splits(
        model,
        numina_eval=numina["eval_chunks"],
        pure_ppl=test_ppl_chunks,
        numina_eval_m=numina["eval_masked_chunks"],
        numina_eval_m_masks=numina["eval_masked_masks"],
        pure_ppl_m=pure_ppl_masked["chunks"],
        pure_ppl_m_masks=pure_ppl_masked["masks"],
        t_top64=teacher_top64,
        bf16_ref=teacher_metrics,
        batch_size=4,
    )
    log(
        f"Arm 1 NLL: Numina={arm1_nll['numina']['nll']:.6f} (m={arm1_nll['numina_masked']['nll']:.6f}) | "
        f"Pure={arm1_nll['pure_init']['nll']:.6f} (m={arm1_nll['pure_init_masked']['nll']:.6f})"
    )
    p6_arm1 = run_p6_prompts(model, tokenizer, max_new_tokens=128, schmitt_cfg=schmitt_cfg)
    arm1_jsonl = out_dir / "candidates_Arm_V32_SNREM_USWS.jsonl"
    arm1_eval = run_eval_80_arm(
        model,
        tokenizer,
        test_eval_recs,
        arm_name="Arm_V32_SNREM_USWS",
        out_jsonl=arm1_jsonl,
        k_eval=args.k_eval,
        max_new_tokens=args.max_new_tokens,
        eval_bs=eval_bs,
        base_seed=args.seed,
        temperature=0.6,
        top_p=0.95,
        schmitt_cfg=schmitt_cfg,
    )
    _sync_to_bucket(arm1_jsonl)
    write_sealed_json(
        out_dir / "ckpt_arm1.json",
        {
            "selection": arm1_sel_summary,
            "lora_sha256": arm1_lora_sha,
            "lora_bytes": arm1_lora_bytes,
            "probe_sha256": arm1_probe_sha,
            "nll": arm1_nll,
            "eval": arm1_eval,
        },
    )
    _sync_to_bucket(out_dir / "ckpt_arm1.json")
    del arm1_lora_gpu
    model.lora_modules = {}
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # ARM 2: Arm_V33_FWHT_DC_SleepReplay_K2 (Mean-Centered FWHT DC-AC + REM->NREM)
    # =========================================================================
    log("=== ARM 2: Arm_V33_FWHT_DC_SleepReplay_K2 ===")
    nrem_gram_chunks = list(numina["cal_masked_chunks"][:24]) + list(pure_cal_masked["chunks"][:24])
    nrem_gram_masks = list(numina["cal_masked_masks"][:24]) + list(pure_cal_masked["masks"][:24])
    arm2_lora_r32, arm2_train_summary = train_arm2_fwht_dc_sleep_k2(
        model,
        v32_lora_cpu,
        train_chunks,
        train_masks,
        train_top64,
        train_weights,
        nrem_gram_chunks,
        nrem_gram_masks,
        mc_val_chunks,
        mc_val_masks,
        mc_val_top64,
        epochs=int(args.epochs),
        batch_size=int(args.train_bs),
        grad_accum=int(args.grad_accum),
        lr_ac=float(args.lr_ac),
        lr_dc=float(args.lr_dc),
        wd_ac=0.01,
        wd_dc=0.05,
        ce_weight=float(args.ce_weight),
        max_train_seconds=float(args.max_train_seconds),
        nrem_grid=NREM_ARM2_GRID,
        use_checkpoint=True,
        eval_batch_size=4,
    )
    arm2_lora_path = work_dir / "lora_arm2_v33_fwht_sleep_k2.safetensors"
    arm2_lora_sha, arm2_lora_bytes = save_lora_safetensors(arm2_lora_r32, arm2_lora_path)
    _sync_to_bucket(arm2_lora_path)
    del arm2_lora_r32
    model.lora_modules = load_lora_safetensors(arm2_lora_path, device=args.device)
    arm2_probe_sha = compute_probe_logits_sha256(model, probe_ids)

    arm2_nll = eval_all_four_splits(
        model,
        numina_eval=numina["eval_chunks"],
        pure_ppl=test_ppl_chunks,
        numina_eval_m=numina["eval_masked_chunks"],
        numina_eval_m_masks=numina["eval_masked_masks"],
        pure_ppl_m=pure_ppl_masked["chunks"],
        pure_ppl_m_masks=pure_ppl_masked["masks"],
        t_top64=teacher_top64,
        bf16_ref=teacher_metrics,
        batch_size=4,
    )
    log(
        f"Arm 2 NLL: Numina={arm2_nll['numina']['nll']:.6f} (m={arm2_nll['numina_masked']['nll']:.6f}) | "
        f"Pure={arm2_nll['pure_init']['nll']:.6f} (m={arm2_nll['pure_init_masked']['nll']:.6f})"
    )
    p6_arm2 = run_p6_prompts(model, tokenizer, max_new_tokens=128, schmitt_cfg=schmitt_cfg)
    arm2_jsonl = out_dir / "candidates_Arm_V33_FWHT_DC_SleepReplay_K2.jsonl"
    arm2_eval = run_eval_80_arm(
        model,
        tokenizer,
        test_eval_recs,
        arm_name="Arm_V33_FWHT_DC_SleepReplay_K2",
        out_jsonl=arm2_jsonl,
        k_eval=args.k_eval,
        max_new_tokens=args.max_new_tokens,
        eval_bs=eval_bs,
        base_seed=args.seed,
        temperature=0.6,
        top_p=0.95,
        schmitt_cfg=schmitt_cfg,
    )
    _sync_to_bucket(arm2_jsonl)
    write_sealed_json(
        out_dir / "ckpt_arm2.json",
        {
            "train": arm2_train_summary,
            "lora_sha256": arm2_lora_sha,
            "lora_bytes": arm2_lora_bytes,
            "probe_sha256": arm2_probe_sha,
            "nll": arm2_nll,
            "eval": arm2_eval,
        },
    )
    _sync_to_bucket(out_dir / "ckpt_arm2.json")

    # Upload Arm 1 + Arm 2 LoRAs to private staging repo before Arm 3 so artifacts are safe!
    staging_upload: dict[str, Any] = {"uploaded": False}
    if args.staging_repo:
        api = HfApi()
        api.create_repo(repo_id=args.staging_repo, repo_type="model", private=True, exist_ok=True)
        c_a2 = api.upload_file(
            path_or_fileobj=str(arm2_lora_path),
            path_in_repo=arm2_lora_path.name,
            repo_id=args.staging_repo,
            repo_type="model",
            commit_message="Upload Arm 2 candidate lora_arm2_v33_fwht_sleep_k2.safetensors",
        )
        c_a1 = api.upload_file(
            path_or_fileobj=str(arm1_lora_path),
            path_in_repo=arm1_lora_path.name,
            repo_id=args.staging_repo,
            repo_type="model",
            commit_message="Upload Arm 1 candidate lora_arm1_snrem_usws.safetensors",
        )
        staging_upload = {
            "uploaded": True,
            "staging_repo": args.staging_repo,
            "private": True,
            "arm1_commit": getattr(c_a1, "oid", str(c_a1)),
            "arm2_commit": getattr(c_a2, "oid", str(c_a2)),
        }

    model.lora_modules = {}
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # ARM 3: Arm_Null_MatchedCompute_K2 (Budget-Checked Causal Null Control)
    # =========================================================================
    elapsed_mins = (time.perf_counter() - t_start) / 60.0
    arm2_total_mins = (float(arm2_train_summary["train_wall_seconds"]) + float(arm2_eval["wall_seconds"])) / 60.0
    projected_mins = elapsed_mins + arm2_total_mins + 3.0
    arm3_skipped = projected_mins > float(args.max_wall_mins)
    arm3_lora_path = work_dir / "lora_arm3_null_matched_k2.safetensors"
    arm3_lora_sha = ""
    arm3_lora_bytes = 0
    arm3_probe_sha = ""

    if not arm3_skipped:
        log(
            f"=== ARM 3: Arm_Null_MatchedCompute_K2 (elapsed={elapsed_mins:.1f}m, "
            f"projected={projected_mins:.1f}m <= {args.max_wall_mins:.1f}m) ==="
        )
        arm3_lora_r32, arm3_train_summary = train_arm3_matched_compute_null(
            model,
            v32_lora_cpu,
            train_chunks,
            train_masks,
            train_top64,
            train_weights,
            mc_val_chunks,
            mc_val_masks,
            mc_val_top64,
            epochs=int(args.epochs),
            batch_size=int(args.train_bs),
            grad_accum=int(args.grad_accum),
            lr=float(args.lr_ac),
            wd=0.01,
            ce_weight=float(args.ce_weight),
            max_train_seconds=float(args.max_train_seconds),
            use_checkpoint=True,
            eval_batch_size=4,
        )
        arm3_lora_sha, arm3_lora_bytes = save_lora_safetensors(arm3_lora_r32, arm3_lora_path)
        _sync_to_bucket(arm3_lora_path)
        del arm3_lora_r32
        model.lora_modules = load_lora_safetensors(arm3_lora_path, device=args.device)
        arm3_probe_sha = compute_probe_logits_sha256(model, probe_ids)

        arm3_nll = eval_all_four_splits(
            model,
            numina_eval=numina["eval_chunks"],
            pure_ppl=test_ppl_chunks,
            numina_eval_m=numina["eval_masked_chunks"],
            numina_eval_m_masks=numina["eval_masked_masks"],
            pure_ppl_m=pure_ppl_masked["chunks"],
            pure_ppl_m_masks=pure_ppl_masked["masks"],
            t_top64=teacher_top64,
            bf16_ref=teacher_metrics,
            batch_size=4,
        )
        log(
            f"Arm 3 Null NLL: Numina={arm3_nll['numina']['nll']:.6f} (m={arm3_nll['numina_masked']['nll']:.6f}) | "
            f"Pure={arm3_nll['pure_init']['nll']:.6f} (m={arm3_nll['pure_init_masked']['nll']:.6f})"
        )
        p6_arm3 = run_p6_prompts(model, tokenizer, max_new_tokens=128, schmitt_cfg=schmitt_cfg)
        arm3_jsonl = out_dir / "candidates_Arm_Null_MatchedCompute_K2.jsonl"
        arm3_eval: dict[str, Any] = run_eval_80_arm(
            model,
            tokenizer,
            test_eval_recs,
            arm_name="Arm_Null_MatchedCompute_K2",
            out_jsonl=arm3_jsonl,
            k_eval=args.k_eval,
            max_new_tokens=args.max_new_tokens,
            eval_bs=eval_bs,
            base_seed=args.seed,
            temperature=0.6,
            top_p=0.95,
            schmitt_cfg=schmitt_cfg,
        )
        _sync_to_bucket(arm3_jsonl)
        if args.staging_repo:
            c_a3 = HfApi().upload_file(
                path_or_fileobj=str(arm3_lora_path),
                path_in_repo=arm3_lora_path.name,
                repo_id=args.staging_repo,
                repo_type="model",
                commit_message="Upload Arm 3 matched-compute null lora_arm3_null_matched_k2.safetensors",
            )
            staging_upload["arm3_commit"] = getattr(c_a3, "oid", str(c_a3))
        write_sealed_json(
            out_dir / "ckpt_arm3.json",
            {
                "train": arm3_train_summary,
                "lora_sha256": arm3_lora_sha,
                "lora_bytes": arm3_lora_bytes,
                "probe_sha256": arm3_probe_sha,
                "nll": arm3_nll,
                "eval": arm3_eval,
            },
        )
        _sync_to_bucket(out_dir / "ckpt_arm3.json")
    else:
        log(f"Skipping Arm 3 to stay inside budget cap (projected={projected_mins:.1f}m > {args.max_wall_mins:.1f}m)")
        arm3_train_summary = {"skipped_for_budget_cap": True, "elapsed_mins": round(elapsed_mins, 2)}
        arm3_nll = {}
        p6_arm3 = []
        arm3_eval = {"arm": "Arm_Null_MatchedCompute_K2", "skipped_for_budget_cap": True}

    # =========================================================================
    # COLD SUBPROCESS RELOAD VERIFICATION (Arm 2 r=32 + Arm 3 r=32 if ran)
    # =========================================================================
    model.lora_modules.clear()
    model.decoupled_lora_modules.clear()
    q_sd.clear()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    def _run_cold_check(label: str, l_path: Path, exp_sha: str) -> dict[str, Any]:
        log(f"Running cold subprocess reload verification for {label} ...")
        t_c = time.perf_counter()
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--verify-cold-reload-slqw", str(slqw_path),
            "--verify-cold-reload-lora", str(l_path),
            "--verify-cold-reload-cfg", str(cfg_path),
            "--verify-cold-reload-ids", ",".join(str(x) for x in probe_ids),
            "--verify-cold-reload-expected-sha", exp_sha,
            "--device", args.device,
        ]
        if keep_d4_packed:
            cmd.append("--verify-cold-reload-packed-d4")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        require(
            proc.returncode == 0 and "COLD_RELOAD_OK" in proc.stdout,
            "COLD_RELOAD_FAIL",
            f"{label}: rc={proc.returncode} out={proc.stdout[-300:]} err={proc.stderr[-300:]}",
        )
        rep = {
            "label": label,
            "verified": True,
            "delta_max_abs": 0.0,
            "keep_d4_packed": keep_d4_packed,
            "probe_tokens": len(probe_ids),
            "logits_sha256": exp_sha,
            "reload_wall_seconds": round(time.perf_counter() - t_c, 2),
        }
        log(f"Cold reload VERIFIED for {label} in {rep['reload_wall_seconds']}s (sha={exp_sha[:16]}...)")
        return rep

    cold_arm1 = _run_cold_check("Arm_V32_SNREM_USWS", arm1_lora_path, arm1_probe_sha)
    cold_arm2 = _run_cold_check("Arm_V33_FWHT_DC_SleepReplay_K2", arm2_lora_path, arm2_probe_sha)
    cold_arm3: dict[str, Any] = {"label": "Arm_Null_MatchedCompute_K2", "skipped": True}
    if not arm3_skipped:
        cold_arm3 = _run_cold_check("Arm_Null_MatchedCompute_K2", arm3_lora_path, arm3_probe_sha)

    arms_eval_dict: dict[str, Any] = {
        "Arm_V32_Anchor_Repro": arm0_eval,
        "Arm_V32_SNREM_USWS": arm1_eval,
        "Arm_V33_FWHT_DC_SleepReplay_K2": arm2_eval,
    }
    if not arm3_skipped:
        arms_eval_dict["Arm_Null_MatchedCompute_K2"] = arm3_eval

    receipt: dict[str, Any] = {
        "schema": "siligoedel_v33_cloud_receipt.v1",
        "hardware": {
            "gpu": gpu_name,
            "vram_total_gib": vram_gib,
            "keep_d4_packed": keep_d4_packed,
            "model_vram_alloc_gib": alloc_gib,
            "decode_eval_bs": eval_bs,
            "prefill_chunk_bs": int(args.prefill_chunk_bs),
        },
        "parent_anchor": {
            "repo_id": V32_REPO,
            "revision": V32_REV,
            "slqw_sha256": got_slqw_sha,
            "lora_k1_sha256": got_lora_sha,
            "archive_bytes": slqw_file_bytes,
            "archive_gib": round(float(slqw_file_bytes) / float(GIB), 4),
            "anchor_probe_logits_sha256": arm0_probe_sha,
            "anchor_probe_matches_published_v32": anchor_exact_match,
        },
        "dataset_splits": {
            "numina": numina["provenance"],
            "pure_init_masked": {
                "cal": pure_cal_masked["stats"],
                "val": pure_val_masked["stats"],
                "test_ppl": pure_ppl_masked["stats"],
                "interleaved_train": train_mask_stats,
                "overlap_record_ids": 0,
                "overlap_statement_signatures": 0,
            },
            "hard_failure_mining": mine_summary,
        },
        "bf16_teacher_eval": {
            "numina": teacher_metrics["numina_eval"],
            "pure_init": teacher_metrics["pure_ppl"],
            "numina_masked": teacher_metrics["numina_eval_masked"],
            "pure_init_masked": teacher_metrics["pure_ppl_masked"],
        },
        "nll_by_arm": {
            "Arm_V32_Anchor_Repro": arm0_nll,
            "Arm_V32_SNREM_USWS": arm1_nll,
            "Arm_V33_FWHT_DC_SleepReplay_K2": arm2_nll,
            "Arm_Null_MatchedCompute_K2": arm3_nll,
        },
        "arm1_snrem_usws_selection": arm1_sel_summary,
        "arm2_fwht_sleep_train": arm2_train_summary,
        "arm3_null_train": arm3_train_summary,
        "lora_artifacts": {
            "Arm_V32_Anchor_Repro": {"filename": "lora_k1_recovery.safetensors", "sha256": got_lora_sha, "rank": 16, "probe_sha256": arm0_probe_sha},
            "Arm_V32_SNREM_USWS": {"filename": arm1_lora_path.name, "sha256": arm1_lora_sha, "bytes": arm1_lora_bytes, "rank": 16, "probe_sha256": arm1_probe_sha},
            "Arm_V33_FWHT_DC_SleepReplay_K2": {"filename": arm2_lora_path.name, "sha256": arm2_lora_sha, "bytes": arm2_lora_bytes, "rank": 32, "probe_sha256": arm2_probe_sha},
            "Arm_Null_MatchedCompute_K2": {"filename": arm3_lora_path.name, "sha256": arm3_lora_sha, "bytes": arm3_lora_bytes, "rank": 32, "probe_sha256": arm3_probe_sha, "skipped": arm3_skipped},
        },
        "p6_by_arm": {
            "Arm_V32_Anchor_Repro": p6_arm0,
            "Arm_V32_SNREM_USWS": p6_arm1,
            "Arm_V33_FWHT_DC_SleepReplay_K2": p6_arm2,
            "Arm_Null_MatchedCompute_K2": p6_arm3,
        },
        "arms": arms_eval_dict,
        "cold_reload_by_arm": {
            "Arm_V32_SNREM_USWS": cold_arm1,
            "Arm_V33_FWHT_DC_SleepReplay_K2": cold_arm2,
            "Arm_Null_MatchedCompute_K2": cold_arm3,
        },
        "cold_reload_arm2": cold_arm2,
        "staging_upload": staging_upload,
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }
    receipt_path = out_dir / "v33_cloud_receipt.json"
    r_sha = write_sealed_json(receipt_path, receipt)
    _sync_to_bucket(receipt_path)
    log(f"SiliGoedel-V3.3 Cloud Experiment COMPLETE in {receipt['total_wall_seconds']}s (receipt_sha={r_sha[:16]}...)")
    return receipt


# ---------------------------------------------------------------------------
# 10. End-to-End CPU Selftest (<150 MiB RAM, Zero GPU, All 4 Arms + Cold Reload!)
# ---------------------------------------------------------------------------

def run_v33_full_cpu_selftest() -> None:
    import torch
    import torch.nn.functional as F
    from siligoedel_v32b_core import (
        FLAG_KN_APPLIED,
        FLAG_VIT_STRIPPED,
        pack_tensor_torch,
        write_slqw4_streaming,
    )

    core_rep = run_v33_core_cpu_selftest()
    torch.manual_seed(2026)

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

    target_keys = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
        "model.language_model.layers.1.self_attn.q_proj.weight",
        "model.language_model.layers.1.self_attn.o_proj.weight",
        "model.language_model.layers.1.mlp.down_proj.weight",
    ]
    v32_lora_cpu: dict[str, tuple[Any, Any, float]] = {}
    for tk in target_keys:
        out_f, in_f = raw_sd[tk].shape
        a0 = (torch.randn(4, in_f) * 0.05 + 0.02).to(torch.bfloat16)
        b0 = (torch.randn(out_f, 4) * 0.05).to(torch.bfloat16)
        v32_lora_cpu[tk] = (a0, b0, 0.5)

    train_chunks = [[int((i * 7 + j * 3) % 120 + 2) for j in range(17)] for i in range(4)]
    val_chunks = [[int((i * 11 + j * 5) % 120 + 2) for j in range(17)] for i in range(2)]
    train_masks = [[0] * 6 + [1] * 7 + [0] * 3 for _ in range(4)]
    val_masks = [[0] * 7 + [1] * 6 + [0] * 3 for _ in range(2)]
    train_weights = [1.2, 0.8, 1.2, 0.8]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        slqw_p = td_p / "tiny_v32.slqw"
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
        packed_list: list[tuple[dict[str, Any], bytes]] = []
        for t_name, t_val in sorted(raw_sd.items()):
            cls = classify_goedel_tensor(t_name)
            require(cls is not None, "ST_BAD_CLS", f"unclassified {t_name}")
            grp, cid, res = cls
            raw_b, _, sqnr, rt = pack_tensor_torch(t_val, cid, return_dq=False)
            packed_list.append(
                (
                    {
                        "name": t_name,
                        "group": grp,
                        "codec_id": cid,
                        "residency": res,
                        "shape": list(t_val.shape),
                        "sqnr_db": sqnr,
                        "quant_rt_err": rt,
                    },
                    raw_b,
                )
            )
        write_slqw4_streaming(slqw_p, arch, packed_list, flags=(FLAG_KN_APPLIED | FLAG_VIT_STRIPPED))
        ver_t = verify_slqw4_file(slqw_p)
        require(ver_t["verify_ok"] is True and int(slqw_p.stat().st_size) > 0, "ST_SLQW_VER", "verify_slqw4_file failed")
        q_sd, _ = unpack_slqw4_to_sd(slqw_p, device="cpu", keep_embed_on_cpu=True, keep_d4_packed=False)
        model = Qwen35TextModelV33(arch, q_sd, device="cpu")

        # Synthetic teacher top-64 from raw_sd
        t_model = Qwen35TextModelV33(arch, {k: v.clone() for k, v in raw_sd.items()}, device="cpu")
        _, train_t64 = eval_nll_and_top64(t_model, train_chunks, masks=train_masks, capture_top64=True, batch_size=2)
        _, val_t64 = eval_nll_and_top64(t_model, val_chunks, masks=val_masks, capture_top64=True, batch_size=2)

        # 1. Test Arm 1 selection (USWS-MLP + USWS-Attn + Bilateral + RandSpecNull)
        arm1_lora, arm1_sum = run_arm1_snrem_usws_selection(
            model, v32_lora_cpu, train_chunks, train_masks, val_chunks, val_masks, val_t64,
            grid=((0.05, 0.7), (0.15, 0.4)), eval_batch_size=2,
        )
        require(len(arm1_lora) == 6, "ST_ARM1_CNT", "bad arm1 adapter count")
        require(
            arm1_sum["causal_controls_at_selected"]["usws_mlp_beats_rand_null_cal_drift"] is True,
            "ST_ARM1_DRIFT",
            "USWS-MLP failed to beat RandSpecNull on cal drift",
        )

        # 2. Test mask == 0 exact zero-gradient invariance on DecoupledFWHTDCLoRA with use_checkpoint=True & bs=2!
        dec_test = {k: DecoupledFWHTDCLoRA(a, b, sc, block_size=64) for k, (a, b, sc) in v32_lora_cpu.items()}
        model.lora_modules = {}
        model.decoupled_lora_modules = dec_test
        tk0 = "model.language_model.layers.0.mlp.down_proj.weight"
        dm0 = dec_test[tk0]

        def _dec_grads(t_chunks: Any, t_t64: Any) -> tuple[float, Any, Any]:
            for dm in dec_test.values():
                for p in dm.all_parameters():
                    if p.grad is not None:
                        p.grad.zero_()
            lv = _run_masked_microbatch_backward(
                model, t_chunks, train_masks[:2], t_t64, [1.0, 1.0],
                ce_weight=0.25, loss_scale=1.0, use_checkpoint=True,
            )
            return lv, dm0.a_ac.grad.detach().clone(), dm0.a_dc_hat.grad.detach().clone()

        la, gac_a, gdc_a = _dec_grads(train_chunks[:2], train_t64[:2])
        # Perturb EVERY loss_mask == 0 target token & teacher logit!
        pert_chunks = [list(c) for c in train_chunks[:2]]
        pert_t64 = [(ti.clone(), tv.clone()) for ti, tv in train_t64[:2]]
        for bi in range(2):
            for j, mv in enumerate(train_masks[bi]):
                if mv == 0:
                    pert_t64[bi][1][j] = pert_t64[bi][1][j] * -2.0 - 1.5
                    # Note: modifying chunk[j+1] changes input at j+1 too, so test target-only via tv perturbation
        lb, gac_b, gdc_b = _dec_grads(train_chunks[:2], pert_t64)
        require(la == lb, "ST_DEC_MASK_LOSS", f"{la} != {lb}")
        require(float((gac_a - gac_b).abs().amax().item()) == 0.0, "ST_DEC_AC_LEAK", "AC grad leaked on mask=0")
        require(float((gdc_a - gdc_b).abs().amax().item()) == 0.0, "ST_DEC_DC_LEAK", "DC grad leaked on mask=0")
        require(float(gac_a.abs().sum().item()) > 0.0 and float(gdc_a.abs().sum().item()) > 0.0, "ST_DEC_ZERO_GRAD", "zero grad")

        # 3. Test full Arm 2 (REM-1 -> NREM-1 -> REM-2 -> NREM-2, bs=2, use_checkpoint=True) + lossless r=32 export
        arm2_lora, arm2_sum = train_arm2_fwht_dc_sleep_k2(
            model, v32_lora_cpu, train_chunks, train_masks, train_t64, train_weights,
            train_chunks[:2], train_masks[:2], val_chunks, val_masks, val_t64,
            epochs=2, batch_size=2, grad_accum=1, lr_ac=1e-3, lr_dc=5e-4,
            nrem_grid=((0.05, 0.75), (0.15, 0.5)), use_checkpoint=True, eval_batch_size=2,
        )
        require(len(arm2_sum["nrem_phases"]) == 2, "ST_ARM2_NREM_CNT", "expected 2 NREM phases")
        require(arm2_lora[tk0][0].shape == (8, 128), "ST_ARM2_R32_SHAPE", f"bad shape {arm2_lora[tk0][0].shape}")
        require(arm2_sum["max_zero_dc_residual_after_proj"] < 1e-5, "ST_ARM2_DC_RES", "DC residual too large")

        # 4. Test full Arm 3 (Matched-Compute Null r=32, bs=2, use_checkpoint=True)
        arm3_lora, arm3_sum = train_arm3_matched_compute_null(
            model, v32_lora_cpu, train_chunks, train_masks, train_t64, train_weights,
            val_chunks, val_masks, val_t64,
            epochs=2, batch_size=2, grad_accum=1, lr=1e-3, use_checkpoint=True, eval_batch_size=2,
        )
        require(arm3_lora[tk0][0].shape == (8, 128), "ST_ARM3_R32_SHAPE", "bad null shape")
        require(arm3_sum["opt_steps"] == arm2_sum["opt_steps"], "ST_MATCHED_STEPS", "step count mismatch")

        # 5. Test Cold Subprocess Reload Parity on Arm 2's r=32 exported safetensors!
        arm2_p = td_p / "tiny_arm2.safetensors"
        save_lora_safetensors(arm2_lora, arm2_p)
        model.decoupled_lora_modules = {}
        model.lora_modules = load_lora_safetensors(arm2_p, device="cpu")
        probe_ids = [2, 5, 9, 13]
        exp_sha = compute_probe_logits_sha256(model, probe_ids)
        cmd = [
            sys.executable, "-I", "-B", str(Path(__file__).resolve()),
            "--verify-cold-reload-slqw", str(slqw_p),
            "--verify-cold-reload-lora", str(arm2_p),
            "--verify-cold-reload-cfg", str(cfg_p),
            "--verify-cold-reload-ids", ",".join(str(x) for x in probe_ids),
            "--verify-cold-reload-expected-sha", exp_sha,
            "--device", "cpu",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        require(proc.returncode == 0 and "COLD_RELOAD_OK" in proc.stdout, "ST_COLD_FAIL", f"err={proc.stderr}")

    print(
        f"V33_FULL_CPU_SELFTEST_OK (core={core_rep['h64_dc_ac_identities']}, "
        f"wt_beats_null={core_rep['wt_beats_rand_null_cal_drift']}, "
        f"arm1_usws=OK, arm2_decoupled_mask_inv=EXACT, arm2_nrem=2, "
        f"arm3_matched_steps={arm3_sum['opt_steps']}, cold_reload_r32=EXACT)"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SiliGoedel-V3.3 Sleep Consolidation + Mean-Centered FWHT Cloud Experiment")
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
    p.add_argument("--out-dir", type=str, default="/tmp/v33_out")
    p.add_argument("--work-dir", type=str, default="/tmp/v33_work")
    p.add_argument("--bucket-checkpoint-dir", type=str, default="")
    p.add_argument("--staging-repo", type=str, default="")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--train-bs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr-ac", type=float, default=5.0e-5)
    p.add_argument("--lr-dc", type=float, default=2.5e-5)
    p.add_argument("--ce-weight", type=float, default=0.25)
    p.add_argument("--hard-replay-weight", type=float, default=1.35)
    p.add_argument("--max-train-seconds", type=float, default=1200.0)
    p.add_argument("--k-eval", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--eval-bs", type=int, default=40)
    p.add_argument("--prefill-chunk-bs", type=int, default=16)
    p.add_argument("--max-wall-mins", type=float, default=135.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--packed-d4", action="store_true")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.verify_cold_reload_slqw:
        run_cold_reload_verifier_child(args)
        return
    if args.cpu_selftest:
        run_v33_full_cpu_selftest()
        return
    require(
        bool(args.cal_train_file) and bool(args.test_ppl_file) and bool(args.test_eval_file),
        "MISSING_DATA",
        "pass --cal-train-file, --test-ppl-file, and --test-eval-file",
    )
    run_v33_cloud_experiment(args)


if __name__ == "__main__":
    main()
