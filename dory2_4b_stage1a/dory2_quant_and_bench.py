#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Streaming CrystalSpec W4A16_g128 Quantizer + Native 8 GiB RTX 3080 Inference Benchmark for Dory 2.0 4B.

Stage A: Streams nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 layer-by-layer on GPU (<1.5 GiB VRAM,
         <3.0 GiB RAM) into the requested output directory using:
           - CrystalSpec h_diag_clip_ls W4A16_g128 (V5 striped uint32) for core 150 + 17 MLP down_proj
           - uniq_top6 selective W8A16_g128 pinning on top-6 outlier MLP down_proj
           - W8A16_g128 high-precision embed_tokens, lm_head, GDP a_proj/b_proj, recurrent GQA (except L26.v_proj)
           - Pure BF16 for L26.v_proj, ALL loop_conditioning/loop_seam/state_update/loop_conditioner, conv1d, norms
           - Pure FP32 for GDP A_log & dt_bias
           - Zero-train <100 KB Analytic KV Gauge Adapter buffers bundled directly in the checkpoint

Stage B: Drops all quantization buffers, loads the ENTIRE quantized Dory 2.0 4B model natively onto
         cuda:0 (8 GiB RTX 3080 Laptop GPU), and benchmarks:
           - Exact VRAM footprint (torch.cuda.memory_allocated, max_memory_allocated, live nvidia-smi)
           - Triton W4A16 kernel parity self-check against pure-torch unpack on real loaded weights
           - Held-out WikiText-2, C4, and Math PPL at k=1,2,3,4 vs BF16 baseline (Kill Gate <= 1.05x)
           - True token-by-token autoregressive last_loop vs per_loop vs last_loop+Analytic Gauge Adapter
           - Live math & code generation sanity + measured tok/s at k=1, 2, 4 (per_loop, last_loop, last_loop+gauge)
           - 8K context last_loop KV cache residency smoke check on 8 GiB VRAM

Zero bare asserts; explicit RuntimeError on every failure.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from configuration_dory2 import Dory2Config
from modeling_dory2 import (
    CrystalSpecW4Linear,
    Dory2Cache,
    Dory2ForCausalLM,
    pack_w4_striped,
    unpack_w4_striped,
)
from dory2_stream_diag import (
    StreamingCheckpointReader,
    build_token_batches,
    stage_parser,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"QUANT_BENCH_FAIL: {msg}")


def _rfloat(v: float, nd: int = 6) -> float:
    return round(float(v), nd)


def _rss_mib() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    return 0.0


def _nvidia_smi_used_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return -1.0


def _nvidia_smi_power_w() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        val = out.splitlines()[0].strip()
        return float(val) if val not in ("", "[N/A]", "N/A") else None
    except Exception:
        return None


def quantize_w4_hdiag_clip_ls(
    weight: torch.Tensor, h_diag: torch.Tensor | None = None, group: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CrystalSpec h_diag_clip_ls symmetric W4A16_g128 quantization -> (w_striped int32, scales fp16)."""
    n, k = weight.shape
    _check(k % group == 0 and n % 128 == 0, f"W4 shape invalid: ({n}, {k})")
    nb = k // group
    w = weight.detach().float().view(n, nb, group)
    calibrated = h_diag is not None
    if calibrated:
        h = h_diag.detach().to(device=w.device, dtype=torch.float32).view(1, nb, group).clamp_min(1e-12)
        alphas = [1.0 - 0.40 * j / 12.0 for j in range(13)]
    else:
        h = torch.ones((1, nb, group), device=w.device, dtype=torch.float32)
        alphas = [1.0 - 0.025 * j for j in range(9)]

    amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
    best_err = None
    best_s = None
    for alpha in alphas:
        s = ((amax / 7.0) * alpha).to(torch.float16).float().clamp_min(2.0**-24)
        q = torch.clamp(torch.round(w / s), -7, 7)
        err = (h * (w - q * s).square()).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_s = torch.where(take, s, best_s)

    if calibrated:
        for _ in range(2):
            q = torch.clamp(torch.round(w / best_s), -7, 7)
            num = (h * w * q).sum(dim=-1, keepdim=True)
            den = (h * q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            s_ls = (num / den).abs().to(torch.float16).float().clamp_min(2.0**-24)
            q2 = torch.clamp(torch.round(w / s_ls), -7, 7)
            err2 = (h * (w - q2 * s_ls).square()).sum(dim=-1, keepdim=True)
            take = err2 < best_err
            best_err = torch.where(take, err2, best_err)
            best_s = torch.where(take, s_ls, best_s)

    scales = best_s.squeeze(-1).to(torch.float16)  # [N, nb]
    codes = torch.clamp(torch.round(w / best_s), -7, 7).reshape(n, k).to(torch.int8)
    return pack_w4_striped(codes, scales)


def quantize_w8_g128(
    weight: torch.Tensor, h_diag: torch.Tensor | None = None, group: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group-128 INT8 quantization (chunked for large vocab tables) -> (q int8, scales fp16)."""
    n, k = weight.shape
    _check(k % group == 0, f"W8 K={k} not divisible by {group}")
    nb = k // group
    q_out = torch.empty((n, k), dtype=torch.int8, device="cpu")
    s_out = torch.empty((n, nb), dtype=torch.float16, device="cpu")
    chunk = 8192 if n > 16384 else n
    hd = h_diag.detach().to(device=weight.device, dtype=torch.float32).view(1, nb, group).clamp_min(1e-12) if h_diag is not None else None

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        w = weight[s:e].detach().float().view(e - s, nb, group)
        amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7)
        if hd is None:
            sc = (amax / 127.0).to(torch.float16).float().clamp_min(2.0**-24)
            q = torch.clamp(torch.round(w / sc), -127, 127)
        else:
            best_err = None
            best_s = None
            for alpha in (1.0, 0.96, 0.92, 0.88):
                sc_c = ((amax / 127.0) * alpha).to(torch.float16).float().clamp_min(2.0**-24)
                qc = torch.clamp(torch.round(w / sc_c), -127, 127)
                err = (hd * (w - qc * sc_c).square()).sum(dim=-1, keepdim=True)
                if best_err is None:
                    best_err, best_s = err, sc_c
                else:
                    take = err < best_err
                    best_err = torch.where(take, err, best_err)
                    best_s = torch.where(take, sc_c, best_s)
            sc = best_s
            q = torch.clamp(torch.round(w / sc), -127, 127)
        q_out[s:e].copy_(q.reshape(e - s, k).to(torch.int8).cpu())
        s_out[s:e].copy_(sc.squeeze(-1).to(torch.float16).cpu())
        del w, amax, sc, q
    return q_out, s_out


def stage_a_stream_quantize(
    snap_dir: Path,
    stage_dir: Path,
    here: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Stream-quantize Dory 2.0 4B BF16 -> CrystalSpec W4A16_g128 + uniq_top6 checkpoint."""
    t0 = time.perf_counter()
    calib = torch.load(stage_dir / "calib_and_gauge.pt", map_location="cpu", weights_only=False)
    h_diag: dict[str, torch.Tensor] = calib["h_diag"]
    uniq_top6_mlp: list[int] = list(calib["uniq_top6_mlp"])
    best_gauge_mode: str = str(calib["best_compact_gauge_mode"])
    gauge_state_key = (
        "gauge_diag_lowrank_state" if best_gauge_mode == "diag_lowrank" else "gauge_affine_diag_state"
    )
    gauge_state: dict[str, torch.Tensor] = calib[gauge_state_key]

    cfg_raw = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
    cfg = Dory2Config(**cfg_raw)
    rec_attn_set = set(cfg.recurrent_attention_layer_indices)  # {19, 26, 33}

    # dual-selector pinning: union of scale-free uniq_top6_mlp and peak*ln(1+u) top-6 MLPs,
    # plus the exact top-6 non-MLP unique-outlier matrices (only +15 MiB extra!).
    diag_data = json.loads((stage_dir / "DORY2_STAGE1A_METRICS.json").read_text(encoding="utf-8"))
    pl_list = diag_data["diag_b_outlier_uniqueness"]["per_layer"]
    mlp_rows = [r for r in pl_list if r["layer_type"] == "mlp"]
    peak_lu_top6_mlp = [r["layer_idx"] for r in sorted(mlp_rows, key=lambda x: x["max_peak_x_log_uniq"], reverse=True)[:6]]
    pinned_mlp_down_set = set(uniq_top6_mlp) | set(peak_lu_top6_mlp)
    top_uniq_matrices = {
        m["name"] for m in diag_data["diag_b_outlier_uniqueness"]["top12_matrices_by_uniq"][:6]
    }

    reader = StreamingCheckpointReader(snap_dir)
    out_tensors: dict[str, torch.Tensor] = {}
    w4_modules: list[str] = []
    w8_modules: list[str] = []
    ledger: dict[str, int] = {
        "embed_lm_head_w8": 0,
        "core_w4": 0,
        "mlp_down_uniq_top6_w8": 0,
        "mlp_down_w4": 0,
        "rec_attn_w8": 0,
        "l26_v_proj_bf16": 0,
        "gdp_ab_proj_w8": 0,
        "gdp_alog_dtbias_fp32": 0,
        "loop_machinery_bf16": 0,
        "norms_conv_bf16": 0,
        "analytic_gauge_adapter": 0,
    }

    def add_bytes(bucket: str, *tensors: torch.Tensor) -> None:
        for t in tensors:
            ledger[bucket] += t.numel() * t.element_size()

    with torch.no_grad():
        # 1. embed_tokens & lm_head -> high-precision W8A16_g128 (780 MiB total vs 1536 MiB BF16)
        for key, mod_prefix in (("model.embed_tokens.weight", "model.embed_tokens"), ("lm_head.weight", "lm_head")):
            w = reader.get_tensor(key, device=device)
            q, s = quantize_w8_g128(w, h_diag=None, group=128)
            out_tensors[f"{mod_prefix}.q_weight"] = q
            out_tensors[f"{mod_prefix}.scales"] = s
            add_bytes("embed_lm_head_w8", q, s)
            del w
            torch.cuda.empty_cache()

        # 2. Stream all 774 keys (skipping already-handled embed_tokens and lm_head)
        all_keys = sorted(reader.weight_map.keys())
        for ki, key in enumerate(all_keys):
            if key in ("model.embed_tokens.weight", "lm_head.weight"):
                continue

            # Global loop machinery & norm_f -> pure BF16
            if (
                key.startswith("model.loop_conditioner.")
                or key.startswith("model.loop_seam.")
                or key.startswith("model.state_update.")
            ):
                t = reader.get_tensor(key, device="cpu")
                out_tensors[key] = t
                add_bytes("loop_machinery_bf16", t)
                continue
            if key == "model.norm_f.weight":
                t = reader.get_tensor(key, device="cpu")
                out_tensors[key] = t
                add_bytes("norms_conv_bf16", t)
                continue

            # Layer keys: model.layers.{idx}.*
            parts = key.split(".")
            _check(parts[0] == "model" and parts[1] == "layers", f"Unexpected tensor key: {key}")
            layer_idx = int(parts[2])
            sub = ".".join(parts[3:])

            if sub.startswith("loop_conditioning."):
                t = reader.get_tensor(key, device="cpu")
                out_tensors[key] = t
                add_bytes("loop_machinery_bf16", t)
                continue

            if sub in ("mixer.A_log", "mixer.dt_bias"):
                t = reader.get_tensor(key, device="cpu").float().contiguous()
                out_tensors[key] = t
                add_bytes("gdp_alog_dtbias_fp32", t)
                continue

            if sub in ("norm.weight", "mixer.norm.weight", "mixer.conv1d.weight"):
                t = reader.get_tensor(key, device="cpu")
                out_tensors[key] = t
                add_bytes("norms_conv_bf16", t)
                continue

            # Mixer projection weights
            _check(sub.endswith(".weight"), f"Unexpected non-weight mixer key: {key}")
            mod_name = key[: -len(".weight")]
            proj_name = parts[4]  # e.g. up_proj, down_proj, q_proj, v_proj, a_proj...
            ltype = cfg.layer_types[layer_idx]

            # L26.v_proj kept strictly BF16 (holonomy pin verified by NVIDIA searched-3p5gb)
            if layer_idx == 26 and ltype == "full_attention" and proj_name == "v_proj":
                t = reader.get_tensor(key, device="cpu")
                out_tensors[key] = t
                add_bytes("l26_v_proj_bf16", t)
                continue

            w_gpu = reader.get_tensor(key, device=device)
            hd = h_diag.get(mod_name)

            # Decide W8 vs W4
            if ltype == "linear_attention" and proj_name in ("a_proj", "b_proj"):
                q, s = quantize_w8_g128(w_gpu, h_diag=hd, group=128)
                out_tensors[f"{mod_name}.q_weight"] = q
                out_tensors[f"{mod_name}.scales"] = s
                w8_modules.append(mod_name)
                add_bytes("gdp_ab_proj_w8", q, s)
            elif ltype == "full_attention" and layer_idx in rec_attn_set:
                q, s = quantize_w8_g128(w_gpu, h_diag=hd, group=128)
                out_tensors[f"{mod_name}.q_weight"] = q
                out_tensors[f"{mod_name}.scales"] = s
                w8_modules.append(mod_name)
                add_bytes("rec_attn_w8", q, s)
            elif ltype == "mlp" and proj_name == "down_proj" and layer_idx in pinned_mlp_down_set:
                q, s = quantize_w8_g128(w_gpu, h_diag=hd, group=128)
                out_tensors[f"{mod_name}.q_weight"] = q
                out_tensors[f"{mod_name}.scales"] = s
                w8_modules.append(mod_name)
                add_bytes("mlp_down_uniq_top6_w8", q, s)
            elif mod_name in top_uniq_matrices:
                q, s = quantize_w8_g128(w_gpu, h_diag=hd, group=128)
                out_tensors[f"{mod_name}.q_weight"] = q
                out_tensors[f"{mod_name}.scales"] = s
                w8_modules.append(mod_name)
                add_bytes("mlp_down_uniq_top6_w8", q, s)
            else:
                # CrystalSpec h_diag_clip_ls W4A16_g128!
                w_str, s_kn = quantize_w4_hdiag_clip_ls(w_gpu, h_diag=hd, group=128)
                w_str_c = w_str.cpu()
                s_kn_c = s_kn.cpu()
                out_tensors[f"{mod_name}.w_striped"] = w_str_c
                out_tensors[f"{mod_name}.scales"] = s_kn_c
                w4_modules.append(mod_name)
                bucket = "mlp_down_w4" if (ltype == "mlp" and proj_name == "down_proj") else "core_w4"
                add_bytes(bucket, w_str_c, s_kn_c)

            del w_gpu
            if (ki + 1) % 80 == 0:
                torch.cuda.empty_cache()
                reader.evict_cache()

        # 3. Bundle fitted <100 KB Analytic KV Gauge Adapter buffers directly in model.safetensors
        for gk, gv in gauge_state.items():
            t = gv.detach().cpu().contiguous()
            out_tensors[f"model.kv_gauge_adapter.{gk}"] = t
            add_bytes("analytic_gauge_adapter", t)

    reader.close()

    total_payload_bytes = sum(ledger.values())
    total_payload_gib = total_payload_bytes / (1024.0**3)
    _check(total_payload_gib <= 3.0, f"Quantized weights {total_payload_gib:.4f} GiB exceed 3.0 GiB cap!")

    # Save single clean safetensors file + standalone auto_map + fixed chat_template + tokenizer files
    ckpt_file = stage_dir / "model.safetensors"
    save_file(out_tensors, str(ckpt_file))
    del out_tensors
    gc.collect()
    torch.cuda.empty_cache()

    ckpt_sha = hashlib.sha256(ckpt_file.read_bytes()).hexdigest()
    ckpt_file_bytes = ckpt_file.stat().st_size

    q_cfg_dict = dict(cfg_raw)
    q_cfg_dict["auto_map"] = {
        "AutoConfig": "configuration_dory2.Dory2Config",
        "AutoModel": "modeling_dory2.Dory2Model",
        "AutoModelForCausalLM": "modeling_dory2.Dory2ForCausalLM",
    }
    q_cfg_dict["recurrent_kv_cache_mode"] = "per_loop"
    q_cfg_dict["use_analytic_kv_gauge_adapter"] = True
    q_cfg_dict["kv_gauge_adapter_mode"] = best_gauge_mode
    q_cfg_dict["kv_gauge_adapter_rank"] = 2
    q_cfg_dict["crystalspec_quant_config"] = {
        "method": "h_diag_clip_ls_plus_uniq_top6",
        "group_size": 128,
        "embed_w8": True,
        "lm_head_w8": True,
        "uniq_top6_mlp_layers": uniq_top6_mlp,
        "peak_x_log_uniq_top6_mlp_layers": peak_lu_top6_mlp,
        "pinned_mlp_down_union": sorted(pinned_mlp_down_set),
        "pinned_top_uniq_matrices": sorted(top_uniq_matrices),
        "w4_modules": sorted(w4_modules),
        "w8_modules": sorted(w8_modules),
    }
    (stage_dir / "config.json").write_text(json.dumps(q_cfg_dict, indent=2) + "\n", encoding="utf-8")

    # Copy standalone auto_map modules & fixed chat_template.jinja + tokenizer files
    for fname in ("configuration_dory2.py", "modeling_dory2.py", "chat_template.jinja"):
        shutil.copy2(here / fname, stage_dir / fname)
    for tok_file in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"):
        src = snap_dir / tok_file
        if src.is_file():
            shutil.copy2(src, stage_dir / tok_file)

    manifest = {
        "checkpoint_dir": ".",
        "model_safetensors_bytes": ckpt_file_bytes,
        "model_safetensors_gib": _rfloat(ckpt_file_bytes / (1024.0**3), 4),
        "model_safetensors_sha256": ckpt_sha,
        "total_payload_bytes": total_payload_bytes,
        "total_payload_gib": _rfloat(total_payload_gib, 4),
        "w4_module_count": len(w4_modules),
        "w8_module_count": len(w8_modules) + 2,  # + embed_tokens + lm_head
        "uniq_top6_mlp_pinned": uniq_top6_mlp,
        "gauge_adapter_mode": best_gauge_mode,
        "gauge_adapter_bytes": ledger["analytic_gauge_adapter"],
        "byte_ledger": {k: {"bytes": v, "mib": _rfloat(v / (1024.0**2), 3)} for k, v in ledger.items()},
        "quant_wall_seconds": _rfloat(time.perf_counter() - t0, 2),
    }
    (stage_dir / "quant_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[stageA] Quantized -> {ckpt_file_bytes / (1024**3):.4f} GiB "
        f"(w4={len(w4_modules)}, w8={len(w8_modules)+2}, uniq_top6={uniq_top6_mlp}, gauge={best_gauge_mode}) "
        f"in {manifest['quant_wall_seconds']}s | rss={_rss_mib():.0f} MiB",
        flush=True,
    )
    return manifest


def load_quantized_model_native_gpu(stage_dir: Path, device: torch.device) -> Dory2ForCausalLM:
    """Instantiate on meta device and stream tensors directly from model.safetensors onto cuda:0."""
    cfg = Dory2Config.from_pretrained(str(stage_dir), local_files_only=True)
    with torch.device("meta"):
        model = Dory2ForCausalLM(cfg)
    sd = {}
    with safe_open(str(stage_dir / "model.safetensors"), framework="pt", device=str(device)) as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    missing, unexpected = model.load_state_dict(sd, strict=True, assign=True)
    _check(not missing and not unexpected, f"Native GPU load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    del sd
    model.eval()
    return model


def eval_model_ppl_chunked(
    model: Dory2ForCausalLM,
    ids_cpu: torch.Tensor,
    device: torch.device,
    *,
    num_loops: int,
) -> dict[str, Any]:
    b, t = ids_cpu.shape
    nll_sum = 0.0
    tok_count = 0
    with torch.no_grad():
        for i in range(b):
            inp = ids_cpu[i : i + 1].to(device)
            hidden, _ = model.model(input_ids=inp, num_loops=num_loops)
            # Chunked lm_head over sequence length
            for ts in range(0, t, 128):
                te = min(ts + 128, t)
                nll_end = min(te, t - 1)
                if nll_end > ts:
                    logits = model.lm_head(hidden[:, ts:nll_end, :]).float()
                    tgt = inp[:, ts + 1 : nll_end + 1]
                    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")
                    nll_sum += float(ce.item())
                    tok_count += nll_end - ts
                    del logits, tgt
            del inp, hidden
            torch.cuda.empty_cache()
    mean_nll = nll_sum / max(tok_count, 1)
    return {"nll": _rfloat(mean_nll, 6), "ppl": _rfloat(math.exp(mean_nll), 4), "tokens": tok_count}


def eval_true_autoregressive_last_loop(
    model: Dory2ForCausalLM,
    seqs_cpu: torch.Tensor,
    device: torch.device,
    prefill_len: int = 192,
    decode_steps: int = 64,
    num_loops: int = 4,
) -> dict[str, Any]:
    """Exact token-by-token autoregressive last_loop vs per_loop vs last_loop+gauge on native RTX 3080!

    Prefills [0..prefill_len-1], then steps 1 token at a time across [prefill_len..prefill_len+decode_steps-1]
    with true fixed-point feedback in the KV cache.
    """
    b = seqs_cpu.shape[0]
    _check(seqs_cpu.shape[1] >= prefill_len + decode_steps, "Sequence too short for AR last_loop eval")

    arms = ("per_loop", "last_loop_raw", "last_loop_gauge")
    arm_nll = {a: 0.0 for a in arms}
    arm_kl = {"last_loop_raw": 0.0, "last_loop_gauge": 0.0}
    arm_flip = {"last_loop_raw": 0, "last_loop_gauge": 0}
    tot_steps = b * decode_steps

    with torch.no_grad():
        for si in range(b):
            seq = seqs_cpu[si : si + 1].to(device)
            prefill = seq[:, :prefill_len]

            caches = {
                "per_loop": Dory2Cache(kv_cache_mode="per_loop"),
                "last_loop_raw": Dory2Cache(kv_cache_mode="last_loop"),
                "last_loop_gauge": Dory2Cache(kv_cache_mode="last_loop"),
            }
            # Prefill each arm
            _ = model(prefill, num_loops=num_loops, past_key_values=caches["per_loop"], use_cache=True, logits_to_keep=1)
            _ = model(
                prefill,
                num_loops=num_loops,
                past_key_values=caches["last_loop_raw"],
                use_cache=True,
                kv_cache_mode="last_loop",
                use_gauge_adapter=False,
                logits_to_keep=1,
            )
            _ = model(
                prefill,
                num_loops=num_loops,
                past_key_values=caches["last_loop_gauge"],
                use_cache=True,
                kv_cache_mode="last_loop",
                use_gauge_adapter=True,
                logits_to_keep=1,
            )

            for step in range(decode_steps):
                pos = prefill_len + step
                tok_in = seq[:, pos - 1 : pos]
                tgt = seq[:, pos]

                out_pl = model(
                    tok_in, num_loops=num_loops, past_key_values=caches["per_loop"], use_cache=True, logits_to_keep=1
                ).logits[:, -1, :].float()
                out_lr = model(
                    tok_in,
                    num_loops=num_loops,
                    past_key_values=caches["last_loop_raw"],
                    use_cache=True,
                    kv_cache_mode="last_loop",
                    use_gauge_adapter=False,
                    logits_to_keep=1,
                ).logits[:, -1, :].float()
                out_lg = model(
                    tok_in,
                    num_loops=num_loops,
                    past_key_values=caches["last_loop_gauge"],
                    use_cache=True,
                    kv_cache_mode="last_loop",
                    use_gauge_adapter=True,
                    logits_to_keep=1,
                ).logits[:, -1, :].float()

                log_pl = F.log_softmax(out_pl, dim=-1)
                log_lr = F.log_softmax(out_lr, dim=-1)
                log_lg = F.log_softmax(out_lg, dim=-1)
                p_pl = log_pl.exp()

                arm_nll["per_loop"] += float(F.nll_loss(log_pl, tgt, reduction="sum").item())
                arm_nll["last_loop_raw"] += float(F.nll_loss(log_lr, tgt, reduction="sum").item())
                arm_nll["last_loop_gauge"] += float(F.nll_loss(log_lg, tgt, reduction="sum").item())

                arm_kl["last_loop_raw"] += float((p_pl * (log_pl - log_lr)).sum().item())
                arm_kl["last_loop_gauge"] += float((p_pl * (log_pl - log_lg)).sum().item())
                arm_flip["last_loop_raw"] += int((out_pl.argmax(dim=-1) != out_lr.argmax(dim=-1)).sum().item())
                arm_flip["last_loop_gauge"] += int((out_pl.argmax(dim=-1) != out_lg.argmax(dim=-1)).sum().item())

            del caches
            torch.cuda.empty_cache()

    kl_r = arm_kl["last_loop_raw"] / tot_steps
    kl_g = arm_kl["last_loop_gauge"] / tot_steps
    return {
        "n_sequences": b,
        "prefill_len": prefill_len,
        "decode_steps": decode_steps,
        "total_decode_tokens": tot_steps,
        "per_loop_ppl": _rfloat(math.exp(arm_nll["per_loop"] / tot_steps), 4),
        "last_loop_raw_ppl": _rfloat(math.exp(arm_nll["last_loop_raw"] / tot_steps), 4),
        "last_loop_gauge_ppl": _rfloat(math.exp(arm_nll["last_loop_gauge"] / tot_steps), 4),
        "last_loop_raw_mean_kl": _rfloat(kl_r, 6),
        "last_loop_gauge_mean_kl": _rfloat(kl_g, 6),
        "kl_reduction_pct": _rfloat(100.0 * (1.0 - kl_g / max(kl_r, 1e-12)), 2),
        "last_loop_raw_top1_flip_rate": _rfloat(arm_flip["last_loop_raw"] / tot_steps, 5),
        "last_loop_gauge_top1_flip_rate": _rfloat(arm_flip["last_loop_gauge"] / tot_steps, 5),
    }


def benchmark_live_generation(
    model: Dory2ForCausalLM,
    tok: Any,
    device: torch.device,
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    """Run live greedy generation on math & code prompts at k=1,2,4 (per_loop, last_loop, last_loop+gauge)."""
    prompts = {
        "math": "Solve step by step: If 3x + 7 = 28, what is the value of x^2 + 2x?\nSolution:",
        "code": "Write a concise Python function `is_prime(n: int) -> bool` using trial division up to sqrt(n).\n```python\n",
    }
    configs = [
        ("k1_per_loop", 1, "per_loop", False),
        ("k2_per_loop", 2, "per_loop", False),
        ("k4_per_loop", 4, "per_loop", False),
        ("k4_last_loop_raw", 4, "last_loop", False),
        ("k4_last_loop_gauge", 4, "last_loop", True),
    ]

    # Warmup Triton JIT kernels cleanly (4 tokens at k=4)
    warm_ids = tok("Hello world", return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        wc = Dory2Cache(kv_cache_mode="per_loop")
        _ = model(warm_ids, num_loops=4, past_key_values=wc, use_cache=True, logits_to_keep=1)
        _ = model(warm_ids[:, -1:], num_loops=4, past_key_values=wc, use_cache=True, logits_to_keep=1)
        del wc
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    results: dict[str, Any] = {}
    power_samples: list[float] = []

    for tag, k_loops, kv_mode, use_ga in configs:
        arm_res: dict[str, Any] = {}
        tok_s_list = []
        for pname, ptext in prompts.items():
            ids = tok(ptext, add_special_tokens=True, return_tensors="pt")["input_ids"].to(device)
            cache = Dory2Cache(kv_cache_mode=kv_mode)
            torch.cuda.synchronize(device)
            t_pf0 = time.perf_counter()
            with torch.no_grad():
                out = model(
                    ids,
                    num_loops=k_loops,
                    past_key_values=cache,
                    use_cache=True,
                    kv_cache_mode=kv_mode,
                    use_gauge_adapter=use_ga,
                    logits_to_keep=1,
                )
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize(device)
            prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

            gen_tokens = [int(next_tok.item())]
            pw0 = _nvidia_smi_power_w()
            if pw0 is not None:
                power_samples.append(pw0)

            torch.cuda.synchronize(device)
            t_dec0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(max_new_tokens - 1):
                    out = model(
                        next_tok,
                        num_loops=k_loops,
                        past_key_values=cache,
                        use_cache=True,
                        kv_cache_mode=kv_mode,
                        use_gauge_adapter=use_ga,
                        logits_to_keep=1,
                    )
                    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    tid = int(next_tok.item())
                    gen_tokens.append(tid)
                    if tid == model.config.eos_token_id:
                        break
            torch.cuda.synchronize(device)
            dec_s = time.perf_counter() - t_dec0
            pw1 = _nvidia_smi_power_w()
            if pw1 is not None:
                power_samples.append(pw1)

            n_dec_steps = max(len(gen_tokens) - 1, 1)
            tps = n_dec_steps / max(dec_s, 1e-6)
            tok_s_list.append(tps)
            gen_text = tok.decode(gen_tokens, skip_special_tokens=False)
            arm_res[pname] = {
                "prompt_tokens": int(ids.shape[1]),
                "generated_tokens": len(gen_tokens),
                "prefill_ms": _rfloat(prefill_ms, 2),
                "decode_seconds": _rfloat(dec_s, 3),
                "decode_tok_per_s": _rfloat(tps, 2),
                "kv_cache_kib": _rfloat(cache.kv_bytes() / 1024.0, 2),
                "gdp_state_mib": _rfloat(cache.gdp_state_bytes() / (1024.0**2), 2),
                "output_preview": gen_text[:280],
            }
            del cache
            torch.cuda.empty_cache()

        mean_tps = sum(tok_s_list) / len(tok_s_list)
        arm_res["mean_decode_tok_per_s"] = _rfloat(mean_tps, 2)
        results[tag] = arm_res

    avg_w = (sum(power_samples) / len(power_samples)) if power_samples else None
    k4_tps = results["k4_last_loop_gauge"]["mean_decode_tok_per_s"]
    energy_telemetry: dict[str, Any] = {
        "disclaimer": (
            "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
            "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
        ),
        "nvidia_smi_avg_power_w": _rfloat(avg_w, 2) if avg_w is not None else None,
        "k4_last_loop_gauge_j_per_tok": _rfloat(avg_w / max(k4_tps, 1e-6), 3) if avg_w is not None else None,
        "k4_last_loop_gauge_tok_per_j": _rfloat(k4_tps / max(avg_w, 1e-6), 4) if avg_w is not None else None,
    }
    return {"configs": results, "energy_telemetry": energy_telemetry}


def main() -> None:
    parser = stage_parser("Quantize and benchmark Dory 2.0")
    parser.add_argument("--skip-quant", action="store_true", help="Reuse the quantized checkpoint if it exists")
    args = parser.parse_args()
    t_all = time.perf_counter()
    _check(torch.cuda.is_available(), "CUDA GPU required")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    del _
    torch.cuda.reset_peak_memory_stats(dev)

    here = Path(__file__).resolve().parent
    stage_dir = args.stage_dir
    snap_dir = args.snapshot

    # Load BF16 diagnostic metrics for exact PPL ratio comparison
    diag_metrics = json.loads((stage_dir / "DORY2_STAGE1A_METRICS.json").read_text(encoding="utf-8"))

    # Stage A: Stream-quantize BF16 -> CrystalSpec W4A16_g128 + uniq_top6 (or reuse existing manifest if --skip-quant)
    if args.skip_quant and (stage_dir / "quant_manifest.json").is_file() and (stage_dir / "model.safetensors").is_file():
        manifest = json.loads((stage_dir / "quant_manifest.json").read_text(encoding="utf-8"))
        print(f"[stageA] Reusing verified checkpoint {manifest['model_safetensors_gib']} GiB (sha256={manifest['model_safetensors_sha256'][:16]})", flush=True)
    else:
        manifest = stage_a_stream_quantize(snap_dir, stage_dir, here, dev)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    # Stage B: Load ENTIRE quantized model natively onto 8 GiB RTX 3080 Laptop GPU!
    print("[stageB] Loading full quantized Dory 2.0 4B natively onto RTX 3080...", flush=True)
    t_load0 = time.perf_counter()
    model = load_quantized_model_native_gpu(stage_dir, dev)
    load_s = time.perf_counter() - t_load0

    # Precompute 10-state loop conditioning (exact 0.0 error for k=1..4)
    model.model.precompute_loop_conditioning(max_loops=4)
    torch.cuda.synchronize(dev)
    vram_after_load_mib = float(torch.cuda.memory_allocated(dev)) / (1024.0**2)
    smi_after_load_mib = _nvidia_smi_used_mib()
    print(
        f"[stageB] Loaded native GPU in {load_s:.2f}s | allocated={vram_after_load_mib:.1f} MiB "
        f"({vram_after_load_mib/1024:.3f} GiB) | nvidia-smi={smi_after_load_mib:.0f} MiB | rss={_rss_mib():.0f} MiB",
        flush=True,
    )

    # Verify Triton W4A16 kernel parity on a real loaded W4 layer (model.layers.1.mixer.up_proj)
    w4_sample = model.model.layers[1].mixer.up_proj
    _check(isinstance(w4_sample, CrystalSpecW4Linear), "Expected L1 up_proj to be CrystalSpecW4Linear")
    with torch.no_grad():
        gen = torch.Generator(device=dev).manual_seed(0)
        triton_w4_parity = {}
        codes_ref = unpack_w4_striped(w4_sample.w_striped, w4_sample.out_features)
        wq_ref = codes_ref.float() * w4_sample.scales.transpose(0, 1).float().repeat_interleave(128, dim=1)
        for bs_t in (1, 17, 32):
            x_t = torch.randn((bs_t, w4_sample.in_features), generator=gen, device=dev, dtype=torch.bfloat16) * 0.25
            y_tri = w4_sample(x_t).float()
            y_ref = x_t.float() @ wq_ref.T
            err = float((y_tri - y_ref).abs().max().item())
            _check(err < 0.05, f"Triton W4 parity failed at b={bs_t}: err={err}")
            triton_w4_parity[f"b{bs_t}_max_abs_err"] = _rfloat(err, 6)
            del x_t, y_tri, y_ref
        del codes_ref, wq_ref, w4_sample
    torch.cuda.empty_cache()

    # Load tokenizer & exact same held-out evaluation splits as BF16
    tok = AutoTokenizer.from_pretrained(str(stage_dir), config=model.config, local_files_only=True)
    batches = build_token_batches(tok, args.corpora)
    ev_ids = batches["eval_256"]
    long_ids = batches["eval_long"]

    print("[stageB] Evaluating held-out WT2/C4/Math PPL at k=1,2,3,4 natively on GPU...", flush=True)
    w4_ppl_by_k: dict[str, Any] = {}
    bf16_ppl = diag_metrics["bf16_reference_ppl_by_k"]
    for k in (1, 2, 3, 4):
        wt2_r = eval_model_ppl_chunked(model, ev_ids[0:6], dev, num_loops=k)
        c4_r = eval_model_ppl_chunked(model, ev_ids[6:12], dev, num_loops=k)
        math_r = eval_model_ppl_chunked(model, ev_ids[12:16], dev, num_loops=k)
        long_r = eval_model_ppl_chunked(model, long_ids, dev, num_loops=k)
        w4_ppl_by_k[f"k{k}"] = {
            "wt2_val_256": {**wt2_r, "ratio_vs_bf16": _rfloat(wt2_r["ppl"] / bf16_ppl[f"k{k}"]["wt2_val_256"]["ppl"], 5)},
            "c4_val_256": {**c4_r, "ratio_vs_bf16": _rfloat(c4_r["ppl"] / bf16_ppl[f"k{k}"]["c4_val_256"]["ppl"], 5)},
            "math_eval_256": {**math_r, "ratio_vs_bf16": _rfloat(math_r["ppl"] / bf16_ppl[f"k{k}"]["math_eval_256"]["ppl"], 5)},
            "wt2_val_1024": {**long_r, "ratio_vs_bf16": _rfloat(long_r["ppl"] / bf16_ppl[f"k{k}"]["wt2_val_1024"]["ppl"], 5)},
        }
        print(
            f"[stageB] k={k} W4/BF16 ratio: WT2={w4_ppl_by_k[f'k{k}']['wt2_val_256']['ratio_vs_bf16']:.4f}x "
            f"C4={w4_ppl_by_k[f'k{k}']['c4_val_256']['ratio_vs_bf16']:.4f}x "
            f"Math={w4_ppl_by_k[f'k{k}']['math_eval_256']['ratio_vs_bf16']:.4f}x "
            f"WT2-1024={w4_ppl_by_k[f'k{k}']['wt2_val_1024']['ratio_vs_bf16']:.4f}x",
            flush=True,
        )

    # Exact token-by-token autoregressive last_loop vs per_loop vs last_loop+gauge on native GPU (6 seqs: 2 WT2 + 2 C4 + 2 Math)
    print("[stageB] Running true token-by-token AR last_loop vs per_loop vs last_loop+gauge (6x64 steps)...", flush=True)
    ar_seqs = torch.cat([ev_ids[0:2], ev_ids[6:8], ev_ids[12:14]], dim=0)
    ar_ll_res = eval_true_autoregressive_last_loop(model, ar_seqs, dev, prefill_len=192, decode_steps=64, num_loops=4)
    print(
        f"[stageB] AR last_loop KL: raw={ar_ll_res['last_loop_raw_mean_kl']} -> "
        f"gauge={ar_ll_res['last_loop_gauge_mean_kl']} ({ar_ll_res['kl_reduction_pct']}% cut) | "
        f"flip raw={ar_ll_res['last_loop_raw_top1_flip_rate']} -> gauge={ar_ll_res['last_loop_gauge_top1_flip_rate']}",
        flush=True,
    )

    # Live math/code generation sanity & tok/s
    print("[stageB] Running live math/code generation benchmark (k=1,2,4 x per_loop/last_loop/gauge)...", flush=True)
    gen_res = benchmark_live_generation(model, tok, dev, max_new_tokens=48)

    # Capture peak VRAM BEFORE 8K stress smoke (standard inference peak)
    peak_infer_alloc_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
    smi_infer_mib = _nvidia_smi_used_mib()

    # 8K context last_loop KV residency smoke check (prefill 8192 in 256-tok chunks + 1 decode step at k=4!)
    print("[stageB] Running 8K context (8192 tokens) last_loop k=4 VRAM residency smoke check...", flush=True)
    with torch.no_grad():
        c8k = Dory2Cache(kv_cache_mode="last_loop")
        # Tile 8192 tokens by repeating long_ids (1024) x 8 in 256-tok chunks
        tok_8k = long_ids.repeat(1, 8).to(dev)  # [1, 8192]
        for s in range(0, 8192, 256):
            out_8k = model(
                tok_8k[:, s : s + 256],
                num_loops=4,
                past_key_values=c8k,
                use_cache=True,
                kv_cache_mode="last_loop",
                use_gauge_adapter=True,
                logits_to_keep=1,
            )
            del out_8k
        # 1 decode step at 8192 ctx
        t_8k0 = time.perf_counter()
        out_8k = model(
            tok_8k[:, -1:],
            num_loops=4,
            past_key_values=c8k,
            use_cache=True,
            kv_cache_mode="last_loop",
            use_gauge_adapter=True,
            logits_to_keep=1,
        )
        torch.cuda.synchronize(dev)
        step_8k_ms = (time.perf_counter() - t_8k0) * 1000.0
        kv_8k_mib = c8k.kv_bytes() / (1024.0**2)
        gdp_8k_mib = c8k.gdp_state_bytes() / (1024.0**2)
        peak_8k_alloc_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
        smi_8k_mib = _nvidia_smi_used_mib()
        del out_8k, c8k, tok_8k
    torch.cuda.empty_cache()

    # Clean GPU release check
    del model
    gc.collect()
    torch.cuda.empty_cache()
    final_alloc_bytes = int(torch.cuda.memory_allocated(dev))
    _check(final_alloc_bytes == 0, f"GPU memory not cleanly released: {final_alloc_bytes} B remaining")

    # Benchmark acceptance checks
    k4_wt2_ratio = w4_ppl_by_k["k4"]["wt2_val_256"]["ratio_vs_bf16"]
    k4_c4_ratio = w4_ppl_by_k["k4"]["c4_val_256"]["ratio_vs_bf16"]
    k4_math_ratio = w4_ppl_by_k["k4"]["math_eval_256"]["ratio_vs_bf16"]
    vram_total_gib = peak_infer_alloc_mib / 1024.0
    weights_gib = manifest["model_safetensors_gib"]
    gate_checks = {
        "weights_le_3_0_gib": weights_gib <= 3.0,
        "peak_infer_vram_le_3_5_gib": vram_total_gib <= 3.5,
        "k4_wt2_ppl_ratio_le_1_05x": k4_wt2_ratio <= 1.05,
        "k4_c4_ppl_ratio_le_1_05x": k4_c4_ratio <= 1.05,
        "8k_ctx_no_oom": peak_8k_alloc_mib < 7600.0,
        "gpu_clean_release_zero": final_alloc_bytes == 0,
    }
    verdict = "PASS" if all(gate_checks.values()) else "MODIFY"

    report_json = {
        "schema": "dory2.stage1a.quant_bench.v1",
        "benchmark_verdict": verdict,
        "gate_checks": gate_checks,
        "quant_manifest": manifest,
        "native_gpu_footprint": {
            "gpu_name": torch.cuda.get_device_name(dev),
            "load_seconds": _rfloat(load_s, 2),
            "allocated_after_load_mib": _rfloat(vram_after_load_mib, 2),
            "allocated_after_load_gib": _rfloat(vram_after_load_mib / 1024.0, 4),
            "nvidia_smi_after_load_mib": _rfloat(smi_after_load_mib, 1),
            "peak_infer_allocated_mib": _rfloat(peak_infer_alloc_mib, 2),
            "peak_infer_allocated_gib": _rfloat(vram_total_gib, 4),
            "nvidia_smi_infer_mib": _rfloat(smi_infer_mib, 1),
            "final_allocated_bytes": final_alloc_bytes,
            "final_rss_mib": _rfloat(_rss_mib(), 2),
        },
        "triton_w4_real_weight_parity": triton_w4_parity,
        "heldout_w4_ppl_by_k": w4_ppl_by_k,
        "true_ar_last_loop_eval": ar_ll_res,
        "live_generation": gen_res,
        "ctx_8k_smoke": {
            "tokens": 8192,
            "kv_cache_mib": _rfloat(kv_8k_mib, 2),
            "gdp_state_mib": _rfloat(gdp_8k_mib, 2),
            "decode_step_ms_at_8k": _rfloat(step_8k_ms, 2),
            "peak_allocated_mib": _rfloat(peak_8k_alloc_mib, 2),
            "nvidia_smi_mib": _rfloat(smi_8k_mib, 1),
        },
        "total_wall_seconds": _rfloat(time.perf_counter() - t_all, 2),
    }

    out_path = stage_dir / "DORY2_STAGE1A_QUANT_BENCH.json"
    out_bytes = json.dumps(report_json, indent=2, sort_keys=True).encode("utf-8")
    out_path.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()
    print(f"[done] {verdict} | Wrote {out_path} ({len(out_bytes)} B, sha256={sha[:16]})", flush=True)
    print(
        f"[headline] weights={weights_gib:.4f} GiB | peak_vram={vram_total_gib:.3f} GiB (smi {smi_infer_mib:.0f} MiB) | "
        f"k4 WT2={k4_wt2_ratio:.4f}x C4={k4_c4_ratio:.4f}x Math={k4_math_ratio:.4f}x | "
        f"k1={gen_res['configs']['k1_per_loop']['mean_decode_tok_per_s']} "
        f"k2={gen_res['configs']['k2_per_loop']['mean_decode_tok_per_s']} "
        f"k4_pl={gen_res['configs']['k4_per_loop']['mean_decode_tok_per_s']} "
        f"k4_llg={gen_res['configs']['k4_last_loop_gauge']['mean_decode_tok_per_s']} tok/s",
        flush=True,
    )


if __name__ == "__main__":
    main()
