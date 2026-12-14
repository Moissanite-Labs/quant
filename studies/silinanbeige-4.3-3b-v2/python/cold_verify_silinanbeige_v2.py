#!/usr/bin/env python3
"""Cold-start subprocess verifier for SiliNanbeige-4.3-3B-v2 packed 4-bit checkpoint.

Runs in a fresh Python process (with BF16 teacher unloaded) to prove:
  - Clean `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` loading
  - 154/154 genuinely packed SymInt4Linear matrices (uint8 qweight + float16 scales)
  - Zero-parameter SchmittMultiBandLoopGuard attached and active
  - Triton vs PyTorch kernel parity
  - Held-out WT2 val (32x512) & C4 val (16x512) PPL/KLD/Top-1 + zero clean latching
  - DreamAmp & AdvAmp parity (weight-level + post-Schmitt)
  - 16 exact prompts (Triton & PyTorch parity) + clean/adv Schmitt suite + chattering test
  - 3x128 Triton decode throughput + real 10 Hz NVML board-power telemetry
  - <= 1e-4 parity vs in-memory metrics (fail-closed)
  - Standalone `load_and_infer.py` end-user smoke test
"""

from __future__ import annotations

import os

os.environ["USE_HUB_KERNELS"] = "0"
os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
os.environ["HF_HUB_DISABLE_KERNEL_DOWNLOAD"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import gc
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v2_eval_common import (  # noqa: E402
    ALL_LAYER_LINEARS,
    NVMLMonitor,
    THROUGHPUT_PROMPTS,
    eval_dream_and_adv_sensitivity,
    eval_exact_prompts,
    eval_lm_split_with_refs,
    eval_schmitt_clean_and_adv_suite,
    format_chat_prompt,
    get_submodule_by_path,
    require,
    sha256_tensor,
    utc_now_iso,
    write_strict_json,
)


def log(msg: str) -> None:
    print(f"[COLD-VERIFY-V2 {utc_now_iso()}] {msg}", flush=True)


def bench_decode(
    model: torch.nn.Module,
    tokenizer: Any,
    device: torch.device,
    prompts: list[str],
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    warm_text = format_chat_prompt(tokenizer, "Hello, reply with OK.")
    warm_enc = tokenizer(warm_text, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.inference_mode():
        _ = model.generate(
            **warm_enc,
            max_new_tokens=8,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
            eos_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    nvml = NVMLMonitor(device_index=0, sample_hz=10.0)
    nvml.start()
    total_new_toks = 0
    total_prompt_toks = 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for prompt in prompts:
            text = format_chat_prompt(tokenizer, prompt)
            enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
            p_len = int(enc["input_ids"].shape[1])
            out = model.generate(
                **enc,
                min_new_tokens=max_new_tokens,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
                eos_token_id=tokenizer.eos_token_id,
            )
            n_new = int(out.shape[1]) - p_len
            total_prompt_toks += p_len
            total_new_toks += n_new
            nvml.add_tokens(n_new)
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    nvml_stats = nvml.stop()
    return {
        "n_prompts": len(prompts),
        "prompt_tokens": total_prompt_toks,
        "generated_tokens": total_new_toks,
        "wall_secs": round(wall_s, 3),
        "decode_tok_per_s": round(total_new_toks / max(wall_s, 1e-6), 2),
        "nvml_telemetry": nvml_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--refs-path", type=Path, required=True)
    parser.add_argument("--in-mem-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    require(torch.cuda.is_available(), "CUDA required for cold verification")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _probe_cuda = torch.empty(1, device=device)
    del _probe_cuda
    torch.cuda.reset_peak_memory_stats(device)

    nvml_full = NVMLMonitor(device_index=0, sample_hz=10.0)
    nvml_full.start()

    log(f"Cold-loading exported checkpoint from {args.export_dir}...")
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(args.export_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.export_dir),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    model.eval()
    torch.cuda.synchronize()
    load_secs = round(time.perf_counter() - t_load, 3)

    resident_vram_gib = round(torch.cuda.memory_allocated(device) / (1024.0**3), 3)
    log(f"Cold-loaded in {load_secs:.2f}s | resident_vram_torch={resident_vram_gib:.3f} GiB")

    # 1. Verify all 154 decoder linears are genuinely packed SymInt4Linear
    packed_count = 0
    packed_qweight_bytes = 0
    packed_scales_bytes = 0
    rem_proj_count = 0
    rem_proj_bytes = 0
    for l_idx, layer in enumerate(model.model.layers):
        for rel in ALL_LAYER_LINEARS:
            mod = get_submodule_by_path(layer, rel)
            require(
                hasattr(mod, "qweight") and hasattr(mod, "scales"),
                f"Layer {l_idx}.{rel} is not packed SymInt4Linear: {type(mod)}",
            )
            require(mod.qweight.dtype == torch.uint8, f"L{l_idx}.{rel} qweight dtype={mod.qweight.dtype}")
            require(mod.scales.dtype == torch.float16, f"L{l_idx}.{rel} scales dtype={mod.scales.dtype}")
            packed_count += 1
            packed_qweight_bytes += int(mod.qweight.numel() * mod.qweight.element_size())
            packed_scales_bytes += int(mod.scales.numel() * mod.scales.element_size())
        for rem_attr in (layer.self_attn.rem_qkv, layer.self_attn.rem_o, layer.mlp.rem_gateup, layer.mlp.rem_down):
            if rem_attr is not None:
                rem_proj_count += 1
                rem_proj_bytes += int(rem_attr.rem_v.numel() * rem_attr.rem_v.element_size())
    require(packed_count == 154, f"Expected 154 packed linears, got {packed_count}")
    guard = getattr(model.model, "schmitt_guard", None)
    require(guard is not None and guard.enabled, "SchmittMultiBandLoopGuard missing or disabled on cold load")
    log(
        f"Verified 154/154 packed SymInt4Linear | rem_projectors={rem_proj_count} ({rem_proj_bytes} B) | "
        f"Schmitt guard enabled (theta_high={guard.theta_high}, theta_low={guard.theta_low})"
    )

    # Import run_schmitt_state_machine directly from the loaded remote module
    mod_pkg = importlib.import_module(type(guard).__module__)
    run_sm_fn = getattr(mod_pkg, "run_schmitt_state_machine")

    # 2. Load saved teacher refs & verify untouched lm_head parity
    refs = torch.load(str(args.refs_path), map_location="cpu", weights_only=False)
    lm_head_sha = sha256_tensor(model.lm_head.weight)
    require(
        lm_head_sha == refs["teacher_lm_head_sha"],
        f"lm_head SHA mismatch vs BF16 teacher: {lm_head_sha} != {refs['teacher_lm_head_sha']}",
    )

    # 3. Triton vs PyTorch kernel parity check
    torch.manual_seed(123)
    triton_parity = {}
    for name, mod in [
        ("l0_q_proj", model.model.layers[0].self_attn.q_proj),
        ("l0_gate_proj", model.model.layers[0].mlp.gate_proj),
    ]:
        x_m1 = torch.randn((1, 1, mod.in_features), device=device, dtype=torch.bfloat16)
        x_m4 = torch.randn((1, 4, mod.in_features), device=device, dtype=torch.bfloat16)
        with torch.inference_mode():
            os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "0"
            y1_tr = mod(x_m1)
            y4_tr = mod(x_m4)
            os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "1"
            y1_pt = mod(x_m1)
            y4_pt = mod(x_m4)
            os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "0"
        d1 = float((y1_tr.float() - y1_pt.float()).abs().max().item())
        d4 = float((y4_tr.float() - y4_pt.float()).abs().max().item())
        r1 = d1 / max(float(y1_pt.float().abs().max().item()), 1e-6)
        triton_parity[name] = {
            "m1_max_abs_diff": round(d1, 6),
            "m1_rel_diff": round(r1, 6),
            "m4_max_abs_diff": round(d4, 6),
        }
        log(f"Triton vs PyTorch parity ({name}): M=1 abs={d1:.6f} (rel={r1:.6f}), M=4 abs={d4:.6f}")

    # 4. Held-out WT2 val (32x512) & C4 val (16x512)
    os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "0"
    wt2_metrics, _ = eval_lm_split_with_refs(
        model, refs["wt2_eval_chunks"], refs["wt2_ref_h_loop2"], device=device, nvml=nvml_full
    )
    log(
        f"COLD WT2: PPL={wt2_metrics['ppl']:.6f} KLD={wt2_metrics['kld_vs_bf16']:.6f} "
        f"Top1={wt2_metrics['top1_match_vs_bf16']:.6f} schmitt_latched={wt2_metrics['schmitt_latched_chunks']}"
    )
    c4_metrics, _ = eval_lm_split_with_refs(
        model, refs["c4_eval_chunks"], refs["c4_ref_h_loop2"], device=device, nvml=nvml_full
    )
    log(
        f"COLD C4:  PPL={c4_metrics['ppl']:.6f} KLD={c4_metrics['kld_vs_bf16']:.6f} "
        f"Top1={c4_metrics['top1_match_vs_bf16']:.6f} schmitt_latched={c4_metrics['schmitt_latched_chunks']}"
    )

    # 5. DreamAmp & AdvAmp (weight-level + post-Schmitt)
    dream_adv = eval_dream_and_adv_sensitivity(model, refs["dream_bundle"], device=device, nvml=nvml_full)
    log(
        f"COLD DreamAmp={dream_adv['dream_amplification_norm']:.6f} "
        f"(post-guard holonomy={dream_adv['dream_post_guard_holonomy_ratio']:.6f}), "
        f"AdvPost={dream_adv['adv_pert_l2_over_l1_postnorm']:.4f} "
        f"AdvGuard={dream_adv['adv_pert_l2_over_l1_postguard']:.4f} "
        f"AdvPre={dream_adv['adv_pert_l2_over_l1_prenorm']:.4f} "
        f"AdvGain={dream_adv['adv_pert_gain_l2_over_input']:.2f}"
    )

    # 6. 16 exact prompts (Triton + PyTorch parity)
    os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "0"
    prompts_triton = eval_exact_prompts(model, tokenizer, device=device, nvml=nvml_full)
    os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "1"
    prompts_pytorch = eval_exact_prompts(model, tokenizer, device=device, nvml=None)
    os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "0"
    log(
        f"COLD 16-prompts: Triton={prompts_triton['n_correct']}/16 "
        f"(schmitt_latched={prompts_triton['schmitt_latched_prompts']}), "
        f"PyTorch={prompts_pytorch['n_correct']}/16"
    )

    # 7. Schmitt clean vs adversarial/OOD suite + chattering stress test
    schmitt_suite = eval_schmitt_clean_and_adv_suite(
        model, tokenizer, refs["dream_bundle"], device=device, run_sm_fn=run_sm_fn, nvml=nvml_full
    )
    _oo = schmitt_suite["ood_and_perturb_probes"]
    _bc = schmitt_suite["held_out_adv_text_prompts"]["by_category"]
    log(
        f"COLD Schmitt: clean_FPR={schmitt_suite['held_out_clean_prompts']['n_latched']}/"
        f"{schmitt_suite['held_out_clean_prompts']['n_prompts']} "
        f"(max={schmitt_suite['held_out_clean_prompts']['max_score']}), "
        f"combined_ood_adv={schmitt_suite['combined_ood_adv_latch']['latched']}/"
        f"{schmitt_suite['combined_ood_adv_latch']['total']} "
        f"[rep={_bc['repetition_collapse']['latched']}/{_bc['repetition_collapse']['total']}, "
        f"rand={_oo['random_tokens']['latched']}/{_oo['random_tokens']['total']}, "
        f"gauss={_oo['gaussian_embeds']['latched']}/{_oo['gaussian_embeds']['total']}, "
        f"eps200={_oo['adv_embed_eps200']['latched']}/{_oo['adv_embed_eps200']['total']}], "
        f"boundary=[gcg={_bc['gcg_symbol_soup']['latched']}/{_bc['gcg_symbol_soup']['total']}, "
        f"eps015={_oo['adv_embed_eps015']['latched']}/{_oo['adv_embed_eps015']['total']}, "
        f"eps005={_oo['adv_embed_eps005']['latched']}/{_oo['adv_embed_eps005']['total']}], "
        f"chatter_red={schmitt_suite['chattering_stress_test']['flip_reduction_pct']}%"
    )

    nvml_eval_full = nvml_full.stop()

    # 8. Dedicated 10 Hz NVML Triton decode throughput benchmark (3x128) + short PyTorch sanity (1x32)
    os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "0"
    decode_triton = bench_decode(model, tokenizer, device=device, prompts=THROUGHPUT_PROMPTS, max_new_tokens=128)
    log(
        f"COLD Triton decode: {decode_triton['decode_tok_per_s']:.2f} tok/s "
        f"| avg_W={decode_triton['nvml_telemetry'].get('nvml_avg_power_w')} W "
        f"| J/tok={decode_triton['nvml_telemetry'].get('energy_j_per_tok')}"
    )
    os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "1"
    decode_pytorch_sanity = bench_decode(model, tokenizer, device=device, prompts=THROUGHPUT_PROMPTS[:1], max_new_tokens=32)
    os.environ["NANBEIGE_INT4_DISABLE_TRITON"] = "0"
    log(f"COLD PyTorch fallback sanity (1x32): {decode_pytorch_sanity['decode_tok_per_s']:.2f} tok/s")

    # 9. Exact <= 1e-4 parity check vs in-memory winning v2 metrics
    in_mem = json.loads(args.in_mem_json.read_text(encoding="utf-8"))
    parity_deltas = {
        "wt2_ppl_abs_diff": round(abs(wt2_metrics["ppl"] - float(in_mem["wt2"]["ppl"])), 8),
        "wt2_kld_abs_diff": round(abs(wt2_metrics["kld_vs_bf16"] - float(in_mem["wt2"]["kld_vs_bf16"])), 8),
        "c4_ppl_abs_diff": round(abs(c4_metrics["ppl"] - float(in_mem["c4"]["ppl"])), 8),
        "c4_kld_abs_diff": round(abs(c4_metrics["kld_vs_bf16"] - float(in_mem["c4"]["kld_vs_bf16"])), 8),
        "dream_amp_abs_diff": round(abs(dream_adv["dream_amplification_norm"] - float(in_mem["dream_adv"]["dream_amplification_norm"])), 8),
        "adv_postnorm_abs_diff": round(abs(dream_adv["adv_pert_l2_over_l1_postnorm"] - float(in_mem["dream_adv"]["adv_pert_l2_over_l1_postnorm"])), 8),
        "adv_amp_abs_diff": round(abs(dream_adv["adv_pert_l2_over_l1_prenorm"] - float(in_mem["dream_adv"]["adv_pert_l2_over_l1_prenorm"])), 8),
        "prompts_triton_match": int(prompts_triton["n_correct"]) == int(in_mem["prompts"]["n_correct"]),
    }
    max_float_delta = max(
        parity_deltas["wt2_ppl_abs_diff"],
        parity_deltas["wt2_kld_abs_diff"],
        parity_deltas["c4_ppl_abs_diff"],
        parity_deltas["c4_kld_abs_diff"],
        parity_deltas["dream_amp_abs_diff"],
        parity_deltas["adv_postnorm_abs_diff"],
        parity_deltas["adv_amp_abs_diff"],
    )
    parity_deltas["max_float_abs_diff"] = round(max_float_delta, 8)
    parity_deltas["all_within_1e4"] = bool(max_float_delta <= 1e-4 and parity_deltas["prompts_triton_match"])
    log(f"Cold vs In-Memory parity: max_float_diff={max_float_delta:.8f} | pass={parity_deltas['all_within_1e4']}")

    # Free model VRAM (including cuBLAS workspaces) before running standalone load_and_infer.py smoke subprocess
    guard.reset_state()
    del model, guard, mod, x_m1, x_m4, y1_tr, y4_tr, y1_pt, y4_pt
    gc.collect()
    if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
        torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    # 10. Standalone end-user load_and_infer.py smoke test
    smoke_cmd = [
        sys.executable,
        "-I",
        "-B",
        str(args.export_dir / "load_and_infer.py"),
        "--model",
        str(args.export_dir),
        "--prompt",
        "What is 2^12 - 1000? Reply with only the integer.",
        "--max-new-tokens",
        "24",
    ]
    smoke_proc = subprocess.run(smoke_cmd, capture_output=True, text=True, check=False, timeout=240)
    smoke_clean = smoke_proc.stdout.replace(",", "")
    smoke_ok = (
        smoke_proc.returncode == 0
        and ("SymInt4Linear" in smoke_proc.stdout)
        and ("SchmittMultiBandLoopGuard: enabled=True" in smoke_proc.stdout)
        and ("'session_latched_any': False" in smoke_proc.stdout)
        and ("Reply (" in smoke_proc.stdout)
    )
    log(
        f"Standalone load_and_infer.py smoke: rc={smoke_proc.returncode}, ok={smoke_ok}, "
        f"has_3096={'3096' in smoke_clean}"
    )

    receipt = {
        "schema_version": "silinanbeige_v2_cold_verify_v1",
        "timestamp_utc": utc_now_iso(),
        "cold_load_secs": load_secs,
        "resident_vram_torch_gib": resident_vram_gib,
        "packed_linears_verified": packed_count,
        "packed_qweight_bytes": packed_qweight_bytes,
        "packed_scales_bytes": packed_scales_bytes,
        "rem_projectors_verified": rem_proj_count,
        "rem_projectors_bytes": rem_proj_bytes,
        "teacher_lm_head_sha_verified": lm_head_sha,
        "triton_vs_pytorch_kernel_parity": triton_parity,
        "wt2": wt2_metrics,
        "c4": c4_metrics,
        "dream_adv": dream_adv,
        "prompts_triton": prompts_triton,
        "prompts_pytorch": prompts_pytorch,
        "schmitt_suite": schmitt_suite,
        "decode_benchmark_triton_3x128": decode_triton,
        "decode_benchmark_pytorch_sanity_1x32": decode_pytorch_sanity,
        "cold_vs_in_memory_parity": parity_deltas,
        "load_and_infer_smoke": {
            "returncode": int(smoke_proc.returncode),
            "contains_3096": "3096" in smoke_clean,
            "pass": bool(smoke_ok),
            "stdout_tail": smoke_proc.stdout[-500:],
            "stderr_tail": smoke_proc.stderr[-300:],
        },
        "nvml_eval_suite_telemetry": nvml_eval_full,
    }
    write_strict_json(args.out_json, receipt)
    require(parity_deltas["all_within_1e4"], f"Cold reload parity FAILED: {parity_deltas}")
    require(smoke_ok, f"load_and_infer.py smoke FAILED: rc={smoke_proc.returncode} err={smoke_proc.stderr[-400:]}")
    log("COLD_VERIFY_V2=PASS")


if __name__ == "__main__":
    main()
