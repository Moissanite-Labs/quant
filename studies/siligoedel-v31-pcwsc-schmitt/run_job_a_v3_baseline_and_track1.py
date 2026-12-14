#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Job A: Live ahrazzle/SiliGoedel-V3 Baseline & Track 1 (Schmitt Proof-Loop Stabilizer) Evaluation.

Evaluates on a100-large:
  1. Verifies live ahrazzle/SiliGoedel-V3@ef8dafdd2f8dc7b6ce12b1b98b99c26da94f708c archive & LoRA SHA-256.
  2. Reproduces NuminaMath-LEAN 32-chunk NLL/PPL (zeroshot + LoRA) and measures Pure-Init test_ppl_96 NLL/PPL.
  3. Generates k=4 (1 greedy + 3 stochastic T=0.6, top_p=0.95, max_new_tokens=384) on test_eval_80 + p1..p6 for:
     - Arm_V3_Base (exact live SiliGoedel-V3)
     - Arm_T1_V3_Schmitt (exact live SiliGoedel-V3 + SchmittProofLoopStabilizer, coupled RNG)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from siligoedel_v31_core import (  # noqa: E402
    GoedelArch,
    Qwen35TextModel,
    SchmittConfig,
    build_pure_init_token_chunks,
    eval_nll_and_top64,
    load_disjoint_numina_lean_splits,
    load_lora_safetensors,
    load_pure_init_jsonl,
    log,
    require,
    run_core_cpu_selftest,
    run_eval_80_arm,
    run_p6_prompts,
    sha256_file,
    unpack_slqw4_to_sd,
    write_sealed_json,
)

V3_REPO = "ahrazzle/SiliGoedel-V3"
V3_REV = "ef8dafdd2f8dc7b6ce12b1b98b99c26da94f708c"
V3_SLQW_SHA256 = "a993366057614ce8b18f8d6e96e9f73180bbed08ee0503041b0d927b66d73830"
V3_LORA_SHA256 = "e70887e499b18054b92047ee6cbd2d275602e61b3a70f0a24adbf13c8e709a83"
NUMINA_REPO = "project-numina/NuminaMath-LEAN"
NUMINA_REV = "51fa67f1f647ae1ecd81eef9f19306aa8a7b3a94"
NUMINA_PARQUET = "data/train-00000-of-00001.parquet"


def run_job_a(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from tokenizers import Tokenizer

    t_start = time.perf_counter()
    require(torch.cuda.is_available(), "NO_CUDA", "CUDA GPU required for Job A")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3), 2)
    log(f"Job A starting on {gpu_name} ({vram_gib} GiB VRAM)")

    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download live ahrazzle/SiliGoedel-V3 snapshot & verify exact SHA-256
    log(f"Downloading {V3_REPO}@{V3_REV} ...")
    v3_dir = Path(
        snapshot_download(
            repo_id=V3_REPO,
            revision=V3_REV,
            local_dir=str(work_dir / "siligoedel_v3"),
            allow_patterns=[
                "config.json",
                "tokenizer.json",
                "siligoedel_v3.slqw",
                "lora_k1_recovery.safetensors",
            ],
        )
    )
    slqw_path = v3_dir / "siligoedel_v3.slqw"
    lora_path = v3_dir / "lora_k1_recovery.safetensors"
    slqw_sha = sha256_file(slqw_path)
    lora_sha = sha256_file(lora_path)
    require(slqw_sha == V3_SLQW_SHA256, "V3_SLQW_SHA", f"got {slqw_sha} != {V3_SLQW_SHA256}")
    require(lora_sha == V3_LORA_SHA256, "V3_LORA_SHA", f"got {lora_sha} != {V3_LORA_SHA256}")
    log("Verified live SiliGoedel-V3 archive & LoRA SHA-256 bit-exact.")

    cfg = json.loads((v3_dir / "config.json").read_text(encoding="utf-8"))
    arch = GoedelArch.from_config_dict(cfg)
    tokenizer = Tokenizer.from_file(str(v3_dir / "tokenizer.json"))

    # 2. Load datasets (NuminaMath-LEAN + locked Pure-Init splits)
    parquet_path = Path(
        hf_hub_download(
            repo_id=NUMINA_REPO,
            revision=NUMINA_REV,
            filename=NUMINA_PARQUET,
            repo_type="dataset",
        )
    )
    numina = load_disjoint_numina_lean_splits(parquet_path, tokenizer, seq_len=512, eval_chunks_n=32, val_chunks_n=16, cal_chunks_n=96)
    test_ppl_recs = load_pure_init_jsonl(Path(args.test_ppl_file))
    test_eval_recs = load_pure_init_jsonl(Path(args.test_eval_file))
    pure_ppl_chunks = build_pure_init_token_chunks(test_ppl_recs, tokenizer, seq_len=512)
    log(
        f"Loaded datasets: Numina eval={len(numina['eval_chunks'])} chunks, "
        f"Pure-Init test_ppl={len(pure_ppl_chunks)} chunks ({len(test_ppl_recs)} recs), "
        f"test_eval={len(test_eval_recs)} theorems"
    )

    # 3. Unpack live siligoedel_v3.slqw into GPU (embed_tokens on CPU; packed D4 if VRAM < 60 GiB)
    keep_d4_packed = bool(args.packed_d4 or (vram_gib < 60.0))
    t_unp = time.perf_counter()
    sd, _manifest = unpack_slqw4_to_sd(
        slqw_path,
        device=args.device,
        keep_embed_on_cpu=True,
        keep_d4_packed=keep_d4_packed,
        verify_first=True,
    )
    alloc_gib = round(torch.cuda.memory_allocated() / float(1024 ** 3), 2)
    log(
        f"Unpacked siligoedel_v3.slqw ({len(sd)} tensors, keep_d4_packed={keep_d4_packed}, "
        f"vram_alloc={alloc_gib} GiB) in {time.perf_counter() - t_unp:.1f}s"
    )
    model = Qwen35TextModel(arch, sd, device=args.device)

    # 4. Zeroshot parity check (without LoRA)
    v3_zs_numina, _ = eval_nll_and_top64(model, numina["eval_chunks"])
    v3_zs_pure, _ = eval_nll_and_top64(model, pure_ppl_chunks)
    log(f"V3 Zero-Shot: Numina NLL={v3_zs_numina['nll']:.6f} PPL={v3_zs_numina['ppl']:.4f} | Pure-Init NLL={v3_zs_pure['nll']:.6f} PPL={v3_zs_pure['ppl']:.4f}")
    require(abs(v3_zs_numina["nll"] - 1.352277) < 0.01, "V3_ZS_PARITY", f"V3 zeroshot NLL drift: {v3_zs_numina['nll']}")

    # 5. Attach live K=1 LoRA & verify published parity
    model.lora_modules = load_lora_safetensors(lora_path, device=args.device)
    require(len(model.lora_modules) == 192, "V3_LORA_CNT", f"expected 192 adapters, got {len(model.lora_modules)}")
    v3_lora_numina, _ = eval_nll_and_top64(model, numina["eval_chunks"])
    v3_lora_pure, _ = eval_nll_and_top64(model, pure_ppl_chunks)
    log(f"V3 + K=1 LoRA: Numina NLL={v3_lora_numina['nll']:.6f} PPL={v3_lora_numina['ppl']:.4f} | Pure-Init NLL={v3_lora_pure['nll']:.6f} PPL={v3_lora_pure['ppl']:.4f}")
    require(abs(v3_lora_numina["nll"] - 1.059470) < 0.01, "V3_LORA_PARITY", f"V3 LoRA NLL drift: {v3_lora_numina['nll']}")

    # 6. Arm_V3_Base: p1..p6 + test_eval_80 (k=4)
    log("Running Arm_V3_Base on p1..p6 and test_eval_80 ...")
    p6_v3_base = run_p6_prompts(model, tokenizer, max_new_tokens=128, schmitt_cfg=None)
    arm_v3_base = run_eval_80_arm(
        model,
        tokenizer,
        test_eval_recs,
        arm_name="Arm_V3_Base",
        out_jsonl=out_dir / "candidates_Arm_V3_Base.jsonl",
        k_eval=args.k_eval,
        max_new_tokens=args.max_new_tokens,
        eval_bs=args.eval_bs,
        base_seed=args.seed,
        temperature=0.6,
        top_p=0.95,
        schmitt_cfg=None,
    )
    log(f"Arm_V3_Base done: {arm_v3_base['total_gen_tokens']} toks in {arm_v3_base['wall_seconds']}s ({arm_v3_base['throughput_tok_s']} tok/s)")

    # 7. Arm_T1_V3_Schmitt: exact same weights + SchmittProofLoopStabilizer (coupled RNG)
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
    log("Running Arm_T1_V3_Schmitt on p1..p6 and test_eval_80 ...")
    p6_t1_schmitt = run_p6_prompts(model, tokenizer, max_new_tokens=128, schmitt_cfg=schmitt_cfg)
    arm_t1_schmitt = run_eval_80_arm(
        model,
        tokenizer,
        test_eval_recs,
        arm_name="Arm_T1_V3_Schmitt",
        out_jsonl=out_dir / "candidates_Arm_T1_V3_Schmitt.jsonl",
        k_eval=args.k_eval,
        max_new_tokens=args.max_new_tokens,
        eval_bs=args.eval_bs,
        base_seed=args.seed,
        temperature=0.6,
        top_p=0.95,
        schmitt_cfg=schmitt_cfg,
    )
    log(
        f"Arm_T1_V3_Schmitt done: {arm_t1_schmitt['total_gen_tokens']} toks in {arm_t1_schmitt['wall_seconds']}s "
        f"(interventions={arm_t1_schmitt['schmitt_summary']['total_interventions']}, "
        f"candidates_intervened={arm_t1_schmitt['schmitt_summary']['candidates_intervened']})"
    )

    receipt: dict[str, Any] = {
        "schema": "siligoedel_v31_job_a_receipt.v1",
        "hardware": {
            "gpu": gpu_name,
            "vram_total_gib": vram_gib,
            "keep_d4_packed": keep_d4_packed,
            "model_vram_alloc_gib": alloc_gib,
        },
        "ancestry": {
            "repo": V3_REPO,
            "rev": V3_REV,
            "slqw_sha256": slqw_sha,
            "lora_sha256": lora_sha,
        },
        "eval_parity": {
            "v3_zeroshot_numina": v3_zs_numina,
            "v3_zeroshot_pure_init": v3_zs_pure,
            "v3_lora_numina": v3_lora_numina,
            "v3_lora_pure_init": v3_lora_pure,
        },
        "p6_Arm_V3_Base": p6_v3_base,
        "p6_Arm_T1_V3_Schmitt": p6_t1_schmitt,
        "arms": {
            "Arm_V3_Base": arm_v3_base,
            "Arm_T1_V3_Schmitt": arm_t1_schmitt,
        },
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }
    sha = write_sealed_json(out_dir / "job_a_receipt.json", receipt)
    log(f"Job A COMPLETE in {receipt['total_wall_seconds']}s (receipt_sha256={sha[:16]}...)")
    return receipt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Job A: SiliGoedel-V3 baseline + Track 1 Schmitt eval")
    p.add_argument("--cpu-selftest", action="store_true")
    p.add_argument("--test-ppl-file", type=str, default="")
    p.add_argument("--test-eval-file", type=str, default="")
    p.add_argument("--out-dir", type=str, default="/tmp/job_a_out")
    p.add_argument("--work-dir", type=str, default="/tmp/job_a_work")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--k-eval", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--eval-bs", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--packed-d4", action="store_true")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.cpu_selftest:
        run_core_cpu_selftest()
        print("JOB_A_CPU_SELFTEST_OK")
        return
    require(bool(args.test_ppl_file) and bool(args.test_eval_file), "MISSING_DATA", "pass --test-ppl-file and --test-eval-file")
    run_job_a(args)


if __name__ == "__main__":
    main()
