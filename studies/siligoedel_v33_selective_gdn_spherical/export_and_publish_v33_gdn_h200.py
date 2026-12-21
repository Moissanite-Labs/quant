#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export, fail-closed cold-subprocess verify, and publish
ahrazzle/SiliGoedel-V3.3-SelectiveGDN-Joint1b46-NVFP4 inside an HF Cloud H200 job.

Hard invariants:
  - Merges the SiliGoedel-V3.2 sleep-consolidated LoRA (192 adapters) into pinned
    PrincetonPLI/Goedel-Prover-V3 text weights (333 dead ViT tensors stripped).
  - Packs ONLY the 192 dense MLP projections into bit-exact Joint1b x 4/6 NVFP4
    (5.5625 bpw, b=16, 1,152 packed buffers, 22.2619 dB SQNR), keeping ALL 144
    Gated-DeltaNet (GDN) recurrent projections and ALL 64 Full-Attention projections
    (208 token-mixing matrices total) bit-identically untouched in BF16.
  - Frees ALL export RAM/VRAM (`torch.cuda.memory_allocated() == 0`), then spawns
    a brand-new `python3 -I -B` subprocess loading strictly from saved shards on NVMe.
  - ABORTS before ANY Hugging Face Hub API write if ANY cold-reload gate or
    pre-upload hygiene gate fails.
  - Verifies EVERY uploaded shard & file via Hub API `repo_info(files_metadata=True)`
    (private=False, config_parsed=True, exact byte size & LFS SHA-256 on every shard),
    then mirrors ONLY small non-weight receipts (WEIGHTS=0) to the bucket.

Zero bare assert statements.
"""
from __future__ import annotations

import os

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
os.environ["HF_HUB_DISABLE_KERNEL_DOWNLOAD"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "120")

import argparse
import gc
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REPO_ID = "ahrazzle/SiliGoedel-V3.3-SelectiveGDN-Joint1b46-NVFP4"
UPSTREAM_REPO = "PrincetonPLI/Goedel-Prover-V3"
UPSTREAM_REV = "a3c768ef80fa584bee63777bc68eecaf6c0858ca"
FLAGSHIP_REPO = "ahrazzle/SiliGoedel-V3.2"
FLAGSHIP_REV = "06726556b10be7b54156deba9d700dd6eeca2134"
EXPECTED_LORA_SHA256 = "33737298579c25ab65e9cb0f1960a0788278adee88149ac685189fc837319e54"
H200_HOURLY_USD = 5.00

UPSTREAM_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
)

NON_WEIGHT_RECEIPT_ALLOWLIST = (
    "README.md",
    "SHA256SUMS",
    "LICENSE",
    "NOTICE_UPSTREAM_LICENSE.txt",
    "config.json",
    "joint1b46_config.json",
    "honex24b_tubeguard_config.json",
    "cold_reload_receipt.json",
    "publish_receipt.json",
    "siligoedel_selective_gdn_loader.py",
    "honex_24b_ctrl.py",
    "quant_joint1b46_core.py",
)

START_MONO = time.monotonic()


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[PUB-V33-GDN {utc_now_iso()} | +{time.monotonic() - START_MONO:6.1f}s] {msg}", flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def clean_pycache(root: Path) -> None:
    for p in list(root.rglob("__pycache__")):
        if p.is_dir():
            shutil.rmtree(p)
    for p in list(root.rglob("*.pyc")):
        if p.is_file():
            p.unlink()


def build_joint1b46_config_dict() -> Dict[str, Any]:
    return {
        "schema_version": "siliquant_joint1b46_selective_gdn_v1",
        "quant_method": "siliquant_joint1b46",
        "format": "joint1b-46-nvfp4-selective-v1",
        "quant_scope": "mlp_only",
        "base_model": UPSTREAM_REPO,
        "base_model_revision": UPSTREAM_REV,
        "sleep_lora_source": FLAGSHIP_REPO,
        "sleep_lora_source_revision": FLAGSHIP_REV,
        "sleep_lora_sha256": EXPECTED_LORA_SHA256,
        "vit_tensors_stripped": 333,
        "block_size": 16,
        "quantized_subset_nominal_bpw": 5.5625,
        "effective_bpw_400_linear": 8.65776,
        "compression_ratio_400_linear_vs_bf16": 1.8481,
        "compression_ratio_total_checkpoint_vs_bf16": 1.7095,
        "micro_format": {
            "qweight": "2x signed E2M1 nibbles packed per uint8 (low=even, high=odd)",
            "scales": "UE4M3FN unsigned block scale per 16-element block (uint8, 0x00..0x7E)",
            "mu": "IEEE-754 FP16 block arithmetic mean (0.0 on raw bypass blocks)",
            "gate_mask": "bit-packed uint8 (1 bit/block, LSB-first: 1=raw 4/6 bypass, 0=MC-FWHT-16 4/6)",
            "gs_raw_46": "FP32 per-matrix global scale amax/(6*256) for raw 4/6 branch",
            "gs_mc_46": "FP32 per-matrix global scale amax/(6*256) for MC-FWHT-16 4/6 branch",
        },
        "scope": {
            "quantized_matrices": 192,
            "quantized_params": 17_112_760_320,
            "quantized_modules": "All 64 layers dense MLP projections (gate_proj, up_proj, down_proj)",
            "preserved_bf16_linear_matrices": 208,
            "preserved_bf16_linear_params": 7_214_202_880,
            "preserved_bf16_linear_modules": [
                "all 48 Gated-DeltaNet (GDN) layers: in_proj_qkv, in_proj_z, out_proj (144 matrices)",
                "all 16 Full-Attention layers: q_proj, k_proj, v_proj, o_proj (64 matrices)",
            ],
            "preserved_uncompressed_auxiliary": [
                "model.language_model.embed_tokens.weight (BF16)",
                "lm_head.weight (BF16)",
                "96 linear_attn.in_proj_{a,b}.weight (BF16)",
                "353 RMSNorms, conv1d weights, A_log, dt_bias (FP32)",
            ],
        },
    }


def build_honex24b_config_dict() -> Dict[str, Any]:
    return {
        "schema_version": "honex_24b_tubeguard_v1",
        "controller": "HoneX24TubeGuardController",
        "state_bytes": 24,
        "zero_float_arithmetic": True,
        "zero_bf16_peeking": True,
        "signal": "quantized_top2_logit_margin",
        "quant_scope": "mlp_only",
        "default_target_escalation_rate": 0.05,
        "p_star_q16": 3276,
        "k_int_q16": 1311,
        "k_prop_q16": 2621,
        "err_clip_q16": 13107,
        "d_hard_q32": 10_737_418_240,
        "calibration_split": "disjoint_dev_val_16 (4,462 decode tokens, 0/0/0 overlap with test_eval_80)",
        "calibrated_tau0_5pct_float": 0.125,
        "calibrated_tau0_q32_5pct": 536_870_912,
        "calibrated_tau0_10pct_float": 0.375,
        "calibrated_tau0_q32_10pct": 1_610_612_736,
        "schmitt_loop_stabilizer": {
            "enabled": True,
            "window": 48,
            "repeat_hi": 3,
            "repeat_lo": 1,
            "min_tokens_before_latch": 24,
            "penalty_delta": 3.5,
        },
        "verified_h200_80_theorem_performance": {
            "pass_at_1_count": 27,
            "n_theorems": 80,
            "retention_vs_bf16_29_80": 0.931,
            "realised_escalation_rate": 0.04793,
            "escalated_steps": 1092,
            "total_decode_steps": 22783,
            "escalated_token_changed": 394,
            "err_statement_tampered": 29,
            "tactic_loops": 0,
            "fallback_bf16_model": FLAGSHIP_REPO,
        },
    }


def mirror_non_weight_receipts(
    packed_dir: Path,
    bucket_receipts_dir: Path,
    publish_receipt: Dict[str, Any],
) -> None:
    bucket_receipts_dir.mkdir(parents=True, exist_ok=True)
    pub_path = bucket_receipts_dir / "publish_receipt.json"
    pub_path.write_text(json.dumps(publish_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    total_bytes = int(pub_path.stat().st_size)
    copied = [f"publish_receipt.json ({total_bytes} B)"]
    for fn in NON_WEIGHT_RECEIPT_ALLOWLIST:
        if fn == "publish_receipt.json":
            continue
        src = packed_dir / fn
        if src.is_file():
            dst = bucket_receipts_dir / fn
            shutil.copy2(src, dst)
            sz = int(dst.stat().st_size)
            total_bytes += sz
            copied.append(f"{fn} ({sz} B)")

    forbidden_exts = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".model"}
    for p in bucket_receipts_dir.rglob("*"):
        if p.is_file():
            require(
                p.suffix.lower() not in forbidden_exts,
                f"WEIGHTS=0 VIOLATION in bucket receipts dir: {p.name}",
            )
    require(total_bytes < 512_000, f"Non-weight receipt mirror unexpectedly large: {total_bytes} B")
    log(f"Mirrored {len(copied)} non-weight receipts ({total_bytes} B total, WEIGHTS=0) -> {bucket_receipts_dir}")


def main() -> int:
    p = argparse.ArgumentParser(description="Export, cold-verify, and publish SiliGoedel-V3.3 Selective-GDN")
    p.add_argument("--src-dir", type=str, required=True)
    p.add_argument("--pub-dir", type=str, required=True)
    p.add_argument("--sgq4-dir", type=str, required=True)
    p.add_argument("--test-eval-file", type=str, required=True)
    p.add_argument("--lora-sleep-file", type=str, required=True)
    p.add_argument("--lean-bin", type=str, required=True)
    p.add_argument("--leanchecker-bin", type=str, required=True)
    p.add_argument("--bucket-receipts-dir", type=str, required=True)
    p.add_argument("--verify-workers", type=int, default=16)
    args = p.parse_args()

    src_dir = Path(args.src_dir).resolve()
    pub_dir = Path(args.pub_dir).resolve()
    sgq4_dir = Path(args.sgq4_dir).resolve()
    bucket_receipts_dir = Path(args.bucket_receipts_dir).resolve()
    for d in (pub_dir, src_dir, sgq4_dir):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))

    import build_v33_gdn_model_card as card_mod
    import cold_verify_v33_gdn as cold_mod
    from siligoedel_v32b_core import load_lora_safetensors
    from siligoedel_selective_gdn_loader import (
        LINEAR_BACKBONE_GROUPS,
        PackedJoint1b46Linear,
        _LUT_CACHE,
        classify_siligoedel_selective_tensor,
        save_packed_siligoedel_selective_checkpoint,
    )
    from run_siligoedel_v33_selective_gdn_h200 import load_stock_bf16_cpu

    require(torch.cuda.is_available(), "CUDA GPU required for H200 export and publish")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _ = torch.zeros(1, device=dev)
    del _
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    gpu_name = torch.cuda.get_device_name(0)
    log(f"Starting export & publish pipeline on {gpu_name} | torch={torch.__version__}")

    lora_path = Path(args.lora_sleep_file).resolve()
    require(lora_path.is_file(), f"Missing sleep LoRA file: {lora_path}")
    lora_sha = sha256_file(lora_path)
    require(lora_sha == EXPECTED_LORA_SHA256, f"Sleep LoRA SHA mismatch: {lora_sha} != {EXPECTED_LORA_SHA256}")

    packed_dir = Path("/var/tmp/packed_siligoedel_v33_gdn")
    bf16_hashes_path = Path("/var/tmp/bf16_token_mix_hashes.json")
    export_stats_path = Path("/var/tmp/export_stats.json")
    cold_receipt_path = Path("/var/tmp/cold_reload_receipt.json")

    export_nvml = cold_mod.NVMLPowerMonitor(device_index=0, sample_hz=10.0)
    export_nvml.start()

    # 1. Download pinned upstream weights & tokenizer files + Apache-2.0 LICENSE
    t_dl = time.monotonic()
    log(f"Downloading pinned {UPSTREAM_REPO}@{UPSTREAM_REV[:12]} ...")
    snap_dir = Path(
        snapshot_download(
            repo_id=UPSTREAM_REPO,
            revision=UPSTREAM_REV,
            allow_patterns=[
                "config.json",
                "model.safetensors.index.json",
                "*.safetensors",
                *UPSTREAM_TOKENIZER_FILES,
            ],
        )
    )
    license_path = Path(
        hf_hub_download(repo_id=FLAGSHIP_REPO, revision=FLAGSHIP_REV, filename="LICENSE")
    )
    log(f"Downloads complete in {time.monotonic() - t_dl:.1f}s")
    for fn in ("config.json", "model.safetensors.index.json", *UPSTREAM_TOKENIZER_FILES):
        require((snap_dir / fn).is_file(), f"Missing upstream file: {fn}")
    require(license_path.is_file(), "Missing downloaded Apache-2.0 LICENSE")

    # 2. Load stock BF16 text weights (333 ViT tensors stripped) + sleep LoRA
    sd_stock_cpu, vit_stripped = load_stock_bf16_cpu(snap_dir)
    require(vit_stripped == 333, f"Expected 333 ViT tensors stripped, got {vit_stripped}")
    lora_sleep_cpu = load_lora_safetensors(lora_path, device="cpu")
    require(len(lora_sleep_cpu) == 192, f"Expected 192 sleep LoRA adapters, got {len(lora_sleep_cpu)}")

    # 3. Merge LoRA + pack 192 MLP matrices into bit-exact Joint1b x 4/6 + hash 208 BF16 token-mixing matrices
    t_q = time.monotonic()
    sd_packed_cpu: Dict[str, Any] = {}
    bf16_token_mix_hashes: Dict[str, str] = {}
    tot_sse = 0.0
    tot_energy = 0.0
    tot_blocks = 0
    tot_bypass = 0
    tot_sel4 = 0
    n_packed_mlp = 0
    lora_merged_count = 0

    with torch.no_grad():
        for k in sorted(sd_stock_cpu.keys()):
            v_cpu = sd_stock_cpu[k]
            grp, pol = classify_siligoedel_selective_tensor(k, quant_scope="mlp_only")
            if pol == "keep_cpu_bf16":
                sd_packed_cpu[k] = v_cpu.to(dtype=torch.bfloat16).contiguous()
                continue

            w = v_cpu.to(device=dev, non_blocking=False)
            if k in lora_sleep_cpu:
                a_c, b_c, sc = lora_sleep_cpu[k]
                a_g = a_c.to(device=dev, dtype=torch.float32)
                b_g = b_c.to(device=dev, dtype=torch.float32)
                w = (w.float() + float(sc) * (b_g @ a_g)).to(torch.bfloat16).contiguous()
                del a_g, b_g
                lora_merged_count += 1

            if pol == "quant_joint1b46":
                pk_gpu, st = PackedJoint1b46Linear.from_weight(w)
                sd_packed_cpu[k] = PackedJoint1b46Linear(
                    qweight=pk_gpu.qweight.to("cpu").contiguous(),
                    scales=pk_gpu.scales.to("cpu").contiguous(),
                    mu=pk_gpu.mu.to("cpu").contiguous(),
                    gate_mask=pk_gpu.gate_mask.to("cpu").contiguous(),
                    gs_raw_46=pk_gpu.gs_raw_46.to("cpu").contiguous(),
                    gs_mc_46=pk_gpu.gs_mc_46.to("cpu").contiguous(),
                )
                del pk_gpu, w
                tot_sse += float(st["sse_f64"])
                tot_energy += float(st["energy_f64"])
                tot_blocks += int(st["n_blocks"])
                tot_bypass += int(st["n_bypass"])
                tot_sel4 += int(st["n_sel4"])
                n_packed_mlp += 1
            else:
                w_cpu = w.to("cpu").contiguous()
                del w
                if grp in LINEAR_BACKBONE_GROUPS:
                    require(w_cpu.dtype == torch.bfloat16, f"Preserved token-mixing matrix {k} dtype {w_cpu.dtype} != bf16")
                    bf16_token_mix_hashes[k] = sha256_bytes(w_cpu.view(torch.uint8).numpy().tobytes())
                sd_packed_cpu[k] = w_cpu

    torch.cuda.synchronize(dev)
    quant_time_s = round(time.monotonic() - t_q, 2)
    sqnr_db = round(10.0 * math.log10(tot_energy / max(tot_sse, 1e-30)), 4)
    rel_rmse = round(math.sqrt(tot_sse / max(tot_energy, 1e-30)), 6)
    bypass_frac = round(tot_bypass / float(max(tot_blocks, 1)), 5)
    sel4_frac = round(tot_sel4 / float(max(tot_blocks, 1)), 5)
    log(
        f"Packed {n_packed_mlp} MLP matrices in {quant_time_s}s | lora_merged={lora_merged_count} | "
        f"preserved_bf16={len(bf16_token_mix_hashes)} | SQNR={sqnr_db} dB | bypass={bypass_frac} | sel4={sel4_frac}"
    )

    require(n_packed_mlp == 192, f"Expected 192 packed MLP matrices, got {n_packed_mlp}")
    require(lora_merged_count == 192, f"Expected 192 merged LoRA adapters, got {lora_merged_count}")
    require(len(bf16_token_mix_hashes) == 208, f"Expected 208 preserved BF16 matrices, got {len(bf16_token_mix_hashes)}")
    require(abs(sqnr_db - 22.2619) <= 0.005, f"MLP SQNR drift: {sqnr_db} != 22.2619")
    require(abs(bypass_frac - 0.41975) <= 0.002, f"Bypass frac drift: {bypass_frac} != 0.41975")
    require(abs(sel4_frac - 0.39710) <= 0.002, f"Sel4 frac drift: {sel4_frac} != 0.39710")

    bf16_hashes_path.write_text(json.dumps(bf16_token_mix_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 4. Save sharded safetensors (<= 4.5 GB/shard) + configs + tokenizer + license + bundled code
    if packed_dir.exists():
        shutil.rmtree(packed_dir)
    packed_dir.mkdir(parents=True, exist_ok=True)

    t_save = time.monotonic()
    save_meta = save_packed_siligoedel_selective_checkpoint(
        sd_packed_cpu, packed_dir, quant_scope="mlp_only", max_shard_bytes=4_500_000_000
    )
    save_time_s = round(time.monotonic() - t_save, 2)
    log(
        f"Saved {save_meta['shard_count']} packed shards ({save_meta['total_tensor_bytes']:,} B) "
        f"to {packed_dir} in {save_time_s}s"
    )

    joint_cfg = build_joint1b46_config_dict()
    honex_cfg = build_honex24b_config_dict()

    up_cfg = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
    up_cfg.pop("vision_config", None)
    up_cfg["language_model_only"] = True
    up_cfg["joint1b46_config"] = joint_cfg
    up_cfg["honex24b_tubeguard_config"] = honex_cfg
    (packed_dir / "config.json").write_text(json.dumps(up_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (packed_dir / "joint1b46_config.json").write_text(
        json.dumps(joint_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (packed_dir / "honex24b_tubeguard_config.json").write_text(
        json.dumps(honex_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    for fn in UPSTREAM_TOKENIZER_FILES:
        shutil.copy2(snap_dir / fn, packed_dir / fn)
    shutil.copy2(license_path, packed_dir / "LICENSE")
    for py_fn in ("siligoedel_selective_gdn_loader.py", "honex_24b_ctrl.py", "quant_joint1b46_core.py"):
        shutil.copy2(src_dir / py_fn, packed_dir / py_fn)
    clean_pycache(packed_dir)

    # 5. Free ALL export RAM/VRAM (`torch.cuda.memory_allocated() == 0`) & stop export NVML
    del sd_stock_cpu, lora_sleep_cpu, sd_packed_cpu
    _LUT_CACHE.clear()
    gc.collect()
    torch.cuda.synchronize(dev)
    if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
        torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    alloc_after_free = int(torch.cuda.memory_allocated(dev))
    if alloc_after_free != 0:
        log(f"VRAM still allocated ({alloc_after_free} B) after clear:\n{torch.cuda.memory_summary(dev)}")
    require(alloc_after_free == 0, f"GPU VRAM not zeroed pre-cold-verify: {alloc_after_free} B")
    nvml_export = export_nvml.stop()

    export_stats = {
        "upstream_base_repo": UPSTREAM_REPO,
        "upstream_base_rev": UPSTREAM_REV,
        "flagship_repo": FLAGSHIP_REPO,
        "flagship_rev": FLAGSHIP_REV,
        "lora_sleep_sha256": lora_sha,
        "quant_scope": "mlp_only",
        "quant_time_s": quant_time_s,
        "save_time_s": save_time_s,
        "n_packed_mlp_matrices": n_packed_mlp,
        "n_preserved_bf16_token_mixing_matrices": len(bf16_token_mix_hashes),
        "n_blocks": tot_blocks,
        "mlp_sqnr_db": sqnr_db,
        "mlp_rel_rmse": rel_rmse,
        "mlp_bypass_frac": bypass_frac,
        "mlp_sel4_frac": sel4_frac,
        "nvml_export": nvml_export,
    }
    export_stats_path.write_text(json.dumps(export_stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log("Export memory zeroed (0 B GPU VRAM); spawning brand-new isolated cold-subprocess verifier ...")

    # 6. FAIL-CLOSED ISOLATED COLD-SUBPROCESS VERIFICATION (BEFORE ANY HUB API WRITE)
    sub_env = dict(os.environ)
    sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
    sub_env["USE_HUB_KERNELS"] = "0"
    sub_env["TRANSFORMERS_NO_KERNELS"] = "1"
    sub_env["HF_HUB_DISABLE_KERNEL_DOWNLOAD"] = "1"
    sub_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cmd = [
        sys.executable,
        "-I",
        "-B",
        str(pub_dir / "cold_verify_v33_gdn.py"),
        "--model-dir", str(packed_dir),
        "--src-dir", str(src_dir),
        "--sgq4-dir", str(sgq4_dir),
        "--test-eval-file", str(Path(args.test_eval_file).resolve()),
        "--lean-bin", args.lean_bin,
        "--leanchecker-bin", args.leanchecker_bin,
        "--bf16-hashes-json", str(bf16_hashes_path),
        "--export-stats-json", str(export_stats_path),
        "--out-json", str(cold_receipt_path),
        "--device", "cuda",
        "--verify-workers", str(args.verify_workers),
    ]
    proc = subprocess.run(cmd, env=sub_env, check=False)
    if proc.returncode != 0 or not cold_receipt_path.is_file():
        log(f"ABORT_HUB_UPLOAD: Cold-subprocess verification FAILED (rc={proc.returncode})")
        bucket_receipts_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(export_stats_path, bucket_receipts_dir / "failed_export_stats.json")
        return 1

    cold_receipt = json.loads(cold_receipt_path.read_text(encoding="utf-8"))
    if cold_receipt.get("all_gates_passed") is not True:
        log("ABORT_HUB_UPLOAD: cold_reload_receipt.json did not pass all gates")
        bucket_receipts_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cold_receipt_path, bucket_receipts_dir / "failed_cold_reload_receipt.json")
        return 1
    log("Cold-subprocess verification PASSED ALL GATES!")

    # 7. Bundle cold_reload_receipt.json + render apros README + NOTICE + SHA256SUMS + fail-closed hygiene
    shutil.copy2(cold_receipt_path, packed_dir / "cold_reload_receipt.json")
    clean_pycache(packed_dir)
    bundle_res = card_mod.generate_and_verify_release_bundle(packed_dir, cold_receipt)
    sha_map: Dict[str, str] = bundle_res["sha256_map"]
    hygiene_gates: Dict[str, Any] = bundle_res["hygiene_gates"]
    log(f"PRE-UPLOAD HYGIENE & SHA256SUMS PASSED: {hygiene_gates}")

    # 8. Upload to Public Hugging Face Hub
    api = HfApi()
    t_up = time.monotonic()
    log(f"Ensuring public Hub repository {REPO_ID} (private=False) ...")
    api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)
    clean_pycache(packed_dir)
    log(f"Uploading verified packed checkpoint ({len(sha_map) + 1} files) to {REPO_ID} ...")
    commit_info = api.upload_folder(
        folder_path=str(packed_dir),
        repo_id=REPO_ID,
        repo_type="model",
        commit_message=(
            "Publish verified SiliGoedel-V3.3-SelectiveGDN-Joint1b46-NVFP4 "
            "(cold-subprocess WT2 + live Lean 4.36.0 parity PASS)"
        ),
    )
    upload_time_s = round(time.monotonic() - t_up, 2)
    commit_oid = str(getattr(commit_info, "oid", "") or "")
    log(f"Hub upload completed in {upload_time_s}s | commit_oid={commit_oid}")

    # 9. Post-Upload Hub API Verification (private=False, config_parsed=True, every file + LFS SHA-256)
    log("Verifying live Hub repo metadata & every shard LFS SHA-256 ...")
    info = None
    config_parsed = False
    for attempt in range(6):
        info = api.repo_info(repo_id=REPO_ID, repo_type="model", files_metadata=True)
        config_parsed = bool(getattr(info, "config", None) is not None)
        if config_parsed:
            break
        log(f"Waiting for Hub config.json indexing (attempt {attempt + 1}/6) ...")
        time.sleep(3.0)
    require(info is not None, f"Failed to fetch Hub repo_info for {REPO_ID}")
    require(info.private is False, f"Hub repo {REPO_ID} is NOT public (private={info.private})")
    require(config_parsed, f"Hub repo {REPO_ID} config_parsed is False!")
    hub_siblings = {s.rfilename: s for s in (info.siblings or [])}

    sums_sha = sha256_file(packed_dir / "SHA256SUMS")
    expected_all = dict(sha_map)
    expected_all["SHA256SUMS"] = sums_sha

    verified_shards: List[Dict[str, Any]] = []
    verified_total_files = 0
    for rel, local_sha in sorted(expected_all.items()):
        require(rel in hub_siblings, f"Missing file on Hub: {rel}")
        sib = hub_siblings[rel]
        local_size = int((packed_dir / rel).stat().st_size)
        if sib.size is not None:
            require(int(sib.size) == local_size, f"Hub size mismatch for {rel}: {sib.size} != {local_size}")
        lfs_obj = getattr(sib, "lfs", None)
        lfs_sha = None
        if lfs_obj is not None:
            lfs_sha = lfs_obj.get("sha256") if isinstance(lfs_obj, dict) else getattr(lfs_obj, "sha256", None)
            if lfs_sha is not None:
                require(
                    str(lfs_sha).lower() == local_sha.lower(),
                    f"Hub LFS SHA-256 mismatch for {rel}: {lfs_sha} != {local_sha}",
                )
        if rel.endswith(".safetensors"):
            require(lfs_sha is not None, f"Shard {rel} missing Hub LFS SHA-256")
            verified_shards.append(
                {
                    "filename": rel,
                    "bytes": local_size,
                    "lfs_sha256": str(lfs_sha).lower(),
                    "matches_local_sha256": True,
                }
            )
        verified_total_files += 1

    require(
        len(verified_shards) == cold_receipt["packed_footprint"]["shard_count"],
        f"Shard count mismatch: {len(verified_shards)} != {cold_receipt['packed_footprint']['shard_count']}",
    )
    log(
        f"Hub API verification PASSED: private=False | config_parsed={config_parsed} | "
        f"{verified_total_files}/{len(expected_all)} files | {len(verified_shards)}/{len(verified_shards)} shards LFS SHA-256 EXACT!"
    )

    total_wall_s = round(time.monotonic() - START_MONO, 2)
    est_usd = round((total_wall_s / 3600.0) * H200_HOURLY_USD, 4)

    publish_receipt = {
        "schema_version": "siligoedel-v33-selective-gdn-publish-receipt-v1",
        "timestamp_utc": utc_now_iso(),
        "repo_id": REPO_ID,
        "hub_url": f"https://huggingface.co/{REPO_ID}",
        "public": True,
        "config_parsed": config_parsed,
        "commit_oid": commit_oid,
        "upstream_base_repo": UPSTREAM_REPO,
        "upstream_base_rev": UPSTREAM_REV,
        "flagship_repo": FLAGSHIP_REPO,
        "flagship_rev": FLAGSHIP_REV,
        "upload_time_s": upload_time_s,
        "total_job_wall_s": total_wall_s,
        "estimated_h200_usd": est_usd,
        "hygiene_gates": hygiene_gates,
        "hub_api_verification": {
            "private": False,
            "config_parsed": config_parsed,
            "verified_total_files": verified_total_files,
            "verified_safetensors_shards": len(verified_shards),
            "all_lfs_sha256_exact": True,
            "shards": verified_shards,
        },
        "key_file_sha256": {
            "SHA256SUMS": sums_sha,
            "README.md": sha_map["README.md"],
            "config.json": sha_map["config.json"],
            "joint1b46_config.json": sha_map["joint1b46_config.json"],
            "honex24b_tubeguard_config.json": sha_map["honex24b_tubeguard_config.json"],
            "cold_reload_receipt.json": sha_map["cold_reload_receipt.json"],
            "siligoedel_selective_gdn_loader.py": sha_map["siligoedel_selective_gdn_loader.py"],
            "honex_24b_ctrl.py": sha_map["honex_24b_ctrl.py"],
            "quant_joint1b46_core.py": sha_map["quant_joint1b46_core.py"],
        },
        "packed_footprint_summary": {
            "shard_count": cold_receipt["packed_footprint"]["shard_count"],
            "max_shard_gb": cold_receipt["packed_footprint"]["max_shard_gb"],
            "packed_400_linear_bytes": cold_receipt["packed_footprint"]["packed_400_linear_bytes"],
            "bf16_400_linear_bytes": cold_receipt["packed_footprint"]["bf16_400_linear_bytes"],
            "effective_bpw_400_linear": cold_receipt["packed_footprint"]["effective_bpw_400_linear"],
            "compression_ratio_400_linear_vs_bf16": cold_receipt["packed_footprint"][
                "compression_ratio_400_linear_vs_bf16"
            ],
            "total_checkpoint_tensor_bytes": cold_receipt["packed_footprint"]["total_checkpoint_tensor_bytes"],
            "bf16_total_checkpoint_bytes": cold_receipt["packed_footprint"]["bf16_total_checkpoint_bytes"],
            "compression_ratio_total_checkpoint_vs_bf16": cold_receipt["packed_footprint"][
                "compression_ratio_total_checkpoint_vs_bf16"
            ],
            "verified_bf16_token_mixing_matrices": cold_receipt["packed_footprint"][
                "verified_bf16_token_mixing_matrices"
            ],
        },
        "cold_reload_summary": {
            "wt2_ppl": cold_receipt["wikitext2_cold_reload"]["ppl"],
            "wt2_ref_ppl": cold_receipt["wikitext2_cold_reload"]["reference_arm_b_ppl"],
            "wt2_abs_diff": cold_receipt["wikitext2_cold_reload"]["abs_ppl_diff_vs_ref"],
            "wt2_nan_inf": cold_receipt["wikitext2_cold_reload"]["nan_inf_count"],
            "live_lean436_batch_slice": cold_receipt["live_lean436_batch_parity"]["batch_slice"],
            "live_lean436_pass_at_1": (
                f"{cold_receipt['live_lean436_batch_parity']['pass_at_1_count']}/"
                f"{cold_receipt['live_lean436_batch_parity']['n_theorems']}"
            ),
            "live_lean436_exact_set_match": cold_receipt["live_lean436_batch_parity"]["exact_solved_set_match"],
            "live_lean436_axiom_violations": cold_receipt["live_lean436_batch_parity"]["total_axiom_violations"],
        },
        "nvml_combined_summary": cold_receipt["nvml_telemetry"]["combined_export_and_cold_reload"],
    }

    mirror_non_weight_receipts(packed_dir, bucket_receipts_dir, publish_receipt)
    log(f"PUBLISH PIPELINE COMPLETE | url=https://huggingface.co/{REPO_ID} | wall={total_wall_s}s | est_usd=${est_usd:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
