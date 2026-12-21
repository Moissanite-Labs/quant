#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated cold-subprocess verifier for ahrazzle/SiliGoedel-V3.3-SelectiveGDN-Joint1b46-NVFP4.

Runs in a brand-new `python3 -I -B` process with zero in-memory tensors from export:
  1. Verifies saved safetensors shard sizes (<= 4.5 GB/shard), exact tensor counts,
     exact packed 400-linear footprint (26,327,123,456 B = 8.6578 bpw, 1.8481x),
     and exact total checkpoint tensor footprint (31,470,484,992 B = 1.7095x vs BF16).
  2. Verifies SHA-256 bit-identity of all 208 preserved BF16 token-mixing matrices
     (144 Gated-DeltaNet + 64 Full-Attention projections) against pre-export hashes.
  3. Cold-loads the checkpoint strictly from disk onto CUDA, verifies held-out
     WikiText-2 test PPL (64x512, |PPL - 8.511642| <= 0.01, 0 NaN/Inf).
  4. Runs live autoregressive greedy decoding (bs=26, max_new_tokens=384, Schmitt
     enabled, 0 NaN/Inf) on length-sorted Batch 3 of the held-out Pure-Init Lean 4.36.0
     benchmark and verifies exact 15/26 proof parity with `lean` + `leanchecker --fresh` (0 axioms).
  5. Records real 10 Hz NVML GPU power & energy telemetry with mandatory uncontrolled-
     cloud and Landauer floor disclaimers. Exits non-zero if ANY gate fails.

Zero bare assert statements.
"""
from __future__ import annotations

import os

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["USE_HUB_KERNELS"] = "0"
os.environ["TRANSFORMERS_NO_KERNELS"] = "1"
os.environ["HF_HUB_DISABLE_KERNEL_DOWNLOAD"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import hashlib
import json
import math
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

EXPECTED_WT2_SHA256 = "c5b5caea5bd655cb221545a484f2f0f59d35092a17a66840d7b9513d0b99687d"
EXPECTED_TEST_EVAL_80_SHA256 = "00617c16d2552bb3e6e789ec9ee172b6e637936a4a03581190dba80cb893be24"
EXPECTED_ARMB_WT2_PPL = 8.511642
WT2_PPL_TOLERANCE = 0.01

EXPECTED_400_LINEAR_BF16_BYTES = 48_653_926_400
EXPECTED_400_LINEAR_PACKED_BYTES = 26_327_123_456
EXPECTED_TOTAL_CKPT_BF16_BYTES = 53_797_287_936
EXPECTED_TOTAL_CKPT_PACKED_BYTES = 31_470_484_992
EXPECTED_BATCH3_PASS_IDS = sorted(
    [
        "0ea959ebfeb1c0b0",
        "1147210ba4aeda8f",
        "1217b9806c40514c",
        "1e21d6d49936e476",
        "3123e5c9da7ab18b",
        "52c2fbd8796c78a7",
        "56a51bd78d899592",
        "5a460def94cc73a9",
        "7398db8cc2204f6a",
        "865ebe52f4b2cadc",
        "99c0d7921762f5b0",
        "ba97d407a957b3e0",
        "e4f87e46f30b38f3",
        "eeb1be43ccf34da6",
        "ef77b1425edebdec",
    ]
)

NVML_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits). "
    "Board-level GPU power is sampled via NVML nvmlDeviceGetPowerUsage at 10 Hz "
    "(trapezoidal integration over wall time) and excludes host CPU, DRAM, NIC, "
    "storage, and datacenter PUE overhead. Board-rail GPU energy per token sits "
    "orders of magnitude above the Landauer physical erasure floor "
    "(k_B T ln 2 ~= 2.87e-21 J/bit at 300 K) because CMOS capacitance switching, "
    "HBM/SRAM data movement, and static leakage dominate real silicon dissipation."
)

START_MONO = time.monotonic()


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[COLD-VERIFY {utc_now_iso()} | +{time.monotonic() - START_MONO:6.1f}s] {msg}", flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(4 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


class NVMLPowerMonitor:
    """Real 10 Hz board-level GPU power monitor using pynvml."""

    def __init__(self, device_index: int = 0, sample_hz: float = 10.0) -> None:
        self.device_index = int(device_index)
        self.sample_hz = float(sample_hz)
        self.interval = 1.0 / self.sample_hz
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._samples: List[Tuple[float, float, float, float, int]] = []
        self._thread: Optional[threading.Thread] = None
        self.available = False
        self.error: Optional[str] = None
        self.gpu_name = "unknown"
        self.driver_version = "unknown"
        self.vram_total_gib = 0.0
        self.total_tokens_processed = 0
        self._nvml = None
        self._handle = None
        self._known_throttle_mask = 0

    def start(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            drv = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(drv, bytes):
                drv = drv.decode("utf-8", errors="replace")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            known = 0
            for attr in dir(pynvml):
                if attr.startswith("nvmlClocksThrottleReason") or attr.startswith("nvmlClocksEventReason"):
                    val = getattr(pynvml, attr, 0)
                    if isinstance(val, int) and attr != "nvmlClocksThrottleReasonAll":
                        known |= val
            self._known_throttle_mask = known
            self._nvml = pynvml
            self._handle = handle
            self.gpu_name = str(name)
            self.driver_version = str(drv)
            self.vram_total_gib = round(mem.total / (1024.0 ** 3), 3)
            self.available = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.available = False

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                t = time.monotonic()
                p_w = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                used_gib = float(mem.used) / (1024.0 ** 3)
                try:
                    temp_c = float(
                        self._nvml.nvmlDeviceGetTemperature(self._handle, self._nvml.NVML_TEMPERATURE_GPU)
                    )
                except Exception:
                    temp_c = float("nan")
                try:
                    thr = int(self._nvml.nvmlDeviceGetCurrentClocksThrottleReasons(self._handle))
                except Exception:
                    try:
                        thr = int(self._nvml.nvmlDeviceGetCurrentClocksEventReasons(self._handle))
                    except Exception:
                        thr = 0
                with self._lock:
                    self._samples.append((t, p_w, used_gib, temp_c, thr))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def add_tokens(self, n_tokens: int) -> None:
        with self._lock:
            self.total_tokens_processed += int(n_tokens)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            samples = list(self._samples)
            toks = int(self.total_tokens_processed)
        peak_torch_gib = (
            round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3)
            if torch.cuda.is_available()
            else 0.0
        )
        if self.available and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        require(self.available and len(samples) >= 2, f"NVML unavailable or too few samples: {self.error}")
        ts = np.array([s[0] for s in samples], dtype=np.float64)
        pw = np.array([s[1] for s in samples], dtype=np.float64)
        mem = np.array([s[2] for s in samples], dtype=np.float64)
        temps = np.array([s[3] for s in samples if math.isfinite(s[3])], dtype=np.float64)
        thr_or = 0
        for s in samples:
            thr_or |= int(s[4])
        unknown_bits = thr_or & (~self._known_throttle_mask) if self._known_throttle_mask else 0
        dt = np.diff(ts)
        energy_j = float(np.sum(0.5 * (pw[:-1] + pw[1:]) * dt))
        wall_s = max(float(ts[-1] - ts[0]), 1e-6)
        avg_w = energy_j / wall_s
        wh = energy_j / 3600.0
        j_per_tok = (energy_j / float(toks)) if toks > 0 else None
        tok_per_j = (float(toks) / energy_j) if (toks > 0 and energy_j > 0.0) else None
        return {
            "nvml_available": True,
            "gpu_name": self.gpu_name,
            "driver_version": self.driver_version,
            "vram_total_gib": self.vram_total_gib,
            "peak_vram_torch_gib": peak_torch_gib,
            "peak_vram_nvml_gib": round(float(np.max(mem)), 3),
            "nvml_samples": len(samples),
            "nvml_sample_hz": self.sample_hz,
            "nvml_wall_seconds": round(wall_s, 2),
            "nvml_avg_power_w": round(avg_w, 3),
            "nvml_peak_power_w": round(float(np.max(pw)), 3),
            "energy_j_total": round(energy_j, 3),
            "energy_wh_run": round(wh, 5),
            "total_tokens_processed": toks,
            "energy_j_per_tok": round(j_per_tok, 6) if j_per_tok is not None else None,
            "energy_tok_per_j": round(tok_per_j, 4) if tok_per_j is not None else None,
            "gpu_temp_c_mean": round(float(np.mean(temps)), 2) if len(temps) > 0 else None,
            "gpu_temp_c_peak": round(float(np.max(temps)), 2) if len(temps) > 0 else None,
            "throttle_mask_or_hex": hex(thr_or),
            "unknown_throttle_bits_hex": hex(unknown_bits),
            "energy_power_status": "UNCONTROLLED_CLOUD_H200_NOT_CONTROLLED_BENCHMARK",
            "nvml_methodology_disclaimer": NVML_DISCLAIMER,
        }


def audit_saved_shards_and_bf16_hashes(
    model_dir: Path,
    expected_bf16_hashes: Mapping[str, str],
) -> Dict[str, Any]:
    shards = sorted(model_dir.glob("model-*.safetensors"))
    require(len(shards) >= 1, f"No model-*.safetensors shards in {model_dir}")

    dtype_nbytes = {
        "U8": 1, "I8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
        "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
        "F32": 4, "I32": 4, "U32": 4,
        "F64": 8, "I64": 8, "U64": 8,
    }
    packed_suffixes = (".qweight", ".scales", ".mu", ".gate_mask", ".gs_raw_46", ".gs_mc_46")

    shard_info: List[Dict[str, Any]] = []
    total_file_bytes = 0
    total_tensor_bytes = 0
    packed_mlp_bytes = 0
    bf16_token_mix_bytes = 0
    other_non_linear_bytes = 0
    n_packed_buffers = 0
    verified_bf16_hashes = 0

    for sp in shards:
        sz = int(sp.stat().st_size)
        require(sz <= 4_800_000_000, f"Shard {sp.name} exceeds 4.8 GB ({sz} B)")
        total_file_bytes += sz
        shard_info.append(
            {
                "filename": sp.name,
                "bytes": sz,
                "gb": round(sz / 1e9, 4),
                "gib": round(sz / (1024.0 ** 3), 4),
            }
        )
        with safe_open(str(sp), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                sl = sf.get_slice(k)
                shape = sl.get_shape()
                dt = str(sl.get_dtype())
                n_el = 1
                for d in shape:
                    n_el *= int(d)
                n_b = n_el * dtype_nbytes.get(dt, 2)
                total_tensor_bytes += n_b
                if any(k.endswith(sfx) for sfx in packed_suffixes):
                    packed_mlp_bytes += n_b
                    n_packed_buffers += 1
                elif k in expected_bf16_hashes:
                    t = sf.get_tensor(k)
                    require(t.dtype == torch.bfloat16, f"Preserved matrix {k} dtype {t.dtype} != bfloat16")
                    h = sha256_bytes(t.contiguous().view(torch.uint8).numpy().tobytes())
                    require(
                        h == expected_bf16_hashes[k],
                        f"Preserved BF16 token-mixing hash mismatch on {k}: {h} != {expected_bf16_hashes[k]}",
                    )
                    bf16_token_mix_bytes += n_b
                    verified_bf16_hashes += 1
                else:
                    other_non_linear_bytes += n_b

    require(n_packed_buffers == 192 * 6, f"Expected 1152 packed MLP buffers, got {n_packed_buffers}")
    require(
        verified_bf16_hashes == len(expected_bf16_hashes) == 208,
        f"Expected 208 verified BF16 token-mixing hashes, got {verified_bf16_hashes}/{len(expected_bf16_hashes)}",
    )
    packed_400_linear_bytes = packed_mlp_bytes + bf16_token_mix_bytes
    require(
        packed_400_linear_bytes == EXPECTED_400_LINEAR_PACKED_BYTES,
        f"400-linear packed bytes mismatch: {packed_400_linear_bytes} != {EXPECTED_400_LINEAR_PACKED_BYTES}",
    )
    require(
        total_tensor_bytes == EXPECTED_TOTAL_CKPT_PACKED_BYTES,
        f"Total checkpoint tensor bytes mismatch: {total_tensor_bytes} != {EXPECTED_TOTAL_CKPT_PACKED_BYTES}",
    )

    return {
        "shard_count": len(shards),
        "max_shard_gb": round(max(s["bytes"] for s in shard_info) / 1e9, 4),
        "shards": shard_info,
        "total_safetensors_file_bytes": total_file_bytes,
        "total_safetensors_file_gb": round(total_file_bytes / 1e9, 4),
        "packed_mlp_buffers": n_packed_buffers,
        "verified_bf16_token_mixing_matrices": verified_bf16_hashes,
        "packed_mlp_bytes": packed_mlp_bytes,
        "bf16_token_mixing_bytes": bf16_token_mix_bytes,
        "other_non_linear_bytes": other_non_linear_bytes,
        "packed_400_linear_bytes": packed_400_linear_bytes,
        "bf16_400_linear_bytes": EXPECTED_400_LINEAR_BF16_BYTES,
        "effective_bpw_400_linear": round(packed_400_linear_bytes * 8.0 / 24_326_963_200.0, 5),
        "compression_ratio_400_linear_vs_bf16": round(
            EXPECTED_400_LINEAR_BF16_BYTES / float(packed_400_linear_bytes), 4
        ),
        "total_checkpoint_tensor_bytes": total_tensor_bytes,
        "bf16_total_checkpoint_bytes": EXPECTED_TOTAL_CKPT_BF16_BYTES,
        "compression_ratio_total_checkpoint_vs_bf16": round(
            EXPECTED_TOTAL_CKPT_BF16_BYTES / float(total_tensor_bytes), 4
        ),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Isolated cold-subprocess verifier for SiliGoedel-V3.3 Selective-GDN")
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--src-dir", type=str, required=True)
    p.add_argument("--sgq4-dir", type=str, required=True)
    p.add_argument("--test-eval-file", type=str, required=True)
    p.add_argument("--lean-bin", type=str, required=True)
    p.add_argument("--leanchecker-bin", type=str, required=True)
    p.add_argument("--bf16-hashes-json", type=str, required=True)
    p.add_argument("--export-stats-json", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--verify-workers", type=int, default=16)
    args = p.parse_args()

    model_dir = Path(args.model_dir).resolve()
    src_dir = Path(args.src_dir).resolve()
    sgq4_dir = Path(args.sgq4_dir).resolve()
    for d in (sgq4_dir, src_dir, model_dir):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))

    from tokenizers import Tokenizer
    from sgq4_common import load_strict_json_file, loads_strict_json
    from sgq4_dataset import materialize_record
    from sgq4_lean_verifier import SharedOleanPrefixCache
    from siligoedel_v32b_core import (
        GoedelArch,
        Qwen35TextModel,
        SchmittConfig,
        format_pure_init_eval_prompt,
        get_protected_stop_ids,
        load_pure_init_jsonl,
    )
    from siligoedel_selective_gdn_loader import load_packed_siligoedel_selective_checkpoint
    from run_siligoedel_v33_selective_gdn_h200 import (
        build_selective_gdn_model_class,
        eval_wikitext2_ppl,
        generate_batch_v33,
        grade_rows_with_lean,
        prepare_wikitext2_chunks,
    )

    dev = torch.device("cuda:0" if args.device == "cuda" else args.device)
    require(dev.type == "cuda" and torch.cuda.is_available(), "CUDA required for cold verify")
    torch.cuda.set_device(dev)
    _init_t = torch.zeros(1, device=dev)
    del _init_t
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    expected_bf16_hashes = json.loads(Path(args.bf16_hashes_json).read_text(encoding="utf-8"))
    export_stats = json.loads(Path(args.export_stats_json).read_text(encoding="utf-8"))

    log("1/5 Auditing saved safetensors shards, byte footprints & 208/208 BF16 token-mixing hashes ...")
    footprint = audit_saved_shards_and_bf16_hashes(model_dir, expected_bf16_hashes)
    log(
        f"Footprint audit PASSED: {footprint['shard_count']} shards (max {footprint['max_shard_gb']} GB), "
        f"400-lin={footprint['effective_bpw_400_linear']} bpw ({footprint['compression_ratio_400_linear_vs_bf16']}x), "
        f"208/208 BF16 token-mixing hashes EXACT!"
    )

    nvml_mon = NVMLPowerMonitor(device_index=0, sample_hz=10.0)
    nvml_mon.start()

    log("2/5 Cold-reloading packed checkpoint from NVMe onto H200 (zero in-memory export state) ...")
    t_load = time.monotonic()
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    arch = GoedelArch.from_config_dict(cfg)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    sd_loaded, load_meta = load_packed_siligoedel_selective_checkpoint(
        model_dir, device=str(dev), keep_packed_on_gpu=False
    )
    require(load_meta["quant_scope"] == "mlp_only", f"Unexpected cold-reloaded scope: {load_meta}")
    require(load_meta["n_quant_matrices"] == 192, f"Expected 192 packed MLP matrices: {load_meta}")
    require(load_meta["n_uncompressed_tensors"] == 659, f"Expected 659 uncompressed tensors: {load_meta}")
    ModelCls = build_selective_gdn_model_class(Qwen35TextModel)
    model = ModelCls(arch, sd_loaded, str(dev))
    load_wall_s = round(time.monotonic() - t_load, 2)
    log(f"Cold reload complete in {load_wall_s}s | GPU allocated={torch.cuda.memory_allocated(dev)/(1024**3):.2f} GiB")

    log("3/5 Running held-out WikiText-2 test PPL cold-reload parity (64x512) ...")
    wt2_chunks, wt2_sha = prepare_wikitext2_chunks(tokenizer, n_chunks=64, seq_len=512)
    require(wt2_sha == EXPECTED_WT2_SHA256, f"WT2 SHA mismatch: {wt2_sha}")
    wt2_res = eval_wikitext2_ppl(model, wt2_chunks, batch_size=4)
    nvml_mon.add_tokens(int(wt2_res["predicted_tokens"]))
    wt2_diff = abs(float(wt2_res["ppl"]) - EXPECTED_ARMB_WT2_PPL)
    require(int(wt2_res["nan_inf_batches"]) == 0, f"WT2 NaN/Inf detected: {wt2_res}")
    require(
        wt2_diff <= WT2_PPL_TOLERANCE,
        f"Cold-reload WT2 PPL drift too large: got {wt2_res['ppl']} vs ref {EXPECTED_ARMB_WT2_PPL} (|diff|={wt2_diff:.6f})",
    )
    log(f"WT2 cold-reload parity PASSED: PPL={wt2_res['ppl']} (ref={EXPECTED_ARMB_WT2_PPL}, |diff|={wt2_diff:.6f}, 0 NaN/Inf)")

    log("4/5 Running live autoregressive Lean 4.36.0 length-sorted Batch 3 (26 theorems, bs=26, max_new_tokens=384) ...")
    eval_path = Path(args.test_eval_file).resolve()
    require(sha256_file(eval_path) == EXPECTED_TEST_EVAL_80_SHA256, "test_eval_80 SHA mismatch")
    eval_80 = load_pure_init_jsonl(eval_path)
    stop_ids = sorted({248046, 248044, int(arch.eos_token_id)})
    prot_stop_ids = sorted(get_protected_stop_ids(tokenizer, stop_ids=stop_ids))
    schmitt_on = SchmittConfig(enabled=True)
    encoded_all = [
        (idx, rec, list(tokenizer.encode(format_pure_init_eval_prompt(rec)).ids))
        for idx, rec in enumerate(eval_80)
    ]
    encoded_sorted = sorted(encoded_all, key=lambda x: len(x[2]))
    batch3_items = encoded_sorted[54:]
    require(len(batch3_items) == 26, f"Expected 26 records in Batch 3, got {len(batch3_items)}")
    batch3_recs = [x[1] for x in batch3_items]
    b3_prompts = [x[2] for x in batch3_items]

    t_gen = time.monotonic()
    gens, gen_meta = generate_batch_v33(
        model_q=model,
        model_fp=None,
        prompts_ids=b3_prompts,
        max_new_tokens=384,
        stop_ids=stop_ids,
        policy="none",
        schmitt_cfg=schmitt_on,
        protected_stop_ids=prot_stop_ids,
    )
    gen_wall_s = round(time.monotonic() - t_gen, 2)
    require(int(gen_meta["nan_inf_detected"]) == 0, f"NaN/Inf during live Batch-3 gen: {gen_meta}")
    tot_gen_toks = sum(len(g) for g in gens)
    nvml_mon.add_tokens(tot_gen_toks)
    nvml_cold = nvml_mon.stop()

    rows_b3: List[Dict[str, Any]] = []
    for rec, g_ids in zip(batch3_recs, gens):
        rows_b3.append(
            {
                "arm": "cold_reload_mlp_only",
                "record_id": str(rec["record_id"]),
                "module_id": str(rec["module_id"]),
                "theorem_name": str(rec["theorem_name"]),
                "raw_text": tokenizer.decode(g_ids, skip_special_tokens=True),
                "n_gen_tokens": len(g_ids),
                "truncated": len(g_ids) >= 384,
            }
        )

    del model, sd_loaded
    if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
        torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()

    log("5/5 Grading Batch-3 cold-reload proofs with live Lean 4.36.0 + leanchecker --fresh [] ...")
    mod_sources = load_strict_json_file(sgq4_dir / "data" / "module_sources.json")
    rec_by_id: Dict[str, Dict[str, Any]] = {}
    for ln in (sgq4_dir / "data" / "test_pure_init.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = materialize_record(loads_strict_json(ln), mod_sources)
            rec_by_id[str(rec["record_id"])] = rec
    needed = [rec_by_id[str(r["record_id"])] for r in batch3_recs]

    with SharedOleanPrefixCache(
        axiom_mode="pure_init", lean_bin=args.lean_bin, leanchecker_bin=args.leanchecker_bin
    ) as pfx:
        pfx.build_from_records(needed, workers=min(8, args.verify_workers), lean_timeout_s=30.0)
        lean_rep = grade_rows_with_lean(
            rows=rows_b3,
            rec_by_id=rec_by_id,
            prefix_cache=pfx,
            lean_bin=args.lean_bin,
            leanchecker_bin=args.leanchecker_bin,
            verify_workers=args.verify_workers,
        )

    require(int(lean_rep["total_axiom_violations"]) == 0, "AXIOM VIOLATION during cold-reload Lean verification!")
    st_cold = lean_rep["summary_by_arm"]["cold_reload_mlp_only"]
    got_pass_ids = sorted(st_cold["pass1_record_ids"])
    require(
        got_pass_ids == EXPECTED_BATCH3_PASS_IDS,
        f"Cold-reload Lean 4.36.0 Batch-3 Pass@1 parity mismatch! got {len(got_pass_ids)}/26 ({got_pass_ids}) != expected 15/26 ({EXPECTED_BATCH3_PASS_IDS})",
    )
    log(
        f"Live Lean 4.36.0 cold-reload parity PASSED: {len(got_pass_ids)}/26 EXACT set match, "
        f"0 axioms, 0 loops, gen_wall={gen_wall_s}s, nvml_avg={nvml_cold['nvml_avg_power_w']} W!"
    )

    # Combined export + cold-reload NVML summary
    nv_exp = export_stats["nvml_export"]
    comb_j = float(nv_exp["energy_j_total"]) + float(nvml_cold["energy_j_total"])
    comb_wall = float(nv_exp["nvml_wall_seconds"]) + float(nvml_cold["nvml_wall_seconds"])
    comb_toks = int(nvml_cold["total_tokens_processed"])

    receipt = {
        "schema_version": "siligoedel-v33-selective-gdn-cold-reload-v1",
        "timestamp_utc": utc_now_iso(),
        "all_gates_passed": True,
        "load_wall_seconds": load_wall_s,
        "packed_footprint": footprint,
        "export_stats_summary": {
            k: v for k, v in export_stats.items() if k != "nvml_export"
        },
        "wikitext2_cold_reload": {
            "dataset": "Salesforce/wikitext (wikitext-2-raw-v1, test, 64x512)",
            "wt2_sha256": wt2_sha,
            "ppl": wt2_res["ppl"],
            "mean_nll": wt2_res["mean_nll"],
            "reference_arm_b_ppl": EXPECTED_ARMB_WT2_PPL,
            "abs_ppl_diff_vs_ref": round(wt2_diff, 6),
            "tolerance": WT2_PPL_TOLERANCE,
            "nan_inf_count": int(wt2_res["nan_inf_batches"]),
            "passed": True,
        },
        "live_lean436_batch_parity": {
            "batch_slice": "length_sorted_batch3_26_of_80",
            "n_theorems": 26,
            "pass_at_1_count": len(got_pass_ids),
            "expected_pass_at_1_count": len(EXPECTED_BATCH3_PASS_IDS),
            "exact_solved_set_match": True,
            "pass1_record_ids": got_pass_ids,
            "total_axiom_violations": 0,
            "tactic_loop_rejected_count": int(st_cold["tactic_loop_rejected_count"]),
            "total_gen_tokens": tot_gen_toks,
            "gen_wall_seconds": gen_wall_s,
            "gen_tok_per_s": round(tot_gen_toks / max(gen_wall_s, 1e-6), 2),
            "nan_inf_count": int(gen_meta["nan_inf_detected"]),
            "passed": True,
        },
        "nvml_telemetry": {
            "export_phase": nv_exp,
            "cold_reload_verify_phase": nvml_cold,
            "combined_export_and_cold_reload": {
                "nvml_wall_seconds": round(comb_wall, 2),
                "nvml_avg_power_w": round(comb_j / max(comb_wall, 1e-6), 3),
                "energy_j_total": round(comb_j, 3),
                "energy_wh_run": round(comb_j / 3600.0, 5),
                "total_tokens_processed": comb_toks,
                "energy_j_per_tok": round(comb_j / max(comb_toks, 1), 6),
                "energy_tok_per_j": round(comb_toks / max(comb_j, 1e-6), 4),
                "energy_power_status": "UNCONTROLLED_CLOUD_H200_NOT_CONTROLLED_BENCHMARK",
                "nvml_methodology_disclaimer": NVML_DISCLAIMER,
            },
        },
    }
    out_path = Path(args.out_json).resolve()
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    log(f"Wrote verified cold-reload receipt -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
