#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run exact Stage-1A long-context 1K-8K NIAH + AR flip + reasoning/code suite on Stage-1B."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stage1b_inputs import CORPORA, STAGE1A_DIR

E2E_DIR = Path(os.environ.get("DORY2_E2E_DIR", HERE.parent / "dory2_4b_e2e_crystalspec")).resolve()
KERNELS_DIR = Path(os.environ.get("DORY2_KERNELS_DIR", HERE.parent / "dory2_sm86_e2e")).resolve()
for source_dir in (STAGE1A_DIR, KERNELS_DIR, E2E_DIR):
    sys.path.insert(0, str(source_dir))

import dory2_longctx_diag as lc
from dory2_crystalspec_engine import Dory2CrystalSpecEngine
from dory2_mixed_backend import ENERGY_DISCLAIMER, NvmlMonitor, require


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-generated-code", action="store_true", help="Execute generated Python for the reasoning and code diagnostic")
    args = ap.parse_args()

    if os.environ.get("WEIGHTS") == "0":
        ap.error("GPU diagnostics are unavailable with WEIGHTS=0")
    require(torch.cuda.is_available(), "CUDA required")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _t = torch.empty((1,), device=dev)
    del _t
    torch.cuda.reset_peak_memory_stats(dev)

    nvml = NvmlMonitor(0)
    e0, t0 = nvml.total_energy_j(), time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.ckpt_dir), local_files_only=True, trust_remote_code=True)
    corpora = json.loads(CORPORA.read_text(encoding="utf-8"))
    engine = Dory2CrystalSpecEngine(args.ckpt_dir, dev, dtype=torch.bfloat16)

    res_4a = lc.run_longctx_ppl_and_ar_drift(engine, tok, corpora)
    res_4b = lc.run_niah_diagnostic(engine, tok, corpora)
    res_4c = lc.run_reasoning_and_code_diagnostic(engine, tok) if args.allow_generated_code else None

    peak_alloc = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
    engine.close()
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    end_alloc = int(torch.cuda.memory_allocated(dev))
    end_smi = nvml.used_vram_mib()
    e1 = nvml.total_energy_j()
    wall = time.perf_counter() - t0
    nvml.close()
    require(end_alloc == 0, f"GPU leak on teardown: {end_alloc} B")

    out = {
        "schema": "dory2.stage1b.longctx_diag.v1",
        "checkpoint": args.ckpt_dir.name,
        "gpu_name": torch.cuda.get_device_name(dev),
        "peak_allocated_mib": round(peak_alloc, 2),
        "end_allocated_bytes": end_alloc,
        "end_nvidia_smi_mib": round(end_smi, 1) if end_smi is not None else None,
        "wall_seconds": round(wall, 2),
        "energy_wh_run": round((e1 - e0) / 3600.0, 5) if (e0 is not None and e1 is not None) else None,
        "energy_disclaimer": ENERGY_DISCLAIMER,
        "diag_4a_longctx_ppl_and_ar": res_4a,
        "diag_4b_niah": res_4b,
        "diag_4c_reasoning_code": res_4c,
    }
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[Stage-1B LongCtx] DONE wall={wall:.1f}s peak={peak_alloc:.1f} MiB end_alloc={end_alloc} B smi={end_smi} MiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
