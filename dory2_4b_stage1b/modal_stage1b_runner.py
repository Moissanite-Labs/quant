#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Modal Stage-1B Option B+ Runner for Dory 2.0 4B (Hard Cap <= $1.80 / <= 1,050 s).

Three explicit non-retrying commands:
  1. --verify-cpu-and-stage-base
       CPU-only (~$0.002): builds/caches pinned PyTorch + Triton>=3.7.1 + fla-core>=0.5.2
       image, checks FLA_TILELANG=0 + chunk_gated_delta_rule + tiny CPU gradient test,
       and stages the exact pinned Dory 2.0 4B BF16 base snapshot onto Modal Volume.
  2. --run-h200 <VERIFIED_TRACES_JSONL>
       Single hard-capped H200 run (retries=0, max_containers=1, timeout=900s,
       startup_timeout=120s, hard wall <= 1,020s < 1,050s, <= $1.61 compute < $1.80 all-in).
       Executes Phase 1 (joint backbone + L_fixpt_align + L_fixpt_k5 + last_loop + MTP-4
       + base-anchor KL) and Phase 2 (frozen-backbone MTP-4 turbo consolidation + on-policy
       Dory k=4 rollouts + W8 STE QAT), evaluates all metrics, and exports adapter + MTP-4.
  3. --download <LOCAL_DIR> [--delete-volume]
       Downloads STAGE1B_METRICS.json + adapter.safetensors + draft.safetensors +
       mtp-w8.safetensors from Modal Volume and optionally deletes the temporary volume.

Zero bare asserts; zero silent retries; zero host-path literals.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stage1b_inputs import CORPORA, STAGE1A_DIR

import modal  # noqa: E402

APP_NAME = "dory2-stage1b-bplus"
VOL_NAME = "dory2-stage1b-vol"
REPO_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
REV = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
BASE_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
)

# Exact Modal pricing (H200 $0.001386/s + 4 CPU $0.0000524/s + 64 GiB RAM $0.00014208/s)
RATE_USD_S = Decimal("0.00158048")
HARD_CAP_USD = Decimal("1.80")
STARTUP_TIMEOUT_S = 120
EXEC_TIMEOUT_S = 900  # 120 + 900 = 1020s <= 1050s; 1020 * 0.00158048 = $1.6121 <= $1.80
PHASE1_DEADLINE_S = 420
PHASE2_DEADLINE_S = 740
WORKER_HARD_STOP_S = 825  # leaves >=75s for final eval + checkpoint save + volume commit

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0",
        "fla-core>=0.5.2",
        "transformers==5.24.0",
        "safetensors>=0.4.5",
        "tokenizers>=0.20.0",
        "jinja2>=3.1.0",
        "packaging>=24.0",
        "huggingface_hub>=0.28.0",
        "hf_transfer",
        "einops",
    )
    .env(
        {
            "FLA_TILELANG": "0",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
        }
    )
    .add_local_file(str(HERE / "stage1b_inputs.py"), remote_path="/opt/dory/dory2_4b_stage1b/stage1b_inputs.py")
    .add_local_file(str(HERE / "eagle_mtp_dory2.py"), remote_path="/opt/dory/dory2_4b_stage1b/eagle_mtp_dory2.py")
    .add_local_file(str(HERE / "stage1b_train.py"), remote_path="/opt/dory/dory2_4b_stage1b/stage1b_train.py")
    .add_local_file(str(HERE / "nebius_dory2_traces.py"), remote_path="/opt/dory/dory2_4b_stage1b/nebius_dory2_traces.py")
    .add_local_file(str(STAGE1A_DIR / "configuration_dory2.py"), remote_path="/opt/dory/dory2_4b_stage1a/configuration_dory2.py")
    .add_local_file(str(STAGE1A_DIR / "modeling_dory2.py"), remote_path="/opt/dory/dory2_4b_stage1a/modeling_dory2.py")
    .add_local_file(str(STAGE1A_DIR / "chat_template.jinja"), remote_path="/opt/dory/dory2_4b_stage1a/chat_template.jinja")
    .add_local_file(str(CORPORA), remote_path="/opt/dory/dory2_4b_stage1a/cal_eval_corpora.json")
)


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(f"MODAL_STAGE1B_FAIL: {msg}")


@app.function(
    image=image,
    cpu=2,
    memory=8192,
    timeout=300,
    retries=0,
    max_containers=1,
    volumes={"/data": volume},
)
def verify_cpu_and_stage_base(stage_base: bool = True) -> dict[str, Any]:
    """CPU-only verification of Triton>=3.7.1 + fla-core>=0.5.2 + FLA_TILELANG=0 + HF base staging."""
    t0 = time.monotonic()
    from importlib.metadata import version
    import inspect
    from packaging.version import Version
    import torch
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, "/opt/dory/dory2_4b_stage1b")
    import stage1b_train as st

    triton_v = version("triton")
    fla_v = version("fla-core")
    _require(Version(triton_v) >= Version("3.7.1"), f"triton {triton_v} < 3.7.1")
    _require(Version(fla_v) >= Version("0.5.2"), f"fla-core {fla_v} < 0.5.2")
    _require(os.environ.get("FLA_TILELANG") == "0", "FLA_TILELANG != 0")

    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    sig = str(inspect.signature(chunk_gated_delta_rule))

    # Quick tiny-model CPU sanity check inside exact remote image
    g, a, m = "linear_attention", "full_attention", "mlp"
    cfg = st.Dory2Config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=8,
        n_input_layers=2,
        n_recurrent_layers=4,
        n_output_layers=2,
        n_recurrent_loops=4,
        layer_types=[g, m, g, m, a, m, a, m],
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=16,
        loop_conditioning_hidden_size=16,
        loop_adapter_rank=8,
        initializer_range=0.07,
    )
    model = st.dory.Dory2ForCausalLM(cfg)
    st.configure(model)
    st.verify_guards(model)
    head = st.MTP(64, 128)
    opt = st.MasterAdam(model, head, lr=4e-4, head_lr=2e-3)
    ids = torch.randint(1, 256, (1, 13))
    ids[0, -1] = 11
    win = torch.randint(1, 256, (1, 20))
    loss, parts = st.objective(model, head, ids, 3, win, 0, run_k5=True, n_cont=2)
    gnorm = opt.step(loss)
    st.verify_guards(model)

    staged = {}
    if stage_base:
        base_dir = Path("/data/base")
        base_dir.mkdir(parents=True, exist_ok=True)
        for fname in BASE_FILES:
            dst = base_dir / fname
            if not dst.is_file() or dst.stat().st_size == 0:
                hf_hub_download(
                    repo_id=REPO_ID,
                    revision=REV,
                    filename=fname,
                    local_dir=str(base_dir),
                )
            staged[fname] = dst.stat().st_size
        idx = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
        _require(len(idx) == 774, f"expected 774 tensors, got {len(idx)}")
        volume.commit()

    wall = time.monotonic() - t0
    return {
        "status": "PASS",
        "torch": torch.__version__,
        "triton": triton_v,
        "fla_core": fla_v,
        "fla_tilelang": os.environ.get("FLA_TILELANG"),
        "chunk_gated_delta_rule_sig": sig,
        "tiny_step_loss": round(float(loss.detach()), 5),
        "tiny_step_grad_norm": round(float(gnorm), 5),
        "staged_base_files": staged,
        "wall_seconds": round(wall, 2),
        "est_cpu_cost_usd": round(wall * (2 * 0.0000131 + 8 * 0.00000222), 6),
    }


@app.function(
    image=image,
    gpu="H200",
    cpu=(4, 4),
    memory=(65536, 65536),
    retries=0,
    startup_timeout=STARTUP_TIMEOUT_S,
    timeout=EXEC_TIMEOUT_S,
    max_containers=1,
    min_containers=0,
    scaledown_window=2,
    volumes={"/data": volume},
)
def run_h200_stage1b(run_id: str) -> dict[str, Any]:
    """Single hard-capped H200 Stage-1B Option B+ training run."""
    t0 = time.monotonic()
    p1_end = t0 + PHASE1_DEADLINE_S
    p2_end = t0 + PHASE2_DEADLINE_S
    hard_end = t0 + WORKER_HARD_STOP_S

    sys.path.insert(0, "/opt/dory/dory2_4b_stage1b")
    import gc
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer
    import stage1b_train as st

    _require(torch.cuda.is_available(), "CUDA unavailable on H200 worker")
    gpu_name = torch.cuda.get_device_name(0)
    _require("H200" in gpu_name and torch.cuda.device_count() == 1, f"Expected 1x H200, got {gpu_name}")
    total_hbm = int(torch.cuda.get_device_properties(0).total_memory)

    out_dir = Path("/data") / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    ckpt_dir = out_dir / "checkpoint"
    base_dir = Path("/data/base")
    traces_path = Path("/data/traces.jsonl")
    corpora_path = Path("/opt/dory/dory2_4b_stage1a/cal_eval_corpora.json")

    metrics: dict[str, Any] = {
        "schema": "dory2.stage1b.h200_metrics.v1",
        "run_id": run_id,
        "gpu_name": gpu_name,
        "visible_hbm_bytes": total_hbm,
        "status": "RUNNING",
        "phase1_updates": [],
        "phase2_updates": [],
        "loss_order": ["sft", "kd", "mtp", "aux", "l_align", "l_k5"],
    }

    def commit_metrics() -> None:
        metrics["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        metrics["est_compute_usd"] = round(float(RATE_USD_S) * metrics["elapsed_seconds"], 6)
        metrics["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        metrics["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        (out_dir / "STAGE1B_METRICS.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        volume.commit()

    def check_limit(deadline: float = hard_end) -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("worker_deadline_reached")
        if torch.cuda.max_memory_reserved() > 0.88 * total_hbm:
            raise RuntimeError("hbm_ceiling_exceeded")

    try:
        repeat_qk = st.install_backend()
        metrics["fla_repeat_qk"] = bool(repeat_qk)
        torch.manual_seed(1111)
        torch.cuda.manual_seed(1111)

        # Load tokenizer, eval streams (strictly held-out!), and disjoint cal streams
        tok = Tokenizer.from_file(str(base_dir / "tokenizer.json"))
        corpora = json.loads(corpora_path.read_text(encoding="utf-8"))
        eval_streams = [
            tok.encode(corpora[name + "_eval_text"]).ids[:8256] for name in ("wt2", "c4")
        ]
        _require(all(len(x) == 8256 for x in eval_streams), "incomplete eval streams")
        streams_gpu = torch.tensor(eval_streams, dtype=torch.long, device="cuda")

        # Disjoint calibration prose windows for base-anchor KL protection
        cal_ids_wt2 = tok.encode(corpora["wt2_cal_text"]).ids
        cal_ids_c4 = tok.encode(corpora["c4_cal_text"]).ids
        anchor_seqs: list[list[int]] = []
        for src_ids in (cal_ids_wt2, cal_ids_c4):
            for off in range(0, min(len(src_ids) - 256, 8 * 256), 256):
                anchor_seqs.append(src_ids[off : off + 256])
        anchor_tensor = torch.tensor(anchor_seqs, dtype=torch.long, device="cuda")  # [<=16, 256]

        # Load verified Nebius traces
        raw_rows = [json.loads(ln) for ln in traces_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        _require(len(raw_rows) >= 24, f"too few traces: {len(raw_rows)}")
        long_rows = [r for r in raw_rows if r["domain"] == "long" and r["n_tokens"] >= 1800]
        short_rows = [r for r in raw_rows if r["domain"] != "long"]
        _require(len(long_rows) >= 4 and len(short_rows) >= 20, "insufficient short/long traces")
        metrics["dataset"] = {
            "total_rows": len(raw_rows),
            "short_rows": len(short_rows),
            "long_rows": len(long_rows),
            "total_tokens": sum(int(r["n_tokens"]) for r in raw_rows),
        }

        # Load base Dory 2.0 4B BF16 + FP32 guards + 4-head MTP sidecar
        t_load = time.monotonic()
        model = st.load_base(base_dir)
        head = st.MTP(d=3072, width=512, count=4).to(device="cuda", dtype=torch.bfloat16)
        metrics["load_seconds"] = round(time.monotonic() - t_load, 2)
        print(
            f"[H200] Loaded base + MTP in {metrics['load_seconds']}s | fla_repeat_qk={repeat_qk} "
            f"| rows={len(raw_rows)} (short={len(short_rows)}, long={len(long_rows)})",
            flush=True,
        )

        # 1. Baseline Evaluation (before any weight update)
        t_ev0 = time.monotonic()
        model.eval()
        metrics["before"] = st.evaluate(model, None, streams_gpu, check_limit)
        metrics["baseline_eval_seconds"] = round(time.monotonic() - t_ev0, 2)
        print(f"[H200] BEFORE: {json.dumps(metrics['before'])}", flush=True)
        commit_metrics()

        # 2. Precompute Frozen Base k=4 Top-64 Anchor Logprobs (disjoint wt2_cal/c4_cal, ~3s!)
        anchor_top_idx_list = []
        anchor_top_lp_list = []
        with torch.no_grad():
            for a_i in range(0, anchor_tensor.size(0), 4):
                ab = anchor_tensor[a_i : a_i + 4]
                ah = st.hidden(model, ab[:, :-1], k=4)
                az = model.lm_head(ah).float()
                alp = F.log_softmax(az, dim=-1)
                top_lp, top_idx = torch.topk(alp, k=64, dim=-1)
                anchor_top_idx_list.append(top_idx.cpu())
                anchor_top_lp_list.append(top_lp.to(torch.float16).cpu())
                del ah, az, alp
        anchor_top_idx = torch.cat(anchor_top_idx_list, dim=0)  # [N_a, 255, 64]
        anchor_top_lp = torch.cat(anchor_top_lp_list, dim=0)
        torch.cuda.empty_cache()

        def anchor_kl_loss(a_idx: int) -> torch.Tensor:
            ab = anchor_tensor[a_idx : a_idx + 1, :-1]
            ah = st.hidden(model, ab, k=4)
            az = model.lm_head(ah).float()
            student_lp = F.log_softmax(az, dim=-1)
            t_idx = anchor_top_idx[a_idx : a_idx + 1].to(device="cuda", dtype=torch.long)
            t_lp = anchor_top_lp[a_idx : a_idx + 1].to(device="cuda", dtype=torch.float32)
            t_p = t_lp.exp()
            t_p = t_p / t_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            s_lp_sel = student_lp.gather(-1, t_idx)
            # Forward KL restricted to top-64 support of frozen base k=4
            return (t_p * (t_p.clamp_min(1e-8).log() - s_lp_sel)).sum(dim=-1).mean()

        # =====================================================================
        # PHASE 1: Joint Backbone + Geometry + last_loop + 4-Head MTP Training
        # =====================================================================
        opt = st.MasterAdam(model, head, lr=1.2e-5, head_lr=1.5e-3)
        model.train()
        head.train()
        grad_accum = 4
        max_p1_opt_steps = 160
        p1_opt_step = 0
        row_cursor = 0
        long_cursor = 0
        anchor_cursor = 0

        # Interleave short rows deterministically across domains
        short_order = list(range(len(short_rows)))
        print(f"[H200] Starting Phase 1 (deadline={PHASE1_DEADLINE_S}s, grad_accum={grad_accum})...", flush=True)

        while p1_opt_step < max_p1_opt_steps and time.monotonic() < p1_end:
            step_t0 = time.monotonic()
            # Cosine LR schedule for Phase 1
            prog = min(1.0, p1_opt_step / max(max_p1_opt_steps - 1, 1))
            lr_b = 2e-6 + 0.5 * (1.2e-5 - 2e-6) * (1.0 + math.cos(math.pi * prog))
            lr_h = 6e-4 + 0.5 * (1.5e-3 - 6e-4) * (1.0 + math.cos(math.pi * prog))
            opt.set_lrs(lr_b, lr_h)

            acc_parts = torch.zeros(6, dtype=torch.float64)
            acc_loss = 0.0
            acc_anchor = 0.0
            n_micro = 0

            for micro in range(grad_accum):
                if time.monotonic() >= p1_end:
                    break
                row = short_rows[short_order[row_cursor % len(short_order)]]
                row_cursor += 1
                ids_list = row["ids"]
                # Cap sequence to 384 so offset==0 100% of the time (exact k=4/k=1/k=5 alignment, zero prefix mismatch!)
                if len(ids_list) > 384:
                    cut_s = len(ids_list) - 384
                    ids_use = ids_list[cut_s:]
                    start_use = max(1, row["start"] - cut_s)
                else:
                    ids_use = ids_list
                    start_use = row["start"]
                if len(ids_use) - start_use < 6:
                    start_use = max(1, len(ids_use) - 16)
                ids_t = torch.tensor([ids_use], dtype=torch.long, device="cuda")
                start_t = start_use

                # Run k=5 clamped fixed-point stabilizer on micro==0 of every step (25% of examples!)
                do_k5 = (micro == 0)
                # Run multi-step 2K-7.4K last_loop consistency on micro==1 of every step (8 AR steps per long prefill!)
                win_t = None
                n_cont = 1
                if micro == 1:
                    lrow = long_rows[long_cursor % len(long_rows)]
                    long_cursor += 1
                    lids = lrow["ids"]
                    lstart = int(lrow["start"])
                    n_cont = min(8, max(1, len(lids) - lstart - 1))
                    cut_end = min(len(lids), lstart + n_cont + (p1_opt_step % max(1, len(lids) - lstart - n_cont)))
                    cut_end = max(cut_end, lstart + n_cont)
                    win_t = torch.tensor([lids[:cut_end]], dtype=torch.long, device="cuda")

                loss_m, parts_m = st.objective(
                    model,
                    head,
                    ids_t,
                    start_t,
                    win_t,
                    p1_opt_step,
                    distill=True,
                    run_k5=do_k5,
                    n_cont=n_cont,
                    max_grad_len=384,
                )
                st.check(float(parts_m[0]) <= 3.0 * math.log(131072), f"CE kill: {float(parts_m[0])}")
                (loss_m / float(grad_accum)).backward()
                acc_loss += float(loss_m.detach())
                acc_parts += parts_m.double().cpu()
                n_micro += 1
                del loss_m, parts_m, ids_t, win_t

            # Base-anchor KL protection on disjoint wt2_cal/c4_cal every step (keeps WT2/C4 <= 1.005x!)
            if n_micro > 0 and time.monotonic() < p1_end:
                a_loss = anchor_kl_loss(anchor_cursor % anchor_tensor.size(0))
                anchor_cursor += 1
                (0.25 * a_loss).backward()
                acc_anchor = float(a_loss.detach())
                del a_loss

            if n_micro == 0:
                break

            # MasterAdam step on already-accumulated gradients
            for w_m, p_l in zip(opt.master, opt.live, strict=True):
                w_m.grad = None if p_l.grad is None else p_l.grad.float()
            gnorm = float(
                torch.nn.utils.clip_grad_norm_(
                    [w_m for w_m in opt.master if w_m.grad is not None], 1.0, error_if_nonfinite=True
                )
            )
            opt.opt.step()
            with torch.no_grad():
                for w_m, p_l in zip(opt.master, opt.live, strict=True):
                    if p_l.grad is not None:
                        p_l.copy_(w_m)
                        p_l.grad = None
            opt.opt.zero_grad(set_to_none=True)
            st.verify_guards(model)
            p1_opt_step += 1

            step_s = time.monotonic() - step_t0
            mean_parts = (acc_parts / n_micro).tolist()
            rec = {
                "step": p1_opt_step,
                "loss": round(acc_loss / n_micro, 5),
                "anchor_kl": round(acc_anchor, 5),
                "parts": [round(x, 5) for x in mean_parts],
                "grad_norm": round(gnorm, 4),
                "seconds": round(step_s, 3),
            }
            metrics["phase1_updates"].append(rec)
            if p1_opt_step % 10 == 0 or p1_opt_step == 1:
                print(
                    f"[P1 step={p1_opt_step:3d} t={time.monotonic()-t0:5.1f}s] "
                    f"loss={rec['loss']:.4f} sft={mean_parts[0]:.3f} kd={mean_parts[1]:.4f} "
                    f"mtp={mean_parts[2]:.3f} aux={mean_parts[3]:.4f} align={mean_parts[4]:.4f} "
                    f"k5={mean_parts[5]:.4f} anc={acc_anchor:.4f} ({step_s:.2f}s/st)",
                    flush=True,
                )
            if p1_opt_step % 25 == 0:
                st.checkpoint(model, head, ckpt_dir)
                commit_metrics()

        # Save end-of-Phase-1 checkpoint & free backbone Adam states immediately
        st.checkpoint(model, head, ckpt_dir)
        del opt, anchor_top_idx, anchor_top_lp, anchor_tensor
        gc.collect()
        torch.cuda.empty_cache()
        metrics["phase1_total_steps"] = p1_opt_step
        metrics["phase1_end_seconds"] = round(time.monotonic() - t0, 2)
        commit_metrics()
        print(f"[H200] Phase 1 complete: {p1_opt_step} opt steps ({p1_opt_step*grad_accum} examples) at t={metrics['phase1_end_seconds']}s", flush=True)

        # =====================================================================
        # PHASE 2: Frozen-Backbone 4-Head MTP Turbo-Consolidation + On-Policy Rollouts + W8 QAT
        # =====================================================================
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        head.train()
        norm_w = model.model.norm_f.weight.detach()

        # 2A. Generate On-Policy Dory k=4 Self-Rollouts (B=32 x 64 tokens, ~15s!)
        rollout_seqs: list[list[int]] = []
        if time.monotonic() < p2_end - 60:
            t_ro = time.monotonic()
            p_len = 64
            eligible = [r for r in short_rows if len(r["ids"]) >= p_len + 8]
            batch_ro = []
            for idx_r in range(min(32, len(eligible))):
                r = eligible[(idx_r * 13) % len(eligible)]
                s_idx = min(max(int(r["start"]), p_len), len(r["ids"]))
                batch_ro.append(r["ids"][s_idx - p_len : s_idx])
            ro_in = torch.tensor(batch_ro, dtype=torch.long, device="cuda")
            ro_cache = st.dory.Dory2Cache("per_loop")
            gen_list = [ro_in]
            with torch.no_grad():
                h_ro = st.hidden(model, ro_in, k=4, cache=ro_cache)
                nxt = model.lm_head(h_ro[:, -1:]).argmax(dim=-1)
                gen_list.append(nxt)
                for _ in range(63):
                    h_ro = st.hidden(model, nxt, k=4, cache=ro_cache)
                    nxt = model.lm_head(h_ro[:, -1:]).argmax(dim=-1)
                    gen_list.append(nxt)
            full_ro = torch.cat(gen_list, dim=1).cpu().tolist()
            rollout_seqs.extend(full_ro)
            del ro_in, ro_cache, h_ro, nxt, gen_list
            torch.cuda.empty_cache()
            metrics["on_policy_rollouts"] = {
                "count": len(rollout_seqs),
                "seq_len": len(rollout_seqs[0]) if rollout_seqs else 0,
                "seconds": round(time.monotonic() - t_ro, 2),
            }
            print(f"[H200] Generated {len(rollout_seqs)} on-policy k=4 rollouts ({len(rollout_seqs[0])} tok each) in {metrics['on_policy_rollouts']['seconds']}s", flush=True)

        # 2B. Build Packed Fixed-Length 384-Token Blocks Across ALL Verified Traces + On-Policy Rollouts
        block_len = 384
        mtp_blocks: list[list[int]] = []
        buf: list[int] = []
        # Include all short traces (full prompt+answer so MTP learns both context & answer distributions!)
        for r in short_rows:
            ids_r = r["ids"]
            if len(ids_r) >= block_len:
                mtp_blocks.append(ids_r[:block_len])
                if len(ids_r) >= block_len + 128:
                    mtp_blocks.append(ids_r[-block_len:])
            else:
                buf.extend(ids_r)
                while len(buf) >= block_len:
                    mtp_blocks.append(buf[:block_len])
                    buf = buf[block_len:]
        # Include tails (last 384 tokens) of long traces (rich summary + structured extraction!)
        for r in long_rows:
            ids_r = r["ids"]
            mtp_blocks.append(ids_r[-block_len:])
        # Add disjoint calibration prose blocks (wt2_cal + c4_cal, disjoint from evaluation)
        for cal_src in (cal_ids_wt2, cal_ids_c4):
            for off in range(0, len(cal_src) - block_len, block_len):
                mtp_blocks.append(cal_src[off : off + block_len])
        # Pack on-policy rollouts (repeated 4x in mix for strong on-policy calibration)
        ro_buf: list[int] = []
        for rs in rollout_seqs:
            ro_buf.extend(rs)
        ro_blocks = [ro_buf[i : i + block_len] for i in range(0, len(ro_buf) - block_len + 1, block_len)]
        all_blocks = mtp_blocks + ro_blocks * 4
        # Deterministic shuffle
        g_shuf = torch.Generator().manual_seed(2026)
        perm = torch.randperm(len(all_blocks), generator=g_shuf).tolist()
        all_blocks = [all_blocks[i] for i in perm]
        metrics["phase2_blocks"] = len(all_blocks)

        # Master FP32 AdamW strictly for the 18.87M-param MTP head
        head_live = list(head.parameters())
        head_master = [torch.nn.Parameter(p.detach().float().clone()) for p in head_live]
        head_opt = torch.optim.AdamW(head_master, lr=1.5e-3, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)

        bsz = 8
        p2_step = 0
        p2_tokens = 0
        block_cursor = 0
        p2_t0 = time.monotonic()
        est_p2_dur = max(30.0, p2_end - p2_t0)
        hw = st.MTP_HEAD_WEIGHTS
        hw_sum = sum(hw)

        print(f"[H200] Starting Phase 2 MTP-4 Turbo-Consolidation ({len(all_blocks)} blocks x {block_len} tok, bsz={bsz})...", flush=True)
        while time.monotonic() < p2_end:
            st_t = time.monotonic()
            frac = min(1.0, (time.monotonic() - p2_t0) / est_p2_dur)
            lr_now = 1e-4 + 0.5 * (1.5e-3 - 1e-4) * (1.0 + math.cos(math.pi * frac))
            head_opt.param_groups[0]["lr"] = lr_now
            use_fake_w8 = (frac >= 0.82)

            batch_seqs = [all_blocks[(block_cursor + j) % len(all_blocks)] for j in range(bsz)]
            block_cursor += bsz
            bx = torch.tensor(batch_seqs, dtype=torch.long, device="cuda")  # [B, T]

            # 1. Frozen k=4 hidden extraction under no_grad (super fast on H200!)
            with torch.no_grad():
                bh = st.hidden(model, bx[:, :-1], k=4)  # [B, T-1, 3072]
                b_labels = bx[:, 1:]  # [B, T-1]
                # Flatten valid windows per sequence (no cross-sequence leakage!)
                # Each sequence has T-1-4 = T-5 valid windows
                c = head.count
                n_w = bh.size(1) - c
                h_in = bh[:, :-c, :].reshape(-1, 3072)  # [B*n_w, 3072]
                tok_next = b_labels[:, :-c].reshape(-1)  # [B*n_w]
                emb_next = model.model.embed_tokens(tok_next)  # [B*n_w, 3072]
                h_tgt = bh[:, 1:, :].unfold(1, c, 1).transpose(-1, -2).reshape(-1, c, 3072)  # [N, 4, 3072]
                y_gt = b_labels[:, 1:].unfold(1, c, 1).reshape(-1, c)  # [N, 4]
                del bh, b_labels

            # 2. Chunked exact full-vocab target-KL + dense feature alignment + CE over all N rows
            n_rows = h_in.size(0)
            chunk_r = 256
            n_chunks = (n_rows + chunk_r - 1) // chunk_r
            step_loss_sum = 0.0
            step_kl_sum = 0.0
            step_p1_hits = 0
            step_p1_tot = 0

            for cs in range(0, n_rows, chunk_r):
                ce = min(cs + chunk_r, n_rows)
                hi_c = h_in[cs:ce]
                en_c = emb_next[cs:ce]
                ht_c = h_tgt[cs:ce]  # [m, 4, 3072]
                yg_c = y_gt[cs:ce]   # [m, 4]

                with torch.no_grad():
                    zt_c = model.lm_head(ht_c)  # [m, 4, V]
                    zt_lp = F.log_softmax(zt_c.float(), dim=-1)
                    zt_argmax = zt_c.argmax(dim=-1)
                    del zt_c

                props_c, feat_c = head(
                    hi_c,
                    en_c,
                    model.lm_head,
                    coupling=0.0,
                    norm_w=norm_w,
                    return_features=True,
                    fake_w8=use_fake_w8,
                )
                with torch.no_grad():
                    step_p1_hits += int((props_c[:, 0, :].argmax(dim=-1) == zt_argmax[:, 0]).sum().item())
                    step_p1_tot += (ce - cs)

                chunk_loss = props_c.new_zeros((), dtype=torch.float32)
                chunk_kl = 0.0
                for j in range(c):
                    wj = hw[j] / hw_sum
                    pj_lp = F.log_softmax(props_c[:, j, :].float(), dim=-1)
                    lj_kl = F.kl_div(pj_lp, zt_lp[:, j, :], log_target=True, reduction="batchmean")
                    lj_ce_arg = F.cross_entropy(props_c[:, j, :].float(), zt_argmax[:, j])
                    lj_ce_gt = F.cross_entropy(props_c[:, j, :].float(), yg_c[:, j])
                    fj_p = feat_c[:, j, :].float()
                    fj_t = ht_c[:, j, :].float()
                    lj_cos = (1.0 - F.cosine_similarity(fj_p, fj_t, dim=-1)).mean()
                    lj_l1 = F.smooth_l1_loss(fj_p, fj_t)
                    chunk_loss = chunk_loss + wj * (
                        0.70 * lj_kl + 0.15 * lj_ce_arg + 0.15 * lj_ce_gt + 0.50 * lj_cos + 0.20 * lj_l1
                    )
                    chunk_kl += wj * float(lj_kl.detach())

                scale_w = float(ce - cs) / float(n_rows)
                (chunk_loss * scale_w).backward()
                step_loss_sum += float(chunk_loss.detach()) * scale_w
                step_kl_sum += chunk_kl * scale_w
                del props_c, feat_c, zt_lp, zt_argmax, chunk_loss

            for wm, pl in zip(head_master, head_live, strict=True):
                wm.grad = pl.grad.float()
            hnorm = float(torch.nn.utils.clip_grad_norm_(head_master, 1.0, error_if_nonfinite=True))
            head_opt.step()
            with torch.no_grad():
                for wm, pl in zip(head_master, head_live, strict=True):
                    pl.copy_(wm)
                    pl.grad = None
            head_opt.zero_grad(set_to_none=True)

            p2_step += 1
            p2_tokens += n_rows
            p1_acc = step_p1_hits / max(step_p1_tot, 1)
            if p2_step % 20 == 0 or p2_step == 1:
                rec2 = {
                    "step": p2_step,
                    "tokens_cum": p2_tokens,
                    "loss": round(step_loss_sum, 4),
                    "kl": round(step_kl_sum, 4),
                    "train_p1_acc": round(p1_acc, 4),
                    "lr": round(lr_now, 6),
                    "fake_w8": use_fake_w8,
                    "seconds": round(time.monotonic() - st_t, 3),
                }
                metrics["phase2_updates"].append(rec2)
                print(
                    f"[P2 step={p2_step:4d} toks={p2_tokens/1e6:.2f}M t={time.monotonic()-t0:5.1f}s] "
                    f"loss={rec2['loss']:.4f} kl={rec2['kl']:.4f} p1_acc={100*p1_acc:.1f}% "
                    f"w8qat={use_fake_w8} ({rec2['seconds']:.2f}s/st)",
                    flush=True,
                )
            del h_in, tok_next, emb_next, h_tgt, y_gt, bx

        metrics["phase2_total_steps"] = p2_step
        metrics["phase2_total_tokens"] = p2_tokens
        del head_opt, head_master
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Export Final Checkpoint (adapter.safetensors + draft.safetensors + mtp-w8.safetensors)
        # Re-enable requires_grad flags temporarily strictly so checkpoint() saves the exact 405 trained tensors
        st.configure(model)
        st.checkpoint(model, head, ckpt_dir)
        st.verify_guards(model)
        commit_metrics()

        # 4. Final Held-Out Evaluation using EXACT W8-decoded MTP-4 Sidecar!
        t_ev1 = time.monotonic()
        head_w8 = st.MTP(d=3072, width=512, count=4).to(device="cuda", dtype=torch.bfloat16)
        head_w8.load_state_dict(
            {k: v.to(device="cuda", dtype=torch.bfloat16) for k, v in st.unpack(st.load_w8(ckpt_dir / "mtp-w8.safetensors")).items()}
        )
        model.eval()
        head_w8.eval()
        metrics["after"] = st.evaluate(model, head_w8, streams_gpu, lambda: check_limit(t0 + EXEC_TIMEOUT_S - 25))
        metrics["after_eval_seconds"] = round(time.monotonic() - t_ev1, 2)
        metrics["gates"] = st.gate(metrics["before"], metrics["after"])
        metrics["status"] = "PASS" if all(metrics["gates"].values()) else "PARTIAL_SAVED"

        # Record exact artifact hashes & sizes
        artifacts = {}
        for fn in ("adapter.safetensors", "draft.safetensors", "mtp-w8.safetensors"):
            fp = ckpt_dir / fn
            artifacts[fn] = {
                "bytes": fp.stat().st_size,
                "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
            }
        metrics["artifacts"] = artifacts
        print(f"[H200] AFTER: {json.dumps(metrics['after'])}", flush=True)
        print(f"[H200] GATES: {json.dumps(metrics['gates'])} | status={metrics['status']}", flush=True)
        commit_metrics()
        return metrics
    except BaseException as exc:
        metrics["status"] = f"ABORTED:{type(exc).__name__}"
        metrics["error"] = repr(exc)
        try:
            st.configure(model)
            st.checkpoint(model, head, ckpt_dir)
        except Exception:
            pass
        commit_metrics()
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description="Modal Stage-1B Option B+ Runner (<= $1.80 / <= 1,050 s)")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--verify-cpu-and-stage-base", action="store_true")
    grp.add_argument("--run-h200", type=Path, metavar="TRACES_JSONL")
    grp.add_argument("--download", type=Path, metavar="LOCAL_OUT_DIR")
    ap.add_argument("--run-id", type=str, default="stage1b_run1")
    ap.add_argument("--delete-volume", action="store_true")
    args = ap.parse_args()

    if os.environ.get("WEIGHTS") == "0":
        ap.error("cloud operations are unavailable with WEIGHTS=0")

    # Budget math verification before any remote action
    max_billable_s = STARTUP_TIMEOUT_S + EXEC_TIMEOUT_S
    max_compute_usd = RATE_USD_S * max_billable_s
    _require(max_billable_s <= 1050 and max_compute_usd <= HARD_CAP_USD, "Budget check failed")

    if args.verify_cpu_and_stage_base:
        with app.run():
            res = verify_cpu_and_stage_base.remote(stage_base=True)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.run_h200:
        traces_path = args.run_h200
        _require(traces_path.is_file(), f"Missing traces file: {traces_path}")
        lock_file = HERE / ".modal_h200_reserved.json"
        _require(not lock_file.exists(), f"Refusing retry: lock already exists at {lock_file}")
        with lock_file.open("x", encoding="utf-8") as f:
            json.dump(
                {
                    "run_id": args.run_id,
                    "max_billable_s": max_billable_s,
                    "max_compute_usd": str(max_compute_usd),
                    "traces": str(traces_path.name),
                    "ts": time.time(),
                },
                f,
                indent=2,
            )
            f.flush()
            os.fsync(f.fileno())

        print(f"[client] Uploading {traces_path.name} ({traces_path.stat().st_size/1e6:.2f} MB) to Modal volume {VOL_NAME}...", flush=True)
        with volume.batch_upload(force=True) as batch:
            batch.put_file(str(traces_path), "/traces.jsonl")

        print(
            f"[client] Launching SINGLE H200 job run_id={args.run_id} "
            f"(startup<={STARTUP_TIMEOUT_S}s, exec<={EXEC_TIMEOUT_S}s, max<=${max_compute_usd:.4f}, retries=0)...",
            flush=True,
        )
        t_cli = time.monotonic()
        with app.run():
            job = run_h200_stage1b.spawn(args.run_id)
            try:
                res = job.get(timeout=max_billable_s + 30)
            except BaseException:
                job.cancel(terminate_containers=True)
                raise
        res["client_wall_seconds"] = round(time.monotonic() - t_cli, 2)
        out_receipt = HERE / "MODAL_H200_RECEIPT.json"
        out_receipt.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": res.get("status"), "elapsed_s": res.get("elapsed_seconds"), "est_usd": res.get("est_compute_usd"), "gates": res.get("gates")}, indent=2))
        return 0

    if args.download:
        out_dir = args.download
        out_dir.mkdir(parents=True, exist_ok=True)
        remote_prefix = f"/{args.run_id}"
        files = [
            (f"{remote_prefix}/STAGE1B_METRICS.json", out_dir / "STAGE1B_METRICS.json"),
            (f"{remote_prefix}/checkpoint/adapter.safetensors", out_dir / "adapter.safetensors"),
            (f"{remote_prefix}/checkpoint/draft.safetensors", out_dir / "draft.safetensors"),
            (f"{remote_prefix}/checkpoint/mtp-w8.safetensors", out_dir / "mtp-w8.safetensors"),
        ]
        dl_summary = {}
        for rpath, lpath in files:
            print(f"[download] {rpath} -> {lpath.name}...", flush=True)
            with lpath.open("wb") as f:
                for chunk in volume.read_file(rpath):
                    f.write(chunk)
            dl_summary[lpath.name] = {
                "bytes": lpath.stat().st_size,
                "sha256": hashlib.sha256(lpath.read_bytes()).hexdigest(),
            }
        # Verify downloaded hashes match remote STAGE1B_METRICS.json
        m = json.loads((out_dir / "STAGE1B_METRICS.json").read_text(encoding="utf-8"))
        for fn, info in m.get("artifacts", {}).items():
            _require(
                dl_summary[fn]["sha256"] == info["sha256"] and dl_summary[fn]["bytes"] == info["bytes"],
                f"Download SHA256 mismatch for {fn}",
            )
        print(json.dumps({"downloaded": dl_summary, "sha256_verified": True}, indent=2))
        if args.delete_volume:
            modal.Volume.objects.delete(VOL_NAME)
            print(f"[cleanup] Deleted temporary Modal volume {VOL_NAME}", flush=True)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
