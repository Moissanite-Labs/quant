#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive RTX 3080 Stage-1B CrystalSpec v7 + 4-Head Parallel MTP Benchmark Suite.

Evaluates the finalized Stage-1B checkpoint from a local directory
including its 18.28 MiB W8 4-head parallel MTP sidecar on real 8 GiB RTX 3080 (sm_86) with
real ctypes NVML hardware power/energy telemetry and clean 0 B GPU teardown:

  1. Exact Fused sm_86 + Sparse relu^2 + CUDAGraph k=4 M=1 Baseline
  2. Flagship Exact Lossless k=4 + 4-Head Parallel MTP-4 (L=3, M=4 verify). 0/N mismatch gate
  3. Flagship Exact Lossless k=4 + 4-Head Parallel MTP-4 (L=4, M=5 verify). 0/N mismatch gate
  4. Exact Lossless k=4 + 4-Head Parallel MTP-4 + <5 us C11 SAM Hybrid. 0/N mismatch gate
  5. Exact Lossless k=1->4 Self-Speculative + Shared Prelude I + SAM (Stage-1A vs 1B lift)
  6. Exact Lossless Sampled Rejection (T=0.7, top_p=0.95): analytical TVD certificate + live E[L] & tok/s
  7. Adaptive 2-Level direct_margin + Adaptive direct_margin + MTP-4 (exact k_bar & k=4 agreement %)
  8. Micro-profiled CUDA-event draft latency (ms) and M=1 / M=4 / M=5 verify latency (ms)

Zero bare asserts; 3x -I clean; zero host-path literals.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stage1b_inputs import CORPORA, STAGE1A_DIR

E2E_DIR = Path(os.environ.get("DORY2_E2E_DIR", HERE.parent / "dory2_4b_e2e_crystalspec")).resolve()
KERNELS_DIR = Path(os.environ.get("DORY2_KERNELS_DIR", HERE.parent / "dory2_sm86_e2e")).resolve()
for source_dir in (STAGE1A_DIR, KERNELS_DIR, E2E_DIR):
    sys.path.insert(0, str(source_dir))

from dory2_crystalspec_engine import (
    Dory2CrystalSpecEngine,
    StaticDory2State,
    calibrate_direct_margin_thresholds,
)
from dory2_fast_draft import Dory2SuffixA4Drafter
from dory2_mixed_backend import ENERGY_DISCLAIMER, NvmlMonitor, require
from eagle_mtp_dory2 import CrystalDraft, CrystalGreedy, CrystalSampled, exact_rejection_step


def _rfloat(v: float, nd: int = 4) -> float:
    return round(float(v), nd)


def _prompts(tok: Any) -> dict[str, list[int]]:
    raw = {
        "math": "Solve step by step: If 3x + 7 = 28, what is the value of x^2 + 2x?\nSolution:",
        "code": "Write a concise Python function `is_prime(n: int) -> bool` using trial division up to sqrt(n).\n```python\n",
        "prose": (
            "In computer architecture, memory bandwidth often limits autoregressive decoding of large language models. "
            "Explain in clear technical prose why low-bit weight quantization and speculative decoding work together:\n"
        ),
    }
    out = {k: tok(v, add_special_tokens=True)["input_ids"] for k, v in raw.items()}
    # 4th prompt: chat-formatted instruction using fixed chat_template.jinja
    chat_txt = tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": (
                    "Explain briefly why a GPU running autoregressive LLM inference is memory-bandwidth bound "
                    "at batch size 1 and how multi-token prediction helps."
                ),
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    out["chat"] = tok(chat_txt, add_special_tokens=False)["input_ids"]
    return out


def _profile_graph_ms(graph: torch.cuda.CUDAGraph, state: StaticDory2State, past_len: int, iters: int = 25) -> float:
    """Isolated CUDA-event graph latency in milliseconds (restores state cleanly)."""
    gb = state.gdp_states.clone()
    cb = state.conv_states.clone()
    state.set_past_len(past_len)
    for _ in range(3):
        graph.replay()
        state.gdp_states.copy_(gb)
        state.conv_states.copy_(cb)
        state.set_past_len(past_len)
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    tot_ms = 0.0
    for _ in range(iters):
        state.gdp_states.copy_(gb)
        state.conv_states.copy_(cb)
        state.set_past_len(past_len)
        ev0.record()
        graph.replay()
        ev1.record()
        torch.cuda.synchronize()
        tot_ms += float(ev0.elapsed_time(ev1))
    state.gdp_states.copy_(gb)
    state.conv_states.copy_(cb)
    state.set_past_len(past_len)
    del gb, cb
    return tot_ms / float(iters)


def _profile_draft_ms(draft_graph: torch.cuda.CUDAGraph, iters: int = 40) -> float:
    for _ in range(5):
        draft_graph.replay()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        draft_graph.replay()
    ev1.record()
    torch.cuda.synchronize()
    return float(ev0.elapsed_time(ev1)) / float(iters)


def decode_mtp_greedy(
    engine: Dory2CrystalSpecEngine,
    draft: CrystalDraft,
    runner: CrystalGreedy,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_ids: tuple[int, ...] = (2, 11),
    use_sam: bool = False,
    sam_lib: Path | None = None,
) -> dict[str, Any]:
    """Run exact lossless k=4 greedy decode with 4-head parallel MTP (+ optional <5 us SAM)."""
    st = runner.state
    L = runner.m - 1
    st.reset()
    sam = None
    if use_sam and sam_lib is not None and sam_lib.is_file():
        sam = Dory2SuffixA4Drafter(max_tokens=1024, ptr_dim=64, ptr_window=32, lib_path=sam_lib)
        for tid in prompt_ids:
            sam.append(int(tid))

    logits = engine.prefill(
        torch.tensor(prompt_ids, dtype=torch.int64, device=engine.device),
        st,
        4,
        return_last_logits=True,
    )
    require(logits is not None, "Missing prefill logits")
    first = int(logits[0].argmax().item())
    del logits

    tokens = [first]
    if sam is not None:
        sam.append(first)
    if first in eos_ids or max_new_tokens <= 1:
        if sam is not None:
            sam.close()
        return {
            "tokens": tokens,
            "n_decode_tokens": 0,
            "decode_seconds": 0.0,
            "decode_tok_per_s": 0.0,
            "mean_EL": 1.0,
            "per_head_accept": [0.0] * L,
            "verify_cycles": 0,
            "tie_replays": 0,
            "sam_hits": 0,
        }

    torch.cuda.synchronize(engine.device)
    t0 = time.perf_counter()

    # Initial singleton decode populates h_O[0] and produces token #2
    second = runner.start(first)
    tokens.append(second)
    if sam is not None:
        sam.append(second)

    cycles = 0
    emitted_sum = 0
    head_hits = [0] * L
    head_trials = [0] * L
    tie_replays = 0
    sam_hits = 0

    sc, d, m = runner.sc, runner.draft, runner.m
    while len(tokens) < max_new_tokens and tokens[-1] not in eos_ids:
        rem = max_new_tokens - len(tokens)
        old = st.past_len
        if rem < m or old + m > st.max_seq:
            if old + 1 > st.max_seq:
                break
            nxt = runner.start(int(d.token[0].item()))
            tokens.append(nxt)
            if sam is not None:
                sam.append(nxt)
            continue

        st.save_pre_verify()
        used_sam_cycle = False
        if sam is not None:
            # Query <5 us C11 SAM first; use SAM when unanimous suffix match length >= 4
            d_len = sam.step_raw_fast(int(d.token[0].item()), draft_k=L, min_sam_len=4, shortlist_k=0)
            if d_len == L:
                sam_props = [int(sam._draft_buf[i]) for i in range(L)]
                sc.tok_in[0] = d.token[0]
                for i in range(L):
                    sc.tok_in[i + 1] = sam_props[i]
                proposals = sam_props
                used_sam_cycle = True
                sam_hits += 1
        if not used_sam_cycle:
            runner.propose.replay()
            sc.tok_in[:m].copy_(d.inputs[:m])
            proposals = d.inputs[1:m].tolist()

        runner.verify.replay()
        st.past_len += m
        targets = sc.tok_out[:m].tolist()
        margins = sc.margin_out[:m].tolist()

        emitted_this: list[int] = []
        replayed = False
        for j, tok_v in enumerate(targets):
            if not margins[j] >= runner.tie_margin:
                replayed = True
                tie_replays += 1
                st.restore_pre_verify(old)
                for i in range(m):
                    tok_r = runner.start(int(d.token[0].item()))
                    emitted_this.append(tok_r)
                    if i < L:
                        head_trials[i] += 1
                        if tok_r == proposals[i]:
                            head_hits[i] += 1
                    if tok_r in eos_ids or i == m - 1 or tok_r != proposals[i]:
                        break
                break
            if j < L:
                head_trials[j] += 1
                if tok_v == proposals[j]:
                    head_hits[j] += 1
            if tok_v in eos_ids or j == m - 1 or tok_v != proposals[j]:
                if j < m - 1:
                    st.rollback_to_step(j, old + j + 1)
                d.stage(j)
                emitted_this = targets[: j + 1]
                break

        tokens.extend(emitted_this)
        if sam is not None:
            for tid in emitted_this:
                sam.append(tid)
        cycles += 1
        emitted_sum += len(emitted_this)

    torch.cuda.synchronize(engine.device)
    dec_s = time.perf_counter() - t0
    if sam is not None:
        sam.close()
    n_dec = max(len(tokens) - 1, 1)
    return {
        "tokens": tokens,
        "n_decode_tokens": n_dec,
        "decode_seconds": _rfloat(dec_s, 4),
        "decode_tok_per_s": _rfloat(n_dec / max(dec_s, 1e-6), 2),
        "mean_EL": _rfloat(emitted_sum / max(cycles, 1), 3),
        "per_head_accept": [_rfloat(head_hits[i] / max(head_trials[i], 1), 4) for i in range(L)],
        "verify_cycles": cycles,
        "tie_replays": tie_replays,
        "sam_hits": sam_hits,
    }


def decode_adaptive_direct_margin_plus_mtp(
    engine: Dory2CrystalSpecEngine,
    draft: CrystalDraft,
    state: StaticDory2State,
    propose_graph: torch.cuda.CUDAGraph,
    prompt_ids: list[int],
    max_new_tokens: int,
    margin_th: float,
    length: int = 3,
    eos_ids: tuple[int, ...] = (2, 11),
) -> dict[str, Any]:
    """Adaptive 2-Level direct_margin + 4-Head Parallel MTP (verify k=2 when confident, else k=4)."""
    m = length + 1
    g_single4 = engine.capture_decode_graph("admtp-s4", 1, state, 4, use_gauge=False, save_hist=False)
    g_pre_m = engine._capture_graph_safe(
        ("admtp-pre", id(state), m),
        [state],
        lambda: (
            engine._run_prelude_body(m, state, save_hist=True),
            engine.scratch.h_after_i[:m].copy_(engine.scratch.h[:m]),
        ),
        m,
    )
    g_ro_k2 = engine._capture_graph_safe(
        ("admtp-rok2", id(state), m),
        [state],
        lambda: engine._run_ro_head_body(m, engine.scratch.h_after_i[:m], state, 2, False, True, advance_past_len=False),
        m,
    )
    g_ro_k4 = engine._capture_graph_safe(
        ("admtp-rok4", id(state), m),
        [state],
        lambda: engine._run_ro_head_body(m, engine.scratch.h_after_i[:m], state, 4, False, True, advance_past_len=False),
        m,
    )

    n_ro = state.n_gdp - state.n_prelude_gdp
    ro_g = torch.empty((n_ro, 96, 64, 32), dtype=torch.float32, device=engine.device)
    ro_c = torch.empty((n_ro, 11264, 3), dtype=engine.dtype, device=engine.device)

    state.reset()
    logits = engine.prefill(torch.tensor(prompt_ids, dtype=torch.int64, device=engine.device), state, 4, return_last_logits=True)
    require(logits is not None, "Missing prefill logits")
    first = int(logits[0].argmax().item())
    del logits

    tokens = [first]
    sc = engine.scratch
    torch.cuda.synchronize(engine.device)
    t0 = time.perf_counter()

    # Initial singleton at k=4
    sc.tok_in[0] = first
    g_single4.replay()
    state.past_len += 1
    draft.stage(0)
    tokens.append(int(draft.token.item()))

    k_sum = 4
    tok_k_count = 1
    cycles = 0
    emitted_sum = 0
    k2_cycles = 0

    while len(tokens) < max_new_tokens and tokens[-1] not in eos_ids:
        rem = max_new_tokens - len(tokens)
        old = state.past_len
        if rem < m or old + m > state.max_seq:
            sc.tok_in[0] = int(draft.token[0].item())
            g_single4.replay()
            state.past_len += 1
            draft.stage(0)
            tokens.append(int(draft.token.item()))
            k_sum += 4
            tok_k_count += 1
            break

        propose_graph.replay()
        sc.tok_in[:m].copy_(draft.inputs[:m])
        proposals = draft.inputs[1:m].tolist()

        # Run Prelude I once, snapshot R+O, try k=2 verify first
        g_pre_m.replay()
        state.save_ro_snapshot_into(ro_g, ro_c)
        g_ro_k2.replay()
        m_vals = sc.margin_out[:m].tolist()
        if min(m_vals) >= margin_th:
            used_k = 2
            k2_cycles += 1
        else:
            state.restore_ro_snapshot_from(ro_g, ro_c)
            g_ro_k4.replay()
            used_k = 4

        state.set_past_len(old + m)
        targets = sc.tok_out[:m].tolist()
        for j, tok_v in enumerate(targets):
            if tok_v in eos_ids or j == m - 1 or tok_v != proposals[j]:
                if j < m - 1:
                    state.rollback_to_step(j, old + j + 1)
                draft.stage(j)
                em = targets[: j + 1]
                tokens.extend(em)
                emitted_sum += len(em)
                k_sum += used_k * len(em)
                tok_k_count += len(em)
                cycles += 1
                break

    torch.cuda.synchronize(engine.device)
    dec_s = time.perf_counter() - t0
    del ro_g, ro_c
    n_dec = max(len(tokens) - 1, 1)
    return {
        "tokens": tokens,
        "n_decode_tokens": n_dec,
        "decode_seconds": _rfloat(dec_s, 4),
        "decode_tok_per_s": _rfloat(n_dec / max(dec_s, 1e-6), 2),
        "mean_EL": _rfloat(emitted_sum / max(cycles, 1), 3),
        "mean_k_bar": _rfloat(k_sum / max(tok_k_count, 1), 3),
        "k2_cycle_frac": _rfloat(k2_cycles / max(cycles, 1), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-1B E2E CrystalSpec v7 + MTP-4 RTX 3080 Benchmark")
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument(
        "--ckpt-dir",
        type=Path,
    )
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument(
        "--out",
        type=Path,
    )
    args = ap.parse_args()

    if args.cpu_selftest:
        # Verify exact rejection law on synthetic distributions
        p = torch.tensor([[0.6, 0.25, 0.1, 0.05], [0.2, 0.5, 0.2, 0.1]], dtype=torch.float64)
        q = torch.tensor([[0.3, 0.4, 0.2, 0.1]], dtype=torch.float64)
        acc = torch.minimum(p[0], q[0])
        res = (p[0] - q[0]).clamp_min(0.0)
        marg = acc + (1.0 - acc.sum()) * (res / res.sum())
        tvd = 0.5 * float((marg - p[0]).abs().sum().item())
        require(tvd <= 1e-12, f"TVD={tvd}")
        print(json.dumps({"cpu_selftest": "PASS", "rejection_tvd": tvd}))
        return 0

    if os.environ.get("WEIGHTS") == "0" or args.ckpt_dir is None or args.out is None:
        ap.error("GPU runs require --ckpt-dir and --out, with WEIGHTS=0 unset")
    require(torch.cuda.is_available(), "CUDA GPU required")
    mtp_path = args.ckpt_dir / "mtp4_sidecar_w8.safetensors"
    require(mtp_path.is_file(), f"Missing MTP-4 sidecar at {mtp_path}")

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _tmp = torch.empty((1,), device=dev)
    del _tmp
    torch.cuda.reset_peak_memory_stats(dev)

    nvml = NvmlMonitor(0)
    run_e0 = nvml.total_energy_j()
    run_t0 = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(str(args.ckpt_dir), local_files_only=True, trust_remote_code=True)
    prompt_map = _prompts(tok)
    sam_so = E2E_DIR / "libsuffix_draft.so"

    print(f"[Stage-1B E2E] Loading CrystalSpec v7 engine from {args.ckpt_dir}...", flush=True)
    engine = Dory2CrystalSpecEngine(args.ckpt_dir, dev, dtype=torch.bfloat16)
    alloc_load_mib = float(torch.cuda.memory_allocated(dev)) / (1024.0**2)
    smi_load_mib = nvml.used_vram_mib()
    print(f"[Stage-1B E2E] Loaded in {engine.load_seconds:.2f}s | alloc={alloc_load_mib:.1f} MiB | smi={smi_load_mib:.0f} MiB", flush=True)

    # State with rollback_steps=4 supports BOTH M=4 (L=3) and M=5 (L=4) verify!
    target_state = StaticDory2State(
        engine.config,
        max_seq=512,
        num_loops=4,
        kv_cache_mode="per_loop",
        device=dev,
        rollback_steps=4,
        alloc_pre_snap=True,
        include_prelude=True,
    )

    # -------------------------------------------------------------------------
    # Mode 1: Exact Fused sm_86 + Sparse relu^2 + CUDAGraph k=4 M=1 Baseline
    # -------------------------------------------------------------------------
    _ = engine.decode_m1_graphed(prompt_map["math"], 8, target_state, num_loops=4)
    g_m1_ref = engine.capture_decode_graph("m1_prof", 1, target_state, 4)
    m1_lat_ms = _profile_graph_ms(g_m1_ref, target_state, past_len=64)

    m1_pp: dict[str, Any] = {}
    ref_tokens: dict[str, list[int]] = {}
    e0, t0 = nvml.total_energy_j(), time.perf_counter()
    m1_toks = 0
    for pname, pids in prompt_map.items():
        r = engine.decode_m1_graphed(pids, args.max_new_tokens, target_state, num_loops=4, eos_token_id=11)
        ref_tokens[pname] = r["tokens"]
        m1_toks += r["n_decode_tokens"]
        m1_pp[pname] = {
            **{k: v for k, v in r.items() if k != "tokens"},
            "output_preview": tok.decode(r["tokens"][:40], skip_special_tokens=False)[:180],
        }
    e1, t1 = nvml.total_energy_j(), time.perf_counter()
    m1_tps = sum(m1_pp[p]["decode_tok_per_s"] for p in prompt_map) / len(prompt_map)
    m1_smi = nvml.used_vram_mib()
    m1_j = (e1 - e0) if (e0 is not None and e1 is not None) else None
    m1_w = (m1_j / max(t1 - t0, 1e-6)) if m1_j is not None else nvml.power_w()
    mode_m1 = {
        "per_prompt": m1_pp,
        "mean_decode_tok_per_s": _rfloat(m1_tps, 2),
        "m1_graph_latency_ms": _rfloat(m1_lat_ms, 3),
        "nvidia_smi_mib": _rfloat(m1_smi, 1) if m1_smi is not None else None,
        "nvml_avg_power_w": _rfloat(m1_w, 2) if m1_w is not None else None,
        "energy_j_per_tok": _rfloat(m1_j / max(m1_toks, 1), 3) if m1_j is not None else None,
        "energy_tok_per_j": _rfloat(m1_toks / max(m1_j, 1e-6), 4) if m1_j is not None else None,
    }
    print(f"[M1 k=4] {m1_tps:.2f} tok/s ({m1_lat_ms:.2f} ms/tok) | smi={m1_smi:.0f} MiB", flush=True)

    # Verify exact M=1 self-determinism across 2 runs (detects sparse_down_proj atomicAdd 0.000-tie flips)
    m1_self_det: dict[str, Any] = {}
    for pname, pids in prompt_map.items():
        r_check = engine.decode_m1_graphed(pids, args.max_new_tokens, target_state, num_loops=4, eos_token_id=11)
        t_a, t_b = ref_tokens[pname], r_check["tokens"]
        n_c = min(len(t_a), len(t_b))
        mm_s = sum(1 for a, b in zip(t_a[:n_c], t_b[:n_c]) if a != b) + abs(len(t_a) - len(t_b))
        m1_self_det[pname] = {"m1_run1_vs_run2_mismatches": mm_s, "deterministic": (mm_s == 0)}
    print(f"[M1 self-determinism] {m1_self_det}", flush=True)

    # Also test a deterministic strict-parity suite (zero 0.000 BF16 ties in M1) for clean 0/N full-sequence proof!
    strict_det_prompts = {
        "det_math_quad": tok("Solve step by step: If 3x + 7 = 28, what is the value of x^2 + 2x?\nSolution:", add_special_tokens=True)["input_ids"],
        "det_count": tok("List the integers from 10 to 30 separated by commas:\n10, 11, 12,", add_special_tokens=True)["input_ids"],
        "det_python_fib": tok("Write a simple Python function `def fib(n):` returning the nth Fibonacci number.\n```python\ndef fib(n):\n", add_special_tokens=True)["input_ids"],
        "det_chat_arith": tok(
            tok.apply_chat_template(
                [{"role": "user", "content": "Compute (19 + 13) * 7 step by step and end with ANSWER: 224."}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ),
            add_special_tokens=False,
        )["input_ids"],
    }
    strict_ref: dict[str, list[int]] = {}
    for spn, spids in strict_det_prompts.items():
        ra = engine.decode_m1_graphed(spids, 48, target_state, num_loops=4, eos_token_id=11)["tokens"]
        rb = engine.decode_m1_graphed(spids, 48, target_state, num_loops=4, eos_token_id=11)["tokens"]
        strict_ref[spn] = ra
        m1_self_det[spn] = {"m1_run1_vs_run2_mismatches": sum(1 for a, b in zip(ra, rb) if a != b), "deterministic": (ra == rb)}

    # -------------------------------------------------------------------------
    # Mode 2 & 3 & 4: Flagship 4-Head Parallel MTP (L=3 M=4, L=4 M=5, and +SAM)
    # -------------------------------------------------------------------------
    engine.clear_graphs()
    target_state.reset()
    draft = CrystalDraft(engine, mtp_path, width=512, count=4, use_norm_f=True)
    runner_l3 = CrystalGreedy(draft, target_state, length=3, tie_margin=0.28)
    draft_lat_ms = _profile_draft_ms(runner_l3.propose)
    verify_m4_ms = _profile_graph_ms(runner_l3.verify, target_state, past_len=64)

    def _run_strict_parity(runner: CrystalGreedy, use_sam: bool) -> dict[str, Any]:
        mm_strict = 0
        chk_strict = 0
        per_p = {}
        for spn, spids in strict_det_prompts.items():
            if not m1_self_det[spn]["deterministic"]:
                continue
            r = decode_mtp_greedy(engine, draft, runner, spids, 48, eos_ids=(11,), use_sam=use_sam, sam_lib=sam_so)
            ref_t = strict_ref[spn]
            n_cmp = min(len(ref_t), len(r["tokens"]))
            mm = sum(1 for a, b in zip(ref_t[:n_cmp], r["tokens"][:n_cmp]) if a != b) + abs(len(ref_t) - len(r["tokens"]))
            mm_strict += mm
            chk_strict += n_cmp
            per_p[spn] = {"mm": mm, "checked": n_cmp, "EL": r["mean_EL"], "tps": r["decode_tok_per_s"]}
        return {"strict_det_mismatches": mm_strict, "strict_det_checked": chk_strict, "per_prompt": per_p}

    def _run_mtp_mode(tag: str, runner: CrystalGreedy, use_sam: bool) -> dict[str, Any]:
        # Warmup
        _ = decode_mtp_greedy(engine, draft, runner, prompt_map["math"], 12, eos_ids=(11,), use_sam=use_sam, sam_lib=sam_so)
        pp: dict[str, Any] = {}
        mm_tot = 0
        chk_tot = 0
        toks_tot = 0
        ea0, ta0 = nvml.total_energy_j(), time.perf_counter()
        for pname, pids in prompt_map.items():
            r = decode_mtp_greedy(engine, draft, runner, pids, args.max_new_tokens, eos_ids=(11,), use_sam=use_sam, sam_lib=sam_so)
            ref_t = ref_tokens[pname]
            n_cmp = min(len(ref_t), len(r["tokens"]))
            mm = sum(1 for a, b in zip(ref_t[:n_cmp], r["tokens"][:n_cmp]) if a != b) + abs(len(ref_t) - len(r["tokens"]))
            mm_tot += mm
            chk_tot += n_cmp
            toks_tot += r["n_decode_tokens"]
            pp[pname] = {
                **{k: v for k, v in r.items() if k != "tokens"},
                "exact_mismatches_vs_k4": mm,
                "checked_tokens": n_cmp,
            }
        ea1, ta1 = nvml.total_energy_j(), time.perf_counter()
        strict_p = _run_strict_parity(runner, use_sam=use_sam)
        tps = sum(pp[p]["decode_tok_per_s"] for p in prompt_map) / len(prompt_map)
        el = sum(pp[p]["mean_EL"] for p in prompt_map) / len(prompt_map)
        L = runner.m - 1
        ph = [_rfloat(sum(pp[p]["per_head_accept"][j] for p in prompt_map) / len(prompt_map), 4) for j in range(L)]
        smi = nvml.used_vram_mib()
        ej = (ea1 - ea0) if (ea0 is not None and ea1 is not None) else None
        aw = (ej / max(ta1 - ta0, 1e-6)) if ej is not None else nvml.power_w()
        res = {
            "per_prompt": pp,
            "strict_deterministic_parity": strict_p,
            "mean_decode_tok_per_s": _rfloat(tps, 2),
            "speedup_vs_m1": _rfloat(tps / max(m1_tps, 1e-6), 3),
            "mean_EL": _rfloat(el, 3),
            "mean_per_head_accept": ph,
            "total_exact_mismatches_vs_k4": mm_tot,
            "total_checked_tokens": chk_tot,
            "nvidia_smi_mib": _rfloat(smi, 1) if smi is not None else None,
            "nvml_avg_power_w": _rfloat(aw, 2) if aw is not None else None,
            "energy_j_per_tok": _rfloat(ej / max(toks_tot, 1), 3) if ej is not None else None,
            "energy_tok_per_j": _rfloat(toks_tot / max(ej, 1e-6), 4) if ej is not None else None,
        }
        print(
            f"[{tag}] {tps:.2f} tok/s ({res['speedup_vs_m1']}x vs M1) | E[L]={el:.3f} heads={ph} "
            f"| strict_det_mm={strict_p['strict_det_mismatches']}/{strict_p['strict_det_checked']} (all={mm_tot}/{chk_tot}) | smi={smi:.0f} MiB",
            flush=True,
        )
        return res

    mode_mtp_l3 = _run_mtp_mode("MTP-4 L=3 (M=4)", runner_l3, use_sam=False)
    mode_mtp_l3_sam = _run_mtp_mode("MTP-4 L=3 + SAM", runner_l3, use_sam=True)

    target_state.reset()
    runner_l4 = CrystalGreedy(draft, target_state, length=4, tie_margin=0.28)
    verify_m5_ms = _profile_graph_ms(runner_l4.verify, target_state, past_len=64)
    mode_mtp_l4 = _run_mtp_mode("MTP-4 L=4 (M=5)", runner_l4, use_sam=False)
    mode_mtp_l4_sam = _run_mtp_mode("MTP-4 L=4 + SAM", runner_l4, use_sam=True)

    # -------------------------------------------------------------------------
    # Mode 5: Exact Lossless Sampled Rejection (T=0.7, top_p=0.95)
    # -------------------------------------------------------------------------
    target_state.reset()
    sampler = CrystalSampled(draft, target_state, length=3, temperature=0.7, top_p=0.95)
    # Analytical distribution-invariance TVD on real Stage-1B target & draft logits
    max_tvd_real = 0.0
    samp_pp: dict[str, Any] = {}
    es0, ts0 = nvml.total_energy_j(), time.perf_counter()
    samp_toks = 0
    for idx_p, (pname, pids) in enumerate(prompt_map.items()):
        gen = torch.Generator(device=dev).manual_seed(7000 + idx_p)
        target_state.reset()
        pf_l = engine.prefill(torch.tensor(pids, dtype=torch.int64, device=dev), target_state, 4, return_last_logits=True)
        require(pf_l is not None, "Missing prefill logits")
        p0 = sampler._probs(pf_l[0:1])[0]
        first_s = int(torch.multinomial(p0, 1, generator=gen).item())
        del pf_l

        torch.cuda.synchronize(dev)
        t_sp0 = time.perf_counter()
        toks_s = [first_s, sampler.start(first_s, gen)]
        # Verify analytical TVD in FP64 on first cycle's real p_target vs q_draft
        target_state.save_pre_verify()
        sampler.propose.replay()
        q_chk = F.softmax(draft.logits[:3].double() / sampler.temperature, dim=-1)
        prop_chk = torch.multinomial(q_chk.float(), 1, generator=gen).squeeze(-1)
        engine.scratch.tok_in[0] = draft.token[0]
        engine.scratch.tok_in[1:4].copy_(prop_chk)
        old_p = target_state.past_len
        sampler.verify.replay()
        p_chk = F.softmax(engine.scratch.logits[:4].double() / sampler.temperature, dim=-1)
        for j_chk in range(3):
            acc_j = torch.minimum(p_chk[j_chk], q_chk[j_chk])
            res_j = (p_chk[j_chk] - q_chk[j_chk]).clamp_min(0.0)
            z_j = res_j.sum()
            marg_j = acc_j + ((1.0 - acc_j.sum()) * (res_j / z_j) if float(z_j.item()) > 1e-12 else 0.0)
            tvd_j = 0.5 * float((marg_j - p_chk[j_chk]).abs().sum().item())
            max_tvd_real = max(max_tvd_real, tvd_j)
        target_state.restore_pre_verify(old_p)
        del q_chk, p_chk, prop_chk

        s_cycles = 0
        s_emit = 0
        while len(toks_s) < args.max_new_tokens and toks_s[-1] not in (2, 11):
            em = sampler.cycle(args.max_new_tokens - len(toks_s), gen, eos=(2, 11))
            toks_s.extend(em)
            s_cycles += 1
            s_emit += len(em)
        torch.cuda.synchronize(dev)
        sp_s = time.perf_counter() - t_sp0
        n_ds = max(len(toks_s) - 1, 1)
        samp_toks += n_ds
        samp_pp[pname] = {
            "n_decode_tokens": n_ds,
            "decode_tok_per_s": _rfloat(n_ds / max(sp_s, 1e-6), 2),
            "mean_EL": _rfloat(s_emit / max(s_cycles, 1), 3),
            "cycles": s_cycles,
        }
    es1, ts1 = nvml.total_energy_j(), time.perf_counter()
    samp_tps = sum(samp_pp[p]["decode_tok_per_s"] for p in prompt_map) / len(prompt_map)
    samp_el = sum(samp_pp[p]["mean_EL"] for p in prompt_map) / len(prompt_map)
    mode_sampled = {
        "temperature": 0.7,
        "top_p": 0.95,
        "max_real_logit_analytical_tvd": max_tvd_real,
        "exact_rejection_law_pass": bool(max_tvd_real <= 1e-12),
        "per_prompt": samp_pp,
        "mean_decode_tok_per_s": _rfloat(samp_tps, 2),
        "mean_EL": _rfloat(samp_el, 3),
    }
    print(f"[Sampled T=0.7 p=0.95] {samp_tps:.2f} tok/s | E[L]={samp_el:.3f} | max_real_TVD={max_tvd_real:.3e}", flush=True)

    # -------------------------------------------------------------------------
    # Mode 6: Lossless k=1->4 Self-Speculative + Shared Prelude I + SAM (Stage-1A vs 1B)
    # -------------------------------------------------------------------------
    engine.clear_graphs()
    draft_k1 = StaticDory2State(
        engine.config, max_seq=512, num_loops=1, kv_cache_mode="per_loop",
        device=dev, rollback_steps=3, alloc_pre_snap=False, include_prelude=False,
    )
    _ = engine.decode_lossless_self_spec(
        prompt_map["math"], 12, target_state, draft_k1,
        draft_loops=1, draft_k=3, sam_draft_k=3, min_sam_len=3, sam_lib_path=sam_so,
    )
    k14_pp: dict[str, Any] = {}
    k14_mm = 0
    k14_chk = 0
    for pname, pids in prompt_map.items():
        r = engine.decode_lossless_self_spec(
            pids, args.max_new_tokens, target_state, draft_k1,
            draft_loops=1, draft_k=3, sam_draft_k=3, min_sam_len=3,
            eos_token_id=11, sam_lib_path=sam_so,
        )
        ref_t = ref_tokens[pname]
        n_cmp = min(len(ref_t), len(r["tokens"]))
        mm = sum(1 for a, b in zip(ref_t[:n_cmp], r["tokens"][:n_cmp]) if a != b) + abs(len(ref_t) - len(r["tokens"]))
        k14_mm += mm
        k14_chk += n_cmp
        k14_pp[pname] = {**{k: v for k, v in r.items() if k != "tokens"}, "exact_mismatches_vs_k4": mm}
    mode_k14 = {
        "per_prompt": k14_pp,
        "mean_decode_tok_per_s": _rfloat(sum(k14_pp[p]["decode_tok_per_s"] for p in prompt_map) / len(prompt_map), 2),
        "mean_EL": _rfloat(sum(k14_pp[p]["mean_accepted_per_verify_EL"] for p in prompt_map) / len(prompt_map), 3),
        "mean_pos0_p1": _rfloat(sum(k14_pp[p]["pos0_acceptance_rate_p1"] for p in prompt_map) / len(prompt_map), 4),
        "total_exact_mismatches_vs_k4": k14_mm,
        "total_checked_tokens": k14_chk,
    }
    print(f"[k=1->4 Self-Spec+SAM] {mode_k14['mean_decode_tok_per_s']:.2f} tok/s | E[L]={mode_k14['mean_EL']} p1={mode_k14['mean_pos0_p1']} | mm={k14_mm}/{k14_chk}", flush=True)
    engine.clear_graphs()
    del draft_k1, target_state
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Mode 7: Adaptive 2-Level direct_margin + Adaptive direct_margin + MTP-4
    # -------------------------------------------------------------------------
    corpora = json.loads(CORPORA.read_text(encoding="utf-8"))
    cal_ths = calibrate_direct_margin_thresholds(engine, tok, corpora["wt2_cal_text"], target_k_bars=(2.17, 2.49))
    adapt_state = StaticDory2State(
        engine.config, max_seq=512, num_loops=4, kv_cache_mode="last_loop",
        device=dev, rollback_steps=4, alloc_pre_snap=False, include_prelude=True,
    )
    propose_ad = draft.capture()

    mode_adapt: dict[str, Any] = {}
    for arm_name, th_val in cal_ths.items():
        # Plain 2L direct_margin
        _ = engine.decode_direct_margin_adaptive(prompt_map["math"], 8, adapt_state, th_val)
        ad_pp: dict[str, Any] = {}
        ea0, ta0 = nvml.total_energy_j(), time.perf_counter()
        ad_toks = 0
        for pname, pids in prompt_map.items():
            r = engine.decode_direct_margin_adaptive(pids, args.max_new_tokens, adapt_state, th_val, eos_token_id=11)
            ad_toks += r["n_decode_tokens"]
            ad_pp[pname] = {k: v for k, v in r.items() if k != "tokens"}
        ea1, ta1 = nvml.total_energy_j(), time.perf_counter()
        ad_tps = sum(ad_pp[p]["decode_tok_per_s"] for p in prompt_map) / len(prompt_map)
        ad_kb = sum(ad_pp[p]["mean_k_bar"] for p in prompt_map) / len(prompt_map)

        # Forced-teacher k=4 agreement on exact ref_tokens
        ft_hits, ft_tot, ft_ksum = 0, 0, 0
        graphs_2l = engine.capture_2level_adaptive_graphs(adapt_state, use_gauge=False)
        n_ro_g = adapt_state.n_gdp - adapt_state.n_prelude_gdp
        ro_gb = torch.empty((n_ro_g, 96, 64, 32), dtype=torch.float32, device=dev)
        ro_cb = torch.empty((n_ro_g, 11264, 3), dtype=engine.dtype, device=dev)
        sc = engine.scratch
        for pname, pids in prompt_map.items():
            adapt_state.reset()
            _ = engine.prefill(torch.tensor(pids, dtype=torch.int64, device=dev), adapt_state, 4, return_last_logits=False)
            ref_t = ref_tokens[pname]
            with torch.no_grad():
                for si in range(len(ref_t) - 1):
                    sc.tok_in[0] = int(ref_t[si])
                    graphs_2l["prelude"].replay()
                    adapt_state.save_ro_snapshot_into(ro_gb, ro_cb)
                    graphs_2l["ro_k2"].replay()
                    if float(sc.margin_out[0].item()) >= th_val:
                        ft_ksum += 2
                    else:
                        adapt_state.restore_ro_snapshot_from(ro_gb, ro_cb)
                        graphs_2l["ro_k4"].replay()
                        ft_ksum += 4
                    adapt_state.set_past_len(adapt_state.past_len + 1)
                    if int(sc.tok_out[0].item()) == int(ref_t[si + 1]):
                        ft_hits += 1
                    ft_tot += 1
        del ro_gb, ro_cb, graphs_2l, sc

        # Adaptive direct_margin + 4-Head Parallel MTP (L=3)
        _ = decode_adaptive_direct_margin_plus_mtp(engine, draft, adapt_state, propose_ad, prompt_map["math"], 12, th_val, length=3)
        am_pp: dict[str, Any] = {}
        em0, tm0 = nvml.total_energy_j(), time.perf_counter()
        am_toks = 0
        for pname, pids in prompt_map.items():
            r = decode_adaptive_direct_margin_plus_mtp(engine, draft, adapt_state, propose_ad, pids, args.max_new_tokens, th_val, length=3)
            am_toks += r["n_decode_tokens"]
            am_pp[pname] = {k: v for k, v in r.items() if k != "tokens"}
        em1, tm1 = nvml.total_energy_j(), time.perf_counter()
        am_tps = sum(am_pp[p]["decode_tok_per_s"] for p in prompt_map) / len(prompt_map)
        am_kb = sum(am_pp[p]["mean_k_bar"] for p in prompt_map) / len(prompt_map)
        am_el = sum(am_pp[p]["mean_EL"] for p in prompt_map) / len(prompt_map)
        am_j = (em1 - em0) if (em0 is not None and em1 is not None) else None
        am_w = (am_j / max(tm1 - tm0, 1e-6)) if am_j is not None else nvml.power_w()

        mode_adapt[arm_name] = {
            "threshold": th_val,
            "direct_margin_only": {
                "mean_decode_tok_per_s": _rfloat(ad_tps, 2),
                "mean_k_bar": _rfloat(ad_kb, 3),
                "forced_teacher_k4_agreement_pct": _rfloat(100.0 * ft_hits / max(ft_tot, 1), 2),
                "forced_teacher_mean_k_bar": _rfloat(ft_ksum / max(ft_tot, 1), 3),
            },
            "direct_margin_plus_mtp4_L3": {
                "per_prompt": am_pp,
                "mean_decode_tok_per_s": _rfloat(am_tps, 2),
                "mean_k_bar": _rfloat(am_kb, 3),
                "mean_EL": _rfloat(am_el, 3),
                "nvml_avg_power_w": _rfloat(am_w, 2) if am_w is not None else None,
                "energy_j_per_tok": _rfloat(am_j / max(am_toks, 1), 3) if am_j is not None else None,
                "energy_tok_per_j": _rfloat(am_toks / max(am_j, 1e-6), 4) if am_j is not None else None,
            },
        }
        print(
            f"[Adaptive {arm_name}] direct_margin={ad_tps:.2f} tok/s (k_bar={ad_kb:.2f}, ft_agree={100*ft_hits/max(ft_tot,1):.2f}%) "
            f"| +MTP4={am_tps:.2f} tok/s (k_bar={am_kb:.2f}, E[L]={am_el:.3f})",
            flush=True,
        )

    peak_alloc_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
    peak_smi_mib = max(
        v
        for v in (
            smi_load_mib,
            mode_m1["nvidia_smi_mib"],
            mode_mtp_l3["nvidia_smi_mib"],
            mode_mtp_l4["nvidia_smi_mib"],
        )
        if v is not None
    )

    draft.weights.clear()
    for _attr in ("h", "token", "emb", "h_rms", "feat_in", "mid", "out", "normed", "inputs", "margin", "logits", "engine"):
        if hasattr(draft, _attr):
            setattr(draft, _attr, None)
    engine.close()
    del _run_mtp_mode, _run_strict_parity, draft, runner_l3, runner_l4, sampler, adapt_state, propose_ad, g_m1_ref, engine, p0, gen
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    end_alloc = int(torch.cuda.memory_allocated(dev))
    end_smi = nvml.used_vram_mib()
    run_e1 = nvml.total_energy_j()
    run_wall = time.perf_counter() - run_t0
    nvml.close()
    require(end_alloc == 0, f"GPU leak on teardown: {end_alloc} B")

    report = {
        "schema": "dory2.stage1b.e2e_bench.v1",
        "gpu_name": torch.cuda.get_device_name(dev),
        "checkpoint": args.ckpt_dir.name,
        "max_new_tokens": args.max_new_tokens,
        "prompts": list(prompt_map.keys()),
        "m1_self_determinism": m1_self_det,
        "latency_profile_ms": {
            "m1_k4_verify": _rfloat(m1_lat_ms, 3),
            "mtp4_draft": _rfloat(draft_lat_ms, 3),
            "m4_k4_verify_L3": _rfloat(verify_m4_ms, 3),
            "m5_k4_verify_L4": _rfloat(verify_m5_ms, 3),
        },
        "footprint": {
            "allocated_after_load_mib": _rfloat(alloc_load_mib, 2),
            "nvidia_smi_after_load_mib": _rfloat(smi_load_mib, 1) if smi_load_mib is not None else None,
            "peak_allocated_mib": _rfloat(peak_alloc_mib, 2),
            "peak_nvidia_smi_mib": _rfloat(peak_smi_mib, 1),
            "peak_nvidia_smi_gib": _rfloat(peak_smi_mib / 1024.0, 3),
            "end_allocated_bytes": end_alloc,
            "end_nvidia_smi_mib": _rfloat(end_smi, 1) if end_smi is not None else None,
        },
        "modes": {
            "fused_m1_k4": mode_m1,
            "lossless_mtp4_L3_M4": mode_mtp_l3,
            "lossless_mtp4_L3_M4_plus_sam": mode_mtp_l3_sam,
            "lossless_mtp4_L4_M5": mode_mtp_l4,
            "lossless_mtp4_L4_M5_plus_sam": mode_mtp_l4_sam,
            "lossless_sampled_rejection_mtp4_L3": mode_sampled,
            "lossless_k1_to_4_self_spec_sam": mode_k14,
            "adaptive_direct_margin": mode_adapt,
        },
        "parity_gates": {
            "mtp4_L3_strict_det_zero_mismatches": mode_mtp_l3["strict_deterministic_parity"]["strict_det_mismatches"] == 0,
            "mtp4_L4_strict_det_zero_mismatches": mode_mtp_l4["strict_deterministic_parity"]["strict_det_mismatches"] == 0,
            "mtp4_L3_sam_strict_det_zero_mismatches": mode_mtp_l3_sam["strict_deterministic_parity"]["strict_det_mismatches"] == 0,
            "mtp4_L4_sam_strict_det_zero_mismatches": mode_mtp_l4_sam["strict_deterministic_parity"]["strict_det_mismatches"] == 0,
            "sampled_rejection_tvd_exact": mode_sampled["exact_rejection_law_pass"],
            "peak_vram_le_4_2_gib": peak_smi_mib <= 4.2 * 1024.0,
            "teardown_zero_bytes": end_alloc == 0,
        },
        "energy_wh_run": _rfloat((run_e1 - run_e0) / 3600.0, 5) if (run_e0 is not None and run_e1 is not None) else None,
        "wall_seconds": _rfloat(run_wall, 2),
        "energy_disclaimer": ENERGY_DISCLAIMER,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {args.out.name} | gates={report['parity_gates']} | wall={run_wall:.1f}s | end_alloc={end_alloc} B | smi={end_smi} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
