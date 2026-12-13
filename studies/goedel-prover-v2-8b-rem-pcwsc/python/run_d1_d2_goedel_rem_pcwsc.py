#!/usr/bin/env python3
"""Stage D1-D2 Proof-Trajectory REM + 4-Bit PC-WSC+DRQ + FWHT Showdown on Goedel-Prover-V2-8B.

Runs strictly on HF Cloud GPU (a10g-large / l40sx1 / a100-large).
Strictly enforces P1c (ZERO pre-quant WT-NREM ahead of PC-WSC+DRQ).
Evaluates ALL 11 preregistered arms on:
  1. Disjoint held-out verified Pure-Init proof trajectories (test_ppl_96.jsonl):
     exact proof-token NLL/PPL, exact full-vocab KL divergence vs BF16 base, Top-1 match.
  2. Disjoint held-out compiler-rejected proof trajectories (fail_eval):
     pre-norm hidden-state FailAmp gain + compiler-rejected token NLL & contrast margin.
  3. Adversarial embedding perturbation amplification (AdvAmp) on held-out proofs.
  4. Disjoint held-out Pure-Init Lean 4.36.0 test theorems (test_eval_80.jsonl):
     compact JSONL proof candidates exported per arm for 100% exact offline verification
     via local Lean 4.36.0 + `leanchecker --fresh` (literal `[]` axioms, zero heuristics).
  5. Bit-exact `zero_drift` SHA-256 weight restoration check + 10 Hz board-only NVML telemetry.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODEL_ID = "Goedel-LM/Goedel-Prover-V2-8B"
MODEL_REV = "dfd02e6271a58375dfbf3ece0175277cf6b6a89a"

ATTN_LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
MLP_LINEARS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
ALL_LAYER_LINEARS = ATTN_LINEARS + MLP_LINEARS

SITE_TO_LINEARS = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "o": ("self_attn.o_proj",),
    "gateup": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
}
SITE_HOOK_LINEAR = {
    "qkv": "self_attn.q_proj",
    "o": "self_attn.o_proj",
    "gateup": "mlp.gate_proj",
    "down": "mlp.down_proj",
}
SITES_ORDER = ("qkv", "o", "gateup", "down")

NVML_DISCLAIMER = (
    "Board-level GPU power sampled via NVIDIA NVML at 10 Hz during active execution; "
    "excludes host CPU, DRAM, storage, networking, and datacenter PUE overhead."
)

START_MONO = time.monotonic()


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def elapsed_secs() -> float:
    return round(time.monotonic() - START_MONO, 2)


def log(msg: str) -> None:
    print(f"[{utc_now_iso()} | +{elapsed_secs():7.1f}s] {msg}", flush=True)


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def write_sealed_json(path: Path, payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    sha = hashlib.sha256(canonical_json_bytes(clean)).hexdigest()
    clean["receipt_sha256"] = sha
    raw = canonical_json_bytes(clean)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)
    except OSError:
        path.write_bytes(raw)
    return sha


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_host_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return round(float(line.split()[1]) / (1024.0 * 1024.0), 3)
    except OSError:
        pass
    return 0.0


def build_prompt_text(rec: dict[str, Any], mode: str) -> str:
    ctx = str(rec.get("context_trimmed", "")).strip()
    sig = str(rec["statement_signature"]).strip()
    formal_code = f"{ctx}\n\n{sig} := by\n  sorry" if ctx else f"{sig} := by\n  sorry"
    if mode == "mode_direct":
        return (
            "Complete the following Pure-Init Lean 4.36.0 theorem.\n"
            "STRICT RULES:\n"
            "- Pure Lean 4.36.0 `Init` ONLY. Do NOT use `import Mathlib`, `import Aesop`, "
            "`ring`, `linarith`, `nlinarith`, `norm_num`, `positivity`, `aesop`, `Classical`, "
            "`sorry`, `admit`, `axiom`, or `native_decide`.\n"
            "- Allowed core tactics: `rfl`, `simp`, `rw`, `exact`, `apply`, `intro`, `cases`, "
            "`induction`, `omega`, `decide`, `calc`, `have`, `constructor`, `rcases`, `refine`, "
            "`by_cases`, `unfold`, `change`, `congrArg`, `nomatch`, and any lemmas already defined above.\n"
            "- Output a single ```lean4 ... ``` block containing ONLY the completed theorem "
            "with the exact statement signature unchanged.\n\n"
            f"```lean4\n{formal_code}\n```"
        )
    if mode == "mode_think":
        return (
            "Complete the following Lean 4 code:\n\n"
            f"```lean4\n{formal_code}\n```\n\n"
            "IMPORTANT ENVIRONMENT CONSTRAINT: This file compiles under Pure Lean 4.36.0 `Init` ONLY "
            "(no Mathlib, no Aesop, no `ring`/`linarith`/`norm_num`/`nlinarith`/`positivity`, "
            "no `Classical`, no `sorry`/`axiom`/`native_decide`). Use only core `Init` tactics "
            "(`rfl`, `simp`, `rw`, `exact`, `apply`, `intro`, `cases`, `induction`, `omega`, `decide`, "
            "`calc`, `have`, `constructor`, `rcases`, `refine`, `by_cases`, `unfold`) and helper lemmas "
            "shown in the context.\n\n"
            "Before producing the final Lean 4 code block, write a brief, concise proof plan "
            "(at most 8 short sentences), then emit the final completed theorem inside ```lean4 ... ``` "
            "preserving the exact statement signature."
        )
    raise ValueError(f"Unknown prompt mode: {mode!r}")


def format_verified_trajectory(rec: dict[str, Any]) -> str:
    ctx = str(rec.get("context_trimmed", "")).strip()
    sig = str(rec["statement_signature"]).strip()
    body = str(rec.get("proof_body_canonical", "")).strip()
    if ctx:
        return f"{ctx}\n\n{sig} := by\n{body}\n"
    return f"{sig} := by\n{body}\n"


def format_failure_trajectory(rec: dict[str, Any]) -> str:
    sig = str(rec.get("statement_signature", "")).strip()
    cand = str(rec.get("extracted_candidate", "")).strip()
    raw = str(rec.get("raw_text", "")).strip()
    body = cand if cand else raw
    if sig and sig not in body:
        return f"{sig} := by\n{body}\n"
    return body + "\n"


def split_failures_deterministic(
    fail_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic 50/50 split by theorem record_id hash (zero theorem overlap)."""
    by_rid: dict[str, list[dict[str, Any]]] = {}
    for r in fail_records:
        by_rid.setdefault(str(r["record_id"]), []).append(r)
    rids_sorted = sorted(
        by_rid.keys(),
        key=lambda rid: hashlib.sha256(f"fail_split_v1:{rid}".encode("utf-8")).hexdigest(),
    )
    mid = max(1, len(rids_sorted) // 2)
    cal_rids = set(rids_sorted[:mid])
    eval_rids = set(rids_sorted[mid:])
    if not eval_rids and len(rids_sorted) >= 2:
        last = rids_sorted[-1]
        cal_rids.discard(last)
        eval_rids.add(last)
    fail_cal = [r for r in fail_records if str(r["record_id"]) in cal_rids]
    fail_eval = [r for r in fail_records if str(r["record_id"]) in eval_rids]
    return fail_cal, fail_eval


class NVMLPowerMonitor:
    """10 Hz background GPU board power & VRAM sampler via pynvml."""

    def __init__(self, device_index: int = 0, sample_hz: float = 10.0) -> None:
        self.device_index = device_index
        self.interval = 1.0 / sample_hz
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._samples: list[tuple[float, float, float]] = []
        self._thread: threading.Thread | None = None
        self.available = False
        self.error: str | None = None
        self.gpu_name = "unknown"
        self.driver_version = "unknown"
        self.vram_total_gib = 0.0
        self.total_tokens_processed = 0
        self._nvml: Any = None
        self._handle: Any = None

    def start(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            drv = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(drv, bytes):
                drv = drv.decode("utf-8", errors="replace")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            self._nvml = pynvml
            self._handle = handle
            self.gpu_name = str(name)
            self.driver_version = str(drv)
            self.vram_total_gib = round(float(mem.total) / (1024.0 ** 3), 3)
            self.available = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception as exc:
            self.available = False
            self.error = f"{type(exc).__name__}: {exc}"

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                t = time.monotonic()
                p_mw = self._nvml.nvmlDeviceGetPowerUsage(self._handle)
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                with self._lock:
                    self._samples.append((t, float(p_mw) / 1000.0, float(mem.used) / (1024.0 ** 3)))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def add_tokens(self, n_tokens: int) -> None:
        with self._lock:
            self.total_tokens_processed += int(n_tokens)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            samples = list(self._samples)
            toks = int(self.total_tokens_processed)
        peak_torch_gib = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                peak_torch_gib = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3)
        except Exception:
            pass
        if self.available and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        if not self.available or len(samples) < 2:
            return {
                "nvml_available": self.available,
                "nvml_error": self.error,
                "gpu_name": self.gpu_name,
                "driver_version": self.driver_version,
                "vram_total_gib": self.vram_total_gib,
                "peak_vram_torch_gib": peak_torch_gib,
                "nvml_samples": len(samples),
                "total_tokens_processed": toks,
                "nvml_methodology_disclaimer": NVML_DISCLAIMER,
            }
        energy_j = 0.0
        peak_w = 0.0
        peak_mem = 0.0
        for i in range(len(samples)):
            if samples[i][1] > peak_w:
                peak_w = samples[i][1]
            if samples[i][2] > peak_mem:
                peak_mem = samples[i][2]
            if i > 0:
                dt = samples[i][0] - samples[i - 1][0]
                energy_j += 0.5 * (samples[i - 1][1] + samples[i][1]) * dt
        wall_s = samples[-1][0] - samples[0][0]
        energy_wh = energy_j / 3600.0
        avg_w = energy_j / max(wall_s, 1e-6)
        j_per_tok = energy_j / max(toks, 1) if toks > 0 else None
        tok_per_j = toks / max(energy_j, 1e-9) if toks > 0 else None
        return {
            "nvml_available": True,
            "gpu_name": self.gpu_name,
            "driver_version": self.driver_version,
            "vram_total_gib": self.vram_total_gib,
            "nvml_samples": len(samples),
            "nvml_wall_secs": round(wall_s, 2),
            "nvml_avg_power_w": round(avg_w, 3),
            "nvml_peak_power_w": round(peak_w, 3),
            "energy_j_run": round(energy_j, 3),
            "energy_wh_run": round(energy_wh, 5),
            "total_tokens_processed": toks,
            "energy_j_per_tok": round(j_per_tok, 6) if j_per_tok is not None else None,
            "energy_tok_per_j": round(tok_per_j, 6) if tok_per_j is not None else None,
            "peak_vram_nvml_gib": round(peak_mem, 3),
            "peak_vram_torch_gib": peak_torch_gib,
            "nvml_methodology_disclaimer": NVML_DISCLAIMER,
        }


def run_cpu_selftest() -> None:
    """Pure-Python stdlib selftest (0 torch import, <20 MiB RAM locally)."""
    # Exact Sylvester Hadamard Q_8 check in pure Python floats
    h = [[1.0]]
    while len(h) < 8:
        n = len(h)
        h = [row + row for row in h] + [row + [-x for x in row] for row in h]
    inv_s = 1.0 / math.sqrt(8.0)
    q = [[x * inv_s for x in row] for row in h]
    for i in range(8):
        for j in range(8):
            dot = sum(q[k][i] * q[k][j] for k in range(8))
            target = 1.0 if i == j else 0.0
            require(abs(dot - target) < 1e-12, f"Hadamard orthogonality failed at ({i},{j}): {dot}")
            require(abs(q[i][j] - q[j][i]) < 1e-12, "Hadamard symmetry failed")

    fake_fails = [{"record_id": f"rid_{i}", "raw_text": "x"} for i in range(10)]
    fc, fe = split_failures_deterministic(fake_fails)
    c_ids = {r["record_id"] for r in fc}
    e_ids = {r["record_id"] for r in fe}
    require(len(c_ids) == 5 and len(e_ids) == 5 and len(c_ids & e_ids) == 0, "Failure split overlap!")

    rec = {
        "record_id": "abc",
        "statement_signature": "theorem demo (n : Nat) : n + 0 = n",
        "context_trimmed": "namespace Demo",
        "proof_body_canonical": "  rfl",
    }
    require("Pure Lean 4.36.0" in build_prompt_text(rec, "mode_direct"), "mode_direct prompt check failed")
    require("Pure Lean 4.36.0" in build_prompt_text(rec, "mode_think"), "mode_think prompt check failed")
    require("rfl" in format_verified_trajectory(rec), "verified trajectory format failed")
    print("CPU_SELFTEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--cal-file", type=Path)
    ap.add_argument("--fail-file", type=Path)
    ap.add_argument("--test-ppl-file", type=Path)
    ap.add_argument("--test-eval-file", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/goedel_rem_pcwsc_work"))
    ap.add_argument("--prereg-sha256", type=str, default="")
    ap.add_argument("--d0-meta-sha256", type=str, default="")
    ap.add_argument("--prompt-mode", type=str, default="mode_direct", choices=("mode_direct", "mode_think"))
    ap.add_argument("--k-eval", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--eval-bs", type=int, default=32)
    ap.add_argument("--cal-max-len", type=int, default=512)
    ap.add_argument("--fail-max-len", type=int, default=512)
    ap.add_argument("--fail-max-tokens", type=int, default=4096)
    ap.add_argument("--layers-per-chunk", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-existing", action="store_true")
    ap.add_argument("--deadline-secs", type=float, default=0.0)
    ap.add_argument("--snapshot-disk", action="store_true")
    ap.add_argument("--cpu-h-acc", action="store_true")
    ap.add_argument("--only-arms", type=str, default="")
    args = ap.parse_args()

    if args.cpu_selftest:
        run_cpu_selftest()
        return

    for req_name, req_path in (
        ("--cal-file", args.cal_file),
        ("--fail-file", args.fail_file),
        ("--test-ppl-file", args.test_ppl_file),
        ("--test-eval-file", args.test_eval_file),
    ):
        require(req_path is not None and req_path.is_file(), f"Missing {req_name}: {req_path}")
    require(args.out_dir is not None, "Missing --out-dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(args.work_dir, ignore_errors=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require(torch.cuda.is_available(), "CUDA GPU is required for Stage D1-D2")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    _ = torch.zeros(1, device=device)
    torch.cuda.reset_peak_memory_stats(0)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    if args.layers_per_chunk > 0:
        layers_per_chunk = args.layers_per_chunk
    elif total_vram_gib >= 70.0:
        layers_per_chunk = 12
    elif total_vram_gib >= 40.0:
        layers_per_chunk = 6
    else:
        layers_per_chunk = 2
    log(
        f"GPU={torch.cuda.get_device_name(0)} ({total_vram_gib:.1f} GiB VRAM), "
        f"host_mem_avail={get_host_mem_available_gib():.1f} GiB, layers_per_chunk={layers_per_chunk}"
    )

    # ------------------------------------------------------------------
    # Exact Tensor / Quantization / FWHT / REM Helpers
    # ------------------------------------------------------------------
    def get_sub(layer: nn.Module, rel: str) -> nn.Linear:
        cur: Any = layer
        for part in rel.split("."):
            cur = getattr(cur, part)
        require(isinstance(cur, nn.Linear), f"Expected nn.Linear at {rel}")
        return cur

    def sha256_decoder_linears(model: nn.Module) -> str:
        h = hashlib.sha256()
        for l_idx, layer in enumerate(model.model.layers):
            for rel in ALL_LAYER_LINEARS:
                w = get_sub(layer, rel).weight.detach().to("cpu").contiguous()
                h.update(f"L{l_idx}:{rel}:{tuple(w.shape)}:{w.dtype}".encode("utf-8"))
                h.update(memoryview(w.view(torch.uint8).numpy()))
        return h.hexdigest()

    def build_hadamard_block(block_size: int = 128, dev: torch.device = device) -> torch.Tensor:
        require(block_size > 0 and (block_size & (block_size - 1)) == 0, "block_size must be power of 2")
        h = torch.ones((1, 1), dtype=torch.float32, device=dev)
        while h.shape[0] < block_size:
            top = torch.cat([h, h], dim=1)
            bot = torch.cat([h, -h], dim=1)
            h = torch.cat([top, bot], dim=0)
        q = h / math.sqrt(float(block_size))
        err_orth = float((torch.matmul(q.t(), q) - torch.eye(block_size, device=dev)).abs().max().item())
        err_sym = float((q - q.t()).abs().max().item())
        require(err_orth < 1e-5 and err_sym < 1e-6, f"Hadamard verification failed: orth={err_orth}, sym={err_sym}")
        return q

    q128 = build_hadamard_block(128, device)

    def apply_block_hadamard_right(w: torch.Tensor, q_blk: torch.Tensor) -> torch.Tensor:
        """Compute W @ Q where Q = block_diag(q_blk, ..., q_blk)."""
        rows, cols = int(w.shape[0]), int(w.shape[1])
        b = int(q_blk.shape[0])
        require(cols % b == 0, f"cols={cols} not divisible by Hadamard block {b}")
        wf = w.detach().float().reshape(rows, cols // b, b)
        out = torch.matmul(wf, q_blk)
        return out.reshape(rows, cols)

    def apply_block_hadamard_congruence(h_mat: torch.Tensor, q_blk: torch.Tensor) -> torch.Tensor:
        """Compute exact Q^T H Q for block-diagonal symmetric orthogonal Q."""
        cols = int(h_mat.shape[0])
        b = int(q_blk.shape[0])
        nb = cols // b
        require(cols % b == 0, f"cols={cols} not divisible by Hadamard block {b}")
        # Right multiply: H @ Q
        tmp = torch.matmul(h_mat.float().reshape(cols, nb, b), q_blk).reshape(cols, cols)
        # Left multiply: Q^T @ (H Q) = ((H Q)^T @ Q)^T since Q^T = Q
        out = torch.matmul(tmp.t().contiguous().reshape(cols, nb, b), q_blk).reshape(cols, cols).t().contiguous()
        return 0.5 * (out + out.t())

    def pack_sym4(q_deq: torch.Tensor, scales: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
        rows, cols = int(q_deq.shape[0]), int(q_deq.shape[1])
        require(cols % 2 == 0 and cols % group_size == 0, f"Bad cols={cols}")
        sc_fp16 = scales.to(torch.float16)
        sc_f = sc_fp16.float().repeat_interleave(group_size, dim=1)[:, :cols]
        q_int = torch.round(q_deq.float() / sc_f).clamp(-7, 7).to(torch.int16)
        u4 = (q_int + 8).to(torch.uint8)
        packed = (u4[:, 0::2] | (u4[:, 1::2] << 4)).contiguous().to("cpu")
        return packed, sc_fp16.contiguous().to("cpu")

    def unpack_sym4(
        packed: torch.Tensor,
        scales_fp16: torch.Tensor,
        group_size: int,
        dev: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        p = packed.to(device=dev)
        rows, half_cols = int(p.shape[0]), int(p.shape[1])
        cols = half_cols * 2
        lo = (p & 0x0F).to(torch.int16) - 8
        hi = ((p >> 4) & 0x0F).to(torch.int16) - 8
        q_int = torch.empty((rows, cols), dtype=torch.float32, device=dev)
        q_int[:, 0::2] = lo.float()
        q_int[:, 1::2] = hi.float()
        sc_f = scales_fp16.to(device=dev, dtype=torch.float32).repeat_interleave(group_size, dim=1)[:, :cols]
        return (q_int * sc_f).to(dtype)

    def pack_triu_fp32(h_mat: torch.Tensor) -> torch.Tensor:
        d = int(h_mat.shape[0])
        h_sym = 0.5 * (h_mat.float() + h_mat.float().t())
        idx = torch.triu_indices(d, d, device=h_sym.device)
        return h_sym[idx[0], idx[1]].to(dtype=torch.float32, device="cpu").contiguous()

    triu_idx_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def unpack_triu_fp32(vec: torch.Tensor, d: int, dev: torch.device) -> torch.Tensor:
        if d not in triu_idx_cache:
            ti = torch.triu_indices(d, d, device=dev)
            triu_idx_cache[d] = (ti[0], ti[1])
        r_i, c_i = triu_idx_cache[d]
        h = torch.zeros((d, d), dtype=torch.float32, device=dev)
        v = vec.to(device=dev, dtype=torch.float32)
        h[r_i, c_i] = v
        h[c_i, r_i] = v
        return h

    def rtn_sym4(w: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
        wf = w.detach().float()
        rows, cols = wf.shape
        wg = wf.reshape(rows, cols // group_size, group_size)
        sc = (wg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8).to(torch.float16).float().clamp_min(1e-7)
        q = torch.round(wg / sc).clamp(-7.0, 7.0)
        return (q * sc).reshape(rows, cols).to(w.dtype), sc.squeeze(-1)

    def build_pcwsc_chol(hessian: torch.Tensor, a_rel: float = 0.15) -> tuple[torch.Tensor, float]:
        cols = int(hessian.shape[0])
        h = 0.5 * (hessian.float() + hessian.float().t())
        mean_diag = float(torch.diag(h).mean().item())
        require(math.isfinite(mean_diag) and mean_diag > 1e-12, f"Bad Hessian mean_diag={mean_diag}")
        ridge = a_rel * mean_diag
        idx = torch.arange(cols, device=h.device)
        for mult in (1.0, 2.0, 10.0, 50.0):
            try:
                hd = h.clone()
                hd[idx, idx] += mult * ridge
                l_mat = torch.linalg.cholesky(hd)
                h_inv = torch.cholesky_inverse(l_mat)
                chol = torch.linalg.cholesky(h_inv, upper=True)
                return chol, mult * a_rel
            except RuntimeError:
                continue
        raise RuntimeError("Cholesky failed even at 50x ridge")

    def pcwsc_sym4_from_chol(
        w: torch.Tensor, chol: torch.Tensor, group_size: int = 128
    ) -> tuple[torch.Tensor, torch.Tensor]:
        wf = w.detach().float().clone()
        rows, cols = wf.shape
        q_out = torch.empty_like(wf)
        scales = torch.empty((rows, cols // group_size), dtype=torch.float32, device=w.device)
        for i1 in range(0, cols, group_size):
            i2 = i1 + group_size
            cnt = i2 - i1
            w_blk_t = wf[:, i1:i2].t().contiguous()
            q_blk_t = torch.empty_like(w_blk_t)
            err_blk_t = torch.empty_like(w_blk_t)
            hinv_blk = chol[i1:i2, i1:i2]
            hinv_diag_list = torch.diag(hinv_blk).tolist()
            sc = (
                (w_blk_t.abs().amax(dim=0) / 7.0)
                .clamp_min(1e-8)
                .to(torch.float16)
                .float()
                .clamp_min(1e-7)
            )
            scales[:, i1 // group_size] = sc
            inv_sc = 1.0 / sc
            for j in range(cnt):
                wj = w_blk_t[j]
                qj = torch.round(wj * inv_sc).clamp_(-7.0, 7.0).mul_(sc)
                q_blk_t[j] = qj
                d = float(hinv_diag_list[j])
                if abs(d) < 1e-8:
                    d = 1e-8 if d >= 0.0 else -1e-8
                err = (wj - qj).mul_(1.0 / d)
                err_blk_t[j] = err
                if j + 1 < cnt:
                    w_blk_t[j + 1 :].addr_(hinv_blk[j, j + 1 :], err, alpha=-1.0)
            q_out[:, i1:i2] = q_blk_t.t()
            if i2 < cols:
                wf[:, i2:].addmm_(err_blk_t.t(), chol[i1:i2, i2:], beta=1.0, alpha=-1.0)
        return q_out.to(w.dtype), scales

    def build_tikhonov_inv(hessian: torch.Tensor, beta: float = 0.10) -> tuple[torch.Tensor, torch.Tensor]:
        cols = int(hessian.shape[0])
        h = 0.5 * (hessian.float() + hessian.float().t())
        mean_diag = float(torch.diag(h).mean().item())
        h_norm = h / max(mean_diag, 1e-12)
        idx = torch.arange(cols, device=h.device)
        eye = torch.eye(cols, dtype=torch.float32, device=h.device)
        for b_eff in (beta, max(beta, 0.25), 0.50):
            try:
                c_mat = (1.0 - b_eff) * h_norm
                c_mat[idx, idx] += b_eff
                l_c = torch.linalg.cholesky(c_mat)
                l_c_inv = torch.linalg.solve_triangular(l_c, eye, upper=False)
                return h_norm, l_c_inv
            except RuntimeError:
                continue
        raise RuntimeError("Tikhonov Cholesky failed even at beta=0.50")

    def rayleigh_gemm(delta: torch.Tensor, l_c_inv: torch.Tensor, n_iter: int = 14) -> tuple[float, torch.Tensor]:
        cols = int(l_c_inv.shape[0])
        z = torch.ones((cols, 1), dtype=delta.dtype, device=delta.device)
        z = z / z.norm().clamp_min(1e-12)
        lt = l_c_inv.t()
        for _ in range(n_iter):
            u = torch.matmul(lt, z)
            p = torch.matmul(delta, u)
            p = p / p.norm().clamp_min(1e-12)
            z = torch.matmul(l_c_inv, torch.matmul(delta.t(), p))
            z = z / z.norm().clamp_min(1e-12)
        u = torch.matmul(lt, z).squeeze(1)
        du = torch.matmul(delta, u)
        return float(torch.dot(du, du).item()), u

    def rayleigh_batched_sparse(
        d_cur: torch.Tensor,
        l_c_inv: torch.Tensor,
        cands: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        n_iter: int = 12,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = len(cands)
        cols = int(l_c_inv.shape[0])
        z = torch.ones((cols, k), dtype=d_cur.dtype, device=d_cur.device)
        z = z / z.norm(dim=0, keepdim=True).clamp_min(1e-12)
        lt = l_c_inv.t()
        for _ in range(n_iter):
            u = torch.matmul(lt, z)
            p = torch.matmul(d_cur, u)
            for idx, (sel, c1, s1, psel, c2, s2) in enumerate(cands):
                p[:, idx].index_add_(0, sel, s1 * u[c1, idx])
                if psel.numel() > 0:
                    p[:, idx].index_add_(0, psel, s2 * u[c2, idx])
            p = p / p.norm(dim=0, keepdim=True).clamp_min(1e-12)
            rhs = torch.matmul(d_cur.t(), p)
            for idx, (sel, c1, s1, psel, c2, s2) in enumerate(cands):
                rhs[:, idx].scatter_add_(0, c1, s1 * p[sel, idx])
                if psel.numel() > 0:
                    rhs[:, idx].scatter_add_(0, c2, s2 * p[psel, idx])
            z = torch.matmul(l_c_inv, rhs)
            z = z / z.norm(dim=0, keepdim=True).clamp_min(1e-12)
        u = torch.matmul(lt, z)
        p = torch.matmul(d_cur, u)
        for idx, (sel, c1, s1, psel, c2, s2) in enumerate(cands):
            p[:, idx].index_add_(0, sel, s1 * u[c1, idx])
            if psel.numel() > 0:
                p[:, idx].index_add_(0, psel, s2 * u[c2, idx])
        return torch.sum(p * p, dim=0), u

    def drq_refine_sym4(
        w: torch.Tensor,
        q_init: torch.Tensor,
        scales: torch.Tensor,
        h_norm: torch.Tensor,
        l_c_inv: torch.Tensor,
        group_size: int = 128,
        alpha: float = 0.30,
        max_rounds: int = 3,
        max_cal_inc: float = 0.03,
        top_k: int = 8,
    ) -> torch.Tensor:
        wf = w.detach().float()
        rows, cols = wf.shape
        sc_full = scales.repeat_interleave(group_size, dim=1)[:, :cols]
        q_cur = torch.round(q_init.detach().float() / sc_full).clamp(-7.0, 7.0) * sc_full
        h_diag = torch.diag(h_norm)
        d0 = q_cur - wf
        dh_cur = torch.matmul(d0, h_norm)
        l0 = float(torch.sum(dh_cur * d0).item())
        lam0, u_cur = rayleigh_gemm(d0, l_c_inv, n_iter=12)
        l_cur, lam_cur, obj_cur = l0, lam0, l0 + alpha * lam0
        tri_a, tri_b = torch.triu_indices(top_k, top_k, offset=1, device=wf.device)
        r_arange = torch.arange(rows, device=wf.device)
        for rd in range(max_rounds):
            d_cur = q_cur - wf
            if rd > 0:
                dh_cur = torch.matmul(d_cur, h_norm)
            du = torch.matmul(d_cur, u_cur)
            grad = dh_cur + alpha * torch.outer(du, u_cur)
            a_col = h_diag + alpha * (u_cur * u_cur)
            q_int = torch.round(q_cur / sc_full)
            vp = (q_int + 1.0) <= 7.0001
            vm = (q_int - 1.0) >= -7.0001
            a_sc_sq = a_col.unsqueeze(0) * (sc_full * sc_full)
            two_g_sc = 2.0 * grad * sc_full
            dj_p = torch.where(vp, two_g_sc + a_sc_sq, torch.full_like(two_g_sc, 1e30))
            dj_m = torch.where(vm, -two_g_sc + a_sc_sq, torch.full_like(two_g_sc, 1e30))
            take_p = dj_p <= dj_m
            dj_best = torch.where(take_p, dj_p, dj_m)
            step_best = torch.where(take_p, sc_full, -sc_full)
            top_vals, top_cols = torch.topk(-dj_best, k=top_k, dim=1)
            top_dj = -top_vals
            top_step = torch.gather(step_best, 1, top_cols)
            ca, cb = top_cols[:, tri_a], top_cols[:, tri_b]
            sa, sb = top_step[:, tri_a], top_step[:, tri_b]
            u_top = u_cur[top_cols]
            cross = h_norm[ca, cb] + alpha * u_top[:, tri_a] * u_top[:, tri_b]
            pair_decs = -(top_dj[:, tri_a] + top_dj[:, tri_b] + 2.0 * cross * sa * sb)
            max_pdec, max_pidx = pair_decs.max(dim=1)
            s_dec = -top_dj[:, 0]
            use_p = max_pdec > s_dec
            best_dec = torch.where(use_p, max_pdec, s_dec)
            best_c1 = torch.where(use_p, ca[r_arange, max_pidx], top_cols[:, 0])
            best_s1 = torch.where(use_p, sa[r_arange, max_pidx], top_step[:, 0])
            best_c2 = torch.where(use_p, cb[r_arange, max_pidx], torch.zeros(rows, dtype=torch.long, device=wf.device))
            best_s2 = torch.where(use_p, sb[r_arange, max_pidx], torch.zeros(rows, dtype=wf.dtype, device=wf.device))
            pos_rows = torch.nonzero(best_dec > 0.0, as_tuple=False).squeeze(1)
            if pos_rows.numel() == 0:
                break
            ranked_rows = pos_rows[torch.argsort(best_dec[pos_rows], descending=True)]
            c1_r, s1_r, isp_r = best_c1[ranked_rows], best_s1[ranked_rows], use_p[ranked_rows]
            c2_r, s2_r = best_c2[ranked_rows], best_s2[ranked_rows]
            dl_cal = 2.0 * dh_cur[ranked_rows, c1_r] * s1_r + h_diag[c1_r] * (s1_r * s1_r)
            if bool(isp_r.any().item()):
                dl_ex = (
                    2.0 * dh_cur[ranked_rows, c2_r] * s2_r
                    + h_diag[c2_r] * (s2_r * s2_r)
                    + 2.0 * h_norm[c1_r, c2_r] * s1_r * s2_r
                )
                dl_cal = torch.where(isp_r, dl_cal + dl_ex, dl_cal)
            cum_dl = torch.cumsum(dl_cal.double(), dim=0)
            n_pos = int(ranked_rows.numel())
            cands = []
            cmeta = []
            seen: set[int] = set()
            for frac in (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0):
                cnt = max(1, int(round(frac * n_pos)))
                if cnt in seen:
                    continue
                seen.add(cnt)
                l_c = l_cur + float(cum_dl[cnt - 1].item())
                if l_c > l0 * (1.0 + max_cal_inc):
                    continue
                sel = ranked_rows[:cnt]
                psel = sel[use_p[sel]]
                cands.append((sel, best_c1[sel], best_s1[sel], psel, best_c2[psel], best_s2[psel]))
                cmeta.append((cnt, l_c))
            if not cands:
                break
            lams, us = rayleigh_batched_sparse(d_cur, l_c_inv, cands, n_iter=12)
            best_i = -1
            best_obj = obj_cur
            for idx, (_cnt, l_c) in enumerate(cmeta):
                obj_t = l_c + alpha * float(lams[idx].item())
                if obj_t < best_obj:
                    best_obj = obj_t
                    best_i = idx
            if best_i < 0:
                break
            sel, c1, s1, psel, c2, s2 = cands[best_i]
            q_cur[sel, c1] += s1
            if psel.numel() > 0:
                q_cur[psel, c2] += s2
            l_cur = cmeta[best_i][1]
            lam_cur = float(lams[best_i].item())
            obj_cur = best_obj
            u_cur = us[:, best_i]
        return q_cur.to(w.dtype)

    def compute_protected_subspace(hessian: torch.Tensor, rank: int, seed_int: int) -> tuple[torch.Tensor, float]:
        h_sym = 0.5 * (hessian.float() + hessian.float().t())
        d = int(h_sym.shape[0])
        r_use = min(int(rank), d - 64)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed_int))
        omega = torch.randn((d, r_use), generator=gen, dtype=torch.float32).to(h_sym.device)
        q, _ = torch.linalg.qr(torch.matmul(h_sym, omega), mode="reduced")
        for _ in range(2):
            q, _ = torch.linalg.qr(torch.matmul(h_sym, q), mode="reduced")
        tr_tot = float(torch.diag(h_sym).double().sum().item())
        tr_cap = float(torch.sum(q * torch.matmul(h_sym, q)).double().item())
        return q, min(1.0, max(0.0, tr_cap / max(tr_tot, 1e-12)))

    def extract_rem_subspace(
        x_fail: torch.Tensor,
        u_t: torch.Tensor,
        hessian: torch.Tensor,
        max_k: int = 64,
        seed_int: int = 12345,
    ) -> dict[str, Any]:
        n_tok, d = int(x_fail.shape[0]), int(x_fail.shape[1])
        ut = u_t.to(device=x_fail.device, dtype=torch.float32)
        r_perp = d - int(ut.shape[1])
        xc = x_fail.float() - x_fail.float().mean(dim=0, keepdim=True)
        tr_raw = float((xc * xc).sum().double().item() / max(n_tok, 1))
        xp = xc - torch.matmul(torch.matmul(xc, ut), ut.t())
        xp = xp - torch.matmul(torch.matmul(xp, ut), ut.t())
        tr_perp = float((xp * xp).sum().double().item() / max(n_tok, 1))
        perp_frac = tr_perp / max(tr_raw, 1e-12)

        p_dim = min(r_perp, n_tok, max_k + 48)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed_int))
        g0 = torch.randn((d, p_dim), generator=gen, dtype=torch.float32).to(x_fail.device)
        g0 = g0 - torch.matmul(ut, torch.matmul(ut.t(), g0))
        q, _ = torch.linalg.qr(g0, mode="reduced")
        for _ in range(6):
            z = torch.matmul(xp.t(), torch.matmul(xp, q))
            z = z - torch.matmul(ut, torch.matmul(ut.t(), z))
            q, _ = torch.linalg.qr(z, mode="reduced")

        bm = torch.matmul(xp, q)
        ss = torch.matmul(bm.t(), bm) / float(max(n_tok, 1))
        ss = 0.5 * (ss + ss.t())
        evals_a, evecs_a = torch.linalg.eigh(ss)
        evals = torch.flip(evals_a, dims=[0]).clamp_min(0.0)
        evecs = torch.flip(evecs_a, dims=[1])
        lam_th = max(1e-10, float(evals[0].item()) * 1e-7) if evals.numel() > 0 else 1e-10
        n_pos = int((evals > lam_th).sum().item())
        k_eff = min(max_k, r_perp, n_pos)
        require(k_eff >= 16, f"REM k_eff={k_eff} < 16")

        vr = torch.matmul(q, evecs[:, :k_eff])
        vr = vr - torch.matmul(ut, torch.matmul(ut.t(), vr))
        v_rem, _ = torch.linalg.qr(vr, mode="reduced")
        v_rem = v_rem - torch.matmul(ut, torch.matmul(ut.t(), v_rem))
        v_rem, _ = torch.linalg.qr(v_rem, mode="reduced")

        orth_leak = float(torch.matmul(ut.t(), v_rem).abs().max().item())
        gram_err = float((torch.matmul(v_rem.t(), v_rem) - torch.eye(k_eff, device=x_fail.device)).abs().max().item())

        gr = torch.randn((d, k_eff), generator=gen, dtype=torch.float32).to(x_fail.device)
        gr = gr - torch.matmul(ut, torch.matmul(ut.t(), gr))
        v_rand_rem, _ = torch.linalg.qr(gr, mode="reduced")
        v_rand_rem = v_rand_rem - torch.matmul(ut, torch.matmul(ut.t(), v_rand_rem))
        v_rand_rem, _ = torch.linalg.qr(v_rand_rem, mode="reduced")
        rand_orth_leak = float(torch.matmul(ut.t(), v_rand_rem).abs().max().item())

        graw = torch.randn((d, k_eff), generator=gen, dtype=torch.float32).to(x_fail.device)
        v_rand_raw, _ = torch.linalg.qr(graw, mode="reduced")

        h_sym = 0.5 * (hessian.float() + hessian.float().t())
        tr_h = max(float(torch.diag(h_sym).double().sum().item()), 1e-12)
        c_rem = float(torch.sum(v_rem * torch.matmul(h_sym, v_rem)).double().item()) / tr_h
        c_rrem = float(torch.sum(v_rand_rem * torch.matmul(h_sym, v_rand_rem)).double().item()) / tr_h
        c_rraw = float(torch.sum(v_rand_raw * torch.matmul(h_sym, v_rand_raw)).double().item()) / tr_h

        tr16 = float(evals[: min(16, k_eff)].double().sum().item()) / max(tr_perp, 1e-12)
        tr64 = float(evals[: min(64, k_eff)].double().sum().item()) / max(tr_perp, 1e-12)
        return {
            "v_rem": v_rem.detach().cpu(),
            "v_rand_rem": v_rand_rem.detach().cpu(),
            "v_rand_raw": v_rand_raw.detach().cpu(),
            "k_eff": k_eff,
            "perp_trace_frac": round(perp_frac, 6),
            "rem_tr_frac_16": round(min(1.0, tr16), 6),
            "rem_tr_frac_64": round(min(1.0, tr64), 6),
            "v_rem_orth_leak": orth_leak,
            "v_rem_gram_err": gram_err,
            "v_rand_rem_orth_leak": rand_orth_leak,
            "cal_energy_leak_rem": c_rem,
            "cal_energy_leak_rand_rem": c_rrem,
            "cal_energy_leak_rand_raw": c_rraw,
        }

    def apply_rem_mat(w: torch.Tensor, v_mat: torch.Tensor, eps: float, k: int = 64) -> torch.Tensor:
        wf = w.detach().float()
        vk = v_mat[:, : min(k, int(v_mat.shape[1]))].to(device=wf.device, dtype=torch.float32)
        return (wf - float(eps) * torch.matmul(torch.matmul(wf, vk), vk.t())).to(w.dtype)

    # ------------------------------------------------------------------
    # Quick On-GPU Math Self-Check (pack/unpack + FWHT invariance)
    # ------------------------------------------------------------------
    with torch.no_grad():
        wt = torch.randn((128, 256), device=device, dtype=torch.bfloat16)
        qt_rtn, sc_rtn = rtn_sym4(wt, 128)
        pk, spk = pack_sym4(qt_rtn, sc_rtn, 128)
        unpk = unpack_sym4(pk, spk, 128, device, torch.bfloat16)
        require(float((qt_rtn.float() - unpk.float()).abs().max().item()) == 0.0, "4-bit pack/unpack not bit-exact!")
        xt = torch.randn((16, 256), device=device, dtype=torch.float32)
        y_direct = torch.matmul(xt, wt.float().t())
        y_rot = torch.matmul(apply_block_hadamard_right(xt, q128), apply_block_hadamard_right(wt.float(), q128).t())
        fwht_check_diff = float((y_direct - y_rot).abs().max().item())
        require(fwht_check_diff < 5e-4, f"FWHT linear invariance check failed: diff={fwht_check_diff}")
    log(f"On-GPU math self-check PASSED (4-bit bit-exact pack/unpack + FWHT exact invariance diff={fwht_check_diff:.2e})")

    # ------------------------------------------------------------------
    # Start 10 Hz NVML Monitor & Load Datasets + Model
    # ------------------------------------------------------------------
    nvml_mon = NVMLPowerMonitor(device_index=0, sample_hz=10.0)
    nvml_mon.start()
    t_all = time.monotonic()

    cal_recs = [json.loads(ln) for ln in args.cal_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    fail_all = [json.loads(ln) for ln in args.fail_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ppl_recs = [json.loads(ln) for ln in args.test_ppl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eval_recs = [json.loads(ln) for ln in args.test_eval_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    fail_cal_recs, fail_eval_recs = split_failures_deterministic(fail_all)
    log(
        f"Data loaded: cal_train={len(cal_recs)}, fail_all={len(fail_all)} "
        f"(fail_cal={len(fail_cal_recs)}, fail_eval={len(fail_eval_recs)}), "
        f"test_ppl={len(ppl_recs)}, test_eval={len(eval_recs)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 151643

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        trust_remote_code=False,
    )
    model.eval()
    model.config.use_cache = True
    num_layers = len(model.model.layers)
    weights_sha_before = sha256_decoder_linears(model)
    log(f"Loaded {MODEL_ID} ({num_layers} layers); weights_sha256_before={weights_sha_before[:16]}")

    # Pristine BF16 snapshot (CPU RAM if >=26 GiB free and not --snapshot-disk, else NVMe per-layer)
    snap_dir = args.work_dir / "bf16_snap"
    snap_in_ram = (not bool(args.snapshot_disk)) and (get_host_mem_available_gib() >= 26.0)
    bf16_ram_snap: dict[str, torch.Tensor] | None = {} if snap_in_ram else None
    if not snap_in_ram:
        snap_dir.mkdir(parents=True, exist_ok=True)
    for l_idx, layer in enumerate(model.model.layers):
        ldict: dict[str, torch.Tensor] = {}
        for rel in ALL_LAYER_LINEARS:
            k = f"layers.{l_idx}.{rel}"
            t_cpu = get_sub(layer, rel).weight.detach().to("cpu").contiguous().clone()
            if bf16_ram_snap is not None:
                bf16_ram_snap[k] = t_cpu
            else:
                ldict[k] = t_cpu
        if bf16_ram_snap is None:
            torch.save(ldict, snap_dir / f"layer_{l_idx:02d}.pt")
    log(f"Pristine BF16 snapshot saved (mode={'cpu_ram' if snap_in_ram else 'nvme_per_layer'})")

    def get_bf16_layer_dict(l_idx: int) -> dict[str, torch.Tensor]:
        if bf16_ram_snap is not None:
            return {f"layers.{l_idx}.{rel}": bf16_ram_snap[f"layers.{l_idx}.{rel}"] for rel in ALL_LAYER_LINEARS}
        return torch.load(snap_dir / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True)

    def restore_bf16(verify_sha: bool = False) -> str:
        with torch.no_grad():
            for l_idx, layer in enumerate(model.model.layers):
                ld = get_bf16_layer_dict(l_idx)
                for rel in ALL_LAYER_LINEARS:
                    lin = get_sub(layer, rel)
                    lin.weight.data.copy_(ld[f"layers.{l_idx}.{rel}"].to(device=device, dtype=lin.weight.dtype))
        if verify_sha:
            got = sha256_decoder_linears(model)
            require(got == weights_sha_before, f"zero_drift FAILED: {got} != {weights_sha_before}")
            return got
        return weights_sha_before

    # ------------------------------------------------------------------
    # Tokenize Fixed Calibration, Fail, PPL, & Adv Probe Tensors
    # ------------------------------------------------------------------
    def tokenize_list(texts: list[str], max_len: int) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for txt in texts:
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if len(ids) < 8:
                continue
            out.append(torch.tensor(ids[:max_len], dtype=torch.long).unsqueeze(0))
        return out

    cal_seqs = tokenize_list([format_verified_trajectory(r) for r in cal_recs], args.cal_max_len)
    fail_cal_seqs = tokenize_list([format_failure_trajectory(r) for r in fail_cal_recs], args.fail_max_len)
    fail_eval_seqs = tokenize_list([format_failure_trajectory(r) for r in fail_eval_recs], args.fail_max_len)
    ppl_seqs = tokenize_list([format_verified_trajectory(r) for r in ppl_recs], args.cal_max_len)
    require(len(cal_seqs) >= 64, f"Too few cal_seqs: {len(cal_seqs)}")
    require(len(fail_cal_seqs) >= 4 and len(fail_eval_seqs) >= 4, "Too few fail sequences")
    require(len(ppl_seqs) >= 64, f"Too few ppl_seqs: {len(ppl_seqs)}")

    # Build fixed-seed adversarial embedding perturbations on first 8 test_ppl sequences
    adv_items: list[dict[str, torch.Tensor]] = []
    gen_adv = torch.Generator(device="cpu")
    gen_adv.manual_seed(args.seed + 777)
    with torch.no_grad():
        emb_mod = model.model.embed_tokens
        for seq in ppl_seqs[:8]:
            e0 = emb_mod(seq.to(device)).detach().float()
            rms = float(torch.sqrt(torch.mean(e0 * e0)).item())
            noise = torch.randn(e0.shape, generator=gen_adv, dtype=torch.float32) * (0.05 * max(rms, 1e-4))
            adv_items.append({"input_ids": seq, "delta_emb": noise.to(torch.bfloat16)})

    # ------------------------------------------------------------------
    # Evaluation Functions (Exact PPL/KLD, FailAmp/AdvAmp, Lean Gen)
    # ------------------------------------------------------------------
    def eval_proof_ppl_kld(
        ref_h_list: list[torch.Tensor] | None = None,
        capture_ref: bool = False,
    ) -> tuple[dict[str, Any], list[torch.Tensor] | None]:
        tot_nll = 0.0
        tot_kld = 0.0
        tot_top1 = 0
        tot_pred = 0
        cap: list[torch.Tensor] | None = [] if capture_ref else None
        with torch.no_grad():
            for idx, seq in enumerate(ppl_seqs):
                inp = seq.to(device)
                out_h = model.model(input_ids=inp, use_cache=False).last_hidden_state
                nvml_mon.add_tokens(int(inp.numel()))
                if capture_ref and cap is not None:
                    cap.append(out_h.detach().to("cpu", dtype=torch.bfloat16))
                logits_q = model.lm_head(out_h).float()[:, :-1, :]
                targets = inp[:, 1:]
                n_tok = int(targets.numel())
                nll = float(F.cross_entropy(logits_q.reshape(-1, logits_q.shape[-1]), targets.reshape(-1), reduction="sum").item())
                tot_nll += nll
                tot_pred += n_tok
                if ref_h_list is not None:
                    h_ref = ref_h_list[idx].to(device=device, dtype=out_h.dtype)
                    logits_r = model.lm_head(h_ref).float()[:, :-1, :]
                    logp_r = F.log_softmax(logits_r, dim=-1)
                    logp_q = F.log_softmax(logits_q, dim=-1)
                    p_r = logp_r.exp()
                    kld = float(torch.sum(p_r * (logp_r - logp_q), dtype=torch.float64).item())
                    tot_kld += max(0.0, kld)
                    tot_top1 += int((logits_q.argmax(dim=-1) == logits_r.argmax(dim=-1)).sum().item())
                    del h_ref, logits_r, logp_r, logp_q, p_r
                del inp, out_h, logits_q
        mean_nll = tot_nll / max(tot_pred, 1)
        return (
            {
                "n_sequences": len(ppl_seqs),
                "n_pred_tokens": tot_pred,
                "test_proof_nll": round(mean_nll, 6),
                "test_proof_ppl": round(float(math.exp(min(mean_nll, 50.0))), 6),
                "test_proof_kld_vs_bf16": round(tot_kld / max(tot_pred, 1), 6) if ref_h_list is not None else 0.0,
                "top1_match_vs_bf16": round(tot_top1 / max(tot_pred, 1), 6) if ref_h_list is not None else 1.0,
            },
            cap,
        )

    def eval_fail_and_adv() -> dict[str, Any]:
        last_layer = model.model.layers[-1]
        emb_mod = model.model.embed_tokens
        fail_last_sq = 0.0
        fail_emb_sq = 0.0
        fail_nll_sum = 0.0
        fail_pred = 0
        with torch.no_grad():
            for seq in fail_eval_seqs:
                inp = seq.to(device)
                e0 = emb_mod(inp).detach().float()
                cap_last: list[torch.Tensor] = []
                hnd = last_layer.register_forward_hook(
                    lambda _m, _i, o: cap_last.append((o[0] if isinstance(o, tuple) else o).detach().float())
                )
                try:
                    out_h = model.model(input_ids=inp, use_cache=False).last_hidden_state
                finally:
                    hnd.remove()
                nvml_mon.add_tokens(int(inp.numel()))
                hl = cap_last[0]
                fail_last_sq += float((hl * hl).sum().double().item())
                fail_emb_sq += float((e0 * e0).sum().double().item())
                logits = model.lm_head(out_h).float()[:, :-1, :]
                targets = inp[:, 1:]
                fail_nll_sum += float(
                    F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum").item()
                )
                fail_pred += int(targets.numel())
                del inp, e0, out_h, hl, logits

            adv_last_diff_sq = 0.0
            adv_norm_diff_sq = 0.0
            adv_inp_sq = 0.0
            for item in adv_items:
                inp = item["input_ids"].to(device)
                e0 = emb_mod(inp).detach()
                de = item["delta_emb"].to(device=device, dtype=e0.dtype)
                cap_c: list[torch.Tensor] = []
                hc = last_layer.register_forward_hook(
                    lambda _m, _i, o: cap_c.append((o[0] if isinstance(o, tuple) else o).detach().float())
                )
                try:
                    nc = model.model(inputs_embeds=e0, use_cache=False).last_hidden_state.detach().float()
                finally:
                    hc.remove()
                cap_p: list[torch.Tensor] = []
                hp = last_layer.register_forward_hook(
                    lambda _m, _i, o: cap_p.append((o[0] if isinstance(o, tuple) else o).detach().float())
                )
                try:
                    np_ = model.model(inputs_embeds=e0 + de, use_cache=False).last_hidden_state.detach().float()
                finally:
                    hp.remove()
                nvml_mon.add_tokens(2 * int(inp.numel()))
                dl = cap_p[0] - cap_c[0]
                dn = np_ - nc
                def_f = de.float()
                adv_last_diff_sq += float((dl * dl).sum().double().item())
                adv_norm_diff_sq += float((dn * dn).sum().double().item())
                adv_inp_sq += float((def_f * def_f).sum().double().item())
                del inp, e0, de, nc, np_, dl, dn

        return {
            "fail_eval_sequences": len(fail_eval_seqs),
            "fail_eval_pred_tokens": fail_pred,
            "fail_amp_gain": round(math.sqrt(fail_last_sq / max(fail_emb_sq, 1e-12)), 6),
            "fail_eval_nll": round(fail_nll_sum / max(fail_pred, 1), 6),
            "adv_amp_prenorm": round(math.sqrt(adv_last_diff_sq / max(adv_inp_sq, 1e-12)), 6),
            "adv_amp_postnorm": round(math.sqrt(adv_norm_diff_sq / max(adv_inp_sq, 1e-12)), 6),
        }

    enable_thinking = args.prompt_mode == "mode_think"
    eval_prompts_raw: list[tuple[int, dict[str, Any], str]] = []
    for idx_r, rec in enumerate(eval_recs):
        msg = [{"role": "user", "content": build_prompt_text(rec, args.prompt_mode)}]
        ptxt = tokenizer.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
        eval_prompts_raw.append((idx_r, rec, ptxt))
    # Sort by prompt length to minimize left-padding waste (zero output approximation; record_id preserved)
    eval_prompts_raw.sort(key=lambda x: (len(x[2]), x[0]))
    eval_recs_ordered = [x[1] for x in eval_prompts_raw]
    eval_prompts_formatted = [x[2] for x in eval_prompts_raw]
    eos_ids = [151645, 151643]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643
    active_gen_bs = [int(args.eval_bs)]

    def generate_lean_candidates_for_arm(
        arm_name: str,
        sample_indices: list[int] | None = None,
        existing_rows: list[dict[str, Any]] | None = None,
        deadline_mono: float | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        t0 = time.monotonic()
        out_rows: list[dict[str, Any]] = list(existing_rows) if existing_rows is not None else []
        tot_prompt_toks = sum(int(r.get("n_prompt_tokens", 0)) for r in out_rows)
        tot_gen_toks = sum(int(r.get("n_gen_tokens", 0)) for r in out_rows)
        trunc_cnt = sum(1 for r in out_rows if r.get("truncated"))
        cand_path = args.out_dir / f"candidates_{arm_name}.jsonl"
        indices = list(range(args.k_eval)) if sample_indices is None else list(sample_indices)
        completed_s: set[int] = {int(r["sample_index"]) for r in out_rows}

        for s_idx in indices:
            if s_idx in completed_s:
                continue
            if deadline_mono is not None and (deadline_mono - time.monotonic()) < 110.0:
                log(f"[{arm_name}] stopping before sample_index={s_idx} to respect soft deadline cleanly")
                break
            is_greedy = s_idx == 0
            seed_s = 2000 + s_idx
            pos = 0
            while pos < len(eval_recs_ordered):
                cur_bs = active_gen_bs[0]
                end = min(pos + cur_bs, len(eval_recs_ordered))
                sub_recs = eval_recs_ordered[pos:end]
                sub_prompts = eval_prompts_formatted[pos:end]
                enc = tokenizer(
                    sub_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1280,
                )
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                in_len = int(input_ids.shape[1])
                ptoks = int(attn_mask.sum().item())

                torch.manual_seed(seed_s)
                torch.cuda.manual_seed_all(seed_s)
                gkw: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "max_new_tokens": int(args.max_new_tokens),
                    "use_cache": True,
                    "pad_token_id": pad_id,
                    "eos_token_id": eos_ids,
                }
                if is_greedy:
                    gkw["do_sample"] = False
                    gkw["temperature"] = None
                    gkw["top_p"] = None
                    gkw["top_k"] = None
                else:
                    gkw["do_sample"] = True
                    gkw["temperature"] = 0.6
                    gkw["top_p"] = 0.95
                    gkw["top_k"] = 20

                try:
                    with torch.no_grad():
                        gen_ids = model.generate(**gkw)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    require(cur_bs > 1, f"OOM even at bs=1 in {arm_name}")
                    active_gen_bs[0] = max(1, cur_bs // 2)
                    log(f"OOM in {arm_name} sample={s_idx}; permanently setting gen batch_size={active_gen_bs[0]}")
                    continue

                new_ids = gen_ids[:, in_len:].detach().cpu()
                b_gen = 0
                for j, rec in enumerate(sub_recs):
                    seq = new_ids[j].tolist()
                    trimmed: list[int] = []
                    hit_eos = False
                    for tid in seq:
                        if tid in eos_ids:
                            hit_eos = True
                            break
                        trimmed.append(int(tid))
                    n_g = len(trimmed)
                    b_gen += n_g
                    tr_f = (not hit_eos) and (n_g >= int(args.max_new_tokens))
                    if tr_f:
                        trunc_cnt += 1
                    out_rows.append(
                        {
                            "arm": arm_name,
                            "mode": args.prompt_mode,
                            "enable_thinking": enable_thinking,
                            "sample_index": s_idx,
                            "seed": seed_s,
                            "greedy": is_greedy,
                            "record_id": rec["record_id"],
                            "module_id": rec["module_id"],
                            "theorem_name": rec["theorem_name"],
                            "n_prompt_tokens": int(attn_mask[j].sum().item()),
                            "n_gen_tokens": n_g,
                            "truncated": tr_f,
                            "raw_text": tokenizer.decode(trimmed, skip_special_tokens=False),
                        }
                    )
                tot_prompt_toks += ptoks
                tot_gen_toks += b_gen
                nvml_mon.add_tokens(ptoks + b_gen)
                del input_ids, attn_mask, gen_ids, new_ids
                pos = end
            completed_s.add(s_idx)

        txt = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in out_rows) + "\n" if out_rows else ""
        if out_rows:
            try:
                tmp_c = cand_path.with_suffix(".jsonl.tmp")
                tmp_c.write_text(txt, encoding="utf-8")
                tmp_c.replace(cand_path)
            except OSError:
                cand_path.write_text(txt, encoding="utf-8")
        csha = hashlib.sha256(txt.encode("utf-8")).hexdigest() if out_rows else ""
        wall = round(time.monotonic() - t0, 2)
        log(
            f"[{arm_name}] generated {len(out_rows)} proofs (k={len(completed_s)}) in {wall}s "
            f"(mean_toks={tot_gen_toks/max(len(out_rows),1):.1f})"
        )
        return (
            {
                "candidates_file": cand_path.name if out_rows else "",
                "candidates_sha256": csha,
                "n_theorems": len(eval_recs),
                "k_eval": len(completed_s),
                "total_completions": len(out_rows),
                "total_prompt_tokens": tot_prompt_toks,
                "total_gen_tokens": tot_gen_toks,
                "mean_gen_tokens": round(tot_gen_toks / max(len(out_rows), 1), 2),
                "truncated_count": trunc_cnt,
                "truncated_rate": round(trunc_cnt / max(len(out_rows), 1), 4),
                "gen_wall_secs": wall,
            },
            out_rows,
        )

    def try_load_existing_arm(arm_name: str) -> dict[str, Any] | None:
        if not args.resume_existing:
            return None
        arm_p = args.out_dir / f"arm_{arm_name}.json"
        cand_p = args.out_dir / f"candidates_{arm_name}.jsonl"
        if not (arm_p.is_file() and cand_p.is_file()):
            return None
        doc = json.loads(arm_p.read_text(encoding="utf-8"))
        csha = sha256_file(cand_p)
        if doc.get("generation", {}).get("candidates_sha256") != csha:
            return None
        log(f"[{arm_name}] RESUMED verified sealed receipt from {arm_p.name} (csha={csha[:12]})")
        return {k: v for k, v in doc.items() if k != "receipt_sha256"}

    # ------------------------------------------------------------------
    # Step 1: Evaluate Arm0_BF16_base + Capture Exact Reference Hidden States
    # ------------------------------------------------------------------
    log("=== Evaluating Arm0_BF16_base ===")
    arm_results: dict[str, dict[str, Any]] = {}
    ppl0, ref_h_list = eval_proof_ppl_kld(ref_h_list=None, capture_ref=True)
    cached0 = try_load_existing_arm("Arm0_BF16_base")
    if cached0 is not None:
        arm_results["Arm0_BF16_base"] = cached0
    else:
        fa0 = eval_fail_and_adv()
        gen0, _ = generate_lean_candidates_for_arm("Arm0_BF16_base")
        arm_results["Arm0_BF16_base"] = {
            "arm": "Arm0_BF16_base",
            "quant_bits": 16,
            "rem_eps": 0.0,
            "ppl_kld": ppl0,
            "fail_adv": fa0,
            "contrast_margin_nll": round(fa0["fail_eval_nll"] - ppl0["test_proof_nll"], 6),
            "generation": gen0,
        }
        write_sealed_json(args.out_dir / "arm_Arm0_BF16_base.json", arm_results["Arm0_BF16_base"])
        log(
            f"Arm0_BF16_base: PPL={ppl0['test_proof_ppl']} FailAmp={fa0['fail_amp_gain']} "
            f"AdvAmp={fa0['adv_amp_prenorm']} FailNLL={fa0['fail_eval_nll']}"
        )

    # ------------------------------------------------------------------
    # Step 2: Single-Pass Chunked Hessian (H_valid) + Compiler-Grounded REM Subspaces
    # ------------------------------------------------------------------
    log("=== Calibrating H_valid (cal_train_128) & Extracting Rank-64 V_REM (fail_cal) ===")
    h_dir = args.work_dir / "h_valid"
    h_dir.mkdir(parents=True, exist_ok=True)
    v_frames: dict[str, dict[str, torch.Tensor]] = {"v_rem": {}, "v_rand_rem": {}, "v_rand_raw": {}}
    rem_diag_sites: list[dict[str, Any]] = []

    for c_start in range(0, num_layers, layers_per_chunk):
        c_end = min(c_start + layers_per_chunk, num_layers)
        chunk_layers = list(range(c_start, c_end))
        h_acc: dict[tuple[int, str], torch.Tensor] = {}
        h_cnt: dict[tuple[int, str], int] = {}
        handles = []

        h_acc_dev = torch.device("cpu") if bool(args.cpu_h_acc) else device
        for l_idx in chunk_layers:
            layer = model.model.layers[l_idx]
            for site in SITES_ORDER:
                lin = get_sub(layer, SITE_HOOK_LINEAR[site])
                d_in = int(lin.in_features)
                h_acc[(l_idx, site)] = torch.zeros((d_in, d_in), dtype=torch.float32, device=h_acc_dev)
                h_cnt[(l_idx, site)] = 0

                def _mk_h_hook(li: int, st: str, d: int):
                    def _pre(_mod, inputs):
                        x2d = inputs[0].detach().reshape(-1, d).float()
                        if bool(args.cpu_h_acc):
                            gram = torch.matmul(x2d.t(), x2d)
                            h_acc[(li, st)].add_(gram.cpu())
                            del gram
                        else:
                            h_acc[(li, st)].addmm_(x2d.t(), x2d)
                        h_cnt[(li, st)] += int(x2d.shape[0])
                    return _pre

                handles.append(lin.register_forward_pre_hook(_mk_h_hook(l_idx, site, d_in)))

        with torch.no_grad():
            for seq in cal_seqs:
                inp = seq.to(device)
                _ = model.model(input_ids=inp, use_cache=False)
                nvml_mon.add_tokens(int(inp.numel()))
                del inp
        for hnd in handles:
            hnd.remove()
        handles.clear()

        # Normalize H_valid in place (save packed fp32 triu on GPU during eigh pass below)
        for l_idx in chunk_layers:
            for site in SITES_ORDER:
                cnt = max(h_cnt[(l_idx, site)], 1)
                h_acc[(l_idx, site)].div_(float(cnt))

        # Capture compiler-rejected fail_cal activations for this chunk
        fail_bufs: dict[tuple[int, str], list[torch.Tensor]] = {(li, st): [] for li in chunk_layers for st in SITES_ORDER}
        fail_tok_cnt: dict[tuple[int, str], int] = {(li, st): 0 for li in chunk_layers for st in SITES_ORDER}
        for l_idx in chunk_layers:
            layer = model.model.layers[l_idx]
            for site in SITES_ORDER:
                lin = get_sub(layer, SITE_HOOK_LINEAR[site])
                d_in = int(lin.in_features)

                def _mk_f_hook(li: int, st: str, d: int):
                    def _pre(_mod, inputs):
                        cur = fail_tok_cnt[(li, st)]
                        if cur >= args.fail_max_tokens:
                            return
                        x2d = inputs[0].detach().reshape(-1, d)
                        rem = args.fail_max_tokens - cur
                        if int(x2d.shape[0]) > rem:
                            x2d = x2d[:rem]
                        fail_bufs[(li, st)].append(x2d.to(device="cpu", dtype=torch.bfloat16))
                        fail_tok_cnt[(li, st)] += int(x2d.shape[0])
                    return _pre

                handles.append(lin.register_forward_pre_hook(_mk_f_hook(l_idx, site, d_in)))

        with torch.no_grad():
            for seq in fail_cal_seqs:
                inp = seq.to(device)
                _ = model.model(input_ids=inp, use_cache=False)
                nvml_mon.add_tokens(int(inp.numel()))
                del inp
        for hnd in handles:
            hnd.remove()
        handles.clear()

        # Extract U_T and rank-64 V_REM / V_rand_rem / V_rand_raw while H_valid is hot
        for l_idx in chunk_layers:
            layer_triu: dict[str, torch.Tensor] = {}
            for s_idx, site in enumerate(SITES_ORDER):
                h_mat = h_acc.pop((l_idx, site)).to(device=device)
                layer_triu[site] = pack_triu_fp32(h_mat)
                d_in = int(h_mat.shape[0])
                r_prot = 2048 if d_in >= 8192 else 1024
                u_t, cal_tr_cap = compute_protected_subspace(
                    h_mat, rank=r_prot, seed_int=args.seed + l_idx * 17 + s_idx
                )
                x_fail = torch.cat(fail_bufs.pop((l_idx, site)), dim=0).to(device=device, dtype=torch.float32)
                rem_res = extract_rem_subspace(
                    x_fail,
                    u_t,
                    h_mat,
                    max_k=64,
                    seed_int=args.seed + 10000 + l_idx * 31 + s_idx,
                )
                site_key = f"L{l_idx}.{site}"
                v_frames["v_rem"][site_key] = rem_res["v_rem"]
                v_frames["v_rand_rem"][site_key] = rem_res["v_rand_rem"]
                v_frames["v_rand_raw"][site_key] = rem_res["v_rand_raw"]
                rem_diag_sites.append(
                    {
                        "site": site_key,
                        "d_in": d_in,
                        "r_protected": r_prot,
                        "cal_tr_cap": round(cal_tr_cap, 6),
                        "fail_cal_tokens": int(x_fail.shape[0]),
                        "k_eff": rem_res["k_eff"],
                        "perp_trace_frac": rem_res["perp_trace_frac"],
                        "rem_tr_frac_16": rem_res["rem_tr_frac_16"],
                        "rem_tr_frac_64": rem_res["rem_tr_frac_64"],
                        "v_rem_orth_leak": rem_res["v_rem_orth_leak"],
                        "v_rem_gram_err": rem_res["v_rem_gram_err"],
                        "v_rand_rem_orth_leak": rem_res["v_rand_rem_orth_leak"],
                        "cal_energy_leak_rem": rem_res["cal_energy_leak_rem"],
                        "cal_energy_leak_rand_rem": rem_res["cal_energy_leak_rand_rem"],
                        "cal_energy_leak_rand_raw": rem_res["cal_energy_leak_rand_raw"],
                    }
                )
                del h_mat, u_t, x_fail
            torch.save(layer_triu, h_dir / f"layer_{l_idx:02d}.pt")
            del layer_triu
        torch.cuda.empty_cache()
        log(f"Calibrated & extracted V_REM for layers {c_start}..{c_end - 1}")

    rem_subspace_summary = {
        "n_sites": len(rem_diag_sites),
        "min_k_eff": min(d["k_eff"] for d in rem_diag_sites),
        "max_v_rem_orth_leak": max(d["v_rem_orth_leak"] for d in rem_diag_sites),
        "max_v_rem_gram_err": max(d["v_rem_gram_err"] for d in rem_diag_sites),
        "max_v_rand_rem_orth_leak": max(d["v_rand_rem_orth_leak"] for d in rem_diag_sites),
        "mean_cal_tr_cap": round(float(np.mean([d["cal_tr_cap"] for d in rem_diag_sites])), 6),
        "mean_perp_trace_frac": round(float(np.mean([d["perp_trace_frac"] for d in rem_diag_sites])), 6),
        "mean_rem_tr_frac_16": round(float(np.mean([d["rem_tr_frac_16"] for d in rem_diag_sites])), 6),
        "mean_rem_tr_frac_64": round(float(np.mean([d["rem_tr_frac_64"] for d in rem_diag_sites])), 6),
        "mean_cal_energy_leak_rem": round(float(np.mean([d["cal_energy_leak_rem"] for d in rem_diag_sites])), 6),
        "mean_cal_energy_leak_rand_rem": round(float(np.mean([d["cal_energy_leak_rand_rem"] for d in rem_diag_sites])), 6),
        "mean_cal_energy_leak_rand_raw": round(float(np.mean([d["cal_energy_leak_rand_raw"] for d in rem_diag_sites])), 6),
    }
    log(
        f"REM subspace summary: min_k_eff={rem_subspace_summary['min_k_eff']}, "
        f"max_orth_leak={rem_subspace_summary['max_v_rem_orth_leak']:.2e}, "
        f"mean_perp_frac={rem_subspace_summary['mean_perp_trace_frac']:.4f}, "
        f"mean_rem_tr64={rem_subspace_summary['mean_rem_tr_frac_64']:.4f}"
    )

    # ------------------------------------------------------------------
    # Step 3: Evaluate BF16 REM Ladder (Arm1 eps=0.15, Arm2 eps=0.30, Arm3 eps=2.00)
    #         + BF16 Matched Nulls for PPL/KLD/FailAmp Diagnostics
    # ------------------------------------------------------------------
    def load_bf16_with_rem(frame_key: str, eps: float) -> None:
        with torch.no_grad():
            for l_idx, layer in enumerate(model.model.layers):
                ld = get_bf16_layer_dict(l_idx)
                for site in SITES_ORDER:
                    v_mat = v_frames[frame_key][f"L{l_idx}.{site}"]
                    for rel in SITE_TO_LINEARS[site]:
                        lin = get_sub(layer, rel)
                        w0 = ld[f"layers.{l_idx}.{rel}"].to(device=device, dtype=lin.weight.dtype)
                        lin.weight.data.copy_(apply_rem_mat(w0, v_mat, eps=eps, k=64))

    for arm_name, eps_val in (
        ("Arm1_BF16_REM_015", 0.15),
        ("Arm2_BF16_REM_030", 0.30),
        ("Arm3_BF16_REM_200_overdose", 2.00),
    ):
        cached_a = try_load_existing_arm(arm_name)
        if cached_a is not None:
            arm_results[arm_name] = cached_a
            continue
        log(f"=== Evaluating {arm_name} (eps={eps_val}) ===")
        load_bf16_with_rem("v_rem", eps_val)
        ppl_m, _ = eval_proof_ppl_kld(ref_h_list=ref_h_list, capture_ref=False)
        fa_m = eval_fail_and_adv()
        gen_m, _ = generate_lean_candidates_for_arm(arm_name)
        arm_results[arm_name] = {
            "arm": arm_name,
            "quant_bits": 16,
            "rem_eps": eps_val,
            "rem_frame": "v_rem",
            "ppl_kld": ppl_m,
            "fail_adv": fa_m,
            "contrast_margin_nll": round(fa_m["fail_eval_nll"] - ppl_m["test_proof_nll"], 6),
            "generation": gen_m,
        }
        write_sealed_json(args.out_dir / f"arm_{arm_name}.json", arm_results[arm_name])
        log(
            f"{arm_name}: PPL={ppl_m['test_proof_ppl']} KLD={ppl_m['test_proof_kld_vs_bf16']} "
            f"FailAmp={fa_m['fail_amp_gain']} AdvAmp={fa_m['adv_amp_prenorm']} FailNLL={fa_m['fail_eval_nll']}"
        )

    # Auto-select eps* in {0.15, 0.30} by best FailAmp subject to KLD <= 0.05 (else lowest KLD)
    cands_eps = [
        (0.15, arm_results["Arm1_BF16_REM_015"]),
        (0.30, arm_results["Arm2_BF16_REM_030"]),
    ]
    safe_cands = [c for c in cands_eps if c[1]["ppl_kld"]["test_proof_kld_vs_bf16"] <= 0.05]
    if safe_cands:
        eps_star = min(safe_cands, key=lambda c: (c[1]["fail_adv"]["fail_amp_gain"], c[1]["ppl_kld"]["test_proof_kld_vs_bf16"]))[0]
    else:
        eps_star = min(cands_eps, key=lambda c: c[1]["ppl_kld"]["test_proof_kld_vs_bf16"])[0]
    log(f"Auto-selected therapeutic REM dose eps* = {eps_star}")

    # Quick BF16 diagnostic check of matched nulls at eps* (PPL/KLD/FailAmp/AdvAmp)
    bf16_null_diag: dict[str, Any] = {}
    for null_tag, fk in (("bf16_null_rand_rem_orth", "v_rand_rem"), ("bf16_null_rand_raw", "v_rand_raw")):
        load_bf16_with_rem(fk, eps_star)
        pn, _ = eval_proof_ppl_kld(ref_h_list=ref_h_list, capture_ref=False)
        fn = eval_fail_and_adv()
        bf16_null_diag[null_tag] = {
            "rem_eps": eps_star,
            "rem_frame": fk,
            "ppl_kld": pn,
            "fail_adv": fn,
            "contrast_margin_nll": round(fn["fail_eval_nll"] - pn["test_proof_nll"], 6),
        }
        log(
            f"{null_tag} (eps*={eps_star}): PPL={pn['test_proof_ppl']} "
            f"KLD={pn['test_proof_kld_vs_bf16']} FailAmp={fn['fail_amp_gain']} AdvAmp={fn['adv_amp_prenorm']}"
        )

    # ------------------------------------------------------------------
    # Step 4: Arm4_4b_RTN (Plain 4-bit Symmetric RTN Baseline)
    # ------------------------------------------------------------------
    cached4 = try_load_existing_arm("Arm4_4b_RTN")
    if cached4 is not None:
        arm_results["Arm4_4b_RTN"] = cached4
    else:
        log("=== Evaluating Arm4_4b_RTN ===")
        with torch.no_grad():
            for l_idx, layer in enumerate(model.model.layers):
                ld = get_bf16_layer_dict(l_idx)
                for rel in ALL_LAYER_LINEARS:
                    lin = get_sub(layer, rel)
                    w0 = ld[f"layers.{l_idx}.{rel}"].to(device=device, dtype=lin.weight.dtype)
                    wq, _ = rtn_sym4(w0, group_size=128)
                    lin.weight.data.copy_(wq)
        ppl4, _ = eval_proof_ppl_kld(ref_h_list=ref_h_list, capture_ref=False)
        fa4 = eval_fail_and_adv()
        gen4, _ = generate_lean_candidates_for_arm("Arm4_4b_RTN")
        arm_results["Arm4_4b_RTN"] = {
            "arm": "Arm4_4b_RTN",
            "quant_bits": 4,
            "quant_method": "rtn_sym4_g128",
            "rem_eps": 0.0,
            "ppl_kld": ppl4,
            "fail_adv": fa4,
            "contrast_margin_nll": round(fa4["fail_eval_nll"] - ppl4["test_proof_nll"], 6),
            "generation": gen4,
        }
        write_sealed_json(args.out_dir / "arm_Arm4_4b_RTN.json", arm_results["Arm4_4b_RTN"])
        log(f"Arm4_4b_RTN: PPL={ppl4['test_proof_ppl']} KLD={ppl4['test_proof_kld_vs_bf16']}")

    # ------------------------------------------------------------------
    # Step 5: Single-Pass 4-Bit PC-WSC+DRQ & FWHT×PC-WSC+DRQ Quantization Sweep
    #         Building Packed 4-bit Models for Arm5, Arm5b, Arm6, Arm6b, Arm7, Arm8
    #         STRICT P1c RULE: ZERO pre-quant WT-NREM ahead of PC-WSC+DRQ!
    # ------------------------------------------------------------------
    all_quant_arms = (
        ("Arm5_4b_PCWSC_DRQ", None, 0.0, False),
        ("Arm5b_4b_FWHT_PCWSC_DRQ", None, 0.0, True),
        ("Arm6_4b_PCWSC_DRQ_plus_REM", "v_rem", eps_star, False),
        ("Arm6b_4b_FWHT_PCWSC_DRQ_plus_REM", "v_rem", eps_star, True),
        ("Arm7_Null_Rand_REM_Orth", "v_rand_rem", eps_star, False),
        ("Arm8_Null_Rand_Raw", "v_rand_raw", eps_star, False),
    )
    only_set = {s.strip() for s in str(args.only_arms).split(",") if s.strip()}
    quant_arms = []
    for item in all_quant_arms:
        cached_q = try_load_existing_arm(item[0])
        if cached_q is not None:
            arm_results[item[0]] = cached_q
        elif (not only_set) or (item[0] in only_set):
            quant_arms.append(item)
    pending_names = {a[0] for a in quant_arms}
    need_fwht_any = any(a[3] for a in quant_arms)
    log(f"=== Single-Pass 4-bit PC-WSC+DRQ + FWHT Quantization Sweep (eps*={eps_star}, pending={len(quant_arms)}) ===")
    q_dir = args.work_dir / "packed_4b"
    q_dir.mkdir(parents=True, exist_ok=True)
    for aname, _, _, _ in quant_arms:
        (q_dir / aname).mkdir(parents=True, exist_ok=True)

    # Offload BF16 model to CPU during Step 5 on <=32 GiB GPUs (frees 15.26 GiB VRAM!)
    offloaded_model_step5 = bool(total_vram_gib < 32.0)
    if offloaded_model_step5:
        model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        log("Offloaded BF16 model to CPU for Step 5 quantization headroom")

    fwht_parity_receipt: dict[str, Any] = {}
    t_q0 = time.monotonic()

    with torch.no_grad():
        for l_idx in range(num_layers):
            if not quant_arms and l_idx > 0:
                break
            ld = get_bf16_layer_dict(l_idx)
            htriu = torch.load(h_dir / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True)
            layer_packs: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {a[0]: {} for a in quant_arms}

            for site in SITES_ORDER:
                lin0 = get_sub(model.model.layers[l_idx], SITE_HOOK_LINEAR[site])
                d_in = int(lin0.in_features)
                v_rem_s = v_frames["v_rem"][f"L{l_idx}.{site}"]
                v_rrem_s = v_frames["v_rand_rem"][f"L{l_idx}.{site}"]
                v_rraw_s = v_frames["v_rand_raw"][f"L{l_idx}.{site}"]

                need_base_chol = any(not a[3] for a in quant_arms)
                need_rot_here = need_fwht_any or (l_idx == 0 and site in ("qkv", "mlp_down"))

                # Phase A (Non-FWHT arms) — frees base Cholesky BEFORE allocating FWHT Cholesky (saves 2.4 GiB VRAM)
                if need_base_chol:
                    h_mat = unpack_triu_fp32(htriu[site], d_in, device)
                    chol, _ = build_pcwsc_chol(h_mat, a_rel=0.15)
                    h_norm, l_c_inv = build_tikhonov_inv(h_mat, beta=0.10)
                    del h_mat
                    for rel in SITE_TO_LINEARS[site]:
                        key = f"layers.{l_idx}.{rel}"
                        w0 = ld[key].to(device=device, dtype=torch.bfloat16)
                        if "Arm5_4b_PCWSC_DRQ" in pending_names:
                            torch.backends.cuda.matmul.allow_tf32 = True
                            torch.set_float32_matmul_precision("high")
                            q5, sc5 = pcwsc_sym4_from_chol(w0, chol, 128)
                            q5 = drq_refine_sym4(w0, q5, sc5, h_norm, l_c_inv, 128, alpha=0.30, max_rounds=3, max_cal_inc=0.03)
                            layer_packs["Arm5_4b_PCWSC_DRQ"][key] = pack_sym4(q5, sc5, 128)
                            del q5, sc5
                        if "Arm6_4b_PCWSC_DRQ_plus_REM" in pending_names:
                            torch.backends.cuda.matmul.allow_tf32 = False
                            torch.set_float32_matmul_precision("highest")
                            w_rem = apply_rem_mat(w0, v_rem_s, eps=eps_star, k=64)
                            torch.backends.cuda.matmul.allow_tf32 = True
                            torch.set_float32_matmul_precision("high")
                            q6, sc6 = pcwsc_sym4_from_chol(w_rem, chol, 128)
                            q6 = drq_refine_sym4(w_rem, q6, sc6, h_norm, l_c_inv, 128, alpha=0.30, max_rounds=3, max_cal_inc=0.03)
                            layer_packs["Arm6_4b_PCWSC_DRQ_plus_REM"][key] = pack_sym4(q6, sc6, 128)
                            del w_rem, q6, sc6
                        if "Arm7_Null_Rand_REM_Orth" in pending_names:
                            torch.backends.cuda.matmul.allow_tf32 = False
                            torch.set_float32_matmul_precision("highest")
                            w_n7 = apply_rem_mat(w0, v_rrem_s, eps=eps_star, k=64)
                            torch.backends.cuda.matmul.allow_tf32 = True
                            torch.set_float32_matmul_precision("high")
                            q7, sc7 = pcwsc_sym4_from_chol(w_n7, chol, 128)
                            q7 = drq_refine_sym4(w_n7, q7, sc7, h_norm, l_c_inv, 128, alpha=0.30, max_rounds=3, max_cal_inc=0.03)
                            layer_packs["Arm7_Null_Rand_REM_Orth"][key] = pack_sym4(q7, sc7, 128)
                            del w_n7, q7, sc7
                        if "Arm8_Null_Rand_Raw" in pending_names:
                            torch.backends.cuda.matmul.allow_tf32 = False
                            torch.set_float32_matmul_precision("highest")
                            w_n8 = apply_rem_mat(w0, v_rraw_s, eps=eps_star, k=64)
                            torch.backends.cuda.matmul.allow_tf32 = True
                            torch.set_float32_matmul_precision("high")
                            q8, sc8 = pcwsc_sym4_from_chol(w_n8, chol, 128)
                            q8 = drq_refine_sym4(w_n8, q8, sc8, h_norm, l_c_inv, 128, alpha=0.30, max_rounds=3, max_cal_inc=0.03)
                            layer_packs["Arm8_Null_Rand_Raw"][key] = pack_sym4(q8, sc8, 128)
                            del w_n8, q8, sc8
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.set_float32_matmul_precision("highest")
                        del w0
                    del chol, h_norm, l_c_inv
                    torch.cuda.empty_cache()

                # Phase B (FWHT-rotated arms + Layer-0 online-vs-folded parity check)
                if need_rot_here:
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.set_float32_matmul_precision("highest")
                    h_mat = unpack_triu_fp32(htriu[site], d_in, device)
                    h_rot = apply_block_hadamard_congruence(h_mat, q128)
                    del h_mat
                    chol_rot, _ = build_pcwsc_chol(h_rot, a_rel=0.15)
                    h_norm_rot, l_c_inv_rot = build_tikhonov_inv(h_rot, beta=0.10)
                    del h_rot
                    for rel in SITE_TO_LINEARS[site]:
                        key = f"layers.{l_idx}.{rel}"
                        w0 = ld[key].to(device=device, dtype=torch.bfloat16)
                        if "Arm5b_4b_FWHT_PCWSC_DRQ" in pending_names or (
                            l_idx == 0 and rel in ("self_attn.q_proj", "mlp.down_proj")
                        ):
                            torch.backends.cuda.matmul.allow_tf32 = False
                            torch.set_float32_matmul_precision("highest")
                            w0_rot = apply_block_hadamard_right(w0, q128).to(torch.bfloat16)
                            torch.backends.cuda.matmul.allow_tf32 = True
                            torch.set_float32_matmul_precision("high")
                            q5b, sc5b = pcwsc_sym4_from_chol(w0_rot, chol_rot, 128)
                            q5b = drq_refine_sym4(
                                w0_rot, q5b, sc5b, h_norm_rot, l_c_inv_rot, 128, alpha=0.30, max_rounds=3, max_cal_inc=0.03
                            )
                            if "Arm5b_4b_FWHT_PCWSC_DRQ" in pending_names:
                                layer_packs["Arm5b_4b_FWHT_PCWSC_DRQ"][key] = pack_sym4(q5b, sc5b, 128)
                            if l_idx == 0 and rel in ("self_attn.q_proj", "mlp.down_proj"):
                                torch.backends.cuda.matmul.allow_tf32 = False
                                torch.set_float32_matmul_precision("highest")
                                x_chk = torch.randn((8, d_in), device=device, dtype=torch.float32)
                                y_online = torch.matmul(apply_block_hadamard_right(x_chk, q128), q5b.float().t())
                                w_eff_chk = apply_block_hadamard_right(q5b.float(), q128)
                                y_folded = torch.matmul(x_chk, w_eff_chk.t())
                                fwht_parity_receipt[rel] = {
                                    "fp32_max_abs_diff": float((y_online - y_folded).abs().max().item()),
                                    "bf16_max_abs_diff": float(
                                        (
                                            torch.matmul(apply_block_hadamard_right(x_chk, q128).bfloat16(), q5b.t()).float()
                                            - torch.matmul(x_chk.bfloat16(), w_eff_chk.bfloat16().t()).float()
                                        )
                                        .abs()
                                        .max()
                                        .item()
                                    ),
                                }
                                del x_chk, y_online, w_eff_chk, y_folded
                            del w0_rot, q5b, sc5b
                        if "Arm6b_4b_FWHT_PCWSC_DRQ_plus_REM" in pending_names:
                            torch.backends.cuda.matmul.allow_tf32 = False
                            torch.set_float32_matmul_precision("highest")
                            w_rem = apply_rem_mat(w0, v_rem_s, eps=eps_star, k=64)
                            w_rem_rot = apply_block_hadamard_right(w_rem, q128).to(torch.bfloat16)
                            del w_rem
                            torch.backends.cuda.matmul.allow_tf32 = True
                            torch.set_float32_matmul_precision("high")
                            q6b, sc6b = pcwsc_sym4_from_chol(w_rem_rot, chol_rot, 128)
                            q6b = drq_refine_sym4(
                                w_rem_rot, q6b, sc6b, h_norm_rot, l_c_inv_rot, 128, alpha=0.30, max_rounds=3, max_cal_inc=0.03
                            )
                            layer_packs["Arm6b_4b_FWHT_PCWSC_DRQ_plus_REM"][key] = pack_sym4(q6b, sc6b, 128)
                            del w_rem_rot, q6b, sc6b
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.set_float32_matmul_precision("highest")
                        del w0
                    del chol_rot, h_norm_rot, l_c_inv_rot
                    torch.cuda.empty_cache()

            for aname, _, _, _ in quant_arms:
                torch.save(layer_packs[aname], q_dir / aname / f"layer_{l_idx:02d}.pt")
            del layer_packs, htriu, ld
            if quant_arms and ((l_idx + 1) % 6 == 0 or l_idx == num_layers - 1):
                torch.cuda.empty_cache()
                log(
                    f"Quantized & packed {len(quant_arms)} 4-bit arms through layer "
                    f"{l_idx + 1}/{num_layers} ({time.monotonic() - t_q0:.1f}s)"
                )

    shutil.rmtree(h_dir, ignore_errors=True)
    if offloaded_model_step5:
        model.to(device)
        gc.collect()
        torch.cuda.empty_cache()
        log("Reloaded model to GPU after Step 5 quantization")
    log(f"All {len(quant_arms)} pending 4-bit PC-WSC+DRQ / FWHT arms quantized in {time.monotonic() - t_q0:.1f}s")

    # ------------------------------------------------------------------
    # Step 6: Evaluate Pending Packed 4-Bit Arms (Two-Phase Deadline-Safe!)
    # ------------------------------------------------------------------
    deadline_mono = (t_all + float(args.deadline_secs)) if float(args.deadline_secs) > 0.0 else None

    def load_packed_arm_weights(aname: str, is_fwht: bool) -> None:
        with torch.no_grad():
            for l_idx, layer in enumerate(model.model.layers):
                lp = torch.load(q_dir / aname / f"layer_{l_idx:02d}.pt", map_location="cpu", weights_only=True)
                for rel in ALL_LAYER_LINEARS:
                    key = f"layers.{l_idx}.{rel}"
                    lin = get_sub(layer, rel)
                    pk, spk = lp[key]
                    w_deq = unpack_sym4(pk, spk, 128, device, torch.float32)
                    if is_fwht:
                        w_deq = apply_block_hadamard_right(w_deq, q128)
                    lin.weight.data.copy_(w_deq.to(lin.weight.dtype))
                    del w_deq
                del lp
        torch.cuda.empty_cache()

    if deadline_mono is None:
        for aname, fk, eps_u, is_fwht in quant_arms:
            log(f"=== Evaluating {aname} (fwht={is_fwht}, rem={fk}@{eps_u}) ===")
            load_packed_arm_weights(aname, is_fwht)
            shutil.rmtree(q_dir / aname, ignore_errors=True)
            ppl_m, _ = eval_proof_ppl_kld(ref_h_list=ref_h_list, capture_ref=False)
            fa_m = eval_fail_and_adv()
            gen_m, _ = generate_lean_candidates_for_arm(aname)
            arm_results[aname] = {
                "arm": aname,
                "quant_bits": 4,
                "quant_method": "fwht128_pcwsc_drq_g128" if is_fwht else "pcwsc_drq_g128",
                "rem_eps": eps_u,
                "rem_frame": fk if fk is not None else "none",
                "ppl_kld": ppl_m,
                "fail_adv": fa_m,
                "contrast_margin_nll": round(fa_m["fail_eval_nll"] - ppl_m["test_proof_nll"], 6),
                "generation": gen_m,
            }
            write_sealed_json(args.out_dir / f"arm_{aname}.json", arm_results[aname])
            log(
                f"{aname}: PPL={ppl_m['test_proof_ppl']} KLD={ppl_m['test_proof_kld_vs_bf16']} "
                f"FailAmp={fa_m['fail_amp_gain']} AdvAmp={fa_m['adv_amp_prenorm']} FailNLL={fa_m['fail_eval_nll']}"
            )
    else:
        # Phase 6A: Exact PPL/KLD + FailAmp/AdvAmp for EVERY pending arm first!
        for aname, fk, eps_u, is_fwht in quant_arms:
            log(f"=== Phase 6A Metrics: {aname} (fwht={is_fwht}, rem={fk}@{eps_u}) ===")
            load_packed_arm_weights(aname, is_fwht)
            ppl_m, _ = eval_proof_ppl_kld(ref_h_list=ref_h_list, capture_ref=False)
            fa_m = eval_fail_and_adv()
            arm_results[aname] = {
                "arm": aname,
                "quant_bits": 4,
                "quant_method": "fwht128_pcwsc_drq_g128" if is_fwht else "pcwsc_drq_g128",
                "rem_eps": eps_u,
                "rem_frame": fk if fk is not None else "none",
                "ppl_kld": ppl_m,
                "fail_adv": fa_m,
                "contrast_margin_nll": round(fa_m["fail_eval_nll"] - ppl_m["test_proof_nll"], 6),
                "generation": {
                    "candidates_file": "",
                    "candidates_sha256": "",
                    "n_theorems": len(eval_recs),
                    "k_eval": 0,
                    "total_completions": 0,
                    "total_prompt_tokens": 0,
                    "total_gen_tokens": 0,
                    "mean_gen_tokens": 0.0,
                    "truncated_count": 0,
                    "truncated_rate": 0.0,
                    "gen_wall_secs": 0.0,
                },
            }
            write_sealed_json(args.out_dir / f"arm_{aname}.json", arm_results[aname])
            log(
                f"{aname} [Phase 6A]: PPL={ppl_m['test_proof_ppl']} KLD={ppl_m['test_proof_kld_vs_bf16']} "
                f"FailAmp={fa_m['fail_amp_gain']} AdvAmp={fa_m['adv_amp_prenorm']} FailNLL={fa_m['fail_eval_nll']}"
            )

        # Phase 6B: Priority Lean Generation — Arm6 full k=4 first, then greedy Pass@1 across Arm7/Arm8/Arm6b, then k=2..4
        prio_order = [
            "Arm6_4b_PCWSC_DRQ_plus_REM",
            "Arm7_Null_Rand_REM_Orth",
            "Arm8_Null_Rand_Raw",
            "Arm6b_4b_FWHT_PCWSC_DRQ_plus_REM",
            "Arm5_4b_PCWSC_DRQ",
            "Arm5b_4b_FWHT_PCWSC_DRQ",
        ]
        q_lookup = {a[0]: a for a in quant_arms}
        ordered_pending = [q_lookup[n] for n in prio_order if n in q_lookup]
        rows_cache: dict[str, list[dict[str, Any]]] = {a[0]: [] for a in ordered_pending}

        # Pass 1: Arm6 gets full k_eval first (stopping cleanly per-sample at deadline); others get Pass@1
        for idx_p, (aname, _fk, _eps_u, is_fwht) in enumerate(ordered_pending):
            if (deadline_mono - time.monotonic()) < 110.0:
                log(f"Soft deadline reached before Phase 6B {aname}; proceeding cleanly to Step 7 zero_drift")
                break
            load_packed_arm_weights(aname, is_fwht)
            s_list = list(range(args.k_eval)) if aname == "Arm6_4b_PCWSC_DRQ_plus_REM" else [0]
            log(f"=== Phase 6B Gen: {aname} samples={s_list} (rem={deadline_mono - time.monotonic():.0f}s) ===")
            gen_m, rows_cache[aname] = generate_lean_candidates_for_arm(
                aname, sample_indices=s_list, existing_rows=rows_cache[aname], deadline_mono=deadline_mono
            )
            arm_results[aname]["generation"] = gen_m
            write_sealed_json(args.out_dir / f"arm_{aname}.json", arm_results[aname])

        # Pass 2: Finish remaining stochastic samples (s_idx=1..k_eval-1) if time remains!
        for aname, _fk, _eps_u, is_fwht in ordered_pending:
            have_s = {int(r["sample_index"]) for r in rows_cache[aname]}
            rem_s = [s for s in range(args.k_eval) if s not in have_s]
            if not rem_s:
                continue
            if (deadline_mono - time.monotonic()) < 150.0:
                break
            load_packed_arm_weights(aname, is_fwht)
            log(f"=== Phase 6C Gen: {aname} samples={rem_s} (rem={deadline_mono - time.monotonic():.0f}s) ===")
            gen_m, rows_cache[aname] = generate_lean_candidates_for_arm(
                aname, sample_indices=rem_s, existing_rows=rows_cache[aname], deadline_mono=deadline_mono
            )
            arm_results[aname]["generation"] = gen_m
            write_sealed_json(args.out_dir / f"arm_{aname}.json", arm_results[aname])
        shutil.rmtree(q_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Step 7: Bit-Exact Zero-Drift Restoration + Stop 10 Hz NVML + Seal Summary
    # ------------------------------------------------------------------
    log("=== Verifying bit-exact zero_drift restoration ===")
    weights_sha_after = restore_bf16(verify_sha=True)
    zero_drift_exact = weights_sha_before == weights_sha_after
    shutil.rmtree(args.work_dir, ignore_errors=True)
    gc.collect()
    torch.cuda.empty_cache()

    nvml_summary = nvml_mon.stop()
    total_wall = round(time.monotonic() - t_all, 2)

    summary = {
        "schema": "goedel_v2_8b_d1d2_gpu_summary.v1",
        "completed_utc": utc_now_iso(),
        "locked_prereg_sha256": args.prereg_sha256,
        "d0_meta_sha256": args.d0_meta_sha256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "num_layers": num_layers,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "seed": int(args.seed),
        "prompt_mode": args.prompt_mode,
        "k_eval": int(args.k_eval),
        "max_new_tokens": int(args.max_new_tokens),
        "p1c_no_prequant_wtnrem_ahead_of_pcwsc": True,
        "step5_quant_tf32_matmul": True,
        "eps_star": eps_star,
        "datasets_sha256": {
            "cal_train": sha256_file(args.cal_file),
            "val_failures": sha256_file(args.fail_file),
            "test_ppl": sha256_file(args.test_ppl_file),
            "test_eval": sha256_file(args.test_eval_file),
        },
        "rem_subspace_summary": rem_subspace_summary,
        "fwht_layer0_parity": fwht_parity_receipt,
        "bf16_null_diagnostics": bf16_null_diag,
        "arms": arm_results,
        "zero_drift": {
            "weights_sha256_before": weights_sha_before,
            "weights_sha256_after": weights_sha_after,
            "exact_match": zero_drift_exact,
        },
        "total_wall_secs": total_wall,
        "nvml": nvml_summary,
    }
    sum_sha = write_sealed_json(args.out_dir / "stage_d1d2_gpu_summary.json", summary)
    log(
        f"Stage D1-D2 GPU COMPLETE in {total_wall}s; zero_drift={zero_drift_exact} "
        f"summary_sha={sum_sha[:16]}"
    )


if __name__ == "__main__":
    main()
