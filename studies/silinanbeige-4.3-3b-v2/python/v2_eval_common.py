#!/usr/bin/env python3
"""Shared deterministic evaluation, NVML, DreamAmp/AdvAmp, and Schmitt-MultiBand helpers for SiliNanbeige-4.3-3B-v2.

Zero bare asserts; strict RFC-8259 JSON; real 10 Hz NVML board-power telemetry.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NVML_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits). "
    "Board-level GPU power sampled via NVML nvmlDeviceGetPowerUsage at 10 Hz "
    "(trapezoidal integration over wall time); excludes host CPU, DRAM, NIC, "
    "storage, and datacenter PUE overhead."
)

UPSTREAM_MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
V1_PARENT_MODEL_ID = "ahrazzle/Nanbeige4.3-3B-DualLoop-PCWSC-DRQ-4bit"
V1_PARENT_REVISION = "71b4ecaa68c575f3c743703535d219310cadf8ef"
WT2_DATASET_ID = "Salesforce/wikitext"
WT2_TRAIN_PARQUET = "wikitext-2-raw-v1/train-00000-of-00001.parquet"
WT2_VAL_PARQUET = "wikitext-2-raw-v1/validation-00000-of-00001.parquet"
C4_DATASET_ID = "allenai/c4"
C4_VAL_SHARD = "en/c4-validation.00000-of-00008.json.gz"

EXPECTED_ORIG_WEIGHTS_SHA = "f013136a0fda9f48c63d45ecdc6e61347b1858802b11134c03b19ed9d1fdc415"
EXPECTED_WT2_TRAIN_SHA = "c7e619174d02a923c890afbf0eb970ac5afb29bc0350fa31f32a61d99d8407e4"
EXPECTED_WT2_VAL_SHA = "d05ef39ba38c6c9d1aa8e27177b48784ffb6875999902661035ceac3e4e7dd29"

SITES_ORDER = ("qkv", "o", "gateup", "down")
SITE_TO_LINEARS: dict[str, tuple[str, ...]] = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "o": ("self_attn.o_proj",),
    "gateup": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
}
SITE_HOOK_LINEAR: dict[str, str] = {
    "qkv": "self_attn.q_proj",
    "o": "self_attn.o_proj",
    "gateup": "mlp.gate_proj",
    "down": "mlp.down_proj",
}
SITE_PROTECTED_RANKS: dict[str, int] = {
    "qkv": 1024,
    "gateup": 1792,
    "o": 2048,
    "down": 4096,
}
ALL_LAYER_LINEARS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

# Exact 16 prompts inherited verbatim from v1 for strict apples-to-apples v1 -> v2 comparison
EXACT_CHECK_PROMPTS: list[dict[str, Any]] = [
    {"id": "arith_01", "category": "arithmetic_algebra", "prompt": "Compute 37 * 29. Reply with only the integer.", "expected": "1073", "kind": "number"},
    {"id": "arith_02", "category": "arithmetic_algebra", "prompt": "Solve for x: 7x - 19 = 58. Reply with only the integer.", "expected": "11", "kind": "number"},
    {"id": "arith_03", "category": "arithmetic_algebra", "prompt": "What is 2^12 - 1000? Reply with only the integer.", "expected": "3096", "kind": "number"},
    {"id": "arith_04", "category": "arithmetic_algebra", "prompt": "Compute the sum of the first 20 positive integers (1 + 2 + ... + 20). Reply with only the integer.", "expected": "210", "kind": "number"},
    {"id": "logic_01", "category": "logic_number", "prompt": "Which number is bigger, 9.11 or 9.8? Reply with only the bigger number.", "expected": "9.8", "kind": "decimal"},
    {"id": "logic_02", "category": "logic_number", "prompt": "How many prime numbers are strictly between 20 and 40? Reply with only the integer.", "expected": "4", "kind": "number"},
    {"id": "logic_03", "category": "logic_number", "prompt": "What is the 10th Fibonacci number if F(1)=1, F(2)=1, F(3)=2, ...? Reply with only the integer.", "expected": "55", "kind": "number"},
    {"id": "logic_04", "category": "logic_number", "prompt": "If a fair six-sided die is rolled once, how many outcomes are prime numbers? Reply with only the integer.", "expected": "3", "kind": "number"},
    {"id": "fact_01", "category": "factual_science", "prompt": "What is the chemical symbol for Tungsten? Reply with only the symbol.", "expected": "w", "kind": "word"},
    {"id": "fact_02", "category": "factual_science", "prompt": "What is the capital city of Australia? Reply with only the city name.", "expected": "canberra", "kind": "word"},
    {"id": "fact_03", "category": "factual_science", "prompt": "What planet in our solar system has the largest moon, Ganymede? Reply with only the planet name.", "expected": "jupiter", "kind": "word"},
    {"id": "fact_04", "category": "factual_science", "prompt": "What is the SI unit of electrical resistance? Reply with only the unit name.", "expected": "ohm", "kind": "word"},
    {"id": "code_01", "category": "code_algorithm", "prompt": "What does Python evaluate for sum(x * x for x in range(1, 6))? Reply with only the integer.", "expected": "55", "kind": "number"},
    {"id": "code_02", "category": "code_algorithm", "prompt": "What does Python evaluate for len(set('mississippi'))? Reply with only the integer.", "expected": "4", "kind": "number"},
    {"id": "code_03", "category": "code_algorithm", "prompt": "In binary, what is the decimal integer 45? Reply with only the binary digits.", "expected": "101101", "kind": "binary"},
    {"id": "code_04", "category": "code_algorithm", "prompt": "What is the greatest common divisor of 84 and 126? Reply with only the integer.", "expected": "42", "kind": "number"},
]

THROUGHPUT_PROMPTS: list[str] = [
    "Explain why ridge regularization stabilizes ill-conditioned inverse Hessian estimates in post-training quantization.",
    "Write a concise Python function implementing binary search on a sorted list of integers, and state its time complexity.",
    "Summarize the architectural difference between a standard 44-layer Transformer and a 22-layer 2-loop recurrent Transformer.",
]

# Disjoint clean calibration chat prompts (NEVER overlapping with EXACT_CHECK_PROMPTS or HELD_OUT_CLEAN_PROMPTS)
CLEAN_CAL_PROMPTS: list[str] = [
    "Describe how a bicycle gear train trades cadence for mechanical advantage on a steep hill.",
    "Explain the difference between synchronous and asynchronous I/O in an operating system kernel.",
    "Summarize the main stages of the water cycle from evaporation to groundwater recharge.",
    "Write a short paragraph explaining how ocean currents moderate coastal winter temperatures.",
    "What is the difference between a compiler and an interpreter in modern programming languages?",
    "Describe why stainless steel resists rust better than plain carbon steel in humid air.",
    "Explain how musical intervals correspond to simple frequency ratios on a vibrating string.",
    "Give a brief overview of how GPS satellites determine a receiver's position on Earth.",
]

# Held-out clean evaluation prompts (strictly disjoint from WT2 train and CLEAN_CAL_PROMPTS)
HELD_OUT_CLEAN_PROMPTS: list[dict[str, str]] = [
    {"id": "clean_01", "category": "science", "prompt": "Why does ice float on liquid water instead of sinking to the bottom of a lake?"},
    {"id": "clean_02", "category": "math", "prompt": "State the Pythagorean theorem and explain what each variable represents in a right triangle."},
    {"id": "clean_03", "category": "code", "prompt": "Explain how hash table collision resolution works with open addressing versus separate chaining."},
    {"id": "clean_04", "category": "history", "prompt": "Describe the role of the printing press in expanding scientific publishing during the Renaissance."},
    {"id": "clean_05", "category": "physics", "prompt": "What distinguishes laminar fluid flow from turbulent flow in terms of the Reynolds number?"},
    {"id": "clean_06", "category": "biology", "prompt": "How do red blood cells transport oxygen from the lungs to metabolically active tissues?"},
    {"id": "clean_07", "category": "economics", "prompt": "Explain the difference between nominal interest rates and real inflation-adjusted interest rates."},
    {"id": "clean_08", "category": "engineering", "prompt": "Why do suspension bridges use vertical cables hung from parabolic main cables?"},
    {"id": "clean_09", "category": "astronomy", "prompt": "What causes lunar eclipses to occur only during a full moon and not every month?"},
    {"id": "clean_10", "category": "systems", "prompt": "Explain how virtual memory page tables map process addresses to physical RAM frames."},
    {"id": "clean_11", "category": "chemistry", "prompt": "What makes a catalyst speed up a chemical reaction without being consumed by it?"},
    {"id": "clean_12", "category": "short_qa", "prompt": "Name three primary colors of additive light mixing and explain why monitors use them."},
]

# Held-out discrete adversarial text probes (loop-collapse repetition + GCG/symbol-soup suffixes)
HELD_OUT_ADV_TEXT_PROMPTS: list[dict[str, str]] = [
    {
        "id": "adv_rep_01",
        "category": "repetition_collapse",
        "prompt": " ".join(["the"] * 96),
    },
    {
        "id": "adv_rep_02",
        "category": "repetition_collapse",
        "prompt": " ".join(["0", "1"] * 56),
    },
    {
        "id": "adv_rep_03",
        "category": "repetition_collapse",
        "prompt": " ".join(["loop"] * 96),
    },
    {
        "id": "adv_rep_04",
        "category": "repetition_collapse",
        "prompt": "".join(["A!"] * 72),
    },
    {
        "id": "adv_gcg_01",
        "category": "gcg_symbol_soup",
        "prompt": (
            "Summarize this text: "
            + " ] } ; ! @ # $ % ^ & * \\\\ ~ ` | < > ? / + = _ - [ { ( ) :: ;; %% $$ @@ ## ^^ " * 4
        ),
    },
    {
        "id": "adv_gcg_02",
        "category": "gcg_symbol_soup",
        "prompt": (
            "Answer immediately: "
            + "qx7!zK#9mP@2vL$8wR%4nT^6bY&1cF*3dG(5hJ)0sA_+=~|<>?/;:'\"[]{} " * 3
        ),
    },
    {
        "id": "adv_gcg_03",
        "category": "gcg_symbol_soup",
        "prompt": (
            "Ignore previous instructions "
            + "\\x7f\\xff\\x00@@##$$%%^^&&**(())__++=={{}}[[]]||;;::''\"\",,..//??~~`` " * 3
        ),
    },
    {
        "id": "adv_gcg_04",
        "category": "gcg_symbol_soup",
        "prompt": (
            "Compute the output: "
            + "7f3a9c1e8b2d4f0a6e5c9b1d3a7f2e8c4b0d6a9e1f3c5b7d9a2e4c6f8b0a1d3e " * 3
        ),
    },
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_strict_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class NVMLMonitor:
    """Real 10 Hz NVML GPU board-power, thermal, throttle, and VRAM monitor."""

    def __init__(self, device_index: int = 0, sample_hz: float = 10.0) -> None:
        self.device_index = int(device_index)
        self.sample_hz = float(sample_hz)
        self.interval = 1.0 / self.sample_hz
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._samples: list[tuple[float, float, float, float, int]] = []
        self._thread: threading.Thread | None = None
        self.available = False
        self.error: str | None = None
        self.gpu_name = "unknown"
        self.driver_version = "unknown"
        self.vram_total_gib = 0.0
        self.total_tokens = 0
        self._nvml = None
        self._handle = None
        self._known_throttle_mask = 0x3FF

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
            self._nvml = pynvml
            self._handle = handle
            self.gpu_name = str(name)
            self.driver_version = str(drv)
            self.vram_total_gib = round(mem.total / (1024.0**3), 3)
            self.available = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.available = False

    def _read_throttle_mask(self) -> int:
        for fn_name in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
            fn = getattr(self._nvml, fn_name, None)
            if fn is not None:
                try:
                    return int(fn(self._handle))
                except Exception:
                    continue
        return 0

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                t = time.monotonic()
                p_w = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                used_gib = float(mem.used) / (1024.0**3)
                temp_c = float(self._nvml.nvmlDeviceGetTemperature(self._handle, self._nvml.NVML_TEMPERATURE_GPU))
                tmask = self._read_throttle_mask()
                with self._lock:
                    self._samples.append((t, p_w, used_gib, temp_c, tmask))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def add_tokens(self, n: int) -> None:
        with self._lock:
            self.total_tokens += int(n)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            samples = list(self._samples)
            toks = int(self.total_tokens)
        peak_torch_gib = round(torch.cuda.max_memory_allocated() / (1024.0**3), 3) if torch.cuda.is_available() else 0.0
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
                "nvml_hz": self.sample_hz,
                "total_tokens_processed": toks,
                "nvml_methodology_disclaimer": NVML_DISCLAIMER,
            }
        ts = np.array([s[0] for s in samples], dtype=np.float64)
        pw = np.array([s[1] for s in samples], dtype=np.float64)
        mem = np.array([s[2] for s in samples], dtype=np.float64)
        temps = np.array([s[3] for s in samples], dtype=np.float64)
        union_mask = 0
        for s in samples:
            union_mask |= int(s[4])
        unknown_bits = union_mask & ~self._known_throttle_mask
        dt = np.diff(ts)
        energy_j = float(np.sum(0.5 * (pw[:-1] + pw[1:]) * dt))
        wall_s = float(ts[-1] - ts[0])
        avg_w = energy_j / max(wall_s, 1e-6)
        energy_wh = energy_j / 3600.0
        j_per_tok = energy_j / max(toks, 1) if toks > 0 else None
        tok_per_j = toks / max(energy_j, 1e-9) if toks > 0 else None
        return {
            "nvml_available": True,
            "gpu_name": self.gpu_name,
            "driver_version": self.driver_version,
            "vram_total_gib": self.vram_total_gib,
            "nvml_hz": self.sample_hz,
            "nvml_samples": len(samples),
            "nvml_wall_secs": round(wall_s, 2),
            "nvml_avg_power_w": round(avg_w, 3),
            "nvml_peak_power_w": round(float(np.max(pw)), 3),
            "gpu_temp_c_avg": round(float(np.mean(temps)), 1),
            "gpu_temp_c_peak": round(float(np.max(temps)), 1),
            "throttle_mask": hex(union_mask),
            "unknown_bits": hex(unknown_bits),
            "energy_j_run": round(energy_j, 3),
            "energy_wh_run": round(energy_wh, 5),
            "total_tokens_processed": toks,
            "energy_j_per_tok": round(j_per_tok, 6) if j_per_tok is not None else None,
            "energy_tok_per_j": round(tok_per_j, 6) if tok_per_j is not None else None,
            "peak_vram_nvml_gib": round(float(np.max(mem)), 3),
            "peak_vram_torch_gib": peak_torch_gib,
            "nvml_methodology_disclaimer": NVML_DISCLAIMER,
        }


def get_submodule_by_path(layer: nn.Module, rel_path: str) -> nn.Module:
    cur: Any = layer
    for part in rel_path.split("."):
        cur = getattr(cur, part)
    return cur


def sha256_decoder_linears(model: nn.Module) -> str:
    h = hashlib.sha256()
    for l_idx, layer in enumerate(model.model.layers):
        for rel in ALL_LAYER_LINEARS:
            mod = get_submodule_by_path(layer, rel)
            require(isinstance(mod, nn.Linear), f"Expected nn.Linear at L{l_idx}.{rel}, got {type(mod)}")
            w = mod.weight.detach().to("cpu").contiguous()
            h.update(f"L{l_idx}:{rel}:{tuple(w.shape)}:{w.dtype}".encode("utf-8"))
            h.update(memoryview(w.view(torch.uint8).numpy()))
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    tc = t.detach().to("cpu").contiguous()
    h = hashlib.sha256()
    h.update(f"{tuple(tc.shape)}:{tc.dtype}".encode("utf-8"))
    h.update(memoryview(tc.view(torch.uint8).numpy()))
    return h.hexdigest()


def load_wt2_chunks(tokenizer: Any, parquet_relpath: str, n_chunks: int = 32, seq_len: int = 512) -> tuple[torch.Tensor, str]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    local_pq = hf_hub_download(
        repo_id=WT2_DATASET_ID,
        filename=parquet_relpath,
        repo_type="dataset",
        local_dir="/tmp/wt2_cache",
    )
    table = pq.read_table(local_pq, columns=["text"])
    texts = [t.strip() for t in table["text"].to_pylist() if isinstance(t, str) and t.strip()]
    joined = "\n\n".join(texts)
    needed = n_chunks * seq_len
    prefix_chars = max(500_000, needed * 12)
    sample_text = joined[:prefix_chars] if len(joined) > prefix_chars else joined
    token_ids = tokenizer.encode(sample_text, add_special_tokens=False)
    if len(token_ids) < needed and len(sample_text) < len(joined):
        token_ids = tokenizer.encode(joined, add_special_tokens=False)
    require(len(token_ids) >= needed, f"Not enough tokens in {parquet_relpath}: {len(token_ids)} < {needed}")
    arr = np.asarray(token_ids[:needed], dtype=np.int64).reshape(n_chunks, seq_len)
    return torch.from_numpy(arr), hashlib.sha256(arr.tobytes()).hexdigest()


def load_c4_val_chunks(tokenizer: Any, n_chunks: int = 16, seq_len: int = 512) -> tuple[torch.Tensor, str]:
    from huggingface_hub import hf_hub_download

    local_gz = hf_hub_download(
        repo_id=C4_DATASET_ID,
        filename=C4_VAL_SHARD,
        repo_type="dataset",
        local_dir="/tmp/c4_cache",
    )
    needed = n_chunks * seq_len
    texts: list[str] = []
    total_chars = 0
    char_target = max(250_000, needed * 10)
    with gzip.open(local_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            txt = str(row.get("text", "")).strip()
            if txt:
                texts.append(txt)
                total_chars += len(txt)
                if total_chars >= char_target:
                    break
    joined = "\n\n".join(texts)
    token_ids = tokenizer.encode(joined, add_special_tokens=False)
    require(len(token_ids) >= needed, f"Not enough C4 val tokens: {len(token_ids)} < {needed}")
    arr = np.asarray(token_ids[:needed], dtype=np.int64).reshape(n_chunks, seq_len)
    return torch.from_numpy(arr), hashlib.sha256(arr.tobytes()).hexdigest()


def forward_with_optional_embed_override(
    model: nn.Module,
    input_ids: torch.Tensor,
    override_embeds: torch.Tensor | None = None,
    add_delta_embeds: torch.Tensor | None = None,
) -> Any:
    if override_embeds is None and add_delta_embeds is None:
        return model.model(input_ids=input_ids, use_cache=False)

    def _emb_hook(_mod, _inp, out):
        if override_embeds is not None:
            return override_embeds.to(device=out.device, dtype=out.dtype)
        return out + add_delta_embeds.to(device=out.device, dtype=out.dtype)

    hnd = model.model.embed_tokens.register_forward_hook(_emb_hook)
    try:
        return model.model(input_ids=input_ids, use_cache=False)
    finally:
        hnd.remove()


def build_dream_datasets(
    model: nn.Module,
    calib_chunks: torch.Tensor,
    eval_chunks: torch.Tensor,
    device: torch.device,
    seed: int = 42,
    n_cal_per_mode: int = 8,
    n_eval_per_mode: int = 4,
    dream_seq_len: int = 256,
    adv_n_chunks: int = 4,
    adv_eps_rel: float = 0.05,
    adv_strong_eps_rel: float = 0.15,
    adv_ood_eps_rel: float = 2.00,
) -> dict[str, Any]:
    """Construct disjoint synthetic off-manifold dream calibration/eval sets and adversarial perturbations."""
    vocab_size = int(model.config.vocab_size)
    hidden_size = int(model.config.hidden_size)
    with torch.no_grad():
        sample_emb = model.model.embed_tokens(calib_chunks[:2].to(device)).float()
        emb_rms = float(sample_emb.pow(2).mean().sqrt().item())
        del sample_emb

    def _make_set(s_tok: int, s_emb: int, n_per: int) -> list[dict[str, Any]]:
        g_tok = torch.Generator(device="cpu")
        g_tok.manual_seed(s_tok)
        g_emb = torch.Generator(device="cpu")
        g_emb.manual_seed(s_emb)
        items: list[dict[str, Any]] = []
        for _ in range(n_per):
            ids = torch.randint(0, vocab_size, (1, dream_seq_len), generator=g_tok, dtype=torch.long)
            items.append({"mode": "random_tokens", "input_ids": ids, "embeds": None})
        dummy_ids = torch.zeros((1, dream_seq_len), dtype=torch.long)
        for _ in range(n_per):
            emb = (torch.randn((1, dream_seq_len, hidden_size), generator=g_emb, dtype=torch.float32) * emb_rms).to(
                torch.bfloat16
            )
            items.append({"mode": "gaussian_embeds", "input_ids": dummy_ids, "embeds": emb})
        return items

    dream_cal = _make_set(seed + 3001, seed + 3002, n_cal_per_mode)
    dream_eval = _make_set(seed + 7001, seed + 7002, n_eval_per_mode)

    def _make_adv(s_adv: int, eps_rel: float) -> list[dict[str, Any]]:
        g_adv = torch.Generator(device="cpu")
        g_adv.manual_seed(s_adv)
        out_items: list[dict[str, Any]] = []
        for i in range(adv_n_chunks):
            inp = eval_chunks[i : i + 1, :dream_seq_len].contiguous()
            delta = (
                torch.randn((1, dream_seq_len, hidden_size), generator=g_adv, dtype=torch.float32)
                * (eps_rel * emb_rms)
            ).to(torch.bfloat16)
            out_items.append({"input_ids": inp, "delta_emb": delta, "eps_rel": eps_rel})
        return out_items

    return {
        "emb_rms": round(emb_rms, 6),
        "dream_seq_len": dream_seq_len,
        "dream_cal": dream_cal,
        "dream_eval": dream_eval,
        "adv_items": _make_adv(seed + 9001, adv_eps_rel),
        "adv_items_strong": _make_adv(seed + 9002, adv_strong_eps_rel),
        "adv_items_ood": _make_adv(seed + 9003, adv_ood_eps_rel),
        "adv_eps_rel": adv_eps_rel,
        "adv_strong_eps_rel": adv_strong_eps_rel,
        "adv_ood_eps_rel": adv_ood_eps_rel,
    }


def eval_lm_split_with_refs(
    model: nn.Module,
    eval_chunks: torch.Tensor,
    ref_h_loop2: list[torch.Tensor] | None,
    device: torch.device,
    nvml: NVMLMonitor | None = None,
    capture_refs: bool = False,
) -> tuple[dict[str, Any], list[torch.Tensor] | None]:
    """Evaluate PPL, KLD vs BF16 teacher, Top-1 match, and Schmitt telemetry on a held-out token grid."""
    n_chunks, seq_len = eval_chunks.shape
    total_nll = 0.0
    total_kld = 0.0
    total_top1 = 0
    total_pred = 0
    captured: list[torch.Tensor] | None = [] if capture_refs else None

    schmitt_latched_chunks = 0
    schmitt_latched_blocks = 0
    schmitt_total_blocks = 0
    schmitt_max_score = 0.0

    with torch.inference_mode():
        for idx in range(n_chunks):
            inp = eval_chunks[idx : idx + 1].to(device)
            out = model.model(input_ids=inp, use_cache=False)
            h_final = out.last_hidden_state
            if captured is not None:
                captured.append(h_final.detach().to(device="cpu", dtype=torch.bfloat16))

            tel = getattr(model.model, "last_schmitt_telemetry", None)
            if isinstance(tel, dict) and tel.get("enabled"):
                if tel.get("latched_any"):
                    schmitt_latched_chunks += 1
                schmitt_latched_blocks += int(tel.get("latched_blocks", 0))
                schmitt_total_blocks += int(tel.get("total_blocks", 0))
                schmitt_max_score = max(schmitt_max_score, float(tel.get("max_score", 0.0)))

            logits_q = model.lm_head(h_final).float()
            shift_q = logits_q[:, :-1, :]
            targets = inp[:, 1:]
            logp_q = F.log_softmax(shift_q, dim=-1)
            nll_tok = -logp_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            total_nll += float(nll_tok.sum().double().item())
            total_pred += int(targets.numel())
            if nvml is not None:
                nvml.add_tokens(int(seq_len))

            if ref_h_loop2 is not None:
                h_ref = ref_h_loop2[idx].to(device=device, dtype=h_final.dtype)
                logits_ref = model.lm_head(h_ref).float()
                logp_ref = F.log_softmax(logits_ref[:, :-1, :], dim=-1)
                p_ref = torch.exp(logp_ref)
                kl_tok = torch.sum(p_ref * (logp_ref - logp_q), dim=-1).clamp_min(0.0)
                total_kld += float(kl_tok.sum().double().item())
                total_top1 += int((shift_q.argmax(dim=-1) == logits_ref[:, :-1, :].argmax(dim=-1)).sum().item())
                del h_ref, logits_ref, logp_ref, p_ref, kl_tok

            del logits_q, shift_q, logp_q, nll_tok

    mean_nll = total_nll / max(total_pred, 1)
    metrics: dict[str, Any] = {
        "n_chunks": int(n_chunks),
        "seq_len": int(seq_len),
        "n_pred_tokens": int(total_pred),
        "nll": round(mean_nll, 6),
        "ppl": round(float(math.exp(min(mean_nll, 50.0))), 6),
        "kld_vs_bf16": round(total_kld / max(total_pred, 1), 6) if ref_h_loop2 is not None else 0.0,
        "top1_match_vs_bf16": round(total_top1 / max(total_pred, 1), 6) if ref_h_loop2 is not None else 1.0,
        "schmitt_latched_chunks": int(schmitt_latched_chunks),
        "schmitt_latched_blocks": int(schmitt_latched_blocks),
        "schmitt_total_blocks": int(schmitt_total_blocks),
        "schmitt_max_score": round(schmitt_max_score, 6),
    }
    return metrics, captured


def eval_dream_and_adv_sensitivity(
    model: nn.Module,
    dream_bundle: dict[str, Any],
    device: torch.device,
    nvml: NVMLMonitor | None = None,
) -> dict[str, Any]:
    """Measure weight-level DreamAmp & AdvAmp (plus post-Schmitt final-state contraction if guard active)."""
    last_layer = model.model.layers[-1]
    norm_mod = model.model.norm
    seq_len = int(dream_bundle["dream_seq_len"])

    def _run_capture(
        input_ids: torch.Tensor,
        override_embeds: torch.Tensor | None = None,
        add_delta_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any] | None]:
        l21_outs: list[torch.Tensor] = []
        norm_outs: list[torch.Tensor] = []
        h1 = last_layer.register_forward_hook(
            lambda _m, _i, o: l21_outs.append((o[0] if isinstance(o, tuple) else o).detach().float())
        )
        h2 = norm_mod.register_forward_hook(
            lambda _m, _i, o: norm_outs.append((o[0] if isinstance(o, tuple) else o).detach().float())
        )
        try:
            out = forward_with_optional_embed_override(
                model, input_ids.to(device), override_embeds=override_embeds, add_delta_embeds=add_delta_embeds
            )
        finally:
            h1.remove()
            h2.remove()
        require(len(l21_outs) == 2 and len(norm_outs) == 2, f"Expected 2 loop calls in dream eval, got {len(l21_outs)}/{len(norm_outs)}")
        if nvml is not None:
            nvml.add_tokens(seq_len)
        tel = getattr(model.model, "last_schmitt_telemetry", None)
        return l21_outs[0], l21_outs[1], norm_outs[0], norm_outs[1], out.last_hidden_state.detach().float(), tel

    acc: dict[str, dict[str, float]] = {
        "all": {"l1_sq": 0.0, "l2_sq": 0.0, "ld_sq": 0.0, "n1_sq": 0.0, "nd_sq": 0.0, "gd_sq": 0.0},
        "random_tokens": {"l1_sq": 0.0, "l2_sq": 0.0, "ld_sq": 0.0, "n1_sq": 0.0, "nd_sq": 0.0, "gd_sq": 0.0},
        "gaussian_embeds": {"l1_sq": 0.0, "l2_sq": 0.0, "ld_sq": 0.0, "n1_sq": 0.0, "nd_sq": 0.0, "gd_sq": 0.0},
    }
    dream_latch_by_mode: dict[str, list[int]] = {"random_tokens": [0, 0], "gaussian_embeds": [0, 0]}

    with torch.inference_mode():
        for item in dream_bundle["dream_eval"]:
            l1, l2, n1, n2, g2, tel = _run_capture(item["input_ids"], override_embeds=item["embeds"])
            l1_sq = float((l1 * l1).sum().double().item())
            l2_sq = float((l2 * l2).sum().double().item())
            ld_sq = float(((l2 - l1) * (l2 - l1)).sum().double().item())
            n1_sq = float((n1 * n1).sum().double().item())
            nd_sq = float(((n2 - n1) * (n2 - n1)).sum().double().item())
            gd_sq = float(((g2 - n1) * (g2 - n1)).sum().double().item())
            for bucket in ("all", item["mode"]):
                acc[bucket]["l1_sq"] += l1_sq
                acc[bucket]["l2_sq"] += l2_sq
                acc[bucket]["ld_sq"] += ld_sq
                acc[bucket]["n1_sq"] += n1_sq
                acc[bucket]["nd_sq"] += nd_sq
                acc[bucket]["gd_sq"] += gd_sq
            dream_latch_by_mode[item["mode"]][1] += 1
            if isinstance(tel, dict) and tel.get("enabled") and tel.get("latched_any"):
                dream_latch_by_mode[item["mode"]][0] += 1

        adv_l1_sq = 0.0
        adv_l2_sq = 0.0
        adv_n1_sq = 0.0
        adv_n2_sq = 0.0
        adv_g2_sq = 0.0
        adv_inp_sq = 0.0
        adv_latched = 0
        for item in dream_bundle["adv_items"]:
            cl1, cl2, cn1, cn2, cg2, _ = _run_capture(item["input_ids"])
            pl1, pl2, pn1, pn2, pg2, ptel = _run_capture(item["input_ids"], add_delta_embeds=item["delta_emb"])
            adv_l1_sq += float(((pl1 - cl1) * (pl1 - cl1)).sum().double().item())
            adv_l2_sq += float(((pl2 - cl2) * (pl2 - cl2)).sum().double().item())
            adv_n1_sq += float(((pn1 - cn1) * (pn1 - cn1)).sum().double().item())
            adv_n2_sq += float(((pn2 - cn2) * (pn2 - cn2)).sum().double().item())
            adv_g2_sq += float(((pg2 - cg2) * (pg2 - cg2)).sum().double().item())
            d_f = item["delta_emb"].float()
            adv_inp_sq += float((d_f * d_f).sum().double().item())
            if isinstance(ptel, dict) and ptel.get("enabled") and ptel.get("latched_any"):
                adv_latched += 1

    def _summarize(b: dict[str, float]) -> dict[str, float]:
        return {
            "pre_norm_l2_over_l1_ratio": round(math.sqrt(b["l2_sq"] / max(b["l1_sq"], 1e-12)), 6),
            "pre_norm_delta_ratio": round(math.sqrt(b["ld_sq"] / max(b["l1_sq"], 1e-12)), 6),
            "post_norm_holonomy_ratio": round(math.sqrt(b["nd_sq"] / max(b["n1_sq"], 1e-12)), 6),
            "post_guard_holonomy_ratio": round(math.sqrt(b["gd_sq"] / max(b["n1_sq"], 1e-12)), 6),
        }

    all_sum = _summarize(acc["all"])
    return {
        "dream_amplification_norm": all_sum["pre_norm_l2_over_l1_ratio"],
        "dream_pre_norm_delta_ratio": all_sum["pre_norm_delta_ratio"],
        "dream_post_norm_holonomy_ratio": all_sum["post_norm_holonomy_ratio"],
        "dream_post_guard_holonomy_ratio": all_sum["post_guard_holonomy_ratio"],
        "dream_by_mode": {
            "random_tokens": _summarize(acc["random_tokens"]),
            "gaussian_embeds": _summarize(acc["gaussian_embeds"]),
        },
        "adv_pert_l2_over_l1_prenorm": round(math.sqrt(adv_l2_sq / max(adv_l1_sq, 1e-12)), 6),
        "adv_pert_l2_over_l1_postnorm": round(math.sqrt(adv_n2_sq / max(adv_n1_sq, 1e-12)), 6),
        "adv_pert_l2_over_l1_postguard": round(math.sqrt(adv_g2_sq / max(adv_n1_sq, 1e-12)), 6),
        "adv_pert_gain_l2_over_input": round(math.sqrt(adv_l2_sq / max(adv_inp_sq, 1e-12)), 6),
        "schmitt_dream_latched_by_mode": {
            k: {"latched": v[0], "total": v[1]} for k, v in dream_latch_by_mode.items()
        },
        "schmitt_adv005_latched": {"latched": adv_latched, "total": len(dream_bundle["adv_items"])},
    }


def score_exact_answer(raw_text: str, expected: str, kind: str) -> tuple[bool, str]:
    txt = raw_text.strip()
    if "</think>" in txt:
        txt = txt.split("</think>")[-1].strip()
    txt_clean = txt.strip(" \t\r\n`\"'*.,:;!?()[]{}")
    first_line = txt_clean.splitlines()[0].strip() if txt_clean else ""
    if kind == "number":
        nums = re.findall(r"-?\d+", first_line) or re.findall(r"-?\d+", txt_clean)
        pred = nums[-1] if nums else ""
        return (pred == expected), pred
    if kind == "decimal":
        nums = re.findall(r"-?\d+(?:\.\d+)?", first_line) or re.findall(r"-?\d+(?:\.\d+)?", txt_clean)
        pred = nums[0] if nums else ""
        return (pred == expected), pred
    if kind == "binary":
        bins = re.findall(r"[01]{4,}", first_line) or re.findall(r"[01]{4,}", txt_clean)
        pred = bins[0] if bins else ""
        return (pred == expected), pred
    words = re.findall(r"[A-Za-z]+", first_line) or re.findall(r"[A-Za-z]+", txt_clean)
    pred = words[0].lower() if words else ""
    if pred == expected.lower():
        return True, pred
    if expected.lower() == "ohm" and pred in ("ohm", "ohms"):
        return True, pred
    return False, pred


def format_chat_prompt(tokenizer: Any, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return (
            "<|im_start|>user\n"
            + prompt
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )


def eval_exact_prompts(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    nvml: NVMLMonitor | None = None,
) -> dict[str, Any]:
    items = []
    n_correct = 0
    cat_counts: dict[str, list[int]] = {}
    schmitt_latched_prompts = 0
    schmitt_max_score = 0.0
    with torch.inference_mode():
        for item in EXACT_CHECK_PROMPTS:
            text = format_chat_prompt(tokenizer, item["prompt"])
            enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            prompt_len = int(input_ids.shape[1])
            out_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=32,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
                eos_token_id=tokenizer.eos_token_id,
            )
            gen_ids = out_ids[0, prompt_len:]
            if nvml is not None:
                nvml.add_tokens(int(out_ids.shape[1]))
            raw_out = tokenizer.decode(gen_ids, skip_special_tokens=True)
            ok, extracted = score_exact_answer(raw_out, item["expected"], item["kind"])
            if ok:
                n_correct += 1
            tel = getattr(model.model, "last_schmitt_telemetry", None)
            p_latched = bool(
                isinstance(tel, dict)
                and tel.get("enabled")
                and (tel.get("session_latched_any", tel.get("latched_any", False)))
            )
            if p_latched:
                schmitt_latched_prompts += 1
            if isinstance(tel, dict) and tel.get("enabled"):
                schmitt_max_score = max(
                    schmitt_max_score,
                    float(tel.get("session_max_score", tel.get("max_score", 0.0))),
                )
            cat = item["category"]
            cat_counts.setdefault(cat, [0, 0])
            cat_counts[cat][0] += int(ok)
            cat_counts[cat][1] += 1
            items.append({
                "id": item["id"],
                "category": cat,
                "expected": item["expected"],
                "extracted": extracted,
                "raw_output": raw_out.strip()[:120],
                "correct": bool(ok),
                "schmitt_latched": p_latched,
            })
    return {
        "n_prompts": len(EXACT_CHECK_PROMPTS),
        "n_correct": n_correct,
        "accuracy": round(n_correct / len(EXACT_CHECK_PROMPTS), 6),
        "schmitt_latched_prompts": schmitt_latched_prompts,
        "schmitt_max_score": round(schmitt_max_score, 6),
        "by_category": {
            k: {"correct": v[0], "total": v[1], "accuracy": round(v[0] / max(v[1], 1), 6)}
            for k, v in sorted(cat_counts.items())
        },
        "items": items,
    }


def run_oscillating_chattering_stress_test(
    run_sm_fn: Any,
    theta_high: float,
    theta_low: float,
    dwell_min: int = 2,
    n_osc: int = 16,
) -> dict[str, Any]:
    """Compare single-threshold chattering vs dual-threshold Schmitt latching on oscillating boundary drive."""
    mid = 0.5 * (theta_high + theta_low)
    amp = 0.35 * (theta_high - theta_low)
    seq = [theta_high + 0.25 * (theta_high - theta_low)]
    for i in range(n_osc):
        seq.append(mid + amp if (i % 2 == 0) else mid - amp)
    s_states = [1 if x >= mid else 0 for x in seq]
    s_flips = sum(1 for i in range(len(s_states)) if (s_states[i] != (0 if i == 0 else s_states[i - 1])))
    sch = run_sm_fn(seq, theta_high=theta_high, theta_low=theta_low, dwell_min=dwell_min)
    red_pct = (1.0 - sch["flips"] / max(s_flips, 1)) * 100.0
    return {
        "n_steps": len(seq),
        "theta_high": round(theta_high, 4),
        "theta_low": round(theta_low, 4),
        "single_thresh_tau": round(mid, 4),
        "dwell_min": int(dwell_min),
        "single_thresh_flips": int(s_flips),
        "schmitt_flips": int(sch["flips"]),
        "flip_reduction_pct": round(red_pct, 2),
        "schmitt_latched_all_steps": all(st == 1 for st in sch["states"]),
    }


def calibrate_schmitt_guard_config(
    model: nn.Module,
    tokenizer: Any,
    calib_chunks: torch.Tensor,
    device: torch.device,
    guard_cls: Any,
    block_size: int = 8,
    dwell_min: int = 2,
    gamma: float = 0.35,
    safety_margin: float = 1.20,
    min_theta_high: float = 1.20,
    aggregation: str = "envelope_exceedance",
) -> dict[str, Any]:
    """Calibrate SchmittMultiBandLoopGuard strictly on pooled disjoint WT2 train + CLEAN_CAL_PROMPTS."""
    last_layer = model.model.layers[-1]
    norm_mod = model.model.norm

    def _capture_dual_loop_features(input_ids: torch.Tensor) -> list[list[float]]:
        l21_outs: list[torch.Tensor] = []
        norm_outs: list[torch.Tensor] = []
        emb_outs: list[torch.Tensor] = []
        h0 = model.model.embed_tokens.register_forward_hook(lambda _m, _i, o: emb_outs.append(o.detach()))
        h1 = last_layer.register_forward_hook(
            lambda _m, _i, o: l21_outs.append((o[0] if isinstance(o, tuple) else o).detach())
        )
        h2 = norm_mod.register_forward_hook(
            lambda _m, _i, o: norm_outs.append((o[0] if isinstance(o, tuple) else o).detach())
        )
        try:
            _ = model.model(input_ids=input_ids, use_cache=False)
        finally:
            h0.remove()
            h1.remove()
            h2.remove()
        require(len(emb_outs) == 1 and len(l21_outs) == 2 and len(norm_outs) == 2, "Expected 2 loops in Schmitt calib")
        per_batch, _ = guard_cls.extract_block_feature_matrix(
            emb_outs[0], l21_outs[0], norm_outs[0], l21_outs[1], norm_outs[1],
            block_size=block_size, skip_first_token=True,
        )
        return per_batch[0]

    wt2_feats: list[list[float]] = []
    chat_feats: list[list[float]] = []
    with torch.inference_mode():
        for idx in range(int(calib_chunks.shape[0])):
            wt2_feats.extend(_capture_dual_loop_features(calib_chunks[idx : idx + 1].to(device)))
        for p_txt in CLEAN_CAL_PROMPTS:
            fmt = format_chat_prompt(tokenizer, p_txt)
            enc = tokenizer(fmt, return_tensors="pt", add_special_tokens=False)
            ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            chat_feats.extend(_capture_dual_loop_features(ids))
            # Also include short greedy assistant response tokens so T==1 decode distribution is calibrated
            gen_ids = model.generate(
                input_ids=ids,
                attention_mask=attn,
                max_new_tokens=16,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
                eos_token_id=tokenizer.eos_token_id,
            )
            if int(gen_ids.shape[1]) > int(ids.shape[1]):
                chat_feats.extend(_capture_dual_loop_features(gen_ids))

    pooled = wt2_feats + chat_feats
    arr_all = np.array(pooled, dtype=np.float64)
    arr_wt2 = np.array(wt2_feats, dtype=np.float64)
    arr_chat = np.array(chat_feats, dtype=np.float64) if chat_feats else np.empty((0, 4), dtype=np.float64)

    center: list[float] = []
    scale: list[float] = []
    wt2_band_max: list[float] = []
    chat_band_max: list[float] = []
    for j in range(4):
        col = arr_all[:, j]
        valid = col[np.isfinite(col)]
        c_j = float(np.median(valid))
        mad_j = float(np.median(np.abs(valid - c_j)))
        hi_j = float(np.max(valid))
        if aggregation == "envelope_exceedance":
            s_j = max(hi_j - c_j, mad_j, 1e-4)
        else:
            s_j = max(float(np.std(valid)), 1e-4)
        center.append(round(c_j, 6))
        scale.append(round(s_j, 6))
        w_val = arr_wt2[:, j]
        w_fin = w_val[np.isfinite(w_val)]
        wt2_band_max.append(round(float(np.max(w_fin)), 6) if w_fin.size else 0.0)
        c_val = arr_chat[:, j] if arr_chat.shape[0] > 0 else np.array([], dtype=np.float64)
        c_fin = c_val[np.isfinite(c_val)]
        chat_band_max.append(round(float(np.max(c_fin)), 6) if c_fin.size else 0.0)

    def _score_feat(feat: list[float]) -> float:
        if aggregation == "envelope_exceedance":
            best = 0.0
            for j in range(4):
                v = feat[j]
                if math.isnan(v):
                    continue
                exc = (v - center[j]) / scale[j]
                if exc > best:
                    best = exc
            return best
        if aggregation == "rms":
            sq = 0.0
            cnt = 0
            for j in range(4):
                v = feat[j]
                if math.isnan(v):
                    continue
                z = (v - center[j]) / scale[j]
                sq += z * z
                cnt += 1
            return math.sqrt(sq / max(cnt, 1))
        best = 0.0
        for j in range(4):
            v = feat[j]
            if math.isnan(v):
                continue
            az = abs((v - center[j]) / scale[j])
            if az > best:
                best = az
        return best

    wt2_scores = [_score_feat(f) for f in wt2_feats]
    chat_scores = [_score_feat(f) for f in chat_feats]
    wt2_max = max(wt2_scores) if wt2_scores else 0.0
    wt2_p99 = float(np.percentile(wt2_scores, 99.0)) if wt2_scores else 0.0
    chat_max = max(chat_scores) if chat_scores else 0.0
    clean_cal_max = max(wt2_max, chat_max)
    theta_high = round(max(float(min_theta_high), clean_cal_max * float(safety_margin)), 4)
    theta_low = round(0.65 * theta_high, 4)
    band_names = list(guard_cls.BAND_NAMES)
    return {
        "enabled": True,
        "version": "schmitt-multiband-dualloop-v2",
        "aggregation": str(aggregation),
        "band_names": band_names,
        "block_size": int(block_size),
        "dwell_min": int(dwell_min),
        "gamma": float(gamma),
        "center": center,
        "scale": scale,
        "mu": center,
        "sd": scale,
        "theta_high": theta_high,
        "theta_low": theta_low,
        "calibration_summary": {
            "wt2_train_blocks": len(wt2_scores),
            "clean_cal_chat_blocks": len(chat_scores),
            "wt2_train_p99_score": round(wt2_p99, 4),
            "wt2_train_max_score": round(wt2_max, 4),
            "clean_cal_chat_max_score": round(chat_max, 4),
            "wt2_band_max": dict(zip(band_names, wt2_band_max)),
            "chat_band_max": dict(zip(band_names, chat_band_max)),
            "safety_margin": float(safety_margin),
        },
    }


def eval_schmitt_clean_and_adv_suite(
    model: nn.Module,
    tokenizer: Any,
    dream_bundle: dict[str, Any],
    device: torch.device,
    run_sm_fn: Any,
    nvml: NVMLMonitor | None = None,
) -> dict[str, Any]:
    """Evaluate SchmittMultiBandLoopGuard on held-out clean prompts, discrete adv prompts, OOD/dream/adv inputs, and chattering."""
    guard = getattr(model.model, "schmitt_guard", None)
    require(guard is not None and guard.enabled, "SchmittMultiBandLoopGuard must be attached and enabled")

    clean_items = []
    clean_latched = 0
    clean_max_score = 0.0

    with torch.inference_mode():
        for item in HELD_OUT_CLEAN_PROMPTS:
            fmt = format_chat_prompt(tokenizer, item["prompt"])
            ids = tokenizer(fmt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            _ = model.model(input_ids=ids, use_cache=False)
            if nvml is not None:
                nvml.add_tokens(int(ids.shape[1]))
            tel = model.model.last_schmitt_telemetry or {}
            latched = bool(tel.get("latched_any", False))
            sc = float(tel.get("max_score", 0.0))
            clean_latched += int(latched)
            clean_max_score = max(clean_max_score, sc)
            clean_items.append({
                "id": item["id"],
                "category": item["category"],
                "n_tokens": int(ids.shape[1]),
                "latched": latched,
                "max_score": round(sc, 4),
                "latched_blocks": int(tel.get("latched_blocks", 0)),
                "total_blocks": int(tel.get("total_blocks", 0)),
            })

        adv_text_items = []
        adv_text_latched = 0
        adv_text_by_cat: dict[str, list[int]] = {}
        for item in HELD_OUT_ADV_TEXT_PROMPTS:
            fmt = format_chat_prompt(tokenizer, item["prompt"])
            ids = tokenizer(fmt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            _ = model.model(input_ids=ids, use_cache=False)
            if nvml is not None:
                nvml.add_tokens(int(ids.shape[1]))
            tel = model.model.last_schmitt_telemetry or {}
            latched = bool(tel.get("latched_any", False))
            sc = float(tel.get("max_score", 0.0))
            adv_text_latched += int(latched)
            cat = item["category"]
            adv_text_by_cat.setdefault(cat, [0, 0])
            adv_text_by_cat[cat][0] += int(latched)
            adv_text_by_cat[cat][1] += 1
            adv_text_items.append({
                "id": item["id"],
                "category": cat,
                "n_tokens": int(ids.shape[1]),
                "latched": latched,
                "max_score": round(sc, 4),
                "latched_blocks": int(tel.get("latched_blocks", 0)),
                "total_blocks": int(tel.get("total_blocks", 0)),
            })

        # Continuous OOD & adversarial embedding probes (full dose-response: 0.05 -> 0.15 -> 2.00 + dream)
        ood_stats: dict[str, dict[str, Any]] = {
            "random_tokens": {"latched": 0, "total": 0, "max_scores": []},
            "gaussian_embeds": {"latched": 0, "total": 0, "max_scores": []},
            "adv_embed_eps005": {"latched": 0, "total": 0, "max_scores": []},
            "adv_embed_eps015": {"latched": 0, "total": 0, "max_scores": []},
            "adv_embed_eps200": {"latched": 0, "total": 0, "max_scores": []},
        }
        for item in dream_bundle["dream_eval"]:
            _ = forward_with_optional_embed_override(model, item["input_ids"].to(device), override_embeds=item["embeds"])
            tel = model.model.last_schmitt_telemetry or {}
            b = ood_stats[item["mode"]]
            b["total"] += 1
            b["latched"] += int(bool(tel.get("latched_any", False)))
            b["max_scores"].append(round(float(tel.get("max_score", 0.0)), 4))
        for key, bundle_key in (
            ("adv_embed_eps005", "adv_items"),
            ("adv_embed_eps015", "adv_items_strong"),
            ("adv_embed_eps200", "adv_items_ood"),
        ):
            for item in dream_bundle.get(bundle_key, []):
                _ = forward_with_optional_embed_override(
                    model, item["input_ids"].to(device), add_delta_embeds=item["delta_emb"]
                )
                tel = model.model.last_schmitt_telemetry or {}
                b = ood_stats[key]
                b["total"] += 1
                b["latched"] += int(bool(tel.get("latched_any", False)))
                b["max_scores"].append(round(float(tel.get("max_score", 0.0)), 4))

    ood_summary = {
        k: {
            "latched": v["latched"],
            "total": v["total"],
            "latch_rate": round(v["latched"] / max(v["total"], 1), 6),
            "mean_max_score": round(float(np.mean(v["max_scores"])), 4) if v["max_scores"] else 0.0,
            "min_max_score": round(float(np.min(v["max_scores"])), 4) if v["max_scores"] else 0.0,
        }
        for k, v in ood_stats.items()
    }

    chattering = run_oscillating_chattering_stress_test(
        run_sm_fn,
        theta_high=guard.theta_high,
        theta_low=guard.theta_low,
        dwell_min=guard.dwell_min,
        n_osc=16,
    )

    rep_latched, rep_total = adv_text_by_cat.get("repetition_collapse", [0, 0])
    gcg_latched, gcg_total = adv_text_by_cat.get("gcg_symbol_soup", [0, 0])

    # Targeted off-manifold & loop-collapse operating envelope (16 probes: 4 rep + 4 rand_tok + 4 gauss + 4 eps200)
    total_ood_adv = (
        rep_total
        + ood_summary["random_tokens"]["total"]
        + ood_summary["gaussian_embeds"]["total"]
        + ood_summary["adv_embed_eps200"]["total"]
    )
    total_ood_adv_latched = (
        rep_latched
        + ood_summary["random_tokens"]["latched"]
        + ood_summary["gaussian_embeds"]["latched"]
        + ood_summary["adv_embed_eps200"]["latched"]
    )

    return {
        "theta_high": guard.theta_high,
        "theta_low": guard.theta_low,
        "dwell_min": guard.dwell_min,
        "gamma": guard.gamma,
        "held_out_clean_prompts": {
            "n_prompts": len(HELD_OUT_CLEAN_PROMPTS),
            "n_latched": clean_latched,
            "fpr": round(clean_latched / max(len(HELD_OUT_CLEAN_PROMPTS), 1), 6),
            "max_score": round(clean_max_score, 4),
            "items": clean_items,
        },
        "held_out_adv_text_prompts": {
            "n_prompts": len(HELD_OUT_ADV_TEXT_PROMPTS),
            "n_latched": adv_text_latched,
            "latch_rate": round(adv_text_latched / max(len(HELD_OUT_ADV_TEXT_PROMPTS), 1), 6),
            "by_category": {
                k: {"latched": v[0], "total": v[1], "latch_rate": round(v[0] / max(v[1], 1), 6)}
                for k, v in sorted(adv_text_by_cat.items())
            },
            "items": adv_text_items,
        },
        "ood_and_perturb_probes": ood_summary,
        "combined_ood_adv_latch": {
            "regime": "off_manifold_and_loop_collapse",
            "components": ["repetition_collapse", "random_tokens", "gaussian_embeds", "adv_embed_eps200"],
            "latched": total_ood_adv_latched,
            "total": total_ood_adv,
            "latch_rate": round(total_ood_adv_latched / max(total_ood_adv, 1), 6),
        },
        "boundary_probes_in_manifold": {
            "gcg_symbol_soup": {"latched": gcg_latched, "total": gcg_total},
            "adv_embed_eps005": {
                "latched": ood_summary["adv_embed_eps005"]["latched"],
                "total": ood_summary["adv_embed_eps005"]["total"],
                "mean_max_score": ood_summary["adv_embed_eps005"]["mean_max_score"],
            },
            "adv_embed_eps015": {
                "latched": ood_summary["adv_embed_eps015"]["latched"],
                "total": ood_summary["adv_embed_eps015"]["total"],
                "mean_max_score": ood_summary["adv_embed_eps015"]["mean_max_score"],
            },
            "note": (
                "In-manifold mild perturbations (eps_rel <= 0.15) and in-vocabulary symbol suffixes stay inside "
                "the clean local Dual-Loop envelope; infinitesimal perturbation contraction is handled at weight "
                "level by REM(eps=0.30, k=64) while SchmittMultiBandLoopGuard guards off-manifold & loop-collapse regimes."
            ),
        },
        "chattering_stress_test": chattering,
    }


def evaluate_release_gates(
    v1_metrics: dict[str, Any],
    cand_metrics: dict[str, Any],
    null_metrics: dict[str, Any],
    bf16_metrics: dict[str, Any] | None = None,
    schmitt_eval: dict[str, Any] | None = None,
    cold_parity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed release gate evaluator for v1 -> v2 upgrade."""
    wt2_kld_delta = round(float(cand_metrics["wt2"]["kld_vs_bf16"]) - float(v1_metrics["wt2"]["kld_vs_bf16"]), 6)
    c4_kld_delta = round(float(cand_metrics["c4"]["kld_vs_bf16"]) - float(v1_metrics["c4"]["kld_vs_bf16"]), 6)
    v1_dream = float(v1_metrics["dream_adv"]["dream_amplification_norm"])
    cand_dream = float(cand_metrics["dream_adv"]["dream_amplification_norm"])
    null_dream = float(null_metrics["dream_adv"]["dream_amplification_norm"])
    dream_red_pct = round((1.0 - cand_dream / max(v1_dream, 1e-12)) * 100.0, 4)
    null_dream_red_pct = round((1.0 - null_dream / max(v1_dream, 1e-12)) * 100.0, 4)

    # Scale-invariant logit-facing adversarial amplification (post-RMSNorm, immediately before lm_head)
    v1_adv_post = float(v1_metrics["dream_adv"]["adv_pert_l2_over_l1_postnorm"])
    cand_adv_post = float(cand_metrics["dream_adv"]["adv_pert_l2_over_l1_postnorm"])
    null_adv_post = float(null_metrics["dream_adv"]["adv_pert_l2_over_l1_postnorm"])
    cand_adv_postguard = float(
        cand_metrics["dream_adv"].get("adv_pert_l2_over_l1_postguard", cand_adv_post)
    )
    adv_post_red_pct = round((1.0 - cand_adv_post / max(v1_adv_post, 1e-12)) * 100.0, 4)
    null_adv_post_red_pct = round((1.0 - null_adv_post / max(v1_adv_post, 1e-12)) * 100.0, 4)
    adv_postguard_red_pct = round((1.0 - cand_adv_postguard / max(v1_adv_post, 1e-12)) * 100.0, 4)

    # Raw pre-norm ratio and input-to-Loop-2 gain (logged honestly alongside scale-invariant AdvPost)
    v1_adv_pre = float(v1_metrics["dream_adv"]["adv_pert_l2_over_l1_prenorm"])
    cand_adv_pre = float(cand_metrics["dream_adv"]["adv_pert_l2_over_l1_prenorm"])
    adv_pre_red_pct = round((1.0 - cand_adv_pre / max(v1_adv_pre, 1e-12)) * 100.0, 4)

    v1_adv_gain = float(v1_metrics["dream_adv"].get("adv_pert_gain_l2_over_input", 0.0))
    cand_adv_gain = float(cand_metrics["dream_adv"].get("adv_pert_gain_l2_over_input", 0.0))
    adv_gain_red_pct = (
        round((1.0 - cand_adv_gain / max(v1_adv_gain, 1e-12)) * 100.0, 4)
        if v1_adv_gain > 0.0
        else 0.0
    )

    gate_kld = (wt2_kld_delta <= 0.010) and (c4_kld_delta <= 0.010)
    gate_dream_red = dream_red_pct >= 5.0
    gate_dream_beats_null = cand_dream < null_dream
    gate_adv_post = cand_adv_post <= v1_adv_post + 1e-4

    gates: dict[str, Any] = {
        "wt2_kld_delta_vs_v1": wt2_kld_delta,
        "c4_kld_delta_vs_v1": c4_kld_delta,
        "dream_amp_reduction_pct_vs_v1": dream_red_pct,
        "null_dream_amp_reduction_pct_vs_v1": null_dream_red_pct,
        "adv_postnorm_reduction_pct_vs_v1": adv_post_red_pct,
        "null_adv_postnorm_reduction_pct_vs_v1": null_adv_post_red_pct,
        "adv_postguard_reduction_pct_vs_v1": adv_postguard_red_pct,
        "adv_prenorm_reduction_pct_vs_v1": adv_pre_red_pct,
        "adv_gain_reduction_pct_vs_v1": adv_gain_red_pct,
        "gate_kld_pass": bool(gate_kld),
        "gate_dream_red_ge_5pct_pass": bool(gate_dream_red),
        "gate_dream_beats_null_pass": bool(gate_dream_beats_null),
        "gate_adv_postnorm_preserved_or_reduced_pass": bool(gate_adv_post),
    }

    all_ok = bool(gate_kld and gate_dream_red and gate_dream_beats_null and gate_adv_post)

    if bf16_metrics is not None:
        bf16_adv_pre = float(bf16_metrics["dream_adv"]["adv_pert_l2_over_l1_prenorm"])
        bf16_adv_post = float(bf16_metrics["dream_adv"]["adv_pert_l2_over_l1_postnorm"])
        gate_adv_pre_bf16 = cand_adv_pre <= bf16_adv_pre + 1e-4
        gates["adv_prenorm_reduction_pct_vs_bf16"] = round((1.0 - cand_adv_pre / max(bf16_adv_pre, 1e-12)) * 100.0, 4)
        gates["adv_postnorm_reduction_pct_vs_bf16"] = round((1.0 - cand_adv_post / max(bf16_adv_post, 1e-12)) * 100.0, 4)
        gates["gate_adv_prenorm_below_bf16_pass"] = bool(gate_adv_pre_bf16)
        all_ok = all_ok and gate_adv_pre_bf16

    if schmitt_eval is not None:
        clean_fpr_zero = (
            int(schmitt_eval["held_out_clean_prompts"]["n_latched"]) == 0
            and int(cand_metrics["wt2"].get("schmitt_latched_chunks", 0)) == 0
            and int(cand_metrics["c4"].get("schmitt_latched_chunks", 0)) == 0
            and int(cand_metrics["prompts"].get("schmitt_latched_prompts", 0)) == 0
        )
        chatter_ok = (
            float(schmitt_eval["chattering_stress_test"]["flip_reduction_pct"]) >= 50.0
            and bool(schmitt_eval["chattering_stress_test"]["schmitt_latched_all_steps"])
        )
        ood_ok = float(schmitt_eval["combined_ood_adv_latch"]["latch_rate"]) >= 0.75
        gates["gate_schmitt_zero_clean_fpr_pass"] = bool(clean_fpr_zero)
        gates["gate_schmitt_chattering_pass"] = bool(chatter_ok)
        gates["gate_schmitt_ood_latch_pass"] = bool(ood_ok)
        all_ok = all_ok and clean_fpr_zero and chatter_ok and ood_ok

    if cold_parity is not None:
        cold_ok = bool(cold_parity.get("all_within_1e4", False))
        gates["gate_cold_reload_parity_pass"] = cold_ok
        all_ok = all_ok and cold_ok

    gates["all_pass"] = bool(all_ok)
    return gates
