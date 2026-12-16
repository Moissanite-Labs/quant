#!/usr/bin/env python3
"""Stage D0 Preflight & Failure-Mining Rollout for Goedel-Prover-V2-8B (Pure-Init Lean 4.36.0).

Runs strictly on HF Cloud GPU (l40sx1 / l4x1). Generates candidate proofs for the locked
d0_val_32.jsonl split under two prompt/thinking modes (mode_direct and mode_think)
and exports compact JSONL candidates for 100% exact offline grading via local
Lean 4.36.0 + `leanchecker --fresh` (zero GPU idle cost, zero heuristic grading).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODEL_ID = "Goedel-LM/Goedel-Prover-V2-8B"
MODEL_REV = "dfd02e6271a58375dfbf3ece0175277cf6b6a89a"
NVML_DISCLAIMER = (
    "Board-level GPU power sampled via NVIDIA NVML at 10 Hz during active execution; "
    "excludes host CPU, DRAM, storage, networking, and datacenter PUE overhead."
)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc_now_iso()}] {msg}", flush=True)


def canonical_json_bytes(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def write_sealed_json(path: Path, payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    sha = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    body["receipt_sha256"] = sha
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return sha


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    raise ValueError(f"Unknown mode: {mode!r}")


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
        import torch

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
    sample_rec = {
        "record_id": "abc123",
        "theorem_name": "foo",
        "statement_signature": "theorem foo (a : Nat) : a + 0 = a",
        "context_trimmed": "namespace Demo\ndef bar := 1",
    }
    p_dir = build_prompt_text(sample_rec, "mode_direct")
    p_thk = build_prompt_text(sample_rec, "mode_think")
    require("Pure Lean 4.36.0" in p_dir and "theorem foo" in p_dir, "mode_direct prompt failed")
    require("Pure Lean 4.36.0" in p_thk and "theorem foo" in p_thk, "mode_think prompt failed")
    require(len(canonical_json_bytes({"b": 2, "a": 1})) == 13, "canonical_json_bytes failed")
    print("CPU_SELFTEST_OK")


def sha256_decoder_linears(model: Any) -> str:
    import torch

    h = hashlib.sha256()
    for l_idx, layer in enumerate(model.model.layers):
        for rel in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ):
            mod = layer
            for part in rel.split("."):
                mod = getattr(mod, part)
            w_cpu = mod.weight.detach().to(device="cpu").contiguous().view(-1)
            h.update(f"{l_idx}:{rel}:{tuple(mod.weight.shape)}:".encode("utf-8"))
            h.update(w_cpu.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def run_generation_mode(
    *,
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    mode: str,
    enable_thinking: bool,
    k_samples: int,
    max_new_tokens: int,
    batch_size: int,
    nvml_mon: NVMLPowerMonitor,
    device: Any,
    flush_path: Path | None = None,
    prior_rows: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    if prior_rows is None:
        prior_rows = []
    t0 = time.monotonic()
    prompts_formatted: list[str] = []
    for rec in records:
        msg = [{"role": "user", "content": build_prompt_text(rec, mode)}]
        txt = tokenizer.apply_chat_template(
            msg,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        prompts_formatted.append(txt)

    eos_ids = [151645, 151643]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 151643
    out_rows: list[dict[str, Any]] = []
    total_prompt_toks = 0
    total_gen_toks = 0
    truncated_cnt = 0

    for s_idx in range(k_samples):
        is_greedy = s_idx == 0
        seed_s = 1000 + s_idx
        cur_bs = int(batch_size)
        pos = 0
        while pos < len(records):
            end = min(pos + cur_bs, len(records))
            sub_recs = records[pos:end]
            sub_prompts = prompts_formatted[pos:end]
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
            prompt_toks_batch = int(attn_mask.sum().item())

            torch.manual_seed(seed_s)
            torch.cuda.manual_seed_all(seed_s)
            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "max_new_tokens": int(max_new_tokens),
                "use_cache": True,
                "pad_token_id": pad_id,
                "eos_token_id": eos_ids,
            }
            if is_greedy:
                gen_kwargs["do_sample"] = False
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = 0.6
                gen_kwargs["top_p"] = 0.95
                gen_kwargs["top_k"] = 20

            try:
                with torch.no_grad():
                    gen_ids = model.generate(**gen_kwargs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs <= 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                log(f"OOM in {mode} sample={s_idx}; halving batch_size to {cur_bs}")
                continue

            new_ids = gen_ids[:, in_len:].detach().cpu()
            batch_gen_toks = 0
            for j, rec in enumerate(sub_recs):
                seq = new_ids[j].tolist()
                # Trim at first eos
                trimmed: list[int] = []
                hit_eos = False
                for tid in seq:
                    if tid in eos_ids:
                        hit_eos = True
                        break
                    trimmed.append(int(tid))
                n_gen = len(trimmed)
                batch_gen_toks += n_gen
                trunc = (not hit_eos) and (n_gen >= int(max_new_tokens))
                if trunc:
                    truncated_cnt += 1
                raw_text = tokenizer.decode(trimmed, skip_special_tokens=False)
                out_rows.append(
                    {
                        "mode": mode,
                        "enable_thinking": enable_thinking,
                        "sample_index": s_idx,
                        "seed": seed_s,
                        "greedy": is_greedy,
                        "record_id": rec["record_id"],
                        "module_id": rec["module_id"],
                        "theorem_name": rec["theorem_name"],
                        "n_prompt_tokens": int(attn_mask[j].sum().item()),
                        "n_gen_tokens": n_gen,
                        "truncated": trunc,
                        "raw_text": raw_text,
                    }
                )
            total_prompt_toks += prompt_toks_batch
            total_gen_toks += batch_gen_toks
            nvml_mon.add_tokens(prompt_toks_batch + batch_gen_toks)
            del input_ids, attn_mask, gen_ids, new_ids
            pos = end
        log(
            f"[{mode}] finished sample {s_idx + 1}/{k_samples} "
            f"(greedy={is_greedy}, cum_gen_toks={total_gen_toks}, elapsed={time.monotonic() - t0:.1f}s)"
        )
        if flush_path is not None:
            flush_txt = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in (prior_rows + out_rows)) + "\n"
            try:
                tmp_f = flush_path.with_suffix(".jsonl.tmp")
                tmp_f.write_text(flush_txt, encoding="utf-8")
                tmp_f.replace(flush_path)
            except OSError:
                flush_path.write_text(flush_txt, encoding="utf-8")

    wall = round(time.monotonic() - t0, 2)
    stats = {
        "mode": mode,
        "enable_thinking": enable_thinking,
        "n_theorems": len(records),
        "k_samples": k_samples,
        "total_completions": len(out_rows),
        "max_new_tokens": max_new_tokens,
        "total_prompt_tokens": total_prompt_toks,
        "total_gen_tokens": total_gen_toks,
        "mean_gen_tokens": round(total_gen_toks / max(len(out_rows), 1), 2),
        "truncated_count": truncated_cnt,
        "truncated_rate": round(truncated_cnt / max(len(out_rows), 1), 4),
        "wall_secs": wall,
        "gen_toks_per_sec": round(total_gen_toks / max(wall, 1e-6), 2),
    }
    return out_rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--data-file", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--prereg-sha256", type=str, default="")
    ap.add_argument("--k-direct", type=int, default=4)
    ap.add_argument("--k-think", type=int, default=4)
    ap.add_argument("--max-new-direct", type=int, default=512)
    ap.add_argument("--max-new-think", type=int, default=1280)
    ap.add_argument("--bs-direct", type=int, default=32)
    ap.add_argument("--bs-think", type=int, default=32)
    args = ap.parse_args()

    if args.cpu_selftest:
        run_cpu_selftest()
        return

    require(args.data_file is not None and args.data_file.is_file(), f"Missing --data-file: {args.data_file}")
    require(args.out_dir is not None, "Missing --out-dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require(torch.cuda.is_available(), "CUDA is required for Stage D0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    _ = torch.zeros(1, device=device)
    torch.cuda.reset_peak_memory_stats(0)

    data_sha = sha256_file(args.data_file)
    records = [json.loads(ln) for ln in args.data_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    log(f"Loaded {len(records)} records from {args.data_file} (sha256={data_sha[:16]})")

    nvml_mon = NVMLPowerMonitor(device_index=0, sample_hz=10.0)
    nvml_mon.start()
    t_all = time.monotonic()

    log(f"Loading tokenizer & BF16 model {MODEL_ID}@{MODEL_REV}...")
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
    weights_sha = sha256_decoder_linears(model)
    log(f"Model loaded on {torch.cuda.get_device_name(0)}; decoder_weights_sha256={weights_sha[:16]}")

    all_rows: list[dict[str, Any]] = []
    mode_stats: dict[str, Any] = {}
    cand_path = args.out_dir / "d0_candidates.jsonl"

    if args.k_direct > 0:
        rows_d, st_d = run_generation_mode(
            model=model,
            tokenizer=tokenizer,
            records=records,
            mode="mode_direct",
            enable_thinking=False,
            k_samples=args.k_direct,
            max_new_tokens=args.max_new_direct,
            batch_size=args.bs_direct,
            nvml_mon=nvml_mon,
            device=device,
            flush_path=cand_path,
            prior_rows=all_rows,
        )
        all_rows.extend(rows_d)
        mode_stats["mode_direct"] = st_d

    if args.k_think > 0:
        rows_t, st_t = run_generation_mode(
            model=model,
            tokenizer=tokenizer,
            records=records,
            mode="mode_think",
            enable_thinking=True,
            k_samples=args.k_think,
            max_new_tokens=args.max_new_think,
            batch_size=args.bs_think,
            nvml_mon=nvml_mon,
            device=device,
            flush_path=cand_path,
            prior_rows=all_rows,
        )
        all_rows.extend(rows_t)
        mode_stats["mode_think"] = st_t

    cand_txt = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in all_rows) + "\n"
    tmp_c = cand_path.with_suffix(".jsonl.tmp")
    tmp_c.write_text(cand_txt, encoding="utf-8")
    tmp_c.replace(cand_path)
    cand_sha = hashlib.sha256(cand_txt.encode("utf-8")).hexdigest()

    nvml_summary = nvml_mon.stop()
    total_wall = round(time.monotonic() - t_all, 2)

    meta = {
        "schema": "goedel_v2_8b_d0_preflight_meta.v1",
        "completed_utc": utc_now_iso(),
        "locked_prereg_sha256": args.prereg_sha256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "decoder_weights_sha256": weights_sha,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "data_file_sha256": data_sha,
        "candidates_file": "d0_candidates.jsonl",
        "candidates_sha256": cand_sha,
        "total_candidates": len(all_rows),
        "mode_stats": mode_stats,
        "total_wall_secs": total_wall,
        "nvml": nvml_summary,
    }
    meta_sha = write_sealed_json(args.out_dir / "d0_preflight_meta.json", meta)
    log(f"Stage D0 COMPLETE in {total_wall}s; cand_sha={cand_sha[:16]} meta_sha={meta_sha[:16]}")


if __name__ == "__main__":
    main()
