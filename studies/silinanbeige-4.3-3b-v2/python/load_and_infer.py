#!/usr/bin/env python3
"""Minimal end-to-end loader and inference smoke test for SiliNanbeige-4.3-3B-v2.

Loads directly from the exported packed 4-bit checkpoint (not BF16) using standard
Hugging Face `transformers` with `trust_remote_code=True`, verifies the packed
`SymInt4Linear` decoder matrices and the zero-parameter runtime
`SchmittMultiBandLoopGuard`, and reports live guard telemetry alongside generation.

Usage:
    python3 load_and_infer.py --model ahrazzle/SiliNanbeige-4.3-3B-v2
    python3 load_and_infer.py --model ./SiliNanbeige-4.3-3B-v2 --prompt "Compute 29 * 37. Reply with only the integer."
"""

from __future__ import annotations

import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Load and run SiliNanbeige-4.3-3B-v2.")
    parser.add_argument(
        "--model",
        type=str,
        default="ahrazzle/SiliNanbeige-4.3-3B-v2",
        help="Hugging Face repo ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="What is 2^12 - 1000? Reply with only the integer.",
        help="User prompt to evaluate.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Maximum tokens to generate.")
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable chain-of-thought thinking mode in the chat template (off by default for concise answers).",
    )
    parser.add_argument(
        "--disable-schmitt",
        action="store_true",
        help="Disable the runtime SchmittMultiBandLoopGuard for ablation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target device (`cuda` or `cpu`).",
    )
    args = parser.parse_args()

    dtype = torch.bfloat16 if (args.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(args.device)
    model.eval()
    load_secs = time.perf_counter() - t0

    q_proj = model.model.layers[0].self_attn.q_proj
    if not (hasattr(q_proj, "qweight") and q_proj.qweight.dtype == torch.uint8):
        raise RuntimeError(f"Expected packed uint8 qweight in layer 0 q_proj, got {type(q_proj)}")

    guard = getattr(model.model, "schmitt_guard", None)
    if guard is None:
        raise RuntimeError("Expected SchmittMultiBandLoopGuard attached to model.model.schmitt_guard")
    if args.disable_schmitt:
        guard.enabled = False

    vram_gib = (torch.cuda.memory_allocated(args.device) / (1024**3)) if args.device.startswith("cuda") else 0.0
    print(f"Loaded {args.model} in {load_secs:.2f}s | device={args.device} | dtype={dtype} | allocated_vram={vram_gib:.2f} GiB")
    print(
        f"Layer 0 q_proj: {type(q_proj).__name__} qweight={tuple(q_proj.qweight.shape)} ({q_proj.qweight.dtype}), "
        f"scales={tuple(q_proj.scales.shape)} ({q_proj.scales.dtype})"
    )
    print(
        f"SchmittMultiBandLoopGuard: enabled={guard.enabled} theta_high={guard.theta_high:.4f} "
        f"theta_low={guard.theta_low:.4f} dwell_min={guard.dwell_min} gamma={guard.gamma:.2f}"
    )

    messages = [{"role": "user", "content": args.prompt}]
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=args.enable_thinking,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(prompt_text, return_tensors="pt").to(args.device)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    t_gen = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    gen_secs = time.perf_counter() - t_gen

    new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    tok_per_s = len(new_tokens) / max(gen_secs, 1e-6)
    print(f"\nPrompt: {args.prompt}")
    print(f"Reply ({len(new_tokens)} tokens in {gen_secs:.2f}s, {tok_per_s:.2f} tok/s):\n{reply}")
    print(f"Last Schmitt telemetry: {model.model.last_schmitt_telemetry}")


if __name__ == "__main__":
    main()
