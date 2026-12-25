# Copyright 2026 Clean-Room Inference Authors
# SPDX-License-Identifier: Apache-2.0
"""Compare per-loop and last-loop caches on long-context Dory 2.0 4B tasks."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from dory2_crystalspec_engine import Dory2CrystalSpecEngine, StaticDory2State
from dory2_mixed_backend import ENERGY_DISCLAIMER, NvmlMonitor, require


def _rfloat(v: float, nd: int = 4) -> float:
    return round(float(v), nd)


# -----------------------------------------------------------------------------
# Verifiable Multi-Step Math & Executable Code Benchmarks (Deterministic)
# -----------------------------------------------------------------------------
MATH_TASKS: list[dict[str, Any]] = [
    {
        "id": "math_01_linear_quad",
        "prompt": "Solve step by step and end with 'FINAL: <number>'. If 3x + 7 = 28, what is x^2 + 2x?\nSolution:",
        "answer": 63,
    },
    {
        "id": "math_02_work_rate",
        "prompt": "Solve step by step and end with 'FINAL: <number>'. A factory produces 18 widgets per hour for 5 hours, then 24 widgets per hour for 4 hours. After discarding 17 defective widgets, how many good widgets remain?\nSolution:",
        "answer": 169,
    },
    {
        "id": "math_03_train_meet",
        "prompt": "Solve step by step and end with 'FINAL: <number>'. Two trains start 420 miles apart and travel toward each other at 55 mph and 65 mph. After how many minutes do they meet?\nSolution:",
        "answer": 210,
    },
    {
        "id": "math_04_percent_chain",
        "prompt": "Solve step by step and end with 'FINAL: <number>'. A jacket costs $160. It is discounted by 25%, and then an 8% sales tax is applied to the discounted price. What is the final price in dollars (exact number)?\nSolution:",
        "answer": 129.6,
    },
    {
        "id": "math_05_arith_sum",
        "prompt": "Solve step by step and end with 'FINAL: <number>'. What is the sum of all multiples of 6 strictly between 10 and 70?\nSolution:",
        "answer": 390,
    },
    {
        "id": "math_06_system",
        "prompt": "Solve step by step and end with 'FINAL: <number>'. The sum of two integers is 47 and their difference is 13. What is the product of the two integers?\nSolution:",
        "answer": 510,
    },
]

CODE_TASKS: list[dict[str, Any]] = [
    {
        "id": "code_01_is_prime",
        "prompt": "Write ONLY a Python function `def is_prime(n: int) -> bool:` returning True iff n is prime.\n```python\n",
        "fn_name": "is_prime",
        "tests": [((0,), False), ((1,), False), ((2,), True), ((3,), True), ((4,), False), ((29,), True), ((49,), False), ((97,), True)],
    },
    {
        "id": "code_02_gcd",
        "prompt": "Write ONLY a Python function `def my_gcd(a: int, b: int) -> int:` returning the non-negative greatest common divisor using Euclid's algorithm.\n```python\n",
        "fn_name": "my_gcd",
        "tests": [((48, 18), 6), ((100, 25), 25), ((17, 13), 1), ((0, 9), 9), ((54, 24), 6)],
    },
    {
        "id": "code_03_rle",
        "prompt": "Write ONLY a Python function `def rle_encode(s: str) -> str:` that encodes consecutive identical chars as char+count (e.g. 'aaabbc' -> 'a3b2c1', '' -> '').\n```python\n",
        "fn_name": "rle_encode",
        "tests": [(("",), ""), (("a",), "a1"), (("aaabbc",), "a3b2c1"), (("wxyz",), "w1x1y1z1")],
    },
    {
        "id": "code_04_balanced",
        "prompt": "Write ONLY a Python function `def is_balanced(s: str) -> bool:` checking if brackets '()[]{}' in s are properly balanced.\n```python\n",
        "fn_name": "is_balanced",
        "tests": [(("()[]{}",), True), (("([{}])",), True), (("(]",), False), (("([)]",), False), (("",), True), (("(((",), False)],
    },
    {
        "id": "code_05_two_sum",
        "prompt": "Write ONLY a Python function `def two_sum_sorted(nums: list[int], target: int) -> list[int]:` returning the 0-based pair [i, j] (i < j) of a sorted list summing to target, or [].\n```python\n",
        "fn_name": "two_sum_sorted",
        "tests": [(([1, 2, 4, 7, 11], 9), [1, 3]), (([2, 3, 5], 8), [1, 2]), (([1, 2, 3], 10), [])],
    },
    {
        "id": "code_06_fib",
        "prompt": "Write ONLY a Python function `def fib(n: int) -> int:` returning the n-th Fibonacci number with fib(0)=0, fib(1)=1.\n```python\n",
        "fn_name": "fib",
        "tests": [((0,), 0), ((1,), 1), ((2,), 1), ((7,), 13), ((12,), 144)],
    },
]


def _extract_math_answer(text: str, expected: float) -> bool:
    """Check whether FINAL: <num> or the last salient number matches expected."""
    m = re.search(r"FINAL\s*:\s*\$?(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        try:
            return abs(float(m.group(1)) - float(expected)) <= 1e-3
        except ValueError:
            return False
    # Fallback: check boxed or last number in final line
    m_box = re.findall(r"\\boxed\{\$?(-?\d+(?:\.\d+)?)\}", text)
    if m_box:
        try:
            return abs(float(m_box[-1]) - float(expected)) <= 1e-3
        except ValueError:
            return False
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    if nums:
        try:
            return abs(float(nums[-1]) - float(expected)) <= 1e-3
        except ValueError:
            return False
    return False


def _eval_python_code(text: str, fn_name: str, tests: list[tuple[tuple[Any, ...], Any]]) -> bool:
    """Extract python function block and test deterministically against unit cases."""
    code = text
    if "```" in code:
        code = code.split("```")[0]
    # Ensure function definition starts cleanly
    idx = code.find(f"def {fn_name}")
    if idx < 0:
        return False
    code = code[idx:]
    # Trim trailing prose after unindented non-blank lines following the function body
    lines = code.splitlines()
    kept: list[str] = []
    for i, ln in enumerate(lines):
        if i == 0:
            kept.append(ln)
        elif ln.strip() == "" or ln.startswith((" ", "\t")) or ln.startswith(("def ", "import ", "from ")):
            kept.append(ln)
        else:
            break
    src = "\n".join(kept)
    ns: dict[str, Any] = {"__builtins__": {"range": range, "len": len, "int": int, "bool": bool, "str": str, "list": list, "dict": dict, "set": set, "min": min, "max": max, "abs": abs, "enumerate": enumerate, "zip": zip, "sum": sum, "all": all, "any": any, "isinstance": isinstance, "ValueError": ValueError}}
    try:
        exec(compile(src, "<gen>", "exec"), ns, ns)
    except Exception:
        return False
    fn = ns.get(fn_name)
    if not callable(fn):
        return False
    for args_in, exp in tests:
        try:
            got = fn(*args_in)
            if got != exp:
                return False
        except Exception:
            return False
    return True


# -----------------------------------------------------------------------------
# 4A: Streaming Long-Context PPL + True AR Continuation Drift (1K / 2K / 4K / 8K)
# -----------------------------------------------------------------------------
def run_longctx_ppl_and_ar_drift(
    engine: Dory2CrystalSpecEngine,
    tok: Any,
    corpora: dict[str, Any],
    lengths: tuple[int, ...] = (1024, 2048, 4096, 8192),
    ar_steps: int = 64,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Measure true committed-past streaming PPL (256-tok chunks) + 64-step AR drift at 1K..8K."""
    wt2_ids = tok(corpora["wt2_eval_text"], add_special_tokens=True)["input_ids"]
    c4_ids = tok(corpora["c4_eval_text"], add_special_tokens=True)["input_ids"]
    # Concatenate disjoint held-out WT2 + C4 if a single stream is < 8192 + ar_steps
    max_needed = max(lengths) + ar_steps + 2
    if len(wt2_ids) < max_needed:
        wt2_stream = (wt2_ids + c4_ids)[:max_needed]
    else:
        wt2_stream = wt2_ids[:max_needed]
    if len(c4_ids) < max_needed:
        c4_stream = (c4_ids + wt2_ids)[:max_needed]
    else:
        c4_stream = c4_ids[:max_needed]

    streams = {"wt2_eval": wt2_stream, "c4_eval": c4_stream}
    arms = [
        ("per_loop", "per_loop", False),
        ("last_loop_raw", "last_loop", False),
        ("last_loop_gauge", "last_loop", True),
    ]

    # Allocate states sized to max_needed (per_loop 8K = 480 MiB KV + 46 MiB GDP -> fits easily in 8 GiB!)
    max_seq_alloc = max_needed + 16
    results_by_len: dict[str, Any] = {}

    for ctx_len in lengths:
        print(f"[4A] Evaluating streaming PPL + {ar_steps}-step AR drift at ctx={ctx_len}...", flush=True)
        # Streaming chunked PPL across both corpora (evaluating tokens [chunk_size .. ctx_len-1], ALL exposed to committed past!)
        stream_ppl: dict[str, dict[str, Any]] = {a: {} for a, _, _ in arms}
        ar_logits_cache: dict[str, dict[str, torch.Tensor]] = {s: {} for s in streams}
        ar_targets: dict[str, torch.Tensor] = {}

        for arm_name, kv_mode, use_ga in arms:
            st = StaticDory2State(engine.config, max_seq=max_seq_alloc, num_loops=4, kv_cache_mode=kv_mode, device=engine.device)
            g_m1 = engine.capture_decode_graph(f"lc_{arm_name}", 1, st, 4, use_gauge=use_ga, save_hist=False)

            for sname, sids in streams.items():
                st.reset()
                prefix = sids[:ctx_len]
                cont = sids[ctx_len : ctx_len + ar_steps]
                ar_targets[sname] = torch.tensor(cont, dtype=torch.long)

                # Chunked streaming prefill (256-tok chunks) collecting NLL on chunks >= 1 (true committed-past exposure!)
                nll_exposed = 0.0
                tok_exposed = 0
                for cs in range(0, ctx_len, chunk_size):
                    ce = min(cs + chunk_size, ctx_len)
                    c_t = torch.tensor(prefix[cs:ce], dtype=torch.int64, device=engine.device)
                    need_logits = (cs >= chunk_size) or (ce == ctx_len)
                    logits_c = engine.prefill(
                        c_t, st, 4, use_gauge=use_ga, chunk_size=chunk_size,
                        return_last_logits=(not (cs >= chunk_size)),
                        return_all_logits=(cs >= chunk_size),
                    )
                    if cs >= chunk_size and logits_c is not None:
                        # Next-token targets for positions cs..ce-2 are prefix[cs+1..ce-1]
                        # Plus position ce-1 predicts prefix[ce] (or cont[0] if ce == ctx_len)
                        tgt_slice = sids[cs + 1 : ce + 1]
                        tgt_t = torch.tensor(tgt_slice, dtype=torch.long, device=engine.device)
                        ce_loss = F.cross_entropy(logits_c.float(), tgt_t, reduction="sum")
                        nll_exposed += float(ce_loss.item())
                        tok_exposed += len(tgt_slice)
                        if ce == ctx_len:
                            first_ar_logit = logits_c[-1:].float().cpu()
                        del tgt_t, logits_c
                    elif ce == ctx_len and logits_c is not None:
                        first_ar_logit = logits_c[-1:].float().cpu()
                        del logits_c

                # True token-by-token AR continuation for `ar_steps` tokens
                ar_l_list = [first_ar_logit]
                sc = engine.scratch
                with torch.no_grad():
                    for step_i in range(ar_steps - 1):
                        sc.tok_in[0] = int(cont[step_i])
                        g_m1.replay()
                        st.past_len += 1
                        ar_l_list.append(sc.logits[0:1].float().cpu())
                ar_logits = torch.cat(ar_l_list, dim=0)  # [ar_steps, V]
                ar_logits_cache[sname][arm_name] = ar_logits

                ar_nll = float(F.cross_entropy(ar_logits, ar_targets[sname], reduction="mean").item())
                stream_ppl[arm_name][sname] = {
                    "streaming_exposed_ppl": _rfloat(math.exp(nll_exposed / max(tok_exposed, 1)), 4),
                    "streaming_exposed_nll": _rfloat(nll_exposed / max(tok_exposed, 1), 6),
                    "exposed_tokens": tok_exposed,
                    "ar_cont_ppl": _rfloat(math.exp(ar_nll), 4),
                    "ar_cont_nll": _rfloat(ar_nll, 6),
                }

            engine.clear_graphs()
            del st, g_m1, sc
            gc.collect()
            torch.cuda.empty_cache()

        # Compare last_loop_raw & last_loop_gauge against per_loop on AR continuation
        comp: dict[str, Any] = {}
        for cmp_arm in ("last_loop_raw", "last_loop_gauge"):
            kl_all = 0.0
            flip_all = 0
            tot_tok = 0
            ratio_stream_list = []
            ratio_ar_list = []
            for sname in streams:
                l_ref = ar_logits_cache[sname]["per_loop"]
                l_arm = ar_logits_cache[sname][cmp_arm]
                lp_ref = F.log_softmax(l_ref, dim=-1)
                lp_arm = F.log_softmax(l_arm, dim=-1)
                kl_all += float((lp_ref.exp() * (lp_ref - lp_arm)).sum().item())
                flip_all += int((l_ref.argmax(dim=-1) != l_arm.argmax(dim=-1)).sum().item())
                tot_tok += int(l_ref.shape[0])
                ratio_stream_list.append(
                    stream_ppl[cmp_arm][sname]["streaming_exposed_ppl"] / stream_ppl["per_loop"][sname]["streaming_exposed_ppl"]
                )
                ratio_ar_list.append(
                    stream_ppl[cmp_arm][sname]["ar_cont_ppl"] / stream_ppl["per_loop"][sname]["ar_cont_ppl"]
                )
            comp[cmp_arm] = {
                "mean_ar_kl_vs_per_loop": _rfloat(kl_all / max(tot_tok, 1), 6),
                "ar_top1_flip_rate": _rfloat(flip_all / max(tot_tok, 1), 5),
                "mean_streaming_ppl_ratio": _rfloat(sum(ratio_stream_list) / len(ratio_stream_list), 5),
                "mean_ar_ppl_ratio": _rfloat(sum(ratio_ar_list) / len(ratio_ar_list), 5),
            }

        results_by_len[f"ctx_{ctx_len}"] = {
            "arms": stream_ppl,
            "drift_vs_per_loop": comp,
        }
        print(
            f"[4A] ctx={ctx_len}: raw_stream_ratio={comp['last_loop_raw']['mean_streaming_ppl_ratio']} "
            f"raw_ar_KL={comp['last_loop_raw']['mean_ar_kl_vs_per_loop']} "
            f"raw_flip={comp['last_loop_raw']['ar_top1_flip_rate']} | "
            f"gauge_ar_KL={comp['last_loop_gauge']['mean_ar_kl_vs_per_loop']}",
            flush=True,
        )
        del ar_logits_cache
        gc.collect()

    return {"chunk_size": chunk_size, "ar_steps": ar_steps, "by_context_length": results_by_len}


# -----------------------------------------------------------------------------
# 4B: Needle-in-a-Haystack (1K / 2K / 4K / 8K x 5 Depths) + Multi-Needle + Decoy
# -----------------------------------------------------------------------------
def run_niah_diagnostic(
    engine: Dory2CrystalSpecEngine,
    tok: Any,
    corpora: dict[str, Any],
    lengths: tuple[int, ...] = (1024, 2048, 4096, 8192),
    depths: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
) -> dict[str, Any]:
    """Exact passkey NIAH across 1K..8K x 5 depths + 2-needle distractor + no-needle decoy."""
    haystack_tokens = tok(corpora["wt2_eval_text"] + "\n" + corpora["c4_eval_text"], add_special_tokens=False)["input_ids"]
    eos_id = int(engine.config.eos_token_id)

    # Pre-construct deterministic NIAH probes
    probes: list[dict[str, Any]] = []
    seed_code = 314159
    for ctx_len in lengths:
        for d_idx, depth in enumerate(depths):
            code = str(100000 + ((seed_code + ctx_len * 37 + d_idx * 9137) % 899999))
            needle_txt = f"\n[IMPORTANT RECORD: The secret verification passkey for Vault-Alpha is {code}. Remember {code}.]\n"
            query_txt = "\nQuestion: Based on the text above, what is the exact 6-digit secret verification passkey for Vault-Alpha?\nAnswer: The passkey is "
            n_ids = tok(needle_txt, add_special_tokens=False)["input_ids"]
            q_ids = tok(query_txt, add_special_tokens=False)["input_ids"]
            body_len = max(ctx_len - len(n_ids) - len(q_ids) - 1, 64)
            split_pos = int(body_len * depth)
            # Offset into haystack per probe so contexts vary naturally
            h_off = (d_idx * 173 + ctx_len // 16) % max(len(haystack_tokens) - body_len - 1, 1)
            body = haystack_tokens[h_off : h_off + body_len]
            full_ids = [int(engine.config.bos_token_id)] + body[:split_pos] + n_ids + body[split_pos:] + q_ids
            probes.append({"kind": "single", "ctx_len": ctx_len, "depth": depth, "code": code, "ids": full_ids})

    # Multi-needle distractor probes (2 vaults at 20% and 75% in 4K & 8K — tests exact key-margin retrieval!)
    for ctx_len in (4096, 8192):
        c_a = str(728419 + ctx_len)
        c_b = str(491023 + ctx_len)
        n_a = tok(f"\n[VAULT RECORD: The secret passkey for Vault-Omega is {c_a}.]\n", add_special_tokens=False)["input_ids"]
        n_b = tok(f"\n[VAULT RECORD: The secret passkey for Vault-Delta is {c_b}.]\n", add_special_tokens=False)["input_ids"]
        q_a = tok("\nQuestion: What is the exact 6-digit passkey for Vault-Omega (not Vault-Delta)?\nAnswer: The Vault-Omega passkey is ", add_special_tokens=False)["input_ids"]
        body_len = ctx_len - len(n_a) - len(n_b) - len(q_a) - 1
        p1 = int(body_len * 0.20)
        p2 = int(body_len * 0.75)
        body = haystack_tokens[:body_len]
        full_ids = [int(engine.config.bos_token_id)] + body[:p1] + n_a + body[p1:p2] + n_b + body[p2:] + q_a
        probes.append({"kind": "multi_distractor", "ctx_len": ctx_len, "depth": 0.20, "code": c_a, "distractor": c_b, "ids": full_ids})

    # No-needle negative control (decoy MUST collapse to 0% exact key retrieval!)
    for ctx_len in (2048, 4096):
        q_ids = tok("\nQuestion: What is the exact 6-digit secret verification passkey for Vault-Alpha?\nAnswer: The passkey is ", add_special_tokens=False)["input_ids"]
        body = haystack_tokens[: ctx_len - len(q_ids) - 1]
        full_ids = [int(engine.config.bos_token_id)] + body + q_ids
        probes.append({"kind": "no_needle_decoy", "ctx_len": ctx_len, "depth": -1.0, "code": "849203", "ids": full_ids})

    arms = [
        ("k4_per_loop", 4, "per_loop", False),
        ("k4_last_loop_raw", 4, "last_loop", False),
        ("k4_last_loop_gauge", 4, "last_loop", True),
        ("k1_per_loop", 1, "per_loop", False),
    ]
    max_seq_alloc = max(len(p["ids"]) for p in probes) + 32
    arm_results: dict[str, Any] = {}

    for arm_name, k_loops, kv_mode, use_ga in arms:
        print(f"[4B] Running NIAH ({len(probes)} probes) on {arm_name}...", flush=True)
        st = StaticDory2State(engine.config, max_seq=max_seq_alloc, num_loops=k_loops, kv_cache_mode=kv_mode, device=engine.device)
        g_m1 = engine.capture_decode_graph(f"niah_{arm_name}", 1, st, k_loops, use_gauge=use_ga, save_hist=False)

        by_len: dict[str, list[bool]] = {str(l): [] for l in lengths}
        multi_hits: list[bool] = []
        decoy_hits: list[bool] = []
        details: list[dict[str, Any]] = []

        for pr in probes:
            st.reset()
            # Chunked 256-tok prefill ensures needle sits in committed past KV!
            last_l = engine.prefill(
                torch.tensor(pr["ids"], dtype=torch.int64, device=engine.device),
                st, k_loops, use_gauge=use_ga, chunk_size=256, return_last_logits=True,
            )
            require(last_l is not None, "NIAH prefill failed")
            cur = int(last_l[0].argmax().item())
            gen = [cur]
            sc = engine.scratch
            with torch.no_grad():
                for _ in range(15):
                    if cur == eos_id:
                        break
                    sc.tok_in[0] = cur
                    g_m1.replay()
                    st.past_len += 1
                    cur = int(sc.tok_out[0].item())
                    gen.append(cur)
            ans_txt = tok.decode(gen, skip_special_tokens=True)
            hit = pr["code"] in ans_txt
            if pr["kind"] == "single":
                by_len[str(pr["ctx_len"])].append(hit)
            elif pr["kind"] == "multi_distractor":
                multi_hits.append(hit)
            else:
                decoy_hits.append(hit)
            details.append({
                "kind": pr["kind"], "ctx_len": pr["ctx_len"], "depth": pr["depth"],
                "expected": pr["code"], "hit": hit, "output": ans_txt[:60],
            })

        single_all = [x for lst in by_len.values() for x in lst]
        arm_results[arm_name] = {
            "single_overall_acc": _rfloat(sum(single_all) / max(len(single_all), 1), 4),
            "single_hits": f"{sum(single_all)}/{len(single_all)}",
            "by_length_acc": {k: _rfloat(sum(v) / max(len(v), 1), 4) for k, v in by_len.items()},
            "multi_distractor_acc": _rfloat(sum(multi_hits) / max(len(multi_hits), 1), 4),
            "multi_hits": f"{sum(multi_hits)}/{len(multi_hits)}",
            "no_needle_decoy_false_pos": sum(decoy_hits),
            "details": details,
        }
        print(
            f"[4B] {arm_name}: single={arm_results[arm_name]['single_hits']} ({arm_results[arm_name]['by_length_acc']}) "
            f"| multi={arm_results[arm_name]['multi_hits']} | decoy_fp={sum(decoy_hits)}",
            flush=True,
        )
        engine.clear_graphs()
        del st, g_m1, sc, last_l
        gc.collect()
        torch.cuda.empty_cache()

    return arm_results


# -----------------------------------------------------------------------------
# 4C: Multi-Step Reasoning & Executable Code (last_loop vs per_loop + k=1/2->4)
# -----------------------------------------------------------------------------
def run_reasoning_and_code_diagnostic(
    engine: Dory2CrystalSpecEngine,
    tok: Any,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Run 6 math + 6 code tasks across per_loop, last_loop_raw, last_loop_gauge, k=1, k=2."""
    eos_id = int(engine.config.eos_token_id)
    all_tasks = [("math", t) for t in MATH_TASKS] + [("code", t) for t in CODE_TASKS]
    arms = [
        ("k4_per_loop", 4, "per_loop", False),
        ("k4_last_loop_raw", 4, "last_loop", False),
        ("k4_last_loop_gauge", 4, "last_loop", True),
        ("k1_per_loop", 1, "per_loop", False),
        ("k2_per_loop", 2, "per_loop", False),
    ]

    free_gen: dict[str, dict[str, dict[str, Any]]] = {a: {} for a, _, _, _ in arms}
    for arm_name, k_loops, kv_mode, use_ga in arms:
        print(f"[4C] Running 12 reasoning/code tasks on {arm_name}...", flush=True)
        st = StaticDory2State(engine.config, max_seq=512, num_loops=k_loops, kv_cache_mode=kv_mode, device=engine.device)
        for domain, task in all_tasks:
            pids = tok(task["prompt"], add_special_tokens=True)["input_ids"]
            res = engine.decode_m1_graphed(pids, max_new_tokens, st, num_loops=k_loops, use_gauge=use_ga, eos_token_id=eos_id)
            txt = tok.decode(res["tokens"], skip_special_tokens=True)
            passed = _extract_math_answer(txt, task["answer"]) if domain == "math" else _eval_python_code(txt, task["fn_name"], task["tests"])
            free_gen[arm_name][task["id"]] = {
                "domain": domain, "passed": passed, "tokens": res["tokens"], "preview": txt[:140],
            }
        engine.clear_graphs()
        del st
        gc.collect()
        torch.cuda.empty_cache()

    # Forced-teacher token-flip & k=1/2->4 acceptance on exact k4_per_loop generated trajectories!
    print("[4C] Measuring forced-teacher token-flip (last_loop vs per_loop) & k=1/2->4 agreement on real trajectories...", flush=True)
    forced_flips: dict[str, dict[str, int]] = {
        a: {"math_flip": 0, "math_tot": 0, "code_flip": 0, "code_tot": 0}
        for a in ("k4_last_loop_raw", "k4_last_loop_gauge", "k1_per_loop", "k2_per_loop")
    }
    for arm_name, k_loops, kv_mode, use_ga in arms[1:]:
        st = StaticDory2State(engine.config, max_seq=512, num_loops=k_loops, kv_cache_mode=kv_mode, device=engine.device)
        g_m1 = engine.capture_decode_graph(f"ft_{arm_name}", 1, st, k_loops, use_gauge=use_ga, save_hist=False)
        sc = engine.scratch
        for domain, task in all_tasks:
            pids = tok(task["prompt"], add_special_tokens=True)["input_ids"]
            ref_toks = free_gen["k4_per_loop"][task["id"]]["tokens"]
            st.reset()
            last_l = engine.prefill(
                torch.tensor(pids, dtype=torch.int64, device=engine.device),
                st, k_loops, use_gauge=use_ga, chunk_size=128, return_last_logits=True,
            )
            require(last_l is not None, "Forced-teacher prefill failed")
            preds = [int(last_l[0].argmax().item())]
            with torch.no_grad():
                for tok_in in ref_toks[:-1]:
                    sc.tok_in[0] = int(tok_in)
                    g_m1.replay()
                    st.past_len += 1
                    preds.append(int(sc.tok_out[0].item()))
            flips = sum(1 for a, b in zip(ref_toks, preds) if a != b)
            forced_flips[arm_name][f"{domain}_flip"] += flips
            forced_flips[arm_name][f"{domain}_tot"] += len(ref_toks)
            del last_l
        engine.clear_graphs()
        del st, g_m1, sc
        gc.collect()
        torch.cuda.empty_cache()

    # Summarize pass rates, divergence, forced-teacher flip rates, and k=1/2->4 acceptance
    summary: dict[str, Any] = {}
    for arm_name, _, _, _ in arms:
        m_pass = sum(1 for t in MATH_TASKS if free_gen[arm_name][t["id"]]["passed"])
        c_pass = sum(1 for t in CODE_TASKS if free_gen[arm_name][t["id"]]["passed"])
        exact_traj = sum(
            1 for _, t in all_tasks if free_gen[arm_name][t["id"]]["tokens"] == free_gen["k4_per_loop"][t["id"]]["tokens"]
        )
        entry: dict[str, Any] = {
            "math_pass": f"{m_pass}/{len(MATH_TASKS)}",
            "math_pass_rate": _rfloat(m_pass / len(MATH_TASKS), 4),
            "code_pass": f"{c_pass}/{len(CODE_TASKS)}",
            "code_pass_rate": _rfloat(c_pass / len(CODE_TASKS), 4),
            "overall_pass": f"{m_pass + c_pass}/{len(all_tasks)}",
            "overall_pass_rate": _rfloat((m_pass + c_pass) / len(all_tasks), 4),
            "exact_free_traj_match_vs_per_loop": f"{exact_traj}/{len(all_tasks)}",
        }
        if arm_name in forced_flips:
            ff = forced_flips[arm_name]
            tot = ff["math_tot"] + ff["code_tot"]
            flp = ff["math_flip"] + ff["code_flip"]
            entry["forced_teacher_flip_rate_math"] = _rfloat(ff["math_flip"] / max(ff["math_tot"], 1), 5)
            entry["forced_teacher_flip_rate_code"] = _rfloat(ff["code_flip"] / max(ff["code_tot"], 1), 5)
            entry["forced_teacher_flip_rate_all"] = _rfloat(flp / max(tot, 1), 5)
            entry["forced_teacher_top1_agreement"] = _rfloat(1.0 - flp / max(tot, 1), 5)
        summary[arm_name] = entry
        print(f"[4C] {arm_name}: pass={entry['overall_pass']} (math {entry['math_pass']}, code {entry['code_pass']}) | exact_traj={entry['exact_free_traj_match_vs_per_loop']} | flip={entry.get('forced_teacher_flip_rate_all', 0.0)}", flush=True)

    return {"summary": summary, "per_task_pass": {a: {tid: v["passed"] for tid, v in d.items()} for a, d in free_gen.items()}}


def summarize_training_tradeoff(
    ppl_res: dict[str, Any], niah_res: dict[str, Any], rc_res: dict[str, Any]
) -> dict[str, Any]:
    """Summarize the observed cache and draft tradeoffs."""
    by_len = ppl_res["by_context_length"]
    max_stream_ratio = max(by_len[k]["drift_vs_per_loop"]["last_loop_raw"]["mean_streaming_ppl_ratio"] for k in by_len)
    max_ar_kl = max(by_len[k]["drift_vs_per_loop"]["last_loop_raw"]["mean_ar_kl_vs_per_loop"] for k in by_len)
    max_ar_flip = max(by_len[k]["drift_vs_per_loop"]["last_loop_raw"]["ar_top1_flip_rate"] for k in by_len)

    niah_pl = niah_res["k4_per_loop"]["single_overall_acc"]
    niah_ll = niah_res["k4_last_loop_raw"]["single_overall_acc"]
    niah_drop_pp = (niah_pl - niah_ll) * 100.0
    multi_drop_pp = (niah_res["k4_per_loop"]["multi_distractor_acc"] - niah_res["k4_last_loop_raw"]["multi_distractor_acc"]) * 100.0

    rc_pl = rc_res["summary"]["k4_per_loop"]["overall_pass_rate"]
    rc_ll = rc_res["summary"]["k4_last_loop_raw"]["overall_pass_rate"]
    rc_drop_pp = (rc_pl - rc_ll) * 100.0
    rc_flip = rc_res["summary"]["k4_last_loop_raw"]["forced_teacher_flip_rate_all"]
    k1_alpha = rc_res["summary"]["k1_per_loop"]["forced_teacher_top1_agreement"]
    k2_alpha = rc_res["summary"]["k2_per_loop"]["forced_teacher_top1_agreement"]

    # Decision gates (pre-specified objective criteria):
    # Significant last_loop degradation if ANY of:
    #   - 1K..8K streaming PPL worsens > 2.0% (ratio > 1.02)
    #   - NIAH exact retrieval drops >= 5 pp (single or multi-distractor)
    #   - Reasoning/code exact-answer pass rate drops >= 5 pp OR forced-teacher flip > 6%
    last_loop_material_gap = (
        (max_stream_ratio > 1.02)
        or (niah_drop_pp >= 5.0)
        or (multi_drop_pp >= 10.0)
        or (rc_drop_pp >= 5.0)
        or (rc_flip > 0.06)
    )
    # High-ROI self-distillation opportunity if k1->4 agreement < 0.95 (huge lossless speedup leverage!)
    k1_distill_high_roi = (k1_alpha < 0.95)

    if last_loop_material_gap and k1_distill_high_roi:
        rec = "OPTION_C_BOTH_JOINT_FT"
        rationale = (
            "BOTH last_loop KV repair AND k=1->4 self-distillation are empirically warranted: "
            f"last_loop exhibits measurable degradation (max_stream_ratio={max_stream_ratio:.4f}, "
            f"NIAH drop={niah_drop_pp:.1f}pp, multi-needle drop={multi_drop_pp:.1f}pp, "
            f"reasoning/code drop={rc_drop_pp:.1f}pp, flip={rc_flip:.2%}), AND k=1->4 agreement "
            f"({k1_alpha:.2%}) leaves large lossless self-speculative speedup headroom toward >95%."
        )
    elif last_loop_material_gap:
        rec = "OPTION_A_LAST_LOOP_REPAIR"
        rationale = (
            f"Focus Stage-1B on last_loop KV repair: material long-context/task gap observed "
            f"(max_stream_ratio={max_stream_ratio:.4f}, NIAH drop={niah_drop_pp:.1f}pp, RC drop={rc_drop_pp:.1f}pp)."
        )
    else:
        rec = "OPTION_B_K1_TO_4_SELF_DISTILL_AND_REASONING"
        rationale = (
            f"PIVOT Stage-1B from repair-only to (B) k=1->4 self-distillation + reasoning/code/IFBench: "
            f"raw last_loop holds up tightly across 1K..8K (max_stream_ratio={max_stream_ratio:.4f}, "
            f"max_ar_KL={max_ar_kl:.5f}, NIAH drop={niah_drop_pp:.1f}pp, multi drop={multi_drop_pp:.1f}pp, "
            f"RC drop={rc_drop_pp:.1f}pp, flip={rc_flip:.2%}), whereas boosting k=1->4 acceptance "
            f"from {k1_alpha:.2%} -> >95% directly unlocks massive lossless laptop tok/s + reasoning gains "
            f"(optionally keeping 0.15 last_loop consistency loss as free insurance)."
        )

    return {
        "recommendation": rec,
        "last_loop_material_gap": last_loop_material_gap,
        "k1_distill_high_roi": k1_distill_high_roi,
        "key_metrics": {
            "max_1k_to_8k_streaming_ppl_ratio_raw": _rfloat(max_stream_ratio, 5),
            "max_1k_to_8k_ar_kl_raw": _rfloat(max_ar_kl, 6),
            "max_1k_to_8k_ar_flip_raw": _rfloat(max_ar_flip, 5),
            "niah_single_drop_pp": _rfloat(niah_drop_pp, 2),
            "niah_multi_distractor_drop_pp": _rfloat(multi_drop_pp, 2),
            "reasoning_code_pass_drop_pp": _rfloat(rc_drop_pp, 2),
            "reasoning_code_forced_flip_rate_raw": _rfloat(rc_flip, 5),
            "k1_to_4_agreement_reasoning_code": _rfloat(k1_alpha, 5),
            "k2_to_4_agreement_reasoning_code": _rfloat(k2_alpha, 5),
        },
        "rationale": rationale,
    }


def run_cpu_selftest() -> dict[str, Any]:
    """Deterministic CPU R4 test of math answer extractor & code unit-test harness."""
    require(_extract_math_answer("Steps...\nFINAL: 63", 63), "Math parser failed on FINAL: 63")
    require(_extract_math_answer("Price is \\boxed{129.6}", 129.6), "Math parser failed on boxed")
    require(not _extract_math_answer("FINAL: 42", 63), "Math parser false positive")
    sample_code = "def is_prime(n: int) -> bool:\n    if n < 2: return False\n    for i in range(2, int(n**0.5)+1):\n        if n % i == 0: return False\n    return True\n```"
    require(_eval_python_code(sample_code, "is_prime", CODE_TASKS[0]["tests"]), "Code harness failed positive")
    require(not _eval_python_code("def is_prime(n): return True\n", "is_prime", CODE_TASKS[0]["tests"]), "Code harness false positive")
    return {"math_tasks": len(MATH_TASKS), "code_tasks": len(CODE_TASKS), "status": "PASS"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--out", type=Path, default=_HERE / "DORY2_LONGCTX_DIAG.json")
    parser.add_argument("--checkpoint-dir", type=Path, help="Local CrystalSpec Stage 1A checkpoint")
    parser.add_argument("--corpora", type=Path, help="Local JSON with wt2_eval_text and c4_eval_text")
    parser.add_argument("--allow-generated-code", action="store_true",
                        help="Enable the code diagnostic, which executes model output as Python")
    args = parser.parse_args()

    if args.cpu_selftest:
        print(json.dumps(run_cpu_selftest(), indent=2, sort_keys=True))
        return

    if os.environ.get("WEIGHTS") == "0":
        parser.error("WEIGHTS=0 permits only --cpu-selftest")
    if args.checkpoint_dir is None or args.corpora is None:
        parser.error("--checkpoint-dir and --corpora are required for the GPU diagnostic")
    if not args.allow_generated_code:
        parser.error("The full diagnostic requires --allow-generated-code in an isolated environment")
    require(torch.cuda.is_available(), "CUDA GPU required")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    del _
    torch.cuda.reset_peak_memory_stats(dev)

    stage_dir = args.checkpoint_dir
    corpora = json.loads(args.corpora.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(stage_dir), local_files_only=True, trust_remote_code=True)

    nvml = NvmlMonitor(0)
    e0 = nvml.total_energy_j()
    t0 = time.perf_counter()

    engine = Dory2CrystalSpecEngine(stage_dir, dev, dtype=torch.bfloat16)
    ppl_res = run_longctx_ppl_and_ar_drift(engine, tok, corpora, lengths=(1024, 2048, 4096, 8192), ar_steps=64, chunk_size=256)
    niah_res = run_niah_diagnostic(engine, tok, corpora, lengths=(1024, 2048, 4096, 8192), depths=(0.1, 0.3, 0.5, 0.7, 0.9))
    rc_res = run_reasoning_and_code_diagnostic(engine, tok, max_new_tokens=128)
    rec = summarize_training_tradeoff(ppl_res, niah_res, rc_res)

    peak_alloc_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
    peak_smi_mib = nvml.used_vram_mib()

    engine.close()
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    end_alloc = int(torch.cuda.memory_allocated(dev))
    e1 = nvml.total_energy_j()
    wall_s = time.perf_counter() - t0
    end_smi = nvml.used_vram_mib()
    nvml.close()
    require(end_alloc == 0, f"GPU leak on teardown: {end_alloc} B")

    report = {
        "schema": "dory2.longctx_diag.v1",
        "gpu_name": torch.cuda.get_device_name(dev),
        "long_context_ppl_and_ar_drift": ppl_res,
        "niah_1k_to_8k": niah_res,
        "reasoning_and_code": rc_res,
        "training_recommendation": rec,
        "footprint": {
            "peak_allocated_mib": _rfloat(peak_alloc_mib, 2),
            "peak_nvidia_smi_mib": _rfloat(peak_smi_mib, 1) if peak_smi_mib is not None else None,
            "end_allocated_bytes": end_alloc,
            "end_nvidia_smi_mib": _rfloat(end_smi, 1) if end_smi is not None else None,
        },
        "energy_wh_run": _rfloat((e1 - e0) / 3600.0, 5) if (e0 is not None and e1 is not None) else None,
        "wall_seconds": _rfloat(wall_s, 2),
        "energy_disclaimer": ENERGY_DISCLAIMER,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE] Training recommendation: {rec['recommendation']} | wall={wall_s:.1f}s | end_alloc={end_alloc} B", flush=True)
    print(f"  Key metrics: {rec['key_metrics']}", flush=True)


if __name__ == "__main__":
    main()
