# Dory 2.0 4B CrystalSpec v7 engine

This engine runs the quantized Dory 2.0 4B model with CUDA Graph replay, mixed 4-bit and 8-bit projections, and exact zero skipping in the feed-forward layers. It supports greedy decoding, draft-and-verify decoding, and early exit based on the gap between the two highest logits. The code is Apache-2.0.

## RTX 3080 Laptop GPU results

The recorded run peaked at **4.001 GiB** of the GPU's 8 GiB across the tested modes. Throughput averages the math, code and prose prompts. Board energy comes from NVIDIA Management Library (NVML) telemetry. Temperature, fan curves and dynamic power limits can change the energy readings.

| Decode mode | Mean tok/s | Speedup vs eager | J/tok (run report) |
| --- | ---: | ---: | ---: |
| Eager Stage 1A, `k=4` | 8.04 | 1.00x | 10.19 |
| Fused, sparse and graphed, exact `k=4` | **56.57** | **7.04x** | 1.68 |
| Lossless `k=1 -> 4` with Shared-I and suffix copying | **55.83** | 6.94x | 1.73 |
| `direct_margin` adaptive exit | **87.77** | **10.92x** | 1.14 |

The saved JSON records 10.157 J/tok for eager and 1.692 J/tok for fused decoding. The table preserves the run report’s 10.19 and 1.68 J/tok. The source measurements do not resolve the difference.

Shared-I reuses the input block during verification. The suffix automaton copies matching spans in under 6 µs in the reported run. This mode reached **61.18 tok/s** on code and had **0 mismatches in 192 tokens** against fused greedy `k=4`. Adaptive exit averaged **2.01 loops** (`k_bar`) and agreed with `k=4` on **94.7%** of forced-teacher tokens, where both modes received the same token history.

Free-running token agreement was 23.44%.

"Exact `k=4`" denotes full-loop greedy decoding in the fused engine. Its token agreement with the eager implementation was 97.92% on these prompts. See [DORY2_E2E_BENCH.json](DORY2_E2E_BENCH.json) for per-prompt data.

## Serial draft cost

A serial `k=1` draft pass takes 7.91 ms, or **46.4%** of a 17.03 ms `k=4` step. Each draft pays for input and output blocks (`I+O`), the vocabulary projection (`lm_head`), and one recurrent loop. The 46.4% measures the whole draft pass, including that loop.

With three serial drafts, one shared input block and a four-row verify pass, a cycle costs `3 × 7.91 + 1.43 + 24.88 = 50.04 ms`. Break-even requires **`E[L] >= 2.94`** emitted tokens per cycle, including the verifier's extra token, because `50.04 / 17.03 = 2.94`. The observed 3.005 tokens per cycle sat near that threshold.

The serial draft cost implies an optimistic **2.15x** asymptotic ceiling (`17.03 / 7.91`). At perfect acceptance the extra verifier token still costs a verify pass, whose overhead exceeds one draft step here.

Distilling `k=4` into `k=1` can improve acceptance. A lightweight multi-token prediction or EAGLE draft head on the existing output hidden state `h_O` could also avoid a full forward pass per draft token. At three emitted tokens per 27.5 ms cycle, this gives about 109 tok/s with exact verification. **100+ tok/s is a projection** contingent on draft latency and acceptance.

## Long-context cache diagnostic

From 1K to 8K context, `last_loop` used one shared key/value cache across loop passes. Its streaming perplexity stayed within **1.0056x** of `per_loop`. Both passed **20/20** single-needle and **2/2** multi-needle retrieval tests (0 percentage point drop). On autoregressive continuations, the top-token flip rate rose from **3.13% to 11.72%**.

The 72 KiB zero-train linear gauge map was falsified as a perplexity repair in this test. It raised streaming perplexity relative to raw `last_loop` at all four lengths. See [DORY2_LONGCTX_DIAG.json](DORY2_LONGCTX_DIAG.json).

## Run the CPU checks

Use Python with PyTorch, Transformers and safetensors, plus a C11 compiler. Export `DORY2_STAGE1A_DIR` to the Python source directory from the [Stage 1A reference](https://github.com/Moissanite-Labs/quant/tree/2dc089bfafd2c106a60498d879ffc4ce27bec955/dory2_4b_stage1a).

Export `DORY2_KERNELS_DIR` to the companion `dory2_sm86_e2e` directory in the [kernels repository](https://github.com/Moissanite-Labs/kernels/tree/6d7e8201ff6ee7b129cebda3f46b7d43ee2992f7/dory2_sm86_e2e). Only the suffix automaton needs a native build.

```sh
sha256sum -c SHA256SUMS
cc -O3 -Wall -Wextra -Werror -std=c11 -shared -fPIC suffix_draft.c -lm -o libsuffix_draft.so
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 WEIGHTS=0
python3 -I -B dory2_crystalspec_engine.py --cpu-selftest
python3 -I -B dory2_longctx_diag.py --cpu-selftest
```

A separate GPU run needs the compiled companion CUDA library and an existing local Stage 1A checkpoint passed with `--checkpoint-dir`. Run `--mode eager-only` before `--mode fused-only` with the same `--ref-cache` and token budget.

For fused calibration, `--corpora` must point to JSON with `wt2_cal_text`. The diagnostic requires `wt2_eval_text` and `c4_eval_text` (at least 8K tokens each).

GPU profiling uses local checkpoint code. The long-context code test also executes generated Python, so the full diagnostic requires `--allow-generated-code` and should run in an isolated environment. The recorded GPU measurements predate this CPU-only verification.
