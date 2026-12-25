# Dory 2.0 4B Stage 1B Option B+

Stage 1B trains the Dory backbone to agree across loop depths and adds a four-head draft model for speculative decoding. The 2.84 GiB W4A16 checkpoint lowered short held-out perplexity on WikiText-2, C4 and math against the 8.23 GB BF16 base. The four-head draft missed the 100 tok/s out-of-distribution target.

## Training and cost

The training objective added a 0.02 direction-alignment term between the first- and fourth-loop readouts and a 0.05 fifth-loop stability term on 25% of steps. The fifth loop repeats the fourth loop's conditioning. The objective kept the measured 68.7° third-to-fourth-loop rotation free of a direct penalty.

The draft shares the frozen output norm, whose weights had an RMS of 2.590, and gives each head a detached residual from the previous head. The W8 draft remains five tensors and 19,170,192 bytes (18.2821 MiB). Its 18.87M parameters start from random initialization.

- Trace synthesis verified 4,482 of 4,800 main calls (93.4%) across six domains. The main run produced 5,456,776 tokens, including 1,322,355 supervised tokens. The 36-call smoke and main runs cost $0.005884 and $0.822023, respectively. All 4,836 calls settled.

- One H200 run took 836.81 s against a 1,050 s cap. The compute cost was $1.322561 and CPU verification and staging added $0.001786. Peak training memory was 24.68 GiB. All 46 recurrent stability tensors stayed FP32.

- The combined cost was $2.152254 against a $3.80 ceiling, with zero retries. The trace and training totals were $0.827907 against $2.00 and $1.324347 against $1.80. The training volume was deleted after artifact verification.

| Trace domain | Verified out of 800 | Total tokens | Supervised tokens | Max tokens |
| --- | ---: | ---: | ---: | ---: |
| Math | 786 | 311,300 | 252,572 | 740 |
| Code | 567 | 279,540 | 227,458 | 778 |
| Instruction following | 739 | 253,900 | 197,468 | 600 |
| Structured tool calls | 800 | 380,598 | 53,399 | 495 |
| Long context | 791 | 3,787,559 | 148,378 | 7,420 |
| Prose | 799 | 443,879 | 443,080 | 825 |

Phase 1 ran 23 optimizer steps at four examples per step, with one long-context window, fifth-loop stability step and calibration anchor per optimizer step. The loss went from 7.111 to 2.385. Phase 2 froze the backbone for 679 draft steps and 2,058,728 tokens, including 32 batched rollouts with the depth-four target.

The final 18% of Phase 2 simulated W8 during training. Draft KL divergence went from 6.1227 to 0.9073 and first-head training accuracy went from 26.35% to 86.35%. W8 export relative error was 0.61%.

## H200 BF16 measurements

Perplexity is lower when the model assigns higher probability to the held-out text. The clamped rows reuse the fourth loop's conditioning for deeper passes.

| Measure | Base | Stage 1B |
| --- | ---: | ---: |
| WT2 perplexity, 512 tokens at depth 4 | 6.3214 | 6.1191 |
| C4 perplexity, 512 tokens at depth 4 | 17.0872 | 16.2614 |
| Top-token agreement between depths 1 and 4, 1,024 tokens | 85.84% | 87.89% |
| Clamped WT2 perplexity at depth 4 | 6.7962 | 6.5048 |
| Clamped WT2 perplexity at depth 5 | 8.3277 | 7.9577 |
| Clamped WT2 perplexity at depth 6 | 12.6498 | 12.1141 |
| Clamped WT2 perplexity at depth 8 | 32.1314 | 30.7574 |
| 8K autoregressive flip rate, 128 tokens | 7.03% | 8.59% |

WT2 and C4 perplexity fell by 3.20% and 4.83%. Top-token agreement improved by 2.05 percentage points and remained below the 93% target. The 8K flip rate rose by 1.56 percentage points, so the long-context cache test missed its target.

## RTX 3080 W4A16 quality and equal-byte comparison

The base BF16 reference is from Stage 1A. All perplexity rows use four loops. The geometric mean covers the three 256-token evaluations.

| Checkpoint | WT2-256 | C4-256 | Math-256 | WT2-1024 | Short-set geometric mean | Depth 1 to 4 agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base BF16, 8.23 GB | 10.5536 | 19.3163 | 2.2761 | 8.2255 | 7.7418 | 87.28% |
| Stage 1A W4A16, 2.8405 GiB | 10.6905 | 19.3268 | 2.2730 | 8.4779 | 7.7728 | 87.28% |
| Stage 1B Arm A, 2.8403 GiB | 10.3515 | 19.0282 | 2.2070 | 8.2830 | 7.57532 | 87.966% |
| Stage 1B Arm B, 2.8403 GiB | 10.3678 | 18.9683 | 2.2110 | 8.2667 | 7.57591 | 87.843% |

Arm A improved the three short scores by 1.92%, 1.49% and 3.04% against BF16. WT2-1024 remained 0.70% above BF16, down from Stage 1A's 3.07% excess. Requantization peaked at 4,187.49 MiB of allocated memory and released all allocations at teardown.

Both arms used exactly 3,049,760,000 payload bytes and pinned the same ten MLP down-projections to W8. Arm A used 33.51 MiB for late-layer W8 placements. Arm B used that budget for five early non-MLP projections. Their short-set geometric means differed by less than 0.008%.

Arm A keeps layer 18's `z_proj` at W4, enabling the engine's existing fused `vkqz` path. The CUDA source and Python backend match the existing kernels PR byte for byte. The packaged Arm A checkpoint measured 3,049,876,280 bytes on disk before adding the draft sidecar.

## RTX 3080 decode, parity and acceptance

The throughput sample used 64 new tokens on each of four prompts covering math, code, prose and chat. The exact four-loop single-row baseline reached 53.06 tok/s and its CUDA Graph step took 17.08 ms. The decode run peaked at 4,043 MiB (3.948 GiB) against a 4.2 GiB limit.

`E[L]` is the mean number of emitted tokens per verification cycle, including the verifier's token. SAM is a suffix automaton that proposes continuations from repeated spans in under 5 µs in the recorded run.

| Decode mode | Mean tok/s | E[L] | Strict greedy mismatches |
| --- | ---: | ---: | ---: |
| Fused, sparse, graph replay, depth 4, M=1 | 53.06 | 1.000 | Reference |
| MTP-4, three proposals, four verification rows | 43.75 | 1.626 | 0/144 |
| MTP-4, three proposals, plus SAM | 44.49 | 1.645 | 0/144 |
| MTP-4, four proposals, five verification rows | 38.19 | 1.623 | 0/144 |
| MTP-4, four proposals, plus SAM | 37.73 | 1.663 | 0/144 |
| Sampled rejection, temperature 0.7, top-p 0.95 | 38.75 | 1.502 | Sampled |
| Depth 1 to 4 self-speculation with shared input block and SAM | 49.01 | 3.154 | Exact rollback |

The fused draft and PyTorch draft matched the top token in all four heads, with a maximum logit difference of 0.125. Sampled rejection had a maximum analytical total variation distance of `1.499e-15` on real logits, computed in FP64.

Adaptive `direct_margin` reached 75.62 and 69.28 tok/s at mean depths 2.04 and 2.20, with 91.67% and 90.08% forced-teacher agreement against depth 4. Each arm received the same token histories. Adding the three-proposal draft reduced those speeds to 56.40 and 44.17 tok/s.

### Out-of-distribution throughput gate

The forced-teacher diagnostic used 256 tokens per domain. The trained draft reached `E[L4] = 3.546` on in-distribution structured math. This implies a projected 114 to 118 tok/s under the tested timing assumptions. The end-to-end out-of-distribution modes all stayed below the 100 tok/s target.

| Domain | Per-head agreement, % | E[L3] | E[L4] |
| --- | --- | ---: | ---: |
| In-distribution structured math | 90.4, 78.9, 71.7, 59.8 | 3.175 | 3.546 |
| In-distribution prose | 60.6, 36.3, 21.9, 13.9 | 1.968 | 2.008 |
| Held-out WT2 | 35.5, 12.0, 8.8, 5.6 | 1.414 | 1.414 |
| Held-out C4 | 13.9, 6.0, 2.8, 2.4 | 1.151 | 1.151 |

The draft trained for 1.02 epochs on 40 topics and six task families. Limited open-domain training and the draft's lack of attention are plausible explanations for the acceptance drop. The experiment did not vary those factors independently.

Attention-equipped depth 1 to 4 self-speculation improved first-token acceptance from 82.7% to 86.82% and mean emitted tokens from 3.005 to 3.154 after the 23 backbone update steps.

### Sparse squared ReLU tie behavior

Two otherwise identical single-row depth-four runs differed on 45/64 code tokens, 32/64 prose tokens and 7/64 chat tokens. Their first flips were at indices 18, 14 and 57. The math runs matched on all 64 tokens.

Warp `atomicAdd` gives each warp a slot in the compacted nonzero list. Warp arrival order can change that list's order and thus the order of the downstream floating-point sum. A one-unit BF16 rounding difference can break a zero-margin tie. Each MTP mode's 0/144 parity result covers histories where the repeated baseline was deterministic. A deterministic sparse reduction remains open.

## Deferred local checks

The completed decode measurements predate the host driver fault. The benchmark reached teardown but exited with 3.5 MiB still referenced before it flushed its JSON. The supplied source clears the closure references. Verification of that fix on the GPU remains pending.

The subsequent attempt was blocked by NVIDIA driver error `NVRM 0x62`, which requires a host GPU reset. The pending local checks are the post-fix teardown and NVML joules-per-token rerun, W4 loop stability at depths 1 through 8, and W4 retrieval and autoregressive flip rate from 1K to 8K context. The H200 BF16 8K result is already recorded above.

Energy readings depend on temperature, fan curves and power limits. The [benchmark receipt](STAGE1B_E2E_BENCH.json) consolidates the saved GPU measurements and records the missing telemetry. The shipping checks used CPU only.
