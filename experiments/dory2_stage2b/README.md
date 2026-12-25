# Dory 2.0 4B Stage 2 and 2B

This study packages a recurrent state update, a batched greedy verifier with prefix rollback, and per-token activation rounding. The CPU verifier checks all three on synthetic tensors and replays saved greedy token traces. The measured results come from earlier runs on an NVIDIA RTX 3080 Laptop.

## Run the CPU verifier

From this directory, use Python 3.11 or newer with `torch` installed.

```sh
CUDA_VISIBLE_DEVICES="" WEIGHTS=0 PYTHON=python3 bash verify.sh
```

The wrapper compares stdout byte for byte across `-I -B`, `-I -O -B`, and `-I -B -W error`. It checks 64 recurrent prefixes per dtype, 1,620 rollback cases, and 36 recorded prompt runs across six speculative arms. All tensors used by the verifier are created on CPU. The package needs only its local source and JSON files for these checks.

## Householder-WY state update

Let `A` be the decayed GDP state, `K` the three key columns, and `V` the three value columns. Three sequential rank-one updates give `S = A + K T (Vᵀ - Kᵀ A)`. The projector acts on the left of the 64 × 32 state. With `D = diag(beta)`, the lower triangular factor solves `(I + D tril(Kᵀ K, -1)) T = D`. The solve also works for dependent keys.

Across 23 real GDP layers and 32 prefixes per layer, the maximum state differences were 2.66e-15 in FP64 and 2.38e-6 in FP32. The BF16 readout differed by at most 6.10e-5. At one row, median time rose from 0.1731 to 0.1753 ms. At 32 rows it rose from 2.0840 to 2.2149 ms. Both timings compare fused kernels. A fused Triton lowering remains a follow-up for runtime speedup.

## Batched verification and rollback

One graph consumes a pending token and `K` proposed tokens. Each of its `M = K + 1` rows predicts the next token. The first rejection emits the target prediction. A fully accepted draft earns a bonus prediction. With `N` tokens emitted, restore recurrent and convolution state from snapshot `N - 1` and advance the per-loop key/value (KV) cursor by `N`. The last emitted token arrives as input on the next cycle.

The prefix audit compared logits, GDP state, convolution state, and live keys and values byte for byte with sequential decoding. All five comparisons were zero across 12 prefixes. The two BF16 auxiliary products use independent rows to preserve single-row rounding. Packed 4-bit and 8-bit projections stay batched, and sparse reductions keep the same order for each row.

All six arms had 0/288 greedy token mismatches, including the first token from prefill on each prompt. The earlier Stage 1B draft and suffix lookup path had 41/192. Peak device-wide VRAM was 3.974 GiB. The six arms combine draft widths 2, 3 and 4 with suffix lookup alone (A1) or a two-loop probe when the suffix pair is absent (A2).

| Prompt group | A2, K=2 (tok/s) | Pooled sequential (tok/s) |
| --- | ---: | ---: |
| Four fixed prompts | 47.09 | 54.24 |
| Repetitive and code | 56.26 | 54.02 |
| Diverse | 43.98 | 54.24 |

The four fixed prompts yielded 2.00 tokens per cycle against a break-even rate of 2.30. The fixed suite used 86.05 W on average, 2.175 J per decode token, and 0.11359 Wh including prefill. Temperature peaked at 80 °C during the decode phase. Energy varies with temperature, cooling and power limits.

## Causal rounding and quantization

A3 rounds activations to signed 8-bit values using a scale from each token row after inverse channel scaling. Changing later tokens left every audited prefix logit bit unchanged at sequence lengths 16, 256 and 1024 across all tested arms. This checks causality. A3 raised perplexity on all three WikiText-2 windows for Q2 at alpha 0.50 by 0.08536, 0.01633 and 0.03288.

The Stage 1B reference used an adaptation of NVIDIA's searched mixed NVFP4 checkpoint. The fresh arms started from BF16 and used round-to-nearest (RTN) or activation-aware weight quantization (AWQ). At 256 tokens the fresh arms scored 7.25–7.68 apart from Q3 at alpha 0.75, which scored 8.0043. The 7.25 result used 8-bit repeated mixers.

| Arm | Payload (GiB) | WikiText-2 perplexity at 256 / 512 / 1024 tokens |
| --- | ---: | --- |
| Stage 1B, mixed adapted | 2.840 | 6.7952 / 6.2828 / 8.2949 |
| Q1, symmetric RTN | 2.718 | 7.3505 / 6.8227 / 8.9352 |
| Q2, asymmetric AWQ, alpha 0.50 | 2.777 | 7.3706 / 6.6350 / 8.7635 |
| Q2, asymmetric AWQ, alpha 0.75 | 2.777 | 7.6768 / 6.9797 / 9.0971 |
| Q3, AWQ with 8-bit conditioning, alpha 0.50 | 2.821 | 7.5321 / 6.7063 / 8.9278 |
| Q3, AWQ with 8-bit conditioning, alpha 0.75 | 2.821 | 8.0043 / 6.9946 / 9.2944 |
| Q3, also retaining repeated mixers at 8 bits | 3.476 | 7.2496 / 6.5324 / 8.7587 |

The conditioning, seam and state-update matrices contain 164.7M parameters. The mixers in the repeated layers add 1.432B. The fresh arms kept a BF16 embedding and an 8-bit output head. AWQ used 64 calibration sequences of 128 tokens with zero shared 16-token spans against the evaluation windows.

Fixed four-loop decoding scored 6.7908 perplexity at 54.21 tok/s on the separate teacher-forced 256-token adaptive-loop test. With nonzero early-exit thresholds, perplexity rose to 7.3265–7.3554 and decode fell to 31.51–40.21 tok/s. Each early exit copied loop two's KV state into the skipped loop slots.

## Files and evidence

- [wy_gdp_lowering.py](wy_gdp_lowering.py) contains the tensor reference and a source transform for the fused GDP kernel.

- [parallel.py](parallel.py) contains graph capture, token verification and state commit. [kernels.py](kernels.py) specialises the packed projections, sparse compaction and causal attention.

- [codec.py](codec.py) contains the reference W4/W8 packer and A3 activation rounding.

- [results.json](results.json) stores the measured values, prefix audit counts and source hashes. [traces.json](traces.json) stores the input IDs, drafts, target predictions and outputs for replay.

The graph runner accepts an engine instance and its module from the caller. For engine integration, apply `specialize(source)` to the compatible SM86 backend and supply the resulting backend to the engine before constructing `Runner(engine, engine_module)`. The source exposes per-loop KV state, graph capture, and GDP and convolution snapshots. Use the backend source revision identified in the results file.

The CPU run checks the recurrence, packer, rollback and recorded token parity. Repeating the hardware measurements requires the original engine, local checkpoint and evaluation inputs. The WY and parallel decode timings are from separate runs.
