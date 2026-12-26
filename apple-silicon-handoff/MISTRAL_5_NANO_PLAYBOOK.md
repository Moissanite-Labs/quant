# Mistral 5 Nano N64 and N32 playbook

This runbook covers the two Apple-Silicon-only Mistral 5 Nano builds: N64 for
the 64 GB M1 Max and N32 for the 32 GB M1 Max. Both use stock `llama.cpp`
GGUF with Metal. No custom loader is needed or allowed.

## Base model quirks

The canonical repo is `mistralai/NemoChonk-Nano-95B-A7B-Preview`. The slug
`mistralai/Mistral-5-Nano-95B-A7B` redirects here. It is part of the NemoChonk
family, jointly pretrained by Mistral AI and NVIDIA in the Nemotron Coalition.

Key facts from the live config:

- 95.2B total parameters, 6.7B active (model card figures; there is no
  safetensors index, so these come from the card and `params.json`).
- 58.98 GiB on disk in 4 consolidated shards, MXFP4 experts.
- dim 3072, 72 layers, 16 query heads, 1 KV head, head_dim 256.
- hidden_dim 12288, vocab 262144 (n4-v6 Tekken), 1M context.
- Untied embeddings. 512 experts, top-10 plus 1 shared. expert_hidden 4096,
  latent 768.
- DSA sparse attention: top-k 2048, 4 indexer heads, fp8 KV cache.
- Hybrid layer pattern of M (GDP linear attention) and E (attention) layers.
  The pattern string has 60 letters (32 M + 28 E) but n_layers is 72, so the
  exact mapping of the remaining 12 layers is unpublished. 28 E layers is a
  lower bound, 40 is an upper bound.
- 1-layer MTP head (depth 3). Pixtral-style vision tower (30 layers, hidden
  2048).
- License: Mistral 5 Ecosystem Open-Weight License (SPDX `other`).

## Why stock llama.cpp GGUF Metal is the only verified path

`mlx-lm` has no `nemochonk` module (verified: no file in `mlx_lm/models/`).
Every existing MLX release uses a custom runtime (`mlx-serve` plus trellis
expert compression). LookAtMyQuant uses a custom binary format with no
config.json. The only verified stock engine is `llama.cpp` GGUF with Metal.
The smallest official stock GGUF is Q2_K at 41.19 GiB, which does not fit a
32 GB machine and barely fits a 64 GB machine's 48 GiB wired budget.

## Shared recipe for N64 and N32

Both builds share the same calibration and quantization pipeline:

1. Bake the exact gauge folds (zero-centered RMSNorm, global-NoPE Hadamard,
   gated attention) into ordinary tensors. The output format stays a standard
   GGUF that stock `llama.cpp` reads.
2. Compute the PC-WSC Hessian-conditioned imatrix from 1M mixed calibration
   tokens using the full-Sigma_a Kronecker weighting. Do not use the diagonal
   proxy; it was proven to reverse the risk ranking.
3. Run a pure-Fraction Pareto per-tensor bit allocation under the 4:1
   exchange criterion (`S_1 > 4 S_2`).
4. Apply the late-layer `W_down` clip grid from 0.35 to 1.00, selected by the
   TANG_KRON objective (full Sigma_a Kronecker coupled with tangential
   Fisher row weights). The prior alpha is approximately 0.53.
5. Tensor-type bit assignment: embeddings and head at Q5 to Q6 (not BF16),
   attention `wq/wk/wv/wo` and the DSA indexer at Q8, KV cache at Q8 (Q4
   profile at 32K depth), MoE experts allocated per tensor by the Pareto
   rule, MTP head at Q8.

## N64 build (64 GB M1 Max, <=48 GiB wired)

Exact max uniform bpw: 4.27 at 4K context, 4.07 at 32K. Target approximately
4.0 bpw, which is 41.2 to 44.33 GiB of weights. At 44.33 GiB weights plus
0.875 GiB KV at 32K plus reserve, the peak is 45.96 GiB, inside the 48 GiB
budget.

Byte-matched baselines:

- `ggml-org` Q2_K: 41.19 GiB, 465,038 downloads. Generic K-quant, no
  Hessian conditioning, no Pareto allocation, no W_down clipping.
- `botdevhq` MLX-64GB: 41.50 GiB, 2,428 downloads. Custom `mlx-serve`
  runtime, varies bits by layer but publishes no Pareto allocation and no
  W_down clipping. The published KL 0.0869 belongs to the 48 GB v3 sibling,
  not this file.

At matched bytes versus Q2_K, the quality win comes by construction from the
conditioning, allocation and clipping. Versus the MLX recipe, the win must
come from those same three levers, so the gate is a strict KL ratio, not a
vibe.

### N64 tensor-type regex bit allocation plan

Use these `llama.cpp` quantization type overrides. The exact regex depends on
the tensor naming in the converted GGUF; adjust the pattern to match the
actual tensor names:

```
# embeddings and output head: Q5_K
^(token_embd|output)\..*  ->  Q5_K
# attention projections and DSA indexer: Q8_0
^layers\.\d+\.(attn|self_attn)\.(q_proj|k_proj|v_proj|o_proj|indexer).*
  ->  Q8_0
# MoE experts: per-tensor Pareto, start at Q4_K with Q6_K for sensitive ones
^layers\.\d+\.mlp\.experts\..*  ->  Q4_K (Pareto-adjusted per tensor)
# shared expert and FFN down projections: Q5_K to Q6_K
^layers\.\d+\.mlp\.(down_proj|shared_expert).*  ->  Q5_K
# late-layer W_down (last 4 layers): clipped TANG_KRON at 2 to 3 bits
^layers\.(6[8-9]|7[0-1])\..*down.*  ->  clip grid 0.35..1.00, TANG_KRON objective
# MTP head: Q8_0
^mtp\..*  ->  Q8_0
```

## N32 build (32 GB M1 Max, <=24 GiB wired)

Exact max uniform bpw: 2.11 at 4K, 1.91 at 32K. Target 2.0 bpw mixed, which
is 22.17 GiB of weights. Exact peak: 22.73 GiB at 4K with fp8 KV (224 MiB),
or 23.35 GiB at 32K with Q4 KV. At 32K with fp8 KV the peak would be 23.79
GiB, also inside 24 GiB but with less slack.

This is the first stock-runtime Mistral 5 Nano that fits a 32 GB Mac at all.
No existing stock file fits: the smallest stock GGUF is 41.19 GiB.

Falsifiable baselines: `LookAtMyQuant-24GB` (23.91 GiB, custom binary format,
no KV headroom) is the quality bar at matched bytes, plus a stock-loader
proof. `botdevhq` MLX-48GB (32.78 GiB) does not fit the 24 GiB safe budget.

### N32 tensor-type regex bit allocation plan

Same structure as N64 but at lower bits. The 2.0 bpw target means most tensors
land at 2 bits with sensitive ones at 3 to 4 bits:

```
# embeddings and output head: Q4_K (not BF16, not Q5)
^(token_embd|output)\..*  ->  Q4_K
# attention projections and DSA indexer: Q6_K (was Q8 on N64)
^layers\.\d+\.(attn|self_attn)\.(q_proj|k_proj|v_proj|o_proj|indexer).*
  ->  Q6_K
# MoE experts: IQ2_XXS to Q2_K, per-tensor Pareto
^layers\.\d+\.mlp\.experts\..*  ->  IQ2_XXS (Pareto-adjusted to Q2_K per tensor)
# shared expert and FFN down projections: Q3_K to Q4_K
^layers\.\d+\.mlp\.(down_proj|shared_expert).*  ->  Q3_K
# late-layer W_down (last 4 layers): clipped TANG_KRON at 2 bits
^layers\.(6[8-9]|7[0-1])\..*down.*  ->  clip grid 0.35..1.00, TANG_KRON objective
# MTP head: Q6_K
^mtp\..*  ->  Q6_K
# KV cache: Q4_K at 32K context
# (set via llama.cpp -ctk q4_0 -cvk q4_0 at inference)
```

## Calibration commands

Convert and quantize with stock `llama.cpp`. Replace paths with your local
checkout:

```bash
# 1. Convert the base model to GGUF F16
python3 convert_hf_to_gguf.py mistralai/NemoChonk-Nano-95B-A7B-Preview --outfile nano-f16.gguf

# 2. Generate the imatrix from calibration tokens (1M mixed tokens)
llama-imatrix -m nano-f16.gguf -f calibration.txt -o nano-imatrix.dat \
  -p 1024 -b 512 --process-output

# 3. N64: quantize at the target bit allocation with the imatrix
llama-quantize nano-f16.gguf nano-N64.gguf Q4_K_M \
  --imatrix nano-imatrix.dat --n-o 1024

# 4. N32: same imatrix, lower bit target
llama-quantize nano-f16.gguf nano-N32.gguf IQ2_XXS \
  --imatrix nano-imatrix.dat --n-o 1024

# 5. Apply the W_down clip grid on the last 4 layers using the TANG_KRON
#    objective. This step requires the clipping tool from the companion
#    experiment record; it writes ordinary GGUF tensors, no custom loader.
```

## Falsification and promotion gates

Every comparison is at matched bytes (within plus or minus 0.5%) with SHA-256
recorded for every file.

**Quality.** Mean KL on WikiText-2 at 32,768 tokens, plus 8,192 Python tokens,
plus 12 reasoning prompts, against the BF16 base. PASS when the mean KL ratio
(ours versus baseline) is at or below 0.80 with the 95% paired-bootstrap upper
bound below 0.90. Secondary gates: at most 1 percentage point drop on
GSM8K-200, MATH-500 and HumanEval+ 164.

**Speed.** `llama-bench` and `llama-cli` decode tok/s on the physical M1 Max
(64 GB; the 32 GB profile uses a wired-limit cap). Command: `-p 512 -n 256`.
PASS at 0.95x or better of the matched baseline. Report prefill tok/s too.

**Memory.** Peak wired footprint (`vm_stat` wired or the footprint interface)
at or below 24 GiB for N32 and 48 GiB for N64, reported with KV dtype and
context length.

**Kill gates.** If the KL gate fails, publish the negative result. If any
tier needs a custom loader, reject it. If any claimed fit exceeds the wired
budget, remove the tier.

## Reference

The operator proofs (345 exact rational checks, zero floats) and the
tangential-Kronecker clipping results are in the companion experiment record
#207. The 4:1 bit-exchange criterion and the value-brake analysis are in #205.
The published paper on bit-allocation convexity is at
https://www.alphaxiv.org/abs/2612.value-brake-bit-allocation-qwen25.
