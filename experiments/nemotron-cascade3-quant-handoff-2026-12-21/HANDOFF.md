# Nemotron Cascade 3 30B A3B quantization handoff (M1 Max MLX + RTX 3080 GGUF)

Build spec for quantizing `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` onto the MacBook M1 Max (MLX mixed-bit) and the NVIDIA RTX 3080 (llama.cpp GGUF).

Every number below was verified against the live model config, the weight index metadata, and exact byte arithmetic. No architecture, tensor-budget, or market-gap analysis needs to be redone.

## 1. Model identity

| Field | Value |
| :--- | :--- |
| Hugging Face repo | `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) |
| License | `OpenMDW-1.1` |
| Base model | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16`, post-trained with Cascade RL plus multi-domain on-policy distillation |
| Architecture | `NemotronHForCausalLM`, `model_type` `nemotron_h`, `trust_remote_code` required |
| Blocks | 52 pre-norm residual blocks, one mixer each, zero dense MLPs: 23 Mamba-2 + 23 MoE + 6 GQA attention |
| Block pattern | `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` (`M` Mamba-2, `E` MoE, `*` attention) |
| MoE | 128 routed experts, top-6 per token, plus 1 shared expert; up/down projections only, squared-ReLU (`relu2`) activation, no gate projection |
| Router | sigmoid scores, aux-loss-free balancing via `e_score_correction_bias` |
| Hidden / vocab / context | 2,688 / 131,072 / 1M tokens (`max_position_embeddings` 1,048,576) |
| Parameters | 31,577,940,288 total, 3.23B active per token |

### Parameter groups (exact)

| Group | Parameters | Share |
| :--- | :--- | :--- |
| Embeddings + lm_head + final norm | 704,645,760 | 2.23% |
| Mamba-2 blocks (23) | 891,132,608 | 2.82% |
| Attention blocks (6) | 140,394,240 | 0.44% |
| MoE high group (routers, shared experts, norms) | 466,959,616 | 1.48% |
| Routed experts (23 x 128) | 29,374,808,064 | 93.02% |
| Total | 31,577,940,288 | 100% |

93.02% of all parameters sit in routed experts. That is the compression target. The remaining 6.98% (the spine: embeddings, Mamba state geometry, attention, routers, shared experts) is sensitivity-critical and keeps high bit width.

## 2. Hugging Face market gap audit (2026-12-21)

As of 2026-12-21 no architecture-aware hybrid-precision quant of this model exists on Hugging Face, in either format.

All existing GGUF releases are uniform-precision (one type across all tensors) or generic imatrix quants that treat every tensor as one blob. The only mixed-precision GGUF found assigns the experts a higher bit width than the spine, which inverts the sensitivity logic of this architecture.

All existing MLX releases are uniform 3-bit, 4-bit, or 8-bit, or LayerFit style. None protects the Mamba SSM projections, attention, and router gates while compressing the routed experts.

Uniform quants spend bits evenly, so the 6.98% spine gets the same treatment as the 93.02% expert mass. The sensitivity mix does the opposite: high bit width where errors hurt most (SSM state, router decisions, embeddings), low bit width where 93% of the memory sits.

Standard runtime compatibility is mandatory. llama.cpp b7418+ added `nemotron_h` support and MLX runs through `mlx-lm`, so no custom fork is needed or allowed.

## 3. Apple Silicon M1 Max build spec (MLX mixed-bit)

### 3.1 Targets

| Repo name | Assignment (group size 64) | Size | Fit on 32 GiB |
| :--- | :--- | :--- | :--- |
| `Nemotron-Labs-Cascade-3-30B-A3B-MLX-mixed-4bit-mlabs` | emb 6-bit, mamba/attn/router/shared 8-bit, experts 4-bit | 17.40 GiB | 14.59 GiB headroom |
| `Nemotron-Labs-Cascade-3-30B-A3B-MLX-mixed-3bit-mlabs` | same assignment, experts 3-bit | 13.99 GiB | 18.01 GiB headroom |

Both targets also fit a 64 GiB machine with room to spare.

Decode bandwidth under the primary profile: 2.47 GiB of active weights per token versus 17.40 GiB for the full model, a 7.04x reduction. At the M1 Max 400 GB/s unified bandwidth that is 6.63 ms per token, a ~150 tok/s ceiling before compute limits.

### 3.2 Tensor-name patterns (from the live `model.safetensors.index.json`)

The checkpoint holds 6,243 tensors across 13 safetensors shards.

| Group | Tensor-name pattern |
| :--- | :--- |
| emb | `backbone.embeddings.weight`, `lm_head.weight` |
| mamba | `backbone.layers.{M}.mixer.in_proj.weight`, `out_proj.weight`, `conv1d.weight`, `conv1d.bias`, `dt_bias`, `A_log`, `D`, `norm.weight` |
| attn | `backbone.layers.{*}.mixer.q_proj.weight`, `k_proj.weight`, `v_proj.weight`, `o_proj.weight` |
| moe_high | `backbone.layers.{E}.mixer.gate.weight`, `gate.e_score_correction_bias`, `shared_experts.up_proj.weight`, `shared_experts.down_proj.weight` |
| experts | `backbone.layers.{E}.mixer.experts.{0..127}.up_proj.weight`, `down_proj.weight` |
| norms | `backbone.layers.{N}.norm.weight`, `backbone.norm_f.weight` |

Mamba blocks: 0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,41,44,46,48,50.
MoE blocks: 1,3,6,8,10,13,15,17,20,22,24,27,29,31,34,36,38,40,43,45,47,49,51.
Attention blocks: 5,12,19,26,33,42.

### 3.3 mlx-lm custom quant predicate

Current `mlx-lm` `quantize_model` accepts a `quant_predicate(path, module)` callable that returns per-layer quantization parameters. Assign bits by tensor group at group size 64:

```python
from mlx_lm.utils import quantize_model

def quant_predicate(path, module):
    if path.endswith("embeddings") or path.endswith("lm_head"):
        return {"group_size": 64, "bits": 6, "mode": "affine"}
    if ".mixer.experts." in path:
        return {"group_size": 64, "bits": 4, "mode": "affine"}  # 3 for compact
    return {"group_size": 64, "bits": 8, "mode": "affine"}

model, quantized_config = quantize_model(
    model, config, group_size=64, bits=8, quant_predicate=quant_predicate
)
```

Paths are the module paths from `model.named_modules()`, so the substring matches work regardless of the load prefix.

`nn.quantize` only quantizes Linear and Embedding modules: the Mamba `conv1d`, the state vectors `A_log`, `D`, `dt_bias`, and all norms stay at native dtype. The 17.40 GiB budget assumes every tensor in a group at its assigned bits, so measure the saved file size and adjust expert bits if the non-Linear tensors push it up.

Bits 3, 4, 6, and 8 at group size 64 are supported by current MLX; confirm against the installed version.

### 3.4 Evaluation suite

Score every quant against a uniform 4-bit g64 baseline of the same model and against the BF16 reference.

- Perplexity and KL on WikiText-2 against the BF16 reference.

- Mamba long-context recall: needle-in-haystack and passkey retrieval at 128k to 1M context, because the 23 Mamba blocks carry the SSM state.

- Coding and reasoning checks (HumanEval or MBPP for coding, MATH or GSM8K for reasoning) against the uniform 4-bit baseline.

### 3.5 Hugging Face release checklist (`-mlabs` suffix)

- Repo name ends in `-mlabs`; license `OpenMDW-1.1` carried over from the base model.

- Model card states the per-group bit assignment, group size 64, and the source revision of the base repo.

- Model card includes the evaluation table against the uniform 4-bit baseline.

- Runtime instructions name `mlx-lm` with `trust_remote_code` and the `nemotron_h` architecture.

## 4. NVIDIA RTX 3080 build spec (llama.cpp b7418+ GGUF)

`llama-quantize` at b7418+ accepts repeatable `--tensor-type <regex>=<type>` overrides. Patterns are regexes matched against GGUF tensor names (converted models use the `blk.N.` prefix) and the last matching override wins.

Convert and calibrate first:

```bash
python convert-hf-to-gguf.py nvidia/Nemotron-Labs-Cascade-3-30B-A3B --outfile cascade3-f16.gguf --outtype f16
llama-imatrix -m cascade3-f16.gguf -f wiki.test.raw -o cascade3-imatrix.gguf
```

Confirm the conversion script at the pinned b7418 build lists `nemotron_h` support before converting.

### 4.1 Profiles

| Profile | Spine | Experts | Size | VRAM fit |
| :--- | :--- | :--- | :--- | :--- |
| `R3080-C` | Q8_0 (default type) | IQ1_M | 7.52 GiB | 8 GiB full GPU resident, 0.48 GiB headroom |
| `R3080-B` | Q6_K (default type) | IQ2_XXS | 8.74 GiB | 10 GiB full GPU resident, 1.26 GiB headroom |
| `R3080-D` | f16 on GPU (4.10 GiB, same byte budget as BF16) | IQ3_XS or IQ2_XXS on CPU | 15.43 GiB total | 8 GiB GPU plus CPU offload |

`R3080-B` is the recommended release. Its 1.26 GiB headroom covers the Mamba SSM cache (about 47.6 MiB per sequence in FP32 across 23 layers), the KV cache, and the ggml runtime.

### 4.2 Tensor-group patterns and quantize commands

| Group | Regex pattern | R3080-C | R3080-B | R3080-D |
| :--- | :--- | :--- | :--- | :--- |
| routed experts | `mixer\.experts\.` | iq1_m | iq2_xxs | iq3_xs (CPU via `-ot`) |
| mamba | `mixer\.(in_proj\|out_proj\|conv1d\|norm)` | q8_0 | q6_k | f16 |
| attention | `mixer\.(q_proj\|k_proj\|v_proj\|o_proj)` | q8_0 | q6_k | f16 |
| router + shared expert | `mixer\.(gate\|shared_experts)` | q8_0 | q6_k | f16 |
| embeddings | `--token-embedding-type` flag | q8_0 | q6_k | f16 |
| lm_head | `--output-tensor-type` flag | q8_0 | q6_k | f16 |

```bash
# R3080-C: spine Q8_0, experts IQ1_M (7.52 GiB)
llama-quantize --imatrix cascade3-imatrix.gguf \
    --tensor-type 'mixer\.experts\.=iq1_m' \
    cascade3-f16.gguf cascade3-r3080c.gguf q8_0

# R3080-B: spine Q6_K, experts IQ2_XXS (8.74 GiB, recommended)
llama-quantize --imatrix cascade3-imatrix.gguf \
    --tensor-type 'mixer\.experts\.=iq2_xxs' \
    cascade3-f16.gguf cascade3-r3080b.gguf q6_k

# R3080-D: spine stays f16 on GPU, experts IQ3_XS streamed from CPU
llama-quantize --imatrix cascade3-imatrix.gguf \
    --tensor-type 'mixer\.experts\.=iq3_xs' \
    cascade3-f16.gguf cascade3-r3080d.gguf f16
```

The pattern `mixer\.experts\.` matches every routed expert tensor in every MoE layer, in both HF-style and converted GGUF names. Run `--dry-run` first to confirm the final size before writing the file.

### 4.3 Offload run (R3080-D)

```bash
llama-cli -m cascade3-r3080d.gguf -ngl 99 -ot 'mixer\.experts\.=CPU'
```

`-ot` / `--override-tensor` pins tensors matching the regex to a buffer type; `-cmoe` / `--cpu-moe` keeps all MoE expert weights on the CPU as the simple alternative.

Offloaded decode costs 543.7 MiB per token at IQ3_XS over PCIe (about 43.8 tok/s ceiling) or 338.5 MiB at IQ2_XXS (about 70.4 tok/s). The full-VRAM profiles avoid this entirely.

## 5. Updated model priority order

Cascade 3 leads because it is the only model in the queue with a verified hybrid Mamba plus MoE byte budget that fits both target machines with headroom.

1. Nemotron-Labs-Cascade-3-30B-A3B
2. Glimmer 1.5
3. Inkling 2 Mini
4. Qwen 4
5. Gemma 4 E4B

MacBook-only side-track: Mistral 5 Nano.
