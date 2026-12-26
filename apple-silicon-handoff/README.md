# Apple Silicon M1 Max Flagship Handoff

This directory is the engineering handoff for the MacBook team. It contains the
approved model roster, the exact quantization recipes already derived and
verified, and the release gate protocol. The MacBook team can start building
immediately without redoing research, sizing, competitor census or operator
derivation.

## Approved roster and build priority

Gemma-4 E2B is skipped by directive. Gemma-4 E4B is the small Gemma 4 target.

| Priority | Model | Base repo | Params | License | M1 Max targets |
|---|---|---|---|---|---|
| 1 | Mistral 5 Nano | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | 95.2B total / 6.7B active | Mistral 5 Ecosystem | N64 (64 GB), N32 (32 GB) |
| 2 | Gemma-4 E4B | `google/gemma-4-E4B-it` | 7.996B | Apache-2.0 | 32 GB and 64 GB high-precision |
| 3 | Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` | 26.39B, 128 experts top-8 | Apache-2.0 | 32 GB (<=7.7 bpw), 64 GB (<=15.5 bpw) |
| 4 | Muse Glimmer 1.5 | `ahrazzle/Muse-Glimmer-1.5-30B-Dyadic-G64-4.49bpw-mlabs` | 29.78B | Apache-2.0 | 32 GB (<=6.8 bpw), 64 GB (<=13.7 bpw) |
| 5 | Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` | 56.82B live count | Apache-2.0 | 32 GB (<=3.6 bpw), 64 GB (<=7.2 bpw) |
| 6 | Gemma-4 26B-A4B | `google/gemma-4-26B-A4B-it` | 25.81B, 128 experts | Apache-2.0 | 32 GB (7.7 bpw), 64 GB (15.5 bpw) |
| 6 | Gemma-4 31B | `google/gemma-4-31B-it` | 31.27B | Apache-2.0 | 32 GB (6.1 bpw), 64 GB (12.7 bpw) |

### Mistral 5 Nano: Apple Silicon M1 Max only

The base model `mistralai/NemoChonk-Nano-95B-A7B-Preview` ships as MXFP4 at
58.98 GiB. `mlx-lm` has no `nemochonk` module, so the only verified stock
runtime path is `llama.cpp` GGUF with Metal. Two builds are approved:

- **N64** (64 GB machine, <=48 GiB wired): target ~4.0 bpw, 41.2 to 41.5 GiB.
  Byte-matched to `ggml-org` Q2_K (41.19 GiB, 465k+ downloads) and `botdevhq`
  MLX-64GB (41.50 GiB, 2,428 downloads). The goal is to beat both on quality
  using stock `llama.cpp` GGUF Metal with zero custom loader.
- **N32** (32 GB machine, <=24 GiB wired): target 2.0 bpw mixed, 22.73 GiB
  peak at 4K context, 23.35 GiB at 32K with Q4 KV. This is the first stock
  `llama.cpp` 32 GB Mac fit for this model; no existing stock file fits.

Competitor census for Mistral 5 Nano (all verified on the Hub):

| Repo | Format | Size (GiB) | Downloads | Caveat |
|---|---|---|---|---|
| `ggml-org/NemoChonk-...-GGUF` | Q2_K | 41.19 | 465,038 | official llama.cpp quant, generic K-quant |
| `ggml-org/NemoChonk-...-GGUF` | MXFP4 | 49.72 | 465,038 | exceeds 48 GiB wired budget |
| `antirez/mistral-5-nano-gguf` | Q8_0-MXFP4-Q2_K | 45.66 | 23,960 | popular GGUF set |
| `antirez/mistral-5-nano-gguf` | Q8_0-IQ2_XXS-Q2_K | 33.76 | 23,960 | smallest antirez stock |
| `botdevhq/Mistral-5-Nano-95B-MLX-64GB` | MLX mixed | 41.50 | 2,428 | custom `mlx-serve` runtime |
| `botdevhq/Mistral-5-Nano-95B-MLX-48GB` | MLX v3 trellis | 32.78 | 2,400 | custom runtime, KL 0.0869 vs Lossless |
| `shinmegamiboson/...-LookAtMyQuant-24GB` | custom binary | 23.91 | 126 | custom format, no KV headroom |
| `shinmegamiboson/...-LookAtMyQuant-32GB` | custom binary | 31.77 | 222 | exceeds 24 GiB safe budget |

## Zero-rework quantization math and calibration playbook

Every recipe below is already derived and verified. Plug them straight into
`llama.cpp` imatrix and quantization builds. The full operator proofs and the
345 exact rational checks live in the tangential-Kronecker experiment record
(#207). The 4:1 bit-exchange criterion and the value-brake analysis live in
#205.

### PC-WSC full-Sigma_a Kronecker imatrix

Use the full input covariance Sigma_a (the full matrix, not its diagonal) as
the Kronecker weight in the PC-WSC Hessian-conditioned imatrix. A diagonal
Sigma_a proxy was proven to reverse the true risk ranking on a counterexample:
it misranks tensors and produces a worse allocation than the full matrix. The
Kronecker risk identity is `tr(DeltaW^T G DeltaW Sigma_a) = vec(DeltaW)^T
(Sigma_a ⊗ G) vec(DeltaW)`. Compute the imatrix from calibration tokens only;
all quality numbers are held-out.

### Tangential-Kronecker (TANG_KRON) W_down clipping

Apply a 0.35 to 1.00 clip grid on late-layer `W_down` blocks, selected by the
TANG_KRON objective: full Sigma_a Kronecker weight coupled with the
RMSNorm-tangential Fisher row weights. The final RMSNorm Jacobian is the
rank-1 Woodbury resolvent `J_x = rho^-1 (I_d + x x^T/(d epsilon))^-1`. A
perturbation purely along x is suppressed by the factor epsilon/rho^2, so only
the tangential component of quantization error can hurt the output. The
coupled objective `tr(DeltaW Sigma_a DeltaW^T diag(w))` with tangential row
weights `w_r` cuts 2-bit L27 `W_down` KL by 5.58% (base) and 5.71% (instruct)
versus the input-only `KRON_SIGMA` objective, and beats RTN by 5.30x and 5.38x
respectively. It also recovers exact FP32 arithmetic on 140 of 142 prompts
(base) and 141 of 142 (instruct), with zero custom loader. The clip grid
prior alpha is approximately 0.53.

### 4:1 bit-exchange Pareto allocation

Use the Proposition-1 4:1 exchange criterion: one extra bit must buy at least
4x error reduction (`S_1 > 4 S_2`). The equal-rate quadratic model gives the
per-bit error variance as 2^(-2b); at equal sensitivities the uniform (3,3)
allocation is the unique equal-budget minimum, and an asymmetric (4,2) split
beats (3,3) only when the sensitivity ratio exceeds 4. The 17/8 = 2.125
convexity factor separates (4,2) from (3,3) at equal weight. Apply this per
tensor group:

- Embeddings and output head: Q5 to Q6 (not BF16).
- Attention `wq/wk/wv/wo` and the DSA indexer: Q8.
- KV cache: Q8 at 4K, Q4 profile at 32K depth.
- MoE experts and FFN: mixed bits allocated per tensor by the Pareto rule.
- MTP head: Q8.

## Apple Silicon M1 Max verification, benchmark and release gate protocol

### Memory measurement protocol

Measure separately: download size (the GGUF or MLX file on disk) versus
measured Metal peak RAM (wired memory from `vm_stat` or the footprint
interface) at 4K and 32K context. Never equate download size with runtime
memory. Report real `tok/s` for both prompt and generation on the physical M1
Max. Report exact perplexity, held-out KL against the BF16 base, and an
arithmetic or sanity panel (for example 142 prompts) against the nearest
community baseline at matched footprint, within plus or minus 0.5% of bytes.

### Hugging Face release naming and the 10 consumer release rules

Name every derived repo `<OriginalBaseName>-<QuantTag>-mlabs` under the
`ahrazzle/` namespace. Ship stock drop-in GGUF or MLX only. A custom loader is
allowed only when it beats stock cleanly and is clearly labeled as a custom
runtime; the default is zero custom loaders.

Every upload must pass the 10 consumer release rules (R1 through R10) plus
card hygiene on the first try:

- **R1** Effective bpw truth: `8 x weight bytes / params` matches the claimed
  bpw within 5%.
- **R2** No sub-16-bit label on storage that is 16-bit or wider.
- **R3** Runtime memory is measured and stated separately from download size,
  with hardware, batch, context, runtime version and a component breakdown.
- **R4** A consumer-tier claim requires measured peak at or below 0.90x of
  the tier size.
- **R5** Anything outside the consumer envelope (peak above 24 GB or a loader
  that expands BF16) carries a `[RESEARCH-ONLY]` title prefix and states
  minimum hardware.
- **R6** A drop-in claim ships a copy-paste stock-only command and the card
  references no custom loader or patch.
- **R7** The runtime has upstream architecture support evidence, a support
  URL, or the first line declares CUSTOM RUNTIME.
- **R8** Every comparative claim carries a matched-byte baseline with repo,
  exact bytes and SHA-256.
- **R9** Every quality claim carries metric, dataset, positive integer n,
  integer seed and a confidence interval. A perplexity-only claim at positive
  KL is banned.
- **R10** The card file manifest matches the live Hub sibling API exactly:
  names, sizes, dtypes, declared params versus header params, and claimed
  library, license and base model.

The three-tier policy is `flagship` (must pass all R1 through R10),
`research-iteration` (requires a YAML tag and a factual non-flagship note;
exempt from R3, R4, R6, R7), and `archived-research` (requires the YAML tag
and an archived banner; must not appear in any collection).

### Kill gates

- KL gate fails: publish the negative result, do not suppress it.
- Any tier needing a custom loader: reject the tier.
- Any claimed fit above the wired budget: remove the tier.
- Speed below 0.95x of the matched baseline: reject the tier.

## Files in this directory

| File | Purpose |
|---|---|
| `README.md` | This start-here handoff. |
| `TARGETS_AND_BUDGETS.json` | Machine-readable manifest of every approved target. |
| `MISTRAL_5_NANO_PLAYBOOK.md` | Deep-dive runbook for the N64 and N32 builds. |
| `verify_handoff_manifest.py` | Stdlib verifier for the manifest. Run it three times under `-I -B`, `-I -O -B` and `-I -B -W error`; output must be byte-identical. |
