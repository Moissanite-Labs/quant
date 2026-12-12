# Landscape review 3 (2026-12-07): is Priority 1e obsolete or redundant?

Scope: Moissanite-Labs infra changes since 2026-12-01 plus the `ahrazzle` Hugging Face
namespace, checked against the running Priority 1e stratum (gemma-3-27b-it, Q8_0
reference, on the M1 Max 64 GB experimenter host). Verdict up front: no. The 1e stratum
is still the only gemma-3-27b-it measurement and the only one that can run on this host.

## What changed

- `Moissanite-Labs/silistack` (layer 8 umbrella): stack manifest, topological DAG
  planner, host doctor, clone-plan CLI, and a Pages explorer. It pins siliquant at
  `b8b39d2`, which predates the 2026-11-28 merges (#97, #98, #100, #118, #127, #128,
  #136), so the pin lags main at `7868b979`. It is a blueprint, not a compute path.
- `Moissanite-Labs/sili-vertical`: `.slqw v4/v5` packed runtime for 8 GiB NVIDIA
  `sm_86` GPUs plus C11 AVX2 CPU kernels, a Lean 4.36.0 controller, and a v5 packer
  covering 11 model specs (gemma-4-31B, Qwen4-35B-A3B, gpt-oss-20b, Mistral 24B,
  Nemotron 30B, Muse 30B, EKA-1, Inkling-2-Mini, Goedel-Prover-V3, and two more).
  No gemma-3-27b spec. CUDA `sm_86` and AVX2 are x86/NVIDIA only, so this runtime
  cannot serve Apple Silicon.
- `Moissanite-Labs/siligemma`: bare-metal `sm_86` engine and `.slgb v4` archives for
  gemma-4-E2B/E4B only, with a CPU packer and CPU parity tests. Its eval contract is
  WikiText-2 NLL against a BF16 teacher plus GSM8K, passkey, and ARC-Easy, with a
  preregistered JSON plan. Also `sm_86` only; no gemma-3 model.
- `ahrazzle` on Hugging Face (44 models): the new `slqw-v5` 8 GB VRAM packs
  (`siligemma4-31b-v2` on `google/gemma-4-31B-it`, `silimistral-24b-v2`,
  `silimumotron35-30b-v2`, `siliqwen4-v2-b2pro`, `siligptoss-20b-v2`,
  `silimuse-30b-v2`), the SiliGemma/SiliQwen flagships, Inkling, SiliSphere, aletheia
  micro-models, and `caelis-v1`. Searching the namespace for `27b` and `gemma-3-27b`
  returns nothing. No published gemma-3-27b artifact exists.
- siliquant issue #138 (high-VRAM scale-up plan): moves to exact BF16 teacher KL on
  cloud A100/L4 for Qwen3.5-9B, gemma-4-12B-it, and gemma-4-26B-A4B. Different models
  and a different host class. A BF16 27B teacher needs about 51 GiB of weights alone,
  which does not fit this 64 GB host, so the Q8_0 reference with the @16 stock controls
  remains the right local proxy for 1e.
- New open PRs #141 and #142 (with #126, #129, #134, #135, #139) are packed-kernel and
  KV-cache codec studies. None adds arms to the GGUF runner, so the 1e arm set is
  unchanged. The `devin/*results-gemma-4b/12b/e4b` branches carry the smaller-size
  results for the 4B to 12B to 27B trend readout.

## Consequences for 1e

- Keep the sweep running as preregistered: ngl 8, workers 6, stream-arms. The arm set
  and the Q8_0 reference stay as preregistered in PREREG-1E-2026-11-24.md.
- At readout, cross-reference two external contracts: the siligemma WikiText-2
  newline-split NLL table (BF16 teacher, cloud GPU) and the #138 exact BF16 teacher KL
  cloud runs. Our wikitext KL rows use the Q8_0 teacher on this host, so cross-strata
  comparisons need the stratum label, which every 1e row already carries.
- Flag to the stack maintainers (not done here): the silistack pin of siliquant lags
  main by the 2026-11-28 merges.

## Host and sweep status (2026-12-07 17:46 local)

Host uptime 11 days 23 hours, so the 2026-11-25 freeze left no reboot trace. That
matches the recorded diagnosis of a UI freeze under memory pressure, not a kernel
panic. Memory 51% free at check time. The sweep was relaunched at 17:40 local and the
resume-skip correctly skipped the 8 completed rows. 8 of 26 rows are done, 0 OOM so far.
Live checkpoints continue on PR #143 (`exp/gemma-27b-1e`).
