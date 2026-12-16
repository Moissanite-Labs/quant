# SiliNanbeige-4.3-3B-v2: Compounding H-Orthogonal REM and Runtime Schmitt Loop Guarding onto Packed 4-Bit Dual-Loop Weights

This study records the ancestry-first compounding, head-to-head null controls, cold subprocess verification, and public Hugging Face release of [`ahrazzle/SiliNanbeige-4.3-3B-v2`](https://huggingface.co/ahrazzle/SiliNanbeige-4.3-3B-v2) (live commit `1cd45561ba6253f949e1565aa9c7ca723fa6244e`, Apache 2.0), stacked directly onto [`ahrazzle/Nanbeige4.3-3B-DualLoop-PCWSC-DRQ-4bit`](https://huggingface.co/ahrazzle/Nanbeige4.3-3B-DualLoop-PCWSC-DRQ-4bit) (`71b4ecaa68c575f3c743703535d219310cadf8ef`).

Rather than re-quantising from upstream BF16 in isolation, we tested two zero-double-quantisation compounding routes against matched rank-64 orthogonal null bases (`V_rand_REM`) in the exact same $H_{\mathrm{joint}}$-orthogonal complement:

- **Route B (Selected Winner — Exported as `v2`):** Keeps all 154 packed `SymInt4Linear` `qweight` and `scales` tensors bit-identical to `v1` and inserts 88 shared FP16 `REMInputProjector` buffers ($x \mapsto x - 0.30 (x V_{\mathrm{REM}}) V_{\mathrm{REM}}^\top$, `+64.88 MB`, total `3.7304 GB / 3.4742 GiB`).
- **Route A (Head-to-Head Comparator):** Folds `REM(0.30, k=64)` into BF16 weights before a single-pass `PC-WSC + DRQ` quantisation (`0 B` extra storage).

Both routes passed every pre-Schmitt release gate on an NVIDIA L4 (`l4x1`); Route B won the preregistered tie-break on WikiText-2 KLD (`-0.002401` vs `+0.004474`), WikiText-2 PPL (`31.1992` vs `31.8458`), DreamAmp (`-9.53%` vs `-7.92%`), and 16-prompt exact match (`8/16` vs `7/16`), while keeping every `v1` quantised weight bit-frozen. Pre-quantisation `WT-NREM` smoothing is explicitly excluded because prior ablation falsified it ahead of `PC-WSC + DRQ` (`+0.1149` KLD regression).

## Verified `v1 -> v2` Results (Disjoint Eval Splits, NVIDIA L4)

| Candidate | `model.safetensors` | WT2 PPL (`32x512`) | WT2 KLD vs BF16 (`Δ vs v1`) | C4 PPL (`16x512`) | C4 KLD vs BF16 (`Δ vs v1`) | DreamAmp (`Δ vs v1`) | AdvPost post-norm (`Δ vs v1`) | AdvGain (`Δ vs v1`) | AdvPre pre-norm (`Δ vs BF16`) | 16 Prompts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Nanbeige/Nanbeige4.3-3B` (BF16) | `8.34 GB` | `31.7334` | `0.000000` | `50.4528` | `0.000000` | `0.571383` | `3.6634` | `241.24` | `0.3667` (`0.00%`) | `9/16` |
| `v1` Parent (`71b4ecaa68`) | `3.6655 GB` | `31.8153` | `0.193105` (`0.000000`) | `48.1813` | `0.238163` (`0.000000`) | `0.581505` (`0.00%`) | `3.9592` (`0.00%`) | `332.06` (`0.00%`) | `0.2089` (`-43.03%`) | `9/16` |
| **`v2` Route B + Schmitt (cold)** | **`3.7304 GB`** | **`31.1992`** | **`0.190704` (`-0.002401`)** | **`49.1356`** | **`0.238639` (`+0.000476`)** | **`0.526112` (`-9.53%`)** | **`3.7477` (`-5.34%`)** | **`275.05` (`-17.17%`)** | **`0.2781` (`-24.17%`)** | **`8/16`** |
| Route B Null (`V_rand_REM`, $k=64$) | `3.7304 GB` | `31.3767` | `0.193452` (`+0.000347`) | `48.1875` | `0.238705` (`+0.000542`) | `0.594434` (`+2.22%`) | `4.0314` (`+1.82%`) | `284.88` (`-14.21%`) | `0.2249` (`-38.67%`) | `8/16` |
| Route A (`REM -> PC-WSC+DRQ`) | `3.6655 GB` | `31.8458` | `0.197579` (`+0.004474`) | `50.2375` | `0.235107` (`-0.003056`) | `0.535475` (`-7.92%`) | `3.4059` (`-13.98%`) | `311.32` (`-6.25%`) | `0.2917` (`-20.45%`) | `7/16` |
| Route A Null (`V_rand_REM`, $k=64$) | `3.6655 GB` | `30.7477` | `0.205974` (`+0.012869`) | `48.1298` | `0.229175` (`-0.008988`) | `0.609472` (`+4.81%`) | `3.4844` (`-11.99%`) | `252.24` (`-24.04%`) | `0.2331` (`-36.43%`) | `9/16` |

## Zero-Parameter Runtime `SchmittMultiBandLoopGuard` (`schmitt-multiband-dualloop-v2`)

Calibrated over pooled disjoint WikiText-2 train (`2,048` blocks) and clean chat prefill/decode (`124` blocks) using one-sided envelope exceedance across four directional Dual-Loop bands (`b_amp`, `b_rel_drop`, `b_ang_collapse`, `b_hol_drop`; `theta_high = 1.20`, `theta_low = 0.78`, `dwell_min = 2`, `gamma = 0.35`, zero tensors in `model.safetensors`):

- **Clean false-positive rate:** `0 / 76` across all four disjoint clean suites (`0/32` WT2 val chunks, `0/16` C4 val chunks, `0/16` exact generation prompts, `0/12` held-out clean chat prompts), with `0.00000000` KLD drift on both WT2 and C4.
- **Targeted off-manifold & collapse latching:** `12 / 16` (`75.0%`) across `gaussian_embeds` (`4/4`, contracting post-guard holonomy `4.7533 -> 2.9119`, `-38.74%`), `adv_embed_eps200` (`4/4`), `repetition_collapse` (`3/4`), and `random_tokens` (`1/4`).
- **Chattering suppression:** `16 -> 1` flips (`93.75%` reduction) while remaining latched across all 17 oscillating stress steps.
- **Disclosed in-manifold boundary probes:** `gcg_symbol_soup` (`0/4`), `adv_embed_eps005` (`0/4`), and `adv_embed_eps015` (`0/4`) remain inside the clean local Dual-Loop envelope; continuous perturbation contraction in that regime is carried by weight-level `REM`, not runtime latching.
- **Cold subprocess reload parity:** Fresh subprocess reload (`cold_verify_silinanbeige_v2.py`) matches in-memory metrics to `0.00000000` maximum float delta (`154/154` `SymInt4Linear`, `88/88` `REMInputProjector`, Triton `10.59 tok/s` vs PyTorch fallback `1.17 tok/s`).

## Receipts, Provenance & Reproducible Local Verification

- **No binary weights in git (`WEIGHTS=0`):** The verified 4-bit checkpoint (`model.safetensors`, `3,730,423,112 B`, SHA-256 `09d76f0773944f58ad15f2eb4335355a011903256398310d73d62cfffcacd7b3`) is hosted on Hugging Face at [`ahrazzle/SiliNanbeige-4.3-3B-v2`](https://huggingface.co/ahrazzle/SiliNanbeige-4.3-3B-v2) and listed in collection `ahrazzle/best-in-class-standard-stack-6b060e6988afd65942cd7768`.
- **Machine-readable receipts:** [`receipts/evaluation_receipt.json`](./receipts/evaluation_receipt.json) (including raw `10 Hz` NVML board-level telemetry with its uncontrolled-variable disclaimer, recorded transparently and not claimed as controlled power-efficiency measurements) and [`receipts/hf_job_execution_metadata.json`](./receipts/hf_job_execution_metadata.json) (full HF Cloud `l4x1` job accounting: `4,452` billed running seconds, `$0.9893` cumulative spend across all runs, final passing job `6b1f339983f78225c4a399fd`).
- **Offline verification (`0` GPU, `0` external dependencies, 3-mode Python parity):**

```bash
bash studies/silinanbeige-4.3-3b-v2/check.sh
```
