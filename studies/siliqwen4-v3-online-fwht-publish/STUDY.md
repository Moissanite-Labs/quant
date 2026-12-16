# SiliQwen-4-35B-A3B v3 — Online-FWHT + PC-WSC+DRQ 4-bit Verification Study

Published Hugging Face release: [`ahrazzle/SiliQwen-4-35B-A3B-v3-OnlineFWHT-4bit`](https://huggingface.co/ahrazzle/SiliQwen-4-35B-A3B-v3-OnlineFWHT-4bit) (commit `6b07447a844f7125a6f3acfce74d6caea8e29dcb`, Apache-2.0 inherited from `Qwen/Qwen4-35B-A3B@c93e56b88723`).

## Motivation and Mechanism

Folding a rotated Mixture-of-Experts weight matrix back into BF16 (`(W Q) Q^T -> BF16`) introduces a `3e-8` relative Frobenius rounding perturbation that amplifies through 40 layers of 256-expert top-8 routing (`router Jaccard = 0.93296`) and imposes a measured `0.022557` WikiText-2 KL-divergence tax on the fold-back identity arm before any weight quantisation occurs (both from `studies/strike-e-qwen4-35b-moe/receipts/stage_e2_quant_rem.json` → `arms.E2b_bf16_fwht_identity`). Keeping the Kronecker-factored blockwise Fast Walsh-Hadamard Transform (FWHT) **online** on input activations (`x @ Q` in FP32) removes that fold-back tax completely.

Pairing online FWHT with Hessian-damped 4-bit `PC-WSC+DRQ` (`group_size=64`, signed `[-8, +7]`) across 36 MoE layers (`9,216` experts), symmetric INT8 on the 4 highest-sensitivity MoE layers (`[16, 21, 23, 30]`, `1,024` experts), unquantised BF16 across all 40 routers (`mlp.gate`), attention projections, and the vision encoder, and 5-shard CPU-pinned per-row symmetric INT8 compression (`float32` scales) for the 20.48B hashed n-gram PLE table yields a full multimodal `transformers` checkpoint with zero LoRA recovery.

## Lineage Progression (`SiliQwen-4-35B-A3B`)

| Stage / Release | Runtime & Modality | Footprint | WT2 PPL | WT2 KLD | Prompts / OCR |
| :--- | :--- | :--- | :---: | :---: | :---: |
| [`SiliQwen-4-35B-A3B-8GB-B2-Pro`](https://huggingface.co/ahrazzle/SiliQwen-4-35B-A3B-8GB-B2-Pro) (v1) | Custom CUDA `.slqw v4` (text-only) | `14.67 GiB` (`7.16 GiB` VRAM + `7.80 GiB` mmap) | `10.700`* | — | Text-only |
| [`siliqwen4-v2-b2pro`](https://huggingface.co/ahrazzle/siliqwen4-v2-b2pro) (v2) | Custom CUDA `.slqw v5` (text-only) | `14.61 GiB` (`17.34 dB` mean SQNR) | — | — | Text-only |
| `Qwen/Qwen4-35B-A3B` BF16 baseline | `transformers` (multimodal) | `~108 GiB` (`~70 GiB` GPU + `38.2 GiB` CPU) | `9.7696` | `0.000000` | `12/12` / `11/12` |
| Unrotated 4-bit `PC-WSC` (`C1e`) | Multimodal (weight-folded) | 4-bit experts | — | `0.107644` | — / `11/12` |
| Weight-folded `FWHT + PC-WSC+DRQ` | Multimodal (`(W Q) Q^T -> BF16`) | 4-bit experts | — | `0.096349` | — / `12/12` |
| Pure 4-bit Online-FWHT (`G=64`) | `transformers` + Triton (multimodal) | `22.09 GiB` GPU VRAM | `9.8151` | `0.078099` | `12/12` / `12/12` |
| **`SiliQwen-4-35B-A3B v3` (this release)** | **`transformers` + Triton (multimodal)** | **`43.20 GiB` (`23.532 GiB` GPU + `19.67 GiB` CPU)** | **`9.7502`** | **`0.068006`** | **`12/12` / `12/12`** |

The two weight-folded rows are from `studies/strike-e-qwen4-35b-moe` (`receipts/stage_e2_quant_rem.json` → `arms.E2a_c1e_pcwsc_4b.wt2.wt2_kld_mean = 0.107644` and `arms.E2b_fwht_pcwsc_drq_4b.wt2.wt2_kld_mean = 0.096349`), not from this PR's receipts.

*\*v1 was measured on a separate text-only WikiText-2 split (`10.339` BF16 PPL); all rows from BF16 downward share the identical disjoint multimodal split (`cal_eval_overlap = 0`, 12 test passages, 1,888 NLL tokens, 768 KLD tokens).*

## Cold Subprocess Verification Summary (`NVIDIA H200`)

* **Cold load & memory:** `5.3 s` cold load (`5.49 s` upload-run parity check), `23.532 GiB` resident GPU VRAM (`24.135 GiB` peak PyTorch), `19.67 GiB` CPU-pinned `SymInt8Embedding` PLE, `0` meta tensors, `40/40` unquantised BF16 routers.
* **Disjoint WikiText-2 & downstream:** `WT2 PPL = 9.7502` (`0.2%` below BF16 `9.7696`; a single run with no seed variance or interval, so within noise of BF16), `WT2 KLD = 0.068006` (`P95 = 0.309214`, `top-1 = 86.85%`, `router Jaccard = 0.8896`), `12/12` exact prompts, `12/12` high-resolution OCR/VQA.
* **Bit-exact shard parity:** Cold reload of the exact uploaded shards produced `delta_wt2_ppl = 0.000000`, `delta_wt2_nll = 0.000000`, and `load_and_infer.py` `RC = 0`. All 30 Hub files (`11` weight shards) matched `SHA256SUMS` bit-for-bit on the live Hub.
* **Triton W4A16 GEMV:** `6.86 tok/s` (`2.23x` faster than the `3.08 tok/s` PyTorch fallback; layer-0 `max_abs = 0.014038`, 40-layer `top-1 match = True`).
* **Rejected ablations:** Quantising 310 attention/vision linears (`KLD = 0.124338`, `+0.0299` regression) and standalone $H$-orthogonal `REM(0.15)` (`KLD +0.004841`, `AdvAmp 243.88 -> 255.70`) were both rejected.
* **Optional `345 KB` Schmitt multi-band vision guard:** `12/12` clean OCR, `0/12` false positives, `3/3` static high-frequency exploits latched, `-93.75%` boundary chattering reduction (`16 -> 1` flips). **Honest caveat:** full white-box adaptive `STE+EoT PGD` ($L_\infty \le 8/255$, 20 steps, 2 restarts) inside the passband can still evade this lightweight detector without full adversarial training.

## Observed Single-GPU `10 Hz` NVML Telemetry

* **Triton W4A16 decode window (`310` samples, `30.97 s`, `365` tok):** `141.311 W` avg (`147.071 W` peak), `11.991839 J/tok`, `0.08339 tok/J`, `1.21584 Wh`, `41.0 °C`, `unknown_bits=0x0`, `throttle_mask=0x0`.
* **Full cold-verify suite (`2,531` samples, `254.03 s`, `10,443` tok):** `144.388 W` avg (`149.370 W` peak), `3.512303 J/tok`, `0.284714 tok/J`, `10.1886 Wh`, `40.8 °C` avg (`42.0 °C` peak), `unknown_bits=0x0`, `throttle_mask=0x0`.

> Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).

*Board-level GPU power sampled via `nvmlDeviceGetPowerUsage` at `10 Hz`; excludes host CPU, DRAM, NIC, storage, and datacentre PUE overhead.*

## Offline Verification

```bash
bash studies/siliqwen4-v3-online-fwht-publish/check.sh
```
