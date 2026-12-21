# SiliGemma-4-26B-A4B Online-FWHT + PC-WSC+DRQ Verification Receipts

This directory archives the cold-subprocess verification receipts, export manifest, 10 Hz NVML power telemetry, and Hugging Face publication metadata for [`ahrazzle/SiliGemma-4-26B-A4B-FWHT-PCWSC-DRQ-4bit`](https://huggingface.co/ahrazzle/SiliGemma-4-26B-A4B-FWHT-PCWSC-DRQ-4bit) (`commit 24474243fd1eb2ddd12a63d9ebb200091600a528`), derived from `google/gemma-4-26B-A4B-it` (`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, Apache-2.0).

## Summary of Cold-Verified Results

- **Footprint:** `48.0674 GiB` BF16 -> **`14.5902 GiB` resident VRAM** (`15.0461 GiB` peak during 64-token autoregressive decode; `5.10 s` cold load across 4 shards, `0` meta tensors, tied `lm_head` diff `0.0`).
- **Packed Structure:** `30` `FwhtAsymInt4Experts` layers (`3,840` experts, 4-bit asymmetric `g=128`), `305` `FwhtAsymInt5Linear` attention and vision projections (5-bit asymmetric `g=128`), `30` unquantised BF16 routers, and `90` unquantised BF16 parallel dense MLP linears. Neither pre-quantisation `WT-NREM` nor default baked `REM` is applied.
- **Disjoint WikiText-2 Test (`16` passages, `3,498` predicted tokens, `0` overlap with calibration):** `WT2 PPL = 58.8972` (BF16 `57.9034`), `WT2 KLD = 0.064847` (`-11.34%` vs unrotated `PC-WSC+DRQ` `0.073144`, from the sibling arm in `studies/gemma4-26b-a4b-usws-rem-pcwsc/receipts/stage_g2_quant_rem.json` → `arms.G2a_4b_pcwsc_drq.wt2_chat.wt2_kld_mean`, same `16`-passage / `3,498`-token protocol), `top1_match = 0.90823`, and `router_replacement = 0.03828` (`0.93287` mean top-8 Jaccard).
- **Task & Multimodal Gates:** Exact Prompts **`12/12`**, High-Res OCR **`12/12`**, standalone `load_and_infer.py` text & image smoke **`RC = 0 / 0`**.
- **Triton W4A16/W5A16 Kernels:** Exact single-layer parity against FP32 PyTorch reference (`MoE L0 = 0.0`, `Attn Q0 = 0.0`, `Attn O K=8192 = 0.003906`, `Vision K=4304 = 0.0`, all `cos = 1.000000`), 30-layer cached decode `top1_match = True` (`cos = 0.99619`, `2` borderline MoE router tie-breaks), and **`8.23 tok/s`** decode throughput vs `3.34 tok/s` PyTorch fallback (**`2.464×` speedup**, `94.0%` of BF16 `8.76 tok/s`).
- **10 Hz NVML Power (NVIDIA H200, `unknown_bits = 0x0`):** `151.800 W` average (`12.347302 J/tok`, `0.0810 tok/J`, `1.03580 Wh`) over the dedicated Triton decode window; `183.596 W` average (`3.983897 J/tok`, `0.2510 tok/J`, `8.65391 Wh`) over the full cold-verify run.

> Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits). Board-level GPU power sampled via NVML nvmlDeviceGetPowerUsage at 10 Hz (trapezoidal integration over wall time); excludes host CPU, DRAM, NIC, storage, and datacenter PUE overhead.

## Reproducing Offline Verification

```bash
bash studies/siligemma4-26b-online-fwht-publish/check.sh
```

`check.sh` validates `SHA256SUMS`, runs the offline receipt verifier across `-I -B`, `-I -O -B`, and `-I -B -W error`, and executes a 12-case negative mutation suite confirming fail-closed enforcement on every structural, accuracy, NVML, manifest, and leak-hygiene invariant.
