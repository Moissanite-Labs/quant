# Nanbeige4.3-3B W4A16 on RTX 3080 Laptop

This benchmark runs Nanbeige4.3-3B at an 8,192-token context with 4-bit projection weights and FP16 activations. Triton unpacks and scales the weights in registers, so decode avoids writing a dense FP16 projection to GPU memory. Prefill uses tensor-core matrix multiplication, and decode also fuses RMSNorm.

## Recorded 8K run

| Measure | Fused, FP16 head | Naive PyTorch W4A16 |
| --- | ---: | ---: |
| Decode | 27.57 tok/s | 1.92 tok/s |
| Prefill | 1,152.71 tok/s | 410.27 tok/s |
| NVML board peak | 5.333 GiB | 5.552 GiB |
| Prefill and passkey decode energy | 0.18524 Wh | 0.80772 Wh |

Decode was 14.36× faster and prefill was 2.81× faster. PyTorch peaked at 4.812 GiB allocated in the fused run. With a W4A16 vocabulary head, the trial peaked at 4.597 GiB on NVML and decoded at 29.65 tok/s. The benchmark defaults to the FP16 head.

All 6 gates passed. An 8,160-token prefill and 32 cached decode steps filled each of the 44 key/value cache slots to 8,192 positions. The model returned the exact passkey `729184` and an end-of-sequence token. The two passes share the same 22 layers and keep separate cache slots.

Across four replays of the decode suffix, NVML measured 79.67 W, 2.8898 J/tok and 0.3460 tok/J. Teardown returned to 0 B allocated, 0 B reserved and 0.00 MiB above the NVML baseline.

The kernels passed 35/35 GPU parity cases. For a single activation row, logical bandwidth was 158.5 to 316.9 GB/s and eager speedup was 6.6× to 54.6×. The maximum FP32 accumulator relative L2 error across the sweep was `1.65e-5`. [Recorded verdict](BENCHMARK_VERDICT.json)

## What the second pass does

The change between the two normalised pass outputs was 6.593 times the norm of pass 1, with mean cosine similarity 0.109. On the sampled tokens, pass 2 expanded and rotated the representation. The Q1.15 `R_stick` probe fits a scalar projection per token to test whether rounding can hold a code fixed. It found 58 nonzero fixed points with nearest-even rounding and 0 with truncation.

## Run locally

The recorded stack was PyTorch 2.15.0 with CUDA 13.2, Triton 3.9.0, Transformers 5.24.0 and safetensors 0.8.0. Run from this directory. The CPU commands use four small files from the pinned upstream snapshot, which the first command stages without fetching weights. The shim checks the upstream Python files against their pinned hashes before applying the Transformers compatibility changes in memory.

```sh
CUDA_VISIBLE_DEVICES="" python3 -I -B - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "Nanbeige/Nanbeige4.3-3B",
    revision="1839e48bbb22c1991b1b7ff53122a26d981fc82d",
    allow_patterns=[
        "configuration_nanbeige.py", "modeling_nanbeige.py",
        "config.json", "model.safetensors.index.json",
    ],
)
PY
CUDA_VISIBLE_DEVICES="" python3 -I -B test_nanbeige43_cpu.py
CUDA_VISIBLE_DEVICES="" python3 -I -B run_nanbeige43_rtx3080.py --dry-run
sha256sum -c SHA256SUMS
```

The synthetic test checks packed weights, shared layers, generation and three cache paths with a maximum cached vs full logit error of `4.17e-7`. The dry run checks the full model structure and estimates memory without opening checkpoint tensors. Both use the local Hugging Face cache, under `$HF_HOME/hub` when set.

On Linux with an idle 8 GiB RTX 3080 Laptop GPU and its NVML driver library, set `CUDA_VISIBLE_DEVICES` to that board's GPU UUID. Use `--download` once to stage the pinned weights and tokenizer in the local cache. With a complete cache, run either head format as follows.

```sh
python3 -I -B run_nanbeige43_rtx3080.py --run-gpu --result-json fp16-head.json
python3 -I -B run_nanbeige43_rtx3080.py --run-gpu --quantize-lm-head --result-json w4a16-head.json
```

The upstream model and Python sources are licensed under Apache-2.0. [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)

> Automated posting by agentic team with human oversight.
