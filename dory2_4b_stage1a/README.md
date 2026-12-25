# Dory 2.0 4B CrystalSpec Stage 1A

This directory contains Apache-2.0 Hugging Face `auto_map` modules, a chat template, and scripts for quantising and evaluating Dory 2.0 4B. The quantiser streams a local BF16 checkpoint into mixed 4-bit and 8-bit weights with 16-bit activations (W4A16/W8A16). Supply the checkpoint locally.

## Measurements

The standalone model matched the BF16 reference through four loop depths. The maximum absolute logit difference was 1.43e-5, with 100% top-token agreement. The 2.84 GiB quantised checkpoint loaded directly on an 8 GiB RTX 3080 Laptop GPU in 0.72 s and peaked at 3.48 GiB of allocated memory at 8,192 tokens.

| Held-out text | Quantised / BF16 perplexity at four loops |
| --- | --- |
| WikiText-2 | 1.0130x |
| C4 | 1.0005x |
| Math | 0.9986x |

The largest weighted input-column score in `L10.down_proj` was 2,838.7x the second largest. The squared ReLU activations averaged 90.04% zeros. The relative residual change across the five-GDP seam was 1.77x the change inside three-GDP spans.

All nine linear maps fitted without gradient training missed the 20% held-out KL reduction target for reusing the last loop's key/value cache. The best map improved KL by 2.2%. At a mean depth near 2.74 loops, the direct logit margin matched the four-loop top token 99.76% of the time, compared with 99.15% for the margin with a one-bit sign probe.

The recorded runs are in [DORY2_STAGE1A_METRICS.json](DORY2_STAGE1A_METRICS.json), [DORY2_KV_GAUGE_ABLATION.json](DORY2_KV_GAUGE_ABLATION.json), and [DORY2_STAGE1A_QUANT_BENCH.json](DORY2_STAGE1A_QUANT_BENCH.json).

## Run the checks

Use Python with PyTorch, Transformers, Safetensors, and Jinja2. From this directory, run the deterministic CPU checks with a small synthetic model. Add `--snapshot /path/to/bf16-checkpoint` to also check the local checkpoint headers and render the chat template with its tokenizer.

```sh
sha256sum -c SHA256SUMS
python3 -I -B verify_dory2_package_cpu.py
python3 -I -O -B verify_dory2_package_cpu.py
python3 -I -B -W error verify_dory2_package_cpu.py
```

For the CUDA runs, install Triton and supply a local BF16 checkpoint and a corpus JSON file. The corpus JSON uses four strings named `wt2_cal_text`, `wt2_eval_text`, `c4_cal_text`, and `c4_eval_text`. Use separate calibration and evaluation text with enough tokens for the slices in `build_token_batches`. Different text yields different scores.

```sh
(
    set -e
    for script in dory2_stream_diag.py ablate_kv_gauge_bf16.py dory2_quant_and_bench.py; do
        python3 -I -B "$script" --snapshot "$DORY2_SNAPSHOT" \
            --corpora "$DORY2_CORPORA" --stage-dir "$DORY2_OUTPUT"
    done
)
```

Set `DORY2_SNAPSHOT` and `DORY2_CORPORA` to the local inputs and `DORY2_OUTPUT` to a directory outside the checkout. The scripts write calibration data, the standalone checkpoint with its `auto_map` config, and fresh measurement reports there.
