# Dory 2.0 4B Stage 1B Option B+ kit

This kit contains the training, draft distillation, requantization and evaluation code for Stage 1B. The [report](DORY2_STAGE1B_REPORT.md) and [benchmark receipt](STAGE1B_E2E_BENCH.json) describe the recorded H200 and RTX 3080 runs. Provide checkpoints, calibration data and training traces separately.

## Source and inputs

- Set `DORY2_STAGE1A_DIR` to the Python source and chat template from the [Stage 1A package](https://github.com/Moissanite-Labs/quant/tree/2dc089bfafd2c106a60498d879ffc4ce27bec955/dory2_4b_stage1a).

- Set `DORY2_E2E_DIR` to the [CrystalSpec engine](https://github.com/Moissanite-Labs/quant/tree/e1ff811d17114de5c82b283c3788b8e2907e6102/dory2_4b_e2e_crystalspec) and `DORY2_KERNELS_DIR` to its [SM86 backend](https://github.com/Moissanite-Labs/kernels/tree/6d7e8201ff6ee7b129cebda3f46b7d43ee2992f7/dory2_sm86_e2e). The corresponding sibling directories also work.

- Set `DORY2_SNAPSHOT` to a local BF16 snapshot. The recorded run used revision `d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be`. The CPU dry run reads tokenizer and configuration metadata and the tensor index.

- Set `DORY2_CORPORA` to a local JSON file with separate calibration and evaluation strings named `wt2_cal_text`, `wt2_eval_text`, `c4_cal_text` and `c4_eval_text`. Each evaluation stream needs at least 8,256 tokens for the training checks.

## Verify on CPU

Use Python with PyTorch, Transformers, safetensors, tokenizers and Jinja2. From this directory, run the following checks with the companion sources in place. The CPU tests need no compiled GPU library.

```sh
sha256sum -c SHA256SUMS
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 WEIGHTS=0
python3 -I -B test_stage1b_dryrun.py
python3 -I -O -B test_stage1b_dryrun.py
python3 -I -B -W error test_stage1b_dryrun.py
python3 -I -B bench_stage1b_e2e.py --cpu-selftest
python3 -I -B requant_and_ablate_stage1b.py --cpu-selftest
python3 -I -B dory2_lyapunov_k1_to_k8.py --cpu-selftest
```

## Recorded run entry points

- `synthesize_nebius_traces.py` builds six families of training prompts and verifies the responses. Use `--dry-run` for local fixtures. Live requests read `NEBIUS_API_KEY` and `DORY2_TEACHER_MODEL` from the environment. Use the recorded provider rates and enforce the spending limit on the provider account.

- `modal_stage1b_runner.py` stages the BF16 base and runs the recorded H200 training schedule. The runner imports the installed Modal SDK and uses the shared objectives in `stage1b_train.py`. `modal_dory2_stage1b.py` and `nebius_dory2_traces.py` are the earlier five-domain preflight tools.

- `requant_and_ablate_stage1b.py` expects the local BF16 snapshot, downloaded adapter and W8 draft, and a local Stage 1A output directory containing its calibration file. Give it a new output directory and a report path outside the checkout.

- `bench_stage1b_e2e.py` uses the requantized checkpoint and W8 draft. Build the CUDA and suffix libraries using the companion packages before a GPU rerun. Give the benchmark its own output path to preserve the recorded receipt.

- `run_stage1b_longctx.py` and `run_stage1b_lyapunov.py` accept a local checkpoint and an output path. Pass `--allow-generated-code` to the long-context script only in an isolated environment if you want the optional generated Python diagnostic.

The earlier GPU results are recorded evidence. The shipping verification exercised the offline paths only.
