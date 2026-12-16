#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export USE_HUB_KERNELS=0
export TRANSFORMERS_NO_KERNELS=1
export HF_HUB_DISABLE_KERNEL_DOWNLOAD=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[$(date -u +%FT%TZ)] === H200 Qwen4-35B-A3B Joint1b x 4/6 Full-Stack Launch ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
free -h || true

pip install --no-cache-dir -q --ignore-installed "Brotli>=1.2.0"
pip install --no-cache-dir -q \
    "jinja2>=3.1.6" \
    "transformers==5.27.1" \
    "accelerate==1.16.0" \
    tiktoken xgrammar pillow scipy pyarrow datasets nvidia-ml-py \
    "huggingface_hub>=0.30.0" "safetensors>=0.4.3"

WORK_DIR="/var/tmp/qwen4_joint1b46_work"
OUT_DIR="/var/tmp/qwen4_joint1b46_out"
BUCKET_ROOT="/mnt/exp_siliqwen4_stack"
BUCKET_OUT="${BUCKET_ROOT}/receipts"

mkdir -p "${WORK_DIR}" "${OUT_DIR}" "${BUCKET_OUT}"
cp "${BUCKET_ROOT}/quant_joint1b46_core.py" \
   "${BUCKET_ROOT}/usws_mlp_core.py" \
   "${BUCKET_ROOT}/run_qwen4_joint1b46_stack_cloud.py" \
   "${WORK_DIR}/"

echo "[$(date -u +%FT%TZ)] Running pre-flight CPU self-test ..."
CUDA_VISIBLE_DEVICES="" python3 -I -B "${WORK_DIR}/run_qwen4_joint1b46_stack_cloud.py" --cpu-selftest

echo "[$(date -u +%FT%TZ)] Launching 6-arm Qwen/Qwen4-35B-A3B experiment on CUDA ..."
python3 -I -B "${WORK_DIR}/run_qwen4_joint1b46_stack_cloud.py" \
    --model-id "Qwen/Qwen4-35B-A3B" \
    --device "cuda" \
    --out-dir "${OUT_DIR}" \
    --bucket-dir "${BUCKET_OUT}" \
    --seq-len 512 \
    --n-wt2-test-chunks 64 \
    --n-wt2-cal-chunks 32 \
    --n-wt2-val-chunks 16 \
    --wt2-batch-size 4 \
    --n-gsm8k-test 48 \
    --n-arc-test 40 \
    --n-mbpp-test 40 \
    --n-gsm8k-cal 12 \
    --n-arc-cal 10 \
    --n-mbpp-cal 10 \
    --gen-horizon 64 \
    --gen-batch-size 8 \
    --quant-expert-chunk 32

echo "[$(date -u +%FT%TZ)] Syncing artifacts to mounted bucket ..."
cp -fv "${OUT_DIR}"/* "${BUCKET_OUT}/" || true
ls -lh "${BUCKET_OUT}"
sync
echo "[$(date -u +%FT%TZ)] === COMPLETE ==="
