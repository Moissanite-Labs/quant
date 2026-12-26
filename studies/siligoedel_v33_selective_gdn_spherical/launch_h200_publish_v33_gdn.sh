#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_ENABLE_HF_TRANSFER=0
export USE_HUB_KERNELS=0
export TRANSFORMERS_NO_KERNELS=1
export HF_HUB_DISABLE_KERNEL_DOWNLOAD=1

CORE_MOUNT="${CORE_MOUNT:-/mnt/siligoedel_v32_core}"
LORA_MOUNT="${LORA_MOUNT:-/mnt/siligoedel_v32_core}"
DATA_MOUNT="${DATA_MOUNT:-/mnt/siligoedel_eval_data}"
SGQ4_MOUNT="${SGQ4_MOUNT:-/mnt/tubeguard_sgq4}"
SRC_MOUNT="${SRC_MOUNT:-/mnt/siligoedel_v33_gdn_src}"
PUB_MOUNT="${PUB_MOUNT:-/mnt/siligoedel_v33_gdn_pub}"
OUT_BUCKET_DIR="${OUT_BUCKET_DIR:-/mnt/siligoedel_v33_gdn_out/publish_receipts}"

mkdir -p /var/tmp/lean436 /var/tmp/v33_gdn_src /var/tmp/v33_gdn_pub "${OUT_BUCKET_DIR}"

LOG_LOCAL="/var/tmp/v33_gdn_pub/publish_h200.log"
sync_log() {
  if [ -f "${LOG_LOCAL}" ]; then
    cp -f "${LOG_LOCAL}" "${OUT_BUCKET_DIR}/publish_h200.log" || true
  fi
}
trap sync_log EXIT

exec > >(tee "${LOG_LOCAL}") 2>&1

echo "[launch_pub_v33_gdn] Installing lightweight runtime deps ..."
python3 -m pip install -q --no-cache-dir --ignore-installed "Brotli>=1.2.0"
python3 -m pip install -q --no-cache-dir \
  "safetensors>=0.4.5" \
  "tokenizers>=0.20.0" \
  "huggingface_hub>=0.30.0" \
  "datasets>=3.0.0" \
  "pyarrow>=17.0.0" \
  "nvidia-ml-py>=12.535.0" \
  "zstandard>=0.22.0"

echo "[launch_pub_v33_gdn] Installing Lean 4.36.0 + leanchecker into /var/tmp/lean436 ..."
python3 -B - << 'PY'
import os
import tarfile
import urllib.request
from pathlib import Path
import zstandard as zstd

url = "https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-linux.tar.zst"
dst_zst = Path("/var/tmp/lean-4.36.0-linux.tar.zst")
out_dir = Path("/var/tmp/lean436")

urllib.request.urlretrieve(url, dst_zst)
dctx = zstd.ZstdDecompressor()
with dst_zst.open("rb") as fh, dctx.stream_reader(fh) as reader:
    with tarfile.open(fileobj=reader, mode="r|") as tf:
        for member in tf:
            parts = Path(member.name).parts
            if len(parts) <= 1:
                continue
            rel = Path(*parts[1:])
            if rel.is_absolute() or ".." in rel.parts:
                continue
            target = out_dir / rel
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.issym():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(member.linkname, target)
            elif member.islnk():
                lnk_parts = Path(member.linkname).parts
                lnk_rel = Path(*lnk_parts[1:]) if len(lnk_parts) > 1 else Path(member.linkname)
                lnk_target = out_dir / lnk_rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                if lnk_target.exists():
                    os.link(lnk_target, target)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(member)
                if src_f is not None:
                    with target.open("wb") as wf:
                        while True:
                            chunk = src_f.read(1 << 20)
                            if not chunk:
                                break
                            wf.write(chunk)
                    os.chmod(target, member.mode & 0o777)

dst_zst.unlink(missing_ok=True)
print("[launch_pub_v33_gdn] Lean 4.36.0 extraction complete.", flush=True)
PY

export PATH="/var/tmp/lean436/bin:${PATH}"
/var/tmp/lean436/bin/lean --version
test -x /var/tmp/lean436/bin/leanchecker

echo "[launch_pub_v33_gdn] Staging scripts locally ..."
cp "${CORE_MOUNT}/siligoedel_v32b_core.py" /var/tmp/v33_gdn_src/
cp -r "${SGQ4_MOUNT}/sgq4" /var/tmp/v33_gdn_src/sgq4
cp "${SRC_MOUNT}/honex_24b_ctrl.py" /var/tmp/v33_gdn_src/
cp "${SRC_MOUNT}/quant_joint1b46_core.py" /var/tmp/v33_gdn_src/
cp "${SRC_MOUNT}/siligoedel_selective_gdn_loader.py" /var/tmp/v33_gdn_src/
cp "${SRC_MOUNT}/spherical_rescue_codec.py" /var/tmp/v33_gdn_src/
cp "${SRC_MOUNT}/run_siligoedel_v33_selective_gdn_h200.py" /var/tmp/v33_gdn_src/

cp "${PUB_MOUNT}/cold_verify_v33_gdn.py" /var/tmp/v33_gdn_pub/
cp "${PUB_MOUNT}/build_v33_gdn_model_card.py" /var/tmp/v33_gdn_pub/
cp "${PUB_MOUNT}/export_and_publish_v33_gdn_h200.py" /var/tmp/v33_gdn_pub/

echo "[launch_pub_v33_gdn] Running export + fail-closed cold-subprocess verify + HF publish ..."
python3 -B /var/tmp/v33_gdn_pub/export_and_publish_v33_gdn_h200.py \
  --src-dir /var/tmp/v33_gdn_src \
  --pub-dir /var/tmp/v33_gdn_pub \
  --sgq4-dir /var/tmp/v33_gdn_src/sgq4 \
  --test-eval-file "${DATA_MOUNT}/test_eval_80.jsonl" \
  --lora-sleep-file "${LORA_MOUNT}/lora_arm1_snrem_usws.safetensors" \
  --lean-bin /var/tmp/lean436/bin/lean \
  --leanchecker-bin /var/tmp/lean436/bin/leanchecker \
  --bucket-receipts-dir "${OUT_BUCKET_DIR}" \
  --verify-workers 16

echo "[launch_pub_v33_gdn] Done! Non-weight receipts mirrored in ${OUT_BUCKET_DIR}:"
ls -lh "${OUT_BUCKET_DIR}/"
