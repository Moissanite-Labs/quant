#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_ENABLE_HF_TRANSFER=0

echo "[launch_tubeguard_e2e] Installing lightweight runtime deps ..."
python3 -m pip install -q --no-cache-dir \
  "Brotli>=1.1.0" \
  "safetensors>=0.4.5" \
  "tokenizers>=0.20.0" \
  "huggingface_hub>=0.26.0" \
  "pyarrow>=17.0.0" \
  "nvidia-ml-py>=12.535.0" \
  "zstandard>=0.22.0" \
  "scipy>=1.11.0"

echo "[launch_tubeguard_e2e] Installing Lean 4.36.0 + leanchecker into /tmp/lean436 ..."
mkdir -p /tmp/lean436 /tmp/tg_src /tmp/tubeguard_e2e_out /mnt/tubeguard_e2e_lean4/receipts

python3 -B - << 'PY'
import io
import os
import tarfile
import urllib.request
from pathlib import Path
import zstandard as zstd

url = "https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-linux.tar.zst"
dst_zst = Path("/tmp/lean-4.36.0-linux.tar.zst")
out_dir = Path("/tmp/lean436")

print(f"[launch_tubeguard_e2e] Downloading {url} ...", flush=True)
urllib.request.urlretrieve(url, dst_zst)
print(f"[launch_tubeguard_e2e] Downloaded {dst_zst.stat().st_size / (1024*1024):.1f} MiB; extracting ...", flush=True)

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
print("[launch_tubeguard_e2e] Lean 4.36.0 extraction complete.", flush=True)
PY

export PATH="/tmp/lean436/bin:${PATH}"
/tmp/lean436/bin/lean --version
test -x /tmp/lean436/bin/leanchecker
echo "[launch_tubeguard_e2e] lean + leanchecker verified on PATH."

echo "[launch_tubeguard_e2e] Copying scripts locally to /tmp/tg_src ..."
cp /mnt/siligoedel_v32_sleep/siligoedel_v32b_core.py /tmp/tg_src/
cp -r /mnt/tubeguard_e2e_lean4/sgq4 /tmp/tg_src/sgq4
cp /mnt/tubeguard_e2e_lean4/run_tubeguard_e2e_lean4.py /tmp/tg_src/

echo "[launch_tubeguard_e2e] Running fast CPU + Lean 4.36.0 self-test ..."
python3 -B /tmp/tg_src/run_tubeguard_e2e_lean4.py \
  --cpu-selftest \
  --core-dir /tmp/tg_src \
  --sgq4-dir /tmp/tg_src/sgq4 \
  --lean-bin /tmp/lean436/bin/lean \
  --leanchecker-bin /tmp/lean436/bin/leanchecker

echo "[launch_tubeguard_e2e] Launching full GPU TubeGuard E2E Lean 4.36.0 + H6 experiment ..."
python3 -B /tmp/tg_src/run_tubeguard_e2e_lean4.py \
  --core-dir /tmp/tg_src \
  --sgq4-dir /tmp/tg_src/sgq4 \
  --test-eval-file /mnt/siligoedel_v32_data/data_pkg/test_eval_80.jsonl \
  --cal-train-file /mnt/siligoedel_v32_data/data_pkg/cal_train_128.jsonl \
  --arm1-usws-lora-file /mnt/siligoedel_v32_sleep/receipts/lora_arm1_snrem_usws.safetensors \
  --v33-lean-report-file /mnt/siligoedel_v32_sleep/receipts/lean_eval_80_report.json \
  --reuse-stage0-receipt /mnt/tubeguard_e2e_lean4/receipts/stage0_dev_calibration_receipt.json \
  --lean-bin /tmp/lean436/bin/lean \
  --leanchecker-bin /tmp/lean436/bin/leanchecker \
  --out-dir /tmp/tubeguard_e2e_out \
  --bucket-dir /mnt/tubeguard_e2e_lean4/receipts \
  --device cuda \
  --dev-size 16 \
  --dev-bs 16 \
  --eval-bs-single 27 \
  --eval-bs-dual 20 \
  --stage2-eval-size 40 \
  --max-new-tokens 384 \
  --max-k-eval 4 \
  --verify-workers 8 \
  --base-seed 20261214 \
  --target-q10 0.092 \
  --target-q5 0.046 \
  --soft-stage2-cutoff-minutes 62.0

echo "[launch_tubeguard_e2e] Done! Final receipts in /mnt/tubeguard_e2e_lean4/receipts:"
ls -lh /mnt/tubeguard_e2e_lean4/receipts/
