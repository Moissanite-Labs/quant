"""Find the pinned Dory-2.0-4B snapshot in the local Hugging Face cache."""

from __future__ import annotations

import os
from pathlib import Path

REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
REVISION = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"


def find_dory_snapshot() -> Path:
    hf_home = os.environ.get("HF_HOME")
    hub = (Path(hf_home) / "hub") if hf_home else (Path.home() / ".cache" / "huggingface" / "hub")
    snap = hub / ("models--" + REPO.replace("/", "--")) / "snapshots" / REVISION
    if not snap.is_dir():
        raise FileNotFoundError(f"missing pinned snapshot: hf download {REPO} --revision {REVISION}")
    return snap
