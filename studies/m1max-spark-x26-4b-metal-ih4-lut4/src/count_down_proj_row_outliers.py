#!/usr/bin/env python3
"""Count, for each row of Spark L35 mlp.down_proj, how many weights exceed 5x that row's RMS (CPU only).

Reads one BF16 tensor from the pinned Hugging Face snapshot and writes a histogram, never weights.
Usage: python3 src/count_down_proj_row_outliers.py data/spark_l35_down_proj_row_outliers.csv
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

from safetensors import safe_open

REV = "12ccdad6047e5a42fc84915b73ec854b50b6cba5"
KEY = "model.layers.35.mlp.down_proj.weight"


def main() -> int:
    snap = Path.home() / ".cache/huggingface/hub/models--XHToken--Spark-X2.6-4B/snapshots" / REV
    shard = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"][KEY]
    with safe_open(str(snap / shard), framework="pt", device="cpu") as f:
        w = f.get_tensor(KEY).double()
    row_rms = w.pow(2).mean(dim=1, keepdim=True).sqrt()
    hist = collections.Counter((w.abs() > 5.0 * row_rms).sum(dim=1).tolist())
    lines = ["weights_over_5x_row_rms,rows"] + [f"{k},{hist[k]}" for k in sorted(hist)]
    Path(sys.argv[1]).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
