"""Look for the packed LUT bytes of the #219 tiles inside the compiled Core ML weight files.

Run after run_quant219_live_ane.py, while models/ still exists. Lowering A compiles the
whole 64 x 128 tile, so the packed bytes must appear as one run. Lowering B and C split
the 128 inputs into two 64 x 64 halves, so each half of every packed row is collected and
that run must appear. No device is used.
"""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["tile", "bits", "lowering", "packed_run_bytes", "blob_offset_0", "blob_offset_1"]


def main() -> int:
    vec = json.loads((ROOT / "data" / "ane_q15_16_and_lut_vectors.json").read_text(encoding="utf-8"))
    rows = []
    for i, tile in enumerate(vec["lut_benchmark_tiles"]):
        for bits in (4, 2):
            packed = base64.b64decode(tile[f"packed_lut{bits}"]["packed_u8_b64"])
            row_b = len(packed) // 64
            half = row_b // 2
            halves = [b"".join(packed[r * row_b + k * half : r * row_b + (k + 1) * half] for r in range(64)) for k in (0, 1)]
            jobs = [(f"tile_{tile['name']}_lut{bits}_{v}", f"lowering{v}", halves) for v in "BC"]
            if i == 0 and bits == 4:
                jobs = [(n, n, [packed]) for n in ("loweringA_input_axis_64x2_trap", "loweringA_coreml_tile_1x2_trap")] + jobs
            for model, lowering, runs in jobs:
                blob = (ROOT / "models" / f"{model}.mlmodelc" / "weights" / "weight.bin").read_bytes()
                at = [blob.find(r) for r in runs]
                rows.append(dict(zip(FIELDS, [tile["name"], bits, lowering, len(runs[0]), at[0], at[1] if len(at) > 1 else ""])))
    with (ROOT / "data" / "packed_lut_weight_blobs.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    missing = sum(1 for r in rows if -1 in (r["blob_offset_0"], r["blob_offset_1"]))
    print(f"compiled models: {len(rows)}, packed bytes missing: {missing}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
