"""Audit the measured files at the individual Q4_K block and projection levels."""

import json
import math
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.bench_smollm import HF, check
from harness.bench_weighted import upstream_decode
from siliquant.gguf.calibrate import Calibration
from siliquant.gguf.convert import _sources
from siliquant.gguf.reader import read_gguf


def audit():
    config = json.loads((HF / "config.json").read_text())
    tensors = _sources(HF, Path("loss.json"))
    ids = json.loads(Path("calib.ids").read_text())
    capture = Calibration(config, tensors, ids)
    labels = ("rtn", "diagonal", "cholesky", "legacy", "no_refit", "text", "matched_imatrix")
    files = {k: read_gguf(k + ".gguf") for k in labels}
    total = dict.fromkeys(labels, 0.0)
    denominator = 0.0
    count = improved = 0
    for i in range(30):
        key = f"model.layers.{i}.mlp.down_proj.weight"
        name = f"blk.{i}.ffn_down.weight"
        h = np.asarray(capture.blocks(key))
        h += 0.15 * (math.fsum(h.diagonal(axis1=1, axis2=2).flat)/1536) * np.eye(256)

        def energies(values):
            e = values.reshape(576, 6, 256).transpose(1, 0, 2)
            return np.einsum("bij,bij->bi", e @ h, e)

        original = np.asarray(tensors[key].read(0, 576*1536), dtype=np.float64)
        denominator += float(energies(original).sum())
        costs = {}
        for label in labels:
            y = upstream_decode("Q4_K", files[label].read(name))
            costs[label] = energies(original - np.frombuffer(y, dtype=np.float32))
            total[label] += float(costs[label].sum())
        baseline = np.minimum(costs["diagonal"], costs["cholesky"])
        check(np.all(costs["no_refit"] <= baseline), f"feedback regression at {name}")
        check(np.all(costs["text"] <= costs["no_refit"]), f"refinement regression at {name}")
        count += baseline.size
        improved += int((costs["text"] < costs["no_refit"]).sum())

    del files, capture
    rtn = read_gguf("full_rtn.gguf")
    changed = {}
    for label in ("full_text", "full_random"):
        model = read_gguf(label + ".gguf")
        changed[label] = sum(rtn.read(key) != model.read(key) for key, t in rtn.tensors.items()
                             if t.kind in ("Q4_K", "Q4_0"))
        check(changed[label] == 210, f"unchanged projections in {label}")
    return dict(q4k_blocks=count, improved_by_refinement=improved, regressions=0,
                normalized_loss={k: v/denominator for k, v in total.items()}, changed_vs_rtn=changed)


if __name__ == "__main__":
    os.chdir(sys.argv[1])
    os.environ["GGML_BASE"] = str(Path("llama.cpp/libggml-base.so").resolve())
    print(json.dumps(audit(), allow_nan=False, indent=2))
