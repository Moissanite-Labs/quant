"""Check conditioning and factorization on real first-layer down-projection inputs."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from siliquant.codecs._validation import SiliquantError
from siliquant.gguf.calibrate import Calibration, gram_blocks
from siliquant.gguf.convert import _sources
from siliquant.gguf.hf_export import prepare
from siliquant.gguf.q4k import Q4K
from siliquant.gguf.reader import read_gguf


def conditioning(work):
    root = work / "smollm2-135m"
    tensors = _sources(root, work / "ridge.json")
    config = json.loads((root / "config.json").read_text())
    ids = json.loads((work / "calib.ids").read_text())
    key = "model.layers.0.mlp.down_proj.weight"
    width = tensors[key].shape[1]
    capture = Calibration(config, tensors, ids)
    x = capture.inputs(key)
    rows = []
    for count in (128, 512):
        blocks = gram_blocks(x[:count * width], width)
        eig = np.linalg.eigvalsh(np.asarray(blocks))
        rank = np.linalg.matrix_rank(np.asarray(blocks), hermitian=True)
        for ridge in (0.0, 0.05, 0.15):
            shifted = eig + ridge * eig.mean()
            cond = shifted[:, -1] / shifted[:, 0]
            try:
                Q4K(width, hessian=blocks, ridge=ridge)
                status = "ok"
            except SiliquantError as exc:
                if exc.code != "Q4K_SPD":
                    raise
                status = exc.code
            rows.append(dict(tokens=count, ridge=ridge, raw_block_ranks=rank.tolist(), factor=status,
                             max_block_condition=float(cond.max()) if status == "ok" else None))
    del x
    # Compare every captured projection against a separate implementation of
    # the same forward pass. Stock imatrix stores sums, not means.
    imatrix = read_gguf(work / "imatrix.gguf")
    errors = []
    _, names, _ = prepare(root, tensors)
    for key, name in names.items():
        if not key.endswith("_proj.weight"):
            continue
        n, = np.frombuffer(imatrix.read(name + ".counts"), "<f4")
        if n != len(ids):
            raise RuntimeError("imatrix calibration length differs")
        ref = np.frombuffer(imatrix.read(name + ".in_sum2"), "<f4").astype(float)
        data = np.asarray(capture.inputs(key)).reshape(len(ids), -1)
        measured = np.einsum("ij,ij->j", data, data, dtype=float)
        errors.append(float(np.linalg.norm(measured - ref) / np.linalg.norm(ref)))
    if len(errors) != 210 or max(errors) > 1e-3:
        raise RuntimeError(f"imatrix disagreement across {len(errors)} projections, max {max(errors)}")
    return dict(ridge=rows, imatrix_projections=len(errors), max_relative_l2=max(errors))


if __name__ == "__main__":
    print(json.dumps(conditioning(Path(sys.argv[1])), allow_nan=False, indent=2))
