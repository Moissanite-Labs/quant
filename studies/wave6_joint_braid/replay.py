"""Run the offline, CPU-only joint ablation on pinned SmolLM2 and WikiText-2."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import model
import weights
from codec import Codec, METHODS, PEELS, budget


def peak():
    kib = max(resource.getrusage(who).ru_maxrss for who in
              (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    if kib >= 900 * 1024:
        raise MemoryError(f"peak RSS reached {kib} KiB")
    return kib


def plan():
    """A switches RTN/frozen to PC/own, B switches Hadamard to GT plus a shell."""
    for w in ("fp", "rtn", "pc"):
        yield w, "fp", "none", "none"
        centre = "own" if w == "pc" else "fp"
        for method in ("kivi", "had", "thorp", "d4", "cube", "six"):
            if w == "fp" or method == "kivi":
                peels = PEELS[:1]
            elif w == "rtn":
                peels = PEELS[:3]
            else:
                peels = PEELS
            for peel in peels:
                yield w, method, peel, centre
        if w == "pc":
            for method in METHODS:
                for bias in ("fp", "shuffle", "zero"):
                    yield w, method, "none", bias


def confirmation():
    """Independent longer prompt, including the frozen and zero-bias KIVI controls."""
    yield "fp", "fp", "none", "none"
    yield "pc", "fp", "none", "none"
    for bias in ("own", "fp", "zero"):
        yield "pc", "kivi", "none", bias
    for method, peels in (("had", ("none", "pre")), ("thorp", ("none", "post")),
                          ("d4", ("none", "pre", "post"))):
        for peel in peels:
            yield "pc", method, peel, "own"


def log_probs(x):
    y = x.astype(np.float64)
    y -= y.max(axis=1, keepdims=True)
    y -= np.log(np.exp(y).sum(axis=1, keepdims=True))
    return y


def metrics(hidden, embedding, targets, reference, teacher):
    """Full vocabulary, chunked log-softmax. Keep only the teacher's FP32 logits."""
    parts = []
    for x, ids, ref in zip(hidden, targets, reference, strict=True):
        loss = kl = hits = 0
        for start in range(0, len(x), 24):
            sl = slice(start, start + 24)
            logits = x[sl] @ embedding.T
            q = log_probs(logits)
            if teacher:
                ref[sl] = logits
                p = q
            else:
                p = log_probs(ref[sl])
                kl += float(np.sum(np.exp(p) * (p - q)))
            loss -= float(q[np.arange(len(q)), ids[sl]].sum())
            hits += int(np.sum(p.argmax(axis=1) == q.argmax(axis=1)))
        parts.append([loss / len(ids), kl / len(ids), 100 * hits / len(ids)])
    nll, kl, top = np.mean(parts, axis=0).tolist()
    return dict(ppl=math.exp(nll), kl=kl, top1=top, by_prompt_nll_kl_top1=parts)


def run_cell(codec, network, tokens, targets, bias, cell, ref, first):
    w, method, peel, centre = cell
    stats = {}
    errors = np.zeros(4, dtype=np.float64)
    total = 0

    def seal(layer, k, v, phase, q):
        nonlocal total
        wire = codec.pack(k, v, phase, bias[layer], method, peel)
        total += wire.nbytes
        kh, vh = codec.unpack(wire, phase)
        if layer == 14:
            stats.update(codec.benchmark(wire, phase, k, q[0, :, -1]))
        for i, (x, y) in enumerate(((k, kh), (v, vh))):
            errors[2*i] += np.sum((x-y)**2, dtype=np.float64)
            errors[2*i+1] += np.sum(x*x, dtype=np.float64)
        return kh, vh

    hidden = model.forward(network, tokens, cache=None if method == "fp" else seal)
    if first is not None and not np.array_equal(first, hidden[:, :model.BLOCK]):
        raise ArithmeticError("sealed data entered first causal tile")
    rate = 32
    if method != "fp":
        rate = budget(method, peel, tokens.shape[1]-model.BLOCK)
        count = model.LAYERS * len(tokens) * (tokens.shape[1]-model.BLOCK) * 384
        if rate * count != 8 * total:
            raise ArithmeticError("incorrect aggregate cache charge")
        stats.update(k_nmse=errors[0]/errors[1], v_nmse=errors[2]/errors[3], kv_bytes=total)
    row = dict(weights=w, method=method, peel=peel, bias=centre,
               bpw=str(32 if w == "fp" else network.bpw), bpe=str(rate), **stats)
    row.update(metrics(hidden[:, -targets.shape[1]:], network.embedding, targets,
                       ref, w == method == "fp"))
    return row, hidden[:, :model.BLOCK].copy()


def evaluate(snapshot, wiki, paths, output, *, long_context=False):
    start = time.monotonic()
    cal, sequences = model.inputs(snapshot, wiki, long_context=long_context)
    tokens, targets = sequences[:, :-1], sequences[:, -504:]
    schedule = tuple(confirmation() if long_context else plan())
    result = dict(model="HuggingFaceTB/SmolLM2-135M", snapshot_sha256=model.SNAPSHOT,
                  wiki_sha256=model.WIKI, calibration_tokens=cal.size, predictions=targets.size,
                  contexts=list(tokens.shape), tile=model.BLOCK, parameters=weights.PARAMETERS,
                  weight_bytes=weights.NBYTES,
                  tokens_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in (cal, sequences)],
                  packed_sha256={k: model.digest(v) for k, v in paths.items()}, rows=[])
    codec = Codec()
    reference = np.empty((*targets.shape, 49152), np.float32)
    for w in ("fp", "rtn", "pc"):
        if not any(cell[0] == w for cell in schedule):
            continue
        network = model.Checkpoint(snapshot) if w == "fp" else weights.Packed(paths[w])
        if w == "fp":
            fp = model.calibrate(network, cal)
        own = model.calibrate(network, cal) if w == "pc" else fp
        shuffled = np.random.default_rng(71).permuted(own, axis=-1)
        biases = dict(fp=fp, own=own, shuffle=shuffled, zero=np.zeros_like(fp), none=None)
        first = None
        for cell in schedule:
            if cell[0] != w:
                continue
            row, prefix = run_cell(codec, network, tokens, targets, biases[cell[-1]],
                                   cell, reference, first)
            if first is None:
                first = prefix
            result["rows"].append(row)
            result["peak_kib"] = peak()
            print(*cell, f'{row["ppl"]:.5f} {row["kl"]:.6f} {row["top1"]:.2f}%',
                  f'{peak()} KiB {time.monotonic()-start:.1f}s', flush=True)
        del network
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--wiki", type=Path, default=model.DEFAULT_WIKI)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--confirm", type=Path, help="also run the longer prompt and write its JSON")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        paths = {w: Path(work) / w for w in ("rtn", "pc")}
        cal, _ = model.inputs(args.snapshot, args.wiki)
        teacher = model.Checkpoint(args.snapshot)
        for w, path in paths.items():
            weights.build(teacher, cal, model.forward, path, pc=w == "pc")
            print(w, path.stat().st_size, "bytes", peak(), "KiB", flush=True)
        del teacher
        evaluate(args.snapshot, args.wiki, paths, args.output)
        if args.confirm:
            evaluate(args.snapshot, args.wiki, paths, args.confirm, long_context=True)


if __name__ == "__main__":
    main()
