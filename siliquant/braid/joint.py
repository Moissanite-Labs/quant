"""Matched-byte joint replay. Keep reference activations, stream trial layers."""

import math
import resource
import time

import numpy as np

from . import kv
from .compact import Compact
from .model import BLOCK, Checkpoint, calibrate, forward
from .q3 import Q3


def peak_kib():
    kib = max(resource.getrusage(who).ru_maxrss for who in
              (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    if kib >= 1.3 * 2**20:
        raise MemoryError(f"RSS {kib} KiB exceeds the Linux benchmark budget")
    return kib


def log_probs(logits):
    x = logits.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
    return x


def score(hidden, embedding, targets, reference, *, baseline=False, chunk=64):
    """Save only FP32 reference logits. Normalize and score all vocabulary entries in FP64."""
    loss = kl = hits = 0
    x = hidden.reshape(-1, hidden.shape[-1])
    ids = targets.ravel()
    if len(ids) != len(x) or reference.shape != (len(ids), len(embedding)):
        raise ValueError("logits and prediction counts disagree")
    for start in range(0, len(ids), chunk):
        part = slice(start, start + chunk)
        logits = x[part] @ embedding.T
        q = log_probs(logits)
        if baseline:
            reference[part] = logits
            p = q
        else:
            p = log_probs(reference[part])
            kl += float(np.sum(np.exp(p) * (p - q)))
        loss -= float(q[np.arange(len(q)), ids[part]].sum())
        hits += int(np.sum(p.argmax(axis=1) == q.argmax(axis=1)))
    return dict(ppl=math.exp(loss / len(ids)), kl=kl / len(ids), top1=100*hits/len(ids))


def interference(joint, weights, cache):
    """The all-FP32 control has no defined ratio."""
    denom = weights + cache
    return joint / denom if denom else None


def comparisons(rows):
    """List every qualifying cell, without trading PPL against KL or pooling biases."""
    cells = {(r["weights"], r["bias"], r["cache"]): r for r in rows}
    if len(cells) != len(rows):
        raise ValueError("duplicate factorial cell")

    def beats(a, b):
        return (a["bpw"] == b["bpw"] and a["bpe"] == b["bpe"] <= 2.3671875
                and a["ppl"] < b["ppl"] and a["kl"] < b["kl"])

    result = dict(joint_wins=[], thorp_wins=[], destructive=[])
    for (weights, bias, method), row in cells.items():
        label = f"{weights}/{bias}/{method}"
        if row["eta"] is not None and row["eta"] > 1.25:
            result["destructive"].append(label)
        if weights in ("pc0", "pc1") and method not in ("fp", "kivi"):
            if beats(row, cells["rtn", "fp", "kivi"]):
                result["joint_wins"].append(label)
        if method.startswith(("thorp", "balanced")):
            if all(beats(row, cells[weights, bias, c]) for c in ("centered_kivi", "hadamard")):
                result["thorp_wins"].append(label)
    return result


def drift(means, base):
    norm = np.linalg.norm(base, axis=-1)
    if (norm == 0).any():
        raise ValueError("undefined relative drift for a zero bias")
    return np.linalg.norm(means - base, axis=-1) / norm


def replay(model, tokens, codec, method, means, scales, reference):
    l2, noise = [], []

    def seal(i, k, v, phase):
        packed = codec.pack(k, v, phase, means[i], scales[i], method)
        kh, vh = codec.unpack(packed, phase)
        # Report the actual per-head error, independent of downstream attention.
        rms = np.sqrt(np.mean((kh - k)**2, axis=(0, 2, 3), dtype=np.float64))
        noise.append(rms.tolist())
        return kh, vh

    def observe(i, y):
        if i == len(reference):
            reference.append(y)
            l2.append(0.)
        else:
            target = reference[i]
            diff = y.astype(np.float64) - target
            l2.append(float(np.linalg.norm(diff) / np.linalg.norm(target.astype(np.float64))))

    hidden = forward(model, tokens, cache=None if method == "fp" else seal, observe=observe)
    return hidden, dict(l2=sum(l2) / len(l2), layers=l2, key_noise=noise)


def evaluate(work, paths, calibration, sequences, bpw, *, white_dir=None):
    """Run all cache policies on every weight file, then change only PC key centers."""
    start = time.perf_counter()
    codec = kv.Codec(work)
    tokens, targets = sequences[:, :-1], sequences[:, 1:]
    reference, rows, stats, cache_kl = [], [], {}, {}
    ref_logits = np.empty((targets.size, 49152), np.float32)
    for name in sorted(paths, key=lambda k: k != "fp"):
        model = Compact(paths[name], Q3(work)) if name == "compact" else Checkpoint(paths[name])
        means, scales = calibrate(model, calibration, verify=name != "fp",
                                  white_dir=white_dir if name == "fp" else None)
        if name == "fp":
            fp_means = means
        stats[name] = dict(rms=scales.tolist(), drift=drift(means, fp_means).tolist())
        trials = [(m, "fp") for m in ("fp", *kv.METHODS)]
        if name in ("pc0", "pc1"):
            trials.extend((m, "own") for m in kv.METHODS if m != "kivi")
        for method, center in trials:
            bias = fp_means if center == "fp" else means
            hidden, row = replay(model, tokens, codec, method, bias, scales, reference)
            if method == "fp":
                first = hidden[:, :BLOCK].copy()
            elif not np.array_equal(first, hidden[:, :BLOCK]):
                raise ArithmeticError("sealed data entered the first active block")
            row.update(score(hidden, model.embedding, targets, ref_logits,
                             baseline=name == method == "fp"))
            if method == "fp":
                weight_kl = row["kl"]
            if name == "fp":
                cache_kl[method] = row["kl"]
            row.update(weights=name, cache=method, bias=center, bpw=bpw[name],
                       bpe=32 if method == "fp" else kv.BPE,
                       eta=interference(row["kl"], weight_kl, cache_kl[method]))
            rows.append(row)
            print(name, method, center, f'PPL {row["ppl"]:.6f} KL {row["kl"]:.8f}',
                  f'{peak_kib()} KiB {time.perf_counter()-start:.1f}s', flush=True)
        del model
    return dict(predictions=targets.size, calibration=stats, rows=rows, comparisons=comparisons(rows),
                transforms=codec.benchmark(), peak_kib=peak_kib())
