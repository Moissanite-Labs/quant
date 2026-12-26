"""Causal induction and prefix selection. No GPU dependencies."""
from collections import Counter


def pointer(context, k):
    # Half-shift pairs (previous, current), breaking ties by longest suffix,
    # then most recent position. Single-token fallback when a pair misses.
    seq = list(context[-128:])
    if k < 0 or (k and not seq):
        raise ValueError('invalid draft width or empty context')
    result = []
    hit = False
    for _ in range(k):
        width, best = 0, None
        for j in range(1, len(seq)):
            i = 0
            while i < j and seq[j-1-i] == seq[-1-i]:
                i += 1
            if i >= width and i:
                width, best = i, seq[j]
        if best is None:
            best = Counter(seq).most_common(1)[0][0]
        if not result:
            hit = width >= 2
        seq.append(best)
        result.append(best)
    return result, hit


def accept(proposals, predictions, remaining):
    if len(predictions) != len(proposals)+1 or remaining < 1:
        raise ValueError('invalid verify width')
    hits = 0
    for draft, correct in zip(proposals, predictions):
        if draft != correct or hits == remaining:
            break
        hits += 1
    return predictions[:min(hits+1,remaining)], hits
