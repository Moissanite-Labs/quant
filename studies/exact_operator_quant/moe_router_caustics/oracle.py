"""Closed forms and a whole-batch search independent of the dynamic program."""

import hashlib
import json
import sys
from fractions import Fraction as F
from pathlib import Path


def geometry():
    # Row sensitivities on (2,-1) are 2, 1 and 3/2.
    boundary = min(3 / F(7, 2), 1 / F(5, 2))
    # At a common leading score 3+3t the common output cancels.
    jumps = []
    for n in range(9):
        t = F(1, 2**n)
        jumps.append(25*((2+t)/(6+4*t))**2)
    return dict(radius=boundary, tie_kept=[True, False], fixed="inf",
                jump_squared=F(25, 9), approaches=jumps)


def budgets():
    # Each entry is [stored winner, squared distance to the unrounded output].
    router = [[1, F(0)], [0, F(8)], [0, F(8)]]
    split = [[i, v*2100**2] for i, v in router]
    aligned = [[1, F(701**2)], [0, F(701-600)**2], [0, F(701-700)**2]]
    gap = 701**2 - 101**2
    return dict(minimal=[[1, F(0)], [0, F(4)], [0, F(4)]],
                wide=[[1, F(0)], [0, F(20)]],
                stable=[[0, F(2, 7)**2], [0, F(1, 21)**2], [0, F(0)]],
                stable_radius=F(2), strict_reversal=router[:2],
                split=split, aligned=aligned, crossover=F(gap, gap+8*2100**2),
                radii=[F(m, 20) for m in (127, 7, 1)], packed_bytes=[2, 3, 6, 5])


def cascades():
    eps = F(1, 1024)
    return dict(
        tiny=[[[0], []], [[0], [1]], [[1], [0]], [45, 36, eps]],
        chain=[[[0], [], [2]], [[0], [2], [1]], [[1], [0], [2]], [30, 93, 1]],
        pairs=[[[0, 1], [0, 1], [2]], [[0, 1], [0, 1], [2]],
               [[1, 2], [0, 1], [0, 2]], [90, 90, 1]])


def exhaustive(k, cap):
    # A nine-bit word is an entire assignment. Row masks never repeat an expert.
    rows = (7, 56, 448)
    cols = (73, 146, 292)
    valid = [a for a in range(512) if all((a & r).bit_count() <= k for r in rows)
             and all((a & c).bit_count() <= cap for c in cols)]
    value = [sum((a & r).bit_count()*w for r, w in zip(rows, (1, 3, 9), strict=True))
             for a in range(512)]
    loss = missing = 0
    digest = hashlib.sha256()
    for rewards in range(512):
        score, used = max((value[a & rewards], a.bit_count()) for a in valid)
        ideal = sum(min(k, (r & rewards).bit_count())*w
                    for r, w in zip(rows, (1, 3, 9), strict=True))
        loss += ideal-score
        digest.update(bytes((score, used)))
        missing += 3*k - used
    return [loss, missing, digest.hexdigest()]


def expected():
    return dict(geometry=geometry(), allocations=budgets(), cascades=cascades(),
                grid=[exhaustive(k, c) for k, c in ((1, 1), (2, 2), (2, 1))])


if __name__ == "__main__":
    wire = json.dumps(expected(), sort_keys=True, default=str, indent=2) + "\n"
    if sys.argv[1:] == ["--emit"]:
        sys.stdout.write(wire)
    elif sys.argv[1:] or Path(__file__).with_name("certificate.json").read_bytes() != wire.encode():
        raise RuntimeError("closed forms or exhaustive search")
    else:
        print("PASS closed forms and 1536 exhaustive assignment optima")
