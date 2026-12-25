# SPDX-License-Identifier: Apache-2.0
"""Deterministic arithmetic model, not a benchmark. GB/s decimal, memory GiB binary."""

from fractions import Fraction as Q

D, V, R = 3072, 131072, 1024
W = D * V
E = 2 * D * R + 4 * R * R + 2 * R * 2048 + R * D
P = 4 * 3 * D * 512
B = 212259840 + P
BW = 370_000_000  # B/ms


def w8(p):
    if p % 128:
        raise ValueError("unaligned")
    return p + p // 64


def latency():
    # Use supplied head times. Charge cold weight traffic and EAGLE KV transfers.
    print("LM params, bytes, floor", W, w8(W), float(Q(w8(W), BW)))
    print("EAGLE params, bytes", E, w8(E))
    print("MTP params, bytes", P, w8(P))
    for j in range(1, 6):
        print(
            "AR step",
            j,
            2 * (E + W) + 4 * R * j,
            w8(E + W) + 4 * R * j,
            float(Q(1105, 1000) + Q(w8(E) + 4 * R * j, BW)),
        )
    for length in (3, 4, 5):
        tri = length * (length + 1) // 2
        serial = Q(1105, 1000) * length + Q(length * w8(E) + 4 * R * tri, BW)
        parallel = Q(1415, 1000) + Q(w8(P), BW)
        verify = Q(2488, 100) if length == 3 else Q(29)
        variants = {"EAGLE": serial}
        if length < 5:
            variants.update(MTP=parallel, planning=Q(16, 10))
        for name, draft in variants.items():
            cycle = verify + Q(143, 100) + draft
            print(
                name,
                length,
                f"{float(draft):.9f}",
                f"{float(cycle):.9f}",
                *[
                    f"{float(500 * n / cycle):.3f}" if n <= 2 * (length + 1) else "-"
                    for n in range(6, 10)
                ],
            )
        if length < 5:
            print(
                "acceptance ratio",
                float(
                    (verify + Q(143, 100) + parallel) / (verify + Q(143, 100) + serial)
                ),
            )
    print("MTP4 linear FLOPs, bytes", 2 * (P + 4 * W), w8(P + W))


def memory():
    resident = {
        "base": 8232405632 + 8832,
        "draft": 2 * P,
        "bf16 gradients": 2 * B,
        "masters": 4 * B,
        "master gradients": 4 * B,
        "moments": 8 * B,
    }
    resident["total"] = sum(resident.values())
    # Named slabs, not assumed simultaneous. Count padded 8192 capacity for each.
    kv = 4 * 8192 * 1024
    state = 96 * 64 * 32 * 4 + 11264 * 3 * 2
    slabs = {
        "per KV": 15 * kv,
        "last KV": 6 * kv,
        "GDP+conv": 56 * state,
        "eval per B2": 2 * (15 * kv + 56 * state),
        "hidden": 8192 * D * 2,
        "mixed": 8192 * 11264 * 2,
        "virtual output": 3 * 8192 * D * 2,
        "virtual decay": 3 * 8192 * 96 * 4,
        "MLP": 8192 * 12288 * 2,
        "short one residual per layer": (124 + 52) * 127 * D * 2,
        "short FP32 logits": (2 * 127 + 4 * 123 + 2) * V * 4,
    }
    for name, value in {**resident, **slabs}.items():
        print(name, value, f"{value / 2**30:.8f}")


if __name__ == "__main__":
    latency()
    memory()
