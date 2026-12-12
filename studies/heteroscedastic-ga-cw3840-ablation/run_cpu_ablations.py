#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Master deterministic CPU ablation driver for the three study components.

Strictly CPU-only (zero LLM weights loaded, peak RSS < 1.5 GiB). Runs:
  1. Heteroscedastic [H_8, D] != 0 commutator fix ablation on group_ball_round.
  2. Top-<=2% Gather-and-Aggregate (G&A) head protection + 0-bpw linear-RoPE k_bias KV ablation.
  3. CW(3840, 100) global rational orthogonal transform vs block-local I_15 (x) H_256 regime map.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from commutator_core import run_h8d_commutator_ablation
from cw3840_transform import run_cw3840_regime_ablation
from ga_budget_allocator import run_synthetic_ga_ablation


def _peak_rss_mib() -> float:
    """True per-process peak RSS in MiB (prefers Linux /proc/self/status VmHWM over inherited ru_maxrss)."""
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return float(int(parts[1])) / 1024.0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def run_all(seed: int = 20261208) -> dict[str, Any]:
    part1 = run_h8d_commutator_ablation(seed=seed)
    part2 = run_synthetic_ga_ablation(seed=seed)
    part3 = run_cw3840_regime_ablation(seed=seed)
    payload = {
        "schema": "siliquant.commutator_ga_cw3840_cpu_ablations.v1",
        "execution_scope": "CPU_SYNTHETIC_AND_EXACT_Q_ZERO_LLM_WEIGHTS",
        "seed": seed,
        "part1_commutator_h8d_ablation": part1,
        "part2_ga_2pct_kbias_ablation": part2,
        "part3_cw3840_vs_h256_regime_ablation": part3,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic CPU regime ablations.")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "ablation_results.json",
        help="Destination JSON path (use '-' for stdout only).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify regenerated payload matches existing --out file byte-for-byte.",
    )
    args = parser.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = run_all(seed=args.seed)
    rss_mib = _peak_rss_mib()
    if rss_mib >= 1536.0:
        raise RuntimeError(f"Host RAM guard exceeded: peak RSS {rss_mib:.1f} MiB >= 1536 MiB")

    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.check:
        if not args.out.is_file():
            raise RuntimeError(f"Missing expected ablation file: {args.out}")
        existing = args.out.read_text(encoding="utf-8")
        if existing != rendered:
            raise RuntimeError(f"Ablation output drift detected relative to {args.out}")
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "payload_sha256": result["payload_sha256"],
                    "peak_rss_mib": round(rss_mib, 2),
                },
                sort_keys=True,
            )
        )
        return 0

    if str(args.out) == "-":
        sys.stdout.write(rendered)
    else:
        args.out.write_text(rendered, encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "WROTE",
                    "out": str(args.out.name),
                    "payload_sha256": result["payload_sha256"],
                    "peak_rss_mib": round(rss_mib, 2),
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
