#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run exact Stage-1A k=1..8 Lyapunov & clamped_k4 extrapolation probe on Stage-1B."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dory2_lyapunov_k1_to_k8 as lyap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lyap.run_live_gpu(args.out, args.ckpt_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
