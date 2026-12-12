#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the heteroscedastic [H_8, D] != 0 order fix in group_ball_round (run.py)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent


def _load_run_module():
    spec = importlib.util.spec_from_file_location("gemma_ball_run_mod", HERE / "run.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load experiments/model-output-gemma-ball-2026-11-23/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load_run_module()


def _legacy_buggy_hadamard_round(W, lattice, n, block_bits, scale_bits, colscale):
    """Pre-fix non-commuting order: ((W @ H8) * D) -> quantize -> / D -> @ H8."""
    W64 = np.asarray(W, dtype=np.float64)
    rows, cols = W64.shape
    W_in = (W64.reshape(-1, 8) @ R.H8).reshape(rows, cols)
    Y_rot, bits, shrunk = R._group_ball_core(W_in, lattice, n, block_bits, scale_bits, colscale=colscale)
    Y64 = (Y_rot.reshape(-1, 8) @ R.H8).reshape(rows, cols)
    return R.finish(W, Y64, bits, shrunk)


def _weighted_rel_err(W, Wh, cs):
    W64 = np.asarray(W, dtype=np.float64)
    Wh64 = np.asarray(Wh, dtype=np.float64)
    d = np.asarray(cs, dtype=np.float64)[None, :]
    return float(np.sum(((W64 - Wh64) * d) ** 2) / np.sum((W64 * d) ** 2))


class TestHadamardColscaleCommutatorFix(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261208)
        self.W = (rng.standard_normal((32, 128)) * 0.05).astype(np.float32)

    def test_isotropic_colscale_commutes_with_h8(self):
        cs = np.full(128, 3.25, dtype=np.float64)
        Wh_fixed, info_fixed = R.group_ball_round(self.W, "E8", 128, 560, 16, colscale=cs, hadamard=True)
        Wh_legacy, info_legacy = _legacy_buggy_hadamard_round(self.W, "E8", 128, 560, 16, cs)
        np.testing.assert_allclose(Wh_fixed.astype(np.float64), Wh_legacy.astype(np.float64), atol=1e-3, rtol=1e-3)
        self.assertAlmostEqual(info_fixed["bits"], info_legacy["bits"], places=12)

    def test_heteroscedastic_colscale_beats_legacy_order_on_weighted_objective(self):
        # D = diag(8, 1, 1, 1, 1, 1, 1, 1) tiled across 16 blocks: [H_8, D] != 0
        cs = np.tile(np.array([8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64), 16)
        Wh_fixed, info_fixed = R.group_ball_round(self.W, "E8", 128, 560, 16, colscale=cs, hadamard=True)
        Wh_legacy, info_legacy = _legacy_buggy_hadamard_round(self.W, "E8", 128, 560, 16, cs)
        err_fixed = _weighted_rel_err(self.W, Wh_fixed, cs)
        err_legacy = _weighted_rel_err(self.W, Wh_legacy, cs)
        # Fixed order preserves ||(W - Wh) D H_8||_F^2 = ||(W - Wh) D||_F^2; must beat legacy by > 2x
        self.assertLess(err_fixed, err_legacy * 0.5)
        self.assertAlmostEqual(info_fixed["bits"], info_legacy["bits"], places=12)

    def test_zero_8block_exact_preservation_under_weighted_hadamard(self):
        W = self.W.copy()
        W[0, 0:8] = 0.0
        W[5, 64:72] = 0.0
        cs = np.linspace(0.25, 4.0, 128, dtype=np.float64)
        Wh, _ = R.group_ball_round(W, "E8", 128, 560, 16, colscale=cs, hadamard=True)
        np.testing.assert_array_equal(Wh[0, 0:8], np.zeros(8, dtype=np.float16))
        np.testing.assert_array_equal(Wh[5, 64:72], np.zeros(8, dtype=np.float16))

    def test_colscale_validation_fail_closed(self):
        bad_len = np.ones(64, dtype=np.float64)
        bad_nonpos = np.ones(128, dtype=np.float64)
        bad_nonpos[3] = 0.0
        bad_nan = np.ones(128, dtype=np.float64)
        bad_nan[7] = float("nan")
        for bad in (bad_len, bad_nonpos, bad_nan):
            with self.assertRaises(ValueError):
                R.group_ball_round(self.W, "E8", 128, 560, 16, colscale=bad, hadamard=True)


if __name__ == "__main__":
    unittest.main()
