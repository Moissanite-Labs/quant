"""Optional independent checks of the synthetic experiment and distortion metric."""

import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class ComparisonTests(unittest.TestCase):
    def test_requires_two_strict_improvements_at_matched_layout_and_size(self):
        from harness.bench_pcwsc import comparison

        stock = dict(bytes=1000, layout="mixed", ppl=13.0, kl_nats=0.12)
        arm = dict(stock, ppl=12.9, kl_nats=0.11)
        self.assertTrue(comparison(arm, stock)["win"])
        self.assertTrue(comparison(dict(arm, bytes=999), stock)["win"])
        for change in (dict(bytes=1001), dict(layout="preset"), dict(ppl=13.0),
                       dict(kl_nats=0.12), dict(kl_nats=0.13), dict(ppl=13.1)):
            with self.subTest(change=change):
                self.assertFalse(comparison(dict(arm, **change), stock)["win"])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "optional NumPy benchmark")
class TestBenchmark(unittest.TestCase):
    def test_dense_trace(self):
        from harness.bench_gguf import RIDGE, energies, layer
        import numpy as np

        for spiked in (False, True):
            w, blocks = layer(8, 512, spiked, 25)
            h = np.zeros((512, 512))
            h[:256, :256], h[256:, 256:] = blocks
            cond = np.linalg.cond(h)
            if spiked:
                self.assertAlmostEqual(cond, 10000, places=6)
            else:
                self.assertLess(cond, 6)
            shift = RIDGE * np.trace(h) / 512
            h += np.eye(512) * shift
            y = w.astype(np.float16).astype(np.float32)
            for decoded in (None, y):
                e = w.astype(np.float64)
                if decoded is not None:
                    e -= decoded
                total, rows = energies(w, blocks + shift*np.eye(256), decoded)
                np.testing.assert_allclose(total, np.trace(e @ h @ e.T), rtol=1e-12)
                np.testing.assert_allclose(rows, np.sum(e*e, axis=1), rtol=1e-12)

    def test_budget(self):
        from harness.bench_gguf import benchmark

        records = list(benchmark(8, 256, True, 125, 1))
        self.assertEqual(len(records), 5)
        for r in records:
            self.assertEqual(r["bpw"], 4.5)
            self.assertTrue(0 < r["weighted"] < 1)
            self.assertTrue(0 < r["frobenius"] <= r["worst_row"] < 1)


if __name__ == "__main__":
    unittest.main()
