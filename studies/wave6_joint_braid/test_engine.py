"""Check tile transitions in the stateful path against causal prefill."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import Joint
import model


class StreamingTests(unittest.TestCase):
    def test_decoder(self):
        rng = np.random.default_rng(32)
        biases = rng.standard_normal((30, 3, 64), dtype=np.float32)
        engine = Joint(None, biases)
        k, v = rng.standard_normal((2, 1, 3, 72, 64), dtype=np.float32)
        q = rng.standard_normal((1, 9, 72, 64), dtype=np.float32)
        phase = model.phases(72)
        batch = engine.codec.pack(k, v, phase, biases[0], "kivi")
        ref = model.attention(q, k, v, engine.codec.unpack(batch, phase))
        for i in range(72):
            engine.phase = tuple(p[:i+1] for p in phase)
            window = slice(i, i+1)
            out = engine._step(0, q[:, :, window], k[:, :, window], v[:, :, window],
                               tuple(p[window] for p in phase))
            np.testing.assert_allclose(out, ref[:, :, window], atol=1e-6)
            engine.length += 1
        self.assertTrue(np.shares_memory(engine.bias[0], engine.wire[0]))
        np.testing.assert_array_equal(engine.wire[0], batch)
        engine.reset()
        self.assertEqual(engine.length, 0)
        self.assertIsNone(engine.wire[0])
        np.testing.assert_array_equal(engine.bias[0], biases[0].astype("<f2"))
        np.testing.assert_array_equal(engine._prefill(0, q, k, v, phase), ref)
        for bad in ([], [1, 2], [2.1], [-1], [49152]):
            with self.assertRaises(ValueError):
                engine.logits(bad)


if __name__ == "__main__":
    unittest.main()
