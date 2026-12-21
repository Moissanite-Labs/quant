# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU checks against the weight-side release decoder."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.bench_sq4_e8y import synthetic
from siliquant import siliquant_e8y_runtime as rt


class PackedLinearTests(unittest.TestCase):
    def setUp(self):
        self.p, self.inv = synthetic(17, 768, seed=125)
        self.gen = torch.Generator().manual_seed(17)
        self.p[0, :, 4:12] = 0
        self.p[1, 0, 12:16] = torch.tensor([1, 2, 4, 128])
        self.w, violations = rt.unpack_sq4_e8y(self.p, self.inv, torch.float32)
        self.assertEqual(violations, 0)

    def test_hadamard_order(self):
        eye = torch.eye(8)
        inv = torch.arange(1, 9)
        exact = rt._H8_BASE * inv[:, None]
        self.assertTrue(torch.equal(rt.transform_activations(eye, inv), exact))
        self.assertFalse(torch.equal(exact, rt._H8_BASE * inv))
        # Integer signs establish H8 H8^T = I before normalisation.
        signs = torch.sign(rt._H8_BASE)
        self.assertTrue(torch.equal(signs @ signs.T, 8 * eye))

    def test_each_isa_and_fallback(self):
        backends = [("torch", 0), ("auto", 0)]
        if rt._native():
            backends.extend(("cpu", i) for i in range(1, rt._native().sq4_e8y_isa() + 1))
        for b in (1, 2, 3, 4, 7, 8, 9, 16, 32, 128):
            x = torch.randn(b, 768, generator=self.gen)
            expected = F.linear(x, self.w)
            for backend, isa in backends:
                with self.subTest(b=b, backend=backend, isa=isa):
                    layer = rt.SiliQuantE8YLinear(self.p, self.inv, backend=backend, isa=isa)
                    with patch.object(rt, "unpack_sq4_e8y", side_effect=AssertionError):
                        actual = layer(x)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
                    self.assertEqual(actual[:, 0].count_nonzero().item(), 0)

    def test_bf16_rounding(self):
        x = torch.randn(3, 768, generator=self.gen).bfloat16()
        legacy = F.linear(x, self.w.bfloat16())
        compat = rt.SiliQuantE8YLinear(self.p, self.inv, backend="reference")
        fast = rt.SiliQuantE8YLinear(self.p, self.inv)
        self.assertTrue(torch.equal(compat(x), legacy))
        self.assertTrue(torch.equal(fast(x), fast(x.float()).bfloat16()))
        # Rounding every weight and rounding only the output do not commute.
        self.assertFalse(torch.equal(fast(x), legacy))

    def test_shape_bias_dtype_and_serialization(self):
        x = torch.randn(2, 768, 3, generator=self.gen).transpose(1, 2)
        bias = torch.randn(17, generator=self.gen)
        layer = rt.SiliQuantE8YLinear(self.p, self.inv, bias).bfloat16()
        self.assertEqual(set(layer.state_dict()), {"weight_e8y", "col_inv_scale", "bias"})
        self.assertEqual(layer.col_inv_scale.dtype, torch.float32)
        self.assertTrue(torch.equal(layer.col_inv_scale, self.inv.float()))
        torch.testing.assert_close(layer(x), F.linear(x, self.w, layer.bias.float()), rtol=0, atol=1e-5)
        self.assertEqual(layer(x[:0]).shape, (0, 3, 17))
        self.assertEqual(layer(x[0, 0].half()).shape, (17,))
        with patch.object(rt, "_native", return_value=None):
            torch.testing.assert_close(
                layer(x), F.linear(x, self.w, layer.bias.float()), rtol=0, atol=1e-5
            )

    def test_all_columns_and_cosets(self):
        # Every column is observed independently, including high nibble and bit 31.
        x = torch.eye(768)
        layer = rt.SiliQuantE8YLinear(self.p, self.inv)
        torch.testing.assert_close(layer(x), self.w.T, atol=1e-7, rtol=0)
        mutated = self.p.clone()
        mutated[1, 0, 15] ^= 128
        mutated[1, 0, 11] = self.p[1, 0, 11] = 255
        diff = (rt.SiliQuantE8YLinear(mutated, self.inv)(x) - layer(x)).abs()
        self.assertGreater(diff[248, 1].item(), 0)
        self.assertEqual(diff[:248].count_nonzero().item(), 0)
        self.assertEqual(diff[256:].count_nonzero().item(), 0)

    def test_corruption(self):
        for offset, mask in ((16, 1), (143, 16)):
            bad = self.p.clone()
            bad[-1, -1, offset] ^= mask
            self.assertEqual(rt._violations(bad), 1)
            with self.assertRaisesRegex(ValueError, "parity"):
                rt.SiliQuantE8YLinear(bad, self.inv)
        bad = self.p.clone()
        bad[0, 0, :4] = 255
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            rt.SiliQuantE8YLinear(bad, self.inv)
        for bad in (self.p.float(), self.p[..., :-1], self.p[0], self.p[:0]):
            with self.assertRaises(ValueError):
                rt.SiliQuantE8YLinear(bad, self.inv)
        with self.assertRaises(ValueError):
            rt.SiliQuantE8YLinear(self.p, self.inv[:-1])
        with self.assertRaises(ValueError):
            rt.SiliQuantE8YLinear(self.p, self.inv)(torch.ones(1, 256))
        with self.assertRaises(ValueError):
            rt.SiliQuantE8YLinear(self.p, self.inv)(torch.ones(1, 769))

    def test_checkpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {
                "format": "SQ4_E8Y-PCWSC-v2",
                "quantized_layers": 1,
                "shards": ["model.safetensors"],
            }
            (root / "siliquant_e8y_manifest.json").write_text(json.dumps(manifest))
            state = {
                "0.0.weight_e8y": self.p,
                "0.0.col_inv_scale": self.inv,
                "1.weight": torch.ones(1, 17),
            }
            save_file(state, root / "model.safetensors")
            self.assertEqual(rt.verify_directory(root), 0)
            _, tensors, names = rt._checkpoint(root)
            with torch.device("meta"):
                model = nn.Sequential(
                    nn.Sequential(nn.Linear(768, 17, bias=False)), nn.Linear(17, 1, bias=False)
                )
            with patch.object(rt, "unpack_sq4_e8y", side_effect=AssertionError):
                rt._install(model, tensors, names, torch.float32, "auto", 1)
                x = torch.randn(3, 768, generator=self.gen)
                torch.testing.assert_close(
                    model(x), F.linear(x, self.w).sum(1, keepdim=True), atol=1e-5, rtol=0
                )
            self.assertIsInstance(model[0][0], rt.SiliQuantE8YLinear)
            self.assertFalse(any(t.is_meta for t in model.state_dict().values()))
            manifest["quantized_layers"] = 2
            (root / "siliquant_e8y_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "layer count"):
                rt._checkpoint(root)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
