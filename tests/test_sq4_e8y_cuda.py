# SPDX-License-Identifier: Apache-2.0
"""Exercise CUDA dispatch and the two distinct prefill rounding contracts."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.bench_sq4_e8y import synthetic
from siliquant import siliquant_e8y_runtime as rt


def rotated_weights(packed):
    """Stop the release decoder just before H8 to check the operands of tl.dot."""
    inv = torch.ones(packed.shape[1] * 256)
    with patch.object(rt, "apply_h8_right", lambda q: q):
        return rt.unpack_sq4_e8y(packed, inv, torch.float32)[0]


class CudaTests(unittest.TestCase):
    @torch.inference_mode()
    def test_linear(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("Requires CUDA SM80 or newer")
        from siliquant.sq4_e8y_triton import linear

        m, k = 67, 4096
        p, inv = synthetic(m, k, seed=42)
        p[0, :, 4:12] = 0
        p[1, 0, 15] = 128
        packed = torch.empty(p.numel() + 1, dtype=p.dtype, device="cuda")[1:].view_as(p)
        packed.copy_(p)
        scales = inv.float().cuda()
        weight = rt.unpack_sq4_e8y(p, inv, torch.float32)[0]
        rotated = rotated_weights(p)
        gen = torch.Generator().manual_seed(751)
        layer = rt.SiliQuantE8YLinear(packed, scales, backend="triton")
        for b in (1, 3, 8, 9, 16, 33, 128):
            sample = torch.randn(b, k, generator=gen)
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                with self.subTest(b=b, dtype=dtype):
                    x = sample.to(dtype)
                    actual = linear(x.cuda(), packed, scales).cpu()
                    ref = F.linear(x.float(), weight)
                    if b <= 8 or dtype == torch.float32:
                        torch.testing.assert_close(actual, ref, atol=1e-5, rtol=0)
                    else:
                        xt = rt.transform_activations(x, inv).to(dtype)
                        rounded = F.linear(xt.float(), rotated.to(dtype).float())
                        torch.testing.assert_close(actual, rounded, atol=2e-5, rtol=2e-5)
                        relative_l2 = (actual - ref).norm() / ref.norm()
                        self.assertLess(relative_l2.item(), torch.finfo(dtype).eps)
                    self.assertEqual(actual[:, 0].count_nonzero().item(), 0)
                    self.assertTrue(torch.equal(layer(x.cuda()).cpu(), actual.to(dtype)))


if __name__ == "__main__":
    unittest.main()
