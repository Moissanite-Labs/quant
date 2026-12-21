# SPDX-License-Identifier: Apache-2.0
"""Exercise the benchmark without a checkpoint or a CUDA driver."""

import argparse
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import bench_sq4_e8y as bench


class BenchmarkTests(unittest.TestCase):
    def test_tolerance_is_elementwise(self):
        # A single FP32 spacing near 128 exceeds the absolute limit. That
        # large element cannot relax the check for a nearly cancelled output.
        ref = torch.tensor([128.0, 1.0, 1e-7, 0.0])
        actual = ref.clone()
        actual[0] += 2**-16
        actual[2] += 4e-6
        stats = bench.fp32_errors(actual, ref)
        self.assertEqual(stats["fp32_outside_tolerance"], 0)
        self.assertEqual(stats["max_abs_fp32"], 2**-16)
        self.assertEqual(stats["rel_linf_fp32"], 2**-23)
        self.assertAlmostEqual(stats["max_rel_fp32"], 40, places=4)
        actual[1:] += bench.ATOL
        self.assertEqual(bench.fp32_errors(actual, ref)["fp32_outside_tolerance"], 3)
        actual[0] += 2**-14
        self.assertEqual(bench.fp32_errors(actual, ref)["fp32_outside_tolerance"], 4)

    def test_nonfinite_errors_fail_and_still_produce_json(self):
        stats = bench.fp32_errors(torch.tensor([torch.nan, torch.inf]), torch.tensor([1.0, 0.0]))
        output = io.StringIO()
        with redirect_stdout(output):
            bench.report(**stats)
        parsed = json.loads(output.getvalue())
        self.assertEqual(parsed["fp32_outside_tolerance"], 2)
        self.assertIsNone(parsed["max_abs_fp32"])

    def test_cuda_queues_all_events_before_one_wait(self):
        log = []
        stream = object()
        events = [MagicMock() for _ in range(12)]
        for i, event in enumerate(events):
            event.record.side_effect = lambda s, i=i: log.append(("record", i, s))
            event.synchronize.side_effect = lambda i=i: log.append(("sync", i))
            event.elapsed_time.side_effect = lambda stop, i=i: log.append("read") or i // 2 + 1
        with (
            patch.object(torch.cuda, "current_stream", return_value=stream),
            patch.object(torch.cuda, "Event", side_effect=events) as create,
            patch.object(torch.cuda, "synchronize", side_effect=AssertionError),
        ):
            timings = bench.timed(
                [lambda: log.append("a"), lambda: log.append("b")],
                torch.device("cuda"),
                repeats=3,
                warmup=2,
            )
        expected = list("abab")
        for i, op in enumerate("abbaab"):
            expected.extend([("record", 2 * i, stream), op, ("record", 2 * i + 1, stream)])
            events[2 * i].elapsed_time.assert_called_once_with(events[2 * i + 1])
        self.assertEqual(log, expected + [("sync", 11)] + ["read"] * 6)
        self.assertTrue(all(c.kwargs["enable_timing"] for c in create.call_args_list))
        self.assertEqual(timings, [(4, 4.8), (3, 5.4)])

    def test_throughput_uses_one_payload_per_call(self):
        timings = {"fused": (1, 2), "bf16": (2, 3), "fp32": (3, 4), "python": (6, 7)}
        result = bench.metrics(timings, b=8, m=5, k=256, packed_bytes=720)
        self.assertEqual(result["packed_GBs"], 720 / 1e6)
        self.assertEqual(result["python_GBs"], 720 / 6e6)
        self.assertEqual(result["bf16_GBs"], 2 * 5 * 256 / 2e6)
        self.assertEqual(result["fused_TFLOPs"], 2 * 8 * 5 * 256 / 1e9)
        self.assertEqual(result["fp32_p90_ms"], 4)
        self.assertEqual(result["speedup_python"], 6)
        self.assertEqual(bench.parse_shape("10240x4096"), (10240, 4096))
        for invalid in ("4x255", "0x256", "1", "4096x4096x2"):
            with self.assertRaises(argparse.ArgumentTypeError):
                bench.parse_shape(invalid)

    def run_benchmark(self, device):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        argv = (
            f"bench_sq4_e8y.py --device {device} --shape 17x768 --batches 1 16 "
            "--time-batches 1 16 --repeats 2 --warmup 1 --chunk-rows 5"
        ).split()
        output = io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(output):
            bench.main()
        records = [json.loads(row) for row in output.getvalue().splitlines()]
        self.assertEqual(
            [r["fp32_outside_tolerance"] for r in records if "max_abs_fp32" in r], [0, 0]
        )
        for record in records:
            if "bf16_rel_l2_vs_fp32" in record:
                self.assertLess(record["bf16_rel_l2_vs_fp32"], torch.finfo(torch.bfloat16).eps)
        measured = [r for r in records if "fused_ms" in r]
        self.assertEqual([row["b"] for row in measured], [1, 16])
        for row in measured:
            for name in ("fused", "fp32", "bf16", "python"):
                self.assertGreater(row[f"{name}_ms"], 0)
                self.assertGreaterEqual(row[f"{name}_p90_ms"], row[f"{name}_ms"])

    def test_cpu(self):
        if bench._native() is None:
            self.skipTest("Run make e8y to exercise the native CPU benchmark")
        self.run_benchmark("cpu")

    def test_cuda(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("CUDA SM80 or newer required")
        self.run_benchmark("cuda")


if __name__ == "__main__":
    unittest.main()
