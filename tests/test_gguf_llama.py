"""Optional integration with an installed CPU build of llama.cpp."""

from array import array
import ctypes as ct
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from siliquant.gguf import Q4K, Value, dequantize, pack
from siliquant.gguf.convert import convert


class UpstreamTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("SMOLLM_WORK"), "set SMOLLM_WORK after running bench_smollm.py")
    def test_transformed_checkpoint(self):
        work = Path(os.environ["SMOLLM_WORK"]).resolve()
        with tempfile.TemporaryDirectory(dir=work) as scratch:
            output = Path(scratch) / "model.gguf"
            probe = Path(scratch) / "llama.out"
            convert(work / "smollm2-135m", output, hf=True, kind="F16", chunk_rows=17)
            run = subprocess.run([work / "llama.cpp/logits", output, work / "eval.txt", probe],
                                 capture_output=True, check=True)
            self.assertEqual(run.stderr, b"")
            ids, actual, expected = array("i"), array("f"), array("f")
            with probe.open("rb") as f:
                ids.fromfile(f, 512)
                actual.fromfile(f, 49152)
                self.assertEqual(f.read(1), b"")
            with (work / "reference.f32").open("rb") as f:
                expected.fromfile(f, 49152)
            self.assertEqual(ids.tolist(), json.loads((work / "eval.ids").read_text())[:512])
            self.assertTrue(all(abs(a-b) < 1e-3 for a, b in zip(actual, expected, strict=True)))
            self.assertEqual(actual.index(max(actual)), expected.index(max(expected)))

    @unittest.skipUnless(os.environ.get("GGML_BASE"), "set GGML_BASE to libggml-base.so")
    def test_ggml(self):
        lib = ct.CDLL(os.environ["GGML_BASE"])
        rng = random.Random(271)
        x = array("f", (rng.gauss(0, 1) for _ in range(256 * 64)))
        source = (ct.c_float * len(x)).from_buffer(x)
        h = [[(i == j) + (i % 7 - 3)*(j % 7 - 3) for i in range(256)] for j in range(256)]
        for kind in ("Q4_0", "Q8_0", "Q4_K"):
            data = Q4K(256, hessian=h).pack(x) if kind == "Q4_K" else pack(x, kind)
            if kind != "Q4_K":
                ref = ct.create_string_buffer(len(data))
                quant = getattr(lib, "quantize_row_" + kind.lower() + "_ref")
                quant.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
                quant.restype = None
                quant(source, ref, len(x))
                self.assertEqual(ref.raw, data)
            out = (ct.c_float * len(x))()
            decode = getattr(lib, "dequantize_row_" + kind.replace("Q", "q"))
            decode.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_int64]
            decode.restype = None
            decode(data, out, len(x))
            self.assertEqual(bytes(out), dequantize(data, kind).tobytes())
            if kind == "Q4_K":
                self.assertEqual(bytes(out), Q4K(256).unpack(data).tobytes())

    @unittest.skipUnless(os.environ.get("LLAMA_COMPLETION"), "set LLAMA_COMPLETION to llama-completion")
    def test_llama(self):
        tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)] + ["▁", "a"]
        metadata = {
            "general.architecture": "llama", "llama.context_length": 64,
            "llama.embedding_length": 256, "llama.block_count": 1,
            "llama.feed_forward_length": 256, "llama.attention.head_count": 4,
            "llama.attention.layer_norm_rms_epsilon": 1e-5, "llama.rope.dimension_count": 64,
            "tokenizer.ggml.model": "llama", "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.scores": [0.0]*len(tokens),
            "tokenizer.ggml.token_type": Value("INT32", [2, 3, 3] + [6]*256 + [1, 1]),
            "tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2,
        }
        rng = random.Random(347)

        def projection(rows):
            return [array("f", (rng.uniform(-0.05, 0.05) for _ in range(256))) for _ in range(rows)]

        tensors = {"token_embd.weight": projection(len(tokens)), "output_norm.weight": [1.0]*256}
        for part in ("attn_norm", "ffn_norm"):
            tensors[f"blk.0.{part}.weight"] = [1.0]*256
        for part in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
            tensors[f"blk.0.{part}.weight"] = projection(256)
        h = [[(i == j) + 0.5 for i in range(256)] for j in range(256)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.gguf"
            convert(tensors, path, metadata=metadata,
                    hessian={k: h for k in tensors if "norm" not in k})
            run = subprocess.run(
                [os.environ["LLAMA_COMPLETION"], "-m", str(path), "--device", "none", "-ngl", "0",
                 "-t", "1", "-c", "64", "--no-conversation", "--no-warmup", "--temp", "0",
                 "-p", "a", "-n", "2", "--ignore-eos"],
                stdin=subprocess.DEVNULL, capture_output=True, timeout=30, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            self.assertEqual(run.returncode, 0, run.stderr.decode(errors="replace"))
            self.assertIn(b"eval time", run.stderr)


if __name__ == "__main__":
    unittest.main()
