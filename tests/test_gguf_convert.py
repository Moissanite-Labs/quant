"""CPU-only conversion tests with small, synthetic in-memory projections."""

from array import array
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from siliquant.gguf.convert import convert, main, unpack_e8y
from siliquant.gguf.q4k import Q4K
from siliquant.gguf.reader import read_gguf
from siliquant.gguf.writer import pack


def shard(path, tensors):
    header = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(payload), len(payload) + len(data)]}
        payload.extend(data)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class ConvertTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.out = self.root / "out.gguf"

    def test_safetensors_cli_and_template(self):
        x = [-0.0, 1.0, -2.0, 3.25] * 64
        raw = struct.pack("<256f", *x)
        bf16 = b"".join(raw[i:i + 2] for i in range(2, len(raw), 4))
        src = self.root / "model.safetensors"
        shard(src, {
            "attn": ("BF16", [2, 256], bf16 * 2),
            "norm": ("F16", [256], struct.pack("<256e", *x)),
            "misc": ("F32", [1, 4], raw[:16]),
        })
        names = self.root / "names.json"
        names.write_text('{"attn":"blk.0.attn_v.weight"}', encoding="utf-8")
        meta = self.root / "meta.json"
        meta.write_text(json.dumps({"general.architecture": "llama", "general.file_type": 0,
                                    "tokenizer.ggml.token_type": {"type": "INT32", "value": [1, 2]}}),
                        encoding="utf-8")
        template = self.root / "template.gguf"
        with patch.object(sys, "argv", ["convert", str(src), str(template), "--kind", "F32",
                                       "--names", str(names), "--metadata", str(meta), "--chunk-rows", "1"]):
            main()
        info = read_gguf(template)
        self.assertEqual(info.read("blk.0.attn_v.weight"), raw * 2)
        self.assertEqual(info.read("norm"), raw)
        self.assertEqual(info.read("misc"), raw[:16])
        imp = self.root / "imp.safetensors"
        weights = [10.0, 1.0] * 128
        shard(imp, {"attn": ("F32", [256], struct.pack("<256f", *weights))})
        convert(src, self.out, metadata=template, imatrix=imp, native=False, chunk_rows=1)
        converted = read_gguf(self.out)
        self.assertEqual(converted.metadata["general.architecture"], "llama")
        self.assertEqual(converted.types["tokenizer.ggml.token_type"], "INT32")
        self.assertNotIn("general.file_type", converted.metadata)
        self.assertEqual(converted.tensors["norm"].kind, "F32")
        self.assertEqual(converted.tensors["misc"].kind, "F16")
        self.assertEqual(converted.read("attn"), Q4K(256, imatrix=weights, native=False).pack(x * 2))

    def test_sq4_e8y_dictionary_and_shards(self):
        # Exact unit step except one zero subscale. Independently multiply the
        # signed coordinates by each column of the Sylvester matrix.
        mask = 0x80000015
        block = struct.pack("<f8BI", 15.5, 255, 255, 0, *([255] * 5), mask) + bytes.fromhex("10325476") * 32
        inv = [(i % 11 + 1) / 16 for i in range(512)]
        expected = array("f")
        for i in range(512):
            g = (i // 8) % 32
            dot = sum((-1) ** ((i & j).bit_count()) * (2 * j + ((mask >> g) & 1) - 16) for j in range(8))
            value = array("f", [dot / math.sqrt(8)])[0]
            expected.append(0 if g // 4 == 2 else value * inv[i])
        self.assertEqual(unpack_e8y(block * 4, inv), expected * 2)
        tensors = {"proj.weight_e8y": [[block, block]] * 2, "proj.col_inv_scale": inv}
        convert(tensors, self.out, kind="Q8_0", chunk_rows=1)
        info = read_gguf(self.out)
        self.assertEqual(list(info.tensors), ["proj.weight"])
        self.assertEqual(info.tensors["proj.weight"].shape, (2, 512))
        self.assertEqual(info.read("proj.weight"), pack(expected * 2, "Q8_0"))
        shard(self.root / "model-1.safetensors", {"proj.weight_e8y": ("U8", [2, 2, 144], block * 4)})
        manifest = {"format": "SQ4_E8Y-PCWSC-v2", "quantized_layers": 1,
                    "shards": ["model-1.safetensors", "model-2.safetensors"]}
        (self.root / "siliquant_e8y_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "E8Y_SHARDS"):
            convert(self.root, self.out, native=False)
        shard(self.root / "model-2.safetensors", {"proj.col_inv_scale": ("F16", [512], struct.pack("<512e", *inv))})
        convert(self.root, self.out, native=False, names={"proj.weight": "output.weight"})
        self.assertEqual(read_gguf(self.out).read("output.weight"), Q4K(512, native=False).pack(expected * 2))
        with self.assertRaisesRegex(ValueError, "E8Y_PARITY"):
            unpack_e8y((block * 2)[:-1] + bytes([0x77]), inv)

    def test_dense_hessian_blocks(self):
        path = self.root / "calibration.safetensors"
        rows = [[(i % 31 - 15) / 8 for i in range(512)]]
        h = [[1 + i % 7 if i == j else 0 for i in range(512)] for j in range(512)]
        h[256][257] = h[257][256] = 0.5
        shard(path, {"w": ("F32", [512, 512], b"".join(struct.pack("<512f", *row) for row in h))})
        convert({"w": rows}, self.out, hessian=path, native=False)
        self.assertEqual(read_gguf(self.out).read("w"), Q4K(512, hessian=h, native=False).pack(rows[0]))

    def test_failures_preserve_destination(self):
        self.out.write_bytes(b"original")
        bad = self.root / "bad.safetensors"
        shard(bad, {"x": ("F32", [1], b"123")})
        for src in (bad, {"x": [[1, 2], [3]]}, {"x.weight_e8y": [[bytes(144)]]},
                    {"x.col_inv_scale": [1.0]}, {"x": [[0.0], [float("nan")]]}):
            with self.assertRaises(ValueError):
                convert(src, self.out, kind="F32", chunk_rows=1)
            self.assertEqual(self.out.read_bytes(), b"original")
        with self.assertRaises(ValueError):
            convert({"w": [[0.0] * 256]}, self.out, imatrix={"typo": [1.0] * 256})
        with self.assertRaisesRegex(ValueError, "GGUF_PATH"):
            convert({"x": [1.0]}, self.out, metadata=self.out)


if __name__ == "__main__":
    unittest.main()
