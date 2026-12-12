"""Fixed GGUF v3 vectors, failure cases, and optional upstream parity."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from siliquant.gguf.reader import dequantize, read_gguf, read_metadata
from siliquant.gguf.writer import Tensor, Value, pack, write_gguf

# Hand-encoded blocks. Every subscale in the second half crosses a byte boundary.
K = bytes.fromhex("0034 0038 418fdfff c4854607 f1f3010e") + bytes(
    (i + 2 * chunk) % 16 | ((i + 2 * chunk + 1) % 16) << 4
    for chunk in range(4) for i in range(32)
)
Q4 = bytes.fromhex("003c f0e1d2c3b4a5968778695a4b3c2d1e0f")
Q8 = bytes.fromhex("003c 817f f1f2f3f4f5f6f7f8f9fafbfcfdfeff 000102030405060708090a0b0c0d0e")
BLOCKS = {"Q4_K": K, "Q4_0": Q4, "Q8_0": Q8, "F16": b"\x00\x3c", "F32": b"\x00\x00\x80\xbf"}
WIDTHS = {"Q4_K": 256, "Q4_0": 32, "Q8_0": 32, "F16": 1, "F32": 1}


class WireTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fixture.gguf"

    def fixture(self):
        tensors = (Tensor(k, (1, WIDTHS[k]), k, (b[:1], b[1:])) for k, b in BLOCKS.items())
        write_gguf(self.path, tensors, {"general.architecture": "llama"})

    def test_fixed_blocks(self):
        scales = [1, 15, 31, 63, 17, 35, 49, 62]
        minima = [4, 5, 6, 7, 63, 47, 16, 0]
        expected = [0.25 * scales[g] * ((i + g) % 16) - 0.5 * minima[g]
                    for g in range(8) for i in range(32)]
        self.assertEqual(list(dequantize(K, "Q4_K")), expected)
        for kind, x in (("Q4_0", [*range(-8, 8), *range(7, -9, -1)]),
                        ("Q8_0", [-127, 127, *range(-15, 15)]), ("F16", [1]), ("F32", [-1])):
            self.assertEqual(pack(x, kind), BLOCKS[kind])
            self.assertEqual(list(dequantize(BLOCKS[kind], kind)), x)
        self.assertEqual(pack([127, 0.5, -0.5] + [0] * 29, "Q8_0")[2:5], b"\x7f\x01\xff")
        self.assertEqual(pack([0] * 32, "Q4_0"), b"\x00\x80" + b"\x88" * 16)
        self.assertEqual(pack([2**-130] * 32, "Q4_0"), b"\x00\x80" + bytes(16))
        self.assertEqual(pack([2**-130] * 32, "Q8_0"), bytes(34))

    def test_roundtrip(self):
        self.fixture()
        first = self.path.read_bytes()
        self.assertEqual(struct.unpack_from("<4sIQQ", first), (b"GGUF", 3, 5, 2))
        self.assertEqual(hashlib.sha256(first).hexdigest(),
                         "14fcbed128ee9ac38020ebb503e33876fda97e817d317ecbfb8ca16f8df65d71")
        file = read_gguf(self.path)
        self.assertEqual(file.metadata, {"general.architecture": "llama", "general.quantization_version": 2})
        for name, payload in BLOCKS.items():
            info = file.tensors[name]
            self.assertEqual((info.kind, info.shape, info.nbytes), (name, (1, WIDTHS[name]), len(payload)))
            self.assertEqual(info.offset % 32, 0)
            self.assertEqual(file.read(name), payload)
        # Even the source can be replaced safely while streaming it in small chunks.
        write_gguf(self.path, (Tensor(n, t.shape, t.kind, file.chunks(n, 7))
                               for n, t in file.tensors.items()), file.metadata)
        self.assertEqual(first, self.path.read_bytes())

    def test_metadata_types(self):
        fields = {"uint8": 255, "int8": -128, "uint16": 65535, "int16": -32768,
                  "uint32": 2**32 - 1, "int32": -2**31, "float32": -1.5, "bool": True,
                  "string": "球", "uint64": 2**64 - 1, "int64": -2**63, "float64": 1e-100}
        values = {k: Value(k.upper(), v) for k, v in fields.items()}
        values.update({k + "_array": Value(k.upper(), [v, v]) for k, v in fields.items()})
        values.update({"empty": Value("STRING", []), "general.alignment": Value("UINT32", 64)})
        write_gguf(self.path, [Tensor("x", (1, 2, 3, 4), "F32", bytes(96))], values)
        expected = ({k: v.value for k, v in values.items()}, {k: v.kind for k, v in values.items()})
        self.assertEqual(read_metadata(self.path), expected)
        file = read_gguf(self.path)
        self.assertEqual((file.metadata, file.types), expected)
        self.assertEqual(file.tensors["x"].offset % 64, 0)
        self.assertEqual(file.tensors["x"].shape, (1, 2, 3, 4))

    def test_invalid_write_is_atomic(self):
        self.fixture()
        saved = self.path.read_bytes()
        bad = Tensor("x", (32,), "Q4_0", Q4)
        for tensors, meta in (([bad, bad], {}), ([Tensor("x", (2, 16), "Q4_0", Q4)], {}),
                              ([Tensor("x", (32,), "Q8_0", b"")], {}),
                              ([Tensor("x", (32,), "Q8_0", Q8 + b"!")], {}),
                              ([], {"a": [True, 1]}), ([], {"a": Value("UINT8", 256)}),
                              ([], {"general.alignment": 17})):
            with self.assertRaises(ValueError):
                write_gguf(self.path, tensors, meta)
            self.assertEqual(self.path.read_bytes(), saved)
            self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        for kind, payload in BLOCKS.items():
            with self.assertRaises(ValueError):
                dequantize(payload[:-1], kind)

    def test_malformed_directory(self):
        # Minimal independent F32×1 directory with 32-byte alignment.
        raw = struct.pack("<4sIQQQ1sIQIQ", b"GGUF", 3, 1, 0, 1, b"x", 1, 1, 0, 0).ljust(96, b"\0")
        self.path.write_bytes(raw)
        self.assertEqual(read_gguf(self.path).tensors["x"].offset, 64)
        for offset, value in ((0, 0), (4, 2), (15, 255), (31, 255), (33, 5),
                              (37, 0), (45, 12), (45, 255), (49, 1), (49, 32)):
            corrupt = bytearray(raw)
            corrupt[offset] = value
            self.path.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                read_gguf(self.path)
        self.path.write_bytes(raw[:67])
        with self.assertRaises(ValueError):
            read_gguf(self.path)

    @unittest.skipUnless(importlib.util.find_spec("gguf"), "optional upstream gguf package")
    def test_upstream(self):
        import gguf
        import numpy as np

        self.fixture()
        upstream = gguf.GGUFReader(self.path)
        other = self.path.with_name("upstream.gguf")
        writer = gguf.GGUFWriter(other, "llama")
        writer.add_quantization_version(2)
        for t in upstream.tensors:
            self.assertEqual(t.tensor_type.name, t.name)
            self.assertEqual(t.shape.tolist(), [WIDTHS[t.name], 1])
            self.assertEqual(t.data.tobytes(), BLOCKS[t.name])
            expected = gguf.dequantize(t.data, t.tensor_type)
            self.assertEqual(expected.tobytes(), dequantize(BLOCKS[t.name], t.name).tobytes())
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        self.assertEqual(self.path.read_bytes(), other.read_bytes())
        rng = random.Random(281)
        x = np.array([rng.gauss(0, 1) for _ in range(4096)], dtype=np.float32)
        for kind in ("F16", "F32", "Q4_0", "Q8_0"):
            qtype = gguf.GGMLQuantizationType[kind]
            self.assertEqual(pack(x, kind), gguf.quantize(x, qtype).tobytes())


if __name__ == "__main__":
    unittest.main()
