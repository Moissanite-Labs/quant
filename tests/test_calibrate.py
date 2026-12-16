"""Stream a small GQA checkpoint through the calibration and export paths."""

from array import array
import gc
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gguf_convert import shard
from siliquant.gguf import Q4K, read_gguf
from siliquant.gguf.calibrate import Calibration, gram_blocks, gram_tiles
from siliquant.gguf.convert import _sources, convert


def checkpoint(root):
    config = {
        "model_type": "qwen3", "num_hidden_layers": 2, "hidden_size": 8,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 6,
        "vocab_size": 4, "intermediate_size": 256, "max_position_embeddings": 16,
        "rms_norm_eps": 1e-5, "rope_theta": 10000, "tie_word_embeddings": False,
    }
    tok = {"model": {"type": "BPE", "vocab": dict(zip("abcd", range(4))), "merges": []},
           "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False}}
    for name, data in (("config", config), ("tokenizer", tok), ("tokenizer_config", {})):
        (root / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")

    rng = random.Random(37)
    weights = {}

    def add(key, *shape):
        n = math.prod(shape)
        values = [1.0] * n if len(shape) == 1 else [rng.uniform(-0.25, 0.25) for _ in range(n)]
        weights[key + ".weight"] = ("F32", list(shape), struct.pack(f"<{n}f", *values))

    add("model.embed_tokens", 4, 8)
    for i in range(2):
        prefix = f"model.layers.{i}."
        add(prefix + "input_layernorm", 8)
        add(prefix + "post_attention_layernorm", 8)
        for key, m, k in (("q", 12, 8), ("k", 6, 8), ("v", 6, 8), ("o", 8, 12)):
            add(prefix + f"self_attn.{key}_proj", m, k)
        for key in ("q", "k"):
            add(prefix + f"self_attn.{key}_norm", 6)
        add(prefix + "mlp.gate_proj", 256, 8)
        add(prefix + "mlp.up_proj", 256, 8)
        add(prefix + "mlp.down_proj", 8, 256)
    add("model.norm", 8)
    add("lm_head", 4, 8)
    shard(root / "model.safetensors", weights)
    return config


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = checkpoint(self.root)
        self.out = self.root / "out.gguf"
        self.tensors = _sources(self.root, self.out)
        self.ids = [0, 2, 1, 1, 3]

    def test_second_moment_and_ridge(self):
        x = array("f", (j % 13 - 6 for j in range(3 * 512)))
        blocks = gram_blocks(x, 512)
        self.assertEqual(blocks, gram_blocks(x, 512, native=False))
        for i, h in enumerate(blocks):
            offset = i * 256
            expected = sum(x[t+offset+4]*x[t+offset+25] for t in range(0, len(x), 512)) / 3
            self.assertEqual(h[4][25], expected)
        with self.assertRaisesRegex(ValueError, "Q4K_SPD"):
            Q4K(512, hessian=blocks, ridge=0)
        codec = Q4K(512, hessian=blocks)
        shift = 0.15 * sum(v*v for v in x) / len(x)
        self.assertAlmostEqual(codec._weights[260], blocks[1][4][4] + shift)
        for bad in (array("f"), x[:-1], array("d", x)):
            with self.assertRaisesRegex(ValueError, "CAL_SHAPE"):
                gram_blocks(bad, 512)

    def test_full_gram_including_cross_blocks_and_partial_edges(self):
        x = array("f", (j % 7 - 3 for j in range(3 * 258)))
        tiles = list(gram_tiles(x, 258))
        self.assertEqual(tiles, list(gram_tiles(x, 258, native=False)))
        self.assertEqual([(i, j, len(t), len(t[0])) for i, j, t in tiles],
                         [(0, 0, 256, 256), (0, 256, 256, 2), (256, 256, 2, 2)])
        self.assertAlmostEqual(tiles[1][2][41][1], sum(x[i+41]*x[i+257] for i in range(0, len(x), 258))/3)

    def test_layer_lifetimes_and_reference(self):
        capture = Calibration(self.config, self.tensors, self.ids)
        reference = Calibration(self.config, self.tensors, self.ids, native=False)
        q = "model.layers.0.self_attn.q_proj.weight"
        ref = weakref.ref(capture.inputs(q))
        self.assertIs(ref(), capture.inputs(q.replace("q_proj", "k_proj")))
        self.assertIsNone(capture.blocks("model.embed_tokens.weight"))
        self.assertIsNone(capture.blocks(q))
        for key in self.tensors:
            if key.endswith("_proj.weight") or key == "lm_head.weight":
                x, y = capture.inputs(key), reference.inputs(key)
                self.assertEqual(len(x), len(self.ids)*self.tensors[key].shape[-1])
                self.assertLess(max(abs(a-b) for a, b in zip(x, y)), 2e-6)
        gc.collect()
        self.assertIsNone(ref())
        with self.assertRaisesRegex(ValueError, "CAL_ORDER"):
            capture.inputs(q)
        for ids in ([], [False], [-1], [4], [0]*17):
            with self.assertRaisesRegex(ValueError, "CAL_IDS"):
                Calibration(self.config, self.tensors, ids)

    def test_causal_gqa_and_swiglu(self):
        layer = "model.layers.0."
        attn, mlp = layer + "self_attn.", layer + "mlp."
        capture = Calibration(self.config, self.tensors, [0, 1])

        def project(prefix, x):
            w = self.tensors[prefix + "_proj.weight"]
            return [sum(a*b for a, b in zip(x, w.read(i*len(x), len(x))))
                    for i in range(w.shape[0])]

        def rms(x):
            norm = math.sqrt(sum(t*t for t in x)/len(x) + self.config["rms_norm_eps"])
            return [t / norm for t in x]

        x = [rms(self.tensors["model.embed_tokens.weight"].read(i*8, 8)) for i in range(2)]
        v0, v1 = [project(attn + "v", row) for row in x]
        k0, k1 = [rms(project(attn + "k", row)) for row in x]
        q = project(attn + "q", x[1])
        # Rotate the previous key back by one position in the query frame.
        for j in range(3):
            angle = self.config["rope_theta"] ** (-j/3)
            c, s = math.cos(angle), math.sin(angle)
            a, b = k0[j], k0[j+3]
            k0[j], k0[j+3] = c*a+s*b, c*b-s*a
        expected = v0 * 2
        for head in (q[:6], q[6:]):
            gap = sum(a*(b-c) for a, b, c in zip(rms(head), k1, k0)) / math.sqrt(6)
            p = 1 / (1 + math.exp(gap))
            expected.extend(p*a + (1-p)*b for a, b in zip(v0, v1))
        actual = capture.inputs(attn + "o_proj.weight")
        self.assertLess(max(abs(a-b) for a, b in zip(actual, expected)), 1e-6)

        residual = self.tensors["model.embed_tokens.weight"].read(8, 8)
        z = rms([a+b for a, b in zip(residual, project(attn + "o", expected[12:]))])
        expected = [g*u / (1 + math.exp(-g)) for g, u in zip(project(mlp + "gate", z),
                                                             project(mlp + "up", z))]
        actual = capture.inputs(mlp + "down_proj.weight")[256:]
        self.assertLess(max(abs(a-b) for a, b in zip(actual, expected)), 1e-6)

    def test_sliding_window_attention(self):
        attn = "model.layers.0.self_attn."
        config = dict(self.config, sliding_window=1)
        capture = Calibration(config, self.tensors, self.ids)
        reference = Calibration(config, self.tensors, self.ids, native=False)
        self.assertEqual(capture.window, 1)
        embedding = self.tensors["model.embed_tokens.weight"]
        v = self.tensors[attn + "v_proj.weight"]
        width, hidden = v.shape
        repeat = self.config["num_attention_heads"] // self.config["num_key_value_heads"]
        expected = array("f")
        for i in self.ids:
            row = embedding.read(i * hidden, hidden)
            norm = math.sqrt(sum(t*t for t in row)/len(row) + self.config["rms_norm_eps"])
            row = [t / norm for t in row]
            out = [sum(a*b for a, b in zip(row, v.read(j*hidden, hidden)))
                   for j in range(width)]
            for _ in range(repeat):
                expected.extend(out)
        for actual in (capture.inputs(attn + "o_proj.weight"),
                       reference.inputs(attn + "o_proj.weight")):
            self.assertLess(max(abs(a - b) for a, b in zip(actual, expected)), 1e-6)

    def test_mixed_attention_rejected(self):
        config = dict(self.config, sliding_window=2, max_window_layers=1)
        with self.assertRaisesRegex(ValueError, "mixed per-layer attention"):
            Calibration(config, self.tensors, self.ids)

    def test_online_exports_use_the_designated_tokens(self):
        text = self.root / "cal.txt"
        text.write_text("acbbda", encoding="utf-8")
        rng = random.Random(81)
        random_ids = [rng.randrange(4) for _ in self.ids]
        key = "model.layers.1.mlp.down_proj.weight"
        weight = self.tensors[key].read(0, 8*256)
        results = []
        for options, ids in (({"calibration_text": text}, self.ids),
                             ({"calibration_ids": self.ids}, self.ids),
                             ({"random_vocab": True, "seed": 81}, random_ids)):
            convert(self.root, self.out, hf=True, calibration_tokens=5, ridge=0.05, **options)
            info = read_gguf(self.out)
            self.assertEqual(info.tensors["blk.1.attn_v.weight"].kind, "F16")
            packed = info.read("blk.1.ffn_down.weight")
            h = Calibration(self.config, self.tensors, ids).blocks(key)
            self.assertEqual(packed, Q4K(256, hessian=h, ridge=0.05).pack(weight))
            results.append(packed)
        self.assertEqual(results[0], results[1])
        self.assertNotEqual(results[1], results[2])
        self.assertNotEqual(results[0], Q4K(256).pack(weight))
        previous = self.out.read_bytes()
        with self.assertRaisesRegex(ValueError, "Q4K_SPD"):
            convert(self.root, self.out, hf=True, calibration_tokens=5, calibration_text=text, ridge=0)
        self.assertEqual(self.out.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
