"""Exercise direct GGUF conversion on tiny sharded HF directories."""

import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from siliquant.gguf.bpe import _QWEN
from siliquant.gguf.calibrate import Calibration, gram_blocks
from siliquant.gguf.convert import _sources, convert, main
from siliquant.gguf.hf_export import _architecture, prepare
from siliquant.gguf.q4k import Q40, Q4K
from siliquant.gguf.reader import read_gguf
from siliquant.gguf.writer import pack
from test_gguf_convert import shard


class HFExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "out.gguf"
        self.config = {
            "architectures": ["LlamaForCausalLM"], "hidden_size": 8, "intermediate_size": 12,
            "num_attention_heads": 2, "num_key_value_heads": 1, "num_hidden_layers": 1,
            "rope_theta": 100000, "rms_norm_eps": 1e-5, "max_position_embeddings": 8192,
            "tie_word_embeddings": True, "vocab_size": 9, "eos_token_id": 0, "bos_token_id": 0,
        }
        self.tokenizer = {
            "model": {"type": "BPE", "vocab": {"b": 2, "a": 1, "<end>": 0, "ab": 3, "aba": 4},
                      "merges": ["a b", ["ab", "a"]]},
            "added_tokens": [{"id": 0, "content": "<end>", "special": True},
                             {"id": 6, "content": "<pad>", "special": True},
                             {"id": 7, "content": "text", "special": False}],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Digits", "individual_digits": True},
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
            ]},
        }
        self.options = {"pad_token": {"content": "<pad>"}, "chat_template": "{{ messages }}"}
        self.shapes = {
            "model.embed_tokens.weight": (9, 8), "model.norm.weight": (8,),
            "model.layers.0.input_layernorm.weight": (8,),
            "model.layers.0.post_attention_layernorm.weight": (8,),
            "model.layers.0.self_attn.q_proj.weight": (8, 8),
            "model.layers.0.self_attn.k_proj.weight": (4, 8),
            "model.layers.0.self_attn.v_proj.weight": (4, 8),
            "model.layers.0.self_attn.o_proj.weight": (8, 8),
            "model.layers.0.self_attn.q_proj.bias": (8,),
            "model.layers.0.self_attn.k_proj.bias": (4,),
            "model.layers.0.self_attn.v_proj.bias": (4,),
            "model.layers.0.mlp.gate_proj.weight": (12, 8),
            "model.layers.0.mlp.up_proj.weight": (12, 8),
            "model.layers.0.mlp.down_proj.weight": (8, 12),
        }

    def write_model(self, *, random_weights=False):
        rng = random.Random(97)
        for name, data in [("config", self.config), ("tokenizer", self.tokenizer),
                           ("tokenizer_config", self.options)]:
            (self.root / (name + ".json")).write_text(json.dumps(data), encoding="utf-8")
        for i in (0, 1):
            contents = {}
            for key in sorted(self.shapes)[i::2]:
                shape = self.shapes[key]
                size = math.prod(shape)
                values = (rng.uniform(-0.25, 0.25) for _ in range(size)) if random_weights else range(size)
                contents[key] = ("F32", shape, struct.pack(f"<{size}f", *values))
            shard(self.root / f"model-{i}.safetensors", contents)

    def export(self):
        self.write_model()
        convert(self.root, self.output, kind="F16", chunk_rows=3, hf=True)
        return read_gguf(self.output)

    def mixed_model(self):
        self.config.update(hidden_size=64, intermediate_size=256)
        dims = {8: 64, 4: 32, 12: 256, 9: 9}
        self.shapes = {key: tuple(dims[n] for n in shape) for key, shape in self.shapes.items()}
        self.write_model(random_weights=True)
        return _sources(self.root, self.output)

    def test_all_seven_projections_use_their_captured_inputs(self):
        tensors = self.mixed_model()
        ids = [1, 3, 2, 1, 4]
        convert(self.root, self.output, hf=True, calibration_ids=ids, chunk_rows=3)
        info = read_gguf(self.output)
        self.assertEqual(info.tensors["token_embd.weight"].kind, "Q8_0")
        embedding = tensors["model.embed_tokens.weight"].read(0, 9*64)
        self.assertEqual(info.read("token_embd.weight"), pack(embedding, "Q8_0"))
        _, names, ordered = prepare(self.root, tensors)
        capture = Calibration(self.config, tensors, ids)
        projections = [key for key in ordered if key.endswith("_proj.weight")]
        self.assertEqual(len(projections), 7)
        for key in projections:
            with self.subTest(key=key):
                values = ordered[key].read(0, math.prod(ordered[key].shape))
                width = ordered[key].shape[-1]
                kind, cls = ("Q4_K", Q4K) if width == 256 else ("Q4_0", Q40)
                self.assertEqual(info.tensors[names[key]].kind, kind)
                blocks = capture.blocks(key)
                if width == 64:
                    self.assertEqual(blocks, gram_blocks(capture.inputs(key), width, native=False, block_size=32))
                self.assertEqual(info.read(names[key]), cls(width, hessian=blocks).pack(values))
                self.assertNotEqual(info.read(names[key]), cls(width).pack(values))

    def test_explicit_type_and_ablation_flags(self):
        tensors = self.mixed_model()
        command = ["convert", "--hf-dir", str(self.root), str(self.output)]
        with patch.object(sys, "argv", command + ["--q4k-only"]):
            main()
        info = read_gguf(self.output)
        self.assertEqual(info.tensors["blk.0.attn_q.weight"].kind, "F16")
        self.assertEqual(info.tensors["token_embd.weight"].kind, "F16")
        self.assertEqual(info.tensors["blk.0.ffn_down.weight"].kind, "Q4_K")
        ids = [1, 3, 2, 1, 4]
        path = self.root / "ids.json"
        path.write_text(json.dumps(ids), encoding="utf-8")
        with patch.object(sys, "argv", command + ["--kind", "Q4_0", "--embedding-type", "F16",
                                                 "--mode", "diagonal", "--passes", "0",
                                                 "--calibration-ids", str(path)]):
            main()
        info = read_gguf(self.output)
        self.assertEqual(info.tensors["token_embd.weight"].kind, "F16")
        self.assertEqual(info.tensors["blk.0.ffn_down.weight"].kind, "Q4_0")
        key = "model.layers.0.mlp.down_proj.weight"
        h = Calibration(self.config, tensors, ids).blocks(key, block_size=32)
        expected = Q40(256, hessian=h, mode="diagonal", passes=0).pack(tensors[key].read(0, 64*256))
        self.assertEqual(info.read("blk.0.ffn_down.weight"), expected)

    def test_q40_precomputed_calibration(self):
        values = [math.sin(i / 13) for i in range(64)]
        h = [[(i == j) + (i % 5)*(j % 5) for j in range(64)] for i in range(64)]
        path = self.root / "gram.safetensors"
        for shape, rows in [([64, 64], h), ([2, 32, 32], [r[i:i+32] for i in (0, 32) for r in h[i:i+32]])]:
            data = b"".join(struct.pack(f"<{len(r)}f", *r) for r in rows)
            shard(path, {"p": ("F32", shape, data)})
            convert({"p": [values]}, self.output, kind="Q4_0", hessian=path, native=False)
            self.assertEqual(read_gguf(self.output).read("p"), Q40(64, hessian=h).pack(values))
        diagonal = [row[i] for i, row in enumerate(h)]
        convert({"p": [values]}, self.output, kind="Q4_0", imatrix={"p": diagonal})
        self.assertEqual(read_gguf(self.output).read("p"), Q40(64, imatrix=diagonal).pack(values))

    def test_explicit_layout_compatibility(self):
        tensors = self.mixed_model()
        values = tensors["model.layers.0.self_attn.v_proj.weight"].read(0, 32*64)
        with patch("siliquant.gguf.convert._library", side_effect=FileNotFoundError):
            for kind in ("Q4_0", "Q8_0"):
                convert(self.root, self.output, hf=True, kind=kind)
                self.assertEqual(read_gguf(self.output).read("blk.0.attn_v.weight"), pack(values, kind))
        convert({"p": [values[:64]]}, self.output)
        self.assertEqual(read_gguf(self.output).tensors["p"].kind, "F16")
        previous = self.output.read_bytes()
        for options in ({"kind": "Q4_0", "q4k_only": True}, {"embedding_type": "Q4_K"},
                        {"passes": True}, {"mode": "unknown"}, {"mode": "legacy"}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "GGUF_OPTIONS"):
                convert(self.root, self.output, hf=True, **options)
            self.assertEqual(self.output.read_bytes(), previous)

    def test_cli_tied_smollm_and_split_pairs(self):
        self.shapes["lm_head.weight"] = (9, 8)
        self.shapes["model.layers.0.self_attn.rotary_emb.inv_freq"] = (2,)
        self.write_model()
        with patch.object(sys, "argv", ["convert", "--hf-dir", str(self.root), str(self.output),
                                       "--kind", "F16", "--chunk-rows", "3"]):
            main()
        file = read_gguf(self.output)
        self.assertNotIn("output.weight", file.tensors)
        self.assertEqual(file.tensors["token_embd.weight"].shape, (9, 8))
        self.assertEqual(file.tensors["blk.0.ffn_down.weight"].shape, (8, 12))
        self.assertEqual(file.tensors["output_norm.weight"].kind, "F32")
        self.assertEqual(file.metadata["llama.rope.freq_base"], 100000.0)
        self.assertEqual(file.metadata["llama.attention.head_count_kv"], 1)
        self.assertEqual(file.metadata["tokenizer.ggml.pre"], "smollm")
        self.assertFalse(file.metadata["tokenizer.ggml.add_bos_token"])
        self.assertEqual(file.metadata["tokenizer.ggml.merges"], ["a b", "ab a"])
        self.assertEqual(file.metadata["tokenizer.ggml.padding_token_id"], 6)
        self.assertEqual(file.metadata["tokenizer.ggml.bos_token_id"], 0)
        self.assertEqual(file.metadata["tokenizer.ggml.eos_token_id"], 0)
        self.assertEqual(file.metadata["tokenizer.chat_template"], "{{ messages }}")
        self.assertEqual(file.metadata["tokenizer.ggml.tokens"][1:3], ["a", "b"])
        self.assertEqual(file.types["tokenizer.ggml.token_type"], "INT32")
        self.assertEqual(file.metadata["tokenizer.ggml.token_type"], [3, 1, 1, 1, 1, 5, 3, 4, 5])
        for proj, rows in [("q", [0, 2, 1, 3, 4, 6, 5, 7]), ("k", [0, 2, 1, 3]), ("v", [0, 1, 2, 3])]:
            expected = [8 * i + j for i in rows for j in range(8)]
            self.assertEqual(file.read(f"blk.0.attn_{proj}.weight"), struct.pack(f"<{len(expected)}e", *expected))
            self.assertEqual(file.read(f"blk.0.attn_{proj}.bias"), struct.pack(f"<{len(rows)}f", *rows))

    def test_qwen2_and_qwen3(self):
        self.config.update(architectures=["Qwen2ForCausalLM"], tie_word_embeddings=False)
        self.shapes["lm_head.weight"] = (9, 8)
        self.tokenizer["normalizer"] = {"type": "NFC"}
        self.options["chat_template"] = [{"name": "default", "template": "{{ messages }}"},
                                         {"name": "tool-use", "template": "{{ tools }}"}]
        self.tokenizer["pre_tokenizer"]["pretokenizers"] = [
            {"type": "Split", "behavior": "Isolated", "pattern": {"Regex": _QWEN}},
            {"type": "ByteLevel", "use_regex": False},
        ]
        file = self.export()
        self.assertEqual(file.metadata["general.architecture"], "qwen2")
        self.assertEqual(file.metadata["tokenizer.ggml.pre"], "qwen2")
        self.assertTrue(file.metadata["tokenizer.ggml.normalizer.nfc"])
        self.assertEqual(file.metadata["tokenizer.chat_template"], "{{ messages }}")
        self.assertEqual(file.metadata["tokenizer.chat_templates"], ["tool_use"])
        self.assertEqual(file.metadata["tokenizer.chat_template.tool_use"], "{{ tools }}")
        self.assertEqual(file.read("output.weight"), struct.pack("<72e", *range(72)))
        self.assertEqual(file.read("blk.0.attn_k.bias"), struct.pack("<4f", *range(4)))
        self.assertEqual(file.read("blk.0.attn_q.weight"), struct.pack("<64e", *range(64)))
        self.config.update(architectures=["Qwen3ForCausalLM"], head_dim=6)
        for part in ("q", "k", "v"):
            self.shapes.pop(f"model.layers.0.self_attn.{part}_proj.bias")
            self.shapes[f"model.layers.0.self_attn.{part}_proj.weight"] = (12 if part == "q" else 6, 8)
        self.shapes["model.layers.0.self_attn.o_proj.weight"] = (8, 12)
        for part in ("q", "k"):
            self.shapes[f"model.layers.0.self_attn.{part}_norm.weight"] = (6,)
        file = self.export()
        self.assertEqual(file.metadata["qwen3.attention.key_length"], 6)
        self.assertEqual(file.tensors["blk.0.attn_output.weight"].shape, (8, 12))
        for part in ("q", "k"):
            self.assertEqual(file.read(f"blk.0.attn_{part}_norm.weight"), struct.pack("<6f", *range(6)))

    def test_mistral_sentencepiece(self):
        self.config.update(architectures=["MistralForCausalLM"], sliding_window=512)
        self.tokenizer.update(decoder={"type": "Sequence"},
                              pre_tokenizer={"type": "Metaspace", "prepend_scheme": "first"})
        self.tokenizer["model"]["byte_fallback"] = True
        self.tokenizer["model"]["vocab"]["<0x0A>"] = 5
        self.options.update(unk_token="<unk>", added_tokens_decoder={"8": {"content": "<unk>", "special": True}})
        meta = self.export().metadata
        self.assertEqual(meta["general.architecture"], "llama")
        self.assertEqual(meta["llama.attention.sliding_window"], 512)
        self.assertEqual(meta["tokenizer.ggml.model"], "llama")
        self.assertTrue(meta["tokenizer.ggml.add_bos_token"])
        self.assertEqual(meta["tokenizer.ggml.metaspace.prepend_scheme"], "first")
        self.assertEqual(meta["tokenizer.ggml.token_type"][5], 6)
        self.assertEqual(meta["tokenizer.ggml.token_type"][8], 2)
        self.assertGreater(meta["tokenizer.ggml.scores"][3], meta["tokenizer.ggml.scores"][4])

    def test_mixed_attention_rejected(self):
        self.config.update(architectures=["Qwen2ForCausalLM"], num_hidden_layers=4,
                           sliding_window=128, max_window_layers=2)
        with self.assertRaisesRegex(ValueError, "mixed per-layer attention"):
            _architecture(self.config)
        self.config.update(max_window_layers=4)
        _, meta, _ = _architecture(self.config)
        self.assertEqual(meta["attention.sliding_window"], 128)
        self.config.update(architectures=["Qwen3ForCausalLM"], num_hidden_layers=2,
                           layer_types=["full_attention", "sliding_attention"])
        with self.assertRaisesRegex(ValueError, "mixed per-layer attention"):
            _architecture(self.config)
        self.config.update(layer_types=["full_attention", "full_attention"])
        _, meta, _ = _architecture(self.config)
        self.assertNotIn("attention.sliding_window", meta)

    def test_post_processor_and_chat_template(self):
        self.options.update(add_bos_token=False, unk_token="<end>")
        (self.root / "chat_template.jinja").write_text("{{ messages[0] }}", encoding="utf-8")
        self.tokenizer["post_processor"] = {
            "type": "Sequence", "processors": [{"type": "TemplateProcessing", "single": [
                {"SpecialToken": {"id": "<end>"}}, {"Sequence": {"id": "A"}},
            ]}],
        }
        meta = self.export().metadata
        self.assertEqual(meta["tokenizer.chat_template"], "{{ messages[0] }}")
        self.assertTrue(meta["tokenizer.ggml.add_bos_token"])
        self.assertFalse(meta["tokenizer.ggml.add_eos_token"])
        self.assertEqual(meta["tokenizer.ggml.unknown_token_id"], 0)
        self.assertEqual(meta["tokenizer.ggml.token_type"][0], 3)

    def test_rope_scaling(self):
        self.config["rope_parameters"] = {"rope_type": "linear", "rope_theta": 50000, "factor": 2}
        file = self.export()
        self.assertEqual(file.metadata["llama.rope.scaling.factor"], 2.0)
        self.assertEqual(file.metadata["llama.rope.freq_base"], 50000.0)
        self.config["rope_parameters"] = {"rope_type": "llama3", "rope_theta": 10000,
                                          "factor": 8, "low_freq_factor": 1, "high_freq_factor": 4,
                                          "original_max_position_embeddings": 512}
        self.assertEqual(self.export().read("rope_freqs.weight"), struct.pack("<2f", 1, 8))

    def test_reject_invalid_before_overwrite(self):
        self.output.write_bytes(b"keep")
        for group, key, value in [(self.shapes, "model.layers.0.self_attn.k_proj.weight", (8, 8)),
                                  (self.config, "num_key_value_heads", 3),
                                  (self.config, "architectures", ["UnsupportedForCausalLM"]),
                                  (self.tokenizer["model"]["vocab"], "a", 0),
                                  (self.tokenizer["model"], "merges", [["a"]])]:
            with self.subTest(key=key), patch.dict(group, {key: value}), self.assertRaises(ValueError):
                self.export()
            self.assertEqual(self.output.read_bytes(), b"keep")
        self.write_model()
        with self.assertRaisesRegex(ValueError, "GGUF_PATH"):
            convert(self.root, self.root / "config.json", hf=True)
        with self.assertRaisesRegex(ValueError, "HF_SOURCE"):
            convert(self.root, self.output, hf=True, names={})


if __name__ == "__main__":
    unittest.main()
