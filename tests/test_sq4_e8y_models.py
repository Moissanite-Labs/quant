# SPDX-License-Identifier: Apache-2.0
"""Exercise both Transformers loader paths with small, offline checkpoints."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.bench_sq4_e8y import synthetic
from siliquant.siliquant_e8y_runtime import (
    SiliQuantE8YLinear,
    load_siliquant_e8y_model,
    unpack_sq4_e8y,
)


class CheckpointTests(unittest.TestCase):
    @torch.no_grad()
    def test_load_and_forward(self):
        torch.manual_seed(612)
        for family in ("qwen3_5_text", "gemma4"):
            with self.subTest(family=family), TemporaryDirectory() as tmp:
                root = Path(tmp)
                text = {
                    "vocab_size": 64,
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "layer_types": ["full_attention"],
                }
                if family == "gemma4":
                    text.update(vocab_size_per_layer_input=64, global_head_dim=64)
                    cfg = AutoConfig.for_model(family, text_config=text)
                    factory = AutoModelForImageTextToText
                else:
                    cfg = AutoConfig.for_model(family, **text)
                    factory = AutoModelForCausalLM
                model = factory.from_config(cfg).eval()
                cfg.save_pretrained(root)
                model.generation_config.save_pretrained(root)
                state = {k: v.clone() for k, v in model.state_dict().items()}
                count = 0
                for name, module in model.named_modules():
                    if not isinstance(module, torch.nn.Linear) or ".layers." not in name:
                        continue
                    if module.in_features % 256:
                        continue
                    packed, inv = synthetic(module.out_features, module.in_features, 17 + count)
                    del state[name + ".weight"]
                    state[name + ".weight_e8y"] = packed
                    state[name + ".col_inv_scale"] = inv
                    module.weight.copy_(unpack_sq4_e8y(packed, inv, torch.float32)[0])
                    count += 1
                self.assertGreater(count, 0)
                save_file(state, root / "model.safetensors")
                manifest = {
                    "format": "SQ4_E8Y-PCWSC-v2",
                    "quantized_layers": count,
                    "shards": ["model.safetensors"],
                }
                (root / "siliquant_e8y_manifest.json").write_text(json.dumps(manifest))
                loaded, info = load_siliquant_e8y_model(root, device="cpu", dtype=torch.float32)
                self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
                self.assertEqual(info["quantized_layers"], count)
                self.assertEqual(sum(isinstance(m, SiliQuantE8YLinear) for m in loaded.modules()), count)
                if family == "gemma4":
                    self.assertIs(loaded.lm_head.weight, loaded.get_input_embeddings().weight)
                tokens = torch.tensor([[2, 7, 11]])
                with torch.enable_grad():
                    actual = loaded(tokens, use_cache=True)
                expected = model(tokens, use_cache=True)
                torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-4, atol=1e-5)
                next_token = torch.tensor([[1]])
                actual = loaded(next_token, cache=actual.cache)
                expected = model(next_token, cache=expected.cache)
                torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
