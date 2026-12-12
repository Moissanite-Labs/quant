"""Byte-level calibration without a tokenizer runtime or model download."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from siliquant.gguf.bpe import _LLAMA, _QWEN, encode_text, pre_tokenizer_name


class CalibrationBPETests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.byte = {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True}
        self.vocab = {s: i for i, s in enumerate("ĠĊabce1234!Ã©'m")}
        self.model = {"type": "BPE", "vocab": self.vocab, "merges": []}
        self.config = {"model": self.model, "pre_tokenizer": self.byte}

    def encode(self, text, limit=100):
        (self.root / "tokenizer.json").write_text(json.dumps(self.config), encoding="utf-8")
        return encode_text(self.root, text, limit)

    def merges(self, *pairs):
        self.model["merges"] = list(pairs)
        for pair in pairs:
            self.vocab["".join(pair).replace(" ", "")] = len(self.vocab)

    def ids(self, *tokens):
        return [self.vocab[t] for t in tokens]

    def test_rank_stale_pairs_and_limit(self):
        self.merges("b c", ["a", "b"], "a a", "aa aa", "a bc")
        self.assertEqual(self.encode("abcaaaaa"), self.ids("abc", "aaaa", "a"))
        self.assertEqual(self.encode("abcaaaaa", 1), self.ids("abc"))
        with self.assertRaisesRegex(ValueError, "positive token limit"):
            self.encode("abc", 0)

    def test_smollm_separates_each_number_before_bytelevel(self):
        self.merges("Ġ 1", "Ġ1 2", "1 2", "Ġ Ġ", "Ġ a", "' m", "a 'm")
        self.assertEqual(self.encode(" 12  a'm"), self.ids("Ġ12", "Ġ", "Ġa", "'m"))
        digits = {"type": "Digits", "individual_digits": True}
        self.config["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [digits, self.byte]}
        self.assertEqual(self.encode(" 12  1a'm"), self.ids("Ġ", "1", "2", "ĠĠ", "1", "a", "'m"))

    def test_qwen_and_llama_split_patterns(self):
        self.merges("1 2", "12 3", "123 4", "Ã ©", "! Ċ")
        self.byte["use_regex"] = False
        self.config["normalizer"] = {"type": "NFC"}
        split = {"type": "Split", "behavior": "Isolated", "invert": False}
        self.config["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [split, self.byte]}
        for name, pattern, numbers in (("qwen2", _QWEN, ["1", "2", "3", "4"]),
                                       ("llama-bpe", _LLAMA, ["123", "4"])):
            split["pattern"] = {"Regex": pattern}
            self.assertEqual(pre_tokenizer_name(self.config["pre_tokenizer"]), name)
            self.assertEqual(self.encode("e\u03011234!\n"), self.ids("Ã©", *numbers, "!Ċ"))

    def test_no_implicit_specials_or_unknown_tokenizer_fallback(self):
        self.config["added_tokens"] = [{"content": "<s>", "id": 0}]
        self.assertEqual(self.encode("a"), self.ids("a"))
        for text in ("<s>a", "missing"):
            with self.assertRaisesRegex(ValueError, "--calibration-ids"):
                self.encode(text)
        self.byte["use_regex"] = False
        with self.assertRaisesRegex(ValueError, "--calibration-ids"):
            self.encode("abc")
        self.config["pre_tokenizer"] = {"type": "Metaspace"}
        with self.assertRaisesRegex(ValueError, "--calibration-ids"):
            self.encode("abc")


if __name__ == "__main__":
    unittest.main()
