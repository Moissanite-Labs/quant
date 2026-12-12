"""Byte-level BPE metadata and tokenization of plain calibration prose."""

from heapq import heappop, heappush
from pathlib import Path
import re
import unicodedata

from ..codecs._validation import load_json_strict, require

_GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
_QWEN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
         r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_LLAMA = _QWEN.replace(r"|\p{N}|", r"|\p{N}{1,3}|")
# SmolLM splits numbers first. Whitespace before a digit ends its segment.
_SMOLLM = _GPT2.replace(r" ?\p{N}+", r"\p{N}").replace(r"(?!\S)", r"(?![^\s0-9])")
_PATTERNS = {"gpt-2": _GPT2, "smollm": _SMOLLM, "qwen2": _QWEN, "llama-bpe": _LLAMA}
_HINT = "unsupported calibration tokenizer or added-token literal, use --calibration-ids"

# GPT-2 assigns bytes without a printable glyph consecutive codepoints from U+0100.
_ESCAPES = {b: chr(256 + i) for i, b in enumerate([*range(33), *range(127, 161), 173])}
_BYTES = tuple(_ESCAPES.get(b, chr(b)) for b in range(256))


def _merge_pairs(model) -> list[tuple[str, str]]:
    """Accept both legacy space-delimited and modern two-string BPE merges."""
    pairs = []
    for item in model["merges"]:
        pair = item.split(" ") if isinstance(item, str) else item
        require(isinstance(pair, list) and len(pair) == 2 and
                all(isinstance(s, str) and s for s in pair), "HF_MERGE", "invalid BPE pair")
        pairs.append((pair[0], pair[1]))
    return pairs


def pre_tokenizer_name(pre, hint="unsupported byte-level pre-tokenizer") -> str:
    """Return the stock GGUF pre-tokenizer matching these HF operations."""
    require(isinstance(pre, dict), "HF_PRE", hint)
    steps = pre.get("pretokenizers", [pre])
    require(("pretokenizers" not in pre or pre.get("type") == "Sequence") and
            isinstance(steps, list) and 1 <= len(steps) <= 2 and
            all(isinstance(s, dict) for s in steps) and steps[-1].get("type") == "ByteLevel"
            and not steps[-1].get("add_prefix_space"), "HF_PRE", hint)
    if steps[-1].get("use_regex", True):
        if len(steps) == 1:
            return "gpt-2"
        require(steps[0] == {"type": "Digits", "individual_digits": True}, "HF_PRE", hint)
        return "smollm"
    split = steps[0]
    pattern = split.get("pattern")
    require(split.get("type") == "Split" and split.get("behavior") == "Isolated"
            and not split.get("invert") and isinstance(pattern, dict)
            and pattern.get("Regex") in (_QWEN, _LLAMA), "HF_PRE", hint)
    return "qwen2" if pattern["Regex"] == _QWEN else "llama-bpe"


def _pieces(text, pattern):
    # Python re lacks Unicode property classes. Match a same-length string
    # retaining ASCII contractions and the category of each non-ASCII character.
    mask = "".join(c if c.isascii() else "x" if c.isalpha() else
                   "0" if unicodedata.category(c)[0] == "N" else
                   "\t" if c.isspace() else "." for c in text)
    regex = pattern.replace(r"\p{L}\p{N}", "A-Za-z0-9")
    regex = regex.replace(r"\p{L}", "[A-Za-z]").replace(r"\p{N}", "[0-9]")
    for match in re.finditer(regex, mask, re.ASCII):
        yield "".join(_BYTES[b] for b in text[match.start():match.end()].encode())


def _merge(word, ranks):
    # Adjacent pairs compete by merge rank, with ties going to the left.
    parts = list(word)
    left = list(range(-1, len(parts) - 1))
    right = list(range(1, len(parts) + 1))
    heap = []

    def offer(i):
        if i >= 0 and right[i] < len(parts):
            rank = ranks.get((parts[i], parts[right[i]]))
            if rank is not None:
                heappush(heap, (rank, i))

    for i in range(len(parts)):
        offer(i)
    while heap:
        rank, i = heappop(heap)
        j = right[i]
        if j == len(parts) or ranks.get((parts[i], parts[j])) != rank:
            continue  # an earlier merge consumed or changed this pair
        parts[i] += parts[j]
        parts[j] = ""
        right[i] = right[j]
        if right[i] < len(parts):
            left[right[i]] = i
        offer(left[i])
        offer(i)
    return filter(None, parts)


def encode_text(root: Path, text: str, limit: int) -> list[int]:
    """Encode at most limit tokens from unformatted UTF-8 calibration prose."""
    require(type(limit) is int and limit > 0, "HF_TEXT", "expected positive token limit")
    tok = load_json_strict(root / "tokenizer.json", allow_symlink=True)
    require(isinstance(tok, dict) and isinstance(tok.get("model"), dict), "HF_TEXT", _HINT)
    model = tok["model"]
    require(model.get("type") == "BPE" and isinstance(model.get("vocab"), dict)
            and isinstance(model.get("merges"), list) and tok.get("normalizer") in (None, {"type": "NFC"})
            and not any(model.get(k) for k in ("byte_fallback", "dropout", "continuing_subword_prefix",
                                               "end_of_word_suffix")), "HF_TEXT", _HINT)
    if tok.get("normalizer"):
        text = unicodedata.normalize("NFC", text)
    added = tok.get("added_tokens", [])
    require(isinstance(added, list) and all(isinstance(t, dict) and isinstance(t.get("content"), str)
            and t["content"] not in text for t in added), "HF_TEXT", _HINT)
    pattern = _PATTERNS[pre_tokenizer_name(tok.get("pre_tokenizer"), _HINT)]
    vocab = model["vocab"]
    ranks = {pair: rank for rank, pair in enumerate(_merge_pairs(model))}
    result = []
    for word in _pieces(text, pattern):
        whole = model.get("ignore_merges") and word in vocab
        for piece in [word] if whole else _merge(word, ranks):
            idx = vocab.get(piece)
            require(type(idx) is int and idx >= 0, "HF_TEXT", "unknown BPE token, use --calibration-ids")
            result.append(idx)
            if len(result) == limit:
                return result
    return result
