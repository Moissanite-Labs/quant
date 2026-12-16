"""Plan a dense Hugging Face checkpoint for stock llama.cpp, without loading its weights."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import math
from pathlib import Path
import re

from ..codecs._validation import load_json_strict, require
from .bpe import _merge_pairs, pre_tokenizer_name
from .writer import Value

# GGUF token types. The on-disk vector is signed INT32.
_NORMAL, _UNKNOWN, _CONTROL, _USER_DEFINED, _UNUSED, _BYTE = range(1, 7)


def matrix_type(key, width, kind, *, q4k_only, embedding_type):
    """Choose an HF matrix format before checking its row alignment."""
    embedding = key == "model.embed_tokens.weight"
    if embedding and embedding_type is not None:
        return embedding_type
    if kind == "Q4_K" and not q4k_only and width % 256 and width % 32 == 0:
        # A tied embedding also supplies the output logits. Preserve more
        # precision for this lookup, which has no input Gram for calibration.
        return "Q8_0" if embedding else "Q4_0"
    return kind


@dataclass(frozen=True)
class RopeSlice:
    """View HF split-half Q/K rows as adjacent rotary pairs, including biases."""

    source: object
    head_dim: int

    @property
    def shape(self):
        return self.source.shape

    @property
    def dtype(self):
        return self.source.dtype

    def read(self, start: int, count: int) -> array:
        width = self.shape[1] if len(self.shape) == 2 else 1
        require(start % width == count % width == 0 and start >= 0 and count >= 0
                and start + count <= width * self.shape[0], "HF_TILE", "expected whole Q/K rows")
        row, end = start // width, (start + count) // width
        result = array("f")
        while row < end:
            base = row - row % self.head_dim
            stop = min(end, base + self.head_dim)
            # Two contiguous reads per head, even when the tile splits a pair.
            lo = (row - base) // 2
            size = ((stop - base + 1) // 2 - lo) * width
            halves = [self.source.read((base + lo + offset) * width, size)
                      for offset in (0, self.head_dim // 2)]
            for i in range(row - base, stop - base):
                j = (i // 2 - lo) * width
                result.extend(halves[i % 2][j:j + width])
            row = stop
        return result


def _positive(value, name, *, integer=True):
    valid = type(value) is int if integer else type(value) in (int, float)
    require(valid and 0 < value < 2**32, "HF_CONFIG", f"invalid {name}")
    return value if integer else float(value)


def llama3_factors(rope: dict, dim: int, theta: float) -> array:
    """Frequency divisors for the wavelength-dependent Llama 3.1/3.2 schedule."""
    factor = _positive(rope.get("factor"), "rope factor", integer=False)
    low = _positive(rope.get("low_freq_factor"), "low_freq_factor", integer=False)
    high = _positive(rope.get("high_freq_factor"), "high_freq_factor", integer=False)
    original = _positive(rope.get("original_max_position_embeddings"), "original context")
    require(high > low, "HF_ROPE", "expected increasing frequency thresholds")
    factors = array("f")
    for i in range(0, dim, 2):
        cycles = original / (math.tau * theta ** (i / dim))
        weight = min(1.0, max(0.0, (cycles - low) / (high - low)))
        factors.append(1 / (weight + (1 - weight) / factor))
    return factors


def _architecture(config):
    require(isinstance(config, dict) and type(config.get("tie_word_embeddings", False)) is bool,
            "HF_CONFIG", "expected a model configuration with boolean weight tying")
    classes = config.get("architectures") or []
    require(isinstance(classes, list) and (not classes or isinstance(classes[0], str)),
            "HF_ARCH", "expected an architecture name")
    family = classes[0].removesuffix("ForCausalLM") if classes else config.get("model_type", "")
    arch = {"llama": "llama", "smollm2": "llama", "mistral": "llama",
            "qwen2": "qwen2", "qwen2.5": "qwen2", "qwen3": "qwen3"}.get(str(family).lower())
    require(arch is not None and config.get("hidden_act", "silu") == "silu",
            "HF_ARCH", f"unsupported dense architecture or activation for {family}")
    hidden = _positive(config.get("hidden_size"), "hidden_size")
    heads = _positive(config.get("num_attention_heads"), "num_attention_heads")
    kv = _positive(config.get("num_key_value_heads", heads), "num_key_value_heads")
    dim = config.get("head_dim")
    if dim is None:
        require(hidden % heads == 0, "HF_CONFIG", "cannot infer head_dim")
        dim = hidden // heads
    dim = _positive(dim, "head_dim")
    require(heads % kv == 0 and dim % 2 == 0, "HF_CONFIG", "invalid GQA or rotary dimensions")
    require(arch != "qwen2" or heads * dim == hidden, "HF_CONFIG", "Qwen2 expects a square Q projection")
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    require(isinstance(rope, dict) and not config.get("rope_interleaved", False)
            and rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 1.0)) == 1.0,
            "HF_ROPE", "expected split-half, full-head RoPE")
    scaling = rope.get("rope_type", rope.get("type", "default"))
    require(scaling in ("default", "linear") or (scaling == "llama3" and arch == "llama"),
            "HF_ROPE", f"unsupported RoPE scaling {scaling}")
    theta = rope.get("rope_theta", config.get("rope_theta", 10000.0))
    fields = {
        "context_length": _positive(config.get("max_position_embeddings"), "max_position_embeddings"),
        "embedding_length": hidden,
        "block_count": _positive(config.get("num_hidden_layers"), "num_hidden_layers"),
        "feed_forward_length": _positive(config.get("intermediate_size"), "intermediate_size"),
        "vocab_size": _positive(config.get("vocab_size"), "vocab_size"),
        "attention.head_count": heads,
        "attention.head_count_kv": kv,
        "attention.key_length": dim,
        "attention.value_length": dim,
        "attention.layer_norm_rms_epsilon": _positive(config.get("rms_norm_eps"), "rms_norm_eps", integer=False),
        "rope.dimension_count": dim,
        "rope.freq_base": _positive(theta, "rope_theta", integer=False),
    }
    if scaling == "linear":
        fields["rope.scaling.type"] = "linear"
        fields["rope.scaling.factor"] = _positive(rope.get("factor"), "rope factor", integer=False)
    window = config.get("sliding_window")
    if window and config.get("use_sliding_window", True):
        window = _positive(window, "sliding_window")
        layers = fields["block_count"]
        layer_types = config.get("layer_types")
        if layer_types is not None:
            require(isinstance(layer_types, list) and len(layer_types) == layers
                    and all(t in ("full_attention", "sliding_attention") for t in layer_types),
                    "HF_CONFIG", "invalid layer_types")
            require(len(set(layer_types)) == 1,
                    "HF_CONFIG", "mixed per-layer attention is unsupported; sliding_window "
                    "must apply to every layer or none")
            if layer_types[0] == "full_attention":
                window = None
        max_window = config.get("max_window_layers")
        if window and max_window is not None:
            require(_positive(max_window, "max_window_layers") == layers,
                    "HF_CONFIG", "mixed per-layer attention is unsupported; max_window_layers "
                    "must equal num_hidden_layers")
        if window:
            fields["attention.sliding_window"] = window
    require(fields["vocab_size"] <= 1 << 20, "HF_CONFIG", "vocabulary exceeds GGUF reader limits")
    return arch, fields, rope if scaling == "llama3" else None


def _vocabulary(tok, options, size, spm):
    vocab = tok["model"]["vocab"]
    tokens, types = [None] * size, [_UNUSED] * size
    for text, idx in vocab.items():
        require(text and type(idx) is int and 0 <= idx < size and tokens[idx] is None,
                "HF_TOKEN", f"invalid or duplicate vocabulary id {idx}")
        tokens[idx] = text
        types[idx] = _BYTE if spm and re.fullmatch("<0x[0-9a-fA-F]{2}>", text) else _NORMAL
    decoder = options.get("added_tokens_decoder") or {}
    require(isinstance(tok.get("added_tokens", []), list) and isinstance(decoder, dict),
            "HF_TOKEN", "invalid added token collection")
    added = list(tok.get("added_tokens", []))
    for key, value in decoder.items():
        require(key.isdecimal() and isinstance(value, dict), "HF_TOKEN", "invalid added token")
        added.append(dict(value, id=int(key)))
    for token in added:
        require(isinstance(token, dict), "HF_TOKEN", "expected an added token object")
        idx, text = token.get("id"), token.get("content")
        require(type(idx) is int and 0 <= idx < size and isinstance(text, str) and text
                and tokens[idx] in (None, text) and vocab.get(text, idx) == idx,
                "HF_TOKEN", f"conflicting added token at {idx}")
        tokens[idx], vocab[text] = text, idx
        control = token.get("special") or (text.startswith("<|") and text.endswith("|>"))
        types[idx] = _CONTROL if control or types[idx] == _CONTROL else _USER_DEFINED
    # Stock llama.cpp always treats this spelling as an end-of-generation
    # control, even when it occurs in the ordinary Qwen BPE vocabulary.
    if "</s>" in vocab:
        types[vocab["</s>"]] = _CONTROL
    for idx, text in enumerate(tokens):
        if text is None:
            tokens[idx] = f"[PAD{idx}]"
            require(tokens[idx] not in vocab, "HF_TOKEN", "vocabulary conflicts with padding")
    return tokens, types, vocab


def _tokenizer(root, config, arch):
    tok = load_json_strict(root / "tokenizer.json", allow_symlink=True)
    options = load_json_strict(root / "tokenizer_config.json", allow_symlink=True)
    require(isinstance(tok, dict) and isinstance(options, dict), "HF_BPE", "expected tokenizer objects")
    model = tok.get("model")
    require(isinstance(model, dict) and model.get("type") == "BPE" and isinstance(model.get("vocab"), dict)
            and isinstance(model.get("merges"), list) and not any(model.get(key) for key in
            ("dropout", "continuing_subword_prefix", "end_of_word_suffix")),
            "HF_BPE", "expected a BPE vocabulary and merges")
    spm = model.get("byte_fallback", False) and (tok.get("decoder") or {}).get("type") == "Sequence"
    size = config["vocab_size"]
    tokens, types, vocab = _vocabulary(tok, options, size, spm)
    merges = [" ".join(pair) for pair in _merge_pairs(model)]
    pre = tok.get("pre_tokenizer") or {}
    name = "qwen2" if arch.startswith("qwen") else "llama-bpe"
    if pre and not spm:
        name = pre_tokenizer_name(pre)
    data = {
        "model": "llama" if spm else "gpt2",
        "pre": "default" if spm else name,
        "tokens": tokens,
        "token_type": Value("INT32", types),
        "merges": Value("STRING", merges),
        "add_bos_token": options.get("add_bos_token", spm),
        "add_eos_token": options.get("add_eos_token", False),
    }
    if spm:
        if pre.get("type") == "Metaspace":
            scheme = pre.get("prepend_scheme", "always")
            require(scheme in ("first", "always", "never"), "HF_PRE", "invalid Metaspace scheme")
            data["metaspace.prepend_scheme"] = scheme
            data["add_space_prefix"] = scheme != "never"
        elif "add_prefix_space" in options:
            data["add_space_prefix"] = options["add_prefix_space"]
        # SentencePiece chooses the highest-scored adjacent pair first.
        # Several pairs can yield the same token. The rank can exceed vocab_size.
        scores = [-float(len(merges))] * size
        for rank, pair in enumerate(merges):
            text = pair.replace(" ", "")
            if text in vocab:
                scores[vocab[text]] = max(scores[vocab[text]], -float(rank))
        data["scores"] = scores
    elif tok.get("normalizer") == {"type": "NFC"}:
        data["normalizer.nfc"] = True
    elif tok.get("normalizer") is not None:
        raise ValueError("unsupported byte-level BPE normalizer")
    _special_tokens(data, tok.get("post_processor") or {}, options, config, vocab, types)
    result = {f"tokenizer.ggml.{k}": v for k, v in data.items()}
    result.update(_chat_templates(root, options))
    return result


def _special_tokens(data, post, options, config, vocab, types):
    # The HF post-processor takes precedence over add_* in tokenizer_config.
    require(isinstance(post, dict), "HF_TOKEN", "invalid post-processor")
    override = {}
    for step in post.get("processors", [post]):
        if step.get("type") == "TemplateProcessing" and step.get("single"):
            single = step["single"]
            for key, entry in (("bos", single[0]), ("eos", single[-1])):
                require(isinstance(entry, dict), "HF_TOKEN", "invalid single-token template")
                special = entry.get("SpecialToken")
                data[f"add_{key}_token"] = special is not None
                if special:
                    override[key] = special["id"]
    for key, field in (("bos", "bos"), ("eos", "eos"), ("pad", "padding"), ("unk", "unknown")):
        text = override.get(key, options.get(f"{key}_token"))
        if isinstance(text, dict):
            text = text.get("content")
        idx = options.get(f"{key}_token_id", config.get(f"{key}_token_id"))
        if text is not None:
            require(isinstance(text, str), "HF_TOKEN", f"invalid {key} token")
            idx = vocab.get(text, -1)
        if isinstance(idx, list) and idx:
            idx = idx[0]
        if idx is not None:
            require(type(idx) is int and 0 <= idx < len(types) and types[idx] != _UNUSED,
                    "HF_TOKEN", f"invalid {key} token")
            data[f"{field}_token_id"] = idx
            if key != "unk":
                types[idx] = _CONTROL
            elif data["model"] == "llama":
                types[idx] = _UNKNOWN
    for key in ("bos", "eos"):
        add = data[f"add_{key}_token"]
        require(type(add) is bool and (not add or f"{key}_token_id" in data),
                "HF_TOKEN", f"invalid add_{key}_token")


def _chat_templates(root, options):
    template = options.get("chat_template")
    if (root / "chat_template.jinja").is_file():
        template = (root / "chat_template.jinja").read_text(encoding="utf-8")
    elif (root / "chat_template.json").is_file():
        template = load_json_strict(root / "chat_template.json", allow_symlink=True).get("chat_template")
    if template is None:
        return {}
    if isinstance(template, str):
        return {"tokenizer.chat_template": template}
    if isinstance(template, list):
        require(all(isinstance(t, dict) and isinstance(t.get("name"), str) for t in template),
                "HF_TEMPLATE", "expected named chat templates")
        template = {t["name"]: t.get("template") for t in template}
    require(isinstance(template, dict), "HF_TEMPLATE", "expected a chat template string or collection")
    result, names = {}, []
    for key, body in template.items():
        name = re.sub(r"[^A-Za-z0-9_]", "_", key)
        require(name and name not in names and isinstance(body, str), "HF_TEMPLATE", "invalid chat template")
        if name == "default":
            result["tokenizer.chat_template"] = body
        else:
            result[f"tokenizer.chat_template.{name}"] = body
            names.append(name)
    if names:
        result["tokenizer.chat_templates"] = names
    return result


def prepare(root: Path, tensors):
    """Return metadata, source-to-GGUF names and layer-ordered lazy source views."""
    config = load_json_strict(root / "config.json", allow_symlink=True)
    arch, fields, scaled_rope = _architecture(config)
    metadata = {"general.architecture": arch, "general.name": root.name or arch}
    metadata.update({f"{arch}.{k}": v for k, v in fields.items()})
    metadata.update(_tokenizer(root, config, arch))
    hidden, ff = fields["embedding_length"], fields["feed_forward_length"]
    dim = fields["rope.dimension_count"]
    q, kv = dim * fields["attention.head_count"], dim * fields["attention.head_count_kv"]
    vocab = fields["vocab_size"]
    names, ordered = {}, {}

    def add(key, target, shape, rotary=False):
        obj = tensors.get(key)
        require(obj is not None and obj.shape == shape and obj.dtype in ("F32", "F16", "BF16"),
                "HF_TENSOR", f"expected {key} with shape {shape}")
        names[key] = target
        ordered[key] = RopeSlice(obj, dim) if rotary else obj

    add("model.embed_tokens.weight", "token_embd.weight", (vocab, hidden))
    if scaled_rope:
        ordered["rope_freqs.weight"] = llama3_factors(scaled_rope, dim, fields["rope.freq_base"])
    for i in range(fields["block_count"]):
        hf = f"model.layers.{i}."
        gguf = f"blk.{i}."
        add(hf + "input_layernorm.weight", gguf + "attn_norm.weight", (hidden,))
        for part, rows in (("q", q), ("k", kv), ("v", kv), ("o", hidden)):
            source = hf + f"self_attn.{part}_proj."
            target = gguf + ("attn_output." if part == "o" else f"attn_{part}.")
            rotary = arch == "llama" and part in ("q", "k")
            add(source + "weight", target + "weight", (rows, q if part == "o" else hidden), rotary)
            if (arch == "llama" or part != "o") and (source + "bias" in tensors or config.get("attention_bias")):
                add(source + "bias", target + "bias", (rows,), rotary)
        if arch == "qwen3":
            for part in ("q", "k"):
                add(hf + f"self_attn.{part}_norm.weight", gguf + f"attn_{part}_norm.weight", (dim,))
        add(hf + "post_attention_layernorm.weight", gguf + "ffn_norm.weight", (hidden,))
        for part in ("gate", "up", "down"):
            shape = (hidden, ff) if part == "down" else (ff, hidden)
            source, target = hf + f"mlp.{part}_proj.", gguf + f"ffn_{part}."
            add(source + "weight", target + "weight", shape)
            if arch == "llama" and (source + "bias" in tensors or config.get("mlp_bias")):
                add(source + "bias", target + "bias", (shape[0],))
    add("model.norm.weight", "output_norm.weight", (hidden,))
    if not config.get("tie_word_embeddings", False):
        add("lm_head.weight", "output.weight", (vocab, hidden))
    if arch == "qwen2" and "lm_head.bias" in tensors:
        add("lm_head.bias", "output.bias", (vocab,))
    extra = set(tensors) - set(names) - {"lm_head.weight"}
    extra = sorted(key for key in extra if not key.endswith(".rotary_emb.inv_freq"))
    require(not extra, "HF_TENSOR", f"unrecognized tensors {extra[:3]}")
    return metadata, names, ordered
