"""Scoped Transformers 5.24 compatibility for pinned Nanbeige causal inference."""
import hashlib
import importlib.machinery
import os
import sys
from pathlib import Path
from types import ModuleType

import torch
import torch.nn.functional as F
import transformers
from torch import nn
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer, StaticCache
from transformers.generation import GenerationMixin

REPO = "Nanbeige/Nanbeige4.3-3B"
REVISION = "1839e48bbb22c1991b1b7ff53122a26d981fc82d"
SOURCE_HASHES = {
    "configuration_nanbeige": "525b87d8d24b971915c0e13d626178a719759b85c2919d3f30ec3f85273d5adb",
    "modeling_nanbeige": "81fb8a49e9ba1f3d4f667b064338b819c20dba62cde80852be892ee938d455bd",
}
CACHE_ROOT = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface") / "hub"
PACKAGE = "_nanbeige43_pinned_v5_24"


class AttentionMaskConverter:
    """Two inference operations used by this revision's v4 mask converter."""

    @staticmethod
    def _ignore_causal_mask_sdpa(attention_mask, inputs_embeds, past_key_values_length):
        query_length = inputs_embeds.shape[1]
        if query_length != 1 and past_key_values_length:
            return attention_mask is None and _native_flash(inputs_embeds)
        if attention_mask is None:
            return True
        return attention_mask.ndim == 2 and bool(torch.all(attention_mask == 1))

    @staticmethod
    def _unmask_unattended(mask, minimum):
        return mask.masked_fill((mask == minimum).all(dim=-1, keepdim=True), 0)


def _native_flash(tensor):
    return tensor.is_cuda and tensor.dtype == torch.float16 and torch.backends.cuda.flash_sdp_enabled()


class LegacyDynamicCache(DynamicCache):
    @classmethod
    def from_legacy_cache(cls, past):
        return cls(ddp_cache_data=past)

    def to_legacy_cache(self):
        return tuple((layer.keys, layer.values) for layer in self.layers)


def _select_cache(cache, past_key_values):
    if cache is not None and past_key_values is not None and cache is not past_key_values:
        raise RuntimeError("Supply one cache object through cache or past_key_values.")
    result = cache if cache is not None else past_key_values
    if isinstance(result, StaticCache):
        raise RuntimeError("Use DynamicCache or allocate_append_cache for DualLoop inference.")
    return result


def _prepare_generation(self, input_ids, next_sequence_length=None, cache=None,
                        attention_mask=None, inputs_embeds=None, is_first_iteration=False, **kwargs):
    cache = _select_cache(cache, kwargs.pop("past_key_values", None))
    kwargs.pop("cache_position", None)  # Forward derives positions from the logical cache.
    return GenerationMixin.prepare_inputs_for_generation(
        self, input_ids, next_sequence_length=next_sequence_length, cache=cache,
        attention_mask=attention_mask, inputs_embeds=inputs_embeds,
        is_first_iteration=is_first_iteration, **kwargs,
    )


def _replace(source, old, new, count=1):
    if source.count(old) != count:
        raise RuntimeError(f"Unexpected occurrence count for pinned source fragment {old!r}.")
    return source.replace(old, new)


def _adapt_model(source):
    source = _replace(source, "from transformers.modeling_attn_mask_utils import AttentionMaskConverter\n", "")
    source = _replace(source, "from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS\n", "")
    source = _replace(source, "ALL_LAYERNORM_LAYERS.append(NanbeigeRMSNorm)\n", "")
    source = _replace(
        source, "    def forward(self, hidden_states):\n        input_dtype = hidden_states.dtype",
        "    def forward(self, hidden_states):\n"
        "        if (hidden_states.is_cuda and hidden_states.dtype == self.weight.dtype == torch.float16\n"
        "                and hidden_states.is_contiguous() and self.weight.is_contiguous()\n"
        "                and not torch.is_grad_enabled()\n"
        "                and 0 < hidden_states.numel() <= 8 * hidden_states.shape[-1]):\n"
        "            from triton_w4a16_gemv import decode_rms_norm\n\n"
        "            return decode_rms_norm(hidden_states, self.weight, self.variance_epsilon)\n"
        "        input_dtype = hidden_states.dtype",
    )
    source = _replace(source, "self.config.use_return_dict", "self.config.return_dict", count=4)
    source = _replace(source, "    _supports_flash_attn_2 = True", "    _supports_flash_attn = True")
    source = _replace(source, '    _tied_weights_keys = ["lm_head.weight"]',
                      '    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}')
    source = _replace(source, "past_key_values=next_cache,", "cache=next_cache,")
    source = _replace(source, "past_key_values=outputs.past_key_values,", "cache=outputs.cache,")
    source = _replace(source, "past_key_values=transformer_outputs.past_key_values,", "cache=transformer_outputs.cache,")
    source = _replace(source, "else past_seen_tokens + sequence_length + 1", "else past_seen_tokens + sequence_length")
    source = _replace(source, "            use_top_left_mask=self._flash_attn_uses_top_left_mask,",
                      '            use_top_left_mask=self._flash_attn_uses_top_left_mask,\n'
                      '            attn_implementation="flash_attention_2",')
    source = _replace(source, "        **kwargs,\n    ) -> Union[Tuple, BaseModelOutputWithPast]:",
                      "        cache=None,\n        **kwargs,\n    ) -> Union[Tuple, BaseModelOutputWithPast]:")
    source = _replace(source, "        # Determine loop configuration",
                      "        past_key_values = _select_cache(cache, past_key_values) if use_cache else None\n\n"
                      "        # Determine loop configuration")
    source = _replace(source, "        logits_to_keep: Union[int, torch.Tensor] = 0,",
                      "        logits_to_keep: Union[int, torch.Tensor] = 0,\n        cache=None,")
    source = _replace(source, "        # decoder outputs consists of",
                      "        past_key_values = _select_cache(cache, past_key_values) if use_cache is not False else None\n\n"
                      "        # decoder outputs consists of")
    source = _replace(source, "                    if hasattr(DynamicCache, \"from_legacy_cache\"):",
                      "                    if hasattr(LegacyDynamicCache, \"from_legacy_cache\"):")
    source = _replace(source, "DynamicCache.from_legacy_cache(past_key_values)",
                      "LegacyDynamicCache.from_legacy_cache(past_key_values)")
    start = source.index("    def _setup_cache(")
    end = source.index("NANBEIGE_INPUTS_DOCSTRING =", start)
    # v4 created a separate StaticCache on each physical attention module.
    source = (source[:start] + "    def _setup_cache(self, *args, **kwargs):\n"
              '        raise RuntimeError("Use DynamicCache or allocate_append_cache for DualLoop inference.")\n\n\n'
              + source[end:])
    start = source.index("class NanbeigeSdpaAttention(")
    end = source.index("class NanbeigeLoopAttention(", start)
    sdpa = source[start:end]
    sdpa = _replace(
        sdpa,
        "        key_states = repeat_kv(key_states, self.num_key_value_groups)\n"
        "        value_states = repeat_kv(value_states, self.num_key_value_groups)",
        "        native_gqa = attention_mask is None and _native_flash(query_states)\n"
        "        if not native_gqa:\n"
        "            key_states = repeat_kv(key_states, self.num_key_value_groups)\n"
        "            value_states = repeat_kv(value_states, self.num_key_value_groups)",
    )
    sdpa = _replace(sdpa, "            is_causal=use_is_causal,",
                    "            is_causal=use_is_causal,\n            enable_gqa=native_gqa,")
    source = source[:start] + sdpa + source[end:]
    # Delegating to 5.24 also handles its next_sequence_length and first-iteration conventions.
    start = source.index("    def prepare_inputs_for_generation(")
    end = source.index("    @staticmethod\n    def _reorder_cache", start)
    return source[:start] + "    prepare_inputs_for_generation = _prepare_generation\n\n" + source[end:]


def default_snapshot():
    return CACHE_ROOT / f"models--{REPO.replace('/', '--')}" / "snapshots" / REVISION


def load_nanbeige(snapshot=None):
    """Return the adapted module. Upstream files and Transformers imports stay intact."""
    if transformers.__version__ != "5.24.0":
        raise RuntimeError(f"Expected Transformers 5.24.0, got {transformers.__version__}.")
    model_name = f"{PACKAGE}.modeling_nanbeige"
    if model_name in sys.modules:
        return sys.modules[model_name]

    snapshot = default_snapshot() if snapshot is None else snapshot
    package = ModuleType(PACKAGE)
    package.__path__ = [str(snapshot)]
    package.__spec__ = importlib.machinery.ModuleSpec(PACKAGE, loader=None, is_package=True)
    sys.modules[PACKAGE] = package
    try:
        for name, expected_hash in SOURCE_HASHES.items():
            path = snapshot / f"{name}.py"
            if not path.is_file():
                raise FileNotFoundError(f"Stage the pinned Nanbeige Python sources in {snapshot}.")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected_hash:
                raise RuntimeError(f"Pinned Nanbeige source hash mismatch at {path}.")
            source = raw.decode()
            module = ModuleType(f"{PACKAGE}.{name}")
            module.__file__ = str(path)
            module.__package__ = PACKAGE
            if name == "configuration_nanbeige":
                # Preserve Nanbeige's existing RoPE schema and avoid the v5 deprecated setter.
                source = _replace(source, '    model_type = "nanbeige"',
                                  '    model_type = "nanbeige"\n    rope_scaling = None')
            else:
                source = _adapt_model(source)
                module.__dict__.update(
                    AttentionMaskConverter=AttentionMaskConverter, LegacyDynamicCache=LegacyDynamicCache,
                    _select_cache=_select_cache, _prepare_generation=_prepare_generation,
                    _native_flash=_native_flash,
                )
            sys.modules[module.__name__] = module
            exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
            setattr(package, name, module)
    except BaseException:
        for name in SOURCE_HASHES:
            sys.modules.pop(f"{PACKAGE}.{name}", None)
        sys.modules.pop(PACKAGE, None)
        raise
    return sys.modules[model_name]


class AppendLayer(DynamicLayer):
    """Preallocated inference KV storage with a dynamically visible prefix."""

    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity

    def update(self, key_states, value_states, *args, **kwargs):
        start = self.get_seq_length()
        end = start + key_states.shape[-2]
        if end > self.capacity:
            raise RuntimeError(f"KV capacity {self.capacity} exceeded by length {end}.")
        if not self.is_initialized:
            shape = (*key_states.shape[:-2], self.capacity, key_states.shape[-1])
            self.key_storage = key_states.new_empty(shape)
            self.value_storage = value_states.new_empty(shape)
            self.is_initialized = True
        self.key_storage[..., start:end, :].copy_(key_states)
        self.value_storage[..., start:end, :].copy_(value_states)
        self.keys = self.key_storage[..., :end, :]
        self.values = self.value_storage[..., :end, :]
        return self.keys, self.values


def allocate_append_cache(config, capacity):
    """Build an append-only cache for direct inference, with one slot per logical layer."""
    if capacity < 1:
        raise RuntimeError("KV capacity must be positive.")
    loops = len(config.loop_loss_weights) + 1 if config.loop_loss_weights else config.num_loops
    return Cache(layers=[AppendLayer(capacity) for _ in range(config.num_hidden_layers * loops)])


class W4A16Linear(nn.Module):
    """Symmetric [-7, 7] group-128 weights, two signed nibbles per byte, FP16 scales."""

    group_size = 128
    chunk_rows = 256

    def __init__(self, packed, scales, bias=None):
        super().__init__()
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", bias)

    @staticmethod
    def pack(codes):
        codes = codes.to(torch.uint8) & 15
        return codes[..., 0::2] | (codes[..., 1::2] << 4)

    @staticmethod
    def unpack(packed):
        nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
        # Convert to signed nibbles with two's-complement offset.
        return ((nibbles ^ 8).to(torch.int8) - 8)

    @classmethod
    @torch.no_grad()
    def from_weight(cls, weight, bias=None):
        if weight.ndim != 2 or weight.shape[1] % cls.group_size:
            raise RuntimeError("W4A16 requires a 2D matrix with complete 128-column groups.")
        rows, cols = weight.shape
        packed = torch.empty((rows, cols // 2), dtype=torch.uint8, device=weight.device)
        scales = torch.empty((rows, cols // cls.group_size), dtype=torch.float16, device=weight.device)
        for start in range(0, rows, cls.chunk_rows):
            stop = min(start + cls.chunk_rows, rows)
            groups = weight[start:stop].float().reshape(stop - start, -1, cls.group_size)
            maxima = groups.abs().amax(dim=-1)
            scale = (maxima / 7).clamp_min(2.0 ** -24).half()
            scale = torch.where(maxima == 0, 1.0, scale)
            codes = (groups / scale.float().unsqueeze(-1)).round().clamp_(-7, 7).to(torch.int8)
            packed[start:stop].copy_(cls.pack(codes).flatten(1))
            scales[start:stop].copy_(scale)
        return cls(packed, scales, None if bias is None else bias.detach())

    def dequantize(self, dtype, start=0, stop=None):
        scales = self.scales[start:stop]
        codes = self.unpack(self.packed[start:stop]).reshape(*scales.shape, self.group_size)
        return (codes.to(dtype) * scales.to(dtype).unsqueeze(-1)).flatten(1)

    def forward(self, x):
        if x.is_cuda:
            from triton_w4a16_gemv import w4a16_linear

            return w4a16_linear(x, self.packed, self.scales, self.bias)
        return self.forward_reference(x)

    def forward_reference(self, x):
        # Bound unpack scratch to one projection. PyTorch dispatches the A16 GEMM.
        weight = x.new_empty((self.packed.shape[0], 2 * self.packed.shape[1]))
        for start in range(0, weight.shape[0], self.chunk_rows):
            stop = min(start + self.chunk_rows, weight.shape[0])
            weight[start:stop].copy_(self.dequantize(x.dtype, start, stop))
        return F.linear(x, weight, self.bias)


def drift_ratio(first, second):
    first, second = first.float(), second.float()
    return (torch.linalg.vector_norm(second - first)
            / torch.linalg.vector_norm(first).clamp_min(torch.finfo(first.dtype).tiny))
