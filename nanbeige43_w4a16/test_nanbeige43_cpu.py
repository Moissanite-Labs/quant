"""Synthetic CPU coverage of the pinned model and the streamed benchmark path."""
import json
import logging
import os
from pathlib import Path
import sys
import tempfile

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("Set CUDA_VISIBLE_DEVICES to an empty string for this CPU test.")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from safetensors.torch import save_file
from transformers.cache_utils import DynamicCache

from nanbeige43_compat_shim import W4A16Linear, allocate_append_cache, drift_ratio, load_nanbeige
from run_nanbeige43_rtx3080 import default_snapshot, integrate_power, load_streamed, q115_probe, read_json
from triton_w4a16_gemv import GROUP_SIZE


PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def model_config(upstream, **kwargs):
    return upstream.NanbeigeConfig(
        hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_loops=2,
        num_attention_heads=8, num_key_value_heads=2, vocab_size=256,
        attn_implementation="sdpa", **kwargs,
    )


def check_cache(model, tokens, cache, use_mask=True):
    expected = model(tokens, use_cache=False).logits
    mask = torch.ones_like(tokens)
    start = 0
    chunks = []
    identities = None
    for end in (4, 6, 7, 8, 9):
        out = model(tokens[:, start:end], attention_mask=mask[:, :end] if use_mask else None,
                    past_key_values=cache, use_cache=True)
        if cache is not None:
            require(out.cache is cache, "Cache object changed during decoding.")
        cache = out.cache
        require(len(cache.layers) == 4, "Expected four logical KV slots.")
        for i, layer in enumerate(cache.layers):
            require(layer.keys.shape == (1, 2, end, 16), f"Unexpected K shape in slot {i}.")
            require(layer.values.shape == layer.keys.shape, f"Unexpected V shape in slot {i}.")
            require(cache.get_seq_length(i) == end, f"Incorrect length in slot {i}.")
        pointers = [layer.keys.data_ptr() for layer in cache.layers]
        require(len(set(pointers)) == 4, "Logical KV slots alias.")
        require(not torch.equal(cache.layers[0].keys, cache.layers[2].keys),
                "Pass 1 and pass 2 unexpected K equality.")
        if hasattr(cache.layers[0], "key_storage"):
            identities = pointers if identities is None else identities
            require(pointers == identities, "Preallocated KV storage moved during append.")
        chunks.append(out.logits)
        start = end
    error = (torch.cat(chunks, dim=1) - expected).abs().max().item()
    require(error < 1e-4, f"Cached logits diverged by {error:g}.")
    if hasattr(cache.layers[0], "key_storage"):
        cache.crop(-3)
        require(all(cache.get_seq_length(i) == 6 for i in range(4)), "Cache crop did not rewind both passes.")
        replay = model(tokens[:, 6:], past_key_values=cache, use_cache=True).logits
        require((replay - expected[:, 6:]).abs().max().item() < 1e-4,
                "Replaying a cropped suffix changed cached logits.")
        require([layer.keys.data_ptr() for layer in cache.layers] == identities,
                "Replaying a suffix reallocated KV storage.")
    return error


def check_weight_sharing(model, tokens):
    calls, passes, handles = [], [], []
    for layer in model.model.layers:
        handles.append(layer.register_forward_pre_hook(
            lambda block, _args: calls.append((id(block), tuple(p.data_ptr() for p in block.parameters())))
        ))
    handles.append(model.model.norm.register_forward_hook(lambda _m, _a, value: passes.append(value.clone())))
    try:
        model(tokens, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    require(len(calls) == 4 and calls[:2] == calls[2:] and calls[0] != calls[1],
            "The two traversals must call the same two modules and parameter storage.")
    require(len(passes) == 2, "Expected two post-pass RMSNorm outputs.")
    ratio = drift_ratio(*passes).item()
    require(0 < ratio < 2, f"Unexpected normalized pass drift {ratio}.")
    probe = q115_probe(*passes)
    require(probe["r_stick_scalar_null"]["reference_even_fixed_codes"] == [-2, -1, 0, 1, 2],
            "Incorrect Q1.15 nearest-even fixed codes for q=0.8.")
    require(probe["r_stick_scalar_null"]["reference_trunc_fixed_codes"] == [0],
            "Incorrect Q1.15 truncation fixed codes for q=0.8.")
    require(probe["r_stick_scalar_null"]["nonzero_trunc_hits"] == 0,
            "Nonzero truncation stick for positive q < 1.")
    return ratio


def check_kernel_layout():
    cfg = load_nanbeige().NanbeigeConfig(**read_json(default_snapshot() / "config.json"))
    require(W4A16Linear.group_size == GROUP_SIZE == 128, "Group metadata differs.")
    with torch.device("meta"):
        layer = load_nanbeige().NanbeigeForCausalLM(cfg).model.layers[0]
    shapes = {name: list(layer.get_submodule(name).weight.shape) for name in PROJECTIONS}
    require(all(k % GROUP_SIZE == 0 for _, k in shapes.values()), "Incomplete checkpoint group.")
    codes = torch.arange(-8, 8, dtype=torch.int8).repeat(2, 8)
    packed = W4A16Linear.pack(codes)
    require(packed.dtype == torch.uint8 and packed.is_contiguous() and packed.shape == (2, 64),
            "Invalid uint8 packed layout.")
    require(packed[0, :8].tolist() == [0x98, 0xBA, 0xDC, 0xFE, 0x10, 0x32, 0x54, 0x76],
            "Packed nibble order differs.")
    require(torch.equal(W4A16Linear.unpack(packed), codes), "Signed nibbles failed round trip.")
    grid = codes.clamp_min(-7).half().repeat(1, 2) / 8
    layer = W4A16Linear.from_weight(grid)
    require(layer.scales.dtype == torch.float16 and layer.scales.shape == (2, 2)
            and layer.scales.is_contiguous() and torch.equal(layer.dequantize(torch.float16), grid),
            "Group scales or dequantization differ.")
    require(cfg.num_hidden_layers == 22 and cfg.num_loops == 2, "Expected 22 layers and two passes.")
    return shapes


def check_w4():
    codes = torch.arange(-8, 8, dtype=torch.int8).repeat(16).view(1, 256)
    packed = W4A16Linear.pack(codes)
    require(torch.equal(W4A16Linear.unpack(packed), codes), "INT4 codes did not round-trip exactly.")
    require(packed[0, 0].item() == 0x98, "Packing low/high nibble order changed.")
    grid = (torch.arange(-7, 8).repeat(26)[:384].view(3, 128) / 8).half()
    exact = W4A16Linear.from_weight(grid)
    require(torch.equal(exact.dequantize(torch.float16), grid), "On-grid weights did not reconstruct exactly.")
    zeros = W4A16Linear.from_weight(torch.zeros(3, 128))
    require(torch.count_nonzero(zeros.dequantize(torch.float16)) == 0, "Zero weights changed.")
    weight = torch.randn(530, 256) * .1
    layer = W4A16Linear.from_weight(weight, torch.zeros(530, dtype=torch.float16))
    error = (layer.dequantize(torch.float32) - weight).abs().reshape(530, 2, 128)
    bound = layer.scales.float().unsqueeze(-1) * 0.502
    require(torch.all(error <= bound), "W4 error exceeded half a group step plus FP16 scale rounding.")
    x = torch.randn(2, 3, 256, dtype=torch.float16)
    expected = torch.nn.functional.linear(x, layer.dequantize(x.dtype), layer.bias)
    require(torch.equal(layer(x), expected), "W4A16 forward differs from the reconstructed linear.")
    return error.max().item()


def check_streamer(upstream, model, tokens):
    with tempfile.TemporaryDirectory(prefix="nanbeige43_cpu_fixture_", dir="/tmp") as folder:
        directory = Path(folder)
        index = {}
        shards = [{}, {}]
        for i, (name, parameter) in enumerate(model.named_parameters()):
            filename = f"fixture-{i % 2}.safetensors"
            index[name] = filename
            shards[i % 2][name] = parameter.to(torch.bfloat16)
        for i, tensors in enumerate(shards):
            save_file(tensors, directory / f"fixture-{i}.safetensors")
        streamed = load_streamed(directory, index, model_config(upstream), torch.device("cpu"))
        require(sum(isinstance(m, W4A16Linear) for m in streamed.modules()) == 14,
                "Expected exactly 14 packed projections in the tiny streamed model.")
        expected_head = model.lm_head.weight.bfloat16().half()
        require(torch.equal(streamed.lm_head.weight, expected_head), "Streamed untied vocab head changed.")
        require(torch.isfinite(streamed(tokens, use_cache=False).logits).all(), "Streamed logits were nonfinite.")


def check_generation(model, tokens):
    out = model(tokens[:, :4], use_cache=True)
    legacy = tuple((layer.keys, layer.values) for layer in out.cache.layers)
    legacy_out = model(tokens[:, 4:5], past_key_values=legacy, use_cache=True).cache
    require(isinstance(legacy_out, tuple) and len(legacy_out) == 4,
            "Legacy tuple round trip lost logical slots.")
    require(legacy_out[3][0].shape[-2] == 5, "Legacy input did not extend the last logical slot.")
    # GenerationMixin's public entry point uses the v5 cache kwarg and output field.
    prefix = tokens[:, :4]
    expected = prefix.clone()
    for _ in range(3):
        next_token = model(expected, use_cache=False, logits_to_keep=1).logits.argmax(-1)
        expected = torch.cat((expected, next_token), dim=-1)
    actual = model.generate(prefix, attention_mask=torch.ones_like(prefix), max_new_tokens=3)
    require(torch.equal(actual, expected), "5.24 generate differs from manual greedy decoding.")


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(43128)
    upstream = load_nanbeige()
    require("transformers.modeling_attn_mask_utils" not in sys.modules,
            "Compatibility symbols leaked into the Transformers namespace.")
    model = upstream.NanbeigeForCausalLM(model_config(upstream, eos_token_id=None)).eval()
    tokens = torch.tensor([[3, 7, 11, 15, 19, 23, 27, 31, 35]])
    errors = {
        "implicit_dynamic": check_cache(model, tokens, None),
        "config_dynamic": check_cache(model, tokens, DynamicCache(config=model.config)),
        "preallocated": check_cache(model, tokens, allocate_append_cache(model.config, tokens.shape[1]),
                                    use_mask=False),
    }
    require(integrate_power([(0, 10), (2, 20), (4, 30)], 1, 3) == 40,
            "NVML power integration failed the linear-ramp fixture.")
    check_generation(model, tokens)
    ratio = check_weight_sharing(model, tokens)
    w4_error = check_w4()
    check_streamer(upstream, model, tokens)
    print(json.dumps({
        "status": "PASS", "physical_layers": 2, "logical_kv_slots": 4, "gqa": "8Q/2KV",
        "max_abs_logit_error": max(errors.values()), "cache_errors": errors,
        "pass2_drift_over_pass1_norm": ratio, "exact_layer_weight_sharing": True,
        "w4_exact_round_trip": True, "w4_max_abs_error": w4_error,
        "kernel_projection_shapes": check_kernel_layout(),
        "v5_generate_and_legacy_tuple": "PASS", "synthetic_safetensors_stream": "PASS",
        "q115_scalar_null_and_power_integration": "PASS",
    }, sort_keys=True))


if __name__ == "__main__":
    class RejectWarnings(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.WARNING:
                raise RuntimeError(f"Unexpected library warning: {record.getMessage()}")

    logging.getLogger("transformers").addHandler(RejectWarnings())
    main()
