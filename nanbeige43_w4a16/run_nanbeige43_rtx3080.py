"""Pinned batch-one W4A16 benchmark. --dry-run has no accelerator or network path."""
import argparse
import ctypes as c
import ctypes.util
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nanbeige43_compat_shim import (
    CACHE_ROOT, REPO, REVISION, SOURCE_HASHES, W4A16Linear, allocate_append_cache,
    default_snapshot, drift_ratio, load_nanbeige, torch,
)

GIB = 1 << 30
MIB = 1 << 20
CONTEXT = 8192
VRAM_TARGET = int(5.5 * GIB)
INPUT_SIZES = {
    "config.json": 1063,
    "model.safetensors.index.json": 16519,
    "model-00001-of-00002.safetensors": 4998795368,
    "model-00002-of-00002.safetensors": 3340829360,
    "tokenizer.json": 18450979,
    "tokenizer_config.json": 11088,
    "special_tokens_map.json": 623,
    "added_tokens.json": 174,
    "configuration_nanbeige.py": 10326,
    "modeling_nanbeige.py": 90129,
}
INPUT_HASHES = {
    "config.json":
        "350d5eb349adc6b8c55d9cea729680357742bca0f272436e69d13fa6d7c5393d",
    "model.safetensors.index.json":
        "736e328f9f487891967582308f0f3fa79e9115447dbead79e0d9342ee630486c",
    "tokenizer_config.json":
        "e4aeed7be22ab77857e9ceb8e99b3ac5c5156660622269dd44363f8932eaa69d",
    "model-00001-of-00002.safetensors":
        "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f",
    "model-00002-of-00002.safetensors":
        "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405",
    "tokenizer.json":
        "1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f",
    **{f"{name}.py": digest for name, digest in SOURCE_HASHES.items()},
}
PASSKEY = "729184"
BASELINE = {
    "implementation": "naive PyTorch W4A16",
    "prefill_tok_s": 410.27333094757165,
    "decode_tok_s": 1.919730157814421,
    "nvml_peak_used_bytes": 5961351168,
    "torch_peak_allocated_bytes": 5405029376,
    "pass_drift_ratio": 6.594191074371338,
}


def read_json(path):
    return json.loads(path.read_text())


def snapshot_status(path):
    result = {}
    for name, expected_size in INPUT_SIZES.items():
        file = path / name
        actual = file.stat().st_size if file.is_file() else None
        result[name] = {"expected_bytes": expected_size, "local_bytes": actual,
                        "ok": actual == expected_size}
    return result


def verify_hash(path, name):
    with (path / name).open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != INPUT_HASHES[name]:
        raise RuntimeError(f"Staged {name} failed pinned SHA-256 verification.")


def stage_snapshot(args, snapshot):
    if args.download:
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(
            REPO, revision=REVISION, allow_patterns=list(INPUT_SIZES), cache_dir=CACHE_ROOT,
        ))
    bad = [name for name, status in snapshot_status(snapshot).items() if not status["ok"]]
    if bad:
        raise RuntimeError(f"Missing or wrong-sized files under {snapshot}: {', '.join(bad)}. "
                           "Use --download to stage the pinned files in the HF cache.")
    for name in INPUT_HASHES:
        if args.snapshot or not name.endswith(".safetensors"):
            verify_hash(snapshot, name)
    return snapshot


@torch.no_grad()
def load_streamed(snapshot, index, config, device, *, quantize_lm_head=False):
    """Instantiate on meta and transfer one CPU-mapped BF16 tensor at a time."""
    from safetensors import safe_open
    from torch import nn

    if config.pretraining_tp != 1 or config.tie_word_embeddings:
        raise RuntimeError("Streaming expects independent vocab matrices and pretraining_tp=1.")
    upstream = load_nanbeige()
    with torch.device("meta"):
        model = upstream.NanbeigeForCausalLM(config)
    params = dict(model.named_parameters())
    if set(params) != set(index):
        raise RuntimeError(f"Checkpoint key mismatch: {sorted(set(params) ^ set(index))}")
    with ExitStack() as stack:
        shards = {}
        for name in sorted(set(index.values())):
            if name != Path(name).name:
                raise RuntimeError(f"Invalid shard filename: {name}")
            shards[name] = stack.enter_context(safe_open(snapshot / name, framework="pt", device="cpu"))
            if set(shards[name].keys()) != {key for key in index if index[key] == name}:
                raise RuntimeError(f"Shard keys differ from index: {name}")
        # Parameter iteration follows physical layer order, even when a shard boundary splits a layer.
        for name, parameter in params.items():
            path, leaf = name.rsplit(".", 1)
            module = model.get_submodule(path)
            weight = shards[index[name]].get_tensor(name)
            if weight.shape != parameter.shape or weight.dtype != torch.bfloat16:
                raise RuntimeError(f"Unexpected shape or dtype for {name}: {weight.shape}, {weight.dtype}")
            if isinstance(module, nn.Linear) and (path.startswith("model.layers.")
                                                  or (path == "lm_head" and quantize_lm_head)):
                if leaf != "weight" or module.bias is not None:
                    raise RuntimeError(f"Expected a bias-free block projection: {path}")
                model.set_submodule(path, W4A16Linear.from_weight(weight).to(device))
            else:
                setattr(module, leaf, nn.Parameter(weight.to(device=device, dtype=torch.float16),
                                                   requires_grad=False))
            del weight
    for layer in model.model.layers:
        rope = layer.self_attn.rotary_emb
        rope.inv_freq = rope._compute_inv_freq(device=device)
    if any(p.is_meta for p in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Streamed model contains an unmaterialized tensor.")
    return model.eval()


class MemoryInfo(c.Structure):
    _fields_ = [("total", c.c_ulonglong), ("free", c.c_ulonglong), ("used", c.c_ulonglong)]


class Nvml:
    def __enter__(self):
        self.lib = c.CDLL("libnvidia-ml.so.1")
        self.check("nvmlInit_v2")
        return self

    def __exit__(self, *_error):
        self.check("nvmlShutdown")

    def check(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name} returned NVML error {rc}.")

    def device(self, index=None, uuid=None):
        self.handle = c.c_void_p()
        if uuid is None:
            self.check("nvmlDeviceGetHandleByIndex_v2", c.c_uint(index), c.byref(self.handle))
        else:
            self.check("nvmlDeviceGetHandleByUUID", c.c_char_p(uuid.encode()), c.byref(self.handle))
        return self

    def uuid(self):
        result = c.create_string_buffer(96)
        self.check("nvmlDeviceGetUUID", self.handle, result, c.c_uint(len(result)))
        return result.value.decode()

    def memory(self):
        result = MemoryInfo()
        self.check("nvmlDeviceGetMemoryInfo", self.handle, c.byref(result))
        return result

    def power_w(self):
        result = c.c_uint()
        self.check("nvmlDeviceGetPowerUsage", self.handle, c.byref(result))
        return result.value / 1000

    def energy_j(self):
        result = c.c_ulonglong()
        rc = self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, c.byref(result))
        if rc == 3:  # NVML_ERROR_NOT_SUPPORTED
            return None
        if rc:
            raise RuntimeError(f"NVML energy counter returned error {rc}.")
        return result.value / 1000


def make_prompt(tokenizer, prompt_tokens):
    filler = tokenizer.encode(
        " The field notes describe changing winds, low clouds, and rain along the coast.",
        add_special_tokens=False,
    )
    if not filler:
        raise RuntimeError("Filler did not tokenize.")
    # Three tokenized spans preserve the chat delimiters around an exactly sized filler block.
    marker = "NANBEIGE_FILLER_MARKER"
    content = (
        f"Remember the passkey {PASSKEY}. It is the only passkey in this document.\n"
        f"{marker}\nWhat is the passkey from the start of this document? Output only the six digits."
    )
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix, suffix = template.split(marker)
    prefix = tokenizer.encode(prefix, add_special_tokens=False)
    suffix = tokenizer.encode(suffix, add_special_tokens=False)
    count = prompt_tokens - len(prefix) - len(suffix)
    if count < 1:
        raise RuntimeError("Prompt budget is too small for the passkey and chat delimiters.")
    return prefix + (filler * math.ceil(count / len(filler)))[:count] + suffix


def q115_probe(first, second):
    """Probe observed pass drift and a scalar rounding null over contractive projection fits."""
    import torch.nn.functional as F

    first, second = first.float(), second.float()
    # One common power-of-two scale preserves inter-pass amplitude. Q1.15 is signed.
    max_abs = max(first.abs().amax().item(), second.abs().amax().item(), 1e-9)
    scale = 2.0 ** math.ceil(math.log2(max_abs))
    code_a, code_b = first / scale * 32768, second / scale * 32768
    nearest_a, nearest_b = code_a.round().clamp(-32768, 32767), code_b.round().clamp(-32768, 32767)
    trunc_a, trunc_b = code_a.trunc().clamp(-32768, 32767), code_b.trunc().clamp(-32768, 32767)
    delta_a, delta_b = nearest_b - nearest_a, trunc_b - trunc_a

    # Fit q component-wise by projecting pass 2 onto pass 1 over sampled token rows.
    # Only strictly contractive positive coefficients are eligible for the scalar null.
    denom = first.square().sum(dim=-1)
    q = (first * second).sum(dim=-1) / denom.clamp_min(1e-12)
    eligible = q[(0 < q) & (q < 1)].double().unsqueeze(-1)
    codes = torch.arange(-32, 33, dtype=torch.float64, device=first.device)
    product = eligible * codes
    nonzero = codes.ne(0)
    hits_even = product.round().eq(codes) & nonzero
    hits_trunc = product.trunc().eq(codes) & nonzero
    reference = torch.arange(-2, 3, dtype=torch.float64, device=first.device)
    return {
        "drift_ratio": drift_ratio(first, second).item(),
        "mean_pass_cosine": F.cosine_similarity(first, second, dim=-1).mean().item(),
        "q115_even_drift_ratio": drift_ratio(nearest_a, nearest_b).item(),
        "q115_trunc_drift_ratio": drift_ratio(trunc_a, trunc_b).item(),
        "q115_delta_rounding_disagreement": delta_a.ne(delta_b).float().mean().item(),
        "q115_shared_scale": scale,
        "q115_code_saturations": (code_a.round().abs().gt(32767) & code_a.round().ne(-32768)).sum().item()
                                 + (code_b.round().abs().gt(32767) & code_b.round().ne(-32768)).sum().item(),
        "r_stick_scalar_null": {
            "fit": "per-token projection of pass 2 on pass 1",
            "eligible_tokens": eligible.numel(), "sampled_tokens": q.numel(),
            "probe_radius_codes": 32,
            "max_fixed_radius_even_codes": (hits_even * codes.abs()).amax().item() if eligible.numel() else None,
            "max_fixed_radius_trunc_codes": (hits_trunc * codes.abs()).amax().item() if eligible.numel() else None,
            "nonzero_even_hits": hits_even.sum().item(), "nonzero_trunc_hits": hits_trunc.sum().item(),
            "reference_q": 0.8,
            "reference_even_fixed_codes": reference[(reference * .8).round().eq(reference)].tolist(),
            "reference_trunc_fixed_codes": reference[(reference * .8).trunc().eq(reference)].tolist(),
        },
    }


def memory_breakdown(model, cache):
    named = dict(model.named_parameters())
    head = model.lm_head
    packed = [module for module in model.model.modules() if isinstance(module, W4A16Linear)]
    counts = {
        "block_packed_weight_bytes": sum(module.packed.nbytes for module in packed),
        "block_group_scale_bytes": sum(module.scales.nbytes for module in packed),
        "embed_tokens_bytes": named["model.embed_tokens.weight"].nbytes,
        "lm_head_bytes": sum(t.nbytes for t in (*head.parameters(), *head.buffers())),
        "other_model_tensor_bytes": sum(t.nbytes for name, t in named.items()
                                        if name not in ("lm_head.weight", "model.embed_tokens.weight"))
                                    + sum(t.nbytes for name, t in model.named_buffers()
                                          if not name.endswith((".packed", ".scales"))),
        "kv_storage_bytes": sum(layer.key_storage.nbytes + layer.value_storage.nbytes
                                for layer in cache.layers),
    }
    counts["resident_tensor_total_bytes"] = sum(counts.values())
    dense_head = model.config.vocab_size * model.config.hidden_size * 2
    packed_head = dense_head // 4 + dense_head // 128
    counts["hypothetical_fp16_embed_offload_savings_bytes"] = counts["embed_tokens_bytes"]
    counts["w4a16_head_savings_vs_fp16_bytes"] = dense_head - packed_head
    return counts


def run_decode(model, cache, token, steps, generated=None):
    for _ in range(steps):
        logits = model(token, cache=cache, use_cache=True, logits_to_keep=1).logits
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        if generated is not None:
            generated.append(token)


def energy_delta(start, end):
    return end - start if start is not None and end is not None else None


@torch.inference_mode()
def measure(model, tokenizer, args, nvml):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    device = torch.device("cuda:0")
    prompt_tokens = CONTEXT - args.decode_steps
    prompt = torch.tensor([make_prompt(tokenizer, prompt_tokens)], dtype=torch.long, device=device)
    cache = allocate_append_cache(model.config, CONTEXT)
    captures = []

    def capture(_module, _inputs, output):
        captures.append(output[0, -min(16, output.shape[1]):].clone())

    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        # Compile every projection shape and warm the decode path before opening the NVML window.
        warm = allocate_append_cache(model.config, args.prefill_chunk + 1)
        model.model(prompt[:, :args.prefill_chunk], cache=warm, use_cache=True)
        model(prompt[:, :1], cache=warm, use_cache=True, logits_to_keep=1)
        remainder = prompt_tokens % args.prefill_chunk
        if remainder:
            model.model(prompt[:, :remainder], use_cache=False)
        torch.cuda.synchronize()
        del warm
        torch.cuda.empty_cache()
        probe = model.model.norm.register_forward_hook(capture)
        energy_before = nvml.energy_j()
        started = time.monotonic()
        try:
            for begin in range(0, prompt_tokens, args.prefill_chunk):
                end = min(begin + args.prefill_chunk, prompt_tokens)
                if end < prompt_tokens:
                    model.model(prompt[:, begin:end], cache=cache, use_cache=True)
                    captures.clear()
                else:
                    logits = model(prompt[:, begin:end], cache=cache, use_cache=True, logits_to_keep=1).logits
            token = logits[:, -1].argmax(dim=-1, keepdim=True)
        finally:
            probe.remove()
        torch.cuda.synchronize()
        prefill_end = time.monotonic()
        generated = [token]
        run_decode(model, cache, token, args.decode_steps, generated)
        torch.cuda.synchronize()
        finished = time.monotonic()
        energy_after = nvml.energy_j()
        if len(captures) != 2 or len(cache.layers) != 44:
            raise RuntimeError("Expected two normalized pass snapshots and 44 cache slots.")
        if any(cache.get_seq_length(i) != CONTEXT for i in range(44)):
            raise RuntimeError("The passkey run failed to populate 8,192 positions in every cache slot.")

        # Reuse the immutable prefill prefix to time more tokens within the same 8K capacity.
        # Only prefix views change. The decode suffix is overwritten on each replay.
        decode_energy_before = nvml.energy_j()
        decode_start = time.monotonic()
        for _ in range(args.steady_repeats):
            cache.crop(-args.decode_steps)
            run_decode(model, cache, token, args.decode_steps)
        torch.cuda.synchronize()
        decode_end = time.monotonic()
        decode_energy_after = nvml.energy_j()

    token_ids = torch.cat(generated, dim=1)[0].tolist()
    eos_ids = model.generation_config.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
    stop = next((i for i, tok in enumerate(token_ids) if tok in eos_ids), len(token_ids))
    completion = tokenizer.decode(token_ids[:stop], skip_special_tokens=True).strip()
    visible = completion.split("</think>")[-1].strip()
    found = re.search(r"(?<!\d)\d{6}(?!\d)", visible)
    steady_steps = args.decode_steps * args.steady_repeats
    return {
        "prompt_tokens": prompt_tokens, "prefill_chunk": args.prefill_chunk,
        "decode_steps": args.decode_steps, "generated_tokens": len(token_ids),
        "steady_decode_steps": steady_steps, "steady_decode_replays": args.steady_repeats,
        "prefill_seconds": prefill_end - started, "passkey_decode_seconds": finished - prefill_end,
        "decode_seconds": decode_end - decode_start,
        "prefill_tok_s": prompt_tokens / (prefill_end - started),
        "decode_tok_s": steady_steps / (decode_end - decode_start),
        "window": [started, finished], "decode_window": [decode_start, decode_end],
        "counter_energy_j": energy_delta(energy_before, energy_after),
        "decode_counter_energy_j": energy_delta(decode_energy_before, decode_energy_after),
        "kv_context_tokens": CONTEXT, "logical_cache_slots": len(cache.layers),
        "pass_probe": q115_probe(*captures),
        "passkey": {"expected": PASSKEY, "completion": completion,
                    "recall": bool(found and found.group() == PASSKEY),
                    "coherent_exact_answer": completion == PASSKEY, "eos_seen": stop < len(token_ids)},
        "vram_breakdown": memory_breakdown(model, cache),
        "lm_head_format": "W4A16" if args.quantize_lm_head else "FP16",
        "embed_tokens_format": "FP16 CUDA",
        "projection_backend": "Triton W4A16 GEMV/GEMM",
        "attention_backend": "native Flash SDPA grouped-query attention",
        "decode_rms_norm": "Triton",
    }


def gpu_worker(snapshot, args):
    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    if "RTX 3080" not in name or torch.cuda.get_device_capability(0) != (8, 6):
        raise RuntimeError(f"Expected an Ampere RTX 3080, got {name}.")
    if not 7.5 * GIB <= props.total_memory <= 8.5 * GIB:
        raise RuntimeError(f"Expected the 8 GiB RTX 3080, got {props.total_memory} bytes.")
    from transformers import LlamaTokenizer

    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    config = load_nanbeige(snapshot).NanbeigeConfig(**read_json(snapshot / "config.json"), attn_implementation="sdpa")
    tokenizer = LlamaTokenizer.from_pretrained(snapshot, local_files_only=True)
    torch.cuda.reset_peak_memory_stats()
    model = load_streamed(snapshot, read_json(snapshot / "model.safetensors.index.json")["weight_map"],
                          config, torch.device("cuda:0"), quantize_lm_head=args.quantize_lm_head)
    with Nvml() as nvml:
        nvml.device(uuid=os.environ["CUDA_VISIBLE_DEVICES"])
        result = measure(model, tokenizer, args, nvml)
    result["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    result["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    result["host_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    result["gpu"] = name
    del model
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    result["torch_teardown_allocated_bytes"] = torch.cuda.memory_allocated()
    result["torch_teardown_reserved_bytes"] = torch.cuda.memory_reserved()
    args.worker_result.write_text(json.dumps(result, allow_nan=False))


def integrate_power(samples, start, stop):
    """Interpolate boundary samples and integrate measured board power."""
    if len(samples) < 2 or not samples[0][0] <= start < stop <= samples[-1][0]:
        raise RuntimeError("NVML power samples failed to bracket the timed inference window.")
    energy = 0.0
    for (left, p_left), (right, p_right) in zip(samples, samples[1:]):
        begin, end = max(start, left), min(stop, right)
        if begin < end:
            slope = (p_right - p_left) / (right - left)
            energy += (end - begin) * (p_left + slope * ((begin + end) / 2 - left))
    return energy


def supervise(snapshot, args, nvml):
    uuid = nvml.uuid()
    initial = nvml.memory()
    baseline, total = initial.used, initial.total
    if initial.free < VRAM_TARGET:
        raise RuntimeError(f"NVML reports {initial.free / GIB:.2f} GiB free, below the 5.5 GiB run budget.")
    peak = baseline
    samples = [(time.monotonic(), nvml.power_w())]
    with tempfile.TemporaryDirectory(prefix="nanbeige43_bench_", dir="/tmp") as temp:
        result_path = Path(temp) / "worker.json"
        command = [
            sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--run-gpu",
            "--snapshot", str(snapshot), "--worker-result", str(result_path),
            "--decode-steps", str(args.decode_steps), "--prefill-chunk", str(args.prefill_chunk),
            "--steady-repeats", str(args.steady_repeats),
        ]
        if args.quantize_lm_head:
            command.append("--quantize-lm-head")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid}
        with subprocess.Popen(command, env=env) as worker:
            try:
                while worker.poll() is None:
                    samples.append((time.monotonic(), nvml.power_w()))
                    peak = max(peak, nvml.memory().used)
                    time.sleep(.05)
            except BaseException:
                worker.kill()
                raise
            if worker.returncode:
                raise RuntimeError(f"GPU worker exited with status {worker.returncode}.")
        samples.append((time.monotonic(), nvml.power_w()))
        result = read_json(result_path)
    deadline = time.monotonic() + 10
    final = nvml.memory().used
    while final - baseline >= 50 * MIB and time.monotonic() < deadline:
        time.sleep(.1)
        final = nvml.memory().used
    result.update(
        nvml_total_bytes=total, nvml_baseline_used_bytes=baseline,
        nvml_peak_used_bytes=peak, nvml_peak_delta_bytes=peak - baseline,
        nvml_post_exit_used_bytes=final, nvml_teardown_delta_bytes=max(0, final - baseline),
        energy_scope="board energy over prefill plus fixed-length passkey decode",
        decode_energy_scope="board energy over separate steady decode replays at 8K",
    )
    for prefix, tokens in (("", result["generated_tokens"]), ("decode_", result["steady_decode_steps"])):
        start, stop = result.pop(prefix + "window")
        sampled_energy = integrate_power(samples, start, stop)
        counter_energy = result.pop(prefix + "counter_energy_j")
        use_counter = counter_energy is not None and counter_energy > 0
        energy = counter_energy if use_counter else sampled_energy
        if energy <= 0:
            raise RuntimeError("NVML reported no positive inference energy.")
        result.update({
            prefix + "nvml_power_samples_in_window": sum(start <= stamp <= stop for stamp, _ in samples),
            prefix + "nvml_avg_power_w": energy / (stop - start),
            prefix + "energy_source": "NVML cumulative energy counter" if use_counter else "integrated NVML board power",
            prefix + "energy_j": energy,
            prefix + "energy_j_per_tok": energy / tokens,
            prefix + "energy_tok_per_j": tokens / energy,
            prefix + "energy_wh_run": energy / 3600,
        })
    return result


def dry_run(args, snapshot):
    import importlib.metadata as metadata

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Run --dry-run with CUDA_VISIBLE_DEVICES explicitly empty.")
    for name in ("config.json", "model.safetensors.index.json"):
        verify_hash(snapshot, name)
    upstream = load_nanbeige(snapshot)
    config = upstream.NanbeigeConfig(**read_json(snapshot / "config.json"), attn_implementation="sdpa")
    with torch.device("meta"):
        model = upstream.NanbeigeForCausalLM(config)
    index = read_json(snapshot / "model.safetensors.index.json")
    if set(dict(model.named_parameters())) != set(index["weight_map"]):
        raise RuntimeError("Pinned index does not match the meta model.")
    quant_elements = sum(p.numel() for n, p in model.named_parameters()
                         if n.startswith("model.layers.") and p.ndim == 2)
    if args.quantize_lm_head:
        quant_elements += model.lm_head.weight.numel()
    weight_bytes = sum(p.numel() * 2 for p in model.parameters())
    packed_bytes = weight_bytes - 2 * quant_elements + quant_elements // 2 + quant_elements // 64
    slots = config.num_hidden_layers * config.num_loops
    kv_bytes = slots * 2 * config.num_key_value_heads * config.head_dim * CONTEXT * 2
    status = snapshot_status(snapshot)
    print(json.dumps({
        "mode": "cpu_dry_run", "snapshot": str(snapshot), "revision": REVISION,
        "gpu_run_inputs_present": all(item["ok"] for item in status.values()),
        "files": status, "transformers": metadata.version("transformers"),
        "torch": metadata.version("torch"), "safetensors": metadata.version("safetensors"),
        "torch_cuda_build": torch.version.cuda,
        "nvml_library_discoverable": bool(ctypes.util.find_library("nvidia-ml")),
        "physical_layers": len(model.model.layers), "logical_kv_slots": slots,
        "prompt_tokens": CONTEXT - args.decode_steps, "decode_steps": args.decode_steps,
        "prefill_chunk": args.prefill_chunk, "steady_decode_steps": args.decode_steps * args.steady_repeats,
        "lm_head_format": "W4A16" if args.quantize_lm_head else "FP16",
        "w4a16_resident_bytes": packed_bytes,
        "kv_8k_bytes": kv_bytes, "resident_subtotal_bytes": packed_bytes + kv_bytes,
        "vram_target_bytes": VRAM_TARGET,
    }, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run-gpu", action="store_true", help="Run on one reserved local RTX 3080 Laptop GPU.")
    parser.add_argument("--download", action="store_true", help="Stage only the pinned required files in the HF cache.")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--prefill-chunk", type=int, default=256)
    parser.add_argument("--steady-repeats", type=int, default=4)
    parser.add_argument("--quantize-lm-head", action="store_true")
    parser.add_argument("--result-json", type=Path, help="Write the run JSON to a new file.")
    parser.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 8 <= args.decode_steps <= 1024 or args.decode_steps % 8:
        parser.error("--decode-steps must be a multiple of 8 in [8, 1024].")
    if not 16 <= args.prefill_chunk <= 512 or args.prefill_chunk % 8:
        parser.error("--prefill-chunk must be a multiple of 8 in [16, 512].")
    if args.steady_repeats < 1:
        parser.error("--steady-repeats must be positive.")
    snapshot = args.snapshot or default_snapshot()
    if args.dry_run:
        if args.download or args.worker_result:
            parser.error("--dry-run does not accept --download or worker mode.")
        dry_run(args, snapshot)
        return 0

    if args.download and args.snapshot:
        parser.error("--download and --snapshot are mutually exclusive.")
    if args.result_json and args.result_json.exists():
        parser.error("--result-json requires a new file.")
    selection = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"\d+|GPU-[0-9a-fA-F-]+", selection):
        parser.error("--run-gpu requires exactly one explicit NVML index or GPU UUID in CUDA_VISIBLE_DEVICES.")
    if args.worker_result:
        if not selection.startswith("GPU-"):
            raise RuntimeError("GPU worker requires the resolved NVML UUID.")
        gpu_worker(snapshot, args)
        return 0

    try:
        snapshot = stage_snapshot(args, snapshot)
        with Nvml() as nvml:
            if selection.startswith("GPU-"):
                nvml.device(uuid=selection)
            else:
                nvml.device(index=int(selection))
            result = supervise(snapshot, args, nvml)
        result["gates"] = {
            "torch_peak_le_5_5_gib": result["torch_peak_allocated_bytes"] <= VRAM_TARGET,
            "nvml_peak_le_5_5_gib": result["nvml_peak_used_bytes"] <= VRAM_TARGET,
            "host_rss_lt_12_gib": result["host_peak_rss_bytes"] < 12 * GIB,
            "torch_teardown_zero": result["torch_teardown_allocated_bytes"] == 0
                                   and result["torch_teardown_reserved_bytes"] == 0,
            "nvml_teardown_lt_50_mib": result["nvml_teardown_delta_bytes"] < 50 * MIB,
            "passkey_and_coherence": all(result["passkey"][field] for field in ("recall", "coherent_exact_answer", "eos_seen")),
        }
        result["status"] = "PASS" if all(result["gates"].values()) else "FAIL"
        result["baseline"] = BASELINE
        result["decode_speedup"] = result["decode_tok_s"] / BASELINE["decode_tok_s"]
        result["decode_target_ge_25_tok_s"] = result["decode_tok_s"] >= 25
        result["nvml_peak_reduction_bytes"] = BASELINE["nvml_peak_used_bytes"] - result["nvml_peak_used_bytes"]
        result["cloud_spend_usd"] = 0
    except Exception as exc:
        result = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
    result.update(repo=REPO, revision=REVISION, snapshot=f"<HF_CACHE>/models--{REPO.replace('/', '--')}/snapshots/{REVISION}")
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.result_json:
        with args.result_json.open("x") as handle:
            handle.write(report + "\n")
    print(report)
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
