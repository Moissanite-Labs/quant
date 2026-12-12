"""One CPU Transformers pass for next-token parity and adjacent pre-RoPE keys."""

import gc
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def key_hook(values):
    def record(_module, _inputs, output):
        keys = output[0].double().reshape(-1, 3, 64)
        rho = torch.nn.functional.cosine_similarity(keys[:-1], keys[1:], dim=-1)
        values.extend(rho.mean(dim=0).tolist())
    return record


def summarize(values):
    if len(values) != 90:
        raise RuntimeError("expected 30 layers with three key heads each")
    rho = torch.tensor(values, dtype=torch.double)
    cuts = torch.quantile(rho, rho.new_tensor([0, 0.5, 0.9, 1]))
    return dict(zip(("min", "median", "p90", "max"), cuts.tolist()),
                heads=len(values), ge_072=int((rho >= 0.72).sum()),
                fraction_ge_072=float((rho >= 0.72).double().mean()),
                by_layer=[values[i:i+3] for i in range(0, len(values), 3)])


def stream_weights(model, checkpoint):
    # Read the original HF keys independently of the exporter. Reopen each time
    # to keep even the mapped pages of completed layers out of resident memory.
    def load(module, prefix):
        with safe_open(checkpoint, framework="pt", device="cpu") as shard:
            state = {name: shard.get_tensor(prefix + name).float() for name in module.state_dict()}
        module.load_state_dict(state, assign=True)

    def release(module, _inputs, _outputs):
        module.to("meta")
        gc.collect()

    load(model.model.embed_tokens, "model.embed_tokens.")
    model.lm_head.weight = model.model.embed_tokens.weight
    load(model.model.norm, "model.norm.")
    for i, layer in enumerate(model.model.layers):
        layer.register_forward_pre_hook(lambda m, x, i=i: load(m, f"model.layers.{i}."))
        layer.register_forward_hook(release)


@torch.inference_mode()
def reference(work):
    root = work / "smollm2-135m"
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    for name, count in (("calib", 512), ("eval", 8192)):
        ids = tokenizer.encode((work / f"{name}.txt").read_text(encoding="utf-8"),
                               truncation=True, max_length=count)
        (work / f"{name}.ids").write_text(json.dumps(ids[:count]))
        if len(ids) < count:
            raise RuntimeError(f"insufficient {name} input")
    prompt = ids[:512]
    config = AutoConfig.from_pretrained(root, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32, attn_implementation="eager")
    model.model.rotary_emb = type(model.model.rotary_emb)(config)
    stream_weights(model, root / "model.safetensors")
    keys = []
    for layer in model.model.layers:
        layer.self_attn.k_proj.register_forward_hook(key_hook(keys))
    logits = model.eval()(torch.tensor([prompt]), use_cache=False, logits_to_keep=1).logits[0, -1]
    logits.numpy().tofile(work / "reference.f32")
    result = dict(torch=torch.__version__, transformers=transformers.__version__,
                  tokens=len(prompt), top1=int(logits.argmax()), pre_rope_cosine=summarize(keys))
    (work / "reference.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    reference(Path(sys.argv[1]))
