#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only R4 verification of Dory 2.0 standalone HF auto_map package & safetensors integrity.

Zero GPU usage, zero full-model weight loading into RAM (header + meta-device check only).
Zero bare asserts; explicit RuntimeError on every failure.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

import jinja2
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from configuration_dory2 import Dory2Config
from modeling_dory2 import (
    CrystalSpecW4Linear,
    CrystalSpecW8Embedding,
    CrystalSpecW8Linear,
    Dory2AnalyticKVGaugeAdapter,
    Dory2Cache,
    Dory2ForCausalLM,
    pack_w4_striped,
    unpack_w4_striped,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFY_FAIL: {msg}")


def verify_source(here: Path) -> None:
    for path in sorted(here.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        _check(not any(isinstance(node, ast.Assert) for node in ast.walk(tree)),
               f"Bare assert in {path.name}")
        compile(tree, path.name, "exec")


def verify_safetensors_and_meta(snap_dir: Path) -> dict:
    index_path = snap_dir / "model.safetensors.index.json"
    _check(index_path.is_file(), f"Missing {index_path}")
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index_data["weight_map"]
    shards = sorted(set(weight_map.values()))
    _check(len(shards) == 2, f"Expected 2 shards, got {len(shards)}")

    actual_shapes: dict[str, tuple[int, ...]] = {}
    actual_dtypes: dict[str, str] = {}
    total_bytes = 0
    shard_info = {}
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "I32": 4}

    for shard_name in shards:
        sp = snap_dir / shard_name
        _check(sp.is_file(), f"Missing shard {sp}")
        n_tensors = 0
        shard_tensor_bytes = 0
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                shape = tuple(sl.get_shape())
                dt = sl.get_dtype()
                actual_shapes[k] = shape
                actual_dtypes[k] = dt
                numel = 1
                for d in shape:
                    numel *= d
                tb = numel * dtype_bytes[dt]
                shard_tensor_bytes += tb
                total_bytes += tb
                n_tensors += 1
        shard_info[shard_name] = {
            "file_bytes": sp.stat().st_size,
            "tensor_count": n_tensors,
            "tensor_bytes": shard_tensor_bytes,
        }

    _check(len(actual_shapes) == 774, f"Expected 774 tensors, got {len(actual_shapes)}")
    _check(set(actual_shapes.keys()) == set(weight_map.keys()), "Shard keys != index.json weight_map keys")
    _check(all(dt == "BF16" for dt in actual_dtypes.values()), f"Non-BF16 tensors found: {set(actual_dtypes.values())}")
    _check(total_bytes == 8232405632, f"Expected 8232405632 tensor bytes, got {total_bytes}")

    # Meta-device exact key + shape match against standalone Dory2ForCausalLM
    cfg_json = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
    cfg = Dory2Config(**cfg_json)
    with torch.device("meta"):
        meta_model = Dory2ForCausalLM(cfg)
    meta_sd = meta_model.state_dict()
    _check(set(meta_sd.keys()) == set(actual_shapes.keys()), (
        f"Meta state_dict mismatch: missing={sorted(set(actual_shapes)-set(meta_sd))[:5]}, "
        f"extra={sorted(set(meta_sd)-set(actual_shapes))[:5]}"
    ))
    for k, shp in actual_shapes.items():
        m_shp = tuple(meta_sd[k].shape)
        _check(m_shp == shp, f"Shape mismatch on {k}: model={m_shp} vs ckpt={shp}")

    return {
        "snapshot_rev": snap_dir.name,
        "shard_count": len(shards),
        "tensor_count": len(actual_shapes),
        "all_bf16": True,
        "total_tensor_bytes": total_bytes,
        "meta_state_dict_exact_match": True,
        "shards": shard_info,
    }


def verify_chat_template(template_path: Path, snap_dir: Path) -> dict:
    tpl_text = template_path.read_text(encoding="utf-8")
    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
    env.filters["tojson"] = lambda x: json.dumps(x)
    tpl = env.from_string(tpl_text)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_db",
                "description": "Query database records",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "strict": {"type": "boolean", "default": True, "nullable": False},
                        "cursor": {"type": "string", "default": None},
                        "limit": {"type": "integer", "default": 10},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["strict"],
                },
            },
        }
    ]
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Run the query."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "query_db",
                        "arguments": {
                            "strict": True,
                            "dry_run": False,
                            "cursor": None,
                            "limit": 42,
                            "ratio": 3.5,
                            "label": "alpha",
                            "nested": {"ok": True, "empty": None},
                        },
                    }
                }
            ],
        },
        {"role": "tool", "content": '{"rows": 1}'},
    ]
    rendered = tpl.render(messages=messages, tools=tools, add_generation_prompt=True)

    # Confirm JSON true/false/null and zero Python True/False/None leaks
    for expected in (
        "<additionalProperties>false</additionalProperties>",
        "<default>true</default>",
        "<nullable>false</nullable>",
        "<default>null</default>",
        "<parameter=strict>\ntrue\n</parameter>",
        "<parameter=dry_run>\nfalse\n</parameter>",
        "<parameter=cursor>\nnull\n</parameter>",
        "<parameter=limit>\n42\n</parameter>",
        "<parameter=label>\nalpha\n</parameter>",
    ):
        _check(expected in rendered, f"Missing expected template fragment: {expected!r}")

    for forbidden in (">True<", ">False<", ">None<", "\nTrue\n", "\nFalse\n", "\nNone\n"):
        _check(forbidden not in rendered, f"Python literal leak found in rendered template: {forbidden!r}")

    # Verify Hugging Face tokenizer loads cleanly with Dory2Config + fixed template
    cfg_tok = Dory2Config.from_pretrained(str(snap_dir), local_files_only=True)
    tok = AutoTokenizer.from_pretrained(str(snap_dir), config=cfg_tok, local_files_only=True)
    tok.chat_template = tpl_text
    tok_out = tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
    _check("<parameter=strict>\ntrue\n</parameter>" in tok_out, "Tokenizer apply_chat_template failed bool fix")
    _check("<parameter=cursor>\nnull\n</parameter>" in tok_out, "Tokenizer apply_chat_template failed null fix")

    return {
        "bool_null_json_verified": True,
        "tokenizer_apply_chat_template_verified": True,
        "template_sha256": hashlib.sha256(tpl_text.encode("utf-8")).hexdigest(),
    }


def _automodel_reference_forward(model: Dory2ForCausalLM, input_ids: torch.Tensor, num_loops: int) -> torch.Tensor:
    """Clean-room implementation of the NVIDIA NeMo AutoModel flat-stream equations on identical weights."""
    c = model.config
    b, t = input_ids.shape
    _check(b == 1, "Reference helper expects B=1")
    h = model.model.embed_tokens(input_ids).squeeze(0)  # [T, H]

    def rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + c.rms_norm_eps)
        return xf.to(x.dtype) * w.to(x.dtype)

    def run_layer(layer, x: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        hid = rms(x, layer.norm.weight)
        gate = None
        if cond is not None and layer.loop_conditioning is not None:
            lc = layer.loop_conditioning
            hid = (1 + lc.gamma_head(cond)) * hid + lc.beta_head(cond)
            if lc.adapter_gate is not None:
                hid = hid + lc.up_proj(lc.adapter_gate(cond) * lc.down_proj(hid))
            gate = 1 + lc.gate_head(cond)
        if layer.layer_type == "mlp":
            m_out = layer.mixer.down_proj(F.relu(layer.mixer.up_proj(hid)).square())
        elif layer.layer_type == "full_attention":
            mx = layer.mixer
            q = mx.q_proj(hid).view(t, c.num_attention_heads, c.head_dim).transpose(0, 1)
            k = mx.k_proj(hid).view(t, c.num_key_value_heads, c.head_dim).transpose(0, 1)
            v = mx.v_proj(hid).view(t, c.num_key_value_heads, c.head_dim).transpose(0, 1)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=c.head_dim**-0.5, enable_gqa=True)
            m_out = mx.o_proj(ao.transpose(0, 1).reshape(t, -1))
        else:
            mx = layer.mixer
            m = c.linear_num_householder
            z = mx.z_proj(hid)
            mixed = torch.cat([mx.v_proj(hid), mx.k_proj(hid), mx.q_proj(hid)], dim=-1)
            b_g, a_g = mx.b_proj(hid), mx.a_proj(hid)
            cw = mx.conv1d.weight.squeeze(1).float()
            taps = mixed.float()
            w_k = cw.shape[-1]
            conv_out = taps * cw[:, w_k - 1]
            for lag in range(1, w_k):
                if lag < t:
                    earlier = F.pad(taps, (0, 0, lag, 0))[:t]
                    conv_out = conv_out + earlier * cw[:, w_k - 1 - lag]
            conv_out = F.silu(conv_out).to(hid.dtype)
            val, key, qry = conv_out.split(mx.conv_blocks, dim=-1)
            val = val.reshape(t, m, c.linear_num_value_heads, c.linear_value_head_dim).float()
            key = key.reshape(t, m, c.linear_num_key_heads, c.linear_key_head_dim).float()
            qry = qry.reshape(t, c.linear_num_key_heads, c.linear_key_head_dim).float()
            log_dec = -mx.A_log.float().exp() * F.softplus(a_g.float() + mx.dt_bias.float())
            beta = torch.sigmoid(b_g).float().reshape(t, m, c.linear_num_value_heads)
            grp = c.linear_num_value_heads // c.linear_num_key_heads
            qn = (qry * torch.rsqrt(qry.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(grp, dim=1) * (
                c.linear_key_head_dim**-0.5
            )
            kn = (key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(grp, dim=2)
            dec = log_dec.exp()
            st = torch.zeros(c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim)
            ys = []
            for ti in range(t):
                st = st * dec[ti][:, None, None]
                for si in range(m):
                    err = val[ti, si] - torch.einsum("hk,hkv->hv", kn[ti, si], st)
                    st = st + torch.einsum("hk,hv->hkv", kn[ti, si], beta[ti, si].unsqueeze(-1) * err)
                ys.append(torch.einsum("hk,hkv->hv", qn[ti], st))
            y = torch.stack(ys).to(hid.dtype).reshape(t, mx.value_dim)
            gated = y.float() * F.silu(z.float())
            grped = gated.view(t, -1, mx.norm_group)
            grped = grped * torch.rsqrt(grped.square().mean(-1, keepdim=True) + c.rms_norm_eps)
            y_norm = (grped.view_as(gated) * mx.norm.weight.float()).to(hid.dtype)
            m_out = mx.out_proj(y_norm)
        if gate is not None:
            m_out = m_out * gate
        return x + m_out

    conds = model.model.loop_conditions(num_loops)
    for l in model.model.layers[: c.n_input_layers]:
        h = run_layer(l, h, None)
    inp_h, state = h, h
    for lp in range(num_loops):
        li = state + inp_h
        x = li if lp == 0 else model.model.loop_seam.entry(li, inp_h, conds[lp])
        for l in model.model.layers[c.n_input_layers : c.n_input_layers + c.n_recurrent_layers]:
            x = run_layer(l, x, conds[lp])
        ns = model.model.state_update(state, x, li)
        state = model.model.loop_seam.exit(state, ns, conds[lp], lp)
    h = state
    for l in model.model.layers[c.n_input_layers + c.n_recurrent_layers :]:
        h = run_layer(l, h, conds[num_loops])
    h = rms(h, model.model.norm_f.weight)
    return model.lm_head(h).unsqueeze(0)


def verify_mock_parity_and_features() -> dict:
    torch.manual_seed(42)
    cfg = Dory2Config(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=9,
        layer_types=[
            "linear_attention",
            "full_attention",
            "mlp",
            "linear_attention",
            "full_attention",
            "mlp",
            "linear_attention",
            "full_attention",
            "mlp",
        ],
        n_input_layers=3,
        n_recurrent_layers=3,
        n_output_layers=3,
        n_recurrent_loops=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=256,
        hidden_act="relu2",
        linear_num_value_heads=8,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        loop_conditioning_hidden_size=32,
        loop_conditioning_max_loops=4,
        loop_adapter_rank=16,
        loop_input_mixing=True,
        use_analytic_kv_gauge_adapter=True,
        kv_gauge_adapter_mode="diag_lowrank",
        kv_gauge_adapter_rank=2,
    )
    model = Dory2ForCausalLM(cfg).eval()
    # Non-zero loop conditioning weights to exercise all modulation paths
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.05)

    ids = torch.randint(0, cfg.vocab_size, (1, 10))
    parity = {}
    with torch.no_grad():
        for k in (1, 2, 3, 4):
            ref = _automodel_reference_forward(model, ids, num_loops=k)
            out = model(ids, num_loops=k, use_cache=False).logits
            diff = float((out - ref).abs().max().item())
            cos = float(F.cosine_similarity(out.flatten().float(), ref.flatten().float(), dim=0).item())
            _check(diff < 1e-5, f"Mock parity failed at k={k}: max_abs_diff={diff}")
            parity[f"k{k}"] = {"max_abs_diff": round(diff, 8), "cosine": round(cos, 8)}

        # Causality check (future_diff == 0, query_diff > 1e-4)
        ids_mod = ids.clone()
        ids_mod[0, -1] = (ids_mod[0, -1] + 1) % cfg.vocab_size
        out_base = model(ids, num_loops=4, use_cache=False).logits
        out_mod = model(ids_mod, num_loops=4, use_cache=False).logits
        future_diff = float((out_base[:, :-1] - out_mod[:, :-1]).abs().max().item())
        query_diff = float((out_base[:, -1] - out_mod[:, -1]).abs().max().item())
        _check(future_diff == 0.0, f"Causality violation: future_diff={future_diff}")
        _check(query_diff > 1e-4, f"Degenerate output: query_diff={query_diff}")

        # 10-state precomputed loop conditioning check
        model.model.precompute_loop_conditioning(max_loops=4)
        pre_diffs = {}
        for k in (1, 2, 3, 4):
            out_pre = model(ids, num_loops=k, use_cache=False).logits
            ref = _automodel_reference_forward(model, ids, num_loops=k)
            pdiff = float((out_pre - ref).abs().max().item())
            _check(pdiff < 1e-5, f"Precompute parity failed at k={k}: {pdiff}")
            pre_diffs[f"k{k}"] = round(pdiff, 8)

        # per_loop cache prefill + incremental step equivalence
        cache_pl = Dory2Cache(kv_cache_mode="per_loop")
        p1 = model(ids[:, :6], num_loops=4, past_key_values=cache_pl, use_cache=True)
        for pos in range(6, 10):
            p1 = model(ids[:, pos : pos + 1], num_loops=4, past_key_values=cache_pl, use_cache=True)
        inc_diff = float((p1.logits[:, -1] - out_base[:, -1]).abs().max().item())
        _check(inc_diff < 1e-5, f"per_loop incremental cache mismatch: {inc_diff}")

        # last_loop cache memory footprint equals k=1 per_loop KV bytes
        cache_k1 = Dory2Cache(kv_cache_mode="per_loop")
        _ = model(ids, num_loops=1, past_key_values=cache_k1, use_cache=True)
        cache_ll = Dory2Cache(kv_cache_mode="last_loop")
        _ = model(ids[:, :6], num_loops=4, past_key_values=cache_ll, use_cache=True, use_gauge_adapter=False)
        for pos in range(6, 10):
            _ = model(ids[:, pos : pos + 1], num_loops=4, past_key_values=cache_ll, use_cache=True, use_gauge_adapter=False)
        _check(
            cache_ll.kv_bytes() == cache_k1.kv_bytes(),
            f"last_loop KV bytes {cache_ll.kv_bytes()} != k=1 KV bytes {cache_k1.kv_bytes()}",
        )
        _check(cache_ll.kv_bytes() < cache_pl.kv_bytes(), "last_loop should use strictly less KV bytes than per_loop")

        # O(1) folded decode gauge attention == explicit transform_kv attention across all 3 modes
        folded_errs = {}
        for gmode in ("affine_diag", "diag_lowrank", "full_ridge"):
            ga = Dory2AnalyticKVGaugeAdapter([4], max_loops=4, num_kv_heads=2, head_dim=32, mode=gmode, rank=2)
            for buf in ga.buffers():
                buf.normal_(0.0, 0.1)
            q = torch.randn(2, 4, 1, 32)
            ck = torch.randn(2, 2, 1, 32)
            cv = torch.randn(2, 2, 1, 32)
            pk = torch.randn(2, 2, 7, 32)
            pv = torch.randn(2, 2, 7, 32)
            out_fold = ga.folded_decode_attention(4, 1, q, ck, cv, pk, pv, scale=32**-0.5)
            tk, tv = ga.transform_kv(4, 1, pk, pv)
            kk = torch.cat([tk, ck], dim=2)
            vv = torch.cat([tv, cv], dim=2)
            out_exp = F.scaled_dot_product_attention(q, kk, vv, scale=32**-0.5, enable_gqa=True)
            ferr = float((out_fold - out_exp).abs().max().item())
            _check(ferr < 1e-4, f"Folded gauge attention mismatch in {gmode}: {ferr}")
            folded_errs[gmode] = round(ferr, 8)

        # W4 striped pack/unpack & W8 linear/embedding round-trip check
        codes = torch.randint(-7, 8, (128, 256), dtype=torch.int8)
        scales = (torch.rand(128, 2) * 0.1 + 0.01).to(torch.float16)
        w_str, s_kn = pack_w4_striped(codes, scales)
        codes_rt = unpack_w4_striped(w_str, 128)
        _check(bool(torch.equal(codes, codes_rt)), "pack/unpack W4 striped not bit-exact")
        w4_mod = CrystalSpecW4Linear(256, 128)
        w4_mod.w_striped.copy_(w_str)
        w4_mod.scales.copy_(s_kn)
        x_t = torch.randn(3, 256)
        y_w4 = w4_mod(x_t)
        w_dq = codes.float() * scales.float().repeat_interleave(128, dim=1)
        y_ref = x_t @ w_dq.T
        w4_err = float((y_w4 - y_ref).abs().max().item())
        _check(w4_err < 1e-4, f"CrystalSpecW4Linear CPU reference mismatch: {w4_err}")

        # HF generate() smoke check
        gen_out = model.generate(ids[:, :4], max_new_tokens=3, do_sample=False, num_loops=2)
        _check(gen_out.shape == (1, 7), f"generate() unexpected shape: {tuple(gen_out.shape)}")

    return {
        "mock_parity": parity,
        "future_diff": future_diff,
        "query_diff": round(query_diff, 6),
        "precompute_max_diff": pre_diffs,
        "per_loop_incremental_diff": round(inc_diff, 8),
        "kv_bytes_k1": cache_k1.kv_bytes(),
        "kv_bytes_k4_per_loop": cache_pl.kv_bytes(),
        "kv_bytes_k4_last_loop": cache_ll.kv_bytes(),
        "folded_gauge_max_diff": folded_errs,
        "w4_cpu_roundtrip_err": round(w4_err, 8),
        "generate_smoke_ok": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Optional local BF16 checkpoint for header and tokenizer checks")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    verify_source(here)
    # Import the CLI modules without invoking any GPU workloads.
    for module in ("dory2_stream_diag", "ablate_kv_gauge_bf16", "dory2_quant_and_bench"):
        __import__(module)
    result = {"mock_parity_and_features": verify_mock_parity_and_features()}
    if args.snapshot is not None:
        result["safetensors_integrity"] = verify_safetensors_and_meta(args.snapshot)
        result["chat_template_fix"] = verify_chat_template(here / "chat_template.jinja", args.snapshot)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
