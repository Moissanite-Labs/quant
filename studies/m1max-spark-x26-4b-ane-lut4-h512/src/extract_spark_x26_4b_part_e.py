#!/usr/bin/env python3
"""Part E exact 36-layer Q15.16 inventory & real 248-token GeGLU activation extractor for XHToken/Spark-X2.6-4B.

Reads the locally cached Apache-2.0 XHToken/Spark-X2.6-4B (rev 12ccdad6...) and
ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4 (rev 1df78225...) snapshots strictly
read-only, computes exact Fraction binary16 ||w_i||_1 and Q15.16 bounds across all
216 projection matrices (180 W4 + 36 g_proj), captures exact 36-layer real activation
maxima over the pinned 244-scored-token 4-passage eval corpus (token_ids_sha256: a23fbe31...),
and exports ephemeral scratch weights & real activations for the 4 shape benchmarks and
zone representative layers (L35.down_proj, L12.down_proj, L19.out_proj) into scratch.

Zero hardcoded host paths, zero bare asserts, zero committed weights.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
from safetensors import safe_open
import torch

UPSTREAM_REPO = "XHToken/Spark-X2.6-4B"
UPSTREAM_REV = "12ccdad6047e5a42fc84915b73ec854b50b6cba5"
IH4_REPO = "ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4"
IH4_REV = "1df7822565707ead570aa3baae7352e5581b071d"
IH4_LOADER_FILE = "spark_spheremap.py"
IH4_LOADER_SHA256 = "d2320e282c03f30c3a0b79e1dcfc5d3629bee32ba96411eb8d5eb228a7e43b05"
IH4_MODEL_SHA256 = "c4f277d3641f18db399a2f04814163026f6a0563661842ac4941a91b010eb9c9"
CORPUS_TOKEN_SHA256 = "a23fbe31d0084082ee58b1a737977956056e84318f9822fe655c550d7673d8e1"

PROJECTION_SUFFIXES = [
    ("q_k_v_proj", "self_attn.q_k_v_proj.weight", 6144, 2560),
    ("out_proj", "self_attn.out_proj.weight", 2560, 4096),
    ("gate_proj", "mlp.gate_proj.weight", 10240, 2560),
    ("up_proj", "mlp.up_proj.weight", 10240, 2560),
    ("down_proj", "mlp.down_proj.weight", 2560, 10240),
    ("g_proj", "self_attn.g_proj.weight", 16, 2560),
]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def resolve_hf_snapshot(repo_id: str, pinned_rev: str) -> Path:
    """Return the cached snapshot for exactly pinned_rev. Never falls back to another revision."""
    hub_env = os.environ.get("HF_HUB_CACHE")
    hub = Path(hub_env) if hub_env else (Path.home() / ".cache" / "huggingface" / "hub")
    snap = hub / ("models--" + repo_id.replace("/", "--")) / "snapshots" / pinned_rev
    require(snap.is_dir(), f"Missing pinned snapshot {repo_id}@{pinned_rev}; run `hf download {repo_id} --revision {pinned_rev}`")
    return snap


def load_pinned_module(path: Path, expected_sha256: str) -> Any:
    """Check a downloaded Python file against its pinned SHA-256, then run those same bytes."""
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    require(got == expected_sha256, f"{path.name} SHA-256 {got} != pinned {expected_sha256}")
    spec = importlib.util.spec_from_loader(path.stem, loader=None, origin=str(path))
    require(spec is not None, f"Cannot build a module spec for {path.name}")
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(path)
    sys.modules[path.stem] = mod
    exec(compile(raw, str(path), "exec"), mod.__dict__)
    return mod


def f16_bits_to_fraction(u16: int) -> Fraction:
    exp = (u16 >> 10) & 0x1F
    mant = u16 & 0x03FF
    if exp == 0:
        return Fraction(mant, 1 << 24)
    require(exp != 31, f"Non-finite binary16 bits: 0x{u16:04x}")
    shift = exp - 25
    val = 1024 + mant
    return Fraction(val << shift, 1) if shift >= 0 else Fraction(val, 1 << (-shift))


def exact_f16_row_l1_fraction(row_f16: np.ndarray) -> Fraction:
    """Exact rational sum of binary16 absolute values using integer accumulation at scale 2^24."""
    u = row_f16.view(np.uint16) & np.uint16(0x7FFF)
    exp = (u >> np.uint16(10)).astype(np.int64)
    mant = (u & np.uint16(0x03FF)).astype(np.int64)
    require(bool(np.all(exp < 31)), "Non-finite binary16 entry in weight row")
    # Every binary16 magnitude is an exact integer multiple of 2^-24:
    # subnormal (exp==0): mant * 2^-24; normal (exp>=1): (1024 + mant) * 2^(exp - 25) = ((1024+mant) << (exp-1)) * 2^-24
    scaled = np.where(exp == 0, mant, (1024 + mant) << np.maximum(exp - 1, 0))
    return Fraction(int(np.sum(scaled, dtype=np.int64)), 1 << 24)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", required=True)
    args = ap.parse_args()

    scratch = Path(args.scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)

    snap = resolve_hf_snapshot(UPSTREAM_REPO, UPSTREAM_REV)
    ih4_snap = resolve_hf_snapshot(IH4_REPO, IH4_REV)
    sm = load_pinned_module(ih4_snap / IH4_LOADER_FILE, IH4_LOADER_SHA256)

    # 1. Verify published IH-4 manifest & eval receipt
    ih4_manifest = json.loads((ih4_snap / "quant_manifest.json").read_text(encoding="utf-8"))
    eval_receipt = json.loads((ih4_snap / "eval_nvml_receipt.json").read_text(encoding="utf-8"))
    require(ih4_manifest["model_sha256"] == IH4_MODEL_SHA256, "IH-4 model_sha256 mismatch")
    require(eval_receipt["corpus"]["token_ids_sha256"] == CORPUS_TOKEN_SHA256, "Corpus token_ids_sha256 mismatch")

    # Verify actual model.safetensors SHA-256 on disk
    ih4_sf = ih4_snap / "model.safetensors"
    h_ih4 = hashlib.sha256()
    with ih4_sf.open("rb") as fp:
        while True:
            chunk = fp.read(8 * 1024 * 1024)
            if not chunk:
                break
            h_ih4.update(chunk)
    require(h_ih4.hexdigest() == IH4_MODEL_SHA256, "IH-4 safetensors SHA-256 verification failed")

    # 2. Run BF16 forward pass on pinned 244-scored-token corpus to capture real 36L activation peaks
    tok = sm.local_tokenizer(str(snap))
    passages = eval_receipt["protocol"]["passages"]
    bos = int(eval_receipt["protocol"]["bos"])
    ids_list = [[bos] + tok.encode(p, add_special_tokens=False).ids for p in passages]
    scored_tokens = sum(len(x) - 1 for x in ids_list)
    require(scored_tokens == 244, f"Expected 244 scored tokens, got {scored_tokens}")
    bos_positions: List[int] = []
    pos_cursor = 0
    for ids in ids_list:
        bos_positions.append(pos_cursor)
        pos_cursor += len(ids)

    cfg_cls, mdl_cls = sm.local_model_types(str(snap))
    mod_sp = sys.modules[mdl_cls.__module__]

    def _causal_mask(**kw: Any) -> torch.Tensor:
        emb = kw.get("input_embeds", kw.get("inputs_embeds"))
        b_sz, s_sz = emb.shape[0], emb.shape[1]
        m = torch.full((1, 1, s_sz, s_sz), float("-inf"), dtype=emb.dtype, device=emb.device)
        return torch.triu(m, diagonal=1).expand(b_sz, 1, s_sz, s_sz)

    mod_sp.create_causal_mask = _causal_mask
    mod_sp.create_sliding_window_causal_mask = _causal_mask
    if isinstance(getattr(mdl_cls, "_tied_weights_keys", None), list):
        mdl_cls._tied_weights_keys = {"lm_head.weight": "model.embedding.weight"}

    print("[Part E] Loading Spark-X2.6-4B BF16 & capturing real 36L activations over 244-token corpus...", flush=True)
    cfg = cfg_cls.from_pretrained(str(snap))
    model = mdl_cls.from_pretrained(str(snap), config=cfg, dtype=torch.bfloat16)
    model.eval()

    act_peaks: Dict[str, List[float]] = {k: [0.0] * 36 for k in ("q_k_v_proj", "out_proj", "gate_proj", "up_proj", "down_proj", "g_proj")}
    act_peaks_no_bos: Dict[str, List[float]] = {k: [0.0] * 36 for k in ("q_k_v_proj", "out_proj", "gate_proj", "up_proj", "down_proj", "g_proj")}
    saved_acts: Dict[str, List[np.ndarray]] = {
        "L35_down": [],
        "L12_down": [],
        "L19_out": [],
        "L0_qkv": [],
        "L35_gate": [],
    }
    hooks = []
    for li in range(36):
        layer = model.model.layers[li]

        def make_hook(tag: str, idx: int, buf_key: str | None = None) -> Any:
            def fn(_mod: Any, inp: Any, _out: Any) -> None:
                x = inp[0].detach().float()
                mx = float(x.abs().max().item())
                if mx > act_peaks[tag][idx]:
                    act_peaks[tag][idx] = mx
                if x.shape[1] > 1:
                    mx_nb = float(x[:, 1:, :].abs().max().item())
                    if mx_nb > act_peaks_no_bos[tag][idx]:
                        act_peaks_no_bos[tag][idx] = mx_nb
                if buf_key is not None:
                    saved_acts[buf_key].append(x.reshape(-1, x.shape[-1]).numpy())
            return fn

        hooks.append(layer.self_attn.q_k_v_proj.register_forward_hook(make_hook("q_k_v_proj", li, "L0_qkv" if li == 0 else None)))
        hooks.append(layer.self_attn.out_proj.register_forward_hook(make_hook("out_proj", li, "L19_out" if li == 19 else None)))
        hooks.append(layer.mlp.gate_proj.register_forward_hook(make_hook("gate_proj", li, "L35_gate" if li == 35 else None)))
        hooks.append(layer.mlp.up_proj.register_forward_hook(make_hook("up_proj", li)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook("down_proj", li, "L35_down" if li == 35 else ("L12_down" if li == 12 else None))))
        hooks.append(layer.self_attn.g_proj.register_forward_hook(make_hook("g_proj", li)))

    nll_sum = 0.0
    n_tok = 0
    with torch.no_grad():
        for ids in ids_list:
            t = torch.tensor([ids], dtype=torch.long)
            logits = model(input_ids=t).logits.float()
            loss = torch.nn.functional.cross_entropy(logits[0, :-1], t[0, 1:], reduction="sum")
            nll_sum += float(loss.item())
            n_tok += len(ids) - 1
    for h in hooks:
        h.remove()
    bf16_ppl = math.exp(nll_sum / float(n_tok))
    print(f"  BF16 244-token corpus PPL = {bf16_ppl:.4f} (receipt ref: 40.26)", flush=True)

    # 3. Exact 216-matrix Fraction Q15.16 binary16 inventory across all 36 layers
    print("[Part E] Computing exact Fraction binary16 ||w_i||_1 & Q15.16 bounds across all 216 matrices...", flush=True)
    rng_d = np.random.default_rng(20261227)
    D64 = rng_d.choice(np.array([-1.0, 1.0], dtype=np.float32), size=64)
    D512 = rng_d.choice(np.array([-1.0, 1.0], dtype=np.float32), size=512)

    inventory_rows: List[Dict[str, Any]] = []
    total_w4_params = 0
    for li in range(36):
        layer = model.model.layers[li]
        mod_map = {
            "q_k_v_proj": layer.self_attn.q_k_v_proj.weight,
            "out_proj": layer.self_attn.out_proj.weight,
            "gate_proj": layer.mlp.gate_proj.weight,
            "up_proj": layer.mlp.up_proj.weight,
            "down_proj": layer.mlp.down_proj.weight,
            "g_proj": layer.self_attn.g_proj.weight,
        }
        for short_name, suffix, exp_m, exp_k in PROJECTION_SUFFIXES:
            w_f32 = mod_map[short_name].detach().float().numpy()
            require(w_f32.shape == (exp_m, exp_k), f"Shape mismatch L{li}.{short_name}: {w_f32.shape}")
            if short_name != "g_proj":
                total_w4_params += exp_m * exp_k
            w_f16 = w_f32.astype(np.float16)
            # Fast candidate selection via float64 sum, verified exact on top-4 rows via exact Fraction!
            l1_approx = np.sum(np.abs(w_f16.astype(np.float64)), axis=1)
            top_rows = np.argsort(l1_approx)[::-1][:4]
            best_frac = Fraction(-1, 1)
            best_row = -1
            for ri in top_rows:
                fr = exact_f16_row_l1_fraction(w_f16[int(ri)])
                if fr > best_frac:
                    best_frac = fr
                    best_row = int(ri)
            rna = Fraction(exp_k, 1 << 17)
            s24 = best_frac * 24 + rna
            s160 = best_frac * 160 + rna
            a_real = act_peaks[short_name][li]
            s_real = float(best_frac) * a_real + float(rna)
            w_absmax = float(np.max(np.abs(w_f32)))
            ih4_key = f"model.layers.{li}.{suffix}"
            ih4_sqnr = float(ih4_manifest["per_layer_sqnr_db"].get(ih4_key, 0.0))

            inventory_rows.append({
                "layer": li,
                "attn_type": "full" if (li % 4 == 3) else "sliding",
                "proj": short_name,
                "rows": exp_m,
                "cols": exp_k,
                "is_w4": int(short_name != "g_proj"),
                "worst_row_idx": best_row,
                "max_f16_l1_num": int(best_frac.numerator),
                "max_f16_l1_den": int(best_frac.denominator),
                "max_f16_l1": round(float(best_frac), 6),
                "rna_drift_num": int(rna.numerator),
                "rna_drift_den": int(rna.denominator),
                "s24_with_rna": round(float(s24), 4),
                "s160_with_rna": round(float(s160), 4),
                "crosses_q15_at_a24": int(s24 >= Fraction(32768, 1)),
                "crosses_q15_at_a160": int(s160 >= Fraction(32768, 1)),
                "real_corpus_act_max": round(a_real, 4),
                "s_real_with_rna": round(s_real, 4),
                "crosses_q15_at_real": int(s_real >= 32768.0),
                "max_abs_weight": round(w_absmax, 6),
                "ih4_manifest_sqnr_db": round(ih4_sqnr, 4),
            })

    # 3b. Exact BOS-token concentration analysis across all 216 matrices and L35.down_proj output energy
    no_bos_crossings = 0
    l35_nb_act = 0.0
    l35_nb_bound = 0.0
    l22_nb_act = 0.0
    l22_nb_bound = 0.0
    for row in inventory_rows:
        li = int(row["layer"])
        pr = str(row["proj"])
        a_nb = act_peaks_no_bos[pr][li]
        s_nb = float(row["max_f16_l1"]) * a_nb + float(row["rna_drift_num"]) / float(row["rna_drift_den"])
        if s_nb >= 32768.0:
            no_bos_crossings += 1
        if li == 35 and pr == "down_proj":
            l35_nb_act = a_nb
            l35_nb_bound = s_nb
        if li == 22 and pr == "down_proj":
            l22_nb_act = a_nb
            l22_nb_bound = s_nb

    x35_all = np.concatenate(saved_acts["L35_down"], axis=0).astype(np.float64)
    w35_all = model.model.layers[35].mlp.down_proj.weight.detach().float().numpy().astype(np.float64)
    y35_all = x35_all @ w35_all.T
    bos_energy = float(np.sum(y35_all[bos_positions] ** 2))
    tot_energy = float(np.sum(y35_all ** 2))
    bos_max_diff = float(np.max(np.abs(x35_all[bos_positions] - x35_all[bos_positions[0]][None, :])))
    bos_analysis = {
        "bos_positions": bos_positions,
        "bos_token_count": len(bos_positions),
        "non_bos_token_count": int(x35_all.shape[0] - len(bos_positions)),
        "bos_l35_acts_identical": bool(bos_max_diff == 0.0),
        "l35_bos_output_energy_share_pct": round(100.0 * bos_energy / max(tot_energy, 1e-30), 2),
        "l35_all_act_max": round(float(act_peaks["down_proj"][35]), 4),
        "l35_no_bos_act_max": round(l35_nb_act, 4),
        "l35_no_bos_q15_bound": round(l35_nb_bound, 2),
        "l22_all_act_max": round(float(act_peaks["down_proj"][22]), 4),
        "l22_no_bos_act_max": round(l22_nb_act, 4),
        "l22_no_bos_q15_bound": round(l22_nb_bound, 2),
        "no_bos_q15_crossings_total": no_bos_crossings,
    }

    # 4. Decode published IH-4 weights for L35.down_proj, L12.down_proj, L19.out_proj
    ih4_decoded: Dict[str, np.ndarray] = {}
    with safe_open(str(ih4_sf), framework="pt", device="cpu") as f:
        for tag, key in [
            ("L35_down", "model.layers.35.mlp.down_proj"),
            ("L12_down", "model.layers.12.mlp.down_proj"),
            ("L19_out", "model.layers.19.self_attn.out_proj"),
        ]:
            c_u8 = f.get_tensor(f"{key}.tfp6_coarse_u8")
            f_u8 = f.get_tensor(f"{key}.tfp6_fine_u8")
            sc = f.get_tensor(f"{key}.scales_f16")
            ih4_decoded[tag] = sm.torch_decode(c_u8, sc, f_u8, 2, True, torch.float32).numpy()

    # Export ephemeral scratch .npz for live ANE script
    np.savez(
        str(scratch / "spark_reps.npz"),
        D64=D64,
        D512=D512,
        w_L0_qkv=model.model.layers[0].self_attn.q_k_v_proj.weight.detach().float().numpy(),
        w_L19_out=model.model.layers[19].self_attn.out_proj.weight.detach().float().numpy(),
        w_L35_gate=model.model.layers[35].mlp.gate_proj.weight.detach().float().numpy(),
        w_L35_down=model.model.layers[35].mlp.down_proj.weight.detach().float().numpy(),
        w_L12_down=model.model.layers[12].mlp.down_proj.weight.detach().float().numpy(),
        ih4_L35_down=ih4_decoded["L35_down"],
        ih4_L12_down=ih4_decoded["L12_down"],
        ih4_L19_out=ih4_decoded["L19_out"],
        x_L35_down=np.concatenate(saved_acts["L35_down"], axis=0).astype(np.float32),
        x_L12_down=np.concatenate(saved_acts["L12_down"], axis=0).astype(np.float32),
        x_L19_out=np.concatenate(saved_acts["L19_out"], axis=0).astype(np.float32),
        x_L0_qkv=np.concatenate(saved_acts["L0_qkv"], axis=0).astype(np.float32),
        x_L35_gate=np.concatenate(saved_acts["L35_gate"], axis=0).astype(np.float32),
    )

    # Also compute exact upstream shard SHA-256 list from index
    idx_json = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_names = sorted(set(idx_json["weight_map"].values()))
    part_e_meta = {
        "upstream_repo": UPSTREAM_REPO,
        "upstream_revision": UPSTREAM_REV,
        "ih4_repo": IH4_REPO,
        "ih4_model_sha256": IH4_MODEL_SHA256,
        "ih4_payload_bytes": int(ih4_manifest["payload_bytes"]),
        "ih4_payload_gib": round(float(ih4_manifest["payload_gib"]), 6),
        "total_params": int(ih4_manifest["parameters"]),
        "total_w4_matrices": 180,
        "total_g_proj_matrices": 36,
        "total_w4_params": int(total_w4_params),
        "upstream_shards": shard_names,
        "corpus_token_ids_sha256": CORPUS_TOKEN_SHA256,
        "corpus_scored_tokens": scored_tokens,
        "corpus_total_tokens": sum(len(x) for x in ids_list),
        "bf16_corpus_ppl": round(bf16_ppl, 4),
        "rtx3080_ref_bf16_ppl": round(float(eval_receipt["reference_corpus"]["perplexity"]), 4),
        "rtx3080_ref_ih4_ppl": round(float(eval_receipt["corpus"]["perplexity"]), 4),
        "rtx3080_ref_ih4_logit_rmse": round(float(eval_receipt["reference_agreement"]["logit_rmse"]), 4),
        "runtime_env": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "bos_concentration_analysis": bos_analysis,
        "inventory_rows": inventory_rows,
    }
    (scratch / "part_e_meta.json").write_text(json.dumps(part_e_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE Part E] Exported 216-matrix inventory + 5 rep tensors & real 248-tok activations (BF16 PPL={bf16_ppl:.4f}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
