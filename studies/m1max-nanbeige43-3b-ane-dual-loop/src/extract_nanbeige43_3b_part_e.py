#!/usr/bin/env python3
"""Part E exact dual-loop 22-layer (154 W4 matrices x 2 loops) Q15.16 inventory & real 290-token activation extractor for Nanbeige/Nanbeige4.3-3B.

Reads the locally cached 100% Apache-2.0 Nanbeige/Nanbeige4.3-3B (rev 1839e48b...) and
ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4 (rev 2cbcc037...) snapshots strictly
read-only, verifies all upstream shard SHA-256s and IH-4 model.safetensors SHA-256,
computes exact Fraction binary16 ||w_i||_1 and Q15.16 bounds across all 154 W4 projection
matrices, captures exact Pass-1 (loop 0) and Pass-2 (loop 1) real activation peaks over
the pinned 289-scored-token (290 total tokens) chat dialogue (edff3d2d...), and exports
ephemeral scratch weights & real activations for all 5 unique Nanbeige shapes and zone
representative layers into scratch.

Zero hardcoded host paths, zero bare asserts, zero committed weights.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List

import numpy as np
from safetensors import safe_open
import torch

UPSTREAM_REPO = "Nanbeige/Nanbeige4.3-3B"
UPSTREAM_REV = "1839e48bbb22c1991b1b7ff53122a26d981fc82d"
IH4_REPO = "ahrazzle/Nanbeige4.3-3B-SphereMap-v2-CUDA-Metal-IH4"
IH4_REV = "2cbcc0370a14e324f1beb58abc16e58d0d5ba527"
IH4_LOADER_FILE = "nanbeige_spheremap.py"
IH4_LOADER_SHA256 = "cdc7d28d7f1e53fe07e39989213511f06f8d455ed4cb97c645eeceec47a0e32f"
IH4_MODEL_SHA256 = "a1dcaa194296acf7e15a30cc1287ba21ede2c13d6ff33fa7eb51ab14f120217f"
DIALOGUE_IDS_SHA256 = "edff3d2d7f6fa725c0fc93cee905a524480465b203fc5ae4934f1b9aa5be6457"
SOURCE_SHARD_SHA256 = [
    "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f",
    "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405",
]

PROJECTION_SPECS = [
    ("q_proj", "self_attn.q_proj.weight", 6144, 3072),
    ("k_proj", "self_attn.k_proj.weight", 1024, 3072),
    ("v_proj", "self_attn.v_proj.weight", 1024, 3072),
    ("o_proj", "self_attn.o_proj.weight", 3072, 6144),
    ("gate_proj", "mlp.gate_proj.weight", 10752, 3072),
    ("up_proj", "mlp.up_proj.weight", 10752, 3072),
    ("down_proj", "mlp.down_proj.weight", 3072, 10752),
]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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


def exact_f16_row_l1_fraction(row_f16: np.ndarray) -> Fraction:
    """Exact rational sum of binary16 absolute values using integer accumulation at scale 2^24."""
    u = row_f16.view(np.uint16) & np.uint16(0x7FFF)
    exp = (u >> np.uint16(10)).astype(np.int64)
    mant = (u & np.uint16(0x03FF)).astype(np.int64)
    require(bool(np.all(exp < 31)), "Non-finite binary16 entry in weight row")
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

    sys.dont_write_bytecode = True
    nm = load_pinned_module(ih4_snap / IH4_LOADER_FILE, IH4_LOADER_SHA256)

    # 1. Verify upstream assets, upstream shards, IH-4 manifest, and IH-4 model.safetensors SHA-256
    nm.verify_assets(snap)
    idx_json = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_names = sorted(set(idx_json["weight_map"].values()))
    shard_hashes = [sha256_file(snap / s) for s in shard_names]
    require(shard_hashes == SOURCE_SHARD_SHA256, f"Upstream shard SHA-256 mismatch: {shard_hashes}")

    ih4_manifest = json.loads((ih4_snap / "quant_manifest.json").read_text(encoding="utf-8"))
    eval_receipt = json.loads((ih4_snap / "eval_r4_fused_receipt.json").read_text(encoding="utf-8"))
    require(ih4_manifest["model_sha256"] == IH4_MODEL_SHA256, "IH-4 manifest model_sha256 mismatch")

    ih4_sf = ih4_snap / "model.safetensors"
    require(sha256_file(ih4_sf) == IH4_MODEL_SHA256, "IH-4 safetensors SHA-256 verification failed")

    dids = [int(t) for t in eval_receipt["protocol"]["dialogue_ids"]]
    dids_sha = hashlib.sha256(json.dumps(dids).encode("utf-8")).hexdigest()
    require(dids_sha == DIALOGUE_IDS_SHA256 and len(dids) == 290, f"Dialogue IDs mismatch: len={len(dids)} sha={dids_sha}")
    bos_id = int(eval_receipt["protocol"].get("bos", 166100))
    bos_positions = [i for i, t in enumerate(dids) if t == bos_id]

    # 2. Load BF16 Nanbeige4.3-3B and run dual-loop (num_loops=2) forward pass capturing Pass-1 & Pass-2 peaks
    cfg_cls, mdl_cls = nm.local_model_types(str(snap))
    print("[Part E] Loading Nanbeige4.3-3B BF16 & capturing Pass-1 / Pass-2 activations over 290-tok dialogue...", flush=True)
    cfg = cfg_cls.from_pretrained(str(snap))
    cfg._attn_implementation = "eager"
    if isinstance(getattr(mdl_cls, "_tied_weights_keys", None), list):
        mdl_cls._tied_weights_keys = {}
    model = mdl_cls.from_pretrained(str(snap), config=cfg, dtype=torch.bfloat16)
    model.eval()

    pnames = [p[0] for p in PROJECTION_SPECS]
    act_p1: Dict[str, List[float]] = {k: [0.0] * 22 for k in pnames}
    act_p2: Dict[str, List[float]] = {k: [0.0] * 22 for k in pnames}
    act_p1_no_pos0: Dict[str, List[float]] = {k: [0.0] * 22 for k in pnames}
    act_p2_no_pos0: Dict[str, List[float]] = {k: [0.0] * 22 for k in pnames}
    act_p1_no_bos: Dict[str, List[float]] = {k: [0.0] * 22 for k in pnames}
    act_p2_no_bos: Dict[str, List[float]] = {k: [0.0] * 22 for k in pnames}
    call_cnt: Dict[tuple[str, int], int] = {}
    non_bos_idx = [i for i in range(len(dids)) if i not in set(bos_positions)]

    saved_acts: Dict[str, List[np.ndarray]] = {
        "L1_down": [],
        "L21_down": [],
        "L0_q": [],
        "L0_k": [],
        "L21_o": [],
        "L21_gate": [],
        "L10_down": [],
    }
    hooks = []
    for li in range(22):
        layer = model.model.layers[li]

        def make_hook(tag: str, idx: int, buf_key: str | None = None) -> Any:
            def fn(_mod: Any, inp: Any, _out: Any) -> None:
                c = call_cnt.get((tag, idx), 0)
                call_cnt[(tag, idx)] = c + 1
                x = inp[0].detach().float()[0]  # (290, K)
                mx = float(x.abs().max().item())
                mx_np0 = float(x[1:].abs().max().item())
                mx_nb = float(x[non_bos_idx].abs().max().item())
                if c == 0:
                    act_p1[tag][idx] = mx
                    act_p1_no_pos0[tag][idx] = mx_np0
                    act_p1_no_bos[tag][idx] = mx_nb
                elif c == 1:
                    act_p2[tag][idx] = mx
                    act_p2_no_pos0[tag][idx] = mx_np0
                    act_p2_no_bos[tag][idx] = mx_nb
                if buf_key is not None:
                    saved_acts[buf_key].append(x.numpy())
            return fn

        hooks.append(layer.self_attn.q_proj.register_forward_hook(make_hook("q_proj", li, "L0_q" if li == 0 else None)))
        hooks.append(layer.self_attn.k_proj.register_forward_hook(make_hook("k_proj", li, "L0_k" if li == 0 else None)))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(make_hook("v_proj", li)))
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_hook("o_proj", li, "L21_o" if li == 21 else None)))
        hooks.append(layer.mlp.gate_proj.register_forward_hook(make_hook("gate_proj", li, "L21_gate" if li == 21 else None)))
        hooks.append(layer.mlp.up_proj.register_forward_hook(make_hook("up_proj", li)))
        d_key = "L1_down" if li == 1 else ("L10_down" if li == 10 else ("L21_down" if li == 21 else None))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook("down_proj", li, d_key)))

    with torch.no_grad():
        t_in = torch.tensor([dids], dtype=torch.long)
        logits = model(input_ids=t_in, use_cache=False).logits.float()
        nll_sum = float(torch.nn.functional.cross_entropy(logits[0, :-1], t_in[0, 1:], reduction="sum").item())
    for h in hooks:
        h.remove()
    bf16_ppl = float(np.exp(nll_sum / float(len(dids) - 1)))
    require(len(saved_acts["L21_down"]) == 2, f"Expected 2 dual-loop calls for L21.down_proj, got {len(saved_acts['L21_down'])}")
    print(f"  BF16 289-scored-token dialogue PPL = {bf16_ppl:.4f} (receipt chunk8: 136.8426, chunk1: 139.3646)", flush=True)

    # 3. Exact 154-matrix Fraction binary16 Q15.16 inventory across all 22 layers (Pass 1 & Pass 2)
    print("[Part E] Computing exact Fraction binary16 ||w_i||_1 & dual-loop Q15.16 bounds across all 154 W4 matrices...", flush=True)
    rng_d = np.random.default_rng(20261227)
    D64 = rng_d.choice(np.array([-1.0, 1.0], dtype=np.float32), size=64)
    D512 = rng_d.choice(np.array([-1.0, 1.0], dtype=np.float32), size=512)

    inventory_rows: List[Dict[str, Any]] = []
    total_w4_params = 0
    for li in range(22):
        layer = model.model.layers[li]
        mod_map = {
            "q_proj": layer.self_attn.q_proj.weight,
            "k_proj": layer.self_attn.k_proj.weight,
            "v_proj": layer.self_attn.v_proj.weight,
            "o_proj": layer.self_attn.o_proj.weight,
            "gate_proj": layer.mlp.gate_proj.weight,
            "up_proj": layer.mlp.up_proj.weight,
            "down_proj": layer.mlp.down_proj.weight,
        }
        for short_name, suffix, exp_m, exp_k in PROJECTION_SPECS:
            w_f32 = mod_map[short_name].detach().float().numpy()
            require(w_f32.shape == (exp_m, exp_k), f"Shape mismatch L{li}.{short_name}: {w_f32.shape}")
            total_w4_params += exp_m * exp_k
            w_f16 = w_f32.astype(np.float16)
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
            a1 = act_p1[short_name][li]
            a2 = act_p2[short_name][li]
            a1_np0 = act_p1_no_pos0[short_name][li]
            a2_np0 = act_p2_no_pos0[short_name][li]
            a1_nb = act_p1_no_bos[short_name][li]
            a2_nb = act_p2_no_bos[short_name][li]
            a_np0_max = max(a1_np0, a2_np0)
            a_nb_max = max(a1_nb, a2_nb)
            s_p1 = float(best_frac) * a1 + float(rna)
            s_p2 = float(best_frac) * a2 + float(rna)
            s_real = max(s_p1, s_p2)
            s_np0 = float(best_frac) * a_np0_max + float(rna)
            s_nb = float(best_frac) * a_nb_max + float(rna)
            w_absmax = float(np.max(np.abs(w_f32)))
            ih4_key = f"model.layers.{li}.{suffix}"
            ih4_sqnr = float(ih4_manifest["per_tensor_sqnr_db"][ih4_key])

            inventory_rows.append({
                "layer": li,
                "proj": short_name,
                "rows": exp_m,
                "cols": exp_k,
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
                "pass1_act_max": round(a1, 4),
                "pass2_act_max": round(a2, 4),
                "pass1_no_pos0_act_max": round(a1_np0, 4),
                "pass2_no_pos0_act_max": round(a2_np0, 4),
                "pass1_no_bos_act_max": round(a1_nb, 4),
                "pass2_no_bos_act_max": round(a2_nb, 4),
                "s_pass1_with_rna": round(s_p1, 4),
                "s_pass2_with_rna": round(s_p2, 4),
                "s_real_max_with_rna": round(s_real, 4),
                "s_no_pos0_max_with_rna": round(s_np0, 4),
                "s_no_bos_max_with_rna": round(s_nb, 4),
                "crosses_q15_at_real": int(s_real >= 32768.0),
                "crosses_q15_no_pos0": int(s_np0 >= 32768.0),
                "crosses_q15_no_bos": int(s_nb >= 32768.0),
                "max_abs_weight": round(w_absmax, 6),
                "ih4_manifest_sqnr_db": round(ih4_sqnr, 4),
            })

    # Inspect L1.down_proj AND L21.down_proj Pass-1 vs Pass-2 spikes, output peaks & BOS/pos0 energy shares!
    w1 = model.model.layers[1].mlp.down_proj.weight.detach().float().numpy()
    x1_p1, x1_p2 = saved_acts["L1_down"][0], saved_acts["L1_down"][1]
    w21 = model.model.layers[21].mlp.down_proj.weight.detach().float().numpy()
    x21_p1, x21_p2 = saved_acts["L21_down"][0], saved_acts["L21_down"][1]

    dual_loop_analysis: Dict[str, Any] = {
        "bos_positions": bos_positions,
        "bos_token_count": len(bos_positions),
        "non_bos_token_count": len(non_bos_idx),
        "pass1_q15_crossings": sum(1 for r in inventory_rows if r["s_pass1_with_rna"] >= 32768.0),
        "pass2_q15_crossings": sum(1 for r in inventory_rows if r["s_pass2_with_rna"] >= 32768.0),
        "union_real_q15_crossings": sum(int(r["crosses_q15_at_real"]) for r in inventory_rows),
        "no_pos0_q15_crossings": sum(int(r["crosses_q15_no_pos0"]) for r in inventory_rows),
        "no_bos_q15_crossings": sum(int(r["crosses_q15_no_bos"]) for r in inventory_rows),
    }

    for ltag, wm, xp1, xp2 in [("L1_down", w1, x1_p1, x1_p2), ("L21_down", w21, x21_p1, x21_p2)]:
        w_col_mx = np.max(np.abs(wm), axis=0)
        top_w_col = int(np.argmax(w_col_mx))
        l_entry: Dict[str, Any] = {
            "top_weight_channel": top_w_col,
            "top_weight_max": round(float(w_col_mx[top_w_col]), 4),
        }
        for ptag, xp in [("pass1", xp1), ("pass2", xp2)]:
            y = xp.astype(np.float64) @ wm.astype(np.float64).T
            e_tot = float(np.sum(y ** 2))
            e_p0 = float(np.sum(y[0] ** 2))
            e_bos = float(np.sum(y[bos_positions] ** 2))
            ch_mx = np.max(np.abs(xp), axis=0)
            t3 = [int(c) for c in np.argsort(ch_mx)[::-1][:3]]
            tok_mx = np.max(np.abs(xp), axis=1)
            peak_tok = int(np.argmax(tok_mx))
            y_abs_max = float(np.max(np.abs(y)))
            l_entry[ptag] = {
                "all_act_max": round(float(np.max(np.abs(xp))), 4),
                "no_pos0_act_max": round(float(np.max(np.abs(xp[1:]))), 4),
                "no_bos_act_max": round(float(np.max(np.abs(xp[non_bos_idx]))), 4),
                "peak_token_pos": peak_tok,
                "peak_token_id": int(dids[peak_tok]),
                "peak_token_is_bos": bool(peak_tok in set(bos_positions)),
                "pos0_output_energy_share_pct": round(100.0 * e_p0 / e_tot, 2),
                "all5bos_output_energy_share_pct": round(100.0 * e_bos / e_tot, 2),
                "fp64_output_abs_max": round(y_abs_max, 4),
                "top1_channel": t3[0],
                "top1_act_max": round(float(ch_mx[t3[0]]), 4),
                "top2_channel": t3[1],
                "top2_act_max": round(float(ch_mx[t3[1]]), 4),
                "top3_channel": t3[2],
                "top3_act_max": round(float(ch_mx[t3[2]]), 4),
                "colocated_with_top_weight": bool(t3[0] == top_w_col),
            }
            print(
                f"  [{ltag} {ptag}] max={l_entry[ptag]['all_act_max']:.2f} np0={l_entry[ptag]['no_pos0_act_max']:.2f} "
                f"nbos={l_entry[ptag]['no_bos_act_max']:.2f} peak_tok={peak_tok}(bos={l_entry[ptag]['peak_token_is_bos']}) "
                f"y_max={y_abs_max:.2f} pos0_E={l_entry[ptag]['pos0_output_energy_share_pct']:.2f}% "
                f"bos5_E={l_entry[ptag]['all5bos_output_energy_share_pct']:.2f}% "
                f"top3={[(c, round(float(ch_mx[c]), 2)) for c in t3]} topW=ch{top_w_col}({float(w_col_mx[top_w_col]):.4f})",
                flush=True,
            )
        dual_loop_analysis[ltag] = l_entry

    print(
        f"  Q15 crossings: A=24 -> {sum(r['crosses_q15_at_a24'] for r in inventory_rows)}/154, "
        f"A=160 -> {sum(r['crosses_q15_at_a160'] for r in inventory_rows)}/154, "
        f"Pass1 -> {dual_loop_analysis['pass1_q15_crossings']}/154, Pass2 -> {dual_loop_analysis['pass2_q15_crossings']}/154, "
        f"union -> {dual_loop_analysis['union_real_q15_crossings']}/154, "
        f"no_pos0 -> {dual_loop_analysis['no_pos0_q15_crossings']}/154, "
        f"no_bos -> {dual_loop_analysis['no_bos_q15_crossings']}/154",
        flush=True,
    )

    # 4. Decode published IH-4 weights for L1.down_proj, L21.down_proj, L10.down_proj, L21.o_proj
    ih4_decoded: Dict[str, np.ndarray] = {}
    with safe_open(str(ih4_sf), framework="pt", device="cpu") as f:
        for tag, key in [
            ("L1_down", "model.layers.1.mlp.down_proj"),
            ("L21_down", "model.layers.21.mlp.down_proj"),
            ("L10_down", "model.layers.10.mlp.down_proj"),
            ("L21_o", "model.layers.21.self_attn.o_proj"),
        ]:
            c_u8 = f.get_tensor(f"{key}.tfp6_coarse_u8")
            f_u8 = f.get_tensor(f"{key}.tfp6_fine_u8")
            sc = f.get_tensor(f"{key}.scales_f16")
            ih4_decoded[tag] = nm.torch_decode(c_u8, sc, f_u8, 2, True, torch.float32).numpy()

    w_l0_q = model.model.layers[0].self_attn.q_proj.weight.detach().float().numpy()
    w_l0_k = model.model.layers[0].self_attn.k_proj.weight.detach().float().numpy()
    w_l0_v = model.model.layers[0].self_attn.v_proj.weight.detach().float().numpy()
    np.savez(
        str(scratch / "nanbeige_reps.npz"),
        D64=D64,
        D512=D512,
        w_L0_q=w_l0_q,
        w_L0_k=w_l0_k,
        w_L0_v=w_l0_v,
        w_L0_qkv=np.concatenate([w_l0_q, w_l0_k, w_l0_v], axis=0),
        w_L21_o=model.model.layers[21].self_attn.o_proj.weight.detach().float().numpy(),
        w_L21_gate=model.model.layers[21].mlp.gate_proj.weight.detach().float().numpy(),
        w_L1_down=w1,
        w_L10_down=model.model.layers[10].mlp.down_proj.weight.detach().float().numpy(),
        w_L21_down=w21,
        ih4_L1_down=ih4_decoded["L1_down"],
        ih4_L10_down=ih4_decoded["L10_down"],
        ih4_L21_down=ih4_decoded["L21_down"],
        ih4_L21_o=ih4_decoded["L21_o"],
        x_L1_down_p1=x1_p1.astype(np.float32),
        x_L1_down_p2=x1_p2.astype(np.float32),
        x_L21_down_p1=x21_p1.astype(np.float32),
        x_L21_down_p2=x21_p2.astype(np.float32),
        x_L10_down_p1=saved_acts["L10_down"][0].astype(np.float32),
        x_L10_down_p2=saved_acts["L10_down"][1].astype(np.float32),
        x_L21_o_p1=saved_acts["L21_o"][0].astype(np.float32),
        x_L21_o_p2=saved_acts["L21_o"][1].astype(np.float32),
        x_L0_q_p1=saved_acts["L0_q"][0].astype(np.float32),
        x_L0_k_p1=saved_acts["L0_k"][0].astype(np.float32),
        x_L21_gate_p1=saved_acts["L21_gate"][0].astype(np.float32),
    )

    part_e_meta = {
        "upstream_repo": UPSTREAM_REPO,
        "upstream_revision": UPSTREAM_REV,
        "source_shard_sha256": shard_hashes,
        "ih4_repo": IH4_REPO,
        "ih4_model_sha256": IH4_MODEL_SHA256,
        "ih4_model_bytes": int(ih4_manifest["model_bytes"]),
        "ih4_payload_bytes": int(ih4_manifest["payload_bytes"]),
        "ih4_payload_gib": round(float(ih4_manifest["payload_gib"]), 6),
        "total_params": int(ih4_manifest["parameters"]),
        "num_physical_layers": 22,
        "num_loops": 2,
        "num_effective_layers": 44,
        "total_w4_matrices": 154,
        "total_w4_params": int(total_w4_params),
        "dialogue_ids_sha256": DIALOGUE_IDS_SHA256,
        "dialogue_total_tokens": len(dids),
        "dialogue_scored_tokens": len(dids) - 1,
        "bos_token_id": bos_id,
        "bos_positions": bos_positions,
        "bf16_dialogue_ppl": round(bf16_ppl, 4),
        "rtx3080_ref_bf16_chunk8_ppl": round(float(eval_receipt["arms"]["bf16_streaming"]["corpus"]["perplexity"]), 4),
        "rtx3080_ref_bf16_chunk1_ppl": round(float(eval_receipt["arms"]["bf16_streaming"]["autoregressive_corpus"]["perplexity"]), 4),
        "rtx3080_ref_ih4_chunk8_ppl": round(float(eval_receipt["arms"]["tier2_cuda_metal_ih4"]["corpus"]["perplexity"]), 4),
        "runtime_env": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "dual_loop_outlier_analysis": dual_loop_analysis,
        "inventory_rows": inventory_rows,
    }
    (scratch / "part_e_meta.json").write_text(json.dumps(part_e_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE Part E] Exported 154-matrix dual-loop inventory + Pass-1/Pass-2 activations (BF16 PPL={bf16_ppl:.4f}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
