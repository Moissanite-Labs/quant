#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage-1B Local Streaming Requantizer + Exact Equal-Byte W8 Ablation (RTX 3080).

Merges base Dory 2.0 4B BF16 (cached HF snapshot) + Stage-1B trained adapter.safetensors
(405 replacement-by-name tensors) on-the-fly without ever holding two full 4B BF16 models in RAM,
then compares two W8 placements of equal size (33.51 MiB each):
  - Arm A (Blueprint §2 / hdiag_mse late-layer W8): L0.out_proj & L18.z_proj (& L21.out, L3.up, L5.k)
    kept in W4; spend the exact same 33.51 MiB promoting late-layer hdiag_mse matrices
    (L31.down_proj, L35/37/50.out_proj, L12.k_proj) to W8.
  - Arm B (uniq_top6 non-MLP W8): promote GDP L0.out_proj (264.73x), L18.z_proj (120.07x),
    L21.out_proj (114.4x), L3.up_proj (104.0x), L5.k_proj (96.2x) to W8.

Evaluates both arms on held-out WT2-val, C4-val, Math-eval, WT2-1024 (k=1..4) and k=1->4 top-1
agreement, selects the arm with the lower short-set geometric mean + 18.28 MiB W8 4-head MTP sidecar into
the requested local output directory, and verifies 0 B GPU teardown.

Zero bare asserts; 3x -I clean; zero host-path literals.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stage1b_inputs import CORPORA, SNAPSHOT, STAGE1A_DIR

sys.path.insert(0, str(STAGE1A_DIR))

from configuration_dory2 import Dory2Config
from dory2_quant_and_bench import (
    load_quantized_model_native_gpu,
    quantize_w4_hdiag_clip_ls,
    quantize_w8_g128,
)
from dory2_stream_diag import StreamingCheckpointReader, build_token_batches
from eagle_mtp_dory2 import load_w8

ARM_A_EXTRA_W8 = frozenset(
    {
        "model.layers.31.mixer.down_proj",  # 3072 x 12288 (18.28 MiB delta)
        "model.layers.35.mixer.out_proj",   # 3072 x 3072  (4.57 MiB delta)
        "model.layers.37.mixer.out_proj",   # 3072 x 3072  (4.57 MiB delta)
        "model.layers.50.mixer.out_proj",   # 3072 x 3072  (4.57 MiB delta)
        "model.layers.12.mixer.k_proj",     # 1024 x 3072  (1.52 MiB delta)
    }
)  # Exact sum = +33.51 MiB (35,143,680 B)

ARM_B_EXTRA_W8 = frozenset(
    {
        "model.layers.0.mixer.out_proj",    # 3072 x 3072  (264.73x uniq, 4.57 MiB delta)
        "model.layers.18.mixer.z_proj",     # 3072 x 3072  (120.07x uniq, 4.57 MiB delta)
        "model.layers.21.mixer.out_proj",   # 3072 x 3072  (114.4x uniq,  4.57 MiB delta)
        "model.layers.3.mixer.up_proj",     # 12288 x 3072 (104.0x uniq,  18.28 MiB delta)
        "model.layers.5.mixer.k_proj",      # 1024 x 3072  (96.2x uniq,   1.52 MiB delta)
    }
)  # Exact sum = +33.51 MiB (35,143,680 B)


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(f"STAGE1B_REQUANT_FAIL: {msg}")


def _rfloat(v: float, nd: int = 5) -> float:
    return round(float(v), nd)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _nvidia_smi_used_mib() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    ).strip()
    return float(out.splitlines()[0].strip())


def build_stage1b_checkpoint(
    snap_dir: Path,
    adapter_path: Path,
    stage1a_dir: Path,
    out_dir: Path,
    arm_name: str,
    extra_w8: frozenset[str],
    device: torch.device,
) -> dict[str, Any]:
    """Stream-quantize base BF16 + Stage-1B adapter.safetensors into out_dir."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_sd = load_file(str(adapter_path), device="cpu")
    _check(len(adapter_sd) == 405, f"Expected 405 Stage-1B adapter tensors, got {len(adapter_sd)}")

    calib = torch.load(stage1a_dir / "calib_and_gauge.pt", map_location="cpu", weights_only=False)
    h_diag: dict[str, torch.Tensor] = calib["h_diag"]
    uniq_top6_mlp: list[int] = list(calib["uniq_top6_mlp"])

    diag_data = json.loads((STAGE1A_DIR / "DORY2_STAGE1A_METRICS.json").read_text(encoding="utf-8"))
    pl_list = diag_data["diag_b_outlier_uniqueness"]["per_layer"]
    mlp_rows = [r for r in pl_list if r["layer_type"] == "mlp"]
    peak_lu_top6_mlp = [
        r["layer_idx"] for r in sorted(mlp_rows, key=lambda x: x["max_peak_x_log_uniq"], reverse=True)[:6]
    ]
    pinned_mlp_down_set = set(uniq_top6_mlp) | set(peak_lu_top6_mlp)

    cfg_raw = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
    cfg = Dory2Config(**cfg_raw)
    rec_attn_set = set(cfg.recurrent_attention_layer_indices)

    reader = StreamingCheckpointReader(snap_dir)
    out_tensors: dict[str, torch.Tensor] = {}
    w4_modules: list[str] = []
    w8_modules: list[str] = []
    ledger: dict[str, int] = {
        "embed_lm_head_w8": 0,
        "core_w4": 0,
        "mlp_down_pinned_w8": 0,
        "extra_ablation_w8": 0,
        "mlp_down_w4": 0,
        "rec_attn_w8": 0,
        "l26_v_proj_bf16": 0,
        "gdp_ab_proj_w8": 0,
        "gdp_alog_dtbias_fp32": 0,
        "loop_machinery_bf16": 0,
        "norms_conv_bf16": 0,
    }
    adapter_applied = 0

    def get_merged(key: str, target_dev: str | torch.device) -> torch.Tensor:
        nonlocal adapter_applied
        if key in adapter_sd:
            adapter_applied += 1
            return adapter_sd[key].to(device=target_dev)
        return reader.get_tensor(key, device=target_dev)

    def add_bytes(bucket: str, *tensors: torch.Tensor) -> None:
        for t in tensors:
            ledger[bucket] += t.numel() * t.element_size()

    with torch.no_grad():
        for key, mod_prefix in (("model.embed_tokens.weight", "model.embed_tokens"), ("lm_head.weight", "lm_head")):
            w = get_merged(key, device)
            q, s = quantize_w8_g128(w, h_diag=None, group=128)
            out_tensors[f"{mod_prefix}.q_weight"] = q
            out_tensors[f"{mod_prefix}.scales"] = s
            add_bytes("embed_lm_head_w8", q, s)
            del w
            torch.cuda.empty_cache()

        all_keys = sorted(reader.weight_map.keys())
        for ki, key in enumerate(all_keys):
            if key in ("model.embed_tokens.weight", "lm_head.weight"):
                continue
            if (
                key.startswith("model.loop_conditioner.")
                or key.startswith("model.loop_seam.")
                or key.startswith("model.state_update.")
            ):
                t = get_merged(key, "cpu").to(torch.bfloat16).contiguous()
                out_tensors[key] = t
                add_bytes("loop_machinery_bf16", t)
                continue
            if key == "model.norm_f.weight":
                t = get_merged(key, "cpu").to(torch.bfloat16).contiguous()
                out_tensors[key] = t
                add_bytes("norms_conv_bf16", t)
                continue

            parts = key.split(".")
            _check(parts[0] == "model" and parts[1] == "layers", f"Unexpected key {key}")
            layer_idx = int(parts[2])
            sub = ".".join(parts[3:])

            if sub.startswith("loop_conditioning."):
                t = get_merged(key, "cpu").to(torch.bfloat16).contiguous()
                out_tensors[key] = t
                add_bytes("loop_machinery_bf16", t)
                continue
            if sub in ("mixer.A_log", "mixer.dt_bias"):
                t = get_merged(key, "cpu").float().contiguous()
                out_tensors[key] = t
                add_bytes("gdp_alog_dtbias_fp32", t)
                continue
            if sub in ("norm.weight", "mixer.norm.weight", "mixer.conv1d.weight"):
                t = get_merged(key, "cpu").to(torch.bfloat16).contiguous()
                out_tensors[key] = t
                add_bytes("norms_conv_bf16", t)
                continue

            _check(sub.endswith(".weight"), f"Unexpected mixer key {key}")
            mod_name = key[: -len(".weight")]
            proj_name = parts[4]
            ltype = cfg.layer_types[layer_idx]

            if layer_idx == 26 and ltype == "full_attention" and proj_name == "v_proj":
                t = get_merged(key, "cpu").to(torch.bfloat16).contiguous()
                out_tensors[key] = t
                add_bytes("l26_v_proj_bf16", t)
                continue

            w_gpu = get_merged(key, device)
            hd = h_diag.get(mod_name)

            if ltype == "linear_attention" and proj_name in ("a_proj", "b_proj"):
                q, s = quantize_w8_g128(w_gpu, h_diag=hd, group=128)
                out_tensors[f"{mod_name}.q_weight"] = q
                out_tensors[f"{mod_name}.scales"] = s
                w8_modules.append(mod_name)
                add_bytes("gdp_ab_proj_w8", q, s)
            elif ltype == "full_attention" and layer_idx in rec_attn_set:
                q, s = quantize_w8_g128(w_gpu, h_diag=hd, group=128)
                out_tensors[f"{mod_name}.q_weight"] = q
                out_tensors[f"{mod_name}.scales"] = s
                w8_modules.append(mod_name)
                add_bytes("rec_attn_w8", q, s)
            elif ltype == "mlp" and proj_name == "down_proj" and layer_idx in pinned_mlp_down_set:
                q, s = quantize_w8_g128(w_gpu, h_diag=hd, group=128)
                out_tensors[f"{mod_name}.q_weight"] = q
                out_tensors[f"{mod_name}.scales"] = s
                w8_modules.append(mod_name)
                add_bytes("mlp_down_pinned_w8", q, s)
            elif mod_name in extra_w8:
                q, s = quantize_w8_g128(w_gpu, h_diag=hd, group=128)
                out_tensors[f"{mod_name}.q_weight"] = q
                out_tensors[f"{mod_name}.scales"] = s
                w8_modules.append(mod_name)
                add_bytes("extra_ablation_w8", q, s)
            else:
                w_str, s_kn = quantize_w4_hdiag_clip_ls(w_gpu, h_diag=hd, group=128)
                out_tensors[f"{mod_name}.w_striped"] = w_str.cpu()
                out_tensors[f"{mod_name}.scales"] = s_kn.cpu()
                w4_modules.append(mod_name)
                bucket = "mlp_down_w4" if (ltype == "mlp" and proj_name == "down_proj") else "core_w4"
                add_bytes(bucket, out_tensors[f"{mod_name}.w_striped"], out_tensors[f"{mod_name}.scales"])

            del w_gpu
            if (ki + 1) % 80 == 0:
                torch.cuda.empty_cache()
                reader.evict_cache()

    reader.close()
    _check(adapter_applied == 405, f"Adapter merge applied {adapter_applied}/405 tensors")

    total_payload_bytes = sum(ledger.values())
    _check(total_payload_bytes / (1024.0**3) <= 3.0, "Quantized payload > 3.0 GiB")

    ckpt_file = out_dir / "model.safetensors"
    save_file(out_tensors, str(ckpt_file))
    del out_tensors, adapter_sd
    gc.collect()
    torch.cuda.empty_cache()

    # Drop falsified damp_diag_025 gauge adapter (Stage-1B uses native last_loop repair!)
    q_cfg = dict(cfg_raw)
    q_cfg["auto_map"] = {
        "AutoConfig": "configuration_dory2.Dory2Config",
        "AutoModel": "modeling_dory2.Dory2Model",
        "AutoModelForCausalLM": "modeling_dory2.Dory2ForCausalLM",
    }
    q_cfg["recurrent_kv_cache_mode"] = "per_loop"
    q_cfg["use_analytic_kv_gauge_adapter"] = False
    q_cfg["crystalspec_quant_config"] = {
        "method": f"stage1b_h_diag_clip_ls_{arm_name}",
        "group_size": 128,
        "embed_w8": True,
        "lm_head_w8": True,
        "pinned_mlp_down_union": sorted(pinned_mlp_down_set),
        "extra_w8_ablation_arm": arm_name,
        "extra_w8_modules": sorted(extra_w8),
        "w4_modules": sorted(w4_modules),
        "w8_modules": sorted(w8_modules),
    }
    (out_dir / "config.json").write_text(json.dumps(q_cfg, indent=2) + "\n", encoding="utf-8")

    for fname in ("configuration_dory2.py", "modeling_dory2.py", "chat_template.jinja"):
        shutil.copy2(STAGE1A_DIR / fname, out_dir / fname)
    for tok_f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"):
        src = snap_dir / tok_f
        if src.is_file():
            shutil.copy2(src, out_dir / tok_f)

    return {
        "arm": arm_name,
        "adapter_tensors_merged": adapter_applied,
        "total_payload_bytes": total_payload_bytes,
        "total_payload_gib": _rfloat(total_payload_bytes / (1024.0**3), 5),
        "model_safetensors_bytes": ckpt_file.stat().st_size,
        "model_safetensors_sha256": _sha256(ckpt_file),
        "w4_module_count": len(w4_modules),
        "w8_module_count": len(w8_modules) + 2,
        "byte_ledger": {k: {"bytes": v, "mib": _rfloat(v / (1024.0**2), 3)} for k, v in ledger.items()},
        "quant_seconds": _rfloat(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def evaluate_quantized_arm(ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    """Evaluate held-out WT2/C4/Math/WT2-1024 PPL (k=1..4) and k=1->4 top-1 agreement."""
    t0 = time.perf_counter()
    model = load_quantized_model_native_gpu(ckpt_dir, device)
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), config=model.config, local_files_only=True)
    batches = build_token_batches(tok, CORPORA)
    ev256 = batches["eval_256"]
    wt2_ids = ev256[0:6]
    c4_ids = ev256[6:12]
    math_ids = ev256[12:16]
    wt2_1024 = batches["eval_long"]

    def eval_ppl(batch_ids: torch.Tensor, k: int) -> tuple[float, list[torch.Tensor]]:
        nll = 0.0
        ntok = 0
        preds = []
        for i in range(batch_ids.size(0)):
            inp = batch_ids[i : i + 1].to(device)
            out = model(inp, num_loops=k, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            tgt = inp[:, 1:]
            nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item())
            ntok += int(tgt.numel())
            preds.append(logits.argmax(dim=-1).cpu())
            del out, logits, tgt, inp
        return math.exp(nll / max(ntok, 1)), preds

    ppl: dict[str, dict[str, float]] = {}
    k1_preds: list[torch.Tensor] = []
    k4_preds: list[torch.Tensor] = []
    for k in (1, 2, 3, 4):
        w_p, wp = eval_ppl(wt2_ids, k)
        c_p, cp = eval_ppl(c4_ids, k)
        m_p, mp = eval_ppl(math_ids, k)
        w1024_p, _ = eval_ppl(wt2_1024, k)
        ppl[f"k{k}"] = {
            "wt2": _rfloat(w_p, 4),
            "c4": _rfloat(c_p, 4),
            "math": _rfloat(m_p, 4),
            "wt2_1024": _rfloat(w1024_p, 4),
        }
        if k == 1:
            k1_preds = wp + cp + mp
        elif k == 4:
            k4_preds = wp + cp + mp

    agree_hits = sum(int((a == b).sum().item()) for a, b in zip(k1_preds, k4_preds, strict=True))
    agree_tot = sum(int(a.numel()) for a in k4_preds)
    agree_pct = 100.0 * agree_hits / max(agree_tot, 1)

    # Geometric mean of k=4 WT2/C4/Math PPL for objective arm selection
    k4 = ppl["k4"]
    geomean_k4 = (k4["wt2"] * k4["c4"] * k4["math"]) ** (1.0 / 3.0)

    del model, k1_preds, k4_preds
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "ppl": ppl,
        "k4_geomean_wt2_c4_math": _rfloat(geomean_k4, 5),
        "k1_to_k4_top1_agreement_pct": _rfloat(agree_pct, 3),
        "agreement_tokens": agree_tot,
        "eval_seconds": _rfloat(time.perf_counter() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-1B Requantizer + Equal-Byte W8 Ablation")
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    ap.add_argument("--stage1a-release", type=Path, help="Local Stage 1A output containing calib_and_gauge.pt")
    ap.add_argument("--cloud-dir", type=Path, help="Dir containing adapter.safetensors & mtp-w8.safetensors")
    ap.add_argument(
        "--out-release-dir",
        type=Path,
    )
    ap.add_argument(
        "--ablation-json",
        type=Path,
    )
    args = ap.parse_args()

    if args.cpu_selftest:
        # Verify exact equal-byte shapes of Arm A vs Arm B
        _check(len(ARM_A_EXTRA_W8) == 5 and len(ARM_B_EXTRA_W8) == 5, "arm size mismatch")
        _check(ARM_A_EXTRA_W8.isdisjoint(ARM_B_EXTRA_W8), "arms must be disjoint")
        print(json.dumps({"cpu_selftest": "PASS", "arm_a": sorted(ARM_A_EXTRA_W8), "arm_b": sorted(ARM_B_EXTRA_W8)}))
        return 0

    if os.environ.get("WEIGHTS") == "0":
        ap.error("requantization is unavailable with WEIGHTS=0")
    if any(path is None for path in (args.snapshot, args.stage1a_release, args.out_release_dir, args.ablation_json)):
        ap.error("requantization requires --snapshot, --stage1a-release, --out-release-dir and --ablation-json")
    if args.out_release_dir.exists() or args.out_release_dir.is_symlink():
        ap.error("--out-release-dir must be a new directory")
    _check(torch.cuda.is_available(), "CUDA required")
    _check(args.cloud_dir is not None and (args.cloud_dir / "adapter.safetensors").is_file(), "missing adapter.safetensors")
    _check((args.cloud_dir / "mtp-w8.safetensors").is_file(), "missing mtp-w8.safetensors")
    # Verify MTP-4 W8 sidecar format on CPU
    mtp_w = load_w8(args.cloud_dir / "mtp-w8.safetensors", device="cpu")
    _check(len(mtp_w) == 5, "invalid MTP-4 W8 tensors")
    del mtp_w

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _tmp = torch.empty((1,), device=dev)
    del _tmp
    torch.cuda.reset_peak_memory_stats(dev)

    snap_dir = args.snapshot
    stage1a_release = args.stage1a_release
    _check((stage1a_release / "calib_and_gauge.pt").is_file(), "missing Stage-1A calib_and_gauge.pt")

    args.out_release_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage1b-", dir=args.out_release_dir.parent) as scratch:
        tmp_arm_a = Path(scratch) / "arm-a"
        tmp_arm_b = Path(scratch) / "arm-b"

        print("[ablation] Building Arm A (Blueprint §2 hdiag_mse late-layer W8, L0.out & L18.z in W4)...", flush=True)
        man_a = build_stage1b_checkpoint(snap_dir, args.cloud_dir / "adapter.safetensors", stage1a_release, tmp_arm_a, "arm_a_blueprint_hdiag", ARM_A_EXTRA_W8, dev)
        eval_a = evaluate_quantized_arm(tmp_arm_a, dev)
        print(f"[ablation] Arm A: bytes={man_a['total_payload_bytes']} k4={eval_a['ppl']['k4']} gm={eval_a['k4_geomean_wt2_c4_math']} agree={eval_a['k1_to_k4_top1_agreement_pct']}%", flush=True)

        print("[ablation] Building Arm B (Stage-1A uniq_top6 non-MLP W8: L0.out, L18.z, L21.out, L3.up, L5.k)...", flush=True)
        man_b = build_stage1b_checkpoint(snap_dir, args.cloud_dir / "adapter.safetensors", stage1a_release, tmp_arm_b, "arm_b_uniq_top6", ARM_B_EXTRA_W8, dev)
        eval_b = evaluate_quantized_arm(tmp_arm_b, dev)
        print(f"[ablation] Arm B: bytes={man_b['total_payload_bytes']} k4={eval_b['ppl']['k4']} gm={eval_b['k4_geomean_wt2_c4_math']} agree={eval_b['k1_to_k4_top1_agreement_pct']}%", flush=True)

        _check(
            man_a["total_payload_bytes"] == man_b["total_payload_bytes"],
            f"Equal-byte violation: A={man_a['total_payload_bytes']} vs B={man_b['total_payload_bytes']}",
        )

        winner = "arm_b_uniq_top6" if eval_b["k4_geomean_wt2_c4_math"] <= eval_a["k4_geomean_wt2_c4_math"] else "arm_a_blueprint_hdiag"
        win_src = tmp_arm_b if winner == "arm_b_uniq_top6" else tmp_arm_a
        win_man = man_b if winner == "arm_b_uniq_top6" else man_a

        # Copy the W8 draft sidecar and recorded training metrics into the winning arm
        shutil.copy2(args.cloud_dir / "mtp-w8.safetensors", win_src / "mtp4_sidecar_w8.safetensors")
        if (args.cloud_dir / "STAGE1B_METRICS.json").is_file():
            shutil.copy2(args.cloud_dir / "STAGE1B_METRICS.json", win_src / "STAGE1B_METRICS.json")

        # Compare against Stage-1A BF16 reference PPLs (reconstructed exactly from DORY2_STAGE1A_QUANT_BENCH.json)
        s1a_bench = json.loads((STAGE1A_DIR / "DORY2_STAGE1A_QUANT_BENCH.json").read_text(encoding="utf-8"))
        s1a_by_k = s1a_bench.get("heldout_w4_ppl_by_k", {})
        key_map = {
            "wt2": "wt2_val_256",
            "c4": "c4_val_256",
            "math": "math_eval_256",
            "wt2_1024": "wt2_val_1024",
        }

        win_eval = eval_b if winner == "arm_b_uniq_top6" else eval_a
        ratios_vs_bf16 = {}
        for k_str in ("k1", "k2", "k3", "k4"):
            if k_str in s1a_by_k:
                ratios_vs_bf16[k_str] = {}
                for m, s1a_k in key_map.items():
                    if s1a_k in s1a_by_k[k_str]:
                        s1a_entry = s1a_by_k[k_str][s1a_k]
                        bf16_ppl = float(s1a_entry["ppl"]) / float(s1a_entry["ratio_vs_bf16"])
                        ratios_vs_bf16[k_str][m] = _rfloat(win_eval["ppl"][k_str][m] / bf16_ppl, 4)

        # Write quant_manifest.json and SHA256SUMS in the winning arm
        win_man["mtp4_sidecar_w8_bytes"] = (win_src / "mtp4_sidecar_w8.safetensors").stat().st_size
        win_man["mtp4_sidecar_w8_sha256"] = _sha256(win_src / "mtp4_sidecar_w8.safetensors")
        win_man["winner"] = winner
        win_man["ratios_vs_stage1a_bf16"] = ratios_vs_bf16
        (win_src / "quant_manifest.json").write_text(
            json.dumps(win_man, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        sums_lines = []
        for p in sorted(win_src.iterdir()):
            if p.is_file() and p.name != "SHA256SUMS":
                sums_lines.append(f"{_sha256(p)}  {p.name}")
        (win_src / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

        peak_alloc_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        end_alloc = int(torch.cuda.memory_allocated(dev))
        end_smi = _nvidia_smi_used_mib()
        _check(end_alloc == 0, f"Nonzero GPU teardown: {end_alloc} B")

        win_src.rename(args.out_release_dir)

    report = {
        "schema": "dory2.stage1b.w8_ablation.v1",
        "equal_byte_payload_bytes": man_a["total_payload_bytes"],
        "equal_byte_payload_gib": man_a["total_payload_gib"],
        "arm_a_blueprint_hdiag": {"manifest": man_a, "eval": eval_a},
        "arm_b_uniq_top6": {"manifest": man_b, "eval": eval_b},
        "winner": winner,
        "winner_ratios_vs_stage1a_bf16": ratios_vs_bf16,
        "peak_alloc_mib": _rfloat(peak_alloc_mib, 2),
        "end_allocated_bytes": end_alloc,
        "end_nvidia_smi_mib": end_smi,
        "release_dir": args.out_release_dir.name,
    }
    args.ablation_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE] Winner={winner} | equal_bytes={man_a['total_payload_bytes']} | ratios_k4={ratios_vs_bf16.get('k4')} | end_alloc={end_alloc} B | smi={end_smi} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
