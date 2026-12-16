#!/usr/bin/env python3
"""Offline receipt and integrity verifier for SiliQwen-4-35B-A3B v3 (Online-FWHT 4-bit).

Pure Python stdlib, zero bare `assert` statements (safe under `-I -O -B` and
`-I -B -W error`). Validates the machine-readable H200 cold-reload verification,
bit-exact shard parity, 10 Hz NVML telemetry, companion vision guard gates,
SHA256SUMS manifest coverage, and public leak hygiene.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any


class VerificationError(RuntimeError):
    """Raised when any verification invariant fails."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


NVML_VERBATIM_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

FORBIDDEN_PATTERNS = re.compile(
    r"(/home/|/Users/|\bTrack[-_ ]S\d+\b|\bLPI-\d+\b|\bEXP-Q\d+\b|\bSOP-\d+\b|"
    r"\bCS-\d+\b|\bAUDIT-(?:S\d+|\d+)\b|\bStrike\s*[A-Z]\b|\bCLAIMS-RULING\b|"
    r"hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|sk-[A-Za-z0-9]{20})",
    re.IGNORECASE,
)


def load_json(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"Missing required receipt file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(data, dict), f"Receipt must be a JSON object: {path}")
    return data


def check_text_hygiene(study_dir: Path) -> int:
    scanned = 0
    for fpath in sorted(study_dir.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.name in {"verify_siliqwen4_v3_receipts.py", "test_mutants.py"}:
            continue
        if fpath.suffix.lower() in {".json", ".md", ".txt", ".sh"} or fpath.name == "SHA256SUMS":
            txt = fpath.read_text(encoding="utf-8")
            m = FORBIDDEN_PATTERNS.search(txt)
            if m is not None:
                raise VerificationError(f"Forbidden leak pattern {m.group(0)!r} in {fpath.name}")
            scanned += 1
    return scanned


def verify_receipts(receipts_dir: Path, study_dir: Path | None = None) -> dict[str, Any]:
    eval_rec = load_json(receipts_dir / "evaluation_receipt.json")
    cold_rec = load_json(receipts_dir / "cold_verify_result.json")
    manifest = load_json(receipts_dir / "export_manifest.json")
    pub_rec = load_json(receipts_dir / "hub_publish_receipt.json")

    # 1. Provenance, license, and disjointness
    require(
        eval_rec.get("repo_id") == "ahrazzle/SiliQwen-4-35B-A3B-v3-OnlineFWHT-4bit",
        f"Unexpected repo_id: {eval_rec.get('repo_id')}",
    )
    require(eval_rec.get("base_model") == "Qwen/Qwen4-35B-A3B", "Unexpected base_model")
    require(eval_rec.get("license") == "apache-2.0", "Upstream license must be apache-2.0")

    splits = eval_rec.get("disjoint_splits", {})
    require(splits.get("cal_eval_overlap") == 0, f"cal_eval_overlap must be 0, got {splits.get('cal_eval_overlap')}")
    require(int(splits.get("n_eval_passages", 0)) == 12, "Expected 12 disjoint WT2 eval passages")
    require(int(splits.get("n_eval_prompts", 0)) == 12, "Expected 12 exact prompts")
    require(int(splits.get("n_eval_ocr", 0)) == 12, "Expected 12 OCR cards")

    # 2. Quantization config & cold structural integrity
    qcfg = eval_rec.get("quantization_config", {})
    require(qcfg.get("format") == "fwht_sym_int4_v1", "Unexpected format")
    require(qcfg.get("bits") == 4 and qcfg.get("group_size") == 64, "Expected 4-bit group_size=64")
    require(qcfg.get("use_fwht") is True, "Online FWHT must be enabled")
    require(qcfg.get("routers_unquantized_bf16") is True, "Routers must remain unquantized BF16")
    require(len(qcfg.get("quantized_expert_layers", [])) == 36, "Expected 36 FWHT 4-bit expert layers")
    require(
        sorted(qcfg.get("quantized_int8_expert_layers", [])) == [16, 21, 23, 30],
        f"Expected INT8 layers [16, 21, 23, 30], got {qcfg.get('quantized_int8_expert_layers')}",
    )

    cold = eval_rec.get("cold_subprocess_verification", {})
    struct = cold.get("structure", {})
    require(struct.get("fwht_experts_layers") == 36, "Cold structure must have 36 FwhtSymInt4Experts layers")
    require(struct.get("fwht_experts_total") == 9216, "Cold structure must have 9,216 4-bit experts")
    require(struct.get("int8_experts_layers") == 4, "Cold structure must have 4 SymInt8Experts layers")
    require(struct.get("int8_experts_total") == 1024, "Cold structure must have 1,024 INT8 experts")
    require(struct.get("routers_unquantized_bf16") == 40, "All 40 routers must remain unquantized BF16")
    require(struct.get("meta_tensors_count") == 0, "Zero meta tensors permitted")
    require(struct.get("ple_module_types") == ["SymInt8Embedding"], "Expected CPU-pinned SymInt8Embedding PLE")
    require(float(cold.get("resident_vram_gib", 999.0)) < 24.0, "Resident GPU VRAM must fit inside 24 GiB")

    # Cross-check cold_verify_result.json matches evaluation_receipt.json verbatim
    require(
        cold_rec.get("wt2_disjoint_test", {}).get("wt2_kld_mean")
        == cold.get("wt2_disjoint_test", {}).get("wt2_kld_mean"),
        "cold_verify_result.json KLD disagrees with evaluation_receipt.json",
    )

    # 3. Cold quality gates vs BF16 baseline
    bf16_wt2 = eval_rec.get("bf16_baseline", {}).get("wt2", {})
    cold_wt2 = cold.get("wt2_disjoint_test", {})
    bf16_ppl = float(bf16_wt2.get("wt2_ppl", 0.0))
    cold_ppl = float(cold_wt2.get("wt2_ppl", 999.0))
    cold_kld = float(cold_wt2.get("wt2_kld_mean", 999.0))
    require(bf16_ppl > 0.0 and math.isfinite(cold_ppl), "Invalid WT2 PPL values")
    require(cold_kld <= 0.075, f"Cold WT2 KLD {cold_kld} exceeded 0.075 target")
    require(cold_ppl < bf16_ppl, f"Expected cold WT2 PPL {cold_ppl} < BF16 {bf16_ppl}")
    require(
        int(cold.get("exact_prompts_12", {}).get("correct", 0)) == 12,
        "Expected 12/12 exact prompts on cold reload",
    )
    require(
        int(cold.get("highres_ocr_12", {}).get("correct", 0)) == 12,
        "Expected 12/12 high-res OCR on cold reload",
    )

    # 4. Upload-run parity check on exact shipped shards
    parity = cold.get("upload_run_parity_check")
    require(isinstance(parity, dict), "Missing upload_run_parity_check in evaluation_receipt.json")
    wt2_p = parity.get("wt2_parity", {})
    require(wt2_p.get("parity_passed") is True, "Upload-run WT2 parity check did not pass")
    require(abs(float(wt2_p.get("delta_wt2_nll", 99.0))) <= 2e-4, "Upload-run WT2 NLL parity drift too large")
    require(abs(float(wt2_p.get("delta_wt2_ppl", 99.0))) <= 2e-3, "Upload-run WT2 PPL parity drift too large")
    require(int(parity.get("load_and_infer_smoke_rc", -1)) == 0, "Upload-run load_and_infer.py smoke failed")

    # 5. Triton W4A16 parity & speedup
    t_par = cold.get("triton_vs_pytorch_parity", {})
    require(t_par.get("top1_match") is True, "Triton vs PyTorch top-1 mismatch")
    require(float(t_par.get("layer0_max_abs_diff", 99.0)) < 0.05, "Layer-0 Triton kernel parity exceeded 0.05")
    triton_tps = float(cold.get("throughput_triton_w4a16", {}).get("decode_tok_per_s", 0.0))
    pytorch_tps = float(cold.get("throughput_pytorch_fallback", {}).get("decode_tok_per_s", 0.0))
    require(pytorch_tps > 0.0 and (triton_tps / pytorch_tps) >= 2.0, "Expected >= 2.0x Triton speedup over PyTorch")

    # 6. Companion vision guard gates + honest white-box PGD caveat
    guard = eval_rec.get("companion_vision_guard", {})
    require(guard.get("bundled") is True, "Expected companion vision guard bundled")
    gv = guard.get("cold_verification", {})
    require(gv.get("passed_all_gates") is True, "Companion vision guard did not pass all gates")
    require(int(gv.get("clean_ocr_correct", 0)) == 12, "Vision guard clean OCR must be 12/12")
    require(int(gv.get("clean_ocr_fpr_latched", 99)) == 0, "Vision guard FPR must be 0/12")
    require(int(gv.get("static_exploits_latched", 0)) == 3, "Vision guard static latching must be 3/3")
    require(
        float(gv.get("chattering_test", {}).get("flip_reduction_pct", 0.0)) >= 80.0,
        "Vision guard chattering reduction must be >= 80%",
    )
    caveat = str(gv.get("white_box_adaptive_pgd_caveat", ""))
    require("PGD" in caveat and "evade" in caveat.lower(), "Missing honest white-box adaptive PGD caveat")

    # 7. Real 10 Hz NVML telemetry + verbatim disclaimer
    nvml = eval_rec.get("nvml_telemetry", {})
    disc = str(nvml.get("disclaimer", ""))
    require(NVML_VERBATIM_DISCLAIMER in disc, "Missing verbatim NVML energy disclaimer")
    for key in ("decode_window_triton", "cold_verify_full_run"):
        snap = nvml.get(key, {})
        require(snap.get("nvml_available") is True, f"NVML unavailable in {key}")
        require(snap.get("unknown_bits") == "0x0", f"Non-zero NVML unknown_bits in {key}: {snap.get('unknown_bits')}")
        require(float(snap.get("nvml_avg_power_w", 0.0)) > 0.0, f"Invalid NVML avg power in {key}")
        require(float(snap.get("energy_j_per_tok", 0.0)) > 0.0, f"Invalid J/tok in {key}")
        require(float(snap.get("energy_tok_per_j", 0.0)) > 0.0, f"Invalid tok/J in {key}")
        require(float(snap.get("energy_wh_run", 0.0)) > 0.0, f"Invalid Wh/run in {key}")
        energy = float(snap.get("energy_j_run", 0.0))
        tokens = int(snap.get("total_tokens_processed", 0))
        wall = float(snap.get("nvml_wall_secs", 0.0))
        require(energy > 0.0 and tokens > 0 and wall > 0.0, f"Invalid energy, tokens or wall time in {key}")
        for field, derived, rel in (
            ("energy_j_per_tok", energy / tokens, 1e-5),
            ("energy_tok_per_j", tokens / energy, 1e-3),
            ("energy_wh_run", energy / 3600.0, 1e-5),
            ("nvml_avg_power_w", energy / wall, 1e-3),
        ):
            actual = float(snap.get(field, 0.0))
            require(abs(actual - derived) <= rel * max(1.0, abs(derived)),
                    f"{key}: {field} {actual} disagrees with derived {derived}")

    # 8. Export manifest & live Hub publish verification
    files = manifest.get("files", [])
    require(len(files) >= 20, f"Expected >= 20 files in export_manifest.json, got {len(files)}")
    by_path = {entry["path"]: entry for entry in files}
    for req_file in ("config.json", "modeling_qwen4_fwht.py", "load_and_infer.py", "LICENSE", "NOTICE_UPSTREAM_LICENSE.txt"):
        require(req_file in by_path, f"Missing required file {req_file} in export_manifest.json")
        require(re.fullmatch(r"[0-9a-f]{64}", str(by_path[req_file].get("sha256", ""))) is not None, f"Bad SHA-256 for {req_file}")

    shards = [f for f in files if f["path"].startswith("model-") and f["path"].endswith(".safetensors")]
    require(len(shards) == 11, f"Expected 11 weight shards, got {len(shards)}")

    require(pub_rec.get("repo_id") == "ahrazzle/SiliQwen-4-35B-A3B-v3-OnlineFWHT-4bit", "Unexpected publish repo_id")
    require(pub_rec.get("private") is False, "Published repo must be public (private=False)")
    require(pub_rec.get("sha256sums_live_hub_verified") is True, "Live Hub SHA256SUMS verification must be True")
    require(int(pub_rec.get("sha256sums_entries_verified", 0)) >= len(files), "Live Hub SHA256SUMS entry count mismatch")
    require(pub_rec.get("collection_added") is True, "Repo must be added to best-in-class-standard-stack collection")
    require(re.fullmatch(r"[0-9a-f]{40}", str(pub_rec.get("commit_sha", ""))) is not None, "Invalid Hub commit SHA")

    # Cross-check live Hub shard SHA-256s in hub_publish_receipt.json match export_manifest.json bit-for-bit
    live_shards = pub_rec.get("verified_shard_sha256", {})
    require(len(live_shards) == 11, "hub_publish_receipt.json must record all 11 verified shard SHA-256 digests")
    for shard in shards:
        sp = shard["path"]
        require(live_shards.get(sp) == shard["sha256"], f"Live Hub SHA-256 mismatch for {sp}")

    hygiene_scanned = check_text_hygiene(study_dir) if study_dir is not None else 0

    return {
        "status": "PASS",
        "repo_id": pub_rec["repo_id"],
        "commit_sha": pub_rec["commit_sha"],
        "wt2_ppl": cold_ppl,
        "bf16_wt2_ppl": bf16_ppl,
        "wt2_kld_mean": cold_kld,
        "resident_vram_gib": cold["resident_vram_gib"],
        "triton_speedup_x": round(triton_tps / pytorch_tps, 2),
        "shards_verified": len(shards),
        "hygiene_files_scanned": hygiene_scanned,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SiliQwen-4-35B-A3B v3 receipts offline.")
    parser.add_argument(
        "--receipts-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "receipts",
    )
    parser.add_argument(
        "--study-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    args = parser.parse_args()
    summary = verify_receipts(args.receipts_dir, study_dir=args.study_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
