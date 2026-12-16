#!/usr/bin/env python3
"""Offline receipt and integrity verifier for SiliGemma-4-26B-A4B (Online-FWHT 4b/5b).

Pure Python stdlib, zero bare `assert` statements (safe under `-I -O -B` and
`-I -B -W error`). Validates the machine-readable H200 cold-reload verification,
bit-packed structural invariants, Triton vs PyTorch parity, disjoint WT2 KLD/PPL,
OCR/prompt gates, 10 Hz NVML telemetry, SHA256SUMS manifest coverage, Hub publish
receipt, and public leak hygiene.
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

_HOST_PREFIXES = (
    "/" + "home/",
    "/" + "Users/",
    "/" + "mnt/",
)
FORBIDDEN_PATTERNS = re.compile(
    r"("
    + "|".join(re.escape(p) for p in _HOST_PREFIXES)
    + r"|\bTrack[-_ ]S\d+\b|\bLPI-\d+\b|\bEXP-Q\d+\b|\bSOP-\d+\b|"
    r"\bCS-\d+\b|\bAUDIT-(?:S\d+|\d+)\b|\bHF-PUBLISH-\d+\b|\bKG-\d+\b|"
    r"hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|sk-[A-Za-z0-9]{20})",
    re.IGNORECASE,
)

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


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
        if fpath.name in {"verify_siligemma4_26b_receipts.py", "test_mutants.py"}:
            continue
        if fpath.suffix.lower() in {".json", ".md", ".txt", ".sh"} or fpath.name == "SHA256SUMS":
            txt = fpath.read_text(encoding="utf-8")
            match = FORBIDDEN_PATTERNS.search(txt)
            if match is not None:
                raise VerificationError(f"Forbidden leak pattern {match.group(0)!r} in {fpath.name}")
            scanned += 1
    return scanned


def verify_receipts(receipts_dir: Path, study_dir: Path | None = None) -> dict[str, Any]:
    eval_rec = load_json(receipts_dir / "evaluation_receipt.json")
    cold_rec = load_json(receipts_dir / "cold_verify_result.json")
    manifest = load_json(receipts_dir / "export_manifest.json")
    pub_rec = load_json(receipts_dir / "hub_publish_receipt.json")

    expected_repo = "ahrazzle/SiliGemma-4-26B-A4B-FWHT-PCWSC-DRQ-4bit"

    # 1. Provenance, license, and disjoint split accounting
    require(eval_rec.get("repo_id") == expected_repo, f"Unexpected eval repo_id: {eval_rec.get('repo_id')}")
    require(eval_rec.get("base_model") == "google/gemma-4-26B-A4B-it", "Unexpected base_model")
    require(
        eval_rec.get("base_revision") == "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        "Unexpected base_revision",
    )
    require(eval_rec.get("license") == "apache-2.0", "Upstream license must be apache-2.0")
    require(
        eval_rec.get("license_link") == "https://ai.google.dev/gemma/docs/gemma_4_license",
        "Unexpected license_link",
    )

    splits = eval_rec.get("disjoint_splits", {})
    require(splits.get("cal_eval_overlap") == 0, f"cal_eval_overlap must be 0, got {splits.get('cal_eval_overlap')}")
    require(
        bool(SHA256_HEX_RE.match(str(splits.get("cal_text_sha256", "")))),
        "cal_text_sha256 must be valid 64-hex SHA-256",
    )
    require(
        bool(SHA256_HEX_RE.match(str(splits.get("eval_text_sha256", "")))),
        "eval_text_sha256 must be valid 64-hex SHA-256",
    )
    require(
        splits.get("cal_text_sha256") != splits.get("eval_text_sha256"),
        "Calibration and evaluation text SHA-256 digests must differ",
    )
    require(int(splits.get("n_cal_passages", 0)) == 16, "Expected 16 calibration passages")
    require(int(splits.get("n_eval_passages", 0)) == 16, "Expected 16 disjoint WT2 eval passages")
    require(int(splits.get("n_eval_prompts", 0)) == 12, "Expected 12 exact prompts")
    require(int(splits.get("n_eval_ocr", 0)) == 12, "Expected 12 high-res OCR cards")

    # 2. Quantisation recipe invariants (Online-FWHT, no WT-NREM, no default REM)
    qcfg = eval_rec.get("quantization_config", {})
    require(qcfg.get("format") == "fwht_asym_int4_int5_v1", f"Unexpected format: {qcfg.get('format')}")
    require(qcfg.get("expert_bits") == 4 and qcfg.get("attn_vision_bits") == 5, "Expected 4b experts / 5b attn+vis")
    require(qcfg.get("group_size") == 128, "Expected group_size=128")
    require(qcfg.get("use_fwht") is True, "Online FWHT must be enabled")
    require(qcfg.get("routers_unquantized_bf16") is True, "Routers must remain unquantised BF16")
    require(qcfg.get("dense_mlp_unquantized_bf16") is True, "Dense MLPs must remain unquantised BF16")
    require(qcfg.get("wt_nrem_applied") is False, "WT-NREM must be disabled")
    require(qcfg.get("rem_applied") is False, "Default baked REM must be disabled")
    require(len(qcfg.get("quantized_expert_layers", [])) == 30, "Expected 30 quantised expert layers")
    require(len(qcfg.get("quantized_linear_names", [])) == 305, "Expected 305 quantised attn/vision linears")

    # 3. Cross-check cold_verify_result.json vs evaluation_receipt.json
    cold_ev = eval_rec.get("cold_subprocess_verification", {})
    res_vram = float(cold_rec.get("resident_vram_gib", 999.0))
    dec_vram = float(cold_rec.get("decode_peak_vram_gib", 999.0))
    require(math.isfinite(res_vram) and 0.0 < res_vram <= 16.0, f"Resident VRAM {res_vram} exceeds 16.0 GiB")
    require(math.isfinite(dec_vram) and res_vram <= dec_vram <= 16.0, f"Decode peak VRAM {dec_vram} exceeds 16.0 GiB")
    require(
        abs(res_vram - float(cold_ev.get("resident_vram_gib", -1.0))) < 1e-6,
        "Mismatch in resident_vram_gib between cold_verify_result.json and evaluation_receipt.json",
    )

    struct = cold_rec.get("structure", {})
    require(struct == cold_ev.get("structure"), "Structure mismatch between cold and eval receipts")
    require(struct.get("meta_tensors") == 0, "Expected 0 meta tensors after cold load")
    require(struct.get("fwht_int4_expert_layers") == 30, "Expected 30 FwhtAsymInt4Experts layers")
    require(struct.get("total_experts") == 3840, "Expected 3,840 total experts")
    require(struct.get("fwht_int5_linears") == 305, "Expected 305 FwhtAsymInt5Linear modules")
    require(struct.get("bf16_routers") == 30, "Expected 30 unquantised BF16 routers")
    require(struct.get("bf16_dense_mlp_linears") == 90, "Expected 90 unquantised BF16 dense MLP linears")
    require(
        struct.get("lm_head_tied_to_embed_tokens") is True and float(struct.get("lm_head_embed_max_diff", 1.0)) == 0.0,
        "lm_head must remain tied to embed_tokens with 0.0 max diff",
    )

    # 4. Triton vs PyTorch FP32 parity & throughput
    parity = cold_rec.get("triton_vs_pytorch_parity", {})
    require(parity == cold_ev.get("triton_vs_pytorch_parity"), "Triton parity mismatch between receipts")
    for prefix in ("moe_l0", "attn_q0_k2816", "attn_o_full", "vision_dn0_k4304"):
        max_abs = float(parity.get(f"{prefix}_max_abs", 999.0))
        cos_val = float(parity.get(f"{prefix}_cos", 0.0))
        require(max_abs < 0.05 and cos_val > 0.9995, f"Single-layer Triton parity failed on {prefix}: {max_abs}, {cos_val}")
    require(parity.get("full_30l_cached_step_top1_match") is True, "30-layer cached decode top-1 must match")
    require(float(parity.get("full_30l_cached_step_cos", 0.0)) > 0.99, "30-layer cached decode cosine must exceed 0.99")

    thr_tri = float(cold_rec.get("throughput_triton_w4a16_w5a16", {}).get("decode_tok_per_s", 0.0))
    thr_fb = float(cold_rec.get("throughput_pytorch_fallback", {}).get("decode_tok_per_s", 0.0))
    require(thr_tri > thr_fb > 0.0, f"Expected Triton decode ({thr_tri}) > PyTorch fallback ({thr_fb})")

    # 5. Disjoint WT2 KLD, OCR, Exact Prompts, and standalone smoke gates
    wt2 = cold_rec.get("wt2_disjoint_test", {})
    require(wt2 == cold_ev.get("wt2_disjoint_test"), "WT2 mismatch between cold and eval receipts")
    kld = float(wt2.get("wt2_kld_mean", 999.0))
    ppl = float(wt2.get("wt2_ppl", 999.0))
    require(math.isfinite(kld) and 0.0 < kld <= 0.065, f"Disjoint WT2 KLD {kld} exceeds 0.065 release gate")
    require(math.isfinite(ppl) and 0.0 < ppl < 65.0, f"Unexpected disjoint WT2 PPL {ppl}")
    require(int(wt2.get("n_passages", 0)) == 16, "Expected 16 WT2 test passages")

    prompts = cold_rec.get("exact_prompts_12", {})
    require(int(prompts.get("correct", 0)) == 12 and int(prompts.get("total", 0)) == 12, "Exact prompts must be 12/12")
    ocr = cold_rec.get("highres_ocr_12", {})
    require(int(ocr.get("correct", 0)) == 12 and int(ocr.get("total", 0)) == 12, "High-res OCR must be 12/12")

    smoke = cold_rec.get("load_and_infer_smoke", {})
    require(smoke == cold_ev.get("load_and_infer_smoke"), "Smoke receipt mismatch")
    require(
        smoke.get("text_returncode") == 0
        and smoke.get("text_exact_888") is True
        and smoke.get("image_returncode") == 0
        and smoke.get("image_exact_serial") is True,
        f"Standalone load_and_infer smoke gate failed: {smoke}",
    )

    # 6. 10 Hz NVML telemetry & verbatim disclaimer
    nvml_block = eval_rec.get("nvml_telemetry", {})
    require(NVML_VERBATIM_DISCLAIMER in str(nvml_block.get("disclaimer", "")), "Missing verbatim NVML disclaimer")
    for wname in ("decode_window_triton", "cold_verify_full_run", "build_run"):
        w = nvml_block.get(wname, {})
        require(w.get("nvml_available") is True, f"NVML unavailable in {wname}")
        require(w.get("unknown_bits") == "0x0", f"Non-zero NVML unknown_bits in {wname}: {w.get('unknown_bits')}")
        require(float(w.get("nvml_avg_power_w", 0.0)) > 0.0, f"Non-positive power in {wname}")
        require(float(w.get("energy_j_per_tok", 0.0)) > 0.0, f"Non-positive J/tok in {wname}")
        require(float(w.get("energy_tok_per_j", 0.0)) > 0.0, f"Non-positive tok/J in {wname}")
        require(float(w.get("energy_wh_run", 0.0)) > 0.0, f"Non-positive Wh in {wname}")
        energy = float(w.get("energy_j_total", 0.0))
        tokens = int(w.get("tokens_measured", 0))
        wall = float(w.get("wall_secs", 0.0))
        require(energy > 0.0 and tokens > 0 and wall > 0.0, f"Non-positive energy, tokens or wall time in {wname}")
        for field, derived, rel in (
            ("energy_j_per_tok", energy / tokens, 1e-5),
            ("energy_tok_per_j", tokens / energy, 1e-3),
            ("energy_wh_run", energy / 3600.0, 1e-5),
            ("nvml_avg_power_w", energy / wall, 1e-3),
        ):
            actual = float(w.get(field, 0.0))
            require(abs(actual - derived) <= rel * max(1.0, abs(derived)),
                    f"{wname}: {field} {actual} disagrees with derived {derived}")
        require(NVML_VERBATIM_DISCLAIMER in str(w.get("methodology_disclaimer", "")), f"Missing disclaimer in {wname}")

    # 7. Export manifest & Hub publication receipt consistency
    require(manifest.get("repo_id") == expected_repo, "Unexpected manifest repo_id")
    mfiles = manifest.get("files", [])
    require(isinstance(mfiles, list) and len(mfiles) == int(manifest.get("num_files", -1)), "Manifest num_files mismatch")
    file_map = {str(item["path"]): item for item in mfiles}
    for req_file in (
        "README.md",
        "LICENSE",
        "NOTICE_UPSTREAM_LICENSE.txt",
        "config.json",
        "modeling_gemma4_fwht.py",
        "load_and_infer.py",
        "evaluation_receipt.json",
        "model.safetensors.index.json",
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
    ):
        require(req_file in file_map, f"Missing required file {req_file} in export_manifest.json")
        require(
            bool(SHA256_HEX_RE.match(str(file_map[req_file].get("sha256", "")))),
            f"Invalid SHA-256 in export_manifest.json for {req_file}",
        )
        require(int(file_map[req_file].get("size_bytes", 0)) > 0, f"Non-positive size for {req_file}")

    total_bytes = sum(int(item["size_bytes"]) for item in mfiles)
    require(total_bytes == int(manifest.get("total_bytes", -1)), "Manifest total_bytes sum mismatch")

    require(pub_rec.get("repo_id") == expected_repo, "Unexpected hub_publish_receipt repo_id")
    require(pub_rec.get("private") is False, "Published repo must be public (private == False)")
    require(pub_rec.get("disabled") is False and pub_rec.get("gated") is False, "Published repo must not be gated/disabled")
    require(bool(COMMIT_SHA_RE.match(str(pub_rec.get("commit_sha", "")))), "Invalid Hub commit_sha")
    require(pub_rec.get("all_lfs_sha256_match") is True, "Hub LFS SHA-256 verification must be True")
    require(pub_rec.get("collection_verified") is True, "Hub collection membership must be verified")
    require(
        pub_rec.get("collection_slug") == "ahrazzle/best-in-class-standard-stack-6b060e6988afd65942cd7768",
        "Unexpected collection_slug",
    )
    require(
        int(pub_rec.get("num_files_verified", 0)) == len(mfiles) + 1,
        "Hub verified file count must equal manifest files + SHA256SUMS",
    )

    scanned_files = check_text_hygiene(study_dir) if study_dir is not None else 0

    return {
        "status": "PASS",
        "repo_id": expected_repo,
        "commit_sha": pub_rec["commit_sha"],
        "resident_vram_gib": res_vram,
        "decode_peak_vram_gib": dec_vram,
        "wt2_kld_mean": kld,
        "wt2_ppl": ppl,
        "exact_prompts": f"{prompts['correct']}/{prompts['total']}",
        "highres_ocr": f"{ocr['correct']}/{ocr['total']}",
        "triton_tok_per_s": thr_tri,
        "scanned_text_files": scanned_files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SiliGemma-4-26B-A4B Online-FWHT release receipts.")
    default_study = Path(__file__).resolve().parent.parent
    parser.add_argument("--study-dir", type=Path, default=default_study)
    args = parser.parse_args()
    summary = verify_receipts(args.study_dir / "receipts", study_dir=args.study_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
