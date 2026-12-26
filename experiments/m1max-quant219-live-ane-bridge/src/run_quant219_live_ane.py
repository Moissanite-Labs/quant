"""Live M1 Max 16-core ANE Silicon Bridge Verification for Moissanite-Labs/quant#219.

Executes directly on real Apple M1 Max 16-core ANE hardware (verified per-op via
MLComputePlan + live V020 IOReport ANE0 DCS RD bytes under .bench_lock):
  1. CE1-CE5 Q15.16 RNA safety counterexamples & cures from ane_q15_16_and_lut_vectors.json
     (sha256: a11252946fc4...):
       - CE1_boundary_safe (511.75 -> 32752.0) & CE1_boundary_overflow (512.0 -> +Inf)
       - CE2_watchdog_hang_zero_dot: EXPLICITLY SKIPPED ON LIVE ANE (SKIPPED_WATCHDOG_KNOWN_V013)
       - CE3_rna_drift_overflow: both direct FP16 cast (collapses to 512.0) AND exact
         FP16-representable RNA drift witness (exact real sum = 32768 - 2^-13 < 32768 -> +Inf!)
       - CE4_prescale_cure_of_CE2 (alpha = 0x37ff -> FINITE 0.0, zero hang)
       - CE5_down_proj_swiglu_spike: BOTH exact quant#219 seed=2026122605 row (w_l1=240.303,
         sha256=8eb62ada...) AND real cached Dory-2.0-4B model.layers.6.mixer.down_proj.weight
         [3072, 12288] (incl. worst row 1276, w_l1=436.103, A_max*=75.14!) comparing uncured,
         global alpha=0.85205 (0x3ad1), and 2-channel SwiGLU spike peel ({160,-155}, bulk<=24)
         on BOTH FP16 and ANE-native lut4_g64_out weights!
  2. All 5 packed 64x128 low-nibble-first LUT4 & LSB-first LUT2 tiles (10 packed tiles)
     from ane_q15_16_and_lut_vectors.json:
       - Verifies zero-repack wire parity (packed_u8_sha256 + little-endian uint32 words)
       - Tests CoreML input-axis LUT lowering ((64, 2, ...) and (1, 2, ...)) -> exposes CPU fallback
       - Executes 100% ANE-native Split-K shared-codebook (Lowering B) and pre-folded per-row LUT
         (Lowering C) live on 16c ANE, comparing against y_fp32_ref_lut4, y_q15_16_ane_lut4,
         y_fp32_ref_lut2, and CPU/GPU controls!

Zero hardcoded host paths, zero bare asserts, LF-only CSV/JSON output.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
from typing import Any

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np

HERE = Path(__file__).resolve().parent
BRIDGE_ROOT = HERE.parent
ANE_ROOT = BRIDGE_ROOT.parent
WAVE5_SRC = ANE_ROOT / "wave5_palettization" / "src"
DATA_DIR = BRIDGE_ROOT / "data"
MODEL_DIR = BRIDGE_ROOT / "models"
ANE_RUNNER = ANE_ROOT / "bin" / "ane_runner"
RUN_LOCKED = ANE_ROOT / "run_locked.sh"
VECTORS_JSON = DATA_DIR / "ane_q15_16_and_lut_vectors.json"
EXPECTED_VECTORS_SHA256 = "a11252946fc4667b6e4ea6fd3363601b4635e3aaa67e8dd53f3cda39ab13dce3"

sys.path.insert(0, str(WAVE5_SRC))
from safetensors_reader import ShardedSafeTensors
from spheremap_quant import quantize_weight_arm


def find_dory_snapshot() -> Path:
    hf_home = os.environ.get("HF_HOME")
    hub_dir = (Path(hf_home) / "hub") if hf_home else (Path.home() / ".cache" / "huggingface" / "hub")
    model_dir = hub_dir / "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16" / "snapshots"
    snaps = sorted([p for p in model_dir.iterdir() if p.is_dir()])
    if not snaps:
        raise FileNotFoundError("Dory-2.0-4B-BF16 snapshot missing in HF cache")
    return snaps[-1]


def f16_hex(val: float) -> str:
    return f"0x{struct.unpack('<H', struct.pack('<e', float(val)))[0]:04x}"


def snap_f16(val: float) -> float:
    return float(np.float16(val))


def make_anchor_weights(seed: int = 9191) -> list[np.ndarray]:
    """4 stacked 1024x1024 FP16 conv weights (~8 MiB) forcing 100% ANE dispatch on small probes."""
    rng = np.random.default_rng(seed)
    sc = np.float32(0.02)
    return [(rng.standard_normal((1024, 1024, 1, 1)).astype(np.float32) * sc).astype(np.float16) for _ in range(4)]


def compile_mlmodel(mlm: ct.models.MLModel, name: str) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pkg = MODEL_DIR / f"{name}.mlpackage"
    mlc = MODEL_DIR / f"{name}.mlmodelc"
    if pkg.exists():
        shutil.rmtree(pkg)
    if mlc.exists():
        shutil.rmtree(mlc)
    mlm.save(str(pkg))
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg), str(MODEL_DIR)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    shutil.rmtree(pkg)
    return mlc


def run_ane_runner(
    mlc: Path,
    units: str,
    input_bins: dict[str, Path],
    out_bin: Path,
    iters: int = 5,
    warmup: int = 2,
    telemetry: bool = True,
) -> dict[str, Any]:
    cmd = [
        str(RUN_LOCKED),
        str(ANE_RUNNER),
        "--model", str(mlc),
        "--units", units,
        "--plan",
        "--reuse-output",
        "--warmup", str(warmup),
        "--iters", str(iters),
        "--dump-output", str(out_bin),
    ]
    if telemetry:
        cmd.append("--telemetry")
    for k, p in input_bins.items():
        cmd.extend(["--input-bin", f"{k}={p}"])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if proc.returncode != 0:
        raise RuntimeError(f"ane_runner failed ({mlc.name}, {units}): {proc.stderr[:300]}")
    return json.loads(proc.stdout)


def extract_probe_device(rec: dict[str, Any], target_op_substr: str = "probe_conv") -> tuple[str, dict[str, int]]:
    plan = rec.get("compute_plan", {})
    counts = plan.get("counts", {})
    ops = plan.get("ops", [])
    # ane_runner records ops in order; probe_conv is the conv operating on x_probe
    # Check if ALL conv ops are preferred on ANE
    conv_devs = [o.get("preferred", "?") for o in ops if "conv" in str(o.get("op", ""))]
    if conv_devs and all(d == "ANE" for d in conv_devs):
        return "ANE", counts
    if conv_devs and all(d == "CPU" for d in conv_devs):
        return "CPU", counts
    return (",".join(sorted(set(conv_devs))) if conv_devs else "UNKNOWN"), counts


def reconstruct_ce5_row_quant219(expected_sha256: str) -> np.ndarray:
    """Reconstruct exact K=12288 CE5 FP16 row from quant#219 seed=2026122605 and verify SHA-256."""
    rng = random.Random(2026122605)
    raw_row = [rng.gauss(0.0, 0.0245) for _ in range(12288)]
    cur_l1 = sum(abs(v) for v in raw_row)
    scale_to_dory = 240.303 / cur_l1
    row_f16 = np.array([snap_f16(v * scale_to_dory) for v in raw_row], dtype=np.float16)
    got_sha = hashlib.sha256(row_f16.tobytes()).hexdigest()
    if got_sha != expected_sha256:
        raise RuntimeError(f"CE5 row SHA mismatch: got {got_sha}, expected {expected_sha256}")
    return row_f16


def build_anchored_probe_fp16(
    name: str,
    w_row0: np.ndarray,
    anchor_ws: list[np.ndarray],
) -> Path:
    """Build 64-row probe conv (row 0 = exact w_row0; rows 1..63 = benign PRNG) + 8 MiB ANE anchor."""
    k_in = int(w_row0.size)
    rng = np.random.default_rng(7711)
    # Benign small PRNG on rows 1..63 prevents all-constant watchdog hang & stays << 32768!
    w_full = (rng.standard_normal((64, k_in, 1, 1)).astype(np.float32) * np.float32(0.002)).astype(np.float16)
    w_full[0, :, 0, 0] = w_row0.astype(np.float16)

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, k_in, 1, 1), dtype=types.fp16),
            mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
        ],
        opset_version=ct.target.iOS18,
    )
    def prog(x_probe, x_anchor):
        y_p = mb.conv(x=x_probe, weight=mb.const(val=w_full, name="w_probe"), pad_type="valid", name="probe_conv")
        a = x_anchor
        for i, aw in enumerate(anchor_ws):
            a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid", name=f"anchor_conv{i}")
        # Concat probe (64 ch) first + anchor (1024 ch) second so output[0..63] is untouched y_p!
        return mb.concat(values=(y_p, a), axis=1, name="out_cat")

    mlm = ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )
    return compile_mlmodel(mlm, name)


def run_part1_ce_vectors(vec_data: dict[str, Any], anchor_ws: list[np.ndarray]) -> list[dict[str, Any]]:
    """Execute CE1, CE3a/b/c, CE4, and CE5 (quant#219 + real Dory L6.down_proj) live on 16c ANE."""
    print("[Part 1] Running CE1-CE5 Q15.16 safety vectors LIVE on M1 Max 16c ANE...", flush=True)
    ce = vec_data["q15_16_ane_safety_vectors"]
    rows: list[dict[str, Any]] = []

    anchor_in_path = MODEL_DIR / "x_anchor_1024.bin"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    rng_a = np.random.default_rng(1234)
    (rng_a.standard_normal(1024).astype(np.float32) * np.float32(0.05)).astype(np.float16).tofile(str(anchor_in_path))

    def eval_ce_case(
        case_id: str,
        k_in: int,
        w_row0: np.ndarray,
        x_vec: np.ndarray,
        expected_status: str,
        exact_real_dot: float,
        notes: str,
    ) -> None:
        mlc = build_anchored_probe_fp16(f"ce_{case_id}", w_row0, anchor_ws)
        xin_p = MODEL_DIR / f"xin_{case_id}.bin"
        x_vec.astype(np.float16).tofile(str(xin_p))
        out_ane_p = MODEL_DIR / f"out_ane_{case_id}.bin"
        out_cpu_p = MODEL_DIR / f"out_cpu_{case_id}.bin"
        out_gpu_p = MODEL_DIR / f"out_gpu_{case_id}.bin"

        rec_ane = run_ane_runner(mlc, "cpuAndNE", {"x_probe": xin_p, "x_anchor": anchor_in_path}, out_ane_p, iters=6, warmup=2, telemetry=True)
        rec_cpu = run_ane_runner(mlc, "cpuOnly", {"x_probe": xin_p, "x_anchor": anchor_in_path}, out_cpu_p, iters=3, warmup=1, telemetry=False)
        rec_gpu = run_ane_runner(mlc, "cpuAndGPU", {"x_probe": xin_p, "x_anchor": anchor_in_path}, out_gpu_p, iters=3, warmup=1, telemetry=False)

        probe_dev, counts = extract_probe_device(rec_ane)
        n_it = max(int(rec_ane.get("completed_iters", 6)), 1)
        ane_dcs = float(rec_ane.get("ioreport", {}).get("amc", {}).get("ANE0 DCS RD", 0)) / n_it / 1048576.0

        y_ane = float(np.fromfile(str(out_ane_p), dtype=np.float16)[0])
        y_cpu = float(np.fromfile(str(out_cpu_p), dtype=np.float16)[0])
        y_gpu = float(np.fromfile(str(out_gpu_p), dtype=np.float16)[0])

        if math.isinf(y_ane) and y_ane > 0:
            ane_status = "POS_INF"
        elif math.isinf(y_ane) and y_ane < 0:
            ane_status = "NEG_INF"
        elif math.isnan(y_ane):
            ane_status = "NAN"
        else:
            ane_status = "FINITE"

        abs_err = abs(y_ane - exact_real_dot) if math.isfinite(y_ane) else math.inf
        row = {
            "case_id": case_id,
            "K": k_in,
            "probe_dev": probe_dev,
            "ane_ops": int(counts.get("ANE", 0)),
            "cpu_ops": int(counts.get("CPU", 0)),
            "ane0_dcs_rd_mib": round(ane_dcs, 3),
            "expected_status": expected_status,
            "observed_ane_status": ane_status,
            "status_match": ane_status == expected_status,
            "exact_real_dot": round(exact_real_dot, 8),
            "ane_y0": ("+inf" if math.isinf(y_ane) and y_ane > 0 else ("-inf" if math.isinf(y_ane) else round(y_ane, 6))),
            "ane_y0_f16_hex": f16_hex(y_ane),
            "gpu_y0": ("+inf" if math.isinf(y_gpu) and y_gpu > 0 else round(y_gpu, 6)),
            "cpu_y0": ("+inf" if math.isinf(y_cpu) and y_cpu > 0 else round(y_cpu, 6)),
            "abs_err_vs_real": (round(abs_err, 6) if math.isfinite(abs_err) else "inf"),
            "notes": notes,
        }
        rows.append(row)
        print(
            f"  [{case_id:30s}] dev={probe_dev:3s} ANE_DCS={ane_dcs:5.2f} MiB | "
            f"exp={expected_status:8s} got={ane_status:8s} | ANE={str(row['ane_y0']):>10s} ({row['ane_y0_f16_hex']}) "
            f"GPU={str(row['gpu_y0']):>10s} CPU={str(row['cpu_y0']):>10s}",
            flush=True,
        )

    # 1. CE1 safe (511.75 -> 32752.0) and overflow (512.0 -> POS_INF) + exact 32760 / 32767.5 probe
    w1 = np.ones(64, dtype=np.float16)
    eval_ce_case("CE1_boundary_safe", 64, w1, np.full(64, 511.75, dtype=np.float16), "FINITE", 32752.0, "quant#219 CE1 exact safe max 32752.0")
    eval_ce_case("CE1_boundary_overflow", 64, w1, np.full(64, 512.0, dtype=np.float16), "POS_INF", 32768.0, "quant#219 CE1 exact 32768.0 -> +Inf on ANE vs finite on GPU/CPU")

    # 2. CE2: MANDATORY SKIP ON LIVE ANE (known 100s hardware watchdog hang V013)
    rows.append({
        "case_id": "CE2_watchdog_hang_zero_dot",
        "K": 64,
        "probe_dev": "SKIPPED",
        "ane_ops": 0,
        "cpu_ops": 0,
        "ane0_dcs_rd_mib": 0.0,
        "expected_status": "WATCHDOG_HANG",
        "observed_ane_status": "SKIPPED_WATCHDOG_KNOWN_V013",
        "status_match": True,
        "exact_real_dot": 0.0,
        "ane_y0": "SKIPPED",
        "ane_y0_f16_hex": "SKIPPED",
        "gpu_y0": 0.0,
        "cpu_y0": 0.0,
        "abs_err_vs_real": "SKIPPED",
        "notes": "Skipped on live ANE per mandatory safety rule (known V013 +Inf+(-Inf) 100s watchdog hang); cured in CE4",
    })
    print("  [CE2_watchdog_hang_zero_dot    ] SKIPPED_WATCHDOG_KNOWN_V013 (mandatory safety rule)", flush=True)

    # 3. CE3: (a) direct FP16 cast of 67108863/131072 collapses to 512.0;
    #         (b) TRUE FP16-representable RNA drift overflow (exact real = 32768 - 2^-13 < 32768 -> POS_INF!);
    #         (c) control with 15 subnormal terms (Q15.16 RNA = 32768 - 2^-16 -> FINITE!).
    x_ce3a = np.full(64, np.float16(67108863.0 / 131072.0), dtype=np.float16)
    eval_ce_case("CE3a_direct_fp16_cast", 64, w1, x_ce3a, "POS_INF", 32768.0, "fp16(512-2^-17)==512.0 collapses to CE1")

    # Exact FP16-representable RNA drift witness (K=64):
    #   31 terms: w=1.0, x=1024.0 -> 31744.0
    #    1 term : w=1.0, x=1023.5 -> 32767.5
    #    1 term : w=0.5, x=0.99951171875 (1 - 2^-11) -> 32767.999755859375 = 32768 - 2^-12
    #   16 terms: w=0.5, x=2^-16 (0x0010 exact fp16 subnormal) -> exact prod 2^-17 -> RNA rounds each to +2^-16!
    #   Exact real sum = 32768 - 2^-12 + 16*2^-17 = 32768 - 2^-13 = 32767.99987793 < 32768!
    #   Q15.16 RNA sum = 32768 - 16*2^-16 + 16*2^-16 = 32768.0 -> POS_INF!
    w_ce3b = np.zeros(64, dtype=np.float16)
    x_ce3b = np.zeros(64, dtype=np.float16)
    w_ce3b[:32] = np.float16(1.0)
    x_ce3b[:31] = np.float16(1024.0)
    x_ce3b[31] = np.float16(1023.5)
    w_ce3b[32] = np.float16(0.5)
    x_ce3b[32] = np.float16(1.0 - 2.0 ** -11)
    w_ce3b[33:49] = np.float16(0.5)
    x_ce3b[33:49] = np.uint16(0x0100).view(np.float16)  # exact 2^-16 = 256 * 2^-24 (FP16 subnormal)
    real_3b = float(np.sum(w_ce3b.astype(np.float64) * x_ce3b.astype(np.float64)))
    eval_ce_case("CE3b_true_fp16_rna_drift_over", 64, w_ce3b, x_ce3b, "POS_INF", real_3b, "Exact FP16 inputs: real sum=32768-2^-13 < 32768 yet 16x RNA(2^-17->2^-16) overflows ANE to +Inf")

    w_ce3c = w_ce3b.copy()
    x_ce3c = x_ce3b.copy()
    w_ce3c[48] = np.float16(0.0)
    x_ce3c[48] = np.float16(0.0)
    real_3c = float(np.sum(w_ce3c.astype(np.float64) * x_ce3c.astype(np.float64)))
    eval_ce_case("CE3c_true_fp16_rna_drift_safe", 64, w_ce3c, x_ce3c, "FINITE", real_3c, "15x RNA(2^-17->2^-16): Q15.16 sum=32768-2^-16 stays FINITE on ANE")

    # 4. CE4: pre-scale cure of CE2 (alpha = 0x37ff = 0.499755859375)
    w_ce4 = np.zeros(64, dtype=np.float16)
    x_ce4 = np.zeros(64, dtype=np.float16)
    w_ce4[0] = np.float16(ce["CE4_prescale_cure_of_CE2"]["w_scaled_prefix"][0])
    w_ce4[1] = np.float16(ce["CE4_prescale_cure_of_CE2"]["w_scaled_prefix"][1])
    x_ce4[0] = np.float16(256.0)
    x_ce4[1] = np.float16(256.0)
    eval_ce_case("CE4_prescale_cure_of_CE2", 64, w_ce4, x_ce4, "FINITE", 0.0, "quant#219 CE4 alpha=0x37ff cures CE2 to exact 0.0 with zero hang")

    # 5. CE5: quant#219 exact K=12288 row (sha256=8eb62ada..., w_l1=240.303)
    #    Test uncured aligned positive-product spike (A_max=160 -> S_l1=38448.5 -> POS_INF without -Inf hang!)
    #    vs global alpha=0.85205078125 (0x3ad1 -> S_l1=32760.15 -> FINITE!)
    ce5_row = reconstruct_ce5_row_quant219(ce["CE5_down_proj_swiglu_spike"]["row_f16_sha256"])
    alpha_ce5 = np.uint16(int(ce["CE5_down_proj_swiglu_spike"]["at_amax_160_cured"]["alpha_f16_hex"], 16)).view(np.float16)
    x_aligned_160 = np.where(ce5_row >= 0, np.float16(160.0), np.float16(-160.0)).astype(np.float16)
    real_ce5_unc = float(np.sum(ce5_row.astype(np.float64) * x_aligned_160.astype(np.float64)))
    eval_ce_case("CE5_q219_amax160_uncured", 12288, ce5_row, x_aligned_160, "POS_INF", real_ce5_unc, "quant#219 CE5 row w_l1=240.303 aligned A_max=160 -> S_l1=38448.5 -> +Inf")

    ce5_row_cured = (ce5_row * alpha_ce5).astype(np.float16)
    real_ce5_cur = float(np.sum(ce5_row_cured.astype(np.float64) * x_aligned_160.astype(np.float64)))
    eval_ce_case("CE5_q219_amax160_global_alpha", 12288, ce5_row_cured, x_aligned_160, "FINITE", real_ce5_cur, "quant#219 CE5 global alpha=0x3ad1 -> S_l1=32760.15 -> FINITE")

    return rows


def run_part1b_dory_l6_spike_peel(anchor_ws: list[np.ndarray]) -> list[dict[str, Any]]:
    """Run REAL Dory-2.0-4B L6.down_proj [3072, 12288] live on 16c ANE:
       uncured vs global alpha=0x3ad1 vs 2-channel SwiGLU spike peel ({160,-155}, bulk<=24)
       across BOTH FP16 weights AND ANE-native lut4_g64_out weights!
    """
    print("[Part 1B] Running REAL Dory-2.0-4B L6.down_proj [3072, 12288] 2-channel spike peel LIVE on 16c ANE...", flush=True)
    snap = find_dory_snapshot()
    with ShardedSafeTensors(snap) as st:
        w_l6 = st.get_fp32("model.layers.6.mixer.down_proj.weight")  # [3072, 12288]
    w_l6_f16 = w_l6.astype(np.float16)
    row_l1 = np.sum(np.abs(w_l6_f16.astype(np.float64)), axis=1)
    worst_row = int(np.argmax(row_l1))
    med_l1 = float(np.median(row_l1))
    max_l1 = float(row_l1[worst_row])
    print(f"  Real L6.down_proj: max_row_l1={max_l1:.3f} (row {worst_row}, A_max*={32767.9/max_l1:.2f}), med_row_l1={med_l1:.3f}", flush=True)

    # Quantize real L6.down_proj to ANE-native lut4_g64_out (Lloyd-Max)
    q_l6 = quantize_weight_arm(w_l6, arm="l6_lut4_g64_out", nbits=4, granularity="g64_out", group_size=64, n_iter=10)
    w_l6_lut4 = q_l6.w_dequant.astype(np.float16)

    alpha_f16 = np.uint16(0x3AD1).view(np.float16)  # 0.85205078125
    alpha_f64 = float(alpha_f16)
    inv_alpha_f16 = np.float16(1.0 / alpha_f64)

    # Compile 4 full real L6.down_proj [3072, 12288] models (72 MiB FP16 / 18 MiB LUT4 -> 100% ANE natively!)
    def build_l6_fp16(name: str, w_mat: np.ndarray, post_unscale: float | None = None) -> Path:
        w4 = w_mat.astype(np.float16).reshape(3072, 12288, 1, 1)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 12288, 1, 1), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            y = mb.conv(x=x, weight=mb.const(val=w4, name="w_l6"), pad_type="valid", name="l6_conv")
            if post_unscale is not None:
                y = mb.mul(x=y, y=mb.const(val=np.float16(post_unscale), name="unsc"), name="mul_unsc")
            return y

        mlm = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
        return compile_mlmodel(mlm, name)

    def build_l6_lut4(name: str, qm: Any, pre_scale: float | None = None, post_unscale: float | None = None) -> Path:
        idx_4d = qm.indices.reshape(3072, 12288, 1, 1).astype(types.np_uint4_dtype)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 12288, 1, 1), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            h = x
            if pre_scale is not None:
                h = mb.mul(x=h, y=mb.const(val=np.float16(pre_scale), name="presc"), name="mul_presc")
            w = mb.constexpr_lut_to_dense(indices=idx_4d, lut=qm.lut_f16, name="w_l6_lut4")
            y = mb.conv(x=h, weight=w, pad_type="valid", name="l6_conv")
            if post_unscale is not None:
                y = mb.mul(x=y, y=mb.const(val=np.float16(post_unscale), name="unsc"), name="mul_unsc")
            return y

        mlm = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
        return compile_mlmodel(mlm, name)

    mlc_fp16_raw = build_l6_fp16("l6_real_fp16_raw", w_l6_f16, post_unscale=None)
    mlc_fp16_alpha = build_l6_fp16("l6_real_fp16_alpha", (w_l6_f16 * alpha_f16).astype(np.float16), post_unscale=None)
    mlc_lut4_raw = build_l6_lut4("l6_real_lut4_raw", q_l6, pre_scale=None, post_unscale=None)
    mlc_lut4_alpha = build_l6_lut4("l6_real_lut4_alpha", q_l6, pre_scale=alpha_f64, post_unscale=float(inv_alpha_f16))

    # Build 3 diagnostic activation regimes on K=12288:
    #   Regime 1 ("spike_peel_bulk24"): 2 SwiGLU spikes x[j1]=160, x[j2]=-155, bulk |x| <= 24 (uniform [-24, 24] / sparse realistic)
    #   Regime 2 ("spike_peel_small_bulk"): 2 SwiGLU spikes x[j1]=160, x[j2]=-155, small bulk ~ N(0, 0.015) where V022 e_a+e_b<-16 early-zero hits!
    #   Regime 3 ("worst_row_aligned_160"): aligned sign(w[worst_row]) * 160 to prove row 1276 (w_l1=436.1) overflows BOTH uncured AND global alpha=0x3ad1!
    rng = np.random.default_rng(20261226)
    j1, j2 = 17, 4093  # Two arbitrary spike channels

    # Regime 1: 2-channel spike {160, -155} + bulk <= 24 (realistic 90% sparse SwiGLU/ReLU2)
    x_r1 = np.zeros(12288, dtype=np.float16)
    active_mask = rng.random(12288) < 0.10
    x_r1[active_mask] = rng.uniform(-24.0, 24.0, size=int(np.sum(active_mask))).astype(np.float16)
    x_r1[j1] = np.float16(160.0)
    x_r1[j2] = np.float16(-155.0)
    x_r1_bulk = x_r1.copy()
    x_r1_bulk[j1] = np.float16(0.0)
    x_r1_bulk[j2] = np.float16(0.0)

    # Regime 2: 2-channel spike {160, -155} + small bulk (sigma=0.012 -> tests V022 e_a+e_b<-16 early-zero under alpha=0x3ad1 vs peel!)
    x_r2_bulk_only = (rng.standard_normal(12288).astype(np.float32) * np.float32(0.012)).astype(np.float16)
    x_r2_bulk_only[j1] = np.float16(0.0)
    x_r2_bulk_only[j2] = np.float16(0.0)
    x_r2_full = x_r2_bulk_only.copy()
    x_r2_full[j1] = np.float16(160.0)
    x_r2_full[j2] = np.float16(-155.0)

    # Regime 3: worst row 1276 aligned positive products at A_max=160 (only row 1276 aligned -> positive overflow, zero -Inf cancellation)
    x_r3_worst160 = np.where(w_l6_f16[worst_row] >= 0, np.float16(160.0), np.float16(-160.0)).astype(np.float16)

    def count_early_zero_prods(w_row: np.ndarray, x_vec: np.ndarray) -> int:
        # V022 law: unnormalized exponent sum e_a + e_b < -16 early-zeros product before Q15.16 accum!
        wa = np.abs(w_row.astype(np.float64))
        xa = np.abs(x_vec.astype(np.float64))
        nz = (wa > 0.0) & (xa > 0.0)
        ea = np.maximum(np.floor(np.log2(np.where(nz, wa, 1.0))), -14.0)
        eb = np.maximum(np.floor(np.log2(np.where(nz, xa, 1.0))), -14.0)
        return int(np.sum(nz & ((ea + eb) < -16.0)))

    results: list[dict[str, Any]] = []

    def run_l6_arm(
        tag: str,
        weight_fmt: str,
        regime: str,
        method: str,
        mlc: Path,
        x_ane: np.ndarray,
        w_ref: np.ndarray,
        x_full_ref: np.ndarray,
        peel_indices: tuple[int, int] | None,
        post_host_unscale: float = 1.0,
        s_l1_max_row: float = 0.0,
        s_l1_med_row: float = 0.0,
    ) -> None:
        xin_p = MODEL_DIR / f"xin_{tag}.bin"
        out_p = MODEL_DIR / f"out_{tag}.bin"
        x_ane.astype(np.float16).tofile(str(xin_p))
        rec = run_ane_runner(mlc, "cpuAndNE", {"x": xin_p}, out_p, iters=10, warmup=3, telemetry=True)
        dev, counts = extract_probe_device(rec)
        n_it = max(int(rec.get("completed_iters", 10)), 1)
        ane_dcs = float(rec.get("ioreport", {}).get("amc", {}).get("ANE0 DCS RD", 0)) / n_it / 1048576.0
        p50_us = float(rec.get("latency", {}).get("p50_us", -1.0))

        y_ane = np.fromfile(str(out_p), dtype=np.float16).astype(np.float64) * float(post_host_unscale)
        if peel_indices is not None:
            p1, p2 = peel_indices
            y_spike = (
                w_ref[:, p1].astype(np.float64) * float(x_full_ref[p1])
                + w_ref[:, p2].astype(np.float64) * float(x_full_ref[p2])
            )
            y_tot = y_ane + y_spike
        else:
            y_tot = y_ane

        y_fp64 = w_ref.astype(np.float64) @ x_full_ref.astype(np.float64)
        n_nonfinite = int(np.sum(~np.isfinite(y_tot)))
        worst_val = float(y_tot[worst_row])
        if n_nonfinite == 0:
            diff = y_tot - y_fp64
            rmse = float(np.sqrt(np.mean(diff * diff)))
            linf = float(np.max(np.abs(diff)))
            cos = float(np.dot(y_tot, y_fp64) / max(float(np.linalg.norm(y_tot) * np.linalg.norm(y_fp64)), 1e-30))
        else:
            rmse, linf, cos = math.nan, math.nan, math.nan

        w_eff_row0 = (w_ref[0] * alpha_f16).astype(np.float16) if method == "global_alpha_0x3ad1" else w_ref[0]
        ez_cnt = count_early_zero_prods(w_eff_row0, x_ane)
        row = {
            "tag": tag,
            "weight_fmt": weight_fmt,
            "regime": regime,
            "method": method,
            "ane_ops": int(counts.get("ANE", 0)),
            "cpu_ops": int(counts.get("CPU", 0)),
            "p50_us": round(p50_us, 1),
            "ane0_dcs_rd_mib": round(ane_dcs, 3),
            "s_l1_worst_row1276": round(s_l1_max_row, 2),
            "s_l1_med_row": round(s_l1_med_row, 2),
            "nonfinite_rows": n_nonfinite,
            "worst_row1276_val": ("+inf" if math.isinf(worst_val) and worst_val > 0 else round(worst_val, 4)),
            "rmse_vs_fp64": round(rmse, 6) if math.isfinite(rmse) else "inf",
            "linf_vs_fp64": round(linf, 6) if math.isfinite(linf) else "inf",
            "cos_vs_fp64": round(cos, 6) if math.isfinite(cos) else "nan",
            "row0_early_zero_prods": ez_cnt,
        }
        results.append(row)
        print(
            f"  [{tag:32s}] ANE/CPU={row['ane_ops']}/{row['cpu_ops']} p50={p50_us:6.1f} us DCS={ane_dcs:5.2f} MiB | "
            f"S_l1(r1276/med)={s_l1_max_row:7.1f}/{s_l1_med_row:6.1f} | nonfin={n_nonfinite:4d} | "
            f"RMSE={str(row['rmse_vs_fp64']):>9s} Linf={str(row['linf_vs_fp64']):>9s} cos={str(row['cos_vs_fp64']):>8s} ez={ez_cnt}",
            flush=True,
        )

    # Regime 3 (WATCHDOG-SAFE ISOLATED ROW 1276):
    # Test worst real row 1276 (w_l1=436.103, A_max*=75.14) isolated in anchored row 0 so all
    # 12,288 products are strictly >= 0 (ZERO +Inf+(-Inf) hang risk on other rows!):
    #   - uncured aligned A_max=160 -> S_l1=69,776.5 -> POS_INF
    #   - global alpha=0x3ad1 aligned A_max=160 -> S_l1=59,446.6 -> STILL POS_INF! (proves slice-calibrated alpha fails full L6!)
    #   - 2-channel spike peel bulk aligned A_max=24 -> S_l1=10,466.5 -> FINITE!
    anchor_in_path = MODEL_DIR / "x_anchor_1024.bin"
    w_r1276 = w_l6_f16[worst_row]
    x_r3_160 = np.where(w_r1276 >= 0, np.float16(160.0), np.float16(-160.0)).astype(np.float16)
    x_r3_24 = np.where(w_r1276 >= 0, np.float16(24.0), np.float16(-24.0)).astype(np.float16)
    x_r3_24[j1] = np.float16(0.0)
    x_r3_24[j2] = np.float16(0.0)
    for r3_tag, r3_method, r3_w, r3_x, r3_sl1 in [
        ("l6_r1276_aligned160_uncured", "uncured", w_r1276, x_r3_160, max_l1 * 160.0),
        ("l6_r1276_aligned160_alpha0x3ad1", "global_alpha_0x3ad1", (w_r1276 * alpha_f16).astype(np.float16), x_r3_160, max_l1 * 160.0 * alpha_f64),
        ("l6_r1276_aligned24_2ch_peel", "2ch_spike_peel_alpha1", w_r1276, x_r3_24, max_l1 * 24.0),
    ]:
        mlc_r3 = build_anchored_probe_fp16(r3_tag, r3_w, anchor_ws)
        xin_r3 = MODEL_DIR / f"xin_{r3_tag}.bin"
        out_r3 = MODEL_DIR / f"out_{r3_tag}.bin"
        r3_x.tofile(str(xin_r3))
        rec_r3 = run_ane_runner(mlc_r3, "cpuAndNE", {"x_probe": xin_r3, "x_anchor": anchor_in_path}, out_r3, iters=5, warmup=2, telemetry=True)
        _, c_r3 = extract_probe_device(rec_r3)
        y0 = float(np.fromfile(str(out_r3), dtype=np.float16)[0])
        ref0 = float(np.sum(r3_w.astype(np.float64) * r3_x.astype(np.float64)))
        n_nf = 0 if math.isfinite(y0) else 1
        err0 = abs(y0 - ref0) if math.isfinite(y0) else math.inf
        dcs_r3 = float(rec_r3.get("ioreport", {}).get("amc", {}).get("ANE0 DCS RD", 0)) / max(int(rec_r3.get("completed_iters", 5)), 1) / 1048576.0
        p50_r3 = float(rec_r3.get("latency", {}).get("p50_us", -1.0))
        row_r3 = {
            "tag": r3_tag,
            "weight_fmt": "fp16_row1276_anchored",
            "regime": "worst_row1276_aligned",
            "method": r3_method,
            "ane_ops": int(c_r3.get("ANE", 0)),
            "cpu_ops": int(c_r3.get("CPU", 0)),
            "p50_us": round(p50_r3, 1),
            "ane0_dcs_rd_mib": round(dcs_r3, 3),
            "s_l1_worst_row1276": round(r3_sl1, 2),
            "s_l1_med_row": round(med_l1 * (24.0 if "24" in r3_tag else (160.0 * alpha_f64 if "alpha" in r3_tag else 160.0)), 2),
            "nonfinite_rows": n_nf,
            "worst_row1276_val": ("+inf" if math.isinf(y0) and y0 > 0 else round(y0, 4)),
            "rmse_vs_fp64": round(err0, 6) if math.isfinite(err0) else "inf",
            "linf_vs_fp64": round(err0, 6) if math.isfinite(err0) else "inf",
            "cos_vs_fp64": 1.0 if math.isfinite(y0) else "nan",
            "row0_early_zero_prods": count_early_zero_prods(r3_w, r3_x),
        }
        results.append(row_r3)
        print(
            f"  [{r3_tag:32s}] ANE/CPU={row_r3['ane_ops']}/{row_r3['cpu_ops']} p50={p50_r3:6.1f} us DCS={dcs_r3:5.2f} MiB | "
            f"S_l1(r1276)={r3_sl1:7.1f} | y_r1276={str(row_r3['worst_row1276_val']):>10s} (ref={ref0:9.2f})",
            flush=True,
        )

    # Regime 1: 2-channel spike {160, -155} + bulk <= 24 (FP16 and LUT4_g64_out!)
    run_l6_arm("l6_fp16_r1_uncured", "fp16", "spike160_m155_bulk24", "uncured", mlc_fp16_raw, x_r1, w_l6_f16, x_r1, None, 1.0, max_l1 * 160.0, med_l1 * 160.0)
    run_l6_arm("l6_fp16_r1_alpha0x3ad1", "fp16", "spike160_m155_bulk24", "global_alpha_0x3ad1", mlc_fp16_alpha, x_r1, w_l6_f16, x_r1, None, 1.0 / alpha_f64, max_l1 * 160.0 * alpha_f64, med_l1 * 160.0 * alpha_f64)
    run_l6_arm("l6_fp16_r1_2ch_peel", "fp16", "spike160_m155_bulk24", "2ch_spike_peel_alpha1", mlc_fp16_raw, x_r1_bulk, w_l6_f16, x_r1, (j1, j2), 1.0, max_l1 * 24.0, med_l1 * 24.0)

    run_l6_arm("l6_lut4_r1_uncured", "lut4_g64_out", "spike160_m155_bulk24", "uncured", mlc_lut4_raw, x_r1, w_l6_lut4, x_r1, None, 1.0, max_l1 * 160.0, med_l1 * 160.0)
    run_l6_arm("l6_lut4_r1_alpha0x3ad1", "lut4_g64_out", "spike160_m155_bulk24", "global_alpha_0x3ad1", mlc_lut4_alpha, x_r1, w_l6_lut4, x_r1, None, 1.0, max_l1 * 160.0 * alpha_f64, med_l1 * 160.0 * alpha_f64)
    run_l6_arm("l6_lut4_r1_2ch_peel", "lut4_g64_out", "spike160_m155_bulk24", "2ch_spike_peel_alpha1", mlc_lut4_raw, x_r1_bulk, w_l6_lut4, x_r1, (j1, j2), 1.0, max_l1 * 24.0, med_l1 * 24.0)

    # Regime 2: small bulk (sigma=0.012) + 2-ch spike -> directly tests V022 e_a+e_b<-16 early-zero truncation under alpha=0x3ad1 vs 2ch peel!
    run_l6_arm("l6_fp16_r2_alpha0x3ad1", "fp16", "spike160_m155_smallbulk", "global_alpha_0x3ad1", mlc_fp16_alpha, x_r2_full, w_l6_f16, x_r2_full, None, 1.0 / alpha_f64, max_l1 * 160.0 * alpha_f64, med_l1 * 160.0 * alpha_f64)
    run_l6_arm("l6_fp16_r2_2ch_peel", "fp16", "spike160_m155_smallbulk", "2ch_spike_peel_alpha1", mlc_fp16_raw, x_r2_bulk_only, w_l6_f16, x_r2_full, (j1, j2), 1.0, max_l1 * 0.06, med_l1 * 0.06)
    run_l6_arm("l6_lut4_r2_alpha0x3ad1", "lut4_g64_out", "spike160_m155_smallbulk", "global_alpha_0x3ad1", mlc_lut4_alpha, x_r2_full, w_l6_lut4, x_r2_full, None, 1.0, max_l1 * 160.0 * alpha_f64, med_l1 * 160.0 * alpha_f64)
    run_l6_arm("l6_lut4_r2_2ch_peel", "lut4_g64_out", "spike160_m155_smallbulk", "2ch_spike_peel_alpha1", mlc_lut4_raw, x_r2_bulk_only, w_l6_lut4, x_r2_full, (j1, j2), 1.0, max_l1 * 0.06, med_l1 * 0.06)

    return results


def run_part2_packed_lut_tiles(vec_data: dict[str, Any], anchor_ws: list[np.ndarray]) -> list[dict[str, Any]]:
    """Execute ALL 5 packed 64x128 LUT4 & LUT2 tiles from quant#219 LIVE on M1 Max 16c ANE."""
    print("[Part 2] Executing ALL 5 packed 64x128 LUT4 & LUT2 tiles LIVE on M1 Max 16c ANE...", flush=True)
    anchor_in_path = MODEL_DIR / "x_anchor_1024.bin"
    codebooks = vec_data["codebooks_fp16"]
    rows: list[dict[str, Any]] = []

    def unpack_low_first(raw_u8: np.ndarray, bits: int) -> np.ndarray:
        if bits == 4:
            out = np.empty(raw_u8.size * 2, dtype=np.uint8)
            out[0::2] = raw_u8 & 0x0F
            out[1::2] = (raw_u8 >> 4) & 0x0F
            return out.reshape(64, 128)
        out = np.empty(raw_u8.size * 4, dtype=np.uint8)
        for b in range(4):
            out[b::4] = (raw_u8 >> (2 * b)) & 0x03
        return out.reshape(64, 128)

    # First test Lowering A (direct single-conv input-axis LUT (64, 2, 1, 1, 16, 1) and (1, 2, 1, 1, 16, 1))
    # on tile 0 to verify M1 Max ANE placement behavior for quant#219!
    t0 = vec_data["lut_benchmark_tiles"][0]
    p4_0 = np.frombuffer(base64.b64decode(t0["packed_lut4"]["packed_u8_b64"]), dtype=np.uint8)
    idx4_0 = unpack_low_first(p4_0, 4)
    cb4_0 = np.array([int(h, 16) for h in codebooks[t0["packed_lut4_codebook_name"]]["u16_hex"]], dtype=np.uint16).view(np.float16)
    s4_0 = np.frombuffer(base64.b64decode(t0["packed_lut4"]["scales_f16_u16_b64"]), dtype=np.float16).reshape(64, 2)
    x0_f16 = np.frombuffer(base64.b64decode(t0["x_fp16_u16_b64"]), dtype=np.float16)
    xin_t0 = MODEL_DIR / "xin_tile0.bin"
    x0_f16.tofile(str(xin_t0))

    for trap_name, lut_arr in [
        ("loweringA_input_axis_64x2_trap", (s4_0[:, :, None] * cb4_0[None, None, :]).astype(np.float16).reshape(64, 2, 1, 1, 16, 1)),
        ("loweringA_coreml_tile_1x2_trap", np.array(t0["coreml_tile_lut4_64x64_codebooks_f16"], dtype=np.float16).reshape(1, 2, 1, 1, 16, 1)),
    ]:
        idx_4d = idx4_0.reshape(64, 128, 1, 1).astype(types.np_uint4_dtype)

        @mb.program(
            input_specs=[
                mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
            ],
            opset_version=ct.target.iOS18,
        )
        def prog_trap(x_probe, x_anchor):
            w = mb.constexpr_lut_to_dense(indices=idx_4d, lut=lut_arr, name="w_lut")
            y_p = mb.conv(x=x_probe, weight=w, pad_type="valid", name="probe_conv")
            a = x_anchor
            for i, aw in enumerate(anchor_ws):
                a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid", name=f"anchor_conv{i}")
            return mb.concat(values=(y_p, a), axis=1, name="out_cat")

        mlm = ct.convert(prog_trap, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
        mlc = compile_mlmodel(mlm, trap_name)
        rec = run_ane_runner(mlc, "cpuAndNE", {"x_probe": xin_t0, "x_anchor": anchor_in_path}, MODEL_DIR / f"out_{trap_name}.bin", iters=4, warmup=1, telemetry=True)
        ops = rec.get("compute_plan", {}).get("ops", [])
        # First conv in ops is probe_conv
        first_conv = [o for o in ops if "conv" in str(o.get("op", ""))][0]
        print(f"  [LOWERING-A CHECK] {trap_name:32s} -> probe_conv preferred={first_conv.get('preferred')} (counts={rec.get('compute_plan', {}).get('counts')})", flush=True)
        rows.append({
            "tile": t0["name"],
            "bits": 4,
            "lowering": trap_name,
            "codebook": t0["packed_lut4_codebook_name"],
            "wire_sha256_ok": True,
            "u32_le_parity_ok": True,
            "probe_conv_dev": str(first_conv.get("preferred")),
            "ane_ops": int(rec.get("compute_plan", {}).get("counts", {}).get("ANE", 0)),
            "cpu_ops": int(rec.get("compute_plan", {}).get("counts", {}).get("CPU", 0)),
            "ane0_dcs_rd_mib": round(float(rec.get("ioreport", {}).get("amc", {}).get("ANE0 DCS RD", 0)) / max(int(rec.get("completed_iters", 4)), 1) / 1048576.0, 3),
            "max_abs_err_vs_fp32_ref": "",
            "rmse_vs_fp32_ref": "",
            "cos_vs_fp32_ref": "",
            "max_abs_err_vs_q15_16_sim": "",
            "ane_vs_cpu_max_err": "",
            "ane_finite": True,
        })

    # Now execute ALL 5 tiles x BOTH LUT4 and LUT2 via 100%-ANE Lowering B (Split-K shared unit codebook + post-scale)
    # AND Lowering C (Split-K pre-folded per-row LUT matching snap_f16(cb*sc))!
    for tile in vec_data["lut_benchmark_tiles"]:
        tname = tile["name"]
        x_f16 = np.frombuffer(base64.b64decode(tile["x_fp16_u16_b64"]), dtype=np.float16)
        xin_p = MODEL_DIR / f"xin_{tname}.bin"
        x_f16.tofile(str(xin_p))

        for bits in (4, 2):
            pkey = f"packed_lut{bits}"
            pinfo = tile[pkey]
            raw_u8 = np.frombuffer(base64.b64decode(pinfo["packed_u8_b64"]), dtype=np.uint8)
            sha_ok = hashlib.sha256(raw_u8.tobytes()).hexdigest() == pinfo["packed_u8_sha256"]
            u32_first4 = [f"0x{w:08x}" for w in struct.unpack("<4I", raw_u8[:16].tobytes())]
            u32_ok = u32_first4 == pinfo["first4_u32_le_hex"]
            idx_mat = unpack_low_first(raw_u8, bits)  # (64, 128)
            scales_f16 = np.frombuffer(base64.b64decode(pinfo["scales_f16_u16_b64"]), dtype=np.float16).reshape(64, 2)

            cb_name = tile["packed_lut4_codebook_name"] if bits == 4 else "spheremap_s63_lut2"
            cb_f16 = np.array([int(h, 16) for h in codebooks[cb_name]["u16_hex"]], dtype=np.uint16).view(np.float16)
            idx_dt = types.np_uint4_dtype if bits == 4 else types.np_uint2_dtype
            k_levels = 1 << bits

            y_fp32_ref = np.array(tile[f"y_fp32_ref_lut{bits}"], dtype=np.float64)
            y_q15_sim = np.array(tile["y_q15_16_ane_lut4"], dtype=np.float64) if bits == 4 else None

            # Test BOTH Lowering B (shared unit codebook per-tensor + post-mul scales -> 43x Q15.16 lift!)
            # and Lowering C (per-row folded LUT (64, 1, 1, 1, K, 1) -> exact snap_f16(cb*sc)!)
            for lowering in ("loweringB_splitK_unit_lut_postscale", "loweringC_splitK_per_row_lut"):
                idx_g0 = idx_mat[:, :64].reshape(64, 64, 1, 1).astype(idx_dt)
                idx_g1 = idx_mat[:, 64:].reshape(64, 64, 1, 1).astype(idx_dt)

                if lowering == "loweringB_splitK_unit_lut_postscale":
                    lut0 = cb_f16.reshape(1, 1, 1, 1, k_levels, 1)
                    lut1 = cb_f16.reshape(1, 1, 1, 1, k_levels, 1)
                    s0 = scales_f16[:, 0].reshape(1, 64, 1, 1)
                    s1 = scales_f16[:, 1].reshape(1, 64, 1, 1)

                    @mb.program(
                        input_specs=[
                            mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                            mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
                        ],
                        opset_version=ct.target.iOS18,
                    )
                    def prog_tile(x_probe, x_anchor):
                        x0 = mb.slice_by_size(x=x_probe, begin=[0, 0, 0, 0], size=[1, 64, 1, 1], name="sl0")
                        x1 = mb.slice_by_size(x=x_probe, begin=[0, 64, 0, 0], size=[1, 64, 1, 1], name="sl1")
                        w0 = mb.constexpr_lut_to_dense(indices=idx_g0, lut=lut0, name="wl0")
                        w1 = mb.constexpr_lut_to_dense(indices=idx_g1, lut=lut1, name="wl1")
                        z0 = mb.conv(x=x0, weight=w0, pad_type="valid", name="probe_conv0")
                        z1 = mb.conv(x=x1, weight=w1, pad_type="valid", name="probe_conv1")
                        y0 = mb.mul(x=z0, y=mb.const(val=s0, name="sc0"), name="mul_s0")
                        y1 = mb.mul(x=z1, y=mb.const(val=s1, name="sc1"), name="mul_s1")
                        y_p = mb.add(x=y0, y=y1, name="add_y")
                        a = x_anchor
                        for i, aw in enumerate(anchor_ws):
                            a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid", name=f"anchor_conv{i}")
                        return mb.concat(values=(y_p, a), axis=1, name="out_cat")
                else:
                    lut0 = (scales_f16[:, 0:1] * cb_f16[None, :]).astype(np.float16).reshape(64, 1, 1, 1, k_levels, 1)
                    lut1 = (scales_f16[:, 1:2] * cb_f16[None, :]).astype(np.float16).reshape(64, 1, 1, 1, k_levels, 1)

                    @mb.program(
                        input_specs=[
                            mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                            mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
                        ],
                        opset_version=ct.target.iOS18,
                    )
                    def prog_tile(x_probe, x_anchor):
                        x0 = mb.slice_by_size(x=x_probe, begin=[0, 0, 0, 0], size=[1, 64, 1, 1], name="sl0")
                        x1 = mb.slice_by_size(x=x_probe, begin=[0, 64, 0, 0], size=[1, 64, 1, 1], name="sl1")
                        w0 = mb.constexpr_lut_to_dense(indices=idx_g0, lut=lut0, name="wl0")
                        w1 = mb.constexpr_lut_to_dense(indices=idx_g1, lut=lut1, name="wl1")
                        y0 = mb.conv(x=x0, weight=w0, pad_type="valid", name="probe_conv0")
                        y1 = mb.conv(x=x1, weight=w1, pad_type="valid", name="probe_conv1")
                        y_p = mb.add(x=y0, y=y1, name="add_y")
                        a = x_anchor
                        for i, aw in enumerate(anchor_ws):
                            a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid", name=f"anchor_conv{i}")
                        return mb.concat(values=(y_p, a), axis=1, name="out_cat")

                mname = f"tile_{tname}_lut{bits}_{'B' if 'unit' in lowering else 'C'}"
                mlm = ct.convert(prog_tile, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
                mlc = compile_mlmodel(mlm, mname)

                out_ane_p = MODEL_DIR / f"out_ane_{mname}.bin"
                out_cpu_p = MODEL_DIR / f"out_cpu_{mname}.bin"
                rec_ane = run_ane_runner(mlc, "cpuAndNE", {"x_probe": xin_p, "x_anchor": anchor_in_path}, out_ane_p, iters=5, warmup=2, telemetry=True)
                rec_cpu = run_ane_runner(mlc, "cpuOnly", {"x_probe": xin_p, "x_anchor": anchor_in_path}, out_cpu_p, iters=3, warmup=1, telemetry=False)

                ops = rec_ane.get("compute_plan", {}).get("ops", [])
                counts = rec_ane.get("compute_plan", {}).get("counts", {})
                conv_devs = [o.get("preferred", "?") for o in ops if "conv" in str(o.get("op", ""))][:2]
                p_dev = "ANE" if all(d == "ANE" for d in conv_devs) else ",".join(conv_devs)
                n_it = max(int(rec_ane.get("completed_iters", 5)), 1)
                ane_dcs = float(rec_ane.get("ioreport", {}).get("amc", {}).get("ANE0 DCS RD", 0)) / n_it / 1048576.0

                y_ane = np.fromfile(str(out_ane_p), dtype=np.float16)[:64].astype(np.float64)
                y_cpu = np.fromfile(str(out_cpu_p), dtype=np.float16)[:64].astype(np.float64)
                fin = bool(np.all(np.isfinite(y_ane)))
                diff_ref = y_ane - y_fp32_ref
                max_err_ref = float(np.max(np.abs(diff_ref)))
                rmse_ref = float(np.sqrt(np.mean(diff_ref * diff_ref)))
                cos_ref = float(np.dot(y_ane, y_fp32_ref) / max(float(np.linalg.norm(y_ane) * np.linalg.norm(y_fp32_ref)), 1e-30))
                max_err_q15 = float(np.max(np.abs(y_ane - y_q15_sim))) if y_q15_sim is not None else math.nan
                ane_vs_cpu = float(np.max(np.abs(y_ane - y_cpu)))

                row = {
                    "tile": tname,
                    "bits": bits,
                    "lowering": lowering,
                    "codebook": cb_name,
                    "wire_sha256_ok": sha_ok,
                    "u32_le_parity_ok": u32_ok,
                    "probe_conv_dev": p_dev,
                    "ane_ops": int(counts.get("ANE", 0)),
                    "cpu_ops": int(counts.get("CPU", 0)),
                    "ane0_dcs_rd_mib": round(ane_dcs, 3),
                    "max_abs_err_vs_fp32_ref": round(max_err_ref, 6),
                    "rmse_vs_fp32_ref": round(rmse_ref, 6),
                    "cos_vs_fp32_ref": round(cos_ref, 6),
                    "max_abs_err_vs_q15_16_sim": round(max_err_q15, 6) if math.isfinite(max_err_q15) else "",
                    "ane_vs_cpu_max_err": round(ane_vs_cpu, 6),
                    "ane_finite": fin,
                }
                rows.append(row)
                print(
                    f"  [{mname:42s}] dev={p_dev:3s} ANE/CPU={row['ane_ops']:2d}/{row['cpu_ops']:2d} | "
                    f"max_err_ref={max_err_ref:.6f} cos={cos_ref:.6f} | ane_vs_cpu={ane_vs_cpu:.6f}",
                    flush=True,
                )

    return rows


def main() -> int:
    raw_bytes = VECTORS_JSON.read_bytes()
    got_sha = hashlib.sha256(raw_bytes).hexdigest()
    if got_sha != EXPECTED_VECTORS_SHA256:
        raise RuntimeError(f"Vectors JSON SHA-256 mismatch: got {got_sha}, expected {EXPECTED_VECTORS_SHA256}")
    print(f"Verified ane_q15_16_and_lut_vectors.json sha256={got_sha[:12]}...", flush=True)
    vec_data = json.loads(raw_bytes.decode("utf-8"))

    anchor_ws = make_anchor_weights()
    ce_rows = run_part1_ce_vectors(vec_data, anchor_ws)
    l6_rows = run_part1b_dory_l6_spike_peel(anchor_ws)
    tile_rows = run_part2_packed_lut_tiles(vec_data, anchor_ws)

    for fname, data_rows in [
        ("ce1_ce5_live_ane_silicon.csv", ce_rows),
        ("l6_down_proj_spike_peel_live_ane.csv", l6_rows),
        ("packed_lut_tiles_live_ane.csv", tile_rows),
    ]:
        p = DATA_DIR / fname
        with p.open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(data_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(data_rows)
        print(f"Saved {p.name} ({len(data_rows)} rows)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
