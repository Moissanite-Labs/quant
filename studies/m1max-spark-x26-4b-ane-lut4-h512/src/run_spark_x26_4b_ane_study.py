#!/usr/bin/env python3
"""Wave-9 Spark-X2.6-4B Live 16-Core Apple Neural Engine (ANE H13) Study Orchestrator.

Pairs with the M1 Max Metal Target-C study on 100% Apache-2.0 XHToken/Spark-X2.6-4B
(rev 12ccdad6...) and ahrazzle/Spark-X2.6-4B-SphereMap-v2-CUDA-Metal-IH4 (c4f277d3...),
executing:

  Phase 0: Exact 36-layer Q15.16 binary16 inventory (216 matrices: 180 W4 + 36 g_proj)
           and real 248-token GeGLU activation capture over the pinned 244-scored-token
           corpus (via extract_spark_x26_4b_part_e.py into ephemeral scratch) + quiet
           Tick-2+ idle AppleSMC baseline capture + live ANE Kronecker H_8 x H_64 == H_512
           parity verification.
  Phase 1: Live 16c ANE shape bandwidth & op-placement sweep across all 4 real Spark-X2.6-4B
           W4 projection shapes ((6144,2560), (2560,4096), (10240,2560), (2560,10240)) x
           2 sequence lengths (S=1 decode, S=64 prefill) x 5 native ANE arms (fp16,
           lut4_per_row, factored lut4_g64_out_ps, h64_d64_lut4_g64_out_ps, and Kronecker
           h512_d512_lut4_g64_out_ps), all verified cpu_ops == 0 & 0 non-finite outputs.
  Phase 2: Fail-closed 3-round randomized interleaved Tick-2+ AppleSMC (PSTR, PSVR, PHPC+PMVR)
           and IOReport energy benchmark on real L35.down_proj (2560x10240) at S=1 and S=64
           across all 5 native ANE arms (30 bursts, 0<gpu<1.5W, 0 rejected SMC reads, 0 non-finite).
  Phase 3: Live 16c ANE real-activation accuracy rescue on L35.down_proj (exposing the ch-4943
           double outlier), L12.down_proj (worst weight L1), and L19.out_proj + certified
           Astra 2^p adaptive gain + pre-rotation Peel2 sweep (reporting both RMSE vs orig W
           and RMSE vs decoded W_hat, exact full-graph rotated-operand V022 counts, and Q15.16
           bounds & emulation).

Zero hardcoded host paths, zero bare asserts, LF-only CSV/JSON output, zero committed weights.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, Iterator, List, Tuple

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY_ROOT = HERE.parent
DATA_DIR = STUDY_ROOT / "data"
BIN_DIR = STUDY_ROOT.parent / "bin"
RUNNER_BIN = BIN_DIR / "spark_x26_4b_ane_runner"
SCRATCH_DIR = BIN_DIR / "spark_x26_4b_ane_scratch"
MODEL_DIR = BIN_DIR / "spark_x26_4b_ane_models"

S63_F64 = np.array([
    -2.62109375, -1.9951171875, -1.5615234375, -1.2109375,
    -0.90673828125, -0.63037109375, -0.37109375, -0.1224365234375,
     0.1224365234375, 0.37109375, 0.63037109375, 0.90673828125,
     1.2109375, 1.5615234375, 1.9951171875, 2.62109375,
], dtype=np.float64)
S63_F16 = S63_F64.astype(np.float16)
S63_MIDS = 0.5 * (S63_F64[:-1] + S63_F64[1:])


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def make_hadamard_f64(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


H8_F64 = make_hadamard_f64(8)
H64_F64 = make_hadamard_f64(64)
H512_F64 = make_hadamard_f64(512)
H8_F16 = H8_F64.astype(np.float16)
H64_F16 = H64_F64.astype(np.float16)


@contextmanager
def acquire_bench_lock(tag: str = "ane_spark") -> Iterator[None]:
    """Acquire atomic .bench_lock OUTSIDE subprocess timeout; always release in finally."""
    lock_env = os.environ.get("BENCH_LOCK_DIR")
    lock_dir = Path(lock_env) if lock_env else (STUDY_ROOT.parent.parent / ".bench_lock")
    owner_file = lock_dir / "owner"
    pid = os.getpid()
    acquired = False
    waited = 0
    while True:
        try:
            os.mkdir(lock_dir)
            acquired = True
            owner_file.write_text(
                f"agent=ane pid={pid} ts={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} cmd={tag}\n",
                encoding="utf-8",
            )
            break
        except FileExistsError:
            time.sleep(0.5)
            waited += 1
            if waited % 20 == 0:
                cur = owner_file.read_text(encoding="utf-8").strip() if owner_file.is_file() else "unknown"
                print(f"  [ane] Waiting for .bench_lock ({waited * 0.5:.0f}s), held by: {cur}", flush=True)
    try:
        yield
    finally:
        if acquired and lock_dir.is_dir():
            try:
                if owner_file.is_file() and f"pid={pid} " in owner_file.read_text(encoding="utf-8"):
                    shutil.rmtree(lock_dir)
            except OSError:
                pass


def run_locked_runner(args: List[str], timeout_s: int = 90) -> Dict[str, Any]:
    tag = args[0] if args else "spark_x26_4b_ane_runner"
    with acquire_bench_lock(tag):
        proc = subprocess.run([str(RUNNER_BIN)] + args, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"spark_x26_4b_ane_runner failed ({args[:4]}): {proc.stderr[:400]}")
    return json.loads(proc.stdout)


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


def write_csv_lf(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def capture_quiet_idle_smc() -> Dict[str, Any]:
    for attempt in range(60):
        if attempt > 0:
            time.sleep(5.0)
        try:
            cand = run_locked_runner(["--idle-smc-ms", "2800"])
        except RuntimeError as exc:
            print(f"  [IDLE RETRY {attempt + 1}] runner error: {exc}", flush=True)
            continue
        if (
            int(cand.get("smc_valid", 0)) == 1
            and int(cand.get("smc_valid_samples", 0)) >= 2
            and int(cand.get("smc_ticks_seen", 0)) >= 2
            and int(cand.get("smc_rejected_reads", 1)) == 0
            and 0.0 < float(cand.get("smc_psvr_w", 99.0)) < 6.5
            and 0.0 < float(cand.get("smc_pstr_w", 99.0)) < 24.0
            and float(cand.get("smc_pstr_w", 0.0)) > float(cand.get("smc_psvr_w", 99.0))
        ):
            return cand
        print(
            f"  [IDLE RETRY {attempt + 1}] valid={cand.get('smc_valid')}/{cand.get('smc_valid_samples')} "
            f"rej={cand.get('smc_rejected_reads')} pstr={cand.get('smc_pstr_w'):.2f}W psvr={cand.get('smc_psvr_w'):.2f}W",
            flush=True,
        )
    raise RuntimeError("FAIL-CLOSED: Unable to capture quiet Tick-2+ idle SMC baseline")


def rot_apply_f64(w_f64: np.ndarray, h_mat: np.ndarray, d_vec: np.ndarray) -> np.ndarray:
    r, k = w_f64.shape
    b = h_mat.shape[0]
    wb = w_f64.reshape(r, k // b, b) * d_vec.astype(np.float64)[None, None, :]
    return (wb @ h_mat.T).reshape(r, k)


def rot_inv_f64(w_f64: np.ndarray, h_mat: np.ndarray, d_vec: np.ndarray) -> np.ndarray:
    r, k = w_f64.shape
    b = h_mat.shape[0]
    wb = (w_f64.reshape(r, k // b, b) @ h_mat) * d_vec.astype(np.float64)[None, None, :]
    return wb.reshape(r, k)


def quant_s63_per_row_spec(w_f32: np.ndarray, rot_mode: str, d64: np.ndarray, d512: np.ndarray) -> Dict[str, Any]:
    """Quantize W (or rotated W @ D @ H^T) with exact S63 codebook & 2-step LS per-row scale."""
    w64 = w_f32.astype(np.float64)
    m, k = w64.shape
    if rot_mode == "h64":
        w_work = rot_apply_f64(w64, H64_F64, d64)
    elif rot_mode == "h512":
        w_work = rot_apply_f64(w64, H512_F64, d512)
    else:
        w_work = w64

    s = np.sqrt(np.mean(w_work * w_work, axis=-1, keepdims=True) + 1e-12)
    q = np.zeros((m, k), dtype=np.int32)
    for _ in range(2):
        q = np.searchsorted(S63_MIDS, w_work / np.maximum(s, 1e-8)).astype(np.int32)
        c = S63_F64[q]
        s = np.sum(w_work * c, axis=-1, keepdims=True) / np.maximum(np.sum(c * c, axis=-1, keepdims=True), 1e-12)
    s16 = s.astype(np.float16)
    s16_f64 = s16.astype(np.float64)
    q_u4 = q.reshape(m, k, 1, 1).astype(types.np_uint4_dtype)

    # Reconstructed rotated weights: exact S63_F16 * s16 (factored form = diag(s16) @ S63_F16[q]!)
    w_rot_unit_f16 = S63_F16[q]
    w_rot_deq_f64 = w_rot_unit_f16.astype(np.float64) * s16_f64
    if rot_mode == "h64":
        w_hat_f64 = rot_inv_f64(w_rot_deq_f64, H64_F64, d64)
    elif rot_mode == "h512":
        w_hat_f64 = rot_inv_f64(w_rot_deq_f64, H512_F64, d512)
    else:
        w_hat_f64 = w_rot_deq_f64

    # Also build per-row LUT (M,1,1,1,16,1) and fast-path g64_out unit S63 LUT (M//64,1,1,1,16,1)
    lut_per_row = (s16_f64 * S63_F64[None, :]).astype(np.float16).reshape(m, 1, 1, 1, 16, 1)
    lut_g64_out = np.tile(S63_F16.reshape(1, 1, 1, 1, 16, 1), (m // 64, 1, 1, 1, 1, 1))
    return {
        "q_u4": q_u4,
        "s_out_f16": s16.reshape(1, m, 1, 1),
        "lut_per_row": lut_per_row,
        "lut_g64_out": lut_g64_out,
        "w_rot_unit_f16": w_rot_unit_f16,
        "w_rot_deq_f64": w_rot_deq_f64,
        "w_hat_f64": w_hat_f64,
    }


def quant_s63_g64_rms_fp64(w_f32: np.ndarray) -> np.ndarray:
    """Exact Tier-1 held unrotated group-64 S63 RMS quantizer (for FP64 reference comparison)."""
    w64 = w_f32.astype(np.float64)
    r, k = w64.shape
    wg = w64.reshape(r, k // 64, 64)
    s = np.sqrt(np.mean(wg * wg, axis=-1, keepdims=True) + 1e-12).astype(np.float16).astype(np.float64)
    q = np.searchsorted(S63_MIDS, wg / np.maximum(s, 1e-8))
    return (S63_F64[q] * s).astype(np.float16).astype(np.float64).reshape(r, k)


def mil_apply_h64(x_var: Any, k_dim: int, s_dim: int, d64_f16: np.ndarray, prefix: str, peel_cols: List[int] | None = None) -> Any:
    d_tile = np.tile(d64_f16, k_dim // 64).astype(np.float16).copy()
    if peel_cols:
        d_tile[peel_cols] = np.float16(0.0)
    xd = mb.mul(x=x_var, y=mb.const(val=d_tile.reshape(1, k_dim, 1, 1), name=f"{prefix}_d"))
    xt = mb.transpose(x=mb.reshape(x=xd, shape=[1, k_dim // 64, 64, s_dim]), perm=[0, 2, 1, 3])
    xh = mb.conv(x=xt, weight=mb.const(val=H64_F16.reshape(64, 64, 1, 1), name=f"{prefix}_h64"), pad_type="valid")
    return mb.reshape(x=mb.transpose(x=xh, perm=[0, 2, 1, 3]), shape=[1, k_dim, 1, s_dim])


def mil_apply_h512_kronecker(x_var: Any, k_dim: int, s_dim: int, d512_f16: np.ndarray, prefix: str, peel_cols: List[int] | None = None) -> Any:
    """Exact Sylvester H_512 = H_8 (x) H_64 + D_512 using 8.125 KiB Hadamard + 2K B D_512 tile, 100% ANE."""
    b_blk = k_dim // 512
    d_tile = np.tile(d512_f16, b_blk).astype(np.float16).copy()
    if peel_cols:
        d_tile[peel_cols] = np.float16(0.0)
    xd = mb.mul(x=x_var, y=mb.const(val=d_tile.reshape(1, k_dim, 1, 1), name=f"{prefix}_d"))
    x1 = mb.transpose(x=mb.reshape(x=xd, shape=[1, b_blk * 8, 64, s_dim]), perm=[0, 2, 1, 3])
    x2 = mb.conv(x=x1, weight=mb.const(val=H64_F16.reshape(64, 64, 1, 1), name=f"{prefix}_h64"), pad_type="valid")
    x3 = mb.transpose(x=x2, perm=[0, 2, 1, 3])
    x4 = mb.transpose(x=mb.reshape(x=x3, shape=[1, b_blk, 8, 64 * s_dim]), perm=[0, 2, 1, 3])
    x5 = mb.conv(x=x4, weight=mb.const(val=H8_F16.reshape(8, 8, 1, 1), name=f"{prefix}_h8"), pad_type="valid")
    x6 = mb.transpose(x=x5, perm=[0, 2, 1, 3])
    return mb.reshape(x=x6, shape=[1, k_dim, 1, s_dim])


def mil_add_peel_branch(x_var: Any, y_res: Any, s_dim: int, peel_cols: List[int], w_peel_f16: np.ndarray) -> Any:
    """In-graph FP16 Peel2 side projection running 100% on ANE (zero host FP64 addition)."""
    slices = [
        mb.slice_by_index(x=x_var, begin=[0, int(c), 0, 0], end=[1, int(c) + 1, 1, s_dim])
        for c in peel_cols
    ]
    x_peel = mb.concat(values=slices, axis=1)
    y_peel = mb.conv(
        x=x_peel,
        weight=mb.const(val=w_peel_f16.reshape(w_peel_f16.shape[0], len(peel_cols), 1, 1), name="w_peel"),
        pad_type="valid",
    )
    return mb.add(x=y_res, y=y_peel, name="y_out")


def build_arm_mlmodel(
    arm: str,
    w_f32: np.ndarray,
    s_dim: int,
    d64: np.ndarray,
    d512: np.ndarray,
    name: str,
    peel_cols: List[int] | None = None,
) -> Tuple[Path, Dict[str, Any]]:
    m, k = w_f32.shape
    pcols = list(peel_cols) if peel_cols else []
    d64_16 = d64.astype(np.float16)
    d512_16 = d512.astype(np.float16)
    meta_out: Dict[str, Any] = {}

    if arm == "fp16":
        require(len(pcols) == 0, "fp16 arm does not take peel_cols")
        w16 = w_f32.astype(np.float16)
        meta_out["w_hat_f64"] = w16.astype(np.float64)
        meta_out["w_ez_f16"] = w16
        meta_out["weight_bytes"] = m * k * 2

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, s_dim), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            return mb.conv(x=x, weight=mb.const(val=w16.reshape(m, k, 1, 1), name="w"), pad_type="valid", name="y_out")
    else:
        w_res_src = w_f32.copy()
        w_peel_f16 = np.zeros((m, 0), dtype=np.float16)
        if pcols:
            w_peel_f16 = w_f32[:, pcols].astype(np.float16)
            w_res_src[:, pcols] = 0.0
        rot_mode = "h64" if arm.startswith("h64") else ("h512" if arm.startswith("h512") else "none")
        qspec = quant_s63_per_row_spec(w_res_src, rot_mode, d64, d512)
        meta_out.update(qspec)
        meta_out["w_peel_f16"] = w_peel_f16
        w_hat_full = qspec["w_hat_f64"].copy()
        if pcols:
            w_hat_full[:, pcols] = w_peel_f16.astype(np.float64)
        meta_out["w_hat_full_f64"] = w_hat_full
        peel_w_bytes = m * len(pcols) * 2

        if arm == "lut4_per_row":
            require(len(pcols) == 0, "lut4_per_row arm does not take peel_cols")
            meta_out["weight_bytes"] = (m * k) // 2 + m * 16 * 2

            @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, s_dim), dtype=types.fp16)], opset_version=ct.target.iOS18)
            def prog(x):
                w = mb.constexpr_lut_to_dense(indices=qspec["q_u4"], lut=qspec["lut_per_row"], name="wl")
                return mb.conv(x=x, weight=w, pad_type="valid", name="y_out")
        elif arm == "lut4_g64_out_ps":
            mask_bytes = (k * 2) if pcols else 0
            meta_out["weight_bytes"] = (m * k) // 2 + (m // 64) * 16 * 2 + m * 2 + peel_w_bytes + mask_bytes
            if pcols:
                pmask = np.ones((1, k, 1, 1), dtype=np.float16)
                pmask[0, pcols, 0, 0] = np.float16(0.0)

                @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, s_dim), dtype=types.fp16)], opset_version=ct.target.iOS18)
                def prog(x):
                    xm = mb.mul(x=x, y=mb.const(val=pmask, name="pmask"))
                    w = mb.constexpr_lut_to_dense(indices=qspec["q_u4"], lut=qspec["lut_g64_out"], name="wl")
                    y_res = mb.mul(x=mb.conv(x=xm, weight=w, pad_type="valid"), y=mb.const(val=qspec["s_out_f16"], name="so"))
                    return mil_add_peel_branch(x, y_res, s_dim, pcols, w_peel_f16)
            else:
                @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, s_dim), dtype=types.fp16)], opset_version=ct.target.iOS18)
                def prog(x):
                    w = mb.constexpr_lut_to_dense(indices=qspec["q_u4"], lut=qspec["lut_g64_out"], name="wl")
                    return mb.mul(x=mb.conv(x=x, weight=w, pad_type="valid"), y=mb.const(val=qspec["s_out_f16"], name="so"), name="y_out")
        elif arm == "h64_d64_lut4_g64_out_ps":
            meta_out["weight_bytes"] = (m * k) // 2 + (m // 64) * 16 * 2 + m * 2 + 64 * 64 * 2 + k * 2 + peel_w_bytes

            @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, s_dim), dtype=types.fp16)], opset_version=ct.target.iOS18)
            def prog(x):
                xh = mil_apply_h64(x, k, s_dim, d64_16, "r64", peel_cols=pcols)
                w = mb.constexpr_lut_to_dense(indices=qspec["q_u4"], lut=qspec["lut_g64_out"], name="wl")
                if pcols:
                    y_res = mb.mul(x=mb.conv(x=xh, weight=w, pad_type="valid"), y=mb.const(val=qspec["s_out_f16"], name="so"))
                    return mil_add_peel_branch(x, y_res, s_dim, pcols, w_peel_f16)
                return mb.mul(x=mb.conv(x=xh, weight=w, pad_type="valid"), y=mb.const(val=qspec["s_out_f16"], name="so"), name="y_out")
        elif arm == "h512_d512_lut4_g64_out_ps":
            meta_out["weight_bytes"] = (m * k) // 2 + (m // 64) * 16 * 2 + m * 2 + (64 * 64 + 8 * 8) * 2 + k * 2 + peel_w_bytes

            @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, s_dim), dtype=types.fp16)], opset_version=ct.target.iOS18)
            def prog(x):
                xh = mil_apply_h512_kronecker(x, k, s_dim, d512_16, "r512", peel_cols=pcols)
                w = mb.constexpr_lut_to_dense(indices=qspec["q_u4"], lut=qspec["lut_g64_out"], name="wl")
                if pcols:
                    y_res = mb.mul(x=mb.conv(x=xh, weight=w, pad_type="valid"), y=mb.const(val=qspec["s_out_f16"], name="so"))
                    return mil_add_peel_branch(x, y_res, s_dim, pcols, w_peel_f16)
                return mb.mul(x=mb.conv(x=xh, weight=w, pad_type="valid"), y=mb.const(val=qspec["s_out_f16"], name="so"), name="y_out")
        else:
            raise ValueError(f"Unknown arm: {arm}")

    mlm = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
    return compile_mlmodel(mlm, name), meta_out


def verify_live_ane_kronecker_h512(d512: np.ndarray) -> Dict[str, Any]:
    """Verify Kronecker H_8 x H_64 + D_512 executes 100% on ANE and matches exact FP64 H_512."""
    k_dim, s_dim = 10240, 64
    d512_16 = d512.astype(np.float16)
    rng = np.random.default_rng(20261227)
    x64 = (rng.standard_normal((s_dim, k_dim)) * 0.5).astype(np.float64)
    x64[:, 4943] = 166.0  # include the real L35 spike!
    x16 = x64.astype(np.float16)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, k_dim, 1, s_dim), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def p_kron(x):
        return mb.identity(x=mil_apply_h512_kronecker(x, k_dim, s_dim, d512_16, "k"), name="y_out")

    mlc = compile_mlmodel(ct.convert(p_kron, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16), "kron_h512_check")
    xin = MODEL_DIR / "xin_kron.bin"
    outp = MODEL_DIR / "out_kron.bin"
    np.ascontiguousarray(x16.T.reshape(1, k_dim, 1, s_dim), dtype=np.float16).tofile(str(xin))
    inf = run_locked_runner([
        "--model", str(mlc), "--units", "cpuAndNE",
        "--input-bin", f"x={xin}", "--dump-output", str(outp), "--dump-name", "y_out",
        "--warmup", "2", "--iters", "8",
    ])
    c = inf["compute_plan"]["counts"]
    require(int(c["CPU"]) == 0 and int(c["ANE"]) >= 10 and int(inf["output_nonfinite_count"]) == 0, f"Kronecker H512 ANE check failed: {c}")
    y_ane = np.fromfile(str(outp), dtype=np.float16).reshape(k_dim, s_dim).T.astype(np.float64)
    y_ref = rot_apply_f64(x16.astype(np.float64), H512_F64, d512)
    diff = y_ane - y_ref
    max_err = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    rel_rmse = rmse / float(np.sqrt(np.mean(y_ref * y_ref)))
    shutil.rmtree(mlc)
    xin.unlink()
    outp.unlink()
    return {
        "k_dim": k_dim,
        "seq_len": s_dim,
        "ane_ops": int(c["ANE"]),
        "cpu_ops": int(c["CPU"]),
        "output_nonfinite_count": int(inf["output_nonfinite_count"]),
        "max_abs_err_vs_fp64_h512": round(max_err, 6),
        "rmse_vs_fp64_h512": round(rmse, 6),
        "rel_rmse_vs_fp64_h512": round(rel_rmse, 7),
        "spike_in_max": 166.0,
        "spike_out_ane_max": round(float(np.max(np.abs(y_ane))), 4),
    }


def count_v022_ez_prods(w_f16: np.ndarray, x_f16: np.ndarray) -> float:
    """Mean per-token count of non-zero products hitting ANE V022 early-zero (e_w + e_x < -16)."""
    wa = np.abs(w_f16.astype(np.float64))
    nz_w = wa > 0.0
    ew = np.maximum(np.floor(np.log2(np.where(nz_w, wa, 1.0))), -14.0)
    xa = np.abs(x_f16.astype(np.float64))
    # Vectorized over exponent bins for speed on large (2560, 10240) matrices!
    # ew is integer in [-14..15], ex is integer in [-14..15] -> count per-column histogram of ew!
    # For each column j, count how many rows have nz_w & (ew[:, j] < -16 - ex[j])!
    # Build hist_ew[e_idx, j] for e_idx in 0..30 (representing ew in -14..16)
    ew_i = np.clip(ew.astype(np.int32) + 14, 0, 30)
    # Cumulative count along exponent axis: cum_lt[thresh_idx, j] = count of nonzero w[:, j] with ew < (thresh_idx - 14)
    cum = np.zeros((32, w_f16.shape[1]), dtype=np.int64)
    for e_val in range(31):
        cum[e_val + 1] = cum[e_val] + np.sum(nz_w & (ew_i == e_val), axis=0)
    total = 0.0
    n_tok = xa.shape[0]
    for s_i in range(n_tok):
        xs = xa[s_i]
        nz_x = xs > 0.0
        ex = np.maximum(np.floor(np.log2(np.where(nz_x, xs, 1.0))), -14.0).astype(np.int32)
        # Need ew < -16 - ex => ew_idx = ew + 14 < -2 - ex => clip(-2 - ex, 0, 31)
        thr = np.clip(-2 - ex, 0, 31)
        total += float(np.sum(cum[thr, np.arange(w_f16.shape[1])][nz_x]))
    return total / float(n_tok)


def count_full_graph_v022_ez(
    arm: str,
    x_scaled_f16: np.ndarray,
    w_unit_or_f16: np.ndarray,
    d64: np.ndarray,
    d512: np.ndarray,
    peel_cols: List[int] | None = None,
    w_peel_f16: np.ndarray | None = None,
) -> float:
    """Count V022 early-zero products across EVERY ANE conv op executed by the MIL graph."""
    k_dim = x_scaled_f16.shape[1]
    n_tok = x_scaled_f16.shape[0]
    pcols = list(peel_cols) if peel_cols else []
    ez_peel = 0.0
    x_res = x_scaled_f16.copy()
    if pcols and w_peel_f16 is not None:
        ez_peel = count_v022_ez_prods(w_peel_f16, x_scaled_f16[:, pcols])
        x_res[:, pcols] = np.float16(0.0)

    if arm in ("fp16", "lut4_g64_out_ps", "lut4_per_row"):
        return ez_peel + count_v022_ez_prods(w_unit_or_f16, x_res)
    if arm == "h64_d64_lut4_g64_out_ps":
        d_tile = np.tile(d64.astype(np.float16), k_dim // 64)
        xd = (x_res.astype(np.float64) * d_tile.astype(np.float64)[None, :]).astype(np.float16)
        xa = np.abs(xd.astype(np.float64))
        nz_x = xa > 0.0
        ex = np.maximum(np.floor(np.log2(np.where(nz_x, xa, 1.0))), -14.0)
        ez_h64 = float(np.sum(nz_x & (ex < -13.0)) * 64) / float(n_tok)
        x_rot = ((xd.reshape(n_tok, k_dim // 64, 64).astype(np.float64) @ H64_F64.T).reshape(n_tok, k_dim)).astype(np.float16)
        return ez_peel + ez_h64 + count_v022_ez_prods(w_unit_or_f16, x_rot)
    if arm == "h512_d512_lut4_g64_out_ps":
        b_blk = k_dim // 512
        d_tile = np.tile(d512.astype(np.float16), b_blk)
        xd = (x_res.astype(np.float64) * d_tile.astype(np.float64)[None, :]).astype(np.float16)
        xa1 = np.abs(xd.astype(np.float64))
        nz1 = xa1 > 0.0
        ex1 = np.maximum(np.floor(np.log2(np.where(nz1, xa1, 1.0))), -14.0)
        ez_h64 = float(np.sum(nz1 & (ex1 < -13.0)) * 64) / float(n_tok)
        x_mid = ((xd.reshape(n_tok, b_blk * 8, 64).astype(np.float64) @ H64_F64.T).reshape(n_tok, k_dim)).astype(np.float16)
        xa2 = np.abs(x_mid.astype(np.float64))
        nz2 = xa2 > 0.0
        ex2 = np.maximum(np.floor(np.log2(np.where(nz2, xa2, 1.0))), -14.0)
        ez_h8 = float(np.sum(nz2 & (ex2 < -14.0)) * 8) / float(n_tok)
        x_rot = ((x_mid.reshape(n_tok, b_blk, 8, 64).transpose(0, 1, 3, 2).astype(np.float64) @ H8_F64.T).transpose(0, 1, 3, 2).reshape(n_tok, k_dim)).astype(np.float16)
        return ez_peel + ez_h64 + ez_h8 + count_v022_ez_prods(w_unit_or_f16, x_rot)
    raise ValueError(f"Unknown arm for V022 count: {arm}")


def q15_16_emul_sqnr(
    w_f64: np.ndarray,
    x_f64: np.ndarray,
    p_gain: int,
    w_peel_f64: np.ndarray | None = None,
    x_peel_f64: np.ndarray | None = None,
) -> Tuple[float, int]:
    """Signed Q15.16 fixed-point emulation (int32 scaled by 2^16, limit +/-32767.999985)."""
    scale_q = float(1 << 16)
    max_i32 = (1 << 31) - 1
    g = float(1 << p_gain)
    w_q = np.rint(w_f64 * scale_q) / scale_q
    x_q = np.rint((x_f64 * g) * scale_q) / scale_q
    y_acc = x_q @ w_q.T
    y_ref = x_f64 @ w_f64.T
    if w_peel_f64 is not None and x_peel_f64 is not None:
        wp_q = np.rint(w_peel_f64 * scale_q) / scale_q
        xp_q = np.rint((x_peel_f64 * g) * scale_q) / scale_q
        y_acc = y_acc + (xp_q @ wp_q.T)
        y_ref = y_ref + (x_peel_f64 @ w_peel_f64.T)
    y_i64 = np.rint(y_acc * scale_q).astype(np.int64)
    overflows = int(np.sum(np.abs(y_i64) > max_i32))
    y_clamped = np.clip(y_i64, -max_i32, max_i32).astype(np.float64) / (scale_q * g)
    sig = float(np.mean(y_ref * y_ref))
    err = float(np.mean((y_ref - y_clamped) ** 2))
    return 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30)), overflows


def run_phase1_shape_bandwidth(
    reps: Any,
    d64: np.ndarray,
    d512: np.ndarray,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print("[Phase 1] Benchmarking all 4 Spark-X2.6-4B W4 shapes x S={1,64} x 5 native ANE arms (40 live configs)...", flush=True)
    shapes = [
        ("q_k_v_proj", reps["w_L0_qkv"], reps["x_L0_qkv"], 36),
        ("out_proj", reps["w_L19_out"], reps["x_L19_out"], 36),
        ("gate_up_proj", reps["w_L35_gate"], reps["x_L35_gate"], 72),
        ("down_proj", reps["w_L35_down"], reps["x_L35_down"], 36),
    ]
    arms = ["fp16", "lut4_per_row", "lut4_g64_out_ps", "h64_d64_lut4_g64_out_ps", "h512_d512_lut4_g64_out_ps"]
    rows: List[Dict[str, Any]] = []
    fp16_ref: Dict[Tuple[str, int], Tuple[float, float]] = {}

    for s_dim in (1, 64):
        for sh_name, w_f32, x_real, layer_mult in shapes:
            m, k = w_f32.shape
            xin_p = MODEL_DIR / f"xin_bw_{sh_name}_s{s_dim}.bin"
            x_tile = np.ascontiguousarray(x_real[:s_dim].T.reshape(1, k, 1, s_dim), dtype=np.float16)
            x_tile.tofile(str(xin_p))

            for arm in arms:
                mlc, meta = build_arm_mlmodel(arm, w_f32, s_dim, d64, d512, f"bw_{sh_name}_{arm}_s{s_dim}")
                inf = run_locked_runner([
                    "--model", str(mlc), "--units", "cpuAndNE",
                    "--input-bin", f"x={xin_p}",
                    "--warmup", "4", "--iters", "40",
                ])
                c = inf["compute_plan"]["counts"]
                onf = int(inf["output_nonfinite_count"])
                omx = float(inf["output_max_abs"])
                require(int(c["CPU"]) == 0 and int(c["ANE"]) >= 1, f"Phase 1 CPU fallback {sh_name}/{arm}/S{s_dim}: {c}")
                require(onf == 0 and 0.0 < omx < 5000.0, f"Phase 1 non-finite {sh_name}/{arm}/S{s_dim}: nf={onf} max={omx}")

                p50 = float(inf["latency"]["p50_us"])
                p95 = float(inf["latency"]["p95_us"])
                dcs_mib = float(inf["telemetry"]["ane0_dcs_rd_mib_per_iter"])
                w_mib = float(meta["weight_bytes"]) / (1024.0 ** 2)
                eff_gbs = (float(meta["weight_bytes"]) / 1e9) / (p50 / 1e6)
                dcs_gbs = (dcs_mib * 1024.0 * 1024.0 / 1e9) / (p50 / 1e6)
                if arm == "fp16":
                    fp16_ref[(sh_name, s_dim)] = (p50, dcs_mib)
                fp16_p50, fp16_dcs = fp16_ref[(sh_name, s_dim)]

                rows.append({
                    "shape_name": sh_name,
                    "rows": m,
                    "cols": k,
                    "matrices_in_36l": layer_mult,
                    "seq_len": s_dim,
                    "arm": arm,
                    "ane_ops": int(c["ANE"]),
                    "cpu_ops": int(c["CPU"]),
                    "output_nonfinite_count": onf,
                    "output_max_abs": round(omx, 4),
                    "p50_us": round(p50, 2),
                    "p95_us": round(p95, 2),
                    "weight_mib": round(w_mib, 3),
                    "ane0_dcs_rd_mib": round(dcs_mib, 3),
                    "eff_weight_gbs": round(eff_gbs, 2),
                    "dcs_rd_gbs": round(dcs_gbs, 2),
                    "speedup_vs_fp16": round(fp16_p50 / p50, 3),
                    "dcs_cut_vs_fp16": round(fp16_dcs / max(dcs_mib, 1e-6), 3),
                })
                shutil.rmtree(mlc)
            xin_p.unlink()
            print(
                f"  [BW S={s_dim:2d}] {sh_name:12s} ({m:5d}x{k:5d}): "
                + " | ".join(
                    f"{r['arm'].split('_')[0]}={r['p50_us']:.0f}us({r['ane0_dcs_rd_mib']:.1f}MiB)"
                    for r in rows[-5:]
                ),
                flush=True,
            )

    # Compute exact 36-layer ANE linear-projection time & tok/s sums across all 180 W4 matrices
    proj_36l: Dict[str, Any] = {}
    for s_dim in (1, 64):
        s_map: Dict[str, Any] = {}
        for arm in arms:
            sub = [r for r in rows if r["seq_len"] == s_dim and r["arm"] == arm]
            tot_ms = sum(float(r["p50_us"]) * int(r["matrices_in_36l"]) for r in sub) / 1000.0
            tot_dcs_gib = sum(float(r["ane0_dcs_rd_mib"]) * int(r["matrices_in_36l"]) for r in sub) / 1024.0
            tot_w_gib = sum(float(r["weight_mib"]) * int(r["matrices_in_36l"]) for r in sub) / 1024.0
            tok_s = (float(s_dim) * 1000.0) / tot_ms
            s_map[arm] = {
                "total_180w4_ms": round(tot_ms, 2),
                "projected_tok_per_s": round(tok_s, 2),
                "total_180w4_weight_gib": round(tot_w_gib, 4),
                "total_180w4_dcs_gib": round(tot_dcs_gib, 4),
            }
        fp_ms = s_map["fp16"]["total_180w4_ms"]
        for arm in arms:
            s_map[arm]["speedup_vs_fp16"] = round(fp_ms / s_map[arm]["total_180w4_ms"], 3)
        proj_36l[f"S{s_dim}"] = s_map
    return rows, proj_36l


def run_phase2_down_proj_energy(
    reps: Any,
    d64: np.ndarray,
    d512: np.ndarray,
    idle_smc: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    print("[Phase 2] Running fail-closed 3-round randomized Tick-2+ energy on real L35.down_proj (30 bursts)...", flush=True)
    w35 = reps["w_L35_down"]
    x35 = reps["x_L35_down"]
    arms = ["fp16", "lut4_per_row", "lut4_g64_out_ps", "h64_d64_lut4_g64_out_ps", "h512_d512_lut4_g64_out_ps"]
    idle_pstr_w = float(idle_smc["smc_pstr_w"])
    idle_psvr_w = float(idle_smc["smc_psvr_w"])
    idle_rsum_w = float(idle_smc["smc_rail_sum_phpc_pmvr_w"])

    burst_rows: List[Dict[str, Any]] = []
    agg_rows: List[Dict[str, Any]] = []
    reject_rows: List[Dict[str, Any]] = []

    for s_dim in (1, 64):
        xin_p = MODEL_DIR / f"xin_en_s{s_dim}.bin"
        np.ascontiguousarray(x35[:s_dim].T.reshape(1, 10240, 1, s_dim), dtype=np.float16).tofile(str(xin_p))

        compiled: Dict[str, Path] = {}
        for arm in arms:
            mlc, _ = build_arm_mlmodel(arm, w35, s_dim, d64, d512, f"en_l35_{arm}_s{s_dim}")
            compiled[arm] = mlc

        order_rng = random.Random(20261227 + s_dim)
        arm_bursts: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}

        for rnd in range(1, 4):
            ro = list(arms)
            order_rng.shuffle(ro)
            for arm in ro:
                accepted: Dict[str, Any] | None = None
                for attempt in range(48):
                    time.sleep(0.5 if attempt == 0 else 4.0)
                    cand = run_locked_runner([
                        "--model", str(compiled[arm]),
                        "--units", "cpuAndNE",
                        "--input-bin", f"x={xin_p}",
                        "--warmup", "10",
                        "--iters", "200",
                        "--min-burst-ms", "2800",
                        "--tick2-smc",
                    ])
                    ctel = cand["telemetry"]
                    clat = cand["latency"]
                    cnts = cand["compute_plan"]["counts"]
                    onf = int(cand["output_nonfinite_count"])
                    omx = float(cand["output_max_abs"])
                    require(int(cnts["CPU"]) == 0 and onf == 0 and 0.0 < omx < 5000.0, f"FAIL-CLOSED energy {arm}/S{s_dim}: cnt={cnts} nf={onf} max={omx}")
                    gates = {
                        "smc_valid": int(ctel["smc_valid"]) == 1,
                        "smc_valid_samples>=2": int(ctel["smc_valid_samples"]) >= 2,
                        "smc_ticks_seen>=2": int(ctel["smc_ticks_seen"]) >= 2,
                        "smc_rejected_reads==0": int(ctel["smc_rejected_reads"]) == 0,
                        "0<gpu_avg_watts<1.5": 0.0 < float(ctel["gpu_avg_watts"]) < 1.5,
                        "0<smc_psvr_w<15": 0.0 < float(ctel["smc_psvr_w"]) < 15.0,
                        "smc_pstr_w>smc_psvr_w": float(ctel["smc_pstr_w"]) > float(ctel["smc_psvr_w"]),
                        "p95_us<10000": float(clat["p95_us"]) < 10000.0,
                    }
                    failed = [name for name, ok in gates.items() if not ok]
                    if not failed:
                        accepted = cand
                        break
                    reject_rows.append({"seq_len": s_dim, "arm": arm, "round": rnd, "attempt": attempt + 1, "failed_filters": failed})
                    print(
                        f"  [REJECT r{rnd} try{attempt + 1}] S={s_dim} {arm}: valid={ctel['smc_valid']}/{ctel['smc_valid_samples']} "
                        f"rej={ctel['smc_rejected_reads']} gpu={ctel['gpu_avg_watts']:.2f}W psvr={ctel['smc_psvr_w']:.2f}W pstr={ctel['smc_pstr_w']:.2f}W",
                        flush=True,
                    )
                if accepted is None:
                    raise RuntimeError(f"FAIL-CLOSED: S={s_dim} {arm} round {rnd} failed quiet gates on all 48 attempts")

                tel = accepted["telemetry"]
                lat = accepted["latency"]
                cnts = accepted["compute_plan"]["counts"]
                pstr_w = float(tel["smc_pstr_w"])
                psvr_w = float(tel["smc_psvr_w"])
                rsum_w = float(tel["smc_rail_sum_phpc_pmvr_w"])
                ips = float(accepted["throughput_ips"])
                b_row = {
                    "layer": "L35.down_proj",
                    "rows": 2560,
                    "cols": 10240,
                    "seq_len": s_dim,
                    "arm": arm,
                    "round": rnd,
                    "ane_ops": int(cnts["ANE"]),
                    "cpu_ops": int(cnts["CPU"]),
                    "completed_iters": int(accepted["completed_iters"]),
                    "burst_s": round(float(accepted["burst_s"]), 3),
                    "output_nonfinite_count": int(accepted["output_nonfinite_count"]),
                    "output_max_abs": round(float(accepted["output_max_abs"]), 4),
                    "p50_us": round(float(lat["p50_us"]), 2),
                    "p95_us": round(float(lat["p95_us"]), 2),
                    "throughput_ips": round(ips, 2),
                    "ane0_dcs_rd_mib": round(float(tel["ane0_dcs_rd_mib_per_iter"]), 3),
                    "gpu_avg_watts": round(float(tel["gpu_avg_watts"]), 4),
                    "smc_ticks_seen": int(tel["smc_ticks_seen"]),
                    "smc_valid_samples": int(tel["smc_valid_samples"]),
                    "smc_rejected_reads": int(tel["smc_rejected_reads"]),
                    "smc_phpc_w": round(float(tel["smc_phpc_w"]), 3),
                    "smc_pmvr_w": round(float(tel["smc_pmvr_w"]), 3),
                    "smc_rail_sum_phpc_pmvr_w": round(rsum_w, 3),
                    "smc_psvr_w": round(psvr_w, 3),
                    "smc_pstr_w": round(pstr_w, 3),
                    "pstr_mj_per_call": round((pstr_w * 1000.0) / ips, 4),
                    "delta_pstr_mj_per_call": round((max(pstr_w - idle_pstr_w, 0.0) * 1000.0) / ips, 4),
                    "psvr_mj_per_call": round((psvr_w * 1000.0) / ips, 4),
                    "delta_psvr_mj_per_call": round((max(psvr_w - idle_psvr_w, 0.0) * 1000.0) / ips, 4),
                    "rail_sum_mj_per_call": round((rsum_w * 1000.0) / ips, 4),
                    "delta_rail_sum_mj_per_call": round((max(rsum_w - idle_rsum_w, 0.0) * 1000.0) / ips, 4),
                    "hid_tdie0_c": round(float(tel["hid_tdie0_c"]), 2),
                }
                burst_rows.append(b_row)
                arm_bursts[arm].append(b_row)

        for arm in arms:
            bs = arm_bursts[arm]
            p50s = sorted(float(b["p50_us"]) for b in bs)
            pstrs = sorted(float(b["pstr_mj_per_call"]) for b in bs)
            psvrs = sorted(float(b["psvr_mj_per_call"]) for b in bs)
            rsums = sorted(float(b["rail_sum_mj_per_call"]) for b in bs)
            agg = {
                "layer": "L35.down_proj",
                "seq_len": s_dim,
                "arm": arm,
                "n_accepted_bursts": len(bs),
                "ane_ops": bs[0]["ane_ops"],
                "cpu_ops": bs[0]["cpu_ops"],
                "output_nonfinite_total": sum(int(b["output_nonfinite_count"]) for b in bs),
                "output_max_abs_max": round(max(float(b["output_max_abs"]) for b in bs), 4),
                "smc_rejected_reads_total": sum(int(b["smc_rejected_reads"]) for b in bs),
                "p50_us_median": round(statistics.median(p50s), 2),
                "p50_us_min": round(p50s[0], 2),
                "p50_us_max": round(p50s[-1], 2),
                "p50_us_spread": round(p50s[-1] - p50s[0], 2),
                "p95_us_median": round(statistics.median(float(b["p95_us"]) for b in bs), 2),
                "ane0_dcs_rd_mib_median": round(statistics.median(float(b["ane0_dcs_rd_mib"]) for b in bs), 3),
                "gpu_avg_watts_min": round(min(float(b["gpu_avg_watts"]) for b in bs), 4),
                "gpu_avg_watts_max": round(max(float(b["gpu_avg_watts"]) for b in bs), 4),
                "smc_pstr_w_median": round(statistics.median(float(b["smc_pstr_w"]) for b in bs), 3),
                "smc_psvr_w_median": round(statistics.median(float(b["smc_psvr_w"]) for b in bs), 3),
                "smc_rail_sum_phpc_pmvr_w_median": round(statistics.median(float(b["smc_rail_sum_phpc_pmvr_w"]) for b in bs), 3),
                "pstr_mj_per_call_median": round(statistics.median(pstrs), 4),
                "pstr_mj_per_call_spread": round(pstrs[-1] - pstrs[0], 4),
                "delta_pstr_mj_per_call_median": round(statistics.median(float(b["delta_pstr_mj_per_call"]) for b in bs), 4),
                "psvr_mj_per_call_median": round(statistics.median(psvrs), 4),
                "psvr_mj_per_call_spread": round(psvrs[-1] - psvrs[0], 4),
                "delta_psvr_mj_per_call_median": round(statistics.median(float(b["delta_psvr_mj_per_call"]) for b in bs), 4),
                "rail_sum_mj_per_call_median": round(statistics.median(rsums), 4),
                "rail_sum_mj_per_call_spread": round(rsums[-1] - rsums[0], 4),
                "delta_rail_sum_mj_per_call_median": round(statistics.median(float(b["delta_rail_sum_mj_per_call"]) for b in bs), 4),
                "hid_tdie0_c_median": round(statistics.median(float(b["hid_tdie0_c"]) for b in bs), 2),
            }
            agg_rows.append(agg)
            print(
                f"  [Energy S={s_dim:2d}] {arm:25s} p50={agg['p50_us_median']:6.1f}us DCS={agg['ane0_dcs_rd_mib_median']:5.2f}MiB "
                f"PSTR={agg['pstr_mj_per_call_median']:6.2f}mJ PSVR={agg['psvr_mj_per_call_median']:5.2f}mJ "
                f"gpu={agg['gpu_avg_watts_min']:.2f}-{agg['gpu_avg_watts_max']:.2f}W",
                flush=True,
            )

        for mlc in compiled.values():
            shutil.rmtree(mlc)
        xin_p.unlink()

    return burst_rows, agg_rows, reject_rows


def run_phase3_accuracy_and_2p(
    reps: Any,
    d64: np.ndarray,
    d512: np.ndarray,
    bos_positions: List[int],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[int]]:
    print("[Phase 3] Running live 16c ANE accuracy rescue (in-graph Peel2, all-248 & no-BOS, equal-footing IH-4+Peel2, 2^p)...", flush=True)
    rows: List[Dict[str, Any]] = []

    def sqnr(ref: np.ndarray, got: np.ndarray) -> float:
        s = float(np.sum(ref * ref))
        e = float(np.sum((ref - got) ** 2))
        return 10.0 * math.log10(max(s, 1e-30) / max(e, 1e-30))

    def eval_live_ane_arm(
        layer_tag: str,
        regime: str,
        arm_label: str,
        mil_arm: str,
        w_orig: np.ndarray,
        x_in_all: np.ndarray,
        peel_cols: List[int],
        p_gain: int,
    ) -> Dict[str, Any]:
        m, k = w_orig.shape
        n_tok = x_in_all.shape[0]
        w_orig64 = w_orig.astype(np.float64)
        x64 = x_in_all.astype(np.float64)
        y_orig_ref = x64 @ w_orig64.T

        # Build 100% in-graph ANE model (including FP16 Peel2 branch inside MIL when peel_cols non-empty!)
        mlc, meta = build_arm_mlmodel(
            mil_arm, w_orig, n_tok, d64, d512, f"acc_{layer_tag}_{arm_label}_{regime}_p{p_gain}", peel_cols=peel_cols
        )
        w_hat_full = meta.get("w_hat_full_f64", meta["w_hat_f64"])
        y_what_ref = x64 @ w_hat_full.T

        x_res64 = x64.copy()
        peel_row_abs_max = 0.0
        w_peel_f16: np.ndarray | None = None
        w_peel_f64: np.ndarray | None = None
        x_peel_f64: np.ndarray | None = None
        if peel_cols:
            x_res64[:, peel_cols] = 0.0
            w_peel_f16 = meta["w_peel_f16"]
            w_peel_f64 = w_peel_f16.astype(np.float64)
            x_peel_f64 = x64[:, peel_cols]
            x_peel_col_max = np.max(np.abs(x_peel_f64), axis=0)
            peel_row_abs_max = float(np.max(np.abs(w_peel_f64) @ x_peel_col_max))

        # Exact residual AND combined Q15.16 L1 certificates
        rot_mode = "h64" if mil_arm.startswith("h64") else ("h512" if mil_arm.startswith("h512") else "none")
        if rot_mode == "h64":
            w_rot_q = meta["w_rot_deq_f64"]
            x_rot = rot_apply_f64(x_res64, H64_F64, d64)
        elif rot_mode == "h512":
            w_rot_q = meta["w_rot_deq_f64"]
            x_rot = rot_apply_f64(x_res64, H512_F64, d512)
        else:
            w_rot_q = meta["w_hat_f64"]
            x_rot = x_res64
        l1_rot = float(np.max(np.sum(np.abs(w_rot_q), axis=1)))
        x_rot_inf = float(np.max(np.abs(x_rot)))
        rna = float(k) / 131072.0
        gain = float(1 << p_gain)
        inv_gain = float(2.0 ** (-p_gain))
        q15_bound_res = gain * l1_rot * x_rot_inf + rna
        q15_bound_comb = gain * (l1_rot * x_rot_inf + peel_row_abs_max) + rna

        # Feed FULL un-zeroed x_scaled_f16 to ANE; zero host FP64 addition!
        x_scaled_f16 = (x64 * gain).astype(np.float16)
        xin_p = MODEL_DIR / f"xin_acc_{layer_tag}_{arm_label}_{regime}_p{p_gain}.bin"
        out_p = MODEL_DIR / f"out_acc_{layer_tag}_{arm_label}_{regime}_p{p_gain}.bin"
        np.ascontiguousarray(x_scaled_f16.T.reshape(1, k, 1, n_tok), dtype=np.float16).tofile(str(xin_p))

        inf = run_locked_runner([
            "--model", str(mlc), "--units", "cpuAndNE",
            "--input-bin", f"x={xin_p}", "--dump-output", str(out_p), "--dump-name", "y_out",
            "--warmup", "2", "--iters", "4",
        ])
        c = inf["compute_plan"]["counts"]
        onf = int(inf["output_nonfinite_count"])
        require(int(c["CPU"]) == 0 and int(c["ANE"]) >= 1 and onf == 0, f"Acc ANE fail {layer_tag}/{arm_label}: {c} nf={onf}")
        y_ane_raw = np.fromfile(str(out_p), dtype=np.float16).reshape(m, n_tok).T.astype(np.float64)
        max_pre = float(np.max(np.abs(y_ane_raw)))
        y_ane = y_ane_raw * inv_gain

        d_or = y_ane - y_orig_ref
        d_wh = y_ane - y_what_ref
        rmse_or = float(np.sqrt(np.mean(d_or * d_or)))
        linf_or = float(np.max(np.abs(d_or)))
        rmse_wh = float(np.sqrt(np.mean(d_wh * d_wh)))
        linf_wh = float(np.max(np.abs(d_wh)))
        w_sqnr = sqnr(w_orig64, w_hat_full)
        out_sqnr = sqnr(y_orig_ref, y_ane)

        w_ez = meta["w_ez_f16"] if mil_arm == "fp16" else meta["w_rot_unit_f16"]
        ez_cnt = count_full_graph_v022_ez(mil_arm, x_scaled_f16, w_ez, d64, d512, peel_cols=peel_cols, w_peel_f16=w_peel_f16)
        q15_sqnr, q15_ovf = q15_16_emul_sqnr(w_rot_q, x_rot, p_gain, w_peel_f64=w_peel_f64, x_peel_f64=x_peel_f64)

        shutil.rmtree(mlc)
        xin_p.unlink()
        out_p.unlink()

        return {
            "layer": layer_tag,
            "rows": m,
            "cols": k,
            "regime": regime,
            "arm": arm_label,
            "exec_target": "live_ane",
            "peel_k": len(peel_cols),
            "p_gain": p_gain,
            "ane_ops": int(c["ANE"]),
            "cpu_ops": int(c["CPU"]),
            "output_nonfinite_count": onf,
            "max_ane_pre_unscale": round(max_pre, 4),
            "x_rot_inf": round(x_rot_inf, 4),
            "l1_rot": round(l1_rot, 3),
            "peel_row_abs_max": round(peel_row_abs_max, 4),
            "q15_bound_res_2p": round(q15_bound_res, 2),
            "q15_bound_combined_2p": round(q15_bound_comb, 2),
            "v022_ez_prods_per_tok": round(ez_cnt, 2),
            "w_sqnr_db": round(w_sqnr, 3),
            "out_sqnr_db": round(out_sqnr, 3),
            "rmse_vs_orig_w": f"{rmse_or:.6e}",
            "linf_vs_orig_w": f"{linf_or:.6e}",
            "rmse_vs_w_hat": f"{rmse_wh:.6e}",
            "linf_vs_w_hat": f"{linf_wh:.6e}",
            "q15_16_emul_sqnr_db": round(q15_sqnr, 2),
            "q15_16_emul_overflows": q15_ovf,
        }

    def eval_fp64_ref_arm(
        layer_tag: str,
        regime: str,
        arm_label: str,
        w_orig: np.ndarray,
        w_hat: np.ndarray,
        x_in_all: np.ndarray,
        peel_cols: List[int] | None = None,
    ) -> Dict[str, Any]:
        m, k = w_orig.shape
        pcols = list(peel_cols) if peel_cols else []
        w_orig64, w_hat64, x64 = w_orig.astype(np.float64), w_hat.astype(np.float64).copy(), x_in_all.astype(np.float64)
        peel_row_abs_max = 0.0
        w_res64 = w_hat64.copy()
        x_res64 = x64.copy()
        if pcols:
            w_peel64 = w_orig[:, pcols].astype(np.float16).astype(np.float64)
            w_hat64[:, pcols] = w_peel64
            w_res64[:, pcols] = 0.0
            x_res64[:, pcols] = 0.0
            peel_row_abs_max = float(np.max(np.abs(w_peel64) @ np.max(np.abs(x64[:, pcols]), axis=0)))
        y_ref = x64 @ w_orig64.T
        y_hat = x64 @ w_hat64.T
        diff = y_hat - y_ref
        l1 = float(np.max(np.sum(np.abs(w_res64), axis=1)))
        xinf = float(np.max(np.abs(x_res64)))
        rna = float(k) / 131072.0
        q15_res = l1 * xinf + rna
        q15_comb = l1 * xinf + peel_row_abs_max + rna
        return {
            "layer": layer_tag,
            "rows": m,
            "cols": k,
            "regime": regime,
            "arm": arm_label,
            "exec_target": "fp64_ref",
            "peel_k": len(pcols),
            "p_gain": 0,
            "ane_ops": 0,
            "cpu_ops": 0,
            "output_nonfinite_count": 0,
            "max_ane_pre_unscale": round(float(np.max(np.abs(y_hat))), 4),
            "x_rot_inf": round(xinf, 4),
            "l1_rot": round(l1, 3),
            "peel_row_abs_max": round(peel_row_abs_max, 4),
            "q15_bound_res_2p": round(q15_res, 2),
            "q15_bound_combined_2p": round(q15_comb, 2),
            "v022_ez_prods_per_tok": 0.0,
            "w_sqnr_db": round(sqnr(w_orig64, w_hat64), 3),
            "out_sqnr_db": round(sqnr(y_ref, y_hat), 3),
            "rmse_vs_orig_w": f"{float(np.sqrt(np.mean(diff * diff))):.6e}",
            "linf_vs_orig_w": f"{float(np.max(np.abs(diff))):.6e}",
            "rmse_vs_w_hat": "0.000000e+00",
            "linf_vs_w_hat": "0.000000e+00",
            "q15_16_emul_sqnr_db": 0.0,
            "q15_16_emul_overflows": 0,
        }

    # 1. L35.down_proj: ch 4943 double outlier + all 248-tok AND no-BOS 244-tok regimes (incl. IH-4+Peel2 equal footing!)
    w35, x35, ih4_35 = reps["w_L35_down"], reps["x_L35_down"], reps["ih4_L35_down"]
    ch_max35 = np.max(np.abs(x35), axis=0)
    top2_35 = [int(i) for i in np.argsort(ch_max35)[::-1][:2]]
    w_col_max35 = np.max(np.abs(w35), axis=0)
    top_w_col35 = int(np.argmax(w_col_max35))
    l35_outlier = {
        "top_act_channel": top2_35[0],
        "top_act_max": round(float(ch_max35[top2_35[0]]), 4),
        "second_act_channel": top2_35[1],
        "second_act_max": round(float(ch_max35[top2_35[1]]), 4),
        "act_top1_to_top2_ratio": round(float(ch_max35[top2_35[0]] / ch_max35[top2_35[1]]), 2),
        "top_weight_channel": top_w_col35,
        "top_weight_max": round(float(w_col_max35[top_w_col35]), 4),
        "colocated_same_channel": bool(top2_35[0] == top_w_col35),
    }

    bos_set = set(bos_positions)
    non_bos_mask = np.array([i not in bos_set for i in range(x35.shape[0])], dtype=bool)
    x35_no_bos = x35[non_bos_mask]
    w35_tier1 = quant_s63_g64_rms_fp64(w35)

    for reg_name, x_eval in [("real_248tok", x35), ("no_bos_244tok", x35_no_bos)]:
        rows.append(eval_fp64_ref_arm("L35.down_proj", reg_name, "ih4_tier2_published", w35, ih4_35, x_eval))
        rows.append(eval_fp64_ref_arm("L35.down_proj", reg_name, "ih4_tier2_published_peel2", w35, ih4_35, x_eval, peel_cols=top2_35))
        rows.append(eval_fp64_ref_arm("L35.down_proj", reg_name, "unrot_s63_g64_tier1_held", w35, w35_tier1, x_eval))
        for lbl, marm, pcols in [
            ("fp16", "fp16", []),
            ("unrot_lut4_g64_out_ps", "lut4_g64_out_ps", []),
            ("unrot_lut4_g64_out_ps_peel2", "lut4_g64_out_ps", top2_35),
            ("h64_d64_lut4_g64_out_ps", "h64_d64_lut4_g64_out_ps", []),
            ("h64_d64_lut4_g64_out_ps_peel2", "h64_d64_lut4_g64_out_ps", top2_35),
            ("h512_d512_lut4_g64_out_ps", "h512_d512_lut4_g64_out_ps", []),
            ("h512_d512_lut4_g64_out_ps_peel2", "h512_d512_lut4_g64_out_ps", top2_35),
        ]:
            r = eval_live_ane_arm("L35.down_proj", reg_name, lbl, marm, w35, x_eval, pcols, 0)
            rows.append(r)
            print(
                f"  [L35 {reg_name:13s}] {lbl:32s} ops={r['ane_ops']:2d}/{r['cpu_ops']}: "
                f"W={r['w_sqnr_db']:5.2f}dB Out={r['out_sqnr_db']:5.2f}dB RMSE={r['rmse_vs_orig_w']} "
                f"Q15(res/comb)={r['q15_bound_res_2p']:.1f}/{r['q15_bound_combined_2p']:.1f}",
                flush=True,
            )

    # 2. Certified Astra 2^p gain sweep on L35.down_proj:
    #    (a) real_248tok on in-graph h512_d512_lut4_g64_out_ps_peel2 across p in {2, 4, 5, 6} (p=0 recorded above!)
    for pg in (2, 4, 5, 6):
        r = eval_live_ane_arm("L35.down_proj", "real_248tok", "h512_d512_lut4_g64_out_ps_peel2", "h512_d512_lut4_g64_out_ps", w35, x35, top2_35, pg)
        rows.append(r)
        print(
            f"  [L35 2^p in-graph Peel2] p={pg}: max_pre={r['max_ane_pre_unscale']:.1f} "
            f"Q15(res/comb)={r['q15_bound_res_2p']:.1f}/{r['q15_bound_combined_2p']:.1f} ovf={r['q15_16_emul_overflows']}",
            flush=True,
        )
    #    (b) small_bulk_0p01 (peeled 0.01x real L35 activations, isolating V022 early-zero recovery!) across p in {0, 4, 8, 10}
    x35_sb = x35.copy()
    x35_sb[:, top2_35] = 0.0
    x35_sb = x35_sb * 0.01
    for lbl, marm in [
        ("fp16", "fp16"),
        ("unrot_lut4_g64_out_ps", "lut4_g64_out_ps"),
        ("h64_d64_lut4_g64_out_ps", "h64_d64_lut4_g64_out_ps"),
        ("h512_d512_lut4_g64_out_ps", "h512_d512_lut4_g64_out_ps"),
    ]:
        for pg in (0, 4, 8, 10):
            r = eval_live_ane_arm("L35.down_proj", "small_bulk_0p01", lbl, marm, w35, x35_sb, [], pg)
            rows.append(r)
        print(f"  [L35 small_bulk 2^p] {lbl:26s}: p=0..10 done", flush=True)

    # 3. Zone representatives: L12.down_proj (worst weight L1=631.67) and L19.out_proj (worst out_proj L1=326.25)
    for ltag, wk, xk, ihk in [
        ("L12.down_proj", "w_L12_down", "x_L12_down", "ih4_L12_down"),
        ("L19.out_proj", "w_L19_out", "x_L19_out", "ih4_L19_out"),
    ]:
        wl, xl, ih4_l = reps[wk], reps[xk], reps[ihk]
        rows.append(eval_fp64_ref_arm(ltag, "real_248tok", "ih4_tier2_published", wl, ih4_l, xl))
        for lbl, marm in [
            ("fp16", "fp16"),
            ("unrot_lut4_g64_out_ps", "lut4_g64_out_ps"),
            ("h64_d64_lut4_g64_out_ps", "h64_d64_lut4_g64_out_ps"),
            ("h512_d512_lut4_g64_out_ps", "h512_d512_lut4_g64_out_ps"),
        ]:
            r = eval_live_ane_arm(ltag, "real_248tok", lbl, marm, wl, xl, [], 0)
            rows.append(r)
        print(f"  [Zone Rep {ltag:13s}] done (4 live ANE arms + IH-4 ref).", flush=True)

    return rows, l35_outlier, top2_35


def run_phase3b_ingraph_peel2_timing(
    reps: Any,
    d64: np.ndarray,
    d512: np.ndarray,
    peel_cols: List[int],
) -> Dict[str, Any]:
    """5-round interleaved live 16c ANE timing of H512+D512 vs in-graph H512+D512+Peel2 on L35.down_proj."""
    print("[Phase 3b] Timing in-graph ANE H512+Peel2 (17/0) vs H512 (12/0) on L35.down_proj (5 interleaved rounds)...", flush=True)
    w35, x35 = reps["w_L35_down"], reps["x_L35_down"]
    out: Dict[str, Any] = {"rounds": 5, "peel_cols": peel_cols}
    for s_dim in (1, 64):
        xin_p = MODEL_DIR / f"xin_peel_t_s{s_dim}.bin"
        np.ascontiguousarray(x35[:s_dim].T.reshape(1, 10240, 1, s_dim), dtype=np.float16).tofile(str(xin_p))
        mlc_base, meta_base = build_arm_mlmodel("h512_d512_lut4_g64_out_ps", w35, s_dim, d64, d512, f"pt_base_s{s_dim}")
        mlc_peel, meta_peel = build_arm_mlmodel("h512_d512_lut4_g64_out_ps", w35, s_dim, d64, d512, f"pt_peel_s{s_dim}", peel_cols=peel_cols)

        samples: Dict[str, List[Dict[str, Any]]] = {"h512_no_peel": [], "h512_ingraph_peel2": []}
        for rnd in range(5):
            pair = [("h512_no_peel", mlc_base), ("h512_ingraph_peel2", mlc_peel)]
            if rnd % 2 == 1:
                pair.reverse()
            for tag, mlc in pair:
                inf = run_locked_runner([
                    "--model", str(mlc), "--units", "cpuAndNE",
                    "--input-bin", f"x={xin_p}", "--warmup", "6", "--iters", "50",
                ])
                c = inf["compute_plan"]["counts"]
                onf = int(inf["output_nonfinite_count"])
                require(int(c["CPU"]) == 0 and onf == 0, f"Peel2 timing fail {tag}/S{s_dim}: {c} nf={onf}")
                samples[tag].append({
                    "ane_ops": int(c["ANE"]),
                    "cpu_ops": int(c["CPU"]),
                    "output_nonfinite_count": onf,
                    "p50_us": float(inf["latency"]["p50_us"]),
                    "p95_us": float(inf["latency"]["p95_us"]),
                    "ane0_dcs_rd_mib": float(inf["telemetry"]["ane0_dcs_rd_mib_per_iter"]),
                })

        s_res: Dict[str, Any] = {}
        for tag, meta_d in [("h512_no_peel", meta_base), ("h512_ingraph_peel2", meta_peel)]:
            ss = samples[tag]
            s_res[tag] = {
                "ane_ops": ss[0]["ane_ops"],
                "cpu_ops": ss[0]["cpu_ops"],
                "output_nonfinite_total": sum(x["output_nonfinite_count"] for x in ss),
                "weight_mib": round(float(meta_d["weight_bytes"]) / (1024.0 ** 2), 4),
                "p50_us_median": round(statistics.median(x["p50_us"] for x in ss), 2),
                "p95_us_median": round(statistics.median(x["p95_us"] for x in ss), 2),
                "ane0_dcs_rd_mib_median": round(statistics.median(x["ane0_dcs_rd_mib"] for x in ss), 3),
            }
        s_res["peel2_overhead_us"] = round(s_res["h512_ingraph_peel2"]["p50_us_median"] - s_res["h512_no_peel"]["p50_us_median"], 2)
        s_res["peel2_overhead_dcs_mib"] = round(s_res["h512_ingraph_peel2"]["ane0_dcs_rd_mib_median"] - s_res["h512_no_peel"]["ane0_dcs_rd_mib_median"], 3)
        out[f"S{s_dim}"] = s_res
        print(
            f"  [Peel2 Timing S={s_dim:2d}] H512({s_res['h512_no_peel']['ane_ops']}/0)={s_res['h512_no_peel']['p50_us_median']:.1f}us "
            f"vs In-Graph Peel2({s_res['h512_ingraph_peel2']['ane_ops']}/0)={s_res['h512_ingraph_peel2']['p50_us_median']:.1f}us "
            f"(+{s_res['peel2_overhead_us']:.1f}us, +{s_res['peel2_overhead_dcs_mib']:.3f}MiB)",
            flush=True,
        )
        shutil.rmtree(mlc_base)
        shutil.rmtree(mlc_peel)
        xin_p.unlink()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--torch-python", default=os.environ.get("TORCH_PYTHON", sys.executable))
    ap.add_argument("--reuse-scratch", action="store_true")
    ap.add_argument("--preserve-verified-bw-energy", action="store_true")
    args = ap.parse_args()

    require(RUNNER_BIN.is_file(), f"Missing runner binary {RUNNER_BIN}; run `make build` first")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    try:
        if not (args.reuse_scratch and (SCRATCH_DIR / "part_e_meta.json").is_file() and (SCRATCH_DIR / "spark_reps.npz").is_file()):
            if SCRATCH_DIR.exists():
                shutil.rmtree(SCRATCH_DIR)
            subprocess.run(
                [args.torch_python, str(HERE / "extract_spark_x26_4b_part_e.py"), "--scratch-dir", str(SCRATCH_DIR)],
                check=True,
            )

        meta = json.loads((SCRATCH_DIR / "part_e_meta.json").read_text(encoding="utf-8"))
        inv_rows = meta["inventory_rows"]
        bos_analysis = meta["bos_concentration_analysis"]
        reps = np.load(str(SCRATCH_DIR / "spark_reps.npz"))
        d64 = reps["D64"]
        d512 = reps["D512"]

        if args.preserve_verified_bw_energy and (DATA_DIR / "spark_x26_4b_ane_summary.json").is_file():
            prev_sum = json.loads((DATA_DIR / "spark_x26_4b_ane_summary.json").read_text(encoding="utf-8"))
            kron_check = prev_sum["kronecker_h8_x_h64_live_ane_check"]
            proj_36l = prev_sum["ane_36l_projected_decode_prefill"]
            idle_smc = prev_sum["idle_smc_baseline"]
            reject_rows = prev_sum.get("energy_burst_rejections")
            bw_rows = None
            burst_rows = None
            agg_rows = None
        else:
            kron_check = verify_live_ane_kronecker_h512(d512)
            print(
                f"[Phase 0] Live ANE Kronecker H_8xH_64 == H_512 verified: ANE/CPU={kron_check['ane_ops']}/{kron_check['cpu_ops']} "
                f"max_err={kron_check['max_abs_err_vs_fp64_h512']} spike_166->{kron_check['spike_out_ane_max']}",
                flush=True,
            )
            bw_rows, proj_36l = run_phase1_shape_bandwidth(reps, d64, d512)
            idle_smc = None
            reject_rows = None
            burst_rows = None
            agg_rows = None

        acc_rows, l35_outlier, top2_35 = run_phase3_accuracy_and_2p(reps, d64, d512, bos_analysis["bos_positions"])
        peel2_timing = run_phase3b_ingraph_peel2_timing(reps, d64, d512, top2_35)

        if not args.preserve_verified_bw_energy:
            idle_smc = capture_quiet_idle_smc()
            print(
                f"[Phase 2a] Quiet Tick-2+ idle SMC ({idle_smc['smc_valid_samples']} samples, rej={idle_smc['smc_rejected_reads']}): "
                f"PSTR={idle_smc['smc_pstr_w']:.2f}W PSVR={idle_smc['smc_psvr_w']:.2f}W PHPC+PMVR={idle_smc['smc_rail_sum_phpc_pmvr_w']:.2f}W",
                flush=True,
            )
            burst_rows, agg_rows, reject_rows = run_phase2_down_proj_energy(reps, d64, d512, idle_smc)

        # Build compact Part E Q15.16 summary by projection type
        q15_by_proj: Dict[str, Any] = {}
        for pname in ("q_k_v_proj", "out_proj", "gate_proj", "up_proj", "down_proj", "g_proj"):
            sub = [r for r in inv_rows if r["proj"] == pname]
            w_l1 = max(sub, key=lambda r: float(r["max_f16_l1"]))
            w_act = max(sub, key=lambda r: float(r["real_corpus_act_max"]))
            w_real = max(sub, key=lambda r: float(r["s_real_with_rna"]))
            q15_by_proj[pname] = {
                "count": len(sub),
                "rows": int(sub[0]["rows"]),
                "cols": int(sub[0]["cols"]),
                "worst_l1_layer": int(w_l1["layer"]),
                "max_f16_l1": float(w_l1["max_f16_l1"]),
                "max_s24_with_rna": float(w_l1["s24_with_rna"]),
                "max_s160_with_rna": float(w_l1["s160_with_rna"]),
                "crosses_a24": sum(int(r["crosses_q15_at_a24"]) for r in sub),
                "crosses_a160": sum(int(r["crosses_q15_at_a160"]) for r in sub),
                "worst_real_act_layer": int(w_act["layer"]),
                "max_real_act": float(w_act["real_corpus_act_max"]),
                "worst_s_real_layer": int(w_real["layer"]),
                "max_s_real_with_rna": float(w_real["s_real_with_rna"]),
                "crosses_real": sum(int(r["crosses_q15_at_real"]) for r in sub),
            }

        summary = {
            "study": "spark_x26_4b_apple_m1max_16c_ane_lut4_h512",
            "upstream_repo": meta["upstream_repo"],
            "upstream_revision": meta["upstream_revision"],
            "ih4_repo": meta["ih4_repo"],
            "ih4_model_sha256": meta["ih4_model_sha256"],
            "ih4_payload_bytes": meta["ih4_payload_bytes"],
            "ih4_payload_gib": meta["ih4_payload_gib"],
            "total_params": meta["total_params"],
            "total_w4_matrices": meta["total_w4_matrices"],
            "total_g_proj_matrices": meta["total_g_proj_matrices"],
            "total_w4_params": meta["total_w4_params"],
            "corpus_token_ids_sha256": meta["corpus_token_ids_sha256"],
            "corpus_scored_tokens": meta["corpus_scored_tokens"],
            "corpus_total_tokens": meta["corpus_total_tokens"],
            "bf16_corpus_ppl": meta["bf16_corpus_ppl"],
            "rtx3080_ref_bf16_ppl": meta["rtx3080_ref_bf16_ppl"],
            "rtx3080_ref_ih4_ppl": meta["rtx3080_ref_ih4_ppl"],
            "rtx3080_ref_ih4_logit_rmse": meta["rtx3080_ref_ih4_logit_rmse"],
            "runtime_env": {
                **meta["runtime_env"],
                "coremltools_version": ct.__version__,
            },
            "idle_smc_baseline": idle_smc,
            "kronecker_h8_x_h64_live_ane_check": kron_check,
            "q15_16_inventory_by_proj": q15_by_proj,
            "bos_concentration_analysis": bos_analysis,
            "l35_channel_4943_double_outlier": l35_outlier,
            "l35_ingraph_peel2_timing": peel2_timing,
            "ane_36l_projected_decode_prefill": proj_36l,
        }

        if reject_rows is not None:
            summary["energy_burst_rejections"] = reject_rows

        (DATA_DIR / "spark_x26_4b_ane_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if not args.preserve_verified_bw_energy:
            write_csv_lf(DATA_DIR / "spark_x26_4b_q15_16_36l_inventory.csv", list(inv_rows[0].keys()), inv_rows)
            write_csv_lf(DATA_DIR / "spark_x26_4b_ane_shape_bandwidth.csv", list(bw_rows[0].keys()), bw_rows)
            write_csv_lf(DATA_DIR / "spark_x26_4b_ane_down_proj_energy_bursts.csv", list(burst_rows[0].keys()), burst_rows)
            write_csv_lf(DATA_DIR / "spark_x26_4b_ane_down_proj_energy.csv", list(agg_rows[0].keys()), agg_rows)
        write_csv_lf(DATA_DIR / "spark_x26_4b_ane_accuracy_and_2p.csv", list(acc_rows[0].keys()), acc_rows)
        print("[DONE] Wrote all Spark-X2.6-4B Live 16c ANE R2 artifacts cleanly to data/.", flush=True)
    finally:
        if MODEL_DIR.exists():
            shutil.rmtree(MODEL_DIR)
        if not args.reuse_scratch and SCRATCH_DIR.exists():
            shutil.rmtree(SCRATCH_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
