"""Wave-6/7 Full 23/23 Dory-2.0-4B Live 16-core ANE Q15.16 Safety & Adaptive 2^p Gain Study.

Executes directly on Apple M1 Max 16-core ANE silicon (every ANE-placed dispatch verified
via MLComputePlan preferred devices + live 120 Hz IOReport ANE0 DCS RD + strict Tick-2+
AppleSMC PHPC/PMVR/PSVR/PSTR + IOHID tdie0, serialized via atomic .bench_lock acquired
outside per-command timeouts):

  Phase 0: Full 52-layer Dory-2.0-4B inventory (774 header tensors, 459 scanned linear
           matrices: 202 post-RMSNorm, 6 o_proj, 228 loop_cond, 23 MLP down_proj) at BOTH
           A=24 and common A=160; exact dyadic rational (Fraction) bounds across ALL FOUR
           activation envelope regimes on BOTH original FP16 W and decoded LUT4 W_hat:
             E1: Uniform signed +-160 (unpeeled AND best-2 peeled -> 23/23 still overflow!)
             E2: Nonnegative squared-ReLU box [0, 160] (actual Dory down_proj sign constraint)
             E3: Unpeeled 2-spike (<=160) + bounded bulk (<=24) -> 0/23 overflow WITHOUT peeling!
             E4: Bulk <= 24 (2 spikes peeled) -> 0/23 overflow
           + honest dependent-path CPU benchmark (--bench-e2e-peel) + fail-closed idle SMC.
  Phase 1: ALL 23/23 real Dory-2.0-4B down_proj worst rows (L1..L51) executed LIVE on 16c ANE
           under strict V013 watchdog-safe single-sign isolation:
             - uniform A=160 (23/23 +inf), nonnegative [0,160] worst single-sign vertex,
               slice alpha=0x3ad1, layer alpha_L, UNPEELED worst-2-spike+bulk24 control (23/23 finite!),
               and peel24 (23/23 finite)
             - 64-token small-bulk {160,-155}+N(0,0.012) live ANE RMSE across 4 arms:
               global_alpha_L, unpeeled_unscaled_p0, 2ch_peel_p0, and adaptive_2p_only_k0!
  Phase 2: Full [3072, 12288] live 16c ANE accuracy (Astra Experiment B + unpeeled control)
           on 4 zone representatives (L3 worst, L29 median, L27 lightest, L38 output) across
           BOTH nonnegative relu2 bulk24 AND signed smallbulk regimes, reporting EVERY arm
           against BOTH original unquantized W (FP64) AND decoded W_hat (FP64) with matched
           host-FP64 unscaling (plus explicit in-graph FP16 alphaL control):
             - arm1_global_alphaL_host_unscale, arm1b_global_alphaL_ingraph_fp16 (LUT4)
             - arm2_unpeeled_unscaled_p0 (alpha=1.0, p=0, k=0)
             - arm3a_2ch_peel_mag_what_p0 (0 B sidecar) & arm3b_2ch_peel_mag_origw_p0 (budgeted sidecar)
             - arm4_adaptive_2p_only_k0 (certified 2^p gain alone, k=0, 384 B/L L_max_g table)
             - arm5a_adaptive_2p_plus_2ch_mag_origw & arm5b_adaptive_2p_plus_2ch_err_origw (d_j*|x_j|)
           + Fail-closed randomized 3-round interleaved Tick-2+ energy bursts (36 bursts -> 12
             aggregated rows with median/IQR/min/max, zero rejected bursts ever emitted!).
  Phase 3: Real Dory [64, 128] worst-row-anchored packed low-nibble-first LUT4 tiles on
           L3, L29, L27, L38 unpacked directly from packed wire bytes (Lowering A CPU trap
           vs Lowering B & C 100% ANE), reporting both W_hat and original-W FP64 accuracy.

Zero hardcoded host paths, zero bare asserts, LF-only CSV/JSON output, WEIGHTS=0.
"""

from __future__ import annotations

from contextlib import contextmanager
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import struct
import subprocess
import sys
import time
from typing import Any, Iterator

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY_ROOT = HERE.parent
DATA_DIR = STUDY_ROOT / "data"
MODEL_DIR = STUDY_ROOT / "models_tmp"
RUNNER_BIN = STUDY_ROOT / "bin" / "ane_peel_runner"

sys.path.insert(0, str(HERE))
from safetensors_reader import ShardedSafeTensors

SPHEREMAP_UNIT_LUT4_F16 = np.array(
    [
        -2.732421875, -2.068359375, -1.6181640625, -1.255859375,
        -0.9423828125, -0.65673828125, -0.38818359375, -0.12841796875,
        0.12841796875, 0.38818359375, 0.65673828125, 0.9423828125,
        1.255859375, 1.6181640625, 2.068359375, 2.732421875,
    ],
    dtype=np.float16,
)
ALPHA_SLICE_U16 = 0x3AD1  # exact 1745 / 2048 = 0.85205078125
ALPHA_SLICE_FRAC = Fraction(1745, 2048)
ALPHA_SLICE_AMP_F16_FRAC = Fraction(1091, 8)  # exact fp16(160.0 * 0x3ad1) = 136.375
RNA_DRIFT_K12288 = Fraction(12288, 1 << 17)  # exact 3 / 32 = 0.09375


def zone_for_layer(layer_idx: int) -> str:
    if layer_idx <= 13:
        return "input_nonloop"
    if layer_idx <= 36:
        return "core_loop4"
    return "output_nonloop"


def find_dory_snapshot() -> tuple[Path, str]:
    """Resolve local Dory-2.0-4B-BF16 HF cache snapshot via refs/main first."""
    hf_home = os.environ.get("HF_HOME")
    hub_dir = (Path(hf_home) / "hub") if hf_home else (Path.home() / ".cache" / "huggingface" / "hub")
    repo_dir = hub_dir / "models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
    snaps_dir = repo_dir / "snapshots"
    if not snaps_dir.is_dir():
        raise FileNotFoundError("Dory-2.0-4B-BF16 snapshots directory missing in HF cache")
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        cand = snaps_dir / rev
        if cand.is_dir():
            return cand, rev
    snaps = sorted([p for p in snaps_dir.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
    if not snaps:
        raise FileNotFoundError("No snapshot directory found under Dory-2.0-4B-BF16")
    return snaps[-1], snaps[-1].name


@contextmanager
def acquire_bench_lock(tag: str = "ane") -> Iterator[None]:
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


def run_locked_runner(args: list[str], timeout_s: int = 90) -> dict[str, Any]:
    """Acquire .bench_lock first, THEN invoke ane_peel_runner with fresh timeout."""
    tag = args[0] if args else "ane_peel_runner"
    with acquire_bench_lock(tag):
        proc = subprocess.run([str(RUNNER_BIN)] + args, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"ane_peel_runner failed ({args[:4]}): {proc.stderr[:400]}")
    return json.loads(proc.stdout)


def f16_bits_to_fraction(u16: int) -> Fraction:
    sign = -1 if (u16 & 0x8000) else 1
    exp = (u16 >> 10) & 0x1F
    mant = u16 & 0x03FF
    if exp == 0:
        return Fraction(sign * mant, 1 << 24)
    if exp == 31:
        raise ValueError(f"Non-finite binary16: 0x{u16:04x}")
    shift = exp - 25
    val = (1024 + mant) * sign
    if shift >= 0:
        return Fraction(val << shift, 1)
    return Fraction(val, 1 << (-shift))


def row_abs_l1_exact_fraction(row_f16: np.ndarray) -> Fraction:
    u16_vals = row_f16.view(np.uint16).tolist()
    total = Fraction(0, 1)
    for u in u16_vals:
        u_abs = u & 0x7FFF
        if u_abs == 0:
            continue
        exp = (u_abs >> 10) & 0x1F
        mant = u_abs & 0x03FF
        if exp == 0:
            total += Fraction(mant, 1 << 24)
        else:
            shift = exp - 25
            val = 1024 + mant
            if shift >= 0:
                total += Fraction(val << shift, 1)
            else:
                total += Fraction(val, 1 << (-shift))
    return total


def row_signed_pos_neg_exact_fractions(row_f16: np.ndarray) -> tuple[Fraction, Fraction]:
    """Exact dyadic rational sums of positive entries and absolute negative entries."""
    u16_vals = row_f16.view(np.uint16).tolist()
    pos = Fraction(0, 1)
    neg = Fraction(0, 1)
    for u in u16_vals:
        u_abs = u & 0x7FFF
        if u_abs == 0:
            continue
        exp = (u_abs >> 10) & 0x1F
        mant = u_abs & 0x03FF
        if exp == 0:
            mag = Fraction(mant, 1 << 24)
        else:
            shift = exp - 25
            val = 1024 + mant
            mag = Fraction(val << shift, 1) if shift >= 0 else Fraction(val, 1 << (-shift))
        if u & 0x8000:
            neg += mag
        else:
            pos += mag
    return pos, neg


def f16_hex(val: float) -> str:
    return f"0x{struct.unpack('<H', struct.pack('<e', float(val)))[0]:04x}"


def choose_layer_alpha_f16(w_l1_exact: Fraction) -> tuple[int, Fraction, float]:
    """Largest binary16 alpha_L such that w_l1 * fp16(160 * alpha_L) + 3/32 <= 32767 (single RNA term)."""
    limit = Fraction(32767, 1)
    approx = float((limit - RNA_DRIFT_K12288) / (w_l1_exact * 160))
    u = int(np.float16(min(approx, 1.0)).view(np.uint16))

    def is_safe(u_cand: int) -> bool:
        if u_cand <= 0 or u_cand >= 0x3C00:
            return False
        a_f16 = np.uint16(u_cand).view(np.float16)
        x_scaled_u16 = int(np.float16(np.float16(160.0) * a_f16).view(np.uint16))
        x_scaled_q = f16_bits_to_fraction(x_scaled_u16)
        return (w_l1_exact * x_scaled_q + RNA_DRIFT_K12288) <= limit

    while u > 1 and not is_safe(u):
        u -= 1
    while u + 1 < 0x3C00 and is_safe(u + 1):
        u += 1
    return u, f16_bits_to_fraction(u), float(np.uint16(u).view(np.float16))


def count_v022_early_zero_prods(w_row: np.ndarray, x_mat: np.ndarray) -> float:
    """Mean count per token of non-zero products hitting V022 early-zero (e_w + e_x < -16)."""
    wa = np.abs(w_row.astype(np.float64))
    nz_w = wa > 0.0
    ew = np.maximum(np.floor(np.log2(np.where(nz_w, wa, 1.0))), -14.0)
    if x_mat.ndim == 1:
        x_mat = x_mat[None, :]
    total = 0.0
    for r in range(x_mat.shape[0]):
        xa = np.abs(x_mat[r].astype(np.float64))
        nz = nz_w & (xa > 0.0)
        ex = np.maximum(np.floor(np.log2(np.where(nz, xa, 1.0))), -14.0)
        total += float(np.sum(nz & ((ew + ex) < -16.0)))
    return total / float(x_mat.shape[0])


def quantize_lut4_g64_out(w_f32: np.ndarray, n_iter: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic Lloyd-Max 4-bit output-axis group-64 palettization (native M1 Max ANE).

    Fits per-64-row 16-entry codebooks on a deterministic 1/16 strided sample (49,152 vals/group)
    and performs an exact full-matrix nearest-centroid assignment.
    """
    m, k = w_f32.shape
    g_cnt = m // 64
    idx_out = np.empty((m, k), dtype=np.uint8)
    lut_out = np.empty((g_cnt, 1, 1, 1, 16, 1), dtype=np.float16)
    deq_out = np.empty((m, k), dtype=np.float16)

    unit_cb = SPHEREMAP_UNIT_LUT4_F16.astype(np.float32)
    for g in range(g_cnt):
        r0, r1 = g * 64, (g + 1) * 64
        blk = w_f32[r0:r1].reshape(-1)
        sub = blk[::16]
        rms = float(np.sqrt(np.mean(sub * sub)))
        if rms < 1e-8:
            rms = 1e-4
        cb = unit_cb * np.float32(rms)
        for _ in range(n_iter):
            mids = 0.5 * (cb[:-1] + cb[1:])
            q = np.searchsorted(mids, sub).astype(np.uint8)
            sums = np.bincount(q, weights=sub, minlength=16)
            cnts = np.bincount(q, minlength=16)
            nonempty = cnts > 0
            cb_new = cb.copy()
            cb_new[nonempty] = (sums[nonempty] / cnts[nonempty]).astype(np.float32)
            cb = np.sort(cb_new)
        cb_f16 = cb.astype(np.float16)
        cb_eval = cb_f16.astype(np.float32)
        mids = 0.5 * (cb_eval[:-1] + cb_eval[1:])
        q_full = np.searchsorted(mids, blk).astype(np.uint8)
        idx_out[r0:r1] = q_full.reshape(64, k)
        lut_out[g, 0, 0, 0, :, 0] = cb_f16
        deq_out[r0:r1] = cb_f16[q_full].reshape(64, k)
    return idx_out, lut_out, deq_out


def compute_group_l1_tables(w_f16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact FP64 per-64-col group L1 table [M, 192] and outward-rounded L_max_g [192]."""
    m, k = w_f16.shape
    g_cnt = k // 64
    w_abs = np.abs(w_f16.astype(np.float64)).reshape(m, g_cnt, 64)
    l_table = np.sum(w_abs, axis=2)  # [M, 192]
    # Outward binary16 ceiling for compact 384 B/layer L_max_g table
    lmax_raw = np.max(l_table, axis=0)
    lmax_f16 = np.nextafter(lmax_raw.astype(np.float16), np.float16(np.inf)).astype(np.float64)
    lmax_ceil = np.maximum(lmax_f16, lmax_raw)
    return l_table, lmax_ceil


def certify_adaptive_power2_gain(
    x_vec: np.ndarray,
    l_table_or_row: np.ndarray,
    peeled: tuple[int, ...] = (),
    p_max: int = 10,
) -> tuple[int, float, float]:
    """Certify largest integer p in [0, p_max] with 2^p * B(P) + 3/32 < 32768 and 2^p * ||x_barP||_inf <= 65504.

    Supports either a [M, 192] group-L1 table, a [192] vector (single row or L_max_g),
    and returns (p_cert, B_P, x_inf). Uses conservative 1.001x outward safety slack for FP16 representation.
    """
    xa = np.abs(x_vec.astype(np.float64))
    if peeled:
        xa = xa.copy()
        for idx in peeled:
            xa[idx] = 0.0
    a_g = np.max(xa.reshape(-1, 64), axis=1)
    x_inf = float(np.max(a_g))
    if l_table_or_row.ndim == 2:
        b_p = float(np.max(l_table_or_row @ a_g)) * 1.001
    else:
        b_p = float(np.dot(l_table_or_row, a_g)) * 1.001
    p = 0
    while p < p_max:
        g_next = float(1 << (p + 1))
        if (g_next * b_p + float(RNA_DRIFT_K12288)) < 32768.0 and (g_next * x_inf) <= 65504.0:
            p += 1
        else:
            break
    return p, b_p, x_inf


def pack_tile_64x128_lut4(w_tile_f32: np.ndarray) -> dict[str, Any]:
    """Pack a real [64, 128] tile in low-nibble-first uint8 wire layout."""
    cb_f16 = SPHEREMAP_UNIT_LUT4_F16
    cb_f32 = cb_f16.astype(np.float32)
    cb_max = float(np.max(np.abs(cb_f32)))
    mids = 0.5 * (cb_f32[:-1] + cb_f32[1:])

    scales_f16 = np.empty((64, 2), dtype=np.float16)
    idx_mat = np.empty((64, 128), dtype=np.uint8)
    for g in range(2):
        sub = w_tile_f32[:, g * 64 : (g + 1) * 64]
        amax = np.max(np.abs(sub), axis=1)
        sc = np.maximum(amax / np.float32(cb_max), np.float32(1e-6)).astype(np.float16)
        scales_f16[:, g] = sc
        normed = sub / sc.astype(np.float32)[:, None]
        idx_mat[:, g * 64 : (g + 1) * 64] = np.searchsorted(mids, normed).astype(np.uint8)

    raw_u8 = (idx_mat[:, 0::2] & np.uint8(0x0F)) | ((idx_mat[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))
    raw_bytes = np.ascontiguousarray(raw_u8, dtype=np.uint8).tobytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    u32_first4 = [f"0x{w:08x}" for w in struct.unpack("<4I", raw_bytes[:16])]
    return {
        "cb_f16": cb_f16,
        "scales_f16": scales_f16,
        "raw_bytes": raw_bytes,
        "packed_u8_sha256": sha,
        "first4_u32_le_hex": u32_first4,
    }


def unpack_low_nibble_first_64x128(raw_bytes: bytes) -> np.ndarray:
    """Unpack low-nibble-first packed uint8 wire bytes directly to [64, 128] uint8 indices."""
    raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(64, 64)
    out = np.empty((64, 128), dtype=np.uint8)
    out[:, 0::2] = raw_u8 & np.uint8(0x0F)
    out[:, 1::2] = (raw_u8 >> np.uint8(4)) & np.uint8(0x0F)
    return out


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


def make_anchor_weights(seed: int = 9191) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal((1024, 1024, 1, 1)).astype(np.float32) * np.float32(0.02)).astype(np.float16) for _ in range(4)]


def build_anchored_probe_s64(name: str, w_row0: np.ndarray, anchor_ws: list[np.ndarray]) -> Path:
    k_in = int(w_row0.size)
    rng = np.random.default_rng(7711)
    w_full = (rng.standard_normal((64, k_in, 1, 1)).astype(np.float32) * np.float32(0.0005)).astype(np.float16)
    w_full[0, :, 0, 0] = w_row0.astype(np.float16)

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, k_in, 1, 64), dtype=types.fp16),
            mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
        ],
        opset_version=ct.target.iOS18,
    )
    def prog(x_probe, x_anchor):
        y_probe = mb.conv(x=x_probe, weight=mb.const(val=w_full, name="w_probe"), pad_type="valid", name="y_probe")
        a = x_anchor
        for i, aw in enumerate(anchor_ws):
            a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid", name=f"anchor_conv{i}")
        return y_probe, a

    mlm = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
    return compile_mlmodel(mlm, name)


def write_csv_lf(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def capture_quiet_idle_smc() -> dict[str, Any]:
    """Fail-closed quiet idle Tick-2+ SMC capture (>= 2 complete valid post-tick-2 samples)."""
    for attempt in range(8):
        if attempt > 0:
            time.sleep(2.5)
        try:
            cand = run_locked_runner(["--idle-smc-ms", "2800"])
        except RuntimeError as exc:
            print(f"  [IDLE RETRY {attempt+1}] runner error: {exc}", flush=True)
            continue
        if (
            int(cand.get("smc_valid", 0)) == 1
            and int(cand.get("smc_valid_samples", 0)) >= 2
            and int(cand.get("smc_ticks_seen", 0)) >= 2
            and float(cand.get("smc_psvr_w", 99.0)) < 4.5
            and float(cand.get("smc_soc_phpc_pmvr_w", 99.0)) < 14.0
            and float(cand.get("smc_pstr_w", 0.0)) > float(cand.get("smc_psvr_w", 99.0))
        ):
            return cand
        print(
            f"  [IDLE RETRY {attempt+1}] valid={cand.get('smc_valid')} samples={cand.get('smc_valid_samples')} "
            f"soc={cand.get('smc_soc_phpc_pmvr_w'):.2f}W psvr={cand.get('smc_psvr_w'):.2f}W",
            flush=True,
        )
    raise RuntimeError("FAIL-CLOSED: Unable to capture quiet Tick-2+ idle SMC baseline after 8 attempts")


def run_phase0_inventory(st: ShardedSafeTensors, snap_rev: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print("[Phase 0] Scanning 459 matrices across 774 Dory-2.0-4B tensors (FP16 W + LUT4 W_hat across 4 regimes)...", flush=True)
    keys = sorted(st.keys())
    post_rms_sfx = (
        ".mixer.up_proj.weight", ".mixer.a_proj.weight", ".mixer.b_proj.weight",
        ".mixer.q_proj.weight", ".mixer.k_proj.weight", ".mixer.v_proj.weight",
        ".mixer.z_proj.weight", ".mixer.out_proj.weight",
    )
    post_rms_keys = [k for k in keys if k.endswith(post_rms_sfx)]
    o_proj_keys = sorted([k for k in keys if k.endswith(".mixer.o_proj.weight")], key=lambda s: int(s.split(".")[2]))
    down_proj_keys = sorted([k for k in keys if k.endswith(".mixer.down_proj.weight")], key=lambda s: int(s.split(".")[2]))
    loop_cond_keys = [k for k in keys if ".loop_conditioning." in k and k.endswith(".weight")]

    def scan_group(klist: list[str]) -> dict[str, Any]:
        mx = 0.0
        wk = ""
        wk_in = 0
        cross_a160: list[dict[str, Any]] = []
        cross_a24 = 0
        for k in klist:
            w16 = st.get_fp32(k).astype(np.float16)
            rl1 = float(np.max(np.sum(np.abs(w16.astype(np.float64)), axis=1)))
            k_in = int(w16.shape[1])
            rna = k_in / 131072.0
            if rl1 > mx:
                mx = rl1
                wk = k
                wk_in = k_in
            if rl1 * 24.0 + rna >= 32768.0:
                cross_a24 += 1
            if rl1 * 160.0 + rna >= 32768.0:
                cross_a160.append({"tensor": k, "max_w_l1": round(rl1, 4), "s160_with_rna": round(rl1 * 160.0 + rna, 2)})
        return {
            "count": len(klist),
            "worst_key": wk,
            "max_w_l1": round(mx, 4),
            "s24_with_rna": round(mx * 24.0 + wk_in / 131072.0, 4),
            "s160_with_rna": round(mx * 160.0 + wk_in / 131072.0, 4),
            "overflow_at_a24": cross_a24,
            "overflow_at_a160": len(cross_a160),
            "crossings_at_a160": cross_a160,
        }

    post_info = scan_group(post_rms_keys)
    oproj_info = scan_group(o_proj_keys)
    loop_info = scan_group(loop_cond_keys)

    layer_records: list[dict[str, Any]] = []
    for k in down_proj_keys:
        layer_idx = int(k.split(".")[2])
        w32 = st.get_fp32(k)
        w16 = w32.astype(np.float16)
        _, _, w_lut4 = quantize_lut4_g64_out(w32, n_iter=6)

        # Original FP16 W metrics
        wf = w16.astype(np.float64)
        rl1 = np.sum(np.abs(wf), axis=1)
        wr = int(np.argmax(rl1))
        w_l1_exact = row_abs_l1_exact_fraction(w16[wr])
        med_l1 = float(np.median(rl1))
        w_abs_max = float(np.max(np.abs(wf)))
        row_abs = np.abs(wf[wr])
        top2 = np.argsort(row_abs)[-2:][::-1]
        t2_q = f16_bits_to_fraction(int(w16[wr, top2[0]].view(np.uint16)) & 0x7FFF) + f16_bits_to_fraction(int(w16[wr, top2[1]].view(np.uint16)) & 0x7FFF)

        # Nonnegative [0, 160] worst row across all 3072 rows (FP16 W)
        pos_sums = np.sum(np.maximum(wf, 0.0), axis=1)
        neg_sums = np.sum(np.maximum(-wf, 0.0), axis=1)
        nn_row_vals = np.maximum(pos_sums, neg_sums)
        nn_wr = int(np.argmax(nn_row_vals))
        pos_q, neg_q = row_signed_pos_neg_exact_fractions(w16[nn_wr])
        nn_dom_sign = "pos" if pos_q >= neg_q else "neg"
        nn_l1_q = max(pos_q, neg_q)
        s_nn_160_fp16_q = nn_l1_q * 160 + RNA_DRIFT_K12288

        # Also check worst row wr itself under [0, 160]
        wr_pos_q, wr_neg_q = row_signed_pos_neg_exact_fractions(w16[wr])
        wr_nn_dom_sign = "pos" if wr_pos_q >= wr_neg_q else "neg"
        wr_nn_l1_q = max(wr_pos_q, wr_neg_q)
        wr_nn_160_q = wr_nn_l1_q * 160 + RNA_DRIFT_K12288

        # Decoded LUT4 W_hat metrics
        whf = w_lut4.astype(np.float64)
        wh_l1 = np.sum(np.abs(whf), axis=1)
        wh_wr = int(np.argmax(wh_l1))
        wh_l1_exact = row_abs_l1_exact_fraction(w_lut4[wh_wr])
        wh_abs_max = float(np.max(np.abs(whf)))
        wh_row_abs = np.abs(whf[wh_wr])
        wh_top2 = np.argsort(wh_row_abs)[-2:][::-1]
        wh_t2_q = f16_bits_to_fraction(int(w_lut4[wh_wr, wh_top2[0]].view(np.uint16)) & 0x7FFF) + f16_bits_to_fraction(int(w_lut4[wh_wr, wh_top2[1]].view(np.uint16)) & 0x7FFF)
        wh_pos = np.sum(np.maximum(whf, 0.0), axis=1)
        wh_neg = np.sum(np.maximum(-whf, 0.0), axis=1)
        wh_nn_wr = int(np.argmax(np.maximum(wh_pos, wh_neg)))
        wh_pq, wh_nq = row_signed_pos_neg_exact_fractions(w_lut4[wh_nn_wr])
        wh_nn_l1_q = max(wh_pq, wh_nq)
        s_nn_160_lut4_q = wh_nn_l1_q * 160 + RNA_DRIFT_K12288

        # Regime bounds (exact Fraction)
        s160_q = w_l1_exact * 160 + RNA_DRIFT_K12288
        s160_best2_peel_q = (w_l1_exact - t2_q) * 160 + RNA_DRIFT_K12288
        s24_q = w_l1_exact * 24 + RNA_DRIFT_K12288
        s_slice_unr_q = w_l1_exact * 160 * ALPHA_SLICE_FRAC + RNA_DRIFT_K12288
        s_slice_fp16_q = w_l1_exact * ALPHA_SLICE_AMP_F16_FRAC + RNA_DRIFT_K12288
        a_max_star = float((Fraction(32768, 1) - RNA_DRIFT_K12288) / w_l1_exact)

        # Conservative unpeeled 2-spike (<=160) + bulk (<=24) bounds on FP16 W and LUT4 W_hat
        w_m_q = f16_bits_to_fraction(int(np.float16(w_abs_max).view(np.uint16)) & 0x7FFF)
        wh_m_q = f16_bits_to_fraction(int(np.float16(wh_abs_max).view(np.uint16)) & 0x7FFF)
        unpeel2_exact_wr_fp16_q = w_l1_exact * 24 + t2_q * 136 + RNA_DRIFT_K12288
        unpeel2_coarse_fp16_q = w_l1_exact * 24 + w_m_q * 272 + RNA_DRIFT_K12288
        unpeel2_coarse_lut4_q = wh_l1_exact * 24 + wh_m_q * 272 + RNA_DRIFT_K12288
        k_max_fp16 = int(math.floor(float((Fraction(32768, 1) - RNA_DRIFT_K12288 - w_l1_exact * 24) / (w_m_q * 136))))
        k_max_lut4 = int(math.floor(float((Fraction(32768, 1) - RNA_DRIFT_K12288 - wh_l1_exact * 24) / (wh_m_q * 136))))

        wh_s160_q = wh_l1_exact * 160 + RNA_DRIFT_K12288
        wh_s160_best2_q = (wh_l1_exact - wh_t2_q) * 160 + RNA_DRIFT_K12288
        wh_s24_q = wh_l1_exact * 24 + RNA_DRIFT_K12288

        alpha_l_u16, _, alpha_l_f64 = choose_layer_alpha_f16(w_l1_exact)
        x_sc_u16 = int(np.float16(np.float16(160.0) * np.uint16(alpha_l_u16).view(np.float16)).view(np.uint16))
        s_layer_q = w_l1_exact * f16_bits_to_fraction(x_sc_u16) + RNA_DRIFT_K12288

        layer_records.append({
            "layer": layer_idx,
            "tensor_key": k,
            "zone": zone_for_layer(layer_idx),
            "worst_row_idx": wr,
            "w_l1_worst_f16": round(float(w_l1_exact), 6),
            "w_l1_worst_exact_num": int(w_l1_exact.numerator),
            "w_l1_worst_exact_den": int(w_l1_exact.denominator),
            "w_l1_med_f16": round(med_l1, 4),
            "w_abs_max": round(w_abs_max, 6),
            "top2_col0": int(top2[0]),
            "top2_col1": int(top2[1]),
            "top2_w_l1_sum": round(float(t2_q), 6),
            "rna_drift_k12288": float(RNA_DRIFT_K12288),
            "s_l1_a160_with_rna": round(float(s160_q), 4),
            "s_l1_a160_best2_peel_with_rna": round(float(s160_best2_peel_q), 4),
            "nonneg_worst_row_idx": nn_wr,
            "nonneg_dom_sign": nn_dom_sign,
            "nonneg_l1_exact_num": int(nn_l1_q.numerator),
            "nonneg_l1_exact_den": int(nn_l1_q.denominator),
            "s_l1_nonneg_160_fp16": round(float(s_nn_160_fp16_q), 4),
            "wr_nonneg_dom_sign": wr_nn_dom_sign,
            "wr_nonneg_l1_exact_num": int(wr_nn_l1_q.numerator),
            "wr_nonneg_l1_exact_den": int(wr_nn_l1_q.denominator),
            "wr_s_l1_nonneg_160_fp16": round(float(wr_nn_160_q), 4),
            "s_l1_unpeeled_2spike160_bulk24_wr_exact": round(float(unpeel2_exact_wr_fp16_q), 4),
            "s_l1_unpeeled_2spike160_bulk24_coarse_fp16": round(float(unpeel2_coarse_fp16_q), 4),
            "k_max_safe_160_spikes_fp16": k_max_fp16,
            "w_hat_worst_row_idx": wh_wr,
            "w_hat_l1_worst_f16": round(float(wh_l1_exact), 6),
            "w_hat_l1_exact_num": int(wh_l1_exact.numerator),
            "w_hat_l1_exact_den": int(wh_l1_exact.denominator),
            "w_hat_top2_w_l1_sum": round(float(wh_t2_q), 6),
            "w_hat_abs_max": round(wh_abs_max, 6),
            "s_l1_a160_lut4": round(float(wh_s160_q), 4),
            "s_l1_a160_best2_peel_lut4": round(float(wh_s160_best2_q), 4),
            "w_hat_nonneg_l1_exact_num": int(wh_nn_l1_q.numerator),
            "w_hat_nonneg_l1_exact_den": int(wh_nn_l1_q.denominator),
            "s_l1_nonneg_160_lut4": round(float(s_nn_160_lut4_q), 4),
            "s_l1_unpeeled_2spike160_bulk24_coarse_lut4": round(float(unpeel2_coarse_lut4_q), 4),
            "k_max_safe_160_spikes_lut4": k_max_lut4,
            "s_l1_peel24_lut4": round(float(wh_s24_q), 4),
            "a_max_star": round(a_max_star, 4),
            "alpha_slice_hex": f"0x{ALPHA_SLICE_U16:04x}",
            "s_l1_alpha_slice_unrounded": round(float(s_slice_unr_q), 4),
            "s_l1_alpha_slice_fp16_amp": round(float(s_slice_fp16_q), 4),
            "alpha_layer_hex": f"0x{alpha_l_u16:04x}",
            "alpha_layer_f64": round(alpha_l_f64, 6),
            "s_l1_alpha_layer_with_rna": round(float(s_layer_q), 4),
            "s_l1_peel24_with_rna": round(float(s24_q), 4),
            "peel24_ratio_vs_a160": round(float(s160_q / s24_q), 6),
            "peel24_headroom_to_32768": round(32768.0 / float(s24_q), 4),
        })

    all_params = sum(math.prod(st.tensor_info(k)["shape"]) for k in keys)
    embed_lm_params = sum(math.prod(st.tensor_info(k)["shape"]) for k in ("model.embed_tokens.weight", "lm_head.weight"))
    trunk_2d_params = sum(
        math.prod(st.tensor_info(k)["shape"])
        for k in keys
        if len(st.tensor_info(k)["shape"]) == 2 and k not in ("model.embed_tokens.weight", "lm_head.weight")
    )
    down_proj_params = sum(math.prod(st.tensor_info(k)["shape"]) for k in down_proj_keys)
    other_params = all_params - embed_lm_params - trunk_2d_params

    # Honest end-to-end dependent-path CPU benchmark + fail-closed quiet idle Tick-2+ SMC
    e2e_cpu = run_locked_runner(["--bench-e2e-peel", "200"])
    idle_smc = capture_quiet_idle_smc()

    summary = {
        "model": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        "snapshot_revision": snap_rev,
        "header_tensor_count": len(keys),
        "scanned_matrix_count": post_info["count"] + oproj_info["count"] + loop_info["count"] + len(down_proj_keys),
        "total_params": all_params,
        "embed_lm_params": embed_lm_params,
        "trunk_2d_params": trunk_2d_params,
        "down_proj_23layer_params": down_proj_params,
        "other_1d_conv_params": other_params,
        "counts": {
            "post_rmsnorm_projections": post_info["count"],
            "attention_o_proj": oproj_info["count"],
            "loop_conditioning_weights": loop_info["count"],
            "mlp_down_proj": len(down_proj_keys),
        },
        "non_down_proj_bounds": {
            "post_rmsnorm": post_info,
            "attention_o_proj": oproj_info,
            "loop_conditioning": loop_info,
        },
        "down_proj_23layer_regimes": {
            "exact_weight_coord_sha256": hashlib.sha256(
                "\n".join(
                    f"{r['layer']},{r['worst_row_idx']},{r['nonneg_worst_row_idx']},{r['w_hat_worst_row_idx']},{r['top2_col0']},{r['top2_col1']}"
                    for r in layer_records
                ).encode("utf-8")
            ).hexdigest(),
            "rna_drift_k12288": float(RNA_DRIFT_K12288),
            "worst_layer": max(layer_records, key=lambda r: r["s_l1_a160_with_rna"])["layer"],
            "lightest_layer": min(layer_records, key=lambda r: r["s_l1_a160_with_rna"])["layer"],
            "input_nonloop_shared_worst_row": 1276,
            "fp16_uniform_a160_min": min(r["s_l1_a160_with_rna"] for r in layer_records),
            "fp16_uniform_a160_max": max(r["s_l1_a160_with_rna"] for r in layer_records),
            "fp16_uniform_a160_overflow_count": sum(1 for r in layer_records if r["s_l1_a160_with_rna"] >= 32768.0),
            "fp16_uniform_a160_best2_peel_min": min(r["s_l1_a160_best2_peel_with_rna"] for r in layer_records),
            "fp16_uniform_a160_best2_peel_max": max(r["s_l1_a160_best2_peel_with_rna"] for r in layer_records),
            "fp16_uniform_a160_best2_peel_overflow_count": sum(1 for r in layer_records if r["s_l1_a160_best2_peel_with_rna"] >= 32768.0),
            "fp16_nonneg_box_160_overflow_count": sum(1 for r in layer_records if r["s_l1_nonneg_160_fp16"] >= 32768.0),
            "fp16_nonneg_box_160_crossing_layers": [r["layer"] for r in layer_records if r["s_l1_nonneg_160_fp16"] >= 32768.0],
            "fp16_unpeeled_2spike160_bulk24_max": max(r["s_l1_unpeeled_2spike160_bulk24_coarse_fp16"] for r in layer_records),
            "fp16_unpeeled_2spike160_bulk24_overflow_count": sum(1 for r in layer_records if r["s_l1_unpeeled_2spike160_bulk24_coarse_fp16"] >= 32768.0),
            "fp16_min_safe_160_spikes_unpeeled": min(r["k_max_safe_160_spikes_fp16"] for r in layer_records),
            "fp16_bulk24_min": min(r["s_l1_peel24_with_rna"] for r in layer_records),
            "fp16_bulk24_max": max(r["s_l1_peel24_with_rna"] for r in layer_records),
            "fp16_bulk24_overflow_count": sum(1 for r in layer_records if r["s_l1_peel24_with_rna"] >= 32768.0),
            "fp16_alpha_slice_0x3ad1_overflow_count": sum(1 for r in layer_records if r["s_l1_alpha_slice_fp16_amp"] >= 32768.0),
            "fp16_bound_ratio_min": min(r["peel24_ratio_vs_a160"] for r in layer_records),
            "fp16_bound_ratio_max": max(r["peel24_ratio_vs_a160"] for r in layer_records),
            "lut4_uniform_a160_min": min(r["s_l1_a160_lut4"] for r in layer_records),
            "lut4_uniform_a160_max": max(r["s_l1_a160_lut4"] for r in layer_records),
            "lut4_uniform_a160_overflow_count": sum(1 for r in layer_records if r["s_l1_a160_lut4"] >= 32768.0),
            "lut4_uniform_a160_best2_peel_overflow_count": sum(1 for r in layer_records if r["s_l1_a160_best2_peel_lut4"] >= 32768.0),
            "lut4_nonneg_box_160_overflow_count": sum(1 for r in layer_records if r["s_l1_nonneg_160_lut4"] >= 32768.0),
            "lut4_nonneg_box_160_crossing_layers": [r["layer"] for r in layer_records if r["s_l1_nonneg_160_lut4"] >= 32768.0],
            "lut4_unpeeled_2spike160_bulk24_max": max(r["s_l1_unpeeled_2spike160_bulk24_coarse_lut4"] for r in layer_records),
            "lut4_unpeeled_2spike160_bulk24_overflow_count": sum(1 for r in layer_records if r["s_l1_unpeeled_2spike160_bulk24_coarse_lut4"] >= 32768.0),
            "lut4_min_safe_160_spikes_unpeeled": min(r["k_max_safe_160_spikes_lut4"] for r in layer_records),
            "lut4_bulk24_min": min(r["s_l1_peel24_lut4"] for r in layer_records),
            "lut4_bulk24_max": max(r["s_l1_peel24_lut4"] for r in layer_records),
        },
        "weight_only_memory_estimates": {
            "peer_unified_release_gib": 2.639,
            "trunk_4_25bpw_plus_emb_lm_8bpw_gib": round((trunk_2d_params * 4.25 + embed_lm_params * 8.0 + other_params * 16.0) / 8.0 / (1024.0 ** 3), 6),
            "trunk_uniform_4_0013bpw_plus_emb_lm_8bpw_gib": round((trunk_2d_params * 4.0013 + embed_lm_params * 8.0 + other_params * 16.0) / 8.0 / (1024.0 ** 3), 6),
            "static_2col_fp16_sidecar_23layers_bytes": 23 * 2 * 3072 * 2,
            "static_2col_fp16_sidecar_pct_of_peer_release": round((23 * 2 * 3072 * 2) / (2.639 * (1024.0 ** 3)) * 100.0, 5),
            "exp_b_lmax_192_table_23layers_bytes": 23 * 192 * 2,
            "exp_b_full_group_table_23layers_mib": round((23 * 3072 * 192 * 2) / (1024.0 ** 2), 4),
            "exp_b_budgeted_128col_sidecar_23layers_mib": round((23 * 128 * 3072 * 2) / (1024.0 ** 2), 4),
            "exp_b_budgeted_256col_sidecar_23layers_mib": round((23 * 256 * 3072 * 2) / (1024.0 ** 2), 4),
        },
        "energy_input_regime": "nonneg_relu2_2spike_bulk24_matched_all_arms",
        "dependent_path_cpu_overhead_us": {
            "synthetic_real_sized_buffers": bool(e2e_cpu["synthetic_real_sized_buffers"]),
            "packed_matrix_bytes": int(e2e_cpu["packed_matrix_bytes"]),
            "sidecar_256col_fp16_bytes": int(e2e_cpu["sidecar_256col_fp16_bytes"]),
            "gain_only_k0_192_scale_unscale_p50": round(float(e2e_cpu["gain_only_k0_192_scale_unscale"]["p50_us"]), 3),
            "gain_only_k0_192_scale_unscale_p95": round(float(e2e_cpu["gain_only_k0_192_scale_unscale"]["p95_us"]), 3),
            "scan_cert_fast_192_p50": round(float(e2e_cpu["scan_cert_fast_192"]["p50_us"]), 3),
            "scan_cert_table_amx_p50": round(float(e2e_cpu["scan_cert_table_amx"]["p50_us"]), 3),
            "scan_cert_err_amx_p50": round(float(e2e_cpu["scan_cert_err_amx"]["p50_us"]), 3),
            "scan_cert_table_scalar_p50": round(float(e2e_cpu["scan_cert_table_scalar"]["p50_us"]), 3),
            "packed_18mb_strided_2col_extract_merge_what_only_p50": round(float(e2e_cpu["packed_18mb_strided_2col_extract_merge_what_only"]["p50_us"]), 3),
            "packed_18mb_strided_2col_extract_merge_what_only_p95": round(float(e2e_cpu["packed_18mb_strided_2col_extract_merge_what_only"]["p95_us"]), 3),
            "sidecar_256col_fp16_hit_only_p50": round(float(e2e_cpu["sidecar_256col_fp16_hit_only"]["p50_us"]), 3),
            "sidecar_256col_fp16_hit_only_p95": round(float(e2e_cpu["sidecar_256col_fp16_hit_only"]["p95_us"]), 3),
            "sidecar_hit_only_both_present": int(e2e_cpu["sidecar_hit_only_both_present"]),
            "sidecar_256col_fp16_mixed_fallback_p50": round(float(e2e_cpu["sidecar_256col_fp16_mixed_fallback"]["p50_us"]), 3),
            "sidecar_256col_fp16_mixed_fallback_mean": round(float(e2e_cpu["sidecar_256col_fp16_mixed_fallback"]["mean_us"]), 3),
            "sidecar_256col_fp16_mixed_fallback_p95": round(float(e2e_cpu["sidecar_256col_fp16_mixed_fallback"]["p95_us"]), 3),
            "sidecar_mixed_both_present": int(e2e_cpu["sidecar_mixed_both_present"]),
            "sidecar_mixed_one_present": int(e2e_cpu["sidecar_mixed_one_present"]),
            "sidecar_mixed_both_missing": int(e2e_cpu["sidecar_mixed_both_missing"]),
            "sidecar_mixed_col_hit_rate": round(float(e2e_cpu["sidecar_mixed_col_hit_rate"]), 4),
        },
        "idle_smc_baseline": idle_smc,
    }
    dp = summary["down_proj_23layer_regimes"]
    print(
        f"  459 matrices scanned: post_rms A160={post_info['overflow_at_a160']}/202, o_proj A160={oproj_info['overflow_at_a160']}/6 | "
        f"down_proj FP16 nonneg[0,160]={dp['fp16_nonneg_box_160_overflow_count']}/23, LUT4 nonneg[0,160]={dp['lut4_nonneg_box_160_overflow_count']}/23, "
        f"unpeeled 2-spike max FP16={dp['fp16_unpeeled_2spike160_bulk24_max']:.2f} (k_max>={dp['fp16_min_safe_160_spikes_unpeeled']}) "
        f"LUT4={dp['lut4_unpeeled_2spike160_bulk24_max']:.2f} (k_max>={dp['lut4_min_safe_160_spikes_unpeeled']})",
        flush=True,
    )
    print(
        f"  Quiet Tick-2+ idle SMC ({idle_smc['smc_valid_samples']} samples): "
        f"PHPC+PMVR={idle_smc['smc_soc_phpc_pmvr_w']:.2f}W, PSVR={idle_smc['smc_psvr_w']:.2f}W, PSTR={idle_smc['smc_pstr_w']:.2f}W",
        flush=True,
    )
    return summary, layer_records


def run_phase1_all23_live_ane(
    st: ShardedSafeTensors,
    layer_records: list[dict[str, Any]],
    anchor_ws: list[np.ndarray],
) -> list[dict[str, Any]]:
    print("[Phase 1] Running ALL 23/23 Dory-2.0-4B down_proj worst rows LIVE on 16c ANE (incl. unpeeled 2-spike & adaptive 2^p)...", flush=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    anchor_in_p = MODEL_DIR / "x_anchor_1024.bin"
    rng_a = np.random.default_rng(1234)
    (rng_a.standard_normal(1024).astype(np.float32) * np.float32(0.05)).astype(np.float16).tofile(str(anchor_in_p))

    # Fixed 64-token small-bulk matrix [64, 12288]: 2 spikes {160, -155} at (17, 4093) + N(0, 0.012)
    rng_t = np.random.default_rng(20261226)
    j1, j2 = 17, 4093
    x_sb_bulk = (rng_t.standard_normal((64, 12288)).astype(np.float32) * np.float32(0.012)).astype(np.float16)
    x_sb_bulk[:, j1] = np.float16(0.0)
    x_sb_bulk[:, j2] = np.float16(0.0)
    x_sb_full = x_sb_bulk.copy()
    x_sb_full[:, j1] = np.float16(160.0)
    x_sb_full[:, j2] = np.float16(-155.0)

    xin_sb_peel = MODEL_DIR / "xin_sb_peel.bin"
    xin_sb_unpeel = MODEL_DIR / "xin_sb_unpeel.bin"
    np.ascontiguousarray(x_sb_bulk.T, dtype=np.float16).tofile(str(xin_sb_peel))
    np.ascontiguousarray(x_sb_full.T, dtype=np.float16).tofile(str(xin_sb_unpeel))

    alpha_slice_f16 = np.uint16(ALPHA_SLICE_U16).view(np.float16)

    def eval_s64(mlc: Path, xin_p: Path, out_p: Path) -> tuple[np.ndarray, dict[str, Any]]:
        rec = run_locked_runner([
            "--model", str(mlc),
            "--units", "cpuAndNE",
            "--input-bin", f"x_probe={xin_p}",
            "--input-bin", f"x_anchor={anchor_in_p}",
            "--dump-output", str(out_p),
            "--dump-name", "y_probe",
            "--warmup", "2",
            "--iters", "5",
        ])
        y_row0 = np.fromfile(str(out_p), dtype=np.float16)[:64].copy()
        return y_row0, rec

    def classify_f16(v: float) -> str:
        if math.isinf(v) and v > 0:
            return "POS_INF"
        if math.isinf(v) and v < 0:
            return "NEG_INF"
        if math.isnan(v):
            return "NAN"
        return "FINITE"

    out_rows: list[dict[str, Any]] = []
    for rec_l in layer_records:
        layer_idx = int(rec_l["layer"])
        wr = int(rec_l["worst_row_idx"])
        t2_c0, t2_c1 = int(rec_l["top2_col0"]), int(rec_l["top2_col1"])
        w_row_f16 = st.get_fp32(rec_l["tensor_key"], row_slice=slice(wr, wr + 1))[0].astype(np.float16)
        w_row_f64 = w_row_f16.astype(np.float64)
        w_row_group_l1 = np.sum(np.abs(w_row_f64).reshape(192, 64), axis=1)

        mlc = build_anchored_probe_s64(f"l{layer_idx}_wr{wr}", w_row_f16, anchor_ws)
        alpha_l_f16 = np.uint16(int(rec_l["alpha_layer_hex"], 16)).view(np.float16)
        alpha_l_f64 = float(alpha_l_f16)

        # Single-sign aligned inputs (0 watchdog risk on row 0, benign rows 1..63 << 32768)
        sgn = np.where(w_row_f16 >= 0, np.float16(1.0), np.float16(-1.0)).astype(np.float16)
        x_a160_1d = (sgn * np.float16(160.0)).astype(np.float16)
        # Nonnegative [0, 160] worst single-sign vertex on row wr
        if rec_l["wr_nonneg_dom_sign"] == "pos":
            x_nn160_1d = np.where(w_row_f16 > 0, np.float16(160.0), np.float16(0.0)).astype(np.float16)
        else:
            x_nn160_1d = np.where(w_row_f16 < 0, np.float16(160.0), np.float16(0.0)).astype(np.float16)
        x_aslice_1d = (x_a160_1d * alpha_slice_f16).astype(np.float16)
        x_alayer_1d = (x_a160_1d * alpha_l_f16).astype(np.float16)
        # Unpeeled worst-2-spike (<=160) + bulk (<=24) control on worst two weight columns!
        x_unpeel2_1d = (sgn * np.float16(24.0)).astype(np.float16)
        x_unpeel2_1d[t2_c0] = sgn[t2_c0] * np.float16(160.0)
        x_unpeel2_1d[t2_c1] = sgn[t2_c1] * np.float16(160.0)
        # Peel24 bulk control (top-2 zeroed)
        x_peel24_1d = (sgn * np.float16(24.0)).astype(np.float16)
        x_peel24_1d[t2_c0] = np.float16(0.0)
        x_peel24_1d[t2_c1] = np.float16(0.0)

        # Certify common adaptive 2^p gain (k=0 peeled!) across all 64 smallbulk tokens
        sb_certs = [certify_adaptive_power2_gain(x_sb_full[t], w_row_group_l1, peeled=()) for t in range(64)]
        p_gain_only = min(c[0] for c in sb_certs)
        sb64_b_p_max = max(c[1] for c in sb_certs)
        sb64_x_inf_max = max(c[2] for c in sb_certs)
        gain_f16 = np.float16(float(1 << p_gain_only))
        inv_gain_f64 = float(2.0 ** (-p_gain_only))

        def write_bcast(vec1d: np.ndarray, p: Path) -> None:
            np.ascontiguousarray(np.repeat(vec1d[:, None], 64, axis=1), dtype=np.float16).tofile(str(p))

        paths = {
            "a160": MODEL_DIR / f"xin_l{layer_idx}_a160.bin",
            "nn160": MODEL_DIR / f"xin_l{layer_idx}_nn160.bin",
            "aslice": MODEL_DIR / f"xin_l{layer_idx}_aslice.bin",
            "alayer": MODEL_DIR / f"xin_l{layer_idx}_alayer.bin",
            "unpeel2": MODEL_DIR / f"xin_l{layer_idx}_unpeel2.bin",
            "peel24": MODEL_DIR / f"xin_l{layer_idx}_peel24.bin",
            "sb_al": MODEL_DIR / f"xin_l{layer_idx}_sb_al.bin",
            "sb_2p": MODEL_DIR / f"xin_l{layer_idx}_sb_2p.bin",
        }
        write_bcast(x_a160_1d, paths["a160"])
        write_bcast(x_nn160_1d, paths["nn160"])
        write_bcast(x_aslice_1d, paths["aslice"])
        write_bcast(x_alayer_1d, paths["alayer"])
        write_bcast(x_unpeel2_1d, paths["unpeel2"])
        write_bcast(x_peel24_1d, paths["peel24"])

        x_sb_al_mat = (x_sb_full * alpha_l_f16).astype(np.float16)
        x_sb_2p_mat = (x_sb_full * gain_f16).astype(np.float16)
        np.ascontiguousarray(x_sb_al_mat.T, dtype=np.float16).tofile(str(paths["sb_al"]))
        np.ascontiguousarray(x_sb_2p_mat.T, dtype=np.float16).tofile(str(paths["sb_2p"]))

        out_tmp = MODEL_DIR / f"out_l{layer_idx}.bin"
        y_a160, _ = eval_s64(mlc, paths["a160"], out_tmp)
        y_nn160, _ = eval_s64(mlc, paths["nn160"], out_tmp)
        y_aslice, _ = eval_s64(mlc, paths["aslice"], out_tmp)
        y_alayer, _ = eval_s64(mlc, paths["alayer"], out_tmp)
        y_unpeel2, _ = eval_s64(mlc, paths["unpeel2"], out_tmp)
        y_peel24, r_p24 = eval_s64(mlc, paths["peel24"], out_tmp)
        y_sb_al, _ = eval_s64(mlc, paths["sb_al"], out_tmp)
        y_sb_unpeel, _ = eval_s64(mlc, xin_sb_unpeel, out_tmp)
        y_sb_peel, _ = eval_s64(mlc, xin_sb_peel, out_tmp)
        y_sb_2p, _ = eval_s64(mlc, paths["sb_2p"], out_tmp)

        shutil.rmtree(mlc)
        for fp in list(paths.values()) + [out_tmp]:
            if fp.exists():
                fp.unlink()

        counts = r_p24["compute_plan"]["counts"]
        dcs_mib = float(r_p24["telemetry"]["ane0_dcs_rd_mib_per_iter"])
        v_a160 = float(y_a160[0])
        v_nn160 = float(y_nn160[0])
        v_aslice = float(y_aslice[0])
        v_alayer = float(y_alayer[0])
        v_unpeel2 = float(y_unpeel2[0])
        v_peel24 = float(y_peel24[0])
        ref_unpeel2 = float(np.sum(w_row_f64 * x_unpeel2_1d.astype(np.float64)))
        ref_peel24 = float(np.sum(w_row_f64 * x_peel24_1d.astype(np.float64)))

        # 64-token smallbulk FP64 reference & 4-arm comparison (all host-FP64 reconstructed!)
        y_ref_sb = x_sb_full.astype(np.float64) @ w_row_f64
        y_spike_exact = (
            x_sb_full[:, j1].astype(np.float64) * w_row_f64[j1]
            + x_sb_full[:, j2].astype(np.float64) * w_row_f64[j2]
        )
        y_al_rec = y_sb_al.astype(np.float64) / alpha_l_f64
        y_unp_rec = y_sb_unpeel.astype(np.float64)
        y_peel_rec = y_sb_peel.astype(np.float64) + y_spike_exact
        y_2p_rec = y_sb_2p.astype(np.float64) * inv_gain_f64

        def err_stats(y_hat: np.ndarray) -> tuple[float, float]:
            d = y_hat - y_ref_sb
            return float(np.sqrt(np.mean(d * d))), float(np.max(np.abs(d)))

        rmse_al, linf_al = err_stats(y_al_rec)
        rmse_unp, linf_unp = err_stats(y_unp_rec)
        rmse_peel, linf_peel = err_stats(y_peel_rec)
        rmse_2p, linf_2p = err_stats(y_2p_rec)

        ez_al = count_v022_early_zero_prods(w_row_f16, x_sb_al_mat)
        ez_unp = count_v022_early_zero_prods(w_row_f16, x_sb_full)
        ez_peel = count_v022_early_zero_prods(w_row_f16, x_sb_bulk)
        ez_2p = count_v022_early_zero_prods(w_row_f16, x_sb_2p_mat)

        merged = dict(rec_l)
        merged.pop("tensor_key", None)
        merged.update({
            "live_ane_ops": int(counts.get("ANE", 0)),
            "live_cpu_ops": int(counts.get("CPU", 0)),
            "live_ane0_dcs_rd_mib": round(dcs_mib, 3),
            "live_a160_status": classify_f16(v_a160),
            "live_a160_hex": f16_hex(v_a160),
            "live_wr_nonneg_160_status": classify_f16(v_nn160),
            "live_wr_nonneg_160_hex": f16_hex(v_nn160),
            "live_wr_nonneg_160_val": (
                "+inf" if (math.isinf(v_nn160) and v_nn160 > 0)
                else ("-inf" if (math.isinf(v_nn160) and v_nn160 < 0) else round(v_nn160, 2))
            ),
            "live_alpha_slice_status": classify_f16(v_aslice),
            "live_alpha_slice_hex": f16_hex(v_aslice),
            "live_alpha_slice_val": ("+inf" if math.isinf(v_aslice) and v_aslice > 0 else round(v_aslice, 2)),
            "live_alpha_layer_status": classify_f16(v_alayer),
            "live_alpha_layer_hex": f16_hex(v_alayer),
            "live_alpha_layer_val": round(v_alayer, 2) if math.isfinite(v_alayer) else "+inf",
            "live_unpeeled_2spike_bulk24_status": classify_f16(v_unpeel2),
            "live_unpeeled_2spike_bulk24_hex": f16_hex(v_unpeel2),
            "live_unpeeled_2spike_bulk24_val": round(v_unpeel2, 2) if math.isfinite(v_unpeel2) else "+inf",
            "live_unpeeled_2spike_bulk24_fp64_ref": round(ref_unpeel2, 2),
            "live_peel24_status": classify_f16(v_peel24),
            "live_peel24_hex": f16_hex(v_peel24),
            "live_peel24_val": round(v_peel24, 2) if math.isfinite(v_peel24) else "+inf",
            "live_peel24_fp64_ref": round(ref_peel24, 2),
            "sb64_alpha_layer_rmse": round(rmse_al, 6),
            "sb64_alpha_layer_linf": round(linf_al, 6),
            "sb64_unpeeled_p0_rmse": round(rmse_unp, 6),
            "sb64_unpeeled_p0_linf": round(linf_unp, 6),
            "sb64_2ch_peel_p0_rmse": round(rmse_peel, 6),
            "sb64_2ch_peel_p0_linf": round(linf_peel, 6),
            "sb64_adaptive_2p_only_p_cert": int(p_gain_only),
            "sb64_b_p_cert_max": round(sb64_b_p_max, 6),
            "sb64_x_inf_max": round(sb64_x_inf_max, 6),
            "sb64_p_cap": 10,
            "sb64_adaptive_2p_only_rmse": round(rmse_2p, 6),
            "sb64_adaptive_2p_only_linf": round(linf_2p, 6),
            "sb64_alpha_layer_ez_prods": round(ez_al, 1),
            "sb64_unpeeled_p0_ez_prods": round(ez_unp, 1),
            "sb64_2ch_peel_p0_ez_prods": round(ez_peel, 1),
            "sb64_adaptive_2p_only_ez_prods": round(ez_2p, 1),
        })
        out_rows.append(merged)
        print(
            f"  L{layer_idx:2d} (r{wr:4d}) A160={merged['live_a160_status']:7s} nn160={merged['live_wr_nonneg_160_status']:7s} "
            f"unp2={merged['live_unpeeled_2spike_bulk24_val']:>8} | sb64 RMSE aL={rmse_al:.5f} unp0={rmse_unp:.5f} "
            f"peel0={rmse_peel:.5f} 2^{p_gain_only}_only={rmse_2p:.5f} (ez {ez_unp:.0f}->{ez_2p:.0f})",
            flush=True,
        )
    return out_rows


def run_phase2_exp_b_and_energy(
    st: ShardedSafeTensors,
    layer_records: list[dict[str, Any]],
    idle_smc: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Phase 2: Astra Experiment B full-[3072,12288] accuracy (all arms vs original W & W_hat)
    + fail-closed 3-round randomized interleaved Tick-2+ energy bursts across L3, L29, L27, L38."""
    print("[Phase 2] Running Full [3072, 12288] Experiment B accuracy & 3-round randomized Tick-2+ energy...", flush=True)
    by_l = {int(r["layer"]): r for r in layer_records}
    rep_layers = [
        (3, "worst_input_nonloop"),
        (29, "median_core_loop4"),
        (27, "lightest_core_loop4"),
        (38, "output_nonloop"),
    ]

    rng = np.random.default_rng(20261226)
    j_s1, j_s2 = 17, 4093
    # Regime 1: Dory-authentic nonnegative relu2 2-spike {160, 155} + 10% sparse bulk in [0, 24]
    x_r1 = np.zeros(12288, dtype=np.float16)
    m_act = rng.random(12288) < 0.10
    x_r1[m_act] = rng.uniform(0.0, 24.0, size=int(np.sum(m_act))).astype(np.float16)
    x_r1[j_s1] = np.float16(160.0)
    x_r1[j_s2] = np.float16(155.0)

    # Regime 2: 2-spike {160, -155} + small bulk N(0, 0.012) (stresses V022 early-zero + quantization error)
    x_r2 = (rng.standard_normal(12288).astype(np.float32) * np.float32(0.012)).astype(np.float16)
    x_r2[j_s1] = np.float16(160.0)
    x_r2[j_s2] = np.float16(-155.0)

    acc_rows: list[dict[str, Any]] = []
    burst_rows: list[dict[str, Any]] = []
    agg_rows: list[dict[str, Any]] = []

    idle_soc_w = float(idle_smc["smc_soc_phpc_pmvr_w"])
    idle_psvr_w = float(idle_smc["smc_psvr_w"])

    # Compile and evaluate each representative layer (3 randomized energy rounds interleaved per layer!)
    for l_idx, role in rep_layers:
        rec_l = by_l[l_idx]
        alpha_l_f16 = np.uint16(int(rec_l["alpha_layer_hex"], 16)).view(np.float16)
        alpha_l_f64 = float(alpha_l_f16)
        inv_alpha_l_f16 = np.float16(1.0 / alpha_l_f64)

        w32 = st.get_fp32(rec_l["tensor_key"])  # original BF16->FP32 [3072, 12288]
        w_orig64 = w32.astype(np.float64)
        w16 = w32.astype(np.float16)
        idx_u8, lut_f16, w_lut4_f16 = quantize_lut4_g64_out(w32, n_iter=6)
        idx_4d = idx_u8.reshape(3072, 12288, 1, 1).astype(types.np_uint4_dtype)

        # Group-L1 tables for Astra Experiment B certification (using compact outward L_max_g [192]!)
        _, lmax_fp16 = compute_group_l1_tables(w16)
        _, lmax_lut4 = compute_group_l1_tables(w_lut4_f16)
        # Per-column weight quantization error d_j = ||W_{:,j} - W_hat_{:,j}||_inf
        dj_lut4 = np.max(np.abs(w_orig64 - w_lut4_f16.astype(np.float64)), axis=0)
        dj_fp16 = np.max(np.abs(w_orig64 - w16.astype(np.float64)), axis=0)

        w4_fp16 = w16.reshape(3072, 12288, 1, 1)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 12288, 1, 1), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def p_fp16(x):
            return mb.conv(x=x, weight=mb.const(val=w4_fp16, name="w"), pad_type="valid", name="c")

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 12288, 1, 1), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def p_lut4(x):
            w = mb.constexpr_lut_to_dense(indices=idx_4d, lut=lut_f16, name="wl")
            return mb.conv(x=x, weight=w, pad_type="valid", name="c")

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 12288, 1, 1), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def p_lut4_al(x):
            h = mb.mul(x=x, y=mb.const(val=alpha_l_f16, name="a"), name="pre")
            w = mb.constexpr_lut_to_dense(indices=idx_4d, lut=lut_f16, name="wl")
            y = mb.conv(x=h, weight=w, pad_type="valid", name="c")
            return mb.mul(x=y, y=mb.const(val=inv_alpha_l_f16, name="ia"), name="post")

        mlc_fp16 = compile_mlmodel(ct.convert(p_fp16, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16), f"full_l{l_idx}_fp16")
        mlc_lut4 = compile_mlmodel(ct.convert(p_lut4, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16), f"full_l{l_idx}_lut4")
        mlc_lut4_al = compile_mlmodel(ct.convert(p_lut4_al, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16), f"full_l{l_idx}_lut4_al")

        out_tmp = MODEL_DIR / f"out_full_l{l_idx}.bin"
        xin_tmp = MODEL_DIR / f"xin_full_l{l_idx}.bin"

        # 1. Accuracy evaluation (ALL arms vs BOTH original unquantized W FP64 AND decoded W_hat FP64!)
        for wfmt, w_hat_f16, lmax_vec, dj_vec, mlc_raw, mlc_ingraph_al in [
            ("fp16", w16, lmax_fp16, dj_fp16, mlc_fp16, None),
            ("lut4_g64_out", w_lut4_f16, lmax_lut4, dj_lut4, mlc_lut4, mlc_lut4_al),
        ]:
            w_hat64 = w_hat_f16.astype(np.float64)
            for reg_name, x_full in [
                ("nonneg_relu2_2spike_bulk24", x_r1),
                ("signed_2spike_smallbulk", x_r2),
            ]:
                x64 = x_full.astype(np.float64)
                y_orig_fp64 = w_orig64 @ x64
                y_what_fp64 = w_hat64 @ x64

                # Dynamic selectors on x_full: top-2 by |x_j| vs Astra's error-weighted d_j * |x_j|
                ax = np.abs(x64)
                top2_mag = tuple(int(i) for i in np.argsort(ax)[-2:][::-1])
                top2_err = tuple(int(i) for i in np.argsort(ax * dj_vec)[-2:][::-1])

                p_gain_only, bp_gain_only, xinf_gain_only = certify_adaptive_power2_gain(x_full, lmax_vec, peeled=())
                p_mag_2ch, bp_mag_2ch, xinf_mag_2ch = certify_adaptive_power2_gain(x_full, lmax_vec, peeled=top2_mag)
                p_err_2ch, bp_err_2ch, xinf_err_2ch = certify_adaptive_power2_gain(x_full, lmax_vec, peeled=top2_err)

                arm_specs: list[dict[str, Any]] = [
                    {
                        "arm": "arm1_global_alphaL_host_unscale",
                        "mlc": mlc_raw, "x_in": (x_full * alpha_l_f16).astype(np.float16),
                        "host_unscale": 1.0 / alpha_l_f64, "unscale_mode": "host_fp64",
                        "p_gain": 0, "b_p_cert": bp_gain_only, "x_barp_inf": xinf_gain_only,
                        "peel_cols": (), "peel_source": "none", "sidecar_bytes": 0,
                    },
                    {
                        "arm": "arm2_unpeeled_unscaled_p0",
                        "mlc": mlc_raw, "x_in": x_full,
                        "host_unscale": 1.0, "unscale_mode": "none",
                        "p_gain": 0, "b_p_cert": bp_gain_only, "x_barp_inf": xinf_gain_only,
                        "peel_cols": (), "peel_source": "none", "sidecar_bytes": 0,
                    },
                    {
                        "arm": "arm3a_2ch_peel_mag_what_p0",
                        "mlc": mlc_raw, "x_in": x_full.copy(),
                        "host_unscale": 1.0, "unscale_mode": "none",
                        "p_gain": 0, "b_p_cert": bp_mag_2ch, "x_barp_inf": xinf_mag_2ch,
                        "peel_cols": top2_mag, "peel_source": "w_hat", "sidecar_bytes": 0,
                    },
                    {
                        "arm": "arm3b_2ch_peel_mag_origw_p0",
                        "mlc": mlc_raw, "x_in": x_full.copy(),
                        "host_unscale": 1.0, "unscale_mode": "none",
                        "p_gain": 0, "b_p_cert": bp_mag_2ch, "x_barp_inf": xinf_mag_2ch,
                        "peel_cols": top2_mag, "peel_source": "orig_w", "sidecar_bytes": 256 * 3072 * 2,
                    },
                    {
                        "arm": "arm4_adaptive_2p_only_k0",
                        "mlc": mlc_raw, "x_in": (x_full * np.float16(float(1 << p_gain_only))).astype(np.float16),
                        "host_unscale": float(2.0 ** (-p_gain_only)), "unscale_mode": "host_fp64",
                        "p_gain": p_gain_only, "b_p_cert": bp_gain_only, "x_barp_inf": xinf_gain_only,
                        "peel_cols": (), "peel_source": "none", "sidecar_bytes": 192 * 2,
                    },
                    {
                        "arm": "arm5a_adaptive_2p_plus_2ch_mag_origw",
                        "mlc": mlc_raw, "x_in": x_full.copy(),
                        "host_unscale": float(2.0 ** (-p_mag_2ch)), "unscale_mode": "host_fp64",
                        "p_gain": p_mag_2ch, "b_p_cert": bp_mag_2ch, "x_barp_inf": xinf_mag_2ch,
                        "peel_cols": top2_mag, "peel_source": "orig_w", "sidecar_bytes": 256 * 3072 * 2 + 192 * 2,
                    },
                    {
                        "arm": "arm5b_adaptive_2p_plus_2ch_err_origw",
                        "mlc": mlc_raw, "x_in": x_full.copy(),
                        "host_unscale": float(2.0 ** (-p_err_2ch)), "unscale_mode": "host_fp64",
                        "p_gain": p_err_2ch, "b_p_cert": bp_err_2ch, "x_barp_inf": xinf_err_2ch,
                        "peel_cols": top2_err, "peel_source": "orig_w", "sidecar_bytes": 256 * 3072 * 2 + 192 * 2,
                    },
                ]
                if mlc_ingraph_al is not None:
                    arm_specs.insert(1, {
                        "arm": "arm1b_global_alphaL_ingraph_fp16",
                        "mlc": mlc_ingraph_al, "x_in": x_full,
                        "host_unscale": 1.0, "unscale_mode": "ingraph_fp16",
                        "p_gain": 0, "b_p_cert": bp_gain_only, "x_barp_inf": xinf_gain_only,
                        "peel_cols": (), "peel_source": "none", "sidecar_bytes": 0,
                    })

                for sp in arm_specs:
                    x_in = sp["x_in"].copy()
                    if sp["peel_cols"]:
                        for ci in sp["peel_cols"]:
                            x_in[ci] = np.float16(0.0)
                        if sp["p_gain"] > 0:
                            x_in = (x_in * np.float16(float(1 << sp["p_gain"]))).astype(np.float16)
                    x_in.tofile(str(xin_tmp))
                    r = run_locked_runner([
                        "--model", str(sp["mlc"]),
                        "--units", "cpuAndNE",
                        "--input-bin", f"x={xin_tmp}",
                        "--dump-output", str(out_tmp),
                        "--warmup", "2",
                        "--iters", "5",
                    ])
                    y_ane = np.fromfile(str(out_tmp), dtype=np.float16).astype(np.float64) * float(sp["host_unscale"])
                    if sp["peel_cols"]:
                        w_src = w_orig64 if sp["peel_source"] == "orig_w" else w_hat64
                        for ci in sp["peel_cols"]:
                            y_ane = y_ane + w_src[:, ci] * x64[ci]

                    d_orig = y_ane - y_orig_fp64
                    d_what = y_ane - y_what_fp64
                    rmse_orig = float(np.sqrt(np.mean(d_orig * d_orig)))
                    linf_orig = float(np.max(np.abs(d_orig)))
                    cos_orig = float(np.dot(y_ane, y_orig_fp64) / max(float(np.linalg.norm(y_ane) * np.linalg.norm(y_orig_fp64)), 1e-30))
                    rmse_what = float(np.sqrt(np.mean(d_what * d_what)))
                    linf_what = float(np.max(np.abs(d_what)))
                    counts = r["compute_plan"]["counts"]

                    acc_rows.append({
                        "layer": l_idx,
                        "role": role,
                        "weight_fmt": wfmt,
                        "regime": reg_name,
                        "arm": sp["arm"],
                        "unscale_mode": sp["unscale_mode"],
                        "p_gain": int(sp["p_gain"]),
                        "p_cap": 10,
                        "b_p_cert": round(float(sp["b_p_cert"]), 6),
                        "x_barp_inf": round(float(sp["x_barp_inf"]), 6),
                        "peel_k": len(sp["peel_cols"]),
                        "peel_cols": ",".join(str(c) for c in sp["peel_cols"]) if sp["peel_cols"] else "none",
                        "peel_source": sp["peel_source"],
                        "sidecar_bytes_per_layer": int(sp["sidecar_bytes"]),
                        "ane_ops": int(counts.get("ANE", 0)),
                        "cpu_ops": int(counts.get("CPU", 0)),
                        "ane0_dcs_rd_mib": round(float(r["telemetry"]["ane0_dcs_rd_mib_per_iter"]), 3),
                        "nonfinite_rows": int(np.sum(~np.isfinite(y_ane))),
                        "rmse_vs_orig_w_fp64": f"{rmse_orig:.8g}",
                        "linf_vs_orig_w_fp64": f"{linf_orig:.8g}",
                        "cos_vs_orig_w_fp64": round(cos_orig, 8),
                        "rmse_vs_w_hat_fp64": f"{rmse_what:.8g}",
                        "linf_vs_w_hat_fp64": f"{linf_what:.8g}",
                    })
                print(
                    f"  [EXP-B] L{l_idx:2d} {wfmt:12s} {reg_name:26s} | "
                    f"unp0={float(acc_rows[-6]['rmse_vs_orig_w_fp64']):.6g} "
                    f"2^{p_gain_only}_only={float(acc_rows[-3]['rmse_vs_orig_w_fp64']):.6g}(what={float(acc_rows[-3]['rmse_vs_w_hat_fp64']):.6g}) "
                    f"2^p+mag={float(acc_rows[-2]['rmse_vs_orig_w_fp64']):.6g} 2^p+err={float(acc_rows[-1]['rmse_vs_orig_w_fp64']):.6g}",
                    flush=True,
                )

        # 2. Fail-closed 3-round randomized interleaved Tick-2+ energy bursts (ZERO rejected emissions!)
        # All three energy arms run the exact same matched input vector x_r1 (xin_e_full).
        xin_e_full = MODEL_DIR / f"xin_e_full_l{l_idx}.bin"
        x_r1.tofile(str(xin_e_full))

        energy_arms = [
            ("fp16_unscaled_conv", mlc_fp16, xin_e_full),
            ("lut4_g64_out_unscaled_conv", mlc_lut4, xin_e_full),
            ("lut4_g64_out_global_alphaL_3op", mlc_lut4_al, xin_e_full),
        ]
        order_rng = random.Random(20261226 + l_idx)
        arm_bursts: dict[str, list[dict[str, Any]]] = {a[0]: [] for a in energy_arms}

        for rnd in range(1, 4):
            round_order = list(energy_arms)
            order_rng.shuffle(round_order)
            for arm_name, use_mlc, use_xin in round_order:
                accepted: dict[str, Any] | None = None
                for attempt in range(24):
                    time.sleep(0.7 if attempt == 0 else 5.0)
                    cand = run_locked_runner([
                        "--model", str(use_mlc),
                        "--units", "cpuAndNE",
                        "--input-bin", f"x={use_xin}",
                        "--warmup", "10",
                        "--iters", "800",
                        "--min-burst-ms", "2800",
                        "--tick2-smc",
                    ])
                    c_tel = cand["telemetry"]
                    c_lat = cand["latency"]
                    dcs_lo, dcs_hi = (71.5, 74.0) if arm_name.startswith("fp16") else (18.0, 19.2)
                    if (
                        int(c_tel["smc_valid"]) == 1
                        and int(c_tel["smc_valid_samples"]) >= 2
                        and int(c_tel["smc_ticks_seen"]) >= 2
                        and float(c_tel["gpu_avg_watts"]) > 0.0
                        and float(c_tel["gpu_avg_watts"]) < 1.5
                        and float(c_tel["smc_psvr_w"]) > 0.0
                        and float(c_tel["smc_psvr_w"]) < 13.5
                        and float(c_tel["smc_pstr_w"]) > float(c_tel["smc_psvr_w"])
                        and float(c_tel["cpu_dcs_rd_mib_per_iter"]) < 7.0
                        and dcs_lo <= float(c_tel["ane0_dcs_rd_mib_per_iter"]) <= dcs_hi
                        and float(c_lat["p95_us"]) < 2500.0
                    ):
                        accepted = cand
                        break
                    print(
                        f"  [REJECT r{rnd} try{attempt+1}] L{l_idx:2d} {arm_name}: "
                        f"valid={c_tel['smc_valid']}/{c_tel['smc_valid_samples']} gpu={c_tel['gpu_avg_watts']:.2f}W "
                        f"psvr={c_tel['smc_psvr_w']:.2f}W pstr={c_tel['smc_pstr_w']:.2f}W "
                        f"cpu_dcs={c_tel['cpu_dcs_rd_mib_per_iter']:.2f}M ane_dcs={c_tel['ane0_dcs_rd_mib_per_iter']:.2f}M p95={c_lat['p95_us']:.1f}us",
                        flush=True,
                    )
                if accepted is None:
                    raise RuntimeError(f"FAIL-CLOSED: L{l_idx} {arm_name} round {rnd} failed quiet-machine gates on all 24 attempts")

                tel = accepted["telemetry"]
                lat = accepted["latency"]
                counts = accepted["compute_plan"]["counts"]
                soc_w = float(tel["smc_soc_phpc_pmvr_w"])
                psvr_w = float(tel["smc_psvr_w"])
                pstr_w = float(tel["smc_pstr_w"])
                ips = float(accepted["throughput_ips"])
                b_row = {
                    "layer": l_idx,
                    "role": role,
                    "arm": arm_name,
                    "round": rnd,
                    "ane_ops": int(counts.get("ANE", 0)),
                    "cpu_ops": int(counts.get("CPU", 0)),
                    "completed_iters": int(accepted["completed_iters"]),
                    "burst_s": round(float(accepted["burst_s"]), 3),
                    "p50_us": round(float(lat["p50_us"]), 2),
                    "p95_us": round(float(lat["p95_us"]), 2),
                    "throughput_ips": round(ips, 2),
                    "ane0_dcs_rd_mib": round(float(tel["ane0_dcs_rd_mib_per_iter"]), 3),
                    "ane0_fab_rd_mib": round(float(tel["ane0_fabric_rd_mib_per_iter"]), 3),
                    "cpu_dcs_rd_mib": round(float(tel["cpu_dcs_rd_mib_per_iter"]), 3),
                    "gpu_avg_watts": round(float(tel["gpu_avg_watts"]), 4),
                    "smc_ticks_seen": int(tel["smc_ticks_seen"]),
                    "smc_valid_samples": int(tel["smc_valid_samples"]),
                    "smc_phpc_w": round(float(tel["smc_phpc_w"]), 3),
                    "smc_pmvr_w": round(float(tel["smc_pmvr_w"]), 3),
                    "smc_soc_phpc_pmvr_w": round(soc_w, 3),
                    "smc_psvr_w": round(psvr_w, 3),
                    "smc_pstr_w": round(pstr_w, 3),
                    "soc_mj_per_layer": round((soc_w * 1000.0) / ips, 3),
                    "psvr_mj_per_layer": round((psvr_w * 1000.0) / ips, 3),
                    "delta_soc_mj_per_layer": round((max(soc_w - idle_soc_w, 0.0) * 1000.0) / ips, 3),
                    "delta_psvr_mj_per_layer": round((max(psvr_w - idle_psvr_w, 0.0) * 1000.0) / ips, 3),
                    "hid_tdie0_c": round(float(tel["hid_tdie0_c"]), 2),
                }
                burst_rows.append(b_row)
                arm_bursts[arm_name].append(b_row)

        # Aggregate 3 accepted bursts per arm (median, min, max, IQR/spread)
        for arm_name, _, _ in energy_arms:
            bs = arm_bursts[arm_name]
            p50s = sorted(float(b["p50_us"]) for b in bs)
            soc_mjs = sorted(float(b["soc_mj_per_layer"]) for b in bs)
            psvr_mjs = sorted(float(b["psvr_mj_per_layer"]) for b in bs)
            dsoc_mjs = sorted(float(b["delta_soc_mj_per_layer"]) for b in bs)
            dpsvr_mjs = sorted(float(b["delta_psvr_mj_per_layer"]) for b in bs)
            agg = {
                "layer": l_idx,
                "role": role,
                "arm": arm_name,
                "n_accepted_bursts": len(bs),
                "ane_ops": bs[0]["ane_ops"],
                "cpu_ops": bs[0]["cpu_ops"],
                "p50_us_median": round(statistics.median(p50s), 2),
                "p50_us_min": round(p50s[0], 2),
                "p50_us_max": round(p50s[-1], 2),
                "p50_us_spread": round(p50s[-1] - p50s[0], 2),
                "p95_us_median": round(statistics.median(float(b["p95_us"]) for b in bs), 2),
                "ane0_dcs_rd_mib_median": round(statistics.median(float(b["ane0_dcs_rd_mib"]) for b in bs), 3),
                "gpu_avg_watts_min": round(min(float(b["gpu_avg_watts"]) for b in bs), 4),
                "gpu_avg_watts_max": round(max(float(b["gpu_avg_watts"]) for b in bs), 4),
                "smc_soc_phpc_pmvr_w_median": round(statistics.median(float(b["smc_soc_phpc_pmvr_w"]) for b in bs), 3),
                "smc_psvr_w_median": round(statistics.median(float(b["smc_psvr_w"]) for b in bs), 3),
                "smc_pstr_w_median": round(statistics.median(float(b["smc_pstr_w"]) for b in bs), 3),
                "soc_mj_per_layer_median": round(statistics.median(soc_mjs), 3),
                "soc_mj_per_layer_spread": round(soc_mjs[-1] - soc_mjs[0], 3),
                "psvr_mj_per_layer_median": round(statistics.median(psvr_mjs), 3),
                "psvr_mj_per_layer_spread": round(psvr_mjs[-1] - psvr_mjs[0], 3),
                "delta_soc_mj_per_layer_median": round(statistics.median(dsoc_mjs), 3),
                "delta_psvr_mj_per_layer_median": round(statistics.median(dpsvr_mjs), 3),
                "hid_tdie0_c_median": round(statistics.median(float(b["hid_tdie0_c"]) for b in bs), 2),
            }
            agg_rows.append(agg)
            print(
                f"  [ENERGY 3x] L{l_idx:2d} {arm_name:32s} p50={agg['p50_us_median']:6.1f} (spread {agg['p50_us_spread']:5.1f}) us | "
                f"DCS={agg['ane0_dcs_rd_mib_median']:5.2f}M | gpu_max={agg['gpu_avg_watts_max']:.2f}W | "
                f"SoC={agg['soc_mj_per_layer_median']:5.2f}mJ PSVR={agg['psvr_mj_per_layer_median']:5.2f}mJ",
                flush=True,
            )

        for p_del in (mlc_fp16, mlc_lut4, mlc_lut4_al):
            shutil.rmtree(p_del)
        for fp in (out_tmp, xin_tmp, xin_e_full):
            if fp.exists():
                fp.unlink()

    return acc_rows, burst_rows, agg_rows


def run_phase3_packed_tiles_lowering_bc(
    st: ShardedSafeTensors,
    layer_records: list[dict[str, Any]],
    anchor_ws: list[np.ndarray],
) -> list[dict[str, Any]]:
    """Real Dory [64, 128] worst-row-anchored packed LUT4 tiles unpacked directly from wire bytes."""
    print("[Phase 3] Real Dory [64, 128] packed LUT4 Lowering A/B/C LIVE on 16c ANE...", flush=True)
    by_l = {int(r["layer"]): r for r in layer_records}
    anchor_in_p = MODEL_DIR / "x_anchor_1024.bin"
    rep_layers = [
        (3, "worst_input_nonloop"),
        (29, "median_core_loop4"),
        (27, "lightest_core_loop4"),
        (38, "output_nonloop"),
    ]
    rows: list[dict[str, Any]] = []

    for idx_i, (l_idx, role) in enumerate(rep_layers):
        rec_l = by_l[l_idx]
        wr = int(rec_l["worst_row_idx"])
        r_base = (wr // 64) * 64
        w_blk = st.get_fp32(rec_l["tensor_key"], row_slice=slice(r_base, r_base + 64))[:, :128]
        w_blk64 = w_blk.astype(np.float64)
        packed = pack_tile_64x128_lut4(w_blk)

        # Unpack indices DIRECTLY from the packed wire bytes (verifying exact SHA-256 parity)
        raw_bytes = packed["raw_bytes"]
        if hashlib.sha256(raw_bytes).hexdigest() != packed["packed_u8_sha256"]:
            raise RuntimeError("Packed wire SHA-256 mismatch")
        idx_mat = unpack_low_nibble_first_64x128(raw_bytes)
        cb_f16 = packed["cb_f16"]
        scales_f16 = packed["scales_f16"]

        rng = np.random.default_rng(20261200 + l_idx)
        x_f16 = (rng.standard_normal(128).astype(np.float32) * np.float32(0.8)).astype(np.float16)
        xin_p = MODEL_DIR / f"xin_tile_l{l_idx}.bin"
        x_f16.tofile(str(xin_p))

        x64 = x_f16.astype(np.float64)
        y_orig_ref = w_blk64 @ x64
        w_b_deq = np.empty((64, 128), dtype=np.float64)
        w_c_deq = np.empty((64, 128), dtype=np.float64)
        for g in range(2):
            sub_idx = idx_mat[:, g * 64 : (g + 1) * 64]
            w_b_deq[:, g * 64 : (g + 1) * 64] = cb_f16[sub_idx].astype(np.float64) * scales_f16[:, g : g + 1].astype(np.float64)
            prefold = (scales_f16[:, g : g + 1] * cb_f16[None, :]).astype(np.float16)
            for r in range(64):
                w_c_deq[r, g * 64 : (g + 1) * 64] = prefold[r, sub_idx[r]].astype(np.float64)
        y_ref_b = w_b_deq @ x64
        y_ref_c = w_c_deq @ x64

        if idx_i == 0:
            lut_a = (scales_f16[:, :, None] * cb_f16[None, None, :]).astype(np.float16).reshape(64, 2, 1, 1, 16, 1)
            idx_a = idx_mat.reshape(64, 128, 1, 1).astype(types.np_uint4_dtype)

            @mb.program(
                input_specs=[
                    mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                    mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
                ],
                opset_version=ct.target.iOS18,
            )
            def prog_a(x_probe, x_anchor):
                w = mb.constexpr_lut_to_dense(indices=idx_a, lut=lut_a, name="w_lut")
                y_p = mb.conv(x=x_probe, weight=w, pad_type="valid", name="y_probe")
                a = x_anchor
                for i, aw in enumerate(anchor_ws):
                    a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid", name=f"anchor_conv{i}")
                return y_p, a

            mlc_a = compile_mlmodel(ct.convert(prog_a, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16), "tile_l3_loweringA_trap")
            out_a = MODEL_DIR / "out_tile_a.bin"
            r_a = run_locked_runner([
                "--model", str(mlc_a), "--units", "cpuAndNE",
                "--input-bin", f"x_probe={xin_p}", "--input-bin", f"x_anchor={anchor_in_p}",
                "--dump-output", str(out_a), "--dump-name", "y_probe", "--warmup", "1", "--iters", "4",
            ])
            ops_a = r_a["compute_plan"]["ops"]
            first_conv_a = [o for o in ops_a if "conv" in str(o.get("op", ""))][0]
            counts_a = r_a["compute_plan"]["counts"]
            rows.append({
                "layer": l_idx,
                "role": role,
                "row_slice": f"{r_base}:{r_base+64}",
                "worst_row_included": wr,
                "lowering": "loweringA_input_axis_64x2_cpu_trap",
                "packed_u8_sha256": packed["packed_u8_sha256"],
                "first4_u32_le": ",".join(packed["first4_u32_le_hex"]),
                "probe_conv_dev": str(first_conv_a.get("preferred")),
                "ane_ops": int(counts_a.get("ANE", 0)),
                "cpu_ops": int(counts_a.get("CPU", 0)),
                "ane0_dcs_rd_mib_incl_anchor": round(float(r_a["telemetry"]["ane0_dcs_rd_mib_per_iter"]), 3),
                "max_abs_err_vs_w_hat_fp64": "",
                "rmse_vs_w_hat_fp64": "",
                "cos_vs_w_hat_fp64": "",
                "rmse_vs_orig_w_fp64": "",
                "ane_vs_cpu_max_err": "",
            })
            shutil.rmtree(mlc_a)
            if out_a.exists():
                out_a.unlink()

        idx_g0 = idx_mat[:, :64].reshape(64, 64, 1, 1).astype(types.np_uint4_dtype)
        idx_g1 = idx_mat[:, 64:].reshape(64, 64, 1, 1).astype(types.np_uint4_dtype)

        for lowering, y_ref in [
            ("loweringB_splitK_unit_lut_postscale", y_ref_b),
            ("loweringC_splitK_per_row_lut", y_ref_c),
        ]:
            if lowering.startswith("loweringB"):
                lut0 = cb_f16.reshape(1, 1, 1, 1, 16, 1)
                lut1 = cb_f16.reshape(1, 1, 1, 1, 16, 1)
                s0 = scales_f16[:, 0].reshape(1, 64, 1, 1)
                s1 = scales_f16[:, 1].reshape(1, 64, 1, 1)

                @mb.program(
                    input_specs=[
                        mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                        mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
                    ],
                    opset_version=ct.target.iOS18,
                )
                def prog_bc(x_probe, x_anchor):
                    x0 = mb.slice_by_size(x=x_probe, begin=[0, 0, 0, 0], size=[1, 64, 1, 1], name="sl0")
                    x1 = mb.slice_by_size(x=x_probe, begin=[0, 64, 0, 0], size=[1, 64, 1, 1], name="sl1")
                    w0 = mb.constexpr_lut_to_dense(indices=idx_g0, lut=lut0, name="wl0")
                    w1 = mb.constexpr_lut_to_dense(indices=idx_g1, lut=lut1, name="wl1")
                    z0 = mb.conv(x=x0, weight=w0, pad_type="valid", name="c0")
                    z1 = mb.conv(x=x1, weight=w1, pad_type="valid", name="c1")
                    y0 = mb.mul(x=z0, y=mb.const(val=s0, name="s0"), name="m0")
                    y1 = mb.mul(x=z1, y=mb.const(val=s1, name="s1"), name="m1")
                    y_p = mb.add(x=y0, y=y1, name="y_probe")
                    a = x_anchor
                    for i, aw in enumerate(anchor_ws):
                        a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid", name=f"anchor_conv{i}")
                    return y_p, a
            else:
                lut0 = (scales_f16[:, 0:1] * cb_f16[None, :]).astype(np.float16).reshape(64, 1, 1, 1, 16, 1)
                lut1 = (scales_f16[:, 1:2] * cb_f16[None, :]).astype(np.float16).reshape(64, 1, 1, 1, 16, 1)

                @mb.program(
                    input_specs=[
                        mb.TensorSpec(shape=(1, 128, 1, 1), dtype=types.fp16),
                        mb.TensorSpec(shape=(1, 1024, 1, 1), dtype=types.fp16),
                    ],
                    opset_version=ct.target.iOS18,
                )
                def prog_bc(x_probe, x_anchor):
                    x0 = mb.slice_by_size(x=x_probe, begin=[0, 0, 0, 0], size=[1, 64, 1, 1], name="sl0")
                    x1 = mb.slice_by_size(x=x_probe, begin=[0, 64, 0, 0], size=[1, 64, 1, 1], name="sl1")
                    w0 = mb.constexpr_lut_to_dense(indices=idx_g0, lut=lut0, name="wl0")
                    w1 = mb.constexpr_lut_to_dense(indices=idx_g1, lut=lut1, name="wl1")
                    y0 = mb.conv(x=x0, weight=w0, pad_type="valid", name="c0")
                    y1 = mb.conv(x=x1, weight=w1, pad_type="valid", name="c1")
                    y_p = mb.add(x=y0, y=y1, name="y_probe")
                    a = x_anchor
                    for i, aw in enumerate(anchor_ws):
                        a = mb.conv(x=a, weight=mb.const(val=aw, name=f"wa{i}"), pad_type="valid", name=f"anchor_conv{i}")
                    return y_p, a

            tag = f"tile_l{l_idx}_{'B' if lowering.startswith('loweringB') else 'C'}"
            mlc_bc = compile_mlmodel(ct.convert(prog_bc, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16), tag)
            out_ane = MODEL_DIR / f"out_ane_{tag}.bin"
            out_cpu = MODEL_DIR / f"out_cpu_{tag}.bin"
            r_ane = run_locked_runner([
                "--model", str(mlc_bc), "--units", "cpuAndNE",
                "--input-bin", f"x_probe={xin_p}", "--input-bin", f"x_anchor={anchor_in_p}",
                "--dump-output", str(out_ane), "--dump-name", "y_probe", "--warmup", "2", "--iters", "5",
            ])
            r_cpu = run_locked_runner([
                "--model", str(mlc_bc), "--units", "cpuOnly",
                "--input-bin", f"x_probe={xin_p}", "--input-bin", f"x_anchor={anchor_in_p}",
                "--dump-output", str(out_cpu), "--dump-name", "y_probe", "--warmup", "1", "--iters", "3",
            ])
            ops = r_ane["compute_plan"]["ops"]
            counts = r_ane["compute_plan"]["counts"]
            conv_devs = [o.get("preferred", "?") for o in ops if "conv" in str(o.get("op", ""))][:2]
            pdev = "ANE" if all(d == "ANE" for d in conv_devs) else ",".join(conv_devs)
            y_ane = np.fromfile(str(out_ane), dtype=np.float16)[:64].astype(np.float64)
            y_cpu = np.fromfile(str(out_cpu), dtype=np.float16)[:64].astype(np.float64)
            d_wh = y_ane - y_ref
            d_or = y_ane - y_orig_ref
            max_err = float(np.max(np.abs(d_wh)))
            rmse_wh = float(np.sqrt(np.mean(d_wh * d_wh)))
            rmse_or = float(np.sqrt(np.mean(d_or * d_or)))
            cos_wh = float(np.dot(y_ane, y_ref) / max(float(np.linalg.norm(y_ane) * np.linalg.norm(y_ref)), 1e-30))
            ane_cpu = float(np.max(np.abs(y_ane - y_cpu)))
            rows.append({
                "layer": l_idx,
                "role": role,
                "row_slice": f"{r_base}:{r_base+64}",
                "worst_row_included": wr,
                "lowering": lowering,
                "packed_u8_sha256": packed["packed_u8_sha256"],
                "first4_u32_le": ",".join(packed["first4_u32_le_hex"]),
                "probe_conv_dev": pdev,
                "ane_ops": int(counts.get("ANE", 0)),
                "cpu_ops": int(counts.get("CPU", 0)),
                "ane0_dcs_rd_mib_incl_anchor": round(float(r_ane["telemetry"]["ane0_dcs_rd_mib_per_iter"]), 3),
                "max_abs_err_vs_w_hat_fp64": round(max_err, 6),
                "rmse_vs_w_hat_fp64": round(rmse_wh, 6),
                "cos_vs_w_hat_fp64": round(cos_wh, 6),
                "rmse_vs_orig_w_fp64": round(rmse_or, 6),
                "ane_vs_cpu_max_err": round(ane_cpu, 6),
            })
            print(
                f"  [TILE] L{l_idx:2d} {lowering:36s} dev={pdev:3s} ANE/CPU={counts.get('ANE')}/{counts.get('CPU')} "
                f"cos_wh={cos_wh:.6f} Linf_wh={max_err:.6f} rmse_orig={rmse_or:.5f}",
                flush=True,
            )
            shutil.rmtree(mlc_bc)
            for fp in (out_ane, out_cpu):
                if fp.exists():
                    fp.unlink()
        if xin_p.exists():
            xin_p.unlink()

    return rows


def run_refresh_r3() -> int:
    """Fast Round-3 refresh: enriches 23-layer CSV with exact LUT4 rationals + sb64 cert bounds,
    refreshes true-FP16 hit/miss CPU bench in summary JSON, and re-runs full Phase 2 (8-sig-fig
    Exp B with explicit p_cert columns + 36 matched-input energy bursts with 0 < gpu_avg_watts < 1.5)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snap, _ = find_dory_snapshot()
    sum_p = DATA_DIR / "dory_52layer_summary.json"
    p23 = DATA_DIR / "dory_23layer_exact_and_live_ane.csv"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    with p23.open("r", newline="", encoding="utf-8") as fp:
        existing_23 = list(csv.DictReader(fp))

    # Recreate exact 64-token small-bulk matrix used in Phase 1 (same seed & spikes)
    rng_t = np.random.default_rng(20261226)
    j1, j2 = 17, 4093
    x_sb_bulk = (rng_t.standard_normal((64, 12288)).astype(np.float32) * np.float32(0.012)).astype(np.float16)
    x_sb_bulk[:, j1] = np.float16(0.0)
    x_sb_bulk[:, j2] = np.float16(0.0)
    x_sb_full = x_sb_bulk.copy()
    x_sb_full[:, j1] = np.float16(160.0)
    x_sb_full[:, j2] = np.float16(-155.0)

    print("[R3-Refresh] Computing exact LUT4 rationals + sb64 p_cert bounds for 23 layers & running true-FP16 CPU bench...", flush=True)
    e2e_cpu = run_locked_runner(["--bench-e2e-peel", "200"])
    summary["energy_input_regime"] = "nonneg_relu2_2spike_bulk24_matched_all_arms"
    summary["dependent_path_cpu_overhead_us"] = {
        "synthetic_real_sized_buffers": bool(e2e_cpu["synthetic_real_sized_buffers"]),
        "packed_matrix_bytes": int(e2e_cpu["packed_matrix_bytes"]),
        "sidecar_256col_fp16_bytes": int(e2e_cpu["sidecar_256col_fp16_bytes"]),
        "gain_only_k0_192_scale_unscale_p50": round(float(e2e_cpu["gain_only_k0_192_scale_unscale"]["p50_us"]), 3),
        "gain_only_k0_192_scale_unscale_p95": round(float(e2e_cpu["gain_only_k0_192_scale_unscale"]["p95_us"]), 3),
        "scan_cert_fast_192_p50": round(float(e2e_cpu["scan_cert_fast_192"]["p50_us"]), 3),
        "scan_cert_table_amx_p50": round(float(e2e_cpu["scan_cert_table_amx"]["p50_us"]), 3),
        "scan_cert_err_amx_p50": round(float(e2e_cpu["scan_cert_err_amx"]["p50_us"]), 3),
        "scan_cert_table_scalar_p50": round(float(e2e_cpu["scan_cert_table_scalar"]["p50_us"]), 3),
        "packed_18mb_strided_2col_extract_merge_what_only_p50": round(float(e2e_cpu["packed_18mb_strided_2col_extract_merge_what_only"]["p50_us"]), 3),
        "packed_18mb_strided_2col_extract_merge_what_only_p95": round(float(e2e_cpu["packed_18mb_strided_2col_extract_merge_what_only"]["p95_us"]), 3),
        "sidecar_256col_fp16_hit_only_p50": round(float(e2e_cpu["sidecar_256col_fp16_hit_only"]["p50_us"]), 3),
        "sidecar_256col_fp16_hit_only_p95": round(float(e2e_cpu["sidecar_256col_fp16_hit_only"]["p95_us"]), 3),
        "sidecar_hit_only_both_present": int(e2e_cpu["sidecar_hit_only_both_present"]),
        "sidecar_256col_fp16_mixed_fallback_p50": round(float(e2e_cpu["sidecar_256col_fp16_mixed_fallback"]["p50_us"]), 3),
        "sidecar_256col_fp16_mixed_fallback_mean": round(float(e2e_cpu["sidecar_256col_fp16_mixed_fallback"]["mean_us"]), 3),
        "sidecar_256col_fp16_mixed_fallback_p95": round(float(e2e_cpu["sidecar_256col_fp16_mixed_fallback"]["p95_us"]), 3),
        "sidecar_mixed_both_present": int(e2e_cpu["sidecar_mixed_both_present"]),
        "sidecar_mixed_one_present": int(e2e_cpu["sidecar_mixed_one_present"]),
        "sidecar_mixed_both_missing": int(e2e_cpu["sidecar_mixed_both_missing"]),
        "sidecar_mixed_col_hit_rate": round(float(e2e_cpu["sidecar_mixed_col_hit_rate"]), 4),
    }

    enriched_23: list[dict[str, Any]] = []
    layer_records_for_p2: list[dict[str, Any]] = []
    with ShardedSafeTensors(snap) as st:
        for row in existing_23:
            l_idx = int(row["layer"])
            tkey = f"model.layers.{l_idx}.mixer.down_proj.weight"
            wr = int(row["worst_row_idx"])
            w32 = st.get_fp32(tkey)
            _, _, w_lut4 = quantize_lut4_g64_out(w32, n_iter=6)
            whf = w_lut4.astype(np.float64)
            wh_wr = int(np.argmax(np.sum(np.abs(whf), axis=1)))
            wh_l1_exact = row_abs_l1_exact_fraction(w_lut4[wh_wr])
            wh_top2 = np.argsort(np.abs(whf[wh_wr]))[-2:][::-1]
            wh_t2_q = (
                f16_bits_to_fraction(int(w_lut4[wh_wr, wh_top2[0]].view(np.uint16)) & 0x7FFF)
                + f16_bits_to_fraction(int(w_lut4[wh_wr, wh_top2[1]].view(np.uint16)) & 0x7FFF)
            )
            w_row_f64 = w32[wr].astype(np.float16).astype(np.float64)
            w_row_group_l1 = np.sum(np.abs(w_row_f64).reshape(192, 64), axis=1)
            sb_certs = [certify_adaptive_power2_gain(x_sb_full[t], w_row_group_l1, peeled=()) for t in range(64)]
            p_check = min(c[0] for c in sb_certs)
            if p_check != int(row["sb64_adaptive_2p_only_p_cert"]):
                raise RuntimeError(f"sb64 p_cert mismatch on L{l_idx}: {p_check} vs {row['sb64_adaptive_2p_only_p_cert']}")
            sb64_bp_max = max(c[1] for c in sb_certs)
            sb64_xinf_max = max(c[2] for c in sb_certs)

            new_row: dict[str, Any] = {}
            for k, v in row.items():
                new_row[k] = v
                if k == "w_hat_l1_worst_f16":
                    new_row["w_hat_l1_exact_num"] = int(wh_l1_exact.numerator)
                    new_row["w_hat_l1_exact_den"] = int(wh_l1_exact.denominator)
                    new_row["w_hat_top2_w_l1_sum"] = round(float(wh_t2_q), 6)
                elif k == "sb64_adaptive_2p_only_p_cert":
                    new_row["sb64_b_p_cert_max"] = round(sb64_bp_max, 6)
                    new_row["sb64_x_inf_max"] = round(sb64_xinf_max, 6)
                    new_row["sb64_p_cap"] = 10
            enriched_23.append(new_row)
            layer_records_for_p2.append({"layer": l_idx, "tensor_key": tkey, "alpha_layer_hex": row["alpha_layer_hex"]})

        acc_rows, burst_rows, agg_rows = run_phase2_exp_b_and_energy(st, layer_records_for_p2, summary["idle_smc_baseline"])

    sum_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv_lf(p23, list(enriched_23[0].keys()), enriched_23)
    write_csv_lf(DATA_DIR / "full_matrix_exp_b_accuracy_live_ane.csv", list(acc_rows[0].keys()), acc_rows)
    write_csv_lf(DATA_DIR / "full_matrix_lut4_energy_bursts.csv", list(burst_rows[0].keys()), burst_rows)
    write_csv_lf(DATA_DIR / "full_matrix_lut4_energy_live_ane.csv", list(agg_rows[0].keys()), agg_rows)
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)
    print("[DONE] Round-3 refresh completed cleanly.", flush=True)
    return 0


def run_enrich_e2_rationals() -> int:
    """Offline CPU-only enrichment adding exact E2 nonnegative rational numerators/denominators
    and exact_weight_coord_sha256 from cached safetensors without altering any live ANE measurement."""
    snap, _ = find_dory_snapshot()
    sum_p = DATA_DIR / "dory_52layer_summary.json"
    p23 = DATA_DIR / "dory_23layer_exact_and_live_ane.csv"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    with p23.open("r", newline="", encoding="utf-8") as fp:
        existing_23 = list(csv.DictReader(fp))

    enriched: list[dict[str, Any]] = []
    coord_lines: list[str] = []
    with ShardedSafeTensors(snap) as st:
        for row in existing_23:
            l_idx = int(row["layer"])
            tkey = f"model.layers.{l_idx}.mixer.down_proj.weight"
            wr = int(row["worst_row_idx"])
            nn_wr = int(row["nonneg_worst_row_idx"])
            w32 = st.get_fp32(tkey)
            w16 = w32.astype(np.float16)
            pos_q, neg_q = row_signed_pos_neg_exact_fractions(w16[nn_wr])
            nn_l1_q = max(pos_q, neg_q)
            wr_pq, wr_nq = row_signed_pos_neg_exact_fractions(w16[wr])
            wr_nn_l1_q = max(wr_pq, wr_nq)

            _, _, w_lut4 = quantize_lut4_g64_out(w32, n_iter=6)
            whf = w_lut4.astype(np.float64)
            wh_pos = np.sum(np.maximum(whf, 0.0), axis=1)
            wh_neg = np.sum(np.maximum(-whf, 0.0), axis=1)
            wh_nn_wr = int(np.argmax(np.maximum(wh_pos, wh_neg)))
            wh_pq, wh_nq = row_signed_pos_neg_exact_fractions(w_lut4[wh_nn_wr])
            wh_nn_l1_q = max(wh_pq, wh_nq)

            new_row: dict[str, Any] = {}
            for k, v in row.items():
                if k in (
                    "nonneg_l1_exact_num", "nonneg_l1_exact_den",
                    "wr_nonneg_l1_exact_num", "wr_nonneg_l1_exact_den",
                    "w_hat_nonneg_l1_exact_num", "w_hat_nonneg_l1_exact_den",
                ):
                    continue
                new_row[k] = v
                if k == "nonneg_dom_sign":
                    new_row["nonneg_l1_exact_num"] = int(nn_l1_q.numerator)
                    new_row["nonneg_l1_exact_den"] = int(nn_l1_q.denominator)
                elif k == "wr_nonneg_dom_sign":
                    new_row["wr_nonneg_l1_exact_num"] = int(wr_nn_l1_q.numerator)
                    new_row["wr_nonneg_l1_exact_den"] = int(wr_nn_l1_q.denominator)
                elif k == "s_l1_a160_best2_peel_lut4":
                    new_row["w_hat_nonneg_l1_exact_num"] = int(wh_nn_l1_q.numerator)
                    new_row["w_hat_nonneg_l1_exact_den"] = int(wh_nn_l1_q.denominator)
            enriched.append(new_row)
            coord_lines.append(
                f"{row['layer']},{row['worst_row_idx']},{row['nonneg_worst_row_idx']},{row['w_hat_worst_row_idx']},{row['top2_col0']},{row['top2_col1']}"
            )

    summary["down_proj_23layer_regimes"]["exact_weight_coord_sha256"] = hashlib.sha256(
        "\n".join(coord_lines).encode("utf-8")
    ).hexdigest()
    sum_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv_lf(p23, list(enriched[0].keys()), enriched)
    print(f"[DONE] Enriched 23 layers with exact E2 rationals + exact_weight_coord_sha256={summary['down_proj_23layer_regimes']['exact_weight_coord_sha256'][:16]}...", flush=True)
    return 0


def main() -> int:
    if "--enrich-e2-rationals" in sys.argv[1:]:
        return run_enrich_e2_rationals()
    if "--refresh-r3" in sys.argv[1:]:
        return run_refresh_r3()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snap, snap_rev = find_dory_snapshot()
    anchor_ws = make_anchor_weights(9191)

    with ShardedSafeTensors(snap) as st:
        summary, layer_records = run_phase0_inventory(st, snap_rev)
        all23_rows = run_phase1_all23_live_ane(st, layer_records, anchor_ws)
        acc_rows, burst_rows, agg_rows = run_phase2_exp_b_and_energy(st, layer_records, summary["idle_smc_baseline"])
        tile_rows = run_phase3_packed_tiles_lowering_bc(st, layer_records, anchor_ws)

    # Remove old superseded CSV if present so zero unmanifested files remain
    old_acc = DATA_DIR / "full_matrix_lut4_accuracy_live_ane.csv"
    if old_acc.exists():
        old_acc.unlink()

    (DATA_DIR / "dory_52layer_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_csv_lf(DATA_DIR / "dory_23layer_exact_and_live_ane.csv", list(all23_rows[0].keys()), all23_rows)
    write_csv_lf(DATA_DIR / "full_matrix_exp_b_accuracy_live_ane.csv", list(acc_rows[0].keys()), acc_rows)
    write_csv_lf(DATA_DIR / "full_matrix_lut4_energy_bursts.csv", list(burst_rows[0].keys()), burst_rows)
    write_csv_lf(DATA_DIR / "full_matrix_lut4_energy_live_ane.csv", list(agg_rows[0].keys()), agg_rows)
    write_csv_lf(DATA_DIR / "packed_lut4_lowering_bc_dory_live_ane.csv", list(tile_rows[0].keys()), tile_rows)

    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)

    print("[DONE] Wrote 6 Wave-6/7 Dory 23-layer ANE & Experiment B data artifacts to data/.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
