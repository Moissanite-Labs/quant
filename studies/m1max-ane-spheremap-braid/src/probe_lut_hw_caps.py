"""Probe M1 Max ANE hardware capabilities for custom constexpr_lut_to_dense topologies & H_64.

Compiles compact Dory-geometry MLP test layers across LUT axes/bitwidths/vector dims
and checks MLComputePlan per-op placement + live V020 ANE0 DCS RD bytes.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import coremltools.optimize.coreml as cto
import numpy as np

from spheremap_quant import sylvester_hadamard

HERE = Path(__file__).resolve().parent
WAVE5_ROOT = HERE.parent
MODEL_DIR = WAVE5_ROOT / "models" / "hw_caps"
ANE_RUNNER = WAVE5_ROOT / "bin" / "ane_runner"
RUN_LOCKED = HERE / "run_locked.sh"


def _idx_dtype(nbits: int) -> Any:
    mapping = {
        1: types.np_uint1_dtype,
        2: types.np_uint2_dtype,
        3: types.np_uint3_dtype,
        4: types.np_uint4_dtype,
        6: types.np_uint6_dtype,
        8: np.uint8,
    }
    return mapping[nbits]


def compile_mlmodel(mlmodel: ct.models.MLModel, name: str) -> tuple[Path, int]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pkg = MODEL_DIR / f"{name}.mlpackage"
    mlc = MODEL_DIR / f"{name}.mlmodelc"
    if pkg.exists():
        shutil.rmtree(pkg)
    if mlc.exists():
        shutil.rmtree(mlc)
    mlmodel.save(str(pkg))
    wbin = pkg / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
    wbin_bytes = wbin.stat().st_size if wbin.is_file() else -1
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg), str(MODEL_DIR)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    shutil.rmtree(pkg)
    return mlc, wbin_bytes


def build_variant(name: str, c_out: int = 12288, c_in: int = 3072, s: int = 1) -> tuple[Path, int]:
    rng = np.random.default_rng(2026)

    if name == "lut4_g64_out":
        idx = rng.integers(0, 16, size=(c_out, c_in, 1, 1), dtype=np.uint8).astype(_idx_dtype(4))
        lut = (rng.standard_normal((c_out // 64, 1, 1, 1, 16, 1)) * 0.03).astype(np.float16)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, c_in, 1, s), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            w = mb.constexpr_lut_to_dense(indices=idx, lut=lut, name="w")
            return mb.conv(x=x, weight=w, pad_type="valid", name="conv0")

    elif name == "lut4_g64_in":
        idx = rng.integers(0, 16, size=(c_out, c_in, 1, 1), dtype=np.uint8).astype(_idx_dtype(4))
        lut = (rng.standard_normal((1, c_in // 64, 1, 1, 16, 1)) * 0.03).astype(np.float16)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, c_in, 1, s), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            w = mb.constexpr_lut_to_dense(indices=idx, lut=lut, name="w")
            return mb.conv(x=x, weight=w, pad_type="valid", name="conv0")

    elif name == "lut4_per_out_ch":
        idx = rng.integers(0, 16, size=(c_out, c_in, 1, 1), dtype=np.uint8).astype(_idx_dtype(4))
        lut = (rng.standard_normal((c_out, 1, 1, 1, 16, 1)) * 0.03).astype(np.float16)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, c_in, 1, s), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            w = mb.constexpr_lut_to_dense(indices=idx, lut=lut, name="w")
            return mb.conv(x=x, weight=w, pad_type="valid", name="conv0")

    elif name == "lut4_per_tensor_spheremap_h64":
        # Full SphereMap fused inference op: x * dc -> H_64 (64x64 conv) -> lut4 conv -> * dr
        idx = rng.integers(0, 16, size=(c_out, c_in, 1, 1), dtype=np.uint8).astype(_idx_dtype(4))
        lut = (rng.standard_normal((1, 1, 1, 1, 16, 1)) * 0.5).astype(np.float16)
        dc = (np.ones((1, c_in, 1, 1), dtype=np.float16) * np.float16(0.95) + rng.uniform(0.0, 0.1, (1, c_in, 1, 1)).astype(np.float16))
        dr = (np.ones((1, c_out, 1, 1), dtype=np.float16) * np.float16(0.03) + rng.uniform(0.0, 0.01, (1, c_out, 1, 1)).astype(np.float16))
        h64 = sylvester_hadamard(64).astype(np.float16).reshape(64, 64, 1, 1)
        n_blk = c_in // 64

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, c_in, 1, s), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            xs = mb.mul(x=x, y=mb.const(val=dc, name="dc"), name="mul_dc")
            # Put blocks along W (spatial width) for 64B stride friendliness!
            # (1, n_blk, 64, s) -> transpose -> (1, 64, 1, n_blk * s)
            xr = mb.reshape(x=xs, shape=[1, n_blk, 64, s], name="r1")
            xt = mb.transpose(x=xr, perm=[0, 2, 1, 3], name="t1")
            xf = mb.reshape(x=xt, shape=[1, 64, 1, n_blk * s], name="r2")
            xh = mb.conv(x=xf, weight=mb.const(val=h64, name="h64"), pad_type="valid", name="conv_h64")
            xh2 = mb.reshape(x=xh, shape=[1, 64, n_blk, s], name="r3")
            xh3 = mb.transpose(x=xh2, perm=[0, 2, 1, 3], name="t2")
            x_had = mb.reshape(x=xh3, shape=[1, c_in, 1, s], name="r4")
            w = mb.constexpr_lut_to_dense(indices=idx, lut=lut, name="w")
            z = mb.conv(x=x_had, weight=w, pad_type="valid", name="conv0")
            return mb.mul(x=z, y=mb.const(val=dr, name="dr"), name="mul_dr")

    elif name == "lut3_g64_out":
        idx = rng.integers(0, 8, size=(c_out, c_in, 1, 1), dtype=np.uint8).astype(_idx_dtype(3))
        lut = (rng.standard_normal((c_out // 64, 1, 1, 1, 8, 1)) * 0.03).astype(np.float16)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, c_in, 1, s), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            w = mb.constexpr_lut_to_dense(indices=idx, lut=lut, name="w")
            return mb.conv(x=x, weight=w, pad_type="valid", name="conv0")

    elif name == "lut2_g64_out":
        idx = rng.integers(0, 4, size=(c_out, c_in, 1, 1), dtype=np.uint8).astype(_idx_dtype(2))
        lut = (rng.standard_normal((c_out // 64, 1, 1, 1, 4, 1)) * 0.03).astype(np.float16)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, c_in, 1, s), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            w = mb.constexpr_lut_to_dense(indices=idx, lut=lut, name="w")
            return mb.conv(x=x, weight=w, pad_type="valid", name="conv0")

    elif name == "lut8_vec4_in":
        # 256 centroids in R^4 = 8 bits / 4 weights = 2.0 bpw vector quantization (EQ(S^3)-style)!
        idx = rng.integers(0, 256, size=(c_out, c_in // 4, 1, 1), dtype=np.uint8)
        lut = (rng.standard_normal((1, 1, 1, 1, 256, 4)) * 0.03).astype(np.float16)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, c_in, 1, s), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            w = mb.constexpr_lut_to_dense(indices=idx, lut=lut, vector_axis=np.int32(1), name="w")
            return mb.conv(x=x, weight=w, pad_type="valid", name="conv0")

    elif name == "int4_blk64_control":
        w_fp16 = (rng.standard_normal((c_out, c_in, 1, 1)) * 0.03).astype(np.float16)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, c_in, 1, s), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            return mb.conv(x=x, weight=mb.const(val=w_fp16, name="w0"), pad_type="valid", name="conv0")

        base = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
        cfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(
                mode="linear_symmetric", dtype="int4", granularity="per_block", block_size=64
            )
        )
        mlm = cto.linear_quantize_weights(base, cfg)
        return compile_mlmodel(mlm, name)

    else:
        raise ValueError(f"Unknown probe variant: {name}")

    mlm = ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )
    return compile_mlmodel(mlm, name)


def main() -> int:
    variants = [
        "lut4_g64_out",
        "lut4_g64_in",
        "lut4_per_out_ch",
        "lut4_per_tensor_spheremap_h64",
        "lut3_g64_out",
        "lut2_g64_out",
        "lut8_vec4_in",
        "int4_blk64_control",
    ]
    built: list[tuple[str, Path, int]] = []
    for v in variants:
        try:
            mlc, wbin = build_variant(v)
            built.append((v, mlc, wbin))
            print(f"[BUILT] {v:30s} wbin={wbin / 1048576.0:6.2f} MiB", flush=True)
        except Exception as exc:
            print(f"[BUILD_FAIL] {v}: {exc}", flush=True)

    # Probe MLComputePlan + live ANE0 DCS RD under .bench_lock (fast 20 iters each)
    results = []
    for v, mlc, wbin in built:
        cmd = [
            str(RUN_LOCKED),
            str(ANE_RUNNER),
            "--model", str(mlc),
            "--units", "cpuAndNE",
            "--plan",
            "--telemetry",
            "--warmup", "5",
            "--iters", "25",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0:
            print(f"[RUN_FAIL] {v}: rc={proc.returncode} err={proc.stderr[:200]}", flush=True)
            continue
        rec = json.loads(proc.stdout)
        plan = rec.get("compute_plan", {})
        counts = plan.get("counts", {})
        amc = rec.get("ioreport", {}).get("amc", {})
        n_it = max(int(rec.get("completed_iters", 25)), 1)

        def mib(*keys: str) -> float:
            return round(sum(float(amc.get(k, 0)) for k in keys) / n_it / 1048576.0, 3)

        p50_us = float(rec.get("latency", {}).get("p50_us", -1.0))
        ane_dcs = mib("ANE0 DCS RD")
        row = {
            "variant": v,
            "counts": counts,
            "p50_us": round(p50_us, 1),
            "ane0_rd_mib": mib("ANE0 RD"),
            "ane0_dcs_rd_mib": ane_dcs,
            "ane0_wr_mib": mib("ANE0 WR"),
            "cpu_dcs_rd_mib": mib("PCPU0 DCS RD", "PCPU1 DCS RD"),
        }
        results.append(row)
        print(
            f"[CAPS] {v:30s} | wbin={wbin/1048576:5.2f} MiB | plan={counts} | "
            f"p50={p50_us:7.1f} us | ANE0_DCS_RD={ane_dcs:6.2f} MiB/it",
            flush=True,
        )

    out_path = WAVE5_ROOT / "data" / "hw_caps_lut_topologies.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
