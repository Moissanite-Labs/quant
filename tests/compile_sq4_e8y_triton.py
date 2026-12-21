# SPDX-License-Identifier: Apache-2.0
"""Compile SQ4_E8Y tiles offline, or exercise them under TRITON_INTERPRET=1."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from siliquant import sq4_e8y_triton as kernels


def disassemble(binary, instruction):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "kernel.cubin"
        path.write_bytes(binary)
        result = subprocess.run(
            ["cuobjdump", "--dump-resource-usage", "--dump-sass", str(path)],
            text=True,
            capture_output=True,
            check=True,
        )
    sass = result.stdout
    if instruction and instruction not in sass:
        raise RuntimeError(f"Missing {instruction} in SASS")
    resources = re.search(r"REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", sass)
    if not resources or resources.groups()[1:] != ("0", "0"):
        raise RuntimeError(f"Check stack and local memory usage: {sass[:400]}")
    return f" registers={resources[1]} stack=0 local=0 {instruction}"


def compile_cuda(sm, sass):
    def check(fn, args, constants, warps, stages, ptx_op="", sass_op=""):
        signature = dict(zip(fn.arg_names, args))
        signature.update(dict.fromkeys(constants, "constexpr"))
        attrs = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(args) if ty.startswith("*")}
        src = ASTSource(fn, signature=signature, constexprs=constants, attrs=attrs)
        program = triton.compile(
            src,
            target=GPUTarget("cuda", sm, 32),
            options={"num_warps": warps, "num_stages": stages},
        )
        binary, ptx = program.asm["cubin"], program.asm["ptx"]
        if not binary or ptx_op not in ptx:
            raise RuntimeError(f"Check sm{sm} binary for {fn.__name__}, expected {ptx_op}")
        # Only the packed load carries a row predicate. Vector reads of
        # the transformed activations would otherwise hide a regression.
        if fn is kernels._decode.fn and not re.search(r"@%p\d+\s+ld\.global\.v4\.b32", ptx):
            raise RuntimeError("Missing 128-bit payload load")
        if stages > 1 and "cp.async." not in ptx:
            raise RuntimeError("Missing asynchronous prefill loads")
        details = disassemble(binary, sass_op) if sass else ""
        print(
            f"sm{sm} {fn.__name__} {args[0]} {constants} stages={stages} "
            f"shared={program.metadata.shared} {ptx_op}{details}",
            flush=True,
        )

    for dtype in ("*fp32", "*fp16", "*bf16"):
        for decode in (True, False):
            check(
                kernels._transform,
                [dtype, "*fp32", "*fp32" if decode or dtype == "*fp16" else dtype],
                {"K": 4096, "BLOCK": 256, "DECODE": decode},
                1,
                1,
            )
    for config in kernels._decode.configs:
        for b in (1, 4, 8):
            check(
                kernels._decode.fn,
                ["*fp32", "*i32", "*fp32"],
                dict(B=b, M=4096, K=12288, SM=sm, **config.kwargs),
                config.num_warps,
                config.num_stages,
                "ld.global.v4.b32",
                "LDG.E.128",
            )
    for precision in ("fp32", "bf16", "fp16"):
        constants = {
            "M": 2560,
            "K": 10240,
            "SM": sm,
            "BUCKET": 64,
            "PRECISION": precision,
            "SPLITS": 1 if precision == "fp32" else 4,
        }
        for config in kernels._prefill_tiles(kernels._prefill.configs, constants):
            if precision == "fp32":
                ops = ("", "")
            elif sm == 90:
                ops = ("wgmma.mma_async", "HGMMA.")
            else:
                ops = ("mma.sync", "HMMA.")
            check(
                kernels._prefill.fn,
                ["*bf16" if precision == "bf16" else "*fp32", "*i32", "*fp32", "i32"],
                dict(**constants, **config.kwargs),
                config.num_warps,
                config.num_stages,
                *ops,
            )


def interpret():
    import torch
    from test_sq4_e8y_cuda import rotated_weights

    from harness.bench_sq4_e8y import fp32_errors, synthetic
    from siliquant.siliquant_e8y_runtime import transform_activations, unpack_sq4_e8y

    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(271828)
    m, k, b = 19, 2304, 17
    packed, inv = synthetic(m, k, seed=271828)
    inv = inv.float()
    packed[0, 0, :4] = 0
    packed[1, 0, 4:12] = 0
    packed[2, 0, 15] = 128
    packed[3, 0, 4:12] = 255
    weight, errors = unpack_sq4_e8y(packed, inv, torch.float32)
    if errors:
        raise RuntimeError("Bad synthetic parity")
    words = packed.view(torch.int32)
    x = torch.randn((b, k), generator=g)
    expected = torch.nn.functional.linear(x, weight)
    xt = torch.empty_like(x)
    kernels._transform[(b * k // 256,)](x, inv, xt, k, 256, True)
    rotated = transform_activations(x, inv)
    torch.testing.assert_close(
        xt, rotated.view(-1, 32, 8).transpose(1, 2).reshape_as(x), atol=0, rtol=0
    )
    stats = []
    for config in kernels._decode.configs:
        for batch in (1, 2, 3, 4, 7, 8):
            splits = config.kwargs["SPLITS"]
            out = torch.full((splits, batch, m), torch.nan)
            grid = (triton.cdiv(m, config.kwargs["ROWS"]), splits)
            kernels._decode.fn[grid](xt, words, out, batch, m, k, 90, **config.kwargs)
            torch.testing.assert_close(out.sum(0), expected[:batch], atol=1e-5, rtol=0)
            stats.append(fp32_errors(out.sum(0), expected[:batch]))

    kernels._transform[(b * k // 256,)](x, inv, xt, k, 256, False)
    torch.testing.assert_close(xt, rotated, atol=0, rtol=0)
    # An identity tile isolates every nibble and both rounding points.
    eye = torch.eye(256)
    one = packed[:, :1].contiguous()
    exact = torch.empty((256, m))
    kernels._prefill.fn[(triton.cdiv(m, 16), 16, 1)](
        eye, one.view(torch.int32), exact, 256, m, 256, 90, 64, 1, "fp32", 16, 16, 128
    )
    torch.testing.assert_close(exact, rotated_weights(one).T, atol=0, rtol=0)
    rounded = xt.half().float() @ rotated_weights(packed).half().float().T
    # Triton's interpreter treats BF16 as uint16 in dot. The CUDA test
    # exercises BF16 directly. Here check FP16 and the FP32 oracle path.
    for config in kernels._prefill.configs:
        ieee = config.kwargs["ROWS"] == 16
        splits = 1 if ieee else 4
        out = torch.full((splits, b, m), torch.nan)
        grid = (
            triton.cdiv(m, config.kwargs["ROWS"]),
            triton.cdiv(b, config.kwargs["BATCH"]),
            splits,
        )
        kernels._prefill.fn[grid](
            xt, words, out, b, m, k, 90, 32, splits, "fp32" if ieee else "fp16", **config.kwargs
        )
        ref = expected if ieee else rounded
        torch.testing.assert_close(out.sum(0), ref, atol=1e-5, rtol=0)
        if ieee:
            stats.append(fp32_errors(out.sum(0), ref))
    # Unscaled FP16 would evaluate inf * 0 for both rows.
    edge = torch.zeros((2, 1, 144), dtype=torch.uint8)
    edge[1, 0, 4:12] = 1
    high = torch.full((16, 256), 32768.0, dtype=torch.float16)
    inv = torch.ones(256)
    xt = torch.empty_like(high, dtype=torch.float32)
    kernels._transform[(16,)](high, inv, xt, 256, 256, False)
    result = torch.empty((16, 2))
    kernels._prefill.fn[(1, 1, 1)](
        xt, edge.view(torch.int32), result, 16, 2, 256, 90, 16, 1, "fp16", 64, 16, 64
    )
    torch.testing.assert_close(result, xt @ rotated_weights(edge).T, atol=0, rtol=1e-3)
    print("Triton interpreter FP32", {key: max(r[key] for r in stats) for key in stats[0]})
    print("FP16 rounded operands", fp32_errors(out.sum(0), rounded))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sass", action="store_true", help="Check instructions and registers with cuobjdump"
    )
    if os.environ.get("TRITON_INTERPRET") == "1":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        interpret()
    else:
        args = parser.parse_args()
        for arch in (80, 86, 89, 90):
            compile_cuda(arch, args.sass)
