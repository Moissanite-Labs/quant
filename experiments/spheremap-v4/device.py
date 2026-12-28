"""Post-pause packed GEMV. No device library is imported at module scope."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from export_sm4 import decode
import sphere as sm

# Shared lane arithmetic for NVRTC, MLX Metal and the ordinary C++17 CPU test.
# Each lane reads two consecutive codes. At most two bytes are touched.
LANE = r"""
    float acc = 0.0f;
    for (int j=0; j<ng; ++j) {
        int g=row*ng+j;
        int m=head[g], b=base;
        int off=g*8*base;
        if (mix) {
            int delta=(m>>15)-int(head[g^1]>>15);
            b+=delta;
            if (g&1) off-=8*delta;
        }
        int f=9-mix;
        int mode=(m>>(5+f))&3;
        int e=(m>>f)&31;
        int mant=(m&((1<<f)-1))+(e ? (1<<f) : 0);
        float scale=ldexp(float(mant),(e ? e : 1)-15-f);
        int bit=2*b*lane;
        int addr=off+(bit>>3);
        int pair=int(raw[addr]);
        if ((bit&7)+2*b>8) pair|=int(raw[addr+1])<<8;
        pair=(pair>>(bit&7))&((1<<(2*b))-1);
        float a, c;
        if (mode&2) {
            int ix=(b-2)*512+2*pair;
            a=polar[ix];
            c=polar[ix+1];
        } else {
            a=scalar[(b-2)*32+(pair&((1<<b)-1))];
            c=scalar[(b-2)*32+(pair>>b)];
        }
        int h=64*j+lane*2;
        float xl=(mode&1) ? rot[h] : vec[h];
        float xr=(mode&1) ? rot[h+1] : vec[h+1];
        acc+=scale*(a*xl+c*xr);
    }
"""
PARAMS = """const unsigned short* head, const unsigned char* raw,
 const float* scalar, const float* polar, const float* vec, const float* rot,
 int ng, int base, int mix, float* out"""
CPU = '#include <cmath>\nusing std::ldexp;\nextern "C" void run(int rows,'+PARAMS+') {\n'+"""
    for (int row=0; row<rows; ++row) {
        out[row]=0;
        for (int lane=0; lane<32; ++lane) {
"""+LANE+"""
            out[row]+=acc;
        }
    }
}
"""
CUDA = 'extern "C" __global__ void sm4('+PARAMS+') {\n'+"""
    int row=blockIdx.x, lane=threadIdx.x;
"""+LANE+"""
    for (int step=16; step>0; step>>=1)
        acc+=__shfl_down_sync(0xffffffffu,acc,step);
    if (!lane) out[row]=acc;
}
"""
METAL = """
    int tid=int(thread_position_in_grid.x);
    int row=tid>>5, lane=tid&31;
    int ng=params[0], base=params[1], mix=params[2];
"""+LANE+"""
    float total=metal::simd_sum(acc);
    if (!lane) out[row]=total;
"""


def tables():
    scalar = np.zeros((4, 32), np.float32)
    polar = np.zeros((3, 512), np.float32)
    for b in range(2, 6):
        scalar[b-2, :1 << b] = sm.levels(b)
        if b <= 4:
            polar[b-2, :2 << (2*b)] = sm.panels(b).ravel()
    return scalar.ravel(), polar.ravel()


def backend(name, p, x, dense):
    # These imports and hardware calls are unreachable from CPU verification.
    n, k = p.shape
    params = np.array([k//64, p.bits, p.mixed], dtype=np.int32)
    host = [p.meta.ravel(), p.data.ravel(), *tables(), x,
            sm.signs(k, p.seed).astype('f'), sm.H.astype('f'), dense]
    if name == 'cuda':
        import cupy as xp
        kernel = xp.RawKernel(CUDA, 'sm4', options=('--std=c++17',))
        head, raw, scalar, polar, vec, signs, h, w = map(xp.asarray, host)

        def packed():
            rot = ((vec.reshape(-1, 64)*signs) @ h).reshape(-1)
            y = xp.empty(n, dtype=xp.float32)
            kernel((n,), (32,), (head, raw, scalar, polar, vec, rot, *params, y))
            return y

        def sync(_):
            xp.cuda.get_current_stream().synchronize()

        get = xp.asnumpy
        hardware = str(xp.cuda.runtime.getDeviceProperties(0)['name'])
    else:
        import mlx.core as xp
        xp.set_default_device(xp.gpu)
        kernel = xp.fast.metal_kernel(
            name='sm4', input_names=['head', 'raw', 'scalar', 'polar', 'vec', 'rot', 'params'],
            output_names=['out'], source=METAL)
        head, raw, scalar, polar, vec, signs, h, w = map(xp.array, host)
        shape = xp.array(params)

        def packed():
            rot = ((vec.reshape(-1, 64)*signs) @ h).reshape(-1)
            return kernel(inputs=[head, raw, scalar, polar, vec, rot, shape],
                          grid=(n*32, 1, 1), threadgroup=(32, 1, 1),
                          output_shapes=[(n,)], output_dtypes=[xp.float32])[0]

        def sync(y):
            xp.eval(y)
            xp.synchronize()

        get = np.asarray
        hardware = str(xp.device_info())
    return {'packed': packed, 'dense': lambda: w @ vec}, sync, get, hardware


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('file', type=Path)
    parser.add_argument('--backend', choices=['cuda', 'metal'], required=True)
    parser.add_argument('--iterations', type=int, default=96)
    args = parser.parse_args()
    if os.getenv('SM4_POST_PAUSE') != '1':
        parser.error('device calls disabled until SM4_POST_PAUSE=1')
    sm.require(args.iterations > 0, 'iterations')
    p = decode(args.file.read_bytes())
    n, k = p.shape
    sm.require(n*k < 2**31, 'device reference uses signed 32-bit offsets')
    x = np.random.default_rng(917).normal(size=k).astype('f')
    w = sm.dequantize(p)
    ref = w @ x
    arms, sync, get, hardware = backend(args.backend, p, x, w.astype('f'))
    report = dict(device=hardware, backend=args.backend, shape=p.shape, bpw=p.bpw,
                  mixed=p.mixed, iterations=args.iterations, seed=p.seed)
    for tag, call in arms.items():
        for _ in range(8):
            y = call()
            sync(y)
        e = np.linalg.norm(get(y)-ref)/max(1.e-12, np.linalg.norm(ref))
        sm.require(e < 5.e-5, f'{tag} relative L2 {e}')
        report[tag] = dict(relative_l2=float(e), us=[])
    for cycle in range(7):
        for tag in list(arms)[::(-1 if cycle % 2 else 1)]:
            start = perf_counter_ns()
            for _ in range(args.iterations):
                sync(arms[tag]())
            report[tag]['us'].append((perf_counter_ns()-start)/(1000*args.iterations))
    for tag in arms:
        report[tag]['median_us'] = float(np.median(report[tag]['us']))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
