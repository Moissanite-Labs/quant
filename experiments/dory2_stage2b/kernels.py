"""Specialize the local sm86 backend for per_loop verification only.

The normal fast batch kernels change reduction order. Use M1's accumulation
tree for each row, share the quantized weight load, give sparse lists their
own row, and place each earlier speculative KV in its M1 softmax split.
"""
# Stable prefix scan in ascending K order. The old cross-warp atomicAdd assigned
# a scheduling-dependent summation order even when M=1 was unchanged.
STABLE = r"""
    if (blockIdx.x) return;
    __shared__ int counts[8];
    int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    int base=0;
    for (int tile=0; tile<K; tile+=256) {
        int k=tile+tid;
        float vals[BM];
        bool live=false;
        #pragma unroll
        for (int m=0;m<BM;m++){
            float u=(m<M && k<K)?to_f32<T>(up_out[m*K+k]):0.f;
            vals[m]=apply_relu2?(u>0?u*u:0.f):u;
            live |= vals[m]!=0;
        }
        unsigned mask=__ballot_sync(0xffffffffu, live);
        if (lane==0) counts[warp]=__popc(mask);
        __syncthreads();
        int dst=base+__popc(mask&((1u<<lane)-1u));
        #pragma unroll
        for(int w=0;w<8;w++) {
            if(w<warp) dst+=counts[w];
            base+=counts[w];
        }
        if(live){
            active_idx[dst]=k;
            #pragma unroll
            for(int m=0;m<BM;m++) if(m<M) active_vals[dst*BM+m]=vals[m];
        }
        __syncthreads();
    }
    if(!tid) *d_nnz=base;
"""


def stabilize(source):
    start = source.index(') {',source.index('__global__ void relu2_compact_kernel'))+3
    end = source.index('\n}',start)
    return (source[:start]+STABLE+source[end:]).replace(
        'const int k_blocks = (K + 255) / 256;', 'const int k_blocks = 1;')


def dense(src, bits):
    name = f'w{bits}a16_gemv_m1_kernel'
    a = src.index('__global__ void '+name)
    b = src.index('\n}', a)+2
    kernel = src[a:b]
    template = 'template<typename T, int B>\n'
    kernel = kernel.replace(name, f'batched{bits}').replace('using V2', 'constexpr bool ASYM=false; using V2' if bits==4 else 'using V2')
    kernel = kernel.replace('float acc = 0.0f;', 'float acc[B] = {};')
    start = kernel.index('const uint4* x_u4')
    stop = kernel.index('\n        }', start)
    body = kernel[start:stop].replace('X + k_col','X + m*K + k_col').replace('acc','acc[m]').replace('acc[m]um_', 'accum_')
    kernel = kernel[:start]+'\n#pragma unroll\nfor(int m=0;m<B;++m){\n'+body+'\n}'+kernel[stop:]
    start = kernel.index('#pragma unroll\n    for (int off')
    kernel = kernel[:start]+'''
    #pragma unroll
    for(int m=0;m<B;++m) {
        #pragma unroll
        for(int off=16;off>0;off>>=1)
            acc[m] += __shfl_down_sync(0xffffffffu,acc[m],off);
        if(lane==0) Y[m*N+row]=from_f32<T>(acc[m]);
    }
}'''
    src = src[:b]+'\n'+template+kernel+src[b:]
    pos = src.index('if (M == 1 && !force_wmma)', src.index('if (M == 1 && !force_wmma)')+1 if bits==8 else 0)
    args = 'X,qweight,scales,'+('nullptr,' if bits==4 else '')+'Y,N,K'
    branches = []
    for m in (3,4,5):
        branches.append(f'if(M=={m}) batched{bits}<T,{m}><<<(N+3)/4,128,0,stream>>>({args});')
    cond = ' && !asym' if bits==4 else ''
    code = '''
    if (M>=3 && M<=5 && !force_wmma'''+cond+''') {
        if (N<=512 && K>=1024) {
            w'''+str(bits)+'''a16_gemv_m1_smallN_kernel<T'''+(', false' if bits==4 else '')+'''><<<dim3(N,M),128,0,stream>>>('''+args+''');
        } else {
            '''+'\n'.join(branches)+'''
        }
        return cudaGetLastError();
    }
    '''
    src = src[:pos]+code+src[pos:]
    pos = src.index('using V2',src.index(f'__global__ void w{bits}a16_gemv_m1_smallN_kernel'))
    return src[:pos]+'X += blockIdx.y*K; Y += blockIdx.y*N;\n    '+src[pos:]


def specialize(src):
    src = dense(dense(stabilize(src),4),8)
    for name, setup in [
        ('relu2_compact_kernel','up_out+=blockIdx.y*K;'),
        ('w4a16_sparse_down_proj_kernel','Y+=blockIdx.y*N;'),
        ('w8a16_sparse_down_proj_kernel','Y+=blockIdx.y*N;')]:
        pos = src.index(') {',src.index('__global__ void '+name))+3
        src = src[:pos]+'''
    active_idx += blockIdx.y*12288;
    active_vals += blockIdx.y*12288;
    d_nnz += blockIdx.y;
    '''+setup+src[pos:]
    pos = src.index('if (M == 1) {',src.index('const int k_blocks = 1;'))
    end = src.index('} else if (M <= 2)',pos)
    launch = src[pos:end].replace('M == 1','M <= 8')
    for grid in ('k_blocks','(N + 31) / 32','(N + 63) / 64'):
        launch = launch.replace('<<<'+grid+',','<<<dim3('+grid+',M),')
    src = src[:pos]+launch+src[src.index('} else {\n        return cudaErrorInvalidValue;',end):]
    # The current block writes unused cache positions before the read.
    # Causality follows from split_end <= past + m. Rollback only moves the cursor.
    for dtype in ('__half','__nv_bfloat16'):
        a = src.index('        nope_gqa_split_stage1_kernel<'+dtype+'>')
        b = src.index('        if (commit_kv)',a)
        c = src.index('\n        }',b)+10
        src = src[:a]+src[b:c]+'\n'+src[a:b]+src[c:]
    src = src.replace('const int past_len = d_past_len[0];','const int past_len = d_past_len[0] + m;')
    src = src.replace('for (int j = 0; j <= m; ++j)', 'for (int j = m; j <= m; ++j)')
    if 'batched4<T,5>' not in src or src.count('d_past_len[0] + m;')!=2:
        raise RuntimeError('unexpected local kernel revision')
    return src
