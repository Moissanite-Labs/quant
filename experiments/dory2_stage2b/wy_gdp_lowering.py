"""Dory uses S[dk,dv], K[dk,3], V[dv,3]. The projector acts on the LEFT.

For decayed state A = alpha*S and G = K'K, stack the three innovation
rows E_j = b_j (v_j' - k_j' A - sum_{i<j} G_ji E_i). Thus
T=(I+diag(b)*tril(G,-1))^-1 diag(b), S_new=A+K T (V'-K'A).
The right-acting form is the transpose of this entire identity.
"""
import torch


def triangle(k, beta):
    a, b, c = beta.unbind(-1)
    gram = k.mT @ k
    x, y, z = gram[..., 1, 0], gram[..., 2, 0], gram[..., 2, 1]
    zero = torch.zeros_like(a)
    return torch.stack((a, zero, zero, -a*b*x, b, zero,
                        a*c*(b*x*z-y), -b*c*z, c), -1).unflatten(-1, (3, 3))


def wy(state, k, v, beta, decay):
    prior = state * decay[..., None, None]
    return prior + k @ (triangle(k, beta) @ (v.mT - k.mT @ prior))


def sequential(state, k, v, beta, decay):
    state = state * decay[..., None, None]
    for j in range(3):
        key = k[..., j:j+1]
        err = v[..., j:j+1].mT - key.mT @ state
        state = state + key @ (beta[..., j, None, None] * err)
    return state


# Use the Stage-1B sm86 ABI, input transforms, decay, query and history stores.
# Replace only the sequential rank-one loop. Three dot products are independent.
WY_DEVICE = r"""
        __shared__ float pk[3][4][32], gram[3];
        if (wid < 3) {
            int i = wid == 2 ? 1 : 0, j = wid == 0 ? 1 : 2;
            float g = smem_k[i][iv]*smem_k[j][iv]
                     +smem_k[i][iv+32]*smem_k[j][iv+32];
            for (int d=16; d; d>>=1) g += __shfl_xor_sync(0xffffffffu,g,d);
            if (!iv) gram[wid]=g;
        }
        float b[3], e[3];
        #pragma unroll
        for (int j=0;j<3;j++) {
            float p=0;
            #pragma unroll
            for (int r=0;r<16;r++) p=fmaf(s[r],smem_k[j][k_base+r],p);
            pk[j][wid][iv]=p;
            b[j]=to_f32<T>(from_f32<T>(1.f/(1.f+expf(-to_f32<T>(ba_row[j*HV+hv])))));
        }
        __syncthreads();
        #pragma unroll
        for (int j=0;j<3;j++) {
            float p=pk[j][0][iv]+pk[j][1][iv]+pk[j][2][iv]+pk[j][3][iv];
            e[j]=to_f32<T>(c_row[(j*HV+hv)*DV+iv])-p;
        }
        // Forward substitution applies the explicit lower triangle without an inverse.
        e[0]*=b[0];
        e[1]=b[1]*(e[1]-gram[0]*e[0]);
        e[2]=b[2]*(e[2]-gram[1]*e[0]-gram[2]*e[1]);
        #pragma unroll
        for (int r=0;r<16;r++) {
            int d=k_base+r;
            s[r]+=smem_k[0][d]*e[0]+smem_k[1][d]*e[1]+smem_k[2][d]*e[2];
        }
        __syncthreads();
"""


def lower_device_source(source):
    i = source.index("// 3. Three Householder updates")
    j = source.index("// 4. Query output", i)
    return source[:i] + WY_DEVICE + source[j:]
