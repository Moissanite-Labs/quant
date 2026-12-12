// SPDX-License-Identifier: Apache-2.0
// Batched A8 scoring uses exactly the batch-one reduction order.
#include "native/decode.c"
void normalize(int n,float *out,const float *x,const float *w) {
    #pragma omp parallel for schedule(static)
    for(int t=0;t<n;t++) rms(out+t*D,x+t*D,w);
}
void attend(int n,float *out,float *q,float *k,const float *v,const float *trig) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i+=T)
        for(int j=0;j<T;j++)
            attention(out+(i+j)*D,q+(i+j)*D,k+i*KV,v+i*KV,j,trig+j*HD);
}
void silu(int size,float *gate,const float *up) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<size;i++) {
        double a=gate[i];
        gate[i]=(float)(a/(1+exp(-a)))*up[i];
    }
}

int convert(int n,int k,const float *x,const float *s,int8_t *q,double *step) {
    int ok=1;
    #pragma omp parallel for schedule(static) reduction(&:ok)
    for(int i=0;i<n;i++) {
        step[i]=encode(q+i*k,x+i*k,s,k,NULL);
        ok&=step[i]>0.;
    }
    return ok;
}

// Weights have a +16 offset. Broadcast each four-tick word over 16 outputs.
void multiply(int n,int k,int m,int groups,const int8_t *ticks,const double *step,
              const uint8_t *wt,const float *scale,float *out) {
    int width=k/groups;
    #pragma omp parallel for schedule(static)
    for(int t=0;t<n;t+=8) {
        int bias[8][48];
        for(int u=0;u<8;u++) for(int g=0;g<groups;g++) {
            int sum=0;
            for(int j=g*width;j<(g+1)*width;j++) sum+=ticks[(t+u)*k+j];
            bias[u][g]=-16*sum;
        }
        for(int i=0;i<m;i+=16) {
            __m512d lo[8],hi[8];
            for(int u=0;u<8;u++) lo[u]=hi[u]=_mm512_setzero_pd();
            for(int g=0;g<groups;g++) {
                __m512i acc[8];
                for(int u=0;u<8;u++) acc[u]=_mm512_set1_epi32(bias[u][g]);
                for(int j=g*width;j<(g+1)*width;j+=4) {
                    __m512i a=_mm512_loadu_si512(wt+i*k+j*16);
                    for(int u=0;u<8;u++) {
                        int v;
                        memcpy(&v,ticks+(t+u)*k+j,4);
                        acc[u]=_mm512_dpbusd_epi32(acc[u],a,_mm512_set1_epi32(v));
                    }
                }
                const float *p=scale+i*groups+16*g;
                __m512d a=_mm512_cvtps_pd(_mm256_loadu_ps(p));
                __m512d b=_mm512_cvtps_pd(_mm256_loadu_ps(p+8));
                for(int u=0;u<8;u++) {
                    lo[u]=_mm512_fmadd_pd(a,_mm512_cvtepi32_pd(_mm512_castsi512_si256(acc[u])),lo[u]);
                    hi[u]=_mm512_fmadd_pd(b,_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(acc[u],1)),hi[u]);
                }
            }
            for(int u=0;u<8;u++) {
                float *p=out+(t+u)*m+i;
                __m512d factor=_mm512_set1_pd(step[t+u]*0x1p-5);
                _mm256_storeu_ps(p,_mm512_cvtpd_ps(_mm512_mul_pd(lo[u],factor)));
                _mm256_storeu_ps(p+8,_mm512_cvtpd_ps(_mm512_mul_pd(hi[u],factor)));
            }
        }
    }
}
void vocab(const float *table,const float *x,float *logits) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<V;i++) {
        for(int t=0;t<T;t+=16) {
            __m512 acc[16];
            for(int u=0;u<16;u++) acc[u]=_mm512_setzero_ps();
            for(int j=0;j<D;j+=16) {
                __m512 w=_mm512_loadu_ps(table+i*D+j);
                for(int u=0;u<16;u++)
                    acc[u]=_mm512_add_ps(acc[u],_mm512_mul_ps(w,_mm512_loadu_ps(x+(t+u)*D+j)));
            }
            for(int u=0;u<16;u++) logits[(t+u)*V+i]=_mm512_reduce_add_ps(acc[u]);
        }
    }
}
