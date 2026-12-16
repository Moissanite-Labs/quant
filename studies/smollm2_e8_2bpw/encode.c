// SPDX-License-Identifier: Apache-2.0
// Continuous nearest-point search on two translates of a finite E8 subset.
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
static int indices[65536];
static int8_t lut[256][8];

int init_p(const int8_t t[256][8]) {
    memcpy(lut,t,sizeof lut);
    for(int i=0;i<65536;i++) indices[i]=-1;
    for(int i=0;i<256;i++) {
        unsigned key=0;
        for(int j=0;j<8;j++) {
            int a=abs(t[i][j]);
            if(a!=2 && a!=6 && a!=10) return 0;
            key|=(unsigned)(a/4)<<(2*j);
        }
        if(indices[key]>=0) return 0;
        indices[key]=i;
    }
    return 1;
}

static inline int nearest(const float x[8],float scale,int8_t *y) {
    // For a given coset and orbit, sort against |x - coset*scale|.
    // The cheapest repair of an illegal sign pattern is at the last lane.
    static const int8_t patterns[9][8]={
        {2,2,2,2,2,2,2,2},{6,2,2,2,2,2,2,2},{6,6,2,2,2,2,2,2},
        {6,6,6,2,2,2,2,2},{6,6,6,6,2,2,2,2},{6,6,6,6,6,6,6,6},
        {10,2,2,2,2,2,2,2},{10,6,2,2,2,2,2,2},{10,10,2,2,2,2,2,2}
    };
    static const int norm[]={32,64,96,128,160,288,128,160,224};
    double best=INFINITY;
    unsigned winner=0;
    for(int s=-1;s<=1;s+=2) {
        double a[8],z[8],base=0;
        int perm[8],par=0;
        for(int j=0;j<8;j++) {
            z[j]=(double)x[j]-s*(double)scale;
            base-=2*s*(double)x[j];
            par^=z[j]<0;
            int p=j;
            while(p && a[p-1]<fabs(z[j])) {
                a[p]=a[p-1];perm[p]=perm[p-1];p--;
            }
            a[p]=fabs(z[j]); perm[p]=j;
        }
        int pick=-1;
        for(int i=0;i<9;i++) {
            double dot=0;
            for(int j=0;j<8;j++) dot+=a[j]*patterns[i][j];
            if(par^(i==1 || i==3 || i==7)) dot-=2*patterns[i][7]*a[7];
            double loss=base+scale*(double)norm[i]-2*dot;
            if(loss<best) { best=loss; pick=i; }
        }
        if(pick<0) continue;
        unsigned key=0,neg=0;
        for(int j=0;j<8;j++) {
            int u=perm[j],v=patterns[pick][j];
            key|=(unsigned)(v/4)<<(2*u);
            if(z[u]<0) neg|=1u<<u;
        }
        int idx=indices[key];
        if(idx<0) return -1;
        if(par^(lut[idx][7]<0)) neg^=1u<<perm[7];
        if(lut[idx][7]<0) neg^=128;
        for(int j=0;j<8;j++) y[j]=s+((neg>>j)&1?-1:1)*lut[idx][j];
        winner=idx+256*(neg^(s>0?128u:0u));
    }
    return (int)winner;
}

static inline void scalar(const float *x,float scale,int8_t *y) {
    for(int j=0;j<8;j++) y[j]=(x[j]<0?-1:1)*(fabsf(x[j])>2*scale?3:1);
}

// Strict block triangular feedback, optionally followed by a conditional
// coordinate sweep at fixed scales. Matrices are 16-row aligned by shape.
int encode(int m,int k,int g,int type,const float *w,const float *scales,
           const float *f,int block,int8_t *y,uint16_t *ids,const float *h) {
    if(m<=0 || k<=0 || g<=0 || block<=0 || m%16 || k%8 || k>1536 || g%8 || k%g || block%8) return 0;
    int ok=1;
    #pragma omp parallel for schedule(static) reduction(&:ok)
    for(int r=0;r<m;r+=16) {
        _Alignas(64) float error[1536][16];
        if(h) for(int j=0;j<k;j++) for(int u=0;u<16;u++) {
            int p=(r+u)*k+j;
            error[j][u]=w[p]-scales[p/g]*y[p];
        }
        for(int j=k-8;j>=0;j-=8) {
            _Alignas(64) float shift[8][16]={0};
            if(f) {
                __m512 acc[8];
                for(int a=0;a<8;a++) acc[a]=_mm512_setzero_ps();
                for(int i=h?0:(j/block+1)*block;i<k;i++) {
                    __m512 residual=_mm512_load_ps(error[i]);
                    for(int a=0;a<8;a++) acc[a]=_mm512_fmadd_ps(residual,
                            _mm512_set1_ps(f[(j/8*k+i)*8+a]),acc[a]);
                }
                for(int a=0;a<8;a++) _mm512_store_ps(shift[a],acc[a]);
            }
            for(int u=0;u<16;u++) {
                int p=(r+u)*k+j;
                float x[8],scale=scales[p/g];
                for(int a=0;a<8;a++) x[a]=w[p+a]+shift[a][u];
                int8_t cand[8];
                int id=0;
                if(type==2) {
                    for(int a=0;a<8;a++) cand[a]=(x[a]<0?-1:1)*(fabsf(x[a])>.5f*scale);
                } else if(type) scalar(x,scale,cand);
                else id=nearest(x,scale,cand);
                ok &= id>=0;
                if(h) {
                    if(!memcmp(y+p,cand,8)) continue;
                    double delta=0;
                    for(int a=0;a<8;a++) for(int b=0;b<8;b++) {
                        double d=(double)scale*(double)(y[p+a]-cand[a]);
                        delta+=d*h[(j+a)*k+j+b]*(2*x[b]-scale*(y[p+b]+cand[b]));
                    }
                    if(delta>=0) continue;
                }
                memcpy(y+p,cand,8);
                ids[p/8]=(uint16_t)id;
                for(int a=0;a<8;a++) error[j+a][u]=w[p+a]-scale*cand[a];
            }
        }
    }
    return ok;
}

// Per-row Gram of the disjointly supported scale directions. Accumulate
// across sixteen rows in parallel. H is symmetric, one triangle suffices.
void normal(int m,int k,int g,const float *h,const float *yt,float *gram) {
    int n=k/g;
    #pragma omp parallel for schedule(static)
    for(int r=0;r<m;r+=16) {
        _Alignas(64) float y[1536][16];
        for(int i=0;i<k;i++) _mm512_store_ps(y[i],_mm512_loadu_ps(yt+i*m+r));
        for(int a=0;a<n;a++) for(int b=0;b<=a;b++) {
            __m512 total=_mm512_setzero_ps();
            for(int j=b*g;j<(b+1)*g;j+=8) {
                __m512 v[8];
                for(int z=0;z<8;z++) v[z]=_mm512_setzero_ps();
                for(int i=a*g;i<(a+1)*g;i++) {
                    __m512 u=_mm512_load_ps(y[i]);
                    for(int z=0;z<8;z++) v[z]=_mm512_fmadd_ps(u,_mm512_set1_ps(h[i*k+j+z]),v[z]);
                }
                for(int z=0;z<8;z++) total=_mm512_fmadd_ps(v[z],_mm512_load_ps(y[j+z]),total);
            }
            _mm512_storeu_ps(gram+(a*n+b)*m+r,total);
            _mm512_storeu_ps(gram+(b*n+a)*m+r,total);
        }
    }
}
