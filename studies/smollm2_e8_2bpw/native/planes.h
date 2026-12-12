// SPDX-License-Identifier: Apache-2.0
// A rank encodes two bytes. Each bit in the first byte marks a six,
// each bit in the second a ten. Unmarked coordinates have magnitude two.
// The parity of the six masks is the sign of the last base component.
_Alignas(64) static uint8_t low[256], high[256];

static bool masks(const int8_t *polar) {
    for (int i=0;i<256;++i) {
        low[i]=0;
        high[i]=0;
        for (int j=0;j<8;++j) {
            int a=polar[8*i+j];
            if (a<0 && j!=7) return false;
            if (abs(a)==6) low[i]|=1u<<j;
            else if (abs(a)==10) high[i]|=1u<<j;
            else if (abs(a)!=2) return false;
        }
        if (__builtin_parity(low[i])!=(polar[8*i+7]<0)) return false;
    }
    return true;
}

static inline __attribute__((always_inline)) __m512i rank_bytes(
        const uint8_t *table,__m512i idx,__mmask64 upper) {
    __m512i a=_mm512_permutex2var_epi8(_mm512_load_si512(table),idx,_mm512_load_si512(table+64));
    __m512i b=_mm512_permutex2var_epi8(_mm512_load_si512(table+128),idx,_mm512_load_si512(table+192));
    return _mm512_mask_blend_epi8(upper,a,b);
}

// The activation transposition is shared over all rows in this tile.
static inline __attribute__((always_inline)) void plane_groups(
        const Matrix *w,const int8_t *q,double *out,int first,int rows,int g) {
    int k=(int)w->cols, n=k/g;
    int bias[48]={0};
    unsigned char qt[1536];
    for (int i=0;i<n;++i)
        for (int j=0;j<g;++j) bias[i]+=16*q[i*g+j];
    for (int i=0;i<k;i+=64) {
        __m512i idx=_mm512_setr_epi64(0x1911090118100800,0x1b130b031a120a02,
                        0x1d150d051c140c04,0x1f170f071e160e06,
                        0x3931292138302820,0x3b332b233a322a22,
                        0x3d352d253c342c24,0x3f372f273e362e26);
        _mm512_storeu_si512(qt+i,_mm512_permutexvar_epi8(idx,_mm512_loadu_si512(q+i)));
    }
    const uint8_t *p=w->data+first*(k/4), *s=w->scale+first*n*2;
    for (int r=0;r<rows;r+=16) {
        __m512d y0=_mm512_setzero_pd(),y1=y0;
        for (int i=0;i<n;++i) {
            __m512i total=_mm512_setzero_si512();
            for (int t=0;t<g;t+=32) {
                __m512i idx=_mm512_loadu_si512(p);
                __m512i signs=_mm512_loadu_si512(p+64);
                p+=128;
                __mmask64 upper=_mm512_movepi8_mask(idx);
                __m512i a=rank_bytes(low,idx,upper), b=rank_bytes(high,idx,upper);
                __mmask64 plus=_mm512_movepi8_mask(signs);
                __m512i cnt=_mm512_popcnt_epi8(_mm512_xor_si512(a,signs));
                __m512i odd=_mm512_slli_epi16(_mm512_and_si512(cnt,_mm512_set1_epi8(1)),7);
                __m512i f=_mm512_xor_si512(odd,signs);
                __m512i u=_mm512_xor_si512(a,f),v=_mm512_xor_si512(b,f);
                __m512i d=_mm512_mask_blend_epi8(plus,_mm512_set1_epi8(1),_mm512_set1_epi8(3));
                // 16 + (2s-1) + (-1)^f * (2+4a+8b)
                // = 1 + 2s + 4(a xor f) + 8(b xor f) + 16(1-f).
                #pragma GCC unroll 8
                for (int j=0;j<8;++j) {
                    __m512i z=_mm512_ternarylogic_epi32(_mm512_rol_epi32(u,(2-j)&31),
                                                     _mm512_set1_epi8(4),d,0xea);
                    z=_mm512_ternarylogic_epi32(_mm512_rol_epi32(v,(3-j)&31),
                                                 _mm512_set1_epi8(8),z,0xea);
                    z=_mm512_ternarylogic_epi32(_mm512_rol_epi32(f,(4-j)&31),
                                                 _mm512_set1_epi8(16),z,0xae);
                    int col;
                    memcpy(&col,qt+i*g+t+4*j,4);
                    total=_mm512_dpbusd_epi32(total,z,_mm512_set1_epi32(col));
                }
            }
            total=_mm512_sub_epi32(total,_mm512_set1_epi32(bias[i]));
            __m512d a=_mm512_cvtps_pd(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)s)));
            __m512d b=_mm512_cvtps_pd(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(s+16))));
            s+=32;
            y0=_mm512_fmadd_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(total)),a,y0);
            y1=_mm512_fmadd_pd(_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(total,1)),b,y1);
        }
        _mm512_storeu_pd(out+r,_mm512_mul_pd(y0,_mm512_set1_pd(0x1p-5)));
        _mm512_storeu_pd(out+r+8,_mm512_mul_pd(y1,_mm512_set1_pd(0x1p-5)));
    }
}

static void polar_tile(const Matrix *w,const int8_t *q,double *out,int first,int rows) {
    if (w->bits==64) plane_groups(w,q,out,first,rows,64);
    else plane_groups(w,q,out,first,rows,32);
}
