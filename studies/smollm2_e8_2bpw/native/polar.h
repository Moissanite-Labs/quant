// SPDX-License-Identifier: Apache-2.0
// Each 16-byte packet holds the eight base indices then eight sign bytes
// for eight rows and the same eight columns. This is a transpose of the
// on-disk stream. No expanded weights or coset bits survive across calls.
_Alignas(64) static long long grid[256];

static inline __attribute__((always_inline)) __m512i packet8(const uint8_t *p) {
#ifdef SCALAR_LUT
    __m512i v=_mm512_setr_epi64(grid[p[0]],grid[p[1]],grid[p[2]],grid[p[3]],
                                grid[p[4]],grid[p[5]],grid[p[6]],grid[p[7]]);
#else
    __m256i idx=_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p));
    __m512i v=_mm512_i32gather_epi64(idx,grid,8);
#endif
    __m128i signs=_mm_loadl_epi64((const __m128i *)(p+8));
    __m128i parity=_mm_and_si128(_mm_popcnt_epi8(signs),_mm_set1_epi8(1));
    __mmask64 neg=(uint64_t)_mm_cvtsi128_si64(_mm_xor_si128(signs,_mm_slli_epi16(parity,7)));
    __mmask8 plus=(__mmask8)_mm_test_epi8_mask(parity,parity);
    __m512i b=_mm512_mask_blend_epi64(plus,_mm512_set1_epi8(15),_mm512_set1_epi8(17));
    return _mm512_mask_sub_epi8(_mm512_add_epi8(b,v),neg,b,v);
}

static inline __attribute__((always_inline)) void polar_groups(
        const Matrix *w,const int8_t *q,double *out,int first,int rows,int g) {
    int k=(int)w->cols, n=k/g;
    int bias[48]={0};
    for (int i=0;i<n;++i)
        for (int j=0;j<g;++j) bias[i]+=16*q[i*g+j];
    const uint8_t *p=w->data+first*(k/4), *s=w->scale+first*n*2;
    for (int r=0;r<rows;r+=8) {
        __m512d y=_mm512_setzero_pd();
        for (int i=0;i<n;++i) {
            __m512i total=_mm512_setzero_si512();
            for (int j=0;j<g;j+=8) {
                long long col;
                memcpy(&col,q+i*g+j,8);
                total=_mm512_dpbusd_epi32(total,packet8(p),_mm512_set1_epi64(col));
                p+=16;
            }
            __m512i pair=_mm512_add_epi32(total,_mm512_srli_epi64(total,32));
            __m256i d=_mm256_sub_epi32(_mm512_cvtepi64_epi32(pair),_mm256_set1_epi32(bias[i]));
            __m512d scale=_mm512_cvtps_pd(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)s)));
            s+=16;
            y=_mm512_fmadd_pd(_mm512_cvtepi32_pd(d),scale,y);
        }
        _mm512_storeu_pd(out+r,_mm512_mul_pd(y,_mm512_set1_pd(0x1p-5)));
    }
}

static void polar_tile(const Matrix *w,const int8_t *q,double *out,int first,int rows) {
    if (w->bits==64) polar_groups(w,q,out,first,rows,64);
    else polar_groups(w,q,out,first,rows,32);
}
