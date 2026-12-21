/* SPDX-License-Identifier: Apache-2.0 */
/* SQ4_E8Y-PCWSC-v2. No per-layer state or heap allocation. */
#include "sq4_e8y.h"

#include <float.h>
#include <math.h>
#include <string.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               FLT_MAX_EXP == 128, "SQ4_E8Y requires binary32");

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SQ4_X86 1
#define AVX2 __attribute__((target("avx2,fma")))
#define AVX512 __attribute__((target("avx512f,avx2,fma")))
#endif

int sq4_e8y_isa(void)
{
#ifdef SQ4_X86
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return __builtin_cpu_supports("avx512f") ? SQ4_AVX512F : SQ4_AVX2;
    }
#endif
    return SQ4_SCALAR;
}

static inline uint32_t load_le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline float super_scale(const uint8_t *p)
{
    uint32_t bits = load_le32(p);
    float d;
    memcpy(&d, &bits, sizeof(d));
    return d;
}

/* Apply diag(inv) then the normalised Sylvester H8. Within a group of 32
 * store the 16 even coordinates followed by the 16 odd ones, matching the
 * low/high nibble extraction so no shuffles are needed in the dot loop. */
static void transform(const float *x, const float *inv, float *dst, size_t k)
{
    const float h = 0x1.6a09e6p-2f;  /* 1/sqrt(8) */
    for (size_t i = 0; i < k; i += 8) {
        float a[8];
        for (int j = 0; j < 8; ++j) {
            a[j] = x[i + j] * inv[i + j];
        }
        for (int s = 1; s < 8; s *= 2) {
            for (int j = 0; j < 8; j += 2 * s) {
                for (int r = j; r < j + s; ++r) {
                    float u = a[r], v = a[r + s];
                    a[r] = u + v;
                    a[r + s] = u - v;
                }
            }
        }
        size_t base = i - (i % 32) / 2;
        for (int j = 0; j < 4; ++j) {
            dst[base + j] = a[2 * j] * h;
            dst[base + j + 16] = a[2 * j + 1] * h;
        }
    }
}

static float scalar_dot(const uint8_t *p, const float *a, size_t k)
{
    double sum = 0;
    for (size_t i = 0; i < k; i += 256, p += 144) {
        float d = super_scale(p);
        uint32_t cosets = load_le32(p + 12);
        for (int g = 0; g < 8; ++g) {
            uint8_t sc = p[4 + g];
            if (!sc) {
                continue;
            }
            float step = fmaxf(1e-12f, ((d * sc) / 255.0f) / 15.5f);
            for (int j = 0; j < 16; ++j) {
                int bias = (int)((cosets >> (4 * g + j / 4)) & 1u) - 16;
                int q = p[16 + g * 16 + j];
                const float *v = a + i + 32 * g + j;
                sum += (double)((2 * (q & 15) + bias) * step) * v[0];
                sum += (double)((2 * (q >> 4) + bias) * step) * v[16];
            }
        }
    }
    return (float)sum;
}

#ifdef SQ4_X86
/* Preserve the two binary32 divisions and the zero mask from the wire
 * decoder. With 2*step we can subtract 8 or 7.5 directly from each nibble. */
AVX2 static inline __m256 twice_steps(const uint8_t *p)
{
    __m128i bytes = _mm_loadl_epi64((const __m128i *)(const void *)(p + 4));
    __m256 sc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
    __m256 step = _mm256_mul_ps(_mm256_set1_ps(super_scale(p)), sc);
    step = _mm256_div_ps(step, _mm256_set1_ps(255.0f));
    step = _mm256_div_ps(step, _mm256_set1_ps(15.5f));
    step = _mm256_max_ps(_mm256_set1_ps(1e-12f), step);
    __m256 valid = _mm256_cmp_ps(sc, _mm256_setzero_ps(), _CMP_NEQ_OQ);
    return _mm256_and_ps(valid, _mm256_add_ps(step, step));
}

AVX2 static inline float sum8(__m256 x)
{
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)));
}

/* Each decoded vector is consumed by all tokens in the tile. Separate
 * even/odd accumulators keep the FMA dependency chains independent.
 * Fold partial sums every 1024 columns, bounding the FP32 chain length
 * independently of K. Only the scalar sum of these partials uses FP64. */
AVX2 static inline void tile256(const uint8_t *p, const float *a, float *y,
                                size_t m, size_t k, int n)
{
    double total[4] = {0};
    __m256 even[4], odd[4];
    for (int t = 0; t < n; ++t) {
        even[t] = odd[t] = _mm256_setzero_ps();
    }
    for (size_t i = 0; i < k; i += 256, p += 144) {
        __m256 scales = twice_steps(p);
        uint32_t bits = load_le32(p + 12);
        for (int g = 0; g < 8; ++g) {
            __m256 step = _mm256_permutevar8x32_ps(scales, _mm256_set1_epi32(g));
            for (int j = 0; j < 16; j += 8, bits >>= 2) {
                __m128i bytes = _mm_loadl_epi64(
                    (const __m128i *)(const void *)(p + 16 + 16 * g + j));
                __m256i q = _mm256_cvtepu8_epi32(bytes);
                __m256i flags = _mm256_set1_epi32((int)(bits & 3u));
                __m256i lanes = _mm256_setr_epi32(1, 1, 1, 1, 2, 2, 2, 2);
                __m256i mask = _mm256_cmpeq_epi32(_mm256_and_si256(flags, lanes), lanes);
                __m256 bias = _mm256_blendv_ps(_mm256_set1_ps(8.0f), _mm256_set1_ps(7.5f),
                                               _mm256_castsi256_ps(mask));
                __m256 lo = _mm256_cvtepi32_ps(_mm256_and_si256(q, _mm256_set1_epi32(15)));
                __m256 hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(q, 4));
                lo = _mm256_mul_ps(_mm256_sub_ps(lo, bias), step);
                hi = _mm256_mul_ps(_mm256_sub_ps(hi, bias), step);
                for (int t = 0; t < n; ++t) {
                    const float *v = a + t * k + i + 32 * g + j;
                    even[t] = _mm256_fmadd_ps(lo, _mm256_loadu_ps(v), even[t]);
                    odd[t] = _mm256_fmadd_ps(hi, _mm256_loadu_ps(v + 16), odd[t]);
                }
            }
        }
        if ((i + 256) % 1024 == 0 || i + 256 == k) {
            for (int t = 0; t < n; ++t) {
                total[t] += sum8(_mm256_add_ps(even[t], odd[t]));
                even[t] = odd[t] = _mm256_setzero_ps();
            }
        }
    }
    for (int t = 0; t < n; ++t) {
        y[t * m] = (float)total[t];
    }
}

AVX512 static inline void tile512(const uint8_t *p, const float *a, float *y,
                                  size_t m, size_t k, int n)
{
    double total[8] = {0};
    __m512 even[8], odd[8];
    for (int t = 0; t < n; ++t) {
        even[t] = odd[t] = _mm512_setzero_ps();
    }
    const __m512i lanes = _mm512_setr_epi32(1,1,1,1, 2,2,2,2, 4,4,4,4, 8,8,8,8);
    for (size_t i = 0; i < k; i += 256, p += 144) {
        __m512 scales = _mm512_castps256_ps512(twice_steps(p));
        uint32_t bits = load_le32(p + 12);
        for (int g = 0; g < 8; ++g, bits >>= 4) {
            __m512 step = _mm512_permutexvar_ps(_mm512_set1_epi32(g), scales);
            __m128i bytes = _mm_loadu_si128((const __m128i *)(const void *)(p + 16 + 16 * g));
            __m512i q = _mm512_cvtepu8_epi32(bytes);
            __mmask16 mask = _mm512_test_epi32_mask(_mm512_set1_epi32((int)bits), lanes);
            __m512 bias = _mm512_mask_blend_ps(mask, _mm512_set1_ps(8.0f),
                                               _mm512_set1_ps(7.5f));
            __m512 lo = _mm512_cvtepi32_ps(_mm512_and_si512(q, _mm512_set1_epi32(15)));
            __m512 hi = _mm512_cvtepi32_ps(_mm512_srli_epi32(q, 4));
            lo = _mm512_mul_ps(_mm512_sub_ps(lo, bias), step);
            hi = _mm512_mul_ps(_mm512_sub_ps(hi, bias), step);
            for (int t = 0; t < n; ++t) {
                const float *v = a + t * k + i + 32 * g;
                even[t] = _mm512_fmadd_ps(lo, _mm512_loadu_ps(v), even[t]);
                odd[t] = _mm512_fmadd_ps(hi, _mm512_loadu_ps(v + 16), odd[t]);
            }
        }
        if ((i + 256) % 1024 == 0 || i + 256 == k) {
            for (int t = 0; t < n; ++t) {
                total[t] += _mm512_reduce_add_ps(_mm512_add_ps(even[t], odd[t]));
                even[t] = odd[t] = _mm512_setzero_ps();
            }
        }
    }
    for (int t = 0; t < n; ++t) {
        y[t * m] = (float)total[t];
    }
}

AVX2 static void row256(const uint8_t *p, const float *a, float *y,
                        size_t m, size_t k, size_t b)
{
    size_t t = 0;
    for (; t + 4 <= b; t += 4) {
        tile256(p, a + t * k, y + t * m, m, k, 4);
    }
    if (t + 2 <= b) {
        tile256(p, a + t * k, y + t * m, m, k, 2);
        t += 2;
    }
    if (t < b) {
        tile256(p, a + t * k, y + t * m, m, k, 1);
    }
}

AVX512 static void row512(const uint8_t *p, const float *a, float *y,
                           size_t m, size_t k, size_t b)
{
    if (b == 8) {
        tile512(p, a, y, m, k, 8);
        return;
    }
    size_t t = 0;
    if (t + 4 <= b) {
        tile512(p, a + t * k, y + t * m, m, k, 4);
        t += 4;
    }
    if (t + 2 <= b) {
        tile512(p, a + t * k, y + t * m, m, k, 2);
        t += 2;
    }
    if (t < b) {
        tile512(p, a + t * k, y + t * m, m, k, 1);
    }
}
#endif

int sq4_e8y_linear(const uint8_t *packed, const float *inv, const float *x,
                   float *out, float *scratch, size_t m, size_t k, size_t b,
                   int isa, int threads)
{
    if (!packed || !inv || !x || !out || !scratch || !m || !k || !b || k % 256 ||
        k > SIZE_MAX / sizeof(float) / b || m > SIZE_MAX / sizeof(float) / b ||
        m > SIZE_MAX / 144 / (k / 256) || threads < 1 || threads > 1024 ||
        isa < SQ4_AUTO || isa > SQ4_AVX512F) {
        return -1;
    }
    if (isa == SQ4_AUTO) {
        isa = sq4_e8y_isa();
    } else if (isa > sq4_e8y_isa()) {
        return -2;
    }
#ifndef _OPENMP
    if (threads != 1) {
        return -3;
    }
#endif
    for (size_t t = 0; t < b; ++t) {
        transform(x + t * k, inv, scratch + t * k, k);
    }
    /* Limit the activation working set to eight tokens per pass. Revisit
     * just a panel of packed rows, so both fit in a private cache even at
     * K=12288 (384 KiB of activations and 216 KiB of packed weights). */
    size_t stride = (k / 256) * 144;
    size_t rows = m >= 32u * (size_t)threads ? 32 : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
#endif
    for (size_t start = 0; start < m; start += rows) {
        size_t end = m - start < rows ? m : start + rows;
        for (size_t t = 0; t < b; t += 8) {
            size_t n = b - t < 8 ? b - t : 8;
            const float *a = scratch + t * k;
            for (size_t r = start; r < end; ++r) {
                const uint8_t *p = packed + r * stride;
                float *y = out + t * m + r;
#ifdef SQ4_X86
                if (isa == SQ4_AVX512F) {
                    row512(p, a, y, m, k, n);
                    continue;
                }
                if (isa == SQ4_AVX2) {
                    row256(p, a, y, m, k, n);
                    continue;
                }
#endif
                for (size_t j = 0; j < n; ++j) {
                    y[j * m] = scalar_dot(p, a + j * k, k);
                }
            }
        }
    }
    return 0;
}
