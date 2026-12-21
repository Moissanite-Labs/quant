/* SPDX-License-Identifier: Apache-2.0 */
#include "../siliquant/sq4_e8y.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { M = 67, K = 768, B = 15, STRIDE = K / 256 * 144 };

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "line %d failed: %s\n", __LINE__, #cond); \
        return EXIT_FAILURE; \
    } \
} while (0)

static uint32_t state = 971;

static uint32_t sample(void)
{
    state = state * 1664525u + 1013904223u;
    return state >> 8;
}

static void put_scale(uint8_t *p, float d)
{
    uint32_t u;
    memcpy(&u, &d, sizeof(u));
    for (int j = 0; j < 4; ++j) {
        p[j] = (uint8_t)(u >> (8 * j));
    }
}

/* Independent weight-side reference. Reconstruct one 8-vector at a time
 * in natural wire order and form the right Hadamard via index parity. */
static double reference(const uint8_t *row, const float *inv, const float *x)
{
    double y = 0;
    for (int i = 0; i < K; i += 8) {
        const uint8_t *p = row + (i / 256) * 144;
        uint32_t u = 0;
        for (int j = 3; j >= 0; --j) {
            u = (u << 8) | p[j];
        }
        float d;
        memcpy(&d, &u, sizeof(d));
        int g = i % 256 / 8;
        int coset = (p[12 + g / 8] >> (g % 8)) & 1;
        int sc = p[4 + g / 4];
        float step = sc ? fmaxf(d * sc / 255.0f / 15.5f, 1e-12f) : 0.0f;
        for (int j = 0; j < 8; ++j) {
            double w = 0;
            for (int h = 0; h < 8; ++h) {
                int q = (p[16 + g * 4 + h / 2] >> (4 * (h % 2))) & 15;
                int r = h & j;
                int sign = ((r ^ (r >> 1) ^ (r >> 2)) & 1) ? -1 : 1;
                w += (double)step * (double)(sign * (2 * q + coset - 16));
            }
            y += (w / sqrt(8.0)) * inv[i + j] * x[i + j];
        }
    }
    return y;
}

int main(void)
{
    /* Deliberately offset the first byte. The final vector load must end
     * exactly at the end of the last superblock. */
    uint8_t bytes[M * STRIDE + 1], *p = bytes + 1;
    float x[B * K], inv[K], scratch[B * K], result[B * M];
    double expected[B * M];
    for (int i = 0; i < M * STRIDE; i += 144) {
        put_scale(p + i, (float)(sample() % 1024 + 1) / 16384);
        for (int j = 4; j < 144; ++j) {
            p[i + j] = (uint8_t)sample();
        }
        p[i + 4] = 0;
        p[i + 11] = 255;
        p[i + 15] |= 128; /* bit 31 */
    }
    for (int i = 0; i < B * K; ++i) {
        x[i] = (float)((int)(sample() % 2048) - 1024) / 1024;
    }
    for (int i = 0; i < K; ++i) {
        inv[i] = 0.5f + (float)(sample() % 4096) / 4096;
    }
    for (int t = 0; t < B; ++t) {
        for (int j = 0; j < M; ++j) {
            expected[t * M + j] = reference(p + j * STRIDE, inv, x + t * K);
        }
    }
    int best = sq4_e8y_isa();
    REQUIRE(best >= SQ4_SCALAR && best <= SQ4_AVX512F);
    for (int isa = SQ4_AUTO; isa <= SQ4_AVX512F; ++isa) {
        int rc = sq4_e8y_linear(p, inv, x, result, scratch, M, K, B, isa, 1);
        if (isa > best) {
            REQUIRE(rc == -2);
            continue;
        }
        REQUIRE(rc == 0);
        for (int i = 0; i < B * M; ++i) {
            REQUIRE(fabs(result[i] - expected[i]) <= 1e-5);
        }
        float single[M];
        REQUIRE(!sq4_e8y_linear(p, inv, x, single, scratch, M, K, 1, isa, 1));
        REQUIRE(!memcmp(single, result, sizeof(single)));
#ifdef _OPENMP
        float parallel[B * M];
        REQUIRE(!sq4_e8y_linear(p, inv, x, parallel, scratch, M, K, B, isa, 2));
        REQUIRE(!memcmp(parallel, result, sizeof(parallel)));
#else
        REQUIRE(sq4_e8y_linear(p, inv, x, result, scratch, M, K, B, isa, 2) == -3);
#endif
    }
    REQUIRE(sq4_e8y_linear(NULL, inv, x, result, scratch, M, K, B, 0, 1) == -1);
    REQUIRE(sq4_e8y_linear(p, inv, x, result, scratch, M, K - 1, B, 0, 1) == -1);
    REQUIRE(sq4_e8y_linear(p, inv, x, result, scratch, M, K, 0, 0, 1) == -1);
    REQUIRE(sq4_e8y_linear(p, inv, x, result, scratch, SIZE_MAX / 8, K, 1, 0, 1) == -1);
    REQUIRE(sq4_e8y_linear(p, inv, x, result, scratch, M, K, SIZE_MAX, 0, 1) == -1);
    REQUIRE(sq4_e8y_linear(p, inv, x, result, scratch, M, K, B, 4, 1) == -1);
    REQUIRE(sq4_e8y_linear(p, inv, x, result, scratch, M, K, B, 0, 0) == -1);

    /* A zero subscale is exactly zero. A nonzero subscale with zero d uses
     * the decoder's floor. The large probe distinguishes these two cases. */
    memset(p, 0, STRIDE);
    memset(x, 0, sizeof(x));
    inv[0] = 1;
    x[0] = 1e12f;
    for (int isa = SQ4_SCALAR; isa <= best; ++isa) {
        p[4] = 0;
        REQUIRE(!sq4_e8y_linear(p, inv, x, result, scratch, 1, K, 1, isa, 1));
        REQUIRE(result[0] == 0);
        p[4] = 1;
        REQUIRE(!sq4_e8y_linear(p, inv, x, result, scratch, 1, K, 1, isa, 1));
        REQUIRE(fabs(result[0] - reference(p, inv, x)) < 1e-5);
    }
    printf("SQ4_E8Y CPU tests passed (best ISA=%d)\n", best);
    return EXIT_SUCCESS;
}
