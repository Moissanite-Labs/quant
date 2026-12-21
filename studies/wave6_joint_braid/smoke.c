// SPDX-License-Identifier: Apache-2.0
/* Exercise every layout without a model, including the end of each buffer. */
#include "kernel.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK(test) do { if (!(test)) { \
    fprintf(stderr, "failure at line %d, %s\n", __LINE__, #test); return 1; \
} } while (0)

int main(void)
{
    enum { N = 24, WIDTH = 192 };
    float x[N*WIDTH], y[N*WIDTH], offset[N*WIDTH], scores[N*9], query[9*64];
    float table[1024*6];
    uint8_t wire[N*64];
    for (int i = 0; i < N*WIDTH; ++i) {
        x[i] = i < WIDTH ? 0 : sinf(i);
        offset[i] = cosf(i);
    }
    for (int i = 0; i < 9*64; ++i) query[i] = sinf(0.125f*i);
    for (int t = 0; t <= 1; ++t) {
        memcpy(y, x, sizeof y);
        CHECK(!wave_mix(y, N, t, 0));
        CHECK(!wave_mix(y, N, t, 1));
        for (int i = 0; i < N*WIDTH; ++i) CHECK(fabsf(x[i]-y[i]) < 1e-6f);
    }
    for (int m = WAVE_D4; m <= WAVE_PLAIN; ++m) {
        const float *book = m <= WAVE_SIX ? table : NULL;
        int dim = m == WAVE_SIX ? 6 : 4;
        for (int i = 0; i < 1024*dim; ++i)
            table[i] = i % dim == (i/dim) % dim ? 1.f : 0.f;
        for (int p = WAVE_NONE; p <= WAVE_RANDOM_POST; ++p) {
            CHECK(!wave_pack(x, wire, N, m, p, book));
            CHECK(!wave_unpack(wire, y, N, m, p, book));
            for (int j = 0; j < WIDTH; ++j) CHECK(y[j] == 0);
            for (int b = 0; b <= 1; ++b) {
                CHECK(!wave_score(wire, query, b ? offset : NULL, scores, N, m, p, book));
                for (int t = 0; t < N; ++t) {
                    for (int h = 0; h < 9; ++h) {
                        double dot = 0;
                        for (int i = 0; i < 64; ++i) {
                            int j = t*WIDTH + (h/3)*64 + i;
                            double key = y[j] + (b ? offset[j] : 0.f);
                            dot += key * query[h*64+i];
                        }
                        CHECK(scores[9*t+h] == (float)dot);
                    }
                }
            }
            if (p) {
                wire[58] = wire[61];
                CHECK(wave_unpack(wire, y, N, m, p, book));
                wire[58] = 192;
                CHECK(wave_score(wire, query, NULL, scores, N, m, p, book));
            }
            memset(wire, 255, sizeof wire);
            CHECK(wave_unpack(wire, y, N, m, p, book));
        }
    }
    CHECK(!wave_pack(x, wire, N, WAVE_PLAIN, WAVE_NONE, NULL));
    CHECK(!wave_unpack(wire, y, N, WAVE_PLAIN, WAVE_NONE, NULL));
    CHECK(wave_kivi_score(wire, query, offset, scores, N-1));
    CHECK(!wave_kivi_score(wire, query, offset, scores, N));
    for (int t = 0; t < N; ++t) {
        for (int h = 0; h < 9; ++h) {
            double dot = 0;
            for (int i = 0; i < 64; ++i) {
                int ch = (h/3)*64 + i;
                double key = y[ch*N+t] + offset[t*WIDTH+ch];
                dot += key * query[h*64+i];
            }
            CHECK(scores[9*t+h] == (float)dot);
        }
    }
    /* Half precision subnormals and ties. */
    memset(x, 0, sizeof x);
    x[0] = -0x1p-24f;
    x[1] = 0x1.002p0f;
    CHECK(!wave_pack(x, wire, 1, WAVE_PLAIN, WAVE_PRE, NULL));
    CHECK(!wave_unpack(wire, y, 1, WAVE_PLAIN, WAVE_PRE, NULL));
    CHECK(y[0] == x[0] && y[1] == 1.f);

    memset(wire, 0, sizeof wire);
    wire[4] = 24;  /* Invalid D4 direction. */
    CHECK(wave_unpack(wire, y, N, WAVE_D4, WAVE_NONE, table));
    CHECK(wave_unpack(wire, y, N, WAVE_D4, WAVE_NONE, NULL));
    CHECK(wave_unpack(wire, y, 0, WAVE_HAD, WAVE_NONE, NULL));
    CHECK(wave_pack(x, wire, SIZE_MAX, WAVE_PLAIN, WAVE_NONE, NULL));
    CHECK(wave_pack(x, wire, N, -1, WAVE_NONE, table));
    CHECK(wave_mix(y, N, 2, 0));
    x[0] = NAN;
    CHECK(wave_pack(x, wire, N, WAVE_PLAIN, WAVE_NONE, NULL));
    return 0;
}
