// SPDX-License-Identifier: Apache-2.0
#include "../siliquant/gguf/q4k.h"
#include "../siliquant/gguf/half.h"
#include "../siliquant/gguf/calibrate.h"
#include <stdlib.h>
#include <stdio.h>

void test_oracles(void);

static void test_calibration(void) {
    float x[2*512], w[19*512], y[2*23] = {0};
    static double gram[256*256];
    for (int i = 0; i < 2*512; ++i) x[i] = (float) (i % 7);
    for (int i = 0; i < 19*512; ++i) w[i] = (float) (i % 5 - 2);
    sq_project(2, 501, 23, 3, 19, x, w, y);
    for (int i = 0; i < 2; ++i) {
        if (y[i*23+2] || y[i*23+22]) abort();
        for (int j = 0; j < 19; ++j) {
            float ref = 0;
            for (int a = 0; a < 501; ++a) ref += x[i*501+a]*w[j*501+a];
            if (y[i*23+3+j] != ref) abort();
        }
    }
    sq_gram_tile(2, 512, 256, 256, x, gram);
    for (int i = 0; i < 256; ++i)
        for (int j = 0; j < 256; ++j)
            if (gram[i*256+j] != (x[256+i]*x[256+j]+x[768+i]*x[768+j])/2) abort();

    sq_gram_tile(2, 512, 0, 510, x, gram);
    for (int i = 0; i < 256; ++i)
        if (gram[i*2+1] != (x[i]*x[511]+x[512+i]*x[1023])/2) abort();

    float q[24] = {0}, k[12] = {0}, v[12], out[24];
    double scores[3];
    for (int i = 0; i < 12; ++i) v[i] = (float) i;
    sq_attention(3, 4, 2, 2, 2, q, k, v, out, scores);
    for (int i = 0; i < 24; ++i) {
        int base = i/8 == 0 ? 0 : i/8*4-2;
        if (out[i] != base + (i%8)/4*2 + i%2) abort();
    }
}

int main(void) {
    static double h[256*256], u[512*256];
    double weights[512];
    float x[1024], y[1024];
    uint8_t buf[577], *data = buf + 1;
    for (unsigned i = 0; i < 65536; ++i) {
        float v = sq_float((uint16_t)i);
        if (isfinite(v) && sq_half(v) != i) abort();
    }
    for (int i = 0; i < 256; ++i) {
        for (int j = 0; j < 256; ++j) h[i*256+j] = (i == j) + 2.0;
    }
    for (int i = 0; i < 512; ++i) weights[i] = 3.45;
    for (int i = 0; i < 1024; ++i) x[i] = (float) sin(0.01*i);
    if (sq_factor(h, 0.45, u) || sq_factor(h, 0.45, u + 256*256)) abort();
    for (int mode = 0; mode < 3; ++mode) {
        if (sq_pack(2, 512, x, mode ? weights : NULL, mode == 2 ? u : NULL, data)) abort();
        if (sq_unpack(4, data, y)) abort();
        for (int i = 0; i < 1024; ++i) {
            if (!isfinite(y[i]) || fabs(x[i] - y[i]) > 0.25) abort();
        }
    }
    if (!sq_pack(1, 255, x, NULL, NULL, data) || !sq_unpack(SIZE_MAX, data, y)) abort();
    u[256*256] = 0;
    if (!sq_pack(2, 512, x, weights, u, data)) abort();
    weights[63] = NAN;
    if (!sq_pack(2, 512, x, weights, NULL, data)) abort();
    h[0] = -1;
    if (!sq_factor(h, 0, u)) abort();
    x[32] = NAN;
    if (!sq_pack(1, 256, x, NULL, NULL, data)) abort();
    test_calibration();
    test_oracles();
    puts("GGUF C11 checks passed");
    return 0;
}
