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
    sq_gram_tile_sized(2, 512, 480, 480, 32, x, gram);
    for (int i = 0; i < 32; ++i)
        for (int j = 0; j < 32; ++j)
            if (gram[i*32+j] != (x[480+i]*x[480+j]+x[992+i]*x[992+j])/2) abort();

    float q[24] = {0}, k[12] = {0}, v[12], out[24];
    double scores[3];
    for (int i = 0; i < 12; ++i) v[i] = (float) i;
    sq_attention(3, 4, 2, 2, 2, q, k, v, out, scores);
    for (int i = 0; i < 24; ++i) {
        int base = i/8 == 0 ? 0 : i/8*4-2;
        if (out[i] != base + (i%8)/4*2 + i%2) abort();
    }
}

static void test_weighted(int n) {
    static double h[2*256*256], u[2*256*256];
    double w[512], costs[4] = {0};
    float x[1024], y[1024];
    uint8_t buf[1089], *data = buf+1;
    for (int i = 0; i < 4*n; ++i) x[i] = (float) sin(0.13*i);
    for (int i = 0; i < 2*n; ++i) {
        for (int j = 0; j < n; ++j)
            h[i*n+j] = (i%n == j) + (i%n%7-3)*(j%7-3);
        w[i] = h[i*n+i%n];
    }
    if (sq_factor_n(n, h, 0, u) || sq_factor_n(n, h+n*n, 0, u+n*n)) abort();
    if (sq_pack_q8(4*n/32, x, data)) abort();
    for (int pass = -1; pass <= 2; ++pass) {
        if (sq_pack_q4(n, 2, 2*n, x, w, pass < 0 ? NULL : u, pass < 0 ? NULL : h,
                       pass < 0 ? SQ_DIAGONAL : SQ_WEIGHTED, pass < 0 ? 0 : pass, data)) abort();
        if (n == 32 ? sq_unpack_q40(4, data, y) : sq_unpack(4, data, y)) abort();
        for (int k = 0; k < 4; ++k) {
            double cost = 0, dot = 0;
            for (int i = 0; i < n; ++i) {
                double e = (double) x[k*n+i] - y[k*n+i];
                cost += e*e;
                dot += e*(i%7-3);
            }
            cost += dot*dot;
            if (!isfinite(cost) || (pass >= 0 && cost > costs[k])) abort();
            costs[k] = cost;
        }
    }
    if (!sq_pack_q4(n, 1, n, x, w, u, NULL, SQ_WEIGHTED, 1, data) ||
        !sq_pack_q4(n, 1, n, x, w, u, h, SQ_WEIGHTED, 3, data) ||
        !sq_factor_n(33, h, 0, u) || !sq_unpack_q40(SIZE_MAX, data, y)) abort();
    h[1] = NAN;
    if (!sq_pack_q4(n, 1, n, x, w, u, h, SQ_WEIGHTED, 1, data)) abort();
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
    test_weighted(32);
    test_weighted(256);
    test_oracles();
    puts("GGUF C11 checks passed");
    return 0;
}
