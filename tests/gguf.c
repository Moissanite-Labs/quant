// SPDX-License-Identifier: Apache-2.0
#include "../siliquant/gguf/q4k.h"
#include "../siliquant/gguf/half.h"
#include <stdlib.h>
#include <stdio.h>

void test_oracles(void);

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
    test_oracles();
    puts("GGUF C11 checks passed");
    return 0;
}
