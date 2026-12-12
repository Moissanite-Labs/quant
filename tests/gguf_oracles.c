// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

uint32_t sq_fp4x4(uint32_t);
int sq_oracle_pack(unsigned, const float *, size_t, uint8_t *);
int sq_oracle_unpack(unsigned, const uint8_t *, size_t, float *);

void test_oracles(void) {
    const uint8_t mag[8] = {0, 48, 56, 60, 64, 68, 72, 76};
    for (uint32_t word = 0; word < 65536; ++word) {
        uint32_t mapped = sq_fp4x4(word);
        for (int i = 0; i < 4; ++i) {
            unsigned n = (word >> (i*4)) & 15;
            if (((mapped >> (i*8)) & 255) != mag[n & 7] + ((n & 8) << 4)) abort();
        }
    }
    float x[512] = {0}, y[512];
    uint8_t buf[289], *data = buf + 1;  // Unaligned superblocks.
    for (unsigned kind = 0; kind < 3; ++kind) {
        for (int i = 0; i < 256; ++i) x[i] = (i % 21 - 10) / 7.0f;
        if (sq_oracle_pack(kind, x, 512, data)) abort();
        if (sq_oracle_unpack(kind, data, 288, y)) abort();
        for (int i = 0; i < 512; ++i) {
            if (!isfinite(y[i]) || fabsf(x[i] - y[i]) > 0.5f) abort();
        }
        if (!sq_oracle_unpack(kind, data, 287, y)) abort();
        if (!sq_oracle_pack(kind, x, 511, data)) abort();
        x[1] = NAN;
        if (!sq_oracle_pack(kind, x, 512, data)) abort();
    }
}
