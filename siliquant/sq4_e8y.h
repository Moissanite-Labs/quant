/* SPDX-License-Identifier: Apache-2.0 */
#ifndef SILIQUANT_SQ4_E8Y_H
#define SILIQUANT_SQ4_E8Y_H

#include <stddef.h>
#include <stdint.h>

/* 0 selects the best available ISA. */
enum { SQ4_AUTO, SQ4_SCALAR, SQ4_AVX2, SQ4_AVX512F };

int sq4_e8y_isa(void);

/* Non-overlapping contiguous arrays. K must be a positive multiple of 256.
 * packed [M,K/256,144], inv [K], x and scratch [B,K], out [B,M].
 * The caller owns all storage. No parity check on the inference path.
 * Returns 0 on success, -1 for invalid arguments, -2 if ISA unsupported,
 * -3 when multiple threads are requested in a serial build. */
int sq4_e8y_linear(const uint8_t *packed, const float *inv, const float *x,
                   float *out, float *scratch, size_t m, size_t k, size_t b,
                   int isa, int threads);

#endif
