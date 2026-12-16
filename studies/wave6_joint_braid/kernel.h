// SPDX-License-Identifier: Apache-2.0
#ifndef SILIQUANT_WAVE6_KERNEL_H
#define SILIQUANT_WAVE6_KERNEL_H

#include <stddef.h>
#include <stdint.h>

enum wave_method { WAVE_D4, WAVE_CUBE, WAVE_SIX, WAVE_HAD, WAVE_THORP, WAVE_PLAIN };
enum wave_peel { WAVE_NONE, WAVE_PRE, WAVE_POST, WAVE_RANDOM_PRE, WAVE_RANDOM_POST };

/* Each planar row holds three consecutive 64-channel heads in 64 wire bytes.
 * Buffers must be disjoint. Supply the fixed unit directions as row-major
 * [24,4], [16,4] or [1024,6] for the first three methods, NULL otherwise.
 * All routines return zero on success. Discard output on error. */
int wave_pack(const float *x, uint8_t *wire, size_t n, int method, int peel, const float *book);
int wave_unpack(const uint8_t *wire, float *x, size_t n, int method, int peel, const float *book);

/* One [9,64] query against n keys with optional [n,192] offsets. Output is
 * [n,9] raw scores before attention scaling, three queries per KV head. */
int wave_score(const uint8_t *wire, const float *query, const float *offset, float *scores,
               size_t n, int method, int peel, const float *book);

/* KIVI keys in channel-major 24-token tiles. n must be a multiple of 24. */
int wave_kivi_score(const uint8_t *wire, const float *query, const float *offset,
                    float *scores, size_t n);

/* In-place transform for n FP32 rows. Boolean flags select GT or signed FWHT
 * and inverse or forward. */
int wave_mix(float *x, size_t n, int thorp, int inverse);

#endif
