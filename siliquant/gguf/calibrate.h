// SPDX-License-Identifier: Apache-2.0
#ifndef SILIQ_CALIBRATE_H
#define SILIQ_CALIBRATE_H

#include <stddef.h>

/* Internal CPU helpers. The caller validates all dimensions and provides
 * disjoint row-major buffers. X has n rows with k elements apiece. */
void sq_project(size_t n, size_t k, size_t m, size_t start, size_t rows,
                const float *x, const float *w, float *y);
void sq_gram_tile(size_t n, size_t k, size_t a, size_t b, const float *x, double *gram);
/* The caller provides in-range offsets and a buffer of edge^2 doubles. */
void sq_gram_tile_sized(size_t n, size_t k, size_t a, size_t b, size_t edge,
                        const float *x, double *gram);
void sq_attention(size_t n, size_t heads, size_t kv, size_t d, size_t window,
                  const float *q, const float *k, const float *v,
                  float *output, double *scores);

#endif
