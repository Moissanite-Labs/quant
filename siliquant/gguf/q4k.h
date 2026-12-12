// SPDX-License-Identifier: Apache-2.0
#ifndef SILIQ_Q4K_H
#define SILIQ_Q4K_H

#include <stddef.h>
#include <stdint.h>

/* All calls return zero on success. Buffers must be disjoint. sq_factor takes
 * the upper triangle of a symmetric 256 x 256 Hessian in a full row-major
 * array and writes a full 256 x 256 array. Each row has 'width' floats.
 * Calibration is shared across rows. 'importance' is NULL for RTN or width
 * positive doubles. 'upper' is NULL for diagonal or RTN, otherwise one
 * row-major 256 x 256 inverse Cholesky factor per superblock of a row. */
int sq_factor(const double *h, double shift, double *upper);
int sq_pack(size_t rows, size_t width, const float *x, const double *importance,
            const double *upper, uint8_t *packed);
int sq_unpack(size_t blocks, const uint8_t *packed, float *x);

#endif
