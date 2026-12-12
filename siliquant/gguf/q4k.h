// SPDX-License-Identifier: Apache-2.0
#ifndef SILIQ_Q4K_H
#define SILIQ_Q4K_H

#include <stddef.h>
#include <stdint.h>

/* All calls return zero on success. Buffers must be disjoint. A block has
 * n=256 (Q4_K) or n=32 (Q4_0) values. Matrices are full row-major arrays.
 * Factor uses the upper triangle of one n x n Gram matrix before shifting. */
int sq_factor_n(int n, const double *h, double shift, double *upper);
enum sq_mode { SQ_WEIGHTED, SQ_DIAGONAL, SQ_CHOLESKY, SQ_LEGACY };

/* width is in floats. Calibration is shared across rows. Pass NULL for
 * importance to use RTN, otherwise width regularized diagonal entries.
 * upper and h are stacks of width/n inverse Cholesky factors and shifted
 * Hessians respectively. Both are required for coupled weighted fits. */
int sq_pack_q4(int n, size_t rows, size_t width, const float *x,
               const double *importance, const double *upper, const double *h,
               enum sq_mode mode, int passes, uint8_t *packed);
int sq_unpack_q40(size_t blocks, const uint8_t *packed, float *x);
int sq_pack_q8(size_t blocks, const float *x, uint8_t *packed);

/* Original 256-column interface, with the fixed-factor local field search. */
int sq_factor(const double *h, double shift, double *upper);
int sq_pack(size_t rows, size_t width, const float *x, const double *importance,
            const double *upper, uint8_t *packed);
int sq_unpack(size_t blocks, const uint8_t *packed, float *x);

#endif
