// SPDX-License-Identifier: Apache-2.0
#ifndef SILIQ_BRAID_WHITE_H
#define SILIQ_BRAID_WHITE_H

/* All matrices are disjoint row-major n-by-n doubles, 1 <= n <= 256.
 * Supply an SPD matrix and positive bounds on its eigenvalues (not their
 * square roots). Returns zero on success. root may be NULL to skip the
 * final Y product. degree = 2,4,6,8,10 and steps = 1,2. */
int sq_white(int n, const double *h, double lo, double hi, int degree,
             int steps, double *inv, double *root);

/* Control with steps triples (a,b,c) for D = aI + b ZY + c (ZY)^2. */
int sq_white_poly(int n, const double *h, double hi, int steps,
                  const double *coeff, double *inv);

#ifdef USE_LAPACK
/* Divide and conquer reference, including eigenvector reconstruction.
 * eig must hold n doubles. root is optional. */
int sq_white_eigh(int n, const double *h, double *eig, double *inv, double *root);
#endif

#endif
