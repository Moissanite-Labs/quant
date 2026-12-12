// SPDX-License-Identifier: Apache-2.0
#include "q4k.h"
#include "half.h"

#include <float.h>
#include <string.h>

enum { K = 256, BYTES = 144 };

_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24, "requires binary32");
_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53, "requires binary64");

/* Reverse Cholesky H + shift I = R R^T. Invert the upper triangle in place,
 * giving U^T U = (H + shift I)^-1. The descending j loop leaves the needed
 * portion of row i of R intact until the last use. */
int sq_factor(const double *h, double shift, double *u) {
    if (!h || !u || !isfinite(shift) || shift < 0) return 1;
    memset(u, 0, K*K*sizeof(*u));
    for (int i = K-1; i >= 0; --i) {
        for (int j = K-1; j >= i; --j) {
            double v = h[i*K+j] + (i == j ? shift : 0);
            for (int k = j+1; k < K; ++k) v -= u[i*K+k]*u[j*K+k];
            if (i == j) {
                if (!(v > 0) || !isfinite(v)) return 1;
                u[i*K+i] = sqrt(v);
            } else {
                u[i*K+j] = v/u[j*K+j];
            }
        }
    }
    for (int i = K-1; i >= 0; --i) {
        for (int j = K-1; j > i; --j) {
            double v = 0;
            for (int k = i+1; k <= j; ++k) v -= u[i*K+k]*u[k*K+j];
            u[i*K+j] = v/u[i*K+i];
        }
        u[i*K+i] = 1/u[i*K+i];
    }
    return 0;
}

static int nearest(double x, int limit) {
    if (!(x > 0)) return 0;
    return x >= limit ? limit : (int) (x + 0.5);
}

static int code(double x, double scale, double offset) {
    return scale ? nearest((x + offset)/scale, 15) : 0;
}

/* Refine both six-bit fields on the stored (already rounded) FP16 grid.
 * Recompute the nearest codes for each trial, including clipped endpoints. */
static void refine(const float *x, const double *w, double d, double dm, int *s, int *m) {
    int s0 = *s, m0 = *m;
    double best = DBL_MAX;
    for (int a = s0-2; a <= s0+2; ++a) {
        if (a < 0 || a > 63 || (!d && a)) continue;
        for (int b = m0-2; b <= m0+2; ++b) {
            if (b < 0 || b > 63 || (!dm && b)) continue;
            double err = 0, step = d*a, bias = dm*b;
            for (int j = 0; j < 32; ++j) {
                double delta = x[j] - (step*code(x[j], step, bias) - bias);
                err += w[j]*delta*delta;
            }
            if (err < best) {
                best = err;
                *s = a;
                *m = b;
            }
        }
    }
}

static int pack_block(const float *x, const double *w, const double *u, uint8_t *out) {
    double step[8], bias[8], work[K];
    double max_d = 0, max_m = 0;
    for (int g = 0; g < 8; ++g) {
        double lo = 0, hi = x[32*g];
        for (int i = 32*g; i < 32*g+32; ++i) {
            if (!isfinite(x[i])) return 1;
            work[i] = x[i];
            if (x[i] < lo) lo = x[i];
            if (x[i] > hi) hi = x[i];
        }
        step[g] = (hi-lo)/15;
        bias[g] = -lo;
        if (step[g] > max_d) max_d = step[g];
        if (bias[g] > max_m) max_m = bias[g];
    }
    uint16_t ds = sq_half(max_d/63), ms = sq_half(max_m/63);
    double d = sq_float(ds), dm = sq_float(ms);
    if (!isfinite(d) || !isfinite(dm)) return 1;
    memset(out, 0, BYTES);
    out[0] = (uint8_t) ds;
    out[1] = ds >> 8;
    out[2] = (uint8_t) ms;
    out[3] = ms >> 8;
    uint8_t *fields = out + 4;
    for (int g = 0; g < 8; ++g) {
        int s = d ? nearest(step[g]/d, 63) : 0;
        int m = dm ? nearest(bias[g]/dm, 63) : 0;
        if (w) refine(x + 32*g, w + 32*g, d, dm, &s, &m);
        if (g < 4) {
            fields[g] = s;
            fields[g+4] = m;
        } else {
            fields[g-4] |= (s >> 4) << 6;
            fields[g]   |= (m >> 4) << 6;
            fields[g+4] = (s & 15) | ((m & 15) << 4);
        }
        double scale = d*s, offset = dm*m;
        for (int i = 32*g; i < 32*g+32; ++i) {
            int q = code(work[i], scale, offset);
            out[16 + 32*(g/2) + i%32] |= q << (4*(g%2));
            if (u) {
                double error = (work[i] - (float) (scale*q - offset))/u[i*K+i];
                if (!isfinite(error)) return 1;
                for (int j = i+1; j < K; ++j) work[j] -= error*u[i*K+j];
            }
        }
    }
    return 0;
}

int sq_pack(size_t rows, size_t width, const float *x, const double *importance,
            const double *upper, uint8_t *packed) {
    if (!rows || !width || width%K || !x || !packed || (upper && !importance) ||
        rows > SIZE_MAX/sizeof(float)/width || width > SIZE_MAX/K/sizeof(double)) return 1;
    if (importance) {
        for (size_t j = 0; j < width; ++j) {
            if (!isfinite(importance[j]) || importance[j] <= 0) return 1;
            if (upper) {
                double diagonal = upper[j*K + j%K];
                if (!isfinite(diagonal) || diagonal <= 0) return 1;
            }
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        for (size_t j = 0; j < width; j += K) {
            if (pack_block(x, importance ? importance+j : NULL, upper ? upper+j*K : NULL,
                           packed)) return 1;
            x += K;
            packed += BYTES;
        }
    }
    return 0;
}

int sq_unpack(size_t blocks, const uint8_t *packed, float *x) {
    if (!blocks || !x || !packed || blocks > SIZE_MAX/K/sizeof(float)) return 1;
    for (size_t b = 0; b < blocks; ++b, packed += BYTES) {
        float d = sq_float(packed[0] | (packed[1] << 8));
        float dm = sq_float(packed[2] | (packed[3] << 8));
        if (!isfinite(d) || !isfinite(dm)) return 1;
        const uint8_t *f = packed + 4;
        for (int g = 0; g < 8; ++g) {
            int s = g < 4 ? f[g] & 63 : (f[g+4] & 15) + (f[g-4] >> 6)*16;
            int m = g < 4 ? f[g+4] & 63 : (f[g+4] >> 4) + (f[g] >> 6)*16;
            const uint8_t *q = packed + 16 + 32*(g/2);
            for (int i = 0; i < 32; ++i) {
                *x++ = (d*s)*((q[i] >> (4*(g%2))) & 15) - dm*m;
            }
        }
    }
    return 0;
}
