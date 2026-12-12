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
int sq_factor_n(int n, const double *h, double shift, double *u) {
    if ((n != K && n != 32) || !h || !u || !isfinite(shift) || shift < 0) return 1;
    memset(u, 0, n*n*sizeof(*u));
    for (int i = n-1; i >= 0; --i) {
        for (int j = n-1; j >= i; --j) {
            double v = h[i*n+j] + (i == j ? shift : 0);
            for (int k = j+1; k < n; ++k) v -= u[i*n+k]*u[j*n+k];
            if (i == j) {
                if (!(v > 0) || !isfinite(v)) return 1;
                u[i*n+i] = sqrt(v);
            } else {
                u[i*n+j] = v/u[j*n+j];
            }
        }
    }
    for (int i = n-1; i >= 0; --i) {
        for (int j = n-1; j > i; --j) {
            double v = 0;
            for (int k = i+1; k <= j; ++k) v -= u[i*n+k]*u[k*n+j];
            u[i*n+j] = v/u[i*n+i];
            if (!isfinite(u[i*n+j])) return 1;
        }
        u[i*n+i] = 1/u[i*n+i];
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

/* s and m are the stored six-bit fields. Q4_0 uses s=1, m=0, signed
 * codes and a signed d. All candidates use the actual binary16 factors. */
typedef struct {
    double d, dm;
    int s[8], m[8], q[K];
} grid;

static double half(double x) { return sq_float(sq_half(x)); }

static void put_half(uint8_t *out, double x) {
    uint16_t v = sq_half(x);
    out[0] = (uint8_t) v;
    out[1] = v >> 8;
}

static float peak32(const float *x) {
    float peak = 0;
    for (int i = 0; i < 32; ++i)
        if (fabsf(x[i]) > fabsf(peak)) peak = x[i];
    return peak;
}

static int signed_code(double x, double d) {
    return d ? nearest(x/d + 8, 15) - 8 : 0;
}

static double decode(const grid *p, int i) {
    return (float) (p->d*p->s[i/32]*p->q[i] - p->dm*p->m[i/32]);
}

static int snap(int n, const float *x, const double *u, grid *p) {
    double work[K];
    for (int i = 0; i < n; ++i) work[i] = x[i];
    for (int i = 0; i < n; ++i) {
        p->q[i] = n == 32 ? signed_code(work[i], p->d)
                          : code(work[i], p->d*p->s[i/32], p->dm*p->m[i/32]);
        if (u) {
            double error = (work[i] - decode(p, i))/u[i*n+i];
            if (!isfinite(error)) return 1;
            for (int j = i+1; j < n; ++j) work[j] -= error*u[i*n+j];
        }
    }
    return 0;
}

/* For a trial range, hold the integer assignments fixed, solve the weighted
 * two-parameter normal equations, and constrain the intercept to be <= 0.
 * Include min/max itself so flat groups and singular fits are well-defined. */
static void fit_group(const float *x, const double *w, double *s, double *m) {
    double sw = 0, sx = 0, best = DBL_MAX, base = *s, offset = *m;
    if (!base) return;
    for (int i = 0; i < 32; ++i) {
        sw += w[i];
        sx += w[i]*x[i];
    }
    for (int t = -5; t <= 11; ++t) {
        double trial = base*15/(15 + 0.2*t);
        double sq = 0, sqq = 0, sxq = 0;
        for (int i = 0; i < 32; ++i) {
            int q = code(x[i], trial, offset);
            sq += w[i]*q;
            sqq += w[i]*q*q;
            sxq += w[i]*q*x[i];
        }
        double det = sw*sqq - sq*sq;
        double step = base, bias = offset;
        if (t != -5 && det > 0) {
            step = (sw*sxq - sq*sx)/det;
            bias = (sq*sxq - sqq*sx)/det;
            if (bias < 0) {
                bias = 0;
                step = sxq/sqq;
            }
            /* A clipped least-squares range can overflow an otherwise
             * representable block. Keep the min/max fallback in that case. */
            if (!(step > 0) || step >= 65520.0*63 || bias >= 65520.0*63) continue;
        }
        double loss = 0;
        for (int i = 0; i < 32; ++i) {
            double e = x[i] - (step*code(x[i], step, bias) - bias);
            loss += w[i]*e*e;
        }
        if (loss < best) {
            best = loss;
            *s = step;
            *m = bias;
        }
    }
}

/* w=NULL gives the min/max grid. The legacy path searches fields only. */
static int fit_k(const float *x, const double *w, int legacy, grid *p) {
    double step[8], bias[8], max_d = 0, max_m = 0;
    for (int g = 0; g < 8; ++g) {
        double lo = 0, hi = x[32*g];
        for (int i = 32*g; i < 32*g+32; ++i) {
            if (x[i] < lo) lo = x[i];
            if (x[i] > hi) hi = x[i];
        }
        step[g] = (hi-lo)/15;
        bias[g] = -lo;
        if (w && !legacy) fit_group(x + 32*g, w + 32*g, step+g, bias+g);
        if (step[g] > max_d) max_d = step[g];
        if (bias[g] > max_m) max_m = bias[g];
    }
    p->d = half(max_d/63);
    p->dm = half(max_m/63);
    if (!isfinite(p->d) || !isfinite(p->dm)) return 1;
    for (int g = 0; g < 8; ++g) {
        p->s[g] = p->d ? nearest(step[g]/p->d, 63) : 0;
        p->m[g] = p->dm ? nearest(bias[g]/p->dm, 63) : 0;
        if (w) refine(x + 32*g, w + 32*g, p->d, p->dm, p->s+g, p->m+g);
    }
    return 0;
}

static int fit_0(const float *x, const double *w, grid *p) {
    float d = peak32(x)/-8;
    p->s[0] = 1;
    p->d = half(d);
    if (!isfinite(p->d)) return 1;
    if (!w) {
        /* Match GGML's reference RTN, including binary32 intermediates. */
        int tiny = d && fabsf(d) <= 0x1p-128f;
        float inv = d && !tiny ? 1/d : 0;
        for (int i = 0; i < 32; ++i) {
            int q = tiny ? 0 : (int) (x[i]*inv + 8.5f);
            p->q[i] = (q > 15 ? 15 : q) - 8;
        }
        return 0;
    }
    double best = DBL_MAX;
    for (int t = -42; t <= 42; ++t) {
        if (t > -26 && t < 26) continue;
        double trial = (double) d*32/t;
        double qq = 0, xq = 0;
        for (int i = 0; i < 32; ++i) {
            int q = signed_code(x[i], trial);
            qq += w[i]*q*q;
            xq += w[i]*q*x[i];
        }
        double step = half(qq ? xq/qq : d);
        if (!isfinite(step)) continue;
        double loss = 0;
        for (int i = 0; i < 32; ++i) {
            double e = x[i] - step*signed_code(x[i], step);
            loss += w[i]*e*e;
        }
        if (loss < best) {
            best = loss;
            p->d = step;
        }
    }
    return 0;
}

/* Using rows of the symmetric H keeps the inner loop contiguous. */
static void product(int n, const double *h, const double *w, const double *x, double *y) {
    if (!h) {
        for (int i = 0; i < n; ++i) y[i] = w[i]*x[i];
        return;
    }
    memset(y, 0, n*sizeof(*y));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) y[j] += x[i]*h[i*n+j];
}

static double loss(int n, const float *x, const double *w, const double *h, const grid *p) {
    double e[K] = {0}, y[K], total = 0;
    for (int i = 0; i < n; ++i) e[i] = x[i] - decode(p, i);
    product(n, h, w, e, y);
    for (int i = 0; i < n; ++i) total += e[i]*y[i];
    return total;
}

/* Fixed codes give columns a=s*q, b=-m. Solve for d,dmin in the
 * actual metric (diagonal during initialization, dense during refinement).
 * A singular system can still improve one factor with the other fixed. */
static void refit(int n, const float *x, const double *w, const double *h, grid *p) {
    double a[K] = {0}, b[K] = {0}, ha[K], hb[K];
    double aa = 0, ab = 0, bb = 0, ax = 0, bx = 0;
    for (int i = 0; i < n; ++i) {
        a[i] = p->s[i/32]*p->q[i];
        b[i] = -p->m[i/32];
    }
    product(n, h, w, a, ha);
    if (n == K) product(n, h, w, b, hb);
    for (int i = 0; i < n; ++i) {
        aa += a[i]*ha[i];
        ax += x[i]*ha[i];
        if (n == K) {
            ab += b[i]*ha[i];
            bb += b[i]*hb[i];
            bx += x[i]*hb[i];
        }
    }
    double det = aa*bb - ab*ab;
    double d = p->d, dm = p->dm;
    if (det > 0) {
        d = (ax*bb - bx*ab)/det;
        dm = (bx*aa - ax*ab)/det;
    } else if (aa > 0) d = (ax - ab*dm)/aa;
    else if (bb > 0) dm = bx/bb;
    if ((n == 32 || d >= 0) && dm >= 0 && fabs(d) < 65520 && dm < 65520) {
        p->d = half(d);
        p->dm = half(dm);
    }
    if (n == K) {
        for (int g = 0; g < 8; ++g)
            refine(x+32*g, w+32*g, p->d, p->dm, p->s+g, p->m+g);
    }
}

/* With all other codes fixed the conditional optimum is at q_i + (He)_i/H_ii
 * in weight space. Update He incrementally, then rescore the complete block. */
static void sweep(int n, const float *x, const double *h, grid *p) {
    double e[K] = {0}, y[K];
    for (int i = 0; i < n; ++i) e[i] = x[i] - decode(p, i);
    product(n, h, NULL, e, y);
    for (int i = n-1; i >= 0; --i) {
        double before = decode(p, i), v = before + y[i]/h[i*n+i];
        p->q[i] = n == 32 ? signed_code(v, p->d)
                          : code(v, p->d*p->s[i/32], p->dm*p->m[i/32]);
        double change = before - decode(p, i);
        if (change)
            for (int j = 0; j < n; ++j) y[j] += change*h[i*n+j];
    }
}

static int consider(int n, const float *x, const double *w, const double *h,
                    const grid *trial, grid *best, double *cost) {
    double value = loss(n, x, w, h, trial);
    if (!isfinite(value)) return 1;
    if (value < *cost) {
        *cost = value;
        *best = *trial;
    }
    return 0;
}

static int optimize(int n, const float *x, const double *w, const double *u,
                    const double *h, enum sq_mode mode, int passes, grid *best) {
    grid trial = {0};
    double cost = DBL_MAX;
    for (int i = 0; i < n; ++i) if (!isfinite(x[i])) return 1;
    if (!w || mode == SQ_CHOLESKY || mode == SQ_LEGACY) {
        if (n == 32) {
            if (fit_0(x, NULL, best)) return 1;
            return u ? snap(n, x, u, best) : 0;
        }
        return fit_k(x, mode == SQ_LEGACY ? w : NULL, 1, best) || snap(n, x, u, best);
    }
    if (n == K ? fit_k(x, w, 0, best) : fit_0(x, w, best)) return 1;
    if (snap(n, x, NULL, best)) return 1;
    cost = loss(n, x, w, NULL, best);
    if (!isfinite(cost)) return 1;
    if (n == K) {
        trial = *best;
        refit(n, x, w, NULL, &trial);
        if (snap(n, x, NULL, &trial) || consider(n, x, w, NULL, &trial, best, &cost)) return 1;
    }
    if (!u) return 0;

    /* Keep the weighted nearest grid and both feedback candidates eligible,
     * even when clipping makes greedy compensation increase the true loss. */
    cost = loss(n, x, w, h, best);
    if (!isfinite(cost)) return 1;
    trial = *best;
    if (snap(n, x, u, &trial) || consider(n, x, w, h, &trial, best, &cost)) return 1;
    if (n == K ? fit_k(x, NULL, 0, &trial) : fit_0(x, NULL, &trial)) return 1;
    if (snap(n, x, u, &trial) || consider(n, x, w, h, &trial, best, &cost)) return 1;
    for (int pass = 0; pass < passes; ++pass) {
        trial = *best;
        refit(n, x, w, h, &trial);
        if (snap(n, x, u, &trial) || consider(n, x, w, h, &trial, best, &cost)) return 1;
        trial = *best;
        sweep(n, x, h, &trial);
        if (consider(n, x, w, h, &trial, best, &cost)) return 1;
    }
    return 0;
}

static void store(int n, const grid *p, uint8_t *out) {
    put_half(out, p->d);
    if (n == 32) {
        for (int i = 0; i < 16; ++i) out[i+2] = (p->q[i]+8) | ((p->q[i+16]+8) << 4);
        return;
    }
    put_half(out + 2, p->dm);
    uint8_t *f = out + 4;
    for (int g = 0; g < 4; ++g) {
        f[g] = p->s[g] | ((p->s[g+4] >> 4) << 6);
        f[g+4] = p->m[g] | ((p->m[g+4] >> 4) << 6);
        f[g+8] = (p->s[g+4] & 15) | ((p->m[g+4] & 15) << 4);
    }
    out += 16;
    for (int i = 0; i < K; i += 64)
        for (int j = 0; j < 32; ++j) *out++ = p->q[i+j] | (p->q[i+j+32] << 4);
}

int sq_pack_q4(int n, size_t rows, size_t width, const float *x, const double *w,
               const double *u, const double *h, enum sq_mode mode, int passes, uint8_t *packed) {
    if ((n != 32 && n != K) || !rows || !width || width%n || !x || !packed ||
        mode < SQ_WEIGHTED || mode > SQ_LEGACY || passes < 0 || passes > 2 ||
        (mode == SQ_LEGACY && n != K) || (u && !w) || (h && !u) ||
        (mode == SQ_DIAGONAL && u) || (mode == SQ_CHOLESKY && w && !u) ||
        (mode == SQ_WEIGHTED && u && !h) ||
        rows > SIZE_MAX/sizeof(float)/width || width > SIZE_MAX/n/sizeof(double)) return 1;
    if (w) {
        for (size_t i = 0; i < width; ++i) {
            if (!(w[i] > 0) || !isfinite(w[i])) return 1;
            if (u && !(u[i*n+i%n] > 0)) return 1;
            if (h && !(h[i*n+i%n] > 0)) return 1;
        }
        if (u) {
            for (size_t i = 0; i < width*n; ++i)
                if (!isfinite(u[i]) || (h && !isfinite(h[i]))) return 1;
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        for (size_t j = 0; j < width; j += n) {
            grid best = {0};
            if (optimize(n, x, w ? w+j : NULL, u ? u+j*n : NULL, h ? h+j*n : NULL,
                         mode, passes, &best)) return 1;
            store(n, &best, packed);
            x += n;
            packed += n == K ? BYTES : 18;
        }
    }
    return 0;
}

int sq_factor(const double *h, double shift, double *u) {
    return sq_factor_n(K, h, shift, u);
}

int sq_pack(size_t rows, size_t width, const float *x, const double *w,
            const double *u, uint8_t *packed) {
    return sq_pack_q4(K, rows, width, x, w, u, NULL, SQ_LEGACY, 0, packed);
}

int sq_pack_q8(size_t blocks, const float *x, uint8_t *out) {
    if (!blocks || blocks > SIZE_MAX/32/sizeof(float) || !x || !out) return 1;
    for (size_t b = 0; b < blocks; ++b, x += 32, out += 34) {
        float d = fabsf(peak32(x))/127;
        if (!isfinite(half(d))) return 1;
        put_half(out, d);
        float inv = d > 0x1p-128f ? 1/d : 0;
        for (int i = 0; i < 32; ++i) {
            if (!isfinite(x[i])) return 1;
            out[i+2] = (uint8_t) (int) roundf(x[i]*inv);
        }
    }
    return 0;
}

int sq_unpack_q40(size_t blocks, const uint8_t *packed, float *x) {
    if (!blocks || !x || !packed || blocks > SIZE_MAX/32/sizeof(float)) return 1;
    for (size_t b = 0; b < blocks; ++b, packed += 18, x += 32) {
        float d = sq_float(packed[0] | (packed[1] << 8));
        if (!isfinite(d)) return 1;
        for (int i = 0; i < 16; ++i) {
            x[i] = d*((packed[i+2] & 15) - 8);
            x[i+16] = d*((packed[i+2] >> 4) - 8);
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
