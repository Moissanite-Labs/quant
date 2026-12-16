// SPDX-License-Identifier: Apache-2.0
#include "zolotarev_white.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_LAPACK
#ifdef SCIPY_BLAS
/* LP64 Linux SciPy wheels ship the C ABI with prefixed symbols. */
#define LAPACKE_dpotrf scipy_LAPACKE_dpotrf
#define LAPACKE_dpotri scipy_LAPACKE_dpotri
#define LAPACKE_dsyevd scipy_LAPACKE_dsyevd
#define cblas_dgemm scipy_cblas_dgemm
enum { CblasRowMajor = 101, CblasNoTrans = 111, CblasTrans = 112,
       LAPACK_COL_MAJOR = 102 };
extern int LAPACKE_dpotrf(int, char, int, double *, int);
extern int LAPACKE_dpotri(int, char, int, double *, int);
extern int LAPACKE_dsyevd(int, char, char, int, double *, int, double *);
extern void cblas_dgemm(int, int, int, int, int, int, double, const double *,
                       int, const double *, int, double, double *, int);
#else
#include <cblas.h>
#include <lapacke.h>
#endif
#endif

_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53, "requires binary64");

typedef struct {
    int r;
    double pole[5], residue[5];
} rational;

/* Jacobi amplitude at u = (i / degree) K(sqrt(1-ell^2)).
 * Seeding the AGM with the complementary modulus avoids 1-k^2. */
static double amplitude(double ell, int i, int degree) {
    double a = 1, b = ell, t[32];
    int depth = 0;
    while (a-b > 2*DBL_EPSILON*a) {
        if (depth == 32) return NAN;
        t[depth++] = (a-b)/(a+b);
        double mean = (a+b)/2;
        b = sqrt(a*b);
        a = mean;
    }
    double phi = ldexp(acos(-1.0)*i/degree, depth-1);
    while (depth) phi = (phi + asin(t[--depth]*sin(phi)))/2;
    return phi;
}

static double sign_map(const rational *map, double x) {
    double sum = 0;
    for (int j = 0; j < map->r; ++j)
        sum += map->residue[j] / (x*x + map->pole[j]);
    return x*sum;
}

/* Interlaced poles and zeros of the even Zolotarev sign map. Track
 * the positive image interval for the next coupled iteration. */
static int make_map(int degree, double *lo, double *hi, rational *map) {
    double ell = *lo / *hi, c[10], peak = 0;
    map->r = degree/2;
    for (int i = 1; i <= map->r; ++i) {
        double phi = amplitude(ell, i, degree);
        double sn = sin(phi), cn = cos(phi);
        double t = ell*sn/cn;
        c[i] = t*t;
        if (i < map->r) c[degree-i] = ell*ell/c[i];
        if (i == 1) peak = ell/hypot(cn, ell*sn);
    }
    for (int j = 0; j < map->r; ++j) {
        double p = c[2*j+1], w = 1;
        for (int k = 2; k < degree; k += 2) w *= c[k]-p;
        for (int k = 1; k < degree; k += 2)
            if (k != 2*j+1) w /= c[k]-p;
        if (!(p > 0 && w > 0 && isfinite(w))) return 1;
        map->pole[j] = p;
        map->residue[j] = w;
    }
    double low = sign_map(map, ell);
    double scale = 2 / (low + sign_map(map, peak));
    if (!(scale > 0 && isfinite(scale))) return 1;
    for (int j = 0; j < map->r; ++j) {
        map->pole[j] *= *hi * *hi;
        map->residue[j] *= scale * *hi;
    }
    *lo = fmin(1, scale*low);
    *hi = 2-*lo;
    return 0;
}

static void product(int n, const double *a, const double *b, double *out) {
#ifdef USE_LAPACK
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n,n,n,
                1, a,n, b,n, 0, out,n);
#else
    memset(out, 0, (size_t)n*n*sizeof(*out));
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < n; ++j) out[i*n+j] += a[i*n+k]*b[k*n+j];
#endif
}

/* Overwrite lower triangle with inverse. In Fortran layout this is upper. */
static int cholesky_inverse(int n, double *a) {
#ifdef USE_LAPACK
    return LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'U', n, a, n) ||
           LAPACKE_dpotri(LAPACK_COL_MAJOR, 'U', n, a, n);
#else
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double v = a[i*n+j];
            for (int k = 0; k < j; ++k) v -= a[i*n+k]*a[j*n+k];
            if (i == j) {
                if (!(v > 0)) return 1;
                a[i*n+i] = sqrt(v);
            } else {
                a[i*n+j] = v/a[j*n+j];
            }
        }
    }
    /* L below the diagonal, U=L^-T above, followed by U U^T. */
    for (int i = n-1; i >= 0; --i) {
        a[i*n+i] = 1/a[i*n+i];
        for (int j = i+1; j < n; ++j) {
            double v = 0;
            for (int k = i+1; k <= j; ++k) v -= a[k*n+i]*a[k*n+j];
            a[i*n+j] = v*a[i*n+i];
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            double v = 0;
            for (int k = i; k < n; ++k) v += a[i*n+k]*a[j*n+k];
            a[i*n+j] = v;
        }
    return 0;
#endif
}

static int fractions(int n, const rational *map, const double *g,
                     double *d, double *shifted) {
    memset(d, 0, (size_t)n*n*sizeof(*d));
    for (int j = 0; j < map->r; ++j) {
        memcpy(shifted, g, (size_t)n*n*sizeof(*g));
        for (int i = 0; i < n; ++i) shifted[i*n+i] += map->pole[j];
        if (cholesky_inverse(n, shifted)) return 1;
        for (int row = 0; row < n; ++row)
            for (int col = 0; col <= row; ++col) {
                int p = row*n+col;
                d[p] += map->residue[j]*shifted[p];
            }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j) d[j*n+i] = d[i*n+j];
    return 0;
}

static int symmetric(int n, const double *h) {
    if (!h || n < 1 || n > 256) return 0;
    for (int i = 0; i < n; ++i) {
        if (!(h[i*n+i] > 0 && isfinite(h[i*n+i]))) return 0;
        for (int j = 0; j < i; ++j)
            if (!isfinite(h[i*n+j]) || h[i*n+j] != h[j*n+i]) return 0;
    }
    return 1;
}

static int finish(int n, double *x, double scale) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            double v = (x[i*n+j]*0.5 + x[j*n+i]*0.5)*scale;
            if (!isfinite(v)) return 1;
            x[i*n+j] = x[j*n+i] = v;
        }
    return 0;
}

/* Coupled iteration. Z_0=I makes G_0=Y_0 and Z_1=D_0. The polynomial
 * controls use exactly the same products and final symmetrization. */
static int coupled(int n, const double *h, double hi, int steps,
                   const rational *maps, const double *poly, double *z, double *root) {
    if (!z || !(hi > 0 && isfinite(hi)) || !symmetric(n, h)) return 1;
    int area = n*n;
    size_t bytes = area*sizeof(*z);
    double *scratch = malloc(4*bytes);
    if (!scratch) return 1;
    double *y = scratch, *g = y+area, *d = g+area, *tmp = d+area;
    int rc = 1;
    for (int i = 0; i < area; ++i) y[i] = h[i]/hi;
    for (int k = 0; k < steps; ++k) {
        if (k) product(n, z, y, g);
        else memcpy(g, y, bytes);
        if (maps) {
            if (fractions(n, maps+k, g, d, tmp)) goto done;
        } else {
            const double *p = poly+3*k;
            if (p[2] != 0) product(n, g, g, tmp);
            for (int i = 0; i < area; ++i)
                d[i] = p[1]*g[i] + (p[2] != 0 ? p[2]*tmp[i] : 0);
            for (int i = 0; i < n; ++i) d[i*n+i] += p[0];
        }
        if (k) {
            product(n, d, z, tmp);
            memcpy(z, tmp, bytes);
        } else {
            memcpy(z, d, bytes);
        }
        if (k+1 < steps) {
            product(n, y, d, tmp);
            double *swap = tmp;
            tmp = y;
            y = swap;
        } else if (root) {
            product(n, y, d, root);
        }
    }
    rc = finish(n, z, 1/sqrt(hi)) || (root && finish(n, root, sqrt(hi)));
done:
    free(scratch);
    return rc;
}

int sq_white(int n, const double *h, double lo, double hi, int degree,
             int steps, double *inv, double *root) {
    if (degree < 2 || degree > 10 || degree%2 || steps < 1 || steps > 2 ||
        !(0 < lo && lo <= hi && isfinite(hi))) return 1;
    rational maps[2];
    double lower = sqrt(lo/hi), upper = 1;
    if (lower == 0) return 1;
    for (int i = 0; i < steps; ++i)
        if (make_map(degree, &lower, &upper, maps+i)) return 1;
    return coupled(n, h, hi, steps, maps, NULL, inv, root);
}

int sq_white_poly(int n, const double *h, double hi, int steps,
                  const double *coeff, double *inv) {
    if (!coeff || steps < 1 || steps > 64) return 1;
    return coupled(n, h, hi, steps, NULL, coeff, inv, NULL);
}

#ifdef USE_LAPACK
int sq_white_eigh(int n, const double *h, double *eig, double *inv, double *root) {
    if (!inv || !eig || !symmetric(n, h)) return 1;
    double *q = malloc(2*n*n*sizeof(*q));
    if (!q) return 1;
    double *tmp = q+n*n;
    memcpy(q, h, n*n*sizeof(*q));
    int rc = LAPACKE_dsyevd(LAPACK_COL_MAJOR, 'V', 'U', n, q, n, eig);
    if (!rc && !(eig[0] > 0)) rc = 1;
    for (int pass = 0; !rc && pass <= (root != NULL); ++pass) {
        for (int i = 0; i < n; ++i) {
            double s = pass ? sqrt(eig[i]) : 1/sqrt(eig[i]);
            for (int j = 0; j < n; ++j) tmp[i*n+j] = s*q[i*n+j];
        }
        double *out = pass ? root : inv;
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n,n,n,
                    1, q,n, tmp,n, 0, out,n);
        rc = finish(n, out, 1);
    }
    free(q);
    return rc;
}
#endif

#ifdef BRAID_WHITE_TEST
int main(void) {
    const double h[9] = {2,1,0, 1,2,0, 0,0,4}, p[3] = {1.5,-0.5,0};
    double z[9], y[9], tmp[9];
    for (int d = 2; d <= 10; d += 2)
        if (sq_white(3,h,1,4,d,2,z,y)) return 1;
    product(3,z,y,tmp);
    for (int i = 0; i < 9; ++i)
        if (fabs(tmp[i]-(i%4 == 0)) > 1e-12) return 1;
#ifdef USE_LAPACK
    double eig[3];
    if (sq_white_eigh(3,h,eig,z,y)) return 1;
#endif
    return sq_white_poly(3,h,4,1,p,z);
}
#endif
