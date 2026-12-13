/* Integer verification of the rational fixtures in verify.py. */
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define REQUIRE(cond) do { if (!(cond)) { \
    fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #cond); \
    exit(EXIT_FAILURE); \
} } while (0)

_Static_assert(INT_MAX >= 2147483647, "requires at least 32-bit int");

static int sq(int x) { return x * x; }

/* Error coordinates in sixteenths. Regularised loss has denominator 4096. */
static int objective(int x, int y) {
    int loss = 16 * (sq(2*x + y) + sq(x + 3*y)) + sq(x) + sq(y);
    REQUIRE(loss == 81*x*x + 160*x*y + 161*y*y);
    return loss;
}

enum { JOINT, SINGLE, RTN, MATCHED, COUNT };
typedef struct { int loss, p, q, frozen, rollout; } Fit;

static void calibrate(int step, Fit best[COUNT]) {
    for (int k = 0; k < COUNT; ++k) best[k].loss = INT_MAX;
    for (int p = -32; p < 32; p += step) {
        for (int q = -32; q < 32; q += step) {
            int x = p - 5, y = q - 6, s = 2*x + y, t = x + 3*y;
            int ridge = sq(x) + sq(y);
            int scores[] = { objective(x, y), 16*sq(s) + ridge, ridge, 32*sq(s) + ridge };
            REQUIRE(p*s % 16 == 0);
            for (int k = 0; k < COUNT; ++k) {
                if (scores[k] < best[k].loss) {
                    best[k] = (Fit){scores[k], p, q, sq(s) + sq(t), sq(s) + sq(t + p*s/16)};
                }
            }
        }
    }
    REQUIRE(best[MATCHED].p == best[SINGLE].p && best[MATCHED].q == best[SINGLE].q);
    for (int k = SINGLE; k <= RTN; ++k) {
        REQUIRE(4*best[JOINT].frozen <= 3*best[k].frozen);
        REQUIRE(4*best[JOINT].rollout <= 3*best[k].rollout);
    }
}

/* Reject a negative coefficient even when the margins balance. */
static int peak(const int m[16]) {
    int high = 0, negative = 0;
    for (int i = 0; i < 4; ++i) {
        int row = 0, col = 0;
        for (int j = 0; j < 4; ++j) {
            negative |= m[4*i+j] < 0;
            row += m[4*i+j];
            col += m[4*j+i];
        }
        if (row > high) high = row;
        if (col > high) high = col;
    }
    return negative ? -1 : high;
}

static int projection(const int m[16], int denom) {
    int r[4] = {0}, c[4] = {0}, total = 0, fixed[16];
    for (int i = 0; i < 16; ++i) {
        r[i/4] += m[i];
        c[i%4] += m[i];
        total += m[i];
    }
    for (int i = 0; i < 16; ++i)
        fixed[i] = 16*m[i] - 4*(r[i/4] + c[i%4]) + total + 4*denom;
    int high = peak(m);
    REQUIRE(high > denom && peak(fixed) == 16*denom);
    for (int i = 0; i < 4; ++i) {
        int row = 0, col = 0;
        for (int j = 0; j < 4; ++j) {
            row += fixed[4*i+j];
            col += fixed[4*j+i];
        }
        REQUIRE(row == 16*denom && col == row);
    }
    return high;
}

static void mixers(int out[5]) {
    const int src[] = {3100,2936,2873,2973, 2960,3000,2961,2961,
                       2861,2973,3074,2974, 2961,2973,2974,2974};
    const int four[] = {301,254,254,215}, bf[] = {2398,2158,1846,1790};
    int int4[16], int6[16], bf16[16], codes[16];
    REQUIRE(peak(src) == 11882);
    for (int i = 0; i < 16; ++i) {
        int j = (i%4 + 4 - i/4) % 4;
        int4[i] = (four[j] + 21) / 43 * 43;
        int6[i] = (src[i] + 50) / 100 * 50;
        int unit = bf[j] >= 2048 ? 16 : 8;
        REQUIRE(bf[j] % unit != unit/2);
        bf16[i] = (bf[j] + unit/2) / unit * unit;
        codes[i] = (127*src[i] + 1550) / 3100;
    }
    out[0] = projection(int4, 1024);
    out[1] = projection(int6, 5941);
    out[2] = projection(bf16, 8192);
    /* Binary16 spacing here is 2^-19. The nearest scale overshoots. */
    int high = peak(codes), d = 11882*127;
    REQUIRE(high > 0);
    int nearest = (3100*524288 + d/2) / d;
    int safe = 524288/high;
    out[3] = high*nearest;
    out[4] = high*safe;
    REQUIRE(nearest == safe + 1 && out[3] > 524288 && out[4] <= 524288);
}

/* Bound the exact residual between integers in units of 1/(64 U).
   Outward rounding only encloses r. Every emitted code is unique.
   |q| <= 48, U = 2^40, d <= 128, all products fit in signed 64 bits. */
static int lock_step(int d, int bits) {
    const int64_t u = INT64_C(1) << 40;
    int64_t a = (int64_t)d - 1, n = (int64_t)d * (int64_t)d, b = a * a, step = INT64_C(256) >> bits;
    int64_t delta = u*step/2, drive = (n-b)*47*(u/n);
    int64_t q = 0, lo = 0, hi = 0;
    REQUIRE(drive < delta); /* naive first store is zero forever */
    REQUIRE(3*((n-b) + a*d-b) <= d*(n-b)); /* corrected cap <= naive cap/3 */
    for (int t = 1; t <= 3*d; ++t) {
        int64_t base = b*q*(u/n) + drive;
        lo = base + a*lo/d - 1;
        hi = base + a*hi/d + 1;
        REQUIRE(lo >= 0);
        q = (lo + delta)/(u*step)*step;
        REQUIRE(q <= 48);
        lo -= q*u;
        hi -= q*u;
        REQUIRE(-delta < lo && lo <= hi && hi < delta);
        int64_t limit = (d+a)*(47-q)*(u/d);
        if (-delta < limit && limit < delta) {
            REQUIRE(q == 48 && 3*llabs(q - 47) <= 47);
            return t;
        }
    }
    return 0;
}

static int head(int vh, int hk) {
    return vh % hk;
}

/* One case tests a legal candidate, a perturbed mixer, a residual update
   and a head tag. All shifts and checksum wraparound are unsigned. */
static uint32_t check_case(uint32_t z, Fit fits[2][COUNT]) {
    int grid = z & 1, step = 16 >> grid, mask = (64/step) - 1;
    int p = step*(int)((z >> 1) & mask) - 32, q = step*(int)((z >> 4) & mask) - 32;
    int gap = objective(p - 5, q - 6) - fits[grid][JOINT].loss;
    REQUIRE(gap >= 0);

    int x = (z >> 7) & 63, y = (z >> 13) & 63, mode = (z >> 19) & 3;
    int m[] = {x,64-x,y,64-y, 64-y,x,64-x,y, y,64-y,x,64-x, 64-x,y,64-y,x};
    if (mode == 1) ++m[0];
    if (mode == 2) { ++m[0]; --m[1]; } /* only the columns detect this */
    if (mode == 3) m[0] = -1;
    int high = peak(m);
    REQUIRE(high == (mode == 0 ? 128 : mode == 3 ? -1 : 129));

    int d = 64 << ((z >> 21) & 1), a = d-1, n = d*d;
    int b = a * ((z >> 22) & 1 ? a : d);
    int delta = (z >> 23) & 1 ? 8 : 2;
    int r = (int)((z >> 24) % (2*delta + 1)) - delta;
    int state = 2*delta*((int)((z >> 1) & 15) - 8);
    int truth = (int)((z >> 8) & 127) - 64;
    int drive = (n-b)*47;
    int raw = b*state + drive + a*d*r, exact = b*truth + drive;
    REQUIRE(raw - exact == b*(state + r - truth) + (a*d-b)*r);
    /* A disturbance of either sign leaves the geometric envelope invariant.
       Include both end points as well as an interior error. */
    int bound = d*delta;
    int prev = ((z >> 13) & 1) ? state - truth : (z & 8 ? bound : -bound);
    REQUIRE(abs(prev) <= bound && abs(b*prev - n*r) <= n*bound);

    int vh = (z >> 16) & 31, tag = head(vh, 16);
    REQUIRE(tag == (vh < 16 ? vh : vh-16));
    return (uint32_t)(gap + 257*high + raw - exact + tag);
}

static uint32_t sweep(uint32_t count, Fit fits[2][COUNT]) {
    uint32_t z = 1, digest = 0;
    for (uint32_t i = 0; i < count; ++i) {
        z = 1664525u*z + 1013904223u;
        digest = digest*16777619u ^ check_case(z, fits);
    }
    return digest;
}

int main(int argc, char **argv) {
    REQUIRE(argc == 1 || (argc == 2 && strcmp(argv[1], "--bench") == 0));
    Fit fits[2][COUNT];
    calibrate(16, fits[0]);
    calibrate(8, fits[1]);
    int mix[5], locks[4], mismatch = 0, contiguous = 0;
    mixers(mix);
    for (int i = 0; i < 4; ++i) {
        locks[i] = lock_step(64 << (i/2), 4 + 2*(i%2));
        REQUIRE(locks[i] > 0);
    }
    for (int vh = 0; vh < 32; ++vh) {
        int expected = vh < 16 ? vh : vh-16;
        mismatch += head(vh, 16) != expected;
        contiguous += vh/2 != expected;
    }
    REQUIRE(mismatch == 0 && contiguous == 30);
    printf("{\"frozen\":[%d,%d,%d,%d,%d,%d],\"heads\":[%d,%d],",
           fits[0][0].frozen, fits[0][1].frozen, fits[0][2].frozen,
           fits[1][0].frozen, fits[1][1].frozen, fits[1][2].frozen, mismatch, contiguous);
    printf("\"locks\":[%d,%d,%d,%d],\"margins\":[%d,%d,%d,%d,%d],",
           locks[0], locks[1], locks[2], locks[3], mix[0], mix[1], mix[2], mix[3], mix[4]);
    printf("\"rollout\":[%d,%d,%d,%d,%d,%d],\"sweep\":%" PRIu32 "}\n",
           fits[0][0].rollout, fits[0][1].rollout, fits[0][2].rollout,
           fits[1][0].rollout, fits[1][1].rollout, fits[1][2].rollout, sweep(4096, fits));
    if (argc == 2) {
        struct timespec start, end;
        uint32_t count = 1u << 24;
        REQUIRE(timespec_get(&start, TIME_UTC) == TIME_UTC);
        uint32_t digest = sweep(count, fits);
        REQUIRE(timespec_get(&end, TIME_UTC) == TIME_UTC);
        double seconds = (end.tv_sec-start.tv_sec) + (end.tv_nsec-start.tv_nsec)*1e-9;
        REQUIRE(seconds > 0);
        fprintf(stderr, "%" PRIu32 " cases, %.6f s, %.0f cases/s, checksum %" PRIu32 "\n",
                count, seconds, count/seconds, digest);
        REQUIRE(count/seconds >= 20000000);
    }
    return 0;
}
