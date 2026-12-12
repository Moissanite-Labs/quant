// SPDX-License-Identifier: Apache-2.0
#ifndef SILIQ_HALF_H
#define SILIQ_HALF_H

#include <math.h>
#include <stdint.h>

/* Round directly from binary64, including ties and binary16 subnormals. */
static inline uint16_t sq_half(double x) {
    unsigned sign = signbit(x) ? 0x8000 : 0;
    x = fabs(x);
    if (x == 0) return sign;
    if (isnan(x)) return 0x7e00;
    if (x >= 65520) return sign | 0x7c00;
    int e;
    frexp(x, &e);
    int exponent = e > -13 ? e + 14 : 1;
    double scaled = ldexp(x, 25 - exponent);
    unsigned q = (unsigned) scaled;
    double r = scaled - q;
    q += r > 0.5 || (r == 0.5 && (q & 1));
    return sign | ((exponent - 1) * 1024u + q);
}

static inline float sq_float(uint16_t bits) {
    unsigned e = (bits >> 10) & 31;
    unsigned m = bits & 1023;
    float x = e == 31 ? (m ? NAN : INFINITY)
            : e ? ldexpf(1024 + m, (int) e - 25) : ldexpf(m, -24);
    return bits >> 15 ? -x : x;
}

#endif
