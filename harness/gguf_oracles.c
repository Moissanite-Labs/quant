// SPDX-License-Identifier: Apache-2.0
// CPU distortion references. Each codec spends 144 bytes on 256 weights.
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../siliquant/gguf/half.h"

enum { SQ4_E8Y, PRQ, E2M1 };
_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24, "requires binary32");

static uint32_t prmt(uint32_t a, uint32_t b, uint32_t selectors) {
    uint64_t sources = ((uint64_t)b << 32) | a;
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i, selectors >>= 4) {
        uint32_t byte = (sources >> (8 * (selectors & 7))) & 255;
        if (selectors & 8) byte = (byte >> 7) * 255;
        out |= byte << (8 * i);
    }
    return out;
}

// Five PTX operations per four nibbles with constants resident in registers.
// Sign-replicating PRMT selects bytes 0,4,1,5 to spread bits 3,7,11,15.
uint32_t sq_fp4x4(uint32_t word) {
    uint32_t idx = word & 0x7777;
    uint32_t mag = prmt(0x3c383000, 0x4c484440, idx);
    uint32_t even = word << 4;
    uint32_t signs = prmt(even, word, 0xd9c8);
    return mag | (signs & 0x80808080u);  // lop3.b32, LUT 0xf8
}

// Only signed zeros and normal E4M3 values occur here.
static float widen(uint8_t byte) {
    uint32_t m = byte & 127;
    uint32_t bits = m ? (m + (127 - 7) * 8) << 20 : 0;
    bits |= (uint32_t)(byte & 128) << 24;
    float x;
    memcpy(&x, &bits, 4);
    return x;
}

// The nonlinear grid is g(t) = 5t/(9-4|t|) at t = ±(2k+1)/15.
typedef struct { int p, q; } ratio;
static const ratio prq[8] = {
    {5,131}, {15,123}, {25,115}, {35,107}, {45,99}, {55,91}, {65,83}, {75,75}
};
static const ratio fp4[8] = {
    {0,1}, {1,2}, {1,1}, {3,2}, {2,1}, {3,1}, {4,1}, {6,1}
};

static float level(double d, ratio r) {
    return (float)(d * r.p / r.q);
}

static int nearest(const ratio *lut, double d, double x) {
    // All cross products fit exactly in binary64 for binary32 x and binary16 d.
    int k = 0;
    for (int stride = 4; stride; stride /= 2) {
        int hi = k + stride;
        ratio a = lut[hi - 1], b = lut[hi];
        double left = x * (2 * a.q * b.q);
        double right = d * (a.p * b.q + b.p * a.q);
        if (left > right || (left == right && !(hi & 1))) k = hi;
    }
    return k;
}

static void pack_nibbles(uint8_t *out, const uint8_t *codes, int n) {
    for (int i = 0; i < n; i += 2) out[i/2] = codes[i] | (codes[i+1] << 4);
}

// All three encoders search ranges from 75% to 125% of each group's peak.
// Score only realizable scales, after rounding them onto the wire.
static int pack_scalar(unsigned kind, const float *x, uint8_t *out) {
    const ratio *lut = kind == PRQ ? prq : fp4;
    double peak = 0, best = DBL_MAX;
    for (int i = 0; i < 32; ++i) peak = fmax(peak, fabs(x[i]));
    for (int j = 24; j <= 40; ++j) {
        double raw = peak * j / (32 * (kind == PRQ ? 1 : 6));
        if (raw > 65504) continue;
        uint16_t h = sq_half(raw);
        double d = sq_float(h), loss = 0;
        uint8_t codes[32];
        for (int i = 0; i < 32; ++i) {
            double value = fabs(x[i]);
            int k = nearest(lut, d, value);
            codes[i] = k | (signbit(x[i]) ? 8 : 0);
            double diff = value - level(d, lut[k]);
            loss += diff * diff;
        }
        if (loss < best) {
            best = loss;
            out[0] = h & 255;
            out[1] = h >> 8;
            pack_nibbles(out + 2, codes, 32);
        }
    }
    return best == DBL_MAX;
}

static int unpack_scalar(unsigned kind, const uint8_t *src, float *x) {
    float d = sq_float(src[0] | (src[1] << 8));
    if (!isfinite(d) || d < 0) return 1;
    src += 2;
    for (int i = 0; i < 32; i += 4, src += 2) {
        uint32_t word = src[0] | (src[1] << 8);
        if (kind == E2M1) {
            uint32_t bytes = sq_fp4x4(word);
            for (int k = 0; k < 4; ++k) x[i+k] = d * widen(bytes >> (8*k));
        } else {
            for (int k = 0; k < 4; ++k, word >>= 4)
                x[i+k] = level((word & 8) ? -d : d, prq[word & 7]);
        }
    }
    return 0;
}

static void h8(double *v) {
    for (int s = 1; s < 8; s *= 2) {
        for (int i = 0; i < 8; ++i) {
            if (i & s) continue;
            double a = v[i], b = v[i+s];
            v[i] = a + b;
            v[i+s] = a - b;
        }
    }
    for (int i = 0; i < 8; ++i) v[i] *= sqrt(0.125);
}

// Closest bounded D8 point in a fixed coset. If the rounded sum is odd,
// the cheapest admissible one-step change is optimal by separability.
static double coset(const double *x, double step, int c, uint8_t *codes) {
    int sum = 0, repair = 0, delta = 0;
    double loss = 0, penalty = DBL_MAX;
    for (int i = 0; i < 8; ++i) {
        double z = (x[i] / step + 17 - c) * 0.5;
        int n = z <= 0 ? 0 : z >= 15 ? 15 : (int)z;
        codes[i] = n;
        sum += n;
        double r = x[i] - (2*n + c - 16) * step;
        loss += r * r;
        int dir = n == 0 || (n < 15 && r > 0) ? 1 : -1;
        double extra = 4 * step * (step - dir * r);
        if (extra < penalty) {
            penalty = extra;
            repair = i;
            delta = dir;
        }
    }
    if (sum & 1) {
        codes[repair] += delta;
        loss += penalty;
    }
    return loss;
}

static float e8_step(float d, int s) {
    return s ? fmaxf((d * s / 255.0f) / 15.5f, 1e-12f) : 0;
}

static int pack_e8(const float *x, uint8_t *out) {
    double v[256], peak[8] = {0}, maximum = 0;
    for (int i = 0; i < 256; ++i) v[i] = x[i];
    for (int i = 0; i < 256; i += 8) h8(v + i);
    for (int i = 0; i < 256; ++i) {
        peak[i/32] = fmax(peak[i/32], fabs(v[i]));
        maximum = fmax(maximum, peak[i/32]);
    }
    if (1.25 * maximum > FLT_MAX / 255.0) return 1;
    float d = (float)(1.25 * maximum);
    uint32_t bits;
    memcpy(&bits, &d, 4);
    memset(out, 0, 144);
    for (int i = 0; i < 4; ++i) out[i] = bits >> (8*i);
    for (int g = 0; g < 8; ++g) {
        if (!peak[g] || !d) continue;
        double best = DBL_MAX;
        int prev = 0;
        for (int j = 24; j <= 40; ++j) {
            int s = (int)(peak[g] * j * 255 / (32.0 * d) + 0.5);
            if (s < 1) s = 1;
            if (s > 255) s = 255;
            if (s == prev) continue;
            prev = s;
            double step = e8_step(d, s), loss = 0;
            uint8_t mask = 0, codes[32];
            for (int k = 0; k < 4; ++k) {
                const double *u = v + 32*g + 8*k;
                uint8_t n[2][8];
                double even = coset(u, step, 0, n[0]);
                double odd = coset(u, step, 1, n[1]);
                int bit = odd < even;
                loss += bit ? odd : even;
                mask |= bit << k;
                memcpy(codes + 8*k, n[bit], 8);
            }
            if (loss < best) {
                best = loss;
                out[4+g] = s;
                int shift = 4 * (g & 1);
                uint8_t *dst = out + 12 + g/2;
                *dst = (*dst & ~(15 << shift)) | (mask << shift);
                pack_nibbles(out + 16 + 16*g, codes, 32);
            }
        }
    }
    return 0;
}

static int unpack_e8(const uint8_t *src, float *x) {
    uint32_t bits = 0;
    for (int i = 0; i < 4; ++i) bits |= (uint32_t)src[i] << (8*i);
    float d;
    memcpy(&d, &bits, 4);
    if (!isfinite(d) || d < 0 || d > FLT_MAX / 255.0) return 1;
    for (int g = 0; g < 32; ++g) {
        float step = e8_step(d, src[4+g/4]);
        int c = (src[12+g/8] >> (g % 8)) & 1;
        double v[8];
        int sum = 0;
        for (int i = 0; i < 8; ++i) {
            int n = (src[16+4*g+i/2] >> (4*(i & 1))) & 15;
            sum += n;
            // The release rounds each coordinate to FP32 before the H8 sums.
            v[i] = (float)((double)(2*n + c - 16) * (double)step);
        }
        if (sum & 1) return 1;
        h8(v);
        for (int i = 0; i < 8; ++i) x[8*g+i] = (float)v[i];
    }
    return 0;
}

int sq_oracle_pack(unsigned kind, const float *x, size_t count, uint8_t *out) {
    size_t group = kind == SQ4_E8Y ? 256 : 32;
    if (!x || !out || kind > E2M1 || !count || count % group || count > SIZE_MAX / 4) return 1;
    for (size_t i = 0; i < count; i += group, out += group * 9/16) {
        for (size_t j = i; j < i + group; ++j) if (!isfinite(x[j])) return 1;
        if (kind == SQ4_E8Y ? pack_e8(x+i, out) : pack_scalar(kind, x+i, out)) return 1;
    }
    return 0;
}

int sq_oracle_unpack(unsigned kind, const uint8_t *src, size_t size, float *out) {
    size_t block = kind == SQ4_E8Y ? 144 : 18;
    if (!src || !out || kind > E2M1 || !size || size % block || size > SIZE_MAX / 8) return 1;
    for (size_t i = 0; i < size; i += block, out += block * 16/9) {
        if (kind == SQ4_E8Y ? unpack_e8(src+i, out) : unpack_scalar(kind, src+i, out)) return 1;
    }
    return 0;
}
