// SPDX-License-Identifier: Apache-2.0
#include "kernel.h"

#include <float.h>
#include <math.h>
#include <string.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               FLT_MAX_EXP == 128, "requires binary32");

enum { WIDTH = 192, RECORD = 64, SLOTS = 58 };

/* Single sweep of the GT-Thorp-192 transform. SplitMix64 indexes switches
 * and signs independently of tile boundaries. */
static uint64_t word(uint64_t i)
{
    uint64_t z = 71 + UINT64_C(0x9e3779b97f4a7c15) * (i + 1);
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static void mix(float *x, int thorp, int inverse)
{
    /* The head reflection commutes with all six shared coordinate stages.
     * Suppress per-stage sqrt(2) factors until the exact final divide by 8.
     * Swapping a butterfly's outputs is equivalent to negating input two. */
    if (thorp) {
        for (int i = 0; i < 64; ++i) {
            float s = (2.f / 3) * (x[i] + x[i+64] + x[i+128]);
            x[i] -= s;
            x[i+64] -= s;
            x[i+128] -= s;
        }
    }
    for (int l = 0; l < 6; ++l) {
        int layer = thorp && inverse ? 5-l : l;
        int gap = 1 << layer;
        uint64_t signs = thorp ? word(2*layer) :
                         l == (inverse ? 5 : 0) ? UINT64_C(0x96d312531335918f) : UINT64_MAX;
        uint64_t swaps = thorp ? word(2*layer + 1) : 0;
        float scale = l == 5 ? 0.125f : 1.f;
        for (int p = 0; p < 32; ++p) {
            int a = p + (p & ~(gap - 1)), b = a + gap;
            float sa = (signs >> a) & 1 ? 1.f : -1.f;
            float sb = ((signs >> b) ^ (swaps >> p)) & 1 ? 1.f : -1.f;
            for (float *y = x; y < x + WIDTH; y += 64) {
                if (inverse) {
                    float u = y[a], v = y[b];
                    y[a] = (u + v) * sa * scale;
                    y[b] = (u - v) * sb * scale;
                } else {
                    float u = sa * y[a], v = sb * y[b];
                    y[a] = (u + v) * scale;
                    y[b] = (u - v) * scale;
                }
            }
        }
    }
}

static int valid_size(size_t n)
{
    return n && n <= SIZE_MAX / sizeof(float) / WIDTH;
}

int wave_mix(float *x, size_t n, int thorp, int inverse)
{
    if (!x || !valid_size(n) || (unsigned)thorp > 1 || (unsigned)inverse > 1) return 1;
    for (size_t t = 0; t < n; ++t) mix(x + t*WIDTH, thorp, inverse);
    return 0;
}

/* Binary16, nearest even including subnormals. */
static float half_load(const uint8_t *p)
{
    unsigned bits = p[0] | p[1] << 8;
    unsigned e = (bits >> 10) & 31, m = bits & 1023;
    float x = e == 31 ? NAN : e ? ldexpf(1024 + m, (int)e - 25) : ldexpf(m, -24);
    return bits >> 15 ? -x : x;
}

static int half_store(uint8_t *p, float x)
{
    if (!(fabsf(x) <= 65504.f)) return 1;
    unsigned bits = signbit(x) ? 0x8000 : 0;
    int e;
    float y = frexpf(fabsf(x), &e);
    if (e < -13) {
        bits |= (unsigned)nearbyintf(ldexpf(fabsf(x), 24));
    } else if (y) {
        bits |= ((unsigned)(e + 13) << 10) + (unsigned)nearbyintf(y * 2048);
    }
    p[0] = (uint8_t)bits;
    p[1] = (uint8_t)(bits >> 8);
    return 0;
}

static int remove_pair(float *x, uint8_t *p, int randomise, size_t t)
{
    int index[2] = {0, 1};
    if (randomise) {
        index[0] = (int)(word(12 + 2*t) % WIDTH);
        index[1] = (int)(word(13 + 2*t) % (WIDTH-1));
        index[1] += index[1] >= index[0];
    } else {
        /* Strict comparisons preserve the earliest indices on ties. */
        float first = -1, second = -1;
        for (int j = 0; j < WIDTH; ++j) {
            float value = fabsf(x[j]);
            if (value > first) {
                second = first;
                index[1] = index[0];
                first = value;
                index[0] = j;
            } else if (value > second) {
                second = value;
                index[1] = j;
            }
        }
    }
    for (int k = 0; k < 2; ++k, p += 3) {
        p[0] = (uint8_t)index[k];
        if (half_store(p+1, x[index[k]])) return 1;
        x[index[k]] = 0;
    }
    return 0;
}

static int restore_pair(float *x, const uint8_t *p)
{
    if (p[0] == p[3]) return 1;
    for (int k = 0; k < 2; ++k, p += 3) {
        float value = half_load(p+1);
        if (p[0] >= WIDTH || !isfinite(value)) return 1;
        x[p[0]] = value;
    }
    return 0;
}

/* E5M2 metadata has the binary16 exponent and two explicit mantissa
 * bits. Round once, directly from the source value. */
static float tiny_load(uint8_t code)
{
    return half_load((uint8_t[]){0, code});
}

static int tiny_store(uint8_t *p, float x)
{
    if (!(fabsf(x) <= 57344.f)) return 1;
    unsigned bits = signbit(x) ? 0x80 : 0;
    int e;
    float y = frexpf(fabsf(x), &e);
    if (e < -13) {
        bits |= (unsigned)nearbyintf(ldexpf(fabsf(x), 16));
    } else if (y) {
        bits |= ((unsigned)(e + 13) << 2) + (unsigned)nearbyintf(y * 8);
    }
    *p = (uint8_t)bits;
    return 0;
}

/* 192 two-bit symbols. Peeling trades three (min,step) pairs for two
 * (index,value) pairs, keeping the last 16 bytes fully occupied. */
static int scalar_pack(const float *x, uint8_t *p, int peel)
{
    int groups = peel ? 5 : 8;
    for (int g = 0, i = 0; g < groups; ++g) {
        int end = i + (peel ? (g < 3 ? 40 : 36) : 24);
        float lo = x[i], hi = x[i];
        for (int j = i+1; j < end; ++j) {
            if (lo > x[j]) lo = x[j];
            if (hi < x[j]) hi = x[j];
        }
        uint8_t *meta = p + 48 + 2*g;
        if (tiny_store(meta, lo) || tiny_store(meta+1, (hi-lo)/3)) return 1;
        lo = tiny_load(*meta);
        float step = tiny_load(meta[1]);
        for (; i < end; ++i) {
            float q = step ? nearbyintf((x[i]-lo)/step) : 0;
            unsigned code = q <= 0 ? 0 : q >= 3 ? 3 : (unsigned)q;
            p[i/4] |= (uint8_t)(code << (2*(i%4)));
        }
    }
    return 0;
}

static int scalar_unpack(const uint8_t *p, float *x, int peel)
{
    int groups = peel ? 5 : 8;
    for (int g = 0, i = 0; g < groups; ++g) {
        int end = i + (peel ? (g < 3 ? 40 : 36) : 24);
        float lo = tiny_load(p[48+2*g]), step = tiny_load(p[49+2*g]);
        if (!isfinite(lo) || !(step >= 0)) return 1;
        for (; i < end; ++i)
            x[i] = lo + ((p[i/4] >> (2*(i%4))) & 3) * step;
    }
    return 0;
}

typedef struct {
    int dim, count, bits;
} shell;

static const shell shells[] = { {4, 24, 5}, {4, 16, 4}, {6, 1024, 10} };

static int radial_bits(shell s, int peel, int g)
{
    return 5 + (s.count == 16) - (peel != 0) - (peel && s.dim == 6 && g < 16);
}

/* Exhaustive dot products. The best ray and nonnegative projection give
 * the least-squares point on the union of rays before radius rounding. */
static int lattice_pack(const float *x, uint8_t *p, shell s, int peel, const float *book)
{
    unsigned indices[48] = {0};
    float norms[48] = {0}, axes[6][48];
    int groups = WIDTH / s.dim;
    /* Transpose once so each ray can score all groups in SIMD lanes. */
    for (int i = 0; i < s.dim; ++i)
        for (int g = 0; g < groups; ++g)
            axes[i][g] = x[g*s.dim+i];
    for (int j = 0; j < s.count; ++j, book += s.dim) {
        for (int g = 0; g < groups; ++g) {
            float dot = axes[0][g]*book[0] + axes[1][g]*book[1] +
                        axes[2][g]*book[2] + axes[3][g]*book[3];
            if (s.dim == 6) dot = dot + axes[4][g]*book[4] + axes[5][g]*book[5];
            indices[g] = dot > norms[g] ? (unsigned)j : indices[g];
            norms[g] = dot > norms[g] ? dot : norms[g];
        }
    }
    float peak = 0;
    for (int g = 0; g < groups; ++g)
        if (norms[g] > peak) peak = norms[g];
    uint32_t bits;
    memcpy(&bits, &peak, 4);
    for (int i = 0; i < 4; ++i) *p++ = (uint8_t)(bits >> (8*i));
    unsigned acc = 0;
    int used = 0;
    for (int g = 0; g < groups; ++g) {
        int r = radial_bits(s, peel, g);
        unsigned max = (1u << r) - 1;
        unsigned q = peak ? (unsigned)nearbyintf((norms[g]/peak)*max) : 0;
        acc |= (indices[g] | (q << s.bits)) << used;
        used += s.bits + r;
        while (used >= 8) {
            *p++ = (uint8_t)acc;
            acc >>= 8;
            used -= 8;
        }
    }
    return used != 0;
}

static int lattice_unpack(const uint8_t *p, float *x, shell s, int peel, const float *book)
{
    uint32_t bits = 0;
    for (int i = 0; i < 4; ++i) bits |= (uint32_t)*p++ << (8*i);
    float peak;
    memcpy(&peak, &bits, 4);
    if (!(peak >= 0 && peak <= 1e24f)) return 1;
    unsigned acc = 0;
    int used = 0;
    for (int g = 0; g < WIDTH/s.dim; ++g) {
        int r = radial_bits(s, peel, g);
        while (used < s.bits + r) {
            acc |= (unsigned)*p++ << used;
            used += 8;
        }
        int index = (int)(acc & ((1u << s.bits)-1));
        if (index >= s.count) return 1;
        unsigned max = (1u << r)-1;
        float norm = (((acc >> s.bits) & max)/(float)max) * peak;
        const float *b = book + index*s.dim;
        for (int i = 0; i < s.dim; ++i) *x++ = b[i]*norm;
        acc >>= s.bits + r;
        used -= s.bits + r;
    }
    return used != 0;
}

static int valid(size_t n, int method, int peel, const float *book)
{
    if (!valid_size(n) || (unsigned)method > WAVE_PLAIN ||
        (unsigned)peel > WAVE_RANDOM_POST) return 0;
    if (method <= WAVE_SIX) {
        if (!book) return 0;
        shell s = shells[method];
        for (int i = 0; i < s.dim*s.count; ++i)
            if (!(fabsf(book[i]) <= 1.f)) return 0;
    }
    return 1;
}

int wave_pack(const float *x, uint8_t *wire, size_t n, int method, int peel, const float *book)
{
    if (!x || !wire || !valid(n, method, peel, book)) return 1;
    for (size_t t = 0; t < n; ++t, x += WIDTH, wire += RECORD) {
        float row[WIDTH];
        for (int j = 0; j < WIDTH; ++j) {
            if (!(fabsf(x[j]) <= 1e20f)) return 1;
            row[j] = x[j];
        }
        memset(wire, 0, RECORD);
        if ((peel & 1) && remove_pair(row, wire+SLOTS, peel == WAVE_RANDOM_PRE, t)) return 1;
        if (method != WAVE_PLAIN) mix(row, method != WAVE_HAD, 0);
        if (peel && !(peel & 1) &&
            remove_pair(row, wire+SLOTS, peel == WAVE_RANDOM_POST, t)) return 1;
        if (method <= WAVE_SIX) {
            if (lattice_pack(row, wire, shells[method], peel, book)) return 1;
        } else if (scalar_pack(row, wire, peel)) return 1;
    }
    return 0;
}

static int decode(const uint8_t *p, float *x, int method, int peel, const float *book)
{
    if (method <= WAVE_SIX) {
        if (lattice_unpack(p, x, shells[method], peel, book)) return 1;
    } else if (scalar_unpack(p, x, peel)) return 1;
    if (peel && !(peel & 1) && restore_pair(x, p+SLOTS)) return 1;
    if (method != WAVE_PLAIN) mix(x, method != WAVE_HAD, 1);
    if ((peel & 1) && restore_pair(x, p+SLOTS)) return 1;
    return 0;
}

int wave_unpack(const uint8_t *wire, float *x, size_t n, int method, int peel, const float *book)
{
    if (!wire || !x || !valid(n, method, peel, book)) return 1;
    for (size_t t = 0; t < n; ++t, wire += RECORD, x += WIDTH)
        if (decode(wire, x, method, peel, book)) return 1;
    return 0;
}

static int score_row(float *row, const float *query, const float *offset, float *scores)
{
    if (offset) {
        for (int i = 0; i < WIDTH; ++i) row[i] += offset[i];
    }
    for (int h = 0; h < 9; ++h) {
        double dot = 0;
        for (int j = 0; j < 64; ++j)
            dot += (double)row[(h/3)*64+j] * query[h*64+j];
        if (!(fabs(dot) <= FLT_MAX)) return 1;
        *scores++ = (float)dot;
    }
    return 0;
}

int wave_score(const uint8_t *wire, const float *query, const float *offset, float *scores,
               size_t n, int method, int peel, const float *book)
{
    if (!wire || !query || !scores || !valid(n, method, peel, book)) return 1;
    for (size_t t = 0; t < n; ++t, wire += RECORD) {
        float row[WIDTH];
        if (decode(wire, row, method, peel, book)) return 1;
        if (score_row(row, query, offset ? offset + t*WIDTH : NULL, scores + t*9)) return 1;
    }
    return 0;
}

int wave_kivi_score(const uint8_t *wire, const float *query, const float *offset,
                    float *scores, size_t n)
{
    enum { TILE = 24 };
    if (!wire || !query || !scores || !valid_size(n) || n % TILE) return 1;
    for (size_t t = 0; t < n; t += TILE) {
        float tile[TILE][WIDTH];
        for (int i = 0; i < TILE; ++i, wire += RECORD) {
            float channels[WIDTH];
            if (scalar_unpack(wire, channels, WAVE_NONE)) return 1;
            for (int j = 0; j < WIDTH; ++j)
                tile[j % TILE][i*(WIDTH/TILE) + j/TILE] = channels[j];
        }
        for (int i = 0; i < TILE; ++i) {
            const float *bias = offset ? offset + (t+i)*WIDTH : NULL;
            if (score_row(tile[i], query, bias, scores + (t+i)*9)) return 1;
        }
    }
    return 0;
}
