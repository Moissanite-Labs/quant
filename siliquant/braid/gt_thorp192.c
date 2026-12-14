#include "gt_thorp192.h"

#include <float.h>
#include <math.h>
#include <string.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               FLT_MAX_EXP == 128, "requires binary32");

enum { DIM = 64, WIDTH = 192, BLOCK = 64, RECORD = 1200 };

/* CPU randint(2, (64,)) with a PyTorch generator seeded with 71. */
#define HADAMARD_SIGNS UINT64_C(0x96d312531335918f)

/* SplitMix64 indexed by sweep, coordinate and purpose. Recompute in reverse
 * order at decode. The same switches and signs apply to all three heads. */
static uint64_t word(uint64_t i)
{
    uint64_t z = 71 + UINT64_C(0x9e3779b97f4a7c15) * (i + 1);
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

/* One coordinate layer matches all pairs that differ in bit d. In the
 * Thorp convention with the deterministic bit rotations removed, each
 * switch exchanges the pair or leaves it in place. Fuse the exchange with
 * the output stores. Delay six factors of 1/sqrt(2) to a single exact 1/8.
 * The head reflection commutes with each layer. FWHT layers commute with
 * each other, so replay these in forward order for the reference rounding.
 * No permutation table, padding, scratch vector or heap allocation. */
#define DEFINE_MIX(name, T)                                                     \
int name(T *x, size_t tokens, int mix, int inverse, int anchors)                \
{                                                                               \
    if (!x || !tokens || tokens > SIZE_MAX / sizeof(T) / WIDTH ||               \
        mix < BRAID_FWHT || mix > BRAID_THORP2 ||                               \
        (unsigned)inverse > 1 || (unsigned)anchors > 1) return 1;               \
    const int thorp = mix >= BRAID_THORP1;                                      \
    const int layers = mix == BRAID_THORP2 ? 12 : 6;                            \
    for (size_t t = 0; t < tokens; ++t, x += WIDTH) {                           \
        if (anchors && t % BLOCK == 0) continue;                                \
        if (mix != BRAID_FWHT) {                                                \
            for (int i = 0; i < DIM; ++i) {                                     \
                T s = (T)(2.0 / 3) * (x[i] + x[i+64] + x[i+128]);               \
                x[i] -= s; x[i+64] -= s; x[i+128] -= s;                         \
            }                                                                   \
        }                                                                       \
        for (int l = 0; l < layers; ++l) {                                      \
            int layer = thorp && inverse ? layers - l - 1 : l;                  \
            int gap = 1 << (layer % 6);                                         \
            int signed_layer = l == (inverse ? 5 : 0);                          \
            uint64_t signs = thorp ? word(2 * layer) :                          \
                             signed_layer ? HADAMARD_SIGNS : UINT64_MAX;        \
            uint64_t swaps = thorp ? word(2 * layer + 1) : 0;                   \
            T norm = l % 6 == 5 ? (T)0.125 : (T)1;                              \
            for (int p = 0; p < DIM/2; ++p) {                                   \
                int a = p + (p & ~(gap - 1)), b = a + gap;                      \
                int swap = (swaps >> p) & 1;                                    \
                int u = swap ? b : a, v = swap ? a : b;                         \
                T sa = (signs >> a) & 1 ? 1 : -1;                               \
                T sb = (signs >> b) & 1 ? 1 : -1;                               \
                for (T *y = x; y < x + WIDTH; y += DIM) {                       \
                    if (inverse) {                                              \
                        T f = y[u], g = y[v];                                   \
                        y[a] = (f + g) * sa * norm;                             \
                        y[b] = (f - g) * sb * norm;                             \
                    } else {                                                    \
                        T f = sa * y[a], g = sb * y[b];                         \
                        y[u] = (f + g) * norm;                                  \
                        y[v] = (f - g) * norm;                                  \
                    }                                                           \
                }                                                               \
            }                                                                   \
        }                                                                       \
    }                                                                           \
    return 0;                                                                   \
}

DEFINE_MIX(braid_f32, float)
DEFINE_MIX(braid_f64, double)

/* Wire layout in bytes. Two binary32 scales, 64 biased Q8 anchor codes,
 * 64 ordered pairs in 15 bits each, then 63 x 64 two-bit codes.
 * Each pair is (low, high) in [-127,127], ordered by high then low. */
enum { ANCHOR = 8, TABLE = 72, CODES = 192 };

static void put_scale(uint8_t *p, float x)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    for (int i = 0; i < 4; ++i) p[i] = (uint8_t)(u >> (8*i));
}

static float get_scale(const uint8_t *p)
{
    uint32_t u = 0;
    for (int i = 0; i < 4; ++i) u |= (uint32_t)p[i] << (8*i);
    float x;
    memcpy(&x, &u, 4);
    return x;
}

static int nearest(float x, float step, int low, int high)
{
    if (step == 0) return 0;
    float q = nearbyintf(x / step);
    return q < low ? low : q > high ? high : (int)q;
}

static void put_pair(uint8_t *p, int i, int low, int high)
{
    unsigned h = (unsigned)(high + 127);
    unsigned code = h * (h + 1) / 2 + (unsigned)(low + 127);
    for (int j = 0; j < 15; ++j)
        p[8*j + i/8] |= (uint8_t)(((code >> j) & 1) << (i%8));
}

static int get_pair(const uint8_t *p, int i, int *low, int *high)
{
    int code = 0;
    for (int j = 0; j < 15; ++j)
        code |= ((p[8*j + i/8] >> (i%8)) & 1) << j;
    if (code >= 255 * 256 / 2) return 1;
    int h = (int)((sqrt(8.0 * code + 1) - 1) / 2);
    *high = h - 127;
    *low = code - h*(h+1)/2 - 127;
    return 0;
}

static const float limit = 1e20f;

int braid_encode(const float *x, uint8_t *records, size_t blocks, int channel)
{
    if (!x || !records || !blocks || blocks > SIZE_MAX / sizeof(float) / BLOCK / WIDTH ||
        (unsigned)channel > 1) return 1;
    for (size_t b = 0; b < blocks; ++b, x += BLOCK * WIDTH) {
        for (int head = 0; head < 3; ++head, records += RECORD) {
            const float *y = x + head*DIM;
            float first = 0, gain = 0;
            for (int t = 0; t < BLOCK; ++t) {
                float peak = 0;
                for (int j = 0; j < DIM; ++j) {
                    float v = fabsf(y[t*WIDTH + j]);
                    if (!(v <= limit)) return 1;
                    if (v > peak) peak = v;
                }
                if (t == 0) first = peak;
                else if (peak > gain) gain = peak;
            }
            first /= 127;
            gain /= 127;
            put_scale(records, first);
            put_scale(records + 4, gain);
            for (int j = 0; j < DIM; ++j)
                records[ANCHOR+j] = (uint8_t)(nearest(y[j], first, -127, 127) + 128);
            memset(records + TABLE, 0, RECORD - TABLE);
            for (int i = 0; i < (channel ? DIM : BLOCK-1); ++i) {
                int count = channel ? BLOCK-1 : DIM;
                int stride = channel ? WIDTH : 1;
                const float *group = y + WIDTH + (channel ? i : i*WIDTH);
                float lo = group[0], hi = group[0];
                for (int j = 1; j < count; ++j) {
                    float v = group[j*stride];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                int a = nearest(lo, gain, -127, 127);
                int z = nearest(hi, gain, -127, 127);
                put_pair(records + TABLE, i, a, z);
                lo = a * gain;
                float step = (z * gain - lo) / 3;
                for (int j = 0; j < count; ++j) {
                    int k = channel ? j*DIM + i : i*DIM + j;
                    int q = nearest(group[j*stride] - lo, step, 0, 3);
                    records[CODES + k/4] |= (uint8_t)(q << (2*(k%4)));
                }
            }
        }
    }
    return 0;
}

int braid_decode(const uint8_t *records, float *x, size_t blocks, int channel)
{
    if (!x || !records || !blocks || blocks > SIZE_MAX / sizeof(float) / BLOCK / WIDTH ||
        (unsigned)channel > 1) return 1;
    for (size_t b = 0; b < blocks; ++b, x += BLOCK * WIDTH) {
        for (int head = 0; head < 3; ++head, records += RECORD) {
            float *y = x + head*DIM;
            float first = get_scale(records), gain = get_scale(records + 4);
            if (!(first >= 0 && gain >= 0 && first <= limit/127 && gain <= limit/127))
                return 1;
            for (int i = 0; i < DIM; ++i) {
                if (!records[ANCHOR+i]) return 1;
                y[i] = (records[ANCHOR+i] - 128) * first;
                int a, z;
                if (get_pair(records + TABLE, i, &a, &z)) return 1;
                if (!channel && i == BLOCK-1) {
                    if (a != -127 || z != -127) return 1;
                    continue;
                }
                float lo = a * gain;
                float step = (z * gain - lo) / 3;
                for (int j = 0; j < (channel ? BLOCK-1 : DIM); ++j) {
                    int k = channel ? j*DIM + i : i*DIM + j;
                    int q = (records[CODES + k/4] >> (2*(k%4))) & 3;
                    y[(k/DIM + 1)*WIDTH + k%DIM] = lo + q*step;
                }
            }
        }
    }
    return 0;
}

#ifdef BRAID_TEST
int main(void)
{
    static double basis[WIDTH * WIDTH];
    static float single[WIDTH * WIDTH];
    float block[BLOCK * WIDTH];
    uint8_t wire[3 * RECORD];
    for (int m = BRAID_FWHT; m <= BRAID_THORP2; ++m) {
        for (int i = 0; i < WIDTH*WIDTH; ++i)
            basis[i] = single[i] = i % (WIDTH+1) == 0;
        if (braid_f64(basis, WIDTH, m, 0, 0) || braid_f32(single, WIDTH, m, 0, 0))
            return 1;
        /* Dot the transformed basis vectors. Isolate FP32 transform error
         * from FP32 accumulation by accumulating both products in double. */
        for (int i = 0; i < WIDTH; ++i) {
            for (int j = 0; j <= i; ++j) {
                double d = 0, f = 0;
                for (int k = 0; k < WIDTH; ++k) {
                    d += basis[i*WIDTH+k] * basis[j*WIDTH+k];
                    f += (double)single[i*WIDTH+k] * single[j*WIDTH+k];
                }
                if (fabs(d - (i == j)) >= 1e-14 || fabs(f - (i == j)) >= 1e-6)
                    return 1;
            }
        }
        if (braid_f64(basis, WIDTH, m, 1, 0)) return 1;
        for (int i = 0; i < WIDTH*WIDTH; ++i)
            if (fabs(basis[i] - (i % (WIDTH+1) == 0)) >= 1e-14) return 1;
        for (int i = 0; i < BLOCK*WIDTH; ++i) block[i] = (float)sin(i);
        if (braid_f32(block, BLOCK, m, 0, 1) || braid_f32(block, BLOCK, m, 1, 1))
            return 1;
        for (int i = 0; i < BLOCK*WIDTH; ++i)
            if (fabs(block[i] - sin(i)) >= 1e-6) return 1;
        for (int c = 0; c < 2; ++c) {
            if (braid_encode(block, wire, 1, c) || braid_decode(wire, block, 1, c)) return 1;
            memset(wire + TABLE, 255, CODES - TABLE);
            if (!braid_decode(wire, block, 1, c)) return 1;
        }
    }
    return 0;
}
#endif
