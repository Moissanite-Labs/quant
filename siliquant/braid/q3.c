/* Signed three-bit side experiment. One little-endian binary16 step followed
 * by 32 biased codes in low-bit-first order. No GGML format is implied. */
#include "../gguf/half.h"

#include <float.h>
#include <stddef.h>

static int code(double x, double d)
{
    double q = d ? x/d : 0;
    return q <= -4 ? -4 : q >= 3 ? 3 : (int)(q + 4.5) - 4;
}

/* Keep signed-peak rounding as a fallback. For each sign and trial range,
 * solve least squares with fixed assignments, then resnap to the FP16 grid. */
static double fit(const float *x, double peak)
{
    double best = DBL_MAX, scale = 0;
    for (int t = -9; t <= 9; ++t) {
        double d = peak / -4;
        if (t) {
            d = peak / ((t < 0 ? -2.75 : 2.75) + 0.25*t);
            double xq = 0, qq = 0;
            for (int i = 0; i < 32; ++i) {
                int q = code(x[i], d);
                xq += (double)x[i] * q;
                qq += q*q;
            }
            if (!qq) continue;
            d = xq / qq;
        }
        d = sq_float(sq_half(d));
        if (!isfinite(d)) continue;
        double loss = 0;
        for (int i = 0; i < 32; ++i) {
            double e = x[i] - code(x[i], d) * d;
            loss += e*e;
        }
        if (loss < best) {
            best = loss;
            scale = d;
        }
    }
    return scale;
}

int braid_pack3(size_t blocks, const float *x, uint8_t *out)
{
    if (!x || !out || !blocks || blocks > SIZE_MAX / sizeof(float) / 32) return 1;
    for (size_t b = 0; b < blocks; ++b, x += 32, out += 14) {
        double peak = 0;
        for (int i = 0; i < 32; ++i) {
            if (!(fabs(x[i]) <= 4 * 65504)) return 1;
            if (fabs(x[i]) > fabs(peak)) peak = x[i];
        }
        double d = peak ? fit(x, peak) : 0;
        uint16_t bits = sq_half(d);
        out[0] = (uint8_t)bits;
        out[1] = (uint8_t)(bits >> 8);
        for (int i = 0; i < 4; ++i) {
            uint32_t word = 0;
            for (int j = 0; j < 8; ++j)
                word |= (uint32_t)(code(x[i*8+j], d) + 4) << (3*j);
            for (int j = 0; j < 3; ++j)
                out[2+3*i+j] = (uint8_t)(word >> (8*j));
        }
    }
    return 0;
}

int braid_unpack3(size_t blocks, const uint8_t *in, float *x)
{
    if (!x || !in || !blocks || blocks > SIZE_MAX / sizeof(float) / 32) return 1;
    for (size_t b = 0; b < blocks; ++b, x += 32, in += 14) {
        float d = sq_float((uint16_t)(in[0] | in[1] << 8));
        if (!isfinite(d)) return 1;
        for (int i = 0; i < 4; ++i) {
            uint32_t word = 0;
            for (int j = 0; j < 3; ++j)
                word |= (uint32_t)in[2+3*i+j] << (8*j);
            for (int j = 0; j < 8; ++j)
                x[i*8+j] = d * ((int)((word >> (3*j)) & 7) - 4);
        }
    }
    return 0;
}

#ifdef BRAID_TEST
int main(void)
{
    float x[64], y[64];
    uint8_t data[28];
    for (int i = 0; i < 64; ++i) x[i] = (i%8 - 4) * (i < 32 ? .25f : -.5f);
    if (braid_pack3(2, x, data) || braid_unpack3(2, data, y)) return 1;
    for (int i = 0; i < 64; ++i) if (x[i] != y[i]) return 1;
    x[0] = NAN;
    data[1] = 0x7c;
    if (!braid_pack3(2, x, data) || !braid_unpack3(2, data, y)) return 1;
    return 0;
}
#endif
