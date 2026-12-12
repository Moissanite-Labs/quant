// SPDX-License-Identifier: Apache-2.0
#include "calibrate.h"

#include <math.h>
#include <string.h>

/* Y[:,start:start+rows] = X @ W.T. Transpose small panels of W so the
 * innermost loop vectorizes without reassociating a single reduction. */
void sq_project(size_t n, size_t k, size_t m, size_t start, size_t rows,
                const float *x, const float *w, float *y) {
    enum { TILE = 16, DEPTH = 128 };
    for (size_t j = 0; j < rows; j += TILE) {
        size_t width = rows-j < TILE ? rows-j : TILE;
        float panel[DEPTH][TILE] = {{0}};
        for (size_t l = 0; l < k; l += DEPTH) {
            size_t depth = k-l < DEPTH ? k-l : DEPTH;
            for (size_t b = 0; b < width; ++b)
                for (size_t a = 0; a < depth; ++a)
                    panel[a][b] = w[(j+b)*k+l+a];
            for (size_t i = 0; i < n; ++i) {
                float *dst = y + i*m + start+j;
                float acc[TILE] = {0};
                if (l) memcpy(acc, dst, width*sizeof(float));
                for (size_t a = 0; a < depth; ++a)
                    for (size_t b = 0; b < TILE; ++b)
                        acc[b] += x[i*k+l+a]*panel[a][b];
                memcpy(dst, acc, width*sizeof(float));
            }
        }
    }
}

/* Compact output, including partial tiles for non-aligned projections. */
void sq_gram_tile_sized(size_t n, size_t k, size_t a, size_t b, size_t edge,
                        const float *x, double *gram) {
    size_t rows = k-a < edge ? k-a : edge;
    size_t cols = k-b < edge ? k-b : edge;
    memset(gram, 0, rows*cols*sizeof(double));
    for (size_t row = 0; row < n; ++row) {
        const float *u = x + row*k + a;
        const float *v = x + row*k + b;
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                gram[i*cols+j] += (double) u[i]*v[j];
    }
    for (size_t j = 0; j < rows*cols; ++j) gram[j] /= n;
}

void sq_gram_tile(size_t n, size_t k, size_t a, size_t b, const float *x, double *gram) {
    sq_gram_tile_sized(n, k, a, b, 256, x, gram);
}

/* Causal grouped-query attention, one softmax row at a time. */
void sq_attention(size_t n, size_t heads, size_t kv, size_t d, size_t window,
                  const float *q, const float *k, const float *v,
                  float *output, double *scores) {
    const double scale = 1/sqrt((double) d);
    for (size_t i = 0; i < n; ++i) {
        size_t begin = i+1 > window ? i+1-window : 0;
        for (size_t h = 0; h < heads; ++h) {
            const float *query = q + (i*heads+h)*d;
            const size_t group = h/(heads/kv);
            double peak = -INFINITY, sum = 0;
            for (size_t j = begin; j <= i; ++j) {
                const float *key = k + (j*kv+group)*d;
                double dot = 0;
                for (size_t a = 0; a < d; ++a) dot += (double) query[a]*key[a];
                scores[j] = scale*dot;
                if (scores[j] > peak) peak = scores[j];
            }
            for (size_t j = begin; j <= i; ++j) sum += scores[j] = exp(scores[j]-peak);
            float *dst = output + (i*heads+h)*d;
            memset(dst, 0, d*sizeof(float));
            for (size_t j = begin; j <= i; ++j) {
                const float *value = v + (j*kv+group)*d;
                float p = (float) (scores[j]/sum);
                for (size_t a = 0; a < d; ++a) dst[a] += p*value[a];
            }
        }
    }
}
