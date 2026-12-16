#ifndef SILIQUANT_GT_THORP192_H
#define SILIQUANT_GT_THORP192_H

#include <stddef.h>
#include <stdint.h>

enum braid_mix { BRAID_FWHT, BRAID_HOUSE_FWHT, BRAID_THORP1, BRAID_THORP2 };

/* In-place [tokens,3,64]. Set anchors to 1 to skip positions 0 mod 64.
 * Both flags are boolean. Return zero on success. */
int braid_f32(float *x, size_t tokens, int mix, int inverse, int anchors);
int braid_f64(double *x, size_t tokens, int mix, int inverse, int anchors);

/* Independent of mixing. Map [blocks,64,3,64] to/from [blocks,3,1200].
 * channel = 1 for per-channel KIVI keys, 0 for per-token ranges.
 * Buffers must be disjoint. Invalid input returns nonzero. */
int braid_encode(const float *x, uint8_t *records, size_t blocks, int channel);
int braid_decode(const uint8_t *records, float *x, size_t blocks, int channel);

#endif
