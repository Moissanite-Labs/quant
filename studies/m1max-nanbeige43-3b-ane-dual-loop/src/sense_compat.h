#ifndef NANBEIGE43_3B_ANE_SENSE_COMPAT_H
#define NANBEIGE43_3B_ANE_SENSE_COMPAT_H

#include <stdint.h>
#include <math.h>
#include <string.h>

#ifndef HAVE_M1MAX_SENSE
#define HAVE_M1MAX_SENSE 0
#endif

#if HAVE_M1MAX_SENSE
#include "m1max_sense.h"
#else

typedef struct m1max_sense_ctx {
    int dummy;
} m1max_sense_ctx_t;

typedef struct m1max_ior_snapshot {
    int ok;
} m1max_ior_snapshot_t;

typedef struct m1max_ior_delta {
    int64_t ane0_dcs_rd_bytes;
    int64_t ane0_fabric_rd_bytes;
    int64_t cpu_dcs_rd_bytes;
    int64_t gpu_energy_nj;
    double gpu_avg_watts;
} m1max_ior_delta_t;

typedef struct m1max_hid_sample {
    int ok;
    double decoded_val;
} m1max_hid_sample_t;

static inline m1max_sense_ctx_t *m1max_sense_create(void) { return NULL; }
static inline void m1max_sense_destroy(m1max_sense_ctx_t *ctx) { (void)ctx; }
static inline int m1max_ior_snapshot(m1max_sense_ctx_t *ctx, m1max_ior_snapshot_t *out) {
    (void)ctx;
    if (out) memset(out, 0, sizeof(*out));
    return -1;
}
static inline int m1max_ior_compute_delta(const m1max_ior_snapshot_t *a,
                                          const m1max_ior_snapshot_t *b,
                                          int64_t iters,
                                          m1max_ior_delta_t *out) {
    (void)a;
    (void)b;
    (void)iters;
    if (out) {
        memset(out, 0, sizeof(*out));
        out->gpu_avg_watts = NAN;
    }
    return -1;
}
static inline int m1max_smc_read_f32(m1max_sense_ctx_t *ctx, const char *key, float *val, uint32_t *raw_bits) {
    (void)ctx;
    (void)key;
    if (val) *val = NAN;
    if (raw_bits) *raw_bits = 0u;
    return -1;
}
static inline int m1max_hid_read_tdie0(m1max_sense_ctx_t *ctx, m1max_hid_sample_t *out) {
    (void)ctx;
    if (out) {
        out->ok = 0;
        out->decoded_val = NAN;
    }
    return -1;
}
static inline uint64_t m1max_read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t frq = 0;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(frq));
    return frq;
#else
    return 24000000ULL;
#endif
}

#endif  // HAVE_M1MAX_SENSE
#endif  // NANBEIGE43_3B_ANE_SENSE_COMPAT_H
