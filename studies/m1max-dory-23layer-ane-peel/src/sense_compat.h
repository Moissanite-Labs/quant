/* sense_compat.h - Optional portable bridge to m1max_sense_helper (V020/V018/V011b).
 *
 * When compiled with -DHAVE_M1MAX_SENSE=1 and SENSE_DIR pointing to m1max_sense_helper,
 * forwards directly to m1max_sense.h (live 120 Hz IOReport AMC/GPU Energy/GPUPH + SMC + IOHID).
 * When compiled with -DHAVE_M1MAX_SENSE=0 (standalone checkout without sense),
 * provides zero-warning Mach-timebase stubs so builds and timing/parity suites run cleanly.
 */

#ifndef WAVE6_SENSE_COMPAT_H
#define WAVE6_SENSE_COMPAT_H

#ifndef HAVE_M1MAX_SENSE
#define HAVE_M1MAX_SENSE 1
#endif

#if HAVE_M1MAX_SENSE
#include "m1max_sense.h"
#else

#include <mach/mach_time.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct m1max_sense_ctx {
    int dummy;
} m1max_sense_ctx_t;

typedef struct {
    uint64_t cntvct_ticks;
    uint64_t cntfrq_hz;
} m1max_ior_snapshot_t;

typedef struct {
    double duration_s;
    int64_t gfx_fabric_rd_bytes;
    int64_t gfx_fabric_wr_bytes;
    int64_t gfx_dcs_rd_bytes;
    int64_t gfx_dcs_wr_bytes;
    int64_t ane0_fabric_rd_bytes;
    int64_t ane0_fabric_wr_bytes;
    int64_t ane0_dcs_rd_bytes;
    int64_t ane0_dcs_wr_bytes;
    int64_t cpu_fabric_rd_bytes;
    int64_t cpu_fabric_wr_bytes;
    int64_t cpu_dcs_rd_bytes;
    int64_t cpu_dcs_wr_bytes;
    int64_t total_dcs_rd_bytes;
    int64_t total_dcs_wr_bytes;
    int64_t group11_hits;
    int64_t group11_misses;
    int64_t group13_hits;
    int64_t group13_misses;
    double group13_slc_hit_rate;
    double gfx_dcs_slc_hit_rate;
    double ane0_dcs_slc_hit_rate;
    int64_t gpu_energy_nj;
    double gpu_avg_watts;
    double gpu_mj_per_decode;
    double gpu_tok_per_joule;
    int64_t gpuph_total_ticks;
    int64_t gpuph_active_ticks;
    int64_t gpuph_p6_ticks;
    double gpuph_active_duty;
    double gpuph_p6_active_fraction;
    double gpuph_weighted_mhz;
    int32_t gpuph_p6_locked;
} m1max_ior_delta_t;

typedef struct {
    float val_a;
    float val_b;
    double diff_b_minus_a;
    uint32_t raw_a_bits;
    uint32_t raw_b_bits;
    int32_t retries;
    int32_t torn_reads;
    int32_t ok;
} m1max_smc_pair_t;

typedef struct {
    double raw_event_val;
    double decoded_val;
    uint32_t raw_f32_bits;
    int32_t was_f32_in_q16;
    int32_t ok;
} m1max_hid_sample_t;

static inline uint64_t m1max_read_cntfrq(void) {
    mach_timebase_info_data_t tb = {0, 0};
    mach_timebase_info(&tb);
    if (tb.numer == 0) return 24000000ULL;
    return (uint64_t)llround(1e9 * (double)tb.denom / (double)tb.numer);
}

static inline uint64_t m1max_read_cntvct(void) {
    return mach_continuous_time();
}

static inline m1max_sense_ctx_t *m1max_sense_create(void) {
    return (m1max_sense_ctx_t *)calloc(1, sizeof(m1max_sense_ctx_t));
}

static inline void m1max_sense_destroy(m1max_sense_ctx_t *ctx) {
    free(ctx);
}

static inline int m1max_ior_snapshot(m1max_sense_ctx_t *ctx, m1max_ior_snapshot_t *out) {
    (void)ctx;
    if (!out) return -1;
    out->cntvct_ticks = m1max_read_cntvct();
    out->cntfrq_hz = m1max_read_cntfrq();
    return 0;
}

static inline int m1max_ior_compute_delta(const m1max_ior_snapshot_t *before,
                                          const m1max_ior_snapshot_t *after,
                                          int64_t tokens,
                                          m1max_ior_delta_t *out) {
    (void)tokens;
    if (!before || !after || !out) return -1;
    memset(out, 0, sizeof(*out));
    double f = (double)(before->cntfrq_hz ? before->cntfrq_hz : 24000000ULL);
    out->duration_s = (double)(after->cntvct_ticks - before->cntvct_ticks) / f;
    out->group13_slc_hit_rate = NAN;
    out->gfx_dcs_slc_hit_rate = NAN;
    out->ane0_dcs_slc_hit_rate = NAN;
    out->gpu_avg_watts = NAN;
    out->gpu_mj_per_decode = NAN;
    out->gpu_tok_per_joule = NAN;
    out->gpuph_active_duty = NAN;
    out->gpuph_p6_active_fraction = NAN;
    out->gpuph_weighted_mhz = 0.0;
    out->gpuph_p6_locked = 0;
    return 0;
}

static inline int m1max_smc_read_f32(m1max_sense_ctx_t *ctx, const char key4[5], float *val_out, uint32_t *raw_bits_out) {
    (void)ctx;
    (void)key4;
    if (val_out) *val_out = NAN;
    if (raw_bits_out) *raw_bits_out = 0;
    return -1;
}

static inline int m1max_smc_read_pair_seqlock(m1max_sense_ctx_t *ctx, const char key_a[5], const char key_b[5], int32_t max_retries, m1max_smc_pair_t *out) {
    (void)ctx;
    (void)key_a;
    (void)key_b;
    (void)max_retries;
    if (out) {
        memset(out, 0, sizeof(*out));
        out->val_a = NAN;
        out->val_b = NAN;
        out->diff_b_minus_a = NAN;
    }
    return -1;
}

static inline int m1max_hid_read_tdie0(m1max_sense_ctx_t *ctx, m1max_hid_sample_t *out) {
    (void)ctx;
    if (out) {
        memset(out, 0, sizeof(*out));
        out->raw_event_val = NAN;
        out->decoded_val = NAN;
    }
    return -1;
}

#endif /* HAVE_M1MAX_SENSE */
#endif /* WAVE6_SENSE_COMPAT_H */
