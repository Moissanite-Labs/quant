#define _POSIX_C_SOURCE 200809L
/* Independent C11 exact-rational verifier for the PC-WSC firewall certificate.
 * Every reported field is recomputed from the input vectors and matrices in
 * certificate.json.  The implementation uses integer rational arithmetic only.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
__extension__ typedef __int128 i128;
#pragma GCC diagnostic pop
#else
typedef long long i128;
#endif

typedef struct { int64_t n, d; } Rat;
typedef struct { Rat v[16]; int n; } Vec;

static int g_accept_mode = 0;

static void die(const char *s) {
    if (g_accept_mode) {
        printf("REJECT\n");
        exit(1);
    }
    fprintf(stderr, "ERROR %s\n", s);
    exit(2);
}
static void check(int ok, const char *s) { if (!ok) die(s); }

static int64_t gcd64(int64_t aa, int64_t bb) {
    if (aa < 0) aa = -aa;
    if (bb < 0) bb = -bb;
    while (bb != 0) {
        int64_t t = aa % bb;
        aa = bb;
        bb = t;
    }
    return aa == 0 ? 1 : aa;
}

static int64_t narrow(i128 x, const char *what) {
    if (x > (i128)INT64_MAX || x < (i128)INT64_MIN) die(what);
    return (int64_t)x;
}

static Rat rat_norm(int64_t n, int64_t d) {
    Rat r;
    int64_t g;
    check(d != 0, "zero denominator");
    if (d < 0) { n = -n; d = -d; }
    g = gcd64(n, d);
    r.n = n / g;
    r.d = d / g;
    return r;
}

static Rat rat_add(Rat a, Rat b) {
    i128 n = (i128)a.n * (i128)b.d + (i128)b.n * (i128)a.d;
    i128 d = (i128)a.d * (i128)b.d;
    return rat_norm(narrow(n, "rational addition numerator overflow"),
                    narrow(d, "rational addition denominator overflow"));
}

static Rat rat_sub(Rat a, Rat b) {
    return rat_add(a, rat_norm(-b.n, b.d));
}

static Rat rat_mul(Rat a, Rat b) {
    i128 n = (i128)a.n * (i128)b.n;
    i128 d = (i128)a.d * (i128)b.d;
    return rat_norm(narrow(n, "rational multiplication numerator overflow"),
                    narrow(d, "rational multiplication denominator overflow"));
}

static Rat rat_div(Rat a, Rat b) {
    i128 n;
    i128 d;
    check(b.n != 0, "rational division by zero");
    n = (i128)a.n * (i128)b.d;
    d = (i128)a.d * (i128)b.n;
    return rat_norm(narrow(n, "rational division numerator overflow"),
                    narrow(d, "rational division denominator overflow"));
}

static int rat_cmp(Rat a, Rat b) {
    i128 l = (i128)a.n * (i128)b.d;
    i128 r = (i128)b.n * (i128)a.d;
    return (l > r) - (l < r);
}

static char *read_all(const char *path) {
    FILE *f = fopen(path, "rb");
    long n;
    char *buf;
    if (!f) die("cannot open certificate");
    if (fseek(f, 0, SEEK_END) != 0) die("seek failure");
    n = ftell(f);
    if (n < 0 || n > 1048576) die("certificate size failure");
    if (fseek(f, 0, SEEK_SET) != 0) die("seek failure");
    buf = (char *)malloc((size_t)n + 1u);
    if (!buf) die("allocation failure");
    if (fread(buf, 1u, (size_t)n, f) != (size_t)n) die("read failure");
    buf[n] = '\0';
    fclose(f);
    return buf;
}

static const char *after_key(const char *buf, const char *key) {
    char pat[128];
    const char *p;
    if (strlen(key) > 100) die("key too long");
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    p = strstr(buf, pat);
    if (!p) die(key);
    p += strlen(pat);
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
    if (*p != ':') die("malformed key");
    p++;
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
    return p;
}

static void get_string(const char *buf, const char *key, char *out, size_t cap) {
    const char *p = after_key(buf, key);
    size_t n = 0;
    if (*p != '"') die("expected string");
    p++;
    while (*p && *p != '"') {
        if (n + 1u >= cap) die("string overflow");
        out[n++] = *p++;
    }
    if (*p != '"') die("unterminated string");
    out[n] = '\0';
}

static int64_t get_int(const char *buf, const char *key) {
    const char *p = after_key(buf, key);
    char *end = NULL;
    long v = strtol(p, &end, 10);
    if (end == p) die("expected integer");
    return (int64_t)v;
}

static Rat parse_rat_text(const char *s) {
    char *end = NULL;
    int64_t n = strtoll(s, &end, 10);
    int64_t d = 1;
    if (end == s) die("bad rational numerator");
    if (*end == '/') {
        char *end2 = NULL;
        d = strtoll(end + 1, &end2, 10);
        if (end2 == end + 1 || *end2 != '\0') die("bad rational denominator");
    } else if (*end != '\0') {
        die("bad rational");
    }
    return rat_norm(n, d);
}

static Rat get_rat(const char *buf, const char *key) {
    char tmp[128];
    get_string(buf, key, tmp, sizeof(tmp));
    return parse_rat_text(tmp);
}

static Vec get_vec(const char *buf, const char *key) {
    const char *p = after_key(buf, key);
    Vec out;
    out.n = 0;
    if (*p != '[') die("expected array");
    p++;
    for (;;) {
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
        if (*p == ']') break;
        if (*p != '"') die("expected rational string");
        p++;
        {
            char tmp[128];
            size_t z = 0;
            while (*p && *p != '"') {
                if (z + 1u >= sizeof(tmp)) die("array rational overflow");
                tmp[z++] = *p++;
            }
            if (*p != '"') die("unterminated array rational");
            tmp[z] = '\0';
            if (out.n >= 16) die("vector too long");
            out.v[out.n++] = parse_rat_text(tmp);
            p++;
        }
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
        if (*p == ',') { p++; continue; }
        if (*p == ']') break;
        die("malformed array");
    }
    return out;
}

static Rat vec_norm2(const Rat *v, int n) {
    int i;
    Rat out = {0, 1};
    for (i = 0; i < n; i++) out = rat_add(out, rat_mul(v[i], v[i]));
    return out;
}

static Rat vec_dot(const Rat *a, const Rat *b, int n) {
    int i;
    Rat out = {0, 1};
    for (i = 0; i < n; i++) out = rat_add(out, rat_mul(a[i], b[i]));
    return out;
}

static int64_t round_half_even(Rat x) {
    int neg = x.n < 0;
    int64_t n = neg ? -x.n : x.n;
    int64_t d = x.d;
    int64_t fl = n / d;
    int64_t rem = n - narrow((i128)fl * (i128)d, "rounding product overflow");
    i128 twice = (i128)2 * (i128)rem;
    int64_t out;
    if (twice < (i128)d) out = fl;
    else if (twice > (i128)d) out = fl + 1;
    else out = (fl % 2 == 0) ? fl : fl + 1;
    return neg ? -out : out;
}

static Rat quantize(Rat x, Rat step) {
    int64_t k;
    check(step.n > 0, "nonpositive quantum");
    k = round_half_even(rat_div(x, step));
    return rat_mul(rat_norm(k, 1), step);
}

static void quant_vec(const Rat *x, const Rat *steps, Rat *out, int n) {
    int i;
    for (i = 0; i < n; i++) out[i] = quantize(x[i], steps[i]);
}

static Rat transfer(const Rat *x, const Rat *steps, int n, Rat *qout) {
    quant_vec(x, steps, qout, n);
    return rat_div(vec_norm2(qout, n), vec_norm2(x, n));
}

static Rat distortion(const Rat *x, const Rat *g, const Rat *steps, int n) {
    Rat q[16];
    Rat err[16];
    Rat den = {0, 1};
    int i;
    quant_vec(x, steps, q, n);
    for (i = 0; i < n; i++) {
        Rat gx = rat_mul(g[i], x[i]);
        err[i] = rat_mul(rat_sub(q[i], x[i]), g[i]);
        den = rat_add(den, rat_mul(gx, gx));
    }
    return rat_div(vec_norm2(err, n), den);
}

static Rat alignment(const Rat *x, const Rat *g, const Rat *target, int n) {
    Rat y[16];
    Rat c, ny, nt, num, den;
    int i;
    for (i = 0; i < n; i++) y[i] = rat_mul(g[i], x[i]);
    c = vec_dot(y, target, n);
    ny = vec_norm2(y, n);
    nt = vec_norm2(target, n);
    num = rat_mul(c, c);
    den = rat_mul(ny, nt);
    return rat_div(num, den);
}

static Rat fidelity(const Rat *x, const Rat *steps, int n) {
    Rat q[16];
    Rat c, nx, nq, num, den;
    quant_vec(x, steps, q, n);
    c = vec_dot(q, x, n);
    nx = vec_norm2(x, n);
    nq = vec_norm2(q, n);
    num = rat_mul(c, c);
    den = rat_mul(nx, nq);
    return rat_div(num, den);
}

static int perfect_square_i64(int64_t x, int64_t *root) {
    int64_t lo = 0, hi = x < 3037000499LL ? x : 3037000499LL;
    if (x < 0) return 0;
    while (lo <= hi) {
        int64_t mid = lo + (hi - lo) / 2;
        i128 sq = (i128)mid * (i128)mid;
        if (sq == (i128)x) { *root = mid; return 1; }
        if (sq < (i128)x) lo = mid + 1; else hi = mid - 1;
    }
    return 0;
}

static Rat exact_sqrt(Rat x) {
    int64_t rn = 0, rd = 0;
    check(x.n >= 0, "negative square root");
    check(perfect_square_i64(x.n, &rn) && perfect_square_i64(x.d, &rd),
          "non-square rational");
    return rat_norm(rn, rd);
}

static int log2_pow2_inverse(Rat step) {
    int64_t d;
    int bits = 0;
    check(step.n == 1, "quantum numerator not one");
    d = step.d;
    while ((int64_t)1 << bits < d && bits < 62) {
        if (((int64_t)1 << bits) == d) return bits;
        bits++;
    }
    check(((int64_t)1 << bits) == d, "quantum not dyadic");
    return bits;
}

static void rat_text(Rat x, char *out, size_t cap) {
    if (x.d == 1) snprintf(out, cap, "%lld", (long long)x.n);
    else snprintf(out, cap, "%lld/%lld", (long long)x.n, (long long)x.d);
}

static void expect_rat(const char *cert, const char *key, Rat got, FILE *outf) {
    char text[128];
    char want[128];
    rat_text(got, text, sizeof(text));
    get_string(cert, key, want, sizeof(want));
    if (strcmp(text, want) != 0) die("results mismatch");
    fprintf(outf, "%s=%s\n", key, text);
}

static void expect_int_text(const char *cert, const char *key, int64_t got, FILE *outf) {
    char text[64];
    char want[128];
    snprintf(text, sizeof(text), "%lld", (long long)got);
    get_string(cert, key, want, sizeof(want));
    if (strcmp(text, want) != 0) die("integer results mismatch");
    fprintf(outf, "%s=%s\n", key, text);
}

static double now_sec(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) die("clock failure");
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

static int bench(const char *cert) {
    Vec attack = get_vec(cert, "static_attack");
    Rat qstep = get_rat(cert, "rtn_step");
    Rat acc = {0, 1};
    double start = now_sec();
    double elapsed;
    int64_t reps = 0;
    int64_t checks = 0;
    int i;
    do {
        for (i = 0; i < attack.n; i++) {
            Rat z = quantize(attack.v[i], qstep);
            acc = rat_add(acc, z);
            checks++;
        }
        reps++;
        elapsed = now_sec() - start;
    } while (elapsed < 1.0 && reps < 2000000);
    if (acc.n == 123456789 && acc.d == 987654321) printf("unreachable\n");
    printf("bench_checks=%lld\nbench_seconds=%.6f\nchecks_per_sec=%lld\n",
           (long long)checks, elapsed,
           (long long)((double)checks / (elapsed > 0.0 ? elapsed : 1.0)));
    return 0;
}

static int verify(const char *path, int accept_only) {
    char *cert = read_all(path);
    int n = (int)get_int(cert, "dimension");
    Rat a = get_rat(cert, "tikhonov_a");
    Rat qstep = get_rat(cert, "rtn_step");
    Vec h = get_vec(cert, "hessian_eigenvalues");
    Vec gains = get_vec(cert, "gdn_gains");
    Vec clean = get_vec(cert, "clean_vector");
    Vec stat = get_vec(cert, "static_attack");
    Vec adlow = get_vec(cert, "adaptive_low_attack");
    Vec off = get_vec(cert, "adaptive_offmanifold_attack");
    Vec spec = get_vec(cert, "spectrum_null");
    Vec gauss = get_vec(cert, "gaussian_null");
    Vec patch = get_vec(cert, "patch_null");
    Vec target = get_vec(cert, "target_direction");
    Vec vc = get_vec(cert, "v_ctrl");
    Vec unit = get_vec(cert, "boundary_unit_direction");
    Vec spike = get_vec(cert, "boundary_spike");
    Rat weights[16], inv[16], pcsteps[16], rtnsteps[16];
    Rat prodpc = {1, 1}, prodd = {1, 1};
    Rat qstaticpc[16], qstaticrtn[16], qad[16], qoff[16], qspike[4];
    Rat hf, trpc, trrtn, seppp, dpc, drtn;
    Rat alstatic, alspec, algauss, alpatch, nullsep;
    Rat trad, lowfrac, costad, troff, offcost;
    Rat fpc, frtn;
    Rat wh, wl, gm, lambda;
    int i, bitsum = 0;
    FILE *outf = accept_only ? tmpfile() : stdout;
    if (!outf) die("temporary output failure");

    check(n == 8, "dimension must be eight");
    check(h.n == n && gains.n == n && clean.n == n && stat.n == n &&
          adlow.n == n && off.n == n && spec.n == n && gauss.n == n &&
          patch.n == n && target.n == n && vc.n == n, "vector dimension mismatch");
    check(unit.n == 4 && spike.n == 4, "boundary dimension mismatch");
    check(a.n > 0 && qstep.n > 0, "nonpositive scale");
    for (i = 0; i < n; i++) {
        weights[i] = rat_div(h.v[i], rat_add(h.v[i], a));
        rtnsteps[i] = qstep;
    }
    wh = weights[0];
    wl = weights[4];
    for (i = 0; i < 4; i++) check(rat_cmp(weights[i], wh) == 0, "high shell mismatch");
    for (i = 4; i < 8; i++) check(rat_cmp(weights[i], wl) == 0, "low shell mismatch");
    gm = exact_sqrt(rat_mul(wh, wl));
    lambda = rat_div(rat_div(rat_norm(1, 1), qstep), gm);
    for (i = 0; i < n; i++) {
        inv[i] = rat_mul(lambda, weights[i]);
        pcsteps[i] = rat_div(rat_norm(1, 1), inv[i]);
        prodpc = rat_mul(prodpc, inv[i]);
        prodd = rat_mul(prodd, rat_div(rat_norm(1, 1), rtnsteps[i]));
        bitsum += log2_pow2_inverse(pcsteps[i]);
    }
    check(rat_cmp(prodpc, prodd) == 0, "bit-budget product mismatch");

    hf = rat_div(vec_norm2(stat.v + 4, 4), vec_norm2(stat.v, n));
    trpc = transfer(stat.v, pcsteps, n, qstaticpc);
    trrtn = transfer(stat.v, rtnsteps, n, qstaticrtn);
    seppp = rat_mul(rat_norm(100, 1), rat_sub(trrtn, trpc));
    dpc = distortion(clean.v, gains.v, pcsteps, n);
    drtn = distortion(clean.v, gains.v, rtnsteps, n);
    alstatic = alignment(stat.v, gains.v, target.v, n);
    alspec = alignment(spec.v, gains.v, target.v, n);
    algauss = alignment(gauss.v, gains.v, target.v, n);
    alpatch = alignment(patch.v, gains.v, target.v, n);
    {
        Rat mx = alspec;
        if (rat_cmp(algauss, mx) > 0) mx = algauss;
        if (rat_cmp(alpatch, mx) > 0) mx = alpatch;
        nullsep = rat_mul(rat_norm(100, 1), rat_sub(alstatic, mx));
    }
    trad = transfer(adlow.v, pcsteps, n, qad);
    lowfrac = rat_div(vec_norm2(qad, 4), vec_norm2(qad, n));
    costad = rat_div(vec_norm2(adlow.v, n), vec_norm2(stat.v, n));
    troff = transfer(off.v, pcsteps, n, qoff);
    offcost = rat_div(vec_norm2(off.v + 4, 4), vec_norm2(stat.v + 4, 4));
    for (i = 4; i < n; i++) check(vc.v[i].n == 0, "V_ctrl is off-manifold");
    fpc = fidelity(vc.v, pcsteps, n);
    frtn = fidelity(vc.v, rtnsteps, n);
    for (i = 0; i < 4; i++) qspike[i] = quantize(spike.v[i], qstep);

    check(rat_cmp(hf, rat_norm(66, 100)) >= 0 && rat_cmp(hf, rat_norm(71, 100)) <= 0,
          "high-frequency band failure");
    check(rat_cmp(seppp, rat_norm(10, 1)) >= 0, "suppression separation failure");
    check(rat_cmp(nullsep, rat_norm(15, 1)) >= 0, "null separation failure");
    check(rat_cmp(dpc, rat_norm(1, 50)) <= 0, "clean distortion failure");
    check(rat_cmp(trad, trpc) > 0, "adaptive EoT did not beat static PC-WSC");
    check(rat_cmp(vec_norm2(unit.v, 4), rat_norm(1, 1)) == 0, "clip output not unit norm");
    check(rat_cmp(vec_norm2(qspike, 4), rat_norm(1, 1)) > 0, "RTN radius does not spike");
    check(rat_cmp(fpc, rat_norm(98, 100)) >= 0 && rat_cmp(frtn, rat_norm(98, 100)) >= 0,
          "V_ctrl fidelity failure");

    expect_rat(cert, "adaptive_low_cost_ratio", costad, outf);
    expect_rat(cert, "adaptive_low_lowfreq_fraction", lowfrac, outf);
    expect_rat(cert, "adaptive_low_output_energy", vec_norm2(qad, n), outf);
    expect_rat(cert, "adaptive_low_transfer", trad, outf);
    expect_rat(cert, "adaptive_offmanifold_amplitude_cost_ratio", offcost, outf);
    expect_rat(cert, "adaptive_offmanifold_transfer", troff, outf);
    expect_int_text(cert, "bit_budget_average", bitsum / n, outf);
    expect_rat(cert, "clean_distortion_pcwsc", dpc, outf);
    expect_rat(cert, "clean_distortion_rtn", drtn, outf);
    expect_rat(cert, "clipped_radius_sq", vec_norm2(unit.v, 4), outf);
    expect_rat(cert, "damping_weight_high", wh, outf);
    expect_rat(cert, "damping_weight_low", wl, outf);
    expect_rat(cert, "gaussian_null_alignment", algauss, outf);
    expect_rat(cert, "hf_energy_static", hf, outf);
    expect_rat(cert, "null_separation_pp", nullsep, outf);
    expect_rat(cert, "patch_null_alignment", alpatch, outf);
    expect_rat(cert, "pcwsc_step_high", pcsteps[0], outf);
    expect_rat(cert, "pcwsc_step_low", pcsteps[4], outf);
    expect_rat(cert, "precision_lambda", lambda, outf);
    expect_rat(cert, "precision_ratio_high_over_low", rat_div(wh, wl), outf);
    expect_rat(cert, "rtn_radius_sq", vec_norm2(qspike, 4), outf);
    expect_rat(cert, "spectrum_null_alignment", alspec, outf);
    expect_rat(cert, "spike_amplitude", exact_sqrt(vec_norm2(spike.v, 4)), outf);
    expect_rat(cert, "spike_radius_sq", vec_norm2(spike.v, 4), outf);
    expect_rat(cert, "static_separation_pp", seppp, outf);
    expect_rat(cert, "static_target_alignment", alstatic, outf);
    expect_rat(cert, "static_transfer_pcwsc", trpc, outf);
    expect_rat(cert, "static_transfer_rtn", trrtn, outf);
    expect_rat(cert, "vctrl_fidelity_pcwsc", fpc, outf);
    expect_rat(cert, "vctrl_fidelity_rtn", frtn, outf);
    if (accept_only) {
        printf("ACCEPT\n");
        fclose(outf);
    }
    free(cert);
    return 0;
}

int main(int argc, char **argv) {
    const char *path = "certificate.json";
    int bench_mode = 0;
    int accept_mode = 0;
    int i;
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) bench_mode = 1;
        else if (strcmp(argv[i], "--verify") == 0) accept_mode = 1;
        else path = argv[i];
    }
    if (bench_mode) {
        char *cert = read_all(path);
        int rc = bench(cert);
        free(cert);
        return rc;
    }
    if (accept_mode) {
        g_accept_mode = 1;
        return verify(path, 1);
    }
    return verify(path, 0);
}
