/*
 * Exact integer verifier for quantized Birkhoff mixing x Schur-Cohn braid.
 *
 * Independent C11 implementation: fixed-point integer matrices, a small
 * signed big-integer magnitude type (base 10^9), Faddeev-LeVerrier
 * characteristic polynomials over the integers, and the Schur-Cohn
 * recursion evaluated on dilated integer polynomials.  No floating point
 * is used on any exact path; the only floating point is the isolated
 * binary64 misclassification demonstration (double checks with hex-float
 * constants 0x1p-53 and 0x1p-35).
 *
 * Every integer multiplication widens its operands with an explicit cast
 * before multiplying.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__GNUC__)
__extension__ typedef __int128 i128;
__extension__ typedef unsigned __int128 u128;
#else
typedef __int128 i128;
typedef unsigned __int128 u128;
#endif

#define BIG_LIMBS 160
#define BIG_BASE 1000000000u

typedef struct {
    int sign;
    int len;
    uint32_t d[BIG_LIMBS];
} Big;

static void die(const char *msg)
{
    fprintf(stderr, "ERROR %s\n", msg);
    exit(1);
}

static void big_zero(Big *x)
{
    int i;
    x->sign = 0;
    x->len = 0;
    for (i = 0; i < BIG_LIMBS; i++) {
        x->d[i] = 0u;
    }
}

static void big_norm(Big *x)
{
    while (x->len > 0 && x->d[x->len - 1] == 0u) {
        x->len--;
    }
    if (x->len == 0) {
        x->sign = 0;
    }
}

static void big_from_u64(Big *x, uint64_t v)
{
    int i;
    big_zero(x);
    if (v == 0u) {
        return;
    }
    x->sign = 1;
    i = 0;
    while (v > 0u) {
        x->d[i] = (uint32_t)(v % (uint64_t)BIG_BASE);
        v = v / (uint64_t)BIG_BASE;
        i++;
    }
    x->len = i;
}

static void big_from_i64(Big *x, int64_t v)
{
    uint64_t mag;
    if (v >= 0) {
        mag = (uint64_t)v;
    } else {
        mag = (uint64_t)(-(v + (int64_t)1)) + (uint64_t)1;
    }
    big_from_u64(x, mag);
    if (v < 0 && x->sign != 0) {
        x->sign = -1;
    }
}

static void big_from_u128(Big *x, u128 v)
{
    int i;
    big_zero(x);
    if (v == (u128)0) {
        return;
    }
    x->sign = 1;
    i = 0;
    while (v > (u128)0) {
        x->d[i] = (uint32_t)(v % (u128)BIG_BASE);
        v = v / (u128)BIG_BASE;
        i++;
    }
    x->len = i;
}

static void big_copy(Big *dst, const Big *src)
{
    *dst = *src;
}

static void big_neg(Big *out, const Big *a)
{
    big_copy(out, a);
    out->sign = -out->sign;
}

static int big_is_zero(const Big *a)
{
    return a->sign == 0;
}

static int big_cmp_abs(const Big *a, const Big *b)
{
    int i;
    if (a->len != b->len) {
        return a->len > b->len ? 1 : -1;
    }
    for (i = a->len - 1; i >= 0; i--) {
        if (a->d[i] != b->d[i]) {
            return a->d[i] > b->d[i] ? 1 : -1;
        }
    }
    return 0;
}

static int big_cmp(const Big *a, const Big *b)
{
    int c;
    if (a->sign != b->sign) {
        return a->sign > b->sign ? 1 : -1;
    }
    if (a->sign == 0) {
        return 0;
    }
    c = big_cmp_abs(a, b);
    return a->sign > 0 ? c : -c;
}

static void big_add_abs(Big *out, const Big *a, const Big *b)
{
    int i;
    int n;
    uint64_t carry;
    uint64_t cur;
    big_zero(out);
    n = a->len > b->len ? a->len : b->len;
    if (n >= BIG_LIMBS) {
        die("big magnitude overflow");
    }
    carry = 0u;
    for (i = 0; i < n; i++) {
        uint64_t av = i < a->len ? (uint64_t)a->d[i] : (uint64_t)0;
        uint64_t bv = i < b->len ? (uint64_t)b->d[i] : (uint64_t)0;
        cur = av + bv + carry;
        out->d[i] = (uint32_t)(cur % (uint64_t)BIG_BASE);
        carry = cur / (uint64_t)BIG_BASE;
    }
    out->len = n;
    if (carry > 0u) {
        out->d[n] = (uint32_t)carry;
        out->len = n + 1;
    }
    out->sign = 1;
    big_norm(out);
}

static void big_sub_abs(Big *out, const Big *a, const Big *b)
{
    int i;
    int64_t borrow;
    big_zero(out);
    borrow = 0;
    for (i = 0; i < a->len; i++) {
        int64_t bv = i < b->len ? (int64_t)b->d[i] : (int64_t)0;
        int64_t cur = (int64_t)a->d[i] - bv - borrow;
        if (cur < 0) {
            cur = cur + (int64_t)BIG_BASE;
            borrow = 1;
        } else {
            borrow = 0;
        }
        out->d[i] = (uint32_t)cur;
    }
    out->len = a->len;
    out->sign = 1;
    big_norm(out);
}

static void big_add(Big *out, const Big *a, const Big *b)
{
    Big tmp;
    int c;
    if (big_is_zero(a)) {
        big_copy(out, b);
        return;
    }
    if (big_is_zero(b)) {
        big_copy(out, a);
        return;
    }
    if (a->sign == b->sign) {
        big_add_abs(&tmp, a, b);
        if (tmp.sign != 0) {
            tmp.sign = a->sign;
        }
        big_copy(out, &tmp);
        return;
    }
    c = big_cmp_abs(a, b);
    if (c == 0) {
        big_zero(out);
        return;
    }
    if (c > 0) {
        big_sub_abs(&tmp, a, b);
        if (tmp.sign != 0) {
            tmp.sign = a->sign;
        }
    } else {
        big_sub_abs(&tmp, b, a);
        if (tmp.sign != 0) {
            tmp.sign = b->sign;
        }
    }
    big_copy(out, &tmp);
}

static void big_sub(Big *out, const Big *a, const Big *b)
{
    Big nb;
    big_neg(&nb, b);
    big_add(out, a, &nb);
}

static void big_mul(Big *out, const Big *a, const Big *b)
{
    Big tmp;
    int i;
    int j;
    if (big_is_zero(a) || big_is_zero(b)) {
        big_zero(out);
        return;
    }
    if (a->len + b->len >= BIG_LIMBS) {
        die("big multiplication overflow");
    }
    big_zero(&tmp);
    for (i = 0; i < a->len; i++) {
        uint64_t carry = 0u;
        for (j = 0; j < b->len; j++) {
            uint64_t cur = (uint64_t)tmp.d[i + j]
                + (uint64_t)a->d[i] * (uint64_t)b->d[j] + carry;
            tmp.d[i + j] = (uint32_t)(cur % (uint64_t)BIG_BASE);
            carry = cur / (uint64_t)BIG_BASE;
        }
        j = b->len;
        while (carry > 0u) {
            uint64_t cur = (uint64_t)tmp.d[i + j] + carry;
            tmp.d[i + j] = (uint32_t)(cur % (uint64_t)BIG_BASE);
            carry = cur / (uint64_t)BIG_BASE;
            j++;
        }
    }
    tmp.len = a->len + b->len;
    tmp.sign = a->sign == b->sign ? 1 : -1;
    big_norm(&tmp);
    big_copy(out, &tmp);
}

static void big_mul_u32(Big *out, const Big *a, uint32_t m)
{
    Big tmp;
    int i;
    uint64_t carry;
    if (big_is_zero(a) || m == 0u) {
        big_zero(out);
        return;
    }
    if (a->len + 2 > BIG_LIMBS) {
        die("big small multiplication overflow");
    }
    big_zero(&tmp);
    carry = 0u;
    for (i = 0; i < a->len; i++) {
        uint64_t cur = (uint64_t)a->d[i] * (uint64_t)m + carry;
        tmp.d[i] = (uint32_t)(cur % (uint64_t)BIG_BASE);
        carry = cur / (uint64_t)BIG_BASE;
    }
    tmp.len = a->len;
    while (carry > 0u) {
        tmp.d[tmp.len] = (uint32_t)(carry % (uint64_t)BIG_BASE);
        carry = carry / (uint64_t)BIG_BASE;
        tmp.len++;
    }
    tmp.sign = a->sign;
    big_norm(&tmp);
    big_copy(out, &tmp);
}

static void big_div_u32(Big *out, const Big *a, uint32_t dv, uint32_t *rem)
{
    Big tmp;
    int i;
    uint64_t r;
    big_zero(&tmp);
    r = 0u;
    for (i = a->len - 1; i >= 0; i--) {
        uint64_t cur = (uint64_t)r * (uint64_t)BIG_BASE + (uint64_t)a->d[i];
        tmp.d[i] = (uint32_t)(cur / (uint64_t)dv);
        r = cur % (uint64_t)dv;
    }
    tmp.len = a->len;
    tmp.sign = a->sign;
    big_norm(&tmp);
    *rem = (uint32_t)r;
    big_copy(out, &tmp);
}

static void big_pow_u64(Big *out, uint64_t base, int expn)
{
    Big result;
    Big b;
    Big tmp;
    int i;
    big_from_u64(&result, (uint64_t)1);
    big_from_u64(&b, base);
    for (i = 0; i < expn; i++) {
        big_mul(&tmp, &result, &b);
        big_copy(&result, &tmp);
    }
    big_copy(out, &result);
}

static void big_pow_big(Big *out, const Big *base, int expn)
{
    Big result;
    Big tmp;
    int i;
    big_from_u64(&result, (uint64_t)1);
    for (i = 0; i < expn; i++) {
        big_mul(&tmp, &result, base);
        big_copy(&result, &tmp);
    }
    big_copy(out, &result);
}

typedef Big BigMat[4][4];

static void mat_mul(BigMat out, const Big *a, const Big *b, int n)
{
    int i;
    int j;
    int t;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            Big acc;
            Big term;
            big_zero(&acc);
            for (t = 0; t < n; t++) {
                Big nt;
                big_mul(&term, &a[(i << 2) + t], &b[(t << 2) + j]);
                big_add(&nt, &acc, &term);
                big_copy(&acc, &nt);
            }
            big_copy(&out[i][j], &acc);
        }
    }
}

static void mat_vec_big(Big *out, const Big *a, const Big *v, int n)
{
    Big res[4];
    int i;
    int j;
    for (i = 0; i < n; i++) {
        Big acc;
        Big term;
        big_zero(&acc);
        for (j = 0; j < n; j++) {
            Big nt;
            big_mul(&term, &a[(i << 2) + j], &v[j]);
            big_add(&nt, &acc, &term);
            big_copy(&acc, &nt);
        }
        big_copy(&res[i], &acc);
    }
    for (i = 0; i < n; i++) {
        big_copy(&out[i], &res[i]);
    }
}

static void mat_pow_vec_big(Big *out, const Big *a, const Big *v0, int n, int passes)
{
    int i;
    int p;
    for (i = 0; i < n; i++) {
        big_copy(&out[i], &v0[i]);
    }
    for (p = 0; p < passes; p++) {
        mat_vec_big(out, a, out, n);
    }
}

static void vec_norm_sq_big(Big *out, const Big *v, int n)
{
    Big acc;
    Big sq;
    Big nt;
    int i;
    big_zero(&acc);
    for (i = 0; i < n; i++) {
        big_mul(&sq, &v[i], &v[i]);
        big_add(&nt, &acc, &sq);
        big_copy(&acc, &nt);
    }
    big_copy(out, &acc);
}

/* Faddeev-LeVerrier: monic characteristic polynomial, ascending coeffs. */
static void charpoly_big(Big *coeffs, const Big *a, int n)
{
    BigMat m_mat;
    BigMat shifted;
    BigMat mk;
    int i;
    int j;
    int k;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            big_zero(&m_mat[i][j]);
        }
    }
    for (i = 0; i <= n; i++) {
        big_zero(&coeffs[i]);
    }
    big_from_u64(&coeffs[n], (uint64_t)1);
    for (k = 1; k <= n; k++) {
        Big trace;
        Big quot;
        uint32_t rem;
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                big_copy(&shifted[i][j], &m_mat[i][j]);
            }
            big_add(&shifted[i][i], &shifted[i][i], &coeffs[n - k + 1]);
        }
        mat_mul(mk, a, &shifted[0][0], n);
        big_zero(&trace);
        for (i = 0; i < n; i++) {
            Big nt;
            big_add(&nt, &trace, &mk[i][i]);
            big_copy(&trace, &nt);
        }
        big_div_u32(&quot, &trace, (uint32_t)k, &rem);
        if (rem != 0u) {
            die("Faddeev division not exact");
        }
        big_neg(&coeffs[n - k], &quot);
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                big_copy(&m_mat[i][j], &mk[i][j]);
            }
        }
    }
}

static int schur_stable_big(const Big *poly_in, int deg_in)
{
    Big p[5];
    Big b[5];
    int deg;
    int i;
    int k;
    for (i = 0; i <= deg_in; i++) {
        big_copy(&p[i], &poly_in[i]);
    }
    deg = deg_in;
    for (;;) {
        while (deg > 0 && big_is_zero(&p[deg])) {
            deg--;
        }
        if (deg == 0) {
            if (big_is_zero(&p[0])) {
                die("zero polynomial in Schur recursion");
            }
            return 1;
        }
        if (big_cmp_abs(&p[0], &p[deg]) >= 0) {
            return 0;
        }
        if (deg == 1) {
            return 1;
        }
        for (k = 0; k < deg; k++) {
            Big t1;
            Big t2;
            big_mul(&t1, &p[deg], &p[k + 1]);
            big_mul(&t2, &p[0], &p[deg - 1 - k]);
            big_sub(&b[k], &t1, &t2);
        }
        for (k = 0; k < deg; k++) {
            big_copy(&p[k], &b[k]);
        }
        deg--;
    }
}

typedef struct {
    const char *id;
    int kind;
    int n;
    int h_den_pow2;
    int hq_den_pow2;
    int64_t h[4][4];
    int64_t hq[4][4];
} Case;

typedef struct {
    const char *id;
    long long excess;
    int schur;
    int margin;
    int gain;
    int sym;
    int repdil;
    int repg;
    int den_exp;
} Truth;

static const Case CASES[] = {
    {"W2C", 0, 2, 5, 35,
     {{17, 15}, {15, 17}},
     {{19327352832LL, 17179869184LL}, {17179869184LL, 19327352832LL}}},
    {"W3C", 0, 3, 5, 35,
     {{11, 11, 10}, {10, 11, 11}, {11, 10, 11}},
     {{12884901888LL, 12884901888LL, 10737418240LL},
      {10737418240LL, 12884901888LL, 12884901888LL},
      {12884901888LL, 10737418240LL, 12884901888LL}}},
    {"W4C", 0, 4, 5, 35,
     {{11, 11, 5, 5}, {5, 11, 11, 5}, {5, 5, 11, 11}, {11, 5, 5, 11}},
     {{12884901888LL, 12884901888LL, 6442450944LL, 6442450944LL},
      {6442450944LL, 12884901888LL, 12884901888LL, 6442450944LL},
      {6442450944LL, 6442450944LL, 12884901888LL, 12884901888LL},
      {12884901888LL, 6442450944LL, 6442450944LL, 12884901888LL}}},
    {"B2", 0, 2, 35, 35,
     {{17179869185LL, 17179869183LL}, {17179869183LL, 17179869185LL}},
     {{17179869186LL, 17179869184LL}, {17179869184LL, 17179869186LL}}},
    {"B2K1", 0, 2, 36, 36,
     {{34359738369LL, 34359738367LL}, {34359738367LL, 34359738369LL}},
     {{34359738370LL, 34359738368LL}, {34359738368LL, 34359738370LL}}},
    {"B3", 0, 3, 35, 35,
     {{8589934593LL, 8589934593LL, 17179869182LL},
      {17179869182LL, 8589934593LL, 8589934593LL},
      {8589934593LL, 17179869182LL, 8589934593LL}},
     {{8589934594LL, 8589934594LL, 17179869182LL},
      {17179869182LL, 8589934594LL, 8589934594LL},
      {8589934594LL, 17179869182LL, 8589934594LL}}},
    {"B4", 0, 4, 35, 35,
     {{8589934593LL, 8589934593LL, 8589934591LL, 8589934591LL},
      {8589934591LL, 8589934593LL, 8589934593LL, 8589934591LL},
      {8589934591LL, 8589934591LL, 8589934593LL, 8589934593LL},
      {8589934593LL, 8589934591LL, 8589934591LL, 8589934593LL}},
     {{8589934594LL, 8589934594LL, 8589934592LL, 8589934592LL},
      {8589934592LL, 8589934594LL, 8589934594LL, 8589934592LL},
      {8589934592LL, 8589934592LL, 8589934594LL, 8589934594LL},
      {8589934594LL, 8589934592LL, 8589934592LL, 8589934594LL}}},
    {"NN2", 1, 2, 35, 35,
     {{34359734272LL, 17179869184LL}, {0, 34359734272LL}},
     {{34359734272LL, 17179869184LL}, {0, 34359734272LL}}},
    {"I2", 2, 2, 35, 35,
     {{34359738368LL, 0}, {0, 34359738368LL}},
     {{34359738368LL, 0}, {0, 34359738368LL}}},
};

#define CASE_COUNT ((int)(sizeof(CASES) / sizeof(CASES[0])))

static Truth evaluate_case(const Case *cs)
{
    Truth tr;
    int n;
    int i;
    int j;
    int k;
    uint64_t den;
    int64_t rowsum0;
    i128 excess128;
    BigMat amat;
    Big poly_n[5];
    Big scaled[5];
    Big den_big;
    int schur;
    int margin;
    int gain;
    int sym;
    int repdil;
    int repg;
    n = cs->n;
    den = (uint64_t)1 << cs->hq_den_pow2;
    if (cs->kind == 0) {
        int64_t hden = (int64_t)1 << cs->h_den_pow2;
        for (i = 0; i < n; i++) {
            i128 rs;
            i128 cs2;
            rs = (i128)0;
            cs2 = (i128)0;
            for (j = 0; j < n; j++) {
                rs = rs + (i128)cs->h[i][j];
                cs2 = cs2 + (i128)cs->h[j][i];
            }
            if (rs != (i128)hden || cs2 != (i128)hden) {
                die("unquantized matrix not doubly stochastic");
            }
        }
    }
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            if (cs->hq[i][j] < 0) {
                die("negative quantized entry in nonnegative family");
            }
            big_from_i64(&amat[i][j], cs->hq[i][j]);
        }
    }
    {
        i128 rs0 = (i128)0;
        for (j = 0; j < n; j++) {
            rs0 = rs0 + (i128)cs->hq[0][j];
        }
        rowsum0 = (int64_t)rs0;
    }
    if (cs->kind != 1) {
        for (i = 1; i < n; i++) {
            i128 rs = (i128)0;
            for (j = 0; j < n; j++) {
                rs = rs + (i128)cs->hq[i][j];
            }
            if (rs != (i128)rowsum0) {
                die("quantized rowsums not constant");
            }
        }
    }
    if (cs->kind == 1) {
        excess128 = (i128)cs->hq[0][0] - (i128)den;
        if (cs->hq_den_pow2 != 35) {
            die("non-normal case denominator exponent unexpected");
        }
    } else {
        i128 numer;
        i128 denom;
        numer = ((i128)rowsum0 - (i128)den) * ((i128)1 << 35);
        denom = (i128)1 << cs->hq_den_pow2;
        if (numer % denom != (i128)0) {
            die("excess not integral over 2^35");
        }
        excess128 = numer / denom;
    }
    charpoly_big(poly_n, &amat[0][0], n);
    big_from_u64(&den_big, den);
    {
        Big power;
        big_from_u64(&power, (uint64_t)1);
        for (k = 0; k <= n; k++) {
            Big t;
            big_mul(&t, &poly_n[k], &power);
            big_copy(&scaled[k], &t);
            big_mul(&t, &power, &den_big);
            big_copy(&power, &t);
        }
    }
    schur = schur_stable_big(scaled, n);
    {
        Big den_pow;
        int c;
        big_pow_big(&den_pow, &den_big, n);
        c = big_cmp_abs(&den_pow, &poly_n[0]);
        margin = c > 0 ? 1 : (c < 0 ? -1 : 0);
    }
    {
        Big v0[4];
        Big v8[4];
        Big nsq;
        Big lhs;
        Big rhs;
        Big den16;
        uint32_t v0_norm_sq;
        for (i = 0; i < n; i++) {
            big_zero(&v0[i]);
        }
        if (cs->kind == 1) {
            big_from_u64(&v0[1], (uint64_t)1);
            v0_norm_sq = 1u;
        } else {
            for (i = 0; i < n; i++) {
                big_from_u64(&v0[i], (uint64_t)1);
            }
            v0_norm_sq = (uint32_t)n;
        }
        mat_pow_vec_big(v8, &amat[0][0], v0, n, 8);
        vec_norm_sq_big(&nsq, v8, n);
        big_mul_u32(&lhs, &nsq, 2500u);
        big_pow_u64(&den16, den, 16);
        big_mul_u32(&rhs, &den16, 2809u);
        big_mul_u32(&rhs, &rhs, v0_norm_sq);
        gain = big_cmp(&lhs, &rhs) > 0 ? 1 : 0;
    }
    sym = 1;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            if (cs->hq[i][j] != cs->hq[j][i]) {
                sym = 0;
            }
        }
    }
    {
        int64_t snum[4][4];
        int64_t rnum;
        BigMat tmat;
        Big poly_t[5];
        Big dm;
        Big f1;
        Big dcoeff[5];
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                i128 s = (i128)cs->hq[i][j] + (i128)cs->hq[j][i];
                snum[i][j] = (int64_t)s;
            }
        }
        rnum = 0;
        for (i = 0; i < n; i++) {
            i128 rs = (i128)0;
            for (j = 0; j < n; j++) {
                i128 v = (i128)snum[i][j];
                rs = rs + (v >= (i128)0 ? v : -v);
            }
            if ((int64_t)rs > rnum) {
                rnum = (int64_t)rs;
            }
        }
        if (rnum <= 0) {
            die("repair bound must be positive");
        }
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) {
                Big e;
                big_from_i64(&e, snum[i][j]);
                big_mul_u32(&tmat[i][j], &e, 8388607u);
            }
        }
        big_from_u64(&dm, (uint64_t)rnum);
        big_mul_u32(&dm, &dm, 8388608u);
        charpoly_big(poly_t, &tmat[0][0], n);
        big_copy(&f1, &dm);
        big_mul_u32(&f1, &f1, 16777215u);
        {
            Big powf;
            big_from_u64(&powf, (uint64_t)1);
            for (k = 0; k <= n; k++) {
                Big p24;
                Big t;
                big_pow_u64(&p24, (uint64_t)16777216, n - k);
                big_mul(&t, &poly_t[k], &powf);
                big_mul(&t, &t, &p24);
                big_copy(&dcoeff[k], &t);
                big_mul(&t, &powf, &f1);
                big_copy(&powf, &t);
            }
        }
        repdil = schur_stable_big(dcoeff, n);
        {
            Big v0[4];
            Big v8[4];
            Big nsq;
            Big dm16;
            Big lhs;
            Big rhs;
            for (i = 0; i < n; i++) {
                big_from_u64(&v0[i], (uint64_t)1);
            }
            mat_pow_vec_big(v8, &tmat[0][0], v0, n, 8);
            vec_norm_sq_big(&nsq, v8, n);
            big_mul_u32(&lhs, &nsq, 1000000u);
            big_pow_big(&dm16, &dm, 16);
            big_mul_u32(&rhs, &dm16, 1002001u);
            big_mul_u32(&rhs, &rhs, (uint32_t)n);
            repg = big_cmp(&lhs, &rhs) < 0 ? 1 : 0;
        }
    }
    tr.id = cs->id;
    tr.excess = (long long)excess128;
    tr.schur = schur;
    tr.margin = margin;
    tr.gain = gain;
    tr.sym = sym;
    tr.repdil = repdil;
    tr.repg = repg;
    tr.den_exp = cs->hq_den_pow2;
    return tr;
}

static int verify_claim_c(const Truth *claim, const Truth *truth)
{
    if (claim->excess != truth->excess) {
        return 0;
    }
    if (claim->schur != truth->schur) {
        return 0;
    }
    if (claim->margin != truth->margin) {
        return 0;
    }
    if (claim->gain != truth->gain) {
        return 0;
    }
    if (claim->sym != truth->sym) {
        return 0;
    }
    if (claim->repdil != truth->repdil) {
        return 0;
    }
    if (claim->repg != truth->repg) {
        return 0;
    }
    if (claim->den_exp != truth->den_exp) {
        return 0;
    }
    if (claim->den_exp > 36 || claim->den_exp < 0) {
        return 0;
    }
    if (claim->excess >= (1LL << 62) || claim->excess <= -(1LL << 62)) {
        return 0;
    }
    return 1;
}

static int binary64_misclassify(int *m1_out, int *m2_out)
{
    Big poly1[3];
    Big poly2[3];
    u128 two54;
    u128 two70;
    double f_root;
    double f_f1;
    double f_hi;
    double f_lo;
    double f_prod;
    double f_f1b;
    int exact1;
    int exact2;
    two54 = (u128)1 << 54;
    big_from_u128(&poly1[0], ((u128)1 << 53) + (u128)1);
    big_from_u128(&poly1[1], two54 + ((u128)1 << 53) + (u128)2);
    poly1[1].sign = -1;
    big_from_u128(&poly1[2], two54);
    exact1 = schur_stable_big(poly1, 2);
    two70 = (u128)1 << 70;
    big_from_u128(&poly2[0], two70 - (u128)1);
    big_from_u128(&poly2[1], (u128)1 << 71);
    poly2[1].sign = -1;
    big_from_u128(&poly2[2], two70);
    exact2 = schur_stable_big(poly2, 2);
    f_root = 1.0 + 0x1p-53;
    f_f1 = 1.0 - (f_root + 0.5) + f_root * 0.5;
    f_hi = 1.0 + 0x1p-35;
    f_lo = 1.0 - 0x1p-35;
    f_prod = f_hi * f_lo;
    f_f1b = 1.0 - (f_hi + f_lo) + f_prod;
    if (exact1 != 0 || exact2 != 0) {
        die("binary64 exact side must be unstable");
    }
    *m1_out = (f_root == 1.0 && f_f1 == 0.0) ? 1 : 0;
    *m2_out = (f_prod == 1.0 && f_f1b == 0.0) ? 1 : 0;
    return 0;
}

static int run_bench(void)
{
    const int64_t table[8] = {
        19327352832LL, 17179869184LL, 8589934594LL, 34359738368LL,
        10737418240LL, 6442450944LL, 17179869186LL, 8388607LL
    };
    const uint64_t total = 80000000ULL;
    const i128 den = (i128)1 << 35;
    const i128 den2 = (i128)1 << 70;
    uint64_t acc;
    uint64_t i;
    clock_t start;
    clock_t end;
    double elapsed;
    long long rate;
    acc = 0u;
    start = clock();
    for (i = 0u; i < total; i++) {
        int64_t delta = (int64_t)(i & (uint64_t)4095);
        int64_t a = table[i & (uint64_t)7] - delta;
        int64_t b = table[(i >> (uint64_t)3) & (uint64_t)7];
        int64_t c = table[(i >> (uint64_t)6) & (uint64_t)7];
        int64_t d = table[(i >> (uint64_t)9) & (uint64_t)7];
        i128 tr = (i128)a + (i128)d;
        i128 det = (i128)a * (i128)d - (i128)b * (i128)c;
        i128 tr_d = tr * den;
        int stable = (det > -den2 && det < den2
                      && (den2 - tr_d + det) > (i128)0
                      && (den2 + tr_d + det) > (i128)0) ? 1 : 0;
        acc = acc + (uint64_t)stable + ((uint64_t)det & (uint64_t)1);
    }
    end = clock();
    elapsed = (double)(end - start) / (double)CLOCKS_PER_SEC;
    if (elapsed <= 0.0) {
        elapsed = 0.001;
    }
    rate = (long long)((double)total / elapsed);
    printf("BENCH checks_per_sec=%lld checksum=%llu\n",
           rate, (unsigned long long)acc);
    return rate >= 20000000LL ? 0 : 1;
}

int main(int argc, char **argv)
{
    Truth truths[CASE_COUNT];
    int total_mutants;
    int killed;
    int idx;
    int t;
    int m1;
    int m2;
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        return run_bench();
    }
    for (idx = 0; idx < CASE_COUNT; idx++) {
        Truth tr;
        tr = evaluate_case(&CASES[idx]);
        truths[idx] = tr;
        printf("CASE %s EXCESS %lld SCHUR %d GAIN106 %d SYM %d REPDIL %d REPG1001 %d MARGIN %d\n",
               tr.id, tr.excess, tr.schur, tr.gain, tr.sym,
               tr.repdil, tr.repg, tr.margin);
    }
    binary64_misclassify(&m1, &m2);
    printf("B64 MISCLASSIFY1 %d MISCLASSIFY2 %d\n", m1, m2);
    total_mutants = 0;
    killed = 0;
    for (idx = 0; idx < CASE_COUNT; idx++) {
        for (t = 0; t < 10; t++) {
            Truth variant;
            variant = truths[idx];
            if (t == 0) {
                variant.excess = variant.excess + 1;
            } else if (t == 1) {
                variant.excess = variant.excess - 1;
            } else if (t == 2) {
                variant.excess = truths[idx].excess != 0
                    ? -truths[idx].excess : 1;
            } else if (t == 3) {
                variant.schur = variant.schur ? 0 : 1;
            } else if (t == 4) {
                variant.gain = variant.gain ? 0 : 1;
            } else if (t == 5) {
                variant.sym = variant.sym ? 0 : 1;
            } else if (t == 6) {
                variant.repdil = variant.repdil ? 0 : 1;
            } else if (t == 7) {
                variant.repg = variant.repg ? 0 : 1;
            } else if (t == 8) {
                variant.margin = truths[idx].margin != 0
                    ? -truths[idx].margin : 1;
            } else {
                variant.den_exp = 63;
            }
            total_mutants++;
            if (!verify_claim_c(&variant, &truths[idx])) {
                killed++;
            }
        }
    }
    printf("MUTANTS TOTAL %d KILLED %d FALSE_ACCEPTS %d\n",
           total_mutants, killed, total_mutants - killed);
    if (total_mutants != killed || total_mutants < 64) {
        return 1;
    }
    if (m1 != 1 || m2 != 1) {
        return 1;
    }
    return 0;
}
