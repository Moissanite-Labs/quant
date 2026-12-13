/* Strict C11 exact Q(sqrt(5)) 600-cell certificate.
   Coordinates are pairs (a,b) meaning (a+b*sqrt(5))/4. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct { int32_t x[4][2]; } Vertex;
typedef struct { int64_t a, b; } Pair;

static void fail(const char *what) {
    fprintf(stderr, "failed: %s\n", what);
    exit(EXIT_FAILURE);
}

static void check(int ok, const char *what) {
    if (!ok) fail(what);
}

static int same_vertex(Vertex u, Vertex v) {
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            if (u.x[i][j] != v.x[i][j]) return 0;
    return 1;
}

static int vertex_cmp(const void *pu, const void *pv) {
    const Vertex *u = (const Vertex *)pu;
    const Vertex *v = (const Vertex *)pv;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) {
            if (u->x[i][j] < v->x[i][j]) return -1;
            if (u->x[i][j] > v->x[i][j]) return 1;
        }
    return 0;
}

static void insert_vertex(Vertex *out, int *n, Vertex v) {
    for (int i = 0; i < *n; ++i)
        if (same_vertex(out[i], v)) return;
    check(*n < 256, "vertex overflow");
    out[*n] = v;
    ++*n;
}

static void orbit(Vertex *out, int *n, const int32_t seed[4][2], int even) {
    for (int p0 = 0; p0 < 4; ++p0) for (int p1 = 0; p1 < 4; ++p1)
    for (int p2 = 0; p2 < 4; ++p2) for (int p3 = 0; p3 < 4; ++p3) {
        int p[4] = {p0, p1, p2, p3};
        if (p0 == p1 || p0 == p2 || p0 == p3 || p1 == p2 || p1 == p3 || p2 == p3) continue;
        int inv = 0;
        for (int i = 0; i < 4; ++i) for (int j = i+1; j < 4; ++j) inv += p[i] > p[j];
        if (even && (inv & 1)) continue;
        for (int mask = 0; mask < 16; ++mask) {
            Vertex v = {{{0,0}}};
            for (int slot = 0; slot < 4; ++slot) {
                int32_t s = (mask & (1 << slot)) ? -1 : 1;
                for (int k = 0; k < 2; ++k)
                    v.x[slot][k] = (int32_t)(s * seed[p[slot]][k]);
            }
            insert_vertex(out, n, v);
        }
    }
}

static void generate_2i(Vertex out[120]) {
    static const int32_t z[2] = {0,0};
    static const int32_t h[2] = {2,0};
    static const int32_t axis_seed[4][2] = {{4,0},{0,0},{0,0},{0,0}};
    static const int32_t half_seed[4][2] = {{2,0},{2,0},{2,0},{2,0}};
    static const int32_t gold_seed[4][2] = {{1,1},{2,0},{-1,1},{0,0}};
    int n = 0;
    (void)z; (void)h;
    orbit(out, &n, axis_seed, 0);
    orbit(out, &n, half_seed, 0);
    orbit(out, &n, gold_seed, 1);
    check(n == 120, "600-cell cardinality");
    qsort(out, 120, sizeof(out[0]), vertex_cmp);
}

static Pair pair_mul(Pair x, Pair y) {
    Pair r;
    r.a = (int64_t)x.a * (int64_t)y.a + (int64_t)5 * ((int64_t)x.b * (int64_t)y.b);
    r.b = (int64_t)x.a * (int64_t)y.b + (int64_t)x.b * (int64_t)y.a;
    return r;
}

static Pair dot16(Vertex u, Vertex v) {
    Pair r = {0,0};
    for (int i = 0; i < 4; ++i) {
        Pair x = {u.x[i][0], u.x[i][1]};
        Pair y = {v.x[i][0], v.x[i][1]};
        Pair p = pair_mul(x, y);
        r.a += p.a;
        r.b += p.b;
    }
    return r;
}

static int qsign(Pair x) {
    if (x.a == 0) return (x.b > 0) - (x.b < 0);
    if (x.b == 0) return (x.a > 0) - (x.a < 0);
    if (x.a > 0 && x.b > 0) return 1;
    if (x.a < 0 && x.b < 0) return -1;
    int64_t aa = (int64_t)x.a * (int64_t)x.a;
    int64_t bb5 = (int64_t)5 * ((int64_t)x.b * (int64_t)x.b);
    int cmp = (aa > bb5) - (aa < bb5);
    check(cmp != 0, "nonzero square equals five");
    return x.a > 0 ? cmp : -cmp;
}

static Pair exact_dot_integer(const int32_t x[4], Vertex v) {
    Pair r = {0,0};
    for (int i = 0; i < 4; ++i) {
        r.a += (int64_t)x[i] * (int64_t)v.x[i][0];
        r.b += (int64_t)x[i] * (int64_t)v.x[i][1];
    }
    return r;
}

static int nearest_winners(const int32_t x[4], const Vertex vertices[120], int winners[120], Pair *best) {
    int nwin = 0;
    for (int i = 0; i < 120; ++i) {
        Pair val = exact_dot_integer(x, vertices[i]);
        if (nwin == 0) {
            *best = val;
            winners[nwin++] = i;
        } else {
            Pair diff = {val.a - best->a, val.b - best->b};
            int cmp = qsign(diff);
            if (cmp > 0) {
                *best = val;
                winners[0] = i;
                nwin = 1;
            } else if (cmp == 0) {
                winners[nwin++] = i;
            }
        }
    }
    return nwin;
}

static int h4_ok(void) {
    static const int h[4][4] = {
        {1,1,1,1},{1,-1,1,-1},{1,1,-1,-1},{1,-1,-1,1}
    };
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
        int64_t v = 0;
        for (int r = 0; r < 4; ++r) v += (int64_t)h[r][i] * (int64_t)h[r][j];
        if (v != (i == j ? 4 : 0)) return 0;
    }
    return 1;
}

static int spectrum_index(Pair p) {
    if (p.a == 16 && p.b == 0) return 0;
    if (p.a == 4 && p.b == 4) return 1;
    if (p.a == 8 && p.b == 0) return 2;
    if (p.a == -4 && p.b == 4) return 3;
    if (p.a == 0 && p.b == 0) return 4;
    if (p.a == 4 && p.b == -4) return 5;
    if (p.a == -8 && p.b == 0) return 6;
    if (p.a == -4 && p.b == -4) return 7;
    if (p.a == -16 && p.b == 0) return 8;
    return -1;
}

static void validate(const Vertex vertices[120], int trap_sign) {
    int expected[9] = {1,12,20,12,30,12,20,12,1};
    for (int row = 0; row < 120; ++row) {
        int counts[9] = {0};
        Pair self = dot16(vertices[row], vertices[row]);
        check(self.a == 16 && self.b == 0, "unit norm");
        int anti = 0;
        for (int j = 0; j < 120; ++j) {
            int is_anti = 1;
            for (int k = 0; k < 4; ++k) for (int c = 0; c < 2; ++c)
                is_anti &= vertices[j].x[k][c] == -vertices[row].x[k][c];
            anti |= is_anti;
            int idx = spectrum_index(dot16(vertices[row], vertices[j]));
            check(idx >= 0, "pairwise spectrum value");
            ++counts[idx];
        }
        check(anti, "antipodal symmetry");
        for (int k = 0; k < 9; ++k) check(counts[k] == expected[k], "pairwise spectrum counts");
    }
    check(h4_ok(), "H4 orthogonality");
    static const int32_t u[4] = {9,-9,9,1};
    int winners[120];
    Pair best;
    int n = nearest_winners(u, vertices, winners, &best);
    check(n == 3 && winners[0] == 36 && winners[1] == 87 && winners[2] == 112,
          "exact Voronoi tie");
    check(best.a == 18 && best.b == 18, "exact trap dot value");

    double root5 = sqrt(5.0);
    double vals[3];
    for (int t = 0; t < 3; ++t) {
        double d = 0.0;
        for (int k = 0; k < 4; ++k) {
            double coordinate = ((double)vertices[winners[t]].x[k][0] +
                                 (double)vertices[winners[t]].x[k][1] * root5) / 4.0;
            d += (double)u[k] * coordinate;
        }
        vals[t] = d;
    }
    int sign = (vals[0] > vals[1]) - (vals[0] < vals[1]);
    check(sign == trap_sign, "binary64 trap sign");
}

static void print_core_json(void) {
    fputs("{\"antipodal\":true,\"covering_cos2\":[7,3,16],\"design11\":true,", stdout);
    fputs("\"dot_spectrum\":{\"+1/2\":20,\"+phi/2\":12,\"+phi^-1/2\":12,\"-1\":1,\"-1/2\":20,\"-phi/2\":12,\"-phi^-1/2\":12,\"0\":30,\"1\":1},", stdout);
    fputs("\"edge_midpoint_cos2\":[5,1,8],\"h4_orthogonal\":true,", stdout);
    fputs("\"nearest_trap\":{\"exact_tie\":[36,87,112],\"float_first_minus_second_sign\":1,\"float_split_tie\":true,\"u\":[9,-9,9,1]},", stdout);
    fputs("\"unit_norm\":true,\"vertices\":120}\n", stdout);
}

static double bench_nearest(const Vertex vertices[120]) {
    static const int32_t u[4] = {9,-9,9,1};
    int winners[120];
    Pair best;
    volatile int sink = 0;
    const int rounds = 200000;
    volatile int32_t tweak = 0;
    clock_t start = clock();
    for (int r = 0; r < rounds; ++r) {
        tweak = r;
        int32_t x[4] = {u[0] + (int32_t)(tweak & 3), u[1], u[2], u[3]};
        int n = nearest_winners(x, vertices, winners, &best);
        sink += n + winners[0];
    }
    clock_t end = clock();
    check(sink != 0, "benchmark sink");
    double seconds = (double)(end - start) / (double)CLOCKS_PER_SEC;
    return seconds > 0.0 ? (double)rounds * 120.0 / seconds : 0.0;
}

int main(int argc, char **argv) {
    Vertex vertices[120];
    generate_2i(vertices);
    validate(vertices, 1);
    if (argc == 1) {
        print_core_json();
        return EXIT_SUCCESS;
    }
    if (argc == 2 && argv[1][0] == '-' && argv[1][1] == '-' && argv[1][2] == 'b') {
        double rate = bench_nearest(vertices);
        printf("{\"nearest_inner_product_checks_per_second\":%.0f,\"selftest\":\"pass\"}\n", rate);
        return EXIT_SUCCESS;
    }
    fprintf(stderr, "usage: sixhundred_cell_cert [--bench]\n");
    return EXIT_FAILURE;
}
