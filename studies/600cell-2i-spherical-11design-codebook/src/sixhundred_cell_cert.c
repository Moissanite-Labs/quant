/* Strict C11 exact Q(sqrt(5)) 600-cell certificate.
   Coordinates are pairs (a,b) meaning (a+b*sqrt(5))/4. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int32_t x[4][2]; } Vertex;
typedef struct { int64_t a, b; } Pair;

typedef struct {
    int vertices;
    int unit_norm;
    int antipodal;
    int design11;
    int h4_orthogonal;
    int counts[9];
    int covering_cos2[3];
    int edge_midpoint_cos2[3];
    int32_t trap_u[4];
    int trap_tie[3];
    int trap_tie_count;
    int float_split_tie;
    int float_sign;
} CertSummary;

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
    check(*n < 120, "vertex overflow");
    out[*n] = v;
    ++*n;
}

static void orbit(Vertex *out, int *n, const int32_t seed[4][2], int even) {
    for (int p0 = 0; p0 < 4; ++p0) for (int p1 = 0; p1 < 4; ++p1)
    for (int p2 = 0; p2 < 4; ++p2) for (int p3 = 0; p3 < 4; ++p3) {
        int p[4] = {p0, p1, p2, p3};
        if (p0 == p1 || p0 == p2 || p0 == p3 || p1 == p2 || p1 == p3 || p2 == p3) continue;
        int inv = 0;
        for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) inv += p[i] > p[j];
        if (even && (inv & 1)) continue;
        for (int mask = 0; mask < 16; ++mask) {
            Vertex v = {{{0, 0}}};
            for (int slot = 0; slot < 4; ++slot) {
                int32_t s = (mask & (1 << slot)) ? -1 : 1;
                for (int k = 0; k < 2; ++k)
                    v.x[slot][k] = (int32_t)((int64_t)s * (int64_t)seed[p[slot]][k]);
            }
            insert_vertex(out, n, v);
        }
    }
}

static void generate_2i(Vertex out[120]) {
    static const int32_t axis_seed[4][2] = {{4, 0}, {0, 0}, {0, 0}, {0, 0}};
    static const int32_t half_seed[4][2] = {{2, 0}, {2, 0}, {2, 0}, {2, 0}};
    static const int32_t gold_seed[4][2] = {{1, 1}, {2, 0}, {-1, 1}, {0, 0}};
    int n = 0;
    orbit(out, &n, axis_seed, 0);
    orbit(out, &n, half_seed, 0);
    orbit(out, &n, gold_seed, 1);
    check(n == 120, "600-cell cardinality");
    qsort(out, 120, sizeof(out[0]), vertex_cmp);
}

static Pair pair_add(Pair x, Pair y) {
    Pair r = {x.a + y.a, x.b + y.b};
    return r;
}

static Pair pair_sub(Pair x, Pair y) {
    Pair r = {x.a - y.a, x.b - y.b};
    return r;
}

static Pair pair_mul(Pair x, Pair y) {
    Pair r;
    r.a = (int64_t)x.a * (int64_t)y.a + (int64_t)5 * ((int64_t)x.b * (int64_t)y.b);
    r.b = (int64_t)x.a * (int64_t)y.b + (int64_t)x.b * (int64_t)y.a;
    return r;
}

static Pair pair_pow(Pair x, int n) {
    Pair out = {1, 0};
    for (int i = 0; i < n; ++i)
        out = pair_mul(out, x);
    return out;
}

static Pair dot16(Vertex u, Vertex v) {
    Pair r = {0, 0};
    for (int i = 0; i < 4; ++i) {
        Pair x = {(int64_t)u.x[i][0], (int64_t)u.x[i][1]};
        Pair y = {(int64_t)v.x[i][0], (int64_t)v.x[i][1]};
        r = pair_add(r, pair_mul(x, y));
    }
    return r;
}

static Pair dot16_pair_vert(const Pair u[4], Vertex v) {
    Pair r = {0, 0};
    for (int i = 0; i < 4; ++i) {
        Pair y = {(int64_t)v.x[i][0], (int64_t)v.x[i][1]};
        r = pair_add(r, pair_mul(u[i], y));
    }
    return r;
}

static Pair dot16_pair_pair(const Pair u[4], const Pair v[4]) {
    Pair r = {0, 0};
    for (int i = 0; i < 4; ++i)
        r = pair_add(r, pair_mul(u[i], v[i]));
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
    Pair r = {0, 0};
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
            Pair diff = pair_sub(val, *best);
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
        {1, 1, 1, 1}, {1, -1, 1, -1}, {1, 1, -1, -1}, {1, -1, -1, 1}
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

static int has_vertex(const Vertex vertices[120], Vertex target) {
    for (int i = 0; i < 120; ++i)
        if (same_vertex(vertices[i], target)) return 1;
    return 0;
}

static int moment_matches_sphere(const Vertex vertices[120], const int powers[4], int64_t *out_sum_a) {
    Pair total = {0, 0};
    for (int i = 0; i < 120; ++i) {
        Pair term = {1, 0};
        for (int c = 0; c < 4; ++c) {
            Pair coord = {(int64_t)vertices[i].x[c][0], (int64_t)vertices[i].x[c][1]};
            term = pair_mul(term, pair_pow(coord, powers[c]));
        }
        total = pair_add(total, term);
    }
    check(total.b == 0, "moment radical nonzero");
    if (out_sum_a) *out_sum_a = total.a;

    int deg = powers[0] + powers[1] + powers[2] + powers[3];
    int k = deg / 2;
    int64_t sphere_num = 1;
    for (int c = 0; c < 4; ++c)
        for (int odd = 1; odd < powers[c]; odd += 2)
            sphere_num *= (int64_t)odd;
    int64_t sphere_den = 1;
    for (int j = 0; j < k; ++j)
        sphere_den *= (int64_t)(4 + 2 * j);
    int64_t pow4 = 1;
    for (int s = 0; s < deg; ++s)
        pow4 *= (int64_t)4;
    int64_t lhs = (int64_t)total.a * (int64_t)sphere_den;
    int64_t rhs = (int64_t)sphere_num * ((int64_t)120 * (int64_t)pow4);
    return lhs == rhs;
}

static int verify_design11(const Vertex vertices[120]) {
    /* Coordinate reflection closure guarantees every monomial with an odd
       exponent sums to zero identically; verify all even mixed monomials
       through degree 10 and the exact degree-12 zonal miss (133/4096). */
    for (int i = 0; i < 120; ++i) {
        for (int axis = 0; axis < 4; ++axis) {
            Vertex refl = vertices[i];
            refl.x[axis][0] = -refl.x[axis][0];
            refl.x[axis][1] = -refl.x[axis][1];
            check(has_vertex(vertices, refl), "coordinate reflection closure");
        }
    }
    for (int k = 0; k <= 5; ++k) {
        for (int a = 0; a <= k; ++a)
            for (int b = 0; b <= k - a; ++b)
                for (int c = 0; c <= k - a - b; ++c) {
                    int powers[4] = {2 * a, 2 * b, 2 * c, 2 * (k - a - b - c)};
                    if (!moment_matches_sphere(vertices, powers, NULL))
                        return 0;
                }
    }
    int deg12[4] = {12, 0, 0, 0};
    int64_t sum12 = 0;
    check(!moment_matches_sphere(vertices, deg12, &sum12), "degree-12 must miss sphere");
    int64_t pow4_12 = 1;
    for (int s = 0; s < 12; ++s) pow4_12 *= (int64_t)4;
    check((int64_t)sum12 * (int64_t)4096 == (int64_t)133 * ((int64_t)120 * (int64_t)pow4_12),
          "degree-12 zonal must equal 133/4096");
    return 1;
}

static void verify_covering_and_edge(const Vertex vertices[120],
                                     int out_cov[3], int out_edge[3]) {
    const Pair cov_num = {7, 3};
    const Pair edge_num = {10, 2}; /* (5 + sqrt(5))/8 in sixteenths */
    int cell_count = 0;
    int edge_checked = 0;

    for (int i0 = 0; i0 < 120; ++i0) {
        int nb[12];
        int nnb = 0;
        for (int j = i0 + 1; j < 120; ++j) {
            Pair d = dot16(vertices[i0], vertices[j]);
            if (d.a == 4 && d.b == 4) {
                check(nnb < 12, "neighbour list overflow");
                nb[nnb++] = j;
            }
        }
        for (int a = 0; a < nnb; ++a) {
            int i1 = nb[a];
            for (int b = a + 1; b < nnb; ++b) {
                int i2 = nb[b];
                Pair d12 = dot16(vertices[i1], vertices[i2]);
                if (d12.a != 4 || d12.b != 4) continue;
                for (int c = b + 1; c < nnb; ++c) {
                    int i3 = nb[c];
                    Pair d13 = dot16(vertices[i1], vertices[i3]);
                    Pair d23 = dot16(vertices[i2], vertices[i3]);
                    if (d13.a != 4 || d13.b != 4 || d23.a != 4 || d23.b != 4) continue;

                    int cell[4] = {i0, i1, i2, i3};
                    Pair centre[4];
                    for (int k = 0; k < 4; ++k) {
                        centre[k].a = (int64_t)vertices[i0].x[k][0] + (int64_t)vertices[i1].x[k][0]
                                    + (int64_t)vertices[i2].x[k][0] + (int64_t)vertices[i3].x[k][0];
                        centre[k].b = (int64_t)vertices[i0].x[k][1] + (int64_t)vertices[i1].x[k][1]
                                    + (int64_t)vertices[i2].x[k][1] + (int64_t)vertices[i3].x[k][1];
                    }
                    Pair d0 = dot16_pair_vert(centre, vertices[i0]);
                    for (int t = 1; t < 4; ++t) {
                        Pair dt = dot16_pair_vert(centre, vertices[cell[t]]);
                        check(dt.a == d0.a && dt.b == d0.b, "cell centre asymmetry");
                    }
                    Pair norm = dot16_pair_pair(centre, centre);
                    Pair lhs = pair_mul(d0, d0);
                    Pair rhs = pair_mul(norm, cov_num);
                    check(lhs.a == rhs.a && lhs.b == rhs.b, "covering cos2 identity");

                    for (int o = 0; o < 120; ++o) {
                        if (o == i0 || o == i1 || o == i2 || o == i3) continue;
                        Pair dout = dot16_pair_vert(centre, vertices[o]);
                        check(qsign(pair_sub(dout, d0)) < 0, "nonempty covering cap");
                    }

                    if (!edge_checked) {
                        Pair edge[4];
                        for (int k = 0; k < 4; ++k) {
                            edge[k].a = (int64_t)vertices[i0].x[k][0] + (int64_t)vertices[i1].x[k][0];
                            edge[k].b = (int64_t)vertices[i0].x[k][1] + (int64_t)vertices[i1].x[k][1];
                        }
                        Pair edot = dot16_pair_vert(edge, vertices[i0]);
                        Pair enorm = dot16_pair_pair(edge, edge);
                        Pair elhs = pair_mul(edot, edot);
                        Pair erhs = pair_mul(enorm, edge_num);
                        check(elhs.a == erhs.a && elhs.b == erhs.b, "edge midpoint cos2 identity");
                        edge_checked = 1;
                    }
                    ++cell_count;
                }
            }
        }
    }
    check(cell_count == 600, "tetrahedral cell count");
    check(edge_checked, "edge midpoint verified");
    out_cov[0] = 7; out_cov[1] = 3; out_cov[2] = 16;
    out_edge[0] = 5; out_edge[1] = 1; out_edge[2] = 8;
}

static void validate(const Vertex vertices[120], CertSummary *summary) {
    static const int expected[9] = {1, 12, 20, 12, 30, 12, 20, 12, 1};
    static const int32_t u[4] = {9, -9, 9, 1};

    summary->vertices = 120;
    summary->unit_norm = 1;
    summary->antipodal = 1;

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
        if (row == 0) {
            for (int k = 0; k < 9; ++k) summary->counts[k] = counts[k];
        }
    }

    summary->design11 = verify_design11(vertices);
    check(summary->design11, "spherical 11-design");
    verify_covering_and_edge(vertices, summary->covering_cos2, summary->edge_midpoint_cos2);

    summary->h4_orthogonal = h4_ok();
    check(summary->h4_orthogonal, "H4 orthogonality");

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
    int split = (vals[0] != vals[1]) || (vals[1] != vals[2]) || (vals[0] != vals[2]);
    check(split && sign != 0, "binary64 failed to split tie");

    for (int k = 0; k < 4; ++k) summary->trap_u[k] = u[k];
    summary->trap_tie_count = n;
    for (int t = 0; t < 3; ++t) summary->trap_tie[t] = winners[t];
    summary->float_split_tie = split;
    summary->float_sign = sign;
}

static const char *bool_json(int v) {
    return v ? "true" : "false";
}

static void print_core_json(const CertSummary *s) {
    printf("{\"antipodal\":%s,\"covering_cos2\":[%d,%d,%d],\"design11\":%s,",
           bool_json(s->antipodal),
           s->covering_cos2[0], s->covering_cos2[1], s->covering_cos2[2],
           bool_json(s->design11));
    printf("\"dot_spectrum\":{\"+1/2\":%d,\"+phi/2\":%d,\"+phi^-1/2\":%d,"
           "\"-1\":%d,\"-1/2\":%d,\"-phi/2\":%d,\"-phi^-1/2\":%d,\"0\":%d,\"1\":%d},",
           s->counts[2], s->counts[1], s->counts[3],
           s->counts[8], s->counts[6], s->counts[7], s->counts[5],
           s->counts[4], s->counts[0]);
    printf("\"edge_midpoint_cos2\":[%d,%d,%d],\"h4_orthogonal\":%s,",
           s->edge_midpoint_cos2[0], s->edge_midpoint_cos2[1], s->edge_midpoint_cos2[2],
           bool_json(s->h4_orthogonal));
    printf("\"nearest_trap\":{\"exact_tie\":[%d,%d,%d],\"float_first_minus_second_sign\":%d,"
           "\"float_split_tie\":%s,\"u\":[%d,%d,%d,%d]},",
           s->trap_tie[0], s->trap_tie[1], s->trap_tie[2],
           s->float_sign, bool_json(s->float_split_tie),
           (int)s->trap_u[0], (int)s->trap_u[1], (int)s->trap_u[2], (int)s->trap_u[3]);
    printf("\"unit_norm\":%s,\"vertices\":%d}\n",
           bool_json(s->unit_norm), s->vertices);
}

static double bench_nearest(const Vertex vertices[120]) {
    static const int32_t u[4] = {9, -9, 9, 1};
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
    CertSummary summary;
    generate_2i(vertices);
    validate(vertices, &summary);
    if (argc == 1) {
        print_core_json(&summary);
        return EXIT_SUCCESS;
    }
    if (argc == 2 && strcmp(argv[1], "--bench") == 0) {
        double rate = bench_nearest(vertices);
        printf("{\"nearest_inner_product_checks_per_second\":%.0f,\"selftest\":\"pass\"}\n", rate);
        return EXIT_SUCCESS;
    }
    fprintf(stderr, "usage: sixhundred_cell_cert [--bench]\n");
    return EXIT_FAILURE;
}
