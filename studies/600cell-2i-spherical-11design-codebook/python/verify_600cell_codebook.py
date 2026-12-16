#!/usr/bin/env python3
"""Exact Q(sqrt(5)) certification and matched-null ablation for the 600-cell codebook.

Stdlib-only, deterministic, and free of model weights.  Coordinates are pairs
(a,b) denoting (a+b*sqrt(5))/4.  Dot products use denominator 16 throughout.
"""

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import combinations, permutations, product
import hashlib
import json
import math
import random
import sys

D = 5
ZERO = (0, 0)
HALF = (2, 0)
PHI_HALF = (1, 1)
INVPHI_HALF = (-1, 1)
AXIS = (4, 0)
TRAP_U = (9, -9, 9, 1)
TRAP_TIE = (36, 87, 112)
H4 = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))


def check(ok, witness):
    if not ok:
        raise ValueError(witness)


def qadd(x, y):
    return (x[0] + y[0], x[1] + y[1])


def qsub(x, y):
    return (x[0] - y[0], x[1] - y[1])


def qmul(x, y):
    a, b = x
    c, d = y
    return (a*c + 5*b*d, a*d + b*c)


def qsign(x):
    """Sign of a+b*sqrt(5) for integer a,b, by exact cleared squares."""
    a, b = x
    if a == 0:
        return (b > 0) - (b < 0)
    if b == 0:
        return (a > 0) - (a < 0)
    if a > 0 and b > 0:
        return 1
    if a < 0 and b < 0:
        return -1
    cmp2 = (a*a > 5*b*b) - (a*a < 5*b*b)
    if cmp2 == 0:
        raise ValueError(("nonzero rational square equaled five", x))
    return cmp2 if a > 0 else -cmp2


def generate_2i():
    points = set()

    def orbit(seed, even=False):
        for perm in permutations(range(4)):
            inversions = sum(x > y for i, x in enumerate(perm) for y in perm[i+1:])
            if even and inversions % 2:
                continue
            for signs in product((-1, 1), repeat=4):
                points.add(tuple((s*seed[i][0], s*seed[i][1])
                                 for s, i in zip(signs, perm)))

    orbit((AXIS, ZERO, ZERO, ZERO))
    orbit((HALF,) * 4)
    orbit((PHI_HALF, HALF, INVPHI_HALF, ZERO), even=True)
    pts = sorted(points)
    check(len(pts) == 120, ("2I cardinality", len(pts)))
    return pts


def dot16(u, v):
    real = radical = 0
    for x, y in zip(u, v):
        p, q = qmul(x, y)
        real += p
        radical += q
    return (real, radical)


def unit_norm_ok(v):
    return dot16(v, v) == (16, 0)


def spectrum_label(x):
    labels = {
        (16, 0): "1", (4, 4): "+phi/2", (8, 0): "+1/2",
        (-4, 4): "+phi^-1/2", (0, 0): "0", (4, -4): "-phi^-1/2",
        (-8, 0): "-1/2", (-4, -4): "-phi/2", (-16, 0): "-1",
    }
    check(x in labels, ("outside spectrum", x))
    return labels[x]


def spectrum(vertices):
    counts = Counter()
    for u in vertices:
        row = Counter(spectrum_label(dot16(u, v)) for v in vertices)
        counts.update(row)
    # Every row is identical; the update above is 120 times the row.
    row_counts = {k: v//120 for k, v in counts.items()}
    expected = {"1": 1, "+phi/2": 12, "+1/2": 20, "+phi^-1/2": 12,
                "0": 30, "-phi^-1/2": 12, "-1/2": 20, "-phi/2": 12, "-1": 1}
    check(row_counts == expected, ("spectrum", row_counts))
    check(sum(row_counts.values()) == 120, "spectrum row sum")
    return row_counts


def qpow(x, n):
    out = (1, 0)
    for _ in range(n):
        out = qmul(out, x)
    return out


def exact_moment(vertices, powers):
    real = radical = 0
    for v in vertices:
        term = (1, 0)
        for coordinate, power in zip(v, powers):
            term = qmul(term, qpow(coordinate, power))
        real += term[0]
        radical += term[1]
    check(radical == 0, ("moment radical", powers, radical))
    return Fraction(real, len(vertices) * 4**sum(powers))


def sphere_moment(powers):
    k = sum(powers)//2
    numerator = 1
    for e in powers:
        for odd in range(1, e, 2):
            numerator *= odd
    denominator = 1
    for even in range(4, 4 + 2*k, 2):
        denominator *= even
    return Fraction(numerator, denominator)


def design_valid(vertices, degree):
    for k in range(degree//2 + 1):
        for a in range(k+1):
            for b in range(k-a+1):
                for c in range(k-a-b+1):
                    powers = (2*a, 2*b, 2*c, 2*(k-a-b-c))
                    if exact_moment(vertices, powers) != sphere_moment(powers):
                        return False
    return True


def design_certificate(vertices):
    zonal = [exact_moment(vertices, (2*k, 0, 0, 0)) for k in range(6)]
    expected = [Fraction(1), Fraction(1, 4), Fraction(1, 8), Fraction(5, 64),
                Fraction(7, 128), Fraction(21, 512)]
    check(zonal == expected, ("zonal moments", zonal))
    check(design_valid(vertices, 11), "11-design")
    degree12 = exact_moment(vertices, (12, 0, 0, 0))
    check(degree12 == Fraction(133, 4096), ("degree-12 zonal", degree12))
    check(sphere_moment((12, 0, 0, 0)) == Fraction(132, 4096), "degree-12 sphere")
    check(not design_valid(vertices, 12), "degree-12 overclaim")
    return zonal, degree12


def h4_exact_ok():
    for i in range(4):
        for j in range(4):
            val = sum(H4[r][i]*H4[r][j] for r in range(4))
            if val != (4 if i == j else 0):
                return False
    return True


def exact_dot_with_integer_vector(x, v):
    real = sum(xi*a for xi, (a, _) in zip(x, v))
    radical = sum(xi*b for xi, (_, b) in zip(x, v))
    return (real, radical)


def exact_nearest(x, vertices):
    best = None
    winners = []
    for i, v in enumerate(vertices):
        val = exact_dot_with_integer_vector(x, v)
        if best is None:
            best, winners = val, [i]
            continue
        cmp = qsign(qsub(val, best))
        if cmp > 0:
            best, winners = val, [i]
        elif cmp == 0:
            winners.append(i)
    return winners, best


def float_vertex(v):
    root5 = math.sqrt(5.0)
    return [(a + b*root5)/4.0 for a, b in v]


def float_dot(x, y):
    out = 0.0
    for a, b in zip(x, y):
        out += a*b
    return out


def trap_certificate(vertices):
    winners, value = exact_nearest(TRAP_U, vertices)
    check(tuple(winners) == TRAP_TIE, ("exact trap tie", winners))
    check(value == (18, 18), ("trap value", value))
    fvals = [float_dot(TRAP_U, float_vertex(vertices[i])) for i in TRAP_TIE]
    split = len(set(format(x, ".17g") for x in fvals)) > 1
    check(split, ("binary64 failed to split tie", fvals))
    return {
        "u": list(TRAP_U),
        "exact_tie": list(winners),
        "exact_dot_pair": [value[0], value[1]],
        "float_split_tie": split,
        "float_first_minus_second_sign": (fvals[0] > fvals[1]) - (fvals[0] < fvals[1]),
    }


def find_tetra_cell(vertices):
    first = 0
    neighbours = [i for i in range(len(vertices))
                  if i != first and dot16(vertices[first], vertices[i]) == (4, 4)]
    check(len(neighbours) == 12, ("neighbour count", len(neighbours)))
    for b, c, d in combinations(neighbours, 3):
        ids = (first, b, c, d)
        if all(dot16(vertices[x], vertices[y]) == (4, 4)
               for x, y in combinations(ids, 2)):
            return ids
    raise ValueError("no tetrahedral cell found")


def qvec_add(u, v):
    return tuple(qadd(a, b) for a, b in zip(u, v))


def all_tetra_cells(vertices):
    cells = set()
    for first in range(len(vertices)):
        neighbours = [i for i in range(len(vertices))
                      if i != first and dot16(vertices[first], vertices[i]) == (4, 4)]
        check(len(neighbours) == 12, ("neighbour count", first, len(neighbours)))
        for b, c, d in combinations(neighbours, 3):
            ids = (first, b, c, d)
            if all(dot16(vertices[x], vertices[y]) == (4, 4)
                   for x, y in combinations(ids, 2)):
                cells.add(tuple(sorted(ids)))
    check(len(cells) == 600, ("tetrahedral cell count", len(cells)))
    return sorted(cells)


def covering_certificate(vertices):
    ids = find_tetra_cell(vertices)
    cells = all_tetra_cells(vertices)
    covering_cos2 = (7, 3)
    for cell in cells:
        centre = vertices[cell[0]]
        for i in cell[1:]:
            centre = qvec_add(centre, vertices[i])
        dots = [dot16(centre, vertices[i]) for i in cell]
        check(len(set(dots)) == 1, ("cell centre asymmetry", cell, dots))
        norm = dot16(centre, centre)
        lhs = qmul(dots[0], dots[0])
        rhs = qmul(norm, covering_cos2)
        check(lhs == rhs, ("covering square identity", cell, lhs, rhs, norm, dots[0]))
        # Empty-cap witness: no fifth vertex is strictly closer to this cell
        # centre than the four spherical Delaunay vertices on its boundary.
        boundary = dots[0]
        for outside in range(len(vertices)):
            if outside in cell:
                continue
            val = dot16(centre, vertices[outside])
            check(qsign(qsub(val, boundary)) < 0,
                  ("nonempty covering cap", cell, outside, val, boundary))

    # The often-quoted (5+sqrt(5))/8 is the squared cosine at the midpoint
    # of one edge, not the squared covering cosine of a tetrahedral hole.
    edge_sum = qvec_add(vertices[ids[0]], vertices[ids[1]])
    edot = dot16(edge_sum, vertices[ids[0]])
    enorm = dot16(edge_sum, edge_sum)
    elhs = qmul(edot, edot)
    erhs = qmul(enorm, (10, 2))  # (5+sqrt5)/8 in sixteenths.
    check(elhs == erhs, ("edge midpoint square identity", elhs, erhs))
    return {
        "cell": list(ids),
        "cell_count": len(cells),
        "empty_caps_exact": True,
        "cos2_pair": [7, 3],
        "cos2_denominator": 16,
        "edge_midpoint_cos2_pair": [5, 1],
        "edge_midpoint_cos2_denominator": 8,
    }


def geometry_certificate():
    vertices = generate_2i()
    vset = set(vertices)
    for v in vertices:
        check(unit_norm_ok(v), ("unit norm", v))
        neg = tuple((-a, -b) for a, b in v)
        check(neg in vset, ("antipode", v))
        for axis in range(4):
            flipped = tuple((-a, -b) if idx == axis else (a, b)
                            for idx, (a, b) in enumerate(v))
            check(flipped in vset, ("coordinate reflection", axis, v))
    spec = spectrum(vertices)
    zonal, degree12 = design_certificate(vertices)
    covering = covering_certificate(vertices)
    trap = trap_certificate(vertices)
    check(h4_exact_ok(), "H4 orthogonality")
    return {
        "vertices": vertices,
        "spectrum": spec,
        "zonal": zonal,
        "degree12": degree12,
        "covering": covering,
        "trap": trap,
    }


def core_certificate(geom):
    return {
        "antipodal": True,
        "covering_cos2": [7, 3, 16],
        "design11": True,
        "dot_spectrum": geom["spectrum"],
        "edge_midpoint_cos2": [5, 1, 8],
        "h4_orthogonal": True,
        "nearest_trap": {
            "exact_tie": geom["trap"]["exact_tie"],
            "float_first_minus_second_sign": geom["trap"]["float_first_minus_second_sign"],
            "float_split_tie": geom["trap"]["float_split_tie"],
            "u": geom["trap"]["u"],
        },
        "unit_norm": True,
        "vertices": 120,
    }


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n"


def rotate_h4(x):
    return tuple(sum(H4[i][j]*x[j] for j in range(4))/2.0 for i in range(4))


def make_blocks(kind, count, seed):
    rng = random.Random(seed)
    out = []
    for n in range(count):
        if kind == "gaussian":
            x = tuple(rng.gauss(0.0, 1.0) for _ in range(4))
        elif kind == "pcwsc":
            z = [rng.gauss(0.0, 1.0) for _ in range(4)]
            x = (1.55*z[0] + 0.42*z[1],
                 0.86*z[1] + 0.31*z[2],
                 0.49*z[2] + 0.19*z[3],
                 0.24*z[3])
        elif kind == "outlier":
            x = [0.035*rng.gauss(0.0, 1.0) for _ in range(4)]
            pivot = n % 4
            sign = -1.0 if (n//4) % 2 else 1.0
            x[pivot] += sign*(9.5 + 0.125*(n % 9))
            x = tuple(x)
        else:
            raise ValueError(("unknown distribution", kind))
        out.append(x)
    return out


def to_float_directions(vertices):
    return [float_vertex(v) for v in vertices]


def d4_vertices():
    return [v for v in generate_2i() if all(b == 0 for _, b in v)]


def octahedral_vertices():
    pts = set()
    invroot2 = math.sqrt(0.5)
    for axis in range(4):
        for sign in (-1.0, 1.0):
            p = [0.0]*4
            p[axis] = sign
            pts.add(tuple(p))
    for signs in product((-0.5, 0.5), repeat=4):
        pts.add(tuple(signs))
    for i, j in combinations(range(4), 2):
        for si, sj in product((-1.0, 1.0), repeat=2):
            p = [0.0]*4
            p[i] = si*invroot2
            p[j] = sj*invroot2
            pts.add(tuple(p))
    check(len(pts) == 48, ("2O cardinality", len(pts)))
    return sorted(pts)


def random_directions(seed, count=120):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        x = [rng.gauss(0.0, 1.0) for _ in range(4)]
        n = math.sqrt(sum(z*z for z in x))
        out.append(tuple(z/n for z in x))
    return out


def quantize_shell(z, directions, radii):
    best = None
    bestq = None
    for r in radii:
        for q in directions:
            dot = sum(a*b for a, b in zip(z, q))
            dist = sum(a*a for a in z) - 2.0*r*dot + r*r
            if best is None or dist < best:
                best = dist
                bestq = tuple(r*x for x in q)
    return bestq


def quantize_int2(z):
    levels = (-1.0, -1.0/3.0, 1.0/3.0, 1.0)
    return tuple(min(levels, key=lambda q: (x-q)*(x-q)) for x in z)


def evaluate_codebook(blocks, directions, radii, rotate):
    mse = cosine = 0.0
    for original in blocks:
        scale = max(abs(t) for t in original)
        if scale == 0.0:
            raise ValueError("zero block")
        x = rotate_h4(original) if rotate else original
        z = tuple(t/scale for t in x)
        q = quantize_shell(z, directions, radii) if directions is not None else quantize_int2(z)
        err = tuple(a-b for a, b in zip(z, q))
        mse += sum(e*e for e in err)/4.0
        nz = math.sqrt(sum(t*t for t in z))
        nq = math.sqrt(sum(t*t for t in q))
        cosine += 1.0 - sum(a*b for a, b in zip(z, q))/(nz*nq)
    n = len(blocks)
    return {"mse": mse/n, "cosine": cosine/n}


def ablation(vertices):
    dirs2i = to_float_directions(vertices)
    dsd4 = d4_vertices()
    dsd4f = to_float_directions(dsd4)
    octa = octahedral_vertices()
    random_books = [random_directions(20261212 + 97*s) for s in range(10)]
    distributions = {
        "gaussian": make_blocks("gaussian", 512, 8171),
        "pcwsc": make_blocks("pcwsc", 512, 8172),
        "outlier": make_blocks("outlier", 512, 8173),
    }
    # Radii are fixed before evaluation: a common unit-normalised shell and a
    # 2/3 ratio byte-aligned pair.  The remaining sixteen byte states are
    # reserved aliases and are never needed by nearest-neighbour search.
    books = [
        {"name": "2I-120", "bpw": math.log2(120)/4.0, "directions": dirs2i, "radii": (1.20,)},
        {"name": "2I-dual-256", "bpw": 2.0, "directions": dirs2i, "radii": (0.96, 1.44)},
        {"name": "D4-24", "bpw": math.log2(24)/4.0, "directions": dsd4f, "radii": (1.20,)},
        {"name": "2O-48", "bpw": math.log2(48)/4.0, "directions": octa, "radii": (1.20,)},
        {"name": "int2-hypercube", "bpw": 2.0, "directions": None, "radii": ()},
    ]
    result = {}
    for dist, blocks in distributions.items():
        result[dist] = {}
        for rot in (False, True):
            rkey = "H4" if rot else "unrotated"
            result[dist][rkey] = {}
            for book in books:
                row = evaluate_codebook(blocks, book["directions"], book["radii"], rot)
                row["bpw"] = book["bpw"]
                result[dist][rkey][book["name"]] = row
            seed_rows = []
            for book in random_books:
                seed_rows.append(evaluate_codebook(blocks, book, (1.20,), rot))
            result[dist][rkey]["random120-x10"] = {
                "mse": sum(r["mse"] for r in seed_rows)/len(seed_rows),
                "cosine": sum(r["cosine"] for r in seed_rows)/len(seed_rows),
                "bpw": math.log2(120)/4.0,
                "seed_count": len(seed_rows),
            }
    return {
        "samples_per_distribution": 512,
        "scale": "per-block absmax, shared scale excluded",
        "single_shell_radius": 1.20,
        "dual_shell_radii": [0.96, 1.44],
        "dual_shell_ratio": "2/3",
        "reserved_dual_states": 16,
        "results": result,
    }


def validate_witness(witness):
    vertices = witness["vertices"]
    check(len(vertices) == 120, "mutant cardinality")
    check(len(set(vertices)) == 120, "mutant duplicate")
    for v in vertices:
        check(unit_norm_ok(v), "mutant norm")
        check(tuple((-a, -b) for a, b in v) in vertices, "mutant antipode")
    check(spectrum(vertices) == witness["spectrum"], "mutant spectrum")
    check(witness["h4"] == H4 and h4_exact_ok(), "mutant H4")
    winners, value = exact_nearest(TRAP_U, vertices)
    check(tuple(winners) == tuple(witness["trap_tie"]) and value == (18, 18), "mutant Voronoi")
    zonal = [exact_moment(vertices, (2*k, 0, 0, 0)) for k in range(6)]
    check(zonal == witness["zonal"], "mutant moments")
    return True


def mutant_suite(geom):
    vertices = geom["vertices"]
    base = {
        "vertices": vertices,
        "spectrum": geom["spectrum"],
        "h4": H4,
        "trap_tie": list(TRAP_TIE),
        "zonal": geom["zonal"],
    }
    mutants = []

    def add(kind, maker):
        for n in range(12):
            w = deepcopy(base)
            maker(w, n)
            mutants.append((kind + ":" + str(n), w))

    add("broken-unit-norm", lambda w, n: w["vertices"].__setitem__(n, ((w["vertices"][n][0][0]+1, w["vertices"][n][0][1]),) + w["vertices"][n][1:]))
    add("duplicate-codeword", lambda w, n: w["vertices"].__setitem__(n, w["vertices"][(n+1) % 120]))
    def break_antipode(w, n):
        v = w["vertices"][n]
        anti = tuple((-a, -b) for a, b in v)
        pos = w["vertices"].index(anti)
        replacement = ((anti[0][0] + 2, anti[0][1]),) + anti[1:]
        w["vertices"][pos] = replacement
    add("non-antipodal", break_antipode)
    def bad_spectrum(w, n):
        key = sorted(w["spectrum"])[n % len(w["spectrum"])]
        w["spectrum"] = dict(w["spectrum"])
        w["spectrum"][key] += 1 + n % 3
    add("tampered-dot-spectrum", bad_spectrum)
    def bad_voronoi(w, n):
        w["trap_tie"] = list(w["trap_tie"])
        w["trap_tie"][n % 3] = (w["trap_tie"][n % 3] + 1 + n) % 120
    add("wrong-voronoi-argmax", bad_voronoi)
    def bad_h4(w, n):
        rows = [list(r) for r in w["h4"]]
        rows[n % 4][(n//4) % 4] += 1 + n % 2
        w["h4"] = tuple(tuple(r) for r in rows)
    add("broken-h4-orthogonality", bad_h4)
    rejected = 0
    failures = []
    for name, mutant in mutants:
        try:
            validate_witness(mutant)
            failures.append(name)
        except (ValueError, KeyError, TypeError):
            rejected += 1
    check(not failures, ("mutants accepted", failures))
    check(len(mutants) >= 60, "mutant count")
    return {"total": len(mutants), "rejected": rejected, "false_accepts": len(failures)}


def round_floats(obj):
    if isinstance(obj, float):
        return float(format(obj, ".12g"))
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): round_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v) for v in obj]
    return obj


def build_certificate(include_ablation=True):
    geom = geometry_certificate()
    core = core_certificate(geom)
    core_text = canonical_json(core)
    cert = {
        "study": "600cell-2i-spherical-11design-codebook",
        "weights": 0,
        "exactness": "coordinates (a,b) denote (a+b*sqrt(5))/4; no floating point in geometry certification",
        "geometry": {
            "spectrum": geom["spectrum"],
            "zonal_moments": [str(x) for x in geom["zonal"]],
            "degree12_actual": str(geom["degree12"]),
            "degree12_sphere": "33/1024",
            "covering": geom["covering"],
            "trap": geom["trap"],
        },
        "core_json_sha256": hashlib.sha256(core_text.encode("utf-8")).hexdigest(),
        "core_json": core_text,
        "mutants": mutant_suite(geom),
    }
    if include_ablation:
        cert["ablation"] = ablation(geom["vertices"])
    return round_floats(cert)


def main(argv):
    geom = geometry_certificate()
    if "--core-json" in argv:
        sys.stdout.write(canonical_json(core_certificate(geom)))
        return 0
    cert = build_certificate("--no-ablation" not in argv)
    output = "certificate.json"
    if "--output" in argv:
        output = argv[argv.index("--output") + 1]
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(cert, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({
        "ok": True,
        "output": output,
        "core_json_sha256": cert["core_json_sha256"],
        "mutants": cert["mutants"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
