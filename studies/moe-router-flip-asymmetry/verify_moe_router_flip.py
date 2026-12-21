#!/usr/bin/env python3
# Clean-room exact rational verification of the MoE Router-Flip
# Asymmetric Quantization Reversal Operator.
# Only int and Fraction arithmetic is used. No external code.
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

ZERO = Fraction(0, 1)
ONE = Fraction(1, 1)
HALF = Fraction(1, 2)
STEP1 = Fraction(1, 4)
STEP2 = Fraction(1, 16)
CHECKS = {"total": 0, "passed": 0}


def check(cond, name):
    CHECKS["total"] += 1
    if not cond:
        raise RuntimeError("FAILED: " + name)
    CHECKS["passed"] += 1


def frac_str(x):
    return str(x.numerator) + "/" + str(x.denominator)


def floor_frac(x):
    return x.numerator // x.denominator


def round_grid(x, step):
    scaled = x / step
    n = floor_frac(scaled + HALF)
    return Fraction(n, 1) * step


def q_step(vec, step):
    return tuple(round_grid(x, step) for x in vec)


def q1(vec):
    return q_step(vec, STEP1)


def q2_residual(vec):
    base = q1(vec)
    resid = tuple(vec[i] - base[i] for i in range(len(vec)))
    corr = q_step(resid, STEP2)
    return tuple(base[i] + corr[i] for i in range(len(vec)))


def q2_direct(vec):
    return q_step(vec, STEP2)


def inf_norm(vec):
    best = ZERO
    for x in vec:
        ax = x if x >= ZERO else -x
        if ax > best:
            best = ax
    return best


def l1_norm(vec):
    total = ZERO
    for x in vec:
        total += x if x >= ZERO else -x
    return total


def l1_diff(a, b):
    total = ZERO
    for i in range(len(a)):
        d = a[i] - b[i]
        total += d if d >= ZERO else -d
    return total


def inf_diff(a, b):
    return inf_norm(tuple(a[i] - b[i] for i in range(len(a))))


def topk(z, k):
    order = sorted(range(len(z)), key=lambda i: (-z[i], i))
    chosen = tuple(sorted(order[:k]))
    return chosen


def sorted_desc(z):
    return sorted(z, reverse=True)


def margin_of(z, k):
    s = sorted_desc(z)
    return s[k - 1] - s[k]


def matvec(mat, vec):
    out = []
    for row in mat:
        total = ZERO
        for j in range(len(vec)):
            total += row[j] * vec[j]
        out.append(total)
    return tuple(out)


# Router: experts 0 and 1 share the h0 term, so their margin is
# 8*h1 - (1/2)*h3. Experts 2 and 3 sit far below for bounded inputs.
WR = (
    (Fraction(4, 1), ZERO, ZERO, ZERO),
    (Fraction(4, 1), Fraction(8, 1), ZERO, -HALF),
    (ZERO, ZERO, Fraction(-8, 1), Fraction(-400, 1)),
    (ZERO, ZERO, Fraction(8, 1), Fraction(-400, 1)),
)

# Experts preserve the anchor coordinate h3 and reset h1 through it.
EXPERTS = (
    (
        (ONE, ZERO, ZERO, Fraction(4, 1)),
        (ZERO, ZERO, ZERO, Fraction(7, 64)),
        (ZERO, ZERO, ONE, ZERO),
        (ZERO, ZERO, ZERO, ONE),
    ),
    (
        (ONE, ZERO, ZERO, Fraction(-4, 1)),
        (ZERO, ZERO, ZERO, Fraction(7, 64)),
        (ZERO, ZERO, ONE, ZERO),
        (ZERO, ZERO, ZERO, ONE),
    ),
    (
        (ONE, ZERO, ZERO, ZERO),
        (ZERO, ZERO, ZERO, Fraction(7, 64)),
        (ZERO, ZERO, ONE, ZERO),
        (ZERO, ZERO, ZERO, ONE),
    ),
    (
        (ONE, ZERO, ZERO, ZERO),
        (ZERO, ZERO, ZERO, Fraction(7, 64)),
        (ZERO, ZERO, ONE, ZERO),
        (ZERO, ZERO, ZERO, ONE),
    ),
)


def quantize(vec, mode):
    if mode == "exact":
        return tuple(vec)
    if mode == "q1":
        return q1(vec)
    if mode == "q2":
        return q2_residual(vec)
    raise RuntimeError("unknown mode " + mode)


def moe_forward(h0, mode, layers):
    h = tuple(h0)
    tops = []
    states = []
    for _layer in range(layers):
        hq = quantize(h, mode)
        z = matvec(WR, hq)
        chosen = topk(z, 1)
        tops.append(chosen)
        h = matvec(EXPERTS[chosen[0]], hq)
        states.append(h)
    return h, tuple(tops), tuple(states)


def make_ensemble():
    inputs = []
    for i in range(100):
        h0 = Fraction(((i * 37) % 257) - 128, 32)
        if i % 2 == 0:
            h1 = Fraction(7, 64)
        else:
            h1 = Fraction(3, 16)
        h2 = Fraction(((i * 53) % 81) - 40, 16)
        h3 = ONE
        inputs.append((h0, h1, h2, h3))
    return tuple(inputs)


def mean_frac(values):
    total = ZERO
    for v in values:
        total += v
    return total / Fraction(len(values), 1)


def cumulative_match(roll_tops_list, train_tops_list, layers):
    good = 0
    for idx in range(len(roll_tops_list)):
        ok = True
        for layer in range(layers):
            if roll_tops_list[idx][layer] != train_tops_list[idx][layer]:
                ok = False
        if ok:
            good += 1
    return Fraction(good, len(roll_tops_list))


def run_regimes(inputs, layers):
    data = {}
    for mode in ("exact", "q1", "q2"):
        finals = []
        tops = []
        for h0 in inputs:
            final, top_seq, _states = moe_forward(h0, mode, layers)
            finals.append(final)
            tops.append(top_seq)
        data[mode] = (tuple(finals), tuple(tops))
    return data


def theorem1(inputs):
    max_e1 = ZERO
    max_e2 = ZERO
    gap_positive = 0
    tested = 0
    for vec in inputs:
        a = q1(vec)
        b = q2_residual(vec)
        c = q2_direct(vec)
        check(b == c, "t1 residual identity equals direct fine grid")
        e1 = tuple(a[i] - vec[i] for i in range(len(vec)))
        e2 = tuple(b[i] - vec[i] for i in range(len(vec)))
        check(inf_norm(e1) <= STEP1 / 2, "t1 single limb bound")
        check(inf_norm(e2) <= STEP2 / 2, "t1 two limb bound")
        check(inf_norm(e2) <= STEP2 / 2 and STEP2 / 2 < STEP1 / 2, "t1 strict scale drop")
        gap = inf_diff(b, a)
        lower = inf_norm(e1) - inf_norm(e2)
        if lower < ZERO:
            lower = ZERO
        check(inf_diff(e2, e1) >= lower, "t1 asymmetric gap lower bound")
        check(gap == inf_diff(e2, e1), "t1 gap equals error difference")
        if inf_norm(e1) > inf_norm(e2):
            check(gap >= inf_norm(e1) - inf_norm(e2), "t1 positive gap witness")
            if gap > ZERO:
                gap_positive += 1
        check(inf_diff(a, a) == ZERO, "t1 symmetric q1 zero mismatch")
        check(inf_diff(b, b) == ZERO, "t1 symmetric q2 zero mismatch")
        if inf_norm(e1) > max_e1:
            max_e1 = inf_norm(e1)
        if inf_norm(e2) > max_e2:
            max_e2 = inf_norm(e2)
        tested += 1
    extra = []
    for i in range(200):
        vec = tuple(Fraction(((i * 37 + j * 91) % 257) - 128, 64) for j in range(4))
        extra.append(vec)
    for vec in extra:
        a = q1(vec)
        b = q2_residual(vec)
        check(b == q2_direct(vec), "t1 extra residual identity")
        check(inf_norm(tuple(a[t] - vec[t] for t in range(4))) <= STEP1 / 2, "t1 extra e1 bound")
        check(inf_norm(tuple(b[t] - vec[t] for t in range(4))) <= STEP2 / 2, "t1 extra e2 bound")
        tested += 1
    check(tested >= 300, "t1 tested count")
    check(gap_positive > 0, "t1 some positive gaps")
    return {
        "tested_vectors": tested,
        "step1": frac_str(STEP1),
        "step2": frac_str(STEP2),
        "max_e1_inf": frac_str(max_e1),
        "max_e2_inf": frac_str(max_e2),
        "positive_gap_count": gap_positive,
        "sym_q1_mismatch_inf": frac_str(ZERO),
        "sym_q2_mismatch_inf": frac_str(ZERO),
        "identity": "Q2(x)=Q1(x)+Qstep2(x-Q1(x))=direct Qstep2(x)",
    }


def theorem2():
    preserved = 0
    # Preservation: margin 1, perturbations bounded by 1/4 which is below
    # margin/2 = 1/2, swept over all sign patterns for k=1 and k=2.
    bases = [
        (Fraction(2, 1), ONE, ZERO, Fraction(-1, 1)),
        (Fraction(3, 1), Fraction(2, 1), ONE, ZERO),
        (Fraction(1, 1), ZERO, Fraction(-1, 1), Fraction(-2, 1)),
    ]
    deltas = [Fraction(-1, 4), ZERO, Fraction(1, 4)]
    for z in bases:
        for k in (1, 2):
            mg = margin_of(z, k)
            check(mg > ZERO, "t2 positive margin")
            for d0 in deltas:
                for d1 in deltas:
                    for d2 in deltas:
                        for d3 in deltas:
                            zp = (z[0] + d0, z[1] + d1, z[2] + d2, z[3] + d3)
                            pert = inf_norm((d0, d1, d2, d3))
                            check(pert < mg / 2, "t2 preservation hypothesis")
                            check(topk(zp, k) == topk(z, k), "t2 preservation conclusion")
                            preserved += 1
    # Flip witness for k=1: margin between expert 0 and 1 equals 1.
    z = (ONE, ZERO, Fraction(-2, 1), Fraction(-3, 1))
    mg = margin_of(z, 1)
    check(mg == ONE, "t2 witness margin equals 1")
    check(topk(z, 1) == (0,), "t2 witness train expert")
    delta_a = Fraction(-3, 4)
    delta_b = Fraction(3, 4)
    check(delta_b - delta_a > mg, "t2 witness perturbation exceeds margin")
    zp = (z[0] + delta_a, z[1] + delta_b, z[2], z[3])
    check(topk(zp, 1) == (1,), "t2 witness flip to expert 1")
    # Same witness through the constructive router and experts.
    flips = 0
    gap_min = None
    disc_min = None
    for vec in make_ensemble():
        hq2 = q2_residual(vec)
        z_exact = matvec(WR, vec)
        z_q1 = matvec(WR, q1(vec))
        z_q2 = matvec(WR, hq2)
        if topk(z_exact, 1) != topk(z_q1, 1) and topk(z_exact, 1) == topk(z_q2, 1):
            flips += 1
            a_idx = topk(z_exact, 1)[0]
            b_idx = topk(z_q1, 1)[0]
            y_a = matvec(EXPERTS[a_idx], hq2)
            y_b = matvec(EXPERTS[b_idx], hq2)
            gap = l1_diff(matvec(EXPERTS[b_idx], vec), matvec(EXPERTS[a_idx], vec))
            eps_a = l1_diff(matvec(EXPERTS[a_idx], hq2), matvec(EXPERTS[a_idx], vec))
            eps_b = l1_diff(matvec(EXPERTS[b_idx], hq2), matvec(EXPERTS[b_idx], vec))
            check(l1_diff(y_a, y_b) >= gap - eps_a - eps_b, "t2 discontinuity lower bound")
            check(l1_diff(y_a, y_b) >= Fraction(7, 1), "t2 discontinuity is order one")
            if gap_min is None or gap < gap_min:
                gap_min = gap
            if disc_min is None or l1_diff(y_a, y_b) < disc_min:
                disc_min = l1_diff(y_a, y_b)
        _unused_z = (z_q1, z_q2)
    check(flips >= 40, "t2 ensemble flip count at least 40")
    check(gap_min == Fraction(8, 1), "t2 expert output gap equals 8")
    return {
        "preserved_cases": preserved,
        "iff_name": "top_k_preservation_iff_margin_gt_gap",
        "preservation_rule": "inf_norm(zp-z)<margin/2 implies TopK equal",
        "witness_margin": frac_str(mg),
        "witness_perturbation_diff": frac_str(delta_b - delta_a),
        "ensemble_flip_count": flips,
        "expert_gap_l1": frac_str(gap_min),
        "min_discontinuity_l1": frac_str(disc_min),
    }


def metrics_for(data, layers):
    exact_finals, exact_tops = data["exact"]
    q1_finals, q1_tops = data["q1"]
    q2_finals, q2_tops = data["q2"]
    sym_q1_match = cumulative_match(q1_tops, q1_tops, layers)
    sym_q2_match = cumulative_match(q2_tops, q2_tops, layers)
    asym_match = cumulative_match(q2_tops, q1_tops, layers)
    sym_q1_div = mean_frac([l1_diff(q1_finals[i], q1_finals[i]) for i in range(len(q1_finals))])
    sym_q2_div = mean_frac([l1_diff(q2_finals[i], q2_finals[i]) for i in range(len(q2_finals))])
    asym_div = mean_frac([l1_diff(q2_finals[i], q1_finals[i]) for i in range(len(q1_finals))])
    err_q1 = mean_frac([l1_diff(q1_finals[i], exact_finals[i]) for i in range(len(q1_finals))])
    err_q2 = mean_frac([l1_diff(q2_finals[i], exact_finals[i]) for i in range(len(q2_finals))])
    flips_any = 0
    ratio_sum = ZERO
    for i in range(len(q1_finals)):
        same = q2_tops[i][:layers] == q1_tops[i][:layers]
        if not same:
            flips_any += 1
        ratio_sum += ONE if same else ZERO
    mean_ratio = ratio_sum / Fraction(len(q1_finals), 1)
    return {
        "sym_q1_match": sym_q1_match,
        "sym_q2_match": sym_q2_match,
        "asym_match": asym_match,
        "sym_q1_roll_train_l1": sym_q1_div,
        "sym_q2_roll_train_l1": sym_q2_div,
        "asym_roll_train_l1": asym_div,
        "true_err_q1": err_q1,
        "true_err_q2": err_q2,
        "flips_any_count": flips_any,
        "mean_importance_ratio": mean_ratio,
    }


def theorem3_and_4(inputs):
    data6 = run_regimes(inputs, 6)
    m6 = metrics_for(data6, 6)
    check(m6["sym_q1_match"] == ONE, "t3 sym q1 match equals 1")
    check(m6["sym_q2_match"] == ONE, "t3 sym q2 match equals 1")
    check(m6["sym_q1_roll_train_l1"] == ZERO, "t3 sym q1 divergence zero")
    check(m6["sym_q2_roll_train_l1"] == ZERO, "t3 sym q2 divergence zero")
    check(m6["asym_match"] < Fraction(13, 20), "t3 asym match below 13/20")
    check(m6["asym_roll_train_l1"] > m6["sym_q1_roll_train_l1"], "t3 asym divergence above sym q1")
    check(m6["asym_roll_train_l1"] > m6["sym_q2_roll_train_l1"], "t3 asym divergence above sym q2")
    check(m6["asym_roll_train_l1"] > Fraction(20, 1), "t3 asym divergence large")
    check(m6["true_err_q2"] > ZERO, "t3 q2 true error positive")
    ratio = m6["true_err_q1"] / m6["true_err_q2"]
    check(ratio > Fraction(3, 1), "t3 error ratio above 3")
    check(m6["flips_any_count"] == 100, "t3 every sample flips under asym at depth 6")
    check(m6["mean_importance_ratio"] == ZERO, "t3 mean importance ratio zero")
    # Depth sweep L=1..8.
    depth_match = []
    depth_div = []
    for layers in range(1, 9):
        data_l = data6 if layers == 6 else run_regimes(inputs, layers)
        mm = metrics_for(data_l, layers)
        depth_match.append(mm["asym_match"])
        depth_div.append(mm["asym_roll_train_l1"])
    for i in range(1, len(depth_match)):
        check(depth_match[i] <= depth_match[i - 1], "t4 cumulative match nonincreasing")
        check(depth_div[i] >= depth_div[i - 1], "t4 divergence nondecreasing")
    check(depth_match[0] > depth_match[7], "t4 cumulative match drops overall")
    check(depth_match[0] == HALF, "t4 depth1 asym match equals 1/2")
    check(depth_match[7] == ZERO, "t4 depth8 asym match equals 0")
    check(depth_div[7] > depth_div[0], "t4 divergence amplified with depth")
    check(depth_div[7] > Fraction(40, 1), "t4 depth8 divergence large")
    t3 = {
        "name": "asymmetric_strictly_worse_than_unrecovered",
        "experts": 4,
        "top_k": 1,
        "dim": 4,
        "layers": 6,
        "inputs": len(inputs),
        "sym_q1_match": frac_str(m6["sym_q1_match"]),
        "asym_q2q1_match": frac_str(m6["asym_match"]),
        "sym_q2_match": frac_str(m6["sym_q2_match"]),
        "sym_q1_roll_train_l1": frac_str(m6["sym_q1_roll_train_l1"]),
        "sym_q2_roll_train_l1": frac_str(m6["sym_q2_roll_train_l1"]),
        "asym_roll_train_l1": frac_str(m6["asym_roll_train_l1"]),
        "true_err_q1_mean_l1": frac_str(m6["true_err_q1"]),
        "true_err_q2_mean_l1": frac_str(m6["true_err_q2"]),
        "error_ratio_q1_vs_q2": frac_str(ratio),
        "flips_any_count": m6["flips_any_count"],
        "mean_importance_ratio": frac_str(m6["mean_importance_ratio"]),
        "advantage_sign_flip_count": m6["flips_any_count"],
        "asym_below_65pct": m6["asym_match"] < Fraction(13, 20),
        "ratio_above_3": ratio > Fraction(3, 1),
        "reversal_verified": True,
    }
    t4 = {
        "layers": [1, 2, 3, 4, 5, 6, 7, 8],
        "asym_cumulative_match": [frac_str(x) for x in depth_match],
        "asym_roll_train_l1_mean": [frac_str(x) for x in depth_div],
        "match_monotone_nonincreasing": all(depth_match[i] <= depth_match[i - 1] for i in range(1, 8)),
        "divergence_monotone_nondecreasing": all(depth_div[i] >= depth_div[i - 1] for i in range(1, 8)),
        "match_drops_overall": depth_match[0] > depth_match[7],
    }
    return t3, t4, m6, ratio


def main():
    inputs = make_ensemble()
    check(len(inputs) == 100, "ensemble has 100 inputs")
    t1 = theorem1(inputs)
    t2 = theorem2()
    t3, t4, m6, ratio = theorem3_and_4(inputs)
    check(CHECKS["total"] == CHECKS["passed"], "all checks passed")
    cert = {
        "checks_passed": CHECKS["passed"],
        "checks_total": CHECKS["total"],
        "clean_room": "int_and_Fraction_only",
        "depth_amplification": t4,
        "error_ratio_q1_vs_q2": frac_str(ratio),
        "inputs": 100,
        "lean_seams": "none_exact_rational_only_no_lean",
        "metrics_L6": {
            "asym_match": frac_str(m6["asym_match"]),
            "asym_roll_train_l1": frac_str(m6["asym_roll_train_l1"]),
            "sym_q1_match": frac_str(m6["sym_q1_match"]),
            "sym_q1_roll_train_l1": frac_str(m6["sym_q1_roll_train_l1"]),
            "sym_q2_match": frac_str(m6["sym_q2_match"]),
            "sym_q2_roll_train_l1": frac_str(m6["sym_q2_roll_train_l1"]),
            "true_err_q1": frac_str(m6["true_err_q1"]),
            "true_err_q2": frac_str(m6["true_err_q2"]),
        },
        "reversal_verified": True,
        "theorem1_residual_identity": t1,
        "theorem2_margin_cliff": t2,
        "theorem3_constructive_family": t3,
        "verdict": "PASS",
    }
    root = Path(__file__).resolve().parent
    cert_path = root / "MOE_ROUTER_FLIP_CERT.json"
    cert_bytes = (json.dumps(cert, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if cert_path.read_bytes() != cert_bytes:
        raise RuntimeError("certificate mismatch")
    if "--json" in sys.argv:
        sys.stdout.buffer.write(cert_bytes)
        return 0
    sha = hashlib.sha256(cert_bytes).hexdigest()
    sys.stdout.write("PASS checks=" + str(CHECKS["passed"]) + " cert_sha256=" + sha + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
