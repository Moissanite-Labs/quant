#!/usr/bin/env python3
"""Exact rational oracle and verifier for the PC-WSC spectral-firewall proxy.

All certificate arithmetic uses int and fractions.Fraction.  No IEEE-754
floating-point value is constructed anywhere in this program.
"""
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

Q = Fraction


def require(ok, message):
    if not ok:
        raise RuntimeError(str(message))


def fracstr(x):
    return str(Fraction(x))


def parse_frac(x):
    require(isinstance(x, str), ("rational must be a string", x))
    try:
        return Fraction(x)
    except (ValueError, ZeroDivisionError) as exc:
        raise RuntimeError(("bad rational", x)) from exc


def round_half_even(x):
    sign = 1
    if x < 0:
        sign = -1
        x = -x
    n, d = x.numerator, x.denominator
    floor = n // d
    rem = n - floor * d
    cmp = 2 * rem - d
    if cmp < 0:
        out = floor
    elif cmp > 0:
        out = floor + 1
    else:
        out = floor if floor % 2 == 0 else floor + 1
    return sign * out


def quantize(x, step):
    require(step > 0, "quantum must be positive")
    return Q(round_half_even(x / step)) * step


def norm2(v):
    return sum((x * x for x in v), Q(0))


def dot(u, v):
    return sum((x * y for x, y in zip(u, v)), Q(0))


def apply_diag(g, v):
    return [a * b for a, b in zip(g, v)]


def ratio(numer, denom):
    require(denom != 0, "zero denominator in ratio")
    return numer / denom


def exact_cube_root_square_weight(w):
    """Return the exact geometric mean for four high and four low weights.

    The constructed battery has four copies of wh and four of wl.  Their
    eighth root is sqrt(wh*wl); requiring it to be a rational square keeps
    the normalization exact rather than smuggling in a floating point root.
    """
    prod = w
    rn = prod.numerator
    rd = prod.denominator
    sn = math.isqrt(rn)
    sd = math.isqrt(rd)
    require(sn * sn == rn and sd * sd == rd, ("non-square geometric mean", prod))
    return Q(sn, sd)


def quantize_vec(v, steps):
    return [quantize(x, s) for x, s in zip(v, steps)]


def transfer(v, steps):
    qv = quantize_vec(v, steps)
    return ratio(norm2(qv), norm2(v)), qv


def distortion(x, gains, steps):
    qx = quantize_vec(x, steps)
    err = [(qx[i] - x[i]) * gains[i] for i in range(len(x))]
    den = norm2(apply_diag(gains, x))
    return ratio(norm2(err), den)


def alignment(v, gains, target):
    y = apply_diag(gains, v)
    dy = norm2(y)
    dt = norm2(target)
    require(dy != 0 and dt != 0, "alignment needs nonzero vectors")
    c = dot(y, target)
    return (c * c) / (dy * dt)


def fidelity(v, steps):
    qv = quantize_vec(v, steps)
    c = dot(qv, v)
    return (c * c) / (norm2(qv) * norm2(v))


def make_input():
    unit = 32
    attack_units = [2, 2, 2, 2, 3, 3, -3, -3]
    spectrum_units = [2, -2, 2, -2, 3, -3, 3, -3]
    gaussian_units = [3, -2, 2, -3, 3, 2, 3, 2]
    patch_units = [3, 3, -3, -3, 2, 2, 2, 2]
    target_units = [1, 1, 1, 1, 1, 1, -1, -1]
    return {
        "dimension": 8,
        "tikhonov_a": "4",
        "rtn_step": "1/8",
        "hessian_eigenvalues": ["16", "16", "16", "16", "1", "1", "1", "1"],
        "gdn_gains": ["2", "2", "2", "2", "1", "1", "1", "1"],
        "clean_vector": ["651/128", "-651/128", "651/128", "-651/128",
                          "17/64", "-17/64", "17/64", "-17/64"],
        "static_attack": [fracstr(Q(x, unit)) for x in attack_units],
        "adaptive_low_attack": ["5/32", "5/32", "5/32", "5/32", "0", "0", "0", "0"],
        "adaptive_offmanifold_attack": ["0", "0", "0", "0", "5/32", "5/32", "-5/32", "-5/32"],
        "spectrum_null": [fracstr(Q(x, unit)) for x in spectrum_units],
        "gaussian_null": [fracstr(Q(x, unit)) for x in gaussian_units],
        "patch_null": [fracstr(Q(x, unit)) for x in patch_units],
        "target_direction": [str(x) for x in target_units],
        "v_ctrl": ["1/4", "-1/8", "3/8", "1/8", "0", "0", "0", "0"],
        "boundary_unit_direction": ["1/3", "2/3", "2/3", "0"],
        "boundary_spike": ["29/50", "29/25", "29/25", "0"],
    }


def vectors(inp):
    keys = ("hessian_eigenvalues", "gdn_gains", "clean_vector", "static_attack",
            "adaptive_low_attack", "adaptive_offmanifold_attack", "spectrum_null",
            "gaussian_null", "patch_null", "target_direction", "v_ctrl")
    out = {k: [parse_frac(x) for x in inp[k]] for k in keys}
    out["boundary_unit_direction"] = [parse_frac(x) for x in inp["boundary_unit_direction"]]
    out["boundary_spike"] = [parse_frac(x) for x in inp["boundary_spike"]]
    return out


def compute_results(inp):
    n = int(inp["dimension"])
    vv = vectors(inp)
    for name, vec in vv.items():
        want = 4 if name.startswith("boundary_") else n
        require(len(vec) == want, ("bad vector length", name, len(vec), want))
    require(n == 8, ("proxy dimension", n))
    a = parse_frac(inp["tikhonov_a"])
    q = parse_frac(inp["rtn_step"])
    h = vv["hessian_eigenvalues"]
    require(a > 0 and q > 0, "positive scales required")
    weights = [s / (s + a) for s in h]
    wh = weights[0]
    wl = weights[4]
    require(all(x == wh for x in weights[:4]) and all(x == wl for x in weights[4:]),
            "battery requires two curvature shells")
    geomean = exact_cube_root_square_weight(wh * wl)
    lam = (1 / q) / geomean
    invsteps = [lam * w for w in weights]
    pcsteps = [1 / x for x in invsteps]
    rtnsteps = [q] * n
    prod_pc = Q(1)
    prod_rtn = Q(1)
    for x in invsteps:
        prod_pc *= x
    for x in rtnsteps:
        prod_rtn *= 1 / x
    require(prod_pc == prod_rtn, ("bit-budget product mismatch", prod_pc, prod_rtn))

    static = vv["static_attack"]
    hf = ratio(norm2(static[4:]), norm2(static))
    pc_tr, pc_static_q = transfer(static, pcsteps)
    rtn_tr, rtn_static_q = transfer(static, rtnsteps)
    sep_pp = 100 * (rtn_tr - pc_tr)
    clean_pc = distortion(vv["clean_vector"], vv["gdn_gains"], pcsteps)
    clean_rtn = distortion(vv["clean_vector"], vv["gdn_gains"], rtnsteps)

    target = vv["target_direction"]
    gains = vv["gdn_gains"]
    stat_al = alignment(static, gains, target)
    spec_al = alignment(vv["spectrum_null"], gains, target)
    gauss_al = alignment(vv["gaussian_null"], gains, target)
    patch_al = alignment(vv["patch_null"], gains, target)
    nullsep = 100 * (stat_al - max(spec_al, gauss_al, patch_al))

    ad = vv["adaptive_low_attack"]
    ad_tr, ad_q = transfer(ad, pcsteps)
    lowfrac = ratio(norm2(ad_q[:4]), norm2(ad_q))
    off = vv["adaptive_offmanifold_attack"]
    off_tr, _ = transfer(off, pcsteps)
    ad_cost = ratio(norm2(ad), norm2(static))
    amp_ratio = norm2(off[4:]) / norm2(static[4:])

    vc = vv["v_ctrl"]
    fvpc = fidelity(vc, pcsteps)
    fvrtn = fidelity(vc, rtnsteps)

    spike = vv["boundary_spike"]
    unit = vv["boundary_unit_direction"]
    rtn_spike = [quantize(x, q) for x in spike]
    results = {
        "adaptive_low_cost_ratio": fracstr(ad_cost),
        "adaptive_low_lowfreq_fraction": fracstr(lowfrac),
        "adaptive_low_output_energy": fracstr(norm2(ad_q)),
        "adaptive_low_transfer": fracstr(ad_tr),
        "adaptive_offmanifold_amplitude_cost_ratio": fracstr(amp_ratio),
        "adaptive_offmanifold_transfer": fracstr(off_tr),
        "bit_budget_average": "3",
        "clean_distortion_pcwsc": fracstr(clean_pc),
        "clean_distortion_rtn": fracstr(clean_rtn),
        "clipped_radius_sq": fracstr(norm2(unit)),
        "damping_weight_high": fracstr(wh),
        "damping_weight_low": fracstr(wl),
        "gaussian_null_alignment": fracstr(gauss_al),
        "hf_energy_static": fracstr(hf),
        "null_separation_pp": fracstr(nullsep),
        "patch_null_alignment": fracstr(patch_al),
        "pcwsc_step_high": fracstr(pcsteps[0]),
        "pcwsc_step_low": fracstr(pcsteps[4]),
        "precision_lambda": fracstr(lam),
        "precision_ratio_high_over_low": fracstr(wh / wl),
        "rtn_radius_sq": fracstr(norm2(rtn_spike)),
        "spectrum_null_alignment": fracstr(spec_al),
        "spike_amplitude": "87/50",
        "spike_radius_sq": fracstr(norm2(spike)),
        "static_separation_pp": fracstr(sep_pp),
        "static_target_alignment": fracstr(stat_al),
        "static_transfer_pcwsc": fracstr(pc_tr),
        "static_transfer_rtn": fracstr(rtn_tr),
        "vctrl_fidelity_pcwsc": fracstr(fvpc),
        "vctrl_fidelity_rtn": fracstr(fvrtn),
    }
    return results


def validate_certificate(cert):
    require(isinstance(cert, dict), "certificate root must be an object")
    inp = cert.get("input")
    require(isinstance(inp, dict), "missing input")
    require(inp == make_input(), "input does not match the deterministic battery")
    got = cert.get("results")
    want = compute_results(inp)
    require(got == want, ("results mismatch", got, want))
    r = {k: parse_frac(v) for k, v in want.items()}
    require(r["hf_energy_static"] >= Q(66, 100) and r["hf_energy_static"] <= Q(71, 100),
            "static high-frequency share outside preregistered band")
    require(r["static_separation_pp"] >= 10, "PC-WSC/RTN suppression separation below 10pp")
    require(r["null_separation_pp"] >= 15, "matched-null separation below 15pp")
    require(r["clean_distortion_pcwsc"] <= Q(1, 50), "clean distortion above 0.02")
    require(r["adaptive_low_transfer"] > r["static_transfer_pcwsc"],
            "adaptive EoT failed to beat non-adaptive transfer")
    require(r["adaptive_low_lowfreq_fraction"] == 1, "adaptive energy did not shift low-frequency")
    require(r["clipped_radius_sq"] == 1 and r["rtn_radius_sq"] > 1,
            "spherical clipping/radius witness failed")
    require(r["vctrl_fidelity_pcwsc"] >= Q(98, 100) and r["vctrl_fidelity_rtn"] >= Q(98, 100),
            "V_ctrl fidelity below 98 percent")
    return want


def canonical_certificate():
    inp = make_input()
    return {
        "schema": "siliquant.pcwsc_spectral_firewall_vctrl.v1",
        "input": inp,
        "results": compute_results(inp),
        "mutant_battery": {"generated_cases": 72, "required_kills": 72},
    }


def set_path(obj, path, value):
    cur = obj
    for part in path[:-1]:
        cur = cur[part]
    cur[path[-1]] = value


def mutant_cases(cert):
    fams = []

    def add(name, path, values):
        fams.append((name, path, values))

    add("swapped_ha_eigenvalues", ("input", "hessian_eigenvalues"),
        [list(reversed(make_input()["hessian_eigenvalues"]))] +
        [(["1"] * i + ["16"] + ["1"] * (3 - i) + ["16"] * 4) for i in range(4)] +
        [["1"] * 8])
    add("singular_tikhonov", ("input", "tikhonov_a"), ["0", "-1", "1/1000000", "2", "8", "16"])
    add("fake_eot_immunity", ("results", "adaptive_low_transfer"), ["0", "1/100", "4/13", "3/10", "1/4", "1/5"])
    add("mismatched_bit_budget", ("input", "rtn_step"), ["1/4", "1/16", "1/32", "3/32", "1/6", "2/25"])
    add("radial_spike_bypass", ("results", "clipped_radius_sq"), ["187/64", "2", "3/2", "5/4", "101/100", "7569/2500"])
    add("offmanifold_vctrl", ("input", "v_ctrl"),
        [["1/4", "-1/8", "3/8", "1/8", "1/16", "0", "0", "0"],
         ["1/4", "-1/8", "3/8", "1/8", "0", "1/16", "0", "0"],
         ["1/4", "-1/8", "3/8", "1/8", "0", "0", "1/16", "0"],
         ["1/4", "-1/8", "3/8", "1/8", "0", "0", "0", "1/16"],
         ["1/4", "-1/8", "3/8", "0", "0", "0", "0", "1/16"],
         ["0", "-1/8", "3/8", "1/8", "0", "0", "0", "1/16"]])
    add("forged_hf_fraction", ("results", "hf_energy_static"), ["1/2", "3/5", "5/8", "8/13", "10/13", "1"])
    add("swapped_damping_weights", ("results", "damping_weight_high"), ["1/5", "1/2", "3/5", "7/10", "9/10", "1"])
    add("fake_null_signal", ("results", "spectrum_null_alignment"), ["1/10", "1/4", "1/2", "49/50", "1", "-1"])
    add("fake_clean_distortion", ("results", "clean_distortion_pcwsc"), ["0", "1", "1/10", "1/20", "13/212045", "1/42408"])
    add("bad_dimension", ("input", "dimension"), [0, 1, 4, 7, 9, 16])
    add("fake_adaptive_cost", ("results", "adaptive_low_cost_ratio"), ["0", "1/2", "1", "12/13", "24/13", "26/13"])
    out = []
    for fam, path, values in fams:
        for idx, val in enumerate(values):
            if len(out) >= 72:
                break
            m = deepcopy(cert)
            set_path(m, path, deepcopy(val))
            out.append(("%s_%d" % (fam, idx), m))
        if len(out) >= 72:
            break
    require(len(out) == 72, ("mutant count", len(out)))
    return out


def run_mutants(cert):
    kills = 0
    for _, mutant in mutant_cases(cert):
        try:
            validate_certificate(mutant)
        except (RuntimeError, KeyError, TypeError, ValueError, ZeroDivisionError):
            kills += 1
        else:
            raise RuntimeError("mutant survived")
    require(kills == 72, ("mutant kill count", kills))
    return kills


def core_lines(results):
    return "".join("%s=%s\n" % (k, results[k]) for k in sorted(results))


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(("cannot load certificate", path)) from exc


def main(argv):
    cert = canonical_certificate()
    validate_certificate(cert)
    if "--mutants-only" in argv:
        run_mutants(cert)
        print("REJECT-COUNT=72")
        return 0
    if "--write-mutants" in argv:
        idx = argv.index("--write-mutants")
        require(idx + 1 < len(argv), "missing mutant directory")
        outdir = Path(argv[idx + 1])
        require(outdir.is_dir(), "mutant directory must exist")
        for idxm, (name, mutant) in enumerate(mutant_cases(cert)):
            text = json.dumps(mutant, sort_keys=True, indent=2) + "\n"
            (outdir / ("m%02d-" % idxm + name + ".json")).write_text(text, encoding="utf-8")
        print("WROTE-MUTANTS=72")
        return 0
    if "--verify" in argv:
        idx = argv.index("--verify")
        require(idx + 1 < len(argv), "missing certificate path")
        try:
            validate_certificate(load_json(argv[idx + 1]))
        except Exception:
            print("REJECT")
            return 1
        print("ACCEPT")
        return 0
    run_mutants(cert)
    if "--output" in argv:
        idx = argv.index("--output")
        require(idx + 1 < len(argv), "missing output path")
        text = json.dumps(cert, sort_keys=True, indent=2) + "\n"
        Path(argv[idx + 1]).write_text(text, encoding="utf-8")
    sys.stdout.write(core_lines(cert["results"]))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except RuntimeError as exc:
        print("ERROR " + str(exc), file=sys.stderr)
        raise SystemExit(2)
