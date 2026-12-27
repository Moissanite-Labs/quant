"""Change executable expressions in memory. A crash is not a killed mutant."""

from fractions import Fraction as F
from pathlib import Path


class Mismatch(Exception):
    pass


def check(name, ok):
    if not ok:
        raise Mismatch(name)


def probe(name, c):
    if name == "census":
        check(name, c["census"]() == [8008, 448, 0])
    elif name == "grid":
        check(name, c["shift_counts"](range(48), 16, 64) == (9,)*16)
        check(name, c["shift_counts"]([F(-1, 2)], 4, 16) == (1, 0, 0, 1))
    elif name == "cut":
        for x, j, lift in ((2, 1, 10), (4, 0, 4), (-1, 1, 7)):
            check(name, c["safe_cut"]([x], F(1)) == (j, (lift,)))
    elif name == "gap":
        for steps in ((F(1, 3), F(-1, 4)), (F(0), F(-1, 7))):
            diff = 4*sum(u*u for u in steps)
            check(name, c["cut_gap"]([-24, F(1, 2)], steps, 1) == (diff, 288*diff))
    elif name == "split":
        for k in range(16):
            for p in range(8):
                offset = F(k-16*(k >= 8), 8)
                vals = c["levels"](k, p)
                for j in range(8):
                    a, b = vals[2*j:2*j+2]
                    center = 4*j-14+offset
                    check(name, a+b == 2*center and b-a == (abs(center)/4 if p == j else 2))
    elif name == "frame":
        # Columns of the signed forward matrix and rows of its transpose.
        for j in range(16):
            e = [int(i == j) for i in range(16)]
            sign = -1 if j in (0, 1, 2, 4, 8, 15) else 1
            expected = tuple(sign*F((-1)**((j & i).bit_count()), 4) for i in range(16))
            check(name, c["walsh"](c["signed"](e)) == expected)
            check(name, c["signed"](c["walsh"](expected)) == tuple(e))
    elif name == "packet":
        x = [0]*16
        x[0] = 1
        check(name, c["decode"](c["encode"](x)) == tuple(x))
        check(name, c["decode"](c["encode"]([0]*16)) == (0,)*16)
    elif name in ("frame-qr", "triangle-qr", "product-qr", "source-qr", "polynomial"):
        identity = ((1, 0), (0, 1))
        b = ((3, 0), (4, 1))
        if name == "polynomial":
            q = ((F(3, 5), F(-4, 5)), (F(4, 5), F(3, 5)))
            r = ((5, F(4, 5)), (0, F(3, 5)))
            check(name, c["qr_polynomial"](b, q, r) == (1, -26, 9))
            return
        scale = ((2, 0), (0, 1))
        cases = {"frame-qr": (scale, scale, identity), "triangle-qr": (b, identity, b),
                 "product-qr": (b, identity, identity),
                 "source-qr": (b, ((F(-2516582, 4194304), F(-3355443, 4194304)),
                                   (F(1104543, 4194304), F(4511149, 4194304))),
                               ((F(-5242879, 1048576), F(-3355443, 4194304)),
                                (F(1, 2097152), F(-5033165, 8388608))))}
        try:
            c["qr_polynomial"](*cases[name])
        except ValueError:
            return
        raise Mismatch(name)
    else:
        raise ValueError(name)


CHANGES = [
    ("cyclic in place of xor", "census", "(i ^ k) in s", "(i+k) % 16 in s"),
    ("xor in place of cyclic", "census", "(i+k) % 16 in s", "(i ^ k) in s"),
    ("omit translate", "census", "for k in range(1, 16))", "for k in range(1, 5))"),
    ("open grid window", "grid", "(k-v) % n) <= 1", "(k-v) % n) < 1"),
    ("wrong grid period", "grid", "4 * n * exact(x)", "3 * n * exact(x)"),
    ("accept unsafe boundary", "cut", "period-y) > 2*length", "period-y) >= 2*length"),
    ("maximize cut energy", "cut", "min(safe)[1:]", "max(safe)[1:]"),
    ("omit outer endpoint", "gap", "energies[0]+energies[3]", "energies[0]+energies[2]"),
    ("double mean gap", "gap", "72*n*n*gap", "144*n*n*gap"),
    ("lose parent mass", "split", "[center-gap, center+gap]", "[center-gap, center-gap]"),
    ("erase tilt", "split", "gap = abs(center) / 8", "gap = 1"),
    ("unsigned shift", "split", "F(k if k < 8 else k-16, 16)", "F(k, 16)"),
    ("omit mask sign", "frame", "4, 8, 15)", "4, 8, 14)"),
    ("omit inverse scale", "frame", "x / 4 for x in a", "x for x in a"),
    ("forward as inverse", "packet", "return signed(walsh([peak*book[i]/15 for i in codes]))",
     "return walsh(signed([peak*book[i]/15 for i in codes]))"),
    ("trust returned factors", "source-qr", "if gram != [[1, 0], [0, 1]]:",
     "if True:\n        return (1, -26, 9)\n    if gram != [[1, 0], [0, 1]]:"),
    ("skip frame", "frame-qr", "if gram != [[1, 0], [0, 1]]:", "if False:"),
    ("skip triangle", "triangle-qr", "if r[1][0] != 0:", "if False:"),
    ("skip reconstruction", "product-qr", "if product != b:", "if False:"),
    ("unsquared determinant", "polynomial", "det**2)", "det)"),
]


def exercise():
    path = Path(__file__).with_name("codec.py")
    text = path.read_text()

    def load(source):
        env = {"__name__": "study_codec"}
        exec(compile(source, path.name, "exec"), env)
        return env

    good = load(text)
    for target in dict.fromkeys(row[1] for row in CHANGES):
        probe(target, good)
    for label, target, old, new in CHANGES:
        if old not in text:
            raise ValueError(f"missing mutation site: {label}")
        mutant = load(text.replace(old, new, 1))
        try:
            probe(target, mutant)
        except Mismatch as exc:
            if exc.args == (target,):
                continue
            raise
        raise ValueError(f"surviving mutant: {label}")
    return len(CHANGES)
