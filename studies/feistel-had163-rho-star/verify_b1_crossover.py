"""Offline B1 experiment. The integer payload decoder needs no codebook."""

import argparse
from fractions import Fraction as Q
import hashlib
import json
import math
import random
import resource
import statistics
import struct


E, DIN, DOUT, N = 32, 32, 16, 128
WUNIT, XUNIT, GUNIT = 4096, 32, 256
MASK, M1, M2 = (1 << 32) - 1, 0xCFCCB83F, 0x85EBCA6B
SEEDS = (101, 211, 307, 401, 503)
PRUNED = ("A", "B", "B_EF")
FULL = ("C", "D_noEF", "D", "D_totmatched")
ARMS = PRUNED + FULL
VECTORS = ((0, 0), (1, 0x5665C205), (0x12345678, 0x90402862),
           (0x80000000, 0xE5358000), (MASK, 0xBC89599C))
REGIMES = ("zipf_0.0", "zipf_0.7", "zipf_1.1", "zipf_1.5", "zipf_2.0",
           "zipf_3.0", "switch", "dead", "near_dead")


def require(ok, code):
    if not ok:
        raise ValueError(code)


def dot(x, y):
    return sum(map(int.__mul__, x, y))


def energy(x):
    return dot(x, x)


def combine(x, y, sign=1):
    return [a + sign * b for a, b in zip(x, y, strict=True)]


def make_h():
    h = [[1]]
    for _ in range(4):
        h = [r + r for r in h] + [r + [-a for a in r] for r in h]
    for row in h[:4]:
        for j in (3, 7, 11, 15):
            row[j] *= -1
    return h


H = make_h()
HT = list(zip(*H))


def check_h(h):
    require(len(h) == 16 and all(len(r) == 16 and all(abs(x) == 1 for x in r)
                                 for r in h) and h[0][3] != h[3][0] and
            all(dot(r, s) == 16 * (i == j) for i, r in enumerate(h)
                for j, s in enumerate(h)), "NEGCTRL_B1_HAD163_CORRUPT")


def budget(e, b, share=1):
    bits = e * b * DIN * DOUT
    require(bits == 32768, "NEGCTRL_B1_BUDGET_MISMATCH")
    bitmap = 32 if e < E else 0
    scale_bits = e * (DOUT // share) * 16
    total = bits + scale_bits + bitmap
    return dict(payload=bits, scale_bits=scale_bits, bitmap_bits=bitmap,
                total=total, amortized_bpw=str(Q(total, E * DIN * DOUT)))


def split_check(cal, test):
    def keys(rows):
        return ({i for i, _ in rows},
                {hashlib.sha256(struct.pack(f"<{len(x)}q", *x)).digest() for _, x in rows})
    ci, cx = keys(cal)
    ti, tx = keys(test)
    require(len(ci) == len(cal) and len(ti) == len(test) and
            ci.isdisjoint(ti) and cx.isdisjoint(tx), "NEGCTRL_B1_CALIB_LEAKAGE")


def cs(a, b, cross):
    require(min(a, b) >= 0 and cross**2 <= 4 * a * b,
            "NEGCTRL_B1_CAUCHY_SCHWARZ_BROKEN")


def verdict(h, l, rho):
    return (1 - l) * rho > l - h


def check_dead(no_tail_routes, partition, pair, arm):
    if no_tail_routes:
        require(partition["ep"] == partition["dp"] == partition["dc"] ==
                pair["prune_cross"] == 0, "DEAD_ROUTE_ACCOUNTING")
        delta = pair["kept_quant_energy"] - partition["dk"]
        expected = "D" if delta > 0 else arm if delta < 0 else "tie"
        require(pair["measured_winner"] == expected, "NEGCTRL_B1_DEAD_TAIL_INVERSION")


def expect_rejection(code, fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        require(str(exc) == code, "CONTROL_WRONG_EXCEPTION")
    else:
        raise ValueError("CONTROL_ACCEPTED: " + code)
    return code


def check_mult(m):
    # This pair collides under every even multiplier modulo 2^32.
    require((m * (1 << 31)) & MASK != 0, "NEGCTRL_B1_FEISTEL_EVEN_MULT")


def perm(x):
    w = (x * M1) & MASK
    l, r = w >> 16, w & 65535
    f = ((r * M2) & MASK) >> 16
    return ((r << 16) | (l ^ f)) * M2 & MASK


def unperm(x):
    w = x * 0xA5CB9243 & MASK
    r = w >> 16
    l = (w & 65535) ^ (((r * M2) & MASK) >> 16)
    return ((l << 16) | r) * 0x321337BF & MASK


def bf16(bits):
    return math.ldexp(128 + (bits & 127), ((bits >> 7) & 255) - 134)


def biased_weights(w):
    # Four parallel sums of two nibbles. Each biased byte is 4..124.
    return (((w & 0x0F0F0F0F) + ((w >> 4) & 0x0F0F0F0F)) << 2) + 0x04040404


def emission(state, phase):
    packed = biased_weights(perm(state + 1))
    lane = packed >> (8 * phase) & 255
    return (int(bf16(lane | 0x4300)) - 192) // 4


def exact_oracle():
    check_h(H)
    for k in range(16):
        spike = [7 * (i == k) for i in range(16)]
        z = [dot(r, spike) for r in H]
        require(energy(z) == 16 * energy(spike) and
                16 * max(x*x for x in z) == energy(z), "SPIKE")
    rng = random.Random(71291)
    for m, inv in ((M1, 0x321337BF), (M2, 0xA5CB9243)):
        check_mult(m)
        require(m * inv & MASK == 1, "INVERSE")
    for x, y in VECTORS:
        require(perm(x) == y and unperm(y) == x, "PERM32_SHARED_VECTORS")
    for b in (2, 4):
        payload, scale = rtn([0]*DIN, b)
        require(scale == 0 and decode_row(payload, scale, b, True) == [0]*DIN, "RTN_ZERO")
    for x in [0, 1, MASK, 1 << 31] + [rng.getrandbits(32) for _ in range(512)]:
        require(unperm(perm(x)) == x and perm(unperm(x)) == x, "ROUNDTRIP")
        for k in range(4):
            byte = perm(x) >> (8 * k) & 255
            require((biased_weights(perm(x)) >> (8*k) & 255) ==
                    4 + 4 * ((byte >> 4) + (byte & 15)), "SWAR")
    require(all(bf16(0x4300 | i) == 128 + i for i in range(129)) and
            bf16(0x4300 | 129) == 258, "BF16_BOUNDARY")
    require(256*2 == 128*4 and 32*2 == 16*4, "BUDGET")
    witnesses = {}
    for l, expected in ((Q(1, 10), Q(1, 24)), (Q(1, 4), Q(1, 4))):
        h = Q(1, 16)
        t = (l-h)/(1-l)
        require(t == expected, "RHO_STAR")
        for rho in (0, t/2, t, t*2):
            full, prune = l*(1+rho), rho+h
            require((full < prune) == verdict(h, l, rho) and
                    (full == prune) == (rho == t), "THRESHOLD")
        witnesses[str(l)] = str(t)
    for _ in range(100):
        # Intentionally use rational gates AND rational outputs; no benchmark codec.
        ys = [[Q(rng.randrange(-20, 21), 7) for _ in range(8)] for _ in range(4)]
        qs = [[Q(round(v*2), 2) for v in row] for row in ys[:2]]
        gs = [Q(rng.randrange(8), 9) for _ in ys]
        def routed(rows, gates):
            return [sum(g*a for g, a in zip(gates, col, strict=True))
                    for col in zip(*rows)]
        true, pred = routed(ys, gs), routed(qs, gs[:2])
        p = routed(ys[2:], gs[2:])
        q = routed([combine(y, v, -1) for y, v in zip(ys, qs)], gs[:2])
        err = combine(true, pred, -1)
        a, b, loss = (sum(z*z for z in row) for row in (p, q, err))
        c = 2 * sum(x*y for x, y in zip(p, q))
        cs(a, b, c)
        require(err == combine(p, q) and loss == a+b+c and loss <= 2*(a+b),
                "ROUTED_IDENTITY")
    sylvester = [[(-1)**((i & j).bit_count() % 2) for j in range(16)] for i in range(16)]
    controls = []
    for suffix, fn, args in (
        ("BUDGET_MISMATCH", budget, (15, 4)),
        ("HAD163_CORRUPT", check_h, (sylvester,)),
        ("FEISTEL_EVEN_MULT", check_mult, (M1-1,)),
        ("CALIB_LEAKAGE", split_check, ([(0, [2, -3])], [(1, [2, -3])])),
        ("CAUCHY_SCHWARZ_BROKEN", cs, (4, 9, 13)),
    ):
        controls.append(expect_rejection("NEGCTRL_B1_" + suffix, fn, *args))
    return dict(witnesses=witnesses, rejected=controls, rational_moe_trials=100,
                perm32_vectors=VECTORS, bf16_first_break=129)


def weights(seed):
    rng = random.Random(seed)
    result = []
    for e in range(E):
        rows = []
        for i in range(DOUT):
            row = []
            for j in range(DIN):
                # t_5, unit variance, with two persistent high-energy columns.
                t = rng.gauss(0, 1) * math.sqrt(3 / rng.gammavariate(2.5, 2))
                row.append(round(WUNIT * t * (2.8 if j in (2, 21) else 1)))
            if i % 4 == 0:
                row[(3*e + 7*i) % DIN] += rng.choice((-12, 12))*WUNIT
            rows.append(row)
        result.append(rows)
    return result


def tokens(seed, start):
    rng = random.Random(seed)
    result = []
    for t in range(N):
        factors = [rng.gauss(0, 1) for _ in range(4)]
        x = [round(XUNIT * (rng.gauss(0, 0.8) + factors[j//8] * (1.4 if j%2 else -1))
                   * (2 if j%11 == 0 else 1)) for j in range(DIN)]
        result.append((start+t, x))
    return result


def routes(seed, regime, keep=None):
    rng = random.Random(seed)
    head = list(range(16)) if keep is None else keep
    tail = [e for e in range(E) if e not in head]
    out = []
    for _ in range(N):
        switch = False
        if regime == "near_dead":
            # Every tail is exercised; squared gate ratio (23/233)^2, not a loss target.
            out.append((rng.choice(head), 233, rng.choice(tail), 23, False))
            continue
        if regime == "dead":
            population, s = head, 0
        elif regime == "switch":
            switch = rng.random() < 0.15
            population = tail if switch else head
            s = 0 if switch else 1.5
        else:
            population, s = range(E), float(regime[5:])
        probs = [(i+1)**-s for i in range(len(population))]
        e = rng.choices(population, weights=probs)[0]
        probs[population.index(e)] = 0
        f = rng.choices(population, weights=probs)[0]
        g = rng.choice((144, 160, 176, 192))
        out.append((e, g, f, GUNIT-g, switch))
    return out


def rtn(row, b):
    # Exact least-squares search over every representable row scale and
    # symmetric odd-level RTN code. Sweep assignment changes, not 65535 grids.
    top = (1 << b)-1
    mags = list(map(abs, row))
    events = {}
    xy, yy = top * sum(mags), len(row)*top**2
    for w in mags:
        for level in range(top, 1, -2):
            boundary = w//(level-1)+1
            if boundary <= 65535:
                dx, dy = events.get(boundary, (0, 0))
                events[boundary] = dx-2*w, dy-4*(level-1)
    left, best, scale = 1, 0, 0
    events[65536] = (0, 0)
    for right, (dx, dy) in sorted(events.items()):
        if right > left:
            s = max(left, min(right-1, (2*xy+yy)//(2*yy)))
            obj = s*(s*yy-2*xy)
            if obj < best:
                best, scale = obj, s
        xy, yy, left = xy+dx, yy+dy, right
    codes = [min(top, 2*(w//(2*scale))+1) if scale else 1 for w in mags]
    payload = 0
    for k,w in zip(codes,row):
        level = k if w >= 0 else -k
        payload = (payload << b) | ((level+top)//2)
    q = decode_row(payload, scale, b, True)
    require(sum((4*w-v)**2 for w,v in zip(row,q,strict=True)) == 16*(energy(row)+best),
            "RTN_MINIMUM")
    return payload, scale


def rotate(row):
    return [[dot(h, row[off:off+16]) for h in H] for off in (0, 16)]


def calibration(w, cal, rr):
    diag = [[0]*DIN for _ in w]
    grams = [[[[0]*16 for _ in H] for _ in range(2)] for _ in w]
    hits = [0]*E
    for (_, x), (e, g, f, h, _) in zip(cal, rr, strict=True):
        z = rotate(x)
        for k, gate in ((e,g),(f,h)):
            hits[k] += 1
            for j,a in enumerate(x):
                diag[k][j] += (gate*a)**2
            for block, gram in zip(z, grams[k]):
                for i, a in enumerate(block):
                    grow, factor = gram[i], gate*gate*a
                    for j in range(i+1):
                        grow[j] += factor*block[j]
    scores = [sum(dot([a*a for a in row], di) for row in rows)
              for rows, di in zip(w, diag)]
    keep = sorted(sorted(range(E), key=lambda e: (-scores[e],e))[:16])
    return keep, [[factor_gram(m, n) for m in g] for g,n in zip(grams,hits)]


def factor_gram(m, hits):
    # Reverse Cholesky G=U U^T. At step j the measured residual is
    # sum_{i<=j} (w_i-q_i) U_ij. Damping and the gate use cal only.
    diag = [r[i] for i,r in enumerate(m)]
    if hits < 8 or max(diag) <= 2*min(diag):
        return None
    avg = sum(diag)/16
    u = [[0.0]*16 for _ in H]
    for i in reversed(range(16)):
        for j in range(i, -1, -1):
            a = m[i][j]/avg + (0.15 if i == j else 0)
            v = a - sum(u[i][k]*u[j][k] for k in range(i+1,16))
            u[j][i] = math.sqrt(v) if j == i else v/u[i][i]
    require(all(math.isclose(sum(a*b for a,b in zip(u[i],u[j])),
                             m[i][j]/avg+(0.15 if i == j else 0), abs_tol=1e-12)
                for i in range(16) for j in range(i+1)), "ACTGRAM_FACTOR")
    return u


STATE_MASK, BEAM = 63, 16


def sections(b):
    # Encoder-only branch labels. The actual payload decoder below regenerates
    # every emission arithmetically; the model carries no table or initial state.
    return [[[(s, emission(s,phase)) for s in range(k,k+(1<<b))]
             for k in range(0, STATE_MASK+1, 1<<b)] for phase in range(4)]


def encode_block(target, b, graph, u):
    # target in scale units. Each survivor holds one packed b-bit prefix.
    beam = [(0.0, 0, ())]
    for i, value in enumerate(target):
        prefix_mask = STATE_MASK >> b
        branches = graph[i%4]
        candidates = {}
        prefixes = set()
        if u is None:
            for cost, path, _ in beam:
                prefix = path & prefix_mask
                if prefix in prefixes:
                    continue
                prefixes.add(prefix)
                for s, level in branches[prefix]:
                    new = (cost+(value-level)**2, (path<<b) | (s & ((1<<b)-1)), ())
                    candidates[s] = new
        else:
            # Histories reaching the same state can have different Gram
            # feedback. Compare them before retaining one survivor per state.
            d = u[i][i]
            for cost, path, feedback in beam:
                center = value*d + (feedback[0] if feedback else 0)
                for s, level in branches[path & prefix_mask]:
                    score = cost+(center-level*d)**2
                    old = candidates.get(s)
                    p = (path<<b) | (s & ((1<<b)-1))
                    if old is None or (score,p) < (old[0],old[1]):
                        candidates[s] = (score,p,feedback,value-level)
        picked = sorted(candidates.values())[:BEAM]
        if u is None or i == 15:
            beam = picked
        else:
            tail = u[i][i+1:]
            beam = [(cost, p, tuple(a+delta*k for a,k in zip(
                fb[1:] if fb else (0.0,)*len(tail), tail)))
                    for cost,p,fb,delta in picked]
    return beam[0][1]


def decode_block(path, b):
    require(0 <= path < 1 << (16*b), "TRELLIS_PAYLOAD")
    state, seq = 0, []
    for i in range(16):
        sym = path >> (b*(15-i)) & ((1<<b)-1)
        state = ((state<<b) | sym) & STATE_MASK
        seq.append(emission(state,i%4))
    return seq


def trellis_expert(rotated, b, graph, factors, share=1):
    rows = []
    for i in range(0, DOUT, share):
        group = rotated[i:i+share]
        values = [a/4 for row in group for block in row for a in block]
        rms = math.sqrt(sum(a*a for a in values)/len(values))
        scale = max(1, min(65535, round(max(rms/6.5, max(map(abs, values))/15))))
        for row in group:
            payload = 0
            for block, u in zip(row, factors, strict=True):
                path = encode_block([a/(4*scale) for a in block], b, graph, u)
                payload = (payload << (16*b)) | path
            rows.append((payload, scale))
    return rows


def decode_row(payload, scale, b, scalar):
    if scalar:
        top = (1 << b)-1
        return [4*scale*(2*((payload >> (b*i)) & top)-top) for i in reversed(range(DIN))]
    mask = (1 << (16*b))-1
    row = []
    for shift in (16*b, 0):
        levels = decode_block((payload >> shift) & mask, b)
        row.extend(scale*dot(h, levels) for h in HT)
    return row


def layout(arm):
    return (16, 4, 1) if arm in PRUNED else (32, 2, 2 if arm == "D_totmatched" else 1)


def pack_model(arm, keep, model):
    ecount, b, share = layout(arm)
    ids = keep if arm in PRUNED else range(E)
    blob = bytearray()
    if arm in PRUNED:
        blob.extend(sum(1 << e for e in ids).to_bytes(4, "little"))
    for e in ids:
        for i in range(0, DOUT, share):
            group = model[e][i:i+share]
            scale = group[0][1]
            require(all(s == scale for _, s in group), "SHARED_SCALE")
            blob.extend(scale.to_bytes(2, "little"))
            for payload, _ in group:
                blob.extend(payload.to_bytes(DIN*b//8, "big"))
    require(8*len(blob) == budget(ecount, b, share)["total"], "PACKED_STORAGE")
    return bytes(blob)


def unpack_model(arm, blob):
    ecount, b, share = layout(arm)
    off = 0
    def read(n, order):
        nonlocal off
        field = blob[off:off+n]
        require(len(field) == n, "TRUNCATED_MODEL")
        off += n
        return int.from_bytes(field, order)
    bitmap = read(4, "little") if arm in PRUNED else (1 << E)-1
    require(bitmap.bit_count() == ecount, "PACKED_EXPERT_COUNT")
    model = {}
    for e in range(E):
        if bitmap & (1 << e):
            rows = []
            for _ in range(0, DOUT, share):
                scale = read(2, "little")
                for _ in range(share):
                    rows.append(decode_row(read(DIN*b//8, "big"), scale, b, arm in ("A", "C")))
            model[e] = rows
    require(off == len(blob), "TRAILING_MODEL_BYTES")
    return model


def routed_records(w, codecs, test, rr, keep):
    keep = set(keep)
    ek = ep = tail_routes = 0
    residual = {a: dict(dk=0, dp=0, dc=0) for a in FULL}
    pk = dict.fromkeys(PRUNED, 0)
    pc = pk.copy()
    data = {arm: [] for arm in ARMS}
    zero = [0]*DOUT
    for (_, x), (e,g,f,h,switch) in zip(test, rr, strict=True):
        def parts(model, unit, pruned=False):
            a = zero if pruned and e not in keep else [unit*g*dot(row,x) for row in model[e]]
            b = zero if pruned and f not in keep else [unit*h*dot(row,x) for row in model[f]]
            core = combine(a if e in keep else zero, b if f in keep else zero)
            tail = combine(a if e not in keep else zero, b if f not in keep else zero)
            return core, tail
        k, p = parts(w,4)
        y = combine(k,p)
        signal = energy(y)
        require(signal > 0, "ZERO_TOKEN_SIGNAL")
        ek += energy(k)
        ep += energy(p)
        tail_routes += int(g != 0 and e not in keep) + int(h != 0 and f not in keep)
        mass = g*(e in keep)+h*(f in keep)
        for arm in ARMS:
            kq, pq = parts(codecs[arm],1,arm in pk)
            if arm in pk:
                pred = kq
                qerr = combine(k,kq,-1)
                pk[arm] += energy(qerr)
                pc[arm] += 2*dot(p,qerr)
            else:
                pred = combine(kq,pq)
                dk, dp = combine(k,kq,-1), combine(p,pq,-1)
                residual[arm]["dk"] += energy(dk)
                residual[arm]["dp"] += energy(dp)
                residual[arm]["dc"] += 2*dot(dk,dp)
            err = energy(combine(y,pred,-1))
            if arm in pk and mass == 0:
                require(pred == zero and err == signal, "TOTAL_ERASURE")
            data[arm].append((err,signal,mass if arm in pk else GUNIT,
                              energy(pred) != 0,switch))
    for a, z in residual.items():
        cs(z["dk"], z["dp"], z["dc"])
        require(sum(r[0] for r in data[a]) == z["dk"]+z["dp"]+z["dc"], "FULL_ACCOUNTING")
    for a in PRUNED:
        cs(ep, pk[a], pc[a])
        require(sum(r[0] for r in data[a]) == ep+pk[a]+pc[a], "PRUNED_ACCOUNTING")
    return ek, ep, tail_routes, residual, pk, pc, data


def two_sided_bound(gap, a, b):
    # gap > sqrt(a) + sqrt(b); both squarings need a positive left side.
    t = gap*gap-a-b
    return gap > 0 and t > 0 and t*t > 4*a*b


def evaluate(w, codecs, test, rr, keep):
    ek, ep, tail_routes, residual, pk, pc, data = routed_records(w, codecs, test, rr, keep)
    switch = [i for i, z in enumerate(data["A"]) if z[-1]]
    common = decile_order(data["A"], switch)
    stats = {arm: token_metrics(data[arm], switch, common) for arm in ARMS}
    sums = dict(ek=ek, ep=ep, **residual["D"])
    require(ek > 0, "ZERO_CORE")
    pairs = {}
    l = Q(sums["dk"]+sums["dp"],ek+ep)
    full = sum(z[0] for z in data["D"])
    for arm in pk:
        h, rho = Q(pk[arm],ek), Q(ep,ek)
        require(0 <= h < 1 and 0 <= l < 1, "DISTORTION_OUTSIDE_MODEL")
        t = (l-h)/(1-l)
        prune = sum(z[0] for z in data[arm])
        ideal_gap = (1-l)*ep - (l-h)*ek
        exact_gap = ideal_gap + pc[arm] - sums["dc"]
        require(prune == ep+pk[arm]+pc[arm] and exact_gap == prune-full,
                "EMPIRICAL_CROSSOVER_ACCOUNTING")
        def winner(diff):
            return "D" if diff > 0 else arm if diff < 0 else "tie"
        robust_gap = ep+pk[arm]-full
        robust = robust_gap > 0 and robust_gap**2 > 4*ep*pk[arm]
        both = two_sided_bound(ep+pk[arm]-sums["dk"]-sums["dp"], 4*ep*pk[arm],
                               4*sums["dk"]*sums["dp"])
        require((not both or robust) and (not robust or full < prune), "ROBUST_BOUND")
        pairs[arm] = dict(alpha_hi=str(h), alpha_lo=str(l), rho=str(rho),
                          rho_star_signed=str(t), rho_star_nonnegative=str(max(0,t)),
                          ideal_winner=winner(ideal_gap), measured_winner=winner(exact_gap),
                          ideal_matches=(winner(ideal_gap)==winner(exact_gap)),
                          corrected_matches=(exact_gap==prune-full),
                          one_sided_robust_full_win=robust, two_sided_robust_full_win=both,
                          kept_quant_energy=pk[arm],
                          prune_cross=pc[arm], actual_prune_minus_full=prune-full)
        check_dead(tail_routes == 0, sums, pairs[arm], arm)
    return dict(kept=sorted(keep), signal_partition=sums, full_residuals=residual,
                metrics=stats, crossover=pairs, no_tail_routes=tail_routes == 0,
                tail_routes=tail_routes, zero_net_tail_signal=ep == 0, switch_tokens=len(switch),
                exclusively_pruned_switch_tokens=sum(data["A"][i][2] == 0 for i in switch))


def decile_order(records, indices):
    return sorted(indices, key=lambda i: Q(records[i][0], records[i][1]), reverse=True)


def decile(records, order):
    if not order:
        return None
    # Exactly 10% empirical mass: n=128 gives 12 whole tokens plus 0.8 of #13.
    # Weights below are in tenths of one token.
    n = len(order)
    err = sig = mass = retained = 0
    for i, j in enumerate(order):
        take = min(10,n-10*i)
        if take <= 0:
            break
        loss, signal, gate, live, _ = records[j]
        err += take*loss
        sig += take*signal
        mass += take*gate
        retained += take*live
    return dict(tokens=str(Q(n,10)), sqnr_db=10*math.log10(sig/err),
                nonzero_token_retention=str(Q(retained,n)),
                kept_gate_mass=str(Q(mass,GUNIT*n)), one_minus_nmse=str(1-Q(err,sig)))


def token_metrics(records, switch, common):
    err = sum(z[0] for z in records)
    sig = sum(z[1] for z in records)
    unit = (4*WUNIT*XUNIT*GUNIT)**2
    return dict(mse=err/(unit*DOUT*len(records)), sqnr_db=10*math.log10(sig/err),
                error_energy=err, signal_energy=sig,
                worst_decile=decile(records, decile_order(records, range(len(records)))),
                switch_worst_decile=decile(records, decile_order(records, switch)),
                switch_arm_A_decile=decile(records, common))


def mean_sd(values):
    return dict(mean=statistics.mean(values), sd=statistics.stdev(values))


def summarize(rows):
    out = {}
    for regime in REGIMES:
        items = [r["regimes"][regime] for r in rows]
        by_arm = {}
        for arm in ARMS:
            ms = [it["metrics"][arm] for it in items]
            by_arm[arm] = {k: mean_sd([m[k] for m in ms]) for k in ("mse","sqnr_db")}
            for group in ("worst_decile","switch_worst_decile","switch_arm_A_decile"):
                dec = [m[group] for m in ms if m[group] is not None]
                if dec:
                    by_arm[arm][group] = {
                        k: mean_sd([float(Q(z[k])) for z in dec])
                        for k in ("sqnr_db","nonzero_token_retention","kept_gate_mass",
                                  "one_minus_nmse")}
        pairs = {}
        for arm in PRUNED:
            cs_rows = [it["crossover"][arm] for it in items]
            pairs[arm] = dict(ideal_matches=sum(c["ideal_matches"] for c in cs_rows),
                              cal_threshold_matches=sum(c["cal_threshold_matches"] for c in cs_rows),
                              full_wins=sum(c["measured_winner"]=="D" for c in cs_rows),
                              corrected_matches=sum(c["corrected_matches"] for c in cs_rows),
                              one_sided_robust_full_win=sum(c["one_sided_robust_full_win"]
                                                            for c in cs_rows),
                              two_sided_robust_full_win=sum(c["two_sided_robust_full_win"]
                                                            for c in cs_rows),
                              rho=mean_sd([float(Q(c["rho"])) for c in cs_rows]),
                              rho_star=mean_sd([float(Q(c["rho_star_signed"])) for c in cs_rows]))
        out[regime] = dict(arms=by_arm, crossover=pairs)
    return out


def frozen_crossover_sweep(w, deployed, fit, seed, pools):
    keep = fit["kept"]
    tail = [e for e in range(E) if e not in keep]
    ek, ep = (fit["signal_partition"][k] for k in ("ek", "ep"))
    pairs = {}
    for p in PRUNED:
        hi = Q(fit["crossover"][p]["kept_quant_energy"], ek)
        for f in FULL:
            parts = fit["full_residuals"][f]
            lo = Q(parts["dk"]+parts["dp"], ek+ep)
            require(0 <= hi < 1 and 0 <= lo < 1, "SWEEP_RATE")
            pairs[p,f] = dict(cal_alpha_hi=str(hi), cal_alpha_lo=str(lo),
                              predicted_rho_star=str((lo-hi)/(1-lo)))

    # Each endpoint is a complete held-out pool. Reweight their empirical
    # measures, not their activations or gates; integer losses mix linearly.
    endpoints = []
    for i, group in enumerate((keep, tail)):
        rr = routes(seed+30000+i, "dead", group)
        k, t, _, _, _, _, data = routed_records(w, deployed, pools[i], rr, keep)
        require((k > 0 and t == 0) if i == 0 else (k == 0 and t > 0), "SWEEP_ENDPOINT")
        endpoints.append(dict(ek=k, ep=t, losses={a: sum(z[0] for z in data[a]) for a in ARMS}))
    head, tail = endpoints
    def rho(j):
        return str(Q(j*tail["ep"], (N-j)*head["ek"])) if j < N else "+inf"
    for (p, f), row in pairs.items():
        g0, g1 = (z["losses"][p]-z["losses"][f] for z in endpoints)
        gaps = [(N-j)*g0+j*g1 for j in range(N+1)]
        # Do not turn a dominance case or a missed crossing into a hit.
        bracket = None
        for j, g in enumerate(gaps):
            if g == 0:
                bracket = (j, j)
                break
            if j and (gaps[j-1] < 0) != (g < 0):
                bracket = (j-1, j)
                break
        row.update(empirical_rho_bracket=None, predicted_in_bracket=False,
                   head_gap=g0, tail_gap=g1)
        if bracket is not None:
            jl, jh = bracket
            pred = Q(row["predicted_rho_star"])
            row.update(empirical_rho_bracket=[rho(jl), rho(jh)], grid_indices=bracket,
                       predicted_in_bracket=(jl < N and Q(rho(jl)) <= pred and
                                             (jh == N or pred <= Q(rho(jh)))))
            if g1:
                row["empirical_rho_exact"] = str(Q(-g0*tail["ep"], g1*head["ek"]))
    return dict(calibration_regime="zipf_1.1", kept=keep, packed_sha256=fit["packed_sha256"],
                grid_denominator=N, rho_grid=[rho(j) for j in range(N+1)], endpoints=endpoints,
                pairs={f"{p}_vs_{f}": v for (p,f),v in pairs.items()})


def experiment():
    oracle = exact_oracle()
    graphs = {b:sections(b) for b in (2,4)}
    budgets = {arm:budget(*layout(arm)) for arm in ARMS}
    require([budgets[a]["total"] for a in ARMS] == [36896]*3+[40960]*3+[36864],
            "TOTAL_STORAGE")
    rows = []
    for seed in SEEDS:
        w = weights(seed)
        rot = [[rotate(row) for row in expert] for expert in w]
        cal, test = tokens(seed+10000,0), tokens(seed+20000,N)
        pools = (tokens(seed+40000, 2*N), tokens(seed+50000, 3*N))
        split_check(cal, test+pools[0]+pools[1])
        split_check(test+pools[0], pools[1])
        split_check(test, pools[0])
        # B's candidate rows are independent of routing; only kept rows are deployed.
        codecs = {arm:[[rtn(row,b) for row in expert] for expert in w]
                  for arm,b in (("A",4),("C",2))}
        neutral = (None,None)
        codecs["B"] = [trellis_expert(exp,4,graphs[4],neutral) for exp in rot]
        codecs["D_noEF"] = [trellis_expert(exp,2,graphs[2],neutral) for exp in rot]
        pair_fallback = [trellis_expert(exp,2,graphs[2],neutral,2) for exp in rot]
        rr_by_regime = {}
        for i, regime in enumerate(REGIMES):
            route_seed = seed*1000 + 2*i
            cal_routes = routes(route_seed,regime)
            keep, factors = calibration(w,cal,cal_routes)
            for a, base, ids in (("D", codecs["D_noEF"], range(E)),
                                 ("D_totmatched", pair_fallback, range(E)),
                                 ("B_EF", codecs["B"], keep)):
                _, b, share = layout(a)
                codecs[a] = {e: trellis_expert(rot[e],b,graphs[b],factors[e],share)
                             if any(factors[e]) else base[e] for e in ids}
            packed = {a: pack_model(a, keep, codecs[a]) for a in ARMS}
            deployed = {a: unpack_model(a, blob) for a, blob in packed.items()}
            hashes = {a: hashlib.sha256(blob).hexdigest() for a, blob in packed.items()}
            fit = evaluate(w,deployed,cal,cal_routes,keep)
            r = evaluate(w,deployed,test,routes(route_seed+1,regime,keep),keep)
            r["packed_sha256"] = hashes
            for arm,pair in r["crossover"].items():
                cp = fit["crossover"][arm]
                delta = Q(pair["rho"])-Q(cp["rho_star_signed"])
                predicted = "D" if delta > 0 else arm if delta < 0 else "tie"
                pair.update(cal_alpha_hi=cp["alpha_hi"],cal_alpha_lo=cp["alpha_lo"],
                            cal_rho_star_signed=cp["rho_star_signed"],
                            cal_threshold_winner=predicted,
                            cal_threshold_matches=(predicted == pair["measured_winner"]))
            r["actgram_active_blocks"] = sum(u is not None for pair in factors for u in pair)
            if regime == "dead":
                require(r["no_tail_routes"] and r["zero_net_tail_signal"], "DEAD_TAIL_NOT_DEAD")
                pair = r["crossover"]["A"]
                require(pair["measured_winner"] == "A", "DEAD_TAIL_WITNESS")
                code = expect_rejection("NEGCTRL_B1_DEAD_TAIL_INVERSION", check_dead,
                                        r["no_tail_routes"], r["signal_partition"],
                                        dict(pair, measured_winner="D"), "A")
                if code not in oracle["rejected"]:
                    oracle["rejected"].append(code)
            if regime == "switch":
                require(r["switch_tokens"] == r["exclusively_pruned_switch_tokens"],
                        "SWITCH_ROUTES")
            if regime == "zipf_1.1":
                fit["packed_sha256"] = hashes
                sweep = frozen_crossover_sweep(w, deployed, fit, seed, pools)
            rr_by_regime[regime] = r
        rows.append(dict(seed=seed, regimes=rr_by_regime, frozen_crossover_sweep=sweep))
    return dict(protocol="clean-room B1 / v2", seeds=list(SEEDS),
                shape=dict(experts=E,d_in=DIN,d_out=DOUT,top_k=2,n_cal=N,n_test=N),
                conventions=dict(
                    matrix="Sylvester recursion, flip rows 0..3 on columns 3 mod 4",
                    scales="uint16 fixed point, step 1/4096; D_totmatched shares each consecutive "
                           "row pair's pooled RMS/peak scale; other arms use one per stored row",
                    packed="optional little-endian expert bitmap, ascending experts/groups; "
                           "little-endian uint16 scale then big-endian fixed-width row payloads",
                    routing="calibration proposes keep; held-out dead/near_dead/switch draw "
                            "head and tail from keep and its complement",
                    codec="64-state shift register, zero restart each 16, 4 SWAR lanes cyclic",
                    gram="gate^2 weighted rotated block Gram, 0.15 mean-diagonal damping; "
                         "enable at >=8 calibration hits and maxdiag > 2*mindiag; encoder only",
                    energy_unit="1/(4*4096*32*256)^2; energy is summed over tokens and outputs",
                    alpha_lo="(full kept residual energy + full tail residual energy)/(EK+EP)",
                    rho_star="(alpha_lo-alpha_hi)/(1-alpha_lo); same-split diagnostic distinct "
                             "from calibration prediction; negative means full dominance",
                    robust="one_sided conditional on observed D loss; two_sided bounds "
                           "both cross terms by Cauchy-Schwarz, integer comparisons only",
                    sweep="frozen zipf_1.1 codecs, two held-out uniform within-partition pools; "
                          "tail mixture j/128. rho=EP/EK; +inf means pure tail. Positive gap: full wins",
                    decile="rank error/signal descending within group; fractional boundary; "
                           "common switch cohort uses Arm A's ranking (stable token order on ties)",
                    sd="sample standard deviation over 5 independent weight/cal/test seeds"),
                budgets=budgets, exact_oracle=oracle, runs=rows, summary=summarize(rows))


def read_vm_hwm_kib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    val = int(line.split()[1])
                    if val > 0:
                        return val
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",default="b1_results.json")
    cli.add_argument("--report-rss", action="store_true")
    args = cli.parse_args()
    result = experiment()
    blob = (json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    rss = read_vm_hwm_kib()
    require(rss < 200*1024, "ORACLE_RSS_LIMIT")
    with open(args.out,"wb") as f:
        f.write(blob)
    print("regime       SQNR dB: " + " / ".join(ARMS) + " (five-seed means)   D wins vs A/B")
    for name, item in result["summary"].items():
        arms, pairs = item["arms"], item["crossover"]
        vals = " / ".join(f"{arms[a]['sqnr_db']['mean']:6.2f}" for a in ARMS)
        print(f"{name:11s}  {vals}           {pairs['A']['full_wins']}/{pairs['B']['full_wins']}")
    print(f"sha256={hashlib.sha256(blob).hexdigest()}")
    if args.report_rss:
        print(f"VmHWM_KiB={rss}")


if __name__ == "__main__":
    main()
