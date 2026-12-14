"""A synthetic, byte-addressable fixture for allocation and attention replacement."""

from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from struct import pack, unpack_from

LAYERS = 40
EXPERTS = 256
BLOCK = 256
WIDTHS = range(2, 7)
LIMIT = 13  # quarter bits per weight
HC_RANK = 256
HK, HV = 16, 32


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def routes(layer, expert):
    # Rotate groups of eight. Each group receives the indicated number of tokens.
    rank = (expert - 17 * layer) % EXPERTS
    return 64 if rank < 8 else 16 if rank < 32 else 4 if rank < 96 else 1


@lru_cache(maxsize=None)
def block(bits, phase):
    """Mid-rise codes on a rotated ramp. Store width, binary16 step and payload."""
    step = 256 >> bits
    word = error = 0
    for i in range(BLOCK):
        x = (2 * (i + phase) + 1) % 256
        code = x // step
        error += (code * step + step // 2 - x) ** 2
        word |= code << (bits * i)
    return pack('<Be', bits, step) + word.to_bytes(BLOCK * bits // 8, 'little'), error


@lru_cache(maxsize=None)
def decoded_error(data, phase):
    bits, scale = unpack_from('<Be', data)
    require(bits in WIDTHS and scale == 256 >> bits and len(data) == 3 + BLOCK * bits // 8,
            'expert block header')
    step = int(scale)
    word = int.from_bytes(data[3:], 'little')
    error = 0
    for i in range(BLOCK):
        code = word & ((1 << bits) - 1)
        word >>= bits
        target = 2 * ((i + phase) % 128) + 1
        error += (code * step + step // 2 - target) ** 2
    return error


def allocate(freq, available):
    """With equal block sizes, each extra bit costs 3 * BLOCK across projections."""
    n = len(freq)
    extra = (available - 3 * n * (24 + BLOCK * min(WIDTHS))) // (3 * BLOCK)
    require(extra >= 0, 'budget below minimum')
    # Each expert sees a permutation of the same ramp in all three projections.
    errors = [block(b, 0)[1] for b in WIDTHS]
    marginal = [x - y for x, y in zip(errors, errors[1:])]
    require(all(x > y > 0 for x, y in zip(marginal, marginal[1:])), 'non-convex loss')
    gains = sorted((-f * g, i, j) for i, f in enumerate(freq) for j, g in enumerate(marginal))
    bits = [min(WIDTHS)] * n
    for _, i, j in gains[:extra]:
        require(bits[i] == min(WIDTHS) + j, 'upgrade out of order')
        bits[i] += 1
    return bits


def layout():
    """The roles and sizes of the small invariant fixtures are synthetic."""
    fixed, attention = {}, {}
    for layer in range(LAYERS):
        prefix = f'layer.{layer}.'
        for role, n in (('shared', 3), ('hc', 4), ('norm', 2), ('aux', 8)):
            for i in range(n):
                fixed[f'{prefix}{role}.{i}'] = HC_RANK if role == 'hc' else 32
        if layer % 4 == 3:
            names = ('qsa.q', 'qsa.k', 'qsa.v', 'qsa.o')
        else:
            names = ('gdn.qkv_gate', 'gdn.ssm_out')
        for name in names:
            attention[prefix + name] = 32
    for key in ['embedding', 'norm', 'ple'] + [f'mtp.{j}' for j in range(8)]:
        fixed[key] = 32
    return fixed, attention


def q8(key, size, variant):
    # One binary16 scale and 32 signed codes per Q8_0 block.
    seed = sum(key.encode()) + variant
    return b''.join(pack('<e', 1 / 128) + bytes((seed + j + i) % 127 for i in range(32))
                    for j in range(size // 32))


def replace(bank, patch):
    _, allowed = layout()
    require(set(patch) == set(allowed) and set(patch) <= bank.keys(), 'attention keys')
    for name, (precision, payload) in patch.items():
        require(precision == 'Q8_0' and len(payload) == 34 * (allowed[name] // 32),
                'precision or shape')
    return bank | patch


def digests(bank):
    return {k: sha256(fmt.encode() + data).digest() for k, (fmt, data) in bank.items()}


def check_layout(heads, hk=HK, hv=HV):
    require(hk > 0 and hv > 0 and hv % hk == 0 and len(heads) == hv, 'head shape')
    # Unique key-head tags repeated in the order in which the state reads them.
    tags = list(range(hk)) * (hv // hk)
    return sum(got != tag for got, tag in zip(heads, tags))


def report():
    fixed, attention = layout()
    require(sum('.gdn.' in k for k in attention) == 60 and
            sum('.qsa.' in k for k in attention) == 40, 'layer pattern')
    n = LAYERS * EXPERTS
    freq = [routes(*divmod(i, EXPERTS)) for i in range(n)]
    overhead = sum(fixed.values()) + sum(attention.values())
    weights = 3 * n * BLOCK + overhead
    budget = LIMIT * weights // 4
    available = budget - overhead // 32 * 34 * 8
    bits = allocate(freq, available)
    require(min(b for b, f in zip(bits, freq) if f == 64) > 3, 'hot experts')
    tiers = {f: [b for b, count in zip(bits, freq) if f == count] for f in set(freq)}
    order = sorted(tiers)
    require(all(max(tiers[x]) <= min(tiers[y]) for x, y in zip(order, order[1:])),
            'precision inversion')

    # Average over all permutations of the same widths, at identical cost.
    def loss(widths):
        return 3 * sum(f * block(b, 0)[1] for f, b in zip(freq, widths))

    uniform = [3] * n
    blind = Fraction(3 * sum(freq) * sum(block(b, 0)[1] for b in bits), n)
    require(3 * n * (24 + 3 * BLOCK) <= available, 'uniform control over budget')
    require(loss(bits) < min(loss(uniform), blind), 'routing advantage')

    bank = {k: ('Q8_0', q8(k, count, 0)) for k, count in (fixed | attention).items()}
    measured = 0
    for layer in range(LAYERS):
        for j, proj in enumerate(('up', 'gate', 'down')):
            data = bytearray()
            for e in range(EXPERTS):
                i = layer * EXPERTS + e
                phase = (layer + e + 31 * j) % 128
                payload, _ = block(bits[i], phase)
                measured += freq[i] * decoded_error(payload, phase)
                data.extend(payload)
            bank[f'layer.{layer}.expert.{proj}'] = ('mixed', bytes(data))
    used = sum(8 * len(data) for _, data in bank.values())
    require(used <= budget < used + 3 * BLOCK and measured == loss(bits), 'wire budget')
    base = bank.keys() - attention.keys()
    require(len(base) == 811 and len(bank) == 911, 'invariant count')
    patch = {k: ('Q8_0', q8(k, count, 1)) for k, count in attention.items()}
    before = digests(bank)
    swapped = replace(bank, patch)
    after = digests(swapped)
    require({k for k in bank if before[k] != after[k]} == attention.keys(), 'digest diff')
    require(all(bank[k] == swapped[k] for k in base), 'base mutation')
    require(all(swapped[k][0] == 'Q8_0' for k in swapped
                if '.hc.' in k or k.startswith('layer.0.gdn.')), 'guard')
    require(replace(swapped, patch) == swapped, 'swap composition')
    for bad in (patch | {'ple': bank['ple']},
                {k: v for k, v in patch.items() if k != 'layer.0.gdn.ssm_out'},
                patch | {'layer.0.gdn.ssm_out': ('Q2', bytes(8))}):
        try:
            replace(bank, bad)
        except ValueError:
            continue
        raise ValueError('accepted invalid patch')

    modulo = check_layout([v % HK for v in range(HV)])
    wrong = check_layout([v // (HV // HK) for v in range(HV)])
    require(modulo == 0 and wrong == 30, 'head pairing')
    return dict(weights=weights, bits=used, budget=budget, routed=n,
                histogram={str(b): bits.count(b) for b in WIDTHS},
                weighted_sse=measured, uniform_sse=loss(uniform), blind_sse=str(blind),
                invariant=len(base), changed=len(patch),
                base_sha256=sha256(b''.join(before[k] for k in sorted(base))).hexdigest(),
                modulo_errors=modulo, contiguous_errors=wrong)
