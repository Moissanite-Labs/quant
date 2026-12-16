"""Run the exact studies and emit the common C11/Python verification record."""

import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibration
import feedback
import mixing
import policy


def numerator(value, denominator):
    scaled = Q(value) * denominator
    if scaled.denominator != 1:
        raise ValueError('unexpected denominator')
    return scaled.numerator


def sweep(fits):
    """Reference for the 4,096 varied cases in the C parity run."""
    mask = 2**32 - 1
    digest, z = 0, 1
    minima = {}
    for bits, result in fits.items():
        p, q = (numerator(t, 16) for t in result['codes']['dual'])
        minima[int(bits)] = 81*(p-5)**2 + 160*(p-5)*(q-6) + 161*(q-6)**2
    for _ in range(4096):
        z = (1664525*z + 1013904223) & mask
        bits = 2 + (z & 1)
        x, y = (((z >> shift) % (1 << bits)) * (64 >> bits) - 32 - w
                for shift, w in [(1, 5), (4, 6)])
        gap = 81*x*x + 160*x*y + 161*y*y - minima[bits]
        if gap < 0:
            raise ValueError('candidate beat the exhaustive optimum')

        a, b = (z >> 7) & 63, (z >> 13) & 63
        row = [a, 64-a, b, 64-b]
        matrix = [row[-j:] + row[:-j] for j in range(4)]
        mode = (z >> 19) & 3
        if mode == 3:
            matrix[0][0] = -1
        elif mode:
            matrix[0][0] += 1
            matrix[0][1] -= mode == 2
        try:
            rows, cols = mixing.margins(matrix)
            high = max(rows + cols)
        except ValueError:
            if mode != 3:
                raise
            high = -1

        d = 64 << ((z >> 21) & 1)
        alpha = Q(d-1, d)
        decay = alpha**(1 + ((z >> 22) & 1))
        half = 8 if (z >> 23) & 1 else 2
        residual = (z >> 24) % (2*half + 1) - half
        stored = 2*half*(((z >> 1) & 15) - 8)
        truth = ((z >> 8) & 127) - 64
        error = decay*(stored + residual - truth) + (alpha-decay)*residual
        tag = ((z >> 16) & 31) % policy.HK
        result = gap + 257*high + numerator(error, d*d) + tag
        digest = (digest*16777619 ^ result) & mask
    return digest


def record(results):
    fit, mix, bank = results['calibration'], results['mixing'], results['policy']
    stress = results['feedback']['stress']

    def errors(field):
        return [numerator(fit[b][field][k], 1024)
                for b in ('2', '3') for k in ('dual', 'single', 'rtn')]

    lines = [numerator(mix[k]['gain_1_4_8'][0], den)
             for k, den in [('int4', 1024), ('int6', 5941), ('bf16', 8192)]]
    lines.extend(numerator(mix['int6']['q8'][k], 524288) for k in ('before', 'after'))
    return dict(frozen=errors('frozen_mse'), rollout=errors('rollout_mse'),
                heads=[bank['modulo_errors'], bank['contiguous_errors']],
                locks=[stress[f'{d}_{b}']['step'] for d in (64, 128) for b in (4, 6)],
                margins=lines, sweep=sweep(fit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, help='also save the extended rational results')
    args = parser.parse_args()
    results = {m.__name__: m.report() for m in (calibration, feedback, mixing, policy)}
    common = record(results)
    if args.report:
        args.report.write_text(json.dumps(results, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(common, sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
