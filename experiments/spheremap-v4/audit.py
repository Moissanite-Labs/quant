"""Recompute the paired summary from the full CSV and check the evidence counts."""
import csv
import json
from pathlib import Path
import numpy as np
from benchmark import ANCHOR, ROLES, TARGETS, summarize
from sphere import require


def main():
    root = Path(__file__).parent/'results'
    with (root/'paired.csv').open() as f:
        rows = list(csv.DictReader(f))
    keys = set()
    methods = set()
    for a in rows:
        for k in ('bpw','pearson','top1','nmse','held','fraction','target'):
            if a[k] not in ('', 'trace'):
                a[k] = float(a[k])
                require(np.isfinite(a[k]), k)
        for k in ('rep','rank90'):
            a[k] = int(a[k])
        role, rep, t, m = a['role'], a['rep'], a['target'], a['method']
        require(role in ROLES and 0 <= rep < 12, 'role or replicate')
        key = role, rep, t, m
        require(key not in keys and min(a['nmse'], a['held']) > 0, 'duplicate or invalid loss')
        keys.add(key)
        methods.add(m)
        if t == 'trace':
            k = f'layers.{rep%2}.heads.{(rep//2)%2}.{role.lower()}'
            top, _, rank = ANCHOR['daughter_top1_pearson_rank90'][k]
            require(abs(a['top1']-top) < 1.e-12 and a['rank90'] == rank, 'spectral mismatch')
        else:
            require(t in TARGETS and (t == 3 or abs(a['pearson']-t) < 1.e-5), 'moment mismatch')
    require(len(keys) == 9600 and len(methods) == 20, 'expected 480 matrices x 20 arms')
    summary = summarize(rows, 12)
    stored = json.loads((root/'summary.json').read_text())

    def check(x, y):
        if isinstance(x, dict):
            require(x.keys() == y.keys(), 'keys')
            for key in x:
                check(x[key], y[key])
        else:
            np.testing.assert_allclose(x, y, rtol=1.e-11, atol=1.e-15)
    check(summary, stored)
    for ref in ('RTN','NF4','FP4','H-INT4','v3'):
        comp = summary['all']['paired_held']['L4 vs '+ref]
        require(comp['wins'] == 480 and comp['ci95'][1] < 0., 'reported result')
    blocks = json.loads((root/'blocks.json').read_text())
    require(len(blocks['runs']) == 12, 'block count')
    for r in blocks['runs']:
        require(r['gauge_max'] < 1.e-11 and sum(r['load']) == 128, 'block control')
    for label, scores in blocks['means'].items():
        for key, score in scores.items():
            check(np.mean([r['errors'][label][key] for r in blocks['runs']]), score)
    print('Verified 9,600 rows, 480 paired cases, 12 nonlinear runs and all paired summaries.')


if __name__ == '__main__':
    main()
