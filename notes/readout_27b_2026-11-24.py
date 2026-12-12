#!/usr/bin/env python3
"""Readout for Priority 1e: gemma-3-27b-it on a Q8_0 reference (runner 15b0964 line,
see notes/experimenter-m1-15b0964-2026-11-24.md and PREREG-1E-2026-11-24.md).

Prints the per-row table and the PREREG-1E verdicts from raw results.jsonl:
  - gate: every row must have other_tensors_that_differ == []
  - bracket rule per family (hZBG128, hEBG128) with b496/b560 vs this stratum's
    matched file:Q4_K_M-imat (b_stock), classify below/bracketed/above
  - transfer gate: hEBG128:b560s16 vs hZBG128:b560s16 in combined SE on wikitext
  - 4B -> 12B -> 27B iso-KL block-savings trend

Usage: python3 notes/readout_27b_2026-11-24.py <results.jsonl>
"""
import json, math, sys


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def get(rows, v, t):
    for r in rows:
        if r['variant'] == v and r['text'] == t:
            return r


def combined_se(a, b):
    return (a['kl_mean'] - b['kl_mean']) / math.hypot(a['kl_mean_se'], b['kl_mean_se'])


def bracket(b_lo, k_lo, b_hi, k_hi, b_stock, k_stock):
    """PREREG-1E rule 4. Returns (regime, savings)."""
    if k_hi >= k_stock:
        return 'above', (b_stock - b_hi) / b_stock
    if k_lo <= k_stock:
        return 'below', (b_stock - b_lo) / b_stock
    b_match = b_lo + (b_hi - b_lo) * math.log(k_lo / k_stock) / math.log(k_lo / k_hi)
    return 'bracketed', (b_stock - b_match) / b_stock


def main():
    rows = load(sys.argv[1])
    m = rows[0]['model_id']
    print('=' * 20, m, f"(ngl={rows[0].get('ngl')}, stream_arms={rows[0].get('stream_arms')})")
    checked = [r for r in rows if 'other_tensors_that_differ' in r]
    bad = [r for r in checked if r['other_tensors_that_differ'] != []]
    print(f"rows={len(rows)}  rows carrying other_tensors_that_differ: {len(checked)} "
          f"(stock/@16 arms; ball arms copy non-block tensors unchanged)  violations: {len(bad)}")
    for t in ('wikitext', 'python'):
        print(f'--- {t}')
        for v in ('file:Q4_0', 'file:Q4_K_M', 'file:Q4_K_M-imat', 'ZBG128:b560s16', 'EBG128:b560s16',
                  'hZBG128:b496s16', 'hZBG128:b560s16', 'hEBG128:b496s16', 'hEBG128:b560s16'):
            r = get(rows, v, t)
            if r and 'kl_mean' in r:
                print(f"  {v:20s} bpw={r['bits_per_weight']:.4f} KL={r['kl_mean']:.6f}±{r['kl_mean_se']:.6f} "
                      f"ppl={r.get('ppl', float('nan')):.4f} top1={r.get('same_top', float('nan')):.3f} "
                      f"fb={r.get('imatrix_fallback_count', 'n/a')}")

    for t in ('wikitext', 'python'):
        stock = get(rows, 'file:Q4_K_M-imat', t)
        if not stock:
            continue
        b_stock, k_stock = stock['bits_per_weight'], stock['kl_mean']
        print(f'--- bracket vs file:Q4_K_M-imat ({t}), b_stock={b_stock:.4f} KL_stock={k_stock:.6f}')
        for fam in ('hZBG128', 'hEBG128'):
            lo, hi = get(rows, f'{fam}:b496s16', t), get(rows, f'{fam}:b560s16', t)
            if not (lo and hi):
                continue
            monotone = hi['kl_mean'] < lo['kl_mean']
            regime, sav = bracket(lo['bits_per_weight'], lo['kl_mean'], hi['bits_per_weight'], hi['kl_mean'],
                                  b_stock, k_stock)
            print(f'  {fam}: monotone={monotone} regime={regime} savings={100*sav:.2f}% '
                  f'(KL b496={lo["kl_mean"]:.6f}, b560={hi["kl_mean"]:.6f})')

    w = 'wikitext'
    hz, he = get(rows, 'hZBG128:b560s16', w), get(rows, 'hEBG128:b560s16', w)
    if hz and he:
        print(f'--- transfer gate (wikitext): hEBG128:b560s16 vs hZBG128:b560s16 '
              f'KL {he["kl_mean"]:.6f} vs {hz["kl_mean"]:.6f} -> {combined_se(he, hz):+.2f} combined SE '
              f'(gate: <= -2.0 for transfer)')
    # 4B -> 12B -> 27B trend (within-stratum matched savings, wikitext hZBG128 bracketed)
    print('--- trend reference: 4B hZBG iso-KL savings 10.05% (log-linear), 12B 10.64% provisional / '
          'recomputed vs matched stock on ccf045d; 27B from the bracket above')


if __name__ == '__main__':
    main()
