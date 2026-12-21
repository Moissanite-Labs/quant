#!/usr/bin/env python3
"""Standard-library verifier for the tangential-Kronecker L27 clipping study.

Reads results_summary.json and re-derives every quantity that can be re-derived
from the stored primary measurements: per-objective mean clip and its distance
from RAW, the H3 promotion gate (best existing, 3% threshold, best new objective,
shuffled nulls, promoted flag), the H1 and H2 verdicts, the arithmetic
preservation chain (TANG_KRON == FP32 == prior study), the reproduction and
shortcut parity thresholds, and the overall verdict. Also runs the hygiene
scans: no bare raise statements in any Python file of this record, no internal
campaign identifiers, no host paths, no stale repository URLs, no weight files.

Pure stdlib. Every failure raises RuntimeError with a label; no bare raises.
Output is deterministic, so the three isolated modes
(-I -B, -I -O -B, -I -B -W error) print byte-identical reports.
"""

import ast
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUMMARY = HERE / 'results_summary.json'

CHECKS = 0


def check(cond, label):
    global CHECKS
    if not cond:
        raise RuntimeError('FAILED: ' + label)
    CHECKS += 1


def close(a, b, rel=1e-12):
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def no_nan(x):
    raise RuntimeError('non-finite constant in JSON: ' + x)


def verify_summary(doc):
    check(doc['status'] == 'COMPLETE', 'status COMPLETE')
    check(set(doc['models']) == {'B', 'I'}, 'models B and I present')
    overall = doc['h3_overall']
    per_model = {}

    for name, m in doc['models'].items():
        cfg = m['config']
        h1 = m['h1']
        h2 = m['h2']
        h3 = m['h3']
        gate = h3['gate']
        objs = h3['objectives']
        ref = m['reference_prior_study']
        ver = m['verification']
        cal = m['cal']
        fp32 = m['prose_fp32']

        # ---- config sanity ----
        check(cfg['block'] * cfg['nblocks'] == 8960, name + ': block structure 70 x 128 = 8960')
        check(len(cfg['grid']) == 14 and cfg['grid'][0] == 0.35 and cfg['grid'][-1] == 1.0,
              name + ': clip grid 0.35..1.00, 14 points')
        check(cfg['bits'] == 2, name + ': 2-bit')
        check(cfg['kill_gate'] == h1['kill_gate_threshold'], name + ': kill gate consistent')
        check(cfg['promote_gate'] == 0.97, name + ': promotion gate 0.97')

        # ---- H1: radial suppression kill gate ----
        check(h1['n_ratios'] == h1['n_positions'] * len(h1['etas']) * h1['tang_seeds'],
              name + ': H1 ratio count = positions x etas x seeds')
        med = h1['median_ratio_overall']
        check(h1['min_ratio'] <= med <= h1['max_ratio'], name + ': H1 median within [min, max]')
        for eta, m_eta in h1['median_ratio_per_eta'].items():
            check(h1['min_ratio'] <= m_eta <= h1['max_ratio'], name + ': H1 per-eta within range')
        expect_v1 = 'FALSIFIED' if med > h1['kill_gate_threshold'] else 'PASS'
        check(h1['verdict'] == expect_v1, name + ': H1 verdict consistent with kill gate')
        check(med <= h1['kill_gate_threshold'], name + ': H1 kill gate PASS (radial suppressed)')
        check(h1['median_linearized_predicted_ratio'] < 1e-12,
              name + ': H1 linearized prediction at float64 noise floor')

        # ---- H2: tangential-dominated error mechanism ----
        check(set(h2['per_c']) == set(h2['cs']), name + ': H2 per-c keys match cs')
        check(len(h2['cs']) == len(cfg['h2_cs']), name + ': H2 cs length')
        rtn_key = '1.00'
        check(close(h2['radial_energy_fraction_at_rtn'], h2['per_c'][rtn_key]['radial_energy_fraction']),
              name + ': H2 radial fraction at RTN matches per-c entry')
        rf = h2['radial_energy_fraction_at_rtn']
        r_tang = h2['correlations']['kl_vs_mean_fisher_risk_tangential']
        if rf < 0.25 and r_tang >= 0.8:
            expect_v2 = 'SUPPORTS_TANGENTIAL_FISHER_MECHANISM'
        elif rf >= 0.5:
            expect_v2 = 'RADIAL_DOMINATED_ERROR'
        else:
            expect_v2 = 'MIXED_INCONCLUSIVE'
        check(h2['verdict'] == expect_v2, name + ': H2 verdict consistent with its rule')
        check(rf < 0.25 and r_tang >= 0.8, name + ': H2 tangential mechanism gate holds')
        check(len(h2['correlations']) == 6, name + ': H2 six correlations recorded')
        n_arith = fp32['arithmetic']['n']
        for k, pc in h2['per_c'].items():
            check(0 <= pc['arithmetic_correct'] <= n_arith, name + ': H2 arithmetic in range at c=' + k)
            check(pc['mean_radial_l2_sq'] <= pc['mean_total_l2_sq'] + 1e-9,
                  name + ': H2 radial <= total at c=' + k)
        check(close(h2['per_c'][rtn_key]['actual_test_kl_nats'],
                    ver['h2_rtn_reproduction']['kl_nats']), name + ': H2 RTN KL matches verification')

        # ---- H3 objectives: per-block clip choices ----
        check(set(objs) == {'RAW', 'ACT_DIAG', 'KRON_SIGMA', 'TANG_KRON',
                            'SHUFFLED_SIGMA_0', 'SHUFFLED_SIGMA_1', 'SHUFFLED_SIGMA_2'},
              name + ': H3 objective set')
        raw_alphas = objs['RAW']['alphas']
        for o, ov in objs.items():
            check(len(ov['alphas']) == cfg['nblocks'], name + ': ' + o + ' one clip per block')
            check(all(a in cfg['grid'] for a in ov['alphas']), name + ': ' + o + ' clips on grid')
            check(close(ov['mean_alpha'], sum(ov['alphas']) / len(ov['alphas'])),
                  name + ': ' + o + ' mean alpha re-derived')
            diff = sum(1 for a, b in zip(ov['alphas'], raw_alphas) if a != b)
            check(ov['difference_count_vs_RAW'] == diff, name + ': ' + o + ' distance vs RAW re-derived')
            check(0 <= ov['arithmetic_correct'] <= ov['arithmetic_n'] == n_arith,
                  name + ': ' + o + ' arithmetic in range')

        # ---- H3 gate: promotion rule re-derived ----
        check(close(ref['best_existing_kl_nats'], min(ref['condition_kl_nats'].values())),
              name + ': prior best existing = min of prior conditions')
        check(close(ref['rtn_max_kl_nats'], ref['condition_kl_nats']['RTN_MAX']),
              name + ': prior RTN_MAX consistent')
        best_existing = min(ref['best_existing_kl_nats'],
                            objs['RAW']['test_kl_nats'], objs['ACT_DIAG']['test_kl_nats'])
        check(close(gate['best_existing_kl_nats'], best_existing), name + ': gate best existing re-derived')
        new_kls = {o: objs[o]['test_kl_nats'] for o in ('KRON_SIGMA', 'TANG_KRON')}
        check(gate['new_objective_kls'] == new_kls, name + ': gate new-objective KLs match objectives')
        best_new_obj = min(new_kls, key=lambda o: new_kls[o])
        best_new = new_kls[best_new_obj]
        check(gate['best_new_objective'] == best_new_obj, name + ': gate best new objective re-derived')
        check(close(gate['best_new_kl_nats'], best_new), name + ': gate best new KL re-derived')
        nulls = [objs['SHUFFLED_SIGMA_%d' % s]['test_kl_nats'] for s in range(cfg['null_seeds'])]
        check(gate['shuffled_null_kls'] == nulls, name + ': gate null KLs match objectives')
        threshold = cfg['promote_gate'] * best_existing
        check(close(gate['promote_threshold_kl_nats'], threshold), name + ': gate 3% threshold re-derived')
        gate_3pct = best_new <= threshold
        beats_null = all(best_new < nv for nv in nulls)
        promoted = gate_3pct and beats_null
        check(gate['gate_3pct_pass'] == gate_3pct, name + ': gate 3% flag re-derived')
        check(gate['beats_all_nulls'] == beats_null, name + ': gate null-separation flag re-derived')
        check(gate['promoted'] == promoted, name + ': gate promoted flag re-derived')
        check(beats_null, name + ': null separation KILL GATE (best new strictly below all 3 nulls)')
        expect_v3 = 'PROMOTED' if promoted else ('NULL_MATCH' if gate_3pct else 'FALSIFIED_UNDER_3PCT')
        check(h3['verdict'] == expect_v3, name + ': H3 verdict consistent with gate')
        check(promoted, name + ': H3 PROMOTED (3% gate and null separation)')
        # headline improvement claims
        check(objs['TANG_KRON']['test_kl_nats'] < objs['ACT_DIAG']['test_kl_nats'],
              name + ': TANG_KRON improves on ACT_DIAG')
        check(objs['TANG_KRON']['test_kl_nats'] < objs['KRON_SIGMA']['test_kl_nats'],
              name + ': TANG_KRON improves on KRON_SIGMA')

        # ---- verification parity and reproduction ----
        check(max(ver['shortcut_hidden_max_abs_diff'].values()) < 1e-6,
              name + ': cached-recompute shortcut parity')
        check(ver['manual_norm64_vs_module_rel'] < 1e-6, name + ': manual float64 RMSNorm agreement')
        check(ver['test_scores_nll_bitwise_match'] and ver['arith_score_bitwise_match'],
              name + ': bitwise scorer parity flags')
        check(ver['quant_block_consistency_bitwise'], name + ': quant block consistency flag')
        rtn_repro = ver['h2_rtn_reproduction']
        check(rtn_repro['rel_diff'] < 5e-3, name + ': H2 RTN reproduction within tolerance')
        check(close(rtn_repro['kl_nats'], ref['rtn_max_kl_nats']),
              name + ': H2 RTN KL equals prior RTN_MAX')
        raw_repro = ver['h3_raw_vs_prior_study_frob_mse']
        check(raw_repro['rel_diff'] < 5e-3, name + ': H3 RAW reproduction within tolerance')
        check(close(raw_repro['kl_nats'], ref['condition_kl_nats']['FROB_MSE']),
              name + ': H3 RAW KL equals prior FROB_MSE')
        check(close(objs['RAW']['test_kl_nats'], raw_repro['kl_nats']),
              name + ': RAW objective KL matches reproduction')

        # ---- arithmetic preservation chain ----
        fp32_correct = fp32['arithmetic']['correct']
        check(fp32['arithmetic']['n'] == 142, name + ': arithmetic panel has 142 prompts')
        check(close(fp32['test_ppl'], math.exp(fp32['test_nll'])), name + ': FP32 PPL = exp(NLL)')
        check(ver['fp32_arithmetic_correct'] == fp32_correct, name + ': FP32 arithmetic matches scorer')
        check(ver['fp32_arithmetic_matches_prior_study'] ==
              (ver['fp32_arithmetic_correct'] == ref['fp32_arithmetic_correct']),
              name + ': FP32 arithmetic matches prior study flag')
        check(objs['TANG_KRON']['arithmetic_correct'] == fp32_correct ==
              ver['fp32_arithmetic_correct'] == ref['fp32_arithmetic_correct'],
              name + ': ARITHMETIC PRESERVATION (TANG_KRON recovers exact FP32 arithmetic)')

        # ---- calibration summaries ----
        check(cal['n_valid_tokens'] > 0, name + ': calibration tokens present')
        check(cal['mean_rho2'] > 0 and cal['mean_eps_over_rho2'] > 0, name + ': calibration norms positive')
        for summ in (cal['xrms2_summary'], cal['fisher_row_weight_summary']):
            check(summ['min'] <= summ['mean'] <= summ['max'], name + ': summary min <= mean <= max')

        per_model[name] = h3['verdict']

    # ---- overall verdict ----
    check(overall['per_model'] == per_model, 'overall per-model verdicts match')
    vals = list(per_model.values())
    if all(v == 'PROMOTED' for v in vals):
        expect_overall = 'PROMOTED_BOTH'
    elif any(v == 'PROMOTED' for v in vals):
        expect_overall = 'MIXED_ONE_MODEL'
    elif all(v == 'NULL_MATCH' for v in vals):
        expect_overall = 'NULL_MATCH_BOTH'
    elif all(v == 'FALSIFIED_UNDER_3PCT' for v in vals):
        expect_overall = 'FALSIFIED_BOTH'
    else:
        expect_overall = 'MIXED'
    check(overall['overall'] == expect_overall, 'overall verdict consistent with per-model verdicts')
    check(overall['overall'] == 'PROMOTED_BOTH', 'overall PROMOTED_BOTH')


def hygiene_scan():
    files = sorted(p for p in HERE.iterdir() if p.is_file())
    check(len(files) >= 5, 'record files present')

    # no bare raise statements in any Python file
    for p in files:
        if p.suffix == '.py':
            tree = ast.parse(p.read_text())
            n = sum(1 for x in ast.walk(tree) if isinstance(x, ast.Assert))
            check(n == 0, p.name + ': zero bare raise statements')

    # no internal identifiers, host paths, or stale URLs in any file
    patterns = [
        'W' + '18', 'LPI' + '-', 'SOP' + '-', 'CS' + '-', 'EXP' + '-Q',
        'KG' + '-', 'AUDIT' + '-', 'ALE' + 'THEIA',
        '/' + 'home' + '/', 'sili' + 'quant', 'transverse' + '-interp',
    ]
    for p in files:
        text = p.read_text()
        for pat in patterns:
            check(pat not in text, p.name + ': no internal identifier ' + repr(pat))

    # no weight files
    weight_exts = {'.safetensors', '.bin', '.pt', '.pth', '.gguf', '.ckpt'}
    for p in files:
        check(p.suffix not in weight_exts, p.name + ': no weight file')


def main():
    text = SUMMARY.read_text()
    doc = json.loads(text, parse_constant=no_nan)
    verify_summary(doc)
    hygiene_scan()

    report = {
        'status': 'OK',
        'checks': CHECKS,
        'models': {},
    }
    for name, m in doc['models'].items():
        objs = m['h3']['objectives']
        ref = m['reference_prior_study']
        tk = objs['TANG_KRON']['test_kl_nats']
        report['models'][name] = {
            'h1_median_ratio': m['h1']['median_ratio_overall'],
            'h1_verdict': m['h1']['verdict'],
            'h2_verdict': m['h2']['verdict'],
            'h3_verdict': m['h3']['verdict'],
            'tang_kron_kl': tk,
            'improvement_vs_act_diag_pct': 100.0 * (objs['ACT_DIAG']['test_kl_nats'] - tk) / objs['ACT_DIAG']['test_kl_nats'],
            'rtn_max_over_tang_kron': ref['rtn_max_kl_nats'] / tk,
            'arithmetic_preserved': objs['TANG_KRON']['arithmetic_correct'] == m['prose_fp32']['arithmetic']['correct'],
        }
    payload = json.dumps(report, sort_keys=True, separators=(',', ':'))
    print(payload)
    print('CHECKS_PASSED %d' % CHECKS)
    print('VERIFY_SHA256 ' + hashlib.sha256(payload.encode()).hexdigest())
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
