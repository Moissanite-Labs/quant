"""Live probe for the tangential-Kronecker L27 clipping study
(Qwen2.5-1.5B base and instruct, CPU-only, offline, guarded).

H1: matched-L2 radial-vs-tangential perturbations of the final pre-RMSNorm
    residual stream; kill gate median KL_radial/KL_tangential > 1/10.
H2: radial/tangential/Fisher-RMSNorm decomposition of the ACTUAL 2-bit L27
    W_down quantization error across uniform clipping c, vs actual held-out KL.
H3: per-block (128-col, prior-study-exact) 2-bit L27 W_down clipping objectives
    RAW / ACT_DIAG / KRON_SIGMA / TANG_KRON / SHUFFLED_SIGMA x3 null seeds,
    calibrated on CAL only, evaluated on held-out TEST; 3% promotion gate.

Reuses the exact prior-study protocol: same checkpoints, TEST/CAL splits,
affine 2-bit quantizer (p.quant), 128-column blocks, grid 0.35..1.00 step 0.05.
Every failure raises explicitly. Checkpointed JSON; --verify replays the saved
JSON. The base harness module and the arithmetic-panel module are expected as
siblings next to this script; the prior-study results file is expected one
directory up.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.update(MKL_CBWR='COMPATIBLE', MKL_DYNAMIC='FALSE', OMP_DYNAMIC='FALSE',
                  OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='6', MKL_NUM_THREADS='6')
import torch
import torch.nn.functional as F

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent.parent
spec = importlib.util.spec_from_file_location('harness', SCRIPT.with_name('probe_base_harness.py'))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

PRIOR = ROOT / 'prior_study_results.json'
BLOCK = 128
NBLOCKS = 70
BITS = 2
GRID = [round(0.35 + 0.05 * i, 2) for i in range(14)]
CS_H2 = [0.35, 0.45, 0.55, 0.65, 0.80, 1.00]
ETAS = [0.01, 0.03, 0.10]
N_H1 = 96
N_H2 = 128
TANG_SEEDS = 3
NULL_SEEDS = 3
SEED = 2101601
KILL_GATE = 0.1
PROMOTE_GATE = 0.97
STATE = {}
OUTPUT = None


def checkpoint():
    tmp = OUTPUT.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(STATE, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
    tmp.replace(OUTPUT)


def median(xs):
    ys = sorted(xs)
    n = len(ys)
    p.require(n > 0, 'empty median')
    return ys[n // 2] if n % 2 else 0.5 * (ys[n // 2 - 1] + ys[n // 2])


def pearson(xs, ys):
    n = len(xs)
    p.require(n == len(ys) and n > 1, 'pearson length')
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    p.require(vx > 0 and vy > 0, 'pearson degenerate')
    return cov / math.sqrt(vx * vy)


def cstr(c):
    return f'{c:.2f}'


class Cache:
    """One forward per batch part; caches L27 post-attention residual r,
    down_proj input a, and the full post-final-norm hidden states."""

    def __init__(self, model, data, batch_size):
        self.data = data
        self.parts = []
        last = model.model.layers[27]
        for offset in range(0, len(data['input_ids']), batch_size):
            part = {k: v[offset:offset + batch_size] for k, v in data.items()}
            saved = {}
            handles = []

            def residual_hook(module, args, saved=saved):
                saved['residual'] = args[0].clone()

            def activation_hook(module, args, saved=saved):
                saved['activation'] = args[0].clone()

            handles.append(last.post_attention_layernorm.register_forward_pre_hook(residual_hook))
            handles.append(last.mlp.down_proj.register_forward_pre_hook(activation_hook))
            try:
                full = p.hidden(model, part)
            finally:
                for handle in handles:
                    handle.remove()
            self.parts.append((part, saved, full))
        self.full = torch.cat([part[2] for part in self.parts])

    def cat(self, key):
        return torch.cat([saved[key] for _, saved, _ in self.parts])


def next_token_positions(cache):
    rs, as_, hs, ls = [], [], [], []
    for part, saved, full in cache.parts:
        mask = part['attention_mask'][:, :-1].bool() & part['attention_mask'][:, 1:].bool()
        rs.append(saved['residual'][:, :-1][mask])
        as_.append(saved['activation'][:, :-1][mask])
        hs.append(full[:, :-1][mask])
        ls.append(part['input_ids'][:, 1:][mask])
    return torch.cat(rs), torch.cat(as_), torch.cat(hs), torch.cat(ls)


def valid_positions(cache):
    rs, as_, hs = [], [], []
    for part, saved, full in cache.parts:
        m = part['attention_mask'].bool()
        rs.append(saved['residual'][m])
        as_.append(saved['activation'][m])
        hs.append(full[m])
    return torch.cat(rs), torch.cat(as_), torch.cat(hs)


def arith_last_positions(cache):
    rs, as_, hs = [], [], []
    for part, saved, full in cache.parts:
        apos = part['attention_mask'].sum(1) - 1
        idx = torch.arange(len(apos))
        rs.append(saved['residual'][idx, apos])
        as_.append(saved['activation'][idx, apos])
        hs.append(full[idx, apos])
    return torch.cat(rs), torch.cat(as_), torch.cat(hs)


def recompute_hidden(cache, norm, q):
    """Per-part recompute with the ORIGINAL (B,T,...) gemm shapes so the FP32
    path is bitwise-identical to the cached full forward (prior-study parity)."""
    out = []
    for part, saved, _ in cache.parts:
        out.append(norm(saved['residual'] + F.linear(saved['activation'], q)))
    return out


def next_token_hidden(cache, norm, q):
    out = []
    for h, (part, _, _) in zip(recompute_hidden(cache, norm, q), cache.parts):
        mask = part['attention_mask'][:, :-1].bool() & part['attention_mask'][:, 1:].bool()
        out.append(h[:, :-1][mask])
    return torch.cat(out)


def valid_hidden(cache, norm, q):
    out = []
    for h, (part, _, _) in zip(recompute_hidden(cache, norm, q), cache.parts):
        out.append(h[part['attention_mask'].bool()])
    return torch.cat(out)


def last_pos_hidden(cache, norm, q):
    out = []
    for h, (part, _, _) in zip(recompute_hidden(cache, norm, q), cache.parts):
        apos = part['attention_mask'].sum(1) - 1
        out.append(h[torch.arange(len(apos)), apos])
    return torch.cat(out)


def score_hidden(h, labels, weight, ref=None):
    """Mirror of the prior-study scorer (chunk 32, fp32 logits)."""
    logps = []
    nll = 0.0
    kl = 0.0
    agree = 0
    n = len(labels)
    for start in range(0, n, 32):
        logits = F.linear(h[start:start + 32], weight).float()
        lp = F.log_softmax(logits, dim=-1)
        idx = labels[start:start + 32]
        nll += float(-lp.gather(1, idx[:, None]).double().sum())
        if ref is None:
            logps.append(lp)
        else:
            rp = ref[start:start + len(lp)]
            kl += float((rp.exp() * (rp - lp)).double().sum())
            agree += int((rp.argmax(-1) == lp.argmax(-1)).sum())
    nll /= n
    out = {'test_nll': nll, 'test_ppl': math.exp(nll), 'positions': n}
    if ref is None:
        return out, torch.cat(logps)
    out.update(test_kl_nats=kl / n, test_top1_agree=agree / n)
    return out, None


def arith_score(h_last, targets, panels, weight, ref_margins=None):
    """Mirror of p.arithmetic scoring on pre-extracted last-position hidden."""
    top = []
    margins = []
    for start in range(0, len(h_last), 24):
        z = F.linear(h_last[start:start + 24], weight).float()
        truth = targets[start:start + len(z)]
        idx = torch.arange(len(z))
        top.append(z.argmax(1))
        true = z[idx, truth].clone()
        z[idx, truth] = -torch.inf
        margins.append((true - z.max(1).values).double())
    top = torch.cat(top)
    margin = torch.cat(margins)
    hit = top == targets
    out = dict(accuracy=float(hit.double().mean()), correct=int(hit.sum()), n=len(hit),
               panel_accuracy={k: float(hit[ix].double().mean()) for k, ix in panels.items()},
               mean_margin=float(margin.mean()),
               mean_abs_margin_shift=float((margin - ref_margins).abs().mean()) if ref_margins is not None else 0.0)
    return out, margin


def run_model(name, w14):
    print('load', name, file=sys.stderr, flush=True)
    tok = p.AutoTokenizer.from_pretrained(p.PATHS[name], local_files_only=True)
    tok.padding_side = 'right'
    tok.pad_token = tok.eos_token
    model = p.AutoModelForCausalLM.from_pretrained(p.PATHS[name], local_files_only=True,
                                                   dtype=torch.float32, attn_implementation='eager').eval()
    p.require(len(model.model.layers) == 28, 'layer count')
    eps = float(model.config.rms_norm_eps)
    d = int(model.config.hidden_size)
    W_U = model.lm_head.weight
    norm = model.model.norm
    gamma64 = norm.weight.detach().double()
    W = model.model.layers[27].mlp.down_proj.weight.detach().clone()
    p.require(tuple(W.shape) == (d, BLOCK * NBLOCKS), ('down shape', tuple(W.shape)))
    d64 = float(d)
    eps64 = float(eps)

    def rms64(x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps64) * gamma64

    test = p.batch(tok, p.TEST)
    cal = p.batch(tok, p.CAL)
    texts = w14.prompts()
    rows = texts['D'] + texts['W']
    p.require(len(rows) == 142, 'arithmetic panel')
    y = w14.p.Y
    words = w14.p.WORDS
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in range(10)]
    word_ids = [tok.encode(' ' + w, add_special_tokens=False)[0] for w in words]
    targets = torch.tensor([digit_ids[int(v)] for v in y] + [word_ids[int(v)] for v in y])
    for i, row in enumerate(rows):
        suffix = str(int(y[i % 71])) if i < 71 else ' ' + words[int(y[i % 71])]
        p.require(tok.encode(row + suffix, add_special_tokens=False) == tok.encode(row, add_special_tokens=False) + [int(targets[i])], ('suffix', i))
    arith = p.batch(tok, rows)
    panels = {'D_ADD': slice(0, 36), 'D_SUB': slice(36, 71), 'W_ADD': slice(71, 107), 'W_SUB': slice(107, 142)}

    t0 = time.monotonic()
    tc = Cache(model, test, 12)
    cc = Cache(model, cal, len(cal['input_ids']))
    ac = Cache(model, arith, 32)
    print(name, 'cache forwards seconds', round(time.monotonic() - t0, 1), file=sys.stderr, flush=True)

    r_t, a_t, h_t, labels = next_token_positions(tc)
    r_c, a_c, h_c = valid_positions(cc)
    n_cal = len(a_c)
    N = len(labels)
    r_a, a_a, h_a = arith_last_positions(ac)

    # Cached-recompute shortcut verification at ORIGINAL batch shapes (bitwise
    # parity with the cached full forward is expected; recorded either way).
    diff_test = float((next_token_hidden(tc, norm, W) - h_t).abs().max())
    diff_cal = float((valid_hidden(cc, norm, W) - h_c).abs().max())
    diff_arith = float((last_pos_hidden(ac, norm, W) - h_a).abs().max())
    p.require(max(diff_test, diff_cal, diff_arith) < 1e-6, ('shortcut mismatch', diff_test, diff_cal, diff_arith))
    x_t = r_t + F.linear(a_t, W)
    manual64 = rms64(x_t[:64].double())
    module32 = norm(x_t[:64]).double()
    norm64_rel = float((manual64 - module32).abs().max() / module32.abs().max())
    p.require(norm64_rel < 1e-6, ('manual norm64 mismatch', norm64_rel))
    x_c = r_c + F.linear(a_c, W)

    # FP32 reference on held-out TEST + arithmetic panel, cross-checked against
    # the base harness scorers under a monkeypatched (cached) hidden().
    prose0, ref_lp = score_hidden(h_t, labels, W_U)
    original_hidden = p.hidden
    cache_map = {id(test): tc, id(cal): cc, id(arith): ac}

    def cached_hidden(m, data):
        cache = cache_map.get(id(data))
        return cache.full if cache is not None else original_hidden(m, data)

    p.hidden = cached_hidden
    try:
        ts, _ = p.test_scores(model, test)
        p.require(ts['test_nll'] == prose0['test_nll'] and ts['positions'] == prose0['positions'],
                  ('test_scores mismatch', ts['test_nll'], prose0['test_nll']))
        arith0, margins0 = p.arithmetic(model, arith, targets, panels)
        mine0, mymargins = arith_score(h_a, targets, panels, W_U)
        p.require(arith0['correct'] == mine0['correct'] and bool((margins0 == mymargins).all()), 'arith score mismatch')
    finally:
        p.hidden = original_hidden

    ref = json.loads(PRIOR.read_text())
    refm = ref['models'][name]['models'][name]
    ext2 = refm['grids']['extended']['2']['conditions']
    prior_kl = {lab: v['test_kl_nats'] for lab, v in ext2.items()}
    prior_rtn = prior_kl['RTN_MAX']
    prior_best = min(prior_kl.values())
    prior_fp32_arith = refm['FP32']['arithmetic']['correct']

    # ---- CAL-only calibration statistics (zero eval leakage) ----
    a_c64 = a_c.double()
    xrms2 = (a_c64 * a_c64).mean(0)
    sigmas = []
    for b in range(NBLOCKS):
        ab = a_c64[:, b * BLOCK:(b + 1) * BLOCK]
        sigmas.append((ab.t() @ ab) / n_cal)
    # Tangential-Fisher output-row weights: w_r = mean_cal diag(J_x^T G_x J_x)_r
    # with G_x = W_U^T (diag(p) - p p^T) W_U, J_x the exact RMSNorm Jacobian.
    t0 = time.monotonic()
    w_acc = torch.zeros(d, dtype=torch.float64)
    rho2_acc = 0.0
    epsr_acc = 0.0
    CH = 8192
    for i in range(n_cal):
        x = x_c[i].double()
        z = F.linear(h_c[i], W_U).float()
        pr = F.log_softmax(z, dim=-1).exp().double()
        m = (pr.float() @ W_U).double()
        d2 = torch.zeros(d, dtype=torch.float64)
        for s in range(0, W_U.shape[0], CH):
            wc = W_U[s:s + CH]
            d2 += ((wc * wc).t() @ pr[s:s + CH].float()).double()
        diag_g = d2 - m * m
        xg = gamma64 * x
        u = F.linear(xg.float(), W_U).double()
        pu = pr * u
        mxg = float(m @ xg)
        gx_g = (pu.float() @ W_U).double() - m * mxg
        xgx_g = float(u @ pu) - mxg * mxg
        diag_gp = gamma64 * gamma64 * diag_g
        gxp = gamma64 * gx_g
        xn2 = float(x @ x)
        rho2 = xn2 / d64 + eps64
        beta = 1.0 / (d64 * eps64 + xn2)
        w_acc += (diag_gp - 2.0 * beta * (gxp * x) + (beta * beta * xgx_g) * (x * x)) / rho2
        rho2_acc += rho2
        epsr_acc += eps64 / rho2
    w_row = w_acc / n_cal
    mean_rho2 = rho2_acc / n_cal
    mean_epsr = epsr_acc / n_cal
    print(name, 'cal fisher row weights seconds', round(time.monotonic() - t0, 1), file=sys.stderr, flush=True)

    def evaluate(q):
        hnew = next_token_hidden(tc, norm, q)
        met, _ = score_hidden(hnew, labels, W_U, ref_lp)
        ha = last_pos_hidden(ac, norm, q)
        am, _ = arith_score(ha, targets, panels, W_U, margins0)
        met['arithmetic'] = am
        return met

    # ---- H1: matched-L2 radial vs tangential perturbations (float64 path) ----
    t0 = time.monotonic()
    W64 = W.double()
    W_U64 = W_U.double()
    step = max(1, N // N_H1)
    idx1 = [i * step for i in range(N_H1)]
    p.require(len(idx1) == N_H1 and idx1[-1] < N, 'h1 subsample')
    h1_raw = []
    x_norms = []
    epsr2_h1 = []
    for i in idx1:
        x = (r_t[i].double() + a_t[i].double() @ W64.t()).contiguous()
        xn2 = float(x @ x)
        xn = math.sqrt(xn2)
        x_norms.append(xn)
        rho2 = xn2 / d64 + eps64
        epsr2_h1.append((eps64 / rho2) ** 2)
        href = rms64(x)
        zref = F.linear(href, W_U64).double()
        lpref = F.log_softmax(zref, dim=-1)
        pref = lpref.exp()
        rows = []
        for eta in ETAS:
            deltas = [eta * x]
            for s in range(TANG_SEEDS):
                g = torch.Generator().manual_seed(SEED + 1000003 * i + 101 * s + int(round(eta * 1000)))
                v = torch.randn(d, generator=g, dtype=torch.float64)
                v = v - x * float(x @ v) / xn2
                v = v / v.norm()
                deltas.append(eta * xn * v)
            dm = torch.stack(deltas)
            hp = rms64(x.unsqueeze(0) + dm)
            lp = F.log_softmax(F.linear(hp, W_U64).double(), dim=-1)
            kls = (pref.unsqueeze(0) * (lpref.unsqueeze(0) - lp)).sum(1)
            rows.append([[float(kls[0]), float(kls[j + 1])] for j in range(TANG_SEEDS)])
        h1_raw.append(rows)
    ratios = []
    per_eta = {str(eta): [] for eta in ETAS}
    for rows in h1_raw:
        for ei, eta in enumerate(ETAS):
            for pair in rows[ei]:
                kr, kt = pair
                if kt > 0:
                    r = kr / kt
                    ratios.append(r)
                    per_eta[str(eta)].append(r)
    med_overall = median(ratios)
    h1 = dict(
        numerics='float64 manual RMSNorm (module upcasts to fp32; agreement checked)',
        etas=ETAS, n_positions=N_H1, tang_seeds=TANG_SEEDS,
        raw=h1_raw,
        median_ratio_overall=med_overall,
        median_ratio_per_eta={k: median(v) for k, v in per_eta.items()},
        min_ratio=min(ratios), max_ratio=max(ratios), n_ratios=len(ratios),
        kill_gate_threshold=KILL_GATE,
        verdict='FALSIFIED' if med_overall > KILL_GATE else 'PASS',
        mean_x_l2_norm=sum(x_norms) / len(x_norms),
        median_linearized_predicted_ratio=median(epsr2_h1),
        mean_eps_over_rho2=sum(math.sqrt(v) for v in epsr2_h1) / len(epsr2_h1))
    print(name, 'H1 seconds', round(time.monotonic() - t0, 1), 'median ratio', med_overall, file=sys.stderr, flush=True)
    STATE['models'][name] = dict(h1=h1)
    checkpoint()

    # ---- H2: decomposition of the actual 2-bit L27 W_down error ----
    t0 = time.monotonic()
    step2 = max(1, N // N_H2)
    idx2 = [i * step2 for i in range(N_H2)]
    p.require(len(idx2) == N_H2 and idx2[-1] < N, 'h2 subsample')
    a_s = a_t[idx2].double()
    x_s = (r_t[idx2].double() + a_s @ W64.t()).contiguous()
    xn2_s = (x_s * x_s).sum(1)
    rho2_s = xn2_s / d64 + eps64
    href_s = rms64(x_s)
    lpref_s = F.log_softmax(F.linear(href_s, W_U64).double(), dim=-1)
    p_s = lpref_s.exp()
    h2_per_c = {}
    for c in CS_H2:
        q = p.quant(W, BITS, c)
        dw = (W - q).double()
        dh = a_s @ dw.t()
        tot2 = (dh * dh).sum(1)
        dot = (dh * x_s).sum(1)
        rad2 = dot * dot / xn2_s
        tang2 = tot2 - rad2

        def fisher_risk(delta):
            coef = (delta * x_s).sum(1) / (d64 * eps64 + xn2_s)
            jd = (delta - x_s * coef.unsqueeze(1)) / rho2_s.sqrt().unsqueeze(1)
            dz = F.linear(jd * gamma64, W_U64).double()
            return (p_s * dz * dz).sum(1) - ((p_s * dz).sum(1)) ** 2

        risk = fisher_risk(dh)
        dh_perp = dh - x_s * (dot / xn2_s).unsqueeze(1)
        dh_par = x_s * (dot / xn2_s).unsqueeze(1)
        risk_perp = fisher_risk(dh_perp)
        risk_par = fisher_risk(dh_par)
        met = evaluate(q)
        key = cstr(c)
        h2_per_c[key] = dict(
            mean_total_l2_sq=float(tot2.mean()), mean_radial_l2_sq=float(rad2.mean()),
            mean_tangential_l2_sq=float(tang2.mean()),
            radial_energy_fraction=float(rad2.sum() / tot2.sum()),
            mean_fisher_risk=float(risk.mean()),
            mean_fisher_risk_tangential=float(risk_perp.mean()),
            mean_fisher_risk_radial=float(risk_par.mean()),
            actual_test_kl_nats=met['test_kl_nats'], actual_test_nll=met['test_nll'],
            actual_test_top1_agree=met['test_top1_agree'],
            arithmetic_correct=met['arithmetic']['correct'],
            raw=dict(total_l2_sq=[float(v) for v in tot2],
                     radial_l2_sq=[float(v) for v in rad2],
                     tangential_l2_sq=[float(v) for v in tang2],
                     fisher_risk=[float(v) for v in risk],
                     fisher_risk_tangential=[float(v) for v in risk_perp],
                     fisher_risk_radial=[float(v) for v in risk_par]))
        print(name, 'H2 c =', key, 'KL', met['test_kl_nats'], file=sys.stderr, flush=True)
        STATE['models'][name]['h2_per_c'] = h2_per_c
        checkpoint()
    cs_keys = [cstr(c) for c in CS_H2]
    kl_seq = [h2_per_c[k]['actual_test_kl_nats'] for k in cs_keys]
    corr = {}
    for metric in ('mean_total_l2_sq', 'mean_radial_l2_sq', 'mean_tangential_l2_sq',
                   'mean_fisher_risk', 'mean_fisher_risk_tangential', 'mean_fisher_risk_radial'):
        corr['kl_vs_' + metric] = pearson(kl_seq, [h2_per_c[k][metric] for k in cs_keys])
    rf_rtn = h2_per_c['1.00']['radial_energy_fraction']
    r_tang = corr['kl_vs_mean_fisher_risk_tangential']
    if rf_rtn < 0.25 and r_tang >= 0.8:
        h2_verdict = 'SUPPORTS_TANGENTIAL_FISHER_MECHANISM'
    elif rf_rtn >= 0.5:
        h2_verdict = 'RADIAL_DOMINATED_ERROR'
    else:
        h2_verdict = 'MIXED_INCONCLUSIVE'
    h2 = dict(cs=cs_keys, per_c=h2_per_c, correlations=corr,
              verdict_rule='radial_energy_fraction@rtn<0.25 and pearson(kl,risk_tang)>=0.8 -> SUPPORTS; radial_fraction>=0.5 -> RADIAL_DOMINATED; else MIXED',
              radial_energy_fraction_at_rtn=rf_rtn, verdict=h2_verdict)
    rtn_kl = h2_per_c['1.00']['actual_test_kl_nats']
    rtn_rel = abs(rtn_kl - prior_rtn) / prior_rtn
    p.require(rtn_rel < 5e-3, ('H2 rtn reproduction', rtn_kl, prior_rtn))
    print(name, 'H2 seconds', round(time.monotonic() - t0, 1), 'verdict', h2_verdict, file=sys.stderr, flush=True)
    del W_U64, W64
    gc.collect()
    STATE['models'][name]['h2'] = h2
    STATE['models'][name].pop('h2_per_c', None)
    checkpoint()

    # ---- H3: clipping objectives vs matched null ----
    t0 = time.monotonic()
    # quantizer consistency: full-matrix quant == per-block quant (bitwise)
    qc = p.quant(W, BITS, GRID[4])
    qb = torch.empty_like(W)
    for b in range(NBLOCKS):
        sl = slice(b * BLOCK, (b + 1) * BLOCK)
        qb[:, sl] = p.quant(W[:, sl].contiguous(), BITS, GRID[4])
    p.require(float((qc - qb).abs().max()) == 0.0, 'quant block consistency')
    objectives = ['RAW', 'ACT_DIAG', 'KRON_SIGMA', 'TANG_KRON'] + [f'SHUFFLED_SIGMA_{s}' for s in range(NULL_SEEDS)]
    chosen = {o: [] for o in objectives}
    for b in range(NBLOCKS):
        sl = slice(b * BLOCK, (b + 1) * BLOCK)
        wb = W[:, sl].contiguous()
        dws = [(wb - p.quant(wb, BITS, c)).double() for c in GRID]
        sb = sigmas[b]
        s2 = xrms2[sl]
        perms = []
        for s in range(NULL_SEEDS):
            g = torch.Generator().manual_seed(SEED + 700001 * (s + 1) + b)
            perms.append(torch.randperm(BLOCK, generator=g))
        losses = {o: [] for o in objectives}
        for dwm in dws:
            losses['RAW'].append(float((dwm * dwm).sum()))
            losses['ACT_DIAG'].append(float((dwm * dwm * s2.unsqueeze(0)).sum()))
            ds = dwm @ sb
            losses['KRON_SIGMA'].append(float((ds * dwm).sum()))
            losses['TANG_KRON'].append(float((ds * dwm * w_row.unsqueeze(1)).sum()))
            for s in range(NULL_SEEDS):
                pm = perms[s]
                ss = sb[pm][:, pm]
                losses[f'SHUFFLED_SIGMA_{s}'].append(float(((dwm @ ss) * dwm).sum()))
        for o in objectives:
            k = min(range(len(GRID)), key=lambda j: losses[o][j])
            chosen[o].append(GRID[k])
    h3_obj = {}
    for o in objectives:
        q = torch.empty_like(W)
        for b in range(NBLOCKS):
            sl = slice(b * BLOCK, (b + 1) * BLOCK)
            q[:, sl] = p.quant(W[:, sl].contiguous(), BITS, chosen[o][b])
        met = evaluate(q)
        h3_obj[o] = dict(alphas=chosen[o], mean_alpha=sum(chosen[o]) / NBLOCKS,
                         difference_count_vs_RAW=sum(x != y for x, y in zip(chosen[o], chosen['RAW'])),
                         **met)
        print(name, 'H3', o, 'KL', met['test_kl_nats'], 'arith', met['arithmetic']['correct'], file=sys.stderr, flush=True)
        STATE['models'][name]['h3_objectives'] = h3_obj
        checkpoint()
    my_raw_kl = h3_obj['RAW']['test_kl_nats']
    my_act_kl = h3_obj['ACT_DIAG']['test_kl_nats']
    best_existing = min(prior_best, my_raw_kl, my_act_kl)
    nulls = [h3_obj[f'SHUFFLED_SIGMA_{s}']['test_kl_nats'] for s in range(NULL_SEEDS)]
    new_kls = {o: h3_obj[o]['test_kl_nats'] for o in ('KRON_SIGMA', 'TANG_KRON')}
    best_new_obj = min(new_kls, key=lambda o: new_kls[o])
    best_new = new_kls[best_new_obj]
    gate_3pct = best_new <= PROMOTE_GATE * best_existing
    beats_null = all(best_new < nv for nv in nulls)
    promoted = gate_3pct and beats_null
    if promoted:
        h3_verdict = 'PROMOTED'
    elif gate_3pct:
        h3_verdict = 'NULL_MATCH'
    else:
        h3_verdict = 'FALSIFIED_UNDER_3PCT'
    raw_rel = abs(my_raw_kl - prior_kl['FROB_MSE']) / prior_kl['FROB_MSE']
    p.require(raw_rel < 5e-3, ('H3 RAW vs prior-study FROB_MSE', my_raw_kl, prior_kl['FROB_MSE']))
    h3 = dict(objectives=h3_obj,
              gate=dict(best_existing_kl_nats=best_existing, best_new_objective=best_new_obj,
                        best_new_kl_nats=best_new, promote_threshold_kl_nats=PROMOTE_GATE * best_existing,
                        new_objective_kls=new_kls, shuffled_null_kls=nulls,
                        gate_3pct_pass=gate_3pct, beats_all_nulls=beats_null, promoted=promoted,
                        rule='promoted iff best(KRON_SIGMA,TANG_KRON) <= 0.97*min(prior-study labels, RAW, ACT_DIAG) and strictly < all 3 nulls'),
              verdict=h3_verdict)
    print(name, 'H3 seconds', round(time.monotonic() - t0, 1), 'verdict', h3_verdict, file=sys.stderr, flush=True)

    result = dict(
        config=dict(rms_norm_eps=eps, hidden=d, vocab=int(W_U.shape[0]), layers=28,
                    block=BLOCK, nblocks=NBLOCKS, bits=BITS, grid=GRID, h2_cs=CS_H2,
                    etas=ETAS, n_h1=N_H1, n_h2=N_H2, tang_seeds=TANG_SEEDS,
                    null_seeds=NULL_SEEDS, seed=SEED, kill_gate=KILL_GATE, promote_gate=PROMOTE_GATE,
                    note='block size 128 matches the prior-study harness exactly (an earlier prompt said g=64; the harness is authoritative)'),
        reference_prior_study=dict(condition_kl_nats=prior_kl, rtn_max_kl_nats=prior_rtn,
                              best_existing_kl_nats=prior_best, fp32_arithmetic_correct=prior_fp32_arith),
        verification=dict(
            shortcut_hidden_max_abs_diff=dict(test=diff_test, cal=diff_cal, arithmetic=diff_arith),
            manual_norm64_vs_module_rel=norm64_rel,
            test_scores_nll_bitwise_match=True, arith_score_bitwise_match=True,
            quant_block_consistency_bitwise=True,
            fp32_arithmetic_correct=arith0['correct'],
            fp32_arithmetic_matches_prior_study=bool(arith0['correct'] == prior_fp32_arith),
            h2_rtn_reproduction=dict(kl_nats=rtn_kl, prior_study_rtn_max_kl_nats=prior_rtn, rel_diff=rtn_rel),
            h3_raw_vs_prior_study_frob_mse=dict(kl_nats=my_raw_kl, prior_study_kl_nats=prior_kl['FROB_MSE'], rel_diff=raw_rel)),
        cal=dict(n_valid_tokens=n_cal, mean_rho2=mean_rho2, mean_eps_over_rho2=mean_epsr,
                 xrms2_summary=dict(mean=float(xrms2.mean()), min=float(xrms2.min()), max=float(xrms2.max())),
                 fisher_row_weight_summary=dict(mean=float(w_row.mean()), min=float(w_row.min()), max=float(w_row.max())),
                 fisher_row_weight=[float(v) for v in w_row]),
        prose_fp32=dict(**prose0, arithmetic=arith0),
        h1=h1, h2=h2, h3=h3)
    del model, W, tc, cc, ac, ref_lp
    gc.collect()
    return result


def verify(path):
    text = path.read_text()

    def no_nan(x):
        raise RuntimeError('non-finite constant in JSON: ' + x)

    doc = json.loads(text, parse_constant=no_nan)
    p.require(doc['status'] == 'COMPLETE', 'status not COMPLETE')
    p.require(doc['script_sha256'] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest(), 'script sha mismatch')
    report = {'status': 'OK', 'models': {}}
    for name, m in doc['models'].items():
        h1 = m['h1']
        ratios = []
        per_eta = {str(e): [] for e in h1['etas']}
        for rows in h1['raw']:
            for ei, eta in enumerate(h1['etas']):
                for pair in rows[ei]:
                    kr, kt = pair
                    if kt > 0:
                        r = kr / kt
                        ratios.append(r)
                        per_eta[str(eta)].append(r)
        med = median(ratios)
        p.require(abs(med - h1['median_ratio_overall']) <= 1e-9 * max(1.0, abs(med)), ('h1 median', name))
        for eta in h1['etas']:
            k = str(eta)
            p.require(abs(median(per_eta[k]) - h1['median_ratio_per_eta'][k]) <= 1e-9 * max(1.0, abs(med)), ('h1 per-eta', name, k))
        v1 = 'FALSIFIED' if med > h1['kill_gate_threshold'] else 'PASS'
        p.require(v1 == h1['verdict'], ('h1 verdict', name))
        h2 = m['h2']
        for key in h2['cs']:
            pc = h2['per_c'][key]
            raw = pc['raw']
            n = len(raw['total_l2_sq'])
            p.require(n == m['config']['n_h2'], ('h2 raw length', name, key))
            for field, agg in (('total_l2_sq', 'mean_total_l2_sq'), ('radial_l2_sq', 'mean_radial_l2_sq'),
                               ('tangential_l2_sq', 'mean_tangential_l2_sq'), ('fisher_risk', 'mean_fisher_risk'),
                               ('fisher_risk_tangential', 'mean_fisher_risk_tangential'),
                               ('fisher_risk_radial', 'mean_fisher_risk_radial')):
                mean = sum(raw[field]) / n
                p.require(abs(mean - pc[agg]) <= 1e-9 * max(1.0, abs(mean)), ('h2 mean', name, key, field))
            rad_frac = sum(raw['radial_l2_sq']) / sum(raw['total_l2_sq'])
            p.require(abs(rad_frac - pc['radial_energy_fraction']) <= 1e-9 * max(1.0, rad_frac), ('h2 radfrac', name, key))
        kl_seq = [h2['per_c'][k]['actual_test_kl_nats'] for k in h2['cs']]
        for metric, stored in h2['correlations'].items():
            field = metric[len('kl_vs_'):]
            r = pearson(kl_seq, [h2['per_c'][k][field] for k in h2['cs']])
            p.require(abs(r - stored) <= 1e-9 * max(1.0, abs(r)), ('h2 corr', name, metric))
        h3 = m['h3']
        objs = h3['objectives']
        g = h3['gate']
        best_existing = min(m['reference_prior_study']['best_existing_kl_nats'],
                            objs['RAW']['test_kl_nats'], objs['ACT_DIAG']['test_kl_nats'])
        p.require(abs(best_existing - g['best_existing_kl_nats']) <= 1e-12 * best_existing, ('h3 best existing', name))
        new_kls = {o: objs[o]['test_kl_nats'] for o in ('KRON_SIGMA', 'TANG_KRON')}
        best_new_obj = min(new_kls, key=lambda o: new_kls[o])
        best_new = new_kls[best_new_obj]
        nulls = [objs[f'SHUFFLED_SIGMA_{s}']['test_kl_nats'] for s in range(m['config']['null_seeds'])]
        gate_3pct = best_new <= m['config']['promote_gate'] * best_existing
        beats_null = all(best_new < nv for nv in nulls)
        promoted = gate_3pct and beats_null
        p.require(promoted == g['promoted'] and gate_3pct == g['gate_3pct_pass'] and beats_null == g['beats_all_nulls'], ('h3 gate', name))
        p.require(best_new_obj == g['best_new_objective'], ('h3 best new obj', name))
        v3 = 'PROMOTED' if promoted else ('NULL_MATCH' if gate_3pct else 'FALSIFIED_UNDER_3PCT')
        p.require(v3 == h3['verdict'], ('h3 verdict', name))
        ver = m['verification']
        p.require(max(ver['shortcut_hidden_max_abs_diff'].values()) < 1e-6, ('shortcut', name))
        p.require(ver['h2_rtn_reproduction']['rel_diff'] < 5e-3, ('rtn repro', name))
        p.require(ver['h3_raw_vs_prior_study_frob_mse']['rel_diff'] < 5e-3, ('raw repro', name))
        p.require(ver['fp32_arithmetic_matches_prior_study'], ('fp32 arith vs prior study', name))
        for o, ov in objs.items():
            p.require(0 <= ov['arithmetic']['correct'] <= ov['arithmetic']['n'], ('arith range', name, o))
        report['models'][name] = dict(
            h1_median_ratio=med, h1_verdict=v1,
            h2_verdict=h2['verdict'], h2_radial_fraction_at_rtn=h2['radial_energy_fraction_at_rtn'],
            h3_best_new_objective=best_new_obj, h3_best_new_kl=best_new,
            h3_best_existing_kl=best_existing, h3_null_kls=nulls, h3_verdict=v3,
            fp32_arith_correct=ver['fp32_arithmetic_correct'],
            checks='PASS')
    payload = json.dumps(report, sort_keys=True, separators=(',', ':'))
    print(payload)
    print('VERIFY_SHA256 ' + hashlib.sha256(payload.encode()).hexdigest())


def main():
    global OUTPUT
    p.require(sys.flags.isolated and sys.dont_write_bytecode, 'requires -I -B')
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('HF_HUB_OFFLINE') == '1', 'offline CPU required')
    p.require(os.environ.get('PYTHONDONTWRITEBYTECODE') == '1', 'pydontwritebytecode required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('B', 'I', 'both'), default='both')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    OUTPUT = args.out
    if args.verify:
        verify(args.out)
        return
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    s = importlib.util.spec_from_file_location('arith', SCRIPT.with_name('probe_arith_panel.py'))
    arith = importlib.util.module_from_spec(s)
    s.loader.exec_module(arith)
    p.require(torch.get_num_interop_threads() == 1, 'interop threads')
    STATE.update(status='INCOMPLETE', script_sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
                 test_passages=p.TEST, calibration_passages=p.CAL, grid=GRID, bits=BITS, models={})
    checkpoint()
    names = ('B', 'I') if args.model == 'both' else (args.model,)
    with torch.inference_mode():
        for name in names:
            STATE['models'][name] = run_model(name, arith.w14)
            checkpoint()
    verdicts = {n: STATE['models'][n]['h3']['verdict'] for n in names}
    if all(v == 'PROMOTED' for v in verdicts.values()):
        overall = 'PROMOTED_BOTH'
    elif any(v == 'PROMOTED' for v in verdicts.values()):
        overall = 'MIXED_ONE_MODEL'
    elif all(v == 'NULL_MATCH' for v in verdicts.values()):
        overall = 'NULL_MATCH_BOTH'
    elif all(v == 'FALSIFIED_UNDER_3PCT' for v in verdicts.values()):
        overall = 'FALSIFIED_BOTH'
    else:
        overall = 'MIXED'
    STATE['h3_overall'] = dict(per_model=verdicts, overall=overall,
                               rule='PROMOTED_BOTH iff promoted on B and I; else honest tag from per-model verdicts')
    STATE['status'] = 'COMPLETE'
    checkpoint()
    print('DONE', json.dumps(STATE['h3_overall']), file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
