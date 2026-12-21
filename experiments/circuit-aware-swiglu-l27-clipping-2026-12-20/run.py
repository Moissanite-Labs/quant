"""Circuit-aware SwiGLU L27 clipping suite. CPU FP32, offline, deterministic.

Isolates the gate and value matrices of layers 24-27 (gate-only vs value-only
quantization at 2 and 3 bits), runs the equal-bit E2 conditions on layers 24-27
(including the INV vs SURG orderings), and clips the last layer's down-projection
in 70 blocks of 128 columns with five selection metrics (RTN_MAX, FROB_MSE,
RAW_E_GRAM, GAIN_EGAMMA_GRAM, ACT_EGAMMA_CAL) over a legacy alpha grid
(0.65..1.00) and an unconstrained extended grid (0.35..1.00) at 2 and 3 bits.

Models: Qwen2.5-1.5B (B) and Qwen2.5-1.5B-Instruct (I), loaded from the local
Hugging Face cache. The arithmetic panel is 142 prompts (71 digit, 71 word).

Results are checkpointed as incomplete until every specified condition and
verification has completed. Wall times are printed, never included in JSON.

Reproduce (CPU only, models from the local Hugging Face cache):
  CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -I -B run.py --model B --out results_B.json
  CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -I -B run.py --model I --out results_I.json
"""
import ast
import argparse
import copy
import gc
import hashlib
import itertools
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
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT = Path(__file__).resolve()

MODELS = {'B': 'Qwen2.5-1.5B', 'I': 'Qwen2.5-1.5B-Instruct'}
ALPHAS = (0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0)
SEED = 2101601

TEST = [
    "A scheduler holds runnable tasks in a queue and transfers control when the current task yields. The queue policy can affect latency even when total work remains unchanged. Engineers inspect traces to understand which requests waited and which resources were already occupied. A trace is useful only when its clock and event labels are interpreted consistently across the components being observed.",
    "A compiler translates a program through several intermediate representations before emitting machine instructions. Each representation exposes different opportunities for optimization while preserving the meaning of the source. A careful implementation also records enough information to relate generated code back to the original file, so a debugger can explain where an exception arose and which variables were visible.",
    "A storage service writes a journal before changing durable state. After an interruption it can replay completed entries and discard incomplete work. The recovery procedure depends on the ordering guarantees of the underlying device, and testing it requires interruptions at many points in the write path. Monitoring should distinguish delayed persistence from failed persistence so that operators can respond appropriately.",
    "A topological space records which subsets are considered open. Continuity can then be expressed through the inverse images of those sets, without assuming a distance function. This language provides a common setting for studying convergence and connectedness. Examples from geometry show why a property may survive continuous deformation even though lengths and angles do not remain fixed.",
    "A proof by contradiction begins by assuming the negation of the desired statement and deriving an inconsistency. Its force depends on the validity of every step connecting the assumption to that inconsistency. An explanation should identify where each hypothesis is used, because a proof that silently relies on an extra condition may not establish the statement that was originally claimed.",
    "In graph theory, a path describes a sequence of adjacent vertices. Connectivity concerns whether such a path exists between specified vertices, whereas a cut separates a graph into parts by removing selected edges. These concepts help explain network resilience. The usefulness of a definition often becomes clearer when examples and counterexamples are examined side by side.",
    "A cell membrane separates the interior of a cell from its surroundings while allowing regulated exchange. Proteins embedded in the membrane can transport molecules, receive signals, or anchor structural components. Their activity depends on the local chemical environment. Researchers combine imaging with targeted interventions to distinguish correlation from mechanisms that actually influence cellular behavior.",
    "A wave carries energy through a medium or a field while its local disturbance changes over time. When waves meet, their displacements can combine to produce interference. The observed pattern depends on the source, the geometry, and the boundary conditions. Measurements taken at different locations help reveal whether an apparent feature is stable or caused by a transient reflection.",
    "Ecologists study how organisms interact with each other and with their physical environment. A change in habitat can affect food availability, shelter, and movement at the same time. Field observations are complemented by experiments when possible, since several competing explanations may fit the same pattern. Long term records reveal changes that a brief survey could easily overlook.",
    "Historical archives preserve records created for many different purposes, including administration, commerce, and personal correspondence. Each source reflects the circumstances and priorities of its author. Historians compare independent accounts and attend to omissions before drawing conclusions. The survival of a document is itself a selective process, so the surviving record should not be mistaken for a complete account.",
    "Markets coordinate exchanges among people who have different preferences and information. Prices can summarize some local conditions, but they do not reveal every cost imposed on others. Economists examine institutions and incentives as well as individual choices. When evidence comes from a particular setting, applying the conclusion elsewhere requires attention to differences in rules, behavior, and available alternatives.",
    "A port city often develops through connections among merchants, workers, officials, and surrounding communities. Its buildings and records may show the movement of goods and ideas across long distances. The interpretation of those traces changes as new evidence becomes available. Local history can therefore illuminate wider political and economic change without treating every place as identical."
]
CAL = [
    "A language implementation can represent scopes as linked environments. A lookup begins in the local environment and follows links until it finds the requested binding. Testing shadowing rules requires carefully chosen examples and a clear description of when an environment is created.",
    "A scientist compares observations with a model and examines the remaining discrepancies. The comparison should account for measurement uncertainty and for assumptions made during collection. Unexpected patterns can motivate a revised experiment or a more precise description of the phenomenon.",
    "A library preserves manuscripts under controlled conditions and documents their provenance. Conservators inspect damage before selecting materials for repair. Their notes allow later researchers to distinguish an original feature from a change introduced during conservation.",
    "An ecosystem contains organisms that respond to seasonal conditions and to each other. A survey protocol records where observations were made and how effort varied. Repeated visits can reveal patterns that are obscured when the site is observed only briefly."
]
DIGIT_PROMPTS = [
    "1 + 1 = ",
    "1 + 2 = ",
    "2 + 1 = ",
    "1 + 3 = ",
    "2 + 2 = ",
    "3 + 1 = ",
    "1 + 4 = ",
    "2 + 3 = ",
    "3 + 2 = ",
    "4 + 1 = ",
    "1 + 5 = ",
    "2 + 4 = ",
    "3 + 3 = ",
    "4 + 2 = ",
    "5 + 1 = ",
    "1 + 6 = ",
    "2 + 5 = ",
    "3 + 4 = ",
    "4 + 3 = ",
    "5 + 2 = ",
    "6 + 1 = ",
    "1 + 7 = ",
    "2 + 6 = ",
    "3 + 5 = ",
    "4 + 4 = ",
    "5 + 3 = ",
    "6 + 2 = ",
    "7 + 1 = ",
    "1 + 8 = ",
    "2 + 7 = ",
    "3 + 6 = ",
    "4 + 5 = ",
    "5 + 4 = ",
    "6 + 3 = ",
    "7 + 2 = ",
    "8 + 1 = ",
    "3 - 1 = ",
    "3 - 2 = ",
    "4 - 1 = ",
    "4 - 2 = ",
    "4 - 3 = ",
    "5 - 1 = ",
    "5 - 2 = ",
    "5 - 3 = ",
    "5 - 4 = ",
    "6 - 1 = ",
    "6 - 2 = ",
    "6 - 3 = ",
    "6 - 4 = ",
    "6 - 5 = ",
    "7 - 1 = ",
    "7 - 2 = ",
    "7 - 3 = ",
    "7 - 4 = ",
    "7 - 5 = ",
    "7 - 6 = ",
    "8 - 1 = ",
    "8 - 2 = ",
    "8 - 3 = ",
    "8 - 4 = ",
    "8 - 5 = ",
    "8 - 6 = ",
    "8 - 7 = ",
    "9 - 1 = ",
    "9 - 2 = ",
    "9 - 3 = ",
    "9 - 4 = ",
    "9 - 5 = ",
    "9 - 6 = ",
    "9 - 7 = ",
    "9 - 8 = "
]
WORD_PROMPTS = [
    "ten plus ten equals twenty\ntwenty minus ten equals ten\none plus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\none plus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\ntwo plus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\none plus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\ntwo plus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nthree plus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\none plus four equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\ntwo plus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nthree plus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfour plus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\none plus five equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\ntwo plus four equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nthree plus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfour plus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfive plus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\none plus six equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\ntwo plus five equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nthree plus four equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfour plus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfive plus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nsix plus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\none plus seven equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\ntwo plus six equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nthree plus five equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfour plus four equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfive plus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nsix plus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nseven plus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\none plus eight equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\ntwo plus seven equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nthree plus six equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfour plus five equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfive plus four equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nsix plus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nseven plus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\neight plus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nthree minus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nthree minus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfour minus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfour minus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfour minus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfive minus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfive minus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfive minus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nfive minus four equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nsix minus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nsix minus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nsix minus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nsix minus four equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nsix minus five equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nseven minus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nseven minus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nseven minus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nseven minus four equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nseven minus five equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nseven minus six equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\neight minus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\neight minus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\neight minus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\neight minus four equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\neight minus five equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\neight minus six equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\neight minus seven equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nnine minus one equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nnine minus two equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nnine minus three equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nnine minus four equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nnine minus five equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nnine minus six equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nnine minus seven equals",
    "ten plus ten equals twenty\ntwenty minus ten equals ten\nnine minus eight equals"
]
ANSWERS = [
    2,
    3,
    3,
    4,
    4,
    4,
    5,
    5,
    5,
    5,
    6,
    6,
    6,
    6,
    6,
    7,
    7,
    7,
    7,
    7,
    7,
    8,
    8,
    8,
    8,
    8,
    8,
    8,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    9,
    2,
    1,
    3,
    2,
    1,
    4,
    3,
    2,
    1,
    5,
    4,
    3,
    2,
    1,
    6,
    5,
    4,
    3,
    2,
    1,
    7,
    6,
    5,
    4,
    3,
    2,
    1,
    8,
    7,
    6,
    5,
    4,
    3,
    2,
    1
]
WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine"
]


def require(ok, message):
    if not ok:
        raise RuntimeError(str(message))


def quant(w, bits, alpha=1.0):
    s = w.shape
    v = w.reshape(-1, 128)
    lo = v.amin(1, keepdim=True); hi = v.amax(1, keepdim=True)
    mid = (lo+hi)*0.5; radius = (hi-lo)*0.5*alpha
    low = mid-radius; high = mid+radius
    scale = ((high-low)/((1 << bits)-1)).clamp_min(1e-30)
    # Affine offset is a real-valued zero point; it exactly maps clipped endpoints.
    zp = -low/scale
    return ((v/scale+zp).round().clamp(0, (1 << bits)-1)-zp).mul(scale).reshape(s)


def definitions():
    out = []
    def add(prefix, layers, gb, vb, down=False):
        out.append((prefix, {i: (gb, vb, 4 if down else None) for i in layers}))
    late = range(24, 28); mid = (6, 11, 15, 19); all_ = range(28)
    for g, v in ((3, 3), (4, 2), (2, 4)): add(f'L24_27_G{g}_V{v}', late, g, v)
    out.append(('L24_27_SURG_G4_24_26_V4_25_27', {i: (4, 2, None) if i % 2 == 0 else (2, 4, None) for i in late}))
    out.append(('L24_27_INV_V4_24_26_G4_25_27', {i: (2, 4, None) if i % 2 == 0 else (4, 2, None) for i in late}))
    for g, v in ((4, 4), (5, 3), (3, 5)): add(f'L24_27_G{g}_V{v}', late, g, v)
    for g, v in ((3, 3), (4, 2), (2, 4)): add(f'MID4_G{g}_V{v}', mid, g, v)
    for g, v in ((3, 3), (4, 2), (2, 4), (4, 4), (5, 3), (3, 5)): add(f'ALL_G{g}_V{v}', all_, g, v)
    for g, v in ((4, 4), (5, 3), (3, 5)): add(f'ALL_D4_G{g}_V{v}', all_, g, v, True)
    require(len(out) == 20, 'condition count')
    return out


def batch(tok, rows):
    return tok(rows, padding=True, return_tensors='pt', add_special_tokens=False)


def hidden(model, data):
    return model.model(**data, use_cache=False).last_hidden_state


def arithmetic(model, data, targets, panels, ref=None):
    h = hidden(model, data); mask = data['attention_mask']
    # Right padding: last valid token is at length-1.
    h = h[torch.arange(len(h)), mask.sum(1)-1]
    top = []; margins = []
    for start in range(0, len(h), 24):
        z = F.linear(h[start:start+24], model.lm_head.weight).float()
        truth = targets[start:start+len(z)]; idx = torch.arange(len(z))
        top.append(z.argmax(1)); true = z[idx, truth].clone(); z[idx, truth] = -torch.inf
        margins.append((true-z.max(1).values).double())
    top = torch.cat(top); margin = torch.cat(margins); hit = top == targets
    out = dict(accuracy=float(hit.double().mean()), correct=int(hit.sum()), n=len(hit),
               panel_accuracy={k: float(hit[ix].double().mean()) for k, ix in panels.items()},
               mean_margin=float(margin.mean()), mean_abs_margin_shift=float((margin-ref).abs().mean()) if ref is not None else 0.)
    return out, margin


def capture(model, data):
    sums = torch.zeros(8960, dtype=torch.float64); count = 0
    def hook(_m, args):
        nonlocal count
        x = args[0][data['attention_mask'].bool()].double()
        sums.add_(x.square().sum(0)); count += len(x)
    handle = model.model.layers[27].mlp.down_proj.register_forward_pre_hook(hook)
    try:
        hidden(model, data)
    finally:
        handle.remove()
    return (sums/count).sqrt().float()


def score_with_diagnostics(model, data, ref=None):
    h = hidden(model, data)
    mask = data['attention_mask'][:, :-1].bool() & data['attention_mask'][:, 1:].bool()
    h = h[:, :-1][mask]; labels = data['input_ids'][:, 1:][mask]
    logps = []; nll = 0.; kl = 0.; agree = 0; n = len(labels)
    norm = 0.; entropy = 0.; top = 0.
    for start in range(0, n, 32):
        logits = F.linear(h[start:start+32], model.lm_head.weight).float()
        lp = F.log_softmax(logits, dim=-1); prob = lp.exp()
        norm += float(logits.norm(dim=-1).double().sum())
        entropy += float((-(prob*lp).sum(-1)).double().sum())
        top += float(prob.max(-1).values.double().sum())
        idx = labels[start:start+32]
        nll += float(-lp.gather(1, idx[:, None]).double().sum())
        if ref is None: logps.append(lp)
        else:
            rp = ref[start:start+len(lp)]
            kl += float((rp.exp()*(rp-lp)).double().sum())
            agree += int((rp.argmax(-1) == lp.argmax(-1)).sum())
    nll /= n
    result = dict(test_nll=nll, test_ppl=math.exp(nll), positions=n, mean_logit_norm=norm/n,
                  mean_entropy=entropy/n, mean_top1_probability=top/n)
    if ref is None: return result, torch.cat(logps)
    result.update(test_kl_nats=kl/n, test_top1_agree=agree/n)
    return result, None


def clipped_fast(down, bits, gram, gain, xrms, alphas):
    names = ('RTN_MAX', 'FROB_MSE', 'RAW_E_GRAM', 'GAIN_EGAMMA_GRAM', 'ACT_EGAMMA_CAL')
    require(down.ndim == 2 and down.shape[1] == 8960 and down.shape[0] == gram.shape[0] == gain.shape[0],
            ('unexpected down shape', down.shape))
    chosen = {k: [] for k in names}; matrices = {k: torch.empty_like(down) for k in names}
    for b in range(70):
        original = down[:, b*128:(b+1)*128].contiguous()
        candidates = [quant(original, bits, a) for a in alphas]
        d = torch.stack([original-q for q in candidates])
        raw = torch.matmul(gram, d); weighted = torch.matmul(gain, d)
        losses = torch.stack((d.square().sum((1, 2)), (d*raw).sum((1, 2)), (d*weighted).sum((1, 2)),
                              ((d*weighted)*xrms[b*128:(b+1)*128].square()).sum((1, 2))), dim=1)
        for j, name in enumerate(names):
            k = alphas.index(1.0) if j == 0 and 1.0 in alphas else (len(alphas)-1 if j == 0 else int(losses[:, j-1].argmin()))
            chosen[name].append(alphas[k]); matrices[name][:, b*128:(b+1)*128].copy_(candidates[k])
    return matrices, chosen


def condition_defs():
    iso = []
    for bits in (3, 2):
        for gate, value in ((bits, None), (None, bits)):
            g = str(gate) if gate else 'FP32'
            v = str(value) if value else 'FP32'
            iso.append((f'ISO_L24_27_G{g}_V{v}', {i: (gate, value, None) for i in range(24, 28)}))
    return iso


def max_logits_diff(a, b, weight):
    x = a.reshape(-1, a.shape[-1]); y = b.reshape(-1, b.shape[-1])
    maximum = 0.0
    for start in range(0, len(x), 32):
        za = F.linear(x[start:start+32], weight)
        zb = F.linear(y[start:start+32], weight)
        maximum = max(maximum, float((za-zb).abs().max()))
    return maximum


class Cache:
    """Caches per-part inputs, layer inputs and full outputs for one batch."""

    def __init__(self, model, data, batch_size, arithmetic=False):
        self.model, self.data, self.arithmetic = model, data, arithmetic
        self.parts = []
        for offset in range(0, len(data['input_ids']), batch_size):
            part = {k: v[offset:offset+batch_size] for k, v in data.items()}
            saved = {}
            handles = []
            for layer_index in (24, 27):
                def hook(module, args, kwargs, index=layer_index):
                    saved[index] = (args[0].clone(), dict(kwargs))
                handles.append(model.model.layers[layer_index].register_forward_pre_hook(hook, with_kwargs=True))
            def residual_hook(module, args):
                saved['residual'] = args[0].clone()
            def activation_hook(module, args):
                saved['activation'] = args[0].clone()
            last = model.model.layers[27]
            handles.append(last.post_attention_layernorm.register_forward_pre_hook(residual_hook))
            handles.append(last.mlp.down_proj.register_forward_pre_hook(activation_hook))
            norm = model.model.norm
            try:
                if arithmetic:
                    model.model.norm = torch.nn.Identity()
                full = hidden(model, part)
            finally:
                model.model.norm = norm
                for handle in handles: handle.remove()
            if arithmetic:
                full = self.scored_norm(full, part)
            self.parts.append((part, saved, full))
        self.full = torch.cat([part[2] for part in self.parts])

    def scored_norm(self, x, part):
        if not self.arithmetic:
            return self.model.model.norm(x)
        idx = torch.arange(len(x))
        positions = part['attention_mask'].sum(1) - 1
        scored = self.model.model.norm(x[idx, positions])
        result = torch.zeros_like(x)
        result[idx, positions] = scored
        return result

    def down_only(self):
        outputs = []
        down = self.model.model.layers[27].mlp.down_proj
        for part, saved, _ in self.parts:
            outputs.append(self.scored_norm(saved['residual'] + down(saved['activation']), part))
        return torch.cat(outputs)

    def run(self, start):
        outputs = []
        for part, saved, full in self.parts:
            x, kwargs = saved[start]
            for layer in self.model.model.layers[start:]:
                x = layer(x, **kwargs)
            outputs.append(self.scored_norm(x, part))
        return torch.cat(outputs)


STATE = {}
OUTPUT = None


def checkpoint():
    path = OUTPUT
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(STATE, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
    tmp.replace(path)


def run_model(name):
    global hidden
    print('load', name, file=sys.stderr, flush=True)
    repo = MODELS[name]
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    tok.padding_side = 'right'; tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(repo, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation='eager').eval()
    require(len(model.model.layers) == 28, 'layer count')
    test = batch(tok, TEST); cal = batch(tok, CAL)
    rows = DIGIT_PROMPTS + WORD_PROMPTS
    require(len(rows) == 142, 'arithmetic panel')
    y = ANSWERS; words = WORDS
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in range(10)]
    word_ids = [tok.encode(' '+word, add_special_tokens=False)[0] for word in words]
    targets = torch.tensor([digit_ids[int(v)] for v in y] + [word_ids[int(v)] for v in y])
    for i, row in enumerate(rows):
        suffix = str(int(y[i % 71])) if i < 71 else ' '+words[int(y[i % 71])]
        require(tok.encode(row+suffix, add_special_tokens=False) == tok.encode(row, add_special_tokens=False)+[int(targets[i])],
                ('suffix', i))
    arith = batch(tok, rows)
    panels = {'D_ADD': slice(0, 36), 'D_SUB': slice(36, 71), 'W_ADD': slice(71, 107), 'W_SUB': slice(107, 142)}
    start = time.monotonic(); tc = Cache(model, test, 12); ac = Cache(model, arith, 32, arithmetic=True)
    print(name, 'FP32 full prose+arithmetic seconds', round(time.monotonic()-start, 3), file=sys.stderr, flush=True)
    original_hidden = hidden
    cache_map = {id(test): tc, id(arith): ac}
    selected = [None]
    def cached_hidden(m, data):
        cache = cache_map.get(id(data))
        if cache is None or selected[0] is None:
            return original_hidden(m, data)
        if selected[0] == -1:
            return cache.full
        if selected[0] == 28:
            return cache.down_only()
        return cache.run(selected[0])
    hidden = cached_hidden
    selected[0] = -1
    prose0, reference = score_with_diagnostics(model, test)
    arith0, margins = arithmetic(model, arith, targets, panels)
    prose0.update(test_kl_nats=0., test_top1_agree=1., delta_nll=0.)
    result = {'FP32': dict(**prose0, arithmetic=arith0), 'verification': {}, 'isolated': {}, 'E2': {}, 'E3': {}}
    STATE['models'][name] = result; checkpoint()
    for ix in (24, 27):
        parity = {}
        for tag, cache in (('prose', tc), ('arithmetic', ac)):
            cached = cache.run(ix)
            parity[tag+'_hidden_max_abs_diff'] = float((cached-cache.full).abs().max())
            # Last-token logits are the full arithmetic output. Prose includes all positions.
            if tag == 'arithmetic':
                positions = arith['attention_mask'].sum(1)-1; idx = torch.arange(len(positions))
                a, b = cached[idx, positions], cache.full[idx, positions]
            else:
                a, b = cached, cache.full
            parity[tag+'_logits_max_abs_diff'] = max_logits_diff(a, b, model.lm_head.weight)
        result['verification']['cache_from_'+str(ix-1)] = parity
        require(max(parity.values()) == 0.0, ('cache mismatch', parity))
        checkpoint()
    for tag, cache in (('prose', tc), ('arithmetic', ac)):
        fast = cache.down_only()
        full = cache.run(27)
        diff = float((fast-full).abs().max())
        result['verification'][tag+'_down_shortcut_hidden_max_abs_diff'] = diff
        require(diff < 1e-6, ('down shortcut mismatch', tag, diff))
    checkpoint()
    selected[0] = None
    xrms = capture(model, cal)
    gram = model.model.embed_tokens.weight.T @ model.model.embed_tokens.weight
    gamma = model.model.norm.weight; gg = gamma[:, None]*gram*gamma[None, :]
    originals = {(i, k): getattr(model.model.layers[i].mlp, k).weight.detach().clone()
                 for i in range(24, 28) for k in ('gate_proj', 'up_proj')}
    originals[(27, 'down_proj')] = model.model.layers[27].mlp.down_proj.weight.detach().clone()
    def evaluate(start):
        selected[0] = start
        t, _ = score_with_diagnostics(model, test, reference); t['delta_nll'] = t['test_nll']-prose0['test_nll']
        a, _ = arithmetic(model, arith, targets, panels, margins); t['arithmetic'] = a
        return t
    for group, defs in (('isolated', condition_defs()), ('E2', definitions()[:8])):
        for label, allocation in defs:
            print(name, label, file=sys.stderr, flush=True)
            changed = []
            try:
                for i, (g, v, d) in allocation.items():
                    for key, bits in (('gate_proj', g), ('up_proj', v), ('down_proj', d)):
                        if bits is not None:
                            w = getattr(model.model.layers[i].mlp, key).weight
                            w.copy_(quant(originals[(i, key)], bits)); changed.append((i, key))
                first = min(allocation)
                result[group][label] = evaluate(24 if first == 24 else 6 if first == 6 else 0)
                checkpoint()
            finally:
                for i, key in changed: getattr(model.model.layers[i].mlp, key).weight.copy_(originals[(i, key)])
    w = model.model.layers[27].mlp.down_proj.weight
    grids = {'legacy': tuple(ALPHAS), 'extended': tuple(round(.35 + .05*i, 2) for i in range(14))}
    evaluated = {}
    checked_quantized_shortcut = False
    for grid_name, grid in grids.items():
        result.setdefault('grids', {})[grid_name] = {}
        for bits in ((2,) if grid_name == 'extended' else (3, 2)):
            matrices, choices = clipped_fast(originals[(27, 'down_proj')], bits, gram, gg, xrms, grid)
            names = list(choices)
            counts = {a+'_vs_'+b: sum(x != y for x, y in zip(choices[a], choices[b]))
                      for a, b in itertools.combinations(names, 2)}
            item = {'grid': list(grid), 'alpha': choices, 'difference_count': counts,
                    'mean_alpha': {k: sum(v)/len(v) for k, v in choices.items()}, 'conditions': {}}
            result['grids'][grid_name][str(bits)] = item
            try:
                for label, q in matrices.items():
                    identity = (bits, tuple(choices[label]))
                    if identity in evaluated:
                        other_grid, other_label, values = evaluated[identity]
                        values = copy.deepcopy(values)
                        values['identical_alpha_to'] = other_grid + ':' + other_label
                    else:
                        print(name, grid_name, bits, label, file=sys.stderr, flush=True)
                        w.copy_(q)
                        if not checked_quantized_shortcut:
                            for tag, cache in (('prose', tc), ('arithmetic', ac)):
                                fast = cache.down_only()
                                full = cache.run(27)
                                diff = float((fast-full).abs().max())
                                result['verification'][tag+'_quantized_down_shortcut_hidden_max_abs_diff'] = diff
                                require(diff < 1e-6, ('quantized down shortcut mismatch', tag, diff))
                            checked_quantized_shortcut = True
                        values = evaluate(28)
                        evaluated[identity] = (grid_name, label, copy.deepcopy(values))
                    item['conditions'][label] = values
                    checkpoint()
            finally:
                w.copy_(originals[(27, 'down_proj')])
    result['E3'] = result['grids']['legacy']
    hidden = original_hidden
    del model, originals, gram, gg, reference, tc, ac
    gc.collect()


def main():
    global OUTPUT
    require(sys.flags.isolated and sys.dont_write_bytecode, 'requires -I -B')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('HF_HUB_OFFLINE') == '1',
            'offline CPU required')
    require(not any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(SCRIPT.read_text()))), 'bare assert')
    torch.set_num_threads(6); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True); torch.manual_seed(SEED)
    require(torch.get_num_interop_threads() == 1, 'interop threads')
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('B', 'I'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    OUTPUT = args.out
    STATE.update(status='INCOMPLETE', script_sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
                 test_passages=TEST, calibration_passages=CAL, alphas=ALPHAS, models={})
    checkpoint()
    with torch.inference_mode():
        run_model(args.model)
    STATE['status'] = 'COMPLETE'; checkpoint()


if __name__ == '__main__':
    main()
