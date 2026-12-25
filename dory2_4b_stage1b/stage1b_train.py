# SPDX-License-Identifier: Apache-2.0
"""Shared Stage-1B Option B+ math for the CPU oracle and single H200 worker.

Uses the measured geometry of loop depths k=1 through k=8:
  - DOES NOT penalize ||h_4 - h_3||^2 (preserves pretrained 68.7 deg k=3->4 exit rotation).
  - Adds 0-FLOP directional readout alignment: 0.02 * ||h_hat(k=1) - sg(h_hat(k=4))||_2^2.
  - Adds periodic k=5 clamped fixed-point stabilizer:
      0.05 * (||h_hat(5,clamped) - sg(h_hat(4))||_2^2
              + 0.5 * ||s_5 - sg(s_4)||_2^2 / (||s_4||_2^2 + 1e-4)
              + KL(sg(z_4) || z_5))
    so state^(4) becomes an actual contracting fixed point of F_3 for k=5..8 test-time compute.
  - Combines 4-head parallel MTP sidecar (18.28 MiB W8, target-logit KL + dense feature
    alignment + CE), k=1->4 self-distillation, 0.15 aux last_loop multi-step consistency,
    and base-anchor KL protection against WT2/C4 drift.
"""

import os

os.environ["FLA_TILELANG"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import math
import shutil
import sys
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from eagle_mtp_dory2 import MTP, check, load_w8, unpack
from nebius_dory2_traces import (
    DOMAINS,
    STAGE,
    validate,
    Tokenizer,
    ImmutableSandboxedEnvironment,
)

from stage1b_inputs import CORPORA

sys.path.insert(0, str(STAGE))
import modeling_dory2 as dory
from configuration_dory2 import Dory2Config

GUARDS = (".A_log", ".dt_bias")
BASE_COUNT = 4_116_202_816
NATIVE = 212_259_840
HEAD = 18_874_368
MTP_HEAD_WEIGHTS = (1.0, 0.75, 0.55, 0.40)


def unit_norm(x):
    xf = x.float()
    return xf / xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def configure(model):
    """Native gated rank-256 R/O adapters are inside loop_conditioning."""
    layers = model.config.recurrent_attention_layer_indices
    targets = {
        f"model.layers.{idx}.mixer.{name}_proj.weight"
        for idx in layers
        for name in "qkv"
    }
    for name, p in model.named_parameters():
        p.requires_grad_(
            name in targets
            or ".loop_conditioning." in name
            or name.startswith(
                ("model.loop_conditioner.", "model.loop_seam.", "model.state_update.")
            )
        )
    check(targets.issubset(dict(model.named_parameters())), "missing repeated QKV")


def params(model, head):
    return [
        p for module in (model, head) for p in module.parameters() if p.requires_grad
    ]


def verify_guards(model):
    guards = [p for n, p in model.named_parameters() if n.endswith(GUARDS)]
    check(
        len(guards) == 2 * model.config.layer_types.count("linear_attention")
        and all(p.dtype == torch.float32 and not p.requires_grad for p in guards)
        and torch.isfinite(torch.cat(guards)).all(),
        "GDP guard failure",
    )


def hidden(model, ids, k=4, cache=None):
    h, _ = model.model(input_ids=ids, num_loops=k, past_key_values=cache)
    if cache is not None:
        cache.tokens += ids.size(1)
    return h


def kl(teacher, student):
    # log_target avoids rounding negative tiny divergences in probability space.
    target = teacher.detach().float().log_softmax(-1)
    return F.kl_div(
        student.float().log_softmax(-1), target, log_target=True, reduction="batchmean"
    )


def _run_prelude(model, ids, cache=None):
    bb = model.model
    h = bb.embed_tokens(ids)
    for layer in bb.layers[: bb.config.n_input_layers]:
        h = layer(h, attention_mask=None, cache=cache, slot=layer.layer_idx)
    return h


def _run_r_loop(model, state, input_h, cond, loop_idx, num_loops, cache=None):
    bb = model.model
    c = bb.config
    n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
    loop_input = state + input_h
    x = loop_input if loop_idx == 0 else bb.loop_seam.entry(loop_input, input_h, cond)
    slot_offset = loop_idx * c.num_hidden_layers
    for layer in bb.layers[n_in : n_in + n_rec]:
        x = layer(
            x,
            cond=cond,
            cond_key=None,
            attention_mask=None,
            cache=cache,
            slot=layer.layer_idx + slot_offset,
            loop_idx=loop_idx,
            num_loops=num_loops,
            gauge_adapter=None,
        )
    new_state = bb.state_update(state, x, loop_input)
    return bb.loop_seam.exit(state, new_state, cond, loop_idx)


def _run_coda(model, state, cond_out, cache=None):
    bb = model.model
    c = bb.config
    h = state
    for layer in bb.layers[c.n_input_layers + c.n_recurrent_layers :]:
        h = layer(
            h,
            cond=cond_out,
            cond_key=None,
            attention_mask=None,
            cache=cache,
            slot=layer.layer_idx,
        )
    return bb.norm_f(h)


def final_pass_cache(model, per):
    last = dory.Dory2Cache("last_loop")
    last.tokens = per.tokens
    last.conv_states = per.conv_states.copy()
    last.recurrent_states = per.recurrent_states.copy()
    c = model.config
    for i, kind in enumerate(c.layer_types):
        if kind == "full_attention":
            source = (
                i + 3 * c.num_hidden_layers
                if i in c.recurrent_attention_layer_indices
                else i
            )
            last.key_cache[i] = per.key_cache[source]
            last.value_cache[i] = per.value_cache[source]
    return last


def consistency(model, window, n_cont=1):
    """Truncated BPTT at the prefill boundary. Amortizes long prefill over n_cont AR steps."""
    check(1 <= n_cont < window.size(1), "invalid continuation length")
    split = window.size(1) - n_cont
    per = dory.Dory2Cache("per_loop")
    with torch.no_grad():
        hidden(model, window[:, :split], cache=per)
        last = final_pass_cache(model, per)
        refs = []
        for j in range(n_cont):
            refs.append(model.lm_head(hidden(model, window[:, split + j : split + j + 1], cache=per)[:, 0]))
    loss_sum = None
    for j in range(n_cont):
        student = model.lm_head(hidden(model, window[:, split + j : split + j + 1], cache=last)[:, 0])
        term = kl(refs[j], student)
        loss_sum = term if loss_sum is None else (loss_sum + term)
    return loss_sum / float(n_cont)


def supervised_bundle(model, ids, start, want_k1=True, want_k5=False, max_grad_len=128):
    """Exact shared-prelude k=4 + optional k=1 + optional k=5 clamped forward pass.

    Prelude I (layers 0..13) is frozen and budget-independent, so it runs once under no_grad.
    For k=5 clamped, applies loop 3's operator F_3 a 5th time starting from sg(state_4)
    so state_4 becomes a contracting fixed point without disturbing the 68.7 deg k=3->4 exit.
    """
    offset = max(0, ids.size(1) - max_grad_len)
    cache4 = None
    cache1 = None
    if offset:
        cache4 = dory.Dory2Cache()
        with torch.no_grad():
            hidden(model, ids[:, :offset], 4, cache4)
            if want_k1:
                cache1 = dory.Dory2Cache()
                hidden(model, ids[:, :offset], 1, cache1)

    seq = ids[:, offset:-1]
    sl = start - 1 - offset
    # Prelude I is 100% frozen; copy prefix prelude slots if cache4 exists.
    with torch.no_grad():
        input_h = _run_prelude(model, seq, cache=cache4)

    bb = model.model
    conds4 = bb.loop_conditions(4)
    st = input_h
    for lp in range(4):
        st = _run_r_loop(model, st, input_h, conds4[lp], lp, 4, cache=cache4)
    state4 = st
    h4 = _run_coda(model, state4, conds4[4], cache=cache4)[0, sl:]
    state4_sup = state4[0, sl:]

    h1 = None
    if want_k1:
        conds1 = bb.loop_conditions(1)
        st1 = _run_r_loop(model, input_h, input_h, conds1[0], 0, 1, cache=cache1)
        h1 = _run_coda(model, st1, conds1[1], cache=cache1)[0, sl:]

    h5 = None
    state5_sup = None
    if want_k5:
        # Clamped k=5: iterate F_3 once on detached state_4 with loop_idx=4 (non-zero -> entry/exit active).
        # No cache needed when offset==0; when offset>0, evaluate on the active tail without stale slot mismatch.
        st5 = _run_r_loop(
            model,
            state4.detach(),
            input_h.detach(),
            conds4[3],
            4,
            5,
            cache=None,
        )
        h5 = _run_coda(model, st5, conds4[4], cache=None)[0, sl:]
        state5_sup = st5[0, sl:]

    return h4, h1, state4_sup, h5, state5_sup


def supervised(model, ids, start, k, max_grad_len=128):
    offset = max(0, ids.size(1) - max_grad_len)
    cache = None
    if offset:
        cache = dory.Dory2Cache()
        with torch.no_grad():
            hidden(model, ids[:, :offset], k, cache)
    return hidden(model, ids[:, offset:-1], k, cache)[0, start - 1 - offset :]


def mtp_objective(head, h, labels, z_target, embed_tokens, lm_head, norm_w, coupling=0.0, fake_w8=False):
    """Joint multi-head MTP loss: target-logit KL + dense feature alignment + CE."""
    c = head.count
    n = h.size(0) - c
    check(n >= 1, "insufficient tokens for MTP")
    targets_gt = labels[1:].unfold(0, c, 1)  # [n, c]
    h_tgt = h[1:].detach().unfold(0, c, 1).transpose(-1, -2)  # [n, c, d]
    z_tgt = z_target[1:].detach().unfold(0, c, 1).transpose(-1, -2)  # [n, c, V]
    proposals, feat_pred = head(
        h[:-c],
        embed_tokens(labels[:-c]),
        lm_head,
        coupling=coupling,
        norm_w=norm_w,
        return_features=True,
        fake_w8=fake_w8,
    )
    hw = MTP_HEAD_WEIGHTS[:c]
    hw_sum = sum(hw)
    loss_total = proposals.new_zeros((), dtype=torch.float32)
    for j in range(c):
        wj = hw[j] / hw_sum
        pj = proposals[:, j, :]
        zj = z_tgt[:, j, :]
        lj_kl = kl(zj, pj)
        lj_ce = F.cross_entropy(pj.float(), targets_gt[:, j])
        fj_pred = feat_pred[:, j, :].float()
        fj_tgt = h_tgt[:, j, :].float()
        lj_cos = (1.0 - F.cosine_similarity(fj_pred, fj_tgt, dim=-1)).mean()
        lj_l1 = F.smooth_l1_loss(fj_pred, fj_tgt)
        loss_total = loss_total + wj * (0.65 * lj_kl + 0.35 * lj_ce + 0.50 * lj_cos + 0.20 * lj_l1)
    return loss_total


def objective(
    model,
    head,
    ids,
    start,
    window,
    step,
    distill=True,
    run_k5=False,
    n_cont=1,
    max_grad_len=128,
):
    """One unpadded example. start is the first label, including real EOS at the end.

    Returns (total_loss, detached_parts[sft, kd, mtp, aux, l_align, l_k5]).
    """
    check(
        ids.size(0) == 1 and 1 <= start <= ids.size(1) - head.count - 1,
        "insufficient assistant labels",
    )
    h4, h1, s4_sup, h5, s5_sup = supervised_bundle(
        model, ids, start, want_k1=distill, want_k5=run_k5, max_grad_len=max_grad_len
    )
    labels = ids[0, start:]
    z4 = model.lm_head(h4)
    sft = F.cross_entropy(z4.float(), labels)

    kd = z4.new_zeros((), dtype=torch.float32)
    l_align = z4.new_zeros((), dtype=torch.float32)
    if distill:
        kd = kl(z4, model.lm_head(h1))
        # 0-FLOP directional readout alignment (both at p=1.0; respects 68.7 deg exit)
        l_align = (unit_norm(h1) - unit_norm(h4.detach())).square().sum(dim=-1).mean()

    l_k5 = z4.new_zeros((), dtype=torch.float32)
    if run_k5 and h5 is not None and s5_sup is not None:
        s4_d = s4_sup.detach().float()
        s5_f = s5_sup.float()
        state_rel = (
            (s5_f - s4_d).square().sum(dim=-1)
            / s4_d.square().sum(dim=-1).clamp_min(1e-4)
        ).mean()
        h5_dir = (unit_norm(h5) - unit_norm(h4.detach())).square().sum(dim=-1).mean()
        k5_kl = kl(z4, model.lm_head(h5))
        l_k5 = h5_dir + 0.5 * state_rel + k5_kl

    mtp = mtp_objective(
        head,
        h4,
        labels,
        z4,
        model.model.embed_tokens,
        model.lm_head,
        model.model.norm_f.weight,
        coupling=0.0 if step == 0 else 0.025,
    )
    aux = consistency(model, window, n_cont=n_cont) if window is not None else z4.new_zeros((), dtype=torch.float32)

    if distill:
        total = 0.45 * sft + 0.20 * kd + 0.35 * mtp + 0.15 * aux + 0.02 * l_align + 0.05 * l_k5
    else:
        total = 0.45 * sft + 0.40 * mtp + 0.15 * aux + 0.05 * l_k5
    parts = torch.stack([sft.float(), kd.float(), mtp.float(), aux.float(), l_align.float(), l_k5.float()]).detach()
    return total, parts


class MasterAdam:
    """Preserve small updates even when model storage is BF16."""

    def __init__(self, model, head, lr=8e-6, head_lr=1e-3):
        self.live = params(model, head)
        self.master = [
            torch.nn.Parameter(p.detach().float().clone()) for p in self.live
        ]
        n = sum(p.requires_grad for p in model.parameters())
        self.opt = torch.optim.Adam(
            [
                dict(params=self.master[:n], lr=lr),
                dict(params=self.master[n:], lr=head_lr),
            ],
            betas=(0.9, 0.95),
            foreach=False,
        )

    def set_lrs(self, lr, head_lr):
        self.opt.param_groups[0]["lr"] = float(lr)
        self.opt.param_groups[1]["lr"] = float(head_lr)

    def step(self, loss, require_all_grads=True):
        check(torch.isfinite(loss), "nonfinite loss")
        loss.backward()
        for w, p in zip(self.master, self.live, strict=True):
            if p.grad is None:
                if require_all_grads:
                    raise ValueError("missing gradient")
                w.grad = None
            else:
                w.grad = p.grad.float()
        norm = torch.nn.utils.clip_grad_norm_(
            [w for w in self.master if w.grad is not None], 1.0, error_if_nonfinite=True
        )
        self.opt.step()
        with torch.no_grad():
            for w, p in zip(self.master, self.live, strict=True):
                if p.grad is not None:
                    p.copy_(w)
                    p.grad = None
        self.opt.zero_grad(set_to_none=True)
        return float(norm)


def checkpoint(model, head, out):
    out.mkdir(parents=True, exist_ok=True)
    changed = {
        n: p.detach().cpu().contiguous()
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    save_file(
        changed,
        str(out / "adapter.safetensors"),
        metadata={"operation": "replace-by-name"},
    )
    save_file(
        {n: w.cpu().contiguous() for n, w in head.state_dict().items()},
        str(out / "draft.safetensors"),
    )
    head.export(out / "mtp-w8.safetensors")


def restore(model, head, out):
    changed = load_file(str(out / "adapter.safetensors"))
    check(
        set(changed) == {n for n, p in model.named_parameters() if p.requires_grad},
        "adapter coverage",
    )
    model.load_state_dict(changed, strict=False)
    head.load_state_dict(load_file(str(out / "draft.safetensors")))
    verify_guards(model)


def merged(model, out, base=None):
    out.mkdir(parents=True, exist_ok=True)
    model.config.auto_map = {
        "AutoConfig": "configuration_dory2.Dory2Config",
        "AutoModelForCausalLM": "modeling_dory2.Dory2ForCausalLM",
    }
    model.config.dtype = model.lm_head.weight.dtype
    model.config.save_pretrained(out)
    for name in ("configuration_dory2.py", "modeling_dory2.py", "chat_template.jinja"):
        shutil.copyfile(STAGE / name, out / name)
    port = out / "modeling_dory2.py"
    source = port.read_text()
    marker = "class Dory2PreTrainedModel(PreTrainedModel):"
    check(source.count(marker) == 1, "unexpected Stage-1A port")
    port.write_text(
        source.replace(
            marker,
            marker
            + '\n    # Preserve recurrent stability tensors on checkpoint load.\n    _keep_in_fp32_modules_strict = ["A_log", "dt_bias"]',
        )
    )
    if base:
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "generation_config.json",
        ):
            shutil.copyfile(base / name, out / name)
        cfg = out / "tokenizer_config.json"
        raw = json.loads(cfg.read_text())
        raw["chat_template"] = (out / "chat_template.jinja").read_text()
        cfg.write_text(json.dumps(raw))
    save_file(
        {n: w.contiguous().cpu() for n, w in model.state_dict().items()},
        str(out / "model.safetensors"),
        metadata={"format": "pt"},
    )


def fla_gdp(
    kernel,
    query,
    key,
    value,
    log_decay,
    beta,
    initial_state=None,
    output_final_state=False,
    use_triton=True,
    repeat_qk=False,
):
    """Virtual time axis. Decay once at substep 0, read once at substep m-1.

    Supports both native grouped-key FLA kernels and explicit repeat_interleave if H_v != H_k.
    """
    b, t, m, hk, dk = key.shape
    hv = value.shape[3]
    q = query.new_zeros(b, t, m, hk, dk)
    q[:, :, m - 1] = query
    k_in = key
    if repeat_qk and hv != hk:
        g = hv // hk
        q = q.repeat_interleave(g, dim=3)
        k_in = k_in.repeat_interleave(g, dim=3)
    decay = log_decay.new_zeros(b, t, m, log_decay.size(-1))
    decay[:, :, 0] = log_decay
    out, final = kernel(
        q.flatten(1, 2).contiguous(),
        k_in.flatten(1, 2).contiguous(),
        value.flatten(1, 2).contiguous(),
        decay.flatten(1, 2).contiguous(),
        beta.flatten(1, 2).contiguous(),
        scale=dk**-0.5,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
    )
    return out[:, m - 1 :: m].to(value.dtype).contiguous(), final


def install_backend():
    from importlib.metadata import version
    from functools import partial
    from packaging.version import Version

    check(
        Version(version("triton")) >= Version("3.7.1")
        and Version(version("fla-core")) >= Version("0.5.2")
        and os.environ["FLA_TILELANG"] == "0",
        "unsafe GDP backend",
    )
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    # Thoroughly probe forward + backward + initial_state + T=1 & T=8 parity vs exact ref!
    chosen_repeat = None
    if torch.cuda.is_available():
        for rqk in (False, True):
            try:
                for t_test in (1, 8):
                    q_t = torch.randn(1, t_test, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                    k_t = torch.randn(1, t_test, 3, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                    v_t = torch.randn(1, t_test, 3, 96, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                    g_t = (-torch.rand(1, t_test, 96, device="cuda", dtype=torch.float32) * 0.2).requires_grad_(True)
                    b_t = (torch.rand(1, t_test, 3, 96, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
                    s0 = torch.randn(1, 96, 64, 32, device="cuda", dtype=torch.float32) * 0.05
                    out_f, fin_f = fla_gdp(
                        chunk_gated_delta_rule, q_t, k_t, v_t, g_t, b_t,
                        initial_state=s0, output_final_state=True, repeat_qk=rqk,
                    )
                    (out_f.float().square().mean() + fin_f.float().square().mean()).backward()
                    with torch.no_grad():
                        out_r, fin_r = dory.gdp_recurrence_ref(
                            q_t.detach(), k_t.detach(), v_t.detach(), g_t.detach(), b_t.detach(),
                            initial_state=s0, output_final_state=True,
                        )
                        err_o = float((out_f.detach().float() - out_r.float()).abs().max().item())
                        err_s = float((fin_f.detach().float() - fin_r.float()).abs().max().item())
                        check(err_o < 0.05 and err_s < 0.05, f"fla parity err_o={err_o} err_s={err_s}")
                chosen_repeat = rqk
                break
            except Exception:
                continue
        check(chosen_repeat is not None, "Neither repeat_qk=False nor repeat_qk=True passed FLA fwd+bwd parity")
    else:
        chosen_repeat = False
    dory.gdp_recurrence = partial(fla_gdp, chunk_gated_delta_rule, repeat_qk=chosen_repeat)
    return chosen_repeat


def gate(before, after):
    check(
        all(math.isfinite(x) for row in (before, after) for x in row.values()),
        "nonfinite metrics",
    )
    return {
        **{name: after[name] <= before[name] * 1.01 for name in ("wt2", "c4")},
        "agreement": after["agreement"] >= 0.93,
        "emitted": after["emitted"] >= 3.3,
        "flip": before["flip"] > 0
        and after["flip"] <= min(before["flip"] * 0.6, 0.1172 * 0.6),
    }


def emitted(choices, verified, eos=()):
    # First mismatch terminates each proposal chain. One correction/bonus per cycle.
    accept = choices == verified
    for stop in eos:
        accept = accept & (verified != stop)
    return 1 + accept.int().cumprod(-1).sum(-1)


@torch.no_grad()
def evaluate_clamped_k(model, x, k_max=8):
    """Evaluate clamped_k4 PPL at k=4,5,6,7,8 on a 1D token stream x: [1, T]."""
    bb = model.model
    inp = x[:, :-1]
    tgt = x[:, 1:]
    ih = _run_prelude(model, inp)
    conds4 = bb.loop_conditions(4)
    st = ih
    ppls = {}
    for lp in range(k_max):
        c_lp = conds4[min(lp, 3)]
        st = _run_r_loop(model, st, ih, c_lp, lp, k_max, cache=None)
        if lp + 1 in (4, 5, 6, 8):
            h = _run_coda(model, st, conds4[4], cache=None)
            z = model.lm_head(h).float()
            ppls[f"k{lp + 1}_clamped_wt2"] = math.exp(float(F.cross_entropy(z[0], tgt[0])))
    return ppls


@torch.no_grad()
def evaluate(
    model, head, streams, limit, ctx=8192, steps=64, chunk=256, length=512, trials=16
):
    metrics = {}
    matches = []
    contexts = []
    for name, x in zip(("wt2", "c4"), streams, strict=True):
        x = x.unsqueeze(0)
        limit()
        h = hidden(model, x[:, :length])
        z = model.lm_head(h).float()
        metrics[name] = math.exp(float(F.cross_entropy(z[0], x[0, 1 : length + 1])))
        z1 = model.lm_head(hidden(model, x[:, :length], 1))
        matches.append(z.argmax(-1) == z1.argmax(-1))
        contexts.append(x[:, :length].reshape(trials, -1))
    metrics["agreement"] = float(torch.cat(matches).float().mean())
    metrics.update(evaluate_clamped_k(model, streams[0:1, : min(length, 256)], k_max=8))
    if head is not None:
        prefix = torch.cat(contexts)
        cache = dory.Dory2Cache()
        h = hidden(model, prefix, cache=cache)[:, -1]
        token = model.lm_head(h).argmax(-1)
        all_choices = head(
            h,
            model.model.embed_tokens(token),
            model.lm_head,
            norm_w=model.model.norm_f.weight,
        ).argmax(-1)
        # Verify all 4 proposals (inputs = [token, c0, c1, c2]) -> verified = [v0, v1, v2, v3]
        inputs4 = torch.cat((token[:, None], all_choices[:, :3]), 1)
        verified4 = model.lm_head(hidden(model, inputs4, cache=cache)).argmax(-1)
        metrics["emitted"] = float(
            emitted(all_choices[:, :3], verified4[:, :3], (2, 11)).float().mean()
        )
        metrics["emitted_L4"] = float(
            emitted(all_choices[:, :4], verified4[:, :4], (2, 11)).float().mean()
        )
        acc = (all_choices[:, :4] == verified4[:, :4]).float().mean(0)
        for j in range(4):
            metrics[f"mtp_p{j + 1}"] = float(acc[j].item())
    guesses = []
    for mode in ("per_loop", "last_loop"):
        cache = dory.Dory2Cache(mode)
        for offset in range(0, ctx, chunk):
            limit()
            h = hidden(
                model, streams[:, offset : min(ctx, offset + chunk)], cache=cache
            )
        seq = [model.lm_head(h[:, -1]).argmax(-1)]
        for i in range(ctx, ctx + steps - 1):
            limit()
            h = hidden(model, streams[:, i : i + 1], cache=cache)
            seq.append(model.lm_head(h[:, -1]).argmax(-1))
        guesses.append(torch.stack(seq))
    metrics["flip"] = float((guesses[0] != guesses[1]).float().mean())
    return metrics


def read_data(path, base):
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    template = ImmutableSandboxedEnvironment().from_string(
        (STAGE / "chat_template.jinja").read_text()
    )
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        validate(row, tok, template)
    check(
        rows
        and len(rows) % 5 == 0
        and all(r["domain"] == DOMAINS[i % 5] for i, r in enumerate(rows)),
        "missing domain or unbalanced file",
    )
    texts = json.loads(CORPORA.read_text())
    streams = [
        tok.encode(texts[name + "_eval_text"]).ids[:8256] for name in ("wt2", "c4")
    ]
    check(all(len(x) == 8256 for x in streams), "incomplete evaluation streams")
    return rows, streams


def example(row, device, max_grad_len=128):
    return torch.tensor([row["ids"]], device=device), max(
        row["start"], len(row["ids"]) - (max_grad_len - 1)
    )


def load_base(base):
    cfg = Dory2Config.from_pretrained(base, local_files_only=True)
    check(cfg.recurrent_attention_layer_indices == [19, 26, 33], "wrong model")
    with torch.device("meta"):
        model = dory.Dory2ForCausalLM(cfg)
    index = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    check(
        len(index) == 774 and set(index) == set(model.state_dict()),
        "wrong Dory tensor layout",
    )
    for shard in sorted(set(index.values())):
        data = load_file(str(base / shard))
        check(
            all(
                w.dtype == torch.bfloat16 and index[n] == shard for n, w in data.items()
            ),
            "wrong shard",
        )
        model.load_state_dict(
            {
                n: w.to(
                    device="cuda",
                    dtype=torch.float32 if n.endswith(GUARDS) else torch.bfloat16,
                )
                for n, w in data.items()
            },
            strict=False,
            assign=True,
        )
    configure(model)
    check(
        sum(p.numel() for p in model.parameters()) == BASE_COUNT
        and sum(p.numel() for p in params(model, torch.nn.Identity())) == NATIVE
        and all(p.is_cuda for p in model.parameters()),
        "base count or materialization",
    )
    verify_guards(model)
    return model


def measured_objective(model, head, ids, start, window, i, run_k5=False, n_cont=1):
    exclude = {
        p.untyped_storage().data_ptr()
        for module in (model, head)
        for p in module.parameters()
    }
    saved = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in exclude:
            saved[storage.data_ptr()] = storage.nbytes()
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        loss, parts = objective(
            model, head, ids, start, window, i, run_k5=run_k5, n_cont=n_cont
        )
    return loss, parts, sum(saved.values())
