# SPDX-License-Identifier: Apache-2.0
"""Parallel 4-head MTP sidecar on h_O (18.28 MiB W8) with cumulative residual chain,
frozen norm_f scaling, CUDA-graph CrystalDraft, exact CrystalGreedy, and exact CrystalSampled.
The verifier owns both embedding, norm_f.weight, and vocabulary matrices (0 extra bytes).
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from safetensors.torch import load_file, save_file


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rms(x):
    f = x.float()
    return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-5)).to(x.dtype)


def features(h, e):
    return torch.cat((rms(h), rms(e)), dim=-1)


def _ste_w8_g128(weight):
    """Straight-through fake symmetric W8_g128 quantization matching export()."""
    w = weight.float().reshape(weight.size(0), -1, 128)
    scale = (w.abs().amax(-1, keepdim=True) / 127.0).clamp_min(2**-24).half().float()
    q = (w / scale).round().clamp(-127, 127)
    w_hat = (q * scale).view_as(weight).to(weight.dtype)
    return weight + (w_hat - weight).detach()


class MTP(nn.Module):
    """At t use post-norm_f h_O and known x[t+1]. Row j predicts x[t+2+j].

    Uses an exact 18.28 MiB W8_g128 5-matrix budget (down + 4 up heads):
      - down(cat(rms(h), rms(e))) -> relu^2 -> 4 x 512 slices
      - detached cumulative residual chain z_0 = rms(h) + up_0(u_0), z_j = sg(z_{j-1}) + up_j(u_j)
      - shared frozen norm_f.weight scaling (0 extra bytes, exact Dory logit scale)
      - single parallel M=4 lm_head sweep
    """

    def __init__(self, d=3072, width=512, count=4):
        super().__init__()
        check(count in (3, 4), "expected MTP-3 or MTP-4")
        self.d, self.width, self.count = d, width, count
        self.down = nn.Linear(2 * d, count * width, bias=False)
        self.up = nn.ModuleList(nn.Linear(width, d, bias=False) for _ in range(count))

    def forward(
        self,
        h,
        embedded_next,
        lm_head,
        coupling=0.0,
        norm_w=None,
        return_features=False,
        fake_w8=False,
    ):
        check(0 <= coupling <= 1, "invalid gradient coupling")
        anchor = h.detach()
        if coupling:
            anchor = anchor + coupling * (h - anchor)
        r_h = rms(anchor)
        r_e = rms(embedded_next.detach())
        feat_in = torch.cat((r_h, r_e), dim=-1)
        w_down = _ste_w8_g128(self.down.weight) if fake_w8 else self.down.weight
        u = F.linear(feat_in, w_down).relu().square()
        zs = []
        cur = r_h
        for idx, (layer, part) in enumerate(
            zip(self.up, u.split(self.width, -1), strict=True)
        ):
            w_up = _ste_w8_g128(layer.weight) if fake_w8 else layer.weight
            delta = F.linear(part, w_up)
            # Keep coupling gradient into r_h at head 0; detach chain for heads 1..count-1
            # so deeper heads never degrade head-0 p1 accuracy.
            base = cur if idx == 0 else cur.detach()
            cur = base + delta
            zs.append(cur)
        z = torch.stack(zs, -2)
        feat = rms(z)
        if norm_w is not None:
            feat = (feat.float() * norm_w.detach().float()).to(feat.dtype)
        logits = lm_head(feat)
        if return_features:
            return logits, feat
        return logits

    @torch.no_grad()
    def export(self, path):
        out = {}
        for key, w in self.state_dict().items():
            check(w.size(1) % 128 == 0, "g128 requires aligned inputs")
            rows = w.float().reshape(w.size(0), -1, 128)
            scale = (rows.abs().amax(-1) / 127).clamp_min(2**-24).half()
            check(torch.isfinite(scale).all(), "nonfinite scale")
            prefix = key.removesuffix("weight")
            out[prefix + "scales"] = scale.contiguous().cpu()
            out[prefix + "q_weight"] = (
                (rows / scale.unsqueeze(-1))
                .round()
                .clamp(-127, 127)
                .to(torch.int8)
                .view_as(w)
                .cpu()
            )
        save_file(
            out,
            str(path),
            metadata={
                "format": "dory2-mtp-w8-g128-v2",
                "chain": "cumres",
                "norm_f_scale": "true",
            },
        )
        check(Path(path).stat().st_size <= 40 * 2**20, "sidecar over budget")


def load_w8(path, d=3072, width=512, count=4, device="cpu"):
    data = load_file(str(path), device=str(device))
    result = {}
    shapes = {
        "down": (count * width, 2 * d),
        **{f"up.{i}": (d, width) for i in range(count)},
    }
    for key, (n, k) in shapes.items():
        q, s = (data.pop(key + "." + suffix) for suffix in ("q_weight", "scales"))
        check(
            k % 128 == 0 and q.shape == (n, k) and q.dtype == torch.int8,
            "invalid W8 matrix",
        )
        check(
            s.shape == (n, k // 128)
            and s.dtype == torch.float16
            and (torch.isfinite(s) & (s > 0)).all(),
            "invalid g128 scale",
        )
        result[key] = q.contiguous(), s.contiguous()
    check(not data, "unexpected sidecar tensors")
    return result


def unpack(weights):
    return {
        key + ".weight": (q.view(*s.shape, 128).float() * s.unsqueeze(-1)).view_as(q)
        for key, (q, s) in weights.items()
    }


def exact_rejection_step(p_target, q_draft, proposals, uniforms, bonus_uniform=None):
    """Exact lossless speculative rejection sampling (Leviathan/Chen).

    Args:
      p_target: [L+1, V] target probability rows (rows 0..L-1 verify proposals, row L is bonus)
      q_draft:  [L, V] draft probability rows corresponding to proposals[0..L-1]
      proposals: list[int] of length L
      uniforms: list[float] of length L in [0, 1)
      bonus_uniform: optional float in [0, 1) for sampling from residual or bonus row

    Returns:
      (accepted_tokens, n_accepted_proposals, reject_idx_or_none)
    """
    L = len(proposals)
    check(
        p_target.shape[0] == L + 1
        and q_draft.shape[0] == L
        and len(uniforms) == L,
        "rejection step shape mismatch",
    )
    out = []
    for j in range(L):
        tok = int(proposals[j])
        pj = float(p_target[j, tok].item())
        qj = float(q_draft[j, tok].item())
        alpha = 1.0 if qj <= 0.0 else min(1.0, pj / qj)
        if uniforms[j] < alpha:
            out.append(tok)
        else:
            resid = (p_target[j] - q_draft[j]).clamp_min(0.0)
            z = float(resid.sum().item())
            probs = (resid / z) if z > 1e-12 else p_target[j]
            if bonus_uniform is None:
                repl = int(torch.multinomial(probs, 1).item())
            else:
                cdf = probs.cumsum(-1)
                repl = int(torch.searchsorted(cdf, float(bonus_uniform)).clamp_max(probs.numel() - 1).item())
            out.append(repl)
            return out, j, j
    probs = p_target[L]
    if bonus_uniform is None:
        bonus = int(torch.multinomial(probs, 1).item())
    else:
        cdf = probs.cumsum(-1)
        bonus = int(torch.searchsorted(cdf, float(bonus_uniform)).clamp_max(probs.numel() - 1).item())
    out.append(bonus)
    return out, L, None


class CrystalDraft:
    """Graph body for Dory2CrystalSpecEngine. Capture separately before prefill.

    After the initial singleton or verify, call stage(accepted) before reusing
    scratch. For an exact singleton tie replay stage its last valid row instead.
    The verifier consumes inputs[:L+1]. Keep its own rollback and tie checks.
    """

    def __init__(self, engine, path, width=512, count=4, use_norm_f=True):
        self.engine = engine
        d = engine.config.hidden_size
        self.weights = load_w8(path, d, width, count, engine.device)
        self.count = count
        self.use_norm_f = bool(use_norm_f)
        sc = engine.scratch
        self.h = torch.zeros_like(sc.h[:1])
        self.token = torch.zeros_like(sc.tok_out[:1])
        self.emb = torch.empty_like(self.h)
        self.h_rms = torch.empty_like(self.h)
        self.feat_in = self.h.new_empty(1, 2 * d)
        self.mid = self.h.new_empty(1, count * width)
        self.out = self.h.new_empty(count, d)
        self.normed = self.h.new_empty(count, d)
        self.inputs = self.token.new_empty(count + 1)
        self.margin = torch.empty_like(sc.margin_out[:count])
        self.logits = torch.empty_like(sc.logits[:count])

    def stage(self, row):
        sc = self.engine.scratch
        self.h.copy_(sc.h[row : row + 1])
        self.token.copy_(sc.tok_out[row : row + 1])

    def stage_token(self, row, token_id):
        sc = self.engine.scratch
        self.h.copy_(sc.h[row : row + 1])
        self.token.fill_(int(token_id))

    def body(self):
        e = self.engine
        ws = e.scratch.ws
        d = self.h.size(-1)
        self.inputs[:1].copy_(self.token)
        e.be.w8_embedding(self.token, e.embed_qw, e.embed_sc, self.emb)
        self.h_rms.copy_(rms(self.h))
        self.feat_in[:, :d].copy_(self.h_rms)
        self.feat_in[:, d:].copy_(rms(self.emb))
        e.be.w8_linear(
            self.feat_in, *self.weights["down"], self.mid, workspace=ws
        )
        self.mid.relu_().square_()
        for i, x in enumerate(self.mid.chunk(self.count, -1)):
            e.be.w8_linear(
                x, *self.weights[f"up.{i}"], self.out[i : i + 1], workspace=ws
            )
        # Cumulative residual chain starting from rms(h)
        self.out[0:1].add_(self.h_rms)
        for i in range(1, self.count):
            self.out[i : i + 1].add_(self.out[i - 1 : i])
        norm_w = getattr(e, "norm_f_w", None)
        if self.use_norm_f and norm_w is not None and hasattr(e.be, "rmsnorm_adaln"):
            e.be.rmsnorm_adaln(self.out, norm_w, self.normed, getattr(e, "eps", 1e-5))
        else:
            self.normed.copy_(rms(self.out))
            if self.use_norm_f and norm_w is not None:
                self.normed.mul_(norm_w)
        e._run_linear(self.normed, e.lm_head, self.logits, ws)
        e.be.argmax_margin(self.logits, self.inputs[1:], self.margin)

    def capture(self):
        return self.engine._capture_graph_safe(("mtp", self), [], self.body, self.count)


class CrystalGreedy:
    """Per-loop exact k=4 greedy target with CUDA-graphed MTP-4 parallel drafting.

    Construct once with an empty state before prompt prefill.
    Run engine.prefill on the prompt for the first token. Call start(first) for
    the second token, then cycle(remaining) until EOS or the token budget.
    """

    def __init__(self, draft, state, length=3, tie_margin=0.28):
        check(length in (3, 4) and length <= draft.count, "unsupported proposal length")
        check(
            state.kv_cache_mode == "per_loop"
            and state.num_loops == 4
            and state.include_prelude
            and state.rollback_steps >= length
            and state.pre_gdp_snap is not None
            and state.past_len == 0,
            "need empty per-loop k4 state with history and snapshots",
        )
        self.draft, self.state, self.m = draft, state, length + 1
        self.tie_margin = float(tie_margin)
        self.sc = draft.engine.scratch
        self.single = draft.engine.capture_decode_graph("mtp-single", 1, state, 4)
        self.verify = draft.engine.capture_decode_graph(
            "mtp-verify", self.m, state, 4, save_hist=True
        )
        self.propose = draft.capture()
        self.ready = False

    def start(self, first):
        check(self.state.past_len < self.state.max_seq, "context full")
        self.sc.tok_in[0] = first
        self.single.replay()
        self.state.past_len += 1
        self.draft.stage(0)
        self.ready = True
        return int(self.draft.token.item())

    def cycle(self, remaining, eos=(2, 11)):
        check(
            self.ready and remaining > 0,
            "need initial singleton or positive remaining count",
        )
        sc, st, d, m = self.sc, self.state, self.draft, self.m
        old = st.past_len
        if remaining < m or old + m > st.max_seq:
            return [self.start(d.token[0])]
        st.save_pre_verify()
        self.propose.replay()
        sc.tok_in[:m].copy_(d.inputs[:m])
        self.verify.replay()
        st.past_len += m
        proposals = d.inputs[1:m].tolist()
        targets = sc.tok_out[:m].tolist()
        margins = sc.margin_out[:m].tolist()
        for j, tok in enumerate(targets):
            if not margins[j] >= self.tie_margin:
                # Replay from the pre-cycle state to avoid mixing M=1 and M>1 histories.
                st.restore_pre_verify(old)
                result = []
                for i in range(m):
                    tok = self.start(d.token[0])
                    result.append(tok)
                    if tok in eos or i == m - 1 or tok != proposals[i]:
                        break
                return result
            if tok in eos or j == m - 1 or tok != proposals[j]:
                if j < m - 1:
                    st.rollback_to_step(j, old + j + 1)
                d.stage(j)
                return targets[: j + 1]
        raise RuntimeError("missing verifier bonus")


class CrystalSampled:
    """Exact lossless rejection sampling for per-loop k=4 target + MTP-4 draft."""

    def __init__(self, draft, state, length=3, temperature=0.7, top_p=0.95):
        check(length in (3, 4) and length <= draft.count, "unsupported proposal length")
        check(temperature > 0.0 and 0.0 < top_p <= 1.0, "invalid sampling params")
        check(
            state.kv_cache_mode == "per_loop"
            and state.num_loops == 4
            and state.include_prelude
            and state.rollback_steps >= length
            and state.pre_gdp_snap is not None
            and state.past_len == 0,
            "need empty per-loop k4 state with history and snapshots",
        )
        self.draft, self.state, self.m = draft, state, length + 1
        self.length = length
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.sc = draft.engine.scratch
        self.single = draft.engine.capture_decode_graph("mtp-samp-single", 1, state, 4)
        self.verify = draft.engine.capture_decode_graph(
            "mtp-samp-verify", self.m, state, 4, save_hist=True
        )
        self.propose = draft.capture()
        self.ready = False

    def _probs(self, logits):
        scaled = logits.float() / self.temperature
        probs = F.softmax(scaled, dim=-1)
        if self.top_p < 1.0:
            sorted_p, sorted_i = torch.sort(probs, descending=True, dim=-1)
            cum = sorted_p.cumsum(dim=-1)
            mask = (cum - sorted_p) > self.top_p
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            probs = torch.zeros_like(probs).scatter(-1, sorted_i, sorted_p)
        return probs

    def start(self, first, gen):
        check(self.state.past_len < self.state.max_seq, "context full")
        self.sc.tok_in[0] = int(first)
        self.single.replay()
        self.state.past_len += 1
        p = self._probs(self.sc.logits[0:1])[0]
        tok = int(torch.multinomial(p, 1, generator=gen).item())
        self.draft.stage_token(0, tok)
        self.ready = True
        return tok

    def cycle(self, remaining, gen, eos=(2, 11)):
        check(self.ready and remaining > 0, "need initial singleton or positive remaining")
        sc, st, d, m, L = self.sc, self.state, self.draft, self.m, self.length
        old = st.past_len
        if remaining < m or old + m > st.max_seq:
            return [self.start(int(d.token[0].item()), gen)]
        st.save_pre_verify()
        self.propose.replay()
        q = self._probs(d.logits[:L])
        prop_t = torch.multinomial(q, 1, generator=gen).squeeze(-1)
        sc.tok_in[0] = d.token[0]
        sc.tok_in[1:m].copy_(prop_t)
        self.verify.replay()
        st.past_len += m
        p = self._probs(sc.logits[:m])
        u = torch.rand((L + 1,), generator=gen, device=p.device).tolist()
        emitted, n_acc, _ = exact_rejection_step(p, q, prop_t.tolist(), u[:L], u[L])
        # Truncate at EOS if reached
        out = []
        for idx, tok in enumerate(emitted):
            out.append(tok)
            if tok in eos:
                break
        last_step = len(out) - 1
        if last_step < m - 1:
            st.rollback_to_step(last_step, old + last_step + 1)
        d.stage_token(last_step, out[-1])
        return out
