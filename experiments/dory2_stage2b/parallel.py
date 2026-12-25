"""One four-loop graph per verification cycle, with physical prefix history."""
import time
from unittest.mock import patch
import torch
from policy import accept, pointer


class ExactAux:
    """Preserve single-row reduction order for the auxiliary BF16 transforms.

    Shape-dependent GEMM kernels round the K=3072 products differently at
    M>1. Capture independent rows only for those auxiliary products, inside
    the single graph. Packed projections and the target stay batched.
    """
    def __getattr__(self, key):
        return getattr(torch, key)

    @staticmethod
    def mm(x, w, *, out):
        if x.shape[0] == 1 or x.shape[1] != 3072:
            return torch.mm(x, w, out=out)
        for i in range(x.shape[0]):
            torch.mm(x[i:i+1], w, out=out[i:i+1])
        return out


def commit_prefix(state, count, width):
    """Retain one input per emitted token and leave the last token pending."""
    if not 1 <= count <= width:
        raise ValueError('invalid committed prefix length')
    if count < width:
        state.rollback_to_step(count - 1, state.past_len + count)
    else:
        state.past_len += width


class Runner:
    """Drive one compatible engine instance with committed per-loop KV writes."""

    def __init__(self, engine, engine_module):
        self.engine = e = engine
        self.sc = sc = e.scratch
        self.st = s = engine_module.StaticDory2State(e.config, 256, 4, 'per_loop', e.device,
                                       rollback_steps=4, alloc_pre_snap=True)
        sc.sparse_idx = sc.sparse_idx.repeat(8)
        sc.d_nnz = sc.d_nnz.repeat(8)
        with patch.object(engine_module, 'torch', ExactAux()):
            self.graphs = {m:e.capture_decode_graph('verify',m,s,4,save_hist=m>1) for m in (1,3,4,5)}
        self.probe = e.capture_decode_graph('draft',1,s,2)

    def start(self, ids):
        self.st.reset()
        self.st.k_cache.zero_()
        self.st.v_cache.zero_()
        x = torch.tensor(ids, device=self.engine.device)
        return self.engine.prefill(x, self.st, 4)[0].argmax().item()

    def native(self, token):
        s = self.st
        s.save_pre_verify()
        self.sc.tok_in[0] = token
        self.probe.replay()
        guess = self.sc.logits[0].argmax().item()
        s.restore_pre_verify(s.past_len)
        return guess

    def target(self, ids):
        m = len(ids)
        self.sc.tok_in[:m].copy_(torch.tensor(ids, dtype=torch.long))
        self.graphs[m].replay()
        # torch.argmax resolves tied maxima to the lowest token ID.
        return self.sc.logits[:m].argmax(-1).tolist()

    def commit(self, n, m):
        commit_prefix(self.st, n, m)

    def check(self, ids):
        def difference(a, b):
            # Count in bounded pieces, including sign bits on floating zeros.
            if a.ndim==1:
                a,b = a[None],b[None]
            return sum(torch.count_nonzero(x.contiguous().view(torch.uint8) != y.contiguous().view(torch.uint8)).item()
                       for x,y in zip(a.split(4,0),b.split(4,0),strict=True))
        results = {}
        s = self.st
        for m in (3,4,5):
            inputs = [self.start(ids[:32]), *ids[32:32+m-1]]
            self.target(inputs)
            logits = self.sc.logits[:m].clone()
            # Compare every history slot as well as the final state. The
            # serial graph does not write either history array.
            final = [v.clone() for v in (s.gdp_states, s.conv_states)]
            kv = [v[:,:32+m].clone() for v in (s.k_cache,s.v_cache)]
            self.start(ids[:32])
            rows = []
            for i, token in enumerate(inputs):
                self.target([token])
                self.commit(1,1)
                g,c = final if i==m-1 else (s.gdp_hist[:,i],s.conv_hist[:,i])
                pairs = [(self.sc.logits[0], logits[i]), (s.gdp_states,g), (s.conv_states,c)]
                pairs += [(v[:,:33+i],ref[:,:33+i]) for v,ref in zip((s.k_cache,s.v_cache),kv)]
                rows.append({k:difference(a,b)
                             for k,(a,b) in zip(('logits','gdp','conv','k','v'),pairs)})
            results[m] = rows
            del final, kv, pairs, g, c
        print('prefix byte differences', results, flush=True)
        return results

    def generate(self, prompt, arm, k):
        if (arm, k) not in {('control', 0), ('A1', 2), ('A1', 3), ('A1', 4),
                            ('A2', 2), ('A2', 3), ('A2', 4)}:
            raise ValueError('unsupported verification arm or width')
        if not prompt or len(prompt) + 47 > 256:
            raise ValueError('prompt and generated inputs must fit the 256-token cache')
        tokens = [self.start(prompt)]
        native = hits = 0
        cycles = []
        t = time.perf_counter()
        while len(tokens)<48:
            context = prompt+tokens
            draft, hit = pointer(context,k) if k else ([],False)
            if arm=='A2' and not hit:
                first = self.native(tokens[-1])
                draft = [first]+pointer(context+[first],k-1)[0]
                native += 1
            predictions = self.target([tokens[-1],*draft])
            out, n = accept(draft,predictions,48-len(tokens))
            self.commit(len(out),k+1)
            hits += n
            tokens.extend(out)
            cycles.append([draft,predictions])
        torch.cuda.synchronize()
        seconds = time.perf_counter()-t
        if self.st.d_past_len.item()!=len(prompt)+47 or self.st.past_len!=len(prompt)+47:
            raise RuntimeError('cursor drift')
        return dict(tokens=tokens, seconds=seconds, tok_s=47/seconds, accepted=hits,
                    cycles=len(cycles), native=native, trace=cycles)
