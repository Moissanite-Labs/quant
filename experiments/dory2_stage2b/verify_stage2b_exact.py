"""Run the synthetic CPU checks and replay the recorded proposal traces."""
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(HERE))
import torch
from policy import pointer, accept
from codec import Packed, dynamic
from parallel import commit_prefix
from wy_gdp_lowering import sequential, triangle, wy


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def check_wy(dtype,tol):
    def sample(*dims):
        return torch.randn(96,*dims,dtype=dtype)
    ref = got = sample(64,32)
    worst = 0.
    for i in range(64):
        k = torch.randn(8,64,3,dtype=dtype).repeat_interleave(12,0)
        if i % 4 == 0:
            k[...,2] = -k[...,0]
        k *= torch.rsqrt(k.square().sum(-2,keepdim=True)+1e-6)
        v = sample(32,3)
        beta = sample(3).sigmoid()
        decay = (-sample(1).squeeze(-1).exp()*torch.nn.functional.softplus(sample(1).squeeze(-1))).exp()
        diag = torch.diag_embed(beta)
        check = (torch.eye(3,dtype=dtype)+diag@torch.tril(k.mT@k,-1))@triangle(k,beta)
        require((check-diag).abs().max() < tol,'triangular solve')
        ref = sequential(ref,k,v,beta,decay)
        got = wy(got,k,v,beta,decay)
        q = torch.nn.functional.normalize(sample(1,64),dim=-1)/8
        err = max((ref-got).abs().max().item(),(q@ref-q@got).abs().max().item())
        require(math.isfinite(err) and err <= tol,'GDP prefix')
        worst = max(worst,err)
    return worst


def test_prefix():
    # A small exact recurrent oracle. Each transition depends on all live
    # cache planes. Snapshots retain only the live prefix of the append log.
    def step(state, token):
        gdp, conv, kv = state
        z = token
        for lp in range(4):
            z = (z*7 + sum(r[lp] for r in kv) + gdp[lp] + sum(conv[lp])) % 97
            gdp = gdp[:lp]+((gdp[lp]*3+z)%53,)+gdp[lp+1:]
            conv = conv[:lp]+(conv[lp][1:]+(z,),)+conv[lp+1:]
        return (gdp,conv,kv+[gdp]), z%3
    class State(SimpleNamespace):
        def rollback_to_step(self, slot, cursor):
            self.gdp, self.conv = self.history[slot]
            self.past_len = cursor

    cases = 0
    for k in (2,3,4):
        for proposal in product(range(3), repeat=k):
            for seed in range(3):
                base = ((seed,)*4, ((0,0,0),)*4, [])
                hist, pred = [], []
                state = base
                for token in (seed, *proposal):
                    state, y = step(state, token)
                    hist.append(state[:2])
                    pred.append(y)
                for left in range(1,k+2):
                    out,n = accept(proposal, pred, left)
                    ref, prev, ids = base, seed, []
                    for _ in range(len(out)):
                        ref,prev = step(ref, prev)
                        ids.append(prev)
                    past_len = 11
                    cache = State(gdp=state[0], conv=state[1], history=hist, past_len=past_len)
                    commit_prefix(cache, len(out), len(pred))
                    consumed = cache.past_len - past_len
                    require(consumed == len(out), 'KV cursor')
                    live = (cache.gdp, cache.conv, state[2][:consumed])
                    require(ids == out and ref == live, 'rollback')
                    require(list(proposal[:n])==ids[:n], 'bad acceptance')
                    require(len(out)==min(n+1,left) and
                            (n==k or n==left or ids[n]!=proposal[n]),'first rejection')
                    cases += 1
    require(pointer([1,2,3,1,2],4)==([3,1,2,3],True), 'pointer')
    return cases


def test_codec():
    w = torch.randn(32,256)
    w[:,::9] = 0
    w[0,:] = 0
    x = torch.randn(64,256).relu().square()
    x[:,3] = 0
    x[0] = 0
    x[1,0] = 2048
    for alpha in (.5,.75):
        s = x.square().mean(0).sqrt().pow(alpha)
        s = torch.where(s>0,s,1.)
        require(torch.allclose((x.double()/s)@(w.double()*s).T,x.double()@w.double().T,
                               atol=1e-10,rtol=1e-12),'absorption')
        for group,bits,sym in ((64,4,False),(128,4,False),(128,4,True),(256,8,True)):
            mod = Packed(w,s,bits,group,sym,True)
            require((mod.weight[w==0]==0).all(),'weight zeros')
            require(mod.codes.numel()*8==w.numel()*bits,'code size')
            require(torch.isfinite(mod(x.bfloat16())).all(),'linear')
            if bits==4 and not sym:
                q = torch.stack((mod.codes%16,mod.codes//16),-1).reshape(-1,group)
                ref = ((q.float()-mod.zp.reshape(-1,1))*mod.scales.reshape(-1,1)).reshape_as(w)
                require(torch.equal(ref.bfloat16(),mod.weight),'unpack')
    y = dynamic(x)
    require((y[x==0]==0).all() and y[1,0]==2048, 'A3 zeros/spikes')
    require(((x-y).abs()<=x.abs().amax(-1,True)/254+1e-5).all(), 'A3 row error')
    changes = {}
    for size in (16,256,1024):
        v = torch.randn(size,256).relu().square()
        a = dynamic(v) @ w.T
        v[size//2:] *= 1024
        b = dynamic(v) @ w.T
        require(not torch.equal(a,b),'inactive suffix')
        changes[size] = int((a[:size//2].view(torch.int32)!=b[:size//2].view(torch.int32)).sum())
        require(changes[size]==0, 'A3 causality')
    return changes


def replay_traces():
    record = json.loads((HERE / 'results.json').read_text())
    traces = json.loads((HERE / 'traces.json').read_text())
    parallel = record['parallel']
    prompts = traces['input_ids']
    runs = traces['runs']
    fixed = record['stage2_control_ids']
    for name, ids in fixed.items():
        require(runs[f'control/{name}']['tokens'] == ids, 'Stage 2 control IDs')
    checked = 0
    for label, stats in parallel['arms'].items():
        k, arm = stats['K'], stats['arm']
        require(stats['M'] == k + 1, 'arm width')
        for name, ids in prompts.items():
            row = runs[f'{label}/{name}']
            tokens = row['tokens'][:1]
            accepted = probes = 0
            for proposals, predictions in row['trace']:
                require(len(proposals) == k and len(predictions) == k + 1, 'trace width')
                if k:
                    context = ids + tokens
                    draft, hit = pointer(context, k)
                    if arm == 'A2' and not hit:
                        first = proposals[0]
                        draft = [first] + pointer(context + [first], k - 1)[0]
                        probes += 1
                    require(draft == proposals, 'draft IDs')
                emitted, hits = accept(proposals, predictions, 48 - len(tokens))
                tokens.extend(emitted)
                accepted += hits
            require(len(tokens) == 48 and tokens == row['tokens'], 'trace replay')
            require(tokens == runs[f'control/{name}']['tokens'], 'greedy IDs')
            require((accepted, probes, len(row['trace'])) ==
                    (row['accepted'], row['native'], row['cycles']), 'trace accounting')
            checked += bool(k)
    prefixes = parallel['prefix_byte_differences']
    require(set(prefixes) == {'3', '4', '5'}, 'audited graph widths')
    for width, rows in prefixes.items():
        require(len(rows) == int(width), 'audited prefix count')
        for row in rows:
            require(set(row) == {'gdp', 'conv', 'k', 'v', 'logits'} and
                    all(n == 0 for n in row.values()), 'recorded byte differences')
    for label, arm in record['quantization'].items():
        if label != 'reference':
            require(arm['prefix_logit_bit_mismatches'] == {'16': 0, '256': 0, '1024': 0},
                    'recorded A3 differences')
    return checked


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(353)
    result = dict(
        fp64=check_wy(torch.float64, 1e-11),
        fp32=check_wy(torch.float32, 1e-5),
        wy_prefixes=64,
        cases=test_prefix(),
        a3_changes=test_codec(),
        recorded_prompt_runs=replay_traces(),
        status='PASS',
    )
    print(json.dumps(result, sort_keys=True))
