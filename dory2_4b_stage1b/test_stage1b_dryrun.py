# SPDX-License-Identifier: Apache-2.0
"""Isolated CPU verification for patched Stage-1B Option B+ (incl. L_fixpt_align,
L_fixpt_k5 clamped fixed-point stabilizer, MTP cumres+norm_f, and exact rejection sampling).
All generated weights live inside TemporaryDirectory. Zero bare asserts.
"""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    FLA_TILELANG="0",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    TOKENIZERS_PARALLELISM="false",
)
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
import torch.nn.functional as F
import stage1b_train as train
from stage1b_train import dory, Dory2Config, MTP, check
import nebius_dory2_traces as traces
import modal_dory2_stage1b as launcher
from eagle_mtp_dory2 import (
    CrystalGreedy,
    CrystalDraft,
    exact_rejection_step,
    load_w8,
    unpack,
)


def fails(fn):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise RuntimeError("guard failed open")


def tiny():
    g, a, m = "linear_attention", "full_attention", "mlp"
    cfg = Dory2Config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=8,
        n_input_layers=2,
        n_recurrent_layers=4,
        n_output_layers=2,
        n_recurrent_loops=4,
        layer_types=[g, m, g, m, a, m, a, m],
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=16,
        loop_conditioning_hidden_size=16,
        loop_adapter_rank=8,
        initializer_range=0.07,
    )
    model = dory.Dory2ForCausalLM(cfg)
    # Use realistic non-unit norm_f scale (matching real Dory rms ~ 2.59)
    with torch.no_grad():
        model.model.norm_f.weight.fill_(2.5)
    train.configure(model)
    train.verify_guards(model)
    return model, MTP(64, 128)


def test_limits():
    check(launcher.budget()["compute"] == "1.65950400", "rate arithmetic")
    db = traces.Ledger(":memory:")
    key = db.reserve()
    fails(db.reserve)
    fails(
        lambda: db.settle(
            key, dict(prompt_tokens=32769, completion_tokens=0, total_tokens=32769)
        )
    )
    fails(db.reserve)
    db.settle(key, dict(prompt_tokens=10, completion_tokens=5, total_tokens=15))
    check(db.totals() == (1, 10, 5, 25), "usage arithmetic")
    db.db.execute("UPDATE calls SET charge=?", (traces.CAP - traces.RESERVE,))
    db.settle(
        db.reserve(),
        dict(prompt_tokens=32768, completion_tokens=512, total_tokens=33280),
    )
    check(db.totals()[-1] == traces.CAP, "boundary debit")
    fails(db.reserve)
    db.db.close()
    before = dict(wt2=20.0, c4=21.0, flip=0.1172)
    after = dict(wt2=20.2, c4=21.21, flip=0.07032, agreement=0.93, emitted=3.3)
    check(all(train.gate(before, after).values()), "gate boundaries")
    for key in after:
        bad = {**after, key: after[key] + (0.1 if key in before else -0.1)}
        check(not all(train.gate(before, bad).values()), f"missed {key} kill")
    x = torch.tensor([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
    check(
        train.emitted(x, torch.tensor([[0, 2, 3], [1, 0, 3], [1, 2, 3]])).tolist()
        == [1, 2, 4],
        "non-prefix credit",
    )


def test_exact_rejection_law():
    """Verify exact Leviathan/Chen rejection sampling preserves exact target distribution p."""
    p = torch.tensor(
        [
            [0.50, 0.30, 0.15, 0.05],
            [0.10, 0.60, 0.20, 0.10],
        ],
        dtype=torch.float64,
    )
    q = torch.tensor([[0.20, 0.50, 0.20, 0.10]], dtype=torch.float64)
    # Exact analytical first-token marginal: q_i * min(1, p_i/q_i) + (1 - sum min(p, q)) * resid_i == p_i
    accept_prob = torch.minimum(p[0], q[0])
    resid = (p[0] - q[0]).clamp_min(0.0)
    z = resid.sum()
    marginal = accept_prob + (1.0 - accept_prob.sum()) * (resid / z)
    err = float((marginal - p[0]).abs().max().item())
    check(err <= 1e-12, f"exact rejection analytical law error {err}")
    # Deterministic call check
    toks, n_acc, rej = exact_rejection_step(p, q, [0], [0.5], 0.1)
    check(n_acc == 1 and rej is None and len(toks) == 2 and toks[0] == 0, "accept branch")
    toks2, n_acc2, rej2 = exact_rejection_step(p, q, [1], [0.99], 0.5)
    check(n_acc2 == 0 and rej2 == 0 and len(toks2) == 1 and toks2[0] == 0, "reject branch")


def test_data(tmp):
    out = tmp / "traces.jsonl"
    flags = (
        ["-I", "-B"]
        + (["-O"] if sys.flags.optimize else [])
        + (["-W", "error"] if sys.warnoptions else [])
    )
    env = {
        k: os.environ[k]
        for k in (
            "HOME",
            "PATH",
            "CUDA_VISIBLE_DEVICES",
            "HF_HUB_OFFLINE",
            "TOKENIZERS_PARALLELISM",
            "DORY2_SNAPSHOT",
            "DORY2_STAGE1A_DIR",
            "DORY2_CORPORA",
        )
        if k in os.environ
    }
    result = subprocess.run(
        [
            sys.executable,
            *flags,
            str(HERE / "nebius_dory2_traces.py"),
            "--dry-run",
            "--rounds",
            "4",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    check(not result.stderr, "dry run stderr")
    rows, streams = train.read_data(out, traces.BASE)
    check(len(rows) == 20 and len(streams) == 2, "dry data")
    check(all(train.example(r, "cpu")[1] > 0 for r in rows), "prompt mask")
    print(result.stdout.strip())


def test_layout():
    with torch.device("meta"):
        model = dory.Dory2ForCausalLM(
            Dory2Config.from_pretrained(traces.BASE, local_files_only=True)
        )
        head = MTP()
    train.configure(model)
    sd = model.state_dict()
    index = json.loads((traces.BASE / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    check(
        set(sd) == set(index)
        and len(sd) == 774
        and sum(w.numel() for w in sd.values()) == train.BASE_COUNT,
        "layout",
    )
    check(
        model.config.recurrent_attention_layer_indices == [19, 26, 33], "layer indices"
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    check(
        len(trainable) == 405 and sum(p.numel() for p in trainable) == train.NATIVE,
        "trainables",
    )
    check(sum(p.numel() for p in head.parameters()) == train.HEAD, "head count")
    check(len([n for n in sd if n.endswith(train.GUARDS)]) == 46, "FP32 guard count")


def test_virtual():
    def kernel(q, k, v, g, beta, initial_state, output_final_state, **kwargs):
        return dory.gdp_recurrence_ref(
            q,
            k.unsqueeze(2),
            v.unsqueeze(2),
            g,
            beta.unsqueeze(2),
            initial_state,
            output_final_state,
        )

    values = [
        torch.randn(*shape, requires_grad=True)
        for shape in [
            (2, 4, 2, 8),
            (2, 4, 3, 2, 8),
            (2, 4, 3, 4, 16),
            (2, 4, 4),
            (2, 4, 3, 4),
            (2, 4, 8, 16),
        ]
    ]
    args = values[:3] + [-values[3].square(), values[4].sigmoid(), values[5], True]
    ref = dory.gdp_recurrence_ref(*args)
    got = train.fla_gdp(kernel, *args)
    for pair in zip(ref, got, strict=True):
        torch.testing.assert_close(*pair, rtol=1e-5, atol=1e-6)

    def grad(outputs):
        return torch.autograd.grad(
            sum(x.sum() for x in outputs), values, retain_graph=True
        )

    for pair in zip(grad(ref), grad(got), strict=True):
        torch.testing.assert_close(*pair, rtol=1e-5, atol=1e-6)


class CPUBackend:
    def w8_embedding(self, ids, w, s, out):
        out.copy_(w[ids])

    def w8_linear(self, x, q, s, out, workspace):
        w = unpack({"w": (q, s)})["w.weight"]
        out.copy_(F.linear(x, w))

    def argmax_margin(self, logits, tok, margin):
        tok.copy_(logits.argmax(-1))


@torch.no_grad()
def bridge(model, head, path):
    sc = SimpleNamespace(
        h=torch.randn(4, 64),
        tok_out=torch.arange(4),
        logits=torch.empty(4, 256),
        margin_out=torch.empty(4),
        ws=None,
    )
    engine = SimpleNamespace(
        config=model.config,
        device="cpu",
        scratch=sc,
        be=CPUBackend(),
        embed_qw=model.model.embed_tokens.weight,
        embed_sc=None,
        norm_f_w=model.model.norm_f.weight,
        lm_head=model.lm_head,
        _run_linear=lambda x, w, out, ws: out.copy_(w(x)),
    )
    draft = CrystalDraft(engine, path, 128)
    draft.stage(2)
    draft.body()
    clone = MTP(64, 128)
    clone.load_state_dict(unpack(load_w8(path, 64, 128)))
    oracle = clone(
        sc.h[2:3],
        model.model.embed_tokens(sc.tok_out[2:3]),
        model.lm_head,
        norm_w=model.model.norm_f.weight,
    )[0]
    torch.testing.assert_close(draft.logits, oracle, rtol=1e-5, atol=1e-6)
    check(draft.inputs.tolist() == [2, *oracle.argmax(-1).tolist()], "wrong proposals")
    real = MTP()
    full = path.parent / "full.safetensors"
    real.export(full)
    check(
        sum(
            t.numel() * t.element_size()
            for pair in load_w8(full).values()
            for t in pair
        )
        == 19169280,
        "W8 size",
    )
    return full.stat().st_size


def test_rollback():
    sc = SimpleNamespace(
        tok_in=torch.zeros(5, dtype=torch.long),
        tok_out=torch.zeros(5, dtype=torch.long),
        h=torch.zeros(5, 1),
        margin_out=torch.ones(5),
    )
    state = SimpleNamespace(
        past_len=0,
        kv_cache_mode="per_loop",
        num_loops=4,
        include_prelude=True,
        rollback_steps=4,
        pre_gdp_snap=True,
        max_seq=100,
        save_pre_verify=lambda: None,
    )
    state.rollback_to_step = lambda j, n: setattr(state, "past_len", n)
    state.restore_pre_verify = lambda n: setattr(state, "past_len", n)

    def capture(tag, m, st, k, **kwargs):
        def replay():
            sc.tok_out[:m] = sc.tok_in[:m] + 1
            sc.h[:m, 0] = sc.tok_in[:m]

        return SimpleNamespace(replay=replay)

    d = SimpleNamespace(
        count=4,
        engine=SimpleNamespace(scratch=sc, capture_decode_graph=capture),
        token=torch.zeros(1, dtype=torch.long),
    )

    def stage(row):
        d.token.copy_(sc.tok_out[row : row + 1])
        d.anchor = int(sc.h[row, 0])

    d.stage = stage
    d.capture = lambda: SimpleNamespace(replay=lambda: None)
    cycle = CrystalGreedy(d, state)
    for inputs, margin, eos, expected in [
        ([21, 22, 23, 24], 1, (), [22, 23, 24, 25]),
        ([21, 22, 99, 24], 1, (), [22, 23]),
        ([21, 88, 23, 24], 1, (), [22]),
        ([21, 22, 99, 24], 0, (), [22, 23]),
        ([21, 22, 23, 24], 1, (23,), [22, 23]),
    ]:
        state.past_len = 0
        d.inputs = torch.tensor(inputs)
        sc.margin_out[1] = margin
        check(cycle.start(20) == 21 and cycle.cycle(4, eos) == expected, "cycle output")
        check(
            state.past_len == 1 + len(expected) and d.anchor == expected[-1] - 1,
            "rollback state",
        )
    check(cycle.cycle(1) == [24], "tail singleton")


def test_train(tmp):
    model, head = tiny()
    ids = torch.randint(1, 256, (1, 13))
    ids[0, -1] = 11
    window = torch.randint(1, 256, (1, 23))
    # Verify shared-prelude bundle matches exact supervised(k=4) and supervised(k=1)
    with torch.no_grad():
        h4_ref = train.supervised(model, ids, 3, 4)
        h1_ref = train.supervised(model, ids, 3, 1)
        h4_b, h1_b, _, h5_b, s5_b = train.supervised_bundle(
            model, ids, 3, want_k1=True, want_k5=True
        )
        torch.testing.assert_close(h4_b, h4_ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(h1_b, h1_ref, rtol=1e-5, atol=1e-6)
        check(h5_b is not None and s5_b is not None, "k5 clamped missing")

        per = dory.Dory2Cache()
        last = dory.Dory2Cache("last_loop")
        hp = train.hidden(model, window[:, :-1], cache=per)
        hl = train.hidden(model, window[:, :-1], cache=last)
        torch.testing.assert_close(hp, hl)
        reduced = train.final_pass_cache(model, per)
        torch.testing.assert_close(
            train.hidden(model, window[:, -1:], cache=last),
            train.hidden(model, window[:, -1:], cache=reduced),
        )
    opt = train.MasterAdam(model, head, lr=0.0004, head_lr=0.002)
    losses = []
    hook_counts = []

    def finite(g):
        check(torch.isfinite(g).all(), "bad gradient")
        hook_counts.append(1)

    for p in opt.live:
        p.register_hook(finite)
    # Run 3 steps with k=5 clamped stabilizer + multi-step consistency active on all steps
    for step in range(3):
        hook_counts.clear()
        loss, parts, saved = train.measured_objective(
            model, head, ids, 3, window, step, run_k5=True, n_cont=3
        )
        check(saved > 0, "activation accounting missing")
        check(parts.numel() == 6 and (parts > 0).all(), f"inactive loss term: {parts.tolist()}")
        norm = opt.step(loss)
        train.verify_guards(model)
        check(len(hook_counts) == len(opt.live), "missing gradient")
        losses.append(float(loss.detach()))
        print(
            json.dumps(
                dict(
                    step=step + 1,
                    loss=losses[-1],
                    parts=parts.tolist(),
                    grad_norm=norm,
                    finite=len(hook_counts),
                )
            )
        )
    check(losses[0] > losses[1] > losses[2], "loss did not decrease")
    out = tmp / "ckpt"
    train.checkpoint(model, head, out)
    train.merged(model, tmp / "merged")
    new, draft = tiny()
    merged_sd = train.load_file(str(tmp / "merged/model.safetensors"))
    with torch.no_grad():
        for name, p in new.named_parameters():
            if not p.requires_grad:
                p.copy_(merged_sd[name])
    train.restore(new, draft, out)

    def outputs(m, h):
        z = train.hidden(m, ids)
        return (
            m.lm_head(z),
            h(
                z[:, :-1],
                m.model.embed_tokens(ids[:, 1:]),
                m.lm_head,
                norm_w=m.model.norm_f.weight,
            ),
        )

    with torch.no_grad():
        err = max(
            float((a - b).abs().max())
            for a, b in zip(outputs(model, head), outputs(new, draft), strict=True)
        )
        check(err <= 1e-6, "checkpoint mismatch")
        check(
            all(torch.equal(w, merged_sd[n]) for n, w in new.state_dict().items()),
            "merge mismatch",
        )
        check(
            train.objective(new, draft, ids, 3, window, 3, distill=False)[1][1] == 0,
            "optional KD",
        )
        metrics = train.evaluate(
            new,
            draft,
            torch.randint(0, 256, (2, 32)),
            lambda: None,
            ctx=16,
            steps=4,
            chunk=8,
            length=16,
            trials=2,
        )
        check(1 <= metrics["emitted"] <= 4 and "k8_clamped_wt2" in metrics, "invalid eval")
    size = bridge(new, draft, out / "mtp-w8.safetensors")
    print(
        json.dumps(
            dict(reload_max=err, w8_bytes=size, stage1a_tensors=774, pass_cpu=True)
        )
    )


def test_bf16(tmp):
    from transformers import AutoModelForCausalLM, dynamic_module_utils
    from unittest.mock import patch

    model, head = tiny()
    for n, p in model.named_parameters():
        if not n.endswith(train.GUARDS):
            p.data = p.data.bfloat16()
    head.bfloat16()
    opt = train.MasterAdam(model, head)
    ids = torch.randint(1, 256, (1, 140))
    loss, _ = train.objective(model, head, ids, 130, ids, 0, run_k5=True)
    opt.step(loss)
    train.verify_guards(model)
    out = tmp / "bf16"
    train.merged(model, out)
    with patch.object(dynamic_module_utils, "HF_MODULES_CACHE", str(tmp / "modules")):
        new = AutoModelForCausalLM.from_pretrained(
            out, local_files_only=True, trust_remote_code=True, dtype="auto"
        )
    train.configure(new)
    train.verify_guards(new)
    check(new.lm_head.weight.dtype == torch.bfloat16, "reload dtype")
    check(
        all(torch.equal(new.state_dict()[n], p) for n, p in model.named_parameters()),
        "BF16 reload",
    )
    print("BF16 auto_map reload + FP32 guards PASS")


def main():
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(1111)
    for path in HERE.glob("*.py"):
        check(
            not any(
                isinstance(n, ast.Assert) for n in ast.walk(ast.parse(path.read_text()))
            ),
            "bare assertion",
        )
    test_limits()
    test_exact_rejection_law()
    test_layout()
    test_virtual()
    test_rollback()
    with TemporaryDirectory() as tmp:
        test_data(Path(tmp))
        test_train(Path(tmp))
        test_bf16(Path(tmp))
    check(not torch.cuda.is_initialized(), "unexpected CUDA initialization")
    check(
        not list(HERE.rglob("__pycache__")) and not list(HERE.rglob("*.safetensors")),
        "residue",
    )
    if (HERE / "SHA256SUMS").exists():
        for line in (HERE / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            check(
                hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest,
                "hash mismatch",
            )
    print("PASS  PYCACHE=0 WEIGHTS=0")


if __name__ == "__main__":
    main()
