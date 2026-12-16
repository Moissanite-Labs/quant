"""Run both SmolLM2 CPU comparisons in the isolated directory from docs/gguf.md."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.bench_smollm import (EXPORT, F16, MATCH, PARAMS, PY, TEXT, check, evaluate,
                                  inputs, reference, run, sha)

MIX = ["--tensor-type", "attn|ffn_(gate|up)=q4_0", "--tensor-type", "ffn_down=q4_k",
       "--token-embedding-type", "q8_0"]
RANDOM = ["--random-vocab", "--seed", "42"]
ARMS = {
    "rtn": [], "full_rtn": [], "text": TEXT, "full_text": TEXT,
    "diagonal": TEXT + ["--mode", "diagonal"], "cholesky": TEXT + ["--mode", "cholesky"],
    "no_refit": TEXT + ["--passes", "0"], "full_no_refit": TEXT + ["--passes", "0"],
    "full_diagonal": TEXT + ["--mode", "diagonal"],
    "legacy": TEXT + ["--mode", "legacy"], "random": RANDOM, "full_random": RANDOM,
}
STOCK = {"matched": (MATCH, "Q4_K_S"), "stock_mixed": (MIX, "Q4_K_S"),
         "stock_q40": ([], "Q4_0"), "stock_ks": ([], "Q4_K_S")}


def combine(*parts):
    """Serial processes contribute total elapsed time and maximum process RSS."""
    return dict(seconds=round(sum(p["seconds"] for p in parts), 6),
                rss_kib=max(p["rss_kib"] for p in parts))


def stock(result):
    for label, (flags, kind) in STOCK.items():
        for importance in (False, True):
            name = label + ("_imatrix" if importance else "")
            path = Path(name + ".gguf")
            extra = ["--imatrix", "imatrix.gguf"] if importance else []
            command = ["llama.cpp/llama-quantize", *flags, *extra, F16, path, kind, "2"]
            conversion = run("convert_" + name, command)
            if importance:
                log = Path("convert_" + name + ".log").read_text()
                check("loaded 210 importance matrix entries" in log, "imatrix not loaded")
                conversion = combine(conversion, result["imatrix"])
            result["arms"][name] = evaluate(name, path, conversion)


def export():
    conversions = {}
    for name, flags in ARMS.items():
        extra = [] if name.startswith("full_") else ["--q4k-only"]
        command = [*EXPORT, name + ".gguf", *extra, *flags]
        conversions[name] = run("convert_" + name, command)
    return conversions


def hybrid():
    """Hold all higher-bit stock payloads fixed and replace exactly 27 Q4_K tensors."""
    import gguf
    from siliquant.gguf.reader import read_gguf

    source = read_gguf("text.gguf")
    preset = Path("stock_ks_imatrix.gguf")
    tensors = gguf.GGUFReader(str(preset)).tensors
    selected = [t for t in tensors if t.tensor_type.name == "Q4_K"]
    check(len(selected) == 27, "unexpected Q4_K_S preset")
    target = Path("hybrid.gguf")
    shutil.copyfile(preset, target)
    with target.open("r+b") as out:
        for t in selected:
            src = source.tensors[t.name]
            check(t.name.endswith(".ffn_down.weight") and src.kind == "Q4_K"
                  and src.nbytes == t.n_bytes and src.shape == tuple(reversed(t.shape)), t.name)
            out.seek(t.data_offset)
            out.write(source.read(t.name))


def evaluate_hybrid(rows):
    overlay = run("overlay", [*PY, Path(__file__).resolve(), ".", "--hybrid"])
    cost = combine(rows["text"]["conversion"], rows["stock_ks_imatrix"]["conversion"], overlay)
    rows["hybrid"] = evaluate("hybrid", "hybrid.gguf", cost)


def inspect(path):
    """Read every descriptor independently. Encode layer runs without losing names."""
    import gguf

    tensors = gguf.GGUFReader(str(path)).tensors
    check(sum(t.n_elements for t in tensors) == PARAMS and len(tensors) == 272, "unexpected tensor count")
    layout = {t.name: t.tensor_type.name for t in tensors}
    check(len(layout) == len(tensors), "duplicate tensor")
    emb = next(t for t in tensors if t.name == "token_embd.weight")
    compact = {key: layout[key] for key in ("token_embd.weight", "output_norm.weight")}
    for role in ("attn_norm", "ffn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
                 "ffn_gate", "ffn_up", "ffn_down"):
        kinds = [layout[f"blk.{i}.{role}.weight"] for i in range(30)]
        key = "blk.*." + role + ".weight"
        if len(set(kinds)) == 1:
            compact[key] = kinds[0]
        else:
            compact[key] = {str(i): v for i, v in enumerate(kinds) if not i or v != kinds[i-1]}
    return dict(types=compact, counts=dict(sorted(Counter(layout.values()).items())),
                embedding_sha256=hashlib.sha256(emb.data).hexdigest())


def comparison(a, b):
    """Use the complete tensor layout and exact on-disk size as the gate."""
    matched = a["layout"] == b["layout"] and a["bytes"] <= b["bytes"]
    return dict(matched=matched, delta_bytes=a["bytes"]-b["bytes"],
                delta_ppl=round(a["ppl"]-b["ppl"], 6),
                delta_kl=round(a["kl_nats"]-b["kl_nats"], 6),
                win=matched and a["ppl"] < b["ppl"] and a["kl_nats"] < b["kl_nats"])


def comparisons(result):
    rows = result["arms"]
    gates = result["comparisons"] = {}
    for name, control in (("text", "matched_imatrix"), ("full_text", "stock_mixed_imatrix"),
                          ("no_refit", "matched_imatrix"), ("full_no_refit", "stock_mixed_imatrix"),
                          ("random", "matched_imatrix"), ("full_random", "stock_mixed_imatrix"),
                          ("hybrid", "stock_ks_imatrix")):
        gates[name] = dict(control=control, **comparison(rows[name], rows[control]))


def verify(result):
    rows = result["arms"]
    maps = result["layouts"] = {}
    for name, row in rows.items():
        path = Path(F16 if name == "f16" else name + ".gguf")
        check(sha(path) == row["sha256"], f"{name} changed since evaluation")
        layout = inspect(path)
        key = next((k for k, v in maps.items() if v == layout), name)
        maps[key] = layout
        row["layout"] = key
    for name in ARMS:
        baseline = "stock_mixed" if name.startswith("full_") else "matched"
        check(rows[name]["layout"] == rows[baseline]["layout"] == rows[baseline+"_imatrix"]["layout"],
              f"{name} type map or embedding mismatch")
        check(rows[name]["bytes"] == rows[baseline]["bytes"], f"{name} size mismatch")
    check(maps["matched"]["counts"] == {"Q4_K": 30, "F16": 181, "F32": 61}, "down layout")
    check(maps["stock_mixed"]["counts"] == {"Q4_K": 30, "Q4_0": 180, "Q8_0": 1, "F32": 61},
          "full layout")
    check(rows["hybrid"]["layout"] == rows["stock_ks_imatrix"]["layout"], "preset mismatch")
    prior = json.loads((ROOT / "benchmarks/smollm2-135m.json").read_text())
    check(result["input_sha256"] == prior["input_sha256"], "checkpoint or corpus changed")
    for name, old in (("f16", "f16"), ("rtn", "rtn"), ("legacy", "text")):
        check(rows[name]["sha256"] == prior["arms"][old]["sha256"], f"{name} regression")
    comparisons(result)
    result.update(ridge=0.15, passes=1, cpu_threads=2)
    result["audit_run"] = run("block_loss", [*PY, ROOT / "harness/smollm_loss.py", "."])
    result["block_loss"] = json.loads(Path("block_loss.log").read_text())
    result["reference"].pop("pre_rope_cosine", None)
    Path("weighted.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--hybrid", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    work = args.work.resolve()
    check(work != ROOT and ROOT not in work.parents, "use a work directory outside the checkout")
    os.chdir(work)
    os.environ["LD_LIBRARY_PATH"] = str(work / "llama.cpp")
    sys.path.insert(0, str(work / "upstream/gguf-py"))
    if args.hybrid:
        hybrid()
    else:
        baseline = json.loads((ROOT / "benchmarks/smollm2-135m.json").read_text())
        check(inputs() == baseline["input_sha256"], "unexpected inputs")
        result = reference()
        stock(result)
        for name, conversion in export().items():
            result["arms"][name] = evaluate(name, name + ".gguf", conversion)
        evaluate_hybrid(result["arms"])
        verify(result)
