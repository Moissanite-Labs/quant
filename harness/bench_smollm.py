"""Reproduce CPU SmolLM2 comparison. See docs/gguf.md for the pinned inputs."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from siliquant.gguf.bpe import encode_text

HF = Path("smollm2-135m")
F16 = "smollm2-135m-f16.gguf"
PY = [sys.executable, "-I", "-B"]
EXPORT = [*PY, ROOT / "siliquant/gguf/convert.py", "--hf-dir", HF]
CPU = "-c 512 -b 512 -ub 512 -t 2 -tb 2 -ngl 0 -fa off -ctk f32 -ctv f32".split()
MATCH = ["--tensor-type", "attn|token_embd|ffn_(gate|up)=f16", "--tensor-type", "ffn_down=q4_k"]
TEXT = ["--calibration-text", "calib.txt"]
PARAMS = 134515008


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(name, command):
    """Measure each process separately on Linux, including startup and I/O."""
    path = Path(name + ".log")
    print(name, flush=True)
    start = time.perf_counter()
    with path.open("wb") as log, subprocess.Popen(command, stdout=log, stderr=log) as child:
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
    elapsed = time.perf_counter() - start
    check(child.returncode == 0, f"{name} failed, see {path}")
    check(usage.ru_maxrss < 1536 * 1024, f"{name} exceeded RSS budget")
    return {"seconds": round(elapsed, 6), "rss_kib": usage.ru_maxrss}


def inputs():
    files = {"calib": ("You will rejoice", 5000), "eval": ("Alice was beginning", 45000)}
    for name, (first, length) in files.items():
        text = Path(name + ".raw").read_text(encoding="utf-8")
        i = text.index(first)
        Path(name + ".txt").write_text(text[i:i+length], encoding="utf-8")
    return {str(p): sha(p) for p in (HF / "model.safetensors", HF / "tokenizer.json",
                                      HF / "tokenizer_config.json", HF / "config.json",
                                      "calib.txt", "eval.txt")}


def parity():
    import numpy as np

    stats = run("probe", ["llama.cpp/logits", F16, "eval.txt", "llama.out"])
    check(not Path("probe.log").read_bytes(), "llama.cpp reported a warning or error")
    ids = json.loads(Path("eval.ids").read_text())
    calib = encode_text(HF, Path("calib.txt").read_text(), 512)
    check(calib == json.loads(Path("calib.ids").read_text()), "calibration tokenizer mismatch")
    check(np.fromfile("llama.out", "<i4", 512).tolist() == ids[:512], "prompt tokenizer mismatch")
    x = np.fromfile("llama.out", "<f4", offset=512*4)
    y = np.fromfile("reference.f32", "<f4")
    check(x.shape == y.shape == (49152,), "missing logits")
    diff = np.abs(x-y)
    check(diff.max() < 1e-3 and x.argmax() == y.argmax(), "FP16 parity failed")
    return dict(stats, logits=len(x), max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()),
                top1=int(x.argmax()), warnings=0, errors=0)


def layout(path):
    # Read descriptors through the independent upstream reader. Includes the
    # stock fallback types that the SiliQuant decoder doesn't implement.
    import gguf

    tensors = gguf.GGUFReader(str(path)).tensors
    check(sum(t.n_elements for t in tensors) == PARAMS, "parameter count changed")
    return {t.name: t.tensor_type.name for t in tensors}


def evaluate(name, path, conversion):
    size = Path(path).stat().st_size
    cmd = ["llama.cpp/llama-perplexity", "-m", path, *CPU, "--chunks", "16",
           "--kl-divergence-base", "ref.kld"]
    stats = run(name, cmd + (["-f", "eval.txt"] if name == "f16" else ["--kl-divergence"]))
    log = Path(name + ".log").read_text()
    check("over 16 chunks" in log, "incomplete evaluation")

    def metric(pattern):
        hit = re.search(pattern + r"\s*([0-9.]+)", log)
        check(hit, f"missing {pattern} in {name}")
        return float(hit[1])

    if name == "f16":
        with open("ref.kld", "rb") as f:
            check(struct.unpack("<8siii", f.read(20)) == (b"_logits_", 512, 49152, 16), "invalid reference")
            check(list(struct.unpack("<8192i", f.read(4*8192))) == json.loads(Path("eval.ids").read_text()),
                  "held-out token ID mismatch")
        ppl, kl, top = metric("Final estimate: PPL ="), 0.0, 100.0
    else:
        ppl = metric(r"Mean PPL\(Q\)\s*:")
        kl, top = metric("Mean    KLD:"), metric("Same top p:")
    row = dict(bytes=size, bpw=8*size/PARAMS, ppl=ppl, kl_nats=kl, top1_pct=top,
               tokens_s=round(8192/stats["seconds"], 3), conversion=conversion, evaluation=stats,
               sha256=sha(path))
    print(name, row, flush=True)
    return row


def reference():
    result = dict(model="HuggingFaceTB/SmolLM2-135M", revision="93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
                  llama_cpp="b13171", parameters=PARAMS, input_sha256=inputs(),
                  calibration_tokens=512, random_seed=42, eval_tokens=8192, scored_tokens=4080, context=512)
    run("compile", ["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-Iupstream/include",
                    "-Iupstream/ggml/include", ROOT / "harness/smollm_logits.c", "-Lllama.cpp",
                    "-lllama", "-lggml", "-o", "llama.cpp/logits"])
    result["reference_run"] = run("reference", [*PY, ROOT / "harness/smollm_reference.py", "."])
    result["reference"] = json.loads(Path("reference.json").read_text())
    conversion = run("convert_f16", [*EXPORT, F16, "--kind", "F16"])
    result["parity"] = parity()
    result["imatrix"] = run("imatrix", ["llama.cpp/llama-imatrix", "-m", F16, "-f", "calib.txt",
                                         "-o", "imatrix.gguf", *CPU, "--chunks", "1", "--no-ppl"])
    rows = result["arms"] = {}
    rows["f16"] = evaluate("f16", F16, conversion)
    return result


def benchmark():
    result = reference()
    rows = result["arms"]
    rows["f16"]["tensors"] = dict(Counter(layout(F16).values()))
    for name, path, conversion in quantized(result):
        mix = layout(path)
        if name == "rtn":
            baseline = mix
            check(sum(t == "Q4_K" for t in mix.values()) == 30, "unexpected Q4_K count")
        elif not name.startswith("stock"):
            check(mix == baseline, f"{name} changed the tensor mix")
            if not name.endswith("_imatrix"):
                check(path.stat().st_size == rows["rtn"]["bytes"], "unequal file sizes")
        rows[name] = evaluate(name, path, conversion)
        rows[name]["tensors"] = dict(Counter(mix.values()))
        Path("results.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        path.unlink()


def quantized(result):
    for name, flags in (("rtn", []), ("text", TEXT), ("random", ["--random-vocab", "--seed", "42"]),
                        ("matched", MATCH), ("matched_imatrix", MATCH), ("stock", []),
                        ("stock_imatrix", []), ("ridge_0", TEXT + ["--ridge", "0"]),
                        ("ridge_005", TEXT + ["--ridge", "0.05"])):
        path = Path(name + ".gguf")
        importance = name.endswith("_imatrix")
        if name.startswith(("matched", "stock")):
            extra = ["--imatrix", "imatrix.gguf"] if importance else []
            command = ["llama.cpp/llama-quantize", *flags, *extra, F16, path, "Q4_K_S", "2"]
        else:
            command = [*EXPORT, path, "--q4k-only", "--mode", "legacy", *flags]
        conversion = run("convert_" + name, command)
        if importance:
            log = Path(f"convert_{name}.log").read_text()
            check("loaded 210 importance matrix entries" in log, "imatrix not used")
            conversion["seconds"] = round(conversion["seconds"] + result["imatrix"]["seconds"], 6)
            conversion["rss_kib"] = max(conversion["rss_kib"], result["imatrix"]["rss_kib"])
        yield name, path, conversion


def verify_conversions():
    """Repeat packing from a fresh process without the upstream reader's RSS."""
    result = json.loads(Path("results.json").read_text())
    check(inputs() == result["input_sha256"], "source files changed")
    rows = result["arms"]
    conversion = run("convert_f16", [*EXPORT, F16, "--kind", "F16"])
    check(sha(F16) == rows["f16"]["sha256"], "FP16 output changed")
    rows["f16"]["conversion"] = conversion
    for name, path, conversion in quantized(result):
        check(sha(path) == rows[name]["sha256"], f"{name} output changed")
        rows[name]["conversion"] = conversion
        path.unlink()
    result["repeat_gguf_hashes_match"] = True
    run("diagnostics", [*PY, ROOT / "harness/smollm_ridge.py", "."])
    result["diagnostics"] = json.loads(Path("diagnostics.log").read_text())
    Path("verified.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--verify-conversions", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    check(work != ROOT and ROOT not in work.parents, "use a work directory outside the checkout")
    os.chdir(work)
    os.environ["LD_LIBRARY_PATH"] = str(work / "llama.cpp")
    sys.path.insert(0, str(work / "upstream/gguf-py"))
    if args.verify_conversions:
        verify_conversions()
    else:
        benchmark()
