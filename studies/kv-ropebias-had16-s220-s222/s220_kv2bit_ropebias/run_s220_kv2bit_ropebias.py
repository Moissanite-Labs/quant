#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track S220 (EXP-Q105c / S219 SOP-22 Forward-Unlock): Exact 0-bpw Linear-RoPE k_bias
Separation + 4-Token Sink + Sloane Had.16.3 * D * H_16 2.090 bpw KV-Cache.

Tests exact 0-bpw Linear-RoPE k_bias separation (RoPE_t(W_k h_t + b_k) = RoPE_t(W_k h_t)
+ RoPE_t(b_k)) + 4-token BF16 attention-sink shielding + Sloane Had.16.3 * D * H_16
2-bit KV-cache quantization (33 B per 128-dim body head + 4 BF16 sink tokens =
17119/8192 = 2.0897 bpw, 7.6565x compression at L=2048) across all 28 layers of live
RTX 3080 Qwen2.5-1.5B-Instruct (BF16) and SiliQwen 2.0:
  - Phase 1 (BF16 Qwen2.5-1.5B, 8 arms): bf16_kv, s219_had163_raw,
    ablation_a_had163_kbias_only, ablation_b_had163_sink4_only, unrot_kbias_sink4,
    sylvester_rht_kbias_sink4, had163_kbias_sink4 (PRIMARY), r5_decoy_kbias_sink4
  - Phase 2 (SiliQwen 2.0, 3 arms): slqw_bf16_kv, slqw_unrot_kbias_sink4,
    slqw_had163_kbias_sink4 (PRIMARY)

MANDATORY K-06 LIVE GPU WRAPPER:
  time env HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python3 -I -B \
    "$HOME/.gemini/config/plugins/aletheia-research/scripts/host_resource_guard.py" \
    --exec --min-mem-gib 12 --require-gpu-idle --timeout-seconds 900 -- \
    "$HOME/.venvs/aletheia-gpu/bin/python3" -I -B \
    "$HOME/Projects/expedition/track-s220-kv2bit-ropebias-had16/run_s220_kv2bit_ropebias.py" \
    --run-live-gpu
"""

from __future__ import annotations

import argparse
import ast
import ctypes
from fractions import Fraction
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import struct
import sys
import tempfile
import threading
import time
from typing import Any, Sequence
import zlib

TRACK_NAME = "S220"
EXPERIMENT_ID = "EXP-Q105c"
PREREG_FILENAME = "PREREGISTRATION.md"
VERDICT_FILENAME = "STAGE1_VERDICT.json"
REPORT_FILENAME = "STAGE1_REPORT.md"
OUTCOMES_FILENAME = "paired_outcomes.json"
PINNED_PREREG_SHA256 = "87ffa6ffbf462d22423f7836464cca96f4891ad6a98b019949e6e8937b145db5"
PREREG_SCHEMA = "aletheia.prereg.w26.s220_kv2bit_ropebias_had16.v1"
OUTCOMES_SCHEMA = "aletheia.outcomes.w26.s220_kv2bit_ropebias_had16.v1"
VERDICT_SCHEMA = "aletheia.verdict.w26.s220_kv2bit_ropebias_had16.v1"
PARTIAL_UNLOCK_MAX_WT2_PPL = 25.0
PARTIAL_UNLOCK_MIN_PASSKEY_ACC = 0.50
MAX_JSON_NUM_CHARS = 64

MODEL_KEY = "models--Qwen--Qwen2.5-1.5B-Instruct"
MODEL_SNAPSHOT_SHA = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
ARC_DATASET_KEY = "datasets--allenai--ai2_arc"
ARC_DATASET_REV = "210d026faf9955653af8916fad021475a3f00453"
WT2_DATASET_KEY = "datasets--Salesforce--wikitext"
WT2_DATASET_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
SLQW_FILENAME = "siliqwen_2.0_u1_mxfp8.slqw"

SLQW_MAGIC = 0x534C5157
SLQW_VERSION_V2 = 2
SLQW_FMT_U1_G32 = 1
SLQW_FMT_MXFP8_G32 = 2

QWEN2_BOS_TOKEN_ID = 151643
QWEN2_PAD_TOKEN_ID = 151643
QWEN2_EOS_TOKEN_ID = 151645
QWEN2_VOCAB_SIZE = 151936
QWEN2_HIDDEN_SIZE = 1536
QWEN2_INTERM_SIZE = 8960
QWEN2_NUM_LAYERS = 28
QWEN2_NUM_ATTN_HEADS = 12
QWEN2_NUM_KV_HEADS = 2
QWEN2_HEAD_DIM = 128
QWEN2_Q_DIM = 1536
QWEN2_KV_DIM = 256
QWEN2_RMS_NORM_EPS = 1e-6
QWEN2_ROPE_THETA = 1000000.0
QWEN2_LAYER_LINEARS = 196
QWEN2_TOTAL_LINEARS = 197

# Exact Sloane Had.16.3 matrix (Track S216 verify_s216_exact.py)
SLOANE_HAD_16_3_STRINGS: tuple[str, ...] = (
    "++++++++++++++++",
    "+-+-+-+-+-+-+-+-",
    "++--++--++--++--",
    "+--++--++--++--+",
    "++++----++++----",
    "+-+--+-++-+--+-+",
    "++----++++----++",
    "+--+-++-+--+-++-",
    "++++++++--------",
    "+++-+------+-+++",
    "++-+---+--+-+++-",
    "++---++---+++--+",
    "+-++-+---+--+-++",
    "+-+---++-+-+++--",
    "+--++-+--++--+-+",
    "+---++-+-+++--+-",
)

SLOANE_HAD_16_3_INT: tuple[tuple[int, ...], ...] = tuple(
    tuple(1 if ch == "+" else -1 for ch in row) for row in SLOANE_HAD_16_3_STRINGS
)

SYLVESTER_H16_INT: tuple[tuple[int, ...], ...] = tuple(
    tuple(1 if ((r & c).bit_count() & 1) == 0 else -1 for c in range(16)) for r in range(16)
)

SYLVESTER_H8_INT: tuple[tuple[int, ...], ...] = tuple(
    tuple(1 if ((r & c).bit_count() & 1) == 0 else -1 for c in range(8)) for r in range(8)
)

HAD163_ROW_NEG_MASKS = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)

NVML_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

MAX_JSON_BYTES = 32 * 1024 * 1024
MAX_SAFETENSORS_HDR_BYTES = 16 * 1024 * 1024

DISTRACTOR_SENTENCES: tuple[str, ...] = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.",
    "Autumn leaves drift slowly across the quiet stone courtyard beneath pale gray clouds.",
    "A wooden sailboat glides past the harbor lighthouse as seagulls circle above the pier.",
    "Morning fog settles over the valley orchard before a gentle breeze clears the hillside.",
    "The library clock ticks softly while rain taps against tall arched windows.",
    "Freshly baked bread cools beside copper kettles on a wide oak kitchen counter.",
    "Small silver minnows dart between smooth pebbles in the shallow mountain creek.",
    "Lantern light flickers along the winding cobble path near the old botanical garden.",
    "Distant thunder rolls across the western ridge while swallows skim above the meadow.",
    "A ceramic teapot rests beside folded maps and brass compasses on the study desk.",
    "Pine needles carpet the narrow forest trail leading toward the northern overlook.",
    "Soft snow falls steadily over cedar rooftops under a calm winter twilight.",
)


class GateFailureError(RuntimeError):
    """Raised when a preregistered contract, check, or gate fails."""


class HygieneError(RuntimeError):
    """Raised when file, AST, path, or serialization hygiene fails."""


class BosContractError(ValueError):
    """Raised when explicit BOS token enforcement fails."""


def _require(cond: bool, message: str, exc_cls: type[Exception] = GateFailureError) -> None:
    if not cond:
        raise exc_cls(message)


def _require_finite(val: float, label: str) -> float:
    if type(val) is bool or not isinstance(val, (int, float)):
        raise GateFailureError(f"Non-numeric value for {label}: {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise GateFailureError(f"Non-finite value for {label}: {val!r}")
    return fval


def _require_strict_int(val: Any, label: str) -> int:
    if type(val) is not int:
        raise GateFailureError(f"Expected strict int for {label}, got {type(val).__name__}")
    return val


def _require_strict_bool(val: Any, label: str) -> bool:
    if type(val) is not bool:
        raise GateFailureError(f"Expected strict bool for {label}, got {type(val).__name__}")
    return val


def _strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_strict_json_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_strict_json_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        return a == b
    return a == b


def _track_dir() -> Path:
    return Path(__file__).resolve().parent


def _hf_hub_root() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def _model_snapshot_dir() -> Path:
    return _hf_hub_root() / MODEL_KEY / "snapshots" / MODEL_SNAPSHOT_SHA


def _arc_snapshot_dir() -> Path:
    return _hf_hub_root() / ARC_DATASET_KEY / "snapshots" / ARC_DATASET_REV


def _wt2_snapshot_dir() -> Path:
    return _hf_hub_root() / WT2_DATASET_KEY / "snapshots" / WT2_DATASET_REV


def _siliqwen2_slqw_path() -> Path:
    return Path.home() / "hf-releases" / "SiliQwen-2.0" / SLQW_FILENAME


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _open_dir_nofollow(dir_path: Path) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    fd = os.open(str(dir_path), flags)
    try:
        st = os.fstat(fd)
        _require(stat.S_ISDIR(st.st_mode), f"Not a directory: {dir_path}", HygieneError)
        return fd
    except Exception:
        os.close(fd)
        raise


def _open_regular_nofollow(path: Path, flags: int) -> int:
    parent_fd = _open_dir_nofollow(path.parent)
    try:
        open_flags = flags
        if hasattr(os, "O_NOFOLLOW"):
            open_flags |= os.O_NOFOLLOW
        if hasattr(os, "O_CLOEXEC"):
            open_flags |= os.O_CLOEXEC
        fd = os.open(path.name, open_flags, dir_fd=parent_fd)
        try:
            st = os.fstat(fd)
            _require(stat.S_ISREG(st.st_mode), f"Not a regular file: {path}", HygieneError)
            return fd
        except Exception:
            os.close(fd)
            raise
    finally:
        os.close(parent_fd)


def _read_regular_bytes_nofollow(path: Path, *, max_bytes: int = MAX_JSON_BYTES) -> bytes:
    fd = _open_regular_nofollow(path, os.O_RDONLY)
    try:
        st = os.fstat(fd)
        _require(st.st_size <= max_bytes, f"File too large: {path.name} ({st.st_size} B)", HygieneError)
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _file_sha256(path: Path) -> str:
    fd = _open_regular_nofollow(path, os.O_RDONLY)
    try:
        h = hashlib.sha256()
        while True:
            chunk = os.read(fd, 4 << 20)
            if not chunk:
                break
            h.update(chunk)
        return h.hexdigest()
    finally:
        os.close(fd)


def _resolve_hf_blob_regular(path: Path) -> Path:
    resolved = path.resolve(strict=True)
    st = os.lstat(str(resolved))
    _require(stat.S_ISREG(st.st_mode), f"Invalid HF blob target: {path.name}", HygieneError)
    fd = _open_regular_nofollow(resolved, os.O_RDONLY)
    os.close(fd)
    return resolved


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        _require(k not in out, f"Duplicate JSON key: {k}", HygieneError)
        out[k] = v
    return out


def _reject_nonfinite_const(tok: str) -> Any:
    raise HygieneError(f"Non-finite JSON constant rejected: {tok}")


def _parse_json_int_bounded(tok: str) -> int:
    _require(len(tok) <= MAX_JSON_NUM_CHARS, f"Oversized JSON integer token ({len(tok)} chars)", HygieneError)
    return int(tok)


def _parse_json_float_bounded(tok: str) -> float:
    _require(len(tok) <= MAX_JSON_NUM_CHARS, f"Oversized JSON float token ({len(tok)} chars)", HygieneError)
    val = float(tok)
    _require(math.isfinite(val), f"Non-finite JSON float token: {tok}", HygieneError)
    return val


def parse_json_bytes_strict(raw: bytes, label: str) -> Any:
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_dup_keys,
            parse_constant=_reject_nonfinite_const,
            parse_int=_parse_json_int_bounded,
            parse_float=_parse_json_float_bounded,
        )
    except Exception as exc:
        raise HygieneError(f"Strict JSON parse failed for {label}: {exc}") from exc


def read_json_strict(path: Path) -> Any:
    return parse_json_bytes_strict(_read_regular_bytes_nofollow(path), path.name)


def load_prereg_from_markdown(md_path: Path) -> tuple[dict[str, Any], str]:
    raw = _read_regular_bytes_nofollow(md_path)
    _require(b"\r" not in raw, f"CR byte in {md_path.name}", HygieneError)
    sha = _sha256_bytes(raw)
    _require(sha == PINNED_PREREG_SHA256, f"PREREG SHA mismatch: {sha} != {PINNED_PREREG_SHA256}")
    text = raw.decode("utf-8")
    blocks = re.findall(r"```json\n(.*?)\n```", text, flags=re.DOTALL)
    _require(len(blocks) == 1, f"Expected 1 JSON block in {md_path.name}, got {len(blocks)}")
    cfg = parse_json_bytes_strict(blocks[0].encode("utf-8"), md_path.name)
    _require(isinstance(cfg, dict), f"PREREG JSON root must be object in {md_path.name}")
    _require(cfg.get("schema") == PREREG_SCHEMA, f"PREREG schema mismatch: {cfg.get('schema')!r}")
    _require(cfg.get("track") == TRACK_NAME, f"PREREG track mismatch: {cfg.get('track')!r}")
    _require(cfg.get("experiment") == EXPERIMENT_ID, f"PREREG experiment mismatch: {cfg.get('experiment')!r}")
    return cfg, sha


def canonical_json_bytes(obj: Any) -> bytes:
    txt = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    return txt.encode("utf-8")


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(parent))
    tmp_path = Path(tmp_name)
    try:
        mv = memoryview(payload)
        off = 0
        while off < len(mv):
            wrote = os.write(fd, mv[off:])
            _require(wrote > 0, f"Short write to {tmp_path.name}", HygieneError)
            off += wrote
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.chmod(str(tmp_path), 0o644)
        os.replace(str(tmp_path), str(path))
        dir_fd = _open_dir_nofollow(parent)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_path.exists():
            tmp_path.unlink()


def write_json_atomic(path: Path, obj: Any) -> None:
    atomic_write_bytes(path, canonical_json_bytes(obj))


def write_text_atomic(path: Path, text: str) -> None:
    _require("\r" not in text, f"CR byte forbidden in {path.name}", HygieneError)
    atomic_write_bytes(path, text.encode("utf-8"))


# ---------------------------------------------------------------------------
# AST & Text Hygiene Scanners
# ---------------------------------------------------------------------------

def _leak_needles() -> tuple[str, ...]:
    user_name = Path.home().name
    return (
        "/ho" + "me/" + user_name,
        "/Us" + "ers/" + user_name,
    )


def _backprop_needles() -> tuple[str, ...]:
    return ("back" + "ward(", "auto" + "grad.grad(")


def _iter_compound_blocks(st: ast.stmt) -> list[Sequence[ast.stmt]]:
    blocks: list[Sequence[ast.stmt]] = []
    if isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While)):
        blocks.extend((st.body, st.orelse))
    elif isinstance(st, (ast.With, ast.AsyncWith)):
        blocks.append(st.body)
    elif isinstance(st, ast.Try) or (hasattr(ast, "TryStar") and isinstance(st, ast.TryStar)):
        blocks.append(st.body)
        for handler in st.handlers:
            blocks.append(handler.body)
        blocks.extend((st.orelse, st.finalbody))
    elif hasattr(ast, "Match") and isinstance(st, ast.Match):
        for case in st.cases:
            blocks.append(case.body)
    return blocks


def scan_python_ast_and_hygiene(py_path: Path) -> dict[str, Any]:
    raw = _read_regular_bytes_nofollow(py_path)
    _require(b"\r" not in raw, f"CR byte detected in {py_path.name}", HygieneError)
    text = raw.decode("utf-8")
    for needle in _leak_needles():
        _require(needle not in text, f"Home path leak in {py_path.name}", HygieneError)
    for bneedle in _backprop_needles():
        _require(bneedle not in text, f"Forbidden backprop call literal in {py_path.name}", HygieneError)

    tree = ast.parse(text, filename=py_path.name)
    bare_asserts = 0
    bad_calls = 0
    dup_defs: list[str] = []

    def _check_scope(stmts: Sequence[ast.stmt], scope_prefix: str) -> None:
        seen: set[str] = set()

        def _scan_block(block: Sequence[ast.stmt]) -> None:
            for st in block:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if st.name in seen:
                        dup_defs.append(f"{scope_prefix}{st.name}")
                    seen.add(st.name)
                    _check_scope(st.body, f"{scope_prefix}{st.name}.")
                else:
                    for child_block in _iter_compound_blocks(st):
                        _scan_block(child_block)

        _scan_block(stmts)

    _check_scope(tree.body, "")

    bw_name = "back" + "ward"
    ag_name = "auto" + "grad"
    forbidden_attrs = {bw_name, "grad", ag_name}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            bare_asserts += 1
        elif isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            bad_calls += 1
        elif isinstance(node, ast.Name) and node.id in (bw_name, ag_name):
            bad_calls += 1
        elif isinstance(node, ast.Import):
            if any(ag_name in alias.name for alias in node.names):
                bad_calls += 1
        elif isinstance(node, ast.ImportFrom):
            if (node.module and ag_name in node.module) or any(alias.name in (bw_name, "grad") for alias in node.names):
                bad_calls += 1
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in (bw_name, ag_name, f"{ag_name}.grad"):
                bad_calls += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in forbidden_attrs | {"__getattribute__", "import_module"}:
                bad_calls += 1
            elif isinstance(fn, ast.Name) and fn.id in ("getattr", "setattr", "delattr", "__import__"):
                if fn.id == "__import__":
                    bad_calls += 1
                elif len(node.args) < 2 or not (
                    isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)
                ):
                    bad_calls += 1
                elif node.args[1].value in forbidden_attrs:
                    bad_calls += 1
    _require(bare_asserts == 0, f"Bare assert detected in {py_path.name}: {bare_asserts}", HygieneError)
    _require(bad_calls == 0, f"Backprop AST call detected in {py_path.name}: {bad_calls}", HygieneError)
    _require(not dup_defs, f"AST_DUP_DEF detected in {py_path.name}: {dup_defs}", HygieneError)
    return {
        "py_ast_clean": True,
        "ast_dup_def_count": 0,
        "zero_bare_asserts": True,
        "zero_backprop_calls": True,
        "zero_home_leaks_py": True,
        "zero_crlf_py": True,
    }


def scan_track_text_hygiene(tdir: Path) -> dict[str, Any]:
    _require(not tdir.is_symlink() and tdir.is_dir(), f"Invalid track dir: {tdir}", HygieneError)
    dir_fd = _open_dir_nofollow(tdir)
    os.close(dir_fd)

    weight_exts = {".slgb", ".slqw", ".safetensors", ".bin", ".pt", ".pth", ".gguf", ".slqi", ".ckpt", ".onnx"}
    text_exts = {".py", ".json", ".md", ".sh", ".txt", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".csv", ".tsv"}
    needles = _leak_needles()
    needle_bytes = tuple(n.encode("utf-8") for n in needles)

    for dirpath, dirnames, filenames in os.walk(str(tdir), topdown=True, followlinks=False):
        dirnames[:] = sorted(dirnames)
        for dname in dirnames:
            dp = Path(dirpath) / dname
            rel_d = dp.relative_to(tdir)
            if dname == "__pycache__":
                raise HygieneError(f"Forbidden pycache artifact in track dir: {rel_d}")
            _require(not dp.is_symlink(), f"Symlink forbidden in track dir: {rel_d}", HygieneError)
        for fname in sorted(filenames):
            fp = Path(dirpath) / fname
            rel_f = fp.relative_to(tdir)
            if fname.endswith((".pyc", ".pyo")):
                raise HygieneError(f"Forbidden pycache artifact in track dir: {rel_f}")
            _require(not fp.is_symlink(), f"Symlink forbidden in track dir: {rel_f}", HygieneError)
            _require(fp.suffix.lower() not in weight_exts, f"Weight binary forbidden in track dir: {rel_f}", HygieneError)
            raw = _read_regular_bytes_nofollow(fp)
            _require(not raw.startswith(b"\x7fELF"), f"ELF binary forbidden in track dir: {rel_f}", HygieneError)
            for nb in needle_bytes:
                _require(nb not in raw, f"Home path leak found in {rel_f}", HygieneError)
            if fp.suffix.lower() in text_exts:
                _require(b"\r" not in raw, f"CR byte found in {rel_f}", HygieneError)
                txt = raw.decode("utf-8")
                for needle in needles:
                    _require(needle not in txt, f"Home path leak found in {rel_f}", HygieneError)
            elif b"\x00" not in raw:
                try:
                    txt = raw.decode("utf-8")
                except UnicodeDecodeError:
                    txt = ""
                if txt:
                    _require(b"\r" not in raw, f"CR byte found in {rel_f}", HygieneError)
                    for needle in needles:
                        _require(needle not in txt, f"Home path leak found in {rel_f}", HygieneError)
    return {
        "zero_home_leaks_dir": True,
        "zero_crlf_dir": True,
        "zero_weight_files_in_track": True,
        "zero_pycache": True,
    }


# ---------------------------------------------------------------------------
# Exact Linear-RoPE Proof, Had.16.3 Integer Algebra, SplitMix64, Bitwidth & Stats
# ---------------------------------------------------------------------------

def splitmix64_next(state: int) -> tuple[int, int]:
    s = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return s, z


def make_rademacher_diag(seed: int, n: int) -> list[int]:
    rng = int(seed) & 0xFFFFFFFFFFFFFFFF
    out: list[int] = []
    for _ in range(n):
        rng, r = splitmix64_next(rng)
        out.append(1 if (r & 1) == 0 else -1)
    return out


def _apply_rope_exact_q(vec: Sequence[Fraction], cos_h: Sequence[Fraction], sin_h: Sequence[Fraction]) -> list[Fraction]:
    half = len(vec) // 2
    _require(len(vec) == 2 * half and len(cos_h) == half and len(sin_h) == half, "Bad RoPE Q shapes")
    out: list[Fraction] = [Fraction(0, 1)] * (2 * half)
    for i in range(half):
        x1 = vec[i]
        x2 = vec[i + half]
        c = cos_h[i]
        s = sin_h[i]
        out[i] = x1 * c - x2 * s
        out[i + half] = x2 * c + x1 * s
    return out


def verify_exact_rope_had163_and_bpw(
    d_seed: int = 219100,
    sink_tokens: int = 4,
    ref_ctx_len: int = 2048,
) -> dict[str, Any]:
    """Verify exact RoPE linearity, Had.16.3 integer orthogonality, 2-bit packing & exact bpw."""
    # 1. Exact pure-Q proof of RoPE_t(x + b_k) == RoPE_t(x) + RoPE_t(b_k) with ZERO error
    pythag = (
        (Fraction(3, 5), Fraction(4, 5)),
        (Fraction(5, 13), Fraction(12, 13)),
        (Fraction(8, 17), Fraction(15, 17)),
        (Fraction(7, 25), Fraction(24, 25)),
        (Fraction(-20, 29), Fraction(21, 29)),
        (Fraction(-12, 37), Fraction(-35, 37)),
    )
    rng_q = random.Random(220001)
    max_q_err = Fraction(0, 1)
    for trial in range(8):
        cos_h = [pythag[(trial + k) % len(pythag)][0] for k in range(64)]
        sin_h = [pythag[(trial + k) % len(pythag)][1] for k in range(64)]
        # Verify exact orthogonality c^2 + s^2 == 1
        for c, s in zip(cos_h, sin_h):
            _require(c * c + s * s == Fraction(1, 1), "Non-unit exact rotation pair")
        x_q = [Fraction(rng_q.randint(-50, 50), 7) for _ in range(128)]
        b_q = [Fraction(rng_q.randint(-320, 320), 1) for _ in range(128)]
        xb_q = [a + b for a, b in zip(x_q, b_q)]
        lhs = _apply_rope_exact_q(xb_q, cos_h, sin_h)
        rhs_x = _apply_rope_exact_q(x_q, cos_h, sin_h)
        rhs_b = _apply_rope_exact_q(b_q, cos_h, sin_h)
        for a, bx, bb in zip(lhs, rhs_x, rhs_b):
            err = abs(a - (bx + bb))
            if err > max_q_err:
                max_q_err = err
    _require(max_q_err == Fraction(0, 1), f"Exact Q RoPE linearity failed: {max_q_err}")

    # Also verify FP64 RoPE linearity with real Qwen2.5 theta=1e6 frequencies & b_k ~ 316
    inv_freq_f64 = [1.0 / (QWEN2_ROPE_THETA ** (float(2 * k) / float(QWEN2_HEAD_DIM))) for k in range(64)]
    max_f64_err = 0.0
    for pos_t in (0, 1, 4, 17, 512, 2047):
        cos_f = [math.cos(pos_t * f) for f in inv_freq_f64]
        sin_f = [math.sin(pos_t * f) for f in inv_freq_f64]
        xf = [rng_q.uniform(-10.0, 10.0) for _ in range(128)]
        bf = [rng_q.uniform(-316.0, 316.0) for _ in range(128)]
        for i in range(64):
            c, s = cos_f[i], sin_f[i]
            lhs1 = (xf[i] + bf[i]) * c - (xf[i + 64] + bf[i + 64]) * s
            rhs1 = (xf[i] * c - xf[i + 64] * s) + (bf[i] * c - bf[i + 64] * s)
            lhs2 = (xf[i + 64] + bf[i + 64]) * c + (xf[i] + bf[i]) * s
            rhs2 = (xf[i + 64] * c + xf[i] * s) + (bf[i + 64] * c + bf[i] * s)
            max_f64_err = max(max_f64_err, abs(lhs1 - rhs1), abs(lhs2 - rhs2))
    _require(max_f64_err < 1e-11, f"FP64 RoPE linearity drift too high: {max_f64_err}")

    # 2. Verify SLOANE_HAD_16_3_INT matches HAD163_ROW_NEG_MASKS verbatim
    for r in range(16):
        mask = HAD163_ROW_NEG_MASKS[r]
        for c in range(16):
            expected = -1 if ((mask >> c) & 1) else 1
            _require(SLOANE_HAD_16_3_INT[r][c] == expected, f"Had.16.3 mask mismatch at ({r},{c})")

    # 3. Verify exact integer orthogonality of H_8, H_16, and Sloane Had.16.3
    for label, mat, dim in (
        ("SYLVESTER_H8", SYLVESTER_H8_INT, 8),
        ("SYLVESTER_H16", SYLVESTER_H16_INT, 16),
        ("SLOANE_HAD_16_3", SLOANE_HAD_16_3_INT, 16),
    ):
        _require(len(mat) == dim and all(len(row) == dim for row in mat), f"Bad shape for {label}")
        for r in range(dim):
            for c in range(dim):
                v = mat[r][c]
                _require(v == 1 or v == -1, f"Non +-1 entry in {label}")
        for i in range(dim):
            for j in range(dim):
                dot_rr = sum(mat[i][k] * mat[j][k] for k in range(dim))
                dot_cc = sum(mat[k][i] * mat[k][j] for k in range(dim))
                tgt = dim if i == j else 0
                _require(dot_rr == tgt and dot_cc == tgt, f"Orthogonality failed for {label} at ({i},{j})")

    # 4. Verify exact 128D integer lift M = (H_8 x Had.16.3) * D_128 * (I_8 x H_16): M M^T = 2048 * I_128
    d128 = make_rademacher_diag(d_seed, 128)
    _require(len(d128) == 128 and all(x in (-1, 1) for x in d128), "Invalid D_128")
    m128: list[list[int]] = [[0] * 128 for _ in range(128)]
    for c8 in range(8):
        off = c8 * 16
        blk = [
            [
                sum(SLOANE_HAD_16_3_INT[r16][k] * d128[off + k] * SYLVESTER_H16_INT[k][c16] for k in range(16))
                for c16 in range(16)
            ]
            for r16 in range(16)
        ]
        for r8 in range(8):
            h8_val = SYLVESTER_H8_INT[r8][c8]
            r_off = r8 * 16
            for r16 in range(16):
                row_dst = m128[r_off + r16]
                row_src = blk[r16]
                for c16 in range(16):
                    row_dst[off + c16] = h8_val * row_src[c16]

    for i in range(128):
        ri = m128[i]
        diag_dot = sum(x * x for x in ri)
        _require(diag_dot == 2048, f"128D Had.16.3 norm mismatch at row {i}: {diag_dot}")
        for j in range(i + 1, 128):
            rj = m128[j]
            off_dot = sum(a * b for a, b in zip(ri, rj))
            _require(off_dot == 0, f"128D Had.16.3 non-orthogonal rows ({i},{j}): {off_dot}")

    # 5. Verify lossless 4 x 2-bit -> uint8 bit-packing across all 256 possible 4-tuples
    for b_val in range(256):
        q0 = b_val & 3
        q1 = (b_val >> 2) & 3
        q2 = (b_val >> 4) & 3
        q3 = (b_val >> 6) & 3
        repacked = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)
        _require(repacked == b_val, f"2-bit pack round-trip failed at {b_val}")

    # 6. Exact Fraction bpw accounting (body, k_bias=0 bpw, 4-tok sink at L=2048)
    body_bpw_q = Fraction(128 * 2 + 8, 128)
    body_comp_q = Fraction(16, 1) / body_bpw_q
    _require(body_bpw_q == Fraction(33, 16), f"Unexpected body bpw: {body_bpw_q}")
    _require(body_comp_q == Fraction(256, 33), f"Unexpected body compression: {body_comp_q}")

    body_toks = int(ref_ctx_len) - int(sink_tokens)
    sink_bytes = int(sink_tokens) * 256
    body_bytes = body_toks * 33
    total_bytes_l2048 = sink_bytes + body_bytes
    bf16_bytes_l2048 = int(ref_ctx_len) * 256
    sink4_bpw_q = Fraction(int(sink_tokens) * 16 + body_toks * body_bpw_q, int(ref_ctx_len))
    sink4_overhead_q = sink4_bpw_q - body_bpw_q
    sink4_comp_q = Fraction(bf16_bytes_l2048, total_bytes_l2048)
    _require(sink4_bpw_q == Fraction(17119, 8192), f"Unexpected sink4 bpw: {sink4_bpw_q}")
    _require(total_bytes_l2048 == 68476, f"Unexpected L=2048 bytes/head: {total_bytes_l2048}")
    _require(sink4_comp_q == Fraction(131072, 17119), f"Unexpected sink4 comp: {sink4_comp_q}")

    return {
        "rope_linearity_exact_q_max_err": "0",
        "rope_linearity_f64_max_err": max_f64_err,
        "k_bias_extra_bpw": 0.0,
        "had163_int_ortho_exact": True,
        "h16_int_ortho_exact": True,
        "h8_int_ortho_exact": True,
        "had163_128d_int_ortho_2048_exact": True,
        "pack_2bit_all_256_roundtrip_exact": True,
        "body_bpw_fraction": f"{body_bpw_q.numerator}/{body_bpw_q.denominator}",
        "body_bpw_float": float(body_bpw_q),
        "body_compression_float": float(body_comp_q),
        "sink4_l2048_overhead_bpw_fraction": f"{sink4_overhead_q.numerator}/{sink4_overhead_q.denominator}",
        "sink4_l2048_overhead_bpw_float": float(sink4_overhead_q),
        "sink4_l2048_bpw_fraction": f"{sink4_bpw_q.numerator}/{sink4_bpw_q.denominator}",
        "sink4_l2048_bpw_float": float(sink4_bpw_q),
        "sink4_l2048_bytes_per_head": total_bytes_l2048,
        "bf16_l2048_bytes_per_head": bf16_bytes_l2048,
        "sink4_l2048_compression_fraction": f"{sink4_comp_q.numerator}/{sink4_comp_q.denominator}",
        "sink4_l2048_compression_float": float(sink4_comp_q),
    }


def exact_mcnemar_one_sided_gt(a_bits: Sequence[int], b_bits: Sequence[int]) -> dict[str, Any]:
    """Exact one-sided McNemar binomial test for H1: P(A=1,B=0) > P(A=0,B=1)."""
    _require(len(a_bits) == len(b_bits) and len(a_bits) > 0, "Mismatched binary outcome lengths")
    n = len(a_bits)
    b_cnt = 0
    c_cnt = 0
    for a, b in zip(a_bits, b_bits):
        ai = _require_strict_int(a, "mcnemar_a")
        bi = _require_strict_int(b, "mcnemar_b")
        _require(ai in (0, 1) and bi in (0, 1), "Non-binary McNemar value")
        if ai == 1 and bi == 0:
            b_cnt += 1
        elif ai == 0 and bi == 1:
            c_cnt += 1
    n_disc = b_cnt + c_cnt
    if n_disc == 0:
        p_val = 1.0
    else:
        tail = sum(math.comb(n_disc, k) for k in range(b_cnt, n_disc + 1))
        p_val = float(Fraction(tail, 1 << n_disc))
    mean_a = sum(_require_strict_int(x, "mcnemar_a") for x in a_bits) / float(n)
    mean_b = sum(_require_strict_int(x, "mcnemar_b") for x in b_bits) / float(n)
    return {
        "n": n,
        "b_a_wins": b_cnt,
        "c_b_wins": c_cnt,
        "n_discordant": n_disc,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_delta": mean_a - mean_b,
        "p_one_sided": _require_finite(p_val, "mcnemar_p"),
    }


def paired_sign_flip_p(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    seed: int,
    n_perm: int = 10000,
) -> dict[str, Any]:
    """Deterministic one-sided paired sign-flip permutation test for mean(A - B) > 0."""
    _require(len(a_vals) == len(b_vals) and len(a_vals) > 0, "Mismatched paired lengths")
    diffs = [_require_finite(a, "perm_a") - _require_finite(b, "perm_b") for a, b in zip(a_vals, b_vals)]
    obs_sum = sum(diffs)
    n = len(diffs)
    nz = [d for d in diffs if d != 0.0]
    rng = random.Random(int(seed))
    ge_cnt = 0
    for _ in range(int(n_perm)):
        s = 0.0
        for d in nz:
            if rng.getrandbits(1):
                s += d
            else:
                s -= d
        if s >= obs_sum - 1e-12:
            ge_cnt += 1
    p_val = float(ge_cnt + 1) / float(int(n_perm) + 1)
    return {
        "n": n,
        "n_nonzero": len(nz),
        "mean_a": sum(float(x) for x in a_vals) / float(n),
        "mean_b": sum(float(x) for x in b_vals) / float(n),
        "mean_delta": obs_sum / float(n),
        "n_perm": int(n_perm),
        "seed": int(seed),
        "p_one_sided": _require_finite(p_val, "perm_p"),
    }


# ---------------------------------------------------------------------------
# Live NVML Energy Telemetry Monitor
# ---------------------------------------------------------------------------

class NvmlEnergyMonitor:
    """100 Hz live NVML sampler whose summary() is safely called strictly after __exit__."""

    def __init__(self, device_index: int = 0, sample_hz: float = 100.0) -> None:
        self.device_index = int(device_index)
        self.sample_hz = float(sample_hz)
        _require(math.isfinite(self.sample_hz) and self.sample_hz > 0.0, "NVML sample_hz must be > 0")
        self.samples_mw: list[int] = []
        self.temps_c: list[int] = []
        self.t_start: float | None = None
        self.t_end: float | None = None
        self._stop = False
        self._thread: Any = None
        self._lib: Any = None
        self._handle = ctypes.c_void_p()
        self._exited = False
        self._lock = threading.Lock()

    def __enter__(self) -> "NvmlEnergyMonitor":
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError:
            lib = ctypes.CDLL("/usr/lib/libnvidia-ml.so.1")
        _require(lib.nvmlInit_v2() == 0, "nvmlInit_v2 failed")
        rc = lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(self.device_index), ctypes.byref(self._handle))
        if rc != 0:
            lib.nvmlShutdown()
            raise GateFailureError("nvmlDeviceGetHandleByIndex_v2 failed")
        self._lib = lib
        self._stop = False
        with self._lock:
            self.samples_mw.clear()
            self.temps_c.clear()
        self._exited = False
        self.t_start = time.monotonic()

        def _poll() -> None:
            pw = ctypes.c_uint()
            tp = ctypes.c_uint()
            period = 1.0 / self.sample_hz
            while not self._stop:
                if lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pw)) == 0:
                    with self._lock:
                        self.samples_mw.append(int(pw.value))
                if lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(0), ctypes.byref(tp)) == 0:
                    with self._lock:
                        self.temps_c.append(int(tp.value))
                time.sleep(period)

        self._thread = threading.Thread(target=_poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop = True
        if self._thread is not None:
            deadline = time.monotonic() + 5.0
            while self._thread.is_alive() and time.monotonic() < deadline:
                self._thread.join(timeout=min(0.5, max(0.0, deadline - time.monotonic())))
            _require(not self._thread.is_alive(), "NVML poller thread hung prior to nvmlShutdown")
        self.t_end = time.monotonic()
        if self._lib is not None:
            self._lib.nvmlShutdown()
        self._exited = True

    def summary(self, tokens: int) -> dict[str, Any]:
        _require(self._exited, "NvmlEnergyMonitor.summary() must run strictly AFTER __exit__")
        _require(self.t_start is not None and self.t_end is not None, "Missing NVML timestamps")
        tok = _require_strict_int(tokens, "nvml_tokens")
        _require(tok > 0, f"NVML tokens must be > 0, got {tok}")
        dur = float(self.t_end - self.t_start)
        _require(dur > 0.0, f"NVML duration must be > 0, got {dur}")
        with self._lock:
            samples = list(self.samples_mw)
            temps = list(self.temps_c)
        n_samp = len(samples)
        _require(n_samp >= 1, "Zero NVML samples captured")
        _require(len(temps) >= 1, "Zero NVML temperature samples captured")
        avg_w = (sum(samples) / float(n_samp)) * 1e-3
        energy_j = avg_w * dur
        peak_t = float(max(temps))
        mean_t = float(sum(temps) / float(len(temps)))
        return {
            "provenance_tag": "UNCONTROLLED_LAPTOP_NOT_CLAIMED",
            "disclaimer": NVML_DISCLAIMER,
            "duration_s": dur,
            "tokens_processed": tok,
            "nvml_samples": n_samp,
            "nvml_hz": float(n_samp) / dur,
            "nvml_avg_power_w": avg_w,
            "energy_j_total": energy_j,
            "energy_j_per_tok": energy_j / float(tok),
            "energy_tok_per_j": float(tok) / max(energy_j, 1e-12),
            "energy_wh_run": energy_j / 3600.0,
            "gpu_temp_c": peak_t,
            "gpu_temp_mean_c": mean_t,
        }


# ---------------------------------------------------------------------------
# SafeTensors Reader & Exact .slqw v2 Dequant Loader (from Track S210/S219)
# ---------------------------------------------------------------------------

class SafeTensorsPreReader:
    """Zero-load pread safetensors reader resolving HF snapshot->blob safely."""

    def __init__(self, sf_path: Path) -> None:
        self.path = _resolve_hf_blob_regular(sf_path)
        self.fd = _open_regular_nofollow(self.path, os.O_RDONLY)
        try:
            hdr_len_b = os.pread(self.fd, 8, 0)
            _require(len(hdr_len_b) == 8, "Truncated safetensors header length")
            self.hlen = int(struct.unpack("<Q", hdr_len_b)[0])
            _require(0 < self.hlen <= MAX_SAFETENSORS_HDR_BYTES, "Invalid safetensors header size")
            self.hbytes = os.pread(self.fd, self.hlen, 8)
            _require(len(self.hbytes) == self.hlen, "Truncated safetensors header JSON")
            self.header = parse_json_bytes_strict(self.hbytes, "safetensors_header")
            self.data_base = 8 + self.hlen
            self.file_bytes = int(os.fstat(self.fd).st_size)
            self.header_sha256 = _sha256_bytes(self.hbytes)
        except Exception:
            os.close(self.fd)
            self.fd = -1
            raise

    def __enter__(self) -> "SafeTensorsPreReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def get_tensor(self, name: str) -> Any:
        import numpy as np
        import torch

        _require(name in self.header, f"Missing tensor {name} in safetensors header")
        meta = self.header[name]
        _require(isinstance(meta, dict), f"Bad metadata for {name}")
        _require(meta.get("dtype") == "BF16", f"Expected BF16 tensor for {name}, got {meta.get('dtype')}")
        shape_raw = meta.get("shape")
        _require(isinstance(shape_raw, list) and len(shape_raw) >= 1, f"Invalid shape for {name}")
        shape = [_require_strict_int(d, f"{name}.shape") for d in shape_raw]
        _require(all(d > 0 for d in shape), f"Non-positive shape dim for {name}: {shape}")
        offsets = meta.get("data_offsets")
        _require(isinstance(offsets, list) and len(offsets) == 2, f"Invalid data_offsets for {name}")
        off0 = _require_strict_int(offsets[0], f"{name}.offset0")
        off1 = _require_strict_int(offsets[1], f"{name}.offset1")
        nbytes = off1 - off0
        _require(off0 >= 0 and nbytes > 0 and self.data_base + off1 <= self.file_bytes, f"Invalid offsets for {name}")
        _require(nbytes == math.prod(shape) * 2, f"Shape/bytes mismatch for {name}: {nbytes} vs {math.prod(shape) * 2}")
        raw = bytearray(nbytes)
        mv = memoryview(raw)
        got = 0
        while got < nbytes:
            chunk = os.pread(self.fd, min(nbytes - got, 16 << 20), self.data_base + off0 + got)
            _require(bool(chunk), f"Short pread on {name}")
            mv[got : got + len(chunk)] = chunk
            got += len(chunk)
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(tuple(shape))
        return torch.from_numpy(arr.copy()).view(torch.bfloat16)


def had163_matrix_q() -> list[list[Fraction]]:
    scale = Fraction(1, 4)
    return [[(-scale if ((HAD163_ROW_NEG_MASKS[r] >> c) & 1) else scale) for c in range(16)] for r in range(16)]


def _rot_matrix_torch(device: Any, dtype: Any) -> Any:
    import torch

    f_mat = [[float(x) for x in row] for row in had163_matrix_q()]
    return torch.tensor(f_mat, device=device, dtype=dtype)


def unrotate_last_dim(x_rot: Any, rot_mat: Any) -> Any:
    orig_shape = x_rot.shape
    k = int(orig_shape[-1])
    _require(k % 16 == 0, f"Dimension {k} must be multiple of 16")
    return (x_rot.reshape(-1, k // 16, 16) @ rot_mat).reshape(orig_shape)


def _compute_slqw_header_crc32(hdr_bytes: bytes) -> int:
    _require(len(hdr_bytes) == 128, "SLQW header must be 128 bytes")
    return zlib.crc32(hdr_bytes[104:128], zlib.crc32(hdr_bytes[:100], 0)) & 0xFFFFFFFF


def inspect_slqw_v2_header(slqw_path: Path, *, verify_payload_crc: bool = False) -> dict[str, Any]:
    fd = _open_regular_nofollow(slqw_path, os.O_RDONLY)
    try:
        st_size = int(os.fstat(fd).st_size)
        _require(st_size >= 128, "Truncated .slqw file")
        hdr_bytes = os.pread(fd, 128, 0)
        _require(len(hdr_bytes) == 128, "Short .slqw header read")
        hdr = struct.unpack("<12I4Q2f10I", hdr_bytes)
        (
            magic, version, num_layers, hidden_size, interm_size, vocab_size,
            num_attn_heads, num_kv_heads, head_dim, num_linears, rot_mode, flags,
            total_u4, total_mx, total_nb, total_payload_bytes,
            _rms_eps, _rope_theta, _iris_step, _iris_full,
            payload_crc, hdr_crc,
        ) = hdr[:22]
        _require(magic == SLQW_MAGIC and version == SLQW_VERSION_V2, f"Bad SLQW magic/version: 0x{magic:08x}/{version}")
        _require(
            num_layers == QWEN2_NUM_LAYERS
            and hidden_size == QWEN2_HIDDEN_SIZE
            and interm_size == QWEN2_INTERM_SIZE
            and vocab_size == QWEN2_VOCAB_SIZE
            and num_attn_heads == QWEN2_NUM_ATTN_HEADS
            and num_kv_heads == QWEN2_NUM_KV_HEADS
            and head_dim == QWEN2_HEAD_DIM
            and num_linears == QWEN2_TOTAL_LINEARS,
            "SLQW geometry mismatch",
        )
        _require(rot_mode == 1 and flags == 1, f"Expected rot_mode=1/flags=1, got {rot_mode}/{flags}")
        _require(math.isfinite(_rms_eps) and abs(_rms_eps - QWEN2_RMS_NORM_EPS) < 1e-9, f"Bad SLQW rms_eps: {_rms_eps}")
        _require(math.isfinite(_rope_theta) and abs(_rope_theta - QWEN2_ROPE_THETA) < 1e-3, f"Bad SLQW rope_theta: {_rope_theta}")
        calc_hdr_crc = _compute_slqw_header_crc32(hdr_bytes)
        _require(hdr_crc == calc_hdr_crc, f"SLQW header CRC mismatch: 0x{hdr_crc:08x} != 0x{calc_hdr_crc:08x}")
        meta_bytes = QWEN2_TOTAL_LINEARS * 32 + QWEN2_NUM_LAYERS * 88 + (QWEN2_HEAD_DIM // 2) * 4 + total_nb * 4
        expected_payload = meta_bytes + total_u4 * 18 + total_mx * 33
        _require(total_payload_bytes == expected_payload, f"SLQW payload mismatch: {total_payload_bytes} != {expected_payload}")
        _require(st_size == 128 + expected_payload, f"SLQW byte size mismatch: {st_size} != {128 + expected_payload}")
        info: dict[str, Any] = {
            "bytes": st_size,
            "rot_mode": int(rot_mode),
            "total_u4_groups": int(total_u4),
            "total_mxfp8_groups": int(total_mx),
            "total_nb_f32": int(total_nb),
            "header_crc32": f"0x{hdr_crc:08x}",
            "payload_crc32": f"0x{payload_crc:08x}",
        }
        if verify_payload_crc:
            h = hashlib.sha256()
            h.update(hdr_bytes)
            crc = 0
            pos = 128
            while pos < st_size:
                chunk = os.pread(fd, min(4 << 20, st_size - pos), pos)
                _require(bool(chunk), "Short read during SLQW CRC check")
                h.update(chunk)
                crc = zlib.crc32(chunk, crc)
                pos += len(chunk)
            _require((crc & 0xFFFFFFFF) == payload_crc, "SLQW payload CRC32 mismatch")
            info["sha256"] = h.hexdigest()
        return info
    finally:
        os.close(fd)


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    buf = bytearray(size)
    mv = memoryview(buf)
    got = 0
    while got < size:
        chunk = os.pread(fd, size - got, offset + got)
        _require(bool(chunk), f"Short pread at offset={offset + got}")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def _dequant_slqw_linear(
    fd: int,
    u4_base: int,
    sc_base: int,
    mx_w_base: int,
    mx_s_base: int,
    desc: tuple[Any, ...],
    rot_h163: Any,
    dev: Any,
) -> Any:
    import numpy as np
    import torch

    _, _, qfmt, out_f, in_f, _, goff = desc
    _require(out_f > 0 and in_f > 0 and in_f % 32 == 0 and goff >= 0, f"Invalid SLQW linear descriptor: {desc}")
    n_grp = (out_f * in_f) // 32
    if qfmt == SLQW_FMT_MXFP8_G32:
        e4m3_np = np.frombuffer(_pread_exact(fd, out_f * in_f, mx_w_base + goff * 32), dtype=np.uint8).copy()
        ue8m0_np = np.frombuffer(_pread_exact(fd, n_grp, mx_s_base + goff), dtype=np.uint8).copy()
        _require(not bool(np.any(ue8m0_np == 0xFF)), "SLQW MXFP8 NaN sentinel (0xFF) in ue8m0 scale")
        q_t = torch.from_numpy(e4m3_np).to(dev).view(torch.float8_e4m3fn).to(torch.float32).reshape(out_f, in_f // 32, 32)
        s_t = torch.pow(2.0, torch.from_numpy(ue8m0_np).to(dev).to(torch.int32) - 127).reshape(out_f, in_f // 32, 1)
        out = (q_t * s_t).reshape(out_f, in_f).to(torch.bfloat16)
        _require(bool(torch.isfinite(out).all().item()), "Non-finite MXFP8 dequant output in SLQW")
        del q_t, s_t
        return out

    _require(qfmt == SLQW_FMT_U1_G32, f"Unsupported SLQW quant format: {qfmt}")
    u4_np = np.frombuffer(_pread_exact(fd, n_grp * 16, u4_base + goff * 16), dtype=np.uint8).reshape(out_f, in_f // 32, 4, 4).copy()
    sc_np = np.frombuffer(_pread_exact(fd, n_grp * 2, sc_base + goff * 2), dtype=np.uint16).copy()
    sc_f16 = sc_np.view(np.float16)
    _require(bool(np.all(np.isfinite(sc_f16))), "Non-finite FP16 scale in SLQW U1")
    u_t = torch.from_numpy(u4_np).to(dev)
    lo = ((u_t & 0xF).to(torch.int16) ^ 8) - 8
    hi = (((u_t >> 4) & 0xF).to(torch.int16) ^ 8) - 8
    q_i8 = torch.stack((lo, hi), dim=-1).reshape(out_f, in_f // 32, 32).to(torch.float32)
    sc_t = torch.from_numpy(sc_f16).to(dev).to(torch.float32).reshape(out_f, in_f // 32, 1)
    out = unrotate_last_dim((q_i8 * sc_t).reshape(out_f, in_f), rot_h163).to(torch.bfloat16)
    _require(bool(torch.isfinite(out).all().item()), "Non-finite U1 dequant output in SLQW")
    del u_t, lo, hi, q_i8, sc_t
    return out


def build_qwen2_rope_inv_freq(head_dim: int = QWEN2_HEAD_DIM, theta: float = QWEN2_ROPE_THETA) -> Any:
    import torch

    idx = torch.arange(0, head_dim, 2, dtype=torch.float32)
    return 1.0 / (float(theta) ** (idx / float(head_dim)))


def _load_bf16_layer_from_sf(sf: SafeTensorsPreReader, l_idx: int, dev: Any) -> dict[str, Any]:
    pfx = f"model.layers.{l_idx}"
    return {
        "in_nw": sf.get_tensor(f"{pfx}.input_layernorm.weight").to(dev),
        "pa_nw": sf.get_tensor(f"{pfx}.post_attention_layernorm.weight").to(dev),
        "q_proj": sf.get_tensor(f"{pfx}.self_attn.q_proj.weight").to(dev),
        "q_bias": sf.get_tensor(f"{pfx}.self_attn.q_proj.bias").to(dev),
        "k_proj": sf.get_tensor(f"{pfx}.self_attn.k_proj.weight").to(dev),
        "k_bias": sf.get_tensor(f"{pfx}.self_attn.k_proj.bias").to(dev),
        "v_proj": sf.get_tensor(f"{pfx}.self_attn.v_proj.weight").to(dev),
        "v_bias": sf.get_tensor(f"{pfx}.self_attn.v_proj.bias").to(dev),
        "o_proj": sf.get_tensor(f"{pfx}.self_attn.o_proj.weight").to(dev),
        "gate_proj": sf.get_tensor(f"{pfx}.mlp.gate_proj.weight").to(dev),
        "up_proj": sf.get_tensor(f"{pfx}.mlp.up_proj.weight").to(dev),
        "down_proj": sf.get_tensor(f"{pfx}.mlp.down_proj.weight").to(dev),
    }


def load_all_bf16_weights(sf_path: Path, dev: Any, prereg: dict[str, Any]) -> dict[str, Any]:
    with SafeTensorsPreReader(sf_path) as sf:
        _require(sf.file_bytes == int(prereg["safetensors_bytes"]), f"Safetensors bytes mismatch: {sf.file_bytes}")
        _require(sf.header_sha256 == str(prereg["safetensors_header_sha256"]), "Safetensors header sha256 mismatch")
        w_emb = sf.get_tensor("model.embed_tokens.weight").to(dev)
        final_nw = sf.get_tensor("model.norm.weight").to(dev)
        layers = [_load_bf16_layer_from_sf(sf, l_i, dev) for l_i in range(QWEN2_NUM_LAYERS)]
        inv_freq = build_qwen2_rope_inv_freq().to(dev)
        return {"w_emb": w_emb, "final_nw": final_nw, "layers": layers, "inv_freq": inv_freq, "hdr_sha": sf.header_sha256}


def load_all_slqw_weights(slqw_path: Path, dev: Any, prereg: dict[str, Any]) -> dict[str, Any]:
    import torch

    slqw_info = inspect_slqw_v2_header(slqw_path, verify_payload_crc=True)
    _require(int(slqw_info["bytes"]) == int(prereg["siliqwen2_slqw_bytes"]), "SLQW byte size mismatch")
    _require(str(slqw_info["sha256"]) == str(prereg["siliqwen2_slqw_sha256"]), "SLQW sha256 mismatch")
    rot_h163 = _rot_matrix_torch(dev, torch.float32)
    fd = _open_regular_nofollow(slqw_path, os.O_RDONLY)
    try:
        hdr = struct.unpack("<12I4Q2f10I", _pread_exact(fd, 128, 0))
        num_linears, total_u4, total_mx, total_nb = hdr[9], hdr[12], hdr[13], hdr[14]
        off = 128
        lin_raw = _pread_exact(fd, num_linears * 32, off)
        off += num_linears * 32
        linears = [struct.unpack_from("<6IQ", lin_raw, i * 32) for i in range(num_linears)]
        for desc in linears:
            _, _, qfmt, out_f, in_f, _, goff = desc
            _require(out_f > 0 and in_f > 0 and in_f % 32 == 0 and goff >= 0, f"Bad SLQW linear descriptor: {desc}")
            n_grp = (out_f * in_f) // 32
            if qfmt == SLQW_FMT_MXFP8_G32:
                _require(goff + n_grp <= total_mx, f"SLQW MXFP8 offset OOB: {goff + n_grp} > {total_mx}")
            elif qfmt == SLQW_FMT_U1_G32:
                _require(goff + n_grp <= total_u4, f"SLQW U1 offset OOB: {goff + n_grp} > {total_u4}")
            else:
                raise GateFailureError(f"Unsupported SLQW quant format: {qfmt}")

        lay_raw = _pread_exact(fd, QWEN2_NUM_LAYERS * 88, off)
        off += QWEN2_NUM_LAYERS * 88
        layers_meta = [struct.unpack_from("<10I6Q", lay_raw, i * 88) for i in range(QWEN2_NUM_LAYERS)]
        _require(total_nb >= QWEN2_HIDDEN_SIZE, f"SLQW total_nb too small: {total_nb}")
        for l_idx, lay in enumerate(layers_meta):
            for k in range(2, 9):
                _require(0 <= lay[k] < num_linears, f"SLQW layer {l_idx} linear index OOB: {lay[k]}")
            _require(lay[10] + QWEN2_HIDDEN_SIZE <= total_nb, f"SLQW layer {l_idx} in_nw OOB")
            _require(lay[11] + QWEN2_HIDDEN_SIZE <= total_nb, f"SLQW layer {l_idx} pa_nw OOB")
            _require(lay[12] + QWEN2_Q_DIM <= total_nb, f"SLQW layer {l_idx} q_bias OOB")
            _require(lay[13] + QWEN2_KV_DIM <= total_nb, f"SLQW layer {l_idx} k_bias OOB")
            _require(lay[14] + QWEN2_KV_DIM <= total_nb, f"SLQW layer {l_idx} v_bias OOB")

        inv_bytes = (QWEN2_HEAD_DIM // 2) * 4
        inv_freq_cpu = torch.frombuffer(bytearray(_pread_exact(fd, inv_bytes, off)), dtype=torch.float32)
        _require(
            float((inv_freq_cpu - build_qwen2_rope_inv_freq()).abs().max().item()) < 1e-6,
            "SLQW inv_freq mismatch vs Qwen2.5 theta=1e6",
        )
        inv_freq = inv_freq_cpu.to(dev)
        off += inv_bytes
        nb_bytes = total_nb * 4
        nb_f32 = torch.frombuffer(bytearray(_pread_exact(fd, nb_bytes, off)), dtype=torch.float32).to(dev)
        off += nb_bytes

        u4_base = off
        sc_base = u4_base + total_u4 * 16
        mx_w_base = sc_base + total_u4 * 2
        mx_s_base = mx_w_base + total_mx * 32

        w_emb = _dequant_slqw_linear(fd, u4_base, sc_base, mx_w_base, mx_s_base, linears[QWEN2_LAYER_LINEARS], rot_h163, dev)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        layers: list[dict[str, Any]] = []
        for l_idx in range(QWEN2_NUM_LAYERS):
            lay = layers_meta[l_idx]
            layers.append(
                {
                    "in_nw": nb_f32[lay[10] : lay[10] + QWEN2_HIDDEN_SIZE].to(torch.bfloat16),
                    "pa_nw": nb_f32[lay[11] : lay[11] + QWEN2_HIDDEN_SIZE].to(torch.bfloat16),
                    "q_bias": nb_f32[lay[12] : lay[12] + QWEN2_Q_DIM].to(torch.bfloat16),
                    "k_bias": nb_f32[lay[13] : lay[13] + QWEN2_KV_DIM].to(torch.bfloat16),
                    "v_bias": nb_f32[lay[14] : lay[14] + QWEN2_KV_DIM].to(torch.bfloat16),
                    "q_proj": _dequant_slqw_linear(fd, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[2]], rot_h163, dev),
                    "k_proj": _dequant_slqw_linear(fd, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[3]], rot_h163, dev),
                    "v_proj": _dequant_slqw_linear(fd, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[4]], rot_h163, dev),
                    "o_proj": _dequant_slqw_linear(fd, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[5]], rot_h163, dev),
                    "gate_proj": _dequant_slqw_linear(fd, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[6]], rot_h163, dev),
                    "up_proj": _dequant_slqw_linear(fd, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[7]], rot_h163, dev),
                    "down_proj": _dequant_slqw_linear(fd, u4_base, sc_base, mx_w_base, mx_s_base, linears[lay[8]], rot_h163, dev),
                }
            )
        final_nw = nb_f32[total_nb - QWEN2_HIDDEN_SIZE :].to(torch.bfloat16)
        del rot_h163, nb_f32
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return {"w_emb": w_emb, "final_nw": final_nw, "layers": layers, "inv_freq": inv_freq, "slqw_info": slqw_info}
    finally:
        os.close(fd)


def release_model_weights(weights: dict[str, Any], dev: Any) -> int:
    import torch

    weights.clear()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        return int(torch.cuda.memory_allocated(dev))
    return 0


# ---------------------------------------------------------------------------
# 128-D Hadamard / Sloane Had.16.3 * D * H_16 + Exact 0-bpw k_bias + 4-Tok Sink
# ---------------------------------------------------------------------------

ARM_CONFIG_TABLE: dict[str, dict[str, Any]] = {
    "bf16_kv": {"mode": "bf16", "rot": "none", "k_bias_sep": False, "sink_tokens": 0, "bias_sign": 1.0},
    "s219_had163_raw": {"mode": "kv_2bit", "rot": "had163_rht", "k_bias_sep": False, "sink_tokens": 0, "bias_sign": 1.0},
    "ablation_a_had163_kbias_only": {"mode": "kv_2bit", "rot": "had163_rht", "k_bias_sep": True, "sink_tokens": 0, "bias_sign": 1.0},
    "ablation_b_had163_sink4_only": {"mode": "kv_2bit", "rot": "had163_rht", "k_bias_sep": False, "sink_tokens": 4, "bias_sign": 1.0},
    "unrot_kbias_sink4": {"mode": "kv_2bit", "rot": "unrot", "k_bias_sep": True, "sink_tokens": 4, "bias_sign": 1.0},
    "sylvester_rht_kbias_sink4": {"mode": "kv_2bit", "rot": "sylvester_rht", "k_bias_sep": True, "sink_tokens": 4, "bias_sign": 1.0},
    "had163_kbias_sink4": {"mode": "kv_2bit", "rot": "had163_rht", "k_bias_sep": True, "sink_tokens": 4, "bias_sign": 1.0},
    "r5_decoy_kbias_sink4": {"mode": "kv_2bit", "rot": "r5_decoy", "k_bias_sep": True, "sink_tokens": 4, "bias_sign": -1.0},
    "slqw_bf16_kv": {"mode": "bf16", "rot": "none", "k_bias_sep": False, "sink_tokens": 0, "bias_sign": 1.0},
    "slqw_unrot_kbias_sink4": {"mode": "kv_2bit", "rot": "unrot", "k_bias_sep": True, "sink_tokens": 4, "bias_sign": 1.0},
    "slqw_had163_kbias_sink4": {"mode": "kv_2bit", "rot": "had163_rht", "k_bias_sep": True, "sink_tokens": 4, "bias_sign": 1.0},
    # Diagnostic reference operator for Walsh-coherent stress probe
    "sylvester_h128_ref": {"mode": "kv_2bit", "rot": "sylvester_h128", "k_bias_sep": True, "sink_tokens": 4, "bias_sign": 1.0},
}


def _build_base_hadamard_tensors_f64() -> tuple[Any, Any, Any, Any, Any]:
    import torch

    h8 = torch.tensor(SYLVESTER_H8_INT, dtype=torch.float64) / math.sqrt(8.0)
    h16 = torch.tensor(SYLVESTER_H16_INT, dtype=torch.float64) / 4.0
    had163 = torch.tensor(SLOANE_HAD_16_3_INT, dtype=torch.float64) / 4.0
    h128 = torch.kron(h8, h16)
    outer_had163_128 = torch.kron(h8, had163)
    inner_blk_h16 = torch.kron(torch.eye(8, dtype=torch.float64), h16)
    return h128, outer_had163_128, inner_blk_h16, h8, h16


def build_arm_kv_spec(
    arm_name: str,
    *,
    num_layers: int,
    dev: Any,
    d_seed_base: int,
    r5_seed: int,
    lloyd_init: Sequence[float],
    opt_scale_iters: int = 2,
) -> dict[str, Any]:
    """Construct exact per-layer K/V rotation operators, k_bias_sep, sink_tokens & 2-bit spec."""
    import torch

    _require(arm_name in ARM_CONFIG_TABLE, f"Unknown arm_name: {arm_name}")
    acfg = ARM_CONFIG_TABLE[arm_name]
    if acfg["mode"] == "bf16":
        return {
            "arm_name": arm_name,
            "mode": "bf16",
            "rot": "none",
            "k_bias_sep": False,
            "sink_tokens": 0,
            "bias_sign": 1.0,
            "quant_calls": 0,
        }

    rot_kind = str(acfg["rot"])
    h128, outer_had163_128, inner_blk_h16, _, _ = _build_base_hadamard_tensors_f64()
    eye128 = torch.eye(128, dtype=torch.float64)

    k_fwd: list[Any] = []
    k_inv: list[Any] = []
    v_fwd: list[Any] = []
    v_inv: list[Any] = []
    max_ortho_err = 0.0
    max_inv_err = 0.0

    for l_idx in range(num_layers):
        for kind_i, (fwd_list, inv_list) in enumerate(((k_fwd, k_inv), (v_fwd, v_inv))):
            seed = int(d_seed_base) + l_idx * 2 + kind_i
            if rot_kind == "unrot":
                fwd_list.append(None)
                inv_list.append(None)
                continue
            elif rot_kind == "sylvester_h128":
                r_f64 = h128
                r_inv_f64 = h128
            elif rot_kind == "sylvester_rht":
                d_vec = torch.tensor(make_rademacher_diag(seed, 128), dtype=torch.float64)
                r_f64 = h128 * d_vec.unsqueeze(0)
                r_inv_f64 = r_f64
            elif rot_kind == "had163_rht":
                d_vec = torch.tensor(make_rademacher_diag(seed, 128), dtype=torch.float64)
                r_f64 = (outer_had163_128 * d_vec.unsqueeze(0)) @ inner_blk_h16
                r_inv_f64 = r_f64
            elif rot_kind == "r5_decoy":
                # Deliberately broken non-orthogonal forward + wrong row-permuted inverse + wrong -RoPE(b_k) sign!
                d_vec = torch.tensor(make_rademacher_diag(seed, 128), dtype=torch.float64)
                base_r = (outer_had163_128 * d_vec.unsqueeze(0)) @ inner_blk_h16
                r_f64 = base_r.clone()
                r_f64[:32, :] = base_r[0:1, :].expand(32, 128)
                r_f64[:, :16] = -r_f64[:, :16]
                rng_r5 = random.Random(int(r5_seed) + l_idx * 2 + kind_i)
                perm = list(range(128))
                rng_r5.shuffle(perm)
                if perm == list(range(128)):
                    perm[0], perm[1] = perm[1], perm[0]
                r_inv_f64 = base_r[perm, :].contiguous()
            else:
                raise GateFailureError(f"Unknown rot_kind: {rot_kind}")

            o_err = float(torch.linalg.matrix_norm(r_f64.T @ r_f64 - eye128, ord="fro").item())
            i_err = float(torch.linalg.matrix_norm(r_f64.T @ r_inv_f64 - eye128, ord="fro").item())
            max_ortho_err = max(max_ortho_err, o_err)
            max_inv_err = max(max_inv_err, i_err)
            fwd_list.append(r_f64.to(device=dev, dtype=torch.float32).contiguous())
            inv_list.append(r_inv_f64.to(device=dev, dtype=torch.float32).contiguous())

    if rot_kind == "r5_decoy":
        _require(max_ortho_err > 5.0 and max_inv_err > 5.0, f"R5 decoy unexpectedly orthogonal: {max_ortho_err}/{max_inv_err}")
    elif rot_kind != "unrot":
        _require(max_ortho_err < 1e-12 and max_inv_err < 1e-12, f"Orthogonality violation for {arm_name}: {max_ortho_err}/{max_inv_err}")

    c_init = [float(x) for x in lloyd_init]
    c_t = torch.tensor(c_init, device=dev, dtype=torch.float32)
    return {
        "arm_name": arm_name,
        "mode": "kv_2bit",
        "rot": rot_kind,
        "k_bias_sep": bool(acfg["k_bias_sep"]),
        "sink_tokens": int(acfg["sink_tokens"]),
        "bias_sign": float(acfg["bias_sign"]),
        "k_fwd": k_fwd,
        "k_inv": k_inv,
        "v_fwd": v_fwd,
        "v_inv": v_inv,
        "k_centroids": c_t.clone(),
        "v_centroids": c_t.clone(),
        "k_centroids_list": list(c_init),
        "v_centroids_list": list(c_init),
        "opt_scale_iters": int(opt_scale_iters),
        "max_ortho_err_f64": max_ortho_err,
        "max_inv_err_f64": max_inv_err,
        "quant_calls": 0,
    }


def pack_2bit_kv_tensor(
    x: Any,
    r_fwd: Any | None,
    centroids: Any,
    *,
    opt_scale_iters: int = 2,
) -> tuple[Any, Any]:
    """Rotate, 2-bit Lloyd-Max quantize, and bit-pack KV tensor to exact 33 B per 128-dim head."""
    import torch

    y = x.float() if r_fwd is None else (x.float() @ r_fwd.T)
    c_lo = float(centroids[2].item())
    c_hi = float(centroids[3].item())
    t_mid = 0.5 * (c_lo + c_hi)

    s = y.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    for _ in range(int(opt_scale_iters)):
        yn = y / s.clamp_min(1e-8)
        q = (yn >= -t_mid).to(torch.uint8) + (yn >= 0.0).to(torch.uint8) + (yn >= t_mid).to(torch.uint8)
        c = centroids[q.long()]
        denom = c.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        s = (y * c).sum(dim=-1, keepdim=True) / denom

    min_e5m2 = 2.0 ** -16
    nonzero_mask = y.abs().amax(dim=-1, keepdim=True) > 0.0
    s_bounded = torch.where(nonzero_mask, s.clamp(min_e5m2, 57344.0), torch.zeros_like(s))
    scale_e5m2 = s_bounded.to(torch.float8_e5m2)
    # Finalize 2-bit codes against the exact stored FP8 E5M2 scale (0 extra bits!)
    s_deq = scale_e5m2.to(torch.float32)
    s_q = torch.where(s_deq > 0.0, s_deq, torch.ones_like(s_deq))
    yn_q = y / s_q
    q_final = (yn_q >= -t_mid).to(torch.uint8) + (yn_q >= 0.0).to(torch.uint8) + (yn_q >= t_mid).to(torch.uint8)
    scale_e5m2_u8 = scale_e5m2.view(torch.uint8).contiguous()
    q4 = q_final.reshape(*q_final.shape[:-1], 32, 4)
    packed_u8 = (q4[..., 0] | (q4[..., 1] << 2) | (q4[..., 2] << 4) | (q4[..., 3] << 6)).contiguous()
    return packed_u8, scale_e5m2_u8


def unpack_2bit_kv_tensor(
    packed_u8: Any,
    scale_e5m2_u8: Any,
    r_inv: Any | None,
    centroids: Any,
    out_dtype: Any,
) -> Any:
    """Unpack 2-bit uint8 payload + FP8 E5M2 scale and apply exact inverse rotation."""
    import torch

    q_unp = torch.stack(
        (packed_u8 & 3, (packed_u8 >> 2) & 3, (packed_u8 >> 4) & 3, (packed_u8 >> 6) & 3),
        dim=-1,
    ).reshape(*packed_u8.shape[:-1], 128)
    s_deq = scale_e5m2_u8.view(torch.float8_e5m2).to(torch.float32)
    y_hat = centroids[q_unp.long()] * s_deq
    x_hat = y_hat if r_inv is None else (y_hat @ r_inv)
    return x_hat.to(out_dtype)


def rms_norm_exact(x: Any, weight: Any, eps: float = QWEN2_RMS_NORM_EPS) -> Any:
    import torch

    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * inv_rms * weight.float()).to(x.dtype)


def apply_rope_qwen2_f32(x: Any, cos: Any, sin: Any) -> Any:
    import torch

    xf = x.float()
    half = int(xf.shape[-1]) // 2
    rot = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return xf * cos.float() + rot * sin.float()


def apply_rope_qwen2(x: Any, cos: Any, sin: Any) -> Any:
    return apply_rope_qwen2_f32(x, cos, sin).to(x.dtype)


def _rope_cos_sin_range(pos_start: int, seq_len: int, inv_freq: Any, batch_sz: int) -> tuple[Any, Any]:
    import torch

    pos = torch.arange(pos_start, pos_start + seq_len, device=inv_freq.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq.float())
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0).expand(batch_sz, -1, -1)
    sin = emb.sin().unsqueeze(0).expand(batch_sz, -1, -1)
    return cos, sin


def roundtrip_kv_for_spec(
    k_full: Any,
    k_sig_f32: Any | None,
    k_bias_rope_f32: Any | None,
    v_full: Any,
    kv_spec: dict[str, Any],
    layer_idx: int,
) -> tuple[Any, Any]:
    """Full-sequence KV quantize->pack->unpack with optional exact 0-bpw k_bias-sep + sink."""
    import torch

    if kv_spec["mode"] == "bf16":
        return k_full, v_full

    t_len = int(v_full.shape[2])
    sink_n = min(int(kv_spec["sink_tokens"]), t_len)
    k_bias_sep = bool(kv_spec["k_bias_sep"])
    out_dtype = v_full.dtype

    if t_len <= sink_n:
        return k_full, v_full

    kv_spec["quant_calls"] = int(kv_spec.get("quant_calls", 0)) + 2
    opt_iters = int(kv_spec["opt_scale_iters"])

    if k_bias_sep:
        _require(k_sig_f32 is not None and k_bias_rope_f32 is not None, "Missing k_sig/k_bias_rope for k_bias_sep")
        kp, ks = pack_2bit_kv_tensor(k_sig_f32[:, :, sink_n:, :], kv_spec["k_fwd"][layer_idx], kv_spec["k_centroids"], opt_scale_iters=opt_iters)
        k_sig_hat = unpack_2bit_kv_tensor(kp, ks, kv_spec["k_inv"][layer_idx], kv_spec["k_centroids"], torch.float32)
        k_body = (k_sig_hat + float(kv_spec["bias_sign"]) * k_bias_rope_f32[:, :, sink_n:, :]).to(out_dtype)
    else:
        kp, ks = pack_2bit_kv_tensor(k_full[:, :, sink_n:, :], kv_spec["k_fwd"][layer_idx], kv_spec["k_centroids"], opt_scale_iters=opt_iters)
        k_body = unpack_2bit_kv_tensor(kp, ks, kv_spec["k_inv"][layer_idx], kv_spec["k_centroids"], out_dtype)

    vp, vs = pack_2bit_kv_tensor(v_full[:, :, sink_n:, :], kv_spec["v_fwd"][layer_idx], kv_spec["v_centroids"], opt_scale_iters=opt_iters)
    v_body = unpack_2bit_kv_tensor(vp, vs, kv_spec["v_inv"][layer_idx], kv_spec["v_centroids"], out_dtype)

    if sink_n > 0:
        k_use = torch.cat((k_full[:, :, :sink_n, :], k_body), dim=2)
        v_use = torch.cat((v_full[:, :, :sink_n, :], v_body), dim=2)
        return k_use, v_use
    return k_body, v_body


def plan_kv_cache_append(
    *,
    pos_start: int,
    t_new: int,
    sink_tokens: int,
    prev_next_pos: int | None,
    prev_body_start: int | None,
    prev_body_len: int,
) -> tuple[int, int, int | None, int, int]:
    """Pure-Python cache slice planner supporting non-zero pos_start & contiguous streams."""
    p_start = _require_strict_int(pos_start, "pos_start")
    t_cnt = _require_strict_int(t_new, "t_new")
    sink_n = _require_strict_int(sink_tokens, "sink_tokens")
    p_body_len = _require_strict_int(prev_body_len, "prev_body_len")
    _require(p_start >= 0, f"Negative pos_start forbidden: {p_start}")
    _require(t_cnt > 0, f"Append length must be > 0, got {t_cnt}")
    _require(sink_n >= 0, f"Negative sink_tokens forbidden: {sink_n}")
    _require(p_body_len >= 0, f"Negative prev_body_len forbidden: {p_body_len}")
    if prev_next_pos is not None:
        _require_strict_int(prev_next_pos, "prev_next_pos")
        _require(p_start == prev_next_pos, f"Non-contiguous PackedKVCache append: {p_start} != {prev_next_pos}")

    n_sink_in = max(0, min(t_cnt, sink_n - p_start))
    n_body_in = t_cnt - n_sink_in
    body_start = prev_body_start
    new_body_len = p_body_len
    if n_body_in > 0:
        in_body_pos = p_start + n_sink_in
        if body_start is None:
            _require(p_body_len == 0, "Non-zero prev_body_len with None prev_body_start")
            body_start = in_body_pos
        else:
            _require_strict_int(body_start, "prev_body_start")
            _require(
                in_body_pos == body_start + p_body_len,
                f"Non-contiguous body append: {in_body_pos} != {body_start + p_body_len}",
            )
        new_body_len = p_body_len + n_body_in
    return n_sink_in, n_body_in, body_start, new_body_len, p_start + t_cnt


class PackedKVCache:
    """Live incremental KV cache: optional 4-tok BF16 sink + exact 33 B/head bit-packed body (0-bpw k_bias)."""

    def __init__(self, num_layers: int, kv_spec: dict[str, Any]) -> None:
        self.num_layers = int(num_layers)
        self.kv_spec = kv_spec
        self.mode = str(kv_spec["mode"])
        self.k_bias_sep = bool(kv_spec.get("k_bias_sep", False))
        self.sink_tokens = int(kv_spec.get("sink_tokens", 0))
        self.bias_sign = float(kv_spec.get("bias_sign", 1.0))
        self.seq_len = 0
        self.k_sink: list[Any] = [None] * self.num_layers
        self.v_sink: list[Any] = [None] * self.num_layers
        self.k_body: list[Any] = [None] * self.num_layers
        self.v_body: list[Any] = [None] * self.num_layers
        self.layer_next_pos: list[int | None] = [None] * self.num_layers
        self.body_pos_start: list[int | None] = [None] * self.num_layers
        self.body_len: list[int] = [0] * self.num_layers
        self.layer_lens: list[int] = [0] * self.num_layers

    def append_and_get(
        self,
        layer_idx: int,
        k_full_or_sink: Any,
        k_sig_f32: Any | None,
        v_new: Any,
        *,
        pos_start: int,
        cos_all: Any,
        sin_all: Any,
        k_bias_view: Any | None,
    ) -> tuple[Any, Any]:
        import torch

        _require(0 <= layer_idx < self.num_layers, f"Layer index out of range: {layer_idx}")
        t_new = int(v_new.shape[2])
        n_sink_in, n_body_in, next_body_start, next_body_len, next_pos = plan_kv_cache_append(
            pos_start=int(pos_start),
            t_new=t_new,
            sink_tokens=(0 if self.mode == "bf16" else self.sink_tokens),
            prev_next_pos=self.layer_next_pos[layer_idx],
            prev_body_start=self.body_pos_start[layer_idx],
            prev_body_len=self.body_len[layer_idx],
        )
        self.layer_next_pos[layer_idx] = next_pos
        self.body_pos_start[layer_idx] = next_body_start
        self.body_len[layer_idx] = next_body_len
        self.layer_lens[layer_idx] += t_new
        if layer_idx == 0:
            self.seq_len += t_new

        if self.mode == "bf16":
            if self.k_sink[layer_idx] is None:
                self.k_sink[layer_idx] = k_full_or_sink.contiguous()
                self.v_sink[layer_idx] = v_new.contiguous()
            else:
                self.k_sink[layer_idx] = torch.cat((self.k_sink[layer_idx], k_full_or_sink), dim=2)
                self.v_sink[layer_idx] = torch.cat((self.v_sink[layer_idx], v_new), dim=2)
            return self.k_sink[layer_idx], self.v_sink[layer_idx]

        spec = self.kv_spec
        out_dtype = v_new.dtype

        if n_sink_in > 0:
            ks_in = k_full_or_sink[:, :, :n_sink_in, :].contiguous()
            vs_in = v_new[:, :, :n_sink_in, :].contiguous()
            if self.k_sink[layer_idx] is None:
                self.k_sink[layer_idx] = ks_in
                self.v_sink[layer_idx] = vs_in
            else:
                self.k_sink[layer_idx] = torch.cat((self.k_sink[layer_idx], ks_in), dim=2)
                self.v_sink[layer_idx] = torch.cat((self.v_sink[layer_idx], vs_in), dim=2)

        if n_body_in > 0:
            spec["quant_calls"] = int(spec.get("quant_calls", 0)) + 2
            opt_iters = int(spec["opt_scale_iters"])
            if self.k_bias_sep:
                _require(k_sig_f32 is not None, "Missing k_sig_f32 in PackedKVCache")
                k_pack_in = k_sig_f32[:, :, n_sink_in:, :]
            else:
                k_pack_in = k_full_or_sink[:, :, n_sink_in:, :]
            v_pack_in = v_new[:, :, n_sink_in:, :]

            kp, ks = pack_2bit_kv_tensor(k_pack_in, spec["k_fwd"][layer_idx], spec["k_centroids"], opt_scale_iters=opt_iters)
            vp, vs = pack_2bit_kv_tensor(v_pack_in, spec["v_fwd"][layer_idx], spec["v_centroids"], opt_scale_iters=opt_iters)
            if self.k_body[layer_idx] is None:
                self.k_body[layer_idx] = (kp, ks)
                self.v_body[layer_idx] = (vp, vs)
            else:
                okp, oks = self.k_body[layer_idx]
                ovp, ovs = self.v_body[layer_idx]
                self.k_body[layer_idx] = (torch.cat((okp, kp), dim=2), torch.cat((oks, ks), dim=2))
                self.v_body[layer_idx] = (torch.cat((ovp, vp), dim=2), torch.cat((ovs, vs), dim=2))

        k_parts: list[Any] = []
        v_parts: list[Any] = []
        if self.k_sink[layer_idx] is not None:
            k_parts.append(self.k_sink[layer_idx])
            v_parts.append(self.v_sink[layer_idx])

        if self.k_body[layer_idx] is not None:
            akp, aks = self.k_body[layer_idx]
            avp, avs = self.v_body[layer_idx]
            if self.k_bias_sep:
                _require(k_bias_view is not None, "Missing k_bias_view on PackedKVCache unpack")
                b_start = self.body_pos_start[layer_idx]
                _require(b_start is not None, "Missing body_pos_start in PackedKVCache")
                k_sig_hat = unpack_2bit_kv_tensor(akp, aks, spec["k_inv"][layer_idx], spec["k_centroids"], torch.float32)
                body_len = int(k_sig_hat.shape[2])
                _require(body_len == self.body_len[layer_idx], f"Body len mismatch: {body_len} != {self.body_len[layer_idx]}")
                _require(
                    int(cos_all.shape[1]) >= b_start + body_len and int(sin_all.shape[1]) >= b_start + body_len,
                    f"cos/sin range too short for body_pos_start={b_start}, body_len={body_len}",
                )
                cos_b = cos_all[:, b_start : b_start + body_len, :].unsqueeze(1)
                sin_b = sin_all[:, b_start : b_start + body_len, :].unsqueeze(1)
                kb_rope = apply_rope_qwen2_f32(k_bias_view, cos_b, sin_b)
                k_body_hat = (k_sig_hat + self.bias_sign * kb_rope).to(out_dtype)
            else:
                k_body_hat = unpack_2bit_kv_tensor(akp, aks, spec["k_inv"][layer_idx], spec["k_centroids"], out_dtype)
            v_body_hat = unpack_2bit_kv_tensor(avp, avs, spec["v_inv"][layer_idx], spec["v_centroids"], out_dtype)
            k_parts.append(k_body_hat)
            v_parts.append(v_body_hat)

        k_use = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
        v_use = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
        return k_use, v_use

    def memory_bytes(self) -> int:
        total = 0
        for store in (self.k_sink, self.v_sink):
            for item in store:
                if item is not None:
                    total += int(item.numel() * item.element_size())
        for store in (self.k_body, self.v_body):
            for item in store:
                if item is not None:
                    total += int(item[0].numel() * item[0].element_size() + item[1].numel() * item[1].element_size())
        return total


def eval_qwen2_layer_kv(
    h_in: Any,
    lw: dict[str, Any],
    cos_cur: Any,
    sin_cur: Any,
    cos_all: Any,
    sin_all: Any,
    layer_idx: int,
    kv_spec: dict[str, Any],
    *,
    pos_start: int = 0,
    cache: PackedKVCache | None = None,
    capture_kv_hook: Any | None = None,
    num_attn_heads: int = QWEN2_NUM_ATTN_HEADS,
    num_kv_heads: int = QWEN2_NUM_KV_HEADS,
    head_dim: int = QWEN2_HEAD_DIM,
) -> Any:
    import torch
    import torch.nn.functional as f_nn

    b_sz, t_len, _ = h_in.shape
    h_norm = rms_norm_exact(h_in, lw["in_nw"])
    q = f_nn.linear(h_norm, lw["q_proj"], lw["q_bias"]).view(b_sz, t_len, num_attn_heads, head_dim).transpose(1, 2)
    v = f_nn.linear(h_norm, lw["v_proj"], lw["v_bias"]).view(b_sz, t_len, num_kv_heads, head_dim).transpose(1, 2)

    cos_u = cos_cur.unsqueeze(1)
    sin_u = sin_cur.unsqueeze(1)
    q = apply_rope_qwen2(q, cos_u, sin_u)

    k_bias_sep = bool(kv_spec.get("k_bias_sep", False))
    k_bias_view = lw["k_bias"].view(1, num_kv_heads, 1, head_dim)
    k_sig_f32: Any | None = None
    k_bias_rope_f32: Any | None = None

    if k_bias_sep or capture_kv_hook is not None:
        k_lin_nobias = f_nn.linear(h_norm, lw["k_proj"], None).view(b_sz, t_len, num_kv_heads, head_dim).transpose(1, 2)
        k_sig_f32 = apply_rope_qwen2_f32(k_lin_nobias, cos_u, sin_u)
        k_bias_rope_f32 = apply_rope_qwen2_f32(k_bias_view, cos_u, sin_u)
        k_full = (k_sig_f32 + k_bias_rope_f32).to(h_in.dtype)
    else:
        k_lin_full = f_nn.linear(h_norm, lw["k_proj"], lw["k_bias"]).view(b_sz, t_len, num_kv_heads, head_dim).transpose(1, 2)
        k_full = apply_rope_qwen2(k_lin_full, cos_u, sin_u)

    if capture_kv_hook is not None:
        capture_kv_hook(layer_idx, k_full, k_sig_f32, k_bias_rope_f32, v)

    if cache is not None:
        prev_len = int(cache.layer_lens[layer_idx])
        k_use, v_use = cache.append_and_get(
            layer_idx,
            k_full,
            k_sig_f32,
            v,
            pos_start=pos_start,
            cos_all=cos_all,
            sin_all=sin_all,
            k_bias_view=k_bias_view,
        )
        kv_len = int(k_use.shape[2])
        if prev_len == 0 and t_len > 1:
            ctx = f_nn.scaled_dot_product_attention(q, k_use, v_use, attn_mask=None, is_causal=True, enable_gqa=True)
        elif t_len == 1:
            ctx = f_nn.scaled_dot_product_attention(q, k_use, v_use, attn_mask=None, is_causal=False, enable_gqa=True)
        else:
            q_idx = torch.arange(prev_len, kv_len, device=q.device).unsqueeze(1)
            k_idx = torch.arange(kv_len, device=q.device).unsqueeze(0)
            attn_mask = k_idx <= q_idx
            ctx = f_nn.scaled_dot_product_attention(q, k_use, v_use, attn_mask=attn_mask, is_causal=False, enable_gqa=True)
    else:
        k_use, v_use = roundtrip_kv_for_spec(k_full, k_sig_f32, k_bias_rope_f32, v, kv_spec, layer_idx)
        ctx = f_nn.scaled_dot_product_attention(q, k_use, v_use, attn_mask=None, is_causal=True, enable_gqa=True)

    attn_flat = ctx.transpose(1, 2).contiguous().view(b_sz, t_len, num_attn_heads * head_dim)
    h_mid = h_in.float() + f_nn.linear(attn_flat, lw["o_proj"]).float()
    h_mlp = rms_norm_exact(h_mid.to(h_in.dtype), lw["pa_nw"])
    g_out = f_nn.silu(f_nn.linear(h_mlp, lw["gate_proj"]).float())
    u_out = f_nn.linear(h_mlp, lw["up_proj"]).float()
    down_in = (g_out * u_out).to(h_in.dtype)
    return (h_mid + f_nn.linear(down_in, lw["down_proj"]).float()).to(h_in.dtype)


def forward_qwen2_hidden(
    token_ids: Any,
    weights: dict[str, Any],
    kv_spec: dict[str, Any],
    *,
    pos_start: int = 0,
    cache: PackedKVCache | None = None,
    capture_kv_hook: Any | None = None,
    num_attn_heads: int = QWEN2_NUM_ATTN_HEADS,
    num_kv_heads: int = QWEN2_NUM_KV_HEADS,
    head_dim: int = QWEN2_HEAD_DIM,
) -> Any:
    _b_sz, t_len = token_ids.shape
    h = weights["w_emb"][token_ids]
    total_len = int(pos_start) + int(t_len)
    cos_all, sin_all = _rope_cos_sin_range(0, total_len, weights["inv_freq"], 1)
    cos_cur = cos_all[:, pos_start:total_len, :]
    sin_cur = sin_all[:, pos_start:total_len, :]
    for l_idx, lw in enumerate(weights["layers"]):
        h = eval_qwen2_layer_kv(
            h, lw, cos_cur, sin_cur, cos_all, sin_all, l_idx, kv_spec,
            pos_start=pos_start,
            cache=cache,
            capture_kv_hook=capture_kv_hook,
            num_attn_heads=num_attn_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
    return rms_norm_exact(h, weights["final_nw"])


# ---------------------------------------------------------------------------
# Strict WT2_cal Calibration + Locked Per-Channel vs Per-Token K Diagnostic
# ---------------------------------------------------------------------------

def calibrate_arm_centroids_and_cal_diag(
    weights: dict[str, Any],
    wt_cal_seqs: Sequence[list[int]],
    kv_specs: Sequence[dict[str, Any]],
    dev: Any,
    *,
    lloyd_iters: int = 16,
    tokens_per_seq: int = 256,
    run_per_channel_diag: bool = False,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, Any] | None]:
    """Capture clean K_full, K_sig, V on WT2_cal once; fit Lloyd-Max per arm + optional per-channel diag."""
    import torch

    n_layers = len(weights["layers"])
    bf16_ref_spec = {"arm_name": "cal_capture", "mode": "bf16", "k_bias_sep": False, "sink_tokens": 0, "quant_calls": 0}
    captured_kfull: list[list[Any]] = [[] for _ in range(n_layers)]
    captured_ksig: list[list[Any]] = [[] for _ in range(n_layers)]
    captured_v: list[list[Any]] = [[] for _ in range(n_layers)]

    with torch.inference_mode():
        for seq in wt_cal_seqs:
            def _hook(l_idx: int, k_full: Any, k_sig_f32: Any, _kb_rope: Any, v_t: Any) -> None:
                captured_kfull[l_idx].append(k_full[0].detach().to(device="cpu", dtype=torch.bfloat16))
                captured_ksig[l_idx].append(k_sig_f32[0].detach().to(device="cpu", dtype=torch.float32))
                captured_v[l_idx].append(v_t[0].detach().to(device="cpu", dtype=torch.bfloat16))

            in_t = torch.tensor([seq], device=dev, dtype=torch.long)
            _ = forward_qwen2_hidden(in_t, weights, bf16_ref_spec, capture_kv_hook=_hook)
            del in_t

    def _fit_lloyd_1d(all_abs_gpu: Any, c_lo_init: float, c_hi_init: float) -> list[float]:
        c_lo = float(c_lo_init)
        c_hi = float(c_hi_init)
        for _ in range(int(lloyd_iters)):
            t_mid = 0.5 * (c_lo + c_hi)
            mask_hi = all_abs_gpu >= t_mid
            cnt_hi = int(mask_hi.sum().item())
            cnt_lo = int(all_abs_gpu.numel()) - cnt_hi
            if cnt_lo > 0:
                c_lo = float(all_abs_gpu[~mask_hi].double().mean().item())
            if cnt_hi > 0:
                c_hi = float(all_abs_gpu[mask_hi].double().mean().item())
            if c_hi <= c_lo + 1e-4:
                c_hi = c_lo + 0.5
        return [-c_hi, -c_lo, c_lo, c_hi]

    def _gather_layer_vecs(chunks_seq: list[Any], sink_n: int) -> Any:
        parts: list[Any] = []
        for ch in chunks_seq:
            # ch shape: (num_kv_heads, seq_len, head_dim)
            t_len = int(ch.shape[1])
            st = min(int(sink_n), max(0, t_len - 1))
            avail = t_len - st
            stride = max(1, avail // int(tokens_per_seq))
            idx = list(range(st, t_len, stride))[: int(tokens_per_seq)]
            parts.append(ch[:, idx, :].reshape(-1, QWEN2_HEAD_DIM))
        return torch.cat(parts, dim=0)

    cal_summary: dict[str, dict[str, list[float]]] = {}
    with torch.inference_mode():
        for spec in kv_specs:
            if spec["mode"] != "kv_2bit":
                continue
            aname = str(spec["arm_name"])
            if spec["rot"] == "r5_decoy":
                continue
            sink_n = int(spec["sink_tokens"])
            k_src = captured_ksig if bool(spec["k_bias_sep"]) else captured_kfull
            for kind, src_by_layer, fwd_list, c_key, clist_key in (
                ("K", k_src, spec["k_fwd"], "k_centroids", "k_centroids_list"),
                ("V", captured_v, spec["v_fwd"], "v_centroids", "v_centroids_list"),
            ):
                abs_chunks: list[Any] = []
                for l_idx in range(n_layers):
                    x_cpu = _gather_layer_vecs(src_by_layer[l_idx], sink_n)
                    x_gpu = x_cpu.to(device=dev, dtype=torch.float32)
                    r_fwd = fwd_list[l_idx]
                    y_gpu = x_gpu if r_fwd is None else (x_gpu @ r_fwd.T)
                    rms = y_gpu.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                    abs_chunks.append((y_gpu / rms).abs().reshape(-1).cpu())
                    del x_cpu, x_gpu, y_gpu, rms
                all_abs = torch.cat(abs_chunks, dim=0).to(dev)
                del abs_chunks
                c_list = _fit_lloyd_1d(all_abs, float(spec[c_key][2].item()), float(spec[c_key][3].item()))
                del all_abs
                spec[c_key] = torch.tensor(c_list, device=dev, dtype=torch.float32)
                spec[clist_key] = c_list
            cal_summary[aname] = {
                "K": list(spec["k_centroids_list"]),
                "V": list(spec["v_centroids_list"]),
            }

        # Copy primary had163_kbias_sink4 centroids to r5_decoy_kbias_sink4
        had_spec = next((s for s in kv_specs if s["arm_name"] == "had163_kbias_sink4"), None)
        r5_spec = next((s for s in kv_specs if s["arm_name"] == "r5_decoy_kbias_sink4"), None)
        if had_spec is not None and r5_spec is not None:
            r5_spec["k_centroids"] = had_spec["k_centroids"].clone()
            r5_spec["v_centroids"] = had_spec["v_centroids"].clone()
            r5_spec["k_centroids_list"] = list(had_spec["k_centroids_list"])
            r5_spec["v_centroids_list"] = list(had_spec["v_centroids_list"])
            cal_summary["r5_decoy_kbias_sink4"] = {
                "K": list(r5_spec["k_centroids_list"]),
                "V": list(r5_spec["v_centroids_list"]),
            }

        # Bonus locked WT2_cal diagnostic: per-channel K vs per-token K on RoPE_t(W_k h_t), t >= 4
        per_ch_diag: dict[str, Any] | None = None
        if run_per_channel_diag:
            unrot_spec = next((s for s in kv_specs if s["arm_name"] == "unrot_kbias_sink4"), None)
            sylv_spec = next((s for s in kv_specs if s["arm_name"] == "sylvester_rht_kbias_sink4"), None)
            if had_spec is not None and unrot_spec is not None and sylv_spec is not None:
                # Calibrate per-channel K centroids strictly on WT2_cal (g=128 contiguous body tokens)
                pch_abs_chunks: list[Any] = []
                for l_idx in range(n_layers):
                    blk_list: list[Any] = []
                    for ch in captured_ksig[l_idx]:
                        # ch: (2, seq_len, 128); take t >= 4, reshape into (2, n_blk, 128_tok, 128_ch)
                        body = ch[:, 4:, :]
                        n_blk = int(body.shape[1]) // 128
                        if n_blk <= 0:
                            continue
                        bt = body[:, : n_blk * 128, :].reshape(QWEN2_NUM_KV_HEADS, n_blk, 128, 128).transpose(2, 3)
                        blk_list.append(bt.reshape(-1, 128))
                    xg = torch.cat(blk_list, dim=0).to(device=dev, dtype=torch.float32)
                    rms = xg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                    pch_abs_chunks.append((xg / rms).abs().reshape(-1).cpu())
                    del blk_list, xg, rms
                pch_all = torch.cat(pch_abs_chunks, dim=0).to(dev)
                del pch_abs_chunks
                pch_c_list = _fit_lloyd_1d(pch_all, 0.45278, 1.5104176)
                del pch_all
                pch_c_t = torch.tensor(pch_c_list, device=dev, dtype=torch.float32)

                diag_modes = ("per_token_unrot", "per_channel_unrot", "per_token_sylvester_rht", "per_token_had163")
                d_sig = {m: [0.0] * n_layers for m in diag_modes}
                d_err = {m: [0.0] * n_layers for m in diag_modes}
                opt_iters = int(had_spec["opt_scale_iters"])

                for l_idx in range(n_layers):
                    tok_parts: list[Any] = []
                    ch_parts: list[Any] = []
                    for ch in captured_ksig[l_idx]:
                        body = ch[:, 4:, :]
                        n_blk = int(body.shape[1]) // 128
                        if n_blk <= 0:
                            continue
                        b_cut = body[:, : n_blk * 128, :]
                        tok_parts.append(b_cut.reshape(-1, 128))
                        ch_parts.append(b_cut.reshape(QWEN2_NUM_KV_HEADS, n_blk, 128, 128).transpose(2, 3).reshape(-1, 128))
                    x_tok = torch.cat(tok_parts, dim=0).to(device=dev, dtype=torch.float32)
                    x_ch = torch.cat(ch_parts, dim=0).to(device=dev, dtype=torch.float32)
                    sig_v = float(x_tok.double().pow(2).sum().item())

                    for mname, r_f, r_i, cent in (
                        ("per_token_unrot", None, None, unrot_spec["k_centroids"]),
                        ("per_token_sylvester_rht", sylv_spec["k_fwd"][l_idx], sylv_spec["k_inv"][l_idx], sylv_spec["k_centroids"]),
                        ("per_token_had163", had_spec["k_fwd"][l_idx], had_spec["k_inv"][l_idx], had_spec["k_centroids"]),
                    ):
                        pk, sc = pack_2bit_kv_tensor(x_tok, r_f, cent, opt_scale_iters=opt_iters)
                        xh = unpack_2bit_kv_tensor(pk, sc, r_i, cent, torch.float32)
                        d_sig[mname][l_idx] = sig_v
                        d_err[mname][l_idx] = float((x_tok.double() - xh.double()).pow(2).sum().item())
                        del pk, sc, xh

                    pk_c, sc_c = pack_2bit_kv_tensor(x_ch, None, pch_c_t, opt_scale_iters=opt_iters)
                    xh_c = unpack_2bit_kv_tensor(pk_c, sc_c, None, pch_c_t, torch.float32)
                    d_sig["per_channel_unrot"][l_idx] = sig_v
                    d_err["per_channel_unrot"][l_idx] = float((x_ch.double() - xh_c.double()).pow(2).sum().item())
                    del pk_c, sc_c, xh_c, x_tok, x_ch, tok_parts, ch_parts

                per_ch_diag = {"split": "WT2_cal_only_t_ge_4", "per_channel_centroids": pch_c_list, "methods": {}}
                for mname in diag_modes:
                    tot_s = sum(d_sig[mname])
                    tot_e = sum(d_err[mname])
                    pooled = 10.0 * math.log10(max(tot_s, 1e-30) / max(tot_e, 1e-30))
                    lsq = [10.0 * math.log10(max(d_sig[mname][l], 1e-30) / max(d_err[mname][l], 1e-30)) for l in range(n_layers)]
                    per_ch_diag["methods"][mname] = {
                        "pooled_sqnr_db": _require_finite(pooled, f"caldiag_{mname}_pooled"),
                        "layer_mean_sqnr_db": _require_finite(sum(lsq) / float(n_layers), f"caldiag_{mname}_mean"),
                        "layer_min_sqnr_db": _require_finite(min(lsq), f"caldiag_{mname}_min"),
                        "layer_max_sqnr_db": _require_finite(max(lsq), f"caldiag_{mname}_max"),
                        "layer_sqnr_db": lsq,
                    }
                del pch_c_t

    del captured_kfull, captured_ksig, captured_v
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return cal_summary, per_ch_diag


# ---------------------------------------------------------------------------
# Datasets, Explicit BOS Contract & Passkey NIAH Benchmark Builder
# ---------------------------------------------------------------------------

def verify_tokenizer_bos_contract(tok: Any, expected_bos_id: int = QWEN2_BOS_TOKEN_ID) -> None:
    cfg_bos = getattr(tok, "bos_token_id", None)
    if cfg_bos is not None:
        _require(int(cfg_bos) == expected_bos_id, f"Unexpected tokenizer bos_token_id: {cfg_bos}", BosContractError)
    enc = tok.encode("Hello world", add_special_tokens=False)
    _require(len(enc) > 0 and enc[0] != expected_bos_id, "Tokenizer unexpectedly auto-prepended BOS", BosContractError)


def encode_with_explicit_bos(tok: Any, text: str, *, bos_id: int = QWEN2_BOS_TOKEN_ID) -> list[int]:
    ids = [int(x) for x in tok.encode(text, add_special_tokens=False)]
    _require(len(ids) > 0, "Empty token sequence", BosContractError)
    if ids[0] != bos_id:
        ids = [int(bos_id), *ids]
    return ids


def encode_prompt_and_suffix(tok: Any, prompt: str, answer: str, *, bos_id: int = QWEN2_BOS_TOKEN_ID) -> tuple[list[int], list[int]]:
    p_ids = encode_with_explicit_bos(tok, prompt, bos_id=bos_id)
    a_ids = [int(x) for x in tok.encode(" " + answer.strip(), add_special_tokens=False)]
    _require(len(a_ids) > 0, f"Empty answer encoding for {answer!r}", BosContractError)
    return p_ids, a_ids


def _verify_and_read_parquet(parquet_path: Path, expected_bytes: int, expected_sha256: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    resolved = _resolve_hf_blob_regular(parquet_path)
    actual_bytes = int(resolved.stat().st_size)
    _require(actual_bytes == expected_bytes, f"Parquet byte mismatch for {parquet_path.name}: {actual_bytes} != {expected_bytes}")
    actual_sha = _file_sha256(resolved)
    _require(actual_sha == expected_sha256, f"Parquet sha256 mismatch for {parquet_path.name}")
    return pq.read_table(str(resolved)).to_pylist()


def load_wt2_sequences(
    parquet_path: Path,
    *,
    expected_bytes: int,
    expected_sha256: str,
    tok: Any,
    num_seqs: int,
    seq_len: int,
    seed: int,
) -> list[list[int]]:
    rows = _verify_and_read_parquet(parquet_path, expected_bytes, expected_sha256)
    non_empty = [str(r["text"]).strip() for r in rows if str(r["text"]).strip() and not str(r["text"]).strip().startswith("=")]
    all_ids: list[int] = []
    need_toks = (num_seqs * 3) * seq_len
    for txt in non_empty:
        all_ids.extend(int(x) for x in tok.encode(txt + "\n", add_special_tokens=False))
        if len(all_ids) >= need_toks:
            break
    stride = seq_len - 1
    chunks = [all_ids[i : i + stride] for i in range(0, len(all_ids) - stride, stride)]
    _require(len(chunks) >= num_seqs, f"Insufficient WT2 chunks: {len(chunks)} < {num_seqs}")
    picks = sorted(random.Random(int(seed)).sample(range(len(chunks)), int(num_seqs)))
    return [[QWEN2_BOS_TOKEN_ID, *chunks[i]] for i in picks]


def load_arc_challenge_eval(prereg: dict[str, Any], tok: Any) -> list[dict[str, Any]]:
    ac = prereg["benchmarks"]["arc_challenge"]
    parquet_path = _arc_snapshot_dir() / "ARC-Challenge" / "test-00000-of-00001.parquet"
    rows = _verify_and_read_parquet(parquet_path, int(ac["test_parquet_bytes"]), str(ac["test_parquet_sha256"]))
    n_items = int(ac["eval_items"])
    indices = sorted(random.Random(int(ac["eval_seed"])).sample(range(len(rows)), n_items))
    tasks: list[dict[str, Any]] = []
    for idx in indices:
        r = rows[idx]
        labels = list(r["choices"]["label"])
        texts = [str(t) for t in r["choices"]["text"]]
        ak = str(r["answerKey"])
        _require(ak in labels, f"Missing answerKey {ak!r} in ARC labels")
        g_idx = labels.index(ak)
        prompt = f"Question: {r['question']}\nAnswer:"
        p_ids = encode_with_explicit_bos(tok, prompt)
        opt_a_ids: list[list[int]] = []
        opt_chars: list[int] = []
        for opt in texts:
            _, a_ids = encode_prompt_and_suffix(tok, prompt, opt)
            opt_a_ids.append(a_ids)
            opt_chars.append(max(len(opt), 1))
        tasks.append(
            {
                "item_id": f"arc_challenge_eval_{idx}",
                "gold_idx": int(g_idx),
                "p_ids": p_ids,
                "opt_a_ids": opt_a_ids,
                "opt_chars": opt_chars,
            }
        )
    return tasks


def build_passkey_niah_items(prereg: dict[str, Any], tok: Any) -> list[dict[str, Any]]:
    """Build exact-length L in {1024, 2048} held-out Passkey NIAH items across 5 depths."""
    pk_cfg = prereg["benchmarks"]["passkey_niah"]
    lengths = [int(x) for x in pk_cfg["context_lengths"]]
    depths = [int(x) for x in pk_cfg["depths_pct"]]
    per_cell = int(pk_cfg["items_per_depth_per_len"])
    digits = int(pk_cfg["passkey_digits"])
    rng = random.Random(int(pk_cfg["seed"]))

    header_txt = (
        "There is an important info hidden inside a lot of irrelevant text. "
        "Find it and memorize it. I will quiz you about the important information there.\n\n"
    )
    question_txt = "\n\nWhat is the pass key? The pass key is"
    header_ids = encode_with_explicit_bos(tok, header_txt)
    question_ids = [int(x) for x in tok.encode(question_txt, add_special_tokens=False)]
    sent_tok_pool = [[int(x) for x in tok.encode(s + "\n", add_special_tokens=False)] for s in DISTRACTOR_SENTENCES]

    lo_pk = 10 ** (digits - 1)
    hi_pk = (10 ** digits) - 1
    used_keys: set[str] = set()
    items: list[dict[str, Any]] = []
    item_num = 0

    for ctx_len in lengths:
        for depth_pct in depths:
            for rep in range(per_cell):
                while True:
                    key_str = str(rng.randint(lo_pk, hi_pk))
                    if key_str not in used_keys:
                        used_keys.add(key_str)
                        break
                needle_txt = f"\nThe pass key is {key_str}. Remember it. {key_str} is the pass key.\n"
                needle_ids = [int(x) for x in tok.encode(needle_txt, add_special_tokens=False)]
                avail = ctx_len - len(header_ids) - len(needle_ids) - len(question_ids)
                _require(avail >= 64, f"Insufficient haystack space for L={ctx_len}: {avail}")
                n_pre = int(round(avail * (float(depth_pct) / 100.0)))
                n_post = avail - n_pre

                pre_ids: list[int] = []
                while len(pre_ids) < n_pre:
                    pre_ids.extend(sent_tok_pool[rng.randrange(len(sent_tok_pool))])
                pre_ids = pre_ids[:n_pre]

                post_ids: list[int] = []
                while len(post_ids) < n_post:
                    post_ids.extend(sent_tok_pool[rng.randrange(len(sent_tok_pool))])
                post_ids = post_ids[:n_post]

                full_ids = [*header_ids, *pre_ids, *needle_ids, *post_ids, *question_ids]
                _require(len(full_ids) == ctx_len, f"Passkey length mismatch: {len(full_ids)} != {ctx_len}")
                _require(full_ids[0] == QWEN2_BOS_TOKEN_ID, "Passkey missing explicit BOS", BosContractError)
                items.append(
                    {
                        "item_id": f"pk_L{ctx_len}_d{depth_pct:02d}_r{rep}",
                        "idx": item_num,
                        "context_len": ctx_len,
                        "depth_pct": depth_pct,
                        "passkey": key_str,
                        "input_ids": full_ids,
                    }
                )
                item_num += 1

    _require(len(items) == int(pk_cfg["total_items"]), f"Passkey item count mismatch: {len(items)}")
    return items


# ---------------------------------------------------------------------------
# Evaluation Suites (WT2 L=2048, Passkey Live Packed KV, L0..L27 SQNR + Walsh, ARC)
# ---------------------------------------------------------------------------

def eval_wt2_long_context(
    weights: dict[str, Any],
    wt_eval_seqs: Sequence[list[int]],
    kv_spec: dict[str, Any],
    dev: Any,
    *,
    logit_chunk: int = 512,
) -> dict[str, Any]:
    """Compute exact held-out WT2 test PPL across L=2048 windows with full 28-layer KV quant."""
    import torch
    import torch.nn.functional as f_nn

    w_emb = weights["w_emb"]
    nll_sum_total = 0.0
    tok_count_total = 0
    seq_nlls: list[float] = []
    tokens_processed = 0

    with torch.inference_mode():
        for seq in wt_eval_seqs:
            in_t = torch.tensor([seq], device=dev, dtype=torch.long)
            h_final = forward_qwen2_hidden(in_t, weights, kv_spec)
            t_len = len(seq)
            tokens_processed += t_len
            seq_nll = 0.0
            seq_toks = t_len - 1
            for st in range(0, seq_toks, int(logit_chunk)):
                ed = min(seq_toks, st + int(logit_chunk))
                logits = f_nn.linear(h_final[0, st:ed, :], w_emb).float()
                targets = in_t[0, st + 1 : ed + 1]
                loss_sum = float(f_nn.cross_entropy(logits, targets, reduction="sum").item())
                seq_nll += loss_sum
                del logits
            del in_t, h_final
            nll_sum_total += seq_nll
            tok_count_total += seq_toks
            seq_nlls.append(_require_finite(seq_nll / float(seq_toks), "wt2_seq_nll"))

    mean_nll = _require_finite(nll_sum_total / float(tok_count_total), "wt2_mean_nll")
    _require(mean_nll <= 700.0, f"WT2 mean_nll overflow limit exceeded: {mean_nll}")
    ppl = _require_finite(math.exp(mean_nll), "wt2_ppl")
    return {
        "wt2_mean_nll": mean_nll,
        "wt2_ppl": ppl,
        "wt2_eval_tokens": tok_count_total,
        "wt2_seq_nlls": seq_nlls,
        "tokens_processed": tokens_processed,
    }


def eval_passkey_niah_live_cache(
    weights: dict[str, Any],
    passkey_items: Sequence[dict[str, Any]],
    kv_spec: dict[str, Any],
    tok: Any,
    dev: Any,
    *,
    max_new_tokens: int = 12,
    passkey_digits: int = 6,
) -> dict[str, Any]:
    """Run TRUE prefill + incremental bit-packed PackedKVCache greedy decode on Passkey NIAH."""
    import torch
    import torch.nn.functional as f_nn

    w_emb = weights["w_emb"]
    n_layers = len(weights["layers"])
    by_len: dict[int, list[dict[str, Any]]] = {}
    for item in passkey_items:
        by_len.setdefault(int(item["context_len"]), []).append(item)

    results_by_idx: dict[int, dict[str, Any]] = {}
    tokens_processed = 0
    observed_prefill_bytes_l2048: int | None = None
    bf16_prefill_bytes_l2048: int | None = None
    observed_final_bytes_l2048: int | None = None
    bf16_final_bytes_l2048: int | None = None
    digit_re = re.compile(r"(?<!\d)\d{" + str(int(passkey_digits)) + r"}(?!\d)")

    with torch.inference_mode():
        for ctx_len in sorted(by_len.keys()):
            group = by_len[ctx_len]
            bsz_max = 4 if ctx_len <= 1024 else 2
            for start in range(0, len(group), bsz_max):
                batch = group[start : start + bsz_max]
                bsz = len(batch)
                in_t = torch.tensor([it["input_ids"] for it in batch], device=dev, dtype=torch.long)
                cache = PackedKVCache(n_layers, kv_spec)

                # Step 1: Prefill full prompt into live bit-packed KV cache
                h_pre = forward_qwen2_hidden(in_t, weights, kv_spec, pos_start=0, cache=cache)
                tokens_processed += bsz * ctx_len
                if ctx_len == 2048 and observed_prefill_bytes_l2048 is None:
                    observed_prefill_bytes_l2048 = cache.memory_bytes()
                    bf16_prefill_bytes_l2048 = n_layers * 2 * bsz * QWEN2_NUM_KV_HEADS * ctx_len * QWEN2_HEAD_DIM * 2
                    if kv_spec["mode"] == "bf16":
                        expected_b = bf16_prefill_bytes_l2048
                    else:
                        sn = int(kv_spec["sink_tokens"])
                        expected_b = n_layers * 2 * bsz * QWEN2_NUM_KV_HEADS * (sn * 256 + (ctx_len - sn) * 33)
                    _require(
                        observed_prefill_bytes_l2048 == expected_b,
                        f"Live L=2048 cache bytes mismatch for {kv_spec['arm_name']}: {observed_prefill_bytes_l2048} != {expected_b}",
                    )

                last_h = h_pre[:, -1:, :]
                del in_t, h_pre

                logits = f_nn.linear(last_h[:, 0, :], w_emb).float()
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                del logits, last_h

                gen_ids: list[list[int]] = [[int(next_tok[b, 0].item())] for b in range(bsz)]

                # Step 2: Incremental autoregressive decode appending 1 token at a time to live cache
                for step in range(1, int(max_new_tokens)):
                    h_step = forward_qwen2_hidden(next_tok, weights, kv_spec, pos_start=ctx_len + step - 1, cache=cache)
                    tokens_processed += bsz
                    logits = f_nn.linear(h_step[:, 0, :], w_emb).float()
                    next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                    for b in range(bsz):
                        gen_ids[b].append(int(next_tok[b, 0].item()))
                    del h_step, logits

                if ctx_len == 2048 and observed_final_bytes_l2048 is None:
                    observed_final_bytes_l2048 = cache.memory_bytes()
                    total_t = cache.seq_len
                    bf16_final_bytes_l2048 = n_layers * 2 * bsz * QWEN2_NUM_KV_HEADS * total_t * QWEN2_HEAD_DIM * 2
                    if kv_spec["mode"] == "bf16":
                        expected_final_b = bf16_final_bytes_l2048
                    else:
                        sn = int(kv_spec["sink_tokens"])
                        expected_final_b = n_layers * 2 * bsz * QWEN2_NUM_KV_HEADS * (sn * 256 + (total_t - sn) * 33)
                    _require(
                        observed_final_bytes_l2048 == expected_final_b,
                        f"Live L=2048 final cache bytes mismatch for {kv_spec['arm_name']}: {observed_final_bytes_l2048} != {expected_final_b}",
                    )

                del cache, next_tok

                for b, item in enumerate(batch):
                    gen_text = tok.decode(gen_ids[b], skip_special_tokens=True)
                    m = digit_re.search(gen_text)
                    extracted = m.group(0) if m is not None else ""
                    correct = 1 if extracted == str(item["passkey"]) else 0
                    results_by_idx[int(item["idx"])] = {
                        "item_id": item["item_id"],
                        "context_len": ctx_len,
                        "depth_pct": int(item["depth_pct"]),
                        "correct": correct,
                        "target": str(item["passkey"]),
                        "extracted": extracted,
                    }

    ordered = [results_by_idx[i] for i in range(len(passkey_items))]
    hits = [int(r["correct"]) for r in ordered]
    acc = sum(hits) / float(len(hits))

    by_depth: dict[str, float] = {}
    for d_pct in sorted({int(r["depth_pct"]) for r in ordered}):
        sub = [int(r["correct"]) for r in ordered if int(r["depth_pct"]) == d_pct]
        by_depth[str(d_pct)] = sum(sub) / float(len(sub))

    by_ctx: dict[str, float] = {}
    for cl in sorted({int(r["context_len"]) for r in ordered}):
        sub = [int(r["correct"]) for r in ordered if int(r["context_len"]) == cl]
        by_ctx[str(cl)] = sum(sub) / float(len(sub))

    _require(
        observed_prefill_bytes_l2048 is not None and observed_prefill_bytes_l2048 > 0 and bf16_prefill_bytes_l2048 is not None,
        f"Missing L=2048 prefill cache bytes observation for {kv_spec['arm_name']}",
    )
    _require(
        observed_final_bytes_l2048 is not None and observed_final_bytes_l2048 > 0 and bf16_final_bytes_l2048 is not None,
        f"Missing L=2048 final cache bytes observation for {kv_spec['arm_name']}",
    )
    prefill_comp = float(bf16_prefill_bytes_l2048) / float(observed_prefill_bytes_l2048)
    prefill_bpw = 16.0 / prefill_comp
    final_comp = float(bf16_final_bytes_l2048) / float(observed_final_bytes_l2048)
    return {
        "passkey_acc": acc,
        "passkey_correct_count": sum(hits),
        "passkey_total": len(hits),
        "passkey_hits": hits,
        "passkey_by_depth": by_depth,
        "passkey_by_len": by_ctx,
        "live_cache_prefill_bytes_l2048": int(observed_prefill_bytes_l2048),
        "bf16_prefill_bytes_l2048": int(bf16_prefill_bytes_l2048),
        "live_cache_bpw_l2048": _require_finite(prefill_bpw, "live_cache_bpw_l2048"),
        "live_cache_compression_ratio_l2048": _require_finite(prefill_comp, "live_cache_compression_ratio_l2048"),
        "live_cache_final_compression_ratio": _require_finite(final_comp, "live_cache_final_compression_ratio"),
        "tokens_processed": tokens_processed,
    }


def eval_arc_challenge_kv(
    weights: dict[str, Any],
    arc_tasks: Sequence[dict[str, Any]],
    kv_spec: dict[str, Any],
    dev: Any,
    *,
    batch_seqs: int = 32,
) -> dict[str, Any]:
    """Evaluate held-out ARC-Challenge (N=300) acc_norm & L_ans with full 28-layer KV quant."""
    import torch
    import torch.nn.functional as f_nn

    w_emb = weights["w_emb"]
    seq_jobs: list[tuple[int, int, int, list[int]]] = []
    for t_idx, t in enumerate(arc_tasks):
        p_ids = t["p_ids"]
        for o_idx, a_ids in enumerate(t["opt_a_ids"]):
            seq_jobs.append((t_idx, o_idx, len(p_ids), [*p_ids, *a_ids]))

    order = sorted(range(len(seq_jobs)), key=lambda idx: (len(seq_jobs[idx][3]), seq_jobs[idx][0], seq_jobs[idx][1]))
    task_opt_ll = [[0.0] * len(t["opt_a_ids"]) for t in arc_tasks]
    tokens_processed = 0

    with torch.inference_mode():
        for start in range(0, len(order), int(batch_seqs)):
            chunk = order[start : start + int(batch_seqs)]
            bsz = len(chunk)
            max_len = max(len(seq_jobs[j][3]) for j in chunk)
            in_mat = torch.full((bsz, max_len), QWEN2_PAD_TOKEN_ID, device=dev, dtype=torch.long)
            for row_i, j in enumerate(chunk):
                seq = seq_jobs[j][3]
                in_mat[row_i, : len(seq)] = torch.tensor(seq, device=dev, dtype=torch.long)
                tokens_processed += len(seq)

            h_final = forward_qwen2_hidden(in_mat, weights, kv_spec)
            h_flat = h_final.reshape(bsz * max_len, QWEN2_HIDDEN_SIZE)

            flat_pos: list[int] = []
            flat_tgt: list[int] = []
            spans: list[tuple[int, int, int, int]] = []
            off = 0
            for row_i, j in enumerate(chunk):
                t_idx, o_idx, lp, full = seq_jobs[j]
                la = len(full) - lp
                base = row_i * max_len
                for k_pos in range(lp - 1, lp + la - 1):
                    flat_pos.append(base + k_pos)
                    flat_tgt.append(full[k_pos + 1])
                spans.append((t_idx, o_idx, off, la))
                off += la

            h_sel = h_flat[torch.tensor(flat_pos, device=dev, dtype=torch.long)]
            tgt_t = torch.tensor(flat_tgt, device=dev, dtype=torch.long)
            logits = f_nn.linear(h_sel, w_emb).float()
            nll_vec = f_nn.cross_entropy(logits, tgt_t, reduction="none").cpu().tolist()
            for t_idx, o_idx, st_off, slen in spans:
                task_opt_ll[t_idx][o_idx] = -sum(nll_vec[st_off : st_off + slen])

            del in_mat, h_final, h_flat, h_sel, tgt_t, logits

    acc_norm_vec: list[int] = []
    l_ans_vec: list[float] = []
    for t_idx, t in enumerate(arc_tasks):
        lls = task_opt_ll[t_idx]
        chars = t["opt_chars"]
        a_lens = [len(a) for a in t["opt_a_ids"]]
        g_i = int(t["gold_idx"])
        norm_char = [ll / float(ch) for ll, ch in zip(lls, chars)]
        norm_tok = [ll / float(al) for ll, al in zip(lls, a_lens)]
        acc_norm_vec.append(1 if max(range(len(lls)), key=lambda k: norm_char[k]) == g_i else 0)
        l_ans_vec.append(_require_finite(norm_tok[g_i], "arc_l_ans"))

    return {
        "arc_acc_norm": sum(acc_norm_vec) / float(len(acc_norm_vec)),
        "arc_correct_count": sum(acc_norm_vec),
        "arc_total": len(acc_norm_vec),
        "arc_L_ans": sum(l_ans_vec) / float(len(l_ans_vec)),
        "arc_acc_norm_vec": acc_norm_vec,
        "arc_L_ans_vec": l_ans_vec,
        "tokens_processed": tokens_processed,
    }


def eval_real_kv_sqnr_and_walsh_stress(
    weights: dict[str, Any],
    wt_sqnr_seqs: Sequence[list[int]],
    kv_specs: Sequence[dict[str, Any]],
    dev: Any,
    *,
    walsh_n: int = 512,
    walsh_seed: int = 219601,
    real_walsh_alpha: float = 2.0,
    extra_walsh_specs: Sequence[dict[str, Any]] = (),
    body_ref_sink: int = 4,
) -> dict[str, Any]:
    """Measure exact per-layer L0..L27 K_full, K_signal & V SQNR + Walsh-Coherent KV Stress Probe."""
    import torch

    body_st = _require_strict_int(body_ref_sink, "body_ref_sink")
    _require(body_st >= 0, f"body_ref_sink must be >= 0, got {body_st}")

    n_layers = len(weights["layers"])
    bf16_spec = {"arm_name": "sqnr_capture", "mode": "bf16", "k_bias_sep": False, "sink_tokens": 0, "quant_calls": 0}
    quant_specs = [s for s in kv_specs if s["mode"] == "kv_2bit"]

    acc: dict[str, dict[str, dict[str, list[float]]]] = {}
    for s in quant_specs:
        an = str(s["arm_name"])
        acc[an] = {
            "K_full": {"sig": [0.0] * n_layers, "err": [0.0] * n_layers, "body_sig": [0.0] * n_layers, "body_err": [0.0] * n_layers},
            "K_signal": {"sig": [0.0] * n_layers, "err": [0.0] * n_layers, "body_sig": [0.0] * n_layers, "body_err": [0.0] * n_layers, "crest_sum": [0.0] * n_layers, "crest_cnt": [0.0] * n_layers},
            "V": {"sig": [0.0] * n_layers, "err": [0.0] * n_layers, "body_sig": [0.0] * n_layers, "body_err": [0.0] * n_layers, "crest_sum": [0.0] * n_layers, "crest_cnt": [0.0] * n_layers},
        }

    real_ksig_sample_l0: list[Any] = []
    tokens_processed = 0

    with torch.inference_mode():
        for seq in wt_sqnr_seqs:
            def _hook(l_idx: int, k_full: Any, k_sig_f32: Any, k_bias_rope_f32: Any, v_t: Any) -> None:
                if l_idx == 0 and sum(int(t.shape[0]) for t in real_ksig_sample_l0) < int(walsh_n):
                    real_ksig_sample_l0.append(k_sig_f32[0, :, body_st:, :].reshape(-1, QWEN2_HEAD_DIM).detach().float().cpu())
                kf_d = k_full.double()
                ks_d = k_sig_f32.double()
                vf_d = v_t.double()
                for s in quant_specs:
                    an = str(s["arm_name"])
                    k_hat, v_hat = roundtrip_kv_for_spec(k_full, k_sig_f32, k_bias_rope_f32, v_t, s, l_idx)
                    kh_d = k_hat.double()
                    vh_d = v_hat.double()

                    k_err_all = float((kf_d - kh_d).pow(2).sum().item())
                    k_err_body = float((kf_d[:, :, body_st:, :] - kh_d[:, :, body_st:, :]).pow(2).sum().item())
                    v_err_all = float((vf_d - vh_d).pow(2).sum().item())
                    v_err_body = float((vf_d[:, :, body_st:, :] - vh_d[:, :, body_st:, :]).pow(2).sum().item())

                    kf_sig_all = float(kf_d.pow(2).sum().item())
                    kf_sig_body = float(kf_d[:, :, body_st:, :].pow(2).sum().item())
                    ks_sig_all = float(ks_d.pow(2).sum().item())
                    ks_sig_body = float(ks_d[:, :, body_st:, :].pow(2).sum().item())
                    v_sig_all = float(vf_d.pow(2).sum().item())
                    v_sig_body = float(vf_d[:, :, body_st:, :].pow(2).sum().item())

                    akf = acc[an]["K_full"]
                    akf["sig"][l_idx] += kf_sig_all
                    akf["err"][l_idx] += k_err_all
                    akf["body_sig"][l_idx] += kf_sig_body
                    akf["body_err"][l_idx] += k_err_body

                    aks = acc[an]["K_signal"]
                    aks["sig"][l_idx] += ks_sig_all
                    aks["err"][l_idx] += k_err_all
                    aks["body_sig"][l_idx] += ks_sig_body
                    aks["body_err"][l_idx] += k_err_body

                    av = acc[an]["V"]
                    av["sig"][l_idx] += v_sig_all
                    av["err"][l_idx] += v_err_all
                    av["body_sig"][l_idx] += v_sig_body
                    av["body_err"][l_idx] += v_err_body

                    # Crest factor of quantized body input in rotated domain
                    k_in_body = k_sig_f32[:, :, body_st:, :].float() if bool(s["k_bias_sep"]) else k_full[:, :, body_st:, :].float()
                    rk = s["k_fwd"][l_idx]
                    yk = k_in_body if rk is None else (k_in_body @ rk.T)
                    ck = yk.abs().amax(dim=-1) / yk.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
                    aks["crest_sum"][l_idx] += float(ck.double().sum().item())
                    aks["crest_cnt"][l_idx] += float(ck.numel())

                    v_in_body = v_t[:, :, body_st:, :].float()
                    rv = s["v_fwd"][l_idx]
                    yv = v_in_body if rv is None else (v_in_body @ rv.T)
                    cv = yv.abs().amax(dim=-1) / yv.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
                    av["crest_sum"][l_idx] += float(cv.double().sum().item())
                    av["crest_cnt"][l_idx] += float(cv.numel())

            in_t = torch.tensor([seq], device=dev, dtype=torch.long)
            _ = forward_qwen2_hidden(in_t, weights, bf16_spec, capture_kv_hook=_hook)
            tokens_processed += len(seq)
            del in_t

    real_kv_metrics: dict[str, Any] = {}
    for s in quant_specs:
        an = str(s["arm_name"])
        arm_m: dict[str, Any] = {}
        for kind in ("K_full", "K_signal", "V"):
            ak = acc[an][kind]
            tot_sig = sum(ak["sig"])
            tot_err = sum(ak["err"])
            body_sig = sum(ak["body_sig"])
            body_err = sum(ak["body_err"])
            tot_sqnr = 10.0 * math.log10(max(tot_sig, 1e-30) / max(tot_err, 1e-30))
            body_sqnr = 10.0 * math.log10(max(body_sig, 1e-30) / max(body_err, 1e-30))
            layer_sqnrs = [
                10.0 * math.log10(max(ak["sig"][l], 1e-30) / max(ak["err"][l], 1e-30))
                for l in range(n_layers)
            ]
            entry: dict[str, Any] = {
                "pooled_sqnr_db": _require_finite(tot_sqnr, f"{an}_{kind}_sqnr"),
                "body_pooled_sqnr_db": _require_finite(body_sqnr, f"{an}_{kind}_body_sqnr"),
                "layer_mean_sqnr_db": _require_finite(sum(layer_sqnrs) / float(n_layers), f"{an}_{kind}_mean"),
                "layer_min_sqnr_db": _require_finite(min(layer_sqnrs), f"{an}_{kind}_min"),
                "layer_max_sqnr_db": _require_finite(max(layer_sqnrs), f"{an}_{kind}_max"),
                "layer_sqnr_db": [_require_finite(v, f"{an}_{kind}_l{i}") for i, v in enumerate(layer_sqnrs)],
            }
            if "crest_sum" in ak:
                entry["mean_crest_factor"] = _require_finite(
                    sum(ak["crest_sum"]) / max(sum(ak["crest_cnt"]), 1.0),
                    f"{an}_{kind}_crest",
                )
            arm_m[kind] = entry
        real_kv_metrics[an] = arm_m

    # Build Adversarial Walsh-Coherent KV Stress Probes (transform-agnostic, exact seeded)
    h128_f64, _outer_h163, inner_blk_h16_f64, _, h16_f64 = _build_base_hadamard_tensors_f64()
    gen = torch.Generator(device="cpu").manual_seed(int(walsh_seed))

    x_w128 = 0.05 * torch.randn((int(walsh_n), 128), generator=gen, dtype=torch.float64)
    for i in range(int(walsh_n)):
        x_w128[i] += 10.0 * h128_f64[i % 128]

    x_bw16 = 0.05 * torch.randn((int(walsh_n), 128), generator=gen, dtype=torch.float64)
    for i in range(int(walsh_n)):
        blk = i % 8
        row = (i // 8) % 16
        x_bw16[i, blk * 16 : (blk + 1) * 16] += 10.0 * h16_f64[row]

    real_k_mat = torch.cat(real_ksig_sample_l0, dim=0)[: int(walsh_n)].double()
    k_norms = torch.linalg.vector_norm(real_k_mat, dim=-1, keepdim=True).clamp_min(1e-6)
    x_real_walsh = real_k_mat.clone()
    for i in range(int(real_k_mat.shape[0])):
        x_real_walsh[i] += float(real_walsh_alpha) * k_norms[i, 0] * h128_f64[i % 128]

    r_sylv_2stage_unsig = (h128_f64 @ inner_blk_h16_f64).to(device=dev, dtype=torch.float32)

    walsh_specs_all = [*[s for s in quant_specs if s["rot"] != "r5_decoy"], *list(extra_walsh_specs)]
    walsh_stress: dict[str, dict[str, Any]] = {}
    probes = (
        ("global_walsh_128", x_w128.to(device=dev, dtype=torch.bfloat16)),
        ("block_walsh_16", x_bw16.to(device=dev, dtype=torch.bfloat16)),
        ("real_kv_plus_walsh_outlier", x_real_walsh.to(device=dev, dtype=torch.bfloat16)),
    )

    with torch.inference_mode():
        for s in walsh_specs_all:
            an = str(s["arm_name"])
            p_res: dict[str, Any] = {}
            sqnr_list: list[float] = []
            for p_name, x_probe in probes:
                xf = x_probe.float()
                r_fwd = s["k_fwd"][0]
                r_inv = s["k_inv"][0]
                yf = xf if r_fwd is None else (xf @ r_fwd.T)
                rms = yf.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
                crest = float((yf.abs().amax(dim=-1) / rms).double().mean().item())
                pk, sc = pack_2bit_kv_tensor(x_probe, r_fwd, s["k_centroids"], opt_scale_iters=int(s["opt_scale_iters"]))
                x_hat = unpack_2bit_kv_tensor(pk, sc, r_inv, s["k_centroids"], torch.float32)
                sig_v = float(xf.double().pow(2).sum().item())
                err_v = float((xf.double() - x_hat.double()).pow(2).sum().item())
                db = 10.0 * math.log10(max(sig_v, 1e-30) / max(err_v, 1e-30))
                sqnr_list.append(db)
                p_res[p_name] = {
                    "sqnr_db": _require_finite(db, f"walsh_{an}_{p_name}"),
                    "mean_crest": _require_finite(crest, f"walsh_crest_{an}_{p_name}"),
                }
            p_res["composite_mean_sqnr_db"] = _require_finite(sum(sqnr_list) / float(len(sqnr_list)), f"walsh_comp_{an}")
            walsh_stress[an] = p_res

        eye_probes = torch.eye(128, device=dev, dtype=torch.bfloat16)
        y_u2 = eye_probes.float() @ r_sylv_2stage_unsig.T
        crest_u2 = float((y_u2.abs().amax(dim=-1) / y_u2.pow(2).mean(dim=-1).sqrt()).double().mean().item())
        had_spec = next((s for s in quant_specs if s["arm_name"] in ("had163_kbias_sink4", "slqw_had163_kbias_sink4")), None)
        crest_had_ek = 0.0
        if had_spec is not None:
            y_h = eye_probes.float() @ had_spec["k_fwd"][0].T
            crest_had_ek = float((y_h.abs().amax(dim=-1) / y_h.pow(2).mean(dim=-1).sqrt()).double().mean().item())

    return {
        "real_kv_metrics": real_kv_metrics,
        "walsh_stress": walsh_stress,
        "s216_unsigned_2stage_ek_crest": _require_finite(crest_u2, "crest_u2"),
        "had163_rht_ek_crest": _require_finite(crest_had_ek, "crest_had_ek"),
        "tokens_processed": tokens_processed,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Verdict & Report Derivation (--check & --run-live-gpu Shared)
# ---------------------------------------------------------------------------

def _validate_prereg_and_arm_config(prereg: dict[str, Any], alg: dict[str, Any]) -> list[str]:
    _require(isinstance(prereg, dict), "prereg must be a dict")
    _require(prereg.get("schema") == PREREG_SCHEMA, f"Bad prereg schema: {prereg.get('schema')!r}")
    _require(prereg.get("track") == TRACK_NAME, f"Bad prereg track: {prereg.get('track')!r}")
    _require(prereg.get("experiment") == EXPERIMENT_ID, f"Bad prereg experiment: {prereg.get('experiment')!r}")
    _require(prereg.get("model") == "Qwen/Qwen2.5-1.5B-Instruct", f"Bad prereg model: {prereg.get('model')!r}")
    _require(prereg.get("model_snapshot") == MODEL_SNAPSHOT_SHA, "Bad prereg model_snapshot")
    _require(prereg.get("siliqwen2_slqw_filename") == SLQW_FILENAME, "Bad prereg siliqwen2_slqw_filename")

    qcfg = prereg["kv_quant_config"]
    _require(_require_strict_int(qcfg.get("bits_per_elem"), "qcfg.bits_per_elem") == 2, "Expected 2-bit kv_quant_config")
    _require(_require_strict_int(qcfg.get("scale_bits"), "qcfg.scale_bits") == 8, "Expected 8-bit scale")
    _require(qcfg.get("scale_format") == "float8_e5m2", f"Unexpected scale_format: {qcfg.get('scale_format')!r}")
    _require(_require_strict_int(qcfg.get("group_size"), "qcfg.group_size") == QWEN2_HEAD_DIM, "Unexpected group_size")
    _require(_require_strict_int(qcfg.get("sink_tokens"), "qcfg.sink_tokens") == 4, "Unexpected sink_tokens")
    _require(_require_strict_int(qcfg.get("ref_context_len"), "qcfg.ref_context_len") == 2048, "Unexpected ref_context_len")
    _require(_require_strict_int(qcfg.get("bf16_bytes_per_head_vec"), "qcfg.bf16_bytes") == 256, "Unexpected bf16 vec bytes")
    _require(_require_strict_int(qcfg.get("exact_body_bytes_per_head_vec"), "qcfg.body_bytes") == 33, "Unexpected body vec bytes")
    _require(
        _require_strict_int(qcfg.get("exact_sink4_l2048_bytes_per_head"), "qcfg.l2048_bytes")
        == int(alg["sink4_l2048_bytes_per_head"]),
        "Prereg l2048_bytes mismatch vs exact algebra",
    )
    _require(_require_finite(qcfg.get("k_bias_extra_bpw"), "qcfg.k_bias_extra_bpw") == 0.0, "Expected 0-bpw k_bias")
    _require(
        abs(_require_finite(qcfg.get("exact_body_bpw"), "qcfg.body_bpw") - float(alg["body_bpw_float"])) < 1e-12,
        "Prereg body_bpw mismatch",
    )
    _require(
        abs(_require_finite(qcfg.get("exact_sink4_l2048_bpw"), "qcfg.sink4_bpw") - float(alg["sink4_l2048_bpw_float"])) < 1e-12,
        "Prereg sink4 bpw mismatch",
    )
    _require(
        abs(_require_finite(qcfg.get("exact_sink4_l2048_compression"), "qcfg.sink4_comp") - float(alg["sink4_l2048_compression_float"])) < 1e-12,
        "Prereg sink4 compression mismatch",
    )

    anch = prereg["immutable_anchors"]
    _require(anch.get("energy_power_status") == "UNCONTROLLED_LAPTOP_NOT_CLAIMED", "Bad energy_power_status anchor")
    _require(_require_strict_int(anch.get("explicit_bos_token_id"), "explicit_bos_token_id") == QWEN2_BOS_TOKEN_ID, "Bad explicit_bos_token_id")
    _require(_require_finite(anch.get("nvml_min_hz"), "nvml_min_hz") == 50.0, "Bad nvml_min_hz anchor")
    _require(_require_strict_int(anch.get("nvml_min_samples"), "nvml_min_samples") == 10, "Bad nvml_min_samples anchor")
    _require(_require_strict_bool(anch.get("require_slqw_exact_dequant"), "require_slqw_exact_dequant") is True, "Bad require_slqw_exact_dequant")
    _require(_require_strict_bool(anch.get("require_true_2bit_packing"), "require_true_2bit_packing") is True, "Bad require_true_2bit_packing")
    _require(_require_strict_bool(anch.get("require_zero_backprop"), "require_zero_backprop") is True, "Bad require_zero_backprop")
    _require(abs(_require_finite(anch.get("slqw_base_bpw"), "slqw_base_bpw") - 4.7304) < 1e-9, "Bad slqw_base_bpw anchor")
    _require(_require_strict_int(anch.get("slqw_rot_mode"), "slqw_rot_mode") == 1, "Bad slqw_rot_mode anchor")

    arms_cfg = prereg["arms"]
    bf16_phase = list(arms_cfg["bf16_phase"])
    slqw_phase = list(arms_cfg["slqw_phase"])
    arms_req = list(arms_cfg["all"])
    _require(all(type(x) is str for x in [*bf16_phase, *slqw_phase, *arms_req]), "Non-string arm name in prereg")
    _require(len(bf16_phase) == len(set(bf16_phase)) == 8, "Bad bf16_phase arm list")
    _require(len(slqw_phase) == len(set(slqw_phase)) == 3, "Bad slqw_phase arm list")
    _require(set(bf16_phase).isdisjoint(set(slqw_phase)), "Overlapping phase arm lists")
    _require(arms_req == [*bf16_phase, *slqw_phase], "prereg arms.all != bf16_phase + slqw_phase")
    _require(set(ARM_CONFIG_TABLE.keys()) == set(arms_req) | {"sylvester_h128_ref"}, "ARM_CONFIG_TABLE mismatch vs prereg arms")

    expected_arm_specs: dict[str, tuple[str, str, bool, int, float]] = {
        "bf16_kv": ("bf16", "none", False, 0, 1.0),
        "s219_had163_raw": ("kv_2bit", "had163_rht", False, 0, 1.0),
        "ablation_a_had163_kbias_only": ("kv_2bit", "had163_rht", True, 0, 1.0),
        "ablation_b_had163_sink4_only": ("kv_2bit", "had163_rht", False, 4, 1.0),
        "unrot_kbias_sink4": ("kv_2bit", "unrot", True, 4, 1.0),
        "sylvester_rht_kbias_sink4": ("kv_2bit", "sylvester_rht", True, 4, 1.0),
        "had163_kbias_sink4": ("kv_2bit", "had163_rht", True, 4, 1.0),
        "r5_decoy_kbias_sink4": ("kv_2bit", "r5_decoy", True, 4, -1.0),
        "slqw_bf16_kv": ("bf16", "none", False, 0, 1.0),
        "slqw_unrot_kbias_sink4": ("kv_2bit", "unrot", True, 4, 1.0),
        "slqw_had163_kbias_sink4": ("kv_2bit", "had163_rht", True, 4, 1.0),
    }
    for an in arms_req:
        cfg_actual = ARM_CONFIG_TABLE[an]
        mode_e, rot_e, kb_e, sn_e, bs_e = expected_arm_specs[an]
        _require(
            cfg_actual["mode"] == mode_e
            and cfg_actual["rot"] == rot_e
            and cfg_actual["k_bias_sep"] is kb_e
            and cfg_actual["sink_tokens"] == sn_e
            and cfg_actual["bias_sign"] == bs_e,
            f"ARM_CONFIG_TABLE tampering detected for {an}: {cfg_actual}",
        )
    return arms_req


def _validate_arm_vectors_and_cache(
    an: str,
    ad: dict[str, Any],
    acfg: dict[str, Any],
    prereg: dict[str, Any],
) -> None:
    _require(isinstance(ad, dict), f"Arm {an} data must be dict")
    qcfg = prereg["kv_quant_config"]
    wt_cfg = prereg["benchmarks"]["wikitext2"]
    pk_cfg = prereg["benchmarks"]["passkey_niah"]
    arc_cfg = prereg["benchmarks"]["arc_challenge"]

    # 1. Quantizer call counts & live L=2048 bit-packed byte accounting
    q_calls = _require_strict_int(ad.get("quant_calls"), f"{an}.quant_calls")
    if acfg["mode"] == "kv_2bit":
        _require(q_calls > 0, f"Expected quant_calls > 0 for 2-bit arm {an}, got {q_calls}")
    else:
        _require(q_calls == 0, f"Expected quant_calls == 0 for bf16 arm {an}, got {q_calls}")

    ref_len = _require_strict_int(qcfg["ref_context_len"], "ref_context_len")
    bf16_vec_b = _require_strict_int(qcfg["bf16_bytes_per_head_vec"], "bf16_bytes_per_head_vec")
    body_vec_b = _require_strict_int(qcfg["exact_body_bytes_per_head_vec"], "exact_body_bytes_per_head_vec")
    live_b = _require_strict_int(ad.get("live_cache_prefill_bytes_l2048"), f"{an}.live_cache_prefill_bytes_l2048")
    bf16_b = _require_strict_int(ad.get("bf16_prefill_bytes_l2048"), f"{an}.bf16_prefill_bytes_l2048")
    per_batch_bf16 = QWEN2_NUM_LAYERS * 2 * QWEN2_NUM_KV_HEADS * ref_len * bf16_vec_b
    _require(bf16_b > 0 and bf16_b % per_batch_bf16 == 0, f"Invalid bf16_prefill_bytes_l2048 for {an}: {bf16_b}")
    bsz = bf16_b // per_batch_bf16
    if acfg["mode"] == "bf16":
        exp_live_b = bf16_b
        exp_comp_q = Fraction(1, 1)
        exp_bpw_q = Fraction(16, 1)
    else:
        sn = _require_strict_int(acfg["sink_tokens"], f"{an}.sink_tokens")
        exp_live_b = bsz * QWEN2_NUM_LAYERS * 2 * QWEN2_NUM_KV_HEADS * (sn * bf16_vec_b + (ref_len - sn) * body_vec_b)
        exp_comp_q = Fraction(bf16_b, exp_live_b)
        exp_bpw_q = Fraction(16, 1) / exp_comp_q
    _require(live_b == exp_live_b, f"Live prefill bytes mismatch for {an}: {live_b} != {exp_live_b}")
    bpw_val = _require_finite(ad.get("live_cache_bpw_l2048"), f"{an}.live_cache_bpw_l2048")
    comp_val = _require_finite(ad.get("live_cache_compression_ratio_l2048"), f"{an}.live_cache_compression_ratio_l2048")
    final_comp = _require_finite(ad.get("live_cache_final_compression_ratio"), f"{an}.live_cache_final_compression_ratio")
    _require(abs(bpw_val - float(exp_bpw_q)) < 1e-9, f"Live bpw mismatch for {an}: {bpw_val} vs {float(exp_bpw_q)}")
    _require(abs(comp_val - float(exp_comp_q)) < 1e-9, f"Live compression mismatch for {an}: {comp_val} vs {float(exp_comp_q)}")
    if acfg["mode"] == "bf16":
        _require(abs(final_comp - 1.0) < 1e-9, f"Expected final_comp==1.0 for bf16 arm {an}, got {final_comp}")
    else:
        _require(final_comp >= float(exp_comp_q) - 1e-9, f"Final compression below prefill ratio for {an}: {final_comp}")

    # 2. WT2 raw vector length & mean/PPL parity
    wt2_seqs = _require_strict_int(wt_cfg["eval_seqs"], "wt2.eval_seqs")
    wt2_slen = _require_strict_int(wt_cfg["eval_seq_len"], "wt2.eval_seq_len")
    seq_nlls = ad.get("wt2_seq_nlls")
    _require(isinstance(seq_nlls, list) and len(seq_nlls) == wt2_seqs, f"Bad wt2_seq_nlls length for {an}")
    nlls_f = [_require_finite(x, f"{an}.wt2_seq_nlls") for x in seq_nlls]
    wt2_toks = _require_strict_int(ad.get("wt2_eval_tokens"), f"{an}.wt2_eval_tokens")
    _require(wt2_toks == wt2_seqs * (wt2_slen - 1), f"Bad wt2_eval_tokens for {an}: {wt2_toks}")
    calc_mean_nll = sum(nlls_f) / float(wt2_seqs)
    _require(calc_mean_nll <= 700.0, f"WT2 calc_mean_nll overflow limit exceeded for {an}: {calc_mean_nll}")
    mean_nll_val = _require_finite(ad.get("wt2_mean_nll"), f"{an}.wt2_mean_nll")
    _require(abs(mean_nll_val - calc_mean_nll) <= 1e-12, f"wt2_mean_nll mismatch vs raw vector for {an}")
    calc_ppl = math.exp(calc_mean_nll)
    ppl_val = _require_finite(ad.get("wt2_ppl"), f"{an}.wt2_ppl")
    _require(abs(ppl_val - calc_ppl) <= 1e-11 * max(1.0, calc_ppl), f"wt2_ppl mismatch vs raw vector for {an}")

    # 3. Passkey raw binary hits & length/depth breakdown parity
    pk_total = _require_strict_int(pk_cfg["total_items"], "passkey.total_items")
    ctx_lens = [_require_strict_int(x, "passkey.context_lengths") for x in pk_cfg["context_lengths"]]
    depths_pct = [_require_strict_int(x, "passkey.depths_pct") for x in pk_cfg["depths_pct"]]
    per_cell = _require_strict_int(pk_cfg["items_per_depth_per_len"], "passkey.items_per_depth_per_len")
    _require(pk_total == len(ctx_lens) * len(depths_pct) * per_cell, "Prereg passkey count inconsistent")
    pk_hits = ad.get("passkey_hits")
    _require(isinstance(pk_hits, list) and len(pk_hits) == pk_total, f"Bad passkey_hits length for {an}")
    hits_i = [_require_strict_int(x, f"{an}.passkey_hits") for x in pk_hits]
    _require(all(x in (0, 1) for x in hits_i), f"Non-binary value in passkey_hits for {an}")
    pk_corr = _require_strict_int(ad.get("passkey_correct_count"), f"{an}.passkey_correct_count")
    pk_tot_arm = _require_strict_int(ad.get("passkey_total"), f"{an}.passkey_total")
    _require(pk_tot_arm == pk_total and pk_corr == sum(hits_i), f"Passkey count mismatch for {an}")
    pk_acc_val = _require_finite(ad.get("passkey_acc"), f"{an}.passkey_acc")
    _require(abs(pk_acc_val - (float(pk_corr) / float(pk_total))) <= 1e-12, f"passkey_acc mismatch for {an}")

    by_len = ad.get("passkey_by_len")
    by_depth = ad.get("passkey_by_depth")
    _require(isinstance(by_len, dict) and set(by_len.keys()) == {str(cl) for cl in ctx_lens}, f"Bad passkey_by_len keys for {an}")
    _require(isinstance(by_depth, dict) and set(by_depth.keys()) == {str(d) for d in depths_pct}, f"Bad passkey_by_depth keys for {an}")
    n_per_len = len(depths_pct) * per_cell
    for li, cl in enumerate(ctx_lens):
        sub = hits_i[li * n_per_len : (li + 1) * n_per_len]
        _require(abs(_require_finite(by_len[str(cl)], f"{an}.by_len.{cl}") - (sum(sub) / float(n_per_len))) <= 1e-12, f"passkey_by_len mismatch for {an}.{cl}")
    for di, dp in enumerate(depths_pct):
        sub_d: list[int] = []
        for li in range(len(ctx_lens)):
            st = li * n_per_len + di * per_cell
            sub_d.extend(hits_i[st : st + per_cell])
        _require(abs(_require_finite(by_depth[str(dp)], f"{an}.by_depth.{dp}") - (sum(sub_d) / float(len(sub_d)))) <= 1e-12, f"passkey_by_depth mismatch for {an}.{dp}")

    # 4. ARC raw vectors & mean parity
    arc_total_exp = _require_strict_int(arc_cfg["eval_items"], "arc.eval_items")
    arc_vec = ad.get("arc_acc_norm_vec")
    _require(isinstance(arc_vec, list) and len(arc_vec) == arc_total_exp, f"Bad arc_acc_norm_vec length for {an}")
    arc_i = [_require_strict_int(x, f"{an}.arc_acc_norm_vec") for x in arc_vec]
    _require(all(x in (0, 1) for x in arc_i), f"Non-binary value in arc_acc_norm_vec for {an}")
    arc_corr = _require_strict_int(ad.get("arc_correct_count"), f"{an}.arc_correct_count")
    arc_tot = _require_strict_int(ad.get("arc_total"), f"{an}.arc_total")
    _require(arc_tot == arc_total_exp and arc_corr == sum(arc_i), f"ARC count mismatch for {an}")
    arc_acc_val = _require_finite(ad.get("arc_acc_norm"), f"{an}.arc_acc_norm")
    _require(abs(arc_acc_val - (float(arc_corr) / float(arc_total_exp))) <= 1e-12, f"arc_acc_norm mismatch for {an}")

    lans_vec = ad.get("arc_L_ans_vec")
    _require(isinstance(lans_vec, list) and len(lans_vec) == arc_total_exp, f"Bad arc_L_ans_vec length for {an}")
    lans_f = [_require_finite(x, f"{an}.arc_L_ans_vec") for x in lans_vec]
    lans_val = _require_finite(ad.get("arc_L_ans"), f"{an}.arc_L_ans")
    _require(abs(lans_val - (sum(lans_f) / float(arc_total_exp))) <= 1e-12, f"arc_L_ans mismatch for {an}")


def _validate_sqnr_and_walsh(
    prereg: dict[str, Any],
    outcomes: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    bf16_2bit = {an for an in prereg["arms"]["bf16_phase"] if ARM_CONFIG_TABLE[an]["mode"] == "kv_2bit"}
    slqw_2bit = {an for an in prereg["arms"]["slqw_phase"] if ARM_CONFIG_TABLE[an]["mode"] == "kv_2bit"}
    sqnr_bf16 = outcomes.get("sqnr_and_walsh_bf16", {}).get("real_kv_metrics")
    sqnr_slqw = outcomes.get("sqnr_and_walsh_slqw", {}).get("real_kv_metrics")
    _require(isinstance(sqnr_bf16, dict) and set(sqnr_bf16.keys()) == bf16_2bit, "Missing/extra arms in sqnr_and_walsh_bf16.real_kv_metrics")
    _require(isinstance(sqnr_slqw, dict) and set(sqnr_slqw.keys()) == slqw_2bit, "Missing/extra arms in sqnr_and_walsh_slqw.real_kv_metrics")
    _require(set(sqnr_bf16.keys()).isdisjoint(set(sqnr_slqw.keys())), "Overlapping SQNR keys across phases")

    all_sqnr = {**sqnr_bf16, **sqnr_slqw}
    for an, arm_sq in all_sqnr.items():
        _require(isinstance(arm_sq, dict), f"Bad SQNR entry for {an}")
        for kind in ("K_full", "K_signal", "V"):
            _require(kind in arm_sq and isinstance(arm_sq[kind], dict), f"Missing {kind} SQNR for {an}")
            d = arm_sq[kind]
            _require_finite(d.get("pooled_sqnr_db"), f"{an}.{kind}.pooled_sqnr_db")
            _require_finite(d.get("body_pooled_sqnr_db"), f"{an}.{kind}.body_pooled_sqnr_db")
            lsq = d.get("layer_sqnr_db")
            _require(isinstance(lsq, list) and len(lsq) == QWEN2_NUM_LAYERS, f"Bad layer_sqnr_db len for {an}.{kind}")
            lsq_f = [_require_finite(v, f"{an}.{kind}.layer_sqnr_db") for v in lsq]
            _require(abs(_require_finite(d.get("layer_mean_sqnr_db"), f"{an}.{kind}.mean") - (sum(lsq_f) / float(QWEN2_NUM_LAYERS))) <= 1e-12, f"SQNR mean mismatch for {an}.{kind}")
            _require(abs(_require_finite(d.get("layer_min_sqnr_db"), f"{an}.{kind}.min") - min(lsq_f)) <= 1e-12, f"SQNR min mismatch for {an}.{kind}")
            _require(abs(_require_finite(d.get("layer_max_sqnr_db"), f"{an}.{kind}.max") - max(lsq_f)) <= 1e-12, f"SQNR max mismatch for {an}.{kind}")
            if kind in ("K_signal", "V"):
                _require_finite(d.get("mean_crest_factor"), f"{an}.{kind}.mean_crest_factor")

    walsh_bf16 = outcomes.get("sqnr_and_walsh_bf16", {}).get("walsh_stress")
    _require(isinstance(walsh_bf16, dict), "Missing walsh_stress dict")
    for req_w in ("unrot_kbias_sink4", "sylvester_h128_ref", "sylvester_rht_kbias_sink4", "had163_kbias_sink4"):
        _require(req_w in walsh_bf16, f"Missing {req_w} in walsh_stress")
    for wn, wd in walsh_bf16.items():
        _require(isinstance(wd, dict), f"Bad walsh entry for {wn}")
        p_vals = [
            _require_finite(wd.get(pk, {}).get("sqnr_db"), f"walsh.{wn}.{pk}.sqnr_db")
            for pk in ("global_walsh_128", "block_walsh_16", "real_kv_plus_walsh_outlier")
        ]
        for pk in ("global_walsh_128", "block_walsh_16", "real_kv_plus_walsh_outlier"):
            _require_finite(wd[pk].get("mean_crest"), f"walsh.{wn}.{pk}.mean_crest")
        comp_w = _require_finite(wd.get("composite_mean_sqnr_db"), f"walsh.{wn}.composite_mean_sqnr_db")
        _require(abs(comp_w - (sum(p_vals) / 3.0)) <= 1e-12, f"Walsh composite mismatch for {wn}")
    return all_sqnr, walsh_bf16


def derive_verdict_from_outcomes(
    prereg: dict[str, Any],
    prereg_sha: str,
    outcomes: dict[str, Any],
    outcomes_sha: str,
    tdir: Path,
) -> dict[str, Any]:
    """Deterministically derive KG-1..KG-4 & verdict strictly in pure stdlib."""
    py_hyg = scan_python_ast_and_hygiene(Path(__file__).resolve())
    dir_hyg = scan_track_text_hygiene(tdir)
    _require(isinstance(outcomes, dict), "paired_outcomes must be a dict")
    _require(outcomes.get("schema") == OUTCOMES_SCHEMA, f"Bad outcomes schema: {outcomes.get('schema')!r}")
    _require(outcomes.get("track") == TRACK_NAME, f"Bad outcomes track: {outcomes.get('track')!r}")
    _require(outcomes.get("experiment") == EXPERIMENT_ID, f"Bad outcomes experiment: {outcomes.get('experiment')!r}")
    _require(outcomes.get("prereg_sha256") == prereg_sha, "paired_outcomes prereg_sha256 mismatch")

    qcfg = prereg["kv_quant_config"]
    alg = verify_exact_rope_had163_and_bpw(
        _require_strict_int(qcfg["d_seed_base"], "qcfg.d_seed_base"),
        _require_strict_int(qcfg["sink_tokens"], "qcfg.sink_tokens"),
        _require_strict_int(qcfg["ref_context_len"], "qcfg.ref_context_len"),
    )
    arms_req = _validate_prereg_and_arm_config(prereg, alg)

    arm_data = outcomes.get("arms", {})
    _require(isinstance(arm_data, dict), "Missing arms dict in paired_outcomes")
    _require(set(arm_data.keys()) == set(arms_req), "Missing or unexpected arms in paired_outcomes")
    for an in arms_req:
        _validate_arm_vectors_and_cache(an, arm_data[an], ARM_CONFIG_TABLE[an], prereg)
    all_sqnr, walsh_bf16 = _validate_sqnr_and_walsh(prereg, outcomes)

    kg1_cfg = prereg["kill_gates"]["KG-1"]
    kg2_cfg = prereg["kill_gates"]["KG-2"]
    kg3_cfg = prereg["kill_gates"]["KG-3"]
    kg4_cfg = prereg["kill_gates"]["KG-4"]
    anch = prereg["immutable_anchors"]
    _require(_require_strict_bool(kg4_cfg.get("require_nvml_telemetry"), "kg4.require_nvml_telemetry") is True, "Bad KG-4 nvml flag")
    _require(_require_strict_bool(kg4_cfg.get("require_zero_post_teardown_alloc"), "kg4.require_zero_post_teardown_alloc") is True, "Bad KG-4 teardown flag")

    a_bf16 = arm_data["bf16_kv"]
    a_raw = arm_data["s219_had163_raw"]
    a_ab_a = arm_data["ablation_a_had163_kbias_only"]
    a_ab_b = arm_data["ablation_b_had163_sink4_only"]
    a_unrot = arm_data["unrot_kbias_sink4"]
    a_sylv = arm_data["sylvester_rht_kbias_sink4"]
    a_prim = arm_data["had163_kbias_sink4"]
    a_r5 = arm_data["r5_decoy_kbias_sink4"]
    a_s_bf16 = arm_data["slqw_bf16_kv"]
    a_s_unrot = arm_data["slqw_unrot_kbias_sink4"]
    a_s_prim = arm_data["slqw_had163_kbias_sink4"]

    # Exact bitwidth & live cache checks
    sink4_bpw = float(alg["sink4_l2048_bpw_float"])
    sink4_comp = float(alg["sink4_l2048_compression_float"])
    live_bpw_prim = _require_finite(a_prim["live_cache_bpw_l2048"], "prim_live_bpw")
    live_comp_prim = _require_finite(a_prim["live_cache_compression_ratio_l2048"], "prim_live_comp")
    _require(abs(live_bpw_prim - sink4_bpw) < 1e-9, f"Live bpw mismatch: {live_bpw_prim} vs {sink4_bpw}")
    _require(abs(live_comp_prim - sink4_comp) < 1e-9, f"Live comp mismatch: {live_comp_prim} vs {sink4_comp}")

    # KG-1: Rescue from S219 Collapse at ~2.09 bpw / 7.66x
    bf16_ppl = _require_finite(a_bf16["wt2_ppl"], "bf16_ppl")
    raw_ppl = _require_finite(a_raw["wt2_ppl"], "raw_ppl")
    prim_ppl = _require_finite(a_prim["wt2_ppl"], "prim_ppl")
    unrot_ppl = _require_finite(a_unrot["wt2_ppl"], "unrot_ppl")
    r5_ppl = _require_finite(a_r5["wt2_ppl"], "r5_ppl")

    raw_deg = raw_ppl - bf16_ppl
    prim_deg = prim_ppl - bf16_ppl
    collapse_elim_frac = ((raw_deg - prim_deg) / raw_deg) if raw_deg > 0.0 else 0.0

    n_perm = _require_strict_int(kg1_cfg["n_perm"], "kg1.n_perm")
    pseed = _require_strict_int(kg1_cfg["perm_seed_base"], "kg1.perm_seed_base")

    # Paired stats: Primary vs S219 raw, vs Unrotated+fix, vs R5 decoy
    pk_prim_vs_raw = exact_mcnemar_one_sided_gt(a_prim["passkey_hits"], a_raw["passkey_hits"])
    pk_prim_vs_unrot = exact_mcnemar_one_sided_gt(a_prim["passkey_hits"], a_unrot["passkey_hits"])
    pk_prim_vs_r5 = exact_mcnemar_one_sided_gt(a_prim["passkey_hits"], a_r5["passkey_hits"])
    # For WT2 NLL, lower is better => test H1: mean(baseline_nll - prim_nll) > 0
    wt2_prim_vs_unrot = paired_sign_flip_p(a_unrot["wt2_seq_nlls"], a_prim["wt2_seq_nlls"], seed=pseed + 1, n_perm=n_perm)
    wt2_prim_vs_r5 = paired_sign_flip_p(a_r5["wt2_seq_nlls"], a_prim["wt2_seq_nlls"], seed=pseed + 2, n_perm=n_perm)

    prim_pk = _require_finite(a_prim["passkey_acc"], "prim_pk")
    r5_pk = _require_finite(a_r5["passkey_acc"], "r5_pk")
    unrot_pk = _require_finite(a_unrot["passkey_acc"], "unrot_pk")

    kg1_checks = {
        "bpw_ok": sink4_bpw <= float(kg1_cfg["max_bpw_l2048"]) and live_comp_prim >= float(kg1_cfg["min_compression_l2048"]),
        "wt2_ppl_ok": prim_ppl <= float(kg1_cfg["max_primary_wt2_ppl"]) and collapse_elim_frac >= float(kg1_cfg["min_collapse_elim_frac"]),
        "passkey_rescue_ok": prim_pk >= float(kg1_cfg["min_primary_passkey_acc"]) and pk_prim_vs_raw["p_one_sided"] < float(kg1_cfg["p_collapse_threshold"]),
        "beats_unrot_wt2_ok": prim_ppl < unrot_ppl and wt2_prim_vs_unrot["p_one_sided"] < float(kg1_cfg["p_threshold"]),
        "beats_unrot_pk_ok": prim_pk > unrot_pk and pk_prim_vs_unrot["p_one_sided"] < float(kg1_cfg["p_threshold"]),
        "beats_r5_ok": (
            r5_ppl > float(kg1_cfg["min_r5_wt2_ppl"])
            and r5_pk <= float(kg1_cfg["max_r5_passkey_acc"])
            and wt2_prim_vs_r5["p_one_sided"] < float(kg1_cfg["p_threshold"])
            and pk_prim_vs_r5["p_one_sided"] < float(kg1_cfg["p_threshold"])
        ),
    }
    kg1_pass = all(kg1_checks.values())

    # KG-2: Ablation Separation & Had.16.3 vs Sylvester RHT Parity + Walsh Stress
    ab_a_ppl = _require_finite(a_ab_a["wt2_ppl"], "ab_a_ppl")
    ab_a_pk = _require_finite(a_ab_a["passkey_acc"], "ab_a_pk")
    ab_b_ppl = _require_finite(a_ab_b["wt2_ppl"], "ab_b_ppl")
    ab_b_pk = _require_finite(a_ab_b["passkey_acc"], "ab_b_pk")
    sylv_ppl = _require_finite(a_sylv["wt2_ppl"], "sylv_ppl")
    sylv_pk = _require_finite(a_sylv["passkey_acc"], "sylv_pk")

    pk_prim_vs_ab_a = exact_mcnemar_one_sided_gt(a_prim["passkey_hits"], a_ab_a["passkey_hits"])
    pk_prim_vs_ab_b = exact_mcnemar_one_sided_gt(a_prim["passkey_hits"], a_ab_b["passkey_hits"])
    wt2_prim_vs_ab_a = paired_sign_flip_p(a_ab_a["wt2_seq_nlls"], a_prim["wt2_seq_nlls"], seed=pseed + 3, n_perm=n_perm)
    wt2_prim_vs_ab_b = paired_sign_flip_p(a_ab_b["wt2_seq_nlls"], a_prim["wt2_seq_nlls"], seed=pseed + 4, n_perm=n_perm)

    w_had = _require_finite(walsh_bf16["had163_kbias_sink4"]["composite_mean_sqnr_db"], "w_had")
    w_sylv_rht = _require_finite(walsh_bf16["sylvester_rht_kbias_sink4"]["composite_mean_sqnr_db"], "w_sylv_rht")
    w_sylv_h128 = _require_finite(walsh_bf16["sylvester_h128_ref"]["composite_mean_sqnr_db"], "w_sylv_h128")
    walsh_gain_vs_rht = w_had - w_sylv_rht
    walsh_gain_vs_h128 = w_had - w_sylv_h128

    kg2_checks = {
        "beats_ablation_a_ok": prim_ppl < ab_a_ppl and prim_pk >= ab_a_pk,
        "beats_ablation_b_ok": prim_ppl < ab_b_ppl and prim_pk > ab_b_pk and pk_prim_vs_ab_b["p_one_sided"] < float(kg2_cfg["p_ablation_b_threshold"]),
        "parity_vs_sylv_wt2_ok": (prim_ppl - sylv_ppl) <= float(kg2_cfg["max_ppl_above_sylvester_rht"]),
        "parity_vs_sylv_pk_ok": (prim_pk - sylv_pk) >= float(kg2_cfg["min_passkey_delta_vs_sylvester_rht"]),
        "walsh_stress_vs_rht_ok": walsh_gain_vs_rht >= float(kg2_cfg["min_walsh_stress_gain_vs_rht_db"]),
        "walsh_stress_vs_h128_ok": walsh_gain_vs_h128 >= float(kg2_cfg["min_walsh_stress_gain_vs_h128_db"]),
    }
    kg2_pass = all(kg2_checks.values())

    # KG-3: SiliQwen 2.0 Full Weight + 2.09-bpw KV Composition
    rt = outcomes["runtime_stats"]
    _require(isinstance(rt, dict), "Missing runtime_stats dict")
    s_bf16_pk = _require_finite(a_s_bf16["passkey_acc"], "slqw_bf16_pk")
    s_prim_pk = _require_finite(a_s_prim["passkey_acc"], "slqw_prim_pk")
    s_prim_ppl = _require_finite(a_s_prim["wt2_ppl"], "slqw_prim_ppl")
    s_bf16_ppl = _require_finite(a_s_bf16["wt2_ppl"], "slqw_bf16_ppl")
    s_unrot_ppl = _require_finite(a_s_unrot["wt2_ppl"], "slqw_unrot_ppl")
    p1_vram = _require_finite(rt.get("phase1_bf16_peak_vram_gib"), "p1_vram")
    p2_vram = _require_finite(rt.get("phase2_slqw_peak_vram_gib"), "p2_vram")
    overall_vram = _require_finite(rt.get("overall_peak_vram_gib"), "overall_vram")
    _require(p1_vram > 0.0 and p2_vram > 0.0, "Phase VRAM must be positive")
    _require(abs(overall_vram - max(p1_vram, p2_vram)) <= 1e-12, "overall_peak_vram_gib mismatch vs phase peaks")
    pk_slqw_vs_unrot = exact_mcnemar_one_sided_gt(a_s_prim["passkey_hits"], a_s_unrot["passkey_hits"])
    wt2_slqw_vs_unrot = paired_sign_flip_p(a_s_unrot["wt2_seq_nlls"], a_s_prim["wt2_seq_nlls"], seed=pseed + 5, n_perm=n_perm)

    kg3_checks = {
        "slqw_bf16_anchor_ok": s_bf16_pk >= float(kg3_cfg["min_slqw_bf16_passkey_anchor"]),
        "slqw_passkey_ok": s_prim_pk >= float(kg3_cfg["min_slqw_passkey_acc"]),
        "slqw_wt2_ppl_ok": s_prim_ppl <= float(kg3_cfg["max_slqw_wt2_ppl"]),
        "slqw_vram_ok": p2_vram < float(kg3_cfg["max_slqw_vram_gib"]),
    }
    kg3_pass = all(kg3_checks.values())

    # KG-4: VRAM / Live NVML / Clean Teardown / Hygiene
    nvml = outcomes["nvml_telemetry"]
    _require(isinstance(nvml, dict), "Missing nvml_telemetry dict")
    backprop_b = _require_strict_int(rt.get("backprop_bytes"), "rt.backprop_bytes")
    alloc_p1_b = _require_strict_int(rt.get("cuda_alloc_after_phase1_bytes"), "rt.cuda_alloc_after_phase1_bytes")
    alloc_fin_b = _require_strict_int(rt.get("cuda_alloc_after_bytes"), "rt.cuda_alloc_after_bytes")
    rt_tok = _require_strict_int(rt.get("total_tokens"), "rt.total_tokens")
    _require(_require_finite(rt.get("wall_time_s"), "rt.wall_time_s") > 0.0, "wall_time_s must be > 0")

    nvml_dur = _require_finite(nvml.get("duration_s"), "nvml.duration_s")
    nvml_tok = _require_strict_int(nvml.get("tokens_processed"), "nvml.tokens_processed")
    nvml_samples = _require_strict_int(nvml.get("nvml_samples"), "nvml.nvml_samples")
    nvml_hz = _require_finite(nvml.get("nvml_hz"), "nvml.nvml_hz")
    nvml_w = _require_finite(nvml.get("nvml_avg_power_w"), "nvml.nvml_avg_power_w")
    nvml_ej = _require_finite(nvml.get("energy_j_total"), "nvml.energy_j_total")
    nvml_ejt = _require_finite(nvml.get("energy_j_per_tok"), "nvml.energy_j_per_tok")
    nvml_etj = _require_finite(nvml.get("energy_tok_per_j"), "nvml.energy_tok_per_j")
    nvml_ewh = _require_finite(nvml.get("energy_wh_run"), "nvml.energy_wh_run")
    nvml_t_peak = _require_finite(nvml.get("gpu_temp_c"), "nvml.gpu_temp_c")
    nvml_t_mean = _require_finite(nvml.get("gpu_temp_mean_c"), "nvml.gpu_temp_mean_c")
    _require(nvml_dur > 0.0 and nvml_tok > 0 and nvml_tok == rt_tok, "NVML duration/tokens mismatch")
    _require(nvml_samples >= 1 and nvml_t_peak >= nvml_t_mean and nvml_t_mean > 0.0, "Invalid NVML samples/temps")
    _require(abs(nvml_hz - (float(nvml_samples) / nvml_dur)) <= 1e-9, "NVML hz formula mismatch")
    _require(abs(nvml_ej - (nvml_w * nvml_dur)) <= 1e-9 * max(1.0, nvml_ej), "NVML energy_j_total formula mismatch")
    _require(abs(nvml_ejt - (nvml_ej / float(nvml_tok))) <= 1e-12, "NVML energy_j_per_tok formula mismatch")
    _require(abs(nvml_etj - (float(nvml_tok) / nvml_ej)) <= 1e-9 * max(1.0, nvml_etj), "NVML energy_tok_per_j formula mismatch")
    _require(abs(nvml_ewh - (nvml_ej / 3600.0)) <= 1e-12, "NVML energy_wh_run formula mismatch")

    kg4_checks = {
        "vram_ok": overall_vram < float(kg4_cfg["max_vram_gib"]),
        "zero_backprop_ok": backprop_b == 0,
        "teardown_p1_ok": alloc_p1_b == 0,
        "teardown_final_ok": alloc_fin_b == 0,
        "nvml_ok": (
            nvml.get("provenance_tag") == anch["energy_power_status"]
            and nvml.get("disclaimer") == NVML_DISCLAIMER
            and nvml_samples >= _require_strict_int(anch["nvml_min_samples"], "anch.nvml_min_samples")
            and nvml_hz >= float(anch["nvml_min_hz"])
            and nvml_w > 0.0
            and nvml_ejt > 0.0
            and nvml_etj > 0.0
            and nvml_ewh > 0.0
        ),
        "hygiene_ok": (
            _require_strict_int(py_hyg["ast_dup_def_count"], "ast_dup_def_count") == 0
            and all(_require_strict_bool(v, k) for k, v in py_hyg.items() if k != "ast_dup_def_count")
            and all(_require_strict_bool(v, k) for k, v in dir_hyg.items())
        ),
    }
    kg4_pass = all(kg4_checks.values())

    if kg1_pass and kg2_pass and kg3_pass and kg4_pass:
        decision = "PROMOTE_TO_STAGE2"
        overall_pass = True
    elif kg4_pass and (kg1_pass or (prim_ppl <= PARTIAL_UNLOCK_MAX_WT2_PPL and prim_pk >= PARTIAL_UNLOCK_MIN_PASSKEY_ACC)):
        decision = "PARTIAL_UNLOCK"
        overall_pass = False
    else:
        decision = "FALSIFIED"
        overall_pass = False

    arm_summaries: dict[str, Any] = {}
    for an in arms_req:
        ad = arm_data[an]
        acfg = ARM_CONFIG_TABLE[an]
        sq = all_sqnr.get(an)
        entry: dict[str, Any] = {
            "mode": acfg["mode"],
            "rot": acfg["rot"],
            "k_bias_sep": bool(acfg["k_bias_sep"]),
            "sink_tokens": int(acfg["sink_tokens"]),
            "bpw_l2048": _require_finite(ad["live_cache_bpw_l2048"], f"{an}_bpw"),
            "compression_l2048": _require_finite(ad["live_cache_compression_ratio_l2048"], f"{an}_comp"),
            "wt2_mean_nll": _require_finite(ad["wt2_mean_nll"], f"{an}_nll"),
            "wt2_ppl": _require_finite(ad["wt2_ppl"], f"{an}_ppl"),
            "passkey_acc": _require_finite(ad["passkey_acc"], f"{an}_pk"),
            "passkey_correct": _require_strict_int(ad["passkey_correct_count"], f"{an}_pk_corr"),
            "passkey_total": _require_strict_int(ad["passkey_total"], f"{an}_pk_tot"),
            "passkey_by_depth": dict(ad["passkey_by_depth"]),
            "passkey_by_len": dict(ad["passkey_by_len"]),
            "arc_acc_norm": _require_finite(ad["arc_acc_norm"], f"{an}_arc"),
            "arc_L_ans": _require_finite(ad["arc_L_ans"], f"{an}_lans"),
            "quant_calls": _require_strict_int(ad["quant_calls"], f"{an}_qcalls"),
        }
        if sq is not None:
            entry["k_full_pooled_sqnr_db"] = sq["K_full"]["pooled_sqnr_db"]
            entry["k_signal_pooled_sqnr_db"] = sq["K_signal"]["pooled_sqnr_db"]
            entry["k_signal_body_sqnr_db"] = sq["K_signal"]["body_pooled_sqnr_db"]
            entry["k_signal_l0_sqnr_db"] = sq["K_signal"]["layer_sqnr_db"][0]
            entry["k_signal_layer_sqnr_db"] = sq["K_signal"]["layer_sqnr_db"]
            entry["k_full_layer_sqnr_db"] = sq["K_full"]["layer_sqnr_db"]
            entry["k_crest"] = sq["K_signal"]["mean_crest_factor"]
            entry["v_pooled_sqnr_db"] = sq["V"]["pooled_sqnr_db"]
            entry["v_body_sqnr_db"] = sq["V"]["body_pooled_sqnr_db"]
            entry["v_layer_sqnr_db"] = sq["V"]["layer_sqnr_db"]
            entry["v_crest"] = sq["V"]["mean_crest_factor"]
        arm_summaries[an] = entry

    paired_arc_stats = {
        "had163_vs_unrot_bf16_acc_mcnemar": exact_mcnemar_one_sided_gt(a_prim["arc_acc_norm_vec"], a_unrot["arc_acc_norm_vec"]),
        "had163_vs_raw_bf16_acc_mcnemar": exact_mcnemar_one_sided_gt(a_prim["arc_acc_norm_vec"], a_raw["arc_acc_norm_vec"]),
        "had163_vs_unrot_bf16_L_ans_perm": paired_sign_flip_p(a_prim["arc_L_ans_vec"], a_unrot["arc_L_ans_vec"], seed=pseed + 10, n_perm=n_perm),
        "slqw_had163_vs_unrot_L_ans_perm": paired_sign_flip_p(a_s_prim["arc_L_ans_vec"], a_s_unrot["arc_L_ans_vec"], seed=pseed + 11, n_perm=n_perm),
    }

    return {
        "schema": "aletheia.verdict.w26.s220_kv2bit_ropebias_had16.v1",
        "track": TRACK_NAME,
        "experiment": EXPERIMENT_ID,
        "model": str(prereg["model"]),
        "model_snapshot": str(prereg["model_snapshot"]),
        "siliqwen2_slqw_filename": str(prereg["siliqwen2_slqw_filename"]),
        "siliqwen2_slqw_sha256": str(prereg["siliqwen2_slqw_sha256"]),
        "prereg_sha256": prereg_sha,
        "paired_outcomes_sha256": outcomes_sha,
        "decision": decision,
        "overall_pass": overall_pass,
        "exact_algebra": alg,
        "kv_quant_accounting": {
            "group_size": int(qcfg["group_size"]),
            "body_bytes_per_head": int(qcfg["exact_body_bytes_per_head_vec"]),
            "body_bpw": float(alg["body_bpw_float"]),
            "k_bias_extra_bpw": 0.0,
            "sink_tokens": int(qcfg["sink_tokens"]),
            "ref_context_len": int(qcfg["ref_context_len"]),
            "l2048_bytes_per_head": int(alg["sink4_l2048_bytes_per_head"]),
            "l2048_bpw": sink4_bpw,
            "l2048_compression_vs_bf16": sink4_comp,
            "verified_live_prefill_bytes_l2048_primary": int(a_prim["live_cache_prefill_bytes_l2048"]),
        },
        "arm_summaries": arm_summaries,
        "walsh_stress_bf16": walsh_bf16,
        "s216_unsigned_2stage_ek_crest": outcomes["sqnr_and_walsh_bf16"]["s216_unsigned_2stage_ek_crest"],
        "had163_rht_ek_crest": outcomes["sqnr_and_walsh_bf16"]["had163_rht_ek_crest"],
        "wt2_cal_per_channel_vs_per_token_diag": outcomes.get("wt2_cal_per_channel_diag"),
        "calibration_centroids_bf16": outcomes["calibration_centroids_bf16"],
        "calibration_centroids_slqw": outcomes["calibration_centroids_slqw"],
        "paired_arc_stats": paired_arc_stats,
        "kill_gates": {
            "KG-1": {
                "pass": kg1_pass,
                "checks": kg1_checks,
                "bf16_wt2_ppl": bf16_ppl,
                "s219_raw_wt2_ppl": raw_ppl,
                "primary_wt2_ppl": prim_ppl,
                "collapse_elim_frac": collapse_elim_frac,
                "primary_passkey_acc": prim_pk,
                "unrot_wt2_ppl": unrot_ppl,
                "unrot_passkey_acc": unrot_pk,
                "r5_wt2_ppl": r5_ppl,
                "r5_passkey_acc": r5_pk,
                "pk_prim_vs_raw": pk_prim_vs_raw,
                "pk_prim_vs_unrot": pk_prim_vs_unrot,
                "pk_prim_vs_r5": pk_prim_vs_r5,
                "wt2_prim_vs_unrot": wt2_prim_vs_unrot,
                "wt2_prim_vs_r5": wt2_prim_vs_r5,
            },
            "KG-2": {
                "pass": kg2_pass,
                "checks": kg2_checks,
                "ablation_a_wt2_ppl": ab_a_ppl,
                "ablation_a_passkey_acc": ab_a_pk,
                "ablation_b_wt2_ppl": ab_b_ppl,
                "ablation_b_passkey_acc": ab_b_pk,
                "sylvester_rht_wt2_ppl": sylv_ppl,
                "sylvester_rht_passkey_acc": sylv_pk,
                "delta_wt2_vs_sylvester_rht": prim_ppl - sylv_ppl,
                "delta_pk_vs_sylvester_rht": prim_pk - sylv_pk,
                "walsh_composite_had163_db": w_had,
                "walsh_composite_sylvester_rht_db": w_sylv_rht,
                "walsh_composite_sylvester_h128_db": w_sylv_h128,
                "walsh_gain_vs_rht_db": walsh_gain_vs_rht,
                "walsh_gain_vs_h128_db": walsh_gain_vs_h128,
                "pk_prim_vs_ab_a": pk_prim_vs_ab_a,
                "pk_prim_vs_ab_b": pk_prim_vs_ab_b,
                "wt2_prim_vs_ab_a": wt2_prim_vs_ab_a,
                "wt2_prim_vs_ab_b": wt2_prim_vs_ab_b,
            },
            "KG-3": {
                "pass": kg3_pass,
                "checks": kg3_checks,
                "slqw_bf16_wt2_ppl": s_bf16_ppl,
                "slqw_bf16_passkey_acc": s_bf16_pk,
                "slqw_unrot_wt2_ppl": s_unrot_ppl,
                "slqw_unrot_passkey_acc": _require_finite(a_s_unrot["passkey_acc"], "slqw_unrot_pk"),
                "slqw_primary_wt2_ppl": s_prim_ppl,
                "slqw_primary_passkey_acc": s_prim_pk,
                "phase2_peak_vram_gib": p2_vram,
                "pk_slqw_vs_unrot": pk_slqw_vs_unrot,
                "wt2_slqw_vs_unrot": wt2_slqw_vs_unrot,
            },
            "KG-4": {
                "pass": kg4_pass,
                "checks": kg4_checks,
                "overall_peak_vram_gib": overall_vram,
                "cuda_alloc_after_phase1_bytes": int(rt["cuda_alloc_after_phase1_bytes"]),
                "cuda_alloc_after_bytes": int(rt["cuda_alloc_after_bytes"]),
            },
        },
        "runtime_stats": rt,
        "nvml_telemetry": nvml,
        "hygiene": {**py_hyg, **dir_hyg},
        "gate_verification_scope": {
            "offline_deterministic_check": [
                "PREREGISTRATION.md SHA-256 & locked JSON schema",
                "Exact pure-Q (0 error) & FP64 Linear-RoPE identity RoPE_t(x + b_k) = RoPE_t(x) + RoPE_t(b_k)",
                "Exact integer orthogonality of Sloane Had.16.3, H_16, H_8, and 128D Had.16.3 * D * H_16 (M M^T = 2048 I)",
                "Exact 2-bit bit-packing round-trip across all 256 4-tuples & Fraction 17119/8192 = 2.0897 bpw (7.6565x at L=2048, 0.0000 bpw k_bias)",
                "paired_outcomes.json SHA-256, 11-arm completeness, exact McNemar + 10,000-perm paired tests for KG-1..KG-3",
                "KG-4 NVML/VRAM/0-backprop/0B-teardown schema checks, STAGE1_REPORT.md exact parity, and AST/text hygiene",
            ],
            "immutable_live_gpu_measurements": [
                "WT2_cal Lloyd-Max centroid calibration & locked WT2_cal per-channel vs per-token K diagnostic (validation split only)",
                "Held-out WT2 test PPL (16x2048 = 32,768 tokens), live bit-packed PackedKVCache Passkey NIAH (N=40, L=1024..2048), per-layer L0..L27 K_full/K_signal/V SQNR, Walsh-coherent stress SQNR, and ARC-Challenge (N=300)",
                "Phase-1 BF16 & Phase-2 SiliQwen 2.0 peak VRAM, 0 B teardown checks, and 100 Hz live NVML power/energy telemetry",
            ],
        },
    }


def render_stage1_report(verdict: dict[str, Any]) -> str:
    """Deterministically render STAGE1_REPORT.md from verdict dict."""
    kgs = verdict["kill_gates"]
    kg1, kg2, kg3, kg4 = kgs["KG-1"], kgs["KG-2"], kgs["KG-3"], kgs["KG-4"]
    arms = verdict["arm_summaries"]
    nvml = verdict["nvml_telemetry"]
    rt = verdict["runtime_stats"]
    acct = verdict["kv_quant_accounting"]

    lines: list[str] = [
        "# Track S220 Stage-1 Report (`EXP-Q105c` / `S219` `SOP-22` Forward-Unlock): Exact `0-bpw` Linear-RoPE `k_bias` Separation + 4-Token Sink + `Sloane Had.16.3 * D * H_16` `2.090 bpw` KV-Cache",
        "",
        f"- **Models:** `{verdict['model']}` (BF16) & `SiliQwen 2.0` (`{verdict['siliqwen2_slqw_filename']}`, `4.7304 bpw`, SHA-256 `{verdict['siliqwen2_slqw_sha256'][:16]}...`)",
        f"- **PREREGISTRATION.md SHA-256:** `{verdict['prereg_sha256']}` | **Paired Outcomes SHA-256:** `{verdict['paired_outcomes_sha256']}`",
        f"- **Decision:** `{verdict['decision']}` (`overall_pass={verdict['overall_pass']}`)",
        f"- **Kill Gates:** `KG-1={kg1['pass']}`, `KG-2={kg2['pass']}`, `KG-3={kg3['pass']}`, `KG-4={kg4['pass']}`",
        (
            f"- **Exact Bitwidth Accounting (`L=2048`):** `0.0000 bpw` `k_bias` (already in model weights) + "
            f"`2044` body tokens @ `33 B` (`2.0625 bpw`) + `4` BF16 sink tokens @ `256 B` (`+0.0272 bpw`) = "
            f"**`{acct['l2048_bpw']:.4f} bpw`** (**`{acct['l2048_compression_vs_bf16']:.4f}x`** verified live bit-packed KV compression; `{acct['l2048_bytes_per_head']} B` vs `524288 B` BF16 per head)."
        ),
        "",
        "## 1. Held-Out Benchmark Summary (`WT2 L=2048`, `Passkey N=40`, `ARC-Challenge N=300`, `L0..L27 K/V SQNR`)",
        "",
        "| Arm | `bpw` | `WT2 PPL (L=2048)` | `Passkey (N=40)` | `L=1024 / L=2048` | `ARC acc_norm` | `ARC L_ans` | `K_full / K_sig (dB)` | `L0 K_sig (dB)` | `V SQNR (dB)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for an, s in arms.items():
        tag = f"**{an}**" if an in ("had163_kbias_sink4", "slqw_had163_kbias_sink4") else an
        p_len = f"{s['passkey_by_len']['1024']*100:.0f}% / {s['passkey_by_len']['2048']*100:.0f}%"
        if "k_full_pooled_sqnr_db" in s:
            k_str = f"{s['k_full_pooled_sqnr_db']:.2f} / {s['k_signal_pooled_sqnr_db']:.2f}"
            l0_str = f"{s['k_signal_l0_sqnr_db']:.2f}"
            v_str = f"{s['v_pooled_sqnr_db']:.2f}"
        else:
            k_str, l0_str, v_str = "--", "--", "--"
        lines.append(
            f"| `{tag}` | `{s['bpw_l2048']:.4f}` | `{s['wt2_ppl']:.3f}` | "
            f"`{s['passkey_acc']*100:.1f}% ({s['passkey_correct']}/{s['passkey_total']})` | `{p_len}` | "
            f"`{s['arc_acc_norm']:.4f}` | `{s['arc_L_ans']:.4f}` | `{k_str}` | `{l0_str}` | `{v_str}` |"
        )

    lines.extend([
        "",
        "## 2. Per-Layer `L0..L27` Key & Value SQNR Spotlight (BF16 `Qwen2.5-1.5B`, Held-Out `WT2_eval`)",
        "",
        "| Arm | `L0 K_sig` | `L1 K_sig` | `L7 K_sig` | `L15 K_sig` | `L27 K_sig` | `K_sig Min / Mean / Max` | `V Min / Mean / Max` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for an in (
        "s219_had163_raw",
        "ablation_a_had163_kbias_only",
        "ablation_b_had163_sink4_only",
        "unrot_kbias_sink4",
        "sylvester_rht_kbias_sink4",
        "had163_kbias_sink4",
        "r5_decoy_kbias_sink4",
        "slqw_had163_kbias_sink4",
    ):
        s = arms[an]
        ks = s["k_signal_layer_sqnr_db"]
        vs = s["v_layer_sqnr_db"]
        k_mmm = f"{min(ks):.2f} / {sum(ks)/len(ks):.2f} / {max(ks):.2f}"
        v_mmm = f"{min(vs):.2f} / {sum(vs)/len(vs):.2f} / {max(vs):.2f}"
        lines.append(
            f"| `{an}` | `{ks[0]:.2f}` | `{ks[1]:.2f}` | `{ks[7]:.2f}` | `{ks[15]:.2f}` | `{ks[27]:.2f}` | `{k_mmm}` | `{v_mmm}` |"
        )

    lines.extend([
        "",
        "## 3. Adversarial Walsh-Coherent KV Stress Probe (Zero-Bias Layer-0 `k_sig`, `2.0625 bpw` Body)",
        "",
        "| Arm | `Global Walsh-128 (dB)` | `Block-16 Walsh (dB)` | `Real-K_sig + Walsh (dB)` | `Composite Mean (dB)` |",
        "|---|---:|---:|---:|---:|",
    ])
    w_bf16 = verdict["walsh_stress_bf16"]
    for an in ("unrot_kbias_sink4", "sylvester_h128_ref", "sylvester_rht_kbias_sink4", "had163_kbias_sink4"):
        wm = w_bf16[an]
        lines.append(
            f"| `{an}` | `{wm['global_walsh_128']['sqnr_db']:.2f}` (crest `{wm['global_walsh_128']['mean_crest']:.2f}`) | "
            f"`{wm['block_walsh_16']['sqnr_db']:.2f}` (crest `{wm['block_walsh_16']['mean_crest']:.2f}`) | "
            f"`{wm['real_kv_plus_walsh_outlier']['sqnr_db']:.2f}` (crest `{wm['real_kv_plus_walsh_outlier']['mean_crest']:.2f}`) | "
            f"`{wm['composite_mean_sqnr_db']:.2f}` |"
        )

    cal_diag = verdict.get("wt2_cal_per_channel_vs_per_token_diag")
    if cal_diag and "methods" in cal_diag:
        lines.extend([
            "",
            "## 4. Locked `WT2_cal` Diagnostic: Per-Channel K (KIVI-Style `g=128`) vs Per-Token K on `RoPE_t(W_k h_t)` (`t >= 4`)",
            "",
            "| Quantization Layout (`WT2_cal` only) | `Pooled SQNR (dB)` | `Layer Mean (dB)` | `L0 (dB)` | `Min / Max (dB)` |",
            "|---|---:|---:|---:|---:|",
        ])
        for mname in ("per_token_unrot", "per_channel_unrot", "per_token_sylvester_rht", "per_token_had163"):
            dm = cal_diag["methods"][mname]
            lines.append(
                f"| `{mname}` | `{dm['pooled_sqnr_db']:.2f}` | `{dm['layer_mean_sqnr_db']:.2f}` | "
                f"`{dm['layer_sqnr_db'][0]:.2f}` | `{dm['layer_min_sqnr_db']:.2f} / {dm['layer_max_sqnr_db']:.2f}` |"
            )

    lines.extend([
        "",
        "## 5. Kill-Gate Verification (`KG-1..KG-4`)",
        "",
        f"- **`KG-1` (`{kg1['pass']}`, Rescue From S219 Collapse at `~2.09 bpw / 7.66x`):**",
        (
            f"  - `had163_kbias_sink4`: `WT2 L=2048 PPL={kg1['primary_wt2_ppl']:.3f}` (threshold `<= 16.0`, down from S219 raw `{kg1['s219_raw_wt2_ppl']:.3f}` -> **`{kg1['collapse_elim_frac']*100:.4f}%`** collapse eliminated), "
            f"Passkey **`{kg1['primary_passkey_acc']*100:.1f}%`** (`p={kg1['pk_prim_vs_raw']['p_one_sided']:.2e}` vs S219 raw `0%`)."
        ),
        (
            f"  - vs `unrot_kbias_sink4` (`WT2={kg1['unrot_wt2_ppl']:.3f}`, `PK={kg1['unrot_passkey_acc']*100:.1f}%`): "
            f"WT2 perm `p={kg1['wt2_prim_vs_unrot']['p_one_sided']:.5f}`, Passkey McNemar `p={kg1['pk_prim_vs_unrot']['p_one_sided']:.2e}`."
        ),
        (
            f"  - vs `r5_decoy_kbias_sink4` (`WT2={kg1['r5_wt2_ppl']:.2f}`, `PK={kg1['r5_passkey_acc']*100:.1f}%`): "
            f"WT2 perm `p={kg1['wt2_prim_vs_r5']['p_one_sided']:.5f}`, Passkey McNemar `p={kg1['pk_prim_vs_r5']['p_one_sided']:.2e}`."
        ),
        f"- **`KG-2` (`{kg2['pass']}`, Ablation Separation & Had.16.3 vs Sylvester Parity + Stress):**",
        (
            f"  - vs `ablation_a_had163_kbias_only` (`WT2={kg2['ablation_a_wt2_ppl']:.3f}`, `PK={kg2['ablation_a_passkey_acc']*100:.1f}%`): "
            f"`dWT2={kg1['primary_wt2_ppl']-kg2['ablation_a_wt2_ppl']:+.3f}`, `dPK={(kg1['primary_passkey_acc']-kg2['ablation_a_passkey_acc'])*100:+.1f} pp`."
        ),
        (
            f"  - vs `ablation_b_had163_sink4_only` (`WT2={kg2['ablation_b_wt2_ppl']:.3f}`, `PK={kg2['ablation_b_passkey_acc']*100:.1f}%`): "
            f"`dWT2={kg1['primary_wt2_ppl']-kg2['ablation_b_wt2_ppl']:+.3f}`, Passkey McNemar `p={kg2['pk_prim_vs_ab_b']['p_one_sided']:.2e}`."
        ),
        (
            f"  - vs `sylvester_rht_kbias_sink4` (`WT2={kg2['sylvester_rht_wt2_ppl']:.3f}`, `PK={kg2['sylvester_rht_passkey_acc']*100:.1f}%`): "
            f"`dWT2={kg2['delta_wt2_vs_sylvester_rht']:+.3f}`, `dPK={kg2['delta_pk_vs_sylvester_rht']*100:+.1f} pp`; "
            f"Walsh stress gain **`{kg2['walsh_gain_vs_rht_db']:+.2f} dB`** vs `sylvester_rht` (threshold `>= +5.0 dB`) and **`{kg2['walsh_gain_vs_h128_db']:+.2f} dB`** vs plain `H_128`."
        ),
        f"- **`KG-3` (`{kg3['pass']}`, `SiliQwen 2.0` `4.7304 bpw` Weight + `2.090 bpw` KV Composition):**",
        (
            f"  - `slqw_had163_kbias_sink4`: `WT2 PPL={kg3['slqw_primary_wt2_ppl']:.3f}` (threshold `<= 18.0`, BF16 KV `{kg3['slqw_bf16_wt2_ppl']:.3f}`, unrot `{kg3['slqw_unrot_wt2_ppl']:.3f}`), "
            f"Passkey **`{kg3['slqw_primary_passkey_acc']*100:.1f}%`** (threshold `>= 70.0%`, BF16 KV `{kg3['slqw_bf16_passkey_acc']*100:.1f}%`, unrot `{kg3['slqw_unrot_passkey_acc']*100:.1f}%`), "
            f"Phase-2 peak VRAM **`{kg3['phase2_peak_vram_gib']:.3f} GiB`** (threshold `< 4.500 GiB`)."
        ),
        f"- **`KG-4` (`{kg4['pass']}`, VRAM / Live NVML / Clean Teardown / Hygiene):**",
        (
            f"  - Overall peak VRAM: **`{rt['overall_peak_vram_gib']:.3f} GiB`** "
            f"(`Phase 1 BF16: {rt['phase1_bf16_peak_vram_gib']:.3f} GiB`, `Phase 2 SiliQwen: {rt['phase2_slqw_peak_vram_gib']:.3f} GiB`, "
            f"`backprop_bytes={rt['backprop_bytes']} B`, `cuda_alloc_after_phase1={rt['cuda_alloc_after_phase1_bytes']} B`, `cuda_alloc_after={rt['cuda_alloc_after_bytes']} B`)."
        ),
        (
            f"  - Live NVML (`{nvml['provenance_tag']}`): **`{nvml['nvml_avg_power_w']:.2f} W`**, **`{nvml['energy_j_per_tok']:.5f} J/tok`**, "
            f"**`{nvml['energy_tok_per_j']:.2f} tok/J`**, **`{nvml['energy_wh_run']:.6f} Wh`**, `peak={nvml['gpu_temp_c']:.1f} C` "
            f"(`{nvml['nvml_samples']}` samples @ `{nvml['nvml_hz']:.1f} Hz`, `{nvml['tokens_processed']}` tokens) -- {nvml['disclaimer']}"
        ),
        "",
        "## 6. Passkey Depth Breakdown (`10% / 30% / 50% / 70% / 90%`) & Verification Scope",
        "",
        "| Arm | `10%` | `30%` | `50%` | `70%` | `90%` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for an, s in arms.items():
        d = s["passkey_by_depth"]
        lines.append(
            f"| `{an}` | `{d['10']*100:.0f}%` | `{d['30']*100:.0f}%` | `{d['50']*100:.0f}%` | `{d['70']*100:.0f}%` | `{d['90']*100:.0f}%` |"
        )
    lines.extend([
        "",
        "- **Verification Scope:** `--check` verifies `PREREGISTRATION.md` SHA-256, exact pure-Q & FP64 RoPE linearity, exact `Had.16.3` / `128D` integer orthogonality, exact `17119/8192 = 2.0897 bpw` (`7.6565x`) bit-packing arithmetic, `paired_outcomes.json` SHA-256, exact McNemar + `10,000`-perm `KG-1..KG-4` re-derivation, `STAGE1_REPORT.md` exact byte parity, and AST/text hygiene offline in pure stdlib; live GPU scores, `L0..L27` SQNR, `WT2_cal` diagnostic, VRAM, teardown, and NVML telemetry are immutable live-GPU measurements.",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pre-Flight Self-Tests (--cpu-selftest & --torch-selftest)
# ---------------------------------------------------------------------------

def _expect_raises(exc_cls: type[Exception], fn: Any, label: str) -> None:
    try:
        fn()
    except exc_cls:
        return
    raise GateFailureError(f"Expected {exc_cls.__name__} for {label}")


def _selftest_pos_start_and_hardening() -> dict[str, Any]:
    # 1. Non-zero pos_start cache offset planning & pure-Q RoPE slice parity (M7)
    p1 = plan_kv_cache_append(pos_start=10, t_new=6, sink_tokens=4, prev_next_pos=None, prev_body_start=None, prev_body_len=0)
    _require(p1 == (0, 6, 10, 6, 16), f"Unexpected plan p1: {p1}")
    p2 = plan_kv_cache_append(pos_start=16, t_new=2, sink_tokens=4, prev_next_pos=16, prev_body_start=10, prev_body_len=6)
    _require(p2 == (0, 2, 10, 8, 18), f"Unexpected plan p2: {p2}")

    # Stream starting inside sink (pos_start=2) then crossing boundary into body (pos>=4)
    p3 = plan_kv_cache_append(pos_start=2, t_new=5, sink_tokens=4, prev_next_pos=None, prev_body_start=None, prev_body_len=0)
    _require(p3 == (2, 3, 4, 3, 7), f"Unexpected plan p3: {p3}")

    # Split inside sink first (0..1), then crossing sink boundary (2..5), then body (6..7)
    s0 = plan_kv_cache_append(pos_start=0, t_new=2, sink_tokens=4, prev_next_pos=None, prev_body_start=None, prev_body_len=0)
    _require(s0 == (2, 0, None, 0, 2), f"Unexpected plan s0: {s0}")
    s1 = plan_kv_cache_append(pos_start=2, t_new=4, sink_tokens=4, prev_next_pos=2, prev_body_start=None, prev_body_len=0)
    _require(s1 == (2, 2, 4, 2, 6), f"Unexpected plan s1: {s1}")
    s2 = plan_kv_cache_append(pos_start=6, t_new=2, sink_tokens=4, prev_next_pos=6, prev_body_start=4, prev_body_len=2)
    _require(s2 == (0, 2, 4, 4, 8), f"Unexpected plan s2: {s2}")

    # Pure-Q RoPE slice test for non-zero body_pos_start=10, body_len=4
    pythag = (
        (Fraction(3, 5), Fraction(4, 5)),
        (Fraction(5, 13), Fraction(12, 13)),
        (Fraction(8, 17), Fraction(15, 17)),
        (Fraction(7, 25), Fraction(24, 25)),
    )
    cos_all_q = [[pythag[(t + k) % 4][0] for k in range(64)] for t in range(14)]
    sin_all_q = [[pythag[(t + k) % 4][1] for k in range(64)] for t in range(14)]
    b_q = [Fraction((i % 19) - 9, 1) for i in range(128)]
    _, _, b_start, b_len, _ = p1
    _require(b_start == 10 and b_len == 6, "Bad b_start/b_len")
    for idx_b in range(4):
        lhs = _apply_rope_exact_q(b_q, cos_all_q[b_start + idx_b], sin_all_q[b_start + idx_b])
        rhs = _apply_rope_exact_q(b_q, cos_all_q[10 + idx_b], sin_all_q[10 + idx_b])
        _require(lhs == rhs, f"Pure-Q non-zero pos_start RoPE slice mismatch at {idx_b}")

    _expect_raises(GateFailureError, lambda: plan_kv_cache_append(pos_start=-1, t_new=2, sink_tokens=4, prev_next_pos=None, prev_body_start=None, prev_body_len=0), "neg pos_start")
    _expect_raises(GateFailureError, lambda: plan_kv_cache_append(pos_start=0, t_new=0, sink_tokens=4, prev_next_pos=None, prev_body_start=None, prev_body_len=0), "zero t_new")
    _expect_raises(GateFailureError, lambda: plan_kv_cache_append(pos_start=True, t_new=2, sink_tokens=4, prev_next_pos=None, prev_body_start=None, prev_body_len=0), "bool pos_start")
    _expect_raises(GateFailureError, lambda: plan_kv_cache_append(pos_start=7, t_new=1, sink_tokens=4, prev_next_pos=4, prev_body_start=None, prev_body_len=0), "non-contiguous pos_start")

    # 2. Strict type checks & JSON bounds (M2, L15)
    _expect_raises(GateFailureError, lambda: _require_strict_int(True, "b"), "bool as int")
    _expect_raises(GateFailureError, lambda: _require_finite(True, "b"), "bool as float")
    _expect_raises(GateFailureError, lambda: exact_mcnemar_one_sided_gt([True], [0]), "bool in mcnemar")
    _expect_raises(HygieneError, lambda: parse_json_bytes_strict(("1" * 100).encode("ascii"), "big_int"), "oversized json int")

    # 3. Compound AST dup-def, reflection backprop, recursive/ELF dir scan (M4, M5, L1)
    with tempfile.TemporaryDirectory() as tmp_root:
        tp = Path(tmp_root)
        dup_py = tp / "dup_if.py"
        dup_py.write_text("if True:\n    def helper():\n        return 1\nelse:\n    def helper():\n        return 2\n", encoding="utf-8")
        _expect_raises(HygieneError, lambda: scan_python_ast_and_hygiene(dup_py), "compound if/else dup def")

        refl_py = tp / "refl.py"
        refl_py.write_text("x = getattr(obj, 'back' + 'ward')\n", encoding="utf-8")
        _expect_raises(HygieneError, lambda: scan_python_ast_and_hygiene(refl_py), "getattr reflection bypass")

        sub_dir = tp / "sub_scan"
        (sub_dir / "nested").mkdir(parents=True)
        (sub_dir / "nested" / "payload.dat").write_bytes(b"\x7fELF\x02\x01\x01\x00")
        _expect_raises(HygieneError, lambda: scan_track_text_hygiene(sub_dir), "nested ELF binary")

    # 4. NVML summary guards & thread join contract (M6, L5)
    mon = NvmlEnergyMonitor()
    mon.t_start = 10.0
    mon.t_end = 12.0
    mon.samples_mw = [70000, 72000]
    mon._exited = True
    _expect_raises(GateFailureError, lambda: mon.summary(0), "nvml zero tokens")
    _expect_raises(GateFailureError, lambda: mon.summary(True), "nvml bool tokens")
    _expect_raises(GateFailureError, lambda: mon.summary(100), "nvml empty temps")
    mon.temps_c = [75, 77]
    s_ok = mon.summary(100)
    _require(abs(s_ok["nvml_avg_power_w"] - 71.0) < 1e-9 and s_ok["gpu_temp_c"] == 77.0, "NVML summary mismatch")

    return {
        "pos_start_nonzero_exact": True,
        "strict_type_guards_exact": True,
        "ast_compound_and_reflection_guards_exact": True,
        "recursive_elf_hygiene_guard_exact": True,
        "nvml_guards_exact": True,
    }


def run_cpu_selftest() -> int:
    tdir = _track_dir()
    prereg, prereg_sha = load_prereg_from_markdown(tdir / PREREG_FILENAME)
    py_hyg = scan_python_ast_and_hygiene(Path(__file__).resolve())
    dir_hyg = scan_track_text_hygiene(tdir)
    qcfg = prereg["kv_quant_config"]
    alg = verify_exact_rope_had163_and_bpw(
        int(qcfg["d_seed_base"]),
        int(qcfg["sink_tokens"]),
        int(qcfg["ref_context_len"]),
    )

    m1 = exact_mcnemar_one_sided_gt([1] * 10, [0] * 10)
    _require(abs(m1["p_one_sided"] - (1.0 / 1024.0)) < 1e-12, f"McNemar check failed: {m1}")
    m0 = exact_mcnemar_one_sided_gt([1, 0, 1, 0], [1, 0, 1, 0])
    _require(m0["p_one_sided"] == 1.0, f"McNemar tie check failed: {m0}")

    p_a = paired_sign_flip_p([1.0] * 20, [0.0] * 20, seed=220999, n_perm=1000)
    p_b = paired_sign_flip_p([1.0] * 20, [0.0] * 20, seed=220999, n_perm=1000)
    _require(p_a == p_b and p_a["p_one_sided"] < 0.002, f"Perm check failed: {p_a}")

    hardening = _selftest_pos_start_and_hardening()

    out = {
        "status": "CPU_SELFTEST_PASS",
        "prereg_sha256": prereg_sha,
        "exact_algebra": alg,
        "hygiene": {**py_hyg, **dir_hyg},
        "hardening_selftest": hardening,
    }
    print(json.dumps(out, sort_keys=True, indent=2))
    return 0


def run_torch_selftest() -> int:
    """Mock 2-layer Qwen2 model with giant L0 k_bias verifying k_bias-sep, 4-tok sink, PackedKVCache & R5."""
    import torch

    tdir = _track_dir()
    prereg, _ = load_prereg_from_markdown(tdir / PREREG_FILENAME)
    qcfg = prereg["kv_quant_config"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_layers = 2
    n_q = 4
    n_kv = 2
    hdim = 128
    hidden = n_q * hdim
    interm = 256
    vocab = 128

    gen = torch.Generator(device="cpu").manual_seed(220333)
    w_emb = (0.1 * torch.randn((vocab, hidden), generator=gen)).to(device=dev, dtype=torch.bfloat16)
    final_nw = torch.ones((hidden,), device=dev, dtype=torch.bfloat16)
    layers: list[dict[str, Any]] = []
    for l_i in range(n_layers):
        # Mimic Qwen2.5 L0 giant static k_bias (max ~ 316, norm ~ 1100)!
        kb_scale = 80.0 if l_i == 0 else 10.0
        kb = (kb_scale * torch.randn((n_kv * hdim,), generator=gen)).to(device=dev, dtype=torch.bfloat16)
        layers.append(
            {
                "in_nw": torch.ones((hidden,), device=dev, dtype=torch.bfloat16),
                "pa_nw": torch.ones((hidden,), device=dev, dtype=torch.bfloat16),
                "q_proj": (0.05 * torch.randn((n_q * hdim, hidden), generator=gen)).to(device=dev, dtype=torch.bfloat16),
                "q_bias": torch.zeros((n_q * hdim,), device=dev, dtype=torch.bfloat16),
                "k_proj": (0.05 * torch.randn((n_kv * hdim, hidden), generator=gen)).to(device=dev, dtype=torch.bfloat16),
                "k_bias": kb,
                "v_proj": (0.05 * torch.randn((n_kv * hdim, hidden), generator=gen)).to(device=dev, dtype=torch.bfloat16),
                "v_bias": torch.zeros((n_kv * hdim,), device=dev, dtype=torch.bfloat16),
                "o_proj": (0.05 * torch.randn((hidden, n_q * hdim), generator=gen)).to(device=dev, dtype=torch.bfloat16),
                "gate_proj": (0.05 * torch.randn((interm, hidden), generator=gen)).to(device=dev, dtype=torch.bfloat16),
                "up_proj": (0.05 * torch.randn((interm, hidden), generator=gen)).to(device=dev, dtype=torch.bfloat16),
                "down_proj": (0.05 * torch.randn((hidden, interm), generator=gen)).to(device=dev, dtype=torch.bfloat16),
            }
        )
    weights = {"w_emb": w_emb, "final_nw": final_nw, "layers": layers, "inv_freq": build_qwen2_rope_inv_freq(hdim).to(dev)}

    # 1. PyTorch exact RoPE linearity check with giant k_bias
    cos_t, sin_t = _rope_cos_sin_range(0, 24, weights["inv_freq"], 1)
    x_test = torch.randn((2, n_kv, 24, hdim), generator=gen).to(device=dev, dtype=torch.float32)
    b_test = layers[0]["k_bias"].view(1, n_kv, 1, hdim).float()
    lhs_r = apply_rope_qwen2_f32(x_test + b_test, cos_t.unsqueeze(1), sin_t.unsqueeze(1))
    rhs_r = apply_rope_qwen2_f32(x_test, cos_t.unsqueeze(1), sin_t.unsqueeze(1)) + apply_rope_qwen2_f32(b_test, cos_t.unsqueeze(1), sin_t.unsqueeze(1))
    torch_rope_lin_err = float((lhs_r - rhs_r).abs().max().item())
    _require(torch_rope_lin_err < 1e-4, f"PyTorch FP32 RoPE linearity error too large: {torch_rope_lin_err}")

    specs = {
        an: build_arm_kv_spec(
            an, num_layers=n_layers, dev=dev,
            d_seed_base=int(qcfg["d_seed_base"]), r5_seed=int(qcfg["r5_seed"]),
            lloyd_init=qcfg["lloyd_max_init"], opt_scale_iters=int(qcfg["opt_scale_iters"]),
        )
        for an in prereg["arms"]["bf16_phase"]
    }

    seq = torch.randint(0, vocab, (2, 24), generator=gen).to(dev)
    with torch.inference_mode():
        # 2. Verify Layer-0 token-signal K SQNR rescue: k_bias_sep vs raw S219!
        k_sig_syn = apply_rope_qwen2_f32(x_test, cos_t.unsqueeze(1), sin_t.unsqueeze(1))
        kb_rope_syn = apply_rope_qwen2_f32(b_test, cos_t.unsqueeze(1), sin_t.unsqueeze(1))
        k_full_syn = (k_sig_syn + kb_rope_syn).to(torch.bfloat16)
        v_syn = torch.randn((2, n_kv, 24, hdim), generator=gen).to(device=dev, dtype=torch.bfloat16)

        k_raw_hat, v_r1 = roundtrip_kv_for_spec(k_full_syn, k_sig_syn, kb_rope_syn, v_syn, specs["s219_had163_raw"], 0)
        k_sep_hat, v_r2 = roundtrip_kv_for_spec(k_full_syn, k_sig_syn, kb_rope_syn, v_syn, specs["had163_kbias_sink4"], 0)
        k_r5_hat, v_r3 = roundtrip_kv_for_spec(k_full_syn, k_sig_syn, kb_rope_syn, v_syn, specs["r5_decoy_kbias_sink4"], 0)
        del v_r1, v_r2, v_r3

        sig_e = float(k_sig_syn.double().pow(2).sum().item())
        err_raw = float((k_full_syn.double() - k_raw_hat.double()).pow(2).sum().item())
        err_sep = float((k_full_syn.double() - k_sep_hat.double()).pow(2).sum().item())
        err_r5 = float((k_full_syn.double() - k_r5_hat.double()).pow(2).sum().item())
        sqnr_raw = 10.0 * math.log10(sig_e / max(err_raw, 1e-30))
        sqnr_sep = 10.0 * math.log10(sig_e / max(err_sep, 1e-30))
        sqnr_r5 = 10.0 * math.log10(sig_e / max(err_r5, 1e-30))
        _require(sqnr_sep > sqnr_raw + 20.0, f"k_bias-sep did not rescue giant-bias L0 K SQNR: sep={sqnr_sep:.2f} vs raw={sqnr_raw:.2f}")
        _require(sqnr_r5 < sqnr_sep - 20.0, f"R5 wrong-sign decoy failed to collapse K SQNR: r5={sqnr_r5:.2f} vs sep={sqnr_sep:.2f}")

        # Verify 4-token sink exact 0.0 error on positions 0..3
        sink_err = float((k_full_syn[:, :, :4, :].float() - k_sep_hat[:, :, :4, :].float()).abs().max().item())
        _require(sink_err == 0.0, f"4-token BF16 sink had non-zero error: {sink_err}")

        # 3. Verify exact 0.0 parity of PackedKVCache (sink=4 + k_bias_sep=True) vs cache-free prefill & incremental decode
        h_ref = forward_qwen2_hidden(seq, weights, specs["bf16_kv"], num_attn_heads=n_q, num_kv_heads=n_kv, head_dim=hdim)
        h_had_16_nocache = forward_qwen2_hidden(seq[:, :16], weights, specs["had163_kbias_sink4"], num_attn_heads=n_q, num_kv_heads=n_kv, head_dim=hdim)
        cache_had = PackedKVCache(n_layers, specs["had163_kbias_sink4"])
        h_p = forward_qwen2_hidden(seq[:, :16], weights, specs["had163_kbias_sink4"], pos_start=0, cache=cache_had, num_attn_heads=n_q, num_kv_heads=n_kv, head_dim=hdim)
        prefill_parity = float((h_had_16_nocache.float() - h_p.float()).abs().max().item())
        _require(prefill_parity == 0.0, f"Prefill PackedKVCache != cache-free prefill: {prefill_parity}")

        for t in range(16, 24):
            h_step_tmp = forward_qwen2_hidden(seq[:, t : t + 1], weights, specs["had163_kbias_sink4"], pos_start=t, cache=cache_had, num_attn_heads=n_q, num_kv_heads=n_kv, head_dim=hdim)
            del h_step_tmp
        expected_cache_b = n_layers * 2 * 2 * n_kv * (4 * 256 + 20 * 33)
        actual_cache_b = cache_had.memory_bytes()
        _require(actual_cache_b == expected_cache_b, f"PackedKVCache bytes mismatch: {actual_cache_b} != {expected_cache_b}")

        # Exact bit-for-bit incremental vs full roundtrip check on k_full_syn/k_sig_syn/v_syn
        cache_exact = PackedKVCache(n_layers, specs["had163_kbias_sink4"])
        kb_view = layers[0]["k_bias"].view(1, n_kv, 1, hdim)
        cache_exact.append_and_get(
            0, k_full_syn[:, :, :16, :], k_sig_syn[:, :, :16, :], v_syn[:, :, :16, :],
            pos_start=0, cos_all=cos_t, sin_all=sin_t, k_bias_view=kb_view,
        )
        k_inc, v_inc = None, None
        for t in range(16, 24):
            k_inc, v_inc = cache_exact.append_and_get(
                0, k_full_syn[:, :, t : t + 1, :], k_sig_syn[:, :, t : t + 1, :], v_syn[:, :, t : t + 1, :],
                pos_start=t, cos_all=cos_t, sin_all=sin_t, k_bias_view=kb_view,
            )
        k_full_rt, v_full_rt = roundtrip_kv_for_spec(k_full_syn, k_sig_syn, kb_rope_syn, v_syn, specs["had163_kbias_sink4"], 0)
        # Exact 0.0 bit-for-bit parity of PackedKVCache concat/unpack/k_bias-restore vs matching-chunk roundtrip
        spec_step = dict(specs["had163_kbias_sink4"])
        spec_step["sink_tokens"] = 0
        k_chunks = [roundtrip_kv_for_spec(k_full_syn[:, :, :16, :], k_sig_syn[:, :, :16, :], kb_rope_syn[:, :, :16, :], v_syn[:, :, :16, :], specs["had163_kbias_sink4"], 0)]
        for t in range(16, 24):
            k_chunks.append(
                roundtrip_kv_for_spec(
                    k_full_syn[:, :, t : t + 1, :], k_sig_syn[:, :, t : t + 1, :], kb_rope_syn[:, :, t : t + 1, :],
                    v_syn[:, :, t : t + 1, :], spec_step, 0,
                )
            )
        k_cat_rt = torch.cat([c[0] for c in k_chunks], dim=2)
        v_cat_rt = torch.cat([c[1] for c in k_chunks], dim=2)
        inc_kv_diff = max(
            float((k_cat_rt.float() - k_inc.float()).abs().max().item()),
            float((v_cat_rt.float() - v_inc.float()).abs().max().item()),
        )
        _require(inc_kv_diff == 0.0, f"Incremental PackedKVCache != chunked roundtrip: {inc_kv_diff}")
        full_vs_inc_rms = max(
            float((k_full_rt.float() - k_inc.float()).pow(2).mean().sqrt().item()),
            float((v_full_rt.float() - v_inc.float()).pow(2).mean().sqrt().item()),
        )
        _require(full_vs_inc_rms < 1e-2, f"Incremental PackedKVCache diverged from full roundtrip: {full_vs_inc_rms}")

        # 3b. Verify non-zero pos_start=10 PackedKVCache & multi-chunk causal attention parity (M7)
        cache_nz = PackedKVCache(n_layers, specs["had163_kbias_sink4"])
        cache_nz.append_and_get(
            0, k_full_syn[:, :, 10:18, :], k_sig_syn[:, :, 10:18, :], v_syn[:, :, 10:18, :],
            pos_start=10, cos_all=cos_t, sin_all=sin_t, k_bias_view=kb_view,
        )
        k_nz, v_nz = cache_nz.append_and_get(
            0, k_full_syn[:, :, 18:24, :], k_sig_syn[:, :, 18:24, :], v_syn[:, :, 18:24, :],
            pos_start=18, cos_all=cos_t, sin_all=sin_t, k_bias_view=kb_view,
        )
        k_nz_c1, v_nz_c1 = roundtrip_kv_for_spec(
            k_full_syn[:, :, 10:18, :], k_sig_syn[:, :, 10:18, :], kb_rope_syn[:, :, 10:18, :],
            v_syn[:, :, 10:18, :], spec_step, 0,
        )
        k_nz_c2, v_nz_c2 = roundtrip_kv_for_spec(
            k_full_syn[:, :, 18:24, :], k_sig_syn[:, :, 18:24, :], kb_rope_syn[:, :, 18:24, :],
            v_syn[:, :, 18:24, :], spec_step, 0,
        )
        k_nz_rt = torch.cat((k_nz_c1, k_nz_c2), dim=2)
        v_nz_rt = torch.cat((v_nz_c1, v_nz_c2), dim=2)
        nz_kv_diff = max(
            float((k_nz_rt.float() - k_nz.float()).abs().max().item()),
            float((v_nz_rt.float() - v_nz.float()).abs().max().item()),
        )
        _require(nz_kv_diff == 0.0, f"Non-zero pos_start PackedKVCache != reference roundtrip: {nz_kv_diff}")

        cache_chunk = PackedKVCache(n_layers, specs["bf16_kv"])
        h_c1 = forward_qwen2_hidden(seq[:, :8], weights, specs["bf16_kv"], pos_start=0, cache=cache_chunk, num_attn_heads=n_q, num_kv_heads=n_kv, head_dim=hdim)
        h_c2 = forward_qwen2_hidden(seq[:, 8:16], weights, specs["bf16_kv"], pos_start=8, cache=cache_chunk, num_attn_heads=n_q, num_kv_heads=n_kv, head_dim=hdim)
        h_c3 = forward_qwen2_hidden(seq[:, 16:24], weights, specs["bf16_kv"], pos_start=16, cache=cache_chunk, num_attn_heads=n_q, num_kv_heads=n_kv, head_dim=hdim)
        h_chunk_all = torch.cat((h_c1, h_c2, h_c3), dim=1)
        chunk_diff = float((h_ref.float() - h_chunk_all.float()).abs().max().item())
        _require(chunk_diff < 5e-2, f"Multi-chunk causal attention drift too large: {chunk_diff}")

        # 3c. Verify sub-E5M2 scale clamping produces finite nonzero output on tiny tensors & 0 on zero tensor (L4)
        tiny_x = 1e-6 * torch.ones((1, 1, 1, hdim), device=dev, dtype=torch.float32)
        pk_t, sc_t = pack_2bit_kv_tensor(tiny_x, None, specs["unrot_kbias_sink4"]["k_centroids"], opt_scale_iters=2)
        _require(float(sc_t.view(torch.float8_e5m2).to(torch.float32).item()) > 0.0, "Sub-E5M2 scale underflowed to zero")
        zero_x = torch.zeros((1, 1, 1, hdim), device=dev, dtype=torch.float32)
        pk_z, sc_z = pack_2bit_kv_tensor(zero_x, None, specs["unrot_kbias_sink4"]["k_centroids"], opt_scale_iters=2)
        unp_z = unpack_2bit_kv_tensor(pk_z, sc_z, None, specs["unrot_kbias_sink4"]["k_centroids"], torch.float32)
        _require(float(unp_z.abs().max().item()) == 0.0, "Zero tensor failed exact 0 reconstruction")

        # 4. Verify R5 decoy explodes forward hidden state MSE vs Primary
        h_had_full = forward_qwen2_hidden(seq, weights, specs["had163_kbias_sink4"], num_attn_heads=n_q, num_kv_heads=n_kv, head_dim=hdim)
        h_r5_full = forward_qwen2_hidden(seq, weights, specs["r5_decoy_kbias_sink4"], num_attn_heads=n_q, num_kv_heads=n_kv, head_dim=hdim)
        mse_had = float((h_ref.float() - h_had_full.float()).pow(2).mean().item())
        mse_r5 = float((h_ref.float() - h_r5_full.float()).pow(2).mean().item())
        _require(mse_r5 > 5.0 * mse_had and mse_had > 0.0, f"R5 decoy failed to separate from primary: had={mse_had:.6f}, r5={mse_r5:.6f}")

    del seq, h_ref, h_had_16_nocache, h_p, cache_had, cache_exact, cache_nz, cache_chunk, h_had_full, h_r5_full
    del h_c1, h_c2, h_c3, h_chunk_all, k_chunks, k_cat_rt, v_cat_rt, k_nz, v_nz, k_nz_c1, v_nz_c1, k_nz_c2, v_nz_c2, k_nz_rt, v_nz_rt, tiny_x, pk_t, sc_t, zero_x, pk_z, sc_z, unp_z
    del x_test, b_test, lhs_r, rhs_r, cos_t, sin_t, k_sig_syn, kb_rope_syn, k_full_syn, v_syn
    del k_raw_hat, k_sep_hat, k_r5_hat, k_inc, v_inc, k_full_rt, v_full_rt, kb_view
    del w_emb, final_nw, layers, kb
    specs.clear()
    del specs
    alloc_after = release_model_weights(weights, dev)
    _require(alloc_after == 0, f"Mock torch selftest leaked VRAM: {alloc_after} B")

    print(
        json.dumps(
            {
                "status": "TORCH_SELFTEST_PASS",
                "device": str(dev),
                "torch_rope_linearity_max_err": torch_rope_lin_err,
                "mock_l0_k_sig_sqnr_raw_db": sqnr_raw,
                "mock_l0_k_sig_sqnr_kbias_sep_db": sqnr_sep,
                "mock_l0_k_sig_sqnr_r5_decoy_db": sqnr_r5,
                "sink4_exact_max_err": sink_err,
                "prefill_cache_parity_max_diff": prefill_parity,
                "incremental_kv_parity_max_diff": inc_kv_diff,
                "cache_bytes_verified": actual_cache_b,
                "mock_mse_had163_kbias_sink4": mse_had,
                "mock_mse_r5_decoy": mse_r5,
                "cuda_alloc_after_bytes": alloc_after,
            },
            sort_keys=True,
            indent=2,
        )
    )
    return 0


# ---------------------------------------------------------------------------
# Guarded 1-Pass Live RTX 3080 GPU Execution
# ---------------------------------------------------------------------------

def run_live_gpu() -> int:
    import torch
    from transformers import AutoTokenizer

    _require(torch.cuda.is_available(), "CUDA GPU required for --run-live-gpu")
    tdir = _track_dir()
    prereg, prereg_sha = load_prereg_from_markdown(tdir / PREREG_FILENAME)
    scan_python_ast_and_hygiene(Path(__file__).resolve())
    qcfg = prereg["kv_quant_config"]
    verify_exact_rope_had163_and_bpw(int(qcfg["d_seed_base"]), int(qcfg["sink_tokens"]), int(qcfg["ref_context_len"]))

    dev = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tmp_init = torch.empty((1,), device=dev)
    del tmp_init
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    snap_dir = _model_snapshot_dir()
    tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
    verify_tokenizer_bos_contract(tok, QWEN2_BOS_TOKEN_ID)

    wt_cfg = prereg["benchmarks"]["wikitext2"]
    wt_root = _wt2_snapshot_dir() / "wikitext-2-raw-v1"
    wt_cal_seqs = load_wt2_sequences(
        wt_root / "validation-00000-of-00001.parquet",
        expected_bytes=int(wt_cfg["val_parquet_bytes"]),
        expected_sha256=str(wt_cfg["val_parquet_sha256"]),
        tok=tok,
        num_seqs=int(wt_cfg["cal_seqs"]),
        seq_len=int(wt_cfg["cal_seq_len"]),
        seed=int(wt_cfg["cal_seed"]),
    )
    wt_eval_seqs = load_wt2_sequences(
        wt_root / "test-00000-of-00001.parquet",
        expected_bytes=int(wt_cfg["test_parquet_bytes"]),
        expected_sha256=str(wt_cfg["test_parquet_sha256"]),
        tok=tok,
        num_seqs=int(wt_cfg["eval_seqs"]),
        seq_len=int(wt_cfg["eval_seq_len"]),
        seed=int(wt_cfg["eval_seed"]),
    )
    wt_sqnr_seqs = wt_eval_seqs[: int(wt_cfg["sqnr_eval_seqs"])]
    passkey_items = build_passkey_niah_items(prereg, tok)
    arc_tasks = load_arc_challenge_eval(prereg, tok)

    pk_cfg = prereg["benchmarks"]["passkey_niah"]
    total_tokens = 0
    arm_outcomes: dict[str, Any] = {}
    t_run0 = time.monotonic()

    nvml_mon = NvmlEnergyMonitor(device_index=0, sample_hz=100.0)
    with nvml_mon:
        # ------------------------------------------------------------------
        # PHASE 1: BF16 Qwen2.5-1.5B-Instruct (8 arms)
        # ------------------------------------------------------------------
        print("[S220] Phase 1: Loading BF16 Qwen2.5-1.5B-Instruct...", flush=True)
        bf16_weights = load_all_bf16_weights(snap_dir / "model.safetensors", dev, prereg)
        bf16_arm_names = list(prereg["arms"]["bf16_phase"])
        bf16_specs = [
            build_arm_kv_spec(
                an,
                num_layers=QWEN2_NUM_LAYERS,
                dev=dev,
                d_seed_base=int(qcfg["d_seed_base"]),
                r5_seed=int(qcfg["r5_seed"]),
                lloyd_init=qcfg["lloyd_max_init"],
                opt_scale_iters=int(qcfg["opt_scale_iters"]),
            )
            for an in bf16_arm_names
        ]
        # Plain Sylvester H_128 reference spec ONLY for Walsh-coherent stress probe
        sylv_h128_ref_spec = build_arm_kv_spec(
            "sylvester_h128_ref",
            num_layers=QWEN2_NUM_LAYERS,
            dev=dev,
            d_seed_base=int(qcfg["d_seed_base"]),
            r5_seed=int(qcfg["r5_seed"]),
            lloyd_init=qcfg["lloyd_max_init"],
            opt_scale_iters=int(qcfg["opt_scale_iters"]),
        )

        print("[S220] Phase 1: Calibrating 2-bit centroids + per-channel K diag strictly on WT2_cal...", flush=True)
        cal_centroids_bf16, wt2_cal_per_channel_diag = calibrate_arm_centroids_and_cal_diag(
            bf16_weights,
            wt_cal_seqs,
            [*bf16_specs, sylv_h128_ref_spec],
            dev,
            lloyd_iters=int(qcfg["lloyd_max_iters"]),
            run_per_channel_diag=True,
        )
        total_tokens += sum(len(s) for s in wt_cal_seqs)

        print("[S220] Phase 1: Measuring L0..L27 K/V SQNR & Walsh-coherent stress probe...", flush=True)
        sqnr_walsh_bf16 = eval_real_kv_sqnr_and_walsh_stress(
            bf16_weights,
            wt_sqnr_seqs,
            bf16_specs,
            dev,
            walsh_n=int(qcfg["walsh_stress_n"]),
            walsh_seed=int(qcfg["walsh_stress_seed"]),
            real_walsh_alpha=float(qcfg["walsh_stress_real_alpha"]),
            extra_walsh_specs=(sylv_h128_ref_spec,),
        )
        total_tokens += int(sqnr_walsh_bf16["tokens_processed"])
        del sylv_h128_ref_spec

        for spec in bf16_specs:
            an = str(spec["arm_name"])
            spec["quant_calls"] = 0
            t_a0 = time.monotonic()
            wt_res = eval_wt2_long_context(bf16_weights, wt_eval_seqs, spec, dev)
            pk_res = eval_passkey_niah_live_cache(
                bf16_weights, passkey_items, spec, tok, dev,
                max_new_tokens=int(pk_cfg["max_new_tokens"]),
                passkey_digits=int(pk_cfg["passkey_digits"]),
            )
            arc_res = eval_arc_challenge_kv(bf16_weights, arc_tasks, spec, dev)
            total_tokens += int(wt_res["tokens_processed"]) + int(pk_res["tokens_processed"]) + int(arc_res["tokens_processed"])
            if spec["mode"] == "kv_2bit":
                _require(int(spec["quant_calls"]) > 0, f"Zero quantizer calls for 2-bit arm {an}")
            arm_outcomes[an] = {
                **wt_res,
                **pk_res,
                **arc_res,
                "quant_calls": int(spec["quant_calls"]),
                "elapsed_s": time.monotonic() - t_a0,
            }
            print(
                f"[S220] {an:30s} | WT2={wt_res['wt2_ppl']:8.3f} | PK={pk_res['passkey_acc']*100:5.1f}% "
                f"| ARC={arc_res['arc_acc_norm']*100:5.2f}% (L={arc_res['arc_L_ans']:.3f}) | {arm_outcomes[an]['elapsed_s']:.1f}s",
                flush=True,
            )

        torch.cuda.synchronize(dev)
        phase1_peak_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1 << 30)
        del spec
        bf16_specs.clear()
        del bf16_specs
        alloc_after_p1 = release_model_weights(bf16_weights, dev)
        _require(alloc_after_p1 == 0, f"Phase 1 BF16 teardown leaked VRAM: {alloc_after_p1} B")
        print(f"[S220] Phase 1 teardown complete: peak={phase1_peak_gib:.3f} GiB, alloc_after={alloc_after_p1} B", flush=True)

        # ------------------------------------------------------------------
        # PHASE 2: SiliQwen 2.0 (3 arms)
        # ------------------------------------------------------------------
        torch.cuda.reset_peak_memory_stats(dev)
        print("[S220] Phase 2: Loading SiliQwen 2.0 (.slqw v2 exact dequant)...", flush=True)
        slqw_weights = load_all_slqw_weights(_siliqwen2_slqw_path(), dev, prereg)
        slqw_arm_names = list(prereg["arms"]["slqw_phase"])
        slqw_specs = [
            build_arm_kv_spec(
                an,
                num_layers=QWEN2_NUM_LAYERS,
                dev=dev,
                d_seed_base=int(qcfg["d_seed_base"]),
                r5_seed=int(qcfg["r5_seed"]),
                lloyd_init=qcfg["lloyd_max_init"],
                opt_scale_iters=int(qcfg["opt_scale_iters"]),
            )
            for an in slqw_arm_names
        ]

        print("[S220] Phase 2: Calibrating SiliQwen 2.0 2-bit KV centroids strictly on WT2_cal...", flush=True)
        cal_centroids_slqw, _ = calibrate_arm_centroids_and_cal_diag(
            slqw_weights, wt_cal_seqs, slqw_specs, dev, lloyd_iters=int(qcfg["lloyd_max_iters"]), run_per_channel_diag=False
        )
        total_tokens += sum(len(s) for s in wt_cal_seqs)

        sqnr_walsh_slqw = eval_real_kv_sqnr_and_walsh_stress(
            slqw_weights,
            wt_sqnr_seqs,
            slqw_specs,
            dev,
            walsh_n=int(qcfg["walsh_stress_n"]),
            walsh_seed=int(qcfg["walsh_stress_seed"]),
            real_walsh_alpha=float(qcfg["walsh_stress_real_alpha"]),
        )
        total_tokens += int(sqnr_walsh_slqw["tokens_processed"])

        for spec in slqw_specs:
            an = str(spec["arm_name"])
            spec["quant_calls"] = 0
            t_a0 = time.monotonic()
            wt_res = eval_wt2_long_context(slqw_weights, wt_eval_seqs, spec, dev)
            pk_res = eval_passkey_niah_live_cache(
                slqw_weights, passkey_items, spec, tok, dev,
                max_new_tokens=int(pk_cfg["max_new_tokens"]),
                passkey_digits=int(pk_cfg["passkey_digits"]),
            )
            arc_res = eval_arc_challenge_kv(slqw_weights, arc_tasks, spec, dev)
            total_tokens += int(wt_res["tokens_processed"]) + int(pk_res["tokens_processed"]) + int(arc_res["tokens_processed"])
            if spec["mode"] == "kv_2bit":
                _require(int(spec["quant_calls"]) > 0, f"Zero quantizer calls for SiliQwen 2-bit arm {an}")
            arm_outcomes[an] = {
                **wt_res,
                **pk_res,
                **arc_res,
                "quant_calls": int(spec["quant_calls"]),
                "elapsed_s": time.monotonic() - t_a0,
            }
            print(
                f"[S220] {an:30s} | WT2={wt_res['wt2_ppl']:8.3f} | PK={pk_res['passkey_acc']*100:5.1f}% "
                f"| ARC={arc_res['arc_acc_norm']*100:5.2f}% (L={arc_res['arc_L_ans']:.3f}) | {arm_outcomes[an]['elapsed_s']:.1f}s",
                flush=True,
            )

        torch.cuda.synchronize(dev)
        phase2_peak_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1 << 30)
        del spec
        slqw_specs.clear()
        del slqw_specs
        alloc_after_final = release_model_weights(slqw_weights, dev)
        _require(alloc_after_final == 0, f"Phase 2 SiliQwen teardown leaked VRAM: {alloc_after_final} B")
        print(f"[S220] Phase 2 teardown complete: peak={phase2_peak_gib:.3f} GiB, alloc_after={alloc_after_final} B", flush=True)

    # Strictly AFTER nvml_mon.__exit__!
    nvml_summary = nvml_mon.summary(total_tokens)
    overall_peak_gib = max(phase1_peak_gib, phase2_peak_gib)

    outcomes_obj = {
        "schema": "aletheia.outcomes.w26.s220_kv2bit_ropebias_had16.v1",
        "track": TRACK_NAME,
        "experiment": EXPERIMENT_ID,
        "prereg_sha256": prereg_sha,
        "arms": arm_outcomes,
        "sqnr_and_walsh_bf16": sqnr_walsh_bf16,
        "sqnr_and_walsh_slqw": sqnr_walsh_slqw,
        "wt2_cal_per_channel_diag": wt2_cal_per_channel_diag,
        "calibration_centroids_bf16": cal_centroids_bf16,
        "calibration_centroids_slqw": cal_centroids_slqw,
        "runtime_stats": {
            "wall_time_s": time.monotonic() - t_run0,
            "total_tokens": int(total_tokens),
            "backprop_bytes": 0,
            "phase1_bf16_peak_vram_gib": phase1_peak_gib,
            "phase2_slqw_peak_vram_gib": phase2_peak_gib,
            "overall_peak_vram_gib": overall_peak_gib,
            "cuda_alloc_after_phase1_bytes": int(alloc_after_p1),
            "cuda_alloc_after_bytes": int(alloc_after_final),
        },
        "nvml_telemetry": nvml_summary,
    }

    outcomes_path = tdir / OUTCOMES_FILENAME
    write_json_atomic(outcomes_path, outcomes_obj)
    outcomes_sha = _file_sha256(outcomes_path)

    verdict = derive_verdict_from_outcomes(prereg, prereg_sha, outcomes_obj, outcomes_sha, tdir)
    report_md = render_stage1_report(verdict)
    write_json_atomic(tdir / VERDICT_FILENAME, verdict)
    write_text_atomic(tdir / REPORT_FILENAME, report_md)

    print(
        f"[S220] DONE | decision={verdict['decision']} | overall_pass={verdict['overall_pass']} "
        f"| KG1..4={verdict['kill_gates']['KG-1']['pass']}/{verdict['kill_gates']['KG-2']['pass']}/"
        f"{verdict['kill_gates']['KG-3']['pass']}/{verdict['kill_gates']['KG-4']['pass']} "
        f"| peak={overall_peak_gib:.3f} GiB | NVML={nvml_summary['nvml_avg_power_w']:.2f}W",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Pure-Stdlib Deterministic Verification (--check)
# ---------------------------------------------------------------------------

def run_offline_check() -> int:
    tdir = _track_dir()
    prereg, prereg_sha = load_prereg_from_markdown(tdir / PREREG_FILENAME)
    outcomes_path = tdir / OUTCOMES_FILENAME
    verdict_path = tdir / VERDICT_FILENAME
    report_path = tdir / REPORT_FILENAME

    outcomes = read_json_strict(outcomes_path)
    outcomes_sha = _file_sha256(outcomes_path)
    _require(isinstance(outcomes, dict), "paired_outcomes root must be a JSON object")
    _require(outcomes.get("schema") == OUTCOMES_SCHEMA, f"paired_outcomes schema mismatch: {outcomes.get('schema')!r}")
    _require(outcomes.get("track") == TRACK_NAME, f"paired_outcomes track mismatch: {outcomes.get('track')!r}")
    _require(outcomes.get("experiment") == EXPERIMENT_ID, f"paired_outcomes experiment mismatch: {outcomes.get('experiment')!r}")
    _require(outcomes.get("prereg_sha256") == prereg_sha, "paired_outcomes prereg_sha256 mismatch")

    recomputed_verdict = derive_verdict_from_outcomes(prereg, prereg_sha, outcomes, outcomes_sha, tdir)
    on_disk_verdict = read_json_strict(verdict_path)
    _require(isinstance(on_disk_verdict, dict) and on_disk_verdict.get("schema") == VERDICT_SCHEMA, "STAGE1_VERDICT.json schema mismatch")
    _require(_strict_json_eq(recomputed_verdict, on_disk_verdict), "STAGE1_VERDICT.json mismatch vs deterministic re-derivation")

    recomputed_bytes = canonical_json_bytes(recomputed_verdict)
    disk_bytes = _read_regular_bytes_nofollow(verdict_path)
    _require(recomputed_bytes == disk_bytes, "STAGE1_VERDICT.json non-canonical byte mismatch")

    recomputed_report = render_stage1_report(recomputed_verdict).encode("utf-8")
    disk_report = _read_regular_bytes_nofollow(report_path)
    _require(recomputed_report == disk_report, "STAGE1_REPORT.md byte parity mismatch")

    print(
        json.dumps(
            {
                "status": "CHECK_PASS",
                "track": TRACK_NAME,
                "decision": recomputed_verdict["decision"],
                "overall_pass": recomputed_verdict["overall_pass"],
                "prereg_sha256": prereg_sha,
                "outcomes_sha256": outcomes_sha,
                "verdict_sha256": _sha256_bytes(disk_bytes),
                "report_sha256": _sha256_bytes(disk_report),
            },
            sort_keys=True,
            indent=2,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track S220: Exact 0-bpw Linear-RoPE k_bias + 4-Tok Sink + Had.16.3 KV-Cache")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-selftest", action="store_true", help="Pure-stdlib RoPE linearity, Had.16.3, bpw, stats & AST self-test")
    mode.add_argument("--torch-selftest", action="store_true", help="Mock 2-layer giant-k_bias PyTorch KV quantizer & R5 decoy self-test")
    mode.add_argument("--run-live-gpu", action="store_true", help="Run full guarded 1-pass live GPU evaluation")
    mode.add_argument("--check", action="store_true", help="Pure-stdlib deterministic re-derivation & byte-parity check")
    args = parser.parse_args(argv)

    if args.cpu_selftest:
        return run_cpu_selftest()
    if args.torch_selftest:
        return run_torch_selftest()
    if args.run_live_gpu:
        return run_live_gpu()
    if args.check:
        return run_offline_check()
    raise GateFailureError("Unreachable mode")


if __name__ == "__main__":
    raise SystemExit(main())
