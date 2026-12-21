#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track S221 (EXP-Q105d / S220 SOP-22 Forward-Unlock): Exact 0-bpw Linear-RoPE k_bias
Separation + Per-Channel / Had.16.3-Seq 2-bit Keys + Sloane Had.16.3 * D * H_16 2-bit
Values (<= 2.25 bpw) on Qwen2.5-1.5B-Instruct (BF16) and SiliQwen 2.0.

MANDATORY K-06 LIVE GPU WRAPPER:
  time env HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python3 -I -B \
    "$HOME/.gemini/config/plugins/aletheia-research/scripts/host_resource_guard.py" \
    --exec --min-mem-gib 12 --require-gpu-idle --timeout-seconds 900 -- \
    "$HOME/.venvs/aletheia-gpu/bin/python3" -I -B \
    "$HOME/Projects/expedition/track-s221-kv2bit-perch-had16/run_s221_kv2bit_perch.py" \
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

TRACK_NAME = "S221"
EXPERIMENT_ID = "EXP-Q105d"
PREREG_FILENAME = "PREREGISTRATION.md"
VERDICT_FILENAME = "STAGE1_VERDICT.json"
REPORT_FILENAME = "STAGE1_REPORT.md"
OUTCOMES_FILENAME = "paired_outcomes.json"
PINNED_PREREG_SHA256 = "95634700f714ea35e517d7ab1ce067f1701698cb2eb12e1d213e29653ea280c3"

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

# Canonical GF(2)^4 bent function f(x0,x1,x2,x3) = (x0 & x1) ^ (x2 & x3)
BENT_D16_INT: tuple[int, ...] = tuple(
    -1 if (((j & 1) & ((j >> 1) & 1)) ^ (((j >> 2) & 1) & ((j >> 3) & 1))) else 1
    for j in range(16)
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
    _require(resolved.is_file() and not resolved.is_symlink(), f"Invalid HF blob target: {path.name}", HygieneError)
    return resolved


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        _require(k not in out, f"Duplicate JSON key: {k}", HygieneError)
        out[k] = v
    return out


def _reject_nonfinite_const(tok: str) -> Any:
    raise HygieneError(f"Non-finite JSON constant rejected: {tok}")


def parse_json_bytes_strict(raw: bytes, label: str) -> Any:
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_dup_keys,
            parse_constant=_reject_nonfinite_const,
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
    return ("/ho" + "me/" + user_name, "/Us" + "ers/" + user_name)


def _backprop_needles() -> tuple[str, ...]:
    return ("back" + "ward(", "auto" + "grad.grad(")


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
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if st.name in seen:
                    dup_defs.append(f"{scope_prefix}{st.name}")
                seen.add(st.name)
                _check_scope(st.body, f"{scope_prefix}{st.name}.")

    _check_scope(tree.body, "")
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            bare_asserts += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in ("back" + "ward", "grad"):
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
    weight_exts = {".slgb", ".slqw", ".safetensors", ".bin", ".pt", ".pth", ".gguf", ".slqi"}
    text_exts = {".py", ".json", ".md", ".sh"}
    needles = _leak_needles()
    for p in sorted(tdir.iterdir()):
        if p.name == "__pycache__" or p.name.endswith(".pyc"):
            raise HygieneError(f"Forbidden pycache artifact in track dir: {p.name}")
        _require(not p.is_symlink(), f"Symlink forbidden in track dir: {p.name}", HygieneError)
        if p.is_file():
            _require(p.suffix not in weight_exts, f"Weight binary forbidden in track dir: {p.name}", HygieneError)
            if p.suffix in text_exts:
                raw = _read_regular_bytes_nofollow(p)
                _require(b"\r" not in raw, f"CR byte found in {p.name}", HygieneError)
                txt = raw.decode("utf-8")
                for needle in needles:
                    _require(needle not in txt, f"Home path leak found in {p.name}", HygieneError)
    return {
        "zero_home_leaks_dir": True,
        "zero_crlf_dir": True,
        "zero_weight_files_in_track": True,
        "zero_pycache": True,
    }


# ---------------------------------------------------------------------------
# Exact Algebra: Linear-RoPE, Dyadic 16D R_16, 128D Had.16.3, Exact bpw & Stats
# ---------------------------------------------------------------------------

def splitmix64_next(state: int) -> tuple[int, int]:
    z = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = z
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x = x ^ (x >> 31)
    return z, x


def make_rademacher_diag(seed: int, n: int) -> list[int]:
    st = int(seed) & 0xFFFFFFFFFFFFFFFF
    out: list[int] = []
    for _ in range(int(n)):
        st, val = splitmix64_next(st)
        out.append(1 if (val & 1) == 0 else -1)
    return out


def compute_r16_dyadic_int() -> list[list[int]]:
    """Exact 4 * R_16 = (H163_int @ diag(BENT_D16_INT) @ HS_int) // 4 with entries in {-2,-1,0,1,2}."""
    m_int: list[list[int]] = []
    for i in range(16):
        row: list[int] = []
        for j in range(16):
            s = sum(SLOANE_HAD_16_3_INT[i][k] * BENT_D16_INT[k] * SYLVESTER_H16_INT[k][j] for k in range(16))
            _require(s % 4 == 0, f"R_16 non-dyadic entry at ({i},{j}): {s}")
            row.append(s // 4)
        m_int.append(row)
    return m_int


def _apply_rope_exact_q(vec: Sequence[Fraction], cos_h: Sequence[Fraction], sin_h: Sequence[Fraction]) -> list[Fraction]:
    half = len(vec) // 2
    out = [Fraction(0)] * len(vec)
    for i in range(half):
        x0 = vec[i]
        x1 = vec[i + half]
        c = cos_h[i]
        s = sin_h[i]
        out[i] = x0 * c - x1 * s
        out[i + half] = x1 * c + x0 * s
    return out


def exact_streaming_kv_bytes_per_head(
    seq_len: int,
    *,
    mode: str,
    k_layout: str,
    sink_tokens: int,
    full_seq_pack_tail: bool = False,
) -> tuple[int, int]:
    """Exact analytical K and V bytes per (layer, batch, kv_head) at seq_len."""
    l_tot = int(seq_len)
    if mode == "bf16":
        return l_tot * 256, l_tot * 256
    sn = min(int(sink_tokens), l_tot)
    body = l_tot - sn
    v_bytes = sn * 256 + body * 33
    if k_layout == "per_token":
        k_bytes = sn * 256 + body * 33
        return k_bytes, v_bytes
    _require(k_layout == "per_channel", f"Unknown k_layout: {k_layout}")
    n128 = body // 128
    rem128 = body % 128
    m16 = (rem128 // 16) * 16
    rem16 = rem128 - m16
    k_bytes = sn * 256 + n128 * 4224
    if m16 > 0:
        k_bytes += 128 * (m16 // 4 + 1)
    if rem16 > 0:
        if full_seq_pack_tail:
            # Arm 4 pads rem16 -> 16 (640 B); Arm 3 packs ceil(rem16/4) + 1 bytes/ch
            k_bytes += 128 * (4 + 1)
        else:
            k_bytes += rem16 * 256
    return k_bytes, v_bytes


def exact_streaming_kv_bytes_per_head_after_decode(
    prefill_len: int,
    decode_steps: int,
    *,
    mode: str,
    k_layout: str,
    sink_tokens: int,
) -> tuple[int, int]:
    """Exact analytical K and V bytes per head after prefill_len + decode_steps single-token appends."""
    l_tot = int(prefill_len) + int(decode_steps)
    if mode == "bf16":
        return l_tot * 256, l_tot * 256
    sn = min(int(sink_tokens), l_tot)
    body_tot = l_tot - sn
    v_bytes = sn * 256 + body_tot * 33
    if k_layout == "per_token":
        return sn * 256 + body_tot * 33, v_bytes
    _require(k_layout == "per_channel", f"Unknown k_layout: {k_layout}")
    # Simulate exact PackedKVCache streaming buffer flush:
    # Step 1: prefill pushes max(0, prefill_len - sink_tokens) tokens -> flush all 128s, then m16
    k_bytes = sn * 256
    body_pre = max(0, int(prefill_len) - int(sink_tokens))
    n128 = body_pre // 128
    rem = body_pre % 128
    m16 = (rem // 16) * 16
    res = rem - m16
    k_bytes += n128 * 4224
    if m16 > 0:
        k_bytes += 128 * (m16 // 4 + 1)
    # Step 2: each decode step appends 1 token (skipping any remaining sink)
    pos = int(prefill_len)
    for _ in range(int(decode_steps)):
        if pos >= int(sink_tokens):
            res += 1
            if res == 16:
                k_bytes += 128 * (4 + 1)
                res = 0
        pos += 1
    k_bytes += res * 256
    return k_bytes, v_bytes


def verify_exact_algebra_and_bpw(d_seed_base: int, ref_len: int = 2048, decode_steps: int = 12) -> dict[str, Any]:
    """Pure-stdlib exact proof of Linear-RoPE, dyadic R_16, 128D Had.16.3, and exact bpw."""
    # 1. Exact Q Linear-RoPE identity
    st = 221001
    u_q: list[Fraction] = []
    b_q: list[Fraction] = []
    for _ in range(QWEN2_HEAD_DIM):
        st, v1 = splitmix64_next(st)
        st, v2 = splitmix64_next(st)
        u_q.append(Fraction((v1 % 2001) - 1000, 17))
        b_q.append(Fraction((v2 % 2001) - 1000, 13))
    cos_q: list[Fraction] = []
    sin_q: list[Fraction] = []
    for i in range(QWEN2_HEAD_DIM // 2):
        a = Fraction(3 + (i % 7), 1)
        b = Fraction(4 + (i % 5), 1)
        den = a * a + b * b
        cos_q.append((a * a - b * b) / den)
        sin_q.append((2 * a * b) / den)
    lhs = _apply_rope_exact_q([x + y for x, y in zip(u_q, b_q)], cos_q, sin_q)
    rhs = [x + y for x, y in zip(_apply_rope_exact_q(u_q, cos_q, sin_q), _apply_rope_exact_q(b_q, cos_q, sin_q))]
    _require(all(x == y for x, y in zip(lhs, rhs)), "Exact Q RoPE linearity failed")

    # FP64 check at Qwen2.5-1.5B Layer-0 scale (||b_k|| ~ 1100)
    inv_freqs = [1.0 / (QWEN2_ROPE_THETA ** (2.0 * i / float(QWEN2_HEAD_DIM))) for i in range(QWEN2_HEAD_DIM // 2)]
    max_fp64_err = 0.0
    for pos in (0, 1, 4, 17, 1023, 2047):
        cf = [math.cos(float(pos) * f) for f in inv_freqs]
        sf = [math.sin(float(pos) * f) for f in inv_freqs]
        for i in range(QWEN2_HEAD_DIM // 2):
            x0, x1 = float(u_q[i]), float(u_q[i + 64])
            b0, b1 = 316.0 * float(b_q[i]) / 100.0, -250.0 * float(b_q[i + 64]) / 100.0
            e0 = abs(((x0 + b0) * cf[i] - (x1 + b1) * sf[i]) - ((x0 * cf[i] - x1 * sf[i]) + (b0 * cf[i] - b1 * sf[i])))
            e1 = abs(((x1 + b1) * cf[i] + (x0 + b0) * sf[i]) - ((x1 * cf[i] + x0 * sf[i]) + (b1 * cf[i] + b0 * sf[i])))
            max_fp64_err = max(max_fp64_err, e0, e1)
    _require(max_fp64_err < 1e-12, f"FP64 RoPE linearity err too large: {max_fp64_err}")

    # 2. Exact integer orthogonality of base matrices + dyadic R_16 = Had.16.3 * D_16^bent * H_16
    for mat, n, label in ((SLOANE_HAD_16_3_INT, 16, "Had.16.3"), (SYLVESTER_H16_INT, 16, "H_16"), (SYLVESTER_H8_INT, 8, "H_8")):
        for r in range(n):
            for c in range(n):
                dot = sum(mat[r][k] * mat[c][k] for k in range(n))
                _require(dot == (n if r == c else 0), f"{label} orthogonality failed at ({r},{c})")

    m16 = compute_r16_dyadic_int()
    m16_abs = sorted({abs(v) for row in m16 for v in row})
    _require(m16_abs == [0, 1, 2], f"Unexpected 4*R_16 entry magnitudes: {m16_abs}")
    for i in range(16):
        for j in range(16):
            dot_t = sum(m16[k][i] * m16[k][j] for k in range(16))
            dot_n = sum(m16[i][k] * m16[j][k] for k in range(16))
            _require(dot_t == (16 if i == j else 0) and dot_n == (16 if i == j else 0), f"4*R_16 orthogonality failed at ({i},{j})")

    # Exact max spike crest = 2.0 and max Walsh-16 crest = 1.0
    max_spike_num = max(abs(m16[i][j]) for i in range(16) for j in range(16))
    _require(max_spike_num == 2, f"Expected max_spike_crest=2.0, got {max_spike_num}")
    for w in range(16):
        wv = SYLVESTER_H16_INT[w]
        out = [abs(sum(m16[i][t] * wv[t] for t in range(16))) for i in range(16)]
        _require(all(x == 4 for x in out), f"R_16 Walsh-16 flatness violated at w={w}: {out}")

    # 3. Exact 128D Had.16.3 * D * H_16 integer orthogonality
    d128 = make_rademacher_diag(int(d_seed_base), 128)
    r128_int: list[list[int]] = [[0] * 128 for _ in range(128)]
    for br in range(8):
        for bc in range(8):
            h8v = SYLVESTER_H8_INT[br][bc]
            for ir in range(16):
                r_idx = br * 16 + ir
                for ic in range(16):
                    c_idx = bc * 16 + ic
                    r128_int[r_idx][c_idx] = sum(
                        h8v * SLOANE_HAD_16_3_INT[ir][k] * d128[bc * 16 + k] * SYLVESTER_H16_INT[k][ic]
                        for k in range(16)
                    )
    for i in range(128):
        for j in range(128):
            dot = sum(r128_int[k][i] * r128_int[k][j] for k in range(128))
            _require(dot == (2048 if i == j else 0), f"128D Had.16.3 orthogonality failed at ({i},{j})")

    # 4. Exact rational bpw verification for sink=0 and sink=4 at L=2048 & L=2060
    bf16_l2048_kv = ref_len * 512
    bf16_l2060_kv = (ref_len + decode_steps) * 512

    nosink_wt2_k, nosink_wt2_v = exact_streaming_kv_bytes_per_head(ref_len, mode="kv_2bit", k_layout="per_channel", sink_tokens=0, full_seq_pack_tail=True)
    nosink_pre_k, nosink_pre_v = exact_streaming_kv_bytes_per_head(ref_len, mode="kv_2bit", k_layout="per_channel", sink_tokens=0, full_seq_pack_tail=False)
    nosink_fin_k, nosink_fin_v = exact_streaming_kv_bytes_per_head_after_decode(ref_len, decode_steps, mode="kv_2bit", k_layout="per_channel", sink_tokens=0)

    sink4_wt2_k, sink4_wt2_v = exact_streaming_kv_bytes_per_head(ref_len, mode="kv_2bit", k_layout="per_channel", sink_tokens=4, full_seq_pack_tail=True)
    sink4_pre_k, sink4_pre_v = exact_streaming_kv_bytes_per_head(ref_len, mode="kv_2bit", k_layout="per_channel", sink_tokens=4, full_seq_pack_tail=False)
    sink4_fin_k, sink4_fin_v = exact_streaming_kv_bytes_per_head_after_decode(ref_len, decode_steps, mode="kv_2bit", k_layout="per_channel", sink_tokens=4)

    def _pack_stats(kb: int, vb: int, bf16_tot: int) -> dict[str, Any]:
        tot = kb + vb
        bpw_f = Fraction(16 * tot, bf16_tot)
        comp_f = Fraction(bf16_tot, tot)
        return {
            "k_bytes_per_head": kb,
            "v_bytes_per_head": vb,
            "kv_bytes_per_head": tot,
            "bf16_kv_bytes_per_head": bf16_tot,
            "bpw_exact": f"{bpw_f.numerator}/{bpw_f.denominator}",
            "bpw": float(bpw_f),
            "compression": float(comp_f),
        }

    accounting = {
        "nosink_wt2_l2048": _pack_stats(nosink_wt2_k, nosink_wt2_v, bf16_l2048_kv),
        "nosink_live_prefill_l2048": _pack_stats(nosink_pre_k, nosink_pre_v, bf16_l2048_kv),
        "nosink_live_final_l2060": _pack_stats(nosink_fin_k, nosink_fin_v, bf16_l2060_kv),
        "sink4_wt2_l2048": _pack_stats(sink4_wt2_k, sink4_wt2_v, bf16_l2048_kv),
        "sink4_live_prefill_l2048": _pack_stats(sink4_pre_k, sink4_pre_v, bf16_l2048_kv),
        "sink4_live_final_l2060": _pack_stats(sink4_fin_k, sink4_fin_v, bf16_l2060_kv),
    }
    _require(accounting["nosink_wt2_l2048"]["bpw_exact"] == "33/16", "Nosink L=2048 bpw mismatch")
    _require(accounting["sink4_live_prefill_l2048"]["bpw"] <= 2.15, "Sink4 L=2048 prefill bpw > 2.15")
    _require(accounting["sink4_live_final_l2060"]["bpw"] <= 2.15, "Sink4 L=2060 final bpw > 2.15")

    return {
        "rope_exact_q_zero_err": True,
        "rope_fp64_max_err": max_fp64_err,
        "r16_dyadic_4x_abs_values": m16_abs,
        "r16_exact_int_ortho": True,
        "r16_exact_max_spike_crest": 2.0,
        "r16_exact_max_walsh_crest": 1.0,
        "had163_128d_exact_int_ortho": True,
        "kv_accounting": accounting,
    }


def exact_mcnemar_one_sided_gt(a_bits: Sequence[int], b_bits: Sequence[int]) -> dict[str, Any]:
    """Exact one-sided McNemar binomial test for H1: P(A=1,B=0) > P(A=0,B=1)."""
    _require(len(a_bits) == len(b_bits) and len(a_bits) > 0, "Mismatched binary outcome lengths")
    n = len(a_bits)
    b_cnt = 0
    c_cnt = 0
    for a, b in zip(a_bits, b_bits):
        ai, bi = int(a), int(b)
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
    mean_a = sum(int(x) for x in a_bits) / float(n)
    mean_b = sum(int(x) for x in b_bits) / float(n)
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
    diffs = [float(a) - float(b) for a, b in zip(a_vals, b_vals)]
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
    """100 Hz live NVML sampler whose summary() runs strictly after __exit__."""

    def __init__(self, device_index: int = 0, sample_hz: float = 100.0) -> None:
        self.device_index = int(device_index)
        self.sample_hz = float(sample_hz)
        self.samples_mw: list[int] = []
        self.temps_c: list[int] = []
        self.t_start: float | None = None
        self.t_end: float | None = None
        self._stop = False
        self._thread: Any = None
        self._lib: Any = None
        self._handle = ctypes.c_void_p()
        self._exited = False

    def __enter__(self) -> "NvmlEnergyMonitor":
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError:
            lib = ctypes.CDLL("/usr/lib/libnvidia-ml.so.1")
        _require(lib.nvmlInit_v2() == 0, "nvmlInit_v2 failed")
        rc = lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(self.device_index), ctypes.byref(self._handle))
        _require(rc == 0, "nvmlDeviceGetHandleByIndex_v2 failed")
        self._lib = lib
        self._stop = False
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
                    self.samples_mw.append(int(pw.value))
                if lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(0), ctypes.byref(tp)) == 0:
                    self.temps_c.append(int(tp.value))
                time.sleep(period)

        self._thread = threading.Thread(target=_poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.t_end = time.monotonic()
        if self._lib is not None:
            self._lib.nvmlShutdown()
        self._exited = True

    def summary(self, tokens: int) -> dict[str, Any]:
        _require(self._exited, "NvmlEnergyMonitor.summary() must run strictly AFTER __exit__")
        _require(self.t_start is not None and self.t_end is not None, "Missing NVML timestamps")
        dur = max(1e-6, float(self.t_end - self.t_start))
        n_samp = len(self.samples_mw)
        _require(n_samp >= 1, "Zero NVML samples captured")
        avg_w = (sum(self.samples_mw) / float(n_samp)) * 1e-3
        energy_j = avg_w * dur
        tok = max(1, int(tokens))
        peak_t = float(max(self.temps_c) if self.temps_c else 0.0)
        mean_t = float(sum(self.temps_c) / float(len(self.temps_c)) if self.temps_c else 0.0)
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
# SafeTensors Reader & Exact .slqw v2 Dequant Loader (from S210/S220)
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

        meta = self.header[name]
        _require(meta.get("dtype") == "BF16", f"Expected BF16 tensor for {name}, got {meta.get('dtype')}")
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        nbytes = off1 - off0
        _require(nbytes > 0 and self.data_base + off1 <= self.file_bytes, f"Invalid offsets for {name}")
        raw = bytearray(nbytes)
        mv = memoryview(raw)
        got = 0
        while got < nbytes:
            chunk = os.pread(self.fd, min(nbytes - got, 16 << 20), self.data_base + off0 + got)
            _require(bool(chunk), f"Short pread on {name}")
            mv[got : got + len(chunk)] = chunk
            got += len(chunk)
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(tuple(meta["shape"]))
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
    n_grp = (out_f * in_f) // 32
    if qfmt == SLQW_FMT_MXFP8_G32:
        e4m3_np = np.frombuffer(_pread_exact(fd, out_f * in_f, mx_w_base + goff * 32), dtype=np.uint8).copy()
        ue8m0_np = np.frombuffer(_pread_exact(fd, n_grp, mx_s_base + goff), dtype=np.uint8).copy()
        q_t = torch.from_numpy(e4m3_np).to(dev).view(torch.float8_e4m3fn).to(torch.float32).reshape(out_f, in_f // 32, 32)
        s_t = torch.pow(2.0, torch.from_numpy(ue8m0_np).to(dev).to(torch.int32) - 127).reshape(out_f, in_f // 32, 1)
        out = (q_t * s_t).reshape(out_f, in_f).to(torch.bfloat16)
        del q_t, s_t
        return out

    _require(qfmt == SLQW_FMT_U1_G32, f"Unsupported SLQW quant format: {qfmt}")
    u4_np = np.frombuffer(_pread_exact(fd, n_grp * 16, u4_base + goff * 16), dtype=np.uint8).reshape(out_f, in_f // 32, 4, 4).copy()
    sc_np = np.frombuffer(_pread_exact(fd, n_grp * 2, sc_base + goff * 2), dtype=np.uint16).copy()
    u_t = torch.from_numpy(u4_np).to(dev)
    lo = ((u_t & 0xF).to(torch.int16) ^ 8) - 8
    hi = (((u_t >> 4) & 0xF).to(torch.int16) ^ 8) - 8
    q_i8 = torch.stack((lo, hi), dim=-1).reshape(out_f, in_f // 32, 32).to(torch.float32)
    sc_t = torch.from_numpy(sc_np.view(np.float16)).to(dev).to(torch.float32).reshape(out_f, in_f // 32, 1)
    out = unrotate_last_dim((q_i8 * sc_t).reshape(out_f, in_f), rot_h163).to(torch.bfloat16)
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
        lay_raw = _pread_exact(fd, QWEN2_NUM_LAYERS * 88, off)
        off += QWEN2_NUM_LAYERS * 88
        layers_meta = [struct.unpack_from("<10I6Q", lay_raw, i * 88) for i in range(QWEN2_NUM_LAYERS)]
        inv_bytes = (QWEN2_HEAD_DIM // 2) * 4
        inv_freq = torch.frombuffer(bytearray(_pread_exact(fd, inv_bytes, off)), dtype=torch.float32).to(dev)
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
# KV Specs: Per-Channel / Had.16.3-Seq K + Per-Token Had.16.3 V + 0-bpw k_bias
# ---------------------------------------------------------------------------

ARM_CONFIG_TABLE: dict[str, dict[str, Any]] = {
    "bf16_kv": {
        "mode": "bf16", "k_layout": "none", "k_rot": "none", "v_rot": "none",
        "k_bias_sep": False, "sink_tokens": 0, "bias_sign": 1.0,
    },
    "s220_pertok_had163_kbias": {
        "mode": "kv_2bit", "k_layout": "per_token", "k_rot": "had163_128", "v_rot": "had163_128",
        "k_bias_sep": True, "sink_tokens": 0, "bias_sign": 1.0,
    },
    "perch_unrot_k_had163_v_nosink": {
        "mode": "kv_2bit", "k_layout": "per_channel", "k_rot": "unrot", "v_rot": "had163_128",
        "k_bias_sep": True, "sink_tokens": 0, "bias_sign": 1.0,
    },
    "perch_unrot_k_had163_v_sink4": {
        "mode": "kv_2bit", "k_layout": "per_channel", "k_rot": "unrot", "v_rot": "had163_128",
        "k_bias_sep": True, "sink_tokens": 4, "bias_sign": 1.0,
    },
    "perch_had163_k_had163_v_nosink": {
        "mode": "kv_2bit", "k_layout": "per_channel", "k_rot": "had163_seq16", "v_rot": "had163_128",
        "k_bias_sep": True, "sink_tokens": 0, "bias_sign": 1.0,
    },
    "perch_had163_k_had163_v_sink4": {
        "mode": "kv_2bit", "k_layout": "per_channel", "k_rot": "had163_seq16", "v_rot": "had163_128",
        "k_bias_sep": True, "sink_tokens": 4, "bias_sign": 1.0,
    },
    "r5_no_kbias_perch_had163": {
        "mode": "kv_2bit", "k_layout": "per_channel", "k_rot": "had163_seq16", "v_rot": "had163_128",
        "k_bias_sep": False, "sink_tokens": 4, "bias_sign": 1.0,
    },
    "r5_wrong_inv_decoy": {
        "mode": "kv_2bit", "k_layout": "per_channel", "k_rot": "r5_seq16_decoy", "v_rot": "r5_128_decoy",
        "k_bias_sep": True, "sink_tokens": 4, "bias_sign": -1.0,
    },
    "slqw_bf16_kv": {
        "mode": "bf16", "k_layout": "none", "k_rot": "none", "v_rot": "none",
        "k_bias_sep": False, "sink_tokens": 0, "bias_sign": 1.0,
    },
    "slqw_s220_pertok_anchor": {
        "mode": "kv_2bit", "k_layout": "per_token", "k_rot": "had163_128", "v_rot": "had163_128",
        "k_bias_sep": True, "sink_tokens": 0, "bias_sign": 1.0,
    },
    # Diagnostic operator for sequence-axis stress probe only
    "perch_sylv_h16_ref": {
        "mode": "kv_2bit", "k_layout": "per_channel", "k_rot": "sylv_h16", "v_rot": "had163_128",
        "k_bias_sep": True, "sink_tokens": 4, "bias_sign": 1.0,
    },
}


def _build_base_hadamard_tensors_f64() -> tuple[Any, Any, Any, Any, Any]:
    import torch

    h8 = torch.tensor(SYLVESTER_H8_INT, dtype=torch.float64) / math.sqrt(8.0)
    h16 = torch.tensor(SYLVESTER_H16_INT, dtype=torch.float64) / 4.0
    had163 = torch.tensor(SLOANE_HAD_16_3_INT, dtype=torch.float64) / 4.0
    outer_had163_128 = torch.kron(h8, had163)
    inner_blk_h16 = torch.kron(torch.eye(8, dtype=torch.float64), h16)
    r16_dyadic = torch.tensor(compute_r16_dyadic_int(), dtype=torch.float64) / 4.0
    return outer_had163_128, inner_blk_h16, h16, had163, r16_dyadic


def build_arm_kv_spec(
    arm_name: str,
    *,
    num_layers: int,
    dev: Any,
    d_seed_base: int,
    r5_seed: int,
    lloyd_init: Sequence[float],
    opt_scale_iters: int = 2,
    cfg_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct exact per-layer K/V rotation operators, layout, k_bias_sep, sink & 2-bit spec."""
    import torch

    acfg = dict(cfg_override) if cfg_override is not None else dict(ARM_CONFIG_TABLE[arm_name])
    if acfg["mode"] == "bf16":
        return {
            "arm_name": arm_name,
            "mode": "bf16",
            "k_layout": "none",
            "k_rot": "none",
            "v_rot": "none",
            "k_bias_sep": False,
            "sink_tokens": 0,
            "bias_sign": 1.0,
            "quant_calls": 0,
        }

    k_layout = str(acfg["k_layout"])
    k_rot = str(acfg["k_rot"])
    v_rot = str(acfg["v_rot"])
    outer_had163_128, inner_blk_h16, h16_f64, _, r16_dyadic_f64 = _build_base_hadamard_tensors_f64()
    eye128 = torch.eye(128, dtype=torch.float64)
    eye16 = torch.eye(16, dtype=torch.float64)

    k_fwd: list[Any] = []
    k_inv: list[Any] = []
    v_fwd: list[Any] = []
    v_inv: list[Any] = []
    max_ortho_err = 0.0
    max_inv_err = 0.0

    for l_idx in range(num_layers):
        # K operator
        seed_k = int(d_seed_base) + l_idx * 2
        if k_rot == "unrot":
            k_fwd.append(None)
            k_inv.append(None)
        elif k_rot == "had163_128":
            d_vec = torch.tensor(make_rademacher_diag(seed_k, 128), dtype=torch.float64)
            rk = (outer_had163_128 * d_vec.unsqueeze(0)) @ inner_blk_h16
            o_err = float(torch.linalg.matrix_norm(rk.T @ rk - eye128, ord="fro").item())
            max_ortho_err = max(max_ortho_err, o_err)
            rk_f32 = rk.to(device=dev, dtype=torch.float32).contiguous()
            k_fwd.append(rk_f32)
            k_inv.append(rk_f32)
        elif k_rot == "had163_seq16":
            o_err = float(torch.linalg.matrix_norm(r16_dyadic_f64.T @ r16_dyadic_f64 - eye16, ord="fro").item())
            max_ortho_err = max(max_ortho_err, o_err)
            rk_f32 = r16_dyadic_f64.to(device=dev, dtype=torch.float32).contiguous()
            k_fwd.append(rk_f32)
            k_inv.append(rk_f32)
        elif k_rot == "sylv_h16":
            o_err = float(torch.linalg.matrix_norm(h16_f64.T @ h16_f64 - eye16, ord="fro").item())
            max_ortho_err = max(max_ortho_err, o_err)
            rk_f32 = h16_f64.to(device=dev, dtype=torch.float32).contiguous()
            k_fwd.append(rk_f32)
            k_inv.append(rk_f32)
        elif k_rot == "r5_seq16_decoy":
            rk_fwd = r16_dyadic_f64.clone()
            rk_fwd[:4, :] = r16_dyadic_f64[0:1, :].expand(4, 16)
            rng_k = random.Random(int(r5_seed) + l_idx * 2)
            perm16 = list(range(16))
            rng_k.shuffle(perm16)
            if perm16 == list(range(16)):
                perm16[0], perm16[1] = perm16[1], perm16[0]
            rk_inv = r16_dyadic_f64[perm16, :].contiguous()
            o_err = float(torch.linalg.matrix_norm(rk_fwd.T @ rk_fwd - eye16, ord="fro").item())
            i_err = float(torch.linalg.matrix_norm(rk_fwd.T @ rk_inv - eye16, ord="fro").item())
            max_ortho_err = max(max_ortho_err, o_err)
            max_inv_err = max(max_inv_err, i_err)
            k_fwd.append(rk_fwd.to(device=dev, dtype=torch.float32).contiguous())
            k_inv.append(rk_inv.to(device=dev, dtype=torch.float32).contiguous())
        else:
            raise GateFailureError(f"Unknown k_rot: {k_rot}")

        # V operator (always 128D per-token)
        seed_v = int(d_seed_base) + l_idx * 2 + 1
        d_vec_v = torch.tensor(make_rademacher_diag(seed_v, 128), dtype=torch.float64)
        base_v = (outer_had163_128 * d_vec_v.unsqueeze(0)) @ inner_blk_h16
        if v_rot == "had163_128":
            o_err = float(torch.linalg.matrix_norm(base_v.T @ base_v - eye128, ord="fro").item())
            max_ortho_err = max(max_ortho_err, o_err)
            rv_f32 = base_v.to(device=dev, dtype=torch.float32).contiguous()
            v_fwd.append(rv_f32)
            v_inv.append(rv_f32)
        elif v_rot == "r5_128_decoy":
            rv_fwd = base_v.clone()
            rv_fwd[:32, :] = base_v[0:1, :].expand(32, 128)
            rv_fwd[:, :16] = -rv_fwd[:, :16]
            rng_v = random.Random(int(r5_seed) + l_idx * 2 + 1)
            perm128 = list(range(128))
            rng_v.shuffle(perm128)
            if perm128 == list(range(128)):
                perm128[0], perm128[1] = perm128[1], perm128[0]
            rv_inv = base_v[perm128, :].contiguous()
            o_err = float(torch.linalg.matrix_norm(rv_fwd.T @ rv_fwd - eye128, ord="fro").item())
            i_err = float(torch.linalg.matrix_norm(rv_fwd.T @ rv_inv - eye128, ord="fro").item())
            max_ortho_err = max(max_ortho_err, o_err)
            max_inv_err = max(max_inv_err, i_err)
            v_fwd.append(rv_fwd.to(device=dev, dtype=torch.float32).contiguous())
            v_inv.append(rv_inv.to(device=dev, dtype=torch.float32).contiguous())
        else:
            raise GateFailureError(f"Unknown v_rot: {v_rot}")

    if "decoy" in k_rot or "decoy" in v_rot:
        _require(max_ortho_err > 2.0 and max_inv_err > 2.0, f"R5 decoy unexpectedly orthogonal: {max_ortho_err}/{max_inv_err}")
    else:
        _require(max_ortho_err < 1e-12 and max_inv_err < 1e-12, f"Orthogonality violation for {arm_name}: {max_ortho_err}/{max_inv_err}")

    c_init = [float(x) for x in lloyd_init]
    c_t = torch.tensor(c_init, device=dev, dtype=torch.float32)
    return {
        "arm_name": arm_name,
        "mode": "kv_2bit",
        "k_layout": k_layout,
        "k_rot": k_rot,
        "v_rot": v_rot,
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


# ---------------------------------------------------------------------------
# True 2-Bit Bit-Packing (Per-Token 128D & Per-Channel Sequence-Axis)
# ---------------------------------------------------------------------------

def _quant_pack_last_dim(y: Any, centroids: Any, *, opt_scale_iters: int = 2) -> tuple[Any, Any]:
    """2-bit Lloyd-Max quantize & bit-pack along last dim (padded to multiple of 4 for uint8 pack)."""
    import torch
    import torch.nn.functional as f_nn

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

    scale_e5m2 = s.clamp(0.0, 57344.0).to(torch.float8_e5m2)
    s_q = scale_e5m2.to(torch.float32).clamp_min(1e-8)
    yn_q = y / s_q
    q_final = (yn_q >= -t_mid).to(torch.uint8) + (yn_q >= 0.0).to(torch.uint8) + (yn_q >= t_mid).to(torch.uint8)
    n_last = int(q_final.shape[-1])
    rem4 = n_last % 4
    if rem4 != 0:
        q_final = f_nn.pad(q_final, (0, 4 - rem4), value=0)
    n_pack = int(q_final.shape[-1]) // 4
    q4 = q_final.reshape(*q_final.shape[:-1], n_pack, 4)
    packed_u8 = (q4[..., 0] | (q4[..., 1] << 2) | (q4[..., 2] << 4) | (q4[..., 3] << 6)).contiguous()
    scale_u8 = scale_e5m2.view(torch.uint8).contiguous()
    return packed_u8, scale_u8


def _unpack_last_dim(packed_u8: Any, scale_u8: Any, centroids: Any) -> Any:
    import torch

    n_unp = int(packed_u8.shape[-1]) * 4
    q_unp = torch.stack(
        (packed_u8 & 3, (packed_u8 >> 2) & 3, (packed_u8 >> 4) & 3, (packed_u8 >> 6) & 3),
        dim=-1,
    ).reshape(*packed_u8.shape[:-1], n_unp)
    s_deq = scale_u8.view(torch.float8_e5m2).to(torch.float32)
    return centroids[q_unp.long()] * s_deq


def pack_2bit_pertoken(x: Any, r_fwd: Any | None, centroids: Any, *, opt_scale_iters: int = 2) -> tuple[Any, Any]:
    y = x.float() if r_fwd is None else (x.float() @ r_fwd.T)
    return _quant_pack_last_dim(y, centroids, opt_scale_iters=opt_scale_iters)


def unpack_2bit_pertoken(packed_u8: Any, scale_u8: Any, r_inv: Any | None, centroids: Any, out_dtype: Any) -> Any:
    y_hat = _unpack_last_dim(packed_u8, scale_u8, centroids)
    x_hat = y_hat if r_inv is None else (y_hat @ r_inv)
    return x_hat.to(out_dtype)


def pack_2bit_perch_blocks128(x_blk: Any, r16_fwd: Any | None, centroids: Any, *, opt_scale_iters: int = 2) -> tuple[Any, Any]:
    """Pack (B, H, n_blk, 128_tok, 128_ch) per-channel along 128-tok axis -> (B,H,n_blk,128_ch,32) + (..,1)."""
    y = x_blk.transpose(-2, -1).float()  # (B, H, n_blk, 128_ch, 128_tok)
    if r16_fwd is not None:
        sh = y.shape
        y = (y.reshape(*sh[:-1], 8, 16) @ r16_fwd.T).reshape(sh)
    return _quant_pack_last_dim(y, centroids, opt_scale_iters=opt_scale_iters)


def unpack_2bit_perch_blocks128(packed_u8: Any, scale_u8: Any, r16_inv: Any | None, centroids: Any, out_dtype: Any) -> Any:
    """Unpack (B, H, n_blk, 128_ch, 32) -> (B, H, n_blk * 128, 128_ch)."""
    y_hat = _unpack_last_dim(packed_u8, scale_u8, centroids)  # (B, H, n_blk, 128_ch, 128_tok)
    if r16_inv is not None:
        sh = y_hat.shape
        y_hat = (y_hat.reshape(*sh[:-1], 8, 16) @ r16_inv).reshape(sh)
    x_hat = y_hat.transpose(-2, -1).contiguous()  # (B, H, n_blk, 128_tok, 128_ch)
    b_sz, h_sz, n_blk, _, d_sz = x_hat.shape
    return x_hat.reshape(b_sz, h_sz, n_blk * 128, d_sz).to(out_dtype)


def pack_2bit_perch_var_chunk(x_ch: Any, r16_fwd: Any | None, centroids: Any, *, opt_scale_iters: int = 2) -> tuple[Any, Any, int]:
    """Pack (B, H, n_tok, 128_ch) per-channel along n_tok (zero-padding to multiple of 16 if r16_fwd)."""
    import torch.nn.functional as f_nn

    n_tok = int(x_ch.shape[2])
    _require(n_tok >= 1, "Empty per-channel chunk")
    y = x_ch.transpose(-2, -1).float()  # (B, H, 128_ch, n_tok)
    if r16_fwd is not None:
        rem16 = n_tok % 16
        if rem16 != 0:
            y = f_nn.pad(y, (0, 16 - rem16), value=0.0)
        n_pad = int(y.shape[-1])
        sh = y.shape
        y = (y.reshape(*sh[:-1], n_pad // 16, 16) @ r16_fwd.T).reshape(sh)
    pk, sc = _quant_pack_last_dim(y, centroids, opt_scale_iters=opt_scale_iters)
    return pk, sc, n_tok


def unpack_2bit_perch_var_chunk(
    packed_u8: Any,
    scale_u8: Any,
    orig_n_tok: int,
    r16_inv: Any | None,
    centroids: Any,
    out_dtype: Any,
) -> Any:
    """Unpack variable-length per-channel chunk back to (B, H, orig_n_tok, 128_ch)."""
    y_hat = _unpack_last_dim(packed_u8, scale_u8, centroids)  # (B, H, 128_ch, n_pack)
    if r16_inv is not None:
        sh = y_hat.shape
        n_pad = int(sh[-1])
        _require(n_pad % 16 == 0, f"Expected padded multiple of 16, got {n_pad}")
        y_hat = (y_hat.reshape(*sh[:-1], n_pad // 16, 16) @ r16_inv).reshape(sh)
    x_hat = y_hat[..., : int(orig_n_tok)].transpose(-2, -1).contiguous()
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


def _roundtrip_k_body(k_in: Any, kv_spec: dict[str, Any], layer_idx: int, out_dtype: Any) -> Any:
    """Roundtrip body K tensor (B, H, T_body, 128) via exact bit-packing (0 BF16 tail escape hatch)."""
    import torch

    opt_iters = int(kv_spec["opt_scale_iters"])
    k_layout = str(kv_spec["k_layout"])
    if k_layout == "per_token":
        kp, ks = pack_2bit_pertoken(k_in, kv_spec["k_fwd"][layer_idx], kv_spec["k_centroids"], opt_scale_iters=opt_iters)
        return unpack_2bit_pertoken(kp, ks, kv_spec["k_inv"][layer_idx], kv_spec["k_centroids"], out_dtype)

    _require(k_layout == "per_channel", f"Unknown k_layout: {k_layout}")
    b_sz, h_sz, t_body, d_sz = k_in.shape
    n128 = int(t_body) // 128
    rem128 = int(t_body) % 128
    parts: list[Any] = []
    if n128 > 0:
        x_blk = k_in[:, :, : n128 * 128, :].reshape(b_sz, h_sz, n128, 128, d_sz)
        pk128, sc128 = pack_2bit_perch_blocks128(x_blk, kv_spec["k_fwd"][layer_idx], kv_spec["k_centroids"], opt_scale_iters=opt_iters)
        parts.append(unpack_2bit_perch_blocks128(pk128, sc128, kv_spec["k_inv"][layer_idx], kv_spec["k_centroids"], out_dtype))
    if rem128 > 0:
        tail = k_in[:, :, n128 * 128 :, :]
        m16 = (rem128 // 16) * 16
        rem16 = rem128 - m16
        if m16 > 0:
            pk_m, sc_m, n_m = pack_2bit_perch_var_chunk(tail[:, :, :m16, :], kv_spec["k_fwd"][layer_idx], kv_spec["k_centroids"], opt_scale_iters=opt_iters)
            parts.append(unpack_2bit_perch_var_chunk(pk_m, sc_m, n_m, kv_spec["k_inv"][layer_idx], kv_spec["k_centroids"], out_dtype))
        if rem16 > 0:
            pk_r, sc_r, n_r = pack_2bit_perch_var_chunk(tail[:, :, m16:, :], kv_spec["k_fwd"][layer_idx], kv_spec["k_centroids"], opt_scale_iters=opt_iters)
            parts.append(unpack_2bit_perch_var_chunk(pk_r, sc_r, n_r, kv_spec["k_inv"][layer_idx], kv_spec["k_centroids"], out_dtype))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)


def roundtrip_kv_for_spec(
    k_full: Any,
    k_sig_f32: Any | None,
    k_bias_rope_f32: Any | None,
    v_full: Any,
    kv_spec: dict[str, Any],
    layer_idx: int,
) -> tuple[Any, Any]:
    """Full-sequence KV quantize->pack->unpack with exact 0-bpw k_bias-sep + optional sink."""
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
        _require(k_sig_f32 is not None and k_bias_rope_f32 is not None, "Missing k_sig/k_bias_rope")
        k_sig_hat = _roundtrip_k_body(k_sig_f32[:, :, sink_n:, :], kv_spec, layer_idx, torch.float32)
        k_body = (k_sig_hat + float(kv_spec["bias_sign"]) * k_bias_rope_f32[:, :, sink_n:, :]).to(out_dtype)
    else:
        k_body = _roundtrip_k_body(k_full[:, :, sink_n:, :], kv_spec, layer_idx, out_dtype)

    vp, vs = pack_2bit_pertoken(v_full[:, :, sink_n:, :], kv_spec["v_fwd"][layer_idx], kv_spec["v_centroids"], opt_scale_iters=opt_iters)
    v_body = unpack_2bit_pertoken(vp, vs, kv_spec["v_inv"][layer_idx], kv_spec["v_centroids"], out_dtype)

    if sink_n > 0:
        return torch.cat((k_full[:, :, :sink_n, :], k_body), dim=2), torch.cat((v_full[:, :, :sink_n, :], v_body), dim=2)
    return k_body, v_body


class PackedKVCache:
    """Live incremental KV cache: optional BF16 sink + packed 2-bit K (per-ch w/ <16 BF16 res) & V (per-tok)."""

    def __init__(self, num_layers: int, kv_spec: dict[str, Any]) -> None:
        self.num_layers = int(num_layers)
        self.kv_spec = kv_spec
        self.mode = str(kv_spec["mode"])
        self.k_layout = str(kv_spec.get("k_layout", "none"))
        self.k_bias_sep = bool(kv_spec.get("k_bias_sep", False))
        self.sink_tokens = int(kv_spec.get("sink_tokens", 0))
        self.bias_sign = float(kv_spec.get("bias_sign", 1.0))
        self.seq_len = 0
        self.k_sink: list[Any] = [None] * self.num_layers
        self.v_sink: list[Any] = [None] * self.num_layers
        self.k_body_tok: list[Any] = [None] * self.num_layers
        self.k_body_128: list[Any] = [None] * self.num_layers
        self.k_var_blocks: list[list[tuple[Any, Any, int]]] = [[] for _ in range(self.num_layers)]
        self.k_res: list[Any] = [None] * self.num_layers
        self.v_body: list[Any] = [None] * self.num_layers

    def _has_layer_data(self, layer_idx: int) -> bool:
        return (
            self.k_sink[layer_idx] is not None
            or self.k_body_tok[layer_idx] is not None
            or self.k_body_128[layer_idx] is not None
            or bool(self.k_var_blocks[layer_idx])
            or self.k_res[layer_idx] is not None
        )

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

        t_new = int(v_new.shape[2])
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
        n_sink_in = max(0, min(t_new, self.sink_tokens - int(pos_start)))

        if n_sink_in > 0:
            ks_in = k_full_or_sink[:, :, :n_sink_in, :].contiguous()
            vs_in = v_new[:, :, :n_sink_in, :].contiguous()
            if self.k_sink[layer_idx] is None:
                self.k_sink[layer_idx] = ks_in
                self.v_sink[layer_idx] = vs_in
            else:
                self.k_sink[layer_idx] = torch.cat((self.k_sink[layer_idx], ks_in), dim=2)
                self.v_sink[layer_idx] = torch.cat((self.v_sink[layer_idx], vs_in), dim=2)

        if n_sink_in < t_new:
            opt_iters = int(spec["opt_scale_iters"])
            # V: always pack immediately per-token
            v_pack_in = v_new[:, :, n_sink_in:, :]
            vp, vs = pack_2bit_pertoken(v_pack_in, spec["v_fwd"][layer_idx], spec["v_centroids"], opt_scale_iters=opt_iters)
            spec["quant_calls"] = int(spec.get("quant_calls", 0)) + 1
            if self.v_body[layer_idx] is None:
                self.v_body[layer_idx] = (vp, vs)
            else:
                ovp, ovs = self.v_body[layer_idx]
                self.v_body[layer_idx] = (torch.cat((ovp, vp), dim=2), torch.cat((ovs, vs), dim=2))

            # K: either per-token or per-channel with <16-token BF16 residual buffer
            if self.k_bias_sep:
                _require(k_sig_f32 is not None, "Missing k_sig_f32 in PackedKVCache")
                k_in = k_sig_f32[:, :, n_sink_in:, :].to(out_dtype)
            else:
                k_in = k_full_or_sink[:, :, n_sink_in:, :].to(out_dtype)

            if self.k_layout == "per_token":
                kp, ks = pack_2bit_pertoken(k_in, spec["k_fwd"][layer_idx], spec["k_centroids"], opt_scale_iters=opt_iters)
                spec["quant_calls"] = int(spec.get("quant_calls", 0)) + 1
                if self.k_body_tok[layer_idx] is None:
                    self.k_body_tok[layer_idx] = (kp, ks)
                else:
                    okp, oks = self.k_body_tok[layer_idx]
                    self.k_body_tok[layer_idx] = (torch.cat((okp, kp), dim=2), torch.cat((oks, ks), dim=2))
            else:
                _require(self.k_layout == "per_channel", f"Unknown k_layout: {self.k_layout}")
                if self.k_res[layer_idx] is None:
                    buf = k_in.contiguous()
                else:
                    buf = torch.cat((self.k_res[layer_idx], k_in), dim=2).contiguous()
                r_len = int(buf.shape[2])
                if r_len >= 128:
                    n128 = r_len // 128
                    b_sz, h_sz, _, d_sz = buf.shape
                    x128 = buf[:, :, : n128 * 128, :].reshape(b_sz, h_sz, n128, 128, d_sz)
                    pk128, sc128 = pack_2bit_perch_blocks128(x128, spec["k_fwd"][layer_idx], spec["k_centroids"], opt_scale_iters=opt_iters)
                    spec["quant_calls"] = int(spec.get("quant_calls", 0)) + 1
                    if self.k_body_128[layer_idx] is None:
                        self.k_body_128[layer_idx] = (pk128, sc128)
                    else:
                        opk, osc = self.k_body_128[layer_idx]
                        self.k_body_128[layer_idx] = (torch.cat((opk, pk128), dim=2), torch.cat((osc, sc128), dim=2))
                    buf = buf[:, :, n128 * 128 :, :].contiguous()
                    r_len = int(buf.shape[2])
                if r_len >= 16:
                    m16 = (r_len // 16) * 16
                    pk_v, sc_v, n_v = pack_2bit_perch_var_chunk(buf[:, :, :m16, :], spec["k_fwd"][layer_idx], spec["k_centroids"], opt_scale_iters=opt_iters)
                    spec["quant_calls"] = int(spec.get("quant_calls", 0)) + 1
                    self.k_var_blocks[layer_idx].append((pk_v, sc_v, n_v))
                    buf = buf[:, :, m16:, :].contiguous()
                    r_len = int(buf.shape[2])
                self.k_res[layer_idx] = buf if r_len > 0 else None

        # Reconstruct full K & V for attention
        k_parts: list[Any] = []
        v_parts: list[Any] = []
        if self.k_sink[layer_idx] is not None:
            k_parts.append(self.k_sink[layer_idx])
            v_parts.append(self.v_sink[layer_idx])

        k_body_parts: list[Any] = []
        k_deq_dtype = torch.float32 if self.k_bias_sep else out_dtype
        if self.k_body_tok[layer_idx] is not None:
            akp, aks = self.k_body_tok[layer_idx]
            k_body_parts.append(unpack_2bit_pertoken(akp, aks, spec["k_inv"][layer_idx], spec["k_centroids"], k_deq_dtype))
        if self.k_body_128[layer_idx] is not None:
            pk128, sc128 = self.k_body_128[layer_idx]
            k_body_parts.append(unpack_2bit_perch_blocks128(pk128, sc128, spec["k_inv"][layer_idx], spec["k_centroids"], k_deq_dtype))
        for pk_v, sc_v, n_v in self.k_var_blocks[layer_idx]:
            k_body_parts.append(unpack_2bit_perch_var_chunk(pk_v, sc_v, n_v, spec["k_inv"][layer_idx], spec["k_centroids"], k_deq_dtype))
        if self.k_res[layer_idx] is not None:
            k_body_parts.append(self.k_res[layer_idx].to(k_deq_dtype))

        if k_body_parts:
            k_body_raw = k_body_parts[0] if len(k_body_parts) == 1 else torch.cat(k_body_parts, dim=2)
            if self.k_bias_sep:
                _require(k_bias_view is not None, "Missing k_bias_view on PackedKVCache unpack")
                body_len = int(k_body_raw.shape[2])
                cos_b = cos_all[:, self.sink_tokens : self.sink_tokens + body_len, :].unsqueeze(1)
                sin_b = sin_all[:, self.sink_tokens : self.sink_tokens + body_len, :].unsqueeze(1)
                kb_rope = apply_rope_qwen2_f32(k_bias_view, cos_b, sin_b)
                k_parts.append((k_body_raw + self.bias_sign * kb_rope).to(out_dtype))
            else:
                k_parts.append(k_body_raw.to(out_dtype))

        if self.v_body[layer_idx] is not None:
            avp, avs = self.v_body[layer_idx]
            v_parts.append(unpack_2bit_pertoken(avp, avs, spec["v_inv"][layer_idx], spec["v_centroids"], out_dtype))

        k_use = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=2)
        v_use = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=2)
        return k_use, v_use

    def memory_bytes(self) -> int:
        total = 0
        for store in (self.k_sink, self.v_sink, self.k_res):
            for item in store:
                if item is not None:
                    total += int(item.numel() * item.element_size())
        for store in (self.k_body_tok, self.k_body_128, self.v_body):
            for item in store:
                if item is not None:
                    total += int(item[0].numel() * item[0].element_size() + item[1].numel() * item[1].element_size())
        for blist in self.k_var_blocks:
            for pk, sc, _ in blist:
                total += int(pk.numel() * pk.element_size() + sc.numel() * sc.element_size())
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
        is_prefill = (not cache._has_layer_data(layer_idx)) and (t_len > 1)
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
        ctx = f_nn.scaled_dot_product_attention(q, k_use, v_use, attn_mask=None, is_causal=is_prefill, enable_gqa=True)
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
# Strict WT2_cal Calibration & Deterministic WT2_cal Primary Selection
# ---------------------------------------------------------------------------

def calibrate_arm_centroids(
    weights: dict[str, Any],
    wt_cal_seqs: Sequence[list[int]],
    kv_specs: Sequence[dict[str, Any]],
    dev: Any,
    *,
    lloyd_iters: int = 16,
    tokens_per_seq: int = 256,
) -> dict[str, dict[str, list[float]]]:
    """Capture clean K_full, K_sig, V on WT2_cal once; fit exact-layout 2-bit Lloyd-Max per arm."""
    import torch

    n_layers = len(weights["layers"])
    bf16_ref = {"arm_name": "cal_capture", "mode": "bf16", "k_bias_sep": False, "sink_tokens": 0, "quant_calls": 0}
    captured_kfull: list[list[Any]] = [[] for _ in range(n_layers)]
    captured_ksig: list[list[Any]] = [[] for _ in range(n_layers)]
    captured_v: list[list[Any]] = [[] for _ in range(n_layers)]

    with torch.inference_mode():
        for seq in wt_cal_seqs:
            def _hook(l_idx: int, k_full: Any, k_sig_f32: Any, _kb_rope: Any, v_t: Any) -> None:
                captured_kfull[l_idx].append(k_full[0].detach().to(device="cpu", dtype=torch.bfloat16))
                captured_ksig[l_idx].append(k_sig_f32[0].detach().to(device="cpu", dtype=torch.bfloat16))
                captured_v[l_idx].append(v_t[0].detach().to(device="cpu", dtype=torch.bfloat16))

            in_t = torch.tensor([seq], device=dev, dtype=torch.long)
            _ = forward_qwen2_hidden(in_t, weights, bf16_ref, capture_kv_hook=_hook)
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

    def _gather_pertok(chunks_seq: list[Any], sink_n: int) -> Any:
        parts: list[Any] = []
        for ch in chunks_seq:
            t_len = int(ch.shape[1])
            st = min(int(sink_n), max(0, t_len - 1))
            avail = t_len - st
            stride = max(1, avail // int(tokens_per_seq))
            idx = list(range(st, t_len, stride))[: int(tokens_per_seq)]
            parts.append(ch[:, idx, :].reshape(-1, QWEN2_HEAD_DIM))
        return torch.cat(parts, dim=0)

    def _gather_perch128(chunks_seq: list[Any], sink_n: int) -> Any:
        parts: list[Any] = []
        for ch in chunks_seq:
            body = ch[:, int(sink_n) :, :]
            n_blk = int(body.shape[1]) // 128
            if n_blk <= 0:
                continue
            bt = body[:, : n_blk * 128, :].reshape(QWEN2_NUM_KV_HEADS, n_blk, 128, QWEN2_HEAD_DIM).transpose(2, 3)
            parts.append(bt.reshape(-1, 128))
        return torch.cat(parts, dim=0)

    cal_summary: dict[str, dict[str, list[float]]] = {}
    with torch.inference_mode():
        for spec in kv_specs:
            if spec["mode"] != "kv_2bit":
                continue
            aname = str(spec["arm_name"])
            if "decoy" in str(spec["k_rot"]):
                continue
            sink_n = int(spec["sink_tokens"])
            k_src = captured_ksig if bool(spec["k_bias_sep"]) else captured_kfull
            k_layout = str(spec["k_layout"])

            # Calibrate K centroids on exact K layout (per_token 128D vs per_channel 128-tok)
            k_abs_chunks: list[Any] = []
            for l_idx in range(n_layers):
                r_k = spec["k_fwd"][l_idx]
                if k_layout == "per_token":
                    x_gpu = _gather_pertok(k_src[l_idx], sink_n).to(device=dev, dtype=torch.float32)
                    y_gpu = x_gpu if r_k is None else (x_gpu @ r_k.T)
                else:
                    x_gpu = _gather_perch128(k_src[l_idx], sink_n).to(device=dev, dtype=torch.float32)
                    if r_k is None:
                        y_gpu = x_gpu
                    else:
                        sh = x_gpu.shape
                        y_gpu = (x_gpu.reshape(sh[0], 8, 16) @ r_k.T).reshape(sh)
                rms = y_gpu.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                k_abs_chunks.append((y_gpu / rms).abs().reshape(-1).cpu())
                del x_gpu, y_gpu, rms
            k_all = torch.cat(k_abs_chunks, dim=0).to(dev)
            del k_abs_chunks
            kc_list = _fit_lloyd_1d(k_all, float(spec["k_centroids"][2].item()), float(spec["k_centroids"][3].item()))
            del k_all
            spec["k_centroids"] = torch.tensor(kc_list, device=dev, dtype=torch.float32)
            spec["k_centroids_list"] = kc_list

            # Calibrate V centroids (always per-token Had.16.3 * D * H_16)
            v_abs_chunks: list[Any] = []
            for l_idx in range(n_layers):
                x_gpu = _gather_pertok(captured_v[l_idx], sink_n).to(device=dev, dtype=torch.float32)
                r_v = spec["v_fwd"][l_idx]
                y_gpu = x_gpu if r_v is None else (x_gpu @ r_v.T)
                rms = y_gpu.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                v_abs_chunks.append((y_gpu / rms).abs().reshape(-1).cpu())
                del x_gpu, y_gpu, rms
            v_all = torch.cat(v_abs_chunks, dim=0).to(dev)
            del v_abs_chunks
            vc_list = _fit_lloyd_1d(v_all, float(spec["v_centroids"][2].item()), float(spec["v_centroids"][3].item()))
            del v_all
            spec["v_centroids"] = torch.tensor(vc_list, device=dev, dtype=torch.float32)
            spec["v_centroids_list"] = vc_list

            cal_summary[aname] = {"K": list(kc_list), "V": list(vc_list)}

        # Copy calibrated perch_had163_k_had163_v_sink4 centroids to r5_wrong_inv_decoy
        ref_spec = next((s for s in kv_specs if s["arm_name"] == "perch_had163_k_had163_v_sink4"), None)
        decoy_spec = next((s for s in kv_specs if s["arm_name"] == "r5_wrong_inv_decoy"), None)
        if ref_spec is not None and decoy_spec is not None:
            decoy_spec["k_centroids"] = ref_spec["k_centroids"].clone()
            decoy_spec["v_centroids"] = ref_spec["v_centroids"].clone()
            decoy_spec["k_centroids_list"] = list(ref_spec["k_centroids_list"])
            decoy_spec["v_centroids_list"] = list(ref_spec["v_centroids_list"])
            cal_summary["r5_wrong_inv_decoy"] = {
                "K": list(decoy_spec["k_centroids_list"]),
                "V": list(decoy_spec["v_centroids_list"]),
            }

    del captured_kfull, captured_ksig, captured_v
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return cal_summary


def select_primary_from_cal_ppls(cal_ppls: dict[str, dict[str, float]], candidates: Sequence[str]) -> str:
    """Deterministic WT2_cal selection: min PPL, tie-break had163_k > unrot_k, nosink > sink4."""
    _require(len(candidates) > 0, "Empty cal_candidates")
    for c in candidates:
        _require(c in cal_ppls, f"Missing WT2_cal result for candidate {c}")
    return min(
        candidates,
        key=lambda name: (
            round(float(cal_ppls[name]["wt2_cal_ppl"]), 9),
            0 if "had163_k" in name else 1,
            0 if "nosink" in name else 1,
            name,
        ),
    )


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
# Evaluation Suites (WT2 L=2048, Passkey Live Cache, Exact-Len ARC, SQNR+Stress)
# ---------------------------------------------------------------------------

def eval_wt2_long_context(
    weights: dict[str, Any],
    wt_eval_seqs: Sequence[list[int]],
    kv_spec: dict[str, Any],
    dev: Any,
    *,
    logit_chunk: int = 512,
) -> dict[str, Any]:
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
                seq_nll += float(f_nn.cross_entropy(logits, targets, reduction="sum").item())
                del logits
            del in_t, h_final
            nll_sum_total += seq_nll
            tok_count_total += seq_toks
            seq_nlls.append(_require_finite(seq_nll / float(seq_toks), "wt2_seq_nll"))

    mean_nll = _require_finite(nll_sum_total / float(tok_count_total), "wt2_mean_nll")
    ppl = _require_finite(math.exp(min(mean_nll, 80.0)), "wt2_ppl")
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
    """TRUE prefill + incremental bit-packed PackedKVCache greedy decode with byte-exact checks."""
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
    digit_re = re.compile(r"\d{" + str(int(passkey_digits)) + r"}")

    with torch.inference_mode():
        for ctx_len in sorted(by_len.keys()):
            group = by_len[ctx_len]
            bsz_max = 4 if ctx_len <= 1024 else 2
            for start in range(0, len(group), bsz_max):
                batch = group[start : start + bsz_max]
                bsz = len(batch)
                in_t = torch.tensor([it["input_ids"] for it in batch], device=dev, dtype=torch.long)
                cache = PackedKVCache(n_layers, kv_spec)

                h_pre = forward_qwen2_hidden(in_t, weights, kv_spec, pos_start=0, cache=cache)
                tokens_processed += bsz * ctx_len
                if ctx_len == 2048 and observed_prefill_bytes_l2048 is None:
                    observed_prefill_bytes_l2048 = cache.memory_bytes()
                    bf16_prefill_bytes_l2048 = n_layers * bsz * QWEN2_NUM_KV_HEADS * ctx_len * 512
                    ek, ev = exact_streaming_kv_bytes_per_head(
                        ctx_len,
                        mode=str(kv_spec["mode"]),
                        k_layout=str(kv_spec["k_layout"]),
                        sink_tokens=int(kv_spec["sink_tokens"]),
                        full_seq_pack_tail=False,
                    )
                    expected_b = n_layers * bsz * QWEN2_NUM_KV_HEADS * (ek + ev)
                    _require(
                        observed_prefill_bytes_l2048 == expected_b,
                        f"Live L=2048 prefill bytes mismatch for {kv_spec['arm_name']}: {observed_prefill_bytes_l2048} != {expected_b}",
                    )

                last_h = h_pre[:, -1:, :]
                del in_t, h_pre

                logits = f_nn.linear(last_h[:, 0, :], w_emb).float()
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                del logits, last_h

                gen_ids: list[list[int]] = [[int(next_tok[b, 0].item())] for b in range(bsz)]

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
                    bf16_final_bytes_l2048 = n_layers * bsz * QWEN2_NUM_KV_HEADS * total_t * 512
                    ek_f, ev_f = exact_streaming_kv_bytes_per_head_after_decode(
                        ctx_len,
                        int(max_new_tokens) - 1,
                        mode=str(kv_spec["mode"]),
                        k_layout=str(kv_spec["k_layout"]),
                        sink_tokens=int(kv_spec["sink_tokens"]),
                    )
                    expected_fb = n_layers * bsz * QWEN2_NUM_KV_HEADS * (ek_f + ev_f)
                    _require(
                        observed_final_bytes_l2048 == expected_fb,
                        f"Live L=2048 final bytes mismatch for {kv_spec['arm_name']}: {observed_final_bytes_l2048} != {expected_fb}",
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

    prefill_comp = (
        float(bf16_prefill_bytes_l2048) / float(observed_prefill_bytes_l2048)
        if observed_prefill_bytes_l2048 and bf16_prefill_bytes_l2048
        else 1.0
    )
    final_comp = (
        float(bf16_final_bytes_l2048) / float(observed_final_bytes_l2048)
        if observed_final_bytes_l2048 and bf16_final_bytes_l2048
        else 1.0
    )
    return {
        "passkey_acc": acc,
        "passkey_correct": sum(hits),
        "passkey_total": len(hits),
        "passkey_hits": hits,
        "passkey_by_depth": by_depth,
        "passkey_by_ctx_len": by_ctx,
        "live_l2048_prefill_bytes": int(observed_prefill_bytes_l2048 or 0),
        "live_l2048_bf16_prefill_bytes": int(bf16_prefill_bytes_l2048 or 0),
        "live_l2048_prefill_compression": prefill_comp,
        "live_l2048_prefill_bpw": 16.0 / prefill_comp,
        "live_l2048_final_bytes": int(observed_final_bytes_l2048 or 0),
        "live_l2048_bf16_final_bytes": int(bf16_final_bytes_l2048 or 0),
        "live_l2048_final_compression": final_comp,
        "live_l2048_final_bpw": 16.0 / final_comp,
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
    """Evaluate ARC-Challenge (N=300) grouped by EXACT sequence length (ZERO pad tokens!)."""
    import torch
    import torch.nn.functional as f_nn

    w_emb = weights["w_emb"]
    by_exact_len: dict[int, list[tuple[int, int, int, list[int]]]] = {}
    for t_idx, t in enumerate(arc_tasks):
        p_ids = t["p_ids"]
        for o_idx, a_ids in enumerate(t["opt_a_ids"]):
            full = [*p_ids, *a_ids]
            by_exact_len.setdefault(len(full), []).append((t_idx, o_idx, len(p_ids), full))

    task_opt_ll = [[0.0] * len(t["opt_a_ids"]) for t in arc_tasks]
    tokens_processed = 0

    with torch.inference_mode():
        for seq_len in sorted(by_exact_len.keys()):
            jobs = by_exact_len[seq_len]
            for start in range(0, len(jobs), int(batch_seqs)):
                chunk = jobs[start : start + int(batch_seqs)]
                bsz = len(chunk)
                in_mat = torch.tensor([j[3] for j in chunk], device=dev, dtype=torch.long)
                tokens_processed += bsz * seq_len

                h_final = forward_qwen2_hidden(in_mat, weights, kv_spec)
                h_flat = h_final.reshape(bsz * seq_len, QWEN2_HIDDEN_SIZE)

                flat_pos: list[int] = []
                flat_tgt: list[int] = []
                spans: list[tuple[int, int, int, int]] = []
                off = 0
                for row_i, (t_idx, o_idx, lp, full) in enumerate(chunk):
                    la = seq_len - lp
                    base = row_i * seq_len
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


def eval_real_kv_sqnr_and_seq_stress(
    weights: dict[str, Any],
    wt_sqnr_seqs: Sequence[list[int]],
    kv_specs: Sequence[dict[str, Any]],
    dev: Any,
    *,
    run_seq_stress: bool = False,
    stress_n: int = 512,
    stress_seed: int = 221601,
    real_spike_alpha: float = 10.0,
    sylv_h16_ref_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure exact L0..L27 K_full, K_signal & V SQNR + Sequence-Axis Spike/Walsh-16 Stress Probe."""
    import torch

    n_layers = len(weights["layers"])
    bf16_spec = {"arm_name": "sqnr_capture", "mode": "bf16", "k_bias_sep": False, "sink_tokens": 0, "quant_calls": 0}
    quant_specs = [s for s in kv_specs if s["mode"] == "kv_2bit"]

    acc: dict[str, dict[str, dict[str, list[float]]]] = {}
    for s in quant_specs:
        an = str(s["arm_name"])
        acc[an] = {
            "K_full": {"sig": [0.0] * n_layers, "err": [0.0] * n_layers, "body_sig": [0.0] * n_layers, "body_err": [0.0] * n_layers},
            "K_signal": {"sig": [0.0] * n_layers, "err": [0.0] * n_layers, "body_sig": [0.0] * n_layers, "body_err": [0.0] * n_layers},
            "V": {"sig": [0.0] * n_layers, "err": [0.0] * n_layers, "body_sig": [0.0] * n_layers, "body_err": [0.0] * n_layers},
        }

    real_ksig_ch_l0: list[Any] = []
    tokens_processed = 0

    with torch.inference_mode():
        for seq in wt_sqnr_seqs:
            def _hook(l_idx: int, k_full: Any, k_sig_f32: Any, k_bias_rope_f32: Any, v_t: Any) -> None:
                if run_seq_stress and l_idx == 0 and sum(int(t.shape[0]) for t in real_ksig_ch_l0) < int(stress_n):
                    body = k_sig_f32[0, :, 4:, :]  # (H, T-4, 128)
                    n_blk = int(body.shape[1]) // 128
                    if n_blk > 0:
                        ch_mat = body[:, : n_blk * 128, :].reshape(QWEN2_NUM_KV_HEADS, n_blk, 128, 128).transpose(2, 3).reshape(-1, 128)
                        real_ksig_ch_l0.append(ch_mat.detach().float().cpu())
                kf_d = k_full.double()
                ks_d = k_sig_f32.double()
                vf_d = v_t.double()
                for s in quant_specs:
                    an = str(s["arm_name"])
                    k_hat, v_hat = roundtrip_kv_for_spec(k_full, k_sig_f32, k_bias_rope_f32, v_t, s, l_idx)
                    kh_d = k_hat.double()
                    vh_d = v_hat.double()

                    k_err_all = float((kf_d - kh_d).pow(2).sum().item())
                    k_err_body = float((kf_d[:, :, 4:, :] - kh_d[:, :, 4:, :]).pow(2).sum().item())
                    v_err_all = float((vf_d - vh_d).pow(2).sum().item())
                    v_err_body = float((vf_d[:, :, 4:, :] - vh_d[:, :, 4:, :]).pow(2).sum().item())

                    acc[an]["K_full"]["sig"][l_idx] += float(kf_d.pow(2).sum().item())
                    acc[an]["K_full"]["err"][l_idx] += k_err_all
                    acc[an]["K_full"]["body_sig"][l_idx] += float(kf_d[:, :, 4:, :].pow(2).sum().item())
                    acc[an]["K_full"]["body_err"][l_idx] += k_err_body

                    acc[an]["K_signal"]["sig"][l_idx] += float(ks_d.pow(2).sum().item())
                    acc[an]["K_signal"]["err"][l_idx] += k_err_all
                    acc[an]["K_signal"]["body_sig"][l_idx] += float(ks_d[:, :, 4:, :].pow(2).sum().item())
                    acc[an]["K_signal"]["body_err"][l_idx] += k_err_body

                    acc[an]["V"]["sig"][l_idx] += float(vf_d.pow(2).sum().item())
                    acc[an]["V"]["err"][l_idx] += v_err_all
                    acc[an]["V"]["body_sig"][l_idx] += float(vf_d[:, :, 4:, :].pow(2).sum().item())
                    acc[an]["V"]["body_err"][l_idx] += v_err_body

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
            tot_sqnr = 10.0 * math.log10(max(sum(ak["sig"]), 1e-30) / max(sum(ak["err"]), 1e-30))
            body_sqnr = 10.0 * math.log10(max(sum(ak["body_sig"]), 1e-30) / max(sum(ak["body_err"]), 1e-30))
            lsq = [10.0 * math.log10(max(ak["sig"][l], 1e-30) / max(ak["err"][l], 1e-30)) for l in range(n_layers)]
            arm_m[kind] = {
                "pooled_sqnr_db": _require_finite(tot_sqnr, f"{an}_{kind}_sqnr"),
                "body_pooled_sqnr_db": _require_finite(body_sqnr, f"{an}_{kind}_body"),
                "layer_mean_sqnr_db": _require_finite(sum(lsq) / float(n_layers), f"{an}_{kind}_mean"),
                "layer_min_sqnr_db": _require_finite(min(lsq), f"{an}_{kind}_min"),
                "layer_max_sqnr_db": _require_finite(max(lsq), f"{an}_{kind}_max"),
                "layer_sqnr_db": [_require_finite(v, f"{an}_{kind}_l{i}") for i, v in enumerate(lsq)],
            }
        real_kv_metrics[an] = arm_m

    seq_stress: dict[str, dict[str, Any]] = {}
    if run_seq_stress:
        _, _, h16_f64, _, _ = _build_base_hadamard_tensors_f64()
        gen = torch.Generator(device="cpu").manual_seed(int(stress_seed))
        n_vec = int(stress_n)

        # Probe 1: seq_spike_16 (10x single-token spike per 16-tok block)
        x_sp = 0.05 * torch.randn((n_vec, 128), generator=gen, dtype=torch.float64)
        for i in range(n_vec):
            for b in range(8):
                x_sp[i, b * 16 + ((i + b) % 16)] += 10.0

        # Probe 2: seq_walsh_16 (10x Walsh-16 mode per 16-tok block)
        x_w16 = 0.05 * torch.randn((n_vec, 128), generator=gen, dtype=torch.float64)
        for i in range(n_vec):
            for b in range(8):
                x_w16[i, b * 16 : (b + 1) * 16] += 10.0 * h16_f64[(i + b) % 16]

        # Probe 3: seq_mixed_spike_walsh (alternating spike & Walsh-16 blocks)
        x_mix = 0.05 * torch.randn((n_vec, 128), generator=gen, dtype=torch.float64)
        for i in range(n_vec):
            for b in range(8):
                if b % 2 == 0:
                    x_mix[i, b * 16 + ((i + b) % 16)] += 10.0
                else:
                    x_mix[i, b * 16 : (b + 1) * 16] += 10.0 * h16_f64[(i + b) % 16]

        # Probe 4: real_ksig_plus_token_spike (live Layer-0 K_sig channels + alpha*rms token spike)
        real_mat = torch.cat(real_ksig_ch_l0, dim=0)[:n_vec].double()
        ch_rms = real_mat.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        x_real_sp = real_mat.clone()
        for i in range(int(x_real_sp.shape[0])):
            x_real_sp[i, (i * 19 + 7) % 128] += float(real_spike_alpha) * ch_rms[i, 0]

        probes = (
            ("seq_spike_16", x_sp.to(device=dev, dtype=torch.float32)),
            ("seq_walsh_16", x_w16.to(device=dev, dtype=torch.float32)),
            ("seq_mixed_spike_walsh", x_mix.to(device=dev, dtype=torch.float32)),
            ("real_ksig_plus_token_spike", x_real_sp.to(device=dev, dtype=torch.float32)),
        )

        unrot_s = next((s for s in quant_specs if s["arm_name"] == "perch_unrot_k_had163_v_sink4"), None)
        had163_s = next((s for s in quant_specs if s["arm_name"] == "perch_had163_k_had163_v_sink4"), None)
        stress_candidates: list[tuple[str, Any | None, Any | None, Any, int]] = []
        if unrot_s is not None:
            stress_candidates.append(("perch_unrot", None, None, unrot_s["k_centroids"], int(unrot_s["opt_scale_iters"])))
        if sylv_h16_ref_spec is not None and had163_s is not None:
            stress_candidates.append(("perch_sylv_h16_ref", sylv_h16_ref_spec["k_fwd"][0], sylv_h16_ref_spec["k_inv"][0], had163_s["k_centroids"], int(had163_s["opt_scale_iters"])))
        if had163_s is not None:
            stress_candidates.append(("perch_had163", had163_s["k_fwd"][0], had163_s["k_inv"][0], had163_s["k_centroids"], int(had163_s["opt_scale_iters"])))

        with torch.inference_mode():
            for cname, r_fwd, r_inv, cent, opt_it in stress_candidates:
                p_res: dict[str, Any] = {}
                sqnr_list: list[float] = []
                for pname, x_p in probes:
                    # x_p: (N, 128_tok)
                    y_p = x_p if r_fwd is None else (x_p.reshape(-1, 8, 16) @ r_fwd.T).reshape(-1, 128)
                    rms = y_p.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
                    crest = float((y_p.abs().amax(dim=-1) / rms).double().mean().item())
                    pk, sc = _quant_pack_last_dim(y_p, cent, opt_scale_iters=opt_it)
                    yh = _unpack_last_dim(pk, sc, cent)
                    xh = yh if r_inv is None else (yh.reshape(-1, 8, 16) @ r_inv).reshape(-1, 128)
                    sig_v = float(x_p.double().pow(2).sum().item())
                    err_v = float((x_p.double() - xh.double()).pow(2).sum().item())
                    db = 10.0 * math.log10(max(sig_v, 1e-30) / max(err_v, 1e-30))
                    sqnr_list.append(db)
                    p_res[pname] = {
                        "sqnr_db": _require_finite(db, f"stress_{cname}_{pname}"),
                        "mean_crest": _require_finite(crest, f"stress_crest_{cname}_{pname}"),
                    }
                p_res["composite_mean_sqnr_db"] = _require_finite(sum(sqnr_list) / float(len(sqnr_list)), f"stress_comp_{cname}")
                seq_stress[cname] = p_res

    return {
        "real_kv_metrics": real_kv_metrics,
        "seq_stress": seq_stress,
        "tokens_processed": tokens_processed,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Verdict & Report Derivation (--check & --run-live-gpu Shared)
# ---------------------------------------------------------------------------

def derive_verdict_from_outcomes(
    prereg: dict[str, Any],
    prereg_sha: str,
    outcomes: dict[str, Any],
    outcomes_sha: str,
    tdir: Path,
) -> dict[str, Any]:
    """Deterministically re-derive Track S221 verdict, KG-1..KG-4 & exact stats in pure stdlib."""
    _require(outcomes.get("prereg_sha256") == prereg_sha, "outcomes.prereg_sha256 mismatch")
    _require(outcomes.get("track") == TRACK_NAME, "outcomes.track mismatch")

    qcfg = prereg["kv_quant_config"]
    alg = verify_exact_algebra_and_bpw(
        int(qcfg["d_seed_base"]),
        ref_len=int(qcfg["ref_context_len"]),
        decode_steps=int(qcfg["ref_decode_len"]) - int(qcfg["ref_context_len"]),
    )

    py_hyg = scan_python_ast_and_hygiene(Path(__file__).resolve())
    dir_hyg = scan_track_text_hygiene(tdir)
    hygiene = {**py_hyg, **dir_hyg}

    # Replay deterministic WT2_cal selection
    cal_candidates = list(prereg["arms"]["cal_candidates"])
    wt2_cal_sel = outcomes["wt2_cal_selection"]
    replayed_primary = select_primary_from_cal_ppls(wt2_cal_sel["candidate_results"], cal_candidates)
    _require(
        str(wt2_cal_sel["cal_selected_primary"]) == replayed_primary,
        f"WT2_cal primary mismatch: {wt2_cal_sel['cal_selected_primary']} != {replayed_primary}",
    )
    primary_arm = replayed_primary
    primary_cfg = ARM_CONFIG_TABLE[primary_arm]
    primary_sink = int(primary_cfg["sink_tokens"])
    primary_acct_prefix = "sink4" if primary_sink == 4 else "nosink"

    arms = outcomes["arms"]
    for req_arm in prereg["arms"]["all"]:
        _require(req_arm in arms, f"Missing required arm in outcomes: {req_arm}")

    sqnr_bf16 = outcomes["sqnr_and_stress_bf16"]["real_kv_metrics"]
    sqnr_slqw = outcomes["sqnr_and_stress_slqw"]["real_kv_metrics"]
    seq_stress = outcomes["sqnr_and_stress_bf16"]["seq_stress"]

    def _arm_summary(an: str) -> dict[str, Any]:
        a = arms[an]
        cfg_ref = ARM_CONFIG_TABLE[primary_arm] if an == "slqw_cal_selected_primary" else ARM_CONFIG_TABLE[an]
        ek_w, ev_w = exact_streaming_kv_bytes_per_head(
            int(qcfg["ref_context_len"]),
            mode=str(cfg_ref["mode"]),
            k_layout=str(cfg_ref["k_layout"]),
            sink_tokens=int(cfg_ref["sink_tokens"]),
            full_seq_pack_tail=True,
        )
        wt2_bpw = float(Fraction(16 * (ek_w + ev_w), int(qcfg["ref_context_len"]) * 512))
        sq_src = sqnr_slqw if an.startswith("slqw_") else sqnr_bf16
        sq = sq_src.get(an)
        return {
            "arm_name": an,
            "mode": str(cfg_ref["mode"]),
            "k_layout": str(cfg_ref["k_layout"]),
            "k_rot": str(cfg_ref["k_rot"]),
            "sink_tokens": int(cfg_ref["sink_tokens"]),
            "k_bias_sep": bool(cfg_ref["k_bias_sep"]),
            "wt2_l2048_bpw": wt2_bpw,
            "live_prefill_l2048_bpw": _require_finite(a["live_l2048_prefill_bpw"], f"{an}_pre_bpw"),
            "live_prefill_l2048_compression": _require_finite(a["live_l2048_prefill_compression"], f"{an}_pre_comp"),
            "live_final_l2048_bpw": _require_finite(a["live_l2048_final_bpw"], f"{an}_fin_bpw"),
            "live_final_l2048_compression": _require_finite(a["live_l2048_final_compression"], f"{an}_fin_comp"),
            "wt2_ppl": _require_finite(a["wt2_ppl"], f"{an}_wt2_ppl"),
            "wt2_mean_nll": _require_finite(a["wt2_mean_nll"], f"{an}_wt2_nll"),
            "passkey_acc": _require_finite(a["passkey_acc"], f"{an}_pk_acc"),
            "passkey_correct": int(a["passkey_correct"]),
            "passkey_total": int(a["passkey_total"]),
            "passkey_by_ctx_len": dict(a["passkey_by_ctx_len"]),
            "passkey_by_depth": dict(a["passkey_by_depth"]),
            "arc_acc_norm": _require_finite(a["arc_acc_norm"], f"{an}_arc_acc"),
            "arc_correct_count": int(a["arc_correct_count"]),
            "arc_total": int(a["arc_total"]),
            "arc_L_ans": _require_finite(a["arc_L_ans"], f"{an}_arc_l"),
            "k_full_sqnr_db": None if sq is None else _require_finite(sq["K_full"]["pooled_sqnr_db"], f"{an}_kf"),
            "k_sig_sqnr_db": None if sq is None else _require_finite(sq["K_signal"]["pooled_sqnr_db"], f"{an}_ks"),
            "k_sig_layer_mean_sqnr_db": None if sq is None else _require_finite(sq["K_signal"]["layer_mean_sqnr_db"], f"{an}_ksm"),
            "k_sig_l0_sqnr_db": None if sq is None else _require_finite(sq["K_signal"]["layer_sqnr_db"][0], f"{an}_kl0"),
            "v_sqnr_db": None if sq is None else _require_finite(sq["V"]["pooled_sqnr_db"], f"{an}_v"),
            "quant_calls": int(a["quant_calls"]),
        }

    arm_summaries = {an: _arm_summary(an) for an in prereg["arms"]["all"]}

    # Paired statistics (10,000-perm sign-flip on WT2 seq NLLs & exact McNemar on Passkey hits)
    kg1_cfg = prereg["kill_gates"]["KG-1"]
    kg2_cfg = prereg["kill_gates"]["KG-2"]
    kg3_cfg = prereg["kill_gates"]["KG-3"]
    kg4_cfg = prereg["kill_gates"]["KG-4"]
    imm = prereg["immutable_anchors"]
    n_perm = int(kg1_cfg["n_perm"])
    p_seed = int(kg1_cfg["perm_seed_base"])

    p_arm = arms[primary_arm]
    s220_arm = arms["s220_pertok_had163_kbias"]
    r5a_arm = arms["r5_no_kbias_perch_had163"]
    r5b_arm = arms["r5_wrong_inv_decoy"]
    bf16_arm = arms["bf16_kv"]
    slqw_bf16 = arms["slqw_bf16_kv"]
    slqw_s220 = arms["slqw_s220_pertok_anchor"]
    slqw_prim = arms["slqw_cal_selected_primary"]

    # Note: lower WT2 NLL is better, so pass (baseline_nlls, primary_nlls) to test mean(baseline - primary) > 0
    stat_wt2_vs_s220 = paired_sign_flip_p(s220_arm["wt2_seq_nlls"], p_arm["wt2_seq_nlls"], seed=p_seed + 1, n_perm=n_perm)
    stat_wt2_vs_r5a = paired_sign_flip_p(r5a_arm["wt2_seq_nlls"], p_arm["wt2_seq_nlls"], seed=p_seed + 2, n_perm=n_perm)
    stat_wt2_vs_r5b = paired_sign_flip_p(r5b_arm["wt2_seq_nlls"], p_arm["wt2_seq_nlls"], seed=p_seed + 3, n_perm=n_perm)
    stat_wt2_slqw_vs_s220 = paired_sign_flip_p(slqw_s220["wt2_seq_nlls"], slqw_prim["wt2_seq_nlls"], seed=p_seed + 4, n_perm=n_perm)

    stat_pk_vs_r5a = exact_mcnemar_one_sided_gt(p_arm["passkey_hits"], r5a_arm["passkey_hits"])
    stat_pk_vs_r5b = exact_mcnemar_one_sided_gt(p_arm["passkey_hits"], r5b_arm["passkey_hits"])
    stat_pk_vs_s220 = exact_mcnemar_one_sided_gt(p_arm["passkey_hits"], s220_arm["passkey_hits"])
    stat_arc_vs_s220 = exact_mcnemar_one_sided_gt(p_arm["arc_acc_norm_vec"], s220_arm["arc_acc_norm_vec"])

    # Had163-seq vs Unrot-perch paired stats at same sink
    had_s4 = arms["perch_had163_k_had163_v_sink4"]
    unr_s4 = arms["perch_unrot_k_had163_v_sink4"]
    had_s0 = arms["perch_had163_k_had163_v_nosink"]
    unr_s0 = arms["perch_unrot_k_had163_v_nosink"]
    stat_wt2_had_vs_unr_s4 = paired_sign_flip_p(unr_s4["wt2_seq_nlls"], had_s4["wt2_seq_nlls"], seed=p_seed + 5, n_perm=n_perm)
    stat_wt2_had_vs_unr_s0 = paired_sign_flip_p(unr_s0["wt2_seq_nlls"], had_s0["wt2_seq_nlls"], seed=p_seed + 6, n_perm=n_perm)

    # Gap cut vs S220's 14.242 - 10.303 = 3.939
    s220_ref_gap = float(imm["s220_had163_sink4_wt2_ppl"]) - float(imm["s220_bf16_ref_wt2_ppl"])
    prim_gap = float(p_arm["wt2_ppl"]) - float(bf16_arm["wt2_ppl"])
    gap_cut_frac = (s220_ref_gap - prim_gap) / max(s220_ref_gap, 1e-9)

    p_sum = arm_summaries[primary_arm]
    p_bpw_ok = (
        p_sum["wt2_l2048_bpw"] <= float(kg1_cfg["max_bpw_l2048"])
        and p_sum["live_prefill_l2048_bpw"] <= float(kg1_cfg["max_bpw_l2048"])
        and p_sum["live_final_l2048_bpw"] <= float(kg1_cfg["max_bpw_l2048"])
        and p_sum["live_prefill_l2048_compression"] >= float(kg1_cfg["min_compression_l2048"])
    )
    kg1_checks = {
        "bpw_and_compression_ok": p_bpw_ok,
        "primary_wt2_ppl_ok": float(p_arm["wt2_ppl"]) <= float(kg1_cfg["max_primary_wt2_ppl"]),
        "gap_cut_ge_50pct": gap_cut_frac >= float(kg1_cfg["min_gap_cut_vs_s220_frac"]),
        "primary_passkey_ok": float(p_arm["passkey_acc"]) >= float(kg1_cfg["min_primary_passkey_acc"]),
        "primary_arc_ok": float(p_arm["arc_acc_norm"]) >= float(kg1_cfg["min_primary_arc_acc_norm"]),
        "beats_s220_wt2_p": float(stat_wt2_vs_s220["p_one_sided"]) < float(kg1_cfg["p_threshold"]),
        "beats_r5a_no_kbias_wt2": float(stat_wt2_vs_r5a["p_one_sided"]) < float(kg1_cfg["p_threshold"]) and float(r5a_arm["wt2_ppl"]) > float(kg1_cfg["min_r5_wt2_ppl"]),
        "beats_r5a_no_kbias_pk": float(stat_pk_vs_r5a["p_one_sided"]) < float(kg1_cfg["p_threshold"]) and float(r5a_arm["passkey_acc"]) <= float(kg1_cfg["max_r5_passkey_acc"]),
        "beats_r5b_decoy_wt2": float(stat_wt2_vs_r5b["p_one_sided"]) < float(kg1_cfg["p_threshold"]) and float(r5b_arm["wt2_ppl"]) > float(kg1_cfg["min_r5_wt2_ppl"]),
        "beats_r5b_decoy_pk": float(stat_pk_vs_r5b["p_one_sided"]) < float(kg1_cfg["p_threshold"]) and float(r5b_arm["passkey_acc"]) <= float(kg1_cfg["max_r5_passkey_acc"]),
    }
    kg1_pass = all(kg1_checks.values())

    rt = outcomes["runtime_stats"]
    kg2_checks = {
        "slqw_bf16_pk_anchor": float(slqw_bf16["passkey_acc"]) >= float(kg2_cfg["min_slqw_bf16_passkey_anchor"]),
        "slqw_wt2_ppl_ok": float(slqw_prim["wt2_ppl"]) <= float(kg2_cfg["max_slqw_wt2_ppl"]),
        "slqw_passkey_ok": float(slqw_prim["passkey_acc"]) >= float(kg2_cfg["min_slqw_passkey_acc"]),
        "slqw_arc_ok": float(slqw_prim["arc_acc_norm"]) >= float(kg2_cfg["min_slqw_arc_acc_norm"]),
        "slqw_beats_s220_wt2_p": float(stat_wt2_slqw_vs_s220["p_one_sided"]) < float(kg2_cfg["p_threshold"]),
        "slqw_vram_lt_4gib": float(rt["phase2_slqw_peak_vram_gib"]) < float(kg2_cfg["max_slqw_vram_gib"]),
    }
    kg2_pass = all(kg2_checks.values())

    prim_sq = sqnr_bf16[primary_arm]["K_signal"]
    sp_gain_vs_unr = float(seq_stress["perch_had163"]["seq_spike_16"]["sqnr_db"]) - float(seq_stress["perch_unrot"]["seq_spike_16"]["sqnr_db"])
    w16_gain_vs_sylv = float(seq_stress["perch_had163"]["seq_walsh_16"]["sqnr_db"]) - float(seq_stress["perch_sylv_h16_ref"]["seq_walsh_16"]["sqnr_db"])
    comp_gain_vs_unr = float(seq_stress["perch_had163"]["composite_mean_sqnr_db"]) - float(seq_stress["perch_unrot"]["composite_mean_sqnr_db"])
    comp_gain_vs_sylv = float(seq_stress["perch_had163"]["composite_mean_sqnr_db"]) - float(seq_stress["perch_sylv_h16_ref"]["composite_mean_sqnr_db"])
    kg3_checks = {
        "primary_ksig_pooled_ge_10db": float(prim_sq["pooled_sqnr_db"]) >= float(kg3_cfg["min_primary_ksig_sqnr_db"]),
        "primary_ksig_layer_mean_ge_10db": float(prim_sq["layer_mean_sqnr_db"]) >= float(kg3_cfg["min_primary_ksig_sqnr_db"]),
        "had163_spike_gain_vs_unrot": sp_gain_vs_unr >= float(kg3_cfg["min_spike_gain_vs_unrot_db"]),
        "had163_walsh_gain_vs_sylv_h16": w16_gain_vs_sylv >= float(kg3_cfg["min_walsh_gain_vs_sylv_h16_db"]),
        "had163_composite_beats_both": min(comp_gain_vs_unr, comp_gain_vs_sylv) >= float(kg3_cfg["min_composite_stress_gain_db"]),
    }
    kg3_pass = all(kg3_checks.values())

    nvml = outcomes["nvml_telemetry"]
    nvml_ok = (
        nvml.get("provenance_tag") == str(imm["energy_power_status"])
        and nvml.get("disclaimer") == NVML_DISCLAIMER
        and int(nvml.get("nvml_samples", 0)) >= int(imm["nvml_min_samples"])
        and float(nvml.get("nvml_hz", 0.0)) >= float(imm["nvml_min_hz"])
        and _require_finite(nvml["nvml_avg_power_w"], "nvml_w") > 0.0
        and _require_finite(nvml["energy_j_per_tok"], "nvml_jpt") > 0.0
        and _require_finite(nvml["energy_tok_per_j"], "nvml_tpj") > 0.0
        and _require_finite(nvml["energy_wh_run"], "nvml_wh") > 0.0
    )
    kg4_checks = {
        "overall_vram_lt_6_5gib": float(rt["overall_peak_vram_gib"]) < float(kg4_cfg["max_vram_gib"]),
        "zero_backprop_bytes": int(rt["backprop_bytes"]) == 0,
        "nvml_live_ok": nvml_ok,
        "zero_alloc_after_phase1": int(rt["cuda_alloc_after_phase1_bytes"]) == 0,
        "zero_alloc_after_final": int(rt["cuda_alloc_after_bytes"]) == 0,
        "hygiene_all_clean": all(bool(v) if isinstance(v, bool) else int(v) == 0 for v in hygiene.values()),
    }
    kg4_pass = all(kg4_checks.values())

    if kg1_pass and kg2_pass and kg3_pass and kg4_pass:
        decision = "PROMOTE_TO_STAGE2"
        overall_pass = True
    elif kg4_pass and (float(p_arm["wt2_ppl"]) < float(s220_arm["wt2_ppl"]) - 1.0) and (float(p_arm["passkey_acc"]) >= 0.85):
        decision = "PARTIAL_UNLOCK"
        overall_pass = False
    else:
        decision = "FALSIFIED"
        overall_pass = False

    return {
        "schema": "aletheia.verdict.w26.s221_kv2bit_perch_had16.v1",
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
        "cal_selected_primary": primary_arm,
        "cal_selected_primary_acct_key": primary_acct_prefix,
        "wt2_cal_selection": wt2_cal_sel,
        "kill_gates": {
            "KG-1": {
                "pass": kg1_pass,
                "checks": kg1_checks,
                "gap_cut_vs_s220_frac": gap_cut_frac,
                "primary_wt2_ppl": float(p_arm["wt2_ppl"]),
                "s220_anchor_wt2_ppl": float(s220_arm["wt2_ppl"]),
                "r5a_no_kbias_wt2_ppl": float(r5a_arm["wt2_ppl"]),
                "r5b_decoy_wt2_ppl": float(r5b_arm["wt2_ppl"]),
                "wt2_vs_s220_perm": stat_wt2_vs_s220,
                "wt2_vs_r5a_perm": stat_wt2_vs_r5a,
                "wt2_vs_r5b_perm": stat_wt2_vs_r5b,
                "pk_vs_r5a_mcnemar": stat_pk_vs_r5a,
                "pk_vs_r5b_mcnemar": stat_pk_vs_r5b,
                "pk_vs_s220_mcnemar": stat_pk_vs_s220,
                "arc_vs_s220_mcnemar": stat_arc_vs_s220,
            },
            "KG-2": {
                "pass": kg2_pass,
                "checks": kg2_checks,
                "slqw_primary_wt2_ppl": float(slqw_prim["wt2_ppl"]),
                "slqw_s220_anchor_wt2_ppl": float(slqw_s220["wt2_ppl"]),
                "slqw_wt2_vs_s220_perm": stat_wt2_slqw_vs_s220,
                "phase2_slqw_peak_vram_gib": float(rt["phase2_slqw_peak_vram_gib"]),
            },
            "KG-3": {
                "pass": kg3_pass,
                "checks": kg3_checks,
                "primary_ksig_pooled_sqnr_db": float(prim_sq["pooled_sqnr_db"]),
                "primary_ksig_layer_mean_sqnr_db": float(prim_sq["layer_mean_sqnr_db"]),
                "spike_gain_vs_unrot_db": sp_gain_vs_unr,
                "walsh_gain_vs_sylv_h16_db": w16_gain_vs_sylv,
                "composite_gain_vs_unrot_db": comp_gain_vs_unr,
                "composite_gain_vs_sylv_h16_db": comp_gain_vs_sylv,
                "had163_vs_unrot_wt2_sink4_perm": stat_wt2_had_vs_unr_s4,
                "had163_vs_unrot_wt2_nosink_perm": stat_wt2_had_vs_unr_s0,
            },
            "KG-4": {"pass": kg4_pass, "checks": kg4_checks},
        },
        "arm_summaries": arm_summaries,
        "sqnr_layers_bf16": sqnr_bf16,
        "sqnr_layers_slqw": sqnr_slqw,
        "seq_stress_bf16": seq_stress,
        "calibration_centroids_bf16": outcomes["calibration_centroids_bf16"],
        "calibration_centroids_slqw": outcomes["calibration_centroids_slqw"],
        "exact_algebra": alg,
        "runtime_stats": rt,
        "nvml_telemetry": nvml,
        "hygiene": hygiene,
        "gate_verification_scope": {
            "offline_check_verifies": [
                "PREREGISTRATION.md SHA-256 & strict JSON",
                "Exact Q & FP64 Linear-RoPE identity",
                "Exact 4*R_16 in {-2,-1,0,1,2} integer orthogonality, max_walsh_crest=1.0, max_spike_crest=2.0",
                "Exact 128D Had.16.3 * D * H_16 integer orthogonality",
                "Exact Fraction bpw & byte-packing accounting for sink=0 and sink=4 at L=2048 & L=2060",
                "Deterministic WT2_cal primary selection replay",
                "paired_outcomes.json SHA-256, exact McNemar + 10,000-perm KG-1..KG-4 re-derivation",
                "STAGE1_VERDICT.json & STAGE1_REPORT.md exact parity & AST/text hygiene",
            ],
            "immutable_live_gpu_measurements": [
                "WT2_cal Lloyd-Max centroids & WT2_cal candidate PPLs",
                "L0..L27 real K_full/K_sig/V SQNR & sequence-axis spike/Walsh stress SQNR",
                "Held-out WT2 L=2048 NLL, live PackedKVCache Passkey N=40, exact-length ARC N=300",
                "Peak VRAM, 0 B teardown, and live post-__exit__ NVML telemetry",
            ],
        },
    }


def render_stage1_report(verdict: dict[str, Any]) -> str:
    """Deterministically render STAGE1_REPORT.md in pure stdlib."""
    prim = str(verdict["cal_selected_primary"])
    kg1 = verdict["kill_gates"]["KG-1"]
    kg2 = verdict["kill_gates"]["KG-2"]
    kg3 = verdict["kill_gates"]["KG-3"]
    kg4 = verdict["kill_gates"]["KG-4"]
    rt = verdict["runtime_stats"]
    nvml = verdict["nvml_telemetry"]
    acct = verdict["exact_algebra"]["kv_accounting"]
    pkey = str(verdict["cal_selected_primary_acct_key"])

    lines: list[str] = [
        f"# Track S221 Stage-1 Report (`EXP-Q105d` / `S220` `SOP-22` Forward-Unlock): `0-bpw` Linear-RoPE `k_bias`-Sep + Per-Channel / `Had.16.3`-Seq `2-bit` `K` + `Had.16.3` `2-bit` `V`",
        "",
        f"- **Models:** `{verdict['model']}` (BF16) & `SiliQwen 2.0` (`{verdict['siliqwen2_slqw_filename']}`, `4.7304 bpw`, SHA-256 `{verdict['siliqwen2_slqw_sha256'][:16]}...`)",
        f"- **PREREGISTRATION.md SHA-256:** `{verdict['prereg_sha256']}` | **Paired Outcomes SHA-256:** `{verdict['paired_outcomes_sha256']}`",
        f"- **Decision:** `{verdict['decision']}` (`overall_pass={verdict['overall_pass']}`) | **WT2_cal-Selected Primary:** `{prim}`",
        f"- **Kill Gates:** `KG-1={kg1['pass']}`, `KG-2={kg2['pass']}`, `KG-3={kg3['pass']}`, `KG-4={kg4['pass']}`",
        (
            f"- **Exact Primary Bitwidth Accounting (`{pkey}`):** "
            f"`WT2 L=2048` `{acct[f'{pkey}_wt2_l2048']['bpw']:.4f} bpw` (`{acct[f'{pkey}_wt2_l2048']['compression']:.4f}x`) | "
            f"`Live Passkey L=2048 prefill` `{acct[f'{pkey}_live_prefill_l2048']['bpw']:.4f} bpw` (`{acct[f'{pkey}_live_prefill_l2048']['compression']:.4f}x`) | "
            f"`Live Passkey L=2060 final` `{acct[f'{pkey}_live_final_l2060']['bpw']:.4f} bpw` (`{acct[f'{pkey}_live_final_l2060']['compression']:.4f}x`)"
        ),
        "",
        "## 1. Locked `WT2_cal` Primary Selection (`8 x 1024`, Zero Eval Peeking)",
        "",
        "| Candidate Arm | `K` Rotation | `sink` | `WT2_cal PPL` | `WT2_cal NLL` | Selected |",
        "|---|---|---:|---:|---:|:---:|",
    ]
    cal_res = verdict["wt2_cal_selection"]["candidate_results"]
    for cname in sorted(cal_res.keys()):
        cr = cal_res[cname]
        ac = ARM_CONFIG_TABLE[cname]
        sel = "**YES**" if cname == prim else "no"
        lines.append(f"| `{cname}` | `{ac['k_rot']}` | `{ac['sink_tokens']}` | `{cr['wt2_cal_ppl']:.4f}` | `{cr['wt2_cal_mean_nll']:.5f}` | {sel} |")

    lines.extend([
        "",
        "## 2. Held-Out Benchmark Summary (`WT2 L=2048`, `Passkey N=40`, Exact-Len `ARC N=300`, `L0..L27 SQNR`)",
        "",
        "| Arm | `WT2 / Live bpw` | `WT2 PPL` | `Passkey (N=40)` | `L1024 / L2048` | `ARC acc_norm` | `ARC L_ans` | `K_sig / L0 (dB)` | `V (dB)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for an in (
        "bf16_kv",
        "s220_pertok_had163_kbias",
        "perch_unrot_k_had163_v_nosink",
        "perch_unrot_k_had163_v_sink4",
        "perch_had163_k_had163_v_nosink",
        "perch_had163_k_had163_v_sink4",
        "r5_no_kbias_perch_had163",
        "r5_wrong_inv_decoy",
        "slqw_bf16_kv",
        "slqw_s220_pertok_anchor",
        "slqw_cal_selected_primary",
    ):
        s = verdict["arm_summaries"][an]
        lbl = f"**{an}**" if an in (prim, "slqw_cal_selected_primary") else an
        l1024 = s["passkey_by_ctx_len"].get("1024", 0.0) * 100.0
        l2048 = s["passkey_by_ctx_len"].get("2048", 0.0) * 100.0
        ks_str = "--" if s["k_sig_sqnr_db"] is None else f"{s['k_sig_sqnr_db']:.2f} / {s['k_sig_l0_sqnr_db']:.2f}"
        v_str = "--" if s["v_sqnr_db"] is None else f"{s['v_sqnr_db']:.2f}"
        lines.append(
            f"| `{lbl}` | `{s['wt2_l2048_bpw']:.4f} / {s['live_prefill_l2048_bpw']:.4f}` | `{s['wt2_ppl']:.3f}` | "
            f"`{s['passkey_acc']*100:.1f}% ({s['passkey_correct']}/{s['passkey_total']})` | `{l1024:.0f}% / {l2048:.0f}%` | "
            f"`{s['arc_acc_norm']:.4f}` | `{s['arc_L_ans']:.4f}` | `{ks_str}` | `{v_str}` |"
        )

    lines.extend([
        "",
        "## 3. Per-Layer `L0..L27` Key & Value SQNR Spotlight (BF16 `Qwen2.5-1.5B` & `SiliQwen 2.0`, `WT2_eval`)",
        "",
        "| Arm | `L0 K_sig` | `L1 K_sig` | `L7 K_sig` | `L15 K_sig` | `L27 K_sig` | `K_sig Min / Mean / Max` | `V Min / Mean / Max` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for an, sq_src in (
        ("s220_pertok_had163_kbias", verdict["sqnr_layers_bf16"]),
        ("perch_unrot_k_had163_v_nosink", verdict["sqnr_layers_bf16"]),
        ("perch_unrot_k_had163_v_sink4", verdict["sqnr_layers_bf16"]),
        ("perch_had163_k_had163_v_nosink", verdict["sqnr_layers_bf16"]),
        ("perch_had163_k_had163_v_sink4", verdict["sqnr_layers_bf16"]),
        ("r5_no_kbias_perch_had163", verdict["sqnr_layers_bf16"]),
        ("r5_wrong_inv_decoy", verdict["sqnr_layers_bf16"]),
        ("slqw_s220_pertok_anchor", verdict["sqnr_layers_slqw"]),
        ("slqw_cal_selected_primary", verdict["sqnr_layers_slqw"]),
    ):
        ks = sq_src[an]["K_signal"]
        vs = sq_src[an]["V"]
        ls = ks["layer_sqnr_db"]
        lines.append(
            f"| `{an}` | `{ls[0]:.2f}` | `{ls[1]:.2f}` | `{ls[7]:.2f}` | `{ls[15]:.2f}` | `{ls[27]:.2f}` | "
            f"`{ks['layer_min_sqnr_db']:.2f} / {ks['layer_mean_sqnr_db']:.2f} / {ks['layer_max_sqnr_db']:.2f}` | "
            f"`{vs['layer_min_sqnr_db']:.2f} / {vs['layer_mean_sqnr_db']:.2f} / {vs['layer_max_sqnr_db']:.2f}` |"
        )

    lines.extend([
        "",
        "## 4. Adversarial Sequence-Axis Spike & Walsh-16 Stress Probe (`g=128` Per-Channel `K`, `16`-Tok Blocks)",
        "",
        "| Operator | `seq_spike_16 (dB)` | `seq_walsh_16 (dB)` | `seq_mixed (dB)` | `real_ksig+spike (dB)` | `Composite Mean (dB)` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    st = verdict["seq_stress_bf16"]
    for cname in ("perch_unrot", "perch_sylv_h16_ref", "perch_had163"):
        c = st[cname]
        lines.append(
            f"| `{cname}` | `{c['seq_spike_16']['sqnr_db']:.2f}` (crest `{c['seq_spike_16']['mean_crest']:.2f}`) | "
            f"`{c['seq_walsh_16']['sqnr_db']:.2f}` (crest `{c['seq_walsh_16']['mean_crest']:.2f}`) | "
            f"`{c['seq_mixed_spike_walsh']['sqnr_db']:.2f}` (crest `{c['seq_mixed_spike_walsh']['mean_crest']:.2f}`) | "
            f"`{c['real_ksig_plus_token_spike']['sqnr_db']:.2f}` (crest `{c['real_ksig_plus_token_spike']['mean_crest']:.2f}`) | "
            f"`{c['composite_mean_sqnr_db']:.2f}` |"
        )

    lines.extend([
        "",
        "## 5. Kill-Gate Verification (`KG-1..KG-4`)",
        "",
        f"- **`KG-1` (`{kg1['pass']}`, Cuts S220 Residual PPL Gap by >= 50% at <= 2.25 bpw):**",
        f"  - `{prim}`: `WT2 PPL={kg1['primary_wt2_ppl']:.3f}` (threshold `<= 12.20`, gap cut **`{kg1['gap_cut_vs_s220_frac']*100:.1f}%`** vs S220's `14.242 - 10.303 = 3.939`), Passkey **`{verdict['arm_summaries'][prim]['passkey_acc']*100:.1f}%`** (`>= 95%`), ARC **`{verdict['arm_summaries'][prim]['arc_acc_norm']*100:.2f}%`** (`>= 41.0%`).",
        f"  - vs `s220_pertok_had163_kbias` (`WT2={kg1['s220_anchor_wt2_ppl']:.3f}`): WT2 perm `p={kg1['wt2_vs_s220_perm']['p_one_sided']:.5f}`; vs `r5_no_kbias` (`WT2={kg1['r5a_no_kbias_wt2_ppl']:.2f}`): `p={kg1['wt2_vs_r5a_perm']['p_one_sided']:.5f}`, PK McNemar `p={kg1['pk_vs_r5a_mcnemar']['p_one_sided']:.2e}`; vs `r5_decoy` (`WT2={kg1['r5b_decoy_wt2_ppl']:.2f}`): `p={kg1['wt2_vs_r5b_perm']['p_one_sided']:.5f}`, PK McNemar `p={kg1['pk_vs_r5b_mcnemar']['p_one_sided']:.2e}`.",
        f"- **`KG-2` (`{kg2['pass']}`, `SiliQwen 2.0` Full Weight + `<= 2.25 bpw` KV Composition in `< 4.0 GiB`):**",
        f"  - `slqw_cal_selected_primary`: `WT2 PPL={kg2['slqw_primary_wt2_ppl']:.3f}` (threshold `<= 12.80`, vs S220 anchor `{kg2['slqw_s220_anchor_wt2_ppl']:.3f}`, perm `p={kg2['slqw_wt2_vs_s220_perm']['p_one_sided']:.5f}`), Passkey **`{verdict['arm_summaries']['slqw_cal_selected_primary']['passkey_acc']*100:.1f}%`** (`>= 95%`), ARC **`{verdict['arm_summaries']['slqw_cal_selected_primary']['arc_acc_norm']*100:.2f}%`** (`>= 40.5%`), Phase-2 peak VRAM **`{kg2['phase2_slqw_peak_vram_gib']:.3f} GiB`** (`< 4.0 GiB`).",
        f"- **`KG-3` (`{kg3['pass']}`, Real `K_sig` SQNR >= 10.0 dB & Sequence-Axis Spike/Walsh Advantage):**",
        f"  - `{prim}` `K_sig` SQNR: pooled **`{kg3['primary_ksig_pooled_sqnr_db']:.2f} dB`**, layer mean **`{kg3['primary_ksig_layer_mean_sqnr_db']:.2f} dB`** (threshold `>= 10.0 dB`).",
        f"  - `perch_had163` (`R_16 = Had.16.3 * D_16^bent * H_16`) stress gains: `+{kg3['spike_gain_vs_unrot_db']:.2f} dB` vs `perch_unrot` on `seq_spike_16`, `+{kg3['walsh_gain_vs_sylv_h16_db']:.2f} dB` vs `perch_sylv_h16_ref` on `seq_walsh_16`, composite `+{kg3['composite_gain_vs_unrot_db']:.2f} dB` vs unrot & `+{kg3['composite_gain_vs_sylv_h16_db']:.2f} dB` vs `H_16`.",
        f"  - Honest Real-KV comparison (`had163_seq` vs `unrot_perch`): sink4 WT2 `{verdict['arm_summaries']['perch_had163_k_had163_v_sink4']['wt2_ppl']:.3f}` vs `{verdict['arm_summaries']['perch_unrot_k_had163_v_sink4']['wt2_ppl']:.3f}` (`p={kg3['had163_vs_unrot_wt2_sink4_perm']['p_one_sided']:.5f}`); nosink WT2 `{verdict['arm_summaries']['perch_had163_k_had163_v_nosink']['wt2_ppl']:.3f}` vs `{verdict['arm_summaries']['perch_unrot_k_had163_v_nosink']['wt2_ppl']:.3f}` (`p={kg3['had163_vs_unrot_wt2_nosink_perm']['p_one_sided']:.5f}`).",
        f"- **`KG-4` (`{kg4['pass']}`, VRAM / Live NVML / Clean Teardown / Hygiene):**",
        f"  - Overall peak VRAM: **`{rt['overall_peak_vram_gib']:.3f} GiB`** (`Phase 1 BF16: {rt['phase1_bf16_peak_vram_gib']:.3f} GiB`, `Phase 2 SiliQwen: {rt['phase2_slqw_peak_vram_gib']:.3f} GiB`, `backprop_bytes=0 B`, `alloc_after_p1=0 B`, `alloc_after=0 B`).",
        f"  - Live NVML (`{nvml['provenance_tag']}`): **`{nvml['nvml_avg_power_w']:.2f} W`**, **`{nvml['energy_j_per_tok']:.5f} J/tok`**, **`{nvml['energy_tok_per_j']:.2f} tok/J`**, **`{nvml['energy_wh_run']:.6f} Wh`**, `peak={nvml['gpu_temp_c']:.1f} C` (`{nvml['nvml_samples']}` samples @ `{nvml['nvml_hz']:.1f} Hz`, `{nvml['tokens_processed']}` tokens) -- {nvml['disclaimer']}",
        "",
        "## 6. Passkey Depth Breakdown (`10% / 30% / 50% / 70% / 90%`) & Verification Scope",
        "",
        "| Arm | `10%` | `30%` | `50%` | `70%` | `90%` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for an in verdict["arm_summaries"]:
        d = verdict["arm_summaries"][an]["passkey_by_depth"]
        lines.append(
            f"| `{an}` | `{d.get('10', 0.0)*100:.0f}%` | `{d.get('30', 0.0)*100:.0f}%` | "
            f"`{d.get('50', 0.0)*100:.0f}%` | `{d.get('70', 0.0)*100:.0f}%` | `{d.get('90', 0.0)*100:.0f}%` |"
        )
    lines.extend([
        "",
        "- **Verification Scope:** `--check` verifies `PREREGISTRATION.md` SHA-256, exact pure-Q & FP64 Linear-RoPE, exact `4*R_16 in {-2,-1,0,1,2}` integer orthogonality + `max_walsh_crest=1.0` + `max_spike_crest=2.0`, exact `128D` integer orthogonality, exact `bpw` / live streaming byte accounting, `WT2_cal` primary selection replay, `paired_outcomes.json` SHA-256, exact McNemar + `10,000`-perm `KG-1..KG-4` re-derivation, `STAGE1_REPORT.md` exact byte parity, and AST/text hygiene offline in pure stdlib; live GPU scores, `L0..L27` SQNR, sequence-axis stress, VRAM, teardown, and NVML telemetry are immutable live-GPU measurements.",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-Tests (--cpu-selftest & --torch-selftest)
# ---------------------------------------------------------------------------

def run_cpu_selftest() -> int:
    tdir = _track_dir()
    prereg, prereg_sha = load_prereg_from_markdown(tdir / PREREG_FILENAME)
    scan_python_ast_and_hygiene(Path(__file__).resolve())
    scan_track_text_hygiene(tdir)
    qcfg = prereg["kv_quant_config"]
    alg = verify_exact_algebra_and_bpw(
        int(qcfg["d_seed_base"]),
        ref_len=int(qcfg["ref_context_len"]),
        decode_steps=int(qcfg["ref_decode_len"]) - int(qcfg["ref_context_len"]),
    )
    mc = exact_mcnemar_one_sided_gt([1] * 39 + [0], [0] * 40)
    _require(mc["p_one_sided"] < 1e-10, f"McNemar sanity failed: {mc}")
    pm = paired_sign_flip_p([3.0] * 16, [2.0] * 16, seed=221901, n_perm=1000)
    _require(pm["p_one_sided"] < 0.01, f"Perm sanity failed: {pm}")
    sel = select_primary_from_cal_ppls(
        {
            "perch_unrot_k_had163_v_nosink": {"wt2_cal_ppl": 12.1, "wt2_cal_mean_nll": 2.49},
            "perch_unrot_k_had163_v_sink4": {"wt2_cal_ppl": 11.4, "wt2_cal_mean_nll": 2.43},
            "perch_had163_k_had163_v_nosink": {"wt2_cal_ppl": 12.0, "wt2_cal_mean_nll": 2.48},
            "perch_had163_k_had163_v_sink4": {"wt2_cal_ppl": 11.4, "wt2_cal_mean_nll": 2.43},
        },
        prereg["arms"]["cal_candidates"],
    )
    _require(sel == "perch_had163_k_had163_v_sink4", f"Tie-break check failed: {sel}")
    print(
        f"[S221] CPU selftest PASS | prereg={prereg_sha[:12]} | R16_vals={alg['r16_dyadic_4x_abs_values']} "
        f"| nosink={alg['kv_accounting']['nosink_wt2_l2048']['bpw']:.4f} "
        f"| sink4_wt2={alg['kv_accounting']['sink4_wt2_l2048']['bpw']:.4f} "
        f"| sink4_live={alg['kv_accounting']['sink4_live_prefill_l2048']['bpw']:.4f} bpw",
        flush=True,
    )
    return 0


def run_torch_selftest() -> int:
    import torch

    tdir = _track_dir()
    prereg, _ = load_prereg_from_markdown(tdir / PREREG_FILENAME)
    qcfg = prereg["kv_quant_config"]
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(221042)

    def _run_synth_checks() -> None:
        with torch.inference_mode():
            specs = {
                an: build_arm_kv_spec(
                    an, num_layers=2, dev=dev, d_seed_base=int(qcfg["d_seed_base"]),
                    r5_seed=int(qcfg["r5_seed"]), lloyd_init=qcfg["lloyd_max_init"], opt_scale_iters=2,
                )
                for an in (
                    "bf16_kv",
                    "s220_pertok_had163_kbias",
                    "perch_unrot_k_had163_v_nosink",
                    "perch_unrot_k_had163_v_sink4",
                    "perch_had163_k_had163_v_nosink",
                    "perch_had163_k_had163_v_sink4",
                    "r5_no_kbias_perch_had163",
                    "r5_wrong_inv_decoy",
                )
            }

            b_sz, h_kv, d_head = 1, 2, 128
            inv_freq = build_qwen2_rope_inv_freq(d_head).to(dev)
            k_bias_v = torch.randn((1, h_kv, 1, d_head), device=dev, dtype=torch.float32) * 100.0
            k_bias_v[0, 0, 0, 0] = 316.0

            for t_len in (12, 32, 128, 256, 268):
                cos_a, sin_a = _rope_cos_sin_range(0, t_len, inv_freq, b_sz)
                k_sig = torch.randn((b_sz, h_kv, t_len, d_head), device=dev, dtype=torch.float32) * 15.0
                kb_rope = apply_rope_qwen2_f32(k_bias_v, cos_a.unsqueeze(1), sin_a.unsqueeze(1))
                k_full = (k_sig + kb_rope).to(torch.bfloat16)
                v_t = torch.randn((b_sz, h_kv, t_len, d_head), device=dev, dtype=torch.bfloat16)

                for an in ("perch_unrot_k_had163_v_nosink", "perch_had163_k_had163_v_nosink", "perch_had163_k_had163_v_sink4"):
                    kh, vh = roundtrip_kv_for_spec(k_full, k_sig, kb_rope, v_t, specs[an], 0)
                    _require(kh.shape == k_full.shape and vh.shape == v_t.shape, f"Shape mismatch for {an} L={t_len}")
                    sq_k = 10.0 * math.log10(float(k_sig.double().pow(2).sum().item()) / max(float((k_full.double() - kh.double()).pow(2).sum().item()), 1e-12))
                    _require(sq_k > 8.0, f"Unexpectedly low K_sig SQNR for {an} L={t_len}: {sq_k:.2f} dB")

                if t_len == 256:
                    for r5_an in ("r5_no_kbias_perch_had163", "r5_wrong_inv_decoy"):
                        kh_r5, _ = roundtrip_kv_for_spec(k_full, k_sig, kb_rope, v_t, specs[r5_an], 0)
                        sq_r5 = 10.0 * math.log10(float(k_sig.double().pow(2).sum().item()) / max(float((k_full.double() - kh_r5.double()).pow(2).sum().item()), 1e-12))
                        _require(sq_r5 < 0.0, f"R5 control {r5_an} unexpectedly survived giant k_bias: {sq_r5:.2f} dB")

            cos_f, sin_f = _rope_cos_sin_range(0, 2060, inv_freq, 1)
            k_sig_big = torch.randn((1, h_kv, 2048, d_head), device=dev, dtype=torch.float32) * 15.0
            kb_big = apply_rope_qwen2_f32(k_bias_v, cos_f[:, :2048, :].unsqueeze(1), sin_f[:, :2048, :].unsqueeze(1))
            k_full_big = (k_sig_big + kb_big).to(torch.bfloat16)
            v_big = torch.randn((1, h_kv, 2048, d_head), device=dev, dtype=torch.bfloat16)

            for an in ("bf16_kv", "s220_pertok_had163_kbias", "perch_unrot_k_had163_v_nosink", "perch_had163_k_had163_v_sink4"):
                sp = specs[an]
                cache = PackedKVCache(2, sp)
                for l_i in range(2):
                    k_out, v_out = cache.append_and_get(
                        l_i, k_full_big, k_sig_big, v_big,
                        pos_start=0, cos_all=cos_f[:, :2048, :], sin_all=sin_f[:, :2048, :], k_bias_view=k_bias_v,
                    )
                    _require(k_out.shape == (1, h_kv, 2048, d_head) and v_out.shape == (1, h_kv, 2048, d_head), "Prefill shape mismatch")
                ek, ev = exact_streaming_kv_bytes_per_head(2048, mode=sp["mode"], k_layout=sp["k_layout"], sink_tokens=sp["sink_tokens"], full_seq_pack_tail=False)
                exp_pre = 2 * h_kv * (ek + ev)
                _require(cache.memory_bytes() == exp_pre, f"Prefill bytes mismatch for {an}: {cache.memory_bytes()} != {exp_pre}")

                for step in range(11):
                    pos = 2048 + step
                    ks1 = torch.randn((1, h_kv, 1, d_head), device=dev, dtype=torch.float32) * 15.0
                    kb1 = apply_rope_qwen2_f32(k_bias_v, cos_f[:, pos : pos + 1, :].unsqueeze(1), sin_f[:, pos : pos + 1, :].unsqueeze(1))
                    kf1 = (ks1 + kb1).to(torch.bfloat16)
                    v1 = torch.randn((1, h_kv, 1, d_head), device=dev, dtype=torch.bfloat16)
                    for l_i in range(2):
                        ko, vo = cache.append_and_get(
                            l_i, kf1, ks1, v1,
                            pos_start=pos, cos_all=cos_f[:, : pos + 1, :], sin_all=sin_f[:, : pos + 1, :], k_bias_view=k_bias_v,
                        )
                        _require(int(ko.shape[2]) == pos + 1 and int(vo.shape[2]) == pos + 1, "Decode shape mismatch")
                ekf, evf = exact_streaming_kv_bytes_per_head_after_decode(2048, 11, mode=sp["mode"], k_layout=sp["k_layout"], sink_tokens=sp["sink_tokens"])
                exp_fin = 2 * h_kv * (ekf + evf)
                _require(cache.memory_bytes() == exp_fin, f"Final bytes mismatch for {an}: {cache.memory_bytes()} != {exp_fin}")

            sp_ns = specs["perch_had163_k_had163_v_nosink"]
            cos256, sin256 = _rope_cos_sin_range(0, 256, inv_freq, 1)
            ks256 = torch.randn((1, h_kv, 256, d_head), device=dev, dtype=torch.float32) * 15.0
            kb256 = apply_rope_qwen2_f32(k_bias_v, cos256.unsqueeze(1), sin256.unsqueeze(1))
            kf256 = (ks256 + kb256).to(torch.bfloat16)
            v256 = torch.randn((1, h_kv, 256, d_head), device=dev, dtype=torch.bfloat16)
            kr, vr = roundtrip_kv_for_spec(kf256, ks256, kb256, v256, sp_ns, 0)
            c256 = PackedKVCache(1, sp_ns)
            kc, vc = c256.append_and_get(0, kf256, ks256, v256, pos_start=0, cos_all=cos256, sin_all=sin256, k_bias_view=k_bias_v)
            k_diff = float((kr.float() - kc.float()).abs().mean().item())
            v_diff = float((vr.float() - vc.float()).abs().max().item())
            _require(k_diff < 0.25 and v_diff == 0.0, f"Roundtrip vs PackedKVCache mismatch: k_diff={k_diff}, v_diff={v_diff}")

    _run_synth_checks()
    gc.collect()
    alloc_end = 0
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        alloc_end = int(torch.cuda.memory_allocated(dev))
        _require(alloc_end == 0, f"Torch selftest leaked VRAM: {alloc_end} B")
    print(f"[S221] Torch selftest PASS | dev={dev} | alloc_after={alloc_end} B", flush=True)
    return 0


# ---------------------------------------------------------------------------
# 1-Pass Live GPU Execution (--run-live-gpu)
# ---------------------------------------------------------------------------

def run_live_gpu() -> int:
    import torch
    from transformers import AutoTokenizer

    _require(torch.cuda.is_available(), "CUDA GPU required for --run-live-gpu")
    tdir = _track_dir()
    prereg, prereg_sha = load_prereg_from_markdown(tdir / PREREG_FILENAME)
    scan_python_ast_and_hygiene(Path(__file__).resolve())
    qcfg = prereg["kv_quant_config"]
    verify_exact_algebra_and_bpw(
        int(qcfg["d_seed_base"]),
        ref_len=int(qcfg["ref_context_len"]),
        decode_steps=int(qcfg["ref_decode_len"]) - int(qcfg["ref_context_len"]),
    )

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
        print("[S221] Phase 1: Loading BF16 Qwen2.5-1.5B-Instruct...", flush=True)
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
        sylv_h16_ref = build_arm_kv_spec(
            "perch_sylv_h16_ref",
            num_layers=QWEN2_NUM_LAYERS,
            dev=dev,
            d_seed_base=int(qcfg["d_seed_base"]),
            r5_seed=int(qcfg["r5_seed"]),
            lloyd_init=qcfg["lloyd_max_init"],
            opt_scale_iters=int(qcfg["opt_scale_iters"]),
        )

        print("[S221] Phase 1: Calibrating 2-bit centroids strictly on WT2_cal...", flush=True)
        cal_centroids_bf16 = calibrate_arm_centroids(
            bf16_weights, wt_cal_seqs, bf16_specs, dev, lloyd_iters=int(qcfg["lloyd_max_iters"]),
        )
        total_tokens += sum(len(s) for s in wt_cal_seqs)

        # Deterministic primary selection strictly on WT2_cal (ZERO eval peeking!)
        print("[S221] Phase 1: Selecting primary candidate strictly on WT2_cal PPL...", flush=True)
        cal_candidates = list(prereg["arms"]["cal_candidates"])
        cal_cand_results: dict[str, dict[str, float]] = {}
        spec_by_name = {s["arm_name"]: s for s in bf16_specs}
        for cname in cal_candidates:
            cres = eval_wt2_long_context(bf16_weights, wt_cal_seqs, spec_by_name[cname], dev)
            total_tokens += int(cres["tokens_processed"])
            cal_cand_results[cname] = {
                "wt2_cal_ppl": float(cres["wt2_ppl"]),
                "wt2_cal_mean_nll": float(cres["wt2_mean_nll"]),
            }
            print(f"[S221] WT2_cal {cname:32s} | PPL={cres['wt2_ppl']:.4f}", flush=True)
        cal_selected_primary = select_primary_from_cal_ppls(cal_cand_results, cal_candidates)
        wt2_cal_selection = {
            "split": "WT2_cal_only_8x1024",
            "candidate_results": cal_cand_results,
            "cal_selected_primary": cal_selected_primary,
        }
        print(f"[S221] LOCKED WT2_cal-selected primary: {cal_selected_primary}", flush=True)

        print("[S221] Phase 1: Measuring L0..L27 K/V SQNR & Sequence-Axis Spike/Walsh-16 Stress...", flush=True)
        sqnr_stress_bf16 = eval_real_kv_sqnr_and_seq_stress(
            bf16_weights,
            wt_sqnr_seqs,
            bf16_specs,
            dev,
            run_seq_stress=True,
            stress_n=int(qcfg["stress_n"]),
            stress_seed=int(qcfg["stress_seed"]),
            real_spike_alpha=float(qcfg["stress_real_spike_alpha"]),
            sylv_h16_ref_spec=sylv_h16_ref,
        )
        total_tokens += int(sqnr_stress_bf16["tokens_processed"])
        del sylv_h16_ref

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
                f"[S221] {an:32s} | WT2={wt_res['wt2_ppl']:8.3f} | PK={pk_res['passkey_acc']*100:5.1f}% "
                f"| ARC={arc_res['arc_acc_norm']*100:5.2f}% (L={arc_res['arc_L_ans']:.3f}) | {arm_outcomes[an]['elapsed_s']:.1f}s",
                flush=True,
            )

        torch.cuda.synchronize(dev)
        phase1_peak_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1 << 30)
        del spec, spec_by_name
        bf16_specs.clear()
        del bf16_specs
        alloc_after_p1 = release_model_weights(bf16_weights, dev)
        _require(alloc_after_p1 == 0, f"Phase 1 BF16 teardown leaked VRAM: {alloc_after_p1} B")
        print(f"[S221] Phase 1 teardown complete: peak={phase1_peak_gib:.3f} GiB, alloc_after={alloc_after_p1} B", flush=True)

        # ------------------------------------------------------------------
        # PHASE 2: SiliQwen 2.0 (3 arms)
        # ------------------------------------------------------------------
        torch.cuda.reset_peak_memory_stats(dev)
        print("[S221] Phase 2: Loading SiliQwen 2.0 (.slqw v2 exact dequant)...", flush=True)
        slqw_weights = load_all_slqw_weights(_siliqwen2_slqw_path(), dev, prereg)
        slqw_specs = [
            build_arm_kv_spec(
                "slqw_bf16_kv", num_layers=QWEN2_NUM_LAYERS, dev=dev,
                d_seed_base=int(qcfg["d_seed_base"]), r5_seed=int(qcfg["r5_seed"]),
                lloyd_init=qcfg["lloyd_max_init"], opt_scale_iters=int(qcfg["opt_scale_iters"]),
            ),
            build_arm_kv_spec(
                "slqw_s220_pertok_anchor", num_layers=QWEN2_NUM_LAYERS, dev=dev,
                d_seed_base=int(qcfg["d_seed_base"]), r5_seed=int(qcfg["r5_seed"]),
                lloyd_init=qcfg["lloyd_max_init"], opt_scale_iters=int(qcfg["opt_scale_iters"]),
            ),
            build_arm_kv_spec(
                "slqw_cal_selected_primary", num_layers=QWEN2_NUM_LAYERS, dev=dev,
                d_seed_base=int(qcfg["d_seed_base"]), r5_seed=int(qcfg["r5_seed"]),
                lloyd_init=qcfg["lloyd_max_init"], opt_scale_iters=int(qcfg["opt_scale_iters"]),
                cfg_override=ARM_CONFIG_TABLE[cal_selected_primary],
            ),
        ]

        print("[S221] Phase 2: Calibrating SiliQwen 2.0 2-bit KV centroids strictly on WT2_cal...", flush=True)
        cal_centroids_slqw = calibrate_arm_centroids(
            slqw_weights, wt_cal_seqs, slqw_specs, dev, lloyd_iters=int(qcfg["lloyd_max_iters"]),
        )
        total_tokens += sum(len(s) for s in wt_cal_seqs)

        sqnr_stress_slqw = eval_real_kv_sqnr_and_seq_stress(
            slqw_weights, wt_sqnr_seqs, slqw_specs, dev, run_seq_stress=False,
        )
        total_tokens += int(sqnr_stress_slqw["tokens_processed"])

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
                _require(int(spec["quant_calls"]) > 0, f"Zero quantizer calls for SiliQwen arm {an}")
            arm_outcomes[an] = {
                **wt_res,
                **pk_res,
                **arc_res,
                "quant_calls": int(spec["quant_calls"]),
                "elapsed_s": time.monotonic() - t_a0,
            }
            print(
                f"[S221] {an:32s} | WT2={wt_res['wt2_ppl']:8.3f} | PK={pk_res['passkey_acc']*100:5.1f}% "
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
        print(f"[S221] Phase 2 teardown complete: peak={phase2_peak_gib:.3f} GiB, alloc_after={alloc_after_final} B", flush=True)

    nvml_summary = nvml_mon.summary(total_tokens)
    overall_peak_gib = max(phase1_peak_gib, phase2_peak_gib)

    outcomes_obj = {
        "schema": "aletheia.outcomes.w26.s221_kv2bit_perch_had16.v1",
        "track": TRACK_NAME,
        "experiment": EXPERIMENT_ID,
        "prereg_sha256": prereg_sha,
        "wt2_cal_selection": wt2_cal_selection,
        "arms": arm_outcomes,
        "sqnr_and_stress_bf16": sqnr_stress_bf16,
        "sqnr_and_stress_slqw": sqnr_stress_slqw,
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
        f"[S221] DONE | decision={verdict['decision']} | overall_pass={verdict['overall_pass']} "
        f"| primary={cal_selected_primary} "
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

    outcomes_obj = read_json_strict(outcomes_path)
    outcomes_sha = _file_sha256(outcomes_path)
    expected_verdict = derive_verdict_from_outcomes(prereg, prereg_sha, outcomes_obj, outcomes_sha, tdir)
    expected_report = render_stage1_report(expected_verdict)

    disk_verdict = read_json_strict(verdict_path)
    _require(_strict_json_eq(disk_verdict, expected_verdict), "STAGE1_VERDICT.json parity mismatch")
    disk_report = _read_regular_bytes_nofollow(report_path).decode("utf-8")
    _require(disk_report == expected_report, "STAGE1_REPORT.md exact byte parity mismatch")

    v_sha = _file_sha256(verdict_path)
    r_sha = _file_sha256(report_path)
    kg = expected_verdict["kill_gates"]
    print(
        f"[S221] OFFLINE CHECK PASS | decision={expected_verdict['decision']} "
        f"| primary={expected_verdict['cal_selected_primary']} "
        f"| KG1..4={kg['KG-1']['pass']}/{kg['KG-2']['pass']}/{kg['KG-3']['pass']}/{kg['KG-4']['pass']} "
        f"| verdict_sha={v_sha[:16]} | report_sha={r_sha[:16]}",
        flush=True,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track S221: Per-Channel / Had.16.3-Seq 2-Bit KV Cache")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--cpu-selftest", action="store_true", help="Pure-stdlib algebra, bpw & hygiene selftest")
    grp.add_argument("--torch-selftest", action="store_true", help="Synthetic Torch/CUDA packing & cache selftest")
    grp.add_argument("--run-live-gpu", action="store_true", help="Run 1-pass live GPU Track S221 benchmark")
    grp.add_argument("--check", action="store_true", help="Pure-stdlib offline verification of locked artifacts")
    args = parser.parse_args(argv)

    if args.cpu_selftest:
        return run_cpu_selftest()
    if args.torch_selftest:
        return run_torch_selftest()
    if args.run_live_gpu:
        return run_live_gpu()
    if args.check:
        return run_offline_check()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
