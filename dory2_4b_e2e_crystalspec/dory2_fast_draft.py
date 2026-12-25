# Copyright 2026 Clean-Room Inference Authors
# SPDX-License-Identifier: Apache-2.0
"""C-backed suffix automaton and its pure Python reference."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# -----------------------------------------------------------------------------
# 1. Pure-Python Exact SuffixAutomaton Reference (for zero-C fallback & parity)
# -----------------------------------------------------------------------------
class PurePythonSuffixAutomaton:
    """Exact online O(1)-amortized SuffixAutomaton with recency endpos tracking."""

    def __init__(self) -> None:
        self.tokens: list[int] = []
        self.st_len: list[int] = [0]
        self.st_link: list[int] = [-1]
        self.st_first_pos: list[int] = [-1]
        self.st_recent_pos: list[int] = [-1]
        self.st_next: list[dict[int, int]] = [{}]
        self.last_state: int = 0
        self.last_match_len: int = 0
        self.last_match_end: int = -1

    def append(self, tok: int) -> tuple[int, int]:
        pos = len(self.tokens)
        self.tokens.append(tok)

        cur = len(self.st_len)
        self.st_len.append(self.st_len[self.last_state] + 1)
        self.st_link.append(0)
        self.st_first_pos.append(pos)
        self.st_recent_pos.append(pos)
        self.st_next.append({})

        p = self.last_state
        while p != -1 and tok not in self.st_next[p]:
            self.st_next[p][tok] = cur
            p = self.st_link[p]

        if p == -1:
            link_target = 0
        else:
            q = self.st_next[p][tok]
            if self.st_len[p] + 1 == self.st_len[q]:
                link_target = q
            else:
                clone = len(self.st_len)
                self.st_len.append(self.st_len[p] + 1)
                self.st_link.append(self.st_link[q])
                self.st_first_pos.append(self.st_first_pos[q])
                self.st_recent_pos.append(self.st_recent_pos[q])
                self.st_next.append(dict(self.st_next[q]))
                while p != -1 and self.st_next[p].get(tok) == q:
                    self.st_next[p][tok] = clone
                    p = self.st_link[p]
                self.st_link[q] = clone
                link_target = clone

        self.st_link[cur] = link_target
        self.last_state = cur

        if link_target > 0:
            match_end = self.st_recent_pos[link_target]
            if match_end < 0 or match_end >= pos:
                match_end = self.st_first_pos[link_target]
            self.last_match_len = self.st_len[link_target]
            self.last_match_end = match_end
            self.st_recent_pos[link_target] = pos
        else:
            self.last_match_len = 0
            self.last_match_end = -1
        return self.last_match_len, self.last_match_end


# -----------------------------------------------------------------------------
# 2. Fast C-Accelerated SuffixAutomaton + Daughter A4 (PostBlock-Shift-Ptr) + Tier-1
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class DraftProposal:
    draft_tokens: tuple[int, ...]
    sam_match_len: int
    sam_match_end: int
    shortlist: tuple[tuple[int, float], ...]


class Dory2SuffixA4Drafter:
    """<50 us/step CPU drafter fusing SuffixAutomaton + Daughter A4 Shift-Ptr + Tier-1."""

    def __init__(
        self,
        max_tokens: int = 32768,
        ptr_dim: int = 64,
        ptr_window: int = 128,
        lib_path: Optional[Path] = None,
    ) -> None:
        if lib_path is None:
            lib_path = Path(__file__).resolve().parent / "libsuffix_draft.so"
        _require(lib_path.is_file(), f"Missing compiled C library: {lib_path}")
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind_symbols()
        abi = int(self._lib.dory2_draft_abi_version())
        _require(abi == 100, f"Unexpected suffix_draft ABI version: {abi}")

        self._ptr_dim = ptr_dim
        self._handle = self._lib.dory2_draft_create(
            ctypes.c_int32(max_tokens),
            ctypes.c_int32(ptr_dim),
            ctypes.c_int32(ptr_window),
        )
        _require(bool(self._handle), "dory2_draft_create failed")

        # Preallocated ctypes scratch buffers (0 per-step allocations!)
        self._max_k = 32
        self._draft_buf = (ctypes.c_int32 * self._max_k)()
        self._draft_len = ctypes.c_int32(0)
        self._sam_len = ctypes.c_int32(0)
        self._sam_end = ctypes.c_int32(-1)
        self._sl_toks = (ctypes.c_int32 * self._max_k)()
        self._sl_probs = (ctypes.c_float * self._max_k)()
        self._sl_len = ctypes.c_int32(0)
        self._q_buf = (ctypes.c_float * ptr_dim)()
        self._k_buf = (ctypes.c_float * ptr_dim)()

    def _bind_symbols(self) -> None:
        lib = self._lib
        lib.dory2_draft_abi_version.restype = ctypes.c_int
        lib.dory2_draft_abi_version.argtypes = []

        lib.dory2_draft_create.restype = ctypes.c_void_p
        lib.dory2_draft_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]

        lib.dory2_draft_destroy.restype = None
        lib.dory2_draft_destroy.argtypes = [ctypes.c_void_p]

        lib.dory2_draft_reset.restype = None
        lib.dory2_draft_reset.argtypes = [ctypes.c_void_p]

        lib.dory2_draft_append.restype = ctypes.c_int
        lib.dory2_draft_append.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]

        lib.dory2_draft_step.restype = ctypes.c_int
        lib.dory2_draft_step.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]

        lib.dory2_twcr_window_or_xor_flux.restype = ctypes.c_int
        lib.dory2_twcr_window_or_xor_flux.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
        ]

        lib.dory2_twcr_loop_xor_ratio.restype = ctypes.c_double
        lib.dory2_twcr_loop_xor_ratio.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32,
            ctypes.c_int32,
        ]

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dory2_draft_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        _require(bool(self._handle), "Drafter is closed")
        self._lib.dory2_draft_reset(self._handle)

    def _pack_vec(self, vec: Optional[Sequence[float]], buf: ctypes.Array) -> Optional[ctypes.POINTER(ctypes.c_float)]:
        if vec is None:
            return None
        _require(len(vec) == self._ptr_dim, f"Expected vector len {self._ptr_dim}, got {len(vec)}")
        for i, val in enumerate(vec):
            buf[i] = float(val)
        return ctypes.cast(buf, ctypes.POINTER(ctypes.c_float))

    def append(
        self,
        tok: int,
        q_vec: Optional[Sequence[float]] = None,
        k_raw_vec: Optional[Sequence[float]] = None,
    ) -> None:
        _require(bool(self._handle), "Drafter is closed")
        qp = self._pack_vec(q_vec, self._q_buf)
        kp = self._pack_vec(k_raw_vec, self._k_buf)
        rc = int(self._lib.dory2_draft_append(self._handle, ctypes.c_int32(tok), qp, kp))
        if rc != 0:
            raise RuntimeError(f"dory2_draft_append failed with rc={rc}")

    def step(
        self,
        tok: int,
        *,
        draft_k: int = 4,
        min_sam_len: int = 2,
        shortlist_k: int = 8,
        q_vec: Optional[Sequence[float]] = None,
        k_raw_vec: Optional[Sequence[float]] = None,
    ) -> DraftProposal:
        """Append token and return combined SAM + Daughter A4 + Tier-1 proposal in one call."""
        _require(bool(self._handle), "Drafter is closed")
        _require(0 <= draft_k <= self._max_k and 0 <= shortlist_k <= self._max_k, "k out of bounds")
        qp = self._pack_vec(q_vec, self._q_buf)
        kp = self._pack_vec(k_raw_vec, self._k_buf)
        rc = int(
            self._lib.dory2_draft_step(
                self._handle,
                ctypes.c_int32(tok),
                qp,
                kp,
                ctypes.c_int32(draft_k),
                ctypes.c_int32(min_sam_len),
                ctypes.c_int32(shortlist_k),
                self._draft_buf,
                ctypes.byref(self._draft_len),
                ctypes.byref(self._sam_len),
                ctypes.byref(self._sam_end),
                self._sl_toks,
                self._sl_probs,
                ctypes.byref(self._sl_len),
            )
        )
        if rc != 0:
            raise RuntimeError(f"dory2_draft_step failed with rc={rc}")
        dlen = int(self._draft_len.value)
        slen = int(self._sl_len.value)
        draft_toks = tuple(int(self._draft_buf[i]) for i in range(dlen))
        shortlist = tuple((int(self._sl_toks[i]), float(self._sl_probs[i])) for i in range(slen))
        return DraftProposal(
            draft_tokens=draft_toks,
            sam_match_len=int(self._sam_len.value),
            sam_match_end=int(self._sam_end.value),
            shortlist=shortlist,
        )

    def step_raw_fast(self, tok: int, draft_k: int = 4, min_sam_len: int = 2, shortlist_k: int = 8) -> int:
        """Zero-allocation hot-path step (results read directly from preallocated ctypes buffers)."""
        rc = int(
            self._lib.dory2_draft_step(
                self._handle,
                ctypes.c_int32(tok),
                None,
                None,
                ctypes.c_int32(draft_k),
                ctypes.c_int32(min_sam_len),
                ctypes.c_int32(shortlist_k),
                self._draft_buf,
                ctypes.byref(self._draft_len),
                ctypes.byref(self._sam_len),
                ctypes.byref(self._sam_end),
                self._sl_toks,
                self._sl_probs,
                ctypes.byref(self._sl_len),
            )
        )
        if rc != 0:
            raise RuntimeError(f"dory2_draft_step failed with rc={rc}")
        return int(self._draft_len.value)
