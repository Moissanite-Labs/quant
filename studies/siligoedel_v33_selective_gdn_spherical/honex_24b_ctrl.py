#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact zero-float 24-byte Hone-X causal escalation controller (Q32.32 fixed point).

Implements the strictly causal 3 x int64 (24-byte) quantized-margin budget controller:
  state = (tau_q32, debt_q32, drift_q32)
with exact signed floor right shifts fshr64(x, k) = x // (1 << k), explicit int64
range checking on every intermediate operation, unconditional upper budget ceiling
  E_T <= p* * T + d_hard + (1 - p*)
cross-checked in exact rational arithmetic (fractions.Fraction), and zero bare assert
statements.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import struct
from typing import Any, Dict, Iterable, List, Optional, Sequence

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
MASK64 = (1 << 64) - 1

SCALE32 = 1 << 32
SCALE16 = 1 << 16
M_MAX_Q32 = 256 << 32
TAU_FLOOR_Q32 = 1 << 30
DRIFT_MAX_Q32 = SCALE32

P10_Q16 = 6553
P05_Q16 = 3276


class HoneX24Error(RuntimeError):
    """Raised when any 64-bit range, state-box, or rational budget invariant fails."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise HoneX24Error(msg)


def _check_i64(val: int, label: str) -> int:
    _require(INT64_MIN <= val <= INT64_MAX, f"int64 overflow in {label}: {val}")
    return val


def fshr64(x: int, k: int) -> int:
    """Exact mathematical floor(x / 2^k) on signed 64-bit integers."""
    _check_i64(x, "fshr64.x")
    _require(0 <= k <= 62, f"invalid shift k={k}")
    q = x // (1 << k)
    return _check_i64(q, "fshr64.out")


def clamp64(x: int, lo: int, hi: int) -> int:
    _check_i64(x, "clamp64.x")
    _require(lo <= hi, f"invalid clamp bounds [{lo}, {hi}]")
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def margin_float_to_q32(margin: float) -> int:
    """Convert a floating-point logit margin Delta = z_(1) - z_(2) to clamped Q32.32 int64."""
    if not math.isfinite(margin):
        return 0 if margin <= 0.0 else M_MAX_Q32
    if margin <= 0.0:
        return 0
    if margin >= 256.0:
        return M_MAX_Q32
    q = int(round(margin * float(SCALE32)))
    return clamp64(q, 0, M_MAX_Q32)


@dataclass(frozen=True)
class HoneX24Config:
    p_star_q16: int
    kp_pos_shift: int = 4
    kp_neg_shift: int = 9
    beta_shift: int = 9
    eta_slow: int = 8
    eta_med: int = 6
    eta_fast_down: int = 4
    eta_fast_up: int = 2
    d_hard_q32: int = 16 * SCALE32
    d_max_q32: int = 256 * SCALE32

    def validate(self) -> None:
        _require(1 <= self.p_star_q16 <= 65535, "p_star_q16 out of [1, 65535]")
        for name in (
            "kp_pos_shift",
            "kp_neg_shift",
            "beta_shift",
            "eta_slow",
            "eta_med",
            "eta_fast_down",
            "eta_fast_up",
        ):
            v = getattr(self, name)
            _require(0 <= v <= 20, f"{name} out of [0, 20]: {v}")
        _require(0 <= self.d_hard_q32, "d_hard_q32 must be >= 0")
        _require(self.d_max_q32 <= M_MAX_Q32, "d_max_q32 exceeds M_MAX_Q32")
        _require(
            self.d_max_q32 >= self.d_hard_q32 + SCALE32,
            "d_max_q32 must be >= d_hard_q32 + SCALE32",
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "p_star_q16": self.p_star_q16,
            "target_rate_exact": round(self.p_star_q16 / float(SCALE16), 8),
            "kp_pos_shift": self.kp_pos_shift,
            "kp_neg_shift": self.kp_neg_shift,
            "beta_shift": self.beta_shift,
            "eta_slow": self.eta_slow,
            "eta_med": self.eta_med,
            "eta_fast_down": self.eta_fast_down,
            "eta_fast_up": self.eta_fast_up,
            "d_hard_q32": self.d_hard_q32,
            "d_max_q32": self.d_max_q32,
            "state_bytes": 24,
        }


@dataclass
class HoneX24State:
    tau_q32: int
    debt_q32: int = 0
    drift_q32: int = 0

    @classmethod
    def init(cls, tau0_q32: int) -> "HoneX24State":
        return cls(
            tau_q32=clamp64(int(tau0_q32), 0, M_MAX_Q32),
            debt_q32=0,
            drift_q32=0,
        )

    def check_box(self, cfg: HoneX24Config) -> None:
        _require(0 <= self.tau_q32 <= M_MAX_Q32, f"tau out of box: {self.tau_q32}")
        _require(
            -cfg.d_max_q32 <= self.debt_q32 <= cfg.d_max_q32,
            f"debt out of box: {self.debt_q32}",
        )
        _require(
            -DRIFT_MAX_Q32 <= self.drift_q32 <= DRIFT_MAX_Q32,
            f"drift out of box: {self.drift_q32}",
        )

    def to_bytes_24(self) -> bytes:
        raw = struct.pack("<qqq", self.tau_q32, self.debt_q32, self.drift_q32)
        _require(len(raw) == 24, f"expected 24-byte state, got {len(raw)}")
        return raw

    @classmethod
    def from_bytes_24(cls, raw: bytes) -> "HoneX24State":
        _require(len(raw) == 24, f"expected 24-byte state, got {len(raw)}")
        tau, debt, drift = struct.unpack("<qqq", raw)
        return cls(tau_q32=tau, debt_q32=debt, drift_q32=drift)


def honex24_step(
    st: HoneX24State,
    cfg: HoneX24Config,
    margin_q32: int,
) -> int:
    """Execute one strictly-causal zero-float step with explicit int64 overflow checking."""
    st.check_box(cfg)
    m = clamp64(margin_q32, 0, M_MAX_Q32)
    p_star_q32 = _check_i64(cfg.p_star_q16 << 16, "p_star_q32")

    # 1. Scale-proportional asymmetric debt feedback
    scale = st.tau_q32 if st.tau_q32 > TAU_FLOOR_Q32 else TAU_FLOOR_Q32
    scale_q16 = fshr64(scale, 16)
    debt_q16 = fshr64(st.debt_q32, 16)
    kp_s = cfg.kp_pos_shift if st.debt_q32 > 0 else cfg.kp_neg_shift
    prod = _check_i64(scale_q16 * debt_q16, "scale_q16*debt_q16")
    adj_q32 = fshr64(prod, kp_s)
    tau_eff = clamp64(_check_i64(st.tau_q32 - adj_q32, "tau-adj"), 0, M_MAX_Q32)

    # 2. Strictly-causal decision with unconditional hard debt cap
    if st.debt_q32 >= cfg.d_hard_q32:
        esc = 0
    else:
        esc = 1 if m <= tau_eff else 0

    # 3. Anti-windup raw quantile indicator against tau_t
    q_ind = 1 if m <= st.tau_q32 else 0

    # 4. F_{t-1}-measurable adaptive gear from persistent drift_q32
    one_minus_p = _check_i64(SCALE32 - p_star_q32, "one_minus_p")
    hi_fast = fshr64(one_minus_p, 3)
    hi_med = fshr64(one_minus_p, 4)
    lo_fast = _check_i64(-fshr64(_check_i64(p_star_q32 * 3, "3*p_star"), 2), "lo_fast")
    lo_med = _check_i64(-fshr64(p_star_q32, 1), "lo_med")

    if st.drift_q32 >= hi_fast:
        eta_shift = cfg.eta_fast_down
    elif st.drift_q32 <= lo_fast:
        eta_shift = cfg.eta_fast_up
    elif st.drift_q32 >= hi_med or st.drift_q32 <= lo_med:
        eta_shift = cfg.eta_med
    else:
        eta_shift = cfg.eta_slow

    # 5. Robbins-Monro quantile update
    err_q16 = _check_i64((SCALE16 if q_ind else 0) - cfg.p_star_q16, "err_q16")
    eta_q16 = fshr64(scale, 16 + eta_shift)
    if eta_q16 < 1:
        eta_q16 = 1
    delta_tau = _check_i64(eta_q16 * err_q16, "delta_tau")
    next_tau = clamp64(_check_i64(st.tau_q32 - delta_tau, "tau-delta"), 0, M_MAX_Q32)

    # 6. Budget debt update
    esc_q32 = SCALE32 if esc else 0
    debt_delta = _check_i64(esc_q32 - p_star_q32, "debt_delta")
    next_debt = clamp64(
        _check_i64(st.debt_q32 + debt_delta, "debt+delta"),
        -cfg.d_max_q32,
        cfg.d_max_q32,
    )

    # 7. Regime-shift drift EWMA update
    q_err_q32 = _check_i64((SCALE32 if q_ind else 0) - p_star_q32, "q_err_q32")
    drift_diff = _check_i64(q_err_q32 - st.drift_q32, "q_err-drift")
    drift_step = fshr64(drift_diff, cfg.beta_shift)
    next_drift = clamp64(
        _check_i64(st.drift_q32 + drift_step, "drift+step"),
        -DRIFT_MAX_Q32,
        DRIFT_MAX_Q32,
    )

    st.tau_q32 = next_tau
    st.debt_q32 = next_debt
    st.drift_q32 = next_drift
    st.check_box(cfg)
    return esc


class HoneX24TubeGuardController:
    """Live strictly-causal 24-byte Hone-X TubeGuard controller for autoregressive decoding."""

    def __init__(self, *, cfg: HoneX24Config, tau0_q32: int) -> None:
        cfg.validate()
        self.cfg = cfg
        self.tau0_q32 = clamp64(int(tau0_q32), 0, M_MAX_Q32)
        self.state = HoneX24State.init(self.tau0_q32)
        self.steps: int = 0
        self.escalated: int = 0
        self.hard_cap_hits: int = 0
        self.min_debt_q32: int = 0
        self.max_debt_q32: int = 0
        self.tau_min_q32: int = self.state.tau_q32
        self.tau_max_q32: int = self.state.tau_q32
        self._trace_fnv64: int = fnv1a_init()

    def decide_and_update_margin(self, margin_float: float) -> bool:
        """Observe strictly quantized margin Delta_q = z_(1) - z_(2), update 24B state, return esc."""
        m_q32 = margin_float_to_q32(margin_float)
        if self.state.debt_q32 >= self.cfg.d_hard_q32:
            self.hard_cap_hits += 1
        esc = honex24_step(self.state, self.cfg, m_q32)
        t = self.steps
        self.steps += 1
        self.escalated += esc
        if self.state.debt_q32 < self.min_debt_q32:
            self.min_debt_q32 = self.state.debt_q32
        if self.state.debt_q32 > self.max_debt_q32:
            self.max_debt_q32 = self.state.debt_q32
        if self.state.tau_q32 < self.tau_min_q32:
            self.tau_min_q32 = self.state.tau_q32
        if self.state.tau_q32 > self.tau_max_q32:
            self.tau_max_q32 = self.state.tau_q32
        h = self._trace_fnv64
        h = fnv1a_u64(h, t)
        h = fnv1a_u64(h, esc)
        h = fnv1a_u64(h, self.state.tau_q32)
        h = fnv1a_u64(h, self.state.debt_q32)
        h = fnv1a_u64(h, self.state.drift_q32)
        self._trace_fnv64 = h
        return bool(esc == 1)

    def verify_unconditional_budget_bound(self) -> Dict[str, Any]:
        p_rat = Fraction(self.cfg.p_star_q16, SCALE16)
        d_hard_rat = Fraction(self.cfg.d_hard_q32, SCALE32)
        upper_rat = p_rat * self.steps + d_hard_rat + (1 - p_rat)
        ok = Fraction(self.escalated, 1) <= upper_rat
        _require(ok, f"HoneX24 upper budget theorem violated: {self.escalated} > {upper_rat}")
        return {
            "passed": ok,
            "escalated": self.escalated,
            "steps": self.steps,
            "upper_bound_exact_float": round(float(upper_rat), 6),
        }

    def summary(self) -> Dict[str, Any]:
        bound = self.verify_unconditional_budget_bound()
        raw24 = self.state.to_bytes_24()
        target_rate = self.cfg.p_star_q16 / float(SCALE16)
        emp_rate = self.escalated / float(max(self.steps, 1))
        return {
            "mode": "honex_24b_zero_float_q32_32",
            "state_bytes": len(raw24),
            "state_final_hex_24b": raw24.hex(),
            "config": self.cfg.to_dict(),
            "tau0_q32": self.tau0_q32,
            "tau0_float": round(self.tau0_q32 / float(SCALE32), 6),
            "steps": self.steps,
            "escalated": self.escalated,
            "target_rate": round(target_rate, 6),
            "empirical_rate": round(emp_rate, 6),
            "abs_rate_error_pp": round(abs(emp_rate - target_rate) * 100.0, 4),
            "hard_cap_hits": self.hard_cap_hits,
            "final_tau_q32": self.state.tau_q32,
            "final_tau_float": round(self.state.tau_q32 / float(SCALE32), 6),
            "tau_min_float": round(self.tau_min_q32 / float(SCALE32), 6),
            "tau_max_float": round(self.tau_max_q32 / float(SCALE32), 6),
            "final_debt_q32": self.state.debt_q32,
            "final_debt_tokens": round(self.state.debt_q32 / float(SCALE32), 6),
            "min_debt_tokens": round(self.min_debt_q32 / float(SCALE32), 6),
            "max_debt_tokens": round(self.max_debt_q32 / float(SCALE32), 6),
            "final_drift_q32": self.state.drift_q32,
            "trace_fnv64": f"{self._trace_fnv64:016x}",
            "unconditional_budget_theorem": bound,
        }


def fnv1a_init() -> int:
    return 0xCBF29CE484222325


def fnv1a_u64(h: int, val: int) -> int:
    u = val & MASK64
    for i in range(8):
        h ^= (u >> (8 * i)) & 0xFF
        h = (h * 0x100000001B3) & MASK64
    return h


def splitmix64_stream(seed: int, n_steps: int) -> List[int]:
    state = seed & MASK64
    out: List[int] = []
    for t in range(n_steps):
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        r = (z ^ (z >> 31)) & MASK64
        phase = t // 2000
        if phase == 0:
            m = r & ((1 << 36) - 1)
        elif phase == 1:
            m = r & ((1 << 33) - 1)
        elif phase == 2:
            if (r & 0x1F) == 0:
                m = (r >> 8) & ((1 << 31) - 1)
            else:
                m = (8 << 32) + ((r >> 8) & ((1 << 37) - 1))
        elif phase == 3:
            if ((t >> 7) & 1) == 0:
                m = r & ((1 << 30) - 1)
            else:
                m = (128 << 32) + (r & ((1 << 35) - 1))
        else:
            tag = r & 0x3F
            if tag == 0:
                m = INT64_MIN
            elif tag == 1:
                m = INT64_MAX
            else:
                m = (r >> 6) & ((1 << 35) - 1)
        out.append(m)
    return out


def _run_parity_case(
    name: str,
    p_star_q16: int,
    tau0_q32: int,
    margins: Iterable[int],
    cfg: Optional[HoneX24Config] = None,
) -> Dict[str, Any]:
    if cfg is None:
        cfg = HoneX24Config(p_star_q16=p_star_q16)
    cfg.validate()
    st = HoneX24State.init(tau0_q32)
    p_rat = Fraction(p_star_q16, SCALE16)
    d_hard_rat = Fraction(cfg.d_hard_q32, SCALE32)
    esc_count = 0
    h = fnv1a_init()
    n_steps = 0
    for t, m in enumerate(margins):
        esc = honex24_step(st, cfg, m)
        esc_count += esc
        h = fnv1a_u64(h, t)
        h = fnv1a_u64(h, esc)
        h = fnv1a_u64(h, st.tau_q32)
        h = fnv1a_u64(h, st.debt_q32)
        h = fnv1a_u64(h, st.drift_q32)
        n_steps += 1
    upper_rat = p_rat * n_steps + d_hard_rat + (1 - p_rat)
    _require(Fraction(esc_count, 1) <= upper_rat, f"budget bound failed on {name}")
    return {
        "name": name,
        "n_steps": n_steps,
        "esc_count": esc_count,
        "trace_fnv64": f"{h:016x}",
    }


GOLDEN_TRACES_V1: Dict[str, str] = {
    "extreme_int64_boundaries_p10": "d4a13281d1902f1c",
    "adversarial_all_zero_p10": "a124de0a57d55598",
    "adversarial_all_max_p10": "90872dc25c229d7d",
    "adversarial_all_zero_p05": "c7fb21aa4ec201e0",
    "multiphase_splitmix64_p10": "014fe1ac8aecff28",
    "multiphase_splitmix64_p05": "b82173747066ddf4",
    "upper_margin_clamp_at_mmax_p10": "13fc67fb6a0f1a0f",
    "eta_floor_shift16_p10": "c1b34ea335a9b921",
}
GOLDEN_FSHR64_GRID_FNV64 = "eeaccccef9d6e36d"


def verify_honex24_golden_parity() -> Dict[str, Any]:
    """Verify bit-exact parity against all 8 golden FNV-1a traces and 162 fshr64 vectors."""
    fshr_xs: Sequence[int] = (
        INT64_MIN,
        INT64_MIN + 1,
        -M_MAX_Q32,
        -SCALE32 - 1,
        -SCALE32,
        -65537,
        -65536,
        -3,
        -2,
        -1,
        0,
        1,
        65535,
        65536,
        SCALE32,
        M_MAX_Q32,
        INT64_MAX - 1,
        INT64_MAX,
    )
    fshr_ks: Sequence[int] = (0, 1, 2, 4, 9, 16, 20, 32, 62)
    fh = fnv1a_init()
    for x in fshr_xs:
        for k in fshr_ks:
            q = fshr64(x, k)
            fh = fnv1a_u64(fh, x)
            fh = fnv1a_u64(fh, k)
            fh = fnv1a_u64(fh, q)
    got_fshr = f"{fh:016x}"
    _require(
        got_fshr == GOLDEN_FSHR64_GRID_FNV64,
        f"fshr64 grid mismatch: got {got_fshr}, expected {GOLDEN_FSHR64_GRID_FNV64}",
    )

    tau_dev10 = (3 << 32) + (1 << 29)
    tau_dev05 = (1 << 32) + (1 << 31)
    boundary_pat = [
        INT64_MIN,
        INT64_MIN + 1,
        -1,
        0,
        1,
        M_MAX_Q32 - 1,
        M_MAX_Q32,
        M_MAX_Q32 + 1,
        INT64_MAX - 1,
        INT64_MAX,
    ]
    cases = [
        _run_parity_case("extreme_int64_boundaries_p10", P10_Q16, tau_dev10, [boundary_pat[i % 10] for i in range(1000)]),
        _run_parity_case("adversarial_all_zero_p10", P10_Q16, tau_dev10, [0] * 2000),
        _run_parity_case("adversarial_all_max_p10", P10_Q16, tau_dev10, [M_MAX_Q32] * 2000),
        _run_parity_case("adversarial_all_zero_p05", P05_Q16, tau_dev05, [0] * 2000),
        _run_parity_case("multiphase_splitmix64_p10", P10_Q16, tau_dev10, splitmix64_stream(0x2026121400000001, 10000)),
        _run_parity_case("multiphase_splitmix64_p05", P05_Q16, tau_dev05, splitmix64_stream(0x2026121400000002, 10000)),
        _run_parity_case(
            "upper_margin_clamp_at_mmax_p10",
            P10_Q16,
            M_MAX_Q32,
            [[INT64_MAX, M_MAX_Q32 + 1, M_MAX_Q32, INT64_MIN][i % 4] for i in range(64)],
        ),
        _run_parity_case(
            "eta_floor_shift16_p10",
            P10_Q16,
            0,
            [0 if (i & 1) == 0 else SCALE32 for i in range(64)],
            cfg=HoneX24Config(
                p_star_q16=P10_Q16,
                eta_slow=16,
                eta_med=16,
                eta_fast_down=16,
                eta_fast_up=16,
            ),
        ),
    ]
    for c in cases:
        exp = GOLDEN_TRACES_V1[c["name"]]
        _require(
            c["trace_fnv64"] == exp,
            f"golden hash mismatch for {c['name']}: got {c['trace_fnv64']} != {exp}",
        )

    # Verify 24-byte ABI serialization round-trip
    st_rt = HoneX24State(tau_q32=tau_dev10, debt_q32=-123456789, drift_q32=987654321)
    raw = st_rt.to_bytes_24()
    st_back = HoneX24State.from_bytes_24(raw)
    _require(st_back == st_rt and len(raw) == 24, "24-byte ABI round-trip mismatch")

    return {
        "passed": True,
        "cases_verified": len(cases),
        "fshr64_grid_fnv64": got_fshr,
        "sizeof_state_bytes": 24,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(verify_honex24_golden_parity(), indent=2, sort_keys=True))
