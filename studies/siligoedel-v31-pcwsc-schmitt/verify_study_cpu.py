#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib CPU verification oracle for the SiliGoedel-V3.1 study.

Zero GPU, zero PyTorch, zero external packages, zero bare asserts.
Runs identically across `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`.
Verifies:
  1. Strict JSON integrity (no duplicate keys, no NaN/Inf) across all sealed receipts.
  2. Cross-file SHA-256 links inside STAGE1_VERDICT.json against the shipped receipts.
  3. All hard leanchecker --fresh release gates for ahrazzle/SiliGoedel-V3.1.
  4. Honest PARTIAL_CLOUD_OOM_PRE_EVAL scope & arithmetic consistency for Track 2.
  5. Independent exact-integer Schmitt Proof-Loop Stabilizer automaton invariants.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any


class StudyVerifyError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise StudyVerifyError(code, message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_json_strict(path: Path) -> dict[str, Any]:
    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise StudyVerifyError("DUP_JSON_KEY", f"{path.name}: duplicate key {k!r}")
            obj[k] = v
        return obj

    def _no_nan(token: str) -> Any:
        raise StudyVerifyError("NONFINITE_JSON", f"{path.name}: non-finite token {token!r}")

    raw = path.read_text(encoding="utf-8")
    parsed = json.loads(raw, object_pairs_hook=_no_dup_pairs, parse_constant=_no_nan)
    require(isinstance(parsed, dict), "JSON_NOT_OBJ", f"{path.name}: expected JSON object")
    return parsed


@dataclasses.dataclass(frozen=True)
class ExactSchmittConfig:
    enabled: bool = True
    theta_low: int = 4
    theta_high: int = 8
    v_max: int = 32
    step_up: int = 2
    step_down: int = 1
    min_period: int = 3
    max_period: int = 64
    min_match: int = 12
    require_full_period: bool = True
    penalty: float = 10.0
    max_banned: int = 4

    def validate(self) -> None:
        require(0 <= self.theta_low < self.theta_high <= self.v_max, "BAD_THRESHOLDS", "invalid thresholds")
        require(self.step_up > 0 and self.step_down > 0, "BAD_STEPS", "steps must be positive")
        require(1 <= self.min_period <= self.max_period, "BAD_PERIODS", "invalid period bounds")
        require(self.min_match >= 1 and self.max_banned >= 1, "BAD_BOUNDS", "min_match/max_banned must be >= 1")
        require(math.isfinite(self.penalty) and self.penalty > 0.0, "BAD_PENALTY", "penalty must be finite positive")


class ExactSchmittOracle:
    """Zero-shared-code exact-integer reference oracle for SchmittProofLoopStabilizer."""

    def __init__(self, cfg: ExactSchmittConfig, protected_ids: frozenset[int] = frozenset()) -> None:
        cfg.validate()
        self.cfg = cfg
        self.protected_ids = protected_ids
        self.tokens: list[int] = []
        self.v: int = 0
        self.latched: bool = False
        self.banned: list[int] = []
        self.n_latches: int = 0
        self.n_interventions: int = 0

    def detect_period(self) -> int | None:
        n = len(self.tokens)
        c = self.cfg
        for p in range(c.min_period, c.max_period + 1):
            req = max(p, c.min_match) if c.require_full_period else c.min_match
            if n < p + req:
                continue
            ok = True
            for k in range(1, req + 1):
                if self.tokens[n - k] != self.tokens[n - k - p]:
                    ok = False
                    break
            if ok:
                return p
        return None

    def observe(self, tok: int) -> None:
        self.tokens.append(int(tok))
        if not self.cfg.enabled:
            return
        p = self.detect_period()
        if p is not None:
            self.v = min(self.cfg.v_max, self.v + self.cfg.step_up)
            if not self.latched and self.v >= self.cfg.theta_high:
                self.latched = True
                self.n_latches += 1
            if self.latched:
                nxt = self.tokens[-p]
                if nxt not in self.protected_ids and nxt not in self.banned:
                    self.banned.append(nxt)
                    if len(self.banned) > self.cfg.max_banned:
                        self.banned = self.banned[-self.cfg.max_banned :]
        else:
            self.v = max(0, self.v - self.cfg.step_down)
            if self.latched and self.v < self.cfg.theta_low:
                self.latched = False
                self.banned.clear()

    def apply(self, logits: list[float]) -> list[float]:
        out = list(logits)
        if not self.cfg.enabled or not self.latched or not self.banned:
            return out
        applied = False
        for tid in self.banned:
            if 0 <= tid < len(out):
                out[tid] -= self.cfg.penalty
                applied = True
        if applied:
            self.n_interventions += 1
        return out


def compare_shipped_trace(cfg_dict: dict[str, Any], tokens: list[int], protected: frozenset[int]) -> None:
    """Drive the shipped stabilizer over the same tokens and require an identical trace."""
    root = str(Path(__file__).resolve().parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from siligoedel_v31_core import SchmittConfig as ShippedConfig
    from siligoedel_v31_core import SchmittProofLoopStabilizer

    oracle = ExactSchmittOracle(ExactSchmittConfig(**cfg_dict), protected_ids=protected)
    shipped = SchmittProofLoopStabilizer(ShippedConfig(**cfg_dict), protected_ids=sorted(protected))
    for tok in tokens:
        oracle.observe(tok)
        shipped.observe(tok)
        require(oracle.latched == shipped.latched and oracle.v == shipped.pressure
                and sorted(oracle.banned) == sorted(shipped.banned_window),
                "SCHMITT_DRIFT", f"shipped stabilizer diverged at token {tok}")


def verify_schmitt_oracle(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    cfg = ExactSchmittConfig(**cfg_dict)
    cfg.validate()

    # 1. Zero false positives on non-periodic sequence + short non-loop repetition
    tokens_clean = list(range(10, 90)) + [5, 6, 7, 5, 6, 7, 91, 92, 93, 94, 95]
    compare_shipped_trace(cfg_dict, tokens_clean, frozenset({0}))
    s_clean = ExactSchmittOracle(cfg, protected_ids=frozenset({0}))
    for tok in tokens_clean:
        s_clean.observe(tok)
    require(not s_clean.latched and s_clean.n_latches == 0 and s_clean.v == 0, "SCHMITT_FP", "false positive on clean seq")
    base_logits = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    require(s_clean.apply(base_logits) == base_logits, "SCHMITT_CLEAN_MOD", "clean logits altered")

    # 2. Periodic cycle (period=4) latches on exact threshold and protects EOS=0
    cycle = [1, 2, 3, 4]
    tokens_loop = [cycle[i % 4] for i in range(24)]
    compare_shipped_trace(cfg_dict, tokens_loop, frozenset({0}))
    s_loop = ExactSchmittOracle(cfg, protected_ids=frozenset({0}))
    for tok in tokens_loop:
        s_loop.observe(tok)
    require(s_loop.latched and s_loop.n_latches == 1, "SCHMITT_NO_LATCH", "failed to latch on period-4 loop")
    penalized = s_loop.apply(base_logits)
    require(penalized[0] == base_logits[0], "SCHMITT_EOS_MOD", "protected EOS modified")
    require(any(penalized[t] == base_logits[t] - cfg.penalty for t in cycle), "SCHMITT_NO_PENALTY", "loop token not penalized")
    require(len(s_loop.banned) <= cfg.max_banned, "SCHMITT_BAN_OVERFLOW", "banned set exceeded max_banned")

    # 3. Hysteresis release once loop breaks and v drops below theta_low
    compare_shipped_trace(cfg_dict, tokens_loop + list(range(100, 140)), frozenset({0}))
    for tok in range(100, 140):
        s_loop.observe(tok)
    require((not s_loop.latched) and len(s_loop.banned) == 0 and s_loop.v == 0, "SCHMITT_NO_RELEASE", "failed to unlatch")

    # 4. Protected token never enters banned list even on period-3 loop containing EOS=0
    tokens_eos = [[0, 2, 3][i % 3] for i in range(30)]
    compare_shipped_trace(cfg_dict, tokens_eos, frozenset({0}))
    s_eos = ExactSchmittOracle(cfg, protected_ids=frozenset({0}))
    for tok in tokens_eos:
        s_eos.observe(tok)
    require(0 not in s_eos.banned, "SCHMITT_EOS_BANNED", "protected EOS entered banned window")

    return {
        "clean_zero_fp": True,
        "loop_latch_and_penalty": True,
        "hysteresis_release": True,
        "protected_eos_safe": True,
    }


def verify_arm_record_counts(name: str, arm: dict[str, Any]) -> None:
    """Recompute each summary count from the per-record fields it summarises."""
    pass1, solved = arm["pass1_record_ids"], arm["solved_record_ids"]
    require(isinstance(pass1, list) and len(pass1) == len(set(pass1)), f"{name}_P1_IDS", "duplicate Pass@1 record ids")
    require(isinstance(solved, list) and len(solved) == len(set(solved)), f"{name}_PK_IDS", "duplicate Pass@k record ids")
    require(set(pass1) <= set(solved), f"{name}_P1_SUBSET", "Pass@1 ids must be a subset of Pass@k ids")
    require(len(pass1) == arm["pass_at_1_count"], f"{name}_P1_LEN", "pass_at_1_count disagrees with pass1_record_ids")
    require(len(solved) == arm["pass_at_k_count"], f"{name}_PK_LEN", "pass_at_k_count disagrees with solved_record_ids")
    codes = arm["error_code_counts"]
    require(isinstance(codes, dict) and codes and all(type(v) is int and v >= 0 for v in codes.values()),
            f"{name}_ERR_CODES", "invalid error code counts")
    require(sum(codes.values()) == arm["n_attempts"], f"{name}_ERR_TOTAL", "error code counts must cover every attempt")
    require(codes.get("OK", 0) == arm["verified_attempts"], f"{name}_VERIFIED", "verified_attempts disagrees with the OK count")
    require(arm["compiler_rejected_count"] == arm["n_attempts"] - codes.get("OK", 0),
            f"{name}_REJECTED", "compiler_rejected_count disagrees with the error counts")
    modules = arm["by_module"]
    require(isinstance(modules, dict) and modules and all(
        all(key in m for key in ("pass1", "passk", "total")) for m in modules.values()),
        f"{name}_MODULES", "missing module breakdown")
    for key, field in (("pass1", "pass_at_1_count"), ("passk", "pass_at_k_count"), ("total", "n_theorems")):
        require(sum(m[key] for m in modules.values()) == arm[field],
                f"{name}_MODULE_{key.upper()}", f"by_module {key} disagrees with {field}")
    require(0 <= arm["tactic_loop_rejected_count"] <= arm["tactic_loop_all_count"] <= arm["n_attempts"],
            f"{name}_LOOPS", "inconsistent tactic loop counts")
    for field, num, den in (("pass_at_1_rate", arm["pass_at_1_count"], arm["n_theorems"]),
                            ("pass_at_k_rate", arm["pass_at_k_count"], arm["n_theorems"]),
                            ("attempt_pass_rate", arm["verified_attempts"], arm["n_attempts"]),
                            ("compiler_rejected_rate", arm["compiler_rejected_count"], arm["n_attempts"])):
        require(abs(float(arm[field]) - num / den) < 1e-9, f"{name}_RATE_{field.upper()}",
                f"{field} disagrees with its counts")


def main() -> None:
    study_dir = Path(__file__).resolve().parent
    receipts_dir = study_dir / "receipts"

    verdict_p = receipts_dir / "STAGE1_VERDICT.json"
    a100_p = receipts_dir / "a100_head_to_head_telemetry.json"
    eval80_p = receipts_dir / "lean_eval_80_report.json"
    t2_p = receipts_dir / "track2_pcwsc_cloud_log_summary.json"

    verdict = load_json_strict(verdict_p)
    a100 = load_json_strict(a100_p)
    eval80 = load_json_strict(eval80_p)
    t2 = load_json_strict(t2_p)

    # 1. Self-seal receipt_sha256 and cross-file SHA-256 link integrity
    def _verify_self_seal(obj: dict[str, Any], name: str) -> str:
        declared = obj.get("receipt_sha256")
        require(isinstance(declared, str) and len(declared) == 64, "MISSING_SEAL", f"{name}: missing receipt_sha256")
        body = {k: v for k, v in obj.items() if k != "receipt_sha256"}
        computed = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        require(computed == declared, "SEAL_MISMATCH", f"{name}: receipt_sha256 mismatch")
        return declared

    _verify_self_seal(verdict, verdict_p.name)
    a100_seal = _verify_self_seal(a100, a100_p.name)
    eval80_seal = _verify_self_seal(eval80, eval80_p.name)

    links = verdict["receipt_links"]
    require(
        links["a100_head_to_head_telemetry_sha256"] == a100_seal,
        "SHA_LINK_A100",
        "STAGE1_VERDICT a100 telemetry receipt_sha256 mismatch",
    )
    require(
        links["lean_eval_80_report_sha256"] == eval80_seal,
        "SHA_LINK_EVAL80",
        "STAGE1_VERDICT eval80 report receipt_sha256 mismatch",
    )

    # 2. Verify all hard leanchecker --fresh release gates on Track 1 (SiliGoedel-V3.1)
    arms = eval80["summary_by_arm"]
    v3 = arms["SiliGoedel_V3_Baseline"]
    v31 = arms["SiliGoedel_V3_1_Schmitt"]
    gates = eval80["head_to_head_gates"]

    require(eval80["total_axiom_violations"] == 0, "AXIOM_VIOLATION", "nonzero axiom violations")
    for name, arm in (("V3", v3), ("V31", v31)):
        verify_arm_record_counts(name, arm)
    require(gates["gates_pass"] is True, "GATES_FAIL", "head_to_head_gates.gates_pass != True")
    require(v3["pass_at_1_count"] == 8 and v31["pass_at_1_count"] == 8, "PASS1_MISMATCH", "Pass@1 expected 8/80")
    require(v3["pass_at_k_count"] == 20 and v31["pass_at_k_count"] == 20, "PASS4_MISMATCH", "Pass@4 expected 20/80")
    require(v31["pass_at_k_count"] > v31["pass_at_1_count"], "DIVERSITY_COLLAPSE", "Pass@4 must exceed Pass@1")
    require(v3["verified_attempts"] == 30 and v31["verified_attempts"] == 30, "VERIFIED_ATTEMPTS", "expected 30/320")
    require(
        v3["tactic_loop_rejected_count"] == 21 and v31["tactic_loop_rejected_count"] == 15,
        "LOOP_COUNT",
        "expected tactic loops 21 -> 15",
    )
    rel_red = round((21 - 15) * 100.0 / 21.0, 2)
    require(rel_red == 28.57, "LOOP_PCT", f"unexpected relative reduction {rel_red}")
    require(
        verdict["schmitt_loop_stabilizer"]["false_positive_disruptions_on_verified_proofs"] == 0,
        "FP_NONZERO",
        "false positive disruptions on verified proofs must be 0",
    )

    # 3. Verify bit-exact p1..p6 parity across A100 baseline and Schmitt arms
    p6_base = a100["p6_SiliGoedel_V3_Baseline"]
    p6_sch = a100["p6_SiliGoedel_V3_1_Schmitt"]
    require(len(p6_base) == 6 and len(p6_sch) == 6, "P6_LEN", "expected 6 canonical prompts")
    require(
        [x["output_text"] for x in p6_base] == [x["output_text"] for x in p6_sch],
        "P6_DRIFT",
        "Schmitt altered p1..p6 baseline output",
    )

    # 4. Verify uncontrolled NVML disclaimer verbatim presence
    disclaimer = "Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."
    nvml = verdict["nvml_a100_10hz_uncontrolled"]
    require(nvml["energy_disclaimer"] == disclaimer, "DISCLAIMER_MISSING", "missing verbatim NVML disclaimer")
    require(nvml["v3_baseline"]["nvml_samples"] == 8039 and nvml["v3_1_schmitt"]["nvml_samples"] == 8014, "NVML_SAMPLES", "unexpected NVML sample count")

    # 5. Verify honest Track 2 partial status and KLD ratio arithmetic
    require(t2["status"] == "PARTIAL_CLOUD_OOM_PRE_EVAL", "T2_STATUS", "Track 2 must declare PARTIAL_CLOUD_OOM_PRE_EVAL")
    require(t2["shipped_in_v3_1"] is False, "T2_SHIPPED_FLAG", "Track 2 was not shipped in V3.1")
    zs_kld = float(t2["zeroshot_pcwsc_drq"]["numina_kld"])
    v3_zs_kld = float(t2["comparison_vs_published_v3"]["v3_zeroshot_numina_kld"])
    ratio = v3_zs_kld / zs_kld
    require(abs(ratio - float(t2["comparison_vs_published_v3"]["zeroshot_kld_reduction_factor"])) < 1e-4, "T2_KLD_RATIO", "Track 2 KLD ratio mismatch")
    require(float(t2["multicorpus_k1_lora"]["post_lora_numina_nll"]) < float(t2["bf16_teacher_streamed"]["numina_eval_nll"]), "T2_NUMINA_NLL", "expected Track 2 LoRA Numina NLL < BF16")
    require(float(t2["multicorpus_k1_lora"]["post_lora_pure_init_nll"]) < float(t2["bf16_teacher_streamed"]["pure_init_test_ppl_nll"]), "T2_PURE_NLL", "expected Track 2 LoRA Pure-Init NLL < BF16")

    # 6. Verify independent exact-integer Schmitt oracle using the shipped config
    schmitt_checks = verify_schmitt_oracle(verdict["schmitt_loop_stabilizer"]["config"])

    out = {
        "schema": "siligoedel_v31_study_verify.v1",
        "overall_pass": True,
        "shipped_release": verdict["release"],
        "parent_release": verdict["parent_release"]["repo"],
        "pass_at_1": "8/80",
        "pass_at_4": "20/80",
        "verified_attempts": "30/320",
        "tactic_loops_rejected": "21 -> 15 (-28.57%)",
        "false_positive_disruptions": 0,
        "axiom_violations": 0,
        "track2_status": t2["status"],
        "track2_zeroshot_kld_factor": round(ratio, 4),
        "schmitt_oracle_checks": schmitt_checks,
    }
    print(json.dumps(out, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except StudyVerifyError as exc:
        sys.stderr.write(f"STUDY_VERIFY_ERROR: {exc}\n")
        raise SystemExit(1)
