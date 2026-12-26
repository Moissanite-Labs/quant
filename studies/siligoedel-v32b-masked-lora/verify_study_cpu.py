#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib CPU verification oracle and mutant harness for the SiliGoedel-V3.2 masked-loss study.

Zero GPU, zero PyTorch, zero external packages, zero bare asserts.
Runs identically across `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`.
Verifies:
  1. Strict JSON integrity (no duplicate keys, no NaN/Inf) across all four sealed receipts.
  2. Self-seal `receipt_sha256` and cross-file SHA-256 links inside STAGE1_VERDICT.json.
  3. Fail-closed GO release decision (`decision == GO_SHIP_V32_MASKED_LORA_SCHMITT`,
     `go_publish_hf == True`, `hf_model_published == True`, `private_staging_deleted == True`).
  4. Independent arithmetic checks on Pass@1/Pass@4 (`19/80` & `37/80`), exact two-sided McNemar
     p-values (`0.00738525` and `7.629e-5`), zero axiom violations, causal assistant-proof-token
     loss masking (`masked_token_fraction = 0.495209`, `prompt_token_leak_count = 0`), prefix
     re-echo collapse (`191 -> 253 -> 94`), and both full & assistant-masked NLL/KLD metrics.
  5. Independent exact-integer Schmitt Proof-Loop Stabilizer oracle (`max_banned >= 1` guard)
     and V3.2 loop-reduction replication (`5 -> 4`, `-20.0%` incremental, `-73.33%` vs V3.1,
     `-80.95%` vs V3, `0/73` false positives, `592` tokens saved).
  6. Archive `< 8 GiB`, zero lattice round-trip error, bit-exact cold reload (`delta == 0.0`),
     cloud budget cap (`$3.116 <= $3.50`), and verbatim 10 Hz NVML disclaimer.
  7. Genuine fail-closed mutant suite (`--run-mutants`) killing 8 negative mutations.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any


ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable "
    "variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."
)


class StudyVerifyError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise StudyVerifyError(code, message)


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


def exact_mcnemar_two_sided_p(b_wins: int, c_losses: int) -> float:
    n = int(b_wins) + int(c_losses)
    if n <= 0:
        return 1.0
    k = min(int(b_wins), int(c_losses))
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(1 << n)
    return min(1.0, round(2.0 * tail, 8))


def seal_payload(obj: dict[str, Any]) -> str:
    body = {k: v for k, v in obj.items() if k != "receipt_sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def verify_self_seal(obj: dict[str, Any], name: str) -> str:
    declared = obj.get("receipt_sha256")
    require(isinstance(declared, str) and len(declared) == 64, "MISSING_SEAL", f"{name}: missing receipt_sha256")
    computed = seal_payload(obj)
    require(computed == declared, "SEAL_MISMATCH", f"{name}: receipt_sha256 mismatch")
    return declared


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
        require(self.min_match >= 1, "BAD_MIN_MATCH", "min_match must be >= 1")
        require(self.max_banned >= 1, "BAD_SCHMITT_MAX_BANNED", "max_banned must be >= 1")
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


def verify_schmitt_oracle(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    cfg = ExactSchmittConfig(**cfg_dict)
    cfg.validate()

    s_clean = ExactSchmittOracle(cfg, protected_ids=frozenset({0}))
    for tok in list(range(10, 90)) + [5, 6, 7, 5, 6, 7, 91, 92, 93, 94, 95]:
        s_clean.observe(tok)
    require(not s_clean.latched and s_clean.n_latches == 0 and s_clean.v == 0, "SCHMITT_FP", "false positive on clean seq")
    base_logits = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    require(s_clean.apply(base_logits) == base_logits, "SCHMITT_CLEAN_MOD", "clean logits altered")

    s_loop = ExactSchmittOracle(cfg, protected_ids=frozenset({0}))
    cycle = [1, 2, 3, 4]
    for i in range(24):
        s_loop.observe(cycle[i % 4])
    require(s_loop.latched and s_loop.n_latches == 1, "SCHMITT_NO_LATCH", "failed to latch on period-4 loop")
    penalized = s_loop.apply(base_logits)
    require(penalized[0] == base_logits[0], "SCHMITT_EOS_MOD", "protected EOS modified")
    require(any(penalized[t] == base_logits[t] - cfg.penalty for t in cycle), "SCHMITT_NO_PENALTY", "loop token not penalized")
    require(len(s_loop.banned) <= cfg.max_banned, "SCHMITT_BAN_OVERFLOW", "banned set exceeded max_banned")

    for tok in range(100, 140):
        s_loop.observe(tok)
    require((not s_loop.latched) and len(s_loop.banned) == 0 and s_loop.v == 0, "SCHMITT_NO_RELEASE", "failed to unlatch")

    s_eos = ExactSchmittOracle(cfg, protected_ids=frozenset({0}))
    for i in range(30):
        s_eos.observe([0, 2, 3][i % 3])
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


def verify_receipts_bundle(
    verdict: dict[str, Any],
    a100: dict[str, Any],
    eval80: dict[str, Any],
    t2: dict[str, Any],
) -> dict[str, Any]:
    verify_self_seal(verdict, "STAGE1_VERDICT.json")
    a100_seal = verify_self_seal(a100, "a100_head_to_head_telemetry.json")
    eval80_seal = verify_self_seal(eval80, "lean_eval_80_report.json")
    t2_seal = verify_self_seal(t2, "track2_cloud_telemetry.json")

    links = verdict["receipt_links"]
    require(links["a100_head_to_head_telemetry_sha256"] == a100_seal, "SHA_LINK_A100", "a100 receipt_sha256 mismatch")
    require(links["lean_eval_80_report_sha256"] == eval80_seal, "SHA_LINK_EVAL80", "eval80 receipt_sha256 mismatch")
    require(links["track2_cloud_telemetry_sha256"] == t2_seal, "SHA_LINK_T2", "track2 receipt_sha256 mismatch")

    # 1. Fail-closed GO decision and public release metadata
    require(
        verdict["decision"] == "GO_SHIP_V32_MASKED_LORA_SCHMITT",
        "DECISION_MISMATCH",
        "expected decision == GO_SHIP_V32_MASKED_LORA_SCHMITT",
    )
    require(verdict["go_publish_hf"] is True, "GO_FLAG_MISMATCH", "expected go_publish_hf == True")
    require(verdict["hf_model_published"] is True, "HF_PUB_MISMATCH", "expected hf_model_published == True")
    require(verdict["private_staging_deleted"] is True, "STAGING_NOT_DELETED", "private staging repo must be deleted")
    require(
        verdict["winning_arm"] == "Track2_PCWSC_MaskedLoRA_Schmitt",
        "WINNING_ARM_MISMATCH",
        "expected winning_arm == Track2_PCWSC_MaskedLoRA_Schmitt",
    )
    require(
        eval80["release_gates"]["decision"] == "GO_SHIP_V32_MASKED_LORA_SCHMITT",
        "EVAL_DECISION",
        "eval80 release gate must be GO_SHIP_V32_MASKED_LORA_SCHMITT",
    )
    require(eval80["release_gates"]["go_publish_hf"] is True, "EVAL_GO_FLAG", "eval80 go_publish_hf must be True")

    # 2. Exact Lean 4.36.0 + leanchecker --fresh head-to-head counts across all 4 arms
    arms = eval80["summary_by_arm"]
    v3 = arms["SiliGoedel_V3_Baseline"]
    v31 = arms["SiliGoedel_V3_1_Schmitt"]
    t2l = arms["Track2_PCWSC_MaskedLoRA"]
    t2s = arms["Track2_PCWSC_MaskedLoRA_Schmitt"]

    require(eval80["total_axiom_violations"] == 0, "AXIOM_VIOLATION", "nonzero axiom violations")
    for name, arm in (("V3", v3), ("V31", v31), ("T2L", t2l), ("T2S", t2s)):
        verify_arm_record_counts(name, arm)
    require(v3["pass_at_1_count"] == 8 and v3["pass_at_k_count"] == 20 and v3["verified_attempts"] == 30, "V3_COUNTS", "V3 mismatch")
    require(v31["pass_at_1_count"] == 8 and v31["pass_at_k_count"] == 20 and v31["verified_attempts"] == 30, "V31_COUNTS", "V3.1 mismatch")
    require(t2l["pass_at_1_count"] == 19 and t2l["pass_at_k_count"] == 37 and t2l["verified_attempts"] == 73, "T2L_COUNTS", "T2_MaskedLoRA mismatch")
    require(t2s["pass_at_1_count"] == 19 and t2s["pass_at_k_count"] == 37 and t2s["verified_attempts"] == 73, "T2S_COUNTS", "T2_MaskedLoRA_Schmitt mismatch")
    require(t2s["pass_at_k_count"] > t2s["pass_at_1_count"], "DIVERSITY_COLLAPSE", "Pass@4 must exceed Pass@1")
    require(
        t2s["pass_at_1_count"] > v31["pass_at_1_count"] and t2s["pass_at_k_count"] > v31["pass_at_k_count"],
        "MISSING_ORACLE_GAIN",
        "V3.2 must strictly beat V3.1 on both Pass@1 and Pass@4",
    )

    # Independent recomputation of exact two-sided McNemar p-values vs V3.1 anchor
    cmp_v31 = eval80["release_gates"]["arm_checks"]["Track2_PCWSC_MaskedLoRA_Schmitt"]["comparison_vs_v31_anchor"]
    p1_p = exact_mcnemar_two_sided_p(len(cmp_v31["pass1_gained_ids"]), len(cmp_v31["pass1_lost_ids"]))
    p4_p = exact_mcnemar_two_sided_p(len(cmp_v31["pass4_gained_ids"]), len(cmp_v31["pass4_lost_ids"]))
    require(len(cmp_v31["pass1_gained_ids"]) == 13 and len(cmp_v31["pass1_lost_ids"]) == 2, "MCNEMAR_P1_COUNTS", "Pass@1 discordant pair count mismatch")
    require(len(cmp_v31["pass4_gained_ids"]) == 18 and len(cmp_v31["pass4_lost_ids"]) == 1, "MCNEMAR_P4_COUNTS", "Pass@4 discordant pair count mismatch")
    require(abs(p1_p - float(cmp_v31["pass1_mcnemar_p"])) < 1e-7, "MCNEMAR_P1", "Pass@1 McNemar mismatch")
    require(abs(p4_p - float(cmp_v31["pass4_mcnemar_p"])) < 1e-7, "MCNEMAR_P4", "Pass@4 McNemar mismatch")
    require(p1_p < 0.01 and p4_p < 1e-4, "MCNEMAR_SIG", "expected statistically significant McNemar gain")

    # 3. Causal assistant-proof-token loss masking & prefix re-echo collapse
    lm = t2["k1_lora_recovery"]["loss_masking"]
    require(lm["enabled"] is True, "MASKING_DISABLED", "loss_masking must be enabled")
    require(lm["preflight_cpu_unit_audit_passed"] is True, "PREFLIGHT_FAILED", "preflight CPU audit must pass")
    require(lm["all_training_spans_non_empty"] is True, "EMPTY_SPANS", "all training spans must be non-empty")
    require(int(lm["prompt_token_leak_count"]) == 0, "PROMPT_TOKEN_LEAK", "nonzero prompt token leak in loss mask")
    cal_frac = float(lm["cal_stats"]["masked_token_fraction"])
    require(0.45 <= cal_frac <= 0.55 and abs(cal_frac - 0.495209) < 1e-5, "MASK_FRAC_CAL", f"unexpected cal mask fraction {cal_frac}")
    require(
        int(verdict["masked_lora_causal_resolution"]["prompt_token_leak_count"]) == 0,
        "VERDICT_PROMPT_LEAK",
        "verdict prompt_token_leak_count must be 0",
    )

    cf = verdict["masked_lora_causal_resolution"]["causal_forensics"]
    require(cf["v3_def_or_private_outputs"] == v3["forensic_text_stats"]["contains_def_or_private"] == 191, "FORENSIC_V3_DEF", "V3 def count mismatch")
    require(cf["masked_t2_def_or_private_outputs"] == t2s["forensic_text_stats"]["contains_def_or_private"] == 94, "FORENSIC_T2_DEF", "V3.2 def count mismatch")
    require(cf["masked_t2_namespace_outputs"] == t2s["forensic_text_stats"]["contains_namespace"] == 71, "FORENSIC_T2_NS", "V3.2 namespace count mismatch")
    require(cf["masked_t2_import_init_outputs"] == t2s["forensic_text_stats"]["contains_import_init"] == 14, "FORENSIC_T2_IMP", "V3.2 import Init count mismatch")
    require(cf["masked_t2_def_or_private_outputs"] < cf["v3_def_or_private_outputs"] < cf["unmasked_t2_def_or_private_outputs"], "FORENSIC_COLLAPSE", "expected masked < V3 < unmasked prefix echo")
    require(cf["masked_t2_banned_secondary_decl"] == 3 and cf["unmasked_t2_banned_secondary_decl"] == 22, "FORENSIC_SEC_DECL", "secondary decl count mismatch")
    require(cf["masked_t2_statement_tampered"] == 145 and cf["unmasked_t2_statement_tampered"] == 186, "FORENSIC_TAMPERED", "statement tampered mismatch")

    # 4. Surrogate NLL/KLD checks (both full & assistant-masked)
    sur = t2["surrogate_comparison_vs_v3"]
    zs_ratio = float(sur["v3_zeroshot_numina_kld"]) / float(sur["t2_zeroshot_numina_kld"])
    lora_ratio = float(sur["v3_lora_numina_kld"]) / float(sur["t2_lora_numina_kld"])
    require(abs(zs_ratio - float(sur["zeroshot_kld_reduction_factor"])) < 1e-3, "ZS_KLD_RATIO", "ZS KLD ratio mismatch")
    require(abs(lora_ratio - float(sur["lora_kld_reduction_factor"])) < 1e-3, "LORA_KLD_RATIO", "LoRA KLD ratio mismatch")
    em = t2["eval_metrics"]
    require(float(em["t2_lora_numina"]["nll"]) < float(em["bf16_numina"]["nll"]), "NUMINA_FULL_NLL", "expected V3.2 full Numina NLL < BF16")
    require(float(em["t2_lora_numina_masked"]["nll"]) < float(em["bf16_numina_masked"]["nll"]), "NUMINA_MASKED_NLL", "expected V3.2 masked Numina NLL < BF16")
    require(float(em["t2_lora_pure_init_masked"]["nll"]) < float(em["bf16_pure_init_masked"]["nll"]), "PURE_MASKED_NLL", "expected V3.2 masked Pure-Init NLL < BF16")
    require(float(em["t2_lora_pure_init_masked"]["top64_kl_div"]) < float(em["t2_zeroshot_pure_init_masked"]["top64_kl_div"]), "PURE_MASKED_KLD", "expected V3.2 masked Pure-Init KLD < ZS")

    # 5. Independent Schmitt replication on masked V3.2 checkpoint
    require(v3["tactic_loop_rejected_count"] == 21 and v31["tactic_loop_rejected_count"] == 15, "V31_LOOPS", "V3->V3.1 loop mismatch")
    require(t2l["tactic_loop_rejected_count"] == 5 and t2s["tactic_loop_rejected_count"] == 4, "T2_LOOPS", "V3.2 loop mismatch")
    t2_loop_red = round((5 - 4) * 100.0 / 5.0, 2)
    vs_v31_red = round((15 - 4) * 100.0 / 15.0, 2)
    vs_v3_red = round((21 - 4) * 100.0 / 21.0, 2)
    require(t2_loop_red == 20.0 and vs_v31_red == 73.33 and vs_v3_red == 80.95, "T2_LOOP_PCT", "loop reduction percentages mismatch")
    sr = verdict["schmitt_independent_replication"]
    require(sr["false_positive_disruptions_on_verified_proofs"] == 0, "SCHMITT_FP", "nonzero FP on passing proofs")
    require(sr["tokens_saved"] == 592 and sr["candidates_intervened"] == 6, "SCHMITT_STATS", "Schmitt intervention summary mismatch")
    ints = a100["track2_schmitt_interventions"]
    require(len(ints) == 6, "SCHMITT_INT_LEN", "expected 6 intervened trajectories")
    require(sum(1 for x in ints if int(x["base_gen_tokens"]) == 384) == 5, "SCHMITT_384_CNT", "expected 5/6 interventions on 384-token caps")
    require(sum(-int(x["token_delta"]) for x in ints) == 592, "SCHMITT_TOK_SAVED", "intervened token savings sum != 592")
    require(
        [x["output_text"] for x in a100["p6_Track2_PCWSC_MaskedLoRA"]] == [x["output_text"] for x in a100["p6_Track2_PCWSC_MaskedLoRA_Schmitt"]],
        "P6_T2_DRIFT",
        "Schmitt altered p1..p6 masked Track 2 outputs",
    )

    # 6. Archive, cold reload, cloud budget cap, and verbatim 10 Hz NVML disclaimer
    arc = t2["archive"]
    require(arc["verify_ok"] is True and float(arc["max_lattice_rt_err"]) == 0.0 and float(arc["gib"]) < 8.0, "ARCHIVE_GATE", "archive gate failed")
    cold = t2["cold_reload"]
    require(cold["verified"] is True and float(cold["delta_max_abs"]) == 0.0, "COLD_RELOAD_GATE", "cold reload gate failed")
    ce = t2["cloud_execution"]
    expected_usd = round(float(ce["total_billable_secs"]) / 3600.0 * float(ce["hourly_rate_usd"]), 4)
    require(abs(expected_usd - float(ce["total_spend_usd"])) < 1e-4, "SPEND_MATH", "cloud spend math mismatch")
    require(float(ce["total_spend_usd"]) <= float(ce["budget_cap_usd"]), "BUDGET_EXCEEDED", "cloud spend exceeded budget cap")

    nvml = verdict["nvml_a100_10hz_uncontrolled"]
    require(nvml["energy_disclaimer"] == ENERGY_DISCLAIMER, "DISCLAIMER_MISSING", "missing verbatim NVML disclaimer")
    for arm_k in ("v3_baseline", "v3_1_schmitt", "track2_masked_lora", "track2_masked_lora_schmitt"):
        nv = nvml[arm_k]
        require(nv["nvml_available"] is True and int(nv["nvml_samples"]) > 7000, "NVML_SAMPLES", f"{arm_k} missing NVML samples")
        require(nv["energy_disclaimer"] == ENERGY_DISCLAIMER, "NVML_ARM_DISC", f"{arm_k} disclaimer mismatch")

    # 7. Independent exact-integer Schmitt oracle using the shipped config
    schmitt_checks = verify_schmitt_oracle(sr["config"])

    return {
        "schema": "siligoedel_v32b_study_verify.v1",
        "overall_pass": True,
        "decision": verdict["decision"],
        "go_publish_hf": verdict["go_publish_hf"],
        "v3_pass1_pass4": "8/80 -> 20/80 (21 loops)",
        "v31_pass1_pass4": "8/80 -> 20/80 (15 loops)",
        "v32_masked_lora_pass1_pass4": "19/80 -> 37/80 (5 loops)",
        "v32_masked_lora_schmitt_pass1_pass4": "19/80 -> 37/80 (4 loops, -20.0% incremental / -73.33% vs V3.1)",
        "mcnemar_pass1_p": p1_p,
        "mcnemar_pass4_p": p4_p,
        "masked_token_fraction_cal": cal_frac,
        "prompt_token_leak_count": 0,
        "zeroshot_kld_factor": round(zs_ratio, 4),
        "post_lora_kld_factor": round(lora_ratio, 4),
        "cloud_spend_usd": float(ce["total_spend_usd"]),
        "axiom_violations": 0,
        "schmitt_oracle_checks": schmitt_checks,
    }


def run_genuine_mutants(
    verdict: dict[str, Any],
    a100: dict[str, Any],
    eval80: dict[str, Any],
    t2: dict[str, Any],
) -> dict[str, bool]:
    """Verify 8 genuine fail-closed negative mutants are cleanly killed."""
    killed: dict[str, bool] = {}

    # Mutant 1: max_banned = 0 rejected
    m1_ok = False
    try:
        ExactSchmittConfig(max_banned=0).validate()
    except StudyVerifyError as exc:
        m1_ok = exc.code == "BAD_SCHMITT_MAX_BANNED"
    require(m1_ok, "MUTANT_1_SURVIVED", "max_banned=0 mutant survived")
    killed["mutant_max_banned_zero"] = True

    # Mutant 2: max_banned = -1 rejected
    m2_ok = False
    try:
        ExactSchmittConfig(max_banned=-1).validate()
    except StudyVerifyError as exc:
        m2_ok = exc.code == "BAD_SCHMITT_MAX_BANNED"
    require(m2_ok, "MUTANT_2_SURVIVED", "max_banned=-1 mutant survived")
    killed["mutant_max_banned_negative"] = True

    # Mutant 3: theta_low >= theta_high rejected
    m3_ok = False
    try:
        ExactSchmittConfig(theta_low=8, theta_high=8).validate()
    except StudyVerifyError as exc:
        m3_ok = exc.code == "BAD_THRESHOLDS"
    require(m3_ok, "MUTANT_3_SURVIVED", "invalid hysteresis threshold mutant survived")
    killed["mutant_bad_thresholds"] = True

    # Mutant 4: Tampered STAGE1_VERDICT.json (go_publish_hf flipped False) rejected
    v_mut = copy.deepcopy(verdict)
    v_mut["go_publish_hf"] = False
    m4_ok = False
    try:
        verify_receipts_bundle(v_mut, a100, eval80, t2)
    except StudyVerifyError:
        m4_ok = True
    require(m4_ok, "MUTANT_4_SURVIVED", "tampered go_publish_hf mutant survived")
    killed["mutant_tampered_go_flag"] = True

    # Mutant 5: Re-sealed lean_eval_80_report.json with total_axiom_violations = 1 rejected
    e_mut = copy.deepcopy(eval80)
    e_mut["total_axiom_violations"] = 1
    e_mut["receipt_sha256"] = seal_payload(e_mut)
    v_mut5 = copy.deepcopy(verdict)
    v_mut5["receipt_links"]["lean_eval_80_report_sha256"] = e_mut["receipt_sha256"]
    v_mut5["receipt_sha256"] = seal_payload(v_mut5)
    m5_ok = False
    try:
        verify_receipts_bundle(v_mut5, a100, e_mut, t2)
    except StudyVerifyError as exc:
        m5_ok = exc.code == "AXIOM_VIOLATION"
    require(m5_ok, "MUTANT_5_SURVIVED", "re-sealed nonzero axiom violation mutant survived")
    killed["mutant_resealed_axiom_violation"] = True

    # Mutant 6: Re-sealed track2_cloud_telemetry.json with cold_reload.verified = False rejected
    t_mut = copy.deepcopy(t2)
    t_mut["cold_reload"]["verified"] = False
    t_mut["receipt_sha256"] = seal_payload(t_mut)
    v_mut6 = copy.deepcopy(verdict)
    v_mut6["receipt_links"]["track2_cloud_telemetry_sha256"] = t_mut["receipt_sha256"]
    v_mut6["receipt_sha256"] = seal_payload(v_mut6)
    m6_ok = False
    try:
        verify_receipts_bundle(v_mut6, a100, eval80, t_mut)
    except StudyVerifyError as exc:
        m6_ok = exc.code == "COLD_RELOAD_GATE"
    require(m6_ok, "MUTANT_6_SURVIVED", "re-sealed cold_reload fail mutant survived")
    killed["mutant_resealed_cold_reload_fail"] = True

    # Mutant 7: Re-sealed track2_cloud_telemetry.json with prompt_token_leak_count = 1 rejected
    t_mut7 = copy.deepcopy(t2)
    t_mut7["k1_lora_recovery"]["loss_masking"]["prompt_token_leak_count"] = 1
    t_mut7["receipt_sha256"] = seal_payload(t_mut7)
    v_mut7 = copy.deepcopy(verdict)
    v_mut7["receipt_links"]["track2_cloud_telemetry_sha256"] = t_mut7["receipt_sha256"]
    v_mut7["receipt_sha256"] = seal_payload(v_mut7)
    m7_ok = False
    try:
        verify_receipts_bundle(v_mut7, a100, eval80, t_mut7)
    except StudyVerifyError as exc:
        m7_ok = exc.code == "PROMPT_TOKEN_LEAK"
    require(m7_ok, "MUTANT_7_SURVIVED", "re-sealed prompt_token_leak_count=1 mutant survived")
    killed["mutant_resealed_prompt_token_leak"] = True

    # Mutant 8: Re-sealed lean_eval_80_report.json whose Pass@1 summary disagrees with its id list
    e_mut8 = copy.deepcopy(eval80)
    e_mut8["summary_by_arm"]["Track2_PCWSC_MaskedLoRA_Schmitt"]["pass_at_1_count"] += 1
    e_mut8["receipt_sha256"] = seal_payload(e_mut8)
    v_mut8 = copy.deepcopy(verdict)
    v_mut8["receipt_links"]["lean_eval_80_report_sha256"] = e_mut8["receipt_sha256"]
    v_mut8["receipt_sha256"] = seal_payload(v_mut8)
    m8_ok = False
    try:
        verify_receipts_bundle(v_mut8, a100, e_mut8, t2)
    except StudyVerifyError as exc:
        m8_ok = exc.code == "T2S_P1_LEN"
    require(m8_ok, "MUTANT_8_SURVIVED", "re-sealed Pass@1 count/id-list mismatch mutant survived")
    killed["mutant_resealed_pass1_count_mismatch"] = True

    return killed


def main() -> None:
    p = argparse.ArgumentParser(description="Verify SiliGoedel-V3.2 masked-loss study receipts and mutants on CPU")
    p.add_argument("--run-mutants", action="store_true")
    args = p.parse_args()

    study_dir = Path(__file__).resolve().parent
    receipts_dir = study_dir / "receipts"
    verdict = load_json_strict(receipts_dir / "STAGE1_VERDICT.json")
    a100 = load_json_strict(receipts_dir / "a100_head_to_head_telemetry.json")
    eval80 = load_json_strict(receipts_dir / "lean_eval_80_report.json")
    t2 = load_json_strict(receipts_dir / "track2_cloud_telemetry.json")

    if args.run_mutants:
        killed = run_genuine_mutants(verdict, a100, eval80, t2)
        print(json.dumps({"mutants_killed": len(killed), "all_killed": True, "details": killed}, sort_keys=True, separators=(",", ":")))
        return

    out = verify_receipts_bundle(verdict, a100, eval80, t2)
    print(json.dumps(out, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except StudyVerifyError as exc:
        sys.stderr.write(f"STUDY_VERIFY_ERROR: {exc}\n")
        raise SystemExit(1)
