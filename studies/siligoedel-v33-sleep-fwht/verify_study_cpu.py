#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib offline CPU verifier and fail-closed semantic mutant suite for the SiliGoedel-V3.3 study.

Zero external dependencies (Python stdlib only), zero bare asserts, deterministic across
`-I -B`, `-I -O -B`, and `-I -B -W error`.
"""
from __future__ import annotations

import ast
import copy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Mapping, Sequence


STUDY_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = STUDY_DIR / "receipts"

ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

FORBIDDEN_WEIGHT_EXTS = {".safetensors", ".slqw", ".pt", ".pth", ".bin", ".gguf", ".ckpt", ".onnx"}
V32_PUBLISHED_PROBE_SHA = "130309cec07a75f26c5a90da412258b560aae5d99cca393004f86949f4df698d"
PREREG_SHA256 = "0ed8bda75f68daac373fc7f5154914ce06e6ecdd4bd319ac24eb580d1f99381f"


class StudyVerifyError(RuntimeError):
    """Fail-closed verification exception."""


def require(cond: bool, code: str, detail: str = "") -> None:
    if not cond:
        raise StudyVerifyError(f"[{code}] {detail}" if detail else f"[{code}]")


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sealed_json(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(doc, dict), "BAD_JSON_ROOT", f"{path.name} must be a JSON object")
    claimed = str(doc.get("receipt_sha256", ""))
    require(len(claimed) == 64, "MISSING_RECEIPT_SHA", f"{path.name} missing 64-hex receipt_sha256")
    body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    actual = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    require(claimed == actual, "RECEIPT_SHA_MISMATCH", f"{path.name}: {claimed} != {actual}")
    return doc


def exact_mcnemar_two_sided_p(b_wins: int, c_losses: int) -> float:
    n = int(b_wins) + int(c_losses)
    if n <= 0:
        return 1.0
    k = min(int(b_wins), int(c_losses))
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(1 << n)
    return min(1.0, round(2.0 * tail, 8))


# ---------------------------------------------------------------------------
# 1. Independent Exact Rational Math Oracle: WT-NREM Woodbury-Tikhonov Filter
# ---------------------------------------------------------------------------
def _gauss_jordan_inverse_q(mat: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    n = len(mat)
    aug = [
        list(mat[i]) + [Fraction(1) if i == j else Fraction(0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        require(pivot is not None, "SINGULAR_Q_MAT", f"singular matrix at col {col}")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def _matmul_q(a: Sequence[Sequence[Fraction]], b: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    m, k = len(a), len(a[0])
    n = len(b[0])
    return [
        [sum(a[i][t] * b[t][j] for t in range(k)) for j in range(n)]
        for i in range(m)
    ]


def _transpose_q(a: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


def verify_wt_nrem_exact_q_oracle(*, tamper_stationarity: bool = False) -> None:
    """Exact Q-arithmetic verification of WT-NREM variational optimality & AM-GM bound."""
    # Symmetric positive-semidefinite Gram H = U^T U with exact rational entries
    u = [
        [Fraction(3), Fraction(1), Fraction(0)],
        [Fraction(1), Fraction(2), Fraction(1)],
        [Fraction(0), Fraction(0), Fraction(0)],
    ]
    h = _matmul_q(_transpose_q(u), u)  # 3x3 rank-2 PSD Gram
    lam = Fraction(1, 2)
    eye3 = [[Fraction(1) if i == j else Fraction(0) for j in range(3)] for i in range(3)]
    h_plus_lam = [[h[i][j] + lam * eye3[i][j] for j in range(3)] for i in range(3)]
    inv_hl = _gauss_jordan_inverse_q(h_plus_lam)
    filt = _matmul_q(h, inv_hl)  # H (H + lam I)^{-1}

    # Test adapter A (2x3)
    a_mat = [
        [Fraction(2), Fraction(-1), Fraction(5)],
        [Fraction(1), Fraction(3), Fraction(-4)],
    ]
    a_smooth = _matmul_q(a_mat, filt)  # A H (H + lam I)^{-1}
    if tamper_stationarity:
        a_smooth[0][0] += Fraction(1, 100)

    # Exact first-order optimality condition: A_smooth (H + lam I) - A H == 0
    lhs = _matmul_q(a_smooth, h_plus_lam)
    rhs = _matmul_q(a_mat, h)
    for i in range(2):
        for j in range(3):
            require(lhs[i][j] == rhs[i][j], "WT_STATIONARITY_FAIL", f"residual at ({i},{j})")

    # Exact null-space suppression: for v in ker(H), e.g., v = [1, -3, 5] check U v:
    # row0: 3*1 + 1*(-3) + 0 = 0; row1: 1*1 + 2*(-3) + 1*5 = 0 -> v in ker(H) exactly!
    v_null = [[Fraction(1)], [Fraction(-3)], [Fraction(5)]]
    hv = _matmul_q(h, v_null)
    require(all(hv[i][0] == 0 for i in range(3)), "NULL_VEC_SANITY", "v_null must lie in ker(H)")
    av_smooth = _matmul_q(a_smooth, v_null)
    require(all(av_smooth[i][0] == 0 for i in range(2)), "WT_NULL_SUPPRESS_FAIL", "WT must annihilate ker(H)")

    # Exact AM-GM bound over rational spectral grid: lam * s / (s + lam)^2 <= 1/4 for all s >= 0, lam > 0
    for s_num in (0, 1, 2, 3, 5, 10, 100):
        s = Fraction(s_num, 4)
        val = (lam * s) / ((s + lam) * (s + lam))
        require(val <= Fraction(1, 4), "WT_AMGM_FAIL", f"AM-GM violated for s={s}")
    # Tightness at s == lam
    require((lam * lam) / ((2 * lam) * (2 * lam)) == Fraction(1, 4), "WT_AMGM_SHARP", "AM-GM must hit 1/4 at s=lam")

    # Calibration drift comparison vs Frobenius-matched orthogonal swap perturbation
    # Perturbation delta_wt = A_smooth - A; cal drift = tr(delta H delta^T)
    delta_wt = [[a_smooth[i][j] - a_mat[i][j] for j in range(3)] for i in range(2)]
    frob_sq_wt = sum(delta_wt[i][j] * delta_wt[i][j] for i in range(2) for j in range(3))
    cal_wt_mat = _matmul_q(_matmul_q(delta_wt, h), _transpose_q(delta_wt))
    cal_drift_wt = cal_wt_mat[0][0] + cal_wt_mat[1][1]

    # Signed cyclic permutation of columns of delta_wt preserves exact Frobenius norm while breaking H alignment
    delta_perm = [[delta_wt[i][(j + 1) % 3] for j in range(3)] for i in range(2)]
    frob_sq_perm = sum(delta_perm[i][j] * delta_perm[i][j] for i in range(2) for j in range(3))
    require(frob_sq_wt == frob_sq_perm, "FROB_MATCH_Q", "Frobenius norm must match exactly")
    cal_perm_mat = _matmul_q(_matmul_q(delta_perm, h), _transpose_q(delta_perm))
    cal_drift_perm = cal_perm_mat[0][0] + cal_perm_mat[1][1]
    require(cal_drift_wt < cal_drift_perm, "WT_DRIFT_DOMINANCE_Q", f"{cal_drift_wt} not < {cal_drift_perm}")


# ---------------------------------------------------------------------------
# 2. Independent Exact Rational Math Oracle: Mean-Centered H_64 FWHT DC-AC
# ---------------------------------------------------------------------------
def _fwht64_q(vec: Sequence[Fraction]) -> list[Fraction]:
    require(len(vec) == 64, "FWHT_LEN", "expected length 64")
    a = list(vec)
    h = 1
    while h < 64:
        step = h * 2
        for i in range(0, 64, step):
            for j in range(i, i + h):
                u = a[j]
                v = a[j + h]
                a[j] = u + v
                a[j + h] = u - v
        h = step
    inv_sqrt64 = Fraction(1, 8)
    return [x * inv_sqrt64 for x in a]


def verify_fwht64_dc_ac_exact_q_oracle(*, tamper_dc_leak: bool = False) -> None:
    """Exact Q-arithmetic verification of H_64 involution, orthogonal DC/AC projectors, and folding."""
    x = [Fraction((i * 17 - 31) % 23 - 11, 3) for i in range(64)]
    hx = _fwht64_q(x)
    hhx = _fwht64_q(hx)
    require(hhx == x, "FWHT_INVOLUTION_Q", "H_64^2 x != x")

    # Coordinate 0 of H_64 x is exact sqrt(64) * mean(x) = 8 * mean(x)
    mean_x = sum(x) / Fraction(64)
    require(hx[0] == Fraction(8) * mean_x, "FWHT_DC0_MEAN", "H_64[0] != 8 * mean(x)")

    # Orthogonal projectors P_DC and P_AC
    p_dc = [mean_x for _ in range(64)]
    p_ac = [x[i] - mean_x for i in range(64)]
    if tamper_dc_leak:
        p_ac[0] += Fraction(1, 100)

    # Exact partition of unity & orthogonality & zero-DC leakage
    require([p_ac[i] + p_dc[i] for i in range(64)] == x, "FWHT_PARTITION_Q", "P_AC + P_DC != I")
    dot_ac_dc = sum(p_ac[i] * p_dc[i] for i in range(64))
    require(dot_ac_dc == 0, "FWHT_ORTHOG_Q", f"P_AC . P_DC = {dot_ac_dc}")
    require(_fwht64_q(p_ac)[0] == 0, "FWHT_ZERO_DC_LEAK", "AC component has nonzero DC")

    # Idempotence: P_AC(P_AC(x)) == P_AC(x)
    mean_ac = sum(p_ac) / Fraction(64)
    require(mean_ac == 0, "FWHT_AC_MEAN_ZERO", "mean(P_AC x) != 0")

    # Exact lossless rank folding: B_ac (A_ac P_AC x) + B_dc (A_dc P_DC x) == [B_ac, B_dc] [A_ac P_AC; A_dc P_DC] x
    # Build tiny 2-output, r_ac=2, r_dc=1 over 64-dim block
    a_ac = [[Fraction((r * 7 + j) % 5 - 2) for j in range(64)] for r in range(2)]
    # Project rows of a_ac to zero-DC
    a_ac_proj = []
    for row in a_ac:
        rm = sum(row) / Fraction(64)
        a_ac_proj.append([v - rm for v in row])
    a_dc_scalar = [Fraction(3, 2)]  # maps H_64[0] (DC coord) to r_dc=1
    b_ac = [[Fraction(1, 2), Fraction(-1)], [Fraction(2), Fraction(1, 3)]]
    b_dc = [[Fraction(-3, 4)], [Fraction(5, 6)]]

    # Unfolded output
    z_ac = [sum(a_ac_proj[r][j] * p_ac[j] for j in range(64)) for r in range(2)]
    z_dc = [a_dc_scalar[0] * hx[0]]
    y_unfolded = [
        sum(b_ac[o][r] * z_ac[r] for r in range(2)) + b_dc[o][0] * z_dc[0]
        for o in range(2)
    ]

    # Folded standard LoRA (r = 3): row 0..1 = a_ac_proj, row 2 = a_dc_scalar * (1/8) * ones_64
    a_folded = a_ac_proj + [[a_dc_scalar[0] * Fraction(1, 8) for _ in range(64)]]
    b_folded = [b_ac[o] + b_dc[o] for o in range(2)]
    z_folded = [sum(a_folded[r][j] * x[j] for j in range(64)) for r in range(3)]
    y_folded = [sum(b_folded[o][r] * z_folded[r] for r in range(3)) for o in range(2)]
    require(y_unfolded == y_folded, "FWHT_FOLD_EXACT_Q", f"{y_unfolded} != {y_folded}")


# ---------------------------------------------------------------------------
# 3. Hygiene, AST Zero-Bare-Assert, WEIGHTS=0, and SHA256SUMS Checks
# ---------------------------------------------------------------------------
def verify_repo_hygiene() -> None:
    # WEIGHTS=0 check
    for p in STUDY_DIR.rglob("*"):
        if p.is_file():
            require(
                p.suffix.lower() not in FORBIDDEN_WEIGHT_EXTS,
                "WEIGHT_FILE_FORBIDDEN",
                f"found weight file {p.name}",
            )

    # Zero bare asserts across all Python files in study dir
    for py_path in sorted(STUDY_DIR.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            require(not isinstance(node, ast.Assert), "BARE_ASSERT_FOUND", f"{py_path.name}:{getattr(node, 'lineno', 0)}")

    # Zero host path or internal ID leaks in STUDY.md and sealed JSONs
    bad_pat = re.compile(
        r"/home/[a-zA-Z0-9_]+|/Users/[a-zA-Z0-9_]+|\bEXP-LPI|\bLPI61B|\bLPI60D|\bSOP-[0-9]+|\bCS-[0-9]+|\bTrack S[0-9]+|\bKG-[0-9]+|\bAUDIT-[0-9]+",
        re.IGNORECASE,
    )
    for txt_path in [
        STUDY_DIR / "STUDY.md",
        STUDY_DIR / "PREREG_SILIGOEDEL_V33.json",
        RECEIPTS_DIR / "v33_cloud_receipt.json",
        RECEIPTS_DIR / "lean_eval_80_report.json",
        RECEIPTS_DIR / "STAGE1_VERDICT.json",
    ]:
        m = bad_pat.search(txt_path.read_text(encoding="utf-8"))
        require(m is None, "HYGIENE_LEAK", f"{txt_path.name} matched {m.group(0) if m else ''}")


# ---------------------------------------------------------------------------
# 4. Receipt Integrity, Empirical Re-Verification & Causal Controls
# ---------------------------------------------------------------------------
def verify_receipts_and_claims() -> dict[str, Any]:
    prereg_path = STUDY_DIR / "PREREG_SILIGOEDEL_V33.json"
    require(sha256_file(prereg_path) == PREREG_SHA256, "PREREG_SHA_MISMATCH", "preregistration SHA changed")

    cloud = verify_sealed_json(RECEIPTS_DIR / "v33_cloud_receipt.json")
    eval80 = verify_sealed_json(RECEIPTS_DIR / "lean_eval_80_report.json")
    verdict = verify_sealed_json(RECEIPTS_DIR / "STAGE1_VERDICT.json")

    # Dataset disjointness
    ds = cloud["dataset_splits"]
    require(int(ds["numina"]["overlap_uuids"]) == 0, "LEAK_NUMINA_UUIDS", "numina overlap != 0")
    require(int(ds["pure_init_masked"]["overlap_record_ids"]) == 0, "LEAK_PURE_IDS", "pure_init record_id overlap != 0")
    require(
        int(ds["pure_init_masked"]["overlap_statement_signatures"]) == 0,
        "LEAK_PURE_SIGS",
        "pure_init statement signature overlap != 0",
    )

    # Bit-exact V3.2 Anchor reproduction
    pa = cloud["parent_anchor"]
    require(pa["anchor_probe_logits_sha256"] == V32_PUBLISHED_PROBE_SHA, "ANCHOR_PROBE_SHA", "Arm 0 probe SHA mismatch")
    require(pa["anchor_probe_matches_published_v32"] is True, "ANCHOR_MATCH_FLAG", "Arm 0 must match published V3.2")
    require(float(pa["archive_gib"]) < 8.0, "ARCHIVE_UNDER_8GIB", "archive must be < 8.0 GiB")

    groups = eval80["summary_by_group"]
    require(eval80["lean_version"] == "4.36.0", "LEAN_VERSION", "expected lean 4.36.0")
    require(eval80["use_leanchecker_fresh"] is True, "LEANCHECKER_FRESH", "must use leanchecker --fresh")
    require(eval80["axiom_mode"] == "pure_init", "AXIOM_MODE", "must use pure_init")
    require(int(eval80["total_axiom_violations"]) == 0, "AXIOM_VIOLATIONS", "axiom violations must be 0")
    require(int(eval80["total_candidates_graded"]) == 1280, "TOTAL_CANDS", "expected 1280 graded candidates")

    g0 = groups["Arm_V32_Anchor_Repro"]
    g1 = groups["Arm_V32_SNREM_USWS"]
    g2 = groups["Arm_V33_FWHT_DC_SleepReplay_K2"]
    g3 = groups["Arm_Null_MatchedCompute_K2"]

    require((g0["pass_at_1_count"], g0["pass_at_k_count"], g0["verified_attempts"]) == (19, 37, 73), "ARM0_NUMS", "Arm 0 mismatch")
    require((g1["pass_at_1_count"], g1["pass_at_k_count"], g1["verified_attempts"]) == (18, 41, 75), "ARM1_NUMS", "Arm 1 mismatch")
    require((g2["pass_at_1_count"], g2["pass_at_k_count"], g2["verified_attempts"]) == (26, 33, 81), "ARM2_NUMS", "Arm 2 mismatch")
    require((g3["pass_at_1_count"], g3["pass_at_k_count"], g3["verified_attempts"]) == (27, 33, 81), "ARM3_NUMS", "Arm 3 mismatch")

    # Exact McNemar and strict subset containment recomputed from record ID sets
    s0, s1, s2, s3 = (set(g["solved_record_ids"]) for g in (g0, g1, g2, g3))
    p1_0, p1_1, p1_2, p1_3 = (set(g["pass1_record_ids"]) for g in (g0, g1, g2, g3))

    require(s2.issubset(s1) and len(s1 - s2) == 8, "ARM2_SUBSET_ARM1", "Arm 2 must be strict 8-theorem subset of Arm 1")
    require(s3.issubset(s1) and len(s1 - s3) == 8, "ARM3_SUBSET_ARM1", "Arm 3 must be strict 8-theorem subset of Arm 1")
    require(exact_mcnemar_two_sided_p(len(s1 - s2), len(s2 - s1)) == 0.0078125, "MCN_ARM1_ARM2", "expected p=0.0078125")
    require(exact_mcnemar_two_sided_p(len(s1 - s3), len(s3 - s1)) == 0.0078125, "MCN_ARM1_ARM3", "expected p=0.0078125")
    require(exact_mcnemar_two_sided_p(len(s1 - s0), len(s0 - s1)) == 0.2890625, "MCN_ARM1_ARM0", "expected p=0.2890625")
    require(exact_mcnemar_two_sided_p(len(s2 - s3), len(s3 - s2)) == 1.0, "MCN_ARM2_ARM3", "expected p=1.0")
    require(len(p1_2 - p1_0) == 15 and len(p1_0 - p1_2) == 8, "ARM2_P1_DELTAS", "Arm 2 Pass@1 +15/-8")
    require(len(p1_3 - p1_0) == 15 and len(p1_0 - p1_3) == 7, "ARM3_P1_DELTAS", "Arm 3 Pass@1 +15/-7")

    # Exact Arm 1 causal rank ordering on validation controls
    sel = cloud["arm1_snrem_usws_selection"]
    base_val = float(sel["val_anchor_v32"]["nll"])
    cc = sel["causal_controls_at_selected"]
    nll_mlp = float(cc["usws_mlp"]["val_nll"])
    nll_bi = float(cc["bilateral_all_192"]["val_nll"])
    nll_null = float(cc["rand_spec_null_matched_frob"]["val_nll"])
    nll_attn = float(cc["usws_attn_reverse_hemisphere"]["val_nll"])
    require(
        nll_mlp < nll_bi < base_val < nll_null < nll_attn,
        "ARM1_CAUSAL_ORDER",
        f"expected USWS-MLP < Bilateral < Base < RandSpecNull < USWS-Attn, got {nll_mlp},{nll_bi},{base_val},{nll_null},{nll_attn}",
    )
    drift_mlp = float(cc["usws_mlp"]["sum_cal_drift_sq"])
    drift_null = float(cc["rand_spec_null_matched_frob"]["sum_cal_drift_sq"])
    require(abs(float(cc["usws_mlp"]["sum_pert_frob"]) - float(cc["rand_spec_null_matched_frob"]["sum_pert_frob"])) < 1e-6, "FROB_MATCH_ARM1", "Frobenius norm must match")
    require(drift_null / drift_mlp > 180.0, "DRIFT_RATIO_ARM1", f"expected >180x drift ratio, got {drift_null / drift_mlp}")
    require(float(cc["usws_mlp"]["max_variational_res_rel"]) < 1e-14, "VAR_RES_ARM1", "variational residual must be <1e-14")
    require(float(cc["usws_mlp"]["amgm_max_lhs_over_rhs"]) <= 1.0, "AMGM_ARM1", "AM-GM bound must be <=1.0")

    # Rollout diversity collapse verification
    div = verdict["rollout_diversity_diagnostics"]
    require(div["Arm_V33_FWHT_DC_SleepReplay_K2"]["mean_unique_raw_texts_per_4"] < div["Arm_V32_Anchor_Repro"]["mean_unique_raw_texts_per_4"], "DIV_COLLAPSE_A2", "Arm 2 diversity must be lower")
    require(div["Arm_Null_MatchedCompute_K2"]["mean_unique_raw_texts_per_4"] < div["Arm_V32_Anchor_Repro"]["mean_unique_raw_texts_per_4"], "DIV_COLLAPSE_A3", "Arm 3 diversity must be lower")

    # Schmitt audit non-zero telemetry + honest FP verification
    sch = verdict["schmitt_intervention_audit"]
    require(sch["Arm_V32_Anchor_Repro"]["total_schmitt_interventions"] == 38, "SCH_A0", "Arm 0 Schmitt interventions=38")
    require(sch["Arm_V32_SNREM_USWS"]["total_schmitt_interventions"] == 36, "SCH_A1", "Arm 1 Schmitt interventions=36")
    require(sch["Arm_V33_FWHT_DC_SleepReplay_K2"]["total_schmitt_interventions"] == 116, "SCH_A2", "Arm 2 Schmitt interventions=116")
    require(sch["Arm_Null_MatchedCompute_K2"]["total_schmitt_interventions"] == 91, "SCH_A3", "Arm 3 Schmitt interventions=91")

    # Cold reload parity == 0.0 for all 3 candidate arms
    for arm_name in ("Arm_V32_SNREM_USWS", "Arm_V33_FWHT_DC_SleepReplay_K2", "Arm_Null_MatchedCompute_K2"):
        cr = cloud["cold_reload_by_arm"][arm_name]
        require(cr["verified"] is True and float(cr["delta_max_abs"]) == 0.0, "COLD_RELOAD_ZERO", f"{arm_name} cold reload failed")

    # NVML 10 Hz telemetry + verbatim disclaimer
    for arm_name in ("Arm_V32_Anchor_Repro", "Arm_V32_SNREM_USWS", "Arm_V33_FWHT_DC_SleepReplay_K2", "Arm_Null_MatchedCompute_K2"):
        nv = cloud["arms"][arm_name]["nvml"]
        require(nv["nvml_available"] is True and int(nv["nvml_samples"]) > 7000, "NVML_SAMPLES", f"{arm_name} NVML missing")
        require(nv["energy_disclaimer"] == ENERGY_DISCLAIMER, "NVML_DISCLAIMER", f"{arm_name} disclaimer mismatch")

    # Honest preregistered release verdict
    dec = verdict["release_decision"]
    require(dec["decision"] == "PARTIAL_HOLD_V32_FLAGSHIP", "DECISION_LABEL", f"unexpected decision {dec['decision']}")
    require(dec["go_publish_hf"] is False and dec["winning_arm"] is None, "DECISION_HOLD", "must not promote")

    return {"cloud": cloud, "eval80": eval80, "verdict": verdict}


# ---------------------------------------------------------------------------
# 5. Twelve Fail-Closed Semantic Mutants
# ---------------------------------------------------------------------------
def _assert_raises(label: str, fn: Any) -> None:
    try:
        fn()
    except (StudyVerifyError, RuntimeError, ValueError):
        return
    raise StudyVerifyError(f"[MUTANT_ESCAPED] {label} did not fail closed")


def run_fail_closed_mutants(ctx: Mapping[str, Any]) -> int:
    if str(STUDY_DIR) not in sys.path:
        sys.path.insert(0, str(STUDY_DIR))
    from grade_v33_receipts import compute_schmitt_intervention_audit, evaluate_v33_promote_gates

    # M1: Tampered canonical SHA-256 on sealed receipt
    def _m1() -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = copy.deepcopy(ctx["verdict"])
            bad["eval80_total_axiom_violations"] = 1
            p = Path(td) / "tampered.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            verify_sealed_json(p)
    _assert_raises("M1_TAMPERED_RECEIPT_SHA", _m1)

    # M2: Tampered WT-NREM stationarity matrix
    _assert_raises("M2_WT_STATIONARITY_TAMPER", lambda: verify_wt_nrem_exact_q_oracle(tamper_stationarity=True))

    # M3: Tampered H_64 FWHT AC projection with DC leakage
    _assert_raises("M3_FWHT_DC_LEAK_TAMPER", lambda: verify_fwht64_dc_ac_exact_q_oracle(tamper_dc_leak=True))

    # Helper building a valid synthetic promoting arm for gate boundary mutants M4..M11
    def _eval_gate(
        *,
        p1: int = 24,
        p4: int = 42,
        att: int = 85,
        loops: int = 3,
        sch_fp: int = 0,
        ax: int = 0,
        cold_ok: bool = True,
        numina_nll: float = 1.020,
        bad_disc: bool = False,
    ) -> dict[str, Any]:
        c_rec = {
            "parent_anchor": {"archive_gib": 7.9215},
            "cold_reload_by_arm": {
                "Arm_V33_FWHT_DC_SleepReplay_K2": {"verified": cold_ok, "delta_max_abs": 0.0 if cold_ok else 1e-4}
            },
            "nll_by_arm": {
                "Arm_V33_FWHT_DC_SleepReplay_K2": {
                    "numina": {"nll": numina_nll},
                    "numina_masked": {"nll": 0.740},
                    "pure_init": {"nll": 0.930},
                    "pure_init_masked": {"nll": 0.340},
                }
            },
            "arms": {
                "Arm_V33_FWHT_DC_SleepReplay_K2": {
                    "nvml": {
                        "nvml_available": True,
                        "nvml_samples": 100,
                        "nvml_avg_power_w": 325.0,
                        "energy_j_per_tok": 2.5,
                        "energy_tok_per_j": 0.4,
                        "energy_wh_run": 70.0,
                        "energy_disclaimer": "bad" if bad_disc else ENERGY_DISCLAIMER,
                    }
                }
            },
        }
        ev = {
            "total_axiom_violations": ax,
            "summary_by_group": {
                "Arm_V32_Anchor_Repro": {
                    "pass_at_1_count": 19,
                    "pass_at_1_rate": 19 / 80,
                    "pass_at_k_count": 37,
                    "pass_at_k_rate": 37 / 80,
                    "verified_attempts": 73,
                    "tactic_loop_rejected_count": 4,
                    "tactic_loop_all_count": 4,
                    "pass1_record_ids": [f"r{i}" for i in range(19)],
                    "solved_record_ids": [f"r{i}" for i in range(37)],
                    "error_code_counts": {"OK": 73},
                },
                "Arm_V33_FWHT_DC_SleepReplay_K2": {
                    "pass_at_1_count": p1,
                    "pass_at_1_rate": p1 / 80,
                    "pass_at_k_count": p4,
                    "pass_at_k_rate": p4 / 80,
                    "verified_attempts": att,
                    "tactic_loop_rejected_count": loops,
                    "tactic_loop_all_count": loops,
                    "pass1_record_ids": [f"r{i}" for i in range(p1)],
                    "solved_record_ids": [f"r{i}" for i in range(p4)],
                    "error_code_counts": {"OK": att},
                },
            },
        }
        p6 = {"Arm_V33_FWHT_DC_SleepReplay_K2": {"passed": 4, "total": 6, "axiom_violations": 0}}
        sc = {"Arm_V33_FWHT_DC_SleepReplay_K2": {"schmitt_fp_disruptions_vs_anchor_solved": sch_fp}}
        return evaluate_v33_promote_gates(cloud_receipt=c_rec, eval80_summary=ev, p6_graded=p6, schmitt_audit=sc)

    # Positive control must promote
    require(_eval_gate()["go_publish_hf"] is True, "MUTANT_POS_CTRL", "valid arm must promote")

    # M4..M11: Each single-axis violation MUST block promotion
    mutants = [
        ("M4_PASS4_BELOW_41", {"p4": 40}),
        ("M5_VERIFIED_BELOW_80", {"att": 79}),
        ("M6_LOOPS_ABOVE_4", {"loops": 5}),
        ("M7_SCHMITT_FP_NONZERO", {"sch_fp": 1}),
        ("M8_AXIOM_VIOLATION", {"ax": 1}),
        ("M9_COLD_RELOAD_DRIFT", {"cold_ok": False}),
        ("M10_NLL_REGRESSION", {"numina_nll": 1.031}),
        ("M11_NVML_DISCLAIMER_TAMPER", {"bad_disc": True}),
    ]
    for label, kw in mutants:
        res = _eval_gate(**kw)
        require(res["go_publish_hf"] is False, label, f"{label} escaped promote gate")

    # M12: Schmitt audit schema regression guard (must parse n_interventions & n_latches)
    with tempfile.TemporaryDirectory() as td:
        p0 = Path(td) / "a0.jsonl"
        p1 = Path(td) / "a1.jsonl"
        p0.write_text(json.dumps({"record_id": "x1", "sample_idx": 0, "schmitt": {"n_interventions": 0, "n_latches": 0}}) + "\n", encoding="utf-8")
        p1.write_text(json.dumps({"record_id": "x1", "sample_idx": 0, "schmitt": {"n_interventions": 7, "n_latches": 2}}) + "\n", encoding="utf-8")
        aud = compute_schmitt_intervention_audit(
            {"Arm_V32_Anchor_Repro": p0, "Arm_V32_SNREM_USWS": p1},
            {"summary_by_group": {"Arm_V32_Anchor_Repro": {"solved_record_ids": ["x1"]}, "Arm_V32_SNREM_USWS": {"solved_record_ids": []}}},
        )
        require(aud["Arm_V32_SNREM_USWS"]["total_schmitt_interventions"] == 7, "M12_SCHMITT_IV", "n_interventions missed")
        require(aud["Arm_V32_SNREM_USWS"]["total_schmitt_latches"] == 2, "M12_SCHMITT_LAT", "n_latches missed")
        require(aud["Arm_V32_SNREM_USWS"]["schmitt_fp_disruptions_vs_anchor_solved"] == 1, "M12_SCHMITT_FP", "FP missed")

    return 12


def main() -> None:
    verify_repo_hygiene()
    verify_wt_nrem_exact_q_oracle(tamper_stationarity=False)
    verify_fwht64_dc_ac_exact_q_oracle(tamper_dc_leak=False)
    ctx = verify_receipts_and_claims()
    n_mutants = run_fail_closed_mutants(ctx)
    print(
        f"SILIGOEDEL_V33_STUDY_CPU_VERIFY_OK "
        f"(hygiene=CLEAN, wt_q=EXACT, fwht64_q=EXACT, mcnemar_subset=EXACT_P_0.0078125, "
        f"decision=PARTIAL_HOLD_V32_FLAGSHIP, mutants={n_mutants}/{n_mutants})"
    )


if __name__ == "__main__":
    main()
