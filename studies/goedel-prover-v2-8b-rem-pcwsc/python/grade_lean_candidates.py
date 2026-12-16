#!/usr/bin/env python3
"""Exact Local Offline Lean 4.36.0 + `leanchecker --fresh` Proof Grader.

Zero GPU, zero PyTorch, <200 MiB RAM.
Grades every candidate proof strictly via `siligoedel-qwen4/sgq4_lean_verifier.py`
with `axiom_mode="pure_init"`, `use_leanchecker_fresh=True`, `allow_shaped_partial=False`
(literal `[]` axioms, zero `sorry`, zero `axiom`, zero `Classical`, zero heuristics).
Computes deterministic failure diagnostics (tactic-loop rate, Mathlib-tactic
hallucination rate, truncation rate) and can export compiler-rejected trajectories
for Stage D1 REM subspace extraction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCE_RE = re.compile(r"```(?:lean4|lean)?\s*\n(.*?)```", re.DOTALL)
MATHLIB_TACTIC_RE = re.compile(
    r"(?:^\s*import\s+(?:Mathlib|Aesop)\b|(?<![.\w])(?:ring|ring_nf|linarith|nlinarith|norm_num|positivity|aesop|field_simp|polyrith|nia|lra|tauto|abel|group)\b)",
    re.MULTILINE,
)
SORRY_AXIOM_RE = re.compile(r"(?<![.\w])(?:sorry|admit|axiom|native_decide|Classical)\b")


def require_ok(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[{code}] {msg}")


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_sealed_json(path: Path, payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    sha = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    body["receipt_sha256"] = sha
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return sha


def extract_lean_candidate(raw_text: str, theorem_name: str) -> str:
    """Deterministically unwrap thinking/markdown/context echo without altering the proof."""
    text = str(raw_text).replace("\r\n", "\n").replace("\r", "\n")
    text = THINK_CLOSED_RE.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    elif "<think>" in text:
        fences_in_think = FENCE_RE.findall(text)
        text = fences_in_think[-1] if fences_in_think else ""

    fences = FENCE_RE.findall(text)
    if fences:
        chosen = fences[-1]
        for blk in reversed(fences):
            if theorem_name and re.search(rf"\b{re.escape(theorem_name)}\b", blk):
                chosen = blk
                break
        text = chosen

    cleaned = text.strip()
    if not cleaned:
        return ""

    if theorem_name:
        decl_pat = re.compile(
            rf"(?:^|\n)[ \t]*((?:(?:private|protected)\s+)?(?:theorem|lemma)\s+{re.escape(theorem_name)}\b.*)",
            re.DOTALL,
        )
        m_decl = decl_pat.search(cleaned)
        if m_decl is not None:
            cleaned = m_decl.group(1).strip()

    if re.match(r"^by(?:\s|$)", cleaned):
        cleaned = ":= " + cleaned
    return cleaned


def detect_tactic_loop(raw_text: str, extracted: str) -> bool:
    """Detect degenerate consecutive line loops or short n-gram repetition cycles."""
    for blob in (extracted, raw_text):
        lines = [ln.strip() for ln in blob.splitlines() if ln.strip() and not ln.strip().startswith("--")]
        if len(lines) >= 4:
            run = 1
            for i in range(1, len(lines)):
                if lines[i] == lines[i - 1] and len(lines[i]) >= 4:
                    run += 1
                    if run >= 3:
                        return True
                else:
                    run = 1
            for period in (2, 3):
                if len(lines) >= 3 * period:
                    for i in range(0, len(lines) - 3 * period + 1):
                        pat = lines[i : i + period]
                        if lines[i + period : i + 2 * period] == pat and lines[i + 2 * period : i + 3 * period] == pat:
                            if sum(len(x) for x in pat) >= 8:
                                return True
    if re.search(r"(.{6,60}?)\1{3,}", raw_text):
        return True
    return False


def detect_mathlib_hallucination(extracted: str, raw_text: str) -> bool:
    return bool(MATHLIB_TACTIC_RE.search(extracted or raw_text))


def detect_sorry_or_axiom(extracted: str) -> bool:
    return bool(SORRY_AXIOM_RE.search(extracted))


def resolve_sgq4_dir(sgq4_dir: Path | None) -> Path:
    if sgq4_dir is not None:
        return sgq4_dir.resolve()
    env_dir = os.environ.get("SGQ4_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    return (Path(__file__).resolve().parents[2] / "siligoedel-qwen4").resolve()


def grade_candidates(
    *,
    candidates_path: Path,
    split_name: str,
    group_key: str,
    report_out: Path,
    sgq4_dir: Path | None = None,
    export_failures_out: Path | None = None,
    lean_timeout_s: float = 20.0,
    leanchecker_timeout_s: float = 120.0,
) -> dict[str, Any]:
    resolved_sgq4 = resolve_sgq4_dir(sgq4_dir)
    require_ok(resolved_sgq4.is_dir(), "ERR_SGQ4_MISSING", f"Missing siligoedel-qwen4 dir: {resolved_sgq4}")
    if str(resolved_sgq4) not in sys.path:
        sys.path.insert(0, str(resolved_sgq4))

    from sgq4_common import load_strict_json_file, loads_strict_json
    from sgq4_dataset import materialize_record
    from sgq4_lean_verifier import SharedOleanPrefixCache, verify_proofs_batch

    t0 = time.monotonic()
    sgq4_data_dir = resolved_sgq4 / "data"
    split_file = sgq4_data_dir / f"{split_name}.jsonl"
    require_ok(split_file.is_file(), "ERR_SPLIT_MISSING", f"Missing split file: {split_file}")

    mod_sources = load_strict_json_file(sgq4_data_dir / "module_sources.json")
    rec_by_id: dict[str, dict[str, Any]] = {}
    for ln in split_file.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = materialize_record(loads_strict_json(ln), mod_sources)
            rec_by_id[str(rec["record_id"])] = rec

    raw_rows = [json.loads(ln) for ln in candidates_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    require_ok(len(raw_rows) > 0, "ERR_EMPTY_CANDS", f"Empty candidates file: {candidates_path}")

    needed_ids = sorted({str(r["record_id"]) for r in raw_rows})
    needed_recs: list[dict[str, Any]] = []
    for rid in needed_ids:
        require_ok(rid in rec_by_id, "ERR_REC_MISSING", f"record_id {rid} missing from {split_file.name}")
        needed_recs.append(rec_by_id[rid])

    extracted_list: list[str] = []
    unique_pairs: list[tuple[dict[str, Any], str]] = []
    unique_index: dict[tuple[str, str], int] = {}
    row_to_unique: list[int] = []
    for r in raw_rows:
        rid = str(r["record_id"])
        rec = rec_by_id[rid]
        ext = extract_lean_candidate(str(r.get("raw_text", "")), str(rec["theorem_name"]))
        extracted_list.append(ext)
        uk = (rid, ext)
        uidx = unique_index.get(uk)
        if uidx is None:
            uidx = len(unique_pairs)
            unique_index[uk] = uidx
            unique_pairs.append((rec, ext))
        row_to_unique.append(uidx)

    with SharedOleanPrefixCache(axiom_mode="pure_init") as prefix_cache:
        pfx_stats = prefix_cache.build_from_records(
            needed_recs,
            workers=1,
            lean_timeout_s=max(20.0, float(lean_timeout_s)),
        )
        unique_verdicts, dl_stopped = verify_proofs_batch(
            unique_pairs,
            axiom_mode="pure_init",
            submission_mode="auto",
            unwrap_markdown=True,
            use_leanchecker_fresh=True,
            allow_shaped_partial=False,
            prefix_cache=prefix_cache,
            verify_workers=1,
            lean_threads=1,
            lean_timeout_s=float(lean_timeout_s),
            leanchecker_timeout_s=float(leanchecker_timeout_s),
        )

    require_ok(not dl_stopped, "ERR_DEADLINE_STOPPED", "Verification hit deadline unexpectedly")
    require_ok(len(unique_verdicts) == len(unique_pairs), "ERR_VERDICT_LEN", "Verdict count mismatch")
    verdicts = [unique_verdicts[uidx] for uidx in row_to_unique]

    groups: dict[str, list[dict[str, Any]]] = {}
    failure_trajectories: list[dict[str, Any]] = []
    verified_proof_items: list[dict[str, Any]] = []
    total_axiom_violations = 0

    for row, ext, ver in zip(raw_rows, extracted_list, verdicts, strict=True):
        gk = str(row.get(group_key, "default"))
        ok = bool(ver.get("verified") is True and ver.get("leanchecker_fresh_ok") is True and ver.get("axiom_ok") is True)
        err_code = str(ver.get("error_code", "UNKNOWN"))
        if (
            err_code == "ERR_FORBIDDEN_AXIOM"
            or (ver.get("verified") is True and ver.get("axiom_ok") is not True)
            or (ver.get("lean_ok") is True and ver.get("axiom_ok") is False)
        ):
            total_axiom_violations += 1
        raw_txt = str(row.get("raw_text", ""))
        loop_flag = detect_tactic_loop(raw_txt, ext)
        mathlib_flag = detect_mathlib_hallucination(ext, raw_txt)
        sorry_flag = detect_sorry_or_axiom(ext)
        trunc_flag = bool(row.get("truncated", False))

        entry = {
            "record_id": str(row["record_id"]),
            "module_id": str(row.get("module_id", "")),
            "theorem_name": str(row.get("theorem_name", "")),
            "sample_index": int(row.get("sample_index", 0)),
            "greedy": bool(row.get("greedy", False)),
            "verified": ok,
            "leanchecker_fresh_ok": bool(ver.get("leanchecker_fresh_ok") is True),
            "axiom_ok": bool(ver.get("axiom_ok") is True),
            "error_code": err_code,
            "n_gen_tokens": int(row.get("n_gen_tokens", 0)),
            "truncated": trunc_flag,
            "tactic_loop": loop_flag,
            "mathlib_hallucination": mathlib_flag,
            "sorry_or_axiom": sorry_flag,
        }
        groups.setdefault(gk, []).append(entry)
        if ok:
            verified_proof_items.append(
                {
                    "group": gk,
                    "record_id": str(row["record_id"]),
                    "theorem_name": str(row.get("theorem_name", "")),
                    "sample_index": int(row.get("sample_index", 0)),
                    "proof_sha256": hashlib.sha256(ext.encode("utf-8")).hexdigest(),
                }
            )
        else:
            rec = rec_by_id[str(row["record_id"])]
            failure_trajectories.append(
                {
                    "group": gk,
                    "record_id": str(row["record_id"]),
                    "module_id": str(rec["module_id"]),
                    "theorem_name": str(rec["theorem_name"]),
                    "sample_index": int(row.get("sample_index", 0)),
                    "error_code": err_code,
                    "tactic_loop": loop_flag,
                    "mathlib_hallucination": mathlib_flag,
                    "truncated": trunc_flag,
                    "statement_signature": str(rec["statement_signature"]),
                    "raw_text": raw_txt,
                    "extracted_candidate": ext,
                }
            )

    summary_by_group: dict[str, Any] = {}
    for gk in sorted(groups.keys()):
        items = groups[gk]
        by_rec: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            by_rec.setdefault(it["record_id"], []).append(it)
        n_theorems = len(by_rec)
        n_attempts = len(items)
        pass1_solved = sum(
            1 for rlist in by_rec.values() if any(x["sample_index"] == 0 and x["verified"] for x in rlist)
        )
        passk_solved = sum(1 for rlist in by_rec.values() if any(x["verified"] for x in rlist))
        verified_attempts = sum(1 for x in items if x["verified"])
        rejected_attempts = n_attempts - verified_attempts
        loop_cnt = sum(1 for x in items if (not x["verified"]) and x["tactic_loop"])
        mathlib_cnt = sum(1 for x in items if (not x["verified"]) and x["mathlib_hallucination"])
        trunc_cnt = sum(1 for x in items if (not x["verified"]) and x["truncated"])
        sorry_cnt = sum(1 for x in items if (not x["verified"]) and x["sorry_or_axiom"])
        loop_all_cnt = sum(1 for x in items if x["tactic_loop"])
        err_counts = Counter(x["error_code"] for x in items)

        by_mod: dict[str, dict[str, int]] = {}
        for rid, rlist in by_rec.items():
            mid = rlist[0]["module_id"]
            st = by_mod.setdefault(mid, {"total": 0, "pass1": 0, "passk": 0})
            st["total"] += 1
            if any(x["sample_index"] == 0 and x["verified"] for x in rlist):
                st["pass1"] += 1
            if any(x["verified"] for x in rlist):
                st["passk"] += 1

        summary_by_group[gk] = {
            "n_theorems": n_theorems,
            "n_attempts": n_attempts,
            "k_per_theorem": round(n_attempts / max(n_theorems, 1), 2),
            "pass_at_1_count": pass1_solved,
            "pass_at_1_rate": round(pass1_solved / max(n_theorems, 1), 6),
            "pass_at_k_count": passk_solved,
            "pass_at_k_rate": round(passk_solved / max(n_theorems, 1), 6),
            "verified_attempts": verified_attempts,
            "attempt_pass_rate": round(verified_attempts / max(n_attempts, 1), 6),
            "compiler_rejected_count": rejected_attempts,
            "compiler_rejected_rate": round(rejected_attempts / max(n_attempts, 1), 6),
            "tactic_loop_rejected_count": loop_cnt,
            "tactic_loop_rejected_rate": round(loop_cnt / max(n_attempts, 1), 6),
            "tactic_loop_all_count": loop_all_cnt,
            "mathlib_hallucination_rejected_count": mathlib_cnt,
            "mathlib_hallucination_rejected_rate": round(mathlib_cnt / max(n_attempts, 1), 6),
            "truncated_rejected_count": trunc_cnt,
            "truncated_rejected_rate": round(trunc_cnt / max(n_attempts, 1), 6),
            "sorry_or_axiom_rejected_count": sorry_cnt,
            "mean_gen_tokens": round(sum(x["n_gen_tokens"] for x in items) / max(n_attempts, 1), 2),
            "error_code_counts": dict(sorted(err_counts.items())),
            "solved_record_ids": sorted(rid for rid, rlist in by_rec.items() if any(x["verified"] for x in rlist)),
            "pass1_record_ids": sorted(
                rid for rid, rlist in by_rec.items() if any(x["sample_index"] == 0 and x["verified"] for x in rlist)
            ),
            "by_module": dict(sorted(by_mod.items())),
        }

    all_by_rec: dict[str, list[dict[str, Any]]] = {}
    for items in groups.values():
        for it in items:
            all_by_rec.setdefault(it["record_id"], []).append(it)
    union_solved = sum(1 for rlist in all_by_rec.values() if any(x["verified"] for x in rlist))

    failures_sha = ""
    if export_failures_out is not None:
        export_failures_out.parent.mkdir(parents=True, exist_ok=True)
        ftxt = "\n".join(json.dumps(x, sort_keys=True, ensure_ascii=False) for x in failure_trajectories) + "\n"
        export_failures_out.write_text(ftxt, encoding="utf-8")
        failures_sha = hashlib.sha256(ftxt.encode("utf-8")).hexdigest()

    cand_sha = hashlib.sha256(candidates_path.read_bytes()).hexdigest()
    report = {
        "schema": "goedel_v2_8b_lean_grade_report.v1",
        "graded_utc": utc_now_iso(),
        "candidates_file": str(candidates_path.name),
        "candidates_sha256": cand_sha,
        "split_name": split_name,
        "group_key": group_key,
        "lean_version": "4.36.0",
        "axiom_mode": "pure_init",
        "use_leanchecker_fresh": True,
        "total_candidates_graded": len(raw_rows),
        "unique_candidates_verified": len(unique_pairs),
        "total_verified_attempts": len(verified_proof_items),
        "total_axiom_violations": total_axiom_violations,
        "union_theorems_total": len(all_by_rec),
        "union_theorems_solved": union_solved,
        "union_pass_rate": round(union_solved / max(len(all_by_rec), 1), 6),
        "prefix_cache_stats": pfx_stats,
        "summary_by_group": summary_by_group,
        "verified_proofs_count": len(verified_proof_items),
        "verified_proofs_sha256": hashlib.sha256(
            canonical_json_bytes({"items": verified_proof_items})
        ).hexdigest(),
        "exported_failures_count": len(failure_trajectories) if export_failures_out is not None else 0,
        "exported_failures_sha256": failures_sha,
        "grading_wall_secs": round(time.monotonic() - t0, 2),
    }
    write_sealed_json(report_out, report)
    return report


def run_selftest() -> None:
    raw = "<think>let us prove foo</think>\n```lean4\nimport Mathlib\ntheorem foo (a : Nat) : a + 0 = a := by\n  rfl\n```"
    ext = extract_lean_candidate(raw, "foo")
    require_ok(ext.startswith("theorem foo"), "ERR_TEST_EXT", f"Bad ext: {ext!r}")
    require_ok(detect_tactic_loop("  simp\n  simp\n  simp\n  simp\n", ""), "ERR_TEST_LOOP", "Failed loop detect")
    require_ok(not detect_tactic_loop("  intro h\n  exact h\n", ""), "ERR_TEST_NOLOOP", "False loop positive")
    require_ok(detect_mathlib_hallucination("theorem x := by linarith", ""), "ERR_TEST_MATHLIB", "Failed mathlib detect")
    require_ok(not detect_mathlib_hallucination("theorem x := by omega", ""), "ERR_TEST_NOMATHLIB", "False mathlib positive")
    require_ok(detect_sorry_or_axiom("theorem x := by sorry"), "ERR_TEST_SORRY", "Failed sorry detect")
    require_ok(not detect_sorry_or_axiom("theorem x := by rfl"), "ERR_TEST_NOSORRY", "False sorry positive")
    print("GRADER_SELFTEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--sgq4-dir", type=Path, default=None)
    ap.add_argument("--candidates", type=Path)
    ap.add_argument("--split-name", type=str, choices=["val", "test_pure_init", "train"])
    ap.add_argument("--group-key", type=str, default="mode")
    ap.add_argument("--report-out", type=Path)
    ap.add_argument("--export-failures-out", type=Path, default=None)
    ap.add_argument("--lean-timeout-s", type=float, default=20.0)
    ap.add_argument("--leanchecker-timeout-s", type=float, default=120.0)
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    require_ok(args.candidates is not None and args.candidates.is_file(), "ERR_ARGS", "Missing --candidates")
    require_ok(args.split_name is not None, "ERR_ARGS", "Missing --split-name")
    require_ok(args.report_out is not None, "ERR_ARGS", "Missing --report-out")

    rep = grade_candidates(
        candidates_path=args.candidates,
        split_name=args.split_name,
        group_key=args.group_key,
        report_out=args.report_out,
        sgq4_dir=args.sgq4_dir,
        export_failures_out=args.export_failures_out,
        lean_timeout_s=args.lean_timeout_s,
        leanchecker_timeout_s=args.leanchecker_timeout_s,
    )
    print(json.dumps({
        "total_candidates_graded": rep["total_candidates_graded"],
        "total_verified_attempts": rep["total_verified_attempts"],
        "total_axiom_violations": rep["total_axiom_violations"],
        "union_solved": f"{rep['union_theorems_solved']}/{rep['union_theorems_total']} ({rep['union_pass_rate']*100:.2f}%)",
        "summary_by_group": {
            k: {
                "pass@1": f"{v['pass_at_1_count']}/{v['n_theorems']} ({v['pass_at_1_rate']*100:.2f}%)",
                "pass@k": f"{v['pass_at_k_count']}/{v['n_theorems']} ({v['pass_at_k_rate']*100:.2f}%)",
                "attempt_pass": f"{v['verified_attempts']}/{v['n_attempts']} ({v['attempt_pass_rate']*100:.2f}%)",
                "tactic_loop_rej": v["tactic_loop_rejected_count"],
                "mathlib_rej": v["mathlib_hallucination_rejected_count"],
                "trunc_rej": v["truncated_rejected_count"],
                "mean_toks": v["mean_gen_tokens"],
            }
            for k, v in rep["summary_by_group"].items()
        },
        "grading_wall_secs": rep["grading_wall_secs"],
    }, indent=2))


if __name__ == "__main__":
    main()
