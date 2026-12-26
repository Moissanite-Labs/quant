#!/usr/bin/env python3
"""Fail-closed verifier for TARGETS_AND_BUDGETS.json in the apple-silicon-handoff directory.

Validates schema completeness, memory headroom on 32 GB and 64 GB Metal budgets,
and internal consistency of every target entry. Pure standard library.
Contains zero bare assert statements: every check is an explicit comparison
that sets a failure flag and prints a deterministic line.

Output is byte-identical across python3 -I -B, python3 -I -O -B and
python3 -I -B -W error because no randomness, no timestamps and no
environment-dependent formatting is used.

Exit status 0 only when every check passes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

GIB = 1073741824

REQUIRED_TARGET_KEYS = {
    "id", "base_repo", "params_total", "license", "stock_runtime", "targets",
}

REQUIRED_TIER_KEYS = {
    "tier", "device", "max_uniform_bpw_4k", "max_uniform_bpw_32k",
    "kill_gates",
}

REQUIRED_KILL_GATE_KEYS = {"max_peak_gib", "custom_loader_allowed"}

DEVICE_BUDGET_GIB = {
    "m1_max_32gb": 24.0,
    "m1_max_64gb": 48.0,
}


def fail(msg: str, failures: list[str]) -> None:
    failures.append(msg)


def check_manifest(data: dict) -> list[str]:
    failures: list[str] = []

    if not isinstance(data, dict):
        fail("top-level JSON is not an object", failures)
        return failures

    if data.get("schema_version") != "1.0":
        fail("schema_version must be 1.0", failures)

    hw = data.get("hardware")
    if not isinstance(hw, dict):
        fail("hardware block missing or not an object", failures)
    else:
        for dev in ("m1_max_32gb", "m1_max_64gb"):
            entry = hw.get(dev)
            if not isinstance(entry, dict):
                fail(f"hardware.{dev} missing", failures)
                continue
            budget = entry.get("safe_wired_budget_gib")
            if not isinstance(budget, (int, float)) or budget <= 0:
                fail(f"hardware.{dev}.safe_wired_budget_gib must be positive", failures)
            elif abs(budget - DEVICE_BUDGET_GIB[dev]) > 0.001:
                fail(
                    f"hardware.{dev}.safe_wired_budget_gib={budget} "
                    f"does not match expected {DEVICE_BUDGET_GIB[dev]}",
                    failures,
                )

    targets = data.get("targets")
    if not isinstance(targets, list) or not targets:
        fail("targets must be a non-empty list", failures)
        return failures

    seen_ids: set[str] = set()
    for idx, target in enumerate(targets):
        tag = f"targets[{idx}]"
        if not isinstance(target, dict):
            fail(f"{tag} is not an object", failures)
            continue

        for key in REQUIRED_TARGET_KEYS:
            if key not in target:
                fail(f"{tag} missing required key {key!r}", failures)

        tid = target.get("id")
        if not isinstance(tid, str) or not tid:
            fail(f"{tag}.id must be a non-empty string", failures)
        elif tid in seen_ids:
            fail(f"duplicate target id {tid!r}", failures)
        else:
            seen_ids.add(tid)

        params = target.get("params_total")
        if not isinstance(params, (int, float)) or params <= 0:
            fail(f"{tag}.params_total must be a positive number", failures)

        tiers = target.get("targets")
        if not isinstance(tiers, list) or not tiers:
            fail(f"{tag}.targets must be a non-empty list", failures)
            continue

        for tidx, tier in enumerate(tiers):
            ttag = f"{tag}.targets[{tidx}]"
            if not isinstance(tier, dict):
                fail(f"{ttag} is not an object", failures)
                continue

            for key in REQUIRED_TIER_KEYS:
                if key not in tier:
                    fail(f"{ttag} missing required key {key!r}", failures)

            device = tier.get("device")
            if device not in DEVICE_BUDGET_GIB:
                fail(f"{ttag}.device {device!r} not in known devices", failures)
                continue

            for bp_key in ("max_uniform_bpw_4k", "max_uniform_bpw_32k"):
                bp = tier.get(bp_key)
                if not isinstance(bp, (int, float)) or bp <= 0:
                    fail(f"{ttag}.{bp_key} must be a positive number", failures)

            kg = tier.get("kill_gates")
            if not isinstance(kg, dict):
                fail(f"{ttag}.kill_gates must be an object", failures)
                continue
            for key in REQUIRED_KILL_GATE_KEYS:
                if key not in kg:
                    fail(f"{ttag}.kill_gates missing {key!r}", failures)

            max_peak = kg.get("max_peak_gib")
            if isinstance(max_peak, (int, float)):
                budget = DEVICE_BUDGET_GIB[device]
                if max_peak > budget:
                    fail(
                        f"{ttag}.kill_gates.max_peak_gib={max_peak} exceeds "
                        f"device budget {budget} GiB",
                        failures,
                    )
            elif max_peak is not None:
                fail(f"{ttag}.kill_gates.max_peak_gib must be numeric", failures)

            cl = kg.get("custom_loader_allowed")
            if not isinstance(cl, bool):
                fail(f"{ttag}.kill_gates.custom_loader_allowed must be boolean", failures)
            elif cl is True:
                fail(
                    f"{ttag}.kill_gates.custom_loader_allowed must be false "
                    f"for a stock drop-in handoff",
                    failures,
                )

            # Headroom check on expected peaks when present.
            for peak_key in ("expected_peak_gib_4k", "expected_peak_gib_32k_q4_kv"):
                peak = tier.get(peak_key)
                if isinstance(peak, (int, float)):
                    budget = DEVICE_BUDGET_GIB[device]
                    if peak >= budget:
                        fail(
                            f"{ttag}.{peak_key}={peak} GiB leaves no headroom "
                            f"inside {budget} GiB budget",
                            failures,
                        )

    rr = data.get("release_rules")
    if not isinstance(rr, dict):
        fail("release_rules block missing", failures)
    else:
        tiers = rr.get("tiers")
        if not isinstance(tiers, list) or len(tiers) != 3:
            fail("release_rules.tiers must list exactly 3 tiers", failures)
        if rr.get("custom_loader_allowed") is not False:
            fail("release_rules.custom_loader_allowed must be false", failures)
        if rr.get("stock_only") is not True:
            fail("release_rules.stock_only must be true", failures)

    return failures


def main() -> int:
    here = Path(__file__).resolve().parent
    manifest_path = here / "TARGETS_AND_BUDGETS.json"

    print("apple-silicon-handoff manifest verification")
    print(f"manifest: {manifest_path.name}")

    if not manifest_path.is_file():
        print("FAIL: TARGETS_AND_BUDGETS.json not found")
        return 1

    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        print(f"FAIL: cannot parse manifest: {exc}")
        return 1

    failures = check_manifest(data)

    n_targets = len(data.get("targets", [])) if isinstance(data, dict) else 0
    n_tiers = sum(
        len(t.get("targets", []))
        for t in data.get("targets", [])
        if isinstance(t, dict) and isinstance(t.get("targets"), list)
    )

    print(f"targets: {n_targets}")
    print(f"tiers: {n_tiers}")

    if failures:
        print(f"FAIL: {len(failures)} problem(s)")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("PASS: schema complete, memory headroom positive, kill gates consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
