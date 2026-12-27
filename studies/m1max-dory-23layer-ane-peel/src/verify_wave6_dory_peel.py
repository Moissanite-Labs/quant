"""Hardened portable offline verifier for Wave-6/7 Dory-2.0-4B 23-Layer Live ANE Study.

Pure Python 3 stdlib (zero external packages; runs offline on Linux or macOS).
Zero bare assert statements, zero host-path leaks (dynamic prefix construction),
LF-only hygiene, strict binary/Mach-O/ELF/NUL rejection (even inside SHA256SUMS),
strict manifest completeness, full recomputation of every FP16 and LUT4 exact bound
(including exact signed E1/E3/E4 and exact nonnegative E2 rational bounds), exact
weight coordinate cross-hash, safe-spike counts, live ANE outputs vs FP64 references,
adaptive 2^p certificates, FP16/LUT4 accuracy regime bounds, all 24 energy aggregate
columns, strict positive GPU quiet gate (0 < gpu_avg_watts < 1.5), all summary JSON
non_down_proj_bounds / idle_smc / CPU-overhead fields, exact tile ane_ops (4/11/9) &
DRAM range, whole-line structural README.md parity across all 23 table rows and 20
numerical result lines, and a 27-case negative fault-injection self-test (--fault-test).

Byte-identical JSON output across:
  - python3 -I -B
  - python3 -I -O -B
  - python3 -I -B -W error
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import struct
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent

EXPECTED_MLP_LAYERS = [
    1, 3, 6, 8, 10, 13,
    15, 17, 20, 22, 24, 27, 29, 31, 34, 36,
    38, 40, 43, 45, 47, 49, 51,
]
EXPECTED_INPUT_NONLOOP_LAYERS = {1, 3, 6, 8, 10, 13}
EXPECTED_CROSSING_7_LAYERS = {1, 3, 6, 8, 10, 13, 36}
REP_LAYERS = {3, 27, 29, 38}
EXPECTED_ROLES = {
    3: "worst_input_nonloop",
    29: "median_core_loop4",
    27: "lightest_core_loop4",
    38: "output_nonloop",
}
EXPECTED_ENERGY_ARMS = {
    "fp16_unscaled_conv",
    "lut4_g64_out_unscaled_conv",
    "lut4_g64_out_global_alphaL_3op",
}
EXPECTED_FP16_EXP_B_ARMS = {
    "arm1_global_alphaL_host_unscale",
    "arm2_unpeeled_unscaled_p0",
    "arm3a_2ch_peel_mag_what_p0",
    "arm3b_2ch_peel_mag_origw_p0",
    "arm4_adaptive_2p_only_k0",
    "arm5a_adaptive_2p_plus_2ch_mag_origw",
    "arm5b_adaptive_2p_plus_2ch_err_origw",
}
EXPECTED_LUT4_EXP_B_ARMS = EXPECTED_FP16_EXP_B_ARMS | {"arm1b_global_alphaL_ingraph_fp16"}
ZERO_GAIN_ARMS = {
    "arm1_global_alphaL_host_unscale",
    "arm1b_global_alphaL_ingraph_fp16",
    "arm2_unpeeled_unscaled_p0",
    "arm3a_2ch_peel_mag_what_p0",
    "arm3b_2ch_peel_mag_origw_p0",
}
ARM_META: dict[str, tuple[str, int, str, int]] = {
    "arm1_global_alphaL_host_unscale": ("host_fp64", 0, "none", 0),
    "arm1b_global_alphaL_ingraph_fp16": ("ingraph_fp16", 0, "none", 0),
    "arm2_unpeeled_unscaled_p0": ("none", 0, "none", 0),
    "arm3a_2ch_peel_mag_what_p0": ("none", 2, "w_hat", 0),
    "arm3b_2ch_peel_mag_origw_p0": ("none", 2, "orig_w", 256 * 3072 * 2),
    "arm4_adaptive_2p_only_k0": ("host_fp64", 0, "none", 192 * 2),
    "arm5a_adaptive_2p_plus_2ch_mag_origw": ("host_fp64", 2, "orig_w", 256 * 3072 * 2 + 192 * 2),
    "arm5b_adaptive_2p_plus_2ch_err_origw": ("host_fp64", 2, "orig_w", 256 * 3072 * 2 + 192 * 2),
}
EXPECTED_REGIMES = {"nonneg_relu2_2spike_bulk24", "signed_2spike_smallbulk"}
EXPECTED_NON_DOWN_SPEC = {
    "post_rmsnorm": (
        202,
        "model.layers.0.mixer.out_proj.weight",
        3072,
        0,
        [
            "model.layers.0.mixer.out_proj.weight",
            "model.layers.2.mixer.out_proj.weight",
            "model.layers.7.mixer.out_proj.weight",
        ],
    ),
    "attention_o_proj": (
        6,
        "model.layers.12.mixer.o_proj.weight",
        3072,
        0,
        ["model.layers.12.mixer.o_proj.weight"],
    ),
    "loop_conditioning": (
        228,
        "model.layers.37.loop_conditioning.down_proj.weight",
        3072,
        0,
        [],
    ),
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
U32_LIST_RE = re.compile(r"^0x[0-9a-f]{8}(,0x[0-9a-f]{8}){3}$")
BINARY_MAGICS = (
    b"\xcf\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xce",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
    b"\x7fELF",
)
RNA_DRIFT = Fraction(12288, 1 << 17)  # exact 3/32 = 0.09375


def _add(checks: list[dict[str, Any]], name: str, ok: bool, detail: str) -> None:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _finite_float(val: Any) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"invalid float: {val!r}")
    s = str(val).strip()
    if not s:
        raise ValueError("empty float")
    x = float(s)
    if not math.isfinite(x):
        raise ValueError(f"non-finite float: {val!r}")
    return x


def _exact_int(val: Any) -> int:
    if val is None or isinstance(val, bool):
        raise ValueError(f"invalid int: {val!r}")
    if isinstance(val, float):
        raise ValueError(f"float passed as int: {val!r}")
    s = str(val).strip()
    if not s:
        raise ValueError("empty int")
    return int(s)


def _zone_for_layer(layer_idx: int) -> str:
    if layer_idx <= 13:
        return "input_nonloop"
    if layer_idx <= 36:
        return "core_loop4"
    return "output_nonloop"


def _f64_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(val)))[0]


def _f16_bits_to_f64(u16: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", u16))[0])


def _f16_hex(val: float) -> str:
    return f"0x{_f64_to_f16_bits(val):04x}"


def _f16_bits_to_fraction(u16: int) -> Fraction:
    sign = -1 if (u16 & 0x8000) else 1
    exp = (u16 >> 10) & 0x1F
    mant = u16 & 0x03FF
    if exp == 0:
        return Fraction(sign * mant, 1 << 24)
    if exp == 31:
        raise ValueError(f"non-finite f16 bits: 0x{u16:04x}")
    shift = exp - 25
    val = (1024 + mant) * sign
    return Fraction(val << shift, 1) if shift >= 0 else Fraction(val, 1 << (-shift))


def _choose_layer_alpha_u16(w_l1_exact: Fraction) -> int:
    limit = Fraction(32767, 1)
    approx = float((limit - RNA_DRIFT) / (w_l1_exact * 160))
    u = _f64_to_f16_bits(min(approx, 1.0))

    def is_safe(u_cand: int) -> bool:
        if u_cand <= 0 or u_cand >= 0x3C00:
            return False
        a_f64 = _f16_bits_to_f64(u_cand)
        x_sc_u16 = _f64_to_f16_bits(160.0 * a_f64)
        return (w_l1_exact * _f16_bits_to_fraction(x_sc_u16) + RNA_DRIFT) <= limit

    while u > 1 and not is_safe(u):
        u -= 1
    while u + 1 < 0x3C00 and is_safe(u + 1):
        u += 1
    return u


def _certify_p_exact(b_p: float, x_inf: float, p_cap: int) -> int:
    p = 0
    while p < p_cap:
        g_next = float(1 << (p + 1))
        if (g_next * b_p + float(RNA_DRIFT)) < 32768.0 and (g_next * x_inf) <= 65504.0:
            p += 1
        else:
            break
    return p


def _coord_sha256(rows23: list[dict[str, str]]) -> str:
    payload = "\n".join(
        f"{_exact_int(r['layer'])},{_exact_int(r['worst_row_idx'])},{_exact_int(r['nonneg_worst_row_idx'])},"
        f"{_exact_int(r['w_hat_worst_row_idx'])},{_exact_int(r['top2_col0'])},{_exact_int(r['top2_col1'])}"
        for r in rows23
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_part_e_exact(root: Path, checks: list[dict[str, Any]]) -> None:
    data_dir = root / "data"
    alpha_slice = _f16_bits_to_fraction(0x3AD1)
    alpha_slice_amp_f16 = Fraction(1091, 8)
    sidecar_static_bytes = 23 * 2 * 3072 * 2
    lmax_bytes = 23 * 192 * 2
    full_group_bytes = 23 * 3072 * 192 * 2
    sidecar_256_bytes = 256 * 3072 * 2
    packed_18mb_bytes = 3072 * 12288 // 2
    exact_ok = (
        RNA_DRIFT == Fraction(3, 32)
        and alpha_slice == Fraction(1745, 2048)
        and alpha_slice_amp_f16 == Fraction(1091, 8)
        and sidecar_static_bytes == 282624
        and lmax_bytes == 8832
        and full_group_bytes == 27131904
        and sidecar_256_bytes == 1572864
        and packed_18mb_bytes == 18874368
    )
    _add(
        checks,
        "part_e_q15_16_and_memory_identities",
        exact_ok,
        f"rna={RNA_DRIFT}, alpha_0x3ad1={alpha_slice}, sidecar256={sidecar_256_bytes}B, packed={packed_18mb_bytes}B",
    )

    p23 = data_dir / "dory_23layer_exact_and_live_ane.csv"
    if not p23.is_file():
        _add(checks, "part_e_all23_exact_rational_bounds", False, "missing dory_23layer_exact_and_live_ane.csv")
        return
    try:
        rows = _read_csv(p23)
        layers = [_exact_int(r["layer"]) for r in rows]
        if layers != EXPECTED_MLP_LAYERS or len(set(layers)) != 23:
            _add(checks, "part_e_all23_exact_rational_bounds", False, f"unexpected/duplicate layers: {len(rows)}")
            return
        rat_ok = True
        bad_reasons: list[str] = []
        over_160 = over_160_peel2 = over_160_lut4 = over_160_peel2_lut4 = 0
        over_u2_fp16 = over_u2_lut4 = over_24 = over_24_lut4 = over_al = 0
        nn_fp16_set: set[int] = set()
        wr_nn_fp16_set: set[int] = set()
        nn_lut4_set: set[int] = set()
        slice_set: set[int] = set()

        for r in rows:
            l_idx = _exact_int(r["layer"])
            if r["zone"] != _zone_for_layer(l_idx):
                rat_ok = False
                bad_reasons.append(f"L{l_idx}:zone")
            wr = _exact_int(r["worst_row_idx"])
            nn_wr = _exact_int(r["nonneg_worst_row_idx"])
            wh_wr = _exact_int(r["w_hat_worst_row_idx"])
            c0 = _exact_int(r["top2_col0"])
            c1 = _exact_int(r["top2_col1"])
            if not (0 <= wr < 3072 and 0 <= nn_wr < 3072 and 0 <= wh_wr < 3072 and 0 <= c0 < 12288 and 0 <= c1 < 12288 and c0 != c1):
                rat_ok = False
                bad_reasons.append(f"L{l_idx}:indices")
            if abs(_finite_float(r["rna_drift_k12288"]) - float(RNA_DRIFT)) > 1e-12:
                rat_ok = False
                bad_reasons.append(f"L{l_idx}:rna")

            # Exact FP16 rational reconstruction (signed + exact nonnegative E2!)
            num = _exact_int(r["w_l1_worst_exact_num"])
            den = _exact_int(r["w_l1_worst_exact_den"])
            nn_num = _exact_int(r["nonneg_l1_exact_num"])
            nn_den = _exact_int(r["nonneg_l1_exact_den"])
            wr_nn_num = _exact_int(r["wr_nonneg_l1_exact_num"])
            wr_nn_den = _exact_int(r["wr_nonneg_l1_exact_den"])
            if min(num, den, nn_num, nn_den, wr_nn_num, wr_nn_den) <= 0:
                rat_ok = False
                bad_reasons.append(f"L{l_idx}:fp16_numden")
                continue
            w_q = Fraction(num, den)
            nn_q = Fraction(nn_num, nn_den)
            wr_nn_q = Fraction(wr_nn_num, wr_nn_den)
            w_f = float(w_q)
            w_med = _finite_float(r["w_l1_med_f16"])
            w_max = _finite_float(r["w_abs_max"])
            t2 = _finite_float(r["top2_w_l1_sum"])
            if not (100.0 < w_f < 1000.0 and 50.0 < w_med < w_f and 0.0 < w_max < w_f and 0.0 < t2 <= 2.0 * w_max + 1e-5):
                rat_ok = False
                bad_reasons.append(f"L{l_idx}:fp16_norms")

            s160 = w_q * 160 + RNA_DRIFT
            s24 = w_q * 24 + RNA_DRIFT
            s_nn_160_exp = nn_q * 160 + RNA_DRIFT
            wr_nn_160_exp = wr_nn_q * 160 + RNA_DRIFT
            s_slice_unr = w_q * 160 * alpha_slice + RNA_DRIFT
            s_slice_f16 = w_q * alpha_slice_amp_f16 + RNA_DRIFT
            a_max_star_exp = float((Fraction(32768, 1) - RNA_DRIFT) / w_q)
            w_m_q = _f16_bits_to_fraction(_f64_to_f16_bits(w_max) & 0x7FFF)
            k_exp_fp16 = int(math.floor(float((Fraction(32768, 1) - RNA_DRIFT - w_q * 24) / (w_m_q * 136))))

            s160_p2 = _finite_float(r["s_l1_a160_best2_peel_with_rna"])
            u2_wr = _finite_float(r["s_l1_unpeeled_2spike160_bulk24_wr_exact"])
            u2_coarse = _finite_float(r["s_l1_unpeeled_2spike160_bulk24_coarse_fp16"])
            k_fp16 = _exact_int(r["k_max_safe_160_spikes_fp16"])
            nn_fp16 = _finite_float(r["s_l1_nonneg_160_fp16"])
            wr_nn_fp16 = _finite_float(r["wr_s_l1_nonneg_160_fp16"])
            if r["nonneg_dom_sign"] not in ("pos", "neg") or r["wr_nonneg_dom_sign"] not in ("pos", "neg"):
                rat_ok = False
                bad_reasons.append(f"L{l_idx}:nn_sign")

            if (
                abs(w_f - _finite_float(r["w_l1_worst_f16"])) > 1e-5
                or abs(float(s160) - _finite_float(r["s_l1_a160_with_rna"])) > 1e-3
                or abs((w_f - t2) * 160.0 + float(RNA_DRIFT) - s160_p2) > 2e-2
                or abs(float(s_nn_160_exp) - nn_fp16) > 1e-3
                or abs(float(wr_nn_160_exp) - wr_nn_fp16) > 1e-3
                or not (0.5 * float(s160) <= wr_nn_fp16 <= nn_fp16 + 1e-3 <= float(s160) + 1e-3)
                or abs(w_f * 24.0 + t2 * 136.0 + float(RNA_DRIFT) - u2_wr) > 2e-2
                or abs(w_f * 24.0 + w_max * 272.0 + float(RNA_DRIFT) - u2_coarse) > 2e-2
                or k_fp16 != k_exp_fp16
                or abs(a_max_star_exp - _finite_float(r["a_max_star"])) > 1e-3
                or r["alpha_slice_hex"] != "0x3ad1"
                or abs(float(s_slice_unr) - _finite_float(r["s_l1_alpha_slice_unrounded"])) > 1e-3
                or abs(float(s_slice_f16) - _finite_float(r["s_l1_alpha_slice_fp16_amp"])) > 1e-3
                or abs(float(s24) - _finite_float(r["s_l1_peel24_with_rna"])) > 1e-3
                or abs(float(s160 / s24) - _finite_float(r["peel24_ratio_vs_a160"])) > 1e-5
                or abs((32768.0 / float(s24)) - _finite_float(r["peel24_headroom_to_32768"])) > 1e-3
            ):
                rat_ok = False
                bad_reasons.append(f"L{l_idx}:fp16_bounds")

            # Exact alpha_L recomputation
            al_u16_exp = _choose_layer_alpha_u16(w_q)
            al_hex_exp = f"0x{al_u16_exp:04x}"
            al_f64_exp = _f16_bits_to_f64(al_u16_exp)
            x_sc_u16 = _f64_to_f16_bits(160.0 * al_f64_exp)
            s_layer_exp = float(w_q * _f16_bits_to_fraction(x_sc_u16) + RNA_DRIFT)
            s_layer_csv = _finite_float(r["s_l1_alpha_layer_with_rna"])
            if (
                r["alpha_layer_hex"] != al_hex_exp
                or abs(al_f64_exp - _finite_float(r["alpha_layer_f64"])) > 1e-5
                or abs(s_layer_exp - s_layer_csv) > 1e-3
                or s_layer_csv > 32767.0
            ):
                rat_ok = False
                bad_reasons.append(f"L{l_idx}:alpha_layer")

            # Exact LUT4 rational reconstruction (signed + exact nonnegative E2!)
            wh_num = _exact_int(r["w_hat_l1_exact_num"])
            wh_den = _exact_int(r["w_hat_l1_exact_den"])
            wh_nn_num = _exact_int(r["w_hat_nonneg_l1_exact_num"])
            wh_nn_den = _exact_int(r["w_hat_nonneg_l1_exact_den"])
            if min(wh_num, wh_den, wh_nn_num, wh_nn_den) <= 0:
                rat_ok = False
                bad_reasons.append(f"L{l_idx}:lut4_numden")
                continue
            wh_q = Fraction(wh_num, wh_den)
            wh_nn_q = Fraction(wh_nn_num, wh_nn_den)
            wh_f = float(wh_q)
            wh_max = _finite_float(r["w_hat_abs_max"])
            wh_t2 = _finite_float(r["w_hat_top2_w_l1_sum"])
            if not (100.0 < wh_f < 1000.0 and 0.0 < wh_max < wh_f and 0.0 < wh_t2 <= 2.0 * wh_max + 1e-5):
                rat_ok = False
                bad_reasons.append(f"L{l_idx}:lut4_norms")

            wh_s160 = wh_q * 160 + RNA_DRIFT
            wh_s24 = wh_q * 24 + RNA_DRIFT
            wh_nn_160_exp = wh_nn_q * 160 + RNA_DRIFT
            wh_m_q = _f16_bits_to_fraction(_f64_to_f16_bits(wh_max) & 0x7FFF)
            k_exp_lut4 = int(math.floor(float((Fraction(32768, 1) - RNA_DRIFT - wh_q * 24) / (wh_m_q * 136))))

            wh_s160_csv = _finite_float(r["s_l1_a160_lut4"])
            wh_s160_p2 = _finite_float(r["s_l1_a160_best2_peel_lut4"])
            nn_lut4 = _finite_float(r["s_l1_nonneg_160_lut4"])
            u2_lut4 = _finite_float(r["s_l1_unpeeled_2spike160_bulk24_coarse_lut4"])
            k_lut4 = _exact_int(r["k_max_safe_160_spikes_lut4"])
            wh_s24_csv = _finite_float(r["s_l1_peel24_lut4"])

            if (
                abs(wh_f - _finite_float(r["w_hat_l1_worst_f16"])) > 1e-5
                or abs(float(wh_s160) - wh_s160_csv) > 1e-3
                or abs((wh_f - wh_t2) * 160.0 + float(RNA_DRIFT) - wh_s160_p2) > 2e-2
                or abs(float(wh_nn_160_exp) - nn_lut4) > 1e-3
                or not (0.5 * float(wh_s160) <= nn_lut4 <= float(wh_s160) + 1e-3)
                or abs(wh_f * 24.0 + wh_max * 272.0 + float(RNA_DRIFT) - u2_lut4) > 2e-2
                or k_lut4 != k_exp_lut4
                or abs(float(wh_s24) - wh_s24_csv) > 1e-3
            ):
                rat_ok = False
                bad_reasons.append(f"L{l_idx}:lut4_bounds")

            if s160 >= 32768:
                over_160 += 1
            if s160_p2 >= 32768.0:
                over_160_peel2 += 1
            if wh_s160_csv >= 32768.0:
                over_160_lut4 += 1
            if wh_s160_p2 >= 32768.0:
                over_160_peel2_lut4 += 1
            if nn_fp16 >= 32768.0:
                nn_fp16_set.add(l_idx)
            if wr_nn_fp16 >= 32768.0:
                wr_nn_fp16_set.add(l_idx)
            if nn_lut4 >= 32768.0:
                nn_lut4_set.add(l_idx)
            if s_slice_f16 >= 32768:
                slice_set.add(l_idx)
            if u2_coarse >= 32768.0:
                over_u2_fp16 += 1
            if u2_lut4 >= 32768.0:
                over_u2_lut4 += 1
            if s24 >= 32768:
                over_24 += 1
            if wh_s24_csv >= 32768.0:
                over_24_lut4 += 1
            if s_layer_csv >= 32768.0:
                over_al += 1

        ok = (
            rat_ok
            and over_160 == 23
            and over_160_peel2 == 23
            and over_160_lut4 == 23
            and over_160_peel2_lut4 == 23
            and nn_fp16_set == EXPECTED_CROSSING_7_LAYERS
            and wr_nn_fp16_set == EXPECTED_CROSSING_7_LAYERS
            and nn_lut4_set == EXPECTED_CROSSING_7_LAYERS
            and slice_set == EXPECTED_CROSSING_7_LAYERS
            and over_u2_fp16 == 0
            and over_u2_lut4 == 0
            and over_24 == 0
            and over_24_lut4 == 0
            and over_al == 0
        )
        _add(
            checks,
            "part_e_all23_exact_rational_bounds",
            ok,
            f"fp16_a160={over_160}/23, lut4_a160={over_160_lut4}/23, nn_fp16={len(nn_fp16_set)}/23, "
            f"nn_lut4={len(nn_lut4_set)}/23, u2={over_u2_fp16}+{over_u2_lut4}/23, bad={bad_reasons[:4]}",
        )
    except Exception as exc:
        _add(checks, "part_e_all23_exact_rational_bounds", False, f"parse error: {exc}")


def verify_hygiene_and_manifest(root: Path, checks: list[dict[str, Any]]) -> None:
    u_pfx = "/" + "Users" + "/"
    h_pfx = "/" + "home" + "/"
    host_pat = re.compile(r"(" + re.escape(u_pfx) + r"|" + re.escape(h_pfx) + r"[a-zA-Z0-9_.-]+/)")
    assert_pat = re.compile(r"^\s*assert\b")

    all_files = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.relative_to(root).as_posix() != "SHA256SUMS"
    )
    host_hits: list[str] = []
    assert_hits: list[str] = []
    crlf_hits: list[str] = []
    binary_hits: list[str] = []
    for rel in all_files:
        f = root / rel
        raw = f.read_bytes()
        is_bin = (
            any(raw.startswith(m) for m in BINARY_MAGICS)
            or b"\x00" in raw
            or (raw.startswith(b"MZ") and b"PE\x00\x00" in raw[:4096])
        )
        if not is_bin:
            try:
                txt = raw.decode("utf-8")
            except UnicodeDecodeError:
                is_bin = True
                txt = ""
        else:
            txt = ""
        if is_bin:
            binary_hits.append(rel)
            continue
        if b"\r\n" in raw:
            crlf_hits.append(rel)
        for idx, line in enumerate(txt.splitlines(), 1):
            if host_pat.search(line):
                host_hits.append(f"{rel}:{idx}")
            if f.suffix == ".py" and assert_pat.search(line):
                assert_hits.append(f"{rel}:{idx}")

    _add(checks, "hygiene_zero_host_paths", len(host_hits) == 0, f"checked={len(all_files)}, hits={host_hits[:5]}")
    _add(checks, "hygiene_zero_bare_asserts", len(assert_hits) == 0, f"hits={assert_hits[:5]}")
    _add(checks, "hygiene_lf_only", len(crlf_hits) == 0, f"crlf={crlf_hits[:5]}")
    _add(checks, "hygiene_no_binaries", len(binary_hits) == 0, f"checked={len(all_files)}, binaries={binary_hits[:5]}")

    sums_p = root / "SHA256SUMS"
    if not sums_p.is_file():
        _add(checks, "sha256sums_verified", False, "SHA256SUMS missing")
        _add(checks, "hygiene_no_unmanifested_files", False, "SHA256SUMS missing")
        return
    lines = [ln.strip() for ln in sums_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad: list[str] = []
    manifest_files: list[str] = []
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) != 2 or not SHA256_RE.match(parts[0]):
            bad.append(f"malformed:{ln[:24]}")
            continue
        digest, rel = parts[0], parts[1].lstrip("*")
        manifest_files.append(rel)
        fp = root / rel
        if not fp.is_file() or hashlib.sha256(fp.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    dup_manifest = len(manifest_files) != len(set(manifest_files))
    extra_files = sorted(set(all_files) - set(manifest_files))
    missing_files = sorted(set(manifest_files) - set(all_files))
    _add(
        checks,
        "sha256sums_verified",
        len(lines) > 0 and len(bad) == 0 and not dup_manifest,
        f"files={len(lines)}, bad={bad[:5]}, dups={dup_manifest}",
    )
    _add(
        checks,
        "hygiene_no_unmanifested_files",
        len(extra_files) == 0 and len(missing_files) == 0,
        f"extra={extra_files[:5]}, missing={missing_files[:5]}",
    )


def verify_live_datasets(root: Path, checks: list[dict[str, Any]]) -> None:
    data_dir = root / "data"

    # 1. Summary JSON cross-checked exhaustively (every field read & validated!)
    sum_p = data_dir / "dory_52layer_summary.json"
    p23 = data_dir / "dory_23layer_exact_and_live_ane.csv"
    idle_soc_w = 0.0
    idle_psvr_w = 0.0
    summary_data: dict[str, Any] | None = None
    rows23: list[dict[str, str]] = []
    if sum_p.is_file() and p23.is_file():
        try:
            s = json.loads(sum_p.read_text(encoding="utf-8"))
            summary_data = s
            rows23 = _read_csv(p23)
            cnt = s["counts"]
            nb = s["non_down_proj_bounds"]
            dp = s["down_proj_23layer_regimes"]
            wm = s["weight_only_memory_estimates"]
            idle = s["idle_smc_baseline"]
            cpu_ov = s["dependent_path_cpu_overhead_us"]

            # Validate EVERY field in non_down_proj_bounds
            nb_ok = set(nb.keys()) == set(EXPECTED_NON_DOWN_SPEC.keys())
            for gname, (exp_cnt, exp_wk, k_in, exp_o24, exp_cross_tensors) in EXPECTED_NON_DOWN_SPEC.items():
                g = nb[gname]
                g_cnt = _exact_int(g["count"])
                g_max = _finite_float(g["max_w_l1"])
                g_s24 = _finite_float(g["s24_with_rna"])
                g_s160 = _finite_float(g["s160_with_rna"])
                g_o24 = _exact_int(g["overflow_at_a24"])
                g_o160 = _exact_int(g["overflow_at_a160"])
                rna_g = k_in / 131072.0
                crossings = g["crossings_at_a160"]
                if not (
                    g_cnt == exp_cnt
                    and g["worst_key"] == exp_wk
                    and 10.0 < g_max < 500.0
                    and abs(g_max * 24.0 + rna_g - g_s24) < 5e-3
                    and abs(g_max * 160.0 + rna_g - g_s160) < 5e-2
                    and g_o24 == exp_o24
                    and g_o160 == len(exp_cross_tensors)
                    and isinstance(crossings, list)
                    and len(crossings) == len(exp_cross_tensors)
                    and [c["tensor"] for c in crossings] == exp_cross_tensors
                ):
                    nb_ok = False
                    break
                for ci, c in enumerate(crossings):
                    cm = _finite_float(c["max_w_l1"])
                    cs = _finite_float(c["s160_with_rna"])
                    if not (10.0 < cm <= g_max + 1e-4 and cs >= 32768.0 and abs(cm * 160.0 + rna_g - cs) < 5e-2):
                        nb_ok = False
                    if ci == 0 and abs(cm - g_max) > 1e-4:
                        nb_ok = False

            idle_phpc_w = _finite_float(idle["smc_phpc_w"])
            idle_pmvr_w = _finite_float(idle["smc_pmvr_w"])
            idle_soc_w = _finite_float(idle["smc_soc_phpc_pmvr_w"])
            idle_psvr_w = _finite_float(idle["smc_psvr_w"])
            idle_pstr_w = _finite_float(idle["smc_pstr_w"])
            idle_tdie = _finite_float(idle["hid_tdie0_c"])
            idle_rej = _exact_int(idle["smc_rejected_reads"])

            csv_worst = max(rows23, key=lambda r: _finite_float(r["s_l1_a160_with_rna"]))
            csv_light = min(rows23, key=lambda r: _finite_float(r["s_l1_a160_with_rna"]))
            in_rows = {_exact_int(r["worst_row_idx"]) for r in rows23 if _exact_int(r["layer"]) in EXPECTED_INPUT_NONLOOP_LAYERS}
            csv_nn_fp16 = [_exact_int(r["layer"]) for r in rows23 if _finite_float(r["s_l1_nonneg_160_fp16"]) >= 32768.0]
            csv_nn_lut4 = [_exact_int(r["layer"]) for r in rows23 if _finite_float(r["s_l1_nonneg_160_lut4"]) >= 32768.0]
            coord_sha = _coord_sha256(rows23)

            trunk_2d = _exact_int(s["trunk_2d_params"])
            emb_lm = _exact_int(s["embed_lm_params"])
            other_p = _exact_int(s["other_1d_conv_params"])
            total_p = _exact_int(s["total_params"])
            gib_425 = round((trunk_2d * 4.25 + emb_lm * 8.0 + other_p * 16.0) / 8.0 / (1024.0 ** 3), 6)
            gib_400 = round((trunk_2d * 4.0013 + emb_lm * 8.0 + other_p * 16.0) / 8.0 / (1024.0 ** 3), 6)
            pct_sidecar = round((23 * 2 * 3072 * 2) / (2.639 * (1024.0 ** 3)) * 100.0, 5)

            c_gain50 = _finite_float(cpu_ov["gain_only_k0_192_scale_unscale_p50"])
            c_gain95 = _finite_float(cpu_ov["gain_only_k0_192_scale_unscale_p95"])
            c_sfast = _finite_float(cpu_ov["scan_cert_fast_192_p50"])
            c_serr = _finite_float(cpu_ov["scan_cert_err_amx_p50"])
            c_samx = _finite_float(cpu_ov["scan_cert_table_amx_p50"])
            c_ssca = _finite_float(cpu_ov["scan_cert_table_scalar_p50"])
            c_pk50 = _finite_float(cpu_ov["packed_18mb_strided_2col_extract_merge_what_only_p50"])
            c_pk95 = _finite_float(cpu_ov["packed_18mb_strided_2col_extract_merge_what_only_p95"])
            c_sh50 = _finite_float(cpu_ov["sidecar_256col_fp16_hit_only_p50"])
            c_sh95 = _finite_float(cpu_ov["sidecar_256col_fp16_hit_only_p95"])
            c_sm50 = _finite_float(cpu_ov["sidecar_256col_fp16_mixed_fallback_p50"])
            c_smmu = _finite_float(cpu_ov["sidecar_256col_fp16_mixed_fallback_mean"])
            c_sm95 = _finite_float(cpu_ov["sidecar_256col_fp16_mixed_fallback_p95"])

            ok = (
                nb_ok
                and s.get("model") == "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
                and bool(SHA40_RE.match(str(s.get("snapshot_revision", ""))))
                and _exact_int(s["header_tensor_count"]) == 774
                and _exact_int(s["scanned_matrix_count"]) == 459
                and total_p == 4116202816
                and (emb_lm + trunk_2d + other_p) == total_p
                and _exact_int(s["down_proj_23layer_params"]) == 23 * 3072 * 12288
                and _exact_int(cnt["post_rmsnorm_projections"]) == 202
                and _exact_int(cnt["attention_o_proj"]) == 6
                and _exact_int(cnt["loop_conditioning_weights"]) == 228
                and _exact_int(cnt["mlp_down_proj"]) == 23
                and dp.get("exact_weight_coord_sha256") == coord_sha
                and abs(_finite_float(dp["rna_drift_k12288"]) - float(RNA_DRIFT)) < 1e-12
                and _exact_int(dp["worst_layer"]) == _exact_int(csv_worst["layer"]) == 3
                and _exact_int(dp["lightest_layer"]) == _exact_int(csv_light["layer"]) == 27
                and in_rows == {_exact_int(dp["input_nonloop_shared_worst_row"])} == {1276}
                and abs(_finite_float(dp["fp16_uniform_a160_min"]) - min(_finite_float(r["s_l1_a160_with_rna"]) for r in rows23)) < 1e-3
                and abs(_finite_float(dp["fp16_uniform_a160_max"]) - max(_finite_float(r["s_l1_a160_with_rna"]) for r in rows23)) < 1e-3
                and abs(_finite_float(dp["fp16_uniform_a160_best2_peel_min"]) - min(_finite_float(r["s_l1_a160_best2_peel_with_rna"]) for r in rows23)) < 1e-3
                and abs(_finite_float(dp["fp16_uniform_a160_best2_peel_max"]) - max(_finite_float(r["s_l1_a160_best2_peel_with_rna"]) for r in rows23)) < 1e-3
                and _exact_int(dp["fp16_uniform_a160_overflow_count"]) == 23
                and _exact_int(dp["fp16_uniform_a160_best2_peel_overflow_count"]) == 23
                and _exact_int(dp["fp16_nonneg_box_160_overflow_count"]) == 7
                and dp["fp16_nonneg_box_160_crossing_layers"] == csv_nn_fp16
                and abs(_finite_float(dp["fp16_unpeeled_2spike160_bulk24_max"]) - max(_finite_float(r["s_l1_unpeeled_2spike160_bulk24_coarse_fp16"]) for r in rows23)) < 1e-3
                and _exact_int(dp["fp16_unpeeled_2spike160_bulk24_overflow_count"]) == 0
                and _exact_int(dp["fp16_min_safe_160_spikes_unpeeled"]) == min(_exact_int(r["k_max_safe_160_spikes_fp16"]) for r in rows23)
                and abs(_finite_float(dp["fp16_bulk24_min"]) - min(_finite_float(r["s_l1_peel24_with_rna"]) for r in rows23)) < 1e-3
                and abs(_finite_float(dp["fp16_bulk24_max"]) - max(_finite_float(r["s_l1_peel24_with_rna"]) for r in rows23)) < 1e-3
                and _exact_int(dp["fp16_bulk24_overflow_count"]) == 0
                and _exact_int(dp["fp16_alpha_slice_0x3ad1_overflow_count"]) == 7
                and abs(_finite_float(dp["fp16_bound_ratio_min"]) - min(_finite_float(r["peel24_ratio_vs_a160"]) for r in rows23)) < 1e-5
                and abs(_finite_float(dp["fp16_bound_ratio_max"]) - max(_finite_float(r["peel24_ratio_vs_a160"]) for r in rows23)) < 1e-5
                and abs(_finite_float(dp["lut4_uniform_a160_min"]) - min(_finite_float(r["s_l1_a160_lut4"]) for r in rows23)) < 1e-3
                and abs(_finite_float(dp["lut4_uniform_a160_max"]) - max(_finite_float(r["s_l1_a160_lut4"]) for r in rows23)) < 1e-3
                and _exact_int(dp["lut4_uniform_a160_overflow_count"]) == 23
                and _exact_int(dp["lut4_uniform_a160_best2_peel_overflow_count"]) == 23
                and _exact_int(dp["lut4_nonneg_box_160_overflow_count"]) == 7
                and dp["lut4_nonneg_box_160_crossing_layers"] == csv_nn_lut4
                and abs(_finite_float(dp["lut4_unpeeled_2spike160_bulk24_max"]) - max(_finite_float(r["s_l1_unpeeled_2spike160_bulk24_coarse_lut4"]) for r in rows23)) < 1e-3
                and _exact_int(dp["lut4_unpeeled_2spike160_bulk24_overflow_count"]) == 0
                and _exact_int(dp["lut4_min_safe_160_spikes_unpeeled"]) == min(_exact_int(r["k_max_safe_160_spikes_lut4"]) for r in rows23)
                and abs(_finite_float(dp["lut4_bulk24_min"]) - min(_finite_float(r["s_l1_peel24_lut4"]) for r in rows23)) < 1e-3
                and abs(_finite_float(dp["lut4_bulk24_max"]) - max(_finite_float(r["s_l1_peel24_lut4"]) for r in rows23)) < 1e-3
                and abs(_finite_float(wm["peer_unified_release_gib"]) - 2.639) < 1e-6
                and abs(_finite_float(wm["trunk_4_25bpw_plus_emb_lm_8bpw_gib"]) - gib_425) < 1e-6
                and abs(_finite_float(wm["trunk_uniform_4_0013bpw_plus_emb_lm_8bpw_gib"]) - gib_400) < 1e-6
                and _exact_int(wm["static_2col_fp16_sidecar_23layers_bytes"]) == 282624
                and abs(_finite_float(wm["static_2col_fp16_sidecar_pct_of_peer_release"]) - pct_sidecar) < 1e-5
                and _exact_int(wm["exp_b_lmax_192_table_23layers_bytes"]) == 8832
                and abs(_finite_float(wm["exp_b_full_group_table_23layers_mib"]) - 25.875) < 1e-4
                and abs(_finite_float(wm["exp_b_budgeted_128col_sidecar_23layers_mib"]) - 17.25) < 1e-4
                and abs(_finite_float(wm["exp_b_budgeted_256col_sidecar_23layers_mib"]) - 34.5) < 1e-4
                and s.get("energy_input_regime") == "nonneg_relu2_2spike_bulk24_matched_all_arms"
                and _exact_int(idle["have_m1max_sense"]) == 1
                and _exact_int(idle["smc_valid"]) == 1
                and _exact_int(idle["smc_valid_samples"]) >= 2
                and _exact_int(idle["smc_ticks_seen"]) >= 2
                and idle_rej == 0
                and 20.0 < idle_tdie < 110.0
                and idle_phpc_w > 0.0 and idle_pmvr_w > 0.0
                and abs((idle_phpc_w + idle_pmvr_w) - idle_soc_w) < 0.02
                and 0.0 < idle_psvr_w < 4.5
                and idle_psvr_w < idle_pstr_w
                and 0.0 < idle_soc_w < 14.0
                and cpu_ov.get("synthetic_real_sized_buffers") is True
                and _exact_int(cpu_ov["packed_matrix_bytes"]) == 18874368
                and _exact_int(cpu_ov["sidecar_256col_fp16_bytes"]) == 1572864
                and _exact_int(cpu_ov["sidecar_hit_only_both_present"]) == 200
                and _exact_int(cpu_ov["sidecar_mixed_both_present"]) == 100
                and _exact_int(cpu_ov["sidecar_mixed_one_present"]) == 50
                and _exact_int(cpu_ov["sidecar_mixed_both_missing"]) == 50
                and abs(_finite_float(cpu_ov["sidecar_mixed_col_hit_rate"]) - 0.625) < 1e-6
                and 0.0 < c_sh50 <= c_sh95 < c_sm50 < c_smmu < c_sm95
                and 0.0 < c_gain50 <= c_gain95 < c_sfast < c_serr < c_samx < c_ssca
                and 5.0 < c_pk50 <= c_pk95
            )
            _add(
                checks,
                "data_dory_52layer_summary",
                ok,
                f"scanned=459/774, params={total_p}, nb_ok={nb_ok}, nn_cross={len(csv_nn_fp16)}/23, idle_soc={idle_soc_w:.2f}W",
            )
        except Exception as exc:
            _add(checks, "data_dory_52layer_summary", False, f"error: {exc}")
    else:
        _add(checks, "data_dory_52layer_summary", False, "missing summary or 23-layer CSV")

    # 2. All 23/23 live ANE worst-row parity (lower+upper ref bounds, hex parity, sb64 p_cert!)
    if p23.is_file():
        try:
            rows = _read_csv(p23)
            ok = len(rows) == 23
            nn_inf: set[int] = set()
            slice_inf: set[int] = set()
            bad_live: list[str] = []
            for r in rows:
                l_idx = _exact_int(r["layer"])
                w_f = float(Fraction(_exact_int(r["w_l1_worst_exact_num"]), _exact_int(r["w_l1_worst_exact_den"])))
                t2 = _finite_float(r["top2_w_l1_sum"])
                wr_nn = _finite_float(r["wr_s_l1_nonneg_160_fp16"])
                s_slice = _finite_float(r["s_l1_alpha_slice_fp16_amp"])
                s_layer = _finite_float(r["s_l1_alpha_layer_with_rna"])
                u2_wr = _finite_float(r["s_l1_unpeeled_2spike160_bulk24_wr_exact"])

                if not (
                    _exact_int(r["live_ane_ops"]) == 5
                    and _exact_int(r["live_cpu_ops"]) == 0
                    and _finite_float(r["live_ane0_dcs_rd_mib"]) > 5.0
                ):
                    ok = False
                    bad_live.append(f"L{l_idx}:ops")

                if r["live_a160_status"] != "POS_INF" or r["live_a160_hex"] != "0x7c00":
                    ok = False
                    bad_live.append(f"L{l_idx}:a160")

                if wr_nn >= 32768.0:
                    exp_st = "POS_INF" if r["wr_nonneg_dom_sign"] == "pos" else "NEG_INF"
                    exp_hx = "0x7c00" if r["wr_nonneg_dom_sign"] == "pos" else "0xfc00"
                    exp_vl = "+inf" if r["wr_nonneg_dom_sign"] == "pos" else "-inf"
                    if r["live_wr_nonneg_160_status"] != exp_st or r["live_wr_nonneg_160_hex"] != exp_hx or r["live_wr_nonneg_160_val"] != exp_vl:
                        ok = False
                        bad_live.append(f"L{l_idx}:nn_inf")
                    nn_inf.add(l_idx)
                else:
                    v_nn = _finite_float(r["live_wr_nonneg_160_val"])
                    exp_nn = (wr_nn - float(RNA_DRIFT)) * (1.0 if r["wr_nonneg_dom_sign"] == "pos" else -1.0)
                    if (
                        r["live_wr_nonneg_160_status"] != "FINITE"
                        or r["live_wr_nonneg_160_hex"] != _f16_hex(v_nn)
                        or abs(v_nn - exp_nn) > max(64.0, 0.006 * abs(exp_nn))
                    ):
                        ok = False
                        bad_live.append(f"L{l_idx}:nn_fin")

                if s_slice >= 32768.0:
                    if r["live_alpha_slice_status"] != "POS_INF" or r["live_alpha_slice_hex"] != "0x7c00" or r["live_alpha_slice_val"] != "+inf":
                        ok = False
                        bad_live.append(f"L{l_idx}:slice_inf")
                    slice_inf.add(l_idx)
                else:
                    v_sl = _finite_float(r["live_alpha_slice_val"])
                    exp_sl = s_slice - float(RNA_DRIFT)
                    if (
                        r["live_alpha_slice_status"] != "FINITE"
                        or r["live_alpha_slice_hex"] != _f16_hex(v_sl)
                        or v_sl <= 0.0
                        or abs(v_sl - exp_sl) > max(64.0, 0.006 * exp_sl)
                    ):
                        ok = False
                        bad_live.append(f"L{l_idx}:slice_fin")

                v_al = _finite_float(r["live_alpha_layer_val"])
                exp_al = s_layer - float(RNA_DRIFT)
                if (
                    r["live_alpha_layer_status"] != "FINITE"
                    or r["live_alpha_layer_hex"] != _f16_hex(v_al)
                    or v_al <= 0.0
                    or abs(v_al - exp_al) > max(64.0, 0.006 * exp_al)
                ):
                    ok = False
                    bad_live.append(f"L{l_idx}:al")

                v_u2 = _finite_float(r["live_unpeeled_2spike_bulk24_val"])
                ref_u2 = _finite_float(r["live_unpeeled_2spike_bulk24_fp64_ref"])
                exp_u2 = u2_wr - float(RNA_DRIFT)
                if (
                    r["live_unpeeled_2spike_bulk24_status"] != "FINITE"
                    or r["live_unpeeled_2spike_bulk24_hex"] != _f16_hex(v_u2)
                    or ref_u2 <= 5000.0
                    or abs(ref_u2 - exp_u2) > 2.0
                    or v_u2 <= 5000.0
                    or abs(v_u2 - ref_u2) > max(32.0, 0.006 * ref_u2)
                ):
                    ok = False
                    bad_live.append(f"L{l_idx}:unp2")

                v_p24 = _finite_float(r["live_peel24_val"])
                ref_p24 = _finite_float(r["live_peel24_fp64_ref"])
                exp_p24 = (w_f - t2) * 24.0
                if (
                    r["live_peel24_status"] != "FINITE"
                    or r["live_peel24_hex"] != _f16_hex(v_p24)
                    or ref_p24 <= 5000.0
                    or abs(ref_p24 - exp_p24) > 2.0
                    or v_p24 <= 5000.0
                    or abs(v_p24 - ref_p24) > max(32.0, 0.006 * ref_p24)
                ):
                    ok = False
                    bad_live.append(f"L{l_idx}:peel24")

                r_al = _finite_float(r["sb64_alpha_layer_rmse"])
                l_al = _finite_float(r["sb64_alpha_layer_linf"])
                r_unp = _finite_float(r["sb64_unpeeled_p0_rmse"])
                l_unp = _finite_float(r["sb64_unpeeled_p0_linf"])
                r_p = _finite_float(r["sb64_2ch_peel_p0_rmse"])
                l_p = _finite_float(r["sb64_2ch_peel_p0_linf"])
                r_2p = _finite_float(r["sb64_adaptive_2p_only_rmse"])
                l_2p = _finite_float(r["sb64_adaptive_2p_only_linf"])
                p_c = _exact_int(r["sb64_adaptive_2p_only_p_cert"])
                sb_bp = _finite_float(r["sb64_b_p_cert_max"])
                sb_xinf = _finite_float(r["sb64_x_inf_max"])
                sb_pcap = _exact_int(r["sb64_p_cap"])
                ez_al = _finite_float(r["sb64_alpha_layer_ez_prods"])
                ez_unp = _finite_float(r["sb64_unpeeled_p0_ez_prods"])
                ez_p = _finite_float(r["sb64_2ch_peel_p0_ez_prods"])
                ez_2p = _finite_float(r["sb64_adaptive_2p_only_ez_prods"])

                p_exp = _certify_p_exact(sb_bp, sb_xinf, sb_pcap)
                if not (
                    sb_pcap == 10
                    and sb_bp > 0.0
                    and abs(sb_xinf - 160.0) < 1e-3
                    and p_c == p_exp
                    and 1 <= p_c <= sb_pcap
                    and ((1 << p_c) * sb_bp + float(RNA_DRIFT)) < 32768.0
                    and ((1 << p_c) * sb_xinf) <= 65504.0
                    and 0.0 < r_al <= l_al < 0.05
                    and 0.0 < r_unp <= l_unp < 0.05
                    and 0.0 < r_p <= l_p < 0.01
                    and 0.0 < r_2p <= l_2p < 0.05
                    and r_p < r_al
                    and r_2p < r_al
                    and ez_al > ez_unp > 1000.0
                    and abs(ez_p - ez_unp) < 5.0
                    and 0.0 < ez_2p < ez_unp / 10.0
                ):
                    ok = False
                    bad_live.append(f"L{l_idx}:sb64")

            ok = ok and nn_inf == EXPECTED_CROSSING_7_LAYERS and slice_inf == EXPECTED_CROSSING_7_LAYERS
            _add(
                checks,
                "data_all23_live_ane_peel_and_2p_parity",
                ok,
                f"a160=23/23, nn160={len(nn_inf)}/23, unp2_fin=23/23, peel24_fin=23/23, bad={bad_live[:4]}",
            )
        except Exception as exc:
            _add(checks, "data_all23_live_ane_peel_and_2p_parity", False, f"error: {exc}")
    else:
        _add(checks, "data_all23_live_ane_peel_and_2p_parity", False, "missing CSV")

    # 3. Full [3072, 12288] Experiment B accuracy CSV (exact 120 rows, p_gain certs, quantitative bounds)
    acc_p = data_dir / "full_matrix_exp_b_accuracy_live_ane.csv"
    exp_b_by_key: dict[tuple[int, str, str, str], dict[str, str]] = {}
    if acc_p.is_file():
        try:
            rows = _read_csv(acc_p)
            seen_keys: set[tuple[int, str, str, str]] = set()
            schema_ok = len(rows) == 120
            bad_acc: list[str] = []
            for r in rows:
                l_idx = _exact_int(r["layer"])
                wfmt = r["weight_fmt"]
                reg = r["regime"]
                arm = r["arm"]
                key = (l_idx, wfmt, reg, arm)
                if key in seen_keys:
                    schema_ok = False
                    bad_acc.append(f"dup:{key}")
                seen_keys.add(key)
                exp_b_by_key[key] = r

                allowed_arms = EXPECTED_FP16_EXP_B_ARMS if wfmt == "fp16" else (EXPECTED_LUT4_EXP_B_ARMS if wfmt == "lut4_g64_out" else set())
                if l_idx not in REP_LAYERS or r["role"] != EXPECTED_ROLES.get(l_idx) or reg not in EXPECTED_REGIMES or arm not in allowed_arms:
                    schema_ok = False
                    bad_acc.append(f"meta:{key}")
                    continue

                exp_unscale, exp_pk, exp_psrc, exp_sbytes = ARM_META[arm]
                pk = _exact_int(r["peel_k"])
                pcols = r["peel_cols"].strip()
                if exp_pk == 0:
                    cols_ok = pcols == "none"
                else:
                    parts = pcols.split(",")
                    cols_ok = len(parts) == exp_pk and len(set(parts)) == exp_pk and all(0 <= _exact_int(c) < 12288 for c in parts)

                p_gain = _exact_int(r["p_gain"])
                p_cap = _exact_int(r["p_cap"])
                b_p = _finite_float(r["b_p_cert"])
                x_inf = _finite_float(r["x_barp_inf"])
                p_cert_exp = _certify_p_exact(b_p, x_inf, p_cap)

                if arm in ZERO_GAIN_ARMS:
                    p_ok = p_gain == 0 and p_cap == 10 and b_p > 0.0 and x_inf > 0.0
                else:
                    p_ok = (
                        p_cap == 10
                        and b_p > 0.0
                        and x_inf > 0.0
                        and 1 <= p_gain <= p_cap
                        and p_gain == p_cert_exp
                        and ((1 << p_gain) * b_p + float(RNA_DRIFT)) < 32768.0
                        and ((1 << p_gain) * x_inf) <= 65504.0
                    )

                ane_ops = _exact_int(r["ane_ops"])
                cpu_ops = _exact_int(r["cpu_ops"])
                nonfin = _exact_int(r["nonfinite_rows"])
                dcs = _finite_float(r["ane0_dcs_rd_mib"])
                r_or = _finite_float(r["rmse_vs_orig_w_fp64"])
                l_or = _finite_float(r["linf_vs_orig_w_fp64"])
                c_or = _finite_float(r["cos_vs_orig_w_fp64"])
                r_wh = _finite_float(r["rmse_vs_w_hat_fp64"])
                l_wh = _finite_float(r["linf_vs_w_hat_fp64"])
                dcs_lo, dcs_hi = (71.0, 75.0) if wfmt == "fp16" else (17.5, 19.5)
                exp_ane_ops = 3 if arm == "arm1b_global_alphaL_ingraph_fp16" else 1

                if not (
                    r["unscale_mode"] == exp_unscale
                    and pk == exp_pk
                    and cols_ok
                    and r["peel_source"] == exp_psrc
                    and _exact_int(r["sidecar_bytes_per_layer"]) == exp_sbytes
                    and p_ok
                    and ane_ops == exp_ane_ops
                    and cpu_ops == 0
                    and nonfin == 0
                    and dcs_lo <= dcs <= dcs_hi
                    and 0.0 < r_or <= l_or + 1e-8
                    and 0.0 < r_wh <= l_wh + 1e-8
                    and 0.9 <= c_or <= 1.0
                ):
                    schema_ok = False
                    bad_acc.append(f"row:{key}")

                if wfmt == "fp16":
                    if not (r_or < 0.01 and l_or < 0.1 and r_wh < 0.01 and c_or >= 0.99999):
                        schema_ok = False
                        bad_acc.append(f"fp16_bound:{key}")
                else:
                    if reg == "signed_2spike_smallbulk":
                        if arm in ("arm3b_2ch_peel_mag_origw_p0", "arm5a_adaptive_2p_plus_2ch_mag_origw", "arm5b_adaptive_2p_plus_2ch_err_origw"):
                            if not (0.0005 < r_or < 0.005 and c_or >= 0.99999):
                                schema_ok = False
                                bad_acc.append(f"lut4_sb_origw:{key}")
                        else:
                            if not (0.3 < r_or < 0.7 and r_wh < 0.01):
                                schema_ok = False
                                bad_acc.append(f"lut4_sb_what:{key}")
                    else:
                        if arm in ("arm3b_2ch_peel_mag_origw_p0", "arm5a_adaptive_2p_plus_2ch_mag_origw", "arm5b_adaptive_2p_plus_2ch_err_origw"):
                            if not (0.5 < r_or < 2.5 and 0.15 < r_wh < 0.7):
                                schema_ok = False
                                bad_acc.append(f"lut4_r1_origw:{key}")
                        else:
                            if not (0.5 < r_or < 2.5 and r_wh < 0.05):
                                schema_ok = False
                                bad_acc.append(f"lut4_r1_what:{key}")

            exp_b_ok = schema_ok and len(seen_keys) == 120
            if exp_b_ok:
                for l_idx in REP_LAYERS:
                    for wfmt in ("fp16", "lut4_g64_out"):
                        for reg in EXPECTED_REGIMES:
                            a1 = exp_b_by_key[(l_idx, wfmt, reg, "arm1_global_alphaL_host_unscale")]
                            a2 = exp_b_by_key[(l_idx, wfmt, reg, "arm2_unpeeled_unscaled_p0")]
                            if not (_finite_float(a2["rmse_vs_w_hat_fp64"]) < _finite_float(a1["rmse_vs_w_hat_fp64"])):
                                exp_b_ok = False
                                bad_acc.append(f"a2_vs_a1:L{l_idx}:{wfmt}:{reg}")
                        a1_sb = exp_b_by_key[(l_idx, wfmt, "signed_2spike_smallbulk", "arm1_global_alphaL_host_unscale")]
                        a2_sb = exp_b_by_key[(l_idx, wfmt, "signed_2spike_smallbulk", "arm2_unpeeled_unscaled_p0")]
                        a4_sb = exp_b_by_key[(l_idx, wfmt, "signed_2spike_smallbulk", "arm4_adaptive_2p_only_k0")]
                        if not (
                            _exact_int(a4_sb["p_gain"]) >= 4
                            and _finite_float(a4_sb["rmse_vs_w_hat_fp64"]) < _finite_float(a2_sb["rmse_vs_w_hat_fp64"])
                            and _finite_float(a4_sb["linf_vs_w_hat_fp64"]) <= _finite_float(a2_sb["linf_vs_w_hat_fp64"]) + 1e-8
                            and _finite_float(a4_sb["linf_vs_w_hat_fp64"]) < _finite_float(a1_sb["linf_vs_w_hat_fp64"])
                        ):
                            exp_b_ok = False
                            bad_acc.append(f"a4_sb:L{l_idx}:{wfmt}")

                    f_a3b = exp_b_by_key[(l_idx, "fp16", "signed_2spike_smallbulk", "arm3b_2ch_peel_mag_origw_p0")]
                    f_a4 = exp_b_by_key[(l_idx, "fp16", "signed_2spike_smallbulk", "arm4_adaptive_2p_only_k0")]
                    f_a5a = exp_b_by_key[(l_idx, "fp16", "signed_2spike_smallbulk", "arm5a_adaptive_2p_plus_2ch_mag_origw")]
                    r5a_f = _finite_float(f_a5a["rmse_vs_orig_w_fp64"])
                    l5a_f = _finite_float(f_a5a["linf_vs_orig_w_fp64"])
                    if not (
                        r5a_f < 2e-5
                        and l5a_f < 1e-4
                        and _exact_int(f_a5a["p_gain"]) == 10
                        and (_finite_float(f_a4["rmse_vs_orig_w_fp64"]) / r5a_f) > 100.0
                        and (_finite_float(f_a3b["rmse_vs_orig_w_fp64"]) / r5a_f) > 80.0
                    ):
                        exp_b_ok = False
                        bad_acc.append(f"fp16_a5a:L{l_idx}")

                    for reg in EXPECTED_REGIMES:
                        la2 = exp_b_by_key[(l_idx, "lut4_g64_out", reg, "arm2_unpeeled_unscaled_p0")]
                        la5a = exp_b_by_key[(l_idx, "lut4_g64_out", reg, "arm5a_adaptive_2p_plus_2ch_mag_origw")]
                        la5b = exp_b_by_key[(l_idx, "lut4_g64_out", reg, "arm5b_adaptive_2p_plus_2ch_err_origw")]
                        if not (
                            _finite_float(la5a["rmse_vs_orig_w_fp64"]) < _finite_float(la2["rmse_vs_orig_w_fp64"])
                            and _finite_float(la5a["linf_vs_orig_w_fp64"]) < _finite_float(la2["linf_vs_orig_w_fp64"])
                            and _finite_float(la5b["rmse_vs_orig_w_fp64"]) < _finite_float(la2["rmse_vs_orig_w_fp64"])
                            and _finite_float(la5b["linf_vs_orig_w_fp64"]) < _finite_float(la2["linf_vs_orig_w_fp64"])
                        ):
                            exp_b_ok = False
                            bad_acc.append(f"lut4_a5:L{l_idx}:{reg}")
                        if reg == "signed_2spike_smallbulk":
                            if (_finite_float(la2["rmse_vs_orig_w_fp64"]) / _finite_float(la5a["rmse_vs_orig_w_fp64"])) < 100.0:
                                exp_b_ok = False
                                bad_acc.append(f"lut4_sb_ratio:L{l_idx}")

                for l_idx in (27, 38):
                    la5a = exp_b_by_key[(l_idx, "lut4_g64_out", "nonneg_relu2_2spike_bulk24", "arm5a_adaptive_2p_plus_2ch_mag_origw")]
                    la5b = exp_b_by_key[(l_idx, "lut4_g64_out", "nonneg_relu2_2spike_bulk24", "arm5b_adaptive_2p_plus_2ch_err_origw")]
                    if not (
                        _finite_float(la5b["linf_vs_orig_w_fp64"]) < _finite_float(la5a["linf_vs_orig_w_fp64"]) * 0.85
                        and _finite_float(la5a["rmse_vs_orig_w_fp64"]) < _finite_float(la5b["rmse_vs_orig_w_fp64"])
                    ):
                        exp_b_ok = False
                        bad_acc.append(f"a5b_linf:L{l_idx}")

            _add(checks, "data_full_matrix_exp_b_accuracy", exp_b_ok, f"rows={len(rows)}, unique={len(seen_keys)}, bad={bad_acc[:4]}")
        except Exception as exc:
            _add(checks, "data_full_matrix_exp_b_accuracy", False, f"error: {exc}")
    else:
        _add(checks, "data_full_matrix_exp_b_accuracy", False, "missing full_matrix_exp_b_accuracy_live_ane.csv")

    # 4. Energy bursts (36 rows) + ALL 24 aggregate columns (12 rows) + strict 0 < gpu_avg_watts < 1.5
    eb_p = data_dir / "full_matrix_lut4_energy_bursts.csv"
    ea_p = data_dir / "full_matrix_lut4_energy_live_ane.csv"
    agg_by_la: dict[tuple[int, str], dict[str, str]] = {}
    burst_rows_all: list[dict[str, str]] = []
    if eb_p.is_file() and ea_p.is_file():
        try:
            brows = _read_csv(eb_p)
            burst_rows_all = brows
            arows = _read_csv(ea_p)
            b_keys: set[tuple[int, str, int]] = set()
            by_la: dict[tuple[int, str], list[dict[str, str]]] = {}
            ok = len(brows) == 36 and len(arows) == 12
            bad_e: list[str] = []
            for r in brows:
                l_idx = _exact_int(r["layer"])
                arm = r["arm"]
                rnd = _exact_int(r["round"])
                k3 = (l_idx, arm, rnd)
                if k3 in b_keys or l_idx not in REP_LAYERS or r["role"] != EXPECTED_ROLES.get(l_idx) or arm not in EXPECTED_ENERGY_ARMS or rnd not in (1, 2, 3):
                    ok = False
                    bad_e.append(f"key:{k3}")
                b_keys.add(k3)
                by_la.setdefault((l_idx, arm), []).append(r)
                ane_ops = _exact_int(r["ane_ops"])
                cpu_ops = _exact_int(r["cpu_ops"])
                iters = _exact_int(r["completed_iters"])
                burst_s = _finite_float(r["burst_s"])
                ips = _finite_float(r["throughput_ips"])
                p50 = _finite_float(r["p50_us"])
                p95 = _finite_float(r["p95_us"])
                dcs = _finite_float(r["ane0_dcs_rd_mib"])
                fab = _finite_float(r["ane0_fab_rd_mib"])
                cpu_dcs = _finite_float(r["cpu_dcs_rd_mib"])
                gpu_w = _finite_float(r["gpu_avg_watts"])
                ticks = _exact_int(r["smc_ticks_seen"])
                vsamp = _exact_int(r["smc_valid_samples"])
                phpc = _finite_float(r["smc_phpc_w"])
                pmvr = _finite_float(r["smc_pmvr_w"])
                soc_w = _finite_float(r["smc_soc_phpc_pmvr_w"])
                psvr_w = _finite_float(r["smc_psvr_w"])
                pstr_w = _finite_float(r["smc_pstr_w"])
                soc_mj = _finite_float(r["soc_mj_per_layer"])
                psvr_mj = _finite_float(r["psvr_mj_per_layer"])
                dsoc_mj = _finite_float(r["delta_soc_mj_per_layer"])
                dpsvr_mj = _finite_float(r["delta_psvr_mj_per_layer"])
                tdie = _finite_float(r["hid_tdie0_c"])

                dcs_lo, dcs_hi = (71.5, 74.0) if arm.startswith("fp16") else (18.0, 19.2)
                exp_ops = 3 if arm == "lut4_g64_out_global_alphaL_3op" else 1
                if not (
                    ane_ops == exp_ops and cpu_ops == 0 and iters >= 800 and burst_s >= 2.5
                    and ips > 100.0 and abs((iters / burst_s) - ips) <= max(5.0, 0.02 * ips)
                    and 0.0 < p50 <= p95 < 2500.0
                    and dcs_lo <= dcs <= dcs_hi and fab >= dcs * 0.95 and 0.0 <= cpu_dcs < 7.0
                    and 0.0 < gpu_w < 1.5
                    and ticks >= 2 and vsamp >= 2
                    and phpc > 0.0 and pmvr > 0.0 and abs((phpc + pmvr) - soc_w) < 0.01
                    and 0.0 < psvr_w < 13.5 and psvr_w < pstr_w
                    and 20.0 < tdie < 110.0
                    and abs((soc_w * 1000.0 / ips) - soc_mj) < 0.02
                    and abs((psvr_w * 1000.0 / ips) - psvr_mj) < 0.02
                    and abs((max(soc_w - idle_soc_w, 0.0) * 1000.0 / ips) - dsoc_mj) < 0.02
                    and abs((max(psvr_w - idle_psvr_w, 0.0) * 1000.0 / ips) - dpsvr_mj) < 0.02
                ):
                    ok = False
                    bad_e.append(f"burst:{k3}")

            a_keys: set[tuple[int, str]] = set()
            for a in arows:
                l_idx = _exact_int(a["layer"])
                arm = a["arm"]
                k2 = (l_idx, arm)
                agg_by_la[k2] = a
                if k2 in a_keys or k2 not in by_la or len(by_la[k2]) != 3:
                    ok = False
                    bad_e.append(f"agg_key:{k2}")
                    continue
                a_keys.add(k2)
                bs = by_la[k2]
                p50s = sorted(_finite_float(b["p50_us"]) for b in bs)
                p95s = [_finite_float(b["p95_us"]) for b in bs]
                dcss = [_finite_float(b["ane0_dcs_rd_mib"]) for b in bs]
                gpus = [_finite_float(b["gpu_avg_watts"]) for b in bs]
                socws = [_finite_float(b["smc_soc_phpc_pmvr_w"]) for b in bs]
                psvrws = [_finite_float(b["smc_psvr_w"]) for b in bs]
                pstrws = [_finite_float(b["smc_pstr_w"]) for b in bs]
                smjs = sorted(_finite_float(b["soc_mj_per_layer"]) for b in bs)
                pmjs = sorted(_finite_float(b["psvr_mj_per_layer"]) for b in bs)
                dsmjs = [_finite_float(b["delta_soc_mj_per_layer"]) for b in bs]
                dpmjs = [_finite_float(b["delta_psvr_mj_per_layer"]) for b in bs]
                tdies = [_finite_float(b["hid_tdie0_c"]) for b in bs]

                if not (
                    a["role"] == EXPECTED_ROLES.get(l_idx)
                    and _exact_int(a["n_accepted_bursts"]) == 3
                    and _exact_int(a["ane_ops"]) == _exact_int(bs[0]["ane_ops"])
                    and _exact_int(a["cpu_ops"]) == 0
                    and abs(statistics.median(p50s) - _finite_float(a["p50_us_median"])) < 0.02
                    and abs(p50s[0] - _finite_float(a["p50_us_min"])) < 0.02
                    and abs(p50s[-1] - _finite_float(a["p50_us_max"])) < 0.02
                    and abs((p50s[-1] - p50s[0]) - _finite_float(a["p50_us_spread"])) < 0.02
                    and abs(statistics.median(p95s) - _finite_float(a["p95_us_median"])) < 0.02
                    and abs(statistics.median(dcss) - _finite_float(a["ane0_dcs_rd_mib_median"])) < 0.005
                    and abs(min(gpus) - _finite_float(a["gpu_avg_watts_min"])) < 0.001
                    and _finite_float(a["gpu_avg_watts_min"]) > 0.0
                    and abs(max(gpus) - _finite_float(a["gpu_avg_watts_max"])) < 0.001
                    and _finite_float(a["gpu_avg_watts_max"]) < 1.5
                    and abs(statistics.median(socws) - _finite_float(a["smc_soc_phpc_pmvr_w_median"])) < 0.005
                    and abs(statistics.median(psvrws) - _finite_float(a["smc_psvr_w_median"])) < 0.005
                    and abs(statistics.median(pstrws) - _finite_float(a["smc_pstr_w_median"])) < 0.005
                    and abs(statistics.median(smjs) - _finite_float(a["soc_mj_per_layer_median"])) < 0.005
                    and abs((smjs[-1] - smjs[0]) - _finite_float(a["soc_mj_per_layer_spread"])) < 0.005
                    and abs(statistics.median(pmjs) - _finite_float(a["psvr_mj_per_layer_median"])) < 0.005
                    and abs((pmjs[-1] - pmjs[0]) - _finite_float(a["psvr_mj_per_layer_spread"])) < 0.005
                    and abs(statistics.median(dsmjs) - _finite_float(a["delta_soc_mj_per_layer_median"])) < 0.005
                    and abs(statistics.median(dpmjs) - _finite_float(a["delta_psvr_mj_per_layer_median"])) < 0.005
                    and abs(statistics.median(tdies) - _finite_float(a["hid_tdie0_c_median"])) < 0.02
                ):
                    ok = False
                    bad_e.append(f"agg:{k2}")
            _add(
                checks,
                "data_full_matrix_lut4_energy_3x_reconciled",
                ok and len(b_keys) == 36 and len(a_keys) == 12,
                f"bursts={len(b_keys)}/36, agg={len(a_keys)}/12, bad={bad_e[:4]}",
            )
        except Exception as exc:
            _add(checks, "data_full_matrix_lut4_energy_3x_reconciled", False, f"error: {exc}")
    else:
        _add(checks, "data_full_matrix_lut4_energy_3x_reconciled", False, "missing energy CSVs")

    # 5. Packed LUT4 Lowering A/B/C CSV (exact 9 rows, exact ane_ops 4/11/9, plausible DRAM 7..10 MiB!)
    tile_p = data_dir / "packed_lut4_lowering_bc_dory_live_ane.csv"
    tile_rows: list[dict[str, str]] = []
    if tile_p.is_file():
        try:
            rows = _read_csv(tile_p)
            tile_rows = rows
            wr_by_l = {_exact_int(r["layer"]): _exact_int(r["worst_row_idx"]) for r in rows23}
            seen_t: set[tuple[int, str]] = set()
            hashes_by_l: dict[int, set[str]] = {}
            ok = len(rows) == 9
            traps = []
            live = []
            for r in rows:
                l_idx = _exact_int(r["layer"])
                low = r["lowering"]
                kt = (l_idx, low)
                if kt in seen_t or l_idx not in REP_LAYERS or r["role"] != EXPECTED_ROLES.get(l_idx):
                    ok = False
                seen_t.add(kt)
                wr = _exact_int(r["worst_row_included"])
                r_base = (wr // 64) * 64
                if wr_by_l and (wr != wr_by_l.get(l_idx) or r["row_slice"] != f"{r_base}:{r_base+64}"):
                    ok = False
                sha = r["packed_u8_sha256"].strip()
                u32s = r["first4_u32_le"].strip()
                if not (SHA256_RE.match(sha) and U32_LIST_RE.match(u32s)):
                    ok = False
                hashes_by_l.setdefault(l_idx, set()).add(sha)
                t_ane_ops = _exact_int(r["ane_ops"])
                t_cpu_ops = _exact_int(r["cpu_ops"])
                t_dcs = _finite_float(r["ane0_dcs_rd_mib_incl_anchor"])
                if not (7.0 <= t_dcs <= 10.0):
                    ok = False
                if low == "loweringA_input_axis_64x2_cpu_trap":
                    traps.append(r)
                    if r["probe_conv_dev"] != "CPU" or t_ane_ops != 4 or t_cpu_ops != 1 or l_idx != 3:
                        ok = False
                elif low in ("loweringB_splitK_unit_lut_postscale", "loweringC_splitK_per_row_lut"):
                    live.append(r)
                    exp_ane = 11 if low == "loweringB_splitK_unit_lut_postscale" else 9
                    me = _finite_float(r["max_abs_err_vs_w_hat_fp64"])
                    rm = _finite_float(r["rmse_vs_w_hat_fp64"])
                    co = _finite_float(r["cos_vs_w_hat_fp64"])
                    ro = _finite_float(r["rmse_vs_orig_w_fp64"])
                    ac = _finite_float(r["ane_vs_cpu_max_err"])
                    if not (
                        r["probe_conv_dev"] == "ANE" and t_ane_ops == exp_ane and t_cpu_ops == 0
                        and 0.0 <= rm <= me < 0.002 and 0.9999 <= co <= 1.0 and 0.005 < ro < 0.05 and 0.0 <= ac < 0.01
                    ):
                        ok = False
                else:
                    ok = False
            all_layer_hashes = [next(iter(v)) for v in hashes_by_l.values() if len(v) == 1]
            hashes_ok = len(hashes_by_l) == 4 and len(all_layer_hashes) == 4 and len(set(all_layer_hashes)) == 4
            _add(
                checks,
                "data_packed_lut4_lowering_bc_dory",
                ok and len(traps) == 1 and len(live) == 8 and hashes_ok,
                f"trap_cpu={len(traps)}, live_ane_bc={len(live)}/8, unique_hashes={len(set(all_layer_hashes))}/4",
            )
        except Exception as exc:
            _add(checks, "data_packed_lut4_lowering_bc_dory", False, f"error: {exc}")
    else:
        _add(checks, "data_packed_lut4_lowering_bc_dory", False, "missing packed_lut4_lowering_bc_dory_live_ane.csv")

    # 6. Whole-line structural README.md parity (rebuilds all 23 table rows + 20 result lines verbatim!)
    readme_p = root / "README.md"
    if (
        readme_p.is_file()
        and summary_data is not None
        and len(rows23) == 23
        and len(exp_b_by_key) == 120
        and len(agg_by_la) == 12
        and len(burst_rows_all) == 36
        and len(tile_rows) == 9
    ):
        try:
            rd_lines = readme_p.read_text(encoding="utf-8").splitlines()
            rd_set = set(rd_lines)
            missing_lines: list[str] = []

            def expect_line(label: str, expected: str) -> None:
                if expected not in rd_set:
                    missing_lines.append(label)

            s = summary_data
            nb = s["non_down_proj_bounds"]
            dp = s["down_proj_23layer_regimes"]
            wm = s["weight_only_memory_estimates"]
            idle = s["idle_smc_baseline"]
            cpu_ov = s["dependent_path_cpu_overhead_us"]

            # Section 1 intro + Table 1 (4 rows rebuilt verbatim from JSON + CSV)
            p_rms = nb["post_rmsnorm"]
            p_o = nb["attention_o_proj"]
            p_lc = nb["loop_conditioning"]
            c_rms = sorted(_finite_float(c["s160_with_rna"]) for c in p_rms["crossings_at_a160"])
            max_wl1_dp = max(_finite_float(r["w_l1_worst_f16"]) for r in rows23)
            expect_line(
                "sec1_intro",
                f"Across the {s['header_tensor_count']} header tensors (`{s['total_params']:,}` parameters, snapshot `{s['snapshot_revision'][:12]}`), "
                f"the {s['scanned_matrix_count'] - s['counts']['mlp_down_proj']} non-`down_proj` matrices are scanned in FP64 from binary16 weights, "
                f"and all {s['counts']['mlp_down_proj']} MLP `down_proj` layers are computed with exact dyadic rational (`Fraction`) FP16 row-L1 sums "
                f"plus per-term `Q15.16` RNA drift (`K / 2^17`, equal to `3/32 = {dp['rna_drift_k12288']}` for `K = 12,288`):",
            )
            expect_line(
                "t1_post_rms",
                f"| Post-RMSNorm mixer projections | `{p_rms['count']}` | `L0.mixer.out_proj` | `{_finite_float(p_rms['max_w_l1']):.4f}` | "
                f"`{p_rms['overflow_at_a24']} / {p_rms['count']}` (`max {_finite_float(p_rms['s24_with_rna']):,.2f}`) | "
                f"`{p_rms['overflow_at_a160']} / {p_rms['count']}` (`L0`, `L2`, `L7.out_proj`: `{c_rms[0]:,.0f}–{c_rms[-1]:,.0f}`) |",
            )
            expect_line(
                "t1_o_proj",
                f"| Attention `o_proj` | `{p_o['count']}` | `L12.mixer.o_proj` | `{_finite_float(p_o['max_w_l1']):.4f}` | "
                f"`{p_o['overflow_at_a24']} / {p_o['count']}` (`max {_finite_float(p_o['s24_with_rna']):,.2f}`) | "
                f"`{p_o['overflow_at_a160']} / {p_o['count']}` (`L12.o_proj`: `{_finite_float(p_o['s160_with_rna']):,.2f}`) |",
            )
            expect_line(
                "t1_loop_cond",
                f"| Loop conditioning weights | `{p_lc['count']}` | `L37.loop_cond.down_proj` | `{_finite_float(p_lc['max_w_l1']):.4f}` | "
                f"`{p_lc['overflow_at_a24']} / {p_lc['count']}` (`max {_finite_float(p_lc['s24_with_rna']):,.2f}`) | "
                f"`{p_lc['overflow_at_a160']} / {p_lc['count']}` (`max {_finite_float(p_lc['s160_with_rna']):,.2f}`) |",
            )
            expect_line(
                "t1_down_proj",
                f"| MLP `down_proj` (`[3072, 12288]`) | `{s['counts']['mlp_down_proj']}` | `L{dp['worst_layer']}.mixer.down_proj` | `{max_wl1_dp:.4f}` | "
                f"`{dp['fp16_bulk24_overflow_count']} / 23` (`{_finite_float(dp['fp16_bulk24_min']):,.2f}–{_finite_float(dp['fp16_bulk24_max']):,.2f}`) | "
                f"`{dp['fp16_uniform_a160_overflow_count']} / 23` (`{_finite_float(dp['fp16_uniform_a160_min']):,.2f}–{_finite_float(dp['fp16_uniform_a160_max']):,.2f}`) |",
            )

            # Table 2 (5 regime rows rebuilt verbatim from 23-layer CSV)
            l_b2_min = min(_finite_float(r["s_l1_a160_best2_peel_lut4"]) for r in rows23)
            l_b2_max = max(_finite_float(r["s_l1_a160_best2_peel_lut4"]) for r in rows23)
            nn_f_min = min(_finite_float(r["s_l1_nonneg_160_fp16"]) for r in rows23)
            nn_f_max = max(_finite_float(r["s_l1_nonneg_160_fp16"]) for r in rows23)
            nn_l_min = min(_finite_float(r["s_l1_nonneg_160_lut4"]) for r in rows23)
            nn_l_max = max(_finite_float(r["s_l1_nonneg_160_lut4"]) for r in rows23)
            u2_f_min = min(_finite_float(r["s_l1_unpeeled_2spike160_bulk24_coarse_fp16"]) for r in rows23)
            u2_f_max = max(_finite_float(r["s_l1_unpeeled_2spike160_bulk24_coarse_fp16"]) for r in rows23)
            u2_l_min = min(_finite_float(r["s_l1_unpeeled_2spike160_bulk24_coarse_lut4"]) for r in rows23)
            u2_l_max = max(_finite_float(r["s_l1_unpeeled_2spike160_bulk24_coarse_lut4"]) for r in rows23)
            lu2_min = min(_finite_float(r["live_unpeeled_2spike_bulk24_val"]) for r in rows23)
            lu2_max = max(_finite_float(r["live_unpeeled_2spike_bulk24_val"]) for r in rows23)
            lp24_min = min(_finite_float(r["live_peel24_val"]) for r in rows23)
            lp24_max = max(_finite_float(r["live_peel24_val"]) for r in rows23)
            nn_pos_cnt = sum(1 for r in rows23 if r["live_wr_nonneg_160_status"] == "POS_INF")
            nn_neg_cnt = sum(1 for r in rows23 if r["live_wr_nonneg_160_status"] == "NEG_INF")
            nn_fin_cnt = sum(1 for r in rows23 if r["live_wr_nonneg_160_status"] == "FINITE")

            expect_line(
                "t2_E1a",
                f"| E1a: Uniform signed `+-160` (0 peeled) | `{_finite_float(dp['fp16_uniform_a160_min']):,.2f}–{_finite_float(dp['fp16_uniform_a160_max']):,.2f}` | "
                f"`{dp['fp16_uniform_a160_overflow_count']} / 23` | `{_finite_float(dp['lut4_uniform_a160_min']):,.2f}–{_finite_float(dp['lut4_uniform_a160_max']):,.2f}` | "
                f"`{dp['lut4_uniform_a160_overflow_count']} / 23` | `23 / 23` `+inf` (`0x7c00`) |",
            )
            expect_line(
                "t2_E1b",
                f"| E1b: Uniform signed `+-160`, best 2 cols peeled | `{_finite_float(dp['fp16_uniform_a160_best2_peel_min']):,.2f}–{_finite_float(dp['fp16_uniform_a160_best2_peel_max']):,.2f}` | "
                f"`{dp['fp16_uniform_a160_best2_peel_overflow_count']} / 23` | `{l_b2_min:,.2f}–{l_b2_max:,.2f}` | "
                f"`{dp['lut4_uniform_a160_best2_peel_overflow_count']} / 23` | Unsafe without bulk reduction |",
            )
            expect_line(
                "t2_E2",
                f"| E2: Nonnegative squared-ReLU box `[0, 160]` | `{nn_f_min:,.2f}–{nn_f_max:,.2f}` | "
                f"`{dp['fp16_nonneg_box_160_overflow_count']} / 23` | `{nn_l_min:,.2f}–{nn_l_max:,.2f}` | "
                f"`{dp['lut4_nonneg_box_160_overflow_count']} / 23` | `{nn_pos_cnt + nn_neg_cnt} / 23` `+-inf` (`L1..L13`, `L36`), `{nn_fin_cnt} / 23` finite |",
            )
            expect_line(
                "t2_E3",
                f"| E3: Unpeeled 2 spikes (`<=160`) + bulk (`<=24`), 0 peeled | `{u2_f_min:,.2f}–{u2_f_max:,.2f}` | "
                f"**`{dp['fp16_unpeeled_2spike160_bulk24_overflow_count']} / 23`** | `{u2_l_min:,.2f}–{u2_l_max:,.2f}` | "
                f"**`{dp['lut4_unpeeled_2spike160_bulk24_overflow_count']} / 23`** | `23 / 23` finite (`{lu2_min:,.0f}–{lu2_max:,.0f}`) |",
            )
            expect_line(
                "t2_E4",
                f"| E4: Bulk (`<=24`), 2 spikes peeled | `{_finite_float(dp['fp16_bulk24_min']):,.2f}–{_finite_float(dp['fp16_bulk24_max']):,.2f}` | "
                f"**`{dp['fp16_bulk24_overflow_count']} / 23`** | `{_finite_float(dp['lut4_bulk24_min']):,.2f}–{_finite_float(dp['lut4_bulk24_max']):,.2f}` | "
                f"**`0 / 23`** | `23 / 23` finite (`{lp24_min:,.0f}–{lp24_max:,.0f}`) |",
            )

            # Section 1 numbered findings (3 full lines)
            in_wl1 = [_finite_float(r["w_l1_worst_f16"]) for r in rows23 if _exact_int(r["layer"]) in EXPECTED_INPUT_NONLOOP_LAYERS]
            out_wl1 = [_finite_float(r["w_l1_worst_f16"]) for r in rows23 if _exact_int(r["layer"]) >= 38]
            l36_wl1 = next(_finite_float(r["w_l1_worst_f16"]) for r in rows23 if _exact_int(r["layer"]) == 36)
            expect_line(
                "sec1_b1",
                f"1. **Envelope change vs peeling:** The `{_finite_float(dp['fp16_bound_ratio_min']):.6f}–{_finite_float(dp['fp16_bound_ratio_max']):.6f}x` bound drop "
                f"(including `3/32` RNA drift) comes from tightening the bulk envelope from `160` to `24`. Peeling two channels from a uniform `+-160` vector "
                f"still leaves `{dp['fp16_uniform_a160_best2_peel_overflow_count']} / 23` layers overflowing (`>= {_finite_float(dp['fp16_uniform_a160_best2_peel_min']):,.2f}`). "
                f"Under a 2-spike (`<=160`) plus bounded bulk (`<=24`) envelope, all `23 / 23` layers stay safe with zero peeling "
                f"(`max <= {u2_f_max:,.2f}` FP16, certifying up to `{dp['fp16_min_safe_160_spikes_unpeeled']}` arbitrary `160`-spikes, and "
                f"`max <= {u2_l_max:,.2f}` LUT4, certifying up to `{dp['lut4_min_safe_160_spikes_unpeeled']:,}` arbitrary `160`-spikes).",
            )
            expect_line(
                "sec1_b2",
                f"2. **Nonnegative `relu2` box and global `alpha`:** Under Dory's nonnegative squared-ReLU box `[0, 160]`, only `{dp['fp16_nonneg_box_160_overflow_count']} / 23` "
                f"layers (`L1, L3, L6, L8, L10, L13, L36`) cross `32,768` on both `W` and `W_hat`, verified live using single-sign worst vertices "
                f"(`{nn_pos_cnt}` `+inf`, `{nn_neg_cnt}` `-inf`, `{nn_fin_cnt}` finite). Slice-calibrated global `alpha = 0x3ad1` "
                f"(`fp16(160 * 0x3ad1) = 136.375`, unrounded `136.328`) leaves the same `{dp['fp16_alpha_slice_0x3ad1_overflow_count']} / 23` layers overflowing live ANE, "
                f"while layer-optimal `alpha_L` keeps `23 / 23` finite.",
            )
            expect_line(
                "sec1_b3",
                f"3. **Repeated worst-row coordinates:** All `6 / 6` `input_nonloop` layers (`L1..L13`) share worst output row `{dp['input_nonloop_shared_worst_row']}` "
                f"(`w_l1 = {min(in_wl1):.2f}–{max(in_wl1):.2f}`), `L29`, `L31`, and `L36` share row `1190` (`{l36_wl1:.2f}` at `L36`), "
                f"and the seven `output_nonloop` layers (`L38..L51`) have similar worst-row norms (`{min(out_wl1):.2f}–{max(out_wl1):.2f}`) across seven distinct row indices.",
            )

            # Table 3 (6 Experiment B rows rebuilt cell-by-cell from CSV!)
            def _eb(l: int, wf: str, rg: str, arm: str, col: str) -> float:
                return _finite_float(exp_b_by_key[(l, wf, rg, arm)][col])

            def _ebp(l: int, wf: str, rg: str, arm: str) -> int:
                return _exact_int(exp_b_by_key[(l, wf, rg, arm)]["p_gain"])

            for lbl, l_idx in (("t3_L3_fp16", 3), ("t3_L29_fp16", 29)):
                expect_line(
                    lbl,
                    f"| `L{l_idx}` `smallbulk` (`FP16`, `orig W` RMSE) | "
                    f"`{_eb(l_idx,'fp16','signed_2spike_smallbulk','arm1_global_alphaL_host_unscale','rmse_vs_orig_w_fp64'):.6f}` | "
                    f"`{_eb(l_idx,'fp16','signed_2spike_smallbulk','arm2_unpeeled_unscaled_p0','rmse_vs_orig_w_fp64'):.6f}` | "
                    f"`{_eb(l_idx,'fp16','signed_2spike_smallbulk','arm4_adaptive_2p_only_k0','rmse_vs_orig_w_fp64'):.6f}` (`p={_ebp(l_idx,'fp16','signed_2spike_smallbulk','arm4_adaptive_2p_only_k0')}`) | "
                    f"`{_eb(l_idx,'fp16','signed_2spike_smallbulk','arm3a_2ch_peel_mag_what_p0','rmse_vs_orig_w_fp64'):.6f}` | "
                    f"`{_eb(l_idx,'fp16','signed_2spike_smallbulk','arm3b_2ch_peel_mag_origw_p0','rmse_vs_orig_w_fp64'):.6f}` | "
                    f"**`{_eb(l_idx,'fp16','signed_2spike_smallbulk','arm5a_adaptive_2p_plus_2ch_mag_origw','rmse_vs_orig_w_fp64'):.2e}`** (`p={_ebp(l_idx,'fp16','signed_2spike_smallbulk','arm5a_adaptive_2p_plus_2ch_mag_origw')}`) | "
                    f"n/a: selector has no signal on `FP16` (raw `{_eb(l_idx,'fp16','signed_2spike_smallbulk','arm5b_adaptive_2p_plus_2ch_err_origw','rmse_vs_orig_w_fp64'):.6f}`) |",
                )
            expect_line(
                "t3_L3_lut4_orig",
                f"| `L3` `smallbulk` (`LUT4`, `orig W` RMSE) | "
                f"`{_eb(3,'lut4_g64_out','signed_2spike_smallbulk','arm1_global_alphaL_host_unscale','rmse_vs_orig_w_fp64'):.6f}` | "
                f"`{_eb(3,'lut4_g64_out','signed_2spike_smallbulk','arm2_unpeeled_unscaled_p0','rmse_vs_orig_w_fp64'):.6f}` | "
                f"`{_eb(3,'lut4_g64_out','signed_2spike_smallbulk','arm4_adaptive_2p_only_k0','rmse_vs_orig_w_fp64'):.6f}` (`p={_ebp(3,'lut4_g64_out','signed_2spike_smallbulk','arm4_adaptive_2p_only_k0')}`) | "
                f"`{_eb(3,'lut4_g64_out','signed_2spike_smallbulk','arm3a_2ch_peel_mag_what_p0','rmse_vs_orig_w_fp64'):.6f}` | "
                f"`{_eb(3,'lut4_g64_out','signed_2spike_smallbulk','arm3b_2ch_peel_mag_origw_p0','rmse_vs_orig_w_fp64'):.6f}` | "
                f"**`{_eb(3,'lut4_g64_out','signed_2spike_smallbulk','arm5a_adaptive_2p_plus_2ch_mag_origw','rmse_vs_orig_w_fp64'):.6f}`** (`p={_ebp(3,'lut4_g64_out','signed_2spike_smallbulk','arm5a_adaptive_2p_plus_2ch_mag_origw')}`) | "
                f"**`{_eb(3,'lut4_g64_out','signed_2spike_smallbulk','arm5b_adaptive_2p_plus_2ch_err_origw','rmse_vs_orig_w_fp64'):.6f}`** (`p={_ebp(3,'lut4_g64_out','signed_2spike_smallbulk','arm5b_adaptive_2p_plus_2ch_err_origw')}`) |",
            )
            expect_line(
                "t3_L3_lut4_what",
                f"| `L3` `smallbulk` (`LUT4`, `W_hat` RMSE) | "
                f"`{_eb(3,'lut4_g64_out','signed_2spike_smallbulk','arm1_global_alphaL_host_unscale','rmse_vs_w_hat_fp64'):.6f}` | "
                f"`{_eb(3,'lut4_g64_out','signed_2spike_smallbulk','arm2_unpeeled_unscaled_p0','rmse_vs_w_hat_fp64'):.6f}` | "
                f"`{_eb(3,'lut4_g64_out','signed_2spike_smallbulk','arm4_adaptive_2p_only_k0','rmse_vs_w_hat_fp64'):.6f}` (`p={_ebp(3,'lut4_g64_out','signed_2spike_smallbulk','arm4_adaptive_2p_only_k0')}`) | "
                f"`{_eb(3,'lut4_g64_out','signed_2spike_smallbulk','arm3a_2ch_peel_mag_what_p0','rmse_vs_w_hat_fp64'):.6f}` | -- | -- | -- |",
            )
            for lbl, l_idx in (("t3_L27_relu2", 27), ("t3_L38_relu2", 38)):
                rg = "nonneg_relu2_2spike_bulk24"
                expect_line(
                    lbl,
                    f"| `L{l_idx}` `relu2 bulk24` (`LUT4`, `orig W` RMSE / `Linf`) | "
                    f"`{_eb(l_idx,'lut4_g64_out',rg,'arm1_global_alphaL_host_unscale','rmse_vs_orig_w_fp64'):.3f} / {_eb(l_idx,'lut4_g64_out',rg,'arm1_global_alphaL_host_unscale','linf_vs_orig_w_fp64'):.2f}` | "
                    f"`{_eb(l_idx,'lut4_g64_out',rg,'arm2_unpeeled_unscaled_p0','rmse_vs_orig_w_fp64'):.3f} / {_eb(l_idx,'lut4_g64_out',rg,'arm2_unpeeled_unscaled_p0','linf_vs_orig_w_fp64'):.2f}` | "
                    f"`{_eb(l_idx,'lut4_g64_out',rg,'arm4_adaptive_2p_only_k0','rmse_vs_orig_w_fp64'):.3f} / {_eb(l_idx,'lut4_g64_out',rg,'arm4_adaptive_2p_only_k0','linf_vs_orig_w_fp64'):.2f}` (`p={_ebp(l_idx,'lut4_g64_out',rg,'arm4_adaptive_2p_only_k0')}`) | "
                    f"`{_eb(l_idx,'lut4_g64_out',rg,'arm3a_2ch_peel_mag_what_p0','rmse_vs_orig_w_fp64'):.3f} / {_eb(l_idx,'lut4_g64_out',rg,'arm3a_2ch_peel_mag_what_p0','linf_vs_orig_w_fp64'):.2f}` | "
                    f"`{_eb(l_idx,'lut4_g64_out',rg,'arm3b_2ch_peel_mag_origw_p0','rmse_vs_orig_w_fp64'):.3f} / {_eb(l_idx,'lut4_g64_out',rg,'arm3b_2ch_peel_mag_origw_p0','linf_vs_orig_w_fp64'):.2f}` | "
                    f"**`{_eb(l_idx,'lut4_g64_out',rg,'arm5a_adaptive_2p_plus_2ch_mag_origw','rmse_vs_orig_w_fp64'):.3f}`** / `{_eb(l_idx,'lut4_g64_out',rg,'arm5a_adaptive_2p_plus_2ch_mag_origw','linf_vs_orig_w_fp64'):.2f}` (`p={_ebp(l_idx,'lut4_g64_out',rg,'arm5a_adaptive_2p_plus_2ch_mag_origw')}`) | "
                    f"`{_eb(l_idx,'lut4_g64_out',rg,'arm5b_adaptive_2p_plus_2ch_err_origw','rmse_vs_orig_w_fp64'):.3f}` / **`{_eb(l_idx,'lut4_g64_out',rg,'arm5b_adaptive_2p_plus_2ch_err_origw','linf_vs_orig_w_fp64'):.2f}`** (`p={_ebp(l_idx,'lut4_g64_out',rg,'arm5b_adaptive_2p_plus_2ch_err_origw')}`) |",
                )

            # Section 2 numbered findings (4 full lines)
            r_a1_a2 = [_eb(l, wf, rg, "arm1_global_alphaL_host_unscale", "rmse_vs_w_hat_fp64") / _eb(l, wf, rg, "arm2_unpeeled_unscaled_p0", "rmse_vs_w_hat_fp64") for l in REP_LAYERS for wf in ("fp16", "lut4_g64_out") for rg in EXPECTED_REGIMES]
            nn_linf_worse = sum(1 for l in REP_LAYERS for wf in ("fp16", "lut4_g64_out") if _eb(l, wf, "nonneg_relu2_2spike_bulk24", "arm2_unpeeled_unscaled_p0", "linf_vs_w_hat_fp64") > _eb(l, wf, "nonneg_relu2_2spike_bulk24", "arm1_global_alphaL_host_unscale", "linf_vs_w_hat_fp64"))
            ez_cuts = [_finite_float(r["sb64_unpeeled_p0_ez_prods"]) / _finite_float(r["sb64_adaptive_2p_only_ez_prods"]) for r in rows23]
            ez_unp = [_finite_float(r["sb64_unpeeled_p0_ez_prods"]) for r in rows23]
            ez_2p = [_finite_float(r["sb64_adaptive_2p_only_ez_prods"]) for r in rows23]
            a4_wh = [_eb(l, wf, "signed_2spike_smallbulk", "arm4_adaptive_2p_only_k0", "rmse_vs_w_hat_fp64") for l in REP_LAYERS for wf in ("fp16", "lut4_g64_out")]
            a2_wh = [_eb(l, wf, "signed_2spike_smallbulk", "arm2_unpeeled_unscaled_p0", "rmse_vs_w_hat_fp64") for l in REP_LAYERS for wf in ("fp16", "lut4_g64_out")]
            l_sb_a2 = [_eb(l, "lut4_g64_out", "signed_2spike_smallbulk", "arm2_unpeeled_unscaled_p0", "rmse_vs_orig_w_fp64") for l in REP_LAYERS]
            l_sb_a5a = [_eb(l, "lut4_g64_out", "signed_2spike_smallbulk", "arm5a_adaptive_2p_plus_2ch_mag_origw", "rmse_vs_orig_w_fp64") for l in REP_LAYERS]
            f5a_v = [_eb(l, "fp16", "signed_2spike_smallbulk", "arm5a_adaptive_2p_plus_2ch_mag_origw", "rmse_vs_orig_w_fp64") for l in REP_LAYERS]
            f5a_l = [_eb(l, "fp16", "signed_2spike_smallbulk", "arm5a_adaptive_2p_plus_2ch_mag_origw", "linf_vs_orig_w_fp64") for l in REP_LAYERS]
            f_a4_5a = [_eb(l, "fp16", "signed_2spike_smallbulk", "arm4_adaptive_2p_only_k0", "rmse_vs_orig_w_fp64") / _eb(l, "fp16", "signed_2spike_smallbulk", "arm5a_adaptive_2p_plus_2ch_mag_origw", "rmse_vs_orig_w_fp64") for l in REP_LAYERS]
            f_a3b_5a = [_eb(l, "fp16", "signed_2spike_smallbulk", "arm3b_2ch_peel_mag_origw_p0", "rmse_vs_orig_w_fp64") / _eb(l, "fp16", "signed_2spike_smallbulk", "arm5a_adaptive_2p_plus_2ch_mag_origw", "rmse_vs_orig_w_fp64") for l in REP_LAYERS]
            l_a2_5a = [_eb(l, "lut4_g64_out", "signed_2spike_smallbulk", "arm2_unpeeled_unscaled_p0", "rmse_vs_orig_w_fp64") / _eb(l, "lut4_g64_out", "signed_2spike_smallbulk", "arm5a_adaptive_2p_plus_2ch_mag_origw", "rmse_vs_orig_w_fp64") for l in REP_LAYERS]
            l_a2_3b = [_eb(l, "lut4_g64_out", "signed_2spike_smallbulk", "arm2_unpeeled_unscaled_p0", "rmse_vs_orig_w_fp64") / _eb(l, "lut4_g64_out", "signed_2spike_smallbulk", "arm3b_2ch_peel_mag_origw_p0", "rmse_vs_orig_w_fp64") for l in REP_LAYERS]
            l_a3b_5a = [_eb(l, "lut4_g64_out", "signed_2spike_smallbulk", "arm3b_2ch_peel_mag_origw_p0", "rmse_vs_orig_w_fp64") / _eb(l, "lut4_g64_out", "signed_2spike_smallbulk", "arm5a_adaptive_2p_plus_2ch_mag_origw", "rmse_vs_orig_w_fp64") for l in REP_LAYERS]
            l3_cols = {a: exp_b_by_key[(3, "fp16", "signed_2spike_smallbulk", a)]["peel_cols"] for a in ("arm5a_adaptive_2p_plus_2ch_mag_origw", "arm5b_adaptive_2p_plus_2ch_err_origw")}
            l27_cut = (1.0 - _eb(27, "lut4_g64_out", "nonneg_relu2_2spike_bulk24", "arm5b_adaptive_2p_plus_2ch_err_origw", "linf_vs_orig_w_fp64") / _eb(27, "lut4_g64_out", "nonneg_relu2_2spike_bulk24", "arm5a_adaptive_2p_plus_2ch_mag_origw", "linf_vs_orig_w_fp64")) * 100.0
            l38_cut = (1.0 - _eb(38, "lut4_g64_out", "nonneg_relu2_2spike_bulk24", "arm5b_adaptive_2p_plus_2ch_err_origw", "linf_vs_orig_w_fp64") / _eb(38, "lut4_g64_out", "nonneg_relu2_2spike_bulk24", "arm5a_adaptive_2p_plus_2ch_mag_origw", "linf_vs_orig_w_fp64")) * 100.0
            l2_diffs = [(1.0 - _eb(l, "lut4_g64_out", "nonneg_relu2_2spike_bulk24", "arm5a_adaptive_2p_plus_2ch_mag_origw", "rmse_vs_orig_w_fp64") / _eb(l, "lut4_g64_out", "nonneg_relu2_2spike_bulk24", "arm5b_adaptive_2p_plus_2ch_err_origw", "rmse_vs_orig_w_fp64")) * 100.0 for l in (27, 38)]

            expect_line(
                "sec2_b1",
                f"1. **Unpeeled `p = 0` beats `global_alphaL` in RMSE:** Skipping unnecessary global prescaling (`arm2`) cuts live `W_hat` RMSE "
                f"`{min(r_a1_a2):.2f}x–{max(r_a1_a2):.2f}x` across all four layers with zero extra work, though `Linf` worsens in `{nn_linf_worse} / 8` nonnegative `bulk24` cases.",
            )
            expect_line(
                "sec2_b2",
                f"2. **FP16 output mantissa wall limits `2^p` alone (`arm4`):** On `smallbulk`, `2^p` alone (`p = 5–6`, `0` peeled) cuts `V022` early-zero counts "
                f"`{min(ez_cuts):.1f}x–{max(ez_cuts):.1f}x` (`{min(ez_unp):,.0f}–{max(ez_unp):,.0f} -> {min(ez_2p):.0f}–{max(ez_2p):.0f}` across all 23 layers) "
                f"and beats `arm2` (`{min(a4_wh):.5f}–{max(a4_wh):.5f}` vs `{min(a2_wh):.5f}–{max(a2_wh):.5f}` `W_hat` RMSE). Because two giant spikes remain in ANE, "
                f"the 10-bit FP16 output mantissa ULP stays pinned to the spike output magnitude (`~0.001` floor), and on `LUT4` the spike weight-quantization error "
                f"`(W - W_hat)[:, spike] * 160` dominates end-to-end RMSE (`{min(l_sb_a2):.3f}–{max(l_sb_a2):.3f}`).",
            )
            expect_line(
                "sec2_b3",
                f"3. **Combined `2^p` and 2-channel original-`W` correction (`arm5a`):** Peeling the two spikes removes their output-mantissa masking, unlocks `p = 10` "
                f"(`1,024x` gain), and removes their LUT4 weight error. On `FP16` `smallbulk`, live ANE RMSE drops to **`{min(f5a_v):.2e}–{max(f5a_v):.2e}`** "
                f"(`Linf = {min(f5a_l):.2e}–{max(f5a_l):.2e}`, `{min(f_a4_5a):.0f}x–{max(f_a4_5a):.0f}x` lower than `2^p` alone and `{min(f_a3b_5a):.0f}x–{max(f_a3b_5a):.0f}x` "
                f"lower than `p = 0` peeling across all four layers), so on `FP16` the gain does the work.",
            )
            expect_line(
                "sec2_b3_lut4",
                f"4. **On `LUT4` the CPU correction does almost all the work, not `2^p`:** The same original-`W` correction at `p = 0` (`arm3b`) already cuts `smallbulk` RMSE "
                f"`{min(l_a2_3b):.1f}x–{max(l_a2_3b):.1f}x` against `arm2`. Adding `2^p` (`arm5a`) lowers it by only another `{(min(l_a3b_5a)-1)*100:.1f}%–{(max(l_a3b_5a)-1)*100:.1f}%`. "
                f"Together they give `{min(l_a2_5a):.1f}x–{max(l_a2_5a):.1f}x` (`{min(l_sb_a2):.3f}–{max(l_sb_a2):.3f} -> {min(l_sb_a5a):.5f}–{max(l_sb_a5a):.5f}`).",
            )
            expect_line(
                "sec2_b4",
                f"5. **Error-weighted `d_j * |x_j|` (`arm5b`) vs magnitude `|x_j|` (`arm5a`):** On `smallbulk`, both select the two spikes identically on `4 / 4` LUT4 layers. "
                f"On `nonneg_relu2_2spike_bulk24`, `d_j = ||W_{{:j}} - W_hat_{{:j}}||_inf` selects different bulk columns on `L27` and `L38`, cutting end-to-end `Linf` by "
                f"**`{l27_cut:.1f}%`** (`{_eb(27,'lut4_g64_out','nonneg_relu2_2spike_bulk24','arm5a_adaptive_2p_plus_2ch_mag_origw','linf_vs_orig_w_fp64'):.2f} -> "
                f"{_eb(27,'lut4_g64_out','nonneg_relu2_2spike_bulk24','arm5b_adaptive_2p_plus_2ch_err_origw','linf_vs_orig_w_fp64'):.2f}`) and **`{l38_cut:.1f}%`** "
                f"(`{_eb(38,'lut4_g64_out','nonneg_relu2_2spike_bulk24','arm5a_adaptive_2p_plus_2ch_mag_origw','linf_vs_orig_w_fp64'):.2f} -> "
                f"{_eb(38,'lut4_g64_out','nonneg_relu2_2spike_bulk24','arm5b_adaptive_2p_plus_2ch_err_origw','linf_vs_orig_w_fp64'):.2f}`) while magnitude selection keeps "
                f"`{min(l2_diffs):.1f}%–{max(l2_diffs):.1f}%` lower L2 RMSE because `Linf` column scores optimize worst-row error rather than L2 norm.",
            )
            expect_line(
                "sec2_b5",
                f"6. **`arm5b` means nothing on `FP16`:** There `d_j` is only the binary16 rounding error of BF16 weights, which is almost always zero. "
                f"The selector then picks unrelated columns (`{l3_cols['arm5b_adaptive_2p_plus_2ch_err_origw']}` on `L3` instead of the spikes `{l3_cols['arm5a_adaptive_2p_plus_2ch_mag_origw']}`). "
                f"The CSV keeps those rows, but they are not evidence about the method.",
            )

            # Section 3 intro + Table 4 (8 energy rows) + summary paragraph
            gpu_min_all = min(_finite_float(b["gpu_avg_watts"]) for b in burst_rows_all)
            gpu_max_all = max(_finite_float(b["gpu_avg_watts"]) for b in burst_rows_all)
            expect_line(
                "sec3_intro",
                f"Three randomized interleaved rounds per layer (`36 / 36` accepted bursts in `data/full_matrix_lut4_energy_bursts.csv`, aggregated in "
                f"`data/full_matrix_lut4_energy_live_ane.csv`) run the exact same matched `x_r1` (`nonneg_relu2_2spike_bulk24`) input across all three arms. "
                f"Every burst enforces `0.0 < gpu_avg_watts < 1.5 W` (observed `{gpu_min_all:.2f}–{gpu_max_all:.2f} W`, zero zero-watt ticks), `smc_ticks_seen >= 2`, "
                f"`smc_valid_samples >= 2` complete four-rail post-tick-2 frames, `PSVR < PSTR`, and fail-closed abort on retry exhaustion. Quiet idle baseline measured "
                f"`PHPC + PMVR = {_finite_float(idle['smc_soc_phpc_pmvr_w']):.2f} W`, `PSVR = {_finite_float(idle['smc_psvr_w']):.2f} W`, "
                f"`PSTR = {_finite_float(idle['smc_pstr_w']):.2f} W`:",
            )
            short_roles = {3: "worst", 29: "median", 27: "lightest", 38: "output"}
            dcs_f, dcs_l, lat_r, soc_r, psvr_r, p3_m, p3_s, s3_m = [], [], [], [], [], [], [], []
            for l_idx in (3, 29, 27, 38):
                af = agg_by_la[(l_idx, "fp16_unscaled_conv")]
                al = agg_by_la[(l_idx, "lut4_g64_out_unscaled_conv")]
                a3 = agg_by_la[(l_idx, "lut4_g64_out_global_alphaL_3op")]
                dcs_f.append(_finite_float(af["ane0_dcs_rd_mib_median"]))
                dcs_l.append(_finite_float(al["ane0_dcs_rd_mib_median"]))
                lat_r.append(_finite_float(af["p50_us_median"]) / _finite_float(al["p50_us_median"]))
                soc_r.append(_finite_float(af["soc_mj_per_layer_median"]) / _finite_float(al["soc_mj_per_layer_median"]))
                psvr_r.append(_finite_float(af["psvr_mj_per_layer_median"]) / _finite_float(al["psvr_mj_per_layer_median"]))
                p3_m.append(_finite_float(a3["p50_us_median"]))
                p3_s.append(_finite_float(a3["p50_us_spread"]))
                s3_m.append(_finite_float(a3["soc_mj_per_layer_median"]))
                for row_a in (af, al):
                    expect_line(
                        f"t4_L{l_idx}_{row_a['arm']}",
                        f"| `L{l_idx}` (`{short_roles[l_idx]}`) | `{row_a['arm']}` (`{row_a['ane_ops']}/{row_a['cpu_ops']}`) | "
                        f"`{_finite_float(row_a['p50_us_median']):,.1f}` (`{_finite_float(row_a['p50_us_spread']):.1f}`) | "
                        f"`{_finite_float(row_a['ane0_dcs_rd_mib_median']):.2f}` | "
                        f"`{_finite_float(row_a['soc_mj_per_layer_median']):.2f}` (`{_finite_float(row_a['soc_mj_per_layer_spread']):.2f}`) | "
                        f"`{_finite_float(row_a['psvr_mj_per_layer_median']):.2f}` (`{_finite_float(row_a['psvr_mj_per_layer_spread']):.2f}`) | "
                        f"`{_finite_float(row_a['gpu_avg_watts_max']):.2f}` |",
                    )
            dcs_ratios = [f / l for f, l in zip(dcs_f, dcs_l)]
            expect_line(
                "sec3_energy_summary",
                f"Native `lut4_g64_out` (`{min(dcs_l):.2f}–{max(dcs_l):.2f} MiB`) cuts physical ANE DRAM reads `{min(dcs_ratios):.2f}x–{max(dcs_ratios):.2f}x`, "
                f"cuts median ANE latency `{min(lat_r):.2f}x–{max(lat_r):.2f}x`, and cuts median `PHPC + PMVR` SoC energy `{min(soc_r):.2f}x–{max(soc_r):.2f}x` "
                f"(`{min(psvr_r):.2f}x–{max(psvr_r):.2f}x` on `PSVR`). The 3-op `lut4_g64_out_global_alphaL_3op` arm measured `{min(p3_m):.1f}–{max(p3_m):.1f} us` "
                f"median (spread `{min(p3_s):.1f}–{max(p3_s):.1f} us`, `{min(s3_m):.2f}–{max(s3_m):.2f} mJ` SoC).",
            )

            # Section 3 CPU overhead & memory budget bullets (all 5 full lines!)
            g50 = _finite_float(cpu_ov["gain_only_k0_192_scale_unscale_p50"])
            g95 = _finite_float(cpu_ov["gain_only_k0_192_scale_unscale_p95"])
            sfast = _finite_float(cpu_ov["scan_cert_fast_192_p50"])
            samx = _finite_float(cpu_ov["scan_cert_table_amx_p50"])
            serr = _finite_float(cpu_ov["scan_cert_err_amx_p50"])
            ssca = _finite_float(cpu_ov["scan_cert_table_scalar_p50"])
            pk50 = _finite_float(cpu_ov["packed_18mb_strided_2col_extract_merge_what_only_p50"])
            pk95 = _finite_float(cpu_ov["packed_18mb_strided_2col_extract_merge_what_only_p95"])
            sh50 = _finite_float(cpu_ov["sidecar_256col_fp16_hit_only_p50"])
            sh95 = _finite_float(cpu_ov["sidecar_256col_fp16_hit_only_p95"])
            sm50 = _finite_float(cpu_ov["sidecar_256col_fp16_mixed_fallback_p50"])
            smmu = _finite_float(cpu_ov["sidecar_256col_fp16_mixed_fallback_mean"])
            sm95 = _finite_float(cpu_ov["sidecar_256col_fp16_mixed_fallback_p95"])
            comb_pk = sfast + pk50
            comb_sh = sfast + sh50
            ane_ref = 690.0

            expect_line(
                "sec3_cpu_gain",
                f"- **`2^p` gain alone (`k = 0`, `384 B/layer` `L_max_g` = `{wm['exp_b_lmax_192_table_23layers_bytes']:,} B` / 23 layers):** "
                f"`{g50:.2f} us` p50 (`{g95:.2f} us` p95) for group maxima, `p` certification, input scaling, and output unscaling (`{g50/ane_ref*100:.1f}%` of `690 us` ANE latency).",
            )
            expect_line(
                "sec3_cpu_scan",
                f"- **Dynamic top-2 scan + `2^p` certification:** `{ssca:.2f} us` naive scalar `[3072, 192]`, `{samx:.2f} us` AMX `cblas_sgemv` "
                f"(`{serr:.2f} us` error-weighted, where the full `[3072, 192]` FP16 table takes `1.125 MiB/layer` / `{_finite_float(wm['exp_b_full_group_table_23layers_mib']):.3f} MiB` "
                f"for 23 layers), or `{sfast:.2f} us` using the compact `L_max_g[192]` upper bound (`384 B/layer`).",
            )
            expect_line(
                "sec3_cpu_packed",
                f"- **Packed `18 MiB` strided nibble unpack (`0 B` extra weights, restores `W_hat` only):** `{pk50:.2f} us` p50 (`{pk95:.2f} us` p95), "
                f"or `{comb_pk:.2f} us` when the separately measured `L_max_g` scan median is added (`{comb_pk/ane_ref*100:.1f}%` of `690 us` ANE, not a measured combined path). Because this path restores `W_hat` rather than original `W`, "
                f"live LUT4 `smallbulk` RMSE against original `W` stays at `{min(l_sb_a2):.3f}–{max(l_sb_a2):.3f}` (matching `arm3a`), "
                f"not `arm5a`'s `{min(l_sb_a5a):.5f}–{max(l_sb_a5a):.5f}`.",
            )
            expect_line(
                "sec3_cpu_sidecar",
                f"- **True `__fp16` (`1.5 MiB/layer`, `{cpu_ov['sidecar_256col_fp16_bytes']:,} B`) 256-column original-`W` sidecar "
                f"(`{_finite_float(wm['exp_b_budgeted_256col_sidecar_23layers_mib']):.2f} MiB` across 23 layers, or "
                f"`{_finite_float(wm['exp_b_budgeted_128col_sidecar_23layers_mib']):.2f} MiB` with `128` columns):** This benchmark times synthetic buffers only. "
                f"On hits its accuracy is expected to match `arm5a` (`{min(l_sb_a5a):.5f}–{max(l_sb_a5a):.5f}`), but that was not measured, because `arm5a` adds the two columns in host FP64. At `100%` hit rate "
                f"(`{cpu_ov['sidecar_hit_only_both_present']} / 200` both-present), restoration takes `{sh50:.2f} us` p50 (`{sh95:.2f} us` p95), "
                f"or `{comb_sh:.2f} us` when the separate `L_max_g` scan median is added (`{comb_sh/ane_ref*100:.1f}%` of `690 us` ANE).",
            )
            expect_line(
                "sec3_cpu_sidecar_mixed",
                f"- **Sidecar with misses:** Under a mixed hit/miss workload "
                f"(`{cpu_ov['sidecar_mixed_both_present']}` both-present, `{cpu_ov['sidecar_mixed_one_present']}` one-present, "
                f"`{cpu_ov['sidecar_mixed_both_missing']}` both-missing, `{_finite_float(cpu_ov['sidecar_mixed_col_hit_rate'])*100:.1f}%` column hit rate) "
                f"where misses fall back to strided nibble unpack from the `18 MiB` packed `W_hat` buffer, restoration takes "
                f"`{sm50:.2f} us` p50 (`{smmu:.2f} us` mean, `{sm95:.2f} us` p95).",
            )
            expect_line(
                "sec3_mem",
                f"- **Weight-only footprint estimates:** `{_finite_float(wm['trunk_4_25bpw_plus_emb_lm_8bpw_gib']):.6f} GiB` (`4.25 bpw` trunk + `8 bpw` embed/head) "
                f"and `{_finite_float(wm['trunk_uniform_4_0013bpw_plus_emb_lm_8bpw_gib']):.6f} GiB` (uniform `4.0013 bpw` trunk baseline excluding shape-specific "
                f"LUT overhead and padding). A static 2-col FP16 sidecar across 23 layers is `{wm['static_2col_fp16_sidecar_23layers_bytes']:,} B` "
                f"(`{_finite_float(wm['static_2col_fp16_sidecar_pct_of_peer_release']):.5f}%` of the `{_finite_float(wm['peer_unified_release_gib']):.3f} GiB` peer release target).",
            )

            # Section 4 Lowering A/B/C bullets (both full lines!)
            live_tiles = [r for r in tile_rows if r["lowering"] != "loweringA_input_axis_64x2_cpu_trap"]
            t_linf = [_finite_float(r["max_abs_err_vs_w_hat_fp64"]) for r in live_tiles]
            t_orig = [_finite_float(r["rmse_vs_orig_w_fp64"]) for r in live_tiles]
            t_dcs_vals = [_finite_float(r["ane0_dcs_rd_mib_incl_anchor"]) for r in live_tiles]
            expect_line(
                "sec4_loweringA",
                "- **Input-axis control (`Lowering A`, `(64, 2, 1, 1, 16, 1)` on `L3`):** `MLComputePlan` selects `CPU` (`cpu_ops = 1`).",
            )
            expect_line(
                "sec4_loweringBC",
                f"- **Split-K `Lowering B` (`11 / 0` ANE) and `Lowering C` (`9 / 0` ANE):** All `{len(live_tiles)} / 8` live runs execute with `0` CPU ops "
                f"(`cos_vs_w_hat_fp64 = 1.000000`, `Linf_vs_w_hat = {min(t_linf):.6f}–{max(t_linf):.6f}`, `rmse_vs_orig_w = {min(t_orig):.6f}–{max(t_orig):.6f}`). "
                f"The `{min(t_dcs_vals):.2f}–{max(t_dcs_vals):.2f} MiB` `ane0_dcs_rd_mib_incl_anchor` read per iteration is dominated by the four `1024 x 1024` FP16 ANE anchor convs.",
            )

            _add(checks, "data_readme_parity", len(missing_lines) == 0, f"checked_lines=43, missing={missing_lines[:6]}")
        except Exception as exc:
            _add(checks, "data_readme_parity", False, f"error: {exc}")
    else:
        _add(checks, "data_readme_parity", False, "missing README.md or prerequisite datasets")


def run_verify(root: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    verify_part_e_exact(root, checks)
    verify_hygiene_and_manifest(root, checks)
    verify_live_datasets(root, checks)
    passed = sum(1 for c in checks if c["ok"])
    failed = [c["check"] for c in checks if not c["ok"]]
    return {
        "suite": "wave6_dory_23layer_live_ane_peel",
        "total_checks": len(checks),
        "passed": passed,
        "failed_count": len(failed),
        "failed": failed,
        "checks": checks,
    }


def _refresh_temp_manifest(tmp_root: Path) -> None:
    lines: list[str] = []
    for rel in sorted(
        p.relative_to(tmp_root).as_posix()
        for p in tmp_root.rglob("*")
        if p.is_file() and p.relative_to(tmp_root).as_posix() != "SHA256SUMS"
    ):
        h = hashlib.sha256((tmp_root / rel).read_bytes()).hexdigest()
        lines.append(f"{h}  {rel}")
    (tmp_root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run_fault_tests(root: Path) -> int:
    """27-case negative fault-injection self-test on isolated temp copies (covering all R2 & R3 Opus 5.6 probes)."""
    faults = [
        "nan_bound_in_23layer_csv",
        "lut4_e1_bounds_set_to_1_0",
        "safe_spike_count_set_to_nan",
        "live_e3_values_set_to_neg99999",
        "arm5a_p_gain_set_to_unsafe_15",
        "fp16_arm5a_rmse_raised_to_0_9",
        "gpu_watts_set_to_0_0",
        "wrong_shared_row_in_summary",
        "duplicate_row_in_exp_b_csv",
        "reversed_linf_in_exp_b_csv",
        "gpu_watts_1_9w_in_energy_burst",
        "bogus_agg_p50_min_in_energy_csv",
        "bad_hash_in_packed_tiles_csv",
        "readme_ratio_mismatch",
        "macho_binary_listed_in_manifest",
        "extra_unmanifested_file",
        "non_down_proj_nan_max_w_l1",
        "idle_smc_rejected_reads_nan",
        "mixed_sidecar_mean_negative",
        "tile_ane_ops_nan",
        "tile_dram_negative",
        "nonneg_e2_raised_10pct",
        "top2_cols_corrupted_to_0_1",
        "readme_l3_arm5a_cell_corrupted",
        "readme_hit_count_200_to_20",
        "cosine_above_one",
        "arm3b_rmse_raised_to_look_like_gain_effect",
    ]
    caught = 0
    for fault in faults:
        with tempfile.TemporaryDirectory() as td:
            troot = Path(td) / "study"
            shutil.copytree(root, troot)
            if fault == "nan_bound_in_23layer_csv":
                p = troot / "data" / "dory_23layer_exact_and_live_ane.csv"
                rows = _read_csv(p)
                rows[0]["s_l1_a160_with_rna"] = "nan"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "lut4_e1_bounds_set_to_1_0":
                p = troot / "data" / "dory_23layer_exact_and_live_ane.csv"
                rows = _read_csv(p)
                for r in rows:
                    r["s_l1_a160_lut4"] = "1.0"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "safe_spike_count_set_to_nan":
                p = troot / "data" / "dory_23layer_exact_and_live_ane.csv"
                rows = _read_csv(p)
                rows[0]["k_max_safe_160_spikes_fp16"] = "nan"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "live_e3_values_set_to_neg99999":
                p = troot / "data" / "dory_23layer_exact_and_live_ane.csv"
                rows = _read_csv(p)
                for r in rows:
                    r["live_unpeeled_2spike_bulk24_val"] = "-99999"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "arm5a_p_gain_set_to_unsafe_15":
                p = troot / "data" / "full_matrix_exp_b_accuracy_live_ane.csv"
                rows = _read_csv(p)
                for r in rows:
                    if r["arm"] == "arm5a_adaptive_2p_plus_2ch_mag_origw":
                        r["p_gain"] = "15"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "fp16_arm5a_rmse_raised_to_0_9":
                p = troot / "data" / "full_matrix_exp_b_accuracy_live_ane.csv"
                rows = _read_csv(p)
                for r in rows:
                    if r["weight_fmt"] == "fp16" and r["regime"] == "signed_2spike_smallbulk" and r["arm"] == "arm5a_adaptive_2p_plus_2ch_mag_origw":
                        r["rmse_vs_orig_w_fp64"] = "0.9"
                        r["linf_vs_orig_w_fp64"] = "1.2"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "gpu_watts_set_to_0_0":
                p = troot / "data" / "full_matrix_lut4_energy_bursts.csv"
                rows = _read_csv(p)
                for r in rows:
                    r["gpu_avg_watts"] = "0.0"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "wrong_shared_row_in_summary":
                p = troot / "data" / "dory_52layer_summary.json"
                d = json.loads(p.read_text(encoding="utf-8"))
                d["down_proj_23layer_regimes"]["input_nonloop_shared_worst_row"] = 999
                p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                _refresh_temp_manifest(troot)
            elif fault == "duplicate_row_in_exp_b_csv":
                p = troot / "data" / "full_matrix_exp_b_accuracy_live_ane.csv"
                lines = p.read_text(encoding="utf-8").splitlines()
                lines[2] = lines[1]
                p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                _refresh_temp_manifest(troot)
            elif fault == "reversed_linf_in_exp_b_csv":
                p = troot / "data" / "full_matrix_exp_b_accuracy_live_ane.csv"
                rows = _read_csv(p)
                rows[0]["linf_vs_orig_w_fp64"] = "0.0"
                rows[0]["rmse_vs_orig_w_fp64"] = "0.5"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "gpu_watts_1_9w_in_energy_burst":
                p = troot / "data" / "full_matrix_lut4_energy_bursts.csv"
                rows = _read_csv(p)
                rows[0]["gpu_avg_watts"] = "1.9"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "bogus_agg_p50_min_in_energy_csv":
                p = troot / "data" / "full_matrix_lut4_energy_live_ane.csv"
                rows = _read_csv(p)
                rows[0]["p50_us_min"] = "123.45"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "bad_hash_in_packed_tiles_csv":
                p = troot / "data" / "packed_lut4_lowering_bc_dory_live_ane.csv"
                rows = _read_csv(p)
                rows[1]["packed_u8_sha256"] = "not-a-valid-sha256"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "readme_ratio_mismatch":
                p = troot / "README.md"
                txt = p.read_text(encoding="utf-8").replace("3.93x–3.94x", "9.93x–9.94x", 1)
                p.write_text(txt, encoding="utf-8")
                _refresh_temp_manifest(troot)
            elif fault == "macho_binary_listed_in_manifest":
                (troot / "stray_macho.bin").write_bytes(b"\xcf\xfa\xed\xfe\x00\x00\x00\x00")
                _refresh_temp_manifest(troot)
            elif fault == "extra_unmanifested_file":
                (troot / "unmanifested_note.txt").write_text("stray\n", encoding="utf-8")
            elif fault == "non_down_proj_nan_max_w_l1":
                p = troot / "data" / "dory_52layer_summary.json"
                d = json.loads(p.read_text(encoding="utf-8"))
                d["non_down_proj_bounds"]["post_rmsnorm"]["max_w_l1"] = float("nan")
                p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                _refresh_temp_manifest(troot)
            elif fault == "idle_smc_rejected_reads_nan":
                p = troot / "data" / "dory_52layer_summary.json"
                d = json.loads(p.read_text(encoding="utf-8"))
                d["idle_smc_baseline"]["smc_rejected_reads"] = float("nan")
                p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                _refresh_temp_manifest(troot)
            elif fault == "mixed_sidecar_mean_negative":
                p = troot / "data" / "dory_52layer_summary.json"
                d = json.loads(p.read_text(encoding="utf-8"))
                d["dependent_path_cpu_overhead_us"]["sidecar_256col_fp16_mixed_fallback_mean"] = -5.0
                p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                _refresh_temp_manifest(troot)
            elif fault == "tile_ane_ops_nan":
                p = troot / "data" / "packed_lut4_lowering_bc_dory_live_ane.csv"
                rows = _read_csv(p)
                for r in rows:
                    r["ane_ops"] = "nan"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "tile_dram_negative":
                p = troot / "data" / "packed_lut4_lowering_bc_dory_live_ane.csv"
                rows = _read_csv(p)
                for r in rows:
                    r["ane0_dcs_rd_mib_incl_anchor"] = "-8.0"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "nonneg_e2_raised_10pct":
                p = troot / "data" / "dory_23layer_exact_and_live_ane.csv"
                rows = _read_csv(p)
                for r in rows:
                    v = float(r["s_l1_nonneg_160_fp16"])
                    if v < 32768.0:
                        r["s_l1_nonneg_160_fp16"] = f"{v * 1.10:.4f}"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "top2_cols_corrupted_to_0_1":
                p = troot / "data" / "dory_23layer_exact_and_live_ane.csv"
                rows = _read_csv(p)
                rows[0]["top2_col0"] = "0"
                rows[0]["top2_col1"] = "1"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            elif fault == "readme_l3_arm5a_cell_corrupted":
                p = troot / "README.md"
                txt = p.read_text(encoding="utf-8").replace("**`6.50e-06`**", "**`1.50e-06`**", 1)
                p.write_text(txt, encoding="utf-8")
                _refresh_temp_manifest(troot)
            elif fault == "readme_hit_count_200_to_20":
                p = troot / "README.md"
                txt = p.read_text(encoding="utf-8").replace("`200 / 200`", "`20 / 200`", 1)
                p.write_text(txt, encoding="utf-8")
                _refresh_temp_manifest(troot)
            elif fault in ("cosine_above_one", "arm3b_rmse_raised_to_look_like_gain_effect"):
                p = troot / "data" / "full_matrix_exp_b_accuracy_live_ane.csv"
                rows = _read_csv(p)
                for row in rows:
                    if row["arm"] == "arm3b_2ch_peel_mag_origw_p0" and row["weight_fmt"] == "lut4_g64_out" and row["regime"] == "signed_2spike_smallbulk":
                        if fault == "cosine_above_one":
                            row["cos_vs_orig_w_fp64"] = "1.0000005"
                        else:
                            row["rmse_vs_orig_w_fp64"] = "0.0045"
                _write_csv(p, rows)
                _refresh_temp_manifest(troot)
            rep = run_verify(troot)
            if rep["failed_count"] > 0:
                caught += 1
            else:
                sys.stderr.write(f"FAULT NOT CAUGHT: {fault}\n")
    out = {"fault_tests_total": len(faults), "fault_tests_caught": caught, "all_faults_caught": caught == len(faults)}
    sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return 0 if caught == len(faults) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hardened offline verifier for Wave-6/7 Dory ANE study")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--fault-test", action="store_true")
    args = ap.parse_args(argv)

    if args.fault_test:
        return run_fault_tests(DEFAULT_ROOT)

    report = run_verify(DEFAULT_ROOT)
    txt = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out_json:
        Path(args.out_json).write_text(txt, encoding="utf-8")
    else:
        sys.stdout.write(txt)
    return 0 if report["failed_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
