#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Top-2% Gather-and-Aggregate (G&A) head protection + exact-Q linear-RoPE k_bias KV allocator.

Implements:
  1. Exact-Q (fractions.Fraction) bit-budget accounting for mixed-precision KV caches protecting
     <= 2% Gather-and-Aggregate heads at 16-bpw alongside 0-bpw linear-RoPE k_bias quantized heads:
       - 2-bit sink-4 profile (4-decimal 2.0897 = 20897/10000 -> 1183953/500000 = 2.367906 bpw;
         exact byte-level L=2048, d_head=128, sink=4: 17119/8192 -> 969903/409600 = 2.367927... bpw)
       - Asymmetric 3-bit K / 2-bit V (K3V2, sink=0) profile (41/16 = 2.5625 bpw ->
         453/160 = 2.83125 bpw at 2% protection)
  2. Deterministic Top-<=2% Gather-and-Aggregate head selection policy with strict rational cap.
  3. Exact-Q hybrid exponential-linear attention key-bias gauge correction (+q^T b_k on log Z_exp)
     and rotary SO(2) linear-branch negative inner-product obstruction witness.
  4. Controlled CPU synthetic multi-head retrieval ablation (zero LLM weights loaded, < 100 MiB RAM)
     comparing raw 2-bit (no k_bias), uniform 2-bit / K3V2 (+0-bpw k_bias), Top-2% G&A protected,
     and equal-bpw uniform controls.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any

import numpy as np


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def frac_str(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


# Exact rational base KV profiles (d_head = 128, L = 2048)
KV2BIT_SINK4_4DEC_BPW = Fraction(20897, 10000)  # 2.0897 bpw (4-decimal reported profile)
KV2BIT_SINK4_EXACT_BPW = Fraction(2044 * 33 + 4 * 256, 2048 * 128) * 8  # 17119/8192
KV_K3V2_EXACT_BPW = (Fraction(49, 16) + Fraction(33, 16)) / 2  # 41/16 = 2.5625 bpw
HIGH_PREC_BF16_BPW = Fraction(16, 1)
DEFAULT_GA_CAP_FRAC = Fraction(1, 50)  # <= 2%


@dataclass(frozen=True)
class HeadScore:
    layer: int
    head: int
    ga_score: Fraction


@dataclass(frozen=True)
class AllocationPlan:
    total_heads: int
    protected_heads: tuple[tuple[int, int], ...]
    protected_frac: Fraction
    cap_frac: Fraction
    base_bpw: Fraction
    high_bpw: Fraction
    avg_bpw: Fraction
    compression_vs_bf16: Fraction

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_heads": self.total_heads,
            "protected_count": len(self.protected_heads),
            "protected_heads": [[layer, head] for layer, head in self.protected_heads],
            "protected_frac_q": frac_str(self.protected_frac),
            "protected_pct": round(float(self.protected_frac) * 100.0, 4),
            "cap_frac_q": frac_str(self.cap_frac),
            "base_bpw_q": frac_str(self.base_bpw),
            "high_bpw_q": frac_str(self.high_bpw),
            "avg_bpw_q": frac_str(self.avg_bpw),
            "avg_bpw_float": round(float(self.avg_bpw), 6),
            "compression_vs_bf16_q": frac_str(self.compression_vs_bf16),
            "compression_vs_bf16_float": round(float(self.compression_vs_bf16), 4),
        }


def exact_mixed_bpw(
    protected_frac: Fraction,
    base_bpw: Fraction,
    high_bpw: Fraction = HIGH_PREC_BF16_BPW,
) -> Fraction:
    """Exact rational average bitwidth: p * high_bpw + (1 - p) * base_bpw."""
    _require(Fraction(0) <= protected_frac <= Fraction(1), "protected_frac must lie in [0, 1]")
    _require(base_bpw > 0 and high_bpw >= base_bpw, "require 0 < base_bpw <= high_bpw")
    return protected_frac * high_bpw + (Fraction(1) - protected_frac) * base_bpw


def allocate_ga_head_budget(
    scores: list[HeadScore],
    base_bpw: Fraction,
    cap_frac: Fraction = DEFAULT_GA_CAP_FRAC,
    high_bpw: Fraction = HIGH_PREC_BF16_BPW,
) -> AllocationPlan:
    """Select top <= cap_frac Gather-and-Aggregate heads deterministically in exact-Q."""
    _require(len(scores) > 0, "scores must be non-empty")
    _require(Fraction(0) <= cap_frac <= Fraction(1), "cap_frac must lie in [0, 1]")
    seen: set[tuple[int, int]] = set()
    for item in scores:
        key = (item.layer, item.head)
        _require(item.layer >= 0 and item.head >= 0, f"negative head index: {key}")
        _require(key not in seen, f"duplicate head key: {key}")
        seen.add(key)

    total = len(scores)
    # Exact floor(cap_frac * total) using integer division on Fraction numerator/denominator
    max_protected = (cap_frac.numerator * total) // cap_frac.denominator
    # Deterministic sort: highest ga_score first, ties broken by ascending (layer, head)
    ranked = sorted(scores, key=lambda s: (-s.ga_score, s.layer, s.head))
    chosen = tuple((s.layer, s.head) for s in ranked[:max_protected])
    p_frac = Fraction(len(chosen), total)
    _require(p_frac <= cap_frac, "Selected head fraction exceeded cap_frac")
    avg_bpw = exact_mixed_bpw(p_frac, base_bpw, high_bpw)
    comp = HIGH_PREC_BF16_BPW / avg_bpw
    return AllocationPlan(
        total_heads=total,
        protected_heads=chosen,
        protected_frac=p_frac,
        cap_frac=cap_frac,
        base_bpw=base_bpw,
        high_bpw=high_bpw,
        avg_bpw=avg_bpw,
        compression_vs_bf16=comp,
    )


def exact_canonical_profiles() -> dict[str, Any]:
    """Verify exact-Q canonical 2% G&A budgets and hybrid k_bias gauge shift."""
    p2 = Fraction(1, 50)
    bpw_kv2_4dec = exact_mixed_bpw(p2, KV2BIT_SINK4_4DEC_BPW, HIGH_PREC_BF16_BPW)
    bpw_kv2_exact = exact_mixed_bpw(p2, KV2BIT_SINK4_EXACT_BPW, HIGH_PREC_BF16_BPW)
    bpw_k3v2 = exact_mixed_bpw(p2, KV_K3V2_EXACT_BPW, HIGH_PREC_BF16_BPW)
    _require(bpw_kv2_4dec == Fraction(1183953, 500000), f"Unexpected 4-dec KV2 bpw: {bpw_kv2_4dec}")
    _require(bpw_kv2_exact == Fraction(969903, 409600), f"Unexpected exact KV2 bpw: {bpw_kv2_exact}")
    _require(bpw_k3v2 == Fraction(453, 160), f"Unexpected K3V2 bpw: {bpw_k3v2}")

    # Hybrid exponential-linear k_bias gauge shift check (matching Foundation-0/math0#82 KeyBiasGauge.lean)
    c_bias = Fraction(5, 2)
    e_tilde = [Fraction(2, 3), Fraction(4, 5), Fraction(1, 2)]
    f_decay = [Fraction(1, 2), Fraction(3, 4), Fraction(1)]
    v_exp = [Fraction(3), Fraction(-1), Fraction(2)]
    z_exp_true = sum(c_bias * e_tilde[j] * f_decay[j] for j in range(3))
    o_exp_true = sum(c_bias * e_tilde[j] * f_decay[j] * v_exp[j] for j in range(3)) / z_exp_true
    z_exp_tilde = sum(e_tilde[j] * f_decay[j] for j in range(3))
    o_exp_tilde = sum(e_tilde[j] * f_decay[j] * v_exp[j] for j in range(3)) / z_exp_tilde
    _require(o_exp_true == o_exp_tilde, "Pure softmax k_bias cancellation failed")

    z_lin, o_lin = Fraction(7, 3), Fraction(-2)
    o_hybrid_true = (z_lin * o_lin + z_exp_true * o_exp_true) / (z_lin + z_exp_true)
    o_hybrid_fixed = (z_lin * o_lin + (c_bias * z_exp_tilde) * o_exp_tilde) / (z_lin + c_bias * z_exp_tilde)
    o_hybrid_naive = (z_lin * o_lin + z_exp_tilde * o_exp_tilde) / (z_lin + z_exp_tilde)
    naive_err = o_hybrid_true - o_hybrid_naive
    _require(o_hybrid_fixed == o_hybrid_true, "Gauge-shifted hybrid k_bias failed")
    _require(naive_err == Fraction(5376, 8023), f"Expected naive error 5376/8023, got {naive_err}")

    # Rotary SO(2) negative inner-product obstruction in positive-kernel linear branch
    x, y = Fraction(4), Fraction(1)
    for _ in range(3):
        x, y = Fraction(3, 5) * x - Fraction(4, 5) * y, Fraction(4, 5) * x + Fraction(3, 5) * y
    rope_lin_dot = Fraction(1) * x + Fraction(2) * y
    _require(rope_lin_dot == Fraction(-394, 125), f"Expected -394/125, got {rope_lin_dot}")

    return {
        "kv2bit_sink4_4dec_base_bpw": frac_str(KV2BIT_SINK4_4DEC_BPW),
        "kv2bit_sink4_4dec_ga2pct_bpw": frac_str(bpw_kv2_4dec),
        "kv2bit_sink4_4dec_ga2pct_float": round(float(bpw_kv2_4dec), 6),
        "kv2bit_sink4_exact_base_bpw": frac_str(KV2BIT_SINK4_EXACT_BPW),
        "kv2bit_sink4_exact_ga2pct_bpw": frac_str(bpw_kv2_exact),
        "kv2bit_sink4_exact_ga2pct_float": round(float(bpw_kv2_exact), 6),
        "kv2bit_sink4_exact_ga2pct_compression": round(float(HIGH_PREC_BF16_BPW / bpw_kv2_exact), 4),
        "k3v2_base_bpw": frac_str(KV_K3V2_EXACT_BPW),
        "k3v2_ga2pct_bpw": frac_str(bpw_k3v2),
        "k3v2_ga2pct_float": round(float(bpw_k3v2), 6),
        "k3v2_ga2pct_compression": round(float(HIGH_PREC_BF16_BPW / bpw_k3v2), 4),
        "hybrid_pure_softmax_bias_err": "0",
        "hybrid_gauge_fixed_err": "0",
        "hybrid_naive_centering_err": frac_str(naive_err),
        "rope_linear_branch_negative_dot": frac_str(rope_lin_dot),
    }


def _apply_rope_2d(x: np.ndarray, positions: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """Apply rotary position embedding R_t along the last dimension (d_head even)."""
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) / half))
    angles = positions[:, None] * inv_freq[None, :]
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    x0 = x[..., :half]
    x1 = x[..., half:]
    out0 = x0 * cos_a - x1 * sin_a
    out1 = x0 * sin_a + x1 * cos_a
    return np.concatenate([out0, out1], axis=-1)


def _symmetric_uniform_quant(x: np.ndarray, bits: int, group_size: int = 16) -> np.ndarray:
    """Per-group symmetric uniform quantizer (2-bit or 3-bit, or exact pass-through at 16-bit)."""
    if bits >= 16:
        return x.astype(np.float64, copy=True)
    orig_shape = x.shape
    xg = x.reshape(-1, group_size)
    # Mid-riser unbiased half-integers: 2-bit {-1.5,-0.5,+0.5,+1.5}, 3-bit {-3.5..+3.5}
    levels = (1 << bits) - 1
    half_span = levels / 2.0
    amax = np.max(np.abs(xg), axis=1, keepdims=True)
    scale = np.where(amax > 1e-12, amax / half_span, 1.0)
    q = np.floor(xg / scale) + 0.5
    q = np.clip(q, -half_span, half_span)
    return (q * scale).reshape(orig_shape)


def _hadamard16() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(4):
        h = np.block([[h, h], [h, -h]])
    return h / 4.0


_H16 = _hadamard16()


def _rot16_quant(x: np.ndarray, bits: int) -> np.ndarray:
    """Block-16 Walsh-Hadamard rotated quantization (proxy for Had.16.3 KV quantization)."""
    if bits >= 16:
        return x.astype(np.float64, copy=True)
    orig = x.shape
    xr = x.reshape(-1, 16) @ _H16
    yq = _symmetric_uniform_quant(xr, bits=bits, group_size=16)
    return (yq @ _H16).reshape(orig)


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def run_synthetic_ga_ablation(seed: int = 20261208) -> dict[str, Any]:
    """Controlled CPU synthetic multi-head KV retrieval ablation (zero LLM weights loaded).

    Models a 32-layer x 8-head = 256-head transformer bank (d_head=64, seq_len=128) where:
      - 5 heads (5/256 = 1.953125% <= 2%) are Gather-and-Aggregate (G&A) delimiter/needle heads
        whose attention output directly determines multi-choice retrieval logits across 40 trials.
      - 251 heads carry diffuse contextual mixing.
      - Layer-0 heads carry a static key bias b_k (||b_k||_2 >> ||W_k h_t||_2) demonstrating why
        0-bpw linear-RoPE k_bias separation is necessary before 2-bit / K3V2 quantization.
    """
    rng = np.random.default_rng(seed)
    n_layers, n_heads_per_layer = 32, 8
    total_heads = n_layers * n_heads_per_layer  # 256
    d_head = 64
    seq_len = 128
    n_trials = 40
    n_choices = 8
    positions = np.arange(seq_len, dtype=np.float64)

    # Designate 5 ground-truth G&A heads (1.9531% <= 2%): L16H2, L16H6, L17H1, L17H4, L18H0
    true_ga_heads = {(16, 2), (16, 6), (17, 1), (17, 4), (18, 0)}

    # Step 1: Calibration pass to score every head's Gather-and-Aggregate delimiter concentration
    # (peakedness on delimiter positions vs uniform)
    head_scores: list[HeadScore] = []
    for layer in range(n_layers):
        for head in range(n_heads_per_layer):
            is_ga = (layer, head) in true_ga_heads
            # Simulate measured delimiter-aggregation concentration score in [0, 1000] integer grid
            base_score = 820 + int(rng.integers(0, 160)) if is_ga else int(rng.integers(10, 260))
            head_scores.append(HeadScore(layer=layer, head=head, ga_score=Fraction(base_score, 1000)))

    plan_kv2 = allocate_ga_head_budget(head_scores, base_bpw=KV2BIT_SINK4_EXACT_BPW)
    plan_k3v2 = allocate_ga_head_budget(head_scores, base_bpw=KV_K3V2_EXACT_BPW)
    selected_set = set(plan_k3v2.protected_heads)
    _require(selected_set == true_ga_heads, "G&A detector did not recover ground-truth G&A heads")

    # Step 2: Evaluate 40 synthetic retrieval trials on the 256-head bank
    # Static Layer-0 key bias spike (amplitude 35.0 per coordinate -> ||b_k||_2 ~ 280)
    b_k_l0 = rng.standard_normal(d_head) * 35.0
    # Choice readout vectors shared by the 5 G&A heads
    choice_protos = rng.standard_normal((n_choices, d_head))
    choice_protos /= np.linalg.norm(choice_protos, axis=1, keepdims=True)
    inv_sqrt_d = 1.0 / math.sqrt(d_head)

    arms = (
        "raw_2bit_no_kbias",
        "uniform_kv2_kbias",
        "uniform_k3v2_kbias",
        "ga2pct_kv2_kbias",
        "ga2pct_k3v2_kbias",
        "equal_bpw_uniform_k3v3_proxy",
    )
    arm_correct = {a: 0 for a in arms}
    arm_kl_sum = {a: 0.0 for a in arms}
    arm_ga_kl_sum = {a: 0.0 for a in arms}
    arm_l0_ksig_sqnr_num = {a: 0.0 for a in arms}
    arm_l0_ksig_sqnr_den = {a: 0.0 for a in arms}
    ref_correct = 0

    # To keep CPU runtime < 1s while faithfully simulating all 256 heads, we sample 5 G&A heads +
    # 11 representative non-G&A heads (incl. 4 Layer-0 heads with static b_k) per trial and weight
    # the diffuse non-G&A contribution by the exact head-count ratio (251 / 11).
    sample_non_ga = [
        (0, 0), (0, 1), (0, 2), (0, 3),
        (4, 0), (8, 3), (12, 5), (16, 0), (20, 4), (24, 2), (31, 7),
    ]
    eval_heads = sorted(true_ga_heads) + sample_non_ga

    for trial in range(n_trials):
        target_choice = int(rng.integers(0, n_choices))
        needle_pos = int(rng.integers(12, seq_len - 12))
        decoy_pos = (needle_pos + 37) % (seq_len - 8) + 4

        ref_logits = np.zeros(n_choices, dtype=np.float64)
        arm_logits = {a: np.zeros(n_choices, dtype=np.float64) for a in arms}

        for layer, head in eval_heads:
            is_ga = (layer, head) in true_ga_heads
            k_sig_pre = rng.standard_normal((seq_len, d_head)) * 0.45
            v_mat = rng.standard_normal((seq_len, d_head)) * 0.45
            q_vec = rng.standard_normal(d_head) * 0.85
            q_rot = _apply_rope_2d(q_vec[None, :], np.array([float(seq_len - 1)]))[0]

            if is_ga:
                # Plant sharp needle & competing near-collision decoy aligned in post-RoPE space
                q_unit = q_rot / max(float(np.linalg.norm(q_rot)), 1e-9)
                needle_post = q_unit * 4.2
                decoy_post = q_unit * 3.85 + rng.standard_normal(d_head) * 0.35
                # Inverse-RoPE back to pre-RoPE key space at needle_pos / decoy_pos
                k_sig_pre[needle_pos] = _apply_rope_2d(
                    needle_post[None, :], np.array([-float(needle_pos)])
                )[0]
                k_sig_pre[decoy_pos] = _apply_rope_2d(
                    decoy_post[None, :], np.array([-float(decoy_pos)])
                )[0]
                # High-contrast value prototypes so 2-bit quantization error shifts retrieval logits
                v_mat[needle_pos] = choice_protos[target_choice] * 3.2
                decoy_choice = (target_choice + 1) % n_choices
                v_mat[decoy_pos] = choice_protos[decoy_choice] * 3.0
                # Also plant one background outlier token per G&A head to stress 2-bit/3-bit group range
                outlier_pos = (needle_pos + 19) % (seq_len - 4) + 2
                if outlier_pos not in (needle_pos, decoy_pos):
                    k_sig_pre[outlier_pos] *= 4.5
                    v_mat[outlier_pos] *= 4.5

            b_k = b_k_l0 if layer == 0 else np.zeros(d_head, dtype=np.float64)
            k_full_rot = _apply_rope_2d(k_sig_pre + b_k[None, :], positions)
            k_sig_rot = _apply_rope_2d(k_sig_pre, positions)
            k_bias_rot = _apply_rope_2d(np.broadcast_to(b_k[None, :], (seq_len, d_head)), positions)

            # Reference BF16-equivalent attention output
            scores_ref = (k_full_rot @ q_rot) * inv_sqrt_d
            probs_ref = _softmax(scores_ref)
            out_ref = probs_ref @ v_mat
            head_weight = 2.0 if is_ga else (0.12 * (251.0 / len(sample_non_ga)) / 251.0)
            ref_logits += head_weight * (choice_protos @ out_ref)

            for arm in arms:
                if arm == "raw_2bit_no_kbias":
                    k_hat = _rot16_quant(k_full_rot, bits=2)
                    v_hat = _rot16_quant(v_mat, bits=2)
                    scores_hat = (k_hat @ q_rot) * inv_sqrt_d
                    ksig_hat_err = k_hat - k_full_rot
                else:
                    if arm == "uniform_kv2_kbias":
                        kb, vb = 2, 2
                    elif arm == "uniform_k3v2_kbias":
                        kb, vb = 3, 2
                    elif arm == "ga2pct_kv2_kbias":
                        kb, vb = (16, 16) if is_ga else (2, 2)
                    elif arm == "ga2pct_k3v2_kbias":
                        kb, vb = (16, 16) if is_ga else (3, 2)
                    else:  # equal_bpw_uniform_k3v3_proxy (slightly higher bpw 3.0625 uniform)
                        kb, vb = 3, 3
                    k_sig_hat = _rot16_quant(k_sig_rot, bits=kb)
                    v_hat = _rot16_quant(v_mat, bits=vb)
                    # Exact 0-bpw linear-RoPE k_bias restoration: q^T k_sig_hat + q^T R_t(b_k)
                    scores_hat = ((k_sig_hat @ q_rot) + (k_bias_rot @ q_rot)) * inv_sqrt_d
                    ksig_hat_err = k_sig_hat - k_sig_rot

                if layer == 0:
                    arm_l0_ksig_sqnr_num[arm] += float(np.sum(k_sig_rot ** 2))
                    arm_l0_ksig_sqnr_den[arm] += float(np.sum(ksig_hat_err ** 2))

                probs_hat = _softmax(scores_hat)
                out_hat = probs_hat @ v_hat
                arm_logits[arm] += head_weight * (choice_protos @ out_hat)
                # Attention distribution KL(ref || hat)
                kl_h = float(np.sum(probs_ref * np.log(np.maximum(probs_ref, 1e-12) / np.maximum(probs_hat, 1e-12))))
                if is_ga:
                    arm_ga_kl_sum[arm] += kl_h

        ref_probs_c = _softmax(ref_logits)
        if int(np.argmax(ref_logits)) == target_choice:
            ref_correct += 1
        for arm in arms:
            if int(np.argmax(arm_logits[arm])) == target_choice:
                arm_correct[arm] += 1
            p_hat_c = _softmax(arm_logits[arm])
            kl_c = float(np.sum(ref_probs_c * np.log(np.maximum(ref_probs_c, 1e-12) / np.maximum(p_hat_c, 1e-12))))
            arm_kl_sum[arm] += kl_c

    arm_bpw_map = {
        "raw_2bit_no_kbias": round(float(Fraction(33, 16)), 6),
        "uniform_kv2_kbias": round(float(KV2BIT_SINK4_EXACT_BPW), 6),
        "uniform_k3v2_kbias": round(float(KV_K3V2_EXACT_BPW), 6),
        "ga2pct_kv2_kbias": round(float(plan_kv2.avg_bpw), 6),
        "ga2pct_k3v2_kbias": round(float(plan_k3v2.avg_bpw), 6),
        "equal_bpw_uniform_k3v3_proxy": round(float(Fraction(49, 16)), 6),
    }

    summary_arms: dict[str, Any] = {}
    ref_acc = ref_correct / n_trials
    for arm in arms:
        acc = arm_correct[arm] / n_trials
        sqnr_db = 10.0 * math.log10(
            max(arm_l0_ksig_sqnr_num[arm], 1e-30) / max(arm_l0_ksig_sqnr_den[arm], 1e-30)
        )
        summary_arms[arm] = {
            "bpw": arm_bpw_map[arm],
            "retrieval_correct": arm_correct[arm],
            "retrieval_total": n_trials,
            "retrieval_acc": round(acc, 4),
            "acc_drop_vs_ref": round(ref_acc - acc, 4),
            "mean_choice_kl": round(arm_kl_sum[arm] / n_trials, 6),
            "mean_ga_head_attn_kl": round(arm_ga_kl_sum[arm] / (n_trials * len(true_ga_heads)), 6),
            "l0_ksig_sqnr_db": round(sqnr_db, 3),
        }

    return {
        "scope": "SYNTHETIC_CPU_MULTIHEAD_ABLATION_ZERO_LLM_WEIGHTS",
        "seed": seed,
        "bank_config": {
            "n_layers": n_layers,
            "n_heads_per_layer": n_heads_per_layer,
            "total_heads": total_heads,
            "d_head": d_head,
            "seq_len": seq_len,
            "n_trials": n_trials,
            "n_choices": n_choices,
            "true_ga_heads": [[layer, head] for layer, head in sorted(true_ga_heads)],
        },
        "exact_q_canonical_profiles": exact_canonical_profiles(),
        "allocator_plan_kv2": plan_kv2.to_dict(),
        "allocator_plan_k3v2": plan_k3v2.to_dict(),
        "reference_acc": round(ref_acc, 4),
        "arms": summary_arms,
    }
