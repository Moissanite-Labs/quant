/-
SPDX-License-Identifier: Apache-2.0
Pure-Init `#print axioms` manifest for `BF16BitPack` covering all 47/47 public
theorems in exact declaration order.
Fail-closed coverage (0 omitted public theorems/lemmas) and axiom-allowlist
enforcement (`<= [propext, Quot.sound]`, zero `sorryAx`, zero `Classical.choice`,
zero `Lean.ofReduceBool`, zero `Lean.trustCompiler`, zero custom axioms) are
verified programmatically by `verify_feistel_had163.py --check --run-lean`
together with `leanchecker --fresh BF16BitPack` and `leanchecker --fresh VerifyAxiomsBF16`.
-/
import BF16BitPack

#print axioms UzuFeistelBraid.hash_mul_inv_right
#print axioms UzuFeistelBraid.hash_mul_inv_left
#print axioms UzuFeistelBraid.avalanche_mul_inv_right
#print axioms UzuFeistelBraid.avalanche_mul_inv_left
#print axioms UzuFeistelBraid.feistelFold_involutive
#print axioms UzuFeistelBraid.hashWithoutFinalFold_left_inv
#print axioms UzuFeistelBraid.hashWithoutFinalFold_right_inv
#print axioms UzuFeistelBraid.fullFeistelHash_left_inv
#print axioms UzuFeistelBraid.fullFeistelHash_right_inv
#print axioms UzuFeistelBraid.fullFeistelHash_injective
#print axioms UzuFeistelBraid.fullFeistelHash_surjective
#print axioms UzuFeistelBraid.statePairFolded_lo
#print axioms UzuFeistelBraid.statePairFolded_hi
#print axioms UzuFeistelBraid.evenMultiplier_collision
#print axioms UzuFeistelBraid.biasedWeightNat_le_109
#print axioms UzuFeistelBraid.biasedWeightByte_le_109
#print axioms UzuFeistelBraid.biasedWeightByte_min_witness
#print axioms UzuFeistelBraid.biasedWeightByte_max_witness
#print axioms UzuFeistelBraid.biasedWeightByte_unreachable_110_111
#print axioms UzuFeistelBraid.biasedWeight_uniform_sum_exact
#print axioms UzuFeistelBraid.biasedWeight_uniform_sq_centered_sum_exact
#print axioms UzuFeistelBraid.biasedWeightsSWAR_toNat_exact
#print axioms UzuFeistelBraid.biasedWeightsSWAR_lane_eq
#print axioms UzuFeistelBraid.biasedWeightsSWAR_lanes_le_109
#print axioms UzuFeistelBraid.bf16_or_4300_exact_piecewise
#print axioms UzuFeistelBraid.bf16_or_4300_exact_iff
#print axioms UzuFeistelBraid.bf16_or_4300_first_break_129
#print axioms UzuFeistelBraid.bf16_dual_lane_pack_exact
#print axioms UzuFeistelBraid.fp16_or_6400_exact_iff
#print axioms UzuFeistelBraid.fp16_or_6400_first_break_1024
#print axioms UzuFeistelBraid.storePermuted_involutive
#print axioms UzuFeistelBraid.storePermuted_mod4_bit_action
#print axioms UzuFeistelBraid.Had163_orthog
#print axioms UzuFeistelBraid.Had163_orthog_left
#print axioms UzuFeistelBraid.H16_orthog
#print axioms UzuFeistelBraid.H16_symm
#print axioms UzuFeistelBraid.Had163_ne_H16
#print axioms UzuFeistelBraid.Had163_not_symmetric
#print axioms UzuFeistelBraid.Had163_transpose_left_inv
#print axioms UzuFeistelBraid.Had163_transpose_right_inv
#print axioms UzuFeistelBraid.Had163_inner_scale16
#print axioms UzuFeistelBraid.Had163_parseval_norm_sq
#print axioms UzuFeistelBraid.Had163_transpose_parseval_norm_sq
#print axioms UzuFeistelBraid.Had163_trellis_distortion_isometry
#print axioms UzuFeistelBraid.trellis_bf16_bias_correction_exact
#print axioms UzuFeistelBraid.Had163_trellis_bf16_end_to_end_dot
#print axioms UzuFeistelBraid.perturbed_Had163_not_orthog
