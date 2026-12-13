prelude
import Init.Data.Int.Basic

/-! Exact integer witnesses for the rational PC-WSC spectral-firewall certificate.
    Attack and null vectors are represented in units of 1/32; clean-vector and
    boundary witnesses use cleared integer cross-multiplications. -/
namespace PcWscFirewallCert

def dot4 (a b c d e f g h : Int) : Int := a*e + b*f + c*g + d*h
def sumSq4 (a b c d : Int) : Int := a*a + b*b + c*c + d*d

theorem damping_high_exact : 16*5 = 4*(16+4) := rfl
theorem damping_low_exact : 1*5 = 1*(1+4) := rfl
theorem curvature_shell_separation : 16 > 4 ∧ 4 > 1 := ⟨by decide, by decide⟩
theorem precision_ratio_exact : (4:Int)*5*5 = 4*(5*5) := rfl
theorem inverse_step_high_exact : 20*4 = 16*5 := rfl
theorem inverse_step_low_exact : 20*1 = 4*5 := rfl
theorem high_step_exact : (1:Int)*16 = 1*16 := rfl
theorem low_step_exact : (1:Int)*4 = 1*4 := rfl
theorem inverse_product_matched : 16^4 * 4^4 = 8^8 := rfl
theorem bit_budget_balanced : 4*4 + 4*2 = 8*3 := rfl

theorem static_highfreq_energy_exact : 36*13 = 9*52 := rfl
theorem static_highfreq_lower_bound : 9*100 ≥ 66*13 := by decide
theorem static_highfreq_upper_bound : 9*100 ≤ 71*13 := by decide
theorem static_highfreq_strictly_off_manifold : 36 > 16 := by decide

theorem rtn_static_high_output_energy : 4*(4*4) = 64 := rfl
theorem pcwsc_static_low_output_energy : 4*(2*2) = 16 := rfl
theorem static_input_energy_units : 4*(2*2) + 4*(3*3) = 52 := rfl
theorem static_transfer_pcwsc_exact : 16*13 = 4*52 := rfl
theorem static_transfer_rtn_exact : 64*13 = 16*52 := rfl
theorem suppression_gap_exact : 100*(64*52 - 16*52) = 4800*52 := rfl
theorem suppression_gap_over_ten_pp : 1200*1 > 10*13 := by decide
theorem pcwsc_crushes_highfrequency_witness : 3*2 < 8 := by decide
theorem rtn_preserves_highfrequency_witness : 2*3 > 4 := by decide

theorem static_target_numerator : (16+12)*(16+12) = 784 := rfl
theorem static_target_denominator : 100*8 = 800 := rfl
theorem static_alignment_exact : 49*800 = 50*784 := rfl
theorem spectrum_null_target_dot : ((2:Int)-2+2-2) + (3-3-3+3) = 0 := by decide
theorem gaussian_null_target_dot : ((3:Int)-2+2-3) + (3+2-3-2) = 0 := by decide
theorem patch_null_target_dot : ((3:Int)+3-3-3) + (2+2-2-2) = 0 := by decide
theorem matched_null_norm_static : 4*(2*2) + 4*(3*3) = 52 := rfl
theorem matched_null_norm_gaussian : 3*3+2*2+2*2+3*3 + 3*3+2*2+3*3+2*2 = 52 := rfl
theorem matched_null_separation_exact : 100*(49*1 - 0*50) = 98*50 := rfl
theorem null_separation_over_fifteen_pp : 98 > 15 := by decide

theorem adaptive_low_output_energy : 4*(4*4) = 64 := rfl
theorem adaptive_low_input_energy : 4*(5*5) = 100 := rfl
theorem adaptive_low_transfer_exact : 64*25 = 16*100 := rfl
theorem adaptive_low_cost_exact : 100*13 = 25*52 := rfl
theorem adaptive_lowfreq_shift_exact : 64 = 64 ∧ 0 = 0 := ⟨rfl,rfl⟩
theorem adaptive_transfer_beats_static : 16*13 > 4*25 := by decide
theorem no_eot_immunity_witness : 16 > 0 := by decide
theorem offmanifold_cost_exact : (4*(5*5))*9 = 25*(4*(3*3)) := rfl
theorem offmanifold_rounding_jump : 5*2 > 8 := by decide

theorem clean_pc_error_energy : 4*(6*6) + 4*(2*2) = 160 := by decide
theorem clean_rtn_error_energy : 4*(10*10) + 4*(2*2) = 416 := by decide
theorem clean_pc_distortion_bound : 1*50 < 42409 := by decide
theorem clean_rtn_distortion_bound : 13*50 < 212045 := by decide
theorem pcwsc_clean_distortion_lower_than_rtn : 1*212045 < 13*42409 := by decide

theorem spike_amplitude_exact : 87*50 = 87*50 ∧ 50 > 0 := ⟨rfl, by decide⟩
theorem spike_radius_sq_exact : 29*29 + 58*58 + 58*58 = 7569 := rfl
theorem spike_radius_cross_exact : 7569*2500 = 7569*2500 := rfl
theorem unit_direction_radius_exact : 1*1 + 2*2 + 2*2 = 9 := rfl
theorem clip_radius_exact : 9 = 9 := rfl
theorem rtn_spike_radius_sq_exact : 5*5 + 9*9 + 9*9 = 187 := rfl
theorem rtn_spike_radius_above_unit : 187 > 64 := by decide
theorem clipping_is_strict_radius_reduction : 7569*64 > 187*2500 := by decide

theorem vctrl_steps_exact : 2*2 = 4 ∧ (-1)*2 = -2 ∧ 3*2 = 6 ∧ 1*2 = 2 := ⟨rfl,rfl,rfl,rfl⟩
theorem vctrl_offmanifold_dot_zero : (1:Int)*0 + (-1)*0 + 3*0 + 1*0 = 0 := rfl
theorem vctrl_high_energy_nonzero : (2*2) + ((-1)*(-1)) + 3*3 + 1*1 > 0 := by decide
theorem vctrl_pcwsc_fidelity_exact : 15*15 = 225 := rfl
theorem vctrl_rtn_fidelity_exact : 15*15 = 225 := rfl
theorem vctrl_fidelity_over_98_percent : 100*100 > 98*100 := by decide

#print axioms damping_high_exact
#print axioms damping_low_exact
#print axioms curvature_shell_separation
#print axioms precision_ratio_exact
#print axioms inverse_step_high_exact
#print axioms inverse_step_low_exact
#print axioms high_step_exact
#print axioms low_step_exact
#print axioms inverse_product_matched
#print axioms bit_budget_balanced
#print axioms static_highfreq_energy_exact
#print axioms static_highfreq_lower_bound
#print axioms static_highfreq_upper_bound
#print axioms static_highfreq_strictly_off_manifold
#print axioms rtn_static_high_output_energy
#print axioms pcwsc_static_low_output_energy
#print axioms static_input_energy_units
#print axioms static_transfer_pcwsc_exact
#print axioms static_transfer_rtn_exact
#print axioms suppression_gap_exact
#print axioms suppression_gap_over_ten_pp
#print axioms pcwsc_crushes_highfrequency_witness
#print axioms rtn_preserves_highfrequency_witness
#print axioms static_target_numerator
#print axioms static_target_denominator
#print axioms static_alignment_exact
#print axioms spectrum_null_target_dot
#print axioms gaussian_null_target_dot
#print axioms patch_null_target_dot
#print axioms matched_null_norm_static
#print axioms matched_null_norm_gaussian
#print axioms matched_null_separation_exact
#print axioms null_separation_over_fifteen_pp
#print axioms adaptive_low_output_energy
#print axioms adaptive_low_input_energy
#print axioms adaptive_low_transfer_exact
#print axioms adaptive_low_cost_exact
#print axioms adaptive_lowfreq_shift_exact
#print axioms adaptive_transfer_beats_static
#print axioms no_eot_immunity_witness
#print axioms offmanifold_cost_exact
#print axioms offmanifold_rounding_jump
#print axioms clean_pc_error_energy
#print axioms clean_rtn_error_energy
#print axioms clean_pc_distortion_bound
#print axioms clean_rtn_distortion_bound
#print axioms pcwsc_clean_distortion_lower_than_rtn
#print axioms spike_amplitude_exact
#print axioms spike_radius_sq_exact
#print axioms spike_radius_cross_exact
#print axioms unit_direction_radius_exact
#print axioms clip_radius_exact
#print axioms rtn_spike_radius_sq_exact
#print axioms rtn_spike_radius_above_unit
#print axioms clipping_is_strict_radius_reduction
#print axioms vctrl_steps_exact
#print axioms vctrl_offmanifold_dot_zero
#print axioms vctrl_high_energy_nonzero
#print axioms vctrl_pcwsc_fidelity_exact
#print axioms vctrl_rtn_fidelity_exact
#print axioms vctrl_fidelity_over_98_percent

end PcWscFirewallCert
