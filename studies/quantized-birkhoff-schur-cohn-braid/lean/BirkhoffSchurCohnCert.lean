/-!
Exact algebraic core for the quantized Birkhoff mixing and Schur-Cohn
stability braid.  Pure Init library code only, with no incomplete proofs and no choice axioms.

Conventions: polynomials are monic with integer-scaled coefficients.
For degree 2, `z^2 + c1*z + c0` has Jury positivity conditions
`0 < 1 - c0^2`, `0 < 1 + c1 + c0`, `0 < 1 - c1 + c0`.
For degree 3, `z^3 + a2*z^2 + a1*z + a0`, the first Schur step uses
`B0 = 1 - a0^2` and `B2 = a2 - a0*a1` with condition `B0^2 > B2^2`.
Dilation by a factor `s` in `[0, 1]` replaces a root `z` by `z / s`;
the lemmas below show the scaled constant term shrinks in square.
-/

theorem two_mul_int (z : Int) : 2 * z = z + z := by omega

#print axioms two_mul_int

theorem comm3 (a b c : Int) : a * (b * c) = b * (a * c) :=
  calc a * (b * c) = (a * b) * c := (Int.mul_assoc a b c).symm
    _ = (b * a) * c := by rw [Int.mul_comm a b]
    _ = b * (a * c) := Int.mul_assoc b a c

#print axioms comm3

theorem swap_mid (a b c d : Int) : (a * b) * (c * d) = (a * c) * (b * d) :=
  calc (a * b) * (c * d) = a * (b * (c * d)) := Int.mul_assoc a b (c * d)
    _ = a * (c * (b * d)) := by rw [comm3 b c d]
    _ = (a * c) * (b * d) := (Int.mul_assoc a c (b * d)).symm

#print axioms swap_mid

theorem sq_add (a b : Int) : (a + b) * (a + b) = a * a + 2 * a * b + b * b := by
  simp only [Int.add_mul, Int.mul_add, two_mul_int]
  ac_rfl

#print axioms sq_add

theorem sq_nonneg_int (z : Int) : 0 ≤ z * z := by
  by_cases h : 0 ≤ z
  · exact Int.mul_nonneg h h
  · have h2 : 0 ≤ (-z) * (-z) := Int.mul_nonneg (by omega) (by omega)
    rwa [Int.neg_mul_neg] at h2

#print axioms sq_nonneg_int

theorem one_sub_sq_factor (c : Int) : 1 - c * c = (1 - c) * (1 + c) := by
  simp only [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.neg_mul]
  omega

#print axioms one_sub_sq_factor

theorem one_sub_sq_pos (c : Int) (h1 : -1 < c) (h2 : c < 1) : 0 < 1 - c * c := by
  rw [one_sub_sq_factor]
  exact Int.mul_pos (by omega) (by omega)

#print axioms one_sub_sq_pos

theorem jury2_package (c0 c1 : Int)
    (hlo : -1 < c0) (hhi : c0 < 1)
    (h1 : 0 < 1 + c1 + c0) (h2 : 0 < 1 - c1 + c0) :
    0 < 1 - c0 * c0 ∧ 0 < 1 + c1 + c0 ∧ 0 < 1 - c1 + c0 :=
  ⟨one_sub_sq_pos c0 hlo hhi, h1, h2⟩

#print axioms jury2_package

theorem sq_sub_sq_factor (x y : Int) : x * x - y * y = (x - y) * (x + y) := by
  simp only [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.neg_mul]
  rw [Int.mul_comm y x]
  omega

#print axioms sq_sub_sq_factor

theorem jury3_det_pos (a0 a1 a2 : Int)
    (_hlo : -1 < a0) (_hhi : a0 < 1)
    (hlt : a2 - a0 * a1 < 1 - a0 * a0)
    (hgt : -(1 - a0 * a0) < a2 - a0 * a1) :
    0 < (1 - a0 * a0) * (1 - a0 * a0) - (a2 - a0 * a1) * (a2 - a0 * a1) := by
  rw [sq_sub_sq_factor]
  exact Int.mul_pos (by omega) (by omega)

#print axioms jury3_det_pos

theorem dilate2_shrink (c s : Int)
    (hc0 : 0 ≤ c) (_hc1 : c ≤ 1) (hs0 : 0 ≤ s) (hs1 : s ≤ 1) :
    c * s * s ≤ c := by
  have hss1 : s * s ≤ s * 1 := Int.mul_le_mul_of_nonneg_left hs1 hs0
  rw [Int.mul_one] at hss1
  have hss : s * s ≤ 1 := by omega
  calc c * s * s = c * (s * s) := Int.mul_assoc c s s
    _ ≤ c * 1 := Int.mul_le_mul_of_nonneg_left hss hc0
    _ = c := Int.mul_one c

#print axioms dilate2_shrink

theorem dilate_sq_le (c s : Int)
    (hlo : -1 ≤ c) (hhi : c ≤ 1) (hs0 : 0 ≤ s) (hs1 : s ≤ 1) :
    (c * s * s) * (c * s * s) ≤ c * c := by
  by_cases hc0 : 0 ≤ c
  · have hle : c * s * s ≤ c := dilate2_shrink c s hc0 hhi hs0 hs1
    have hnn : 0 ≤ c * s * s := Int.mul_nonneg (Int.mul_nonneg hc0 hs0) hs0
    have hfac : c * c - (c * s * s) * (c * s * s)
        = (c - (c * s * s)) * (c + (c * s * s)) := sq_sub_sq_factor c (c * s * s)
    have hprod : 0 ≤ (c - (c * s * s)) * (c + (c * s * s)) :=
      Int.mul_nonneg (by omega) (by omega)
    omega
  · have hc' : 0 ≤ -c := by omega
    have hle : (-c) * s * s ≤ -c := dilate2_shrink (-c) s hc' (by omega) hs0 hs1
    have hnn : 0 ≤ (-c) * s * s := Int.mul_nonneg (Int.mul_nonneg hc' hs0) hs0
    have e : (-c) * s * s = -(c * s * s) := by
      rw [Int.neg_mul, Int.neg_mul]
    have hu : c * s * s = -((-c) * s * s) := by omega
    have hcc : c * c = (-c) * (-c) := by rw [Int.neg_mul_neg]
    rw [hu, hcc, Int.neg_mul_neg]
    have hfac : (-c) * (-c) - ((-c) * s * s) * ((-c) * s * s)
        = ((-c) - ((-c) * s * s)) * ((-c) + ((-c) * s * s)) :=
      sq_sub_sq_factor (-c) ((-c) * s * s)
    have hprod : 0 ≤ ((-c) - ((-c) * s * s)) * ((-c) + ((-c) * s * s)) :=
      Int.mul_nonneg (by omega) (by omega)
    omega

#print axioms dilate_sq_le

theorem jury2_dilated_pos (c0 s : Int)
    (hlo : -1 ≤ c0) (hhi : c0 ≤ 1) (hs0 : 0 ≤ s) (hs1 : s ≤ 1)
    (hstrict : c0 * c0 < 1) :
    (c0 * s * s) * (c0 * s * s) < 1 := by
  have h := dilate_sq_le c0 s hlo hhi hs0 hs1
  omega

#print axioms jury2_dilated_pos

theorem symmetrized_quad (a b c d x y : Int) :
    x * ((a + a) * x + (b + c) * y) + y * ((b + c) * x + (d + d) * y)
      = 2 * (a * x * x + (b + c) * x * y + d * y * y) := by
  simp only [Int.add_mul, Int.mul_add, Int.mul_assoc, two_mul_int]
  rw [comm3 x a x, comm3 y d y, comm3 x b y, comm3 x c y,
    comm3 y b x, comm3 y c x, Int.mul_comm y x]
  omega

#print axioms symmetrized_quad

theorem lyap_completion (p q r x y : Int) :
    p * (p * x * x + 2 * q * x * y + r * y * y)
      = (p * x + q * y) * (p * x + q * y) + (p * r - q * q) * y * y := by
  have hsq := sq_add (p * x) (q * y)
  have e1 : (p * x) * (p * x) = p * (p * x * x) := by
    calc (p * x) * (p * x) = p * (x * (p * x)) := Int.mul_assoc p x (p * x)
      _ = p * (p * (x * x)) := by rw [comm3 x p x]
      _ = p * (p * x * x) := by rw [Int.mul_assoc p x x]
  have e2 : (p * x) * (q * y) = (p * q) * (x * y) := swap_mid p x q y
  have e3 : (q * y) * (q * y) = (q * q) * (y * y) := swap_mid q y q y
  have e4 : p * (2 * q * x * y) = 2 * ((p * q) * (x * y)) := by
    simp only [two_mul_int, Int.add_mul, Int.mul_add, Int.mul_assoc]
  have e5 : p * (r * y * y) = (p * r) * (y * y) := by
    calc p * (r * y * y) = (p * (r * y)) * y := (Int.mul_assoc p (r * y) y).symm
      _ = ((p * r) * y) * y := by rw [Int.mul_assoc p r y]
      _ = (p * r) * (y * y) := Int.mul_assoc (p * r) y y
  rw [hsq, e1, Int.mul_assoc 2 (p * x) (q * y), e2, e3,
    Int.mul_add, Int.mul_add, e4, e5, Int.sub_mul, Int.sub_mul,
    Int.mul_assoc (p * r) y y, Int.mul_assoc (q * q) y y]
  omega

#print axioms lyap_completion

theorem lyap_nonneg (p q r x y : Int)
    (hp : 0 < p) (hdet : 0 ≤ p * r - q * q) :
    0 ≤ p * x * x + 2 * q * x * y + r * y * y := by
  have hid := lyap_completion p q r x y
  have h1 : 0 ≤ (p * x + q * y) * (p * x + q * y) := sq_nonneg_int _
  have h2 : 0 ≤ (p * r - q * q) * y * y := by
    rw [Int.mul_assoc]
    exact Int.mul_nonneg hdet (sq_nonneg_int y)
  have h3 : 0 ≤ p * (p * x * x + 2 * q * x * y + r * y * y) := by omega
  have h4 : p * 0 ≤ p * (p * x * x + 2 * q * x * y + r * y * y) := by
    rw [Int.mul_zero]
    exact h3
  exact Int.le_of_mul_le_mul_left h4 hp

#print axioms lyap_nonneg

theorem sym2_lyap (a b d x y : Int)
    (hp : 0 < 1 - a * a - b * b)
    (hdet : 0 ≤ (1 - a * a - b * b) * (1 - b * b - d * d) - (b * (a + d)) * (b * (a + d))) :
    0 ≤ (1 - a * a - b * b) * x * x + 2 * (-(b * (a + d))) * x * y
        + (1 - b * b - d * d) * y * y := by
  have hdet' : 0 ≤ (1 - a * a - b * b) * (1 - b * b - d * d)
      - (-(b * (a + d))) * (-(b * (a + d))) := by
    rwa [Int.neg_mul_neg]
  exact lyap_nonneg _ _ _ _ _ hp hdet'

#print axioms sym2_lyap

theorem gershgorin2_disc (a b d lam : Int)
    (h : (lam - a) * (lam - d) = b * b) :
    (lam - a) * (lam - a) ≤ b * b ∨ (lam - d) * (lam - d) ≤ b * b := by
  by_cases h1 : (lam - a) * (lam - a) ≤ b * b
  · exact Or.inl h1
  by_cases h2 : (lam - d) * (lam - d) ≤ b * b
  · exact Or.inr h2
  exfalso
  have hb : 0 ≤ b * b := sq_nonneg_int b
  have hx : 0 < (lam - a) * (lam - a) := by omega
  have hy : 0 < (lam - d) * (lam - d) := by omega
  have hprod_eq : ((lam - a) * (lam - a)) * ((lam - d) * (lam - d)) = (b * b) * (b * b) := by
    have e := swap_mid (lam - a) (lam - a) (lam - d) (lam - d)
    rw [h] at e
    exact e
  have hlt : (b * b) * (b * b) < ((lam - a) * (lam - a)) * ((lam - d) * (lam - d)) := by
    by_cases hb0 : b * b = 0
    · have e0 : (b * b) * (b * b) = 0 := by rw [hb0, Int.mul_zero]
      rw [e0]
      exact Int.mul_pos hx hy
    · have hbpos : 0 < b * b := by omega
      have s1 : (b * b) * (b * b) < ((lam - a) * (lam - a)) * (b * b) :=
        (Int.mul_lt_mul_right hbpos).mpr (by omega)
      have s2 : ((lam - a) * (lam - a)) * (b * b)
          < ((lam - a) * (lam - a)) * ((lam - d) * (lam - d)) :=
        (Int.mul_lt_mul_left hx).mpr (by omega)
      omega
  omega

#print axioms gershgorin2_disc

theorem witness_B2_F1_neg :
    (34359738368 : Int) * 34359738368 - (34359738368 + 4) * 34359738368
      + 2 * (34359738368 + 2) < 0 := by decide

#print axioms witness_B2_F1_neg

theorem witness_B2_margin_pos :
    (34359738368 : Int) * 34359738368 - (34359738368 + 2) * 2 > 0 := by decide

#print axioms witness_B2_margin_pos

theorem witness_I2_margin_zero :
    (34359738368 : Int) * 34359738368 - 34359738368 * 34359738368 = 0 := by decide

#print axioms witness_I2_margin_zero

theorem witness_B4_excess :
    (34359738368 : Int) + 4 - 34359738368 = 4 := by decide

#print axioms witness_B4_excess

theorem witness_W2C_gain :
    (17 : Int) ^ 8 * 2500 > 2809 * (16 : Int) ^ 8 := by decide

#print axioms witness_W2C_gain

theorem witness_NN_transient :
    64 * (34359734272 : Int) ^ 14 * (34359738368 : Int) ^ 2
      + 4 * (34359734272 : Int) ^ 16 > 9 * (34359738368 : Int) ^ 16 := by decide

#print axioms witness_NN_transient

theorem witness_repaired_gain :
    (8388607 : Int) ^ 8 * 1000 < 1001 * (8388608 : Int) ^ 8 := by decide

#print axioms witness_repaired_gain
