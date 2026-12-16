/-!
Exact algebraic core for the quantized Birkhoff mixing and Schur-Cohn
stability braid.  Pure Init library code only, with no incomplete proofs and no choice axioms.

Conventions: polynomials are scaled by a positive integer denominator `D` so
every rational lemma holds uniformly over `Int` without unit-denominator
degeneracy.  For degree 2, `D*z^2 + c1*z + c0` has Jury positivity conditions
`0 < D^2 - c0^2`, `0 < D + c1 + c0`, `0 < D - c1 + c0`.  For degree 3,
`D*z^3 + a2*z^2 + a1*z + a0` has first Schur step `B0 = D^2 - a0^2` and
`B2 = D*a2 - a0*a1` with condition `B0^2 > B2^2`.  Rational dilation by
`0 <= s / S <= 1` shrinks the squared constant term, and the symmetric `2x2`
Lyapunov theorem certifies Euclidean non-expansiveness for all integer vectors.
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

theorem sq_sub_sq_factor (x y : Int) : x * x - y * y = (x - y) * (x + y) := by
  simp only [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.neg_mul]
  rw [Int.mul_comm y x]
  omega

#print axioms sq_sub_sq_factor

theorem sub_sq_pos (D c : Int) (h1 : -D < c) (h2 : c < D) : 0 < D * D - c * c := by
  rw [sq_sub_sq_factor]
  exact Int.mul_pos (by omega) (by omega)

#print axioms sub_sq_pos

theorem jury2_package (D c0 c1 : Int)
    (hlo : -D < c0) (hhi : c0 < D)
    (h1 : 0 < D + c1 + c0) (h2 : 0 < D - c1 + c0) :
    0 < D * D - c0 * c0 ∧ 0 < D + c1 + c0 ∧ 0 < D - c1 + c0 :=
  ⟨sub_sq_pos D c0 hlo hhi, h1, h2⟩

#print axioms jury2_package

theorem jury3_det_pos (D a0 a1 a2 : Int)
    (hlt : D * a2 - a0 * a1 < D * D - a0 * a0)
    (hgt : -(D * D - a0 * a0) < D * a2 - a0 * a1) :
    0 < (D * D - a0 * a0) * (D * D - a0 * a0)
      - (D * a2 - a0 * a1) * (D * a2 - a0 * a1) := by
  rw [sq_sub_sq_factor]
  exact Int.mul_pos (by omega) (by omega)

#print axioms jury3_det_pos

theorem dilate2_shrink (c s S : Int)
    (hc0 : 0 ≤ c) (hs0 : 0 ≤ s) (hs1 : s ≤ S) :
    c * s * s ≤ c * S * S := by
  have hfac : S * S - s * s = (S - s) * (S + s) := sq_sub_sq_factor S s
  have hprod : 0 ≤ (S - s) * (S + s) := Int.mul_nonneg (by omega) (by omega)
  have hss : s * s ≤ S * S := by omega
  calc c * s * s = c * (s * s) := Int.mul_assoc c s s
    _ ≤ c * (S * S) := Int.mul_le_mul_of_nonneg_left hss hc0
    _ = c * S * S := (Int.mul_assoc c S S).symm

#print axioms dilate2_shrink

theorem dilate_sq_le (c s S : Int)
    (hs0 : 0 ≤ s) (hs1 : s ≤ S) :
    (c * s * s) * (c * s * s) ≤ (c * S * S) * (c * S * S) := by
  have hfac1 : S * S - s * s = (S - s) * (S + s) := sq_sub_sq_factor S s
  have hprod1 : 0 ≤ (S - s) * (S + s) := Int.mul_nonneg (by omega) (by omega)
  have hss : s * s ≤ S * S := by omega
  have hss_nn : 0 ≤ s * s := sq_nonneg_int s
  have hS2_nn : 0 ≤ S * S := sq_nonneg_int S
  have hfac2 : (S * S) * (S * S) - (s * s) * (s * s)
      = (S * S - s * s) * (S * S + s * s) := sq_sub_sq_factor (S * S) (s * s)
  have hprod2 : 0 ≤ (S * S - s * s) * (S * S + s * s) :=
    Int.mul_nonneg (by omega) (by omega)
  have hS4 : (s * s) * (s * s) ≤ (S * S) * (S * S) := by omega
  have e1 : (c * s * s) * (c * s * s) = (c * c) * ((s * s) * (s * s)) := by
    rw [Int.mul_assoc c s s, swap_mid]
  have e2 : (c * S * S) * (c * S * S) = (c * c) * ((S * S) * (S * S)) := by
    rw [Int.mul_assoc c S S, swap_mid]
  rw [e1, e2]
  exact Int.mul_le_mul_of_nonneg_left hS4 (sq_nonneg_int c)

#print axioms dilate_sq_le

theorem jury2_dilated_pos (D c0 s S : Int)
    (hs0 : 0 ≤ s) (hs1 : s ≤ S) (hS : 0 < S)
    (hstrict : c0 * c0 < D * D) :
    (c0 * s * s) * (c0 * s * s) < (D * S * S) * (D * S * S) := by
  have h1 := dilate_sq_le c0 s S hs0 hs1
  have hS2 : 0 < S * S := Int.mul_pos hS hS
  have hS4 : 0 < (S * S) * (S * S) := Int.mul_pos hS2 hS2
  have h2 : (c0 * c0) * ((S * S) * (S * S)) < (D * D) * ((S * S) * (S * S)) :=
    (Int.mul_lt_mul_right hS4).mpr hstrict
  have e1 : (c0 * S * S) * (c0 * S * S) = (c0 * c0) * ((S * S) * (S * S)) := by
    rw [Int.mul_assoc c0 S S, swap_mid]
  have e2 : (D * S * S) * (D * S * S) = (D * D) * ((S * S) * (S * S)) := by
    rw [Int.mul_assoc D S S, swap_mid]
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

theorem sym2_lyap_identity (D a b d x y : Int) :
    D * D * (x * x + y * y)
      - ((a * x + b * y) * (a * x + b * y) + (b * x + d * y) * (b * x + d * y))
      = (D * D - a * a - b * b) * x * x
        + 2 * (-(b * (a + d))) * x * y
        + (D * D - b * b - d * d) * y * y := by
  have h1 := sq_add (a * x) (b * y)
  have h2 := sq_add (b * x) (d * y)
  have e1 : (a * x) * (a * x) = (a * a) * (x * x) := swap_mid a x a x
  have e2 : (b * y) * (b * y) = (b * b) * (y * y) := swap_mid b y b y
  have e3 : (b * x) * (b * x) = (b * b) * (x * x) := swap_mid b x b x
  have e4 : (d * y) * (d * y) = (d * d) * (y * y) := swap_mid d y d y
  have e5 : (a * x) * (b * y) = (b * a) * (x * y) := by
    rw [swap_mid, Int.mul_comm a b]
  have e6 : (b * x) * (d * y) = (b * d) * (x * y) := swap_mid b x d y
  rw [h1, h2, Int.mul_assoc 2 (a * x) (b * y), Int.mul_assoc 2 (b * x) (d * y),
    e1, e2, e3, e4, e5, e6]
  simp only [two_mul_int, Int.mul_add, Int.add_mul, Int.sub_mul,
    Int.neg_mul, Int.mul_neg, Int.mul_assoc]
  omega

#print axioms sym2_lyap_identity

theorem sym2_lyap (D a b d x y : Int)
    (hp : 0 < D * D - a * a - b * b)
    (hdet : 0 ≤ (D * D - a * a - b * b) * (D * D - b * b - d * d)
      - (b * (a + d)) * (b * (a + d))) :
    (a * x + b * y) * (a * x + b * y) + (b * x + d * y) * (b * x + d * y)
      ≤ D * D * (x * x + y * y) := by
  have hdet' : 0 ≤ (D * D - a * a - b * b) * (D * D - b * b - d * d)
      - (-(b * (a + d))) * (-(b * (a + d))) := by
    rwa [Int.neg_mul_neg]
  have hq := lyap_nonneg (D * D - a * a - b * b) (-(b * (a + d))) (D * D - b * b - d * d) x y hp hdet'
  have hid := sym2_lyap_identity D a b d x y
  omega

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
    (34359738368 : Int) * 34359738368
      - (17179869186 + 17179869186) * 34359738368
      + (17179869186 * 17179869186 - 17179869184 * 17179869184) < 0 := by decide

#print axioms witness_B2_F1_neg

theorem witness_B2_margin_pos :
    (34359738368 : Int) * 34359738368
      - (17179869186 * 17179869186 - 17179869184 * 17179869184) > 0 := by decide

#print axioms witness_B2_margin_pos

theorem witness_I2_margin_zero :
    (34359738368 : Int) * 34359738368
      - (34359738368 * 34359738368 - 0 * 0) = 0 := by decide

#print axioms witness_I2_margin_zero

theorem witness_B4_excess :
    (8589934594 : Int) + 8589934594 + 8589934592 + 8589934592 - 34359738368 = 4 := by decide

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

theorem witness_repaired_W2C_nonexpansive (x y : Int) :
    (75497463 * x + 67108856 * y) * (75497463 * x + 67108856 * y)
      + (67108856 * x + 75497463 * y) * (67108856 * x + 75497463 * y)
      ≤ 142606336 * 142606336 * (x * x + y * y) :=
  sym2_lyap 142606336 75497463 67108856 75497463 x y (by decide) (by decide)

#print axioms witness_repaired_W2C_nonexpansive
