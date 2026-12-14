/-
SPDX-License-Identifier: Apache-2.0
Pure-Init Lean 4.36.0 Formal Certificate:
  Hadamard DC Separation, Grouped-Hadamard Thresholds,
  Dyadic A = D Dead-Zone & Chiral Had.16.3^T Orientation Asymmetry,
  and Orthogonal PC-WSC+DRQ (H_a = H + a I) Coupling.

Zero Mathlib dependencies; verified with `leanchecker --fresh` and literal `[]` axiom checks.
-/
import Init

namespace HadamardDCSeparation

abbrev Vec (d : Nat) := Fin d -> Int
abbrev Mat (r c : Nat) := Fin r -> Fin c -> Int
abbrev SqMat (d : Nat) := Mat d d

def sumCoords : (n : Nat) -> (Fin n -> Int) -> Int
  | 0, _ => 0
  | n + 1, f => sumCoords n (fun i => f i.castSucc) + f (Fin.last n)

def dot {d : Nat} (u v : Vec d) : Int :=
  sumCoords d (fun i => u i * v i)

def normSq {d : Nat} (u : Vec d) : Int :=
  dot u u

def matVec {r c : Nat} (M : Mat r c) (x : Vec c) : Vec r :=
  fun i => sumCoords c (fun j => M i j * x j)

def matMul {r m c : Nat} (A : Mat r m) (B : Mat m c) : Mat r c :=
  fun i j => sumCoords m (fun k => A i k * B k j)

def transpose {r c : Nat} (M : Mat r c) : Mat c r :=
  fun i j => M j i

def trace {d : Nat} (M : SqMat d) : Int :=
  sumCoords d (fun i => M i i)

def quadForm {d : Nat} (H : SqMat d) (e : Vec d) : Int :=
  dot e (matVec H e)

def addMat {r c : Nat} (A B : Mat r c) : Mat r c :=
  fun i j => A i j + B i j

def subMat {r c : Nat} (A B : Mat r c) : Mat r c :=
  fun i j => A i j - B i j

def scaleMat {r c : Nat} (a : Int) (A : Mat r c) : Mat r c :=
  fun i j => a * A i j

def idMat (d : Nat) : SqMat d :=
  fun i j => if i = j then 1 else 0

def ridgeMat {d : Nat} (H : SqMat d) (a : Int) : SqMat d :=
  addMat H (scaleMat a (idMat d))

abbrev IsSymm {d : Nat} (H : SqMat d) : Prop :=
  ∀ i j : Fin d, H i j = H j i

abbrev IsScaledOrthogLeft {d : Nat} (s : Int) (Q : SqMat d) : Prop :=
  ∀ i j : Fin d, matMul (transpose Q) Q i j = if i = j then s else 0

abbrev IsScaledOrthogRight {d : Nat} (s : Int) (Q : SqMat d) : Prop :=
  ∀ i j : Fin d, matMul Q (transpose Q) i j = if i = j then s else 0

def centeredVec (d : Nat) (x : Vec d) : Vec d :=
  let s := sumCoords d x
  fun j => (d : Int) * x j - s

def constVec (d : Nat) (c : Int) : Vec d :=
  fun _ => c

def basisVec {d : Nat} (j : Fin d) : Vec d :=
  fun i => if i = j then 1 else 0

/-! ## Section 1: Exact Summation, Inner-Product & Norm Lemmas -/

theorem sumCoords_congr {n : Nat} {f g : Fin n -> Int}
    (h : ∀ i, f i = g i) : sumCoords n f = sumCoords n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold sumCoords
    have hi := ih (f := fun i => f i.castSucc) (g := fun i => g i.castSucc) (fun i => h i.castSucc)
    rw [hi, h (Fin.last n)]

theorem sumCoords_zero (n : Nat) : sumCoords n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold sumCoords
    rw [ih]
    rfl

theorem sumCoords_add {n : Nat} (f g : Fin n -> Int) :
    sumCoords n (fun i => f i + g i) = sumCoords n f + sumCoords n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold sumCoords
    simp only
    rw [ih]
    omega

theorem sumCoords_sub {n : Nat} (f g : Fin n -> Int) :
    sumCoords n (fun i => f i - g i) = sumCoords n f - sumCoords n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold sumCoords
    simp only
    rw [ih]
    omega

theorem sumCoords_scale {n : Nat} (a : Int) (f : Fin n -> Int) :
    sumCoords n (fun i => a * f i) = a * sumCoords n f := by
  induction n with
  | zero =>
    unfold sumCoords
    rw [Int.mul_zero]
  | succ n ih =>
    unfold sumCoords
    simp only
    rw [ih]
    rw [Int.mul_add]

theorem sumCoords_scale_right {n : Nat} (a : Int) (f : Fin n -> Int) :
    sumCoords n (fun i => f i * a) = sumCoords n f * a := by
  induction n with
  | zero =>
    unfold sumCoords
    rw [Int.zero_mul]
  | succ n ih =>
    unfold sumCoords
    simp only
    rw [ih]
    rw [Int.add_mul]

theorem sumCoords_const (n : Nat) (c : Int) :
    sumCoords n (fun _ => c) = (n : Int) * c := by
  induction n with
  | zero =>
    unfold sumCoords
    change (0 : Int) = (0 : Int) * c
    rw [Int.zero_mul]
  | succ n ih =>
    unfold sumCoords
    simp only
    rw [ih]
    have hcast : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
    rw [hcast, Int.add_mul, Int.one_mul]

theorem sumCoords_comm {r c : Nat} (f : Fin r -> Fin c -> Int) :
    sumCoords r (fun i => sumCoords c (fun j => f i j)) =
      sumCoords c (fun j => sumCoords r (fun i => f i j)) := by
  induction r with
  | zero =>
    change 0 = sumCoords c (fun _ => 0)
    exact (sumCoords_zero c).symm
  | succ r ih =>
    have hlhs : sumCoords (r + 1) (fun i => sumCoords c (fun j => f i j)) =
        sumCoords r (fun i => sumCoords c (fun j => f i.castSucc j)) +
          sumCoords c (fun j => f (Fin.last r) j) := rfl
    have hrhs : sumCoords c (fun j => sumCoords (r + 1) (fun i => f i j)) =
        sumCoords c (fun j => sumCoords r (fun i => f i.castSucc j) + f (Fin.last r) j) := rfl
    rw [hlhs, hrhs, ih (fun i j => f i.castSucc j), ← sumCoords_add]

theorem sumCoords_nonneg {n : Nat} (f : Fin n -> Int) (h : ∀ i, 0 ≤ f i) :
    0 ≤ sumCoords n f := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ n ih =>
    unfold sumCoords
    have h1 := ih (fun i => f i.castSucc) (fun i => h i.castSucc)
    have h2 := h (Fin.last n)
    omega

theorem sumCoords_ite_eq {n : Nat} (k : Fin n) (f : Fin n -> Int) :
    sumCoords n (fun i => if i = k then f i else 0) = f k := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    unfold sumCoords
    cases k using Fin.lastCases with
    | last =>
      have h0 : sumCoords n (fun i : Fin n => if i.castSucc = Fin.last n then f i.castSucc else 0) = 0 := by
        have hcongr : sumCoords n (fun i : Fin n => if i.castSucc = Fin.last n then f i.castSucc else 0) =
            sumCoords n (fun _ => 0) := by
          apply sumCoords_congr
          intro i
          have hne : i.castSucc ≠ Fin.last n := by
            intro h; have hv := congrArg Fin.val h; simp [Fin.castSucc, Fin.last] at hv; omega
          simp [hne]
        rw [hcongr, sumCoords_zero]
      rw [h0]
      simp
    | cast j =>
      have hne_last : Fin.last n ≠ j.castSucc := by
        intro h; have hv := congrArg Fin.val h; simp [Fin.castSucc, Fin.last] at hv; omega
      simp only [hne_last, ite_false, Int.add_zero]
      have hcongr : sumCoords n (fun i : Fin n => if i.castSucc = j.castSucc then f i.castSucc else 0) =
          sumCoords n (fun i : Fin n => if i = j then f i.castSucc else 0) := by
        apply sumCoords_congr
        intro i
        by_cases hij : i = j
        · subst hij; simp
        · have hne : i.castSucc ≠ j.castSucc := by
            intro heq; apply hij
            have hv : i.castSucc.val = j.castSucc.val := congrArg Fin.val heq
            exact Fin.ext hv
          simp [hij, hne]
      rw [hcongr]
      exact ih j (fun i => f i.castSucc)

theorem sumCoords_ite_eq_right {n : Nat} (k : Fin n) (f : Fin n -> Int) :
    sumCoords n (fun i => if k = i then f i else 0) = f k := by
  have hc : sumCoords n (fun i => if k = i then f i else 0) =
      sumCoords n (fun i => if i = k then f i else 0) := by
    apply sumCoords_congr
    intro i
    by_cases h : i = k
    · subst h; simp
    · have h2 : k ≠ i := fun heq => h heq.symm
      simp [h, h2]
  rw [hc]
  exact sumCoords_ite_eq k f

theorem sumCoords_ite_const {n : Nat} (k : Fin n) (v : Int) :
    sumCoords n (fun i => if i = k then v else 0) = v :=
  sumCoords_ite_eq k (fun _ => v)

theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -a := by omega
    have hmul : 0 ≤ (-a) * (-a) := Int.mul_nonneg hneg hneg
    have heq : (-a) * (-a) = a * a := Int.neg_mul_neg a a
    rw [heq] at hmul
    exact hmul

theorem normSq_nonneg {d : Nat} (u : Vec d) : 0 ≤ normSq u := by
  unfold normSq dot
  exact sumCoords_nonneg (fun i => u i * u i) (fun i => int_sq_nonneg (u i))

theorem dot_comm {d : Nat} (u v : Vec d) : dot u v = dot v u := by
  unfold dot
  apply sumCoords_congr
  intro i
  exact Int.mul_comm (u i) (v i)

theorem dot_add_left {d : Nat} (u v w : Vec d) :
    dot (fun i => u i + v i) w = dot u w + dot v w := by
  unfold dot
  have hc : sumCoords d (fun i => (u i + v i) * w i) =
      sumCoords d (fun i => u i * w i + v i * w i) := by
    apply sumCoords_congr
    intro i
    exact Int.add_mul (u i) (v i) (w i)
  rw [hc, sumCoords_add]

theorem dot_add_right {d : Nat} (u v w : Vec d) :
    dot u (fun i => v i + w i) = dot u v + dot u w := by
  rw [dot_comm, dot_add_left, dot_comm v u, dot_comm w u]

theorem dot_scale_left {d : Nat} (a : Int) (u v : Vec d) :
    dot (fun i => a * u i) v = a * dot u v := by
  unfold dot
  have hc : sumCoords d (fun i => a * u i * v i) =
      sumCoords d (fun i => a * (u i * v i)) := by
    apply sumCoords_congr
    intro i
    exact Int.mul_assoc a (u i) (v i)
  rw [hc, sumCoords_scale]

theorem dot_scale_right {d : Nat} (a : Int) (u v : Vec d) :
    dot u (fun i => a * v i) = a * dot u v := by
  rw [dot_comm, dot_scale_left, dot_comm]

/-! ## Section 2: Exact DC Concentration, Mean-Centering & Affine Bias Folding -/

theorem centeredVec_sum_zero (d : Nat) (x : Vec d) :
    sumCoords d (centeredVec d x) = 0 := by
  unfold centeredVec
  simp only
  rw [sumCoords_sub, sumCoords_scale, sumCoords_const]
  omega

theorem dc_coord_eq_sum {d : Nat} (Q : SqMat d) (i0 : Fin d)
    (hrow0 : ∀ j : Fin d, Q i0 j = 1) (x : Vec d) :
    matVec Q x i0 = sumCoords d x := by
  unfold matVec
  apply sumCoords_congr
  intro j
  rw [hrow0 j, Int.one_mul]

theorem dc_const_amplitude_and_power {d : Nat} (Q : SqMat d) (i0 : Fin d)
    (hrow0 : ∀ j : Fin d, Q i0 j = 1) (mu : Int) :
    matVec Q (constVec d mu) i0 = (d : Int) * mu ∧
      matVec Q (constVec d mu) i0 * matVec Q (constVec d mu) i0 =
        ((d : Int) * (d : Int)) * (mu * mu) := by
  have h1 : matVec Q (constVec d mu) i0 = (d : Int) * mu := by
    rw [dc_coord_eq_sum Q i0 hrow0]
    exact sumCoords_const d mu
  refine ⟨h1, ?_⟩
  rw [h1]
  have hring : ((d : Int) * mu) * ((d : Int) * mu) = ((d : Int) * (d : Int)) * (mu * mu) := by
    rw [Int.mul_assoc, ← Int.mul_assoc mu (d : Int) mu, Int.mul_comm mu (d : Int),
        Int.mul_assoc (d : Int) mu mu, ← Int.mul_assoc]
  exact hring

theorem centered_dc_coord_zero {d : Nat} (Q : SqMat d) (i0 : Fin d)
    (hrow0 : ∀ j : Fin d, Q i0 j = 1) (x : Vec d) :
    matVec Q (centeredVec d x) i0 = 0 := by
  rw [dc_coord_eq_sum Q i0 hrow0, centeredVec_sum_zero]

theorem centered_ac_coord_invariant {d : Nat} (Q : SqMat d) (i : Fin d)
    (hzero : sumCoords d (fun j => Q i j) = 0) (x : Vec d) :
    matVec Q (centeredVec d x) i = (d : Int) * matVec Q x i := by
  unfold matVec centeredVec
  have hc : sumCoords d (fun j => Q i j * ((d : Int) * x j - sumCoords d x)) =
      sumCoords d (fun j => (d : Int) * (Q i j * x j) - Q i j * sumCoords d x) := by
    apply sumCoords_congr
    intro j
    rw [Int.mul_sub]
    have hmul : Q i j * ((d : Int) * x j) = (d : Int) * (Q i j * x j) := by
      rw [← Int.mul_assoc, Int.mul_comm (Q i j) (d : Int), Int.mul_assoc]
    rw [hmul]
  rw [hc, sumCoords_sub, sumCoords_scale, sumCoords_scale_right, hzero, Int.zero_mul, Int.sub_zero]

theorem pythagorean_dc_ac_split (d : Nat) (x : Vec d) :
    (d : Int) * ((d : Int) * normSq x) =
      (d : Int) * (sumCoords d x * sumCoords d x) + normSq (centeredVec d x) := by
  unfold normSq dot centeredVec
  let S := sumCoords d x
  have hexp : sumCoords d (fun j => ((d : Int) * x j - S) * ((d : Int) * x j - S)) =
      sumCoords d (fun j => (d : Int) * ((d : Int) * (x j * x j)) -
        ((2 * (d : Int) * S) * x j - S * S)) := by
    apply sumCoords_congr
    intro j
    have h1 : ((d : Int) * x j - S) * ((d : Int) * x j - S) =
        ((d : Int) * x j) * ((d : Int) * x j) - ((d : Int) * x j) * S -
        (S * ((d : Int) * x j) - S * S) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have h2 : ((d : Int) * x j) * ((d : Int) * x j) = (d : Int) * ((d : Int) * (x j * x j)) := by
      rw [Int.mul_assoc, ← Int.mul_assoc (x j) (d : Int) (x j), Int.mul_comm (x j) (d : Int),
          Int.mul_assoc (d : Int) (x j) (x j), ← Int.mul_assoc]
    have h3 : ((d : Int) * x j) * S + S * ((d : Int) * x j) = (2 * (d : Int) * S) * x j := by
      have ha : S * ((d : Int) * x j) = ((d : Int) * x j) * S := Int.mul_comm S ((d : Int) * x j)
      have hb : ((d : Int) * x j) * S = ((d : Int) * S) * x j := by
        rw [Int.mul_assoc, Int.mul_comm (x j) S, ← Int.mul_assoc]
      rw [ha, hb]
      have h2m : (2 * (d : Int) * S) * x j = ((d : Int) * S) * x j + ((d : Int) * S) * x j := by
        have h2a : (2 : Int) * (d : Int) = (d : Int) + (d : Int) := by omega
        rw [h2a, Int.add_mul, Int.add_mul]
      rw [h2m]
    omega
  rw [hexp, sumCoords_sub, sumCoords_scale, sumCoords_scale, sumCoords_sub,
      sumCoords_scale, sumCoords_const]
  have hS : (2 * (d : Int) * S) * S = (d : Int) * (S * S) + (d : Int) * (S * S) := by
    have h2a : (2 : Int) * (d : Int) = (d : Int) + (d : Int) := by omega
    rw [h2a, Int.add_mul, Int.add_mul, Int.mul_assoc]
  have hSeq : sumCoords d x = S := rfl
  rw [hSeq]
  omega

theorem orthog_inner_product {d : Nat} (s : Int) (Q : SqMat d)
    (hQ : IsScaledOrthogLeft s Q) (u v : Vec d) :
    dot (matVec Q u) (matVec Q v) = s * dot u v := by
  unfold dot matVec
  have hstep1 : sumCoords d (fun i => sumCoords d (fun j => Q i j * u j) * sumCoords d (fun k => Q i k * v k)) =
      sumCoords d (fun i => sumCoords d (fun j => sumCoords d (fun k => (Q i j * Q i k) * (u j * v k)))) := by
    apply sumCoords_congr
    intro i
    rw [← sumCoords_scale_right]
    apply sumCoords_congr
    intro j
    rw [← sumCoords_scale]
    apply sumCoords_congr
    intro k
    rw [Int.mul_assoc, ← Int.mul_assoc (u j) (Q i k) (v k), Int.mul_comm (u j) (Q i k),
        Int.mul_assoc (Q i k) (u j) (v k), ← Int.mul_assoc]
  rw [hstep1, sumCoords_comm]
  have hstep2 : sumCoords d (fun j => sumCoords d (fun i => sumCoords d (fun k => (Q i j * Q i k) * (u j * v k)))) =
      sumCoords d (fun j => sumCoords d (fun k => (matMul (transpose Q) Q j k) * (u j * v k))) := by
    apply sumCoords_congr
    intro j
    rw [sumCoords_comm]
    apply sumCoords_congr
    intro k
    unfold matMul transpose
    rw [← sumCoords_scale_right]
  rw [hstep2]
  have hstep3 : sumCoords d (fun j => sumCoords d (fun k => (matMul (transpose Q) Q j k) * (u j * v k))) =
      sumCoords d (fun j => s * (u j * v j)) := by
    apply sumCoords_congr
    intro j
    have hinner : sumCoords d (fun k => (matMul (transpose Q) Q j k) * (u j * v k)) =
        sumCoords d (fun k => if j = k then s * (u j * v k) else 0) := by
      apply sumCoords_congr
      intro k
      rw [hQ j k]
      by_cases hjk : j = k
      · simp [hjk]
      · simp [hjk]
    rw [hinner, sumCoords_ite_eq_right j (fun k => s * (u j * v k))]
  rw [hstep3, sumCoords_scale]

theorem orthog_parseval_normSq {d : Nat} (s : Int) (Q : SqMat d)
    (hQ : IsScaledOrthogLeft s Q) (u : Vec d) :
    normSq (matVec Q u) = s * normSq u :=
  orthog_inner_product s Q hQ u u

theorem centered_orthog_energy_exact {d : Nat} (s : Int) (Q : SqMat d)
    (hQ : IsScaledOrthogLeft s Q) (x : Vec d) :
    normSq (matVec Q (centeredVec d x)) = s * normSq (centeredVec d x) :=
  orthog_parseval_normSq s Q hQ (centeredVec d x)

theorem affine_bias_fold_exact (d : Nat) (w x : Vec d) (b : Int) :
    (d : Int) * (dot w x + b) =
      dot w (centeredVec d x) + ((d : Int) * b + sumCoords d x * sumCoords d w) := by
  unfold dot centeredVec
  have hc : sumCoords d (fun j => w j * ((d : Int) * x j - sumCoords d x)) =
      sumCoords d (fun j => (d : Int) * (w j * x j) - w j * sumCoords d x) := by
    apply sumCoords_congr
    intro j
    rw [Int.mul_sub]
    have hm : w j * ((d : Int) * x j) = (d : Int) * (w j * x j) := by
      rw [← Int.mul_assoc, Int.mul_comm (w j) (d : Int), Int.mul_assoc]
    rw [hm]
  rw [hc, sumCoords_sub, sumCoords_scale, sumCoords_scale_right, Int.mul_add]
  have hcomm : sumCoords d w * sumCoords d x = sumCoords d x * sumCoords d w :=
    Int.mul_comm (sumCoords d w) (sumCoords d x)
  omega

theorem affine_bias_fold_rotated_exact {d : Nat} (s : Int) (Q : SqMat d)
    (hQ : IsScaledOrthogLeft s Q) (w x : Vec d) (b : Int) :
    s * ((d : Int) * (dot w x + b)) =
      dot (matVec Q w) (matVec Q (centeredVec d x)) +
        s * ((d : Int) * b + sumCoords d x * sumCoords d w) := by
  rw [orthog_inner_product s Q hQ w (centeredVec d x)]
  rw [← Int.mul_add]
  rw [affine_bias_fold_exact d w x b]

theorem swiglu_zero_mean_no_regression (d : Nat) (x : Vec d)
    (hzero : sumCoords d x = 0) :
    ∀ j : Fin d, centeredVec d x j = (d : Int) * x j := by
  intro j
  unfold centeredVec
  simp only [hzero, Int.sub_zero]

/-! ## Section 3: Grouped-Hadamard DC Reduction & Exact Uniform MSE Crossover Thresholds -/

def maxInt (a b : Int) : Int := if a ≤ b then b else a

theorem grouped_dc_power_ratio (m g mu : Int) :
    (m * g) * (mu * mu) = m * (g * (mu * mu)) :=
  Int.mul_assoc m g (mu * mu)

theorem grouped_peak_strictly_below_full (m g mu : Int)
    (hm : 2 ≤ m) (hg : 1 ≤ g) (hmu : mu ≠ 0) :
    g * (mu * mu) < (m * g) * (mu * mu) := by
  have hsq_pos : 0 < mu * mu := by
    by_cases hp : 0 < mu
    · exact Int.mul_pos hp hp
    · have hn : 0 < -mu := by omega
      have hpos := Int.mul_pos hn hn
      rw [Int.neg_mul_neg] at hpos
      exact hpos
  have hdiff : (m * g) * (mu * mu) - g * (mu * mu) = ((m - 1) * g) * (mu * mu) := by
    rw [Int.sub_mul, Int.one_mul, Int.sub_mul]
  have hmg_pos : 0 < (m - 1) * g := Int.mul_pos (by omega) (by omega)
  have hpos : 0 < ((m - 1) * g) * (mu * mu) := Int.mul_pos hmg_pos hsq_pos
  omega

theorem uncent_full_strictly_worse_than_cent_above_threshold
    (K mu c sigma : Int) (hK : 2 ≤ K) (hthresh : c * c * (sigma * sigma) < K * (mu * mu)) :
    (K - 1) * (c * c * (sigma * sigma)) < K * maxInt (K * (mu * mu)) (c * c * (sigma * sigma)) := by
  have hmax : maxInt (K * (mu * mu)) (c * c * (sigma * sigma)) = K * (mu * mu) := by
    unfold maxInt
    have hnot : ¬ (K * (mu * mu) ≤ c * c * (sigma * sigma)) := by omega
    simp [hnot]
  rw [hmax]
  have hcs_nn : 0 ≤ c * c * (sigma * sigma) :=
    Int.mul_nonneg (int_sq_nonneg c) (int_sq_nonneg sigma)
  have h1 : (K - 1) * (c * c * (sigma * sigma)) ≤ K * (c * c * (sigma * sigma)) := by
    have hd : K * (c * c * (sigma * sigma)) - (K - 1) * (c * c * (sigma * sigma)) =
        c * c * (sigma * sigma) := by
      rw [Int.sub_mul, Int.one_mul]; omega
    omega
  have h2 : K * (c * c * (sigma * sigma)) < K * (K * (mu * mu)) := by
    have hd : K * (K * (mu * mu)) - K * (c * c * (sigma * sigma)) =
        K * (K * (mu * mu) - c * c * (sigma * sigma)) := by
      rw [Int.mul_sub]
    have hpos := Int.mul_pos (by omega : 0 < K) (by omega : 0 < K * (mu * mu) - c * c * (sigma * sigma))
    omega
  omega

theorem grouped_strictly_beats_full_intermediate
    (K g mu c sigma : Int)
    (hlo : g * (mu * mu) ≤ c * c * (sigma * sigma))
    (hhi : c * c * (sigma * sigma) < K * (mu * mu)) :
    maxInt (g * (mu * mu)) (c * c * (sigma * sigma)) <
      maxInt (K * (mu * mu)) (c * c * (sigma * sigma)) := by
  unfold maxInt
  have hnot : ¬ (K * (mu * mu) ≤ c * c * (sigma * sigma)) := by omega
  simp [hlo, hnot]
  exact hhi

theorem grouped_exact_ratio_high_dc
    (m g mu c sigma : Int) (hm : 2 ≤ m)
    (hhigh : c * c * (sigma * sigma) < g * (mu * mu)) :
    maxInt ((m * g) * (mu * mu)) (c * c * (sigma * sigma)) =
        m * maxInt (g * (mu * mu)) (c * c * (sigma * sigma)) ∧
      c * c * (sigma * sigma) < maxInt (g * (mu * mu)) (c * c * (sigma * sigma)) := by
  have hg_pos : 0 < g * (mu * mu) := by
    have hnn := Int.mul_nonneg (int_sq_nonneg c) (int_sq_nonneg sigma)
    omega
  have hmg_gt : c * c * (sigma * sigma) < (m * g) * (mu * mu) := by
    have h1 : g * (mu * mu) < m * (g * (mu * mu)) := by
      have hd : m * (g * (mu * mu)) - g * (mu * mu) = (m - 1) * (g * (mu * mu)) := by
        rw [Int.sub_mul, Int.one_mul]
      have hp := Int.mul_pos (by omega : 0 < m - 1) hg_pos
      omega
    rw [Int.mul_assoc m g (mu * mu)]
    exact Int.lt_trans hhigh h1
  unfold maxInt
  have h1 : ¬ ((m * g) * (mu * mu) ≤ c * c * (sigma * sigma)) := by omega
  have h2 : ¬ (g * (mu * mu) ≤ c * c * (sigma * sigma)) := by omega
  simp [h1, h2]
  exact ⟨Int.mul_assoc m g (mu * mu), hhigh⟩

theorem uncent_full_worse_than_unrotated_threshold
    (K mu cRaw sigma : Int)
    (hthresh : (mu + cRaw * sigma) * (mu + cRaw * sigma) < K * (mu * mu)) :
    (mu + cRaw * sigma) * (mu + cRaw * sigma) <
      maxInt (K * (mu * mu)) ((mu + cRaw * sigma) * (mu + cRaw * sigma)) := by
  unfold maxInt
  have hnot : ¬ (K * (mu * mu) ≤ (mu + cRaw * sigma) * (mu + cRaw * sigma)) := by omega
  simp [hnot]
  exact hthresh

theorem fp16_scale_overhead_64_vs_32_exact :
    (16 : Int) * 2 - 16 * 1 = 16 ∧ (64 : Int) * 1 = 4 * 16 := by decide

theorem dc_power_reduction_vit_dims :
    (768 : Int) = 12 * 64 ∧ (1536 : Int) = 24 * 64 ∧ (3072 : Int) = 48 * 64 := by decide

/-! ## Section 4: Dyadic A = D Dead-Zone & Chiral Had.16.3^T Orientation Asymmetry -/

def loIdx {n : Nat} (i : Fin n) : Fin (n + n) :=
  ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right n n)⟩

def hiIdx {n : Nat} (i : Fin n) : Fin (n + n) :=
  ⟨n + i.val, Nat.add_lt_add_left i.isLt n⟩

theorem sumCoords_add_split {n : Nat} (f : Fin (n + n) -> Int) :
    sumCoords (n + n) f =
      sumCoords n (fun i => f (loIdx i)) + sumCoords n (fun i => f (hiIdx i)) := by
  suffices hgen : ∀ (m : Nat) (g : Fin (n + m) -> Int),
      sumCoords (n + m) g =
        sumCoords n (fun i => g ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right n m)⟩) +
          sumCoords m (fun j => g ⟨n + j.val, Nat.add_lt_add_left j.isLt n⟩) by
    exact hgen n f
  intro m
  induction m with
  | zero =>
    intro g
    unfold sumCoords
    rw [Int.add_zero]
    rfl
  | succ m ih =>
    intro g
    have hlhs : sumCoords (n + (m + 1)) g =
        sumCoords (n + m) (fun k => g k.castSucc) + g (Fin.last (n + m)) := rfl
    have hrhs : sumCoords (m + 1) (fun j => g ⟨n + j.val, Nat.add_lt_add_left j.isLt n⟩) =
        sumCoords m (fun j => g ⟨n + j.castSucc.val, Nat.add_lt_add_left j.castSucc.isLt n⟩) +
          g ⟨n + (Fin.last m).val, Nat.add_lt_add_left (Fin.last m).isLt n⟩ := rfl
    rw [hlhs, hrhs, ih (fun k => g k.castSucc)]
    have h1 : sumCoords n (fun i => g (⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right n m)⟩ : Fin (n + m)).castSucc) =
        sumCoords n (fun i => g ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right n (m + 1))⟩) := by
      apply sumCoords_congr; intro i; rfl
    have h2 : sumCoords m (fun j => g (⟨n + j.val, Nat.add_lt_add_left j.isLt n⟩ : Fin (n + m)).castSucc) =
        sumCoords m (fun j => g ⟨n + j.castSucc.val, Nat.add_lt_add_left j.castSucc.isLt n⟩) := by
      apply sumCoords_congr; intro j; rfl
    have h3 : g (Fin.last (n + m)) = g ⟨n + (Fin.last m).val, Nat.add_lt_add_left (Fin.last m).isLt n⟩ := rfl
    rw [h1, h2, h3]
    exact Int.add_assoc _ _ _

def blockDiag2 {n : Nat} (A D : SqMat n) : SqMat (n + n) :=
  fun i j =>
    if hi : i.val < n then
      if hj : j.val < n then A ⟨i.val, hi⟩ ⟨j.val, hj⟩ else 0
    else
      if hj : j.val < n then 0 else D ⟨i.val - n, by omega⟩ ⟨j.val - n, by omega⟩

def blockHadamardGen {n : Nat} (M N : SqMat n) : SqMat (n + n) :=
  fun i j =>
    if hi : i.val < n then
      if hj : j.val < n then M ⟨i.val, hi⟩ ⟨j.val, hj⟩
      else M ⟨i.val, hi⟩ ⟨j.val - n, by omega⟩
    else
      if hj : j.val < n then N ⟨i.val - n, by omega⟩ ⟨j.val, hj⟩
      else -(N ⟨i.val - n, by omega⟩ ⟨j.val - n, by omega⟩)

theorem blockHadamardGen_conj_topLeft {n : Nat} (M N A D : SqMat n) (i j : Fin n) :
    matMul (matMul (blockHadamardGen M N) (blockDiag2 A D))
      (transpose (blockHadamardGen M N)) (loIdx i) (loIdx j) =
      matMul (matMul M (addMat A D)) (transpose M) i j := by
  unfold matMul transpose addMat
  rw [sumCoords_add_split]
  have hleft : sumCoords n (fun k =>
      sumCoords (n + n) (fun l => blockHadamardGen M N (loIdx i) l * blockDiag2 A D l (loIdx k)) *
        blockHadamardGen M N (loIdx j) (loIdx k)) =
      sumCoords n (fun k => sumCoords n (fun l => M i l * A l k) * M j k) := by
    apply sumCoords_congr
    intro k
    rw [sumCoords_add_split]
    have hz : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (hiIdx l) * blockDiag2 A D (hiIdx l) (loIdx k)) = 0 := by
      have hc : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (hiIdx l) * blockDiag2 A D (hiIdx l) (loIdx k)) =
          sumCoords n (fun _ => 0) := by
        apply sumCoords_congr; intro l
        simp [blockDiag2, hiIdx, loIdx, Nat.not_lt_of_ge (Nat.le_add_right n l.val)]
      rw [hc, sumCoords_zero]
    rw [hz, Int.add_zero]
    have ha : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (loIdx l) * blockDiag2 A D (loIdx l) (loIdx k)) =
        sumCoords n (fun l => M i l * A l k) := by
      apply sumCoords_congr; intro l
      simp [blockHadamardGen, blockDiag2, loIdx, i.isLt, l.isLt, k.isLt]
    rw [ha]
    simp [blockHadamardGen, loIdx, j.isLt, k.isLt]
  have hright : sumCoords n (fun k =>
      sumCoords (n + n) (fun l => blockHadamardGen M N (loIdx i) l * blockDiag2 A D l (hiIdx k)) *
        blockHadamardGen M N (loIdx j) (hiIdx k)) =
      sumCoords n (fun k => sumCoords n (fun l => M i l * D l k) * M j k) := by
    apply sumCoords_congr
    intro k
    rw [sumCoords_add_split]
    have hz : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (loIdx l) * blockDiag2 A D (loIdx l) (hiIdx k)) = 0 := by
      have hc : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (loIdx l) * blockDiag2 A D (loIdx l) (hiIdx k)) =
          sumCoords n (fun _ => 0) := by
        apply sumCoords_congr; intro l
        simp [blockDiag2, hiIdx, loIdx, l.isLt, Nat.not_lt_of_ge (Nat.le_add_right n k.val)]
      rw [hc, sumCoords_zero]
    rw [hz, Int.zero_add]
    have hd : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (hiIdx l) * blockDiag2 A D (hiIdx l) (hiIdx k)) =
        sumCoords n (fun l => M i l * D l k) := by
      apply sumCoords_congr; intro l
      simp [blockHadamardGen, blockDiag2, loIdx, hiIdx, i.isLt,
            Nat.not_lt_of_ge (Nat.le_add_right n l.val),
            Nat.not_lt_of_ge (Nat.le_add_right n k.val)]
    rw [hd]
    simp [blockHadamardGen, loIdx, hiIdx, j.isLt, Nat.not_lt_of_ge (Nat.le_add_right n k.val)]
  rw [hleft, hright, ← sumCoords_add]
  apply sumCoords_congr
  intro k
  rw [← Int.add_mul, ← sumCoords_add]
  have hc : sumCoords n (fun l => M i l * A l k + M i l * D l k) =
      sumCoords n (fun l => M i l * (A l k + D l k)) := by
    apply sumCoords_congr; intro l; exact (Int.mul_add (M i l) (A l k) (D l k)).symm
  rw [hc]

theorem blockHadamardGen_conj_topRight {n : Nat} (M N A D : SqMat n) (i j : Fin n) :
    matMul (matMul (blockHadamardGen M N) (blockDiag2 A D))
      (transpose (blockHadamardGen M N)) (loIdx i) (hiIdx j) =
      matMul (matMul M (subMat A D)) (transpose N) i j := by
  unfold matMul transpose subMat
  rw [sumCoords_add_split]
  have hleft : sumCoords n (fun k =>
      sumCoords (n + n) (fun l => blockHadamardGen M N (loIdx i) l * blockDiag2 A D l (loIdx k)) *
        blockHadamardGen M N (hiIdx j) (loIdx k)) =
      sumCoords n (fun k => sumCoords n (fun l => M i l * A l k) * N j k) := by
    apply sumCoords_congr
    intro k
    rw [sumCoords_add_split]
    have hz : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (hiIdx l) * blockDiag2 A D (hiIdx l) (loIdx k)) = 0 := by
      have hc : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (hiIdx l) * blockDiag2 A D (hiIdx l) (loIdx k)) =
          sumCoords n (fun _ => 0) := by
        apply sumCoords_congr; intro l
        simp [blockDiag2, hiIdx, loIdx, Nat.not_lt_of_ge (Nat.le_add_right n l.val)]
      rw [hc, sumCoords_zero]
    rw [hz, Int.add_zero]
    have ha : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (loIdx l) * blockDiag2 A D (loIdx l) (loIdx k)) =
        sumCoords n (fun l => M i l * A l k) := by
      apply sumCoords_congr; intro l
      simp [blockHadamardGen, blockDiag2, loIdx, i.isLt, l.isLt, k.isLt]
    rw [ha]
    simp [blockHadamardGen, loIdx, hiIdx, k.isLt, Nat.not_lt_of_ge (Nat.le_add_right n j.val)]
  have hright : sumCoords n (fun k =>
      sumCoords (n + n) (fun l => blockHadamardGen M N (loIdx i) l * blockDiag2 A D l (hiIdx k)) *
        blockHadamardGen M N (hiIdx j) (hiIdx k)) =
      sumCoords n (fun k => -(sumCoords n (fun l => M i l * D l k) * N j k)) := by
    apply sumCoords_congr
    intro k
    rw [sumCoords_add_split]
    have hz : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (loIdx l) * blockDiag2 A D (loIdx l) (hiIdx k)) = 0 := by
      have hc : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (loIdx l) * blockDiag2 A D (loIdx l) (hiIdx k)) =
          sumCoords n (fun _ => 0) := by
        apply sumCoords_congr; intro l
        simp [blockDiag2, hiIdx, loIdx, l.isLt, Nat.not_lt_of_ge (Nat.le_add_right n k.val)]
      rw [hc, sumCoords_zero]
    rw [hz, Int.zero_add]
    have hd : sumCoords n (fun l => blockHadamardGen M N (loIdx i) (hiIdx l) * blockDiag2 A D (hiIdx l) (hiIdx k)) =
        sumCoords n (fun l => M i l * D l k) := by
      apply sumCoords_congr; intro l
      simp [blockHadamardGen, blockDiag2, loIdx, hiIdx, i.isLt,
            Nat.not_lt_of_ge (Nat.le_add_right n l.val),
            Nat.not_lt_of_ge (Nat.le_add_right n k.val)]
    rw [hd]
    simp [blockHadamardGen, hiIdx,
          Nat.not_lt_of_ge (Nat.le_add_right n j.val),
          Nat.not_lt_of_ge (Nat.le_add_right n k.val), Int.mul_neg]
  rw [hleft, hright, ← sumCoords_add]
  apply sumCoords_congr
  intro k
  have hsub : sumCoords n (fun l => M i l * A l k) * N j k + -(sumCoords n (fun l => M i l * D l k) * N j k) =
      (sumCoords n (fun l => M i l * A l k) - sumCoords n (fun l => M i l * D l k)) * N j k := by
    rw [Int.sub_mul]; omega
  rw [hsub, ← sumCoords_sub]
  have hc : sumCoords n (fun l => M i l * A l k - M i l * D l k) =
      sumCoords n (fun l => M i l * (A l k - D l k)) := by
    apply sumCoords_congr; intro l; exact (Int.mul_sub (M i l) (A l k) (D l k)).symm
  rw [hc]

theorem blockHadamardGen_deadzone_eq {n : Nat} (M N A : SqMat n) (i j : Fin n) :
    matMul (matMul (blockHadamardGen M N) (blockDiag2 A A))
      (transpose (blockHadamardGen M N)) (loIdx i) (hiIdx j) = 0 := by
  rw [blockHadamardGen_conj_topRight]
  unfold matMul subMat transpose
  have hz : sumCoords n (fun k => sumCoords n (fun l => M i l * (A l k - A l k)) * N j k) =
      sumCoords n (fun _ => 0) := by
    apply sumCoords_congr; intro k
    have hi : sumCoords n (fun l => M i l * (A l k - A l k)) = sumCoords n (fun _ => 0) := by
      apply sumCoords_congr; intro l; rw [Int.sub_self, Int.mul_zero]
    rw [hi, sumCoords_zero, Int.zero_mul]
  rw [hz, sumCoords_zero]

theorem blockHadamardGenT_conj_topRight {n : Nat} (M N A D : SqMat n) (i j : Fin n) :
    matMul (matMul (transpose (blockHadamardGen M N)) (blockDiag2 A D))
      (blockHadamardGen M N) (loIdx i) (hiIdx j) =
      matMul (matMul (transpose M) A) M i j - matMul (matMul (transpose N) D) N i j := by
  unfold matMul transpose
  rw [sumCoords_add_split]
  have hleft : sumCoords n (fun k =>
      sumCoords (n + n) (fun l => blockHadamardGen M N l (loIdx i) * blockDiag2 A D l (loIdx k)) *
        blockHadamardGen M N (loIdx k) (hiIdx j)) =
      sumCoords n (fun k => sumCoords n (fun l => M l i * A l k) * M k j) := by
    apply sumCoords_congr; intro k
    rw [sumCoords_add_split]
    have hz : sumCoords n (fun l => blockHadamardGen M N (hiIdx l) (loIdx i) * blockDiag2 A D (hiIdx l) (loIdx k)) = 0 := by
      have hc : sumCoords n (fun l => blockHadamardGen M N (hiIdx l) (loIdx i) * blockDiag2 A D (hiIdx l) (loIdx k)) =
          sumCoords n (fun _ => 0) := by
        apply sumCoords_congr; intro l
        simp [blockDiag2, hiIdx, loIdx, Nat.not_lt_of_ge (Nat.le_add_right n l.val)]
      rw [hc, sumCoords_zero]
    rw [hz, Int.add_zero]
    have ha : sumCoords n (fun l => blockHadamardGen M N (loIdx l) (loIdx i) * blockDiag2 A D (loIdx l) (loIdx k)) =
        sumCoords n (fun l => M l i * A l k) := by
      apply sumCoords_congr; intro l
      simp [blockHadamardGen, blockDiag2, loIdx, l.isLt, i.isLt, k.isLt]
    rw [ha]
    simp [blockHadamardGen, loIdx, hiIdx, k.isLt, Nat.not_lt_of_ge (Nat.le_add_right n j.val)]
  have hright : sumCoords n (fun k =>
      sumCoords (n + n) (fun l => blockHadamardGen M N l (loIdx i) * blockDiag2 A D l (hiIdx k)) *
        blockHadamardGen M N (hiIdx k) (hiIdx j)) =
      -(sumCoords n (fun k => sumCoords n (fun l => N l i * D l k) * N k j)) := by
    have hstep : sumCoords n (fun k =>
        sumCoords (n + n) (fun l => blockHadamardGen M N l (loIdx i) * blockDiag2 A D l (hiIdx k)) *
          blockHadamardGen M N (hiIdx k) (hiIdx j)) =
        sumCoords n (fun k => (-1) * (sumCoords n (fun l => N l i * D l k) * N k j)) := by
      apply sumCoords_congr; intro k
      rw [sumCoords_add_split]
      have hz : sumCoords n (fun l => blockHadamardGen M N (loIdx l) (loIdx i) * blockDiag2 A D (loIdx l) (hiIdx k)) = 0 := by
        have hc : sumCoords n (fun l => blockHadamardGen M N (loIdx l) (loIdx i) * blockDiag2 A D (loIdx l) (hiIdx k)) =
            sumCoords n (fun _ => 0) := by
          apply sumCoords_congr; intro l
          simp [blockDiag2, loIdx, hiIdx, l.isLt, Nat.not_lt_of_ge (Nat.le_add_right n k.val)]
        rw [hc, sumCoords_zero]
      rw [hz, Int.zero_add]
      have hd : sumCoords n (fun l => blockHadamardGen M N (hiIdx l) (loIdx i) * blockDiag2 A D (hiIdx l) (hiIdx k)) =
          sumCoords n (fun l => N l i * D l k) := by
        apply sumCoords_congr; intro l
        simp [blockHadamardGen, blockDiag2, loIdx, hiIdx, i.isLt,
              Nat.not_lt_of_ge (Nat.le_add_right n l.val),
              Nat.not_lt_of_ge (Nat.le_add_right n k.val)]
      rw [hd]
      simp [blockHadamardGen, hiIdx,
            Nat.not_lt_of_ge (Nat.le_add_right n k.val),
            Nat.not_lt_of_ge (Nat.le_add_right n j.val), Int.mul_neg]
    rw [hstep, sumCoords_scale]
    omega
  rw [hleft, hright]
  omega

theorem scalar_diag_universal_zero_offdiag {d : Nat} (s lam : Int) (Q : SqMat d)
    (hQ : IsScaledOrthogRight s Q) (i j : Fin d) (hij : i ≠ j) :
    matMul (matMul Q (scaleMat lam (idMat d))) (transpose Q) i j = 0 := by
  unfold matMul scaleMat idMat transpose
  have h1 : sumCoords d (fun k =>
      sumCoords d (fun l => Q i l * (lam * (if l = k then 1 else 0))) * Q j k) =
      sumCoords d (fun k => lam * (Q i k * Q j k)) := by
    apply sumCoords_congr; intro k
    have hin : sumCoords d (fun l => Q i l * (lam * (if l = k then 1 else 0))) =
        sumCoords d (fun l => if l = k then Q i l * lam else 0) := by
      apply sumCoords_congr; intro l
      by_cases hlk : l = k
      · simp [hlk]
      · simp [hlk]
    rw [hin, sumCoords_ite_eq k (fun l => Q i l * lam)]
    rw [Int.mul_assoc, Int.mul_comm lam (Q j k), ← Int.mul_assoc, Int.mul_comm (Q i k * Q j k) lam]
  rw [h1, sumCoords_scale]
  have hQij := hQ i j
  unfold matMul transpose at hQij
  simp [hij] at hQij
  rw [hQij, Int.mul_zero]

/-! ### Concrete 16x16 Sylvester H_16, Sloane Hall Class-III Had.16.3 & Odd-Swap Witnesses -/

def popcountParity4 (x : Nat) : Nat :=
  (x % 2 + (x / 2) % 2 + (x / 4) % 2 + (x / 8) % 2) % 2

def H16 (i j : Fin 16) : Int :=
  if popcountParity4 (i.val &&& j.val) = 0 then 1 else -1

def had163Mask (i : Fin 16) : Nat :=
  match i.val with
  | 0  => 0x0000
  | 1  => 0xAAAA
  | 2  => 0xCCCC
  | 3  => 0x6666
  | 4  => 0xF0F0
  | 5  => 0x5A5A
  | 6  => 0x3C3C
  | 7  => 0x9696
  | 8  => 0xFF00
  | 9  => 0x17E8
  | 10 => 0x8B74
  | 11 => 0x639C
  | 12 => 0x2DD2
  | 13 => 0xC53A
  | 14 => 0x59A6
  | _  => 0xB14E

def Had163 (i j : Fin 16) : Int :=
  if ((had163Mask i) >>> j.val) % 2 = 1 then -1 else 1

def Had163T : SqMat 16 := transpose Had163

def Had163_M8 (i j : Fin 8) : Int :=
  Had163 ⟨i.val, Nat.lt_trans i.isLt (by decide)⟩ ⟨j.val, Nat.lt_trans j.isLt (by decide)⟩

def Had163_N8 (i j : Fin 8) : Int :=
  Had163 ⟨8 + i.val, by omega⟩ ⟨j.val, Nat.lt_trans j.isLt (by decide)⟩

def oddSwap09 (k : Fin 16) : Fin 16 :=
  if k.val = 0 then ⟨9, by decide⟩
  else if k.val = 9 then ⟨0, by decide⟩
  else k

def H16_oddSwap09 (i j : Fin 16) : Int := H16 i (oddSwap09 j)

def H16_cyclicShift1 (i j : Fin 16) : Int :=
  H16 i ⟨(j.val + 1) % 16, Nat.mod_lt _ (by decide)⟩

def diagVec16 (d : Fin 16 -> Int) : SqMat 16 :=
  fun i j => if i = j then d i else 0

def witnessA8 (i : Fin 8) : Int :=
  match i.val with
  | 0 => 1 | 1 => 2 | 2 => 3 | 3 => 5
  | 4 => 7 | 5 => 11 | 6 => 13 | _ => 17

def witnessDiagAA : Fin 16 -> Int :=
  fun i => witnessA8 ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩

def witnessPeriod4 : Fin 16 -> Int :=
  fun i => match i.val % 4 with
    | 0 => 1 | 1 => 2 | 2 => 3 | _ => 5

def offDiag8L1 (M : SqMat 16) : Int :=
  sumCoords 8 (fun i => sumCoords 8 (fun j =>
    Int.ofNat (Int.natAbs (M ⟨i.val, by omega⟩ ⟨8 + j.val, by omega⟩))))

def conjDiag16 (Q : SqMat 16) (d : Fin 16 -> Int) : SqMat 16 :=
  fun i j => sumCoords 16 (fun k => Q i k * d k * Q j k)

theorem H16_orthog_right : IsScaledOrthogRight 16 H16 := by decide
theorem H16_orthog_left : IsScaledOrthogLeft 16 H16 := by decide
theorem H16_symm : IsSymm H16 := by decide
theorem H16_row0_all_one : ∀ j : Fin 16, H16 ⟨0, by decide⟩ j = 1 := by decide
theorem H16_ac_rows_zero_sum : ∀ i : Fin 16, i.val ≠ 0 -> sumCoords 16 (fun j => H16 i j) = 0 := by decide

def sylvesterDouble {n : Nat} (M : SqMat n) : SqMat (n + n) :=
  blockHadamardGen M M

theorem sylvesterDouble_symm {n : Nat} (M : SqMat n) (hM : IsSymm M) :
    IsSymm (sylvesterDouble M) := by
  intro i j
  unfold sylvesterDouble blockHadamardGen
  by_cases hi : i.val < n <;> by_cases hj : j.val < n
  · simp [hi, hj]; exact hM _ _
  · simp [hi, hj]; exact hM _ _
  · simp [hi, hj]; exact hM _ _
  · simp [hi, hj]; exact hM _ _

theorem sylvesterDouble_orthog_right {n : Nat} (s : Int) (M : SqMat n)
    (hM : IsScaledOrthogRight s M) :
    IsScaledOrthogRight (2 * s) (sylvesterDouble M) := by
  intro i j
  unfold sylvesterDouble matMul transpose
  rw [sumCoords_add_split]
  by_cases hi : i.val < n <;> by_cases hj : j.val < n
  · have hlo : sumCoords n (fun k => blockHadamardGen M M i (loIdx k) * blockHadamardGen M M j (loIdx k)) =
        matMul M (transpose M) ⟨i.val, hi⟩ ⟨j.val, hj⟩ := by
      unfold matMul transpose; apply sumCoords_congr; intro k
      simp [blockHadamardGen, loIdx, hi, hj, k.isLt]
    have hhi : sumCoords n (fun k => blockHadamardGen M M i (hiIdx k) * blockHadamardGen M M j (hiIdx k)) =
        matMul M (transpose M) ⟨i.val, hi⟩ ⟨j.val, hj⟩ := by
      unfold matMul transpose; apply sumCoords_congr; intro k
      simp [blockHadamardGen, hiIdx, hi, hj, Nat.not_lt_of_ge (Nat.le_add_right n k.val)]
    rw [hlo, hhi, hM ⟨i.val, hi⟩ ⟨j.val, hj⟩]
    by_cases hij : i = j
    · subst hij; simp; omega
    · have hne : (⟨i.val, hi⟩ : Fin n) ≠ ⟨j.val, hj⟩ := by
        intro h; apply hij
        have hv : (⟨i.val, hi⟩ : Fin n).val = (⟨j.val, hj⟩ : Fin n).val := congrArg Fin.val h
        exact Fin.ext hv
      simp [hij, hne]
  · have hlo : sumCoords n (fun k => blockHadamardGen M M i (loIdx k) * blockHadamardGen M M j (loIdx k)) =
        matMul M (transpose M) ⟨i.val, hi⟩ ⟨j.val - n, by omega⟩ := by
      unfold matMul transpose; apply sumCoords_congr; intro k
      simp [blockHadamardGen, loIdx, hi, hj, k.isLt]
    have hhi : sumCoords n (fun k => blockHadamardGen M M i (hiIdx k) * blockHadamardGen M M j (hiIdx k)) =
        -(matMul M (transpose M) ⟨i.val, hi⟩ ⟨j.val - n, by omega⟩) := by
      unfold matMul transpose
      have hc : sumCoords n (fun k => blockHadamardGen M M i (hiIdx k) * blockHadamardGen M M j (hiIdx k)) =
          sumCoords n (fun k => (-1) * (M ⟨i.val, hi⟩ k * M ⟨j.val - n, by omega⟩ k)) := by
        apply sumCoords_congr; intro k
        simp [blockHadamardGen, hiIdx, hi, hj, Nat.not_lt_of_ge (Nat.le_add_right n k.val), Int.mul_neg]
      rw [hc, sumCoords_scale]
      have hneg1 : ∀ a : Int, (-1) * a = -a := fun a => by omega
      exact hneg1 _
    have hne : i ≠ j := by intro h; subst h; exact hj hi
    rw [hlo, hhi]; simp [hne]; omega
  · have hlo : sumCoords n (fun k => blockHadamardGen M M i (loIdx k) * blockHadamardGen M M j (loIdx k)) =
        matMul M (transpose M) ⟨i.val - n, by omega⟩ ⟨j.val, hj⟩ := by
      unfold matMul transpose; apply sumCoords_congr; intro k
      simp [blockHadamardGen, loIdx, hi, hj, k.isLt]
    have hhi : sumCoords n (fun k => blockHadamardGen M M i (hiIdx k) * blockHadamardGen M M j (hiIdx k)) =
        -(matMul M (transpose M) ⟨i.val - n, by omega⟩ ⟨j.val, hj⟩) := by
      unfold matMul transpose
      have hc : sumCoords n (fun k => blockHadamardGen M M i (hiIdx k) * blockHadamardGen M M j (hiIdx k)) =
          sumCoords n (fun k => (-1) * (M ⟨i.val - n, by omega⟩ k * M ⟨j.val, hj⟩ k)) := by
        apply sumCoords_congr; intro k
        simp [blockHadamardGen, hiIdx, hi, hj, Nat.not_lt_of_ge (Nat.le_add_right n k.val), Int.neg_mul]
      rw [hc, sumCoords_scale]
      have hneg1 : ∀ a : Int, (-1) * a = -a := fun a => by omega
      exact hneg1 _
    have hne : i ≠ j := by intro h; subst h; exact hi hj
    rw [hlo, hhi]; simp [hne]; omega
  · have hlo : sumCoords n (fun k => blockHadamardGen M M i (loIdx k) * blockHadamardGen M M j (loIdx k)) =
        matMul M (transpose M) ⟨i.val - n, by omega⟩ ⟨j.val - n, by omega⟩ := by
      unfold matMul transpose; apply sumCoords_congr; intro k
      simp [blockHadamardGen, loIdx, hi, hj, k.isLt]
    have hhi : sumCoords n (fun k => blockHadamardGen M M i (hiIdx k) * blockHadamardGen M M j (hiIdx k)) =
        matMul M (transpose M) ⟨i.val - n, by omega⟩ ⟨j.val - n, by omega⟩ := by
      unfold matMul transpose; apply sumCoords_congr; intro k
      simp [blockHadamardGen, hiIdx, hi, hj, Nat.not_lt_of_ge (Nat.le_add_right n k.val), Int.neg_mul_neg]
    rw [hlo, hhi, hM ⟨i.val - n, by omega⟩ ⟨j.val - n, by omega⟩]
    by_cases hij : i = j
    · subst hij; simp; omega
    · have hne : (⟨i.val - n, by omega⟩ : Fin n) ≠ ⟨j.val - n, by omega⟩ := by
        intro h; apply hij
        have hv : i.val - n = j.val - n := congrArg Fin.val h
        exact Fin.ext (by omega)
      simp [hij, hne]

theorem sylvesterDouble_orthog_left {n : Nat} (s : Int) (M : SqMat n)
    (hSym : IsSymm M) (hM : IsScaledOrthogRight s M) :
    IsScaledOrthogLeft (2 * s) (sylvesterDouble M) := by
  intro i j
  have hS := sylvesterDouble_symm M hSym
  have hR := sylvesterDouble_orthog_right s M hM i j
  unfold matMul transpose at hR ⊢
  have hc : sumCoords (n + n) (fun k => sylvesterDouble M k i * sylvesterDouble M k j) =
      sumCoords (n + n) (fun k => sylvesterDouble M i k * sylvesterDouble M j k) := by
    apply sumCoords_congr; intro k
    rw [hS k i, hS k j]
  rw [hc]
  exact hR

theorem sylvesterDouble_row0_all_one {n : Nat} (hn : 0 < n) (M : SqMat n)
    (hrow0 : ∀ j : Fin n, M ⟨0, hn⟩ j = 1) :
    ∀ j : Fin (n + n), sylvesterDouble M ⟨0, by omega⟩ j = 1 := by
  intro j
  unfold sylvesterDouble blockHadamardGen
  by_cases hj : j.val < n
  · simp [hn, hj, hrow0]
  · simp [hn, hj, hrow0]

theorem sylvesterDouble_ac_rows_zero_sum {n : Nat} (M : SqMat n)
    (hac : ∀ i : Fin n, i.val ≠ 0 -> sumCoords n (fun j => M i j) = 0) :
    ∀ i : Fin (n + n), i.val ≠ 0 -> sumCoords (n + n) (fun j => sylvesterDouble M i j) = 0 := by
  intro i hi0
  unfold sylvesterDouble
  rw [sumCoords_add_split]
  by_cases hi : i.val < n
  · have hlo : sumCoords n (fun j => blockHadamardGen M M i (loIdx j)) =
        sumCoords n (fun j => M ⟨i.val, hi⟩ j) := by
      apply sumCoords_congr; intro j; simp [blockHadamardGen, loIdx, hi, j.isLt]
    have hhi : sumCoords n (fun j => blockHadamardGen M M i (hiIdx j)) =
        sumCoords n (fun j => M ⟨i.val, hi⟩ j) := by
      apply sumCoords_congr; intro j; simp [blockHadamardGen, hiIdx, hi, Nat.not_lt_of_ge (Nat.le_add_right n j.val)]
    rw [hlo, hhi, hac ⟨i.val, hi⟩ hi0]
    rfl
  · have hlo : sumCoords n (fun j => blockHadamardGen M M i (loIdx j)) =
        sumCoords n (fun j => M ⟨i.val - n, by omega⟩ j) := by
      apply sumCoords_congr; intro j; simp [blockHadamardGen, loIdx, hi, j.isLt]
    have hhi : sumCoords n (fun j => blockHadamardGen M M i (hiIdx j)) =
        -(sumCoords n (fun j => M ⟨i.val - n, by omega⟩ j)) := by
      have hc : sumCoords n (fun j => blockHadamardGen M M i (hiIdx j)) =
          sumCoords n (fun j => (-1) * M ⟨i.val - n, by omega⟩ j) := by
        apply sumCoords_congr; intro j
        simp [blockHadamardGen, hiIdx, hi, Nat.not_lt_of_ge (Nat.le_add_right n j.val)]
      rw [hc, sumCoords_scale]
      have hneg1 : ∀ a : Int, (-1) * a = -a := fun a => by omega
      exact hneg1 _
    rw [hlo, hhi]
    exact Int.add_right_neg (sumCoords n (fun j => M ⟨i.val - n, by omega⟩ j))

def H32 : SqMat 32 := sylvesterDouble H16
def H64 : SqMat 64 := sylvesterDouble H32
def H128 : SqMat 128 := sylvesterDouble H64
def H256 : SqMat 256 := sylvesterDouble H128

theorem H64_orthog_right : IsScaledOrthogRight 64 H64 :=
  sylvesterDouble_orthog_right 32 H32 (sylvesterDouble_orthog_right 16 H16 H16_orthog_right)

theorem H64_orthog_left : IsScaledOrthogLeft 64 H64 :=
  sylvesterDouble_orthog_left 32 H32 (sylvesterDouble_symm H16 H16_symm)
    (sylvesterDouble_orthog_right 16 H16 H16_orthog_right)

theorem H64_symm : IsSymm H64 :=
  sylvesterDouble_symm H32 (sylvesterDouble_symm H16 H16_symm)

theorem H64_row0_all_one : ∀ j : Fin 64, H64 ⟨0, by decide⟩ j = 1 :=
  sylvesterDouble_row0_all_one (by decide) H32
    (sylvesterDouble_row0_all_one (by decide) H16 H16_row0_all_one)

theorem H64_ac_rows_zero_sum : ∀ i : Fin 64, i.val ≠ 0 -> sumCoords 64 (fun j => H64 i j) = 0 :=
  sylvesterDouble_ac_rows_zero_sum H32
    (sylvesterDouble_ac_rows_zero_sum H16 H16_ac_rows_zero_sum)

theorem H256_orthog_right : IsScaledOrthogRight 256 H256 :=
  sylvesterDouble_orthog_right 128 H128 (sylvesterDouble_orthog_right 64 H64 H64_orthog_right)

theorem H256_orthog_left : IsScaledOrthogLeft 256 H256 :=
  sylvesterDouble_orthog_left 128 H128 (sylvesterDouble_symm H64 H64_symm)
    (sylvesterDouble_orthog_right 64 H64 H64_orthog_right)

theorem H256_row0_all_one : ∀ j : Fin 256, H256 ⟨0, by decide⟩ j = 1 :=
  sylvesterDouble_row0_all_one (by decide) H128
    (sylvesterDouble_row0_all_one (by decide) H64 H64_row0_all_one)

theorem H256_ac_rows_zero_sum : ∀ i : Fin 256, i.val ≠ 0 -> sumCoords 256 (fun j => H256 i j) = 0 :=
  sylvesterDouble_ac_rows_zero_sum H128
    (sylvesterDouble_ac_rows_zero_sum H64 H64_ac_rows_zero_sum)

theorem Had163_orthog_right : IsScaledOrthogRight 16 Had163 := by decide
theorem Had163_orthog_left : IsScaledOrthogLeft 16 Had163 := by decide
theorem Had163T_orthog_right : IsScaledOrthogRight 16 Had163T := by decide
theorem Had163T_orthog_left : IsScaledOrthogLeft 16 Had163T := by decide
theorem H16_oddSwap09_orthog_left : IsScaledOrthogLeft 16 H16_oddSwap09 := by decide
theorem Had163_not_symmetric : ∃ i j : Fin 16, Had163 i j ≠ Had163 j i := by decide

theorem Had163_row0_all_one : ∀ j : Fin 16, Had163 ⟨0, by decide⟩ j = 1 := by decide
theorem Had163_ac_rows_zero_sum : ∀ i : Fin 16, i.val ≠ 0 -> sumCoords 16 (fun j => Had163 i j) = 0 := by decide
theorem Had163T_row0_all_one : ∀ j : Fin 16, Had163T ⟨0, by decide⟩ j = 1 := by decide
theorem Had163T_ac_rows_zero_sum : ∀ i : Fin 16, i.val ≠ 0 -> sumCoords 16 (fun j => Had163T i j) = 0 := by decide
theorem H16_oddSwap09_row0_all_one : ∀ j : Fin 16, H16_oddSwap09 ⟨0, by decide⟩ j = 1 := by decide
theorem H16_oddSwap09_ac_rows_zero_sum :
    ∀ i : Fin 16, i.val ≠ 0 -> sumCoords 16 (fun j => H16_oddSwap09 i j) = 0 := by decide

theorem Had163_is_blockGen :
    ∀ i j : Fin 16, Had163 i j = blockHadamardGen Had163_M8 Had163_N8 i j := by decide

theorem H16_diagAA_offdiag_l1_zero : offDiag8L1 (conjDiag16 H16 witnessDiagAA) = 0 := by decide
theorem Had163_row_diagAA_offdiag_l1_zero : offDiag8L1 (conjDiag16 Had163 witnessDiagAA) = 0 := by decide
theorem Had163T_diagAA_offdiag_l1_eq_864 : offDiag8L1 (conjDiag16 Had163T witnessDiagAA) = 864 := by decide
theorem H16_period4_offdiag_l1_zero : offDiag8L1 (conjDiag16 H16 witnessPeriod4) = 0 := by decide
theorem Had163T_period4_offdiag_l1_eq_192 : offDiag8L1 (conjDiag16 Had163T witnessPeriod4) = 192 := by decide
theorem H16_cyclicShift1_diagAA_offdiag_l1_zero :
    offDiag8L1 (conjDiag16 H16_cyclicShift1 witnessDiagAA) = 0 := by decide
theorem H16_oddSwap09_diagAA_offdiag_l1_pos :
    0 < offDiag8L1 (conjDiag16 H16_oddSwap09 witnessDiagAA) := by decide

def Had163_perturbed (i j : Fin 16) : Int :=
  if i.val = 0 ∧ j.val = 0 then -Had163 i j else Had163 i j

theorem perturbed_Had163_not_orthog : ¬ IsScaledOrthogRight 16 Had163_perturbed := by decide

/-! ## Section 5: PC-WSC+DRQ (H_a = H + a I) Orthogonal Coupling & Centered-Hessian Dominance -/

theorem orthog_ridge_commute {d : Nat} (s a : Int) (Q H : SqMat d)
    (hQ : IsScaledOrthogLeft s Q) (i j : Fin d) :
    matMul (matMul (transpose Q) (ridgeMat H a)) Q i j =
      ridgeMat (matMul (matMul (transpose Q) H) Q) (a * s) i j := by
  unfold ridgeMat addMat scaleMat idMat matMul transpose
  have h1 : sumCoords d (fun k =>
      sumCoords d (fun l => Q l i * (H l k + a * (if l = k then 1 else 0))) * Q k j) =
      sumCoords d (fun k =>
        sumCoords d (fun l => Q l i * H l k) * Q k j + a * (Q k i * Q k j)) := by
    apply sumCoords_congr; intro k
    have hin : sumCoords d (fun l => Q l i * (H l k + a * (if l = k then 1 else 0))) =
        sumCoords d (fun l => Q l i * H l k) + a * Q k i := by
      have ha : sumCoords d (fun l => Q l i * (H l k + a * (if l = k then 1 else 0))) =
          sumCoords d (fun l => Q l i * H l k + (if l = k then a * Q l i else 0)) := by
        apply sumCoords_congr; intro l
        rw [Int.mul_add]
        by_cases hlk : l = k
        · simp [hlk, Int.mul_comm]
        · simp [hlk]
      rw [ha, sumCoords_add, sumCoords_ite_eq k (fun l => a * Q l i)]
    rw [hin, Int.add_mul, Int.mul_assoc]
  rw [h1, sumCoords_add, sumCoords_scale]
  have hQij := hQ i j
  unfold matMul transpose at hQij
  rw [hQij]
  by_cases hij : i = j
  · simp [hij]
  · simp [hij]

theorem orthog_trace_invariance {d : Nat} (s : Int) (Q H : SqMat d)
    (hQ : IsScaledOrthogRight s Q) :
    trace (matMul (matMul (transpose Q) H) Q) = s * trace H := by
  unfold trace matMul transpose
  have h1 : sumCoords d (fun i => sumCoords d (fun k => sumCoords d (fun l => Q l i * H l k) * Q k i)) =
      sumCoords d (fun i => sumCoords d (fun k => sumCoords d (fun l => H l k * (Q l i * Q k i)))) := by
    apply sumCoords_congr; intro i
    apply sumCoords_congr; intro k
    rw [← sumCoords_scale_right]
    apply sumCoords_congr; intro l
    have hm : Q l i * H l k * Q k i = H l k * (Q l i * Q k i) := by
      rw [Int.mul_comm (Q l i) (H l k), Int.mul_assoc]
    exact hm
  rw [h1, sumCoords_comm]
  have h2 : sumCoords d (fun k => sumCoords d (fun i => sumCoords d (fun l => H l k * (Q l i * Q k i)))) =
      sumCoords d (fun k => sumCoords d (fun l => H l k * matMul Q (transpose Q) l k)) := by
    apply sumCoords_congr; intro k
    rw [sumCoords_comm]
    apply sumCoords_congr; intro l
    unfold matMul transpose
    rw [← sumCoords_scale]
  rw [h2]
  have h3 : sumCoords d (fun k => sumCoords d (fun l => H l k * matMul Q (transpose Q) l k)) =
      sumCoords d (fun k => s * H k k) := by
    apply sumCoords_congr; intro k
    have hin : sumCoords d (fun l => H l k * matMul Q (transpose Q) l k) =
        sumCoords d (fun l => if l = k then s * H l k else 0) := by
      apply sumCoords_congr; intro l
      rw [hQ l k]
      by_cases hlk : l = k
      · simp [hlk, Int.mul_comm]
      · simp [hlk]
    rw [hin, sumCoords_ite_eq k (fun l => s * H l k)]
  rw [h3, sumCoords_scale]

theorem orthog_Ha_trace_invariance {d : Nat} (s a : Int) (Q H : SqMat d)
    (hQ : IsScaledOrthogRight s Q) :
    trace (matMul (matMul (transpose Q) (ridgeMat H a)) Q) = s * (trace H + (d : Int) * a) := by
  rw [orthog_trace_invariance s Q (ridgeMat H a) hQ]
  unfold trace ridgeMat addMat scaleMat idMat
  rw [sumCoords_add]
  have hid : sumCoords d (fun i : Fin d => a * (if i = i then 1 else 0)) = (d : Int) * a := by
    have hc : sumCoords d (fun i : Fin d => a * (if i = i then 1 else 0)) = sumCoords d (fun _ => a) := by
      apply sumCoords_congr; intro i; simp
    rw [hc, sumCoords_const]
  rw [hid]

theorem orthog_quadForm_invariance {d : Nat} (s : Int) (Q H : SqMat d)
    (hQ : IsScaledOrthogLeft s Q) (e : Vec d) :
    quadForm (matMul (matMul Q H) (transpose Q)) (matVec Q e) = (s * s) * quadForm H e := by
  unfold quadForm
  have hmv : ∀ i : Fin d,
      matVec (matMul (matMul Q H) (transpose Q)) (matVec Q e) i =
        s * matVec Q (matVec H e) i := by
    intro i
    unfold matVec matMul transpose
    have ha : sumCoords d (fun j =>
        sumCoords d (fun k => sumCoords d (fun l => Q i l * H l k) * Q j k) *
          sumCoords d (fun m => Q j m * e m)) =
        sumCoords d (fun j => sumCoords d (fun k => sumCoords d (fun m =>
          (sumCoords d (fun l => Q i l * H l k) * e m) * (Q j k * Q j m)))) := by
      apply sumCoords_congr; intro j
      rw [← sumCoords_scale_right]
      apply sumCoords_congr; intro k
      rw [← sumCoords_scale]
      apply sumCoords_congr; intro m
      rw [Int.mul_assoc, Int.mul_assoc, ← Int.mul_assoc (Q j k) (Q j m) (e m),
          Int.mul_comm (Q j k * Q j m) (e m), ← Int.mul_assoc]
    rw [ha, sumCoords_comm]
    have hb : sumCoords d (fun k => sumCoords d (fun j => sumCoords d (fun m =>
        (sumCoords d (fun l => Q i l * H l k) * e m) * (Q j k * Q j m)))) =
        sumCoords d (fun k => sumCoords d (fun m =>
          (sumCoords d (fun l => Q i l * H l k) * e m) * matMul (transpose Q) Q k m)) := by
      apply sumCoords_congr; intro k
      rw [sumCoords_comm]
      apply sumCoords_congr; intro m
      unfold matMul transpose
      rw [← sumCoords_scale]
    rw [hb]
    have hc : sumCoords d (fun k => sumCoords d (fun m =>
        (sumCoords d (fun l => Q i l * H l k) * e m) * matMul (transpose Q) Q k m)) =
        sumCoords d (fun k => s * (sumCoords d (fun l => Q i l * H l k) * e k)) := by
      apply sumCoords_congr; intro k
      have hin : sumCoords d (fun m =>
          (sumCoords d (fun l => Q i l * H l k) * e m) * matMul (transpose Q) Q k m) =
          sumCoords d (fun m => if k = m then s * (sumCoords d (fun l => Q i l * H l k) * e m) else 0) := by
        apply sumCoords_congr; intro m
        rw [hQ k m]
        by_cases hkm : k = m
        · simp [hkm, Int.mul_comm]
        · simp [hkm]
      rw [hin, sumCoords_ite_eq_right k (fun m => s * (sumCoords d (fun l => Q i l * H l k) * e m))]
    rw [hc, sumCoords_scale]
    have hd : sumCoords d (fun k => sumCoords d (fun l => Q i l * H l k) * e k) =
        sumCoords d (fun l => Q i l * sumCoords d (fun k => H l k * e k)) := by
      have h1 : sumCoords d (fun k => sumCoords d (fun l => Q i l * H l k) * e k) =
          sumCoords d (fun k => sumCoords d (fun l => Q i l * (H l k * e k))) := by
        apply sumCoords_congr; intro k
        rw [← sumCoords_scale_right]
        apply sumCoords_congr; intro l
        exact Int.mul_assoc (Q i l) (H l k) (e k)
      rw [h1, sumCoords_comm]
      apply sumCoords_congr; intro l
      rw [← sumCoords_scale]
    rw [hd]
  have hd_eq : dot (matVec Q e) (matVec (matMul (matMul Q H) (transpose Q)) (matVec Q e)) =
      dot (matVec Q e) (fun i => s * matVec Q (matVec H e) i) := by
    unfold dot
    apply sumCoords_congr; intro i
    rw [hmv i]
  rw [hd_eq, dot_scale_right, orthog_inner_product s Q hQ e (matVec H e), ← Int.mul_assoc]

def sampleMeanSum {N d : Nat} (X : Fin N -> Vec d) : Vec d :=
  fun j => sumCoords N (fun t => X t j)

def centeredSamples {N d : Nat} (X : Fin N -> Vec d) : Fin N -> Vec d :=
  fun t j => (N : Int) * X t j - sampleMeanSum X j

theorem centered_gram_rank1_identity {N d : Nat} (X : Fin N -> Vec d) (e : Vec d) :
    (N : Int) * ((N : Int) * sumCoords N (fun t => dot e (X t) * dot e (X t))) =
      sumCoords N (fun t => dot e (centeredSamples X t) * dot e (centeredSamples X t)) +
        (N : Int) * (dot e (sampleMeanSum X) * dot e (sampleMeanSum X)) := by
  let y : Vec N := fun t => dot e (X t)
  have hsum_y : sumCoords N y = dot e (sampleMeanSum X) := by
    unfold y dot sampleMeanSum
    rw [sumCoords_comm]
    apply sumCoords_congr; intro j
    rw [← sumCoords_scale]
  have hcent_y : ∀ t : Fin N, dot e (centeredSamples X t) = centeredVec N y t := by
    intro t
    unfold centeredVec
    rw [hsum_y]
    unfold y dot centeredSamples sampleMeanSum
    have hc : sumCoords d (fun j => e j * ((N : Int) * X t j - sumCoords N (fun s => X s j))) =
        sumCoords d (fun j => (N : Int) * (e j * X t j) - e j * sumCoords N (fun s => X s j)) := by
      apply sumCoords_congr; intro j
      rw [Int.mul_sub]
      have hm : e j * ((N : Int) * X t j) = (N : Int) * (e j * X t j) := by
        rw [← Int.mul_assoc, Int.mul_comm (e j) (N : Int), Int.mul_assoc]
      rw [hm]
    rw [hc, sumCoords_sub, sumCoords_scale]
  have hpyth := pythagorean_dc_ac_split N y
  unfold normSq dot at hpyth
  rw [hsum_y] at hpyth
  have hrew : sumCoords N (fun t => dot e (centeredSamples X t) * dot e (centeredSamples X t)) =
      sumCoords N (fun t => centeredVec N y t * centeredVec N y t) := by
    apply sumCoords_congr; intro t
    rw [hcent_y t]
  rw [hrew]
  have hlhs : sumCoords N (fun t => dot e (X t) * dot e (X t)) = sumCoords N (fun t => y t * y t) := rfl
  rw [hlhs]
  exact hpyth.trans (Int.add_comm _ _)

theorem centered_gram_quadForm_le {N d : Nat} (X : Fin N -> Vec d) (e : Vec d) :
    sumCoords N (fun t => dot e (centeredSamples X t) * dot e (centeredSamples X t)) ≤
      (N : Int) * ((N : Int) * sumCoords N (fun t => dot e (X t) * dot e (X t))) := by
  have hid := centered_gram_rank1_identity X e
  have hnn : 0 ≤ (N : Int) * (dot e (sampleMeanSum X) * dot e (sampleMeanSum X)) :=
    Int.mul_nonneg (Int.natCast_nonneg N) (int_sq_nonneg (dot e (sampleMeanSum X)))
  omega

theorem centered_gram_quadForm_strict_drop {N d : Nat} (X : Fin N -> Vec d) (e : Vec d)
    (hN : 1 ≤ N) (hmean : dot e (sampleMeanSum X) ≠ 0) :
    sumCoords N (fun t => dot e (centeredSamples X t) * dot e (centeredSamples X t)) <
      (N : Int) * ((N : Int) * sumCoords N (fun t => dot e (X t) * dot e (X t))) := by
  have hid := centered_gram_rank1_identity X e
  have hsq : 0 < dot e (sampleMeanSum X) * dot e (sampleMeanSum X) := by
    by_cases hp : 0 < dot e (sampleMeanSum X)
    · exact Int.mul_pos hp hp
    · have hn : 0 < -dot e (sampleMeanSum X) := by omega
      have hpos := Int.mul_pos hn hn
      rw [Int.neg_mul_neg] at hpos
      exact hpos
  have hpos : 0 < (N : Int) * (dot e (sampleMeanSum X) * dot e (sampleMeanSum X)) :=
    Int.mul_pos (by omega) hsq
  omega

theorem centered_gram_trace_drop {N d : Nat} (X : Fin N -> Vec d) :
    (N : Int) * ((N : Int) * sumCoords N (fun t => normSq (X t))) =
      sumCoords N (fun t => normSq (centeredSamples X t)) +
        (N : Int) * normSq (sampleMeanSum X) := by
  unfold normSq dot
  have hcomm1 : sumCoords N (fun t => sumCoords d (fun j => X t j * X t j)) =
      sumCoords d (fun j => sumCoords N (fun t => X t j * X t j)) := sumCoords_comm _
  have hcomm2 : sumCoords N (fun t => sumCoords d (fun j => centeredSamples X t j * centeredSamples X t j)) =
      sumCoords d (fun j => sumCoords N (fun t => centeredSamples X t j * centeredSamples X t j)) := sumCoords_comm _
  rw [hcomm1, hcomm2]
  have h1 : (N : Int) * ((N : Int) * sumCoords d (fun j => sumCoords N (fun t => X t j * X t j))) =
      sumCoords d (fun j => (N : Int) * ((N : Int) * sumCoords N (fun t => X t j * X t j))) := by
    rw [← sumCoords_scale, ← sumCoords_scale]
  rw [h1, ← sumCoords_scale, ← sumCoords_add]
  apply sumCoords_congr; intro j
  have hpyth := pythagorean_dc_ac_split N (fun t => X t j)
  unfold normSq dot centeredVec at hpyth
  unfold centeredSamples sampleMeanSum
  exact hpyth.trans (Int.add_comm _ _)

theorem drq_coord_step_exact {d : Nat} (H : SqMat d) (hSym : IsSymm H)
    (e : Vec d) (j : Fin d) (delta : Int) :
    quadForm H (fun i => e i + delta * basisVec j i) =
      quadForm H e + 2 * delta * matVec H e j + (delta * delta) * H j j := by
  unfold quadForm
  have hmv : ∀ i : Fin d, matVec H (fun k => e k + delta * basisVec j k) i =
      matVec H e i + delta * H i j := by
    intro i
    unfold matVec basisVec
    have hc : sumCoords d (fun k => H i k * (e k + delta * (if k = j then 1 else 0))) =
        sumCoords d (fun k => H i k * e k + (if k = j then delta * H i k else 0)) := by
      apply sumCoords_congr; intro k
      rw [Int.mul_add]
      by_cases hkj : k = j
      · simp [hkj, Int.mul_comm]
      · simp [hkj]
    rw [hc, sumCoords_add, sumCoords_ite_eq j (fun k => delta * H i k)]
  have hstep1 : dot (fun i => e i + delta * basisVec j i) (matVec H (fun k => e k + delta * basisVec j k)) =
      dot (fun i => e i + delta * basisVec j i) (fun i => matVec H e i + delta * H i j) := by
    unfold dot
    apply sumCoords_congr; intro i; rw [hmv i]
  rw [hstep1, dot_add_left, dot_add_right, dot_add_right]
  have ht1 : dot e (fun i => delta * H i j) = delta * matVec H e j := by
    rw [dot_scale_right]
    have hc : dot e (fun i => H i j) = matVec H e j := by
      unfold dot matVec
      apply sumCoords_congr; intro i
      dsimp only
      rw [hSym i j, Int.mul_comm]
    rw [hc]
  have ht2 : dot (fun i => delta * basisVec j i) (matVec H e) = delta * matVec H e j := by
    rw [dot_scale_left]
    unfold dot basisVec
    have hc : sumCoords d (fun i => (if i = j then 1 else 0) * matVec H e i) =
        sumCoords d (fun i => if i = j then matVec H e i else 0) := by
      apply sumCoords_congr; intro i
      by_cases hij : i = j
      · simp [hij]
      · simp [hij]
    rw [hc, sumCoords_ite_eq j (matVec H e)]
  have ht3 : dot (fun i => delta * basisVec j i) (fun i => delta * H i j) = (delta * delta) * H j j := by
    rw [dot_scale_left, dot_scale_right, ← Int.mul_assoc]
    unfold dot basisVec
    have hc : sumCoords d (fun i => (if i = j then 1 else 0) * H i j) =
        sumCoords d (fun i => if i = j then H i j else 0) := by
      apply sumCoords_congr; intro i
      by_cases hij : i = j
      · simp [hij]
      · simp [hij]
    rw [hc, sumCoords_ite_eq j (fun i => H i j)]
  rw [ht1, ht2, ht3]
  have h2d : 2 * delta * matVec H e j = delta * matVec H e j + delta * matVec H e j := by
    have h2 : (2 : Int) * delta = delta + delta := by omega
    rw [h2, Int.add_mul]
  omega

theorem drq_coord_step_monotone {d : Nat} (H : SqMat d) (hSym : IsSymm H)
    (e : Vec d) (j : Fin d) (delta : Int)
    (himp : 2 * delta * matVec H e j + (delta * delta) * H j j < 0) :
    quadForm H (fun i => e i + delta * basisVec j i) < quadForm H e := by
  rw [drq_coord_step_exact H hSym e j delta]
  omega

end HadamardDCSeparation
