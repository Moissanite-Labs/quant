/-
SPDX-License-Identifier: Apache-2.0
Pure-Init Lean 4.36.0 Formal Certificate: MoE Prune-vs-Feistel Crossover (rho*) & Had.16.3.
-/
import Init

namespace ChantlessFeistelCert

abbrev Vec (d : Nat) := Fin d -> Int

def add (u v : Vec d) : Vec d := fun i => u i + v i
def sub (u v : Vec d) : Vec d := fun i => u i - v i
def scale (a : Int) (v : Vec d) : Vec d := fun i => a * v i
def zeroVec : Vec d := fun _ => 0

def sumCoords : (n : Nat) -> (Fin n -> Int) -> Int
  | 0, _ => 0
  | n+1, f => sumCoords n (fun i => f i.castSucc) + f (Fin.last n)

def dot (u v : Vec d) : Int := sumCoords d (fun i => u i * v i)
def normSq (u : Vec d) : Int := dot u u

def moeOut (xs : List (Int × Vec d)) : Vec d :=
  fun i => (xs.map (fun x => x.1 * x.2 i)).sum

theorem sumCoords_congr {n : Nat} {f g : Fin n -> Int}
    (h : ∀ i, f i = g i) : sumCoords n f = sumCoords n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
      unfold sumCoords
      have hi := ih (f := fun i => f i.castSucc) (g := fun i => g i.castSucc) (by
        intro i
        exact h i.castSucc)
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

theorem sumCoords_neg {n : Nat} (f : Fin n -> Int) :
    sumCoords n (fun i => -f i) = -sumCoords n f := by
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
  | zero => simp [sumCoords]
  | succ n ih =>
      unfold sumCoords
      rw [ih, Int.mul_add]

theorem int_mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  rcases Int.le_total 0 x with hx | hx
  · exact Int.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := Int.neg_nonneg_of_nonpos hx
    have h := Int.mul_nonneg hnx hnx
    rw [Int.neg_mul_neg] at h
    exact h

theorem sumCoords_nonneg {n : Nat} (f : Fin n -> Int)
    (h : ∀ i, 0 ≤ f i) : 0 ≤ sumCoords n f := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ n ih =>
      unfold sumCoords
      apply Int.add_nonneg
      · apply ih
        intro i
        exact h i.castSucc
      · exact h (Fin.last n)

theorem dot_congr {u₁ u₂ v₁ v₂ : Vec d}
    (hu : ∀ i, u₁ i = u₂ i) (hv : ∀ i, v₁ i = v₂ i) :
    dot u₁ v₁ = dot u₂ v₂ := by
  unfold dot
  apply sumCoords_congr
  intro i
  rw [hu i, hv i]

theorem normSq_congr_pointwise {u v : Vec d}
    (h : ∀ i, u i = v i) : normSq u = normSq v := by
  unfold normSq
  exact dot_congr h h

theorem dot_add_left (u v w : Vec d) :
    dot (add u v) w = dot u w + dot v w := by
  unfold dot add
  rw [← sumCoords_add (fun i => u i * w i) (fun i => v i * w i)]
  apply sumCoords_congr
  intro i
  exact Int.add_mul (u i) (v i) (w i)

theorem dot_add_right (u v w : Vec d) :
    dot u (add v w) = dot u v + dot u w := by
  unfold dot add
  rw [← sumCoords_add (fun i => u i * v i) (fun i => u i * w i)]
  apply sumCoords_congr
  intro i
  exact Int.mul_add (u i) (v i) (w i)

theorem dot_sub_left (u v w : Vec d) :
    dot (sub u v) w = dot u w - dot v w := by
  unfold dot sub
  rw [← sumCoords_sub (fun i => u i * w i) (fun i => v i * w i)]
  apply sumCoords_congr
  intro i
  exact Int.sub_mul (u i) (v i) (w i)

theorem dot_sub_right (u v w : Vec d) :
    dot u (sub v w) = dot u v - dot u w := by
  unfold dot sub
  rw [← sumCoords_sub (fun i => u i * v i) (fun i => u i * w i)]
  apply sumCoords_congr
  intro i
  exact Int.mul_sub (u i) (v i) (w i)

theorem dot_scale_left (a : Int) (u v : Vec d) :
    dot (scale a u) v = a * dot u v := by
  unfold dot scale
  rw [← sumCoords_scale a (fun i => u i * v i)]
  apply sumCoords_congr
  intro i
  rw [Int.mul_assoc]

theorem dot_scale_right (a : Int) (u v : Vec d) :
    dot u (scale a v) = a * dot u v := by
  unfold dot scale
  rw [← sumCoords_scale a (fun i => u i * v i)]
  apply sumCoords_congr
  intro i
  rw [← Int.mul_assoc, Int.mul_comm (u i) a, Int.mul_assoc]

theorem dot_comm (u v : Vec d) : dot u v = dot v u := by
  unfold dot
  apply sumCoords_congr
  intro i
  exact Int.mul_comm (u i) (v i)

theorem dot_zero_left (v : Vec d) : dot (zeroVec (d := d)) v = 0 := by
  unfold dot zeroVec
  have h : (fun i : Fin d => 0 * v i) = fun _ => 0 := by
    funext i
    exact Int.zero_mul (v i)
  rw [h]
  exact sumCoords_zero d

theorem dot_zero_right (u : Vec d) : dot u (zeroVec (d := d)) = 0 := by
  unfold dot zeroVec
  have h : (fun i : Fin d => u i * 0) = fun _ => 0 := by
    funext i
    exact Int.mul_zero (u i)
  rw [h]
  exact sumCoords_zero d

theorem normSq_nonneg (u : Vec d) : 0 ≤ normSq u := by
  unfold normSq dot
  apply sumCoords_nonneg
  intro i
  exact int_mul_self_nonneg (u i)

theorem normSq_add_cross (u v : Vec d) :
    normSq (add u v) = normSq u + 2 * dot u v + normSq v := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right]
  rw [dot_comm v u]
  omega

theorem normSq_sub_cross (u v : Vec d) :
    normSq (sub u v) = normSq u - 2 * dot u v + normSq v := by
  unfold normSq
  rw [dot_sub_left, dot_sub_right, dot_sub_right]
  rw [dot_comm v u]
  omega

theorem orthogonal_decomposition (u v : Vec d) (h : dot u v = 0) :
    normSq (add u v) = normSq u + normSq v := by
  rw [normSq_add_cross, h]
  omega

theorem normSq_scale (a : Int) (u : Vec d) :
    normSq (scale a u) = a * a * normSq u := by
  unfold normSq
  rw [dot_scale_left, dot_scale_right]
  rw [← Int.mul_assoc]

theorem two_mul_cross_le_normSq_add (u v : Vec d) :
    2 * dot u v ≤ normSq u + normSq v := by
  have h := normSq_nonneg (sub u v)
  rw [normSq_sub_cross] at h
  omega


def restrictVec (u : Vec (n+1)) : Vec n := fun i => u i.castSucc
def lastCoord (u : Vec (n+1)) : Int := u (Fin.last n)
def gramDet (u v : Vec d) : Int := normSq u * normSq v - dot u v * dot u v

theorem dot_succ (u v : Vec (n+1)) :
    dot u v = dot (restrictVec u) (restrictVec v) + lastCoord u * lastCoord v := by
  rfl

theorem normSq_succ (u : Vec (n+1)) :
    normSq u = normSq (restrictVec u) + lastCoord u * lastCoord u := by
  rfl

theorem dot_scale_scale (a b : Int) (u v : Vec d) :
    dot (scale a u) (scale b v) = a * b * dot u v := by
  rw [dot_scale_left, dot_scale_right, ← Int.mul_assoc]

theorem normSq_sub_scale_expand (x y : Int) (u v : Vec d) :
    normSq (sub (scale x v) (scale y u)) =
      x * x * normSq v - 2 * (x * y * dot v u) + y * y * normSq u := by
  rw [normSq_sub_cross]
  rw [normSq_scale, normSq_scale, dot_scale_scale]

theorem int_mul4_reorder (x y : Int) : x*y*(x*y) = x*x*(y*y) := by
  rw [Int.mul_assoc x y (x*y)]
  rw [← Int.mul_assoc y x y]
  rw [Int.mul_comm y x]
  rw [Int.mul_assoc x y y]
  rw [← Int.mul_assoc x x (y*y)]

theorem gram_increment_algebra (U V C x y : Int) :
    (U + x*x)*(V + y*y) - (C + x*y)*(C + x*y)
      = (U*V - C*C) + (x*x*V - 2*(x*y*C) + y*y*U) := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  rw [Int.mul_comm C (x*y)]
  rw [Int.mul_comm U (y*y)]
  rw [int_mul4_reorder]
  omega

theorem gramDet_succ (u v : Vec (n+1)) :
    gramDet u v = gramDet (restrictVec u) (restrictVec v) +
      normSq (sub (scale (lastCoord u) (restrictVec v))
        (scale (lastCoord v) (restrictVec u))) := by
  unfold gramDet
  rw [normSq_succ u, normSq_succ v, dot_succ u v]
  rw [normSq_sub_scale_expand]
  rw [dot_comm (restrictVec v) (restrictVec u)]
  exact gram_increment_algebra (normSq (restrictVec u)) (normSq (restrictVec v))
    (dot (restrictVec u) (restrictVec v)) (lastCoord u) (lastCoord v)

theorem gramDet_nonneg : ∀ {d : Nat} (u v : Vec d), 0 ≤ gramDet u v := by
  intro d
  induction d with
  | zero =>
      intro u v
      exact Int.le_refl 0
  | succ n ih =>
      intro u v
      rw [gramDet_succ]
      exact Int.add_nonneg (ih (restrictVec u) (restrictVec v)) (normSq_nonneg _)

theorem cauchy_schwarz (u v : Vec d) :
    dot u v * dot u v ≤ normSq u * normSq v := by
  exact Int.sub_nonneg.mp (gramDet_nonneg u v)

def keptFullData (xs : List (Int × Vec d × Vec d)) : List (Int × Vec d) :=
  xs.map (fun x => (x.1, x.2.1))

def keptApproxData (xs : List (Int × Vec d × Vec d)) : List (Int × Vec d) :=
  xs.map (fun x => (x.1, x.2.2))

def keptResidualData (xs : List (Int × Vec d × Vec d)) : List (Int × Vec d) :=
  xs.map (fun x => (x.1, sub x.2.1 x.2.2))

theorem moeOut_append (xs ys : List (Int × Vec d)) (i : Fin d) :
    moeOut (xs ++ ys) i = moeOut xs i + moeOut ys i := by
  unfold moeOut
  rw [List.map_append, List.sum_append]

theorem moeOut_cons (x : Int × Vec d) (xs : List (Int × Vec d)) (i : Fin d) :
    moeOut (x :: xs) i = x.1 * x.2 i + moeOut xs i := by
  rfl

theorem kept_full_sub_approx_pointwise (xs : List (Int × Vec d × Vec d)) (i : Fin d) :
    moeOut (keptFullData xs) i - moeOut (keptApproxData xs) i =
      moeOut (keptResidualData xs) i := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      change x.1 * x.2.1 i + moeOut (keptFullData xs) i -
        (x.1 * x.2.2 i + moeOut (keptApproxData xs) i) =
        x.1 * sub x.2.1 x.2.2 i + moeOut (keptResidualData xs) i
      rw [← ih]
      have hlin :
          x.1 * x.2.1 i + moeOut (keptFullData xs) i -
            (x.1 * x.2.2 i + moeOut (keptApproxData xs) i) =
          (x.1 * x.2.1 i - x.1 * x.2.2 i) +
            (moeOut (keptFullData xs) i - moeOut (keptApproxData xs) i) := by
        omega
      rw [hlin, ← Int.mul_sub]
      rfl

theorem routed_true_sub_approx_pointwise
    (kept : List (Int × Vec d × Vec d)) (pruned : List (Int × Vec d)) (i : Fin d) :
    sub (moeOut (keptFullData kept ++ pruned)) (moeOut (keptApproxData kept)) i =
      add (moeOut pruned) (moeOut (keptResidualData kept)) i := by
  unfold sub add
  rw [moeOut_append]
  have hk := kept_full_sub_approx_pointwise kept i
  omega

def bitBudget (eKept bW dOut dIn : Nat) : Nat := eKept * bW * dOut * dIn

theorem bitBudget_half_experts_double_bits (eHalf bW dOut dIn : Nat) :
    bitBudget (2 * eHalf) bW dOut dIn = bitBudget eHalf (2 * bW) dOut dIn := by
  unfold bitBudget
  ac_rfl

theorem bitBudget_chantless_256_128 (dOut dIn : Nat) :
    bitBudget 256 2 dOut dIn = bitBudget 128 4 dOut dIn := by
  exact bitBudget_half_experts_double_bits 128 2 dOut dIn

theorem bitBudget_stage1_32_16 :
    bitBudget 32 2 16 32 = 32768 ∧ bitBudget 16 4 16 32 = 32768 := by
  decide

def totalStorageBits (payload scaleCount bitmapBits : Nat) : Nat :=
  payload + 16 * scaleCount + bitmapBits

theorem totalStorage_pruned_exact :
    totalStorageBits (bitBudget 16 4 16 32) (16 * 16) 32 = 36896 := by
  decide

theorem totalStorage_full_exact :
    totalStorageBits (bitBudget 32 2 16 32) (32 * 16) 0 = 40960 := by
  decide

theorem totalStorage_totmatched_exact :
    totalStorageBits (bitBudget 32 2 16 32) (32 * 16 / 2) 0 = 36864 := by
  decide

theorem totalStorage_totmatched_le_pruned :
    totalStorageBits (bitBudget 32 2 16 32) (32 * 16 / 2) 0 ≤
      totalStorageBits (bitBudget 16 4 16 32) (16 * 16) 32 := by
  decide

def commonH (pHi qLo : Int) : Int := pHi * qLo
def commonL (pLo qHi : Int) : Int := pLo * qHi
def commonD (qHi qLo : Int) : Int := qHi * qLo
def msePruneScaled (D h ep ek : Int) : Int := D * ep + h * ek
def mseFullScaled (l ek ep : Int) : Int := l * (ek + ep)
def pruneGap (D h l ep ek : Int) : Int :=
  msePruneScaled D h ep ek - mseFullScaled l ek ep

theorem full_lt_prune_iff (D h l ek ep : Int) :
    mseFullScaled l ek ep < msePruneScaled D h ep ek ↔
      (l - h) * ek < (D - l) * ep := by
  unfold mseFullScaled msePruneScaled
  rw [Int.mul_add, Int.sub_mul, Int.sub_mul]
  constructor <;> intro hp <;> omega

theorem full_eq_prune_iff (D h l ek ep : Int) :
    mseFullScaled l ek ep = msePruneScaled D h ep ek ↔
      (l - h) * ek = (D - l) * ep := by
  unfold mseFullScaled msePruneScaled
  rw [Int.mul_add, Int.sub_mul, Int.sub_mul]
  constructor <;> intro hp <;> omega

theorem prune_gap_eq (D h l ep ek : Int) :
    pruneGap D h l ep ek = msePruneScaled D h ep ek - mseFullScaled l ek ep := by
  rfl

theorem prune_gap_pos_iff (D h l ep ek : Int) :
    0 < pruneGap D h l ep ek ↔ mseFullScaled l ek ep < msePruneScaled D h ep ek := by
  unfold pruneGap
  exact Int.sub_pos

theorem full_dominates_when_low_not_above_high
    (D h l ek ep : Int) (hlh : l ≤ h) (hek : 0 < ek) (hep : 0 < ep)
    (hDl : 0 < D - l) :
    mseFullScaled l ek ep < msePruneScaled D h ep ek := by
  rw [full_lt_prune_iff]
  have hnonpos : (l - h) * ek ≤ 0 := by
    have hn : 0 ≤ ek := by omega
    have hmul := Int.mul_nonneg (show 0 ≤ h - l by omega) hn
    have heq : (l - h) * ek = -((h - l) * ek) := by
      rw [← Int.neg_sub h l, Int.neg_mul]
    rw [heq]
    omega
  have hpos : 0 < (D - l) * ep := Int.mul_pos hDl hep
  omega

theorem dead_tail_prune_wins (D h l ek : Int) (hhl : h < l) (hek : 0 < ek) :
    msePruneScaled D h 0 ek < mseFullScaled l ek 0 := by
  simpa [msePruneScaled, mseFullScaled] using Int.mul_lt_mul_of_pos_right hhl hek

theorem dead_tail_prune_wins_80_5_8_24 :
    msePruneScaled 80 5 0 24 < mseFullScaled 8 24 0 := by
  exact dead_tail_prune_wins 80 5 8 24 (by decide) (by decide)

theorem lt_of_mul_self_lt_mul_self_nonneg {a b : Int}
    (hb : 0 ≤ b) (h : a * a < b * b) : a < b := by
  rcases Int.lt_trichotomy a b with hlt | heq | hgt
  · exact hlt
  · rw [heq] at h
    exact absurd h (Int.lt_irrefl (b * b))
  · have hs : b * b < a * a := Int.mul_self_lt_mul_self hb hgt
    omega

theorem robust_prune_gap_noise_bound
    (D h l ek ep c : Int)
    (hgpos : 0 < pruneGap D h l ep ek)
    (hcbound : c * c ≤ 4 * (D * ep) * (h * ek))
    (hgsq : 4 * (D * ep) * (h * ek) <
      pruneGap D h l ep ek * pruneGap D h l ep ek) :
    mseFullScaled l ek ep < msePruneScaled D h ep ek + c := by
  let g := pruneGap D h l ep ek
  have hg : 0 < g := hgpos
  have hgsqg : 4 * (D * ep) * (h * ek) < g * g := hgsq
  have hcsq : c * c < g * g := by
    omega
  have hgc : 0 < g + c := by
    rcases Int.le_total 0 c with hc | hc
    · omega
    · have hgnn : 0 ≤ g := by omega
      have hsq : (-c) * (-c) < g * g := by
        rw [Int.neg_mul_neg]
        exact hcsq
      have hlt : -c < g := lt_of_mul_self_lt_mul_self_nonneg hgnn hsq
      omega
  have hdiff : msePruneScaled D h ep ek + c - mseFullScaled l ek ep = g + c := by
    unfold g pruneGap msePruneScaled mseFullScaled
    omega
  have : 0 < msePruneScaled D h ep ek + c - mseFullScaled l ek ep := by
    rw [hdiff]
    exact hgc
  exact Int.lt_of_sub_pos this

theorem int_four_mul_square (x : Int) : 4 * (x * x) = (2 * x) * (2 * x) := by
  rw [Int.mul_assoc 2 x (2*x)]
  rw [← Int.mul_assoc x 2 x]
  rw [Int.mul_comm x 2]
  rw [Int.mul_assoc 2 x x]
  omega

theorem vector_cross_four_bound (u v : Vec d) :
    (2 * dot u v) * (2 * dot u v) ≤ 4 * normSq u * normSq v := by
  have hcs := cauchy_schwarz u v
  have h4 : (0:Int) ≤ 4 := by omega
  have hm := Int.mul_le_mul_of_nonneg_left hcs h4
  rw [← int_four_mul_square (dot u v), Int.mul_assoc 4 (normSq u) (normSq v)]
  exact hm

theorem two_sided_dataset_cross_bound (ep qk dk dp cp cd : Int)
    (hcp : cp * cp ≤ 4 * ep * qk)
    (hcd : cd * cd ≤ 4 * dk * dp)
    (hgpos : 0 < ep + qk - dk - dp)
    (htpos : 0 < (ep + qk - dk - dp) * (ep + qk - dk - dp) -
      4 * ep * qk - 4 * dk * dp)
    (htsq : 4 * (4 * ep * qk) * (4 * dk * dp) <
      ((ep + qk - dk - dp) * (ep + qk - dk - dp) -
        4 * ep * qk - 4 * dk * dp) *
      ((ep + qk - dk - dp) * (ep + qk - dk - dp) -
        4 * ep * qk - 4 * dk * dp)) :
    dk + dp + cd < ep + qk + cp := by
  let a := 4 * ep * qk
  let b := 4 * dk * dp
  let g := ep + qk - dk - dp
  let t := g * g - a - b
  let u := -2 * (cp * cd)
  have haDef : a = 4 * ep * qk := rfl
  have hbDef : b = 4 * dk * dp := rfl
  have hgDef : g = ep + qk - dk - dp := rfl
  have htDef : t = g * g - a - b := rfl
  have huDef : u = -2 * (cp * cd) := rfl
  have hcpa : cp * cp ≤ a := hcp
  have hcdb : cd * cd ≤ b := hcd
  have hg : 0 < g := hgpos
  have ht : 0 < t := htpos
  have ht4assoc : 4 * (a * b) < t * t := by
    have ht4 : 4 * a * b < t * t := htsq
    rwa [Int.mul_assoc 4 a b] at ht4
  have hcpsq : 0 ≤ cp * cp := int_mul_self_nonneg cp
  have hcdsq : 0 ≤ cd * cd := int_mul_self_nonneg cd
  have ha : 0 ≤ a := by omega
  have hprod : (cp * cp) * (cd * cd) ≤ a * b :=
    Int.mul_le_mul hcpa hcdb hcdsq ha
  have hu_sq : u * u = 4 * ((cp * cp) * (cd * cd)) := by
    rw [huDef, Int.neg_mul 2 (cp * cd), Int.neg_mul_neg]
    rw [← int_four_mul_square (cp * cd)]
    rw [int_mul4_reorder cp cd]
  have hu4 : 4 * ((cp * cp) * (cd * cd)) ≤ 4 * (a * b) := by omega
  have hubound : u * u ≤ 4 * (a * b) := by
    rwa [hu_sq]
  have husq_lt : u * u < t * t := by omega
  have hut : u < t := lt_of_mul_self_lt_mul_self_nonneg (by omega) husq_lt
  have hdiffsq : (cd - cp) * (cd - cp) = cd * cd + cp * cp + u := by
    rw [huDef, Int.sub_mul, Int.mul_sub, Int.mul_sub]
    rw [Int.mul_comm cd cp]
    omega
  have hsumlt : cd * cd + cp * cp + u < g * g := by
    omega
  have hdclt : (cd - cp) * (cd - cp) < g * g := by
    rwa [hdiffsq]
  have hdc : cd - cp < g := lt_of_mul_self_lt_mul_self_nonneg (by omega) hdclt
  omega

structure CrossoverRates where
  pHi : Int
  qHi : Int
  pLo : Int
  qLo : Int
  hi_nonneg : 0 ≤ pHi * qLo
  hi_lt_lo : pHi * qLo < pLo * qHi
  lo_lt_d : pLo * qHi < qHi * qLo
  qHi_pos : 0 < qHi
  qLo_pos : 0 < qLo

def rateH (r : CrossoverRates) : Int := commonH r.pHi r.qLo
def rateL (r : CrossoverRates) : Int := commonL r.pLo r.qHi
def rateD (r : CrossoverRates) : Int := commonD r.qHi r.qLo

theorem crossover_rates_exact (r : CrossoverRates) (ek ep : Int) :
    0 < rateL r - rateH r ∧ 0 < rateD r - rateL r ∧
      (mseFullScaled (rateL r) ek ep < msePruneScaled (rateD r) (rateH r) ep ek ↔
        (rateL r - rateH r) * ek < (rateD r - rateL r) * ep) ∧
      (mseFullScaled (rateL r) ek ep = msePruneScaled (rateD r) (rateH r) ep ek ↔
        (rateL r - rateH r) * ek = (rateD r - rateL r) * ep) := by
  have hhl : 0 < rateL r - rateH r := by
    unfold rateL rateH commonL commonH
    exact Int.sub_pos.mpr r.hi_lt_lo
  have hld : 0 < rateD r - rateL r := by
    unfold rateD rateL commonD commonL
    exact Int.sub_pos.mpr r.lo_lt_d
  exact ⟨hhl, hld,
    full_lt_prune_iff (rateD r) (rateH r) (rateL r) ek ep,
    full_eq_prune_iff (rateD r) (rateH r) (rateL r) ek ep⟩

def rates_1_16_1_10 : CrossoverRates where
  pHi := 1
  qHi := 16
  pLo := 1
  qLo := 10
  hi_nonneg := by decide
  hi_lt_lo := by decide
  lo_lt_d := by decide
  qHi_pos := by decide
  qLo_pos := by decide

def rates_1_16_1_4 : CrossoverRates where
  pHi := 1
  qHi := 16
  pLo := 1
  qLo := 4
  hi_nonneg := by decide
  hi_lt_lo := by decide
  lo_lt_d := by decide
  qHi_pos := by decide
  qLo_pos := by decide

theorem rates_1_16_1_10_common_products :
    rateD rates_1_16_1_10 = 160 ∧ rateH rates_1_16_1_10 = 10 ∧
      rateL rates_1_16_1_10 = 16 ∧ rateD rates_1_16_1_10 = 2 * 80 ∧
      rateH rates_1_16_1_10 = 2 * 5 ∧ rateL rates_1_16_1_10 = 2 * 8 := by
  decide

theorem rates_1_16_1_4_common_products :
    rateD rates_1_16_1_4 = 64 ∧ rateH rates_1_16_1_4 = 4 ∧
      rateL rates_1_16_1_4 = 16 ∧ rateD rates_1_16_1_4 = 4 * 16 ∧
      rateH rates_1_16_1_4 = 4 * 1 ∧ rateL rates_1_16_1_4 = 4 * 4 := by
  decide

theorem rates_1_16_1_10_tie_crossmultiplication :
    (8 - 5) * 24 = 80 - 8 := by
  decide

theorem rates_1_16_1_10_below_dead_crossmultiplication :
    (80 - 8) * 0 < (8 - 5) * 24 := by
  decide

theorem rates_1_16_1_10_below_half_crossmultiplication :
    (80 - 8) * 1 < (8 - 5) * 48 := by
  decide

theorem rates_1_16_1_10_above_crossmultiplication :
    (8 - 5) * 24 < (80 - 8) * 2 := by
  decide

theorem rates_1_16_1_4_tie_crossmultiplication :
    (4 - 1) * 4 = 16 - 4 := by
  decide

theorem rates_1_16_1_4_below_dead_crossmultiplication :
    (16 - 4) * 0 < (4 - 1) * 4 := by
  decide

theorem rates_1_16_1_4_below_half_crossmultiplication :
    (16 - 4) * 1 < (4 - 1) * 8 := by
  decide

theorem rates_1_16_1_4_above_crossmultiplication :
    (4 - 1) * 4 < (16 - 4) * 2 := by
  decide

theorem rates_1_16_1_10_below_dead_prune_wins :
    msePruneScaled 80 5 0 24 < mseFullScaled 8 24 0 := by
  decide

theorem rates_1_16_1_10_below_half_prune_wins :
    msePruneScaled 80 5 1 48 < mseFullScaled 8 48 1 := by
  decide

theorem rates_1_16_1_10_tie :
    mseFullScaled 8 24 1 = msePruneScaled 80 5 1 24 := by
  decide

theorem rates_1_16_1_10_above_full_wins :
    mseFullScaled 8 24 2 < msePruneScaled 80 5 2 24 := by
  decide

theorem rates_1_16_1_4_below_dead_prune_wins :
    msePruneScaled 16 1 0 4 < mseFullScaled 4 4 0 := by
  decide

theorem rates_1_16_1_4_below_half_prune_wins :
    msePruneScaled 16 1 1 8 < mseFullScaled 4 8 1 := by
  decide

theorem rates_1_16_1_4_tie :
    mseFullScaled 4 4 1 = msePruneScaled 16 1 1 4 := by
  decide

theorem rates_1_16_1_4_above_full_wins :
    mseFullScaled 4 4 2 < msePruneScaled 16 1 2 4 := by
  decide

theorem threshold_above_rho_star_full_wins (D h l ek ep : Int)
    (hlt : (l - h) * ek < (D - l) * ep) :
    mseFullScaled l ek ep < msePruneScaled D h ep ek := by
  exact (full_lt_prune_iff D h l ek ep).mpr hlt

theorem threshold_at_rho_star_tie (D h l ek ep : Int)
    (heq : (l - h) * ek = (D - l) * ep) :
    mseFullScaled l ek ep = msePruneScaled D h ep ek := by
  exact (full_eq_prune_iff D h l ek ep).mpr heq

theorem threshold_below_rho_star_prune_wins (D h l ek ep : Int)
    (hgt : (D - l) * ep < (l - h) * ek) :
    msePruneScaled D h ep ek < mseFullScaled l ek ep := by
  have hne : mseFullScaled l ek ep ≠ msePruneScaled D h ep ek := by
    intro heq
    have hq := (full_eq_prune_iff D h l ek ep).mp heq
    omega
  have hnlt : ¬ mseFullScaled l ek ep < msePruneScaled D h ep ek := by
    intro hf
    have hq := (full_lt_prune_iff D h l ek ep).mp hf
    omega
  exact Int.lt_of_not_ge (by omega)

def quantEnergy : List (Vec d × Vec d) -> Int
  | [] => 0
  | x :: xs => normSq x.1 + quantEnergy xs

def pruneEnergy : List (Vec d × Vec d) -> Int
  | [] => 0
  | x :: xs => normSq x.2 + pruneEnergy xs

def datasetErrorEnergy : List (Vec d × Vec d) -> Int
  | [] => 0
  | x :: xs => normSq (add x.1 x.2) + datasetErrorEnergy xs

theorem dataset_error_energy_decomposition (xs : List (Vec d × Vec d))
    (h : ∀ x, x ∈ xs -> dot x.1 x.2 = 0) :
    datasetErrorEnergy xs = quantEnergy xs + pruneEnergy xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      have hx : dot x.1 x.2 = 0 := h x (by simp)
      have ht : ∀ y, y ∈ xs -> dot y.1 y.2 = 0 := by
        intro y hy
        exact h y (by simp [hy])
      have hi := ih ht
      simp only [datasetErrorEnergy, quantEnergy, pruneEnergy]
      rw [orthogonal_decomposition x.1 x.2 hx, hi]
      omega

theorem dot_right_zero_pointwise (u v : Vec d) (hv : ∀ i, v i = 0) :
    dot u v = 0 := by
  unfold dot
  have hs : sumCoords d (fun i => u i * v i) = sumCoords d (fun _ => 0) := by
    apply sumCoords_congr
    intro i
    rw [hv i]
    exact Int.mul_zero (u i)
  rw [hs]
  exact sumCoords_zero d

theorem normSq_zero_pointwise (v : Vec d) (hv : ∀ i, v i = 0) :
    normSq v = 0 := by
  unfold normSq
  exact dot_right_zero_pointwise v v hv

theorem normSq_add_zero_pointwise (u v : Vec d) (hv : ∀ i, v i = 0) :
    normSq (add u v) = normSq u := by
  apply normSq_congr_pointwise
  intro i
  unfold add
  rw [hv i]
  exact Int.add_zero (u i)

theorem dataset_dead_tail_energy (xs : List (Vec d × Vec d))
    (h : ∀ x, x ∈ xs -> ∀ i, x.2 i = 0) :
    datasetErrorEnergy xs = quantEnergy xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      have hx : ∀ i, x.2 i = 0 := h x (by simp)
      have ht : ∀ y, y ∈ xs -> ∀ i, y.2 i = 0 := by
        intro y hy
        exact h y (by simp [hy])
      have hi := ih ht
      simp only [datasetErrorEnergy, quantEnergy]
      rw [normSq_add_zero_pointwise x.1 x.2 hx, hi]

theorem dataset_switch_erasure (xs : List (Vec d × Vec d))
    (h : ∀ x, x ∈ xs → ∀ i, x.1 i = 0) :
    datasetErrorEnergy xs = pruneEnergy xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      have hx : ∀ i, x.1 i = 0 := h x (by simp)
      have ht : ∀ y, y ∈ xs → ∀ i, y.1 i = 0 := by
        intro y hy
        exact h y (by simp [hy])
      have hi := ih ht
      have hxadd : normSq (add x.1 x.2) = normSq x.2 := by
        apply normSq_congr_pointwise
        intro i
        unfold add
        rw [hx i]
        exact Int.zero_add (x.2 i)
      simp only [datasetErrorEnergy, pruneEnergy]
      rw [hxadd, hi]

theorem moeOut_keptFull_zero_gates (kept : List (Int × Vec d × Vec d))
    (hg : ∀ x ∈ kept, x.1 = 0) :
    moeOut (keptFullData kept) = zeroVec := by
  induction kept with
  | nil =>
      funext i
      rfl
  | cons x xs ih =>
      have hx : x.1 = 0 := hg x (by simp)
      have ht : ∀ y ∈ xs, y.1 = 0 := by
        intro y hy
        exact hg y (by simp [hy])
      have hi := ih ht
      funext i
      change x.1 * x.2.1 i + moeOut (keptFullData xs) i = 0
      have hitail : moeOut (keptFullData xs) i = 0 := congrFun hi i
      rw [hx, Int.zero_mul, hitail]
      exact Int.add_zero 0

theorem moeOut_keptApprox_zero_gates (kept : List (Int × Vec d × Vec d))
    (hg : ∀ x ∈ kept, x.1 = 0) :
    moeOut (keptApproxData kept) = zeroVec := by
  induction kept with
  | nil =>
      funext i
      rfl
  | cons x xs ih =>
      have hx : x.1 = 0 := hg x (by simp)
      have ht : ∀ y ∈ xs, y.1 = 0 := by
        intro y hy
        exact hg y (by simp [hy])
      have hi := ih ht
      funext i
      change x.1 * x.2.2 i + moeOut (keptApproxData xs) i = 0
      have hitail : moeOut (keptApproxData xs) i = 0 := congrFun hi i
      rw [hx, Int.zero_mul, hitail]
      exact Int.add_zero 0

theorem zero_kept_gates_erasure
    (kept : List (Int × Vec d × Vec d)) (pruned : List (Int × Vec d))
    (hg : ∀ x ∈ kept, x.1 = 0) :
    moeOut (keptFullData kept) = zeroVec ∧
      moeOut (keptApproxData kept) = zeroVec ∧
      sub (moeOut (keptFullData kept ++ pruned)) (moeOut (keptApproxData kept)) =
        moeOut pruned ∧
      normSq (sub (moeOut (keptFullData kept ++ pruned)) (moeOut (keptApproxData kept))) =
        normSq (moeOut (keptFullData kept ++ pruned)) := by
  have hf := moeOut_keptFull_zero_gates kept hg
  have ha := moeOut_keptApprox_zero_gates kept hg
  refine ⟨hf, ha, ?_, ?_⟩
  · funext i
    unfold sub
    rw [moeOut_append]
    have hfi : moeOut (keptFullData kept) i = 0 := congrFun hf i
    have hai : moeOut (keptApproxData kept) i = 0 := congrFun ha i
    rw [hfi, hai]
    omega
  · apply normSq_congr_pointwise
    intro i
    unfold sub
    rw [moeOut_append]
    have hfi : moeOut (keptFullData kept) i = 0 := congrFun hf i
    have hai : moeOut (keptApproxData kept) i = 0 := congrFun ha i
    rw [hfi, hai]
    omega

def constVec (a : Int) : Vec d := fun _ => a

def zeroGateKeptExample : List (Int × Vec 1 × Vec 1) :=
  [(0, constVec (d := 1) 7, constVec (d := 1) 2)]

def zeroGatePrunedExample : List (Int × Vec 1) :=
  [(1, constVec (d := 1) 3)]

theorem zero_kept_gates_erasure_concrete :
    moeOut (keptApproxData zeroGateKeptExample) = zeroVec ∧
      normSq (moeOut (keptFullData zeroGateKeptExample ++ zeroGatePrunedExample)) = 9 ∧
      normSq (sub (moeOut (keptFullData zeroGateKeptExample ++ zeroGatePrunedExample))
        (moeOut (keptApproxData zeroGateKeptExample))) = 9 := by
  refine ⟨?_, by decide, by decide⟩
  funext i
  rfl

theorem sumCoords_swap : ∀ {n m : Nat} (g : Fin n -> Fin m -> Int),
    sumCoords n (fun i => sumCoords m (fun j => g i j)) =
      sumCoords m (fun j => sumCoords n (fun i => g i j)) := by
  intro n
  induction n with
  | zero =>
      intro m g
      have hz : (fun j : Fin m => sumCoords 0 (fun i => g i j)) = fun _ => 0 := by
        funext j
        rfl
      change 0 = sumCoords m (fun j => sumCoords 0 (fun i => g i j))
      rw [hz, sumCoords_zero]
  | succ n ih =>
      intro m g
      change sumCoords n (fun i => sumCoords m (fun j => g i.castSucc j)) +
          sumCoords m (fun j => g (Fin.last n) j) =
        sumCoords m (fun j => sumCoords (n+1) (fun i => g i j))
      rw [ih (fun i j => g i.castSucc j)]
      have hpoint : (fun j => sumCoords (n+1) (fun i => g i j)) =
          fun j => sumCoords n (fun i => g i.castSucc j) + g (Fin.last n) j := by
        funext j
        rfl
      rw [hpoint]
      rw [sumCoords_add]

theorem sumCoords_mul_sum : ∀ {n m : Nat} (f : Fin n -> Int) (g : Fin m -> Int),
    sumCoords n f * sumCoords m g =
      sumCoords n (fun j => sumCoords m (fun k => f j * g k)) := by
  intro n
  induction n with
  | zero =>
      intro m f g
      exact Int.zero_mul (sumCoords m g)
  | succ n ih =>
      intro m f g
      change (sumCoords n (fun i => f i.castSucc) + f (Fin.last n)) * sumCoords m g =
        sumCoords n (fun i => sumCoords m (fun k => f i.castSucc * g k)) +
          sumCoords m (fun k => f (Fin.last n) * g k)
      rw [Int.add_mul, ih]
      rw [← sumCoords_scale (f (Fin.last n)) g]

theorem sumCoords_const : ∀ (n : Nat) (c : Int),
    sumCoords n (fun _ => c) = (n : Int) * c := by
  intro n
  induction n with
  | zero =>
      intro c
      exact (Int.zero_mul c).symm
  | succ n ih =>
      intro c
      change sumCoords n (fun _ => c) + c = ((n:Int)+1) * c
      rw [Int.add_mul, ih c]
      omega

theorem castSucc_ne_last {n : Nat} (i : Fin n) : i.castSucc ≠ Fin.last n := by
  intro h
  have ht := Fin.castSucc_lt_last i
  rw [h] at ht
  exact absurd ht (Nat.lt_irrefl _)

theorem sumCoords_indicator : ∀ {n : Nat} (k : Fin n) (f : Fin n -> Int),
    sumCoords n (fun i => if i = k then f i else 0) = f k := by
  intro n
  induction n with
  | zero =>
      intro k
      exact Fin.elim0 k
  | succ n ih =>
      intro k f
      cases k using Fin.lastCases with
      | last =>
          unfold sumCoords
          have hzero : sumCoords n (fun i => if i.castSucc = Fin.last n then f i.castSucc else 0) = 0 := by
            have hc : (fun i : Fin n => if i.castSucc = Fin.last n then f i.castSucc else 0) = fun _ => 0 := by
              funext i
              rw [ite_eq_right (castSucc_ne_last i)]
            rw [hc]
            exact sumCoords_zero n
          rw [hzero]
          change 0 + (if Fin.last n = Fin.last n then f (Fin.last n) else 0) = f (Fin.last n)
          rw [ite_eq_left rfl]
          omega
      | cast j =>
          unfold sumCoords
          have hlastne : Fin.last n ≠ j.castSucc := by
            intro h
            exact castSucc_ne_last j h.symm
          change (sumCoords n fun i => if i.castSucc = j.castSucc then f i.castSucc else 0) +
            (if Fin.last n = j.castSucc then f (Fin.last n) else 0) = f j.castSucc
          rw [ite_eq_right hlastne]
          have hinner : sumCoords n (fun i => if i.castSucc = j.castSucc then f i.castSucc else 0) = f j.castSucc := by
            have hc : (fun i : Fin n => if i.castSucc = j.castSucc then f i.castSucc else 0) =
                (fun i => if i = j then (fun z => f z.castSucc) i else 0) := by
              funext i
              by_cases hij : i = j
              · rw [hij]
                rw [ite_eq_left rfl, ite_eq_left rfl]
              · have hcs : i.castSucc ≠ j.castSucc := by
                  intro hceq
                  exact hij (Fin.castSucc_inj.mp hceq)
                rw [ite_eq_right hcs, ite_eq_right hij]
            rw [hc]
            exact ih j (fun z => f z.castSucc)
          rw [hinner]
          omega

theorem int_pair_reorder (a b x y : Int) : (a*x)*(b*y)=(x*y)*(a*b) := by
  rw [Int.mul_assoc a x (b*y)]
  rw [← Int.mul_assoc x b y]
  rw [Int.mul_comm x b]
  rw [Int.mul_assoc b x y]
  rw [← Int.mul_assoc a b (x*y)]
  rw [Int.mul_comm (a*b) (x*y)]

def lowBit (n k : Nat) : Nat := (n >>> k) &&& 1

def popcount4 (n : Nat) : Nat :=
  lowBit n 0 + lowBit n 1 + lowBit n 2 + lowBit n 3

def walshSign (r j : Nat) : Int :=
  if popcount4 (r &&& j) % 2 = 0 then 1 else -1

def switchedWalshSign (r j : Nat) : Int :=
  let base := walshSign r j
  if r < 4 then
    if j % 4 = 3 then -base else base
  else base

def HEntry (r j : Fin 16) : Int := switchedWalshSign r.val j.val
def hadRow (r : Fin 16) : Vec 16 := fun j => HEntry r j
def had16 (v : Vec 16) : Vec 16 := fun i => dot (hadRow i) v

def rowGramEntry (i k : Fin 16) : Int :=
  sumCoords 16 (fun j => HEntry i j * HEntry k j)

def colGramEntry (j k : Fin 16) : Int :=
  sumCoords 16 (fun r => HEntry r j * HEntry r k)

theorem hadamard_row_gram :
    ∀ i k : Fin 16, rowGramEntry i k = (if i = k then 16 else 0) := by
  decide

theorem hadamard_column_gram :
    ∀ j k : Fin 16, colGramEntry j k = (if j = k then 16 else 0) := by
  decide

theorem HEntry_mul_self :
    ∀ i j : Fin 16, HEntry i j * HEntry i j = 1 := by
  decide

theorem HEntry_not_symmetric :
    HEntry ⟨0, by decide⟩ ⟨3, by decide⟩ = -1 ∧
      HEntry ⟨3, by decide⟩ ⟨0, by decide⟩ = 1 ∧
      HEntry ⟨0, by decide⟩ ⟨3, by decide⟩ ≠ HEntry ⟨3, by decide⟩ ⟨0, by decide⟩ := by
  decide

def HBadEntry (r j : Fin 16) : Int :=
  if r = ⟨0, by decide⟩ ∧ j = ⟨0, by decide⟩ then -HEntry r j else HEntry r j

def badColGramEntry (j k : Fin 16) : Int :=
  sumCoords 16 (fun r => HBadEntry r j * HBadEntry r k)

theorem negative_control_offdiagonal_nonzero :
    badColGramEntry ⟨0, by decide⟩ ⟨1, by decide⟩ ≠ 0 := by
  decide

theorem diagonal_weighted_sum (v : Vec 16) :
    sumCoords 16 (fun j => sumCoords 16 (fun k =>
      (v j * v k) * (if j = k then 16 else 0))) =
      16 * sumCoords 16 (fun j => v j * v j) := by
  rw [← sumCoords_scale 16 (fun j => v j * v j)]
  apply sumCoords_congr
  intro j
  have hif : (fun k : Fin 16 => (v j * v k) * (if j = k then 16 else 0)) =
      fun k => if k = j then (v j * v k) * 16 else 0 := by
    funext k
    by_cases hkj : k = j
    · rw [hkj]
      rw [ite_eq_left rfl, ite_eq_left rfl]
    · have hjk : j ≠ k := by
        intro h
        exact hkj h.symm
      rw [ite_eq_right hjk, ite_eq_right hkj]
      exact Int.mul_zero (v j * v k)
  rw [hif]
  rw [sumCoords_indicator j (fun k => (v j * v k) * 16)]
  exact Int.mul_comm ((v j) * (v j)) 16

theorem orthogonal16_parseval
    (A : Fin 16 -> Fin 16 -> Int)
    (hcol : ∀ j k : Fin 16,
      sumCoords 16 (fun i => A i j * A i k) = (if j = k then 16 else 0))
    (v : Vec 16) :
    normSq (fun i => sumCoords 16 (fun j => A i j * v j)) = 16 * normSq v := by
  unfold normSq dot
  change sumCoords 16 (fun i =>
      (sumCoords 16 fun j => A i j * v j) *
        (sumCoords 16 fun k => A i k * v k)) =
    16 * sumCoords 16 (fun j => v j * v j)
  calc
    sumCoords 16 (fun i =>
        (sumCoords 16 fun j => A i j * v j) *
          (sumCoords 16 fun k => A i k * v k))
        = sumCoords 16 (fun i => sumCoords 16 (fun j => sumCoords 16 (fun k =>
            (A i j * v j) * (A i k * v k)))) := by
          apply sumCoords_congr
          intro i
          exact sumCoords_mul_sum (fun j => A i j * v j) (fun k => A i k * v k)
    _ = sumCoords 16 (fun j => sumCoords 16 (fun i => sumCoords 16 (fun k =>
            (A i j * v j) * (A i k * v k)))) := by
          exact sumCoords_swap (fun i j => sumCoords 16 (fun k =>
            (A i j * v j) * (A i k * v k)))
    _ = sumCoords 16 (fun j => sumCoords 16 (fun k => sumCoords 16 (fun i =>
            (A i j * v j) * (A i k * v k)))) := by
          apply sumCoords_congr
          intro j
          exact sumCoords_swap (fun i k => (A i j * v j) * (A i k * v k))
    _ = sumCoords 16 (fun j => sumCoords 16 (fun k =>
            (v j * v k) * sumCoords 16 (fun i => A i j * A i k))) := by
          apply sumCoords_congr
          intro j
          apply sumCoords_congr
          intro k
          have hpoint :
              sumCoords 16 (fun i => (A i j * v j) * (A i k * v k)) =
                sumCoords 16 (fun i => (v j * v k) * (A i j * A i k)) := by
            apply sumCoords_congr
            intro i
            exact int_pair_reorder (A i j) (A i k) (v j) (v k)
          rw [hpoint]
          exact sumCoords_scale (v j * v k) (fun i => A i j * A i k)
    _ = sumCoords 16 (fun j => sumCoords 16 (fun k =>
            (v j * v k) * (if j = k then 16 else 0))) := by
          apply sumCoords_congr
          intro j
          apply sumCoords_congr
          intro k
          rw [hcol j k]
    _ = 16 * sumCoords 16 (fun j => v j * v j) := by
          exact diagonal_weighted_sum v

theorem hadamard_parseval (v : Vec 16) :
    normSq (had16 v) = 16 * normSq v := by
  exact orthogonal16_parseval HEntry hadamard_column_gram v

def spike (a : Int) (k : Fin d) : Vec d := fun j => if j = k then a else 0

theorem dot_spike (w : Vec d) (a : Int) (k : Fin d) :
    dot w (spike a k) = w k * a := by
  unfold dot spike
  have hpoint : (fun j => w j * (if j = k then a else 0)) =
      fun j => if j = k then w j * a else 0 := by
    funext j
    by_cases hjk : j = k
    · rw [hjk]
      rw [ite_eq_left rfl, ite_eq_left rfl]
    · rw [ite_eq_right hjk, ite_eq_right hjk]
      exact Int.mul_zero (w j)
  rw [hpoint]
  exact sumCoords_indicator k (fun j => w j * a)

theorem had16_spike_output (a : Int) (k i : Fin 16) :
    had16 (spike a k) i = HEntry i k * a := by
  exact dot_spike (hadRow i) a k

theorem HEntry_eq_one_or_neg_one (i j : Fin 16) :
    HEntry i j = 1 ∨ HEntry i j = -1 := by
  revert i j
  decide

theorem had16_spike_output_pm (a : Int) (k i : Fin 16) :
    had16 (spike a k) i = a ∨ had16 (spike a k) i = -a := by
  rw [had16_spike_output]
  rcases HEntry_eq_one_or_neg_one i k with h | h
  · left
    rw [h]
    exact Int.one_mul a
  · right
    rw [h, Int.neg_mul, Int.one_mul]

theorem had16_spike_output_sq (a : Int) (k i : Fin 16) :
    had16 (spike a k) i * had16 (spike a k) i = a * a := by
  rw [had16_spike_output]
  rw [int_mul4_reorder]
  rw [HEntry_mul_self]
  exact Int.one_mul (a*a)

theorem spike_normSq (a : Int) (k : Fin d) :
    normSq (spike a k) = a * a := by
  unfold normSq
  rw [dot_spike]
  change (if k = k then a else 0) * a = a * a
  rw [ite_eq_left rfl]

theorem had16_spike_total_energy (a : Int) (k : Fin 16) :
    normSq (had16 (spike a k)) = 16 * (a * a) := by
  rw [hadamard_parseval, spike_normSq]

theorem had16_spike_peak_eq_input_energy (a : Int) (k i : Fin 16) :
    had16 (spike a k) i * had16 (spike a k) i = normSq (spike a k) := by
  rw [had16_spike_output_sq, spike_normSq]

def modulus32 : Nat := 2^32
def mulMod32 (a x : Nat) : Nat := (a * x) % modulus32

def invCFCCB83F : Nat := 0x321337BF
def inv85EBCA6B : Nat := 0xA5CB9243

theorem modular_inverse_mul (M a c x : Nat) (hca : (c*a)%M = 1) :
    (c * ((a*x)%M)) % M = x % M := by
  have hcollapse : (c * ((a*x)%M)) % M = (c * (a*x)) % M := by
    rw [Nat.mul_mod]
    rw [Nat.mod_mod]
    rw [← Nat.mul_mod]
  rw [hcollapse]
  rw [← Nat.mul_assoc]
  rw [Nat.mul_mod]
  rw [hca]
  rw [Nat.one_mul]
  exact Nat.mod_mod x M

theorem invCFCCB83F_mul_mod : (invCFCCB83F * 0xCFCCB83F) % modulus32 = 1 := by
  decide

theorem inv85EBCA6B_mul_mod : (inv85EBCA6B * 0x85EBCA6B) % modulus32 = 1 := by
  decide

theorem mulCFCCB83F_inverse (x : Nat) :
    mulMod32 invCFCCB83F (mulMod32 0xCFCCB83F x) = x % modulus32 := by
  exact modular_inverse_mul modulus32 0xCFCCB83F invCFCCB83F x invCFCCB83F_mul_mod

theorem mul85EBCA6B_inverse (x : Nat) :
    mulMod32 inv85EBCA6B (mulMod32 0x85EBCA6B x) = x % modulus32 := by
  exact modular_inverse_mul modulus32 0x85EBCA6B inv85EBCA6B x inv85EBCA6B_mul_mod

theorem mulCFCCB83F_inverse_right (x : Nat) :
    mulMod32 0xCFCCB83F (mulMod32 invCFCCB83F x) = x % modulus32 := by
  have hc : (0xCFCCB83F * invCFCCB83F) % modulus32 = 1 := by
    rw [Nat.mul_comm]
    exact invCFCCB83F_mul_mod
  exact modular_inverse_mul modulus32 invCFCCB83F 0xCFCCB83F x hc

theorem mul85EBCA6B_inverse_right (x : Nat) :
    mulMod32 0x85EBCA6B (mulMod32 inv85EBCA6B x) = x % modulus32 := by
  have hc : (0x85EBCA6B * inv85EBCA6B) % modulus32 = 1 := by
    rw [Nat.mul_comm]
    exact inv85EBCA6B_mul_mod
  exact modular_inverse_mul modulus32 inv85EBCA6B 0x85EBCA6B x hc

theorem multipliers_not_mutual_inverses :
    (0xCFCCB83F * 0x85EBCA6B) % modulus32 ≠ 1 ∧
      invCFCCB83F ≠ 0x85EBCA6B ∧ inv85EBCA6B ≠ 0xCFCCB83F := by
  decide

def f16 (r : BitVec 16) : BitVec 16 :=
  ((r.zeroExtend 32) * 0x85EBCA6B#32).extractLsb' 16 16

def perm32 (x : BitVec 32) : BitVec 32 :=
  (((x * 0xCFCCB83F#32).extractLsb' 0 16) ++
    (((x * 0xCFCCB83F#32).extractLsb' 16 16) ^^^
      f16 ((x * 0xCFCCB83F#32).extractLsb' 0 16))) * 0x85EBCA6B#32

def unperm32 (x : BitVec 32) : BitVec 32 :=
  ((((x * 0xA5CB9243#32).extractLsb' 0 16) ^^^
      f16 ((x * 0xA5CB9243#32).extractLsb' 16 16)) ++
    ((x * 0xA5CB9243#32).extractLsb' 16 16)) * 0x321337BF#32

theorem extractLsb_append_high16 (a b : BitVec 16) :
    (a ++ b).extractLsb' 16 16 = a := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [BitVec.getLsbD_extractLsb']
  rw [BitVec.getLsbD_append]
  have hn : ¬ 16 + i < 16 := by omega
  simp [hi, hn]

theorem extractLsb_append_low16 (a b : BitVec 16) :
    (a ++ b).extractLsb' 0 16 = b := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [BitVec.getLsbD_extractLsb']
  rw [BitVec.getLsbD_append]
  simp [hi]

theorem append_extractLsb_16 (x : BitVec 32) :
    x.extractLsb' 16 16 ++ x.extractLsb' 0 16 = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [BitVec.getLsbD_append]
  by_cases hlo : i < 16
  · rw [ite_eq_left hlo, BitVec.getLsbD_extractLsb']
    simp [hlo]
  · rw [ite_eq_right hlo, BitVec.getLsbD_extractLsb']
    have hu : i - 16 < 16 := by omega
    simp [hu]
    have hs : 16 + (i - 16) = i := by omega
    rw [hs]

theorem bitvec_xor_cancel_pair (l x : BitVec 16) : (l ^^^ x) ^^^ x = l := by
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

theorem bitvec_M2_invM2 : (0x85EBCA6B#32 * 0xA5CB9243#32) = 1#32 := by
  decide

theorem bitvec_M1_invM1 : (0xCFCCB83F#32 * 0x321337BF#32) = 1#32 := by
  decide

theorem bitvec_invM2_M2 : (0xA5CB9243#32 * 0x85EBCA6B#32) = 1#32 := by
  decide

theorem bitvec_invM1_M1 : (0x321337BF#32 * 0xCFCCB83F#32) = 1#32 := by
  decide

theorem bitvec_mulM2_invM2 (x : BitVec 32) :
    (x * 0x85EBCA6B#32) * 0xA5CB9243#32 = x := by
  rw [BitVec.mul_assoc, bitvec_M2_invM2, BitVec.mul_one]

theorem bitvec_mulM1_invM1 (x : BitVec 32) :
    (x * 0xCFCCB83F#32) * 0x321337BF#32 = x := by
  rw [BitVec.mul_assoc, bitvec_M1_invM1, BitVec.mul_one]

theorem bitvec_mulInvM2_M2 (x : BitVec 32) :
    (x * 0xA5CB9243#32) * 0x85EBCA6B#32 = x := by
  rw [BitVec.mul_assoc, bitvec_invM2_M2, BitVec.mul_one]

theorem bitvec_mulInvM1_M1 (x : BitVec 32) :
    (x * 0x321337BF#32) * 0xCFCCB83F#32 = x := by
  rw [BitVec.mul_assoc, bitvec_invM1_M1, BitVec.mul_one]

theorem unperm32_perm32 (x : BitVec 32) : unperm32 (perm32 x) = x := by
  let w := x * 0xCFCCB83F#32
  let l := w.extractLsb' 16 16
  let r := w.extractLsb' 0 16
  let p := r ++ (l ^^^ f16 r)
  have hperm : perm32 x = p * 0x85EBCA6B#32 := by rfl
  rw [hperm]
  unfold unperm32
  have hinv : (p * 0x85EBCA6B#32) * 0xA5CB9243#32 = p := bitvec_mulM2_invM2 p
  rw [hinv]
  have hhi : p.extractLsb' 16 16 = r := extractLsb_append_high16 r (l ^^^ f16 r)
  have hlo : p.extractLsb' 0 16 = l ^^^ f16 r := extractLsb_append_low16 r (l ^^^ f16 r)
  rw [hlo, hhi, bitvec_xor_cancel_pair]
  have hsplit : l ++ r = w := append_extractLsb_16 w
  rw [hsplit]
  exact bitvec_mulM1_invM1 x

theorem perm32_unperm32 (x : BitVec 32) : perm32 (unperm32 x) = x := by
  let y := x * 0xA5CB9243#32
  let hi := y.extractLsb' 16 16
  let lo := y.extractLsb' 0 16
  let z := (lo ^^^ f16 hi) ++ hi
  have hunperm : unperm32 x = z * 0x321337BF#32 := by rfl
  rw [hunperm]
  unfold perm32
  have hinv : (z * 0x321337BF#32) * 0xCFCCB83F#32 = z := bitvec_mulInvM1_M1 z
  rw [hinv]
  have hhi : z.extractLsb' 16 16 = lo ^^^ f16 hi :=
    extractLsb_append_high16 (lo ^^^ f16 hi) hi
  have hlo : z.extractLsb' 0 16 = hi := extractLsb_append_low16 (lo ^^^ f16 hi) hi
  rw [hlo, hhi, bitvec_xor_cancel_pair]
  have hsplit : hi ++ lo = y := append_extractLsb_16 y
  rw [hsplit]
  exact bitvec_mulInvM2_M2 x

theorem perm32_vectors :
    perm32 0#32 = 0#32 ∧
      perm32 1#32 = 0x5665c205#32 ∧
      perm32 0x12345678#32 = 0x90402862#32 ∧
      perm32 0x80000000#32 = 0xe5358000#32 ∧
      perm32 0xffffffff#32 = 0xbc89599c#32 := by
  decide

def feistelRound (F : Nat -> Nat) (lr : Nat × Nat) : Nat × Nat :=
  (lr.2, lr.1 ^^^ F lr.2)

def feistelInverse (F : Nat -> Nat) (lr : Nat × Nat) : Nat × Nat :=
  (lr.2 ^^^ F lr.1, lr.1)

theorem xor_cancel_pair (l x : Nat) : (l ^^^ x) ^^^ x = l := by
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem feistel_inverse_round (F : Nat -> Nat) (lr : Nat × Nat) :
    feistelInverse F (feistelRound F lr) = lr := by
  cases lr with
  | mk l r =>
      unfold feistelInverse feistelRound
      congr
      exact xor_cancel_pair l (F r)

theorem feistel_round_inverse (F : Nat -> Nat) (lr : Nat × Nat) :
    feistelRound F (feistelInverse F lr) = lr := by
  cases lr with
  | mk l r =>
      unfold feistelInverse feistelRound
      congr
      exact xor_cancel_pair r (F l)

def high16 (x : Nat) : Nat := (x / 65536) % 65536
def mixF85 (r : Nat) : Nat := high16 (mulMod32 0x85EBCA6B r)

theorem feistel85_inverse_round (lr : Nat × Nat) :
    feistelInverse mixF85 (feistelRound mixF85 lr) = lr :=
  feistel_inverse_round mixF85 lr

theorem feistel85_round_inverse (lr : Nat × Nat) :
    feistelRound mixF85 (feistelInverse mixF85 lr) = lr :=
  feistel_round_inverse mixF85 lr

theorem cross_lower_envelope (u v : Vec d) :
    -(normSq u + normSq v) ≤ 2 * dot u v := by
  have h := normSq_nonneg (add u v)
  rw [normSq_add_cross] at h
  omega

theorem cross_envelope (u v : Vec d) :
    -(normSq u + normSq v) ≤ 2 * dot u v ∧
      2 * dot u v ≤ normSq u + normSq v :=
  ⟨cross_lower_envelope u v, two_mul_cross_le_normSq_add u v⟩

def keptPositions (n : Nat) : List Nat := List.range n
def prunedPositions (n m : Nat) : List Nat := (List.range m).map (fun i => n + i)

theorem kept_pruned_positions_disjoint (n m x : Nat) :
    ¬ (x ∈ keptPositions n ∧ x ∈ prunedPositions n m) := by
  intro h
  rcases h with ⟨hk, hp⟩
  unfold keptPositions at hk
  rw [List.mem_range] at hk
  unfold prunedPositions at hp
  rw [List.mem_map] at hp
  rcases hp with ⟨y, hy, hxy⟩
  rw [List.mem_range] at hy
  omega
