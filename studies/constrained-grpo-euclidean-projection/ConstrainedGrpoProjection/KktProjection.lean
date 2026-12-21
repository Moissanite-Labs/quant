import ConstrainedGrpoProjection.VecAlgebra

namespace Projection
abbrev Mask (n : Nat) := Fin n → Bool
variable {n : Nat} {W : Mask n} {a μ : Row n} {d t : Int} {z y : Vec n}

def Feasible (W : Mask n) (y : Vec n) : Prop :=
  vecSum y = 0 ∧ ∀ i, W i = true → y i ≤ 0

/-- z, t and μ are numerators over the same positive denominator d. -/
structure KKT (W : Mask n) (a : Row n) (d : Int) (z : Vec n) (t : Int) (μ : Row n) : Prop where
  positive : 0 < d
  feasible : Feasible W z
  stationary : ∀ i, d*a i - z i = t + μ i
  dual : ∀ i, 0 ≤ μ i
  support : ∀ i, W i = false → μ i = 0
  slack : ∀ i, W i = true → z i < 0 → μ i = 0

theorem dot_kkt_nonneg (k : KKT W a d z t μ) (fy : Feasible W y) :
    0 ≤ dot (diff (scale d a) z) (diff z y) := by
  have e : dot (diff (scale d a) z) (diff z y) =
      vecSum (fun i => t * diff z y i + μ i * diff z y i) := by
    apply sumEq
    intro i
    rw [← addMul, ← k.stationary]
    rfl
  rw [e, sumAdd, sumMul, sumDiff, k.feasible.1, fy.1, subDef, subSelf, mulZ, zAdd]
  apply sumNN
  intro i
  have zeroCase (h : μ i = 0) : 0 ≤ μ i * diff z y i := by
    rw [h, mulC, mulZ]
    exact reflLe _
  cases hw : W i with
  | false => exact zeroCase (k.support i hw)
  | true =>
    cases splitSign (z i) with
    | inr h => exact zeroCase (k.slack i hw h)
    | inl h => exact nnMul (k.dual i) (subLe (transLe (fy.2 i hw) h))

theorem kkt_bound (k : KKT W a d z t μ) (fy : Feasible W y) :
    normSq (diff (scale d a) z) + normSq (diff z y) ≤ normSq (diff (scale d a) y) := by
  have g := shift (normSq (diff (scale d a) z) + normSq (diff z y))
    (nnMul (show (0:Int) ≤ 2 from .mk 2) (dot_kkt_nonneg k fy))
  rw [addZ, ← norm_expansion] at g
  exact g

theorem kkt_global_minimizer (k : KKT W a d z t μ) (fy : Feasible W y) :
    normSq (diff (scale d a) z) ≤ normSq (diff (scale d a) y) := by
  have h : 0 ≤ normSq (diff z y) := sumNN (f := fun i => diff z y i * diff z y i)
    (fun _ => square _)
  have g := shift (normSq (diff (scale d a) z)) h
  rw [addZ] at g
  exact transLe g (kkt_bound k fy)

theorem kkt_unique_minimizer (k : KKT W a d z t μ) (fy : Feasible W y)
    (h : normSq (diff (scale d a) y) ≤ normSq (diff (scale d a) z)) : y = z := by
  have g : normSq (diff z y) ≤ 0 := unshift (c := normSq (diff (scale d a) z))
    (by rw [addZ]; exact transLe (kkt_bound k fy) h)
  apply vecExt
  intro i
  have b := termLe (f := fun j => diff z y j * diff z y j) (fun _ => square _) i
  have e : z i - y i = 0 := squareZero (transLe b g)
  exact (zAdd _).symm.trans ((congrArg (fun v => v + y i) e.symm).trans (restore ..))

theorem all_wrong_collapses_zero (hw : ∀ i, W i = true) (fy : Feasible W y) :
    y = tab (fun _ => 0) := by
  let zero : Row n := fun _ => 0
  have nn : ∀ i, 0 ≤ diff zero y i := fun i => subLe (fy.2 i (hw i))
  have s : vecSum (diff zero y) = 0 := by
    rw [sumDiff, fy.1, show vecSum zero = 0 from sumZero, subDef, subSelf]
  apply vecExt
  intro i
  rw [getTab]
  have b := termLe nn i
  rw [s] at b
  have g := addLe b (reflLe (y i))
  change 0-y i+y i ≤ 0+y i at g
  rw [restore,zAdd] at g
  exact anti (fy.2 i (hw i)) g

theorem zero_feasible (W : Mask n) : Feasible W (tab (fun _ => 0)) := by
  constructor
  · exact (sumEq (getTab (fun _ => 0))).trans sumZero
  · intro i _
    rw [getTab]
    exact reflLe _

def dilate (c : Int) (x : Vec n) := tab (scale c x)

theorem scale_feasible {c : Int} (hc : 0 < c) (fy : Feasible W y) :
    Feasible W (dilate c y) := by
  constructor
  · unfold dilate
    rw [sumEq (getTab (scale c y))]
    unfold scale
    rw [sumMul, fy.1, mulZ]
  · intro i hw
    unfold dilate
    rw [getTab]
    have h := mulLe (weak hc) (fy.2 i hw)
    rw [mulZ] at h
    exact h

theorem scale_kkt {c : Int} (hc : 0 < c) (k : KKT W a d z t μ) :
    KKT W a (c*d) (dilate c z) (c*t) (scale c μ) := by
  refine ⟨posMul hc k.positive, scale_feasible hc k.feasible, ?_,
    fun i => nnMul (weak hc) (k.dual i), ?_, ?_⟩
  · intro i
    unfold dilate
    rw [getTab]
    unfold scale
    rw [mulA, subDef, ← mulNeg, ← mulAdd, ← mulAdd, ← k.stationary]
    rfl
  · intro i hw
    unfold scale
    rw [k.support i hw, mulZ]
  · intro i hw h
    unfold dilate at h
    rw [getTab] at h
    cases splitSign (z i) with
    | inl e => exact False.elim (noLt h (nnMul (weak hc) e))
    | inr e =>
      unfold scale
      rw [k.slack i hw e, mulZ]

/-- Compare z/d and y/c at the common denominator c*d. -/
theorem rational_projection {c : Int} (hc : 0 < c) (k : KKT W a d z t μ)
    (fy : Feasible W y) :
    let cost := fun x : Vec n => normSq (diff (scale (c*d) a) x)
    cost (dilate c z) ≤ cost (dilate d y) ∧
      (cost (dilate d y) ≤ cost (dilate c z) → dilate d y = dilate c z) :=
  ⟨kkt_global_minimizer (scale_kkt hc k) (scale_feasible k.positive fy),
   kkt_unique_minimizer (scale_kkt hc k) (scale_feasible k.positive fy)⟩

end Projection
