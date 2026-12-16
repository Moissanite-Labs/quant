import ConstrainedGrpoProjection.KktProjection

namespace Projection
open Int (ofNat)
variable {n : Nat} {a : Row n} {W F G : Mask n}

def select (F : Mask n) (f : Row n) : Row n := fun i => if F i then f i else 0
def count (F : Mask n) := vecSum (select F (fun _ => 1))
def total (a : Row n) (F : Mask n) := vecSum (select F a)
def residual (a : Row n) (F : Mask n) : Row n := fun i => count F * a i - total a F

theorem selected_sum (a : Row n) (F G : Mask n) :
    vecSum (select G (residual a F)) = count F * total a G - total a F * count G := by
  unfold total count
  rw [← sumMul, ← sumMul, ← sumDiff]
  apply sumEq
  intro i
  change select G (residual a F) i = count F * select G a i - total a F * select G (fun _ => 1) i
  unfold select
  cases G i
  · change (0:Int) = count F * 0 - total a F * 0
    rw [mulZ, mulZ]; rfl
  · change residual a F i = count F * a i - total a F * 1
    rw [mulOne]
    rfl

theorem centred (a : Row n) (F : Mask n) : vecSum (select F (residual a F)) = 0 := by
  rw [selected_sum, mulC, subDef, subSelf]

/-- G may remove any subset of the entries above the mean of F. -/
structure Cut (a : Row n) (F G : Mask n) : Prop where
  subset : ∀ i, G i = true → F i = true
  above : ∀ i, F i = true → G i = false → total a F < count F * a i

theorem cutLe (h : Cut a F G) (i : Fin n) :
    select G (residual a F) i ≤ select F (residual a F) i := by
  unfold select
  cases hg : G i with
  | true => rw [h.subset i hg]; exact reflLe _
  | false =>
    cases hf : F i with
    | false => exact reflLe _
    | true => exact subLe (weak (h.above i hf hg))

theorem mean_drop (h : Cut a F G) :
    count F * total a G ≤ total a F * count G := by
  have g := sumLe (cutLe h)
  rw [centred, selected_sum] at g
  have e := addLe g (reflLe (total a F * count G))
  rw [restore, zAdd] at e
  exact e

theorem never_unbind (h : Cut a F G) (p : 0 < count F) (q : 0 < count G)
    {x : Int} (hx : total a F < count F * x) : total a G < count G * x := by
  have b := mulLt q hx
  change count G * total a F + 1 ≤ count G * (count F * x) at b
  rw [mulC (count G), ← mulA, mulC (count G), mulA] at b
  have e := transLe (addLe (mean_drop h) (reflLe 1)) b
  cases splitLe (count G*x) (total a G) with
  | inr g => exact g
  | inl g => exact False.elim (noLt e (mulLe (weak p) g))

theorem maskCases (M : Mask n) : (∀ i, M i = false) ∨ ∃ i, M i = true := by
  induction n with
  | zero => exact .inl (fun i => Fin.elim0 i)
  | succ n ih =>
    cases h : M first with
    | true => exact .inr ⟨first,h⟩
    | false =>
      cases ih (fun i => M (nextFin i)) with
      | inr e =>
        obtain ⟨i,hi⟩ := e
        exact .inr ⟨nextFin i,hi⟩
      | inl e =>
        left
        intro i
        match i with
        | ⟨0,_⟩ => exact h
        | ⟨k+1,hk⟩ => exact e ⟨k,Nat.le_of_succ_le_succ hk⟩

theorem countNN (M : Mask n) : 0 ≤ count M := by
  apply sumNN
  intro i
  unfold select
  cases M i
  · exact reflLe _
  · exact Int.NonNeg.mk 1

theorem countPos {M : Mask n} {i : Fin n} (h : M i = true) : 0 < count M := by
  have g := termLe (f := select M (fun _ => 1)) (by
    intro j
    unfold select
    cases M j
    · exact reflLe _
    · exact Int.NonNeg.mk 1) i
  unfold select at g
  rw [h] at g
  exact g

theorem strictSum {f g : Row n} (le : ∀ i, f i ≤ g i)
    (i : Fin n) (lt : f i < g i) : vecSum f < vecSum g := by
  have b := termLe (f := diff g f) (fun j => subLe (le j)) i
  rw [sumDiff] at b
  have c := addLe (show f i + 1 ≤ g i from lt) (reflLe (-f i))
  rw [swap, subSelf, zAdd] at c
  have e := addLe (transLe c b) (reflLe (vecSum f))
  rw [restore, addC] at e
  exact e

theorem survives (h : Cut a F G) (i : Fin n) (fi : F i = true) (gi : G i = false) :
    0 < count G := by
  cases maskCases G with
  | inr e =>
    obtain ⟨j,hj⟩ := e
    exact countPos hj
  | inl e =>
    have s := strictSum (cutLe h) i (by
      unfold select
      rw [gi,fi]
      have b := addLe (show total a F + 1 ≤ count F * a i from h.above i fi gi)
        (reflLe (-total a F))
      rw [swap, subSelf] at b
      exact b)
    have z : vecSum (select G (residual a F)) = 0 := by
      refine Eq.trans ?_ (sumZero (n := n))
      apply sumEq
      intro j
      unfold select
      rw [e j]
      rfl
    rw [z, centred] at s
    exact False.elim (noLt s (reflLe _))

def dropMask (a : Row n) (W F : Mask n) : Mask n :=
  fun i => F i && W i && decide (total a F < count F * a i)

def step (a : Row n) (W F : Mask n) : Mask n :=
  fun i => F i && !(dropMask a W F i)

def remaining (W F : Mask n) := count (fun i => F i && W i)

structure Live (a : Row n) (W F : Mask n) : Prop where
  positive : 0 < count F
  bound : ∀ i, F i = false → W i = true ∧ total a F < count F * a i

theorem dropped {i : Fin n} (h : dropMask a W F i = true) :
    F i = true ∧ W i = true ∧ total a F < count F * a i := by
  unfold dropMask at h
  cases hf : F i <;> rw [hf] at h
  · contradiction
  cases hw : W i <;> rw [hw] at h
  · contradiction
  exact ⟨rfl,rfl,of_decide_eq_true h⟩

theorem stepCut (a : Row n) (W F : Mask n) : Cut a F (step a W F) := by
  constructor
  · intro i hi
    unfold step at hi
    cases h : F i
    · rw [h] at hi; contradiction
    · rfl
  · intro i hf hg
    unfold step at hg
    rw [hf] at hg
    cases h : dropMask a W F i with
    | false => rw [h] at hg; contradiction
    | true => exact (dropped h).2.2

theorem advance (l : Live a W F) {i : Fin n} (hi : dropMask a W F i = true) :
    Live a W (step a W F) := by
  have cut := stepCut a W F
  have p := survives cut i (dropped hi).1 (by unfold step; rw [hi]; cases F i <;> rfl)
  refine ⟨p, ?_⟩
  intro j hj
  have prev : W j = true ∧ total a F < count F * a j := by
    cases hf : F j with
    | false => exact l.bound j hf
    | true =>
      cases hd : dropMask a W F j with
      | true => exact (dropped hd).2
      | false => unfold step at hj; rw [hf,hd] at hj; contradiction
  exact ⟨prev.1,never_unbind cut l.positive p prev.2⟩

theorem fewer {i : Fin n} (hi : dropMask a W F i = true) :
    remaining W (step a W F) < remaining W F := by
  unfold remaining count
  apply strictSum _ i
  · change (if F i && !(dropMask a W F i) && W i then (1:Int) else 0) < (if F i && W i then 1 else 0)
    rw [hi, (dropped hi).1, (dropped hi).2.1]
    exact Int.NonNeg.mk 0
  · intro j
    change (if F j && !(dropMask a W F j) && W j then (1:Int) else 0) ≤ (if F j && W j then 1 else 0)
    cases F j <;> cases W j <;> cases dropMask a W F j <;>
      first | exact reflLe _ | exact Int.NonNeg.mk 1

def point (a : Row n) (F : Mask n) := tab (select F (residual a F))
def dualRow (a : Row n) (F : Mask n) : Row n :=
  fun i => if F i then 0 else residual a F i

theorem stable_kkt (l : Live a W F) (done : ∀ i, dropMask a W F i = false) :
    KKT W a (count F) (point a F) (total a F) (dualRow a F) := by
  refine ⟨l.positive, ⟨?_,?_⟩,?_,?_,?_,?_⟩
  · exact (sumEq (getTab (select F (residual a F)))).trans (centred ..)
  · intro i hw
    unfold point
    rw [getTab]
    unfold select
    cases hf : F i with
    | false => exact reflLe _
    | true =>
      cases splitLe (count F * a i) (total a F) with
      | inl g =>
        have b := addLe g (reflLe (-total a F))
        rw [subSelf] at b
        exact b
      | inr g =>
        have e := done i
        unfold dropMask at e
        rw [hf,hw,decide_eq_true g] at e
        contradiction
  · intro i
    unfold point dualRow
    rw [getTab]
    unfold select
    cases F i
    · change count F*a i + 0 = total a F + (count F*a i - total a F)
      rw [addZ, addC (total a F), restore]
    · change count F*a i + -(count F*a i + -total a F) = total a F + 0
      rw [negAdd, negNeg, ← addA, subSelf, zAdd, addZ]
  · intro i
    unfold dualRow
    cases hf : F i with
    | false => exact subLe (weak (l.bound i hf).2)
    | true => exact reflLe _
  · intro i hw
    unfold dualRow
    cases hf : F i with
    | false => have g := (l.bound i hf).1; rw [hw] at g; contradiction
    | true => rfl
  · intro i _ hi
    unfold dualRow
    cases hf : F i with
    | true => rfl
    | false =>
      unfold point at hi
      rw [getTab] at hi
      unfold select at hi
      rw [hf] at hi
      exact False.elim (noLt hi (reflLe 0))

/-- A trace counts only rounds which remove at least one coordinate. -/
inductive Run (a : Row n) (W : Mask n) : Mask n → Nat → Mask n → Prop
  | stop {F : Mask n} : (∀ i, dropMask a W F i = false) → Run a W F 0 F
  | more {F G : Mask n} {k : Nat} {i : Fin n} : dropMask a W F i = true → Run a W (step a W F) k G →
      Run a W F (k+1) G

theorem finish (fuel : Nat) (l : Live a W F) (b : remaining W F ≤ ofNat fuel) :
    ∃ k G, Run a W F k G ∧ ofNat k ≤ remaining W F ∧
      KKT W a (count G) (point a G) (total a G) (dualRow a G) := by
  induction fuel generalizing F with
  | zero =>
    cases maskCases (dropMask a W F) with
    | inl h => exact ⟨0,F,.stop h,countNN _,stable_kkt l h⟩
    | inr h =>
      obtain ⟨i,hi⟩ := h
      exact False.elim (noLt (fewer hi) (transLe b (countNN _)))
  | succ fuel ih =>
    cases maskCases (dropMask a W F) with
    | inl h => exact ⟨0,F,.stop h,countNN _,stable_kkt l h⟩
    | inr h =>
      obtain ⟨i,hi⟩ := h
      have s : remaining W (step a W F) + 1 ≤ ofNat fuel + 1 := transLe (fewer hi) b
      rw [addC, addC (ofNat fuel)] at s
      obtain ⟨k,G,r,hk,c⟩ := ih (advance l hi) (unshift s)
      exact ⟨k+1,G,.more hi r,transLe (addLe hk (reflLe 1)) (fewer hi),c⟩

theorem water_filling (a : Row (n+1)) (W : Mask (n+1)) :
    ∃ k G, Run a W (fun _ => true) k G ∧ ofNat k ≤ count W ∧
      KKT W a (count G) (point a G) (total a G) (dualRow a G) := by
  have l : Live a W (fun _ => true) :=
    ⟨countPos (i := first) rfl, fun _ h => by contradiction⟩
  obtain ⟨fuel,h⟩ := gap (countNN W)
  rw [zAdd] at h
  have b : count W ≤ ofNat fuel := by rw [h]; exact reflLe _
  exact finish fuel l b

/-- No mean is needed in dimension zero. -/
theorem empty_run (a : Row 0) (W : Mask 0) :
    Run a W (fun _ => true) 0 (fun _ => true) ∧
    KKT W a 1 (tab (fun _ => 0)) 0 (fun _ => 0) :=
  ⟨.stop (fun i => Fin.elim0 i),
    ⟨.mk 0, zero_feasible W, fun i => Fin.elim0 i, fun i => Fin.elim0 i,
      fun i => Fin.elim0 i, fun i => Fin.elim0 i⟩⟩

end Projection
