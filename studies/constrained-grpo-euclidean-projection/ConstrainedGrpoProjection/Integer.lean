/- Integer arithmetic via differences of naturals, keeping the dependency
   closure free of propositional extensionality. -/
namespace Projection
open Int (ofNat negSucc subNatNat)

theorem diffStep (m n : Nat) : subNatNat (m+1) (n+1) = subNatNat m n := by
  unfold subNatNat
  rw [Nat.succ_sub_succ_eq_sub, Nat.succ_sub_succ_eq_sub]

theorem diffCancel (m n k : Nat) : subNatNat (m+k) (n+k) = subNatNat m n := by
  induction k with
  | zero => rfl
  | succ k ih => exact (diffStep _ _).trans ih

theorem diffPos (m : Nat) : subNatNat m 0 = ofNat m := by
  unfold subNatNat
  rw [Nat.zero_sub]
  rfl

theorem diffNeg (m : Nat) : subNatNat 0 m = -ofNat m := by
  cases m <;> rfl

theorem reprDiff (x : Int) : ∃ p q, x = subNatNat p q := by
  cases x with
  | ofNat n => exact ⟨n, 0, (diffPos n).symm⟩
  | negSucc n => exact ⟨0, n+1, rfl⟩

theorem addC (x y : Int) : x+y = y+x := by
  cases x <;> cases y
  · exact congrArg ofNat (Nat.add_comm ..)
  · rfl
  · rfl
  · exact congrArg (fun k => negSucc (k+1)) (Nat.add_comm ..)

theorem addZ (x : Int) : x+0 = x := by cases x <;> rfl

theorem zAdd (x : Int) : 0+x = x := (addC ..).trans (addZ _)

theorem negNeg (x : Int) : - -x = x := by
  cases x with
  | ofNat n => cases n <;> rfl
  | negSucc => rfl

theorem diffFlip (m n : Nat) : -subNatNat m n = subNatNat n m := by
  induction m generalizing n with
  | zero => rw [diffNeg, negNeg, diffPos]
  | succ m ih =>
    cases n with
    | zero => rw [diffPos, diffNeg]
    | succ n => rw [diffStep, diffStep, ih]

theorem diffAdd (m n p q : Nat) :
    subNatNat m n + subNatNat p q = subNatNat (m+p) (n+q) := by
  induction m generalizing n with
  | succ m ih =>
    cases n with
    | succ n => rw [diffStep, Nat.succ_add, Nat.succ_add, diffStep, ih]
    | zero =>
      clear ih
      induction p generalizing q with
      | zero => rw [Nat.zero_add, diffPos]; cases q <;> first | rfl | exact (diffPos _).symm
      | succ p hp =>
        cases q with
        | zero => rw [diffPos, diffPos, diffPos]; rfl
        | succ q => rw [diffStep, Nat.add_succ _ p, Nat.add_succ _ q, diffStep, hp]
  | zero =>
    induction p generalizing q with
    | zero =>
      rw [Nat.zero_add]
      cases n with
      | zero => rw [Nat.zero_add]; exact zAdd _
      | succ n =>
        cases q with
        | zero => rfl
        | succ q => rw [Nat.succ_add]; rfl
    | succ p hp =>
      cases q with
      | zero =>
        rw [Nat.zero_add, addC, diffPos]
        cases n with
        | zero => exact (diffPos _).symm
        | succ => rfl
      | succ q => rw [diffStep, Nat.add_succ, Nat.add_succ, diffStep, hp]

theorem addA (x y z : Int) : x+y+z = x+(y+z) := by
  obtain ⟨_,_,rfl⟩ := reprDiff x
  obtain ⟨_,_,rfl⟩ := reprDiff y
  obtain ⟨_,_,rfl⟩ := reprDiff z
  rw [diffAdd, diffAdd, diffAdd, diffAdd, Nat.add_assoc, Nat.add_assoc]

theorem negAdd (x y : Int) : -(x+y) = -x + -y := by
  obtain ⟨_,_,rfl⟩ := reprDiff x
  obtain ⟨_,_,rfl⟩ := reprDiff y
  rw [diffAdd, diffFlip, diffFlip, diffFlip, diffAdd]

theorem subSelf (x : Int) : x + -x = 0 := by
  obtain ⟨p,q,rfl⟩ := reprDiff x
  rw [diffFlip, diffAdd, Nat.add_comm q p]
  have h := diffCancel 0 0 (p+q)
  rw [Nat.zero_add] at h
  exact h

theorem mulC (x y : Int) : x*y = y*x := by
  cases x <;> cases y
  · exact congrArg ofNat (Nat.mul_comm ..)
  · exact congrArg Int.negOfNat (Nat.mul_comm ..)
  · exact congrArg Int.negOfNat (Nat.mul_comm ..)
  · exact congrArg ofNat (Nat.mul_comm ..)

theorem mulZ (x : Int) : x*0 = 0 := by cases x <;> rfl

theorem mulOne (x : Int) : x*1 = x := by
  cases x with
  | ofNat n => exact congrArg ofNat (Nat.mul_one n)
  | negSucc n => exact congrArg Int.negOfNat (Nat.mul_one (n+1))

theorem mulNeg (x y : Int) : x * -y = -(x*y) := by
  cases y with
  | ofNat n =>
    cases n with
    | zero => exact (mulZ x).trans (congrArg Neg.neg (mulZ x).symm)
    | succ n =>
      cases x with
      | ofNat => rfl
      | negSucc m => exact (negNeg (ofNat ((m+1)*(n+1)))).symm
  | negSucc n =>
    cases x with
    | ofNat m => exact (negNeg (ofNat (m*(n+1)))).symm
    | negSucc => rfl

theorem negMul (x y : Int) : -x*y = -(x*y) := by rw [mulC, mulNeg, mulC]

theorem diffMul (m n k : Nat) :
    subNatNat m n * ofNat k = subNatNat (m*k) (n*k) := by
  induction m generalizing n with
  | zero => rw [diffNeg, negMul, Nat.zero_mul, diffNeg]; rfl
  | succ m ih =>
    cases n with
    | zero => rw [diffPos, Nat.zero_mul, diffPos]; rfl
    | succ n => rw [diffStep, Nat.succ_mul, Nat.succ_mul, diffCancel, ih]

theorem addMul (x y z : Int) : (x+y)*z = x*z+y*z := by
  have aux (k : Nat) : (x+y)*ofNat k = x*ofNat k+y*ofNat k := by
    obtain ⟨_,_,rfl⟩ := reprDiff x
    obtain ⟨_,_,rfl⟩ := reprDiff y
    rw [diffAdd, diffMul, diffMul, diffMul, diffAdd]
    rw [Nat.mul_comm, Nat.mul_add, Nat.mul_comm (_+_) k, Nat.mul_add]
    rw [Nat.mul_comm k, Nat.mul_comm k, Nat.mul_comm k, Nat.mul_comm k]
  cases z with
  | ofNat k => exact aux k
  | negSucc k =>
    change (x+y)* -ofNat (k+1) = x* -ofNat (k+1)+y* -ofNat (k+1)
    rw [mulNeg, mulNeg, mulNeg, aux, negAdd]

theorem mulAdd (x y z : Int) : x*(y+z) = x*y+x*z := by
  rw [mulC, addMul, mulC y, mulC z]

theorem mulA (x y z : Int) : x*y*z = x*(y*z) := by
  have aux (k : Nat) : x*y*ofNat k = x*(y*ofNat k) := by
    induction k with
    | zero => change x*y*0 = x*(y*0); rw [mulZ, mulZ, mulZ]
    | succ k ih =>
      change x*y*(ofNat k+1) = x*(y*(ofNat k+1))
      rw [mulAdd, mulAdd y, mulOne, mulOne, mulAdd x, ih]
  cases z with
  | ofNat k => exact aux k
  | negSucc k =>
    change x*y* -ofNat (k+1) = x*(y* -ofNat (k+1))
    rw [mulNeg, mulNeg, mulNeg, aux]

theorem subDef (x y : Int) : x-y = x + -y := rfl

theorem swap (x y z : Int) : x+y+z = x+z+y := by rw [addA, addC y, addA]

theorem four (a b c d : Int) : (a+b)+(c+d) = (a+c)+(b+d) := by
  rw [← addA, swap a b, addA]

theorem cancel (x y : Int) : x+y + -y = x := by rw [addA, subSelf, addZ]

theorem restore (x y : Int) : x-y+y = x := by rw [subDef, swap, cancel]

theorem gap {x y : Int} (h : x ≤ y) : ∃ k, y = x + ofNat k := by
  have hn : Int.NonNeg (y-x) := h
  have aux {v : Int} (hv : Int.NonNeg v) : ∃ k, v = ofNat k := by
    cases hv with | mk k => exact ⟨k,rfl⟩
  obtain ⟨k,hk⟩ := aux hn
  exact ⟨k, by rw [← hk, addC, restore]⟩

theorem leGap (x : Int) (k : Nat) : x ≤ x + ofNat k := by
  change Int.NonNeg (x + ofNat k + -x)
  rw [addC x, cancel]
  exact .mk k

theorem reflLe (x : Int) : x ≤ x := by
  have h := leGap x 0
  change x ≤ x+0 at h
  rw [addZ] at h
  exact h

theorem transLe {x y z : Int} (h : x ≤ y) (g : y ≤ z) : x ≤ z := by
  obtain ⟨k,rfl⟩ := gap h
  obtain ⟨l,rfl⟩ := gap g
  rw [addA]
  exact leGap x (k+l)

theorem shift (c : Int) {x y : Int} (h : x ≤ y) : c+x ≤ c+y := by
  obtain ⟨k,rfl⟩ := gap h
  rw [← addA]
  exact leGap _ _

theorem unshift {c x y : Int} (h : c+x ≤ c+y) : x ≤ y := by
  have g := shift (-c) h
  rw [← addA, ← addA, addC (-c), subSelf, zAdd, zAdd] at g
  exact g

theorem addLe {a b c d : Int} (h : a ≤ b) (g : c ≤ d) : a+c ≤ b+d := by
  apply transLe _ (shift b g)
  rw [addC, addC b]
  exact shift c h

theorem anti {x y : Int} (h : x ≤ y) (g : y ≤ x) : x = y := by
  obtain ⟨k,rfl⟩ := gap h
  cases k with
  | zero => exact (addZ _).symm
  | succ k =>
    have bad : ofNat (k+1) ≤ 0 := unshift (c := x) (by rw [addZ]; exact g)
    have hn : Int.NonNeg (negSucc k) := by
      change Int.NonNeg (0 + -ofNat (k+1)) at bad
      rw [zAdd] at bad
      exact bad
    cases hn

theorem splitSign (x : Int) : 0 ≤ x ∨ x < 0 := by
  cases x with
  | ofNat n => exact .inl (.mk n)
  | negSucc n =>
    right
    change Int.NonNeg (0 + -(subNatNat 1 (n+1)))
    rw [zAdd, diffStep 0, diffNeg, negNeg]
    exact .mk n

theorem subLe {x y : Int} (h : x ≤ y) : 0 ≤ y-x := by
  rw [subDef]
  exact transLe (reflLe _) (by
    have g := addLe h (reflLe (-x))
    rw [subSelf] at g
    exact g)

theorem ofSubLe {x y : Int} (h : 0 ≤ y-x) : x ≤ y := by
  have g := addLe h (reflLe x)
  rw [restore, zAdd] at g
  exact g

theorem splitLe (x y : Int) : x ≤ y ∨ y < x := by
  cases splitSign (y-x) with
  | inl h => exact .inl (ofSubLe h)
  | inr h =>
    have g := addLe (show y-x+1 ≤ 0 from h) (reflLe x)
    rw [swap, restore, zAdd] at g
    exact .inr g

theorem weak {x y : Int} (h : x < y) : x ≤ y := transLe (leGap x 1) h

theorem noLt {x y : Int} (h : x < y) (g : y ≤ x) : False := by
  have bad : (1:Int) ≤ 0 := unshift (c := x) (by rw [addZ]; exact transLe h g)
  have hn : Int.NonNeg (negSucc 0) := bad
  cases hn

theorem nnMul {x y : Int} (hx : 0 ≤ x) (hy : 0 ≤ y) : 0 ≤ x*y := by
  obtain ⟨m,rfl⟩ := gap hx
  obtain ⟨n,rfl⟩ := gap hy
  rw [zAdd, zAdd]
  exact Int.NonNeg.mk (m*n)

theorem mulLe {x y c : Int} (hc : 0 ≤ c) (h : x ≤ y) : c*x ≤ c*y := by
  apply ofSubLe
  rw [subDef, ← mulNeg, ← mulAdd]
  exact nnMul hc (subLe h)

theorem posMul {x y : Int} (hx : 0 < x) (hy : 0 < y) : 0 < x*y := by
  have g := mulLe (weak hx) (show 0+1 ≤ y from hy)
  rw [zAdd, mulOne] at g
  exact transLe hx g

theorem mulLt {x y c : Int} (hc : 0 < c) (h : x < y) : c*x < c*y := by
  have g := mulLe (weak hc) (show x+1 ≤ y from h)
  rw [mulAdd, mulOne] at g
  have h1 : (1:Int) ≤ c := hc
  exact transLe (shift _ h1) g

theorem unscale {x y c : Int} (hc : 0 < c) (h : c*x ≤ c*y) : x ≤ y := by
  cases splitLe x y with
  | inl e => exact e
  | inr e => exact False.elim (noLt (mulLt hc e) h)

theorem square (x : Int) : 0 ≤ x*x := by
  cases x with
  | ofNat n => exact Int.NonNeg.mk (n*n)
  | negSucc n => exact Int.NonNeg.mk ((n+1)*(n+1))

theorem squareZero {x : Int} (h : x*x ≤ 0) : x = 0 := by
  cases splitLe x 0 with
  | inr g => exact False.elim (noLt (posMul g g) h)
  | inl g =>
    cases splitLe 0 x with
    | inl e => exact anti g e
    | inr e =>
      have p := addLe (show x+1 ≤ 0 from e) (reflLe (-x))
      rw [swap, subSelf, zAdd, zAdd] at p
      have q := posMul (show 0 < -x from p) (show 0 < -x from p)
      rw [negMul, mulNeg, negNeg] at q
      exact False.elim (noLt q h)

end Projection
